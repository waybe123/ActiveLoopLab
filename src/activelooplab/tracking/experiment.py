"""SQLite and JSON experiment tracking with pause/resume pool consistency checks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from activelooplab._version import __version__
from activelooplab.exceptions import SerializationError


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ExperimentTracker:
    """Persists active learning experiment metadata, round metrics, and resumable state."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "experiments.db"
        self.state_path = self.run_dir / "experiment_state.json"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    model_config_json TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    initial_budget INTEGER NOT NULL,
                    acquisition_batch_size INTEGER NOT NULL,
                    total_budget INTEGER NOT NULL,
                    hardware_json TEXT NOT NULL,
                    package_version TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    round_index INTEGER NOT NULL,
                    labeled_count INTEGER NOT NULL,
                    unlabeled_count INTEGER NOT NULL,
                    selected_ids_json TEXT NOT NULL,
                    train_metrics_json TEXT NOT NULL,
                    eval_metrics_json TEXT NOT NULL,
                    train_duration_s REAL NOT NULL,
                    acquisition_duration_s REAL NOT NULL,
                    peak_ram_mb REAL NOT NULL,
                    peak_vram_mb REAL NOT NULL,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
                )
                """
            )
            conn.commit()

    def start_experiment(
        self,
        dataset_fingerprint: str,
        strategy_name: str,
        model_config: dict[str, Any],
        seed: int,
        initial_budget: int,
        acquisition_batch_size: int,
        total_budget: int,
        hardware_info: dict[str, Any],
        experiment_id: str | None = None,
    ) -> str:
        exp_id = experiment_id or f"exp_{uuid.uuid4().hex[:12]}"
        created = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, created_at, dataset_fingerprint, strategy_name,
                    model_config_json, seed, initial_budget, acquisition_batch_size,
                    total_budget, hardware_json, package_version, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    created,
                    dataset_fingerprint,
                    strategy_name,
                    json.dumps(model_config),
                    seed,
                    initial_budget,
                    acquisition_batch_size,
                    total_budget,
                    json.dumps(hardware_info),
                    __version__,
                    "running",
                ),
            )
            conn.commit()
        return exp_id

    def log_round(
        self,
        experiment_id: str,
        round_index: int,
        labeled_count: int,
        unlabeled_count: int,
        selected_ids: list[str],
        train_metrics: dict[str, Any],
        eval_metrics: dict[str, Any],
        train_duration_s: float,
        acquisition_duration_s: float,
        peak_ram_mb: float,
        peak_vram_mb: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rounds (
                    experiment_id, round_index, labeled_count, unlabeled_count,
                    selected_ids_json, train_metrics_json, eval_metrics_json,
                    train_duration_s, acquisition_duration_s, peak_ram_mb, peak_vram_mb
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    round_index,
                    labeled_count,
                    unlabeled_count,
                    json.dumps(selected_ids),
                    json.dumps(train_metrics),
                    json.dumps(eval_metrics),
                    float(train_duration_s),
                    float(acquisition_duration_s),
                    float(peak_ram_mb),
                    float(peak_vram_mb),
                ),
            )
            conn.commit()

    def update_status(self, experiment_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE experiments SET status = ? WHERE experiment_id = ?",
                (status, experiment_id),
            )
            conn.commit()

    def save_checkpoint(self, state_payload: dict[str, Any]) -> str:
        """Persist resumable state JSON + SHA-256 digest."""
        raw = json.dumps(state_payload, indent=2)
        self.state_path.write_text(raw, encoding="utf-8")
        digest = compute_sha256(self.state_path)
        (self.run_dir / "experiment_state.sha256").write_text(digest, encoding="utf-8")
        return digest

    def load_checkpoint(self) -> dict[str, Any]:
        """Load and verify resumable experiment checkpoint."""
        if not self.state_path.is_file():
            raise SerializationError(f"Checkpoint file not found: {self.state_path}")
        sig_path = self.run_dir / "experiment_state.sha256"
        if sig_path.is_file():
            expected = sig_path.read_text(encoding="utf-8").strip()
            actual = compute_sha256(self.state_path)
            if actual != expected:
                raise SerializationError("Experiment checkpoint SHA-256 mismatch.")
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def load_rounds(self, experiment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT round_index, labeled_count, unlabeled_count, selected_ids_json,
                       train_metrics_json, eval_metrics_json, train_duration_s,
                       acquisition_duration_s, peak_ram_mb, peak_vram_mb
                FROM rounds
                WHERE experiment_id = ?
                ORDER BY round_index ASC
                """,
                (experiment_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "round_index": r[0],
                    "labeled_count": r[1],
                    "unlabeled_count": r[2],
                    "selected_ids": json.loads(r[3]),
                    "train_metrics": json.loads(r[4]),
                    "eval_metrics": json.loads(r[5]),
                    "train_duration_s": r[6],
                    "acquisition_duration_s": r[7],
                    "peak_ram_mb": r[8],
                    "peak_vram_mb": r[9],
                }
            )
        return out

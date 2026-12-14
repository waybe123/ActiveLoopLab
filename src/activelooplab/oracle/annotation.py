"""Human-in-the-loop annotation template export, import, validation, and rejection tracking."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from activelooplab.datasets.pool import DatasetPool, SampleState
from activelooplab.exceptions import AnnotationError


class AnnotationManager:
    """Manages offline annotation templates (CSV/JSON) without generating synthetic ground truth."""

    REJECT_SENTINELS = {"__REJECT__", "REJECTED", "__reject__"}

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.pending_file = self.workspace_dir / "pending_annotations.json"

    def export_batch(
        self,
        pool: DatasetPool,
        sample_ids: Sequence[str],
        round_index: int = 1,
        formats: Sequence[str] = ("csv", "json"),
        mark_pending: bool = True,
    ) -> dict[str, Path]:
        """Export selected unlabeled samples to CSV/JSON annotation templates."""
        if not sample_ids:
            raise AnnotationError("Cannot export an empty batch for annotation.")
        if mark_pending:
            pool.mark_pending_annotation(sample_ids)

        features = pool.get_features_by_ids(sample_ids)
        records: list[dict[str, Any]] = []
        for idx, sid in enumerate(sample_ids):
            flat = features[idx].reshape(-1)
            preview = [round(float(v), 5) for v in flat[: min(8, len(flat))]]
            records.append(
                {
                    "sample_id": sid,
                    "round": round_index,
                    "feature_preview": preview,
                    "metadata": pool.metadata.get(sid, {}),
                    "label": "",
                    "status": "pending",
                }
            )

        written: dict[str, Path] = {}
        if "csv" in formats:
            csv_path = self.workspace_dir / f"round_{round_index:03d}_annotate.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=["sample_id", "round", "feature_preview", "label", "status"],
                )
                writer.writeheader()
                for rec in records:
                    writer.writerow(
                        {
                            "sample_id": rec["sample_id"],
                            "round": rec["round"],
                            "feature_preview": json.dumps(rec["feature_preview"]),
                            "label": rec["label"],
                            "status": rec["status"],
                        }
                    )
            written["csv"] = csv_path

        if "json" in formats:
            json_path = self.workspace_dir / f"round_{round_index:03d}_annotate.json"
            json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
            written["json"] = json_path

        pending_ids = self._load_pending()
        for sid in sample_ids:
            if sid not in pending_ids:
                pending_ids.append(sid)
        self.pending_file.write_text(json.dumps(pending_ids, indent=2), encoding="utf-8")
        return written

    def _load_pending(self) -> list[str]:
        if not self.pending_file.is_file():
            return []
        return list(json.loads(self.pending_file.read_text(encoding="utf-8")))

    def pending_sample_ids(self) -> list[str]:
        """Return list of sample IDs currently awaiting human annotation."""
        return self._load_pending()

    def import_annotations(
        self,
        pool: DatasetPool,
        file_path: str | Path,
        allowed_labels: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Import completed CSV or JSON annotations with validation and duplicate protection."""
        src = Path(file_path)
        if not src.is_file():
            raise AnnotationError(f"Annotation file not found: {src}")

        if src.suffix.lower() == ".csv":
            df = pd.read_csv(src, keep_default_na=False)
            rows = df.to_dict(orient="records")
        elif src.suffix.lower() == ".json":
            rows = json.loads(src.read_text(encoding="utf-8"))
        else:
            raise AnnotationError(f"Unsupported annotation format '{src.suffix}'. Use .csv or .json.")

        seen_in_file: set[str] = set()
        accepted: dict[str, Any] = {}
        rejected: list[str] = []

        for row in rows:
            sid = str(row.get("sample_id", "")).strip()
            if not sid:
                raise AnnotationError("Annotation row missing 'sample_id'.")
            if sid in seen_in_file:
                raise AnnotationError(f"Duplicate sample_id '{sid}' detected inside {src}.")
            seen_in_file.add(sid)

            status = str(row.get("status", "")).strip().lower()
            raw_label = row.get("label", "")
            lbl_str = str(raw_label).strip()

            if status == "rejected" or lbl_str in self.REJECT_SENTINELS:
                rejected.append(sid)
                continue

            if lbl_str == "" or lbl_str.lower() in {"nan", "none", "null"}:
                raise AnnotationError(f"Missing label for sample_id '{sid}' in {src}.")

            # Preserve int labels if cleanly parseable as integer
            parsed_lbl: Any = raw_label
            if isinstance(raw_label, str):
                try:
                    parsed_lbl = int(lbl_str)
                except ValueError:
                    parsed_lbl = lbl_str

            if allowed_labels is not None and parsed_lbl not in set(allowed_labels) and str(parsed_lbl) not in {str(x) for x in allowed_labels}:
                raise AnnotationError(f"Label '{parsed_lbl}' for '{sid}' is not in allowed_labels.")

            if pool.get_state(sid) == SampleState.LABELED:
                raise AnnotationError(f"Sample '{sid}' is already labeled (duplicate annotation).")

            accepted[sid] = parsed_lbl

        if accepted:
            pool.apply_annotations(accepted)
        if rejected:
            pool.reject_samples(rejected, reason="annotator_rejected")

        pending = [sid for sid in self._load_pending() if sid not in accepted and sid not in set(rejected)]
        self.pending_file.write_text(json.dumps(pending, indent=2), encoding="utf-8")

        return {
            "imported_count": len(accepted),
            "rejected_count": len(rejected),
            "remaining_pending": len(pending),
            "labeled_ids": list(accepted.keys()),
            "rejected_ids": rejected,
        }

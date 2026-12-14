"""Iterative active learning pipeline orchestration with pause/resume and resource tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from activelooplab.acquisition.base import AcquisitionStrategy
from activelooplab.acquisition.outlier import compute_batch_redundancy
from activelooplab.budget.manager import BudgetManager
from activelooplab.datasets.pool import DatasetPool, SampleState
from activelooplab.evaluation.calibration import evaluate_uncertainty_calibration
from activelooplab.evaluation.metrics import ActiveLearningEvaluator, evaluate_predictions
from activelooplab.exceptions import DatasetValidationError
from activelooplab.hardware import (
    detect_hardware,
    get_peak_vram_mb,
    get_process_rss_mb,
    reset_peak_vram,
)
from activelooplab.logging_config import get_logger
from activelooplab.models.base import ModelAdapter
from activelooplab.oracle.oracle import Oracle
from activelooplab.tracking.experiment import ExperimentTracker

logger = get_logger("activelooplab.loop")


@dataclass
class ExperimentResult:
    """Complete result returned by ``ActiveLearner.run()``."""

    experiment_id: str
    strategy_name: str
    model_name: str
    seed: int
    learning_curve: list[dict[str, Any]]
    selected_samples: list[str]
    round_selected_samples: list[list[str]]
    summary: dict[str, Any]
    final_test_metrics: dict[str, Any] | None = None
    calibration_metrics: dict[str, Any] | None = None
    class_distribution_history: list[dict[str, int]] = field(default_factory=list)
    peak_ram_mb: float = 0.0
    peak_vram_mb: float = 0.0


class ActiveLearner:
    """Orchestrates pool-based iterative active learning with leakage prevention."""

    def __init__(
        self,
        model: ModelAdapter,
        strategy: AcquisitionStrategy,
        initial_budget: int = 50,
        acquisition_batch_size: int = 25,
        total_budget: int = 250,
        retrain_mode: str = "scratch",
        seed: int = 42,
        tracker_dir: str | Path | None = None,
        cost_budget: float | None = None,
        sample_costs: dict[str, float] | None = None,
        cost_aware_scoring: bool = False,
    ) -> None:
        if retrain_mode not in {"scratch", "warm_start", "incremental"}:
            raise ValueError("retrain_mode must be 'scratch', 'warm_start', or 'incremental'.")
        self.model = model
        self.strategy = strategy
        self.initial_budget = initial_budget
        self.acquisition_batch_size = acquisition_batch_size
        self.total_budget = total_budget
        self.retrain_mode = retrain_mode
        self.seed = seed
        self.cost_aware_scoring = cost_aware_scoring

        self.budget = BudgetManager(
            total_budget=total_budget,
            initial_budget=initial_budget,
            per_round_budget=acquisition_batch_size,
            cost_budget=cost_budget,
            sample_costs=sample_costs,
        )
        self.tracker = ExperimentTracker(tracker_dir) if tracker_dir is not None else None
        self.pool: DatasetPool | None = None
        self.experiment_id: str = f"exp_{strategy.name}_{seed}"
        self.round_index: int = 0
        self.learning_curve: list[dict[str, Any]] = []
        self.round_selected_samples: list[list[str]] = []
        self.class_distribution_history: list[dict[str, int]] = []
        self._peak_ram_mb: float = 0.0
        self._peak_vram_mb: float = 0.0
        self._paused: bool = False

    def initialize(
        self,
        dataset: DatasetPool,
        val_size: float | int = 0.15,
        test_size: float | int = 0.20,
        stratified_init: bool = False,
    ) -> list[str]:
        """Prepare dataset splits (if not already split) and seed the initial labeled pool."""
        self.pool = dataset
        has_val = len(dataset.ids_in_state(SampleState.VALIDATION)) > 0
        has_test = len(dataset.ids_in_state(SampleState.TEST)) > 0
        if not has_val and not has_test and (val_size or test_size):
            dataset.split_train_val_test(val_size=val_size, test_size=test_size, seed=self.seed)

        existing_labeled = dataset.ids_in_state(SampleState.LABELED)
        if existing_labeled:
            initial_ids = existing_labeled
            self.budget.consume(initial_ids, enforce=False)
        else:
            initial_ids = dataset.seed_initial_labeled_pool(
                n_initial=self.initial_budget,
                seed=self.seed,
                stratified=stratified_init,
            )
            self.budget.consume(initial_ids, enforce=True)

        if self.tracker is not None:
            hw = detect_hardware().to_dict()
            self.experiment_id = self.tracker.start_experiment(
                dataset_fingerprint=dataset.fingerprint,
                strategy_name=self.strategy.name,
                model_config=self.model.get_config(),
                seed=self.seed,
                initial_budget=len(initial_ids),
                acquisition_batch_size=self.acquisition_batch_size,
                total_budget=self.total_budget,
                hardware_info=hw,
            )

        self.class_distribution_history.append(dataset.labeled_class_distribution())
        return initial_ids

    def _resolve_validation_data(
        self,
        validation_data: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if validation_data is not None:
            return validation_data
        if self.pool is not None and self.pool.ids_in_state(SampleState.VALIDATION):
            _, X_val, y_val = self.pool.get_evaluation_data(SampleState.VALIDATION)
            return X_val, y_val
        return None

    def _train_and_evaluate(
        self,
        val_data: tuple[np.ndarray, np.ndarray] | None,
        acq_duration_s: float = 0.0,
        selected_ids: list[str] | None = None,
        redundancy_info: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        assert self.pool is not None
        reset_peak_vram(self.model.capabilities.device)
        _, X_train, y_train = self.pool.get_labeled_data()
        train_stats = self.model.fit(
            X_train,
            y_train,
            validation_data=val_data,
            retrain_mode=self.retrain_mode,
            seed=self.seed + self.round_index,
        )

        if val_data is not None:
            X_eval, y_eval = val_data
        else:
            X_eval, y_eval = X_train, y_train

        y_pred = self.model.predict(X_eval)
        y_proba = self.model.predict_proba(X_eval) if self.model.capabilities.supports_proba else None
        eval_metrics = evaluate_predictions(y_eval, y_pred, y_proba=y_proba)

        ram_mb = get_process_rss_mb()
        vram_mb = get_peak_vram_mb(self.model.capabilities.device)
        self._peak_ram_mb = max(self._peak_ram_mb, ram_mb)
        self._peak_vram_mb = max(self._peak_vram_mb, vram_mb)

        record: dict[str, Any] = {
            "round_index": self.round_index,
            "labeled_count": len(X_train),
            "unlabeled_count": len(self.pool.ids_in_state(SampleState.UNLABELED)),
            "train_duration_s": train_stats["train_duration_s"],
            "acquisition_duration_s": round(acq_duration_s, 6),
            "peak_ram_mb": ram_mb,
            "peak_vram_mb": vram_mb,
            **eval_metrics,
        }
        if redundancy_info:
            record.update(redundancy_info)

        self.learning_curve.append(record)
        if self.tracker is not None:
            self.tracker.log_round(
                experiment_id=self.experiment_id,
                round_index=self.round_index,
                labeled_count=len(X_train),
                unlabeled_count=record["unlabeled_count"],
                selected_ids=selected_ids or [],
                train_metrics=train_stats,
                eval_metrics=eval_metrics,
                train_duration_s=train_stats["train_duration_s"],
                acquisition_duration_s=acq_duration_s,
                peak_ram_mb=ram_mb,
                peak_vram_mb=vram_mb,
            )
            self.save_checkpoint()
        return record

    def run(
        self,
        oracle: Oracle,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        max_rounds: int | None = None,
        early_stopping_patience: int | None = None,
        min_delta: float = 1e-4,
    ) -> ExperimentResult:
        """Execute the full iterative active learning loop until budget or stopping criteria."""
        if self.pool is None:
            raise DatasetValidationError("Call ActiveLearner.initialize(dataset) before run().")

        val_data = self._resolve_validation_data(validation_data)

        # Round 0: initial model evaluation (only if starting fresh)
        if self.round_index == 0 and not self.learning_curve:
            self._train_and_evaluate(val_data=val_data, acq_duration_s=0.0)

        best_val_acc = max(r["accuracy"] for r in self.learning_curve)
        no_improve = 0
        rounds_executed = 0

        while True:
            if self._paused:
                break
            if max_rounds is not None and rounds_executed >= max_rounds:
                break
            unlabeled = self.pool.get_unlabeled_data()
            allowance = self.budget.next_round_allowance(len(unlabeled.sample_ids))
            if allowance <= 0:
                break

            self.round_index += 1
            rounds_executed += 1

            _, X_labeled, y_labeled = self.pool.get_labeled_data()
            t_acq0 = time.perf_counter()
            acq_res = self.strategy.select(
                unlabeled=unlabeled,
                model=self.model,
                batch_size=allowance,
                labeled_features=X_labeled,
                labeled_labels=y_labeled,
                seed=self.seed + self.round_index,
            )
            selected_ids = acq_res.selected_ids[:allowance]
            if self.cost_aware_scoring and len(acq_res.all_scores) == len(unlabeled.sample_ids):
                adj = self.budget.adjust_scores_for_cost(list(unlabeled.sample_ids), acq_res.all_scores)
                order = np.argsort(-adj, kind="mergesort")[:allowance]
                selected_ids = [unlabeled.sample_ids[int(i)] for i in order]

            acq_duration = time.perf_counter() - t_acq0
            sel_features = self.pool.get_features_by_ids(selected_ids)
            redundancy = compute_batch_redundancy(sel_features)

            self.budget.consume(selected_ids, enforce=True)
            revealed = oracle.query(self.pool, selected_ids)
            self.pool.apply_annotations(revealed)
            self.round_selected_samples.append(selected_ids)
            self.class_distribution_history.append(self.pool.labeled_class_distribution())

            rec = self._train_and_evaluate(
                val_data=val_data,
                acq_duration_s=acq_duration,
                selected_ids=selected_ids,
                redundancy_info=redundancy,
            )

            # Stopping strictly uses validation metric, never final test split
            if early_stopping_patience is not None:
                if rec["accuracy"] > best_val_acc + min_delta:
                    best_val_acc = rec["accuracy"]
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= early_stopping_patience:
                        logger.info(
                            f"Early stopping at round {self.round_index} (no val improvement for {no_improve} rounds)."
                        )
                        break

        final_test_metrics: dict[str, Any] | None = None
        calibration_metrics: dict[str, Any] | None = None
        if self.pool.ids_in_state(SampleState.TEST):
            _, X_test, y_test = self.pool.get_evaluation_data(SampleState.TEST)
            y_test_pred = self.model.predict(X_test)
            y_test_proba = self.model.predict_proba(X_test) if self.model.capabilities.supports_proba else None
            final_test_metrics = evaluate_predictions(y_test, y_test_pred, y_proba=y_test_proba)
            if y_test_proba is not None:
                calibration_metrics = evaluate_uncertainty_calibration(y_test, y_test_proba)

        if self.tracker is not None:
            self.tracker.update_status(self.experiment_id, "paused" if self._paused else "completed")
            self.save_checkpoint()

        flat_selected = [sid for batch in self.round_selected_samples for sid in batch]
        summary = ActiveLearningEvaluator.summarize_curve(self.learning_curve)
        return ExperimentResult(
            experiment_id=self.experiment_id,
            strategy_name=self.strategy.name,
            model_name=self.model.name,
            seed=self.seed,
            learning_curve=self.learning_curve,
            selected_samples=flat_selected,
            round_selected_samples=self.round_selected_samples,
            summary=summary,
            final_test_metrics=final_test_metrics,
            calibration_metrics=calibration_metrics,
            class_distribution_history=self.class_distribution_history,
            peak_ram_mb=self._peak_ram_mb,
            peak_vram_mb=self._peak_vram_mb,
        )

    def pause(self) -> str | None:
        """Pause the active learning loop and persist checkpoint if tracker is configured."""
        self._paused = True
        if self.tracker is not None:
            self.tracker.update_status(self.experiment_id, "paused")
            return self.save_checkpoint()
        return None

    def save_checkpoint(self) -> str | None:
        """Persist pool state manifest, budget state, and round history for resumption."""
        if self.tracker is None or self.pool is None:
            return None
        payload = {
            "experiment_id": self.experiment_id,
            "strategy_name": self.strategy.name,
            "retrain_mode": self.retrain_mode,
            "seed": self.seed,
            "round_index": self.round_index,
            "pool_manifest": self.pool.export_state_manifest(),
            "budget_state": self.budget.to_state_dict(),
            "learning_curve": self.learning_curve,
            "round_selected_samples": self.round_selected_samples,
            "class_distribution_history": self.class_distribution_history,
        }
        return self.tracker.save_checkpoint(payload)

    @classmethod
    def resume(
        cls,
        run_dir: str | Path,
        dataset: DatasetPool,
        model: ModelAdapter,
        strategy: AcquisitionStrategy,
    ) -> ActiveLearner:
        """Restore an ActiveLearner from a verified checkpoint directory."""
        tracker = ExperimentTracker(run_dir)
        state = tracker.load_checkpoint()
        dataset.restore_state_manifest(state["pool_manifest"])

        bs = state["budget_state"]
        learner = cls(
            model=model,
            strategy=strategy,
            initial_budget=bs["initial_budget"],
            acquisition_batch_size=bs["per_round_budget"],
            total_budget=bs["total_budget"],
            retrain_mode=state["retrain_mode"],
            seed=state["seed"],
            tracker_dir=run_dir,
            cost_budget=bs.get("cost_budget"),
        )
        learner.pool = dataset
        learner.experiment_id = state["experiment_id"]
        learner.round_index = int(state["round_index"])
        learner.budget.restore_state_dict(bs)
        learner.learning_curve = list(state["learning_curve"])
        learner.round_selected_samples = list(state["round_selected_samples"])
        learner.class_distribution_history = list(state["class_distribution_history"])
        learner._paused = False

        # Re-fit model cleanly on currently restored LABELED pool to keep weights synced
        _, X_train, y_train = dataset.get_labeled_data()
        val_data = learner._resolve_validation_data(None)
        learner.model.fit(X_train, y_train, validation_data=val_data, retrain_mode="scratch", seed=learner.seed)
        return learner

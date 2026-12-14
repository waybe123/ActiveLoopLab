"""Tests for budget enforcement, annotation workflow, pause/resume, evaluation, and calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from activelooplab import (
    ActiveLearner,
    AnnotationError,
    AnnotationManager,
    BudgetExceededError,
    BudgetManager,
    EntropySampling,
    SampleState,
    SimulationOracle,
    SklearnAdapter,
    TemperatureScaler,
    compute_aulc,
    compute_label_efficiency,
    evaluate_uncertainty_calibration,
    expected_calibration_error,
    load_benchmark_dataset,
    samples_to_target,
)


def test_budget_manager_enforcement_and_cost_scoring() -> None:
    bm = BudgetManager(total_budget=10, initial_budget=4, per_round_budget=4, cost_budget=12.0)
    bm.consume(["s1", "s2", "s3", "s4"])
    assert bm.remaining_samples == 6
    assert bm.next_round_allowance(available_unlabeled=100) == 4

    adj = bm.adjust_scores_for_cost(["a", "b"], np.array([1.0, 1.0]))
    assert np.allclose(adj, [1.0, 1.0])

    with pytest.raises(BudgetExceededError):
        bm.consume(["x1", "x2", "x3", "x4", "x5", "x6", "x7"])


def test_annotation_manager_workflow_validation_and_rejection(tmp_path: Path) -> None:
    pool = load_benchmark_dataset("wine")
    pool.split_train_val_test(val_size=0.15, test_size=0.20, seed=42)
    unlabeled = pool.get_unlabeled_data()
    batch = list(unlabeled.sample_ids[:3])

    mgr = AnnotationManager(tmp_path / "ann")
    files = mgr.export_batch(pool, batch, round_index=1)
    assert files["csv"].is_file() and files["json"].is_file()
    assert len(mgr.pending_sample_ids()) == 3
    for sid in batch:
        assert pool.get_state(sid) == SampleState.PENDING_ANNOTATION

    # Missing label fails cleanly
    with pytest.raises(AnnotationError):
        mgr.import_annotations(pool, files["csv"])

    # Fill 2 valid labels + 1 rejected sample
    df = pd.read_csv(files["csv"], keep_default_na=False)
    df.loc[0, "label"] = "0"
    df.loc[1, "label"] = "1"
    df.loc[2, "status"] = "rejected"
    df.to_csv(files["csv"], index=False)

    summary = mgr.import_annotations(pool, files["csv"], allowed_labels=[0, 1, 2])
    assert summary["imported_count"] == 2
    assert summary["rejected_count"] == 1
    assert pool.get_state(batch[0]) == SampleState.LABELED
    assert pool.get_state(batch[2]) == SampleState.REJECTED


def test_pause_resume_consistency_and_retrain_modes(tmp_path: Path) -> None:
    pool = load_benchmark_dataset("digits")
    run_dir = tmp_path / "run_ckpt"
    learner = ActiveLearner(
        model=SklearnAdapter("logistic_regression", seed=42),
        strategy=EntropySampling(),
        initial_budget=60,
        acquisition_batch_size=20,
        total_budget=140,
        retrain_mode="scratch",
        seed=42,
        tracker_dir=run_dir,
    )
    learner.initialize(pool)
    res_part = learner.run(oracle=SimulationOracle(), max_rounds=2)
    assert len(res_part.learning_curve) == 3  # round 0 + 2 rounds
    assert res_part.learning_curve[-1]["labeled_count"] == 100

    # Resume on a fresh DatasetPool instance representing the same immutable dataset
    pool2 = load_benchmark_dataset("digits")
    resumed = ActiveLearner.resume(
        run_dir=run_dir,
        dataset=pool2,
        model=SklearnAdapter("logistic_regression", seed=42),
        strategy=EntropySampling(),
    )
    assert resumed.round_index == 2
    assert pool2.state_counts()["labeled"] == 100
    res_full = resumed.run(oracle=SimulationOracle())
    assert res_full.learning_curve[-1]["labeled_count"] == 140
    assert res_full.final_test_metrics is not None


def test_evaluation_and_calibration_correctness() -> None:
    # Exact trapezoidal AULC: (0.6 -> 0.8 -> 1.0) over [10, 20, 30] => average 0.8
    assert compute_aulc([10, 20, 30], [0.6, 0.8, 1.0]) == pytest.approx(0.8)
    assert samples_to_target([10, 20, 30], [0.6, 0.8, 1.0], target_score=0.95) == 30
    assert samples_to_target([10, 20, 30], [0.6, 0.8, 0.95], target_score=0.999) is None

    eff = compute_label_efficiency([10, 20], [0.7, 0.9], [10, 20, 40], [0.6, 0.75, 0.9], target_score=0.9)
    assert eff["efficiency_ratio"] == pytest.approx(2.0)
    assert eff["label_savings"] == 20

    eff_unreached = compute_label_efficiency([10, 20], [0.7, 0.8], [10, 20], [0.6, 0.7], target_score=0.95)
    assert eff_unreached["label_savings"] is None

    # Perfect calibration case: 4 samples predicted at confidence 0.75, 3 correct (0.75 accuracy)
    y_true = np.array([1, 1, 1, 0])
    y_prob = np.array([[0.25, 0.75]] * 4)
    ece = expected_calibration_error(y_true, y_prob, n_bins=5)
    assert ece["ece"] == pytest.approx(0.0, abs=1e-6)

    cal = evaluate_uncertainty_calibration(np.array([0, 1, 0, 1]), np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.1, 0.9]]))
    assert 0.0 <= cal["brier_score"] <= 2.0
    assert cal["error_detection_auroc"] == pytest.approx(1.0)

    scaler = TemperatureScaler()
    temp = scaler.fit(np.array([0, 1, 0, 1]), np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]]))
    assert 0.1 <= temp <= 10.0
    scaled = scaler.transform_proba(np.array([[0.8, 0.2]]))
    assert np.allclose(np.sum(scaled, axis=1), 1.0)

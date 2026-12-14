"""Tests for synthetic benchmark datasets, k-means diversity, outlier penalties, and retraining modes."""

from __future__ import annotations

import numpy as np

from activelooplab import (
    ActiveLearner,
    DiversitySampling,
    EntropySampling,
    OutlierPenalizedStrategy,
    SimulationOracle,
    SklearnAdapter,
    load_benchmark_dataset,
)
from activelooplab.datasets import (
    make_clustered_dataset,
    make_imbalanced_dataset,
    make_outlier_dataset,
    make_overlapping_boundaries_dataset,
)


def test_synthetic_datasets_and_outlier_diversity() -> None:
    for p in [
        make_overlapping_boundaries_dataset(n_samples=120, seed=1),
        make_clustered_dataset(n_samples=120, seed=2),
        make_imbalanced_dataset(n_samples=120, seed=3),
        make_outlier_dataset(n_inliers=100, n_outliers=20, seed=4),
    ]:
        assert p.total_samples == 120
        assert p.num_classes >= 2

    pool = make_clustered_dataset(n_samples=120, seed=7)
    pool.seed_initial_labeled_pool(n_initial=15, seed=7, stratified=True)
    _, X_lab, y_lab = pool.get_labeled_data()
    unlabeled = pool.get_unlabeled_data()

    model = SklearnAdapter("logistic_regression", seed=7)
    model.fit(X_lab, y_lab)

    km_res = DiversitySampling(mode="kmeans").select(unlabeled, model, batch_size=6, labeled_features=X_lab)
    assert len(km_res.selected_ids) == 6

    out_res = OutlierPenalizedStrategy(EntropySampling(), outlier_penalty=0.3).select(
        unlabeled, model, batch_size=6, labeled_features=X_lab
    )
    assert len(out_res.selected_ids) == 6


def test_warm_start_and_incremental_retraining() -> None:
    pool1 = load_benchmark_dataset("wine")
    l1 = ActiveLearner(
        model=SklearnAdapter("random_forest", model_params={"n_estimators": 20}, seed=42),
        strategy=EntropySampling(),
        initial_budget=30,
        acquisition_batch_size=15,
        total_budget=60,
        retrain_mode="warm_start",
        seed=42,
    )
    l1.initialize(pool1)
    r1 = l1.run(oracle=SimulationOracle())
    assert r1.learning_curve[-1]["labeled_count"] == 60

    pool2 = load_benchmark_dataset("wine")
    l2 = ActiveLearner(
        model=SklearnAdapter("sgd_classifier", seed=42),
        strategy=EntropySampling(),
        initial_budget=30,
        acquisition_batch_size=15,
        total_budget=60,
        retrain_mode="incremental",
        seed=42,
    )
    l2.initialize(pool2)
    r2 = l2.run(oracle=SimulationOracle())
    assert np.isfinite(r2.summary["aulc_accuracy"])

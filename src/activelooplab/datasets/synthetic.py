"""Controlled synthetic datasets for verifying active learning algorithms."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs, make_classification, make_moons

from activelooplab.datasets.pool import DatasetPool


def make_overlapping_boundaries_dataset(
    n_samples: int = 1000,
    n_features: int = 8,
    n_classes: int = 3,
    class_sep: float = 0.75,
    seed: int = 42,
) -> DatasetPool:
    """Create a synthetic dataset with overlapping class decision boundaries."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=min(2, n_features // 4),
        n_classes=n_classes,
        n_clusters_per_class=1,
        class_sep=class_sep,
        flip_y=0.03,
        random_state=seed,
    )
    return DatasetPool.from_arrays(
        X=X.astype(np.float32),
        y=y,
        class_names=[f"class_{i}" for i in range(n_classes)],
        hide_labels=True,
    )


def make_clustered_dataset(
    n_samples: int = 900,
    n_features: int = 6,
    centers: int = 6,
    cluster_std: float = 0.8,
    seed: int = 42,
) -> DatasetPool:
    """Create a multi-cluster synthetic dataset suitable for Core-Set & diversity tests."""
    X, cluster_y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=centers,
        cluster_std=cluster_std,
        random_state=seed,
    )
    y = cluster_y % 3
    return DatasetPool.from_arrays(
        X=X.astype(np.float32),
        y=y,
        class_names=["class_0", "class_1", "class_2"],
        hide_labels=True,
    )


def make_redundant_dataset(
    n_unique: int = 300,
    duplicates_per_cluster: int = 3,
    noise_scale: float = 0.01,
    seed: int = 42,
) -> DatasetPool:
    """Create a synthetic dataset containing near-duplicate redundant sample clusters."""
    rng = np.random.default_rng(seed)
    X_base, y_base = make_moons(n_samples=n_unique, noise=0.12, random_state=seed)
    xs = [X_base]
    ys = [y_base]
    for _ in range(duplicates_per_cluster - 1):
        xs.append(X_base + rng.normal(0.0, noise_scale, size=X_base.shape))
        ys.append(y_base)
    X = np.vstack(xs).astype(np.float32)
    y = np.concatenate(ys)
    return DatasetPool.from_arrays(X=X, y=y, class_names=["0", "1"], hide_labels=True)


def make_imbalanced_dataset(
    n_samples: int = 1000,
    minority_ratio: float = 0.06,
    n_features: int = 10,
    seed: int = 42,
) -> DatasetPool:
    """Create an imbalanced binary classification dataset for minority discovery tests."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=6,
        n_redundant=2,
        weights=[1.0 - minority_ratio, minority_ratio],
        flip_y=0.01,
        random_state=seed,
    )
    return DatasetPool.from_arrays(X=X.astype(np.float32), y=y, class_names=["majority", "minority"], hide_labels=True)


def make_outlier_dataset(
    n_inliers: int = 500,
    n_outliers: int = 35,
    n_features: int = 6,
    outlier_scale: float = 12.0,
    seed: int = 42,
) -> DatasetPool:
    """Create a synthetic dataset with injected feature-space outliers."""
    rng = np.random.default_rng(seed)
    X_in, y_in = make_classification(
        n_samples=n_inliers,
        n_features=n_features,
        n_informative=4,
        n_redundant=0,
        random_state=seed,
    )
    X_out = rng.normal(loc=outlier_scale, scale=2.0, size=(n_outliers, n_features))
    y_out = rng.integers(0, 2, size=n_outliers)
    X = np.vstack([X_in, X_out]).astype(np.float32)
    y = np.concatenate([y_in, y_out])
    return DatasetPool.from_arrays(X=X, y=y, class_names=["0", "1"], hide_labels=True)

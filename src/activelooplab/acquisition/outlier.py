"""Outlier detection, nearest-neighbor redundancy analysis, and penalized acquisition."""

from __future__ import annotations

import time

import numpy as np

from activelooplab.acquisition.base import (
    AcquisitionResult,
    AcquisitionStrategy,
    top_k_indices_deterministic,
)
from activelooplab.datasets.pool import SampleView
from activelooplab.models.base import ModelAdapter


def compute_knn_outlier_scores(
    X_query: np.ndarray,
    X_reference: np.ndarray,
    k: int = 5,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Compute mean k-nearest-neighbor Euclidean distance from each query sample to reference pool."""
    q = X_query.reshape(X_query.shape[0], -1).astype(np.float64)
    ref = X_reference.reshape(X_reference.shape[0], -1).astype(np.float64)
    k_eff = min(k, len(ref))
    if k_eff == 0:
        return np.zeros(len(q), dtype=np.float64)

    ref_sq = np.sum(ref ** 2, axis=1)[None, :]
    scores = np.zeros(len(q), dtype=np.float64)
    for start in range(0, len(q), chunk_size):
        qb = q[start : start + chunk_size]
        q_sq = np.sum(qb ** 2, axis=1, keepdims=True)
        d2 = np.maximum(q_sq + ref_sq - 2.0 * (qb @ ref.T), 0.0)
        dists = np.sqrt(d2)
        part = np.partition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
        scores[start : start + chunk_size] = np.mean(part, axis=1)
    return scores


def compute_batch_redundancy(selected_features: np.ndarray, similarity_threshold: float = 0.98) -> dict[str, float]:
    """Measure pairwise cosine similarity and near-duplicate fraction within a selected batch."""
    n = len(selected_features)
    if n < 2:
        return {"mean_pairwise_cosine": 0.0, "near_duplicate_pair_ratio": 0.0}
    flat = selected_features.reshape(n, -1).astype(np.float64)
    norms = np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    unit = flat / norms
    sim = unit @ unit.T
    triu = sim[np.triu_indices(n, k=1)]
    return {
        "mean_pairwise_cosine": round(float(np.mean(triu)), 6),
        "near_duplicate_pair_ratio": round(float(np.mean(triu >= similarity_threshold)), 6),
    }


class OutlierPenalizedStrategy(AcquisitionStrategy):
    """Wraps any base strategy and applies a configurable feature-space k-NN outlier penalty.

    Note: Penalizing outliers reduces noisy/corrupted acquisitions, but carries the risk of
    suppressing rare valid minority examples in imbalanced regimes.
    """

    def __init__(
        self,
        base_strategy: AcquisitionStrategy,
        outlier_penalty: float = 0.3,
        knn_k: int = 5,
    ) -> None:
        super().__init__(chunk_size=base_strategy.chunk_size, eps=base_strategy.eps)
        self.base_strategy = base_strategy
        self.outlier_penalty = outlier_penalty
        self.knn_k = knn_k
        self.name = f"{base_strategy.name}+outlier_penalized"

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        t_start = time.perf_counter()
        base_res = self.base_strategy.select(
            unlabeled=unlabeled,
            model=model,
            batch_size=len(unlabeled.sample_ids),
            labeled_features=labeled_features,
            labeled_labels=labeled_labels,
            seed=seed,
        )
        raw_scores = base_res.all_scores
        s_norm = (raw_scores - np.min(raw_scores)) / max(float(np.max(raw_scores) - np.min(raw_scores)), 1e-12)

        ref = unlabeled.features
        knn_dist = compute_knn_outlier_scores(unlabeled.features, ref, k=self.knn_k + 1)
        d_norm = (knn_dist - np.min(knn_dist)) / max(float(np.max(knn_dist) - np.min(knn_dist)), 1e-12)

        adjusted = s_norm - self.outlier_penalty * d_norm
        t_scored = time.perf_counter()
        selected = top_k_indices_deterministic(adjusted, batch_size)
        return self._build_result(
            unlabeled,
            selected,
            adjusted,
            t_start,
            t_scored,
            metadata={"base_strategy": self.base_strategy.name, "outlier_penalty": self.outlier_penalty},
        )

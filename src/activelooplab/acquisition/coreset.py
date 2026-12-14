"""Core-Set greedy k-center acquisition with chunked Euclidean/Cosine distance computation."""

from __future__ import annotations

import time

import numpy as np

from activelooplab.acquisition.base import AcquisitionResult, AcquisitionStrategy
from activelooplab.datasets.pool import SampleView
from activelooplab.embeddings.engine import FeatureEmbeddingEngine
from activelooplab.models.base import ModelAdapter


def _chunked_min_distances_to_centers(
    X: np.ndarray,
    centers: np.ndarray,
    metric: str,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Compute minimum distance from each row in ``X`` to any row in ``centers`` without dense N^2 matrix."""
    n = X.shape[0]
    min_dists = np.full(n, np.inf, dtype=np.float64)
    if len(centers) == 0:
        return min_dists

    if metric == "cosine":
        c_norms = np.linalg.norm(centers, axis=1, keepdims=True)
        c_unit = centers / np.maximum(c_norms, 1e-12)
        for start in range(0, n, chunk_size):
            xb = X[start : start + chunk_size]
            x_norms = np.linalg.norm(xb, axis=1, keepdims=True)
            x_unit = xb / np.maximum(x_norms, 1e-12)
            for c_start in range(0, len(c_unit), chunk_size):
                cb = c_unit[c_start : c_start + chunk_size]
                sim = np.clip(x_unit @ cb.T, -1.0, 1.0)
                dist = 1.0 - sim
                min_dists[start : start + chunk_size] = np.minimum(
                    min_dists[start : start + chunk_size],
                    np.min(dist, axis=1),
                )
        return np.maximum(min_dists, 0.0)

    # Euclidean distance using ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c (clipped >= 0)
    c_sq = np.sum(centers.astype(np.float64) ** 2, axis=1)
    for start in range(0, n, chunk_size):
        xb = X[start : start + chunk_size].astype(np.float64)
        x_sq = np.sum(xb ** 2, axis=1, keepdims=True)
        for c_start in range(0, len(centers), chunk_size):
            cb = centers[c_start : c_start + chunk_size].astype(np.float64)
            cs = c_sq[c_start : c_start + chunk_size][None, :]
            d2 = np.maximum(x_sq + cs - 2.0 * (xb @ cb.T), 0.0)
            min_dists[start : start + chunk_size] = np.minimum(
                min_dists[start : start + chunk_size],
                np.sqrt(np.min(d2, axis=1)),
            )
    return min_dists


def _distances_to_single_point(X: np.ndarray, center: np.ndarray, metric: str) -> np.ndarray:
    """Compute distance vector from every row in ``X`` to one center vector."""
    if metric == "cosine":
        c_norm = max(float(np.linalg.norm(center)), 1e-12)
        x_norms = np.maximum(np.linalg.norm(X, axis=1), 1e-12)
        sim = np.clip((X @ center) / (x_norms * c_norm), -1.0, 1.0)
        return np.maximum(1.0 - sim, 0.0)
    diff = X.astype(np.float64) - center.astype(np.float64)
    return np.linalg.norm(diff, axis=1)


def greedy_k_center_select(
    unlabeled_emb: np.ndarray,
    labeled_emb: np.ndarray | None,
    batch_size: int,
    metric: str = "euclidean",
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy k-center (Sener & Savarese, 2018) returning ``(selected_indices, initial_min_dists)``."""
    n = unlabeled_emb.shape[0]
    k = min(batch_size, n)
    if k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    if labeled_emb is not None and len(labeled_emb) > 0:
        min_dists = _chunked_min_distances_to_centers(
            unlabeled_emb, labeled_emb, metric=metric, chunk_size=chunk_size
        )
    else:
        # Start from the point farthest from the dataset centroid for determinism
        centroid = np.mean(unlabeled_emb, axis=0)
        min_dists = _distances_to_single_point(unlabeled_emb, centroid, metric=metric)

    initial_scores = min_dists.copy()
    selected: list[int] = []
    selected_mask = np.zeros(n, dtype=bool)

    for _ in range(k):
        masked_dists = np.where(selected_mask, -1.0, min_dists)
        next_idx = int(np.argmax(masked_dists))
        selected.append(next_idx)
        selected_mask[next_idx] = True
        new_dists = _distances_to_single_point(unlabeled_emb, unlabeled_emb[next_idx], metric=metric)
        min_dists = np.minimum(min_dists, new_dists)

    return np.asarray(selected, dtype=np.int64), initial_scores


class CoreSetSampling(AcquisitionStrategy):
    """Greedy k-center Core-Set selection over model or raw feature embeddings."""

    name = "coreset"

    def __init__(
        self,
        metric: str = "euclidean",
        embedding_mode: str = "model",
        chunk_size: int = 2048,
    ) -> None:
        super().__init__(chunk_size=chunk_size)
        if metric not in {"euclidean", "cosine"}:
            raise ValueError("metric must be 'euclidean' or 'cosine'.")
        self.metric = metric
        self.embedding_engine = FeatureEmbeddingEngine(mode=embedding_mode)

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        del labeled_labels, seed
        t_start = time.perf_counter()

        labeled_emb: np.ndarray | None = None
        if labeled_features is not None and len(labeled_features) > 0:
            labeled_emb = self.embedding_engine.fit_transform_allowed(
                labeled_features, model=model
            )
        else:
            self.embedding_engine.fit_transform_allowed(unlabeled.features, model=model)

        unlabeled_emb = self.embedding_engine.transform(
            unlabeled.features, sample_ids=unlabeled.sample_ids, model=model
        )
        t_scored = time.perf_counter()

        selected, initial_scores = greedy_k_center_select(
            unlabeled_emb=unlabeled_emb,
            labeled_emb=labeled_emb,
            batch_size=batch_size,
            metric=self.metric,
            chunk_size=self.chunk_size,
        )
        return AcquisitionResult(
            selected_ids=[unlabeled.sample_ids[int(i)] for i in selected],
            selected_scores=[float(initial_scores[int(i)]) for i in selected],
            all_scores=initial_scores,
            scoring_duration_s=round(t_scored - t_start, 6),
            selection_duration_s=round(time.perf_counter() - t_scored, 6),
            strategy_name=self.name,
            metadata={"metric": self.metric, "embedding_dim": int(unlabeled_emb.shape[1])},
        )

"""Diversity-aware acquisition: uncertainty-weighted diversity, k-means, and redundancy filtering."""

from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from activelooplab.acquisition.base import (
    AcquisitionResult,
    AcquisitionStrategy,
    batched_predict_proba,
)
from activelooplab.acquisition.coreset import _distances_to_single_point
from activelooplab.acquisition.uncertainty import score_entropy
from activelooplab.datasets.pool import SampleView
from activelooplab.embeddings.engine import FeatureEmbeddingEngine
from activelooplab.exceptions import ModelCapabilityError
from activelooplab.models.base import ModelAdapter


class DiversitySampling(AcquisitionStrategy):
    """Balances predictive uncertainty with embedding diversity and redundancy filtering.

    Modes:
    - ``uncertainty_diversity``: iterative greedy MMR selection maximizing
      ``alpha * norm_uncertainty + (1 - alpha) * norm_min_dist_to_selected`` while skipping
      near-duplicates exceeding cosine similarity ``redundancy_threshold``.
    - ``kmeans``: MiniBatchKMeans clustering into ``batch_size`` clusters and picking the
      closest (or uncertainty-weighted closest) representative per cluster.
    """

    name = "diversity"

    def __init__(
        self,
        mode: str = "uncertainty_diversity",
        uncertainty_weight: float = 0.5,
        redundancy_threshold: float = 0.995,
        metric: str = "cosine",
        embedding_mode: str = "model",
        chunk_size: int = 2048,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(chunk_size=chunk_size, eps=eps)
        if mode not in {"uncertainty_diversity", "kmeans"}:
            raise ValueError("mode must be 'uncertainty_diversity' or 'kmeans'.")
        if not 0.0 <= uncertainty_weight <= 1.0:
            raise ValueError("uncertainty_weight must be in [0, 1].")
        self.mode = mode
        self.uncertainty_weight = uncertainty_weight
        self.redundancy_threshold = redundancy_threshold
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
        del labeled_labels
        t_start = time.perf_counter()
        n = len(unlabeled.sample_ids)
        k = min(batch_size, n)

        if labeled_features is not None and len(labeled_features) > 0:
            self.embedding_engine.fit_transform_allowed(labeled_features, model=model)
        else:
            self.embedding_engine.fit_transform_allowed(unlabeled.features, model=model)
        emb = self.embedding_engine.transform(unlabeled.features, sample_ids=unlabeled.sample_ids, model=model)

        if model is not None and model.is_fitted and model.capabilities.supports_proba:
            probs = batched_predict_proba(model, unlabeled.features, chunk_size=self.chunk_size)
            unc = score_entropy(probs, normalize=True, eps=self.eps)
        elif self.mode == "kmeans":
            unc = np.ones(n, dtype=np.float64)
        else:
            raise ModelCapabilityError(
                "DiversitySampling in 'uncertainty_diversity' mode requires a fitted probabilistic model."
            )

        t_scored = time.perf_counter()
        if k == 0:
            return self._build_result(unlabeled, np.empty(0, dtype=np.int64), unc, t_start, t_scored)

        if self.mode == "kmeans":
            km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3)
            labels = km.fit_predict(emb)
            selected: list[int] = []
            used = set()
            for c in range(k):
                members = np.where(labels == c)[0]
                if len(members) == 0:
                    continue
                dists = np.linalg.norm(emb[members] - km.cluster_centers_[c], axis=1)
                # Prefer close to centroid, mildly boosted by uncertainty
                combined = dists / (np.max(dists) + 1e-12) - self.uncertainty_weight * unc[members]
                pick = int(members[int(np.argmin(combined))])
                if pick not in used:
                    selected.append(pick)
                    used.add(pick)
            if len(selected) < k:
                rem = [i for i in np.argsort(-unc) if int(i) not in used]
                selected.extend(int(i) for i in rem[: k - len(selected)])
            return self._build_result(
                unlabeled,
                np.asarray(selected[:k], dtype=np.int64),
                unc,
                t_start,
                t_scored,
                metadata={"mode": self.mode, "uncertainty_weight": self.uncertainty_weight},
            )

        # Greedy uncertainty-diversity selection with redundancy filtering
        unc_norm = (unc - np.min(unc)) / max(float(np.max(unc) - np.min(unc)), 1e-12)
        emb_norms = np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        emb_unit = emb / emb_norms

        selected_idx: list[int] = []
        selected_mask = np.zeros(n, dtype=bool)
        min_dist = np.full(n, np.inf, dtype=np.float64)
        max_sim = np.full(n, -1.0, dtype=np.float64)

        first = int(np.argmax(unc_norm))
        selected_idx.append(first)
        selected_mask[first] = True
        min_dist = _distances_to_single_point(emb, emb[first], metric=self.metric)
        max_sim = emb_unit @ emb_unit[first]

        for _ in range(1, k):
            d_norm = min_dist / max(float(np.max(min_dist)), 1e-12)
            combined = self.uncertainty_weight * unc_norm + (1.0 - self.uncertainty_weight) * d_norm
            # Penalize redundant near-duplicates
            redundant = max_sim >= self.redundancy_threshold
            candidate_scores = np.where(selected_mask, -1e9, combined)
            if not np.all(redundant | selected_mask):
                candidate_scores = np.where(redundant, candidate_scores - 10.0, candidate_scores)
            pick = int(np.argmax(candidate_scores))
            selected_idx.append(pick)
            selected_mask[pick] = True
            d_new = _distances_to_single_point(emb, emb[pick], metric=self.metric)
            min_dist = np.minimum(min_dist, d_new)
            max_sim = np.maximum(max_sim, emb_unit @ emb_unit[pick])

        return self._build_result(
            unlabeled,
            np.asarray(selected_idx, dtype=np.int64),
            unc,
            t_start,
            t_scored,
            metadata={
                "mode": self.mode,
                "uncertainty_weight": self.uncertainty_weight,
                "redundancy_threshold": self.redundancy_threshold,
            },
        )

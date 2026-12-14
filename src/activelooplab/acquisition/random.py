"""Uniform random sampling baseline (without replacement)."""

from __future__ import annotations

import time

import numpy as np

from activelooplab.acquisition.base import AcquisitionResult, AcquisitionStrategy
from activelooplab.datasets.pool import SampleView
from activelooplab.models.base import ModelAdapter


class RandomSampling(AcquisitionStrategy):
    """Uniform random acquisition baseline without replacement."""

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        super().__init__()
        self.default_seed = seed

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        del model, labeled_features, labeled_labels
        t_start = time.perf_counter()
        n = len(unlabeled.sample_ids)
        k = min(batch_size, n)
        use_seed = seed if self.default_seed is None else self.default_seed
        rng = np.random.default_rng(use_seed)
        scores = rng.random(n, dtype=np.float64)
        t_scored = time.perf_counter()
        chosen = rng.choice(n, size=k, replace=False) if k > 0 else np.empty(0, dtype=np.int64)
        return self._build_result(
            unlabeled=unlabeled,
            selected_indices=np.sort(chosen),
            scores=scores,
            t_start=t_start,
            t_scored=t_scored,
            metadata={"seed": use_seed},
        )

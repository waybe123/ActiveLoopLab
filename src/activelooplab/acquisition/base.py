"""Base classes and shared probability/selection helpers for acquisition strategies."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from activelooplab.datasets.pool import SampleView
from activelooplab.models.base import ModelAdapter


def normalize_probabilities(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Clip and row-normalize class probabilities for numerical stability."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([1.0 - arr, arr])
    arr = np.clip(arr, eps, 1.0)
    row_sums = np.sum(arr, axis=1, keepdims=True)
    row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
    return arr / row_sums


def top_k_indices_deterministic(scores: np.ndarray, batch_size: int) -> np.ndarray:
    """Select top ``batch_size`` indices sorted descending by score with stable tie-breaking."""
    n = len(scores)
    k = min(batch_size, n)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    # Lexicographic sort: primary = -scores, secondary = index ascending (for reproducible ties)
    indices = np.arange(n, dtype=np.int64)
    order = np.lexsort((indices, -np.asarray(scores, dtype=np.float64)))
    return order[:k]


def batched_predict_proba(model: ModelAdapter, X: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    """Score large unlabeled pools in bounded chunks to avoid memory spikes."""
    n = len(X)
    if n <= chunk_size:
        return model.predict_proba(X)
    chunks = [model.predict_proba(X[i : i + chunk_size]) for i in range(0, n, chunk_size)]
    return np.vstack(chunks)


@dataclass
class AcquisitionResult:
    """Structured output returned by an AcquisitionStrategy."""

    selected_ids: list[str]
    selected_scores: list[float]
    all_scores: np.ndarray
    scoring_duration_s: float
    selection_duration_s: float
    strategy_name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_duration_s(self) -> float:
        return self.scoring_duration_s + self.selection_duration_s


class AcquisitionStrategy(ABC):
    """Abstract base class for active learning sample selection strategies."""

    name: str = "base"

    def __init__(self, chunk_size: int = 2048, eps: float = 1e-12) -> None:
        self.chunk_size = chunk_size
        self.eps = eps

    @abstractmethod
    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        """Score unlabeled samples (without label access) and select ``batch_size`` sample IDs."""

    def _build_result(
        self,
        unlabeled: SampleView,
        selected_indices: np.ndarray,
        scores: np.ndarray,
        t_start: float,
        t_scored: float,
        metadata: dict[str, Any] | None = None,
    ) -> AcquisitionResult:
        t_end = time.perf_counter()
        sel_ids = [unlabeled.sample_ids[int(i)] for i in selected_indices]
        sel_scores = [float(scores[int(i)]) for i in selected_indices]
        return AcquisitionResult(
            selected_ids=sel_ids,
            selected_scores=sel_scores,
            all_scores=scores,
            scoring_duration_s=round(t_scored - t_start, 6),
            selection_duration_s=round(t_end - t_scored, 6),
            strategy_name=self.name,
            metadata=metadata or {},
        )

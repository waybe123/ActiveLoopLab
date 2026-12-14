"""Uncertainty sampling strategies: Least Confidence, Margin, and Predictive Entropy."""

from __future__ import annotations

import time

import numpy as np

from activelooplab.acquisition.base import (
    AcquisitionResult,
    AcquisitionStrategy,
    batched_predict_proba,
    normalize_probabilities,
    top_k_indices_deterministic,
)
from activelooplab.datasets.pool import SampleView
from activelooplab.exceptions import ModelCapabilityError
from activelooplab.models.base import ModelAdapter


def score_least_confidence(
    probs: np.ndarray,
    normalize: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute least confidence uncertainty score ``1 - max_c p(y=c|x)``.

    When ``normalize=True`` and ``C > 1``, scales by ``C / (C - 1)`` so scores lie in ``[0, 1]``.
    """
    p = normalize_probabilities(probs, eps=eps)
    n_classes = p.shape[1]
    max_p = np.max(p, axis=1)
    score = 1.0 - max_p
    if normalize and n_classes > 1:
        score = score * (n_classes / (n_classes - 1.0))
    return np.clip(score, 0.0, 1.0)


def score_margin(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute margin uncertainty ``1 - (p_(1) - p_(2))`` where ``p_(1), p_(2)`` are top-2 probs."""
    p = normalize_probabilities(probs, eps=eps)
    if p.shape[1] < 2:
        return np.zeros(p.shape[0], dtype=np.float64)
    part = np.sort(p, axis=1)
    margin = part[:, -1] - part[:, -2]
    return np.clip(1.0 - margin, 0.0, 1.0)


def score_entropy(
    probs: np.ndarray,
    normalize: bool = False,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute Shannon predictive entropy ``-sum_c p_c log(p_c)`` per sample."""
    p = normalize_probabilities(probs, eps=eps)
    ent = -np.sum(p * np.log(p), axis=1)
    ent = np.maximum(ent, 0.0)
    if normalize and p.shape[1] > 1:
        ent = ent / np.log(float(p.shape[1]))
    return ent


class LeastConfidenceSampling(AcquisitionStrategy):
    """Prioritize samples where the model's highest predicted class probability is lowest."""

    name = "least_confidence"

    def __init__(self, normalize: bool = True, chunk_size: int = 2048, eps: float = 1e-12) -> None:
        super().__init__(chunk_size=chunk_size, eps=eps)
        self.normalize = normalize

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        del labeled_features, labeled_labels, seed
        if model is None or not model.is_fitted:
            raise ModelCapabilityError("LeastConfidenceSampling requires a fitted ModelAdapter.")
        model.require_capability("supports_proba", "LeastConfidenceSampling")

        t_start = time.perf_counter()
        probs = batched_predict_proba(model, unlabeled.features, chunk_size=self.chunk_size)
        scores = score_least_confidence(probs, normalize=self.normalize, eps=self.eps)
        t_scored = time.perf_counter()
        selected = top_k_indices_deterministic(scores, batch_size)
        return self._build_result(unlabeled, selected, scores, t_start, t_scored)


class MarginSampling(AcquisitionStrategy):
    """Prioritize samples near decision boundaries with minimal top-2 probability margin."""

    name = "margin"

    def __init__(self, chunk_size: int = 2048, eps: float = 1e-12) -> None:
        super().__init__(chunk_size=chunk_size, eps=eps)

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        del labeled_features, labeled_labels, seed
        if model is None or not model.is_fitted:
            raise ModelCapabilityError("MarginSampling requires a fitted ModelAdapter.")
        model.require_capability("supports_proba", "MarginSampling")

        t_start = time.perf_counter()
        probs = batched_predict_proba(model, unlabeled.features, chunk_size=self.chunk_size)
        scores = score_margin(probs, eps=self.eps)
        t_scored = time.perf_counter()
        selected = top_k_indices_deterministic(scores, batch_size)
        return self._build_result(unlabeled, selected, scores, t_start, t_scored)


class EntropySampling(AcquisitionStrategy):
    """Prioritize samples maximizing Shannon entropy of predicted class distributions."""

    name = "entropy"

    def __init__(self, normalize: bool = False, chunk_size: int = 2048, eps: float = 1e-12) -> None:
        super().__init__(chunk_size=chunk_size, eps=eps)
        self.normalize = normalize

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        del labeled_features, labeled_labels, seed
        if model is None or not model.is_fitted:
            raise ModelCapabilityError("EntropySampling requires a fitted ModelAdapter.")
        model.require_capability("supports_proba", "EntropySampling")

        t_start = time.perf_counter()
        probs = batched_predict_proba(model, unlabeled.features, chunk_size=self.chunk_size)
        scores = score_entropy(probs, normalize=self.normalize, eps=self.eps)
        t_scored = time.perf_counter()
        selected = top_k_indices_deterministic(scores, batch_size)
        return self._build_result(unlabeled, selected, scores, t_start, t_scored)

"""Bayesian Active Learning: Monte Carlo Dropout Uncertainty and BALD Mutual Information."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from activelooplab.acquisition.base import (
    AcquisitionResult,
    AcquisitionStrategy,
    normalize_probabilities,
    top_k_indices_deterministic,
)
from activelooplab.datasets.pool import SampleView
from activelooplab.exceptions import ModelCapabilityError
from activelooplab.models.base import ModelAdapter
from activelooplab.models.committee import CommitteeEnsemble


@dataclass(frozen=True)
class MCDropoutStats:
    """Summary uncertainty statistics computed over ``T`` stochastic forward passes."""

    predictive_mean: np.ndarray  # (N, C)
    predictive_variance: np.ndarray  # (N,) summed across classes
    predictive_entropy: np.ndarray  # (N,) H(E[p])
    expected_entropy: np.ndarray  # (N,) E[H(p)]
    bald_mutual_info: np.ndarray  # (N,) H(E[p]) - E[H(p)]


def compute_mc_dropout_statistics(mc_probs: np.ndarray, eps: float = 1e-12) -> MCDropoutStats:
    """Compute predictive mean, variance, entropy, expected entropy, and BALD MI from ``(T, N, C)``."""
    arr = np.asarray(mc_probs, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D probability tensor (T, N, C), got shape {arr.shape}.")
    t_passes, n_samples, n_classes = arr.shape
    cleaned = np.stack(
        [normalize_probabilities(arr[t], eps=eps) for t in range(t_passes)],
        axis=0,
    )
    mean_p = np.mean(cleaned, axis=0)  # (N, C)
    mean_p = normalize_probabilities(mean_p, eps=eps)

    var_per_class = np.var(cleaned, axis=0)  # (N, C)
    pred_var = np.sum(var_per_class, axis=1)  # (N,)

    pred_ent = -np.sum(mean_p * np.log(mean_p), axis=1)  # (N,)
    pass_ent = -np.sum(cleaned * np.log(cleaned), axis=2)  # (T, N)
    exp_ent = np.mean(pass_ent, axis=0)  # (N,)

    bald = np.maximum(pred_ent - exp_ent, 0.0)
    return MCDropoutStats(
        predictive_mean=mean_p,
        predictive_variance=pred_var,
        predictive_entropy=np.maximum(pred_ent, 0.0),
        expected_entropy=np.maximum(exp_ent, 0.0),
        bald_mutual_info=bald,
    )


def compute_bald_scores(mc_probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return BALD mutual information acquisition scores for tensor ``(T, N, C)``."""
    return compute_mc_dropout_statistics(mc_probs, eps=eps).bald_mutual_info


class MCDropoutEntropySampling(AcquisitionStrategy):
    """Acquisition using MC Dropout predictive entropy or predictive variance."""

    name = "mc_dropout_entropy"

    def __init__(
        self,
        n_passes: int = 20,
        criterion: str = "entropy",
        chunk_size: int = 2048,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(chunk_size=chunk_size, eps=eps)
        if criterion not in {"entropy", "variance"}:
            raise ValueError("criterion must be 'entropy' or 'variance'.")
        self.n_passes = n_passes
        self.criterion = criterion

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
            raise ModelCapabilityError("MCDropoutEntropySampling requires a fitted ModelAdapter.")
        model.require_capability("supports_mc_dropout", "MCDropoutEntropySampling")

        t_start = time.perf_counter()
        mc_probs = model.predict_mc_dropout(unlabeled.features, n_passes=self.n_passes)
        stats = compute_mc_dropout_statistics(mc_probs, eps=self.eps)
        scores = stats.predictive_entropy if self.criterion == "entropy" else stats.predictive_variance
        t_scored = time.perf_counter()
        selected = top_k_indices_deterministic(scores, batch_size)
        return self._build_result(
            unlabeled,
            selected,
            scores,
            t_start,
            t_scored,
            metadata={"n_passes": self.n_passes, "criterion": self.criterion},
        )


class BALDSampling(AcquisitionStrategy):
    """Bayesian Active Learning by Disagreement (Houlsby et al., 2011).

    Computes mutual information ``I(y; w | x) = H(E_w[p(y|x,w)]) - E_w[H(p(y|x,w))]``
    using either MC Dropout stochastic forward passes (default when supported) or a
    ``CommitteeEnsemble`` of trained models.
    """

    name = "bald"

    def __init__(
        self,
        n_passes: int = 20,
        committee_size: int = 5,
        chunk_size: int = 2048,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(chunk_size=chunk_size, eps=eps)
        self.n_passes = n_passes
        self.committee_size = committee_size

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        if model is None or not model.is_fitted:
            raise ModelCapabilityError("BALDSampling requires a fitted ModelAdapter.")

        t_start = time.perf_counter()
        source = "mc_dropout"
        if model.capabilities.supports_mc_dropout:
            mc_probs = model.predict_mc_dropout(unlabeled.features, n_passes=self.n_passes)
        else:
            if labeled_features is None or labeled_labels is None:
                raise ModelCapabilityError(
                    "Model does not support MC Dropout and labeled training data was not provided "
                    "to construct an ensemble BALD approximation."
                )
            source = "bootstrap_ensemble"
            committee = CommitteeEnsemble.from_base_model(
                base_model=model,
                n_members=self.committee_size,
                mode="bootstrap",
                seed=seed,
            )
            committee.fit(labeled_features, labeled_labels)
            mc_probs = committee.predict_proba_members(unlabeled.features)

        stats = compute_mc_dropout_statistics(mc_probs, eps=self.eps)
        scores = stats.bald_mutual_info
        t_scored = time.perf_counter()
        selected = top_k_indices_deterministic(scores, batch_size)
        return self._build_result(
            unlabeled,
            selected,
            scores,
            t_start,
            t_scored,
            metadata={
                "source": source,
                "mean_predictive_entropy": float(np.mean(stats.predictive_entropy)),
                "mean_expected_entropy": float(np.mean(stats.expected_entropy)),
                "mean_bald_mi": float(np.mean(stats.bald_mutual_info)),
            },
        )

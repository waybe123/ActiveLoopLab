"""Active learning acquisition strategy implementations."""

from activelooplab.acquisition.badge import BADGESampling, kmeans_pp_select
from activelooplab.acquisition.base import AcquisitionResult, AcquisitionStrategy
from activelooplab.acquisition.bayesian import (
    BALDSampling,
    MCDropoutEntropySampling,
    MCDropoutStats,
    compute_bald_scores,
    compute_mc_dropout_statistics,
)
from activelooplab.acquisition.committee import (
    QueryByCommittee,
    score_jensen_shannon_divergence,
    score_prediction_disagreement,
    score_vote_entropy,
)
from activelooplab.acquisition.coreset import CoreSetSampling, greedy_k_center_select
from activelooplab.acquisition.diversity import DiversitySampling
from activelooplab.acquisition.outlier import (
    OutlierPenalizedStrategy,
    compute_batch_redundancy,
    compute_knn_outlier_scores,
)
from activelooplab.acquisition.random import RandomSampling
from activelooplab.acquisition.uncertainty import (
    EntropySampling,
    LeastConfidenceSampling,
    MarginSampling,
    score_entropy,
    score_least_confidence,
    score_margin,
)

__all__ = [
    "AcquisitionResult",
    "AcquisitionStrategy",
    "BADGESampling",
    "BALDSampling",
    "CoreSetSampling",
    "DiversitySampling",
    "EntropySampling",
    "LeastConfidenceSampling",
    "MCDropoutEntropySampling",
    "MCDropoutStats",
    "MarginSampling",
    "OutlierPenalizedStrategy",
    "QueryByCommittee",
    "RandomSampling",
    "compute_bald_scores",
    "compute_batch_redundancy",
    "compute_knn_outlier_scores",
    "compute_mc_dropout_statistics",
    "greedy_k_center_select",
    "kmeans_pp_select",
    "score_entropy",
    "score_jensen_shannon_divergence",
    "score_least_confidence",
    "score_margin",
    "score_prediction_disagreement",
    "score_vote_entropy",
]

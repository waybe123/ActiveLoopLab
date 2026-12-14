"""Evaluation, calibration, and reporting exports."""

from activelooplab.evaluation.calibration import (
    TemperatureScaler,
    brier_score,
    error_detection_auroc,
    evaluate_uncertainty_calibration,
    expected_calibration_error,
    negative_log_likelihood,
    risk_coverage_curve,
)
from activelooplab.evaluation.metrics import (
    ActiveLearningEvaluator,
    compute_aulc,
    compute_label_efficiency,
    evaluate_predictions,
    samples_to_target,
)
from activelooplab.evaluation.reporting import generate_benchmark_reports

__all__ = [
    "ActiveLearningEvaluator",
    "TemperatureScaler",
    "brier_score",
    "compute_aulc",
    "compute_label_efficiency",
    "error_detection_auroc",
    "evaluate_predictions",
    "evaluate_uncertainty_calibration",
    "expected_calibration_error",
    "generate_benchmark_reports",
    "negative_log_likelihood",
    "risk_coverage_curve",
    "samples_to_target",
]

"""Uncertainty evaluation: ECE, Brier score, NLL, error AUROC, risk-coverage, and validation scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from activelooplab.acquisition.base import normalize_probabilities
from activelooplab.acquisition.uncertainty import score_entropy


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    probs = normalize_probabilities(y_proba)
    yt = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float | int]] = []
    n = len(yt)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(correct[mask]))
            ece += (count / float(n)) * abs(avg_acc - avg_conf)
        else:
            avg_conf = float((lo + hi) / 2.0)
            avg_acc = 0.0
        bins_out.append(
            {
                "bin_lower": round(float(lo), 4),
                "bin_upper": round(float(hi), 4),
                "count": count,
                "avg_confidence": round(avg_conf, 6),
                "avg_accuracy": round(avg_acc, 6),
            }
        )

    return {"ece": round(float(ece), 6), "bins": bins_out}


def brier_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Compute multiclass Brier score ``mean_i sum_c (p_{i,c} - y_{i,c})^2``."""
    probs = normalize_probabilities(y_proba)
    yt = np.asarray(y_true, dtype=np.int64)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(yt)), yt] = 1.0
    return round(float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))), 6)


def negative_log_likelihood(y_true: np.ndarray, y_proba: np.ndarray, eps: float = 1e-12) -> float:
    """Compute cross-entropy Negative Log-Likelihood."""
    probs = normalize_probabilities(y_proba, eps=eps)
    yt = np.asarray(y_true, dtype=np.int64)
    chosen = np.clip(probs[np.arange(len(yt)), yt], eps, 1.0)
    return round(float(-np.mean(np.log(chosen))), 6)


def error_detection_auroc(y_true: np.ndarray, y_proba: np.ndarray) -> float | None:
    """Evaluate how well uncertainty ``1 - max p`` separates misclassified samples from correct ones."""
    probs = normalize_probabilities(y_proba)
    yt = np.asarray(y_true, dtype=np.int64)
    preds = np.argmax(probs, axis=1)
    is_error = (preds != yt).astype(np.int64)
    if len(np.unique(is_error)) < 2:
        return None
    unc = 1.0 - np.max(probs, axis=1)
    return round(float(roc_auc_score(is_error, unc)), 6)


def risk_coverage_curve(y_true: np.ndarray, y_proba: np.ndarray, num_points: int = 20) -> dict[str, Any]:
    """Compute selective classification risk-coverage curve and Area Under Risk-Coverage (AURC)."""
    probs = normalize_probabilities(y_proba)
    yt = np.asarray(y_true, dtype=np.int64)
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    errors = (preds != yt).astype(np.float64)

    order = np.argsort(-conf)
    sorted_errors = errors[order]
    n = len(yt)
    coverages = np.linspace(1.0 / n, 1.0, min(num_points, n))
    risks: list[float] = []
    cov_list: list[float] = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        cov_list.append(round(float(k / n), 4))
        risks.append(round(float(np.mean(sorted_errors[:k])), 6))

    aurc = float(np.trapezoid(risks, cov_list)) if len(cov_list) > 1 else risks[0]
    return {"coverages": cov_list, "risks": risks, "aurc": round(aurc, 6)}


class TemperatureScaler:
    """Post-hoc temperature scaling fitted strictly on validation probabilities/logits."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, val_true: np.ndarray, val_proba: np.ndarray) -> float:
        """Optimize scalar temperature on validation data by minimizing validation NLL."""
        probs = normalize_probabilities(val_proba)
        logits = np.log(probs)
        yt = np.asarray(val_true, dtype=np.int64)

        def _obj(temp: float) -> float:
            scaled = logits / max(temp, 1e-3)
            scaled -= np.max(scaled, axis=1, keepdims=True)
            exp_s = np.exp(scaled)
            p_s = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            return negative_log_likelihood(yt, p_s)

        res = minimize_scalar(_obj, bounds=(0.1, 10.0), method="bounded")
        self.temperature = round(float(res.x), 6)
        return self.temperature

    def transform_proba(self, proba: np.ndarray) -> np.ndarray:
        probs = normalize_probabilities(proba)
        logits = np.log(probs) / self.temperature
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def evaluate_uncertainty_calibration(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Run full calibration and uncertainty error-detection suite."""
    ece_res = expected_calibration_error(y_true, y_proba, n_bins=n_bins)
    rc = risk_coverage_curve(y_true, y_proba)
    ent = score_entropy(y_proba, normalize=True)
    return {
        "ece": ece_res["ece"],
        "brier_score": brier_score(y_true, y_proba),
        "nll": negative_log_likelihood(y_true, y_proba),
        "error_detection_auroc": error_detection_auroc(y_true, y_proba),
        "aurc": rc["aurc"],
        "mean_normalized_entropy": round(float(np.mean(ent)), 6),
        "reliability_bins": ece_res["bins"],
        "risk_coverage": rc,
    }

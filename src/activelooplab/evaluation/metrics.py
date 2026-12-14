"""Active learning evaluation metrics: classification metrics, AULC, and label efficiency."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute round-level classification metrics."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    prec = float(precision_score(yt, yp, average="macro", zero_division=0))
    rec = float(recall_score(yt, yp, average="macro", zero_division=0))

    nll: float | None = None
    auc: float | None = None
    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / np.sum(probs, axis=1, keepdims=True)
        labels_present = np.arange(probs.shape[1])
        try:
            nll = float(log_loss(yt, probs, labels=labels_present))
        except ValueError:
            nll = None
        try:
            unique_y = np.unique(yt)
            if len(unique_y) == 2 and probs.shape[1] == 2:
                auc = float(roc_auc_score(yt, probs[:, 1]))
            elif len(unique_y) >= 2 and probs.shape[1] >= len(unique_y):
                auc = float(roc_auc_score(yt, probs, multi_class="ovr", average="macro", labels=labels_present))
        except ValueError:
            auc = None

    return {
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "precision_macro": round(prec, 6),
        "recall_macro": round(rec, 6),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "loss": round(nll, 6) if nll is not None else None,
    }


def compute_aulc(labeled_counts: Sequence[int], scores: Sequence[float]) -> float:
    """Compute budget-normalized Area Under the Learning Curve via trapezoidal integration.

    Normalized by ``(max_budget - min_budget)`` so AULC lies in ``[0, 1]`` and represents
    the mean metric across the observed annotation budget interval.
    """
    if len(labeled_counts) == 0 or len(scores) == 0:
        raise ValueError("Cannot compute AULC on empty learning curve.")
    if len(labeled_counts) != len(scores):
        raise ValueError("labeled_counts and scores must have the same length.")
    if len(labeled_counts) == 1:
        return float(scores[0])

    x = np.asarray(labeled_counts, dtype=np.float64)
    y = np.asarray(scores, dtype=np.float64)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    span = x[-1] - x[0]
    if span <= 0.0:
        return float(np.mean(y))
    area = float(np.trapezoid(y, x))
    return round(area / span, 6)


def samples_to_target(
    labeled_counts: Sequence[int],
    scores: Sequence[float],
    target_score: float,
) -> int | None:
    """Return the minimum labeled count reaching ``target_score``, or ``None`` if never reached."""
    pairs = sorted(zip(labeled_counts, scores, strict=True), key=lambda p: p[0])
    for count, val in pairs:
        if val >= target_score:
            return int(count)
    return None


def compute_label_efficiency(
    strategy_counts: Sequence[int],
    strategy_scores: Sequence[float],
    baseline_counts: Sequence[int],
    baseline_scores: Sequence[float],
    target_score: float,
) -> dict[str, Any]:
    """Compare labeled samples required to reach ``target_score`` against a baseline strategy."""
    s_req = samples_to_target(strategy_counts, strategy_scores, target_score)
    b_req = samples_to_target(baseline_counts, baseline_scores, target_score)
    if s_req is None or b_req is None or s_req <= 0:
        return {
            "target_score": target_score,
            "strategy_samples": s_req,
            "baseline_samples": b_req,
            "efficiency_ratio": None,
            "label_savings": None,
        }
    return {
        "target_score": target_score,
        "strategy_samples": s_req,
        "baseline_samples": b_req,
        "efficiency_ratio": round(b_req / float(s_req), 4),
        "label_savings": int(b_req - s_req),
    }


class ActiveLearningEvaluator:
    """Computes learning curve summaries, class coverage, and cross-strategy comparisons."""

    @staticmethod
    def summarize_curve(
        learning_curve: Sequence[dict[str, Any]],
        metric_key: str = "accuracy",
        fixed_budgets: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        counts = [int(r["labeled_count"]) for r in learning_curve]
        vals = [float(r[metric_key]) for r in learning_curve]
        f1s = [float(r["macro_f1"]) for r in learning_curve]
        total_train_s = sum(float(r.get("train_duration_s", 0.0)) for r in learning_curve)
        total_acq_s = sum(float(r.get("acquisition_duration_s", 0.0)) for r in learning_curve)

        at_budget: dict[int, float] = {}
        if fixed_budgets:
            for b in fixed_budgets:
                eligible = [(c, v) for c, v in zip(counts, vals, strict=True) if c <= b]
                if eligible:
                    at_budget[int(b)] = eligible[-1][1]

        return {
            "aulc_accuracy": compute_aulc(counts, vals),
            "aulc_macro_f1": compute_aulc(counts, f1s),
            "initial_score": vals[0] if vals else None,
            "final_score": vals[-1] if vals else None,
            "final_macro_f1": f1s[-1] if f1s else None,
            "accuracy_at_budget": at_budget,
            "total_train_duration_s": round(total_train_s, 4),
            "total_acquisition_duration_s": round(total_acq_s, 4),
        }

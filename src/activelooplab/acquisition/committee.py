"""Query by Committee acquisition strategies (Vote Entropy, Disagreement, JS Divergence)."""

from __future__ import annotations

import time
from collections.abc import Sequence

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


def score_vote_entropy(member_probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute vote entropy ``-sum_c (V(c)/M) log(V(c)/M)`` from member tensor ``(M, N, C)``."""
    m_members, n_samples, n_classes = member_probs.shape
    votes = np.argmax(member_probs, axis=2)  # (M, N)
    vote_counts = np.zeros((n_samples, n_classes), dtype=np.float64)
    for c in range(n_classes):
        vote_counts[:, c] = np.sum(votes == c, axis=0)
    vote_dist = np.clip(vote_counts / float(m_members), eps, 1.0)
    # Only accumulate positive-vote classes (since 0 * log 0 = 0)
    mask = vote_counts > 0
    ent = np.zeros(n_samples, dtype=np.float64)
    ent[mask.any(axis=1)] = -np.sum(
        np.where(mask, vote_dist * np.log(vote_dist), 0.0),
        axis=1,
    )
    return np.maximum(ent, 0.0)


def score_jensen_shannon_divergence(member_probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute Jensen-Shannon divergence ``H(mean_m p_m) - mean_m H(p_m)``."""
    m_members = member_probs.shape[0]
    cleaned = np.stack([normalize_probabilities(member_probs[m], eps=eps) for m in range(m_members)], axis=0)
    consensus = normalize_probabilities(np.mean(cleaned, axis=0), eps=eps)
    h_consensus = -np.sum(consensus * np.log(consensus), axis=1)
    h_members = np.mean(-np.sum(cleaned * np.log(cleaned), axis=2), axis=0)
    return np.maximum(h_consensus - h_members, 0.0)


def score_prediction_disagreement(member_probs: np.ndarray) -> np.ndarray:
    """Compute fraction of committee pairs that disagree on predicted argmax class."""
    m_members, n_samples, _ = member_probs.shape
    if m_members < 2:
        return np.zeros(n_samples, dtype=np.float64)
    votes = np.argmax(member_probs, axis=2)  # (M, N)
    disagreements = np.zeros(n_samples, dtype=np.float64)
    total_pairs = m_members * (m_members - 1) / 2.0
    for i in range(m_members):
        for j in range(i + 1, m_members):
            disagreements += (votes[i] != votes[j]).astype(np.float64)
    return disagreements / total_pairs


class QueryByCommittee(AcquisitionStrategy):
    """Committee disagreement acquisition using genuinely trained committee members."""

    name = "qbc"

    def __init__(
        self,
        committee_members: Sequence[ModelAdapter] | None = None,
        n_members: int = 4,
        committee_mode: str = "bootstrap",
        metric: str = "js_divergence",
        chunk_size: int = 2048,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(chunk_size=chunk_size, eps=eps)
        if metric not in {"vote_entropy", "js_divergence", "disagreement", "consensus_entropy"}:
            raise ValueError(f"Unsupported QBC metric '{metric}'.")
        self.committee_members = list(committee_members) if committee_members is not None else None
        self.n_members = n_members
        self.committee_mode = committee_mode
        self.metric = metric

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        if labeled_features is None or labeled_labels is None:
            raise ModelCapabilityError("QueryByCommittee requires labeled_features and labeled_labels to train committee members.")

        t_start = time.perf_counter()
        if self.committee_members is not None:
            ensemble = CommitteeEnsemble(
                members=[m.clone_fresh(seed=seed + i * 101) for i, m in enumerate(self.committee_members)],
                mode="heterogeneous" if self.committee_mode == "heterogeneous" else self.committee_mode,
                seed=seed,
            )
        else:
            if model is None:
                raise ModelCapabilityError("Provide either committee_members or a base ModelAdapter.")
            ensemble = CommitteeEnsemble.from_base_model(
                base_model=model,
                n_members=self.n_members,
                mode=self.committee_mode,
                seed=seed,
            )

        train_stats = ensemble.fit(labeled_features, labeled_labels)
        member_probs = ensemble.predict_proba_members(unlabeled.features)

        if self.metric == "vote_entropy":
            scores = score_vote_entropy(member_probs, eps=self.eps)
        elif self.metric == "js_divergence":
            scores = score_jensen_shannon_divergence(member_probs, eps=self.eps)
        elif self.metric == "disagreement":
            scores = score_prediction_disagreement(member_probs)
        else:
            consensus = normalize_probabilities(np.mean(member_probs, axis=0), eps=self.eps)
            scores = -np.sum(consensus * np.log(consensus), axis=1)

        t_scored = time.perf_counter()
        selected = top_k_indices_deterministic(scores, batch_size)
        return self._build_result(
            unlabeled,
            selected,
            scores,
            t_start,
            t_scored,
            metadata={
                "committee_size": len(ensemble.members),
                "committee_mode": ensemble.mode,
                "metric": self.metric,
                "committee_train_duration_s": train_stats["committee_train_duration_s"],
            },
        )

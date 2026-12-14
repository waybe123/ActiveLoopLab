"""Committee ensemble training for Query by Committee and ensemble BALD."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from activelooplab.exceptions import ModelCapabilityError
from activelooplab.models.base import ModelAdapter


class CommitteeEnsemble:
    """Manages genuine multi-model committees (independent init, bootstrap, or heterogeneous)."""

    def __init__(
        self,
        members: Sequence[ModelAdapter],
        mode: str = "bootstrap",
        seed: int = 42,
    ) -> None:
        if len(members) < 2:
            raise ValueError("CommitteeEnsemble requires at least 2 distinct member models.")
        if mode not in {"independent_init", "bootstrap", "heterogeneous"}:
            raise ValueError(f"Unsupported committee mode '{mode}'.")
        self.members = list(members)
        self.mode = mode
        self.seed = seed

    @classmethod
    def from_base_model(
        cls,
        base_model: ModelAdapter,
        n_members: int = 4,
        mode: str = "bootstrap",
        seed: int = 42,
    ) -> CommitteeEnsemble:
        if n_members < 2:
            raise ValueError("n_members must be >= 2.")
        members = [base_model.clone_fresh(seed=seed + i * 101) for i in range(n_members)]
        return cls(members=members, mode=mode, seed=seed)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        retrain_mode: str = "scratch",
    ) -> dict[str, Any]:
        """Train every committee member genuinely on labeled data."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        n = len(X)
        classes = np.unique(y)
        member_stats: list[dict[str, Any]] = []

        for idx, member in enumerate(self.members):
            if self.mode == "bootstrap":
                # Stratified/guaranteed class coverage bootstrap resample
                sampled_idx = rng.integers(0, n, size=n)
                missing_cls = set(classes.tolist()) - set(y[sampled_idx].tolist())
                if missing_cls:
                    extra = [int(np.where(y == c)[0][0]) for c in sorted(missing_cls)]
                    sampled_idx = np.concatenate([sampled_idx, np.asarray(extra, dtype=np.int64)])
                Xm, ym = X[sampled_idx], y[sampled_idx]
            else:
                Xm, ym = X, y

            stats = member.fit(
                Xm,
                ym,
                validation_data=validation_data,
                retrain_mode=retrain_mode,
                seed=self.seed + idx * 101,
            )
            member_stats.append(stats)

        return {
            "committee_size": len(self.members),
            "committee_mode": self.mode,
            "committee_train_duration_s": round(time.perf_counter() - t0, 6),
            "members": member_stats,
        }

    def predict_proba_members(self, X: np.ndarray) -> np.ndarray:
        """Return member probability tensor of shape ``(M, N, C)``."""
        probs_list: list[np.ndarray] = []
        for member in self.members:
            if not member.is_fitted:
                raise ModelCapabilityError(f"Committee member '{member.name}' is not fitted.")
            member.require_capability("supports_proba", "QueryByCommittee")
            probs_list.append(member.predict_proba(X))
        return np.stack(probs_list, axis=0)  # (M, N, C)

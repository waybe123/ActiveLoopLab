"""Annotation budget tracking, cost-aware scoring, and strict budget enforcement."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from activelooplab.exceptions import BudgetExceededError


@dataclass
class BudgetSnapshot:
    """Point-in-time budget consumption summary."""

    initial_budget: int
    total_budget: int
    per_round_budget: int
    used_samples: int
    remaining_samples: int
    total_cost_spent: float
    cost_budget: float | None
    remaining_cost: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BudgetManager:
    """Enforces initial, per-round, total sample, and optional cost budgets."""

    def __init__(
        self,
        total_budget: int,
        initial_budget: int = 0,
        per_round_budget: int = 25,
        cost_budget: float | None = None,
        sample_costs: dict[str, float] | None = None,
        default_sample_cost: float = 1.0,
    ) -> None:
        if total_budget <= 0:
            raise ValueError("total_budget must be positive.")
        if initial_budget < 0 or initial_budget > total_budget:
            raise ValueError("initial_budget must be in [0, total_budget].")
        if per_round_budget <= 0:
            raise ValueError("per_round_budget must be positive.")

        self.total_budget = int(total_budget)
        self.initial_budget = int(initial_budget)
        self.per_round_budget = int(per_round_budget)
        self.cost_budget = float(cost_budget) if cost_budget is not None else None
        self.sample_costs = dict(sample_costs or {})
        self.default_sample_cost = float(default_sample_cost)

        self.used_samples = 0
        self.total_cost_spent = 0.0

    @property
    def remaining_samples(self) -> int:
        return max(0, self.total_budget - self.used_samples)

    @property
    def remaining_cost(self) -> float | None:
        if self.cost_budget is None:
            return None
        return max(0.0, self.cost_budget - self.total_cost_spent)

    def cost_of(self, sample_id: str) -> float:
        return float(self.sample_costs.get(sample_id, self.default_sample_cost))

    def next_round_allowance(self, available_unlabeled: int) -> int:
        """Compute exact number of samples allowed for the next acquisition round."""
        return max(0, min(self.per_round_budget, self.remaining_samples, available_unlabeled))

    def adjust_scores_for_cost(self, sample_ids: list[str], raw_scores: np.ndarray) -> np.ndarray:
        """Compute utility-per-cost score ``score_i / cost_i`` for cost-aware acquisition."""
        costs = np.asarray([max(self.cost_of(sid), 1e-9) for sid in sample_ids], dtype=np.float64)
        return np.asarray(raw_scores, dtype=np.float64) / costs

    def consume(self, sample_ids: list[str], enforce: bool = True) -> float:
        """Record annotation budget consumption for ``sample_ids``."""
        count = len(sample_ids)
        batch_cost = sum(self.cost_of(sid) for sid in sample_ids)
        if enforce and (self.used_samples + count > self.total_budget):
            raise BudgetExceededError(
                f"Acquisition of {count} samples exceeds remaining sample budget {self.remaining_samples}."
            )
        if enforce and self.cost_budget is not None and (self.total_cost_spent + batch_cost > self.cost_budget + 1e-9):
            raise BudgetExceededError(
                f"Acquisition cost {batch_cost:.2f} exceeds remaining cost budget {self.remaining_cost:.2f}."
            )
        self.used_samples += count
        self.total_cost_spent += batch_cost
        return batch_cost

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            initial_budget=self.initial_budget,
            total_budget=self.total_budget,
            per_round_budget=self.per_round_budget,
            used_samples=self.used_samples,
            remaining_samples=self.remaining_samples,
            total_cost_spent=round(self.total_cost_spent, 4),
            cost_budget=self.cost_budget,
            remaining_cost=round(self.remaining_cost, 4) if self.remaining_cost is not None else None,
        )

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "total_budget": self.total_budget,
            "initial_budget": self.initial_budget,
            "per_round_budget": self.per_round_budget,
            "cost_budget": self.cost_budget,
            "default_sample_cost": self.default_sample_cost,
            "used_samples": self.used_samples,
            "total_cost_spent": self.total_cost_spent,
        }

    def restore_state_dict(self, state: dict[str, Any]) -> None:
        self.used_samples = int(state["used_samples"])
        self.total_cost_spent = float(state["total_cost_spent"])

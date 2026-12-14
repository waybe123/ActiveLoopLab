"""Oracle abstractions separating simulation benchmarks from real human annotation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from activelooplab.datasets.pool import DatasetPool


class Oracle(ABC):
    """Base interface for label acquisition oracles."""

    @abstractmethod
    def query(self, pool: DatasetPool, sample_ids: Sequence[str]) -> dict[str, Any]:
        """Return mapping ``{sample_id: label}`` for the requested sample IDs."""


class SimulationOracle(Oracle):
    """Benchmark oracle revealing isolated hidden labels ONLY for selected sample IDs."""

    def __init__(self, cost_per_label: float = 1.0) -> None:
        self.cost_per_label = cost_per_label
        self.query_history: list[list[str]] = []

    def query(self, pool: DatasetPool, sample_ids: Sequence[str]) -> dict[str, Any]:
        ids = list(sample_ids)
        self.query_history.append(ids)
        return pool._reveal_from_oracle(ids)

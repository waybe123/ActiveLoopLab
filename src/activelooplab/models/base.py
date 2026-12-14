"""Base model adapter interface and capability descriptors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from activelooplab.exceptions import ModelCapabilityError


@dataclass(frozen=True)
class ModelCapabilities:
    """Declares what inference and representation capabilities a ModelAdapter provides."""

    supports_proba: bool = True
    supports_embed: bool = True
    supports_mc_dropout: bool = False
    supports_warm_start: bool = False
    supports_incremental: bool = False
    supports_gradient_embedding: bool = False
    device: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelAdapter(ABC):
    """Unified interface bridging classical ML and PyTorch models with ActiveLoopLab."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._is_fitted = False
        self._model_version = 0
        self._n_classes: int | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def model_version(self) -> int:
        return self._model_version

    @property
    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """Return declared capabilities for this model."""

    def require_capability(self, cap_name: str, requester: str) -> None:
        """Verify a required capability is supported, raising ModelCapabilityError otherwise."""
        caps = self.capabilities
        if not getattr(caps, cap_name, False):
            raise ModelCapabilityError(
                f"{requester} requires '{cap_name}', which is not supported by model '{self.name}'."
            )

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        retrain_mode: str = "scratch",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Train or update the model on labeled data and return training statistics."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict integer class indices for input features."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities of shape ``(N, C)``."""

    @abstractmethod
    def embed(self, X: np.ndarray) -> np.ndarray:
        """Extract feature or penultimate representations of shape ``(N, D)``."""

    def predict_mc_dropout(self, X: np.ndarray, n_passes: int = 20) -> np.ndarray:
        """Run stochastic MC Dropout forward passes returning shape ``(T, N, C)``."""
        self.require_capability("supports_mc_dropout", "MCDropout")
        raise NotImplementedError

    def last_layer_gradient_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Compute pseudo-label last-layer gradient embeddings for BADGE."""
        self.require_capability("supports_gradient_embedding", "BADGESampling")
        raise NotImplementedError

    @abstractmethod
    def clone_fresh(self, seed: int | None = None) -> ModelAdapter:
        """Return an unfitted copy of this adapter with independent state."""

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable configuration."""

    @abstractmethod
    def save(self, directory: str | Path) -> dict[str, str]:
        """Persist model weights and config safely, returning SHA-256 file checksums."""

    @classmethod
    @abstractmethod
    def load(cls, directory: str | Path) -> ModelAdapter:
        """Load a serialized model safely after verifying configuration and checksums."""

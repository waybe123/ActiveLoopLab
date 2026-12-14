"""Model adapters and committee management (with graceful optional PyTorch import)."""

from activelooplab.models.base import ModelAdapter, ModelCapabilities
from activelooplab.models.committee import CommitteeEnsemble
from activelooplab.models.sklearn_adapter import SklearnAdapter

try:
    from activelooplab.models.torch_adapter import (
        LightResNet,
        MLPClassifierNet,
        SmallCNN,
        TorchAdapter,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TorchAdapter = None  # type: ignore[assignment,misc]
    MLPClassifierNet = None  # type: ignore[assignment,misc]
    SmallCNN = None  # type: ignore[assignment,misc]
    LightResNet = None  # type: ignore[assignment,misc]
    TORCH_AVAILABLE = False

__all__ = [
    "TORCH_AVAILABLE",
    "CommitteeEnsemble",
    "LightResNet",
    "MLPClassifierNet",
    "ModelAdapter",
    "ModelCapabilities",
    "SklearnAdapter",
    "SmallCNN",
    "TorchAdapter",
]

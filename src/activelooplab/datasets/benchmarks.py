"""Real benchmark dataset loaders (scikit-learn built-ins and optional torchvision datasets)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine

from activelooplab.datasets.pool import DatasetPool
from activelooplab.exceptions import DatasetValidationError


def load_benchmark_dataset(
    name: str,
    data_dir: str | Path | None = None,
    max_samples: int | None = None,
    flatten_images: bool = False,
    seed: int = 42,
) -> DatasetPool:
    """Load a named benchmark dataset into a leakage-safe DatasetPool.

    Supported built-ins (no download required): ``digits``, ``wine``, ``breast_cancer``.
    Supported torchvision datasets (requires ``activelooplab[torch]``): ``mnist``, ``fashion_mnist``.
    """
    key = name.strip().lower()
    if key == "digits":
        bunch = load_digits()
        X = bunch.data.astype(np.float32) / 16.0
        y = bunch.target
        class_names = [str(c) for c in bunch.target_names]
        return DatasetPool.from_arrays(X=X, y=y, class_names=class_names, hide_labels=True)

    if key == "wine":
        bunch = load_wine()
        X = bunch.data.astype(np.float32)
        y = bunch.target
        class_names = [str(c) for c in bunch.target_names]
        return DatasetPool.from_arrays(
            X=X,
            y=y,
            feature_names=list(bunch.feature_names),
            class_names=class_names,
            hide_labels=True,
        )

    if key == "breast_cancer":
        bunch = load_breast_cancer()
        X = bunch.data.astype(np.float32)
        y = bunch.target
        class_names = [str(c) for c in bunch.target_names]
        return DatasetPool.from_arrays(
            X=X,
            y=y,
            feature_names=list(bunch.feature_names),
            class_names=class_names,
            hide_labels=True,
        )

    if key in {"mnist", "fashion_mnist"}:
        try:
            from torchvision import datasets, transforms
        except ImportError as exc:
            raise DatasetValidationError(
                f"Loading '{key}' requires torchvision. Install activelooplab[torch]."
            ) from exc

        cache_root = Path(data_dir) if data_dir is not None else Path.home() / ".cache" / "activelooplab_datasets"
        cache_root.mkdir(parents=True, exist_ok=True)
        cls = datasets.MNIST if key == "mnist" else datasets.FashionMNIST
        ds = cls(root=str(cache_root), train=True, download=True, transform=transforms.ToTensor())

        n_total = len(ds)
        if max_samples is not None and max_samples < n_total:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(n_total, size=max_samples, replace=False))
        else:
            indices = np.arange(n_total)

        X_tensor = ds.data[indices].float().unsqueeze(1) / 255.0
        X = X_tensor.numpy().astype(np.float32)
        if flatten_images:
            X = X.reshape(X.shape[0], -1)
        y = ds.targets[indices].numpy()
        class_names = [str(c) for c in ds.classes]
        return DatasetPool.from_arrays(X=X, y=y, class_names=class_names, hide_labels=True)

    raise DatasetValidationError(
        f"Unknown benchmark dataset '{name}'. Choose from: digits, wine, breast_cancer, mnist, fashion_mnist."
    )

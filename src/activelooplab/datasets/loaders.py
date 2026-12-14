"""Dataset loaders for CSV, JSON, JSONL, DataFrames, NumPy, image dirs, PyTorch, and adapters."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from activelooplab.datasets.pool import DatasetPool
from activelooplab.exceptions import DatasetValidationError


def from_dataframe(
    df: pd.DataFrame,
    label_col: str | None = "label",
    feature_cols: Sequence[str] | None = None,
    id_col: str | None = None,
    hide_labels: bool = True,
    max_samples: int = 250_000,
) -> DatasetPool:
    """Build a DatasetPool from a Pandas DataFrame without modifying the source DataFrame."""
    if df.empty:
        raise DatasetValidationError("Input DataFrame is empty.")
    if feature_cols is None:
        excluded = {c for c in (label_col, id_col) if c is not None}
        cols = [c for c in df.columns if c not in excluded]
    else:
        cols = list(feature_cols)
    if not cols:
        raise DatasetValidationError("No feature columns resolved from DataFrame.")

    X = df[cols].to_numpy(dtype=np.float32)
    y = df[label_col].tolist() if (label_col is not None and label_col in df.columns) else None
    sample_ids = df[id_col].astype(str).tolist() if (id_col is not None and id_col in df.columns) else None
    return DatasetPool.from_arrays(
        X=X,
        y=y,
        sample_ids=sample_ids,
        feature_names=[str(c) for c in cols],
        hide_labels=hide_labels,
        max_samples=max_samples,
    )


def load_csv(
    path: str | Path,
    label_col: str | None = "label",
    feature_cols: Sequence[str] | None = None,
    id_col: str | None = None,
    hide_labels: bool = True,
    max_samples: int = 250_000,
) -> DatasetPool:
    """Load a DatasetPool from a CSV file."""
    p = Path(path)
    if not p.is_file():
        raise DatasetValidationError(f"CSV file not found: {p}")
    df = pd.read_csv(p)
    return from_dataframe(
        df=df,
        label_col=label_col,
        feature_cols=feature_cols,
        id_col=id_col,
        hide_labels=hide_labels,
        max_samples=max_samples,
    )


def load_json(
    path: str | Path,
    label_col: str | None = "label",
    feature_cols: Sequence[str] | None = None,
    id_col: str | None = None,
    hide_labels: bool = True,
    max_samples: int = 250_000,
) -> DatasetPool:
    """Load a DatasetPool from a JSON file (list of records)."""
    p = Path(path)
    if not p.is_file():
        raise DatasetValidationError(f"JSON file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, list):
        raise DatasetValidationError("JSON dataset must be a list of record objects.")
    df = pd.DataFrame(payload)
    return from_dataframe(
        df=df,
        label_col=label_col,
        feature_cols=feature_cols,
        id_col=id_col,
        hide_labels=hide_labels,
        max_samples=max_samples,
    )


def load_jsonl(
    path: str | Path,
    label_col: str | None = "label",
    feature_cols: Sequence[str] | None = None,
    id_col: str | None = None,
    hide_labels: bool = True,
    max_samples: int = 250_000,
) -> DatasetPool:
    """Load a DatasetPool from a JSONL (newline-delimited JSON) file."""
    p = Path(path)
    if not p.is_file():
        raise DatasetValidationError(f"JSONL file not found: {p}")
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise DatasetValidationError(f"JSONL line {line_no} is not a JSON object.")
            records.append(obj)
    df = pd.DataFrame(records)
    return from_dataframe(
        df=df,
        label_col=label_col,
        feature_cols=feature_cols,
        id_col=id_col,
        hide_labels=hide_labels,
        max_samples=max_samples,
    )


def load_npz(
    path: str | Path,
    features_key: str = "X",
    labels_key: str | None = "y",
    hide_labels: bool = True,
    max_samples: int = 250_000,
) -> DatasetPool:
    """Load a DatasetPool from a NumPy .npz archive (pickle disabled for safety)."""
    p = Path(path)
    if not p.is_file():
        raise DatasetValidationError(f"NPZ file not found: {p}")
    with np.load(p, allow_pickle=False) as data:
        if features_key not in data:
            raise DatasetValidationError(f"Key '{features_key}' not found in {p}.")
        X = data[features_key]
        y = data[labels_key] if (labels_key and labels_key in data) else None
    return DatasetPool.from_arrays(X=X, y=y, hide_labels=hide_labels, max_samples=max_samples)


def load_image_directory(
    root: str | Path,
    image_size: tuple[int, int] = (32, 32),
    grayscale: bool = False,
    unlabeled_folder: str = "unlabeled",
    hide_labels: bool = True,
    max_samples: int = 50_000,
) -> DatasetPool:
    """Load images from class-organized subdirectories (``root/<class_name>/*.png``).

    Samples placed under ``root/<unlabeled_folder>/`` are loaded without ground-truth labels.
    """
    from PIL import Image

    root_path = Path(root)
    if not root_path.is_dir():
        raise DatasetValidationError(f"Image directory not found: {root_path}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    images: list[np.ndarray] = []
    labels: list[Any] = []
    meta: list[dict[str, Any]] = []
    sample_ids: list[str] = []

    class_dirs = sorted([d for d in root_path.iterdir() if d.is_dir()], key=lambda d: d.name)
    if not class_dirs:
        raise DatasetValidationError(f"No subdirectories found in {root_path}")

    idx = 0
    for cdir in class_dirs:
        files = sorted([f for f in cdir.iterdir() if f.is_file() and f.suffix.lower() in exts])
        for fp in files:
            with Image.open(fp) as img:
                converted = img.convert("L" if grayscale else "RGB")
                resized = converted.resize((image_size[1], image_size[0]))
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                if grayscale:
                    arr = arr[np.newaxis, :, :]
                else:
                    arr = np.transpose(arr, (2, 0, 1))
            images.append(arr)
            labels.append(None if cdir.name == unlabeled_folder else cdir.name)
            sample_ids.append(f"img_{idx:06d}_{fp.stem}")
            meta.append({"source_path": str(fp), "folder": cdir.name})
            idx += 1
            if idx > max_samples:
                raise DatasetValidationError(f"Image count exceeds max_samples={max_samples}.")

    if not images:
        raise DatasetValidationError(f"No valid image files found under {root_path}")

    X = np.stack(images, axis=0)
    class_names = sorted({str(lbl) for lbl in labels if lbl is not None}) or None
    return DatasetPool.from_arrays(
        X=X,
        y=labels,
        sample_ids=sample_ids,
        class_names=class_names,
        metadata=meta,
        hide_labels=hide_labels,
        max_samples=max_samples,
    )


def from_torch_dataset(
    dataset: Any,
    max_samples: int = 100_000,
    hide_labels: bool = True,
) -> DatasetPool:
    """Convert a PyTorch Dataset yielding ``(tensor_or_array, label)`` pairs into DatasetPool."""
    n = min(len(dataset), max_samples)
    if n == 0:
        raise DatasetValidationError("PyTorch dataset is empty.")
    xs: list[np.ndarray] = []
    ys: list[Any] = []
    for i in range(n):
        item = dataset[i]
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            x_i, y_i = item[0], item[1]
        else:
            x_i, y_i = item, None
        if hasattr(x_i, "detach"):
            x_np = x_i.detach().cpu().numpy().astype(np.float32)
        else:
            x_np = np.asarray(x_i, dtype=np.float32)
        xs.append(x_np)
        ys.append(int(y_i) if hasattr(y_i, "item") or isinstance(y_i, (int, np.integer)) else y_i)
    return DatasetPool.from_arrays(
        X=np.stack(xs, axis=0),
        y=ys if any(v is not None for v in ys) else None,
        hide_labels=hide_labels,
        max_samples=max_samples,
    )


def from_custom_adapter(
    loader_fn: Callable[[], tuple[np.ndarray, Sequence[Any] | None]],
    hide_labels: bool = True,
    max_samples: int = 250_000,
) -> DatasetPool:
    """Build a DatasetPool from a user-supplied adapter callable returning ``(X, y)``."""
    X, y = loader_fn()
    return DatasetPool.from_arrays(X=X, y=y, hide_labels=hide_labels, max_samples=max_samples)

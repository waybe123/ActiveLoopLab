"""Tests for dataset loaders, sample IDs, pool state management, and data leakage prevention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from activelooplab import (
    DataLeakageError,
    DatasetPool,
    DatasetValidationError,
    SampleState,
    SimulationOracle,
    load_benchmark_dataset,
    load_csv,
    load_image_directory,
    load_json,
    load_jsonl,
    load_npz,
)
from activelooplab.datasets import from_custom_adapter, from_dataframe, from_torch_dataset


def test_dataset_loaders_and_fingerprints(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "id": ["a1", "a2", "a3", "a4", "a5", "a6"],
            "f1": [0.1, 0.2, 0.9, 0.8, 0.15, 0.85],
            "f2": [0.2, 0.1, 0.8, 0.9, 0.25, 0.75],
            "label": [0, 0, 1, 1, None, 1],
        }
    )
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)
    p_csv = load_csv(csv_path, id_col="id")
    assert p_csv.total_samples == 6
    assert p_csv.sample_ids[0] == "a1"
    assert len(set(p_csv.sample_ids)) == 6
    assert p_csv.get_state("a5") == SampleState.UNLABELED

    json_path = tmp_path / "data.json"
    json_path.write_text(df.to_json(orient="records"), encoding="utf-8")
    p_json = load_json(json_path, id_col="id")
    assert p_json.fingerprint == p_csv.fingerprint

    jsonl_path = tmp_path / "data.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in df.to_dict(orient="records")),
        encoding="utf-8",
    )
    p_jsonl = load_jsonl(jsonl_path, id_col="id")
    assert p_jsonl.fingerprint == p_csv.fingerprint

    npz_path = tmp_path / "data.npz"
    np.savez(npz_path, X=df[["f1", "f2"]].to_numpy(dtype=np.float32), y=np.array([0, 0, 1, 1, 0, 1]))
    p_npz = load_npz(npz_path)
    assert p_npz.total_samples == 6

    p_df = from_dataframe(df, id_col="id", hide_labels=False)
    assert p_df.state_counts()["labeled"] == 5
    assert p_df.state_counts()["unlabeled"] == 1

    p_custom = from_custom_adapter(lambda: (np.eye(4, dtype=np.float32), [0, 1, 0, 1]))
    assert p_custom.total_samples == 4


def test_image_directory_and_torch_dataset_loaders(tmp_path: Path) -> None:
    img_root = tmp_path / "imgs"
    for cls_name, color in [("cat", 30), ("dog", 200), ("unlabeled", 120)]:
        cdir = img_root / cls_name
        cdir.mkdir(parents=True)
        for i in range(2):
            arr = np.full((16, 16, 3), color + i, dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"s_{i}.png")

    pool = load_image_directory(img_root, image_size=(12, 12))
    assert pool.features.shape == (6, 3, 12, 12)
    assert pool.total_samples == 6

    import torch
    from torch.utils.data import TensorDataset

    tds = TensorDataset(torch.randn(10, 4), torch.randint(0, 2, (10,)))
    tpool = from_torch_dataset(tds)
    assert tpool.total_samples == 10
    assert tpool.features.shape == (10, 4)


def test_duplicate_detection_and_validation() -> None:
    X = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    pool = DatasetPool.from_arrays(X, [0, 0, 1])
    dups = pool.detect_duplicates()
    assert len(dups) == 1

    with pytest.raises(DatasetValidationError):
        DatasetPool.from_arrays(np.array([[1.0, np.nan]], dtype=np.float32), [0])

    with pytest.raises(DatasetValidationError):
        DatasetPool.from_arrays(X, [0, 0, 1], max_samples=2)


def test_hidden_label_protection_and_leakage_prevention() -> None:
    pool = load_benchmark_dataset("wine")
    splits = pool.split_train_val_test(val_size=0.15, test_size=0.20, seed=7)
    assert splits["validation"] > 0
    assert splits["test"] > 0

    unlabeled = pool.get_unlabeled_data()
    assert not hasattr(unlabeled, "labels")
    assert not hasattr(unlabeled, "y")

    # Evaluation accessor refuses UNLABELED pool
    with pytest.raises(DataLeakageError):
        pool.get_evaluation_data(SampleState.UNLABELED)

    # SimulationOracle refuses querying VALIDATION or TEST sample IDs
    oracle = SimulationOracle()
    val_ids = pool.ids_in_state(SampleState.VALIDATION)
    test_ids = pool.ids_in_state(SampleState.TEST)
    with pytest.raises(DataLeakageError):
        oracle.query(pool, [val_ids[0]])
    with pytest.raises(DataLeakageError):
        oracle.query(pool, [test_ids[0]])

    # Querying valid unlabeled sample transitions cleanly without touching val/test
    u_id = unlabeled.sample_ids[0]
    revealed = oracle.query(pool, [u_id])
    assert u_id in revealed
    pool.apply_annotations(revealed)
    assert pool.get_state(u_id) == SampleState.LABELED
    assert set(pool.ids_in_state(SampleState.VALIDATION)) == set(val_ids)
    assert set(pool.ids_in_state(SampleState.TEST)) == set(test_ids)

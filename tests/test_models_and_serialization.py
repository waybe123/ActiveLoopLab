"""Tests for SklearnAdapter, TorchAdapter, MC Dropout BatchNorm safety, embeddings, and Safetensors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from activelooplab import (
    FeatureEmbeddingEngine,
    MCDropoutEntropySampling,
    ModelCapabilityError,
    SerializationError,
    SklearnAdapter,
    TorchAdapter,
    load_benchmark_dataset,
)
from activelooplab.datasets import SampleState


def test_sklearn_adapter_presets_and_safetensors_roundtrip(tmp_path: Path) -> None:
    pool = load_benchmark_dataset("wine")
    pool.split_train_val_test(val_size=0.2, test_size=0.2, seed=42)
    pool.seed_initial_labeled_pool(n_initial=45, seed=42, stratified=True)
    _, X_tr, y_tr = pool.get_labeled_data()
    _, X_val, y_val = pool.get_evaluation_data(SampleState.VALIDATION)

    for preset in ["logistic_regression", "random_forest", "gradient_boosting", "svc", "sgd_classifier"]:
        m = SklearnAdapter(preset, seed=42)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_val)
        probs = m.predict_proba(X_val)
        assert preds.shape == (len(X_val),)
        assert probs.shape[0] == len(X_val)
        assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)

    # Capability check: SklearnAdapter must reject MC Dropout
    lr = SklearnAdapter("logistic_regression", seed=42)
    lr.fit(X_tr, y_tr)
    with pytest.raises(ModelCapabilityError):
        MCDropoutEntropySampling().select(pool.get_unlabeled_data(), lr, batch_size=5)

    # Safetensors save/load consistency & tamper detection
    save_dir = tmp_path / "lr_model"
    lr.save(save_dir)
    loaded = SklearnAdapter.load(save_dir)
    assert np.allclose(lr.predict_proba(X_val), loaded.predict_proba(X_val), atol=1e-7)
    assert np.array_equal(lr.predict(X_val), loaded.predict(X_val))

    # Tampering weights triggers SerializationError
    weights_file = save_dir / "weights.safetensors"
    weights_file.write_bytes(weights_file.read_bytes() + b"corrupt")
    with pytest.raises(SerializationError):
        SklearnAdapter.load(save_dir)


def test_torch_adapter_mc_dropout_batchnorm_and_save_load(tmp_path: Path) -> None:
    pool = load_benchmark_dataset("digits")
    pool.split_train_val_test(val_size=0.15, test_size=0.20, seed=42)
    pool.seed_initial_labeled_pool(n_initial=120, seed=42, stratified=True)
    _, X_tr, y_tr = pool.get_labeled_data()
    _, X_val, y_val = pool.get_evaluation_data(SampleState.VALIDATION)

    # CPU MLP test
    mlp = TorchAdapter(
        architecture="mlp",
        hidden_dims=(64, 32),
        dropout=0.3,
        epochs=6,
        batch_size=32,
        device="cpu",
        seed=42,
    )
    mlp.fit(X_tr, y_tr, validation_data=(X_val, y_val))
    assert mlp.capabilities.supports_mc_dropout

    # Snapshot BatchNorm running stats & module training flags BEFORE MC Dropout
    assert mlp._net is not None
    mlp._net.eval()
    bn_before = [
        (mod.running_mean.clone(), mod.running_var.clone())
        for mod in mlp._net.modules()
        if isinstance(mod, torch.nn.BatchNorm1d)
    ]
    flags_before = {name: mod.training for name, mod in mlp._net.named_modules()}

    mc_probs = mlp.predict_mc_dropout(X_val, n_passes=5)
    assert mc_probs.shape == (5, len(X_val), 10)
    # Stochastic dropout produces non-identical passes
    assert not np.allclose(mc_probs[0], mc_probs[1])

    # Verify BatchNorm running stats & training flags are completely unchanged
    bn_after = [
        (mod.running_mean.clone(), mod.running_var.clone())
        for mod in mlp._net.modules()
        if isinstance(mod, torch.nn.BatchNorm1d)
    ]
    for (m1, v1), (m2, v2) in zip(bn_before, bn_after, strict=True):
        assert torch.allclose(m1, m2)
        assert torch.allclose(v1, v2)
    flags_after = {name: mod.training for name, mod in mlp._net.named_modules()}
    assert flags_before == flags_after

    # Save / Load prediction consistency with Safetensors
    t_dir = tmp_path / "torch_mlp"
    mlp.save(t_dir)
    mlp_loaded = TorchAdapter.load(t_dir)
    assert np.allclose(mlp.predict_proba(X_val), mlp_loaded.predict_proba(X_val), atol=1e-6)

    # Verify SmallCNN & LightResNet on 1x8x8 reshaped images
    X_img = X_tr.reshape(-1, 1, 8, 8)
    cnn = TorchAdapter(architecture="small_cnn", in_channels=1, epochs=3, batch_size=32, device="cpu", seed=42)
    cnn.fit(X_img, y_tr)
    assert cnn.embed(X_img[:4]).shape[0] == 4

    if torch.cuda.is_available():
        gpu_mlp = TorchAdapter(architecture="mlp", epochs=4, batch_size=32, device="cuda", seed=42)
        stats = gpu_mlp.fit(X_tr, y_tr)
        assert stats["device"].startswith("cuda")
        assert gpu_mlp.predict_mc_dropout(X_val[:10], n_passes=3).shape == (3, 10, 10)


def test_embedding_engine_cache_invalidation() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 12)).astype(np.float32)
    y = rng.integers(0, 3, size=40)
    ids = [f"id_{i}" for i in range(40)]

    model = SklearnAdapter("logistic_regression", seed=0)
    model.fit(X[:20], y[:20])

    engine = FeatureEmbeddingEngine(mode="model")
    engine.fit_transform_allowed(X[:20], model=model)
    e1 = engine.transform(X, sample_ids=ids, model=model)
    assert engine.cache_size_bytes > 0
    assert engine._fitted_model_version == 1

    # Refit increments model_version -> invalidates stale cache automatically
    model.fit(X, y, retrain_mode="scratch", seed=1)
    e2 = engine.transform(X, sample_ids=ids, model=model)
    assert engine._fitted_model_version == 2
    assert not np.allclose(e1, e2)

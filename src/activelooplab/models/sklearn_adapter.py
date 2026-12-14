"""Scikit-learn model adapter supporting classical ML models and safe parameter serialization."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as st_load_file
from safetensors.numpy import save_file as st_save_file
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from activelooplab.exceptions import ModelCapabilityError, SerializationError
from activelooplab.models.base import ModelAdapter, ModelCapabilities


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SklearnAdapter(ModelAdapter):
    """Adapter for scikit-learn classifiers with internal leakage-safe scaling and safe save/load."""

    SUPPORTED_PRESETS = {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "svc",
        "sgd_classifier",
    }

    def __init__(
        self,
        model_type: str | Any = "logistic_regression",
        model_params: dict[str, Any] | None = None,
        scale_features: bool = True,
        seed: int = 42,
    ) -> None:
        self._custom_estimator = None if isinstance(model_type, str) else model_type
        self.model_type = model_type if isinstance(model_type, str) else model_type.__class__.__name__
        self.model_params = dict(model_params or {})
        self.scale_features = scale_features
        self.seed = seed
        super().__init__(name=f"sklearn:{self.model_type}")

        self._scaler: StandardScaler | None = StandardScaler() if scale_features else None
        self._estimator = self._build_estimator(seed=seed)
        self._classes: np.ndarray | None = None

    def _build_estimator(self, seed: int) -> Any:
        if self._custom_estimator is not None:
            est = clone(self._custom_estimator)
            if hasattr(est, "random_state"):
                est.set_params(random_state=seed)
            return est

        key = self.model_type.strip().lower()
        params = dict(self.model_params)
        if key == "logistic_regression":
            defaults = {"max_iter": 1000, "random_state": seed}
            defaults.update(params)
            return LogisticRegression(**defaults)
        if key == "random_forest":
            defaults = {"n_estimators": 100, "random_state": seed, "n_jobs": 1}
            defaults.update(params)
            return RandomForestClassifier(**defaults)
        if key == "gradient_boosting":
            defaults = {"n_estimators": 100, "random_state": seed}
            defaults.update(params)
            return GradientBoostingClassifier(**defaults)
        if key == "svc":
            defaults = {"kernel": "rbf", "random_state": seed}
            defaults.update(params)
            return CalibratedClassifierCV(SVC(**defaults), cv=3, ensemble=False)
        if key == "sgd_classifier":
            defaults = {"loss": "log_loss", "max_iter": 1000, "random_state": seed}
            defaults.update(params)
            return SGDClassifier(**defaults)
        raise ModelCapabilityError(
            f"Unsupported SklearnAdapter preset '{self.model_type}'. "
            f"Choose from {sorted(self.SUPPORTED_PRESETS)} or pass an estimator instance."
        )

    @property
    def capabilities(self) -> ModelCapabilities:
        has_proba = hasattr(self._estimator, "predict_proba")
        has_warm = hasattr(self._estimator, "warm_start")
        has_inc = hasattr(self._estimator, "partial_fit")
        has_grad = self.model_type.lower() in {"logistic_regression", "sgd_classifier"}
        return ModelCapabilities(
            supports_proba=has_proba,
            supports_embed=True,
            supports_mc_dropout=False,
            supports_warm_start=has_warm,
            supports_incremental=has_inc,
            supports_gradient_embedding=has_grad and has_proba,
            device="cpu",
        )

    def _prepare_X(self, X: np.ndarray, fit_scaler: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        if self._scaler is None:
            return arr
        if fit_scaler:
            return self._scaler.fit_transform(arr)
        return self._scaler.transform(arr)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        retrain_mode: str = "scratch",
        seed: int | None = None,
    ) -> dict[str, Any]:
        del validation_data  # Classical sklearn models fit strictly on labeled training data
        t0 = time.perf_counter()
        y_arr = np.asarray(y, dtype=np.int64)
        use_seed = self.seed if seed is None else seed

        if retrain_mode == "scratch" or not self._is_fitted:
            self._scaler = StandardScaler() if self.scale_features else None
            self._estimator = self._build_estimator(seed=use_seed)
            X_proc = self._prepare_X(X, fit_scaler=True)
            self._estimator.fit(X_proc, y_arr)
        elif retrain_mode == "warm_start":
            if hasattr(self._estimator, "warm_start"):
                self._estimator.set_params(warm_start=True)
                X_proc = self._prepare_X(X, fit_scaler=False)
                if self.model_type.lower() in {"random_forest", "gradient_boosting"}:
                    cur_n = int(self._estimator.get_params().get("n_estimators", 100))
                    self._estimator.set_params(n_estimators=cur_n + 20)
                self._estimator.fit(X_proc, y_arr)
            else:
                self._scaler = StandardScaler() if self.scale_features else None
                self._estimator = self._build_estimator(seed=use_seed)
                X_proc = self._prepare_X(X, fit_scaler=True)
                self._estimator.fit(X_proc, y_arr)
        elif retrain_mode == "incremental":
            if hasattr(self._estimator, "partial_fit"):
                X_proc = self._prepare_X(X, fit_scaler=False)
                classes = self._classes if self._classes is not None else np.unique(y_arr)
                self._estimator.partial_fit(X_proc, y_arr, classes=classes)
            else:
                raise ModelCapabilityError(
                    f"Model '{self.name}' does not support incremental partial_fit."
                )
        else:
            raise ValueError(f"Unknown retrain_mode='{retrain_mode}'.")

        self._classes = np.asarray(self._estimator.classes_, dtype=np.int64)
        self._n_classes = len(self._classes)
        self._is_fitted = True
        self._model_version += 1
        duration = time.perf_counter() - t0
        return {
            "train_duration_s": round(duration, 6),
            "n_samples": int(len(y_arr)),
            "retrain_mode": retrain_mode,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise ModelCapabilityError("Model must be fitted before calling predict().")
        X_proc = self._prepare_X(X, fit_scaler=False)
        return np.asarray(self._estimator.predict(X_proc), dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise ModelCapabilityError("Model must be fitted before calling predict_proba().")
        self.require_capability("supports_proba", "predict_proba")
        X_proc = self._prepare_X(X, fit_scaler=False)
        probs = np.asarray(self._estimator.predict_proba(X_proc), dtype=np.float64)
        if probs.ndim == 1:
            probs = np.column_stack([1.0 - probs, probs])
        return probs

    def embed(self, X: np.ndarray) -> np.ndarray:
        if self._scaler is not None and self._is_fitted:
            return self._prepare_X(X, fit_scaler=False)
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        return arr

    def last_layer_gradient_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Compute BADGE-style gradient embeddings using pseudo-labels (never ground-truth labels)."""
        self.require_capability("supports_gradient_embedding", "BADGESampling")
        X_proc = self._prepare_X(X, fit_scaler=False)
        probs = self.predict_proba(X)
        pseudo_y = np.argmax(probs, axis=1)
        n_samples, n_classes = probs.shape
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n_samples), pseudo_y] = 1.0
        delta = probs - one_hot  # (N, C)
        aug_x = np.hstack([X_proc, np.ones((n_samples, 1), dtype=X_proc.dtype)])  # (N, D+1)
        # Outer product flattened per sample: (N, C * (D+1))
        grad_emb = (delta[:, :, None] * aug_x[:, None, :]).reshape(n_samples, -1)
        return grad_emb.astype(np.float32)

    def clone_fresh(self, seed: int | None = None) -> SklearnAdapter:
        use_seed = self.seed if seed is None else seed
        if self._custom_estimator is not None:
            return SklearnAdapter(
                model_type=clone(self._custom_estimator),
                model_params=self.model_params,
                scale_features=self.scale_features,
                seed=use_seed,
            )
        return SklearnAdapter(
            model_type=self.model_type,
            model_params=self.model_params,
            scale_features=self.scale_features,
            seed=use_seed,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "adapter": "SklearnAdapter",
            "model_type": self.model_type,
            "model_params": self.model_params,
            "scale_features": self.scale_features,
            "seed": self.seed,
            "is_fitted": self._is_fitted,
            "model_version": self._model_version,
        }

    def save(self, directory: str | Path) -> dict[str, str]:
        """Save configuration and safe non-pickle parameters with SHA-256 checksums."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / "model_config.json"
        cfg = self.get_config()
        cfg["classes"] = self._classes.tolist() if self._classes is not None else None
        checksums: dict[str, str] = {}

        if not self._is_fitted:
            raise SerializationError("Cannot save an unfitted SklearnAdapter.")

        tensors: dict[str, np.ndarray] = {}
        if self._scaler is not None and hasattr(self._scaler, "mean_"):
            tensors["scaler_mean"] = np.ascontiguousarray(self._scaler.mean_, dtype=np.float64)
            tensors["scaler_scale"] = np.ascontiguousarray(self._scaler.scale_, dtype=np.float64)
            tensors["scaler_var"] = np.ascontiguousarray(self._scaler.var_, dtype=np.float64)

        if hasattr(self._estimator, "coef_") and hasattr(self._estimator, "intercept_"):
            tensors["coef"] = np.ascontiguousarray(self._estimator.coef_, dtype=np.float64)
            tensors["intercept"] = np.ascontiguousarray(self._estimator.intercept_, dtype=np.float64)
            tensors["classes"] = np.ascontiguousarray(self._estimator.classes_, dtype=np.int64)
            weights_path = out / "weights.safetensors"
            st_save_file(tensors, str(weights_path))
            checksums["weights.safetensors"] = _sha256_file(weights_path)
            cfg["serialization_format"] = "safetensors_linear"
        elif self.model_type.lower() == "random_forest":
            # Safe tree export without pickle
            tree_specs = []
            for est in self._estimator.estimators_:
                t = est.tree_
                tree_specs.append(
                    {
                        "children_left": t.children_left.tolist(),
                        "children_right": t.children_right.tolist(),
                        "feature": t.feature.tolist(),
                        "threshold": t.threshold.tolist(),
                        "value": t.value.tolist(),
                    }
                )
            rf_path = out / "rf_trees.json"
            rf_path.write_text(json.dumps(tree_specs), encoding="utf-8")
            checksums["rf_trees.json"] = _sha256_file(rf_path)
            if tensors:
                scaler_path = out / "scaler.safetensors"
                st_save_file(tensors, str(scaler_path))
                checksums["scaler.safetensors"] = _sha256_file(scaler_path)
            cfg["serialization_format"] = "json_trees"
        else:
            raise SerializationError(
                f"Safe pickle-free serialization is supported for linear models (logistic_regression, "
                f"sgd_classifier) and random_forest; got '{self.model_type}'."
            )

        cfg["checksums"] = checksums
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        checksums["model_config.json"] = _sha256_file(cfg_path)
        manifest_path = out / "checksums.sha256"
        manifest_path.write_text(
            "".join(f"{digest}  {fname}\n" for fname, digest in sorted(checksums.items())),
            encoding="utf-8",
        )
        return checksums

    @classmethod
    def load(cls, directory: str | Path) -> SklearnAdapter:
        """Load a serialized SklearnAdapter after verifying SHA-256 checksums."""
        src = Path(directory)
        cfg_path = src / "model_config.json"
        if not cfg_path.is_file():
            raise SerializationError(f"Missing model_config.json in {src}.")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for fname, expected in cfg.get("checksums", {}).items():
            fpath = src / fname
            if not fpath.is_file() or _sha256_file(fpath) != expected:
                raise SerializationError(f"SHA-256 verification failed for {fpath}.")

        adapter = cls(
            model_type=cfg["model_type"],
            model_params=cfg.get("model_params", {}),
            scale_features=cfg.get("scale_features", True),
            seed=cfg.get("seed", 42),
        )
        fmt = cfg.get("serialization_format")
        if fmt == "safetensors_linear":
            tensors = st_load_file(str(src / "weights.safetensors"))
            if adapter._scaler is not None and "scaler_mean" in tensors:
                adapter._scaler.mean_ = tensors["scaler_mean"]
                adapter._scaler.scale_ = tensors["scaler_scale"]
                adapter._scaler.var_ = tensors["scaler_var"]
                adapter._scaler.n_features_in_ = tensors["scaler_mean"].shape[0]
            adapter._estimator.coef_ = np.array(tensors["coef"], copy=True)
            adapter._estimator.intercept_ = np.array(tensors["intercept"], copy=True)
            adapter._estimator.classes_ = np.array(tensors["classes"], copy=True)
            adapter._estimator.n_features_in_ = int(tensors["coef"].shape[1])
            adapter._estimator.n_iter_ = np.array([1], dtype=np.int32)
            adapter._classes = tensors["classes"]
            adapter._n_classes = len(adapter._classes)
            adapter._is_fitted = True
            adapter._model_version = int(cfg.get("model_version", 1))
            return adapter

        raise SerializationError(
            f"Direct reconstruction for serialization_format='{fmt}' is restricted to safe linear tensors."
        )

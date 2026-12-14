"""Feature embedding engine with bounded LRU cache and leakage-safe fitting."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from activelooplab.models.base import ModelAdapter


class FeatureEmbeddingEngine:
    """Computes raw normalized, PCA, or model penultimate embeddings with cache invalidation."""

    def __init__(
        self,
        mode: str = "model",
        pca_components: int = 32,
        max_cache_entries: int = 16,
    ) -> None:
        if mode not in {"raw_normalized", "pca", "model"}:
            raise ValueError(f"Unsupported embedding mode '{mode}'.")
        self.mode = mode
        self.pca_components = pca_components
        self.max_cache_entries = max_cache_entries

        self._scaler: StandardScaler | None = None
        self._pca: PCA | None = None
        self._fitted_model_version: int = -1
        self._cache: OrderedDict[tuple[int, str, str], np.ndarray] = OrderedDict()

    @property
    def cache_size_bytes(self) -> int:
        return sum(arr.nbytes for arr in self._cache.values())

    def invalidate_cache(self) -> None:
        self._cache.clear()

    def fit_transform_allowed(
        self,
        X_allowed: np.ndarray,
        sample_ids: Sequence[str] | None = None,
        model: ModelAdapter | None = None,
    ) -> np.ndarray:
        """Fit embedding transforms ONLY on permitted training features (never validation/test)."""
        model_ver = model.model_version if model is not None else 0
        if model_ver != self._fitted_model_version:
            self.invalidate_cache()
            self._fitted_model_version = model_ver

        if self.mode == "model" and model is not None and model.is_fitted and model.capabilities.supports_embed:
            return model.embed(X_allowed).astype(np.float32)

        flat = X_allowed.reshape(X_allowed.shape[0], -1).astype(np.float32)
        self._scaler = StandardScaler()
        normed = self._scaler.fit_transform(flat).astype(np.float32)
        if self.mode == "pca":
            n_comp = max(1, min(self.pca_components, normed.shape[0], normed.shape[1]))
            self._pca = PCA(n_components=n_comp, random_state=42)
            return self._pca.fit_transform(normed).astype(np.float32)
        return normed

    def transform(
        self,
        X: np.ndarray,
        sample_ids: Sequence[str] | None = None,
        model: ModelAdapter | None = None,
    ) -> np.ndarray:
        """Transform features using cached or freshly computed representations."""
        model_ver = model.model_version if model is not None else 0
        if model_ver != self._fitted_model_version:
            self.invalidate_cache()
            self._fitted_model_version = model_ver

        ids_key = (
            hashlib.sha256("|".join(sample_ids).encode("utf-8")).hexdigest()[:16]
            if sample_ids is not None
            else str(X.shape)
        )
        cache_key = (model_ver, self.mode, ids_key)
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        if self.mode == "model" and model is not None and model.is_fitted and model.capabilities.supports_embed:
            emb = model.embed(X).astype(np.float32)
        else:
            flat = X.reshape(X.shape[0], -1).astype(np.float32)
            if self._scaler is not None:
                normed = self._scaler.transform(flat).astype(np.float32)
            else:
                normed = flat
            if self.mode == "pca" and self._pca is not None:
                emb = self._pca.transform(normed).astype(np.float32)
            else:
                emb = normed

        self._cache[cache_key] = emb
        while len(self._cache) > self.max_cache_entries:
            self._cache.popitem(last=False)
        return emb

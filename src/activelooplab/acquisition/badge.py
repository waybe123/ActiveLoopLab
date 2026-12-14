"""BADGE acquisition: pseudo-label last-layer gradient embeddings + k-means++ selection."""

from __future__ import annotations

import time

import numpy as np

from activelooplab.acquisition.base import AcquisitionResult, AcquisitionStrategy
from activelooplab.datasets.pool import SampleView
from activelooplab.exceptions import ModelCapabilityError
from activelooplab.models.base import ModelAdapter


def kmeans_pp_select(embeddings: np.ndarray, k: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Select ``k`` indices using k-means++ D^2 weighted sampling over ``embeddings``.

    Starts with the point of largest L2 gradient norm (deterministic seed tie-break) and
    sequentially samples proportional to squared distance to the closest chosen center.
    Never uses ground-truth labels.
    """
    n = embeddings.shape[0]
    k = min(k, n)
    if k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    rng = np.random.default_rng(seed)

    first = int(np.argmax(norms))
    selected = [first]
    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[first] = True

    diff0 = embeddings.astype(np.float64) - embeddings[first].astype(np.float64)
    min_d2 = np.sum(diff0 ** 2, axis=1)

    for _ in range(1, k):
        weights = np.where(selected_mask, 0.0, np.maximum(min_d2, 0.0))
        total = float(np.sum(weights))
        if total <= 1e-18:
            remaining = np.where(~selected_mask)[0]
            pick = int(rng.choice(remaining))
        else:
            probs = weights / total
            pick = int(rng.choice(n, p=probs))
        selected.append(pick)
        selected_mask[pick] = True
        diff = embeddings.astype(np.float64) - embeddings[pick].astype(np.float64)
        d2 = np.sum(diff ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    return np.asarray(selected, dtype=np.int64), norms


class BADGESampling(AcquisitionStrategy):
    """Batch Active learning by Diverse Gradient Embeddings (Ash et al., 2020).

    Uses pseudo-labels ``y_hat = argmax p(y|x)`` to construct last-layer gradient
    embeddings ``g_x = (p - e_{y_hat}) ⊗ h(x)``, strictly without accessing hidden labels.
    """

    name = "badge"

    def __init__(self, chunk_size: int = 2048) -> None:
        super().__init__(chunk_size=chunk_size)

    def select(
        self,
        unlabeled: SampleView,
        model: ModelAdapter | None,
        batch_size: int,
        labeled_features: np.ndarray | None = None,
        labeled_labels: np.ndarray | None = None,
        seed: int = 42,
    ) -> AcquisitionResult:
        del labeled_features, labeled_labels
        if model is None or not model.is_fitted:
            raise ModelCapabilityError("BADGESampling requires a fitted ModelAdapter.")
        model.require_capability("supports_gradient_embedding", "BADGESampling")

        t_start = time.perf_counter()
        grad_emb = model.last_layer_gradient_embeddings(unlabeled.features)
        t_scored = time.perf_counter()
        selected, grad_norms = kmeans_pp_select(grad_emb, k=batch_size, seed=seed)
        return self._build_result(
            unlabeled,
            selected,
            grad_norms,
            t_start,
            t_scored,
            metadata={"gradient_embedding_dim": int(grad_emb.shape[1])},
        )

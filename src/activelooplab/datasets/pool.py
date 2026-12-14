"""Dataset pool management, state transitions, fingerprinting, and hidden label isolation."""

from __future__ import annotations

import hashlib
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from activelooplab.exceptions import DataLeakageError, DatasetValidationError


class SampleState(str, Enum):
    """Lifecycle states for dataset samples in active learning."""

    LABELED = "labeled"
    UNLABELED = "unlabeled"
    VALIDATION = "validation"
    TEST = "test"
    PENDING_ANNOTATION = "pending_annotation"
    REJECTED = "rejected"


@dataclass(frozen=True)
class SampleView:
    """Read-only view of sample features without exposing hidden ground-truth labels."""

    sample_ids: tuple[str, ...]
    features: np.ndarray
    metadata: tuple[dict[str, Any], ...]


class _HiddenLabelVault:
    """Isolated store for benchmark ground-truth labels, inaccessible to acquisition algorithms."""

    def __init__(self, labels_by_id: dict[str, Any]) -> None:
        self.__labels: dict[str, Any] = dict(labels_by_id)

    def has_label(self, sample_id: str) -> bool:
        return sample_id in self.__labels and self.__labels[sample_id] is not None

    def _reveal_for_oracle(self, sample_ids: Sequence[str]) -> dict[str, Any]:
        """Reveal labels ONLY when invoked by an authorized SimulationOracle."""
        revealed: dict[str, Any] = {}
        for sid in sample_ids:
            if sid not in self.__labels or self.__labels[sid] is None:
                raise DatasetValidationError(f"Hidden label not available for sample_id='{sid}'.")
            revealed[sid] = self.__labels[sid]
        return revealed

    def _split_labels(self, sample_ids: Sequence[str]) -> np.ndarray:
        """Internal helper for explicitly authorized evaluation splits (validation/test)."""
        return np.asarray([self.__labels[sid] for sid in sample_ids])


def _is_missing_label(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, str) and val.strip() in {"", "nan", "NaN", "None", "null", "NULL"}:
        return True
    return False


def _compute_array_fingerprint(features: np.ndarray) -> str:
    hasher = hashlib.sha256()
    hasher.update(str(features.shape).encode("utf-8"))
    hasher.update(str(features.dtype).encode("utf-8"))
    contiguous = np.ascontiguousarray(features)
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


def _hash_sample_row(row: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()


@dataclass
class DatasetPool:
    """Manages immutable input features alongside mutable sample states and isolated labels.

    Unlabeled ground-truth labels (if provided for simulation benchmarks) are kept inside an
    isolated ``_HiddenLabelVault`` and are never returned by unlabeled feature accessors.
    """

    features: np.ndarray
    sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...] | None = None
    metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    max_samples: int = 250_000

    def __post_init__(self) -> None:
        self.features = np.asarray(self.features)
        if self.features.ndim < 2:
            raise DatasetValidationError(
                f"Expected features with at least 2 dimensions, got shape {self.features.shape}."
            )
        n_samples = self.features.shape[0]
        if n_samples == 0:
            raise DatasetValidationError("Dataset cannot be empty.")
        if n_samples > self.max_samples:
            raise DatasetValidationError(
                f"Dataset has {n_samples} samples which exceeds max_samples={self.max_samples}."
            )
        if np.issubdtype(self.features.dtype, np.floating) and not np.all(np.isfinite(self.features)):
            raise DatasetValidationError("Features contain NaN or infinite values.")
        if len(self.sample_ids) != n_samples:
            raise DatasetValidationError("Length of sample_ids must match number of samples.")
        if len(set(self.sample_ids)) != n_samples:
            raise DatasetValidationError("Duplicate sample_ids detected; every sample ID must be unique.")

        self._id_to_index: dict[str, int] = {sid: idx for idx, sid in enumerate(self.sample_ids)}
        self._states: dict[str, SampleState] = {sid: SampleState.UNLABELED for sid in self.sample_ids}
        self._observed_labels: dict[str, Any] = {}
        self._hidden_vault: _HiddenLabelVault | None = None
        self._fingerprint: str = _compute_array_fingerprint(self.features)
        self._label_to_int: dict[Any, int] = {}
        self._int_to_label: dict[int, Any] = {}

        for sid in self.sample_ids:
            self.metadata.setdefault(sid, {})

    @classmethod
    def from_arrays(
        cls,
        X: np.ndarray,
        y: Sequence[Any] | np.ndarray | None = None,
        sample_ids: Sequence[str] | None = None,
        feature_names: Sequence[str] | None = None,
        class_names: Sequence[str] | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
        hide_labels: bool = True,
        max_samples: int = 250_000,
    ) -> DatasetPool:
        """Create a DatasetPool from feature arrays and optional ground-truth/partial labels."""
        X_arr = np.asarray(X, dtype=np.float32 if np.issubdtype(np.asarray(X).dtype, np.floating) else None)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        n_samples = X_arr.shape[0]
        if sample_ids is None:
            ids = tuple(f"smp_{i:06d}_{uuid.uuid5(uuid.NAMESPACE_DNS, str(i)).hex[:6]}" for i in range(n_samples))
        else:
            ids = tuple(str(s) for s in sample_ids)

        if feature_names is None:
            if X_arr.ndim == 2:
                fnames = tuple(f"f_{j}" for j in range(X_arr.shape[1]))
            else:
                fnames = tuple(f"dim_{j}" for j in range(int(np.prod(X_arr.shape[1:]))))
        else:
            fnames = tuple(str(f) for f in feature_names)

        meta_map: dict[str, dict[str, Any]] = {}
        if metadata is not None:
            if len(metadata) != n_samples:
                raise DatasetValidationError("Metadata length must match number of samples.")
            for sid, m in zip(ids, metadata, strict=True):
                meta_map[sid] = dict(m)

        pool = cls(
            features=X_arr,
            sample_ids=ids,
            feature_names=fnames,
            class_names=tuple(str(c) for c in class_names) if class_names is not None else None,
            metadata=meta_map,
            max_samples=max_samples,
        )

        if y is not None:
            if len(y) != n_samples:
                raise DatasetValidationError("Label array length must match number of features.")
            hidden_map: dict[str, Any] = {}
            valid_labels: list[Any] = []
            for sid, lbl in zip(ids, y, strict=True):
                if not _is_missing_label(lbl):
                    py_lbl = lbl.item() if isinstance(lbl, np.generic) else lbl
                    valid_labels.append(py_lbl)
                    if hide_labels:
                        hidden_map[sid] = py_lbl
                    else:
                        pool._observed_labels[sid] = py_lbl
                        pool._states[sid] = SampleState.LABELED
            pool._register_label_vocabulary(valid_labels)
            if hide_labels:
                pool._hidden_vault = _HiddenLabelVault(hidden_map)

        return pool

    def _register_label_vocabulary(self, labels: Iterable[Any]) -> None:
        unique_sorted = sorted(set(labels), key=lambda x: str(x))
        for val in unique_sorted:
            if val not in self._label_to_int:
                idx = len(self._label_to_int)
                self._label_to_int[val] = idx
                self._int_to_label[idx] = val

    @property
    def fingerprint(self) -> str:
        """SHA-256 fingerprint of the underlying feature array."""
        return self._fingerprint

    @property
    def total_samples(self) -> int:
        return len(self.sample_ids)

    @property
    def num_classes(self) -> int:
        if self.class_names is not None:
            return len(self.class_names)
        return len(self._label_to_int)

    def state_counts(self) -> dict[str, int]:
        """Return counts of samples in each pool state."""
        counts = Counter(state.value for state in self._states.values())
        return {state.value: counts.get(state.value, 0) for state in SampleState}

    def ids_in_state(self, state: SampleState) -> list[str]:
        """Return sample IDs currently in ``state`` in deterministic order."""
        return [sid for sid in self.sample_ids if self._states[sid] == state]

    def get_state(self, sample_id: str) -> SampleState:
        if sample_id not in self._states:
            raise DatasetValidationError(f"Unknown sample_id '{sample_id}'.")
        return self._states[sample_id]

    def get_features_by_ids(self, sample_ids: Sequence[str]) -> np.ndarray:
        """Return feature array for the requested sample IDs (never returns labels)."""
        indices = [self._id_to_index[sid] for sid in sample_ids]
        return self.features[indices]

    def get_labeled_data(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Return (sample_ids, X, y_encoded) ONLY for samples in LABELED state."""
        labeled_ids = self.ids_in_state(SampleState.LABELED)
        if not labeled_ids:
            raise DatasetValidationError("Labeled pool is currently empty.")
        X = self.get_features_by_ids(labeled_ids)
        raw_labels = [self._observed_labels[sid] for sid in labeled_ids]
        self._register_label_vocabulary(raw_labels)
        y = np.asarray([self._label_to_int[lbl] for lbl in raw_labels], dtype=np.int64)
        return labeled_ids, X, y

    def get_unlabeled_data(self) -> SampleView:
        """Return read-only feature view for UNLABELED pool (strictly excludes hidden labels)."""
        unlabeled_ids = tuple(self.ids_in_state(SampleState.UNLABELED))
        X = self.get_features_by_ids(unlabeled_ids) if unlabeled_ids else self.features[:0]
        meta = tuple(dict(self.metadata[sid]) for sid in unlabeled_ids)
        return SampleView(sample_ids=unlabeled_ids, features=X, metadata=meta)

    def get_evaluation_data(self, split: SampleState) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Return (sample_ids, X, y_encoded) for VALIDATION or TEST split only."""
        if split not in {SampleState.VALIDATION, SampleState.TEST}:
            raise DataLeakageError(
                f"Evaluation data access is restricted to VALIDATION or TEST splits, got {split}."
            )
        split_ids = self.ids_in_state(split)
        if not split_ids:
            raise DatasetValidationError(f"Split {split.value} is empty.")
        X = self.get_features_by_ids(split_ids)
        raw_labels = []
        for sid in split_ids:
            if sid in self._observed_labels:
                raw_labels.append(self._observed_labels[sid])
            elif self._hidden_vault is not None and self._hidden_vault.has_label(sid):
                raw_labels.append(self._hidden_vault._split_labels([sid])[0])
            else:
                raise DatasetValidationError(f"Split sample '{sid}' has no label.")
        self._register_label_vocabulary(raw_labels)
        y = np.asarray([self._label_to_int[lbl] for lbl in raw_labels], dtype=np.int64)
        return split_ids, X, y

    def encode_labels(self, labels: Sequence[Any]) -> np.ndarray:
        self._register_label_vocabulary(labels)
        return np.asarray([self._label_to_int[lbl] for lbl in labels], dtype=np.int64)

    def decode_labels(self, encoded: Sequence[int]) -> list[Any]:
        return [self._int_to_label[int(i)] for i in encoded]

    def split_train_val_test(
        self,
        val_size: float | int = 0.15,
        test_size: float | int = 0.20,
        seed: int = 42,
        stratify: bool = True,
    ) -> dict[str, int]:
        """Partition pool into disjoint candidate training pool, VALIDATION, and TEST splits.

        Validation and test samples are permanently excluded from active learning acquisition.
        """
        if self._hidden_vault is None and not self._observed_labels:
            raise DatasetValidationError("Cannot create stratified val/test splits without labels.")

        all_indices = np.arange(self.total_samples)
        all_labels = []
        for sid in self.sample_ids:
            if sid in self._observed_labels:
                all_labels.append(self._observed_labels[sid])
            elif self._hidden_vault is not None and self._hidden_vault.has_label(sid):
                all_labels.append(self._hidden_vault._split_labels([sid])[0])
            else:
                all_labels.append("__missing__")

        strat_arr = np.asarray(all_labels) if stratify and "__missing__" not in all_labels else None

        train_val_idx, test_idx = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=seed,
            stratify=strat_arr,
        )

        if isinstance(val_size, float):
            rel_val = val_size / max(1e-9, (1.0 - (test_size if isinstance(test_size, float) else test_size / self.total_samples)))
        else:
            rel_val = val_size

        strat_tv = strat_arr[train_val_idx] if strat_arr is not None else None
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=rel_val,
            random_state=seed + 1,
            stratify=strat_tv,
        )

        for idx in train_idx:
            sid = self.sample_ids[int(idx)]
            if sid not in self._observed_labels:
                self._states[sid] = SampleState.UNLABELED
        for idx in val_idx:
            self._states[self.sample_ids[int(idx)]] = SampleState.VALIDATION
        for idx in test_idx:
            self._states[self.sample_ids[int(idx)]] = SampleState.TEST

        return {
            "pool_candidates": len(train_idx),
            "validation": len(val_idx),
            "test": len(test_idx),
        }

    def seed_initial_labeled_pool(
        self,
        n_initial: int,
        seed: int = 42,
        stratified: bool = False,
    ) -> list[str]:
        """Move ``n_initial`` samples from UNLABELED to LABELED using isolated hidden labels.

        Note: If ``stratified=True``, initial seed uses hidden labels solely for initial balanced
        seed setup (equivalent to an initial seed oracle call). Set ``stratified=False`` for pure
        random initial seeding without label inspection.
        """
        unlabeled_ids = self.ids_in_state(SampleState.UNLABELED)
        if n_initial <= 0:
            raise DatasetValidationError("n_initial must be positive.")
        if n_initial > len(unlabeled_ids):
            raise DatasetValidationError(
                f"Requested n_initial={n_initial} exceeds unlabeled pool size {len(unlabeled_ids)}."
            )
        if self._hidden_vault is None:
            raise DatasetValidationError(
                "No hidden label vault available for automatic initial seeding. "
                "Provide pre-labeled samples or import labels via AnnotationManager."
            )

        rng = np.random.default_rng(seed)
        if not stratified:
            chosen_idx = rng.choice(len(unlabeled_ids), size=n_initial, replace=False)
            chosen_ids = [unlabeled_ids[int(i)] for i in sorted(chosen_idx)]
        else:
            labels = self._hidden_vault._split_labels(unlabeled_ids)
            by_cls: dict[Any, list[str]] = {}
            for sid, lbl in zip(unlabeled_ids, labels, strict=True):
                by_cls.setdefault(lbl, []).append(sid)
            chosen_ids = []
            classes = sorted(by_cls.keys(), key=lambda x: str(x))
            per_cls = max(1, n_initial // len(classes))
            for cls in classes:
                c_ids = by_cls[cls]
                take = min(per_cls, len(c_ids), n_initial - len(chosen_ids))
                if take > 0:
                    picks = rng.choice(len(c_ids), size=take, replace=False)
                    chosen_ids.extend(c_ids[int(i)] for i in picks)
            remaining = [sid for sid in unlabeled_ids if sid not in set(chosen_ids)]
            if len(chosen_ids) < n_initial and remaining:
                extra = rng.choice(len(remaining), size=n_initial - len(chosen_ids), replace=False)
                chosen_ids.extend(remaining[int(i)] for i in extra)

        revealed = self._hidden_vault._reveal_for_oracle(chosen_ids)
        self.apply_annotations(revealed)
        return chosen_ids

    def mark_pending_annotation(self, sample_ids: Sequence[str]) -> None:
        """Transition UNLABELED samples to PENDING_ANNOTATION."""
        for sid in sample_ids:
            state = self.get_state(sid)
            if state != SampleState.UNLABELED:
                raise DataLeakageError(
                    f"Cannot request annotation for sample '{sid}' in state '{state.value}'."
                )
        for sid in sample_ids:
            self._states[sid] = SampleState.PENDING_ANNOTATION

    def apply_annotations(self, annotations: dict[str, Any]) -> list[str]:
        """Commit human or oracle annotations into LABELED pool."""
        newly_labeled: list[str] = []
        for sid, label in annotations.items():
            state = self.get_state(sid)
            if state in {SampleState.VALIDATION, SampleState.TEST}:
                raise DataLeakageError(
                    f"Refusing to mutate protected split sample '{sid}' ({state.value})."
                )
            if state == SampleState.LABELED:
                raise DatasetValidationError(f"Duplicate annotation detected for already labeled '{sid}'.")
            if _is_missing_label(label):
                raise DatasetValidationError(f"Missing/invalid label for sample '{sid}'.")
            py_lbl = label.item() if isinstance(label, np.generic) else label
            self._observed_labels[sid] = py_lbl
            self._states[sid] = SampleState.LABELED
            newly_labeled.append(sid)
        self._register_label_vocabulary(annotations.values())
        return newly_labeled

    def reject_samples(self, sample_ids: Sequence[str], reason: str = "rejected") -> None:
        """Mark samples as REJECTED so they are excluded from training and future acquisition."""
        for sid in sample_ids:
            state = self.get_state(sid)
            if state in {SampleState.VALIDATION, SampleState.TEST}:
                raise DataLeakageError(f"Cannot reject protected split sample '{sid}'.")
            self._states[sid] = SampleState.REJECTED
            self.metadata[sid]["rejection_reason"] = reason

    def detect_duplicates(self) -> list[tuple[str, str]]:
        """Detect exact feature duplicates across the dataset via SHA-256 row hashing."""
        seen: dict[str, str] = {}
        duplicates: list[tuple[str, str]] = []
        for idx, sid in enumerate(self.sample_ids):
            h = _hash_sample_row(self.features[idx])
            if h in seen:
                duplicates.append((seen[h], sid))
            else:
                seen[h] = sid
        return duplicates

    def labeled_class_distribution(self) -> dict[str, int]:
        """Return class counts observed in the LABELED pool."""
        counts = Counter(
            str(self._observed_labels[sid]) for sid in self.ids_in_state(SampleState.LABELED)
        )
        return dict(sorted(counts.items()))

    def export_state_manifest(self) -> dict[str, Any]:
        """Export pool states and observed labels without mutating original feature files."""
        return {
            "fingerprint": self._fingerprint,
            "total_samples": self.total_samples,
            "feature_names": list(self.feature_names),
            "class_names": list(self.class_names) if self.class_names else None,
            "states": {sid: st.value for sid, st in self._states.items()},
            "observed_labels": dict(self._observed_labels),
            "metadata": self.metadata,
        }

    def restore_state_manifest(self, manifest: dict[str, Any]) -> None:
        """Restore sample states and observed labels, verifying dataset fingerprint match."""
        if manifest.get("fingerprint") != self._fingerprint:
            raise DatasetValidationError(
                "Manifest fingerprint mismatch: dataset features do not match saved experiment."
            )
        states = manifest["states"]
        if set(states.keys()) != set(self.sample_ids):
            raise DatasetValidationError("Manifest sample_ids do not match current DatasetPool.")
        for sid, st_val in states.items():
            self._states[sid] = SampleState(st_val)
        self._observed_labels = dict(manifest.get("observed_labels", {}))
        self._register_label_vocabulary(self._observed_labels.values())
        for sid, meta in manifest.get("metadata", {}).items():
            if sid in self.metadata:
                self.metadata[sid] = dict(meta)

    def _reveal_from_oracle(self, sample_ids: Sequence[str]) -> dict[str, Any]:
        """Restricted bridge used exclusively by SimulationOracle."""
        if self._hidden_vault is None:
            raise DatasetValidationError("No hidden label vault exists on this DatasetPool.")
        for sid in sample_ids:
            state = self.get_state(sid)
            if state not in {SampleState.UNLABELED, SampleState.PENDING_ANNOTATION}:
                raise DataLeakageError(
                    f"Oracle access denied for sample '{sid}' in state '{state.value}'."
                )
        return self._hidden_vault._reveal_for_oracle(sample_ids)

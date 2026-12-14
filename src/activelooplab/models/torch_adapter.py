"""PyTorch model adapter supporting MLP, SmallCNN, LightResNet, MC Dropout, BADGE, and Safetensors."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_torch
from safetensors.torch import save_file as st_save_torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from activelooplab.exceptions import ModelCapabilityError, SerializationError
from activelooplab.models.base import ModelAdapter, ModelCapabilities


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class MLPClassifierNet(nn.Module):
    """Lightweight multilayer perceptron with Dropout and penultimate embedding hook."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = input_dim
        for h_d in hidden_dims:
            layers.append(nn.Linear(in_d, h_d))
            layers.append(nn.BatchNorm1d(h_d))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            in_d = h_d
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_d, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            x = x.flatten(1)
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.classifier(feats)


class SmallCNN(nn.Module):
    """Compact convolutional network tailored for 28x28 or 32x32 image datasets (<6 GB VRAM)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        dropout: float = 0.25,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(p=dropout * 0.5),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, embed_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            side = int(round(x.shape[1] ** 0.5))
            x = x.view(x.shape[0], 1, side, side)
        h = self.features(x)
        return self.proj(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.classifier(feats)


class _ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class LightResNet(nn.Module):
    """Lightweight residual network for image active learning on laptop GPUs."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        base_channels: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
        )
        self.block1 = _ResBlock(base_channels)
        self.down = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(),
        )
        self.block2 = _ResBlock(base_channels * 2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(base_channels * 2, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            side = int(round(x.shape[1] ** 0.5))
            x = x.view(x.shape[0], 1, side, side)
        h = self.stem(x)
        h = self.block1(h)
        h = self.down(h)
        h = self.block2(h)
        h = self.pool(h).flatten(1)
        return self.drop(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class TorchAdapter(ModelAdapter):
    """PyTorch model adapter with controlled MC Dropout, AMP, Safetensors, and OOM fallback."""

    def __init__(
        self,
        architecture: str = "mlp",
        input_dim: int | None = None,
        in_channels: int = 1,
        num_classes: int | None = None,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.25,
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int | None = 5,
        device: str = "auto",
        use_amp: bool = False,
        scale_tabular: bool = True,
        seed: int = 42,
        module_factory: Callable[[int, int], nn.Module] | None = None,
    ) -> None:
        self.architecture = architecture.lower()
        self.input_dim = input_dim
        self.in_channels = in_channels
        self.num_classes_init = num_classes
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience
        self.device_pref = device
        self.use_amp = use_amp
        self.scale_tabular = scale_tabular
        self.seed = seed
        self.module_factory = module_factory

        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device
        self.device = torch.device(resolved_device)

        super().__init__(name=f"torch:{self.architecture}")
        self._net: nn.Module | None = None
        self._scaler: StandardScaler | None = None
        self._classes: np.ndarray | None = None

    def _build_network(self, X: np.ndarray, num_classes: int, seed: int) -> nn.Module:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if self.module_factory is not None:
            feat_dim = X.shape[1] if X.ndim == 2 else int(np.prod(X.shape[1:]))
            net = self.module_factory(feat_dim, num_classes)
        elif self.architecture == "mlp":
            feat_dim = self.input_dim or (X.shape[1] if X.ndim == 2 else int(np.prod(X.shape[1:])))
            net = MLPClassifierNet(
                input_dim=feat_dim,
                num_classes=num_classes,
                hidden_dims=self.hidden_dims,
                dropout=self.dropout,
            )
        elif self.architecture == "small_cnn":
            ch = X.shape[1] if X.ndim == 4 else self.in_channels
            net = SmallCNN(in_channels=ch, num_classes=num_classes, dropout=self.dropout)
        elif self.architecture == "light_resnet":
            ch = X.shape[1] if X.ndim == 4 else self.in_channels
            net = LightResNet(in_channels=ch, num_classes=num_classes, dropout=self.dropout)
        else:
            raise ModelCapabilityError(
                f"Unknown TorchAdapter architecture '{self.architecture}'. "
                "Choose from: mlp, small_cnn, light_resnet."
            )
        return net.to(self.device)

    def _has_dropout_layers(self) -> bool:
        if self._net is None:
            return self.dropout > 0.0
        return any(
            isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) for m in self._net.modules()
        )

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            supports_proba=True,
            supports_embed=True,
            supports_mc_dropout=self._has_dropout_layers(),
            supports_warm_start=True,
            supports_incremental=True,
            supports_gradient_embedding=True,
            device=str(self.device),
        )

    def _preprocess_X(self, X: np.ndarray, fit_scaler: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 2 and self.scale_tabular and self.architecture == "mlp":
            if fit_scaler:
                self._scaler = StandardScaler()
                return self._scaler.fit_transform(arr).astype(np.float32)
            if self._scaler is not None:
                return self._scaler.transform(arr).astype(np.float32)
        return arr

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        retrain_mode: str = "scratch",
        seed: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        use_seed = self.seed if seed is None else seed
        y_arr = np.asarray(y, dtype=np.int64)
        unique_classes = np.unique(y_arr)
        num_classes = self.num_classes_init or max(int(y_arr.max()) + 1, len(unique_classes))

        if retrain_mode == "scratch" or self._net is None:
            X_proc = self._preprocess_X(X, fit_scaler=True)
            self._net = self._build_network(X_proc, num_classes=num_classes, seed=use_seed)
            self._classes = np.arange(num_classes, dtype=np.int64)
        elif retrain_mode in {"warm_start", "incremental"}:
            X_proc = self._preprocess_X(X, fit_scaler=False)
        else:
            raise ValueError(f"Unknown retrain_mode='{retrain_mode}'.")

        n_epochs = max(1, self.epochs // 2) if retrain_mode == "incremental" else self.epochs
        train_ds = TensorDataset(torch.from_numpy(X_proc), torch.from_numpy(y_arr))
        eff_bs = max(2, min(self.batch_size, len(train_ds)))
        gen = torch.Generator().manual_seed(use_seed)
        drop_last = len(train_ds) > eff_bs and (len(train_ds) % eff_bs == 1)
        loader = DataLoader(train_ds, batch_size=eff_bs, shuffle=True, generator=gen, drop_last=drop_last)

        optimizer = torch.optim.AdamW(self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()
        scaler_amp = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.device.type == "cuda"))

        val_tensors = None
        if validation_data is not None:
            X_val, y_val = validation_data
            X_val_proc = self._preprocess_X(X_val, fit_scaler=False)
            val_tensors = (
                torch.from_numpy(X_val_proc).to(self.device),
                torch.from_numpy(np.asarray(y_val, dtype=np.int64)).to(self.device),
            )

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        patience_left = self.early_stopping_patience or n_epochs
        epochs_run = 0

        for _epoch in range(n_epochs):
            self._net.train()
            epochs_run += 1
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                try:
                    with torch.amp.autocast("cuda", enabled=(self.use_amp and self.device.type == "cuda")):
                        logits = self._net(bx)
                        loss = criterion(logits, by)
                    scaler_amp.scale(loss).backward()
                    scaler_amp.step(optimizer)
                    scaler_amp.update()
                except torch.cuda.OutOfMemoryError:
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    self.device = torch.device("cpu")
                    self._net = self._net.to(self.device)
                    bx, by = bx.to(self.device), by.to(self.device)
                    logits = self._net(bx)
                    loss = criterion(logits, by)
                    loss.backward()
                    optimizer.step()

            if val_tensors is not None:
                self._net.eval()
                with torch.no_grad():
                    vx, vy = val_tensors
                    if vx.device != self.device:
                        vx, vy = vx.to(self.device), vy.to(self.device)
                    v_loss = float(criterion(self._net(vx), vy).item())
                if v_loss < best_val_loss - 1e-5:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self._net.state_dict().items()}
                    patience_left = self.early_stopping_patience or n_epochs
                else:
                    patience_left -= 1
                    if self.early_stopping_patience is not None and patience_left <= 0:
                        break

        if best_state is not None:
            self._net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        self._net.eval()
        self._n_classes = num_classes
        self._is_fitted = True
        self._model_version += 1
        return {
            "train_duration_s": round(time.perf_counter() - t0, 6),
            "epochs_run": epochs_run,
            "n_samples": int(len(y_arr)),
            "device": str(self.device),
            "retrain_mode": retrain_mode,
        }

    def _batched_forward(self, X: np.ndarray, extract_features: bool = False) -> np.ndarray:
        if not self._is_fitted or self._net is None:
            raise ModelCapabilityError("TorchAdapter must be fitted before inference.")
        X_proc = self._preprocess_X(X, fit_scaler=False)
        self._net.eval()
        outputs: list[np.ndarray] = []
        bs = max(64, self.batch_size * 4)
        with torch.no_grad():
            for start in range(0, len(X_proc), bs):
                batch = torch.from_numpy(X_proc[start : start + bs]).to(self.device)
                if extract_features and hasattr(self._net, "forward_features"):
                    out = self._net.forward_features(batch)
                else:
                    out = self._net(batch)
                outputs.append(out.detach().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._batched_forward(X, extract_features=False)
        logits_t = torch.from_numpy(logits)
        return torch.softmax(logits_t, dim=-1).numpy().astype(np.float64)

    def embed(self, X: np.ndarray) -> np.ndarray:
        if self._net is None or not self._is_fitted:
            raise ModelCapabilityError("TorchAdapter must be fitted before calling embed().")
        if hasattr(self._net, "forward_features"):
            return self._batched_forward(X, extract_features=True).astype(np.float32)
        return self._batched_forward(X, extract_features=False).astype(np.float32)

    def predict_mc_dropout(
        self,
        X: np.ndarray,
        n_passes: int = 20,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Run ``n_passes`` stochastic forward passes with ONLY dropout layers active.

        BatchNorm running statistics are strictly preserved in eval mode, and the original
        module training/eval states are restored upon completion.
        """
        if not self._is_fitted or self._net is None:
            raise ModelCapabilityError("TorchAdapter must be fitted before calling predict_mc_dropout().")
        self.require_capability("supports_mc_dropout", "MCDropout")
        if n_passes < 2:
            raise ValueError("n_passes must be >= 2 for Monte Carlo Dropout.")

        X_proc = self._preprocess_X(X, fit_scaler=False)
        bs = batch_size or max(64, self.batch_size * 4)

        prior_states = {name: mod.training for name, mod in self._net.named_modules()}
        passes: list[np.ndarray] = []
        try:
            self._net.eval()
            for mod in self._net.modules():
                if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                    mod.train()

            with torch.no_grad():
                for _ in range(n_passes):
                    chunks: list[np.ndarray] = []
                    for start in range(0, len(X_proc), bs):
                        batch = torch.from_numpy(X_proc[start : start + bs]).to(self.device)
                        probs = torch.softmax(self._net(batch), dim=-1)
                        chunks.append(probs.detach().cpu().numpy())
                    passes.append(np.concatenate(chunks, axis=0))
        finally:
            for name, mod in self._net.named_modules():
                mod.train(prior_states[name])

        return np.stack(passes, axis=0).astype(np.float64)  # (T, N, C)

    def last_layer_gradient_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Compute BADGE gradient embeddings g_x = (p - e_{y_hat}) ⊗ h(x) using pseudo-labels."""
        if not self._is_fitted or self._net is None:
            raise ModelCapabilityError("TorchAdapter must be fitted before BADGE embedding.")
        feats = self.embed(X)  # (N, D)
        probs = self.predict_proba(X)  # (N, C)
        pseudo_y = np.argmax(probs, axis=1)
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(len(probs)), pseudo_y] = 1.0
        delta = (probs - one_hot).astype(np.float32)  # (N, C)
        grad_emb = (delta[:, :, None] * feats[:, None, :]).reshape(len(probs), -1)
        return grad_emb.astype(np.float32)

    def clone_fresh(self, seed: int | None = None) -> TorchAdapter:
        return TorchAdapter(
            architecture=self.architecture,
            input_dim=self.input_dim,
            in_channels=self.in_channels,
            num_classes=self.num_classes_init,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            early_stopping_patience=self.early_stopping_patience,
            device=self.device_pref,
            use_amp=self.use_amp,
            scale_tabular=self.scale_tabular,
            seed=self.seed if seed is None else seed,
            module_factory=self.module_factory,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "adapter": "TorchAdapter",
            "architecture": self.architecture,
            "input_dim": self.input_dim,
            "in_channels": self.in_channels,
            "num_classes": self._n_classes or self.num_classes_init,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "early_stopping_patience": self.early_stopping_patience,
            "device": str(self.device),
            "use_amp": self.use_amp,
            "scale_tabular": self.scale_tabular,
            "seed": self.seed,
            "is_fitted": self._is_fitted,
            "model_version": self._model_version,
        }

    def save(self, directory: str | Path) -> dict[str, str]:
        if not self._is_fitted or self._net is None:
            raise SerializationError("Cannot save an unfitted TorchAdapter.")
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        weights_path = out / "model.safetensors"
        state = {k: v.detach().cpu().contiguous() for k, v in self._net.state_dict().items()}
        st_save_torch(state, str(weights_path))
        checksums = {"model.safetensors": _sha256_file(weights_path)}

        if self._scaler is not None and hasattr(self._scaler, "mean_"):
            from safetensors.numpy import save_file as st_save_np

            scaler_path = out / "scaler.safetensors"
            st_save_np(
                {
                    "mean": np.asarray(self._scaler.mean_, dtype=np.float64),
                    "scale": np.asarray(self._scaler.scale_, dtype=np.float64),
                    "var": np.asarray(self._scaler.var_, dtype=np.float64),
                },
                str(scaler_path),
            )
            checksums["scaler.safetensors"] = _sha256_file(scaler_path)

        cfg = self.get_config()
        cfg["checksums"] = checksums
        cfg_path = out / "model_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        checksums["model_config.json"] = _sha256_file(cfg_path)
        (out / "checksums.sha256").write_text(
            "".join(f"{d}  {f}\n" for f, d in sorted(checksums.items())),
            encoding="utf-8",
        )
        return checksums

    @classmethod
    def load(cls, directory: str | Path) -> TorchAdapter:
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
            architecture=cfg["architecture"],
            input_dim=cfg.get("input_dim"),
            in_channels=cfg.get("in_channels", 1),
            num_classes=cfg.get("num_classes"),
            hidden_dims=tuple(cfg.get("hidden_dims", [128, 64])),
            dropout=cfg.get("dropout", 0.25),
            epochs=cfg.get("epochs", 25),
            batch_size=cfg.get("batch_size", 64),
            lr=cfg.get("lr", 1e-3),
            weight_decay=cfg.get("weight_decay", 1e-4),
            early_stopping_patience=cfg.get("early_stopping_patience", 5),
            device=cfg.get("device", "cpu"),
            use_amp=cfg.get("use_amp", False),
            scale_tabular=cfg.get("scale_tabular", True),
            seed=cfg.get("seed", 42),
        )
        state = st_load_torch(str(src / "model.safetensors"))
        if adapter.architecture == "mlp" and adapter.input_dim is None:
            first_w = next(v for k, v in state.items() if k.endswith("weight") and v.ndim == 2)
            adapter.input_dim = int(first_w.shape[1])

        dummy = np.zeros((1, adapter.input_dim or 1), dtype=np.float32)
        adapter._net = adapter._build_network(dummy, num_classes=int(cfg["num_classes"]), seed=adapter.seed)
        adapter._net.load_state_dict({k: v.to(adapter.device) for k, v in state.items()})
        adapter._net.eval()

        scaler_path = src / "scaler.safetensors"
        if scaler_path.is_file():
            from safetensors.numpy import load_file as st_load_np

            sc = st_load_np(str(scaler_path))
            adapter._scaler = StandardScaler()
            adapter._scaler.mean_ = sc["mean"]
            adapter._scaler.scale_ = sc["scale"]
            adapter._scaler.var_ = sc["var"]
            adapter._scaler.n_features_in_ = sc["mean"].shape[0]

        adapter._n_classes = int(cfg["num_classes"])
        adapter._is_fitted = True
        adapter._model_version = int(cfg.get("model_version", 1))
        return adapter

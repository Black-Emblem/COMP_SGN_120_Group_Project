"""
2D Convolutional Neural Network (CNN) pipeline for vehicle sound classification.

Provides a configurable 4-block 2D CNN (``AudioCNN2D``), imbalance-aware training
with pure-PyTorch SpecAugment and early stopping, self-contained checkpoint persistence,
test-set evaluation with metrics/plots, and inference on raw ``.wav`` files or
DataFrame rows.
"""

from __future__ import annotations

import copy
import json
import os
import random
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Sequence

# Prevent Intel OpenMP duplicate-runtime aborts on Windows conda environments
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

import dataset_buider
import vehicle_sound_feature_extraction as vsfe


@dataclass
class CNN2DConfig:
    feature: str = "log_mel"
    label_level: str = "target"
    use_deltas: bool = True
    channels: tuple[int, ...] = (32, 64, 128, 256)
    dropout: float = 0.30
    batch_size: int = 32
    epochs: int = 500
    learning_rate: float = 0.001
    weight_decay: float = 0.0003
    label_smoothing: float = 0.05
    mixup_alpha: float = 0.2
    use_class_weights: bool = True
    class_weight_power: float = 0.5
    use_spec_augment: bool = True
    freq_mask_param: int = 8
    time_mask_param: int = 40
    num_freq_masks: int = 2
    num_time_masks: int = 2
    early_stopping_patience: int = 15
    early_stopping_metric: str = "val_loss"
    use_amp: bool = True
    confidence_threshold: float = 0.70
    sample_rate: int = 48000
    duration_sec: float = 6.0
    seed: int = random.randrange(1,1000)
    selected_classes: tuple[str, ...] | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "CNN2DConfig":
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        if "channels" in filtered and isinstance(filtered["channels"], list):
            filtered["channels"] = tuple(int(c) for c in filtered["channels"])
        if "selected_classes" in filtered and isinstance(filtered["selected_classes"], list):
            filtered["selected_classes"] = tuple(str(c) for c in filtered["selected_classes"])
        return cls(**filtered)


class _SEBlock2D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = torch.sigmoid(self.fc2(self.act(self.fc1(scale))))
        return x * scale


class _ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = _SEBlock2D(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        out = self.act(out + residual)
        h, w = out.size(2), out.size(3)
        if h >= 2 and w >= 2:
            return self.pool(out)
        if w >= 2:
            return F.max_pool2d(out, kernel_size=(1, 2), stride=(1, 2))
        if h >= 2:
            return F.max_pool2d(out, kernel_size=(2, 1), stride=(2, 1))
        return out


class AudioCNN2D(nn.Module):
    """
    4-block standard 2D CNN with BatchNorm, MaxPool, and concatenated Global
    Average + Global Max Pooling so any 2D spectrogram shape is supported.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: Sequence[int] = (32, 64, 128, 256),
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        channel_list = [int(c) for c in channels]
        if not channel_list:
            raise ValueError("channels must contain at least one channel width.")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}.")

        blocks: list[nn.Module] = []
        prev_ch = int(in_channels)
        for out_ch in channel_list:
            blocks.append(_ConvBlock2D(prev_ch, out_ch))
            prev_ch = out_ch

        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(channel_list[-1] * 2, int(num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        avg_pool = F.adaptive_avg_pool2d(x, 1).flatten(1)
        max_pool = F.adaptive_max_pool2d(x, 1).flatten(1)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return self.classifier(self.dropout(pooled))


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _temporal_delta(x: torch.Tensor) -> torch.Tensor:
    if x.size(-1) < 2:
        return torch.zeros_like(x)
    pad = (1, 1, 0, 0) if x.ndim == 4 else (1, 1)
    padded = F.pad(x, pad, mode="replicate")
    return 0.5 * (padded[..., 2:] - padded[..., :-2])


def append_deltas(x: torch.Tensor) -> torch.Tensor:
    """Stacks ``[x, delta(x), delta2(x)]`` along channel dimension 1."""
    d1 = _temporal_delta(x)
    d2 = _temporal_delta(d1)
    return torch.cat([x, d1, d2], dim=1)


def apply_spec_augment(
    x: torch.Tensor,
    freq_mask_param: int = 8,
    time_mask_param: int = 40,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """Pure-PyTorch 2D SpecAugment (frequency and time masking) on ``(B, C, F, T)``."""
    out = x.clone()
    batch_size, _, n_freq, n_time = out.shape

    max_f = min(int(freq_mask_param), max(0, n_freq - 1))
    max_t = min(int(time_mask_param), max(0, n_time - 1))

    for i in range(batch_size):
        if max_f > 0 and num_freq_masks > 0:
            for _ in range(num_freq_masks):
                f = random.randint(0, max_f)
                if f > 0:
                    f0 = random.randint(0, n_freq - f)
                    out[i, :, f0 : f0 + f, :] = 0.0

        if max_t > 0 and num_time_masks > 0:
            for _ in range(num_time_masks):
                t = random.randint(0, max_t)
                if t > 0:
                    t0 = random.randint(0, n_time - t)
                    out[i, :, :, t0 : t0 + t] = 0.0

    return out


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int,
    power: float = 1.0,
) -> torch.Tensor:
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    weights = np.ones(num_classes, dtype=np.float64)
    present = counts > 0
    if present.any():
        weights[present] = (total / (float(present.sum()) * counts[present])) ** float(power)
        weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def _collect_logits(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_deltas: bool = False,
    feature: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for xb, yb in loader:
        if isinstance(xb, dict):
            if feature is None:
                raise ValueError("Batch is a dict of features, but no feature name was provided.")
            xb = xb[feature]
        xb = xb.to(device, non_blocking=True)
        if use_deltas:
            xb = append_deltas(xb)
        logits = model(xb)
        all_logits.append(logits.cpu())
        all_labels.append(yb.cpu())
    if not all_logits:
        return torch.empty((0, 0), dtype=torch.float32), torch.empty((0,), dtype=torch.long)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def save_checkpoint(checkpoint_path: str | Path, payload: dict) -> Path:
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_model(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> dict:
    """Loads a self-contained 2D CNN checkpoint and returns the model bundle."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at '{path}'.")

    dev = resolve_device(device)
    payload = torch.load(path, map_location=dev, weights_only=False)

    model = AudioCNN2D(**payload["model_kwargs"])
    model.load_state_dict(payload["model_state_dict"])
    model.to(dev)
    model.eval()

    config = CNN2DConfig.from_dict(payload["config"])
    idx_to_label = {int(k): str(v) for k, v in payload["idx_to_label"].items()}
    label_to_idx = {str(k): int(v) for k, v in payload["label_to_idx"].items()}

    return {
        "model": model,
        "device": dev,
        "checkpoint_path": str(path.resolve()),
        "model_name": payload.get("model_name", "AudioCNN2D"),
        "model_kwargs": payload["model_kwargs"],
        "config": config,
        "feature_name": payload["feature_name"],
        "feature_shape": list(payload["feature_shape"]),
        "feature_dtype": payload.get("feature_dtype", "float32"),
        "is_image_feature": bool(payload.get("is_image_feature", vsfe.is_image_feature(payload["feature_name"]))),
        "image_size": list(payload["image_size"]) if payload.get("image_size") is not None else None,
        "image_source": payload.get("image_source"),
        "norm_mean": np.asarray(payload["norm_mean"], dtype=np.float32),
        "norm_std": np.asarray(payload["norm_std"], dtype=np.float32),
        "label_level": payload["label_level"],
        "target_classes": list(payload["target_classes"]),
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "temperature": float(payload.get("temperature", 1.0)),
        "metrics": dict(payload.get("metrics", {})),
    }


def plot_training_curves(history_df: pd.DataFrame, save_path: str | Path) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11, 4.5), dpi=150)
    FigureCanvasAgg(fig)

    ax_loss = fig.add_subplot(1, 2, 1)
    ax_loss.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", marker="o", markersize=3)
    ax_loss.plot(history_df["epoch"], history_df["val_loss"], label="Val Loss", marker="o", markersize=3)
    ax_loss.set_title("Training & Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_metric = fig.add_subplot(1, 2, 2)
    ax_metric.plot(history_df["epoch"], history_df["train_acc"], label="Train Acc", linestyle="--", alpha=0.7)
    ax_metric.plot(history_df["epoch"], history_df["val_acc"], label="Val Acc", marker="o", markersize=3)
    ax_metric.plot(history_df["epoch"], history_df["val_macro_f1"], label="Val Macro-F1", marker="s", markersize=3)
    ax_metric.set_title("Validation Accuracy & Macro-F1")
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel("Score")
    ax_metric.set_ylim(0.0, 1.05)
    ax_metric.grid(True, alpha=0.3)
    ax_metric.legend()

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    return path


class _FilteredRemappedDataset(torch.utils.data.Dataset):
    """Subset + label-remapping wrapper that preserves ``norm_stats`` and ``labels``."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        indices: list[int],
        old_to_new_idx: dict[int, int],
    ) -> None:
        self.dataset = dataset
        self.indices = indices
        self.old_to_new_idx = old_to_new_idx
        self.norm_stats = getattr(dataset, "norm_stats", {})
        raw_labels = np.asarray(dataset.labels, dtype=np.int64)
        self.labels = np.asarray(
            [old_to_new_idx[int(raw_labels[i])] for i in indices],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        x, y = self.dataset[self.indices[idx]]
        new_y = torch.tensor(self.old_to_new_idx[int(y)], dtype=torch.long)
        return x, new_y


def _filter_dataloader_by_classes(
    loader: torch.utils.data.DataLoader | None,
    metadata: dict,
    target_label_level: str,
    selected_classes: list[str],
    shuffle: bool,
) -> torch.utils.data.DataLoader | None:
    if loader is None:
        return None
    ds_label_level = getattr(loader.dataset, "label_level", None) or metadata.get("label_level", "subclass")
    _, ds_label_to_idx, ds_idx_to_label = dataset_buider.get_label_mapping(metadata, ds_label_level)
    target_to_new_idx = {cls_name: new_idx for new_idx, cls_name in enumerate(selected_classes)}

    old_to_new_idx: dict[int, int] = {}
    for old_idx, old_name in ds_idx_to_label.items():
        if ds_label_level == target_label_level:
            target_name = old_name
        elif target_label_level == "class" and ds_label_level in ("subclass", "target"):
            target_name = old_name.split(":", 1)[0]
        else:
            target_name = old_name
        if target_name in target_to_new_idx:
            old_to_new_idx[int(old_idx)] = target_to_new_idx[target_name]

    raw_labels = np.asarray(loader.dataset.labels, dtype=np.int64)
    keep_indices = [i for i, lbl in enumerate(raw_labels) if int(lbl) in old_to_new_idx]
    if not keep_indices:
        raise ValueError(
            f"No samples remain in dataloader after filtering to selected_classes={selected_classes}."
        )
    filtered_ds = _FilteredRemappedDataset(loader.dataset, keep_indices, old_to_new_idx)
    return torch.utils.data.DataLoader(
        filtered_ds,
        batch_size=loader.batch_size or 32,
        shuffle=shuffle,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
    )


def train_model(
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader | None,
    metadata: dict,
    model_dir: str | Path,
    config: CNN2DConfig | None = None,
    device: str | torch.device | None = None,
    overwrite: bool = False,
) -> dict:
    """
    Trains ``AudioCNN2D`` using pre-loaded ``train_loader``, ``val_loader``, and
    ``metadata``, calibrates prediction temperature on the validation split, and
    saves ``best_model.pt``, ``last_model.pt``, ``training_history.csv``, and
    ``training_curves.png`` under ``model_dir``.
    """
    cfg = copy.deepcopy(config) if config is not None else CNN2DConfig()
    out_dir = Path(model_dir)
    best_ckpt_path = out_dir / "best_model.pt"

    if best_ckpt_path.exists() and not overwrite:
        print(
            f"Model checkpoint already exists at '{best_ckpt_path}'. "
            "Skipping training (set overwrite=True to retrain)."
        )
        return load_model(best_ckpt_path, device=device)

    set_seed(cfg.seed)
    dev = resolve_device(device)

    try:
        feature_shape = list(metadata["feature_shapes"][cfg.feature])
        if len(feature_shape) == 2:
            in_channels = 3 if cfg.use_deltas else 1
        elif len(feature_shape) == 3:
            if cfg.use_deltas:
                raise ValueError(
                    f"use_deltas=True is only supported for 2D features, got shape {feature_shape} for '{cfg.feature}'."
                )
            in_channels = int(feature_shape[0])
        else:
            raise ValueError(
                f"Feature '{cfg.feature}' has shape {feature_shape}; AudioCNN2D requires a 2D or 3D (C, H, W) feature."
            )

        is_img_feat = vsfe.is_image_feature(cfg.feature)
        raw_img_size = metadata.get("image_size")
        image_size = (
            [int(raw_img_size[0]), int(raw_img_size[1])]
            if is_img_feat and raw_img_size is not None
            else ([int(feature_shape[-2]), int(feature_shape[-1])] if is_img_feat else None)
        )
        image_source = metadata.get("image_sources", {}).get(cfg.feature) if is_img_feat else None
        feature_dtype = metadata.get("feature_dtypes", {}).get(cfg.feature, "float32")

        target_classes, label_to_idx, idx_to_label = dataset_buider.get_label_mapping(
            metadata, cfg.label_level
        )
        if cfg.selected_classes is not None:
            selected = list(dict.fromkeys(str(c) for c in cfg.selected_classes))
            missing = [c for c in selected if c not in label_to_idx]
            if missing:
                raise ValueError(
                    f"Unknown selected_classes for label_level='{cfg.label_level}': {missing}. "
                    f"Available: {target_classes}"
                )
            target_classes = selected
            label_to_idx = {c: i for i, c in enumerate(selected)}
            idx_to_label = {i: c for i, c in enumerate(selected)}

        ds_label_level = getattr(train_loader.dataset, "label_level", None) or metadata.get("label_level", "subclass")
        if cfg.selected_classes is not None or ds_label_level != cfg.label_level:
            train_loader = _filter_dataloader_by_classes(
                train_loader, metadata, cfg.label_level, target_classes, shuffle=True
            )
            val_loader = _filter_dataloader_by_classes(
                val_loader, metadata, cfg.label_level, target_classes, shuffle=False
            )

        num_classes = len(target_classes)
        if num_classes < 2:
            raise ValueError(f"Training requires at least 2 classes, got {num_classes}.")

        norm_stats = getattr(train_loader.dataset, "norm_stats", {})
        if cfg.feature in norm_stats:
            norm_mean = np.asarray(norm_stats[cfg.feature][0], dtype=np.float32)
            norm_std = np.asarray(norm_stats[cfg.feature][1], dtype=np.float32)
        else:
            norm_mean = np.zeros(1, dtype=np.float32)
            norm_std = np.ones(1, dtype=np.float32)

        model_kwargs = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "channels": [int(c) for c in cfg.channels],
            "dropout": float(cfg.dropout),
        }
        model = AudioCNN2D(**model_kwargs).to(dev)

        if cfg.early_stopping_metric not in ("val_loss", "val_macro_f1"):
            raise ValueError(
                f"early_stopping_metric must be 'val_loss' or 'val_macro_f1', got '{cfg.early_stopping_metric}'."
            )

        class_weights = (
            compute_class_weights(
                train_loader.dataset.labels,
                num_classes,
                power=cfg.class_weight_power,
            ).to(dev)
            if cfg.use_class_weights
            else None
        )
        train_criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=float(cfg.label_smoothing),
        )
        eval_criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg.learning_rate),
            weight_decay=float(cfg.weight_decay),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min" if cfg.early_stopping_metric == "val_loss" else "max",
            factor=0.5,
            patience=8,
            min_lr=1e-6,
        )
        amp_enabled = bool(cfg.use_amp and dev.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        monitor_loader = val_loader
        if monitor_loader is None:
            warnings.warn(
                "No validation split found in dataset; monitoring training split and keeping temperature=1.0.",
                UserWarning,
                stacklevel=2,
            )
            monitor_loader = train_loader

        out_dir.mkdir(parents=True, exist_ok=True)
        history: list[dict] = []
        best_val_macro_f1 = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        best_state_dict: dict | None = None
        epochs_no_improve = 0

        print(
            f"Training AudioCNN2D on {dev} | "
            f"feature='{cfg.feature}' (shape={tuple(feature_shape)}, in_channels={in_channels}, use_deltas={cfg.use_deltas}) | "
            f"classes={num_classes} ({target_classes}) | "
            f"samples: train={len(train_loader.dataset)}, "
            f"val={len(val_loader.dataset) if val_loader is not None else 0} | "
            f"batch_size={cfg.batch_size}, epochs={cfg.epochs}"
        )

        for epoch in range(1, int(cfg.epochs) + 1):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for xb, yb in train_loader:
                if isinstance(xb, dict):
                    xb = xb[cfg.feature]
                xb = xb.to(dev, non_blocking=True)
                yb = yb.to(dev, non_blocking=True)
                if cfg.use_deltas:
                    xb = append_deltas(xb)
                if cfg.use_spec_augment:
                    xb = apply_spec_augment(
                        xb,
                        freq_mask_param=cfg.freq_mask_param,
                        time_mask_param=cfg.time_mask_param,
                        num_freq_masks=cfg.num_freq_masks,
                        num_time_masks=cfg.num_time_masks,
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    if cfg.mixup_alpha > 0.0 and xb.size(0) > 1:
                        lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                        perm = torch.randperm(xb.size(0), device=dev)
                        mixed_xb = lam * xb + (1.0 - lam) * xb[perm]
                        logits = model(mixed_xb)
                        loss = lam * train_criterion(logits, yb) + (1.0 - lam) * train_criterion(logits, yb[perm])
                    else:
                        logits = model(xb)
                        loss = train_criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()

                batch_n = yb.size(0)
                running_loss += float(loss.item()) * batch_n
                correct += int((logits.argmax(dim=1) == yb).sum().item())
                total += batch_n

            train_loss = running_loss / max(1, total)
            train_acc = correct / max(1, total)

            val_logits, val_labels = _collect_logits(model, monitor_loader, dev, use_deltas=cfg.use_deltas, feature=cfg.feature)
            val_loss = float(eval_criterion(val_logits, val_labels).item())
            val_preds = val_logits.argmax(dim=1).numpy()
            val_true = val_labels.numpy()
            val_acc = float(accuracy_score(val_true, val_preds))
            val_macro_f1 = float(f1_score(val_true, val_preds, average="macro", zero_division=0))
            scheduler.step(val_loss if cfg.early_stopping_metric == "val_loss" else val_macro_f1)
            lr_now = float(optimizer.param_groups[0]["lr"])

            history.append(
                {
                    "epoch": epoch,
                    "lr": lr_now,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_macro_f1,
                }
            )
            print(
                f"Epoch {epoch:03d}/{cfg.epochs:03d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f}"
            )

            if cfg.early_stopping_metric == "val_loss":
                improved = (
                    val_loss < best_val_loss - 1e-6
                    or (abs(val_loss - best_val_loss) <= 1e-6 and val_macro_f1 > best_val_macro_f1 + 1e-6)
                    or best_state_dict is None
                )
            else:
                improved = (
                    val_macro_f1 > best_val_macro_f1 + 1e-6
                    or (abs(val_macro_f1 - best_val_macro_f1) <= 1e-6 and val_loss < best_val_loss - 1e-6)
                    or best_state_dict is None
                )
            if improved:
                best_val_macro_f1 = val_macro_f1
                best_val_loss = val_loss
                best_epoch = epoch
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if cfg.early_stopping_patience > 0 and epochs_no_improve >= cfg.early_stopping_patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(best epoch={best_epoch}, best val_macro_f1={best_val_macro_f1:.4f})."
                )
                break

        last_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Restore best weights
        assert best_state_dict is not None
        model.load_state_dict(best_state_dict)
        model.to(dev)
        model.eval()

        temperature = 1.0
        if val_loader is not None:
            cal_logits, cal_labels = _collect_logits(
                model, val_loader, dev, use_deltas=cfg.use_deltas, feature=cfg.feature
            )
            cal_logits_dev = cal_logits.to(dev)
            cal_labels_dev = cal_labels.to(dev)
            log_temp = torch.zeros(1, device=dev, requires_grad=True)
            temp_opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

            def _eval_temp() -> torch.Tensor:
                temp_opt.zero_grad()
                temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
                loss = eval_criterion(cal_logits_dev / temp, cal_labels_dev)
                loss.backward()
                return loss

            temp_opt.step(_eval_temp)
            temperature = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())
        metrics_summary = {
            "best_epoch": int(best_epoch),
            "best_val_macro_f1": float(best_val_macro_f1),
            "best_val_loss": float(best_val_loss),
        }

        base_payload = {
            "model_name": "AudioCNN2D",
            "model_kwargs": model_kwargs,
            "config": asdict(cfg),
            "feature_name": cfg.feature,
            "feature_shape": feature_shape,
            "feature_dtype": feature_dtype,
            "is_image_feature": is_img_feat,
            "image_size": image_size,
            "image_source": image_source,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "label_level": cfg.label_level,
            "target_classes": target_classes,
            "label_to_idx": label_to_idx,
            "idx_to_label": idx_to_label,
            "temperature": float(temperature),
            "metrics": metrics_summary,
        }

        save_checkpoint(best_ckpt_path, {**base_payload, "model_state_dict": best_state_dict})
        save_checkpoint(
            out_dir / "last_model.pt",
            {
                **base_payload,
                "model_state_dict": last_state_dict,
                "optimizer_state_dict": optimizer.state_dict(),
                "last_epoch": int(history[-1]["epoch"]),
            },
        )

        history_df = pd.DataFrame(history)
        history_df.to_csv(out_dir / "training_history.csv", index=False)
        plot_training_curves(history_df, out_dir / "training_curves.png")

        print(
            f"Saved best model to '{best_ckpt_path}' "
            f"(best_epoch={best_epoch}, val_macro_f1={best_val_macro_f1:.4f})."
        )
    finally:
        pass

    bundle = load_model(best_ckpt_path, device=dev)
    bundle["history"] = history
    return bundle


def _ensure_bundle(
    checkpoint_or_bundle: str | Path | dict,
    device: str | torch.device | None = None,
) -> dict:
    if isinstance(checkpoint_or_bundle, dict):
        if device is not None:
            dev = resolve_device(device)
            if checkpoint_or_bundle.get("device") != dev:
                checkpoint_or_bundle["model"].to(dev)
                checkpoint_or_bundle["device"] = dev
        checkpoint_or_bundle["model"].eval()
        return checkpoint_or_bundle
    return load_model(checkpoint_or_bundle, device=device)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: str | Path,
) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    n = len(class_names)
    fig_size = max(6.0, 1.3 * n + 2.0)
    fig = Figure(figsize=(fig_size, fig_size * 0.85), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    im = ax.imshow(cm_norm * 100.0, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Percentage (%)")

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Test Confusion Matrix (Count & Row %)")

    for i in range(n):
        for j in range(n):
            pct = cm_norm[i, j] * 100.0
            text_color = "white" if pct >= 55.0 else "black"
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    return path


def evaluate_model(
    checkpoint_or_bundle: str | Path | dict,
    test_loader: torch.utils.data.DataLoader,
    output_dir: str | Path | None = None,
    device: str | torch.device | None = None,
) -> dict:
    """
    Evaluates a saved 2D CNN checkpoint on ``test_loader`` using
    temperature-calibrated probabilities and exports ``test_metrics.json``,
    ``confusion_matrix.png``, and ``misclassified_samples.csv``.
    """
    bundle = _ensure_bundle(checkpoint_or_bundle, device=device)
    dev = bundle["device"]
    cfg: CNN2DConfig = bundle["config"]
    feature_name: str = bundle["feature_name"]
    label_level: str = bundle["label_level"]
    target_classes: list[str] = bundle["target_classes"]
    idx_to_label: dict[int, str] = bundle["idx_to_label"]
    temperature: float = float(bundle["temperature"])

    if hasattr(test_loader.dataset, "metadata"):
        ds_meta = test_loader.dataset.metadata
        ds_label_level = getattr(test_loader.dataset, "label_level", None) or ds_meta.get("label_level", "subclass")
        if cfg.selected_classes is not None or ds_label_level != label_level:
            test_loader = _filter_dataloader_by_classes(
                test_loader, ds_meta, label_level, target_classes, shuffle=False
            )

    logits, labels = _collect_logits(bundle["model"], test_loader, dev, use_deltas=cfg.use_deltas, feature=cfg.feature)

    if len(labels) == 0:
        raise ValueError("Test loader is empty.")

    probs = F.softmax(logits / temperature, dim=1).numpy() if temperature != 1.0 else F.softmax(logits, dim=1).numpy()
    y_true = labels.numpy()
    y_pred = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    correct_mask = y_pred == y_true

    label_indices = list(range(len(target_classes)))
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mean_conf_correct = float(confidences[correct_mask].mean()) if correct_mask.any() else 0.0
    mean_conf_incorrect = float(confidences[~correct_mask].mean()) if (~correct_mask).any() else 0.0
    low_conf_rate = float((confidences < cfg.confidence_threshold).mean())

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=target_classes,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=target_classes,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    out_dir: Path | None
    if output_dir is not None:
        out_dir = Path(output_dir)
    elif "checkpoint_path" in bundle:
        out_dir = Path(bundle["checkpoint_path"]).parent
    else:
        out_dir = None

    metrics = {
        "checkpoint_path": bundle.get("checkpoint_path"),
        "feature_name": feature_name,
        "label_level": label_level,
        "num_test_samples": int(len(y_true)),
        "num_errors": int((~correct_mask).sum()),
        "temperature": temperature,
        "confidence_threshold": float(cfg.confidence_threshold),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mean_confidence_correct": mean_conf_correct,
        "mean_confidence_incorrect": mean_conf_incorrect,
        "low_confidence_rate": low_conf_rate,
        "target_classes": target_classes,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "test_metrics.json"
        cm_path = out_dir / "confusion_matrix.png"
        misclassified_path = out_dir / "misclassified_samples.csv"

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        plot_confusion_matrix(cm, target_classes, cm_path)

        manifest_df = None
        error_rows: list[dict] = []
        for idx in np.flatnonzero(~correct_mask):
            true_idx = int(y_true[idx])
            pred_idx = int(y_pred[idx])
            row_info: dict = {
                "sample_index": int(idx),
                "true_label": idx_to_label.get(true_idx, f"unknown_{true_idx}"),
                "predicted_label": idx_to_label.get(pred_idx, f"unknown_{pred_idx}"),
                "confidence": float(confidences[idx]),
                "true_label_prob": float(probs[idx, true_idx]) if 0 <= true_idx < probs.shape[1] else 0.0,
            }
            if manifest_df is not None and idx < len(manifest_df):
                mrow = manifest_df.iloc[int(idx)]
                for col in ("path", "class_name", "subclass_name"):
                    if col in manifest_df.columns:
                        row_info[col] = mrow[col]
            error_rows.append(row_info)

        err_cols = [
            "sample_index",
            "path",
            "class_name",
            "subclass_name",
            "true_label",
            "predicted_label",
            "confidence",
            "true_label_prob",
        ]
        err_df = pd.DataFrame(error_rows)
        if len(err_df) > 0:
            err_df = err_df.sort_values("confidence", ascending=False).reset_index(drop=True)
            ordered_cols = [c for c in err_cols if c in err_df.columns]
            err_df = err_df[ordered_cols]
        else:
            err_df = pd.DataFrame(columns=err_cols)
        err_df.to_csv(misclassified_path, index=False)

        metrics["artifacts"] = {
            "test_metrics_json": str(metrics_path.resolve()),
            "confusion_matrix_png": str(cm_path.resolve()),
            "misclassified_samples_csv": str(misclassified_path.resolve()),
        }

    print(
        f"\nTest Evaluation ({len(y_true)} samples, T={temperature:.3f}):\n"
        f"  Accuracy          : {acc:.4f}\n"
        f"  Balanced Accuracy : {bal_acc:.4f}\n"
        f"  Macro F1          : {macro_f1:.4f}\n"
        f"  Weighted F1       : {weighted_f1:.4f}\n"
        f"  Mean Conf (ok/err): {mean_conf_correct:.4f} / {mean_conf_incorrect:.4f}\n"
        f"  Low Conf Rate     : {low_conf_rate:.4f} (< {cfg.confidence_threshold:.2f})\n"
        f"\n{report_text}"
    )
    return metrics


def _prepare_waveform_windows(
    waveform: np.ndarray,
    sr: int,
    target_sr: int,
    duration_sec: float,
) -> list[np.ndarray]:
    y = np.asarray(waveform, dtype=np.float32)
    if y.ndim == 2:
        if y.shape[0] <= 8 and y.shape[1] > y.shape[0]:
            y = y.mean(axis=0)
        else:
            y = y.mean(axis=1)
    elif y.ndim > 2:
        y = y.reshape(-1)

    if int(sr) != int(target_sr):
        y = librosa.resample(y, orig_sr=int(sr), target_sr=int(target_sr)).astype(np.float32)

    target_len = max(1, int(round(float(target_sr) * float(duration_sec))))
    n = len(y)
    if n == target_len:
        return [y]
    if n < target_len:
        pad_total = target_len - n
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return [np.pad(y, (pad_left, pad_right), mode="constant").astype(np.float32)]

    hop = max(1, target_len // 2)
    windows = [y[start : start + target_len] for start in range(0, n - target_len + 1, hop)]
    last_start = (len(windows) - 1) * hop
    if last_start + target_len < n:
        windows.append(y[n - target_len : n])
    return windows


def extract_feature_from_waveform(
    waveform: np.ndarray,
    sr: int,
    feature_name: str,
    image_size: tuple[int, int] | Sequence[int] | None = None,
    image_source: str | None = None,
) -> np.ndarray:
    """
    Extracts a single 2D audio feature (or ``*_img`` spectrogram image scaled
    to ``[0, 1]`` ``float32``) matching ``vehicle_sound_feature_extraction``.
    """
    if vsfe.is_image_feature(feature_name):
        base_name = vsfe.base_feature_name(feature_name)
        base_feat = extract_feature_from_waveform(waveform, sr=sr, feature_name=base_name)
        target_size = (
            (int(image_size[0]), int(image_size[1]))
            if image_size is not None
            else vsfe.DEFAULT_IMAGE_SIZE
        )
        if image_source == "png":
            img_u8 = vsfe.render_feature_image_array(
                base_feat,
                feature_name=feature_name,
                sr=int(sr),
                image_size=target_size,
            )
        else:
            img_u8 = vsfe.feature_to_image_array(
                base_feat,
                feature_name=feature_name,
                image_size=target_size,
            )
        return img_u8.astype(np.float32) / 255.0

    y = np.asarray(waveform, dtype=np.float32)
    if feature_name == "log_mel":
        feat = vsfe.log_mel(y, sr=sr)
    elif feature_name == "cqt":
        feat = vsfe.compute_cqt_spectrogram_specific(y, sr=sr)
    elif feature_name == "mfcc":
        feat = vsfe.mfcc_specific(y, sr=sr)
    elif feature_name == "stft":
        feat = vsfe.stft_mag_spectrogram(y, sr=sr)
    elif feature_name == "zrc":
        feat = vsfe.zrc(y)
    else:
        raise ValueError(
            f"Unsupported raw waveform feature '{feature_name}'. "
            "Supported: 'log_mel', 'cqt', 'mfcc', 'stft', 'zrc', and their '*_img' variants."
        )
    return np.asarray(feat, dtype=np.float32)


def _prepare_inference_array(feat: np.ndarray, bundle: dict) -> np.ndarray:
    raw = np.asarray(feat)
    if raw.dtype == np.uint8:
        arr = raw.astype(np.float32) / 255.0
    else:
        arr = raw.astype(np.float32, copy=False)

    if bundle.get("is_image_feature") and bundle.get("image_size") is not None:
        target_h, target_w = int(bundle["image_size"][0]), int(bundle["image_size"][1])
        if arr.ndim == 2 and arr.shape != (target_h, target_w):
            t = torch.from_numpy(arr[np.newaxis, np.newaxis, :, :])
            t = F.interpolate(t, size=(target_h, target_w), mode="bilinear", align_corners=False)
            arr = t[0, 0].numpy()
        elif arr.ndim == 3 and arr.shape[-2:] != (target_h, target_w):
            t = torch.from_numpy(arr[np.newaxis, :, :, :])
            t = F.interpolate(t, size=(target_h, target_w), mode="bilinear", align_corners=False)
            arr = t[0].numpy()

    return arr


@torch.no_grad()
def _predict_feature_batch(
    features_2d: Sequence[np.ndarray],
    bundle: dict,
    top_k: int = 3,
    confidence_threshold: float | None = None,
) -> dict:
    cfg: CNN2DConfig = bundle["config"]
    dev: torch.device = bundle["device"]
    norm_mean: np.ndarray = bundle["norm_mean"]
    norm_std: np.ndarray = bundle["norm_std"]
    temperature: float = float(bundle["temperature"])
    idx_to_label: dict[int, str] = bundle["idx_to_label"]

    threshold = cfg.confidence_threshold if confidence_threshold is None else float(confidence_threshold)

    normalized: list[np.ndarray] = []
    for feat in features_2d:
        arr = _prepare_inference_array(feat, bundle)
        arr = (arr - norm_mean[0]) / (norm_std[0] + 1e-8)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        normalized.append(arr)

    batch = np.stack(normalized, axis=0)  # (N, C, H, W)
    x = torch.from_numpy(batch).to(dev)
    if cfg.use_deltas:
        x = append_deltas(x)

    bundle["model"].eval()
    logits = bundle["model"](x)
    window_probs = F.softmax(logits / temperature, dim=1)
    probs = window_probs.mean(dim=0).cpu().numpy()

    order = np.argsort(-probs)
    best_idx = int(order[0])
    confidence = float(probs[best_idx])
    k = max(1, min(int(top_k), len(order)))

    return {
        "predicted_label": idx_to_label[best_idx],
        "predicted_idx": best_idx,
        "confidence": confidence,
        "is_confident": bool(confidence >= threshold),
        "confidence_threshold": float(threshold),
        "num_windows": int(len(features_2d)),
        "top_k": [
            {"label": idx_to_label[int(i)], "probability": float(probs[int(i)])}
            for i in order[:k]
        ],
        "probabilities": {idx_to_label[int(i)]: float(probs[int(i)]) for i in range(len(probs))},
    }


def predict_waveform(
    waveform: np.ndarray,
    sr: int,
    checkpoint_or_bundle: str | Path | dict,
    top_k: int = 3,
    confidence_threshold: float | None = None,
    device: str | torch.device | None = None,
) -> dict:
    """Predicts vehicle class with calibrated confidence directly from a waveform."""
    bundle = _ensure_bundle(checkpoint_or_bundle, device=device)
    cfg: CNN2DConfig = bundle["config"]
    windows = _prepare_waveform_windows(
        waveform=waveform,
        sr=sr,
        target_sr=cfg.sample_rate,
        duration_sec=cfg.duration_sec,
    )
    feats = [
        extract_feature_from_waveform(
            win,
            sr=cfg.sample_rate,
            feature_name=bundle["feature_name"],
            image_size=bundle.get("image_size"),
            image_source=bundle.get("image_source"),
        )
        for win in windows
    ]
    return _predict_feature_batch(
        feats, bundle=bundle, top_k=top_k, confidence_threshold=confidence_threshold
    )


def predict_image(
    image_path: str | Path | Sequence[str | Path],
    checkpoint_or_bundle: str | Path | dict,
    top_k: int = 3,
    confidence_threshold: float | None = None,
    device: str | torch.device | None = None,
) -> dict | list[dict]:
    """
    Predicts calibrated vehicle class(es) directly from a spectrogram image
    file (e.g. ``.png``), a directory of images, or a sequence of image paths.
    """
    bundle = _ensure_bundle(checkpoint_or_bundle, device=device)
    raw_img_size = bundle.get("image_size")
    if raw_img_size is not None:
        target_size: tuple[int, int] | None = (int(raw_img_size[0]), int(raw_img_size[1]))
    elif len(bundle["feature_shape"]) >= 2:
        target_size = (int(bundle["feature_shape"][-2]), int(bundle["feature_shape"][-1]))
    else:
        target_size = vsfe.DEFAULT_IMAGE_SIZE

    grayscale = len(bundle["feature_shape"]) == 2 or int(bundle["feature_shape"][0]) == 1

    def _predict_single(img_path: Path) -> dict:
        img_arr = vsfe.load_image_array(img_path, image_size=target_size, grayscale=grayscale)
        res = _predict_feature_batch(
            [img_arr],
            bundle=bundle,
            top_k=top_k,
            confidence_threshold=confidence_threshold,
        )
        res["path"] = str(img_path)
        return res

    if isinstance(image_path, (str, Path)):
        p = Path(image_path)
        if p.is_dir():
            img_files = sorted(
                f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
            )
            if not img_files:
                raise FileNotFoundError(f"No image files found in directory '{p}'.")
            return [_predict_single(f) for f in img_files]
        return _predict_single(p)

    paths = [Path(item) for item in image_path]
    return [_predict_single(f) for f in paths]


def predict_wav(
    audio_path: str | Path | Sequence[str | Path],
    checkpoint_or_bundle: str | Path | dict,
    top_k: int = 3,
    confidence_threshold: float | None = None,
    device: str | torch.device | None = None,
) -> dict | list[dict]:
    """
    Predicts calibrated vehicle class(es) for a single ``.wav`` file, a folder
    of ``.wav`` files, or a sequence of ``.wav`` paths.
    """
    bundle = _ensure_bundle(checkpoint_or_bundle, device=device)

    def _predict_single(wav_path: Path) -> dict:
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file not found: '{wav_path}'.")
        y, sr = librosa.load(wav_path, sr=None, mono=True)
        res = predict_waveform(
            waveform=y,
            sr=int(sr),
            checkpoint_or_bundle=bundle,
            top_k=top_k,
            confidence_threshold=confidence_threshold,
        )
        res["path"] = str(wav_path)
        return res

    if isinstance(audio_path, (str, Path)):
        p = Path(audio_path)
        if p.is_dir():
            wav_files = sorted(p.rglob("*.wav"))
            if not wav_files:
                raise FileNotFoundError(f"No .wav files found in directory '{p}'.")
            return [_predict_single(f) for f in wav_files]
        return _predict_single(p)

    paths = [Path(item) for item in audio_path]
    return [_predict_single(f) for f in paths]


def predict_from_dataframe(
    df: pd.DataFrame,
    checkpoint_or_bundle: str | Path | dict,
    indices: Sequence[int] | None = None,
    top_k: int = 3,
    confidence_threshold: float | None = None,
    device: str | torch.device | None = None,
) -> list[dict]:
    """
    Predicts calibrated vehicle classes for rows of ``main.py``'s ``df``.
    Reuses precomputed numeric features or ``*_img`` arrays/paths when present,
    otherwise falls back to the base numeric feature, ``waveform``, or ``path``.
    """
    bundle = _ensure_bundle(checkpoint_or_bundle, device=device)
    feature_name: str = bundle["feature_name"]
    is_img_feat: bool = bool(bundle.get("is_image_feature", vsfe.is_image_feature(feature_name)))
    base_feat: str = vsfe.base_feature_name(feature_name)
    cfg: CNN2DConfig = bundle["config"]

    subset = df.iloc[list(indices)] if indices is not None else df
    results: list[dict] = []

    for row_idx, row in subset.iterrows():
        feat_val = row[feature_name] if feature_name in subset.columns else None
        img_path_col = f"{feature_name}_path"
        img_path_val = row[img_path_col] if img_path_col in subset.columns else None

        if isinstance(feat_val, np.ndarray) and feat_val.ndim in (2, 3):
            res = _predict_feature_batch(
                [feat_val],
                bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        elif is_img_feat and isinstance(feat_val, (str, Path)) and Path(feat_val).is_file():
            res = predict_image(
                image_path=feat_val,
                checkpoint_or_bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        elif is_img_feat and isinstance(img_path_val, (str, Path)) and Path(img_path_val).is_file():
            res = predict_image(
                image_path=img_path_val,
                checkpoint_or_bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        elif is_img_feat and base_feat in subset.columns and isinstance(row[base_feat], np.ndarray):
            target_size = (
                (int(bundle["image_size"][0]), int(bundle["image_size"][1]))
                if bundle.get("image_size") is not None
                else vsfe.DEFAULT_IMAGE_SIZE
            )
            sr = int(row["sr"]) if "sr" in subset.columns and pd.notna(row["sr"]) else cfg.sample_rate
            if bundle.get("image_source") == "png":
                img_arr = vsfe.render_feature_image_array(
                    row[base_feat], feature_name=feature_name, sr=sr, image_size=target_size
                )
            else:
                img_arr = vsfe.feature_to_image_array(
                    row[base_feat], feature_name=feature_name, image_size=target_size
                )
            res = _predict_feature_batch(
                [img_arr],
                bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        elif "waveform" in subset.columns and isinstance(row["waveform"], np.ndarray):
            sr = int(row["sr"]) if "sr" in subset.columns and pd.notna(row["sr"]) else cfg.sample_rate
            res = predict_waveform(
                waveform=row["waveform"],
                sr=sr,
                checkpoint_or_bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        elif "path" in subset.columns and pd.notna(row["path"]):
            res = predict_wav(
                audio_path=row["path"],
                checkpoint_or_bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        else:
            raise ValueError(
                f"Row {row_idx} does not contain '{feature_name}', 'waveform', or 'path'."
            )

        res["row_index"] = int(row_idx)
        if "path" in subset.columns and pd.notna(row["path"]):
            res["path"] = str(row["path"])
        if "class_name" in subset.columns and pd.notna(row["class_name"]):
            res["true_class"] = str(row["class_name"])
        if "subclass_name" in subset.columns and pd.notna(row["subclass_name"]):
            res["true_subclass"] = str(row["subclass_name"])
        results.append(res)

    return results

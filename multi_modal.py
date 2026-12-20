"""
Multi-Modal Fusion deep learning pipeline for vehicle sound classification.

Combines all extracted audio representations (2D numeric spectrograms such as
``log_mel``, ``mfcc``, ``cqt``, stacked ``*_img`` spectrogram images, 1D ``zrc``,
raw 1D ``waveform``, and scalar Fourier metrics) through modality-specific
encoders and learned Gated Attention Fusion (``AudioMultiModalNet``).
"""

from __future__ import annotations

import json
import os
import random
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Mapping, Sequence

# Prevent Intel OpenMP duplicate-runtime aborts on Windows conda environments
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import librosa
import numpy as np
import pandas as pd
import torch
import random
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
class MultiModalConfig:
    features: tuple[str, ...] | None = None
    label_level: str = "target"
    embed_dim: int = 128
    spec_channels: tuple[int, ...] = (24, 48, 96, 128)
    image_channels: tuple[int, ...] = (24, 48, 96, 128)
    zrc_channels: tuple[int, ...] = (32, 64, 128)
    waveform_channels: tuple[int, ...] = (32, 64, 128)
    scalar_hidden_dim: int = 64
    dropout: float = 0.30
    modality_dropout: float = 0.10
    batch_size: int = 32
    epochs: int = 500
    learning_rate: float = 0.001
    weight_decay: float = 0.0003
    label_smoothing: float = 0.05
    use_class_weights: bool = True
    class_weight_power: float = 0.5
    class_weight_max: float = 10.0
    use_augmentation: bool = True
    freq_mask_param: int = 8
    time_mask_param: int = 40
    num_freq_masks: int = 2
    num_time_masks: int = 2
    use_amp: bool = True
    early_stopping_patience: int = 15
    confidence_threshold: float = 0.70
    sample_rate: int = 48000
    duration_sec: float = 6.0
    seed: int = random.randrange(1,1000)
    selected_classes: tuple[str, ...] | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "MultiModalConfig":
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        if "features" in filtered and isinstance(filtered["features"], list):
            filtered["features"] = tuple(str(f) for f in filtered["features"])
        if "selected_classes" in filtered and isinstance(filtered["selected_classes"], list):
            filtered["selected_classes"] = tuple(str(c) for c in filtered["selected_classes"])
        for ch_key in ("spec_channels", "image_channels", "zrc_channels", "waveform_channels"):
            if ch_key in filtered and isinstance(filtered[ch_key], list):
                filtered[ch_key] = tuple(int(c) for c in filtered[ch_key])
        return cls(**filtered)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return f"{device} ({torch.cuda.get_device_name(idx)})"
    if device.type == "cpu":
        if torch.cuda.is_available():
            return f"{device} (CUDA available, but CPU selected)"
        return f"{device} (CUDA unavailable)"
    return str(device)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _is_scalar_feature(feat: str, shape: Sequence[int]) -> bool:
    if len(shape) == 0:
        return True
    if len(shape) == 1 and int(shape[0]) <= 16 and feat != "waveform":
        return True
    return False


def _is_waveform_feature(feat: str, shape: Sequence[int]) -> bool:
    if feat == "waveform":
        return True
    return len(shape) == 1 and int(shape[0]) > 4096


def _is_timeseries_1d_feature(feat: str, shape: Sequence[int]) -> bool:
    if feat == "zrc":
        return True
    if len(shape) == 1 and 16 < int(shape[0]) <= 4096:
        return True
    if len(shape) == 2 and int(shape[0]) == 1:
        return True
    return False


def group_modalities(
    features: Sequence[str],
    feature_shapes: Mapping[str, Sequence[int]],
) -> dict[str, list[str]]:
    """
    Organizes active dataset feature names into semantic modality branches:
      - individual 2D spectrograms: e.g. ``'log_mel': ['log_mel']``, ``'mfcc': ['mfcc']``, ``'cqt': ['cqt']``
      - stacked ``*_img`` features: ``'images': ['log_mel_img', 'mfcc_img', 'cqt_img', 'zrc_img']``
      - 1D time-series:             ``'zrc': ['zrc']``
      - raw 1D waveform:            ``'waveform': ['waveform']``
      - scalar features:            ``'scalars': ['fourier_peak_freq', 'fourier_centroid', 'fourier_rolloff']``
    """
    if not features:
        raise ValueError("features must not be empty.")

    groups: dict[str, list[str]] = {}
    image_feats: list[str] = []
    scalar_feats: list[str] = []

    for feat in features:
        if feat not in feature_shapes:
            raise ValueError(
                f"Feature '{feat}' not found in feature_shapes (available: {list(feature_shapes.keys())})."
            )
        shape = list(feature_shapes[feat])

        if vsfe.is_image_feature(feat):
            image_feats.append(feat)
        elif _is_scalar_feature(feat, shape):
            scalar_feats.append(feat)
        elif _is_waveform_feature(feat, shape):
            key = "waveform" if feat == "waveform" else feat
            groups.setdefault(key, []).append(feat)
        elif _is_timeseries_1d_feature(feat, shape):
            groups.setdefault(feat, []).append(feat)
        elif len(shape) in (2, 3):
            groups.setdefault(feat, []).append(feat)
        else:
            raise ValueError(
                f"Unsupported shape {shape} for feature '{feat}' in AudioMultiModalNet."
            )

    if image_feats:
        groups["images"] = image_feats
    if scalar_feats:
        groups["scalars"] = scalar_feats

    if not groups:
        raise ValueError("No valid modality groups could be constructed from the provided features.")
    return groups


class _ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn(self.conv(x)))
        h, w = x.size(2), x.size(3)
        if h >= 2 and w >= 2:
            return self.pool(x)
        if w >= 2:
            return F.max_pool2d(x, kernel_size=(1, 2), stride=(1, 2))
        if h >= 2:
            return F.max_pool2d(x, kernel_size=(2, 1), stride=(2, 1))
        return x


class _SpectrogramEncoder2D(nn.Module):
    """2D CNN encoder with dual Global Avg+Max pooling projecting to ``embed_dim``."""

    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int] = (24, 48, 96, 128),
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        ch_in = int(in_channels)
        for ch_out in channels:
            blocks.append(_ConvBlock2D(ch_in, int(ch_out)))
            ch_in = int(ch_out)
        self.features = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(ch_in * 2, int(embed_dim)),
            nn.LayerNorm(int(embed_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        pooled = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.proj(pooled)


_ImageStackEncoder2D = _SpectrogramEncoder2D


class _ConvBlock1D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 5,
        stride: int = 1,
        pool_size: int = 2,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool_size = int(pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn(self.conv(x)))
        if self.pool_size > 1 and x.size(2) >= self.pool_size:
            x = F.max_pool1d(x, kernel_size=self.pool_size, stride=self.pool_size)
        return x


class _TimeSeriesEncoder1D(nn.Module):
    """1D CNN encoder for compact frame-level time series such as ``zrc``."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128),
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        ch_in = int(in_channels)
        for ch_out in channels:
            blocks.append(_ConvBlock1D(ch_in, int(ch_out), kernel_size=5, stride=1, pool_size=2))
            ch_in = int(ch_out)
        self.features = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(ch_in * 2, int(embed_dim)),
            nn.LayerNorm(int(embed_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        pooled = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.proj(pooled)


class _WaveformEncoder1D(nn.Module):
    """
    Strided 1D CNN encoder for raw audio waveforms (e.g., 288,000 samples @ 48 kHz).
    Downsamples rapidly (288,000 -> ~141 frames) before dual global pooling.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128),
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        ch_list = [int(c) for c in channels]
        if not ch_list:
            raise ValueError("waveform_channels must not be empty.")

        stage_specs = [
            (33, 16, 4),
            (9, 4, 4),
            (5, 2, 1),
        ]
        blocks: list[nn.Module] = []
        ch_in = 1
        for idx, ch_out in enumerate(ch_list):
            if idx < len(stage_specs):
                k, s, p = stage_specs[idx]
            else:
                k, s, p = (5, 2, 1)
            blocks.append(_ConvBlock1D(ch_in, ch_out, kernel_size=k, stride=s, pool_size=p))
            ch_in = ch_out

        self.features = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(ch_in * 2, int(embed_dim)),
            nn.LayerNorm(int(embed_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        pooled = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.proj(pooled)


class _ScalarEncoderMLP(nn.Module):
    """MLP encoder for standardized scalar spectral descriptors."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        embed_dim: int = 128,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden_dim), int(embed_dim)),
            nn.LayerNorm(int(embed_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _GatedAttentionFusion(nn.Module):
    """
    Learned per-sample gated attention fusion over M modality embeddings of size D.
    Includes training-time modality dropout (always preserving >= 1 active branch)
    and a residual mean skip connection.
    """

    def __init__(self, embed_dim: int, modality_dropout: float = 0.10) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.modality_dropout = float(modality_dropout)
        gate_hidden = max(32, self.embed_dim // 2)
        self.pre_norm = nn.LayerNorm(self.embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(self.embed_dim, gate_hidden),
            nn.Tanh(),
            nn.Linear(gate_hidden, 1),
        )
        self.out_norm = nn.LayerNorm(self.embed_dim)

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # embeddings: (B, M, D)
        h = self.pre_norm(embeddings)
        bsz, num_mod, _ = h.shape

        if self.training and self.modality_dropout > 0.0 and num_mod > 1:
            keep = torch.rand(bsz, num_mod, device=h.device) >= self.modality_dropout
            all_dropped = ~keep.any(dim=1)
            if all_dropped.any():
                rand_idx = torch.randint(0, num_mod, (int(all_dropped.sum().item()),), device=h.device)
                keep[all_dropped, rand_idx] = True
        else:
            keep = torch.ones(bsz, num_mod, dtype=torch.bool, device=h.device)

        scores = self.gate(h).squeeze(-1)  # (B, M)
        if not keep.all():
            scores = scores.masked_fill(~keep, -1e4)

        attn_weights = F.softmax(scores, dim=1)  # (B, M)
        fused_attn = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)

        keep_f = keep.to(dtype=h.dtype).unsqueeze(-1)
        mean_skip = torch.sum(h * keep_f, dim=1) / keep_f.sum(dim=1).clamp_min(1.0)

        fused = self.out_norm(fused_attn + mean_skip)
        return fused, attn_weights


class AudioMultiModalNet(nn.Module):
    """
    Multi-Modal Fusion network combining dedicated modality encoders with
    Gated Attention Fusion and a linear classification head.
    """

    def __init__(
        self,
        modality_groups: Mapping[str, Sequence[str]],
        feature_shapes: Mapping[str, Sequence[int]],
        num_classes: int,
        embed_dim: int = 128,
        spec_channels: Sequence[int] = (24, 48, 96, 128),
        image_channels: Sequence[int] = (24, 48, 96, 128),
        zrc_channels: Sequence[int] = (32, 64, 128),
        waveform_channels: Sequence[int] = (32, 64, 128),
        scalar_hidden_dim: int = 64,
        dropout: float = 0.35,
        modality_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.modality_groups = {str(k): [str(f) for f in v] for k, v in modality_groups.items()}
        self.modality_names = list(self.modality_groups.keys())
        self.feature_shapes = {str(k): [int(d) for d in v] for k, v in feature_shapes.items()}
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)

        encoders = nn.ModuleDict()
        for mod_name, feat_list in self.modality_groups.items():
            if mod_name == "images":
                total_img_ch = 0
                for feat in feat_list:
                    shape = self.feature_shapes[feat]
                    if len(shape) == 2:
                        total_img_ch += 1
                    elif len(shape) == 3:
                        total_img_ch += int(shape[-1]) if shape[-1] in (1, 3, 4) else int(shape[0])
                    else:
                        raise ValueError(f"Unsupported image shape {shape} for '{feat}'.")
                encoders[mod_name] = _ImageStackEncoder2D(
                    in_channels=total_img_ch,
                    channels=image_channels,
                    embed_dim=self.embed_dim,
                )
            elif mod_name == "scalars":
                total_scalar_dim = 0
                for feat in feat_list:
                    shape = self.feature_shapes[feat]
                    total_scalar_dim += 1 if len(shape) == 0 else int(np.prod(shape))
                encoders[mod_name] = _ScalarEncoderMLP(
                    in_dim=total_scalar_dim,
                    hidden_dim=scalar_hidden_dim,
                    embed_dim=self.embed_dim,
                    dropout=min(0.5, float(dropout) * 0.5),
                )
            elif mod_name == "waveform" or (
                len(feat_list) == 1 and _is_waveform_feature(feat_list[0], self.feature_shapes[feat_list[0]])
            ):
                encoders[mod_name] = _WaveformEncoder1D(
                    channels=waveform_channels,
                    embed_dim=self.embed_dim,
                )
            elif len(feat_list) == 1 and _is_timeseries_1d_feature(
                feat_list[0], self.feature_shapes[feat_list[0]]
            ):
                encoders[mod_name] = _TimeSeriesEncoder1D(
                    in_channels=1,
                    channels=zrc_channels,
                    embed_dim=self.embed_dim,
                )
            else:
                total_spec_ch = 0
                for feat in feat_list:
                    shape = self.feature_shapes[feat]
                    total_spec_ch += 1 if len(shape) == 2 else int(shape[0])
                encoders[mod_name] = _SpectrogramEncoder2D(
                    in_channels=total_spec_ch,
                    channels=spec_channels,
                    embed_dim=self.embed_dim,
                )

        self.encoders = encoders
        self.fusion = _GatedAttentionFusion(
            embed_dim=self.embed_dim,
            modality_dropout=modality_dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim, self.num_classes),
        )

    @staticmethod
    def _normalize_2d_tensor(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            return x.unsqueeze(1)
        if x.ndim == 4:
            # Handle channel-last RGB images (B, H, W, 3) if ever provided
            if x.shape[-1] in (1, 3, 4) and x.shape[1] not in (1, 3, 4):
                return x.permute(0, 3, 1, 2).contiguous()
            return x
        raise ValueError(f"Expected 3D or 4D tensor for 2D encoder, got shape {tuple(x.shape)}.")

    @staticmethod
    def _normalize_1d_tensor(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return x.unsqueeze(1)
        if x.ndim == 3:
            return x
        if x.ndim == 4 and x.shape[1] == 1:
            return x.squeeze(1)
        if x.ndim == 4 and x.shape[2] == 1:
            return x.squeeze(2)
        raise ValueError(f"Expected 2D/3D/4D tensor for 1D encoder, got shape {tuple(x.shape)}.")

    @staticmethod
    def _normalize_scalar_tensor(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            return x.unsqueeze(1)
        return x.reshape(x.size(0), -1)

    def _prepare_branch_input(
        self,
        mod_name: str,
        feat_list: Sequence[str],
        inputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        if mod_name == "images":
            parts = [self._normalize_2d_tensor(inputs[f]) for f in feat_list]
            return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        if mod_name == "scalars":
            parts = [self._normalize_scalar_tensor(inputs[f]) for f in feat_list]
            return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        encoder = self.encoders[mod_name]
        if isinstance(encoder, (_WaveformEncoder1D, _TimeSeriesEncoder1D)):
            return self._normalize_1d_tensor(inputs[feat_list[0]])
        parts = [self._normalize_2d_tensor(inputs[f]) for f in feat_list]
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        embeddings: list[torch.Tensor] = []
        for mod_name in self.modality_names:
            branch_in = self._prepare_branch_input(mod_name, self.modality_groups[mod_name], inputs)
            embeddings.append(self.encoders[mod_name](branch_in))

        stacked = torch.stack(embeddings, dim=1)  # (B, M, D)
        fused, attn_weights = self.fusion(stacked)
        logits = self.classifier(fused)
        if return_attention:
            return logits, attn_weights
        return logits


def compute_smoothed_class_weights(
    labels: np.ndarray,
    num_classes: int,
    power: float = 0.5,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """
    Computes smoothed, capped inverse-frequency class weights:
    ``w_c = min((N / (K * n_c)) ** power, max_weight)``, normalized to mean 1.0
    across present classes.
    """
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    weights = np.ones(num_classes, dtype=np.float64)
    present = counts > 0
    if present.any():
        raw = (total / (float(present.sum()) * counts[present])) ** float(power)
        capped = np.minimum(raw, float(max_weight))
        weights[present] = capped / capped.mean()
    return torch.tensor(weights, dtype=torch.float32)


def apply_spec_augment(
    x: torch.Tensor,
    freq_mask_param: int = 8,
    time_mask_param: int = 40,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """Pure-PyTorch 2D SpecAugment operating on a batch of ``(B, C, F, T)`` tensors."""
    if x.ndim != 4:
        return x
    out = x.clone()
    bsz, _, n_freq, n_time = out.shape
    f_max = min(int(freq_mask_param), max(0, n_freq - 1))
    t_max = min(int(time_mask_param), max(0, n_time - 1))

    for i in range(bsz):
        if f_max > 0:
            for _ in range(int(num_freq_masks)):
                f = int(torch.randint(0, f_max + 1, (1,)).item())
                if f > 0:
                    f0 = int(torch.randint(0, n_freq - f + 1, (1,)).item())
                    out[i, :, f0 : f0 + f, :] = 0.0
        if t_max > 0:
            for _ in range(int(num_time_masks)):
                t = int(torch.randint(0, t_max + 1, (1,)).item())
                if t > 0:
                    t0 = int(torch.randint(0, n_time - t + 1, (1,)).item())
                    out[i, :, :, t0 : t0 + t] = 0.0
    return out


def augment_batch(
    batch: Mapping[str, torch.Tensor],
    modality_groups: Mapping[str, Sequence[str]],
    cfg: MultiModalConfig,
) -> dict[str, torch.Tensor]:
    """Applies modality-specific training augmentations without mutating ``batch``."""
    out: dict[str, torch.Tensor] = {}
    image_set = set(modality_groups.get("images", ()))
    scalar_set = set(modality_groups.get("scalars", ()))
    waveform_set = set(modality_groups.get("waveform", ()))

    for feat, tensor in batch.items():
        if feat in scalar_set:
            noise = torch.randn_like(tensor) * 0.02
            out[feat] = tensor + noise
        elif feat in waveform_set:
            aug = tensor.clone()
            bsz = aug.size(0)
            n_samples = aug.size(-1)
            max_shift = max(1, int(0.05 * n_samples))
            for i in range(bsz):
                shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
                if shift != 0:
                    aug[i] = torch.roll(aug[i], shifts=shift, dims=-1)
            gains = torch.empty((bsz,) + (1,) * (aug.ndim - 1), device=aug.device, dtype=aug.dtype).uniform_(0.85, 1.15)
            aug = aug * gains + torch.randn_like(aug) * 0.01
            out[feat] = aug
        elif feat == "zrc" or (tensor.ndim == 4 and tensor.shape[2] == 1):
            aug = tensor.clone()
            n_time = aug.size(-1)
            t_max = min(int(cfg.time_mask_param), max(0, n_time - 1))
            if t_max > 0:
                for i in range(aug.size(0)):
                    t = int(torch.randint(0, t_max + 1, (1,)).item())
                    if t > 0:
                        t0 = int(torch.randint(0, n_time - t + 1, (1,)).item())
                        aug[i, ..., t0 : t0 + t] = 0.0
            aug = aug + torch.randn_like(aug) * 0.02
            out[feat] = aug
        elif feat in image_set or tensor.ndim == 4:
            out[feat] = apply_spec_augment(
                tensor,
                freq_mask_param=cfg.freq_mask_param,
                time_mask_param=cfg.time_mask_param,
                num_freq_masks=cfg.num_freq_masks,
                num_time_masks=cfg.num_time_masks,
            )
        else:
            out[feat] = tensor
    return out


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Computes Expected Calibration Error (ECE) over equally spaced confidence bins."""
    if len(labels) == 0:
        return 0.0
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    max_iter: int = 50,
) -> float:
    """Fits a positive scalar temperature ``T`` on validation logits via L-BFGS."""
    if logits.numel() == 0 or labels.numel() == 0:
        return 1.0

    logits_f = logits.detach().float()
    labels_l = labels.detach().long()
    base_nll = float(F.cross_entropy(logits_f, labels_l).item())

    log_temp = nn.Parameter(torch.zeros(1, device=logits_f.device, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.05, 20.0)
        loss = F.cross_entropy(logits_f / temp, labels_l)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        temp_val = float(torch.exp(log_temp).clamp(0.05, 20.0).item())
        calibrated_nll = float(F.cross_entropy(logits_f / temp_val, labels_l).item())
        if not np.isfinite(temp_val) or not np.isfinite(calibrated_nll) or calibrated_nll > base_nll + 1e-6:
            return 1.0
        return temp_val
    except RuntimeError:
        return 1.0


def _move_batch_to_device(
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def _collect_logits(
    model: AudioMultiModalNet,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = False,
    return_attention: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_attn: list[torch.Tensor] = []
    amp_enabled = bool(use_amp and device.type == "cuda")

    for xb, yb in loader:
        xb_dev = _move_batch_to_device(xb, device)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            if return_attention:
                logits, attn = model(xb_dev, return_attention=True)
                all_attn.append(attn.float().cpu())
            else:
                logits = model(xb_dev, return_attention=False)
        all_logits.append(logits.float().cpu())
        all_labels.append(yb.cpu())

    if not all_logits:
        empty_logits = torch.empty((0, 0), dtype=torch.float32)
        empty_labels = torch.empty((0,), dtype=torch.long)
        if return_attention:
            return empty_logits, empty_labels, torch.empty((0, 0), dtype=torch.float32)
        return empty_logits, empty_labels

    logits_cat = torch.cat(all_logits, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)
    if return_attention:
        return logits_cat, labels_cat, torch.cat(all_attn, dim=0)
    return logits_cat, labels_cat


def save_checkpoint(checkpoint_path: str | Path, payload: dict) -> Path:
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_model(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> dict:
    """Loads a self-contained Multi-Modal Fusion checkpoint and returns the model bundle."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at '{path}'.")

    dev = resolve_device(device)
    payload = torch.load(path, map_location=dev, weights_only=False)

    model = AudioMultiModalNet(**payload["model_kwargs"])
    model.load_state_dict(payload["model_state_dict"])
    model.to(dev)
    model.eval()

    config = MultiModalConfig.from_dict(payload["config"])
    idx_to_label = {int(k): str(v) for k, v in payload["idx_to_label"].items()}
    label_to_idx = {str(k): int(v) for k, v in payload["label_to_idx"].items()}
    norm_mean = {str(k): np.asarray(v, dtype=np.float32) for k, v in payload["norm_mean"].items()}
    norm_std = {str(k): np.asarray(v, dtype=np.float32) for k, v in payload["norm_std"].items()}

    raw_img_size = payload.get("image_size")
    image_size = (
        (int(raw_img_size[0]), int(raw_img_size[1]))
        if raw_img_size is not None
        else vsfe.DEFAULT_IMAGE_SIZE
    )

    return {
        "model": model,
        "device": dev,
        "checkpoint_path": path,
        "config": config,
        "active_features": [str(f) for f in payload["active_features"]],
        "modality_groups": {
            str(k): [str(f) for f in v]
            for k, v in payload["model_kwargs"]["modality_groups"].items()
        },
        "modality_names": [str(m) for m in payload["modality_names"]],
        "feature_shapes": {
            str(k): [int(d) for d in v] for k, v in payload["feature_shapes"].items()
        },
        "feature_dtypes": {
            str(k): str(v) for k, v in payload.get("feature_dtypes", {}).items()
        },
        "image_size": image_size,
        "image_sources": dict(payload.get("image_sources", {})),
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "label_level": str(payload.get("label_level", "target")),
        "target_classes": list(payload["target_classes"]),
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "temperature": float(payload.get("temperature", 1.0)),
        "metrics": dict(payload.get("metrics", {})),
    }


def _resolve_bundle(
    checkpoint_or_bundle: str | Path | dict,
    device: str | torch.device | None = None,
) -> dict:
    if isinstance(checkpoint_or_bundle, dict) and "model" in checkpoint_or_bundle:
        bundle = checkpoint_or_bundle
        if device is not None:
            dev = resolve_device(device)
            if bundle["device"] != dev:
                bundle["model"].to(dev)
                bundle["device"] = dev
        bundle["model"].eval()
        return bundle
    return load_model(checkpoint_or_bundle, device=device)


def plot_training_curves(history: list[dict], save_path: str | Path) -> Path:
    """Saves training/validation loss, accuracy, and macro-F1 curves to PNG."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return out

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]
    val_f1 = [row["val_macro_f1"] for row in history]

    fig = Figure(figsize=(11, 4.5), dpi=130)
    FigureCanvasAgg(fig)
    ax_loss = fig.add_subplot(1, 2, 1)
    ax_metric = fig.add_subplot(1, 2, 2)

    ax_loss.plot(epochs, train_loss, label="Train Loss", linewidth=1.8)
    ax_loss.plot(epochs, val_loss, label="Val Loss", linewidth=1.8)
    ax_loss.set_title("Multi-Modal Training & Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_metric.plot(epochs, train_acc, label="Train Acc", linewidth=1.8)
    ax_metric.plot(epochs, val_acc, label="Val Acc", linewidth=1.8)
    ax_metric.plot(epochs, val_f1, label="Val Macro-F1", linewidth=1.8, linestyle="--")
    ax_metric.set_title("Multi-Modal Accuracy & Macro-F1")
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel("Score")
    ax_metric.set_ylim(0.0, 1.02)
    ax_metric.grid(True, alpha=0.3)
    ax_metric.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    return out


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
    config: MultiModalConfig | None = None,
    device: str | torch.device | None = None,
    overwrite: bool = False,
) -> dict:
    """
    Trains ``AudioMultiModalNet`` using pre-loaded ``train_loader``, ``val_loader``,
    and ``metadata``, calibrates prediction confidence via validation temperature
    scaling, and persists self-contained checkpoints + training artifacts.
    """
    cfg = config if config is not None else MultiModalConfig()
    out_dir = Path(model_dir)
    best_ckpt_path = out_dir / "best_model.pt"

    if best_ckpt_path.exists() and not overwrite:
        print(f"Checkpoint already exists at '{best_ckpt_path}', loading (set overwrite=True to retrain).")
        return load_model(best_ckpt_path, device=device)

    set_seed(cfg.seed)
    dev = resolve_device(device)

    available_features = list(metadata["features"])
    if cfg.features is None:
        active_features = tuple(available_features)
    else:
        active_features = tuple(dict.fromkeys(cfg.features))
        missing = [f for f in active_features if f not in available_features]
        if missing:
            raise ValueError(
                f"Requested feature(s) {missing} not in dataset metadata (available: {available_features})."
            )

    try:
        feature_shapes = {
            f: [int(d) for d in metadata["feature_shapes"][f]] for f in active_features
        }
        feature_dtypes = {
            f: str(metadata.get("feature_dtypes", {}).get(f, "float32")) for f in active_features
        }
        raw_img_size = metadata.get("image_size")
        image_size = (
            [int(raw_img_size[0]), int(raw_img_size[1])]
            if raw_img_size is not None
            else [int(vsfe.DEFAULT_IMAGE_SIZE[0]), int(vsfe.DEFAULT_IMAGE_SIZE[1])]
        )
        image_sources = {
            f: str(metadata.get("image_sources", {}).get(f, "array"))
            for f in active_features
            if vsfe.is_image_feature(f)
        }

        modality_groups = group_modalities(active_features, feature_shapes)
        modality_names = list(modality_groups.keys())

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
        norm_mean: dict[str, np.ndarray] = {}
        norm_std: dict[str, np.ndarray] = {}
        for feat in active_features:
            if feat in norm_stats:
                norm_mean[feat] = np.asarray(norm_stats[feat][0], dtype=np.float32)
                norm_std[feat] = np.asarray(norm_stats[feat][1], dtype=np.float32)
            else:
                norm_mean[feat] = np.zeros(1, dtype=np.float32)
                norm_std[feat] = np.ones(1, dtype=np.float32)

        model_kwargs = {
            "modality_groups": modality_groups,
            "feature_shapes": feature_shapes,
            "num_classes": num_classes,
            "embed_dim": int(cfg.embed_dim),
            "spec_channels": [int(c) for c in cfg.spec_channels],
            "image_channels": [int(c) for c in cfg.image_channels],
            "zrc_channels": [int(c) for c in cfg.zrc_channels],
            "waveform_channels": [int(c) for c in cfg.waveform_channels],
            "scalar_hidden_dim": int(cfg.scalar_hidden_dim),
            "dropout": float(cfg.dropout),
            "modality_dropout": float(cfg.modality_dropout),
        }
        model = AudioMultiModalNet(**model_kwargs).to(dev)

        class_weights = (
            compute_smoothed_class_weights(
                train_loader.dataset.labels,
                num_classes=num_classes,
                power=cfg.class_weight_power,
                max_weight=cfg.class_weight_max,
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
            mode="min",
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

        total_params = sum(p.numel() for p in model.parameters())
        print(
            f"Training AudioMultiModalNet on {describe_device(dev)} | "
            f"params={total_params:,} | amp={amp_enabled} | "
            f"modalities={len(modality_names)} ({modality_names}) from {len(active_features)} features | "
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
                if yb.size(0) == 1 and len(train_loader.dataset) > 1:
                    continue
                xb_dev = _move_batch_to_device(xb, dev)
                yb_dev = yb.to(dev, non_blocking=True)
                if cfg.use_augmentation:
                    xb_dev = augment_batch(xb_dev, modality_groups, cfg)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits = model(xb_dev)
                    loss = train_criterion(logits, yb_dev)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()

                batch_n = yb_dev.size(0)
                running_loss += float(loss.item()) * batch_n
                correct += int((logits.detach().argmax(dim=1) == yb_dev).sum().item())
                total += batch_n

            train_loss = running_loss / max(1, total)
            train_acc = correct / max(1, total)

            val_logits, val_labels = _collect_logits(
                model, monitor_loader, dev, use_amp=amp_enabled, return_attention=False
            )
            val_loss = float(eval_criterion(val_logits, val_labels).item())
            scheduler.step(val_loss)
            val_preds = val_logits.argmax(dim=1).numpy()
            val_true = val_labels.numpy()
            val_acc = float(accuracy_score(val_true, val_preds))
            val_macro_f1 = float(f1_score(val_true, val_preds, average="macro", zero_division=0))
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

        assert best_state_dict is not None
        model.load_state_dict(best_state_dict)
        model.to(dev)
        model.eval()

        if val_loader is not None:
            val_logits, val_labels = _collect_logits(
                model, val_loader, dev, use_amp=amp_enabled, return_attention=False
            )
            probs_before = F.softmax(val_logits, dim=1).numpy()
            val_ece_before = compute_ece(probs_before, val_labels.numpy())
            temperature = fit_temperature(val_logits, val_labels)
            probs_after = F.softmax(val_logits / temperature, dim=1).numpy()
            val_ece_after = compute_ece(probs_after, val_labels.numpy())
        else:
            temperature = 1.0
            val_ece_before = 0.0
            val_ece_after = 0.0

        metrics_summary = {
            "best_epoch": int(best_epoch),
            "best_val_macro_f1": float(best_val_macro_f1),
            "best_val_loss": float(best_val_loss),
            "val_ece_before": float(val_ece_before),
            "val_ece_after": float(val_ece_after),
        }

        cfg_dict = asdict(cfg)
        cfg_dict["features"] = list(active_features)

        base_payload = {
            "model_name": "AudioMultiModalNet",
            "model_kwargs": model_kwargs,
            "config": cfg_dict,
            "active_features": list(active_features),
            "modality_names": modality_names,
            "feature_shapes": feature_shapes,
            "feature_dtypes": feature_dtypes,
            "image_size": image_size,
            "image_sources": image_sources,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "label_level": cfg.label_level,
            "target_classes": target_classes,
            "label_to_idx": label_to_idx,
            "idx_to_label": idx_to_label,
            "temperature": float(temperature),
            "metrics": metrics_summary,
        }

        best_payload = dict(base_payload, model_state_dict=best_state_dict)
        save_checkpoint(best_ckpt_path, best_payload)

        last_payload = dict(
            base_payload,
            model_state_dict=last_state_dict,
            optimizer_state_dict=optimizer.state_dict(),
            last_epoch=int(history[-1]["epoch"]) if history else 0,
        )
        save_checkpoint(out_dir / "last_model.pt", last_payload)

        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
        plot_training_curves(history, out_dir / "training_curves.png")

        print(
            f"Saved Multi-Modal checkpoint to '{best_ckpt_path}' "
            f"(best_epoch={best_epoch}, val_macro_f1={best_val_macro_f1:.4f}, "
            f"temperature={temperature:.4f}, val_ECE: {val_ece_before:.4f} -> {val_ece_after:.4f})."
        )
        return load_model(best_ckpt_path, device=dev)
    finally:
        pass



def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: str | Path,
    title: str = "Multi-Modal Test Confusion Matrix",
) -> Path:
    """Saves a readable confusion matrix PNG with counts and row-normalized percentages."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_classes = len(class_names)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    fig_side = max(7.0, 0.85 * n_classes + 2.5)
    fig = Figure(figsize=(fig_side, fig_side * 0.88), dpi=140)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    tick_fs = 8 if n_classes >= 10 else 9
    cell_fs = 7 if n_classes >= 10 else 9
    ticks = np.arange(n_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=tick_fs)
    ax.set_yticklabels(class_names, fontsize=tick_fs)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    for i in range(n_classes):
        for j in range(n_classes):
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}\n({pct:.0f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=cell_fs,
            )

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    return out


def plot_modality_importance(
    modality_importance: Mapping[str, float],
    save_path: str | Path,
    title: str = "Multi-Modal Gated Attention Importance",
) -> Path:
    """Saves a horizontal bar chart of mean learned attention weights per modality."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not modality_importance:
        return out

    items = sorted(modality_importance.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    vals = [float(v) for _, v in items]

    fig_h = max(3.6, 0.55 * len(names) + 1.5)
    fig = Figure(figsize=(8.0, fig_h), dpi=130)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, vals, color="#2b6cb0", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max(0.25, max(vals) * 1.22))
    ax.set_xlabel("Mean Attention Weight")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)

    for bar, val in zip(bars, vals):
        ax.text(
            val + 0.008,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val * 100.0:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    return out


def evaluate_model(
    checkpoint_or_bundle: str | Path | dict,
    test_loader: torch.utils.data.DataLoader,
    output_dir: str | Path | None = None,
    device: str | torch.device | None = None,
) -> dict:
    """
    Evaluates a trained Multi-Modal Fusion checkpoint on ``test_loader``,
    exporting ``test_metrics.json``, ``confusion_matrix.png``,
    ``modality_importance.png``, and ``misclassified_samples.csv``.
    """
    bundle = _resolve_bundle(checkpoint_or_bundle, device=device)
    model: AudioMultiModalNet = bundle["model"]
    dev: torch.device = bundle["device"]
    cfg: MultiModalConfig = bundle["config"]
    active_features: list[str] = bundle["active_features"]
    modality_names: list[str] = bundle["modality_names"]
    target_classes: list[str] = bundle["target_classes"]
    idx_to_label: dict[int, str] = bundle["idx_to_label"]
    temperature: float = bundle["temperature"]

    if hasattr(test_loader.dataset, "metadata"):
        ds_meta = test_loader.dataset.metadata
        ds_label_level = getattr(test_loader.dataset, "label_level", None) or ds_meta.get("label_level", "subclass")
        if cfg.selected_classes is not None or ds_label_level != cfg.label_level:
            test_loader = _filter_dataloader_by_classes(
                test_loader, ds_meta, cfg.label_level, target_classes, shuffle=False
            )

    out_dir = Path(output_dir) if output_dir is not None else Path(bundle["checkpoint_path"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    test_logits, test_labels, test_attn = _collect_logits(
        model,
        test_loader,
        dev,
        use_amp=cfg.use_amp,
        return_attention=True,
    )

    y_true = test_labels.numpy()
    probs = F.softmax(test_logits / float(temperature), dim=1).numpy()
    y_pred = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    attn_np = test_attn.numpy()

    num_classes = len(target_classes)
    label_indices = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 0 else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    ece = compute_ece(probs, y_true)

    correct_mask = y_pred == y_true
    mean_conf_correct = float(confidences[correct_mask].mean()) if correct_mask.any() else 0.0
    mean_conf_incorrect = float(confidences[~correct_mask].mean()) if (~correct_mask).any() else 0.0
    low_conf_rate = float((confidences < cfg.confidence_threshold).mean()) if len(confidences) else 0.0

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

    overall_mod_importance = (
        {mod: float(attn_np[:, i].mean()) for i, mod in enumerate(modality_names)}
        if len(attn_np) > 0
        else {mod: 0.0 for mod in modality_names}
    )
    per_class_mod_importance: dict[str, dict[str, float]] = {}
    for cls_idx, cls_name in enumerate(target_classes):
        cls_mask = y_true == cls_idx
        if cls_mask.any():
            per_class_mod_importance[cls_name] = {
                mod: float(attn_np[cls_mask, i].mean()) for i, mod in enumerate(modality_names)
            }
        else:
            per_class_mod_importance[cls_name] = {mod: 0.0 for mod in modality_names}

    cm_path = plot_confusion_matrix(cm, target_classes, out_dir / "confusion_matrix.png")
    mod_plot_path = plot_modality_importance(
        overall_mod_importance, out_dir / "modality_importance.png"
    )

    manifest_df = pd.DataFrame(index=range(len(y_true)))
    mis_rows: list[dict] = []
    for idx in np.where(~correct_mask)[0]:
        true_idx = int(y_true[idx])
        pred_idx = int(y_pred[idx])
        row_info = {
            "test_index": int(idx),
            "true_label": idx_to_label.get(true_idx, f"unknown_{true_idx}"),
            "predicted_label": idx_to_label.get(pred_idx, f"unknown_{pred_idx}"),
            "confidence": float(confidences[idx]),
            "true_label_prob": float(probs[idx, true_idx]) if 0 <= true_idx < probs.shape[1] else 0.0,
        }
        for col in ("path", "class_name", "subclass_name"):
            if col in manifest_df.columns and idx < len(manifest_df):
                row_info[col] = manifest_df.iloc[int(idx)][col]
        for m_idx, mod in enumerate(modality_names):
            row_info[f"attn_{mod}"] = float(attn_np[idx, m_idx])
        mis_rows.append(row_info)

    mis_df = pd.DataFrame(mis_rows)
    if not mis_df.empty:
        mis_df = mis_df.sort_values(by="confidence", ascending=False).reset_index(drop=True)
    mis_csv_path = out_dir / "misclassified_samples.csv"
    mis_df.to_csv(mis_csv_path, index=False)

    metrics = {
        "num_test_samples": int(len(y_true)),
        "num_classes": int(num_classes),
        "target_classes": target_classes,
        "active_features": active_features,
        "modality_names": modality_names,
        "temperature": float(temperature),
        "confidence_threshold": float(cfg.confidence_threshold),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "ece": ece,
        "mean_confidence_correct": mean_conf_correct,
        "mean_confidence_incorrect": mean_conf_incorrect,
        "low_confidence_rate": low_conf_rate,
        "num_misclassified": int((~correct_mask).sum()),
        "modality_importance": overall_mod_importance,
        "per_class_modality_importance": per_class_mod_importance,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "artifacts": {
            "metrics_json": str((out_dir / "test_metrics.json").resolve()),
            "confusion_matrix_png": str(cm_path.resolve()),
            "modality_importance_png": str(mod_plot_path.resolve()),
            "misclassified_csv": str(mis_csv_path.resolve()),
        },
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    mod_summary = ", ".join(
        f"{k}={v * 100.0:.1f}%"
        for k, v in sorted(overall_mod_importance.items(), key=lambda kv: kv[1], reverse=True)
    )
    print(
        f"\nMulti-Modal Test Evaluation ({len(y_true)} samples, T={temperature:.4f}):\n"
        f"  Accuracy={acc:.4f} | Balanced Acc={bal_acc:.4f} | "
        f"Macro-F1={macro_f1:.4f} | Weighted-F1={weighted_f1:.4f} | ECE={ece:.4f}\n"
        f"  Mean Conf (correct={mean_conf_correct:.4f}, incorrect={mean_conf_incorrect:.4f}) | "
        f"Low-Conf Rate (<{cfg.confidence_threshold:.2f})={low_conf_rate:.4f}\n"
        f"  Modality Importance: {mod_summary}\n"
        f"{report_text}"
    )
    return metrics


def extract_all_features_from_waveform(
    waveform: np.ndarray,
    sr: int,
    active_features: Sequence[str],
    image_size: tuple[int, int] = vsfe.DEFAULT_IMAGE_SIZE,
) -> dict[str, np.ndarray]:
    """
    Extracts every feature listed in ``active_features`` from a single mono waveform,
    reusing ``vehicle_sound_feature_extraction.py`` so inference matches training.
    """
    y = np.asarray(waveform, dtype=np.float32)
    sr_int = int(sr)
    requested = set(active_features)
    extracted: dict[str, np.ndarray] = {}

    base_cache: dict[str, np.ndarray] = {}

    def _get_base(base_name: str) -> np.ndarray:
        if base_name in base_cache:
            return base_cache[base_name]
        if base_name == "log_mel":
            arr = vsfe.log_mel(y, sr_int).astype(np.float32)
        elif base_name == "mfcc":
            arr = vsfe.mfcc_specific(y, sr_int).astype(np.float32)
        elif base_name == "cqt":
            arr = vsfe.compute_cqt_spectrogram_specific(y, sr_int).astype(np.float32)
        elif base_name == "zrc":
            arr = vsfe.zrc(y).astype(np.float32)
        elif base_name == "stft":
            arr = vsfe.stft_mag_spectrogram(y, sr_int).astype(np.float32)
        else:
            raise ValueError(f"Unsupported spectrogram feature '{base_name}' for waveform extraction.")
        base_cache[base_name] = arr
        return arr

    fourier_res: dict | None = None
    fourier_keys = {"fourier_peak_freq", "fourier_centroid", "fourier_rolloff"}
    if requested & fourier_keys:
        fourier_res = vsfe.fourier_frequency_analysis(waveform=y, sr=sr_int)

    for feat in active_features:
        if feat == "waveform":
            extracted[feat] = y
        elif feat == "fourier_peak_freq":
            assert fourier_res is not None
            extracted[feat] = np.asarray(float(fourier_res["peak_frequency_hz"]), dtype=np.float32)
        elif feat == "fourier_centroid":
            assert fourier_res is not None
            extracted[feat] = np.asarray(float(fourier_res["spectral_centroid_hz"]), dtype=np.float32)
        elif feat == "fourier_rolloff":
            assert fourier_res is not None
            extracted[feat] = np.asarray(float(fourier_res["spectral_rolloff_hz"]), dtype=np.float32)
        elif vsfe.is_image_feature(feat):
            base_name = vsfe.base_feature_name(feat)
            base_arr = _get_base(base_name)
            extracted[feat] = vsfe.feature_to_image_array(
                base_arr, feat, image_size=image_size
            )
        else:
            extracted[feat] = _get_base(feat)

    return extracted


def _slice_waveform_windows(waveform: np.ndarray, target_len: int) -> list[np.ndarray]:
    y = np.asarray(waveform, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=0).astype(np.float32)
    n = len(y)
    if n <= target_len:
        pad_total = target_len - n
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return [np.pad(y, (pad_left, pad_right), mode="constant").astype(np.float32)]

    hop = max(1, target_len // 2)
    windows: list[np.ndarray] = []
    start = 0
    while start + target_len <= n:
        windows.append(y[start : start + target_len])
        start += hop
    if start < n and (n - target_len) > (start - hop):
        windows.append(y[n - target_len : n])
    return windows


def _prepare_single_sample_tensors(
    raw_features: Mapping[str, object],
    bundle: dict,
) -> dict[str, torch.Tensor]:
    """Converts one sample's raw features into standardized batched tensors on ``bundle['device']``."""
    dev: torch.device = bundle["device"]
    norm_mean: dict[str, np.ndarray] = bundle["norm_mean"]
    norm_std: dict[str, np.ndarray] = bundle["norm_std"]
    image_size: tuple[int, int] = bundle["image_size"]

    tensors: dict[str, torch.Tensor] = {}
    for feat in bundle["active_features"]:
        val = raw_features[feat]
        if vsfe.is_image_feature(feat) and isinstance(val, (str, Path)):
            arr = vsfe.load_image_array(val, image_size=image_size, grayscale=True)
        else:
            arr = np.asarray(val)

        if arr.dtype == np.uint8:
            arr_f = arr.astype(np.float32) / 255.0
        else:
            arr_f = arr.astype(np.float32, copy=False)

        mean = norm_mean[feat]
        std = norm_std[feat]
        arr_f = (arr_f - mean[0]) / (std[0] + 1e-8)

        if arr_f.ndim == 2:
            arr_f = arr_f[np.newaxis, :, :]  # (1, H, W)
        t = torch.from_numpy(np.asarray(arr_f, dtype=np.float32)).unsqueeze(0).to(dev)
        tensors[feat] = t

    return tensors


def _format_prediction(
    probs: np.ndarray,
    attn_weights: np.ndarray,
    bundle: dict,
    top_k: int = 3,
    confidence_threshold: float | None = None,
) -> dict:
    idx_to_label: dict[int, str] = bundle["idx_to_label"]
    modality_names: list[str] = bundle["modality_names"]
    thresh = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else float(bundle["config"].confidence_threshold)
    )
    k = max(1, min(int(top_k), len(probs)))
    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    confidence = float(probs[best_idx])

    return {
        "predicted_label": idx_to_label[best_idx],
        "predicted_index": best_idx,
        "confidence": confidence,
        "is_confident": bool(confidence >= thresh),
        "confidence_threshold": thresh,
        "top_k": [
            {"label": idx_to_label[int(i)], "probability": float(probs[int(i)])}
            for i in order[:k]
        ],
        "probabilities": {idx_to_label[int(i)]: float(probs[int(i)]) for i in range(len(probs))},
        "modality_weights": {
            mod: float(attn_weights[m_idx]) for m_idx, mod in enumerate(modality_names)
        },
    }


@torch.no_grad()
def predict_waveform(
    waveform: np.ndarray,
    sr: int,
    checkpoint_or_bundle: str | Path | dict,
    top_k: int = 3,
    confidence_threshold: float | None = None,
    device: str | torch.device | None = None,
) -> dict:
    """Predicts calibrated vehicle subclass probabilities and modality weights from a waveform."""
    bundle = _resolve_bundle(checkpoint_or_bundle, device=device)
    cfg: MultiModalConfig = bundle["config"]
    model: AudioMultiModalNet = bundle["model"]
    temperature: float = bundle["temperature"]

    y = np.asarray(waveform, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=0).astype(np.float32)
    if int(sr) != int(cfg.sample_rate):
        y = librosa.resample(y, orig_sr=int(sr), target_sr=int(cfg.sample_rate)).astype(np.float32)

    target_len = int(round(cfg.sample_rate * cfg.duration_sec))
    windows = _slice_waveform_windows(y, target_len)

    window_probs: list[np.ndarray] = []
    window_attns: list[np.ndarray] = []
    for win in windows:
        raw_feats = extract_all_features_from_waveform(
            waveform=win,
            sr=cfg.sample_rate,
            active_features=bundle["active_features"],
            image_size=bundle["image_size"],
        )
        tensors = _prepare_single_sample_tensors(raw_feats, bundle)
        logits, attn = model(tensors, return_attention=True)
        probs = F.softmax(logits / float(temperature), dim=1).squeeze(0).cpu().numpy()
        window_probs.append(probs)
        window_attns.append(attn.squeeze(0).cpu().numpy())

    avg_probs = np.mean(window_probs, axis=0)
    avg_probs = avg_probs / max(float(avg_probs.sum()), 1e-12)
    avg_attn = np.mean(window_attns, axis=0)
    avg_attn = avg_attn / max(float(avg_attn.sum()), 1e-12)

    result = _format_prediction(
        avg_probs, avg_attn, bundle, top_k=top_k, confidence_threshold=confidence_threshold
    )
    result["num_windows"] = len(windows)
    return result


def predict_wav(
    audio_path: str | Path | Sequence[str | Path],
    checkpoint_or_bundle: str | Path | dict,
    top_k: int = 3,
    confidence_threshold: float | None = None,
    device: str | torch.device | None = None,
) -> dict | list[dict]:
    """
    Predicts vehicle subclass for a single ``.wav`` file, a directory of ``.wav``
    files, or a sequence of ``.wav`` file paths.
    """
    bundle = _resolve_bundle(checkpoint_or_bundle, device=device)

    if isinstance(audio_path, (str, Path)):
        p = Path(audio_path)
        if p.is_dir():
            paths = sorted(p.rglob("*.wav"))
            if not paths:
                raise FileNotFoundError(f"No .wav files found under '{p}'.")
            return [
                predict_wav(fp, bundle, top_k=top_k, confidence_threshold=confidence_threshold)
                for fp in paths
            ]
        if not p.is_file():
            raise FileNotFoundError(f"Audio file not found: '{p}'.")
        y, sr = librosa.load(str(p), sr=None, mono=True)
        res = predict_waveform(
            waveform=y,
            sr=int(sr),
            checkpoint_or_bundle=bundle,
            top_k=top_k,
            confidence_threshold=confidence_threshold,
        )
        res["path"] = str(p)
        return res

    results: list[dict] = []
    for item in audio_path:
        res = predict_wav(
            item, bundle, top_k=top_k, confidence_threshold=confidence_threshold
        )
        if isinstance(res, list):
            results.extend(res)
        else:
            results.append(res)
    return results


@torch.no_grad()
def predict_from_dataframe(
    df: pd.DataFrame,
    checkpoint_or_bundle: str | Path | dict,
    indices: Sequence[int] | None = None,
    top_k: int = 3,
    confidence_threshold: float | None = None,
    device: str | torch.device | None = None,
) -> list[dict]:
    """
    Predicts vehicle subclasses for rows of a DataFrame (either directly from
    precomputed multi-modal feature columns, or by falling back to ``waveform``/``path``).
    """
    bundle = _resolve_bundle(checkpoint_or_bundle, device=device)
    model: AudioMultiModalNet = bundle["model"]
    active_features: list[str] = bundle["active_features"]
    temperature: float = bundle["temperature"]

    row_indices = list(range(len(df))) if indices is None else [int(i) for i in indices]
    has_all_features = all(f in df.columns for f in active_features)
    results: list[dict] = []

    for row_idx in row_indices:
        row = df.iloc[row_idx]
        can_use_precomputed = has_all_features and all(
            row[f] is not None and not (isinstance(row[f], float) and np.isnan(row[f]))
            for f in active_features
        )

        if can_use_precomputed:
            raw_feats = {f: row[f] for f in active_features}
            tensors = _prepare_single_sample_tensors(raw_feats, bundle)
            logits, attn = model(tensors, return_attention=True)
            probs = F.softmax(logits / float(temperature), dim=1).squeeze(0).cpu().numpy()
            attn_np = attn.squeeze(0).cpu().numpy()
            res = _format_prediction(
                probs, attn_np, bundle, top_k=top_k, confidence_threshold=confidence_threshold
            )
            res["num_windows"] = 1
        elif "waveform" in df.columns and row["waveform"] is not None:
            sr = int(row["sr"]) if "sr" in df.columns else int(bundle["config"].sample_rate)
            res = predict_waveform(
                waveform=row["waveform"],
                sr=sr,
                checkpoint_or_bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        elif "path" in df.columns and isinstance(row["path"], (str, Path)) and Path(row["path"]).is_file():
            res = predict_wav(
                audio_path=row["path"],
                checkpoint_or_bundle=bundle,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
            )
        else:
            missing = [f for f in active_features if f not in df.columns]
            raise ValueError(
                f"Row {row_idx} is missing required feature(s) {missing} and has no usable 'waveform' or 'path' fallback."
            )

        res["row_index"] = row_idx
        if "path" in df.columns:
            res["path"] = str(row["path"])
        if "class_name" in df.columns:
            res["true_class"] = str(row["class_name"])
        if "subclass_name" in df.columns:
            res["true_subclass"] = str(row["subclass_name"])
        results.append(res)

    return results

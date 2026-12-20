"""
Dataset builder for vehicle sound classification.

Filters a feature DataFrame (from ``main.py``) by configurable class/subclass
target labels, splits each subclass into locally stored ``train`` / ``val`` /
``test`` splits (default 80/10/10), saves train-only normalization statistics,
and provides disk-backed PyTorch Dataset / DataLoader utilities.
"""

from __future__ import annotations

import os
import random
import datetime
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence
import pickle

# Prevent Intel OpenMP duplicate-runtime aborts on Windows conda environments
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import vehicle_sound_feature_extraction as vsfe

DEFAULT_TARGET_LABELS: tuple[str, ...] = (
    "Train:Tram",
    "Car:Internal Combustion",
    "Bus",
)

DEFAULT_FEATURES: tuple[str, ...] = (
    "log_mel",
    "mfcc",
    "stft",
    "cqt",
    "zrc",
    "log_mel_img",
    "mfcc_img",
    "stft_img",
    "cqt_img",
    "zrc_img",
    "f_frequencies",
    "f_magnitude",
    "f_magnitude_db",
    "f_peak_frequency_hz",
    "f_spectral_centroid_hz",
    "f_spectral_spread_hz",
    "f_spectral_rolloff_hz",
    "waveform",
)

def save_cache(df: pd.DataFrame, label_maps: Mapping[str, int], f_name: str = r"artifacts\cache") -> None:
    print("Started shaving df at location: ", fr"artifacts\cache\{f_name}_df_cache.pkl")
    cache_path = Path(fr"artifacts\cache\{f_name}_df_cache.pkl")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"df": df, "label_maps": label_maps}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Cached df saved")

def load_cache(f_name) -> tuple[pd.DataFrame, Mapping[str, int]]:
    print("Started loading df at location: ", f_name)
    with open(Path(fr"artifacts\cache\{f_name}_df_cache.pkl"), "rb") as f:
        cached = pickle.load(f)
    print("Cache loaded")
    return cached["df"], cached["label_maps"]

def is_image_feature(feature_name: str) -> bool:
    """Returns True if ``feature_name`` refers to a spectrogram image feature."""
    return vsfe.is_image_feature(feature_name)


def analyse_df_and_label_map(
    df: pd.DataFrame,
    label_map: Mapping[str, Any] | None = None,
    print_analyses: bool = True,
) -> dict[str, Any]:
    """
    Analyses the df and label_map and output the class and subclass of the df
    as well the count of all the classes and the all extracted features and images.

    :param df: pd.DataFrame, dataset DataFrame containing class, subclass and feature metadata
    :param label_map: Mapping, dictionary or mapping containing class/subclass mapping metadata
    :param print_analyses: bool, whether to print the formatted summary report (default True)
    :return: dict containing summary statistics of classes, subclasses, features, and images
    """
    total_samples = len(df) if df is not None else 0

    class_counts: dict[str, int] = {}
    subclass_counts: dict[str, int] = {}

    if df is not None and not df.empty:
        if "class_name" in df.columns:
            class_counts = df["class_name"].value_counts().to_dict()
        elif "target_label" in df.columns:
            class_counts = df["target_label"].value_counts().to_dict()
        if "subclass_name" in df.columns:
            subclass_counts = df["subclass_name"].value_counts().to_dict()

    classes: list[str] = []
    subclasses: list[str] = []
    class_to_idx: dict[str, int] = {}
    subclass_to_idx: dict[str, int] = {}

    if isinstance(label_map, Mapping):
        if "class_to_idx" in label_map and isinstance(label_map["class_to_idx"], Mapping):
            class_to_idx = dict(label_map["class_to_idx"])
        if "subclass_to_idx" in label_map and isinstance(label_map["subclass_to_idx"], Mapping):
            subclass_to_idx = dict(label_map["subclass_to_idx"])
        if "classes" in label_map and isinstance(label_map["classes"], Sequence):
            classes = [str(c) for c in label_map["classes"]]
        if "subclasses" in label_map and isinstance(label_map["subclasses"], Sequence):
            subclasses = [str(s) for s in label_map["subclasses"]]

        # Handle flat label_map if class_to_idx / subclass_to_idx were not explicitly keyed
        if not class_to_idx and not subclass_to_idx:
            for k, v in label_map.items():
                if isinstance(v, (int, np.integer)):
                    if ":" in str(k) or (subclass_counts and str(k) in subclass_counts):
                        subclass_to_idx[str(k)] = int(v)
                    else:
                        class_to_idx[str(k)] = int(v)

    if not classes:
        classes = sorted(class_counts.keys()) if class_counts else sorted(class_to_idx.keys())
    if not subclasses:
        subclasses = sorted(subclass_counts.keys()) if subclass_counts else sorted(subclass_to_idx.keys())

    for idx, cls in enumerate(classes):
        class_to_idx.setdefault(cls, idx)
    for idx, sub in enumerate(subclasses):
        subclass_to_idx.setdefault(sub, idx)

    hierarchy: dict[str, dict[str, Any]] = {}
    for cls in classes:
        cls_subs = [sub for sub in subclasses if sub.startswith(f"{cls}:")]
        hierarchy[cls] = {
            "count": class_counts.get(cls, 0),
            "subclasses": {sub: subclass_counts.get(sub, 0) for sub in cls_subs},
        }

    metadata_cols = {
        "path",
        "class_name",
        "class_idx",
        "subclass_name",
        "subclass_idx",
        "target_label",
        "target_idx",
        "sr",
        "duration_sec",
    }

    extracted_features: dict[str, dict[str, Any]] = {}
    extracted_images: dict[str, dict[str, Any]] = {}

    if df is not None and not df.empty:
        for col in df.columns:
            if col in metadata_cols:
                continue

            is_img = is_image_feature(col)
            valid_mask = df[col].notna()
            valid_count = int(valid_mask.sum())
            pct = (valid_count / total_samples * 100.0) if total_samples > 0 else 0.0

            sample_item = None
            for val in df[col]:
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    sample_item = val
                    break

            sample_shape = None
            sample_dtype = None
            item_type = None

            if sample_item is not None:
                item_type = type(sample_item).__name__
                if isinstance(sample_item, np.ndarray):
                    sample_shape = list(sample_item.shape)
                    sample_dtype = str(sample_item.dtype)
                elif hasattr(sample_item, "shape"):
                    sample_shape = list(sample_item.shape)
                    sample_dtype = str(getattr(sample_item, "dtype", type(sample_item).__name__))
                elif isinstance(sample_item, (str, Path)):
                    item_type = "file_path"
                    if str(sample_item).lower().endswith((".png", ".jpg", ".jpeg")):
                        is_img = True
                elif isinstance(sample_item, (int, float, np.number)):
                    sample_shape = []
                    sample_dtype = type(sample_item).__name__

            feat_info = {
                "name": col,
                "count": valid_count,
                "percentage": pct,
                "type": item_type,
                "shape": sample_shape,
                "dtype": sample_dtype,
            }

            if is_img:
                extracted_images[col] = feat_info
            else:
                extracted_features[col] = feat_info

    if print_analyses:
        print("=== Dataset Analysis ===")
        print(f"Total samples: {total_samples}")

        print(f"\n=== Classes ({len(classes)}) ===")
        if classes:
            for cls in classes:
                cnt = class_counts.get(cls, 0)
                pct = (cnt / total_samples * 100.0) if total_samples > 0 else 0.0
                idx_str = f" [idx={class_to_idx[cls]}]" if cls in class_to_idx else ""
                print(f"  {cls}{idx_str}: {cnt} samples ({pct:.1f}%)")
        else:
            print("  No classes found.")

        print(f"\n=== Subclasses ({len(subclasses)}) ===")
        if subclasses:
            for sub in subclasses:
                cnt = subclass_counts.get(sub, 0)
                pct = (cnt / total_samples * 100.0) if total_samples > 0 else 0.0
                idx_str = f" [idx={subclass_to_idx[sub]}]" if sub in subclass_to_idx else ""
                print(f"  {sub}{idx_str}: {cnt} samples ({pct:.1f}%)")
        else:
            print("  No subclasses found.")

        print("\n=== Hierarchy Breakdown ===")
        if classes:
            for cls in classes:
                cls_info = hierarchy.get(cls, {})
                cls_count = cls_info.get("count", class_counts.get(cls, 0))
                cls_subs = cls_info.get("subclasses", {})
                print(f"  {cls} ({cls_count} samples)")
                if cls_subs:
                    for sub, count in cls_subs.items():
                        sub_label = sub.split(":", 1)[1] if ":" in sub else sub
                        idx_str = f" [idx={subclass_to_idx[sub]}]" if sub in subclass_to_idx else ""
                        print(f"    |-- {sub_label}{idx_str}: {count} samples")
                else:
                    print("    |-- (no registered subclasses)")
        else:
            print("  No hierarchy data available.")

        print(f"\n=== Extracted Features ({len(extracted_features)}) ===")
        if extracted_features:
            for feat_name, info in extracted_features.items():
                shape_str = f", shape={info['shape']}" if info["shape"] is not None else ""
                dtype_str = f", dtype={info['dtype']}" if info["dtype"] is not None else ""
                print(
                    f"  - {feat_name}: {info['count']}/{total_samples} samples "
                    f"({info['percentage']:.1f}%){shape_str}{dtype_str}"
                )
        else:
            print("  No extracted numeric/spectrogram features found.")

        print(f"\n=== Extracted Images ({len(extracted_images)}) ===")
        if extracted_images:
            for img_name, info in extracted_images.items():
                type_str = f", format={info['type']}" if info["type"] is not None else ""
                shape_str = f", shape={info['shape']}" if info["shape"] is not None else ""
                print(
                    f"  - {img_name}: {info['count']}/{total_samples} samples "
                    f"({info['percentage']:.1f}%){type_str}{shape_str}"
                )
        else:
            print("  No extracted image features found.")

    return {
        "total_samples": total_samples,
        "classes": classes,
        "class_counts": class_counts,
        "class_to_idx": class_to_idx,
        "subclasses": subclasses,
        "subclass_counts": subclass_counts,
        "subclass_to_idx": subclass_to_idx,
        "hierarchy": hierarchy,
        "extracted_features": extracted_features,
        "extracted_images": extracted_images,
        "feature_counts": {
            **{k: v["count"] for k, v in extracted_features.items()},
            **{k: v["count"] for k, v in extracted_images.items()},
        },
    }


def _split_by_subclass_dfs(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = random.randrange(1,1000),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, int]]]:
    """
    Randomly splits each subclass into ``train_ratio`` (default 80%) train,
    ``val_ratio`` (default 10%) validation, and the remaining test ratio
    (default 10%). Degrades cleanly to a 2-way split when ``val_ratio == 0.0``.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be strictly between 0 and 1, got {train_ratio}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    test_ratio = 1.0 - train_ratio - val_ratio
    if test_ratio <= 1e-9:
        raise ValueError(
            f"train_ratio + val_ratio must be strictly less than 1.0, got {train_ratio + val_ratio}"
        )
    if "subclass_name" not in df.columns:
        raise ValueError("DataFrame must contain a 'subclass_name' column.")
    if len(df) == 0:
        raise ValueError("Cannot split an empty DataFrame.")

    rng = np.random.default_rng(seed)
    df_reset = df.reset_index(drop=True)

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []
    split_counts: dict[str, dict[str, int]] = {}

    for subclass in sorted(df_reset["subclass_name"].unique()):
        sub_idx = df_reset.index[df_reset["subclass_name"] == subclass].to_numpy()
        perm = rng.permutation(sub_idx)
        n = len(perm)

        if val_ratio == 0.0:
            if n == 1:
                warnings.warn(
                    f"Subclass '{subclass}' has only 1 sample; assigning it to train (0 in val, 0 in test).",
                    UserWarning,
                    stacklevel=2,
                )
                n_train, n_val, n_test = 1, 0, 0
            else:
                n_test = max(1, min(n - 1, int(round(n * test_ratio))))
                n_val = 0
                n_train = n - n_test
        else:
            if n == 1:
                warnings.warn(
                    f"Subclass '{subclass}' has only 1 sample; assigning it to train (0 in val, 0 in test).",
                    UserWarning,
                    stacklevel=2,
                )
                n_train, n_val, n_test = 1, 0, 0
            elif n == 2:
                warnings.warn(
                    f"Subclass '{subclass}' has only 2 samples; assigning 1 to train, 0 to val, and 1 to test.",
                    UserWarning,
                    stacklevel=2,
                )
                n_train, n_val, n_test = 1, 0, 1
            else:
                n_val = max(1, int(round(n * val_ratio)))
                n_test = max(1, int(round(n * test_ratio)))
                while n_val + n_test >= n:
                    if n_val >= n_test and n_val > 1:
                        n_val -= 1
                    elif n_test > 1:
                        n_test -= 1
                    else:
                        break
                n_train = n - n_val - n_test

        train_indices.extend(perm[:n_train].tolist())
        val_indices.extend(perm[n_train : n_train + n_val].tolist())
        test_indices.extend(perm[n_train + n_val :].tolist())
        split_counts[subclass] = {
            "total": int(n),
            "train": int(n_train),
            "val": int(n_val),
            "test": int(n_test),
        }

    train_perm = rng.permutation(np.asarray(train_indices, dtype=np.int64))
    val_perm = rng.permutation(np.asarray(val_indices, dtype=np.int64))
    test_perm = rng.permutation(np.asarray(test_indices, dtype=np.int64))

    return (
        df_reset.iloc[train_perm].reset_index(drop=True),
        df_reset.iloc[val_perm].reset_index(drop=True),
        df_reset.iloc[test_perm].reset_index(drop=True),
        split_counts,
    )


class InMemoryAudioDataset(Dataset):
    """In-memory PyTorch Dataset mirroring ``SavedAudioDataset``."""

    def __init__(
        self,
        df: pd.DataFrame,
        features: str | Sequence[str],
        metadata: dict,
        norm_stats: dict[str, tuple[np.ndarray, np.ndarray]],
        label_level: str = "subclass",
        standardize: bool = True,
        add_channel_dim: bool = True,
    ) -> None:
        self.metadata = metadata
        self.label_level = label_level
        self.norm_stats = norm_stats
        self.standardize = standardize
        self.add_channel_dim = add_channel_dim

        if isinstance(features, str):
            self.single_feature = True
            self.features = [features]
        else:
            self.single_feature = False
            self.features = list(features)

        if label_level == "target":
            idx_map = metadata["target_to_idx"]
            col = "subclass_name" if all(v in idx_map for v in df["subclass_name"]) else "class_name"
            self.labels = df[col].map(idx_map).to_numpy(dtype=np.int64)
        elif label_level == "class":
            self.labels = df["class_name"].map(metadata["class_to_idx"]).to_numpy(dtype=np.int64)
        elif label_level == "subclass":
            self.labels = df["subclass_name"].map(metadata["subclass_to_idx"]).to_numpy(dtype=np.int64)
        else:
            raise ValueError(f"label_level must be 'target', 'class', or 'subclass', got '{label_level}'.")

        self.arrays: dict[str, np.ndarray] = {}
        for feat in self.features:
            arrs = [np.asarray(v, dtype=np.float32) for v in df[feat].tolist()]
            self.arrays[feat] = np.stack(arrs, axis=0) if arrs else np.empty((0,), dtype=np.float32)

    def close(self) -> None:
        self.arrays.clear()

    def __len__(self) -> int:
        return len(self.labels)

    def _prepare(self, feat: str, raw: np.ndarray) -> torch.Tensor:
        if raw.dtype == np.uint8:
            arr = np.array(raw, dtype=np.float32, copy=True) / 255.0
        else:
            arr = np.array(raw, dtype=np.float32, copy=True)
        if self.standardize and feat in self.norm_stats:
            mean, std = self.norm_stats[feat]
            m = mean[0] if mean.ndim > arr.ndim else mean
            s = std[0] if std.ndim > arr.ndim else std
            arr = (arr - m) / (s + 1e-8)
        if self.add_channel_dim and arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        return torch.from_numpy(np.asarray(arr, dtype=np.float32))

    def __getitem__(self, idx: int):
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        if self.single_feature:
            feat = self.features[0]
            return self._prepare(feat, self.arrays[feat][idx]), label
        return {feat: self._prepare(feat, self.arrays[feat][idx]) for feat in self.features}, label


def split_by_subclass(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = random.randrange(1,1000),
    features: str | Sequence[str] | None = None,
    label_level: str = "subclass",
    batch_size: int = 32,
    standardize: bool = True,
    add_channel_dim: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    label_maps: Mapping[str, Any] | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, dict[str, int]],
    DataLoader,
    DataLoader | None,
    DataLoader,
    dict,
]:
    """
    Randomly splits each subclass into train/val/test DataFrames and also
    constructs ``train_loader``, ``val_loader``, ``test_loader``, and ``metadata``
    matching ``get_dataloaders``.
    """
    train_df, val_df, test_df, split_counts = _split_by_subclass_dfs(
        df=df, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )

    if features is None:
        candidate_features = (
            "log_mel", "mfcc", "cqt", "zrc", "waveform",
            "f_frequencies", "f_magnitude", "f_magnitude_db",
            "f_peak_frequency_hz", "f_spectral_centroid_hz",
            "f_spectral_spread_hz", "f_spectral_rolloff_hz",
        )
        active_features = [f for f in candidate_features if f in df.columns]
    elif isinstance(features, str):
        active_features = [features]
    else:
        active_features = list(features)

    maps = dict(label_maps) if label_maps is not None else _build_label_maps(df)
    target_classes = list(maps.get("subclasses", sorted(df["subclass_name"].unique().tolist())))
    target_to_idx = dict(maps.get("subclass_to_idx", {c: i for i, c in enumerate(target_classes)}))
    idx_to_target = {int(v): str(k) for k, v in target_to_idx.items()}

    feature_shapes: dict[str, list[int]] = {}
    norm_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for feat in active_features:
        sample_arr = np.asarray(train_df[feat].iloc[0], dtype=np.float32)
        feature_shapes[feat] = list(sample_arr.shape)
        stacked = np.stack([np.asarray(v, dtype=np.float32) for v in train_df[feat].tolist()], axis=0)
        mean = stacked.mean(axis=0, keepdims=False).astype(np.float32)
        std = stacked.std(axis=0, keepdims=False).astype(np.float32)
        norm_stats[feat] = (mean, std)

    metadata = {
        "features": active_features,
        "feature_shapes": feature_shapes,
        "label_level": label_level,
        "target_classes": target_classes,
        "target_to_idx": target_to_idx,
        "idx_to_target": idx_to_target,
        "classes": list(maps["classes"]),
        "class_to_idx": dict(maps["class_to_idx"]),
        "idx_to_class": {int(k): str(v) for k, v in maps["idx_to_class"].items()},
        "subclasses": list(maps["subclasses"]),
        "subclass_to_idx": dict(maps["subclass_to_idx"]),
        "idx_to_subclass": {int(k): str(v) for k, v in maps["idx_to_subclass"].items()},
        "num_train": int(len(train_df)),
        "num_val": int(len(val_df)),
        "num_test": int(len(test_df)),
        "split_counts": split_counts,
    }

    ds_features: str | Sequence[str] = features if isinstance(features, str) else active_features
    train_ds = InMemoryAudioDataset(
        train_df, ds_features, metadata, norm_stats, label_level, standardize, add_channel_dim
    )
    test_ds = InMemoryAudioDataset(
        test_df, ds_features, metadata, norm_stats, label_level, standardize, add_channel_dim
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    val_loader: DataLoader | None = None
    if len(val_df) > 0:
        val_ds = InMemoryAudioDataset(
            val_df, ds_features, metadata, norm_stats, label_level, standardize, add_channel_dim
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        )

    return (
        train_df,
        val_df,
        test_df,
        split_counts,
        train_loader,
        val_loader,
        test_loader,
        metadata,
    )


def save_datasets(
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        split_counts,
        dataset_name:str,
        path: str | Path = r"artifacts/datasets/",
        train_loader: DataLoader | None = None,
        val_loader: DataLoader | None = None,
        test_loader: DataLoader | None = None,
        metadata: dict | None = None,
    ):
    now = datetime.datetime.now()
    time_str = now.strftime("%H-%M-%S")
    name = f"{dataset_name}_{time_str}_datasets.pkl"
    cache_path = Path(path) / name
    print("Started saving datasets at location: ", cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "split_counts": split_counts,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "test_loader": test_loader,
            "metadata": metadata,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Cached datasets saved with name: ", name)
    return name


def load_datasets(dataset_name, path: str | Path = r"artifacts/datasets/"):
    dataset_path = Path(path) / dataset_name if not Path(dataset_name).is_file() else Path(dataset_name)
    print("Started loading datasets at location: ", dataset_path)
    with open(dataset_path, "rb") as f:
        dataset = pickle.load(f)
    print("Dataset loaded")
    return dataset


def _build_label_maps(df: pd.DataFrame) -> dict:
    classes = sorted(df["class_name"].unique().tolist())
    subclasses = sorted(df["subclass_name"].unique().tolist())
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    subclass_to_idx = {sub: idx for idx, sub in enumerate(subclasses)}
    return {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": {idx: cls for cls, idx in class_to_idx.items()},
        "subclasses": subclasses,
        "subclass_to_idx": subclass_to_idx,
        "idx_to_subclass": {idx: sub for sub, idx in subclass_to_idx.items()},
    }


def get_label_mapping(
    metadata: dict,
    label_level: str = "target",
) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Extracts ``(labels, label_to_idx, idx_to_label)`` from dataset metadata."""
    if label_level == "target":
        labels = list(metadata["target_classes"])
        label_to_idx = {str(k): int(v) for k, v in metadata["target_to_idx"].items()}
        idx_to_label = {int(k): str(v) for k, v in metadata["idx_to_target"].items()}
    elif label_level == "class":
        labels = list(metadata["classes"])
        label_to_idx = {str(k): int(v) for k, v in metadata["class_to_idx"].items()}
        idx_to_label = {int(k): str(v) for k, v in metadata["idx_to_class"].items()}
    elif label_level == "subclass":
        labels = list(metadata["subclasses"])
        label_to_idx = {str(k): int(v) for k, v in metadata["subclass_to_idx"].items()}
        idx_to_label = {int(k): str(v) for k, v in metadata["idx_to_subclass"].items()}
    else:
        raise ValueError(f"label_level must be 'target', 'class', or 'subclass', got '{label_level}'.")
    return labels, label_to_idx, idx_to_label



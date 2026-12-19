"""
Dataset builder for vehicle sound classification.

Filters a feature DataFrame (from ``main.py``) by configurable class/subclass
target labels, splits each subclass into locally stored ``train`` / ``val`` /
``test`` splits (default 80/10/10), saves train-only normalization statistics,
and provides disk-backed PyTorch Dataset / DataLoader utilities.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import stat
import sys
import time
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
from PIL import Image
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
    print("Cached df shaved")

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
    print("Started shaving datasets at location: ", cache_path)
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
    print("Cached datasets shaved with name: ", name)
    return name


def load_datasets(dataset_name, path: str | Path = r"artifacts/datasets/"):
    dataset_path = Path(path) / dataset_name if not Path(dataset_name).is_file() else Path(dataset_name)
    print("Started loading datasets at location: ", dataset_path)
    with open(dataset_path, "rb") as f:
        dataset = pickle.load(f)
    print("Dataset loaded")
    return dataset


def _is_missing_value(val: object) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    return False


def _validate_features(df: pd.DataFrame, features: Sequence[str]) -> None:
    missing: list[str] = []
    for feat in features:
        if is_image_feature(feat):
            base_feat = vsfe.base_feature_name(feat)
            has_col = feat in df.columns
            has_base = base_feat in df.columns
            if not has_col and not has_base:
                missing.append(feat)
                continue
            if has_col:
                non_missing = None
                for val in df[feat]:
                    if not _is_missing_value(val):
                        non_missing = val
                        break
                if non_missing is None and not has_base:
                    raise ValueError(
                        f"Image feature column '{feat}' contains only missing values and "
                        f"base feature '{base_feat}' is not present in DataFrame."
                    )
            continue
        if feat not in df.columns:
            missing.append(feat)
            continue

    if missing:
        raise ValueError(
            f"DataFrame is missing feature column(s): {missing}. Available columns: {list(df.columns)}"
        )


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


def _match_selector(df: pd.DataFrame, selector: str) -> tuple[pd.Series, bool]:
    sel = selector.strip()
    if not sel:
        raise ValueError("Target label selector must be a non-empty string.")
    if sel.endswith(":*"):
        cls_name = sel[:-2].strip()
        if not cls_name:
            raise ValueError(f"Invalid wildcard selector: '{selector}'.")
        return df["class_name"] == cls_name, True
    if ":" in sel:
        return df["subclass_name"] == sel, False
    return df["class_name"] == sel, False


def resolve_target_labels(
    df: pd.DataFrame,
    label_level: str = "subclass",
    target_labels: Sequence[str] | Mapping[str, Sequence[str]] | None = DEFAULT_TARGET_LABELS,
) -> tuple[pd.DataFrame, dict]:
    """Filters ``df`` using on-the-fly class/subclass selectors and adds target label columns."""
    if label_level not in ("subclass", "class"):
        raise ValueError(f"label_level must be 'subclass' or 'class', got '{label_level}'.")
    required = {"class_name", "subclass_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame is missing required label column(s): {sorted(missing)}")
    if len(df) == 0:
        raise ValueError("Cannot resolve target labels on an empty DataFrame.")

    work = df.reset_index(drop=True).copy()

    if target_labels is None:
        col = "class_name" if label_level == "class" else "subclass_name"
        work["target_label"] = work[col].astype(str)
        filtered = work
        spec: list[str] | dict[str, list[str]] | None = None
    elif isinstance(target_labels, Mapping):
        if not target_labels:
            raise ValueError("target_labels mapping must not be empty.")
        assigned = pd.Series(index=work.index, dtype=object)
        spec = {}
        for new_label, raw_selectors in target_labels.items():
            selectors = (raw_selectors,) if isinstance(raw_selectors, str) else tuple(raw_selectors)
            if not selectors:
                raise ValueError(f"Target label '{new_label}' has an empty selector list.")
            spec[str(new_label)] = list(selectors)
            group_mask = pd.Series(False, index=work.index)
            for sel in selectors:
                mask, _ = _match_selector(work, sel)
                if not mask.any():
                    raise ValueError(f"Target label selector '{sel}' (for '{new_label}') matched 0 rows.")
                group_mask |= mask
            conflict = group_mask & assigned.notna() & (assigned != str(new_label))
            if conflict.any():
                raise ValueError(
                    f"Target label '{new_label}' overlaps with another label on {int(conflict.sum())} row(s)."
                )
            assigned.loc[group_mask] = str(new_label)

        keep_mask = assigned.notna()
        filtered = work.loc[keep_mask].copy()
        filtered["target_label"] = assigned.loc[keep_mask].astype(str)
    else:
        selectors = (target_labels,) if isinstance(target_labels, str) else tuple(target_labels)
        if not selectors:
            raise ValueError("target_labels sequence must not be empty.")
        assigned = pd.Series(index=work.index, dtype=object)
        spec = list(selectors)
        for sel in selectors:
            mask, expand = _match_selector(work, sel)
            if not mask.any():
                raise ValueError(f"Target label selector '{sel}' matched 0 rows.")
            new_values = work.loc[mask, "subclass_name"].astype(str) if expand else str(sel.strip())
            existing = assigned.loc[mask]
            already_set = existing.notna()
            if already_set.any():
                if expand:
                    conflict = existing[already_set] != new_values[already_set]
                else:
                    conflict = existing[already_set] != new_values
                if conflict.any():
                    raise ValueError(
                        f"Target label selector '{sel}' conflicts with an earlier selector on "
                        f"{int(conflict.sum())} row(s)."
                    )
            assigned.loc[mask] = new_values

        keep_mask = assigned.notna()
        filtered = work.loc[keep_mask].copy()
        filtered["target_label"] = assigned.loc[keep_mask].astype(str)

    if len(filtered) == 0:
        raise ValueError("No rows remained after applying target_labels filter.")

    target_classes = sorted(filtered["target_label"].unique().tolist())
    target_to_idx = {lbl: idx for idx, lbl in enumerate(target_classes)}
    idx_to_target = {idx: lbl for lbl, idx in target_to_idx.items()}
    filtered["target_idx"] = filtered["target_label"].map(target_to_idx).astype(np.int64)

    target_info = {
        "label_level": label_level,
        "target_labels_spec": spec,
        "target_classes": target_classes,
        "target_to_idx": target_to_idx,
        "idx_to_target": idx_to_target,
    }
    return filtered, target_info


def _norm_axes(ndim: int, feat: str = "") -> tuple[int, ...] | None:
    if ndim == 4:
        return (0, 2, 3)
    if ndim == 3:
        return (0, 2)
    if ndim == 2:
        return None if feat == "waveform" else (0,)
    return None


class _RunningNormStats:
    """Streaming exact mean/std accumulator (Chan's parallel algorithm) in float64."""

    def __init__(self, ndim: int, feat: str = "") -> None:
        self.axes = _norm_axes(ndim, feat=feat)
        self.count: int = 0
        self.mean: np.ndarray | None = None
        self.m2: np.ndarray | None = None

    def update(self, chunk: np.ndarray) -> None:
        if chunk.shape[0] == 0:
            return
        x = np.array(chunk, dtype=np.float64, copy=True)
        if self.axes is None:
            n_b = int(x.size)
        else:
            n_b = 1
            for ax in self.axes:
                n_b *= int(x.shape[ax])
        if n_b == 0:
            return

        chunk_mean = x.mean(axis=self.axes, keepdims=True)
        x -= chunk_mean
        x *= x
        chunk_m2 = x.sum(axis=self.axes, keepdims=True)

        if self.count == 0 or self.mean is None or self.m2 is None:
            self.count = n_b
            self.mean = chunk_mean
            self.m2 = chunk_m2
        else:
            new_count = self.count + n_b
            delta = chunk_mean - self.mean
            self.mean = self.mean + delta * (n_b / new_count)
            self.m2 = self.m2 + chunk_m2 + (delta * delta) * (self.count * n_b / new_count)
            self.count = new_count

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0 or self.mean is None or self.m2 is None:
            raise ValueError("Cannot compute normalization stats on an empty array.")
        variance = np.maximum(self.m2 / self.count, 0.0)
        std = np.sqrt(variance)
        std = np.where(std < 1e-8, 1.0, std)
        return self.mean.astype(np.float32), std.astype(np.float32)


def _resize_uint8_if_needed(arr: np.ndarray, image_size: tuple[int, int] | None) -> np.ndarray:
    if image_size is None or arr.ndim != 2:
        return arr
    target_h, target_w = int(image_size[0]), int(image_size[1])
    if arr.shape == (target_h, target_w):
        return arr
    pil_img = Image.fromarray(arr, mode="L").resize(
        (target_w, target_h), resample=vsfe._get_resampling_filter()
    )
    return np.asarray(pil_img, dtype=np.uint8)


def _load_image_item(
    raw_val: object,
    base_val: object,
    feat: str,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, str]:
    if isinstance(raw_val, (str, Path)) and str(raw_val).strip():
        p = Path(raw_val)
        if p.is_file():
            return vsfe.load_image_array(p, image_size=image_size, grayscale=True), "png"
        if base_val is not None and not _is_missing_value(base_val):
            return vsfe.feature_to_image_array(base_val, feat, image_size=image_size), "array"
        raise FileNotFoundError(f"Image file not found for feature '{feat}': '{p}'")

    if isinstance(raw_val, np.ndarray):
        if raw_val.dtype == np.uint8:
            return _resize_uint8_if_needed(raw_val, image_size), "array"
        if np.issubdtype(raw_val.dtype, np.number):
            return np.asarray(raw_val, dtype=np.float32), "array"
        raise TypeError(f"Image feature '{feat}' has non-numeric array dtype '{raw_val.dtype}'.")

    if _is_missing_value(raw_val) and base_val is not None and not _is_missing_value(base_val):
        return vsfe.feature_to_image_array(base_val, feat, image_size=image_size), "array"

    raise ValueError(
        f"Feature '{feat}' is missing image data and has no fallback base numeric feature "
        f"'{vsfe.base_feature_name(feat)}'."
    )


def _save_image_feature_split(
    split_df: pd.DataFrame,
    out_file: Path,
    feat: str,
    compute_stats: bool,
    expected_shape: list[int] | None,
    expected_dtype: str | None,
    image_size: tuple[int, int],
    chunk_bytes: int = 64 * 1024 * 1024,
) -> tuple[list[int], tuple[np.ndarray, np.ndarray] | None, str, str]:
    n_samples = len(split_df)
    if n_samples == 0:
        shape = expected_shape if expected_shape is not None else [int(image_size[0]), int(image_size[1])]
        dtype = np.dtype(expected_dtype or "uint8")
        np.save(out_file, np.empty((0, *shape), dtype=dtype))
        return list(shape), None, str(dtype.name), "empty"

    base_feat = vsfe.base_feature_name(feat)
    raw_values = split_df[feat].to_numpy(dtype=object) if feat in split_df.columns else None
    base_values = split_df[base_feat].to_numpy(dtype=object) if base_feat in split_df.columns else None

    first_raw = raw_values[0] if raw_values is not None else None
    first_base = base_values[0] if base_values is not None else None
    first_arr, first_source = _load_image_item(first_raw, first_base, feat, image_size)

    out_dtype = np.dtype(np.uint8) if first_arr.dtype == np.uint8 else np.dtype(np.float32)
    if expected_dtype is not None and np.dtype(expected_dtype) != out_dtype:
        out_dtype = np.dtype(expected_dtype)

    sample_shape = list(first_arr.shape)
    if expected_shape is not None and sample_shape != expected_shape:
        raise ValueError(
            f"Feature '{feat}' shape mismatch: expected {expected_shape}, got {sample_shape}."
        )

    sample_elems = int(np.prod(sample_shape)) if sample_shape else 1
    sample_nbytes = max(1, sample_elems * 4)
    chunk_size = max(1, min(n_samples, 512, max(1, chunk_bytes // sample_nbytes)))

    stats_acc = _RunningNormStats(1 + len(sample_shape), feat=feat) if compute_stats else None
    header = {
        "descr": np.lib.format.dtype_to_descr(out_dtype),
        "fortran_order": False,
        "shape": (n_samples, *sample_shape),
    }
    sources_seen: set[str] = {first_source}

    try:
        with open(out_file, "wb") as f:
            np.lib.format.write_array_header_2_0(f, header)
            for start in range(0, n_samples, chunk_size):
                end = min(start + chunk_size, n_samples)
                chunk_items: list[np.ndarray] = []
                for idx in range(start, end):
                    if idx == 0:
                        item_arr, item_src = first_arr, first_source
                    else:
                        rv = raw_values[idx] if raw_values is not None else None
                        bv = base_values[idx] if base_values is not None else None
                        item_arr, item_src = _load_image_item(rv, bv, feat, image_size)
                    sources_seen.add(item_src)
                    if list(item_arr.shape) != sample_shape:
                        raise ValueError(
                            f"Feature '{feat}' has inconsistent image shapes: "
                            f"expected {sample_shape}, got {list(item_arr.shape)}."
                        )
                    chunk_items.append(item_arr)

                chunk = np.ascontiguousarray(np.stack(chunk_items, axis=0), dtype=out_dtype)
                chunk.tofile(f)
                if stats_acc is not None:
                    stats_chunk = chunk.astype(np.float32) / 255.0 if out_dtype == np.uint8 else chunk
                    stats_acc.update(stats_chunk)
    except Exception:
        if out_file.exists():
            out_file.unlink()
        raise

    source_label = "png" if sources_seen == {"png"} else ("array" if sources_seen == {"array"} else "mixed")
    norm_pair = stats_acc.finalize() if stats_acc is not None else None
    return sample_shape, norm_pair, str(out_dtype.name), source_label


def _save_split(
    split_df: pd.DataFrame,
    split_dir: Path,
    features: Sequence[str],
    compute_stats: bool = False,
    expected_shapes: dict[str, list[int]] | None = None,
    expected_dtypes: dict[str, str] | None = None,
    image_size: tuple[int, int] = vsfe.DEFAULT_IMAGE_SIZE,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> tuple[
    dict[str, list[int]],
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, str],
    dict[str, str],
]:
    split_dir.mkdir(parents=True, exist_ok=True)

    np.save(split_dir / "class_labels.npy", split_df["class_idx"].to_numpy(dtype=np.int64))
    np.save(split_dir / "subclass_labels.npy", split_df["subclass_idx"].to_numpy(dtype=np.int64))
    np.save(split_dir / "target_labels.npy", split_df["target_idx"].to_numpy(dtype=np.int64))

    manifest_cols = [
        c
        for c in (
            "path",
            "class_name",
            "class_idx",
            "subclass_name",
            "subclass_idx",
            "target_label",
            "target_idx",
            "sr",
        )
        if c in split_df.columns
    ]
    manifest_df = split_df[manifest_cols].copy()
    for feat in features:
        if is_image_feature(feat) and feat in split_df.columns:
            has_path = any(isinstance(v, (str, Path)) for v in split_df[feat])
            if has_path:
                manifest_df[f"{feat}_path"] = [
                    str(v) if isinstance(v, (str, Path)) else None for v in split_df[feat]
                ]
    manifest_df.to_csv(split_dir / "manifest.csv", index=False)

    feature_shapes: dict[str, list[int]] = {}
    norm_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    feature_dtypes: dict[str, str] = {}
    image_sources: dict[str, str] = {}
    float32_dtype = np.dtype(np.float32)

    for feat in features:
        out_file = split_dir / f"{feat}.npy"
        if is_image_feature(feat):
            shape, stats_pair, dtype_name, src_label = _save_image_feature_split(
                split_df=split_df,
                out_file=out_file,
                feat=feat,
                compute_stats=compute_stats,
                expected_shape=expected_shapes[feat] if expected_shapes else None,
                expected_dtype=expected_dtypes[feat] if expected_dtypes else None,
                image_size=image_size,
                chunk_bytes=chunk_bytes,
            )
            feature_shapes[feat] = shape
            feature_dtypes[feat] = dtype_name
            image_sources[feat] = src_label
            if stats_pair is not None:
                norm_stats[feat] = stats_pair
            continue

        n_samples = len(split_df)
        if n_samples == 0:
            shape = expected_shapes[feat] if expected_shapes else []
            np.save(out_file, np.empty((0, *shape), dtype=float32_dtype))
            feature_shapes[feat] = list(shape)
            feature_dtypes[feat] = "float32"
            continue

        values = split_df[feat].to_numpy(dtype=object)
        first = np.asarray(values[0])
        if not np.issubdtype(first.dtype, np.number):
            raise TypeError(f"Feature '{feat}' has non-numeric dtype '{first.dtype}'.")

        sample_shape = list(first.shape)
        if expected_shapes and sample_shape != expected_shapes[feat]:
            raise ValueError(
                f"Feature '{feat}' shape mismatch: expected {expected_shapes[feat]}, got {sample_shape}."
            )

        sample_elems = int(np.prod(sample_shape)) if sample_shape else 1
        sample_nbytes = max(1, sample_elems * float32_dtype.itemsize)
        chunk_size = max(1, min(n_samples, 4096, max(1, chunk_bytes // sample_nbytes)))

        stats_acc = _RunningNormStats(1 + len(sample_shape), feat=feat) if compute_stats else None
        header = {
            "descr": np.lib.format.dtype_to_descr(float32_dtype),
            "fortran_order": False,
            "shape": (n_samples, *sample_shape),
        }

        try:
            with open(out_file, "wb") as f:
                np.lib.format.write_array_header_2_0(f, header)
                for start in range(0, n_samples, chunk_size):
                    end = min(start + chunk_size, n_samples)
                    chunk = np.ascontiguousarray(
                        np.stack([np.asarray(v) for v in values[start:end]], axis=0),
                        dtype=float32_dtype,
                    )
                    chunk.tofile(f)
                    if stats_acc is not None:
                        stats_acc.update(chunk)
        except Exception:
            if out_file.exists():
                out_file.unlink()
            raise

        feature_shapes[feat] = sample_shape
        feature_dtypes[feat] = "float32"
        if stats_acc is not None:
            norm_stats[feat] = stats_acc.finalize()

    return feature_shapes, norm_stats, feature_dtypes, image_sources


def _compute_target_split_counts(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_classes: Sequence[str],
) -> dict[str, dict[str, int]]:
    tr_counts = train_df["target_label"].value_counts().to_dict()
    va_counts = val_df["target_label"].value_counts().to_dict()
    te_counts = test_df["target_label"].value_counts().to_dict()
    result: dict[str, dict[str, int]] = {}
    for cls in target_classes:
        tr = int(tr_counts.get(cls, 0))
        va = int(va_counts.get(cls, 0))
        te = int(te_counts.get(cls, 0))
        result[cls] = {"total": tr + va + te, "train": tr, "val": va, "test": te}
    return result


def _safe_rmtree(path: Path | str, retries: int = 5, delay: float = 0.2) -> None:
    p = Path(path)
    if not p.exists():
        return

    def _remove_readonly(func, fpath, _excinfo):
        try:
            os.chmod(fpath, stat.S_IWRITE)
            func(fpath)
        except Exception:
            pass

    for _ in range(retries):
        try:
            shutil.rmtree(p, onexc=_remove_readonly)
            return
        except Exception:
            time.sleep(delay)
    shutil.rmtree(p, onexc=_remove_readonly)


def build_dataset(
    df: pd.DataFrame,
    output_dir: str | Path,
    features: Sequence[str] = DEFAULT_FEATURES,
    label_maps: dict | None = None,
    label_level: str = "subclass",
    target_labels: Sequence[str] | Mapping[str, Sequence[str]] | None = DEFAULT_TARGET_LABELS,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = random.randrange(1,1000),
    image_size: tuple[int, int] = vsfe.DEFAULT_IMAGE_SIZE,
    overwrite: bool = False,
) -> Path:
    """
    Filters ``df`` according to ``target_labels`` / ``label_level``, splits each
    subclass into ``train`` / ``val`` / ``test`` (default 80/10/10), and saves
    numeric feature arrays, ``*_img`` spectrogram image arrays, waveforms,
    labels, train-only normalization statistics, and metadata under
    ``output_dir``.
    """
    out_path = Path(output_dir)
    metadata_path = out_path / "metadata.json"
    if metadata_path.exists() and not overwrite:
        print(f"Dataset already exists at '{out_path}'. Skipping rebuild (set overwrite=True to rebuild).")
        return out_path

    feat_tuple = tuple(dict.fromkeys(features))
    if not feat_tuple:
        raise ValueError("At least one feature column must be specified.")

    required_label_cols = {"class_name", "subclass_name"}
    missing_label_cols = required_label_cols - set(df.columns)
    if missing_label_cols:
        raise ValueError(f"DataFrame is missing required column(s): {sorted(missing_label_cols)}")

    _validate_features(df, feat_tuple)

    filtered_df, target_info = resolve_target_labels(
        df=df, label_level=label_level, target_labels=target_labels
    )

    if target_labels is None and label_maps is not None:
        maps = label_maps
    else:
        maps = _build_label_maps(filtered_df)

    extra_base_cols = [
        vsfe.base_feature_name(feat)
        for feat in feat_tuple
        if is_image_feature(feat) and vsfe.base_feature_name(feat) in filtered_df.columns
    ]
    keep_cols = list(
        dict.fromkeys(
            c
            for c in (
                "path",
                "class_name",
                "subclass_name",
                "target_label",
                "target_idx",
                "sr",
                *feat_tuple,
                *extra_base_cols,
            )
            if c in filtered_df.columns
        )
    )
    work_df = filtered_df[keep_cols].copy()
    work_df["class_idx"] = work_df["class_name"].map(maps["class_to_idx"]).astype(np.int64)
    work_df["subclass_idx"] = work_df["subclass_name"].map(maps["subclass_to_idx"]).astype(np.int64)

    train_df, val_df, test_df, split_counts = _split_by_subclass_dfs(
        work_df, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )

    if out_path.exists() and overwrite:
        _safe_rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    img_size = (int(image_size[0]), int(image_size[1]))
    feature_shapes, norm_stats, feature_dtypes, image_sources = _save_split(
        train_df,
        out_path / "train",
        feat_tuple,
        compute_stats=True,
        image_size=img_size,
    )
    if val_ratio > 0.0:
        _save_split(
            val_df,
            out_path / "val",
            feat_tuple,
            compute_stats=False,
            expected_shapes=feature_shapes,
            expected_dtypes=feature_dtypes,
            image_size=img_size,
        )
    _save_split(
        test_df,
        out_path / "test",
        feat_tuple,
        compute_stats=False,
        expected_shapes=feature_shapes,
        expected_dtypes=feature_dtypes,
        image_size=img_size,
    )

    stats_payload = {}
    for feat, (mean, std) in norm_stats.items():
        stats_payload[f"{feat}_mean"] = mean
        stats_payload[f"{feat}_std"] = std
    np.savez(out_path / "norm_stats.npz", **stats_payload)

    target_split_counts = _compute_target_split_counts(
        train_df, val_df, test_df, target_info["target_classes"]
    )
    metadata = {
        "output_dir": str(out_path.resolve()),
        "train_ratio": float(train_ratio),
        "val_ratio": float(val_ratio),
        "test_ratio": round(1.0 - float(train_ratio) - float(val_ratio), 6),
        "seed": int(seed),
        "features": list(feat_tuple),
        "feature_shapes": feature_shapes,
        "feature_dtypes": feature_dtypes,
        "image_features": [f for f in feat_tuple if is_image_feature(f)],
        "image_size": [img_size[0], img_size[1]],
        "image_sources": image_sources,
        "num_train": int(len(train_df)),
        "num_val": int(len(val_df)),
        "num_test": int(len(test_df)),
        "num_total": int(len(train_df) + len(val_df) + len(test_df)),
        "has_val": bool(val_ratio > 0.0 and len(val_df) > 0),
        "label_level": target_info["label_level"],
        "target_labels_spec": target_info["target_labels_spec"],
        "target_classes": target_info["target_classes"],
        "target_to_idx": target_info["target_to_idx"],
        "idx_to_target": {str(k): v for k, v in target_info["idx_to_target"].items()},
        "classes": maps["classes"],
        "class_to_idx": maps["class_to_idx"],
        "idx_to_class": {str(k): v for k, v in maps["idx_to_class"].items()},
        "subclasses": maps["subclasses"],
        "subclass_to_idx": maps["subclass_to_idx"],
        "idx_to_subclass": {str(k): v for k, v in maps["idx_to_subclass"].items()},
        "target_split_counts": target_split_counts,
        "subclass_split_counts": split_counts,
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Saved dataset to '{out_path}' "
        f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)}, "
        f"targets={target_info['target_classes']}, features={list(feat_tuple)})."
    )
    return out_path

class SavedAudioDataset(Dataset):
    """Disk-backed PyTorch Dataset for locally saved ``train``, ``val``, or ``test`` splits."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str = "train",
        features: str | Sequence[str] = "log_mel",
        label_level: str = "target",
        standardize: bool = True,
        add_channel_dim: bool = True,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")
        if label_level not in ("target", "class", "subclass"):
            raise ValueError(
                f"label_level must be 'target', 'class', or 'subclass', got '{label_level}'"
            )

        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.split_dir = self.dataset_dir / split
        if not self.split_dir.exists():
            raise FileNotFoundError(
                f"Split '{split}' directory does not exist in '{self.dataset_dir}'."
            )

        self.label_level = label_level
        self.standardize = standardize
        self.add_channel_dim = add_channel_dim

        with open(self.dataset_dir / "metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.single_feature = isinstance(features, str)
        self.features = (features,) if self.single_feature else tuple(features)
        if not self.features:
            raise ValueError("features must not be empty.")

        missing = [f for f in self.features if f not in self.metadata["features"]]
        if missing:
            raise ValueError(
                f"Feature(s) {missing} not in saved dataset (available: {self.metadata['features']})."
            )

        self.norm_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if standardize:
            with np.load(self.dataset_dir / "norm_stats.npz") as stats:
                for feat in self.features:
                    self.norm_stats[feat] = (
                        stats[f"{feat}_mean"].astype(np.float32),
                        stats[f"{feat}_std"].astype(np.float32),
                    )

        label_file_map = {
            "target": "target_labels.npy",
            "class": "class_labels.npy",
            "subclass": "subclass_labels.npy",
        }
        label_path = self.split_dir / label_file_map[label_level]
        if not label_path.exists() and label_level == "target":
            label_path = self.split_dir / "subclass_labels.npy"
        self.labels = np.load(label_path)

        self.arrays = {
            feat: np.load(self.split_dir / f"{feat}.npy", mmap_mode="r")
            for feat in self.features
        }

    def close(self) -> None:
        """Closes underlying memory-mapped file handles (useful on Windows)."""
        for arr in self.arrays.values():
            mmap_obj = getattr(arr, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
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


def get_dataloaders(
    dataset_dir: str | Path,
    features: str | Sequence[str] = "log_mel",
    label_level: str = "target",
    batch_size: int = 32,
    standardize: bool = True,
    add_channel_dim: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader | None, DataLoader, dict]:
    """Loads saved ``train``, optional ``val``, and ``test`` splits as PyTorch DataLoaders."""
    ds_path = Path(dataset_dir)
    train_ds = SavedAudioDataset(
        ds_path, "train", features, label_level, standardize, add_channel_dim
    )
    test_ds = SavedAudioDataset(
        ds_path, "test", features, label_level, standardize, add_channel_dim
    )

    val_loader: DataLoader | None = None
    val_dir = ds_path / "val"
    if val_dir.exists() and train_ds.metadata.get("num_val", 0) > 0:
        val_ds = SavedAudioDataset(
            ds_path, "val", features, label_level, standardize, add_channel_dim
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, train_ds.metadata

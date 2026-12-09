import gc
import importlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import dataset_buider
import multi_modal
import numpy as np
import pandas as pd
import vehicle_sound_feature_extraction as vsfe

cnn_2d = importlib.import_module("2d_cnn")

DEFAULT_DATASET_FEATURES: tuple[str, ...] = (
    "log_mel",
    "mfcc",
    "cqt",
    "zrc",
    "log_mel_img",
    "mfcc_img",
    "cqt_img",
    "zrc_img",
    "waveform",
    "fourier_peak_freq",
    "fourier_centroid",
    "fourier_rolloff",
)

def _extract_fourier_scalars(df: pd.DataFrame) -> pd.DataFrame:
    """Computes scalar Fourier metrics without storing full FFT arrays in RAM."""
    peak_freqs: list[float] = []
    centroids: list[float] = []
    rolloffs: list[float] = []
    for row in df.itertuples():
        res = vsfe.fourier_frequency_analysis(
            waveform=getattr(row, "waveform"),
            sr=int(getattr(row, "sr", 48000)),
        )
        peak_freqs.append(float(res["peak_frequency_hz"]))
        centroids.append(float(res["spectral_centroid_hz"]))
        rolloffs.append(float(res["spectral_rolloff_hz"]))

    df["fourier_peak_freq"] = np.asarray(peak_freqs, dtype=np.float32)
    df["fourier_centroid"] = np.asarray(centroids, dtype=np.float32)
    df["fourier_rolloff"] = np.asarray(rolloffs, dtype=np.float32)
    return df


def _has_saved_dataset(
    dataset_dir: Path,
    required_features: Sequence[str] | None = None,
) -> bool:
    """Returns True only if a complete saved dataset exists at ``dataset_dir``."""
    metadata_path = dataset_dir / "metadata.json"
    norm_stats_path = dataset_dir / "norm_stats.npz"
    if not (
        metadata_path.is_file()
        and norm_stats_path.is_file()
        and (dataset_dir / "train").is_dir()
        and (dataset_dir / "test").is_dir()
    ):
        return False

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    features = metadata.get("features")
    if not features:
        return False

    saved_feature_set = set(features)
    if required_features is not None and not set(required_features).issubset(saved_feature_set):
        return False

    required_splits = ["train", "test"]
    if metadata.get("has_val"):
        required_splits.append("val")

    for split in required_splits:
        split_dir = dataset_dir / split
        if not split_dir.is_dir():
            return False
        for feat in features:
            if not (split_dir / f"{feat}.npy").is_file():
                return False

    return True


def _load_sample_df_from_saved_dataset(
    dataset_dir: Path,
    feature_name: str | Sequence[str],
    max_samples: int = 20,
    split: str = "test",
) -> pd.DataFrame:
    """Loads up to ``max_samples`` rows and precomputed feature(s) from a saved split."""
    split_dir = dataset_dir / split
    manifest_path = split_dir / "manifest.csv"
    feat_names = (feature_name,) if isinstance(feature_name, str) else tuple(dict.fromkeys(feature_name))

    loaded_features: dict[str, list[np.ndarray]] = {}
    n_samples: int | None = None

    for feat in feat_names:
        feat_path = split_dir / f"{feat}.npy"
        if not feat_path.is_file():
            continue
        arr = np.load(feat_path, mmap_mode="r")
        try:
            n = min(max_samples, len(arr))
            n_samples = n if n_samples is None else min(n_samples, n)
            loaded_features[feat] = [np.array(arr[i], copy=True) for i in range(n_samples)]
        finally:
            mmap_obj = getattr(arr, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()

    if loaded_features and n_samples is not None:
        if manifest_path.is_file():
            sample_df = pd.read_csv(manifest_path).iloc[:n_samples].copy().reset_index(drop=True)
        else:
            sample_df = pd.DataFrame(index=range(n_samples))
        for feat, samples in loaded_features.items():
            sample_df[feat] = samples[:n_samples]
        return sample_df

    if manifest_path.is_file():
        return pd.read_csv(manifest_path).iloc[:max_samples].copy().reset_index(drop=True)

    raise FileNotFoundError(
        f"Neither feature .npy file(s) {list(feat_names)} nor '{manifest_path}' exist in saved dataset '{dataset_dir}'."
    )


def _print_predictions(predictions: dict | list[dict]) -> None:
    items = [predictions] if isinstance(predictions, dict) else predictions
    print(f"\nSample Predictions ({len(items)} clip(s)):")
    for item in items:
        source = item.get("path", f"row={item.get('row_index')}")
        true_lbl = item.get("true_subclass") or item.get("true_class")
        top_str = ", ".join(f"{t['label']} ({t['probability'] * 100:.1f}%)" for t in item["top_k"])
        status = "CONFIDENT" if item["is_confident"] else "LOW_CONF"
        prefix = f"[true={true_lbl}] " if true_lbl else ""
        print(f"  {prefix}{source} -> {item['predicted_label']} [{status}] | top-k: {top_str}")


def main(
    load_images: bool = False,
    create_images: bool = False,
    play_samples: bool = False,
    train_model: bool = True,
    evaluate_model: bool = True,
    predict_samples: bool = False,
    data_dir: str | Path = r"D:\a.b.c",
    dataset_output_dir: str | Path = r"artifacts\datasets\a.b.c_train_ice_bus_80_10_10",
    model_output_dir: str | Path = r"artifacts\models\2d_cnn_log_mel",
    label_level: str = "subclass",
    target_labels: Sequence[str] | Mapping[str, Sequence[str]] | None = dataset_buider.DEFAULT_TARGET_LABELS,
    dataset_features: Sequence[str] = DEFAULT_DATASET_FEATURES,
    image_size: tuple[int, int] = vsfe.DEFAULT_IMAGE_SIZE,
    cnn_config: object | None = None,
    predict_wav_paths: str | Path | Sequence[str | Path] | None = None,
    overwrite_dataset: bool = False,
    overwrite_model: bool = False,
) -> dict:

    dataset_path = Path(dataset_output_dir)
    checkpoint_path = Path(model_output_dir) / "best_model.pt"
    cfg = cnn_config if cnn_config is not None else cnn_2d.CNN2DConfig(feature="log_mel")

    has_saved_model = checkpoint_path.is_file()
    need_train_dataset = train_model and (overwrite_model or not has_saved_model)
    need_dataset_for_pipeline = (
        need_train_dataset
        or evaluate_model
        or (predict_samples and predict_wav_paths is None)
    )
    features_to_build = (
        tuple(dict.fromkeys((*dataset_features, cfg.feature)))
        if need_dataset_for_pipeline
        else tuple(dict.fromkeys(dataset_features))
    )

    has_saved_dataset = _has_saved_dataset(dataset_path, required_features=features_to_build)
    need_build_dataset = overwrite_dataset or (need_dataset_for_pipeline and not has_saved_dataset)
    need_features = need_build_dataset or create_images
    need_wavs = need_features or play_samples or (load_images and not has_saved_dataset)

    df = None
    label_maps = None

    if need_wavs:
        df, label_maps = vsfe.load_wav_files(str(data_dir))
        vsfe.analyse_classes_and_sample_count(df, label_maps)
        if (
            need_build_dataset
            and target_labels is not None
            and not play_samples
        ):
            df, _ = dataset_buider.resolve_target_labels(
                df=df,
                label_level=label_level,
                target_labels=target_labels,
            )
            gc.collect()

    if need_features:
        needed_feature_set = set(features_to_build) if need_build_dataset else set()
        if create_images:
            requested_img_feats = [f for f in features_to_build if vsfe.is_image_feature(f)]
            needed_feature_set.update(
                requested_img_feats if requested_img_feats else ("cqt_img", "mfcc_img", "log_mel_img", "zrc_img")
            )

        if {"cqt", "cqt_img"} & needed_feature_set:
            df = vsfe.compute_cqt_batch(df)
        if {"mfcc", "mfcc_img"} & needed_feature_set:
            df = vsfe.mfcc_batch(df)
        if {"stft", "stft_img"} & needed_feature_set:
            df = vsfe.stft_mag_batch(df)
        if {"log_mel", "log_mel_img"} & needed_feature_set:
            df = vsfe.log_mel_batch(df)
        if {"zrc", "zrc_img"} & needed_feature_set:
            df = vsfe.zrc_batch(df)
        if {"fourier_peak_freq", "fourier_centroid", "fourier_rolloff"} & needed_feature_set:
            df = _extract_fourier_scalars(df)

        if not play_samples and "waveform" not in needed_feature_set and "waveform" in df.columns:
            df = df.drop(columns=["waveform"])
            gc.collect()

    img_feats_to_handle = [f for f in features_to_build if vsfe.is_image_feature(f)]

    if create_images and df is not None:
        df = vsfe.create_classification_images(
            df,
            label_maps,
            compute_img=True,
            pass_updated_df=True,
            save_img=True,
            save_location=str(data_dir),
            cmap_type="gray",
            image_type=img_feats_to_handle if img_feats_to_handle else "all",
        )
    elif load_images and df is not None:
        df = vsfe.load_classification_images(
            df,
            str(data_dir),
            image_type=img_feats_to_handle if img_feats_to_handle else "all",
        )

    if need_build_dataset:
        dataset_path = dataset_buider.build_dataset(
            df=df,
            output_dir=dataset_output_dir,
            features=features_to_build,
            label_maps=label_maps,
            label_level=label_level,
            target_labels=target_labels,
            train_ratio=0.8,
            val_ratio=0.1,
            seed=42,
            image_size=image_size,
            overwrite=overwrite_dataset or not has_saved_dataset,
        )
        if not play_samples:
            del df
            df = None
            gc.collect()
    elif has_saved_dataset and need_dataset_for_pipeline:
        print(
            f"Saved dataset found at '{dataset_path}'. "
            "Skipping WAV loading and feature extraction (set overwrite_dataset=True to rebuild)."
        )

    model_bundle = None
    eval_metrics = None
    predictions = None

    if train_model:
        model_bundle = cnn_2d.train_model(
            dataset_dir=dataset_path,
            model_dir=model_output_dir,
            config=cfg,
            overwrite=overwrite_model,
        )

    if evaluate_model:
        if model_bundle is None:
            model_bundle = cnn_2d.load_model(checkpoint_path)
        eval_metrics = cnn_2d.evaluate_model(
            checkpoint_or_bundle=model_bundle,
            dataset_dir=dataset_path,
            output_dir=model_output_dir,
        )

    if predict_samples:
        if model_bundle is None:
            model_bundle = cnn_2d.load_model(checkpoint_path)
        if predict_wav_paths is not None:
            predictions = cnn_2d.predict_wav(
                audio_path=predict_wav_paths,
                checkpoint_or_bundle=model_bundle,
                top_k=3,
            )
        elif df is not None:
            sample_indices = list(range(min(10, len(df))))
            predictions = cnn_2d.predict_from_dataframe(
                df=df,
                checkpoint_or_bundle=model_bundle,
                indices=sample_indices,
                top_k=3,
            )
        else:
            sample_df = _load_sample_df_from_saved_dataset(
                dataset_dir=dataset_path,
                feature_name=model_bundle["feature_name"],
                max_samples=30,
                split="test",
            )
            predictions = cnn_2d.predict_from_dataframe(
                df=sample_df,
                checkpoint_or_bundle=model_bundle,
                top_k=3,
            )
        _print_predictions(predictions)

    if play_samples and df is not None:
        vsfe.play_samples_by_class(df)

    return {
        "dataset_dir": dataset_path,
        "checkpoint_path": checkpoint_path,
        "model_bundle": model_bundle,
        "eval_metrics": eval_metrics,
        "predictions": predictions,
    }


def run_multi_modal(
    load_images: bool = False,
    create_images: bool = False,
    play_samples: bool = False,
    train_model: bool = True,
    evaluate_model: bool = True,
    predict_samples: bool = False,
    data_dir: str | Path = r"D:\a.b.c",
    dataset_output_dir: str | Path = r"artifacts\datasets\a.b.c_all_subclasses_80_10_10",
    model_output_dir: str | Path = r"artifacts\models\multi_modal_all_subclasses",
    label_level: str = "subclass",
    target_labels: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    dataset_features: Sequence[str] = DEFAULT_DATASET_FEATURES,
    image_size: tuple[int, int] = vsfe.DEFAULT_IMAGE_SIZE,
    mm_config: object | None = None,
    predict_wav_paths: str | Path | Sequence[str | Path] | None = None,
    overwrite_dataset: bool = False,
    overwrite_model: bool = False,
) -> dict:
    """
    Runs the Multi-Modal Fusion pipeline across all populated subclasses and all
    extracted audio features, skipping WAV loading and feature extraction when
    a complete cached dataset already exists.
    """
    dataset_path = Path(dataset_output_dir)
    checkpoint_path = Path(model_output_dir) / "best_model.pt"
    cfg = mm_config if mm_config is not None else multi_modal.MultiModalConfig()

    has_saved_model = checkpoint_path.is_file()
    need_train_dataset = train_model and (overwrite_model or not has_saved_model)
    need_dataset_for_pipeline = (
        need_train_dataset
        or evaluate_model
        or (predict_samples and predict_wav_paths is None)
    )
    if need_dataset_for_pipeline and cfg.features is not None:
        features_to_build = tuple(dict.fromkeys((*dataset_features, *cfg.features)))
    else:
        features_to_build = tuple(dict.fromkeys(dataset_features))

    has_saved_dataset = _has_saved_dataset(dataset_path, required_features=features_to_build)
    need_build_dataset = overwrite_dataset or (need_dataset_for_pipeline and not has_saved_dataset)
    need_features = need_build_dataset or create_images
    need_wavs = need_features or play_samples or (load_images and not has_saved_dataset)

    df = None
    label_maps = None

    if need_wavs:
        df, label_maps = vsfe.load_wav_files(str(data_dir))
        vsfe.analyse_classes_and_sample_count(df, label_maps)
        if (
            need_build_dataset
            and target_labels is not None
            and not play_samples
        ):
            df, _ = dataset_buider.resolve_target_labels(
                df=df,
                label_level=label_level,
                target_labels=target_labels,
            )
            gc.collect()

    if need_features:
        needed_feature_set = set(features_to_build) if need_build_dataset else set()
        if create_images:
            requested_img_feats = [f for f in features_to_build if vsfe.is_image_feature(f)]
            needed_feature_set.update(
                requested_img_feats if requested_img_feats else ("cqt_img", "mfcc_img", "log_mel_img", "zrc_img")
            )

        if {"cqt", "cqt_img"} & needed_feature_set:
            df = vsfe.compute_cqt_batch(df)
        if {"mfcc", "mfcc_img"} & needed_feature_set:
            df = vsfe.mfcc_batch(df)
        if {"stft", "stft_img"} & needed_feature_set:
            df = vsfe.stft_mag_batch(df)
        if {"log_mel", "log_mel_img"} & needed_feature_set:
            df = vsfe.log_mel_batch(df)
        if {"zrc", "zrc_img"} & needed_feature_set:
            df = vsfe.zrc_batch(df)
        if {"fourier_peak_freq", "fourier_centroid", "fourier_rolloff"} & needed_feature_set:
            df = _extract_fourier_scalars(df)

        if not play_samples and "waveform" not in needed_feature_set and "waveform" in df.columns:
            df = df.drop(columns=["waveform"])
            gc.collect()

    img_feats_to_handle = [f for f in features_to_build if vsfe.is_image_feature(f)]

    if create_images and df is not None:
        df = vsfe.create_classification_images(
            df,
            label_maps,
            compute_img=True,
            pass_updated_df=True,
            save_img=True,
            save_location=str(data_dir),
            cmap_type="gray",
            image_type=img_feats_to_handle if img_feats_to_handle else "all",
        )
    elif load_images and df is not None:
        df = vsfe.load_classification_images(
            df,
            str(data_dir),
            image_type=img_feats_to_handle if img_feats_to_handle else "all",
        )

    if need_build_dataset:
        dataset_path = dataset_buider.build_dataset(
            df=df,
            output_dir=dataset_output_dir,
            features=features_to_build,
            label_maps=label_maps,
            label_level=label_level,
            target_labels=target_labels,
            train_ratio=0.8,
            val_ratio=0.1,
            seed=28,
            image_size=image_size,
            overwrite=overwrite_dataset or not has_saved_dataset,
        )
        if not play_samples:
            del df
            df = None
            gc.collect()
    elif has_saved_dataset and need_dataset_for_pipeline:
        print(
            f"Saved dataset found at '{dataset_path}'. "
            "Skipping WAV loading and feature extraction (set overwrite_dataset=True to rebuild)."
        )

    model_bundle = None
    eval_metrics = None
    predictions = None

    if train_model:
        model_bundle = multi_modal.train_model(
            dataset_dir=dataset_path,
            model_dir=model_output_dir,
            config=cfg,
            overwrite=overwrite_model,
        )

    if evaluate_model:
        if model_bundle is None:
            model_bundle = multi_modal.load_model(checkpoint_path)
        eval_metrics = multi_modal.evaluate_model(
            checkpoint_or_bundle=model_bundle,
            dataset_dir=dataset_path,
            output_dir=model_output_dir,
        )

    if predict_samples:
        if model_bundle is None:
            model_bundle = multi_modal.load_model(checkpoint_path)
        if predict_wav_paths is not None:
            predictions = multi_modal.predict_wav(
                audio_path=predict_wav_paths,
                checkpoint_or_bundle=model_bundle,
                top_k=3,
            )
        elif df is not None:
            sample_indices = list(range(min(30, len(df))))
            predictions = multi_modal.predict_from_dataframe(
                df=df,
                checkpoint_or_bundle=model_bundle,
                indices=sample_indices,
                top_k=3,
            )
        else:
            sample_df = _load_sample_df_from_saved_dataset(
                dataset_dir=dataset_path,
                feature_name=model_bundle["active_features"],
                max_samples=30,
                split="test",
            )
            predictions = multi_modal.predict_from_dataframe(
                df=sample_df,
                checkpoint_or_bundle=model_bundle,
                top_k=3,
            )
        _print_predictions(predictions)

    if play_samples and df is not None:
        vsfe.play_samples_by_class(df)

    return {
        "dataset_dir": dataset_path,
        "checkpoint_path": checkpoint_path,
        "model_bundle": model_bundle,
        "eval_metrics": eval_metrics,
        "predictions": predictions,
    }


if __name__ == "__main__":
    """
    Dataset naming breakdown:
    a == samples from students found in freesound.org
    b == samples that we have recorded
    c == third-party datasets

    a.b == combination of datasets a and b
    c1 == part 1 of dataset c
    """
    main(
        load_images=False,
        create_images=False,
        play_samples=False,
        train_model=False,
        evaluate_model=True,
        predict_samples=True,
        overwrite_dataset = False,
        overwrite_model = False,
    )
    run_multi_modal(
        load_images=False,
        create_images=False,
        play_samples=False,
        train_model=False,
        evaluate_model=True,
        predict_samples=True,
        overwrite_dataset = False,
        overwrite_model = False,
    )
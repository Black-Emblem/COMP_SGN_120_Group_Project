import gc
import importlib
import json

from soupsieve.css_types import Null

import dataset_buider
import multi_modal
from pathlib import Path
from typing import Any, Mapping, Sequence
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

def two_dimensional_cnn(
    df: pd.DataFrame,
    label_map: Mapping[str, Any] | None = None,
    multi_modal_train_model: bool  = False,
    multi_modal_evaluate_model: bool  = False,
    multi_modal_predict_samples: bool  = False,
    save_multi_modal_weights: bool = False,
    dataset_output_dir: str | Path = r"artifacts\datasets\b1_train_ice_bus_80_10_10",
    model_output_dir: str | Path = r"artifacts\models\b1_2d_cnn_log_mel"
    ):
    cnn_2d = importlib.import_module("2d_cnn")

    cnn_cfg = cnn_2d.CNN2DConfig(
        feature="log_mel",
        label_level="subclass",
        epochs=40,
        batch_size=32,
    )

    # Train model
    cnn_bundle = cnn_2d.train_model(
        dataset_dir=dataset_output_dir,
        model_dir=model_output_dir,
        config=cnn_cfg,
        overwrite=True,
    )

    # Evaluate model
    cnn_eval = cnn_2d.evaluate_model(
        checkpoint_or_bundle=cnn_bundle,
        dataset_dir=dataset_output_dir,
        output_dir=model_output_dir,
    )


def multi_modal(
    df: pd.DataFrame,
    label_map: Mapping[str, Any] | None = None,
    two_dimensional_cnn_train_model: bool  = False,
    two_dimensional_cnn_evaluate_model: bool  = False,
    two_dimensional_cnn_predict_samples: bool  = False,
    save_two_dimensional_modal_weights: bool = False,
    dataset_output_dir: str | Path = r"artifacts\datasets\b1_train_ice_bus_80_10_10",
    model_output_dir: str | Path = r"artifacts\models\multi_modal"
    ):

    mm_cfg = multi_modal.MultiModalConfig(
        features=("log_mel", "mfcc", "cqt", "waveform"),  # Or None to use all available features
        label_level="subclass",
        epochs=40,
        batch_size=32,
    )

    # Train model
    mm_bundle = multi_modal.train_model(
        dataset_dir=dataset_output_dir,
        model_dir=r"artifacts\models\multi_modal",
        config=mm_cfg,
        overwrite=True,
    )

    # Evaluate model
    mm_eval = multi_modal.evaluate_model(
        checkpoint_or_bundle=mm_bundle,
        dataset_dir=dataset_output_dir,
        output_dir=r"artifacts\models\multi_modal",
    )

def main(
    load_df: bool = True,
    compute: bool = False,
    img_feats_to_handle:str = "all",
    save_data: bool = False,
    generate_dataset: bool = False,
    save_generated_dataset: bool = False,
    load_generated_dataset: bool = False,
    multi_modal_train_model: bool  = False,
    multi_modal_evaluate_model: bool  = False,
    multi_modal_predict_samples: bool  = False,
    save_multi_modal_weights: bool = False,
    two_dimensional_cnn_train_model: bool  = False,
    two_dimensional_cnn_evaluate_model: bool  = False,
    two_dimensional_cnn_predict_samples: bool  = False,
    save_two_dimensional_modal_weights: bool = False,
    dataset_name: str = "a.b.c",
    data_dir: str | Path = r"D:/",
    dataset_load_filename:str = "b1_train_ice_bus_80_10_10",
    dataset_output_dir: str | Path = r"artifacts\datasets\b1_train_ice_bus_80_10_10",
    model_output_dir: str | Path = r"artifacts\models\b1_2d_cnn_log_mel",
):
    df, label_map = Null, Null
    if compute == True or save_data == True :
        df, label_map = vsfe.load_wav_files(data_dir + dataset_name)
        df = vsfe.compute_cqt_batch(df)
        df = vsfe.mfcc_batch(df)
        df = vsfe.stft_mag_batch(df)
        df = vsfe.log_mel_batch(df)
        df = vsfe.zrc_batch(df)
        df = vsfe.fourier_frequency_analysis_batch(df)
        df = vsfe.create_classification_images(
            df,
            label_map,
            compute_img=True,
            pass_updated_df=True,
            save_img=True,
            save_location=str(data_dir),
            cmap_type="gray",
            image_type=img_feats_to_handle
        )

        if save_data == True:
            dataset_buider.save_cache(df, label_map, dataset_name)

    if load_df == True:
        df, label_map = dataset_buider.load_cache(dataset_name)

    dataset_buider.analyse_df_and_label_map(df, label_map)

    if generate_dataset == True:
        dataset_buider.split_by_subclass(df)
        train_df, val_df, test_df, split_counts = dataset_buider.split_by_subclass(df)
        if save_generated_dataset == True:
            total_samples, classes, class_counts, class_to_idx, subclasses, subclass_counts, subclass_to_idx, hierarchy, extracted_features, extracted_images, feature_counts = dataset_buider.analyse_df_and_label_map(df, label_map, print_analyses = False)
            dataset_name = dataset_buider.save_datasets(train_df, val_df, test_df, split_counts, label_map, total_samples, classes, class_counts, class_to_idx, subclasses, subclass_counts, subclass_to_idx, hierarchy, extracted_features, extracted_images, feature_counts, dataset_name)

    if load_generated_dataset == True:
        dataset_cache = dataset_buider.load_datasets(dataset_name)
        print (dataset_cache)

    dataset_path = dataset_buider.build_dataset(
        df=df,
        output_dir=dataset_output_dir,  # e.g., r"artifacts\datasets\my_dataset"
        features=[f for f in features_to_build if f in df.columns],
        label_maps=label_map,
        label_level="subclass",  # or "class", "target"
        target_labels=None,  # Set to None to keep all classes, or specify target classes
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
        overwrite=True,  # Rebuild if the directory already exists
    )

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
    load_df = False,
    compute = True,
    img_feats_to_handle = "all",
    save_data = True,
    generate_dataset = True,
    save_generated_dataset= True,
    load_generated_dataset= False,
    multi_modal_train_model = True,
    multi_modal_evaluate_model = True,
    multi_modal_predict_samples = True,
    save_multi_modal_weights = True,
    two_dimensional_cnn_train_model= True,
    two_dimensional_cnn_evaluate_model = True,
    two_dimensional_cnn_predict_samples = True,
    save_two_dimensional_modal_weights = True,
    dataset_name = "a.b",
    data_dir = r"D:/",
    dataset_load_filename = "",
    model_output_dir = r"artifacts\models\b1_2d_cnn_log_mel"
    )

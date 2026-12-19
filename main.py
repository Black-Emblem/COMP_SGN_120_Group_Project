import importlib
from soupsieve.css_types import Null
from pathlib import Path
from typing import Any, Mapping
import pandas as pd

import vehicle_sound_feature_extraction as vsfe
import dataset_buider
import multi_modal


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
    train_loader,
    val_loader,
    test_loader,
    metadata,
    two_dimensional_cnn_train_model: bool  = False,
    load_two_dimensional_cnn_model: bool = False,
    two_dimensional_cnn_evaluate_model: bool  = False,
    two_dimensional_cnn_predict_samples: bool  = False,
    save_two_dimensional_modal_weights: bool = False,
    dataset_output_dir: str | Path = r"artifacts\datasets\b1_train_ice_bus_80_10_10",
    model_output_dir: str | Path = r"artifacts\models\cnn_2d"
    ):

    cnn_2d = importlib.import_module("2d_cnn")

    cnn_cfg = cnn_2d.CNN2DConfig(
        feature="log_mel",
        label_level="subclass",
        epochs=40,
        batch_size=32,
    )

    if two_dimensional_cnn_train_model == True:
        cnn_bundle = cnn_2d.train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            metadata=metadata,
            model_dir=model_output_dir,
            config=cnn_cfg,
            overwrite=save_two_dimensional_modal_weights,
        )

    if load_two_dimensional_cnn_model == True:
        cnn_bundle = cnn_2d.load_model(
            checkpoint_path=r"artifacts\models\cnn_2d\best_model.pt",
            device=None,  # "cuda", "cpu", or None for auto-detect
        )

    if two_dimensional_cnn_evaluate_model == True:
        cnn_eval = cnn_2d.evaluate_model(
            checkpoint_or_bundle=cnn_bundle,
            test_loader=test_loader,
            output_dir=model_output_dir,
        )


def multi_modal(
    train_loader,
    val_loader,
    test_loader,
    metadata,
    multi_modal_train_model: bool  = False,
    load_multi_modal_model: bool = False,
    multi_modal_evaluate_model: bool  = False,
    multi_modal_predict_samples: bool  = False,
    save_multi_modal_weights: bool = False,
    dataset_output_dir: str | Path = r"artifacts\datasets\b1_train_ice_bus_80_10_10",
    model_output_dir: str | Path = r"artifacts\models\multi_modal"
    ):

    mm_cfg = multi_modal.MultiModalConfig(
        features=("log_mel", "mfcc", "cqt", "waveform"),
        label_level="subclass",
        epochs=40,
        batch_size=32,
    )

    if multi_modal_train_model == True:
        mm_bundle = multi_modal.train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            metadata=metadata,
            model_dir=model_output_dir,
            config=mm_cfg,
            overwrite=save_multi_modal_weights,
        )

    if load_multi_modal_model == True:
        mm_bundle = multi_modal.load_model(
            checkpoint_path=r"artifacts\models\multi_modal\best_model.pt",
            device=None, # "cuda", "cpu", or None for auto-detect
        )

    if multi_modal_evaluate_model == True:
        mm_eval = multi_modal.evaluate_model(
            checkpoint_or_bundle=mm_bundle,
            test_loader=test_loader,
            output_dir=model_output_dir,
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
        total_samples, classes, class_counts, class_to_idx, subclasses, subclass_counts, subclass_to_idx, hierarchy, extracted_features, extracted_images, feature_counts = dataset_buider.analyse_df_and_label_map(df, label_map, print_analyses=False)

        if save_generated_dataset == True:
            dataset_name = dataset_buider.save_datasets(train_df, val_df, test_df, split_counts, label_map, total_samples, classes, class_counts, class_to_idx, subclasses, subclass_counts, subclass_to_idx, hierarchy, extracted_features, extracted_images, feature_counts, dataset_name)

    if load_generated_dataset == True:
        dataset_cache = dataset_buider.load_datasets(dataset_name)
        print (dataset_cache)



    features_to_build = (
        "log_mel",
        "mfcc",
        "cqt",
        "zrc",
        "log_mel_img",
        "mfcc_img",
        "cqt_img",
        "zrc_img",
        "waveform",
        "f_frequencies",
        "f_magnitude",
        "f_magnitude_db",
        "f_peak_frequency_hz",
        "f_spectral_centroid_hz",
        "f_spectral_spread_hz",
        "f_spectral_rolloff_hz",
    )
    dataset_path = dataset_buider.build_dataset(
        df = df,
        output_dir = dataset_output_dir,
        features = [f for f in features_to_build if f in df.columns],
        label_maps = label_map,
        label_level = "subclass",
        target_labels = None,
        train_ratio = 0.8,
        val_ratio = 0.1,
        overwrite= True,
    )
    print("Model_dataset Created and saved at: ", dataset_path)

    multi_modal_train_model: bool  = False,
    multi_modal_evaluate_model: bool  = False,
    multi_modal_predict_samples: bool  = False,
    save_multi_modal_weights: bool = False,

    two_dimensional_cnn_train_model= True,
    two_dimensional_cnn_evaluate_model = True,
    two_dimensional_cnn_predict_samples = True,
    save_two_dimensional_modal_weights = True,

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

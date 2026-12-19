import importlib
from soupsieve.css_types import Null
from pathlib import Path

import vehicle_sound_feature_extraction as vsfe
import dataset_buider
import multi_modal


def print_predictions(predictions: dict | list[dict]) -> None:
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
    model_output_dir: str | Path = r"artifacts\models\cnn_2d",
    test_df=None,
    label_level: str = "class",
    selected_classes: tuple[str, ...] | list[str] | None = None,
    ):

    cnn_2d = importlib.import_module("2d_cnn")

    cnn_cfg = cnn_2d.CNN2DConfig(
        feature="log_mel",
        label_level=label_level,
        selected_classes=tuple(selected_classes) if selected_classes is not None else None,
        epochs=500,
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

    if two_dimensional_cnn_predict_samples == True:
        if test_df is not None and not test_df.empty:
            sample_indices = list(range(min(5, len(test_df))))
            cnn_preds = cnn_2d.predict_from_dataframe(
                df=test_df,
                checkpoint_or_bundle=cnn_bundle,
                indices=sample_indices,
                top_k=3,
            )
            print_predictions(cnn_preds)
        else:
            print("Skipping 2D CNN sample prediction: test_df is not available.")


def multi_modal_a(
    train_loader,
    val_loader,
    test_loader,
    metadata,
    multi_modal_train_model: bool  = False,
    load_multi_modal_model: bool = False,
    multi_modal_evaluate_model: bool  = False,
    multi_modal_predict_samples: bool  = False,
    save_multi_modal_weights: bool = False,
    model_output_dir: str | Path = r"artifacts\models\multi_modal",
    test_df=None,
    label_level: str = "subclass",
    selected_classes: tuple[str, ...] | list[str] | None = None,
    ):

    mm_cfg = multi_modal.MultiModalConfig(
        features=("log_mel", "mfcc", "cqt", "waveform"),
        label_level=label_level,
        selected_classes=tuple(selected_classes) if selected_classes is not None else None,
        epochs=500,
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

    if multi_modal_predict_samples == True:
        if test_df is not None and not test_df.empty:
            sample_indices = list(range(min(5, len(test_df))))
            mm_preds = multi_modal.predict_from_dataframe(
                df=test_df,
                checkpoint_or_bundle=mm_bundle,
                indices=sample_indices,
                top_k=3,
            )
            print_predictions(mm_preds)
        else:
            print("Skipping Multi-Modal sample prediction: test_df is not available.")

def main(
    load_df: bool = True,
    compute: bool = False,
    img_feats_to_handle:str = "all",
    save_data: bool = False,
    generate_dataset: bool = False,
    save_generated_dataset: bool = False,
    load_generated_dataset: bool = False,
    multi_modal_train_model: bool  = False,
    load_multi_modal_cnn_model: bool  = False,
    multi_modal_evaluate_model: bool  = False,
    multi_modal_predict_samples: bool  = False,
    save_multi_modal_weights: bool = False,
    two_dimensional_cnn_train_model: bool = False,
    load_two_dimensional_cnn_model: bool  = False,
    two_dimensional_cnn_evaluate_model: bool = False,
    two_dimensional_cnn_predict_samples: bool = False,
    save_two_dimensional_modal_weights: bool = False,
    dataset_name: str = "a.b.c",
    dataset_name_b: str = "a.b.c_19-44-03_datasets.pkl",
    data_dir: str | Path = r"D:/",
    two_dimensional_cnn_model_label_level: str = "class",
    multi_modal_label_level: str = "class",
    two_dimensional_cnn_model_selected_classes: tuple[str, ...] | list[str] | None = None,
    multi_modal_selected_classes: tuple[str, ...] | list[str] | None = None,
):
    df, label_map = None, None
    test_df = None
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
        dataset_buider.analyse_df_and_label_map(df, label_map)
        if save_data == True:
            dataset_buider.save_cache(df, label_map, dataset_name)

    if load_df == True:
        df, label_map = dataset_buider.load_cache(dataset_name)
        dataset_buider.analyse_df_and_label_map(df, label_map)

    dataset_buider.analyse_df_and_label_map(df, label_map)

    if generate_dataset == True:
        train_df, val_df, test_df, split_counts, train_loader, val_loader, test_loader, metadata = dataset_buider.split_by_subclass(df)
        total_samples, classes, class_counts, class_to_idx, subclasses, subclass_counts, subclass_to_idx, hierarchy, extracted_features, extracted_images, feature_counts = dataset_buider.analyse_df_and_label_map(df, label_map, print_analyses=False)

        if save_generated_dataset == True:
            dataset_name = dataset_buider.save_datasets(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                split_counts=split_counts,
                dataset_name=dataset_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                metadata=metadata,
            )
            print("Model dataset saved at: ", dataset_name)

    if load_generated_dataset == True:
        dataset_cache = dataset_buider.load_datasets(dataset_name_b)
        train_df = dataset_cache["train_df"]
        val_df = dataset_cache["val_df"]
        test_df = dataset_cache["test_df"]
        split_counts = dataset_cache["split_counts"]
        train_loader = dataset_cache["train_loader"]
        val_loader = dataset_cache["val_loader"]
        test_loader = dataset_cache["test_loader"]
        metadata = dataset_cache["metadata"]

    two_dimensional_cnn(
        train_loader,
        val_loader,
        test_loader,
        metadata,
        two_dimensional_cnn_train_model=multi_modal_train_model,
        load_two_dimensional_cnn_model=load_multi_modal_cnn_model,
        two_dimensional_cnn_evaluate_model=multi_modal_evaluate_model,
        two_dimensional_cnn_predict_samples=multi_modal_predict_samples,
        save_two_dimensional_modal_weights=save_multi_modal_weights,
        test_df=test_df,
        label_level=two_dimensional_cnn_model_label_level,
        selected_classes=two_dimensional_cnn_model_selected_classes,
    )

    multi_modal_a(
        train_loader,
        val_loader,
        test_loader,
        metadata,
        multi_modal_train_model =two_dimensional_cnn_train_model,
        load_multi_modal_model =load_two_dimensional_cnn_model,
        multi_modal_evaluate_model =two_dimensional_cnn_evaluate_model,
        multi_modal_predict_samples =two_dimensional_cnn_predict_samples,
        save_multi_modal_weights =save_two_dimensional_modal_weights,
        test_df=test_df,
        label_level=multi_modal_label_level,
        selected_classes=multi_modal_selected_classes,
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
    compute = False,
    img_feats_to_handle = "all",
    save_data = False,
    generate_dataset = False,
    save_generated_dataset= False,
    load_generated_dataset= True,
    multi_modal_train_model = True,
    load_multi_modal_cnn_model = False,
    multi_modal_evaluate_model = True,
    multi_modal_predict_samples = True,
    save_multi_modal_weights = True,
    two_dimensional_cnn_train_model= True,
    load_two_dimensional_cnn_model = False,
    two_dimensional_cnn_evaluate_model = True,
    two_dimensional_cnn_predict_samples = True,
    save_two_dimensional_modal_weights = True,
    dataset_name = "a.b.c",
    dataset_name_b = "a.b.c_19-44-03_datasets.pkl",
    data_dir = r"D:/",
    two_dimensional_cnn_model_label_level = "class",  # "class", "subclass", or "target"
    multi_modal_label_level = "subclass",  # "class", "subclass", or "target"
    #two_dimensional_cnn_model_selected_classes = ("Airplane", "Bicycles", "Train", "Truck", "Bus", "Car"),   # e.g. ("car", "truck") or ("sedan", "diesel_truck") or None for all.
    two_dimensional_cnn_model_selected_classes = ("Train", "Bus", "Car"),   # e.g. ("car", "truck") or ("sedan", "diesel_truck") or None for all.
    multi_modal_selected_classes = None,   # e.g. ("car", "truck") or ("sedan", "diesel_truck") or None for all.
    )

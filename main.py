import importlib
import os
from soupsieve.css_types import Null
from pathlib import Path

import torch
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


def report_training_device_capabilities(
    train_loader=None,
    device: str | torch.device | None = None,
    multi_modal_use_amp: bool = True,
) -> dict:
    """
    Reports which device is used for training both models (2D CNN and Multi-Modal)
    and whether the device is being utilized to its full capabilities.
    """
    cuda_available = torch.cuda.is_available()
    dev = torch.device(device) if device is not None else torch.device("cuda" if cuda_available else "cpu")

    cpu_count = os.cpu_count() or 1
    torch_threads = torch.get_num_threads()
    num_workers = getattr(train_loader, "num_workers", None) if train_loader is not None else None
    pin_memory = getattr(train_loader, "pin_memory", None) if train_loader is not None else None

    print("\n=== Training Device & Capability Report ===")
    if dev.type == "cuda" and cuda_available:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        cudnn_bench = bool(torch.backends.cudnn.benchmark)
        print(f"Device (both models): {dev} - {props.name} ({vram_gb:.1f} GB VRAM, CC {props.major}.{props.minor})")

        # 2D CNN capability check
        cnn_notes = ["no AMP (FP32 only)"]
        if pin_memory is False:
            cnn_notes.append("pin_memory=False")
        if num_workers == 0:
            cnn_notes.append("num_workers=0")
        if not cudnn_bench:
            cnn_notes.append("cudnn.benchmark=False")
        cnn_full = False  # 2d_cnn.py does not use AMP
        print(f"  - 2D CNN:      {'FULL' if cnn_full else 'PARTIAL'} capability ({', '.join(cnn_notes)})")

        # Multi-Modal capability check
        mm_notes = []
        if not multi_modal_use_amp:
            mm_notes.append("AMP disabled")
        if pin_memory is False:
            mm_notes.append("pin_memory=False")
        if num_workers == 0:
            mm_notes.append("num_workers=0")
        if not cudnn_bench:
            mm_notes.append("cudnn.benchmark=False")
        mm_full = len(mm_notes) == 0
        mm_detail = "AMP enabled, optimal settings" if mm_full else ", ".join(mm_notes)
        print(f"  - Multi-Modal: {'FULL' if mm_full else 'PARTIAL'} capability ({mm_detail})")
    else:
        reason = "CUDA available but CPU selected" if cuda_available else "CUDA unavailable"
        print(f"Device (both models): {dev} ({reason}) | PyTorch threads: {torch_threads}/{cpu_count}")
        cpu_notes = []
        if cuda_available:
            cpu_notes.append("GPU unused")
        if torch_threads < cpu_count:
            cpu_notes.append(f"using {torch_threads}/{cpu_count} CPU threads")
        if num_workers == 0:
            cpu_notes.append("num_workers=0")
        full_cpu = (not cuda_available) and (torch_threads >= cpu_count) and (num_workers != 0)
        detail = "all CPU cores & workers active" if full_cpu else ", ".join(cpu_notes)
        print(f"  - 2D CNN:      {'FULL' if full_cpu else 'PARTIAL'} CPU capability ({detail})")
        print(f"  - Multi-Modal: {'FULL' if full_cpu else 'PARTIAL'} CPU capability ({detail})")
    print("===========================================\n")

    return {
        "device": str(dev),
        "cuda_available": cuda_available,
        "torch_threads": torch_threads,
        "cpu_count": cpu_count,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }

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
            checkpoint_path=Path(model_output_dir) / "best_model.pt",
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
            pred_df = test_df
            if selected_classes is not None:
                if label_level == "class" and "class_name" in pred_df.columns:
                    pred_df = pred_df[pred_df["class_name"].isin(selected_classes)].reset_index(drop=True)
                elif label_level == "subclass" and "subclass_name" in pred_df.columns:
                    pred_df = pred_df[pred_df["subclass_name"].isin(selected_classes)].reset_index(drop=True)
                elif label_level == "target":
                    col = "subclass_name" if "subclass_name" in pred_df.columns and pred_df["subclass_name"].isin(selected_classes).any() else "class_name"
                    if col in pred_df.columns:
                        pred_df = pred_df[pred_df[col].isin(selected_classes)].reset_index(drop=True)
            if pred_df.empty:
                print("Skipping 2D CNN sample prediction: no samples match selected_classes.")
            else:
                sample_indices = list(range(min(15, len(pred_df))))
                cnn_preds = cnn_2d.predict_from_dataframe(
                    df=pred_df,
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
            checkpoint_path=Path(model_output_dir) / "best_model.pt",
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
            pred_df = test_df
            if selected_classes is not None:
                if label_level == "class" and "class_name" in pred_df.columns:
                    pred_df = pred_df[pred_df["class_name"].isin(selected_classes)].reset_index(drop=True)
                elif label_level == "subclass" and "subclass_name" in pred_df.columns:
                    pred_df = pred_df[pred_df["subclass_name"].isin(selected_classes)].reset_index(drop=True)
                elif label_level == "target":
                    col = "subclass_name" if "subclass_name" in pred_df.columns and pred_df["subclass_name"].isin(selected_classes).any() else "class_name"
                    if col in pred_df.columns:
                        pred_df = pred_df[pred_df[col].isin(selected_classes)].reset_index(drop=True)
            if pred_df.empty:
                print("Skipping Multi-Modal sample prediction: no samples match selected_classes.")
            else:
                sample_indices = list(range(min(15, len(pred_df))))
                mm_preds = multi_modal.predict_from_dataframe(
                    df=pred_df,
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
    model_dataset_name = dataset_name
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

    report_training_device_capabilities(train_loader=train_loader)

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
        model_output_dir=Path("artifacts") / "models" / model_dataset_name / "cnn_2d",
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
        model_output_dir=Path("artifacts") / "models" / model_dataset_name / "multi_modal",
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
    compute = True,
    img_feats_to_handle = "all",
    save_data = True,
    generate_dataset = True,
    save_generated_dataset= True,
    load_generated_dataset= False,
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
    dataset_name = "b",
    dataset_name_b = "a.b.c_19-44-03_datasets.pkl",
    data_dir = r"D:/",
    two_dimensional_cnn_model_label_level = "class",  # "class", "subclass", or "target"
    multi_modal_label_level = "subclass",  # "class", "subclass", or "target"
    #two_dimensional_cnn_model_selected_classes = ("Airplane", "Bicycles", "Train", "Truck", "Bus", "Car"),   # e.g. ("car", "truck") or ("sedan", "diesel_truck") or None for all.
    two_dimensional_cnn_model_selected_classes = ("Train", "Bus", "Car"),   # e.g. ("car", "truck") or ("sedan", "diesel_truck") or None for all.
    multi_modal_selected_classes = None,   # e.g. ("car", "truck") or ("sedan", "diesel_truck") or None for all.
    )

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import mimetypes
import os
from pathlib import Path
import re
import tempfile
from huggingface_hub import snapshot_download
from huggingface_hub.file_download import build_hf_headers
import librosa
import mlcroissant as mlc
import numpy as np
import requests
import soundfile as sf

# Directory where the raw/downloaded datasets and Croissant JSON-LD files are saved.
DOWNLOAD_ROOT = Path(r"C:\Users\Kasta\OneDrive\Documents\TUNI\COMP.SGN.120\COMP_SGN_120_Group_Project_private\Datasets\Downloaded_datasets")

# Root directory where organized Airplane/, Boat/, Bus/, Car/, etc. will be created.
OUTPUT_ROOT = Path(r"C:\Users\Kasta\OneDrive\Documents\TUNI\COMP.SGN.120\COMP_SGN_120_Group_Project_private\Datasets\Class_data\b.b")

# Path to the CSV log file recording per-file outcomes and metadata.
LOG_CSV_PATH = OUTPUT_ROOT / "audio_normalization_log.csv"

# Hugging Face dataset repositories to download first, then load with mlcroissant.
HF_DATASETS: dict[str, dict[str, str | bool]] = {
    "final-vehicle-sounds": {
        "repo_id": "shadowwalker10/final-vehicle-sounds",
        "croissant_url": "https://huggingface.co/api/datasets/shadowwalker10/final-vehicle-sounds/croissant",
        "use_auth": True,
    },
    "Vehicle_sounds_classification_dataset": {
        "repo_id": "mteb/Vehicle_sounds_classification_dataset",
        "croissant_url": "https://huggingface.co/api/datasets/mteb/Vehicle_sounds_classification_dataset/croissant",
        "use_auth": False,
    },
}

# Set to True if you want to skip re-downloading when folders already exist.
SKIP_EXISTING_DOWNLOADS = False

TARGET_SR = 48000
TRIM_HALF_WINDOW_SEC = 3.0   # +/- 3.0s -> 6.0s clip centered on midpoint
PAD_TARGET_SEC = 5.0         # 5.0s centered zero-padded output
MIN_DURATION_SEC = 3.5       # Below 3.5s -> discard
MAX_DURATION_SEC = 15.0       # Above 8.0s -> discard
PAD_UPPER_BOUND_SEC = 5.0    # [3.5, 5.0) -> pad; [5.0, 6.0] -> pass; (6.0, 8.0] -> trim

CSV_FIELDNAMES = [
    "timestamp",
    "source_archive_or_path",
    "matched_keywords_or_routing",
    "original_file_type",
    "original_sample_rate",
    "had_higher_sr_than_48k",
    "original_duration_sec",
    "final_duration_sec",
    "duration_action",
    "saved_output_path",
    "processing_status",
    "details",
]

# TARGET DIRECTORY TAXONOMY

VEHICLE_TREE: dict[str, list[str]] = {
    "Airplane": ["Normal", "Other"],
    "Boat": ["Normal", "Other"],
    "Bus": ["Normal", "Other"],
    "Car": ["Electric Vehicle", "Internal Combustion", "Other"],
    "Helicopter": ["Normal", "Other"],
    "Motorcycle": ["Chopper", "Normal", "Other"],
    "Train": ["Metro", "Other", "Overground", "Tram"],
    "Truck": ["Normal", "Other", "Van"],
}

CLASS_LOOKUP: dict[str, str] = {
    name.strip().lower(): name for name in VEHICLE_TREE
}
SUBCLASS_LOOKUP: dict[str, dict[str, str]] = {
    cls: {sub.strip().lower(): sub for sub in subs}
    for cls, subs in VEHICLE_TREE.items()
}


# DOWNLOAD STEP (HUGGING FACE SNAPSHOT + CROISSANT METADATA)

def download_datasets(
    hf_datasets: dict[str, dict[str, str | bool]],
    download_root: Path,
    skip_existing: bool = False,
) -> dict[str, tuple[Path, Path]]:
    download_root.mkdir(parents=True, exist_ok=True)
    downloaded_paths: dict[str, tuple[Path, Path]] = {}

    for ds_name, cfg in hf_datasets.items():
        repo_id = str(cfg["repo_id"])
        croissant_url = str(cfg["croissant_url"])
        use_auth = bool(cfg.get("use_auth", False))

        ds_dir = download_root / ds_name
        snapshot_dir = ds_dir / "files"
        croissant_file = ds_dir / "croissant.json"
        ds_dir.mkdir(parents=True, exist_ok=True)

        headers = build_hf_headers() if use_auth else {}
        token = headers.get("authorization", "").removeprefix("Bearer ").strip() or None

        if not (skip_existing and snapshot_dir.exists() and any(snapshot_dir.iterdir())):
            print(f"Downloading dataset files for '{ds_name}' ({repo_id}) -> {snapshot_dir}")
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(snapshot_dir),
                token=token,
            )
        else:
            print(f"Skipping snapshot download for '{ds_name}' (already exists at {snapshot_dir})")

        if not (skip_existing and croissant_file.exists()):
            print(f"Downloading Croissant JSON-LD for '{ds_name}' -> {croissant_file}")
            resp = requests.get(croissant_url, headers=headers, timeout=60)
            resp.raise_for_status()
            croissant_json = resp.json()
            croissant_file.write_text(json.dumps(croissant_json, indent=2), encoding="utf-8")
        else:
            print(f"Skipping Croissant download for '{ds_name}' (already exists at {croissant_file})")

        downloaded_paths[ds_name] = (snapshot_dir, croissant_file)

    return downloaded_paths


def build_local_mapping(jsonld_path: Path, snapshot_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    try:
        data = json.loads(jsonld_path.read_text(encoding="utf-8"))
    except Exception:
        return mapping

    distribution = data.get("distribution") or []
    if isinstance(distribution, dict):
        distribution = [distribution]

    for item in distribution:
        if not isinstance(item, dict):
            continue
        dist_id = item.get("@id") or item.get("name")
        if not dist_id:
            continue

        content_url = str(item.get("contentUrl") or "")
        file_name = Path(content_url.split("?")[0]).name if content_url else ""

        if file_name:
            direct_candidate = snapshot_dir / file_name
            if direct_candidate.exists():
                mapping[str(dist_id)] = str(direct_candidate)
                continue
            for match in snapshot_dir.rglob(file_name):
                if match.is_file():
                    mapping[str(dist_id)] = str(match)
                    break
        elif snapshot_dir.exists():
            mapping[str(dist_id)] = str(snapshot_dir)

    return mapping


# C-LEVEL STDERR SUPPRESSION & DURATION / NORMALIZATION HELPERS

@contextmanager
def suppress_c_stderr():
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved_stderr_fd, 2)
        os.close(devnull_fd)
        os.close(saved_stderr_fd)


def sanitize_stem(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned or "audio"


def create_directory_tree(root: Path, tree: dict[str, list[str]]) -> None:
    for cls, subclasses in tree.items():
        for sub in subclasses:
            (root / cls / sub).mkdir(parents=True, exist_ok=True)


def checkAudioDuration(
    audio_source: str | Path | bytes | bytearray,
    ext_hint: str = "",
) -> tuple[int, float, bool, str, np.ndarray]:
    if isinstance(audio_source, (bytes, bytearray)):
        suffix = ext_hint if ext_hint.startswith(".") else (f".{ext_hint}" if ext_hint else ".wav")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(bytes(audio_source))
            tmp_path = Path(tmp.name)
        try:
            with suppress_c_stderr():
                y, sr = librosa.load(tmp_path, sr=None, mono=False)
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        src_path = Path(audio_source)
        with suppress_c_stderr():
            y, sr = librosa.load(src_path, sr=None, mono=False)

    y_arr = np.asarray(y, dtype=np.float32)
    num_samples = y_arr.shape[-1] if y_arr.ndim > 0 else 0
    orig_sr = int(sr)
    orig_duration_sec = (num_samples / orig_sr) if orig_sr > 0 else 0.0
    had_higher_sr_than_48k = orig_sr > TARGET_SR

    if orig_duration_sec < MIN_DURATION_SEC or orig_duration_sec > MAX_DURATION_SEC:
        action = "discard"
    elif orig_duration_sec > PAD_UPPER_BOUND_SEC:
        action = "trim"
    elif orig_duration_sec < PAD_UPPER_BOUND_SEC:
        action = "pad"
    else:
        action = "pass"

    return orig_sr, orig_duration_sec, had_higher_sr_than_48k, action, y_arr


def normalize_sample_rate(y: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if orig_sr == target_sr:
        return np.asarray(y, dtype=np.float32)
    with suppress_c_stderr():
        resampled = librosa.resample(
            np.asarray(y, dtype=np.float32),
            orig_sr=orig_sr,
            target_sr=target_sr,
            res_type="soxr_hq",
        )
    return np.asarray(resampled, dtype=np.float32)


def trimSample(y: np.ndarray, sr: int = TARGET_SR, half_window_sec: float = TRIM_HALF_WINDOW_SEC) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    num_samples = arr.shape[-1]
    midpoint = num_samples // 2
    half_samples = int(round(half_window_sec * sr))
    start = max(0, midpoint - half_samples)
    end = min(num_samples, midpoint + half_samples)
    if arr.ndim == 1:
        return arr[start:end]
    return arr[:, start:end]


def padSample(y: np.ndarray, sr: int = TARGET_SR, target_sec: float = PAD_TARGET_SEC) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    target_len = int(round(target_sec * sr))
    current_len = arr.shape[-1]
    if current_len >= target_len:
        return arr
    total_pad = target_len - current_len
    pad_left = total_pad // 2
    pad_right = total_pad - pad_left
    if arr.ndim == 1:
        return np.pad(arr, (pad_left, pad_right), mode="constant", constant_values=0.0)
    return np.pad(arr, ((0, 0), (pad_left, pad_right)), mode="constant", constant_values=0.0)


def reserve_unique_wav_path(
    dest_dir: Path,
    audio_stem: str,
    source_stem: str,
    reserved_paths: set[Path],
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_name = f"{sanitize_stem(audio_stem)}__{sanitize_stem(source_stem)}"
    candidate = dest_dir / f"{base_name}.wav"
    counter = 1
    while candidate.exists() or candidate in reserved_paths:
        candidate = dest_dir / f"{base_name}_{counter}.wav"
        counter += 1
    reserved_paths.add(candidate)
    return candidate


def write_wav_48k_pcm24(y_48k: np.ndarray, out_path: Path) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(y_48k, dtype=np.float32)
    if arr.ndim == 1:
        data_to_write = arr
        final_samples = arr.shape[0]
    else:
        # [channels, samples] -> [samples, channels] for soundfile
        data_to_write = np.transpose(arr, (1, 0))
        final_samples = arr.shape[1]

    sf.write(str(out_path), data_to_write, TARGET_SR, subtype="PCM_24")
    return final_samples / float(TARGET_SR)


# DATASET CLASSIFICATION & AUDIO EXTRACTION HELPERS

def normalize_tokens(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        tokens: list[str] = []
        for item in value:
            tokens.extend(normalize_tokens(item))
        return tokens
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    text = str(value).strip()
    if not text:
        return []
    for sep in [";", "|", "&", "+"]:
        if sep in text:
            return [part.strip() for part in text.split(sep) if part.strip()]
    return [text]


def extract_single_class_and_subclass(record: dict) -> tuple[str, str, str] | None:
    candidate_class_keys = [
        "class", "category", "vehicle_type", "vehicle", "label", "labels", "main_class"
    ]
    candidate_subclass_keys = [
        "subclass", "sub_class", "subtype", "sub_type", "variant", "type"
    ]

    raw_class_values: list[str] = []
    for k, v in record.items():
        key_lower = k.lower().split("/")[-1]
        if any(token in key_lower for token in candidate_class_keys) and "sub" not in key_lower:
            raw_class_values.extend(normalize_tokens(v))

    raw_subclass_values: list[str] = []
    for k, v in record.items():
        key_lower = k.lower().split("/")[-1]
        if any(token in key_lower for token in candidate_subclass_keys):
            raw_subclass_values.extend(normalize_tokens(v))

    matched_classes: set[str] = set()
    for raw_cls in raw_class_values:
        low = raw_cls.lower()
        if low in CLASS_LOOKUP:
            matched_classes.add(CLASS_LOOKUP[low])
        else:
            for part in raw_cls.replace("/", " ").replace("-", " ").split():
                if part.lower() in CLASS_LOOKUP:
                    matched_classes.add(CLASS_LOOKUP[part.lower()])

    if len(matched_classes) != 1:
        return None

    canonical_class = next(iter(matched_classes))
    valid_subclasses = VEHICLE_TREE[canonical_class]
    sub_map = SUBCLASS_LOOKUP[canonical_class]

    matched_subclasses: set[str] = set()
    for raw_sub in raw_subclass_values:
        low = raw_sub.lower()
        if low in sub_map:
            matched_subclasses.add(sub_map[low])

    for raw_cls in raw_class_values:
        low_cls = raw_cls.lower()
        for sub_low, canon_sub in sub_map.items():
            if sub_low in low_cls:
                matched_subclasses.add(canon_sub)

    if len(matched_subclasses) == 1:
        canonical_subclass = next(iter(matched_subclasses))
    elif "Normal" in valid_subclasses:
        canonical_subclass = "Normal"
    else:
        canonical_subclass = "Other"

    matched_info = f"class={canonical_class};subclass={canonical_subclass}"
    return canonical_class, canonical_subclass, matched_info


def extract_audio_payload(record: dict, idx: int, ds_name: str) -> tuple[str | Path | bytes, str, str, str] | None:
    for k, v in record.items():
        key_lower = k.lower().split("/")[-1]
        if any(term in key_lower for term in ("audio", "file", "path", "sound", "bytes")):
            if isinstance(v, (str, Path)):
                p = Path(v)
                if p.is_file():
                    ext = p.suffix.lstrip(".").lower() or "unknown"
                    return p, str(p), p.stem, ext

            if isinstance(v, dict):
                if v.get("path") and Path(v["path"]).is_file():
                    p = Path(v["path"])
                    ext = p.suffix.lstrip(".").lower() or "unknown"
                    return p, str(p), p.stem, ext
                if isinstance(v.get("bytes"), (bytes, bytearray)):
                    mime = v.get("mime_type") or v.get("format") or ""
                    ext = ""
                    if "/" in mime:
                        guessed = mimetypes.guess_extension(mime) or ""
                        ext = guessed.lstrip(".")
                    elif mime:
                        ext = mime.lstrip(".").lower()
                    src_name = str(v.get("name") or f"{ds_name}_item_{idx}")
                    stem = Path(src_name).stem or f"{ds_name}_item_{idx}"
                    return bytes(v["bytes"]), src_name, stem, ext or "bytes"

            if isinstance(v, (bytes, bytearray)):
                stem = f"{ds_name}_item_{idx}"
                return bytes(v), f"{ds_name}:record_{idx}", stem, "bytes"

    return None


def append_log_row(writer: csv.DictWriter, row: dict) -> None:
    row.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    writer.writerow(row)


# MAIN PIPELINE

def run_pipeline(
    hf_datasets: dict[str, dict[str, str | bool]],
    download_root: Path,
    output_root: Path,
    log_csv_path: Path,
    tree: dict[str, list[str]],
    skip_existing_downloads: bool = False,
) -> None:
    # Step A: Download datasets & Croissant metadata into download_root
    downloaded = download_datasets(
        hf_datasets=hf_datasets,
        download_root=download_root,
        skip_existing=skip_existing_downloads,
    )

    # Step B: Prepare target directory structure and CSV log
    create_directory_tree(output_root, tree)
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)
    reserved_paths: set[Path] = set()

    with log_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()

        for ds_name, (snapshot_dir, croissant_file) in downloaded.items():
            source_stem = f"{ds_name}__{snapshot_dir.name}"
            local_mapping = build_local_mapping(croissant_file, snapshot_dir)
            print(f"Loading Croissant dataset '{ds_name}' from {croissant_file}")

            ds = mlc.Dataset(
                jsonld=str(croissant_file),
                mapping=local_mapping or None,
            )

            # Prefer "default" record set if present, otherwise iterate all record sets
            rs_names = [rs.name for rs in ds.metadata.record_sets]
            target_record_sets = ["default"] if "default" in rs_names else (rs_names or [None])

            for rs_name in target_record_sets:
                records = ds.records(record_set=rs_name) if rs_name else ds.records()
                for idx, record in enumerate(records):
                    classification = extract_single_class_and_subclass(record)
                    if classification is None:
                        append_log_row(writer, {
                            "source_archive_or_path": f"{ds_name} [{snapshot_dir}] record #{idx}",
                            "matched_keywords_or_routing": "multi-class_or_unmatched",
                            "original_file_type": "",
                            "original_sample_rate": "",
                            "had_higher_sr_than_48k": "",
                            "original_duration_sec": "",
                            "final_duration_sec": "",
                            "duration_action": "discard",
                            "saved_output_path": "",
                            "processing_status": "skipped",
                            "details": "Excluded: record has multiple distinct vehicle classes or no recognized class.",
                        })
                        continue

                    canonical_class, canonical_subclass, matched_info = classification
                    extracted = extract_audio_payload(record, idx, ds_name)
                    if extracted is None:
                        append_log_row(writer, {
                            "source_archive_or_path": f"{ds_name} [{snapshot_dir}] record #{idx}",
                            "matched_keywords_or_routing": matched_info,
                            "original_file_type": "",
                            "original_sample_rate": "",
                            "had_higher_sr_than_48k": "",
                            "original_duration_sec": "",
                            "final_duration_sec": "",
                            "duration_action": "discard",
                            "saved_output_path": "",
                            "processing_status": "error",
                            "details": "No readable audio file path or audio bytes found in record.",
                        })
                        continue

                    payload, source_repr, audio_stem, file_type = extracted

                    try:
                        orig_sr, orig_dur, had_gt_48k, action, y_native = checkAudioDuration(
                            payload, ext_hint=file_type
                        )

                        if action == "discard":
                            append_log_row(writer, {
                                "source_archive_or_path": source_repr,
                                "matched_keywords_or_routing": matched_info,
                                "original_file_type": file_type,
                                "original_sample_rate": orig_sr,
                                "had_higher_sr_than_48k": had_gt_48k,
                                "original_duration_sec": round(orig_dur, 4),
                                "final_duration_sec": "",
                                "duration_action": "discard",
                                "saved_output_path": "",
                                "processing_status": "discarded",
                                "details": (
                                    f"Discarded due to duration ({orig_dur:.3f}s outside "
                                    f"[{MIN_DURATION_SEC}s, {MAX_DURATION_SEC}s] bounds)."
                                ),
                            })
                            continue

                        y_48k = normalize_sample_rate(y_native, orig_sr=orig_sr, target_sr=TARGET_SR)

                        if action == "trim":
                            y_final = trimSample(y_48k, sr=TARGET_SR, half_window_sec=TRIM_HALF_WINDOW_SEC)
                        elif action == "pad":
                            y_final = padSample(y_48k, sr=TARGET_SR, target_sec=PAD_TARGET_SEC)
                        else:  # "pass"
                            y_final = y_48k

                        dest_dir = output_root / canonical_class / canonical_subclass
                        out_wav = reserve_unique_wav_path(
                            dest_dir=dest_dir,
                            audio_stem=audio_stem,
                            source_stem=source_stem,
                            reserved_paths=reserved_paths,
                        )
                        final_dur = write_wav_48k_pcm24(y_final, out_wav)

                        append_log_row(writer, {
                            "source_archive_or_path": source_repr,
                            "matched_keywords_or_routing": matched_info,
                            "original_file_type": file_type,
                            "original_sample_rate": orig_sr,
                            "had_higher_sr_than_48k": had_gt_48k,
                            "original_duration_sec": round(orig_dur, 4),
                            "final_duration_sec": round(final_dur, 4),
                            "duration_action": action,
                            "saved_output_path": str(out_wav),
                            "processing_status": "ok",
                            "details": f"Exported {TARGET_SR}Hz PCM_24 WAV ({action}).",
                        })

                    except Exception as exc:
                        append_log_row(writer, {
                            "source_archive_or_path": source_repr,
                            "matched_keywords_or_routing": matched_info,
                            "original_file_type": file_type,
                            "original_sample_rate": "",
                            "had_higher_sr_than_48k": "",
                            "original_duration_sec": "",
                            "final_duration_sec": "",
                            "duration_action": "",
                            "saved_output_path": "",
                            "processing_status": "error",
                            "details": f"Failed during normalization/export: {exc}",
                        })


if __name__ == "__main__":
    run_pipeline(
        hf_datasets=HF_DATASETS,
        download_root=DOWNLOAD_ROOT,
        output_root=OUTPUT_ROOT,
        log_csv_path=LOG_CSV_PATH,
        tree=VEHICLE_TREE,
        skip_existing_downloads=SKIP_EXISTING_DOWNLOADS,
    )
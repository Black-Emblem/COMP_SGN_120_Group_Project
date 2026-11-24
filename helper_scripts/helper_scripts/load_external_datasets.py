from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import csv
from dataclasses import dataclass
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
import pandas as pd
import requests
import soundfile as sf

DOWNLOAD_ROOT = Path(r"C:\Users\Kasta\OneDrive\Documents\TUNI\COMP.SGN.120\COMP_SGN_120_Group_Project_private\Datasets\Downloaded_datasets")
OUTPUT_ROOT = Path(r"C:\Users\Kasta\OneDrive\Documents\TUNI\COMP.SGN.120\COMP_SGN_120_Group_Project_private\Datasets\Class_data\b")
LOG_CSV_PATH = OUTPUT_ROOT / "audio_normalization_log.csv"


@dataclass(frozen=True)
class DatasetConfig:
    repo_id: str
    croissant_url: str
    use_auth: bool = False


HF_DATASETS: dict[str, DatasetConfig] = {
    "final-vehicle-sounds": DatasetConfig(
        repo_id="shadowwalker10/final-vehicle-sounds",
        croissant_url="https://huggingface.co/api/datasets/shadowwalker10/final-vehicle-sounds/croissant",
        use_auth=True,
    ),
    "Vehicle_sounds_classification_dataset": DatasetConfig(
        repo_id="mteb/Vehicle_sounds_classification_dataset",
        croissant_url="https://huggingface.co/api/datasets/mteb/Vehicle_sounds_classification_dataset/croissant",
        use_auth=False,
    ),
}

SKIP_EXISTING_DOWNLOADS = True
TRIM_AUDIO = False  # Set to False to disable trimming of files longer than PAD_UPPER_BOUND_SEC

TARGET_SR = 48000
TRIM_HALF_WINDOW_SEC = 3.0
PAD_TARGET_SEC = 5.0
MIN_DURATION_SEC = 3.5
MAX_DURATION_SEC = 15.0
PAD_UPPER_BOUND_SEC = 5.0

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma"}
MULTI_SEP_RE = re.compile(r"\s*(?:;|\||&|\+)\s*")
WORD_RE = re.compile(r"[a-z0-9]+")
INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
WHITESPACE_RE = re.compile(r"\s+")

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

CLASS_ALIASES: dict[str, str] = {
    "airplane": "Airplane",
    "aeroplane": "Airplane",
    "plane": "Airplane",
    "aircraft": "Airplane",
    "boat": "Boat",
    "ship": "Boat",
    "ferry": "Boat",
    "bus": "Bus",
    "coach": "Bus",
    "car": "Car",
    "automobile": "Car",
    "sedan": "Car",
    "suv": "Car",
    "helicopter": "Helicopter",
    "chopper_heli": "Helicopter",
    "motorcycle": "Motorcycle",
    "motorbike": "Motorcycle",
    "moto": "Motorcycle",
    "train": "Train",
    "rail": "Train",
    "locomotive": "Train",
    "truck": "Truck",
    "lorry": "Truck",
}

SUBCLASS_ALIASES: dict[str, dict[str, str]] = {
    "Car": {
        "electric": "Electric Vehicle",
        "electric vehicle": "Electric Vehicle",
        "ev": "Electric Vehicle",
        "bev": "Electric Vehicle",
        "internal combustion": "Internal Combustion",
        "ice": "Internal Combustion",
        "gasoline": "Internal Combustion",
        "petrol": "Internal Combustion",
        "diesel": "Internal Combustion",
    },
    "Motorcycle": {
        "chopper": "Chopper",
        "cruiser": "Chopper",
    },
    "Train": {
        "metro": "Metro",
        "subway": "Metro",
        "underground": "Metro",
        "overground": "Overground",
        "tram": "Tram",
        "streetcar": "Tram",
        "light rail": "Tram",
    },
    "Truck": {
        "van": "Van",
    },
}


def _normalize_phrase(text: str) -> str:
    return " ".join(WORD_RE.findall(text.lower()))


def _compile_matchers(
    alias_to_target: dict[str, str],
) -> tuple[list[tuple[str, str]], list[tuple[re.Pattern[str], str]]]:
    """Split normalized aliases into single-token lookups and multi-word regex patterns."""
    single_tokens: list[tuple[str, str]] = []
    phrase_patterns: list[tuple[re.Pattern[str], str]] = []
    for alias, target in alias_to_target.items():
        norm = _normalize_phrase(alias)
        if not norm:
            continue
        if " " in norm:
            pattern = re.compile(rf"\b{re.escape(norm)}\b")
            phrase_patterns.append((pattern, target))
        else:
            single_tokens.append((norm, target))
    return single_tokens, phrase_patterns


CLASS_LOOKUP: dict[str, str] = {
    **{name.strip().lower(): name for name in VEHICLE_TREE},
    **CLASS_ALIASES,
}
_CLASS_SINGLE_TOKENS, _CLASS_PHRASE_PATTERNS = _compile_matchers(CLASS_LOOKUP)

_SUBCLASS_MATCHERS: dict[str, tuple[list[tuple[str, str]], list[tuple[re.Pattern[str], str]]]] = {}
for _cls, _subs in VEHICLE_TREE.items():
    _merged = {sub.strip().lower(): sub for sub in _subs if sub != "Normal"}
    _merged.update({k: v for k, v in SUBCLASS_ALIASES.get(_cls, {}).items() if v != "Normal"})
    _SUBCLASS_MATCHERS[_cls] = _compile_matchers(_merged)

CLASS_KEY_TERMS = ("class", "category", "vehicle_type", "vehicle", "label", "labels", "main_class", "tag", "tags")
SUBCLASS_KEY_TERMS = ("subclass", "sub_class", "subtype", "sub_type", "variant", "type")
FALLBACK_KEY_TERMS = ("path", "file", "audio", "name", "folder", "split")
AUDIO_KEY_TERMS = ("audio", "file", "path", "sound", "bytes")


def download_datasets(
    hf_datasets: dict[str, DatasetConfig],
    download_root: Path,
    skip_existing: bool = True,
) -> dict[str, tuple[Path, Path]]:
    download_root.mkdir(parents=True, exist_ok=True)
    downloaded_paths: dict[str, tuple[Path, Path]] = {}

    for ds_name, cfg in hf_datasets.items():
        ds_dir = download_root / ds_name
        snapshot_dir = ds_dir / "files"
        croissant_file = ds_dir / "croissant.json"
        ds_dir.mkdir(parents=True, exist_ok=True)

        headers = build_hf_headers() if cfg.use_auth else {}
        token = headers.get("authorization", "").removeprefix("Bearer ").strip() or None

        has_snapshot = snapshot_dir.exists() and any(snapshot_dir.iterdir())
        if not (skip_existing and has_snapshot):
            print(f"Downloading dataset files for '{ds_name}' ({cfg.repo_id}) -> {snapshot_dir}")
            snapshot_download(
                repo_id=cfg.repo_id,
                repo_type="dataset",
                local_dir=str(snapshot_dir),
                token=token,
            )
        else:
            print(f"Skipping snapshot download for '{ds_name}' (already exists at {snapshot_dir})")

        if not (skip_existing and croissant_file.exists()):
            print(f"Downloading Croissant JSON-LD for '{ds_name}' -> {croissant_file}")
            resp = requests.get(cfg.croissant_url, headers=headers, timeout=60)
            resp.raise_for_status()
            croissant_file.write_text(json.dumps(resp.json(), indent=2), encoding="utf-8")
        else:
            print(f"Skipping Croissant download for '{ds_name}' (already exists at {croissant_file})")
        downloaded_paths[ds_name] = (snapshot_dir, croissant_file)

    return downloaded_paths


def build_local_mapping(jsonld_path: Path, snapshot_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not snapshot_dir.exists():
        return mapping
    try:
        data = json.loads(jsonld_path.read_text(encoding="utf-8"))
    except Exception:
        return mapping

    distribution = data.get("distribution") or []
    if isinstance(distribution, dict):
        distribution = [distribution]

    file_index: dict[str, str] | None = None

    for item in distribution:
        if not isinstance(item, dict) or "FileSet" in str(item.get("@type") or ""):
            continue
        dist_id = item.get("@id") or item.get("name")
        if not dist_id:
            continue

        content_url = str(item.get("contentUrl") or "")
        file_name = Path(content_url.split("?")[0]).name if content_url else ""
        if not file_name:
            continue

        direct_candidate = snapshot_dir / file_name
        if direct_candidate.is_file():
            mapping[str(dist_id)] = str(direct_candidate)
            continue

        if file_index is None:
            file_index = {}
            for p in snapshot_dir.rglob("*"):
                if p.is_file():
                    file_index.setdefault(p.name, str(p))
        if file_name in file_index:
            mapping[str(dist_id)] = file_index[file_name]

    return mapping


def iter_local_snapshot_records(snapshot_dir: Path) -> list[dict]:
    """Fallback reader for downloaded snapshot files when Croissant generation fails."""
    if not snapshot_dir.exists():
        return []

    parquet_files = sorted(p for p in snapshot_dir.rglob("*.parquet") if p.is_file())
    if parquet_files:
        records: list[dict] = []
        for pq_path in parquet_files:
            df = pd.read_parquet(pq_path)
            pq_str = str(pq_path)
            for row in df.to_dict(orient="records"):
                row["_source_parquet"] = pq_str
                records.append(row)
        return records

    audio_files = sorted(
        p for p in snapshot_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    return [
        {
            "audio": str(p),
            "path": str(p),
            "relative_path": str(p.relative_to(snapshot_dir)),
        }
        for p in audio_files
    ]


@contextmanager
def suppress_c_stderr() -> Iterator[None]:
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
    cleaned = INVALID_FILENAME_RE.sub("_", name)
    cleaned = WHITESPACE_RE.sub("_", cleaned).strip("._ ")
    return cleaned or "audio"


def create_directory_tree(root: Path, tree: dict[str, list[str]]) -> None:
    for cls, subclasses in tree.items():
        for sub in subclasses:
            (root / cls / sub).mkdir(parents=True, exist_ok=True)


def _load_audio_array(audio_source: str | Path | bytes | bytearray, ext_hint: str = "") -> tuple[np.ndarray, int]:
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
        with suppress_c_stderr():
            y, sr = librosa.load(Path(audio_source), sr=None, mono=False)

    return np.asarray(y, dtype=np.float32), int(sr)


def check_audio_duration(
    audio_source: str | Path | bytes | bytearray,
    ext_hint: str = "",
    enable_trimming: bool = TRIM_AUDIO,
) -> tuple[int, float, bool, str, np.ndarray]:
    y_arr, orig_sr = _load_audio_array(audio_source, ext_hint=ext_hint)
    num_samples = y_arr.shape[-1] if y_arr.ndim > 0 else 0
    orig_duration_sec = (num_samples / orig_sr) if orig_sr > 0 else 0.0
    had_higher_sr_than_48k = orig_sr > TARGET_SR

    if orig_duration_sec < MIN_DURATION_SEC or orig_duration_sec > MAX_DURATION_SEC:
        action = "discard"
    elif orig_duration_sec > PAD_UPPER_BOUND_SEC and enable_trimming:
        action = "trim"
    elif orig_duration_sec < PAD_UPPER_BOUND_SEC:
        action = "pad"
    else:
        action = "pass"

    return orig_sr, orig_duration_sec, had_higher_sr_than_48k, action, y_arr


def normalize_sample_rate(y: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    if orig_sr == target_sr:
        return arr
    with suppress_c_stderr():
        resampled = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr, res_type="soxr_hq")
    return np.asarray(resampled, dtype=np.float32)


def trim_sample(y: np.ndarray, sr: int = TARGET_SR, half_window_sec: float = TRIM_HALF_WINDOW_SEC) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    num_samples = arr.shape[-1]
    midpoint = num_samples // 2
    half_samples = int(round(half_window_sec * sr))
    start = max(0, midpoint - half_samples)
    end = min(num_samples, midpoint + half_samples)
    return arr[start:end] if arr.ndim == 1 else arr[:, start:end]


def pad_sample(y: np.ndarray, sr: int = TARGET_SR, target_sec: float = PAD_TARGET_SEC) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    target_len = int(round(target_sec * sr))
    current_len = arr.shape[-1]
    if current_len >= target_len:
        return arr
    total_pad = target_len - current_len
    pad_left = total_pad // 2
    pad_right = total_pad - pad_left
    pad_widths = (pad_left, pad_right) if arr.ndim == 1 else ((0, 0), (pad_left, pad_right))
    return np.pad(arr, pad_widths, mode="constant", constant_values=0.0)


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
        data_to_write = np.transpose(arr, (1, 0))
        final_samples = arr.shape[1]

    sf.write(str(out_path), data_to_write, TARGET_SR, subtype="PCM_24")
    return final_samples / float(TARGET_SR)


def _match_from_compiled(
    text: str,
    single_tokens: list[tuple[str, str]],
    phrase_patterns: list[tuple[re.Pattern[str], str]],
) -> set[str]:
    words = WORD_RE.findall(text.lower())
    if not words:
        return set()
    token_set = set(words)
    norm_phrase = " ".join(words)

    matched = {target for tok, target in single_tokens if tok in token_set}
    for pattern, target in phrase_patterns:
        if pattern.search(norm_phrase):
            matched.add(target)
    return matched


def normalize_tokens(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        tokens: list[str] = []
        for item in value:
            tokens.extend(normalize_tokens(item))
        return tokens
    if isinstance(value, dict):
        parts: list[str] = []
        for k, v in value.items():
            if k not in ("bytes", "array"):
                parts.extend(normalize_tokens(v))
        return parts
    if isinstance(value, bytes):
        if len(value) > 2048:
            return []
        value = value.decode("utf-8", errors="ignore")

    text = str(value).strip()
    if not text:
        return []
    return [part for part in MULTI_SEP_RE.split(text) if part]


def extract_single_class_and_subclass(record: dict) -> tuple[str, str, str] | None:
    raw_class_values: list[str] = []
    raw_subclass_values: list[str] = []
    fallback_text_values: list[str] = []

    for k, v in record.items():
        key_lower = k.lower().split("/")[-1]
        tokens = normalize_tokens(v)
        if any(term in key_lower for term in CLASS_KEY_TERMS) and "sub" not in key_lower:
            raw_class_values.extend(tokens)
        elif any(term in key_lower for term in SUBCLASS_KEY_TERMS):
            raw_subclass_values.extend(tokens)
        elif any(term in key_lower for term in FALLBACK_KEY_TERMS):
            fallback_text_values.extend(tokens)

    matched_classes: set[str] = set()
    for raw_cls in raw_class_values:
        matched_classes.update(_match_from_compiled(raw_cls, _CLASS_SINGLE_TOKENS, _CLASS_PHRASE_PATTERNS))

    if not matched_classes:
        for candidate_str in raw_subclass_values + fallback_text_values:
            matched_classes.update(
                _match_from_compiled(candidate_str, _CLASS_SINGLE_TOKENS, _CLASS_PHRASE_PATTERNS)
            )

    if len(matched_classes) != 1:
        return None

    canonical_class = next(iter(matched_classes))
    valid_subclasses = VEHICLE_TREE[canonical_class]
    sub_single, sub_phrases = _SUBCLASS_MATCHERS[canonical_class]

    matched_subclasses: set[str] = set()
    for text_item in raw_subclass_values + raw_class_values + fallback_text_values:
        matched_subclasses.update(_match_from_compiled(text_item, sub_single, sub_phrases))

    if len(matched_subclasses) == 1:
        canonical_subclass = next(iter(matched_subclasses))
    elif "Normal" in valid_subclasses:
        canonical_subclass = "Normal"
    else:
        canonical_subclass = "Other"

    return canonical_class, canonical_subclass, f"class={canonical_class};subclass={canonical_subclass}"


def _resolve_existing_file(raw_path: str | Path, base_dir: Path) -> Path | None:
    p = Path(raw_path)
    if p.is_file():
        return p
    candidate = base_dir / p
    return candidate if candidate.is_file() else None


def extract_audio_payload(
    record: dict,
    idx: int,
    ds_name: str,
    snapshot_dir: Path,
) -> tuple[str | Path | bytes, str, str, str] | None:
    fallback_stem = f"{ds_name}_item_{idx}"

    for k, v in record.items():
        key_lower = k.lower().split("/")[-1]
        if not any(term in key_lower for term in AUDIO_KEY_TERMS):
            continue

        if isinstance(v, (str, Path)):
            resolved = _resolve_existing_file(v, snapshot_dir)
            if resolved is not None:
                ext = resolved.suffix.lstrip(".").lower() or "unknown"
                return resolved, str(resolved), resolved.stem, ext

        elif isinstance(v, dict):
            if v.get("path"):
                resolved = _resolve_existing_file(v["path"], snapshot_dir)
                if resolved is not None:
                    ext = resolved.suffix.lstrip(".").lower() or "unknown"
                    return resolved, str(resolved), resolved.stem, ext
            if isinstance(v.get("bytes"), (bytes, bytearray)):
                mime = str(v.get("mime_type") or v.get("format") or "")
                if "/" in mime:
                    ext = (mimetypes.guess_extension(mime) or "").lstrip(".")
                else:
                    ext = mime.lstrip(".").lower()
                src_name = str(v.get("name") or fallback_stem)
                stem = Path(src_name).stem or fallback_stem
                return bytes(v["bytes"]), src_name, stem, ext or "bytes"

        elif isinstance(v, (bytes, bytearray)):
            return bytes(v), f"{ds_name}:record_{idx}", fallback_stem, "bytes"

    return None


def _log_row(
    writer: csv.DictWriter,
    source: str,
    routing: str,
    status: str,
    details: str,
    *,
    file_type: str = "",
    orig_sr: int | str = "",
    had_gt_48k: bool | str = "",
    orig_dur: float | str = "",
    final_dur: float | str = "",
    action: str = "",
    out_path: str = "",
) -> None:
    writer.writerow(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_archive_or_path": source,
            "matched_keywords_or_routing": routing,
            "original_file_type": file_type,
            "original_sample_rate": orig_sr,
            "had_higher_sr_than_48k": had_gt_48k,
            "original_duration_sec": orig_dur,
            "final_duration_sec": final_dur,
            "duration_action": action,
            "saved_output_path": out_path,
            "processing_status": status,
            "details": details,
        }
    )


def _iter_record_batches(
    ds_name: str,
    snapshot_dir: Path,
    croissant_file: Path,
) -> list[tuple[str, Iterable[dict]]]:
    local_mapping = build_local_mapping(croissant_file, snapshot_dir)
    print(f"Loading Croissant dataset '{ds_name}' from {croissant_file}")

    ds = mlc.Dataset(jsonld=str(croissant_file), mapping=local_mapping or None)
    all_rs_names = [rs.name for rs in ds.metadata.record_sets]
    target_record_sets = [name for name in all_rs_names if name and name != "default_splits"] or ["default"]

    record_batches: list[tuple[str, Iterable[dict]]] = []
    for rs_name in target_record_sets:
        try:
            record_batches.append((rs_name, list(ds.records(record_set=rs_name))))
        except mlc.GenerationError as gen_err:
            print(
                f"Croissant record generation failed for '{ds_name}' ({rs_name}): {gen_err}. "
                f"Falling back to local snapshot files in {snapshot_dir}"
            )
            record_batches.append((f"{rs_name}:local_fallback", iter_local_snapshot_records(snapshot_dir)))
            break
    return record_batches


def run_pipeline(
    hf_datasets: dict[str, DatasetConfig],
    download_root: Path,
    output_root: Path,
    log_csv_path: Path,
    tree: dict[str, list[str]],
    skip_existing_downloads: bool = True,
    enable_trimming: bool = TRIM_AUDIO,
) -> None:
    downloaded = download_datasets(
        hf_datasets=hf_datasets,
        download_root=download_root,
        skip_existing=skip_existing_downloads,
    )

    create_directory_tree(output_root, tree)
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)
    reserved_paths: set[Path] = set()

    with log_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()

        for ds_name, (snapshot_dir, croissant_file) in downloaded.items():
            source_stem = f"{ds_name}__{snapshot_dir.name}"
            record_batches = _iter_record_batches(ds_name, snapshot_dir, croissant_file)

            for rs_name, records in record_batches:
                logged_sample = False
                for idx, record in enumerate(records):
                    if not logged_sample:
                        preview = {
                            k: (f"<bytes len={len(v)}>" if isinstance(v, (bytes, bytearray)) else v)
                            for k, v in record.items()
                        }
                        print(f"  Sample record [{rs_name} #0]: {preview}")
                        logged_sample = True

                    record_source = f"{ds_name} [{snapshot_dir}] record #{idx}"
                    classification = extract_single_class_and_subclass(record)
                    if classification is None:
                        _log_row(
                            writer,
                            source=record_source,
                            routing="multi-class_or_unmatched",
                            status="skipped",
                            action="discard",
                            details="Excluded: record has multiple distinct vehicle classes or no recognized class.",
                        )
                        continue

                    canonical_class, canonical_subclass, matched_info = classification
                    extracted = extract_audio_payload(record, idx, ds_name, snapshot_dir)
                    if extracted is None:
                        _log_row(
                            writer,
                            source=record_source,
                            routing=matched_info,
                            status="error",
                            action="discard",
                            details="No readable audio file path or audio bytes found in record.",
                        )
                        continue

                    payload, source_repr, audio_stem, file_type = extracted

                    try:
                        orig_sr, orig_dur, had_gt_48k, action, y_native = check_audio_duration(
                            payload,
                            ext_hint=file_type,
                            enable_trimming=enable_trimming,
                        )

                        if action == "discard":
                            _log_row(
                                writer,
                                source=source_repr,
                                routing=matched_info,
                                file_type=file_type,
                                orig_sr=orig_sr,
                                had_gt_48k=had_gt_48k,
                                orig_dur=round(orig_dur, 4),
                                action="discard",
                                status="discarded",
                                details=(
                                    f"Discarded due to duration ({orig_dur:.3f}s outside "
                                    f"[{MIN_DURATION_SEC}s, {MAX_DURATION_SEC}s] bounds)."
                                ),
                            )
                            continue

                        if action == "trim" and enable_trimming:
                            y_window = trim_sample(y_native, sr=orig_sr, half_window_sec=TRIM_HALF_WINDOW_SEC)
                            y_final = normalize_sample_rate(y_window, orig_sr=orig_sr, target_sr=TARGET_SR)
                        elif action == "pad":
                            y_48k = normalize_sample_rate(y_native, orig_sr=orig_sr, target_sr=TARGET_SR)
                            y_final = pad_sample(y_48k, sr=TARGET_SR, target_sec=PAD_TARGET_SEC)
                        else:
                            y_final = normalize_sample_rate(y_native, orig_sr=orig_sr, target_sr=TARGET_SR)

                        out_wav = reserve_unique_wav_path(
                            dest_dir=output_root / canonical_class / canonical_subclass,
                            audio_stem=audio_stem,
                            source_stem=source_stem,
                            reserved_paths=reserved_paths,
                        )
                        final_dur = write_wav_48k_pcm24(y_final, out_wav)

                        _log_row(
                            writer,
                            source=source_repr,
                            routing=matched_info,
                            file_type=file_type,
                            orig_sr=orig_sr,
                            had_gt_48k=had_gt_48k,
                            orig_dur=round(orig_dur, 4),
                            final_dur=round(final_dur, 4),
                            action=action,
                            out_path=str(out_wav),
                            status="ok",
                            details=f"Exported {TARGET_SR}Hz PCM_24 WAV ({action}).",
                        )

                    except Exception as exc:
                        _log_row(
                            writer,
                            source=source_repr,
                            routing=matched_info,
                            file_type=file_type,
                            status="error",
                            details=f"Failed during normalization/export: {exc}",
                        )


if __name__ == "__main__":
    run_pipeline(
        hf_datasets=HF_DATASETS,
        download_root=DOWNLOAD_ROOT,
        output_root=OUTPUT_ROOT,
        log_csv_path=LOG_CSV_PATH,
        tree=VEHICLE_TREE,
        skip_existing_downloads=SKIP_EXISTING_DOWNLOADS,
        enable_trimming=TRIM_AUDIO,
    )
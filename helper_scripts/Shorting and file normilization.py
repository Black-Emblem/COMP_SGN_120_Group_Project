import csv
import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import audioread
import librosa
import numpy as np
import soundfile as sf

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SOURCE_DIR = Path(r"C:\Users\Kasta\OneDrive\Documents\TUNI\COMP.SGN.120\COMP_SGN_120_Group_Project_private\Datasets\Downloaded_datasets\final-vehicle-sounds\files\a")
OUTPUT_DIR = Path(r"C:\Users\Kasta\OneDrive\Documents\TUNI\COMP.SGN.120\COMP_SGN_120_Group_Project_private\Datasets\Class_data\c")
LOG_CSV_PATH = OUTPUT_DIR / "processing_log_final-vehicle-sounds.csv"
TARGET_SR = 48000

MIN_VALID_DURATION = 3.5
MAX_VALID_DURATION = 15.0
TARGET_MIN_DURATION = 6.0
TARGET_MAX_DURATION = 6.0
TRIM_HALF_WINDOW_SEC = 3.0  # up to 3.0s on each side of midpoint => 6.0s total
PAD_TARGET_DURATION_SEC = 5.0
FIXED_DURATION_SEC = 5.0

AUDIO_EXTENSIONS = {
    ".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac",
    ".aiff", ".aif", ".wma", ".opus", ".webm", ".caf", ".ac3"
}

# Maps normalized keyword -> destination subfolder relative to OUTPUT_DIR
# Matches your target directory structure:
#   Airplane/{Normal, Other}
#   Boat/{Normal, Other}
#   Bus/{Normal, Other}
#   Car/{Electric Vehicle, Internal Combustion, Other}
#   Helicopter/{Normal, Other}
#   Motorcycle/{Normal, Chopper, Other}
#   Train/{Metro, Overground, Tram, Other}
#   Truck/{Normal, Van, Other}
KEYWORD_TO_SUBDIR = {
    # Airplane
    "airplane_normal": Path("Airplane") / "Normal",
    "airplane": Path("Airplane") / "Normal",
    "plane": Path("Airplane") / "Other",

    # Boat
    "boat_normal": Path("Boat") / "Normal",
    "boat": Path("Boat") / "Other",

    # Bus
    "bus_normal": Path("Bus") / "Normal",
    "rpmaisbus": Path("Bus") / "Normal",
    "buss": Path("Bus") / "Normal",
    "busses": Path("Bus") / "Normal",
    "glingden": Path("Bus") / "Normal",
    "bus": Path("Bus") / "Normal",
    "buses": Path("Bus") / "Normal",
    "tour_bus": Path("Bus") / "Other",

    # Car
    "electric_vehicle": Path("Car") / "Electric Vehicle",
    "electric vehicle": Path("Car") / "Electric Vehicle",
    "ev": Path("Car") / "Electric Vehicle",
    "internal_combustion": Path("Car") / "Internal Combustion",
    "internal combustion": Path("Car") / "Internal Combustion",
    "citroen-c4-engine": Path("Car") / "Internal Combustion",
    "combustionengine": Path("Car") / "Internal Combustion",
    "hikkanen": Path("Car") / "Internal Combustion",
    "ice": Path("Car") / "Internal Combustion",
    "autot": Path("Car") / "Internal Combustion",
    "autos": Path("Car") / "Internal Combustion",
    "car": Path("Car") / "Internal Combustion",
    "carpack": Path("Car") / "Internal Combustion",
    "carsounds": Path("Car") / "Internal Combustion",
    "cars": Path("Car") / "Internal Combustion",
    "other_car": Path("Car") / "Other",

    # Helicopter
    "helicopter_normal": Path("Helicopter") / "Normal",
    "helicopter": Path("Helicopter") / "Normal",
    "heli": Path("Helicopter") / "Other",

    # Motorcycle
    "motorcycle_normal": Path("Motorcycle") / "Normal",
    "motocycles": Path("Motorcycle") / "Normal",
    "motorcycle": Path("Motorcycle") / "Normal",
    "monkey": Path("Motorcycle") / "Normal",
    "harley": Path("Motorcycle") / "Chopper",
    "Other_motorcycle": Path("Motorcycle") / "Other",

    # Train
    "metro": Path("Train") / "Metro",
    "subway": Path("Train") / "Metro",
    "train": Path("Train") / "Overground",
    "tram": Path("Train") / "Tram",
    "trams": Path("Train") / "Tram",
    "ratikka": Path("Train") / "Tram",
    "other_train": Path("Train") / "Other",

    # Truck
    "truck_normal": Path("Truck") / "Normal",
    "van": Path("Truck") / "Van",
    "vans": Path("Truck") / "Van",
    "truck": Path("Truck") / "Normal",
    "trucks": Path("Truck") / "Normal",
    "other_truck": Path("Truck") / "Other",

    # Bicycles
    "Bicycles": Path("Bicycles") / "Normal",
    "bics": Path("Bicycles") / "Normal",
    "cycles": Path("Bicycles") / "Other"

}

# Ordered longest-first so specific keywords (e.g., "electric vehicle", "metro")
# match before broader vehicle keywords (e.g., "car", "train").
SORTED_KEYWORDS = sorted(KEYWORD_TO_SUBDIR.keys(), key=len, reverse=True)


# ==============================================================================
# DURATION & NORMALIZATION HELPERS
# ==============================================================================
def checkAudioDuration(duration_sec: float) -> str:
    """
    Check audio duration against the 5-6s target and 3.5s-15.0s acceptance bounds.
    Returns one of: 'discard', 'trim', 'pad', or 'pass'.
    """
    if duration_sec > MAX_VALID_DURATION or duration_sec < MIN_VALID_DURATION:
        return "discard"
    if duration_sec > TARGET_MAX_DURATION:
        return "trim"
    if duration_sec < TARGET_MIN_DURATION:
        return "pad"
    return "pass"


def trimSample(audio: np.ndarray, sr: int, half_window_sec: float = TRIM_HALF_WINDOW_SEC) -> np.ndarray:
    """
    Locate the middle of the recording and trim anything beyond `half_window_sec`
    from the midpoint (works for both 1D mono and ND [channels, samples] arrays).
    """
    num_samples = audio.shape[-1]
    mid_idx = num_samples // 2
    half_samples = int(round(half_window_sec * sr))

    start_idx = max(0, mid_idx - half_samples)
    end_idx = min(num_samples, mid_idx + half_samples)

    return audio[..., start_idx:end_idx]


def padSample(audio: np.ndarray, sr: int, target_duration_sec: float = PAD_TARGET_DURATION_SEC) -> np.ndarray:
    """
    Locate the middle of the recording and pad with zeros to reach
    `target_duration_sec` (default 5.0s), centered around the midpoint.
    """
    target_len = int(round(target_duration_sec * sr))
    current_len = audio.shape[-1]

    if current_len >= target_len:
        return audio

    total_pad = target_len - current_len
    pad_left = total_pad // 2
    pad_right = total_pad - pad_left

    if audio.ndim == 1:
        return np.pad(audio, (pad_left, pad_right), mode="constant", constant_values=0.0)

    pad_widths = [(0, 0)] * (audio.ndim - 1) + [(pad_left, pad_right)]
    return np.pad(audio, pad_widths, mode="constant", constant_values=0.0)


def fixLength(audio: np.ndarray, sr: int, duration_sec: float = FIXED_DURATION_SEC) -> np.ndarray:
    """
    Center-crop or center-pad audio to exactly duration_sec.
    """
    target_len = int(round(duration_sec * sr))
    n = audio.shape[-1]

    if n > target_len:
        start = (n - target_len) // 2
        return audio[..., start:start + target_len]
    if n < target_len:
        return padSample(audio, sr, duration_sec)
    return audio



# ==============================================================================
# UNIVERSAL AUDIO LOADING & METADATA HELPERS
# ==============================================================================
def _load_via_audioread(audio_path: Path) -> tuple[np.ndarray, int]:
    """
    Fallback decoder using audioread (which delegates to ffmpeg/GStreamer/etc.
    on supported platforms) returning float32 array with shape (channels, samples)
    for multi-channel or (samples,) for mono, plus sample rate.
    """
    chunks: list[np.ndarray] = []
    sr: int | None = None
    channels: int | None = None

    with audioread.audio_open(str(audio_path)) as input_file:
        sr = int(input_file.samplerate)
        channels = int(input_file.channels)
        for frame in input_file:
            pcm = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
            if channels > 1:
                pcm = pcm.reshape(-1, channels).T  # (channels, frame_samples)
            chunks.append(pcm)

    if not sr or not chunks:
        raise ValueError(f"Could not decode audio stream from {audio_path}")

    if channels and channels > 1:
        audio = np.concatenate(chunks, axis=-1)
    else:
        audio = np.concatenate(chunks, axis=0)

    return audio, sr


def load_audio_any_format(audio_path: Path) -> tuple[np.ndarray, int]:
    """
    Load audio from virtually any format (WAV, FLAC, OGG, MP3, M4A, AAC, WMA,
    OPUS, AIFF, etc.) preserving channels and original sample rate.
    Returns (audio_array, sample_rate) where multi-channel has shape (channels, samples).
    """
    try:
        audio_data, loaded_sr = librosa.load(str(audio_path), sr=None, mono=False)
        if audio_data.size == 0 or loaded_sr <= 0:
            raise ValueError("Empty audio data or invalid sample rate")
        return np.asarray(audio_data, dtype=np.float32), int(loaded_sr)
    except Exception as librosa_err:
        try:
            return _load_via_audioread(audio_path)
        except Exception as audioread_err:
            raise RuntimeError(
                f"Failed to decode '{audio_path.name}' "
                f"(librosa: {librosa_err}; audioread: {audioread_err})"
            ) from audioread_err


def get_audio_metadata(audio_path: Path) -> tuple[int, float]:
    """
    Return (orig_sample_rate, orig_duration_sec) for any supported audio format.
    Tries soundfile first for speed, then librosa/audioread fallback.
    """
    try:
        info = sf.info(str(audio_path))
        sr = int(info.samplerate)
        if sr > 0 and info.frames > 0:
            return sr, float(info.frames) / sr
    except Exception:
        pass

    try:
        dur = librosa.get_duration(path=str(audio_path))
        audio_data, sr = load_audio_any_format(audio_path)
        computed_dur = float(audio_data.shape[-1]) / sr if sr > 0 else 0.0
        return sr, float(dur) if dur and dur > 0 else computed_dur
    except Exception:
        audio_data, sr = load_audio_any_format(audio_path)
        dur = float(audio_data.shape[-1]) / sr if sr > 0 else 0.0
        return sr, dur


# ==============================================================================
# ROUTING & FILENAME HELPERS
# ==============================================================================
def sanitize_name(name: str) -> str:
    """Make a string safe for use in filenames."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("_")
    return cleaned or "unnamed"


def find_keywords(text: str) -> list[str]:
    """Find matching keywords in `text` (case-insensitive)."""
    normalized = re.sub(r"[_\-]+", " ", text.lower())
    normalized = re.sub(r"\s+", " ", normalized)

    matched = []
    for kw in SORTED_KEYWORDS:
        kw_norm = re.sub(r"[_\-]+", " ", kw.lower())
        kw_norm = re.sub(r"\s+", " ", kw_norm)
        if len(kw_norm) <= 3:
            if re.search(rf"(?<![a-z0-9]){re.escape(kw_norm)}(?![a-z0-9])", normalized):
                matched.append(kw)
        else:
            if kw_norm in normalized:
                matched.append(kw)
    return matched


def resolve_destination_folder(zip_keywords: list[str], file_keywords: list[str]) -> tuple[Path, str]:
    """Route based on sound file keywords first, then zip file keywords."""
    if file_keywords:
        chosen = file_keywords[0]
        return OUTPUT_DIR / KEYWORD_TO_SUBDIR[chosen], f"file:{chosen}"

    if zip_keywords:
        chosen = zip_keywords[0]
        return OUTPUT_DIR / KEYWORD_TO_SUBDIR[chosen], f"zip:{chosen}"

    return OUTPUT_DIR / "_Unmatched", "none"


def get_unique_wav_path(dest_dir: Path, zip_stem: str, audio_stem: str, reserved_paths: set[Path]) -> Path:
    """Build a collision-free WAV path combining original audio name and zip name."""
    base_name = f"{sanitize_name(audio_stem)}__{sanitize_name(zip_stem)}"
    candidate = dest_dir / f"{base_name}.wav"
    counter = 1

    while candidate.exists() or candidate in reserved_paths:
        candidate = dest_dir / f"{base_name}_{counter}.wav"
        counter += 1

    reserved_paths.add(candidate)
    return candidate


# ==============================================================================
# AUDIO INSPECTION & NORMALIZATION
# ==============================================================================
def inspect_and_normalize_audio(
    src_audio_path: Path,
    dest_wav_path: Path,
    target_sr: int = 48000,
) -> dict:
    """
    Inspect audio metadata, check duration rules, resample to `target_sr`,
    apply trim/pad if needed, and save as 24-bit WAV when valid.
    """
    file_ext = src_audio_path.suffix.lower().lstrip(".")
    orig_sr, orig_duration_sec = get_audio_metadata(src_audio_path)
    had_higher_sr = orig_sr > target_sr

    action = checkAudioDuration(orig_duration_sec)
    if action == "discard":
        return {
            "discarded": True,
            "file_type": file_ext,
            "orig_sample_rate": orig_sr,
            "had_higher_sr_than_48k": had_higher_sr,
            "orig_duration_sec": round(orig_duration_sec, 4),
            "final_duration_sec": "",
            "duration_action": action,
            "saved_path": "",
        }

    # Load preserving channels (mono or multi-channel) across all formats
    audio_data, loaded_sr = load_audio_any_format(src_audio_path)

    # Recompute duration from actual decoded samples if metadata was missing/approximate
    if orig_duration_sec <= 0 and loaded_sr > 0:
        orig_duration_sec = float(audio_data.shape[-1]) / loaded_sr
        action = checkAudioDuration(orig_duration_sec)
        if action == "discard":
            return {
                "discarded": True,
                "file_type": file_ext,
                "orig_sample_rate": loaded_sr,
                "had_higher_sr_than_48k": loaded_sr > target_sr,
                "orig_duration_sec": round(orig_duration_sec, 4),
                "final_duration_sec": "",
                "duration_action": action,
                "saved_path": "",
            }

    if loaded_sr != target_sr:
        audio_data = librosa.resample(
            audio_data,
            orig_sr=loaded_sr,
            target_sr=target_sr,
            res_type="soxr_hq",
        )

    audio_data = fixLength(audio_data, target_sr)

    # Prevent clipping when writing float32 -> PCM_24
    peak = float(np.max(np.abs(audio_data))) if audio_data.size > 0 else 0.0
    if peak > 1.0:
        audio_data = audio_data / peak

    final_samples = audio_data.shape[-1]
    final_duration_sec = final_samples / target_sr

    # soundfile expects (samples, channels) for 2D arrays
    data_to_write = audio_data.T if audio_data.ndim == 2 else audio_data

    dest_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_wav_path), data_to_write, target_sr, subtype="PCM_24")

    return {
        "discarded": False,
        "file_type": file_ext,
        "orig_sample_rate": orig_sr or loaded_sr,
        "had_higher_sr_than_48k": had_higher_sr,
        "orig_duration_sec": round(orig_duration_sec, 4),
        "final_duration_sec": round(final_duration_sec, 4),
        "duration_action": action,
        "saved_path": str(dest_wav_path),
    }


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def process_archives(source_dir: Path, log_csv_path: Path) -> None:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    log_csv_path.parent.mkdir(parents=True, exist_ok=True)
    reserved_paths: set[Path] = set()
    log_rows: list[dict] = []

    zip_files = sorted(p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".zip")

    for zip_path in zip_files:
        zip_keywords = find_keywords(zip_path.stem)

        try:
            with tempfile.TemporaryDirectory() as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(tmp_dir)

                audio_files = [
                    p for p in tmp_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith("._")
                ]

                if not audio_files:
                    log_rows.append({
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "zip_file": str(zip_path),
                        "zip_keywords": ", ".join(zip_keywords) or "none",
                        "source_audio_name": "",
                        "file_keywords": "",
                        "matched_source": "",
                        "file_type": "",
                        "orig_sample_rate": "",
                        "had_higher_sr_than_48k": "",
                        "orig_duration_sec": "",
                        "final_duration_sec": "",
                        "duration_action": "",
                        "saved_path": "",
                        "status": "skipped_no_audio_in_zip",
                        "details": "No supported audio files found inside archive.",
                    })
                    continue

                for audio_path in sorted(audio_files):
                    file_keywords = find_keywords(audio_path.stem)
                    dest_dir, matched_source = resolve_destination_folder(zip_keywords, file_keywords)
                    out_wav_path = get_unique_wav_path(dest_dir, zip_path.stem, audio_path.stem, reserved_paths)

                    try:
                        result = inspect_and_normalize_audio(audio_path, out_wav_path, TARGET_SR)
                        if result["discarded"]:
                            reserved_paths.discard(out_wav_path)
                            status = "discarded_duration"
                            details = (
                                f"Duration {result['orig_duration_sec']}s outside "
                                f"[{MIN_VALID_DURATION}s, {MAX_VALID_DURATION}s]"
                            )
                        else:
                            status = "converted_and_saved"
                            details = f"Action: {result['duration_action']}"

                        log_rows.append({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "zip_file": str(zip_path),
                            "zip_keywords": ", ".join(zip_keywords) or "none",
                            "source_audio_name": audio_path.name,
                            "file_keywords": ", ".join(file_keywords) or "none",
                            "matched_source": matched_source,
                            "file_type": result["file_type"],
                            "orig_sample_rate": result["orig_sample_rate"],
                            "had_higher_sr_than_48k": result["had_higher_sr_than_48k"],
                            "orig_duration_sec": result["orig_duration_sec"],
                            "final_duration_sec": result["final_duration_sec"],
                            "duration_action": result["duration_action"],
                            "saved_path": result["saved_path"],
                            "status": status,
                            "details": details,
                        })
                    except Exception as audio_err:
                        reserved_paths.discard(out_wav_path)
                        log_rows.append({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "zip_file": str(zip_path),
                            "zip_keywords": ", ".join(zip_keywords) or "none",
                            "source_audio_name": audio_path.name,
                            "file_keywords": ", ".join(file_keywords) or "none",
                            "matched_source": matched_source,
                            "file_type": audio_path.suffix.lower().lstrip("."),
                            "orig_sample_rate": "",
                            "had_higher_sr_than_48k": "",
                            "orig_duration_sec": "",
                            "final_duration_sec": "",
                            "duration_action": "",
                            "saved_path": "",
                            "status": "error_audio_processing",
                            "details": str(audio_err),
                        })

        except zipfile.BadZipFile as zip_err:
            log_rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "zip_file": str(zip_path),
                "zip_keywords": ", ".join(zip_keywords) or "none",
                "source_audio_name": "",
                "file_keywords": "",
                "matched_source": "",
                "file_type": "zip",
                "orig_sample_rate": "",
                "had_higher_sr_than_48k": "",
                "orig_duration_sec": "",
                "final_duration_sec": "",
                "duration_action": "",
                "saved_path": "",
                "status": "error_bad_zip",
                "details": str(zip_err),
            })

    fieldnames = [
        "timestamp",
        "zip_file",
        "zip_keywords",
        "source_audio_name",
        "file_keywords",
        "matched_source",
        "file_type",
        "orig_sample_rate",
        "had_higher_sr_than_48k",
        "orig_duration_sec",
        "final_duration_sec",
        "duration_action",
        "saved_path",
        "status",
        "details",
    ]

    with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"Done. Processed {len(zip_files)} zip archive(s). Log written to: {log_csv_path}")


if __name__ == "__main__":
    process_archives(SOURCE_DIR, LOG_CSV_PATH)
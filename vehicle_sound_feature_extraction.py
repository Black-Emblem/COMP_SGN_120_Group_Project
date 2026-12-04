import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
from pandas.core import sample
from pathlib import Path
import random
import time
import sounddevice as sd
import gc
from tqdm import tqdm

"""
Dataset naming breakdown:
a == samples from students found in freesound.org
b == samples that we have recorded
c == third-party datasets

a.b == combination of datasets a and b
c1 == part 1 of dataset c
"""

def load_wav_files(dir_path: Path):
    """
    Recursively scans a directory for WAV audio files, parses class and subclass hierarchies from directory structure, and loads audio waveforms.

    :param dir_path: str | Path, path to the root directory containing dataset audio files
    :return: tuple (df, label_maps):
        - df (pd.DataFrame): DataFrame containing columns 'path', 'waveform', 'sr', 'class_name', 'class_idx', 'subclass_name', 'subclass_idx'
        - label_maps (dict): Dictionary mapping class/subclass names to indices and vice versa
    """
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    wav_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
    )

    discovered_classes: set[str] = set()
    discovered_subclasses: set[str] = set()
    parsed_entries: list[tuple[Path, str, str]] = []

    for wav_path in wav_files:
        rel_parts = wav_path.relative_to(root).parts[:-1]

        if len(rel_parts) >= 2:
            class_name = rel_parts[0]
            subclass_name = "/".join(rel_parts[1:])
        elif len(rel_parts) == 1:
            class_name = rel_parts[0]
            subclass_name = "Other"
        else:
            class_name = "Other"
            subclass_name = "Other"

        full_subclass = f"{class_name}:{subclass_name}"
        discovered_classes.add(class_name)
        discovered_subclasses.add(full_subclass)
        parsed_entries.append((wav_path, class_name, full_subclass))

    classes = sorted(discovered_classes)
    subclasses = sorted(discovered_subclasses)

    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    subclass_to_idx = {sub: idx for idx, sub in enumerate(subclasses)}

    # Second pass: load audio and attach dynamic indices
    records = []
    total_files = len(parsed_entries)
    with tqdm(total=total_files, desc="Loading WAV files", unit="record") as pbar:
        for wav_path, class_name, full_subclass in parsed_entries:
            waveform, sr = librosa.load(wav_path, sr=None, mono=True)
            records.append({
                "path": str(wav_path),
                "waveform": waveform.astype(np.float32),
                "sr": sr,
                "class_name": class_name,
                "class_idx": class_to_idx[class_name],
                "subclass_name": full_subclass,
                "subclass_idx": subclass_to_idx[full_subclass],
            })
            pbar.update(1)
            pbar.set_postfix({"remaining": total_files - pbar.n})

    df = pd.DataFrame(records)
    label_maps = {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": {idx: cls for cls, idx in class_to_idx.items()},
        "subclasses": subclasses,
        "subclass_to_idx": subclass_to_idx,
        "idx_to_subclass": {idx: sub for sub, idx in subclass_to_idx.items()},
    }

    return df, label_maps

def analyse_classes_and_sample_count(df, label_maps):
    """
    Prints summary statistics of audio classes and subclasses along with sample counts and hierarchical breakdown.

    :param df: pd.DataFrame, dataset DataFrame containing class and subclass metadata
    :param label_maps: dict, dictionary containing class and subclass mapping metadata
    """
    total_samples = len(df)
    print(f"Total samples: {total_samples}")

    class_counts = df["class_name"].value_counts().to_dict()
    subclass_counts = df["subclass_name"].value_counts().to_dict()

    classes = label_maps.get("classes") or sorted(class_counts.keys())
    subclasses = label_maps.get("subclasses") or sorted(subclass_counts.keys())
    class_to_idx = label_maps.get("class_to_idx", {})
    subclass_to_idx = label_maps.get("subclass_to_idx", {})

    print("\n=== Classes ===")
    for cls in classes:
        count = class_counts.get(cls, 0)
        idx_str = f" [idx={class_to_idx[cls]}]" if cls in class_to_idx else ""
        print(f"  {cls}{idx_str}: {count}")

    print("\n=== Subclasses ===")
    for sub in subclasses:
        count = subclass_counts.get(sub, 0)
        idx_str = f" [idx={subclass_to_idx[sub]}]" if sub in subclass_to_idx else ""
        print(f"  {sub}{idx_str}: {count}")

    print("\n=== Hierarchy Breakdown ===")
    for cls in classes:
        cls_count = class_counts.get(cls, 0)
        cls_subs = [sub for sub in subclasses if sub.startswith(f"{cls}:")]
        print(f"  {cls} ({cls_count} samples)")
        for sub in cls_subs:
            sub_label = sub.split(":", 1)[1]
            print(f"    └── {sub_label} ({sub}): {subclass_counts.get(sub, 0)}")

def compute_cqt_spectrogram_specific(waveform: np.ndarray, sr: int = 48000):
    """
    Computes the Constant-Q transform (CQT) spectrogram in decibels (dB) for a given audio waveform.

    :param waveform: np.ndarray, 1D audio sample array
    :param sr: int, sample rate in Hz (default: 48000)
    :return: np.ndarray, CQT spectrogram in dB (float32)
    """

    cqt_complex = librosa.cqt(
        y = waveform,
        sr = sr,
        hop_length = 512,
        fmin = librosa.note_to_hz("C1"),
        n_bins = 84,
        bins_per_octave = 12,
    )
    cqt_mag = np.abs(cqt_complex)
    cqt_db = librosa.amplitude_to_db(cqt_mag, ref=np.max)
    return cqt_db.astype(np.float32)

def compute_cqt_batch(df: pd.DataFrame):
    sr = 48000
    cqt_list: list[np.ndarray] = []
    total_rows = len(df)
    with tqdm(total=total_rows, desc="Computing CQT", unit="record") as pbar:
        for _, row in df.iterrows():
            cqt_complex = librosa.cqt(
                y = row.waveform,
                sr = sr,
                hop_length = 512,
                fmin = librosa.note_to_hz("C1"),
                n_bins = 84,
                bins_per_octave = 12,
            )
            cqt_mag = np.abs(cqt_complex)
            cqt_db = librosa.amplitude_to_db(cqt_mag, ref=np.max)
            cqt_list.append(cqt_db.astype(np.float32))
            pbar.update(1)
            pbar.set_postfix({"remaining": total_rows - pbar.n})
    out_df = df.copy()
    out_df["cqt"] = cqt_list
    return out_df

def plot_cqt_spectrogram(cqt_db: np.ndarray, sr: int = 48000, title: str = "Constant-Q Spectrogram"):
    """
    Displays and visualizes a Constant-Q transform (CQT) spectrogram with musical pitch scale on y-axis and time on x-axis.

    :param cqt_db: np.ndarray, CQT spectrogram magnitude in dB
    :param sr: int, sample rate in Hz (default: 48000)
    :param title: str, title of the plot (default: 'Constant-Q Spectrogram')
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        cqt_db,
        sr = sr,
        hop_length = 512,
        fmin = librosa.note_to_hz("C1"),
        bins_per_octave = 12,
        x_axis = "time",
        y_axis = "cqt_note",
        ax = ax,
    )
    fig.colorbar(img, ax = ax, format="%+2.0f dB")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()

def mfcc_batch(df: pd.DataFrame):
    """
    Computes Mel-Frequency Cepstral Coefficients (MFCCs) for each audio waveform in the DataFrame.

    :param df: pd.DataFrame, DataFrame containing 'waveform' and 'sr' columns
    :return: pd.DataFrame, copy of input DataFrame with an added 'mfcc' column
    """
    mfcc_list: list[np.ndarray] = []
    total_rows = len(df)
    with tqdm(total=total_rows, desc="Computing MFCCs", unit="record") as pbar:
        for row in df.itertuples(index=False):
            mfcc = librosa.feature.mfcc(
                y=np.asarray(row.waveform, dtype=np.float32),
                sr=int(row.sr),
            ).astype(np.float32)
            mfcc_list.append(mfcc)
            pbar.update(1)
            pbar.set_postfix({"remaining": total_rows - pbar.n})

    out_df = df.copy()
    out_df["mfcc"] = mfcc_list
    return out_df

def mfcc_specific(waveform: np.ndarray, sr: int):
    mfcc = librosa.feature.mfcc(
        y=np.asarray(waveform, dtype=np.float32),
        sr=int(sr),
    ).astype(np.float32)
    return mfcc

def plot_mfcc(row):
    """
    Plots the Mel-Frequency Cepstral Coefficients (MFCCs) for a single audio sample row.

    :param row: pd.Series or dict-like, sample row containing 'mfcc', 'sr', and 'subclass_name'
    """
    mfcc = row["mfcc"]
    sr = int(row["sr"])
    label = row["subclass_name"]

    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(mfcc, sr=sr, x_axis="time", ax=ax)
    ax.set(title=f"MFCCs — {label}", ylabel="MFCC Coefficient")
    fig.colorbar(img, ax=ax, format="%+2.f")
    plt.tight_layout()
    plt.show()

def stft_mag_batch(df: pd.DataFrame):
    n_fft = 4096
    hop_length = 512

    stft_list: list[np.ndarray] = []
    total_rows = len(df)
    with tqdm(total=total_rows, desc="Computing STFT", unit="record") as pbar:
        for _, row in df.iterrows():
            stft = librosa.stft(row.waveform, n_fft=n_fft, hop_length=hop_length)
            amplitude = np.abs(stft)
            #adding some small value in case the amplitude is 0, which
            #causes the log to be undefined
            amplitude_db = 20 * np.log10(amplitude + 1e-10)
            stft_list.append(amplitude_db)
            pbar.update(1)
            pbar.set_postfix({"remaining": total_rows - pbar.n})

    out_df = df.copy()
    out_df["stft"] = stft_list
    return out_df

def log_mel_batch(df: pd.DataFrame):
    sr = 48000

    log_mel_list: list[np.ndarray] = []
    total_rows = len(df)
    with tqdm(total=total_rows, desc="Computing Log-mel", unit="record") as pbar:
        for _, row in df.iterrows():
            mel_spectrogram = librosa.feature.melspectrogram(y=row.waveform, sr=sr, n_fft=2048, hop_length=512, n_mels=64)
            log_mel_spectrogram = librosa.power_to_db(mel_spectrogram)
            log_mel_list.append(log_mel_spectrogram)
            pbar.update(1)
            pbar.set_postfix({"remaining": total_rows - pbar.n})

    out_df = df.copy()
    out_df["log_mel"] = log_mel_list
    return out_df


def stft_mag_spectrogram(waveform, sr=48000, n_fft=4096, hop_length=512):
    """
    computes the Short time fourier transform

    :param waveform: np.ndarray, audio samples
    :param sr: int, sampling rate in Hz
    :param n_fft: int, number of the DFT elements
    :param hop_length: int, the legth between two consecutive frames
    :return: np.ndarray, shape( 1+nfft // 2, n_frames)
    """
    stft = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length)
    amplitude = np.abs(stft)
    #adding some small value in case the amplitude is 0, which
    #causes the log to be undefined
    amplitude_db = 20 * np.log10(amplitude + 1e-10)

    return amplitude_db

def log_mel(wave_form, sr=48000):
    """
    Log-mel spectrogram of a waveform

    :param wave_form: 1D numpy array, audio samples
    :param sr: int, sampling rate in Hz
    :return: log-mel spectrogram shape(n_mels, number of frames) in dB
    """
    mel_spectrogram = librosa.feature.melspectrogram(y=wave_form, sr=sr,
                                                     n_fft=2048,
                                                     hop_length=512,n_mels=64)
    log_mel_spectrogram = librosa.power_to_db(mel_spectrogram)

    return log_mel_spectrogram

def zrc_batch(df: pd.DataFrame):
    """
    Computes Zero-Crossing Rate (ZCR) for each audio waveform in the DataFrame.

    :param df: pd.DataFrame, DataFrame containing 'waveform' column
    :return: pd.DataFrame, copy of input DataFrame with an added 'zrc' column
    """
    zrc_list: list[np.ndarray] = []
    total_rows = len(df)
    with tqdm(total=total_rows, desc="Computing ZCR", unit="record") as pbar:
        for _, row in df.iterrows():
            zcr = librosa.feature.zero_crossing_rate(y=row.waveform)
            zrc_list.append(zcr.astype(np.float32))
            pbar.update(1)
            pbar.set_postfix({"remaining": total_rows - pbar.n})

    out_df = df.copy()
    out_df["zrc"] = zrc_list
    return out_df

def zrc(waveform: np.ndarray):
    """
    Computes the Zero-Crossing Rate (ZCR) of an audio signal.

    :param waveform: np.ndarray, audio waveform
    :return: np.ndarray, zero-crossing rate of the audio signal
    """
    return librosa.feature.zero_crossing_rate(y=waveform).astype(np.float32)

def fourier_frequency_analysis(waveform: np.ndarray, sr: int = 48000, n_fft: int | None = None) -> dict:
    """
    Performs Fourier frequency analysis on a single audio waveform using 1D Fast Fourier Transform (FFT).

    Computes:
    - frequencies (Hz) for the positive half-spectrum
    - magnitude_spectrum (linear amplitude)
    - magnitude_db (logarithmic amplitude in dB)
    - peak_freq (frequency in Hz with maximum magnitude)
    - mean_freq / spectral_centroid (energy-weighted center frequency)
    - spectral_spread (standard deviation around spectral centroid)
    - spectral_rolloff (frequency below which 85% of spectral energy lies)

    :param waveform: np.ndarray, 1D audio sample array
    :param sr: int, sample rate in Hz (default: 48000)
    :param n_fft: int | None, number of FFT points. If None, uses len(waveform).
    :return: dict containing frequency analysis results and summary metrics
    """
    y = np.asarray(waveform, dtype=np.float32)
    N = len(y)
    if N == 0:
        return {
            "frequencies": np.array([], dtype=np.float32),
            "magnitude": np.array([], dtype=np.float32),
            "magnitude_db": np.array([], dtype=np.float32),
            "peak_frequency_hz": 0.0,
            "spectral_centroid_hz": 0.0,
            "spectral_spread_hz": 0.0,
            "spectral_rolloff_hz": 0.0,
        }

    fft_size = n_fft if n_fft is not None else N
    # Compute 1D Fourier Transform (real-valued FFT)
    fft_vals = np.fft.rfft(y, n=fft_size)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sr).astype(np.float32)

    # Magnitude spectrum normalized by number of points
    mag = (np.abs(fft_vals) * 2.0 / N).astype(np.float32)
    if len(mag) > 0:
        mag[0] /= 2.0  # DC component is not doubled
        if fft_size % 2 == 0 and len(mag) == (fft_size // 2 + 1):
            mag[-1] /= 2.0  # Nyquist component if present

    # dB scale relative to max or small epsilon
    mag_db = 20.0 * np.log10(mag + 1e-10)

    # Peak frequency
    peak_idx = int(np.argmax(mag)) if len(mag) > 0 else 0
    peak_freq = float(freqs[peak_idx]) if len(freqs) > 0 else 0.0

    # Spectral centroid (weighted mean frequency)
    mag_sum = float(np.sum(mag))
    if mag_sum > 1e-10:
        centroid = float(np.sum(freqs * mag) / mag_sum)
        # Spectral spread
        spread = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * mag) / mag_sum))
        # Spectral rolloff (85% energy cutoff)
        cum_mag = np.cumsum(mag)
        rolloff_idx = int(np.searchsorted(cum_mag, 0.85 * mag_sum))
        rolloff_idx = min(rolloff_idx, len(freqs) - 1)
        rolloff = float(freqs[rolloff_idx])
    else:
        centroid = 0.0
        spread = 0.0
        rolloff = 0.0

    return {
        "frequencies": freqs,
        "magnitude": mag,
        "magnitude_db": mag_db.astype(np.float32),
        "peak_frequency_hz": peak_freq,
        "spectral_centroid_hz": centroid,
        "spectral_spread_hz": spread,
        "spectral_rolloff_hz": rolloff,
    }

def analyze_frequency_content_fourier(df: pd.DataFrame, n_fft: int | None = None) -> pd.DataFrame:
    """
    Analyzes the frequency content of each entry in the DataFrame using Fourier Transform.

    Iterates through each row in the DataFrame, computes the Fourier frequency spectrum and key
    spectral metrics (peak frequency, spectral centroid, spectral spread, spectral rolloff) from
    the waveform and sample rate, and adds them to a copy of the DataFrame.

    Added columns:
    - 'fourier_analysis': dict containing frequencies, magnitude, magnitude_db, and summary metrics
    - 'fourier_peak_freq': peak frequency in Hz
    - 'fourier_centroid': spectral centroid (weighted mean frequency) in Hz
    - 'fourier_rolloff': 85% spectral rolloff frequency in Hz

    :param df: pd.DataFrame, dataset DataFrame containing 'waveform' and optional 'sr' column
    :param n_fft: int | None, optional fixed FFT window size (defaults to waveform length per entry)
    :return: pd.DataFrame, copy of df with Fourier analysis results added
    """
    total_rows = len(df)
    analysis_list = []
    peak_freqs = []
    centroids = []
    rolloffs = []

    with tqdm(total=total_rows, desc="Analyzing frequency content (Fourier)", unit="record") as pbar:
        for row in df.itertuples():
            waveform = getattr(row, "waveform")
            sr = int(getattr(row, "sr", 48000))
            res = fourier_frequency_analysis(waveform=waveform, sr=sr, n_fft=n_fft)

            analysis_list.append(res)
            peak_freqs.append(res["peak_frequency_hz"])
            centroids.append(res["spectral_centroid_hz"])
            rolloffs.append(res["spectral_rolloff_hz"])

            pbar.update(1)
            pbar.set_postfix({"remaining": total_rows - pbar.n})

    out_df = df.copy()
    out_df["fourier_analysis"] = analysis_list
    out_df["fourier_peak_freq"] = peak_freqs
    out_df["fourier_centroid"] = centroids
    out_df["fourier_rolloff"] = rolloffs
    return out_df

# Alias matching the batch naming pattern in vehicle_sound_feature_extraction
fourier_batch = analyze_frequency_content_fourier

def plot_fourier_spectrum(analysis_result: dict, title: str = "Fourier Frequency Spectrum", max_freq: float | None = None):
    """
    Plots the Fourier frequency magnitude spectrum (linear or dB).

    :param analysis_result: dict, dictionary returned by fourier_frequency_analysis
    :param title: str, title of the plot
    :param max_freq: float | None, maximum frequency (Hz) to display on x-axis
    """
    freqs = analysis_result["frequencies"]
    mag = analysis_result["magnitude"]
    peak_freq = analysis_result.get("peak_frequency_hz", 0.0)
    centroid = analysis_result.get("spectral_centroid_hz", 0.0)

    if max_freq is not None:
        mask = freqs <= max_freq
        freqs = freqs[mask]
        mag = mag[mask]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freqs, mag, color="b", lw=1, label="Magnitude")
    ax.axvline(peak_freq, color="r", linestyle="--", alpha=0.7, label=f"Peak: {peak_freq:.1f} Hz")
    ax.axvline(centroid, color="g", linestyle=":", alpha=0.7, label=f"Centroid: {centroid:.1f} Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_spectrogram(waveform, feature_name, sr=48000, hop_length=512):
    """
    Plots spectrogram for the selected audio feature

    :param waveform: np.ndarray, 1D numpy array of audio samples
    :param feature_name: str, name of the feature to analyze
    :param sr: int, sample rate in Hz
    :param hop_length: int, the length between two consecutive frames
    """
    # dict containing names of feature extraction functions & their y_axis type
    FEATURES = {
        "log_mel": (log_mel, "mel"),
        "stft": (stft_mag_spectrogram, "mag"),
        # .....the other features & function names should be added here....
    }

    function_name, y_axis = FEATURES[feature_name]  #the function to use & y_axis type

    spectrogram = function_name(waveform, sr=sr)
    plt.figure()

    image = librosa.display.specshow(spectrogram, sr=sr, hop_length=hop_length,
                             x_axis="time", y_axis=y_axis,
                             )
    plt.colorbar(image, format="%+2.0f dB") #tells which colors are high & which are low values
    plt.title(feature_name)

    plt.show()
    plt.close()

def play_samples_by_class(df):
    """
    Randomly selects and plays back a subset of audio samples for each class in the dataset using sounddevice.

    :param df: pd.DataFrame, dataset DataFrame containing 'class_name', 'subclass_name', 'waveform', 'sr', and 'path'
    """
    if df.empty:
        print("No audio files found to play.")
        return

    samples_per_class= 3
    rng = random.Random()

    for class_name, group in df.groupby("class_name", sort=True):
        n_to_pick = min(samples_per_class, len(group))
        if n_to_pick < samples_per_class:
            print(
                f"[{class_name}] Only {len(group)} sample(s) available; playing {n_to_pick}."
            )

        sampled_indices = rng.sample(list(group.index), k=n_to_pick)
        sampled_rows = df.loc[sampled_indices]

        for row in sampled_rows.itertuples():
            print(f"Playing [{row.class_name} | {row.subclass_name}]: {Path(row.path).name}")
            sd.play(row.waveform, samplerate=row.sr)
            sd.wait()
            time.sleep(0.25)

def create_classification_images(df: pd.DataFrame, label_maps: set, compute_img: bool, pass_updated_df: bool, save_img: bool, save_location: Path, batch_size: int = 50, cmap_type: str = "gray"):
    sr = 48000
    cqt_list = []
    mfcc_list = []
    stft_list = []
    log_mel_list = []
    zrc_list = []

    total_rows = len(df)
    with tqdm(total=total_rows, desc="Creating classification images", unit="record") as pbar:
        for start_idx in range(0, total_rows, batch_size):
            batch_df = df.iloc[start_idx : start_idx + batch_size]
            for _, row in batch_df.iterrows():
                waveform = row["waveform"]
                class_name = row["class_name"]
                subclass_name = row["subclass_name"]
                file_name = Path(row["path"]).name
                audio_stem = Path(row["path"]).stem
                subclass_folder = subclass_name.split(":", 1)[1] if ":" in str(subclass_name) else str(subclass_name)

                if compute_img:
                    features = {
                        "cqt": lambda ax: librosa.display.specshow(
                            row.cqt,
                            sr=sr,
                            hop_length=512,
                            fmin=librosa.note_to_hz("C1"),
                            cmap=cmap_type,
                            ax=ax,
                        ),
                        "mfcc": lambda ax: librosa.display.specshow(
                            row.mfcc,
                            sr=sr,
                            cmap=cmap_type,
                            ax=ax,
                        ),
                        "stft": lambda ax: librosa.display.specshow(
                            row.stft,
                            sr=sr,
                            cmap=cmap_type,
                            ax=ax,
                        ),
                        "log_mel": lambda ax: librosa.display.specshow(
                            row.log_mel,
                            sr=sr,
                            cmap=cmap_type,
                            ax=ax,
                        ),
                        "zrc": lambda ax: librosa.display.specshow(
                            np.repeat(row.zrc, 64, axis=0) if row.zrc.ndim == 2 and row.zrc.shape[0] == 1 else row.zrc,
                            sr=sr,
                            cmap=cmap_type,
                            ax=ax,
                        ),
                    }

                    rendered_imgs = {}
                    for feat_name, plot_fn in features.items():
                        fig, ax = plt.subplots()
                        plot_fn(ax)

                        out_file_path = None
                        if save_img and save_location is not None:
                            out_dir = Path(save_location) / class_name / subclass_folder / feat_name
                            out_dir.mkdir(parents=True, exist_ok=True)
                            out_file = out_dir / f"{audio_stem}_{feat_name}.png"
                            fig.savefig(out_file, format="png", bbox_inches="tight")
                            out_file_path = str(out_file)

                        rendered_imgs[feat_name] = out_file_path

                        fig.clf()
                        plt.close(fig)
                        del fig, ax

                    if pass_updated_df:
                        cqt_list.append(rendered_imgs["cqt"])
                        mfcc_list.append(rendered_imgs["mfcc"])
                        stft_list.append(rendered_imgs["stft"])
                        log_mel_list.append(rendered_imgs["log_mel"])
                        zrc_list.append(rendered_imgs["zrc"])

                pbar.update(1)
                pbar.set_postfix({"remaining": total_rows - pbar.n})

            plt.close("all")
            gc.collect()

    if pass_updated_df and compute_img:
        out_df = df.copy()
        out_df["cqt"] = cqt_list
        out_df["mfcc"] = mfcc_list
        out_df["stft"] = stft_list
        out_df["log_mel"] = log_mel_list
        out_df["zrc"] = zrc_list
        return out_df

    return None

def load_classification_images(df: pd.DataFrame, save_location: Path | str, image_type: str | list[str] = "all") -> pd.DataFrame:
    """
    Loads file paths of classification images generated in a previous run into a copy of the DataFrame.

    :param df: pd.DataFrame containing 'class_name', 'subclass_name', 'path'
    :param save_location: str | Path, root directory where images were saved
    :param image_type: str | list[str], feature type to load ('cqt', 'mfcc', 'stft', 'log_mel', 'zrc', or 'all')
    :param batch_size: int, optional batch size parameter for compatibility
    :return: pd.DataFrame, copy of df with added image path column(s)
    """
    save_dir = Path(save_location)
    all_features = ["cqt", "mfcc", "stft", "log_mel", "zrc"]

    if isinstance(image_type, str):
        feats = all_features if image_type.lower() == "all" else [image_type.lower()]
    else:
        feats = [f.lower() for f in image_type]

    invalid = [f for f in feats if f not in all_features]
    if invalid:
        raise ValueError(f"Invalid image type(s): {invalid}. Valid options: {all_features} or 'all'")

    out_df = df.copy()
    feature_paths = {feat: [] for feat in feats}
    total_rows = len(df)

    with tqdm(total=total_rows, desc="Loading classification images", unit="record") as pbar:
        for row in df.itertuples():
            class_name = str(row.class_name)
            subclass_name = str(row.subclass_name)
            subclass_folder = subclass_name.split(":", 1)[1] if ":" in subclass_name else subclass_name
            audio_stem = Path(row.path).stem

            for feat in feats:
                img_file = save_dir / class_name / subclass_folder / feat / f"{audio_stem}_{feat}.png"
                feature_paths[feat].append(str(img_file) if img_file.exists() else None)

            pbar.update(1)
            pbar.set_postfix({"remaining": total_rows - pbar.n})

    for feat in feats:
        out_df[feat] = feature_paths[feat]

    return out_df

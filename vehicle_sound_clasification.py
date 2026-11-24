import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlcroissant import Dataset
import librosa
import torch
from pandas.core import sample
from pathlib import Path
from torch import nn
import torch.multiprocessing
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from torchsummary import summary
import torchvision
from tqdm.auto import tqdm
from timeit import default_timer as timer
import random
import time
import sounddevice as sd


def load_wav_files(dir_path: str | Path):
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

def load_vehicle_sounds_classification_dataset_dataset():
    pass

def load_final_vehicle_sounds_dataset():
    pass

def log_mel(wave_form, sr):
    """
    Log-mel spectrogram of a waveform

    :param wave_form: 1D numpy array, audio samples
    :param sr: int, sampling rate in Hz
    :return: log-mel spectrogram
    """
    mel_spectrogram = librosa.feature.melspectrogram(y=wave_form, sr=sr,
                                                     n_fft=2048,
                                                     hop_length=512,n_mels=64)

    log_mel_spectrogram = librosa.power_to_db(mel_spectrogram)

    return log_mel_spectrogram

def play_samples_by_class(df):
    if df.empty:
        print("No audio files found to play.")
        return

    samples_per_class= 3,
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

def main():

    df, _ = load_wav_files(r"C:\Users\Kasta\OneDrive\Documents\TUNI\COMP.SGN.120\COMP_SGN_120_Group_Project_private\Datasets\Class_data\a")
    play_samples_by_class(df)


if __name__ == "__main__":
    main()
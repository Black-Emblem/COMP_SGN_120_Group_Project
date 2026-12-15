"""
Prepares the data for CNN by:
-dividing data to train & validation from one folder & test data from another folder
-standardizing the data
-making batches
"""

import numpy as np
import pandas as pd
from vehicle_sound_feature_extraction import load_wav_files, log_mel
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path


def build_xy(df, feature_func):
    """
    Builds the input array X and label array Y from a DataFrame.

    :param df: pd.DataFrame, columns 'waveform', 'sr' and 'class_idx'
    :param feature_func: callable, feature_func(waveform, sr) -> 2D array
    :return: tuple (X, Y):
        - X: np.ndarray, shape (n_clips, n_freq, n_frames)
        - Y: np.ndarray, shape (n_clips,), integer class labels
    """
    features = []
    for i in range(len(df)):
        w = df["waveform"].iloc[i]
        sr = df["sr"].iloc[i]

        #make all recordings 6s long
        target = 6 * sr
        w = w[:target]                              #cut longer clips

        if len(w) < target:                         #pad shorter clips
            w = np.pad(w, (0, target-len(w)))

        features.append(feature_func(w, sr))

    X = np.stack(features, axis=0)      #stacking spectrograms on top of each other

    class_to_idx = {"Car": 0, "Truck": 1}

    Y = df["class_name"].map(class_to_idx).to_numpy()   # Car=0 and Truck=1

    return X, Y


def standardize_data(X_train, X_val, X_test):
    """
    standardizes the dataset using standardization formula

    :param X_train: np.ndarray, training features
    :param X_val: np.ndarray, validation features
    :param X_test: np.ndarray, test features
    :return: X_train_sta, X_val_sta, X_test_sta (standardized), mean, std
    """
    mean = X_train.mean()
    std = X_train.std()

    X_train_sta = (X_train - mean) / (std + 1e-8)    #standardized X_train
    X_val_sta = (X_val - mean) / (std + 1e-8)
    X_test_sta = (X_test - mean) / (std + 1e-8)

    return  X_train_sta, X_val_sta, X_test_sta, mean, std


def make_batches(X, Y, batch_size=32, shuffle=False):
    """
    Makes mini-batches of data for the CNN.

    :param X: np.ndarray, features, shape (n_clips, n_freq, n_frames)
    :param Y: np.ndarray, integer labels, shape (n_clips,)
    :param batch_size: int, clips per batch
    :param shuffle: bool, True for training data only
    :return: DataLoader yielding (X, Y) batches, X shape (batch, 1, n_freq, n_frames)
    """
    X_t = torch.tensor(X[:, np.newaxis, :, :], dtype=torch.float32)
    Y_t = torch.tensor(Y, dtype=torch.long)

    return DataLoader(TensorDataset(X_t, Y_t),
                      batch_size=batch_size, shuffle=shuffle)


def load_xy(path):
    """
    Loads the wav files in a folder, keeps Car and Truck, and extracts log-mel features.

    :param path: str or Path, folder containing the class folders (Car, Truck, ...)
    :return: tuple (X, Y): log-mel features (n_clips, n_freq, n_frames) and labels (n_clips,)
    """
    df, _ = load_wav_files(path)
    df = df[df["class_name"].isin(["Car", "Truck"])].reset_index(drop=True)

    counts = df["subclass_name"].value_counts()
    df = df[df["subclass_name"].map(counts) >= 10].reset_index(drop=True)

    subclass = df["subclass_name"].to_numpy()
    X, Y = build_xy(df, log_mel)

    return X, Y, subclass


def get_loaders(data_path, cache_file="dataset_cache.npz", seed=42):
    """
    Prepares the data for the CNN. Loads from cache_file if it exists. Otherwise
    train (1012) clips and validation (140 clips) come from path_train_val, the test set comes
    only from path_test, then the data is standardized and saved to cache_file.

    :param data_path: str or Path, folder for training and validation data
    :param cache_file: str or Path, .npz file to load from or save to
    :param seed: int, random seed for the train/validation split
    :return: tuple (train_loader, val_loader, test_loader, mean, std)
    """
    cache = Path(cache_file)

    if cache.exists():
        d = np.load(cache)
        X_train, X_val, X_test = d["X_train"], d["X_val"], d["X_test"]
        Y_train, Y_val, Y_test = d["Y_train"], d["Y_val"], d["Y_test"]
        mean, std = float(d["mean"]), float(d["std"])
        print("The data is already found in your files!")
        print("The model will use the data in your files")

    else:
        X, Y, subclass = load_xy(data_path)

        X_train, X_temp, Y_train, Y_temp, subclass_train, subclass_temp = train_test_split(X, Y,
                                                          subclass,
                                                          test_size=0.2,
                                                          stratify=subclass,
                                                          random_state=seed)

        X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp,
                                                        test_size=0.5,
                                                        stratify=subclass_temp,
                                                        random_state=seed
                                                        )

        X_train, X_val, X_test, mean, std = standardize_data(X_train, X_val, X_test)

        np.savez(cache, X_train=X_train, X_val=X_val, X_test=X_test,
                 Y_train=Y_train, Y_val=Y_val, Y_test=Y_test,
                 mean=mean, std=std)

    train_loader = make_batches(X_train, Y_train, shuffle=True)
    val_loader = make_batches(X_val, Y_val)
    test_loader = make_batches(X_test, Y_test)

    return train_loader, val_loader, test_loader, mean, std


def main():

    """This is for testing the functions"""
    path_data = Path(r"C:\Users\hasan\Desktop\Intro to audio project\Datasets of other students new\Datasets_v1\a.b.c")

    train_loader, val_loader, test_loader, mean, std = get_loaders(path_data)

    for name, loader in [("train", train_loader), ("val", val_loader),
                         ("test", test_loader)]:
        y = loader.dataset.tensors[1]
        print(name, "cars:", (y == 0).sum().item(), "trucks:",
              (y == 1).sum().item())

    xb, yb = next(iter(train_loader))
    print(xb.shape, yb.shape, yb.dtype)

if __name__ == "__main__":
    main()

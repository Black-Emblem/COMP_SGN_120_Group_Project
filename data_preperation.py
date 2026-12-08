"""
Prepares the data for CNN by:
-dividing the data to train, validation and test data
-standardizing the data
-making batches
"""

import numpy as np
import pandas as pd
from vehicle_sound_feature_extraction_Hussein import load_wav_files, log_mel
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
        features.append(feature_func(w, sr))

    X = np.stack(features)

    classes = sorted(df["class_name"].unique())   #["car", "truck"]
    class_to_idx = {}

    for idx, c in enumerate(classes):
        class_to_idx[c] = idx
    Y = df["class_name"].map(class_to_idx).to_numpy()   # Car=0 and Truck=1

    return X, Y


def divide_data(X, Y, seed=42):
    """
    divides the data into train(80%), validation(10%) and test(10%)

    :param X: np.ndarray, features, shape (n_clips, n_freq, n_frames)
    :param Y: np.ndarray, integer labels, shape (n_clips,) [car=0, truck=1]
    :param seed: int, random seed so the split is repeatable
    :return: X_train, X_val, X_test, Y_train, Y_val, Y_test
    """

    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X, Y, test_size=0.2, stratify=Y, random_state=seed)

    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.5, stratify=Y_temp, random_state=seed)

    return X_train, X_val, X_test, Y_train, Y_val, Y_test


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

def get_loaders(path, cache_file="dataset_cache.npz"):
    """
    Loads the dataset and prepares it for the CNN. If cache_file exists, the
    processed data is loaded from it. Otherwise it loads the wav files, filters
    to Car and Truck, computes log-mel features, splits, standardizes, saves
    the result to cache_file, and makes batches.

    :param path: str or Path, folder containing the class folders (Car, Truck, ...),
        only used if cache_file does not exist
    :param cache_file: str or Path, .npz file to load the processed data from,
        or to save it to if it does not exist yet
    :return: tuple (train_loader, val_loader, test_loader, mean, std):
       - train_loader, val_loader, test_loader: DataLoaders yielding (X, Y) batches
       - mean, std: float, training statistics used for standardization
    """
    cache = Path(cache_file)

    if cache.exists():
        d = np.load(cache)
        X_train, X_val, X_test = d["X_train"], d["X_val"], d["X_test"]
        Y_train, Y_val, Y_test = d["Y_train"], d["Y_val"], d["Y_test"]
        mean, std = float(d["mean"]), float(d["std"])
        print("The data is alredy found in your files!")

    else:
        df, label_maps = load_wav_files(path)
        df = df[df["class_name"].isin(["Car", "Truck"])].reset_index(drop=True)

        X, Y = build_xy(df, log_mel)
        X_train, X_val, X_test, Y_train, Y_val, Y_test = divide_data(X, Y)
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
    path = Path(r"C:\Users\hasan\Desktop\Intro to audio project\Datasets of other students new\Datasets_v1\a.b.c")
    train_loader, val_loader, test_loader, mean, std = get_loaders(path)

    xb, yb = next(iter(train_loader))
    print(xb.shape, yb.shape, yb.dtype)


if __name__ == "__main__":
    main()

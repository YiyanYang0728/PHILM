import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class MGX_MVX_Dataset(Dataset):
    def __init__(self, train_X_data, train_Y_data):
        self.train_X_data = train_X_data.to_numpy(dtype="float32", copy=True)
        self.train_Y_data = train_Y_data.to_numpy(dtype="float32", copy=True)

    def __len__(self):
        return len(self.train_X_data)

    def __getitem__(self, idx):
        X = torch.from_numpy(self.train_X_data[idx])
        y = torch.from_numpy(self.train_Y_data[idx])
        return X, y

class Predict_Dataset(Dataset):
    def __init__(self, X_data):
        self.X_data = X_data.to_numpy(dtype="float32", copy=True)

    def __len__(self):
        return len(self.X_data)

    def __getitem__(self, idx):
        X = torch.from_numpy(self.X_data[idx])
        return X


def read_matrix(path):
    try:
        matrix = pd.read_table(path, header=None, dtype="float32")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"No rows in {path}. Check the data split and sample counts.") from exc
    if not np.isfinite(matrix.to_numpy(copy=False)).all():
        raise ValueError(f"{path} must contain finite numerical values.")
    return matrix


def read_paired_tables(x_path, y_path):
    x = read_matrix(x_path)
    y = read_matrix(y_path)
    if len(x) != len(y):
        raise ValueError(f"{x_path} and {y_path} have different sample counts ({len(x)} and {len(y)}).")
    return x, y


def read_training_tables(data):
    train_x, train_y = read_paired_tables(data["train_X"], data["train_Y"])
    val_x, val_y = read_paired_tables(data["val_X"], data["val_Y"])
    if (train_x.shape[1], train_y.shape[1]) != (val_x.shape[1], val_y.shape[1]):
        raise ValueError("Training and validation matrices must have the same feature counts.")
    return train_x, train_y, val_x, val_y

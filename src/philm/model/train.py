"""Fit PHILM and export the best trial's checkpoint and parameters."""

import shutil
from pathlib import Path

import optuna

from ..config import write_config
from .data_loader import read_training_tables
from .optimize import objective
from .utils import choose_device


def train(config):
    train_x, train_y, val_x, val_y = read_training_tables(config["data"])
    model = config["model"]
    for name in ("batch_size", "patience", "num_epochs", "n_trials"):
        if not isinstance(model[name], int) or model[name] < 1:
            raise ValueError(f"model.{name} must be a positive integer.")

    checkpoint_dir = Path(model.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(config.get("runtime", {}).get("device", "auto"))
    print(f"Using device: {device}")

    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective(
            trial, train_x, train_y, val_x, val_y,
            model["batch_size"], model["patience"], model["num_epochs"], device,
            checkpoint_dir,
        ),
        n_trials=model["n_trials"],
    )

    best = study.best_trial
    source = best.user_attrs["model_path"]
    print("Best Parameters:", best.params)
    print("Best Val Loss:", best.value)
    print("Best Model Name:", source)

    model_path = Path(model["path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, model_path)
    write_config(model["para_path"], best.params)

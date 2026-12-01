import torch
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from .data_loader import Predict_Dataset, read_matrix
from .checkpoint import load_model
from .utils import choose_device, empty_device_cache

def extract_representations(config):
    device = choose_device(config.get("runtime", {}).get("device", "auto"))
    print(f"Using device: {device}")

    x = read_matrix(config["data"]["test_X"])
    settings = config["model"]
    model = load_model(
        settings["path"], device, input_dim=x.shape[1],
        output_dim=settings.get("output_dim"), hidden_size=settings.get("hidden_size"),
    )
    loader = DataLoader(Predict_Dataset(x), batch_size=settings["batch_size"])

    first_batches, second_batches = [], []
    with torch.no_grad():
        for x_batch in loader:
            x_batch = x_batch.to(device)
            first_batches.append(model.get_repr1(x_batch).cpu())
            second_batches.append(model.get_repr2(x_batch).cpu())
            empty_device_cache(device)
    repr1 = torch.cat(first_batches)
    repr2 = torch.cat(second_batches)

    prefix = str(config["output_prefix"])
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    dt = pd.DataFrame(repr1.numpy())
    dt.to_csv(prefix+"_repr1.tsv", sep="\t", header=False, index=False)

    dt = pd.DataFrame(repr2.numpy())
    dt.to_csv(prefix+"_repr2.tsv", sep="\t", header=False, index=False)

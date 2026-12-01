import torch
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from .data_loader import Predict_Dataset, read_matrix
from .checkpoint import load_model
from .utils import choose_device, empty_device_cache

def predict(config):
    device = choose_device(config.get("runtime", {}).get("device", "auto"))
    print(f"Using device: {device}")

    x = read_matrix(config["data"]["test_X"])
    settings = config["model"]
    model = load_model(
        settings["path"], device, input_dim=x.shape[1],
        output_dim=settings.get("output_dim"), hidden_size=settings.get("hidden_size"),
    )
    loader = DataLoader(Predict_Dataset(x), batch_size=settings["batch_size"])

    first_batches = []
    with torch.no_grad():
        for x_batch in loader:
            first_batches.append(model(x_batch.to(device)).cpu())
            empty_device_cache(device)
    prediction = torch.cat(first_batches)

    prefix = str(config["output_prefix"])
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    dt = pd.DataFrame(prediction.cpu().numpy())
    dt.to_csv(prefix+"_pred.tsv", sep="\t", header=False, index=False)

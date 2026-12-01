import torch
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from .data_loader import MGX_MVX_Dataset, read_paired_tables
from .checkpoint import load_model
from .utils import choose_device, empty_device_cache, ft_pearson_corr_list, ft_cos_sim_list, ft_r2score_list, pearson_corr_list, cos_sim_list, r2score_list

def evaluate(config):
    device = choose_device(config.get("runtime", {}).get("device", "auto"))
    print(f"Using device: {device}")

    x, y = read_paired_tables(config["data"]["test_X"], config["data"]["test_Y"])
    settings = config["model"]
    model = load_model(
        settings["path"], device, input_dim=x.shape[1], output_dim=y.shape[1],
        hidden_size=settings.get("hidden_size"),
    )
    loader = DataLoader(MGX_MVX_Dataset(x, y), batch_size=settings["batch_size"])

    first_batches, second_batches = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            first_batches.append(model(x_batch.to(device)).cpu())
            second_batches.append(y_batch)
            empty_device_cache(device)
    prediction = torch.cat(first_batches)
    ground_truth = torch.cat(second_batches)

    prefix = str(config["output_prefix"])
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    dt = pd.DataFrame(prediction.cpu().numpy())
    dt.to_csv(prefix+"_pred.tsv", sep="\t", header=False, index=False)

    # feature-wise metrics
    pcc_lst = ft_pearson_corr_list(prediction, ground_truth)
    pcc_dt = pd.DataFrame(pcc_lst)
    pcc_dt.to_csv(prefix+"_pcc_ft.tsv", sep="\t", header=["PCC"], index=False)

    cos_lst = ft_cos_sim_list(prediction, ground_truth)
    cos_dt = pd.DataFrame(cos_lst.cpu().numpy())
    cos_dt.to_csv(prefix+"_cos_sim_ft.tsv", sep="\t", header=["Cos_Sim"], index=False)

    r2_lst = ft_r2score_list(prediction, ground_truth)
    r2_dt = pd.DataFrame(r2_lst)
    r2_dt.to_csv(prefix+"_r2_ft.tsv", sep="\t", header=["R2"], index=False)

    # sample-wise metrics
    pcc_lst = pearson_corr_list(prediction, ground_truth)
    pcc_dt = pd.DataFrame(pcc_lst)
    pcc_dt.to_csv(prefix+"_pcc.tsv", sep="\t", header=["PCC"], index=False)

    cos_lst = cos_sim_list(prediction, ground_truth)
    cos_dt = pd.DataFrame(cos_lst.cpu().numpy())
    cos_dt.to_csv(prefix+"_cos_sim.tsv", sep="\t", header=["Cos_Sim"], index=False)

    r2_lst = r2score_list(prediction, ground_truth)
    r2_dt = pd.DataFrame(r2_lst)
    r2_dt.to_csv(prefix+"_r2.tsv", sep="\t", header=["R2"], index=False)

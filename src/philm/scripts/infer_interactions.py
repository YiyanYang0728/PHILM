#!/usr/bin/env python
"""
Infer phage -> bacteria signed interaction scores from a trained PHILM model
using gradient-based sensitivity.

The main score is computed as either:

  grad_x_input: mean_samples( x_i * d y_j / d x_i )
  gradient:     mean_samples(       d y_j / d x_i )

where x_i is input phage feature i and y_j is predicted bacterial feature j.

Output columns:
  phage    bacteria    raw_score    normalized_score

Optional phage-wise normalization can be applied after the interaction
score matrix is computed, so it does not change the model input profiles.

Run from the PHILM repo root, for example:

  python scripts/infer_gradient_interactions.py \
      --data-dir data \
      --split train \
      --model-path results/PHILM_best_model.pth \
      --best-params results/PHILM_best_params.yaml \
      --out results/PHILM_gradient_signed_interactions.train.tsv

If you already have a merged config containing model.hidden_size, you can use:

  python scripts/infer_gradient_interactions.py \
      -c my_config_test.train.yaml \
      --split train \
      --out results/PHILM_gradient_signed_interactions.train.tsv
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


from ..config import read_config
from ..model.checkpoint import load_model
from ..model.data_loader import read_matrix
from ..model.model import MLP_NODE
from ..model.utils import choose_device, empty_device_cache


def read_names(path: str) -> List[str]:
    with open(path, "r") as fh:
        names = [line.rstrip("\n") for line in fh]
    # Preserve names exactly except for final newline. Drop truly empty trailing lines.
    return [name for name in names if name != ""]


def resolve_path(path):
    return str(Path(path).expanduser().resolve())


def get_from_config_data(config: Dict, split: str) -> Optional[str]:
    data_cfg = config.get("data", {}) or {}
    candidates = []
    if split == "train":
        candidates = ["train_X", "test_X"]
    elif split in {"val", "validation"}:
        candidates = ["val_X", "validation_X", "test_X"]
    elif split == "test":
        candidates = ["test_X"]
    for key in candidates:
        if key in data_cfg:
            return data_cfg[key]
    return None


def default_profile_paths(data_dir: str, split: str, input_prefix: str, use_no_clr: bool) -> List[str]:
    suffix = "_no_clr.tsv" if use_no_clr else ".tsv"
    if split == "all":
        return [
            os.path.join(data_dir, f"{input_prefix}_train{suffix}"),
            os.path.join(data_dir, f"{input_prefix}_val{suffix}"),
            os.path.join(data_dir, f"{input_prefix}_test{suffix}"),
        ]
    if split == "validation":
        split = "val"
    return [os.path.join(data_dir, f"{input_prefix}_{split}{suffix}")]


def load_input_matrix(paths: Iterable[str]) -> np.ndarray:
    matrices = []
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input profile not found: {path}")
        matrices.append(read_matrix(path).to_numpy(copy=False))
    if len(matrices) == 1:
        return matrices[0]
    return np.vstack(matrices)


def infer_signed_gradient_scores(
    model: MLP_NODE,
    X: np.ndarray,
    batch_size: int,
    score_mode: str,
    device: torch.device,
    progress_every: int = 1,
) -> np.ndarray:
    """
    Return a matrix with shape [n_input_features, n_output_features].
    Rows are phage features; columns are bacterial features.
    """
    if score_mode not in {"grad_x_input", "gradient"}:
        raise ValueError("score_mode must be 'grad_x_input' or 'gradient'")

    n_samples, n_input = X.shape

    with torch.no_grad():
        x_probe = torch.tensor(X[:1], dtype=torch.float32, device=device)
        n_output = model(x_probe).shape[1]

    signed_sum = torch.zeros((n_input, n_output), dtype=torch.float32, device=device)
    total_n = 0

    # Important: do not wrap this section in torch.no_grad(); we need autograd.
    for batch_idx, start in enumerate(range(0, n_samples, batch_size), start=1):
        stop = min(start + batch_size, n_samples)
        xb = torch.tensor(X[start:stop], dtype=torch.float32, device=device)
        xb.requires_grad_(True)

        yb = model(xb)
        bsz = xb.shape[0]
        total_n += bsz

        n_output = yb.shape[1]
        for j in range(n_output):
            # Since samples are independent in the model, summing y[:, j] gives
            # per-sample gradients dy[b, j] / dx[b, i] in grad[b, i].
            target = yb[:, j].sum()
            retain_graph = j < (n_output - 1)
            grad = torch.autograd.grad(
                target,
                xb,
                retain_graph=retain_graph,
                create_graph=False,
                allow_unused=False,
            )[0]

            if score_mode == "grad_x_input":
                attr = grad * xb
            else:
                attr = grad

            signed_sum[:, j] += attr.sum(dim=0)

        del xb, yb
        empty_device_cache(device)

        if progress_every > 0 and batch_idx % progress_every == 0:
            print(
                f"Processed samples {start + 1}-{stop} / {n_samples}",
                file=sys.stderr,
                flush=True,
            )

    signed_score = signed_sum / float(total_n)
    return signed_score.detach().cpu().numpy()



def normalize_scores_by_phage(
    score: np.ndarray,
    mode: str = "none",
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Normalize interaction scores across all bacterial outputs separately for
    each input phage feature.

    score shape: [n_phage, n_bacteria]

    Modes
    -----
    none:
        Return scores unchanged.

    signed_zscore:
        For each phage i:
            z_ij = (score_ij - mean_j(score_ij)) / std_j(score_ij)
        This makes each phage's signed interactions comparable across bacteria,
        but the normalized sign means above/below that phage's average score.

    abs_zscore_keep_sign:
        For each phage i, z-score the absolute interaction strengths, then
        restore the original direction:
            z_ij = sign(score_ij) * (abs(score_ij) - mean_j(abs(score_ij))) / std_j(abs(score_ij))
        This is useful when you want phage-wise comparable strength while
        preserving the original positive/negative direction.
    """
    if mode == "none":
        return score

    if mode not in {"signed_zscore", "abs_zscore_keep_sign"}:
        raise ValueError("mode must be one of: none, signed_zscore, abs_zscore_keep_sign")

    score = score.astype(np.float32, copy=False)

    if mode == "signed_zscore":
        values = score
        sign = None
    else:
        values = np.abs(score)
        sign = np.sign(score)

    row_mean = values.mean(axis=1, keepdims=True)
    row_std = values.std(axis=1, ddof=0, keepdims=True)

    normalized = np.zeros_like(values, dtype=np.float32)
    valid_rows = (row_std[:, 0] > eps)
    normalized[valid_rows, :] = (
        (values[valid_rows, :] - row_mean[valid_rows, :]) /
        (row_std[valid_rows, :] + eps)
    )

    if sign is not None:
        normalized = normalized * sign

    return normalized


def write_long_table(
    raw_score: np.ndarray,
    normalized_score: np.ndarray,
    input_names: List[str],
    output_names: List[str],
    out_path: str,
    input_col: str = "phage",
    output_col: str = "bacteria",
    header: bool = True,
    sort_by: str = "none",
    top_n: Optional[int] = None,
    min_abs_score: Optional[float] = None,
    rank_score: str = "normalized",
    float_format: str = ".8g",
) -> None:
    """
    Write a long-format table with both raw and normalized scores.

    Sorting, top-N selection, and min_abs_score filtering are applied to
    rank_score, which can be either "normalized" or "raw".
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    if raw_score.shape != normalized_score.shape:
        raise ValueError(
            f"raw_score shape {raw_score.shape} != normalized_score shape {normalized_score.shape}"
        )

    n_input, n_output = raw_score.shape
    if len(input_names) != n_input:
        raise ValueError(f"Input name count ({len(input_names)}) != score rows ({n_input})")
    if len(output_names) != n_output:
        raise ValueError(f"Output name count ({len(output_names)}) != score columns ({n_output})")

    if rank_score == "normalized":
        ranking_matrix = normalized_score
    elif rank_score == "raw":
        ranking_matrix = raw_score
    else:
        raise ValueError("rank_score must be one of: normalized, raw")

    flat = ranking_matrix.ravel()

    if sort_by == "none":
        indices = range(flat.size)
    elif sort_by == "abs":
        order = np.argsort(-np.abs(flat))
        indices = order[:top_n] if top_n is not None else order
    elif sort_by == "signed":
        order = np.argsort(-flat)
        indices = order[:top_n] if top_n is not None else order
    else:
        raise ValueError("sort_by must be one of: none, abs, signed")

    written = 0
    with open(out_path, "w") as out:
        if header:
            out.write(f"{input_col}\t{output_col}\traw_score\tnormalized_score\n")

        for flat_idx in indices:
            i = int(flat_idx) // n_output
            j = int(flat_idx) % n_output
            rank_val = float(ranking_matrix[i, j])
            raw_val = float(raw_score[i, j])
            normalized_val = float(normalized_score[i, j])

            if min_abs_score is not None and abs(rank_val) < min_abs_score:
                continue

            out.write(
                f"{input_names[i]}\t{output_names[j]}\t"
                f"{format(raw_val, float_format)}\t"
                f"{format(normalized_val, float_format)}\n"
            )
            written += 1

            if sort_by == "none" and top_n is not None and written >= top_n:
                break

    print(f"Wrote {written} interaction rows to: {out_path}", file=sys.stderr)


def run_interaction(args):
    config = read_config(args.config) if args.config else {}
    best_params = read_config(args.best_params) if args.best_params else {}
    data_dir = resolve_path(args.data_dir)

    model_path = args.model_path or (config.get("model", {}) or {}).get("path")
    if model_path is None:
        model_path = args.results_dir / "PHILM_best_model.pth"
    model_path = resolve_path(model_path)

    hidden_size = args.hidden_size
    if hidden_size is None:
        hidden_size = (config.get("model", {}) or {}).get("hidden_size")
    if hidden_size is None:
        hidden_size = best_params.get("hidden_size")
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = (config.get("model", {}) or {}).get("batch_size", 16)
    batch_size = int(batch_size)

    if args.input_profile is not None:
        input_paths = [resolve_path(args.input_profile)]
    else:
        cfg_profile = get_from_config_data(config, args.split) if args.config else None
        if cfg_profile is not None and args.split != "all":
            input_paths = [resolve_path(cfg_profile)]
        else:
            input_paths = [resolve_path(p) for p in default_profile_paths(
                data_dir=data_dir,
                split=args.split,
                input_prefix=args.input_prefix,
                use_no_clr=args.use_no_clr,
            )]

    input_feature_names = args.input_feature_names or os.path.join(data_dir, f"{args.input_prefix}_feature_names.txt")
    output_feature_names = args.output_feature_names or os.path.join(data_dir, f"{args.output_prefix}_feature_names.txt")
    input_feature_names = resolve_path(input_feature_names)
    output_feature_names = resolve_path(output_feature_names)

    score_interactions(
        model_path, input_paths, input_feature_names, output_feature_names,
        resolve_path(args.out or args.results_dir / "PHILM_interactions.tsv"),
        device=args.device or config.get("runtime", {}).get("device", "auto"),
        hidden_size=hidden_size, batch_size=batch_size,
        score_mode=args.score_mode, normalization=args.phage_normalize,
        eps=args.phage_normalize_eps, progress_every=args.progress_every,
        header=not args.no_header, sort_by=args.sort_by, top_n=args.top_n,
        min_abs_score=args.min_abs_score, rank_score=args.rank_score,
    )


def score_interactions(
    model_path, input_paths, input_feature_names, output_feature_names, out_path,
    *, device="auto", hidden_size=None, batch_size=16, score_mode="gradient",
    normalization="signed_zscore", eps=1e-12, progress_every=1, header=True,
    sort_by="none", top_n=None, min_abs_score=None, rank_score="normalized",
):
    if batch_size < 1:
        raise ValueError("--batch-size must be a positive integer.")
    input_names = read_names(input_feature_names)
    output_names = read_names(output_feature_names)
    X = load_input_matrix(input_paths)

    if X.shape[1] != len(input_names):
        raise ValueError(
            f"Input profile has {X.shape[1]} columns, but {input_feature_names} has {len(input_names)} names."
        )

    device = choose_device(device)
    print(f"Using device: {device}", file=sys.stderr)
    print(f"Input profile path(s): {', '.join(map(str, input_paths))}", file=sys.stderr)
    print(f"Input matrix shape: {X.shape[0]} samples x {X.shape[1]} features", file=sys.stderr)
    print(f"Output features: {len(output_names)}", file=sys.stderr)
    print(f"Model path: {model_path}", file=sys.stderr)
    print(f"Score mode: {score_mode}", file=sys.stderr)
    print(f"Phage-wise normalization: {normalization}", file=sys.stderr)

    model = load_model(
        path=model_path,
        input_dim=X.shape[1],
        output_dim=len(output_names),
        hidden_size=hidden_size,
        device=device,
    )

    raw_score = infer_signed_gradient_scores(
        model=model,
        X=X,
        batch_size=batch_size,
        score_mode=score_mode,
        device=device,
        progress_every=progress_every,
    )

    normalized_score = normalize_scores_by_phage(
        score=raw_score,
        mode=normalization,
        eps=eps,
    )

    write_long_table(
        raw_score=raw_score,
        normalized_score=normalized_score,
        input_names=input_names,
        output_names=output_names,
        out_path=out_path,
        input_col="phage",
        output_col="bacteria",
        header=header,
        sort_by=sort_by,
        top_n=top_n,
        min_abs_score=min_abs_score,
        rank_score=rank_score,
    )

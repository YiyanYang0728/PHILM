# PHILM v1.0

PHILM (Phage-Host Interaction Learning from Metagenomic profiles) learns to predict bacterial and archaeal abundance profiles from paired phage profiles. It uses the trained model to infer candidate phage–host associations and extract sample-level latent representations for downstream analysis.

![PHILM workflow](img/Figure1.jpg)

## Installation

Clone the repository and run the commands from the checkout root.

```bash
git clone https://github.com/YiyanYang0728/PHILM.git
cd PHILM
```

With Miniforge or conda, choose the environment for your hardware. Environment creation installs PHILM, the matching PyTorch build, and all runtime dependencies.

Use `--name PHILM-v1` with `conda env create` and activate `PHILM-v1` if the environment name is already in use. If conda asks for a format for `environment.cpu.yml` or `environment.mac.yml`, add `--format environment-yaml`.

### Linux CPU

```bash
conda env create --file env/environment.cpu.yml
conda activate PHILM-cpu
philm --version
```

### Linux NVIDIA GPU

Use a driver compatible with CUDA 12.1.

```bash
conda env create --file env/environment.yml
conda activate PHILM
philm --version
```

### Apple Silicon macOS

Use a native arm64 Miniforge or conda installation.

```bash
conda env create --file env/environment.mac.yml
conda activate PHILM-mac
philm --version
```

### Install with pip

In an existing Python 3.10–3.12 environment, `python -m pip install -r env/requirements.cpu.txt` installs the CPU build, and `python -m pip install -r env/requirements.gpu-cu121.txt` installs the CUDA 12.1 build. On Apple Silicon or in an environment with a compatible PyTorch build already installed, use `python -m pip install .`.

## Run an analysis

The same `philm` commands work with all three recipes. By default, PHILM tries CUDA, then Apple Metal (MPS), then CPU. Pass `--device cpu`, `--device cuda:0`, or `--device mps` to select a device explicitly.

Supply two tab-separated abundance tables with features as rows and sample IDs as column headers. Put the feature IDs in the first column. PHILM aligns the samples by ID, so the columns can appear in different orders. You can generate cross-kingdom abundance profiles with tools such as [sylph](https://github.com/bluenote-1577/sylph) or [phanta](https://github.com/bhattlab/phanta). Example profiles are available in [the Zenodo example archive](https://zenodo.org/records/21269560/files/example.zip).

```bash
philm run \
  --bact-arc raw_data/Bact_arc_profile.tsv \
  --phage raw_data/Phage_profile.tsv \
  --outdir analysis
```

Choose a new output directory for each run. PHILM aligns and preprocesses the profiles, splits samples 80/10/10 by default, trains the model, evaluates it on the held-out test set, and infers candidate phage–host interactions from the training split. Evaluation writes predictions, per-feature and per-sample metrics, and a text summary. Use `--eval-split all` to also evaluate the training and validation sets. The default preprocessing uses seed 777 and applies the log2 transformation to normalized profiles.

Add `--representations` to extract latent representations for all splits, or `--permutations 100` to estimate empirical p-values using 100 null models. Both flags can be used in the same run.

| Path under `analysis/` | Contents |
| --- | --- |
| `data/` | Split matrices, sample IDs, and feature IDs. Files ending in `_no_clr.tsv` contain the normalized profiles before transformation. |
| `checkpoints/` | Per-trial model checkpoints and training logs. |
| `results/PHILM_best_model.pth` | Selected model weights. |
| `results/PHILM_best_params.yaml` | Selected hyperparameters. |
| `results/PHILM_train.yaml` | Training settings and paths used for this run. |
| `results/PHILM_predict_test*` | Test predictions, metric TSVs, and the `.ft.metrics` summary. |
| `results/PHILM_interactions.tsv` | Raw and normalized phage–host interaction scores. |
| `results/repr1_all.tsv`, `results/repr2_all.tsv` | Combined latent representation matrices when `--representations` is used. |
| `results/PHILM_interactions.pvalues.tsv` | Empirical p-values and adjusted q-values when `--permutations` is used. |

Training defaults to 10 Optuna trials with a maximum of 8,000 epochs per trial. Use `--trials 1 --epochs 1` for a quick check that the workflow runs. Use `philm run --help` for split and training options. The [step-by-step tutorial](docs/index.md) uses the full example dataset.

## Run preprocessing independently

```bash
philm split \
  --bact-arc raw_data/Bact_arc_profile.tsv \
  --phage raw_data/Phage_profile.tsv \
  --outdir prepared

philm run --data-dir prepared --outdir analysis
```

Existing split files from PHILM v0.0.1 can also be used. Include the phage and prokaryotic feature-name files so PHILM can label the inferred interactions. Keep each split's phage and prokaryotic matrices in the same sample order and each kingdom's feature order consistent across splits. Training requires a nonempty validation split.

## Run individual stages

```bash
philm train --data-dir prepared --outdir analysis

philm evaluate --data-dir prepared --results-dir analysis/results --split all

philm interaction --data-dir prepared --results-dir analysis/results

philm repr --data-dir prepared --results-dir analysis/results --split all
```

For an analysis started directly from raw profiles, use `analysis/data` in place of `prepared`. Evaluation writes the metric summaries automatically. To regenerate a summary from existing TSVs, run `philm summarize analysis/results/PHILM_predict_test`. Use `philm predict` when you only need predictions.

The representation command reads model dimensions from the checkpoint. With `--split all`, it writes individual split matrices and `repr1_all.tsv` and `repr2_all.tsv`. The tab-separated matrices have samples as rows and no headers. `repr_all_samples.txt` records the row order (training, validation, then test) when the split sample lists are available.

Train, evaluate, predict, and repr also accept existing YAML files via `--config` for custom paths and settings. The v0.0.1 commands such as `philm-train` remain available as aliases for existing scripts. Evaluate, predict, repr, and interaction can recover model dimensions from legacy PHILM checkpoints.

## Estimate permutation p-values

Use `philm run --permutations N` to calculate p-values in the main workflow, or use `philm permute` after a completed run. PHILM trains and scores the null models and calculates pooled-per-phage empirical p-values with Benjamini–Hochberg adjustment. The null models use the fitted hyperparameters and training settings. This step is compute-intensive and requires at least two samples each in the training and validation sets.

```bash
philm permute \
  --data-dir prepared \
  --results-dir analysis/results \
  --count 100 \
  --q-threshold 0.05
```

This command generates 100 null models (IDs 0–99), writes their scores under `analysis/results/permutation_null/`, and writes `PHILM_interactions.pvalues.tsv` and `PHILM_interactions.pvalues.filtered.tsv`. Specify `--observed path/to/scores.tsv` to reuse scores produced with the same split and scoring method.

For a Slurm job array, put the first command in the array job (for example, `--array=0-99`). Run the other two after the array completes successfully.

```bash
philm permute --data-dir prepared --results-dir analysis/results \
  --perm-id "$SLURM_ARRAY_TASK_ID"

philm interaction --data-dir prepared --results-dir analysis/results

philm pval --results-dir analysis/results --norm-mode off --q-threshold 0.05 \
  --out analysis/results/PHILM_interactions.pvalues.tsv
```

## Tests

```bash
python -m pip install '.[test]'
python -m pytest
```

The smoke tests use tiny synthetic abundance tables and run on CPU. On a GPU node, set `PHILM_TEST_CUDA=1` to include an end-to-end CUDA smoke test.

```bash
PHILM_TEST_CUDA=1 python -m pytest -k cuda
```

On Apple Silicon with MPS available, run the same workflow smoke test on Apple Metal.

```bash
PHILM_TEST_MPS=1 python -m pytest -k mps
```

## License and citation

PHILM is released under the [MIT License](LICENSE).

Yang, Y., Wang, T., Huang, D., Wang, X. W., Weiss, S. T., Korzenik, J., & Liu, Y. Y. (2025). *Deep Learning Transforms Phage-Host Interaction Discovery from Metagenomic Data*. bioRxiv.

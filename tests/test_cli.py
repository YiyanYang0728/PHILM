import csv
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest


@pytest.fixture
def cli(tmp_path):
    def run(*args, success=True, launcher=("philm",)):
        executable = shutil.which(launcher[0])
        assert executable, "Install PHILM and activate its environment before running the smoke tests."
        result = subprocess.run(
            [executable, *launcher[1:], *map(str, args)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if success:
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            assert result.returncode != 0
        return result

    return run


@pytest.fixture
def profiles(tmp_path):
    phage, prokaryote = tmp_path / "phage.tsv", tmp_path / "prokaryote.tsv"
    for path, domain, n_features in ((phage, "p", 3), (prokaryote, "b", 4)):
        samples = range(20) if domain == "p" else range(19, -1, -1)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["feature", *(f"s{i}" for i in samples)])
            for feature in range(n_features):
                abundances = [1 + ((i + 1) ** 2 + feature * i * 5 + feature * 11) % 79 for i in samples]
                writer.writerow([f"{domain}{feature}", *abundances])

    return ("--bact-arc", prokaryote, "--phage", phage)


def test_installed_cli_help_and_errors(cli):
    expected_version = "philm 1.0.0"
    assert version("philm") == "1.0.0"
    assert cli("--version").stdout.strip() == expected_version
    assert cli("--version", launcher=(sys.executable, "-m", "philm")).stdout.strip() == expected_version
    assert "philm split" in cli("--help", launcher=("philm-split",)).stdout
    assert "philm permute" in cli("--help", launcher=("philm-permutate",)).stdout
    for command in ("run", "split", "train", "evaluate", "predict", "repr", "interaction", "summarize", "permute", "pval"):
        assert f"philm {command}" in cli(command, "--help").stdout

    result = cli("run", "--bact-arc", "one.tsv", "--outdir", "missing", success=False)
    assert "either --data-dir or both --bact-arc and --phage" in result.stderr


SMOKE_TEST_DEVICES = ["cpu"]
if os.environ.get("PHILM_TEST_CUDA") == "1":
    SMOKE_TEST_DEVICES.append("cuda:0")
if os.environ.get("PHILM_TEST_MPS") == "1":
    SMOKE_TEST_DEVICES.append("mps")


@pytest.mark.parametrize("device", SMOKE_TEST_DEVICES)
def test_run_from_raw_profiles(cli, profiles, tmp_path, device):
    out = tmp_path / "run with spaces [test]"
    options = ("--outdir", out, "--epochs", 1, "--trials", 1, "--device", device)
    run = cli("run", *profiles, *options, "--eval-split", "all")
    assert f"Using device: {device}" in run.stdout
    assert f"Using device: {device}" in run.stderr
    results = out / "results"
    model_path = results / "PHILM_best_model.pth"

    assert model_path.stat().st_size > 0
    assert (out / "checkpoints/train_0.log").is_file()
    assert (results / "PHILM_train.yaml").is_file()
    assert (results / "PHILM_interactions.tsv").read_text().count("\n") == 13
    assert not (results / "repr1_all.tsv").exists()
    assert not (results / "PHILM_interactions.pvalues.tsv").exists()
    for split in ("train", "val", "test"):
        prefix = results / f"PHILM_predict_{split}"
        assert Path(f"{prefix}_pred.tsv").is_file()
        assert "sample-wise metrics" in Path(f"{prefix}.ft.metrics").read_text()
    assert "feature-wise metrics" in cli("summarize", results / "PHILM_predict_test").stdout

    cli("repr", "--data-dir", out / "data", "--results-dir", results, "--split", "all", "--device", device)
    assert (results / "repr1_all.tsv").read_text().count("\n") == 20
    assert (results / "repr2_all.tsv").read_text().count("\n") == 20
    expected_ids = "".join((out / "data" / f"{split}_samples.txt").read_text() for split in ("train", "val", "test"))
    assert (results / "repr_all_samples.txt").read_text() == expected_ids

    cli("interaction", "--data-dir", out / "data", "--results-dir", results,
        "--device", device, "--out", results / "top.tsv", "--sort-by", "abs", "--top-n", 3)
    assert (results / "top.tsv").read_text().count("\n") == 4

    cli("permute", "--data-dir", out / "data", "--results-dir", results, "--count", 1,
        "--q-threshold", 0.05, "--device", device)
    assert (results / "permutation_null/perm_000/PHILM_perm_000.raw_gradient.tsv").is_file()
    with (results / "PHILM_interactions.pvalues.tsv").open() as handle:
        pairs = list(csv.DictReader(handle, delimiter="\t"))
    assert len(pairs) == 12
    assert {row["n_null_normalized_score"] for row in pairs} == {"4"}
    assert (results / "PHILM_interactions.pvalues.filtered.tsv").is_file()
    cli("pval", "--results-dir", results, "--norm-mode", "off")
    assert (results / "PHILM_pvalues.tsv").read_bytes() == (results / "PHILM_interactions.pvalues.tsv").read_bytes()

    result = cli("run", *profiles, *options, success=False)
    assert "Output directory already exists" in result.stderr


def test_split_and_run_from_prepared_data(cli, profiles, tmp_path):
    cli("split", *profiles, "--outdir", "prepared")
    prepared = tmp_path / "prepared"
    samples = [set((prepared / f"{split}_samples.txt").read_text().splitlines()) for split in ("train", "val", "test")]
    assert list(map(len, samples)) == [16, 2, 2]
    assert len(set.union(*samples)) == 20

    cli("run", "--data-dir", "prepared", "--outdir", "reused", "--device", "cpu",
        "--epochs", 1, "--trials", 1, "--representations", "--permutations", 1, "--q-threshold", 0.05)
    results = tmp_path / "reused/results"
    assert (results / "PHILM_predict_test.ft.metrics").is_file()
    assert (results / "PHILM_interactions.tsv").is_file()
    assert (results / "repr1_all.tsv").read_text().count("\n") == 20
    assert (results / "PHILM_interactions.pvalues.tsv").is_file()
    assert (results / "PHILM_interactions.pvalues.filtered.tsv").is_file()

    config_path = tmp_path / "evaluate.yaml"
    config_path.write_text(json.dumps({
        "data": {"test_X": "prepared/Phage_test.tsv", "test_Y": "prepared/Bact_arc_test.tsv"},
        "model": {"path": "reused/results/PHILM_best_model.pth", "batch_size": 4},
        "output_prefix": "custom/test",
    }))
    cli("evaluate", "--config", config_path, "--device", "cpu")
    assert (tmp_path / "custom/test.ft.metrics").is_file()

    cli("predict", "--data-dir", "prepared", "--results-dir", "predictions",
        "--model-path", "reused/results/PHILM_best_model.pth", "--device", "cpu")
    assert (tmp_path / "predictions/PHILM_predict_test_pred.tsv").is_file()

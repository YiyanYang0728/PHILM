"""Run PHILM analyses using the standard split and results directory layout."""

import shutil
from pathlib import Path

from .config import read_config, write_config

SPLITS = ("train", "val", "test")
TRAIN_DEFAULTS = {"batch_size": 512, "patience": 20, "num_epochs": 8000, "n_trials": 10}
BEST_MODEL = "PHILM_best_model.pth"
BEST_PARAMS = "PHILM_best_params.yaml"
OBSERVED = "PHILM_interactions.tsv"
PVALUES = "PHILM_interactions.pvalues.tsv"
TRAIN_CONFIG = "PHILM_train.yaml"


def split_data(args, outdir, *, require_nonempty=False):
    from .scripts.split_data import run_split

    run_split(
        args.bact_arc, args.phage, outdir,
        threshold=args.threshold, seed=args.seed, train_ratio=args.train_ratio,
        val_ratio=args.val_ratio, transform=args.transform, require_nonempty=require_nonempty,
    )


def training_data(directory):
    return {
        f"{split}_{axis}": str(directory / f"{prefix}_{split}.tsv")
        for split in ("train", "val")
        for axis, prefix in (("X", "Phage"), ("Y", "Bact_arc"))
    }


def training_settings(args, saved=None):
    settings = {}
    for name, flag in (
        ("batch_size", "batch_size"), ("patience", "patience"),
        ("num_epochs", "epochs"), ("n_trials", "trials"),
    ):
        value = getattr(args, flag, None)
        if value is None:
            value = (saved or {}).get(name, TRAIN_DEFAULTS[name])
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"Training setting {name} must be a positive integer.")
        settings[name] = value
    return settings


def train_from_directory(data_dir, results_dir, checkpoint_dir, settings, device):
    from .model.train import train

    config = {
        "data": training_data(data_dir),
        "model": {
            **settings,
            "path": str(results_dir / BEST_MODEL),
            "para_path": str(results_dir / BEST_PARAMS),
            "checkpoint_dir": str(checkpoint_dir),
        },
        "runtime": {"device": device},
    }
    train(config)
    write_config(results_dir / TRAIN_CONFIG, config)


def summarize_to_file(prefix, out):
    from .scripts.summarize import summarize

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        summarize(prefix, handle)


def evaluate_and_summarize(config):
    from .model.evaluate import evaluate

    evaluate(config)
    prefix = config["output_prefix"]
    summarize_to_file(prefix, Path(f"{prefix}.ft.metrics"))


def selected_splits(split):
    if split == "all":
        return SPLITS
    return ("val" if split == "validation" else split,)


def inference_config(
    data_dir, results_dir, split, *, kind, device, batch_size, model_path=None, input_profile=None,
):
    stem = "PHILM" if kind == "repr" else "PHILM_predict"
    prefix = f"{stem}_{split}" if split else stem
    return {
        "data": {
            "test_X": input_profile or data_dir / f"Phage_{split}.tsv",
            "test_Y": data_dir / f"Bact_arc_{split}.tsv",
        },
        "model": {"path": model_path or results_dir / BEST_MODEL, "batch_size": batch_size},
        "runtime": {"device": device},
        "output_prefix": str(results_dir / prefix),
    }


def inference_configs(args, kind):
    if args.config:
        config = read_config(args.config)
        if args.model_path:
            config["model"]["path"] = args.model_path
        if args.batch_size:
            config["model"]["batch_size"] = args.batch_size
        if args.device:
            config.setdefault("runtime", {})["device"] = args.device
        yield config
        return

    input_profile = args.input_profile if kind == "predict" else None
    splits = ("",) if input_profile else selected_splits(args.split)
    for split in splits:
        yield inference_config(
            args.data_dir, args.results_dir, split, kind=kind,
            device=args.device or "auto", batch_size=args.batch_size or 512,
            model_path=args.model_path, input_profile=input_profile,
        )


def concatenate(paths, output_path):
    with output_path.open("wb") as destination:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, destination)


def extract_representations(configs, *, data_dir, results_dir, combine):
    from .model.extract_repr import extract_representations as extract_split

    for config in configs:
        extract_split(config)

    if combine:
        for layer in (1, 2):
            concatenate(
                (results_dir / f"PHILM_{split}_repr{layer}.tsv" for split in SPLITS),
                results_dir / f"repr{layer}_all.tsv",
            )
        # Keep a row-order file alongside the headerless combined matrices.
        sample_lists = [data_dir / f"{split}_samples.txt" for split in SPLITS]
        if all(path.is_file() for path in sample_lists):
            concatenate(sample_lists, results_dir / "repr_all_samples.txt")


def score_split(data_dir, model_path, out, split, *, device, batch_size):
    from .scripts.infer_interactions import score_interactions

    score_interactions(
        model_path,
        [data_dir / f"Phage_{name}.tsv" for name in selected_splits(split)],
        data_dir / "Phage_feature_names.txt",
        data_dir / "Bact_arc_feature_names.txt",
        out, device=device, batch_size=batch_size,
    )


def run(args):
    outdir = args.outdir.resolve()
    data_dir = args.data_dir.resolve() if args.data_dir else outdir / "data"
    results_dir = outdir / "results"
    settings = training_settings(args)
    if args.data_dir:
        expected_files = [
            f"{prefix}_{split}.tsv" for prefix in ("Phage", "Bact_arc") for split in SPLITS
        ] + ["Phage_feature_names.txt", "Bact_arc_feature_names.txt"]
        for filename in expected_files:
            path = data_dir / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Missing or empty prepared data file: {path}.")
    # Claim the run directory before writing, so concurrent or repeated runs cannot mix.
    try:
        outdir.mkdir(parents=True)
    except FileExistsError as exc:
        raise ValueError(f"Output directory already exists: {outdir}. Choose a new --outdir.") from exc

    if not args.data_dir:
        split_data(args, data_dir, require_nonempty=True)
    if args.permutations:
        for split in ("train", "val"):
            with (data_dir / f"Phage_{split}.tsv").open(encoding="utf-8") as profile:
                if not (profile.readline() and profile.readline()):
                    raise ValueError("Permutation p-values require at least two training and two validation samples.")
    train_from_directory(data_dir, results_dir, outdir / "checkpoints", settings, args.device)

    model_path = results_dir / BEST_MODEL
    for split in selected_splits(args.eval_split):
        evaluate_and_summarize(inference_config(
            data_dir, results_dir, split, kind="evaluate",
            device=args.device, batch_size=settings["batch_size"],
        ))

    observed = results_dir / OBSERVED
    score_split(
        data_dir, model_path, observed, "train",
        device=args.device, batch_size=args.interaction_batch_size,
    )

    if args.representations:
        configs = (
            inference_config(
                data_dir, results_dir, split, kind="repr",
                device=args.device, batch_size=settings["batch_size"],
            )
            for split in SPLITS
        )
        extract_representations(configs, data_dir=data_dir, results_dir=results_dir, combine=True)

    if args.permutations:
        from .scripts.permutation_pvalues import calculate_pvalues

        null_files = score_permutations(
            data_dir, results_dir, settings, read_config(results_dir / BEST_PARAMS),
            ids=range(args.permutations), split="train",
            device=args.device, batch_size=args.interaction_batch_size,
        )
        calculate_pvalues(
            observed, null_files, results_dir / PVALUES, norm_mode="off", q_threshold=args.q_threshold,
        )
    print(f"Results written to {results_dir}")


def score_permutations(data_dir, results_dir, settings, best_params, *, ids, split, device, batch_size, seed=None):
    from .model.train_permutation import train_permutation

    config = {
        "data": training_data(data_dir),
        "model": {
            **settings,
            **{name: best_params[name] for name in ("hidden_size", "learning_rate", "weight_decay")},
        },
        "permutation": {
            "out_dir_template": str(results_dir / "permutation_null" / "perm_{perm_id_padded}"),
        },
    }
    null_files = []
    for perm_id in ids:
        model_path = Path(train_permutation(config, perm_id=perm_id, seed=seed, device=device))
        output_path = model_path.with_suffix(".raw_gradient.tsv")
        score_split(data_dir, model_path, output_path, split, device=device, batch_size=batch_size)
        null_files.append(output_path)
    return null_files


def permute(args):
    from .model.train_permutation import train_permutation
    from .scripts.permutation_pvalues import calculate_pvalues

    if args.config:
        train_permutation(read_config(args.config), perm_id=args.perm_id, seed=args.seed, device=args.device)
        return

    best_params = read_config(args.best_params or args.results_dir / BEST_PARAMS)
    previous_config = args.results_dir / TRAIN_CONFIG
    previous_settings = read_config(previous_config)["model"] if previous_config.is_file() else {}
    settings = training_settings(args, previous_settings)
    device = args.device or "auto"

    observed = args.observed
    if args.count:
        if observed is None:
            observed = args.results_dir / OBSERVED
            score_split(
                args.data_dir, args.model_path or args.results_dir / BEST_MODEL, observed,
                args.split, device=device, batch_size=args.interaction_batch_size,
            )
        elif not observed.is_file():
            raise FileNotFoundError(f"Observed interaction TSV not found: {observed}")

    null_files = score_permutations(
        args.data_dir, args.results_dir, settings, best_params,
        ids=range(args.count) if args.count else (args.perm_id,),
        split=args.split, device=device, batch_size=args.interaction_batch_size, seed=args.seed,
    )

    if args.count:
        calculate_pvalues(
            observed, null_files, args.out or args.results_dir / PVALUES,
            norm_mode="off", q_threshold=args.q_threshold,
        )

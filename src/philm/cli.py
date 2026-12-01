"""The PHILM command-line interface."""

import argparse
import glob
from pathlib import Path
from pickle import UnpicklingError

from . import __version__
from .arguments import add_interaction_arguments, add_pval_arguments, add_split_arguments

SPLIT_CHOICES = ("train", "val", "validation", "test", "all")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def add_training_arguments(parser, *, trials=True):
    parser.add_argument("--epochs", type=positive_int, help="Maximum epochs per trial or model.")
    parser.add_argument("--patience", type=positive_int, help="Early-stopping patience.")
    parser.add_argument("--batch-size", type=positive_int, help="Training batch size.")
    if trials:
        parser.add_argument("--trials", type=positive_int, help="Number of Optuna trials.")


def add_device_argument(parser, default="auto"):
    parser.add_argument("--device", default=default, help="PyTorch device (auto, cpu, mps, cuda, or cuda:0).")


def add_results_arguments(parser):
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Split data directory (default: data).")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Model and output directory (default: results).")
    parser.add_argument("--model-path", type=Path, help="Override the checkpoint path in --results-dir.")


def build_parser():
    parser = argparse.ArgumentParser(prog="philm", description="Learn phage–host associations from metagenomic profiles.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Split profiles, train, evaluate, and infer phage–host interactions.")
    add_split_arguments(run, raw_required=False)
    run.add_argument("--data-dir", type=Path, help="Use existing split files instead of raw profiles.")
    run.add_argument("--eval-split", choices=SPLIT_CHOICES, default="test", help="Splits to evaluate (default: test).")
    run.add_argument("--interaction-batch-size", type=positive_int, default=16, help="Batch size for interaction inference.")
    run.add_argument("--representations", action="store_true", help="Also extract and combine the latent representations for all splits.")
    run.add_argument("--permutations", type=positive_int, help="Also estimate empirical p-values using this many null models.")
    run.add_argument("--q-threshold", type=float, help="With --permutations, also write pairs below this BH q-value.")
    add_device_argument(run)
    add_training_arguments(run)

    split = commands.add_parser("split", help="Align, preprocess, and split paired abundance tables.")
    add_split_arguments(split)

    train = commands.add_parser("train", help="Train from prepared files or a legacy training YAML.")
    train.add_argument("-c", "--config", type=Path, help="Use a custom training YAML.")
    train.add_argument("--data-dir", type=Path, default=Path("data"), help="Prepared split directory (default: data).")
    train.add_argument("--outdir", type=Path, default=Path("."), help="Directory for results and checkpoints (default: current directory).")
    add_device_argument(train, default=None)
    add_training_arguments(train)

    for command, description in (
        ("evaluate", "Generate predictions, metrics, and a summary."),
        ("predict", "Predict prokaryotic profiles from phage profiles."),
        ("repr", "Extract latent representations and optionally combine splits."),
    ):
        stage = commands.add_parser(command, help=description)
        add_results_arguments(stage)
        stage.add_argument("-c", "--config", type=Path, help="Use a custom YAML instead of the standard directory layout.")
        stage.add_argument("--split", choices=SPLIT_CHOICES, default="test", help="Dataset split to process (default: test).")
        stage.add_argument("--batch-size", type=positive_int, help="Inference batch size (default: 512 without a config).")
        add_device_argument(stage, default=None)
        if command == "predict":
            stage.add_argument("--input-profile", type=Path, help="Use a headerless phage matrix instead of a split file.")

    summarize = commands.add_parser("summarize", help="Summarize existing evaluation TSV files.")
    summarize.add_argument("prefix", type=Path, help="Evaluation file prefix, e.g. results/PHILM_predict_test.")
    summarize.add_argument("--out", type=Path, help="Write the summary to this file instead of standard output.")

    interaction = commands.add_parser("interaction", help="Infer gradient-based phage–host scores.")
    add_interaction_arguments(interaction)

    permute = commands.add_parser("permute", help="Train and score null models, then estimate empirical p-values.")
    add_results_arguments(permute)
    add_training_arguments(permute, trials=False)
    add_device_argument(permute, default=None)
    permute.add_argument("-c", "--config", type=Path, help="Use a legacy YAML to train one null model only.")
    mode = permute.add_mutually_exclusive_group()
    mode.add_argument("--count", type=positive_int, help="Number of null models. IDs start at zero.")
    mode.add_argument("--perm-id", type=int, help="Train and score one null model, for use in job arrays.")
    permute.add_argument("--seed", type=int, help="Override the seed for a single null model.")
    permute.add_argument("--best-params", type=Path, help="Override the best-parameters YAML in --results-dir.")
    permute.add_argument("--observed", type=Path, help="Use existing observed scores from the same split and scoring method.")
    permute.add_argument("--split", choices=SPLIT_CHOICES, default="train", help="Split for scoring (default: train).")
    permute.add_argument("--interaction-batch-size", type=positive_int, default=16, help="Batch size for interaction inference.")
    permute.add_argument("--out", type=Path, help="Combined p-value TSV path when using --count.")
    permute.add_argument("--q-threshold", type=float, help="With --count, also write pairs below this BH q-value.")

    pval = commands.add_parser("pval", help="Calculate empirical p-values from existing interaction files.")
    add_pval_arguments(pval)
    return parser


def dispatch(args, parser):
    from . import workflow

    command = args.command
    q_threshold = getattr(args, "q_threshold", None)
    if q_threshold is not None and not 0 < q_threshold <= 1:
        parser.error("--q-threshold must be greater than zero and at most one.")
    if command == "run":
        provided = args.bact_arc is not None or args.phage is not None
        if (args.data_dir and provided) or (not args.data_dir and not (args.bact_arc and args.phage)):
            parser.error("philm run requires either --data-dir or both --bact-arc and --phage.")
        if args.q_threshold is not None and not args.permutations:
            parser.error("--q-threshold requires --permutations for philm run.")
        workflow.run(args)
    elif command == "split":
        workflow.split_data(args, args.outdir)
    elif command == "train":
        if args.config:
            from .config import read_config
            from .model.train import train

            config = read_config(args.config)
            config["model"].update(workflow.training_settings(args, config["model"]))
            if args.device:
                config.setdefault("runtime", {})["device"] = args.device
            train(config)
        else:
            outdir = args.outdir.resolve()
            workflow.train_from_directory(
                args.data_dir.resolve(), outdir / "results", outdir / "checkpoints",
                workflow.training_settings(args), args.device or "auto",
            )
    elif command == "evaluate":
        for config in workflow.inference_configs(args, "evaluate"):
            workflow.evaluate_and_summarize(config)
    elif command == "predict":
        from .model.predict import predict

        for config in workflow.inference_configs(args, "predict"):
            predict(config)
    elif command == "repr":
        workflow.extract_representations(
            workflow.inference_configs(args, "repr"),
            data_dir=args.data_dir, results_dir=args.results_dir,
            combine=not args.config and args.split == "all",
        )
    elif command == "summarize":
        from .scripts.summarize import summarize

        if args.out:
            workflow.summarize_to_file(args.prefix, args.out)
        else:
            summarize(args.prefix)
    elif command == "interaction":
        from .scripts.infer_interactions import run_interaction

        run_interaction(args)
    elif command == "permute":
        if args.count and (args.config or args.seed is not None):
            parser.error("--count cannot be used with --config or --seed.")
        if not (args.count or args.config or args.perm_id is not None):
            parser.error("philm permute requires --count, --perm-id, or --config.")
        if args.perm_id is not None and args.perm_id < 0:
            parser.error("--perm-id must be non-negative.")
        if not args.count and (args.out or args.observed or args.q_threshold is not None):
            parser.error("--out, --observed, and --q-threshold require --count.")
        workflow.permute(args)
    elif command == "pval":
        from .scripts.permutation_pvalues import calculate_pvalues

        pattern = args.perm_glob or str(
            Path(glob.escape(str(args.results_dir))) / "permutation_null" / "perm_*" / "PHILM_perm_*.raw_gradient.tsv"
        )
        paths = sorted(glob.glob(pattern))
        if not paths:
            parser.error(f"No permutation files matched: {pattern}")
        calculate_pvalues(
            args.observed or args.results_dir / workflow.OBSERVED,
            paths,
            args.out or args.results_dir / "PHILM_pvalues.tsv",
            norm_mode=args.norm_mode, q_threshold=args.q_threshold,
        )


def main(argv=None):
    import yaml

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        dispatch(args, parser)
    except (OSError, ValueError, RuntimeError, KeyError, UnpicklingError, yaml.YAMLError) as exc:
        parser.exit(1, f"philm {args.command}: {exc}\n")

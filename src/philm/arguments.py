"""Argument definitions shared by the installed and legacy entry points."""

from pathlib import Path


def add_split_arguments(parser, *, raw_required=True):
    parser.add_argument(
        "-b",
        "--bact-arc",
        required=raw_required,
        help="Input bacterial/archaeal profile table. Rows are taxa and columns are samples.",
    )
    parser.add_argument(
        "-p",
        "--phage",
        required=raw_required,
        help="Input phage profile table. Rows are taxa and columns are samples.",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        type=Path,
        required=True,
        help="Output directory for the split files." if raw_required else "New output directory for the analysis.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Optional abundance cutoff. Values below this cutoff are set to zero "
            "before removing all-zero features."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=777,
        help="Random seed used to shuffle samples before splitting. Default: 777.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of samples assigned to the training set. Default: 0.8.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of samples assigned to the validation set. Default: 0.1.",
    )
    parser.add_argument(
        "--transform",
        choices=["log2", "clr", "none"],
        default="log2",
        help=(
            "Transformation applied to normalized profiles before writing "
            "Bact_arc_train.tsv, Phage_train.tsv, etc. "
            "Default: log2, matching the original script."
        ),
    )


def add_interaction_arguments(parser):
    parser.add_argument("-c", "--config", default=None,
                        help="Optional YAML config. Useful for model path, batch size, hidden_size, and data path.")
    parser.add_argument("--best-params", default=None,
                        help="Optional YAML containing hidden_size. By default it is inferred from the checkpoint.")
    parser.add_argument("--model-path", default=None,
                        help="Trained model state_dict path. Overrides config model.path.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Directory for the default checkpoint and output (default: results).")
    parser.add_argument("--hidden-size", type=int, default=None,
                        help="Hidden size used during training. Overrides config/best-params.")

    parser.add_argument("--data-dir", default="data", help="Data directory containing profile/name files.")
    parser.add_argument("--split", default="train", choices=["train", "val", "validation", "test", "all"],
                        help="Which normalized profile to use for attribution. Default: train.")
    parser.add_argument("--input-profile", default=None,
                        help="Optional explicit input profile path. If set, --split is ignored for the profile path.")
    parser.add_argument("--use-no-clr", action="store_true",
                        help="Use *_no_clr.tsv files when constructing profile path from --split.")

    parser.add_argument("--input-prefix", default="Phage",
                        help="Input profile prefix. Default: Phage.")
    parser.add_argument("--output-prefix", default="Bact_arc",
                        help="Output feature-name prefix. Default: Bact_arc.")
    parser.add_argument("--input-feature-names", default=None,
                        help="Input feature names. Default: Phage_feature_names.txt in --data-dir.")
    parser.add_argument("--output-feature-names", default=None,
                        help="Output feature names. Default: Bact_arc_feature_names.txt in --data-dir.")

    parser.add_argument("--score-mode", default="gradient", choices=["gradient", "grad_x_input"],
                        help="gradient = mean(dy_j/dx_i). grad_x_input = mean(x_i * dy_j/dx_i); Default: gradient.")
    parser.add_argument("--phage-normalize", default="signed_zscore",
                        choices=["signed_zscore", "abs_zscore_keep_sign", "none"],
                        help=(
                            "Normalize final interaction scores across bacteria separately for each phage. "
                            "none = no normalization. signed_zscore = (score - phage_mean) / phage_std. "
                            "abs_zscore_keep_sign = z-score abs(score) per phage, then restore original sign. "
                            "Default: signed_zscore."
                        ))
    parser.add_argument("--phage-normalize-eps", type=float, default=1e-12,
                        help="Small value used to avoid division by zero during phage-wise normalization. Default: 1e-12.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size for gradient inference. If omitted, uses config model.batch_size, otherwise 16.")
    parser.add_argument("--device", default=None,
                        help="auto, cpu, mps, cuda, or cuda:0. Defaults to the config or auto.")

    parser.add_argument("--out", default=None,
                        help="Output TSV path. Defaults to PHILM_interactions.tsv in --results-dir.")
    parser.add_argument("--sort-by", default="none", choices=["none", "abs", "signed"],
                        help="Sort output rows. Use abs for strongest interactions first. Default: none.")
    parser.add_argument("--rank-score", default="normalized", choices=["normalized", "raw"],
                        help=(
                            "Score column used for --sort-by, --top-n, and --min-abs-score. "
                            "Default: normalized, which preserves the previous behavior when "
                            "--phage-normalize is not none."
                        ))
    parser.add_argument("--top-n", type=int, default=None,
                        help="Only write the top N rows after sorting, or first N rows if --sort-by none.")
    parser.add_argument("--min-abs-score", type=float, default=None,
                        help="Only write rows with abs(selected ranking score) >= this value.")
    parser.add_argument("--no-header", action="store_true", help="Write output without a header line.")
    parser.add_argument("--progress-every", type=int, default=1,
                        help="Print progress every N batches to stderr. Use 0 to disable.")


def add_pval_arguments(parser):
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Directory for default observed, null, and output paths (default: results).")
    parser.add_argument(
        "--observed",
        type=Path,
        help="Observed interaction TSV. Defaults to PHILM_interactions.tsv in --results-dir.",
    )
    parser.add_argument(
        "--perm-glob", "--perm_glob",
        help="Quoted glob for permutation TSVs. Defaults to the null scores under --results-dir.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output TSV path. Defaults to PHILM_pvalues.tsv in --results-dir.",
    )
    parser.add_argument(
        "--norm-mode", "--norm_mode",
        choices=("auto", "force", "off"),
        default="auto",
        help=(
            "How to handle normalized_score. off: use as-is; force: recompute "
            "from raw_score per phage; auto: recompute only when normalized_score "
            "appears to be a copy of raw_score."
        ),
    )
    parser.add_argument("--q-threshold", type=float, help="Also write a TSV containing pairs below this BH q-value.")

"""Compatibility entry point for `philm pval`."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from philm.cli import main

    main(["pval", "--observed", "results/PHILM_gradient_signed_interactions.train.tsv", *sys.argv[1:]])

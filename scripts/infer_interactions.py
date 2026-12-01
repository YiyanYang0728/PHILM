"""Compatibility entry point for `philm interaction`."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from philm.cli import main

    main(["interaction", "--out", "results/PHILM_gradient_signed_interactions.tsv", *sys.argv[1:]])

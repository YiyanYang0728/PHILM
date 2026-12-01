"""Keep the v0.0.1 console entry points available to existing scripts."""

import sys
from pathlib import Path

from .cli import main as philm_main


def main():
    command = Path(sys.argv[0]).name.removeprefix("philm-")
    if command == "permutate":
        command = "permute"
    defaults = {
        "interaction": ["--out", "results/PHILM_gradient_signed_interactions.tsv"],
        "pval": ["--observed", "results/PHILM_gradient_signed_interactions.train.tsv"],
    }
    philm_main([command, *defaults.get(command, []), *sys.argv[1:]])

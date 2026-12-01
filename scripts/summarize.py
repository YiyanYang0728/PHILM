"""Compatibility entry point for `philm summarize`."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from philm.cli import main

    main(["summarize", *sys.argv[1:]])

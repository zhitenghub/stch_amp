"""Run the Basic CVAE positive-mode de novo baseline."""

from __future__ import print_function

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hydramp_family import run_cli


if __name__ == "__main__":
    raise SystemExit(run_cli("Basic"))

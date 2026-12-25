"""Launcher entry point for the Shelby bridge on port 8026."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    script = Path(__file__).resolve().parent / "shelby_bridge.py"
    completed = subprocess.run([sys.executable, str(script), *sys.argv[1:]])
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())

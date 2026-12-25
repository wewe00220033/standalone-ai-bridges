"""Entry point for the Doko bridge on port 8027."""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import doko_bridge


if __name__ == "__main__":
    doko_bridge.main(sys.argv[1:])

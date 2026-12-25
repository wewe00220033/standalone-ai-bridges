"""Standalone launcher for LiteLLM Proxy :8030."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

BASE_DIR = Path(__file__).resolve().parent

DEFAULTS = {
    "PROXY_GATEWAY_URL": "http://127.0.0.1:8029",
    "CAPRIOLE_CONNECT_TIMEOUT_SEC": "8",
    "CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS": "5",
    "CAPRIOLE_NETWORK_BLIP_ENABLED": "1",
    "CAPRIOLE_ELASTIC_RESERVE_ENABLED": "1",
    "CAPRIOLE_TURN_STATUS_ENABLED": "1",
    "CAPRIOLE_CANDIDATES_FALLBACK_ENABLED": "1",
    "PROXY_DYNAMIC_SCORING_ENABLED": "1",
    "CAPRIOLE_IDLE_TIMEOUT_SEC": "45",
    "CAPRIOLE_FIRST_TEXT_TIMEOUT_SEC": "255",
    "CAPRIOLE_TURN_BUDGET_SEC": "275",
    "CAPRIOLE_REFUSAL_CLEAN_RETRIES": "2",
    "CAPRIOLE_POOL_LOW_WATERMARK": "12",
    "CAPRIOLE_PREWARM_ENABLED": "1",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Start standalone Astra LiteLLM proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("ASTRA_PORT", "8030")))
    args = parser.parse_args()

    for name, value in DEFAULTS.items():
        os.environ.setdefault(name, value)
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    os.chdir(BASE_DIR)

    sys.argv = [
        "litellm",
        "--config",
        str(BASE_DIR / "config.yaml"),
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    runpy.run_module("litellm.proxy.proxy_cli", run_name="__main__")


if __name__ == "__main__":
    main()

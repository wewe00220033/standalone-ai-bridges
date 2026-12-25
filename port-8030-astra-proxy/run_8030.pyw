"""Windowed background runner for LiteLLM Proxy :8030 (safe under pythonw.exe)."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "proxy_8030.log"


# Set here for good, over any value of the same name in the Windows user environment: an old
# CAPRIOLE_CONNECT_TIMEOUT_SEC=5 there used to win over this file. To change one, edit it here and restart :8030.
FIXED_ENV = {
    "CAPRIOLE_CONNECT_TIMEOUT_SEC": "8",
    "CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS": "5",
    "CAPRIOLE_NETWORK_BLIP_ENABLED": "1",
    "CAPRIOLE_ELASTIC_RESERVE_ENABLED": "1",
    "CAPRIOLE_TURN_STATUS_ENABLED": "1",
    "CAPRIOLE_CANDIDATES_FALLBACK_ENABLED": "1",
    "PROXY_DYNAMIC_SCORING_ENABLED": "1",
    # DEEP-THINK-BALADI-01. Upstream sends ": heartbeat" every 15 s while the model thinks or searches the web:
    # three missing ones = a dead proxy. A live stream may think for 255 s; the turn ends at 275 s, before OpenCode/Bun
    # drops the request at 300 s. The defaults inside the modules (120 / 180 / 240) are for other callers and stay.
    "CAPRIOLE_IDLE_TIMEOUT_SEC": "45",
    "CAPRIOLE_FIRST_TEXT_TIMEOUT_SEC": "255",
    "CAPRIOLE_TURN_BUDGET_SEC": "275",
    # B-8: extra bounded clean retries when the repair reply still trips a false tool refusal (0 disables).
    "CAPRIOLE_REFUSAL_CLEAN_RETRIES": "2",
}
# Only used when the environment does not set them.
DEFAULT_ENV = {
    "CAPRIOLE_POOL_LOW_WATERMARK": "12",
    "CAPRIOLE_PREWARM_ENABLED": "1",
}


def apply_env() -> str:
    """Set the variables above; return the [BOOT_ENV] log line."""
    os.environ.update(FIXED_ENV)
    for name, value in DEFAULT_ENV.items():
        os.environ.setdefault(name, value)
    shown = " ".join(f"{name}={os.environ.get(name)}" for name in (*FIXED_ENV, *DEFAULT_ENV))
    return f"[BOOT_ENV] {shown} PROXY_SOURCES_YAML_PATH={os.environ.get('PROXY_SOURCES_YAML_PATH', '')!r}"


def main() -> None:
    os.chdir(str(ROOT))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ["PYTHONPATH"] = str(ROOT)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    boot_env = apply_env()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # Rotate > 5 MB log cleanly on startup so disk usage stays bounded
    if LOG_FILE.exists() and LOG_FILE.stat().st_size > 5 * 1024 * 1024:
        bak = LOG_DIR / "proxy_8030.log.1"
        if bak.exists():
            bak.unlink()
        LOG_FILE.replace(bak)

    log_fp = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
    os.dup2(log_fp.fileno(), 1)
    os.dup2(log_fp.fileno(), 2)
    sys.stdout = log_fp
    sys.stderr = log_fp
    print(boot_env, flush=True)

    sys.argv = [
        "litellm",
        "--config",
        str(ROOT / "config.yaml"),
        "--host",
        "127.0.0.1",
        "--port",
        "8030",
    ]
    runpy.run_module("litellm.proxy.proxy_cli", run_name="__main__")


if __name__ == "__main__":
    main()

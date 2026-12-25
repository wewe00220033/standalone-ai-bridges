"""Dedicated OpenCode bridge on port 8026 wrapping ChatGPT Shelby (gpt-5-3-high only)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List

BASE_DIR = Path(__file__).resolve().parent
SHARED_PARENT = BASE_DIR.parent
if str(SHARED_PARENT) not in sys.path:
    sys.path.insert(0, str(SHARED_PARENT))

from shared_bridge_core import BridgeDriver, ConfigManager, load_module_from_path, run_bridge_cli  # noqa: E402

DEFAULT_CONFIG: Dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8026,
    "provider_script": str(BASE_DIR / "shelby_chat.py"),
    "exposed_models": [
        {
            "id": "gpt-5-3-high",
            "name": "🧠 GPT-5.3 High / GPT-6 Thinking (Shelby)",
            "thinking": True,
            "locked": False,
        }
    ],
    "strict_exposed_models": True,
    "allow_internal_fallback": False,
    "timeout_seconds": 120,
    "max_total_chars": 64000,
    "proxy": {"mode": "none", "single_proxy": "", "custom_proxies": [], "proxies_file": "proxies/custom_proxies.txt"},
    "rate_limit": {"min_delay_sec": 0, "max_delay_sec": 0},
    "refusal_guard": {"enabled": True, "threshold": 2},
    "titling_bypass": True,
    "strip_tags": ["instructions", "system-update", "mcp_instructions"],
}


def build_driver() -> BridgeDriver:
    cfg_mgr = ConfigManager(
        Path(os.environ.get("SHELBY_CONFIG_FILE", "").strip() or (BASE_DIR / "shelby_config.json")),
        DEFAULT_CONFIG,
    )
    cfg = cfg_mgr.get()
    loaded_provider_script = str(Path(cfg["provider_script"]))
    max_chars = int(cfg.get("max_total_chars") or 64000)
    shelby_mod = load_module_from_path("shelby_upstream_module", Path(loaded_provider_script))

    def call_stream(up_msgs: List[Dict[str, str]], model_id: str, opts: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        live_cfg = opts.get("cfg") or cfg_mgr.get()
        return shelby_mod.stream_ask(
            up_msgs,
            model=model_id,
            image_inputs=opts.get("image_inputs") or None,
            timeout_seconds=int(live_cfg.get("timeout_seconds") or 120),
            proxy=opts.get("proxy"),
            rotate_per_turn=True,
        )

    return BridgeDriver(
        provider_id="shelby",
        display_name="ChatGPT Shelby OpenCode Bridge",
        base_dir=BASE_DIR,
        config_manager=cfg_mgr,
        supports_system_role=True,
        call_stream_fn=call_stream,
        default_thinking_forced=True,
        max_total_chars=max_chars,
        extra_health_fn=lambda: {
            "provider_script": loaded_provider_script,
            "configured_provider_script": str(cfg_mgr.get().get("provider_script")),
            "max_total_chars": max_chars,
            "upstream_models_total": len(getattr(shelby_mod, "SHELBY_MODELS", {})),
            "capabilities": {
                "gpt-5-3-high": {
                    "vision": True,
                    "image_gen": False,
                    "role": "visual_judge_primary",
                }
            },
        },
    )


if __name__ == "__main__":
    run_bridge_cli(build_driver)

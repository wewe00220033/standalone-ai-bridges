"""Dedicated OpenCode bridge on port 8027 wrapping ChatGPT Doko / Duck.ai (2 Thinking models only).

Also hosts the central thread-safe rate/queue coordinator (`DokoCentralRateCoordinator`):
  - Enforces concurrency=1 across parallel processes/callers
  - Escalates backoff on HTTP 429: 30-60s -> 60-120s -> 120-240s
  - Honors Retry-After
  - Resets backoff level to 0 ONLY after N consecutive successes (default: 3, configurable)
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

BASE_DIR = Path(__file__).resolve().parent
SHARED_PARENT = BASE_DIR.parent
if str(SHARED_PARENT) not in sys.path:
    sys.path.insert(0, str(SHARED_PARENT))

from shared_bridge_core import BridgeDriver, ConfigManager, load_module_from_path  # noqa: E402
from shared_bridge_core.io_utils import atomic_write_json, ensure_headless_stdio  # noqa: E402
from shared_bridge_core.openai_server import _update_health_snapshot, create_bridge_app  # noqa: E402

DEFAULT_CONFIG: Dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8027,
    "provider_script": str(BASE_DIR / "doko_chat.py"),
    "exposed_models": [
        {"id": "gpt-6-luna", "name": "🦆🧠 GPT-6 Luna (Thinking - Doko)", "thinking": True, "locked": False},
        {"id": "claude-haiku-5-5", "name": "🦆🧠 Claude Haiku 5.5 (Thinking - Doko)", "thinking": True, "locked": False},
    ],
    "strict_exposed_models": True,
    "allow_internal_fallback": False,
    "reasoning_forced": True,
    "reasoning_effort": "low",
    "web_search_chat_default": False,
    "allow_web_search_with_tools": False,
    "max_total_chars": 58000,
    "proxy": {"mode": "none", "single_proxy": "", "custom_proxies": [], "proxies_file": "proxies/custom_proxies.txt"},
    "rate_limit": {"min_delay_sec": 10, "max_delay_sec": 15, "reset_after_successes": 3},
    "refusal_guard": {"enabled": True, "threshold": 2},
    "titling_bypass": True,
    "strip_tags": ["instructions", "system-update", "mcp_instructions"],
}

RATE_STATE_PATH = BASE_DIR / "raw_logs" / ".duck_global_rate.json"


class DokoCentralRateCoordinator:
    """Thread-safe concurrency=1 queue & reset-after-N-successes backoff coordinator."""

    BASE_MIN_DELAY = 10.0
    BASE_MAX_DELAY = 15.0
    BACKOFF_TIERS = ((30.0, 60.0), (60.0, 120.0), (120.0, 240.0))

    def __init__(
        self,
        state_path: Path | None = None,
        *,
        reset_after_successes: int | None = None,
        in_flight_ttl_sec: float = 180.0,
        now_fn: Callable[[], float] | None = None,
        rand_fn: Callable[[float, float], float] | None = None,
    ) -> None:
        self.state_path = state_path or RATE_STATE_PATH
        env_n = int(os.environ.get("DOKO_RESET_AFTER_SUCCESSES", "3") or "3")
        self.reset_after_successes = max(1, env_n if reset_after_successes is None else int(reset_after_successes))
        self.in_flight_ttl_sec = float(in_flight_ttl_sec)
        self.now_fn = now_fn or time.time
        self.rand_fn = rand_fn or random.uniform
        self._lock = threading.Lock()
        self._in_flight_owner: Optional[str] = None
        self._in_flight_until: float = 0.0
        self._waiting_owners: List[str] = []

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    def _default_state(self) -> Dict[str, Any]:
        return {
            "level": 0,
            "consecutive_successes": 0,
            "reset_after_successes": self.reset_after_successes,
            "last_request_ts": 0.0,
            "retry_after_until": 0.0,
            "updated_at": None,
            "pid": os.getpid(),
        }

    def _read_state(self) -> Dict[str, Any]:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = self._default_state()
                merged.update({k: raw.get(k) for k in merged if k in raw})
                merged["level"] = max(0, int(merged.get("level") or 0))
                merged["consecutive_successes"] = max(0, int(merged.get("consecutive_successes") or 0))
                merged["reset_after_successes"] = self.reset_after_successes
                merged["last_request_ts"] = float(merged.get("last_request_ts") or 0.0)
                merged["retry_after_until"] = float(merged.get("retry_after_until") or 0.0)
                return merged
        except Exception:
            pass
        return self._default_state()

    def _write_state(self, state: Dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.state_path, {**state, "updated_at": self._now_iso(), "pid": os.getpid()})

    def _delay_range(self, level: int) -> tuple[float, float]:
        if level <= 0:
            return self.BASE_MIN_DELAY, self.BASE_MAX_DELAY
        return self.BACKOFF_TIERS[min(level, len(self.BACKOFF_TIERS)) - 1]

    def _clear_expired_lease(self, now: float) -> None:
        if self._in_flight_owner and now >= self._in_flight_until:
            self._in_flight_owner = None
            self._in_flight_until = 0.0

    def status(self) -> Dict[str, Any]:
        with self._lock:
            now = self.now_fn()
            self._clear_expired_lease(now)
            st = self._read_state()
            lo, hi = self._delay_range(st["level"])
            return {
                "ok": True,
                "level": st["level"],
                "delay_range": [lo, hi],
                "consecutive_successes": st["consecutive_successes"],
                "reset_after_successes": self.reset_after_successes,
                "last_request_ts": st["last_request_ts"],
                "retry_after_remaining_sec": round(max(0.0, st["retry_after_until"] - now), 2),
                "in_flight_active": bool(self._in_flight_owner),
                "in_flight_owner": self._in_flight_owner,
                "queue_waiting": len(self._waiting_owners),
                "concurrency": 1,
            }

    def acquire(self, owner: str) -> Dict[str, Any]:
        own = str(owner or "").strip() or "anon"
        with self._lock:
            now = self.now_fn()
            self._clear_expired_lease(now)
            st = self._read_state()
            lo, hi = self._delay_range(st["level"])

            if self._in_flight_owner and self._in_flight_owner != own:
                if own not in self._waiting_owners:
                    self._waiting_owners.append(own)
                return {
                    "ok": True,
                    "granted": False,
                    "busy": True,
                    "holder": self._in_flight_owner,
                    "queue_waiting": len(self._waiting_owners),
                    "retry_in_sec": 1.5,
                    "level": st["level"],
                    "delay_range": [lo, hi],
                }

            # Honor strict FIFO order when queue is non-empty
            if self._waiting_owners and self._waiting_owners[0] != own:
                if own not in self._waiting_owners:
                    self._waiting_owners.append(own)
                return {
                    "ok": True,
                    "granted": False,
                    "busy": True,
                    "holder": self._waiting_owners[0],
                    "queue_waiting": len(self._waiting_owners),
                    "retry_in_sec": 1.0,
                    "level": st["level"],
                    "delay_range": [lo, hi],
                }

            if own in self._waiting_owners:
                self._waiting_owners.remove(own)

            last = float(st["last_request_ts"])
            elapsed = (now - last) if last > 0 else float("inf")
            cooldown_wait = round(self.rand_fn(lo, hi), 2) if elapsed < lo else 0.0
            retry_wait = round(max(0.0, float(st["retry_after_until"]) - now), 2)
            wait_s = max(cooldown_wait, retry_wait)
            st["last_request_ts"] = now + wait_s
            self._write_state(st)
            self._in_flight_owner = own
            self._in_flight_until = now + wait_s + self.in_flight_ttl_sec
            return {
                "ok": True,
                "granted": True,
                "owner": own,
                "wait_s": wait_s,
                "level": st["level"],
                "delay_range": [lo, hi],
                "consecutive_successes": st["consecutive_successes"],
                "reset_after_successes": self.reset_after_successes,
            }

    def release(self, owner: str) -> Dict[str, Any]:
        own = str(owner or "").strip()
        with self._lock:
            released = False
            if self._in_flight_owner and (not own or self._in_flight_owner == own):
                self._in_flight_owner = None
                self._in_flight_until = 0.0
                released = True
            if own in self._waiting_owners:
                self._waiting_owners.remove(own)
            return {"ok": True, "released": released, "in_flight_active": bool(self._in_flight_owner)}

    def report(self, *, owner: str, outcome: str, retry_after_sec: float | None = None) -> Dict[str, Any]:
        own = str(owner or "").strip()
        kind = str(outcome or "").strip().lower()
        with self._lock:
            now = self.now_fn()
            st = self._read_state()
            prev_level = int(st["level"])
            if kind == "success":
                streak = int(st["consecutive_successes"]) + 1
                if prev_level > 0 and streak >= self.reset_after_successes:
                    st["level"] = 0
                    st["consecutive_successes"] = 0
                elif prev_level > 0:
                    st["consecutive_successes"] = streak
                else:
                    st["consecutive_successes"] = 0
            elif kind == "429":
                st["level"] = min(prev_level + 1, len(self.BACKOFF_TIERS))
                st["consecutive_successes"] = 0
                if retry_after_sec is not None and float(retry_after_sec) > 0:
                    st["retry_after_until"] = max(float(st["retry_after_until"]), now + float(retry_after_sec))
            self._write_state(st)
            if self._in_flight_owner and (not own or self._in_flight_owner == own):
                self._in_flight_owner = None
                self._in_flight_until = 0.0
            lo, hi = self._delay_range(int(st["level"]))
            return {
                "ok": True,
                "outcome": kind,
                "prev_level": prev_level,
                "level": int(st["level"]),
                "delay_range": [lo, hi],
                "consecutive_successes": int(st["consecutive_successes"]),
                "reset_after_successes": self.reset_after_successes,
                "retry_after_remaining_sec": round(max(0.0, float(st["retry_after_until"]) - now), 2),
            }


def attach_rate_coordinator_routes(app: Any, coordinator: DokoCentralRateCoordinator) -> None:
    """Mount central rate/queue HTTP routes on the Doko FastAPI app (no shared_bridge_core edits)."""
    from fastapi import Request
    from fastapi.responses import JSONResponse

    def doko_rate_status():
        return JSONResponse(coordinator.status())

    async def doko_rate_acquire(request):
        raw = await request.body()
        body = json.loads(raw.decode("utf-8")) if raw else {}
        return JSONResponse(coordinator.acquire(str((body or {}).get("owner") or "")))

    async def doko_rate_release(request):
        raw = await request.body()
        body = json.loads(raw.decode("utf-8")) if raw else {}
        return JSONResponse(coordinator.release(str((body or {}).get("owner") or "")))

    async def doko_rate_report(request):
        raw = await request.body()
        body = json.loads(raw.decode("utf-8")) if raw else {}
        ra_raw = (body or {}).get("retry_after_sec")
        ra = float(ra_raw) if ra_raw not in (None, "") else None
        return JSONResponse(
            coordinator.report(
                owner=str((body or {}).get("owner") or ""),
                outcome=str((body or {}).get("outcome") or ""),
                retry_after_sec=ra,
            )
        )

    for fn in (doko_rate_acquire, doko_rate_release, doko_rate_report):
        fn.__annotations__["request"] = Request

    app.add_api_route("/v1/doko/rate/status", doko_rate_status, methods=["GET"])
    app.add_api_route("/v1/doko/rate/acquire", doko_rate_acquire, methods=["POST"])
    app.add_api_route("/v1/doko/rate/release", doko_rate_release, methods=["POST"])
    app.add_api_route("/v1/doko/rate/report", doko_rate_report, methods=["POST"])


def _doko_image_args(image_inputs: Any) -> List[str]:
    """VIS-01 (2026-12-21): images the shared server extracted from image_url parts, in the forms
    doko_chat._encode_image_item can encode natively (data:image/... URI or an existing local file).

    Before this, call_stream ignored opts["image_inputs"], so :8027 only saw the "[image omitted]" text.
    http(s) URLs are skipped: doko_chat only reads data URIs / local paths (no network fetch here).
    """
    out: List[str] = []
    for ref in image_inputs or ():
        if not isinstance(ref, str):
            continue
        s = ref.strip()
        if not s:
            continue
        if s.startswith("data:image/"):
            out.append(s)
            continue
        if s.startswith(("http://", "https://")):
            continue
        try:
            if Path(s).is_file() and Path(s).stat().st_size > 0:
                out.append(s)
        except OSError:
            continue
    return out


def build_driver() -> BridgeDriver:
    cfg_path = Path(os.environ.get("DOKO_CONFIG_FILE", "").strip() or (BASE_DIR / "doko_config.json"))
    cfg_mgr = ConfigManager(cfg_path, DEFAULT_CONFIG)
    cfg = cfg_mgr.get()
    doko_mod = load_module_from_path("doko_upstream_module", Path(cfg["provider_script"]))

    def call_stream(up_msgs: List[Dict[str, str]], model_id: str, opts: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        live_cfg = opts.get("cfg") or cfg_mgr.get()
        has_tools = bool(opts.get("has_tools", False))
        web_search = bool(
            live_cfg.get("allow_web_search_with_tools", False)
            if has_tools
            else live_cfg.get("web_search_chat_default", False)
        )
        # User contract: ALWAYS run Doko models in Thinking mode (reasoning=True)
        reasoning_enabled = True if live_cfg.get("reasoning_forced", True) else True
        effort = str(live_cfg.get("reasoning_effort") or "low")

        # Build Duck.ai native multi-turn history: user=content_items list, assistant=plain string
        prompt_text = up_msgs[-1]["content"] if up_msgs else ""
        hist: List[Dict[str, Any]] = []
        for m in up_msgs[:-1]:
            r = m.get("role", "user")
            txt = m.get("content", "")
            if r == "assistant":
                hist.append({"role": "assistant", "content": txt})
            else:
                hist.append({"role": "user", "content": [{"type": "text", "text": txt}]})

        images = _doko_image_args(opts.get("image_inputs"))
        client = doko_mod.DuckAIUltimateClient(model=model_id, keep_history=False, proxy=opts.get("proxy"))
        try:
            for ev in client.stream_chat(
                prompt_text,
                model=model_id,
                web_search=web_search,
                reasoning=reasoning_enabled,
                reasoning_effort=effort,
                images=images or None,
                history_override=hist,
            ):
                if ev.get("event") == "done":
                    yield {k: v for k, v in ev.items() if k != "history"}
                else:
                    yield ev
        finally:
            client.close()

    return BridgeDriver(
        provider_id="doko",
        display_name="ChatGPT Doko (Duck.ai Thinking) OpenCode Bridge",
        base_dir=BASE_DIR,
        config_manager=cfg_mgr,
        supports_system_role=False,  # Duck.ai returns HTTP 400 ERR_BAD_REQUEST on role:"system"
        call_stream_fn=call_stream,
        default_thinking_forced=True,
        max_total_chars=58000,
        extra_health_fn=lambda: {
            "provider_script": str(cfg_mgr.get().get("provider_script")),
            "web_search_chat_default": bool(cfg_mgr.get().get("web_search_chat_default", False)),
            "allow_web_search_with_tools": bool(cfg_mgr.get().get("allow_web_search_with_tools", False)),
            "central_queue": {
                "enabled": True,
                "concurrency": 1,
                "reset_after_successes": int((cfg_mgr.get().get("rate_limit") or {}).get("reset_after_successes") or 3),
                "endpoints": [
                    "/v1/doko/rate/status",
                    "/v1/doko/rate/acquire",
                    "/v1/doko/rate/release",
                    "/v1/doko/rate/report",
                ],
            },
            "capabilities": {
                "gpt-6-luna": {"vision": True, "image_gen": True, "role": "visual_judge_backup_1"},
                "claude-haiku-5-5": {"vision": False, "image_gen": False},
            },
        },
    )


def main(argv: Optional[List[str]] = None) -> None:
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="ChatGPT Doko OpenCode Bridge Runner")
    parser.add_argument("--replace", action="store_true", help="Terminate previous instance via pid file before starting")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    driver = build_driver()
    ensure_headless_stdio(driver.base_dir / "raw_logs", driver.provider_id)
    cfg = driver.config_manager.get()
    host = str(cfg.get("host") or args.host or "127.0.0.1")
    port = int(args.port or cfg.get("port") or 8027)
    pid_file = driver.base_dir / "bridge.pid"

    if args.replace and pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if old_pid and old_pid != os.getpid():
                subprocess.run(["taskkill", "/F", "/PID", str(old_pid)], capture_output=True)
                time.sleep(0.4)
        except Exception:
            pass

    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    reset_n = int((cfg.get("rate_limit") or {}).get("reset_after_successes") or 3)
    coordinator = DokoCentralRateCoordinator(reset_after_successes=reset_n)
    app = create_bridge_app(driver)
    attach_rate_coordinator_routes(app, coordinator)
    _update_health_snapshot(driver, {"status": "booting", "pid": os.getpid()})
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()

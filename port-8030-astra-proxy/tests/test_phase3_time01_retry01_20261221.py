"""Offline unit tests for TIME-01 and RETRY-01 in capriole_wire.py (2026-12-21).

Verifies:
- Production defaults (idle=120s, first_text=180s, total=420s, ext=120s, absolute_cap=1200s, max_slow_errors=2)
- Runtime env overrides via CAPRIOLE_* variables
- Active non-empty text stream extends past total_timeout_sec up to absolute_total_cap_sec
- Slow dripping text stops cleanly at absolute_total_cap_sec (saving partial if >= min chars or raising upstream_timeout)
- Keepalive signals / empty text chunks do NOT extend first_text_timeout or idle_timeout or effective_deadline
- Out-queue drain race condition: queued final text + done succeeds even if loop wakes right near deadline
- RETRY-01 caps pre-text slow errors at max_slow_errors=2 (1 retry), supports cap=1 (0 retries), saves on attempt #2,
  and never retries once short text was received.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, List

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auth_registry import GUEST_APP_HEADERS, AuthContext  # noqa: E402
import capriole_wire  # noqa: E402

LONG_TEXT = "تفاصيل دقيقة للمهمة الحالية قبل الانقطاع. " * 20  # >= 500 chars


class _FakeGw:
    base_url = "http://127.0.0.1:8029"

    def __init__(self) -> None:
        self.acquired: List[str] = []
        self.reported: List[str] = []

    async def acquire(self, *, session_key: str, exclude_urls: List[str], target_url: str) -> str:
        url = f"http://10.0.1.{len(self.acquired) + 1}:8080"
        self.acquired.append(url)
        return url

    async def report(self, **kw: Any) -> None:
        self.reported.append(str(kw.get("reason") or ""))


def _ctx() -> AuthContext:
    return AuthContext(mode="guest", headers=GUEST_APP_HEADERS, cookies={}, requires_proxy=True)


def test_time01_retry01_production_defaults() -> None:
    assert capriole_wire.DEFAULT_CONNECT_TIMEOUT_SEC == 10.0
    assert capriole_wire.DEFAULT_FIRST_BYTE_TIMEOUT_SEC == 25.0
    assert capriole_wire.DEFAULT_IDLE_TIMEOUT_SEC == 120.0
    assert capriole_wire.DEFAULT_FIRST_TEXT_TIMEOUT_SEC == 180.0
    assert capriole_wire.DEFAULT_TOTAL_TIMEOUT_SEC == 420.0
    assert capriole_wire.DEFAULT_STREAM_EXTENSION_SEC == 120.0
    assert capriole_wire.DEFAULT_ABSOLUTE_TOTAL_CAP_SEC == 1200.0
    assert capriole_wire.DEFAULT_MAX_SLOW_ERRORS == 2


@pytest.mark.asyncio
async def test_env_overrides_apply_dynamically_for_slow_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPRIOLE_MAX_SLOW_ERRORS", "1")
    monkeypatch.setenv("CAPRIOLE_IDLE_TIMEOUT_SEC", "0.15")
    calls = {"n": 0}

    def fake_stream(**kw: Any) -> None:
        calls["n"] += 1
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("signal", None))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    with pytest.raises(capriole_wire.WireError) as exc:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking",
            message="hi",
            history=[],
            auth_ctx=_ctx(),
            gateway=_FakeGw(),
            enable_auto_refresh=False,
            first_text_timeout_sec=5.0,
            total_timeout_sec=5.0,
        )
    assert exc.value.error_type == "stream_idle_timeout"
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_active_text_stream_extends_past_total_timeout_to_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_stream(**kw: Any) -> None:
        q = kw["out_q"]
        cancel_ev = kw["cancel_ev"]
        q.put(("http_200", None))

        def emit() -> None:
            for idx in range(5):
                if cancel_ev.is_set():
                    return
                q.put(("text", f"part{idx} "))
                time.sleep(0.08)
            q.put(("done", None))

        threading.Thread(target=emit, daemon=True).start()

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    out = await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking",
        message="hi",
        history=[],
        auth_ctx=_ctx(),
        gateway=_FakeGw(),
        enable_auto_refresh=False,
        idle_timeout_sec=0.3,
        first_text_timeout_sec=0.3,
        total_timeout_sec=0.2,
        stream_extension_sec=0.25,
        absolute_total_cap_sec=1.5,
    )
    assert out == "part0 part1 part2 part3 part4 "


@pytest.mark.asyncio
async def test_slow_dripping_text_hits_absolute_total_cap_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_stream(**kw: Any) -> None:
        q = kw["out_q"]
        cancel_ev = kw["cancel_ev"]
        q.put(("http_200", None))

        def emit() -> None:
            while not cancel_ev.is_set():
                q.put(("text", "x"))
                time.sleep(0.06)

        threading.Thread(target=emit, daemon=True).start()

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    with pytest.raises(capriole_wire.WireError) as exc:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking",
            message="hi",
            history=[],
            auth_ctx=_ctx(),
            gateway=_FakeGw(),
            enable_auto_refresh=False,
            idle_timeout_sec=0.5,
            first_text_timeout_sec=0.5,
            total_timeout_sec=0.2,
            stream_extension_sec=0.3,
            absolute_total_cap_sec=0.45,
        )
    assert exc.value.error_type == "upstream_timeout"


@pytest.mark.asyncio
async def test_signals_and_empty_text_do_not_extend_deadline_or_reset_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_stream(**kw: Any) -> None:
        calls["n"] += 1
        q = kw["out_q"]
        cancel_ev = kw["cancel_ev"]
        q.put(("http_200", None))
        q.put(("signal", None))

        def spam_empty() -> None:
            while not cancel_ev.is_set():
                q.put(("text", ""))
                time.sleep(0.04)

        threading.Thread(target=spam_empty, daemon=True).start()

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    with pytest.raises(capriole_wire.WireError) as exc:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking",
            message="hi",
            history=[],
            auth_ctx=_ctx(),
            gateway=_FakeGw(),
            enable_auto_refresh=False,
            idle_timeout_sec=0.18,
            first_text_timeout_sec=1.0,
            total_timeout_sec=1.0,
            stream_extension_sec=0.5,
            absolute_total_cap_sec=2.0,
        )
    assert exc.value.error_type == "stream_idle_timeout"
    assert calls["n"] == 2  # Default RETRY-01 slow cap=2 (1 original + 1 retry)


@pytest.mark.asyncio
async def test_queued_final_chunk_and_done_win_over_close_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_stream(**kw: Any) -> None:
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("text", "COMPLETE_FAST_REPLY"))
        q.put(("done", None))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    out = await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking",
        message="hi",
        history=[],
        auth_ctx=_ctx(),
        gateway=_FakeGw(),
        enable_auto_refresh=False,
        idle_timeout_sec=0.05,
        first_text_timeout_sec=0.05,
        total_timeout_sec=0.05,
    )
    assert out == "COMPLETE_FAST_REPLY"


@pytest.mark.asyncio
async def test_retry01_attempt2_partial_save_and_zero_retry_on_short_text(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) On default cap=2, attempt 1 stalls empty -> attempt 2 emits long text + stalls -> saved cleanly
    calls = {"n": 0}

    def fake_save_on_2(**kw: Any) -> None:
        calls["n"] += 1
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("signal", None))
        if calls["n"] >= 2:
            q.put(("text", LONG_TEXT))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_save_on_2)
    out = await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking",
        message="hi",
        history=[],
        auth_ctx=_ctx(),
        gateway=_FakeGw(),
        enable_auto_refresh=False,
        idle_timeout_sec=0.15,
        first_text_timeout_sec=2.0,
        total_timeout_sec=5.0,
    )
    assert calls["n"] == 2
    assert "[⚠️ PARTIAL_STREAM_CUTOFF: stream_idle_timeout" in out

    # 2) Short text followed by stall MUST NOT retry (pieces already started)
    calls2 = {"n": 0}

    def fake_short_text(**kw: Any) -> None:
        calls2["n"] += 1
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("text", "نص قصير"))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_short_text)
    with pytest.raises(capriole_wire.WireError) as exc2:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking",
            message="hi",
            history=[],
            auth_ctx=_ctx(),
            gateway=_FakeGw(),
            enable_auto_refresh=False,
            idle_timeout_sec=0.15,
            first_text_timeout_sec=2.0,
            total_timeout_sec=5.0,
        )
    assert exc2.value.error_type == "stream_idle_timeout"
    assert calls2["n"] == 1


def test_waterfall_timeouts_config_yaml_and_capriole_wire() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    req_to = cfg["litellm_settings"]["request_timeout"]
    assert req_to == 1500
    assert req_to >= capriole_wire.DEFAULT_ABSOLUTE_TOTAL_CAP_SEC + 300


@pytest.mark.asyncio
async def test_keepalive_flood_still_enforces_first_text_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_flood_stream(**kw: Any) -> None:
        q = kw["out_q"]
        cancel_ev = kw["cancel_ev"]
        q.put(("http_200", None))

        def flood() -> None:
            i = 0
            while not cancel_ev.is_set():
                q.put(("signal", None))
                i += 1
                if i % 50 == 0 and q.qsize() > 1000:
                    time.sleep(0.001)

        threading.Thread(target=flood, daemon=True).start()

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_flood_stream)
    started = time.monotonic()
    with pytest.raises(capriole_wire.WireError) as exc:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking",
            message="hi",
            history=[],
            auth_ctx=_ctx(),
            gateway=_FakeGw(),
            enable_auto_refresh=False,
            first_text_timeout_sec=0.3,
            idle_timeout_sec=2.0,
            total_timeout_sec=3.0,
            max_slow_errors=1,
        )
    elapsed = time.monotonic() - started
    assert exc.value.error_type == "first_text_timeout"
    assert elapsed < 1.2


@pytest.mark.asyncio
async def test_latency_ms_uses_monotonic_clock_consistently(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_latency: List[float] = []

    class _ReportGw(_FakeGw):
        async def report(self, **kw: Any) -> None:
            self.reported.append(str(kw.get("reason") or ""))
            captured_latency.append(float(kw["latency_ms"]))

    def fake_fast_stream(**kw: Any) -> None:
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("text", "OK"))
        q.put(("done", None))

    orig_monotonic = capriole_wire.time.monotonic
    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_fast_stream)
    monkeypatch.setattr(capriole_wire.time, "perf_counter", lambda: orig_monotonic() + 99999.0)

    out = await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking",
        message="hi",
        history=[],
        auth_ctx=_ctx(),
        gateway=_ReportGw(),
        enable_auto_refresh=False,
    )
    assert out == "OK"
    assert len(captured_latency) == 1
    assert 0.0 <= captured_latency[0] < 5000.0


@pytest.mark.asyncio
async def test_whitespace_only_chunks_do_not_extend_deadline_but_preserve_indentation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_ws_drip(**kw: Any) -> None:
        q = kw["out_q"]
        cancel_ev = kw["cancel_ev"]
        q.put(("http_200", None))
        q.put(("text", "ok"))

        def drip() -> None:
            while not cancel_ev.is_set():
                time.sleep(0.05)
                q.put(("text", "   \n"))

        threading.Thread(target=drip, daemon=True).start()

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_ws_drip)
    started = time.monotonic()
    with pytest.raises(capriole_wire.WireError) as exc:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking",
            message="hi",
            history=[],
            auth_ctx=_ctx(),
            gateway=_FakeGw(),
            enable_auto_refresh=False,
            total_timeout_sec=0.2,
            stream_extension_sec=0.35,
            absolute_total_cap_sec=1.5,
            idle_timeout_sec=0.6,
            first_text_timeout_sec=0.6,
            max_slow_errors=1,
        )
    elapsed = time.monotonic() - started
    assert exc.value.error_type == "upstream_timeout"
    assert elapsed < 0.7

    def fake_indent_stream(**kw: Any) -> None:
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("text", "def f():\n"))
        q.put(("text", "    "))
        q.put(("text", "return 1\n"))
        q.put(("done", None))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_indent_stream)
    out = await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking",
        message="hi",
        history=[],
        auth_ctx=_ctx(),
        gateway=_FakeGw(),
        enable_auto_refresh=False,
    )
    assert out == "def f():\n    return 1\n"


@pytest.mark.asyncio
async def test_extended_total_timeout_error_message_reports_actual_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_extended_then_ws(**kw: Any) -> None:
        q = kw["out_q"]
        cancel_ev = kw["cancel_ev"]
        q.put(("http_200", None))

        def emit() -> None:
            q.put(("text", "a"))
            time.sleep(0.1)
            if cancel_ev.is_set():
                return
            q.put(("text", "a"))
            time.sleep(0.1)
            if cancel_ev.is_set():
                return
            q.put(("text", "a"))
            while not cancel_ev.is_set():
                time.sleep(0.05)
                q.put(("text", " "))

        threading.Thread(target=emit, daemon=True).start()

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_extended_then_ws)
    with pytest.raises(capriole_wire.WireError) as exc:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking",
            message="hi",
            history=[],
            auth_ctx=_ctx(),
            gateway=_FakeGw(),
            enable_auto_refresh=False,
            total_timeout_sec=0.18,
            stream_extension_sec=0.25,
            absolute_total_cap_sec=2.0,
            idle_timeout_sec=0.5,
            first_text_timeout_sec=0.5,
            max_slow_errors=1,
        )
    assert exc.value.error_type == "upstream_timeout"
    msg = str(exc.value)
    assert "elapsed" in msg and "deadline" in msg
    m = re.search(r"deadline ([0-9]+(?:\.[0-9]+)?)s", msg)
    assert m is not None and float(m.group(1)) > 0.25

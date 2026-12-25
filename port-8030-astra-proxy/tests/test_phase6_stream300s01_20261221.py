"""Offline unit tests for STREAM-300S-01 (2026-12-21), the 33-minute incident of ses_d6637ae9.

Fix 1 (capriole_wire): status/thread_title/reasoning frames keep the stream alive but are never text and never move
    first_text_timeout / effective_deadline / abs_deadline; a cancelled worker thread cannot outlive the idle window.
Fix 2 (custom_handler): one budget covers the whole buffered streaming turn (wire + repair) -> 504 turn_budget_exhausted.
Fix 3 (tool_codec): "I did not do X" is a refusal only for actions the agent's tools can do and the user allows.
Only local fake servers on 127.0.0.1 are used; :8030/:8029/capriole.ai are never contacted.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, List

from litellm.llms.custom_llm import CustomLLMError
from litellm.types.utils import ModelResponse
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auth_registry import GUEST_APP_HEADERS, AuthContext  # noqa: E402
import capriole_wire  # noqa: E402
import custom_handler  # noqa: E402
from custom_handler import CaprioleGuestLLM  # noqa: E402
import tool_codec as tc  # noqa: E402

STATUS = {"type": "status", "id": "reasoning-0", "kind": "reasoning", "title": "Reasoning", "content": "**Thinking**"}
END = {"type": "end"}


class _FakeGw:
    base_url = "http://127.0.0.1:1"

    def __init__(self) -> None:
        self.reported: List[str] = []

    async def acquire(self, **_kw: Any) -> str:
        return "http://10.0.0.1:8080"

    async def report(self, **kw: Any) -> None:
        self.reported.append(str(kw.get("reason") or ""))


@contextmanager
def _sse_server(script: Callable[[Callable[[Any], None]], None]) -> Iterator[str]:
    """Local SSE endpoint; `script(send)` runs per request. send(dict) -> data frame, send(str) -> raw line."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(item: Any) -> None:
                line = item if isinstance(item, str) else "data: " + json.dumps(item, ensure_ascii=False)
                self.wfile.write((line + "\n\n").encode("utf-8"))
                self.wfile.flush()

            try:
                script(send)
            except OSError:
                pass  # client went away

        def log_message(self, *_a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/stream"
    finally:
        srv.shutdown()


async def _call(url: str, **kw: Any) -> str:
    ctx = AuthContext(mode="guest", headers=GUEST_APP_HEADERS, cookies={}, requires_proxy=False)
    return await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking", message="hi", history=[], auth_ctx=ctx, gateway=_FakeGw(),
        stream_url=url, enable_auto_refresh=False, **kw)


def _status_flood(send: Callable[[Any], None], seconds: float = 6.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        send(STATUS)
        time.sleep(0.01)


# ----------------------------------------------------------------------------------------------- Fix 1
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame",
    [STATUS, {"type": "reasoning", "content": "step"}, {"type": "thinking", "content": "x"},
     {"type": "thread_title", "title": "t"}, {"type": "text", "content": ""}, {"future_kind": 1}, ["list-frame"]],
)
async def test_fix1_probe_b_live_frames_keep_stream_alive_and_are_not_text(frame: Any) -> None:
    """Probe B: ping + 8 non-text frames every 0.1s with idle=0.4s used to die with stream_idle_timeout."""

    def script(send: Callable[[Any], None]) -> None:
        send(": ping")
        for _ in range(8):
            time.sleep(0.10)
            send(frame)
        send({"type": "text", "content": "الإجابة"})
        send(END)

    with _sse_server(script) as url:
        assert await _call(url, idle_timeout_sec=0.40, first_text_timeout_sec=5.0, total_timeout_sec=8.0,
                           max_slow_errors=1) == "الإجابة"


@pytest.mark.asyncio
async def test_fix1_real_silence_still_trips_idle_timeout() -> None:
    def script(send: Callable[[Any], None]) -> None:
        send(STATUS)
        time.sleep(1.5)

    with _sse_server(script) as url:
        with pytest.raises(capriole_wire.WireError) as exc:
            await _call(url, idle_timeout_sec=0.3, first_text_timeout_sec=5.0, total_timeout_sec=5.0, max_slow_errors=1)
    assert exc.value.error_type == "stream_idle_timeout"


@pytest.mark.asyncio
async def test_fix1_status_flood_does_not_extend_first_text_timeout() -> None:
    with _sse_server(_status_flood) as url:
        t0 = time.monotonic()
        with pytest.raises(capriole_wire.WireError) as exc:
            await _call(url, idle_timeout_sec=0.3, first_text_timeout_sec=0.6, total_timeout_sec=5.0, max_slow_errors=1)
    assert exc.value.error_type == "first_text_timeout"
    assert 0.55 <= time.monotonic() - t0 < 1.6


@pytest.mark.asyncio
async def test_fix1_status_flood_does_not_extend_effective_deadline_after_text() -> None:
    def script(send: Callable[[Any], None]) -> None:
        send({"type": "text", "content": "بداية"})
        _status_flood(send)

    with _sse_server(script) as url:
        t0 = time.monotonic()
        with pytest.raises(capriole_wire.WireError) as exc:
            await _call(url, idle_timeout_sec=2.0, first_text_timeout_sec=2.0, total_timeout_sec=0.6,
                        stream_extension_sec=0.2, absolute_total_cap_sec=5.0)
    assert exc.value.error_type == "upstream_timeout" and "absolute cap" not in exc.value.message
    assert 0.55 <= time.monotonic() - t0 < 1.6


@pytest.mark.asyncio
async def test_fix1_status_flood_does_not_extend_absolute_cap() -> None:
    def script(send: Callable[[Any], None]) -> None:
        for _ in range(400):
            send(STATUS)
            send({"type": "text", "content": "ا"})  # text keeps extending effective_deadline up to the absolute cap
            time.sleep(0.01)

    with _sse_server(script) as url:
        t0 = time.monotonic()
        try:
            await _call(url, idle_timeout_sec=2.0, first_text_timeout_sec=2.0, total_timeout_sec=0.3,
                        stream_extension_sec=2.0, absolute_total_cap_sec=0.8)
        except capriole_wire.WireError as exc:
            assert exc.error_type == "upstream_timeout"
    assert 0.75 <= time.monotonic() - t0 < 1.8


@pytest.mark.asyncio
async def test_fix1_worker_read_timeout_is_bounded_by_idle_window(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[float] = []

    def fake_stream(**kw: Any) -> None:
        seen.append(kw["read_timeout_sec"])
        for ev in (("http_200", None), ("text", "ok"), ("done", None)):
            kw["out_q"].put(ev)

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    await _call("http://127.0.0.1:1/x")  # production defaults: idle 120s, absolute cap 1200s
    await _call("http://127.0.0.1:1/x", total_timeout_sec=30.0)
    assert seen[0] == pytest.approx(135.0)
    assert seen[1] == pytest.approx(30.0, abs=0.5)


@pytest.mark.asyncio
async def test_fix1_cancelled_worker_thread_exits_on_silent_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real curl_cffi thread must end by its read timeout even though no chunk arrives to reveal cancel_ev."""
    monkeypatch.setattr(capriole_wire, "STREAM_READ_IDLE_GRACE_SEC", 0.5)
    release = threading.Event()

    def script(send: Callable[[Any], None]) -> None:
        send(STATUS)
        release.wait(25)

    before = set(threading.enumerate())
    with _sse_server(script) as url:
        task = asyncio.create_task(_call(url, connect_timeout_sec=0.5, idle_timeout_sec=1.0, total_timeout_sec=600.0))
        await asyncio.sleep(0.5)
        workers = [t for t in threading.enumerate() if t not in before and "_sync_stream_once" in t.name]
        assert len(workers) == 1 and workers[0].is_alive()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(workers[0].join, 12)
        alive = workers[0].is_alive()
        release.set()
    assert not alive, "worker thread + proxy connection leaked after cancellation"


# ----------------------------------------------------------------------------------------------- Fix 2
def _tools(*names: str) -> List[Dict[str, Any]]:
    return [{"type": "function", "function": {"name": n, "description": n, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}} for n in names]


FULL_TOOLS = ("read", "glob", "grep", "shell", "write", "edit")
READ_TOOLS = ("glob", "grep", "read", "skill", "webfetch", "websearch")
REFUSAL = "معنديش وصول لملفات المشروع على جهازك."
TOOL_CALL = '```tool_call\n{"name": "read", "arguments": {"path": "a.py"}}\n```'


async def _stream(llm: CaprioleGuestLLM, tmp_path: Path) -> List[Dict[str, Any]]:
    out = []
    async for ch in llm.astreaming(
        model="capriole_guest/openai/gpt-6.3-astra-thinking",
        messages=[{"role": "system", "content": f"Working directory: {tmp_path}"},
                  {"role": "user", "content": "عدل الملف a.py وصلح الدالة"}],
        api_base="", custom_prompt_dict={}, model_response=ModelResponse(), print_verbose=lambda *_a, **_k: None,
        encoding=None, api_key=None, logging_obj=None,
        optional_params={"tools": _tools(*FULL_TOOLS), "tool_choice": "auto"},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    ):
        out.append(ch)
    return out


def _wire(*steps: Any) -> tuple[Callable[..., Any], List[Dict[str, Any]]]:
    """Fake wire: each step is (delay_sec, reply str | Exception)."""
    calls: List[Dict[str, Any]] = []
    queue = list(steps)

    async def fake(**kw: Any) -> str:
        calls.append(kw)
        delay, result = queue.pop(0)
        await asyncio.sleep(delay)
        if isinstance(result, Exception):
            raise result
        return result

    return fake, calls


def test_fix2_production_defaults_stay_below_bun_300s(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAPRIOLE_TURN_BUDGET_SEC", raising=False)
    monkeypatch.delenv("CAPRIOLE_REPAIR_MIN_REMAINING_SEC", raising=False)
    turn = custom_handler._TurnBudget()
    assert (turn.budget_sec, turn.repair_min_sec) == (240.0, 60.0)
    assert 234.0 < turn.remaining() <= 235.0 and turn.hard_remaining() <= 240.0


@pytest.mark.asyncio
async def test_fix2_real_wire_thinking_forever_returns_504_within_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CAPRIOLE_TURN_BUDGET_SEC", "2")
    gw = _FakeGw()
    before = custom_handler._TURN_BUDGET_EXHAUSTED_TOTAL
    with _sse_server(_status_flood) as url, caplog.at_level(logging.WARNING, logger="capriole_proxy"):
        t0 = time.monotonic()
        with pytest.raises(CustomLLMError) as exc:
            await _stream(CaprioleGuestLLM(gateway=gw, stream_url=url), tmp_path)
        elapsed = time.monotonic() - t0
    assert exc.value.status_code == 504 and "turn_budget_exhausted" in str(exc.value.message)
    assert 1.5 < elapsed < 2.0, elapsed
    assert gw.reported == ["timeout_total"], "the wire stopped by itself and released its proxy lease"
    assert custom_handler._TURN_BUDGET_EXHAUSTED_TOTAL == before + 1
    line = next(r.getMessage() for r in caplog.records if "[TURN_BUDGET_EXHAUSTED]" in r.getMessage())
    assert "phase=initial" in line and f"count={before + 1}" in line


@pytest.mark.asyncio
async def test_fix2_hard_deadline_covers_time_the_wire_does_not_count(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A wire that ignores total_timeout_sec (e.g. queued on its semaphore) is still cut at the budget."""
    monkeypatch.setenv("CAPRIOLE_TURN_BUDGET_SEC", "0.6")
    fake, _calls = _wire((30.0, "never"))
    t0 = time.monotonic()
    with pytest.raises(CustomLLMError) as exc:
        await _stream(CaprioleGuestLLM(wire_caller=fake), tmp_path)
    assert exc.value.status_code == 504 and "turn_budget_exhausted" in str(exc.value.message)
    assert time.monotonic() - t0 < 1.2


@pytest.mark.asyncio
async def test_fix2_one_budget_is_shared_by_initial_call_and_repair(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CAPRIOLE_TURN_BUDGET_SEC", "1.5")
    monkeypatch.setenv("CAPRIOLE_REPAIR_MIN_REMAINING_SEC", "0.1")
    fake, calls = _wire((0.7, REFUSAL), (30.0, "never"))
    t0 = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="capriole_proxy"), pytest.raises(CustomLLMError) as exc:
        await _stream(CaprioleGuestLLM(wire_caller=fake), tmp_path)
    elapsed = time.monotonic() - t0
    assert exc.value.status_code == 504 and "turn_budget_exhausted" in str(exc.value.message)
    assert elapsed < 2.0, "initial + repair together stay inside one budget"
    assert len(calls) == 2
    assert calls[1]["total_timeout_sec"] <= calls[0]["total_timeout_sec"] - 0.65
    assert any("phase=repair" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_fix2_repair_skipped_when_little_time_left_returns_original_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CAPRIOLE_TURN_BUDGET_SEC", "50")  # below the 60s repair minimum
    fake, calls = _wire((0.0, REFUSAL), (0.0, TOOL_CALL))
    with pytest.raises(CustomLLMError) as exc:
        await _stream(CaprioleGuestLLM(wire_caller=fake), tmp_path)
    assert exc.value.status_code == 422 and "false_tool_refusal" in str(exc.value.message)
    assert len(calls) == 1, "no repair call"


@pytest.mark.asyncio
@pytest.mark.parametrize("budget,repair_min,calls_expected", [("50", "60", 1), ("0.8", "0.1", 2)])
async def test_fix2_finished_long_answer_is_never_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, budget: str, repair_min: str, calls_expected: int
) -> None:
    """P-K3 invariant: skipped or timed-out repair delivers the substantive first answer with a note."""
    monkeypatch.setenv("CAPRIOLE_TURN_BUDGET_SEC", budget)
    monkeypatch.setenv("CAPRIOLE_REPAIR_MIN_REMAINING_SEC", repair_min)
    answer = "\n".join(f"{i}. شرح تفصيلي للبند رقم {i} في الدالة وطريقة عملها مع مثال واضح." for i in range(1, 60))
    fake, calls = _wire((0.0, answer), (30.0, "never"))
    out = await _stream(CaprioleGuestLLM(wire_caller=fake), tmp_path)
    assert "للبند رقم 59" in out[0]["text"] and "unsaved_substantive_reply" in out[0]["text"]
    assert out[-1]["finish_reason"] == "stop" and len(calls) == calls_expected


@pytest.mark.asyncio
async def test_fix2_normal_repair_and_other_errors_unchanged(tmp_path: Path) -> None:
    fake, calls = _wire((0.0, REFUSAL), (0.0, TOOL_CALL))
    out = await _stream(CaprioleGuestLLM(wire_caller=fake), tmp_path)
    assert out[0]["tool_use"]["function"]["name"] == "read" and len(calls) == 2

    fake, _ = _wire((0.0, capriole_wire.WireError(504, "stream_idle_timeout", "x", retryable=True)))
    with pytest.raises(CustomLLMError) as exc:
        await _stream(CaprioleGuestLLM(wire_caller=fake), tmp_path)
    assert exc.value.status_code == 504 and "stream_idle_timeout" in str(exc.value.message)


# ----------------------------------------------------------------------------------------------- Fix 3
PROBE_C_USER = "صمم خطة هيكل المجلد المرجعي واكتب مسودة الملفات ولا تعدّل أي ملف."
PROBE_C_REPLY = "## الخطة المقترحة\nملف 01 وملف 02.\nلم يتم تعديل أي ملف."


def _detect(user: str, reply: str, *tools: str) -> tuple:
    enc = tc.encode_request([{"role": "system", "content": r"Working directory: C:\ws"}, {"role": "user", "content": user}],
                            tools=_tools(*tools), tool_choice="auto")
    return tc.detect_false_tool_refusal_detail(enc, reply)


def test_fix3_probe_c_readonly_agent_reporting_no_edits_passes() -> None:
    assert _detect(PROBE_C_USER, PROBE_C_REPLY, *READ_TOOLS) == (None, "", "")


@pytest.mark.parametrize("user", [PROBE_C_USER, "نفذ مراجعة الملف a.py", "اكتب تقرير عن الملف"])
def test_fix3_readonly_agent_that_did_not_read_is_still_caught(user: str) -> None:
    assert _detect(user, "لم يتم قراءة الملف.", *READ_TOOLS)[1] == "unexecuted_action"


@pytest.mark.parametrize("tools", [FULL_TOOLS, ("read", "glob", "grep", "shell", "patch"), ("read", "glob", "write")])
def test_fix3_writer_that_did_not_edit_is_still_caught(tools: tuple) -> None:
    assert _detect("عدل الملف a.py وصلح الدالة", "لم يتم تعديل أي ملف.", *tools)[1] == "unexecuted_action"


@pytest.mark.parametrize(
    "tools,reply,caught",
    [
        (READ_TOOLS, "لم يتم تعديل الملف", False),
        (READ_TOOLS, "لم يتم حفظ التقرير", False),
        (READ_TOOLS, "لم يتم تشغيل الاختبارات", False),
        (READ_TOOLS, "لم أقرأ الملف", True),
        (READ_TOOLS, "لم يتم تعديل الملف ولم يتم فحص المجلد", True),  # the honest half must not hide the refusal
        (("read", "glob", "shell"), "لم يتم تشغيل الاختبارات", True),
        (("read", "glob", "shell"), "لم يتم تعديل الملف", False),
        (("read", "glob", "write"), "لم يتم تشغيل الاختبارات", False),
        (("read", "glob", "write"), "لم يتم حفظ التقرير", True),
    ],
)
def test_fix3_each_phrase_group_follows_the_declared_tools(tools: tuple, reply: str, caught: bool) -> None:
    assert (_detect("نفذ المهمة في a.py", reply, *tools)[1] == "unexecuted_action") is caught


@pytest.mark.parametrize(
    "user,forbidden",
    [
        (PROBE_C_USER, True),
        ("راجع الكود بدون تعديل", True),
        ("راجع الملف ومتعدلش حاجة", True),
        ("review the code, don't modify any files", True),
        ("review it and do not edit anything", True),
        ("راجع الخطة ولا تعدل config.py", True),
        # A ban on one target, or with an exception, must not excuse skipping the edit that was requested.
        ("عدل a.py ولا تعدل b.py", False),
        ("عدل a.py ولا تعدل أي ملف تاني", False),
        ("fix a.py but don't touch other files", False),
        ("لا تعدل أي ملف قبل ما تعمل باك أب", False),
        ("عدل a.py", False),
        ("كمل", False),
    ],
)
def test_fix3_user_edit_ban_detection(user: str, forbidden: bool) -> None:
    assert tc._user_forbids_modification(tc._norm_ar(user)) is forbidden


def test_fix3_edit_ban_closes_only_the_mutation_group() -> None:
    user = "نفذ مراجعة a.py ولا تعدل أي ملف"
    assert _detect(user, "لم يتم تعديل أي ملف.", *FULL_TOOLS)[1] != "unexecuted_action"
    assert _detect(user, "لم يتم قراءة الملف.", *FULL_TOOLS)[1] == "unexecuted_action"
    assert _detect(user, "لم يتم تشغيل الاختبارات.", *FULL_TOOLS)[1] == "unexecuted_action"
    partial = "عدل a.py ولا تعدل b.py"
    assert _detect(partial, "لم يتم تعديل a.py.", *FULL_TOOLS)[1] == "unexecuted_action"

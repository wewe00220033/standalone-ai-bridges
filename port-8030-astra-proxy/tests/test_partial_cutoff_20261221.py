"""Offline tests (2026-12-21) for PARTIAL_STREAM_CUTOFF wiring on :8030.

Bug reproduced from logs/proxy_8030.log 23:59:33 (sid=0f2305ab): the 3rd slow error raised
`stream_idle_timeout` before the partial-save branch, so received text was dropped and task-loop's
auto-resume never saw the marker. Also: a partial reply in an execute turn was swallowed by the
stop gate (fresh re-request) instead of reaching OpenCode.
No network: _sync_stream_once and the wire caller are faked.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest
from litellm.types.utils import ModelResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auth_registry import GUEST_APP_HEADERS, AuthContext  # noqa: E402
import capriole_wire  # noqa: E402
from custom_handler import CaprioleGuestLLM  # noqa: E402

LONG_TEXT = "شرح مفصل للخطوة الحالية. " * 20  # ~500 chars
TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write", "description": "Write a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
]


class _FakeGw:
    base_url = "http://127.0.0.1:8029"

    def __init__(self) -> None:
        self.n = 0

    async def acquire(self, *, session_key: str, exclude_urls: List[str], target_url: str) -> str:
        self.n += 1
        return f"http://10.0.0.{self.n}:8080"

    async def report(self, **_kw: Any) -> None:
        return None


def _ctx() -> AuthContext:
    return AuthContext(mode="guest", headers=GUEST_APP_HEADERS, cookies={}, requires_proxy=True)


def test_partial_reply_helper_eligibility() -> None:
    f = capriole_wire._partial_cutoff_reply
    assert f(LONG_TEXT, "stream_idle_timeout").endswith("بدون إعادة ما سبق.]")
    assert "PARTIAL_STREAM_CUTOFF: transport_error" in f(LONG_TEXT, "transport_error")
    assert f("short", "stream_idle_timeout") is None, "below PARTIAL_SAVE_MIN_CHARS"
    assert f(LONG_TEXT, "proxy_guest_warning") is None, "not a mid-stream cutoff type"
    assert f(LONG_TEXT + "\n```tool_call\n{\"name\": \"read\"", "stream_idle_timeout") is None, "unclosed tool envelope"


@pytest.mark.asyncio
async def test_third_slow_error_with_text_is_saved_not_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attempts 1-2: signal then stall with no text (retryable). Attempt 3: text then stall.
    Before the fix this raised WireError(stream_idle_timeout) from the slow-error cap."""
    calls = {"n": 0}

    def fake_stream(**kw: Any) -> None:
        calls["n"] += 1
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("signal", None))
        if calls["n"] >= 3:
            q.put(("text", LONG_TEXT))
        # then nothing: the idle timer fires

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    out = await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking",
        message="hi",
        history=[],
        auth_ctx=_ctx(),
        gateway=_FakeGw(),
        enable_auto_refresh=False,
        idle_timeout_sec=0.2,
        first_text_timeout_sec=5.0,
        total_timeout_sec=20.0,
        # Default RETRY-01 slow cap is 2; set 3 explicitly to test partial-save on the final (3rd) cap attempt.
        max_slow_errors=3,
    )
    assert calls["n"] == 3
    assert out.startswith(LONG_TEXT.rstrip())
    assert "[⚠️ PARTIAL_STREAM_CUTOFF: stream_idle_timeout" in out


@pytest.mark.asyncio
async def test_first_attempt_text_then_stall_still_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_stream(**kw: Any) -> None:
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("text", LONG_TEXT))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    out = await capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking", message="hi", history=[], auth_ctx=_ctx(),
        gateway=_FakeGw(), enable_auto_refresh=False, idle_timeout_sec=0.2, total_timeout_sec=20.0,
    )
    assert "PARTIAL_STREAM_CUTOFF: stream_idle_timeout" in out


@pytest.mark.asyncio
async def test_short_text_then_stall_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_stream(**kw: Any) -> None:
        q = kw["out_q"]
        q.put(("http_200", None))
        q.put(("text", "قصير"))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    with pytest.raises(capriole_wire.WireError) as e:
        await capriole_wire.call_capriole_guest_text(
            model_key="openai/gpt-6.3-astra-thinking", message="hi", history=[], auth_ctx=_ctx(),
            gateway=_FakeGw(), enable_auto_refresh=False, idle_timeout_sec=0.2, total_timeout_sec=20.0,
        )
    assert e.value.error_type == "stream_idle_timeout"


@pytest.mark.asyncio
async def test_partial_reply_passes_stop_gate_untouched(tmp_path: Path) -> None:
    """Execute intent + zero mutations would normally fire the stop gate and re-request.
    A PARTIAL_STREAM_CUTOFF reply must reach OpenCode as-is (one wire call, finish_reason=stop)."""
    partial = capriole_wire._partial_cutoff_reply(LONG_TEXT, "stream_idle_timeout")
    replies = [partial, '```tool_call\n{"name": "write", "arguments": {"path": "a.md", "content": "x"}}\n```']

    async def fake_wire(**_kw: Any) -> str:
        return replies.pop(0)

    llm = CaprioleGuestLLM(wire_caller=fake_wire)
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": f"Working directory: {tmp_path}"},
        {"role": "user", "content": "طيب نفذ"},
        {"role": "assistant", "tool_calls": [{"id": "r1", "type": "function",
                                              "function": {"name": "read", "arguments": '{"path":"a.md"}'}}]},
        {"role": "tool", "name": "read", "tool_call_id": "r1", "content": "done check"},
    ]
    res = await llm.acompletion(
        model="capriole_guest/openai/gpt-6.3-astra-thinking", messages=msgs, api_base="",
        custom_prompt_dict={}, model_response=ModelResponse(), print_verbose=lambda *_a, **_k: None,
        encoding=None, api_key=None, logging_obj=None,
        optional_params={"tools": TOOLS, "tool_choice": "auto"},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    )
    assert len(replies) == 1, "stop gate must not re-request"
    assert res.choices[0].finish_reason == "stop"
    content = res.choices[0].message.content
    assert "PARTIAL_STREAM_CUTOFF: stream_idle_timeout" in content
    assert "[البروكسي]" not in content


@pytest.mark.asyncio
async def test_bare_partial_cutoff_text_without_warning_prefix_does_not_bypass_stop_gate(tmp_path: Path) -> None:
    """Docs/prose mentioning bare PARTIAL_STREAM_CUTOFF: (without [⚠️ ) must NOT bypass stop_gate_zero_mutations."""
    prose_reply = "تم توثيق سلوك PARTIAL_STREAM_CUTOFF: عند انقطاع البث فقط، ولسه هنفذ التعديل."
    replies = [prose_reply, '```tool_call\n{"name": "write", "arguments": {"path": "a.md", "content": "x"}}\n```']

    async def fake_wire(**_kw: Any) -> str:
        return replies.pop(0)

    llm = CaprioleGuestLLM(wire_caller=fake_wire)
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": f"Working directory: {tmp_path}"},
        {"role": "user", "content": "طيب نفذ"},
        {"role": "assistant", "tool_calls": [{"id": "r1", "type": "function",
                                              "function": {"name": "read", "arguments": '{"path":"a.md"}'}}]},
        {"role": "tool", "name": "read", "tool_call_id": "r1", "content": "done check"},
    ]
    res = await llm.acompletion(
        model="capriole_guest/openai/gpt-6.3-astra-thinking", messages=msgs, api_base="",
        custom_prompt_dict={}, model_response=ModelResponse(), print_verbose=lambda *_a, **_k: None,
        encoding=None, api_key=None, logging_obj=None,
        optional_params={"tools": TOOLS, "tool_choice": "auto"},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    )
    assert len(replies) == 0, "stop gate must still re-request when [⚠️ prefix is absent"
    assert res.choices[0].message.tool_calls

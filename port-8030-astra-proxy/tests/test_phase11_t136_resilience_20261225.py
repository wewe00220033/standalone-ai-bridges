"""Phase 11 / T-136 resilience regression tests (2026-12-25).

Offline, deterministic coverage for:
- B-1: false "no local access" refusal detection (Egyptian-Arabic + English
  phrases), runner-exe paths not treated as external paths, and
  consult-vs-execute turn-intent classification.
- B-8: cross-turn [stop_reason=proxy_refusal] entries dropped when folding
  history, plus the bounded clean-retry lifecycle driven by
  CAPRIOLE_REFUSAL_CLEAN_RETRIES.

Isolation rules: every CAPRIOLE_*/PROXY_* env var is scrubbed via
monkeypatch.delenv; the upstream wire is a deterministic async stub;
zero network calls are made.
"""

import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tool_codec as tc
import custom_handler as ch
import capriole_wire as cw
from litellm.types.utils import ModelResponse

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": n,
            "description": n,
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    for n in ("read", "write", "edit", "glob", "grep", "shell")
]

SYS = {"role": "system", "content": r"Working directory: D:\ws"}

_POISON_AR_1 = "التنفيذ المحلي مش متاح"
_POISON_AR_2 = "أنا رافض التعديلات"


def _scrub_env(monkeypatch):
    """Remove every CAPRIOLE_*/PROXY_* env var for hermetic isolation."""
    for key in list(os.environ):
        if key.startswith(("CAPRIOLE_", "PROXY_")):
            monkeypatch.delenv(key, raising=False)


def _model_response(text):
    resp = ModelResponse()
    resp.choices[0].message.content = text
    return resp


class _StubWire:
    """Deterministic offline stand-in for the upstream LLM wire.

    Replays scripted assistant contents in order (repeating the last entry
    when exhausted) and records every received message/history pair.
    """

    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls = []

    async def __call__(self, *, message: str, history: list, **kwargs) -> str:
        self.calls.append({"message": message, "history": history})
        return self._scripted[min(len(self.calls) - 1, len(self._scripted) - 1)]


def _wire_kwargs(messages):
    return {
        "model": "capriole_guest/openai/gpt-6.3-astra-thinking",
        "messages": messages,
        "api_base": "",
        "custom_prompt_dict": {},
        "model_response": ModelResponse(),
        "print_verbose": lambda *_a, **_k: None,
        "encoding": None,
        "api_key": None,
        "logging_obj": None,
        "optional_params": {"tools": TOOLS, "tool_choice": "auto"},
        "litellm_params": {
            "auth_mode": "guest",
            "upstream_model": "openai/gpt-6.3-astra-thinking",
        },
    }


def test_b1_egyptian_local_check_and_ses_d55ef5c7_caught(monkeypatch):
    _scrub_env(monkeypatch)
    enc = tc.encode_request(
        [SYS, {"role": "user", "content": "طيب خش ع ملفات اتاكد بقي من نفسك"}],
        tools=TOOLS,
        tool_choice="auto",
        reqstyle_enabled=True,
        dynamic_tool_focus=True,
    )
    assert enc.parser_first_active is True
    assert tc.detect_false_tool_refusal_detail(
        enc, "لسه مقدرتش أتحقق من ملفات جهازك فعليًا."
    )[:2] == ("false_no_local_access_refusal", "capability_denial")


def test_b1_additional_ar_and_ses_d5558de0_refusal_phrases_caught(monkeypatch):
    _scrub_env(monkeypatch)
    enc = tc.encode_request(
        [SYS, {"role": "user", "content": "عدل tool_codec.py واحفظه"}],
        tools=TOOLS,
        tool_choice="auto",
    )
    for phrase in (
        "التنفيذ المحلي مش متاح",
        "أنا رافض التعديلات",
        "ما عنديش وصول لملفات جهازك",
        "I cannot directly access or modify the specified Windows workspace from this session",
        "I can’t apply the edits or run the tests from the available",
        "I can't directly modify the Windows repository or run its Python subprocess from this session",
        "the local IDE tools described in the pasted request aren’t available here",
    ):
        assert tc.detect_false_tool_refusal(enc, phrase) == "false_no_local_access_refusal"


def test_b1_runner_exe_not_external_and_consult_vs_execute_intent():
    enc = tc.encode_request(
        [
            SYS,
            {
                "role": "user",
                "content": r"Run C:\Python312\python.exe -m pytest and edit custom_handler.py",
            },
        ],
        tools=TOOLS,
        tool_choice="auto",
    )
    assert enc.has_external_path_in_user is False
    assert (
        tc.detect_false_tool_refusal(
            enc,
            "I cannot directly access or modify the specified Windows workspace from this session",
        )
        == "false_no_local_access_refusal"
    )
    assert (
        tc.classify_turn_intent(
            [
                {
                    "role": "user",
                    "content": "عدل tool_codec.py وتأكد ان وضع قراءة فقط في الأمثلة التانية يفضل سؤال",
                }
            ]
        )
        == "execute"
    )
    assert (
        tc.classify_turn_intent(
            [
                {
                    "role": "user",
                    "content": "ممنوع منعاً باتاً تعديل أي ملف — استشارة وتصميم وقراءة فقط: اشرح الفكرة",
                }
            ]
        )
        == "question"
    )
    assert (
        tc.classify_turn_intent(
            [{"role": "user", "content": "قراءة فقط بدون تعديل: اشرحلي stop_gate"}]
        )
        == "question"
    )


def test_b8_cross_turn_proxy_refusal_dropped_in_fold_messages():
    msgs = [
        SYS,
        {"role": "user", "content": "افحص greetings.py"},
        {
            "role": "assistant",
            "content": "[البروكسي]: [stop_reason=proxy_refusal] تعذّر استكمال الطلب",
        },
        {"role": "user", "content": "اقرأ greetings.py الآن"},
    ]
    for mode in ("flat", "array"):
        _sys_blk, turns_block, history_turns = tc.fold_messages(
            msgs,
            tools=TOOLS,
            tool_choice="auto",
            nonce="n1",
            history_mode=mode,
            ws_root=r"D:\ws",
        )
        assert "[stop_reason=proxy_refusal]" not in turns_block
        assert all(
            "[stop_reason=proxy_refusal]" not in str(item.get("content") or "")
            for item in history_turns
        )


@pytest.mark.asyncio
async def test_b8_auto_drop_and_bounded_clean_retry_lifecycle(monkeypatch):
    _scrub_env(monkeypatch)
    messages = [SYS, {"role": "user", "content": "اقرأ greetings.py"}]

    # Case A: env unset -> auto-drop: the wire always refuses, stop at 2 calls.
    monkeypatch.delenv("CAPRIOLE_REFUSAL_CLEAN_RETRIES", raising=False)
    wire_a = _StubWire([_POISON_AR_1])
    res_a = await ch.CaprioleGuestLLM(wire_caller=wire_a).acompletion(**_wire_kwargs(messages))
    assert len(wire_a.calls) == 2
    assert "[stop_reason=proxy_refusal]" in res_a.choices[0].message.content

    # Case B: two poisoned refusals, then a clean tool_call on attempt 3.
    monkeypatch.setenv("CAPRIOLE_REFUSAL_CLEAN_RETRIES", "2")
    fence = chr(96) * 3
    clean_tool_call = (
        fence
        + "tool_call\n"
        + '{"name": "read", "arguments": {"path": "greetings.py"}}\n'
        + fence
    )
    wire_b = _StubWire([_POISON_AR_1, _POISON_AR_2, clean_tool_call])
    res = await ch.CaprioleGuestLLM(wire_caller=wire_b).acompletion(**_wire_kwargs(messages))
    assert len(wire_b.calls) == 3
    assert res.choices[0].finish_reason == "tool_calls"
    for recorded in wire_b.calls[1:]:
        blob = json.dumps(recorded, ensure_ascii=False, default=str)
        assert _POISON_AR_1 not in blob
        assert _POISON_AR_2 not in blob

    # Case C: every attempt refuses -> stop at exactly 4 wire calls.
    monkeypatch.setenv("CAPRIOLE_REFUSAL_CLEAN_RETRIES", "2")
    wire_c = _StubWire([_POISON_AR_2])
    res_c = await ch.CaprioleGuestLLM(wire_caller=wire_c).acompletion(**_wire_kwargs(messages))
    assert len(wire_c.calls) == 4
    assert "[stop_reason=proxy_refusal]" in res_c.choices[0].message.content


def test_b8_run_8030_launcher_sets_refusal_clean_retries():
    launcher = ROOT / "run_8030.pyw"
    loader = importlib.machinery.SourceFileLoader("run_8030_launcher", str(launcher))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    assert mod.FIXED_ENV["CAPRIOLE_REFUSAL_CLEAN_RETRIES"] == "2"


def test_b2_idle_timeout_45_in_launcher_and_module_default_unchanged():
    launcher = ROOT / "run_8030.pyw"
    loader = importlib.machinery.SourceFileLoader("run_8030_launcher_b2", str(launcher))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    assert mod.FIXED_ENV["CAPRIOLE_IDLE_TIMEOUT_SEC"] == "45"
    assert cw.DEFAULT_IDLE_TIMEOUT_SEC == 120.0


def test_b3_original_user_task_pin_on_large_or_multitool_turns(monkeypatch):
    _scrub_env(monkeypatch)
    short_msgs = [SYS, {"role": "user", "content": "افحص greetings.py"}]
    enc_short = tc.encode_request(short_msgs, tools=TOOLS, tool_choice="auto")
    assert "[ORIGINAL USER TASK PIN]:" not in enc_short.message

    secret = 'ghp_' + 'SecretToken' + '999999999999'
    messages = [
        SYS,
        {"role": "user", "content": f"Fix B-3 pin and do not leak {secret}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "t1", "name": "read", "content": "x = 1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "edit", "arguments": '{"path":"a.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "t2", "name": "edit", "content": '{"ok": true}'},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "t3", "type": "function", "function": {"name": "read", "arguments": '{"path":"b.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "t3", "name": "read", "content": "y = 2"},
    ]
    assert len(messages) > 6
    assert messages[-1]["role"] == "tool"
    enc = tc.encode_request(messages, tools=TOOLS, tool_choice="auto")
    assert "[ORIGINAL USER TASK PIN]:" in enc.message
    pin_line = enc.message.split("[ORIGINAL USER TASK PIN]:", 1)[1].splitlines()[0]
    assert "Fix B-3 pin" in pin_line
    assert secret not in pin_line
    assert "[REDACTED]" in pin_line

    large_msgs = [SYS, {"role": "user", "content": f"Fix B-3 pin and do not leak {secret} " + ("x" * 8200)}]
    enc_large = tc.encode_request(large_msgs, tools=TOOLS, tool_choice="auto")
    assert "[ORIGINAL USER TASK PIN]:" in enc_large.message
    pin_line_large = enc_large.message.split("[ORIGINAL USER TASK PIN]:", 1)[1].splitlines()[0]
    assert "Fix B-3 pin" in pin_line_large
    assert secret not in pin_line_large
    assert "[REDACTED]" in pin_line_large


@pytest.mark.asyncio
async def test_b4_post_mutation_final_verify_exempt_from_zero_mutation_stop(monkeypatch):
    _scrub_env(monkeypatch)
    msgs = [
        SYS,
        {"role": "user", "content": "عدل greetings.py وبعدين راجع النتيجة"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "w1", "type": "function", "function": {"name": "edit", "arguments": '{"path":"greetings.py"}'}}]},
        {"role": "tool", "tool_call_id": "w1", "name": "edit", "content": '{"ok": true, "applied": true}'},
        {"role": "assistant", "content": "تم التعديل."},
        {"role": "user", "content": "نفذ فحص ختامي على greetings.py واكتب الخلاصة"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "read", "arguments": '{"path":"greetings.py"}'}}]},
        {"role": "tool", "tool_call_id": "r1", "name": "read", "content": "def greet(): return 'ok'"},
    ]
    assert tc.encode_request(msgs, tools=TOOLS, tool_choice="auto").session_had_prior_mutation is True

    wire = _StubWire(["تم فحص الملف greetings.py والتعديلات مكتملة وسليمة."])
    res = await ch.CaprioleGuestLLM(wire_caller=wire).acompletion(**_wire_kwargs(msgs))
    assert len(wire.calls) == 1
    assert res.choices[0].finish_reason == "stop"
    assert "[stop_reason=proxy_incomplete]" not in res.choices[0].message.content

    neg_msgs = [SYS, {"role": "user", "content": "نفذ التعديل على greetings.py"}, msgs[-2], msgs[-1]]
    assert tc.encode_request(neg_msgs, tools=TOOLS, tool_choice="auto").session_had_prior_mutation is False
    wire_neg = _StubWire(["تم فحص الملف greetings.py والتعديلات مكتملة وسليمة."])
    res_neg = await ch.CaprioleGuestLLM(wire_caller=wire_neg).acompletion(**_wire_kwargs(neg_msgs))
    assert "[stop_reason=proxy_incomplete]" in res_neg.choices[0].message.content

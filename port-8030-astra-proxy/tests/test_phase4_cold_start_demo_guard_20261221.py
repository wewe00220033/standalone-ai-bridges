"""Unit tests (2026-12-21) for the cold-start demo notes.md guard in tool_codec._with_tail_reminder.

Reproduces ses_d66f6fb4 SEQ #40 -> #48: after a real `read` of TASKS.md on an `intent=unclear`
turn with `_build_cold_start_demo` injected (`hist=4`), the model hallucinated that `notes.md` /
`Item 1` existed in the user's project because the demo-path warning only ran on `intent=question`.
The guard must now attach whenever `_build_cold_start_demo` is actually injected, regardless of intent
or `after_tool` state, and remain absent when no demo turns are injected.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from budget import apply_budget  # noqa: E402
from tool_codec import encode_request  # noqa: E402

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a workspace file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "question",
            "description": "Ask user.",
            "parameters": {"type": "object", "properties": {"questions": {"type": "array"}}, "required": ["questions"]},
        },
    },
]

WS = str(ROOT)
GUARD_MARKER = "tool-format examples ONLY"


def test_intent_unclear_cold_start_demo_includes_notes_guard() -> None:
    msgs = [
        {"role": "system", "content": f"Working directory: {WS}"},
        {"role": "user", "content": '"C:\\\\Users\\\\demo\\\\Downloads\\\\demo_ws\\\\photo.jpg"'},
    ]
    enc = encode_request(msgs, tools=TOOLS, tool_choice="auto", history_mode="flat")
    assert enc.turn_intent == "unclear"
    assert len(enc.history) == 4
    assert "notes.md" in json.dumps(enc.history)
    assert GUARD_MARKER in enc.message
    assert "notes.md" in enc.message and "Item 1" in enc.message


def test_after_tool_unclear_ses_d66f6fb4_repro_includes_notes_guard() -> None:
    msgs = [
        {"role": "system", "content": f"Working directory: {WS}"},
        {"role": "user", "content": '"photo_1.jpg"\n"TASKS.md"'},
        {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"TASKS.md"}'}}],
        },
        {
            "role": "tool",
            "name": "read",
            "tool_call_id": "c1",
            "content": "24: - [x] T11 done\n25: - [BLOCKED] T14 waiting for literal verification.",
        },
    ]
    enc = encode_request(msgs, tools=TOOLS, tool_choice="auto", history_mode="flat")
    assert enc.turn_intent == "unclear"
    assert len(enc.history) == 4
    assert GUARD_MARKER in enc.message
    assert "notes.md" in enc.message and "Item 1" in enc.message


def test_execute_and_neg_disabled_with_demo_include_notes_guard() -> None:
    msgs = [
        {"role": "system", "content": f"Working directory: {WS}"},
        {"role": "user", "content": "عدّل ملف TASKS.md وسجل النتيجة"},
    ]
    enc_pf = encode_request(msgs, tools=TOOLS, tool_choice="auto", history_mode="flat", reqstyle_enabled=True)
    assert enc_pf.parser_first_active is True
    assert GUARD_MARKER in enc_pf.message and "notes.md" in enc_pf.message

    enc_neg_on = encode_request(msgs, tools=TOOLS, tool_choice="auto", history_mode="flat", disable_neg_priming=False, reqstyle_enabled=False)
    assert enc_neg_on.turn_intent == "execute"
    assert "[CURRENT EXECUTION ENVIRONMENT]" in enc_neg_on.message
    assert GUARD_MARKER in enc_neg_on.message and "notes.md" in enc_neg_on.message

    enc_neg_off = encode_request(msgs, tools=TOOLS, tool_choice="auto", history_mode="flat", disable_neg_priming=True, reqstyle_enabled=False)
    assert "[CURRENT EXECUTION ENVIRONMENT]" in enc_neg_off.message
    assert GUARD_MARKER in enc_neg_off.message and "notes.md" in enc_neg_off.message


def test_no_demo_injected_omits_notes_guard() -> None:
    msgs_with_tc = [
        {"role": "system", "content": f"Working directory: {WS}"},
        {"role": "user", "content": "اقرأ greetings.py"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": '{"path":"greetings.py"}'}}],
        },
        {"role": "tool", "name": "read", "tool_call_id": "t1", "content": "def ok(): return True"},
    ]
    enc_arr = encode_request(msgs_with_tc, tools=TOOLS, tool_choice="auto", history_mode="array")
    assert "notes.md" not in json.dumps(enc_arr.history)
    assert GUARD_MARKER not in enc_arr.message
    assert "notes.md" not in enc_arr.message

    enc_none = encode_request(
        [{"role": "system", "content": f"Working directory: {WS}"}, {"role": "user", "content": "مرحبا"}],
        tools=TOOLS,
        tool_choice="none",
        history_mode="flat",
    )
    assert enc_none.history == []
    assert GUARD_MARKER not in enc_none.message
    assert "notes.md" not in enc_none.message

    # In array mode WITHOUT prior tool calls, 1 demo pair IS injected -> guard must be present.
    msgs_arr_no_tc = [
        {"role": "system", "content": f"Working directory: {WS}"},
        {"role": "assistant", "content": "تم الفحص."},
        {"role": "user", "content": "كمل من TASKS.md"},
    ]
    enc_arr_demo = encode_request(msgs_arr_no_tc, tools=TOOLS, tool_choice="auto", history_mode="array")
    assert "notes.md" in json.dumps(enc_arr_demo.history)
    assert GUARD_MARKER in enc_arr_demo.message


def test_compaction_turn_omits_demo_and_notes_guard() -> None:
    msgs = [
        {"role": "system", "content": f"Working directory: {WS}"},
        {"role": "assistant", "content": "Checked PROJECT_TASKS.md"},
        {
            "role": "user",
            "content": "You MUST summarize the conversation above into a structured summary that will be given to another agent to resume the work.\n<template>\n## Objective\n</template>",
        },
    ]
    br = apply_budget(msgs, tools=TOOLS, tool_choice="auto")
    assert br.is_compaction_turn is True
    assert br.encoded.history == []
    assert GUARD_MARKER not in br.encoded.message
    assert "notes.md" not in br.encoded.message

"""Offline unit tests (2026-12-21) for the VIS-01/OCR-01 tool-focus trigger in tool_codec.select_focused_tools.

Antigravity's check with a 30-tool schema: "شوف الصورة دي وطلع النص" hid `vision_inspect`, and
"كمل T14 من TASKS.md وقارن الطبعة الأصلية" hid both `vision_inspect` and `pdf_ocr_read`.
They must be rendered whenever the turn talks about images / scans / PDFs / pages / covers / editions,
and stay deferred on unrelated turns so the focused schema stays light.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tool_codec as tc  # noqa: E402

VISION_TOOLS = ("vision_inspect", "pdf_ocr_read")

ASTRA_30 = (
    "read", "glob", "grep", "shell", "patch", "question", "webfetch", "websearch", "skill", "subagent", "execute",
    "orchestrator_discover", "orchestrator_lease", "orchestrator_models", "orchestrator_preset", "orchestrator_spawn",
    "orchestrator_spawn_batch", "orchestrator_trace", "doko_img_guide", "doko_img_logs", "doko_img_parse",
    "doko_img_run", "doko_img_status", "useai-compound_useai_read", "useai-compound_useai_apply",
    "useai-compound_useai_undo", "vision_inspect", "pdf_ocr_read", "todo_write", "lsp_diagnostics",
)


def _tools(*names: str) -> List[Dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": nm, "description": f"Tool {nm}",
                                          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
        for nm in names
    ]


def _rendered(user: str, messages: List[Dict[str, Any]] | None = None) -> List[str]:
    msgs = messages if messages is not None else [{"role": "user", "content": user}]
    sel = tc.select_focused_tools(_tools(*ASTRA_30), msgs, last_user_txt=user,
                                  turn_intent="execute", omit_question=True, enabled=True)
    return [t["function"]["name"] for t in sel]


def test_schema_is_30_tools() -> None:
    assert len(ASTRA_30) == 30 and len(set(ASTRA_30)) == 30


@pytest.mark.parametrize(
    "user",
    [
        "شوف الصورة دي وطلع النص",                       # Antigravity case 1
        "كمل T14 من TASKS.md وقارن الطبعة الأصلية",       # Antigravity case 2
        "الملف ده مصور ومش رقمي، اقرا الصفحات من 120 لـ 122",
        "الكتاب ممسوح ضوئيا",
        "خد سكرين من الشاشة دي وقولي فيها ايه",
        "بص على اللقطة دي",
        "اقرا ملف PDF ده",
        "اعمل OCR للصفحة الأولى",
        "طلع النص من صفحة 5",
        "قارن الغلاف بالنسخة الأصلية",
        "اعمل مطابقة بين النسختين",
        "read the scanned pages 1-5 of book.pdf",
        "extract the text from this screenshot",
        "compare the cover image with the original edition",
        "what does photo.png say?",
    ],
)
def test_vision_tools_rendered_on_image_pdf_turns(user: str) -> None:
    names = _rendered(user)
    for tool in VISION_TOOLS:
        assert tool in names, f"{tool} hidden for {user!r}: {names}"


@pytest.mark.parametrize(
    "user",
    [
        "كمل",
        "صلح الباج في parser.py وشغل الاختبارات",
        "fix the failing unit test in tool_codec.py",
        "طبعا كمل الشغل",          # "طبعا" (of course) must not hit the طبعة (edition) stem
        "اعمل commit للتعديلات",
    ],
)
def test_vision_tools_stay_deferred_on_unrelated_turns(user: str) -> None:
    names = _rendered(user)
    for tool in VISION_TOOLS:
        assert tool not in names, f"{tool} rendered for unrelated turn {user!r}: {names}"


def test_short_continuation_inherits_previous_image_request() -> None:
    msgs = [
        {"role": "user", "content": "عندي ملف مصور، طلع النص من الصفحات 1-5 في book.pdf"},
        {"role": "assistant", "content": "تمام"},
        {"role": "user", "content": "كمل"},
    ]
    names = _rendered("كمل", msgs)
    for tool in VISION_TOOLS:
        assert tool in names, names


def test_used_vision_tool_stays_sticky() -> None:
    msgs = [
        {"role": "user", "content": "fix the parser"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "pdf_ocr_read", "arguments": "{}"}}]},
        {"role": "tool", "name": "pdf_ocr_read", "tool_call_id": "c1", "content": "..."},
        {"role": "user", "content": "fix the parser now"},
    ]
    assert "pdf_ocr_read" in _rendered("fix the parser now", msgs)


def test_trigger_does_not_reveal_unrelated_doko_tools() -> None:
    names = _rendered("كمل T14 من TASKS.md وقارن الطبعة الأصلية")
    assert not any(n.startswith("doko_img_") for n in names), names

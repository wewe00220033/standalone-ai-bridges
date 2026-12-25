"""Offline unit tests (2026-12-21) for TITLE-01 Hybrid Multi-Provider Smart Session Titling.

Covers:
1. extract_title_source_context (<message>/<conversation>, Current title, noise & path stripping, path basename fallback).
2. Cascade order (8026 -> 8022 -> 8027 -> 8030 -> clean 0ms fallback), skip_ports, X-OpenCode-Smart-Title-Hop: 1,
   send_system_role per provider, and zero 'title' keyword in outbound prompts.
3. Multi-hop failover (500 -> 409/418 -> Astra :8030 -> clean fallback never returning '5:54' or '@session:...').
4. sanitize_smart_title (UI tags, quotes, prefixes, 60-char clamp, refusals, prompt echoes, timestamps, @session).
5. TTL cache hit, 60s negative cooldown on HTTP 409/418/exception, and OPENCODE_SMART_TITLE_ENABLED=0 kill-switch.
6. CaprioleGuestLLM async integration (acompletion + astreaming): X-OpenCode-Smart-Title-Hop loop bypass and
   OPENCODE_SMART_TITLE_IN_TESTS=1 hybrid routing with skip_ports={8030} and zero live HTTP sockets.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import pytest
from litellm.utils import ModelResponse

ROOT = Path(__file__).resolve().parent.parent
GITHUB_ROOT = ROOT.parent
for _p in (str(ROOT), str(GITHUB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shared_bridge_core.smart_title as st  # noqa: E402
from shared_bridge_core import (  # noqa: E402
    SMART_TITLE_HOP_HEADER,
    clear_smart_title_cache,
    clear_smart_title_cooldowns,
    extract_title_source_context,
    generate_clean_fallback_title,
    generate_smart_title_hybrid,
    is_smart_title_hop,
    sanitize_smart_title,
)


@pytest.fixture(autouse=True)
def _reset_smart_title_state() -> Any:
    clear_smart_title_cache()
    clear_smart_title_cooldowns()
    try:
        yield
    finally:
        clear_smart_title_cache()
        clear_smart_title_cooldowns()


def test_extract_title_source_context_strips_noise_timestamps_and_paths() -> None:
    msgs = [
        {"role": "system", "content": "You name conversations so the user can find them later. Reply with only the title."},
        {
            "role": "user",
            "content": (
                "Current title: 5:54\n"
                "<message>\n"
                "5:54\n"
                "@session:ses_d671aa3fcffdnRJQ8KVBdp8TGB\n"
                "🎙️ تفريغ الفويس المسجل (Verbatim Transcription):\n"
                "⚠️ تنبيه: تفريغ آلي قد يحتوي على كلمات سمعية غير دقيقة.\n"
                "C:\\Users\\demo\\Pictures\\Screenshots\\Screenshot_2026.png\n"
                "\"D:\\Projects\\story-demo\\book.pdf\"\n"
                "<system-reminder>internal boilerplate</system-reminder>\n"
                "مراجعة كتاب أعلام السنة المنشورة صفحة 121 لسليم\n"
                "</message>"
            ),
        },
    ]
    snippet, cur_title = extract_title_source_context(msgs)
    assert cur_title == "5:54"
    assert "5:54" not in snippet
    assert "@session:" not in snippet
    assert "تفريغ الفويس" not in snippet
    assert "Screenshot_2026.png" not in snippet
    assert "internal boilerplate" not in snippet
    assert "مراجعة كتاب أعلام السنة المنشورة صفحة 121 لسليم" in snippet

    # Paths-only fallback uses clean basenames rather than empty text or raw Windows drive noise
    msgs_paths_only = [
        {
            "role": "user",
            "content": (
                "<conversation>\n"
                "5:54\n"
                "D:\\Projects\\demo-repo\\custom_handler.py\n"
                "\"C:\\Users\\demo\\Desktop\\notes_v2.md\"\n"
                "</conversation>"
            ),
        }
    ]
    p_snippet, p_cur = extract_title_source_context(msgs_paths_only)
    assert p_cur == ""
    assert p_snippet.startswith("ملفات: ")
    assert "custom_handler.py" in p_snippet
    assert "notes_v2.md" in p_snippet
    assert "D:\\" not in p_snippet


def test_is_smart_title_hop_header_detection() -> None:
    assert is_smart_title_hop(None) is False
    assert is_smart_title_hop({}) is False
    assert is_smart_title_hop({"X-OpenCode-Smart-Title-Hop": "1"}) is True
    assert is_smart_title_hop({SMART_TITLE_HOP_HEADER: "true"}) is True
    assert is_smart_title_hop({"x-opencode-smart-title-hop": "YES"}) is True
    assert is_smart_title_hop({"X-OpenCode-Smart-Title-Hop": "0"}) is False

    class _CaseHeaders:
        def items(self):
            return [("Content-Type", "application/json"), ("X-OPENCODE-SMART-TITLE-HOP", "1")]

    assert is_smart_title_hop(_CaseHeaders()) is True


def test_cascade_order_skip_ports_hop_header_and_zero_title_keyword() -> None:
    calls: List[Tuple[str, Dict[str, str], Dict[str, Any], float]] = []

    def fake_post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
        calls.append((url, dict(headers), payload, timeout))
        return 200, json.dumps({"choices": [{"message": {"content": "إصلاح بوابة الرؤية وقراءة الصور"}}]}, ensure_ascii=False)

    msgs = [
        {"role": "system", "content": "You name conversations so the user can find them later. Reply with only the title."},
        {"role": "user", "content": "<message>\nعايزين نشغل قراءة الصور بالتوازي بين شلبي ونوت جي بي تي\n</message>"},
    ]

    # First hit without skip_ports hits Shelby :8026 (user-only, no system role, zero 'title' keyword)
    title, meta = generate_smart_title_hybrid(msgs, http_post=fake_post, return_meta=True)
    assert title == "إصلاح بوابة الرؤية وقراءة الصور"
    assert meta["source"] == "live"
    assert meta["port"] == 8026
    assert meta["provider"] == "shelby"
    assert len(calls) == 1
    url0, hdrs0, pay0, _to0 = calls[0]
    assert url0 == "http://127.0.0.1:8026/v1/chat/completions"
    assert hdrs0.get("X-OpenCode-Smart-Title-Hop") == "1"
    assert len(pay0["messages"]) == 1 and pay0["messages"][0]["role"] == "user"
    assert "title" not in json.dumps(pay0, ensure_ascii=False).lower()

    # Second run on fresh cache with skip_ports={8026} skips Shelby and calls NoteGPT :8022 (with system role + auth)
    clear_smart_title_cache()
    calls.clear()
    title2, meta2 = generate_smart_title_hybrid(msgs, skip_ports={8026}, http_post=fake_post, return_meta=True)
    assert title2 == "إصلاح بوابة الرؤية وقراءة الصور"
    assert meta2["port"] == 8022
    assert meta2["provider"] == "notegpt"
    assert "shelby:8026:skipped_self" in meta2["attempts"]
    assert len(calls) == 1
    url1, hdrs1, pay1, _to1 = calls[0]
    assert url1 == "http://127.0.0.1:8022/v1/chat/completions"
    assert hdrs1.get("X-OpenCode-Smart-Title-Hop") == "1"
    assert hdrs1.get("Authorization") and hdrs1.get("Authorization") == st._PROVIDERS[1]["auth"]
    assert [m["role"] for m in pay1["messages"]] == ["system", "user"]
    assert "title" not in json.dumps(pay1, ensure_ascii=False).lower()


def test_multihop_failover_sequence_and_clean_fallback() -> None:
    visited_urls: List[str] = []

    def failover_to_notegpt(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
        visited_urls.append(url)
        if ":8026/" in url:
            return 500, "upstream 500"
        if ":8022/" in url:
            return 200, json.dumps({"choices": [{"message": {"content": "تنظيم مهام القراءة والاختبار"}}]}, ensure_ascii=False)
        raise AssertionError(f"Unexpected call to {url}")

    msgs = [{"role": "user", "content": "<message>\n5:54\n@session:ses_abc\nتنظيم مهام القراءة في المشروع\n</message>"}]
    t1, m1 = generate_smart_title_hybrid(msgs, http_post=failover_to_notegpt, return_meta=True)
    assert t1 == "تنظيم مهام القراءة والاختبار"
    assert visited_urls == ["http://127.0.0.1:8026/v1/chat/completions", "http://127.0.0.1:8022/v1/chat/completions"]
    assert m1["attempts"] == ["shelby:8026:http_500"]

    # Scenario 2: 8026=500, 8022=refusal(invalid_reply), 8027=418 -> 8030 Astra succeeds
    clear_smart_title_cache()
    clear_smart_title_cooldowns()
    visited_urls.clear()

    def failover_to_astra(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
        visited_urls.append(url)
        if ":8026/" in url:
            return 500, "err"
        if ":8022/" in url:
            return 200, json.dumps({"choices": [{"message": {"content": "لا أستطيع تنفيذ هذا الطلب"}}]}, ensure_ascii=False)
        if ":8027/" in url:
            return 418, "teapot"
        if ":8030/" in url:
            return 200, json.dumps({"choices": [{"message": {"content": "مراجعة خطة القراءة والاختبار"}}]}, ensure_ascii=False)
        raise AssertionError(f"Unexpected url {url}")

    t2, m2 = generate_smart_title_hybrid(msgs, http_post=failover_to_astra, return_meta=True)
    assert t2 == "مراجعة خطة القراءة والاختبار"
    assert m2["port"] == 8030
    assert m2["provider"] == "litellm8030"
    assert m2["attempts"] == ["shelby:8026:http_500", "notegpt:8022:invalid_reply", "doko:8027:http_418"]
    assert visited_urls == [
        "http://127.0.0.1:8026/v1/chat/completions",
        "http://127.0.0.1:8022/v1/chat/completions",
        "http://127.0.0.1:8027/v1/chat/completions",
        "http://127.0.0.1:8030/v1/chat/completions",
    ]

    # Scenario 3: All 4 fail -> clean 0ms fallback never returns '5:54' or '@session:...'
    clear_smart_title_cache()
    clear_smart_title_cooldowns()

    def all_fail(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
        return 503, "down"

    t3, m3 = generate_smart_title_hybrid(msgs, http_post=all_fail, return_meta=True)
    assert m3["source"] == "fallback"
    assert t3 and t3 != "5:54" and "@session:" not in t3
    assert "تنظيم مهام القراءة" in t3

    # Empty message context uses clean default_title
    empty_fb = generate_clean_fallback_title([{"role": "user", "content": "5:54\n@session:ses_123"}], default_title="Workspace Chat")
    assert empty_fb == "Workspace Chat"


def test_sanitize_smart_title_cleaning_and_rejections() -> None:
    assert sanitize_smart_title("<box><title>العنوان: \"إصلاح بوابة الصور.\"</title></box>") == "إصلاح بوابة الصور"
    assert sanitize_smart_title("```text\nTitle: Parallel Vision Reader:\n```") == "Parallel Vision Reader"
    assert sanitize_smart_title("1. مراجعة سجل الأخطاء،") == "مراجعة سجل الأخطاء"
    assert sanitize_smart_title("2026 Roadmap") == "2026 Roadmap"

    long_raw = "This is a deliberately very long conversation title that exceeds sixty characters easily for truncation testing"
    clamped = sanitize_smart_title(long_raw)
    assert clamped is not None and len(clamped) <= 60 and not long_raw.startswith(clamped + "x")

    # Reject garbage, timestamps, session refs, refusals, prompt echoes
    for bad in (
        None,
        "",
        "A",
        "...",
        "5:54",
        "12:05 PM",
        "@session:ses_d671aa3f",
        "لا أستطيع الوصول للملفات",
        "I cannot generate that",
        "I can't help with files",
        "[image omitted]",
        "HTTP 418 error",
        "لخّص موضوع المحادثة التالية",
        "Reply with only the session name",
    ):
        assert sanitize_smart_title(bad) is None, f"Expected None for {bad!r}"


def test_cache_ttl_cooldown_and_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    call_urls: List[str] = []

    def post_with_409(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
        call_urls.append(url)
        if ":8026/" in url:
            return 409, "busy"
        return 200, json.dumps({"choices": [{"message": {"content": "تحسين تسمية جلسات OpenCode"}}]}, ensure_ascii=False)

    msgs1 = [{"role": "user", "content": "<message>عايزين نظبط تسمية الجلسات التلقائية في البروكسي</message>"}]
    t_live, m_live = generate_smart_title_hybrid(msgs1, http_post=post_with_409, return_meta=True)
    assert t_live == "تحسين تسمية جلسات OpenCode"
    assert m_live["source"] == "live" and m_live["port"] == 8022
    assert len(call_urls) == 2

    # Repeat same context -> TTL cache hit with 0 extra HTTP calls
    t_cache, m_cache = generate_smart_title_hybrid(msgs1, http_post=post_with_409, return_meta=True)
    assert t_cache == t_live
    assert m_cache["source"] == "cache"
    assert len(call_urls) == 2

    # New uncached context -> :8026 is in 60s cooldown from HTTP 409, skipped directly without HTTP call
    msgs2 = [{"role": "user", "content": "<message>اختبار ملفات البروكسي وبورتات الجسور المحلية</message>"}]
    _t2, m2 = generate_smart_title_hybrid(msgs2, http_post=post_with_409, return_meta=True)
    assert m2["source"] == "live" and m2["port"] == 8022
    assert "shelby:8026:cooldown(http_409)" in m2["attempts"]
    assert len(call_urls) == 3  # Only :8022 called on second uncached turn

    # Kill-switch disables remote calls immediately
    clear_smart_title_cache()
    monkeypatch.setenv("OPENCODE_SMART_TITLE_ENABLED", "0")
    t_dis, m_dis = generate_smart_title_hybrid(msgs2, http_post=post_with_409, return_meta=True)
    assert m_dis["source"] == "disabled"
    assert t_dis and "@session:" not in t_dis
    assert len(call_urls) == 3


@pytest.mark.asyncio
async def test_capriole_guest_llm_hop_guard_and_hybrid_titling(monkeypatch: pytest.MonkeyPatch) -> None:
    from custom_handler import CaprioleGuestLLM

    title_msgs = [
        {"role": "system", "content": "You name conversations so the user can find them later. Reply with only the title."},
        {"role": "user", "content": "<message>\n5:54\n@session:ses_xyz\nمراجعة صفحة 121 في كتاب أعلام السنة\n</message>"},
    ]

    wire_calls: List[int] = []

    async def fake_wire(**_kw: Any) -> str:
        wire_calls.append(1)
        return "WIRE_CALLED_FOR_HOP"

    llm = CaprioleGuestLLM(wire_caller=fake_wire)

    # 1) Default test guard (OPENCODE_SMART_TITLE_IN_TESTS unset) + wire_caller skips live HTTP & returns instant clean title
    resp_guard = await llm.acompletion(
        model="capriole_guest/openai/gpt-6.3-astra-thinking",
        messages=title_msgs,
        api_base="",
        custom_prompt_dict={},
        model_response=ModelResponse(),
        print_verbose=lambda *_a, **_k: None,
        encoding=None,
        api_key=None,
        logging_obj=None,
        optional_params={"max_tokens": 40},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    )
    assert len(wire_calls) == 0
    assert resp_guard.choices[0].finish_reason == "stop"
    assert resp_guard.choices[0].message.content and "5:54" not in resp_guard.choices[0].message.content

    # 2) Passing X-OpenCode-Smart-Title-Hop: 1 MUST bypass titling shortcut and invoke _wire_caller (no recursion loop!)
    resp_hop = await llm.acompletion(
        model="capriole_guest/openai/gpt-6.3-astra-thinking",
        messages=title_msgs,
        api_base="",
        custom_prompt_dict={},
        model_response=ModelResponse(),
        print_verbose=lambda *_a, **_k: None,
        encoding=None,
        api_key=None,
        logging_obj=None,
        optional_params={"max_tokens": 40},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
        headers={"X-OpenCode-Smart-Title-Hop": "1"},
    )
    assert len(wire_calls) == 1
    assert resp_hop.choices[0].message.content == "WIRE_CALLED_FOR_HOP"

    # 3) Enable OPENCODE_SMART_TITLE_IN_TESTS=1 with mocked _default_http_post -> both acompletion & astreaming
    #    invoke generate_smart_title_hybrid with skip_ports={8030} (zero calls to :8030!)
    clear_smart_title_cache()
    clear_smart_title_cooldowns()
    seen_ports: List[str] = []

    def mocked_http_post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
        seen_ports.append(url)
        assert ":8030/" not in url
        assert headers.get("X-OpenCode-Smart-Title-Hop") == "1"
        return 200, json.dumps({"choices": [{"message": {"content": "مراجعة صفحة 121 أعلام السنة"}}]}, ensure_ascii=False)

    monkeypatch.setenv("OPENCODE_SMART_TITLE_IN_TESTS", "1")
    monkeypatch.setattr(st, "_default_http_post", mocked_http_post)

    resp_live = await llm.acompletion(
        model="capriole_guest/openai/gpt-6.3-astra-thinking",
        messages=title_msgs,
        api_base="",
        custom_prompt_dict={},
        model_response=ModelResponse(),
        print_verbose=lambda *_a, **_k: None,
        encoding=None,
        api_key=None,
        logging_obj=None,
        optional_params={"max_tokens": 40},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    )
    assert resp_live.choices[0].message.content == "مراجعة صفحة 121 أعلام السنة"
    assert len(seen_ports) == 1 and ":8026/" in seen_ports[0]

    # Clear cache so astreaming hits the hybrid path freshly too, then verify chunks
    clear_smart_title_cache()
    stream_chunks: List[Dict[str, Any]] = []
    async for ch in llm.astreaming(
        model="capriole_guest/openai/gpt-6.3-astra-thinking",
        messages=title_msgs,
        api_base="",
        custom_prompt_dict={},
        model_response=ModelResponse(),
        print_verbose=lambda *_a, **_k: None,
        encoding=None,
        api_key=None,
        logging_obj=None,
        optional_params={"max_tokens": 40},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    ):
        stream_chunks.append(ch)
    assert len(seen_ports) == 2
    assert any(c.get("text") == "مراجعة صفحة 121 أعلام السنة" for c in stream_chunks)
    assert stream_chunks[-1]["is_finished"] is True and stream_chunks[-1]["finish_reason"] == "stop"

    # Also verify astreaming respects X-OpenCode-Smart-Title-Hop: 1
    hop_chunks: List[Dict[str, Any]] = []
    async for ch in llm.astreaming(
        model="capriole_guest/openai/gpt-6.3-astra-thinking",
        messages=title_msgs,
        api_base="",
        custom_prompt_dict={},
        model_response=ModelResponse(),
        print_verbose=lambda *_a, **_k: None,
        encoding=None,
        api_key=None,
        logging_obj=None,
        optional_params={"max_tokens": 40},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
        headers={"X-OpenCode-Smart-Title-Hop": "1"},
    ):
        hop_chunks.append(ch)
    assert len(wire_calls) == 2
    assert any("WIRE_CALLED_FOR_HOP" in str(c.get("text") or "") for c in hop_chunks)

    # 4) Production mode (CaprioleGuestLLM() with wire_caller=None and OPENCODE_SMART_TITLE_IN_TESTS unset)
    #    MUST still route through generate_smart_title_hybrid cleanly
    monkeypatch.delenv("OPENCODE_SMART_TITLE_IN_TESTS", raising=False)
    clear_smart_title_cache()
    prod_llm = CaprioleGuestLLM()
    resp_prod = await prod_llm.acompletion(
        model="capriole_guest/openai/gpt-6.3-astra-thinking",
        messages=title_msgs,
        api_base="",
        custom_prompt_dict={},
        model_response=ModelResponse(),
        print_verbose=lambda *_a, **_k: None,
        encoding=None,
        api_key=None,
        logging_obj=None,
        optional_params={"max_tokens": 40},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    )
    assert resp_prod.choices[0].message.content == "مراجعة صفحة 121 أعلام السنة"
    assert len(seen_ports) == 3

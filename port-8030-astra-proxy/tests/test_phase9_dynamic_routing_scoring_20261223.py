"""Offline tests (2026-12-23, T-97): capability-driven tool router, repair widening, adaptive source scoring.

The incident is OpenCode session ses_d5df831e. SEQ #42 and #53 already showed the web tools, so their tests are
regression guards that pass on the code before this change as well (names start with test_guard_); so do the wording and
switch-off controls. Everything else must fail there. No network, no live gateway, no real proxy address.
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import custom_handler as ch  # noqa: E402
import proxy_refresher as pr  # noqa: E402
import tool_codec as tc  # noqa: E402

WS = "D:\\ws"
WEB = {"webfetch", "websearch"}
CORE = {"read", "glob", "grep", "shell", "patch", "todowrite"}
ORCH = {f"orchestrator_{x}" for x in ("discover", "lease", "models", "preset", "spawn", "spawn_batch", "trace")}
WORKERS = ORCH | {"subagent"}
# The 37 tools OpenCode declared in the incident: the built-in ones, three plugins and two MCP servers.
TOOLS_37 = (
    "read", "glob", "grep", "shell", "patch", "todowrite", "webfetch", "websearch", "skill", "subagent", "question", "execute",
    *sorted(ORCH), "doko_img_guide", "doko_img_logs", "doko_img_parse", "doko_img_run", "doko_img_status",
    "vision_inspect", "pdf_ocr_read", "zizo-hub_list_tasks", "zizo-hub_add_task", "zizo-hub_update_task",
    "zizo-hub_list_memory", "zizo-hub_propose_memory", "zizo-hub_list_paths", "zizo-hub_add_recipe",
    "zizo-hub_get_review_report", "useai-compound_useai_read", "useai-compound_useai_apply", "useai-compound_useai_undo",
)
SEQ42 = (
    "ابحث بدقة ومن مصادر حية وموثوقة (GitHub, Reddit, Hacker News, Lobsters, توثيق أدوات مفتوحة المصدر) في 3 محاور هندسية "
    "عملية لبيئة Windows في مصر وبميزانية 0 دولار:\n1) مصادر بروكسيات مجانية عالية البقاء.\n2) تصميم واجهة سطرين متبدّلين "
    "لحظياً في إضافات OpenCode.\n3) أنماط الحراسة والتعافي الذاتي حتى لا يعاقب المسبح بروكسياته السليمة أثناء تقطيع الإنترنت.\n"
    "قدّم النتائج منسّقة كقوائم نقطية واضحة مع الروابط الحقيقية وحداثة المصادر وأي عيوب عملية."
)
SEQ53 = "كمل لا تتوقف لا نهيا نهايا المهم انك تجيب كل حاجه"
SEQ63 = (
    "🔄 [استئناف تلقائي بعد انقطاع البث 1/3]: تم حفظ الجزء السابق من ردك بالكامل. كمّل فوراً من آخر نقطة استئناف بالظبط "
    "(من آخر جملة توقفت عندها) بدون إعادة بناء أو تكرار ما سبق."
)
SEQ74 = (
    "كمل لكن سجل كل حاجه ف مجلد مجلد جديد اي اسم مناسب المهم حط ف كل حاجه فيه مع شغل معاك عمال و كل عامل يسجل كل حاجه  "
    "علشان مش نعيد كل حاجه من اول تاني"
)
DENIAL91 = (
    "**تنبيه مهم:** أقدر أستكمل البحث والتوثيق هنا، لكن مفيش اتصال فعلي متاح لي في المحادثة الحالية لتنفيذ تعديلات على قرص "
    "جهازك أو تشغيل عمال مستقلين."
)
SEQ91 = (
    "هكمّل من آخر نقطة وصلنا لها، وهنفصل البحث بالكامل عن ملفات مشروع قصص الأطفال.\n\n## ① هيكل حفظ البحث\n\n"
    + "\n".join(f"- 🟢 نتيجة رقم {i} تحققت منها بمصدر رسمي وتفاصيلها محفوظة في الملخص." for i in range(1, 45))
    + "\n\n## ④ نقطة الاستئناف الحالية\n\n- ✅ تحديد هيكل أرشفة مستقل.\n- لم يتم إنشاء المجلد فعليًا.\n\n" + DENIAL91
)


def _tool(name: str, desc: str = "", props: Tuple[str, ...] = ()) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {p: {"type": "string"} for p in props}}}}


T37 = [_tool(n) for n in TOOLS_37]


def _u(text: str) -> Dict[str, Any]:
    return {"role": "user", "content": text}


def _a(text: str) -> Dict[str, Any]:
    return {"role": "assistant", "content": text}


SYS = {"role": "system", "content": f"Working directory: {WS}"}
H42 = [SYS, _u(SEQ42)]
H53 = H42 + [_a("تقرير البحث، الجزء الأول."), _u(SEQ53)]
H63 = H53 + [_a("الجزء الثاني انقطع"), _u(SEQ63)]
H74 = H63 + [_a("باقي الجزء الثاني."), _u(SEQ74)]


def _enc(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> tc.EncodedRequest:
    return tc.encode_request(messages, tools=tools or T37, tool_choice="auto")


def _shown(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> Set[str]:
    return set(_enc(messages, tools).rendered_tool_names)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for name in list(os.environ):
        if name.startswith(("CAPRIOLE_", "PROXY_", "PROXYWHIRL_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PROXY_SOURCE_SCORES_PATH", str(tmp_path / "scores.json"))
    if hasattr(pr, "reset_source_scores"):
        pr.reset_source_scores()
    yield
    if hasattr(pr, "reset_source_scores"):
        pr.reset_source_scores()


# ================================================================================ 1. the incident
def test_schema_matches_the_incident() -> None:
    assert len(TOOLS_37) == len(set(TOOLS_37)) == 37


def test_guard_seq42_keeps_the_web_family_and_stays_light() -> None:
    names = _shown(H42)
    assert CORE | WEB <= names and len(names) <= 12
    assert "orchestrator_spawn" not in names


def test_guard_seq53_short_continuation_keeps_the_web_family() -> None:
    assert CORE | WEB <= _shown(H53)


def test_seq63_automatic_resume_keeps_the_tools_of_the_request_it_resumes() -> None:
    names = _shown(H63)
    assert CORE | WEB <= names and "orchestrator_spawn" not in names


def test_seq74_shows_the_whole_worker_family_and_the_research_it_continues() -> None:
    names = _shown(H74)
    assert CORE | WORKERS | WEB <= names, sorted((CORE | WORKERS | WEB) - names)
    assert len(names) <= 20
    assert not any(n.startswith(("doko_", "zizo-hub_", "useai-")) for n in names)


def test_seq74_alone_shows_the_worker_family() -> None:
    assert WORKERS <= _shown([SYS, _u(SEQ74)])


@pytest.mark.parametrize("text", [
    "قارن بين مستودعات GitHub المشهورة في الموضوع ده", "شوف الناس بتقول ايه على Reddit و Hacker News",
    "هات من مصادر موثوقة آخر الأخبار", "ابحث عن أفضل طريقة لحل المشكلة دي", "check lobsters threads about SSE",
])
def test_web_wording_shows_every_web_tool(text: str) -> None:
    assert WEB <= _shown([SYS, _u(text)])


@pytest.mark.parametrize("text", [
    "شغل معاك عمال يسجلوا كل حاجة", "هات 3 عمال يراجعوا الكود", "وزع الشغل على عمال", "شغّل فريق عمال على المهمة",
    "نفذ المهام دي بالتوازي", "خلي كل عامل يكتب تقرير", "use parallel workers for this", "delegate this to helpers",
])
def test_worker_wording_shows_the_family_with_spawn_batch(text: str) -> None:
    assert WORKERS <= _shown([SYS, _u(text)])


@pytest.mark.parametrize("text", [
    "عامل ايه النهارده", "البرنامج عمال يقفل لوحده", "الشغل عمال يقف كل شوية",
    "انا عامل ملف جديد اسمه notes.md", "السرعة هي العامل الحاسم هنا", "ابحث في كل ملفات المجلد عن كلمة greet",
    "ابحث عن كل استدعاءات print جوه ملفات البايثون هنا", "اكتب توثيق للدوال في ملف README.md",
    "بدون عمال، صلح الباج في parser.py",
])
def test_guard_local_and_everyday_wording_triggers_nothing(text: str) -> None:
    names = _shown([SYS, _u(text)])
    assert not names & (WEB | {"orchestrator_spawn", "orchestrator_spawn_batch", "orchestrator_lease"}), sorted(names)


def test_the_plural_greeting_does_not_show_spawn_batch() -> None:
    assert not _shown([SYS, _u("عاملين ايه يا شباب")]) & WORKERS


def test_a_child_session_is_not_offered_the_worker_family() -> None:
    text = "You are a subagent spawned by another session. Read greetings.py and return its total line count."
    assert tc.match_turn_capabilities(text) == set()
    assert "orchestrator_spawn_batch" not in _shown([SYS, _u(text)])


def test_naming_one_orchestrator_tool_does_not_pull_in_the_rest() -> None:
    names = _shown([SYS, _u("فوّض المراجعة عبر orchestrator_spawn")])
    assert "orchestrator_spawn" in names and "orchestrator_lease" not in names
    assert "orchestrator_lease" in _shown([SYS, _u("فوّض المراجعة لوكيل مساعد")])


# ================================================================================ 2. tools nobody listed
FUTURE = [
    _tool("custom_research_fetch", "Fetch a page", ("target",)),
    _tool("team_worker_dispatch", "Dispatch a job", ("job",)),
    _tool("acme_lookup_x", "Look something up on the web", ("url",)),
    _tool("nimbus_launch", "Hand the job to a sub-agent", ("agent",)),
    _tool("nimbus_board", "Show the board"),
    _tool("skywriter_misc", "Reads the web, runs workers, edits files, does OCR", ("text",)),
]


def test_capabilities_are_inferred_from_name_parameters_and_description() -> None:
    caps = {t["function"]["name"]: set(tc.infer_tool_capabilities(t)) for t in FUTURE}
    assert caps["custom_research_fetch"] == {"web_research"}
    assert caps["team_worker_dispatch"] == {"orchestration_workers"}
    assert caps["acme_lookup_x"] == {"web_research"}  # parameter + description, nothing in the name
    assert caps["nimbus_launch"] == {"orchestration_workers"}
    assert caps["skywriter_misc"] == set()  # a description alone never decides
    assert tc.infer_tool_capabilities(_tool("task")) and not tc.infer_tool_capabilities(_tool("zizo-hub_add_task"))
    assert set(tc.infer_tool_capabilities(_tool("doko_img_run", "vision", ("image_path",)))) == {"image_generation"}


def test_future_tools_follow_their_capability() -> None:
    tools = T37 + FUTURE
    future = {t["function"]["name"] for t in FUTURE}
    assert _shown([SYS, _u("هات من مصادر حية على GitHub")], tools) & future == {"custom_research_fetch", "acme_lookup_x"}
    workers = _shown([SYS, _u("شغل معاك عمال")], tools) & future
    assert workers == {"team_worker_dispatch", "nimbus_launch", "nimbus_board"}  # the board shares the namespace
    assert not _shown([SYS, _u("عدل README.md")], tools) & future


def test_a_namespace_with_a_spawn_tool_is_one_family() -> None:
    tools = [_tool(n) for n in sorted(CORE)] + [_tool(f"filler_{i}x") for i in range(14)] + [_tool("nova_spawn"), _tool("nova_board")]
    assert {"nova_spawn", "nova_board"} <= _shown([SYS, _u("شغل معاك عمال")], tools)


def test_an_unknown_plugin_shows_when_its_distinctive_word_is_used() -> None:
    tools = T37 + [_tool("acme_translate_page")]
    assert "acme_translate_page" in _shown([SYS, _u("please translate README.md")], tools)
    assert "acme_translate_page" not in _shown([SYS, _u("عدل README.md")], tools)


def test_the_cap_holds_and_never_drops_what_was_already_shown() -> None:
    many = T37 + [_tool(f"team_worker_{i}") for i in range(40)]
    names = _shown(H74, many)
    assert len(names) == 20 and CORE | WEB <= names


def test_guard_the_router_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPRIOLE_TOOL_ROUTER_ENABLED", "0")
    assert _shown(H74) == CORE and CORE | WEB <= _shown(H53)


# ================================================================================ 3. tool_capabilities.json
def _write_caps(path: Path, caps: Dict[str, Any], **top: Any) -> None:
    path.write_text(json.dumps({"capabilities": caps, **top}, ensure_ascii=False), encoding="utf-8")


def test_the_shipped_file_loads_and_covers_the_built_in_capabilities() -> None:
    data = json.loads((ROOT / "tool_capabilities.json").read_text(encoding="utf-8"))
    assert set(tc._DEFAULT_TOOL_CAPABILITIES["capabilities"]) <= set(data["capabilities"])
    table = tc.load_tool_capabilities()
    assert table.max_rendered_tools == 20 and "web_research" in table.capabilities


def test_new_triggers_and_a_new_capability_need_json_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "caps.json"
    monkeypatch.setenv("CAPRIOLE_TOOL_CAPABILITIES_PATH", str(path))
    tools = T37 + [_tool("acme_ledger_post")]
    ask_web, ask_pay = [SYS, _u("اسأل العفريت الأزرق")], [SYS, _u("سدد الفاتورة")]
    _write_caps(path, {"web_research": {"strong": {"phrases": ["العفريت الأزرق"]}}})
    assert WEB <= _shown(ask_web, tools) and WEB <= _shown([SYS, _u("شوف GitHub")], tools)  # added, not replaced
    assert "acme_ledger_post" not in _shown(ask_pay, tools)
    # an edit is picked up without a restart
    _write_caps(path, {"payments": {"match": {"name_tokens": ["ledger"]}, "strong": {"phrases": ["فاتورة"]}}}, limits={"max_rendered_tools": 30})
    assert "acme_ledger_post" in _shown(ask_pay, tools) and not WEB & _shown(ask_web, tools)
    assert tc.load_tool_capabilities().max_rendered_tools == 30
    # replace and disable
    _write_caps(path, {"web_research": {"mode": "replace", "match": {"name_tokens": ["webfetch"]}, "strong": {"phrases": ["زقزوق"]}},
                       "orchestration_workers": {"enabled": False}})
    assert _shown([SYS, _u("زقزوق")], tools) & WEB == {"webfetch"}
    assert "orchestrator_spawn_batch" not in _shown([SYS, _u("شغل معاك عمال")], tools)


@pytest.mark.parametrize("content", [None, "", "{not json", "[1, 2]", '{"capabilities": 5}'])
def test_a_missing_or_damaged_file_falls_back_to_the_built_in_table(content: Optional[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "caps.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setenv("CAPRIOLE_TOOL_CAPABILITIES_PATH", str(path))
    assert WORKERS | WEB <= _shown(H74)


def test_a_bad_pattern_or_wrong_types_cost_only_themselves(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "caps.json"
    monkeypatch.setenv("CAPRIOLE_TOOL_CAPABILITIES_PATH", str(path))
    _write_caps(path, {"web_research": {"strong": {"patterns": ["(unclosed", 7, "زقزوق"], "phrases": "x"}, "match": 3},
                       "orchestration_workers": "nonsense"}, limits={"max_rendered_tools": "many"})
    assert WEB <= _shown([SYS, _u("زقزوق")]) and WORKERS <= _shown([SYS, _u("شغل معاك عمال")])


# ================================================================================ 4. refusal rescue
def _run(replies: List[str], messages: List[Dict[str, Any]], *, turn: Any = None, tools: Any = None) -> Tuple[Any, List[Dict[str, Any]]]:
    calls: List[Dict[str, Any]] = []

    async def wire(*, message: str, history: List[Dict[str, str]], **_kw: Any) -> str:
        calls.append({"message": message, "history": history})
        return replies[len(calls) - 1]

    async def go() -> Any:
        llm = ch.CaprioleGuestLLM(wire_caller=wire)
        return await llm._execute_with_single_repair(
            upstream_model="m", encoded=_enc(messages, tools), auth_mode="guest", auth_params={}, turn=turn)

    decoded, _p, _c = asyncio.run(go())
    return decoded, calls


# what the model had in #91: only the six core tools were rendered
H91 = [SYS, _u(SEQ74), {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "glob", "arguments": '{"pattern": "*"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "glob", "content": "README.md"}]
SPAWN = '```tool_call\n{"name": "orchestrator_spawn_batch", "arguments": {}}\n```'
PATCH = '```tool_call\n{"name": "patch", "arguments": {}}\n```'


def _focused_like_the_incident(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the six core tools, as the incident did, whatever the router would show now."""
    monkeypatch.setattr(tc, "select_focused_tools", lambda tools, *_a, **_k: [t for t in tools if t["function"]["name"] in CORE])


def test_seq91_refusal_is_recognised_as_a_capability_denial() -> None:
    assert tc.detect_false_tool_refusal_detail(_enc(H91), SEQ91)[1] == "capability_denial"
    assert tc.detect_false_tool_refusal_detail(_enc(H91), DENIAL91)[1] == "capability_denial"
    assert tc.detect_false_tool_refusal_detail(_enc(H91), "I am unable to spawn workers in this setup.")[1] == "capability_denial"


@pytest.mark.parametrize("reply", [
    "I started two; I cannot run workers more than two at a time.",
    "مفيش اتصال فعلي بين الموضوعين، والنتيجة محفوظة في الملف.",
    "BLOCKED: مفيش وصول لقاعدة البيانات البعيدة.",
])
def test_guard_honest_statements_are_not_denials(reply: str) -> None:
    assert tc.detect_false_tool_refusal_detail(_enc(H91), reply)[1] != "capability_denial"


def test_guard_denying_workers_is_honest_when_no_worker_tool_exists() -> None:
    reply = "I do not have workers here: unable to spawn workers in this setup."
    enc = _enc([SYS, _u("راجع README.md")], [_tool(n) for n in sorted(CORE)])
    assert tc.detect_false_tool_refusal_detail(enc, reply)[0] is None


def test_seq91_rescue_round_shows_the_hidden_workers_and_saves_first(monkeypatch: pytest.MonkeyPatch) -> None:
    _focused_like_the_incident(monkeypatch)
    assert set(_enc(H91).rendered_tool_names) == CORE
    decoded, calls = _run([SEQ91, PATCH], H91)
    assert len(calls) == 2 and decoded.kind == "tool_call" and decoded.tool_calls[0]["function"]["name"] == "patch"
    msg = calls[1]["message"]
    for name in WORKERS:
        assert f"- {name}(" in msg, name
    listed = set(re.findall(r"(?m)^- ([\w-]+)\(", msg))
    assert len(listed) <= 20 and CORE <= listed
    save_with = re.search(r"emit ONE ```tool_call using (\S+) that writes", msg).group(1).split("/")
    assert save_with[0] == "patch" and set(save_with) <= listed  # it used to name tools that were not listed
    assert "in the NEXT turn, after this save" in msg


def test_unexecuted_action_also_widens(monkeypatch: pytest.MonkeyPatch) -> None:
    _focused_like_the_incident(monkeypatch)
    text = "جهزت الخطة، لكن لم يتم إنشاء المجلد فعليا."
    assert tc.detect_false_tool_refusal_detail(_enc(H91), text)[1] == "unexecuted_action"
    decoded, calls = _run([text, SPAWN], H91)
    assert len(calls) == 2 and "- orchestrator_spawn_batch(" in calls[1]["message"]
    assert decoded.tool_calls[0]["function"]["name"] == "orchestrator_spawn_batch"


def test_what_the_reply_denies_counts_too(monkeypatch: pytest.MonkeyPatch) -> None:
    _focused_like_the_incident(monkeypatch)
    enc = _enc([SYS, _u("اعمل تقرير عن الموضوع واحفظه في report.md")])
    wide, added = tc.widen_for_repair(enc, "مش متاح لي تصفح الانترنت من هنا. باقي التقرير جاهز.")
    assert set(added) == WEB and set(wide.rendered_tool_names) == CORE | WEB
    assert enc.rendered_tool_names != wide.rendered_tool_names and wide.declared_tools == enc.declared_tools
    assert tc.widen_for_repair(enc, "التقرير عن الانترنت جاهز ومفيد.")[1] == ()  # mentioned, not denied


def test_nothing_relevant_hidden_means_the_same_repair_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    _focused_like_the_incident(monkeypatch)
    enc = _enc([SYS, _u("عدل README.md")])
    assert tc.widen_for_repair(enc, "مش قادر اعدل ملف README.md") == (enc, ())
    monkeypatch.setenv("CAPRIOLE_TOOL_ROUTER_ENABLED", "0")
    enc = _enc(H91)
    assert tc.widen_for_repair(enc, SEQ91) == (enc, ())


def test_second_refusal_keeps_the_work_without_the_false_claim() -> None:
    decoded, calls = _run([SEQ91, "برضه مش قادر أنفذ على جهازك."], H91)
    assert len(calls) == 2 and decoded.kind == "text"  # never a third call
    assert "نتيجة رقم 44" in decoded.content and "stop_reason=unsaved_substantive_reply" in decoded.content
    assert "مفيش اتصال فعلي" not in decoded.content


def test_too_little_time_means_no_rescue_and_the_log_says_why(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("CAPRIOLE_TURN_BUDGET_SEC", "50")  # below the 60 s a repair needs
    with caplog.at_level("WARNING", logger="capriole_proxy"):
        decoded, calls = _run([SEQ91], H91, turn=ch._TurnBudget())
    assert len(calls) == 1 and "repair_skipped_turn_budget" in decoded.content
    line = next(r.getMessage() for r in caplog.records if "WIRE_REPAIR_SKIPPED_BUDGET" in r.getMessage())
    assert "rule=capability_denial" in line and "span=" in line


# ================================================================================ 4b. RESUME-INTENT-INHERIT-01
# Live session ses_d5cdbfe8: a research prompt, cut off twice; the plugin's resume notice was read as an execute request.
RESEARCH = (
    "ابحث بدقة ومن مصادر حية وموثوقة (GitHub, Reddit, Hacker News, Lobsters, توثيق أدوات مفتوحة المصدر) في 3 محاور هندسية:\n"
    "1) مصادر بروكسيات على بورتات غير مقيدة، ومرايا بديلة (Mirrors / Aggregators مثل CDN غير GitHub أو APIs عامة مجانية).\n"
    "2) هل يدعم Plugin SDK تحديث رسالة حالة في مكانها بنفس الـ ID أثناء Retry دون إنشاء رسائل متراكمة؟ اذكر الاسم الدقيق.\n"
    "3) أنماط الحراسة والتعافي الذاتي لأحدث إصدار.\nقدّم النتائج منسّقة كقوائم نقطية واضحة مع الروابط الحقيقية وحداثة المصادر."
)


def _resume(n: int) -> str:
    return SEQ63.replace("1/3", f"{n}/3")


RESUME_EN = (
    "🔄 [Auto-Resume after stream cutoff 2/3]: Your prior partial output was preserved. Continue immediately from the exact "
    "stopping point without repeating or rebuilding earlier text."
)
LONG_REPORT = "\n".join(f"- نتيجة {i}: مصدر رسمي حديث وتفاصيله." for i in range(150)) + "\n- ملفات المشروع: لم يتم تعديل أي ملف."
REPORT_REQUEST = "أنشئ ملف report.md فيه ملخص النتائج"
NOT_CREATED = "جهزت الملخص، لكن لم يتم إنشاء الملف."
NO_REFUSAL = (None, "", "")


def _call(name: str, args: str, output: str, cid: str = "c1") -> List[Dict[str, Any]]:
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]},
            {"role": "tool", "tool_call_id": cid, "name": name, "content": output}]


@pytest.mark.parametrize("text", [
    _resume(1), _resume(2), RESUME_EN, "🔄 استئناف تلقائي بعد الانقطاع (1/3)", "🔄 Partial-cutoff auto-resume (1/3)",
    "[استئناف تلقائي بعد انقطاع البث 3/3]: كمل", "استئناف تلقائي بعد انقطاع البث 2/3: كمل", "Auto-resume after stream cutoff 1/3: go on",
])
def test_resume_notices_are_recognised(text: str) -> None:
    assert tc._is_synthetic_auto_resume(text) and tc._is_synthetic_auto_resume(tc._norm_ar(text))


@pytest.mark.parametrize("text", [
    "كمل", "كمّل من آخر نقطة", "continue", "resume the work on parser.py", "Resume 2/3 of the tasks", "", "استأنف الشغل",
    "استئناف تلقائي مش شغال، صلحه", "auto-resume is broken, fix it", "ليه بتظهر رسالة [استئناف تلقائي بعد انقطاع البث 1/3]؟",
    "[استئناف تلقائي بعد انقطاع البث 1/3] ليه الرسالة دي بتظهر؟",
])
def test_what_people_type_is_not_a_resume_notice(text: str) -> None:
    assert not tc._is_synthetic_auto_resume(text)


@pytest.mark.parametrize("notices", [[_resume(2)], [_resume(1), _resume(2)], [RESUME_EN]])
def test_resumed_research_stays_research(notices: List[str]) -> None:
    msgs = [SYS, _u("4+4=؟"), _a("8"), _u(RESEARCH)]
    for i, notice in enumerate(notices):
        msgs += [_a(f"الجزء رقم {i} من التقرير"), _u(notice)]
    assert tc.classify_turn_intent(msgs) == "unclear"
    enc = _enc(msgs)
    assert enc.turn_intent == "unclear" and enc.latest_real_user_text == RESEARCH and not enc.parser_first_active
    assert WEB <= set(enc.rendered_tool_names)
    assert tc.detect_false_tool_refusal_detail(enc, LONG_REPORT) == NO_REFUSAL
    wire = enc.message + "".join(str(h.get("content")) for h in enc.history)
    assert notices[-1][3:40] in wire  # the model still sees where to go on
    decoded, calls = _run([LONG_REPORT], msgs)
    assert len(calls) == 1 and decoded.content == LONG_REPORT  # no repair, no footer


def test_honest_nothing_was_edited_in_a_first_research_turn_is_no_refusal() -> None:
    enc = _enc([SYS, _u(RESEARCH)])
    assert tc.detect_false_tool_refusal_detail(enc, LONG_REPORT) == NO_REFUSAL


def test_resumed_question_stays_a_question() -> None:
    msgs = [SYS, _u("ما هو الفرق بين SOCKS5 و HTTP CONNECT؟"), _a("الفرق الأساسي"), _u(_resume(1))]
    assert tc.classify_turn_intent(msgs) == "question" and _enc(msgs).turn_intent == "question"
    assert tc.detect_false_tool_refusal_detail(_enc(msgs), "الشرح كامل، ولم يتم تعديل أي ملف.") == NO_REFUSAL


def test_resumed_file_request_still_executes_and_still_catches_the_refusal() -> None:
    msgs = [SYS, _u(REPORT_REQUEST), _a("هبدأ بالملخص"), _u(_resume(1))]
    assert tc.classify_turn_intent(msgs) == "execute"
    enc = _enc(msgs)
    assert enc.latest_real_user_text == REPORT_REQUEST
    assert tc.detect_false_tool_refusal_detail(enc, NOT_CREATED)[1] == "unexecuted_action"
    _decoded, calls = _run([NOT_CREATED, PATCH], msgs)
    assert len(calls) == 2 and "report.md" in calls[1]["message"]  # the repair is pinned to the request, not the notice


def test_a_lone_resume_notice_asks_for_nothing() -> None:
    msgs = [SYS, _u(_resume(1))]
    enc = _enc(msgs)
    assert tc.classify_turn_intent(msgs) == enc.turn_intent == "unclear" and enc.latest_real_user_text == ""
    assert "كمّل فوراً" in enc.message and enc.rendered_tool_names
    assert tc.detect_false_tool_refusal_detail(enc, NOT_CREATED) == NO_REFUSAL


def test_a_person_typing_continue_after_a_notice_is_the_latest_request() -> None:
    msgs = [SYS, _u(RESEARCH), _a("جزء"), _u(_resume(1)), _a("جزء تاني"), _u("كمل")]
    enc = _enc(msgs)
    assert enc.latest_real_user_text == "كمل" and enc.turn_intent == tc.classify_turn_intent([_u("كمل")]) == "execute"
    assert WEB <= set(enc.rendered_tool_names)


def test_tools_that_ran_before_the_cutoff_stay_counted() -> None:
    done = _call("glob", '{"pattern": "*"}', "README.md") + _call("patch", '{"patchText": "x"}', "Done", "c2")
    msgs = [SYS, _u(REPORT_REQUEST), *done, _a("الملف اتعمل، والملخص"), _u(_resume(1))]
    assert tc.analyze_turn_ledger(msgs) == (1, 1, 0, False) == tc.analyze_turn_ledger(msgs[:-2])
    assert tc.extract_turn_tool_history(msgs) == tc.extract_turn_tool_history(msgs[:-2])
    final = "الملف report.md جاهز وفيه ملخص النتائج كله."
    decoded, calls = _run([final], msgs)
    assert len(calls) == 1 and decoded.content == final  # not asked to create it a second time
    assert tc.analyze_turn_ledger(msgs + [_u("طيب صلح العنوان")]) == (0, 0, 0, False)  # a new request starts from zero


def test_focus_called_with_the_notice_itself_uses_the_request_behind_it() -> None:
    msgs = [SYS, _u(RESEARCH), _a("جزء"), _u(_resume(1))]
    sel = tc.select_focused_tools(T37, msgs, last_user_txt=_resume(1), turn_intent="unclear")
    assert WEB <= {t["function"]["name"] for t in sel}


@pytest.mark.parametrize("text", [
    "بورتات غير مقيدة", "مرايا بديلة مثل CDN غير GitHub", "تحديث الحالة دون إنشاء رسائل", "ايه أحدث إصدار", "حلول غير رسمية",
])
def test_wording_that_asks_for_no_change(text: str) -> None:
    assert not tc._asks_to_create_or_modify(tc._norm_ar(text))


@pytest.mark.parametrize("text", [
    "غير لون الزرار", "غيّر مسار الملف", "وغير محتوى الصفحة", "أنشئ ملف جديد", "عدل الكود بدون حذف التعليقات", "حدث الفهرس",
    "غير الاسم", "create report.md", "غير موديل الترجمة", "افتح الملف وغير العنوان",
])
def test_real_change_requests_still_count(text: str) -> None:
    assert tc._asks_to_create_or_modify(tc._norm_ar(text))


# ================================================================================ 5. source scoring
def _src(sid: str, scheme: str = "http", **kw: Any) -> Dict[str, Any]:
    return {"id": sid, "url": f"feed:{sid}", "parser": "raw_lines", "scheme": scheme, "weight": 1.0, **kw}


def _urls(feed: str, n: int, scheme: str = "http") -> List[str]:
    return [f"{scheme}://{feed}-{i}.invalid:8080" for i in range(n)]


def _round(feeds: Dict[str, Tuple[int, int, int]], now: float) -> None:
    """One recorded refresh: {feed: (dead, probed, hits)}."""
    owners: Dict[str, Tuple[str, ...]] = {}
    dead: Set[str] = set()
    probed: Set[str] = set()
    hits: Dict[str, float] = {}
    for feed, (d, p, h) in feeds.items():
        urls = _urls(feed, d + p)
        owners.update({u: (feed,) for u in urls})
        dead.update(urls[:d])
        probed.update(urls[d:])
        hits.update({u: 1500.0 for u in urls[d:d + h]})
    assert pr.record_source_round(owners, probed, dead, hits, now=now)


def test_a_productive_feed_overtakes_and_a_dead_one_sinks() -> None:
    now = time.time()
    good, dead = _src("good"), _src("dead")
    assert pr.source_score(good, now) == pr.source_score(dead, now) == 1.0
    for i in range(12):
        _round({"good": (10, 20, 1), "dead": (30, 0, 0)}, now + i)
    assert pr.source_score(good, now + 12) > 3 * pr.source_score(dead, now + 12)
    merged = pr._scored_merge([(dead, _urls("dead", 60)), (good, _urls("good", 60))], now + 12)
    assert sum("good" in u for u in merged[:40]) > 30 and len(merged) == 120


def test_back_off_is_gradual_and_a_hit_or_time_restores() -> None:
    now = time.time()
    feed = _src("slow")
    levels = []
    for i in range(16):
        _round({"slow": (20, 20, 0), "other": (0, 10, 1)}, now + i)
        levels.append(pr._SCORES["slow"]["level"])
    assert levels[6] == 0 and levels[7] == 1 and levels[-1] == 2  # 8 rounds and 300 checks per step
    low = pr.source_score(feed, now + 16)
    assert 0.1 <= low < 0.5
    assert pr._fade(pr._SCORES["slow"], now + 16 + 6 * 3600)[1] == 1  # one level back after six hours
    assert pr.source_score(feed, now + 5 * 86400) > low
    _round({"slow": (20, 20, 1)}, now + 17)
    assert pr._SCORES["slow"]["level"] == 0 and pr.source_score(feed, now + 17) > low


def test_old_results_fade() -> None:
    now = time.time()
    for i in range(10):
        _round({"star": (0, 20, 2)}, now + i)
    star = _src("star")
    fresh = pr.source_score(star, now + 10)
    assert fresh == pr.SCORE_MAX and pr.source_score(star, now + 40 * 86400) < 2.0


def test_a_round_without_any_hit_blames_no_feed() -> None:
    now = time.time()
    for i in range(20):
        _round({"a": (20, 20, 0), "b": (20, 20, 0)}, now + i)
    e = pr._SCORES["a"]
    assert e["zero_streak"] == e["level"] == 0 and e["w_checked"] == 0 and e["rounds"] == 20 and e["tcp_dead"] == 400


def test_a_feed_with_only_dead_hosts_is_seen_although_nothing_was_probed() -> None:
    _round({"dead": (40, 0, 0), "ok": (0, 5, 1)}, time.time())
    assert pr._SCORES["dead"]["probed"] == 0 and pr._SCORES["dead"]["checked"] == 40
    assert pr.source_score(_src("dead")) < 0.6


def test_little_known_feeds_get_a_share_of_the_first_places() -> None:
    now = time.time()
    for i in range(10):
        _round({"known": (0, 20, 2)}, now + i)
    merged = pr._scored_merge([(_src("known"), _urls("known", 200)), (_src("newbie", demoted=True), _urls("newbie", 60))], now + 10)
    assert sum("newbie" in u for u in merged[:40]) >= 10
    assert len(merged) == len(set(merged)) == 260


def test_selection_prefers_the_score_and_demoted_feeds_can_earn_their_way_up(monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time()
    for i in range(12):
        _round({"mirror": (0, 20, 2), "plain": (40, 0, 0)}, now + i)
    feeds = [_src("plain"), _src("mirror", demoted=True)]

    def wins() -> int:
        return sum(pr._select_yaml_sources(feeds, 1)[0]["id"] == "mirror" for _ in range(200))

    assert wins() == 0  # gate closed: a demoted mirror only fills left-over slots
    monkeypatch.setenv("PROXY_DYNAMIC_SCORING_ENABLED", "1")
    assert wins() > 140


_FORBIDDEN = (re.compile(r"://"), re.compile(r"@"), re.compile(r"\d{1,3}(?:[._-]\d{1,3}){3}"), re.compile(r"invalid|:8080"))


def test_the_file_holds_ids_and_numbers_only(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    address = ".".join(str(n) for n in (45, 9, 8, 7))
    bad_ids = ("://".join(("http", "@".join(("user:pw", f"{address}:8080")))), f"feed_{address}", "proxy feed", "")
    owners = {u: (sid,) for sid, u in zip(("good", *bad_ids), _urls("x", 5))}
    assert pr.record_source_round(owners, set(owners), set(), {next(iter(owners)): 900.0})
    text = path.read_text(encoding="utf-8")
    assert not [p.pattern for p in _FORBIDDEN if p.search(text)] and "user" not in text and "pw" not in text
    data = json.loads(text)
    assert set(data) == {"v", "saved_at", "sources"} and len(data["sources"]) == 5
    for sid, row in data["sources"].items():
        assert sid == "good" or re.fullmatch(r"h_[0-9a-f]{12}", sid)
        assert all(isinstance(v, (int, float)) for k, v in row.items() if k != "ms_recent")
        assert all(isinstance(v, int) for v in row["ms_recent"])
    assert data["sources"]["good"]["ms_median"] == data["sources"]["good"]["ms_mean"] == 900


def test_scores_survive_a_restart_and_writes_are_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "scores.json"
    now = time.time()
    _round({"good": (0, 20, 2)}, now)
    before, score = path.read_bytes(), pr.source_score(_src("good"), now)
    pr.reset_source_scores()
    assert pr.source_score(_src("good"), now) == pytest.approx(score, rel=1e-3)

    def broken(*_a: Any) -> None:
        raise PermissionError("locked")

    with monkeypatch.context() as m:
        m.setattr(pr.os, "replace", broken)
        owners = {u: ("good",) for u in _urls("good", 5)}
        assert pr.record_source_round(owners, set(owners), set(), {}, now=now + 1) is False
    assert path.read_bytes() == before and not list(tmp_path.glob("*.tmp"))
    threads = [threading.Thread(target=_round, args=({f"f{i}": (0, 5, 1)}, now + 2)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert {f"f{i}" for i in range(8)} <= set(json.loads(path.read_text(encoding="utf-8"))["sources"])


@pytest.mark.parametrize("content", ["", "{oops", "[]", '{"sources": {"good": {"hits": -4}, "b": 7, "http://x": {}}}'])
def test_a_damaged_scores_file_is_a_fresh_start(content: str, tmp_path: Path) -> None:
    (tmp_path / "scores.json").write_text(content, encoding="utf-8")
    assert pr.source_score(_src("good")) == 1.0 and pr._SCORES == {}
    _round({"good": (0, 5, 1)}, time.time())
    assert set(json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))["sources"]) == {"good"}


# ---- the whole refresh, with two feeds and the owner's own file
class _Resp:
    status_code = 200

    def __init__(self, payload: Any = None, text: str = "") -> None:
        self.payload, self.text = payload, text

    def json(self) -> Any:
        return self.payload

    def raise_for_status(self) -> None:
        return None


@pytest.fixture
def refresh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """run(live) does one refresh over tier1_alpha (120 http entries) and beta (120 socks5h); returns what was probed."""
    own = tmp_path / "custom.txt"
    own.write_text("http://owner-0.invalid:8080\n", encoding="utf-8")
    pages = {"feed:tier1_alpha": "\n".join(_urls("alpha", 60)), "feed:beta": "\n".join(_urls("beta", 60, "socks5h"))}
    monkeypatch.setattr(pr, "CUSTOM_PROXY_FILES", (own,))
    monkeypatch.setattr(pr, "_load_02_helpers", lambda: ([], None))
    monkeypatch.setattr(pr, "EXTRA_DRIVE_SOURCE", {"name": "Drive", "url": "", "type": "pipe"})
    monkeypatch.setattr(pr, "_ready_tier1_sources", lambda: [_src("tier1_alpha", ordered=True)])
    monkeypatch.setattr(pr, "_select_curated_sources", lambda: [])
    monkeypatch.setattr(pr, "_yaml_sources_without_tier1", lambda: [_src("beta", "socks5h", ordered=True)])
    monkeypatch.setattr(pr, "_SOURCE_STATE", {})
    monkeypatch.setattr(pr.cffi_requests, "get", lambda url, **_k: _Resp(text=pages[url]))
    monkeypatch.setattr(pr.httpx, "get", lambda *_a, **_k: _Resp({"health": {"pool_size": 5, "healthy_count": 5}}))
    monkeypatch.setattr(pr.httpx, "post", lambda *_a, **_k: _Resp({"pool_size": 6, "newly_added": 1}))

    def run(live: str, **kw: Any) -> List[str]:
        probed: List[str] = []
        pr.reset_scan_state()
        monkeypatch.setattr(pr, "_probe_capriole_proxy", lambda u, _t=5.0: (
            probed.append(u), {"url": u, "ms": 800.0} if live and live in u else None)[1])
        pr.refresh_gateway_proxies(target_hits=500, budget_sec=10.0, **kw)
        return probed

    return run


def test_a_refresh_credits_the_right_feed_and_the_next_one_ranks_it_higher(refresh, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PROXY_DYNAMIC_SCORING_ENABLED", "1")
    assert pr.source_score(_src("tier1_alpha")) > pr.source_score(_src("beta"))
    refresh("beta")
    sources = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))["sources"]
    assert set(sources) == {"tier1_alpha", "beta"}  # the owner's file is not a feed
    assert (sources["beta"]["hits"], sources["beta"]["probed"]) == (60, 60)
    assert (sources["tier1_alpha"]["hits"], sources["tier1_alpha"]["zero_streak"]) == (0, 1)
    assert pr.source_score(_src("beta")) > pr.source_score(_src("tier1_alpha"))
    first = pr.collect_candidates()
    assert first[0].startswith("http://owner-0") and "beta" in first[1]
    assert not [p.pattern for p in _FORBIDDEN if p.search((tmp_path / "scores.json").read_text(encoding="utf-8"))]
    refresh("beta", background=True, wave_size=40)
    assert json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))["sources"]["beta"]["rounds"] == 2


def test_a_round_during_a_local_outage_is_not_recorded(refresh, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PROXY_DYNAMIC_SCORING_ENABLED", "1")
    down = iter([False])
    monkeypatch.setattr(pr.network_state, "is_blip_active", lambda: next(down, True))
    refresh("beta")
    assert not (tmp_path / "scores.json").exists()
    assert callable(pr.record_source_round)


def test_guard_the_closed_gate_keeps_the_layer_order_and_writes_nothing(refresh, tmp_path: Path) -> None:
    first = pr.collect_candidates()
    assert "owner" in first[0] and all("alpha" in u for u in first[1:61]) and all("beta" in u for u in first[61:])
    refresh("beta")
    assert not (tmp_path / "scores.json").exists() and pr.collect_candidates() == first


def test_the_launcher_turns_scoring_on() -> None:
    before = dict(os.environ)
    try:
        loader = importlib.machinery.SourceFileLoader("run_8030_phase9", str(ROOT / "run_8030.pyw"))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(mod)
        assert "PROXY_DYNAMIC_SCORING_ENABLED=1" in mod.apply_env().split()
    finally:
        os.environ.clear()
        os.environ.update(before)

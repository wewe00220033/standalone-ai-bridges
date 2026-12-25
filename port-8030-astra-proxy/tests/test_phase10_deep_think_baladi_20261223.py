"""Offline tests (2026-12-23) for DEEP-THINK-BALADI-RESILIENCE-01 and T-103.

The incident: OpenCode sessions ses_d5cb14e3 / ses_d5ca817a. A long research prompt in Egyptian Arabic that forbids every
file change was read as an execute request, and it ended four times in 504 turn_budget_exhausted: the first attempt was
killed at 180 s while the model was still thinking, and the second one had 35 s left.
No network, no live gateway, no real proxy address (test-only .invalid hosts).
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
import logging
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auth_registry import GUEST_APP_HEADERS, AuthContext  # noqa: E402
import capriole_wire as cw  # noqa: E402
import custom_handler as ch  # noqa: E402
import tool_codec as tc  # noqa: E402
import turn_status  # noqa: E402

# The owner's prompt, word for word, from opencode.db (ses_d5cb14e3affdfy0XN9Mdj5wYGz).
ZIZO = (
    "بص يا معلم عايزك تعملي بحث شامل ومفصّل أوي من مصادر حية على النت (GitHub وReddit وHacker News) عن أفضل طرق مجانية "
    "نشغل بيها بروكسيات SOCKS5 على ويندوز ببورتات غير مقيدة ومرايا غير GitHub، من غير ما تعدّل ولا تنشئ أي ملفات عندي على "
    "الجهاز خالص.\nاكتبلي تقرير طويل ومفصّل بالبلدي وبكل التفاصيل والروابط، وفي آخر التقرير اكتبلي سطر صريح إن «لم يتم تعديل "
    "أي ملف»."
)
REPORT = (
    "## تقرير البروكسيات\n\n" + "\n".join(f"- نتيجة {i}: مصدر حي بتفاصيله ورابطه." for i in range(120))
    + "\n\nلم يتم تعديل أي ملف."
)
RESTART = "The server restarted while you were working. Continue from where you left off without repeating completed work."
# The four texts capriole-guard and deepai-action-guard send, as stored in opencode.db.
CONTINUE_NOTICES = [
    "[متابعة تلقائية 1/25 — نفّذ الأدوات فوراً وبصمت وبالمصري فقط]: توقفك برسالة نصية بدون استدعاء أداة يوقف OpenCode تلقائياً. "
    "نفّذ استدعاءات الأدوات المطلوبة (`read` / `glob` / `grep` / `shell`) الآن فوراً بدون نص تمهيدي إنجليزي.",
    "[متابعة تلقائية 2/25]: نفّذ استدعاء الأداة المطلوب فوراً في كتل ```tool_call بدون وعود نصية متوقفة.",
    "[متابعة تلقائية 1/20]: ردك انقطع أو لم يكتمل كل المطلوب. كمّل فوراً من نقطة التوقف بالظبط دون إعادة ما سبق حتى تنتهي 100% من "
    "كل البنود وبالمصري الواضح.",
    "[متابعة تلقائية 1/35 — نفّذ الأدوات فوراً وبصمت وبالمصري فقط]: توقفك برسالة نصية",
    "[AUTO-CONTINUE 1/5 — NO EMPTY PROMISES]: You just ended your turn with a status/promise message and ZERO tool calls.",
    "[AUTO-CONTINUE 2/5]: Do not pause on an empty promise. Invoke your concrete tool_call(s) immediately now.",
]
WEB = {"webfetch", "websearch"}
SID = "ses_d5cb14e3affdfy0XN9Mdj5wYGz"
NO_REFUSAL = (None, "", "")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith(("CAPRIOLE_", "PROXY_", "PROXYWHIRL_")):
            monkeypatch.delenv(name)


def _tool(name: str) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": "", "parameters": {"type": "object", "properties": {}}}}


TOOLS = [_tool(n) for n in (
    "read", "glob", "grep", "shell", "patch", "write", "edit", "todowrite", "webfetch", "websearch", "skill", "subagent", "question",
    "orchestrator_spawn", "orchestrator_models", "doko_img_run", "zizo-hub_list_tasks", "zizo-hub_add_task",
)]
SYS = {"role": "system", "content": "Working directory: D:\\ws"}


def _u(text: str) -> Dict[str, Any]:
    return {"role": "user", "content": text}


def _a(text: str) -> Dict[str, Any]:
    return {"role": "assistant", "content": text}


def _enc(messages: List[Dict[str, Any]]) -> tc.EncodedRequest:
    return tc.encode_request(messages, tools=TOOLS, tool_choice="auto")


def _intent(text: str) -> str:
    return tc.classify_turn_intent([_u(text)])


def _asks(text: str) -> bool:
    return tc._asks_to_create_or_modify(tc._norm_ar(text))


def _run(replies: List[str], messages: List[Dict[str, Any]]) -> Any:
    calls: List[str] = []

    async def wire(*, message: str, **_kw: Any) -> str:
        calls.append(message)
        return replies[len(calls) - 1]

    async def go() -> Any:
        return await ch.CaprioleGuestLLM(wire_caller=wire)._execute_with_single_repair(
            upstream_model="m", encoded=_enc(messages), auth_mode="guest", auth_params={})

    return asyncio.run(go())[0], calls


# ================================================================================ 1. "research, change nothing" in Egyptian
def test_the_owners_prompt_is_a_question_and_asks_for_no_change() -> None:
    assert _intent(ZIZO) == "question"
    assert _asks(ZIZO) is False
    assert tc._is_read_only_request(tc._norm_ar(ZIZO)) and tc._user_forbids_modification(tc._norm_ar(ZIZO))


def test_the_owners_prompt_forces_no_tool_call_and_keeps_the_web_tools() -> None:
    enc = _enc([SYS, _u(ZIZO)])
    assert enc.turn_intent == "question" and not enc.parser_first_active
    assert WEB <= set(enc.rendered_tool_names)
    env = enc.message[enc.message.index("[CURRENT EXECUTION ENVIRONMENT]"):]
    for push in ("Do NOT open an actionable turn", "[IDE PARSER TURN", "directly via ```tool_call now", "directly now",
                 "do NOT call tools speculatively"):
        assert push not in env, push
    assert "ruled out creating or changing any file" in env and "search and web tools above stay available" in env


@pytest.mark.parametrize("before", [[], [_a("تمام، ببحث")]])
def test_the_owners_report_is_delivered_as_it_is(before: List[Dict[str, Any]], caplog: pytest.LogCaptureFixture) -> None:
    msgs = [SYS, _u("1+1=؟"), _a("2"), _u(ZIZO)] + before
    assert tc.detect_false_tool_refusal_detail(_enc(msgs), REPORT) == NO_REFUSAL
    with caplog.at_level(logging.WARNING, logger="capriole_proxy"):
        decoded, calls = _run([REPORT], msgs)
    assert len(calls) == 1 and decoded.kind == "text" and decoded.content == REPORT
    assert "WIRE_REPAIR" not in caplog.text and "stop_gate" not in caplog.text


def test_after_a_web_search_the_owner_still_gets_no_push_to_edit() -> None:
    msgs = [SYS, _u(ZIZO), {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "websearch", "arguments": '{"query": "socks5"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "websearch", "content": "result"}]
    enc = _enc(msgs)
    assert enc.turn_observe_count == 1 and WEB <= set(enc.rendered_tool_names)
    assert "Do NOT open an actionable turn" not in enc.message and "create, run, verify, edit" not in enc.message
    _decoded, calls = _run([REPORT], msgs)
    assert len(calls) == 1


@pytest.mark.parametrize("text", [
    "اكتبلي ملخص للموضوع ده", "اكتبيلي ملخص سريع", "اكتبلي تقرير طويل عن الكاش", "قولي النتيجة هنا", "لخصلي المشروع في نقاط",
    "اشرحلي الفرق في جدول", "اعرضلي مقارنة بين الاتنين", "ابعتلي نقاط سريعة", "قدّملي تقرير مفصل", "اعملي بحث عن البروكسيات",
    "اعمللي قائمة بأفضل المكتبات", "جهزلي تقرير هنا", "اكتبلي رد على الايميل ده", "اكتبلي سطر واحد", "اكتبلي أهم الأرقام فقط",
])
def test_a_reply_in_the_chat_is_not_an_execute_request(text: str) -> None:
    assert _intent(text) in ("question", "unclear") and not _asks(text)


@pytest.mark.parametrize("text", [
    "اعملي بحث من غير ما تعدل ولا تنشئ اي ملفات", "اكتبلي تقرير من غير ما تعدل", "ابحثلي عن أحدث إصدار بدون ما تعدل أي حاجة",
    "اعملي مقارنة بدون تعديل او انشاء ملفات", "لا تعدل ولا تنشئ أي حاجة، ابحثلي عن أحدث إصدار",
    "افحص المشروع وقولي إيه البايظ، بس ما تعدلش حاجة",
    "راجع الكود، ممنوع تعديل أو إنشاء أي ملف",
])
def test_a_ban_on_every_change_makes_the_turn_a_question(text: str) -> None:
    assert _intent(text) == "question" and not _asks(text)


@pytest.mark.parametrize("text", [
    "اكتبلي ملف report.md", "اكتبلي ملف app.py", "اعملي تقرير واحفظه في ملف out.md", "اكتبلي تقرير في ملف out.md",
    "احفظ التقرير في مجلد docs", "اكتبلي التقرير وحطه في out.md", "اكتبلي تقرير كملف markdown", "اكتبلي قائمة المهام في TASKS.md",
    "اكتبلي سطر في main.py", "اكتبلي كود يحسب المجموع", "اكتب لي ملخص في ملف out.md",
    "نفّذ التعديل في app.py ولا تعدّل أي ملف تاني", "نفّذ المسار الأول في tool_codec.py ولا تعدّل ملفات خارج النطاق",
    "نفّذ التعديل في الهاندلر ولا تعدّل أي ملف تاني", "صلح الباج في الهاندلر من غير ما تعدّل أي ملف تاني",
    "عدّل app.py من غير ما تعدّل غيره", "نفذ الخطة من غير ما تعدل config.yaml", "حدّث الفهرس ولا تنشئ أي ملفات جديدة",
    "اكتبلي ملف report.md من غير ما تعدل أي ملفات", "نفذ المهمة، ممنوع تعدل أي ملف بنفسك، فوض عامل عبر orchestrator_spawn",
])
def test_real_file_work_and_scoped_bans_still_execute(text: str) -> None:
    assert _intent(text) == "execute" and _asks(text)


def test_run_a_review_but_change_nothing() -> None:
    """A question for the stop gate, but "I did not read / run it" is still a refusal."""
    for text in ("نفذ مراجعة a.py ولا تعدل أي ملف", "نفذ البحث على النت. من غير ما تعدل ولا تنشئ أي ملفات"):
        enc = _enc([SYS, _u(text)])
        assert enc.turn_intent == "question"
        assert tc.detect_false_tool_refusal_detail(enc, "التقرير جاهز، ولم يتم تعديل أي ملف.") == NO_REFUSAL
        assert tc.detect_false_tool_refusal_detail(enc, "لم يتم قراءة الملف.")[1] == "unexecuted_action"


def test_a_new_named_file_still_counts_as_a_change_request() -> None:
    assert _asks("اعملي ملف report.md") and not tc._is_read_only_request(tc._norm_ar("اعملي ملف report.md من غير ما تعدل أي ملفات"))


def test_a_promise_instead_of_the_requested_file_is_still_repaired() -> None:
    msgs = [SYS, _u("اكتبلي تقرير في ملف out.md")]
    decoded, calls = _run(["التقرير جاهز وفيه كل النقاط.", '```tool_call\n{"name": "patch", "arguments": {}}\n```'], msgs)
    assert len(calls) == 2 and decoded.kind == "tool_call"


def test_a_long_brief_with_a_ban_on_one_file_keeps_its_execute_intent() -> None:
    brief = "نفّذ المرحلة الأولى فقط وشغّل الاختبارات. ممنوع لمس `PLAN.md`. " + "تفاصيل الخطوات موجودة في الخطة. " * 60
    assert _intent(brief) == "execute"


def test_quoted_bans_are_not_the_users_ban() -> None:
    assert _intent('نفذ التعديل واكتب في الملف "من غير ما تعدل أي ملفات"') == "execute"


# ================================================================================ 2. T-103: notices nobody typed
@pytest.mark.parametrize("text", [RESTART, RESTART.rstrip("."), *CONTINUE_NOTICES])
def test_automatic_notices_are_recognised(text: str) -> None:
    assert tc._is_synthetic_auto_resume(text) and tc._is_synthetic_auto_resume(tc._norm_ar(text))


@pytest.mark.parametrize("text", [
    "كمل", "continue", "resume the work", "The server restarted, why?", "متابعة تلقائية مش شغالة؟", "متابعة تلقائية مش شغالة، صلحها",
    "The server restarted while you were working?", RESTART + " And fix the title in app.py", "The server restarted, continue",
    "ليه بتظهرلي [متابعة تلقائية 1/25]: كل شوية؟", CONTINUE_NOTICES[1] + " إيه الرسالة دي؟", "[متابعة تلقائية] وقفها خالص",
    "[متابعة تلقائية 1/25] الرسالة دي بتظهر كتير", "auto-continue is broken, fix it", "Continue from where you left off",
    "[متابعة اللوب 1/25]: لسه في 3 مهام آلية مفتوحة في `TASKS.md`. كمّل فوراً بالمهمة التالية: «T4»",
])
def test_what_people_type_is_not_a_notice(text: str) -> None:
    assert not tc._is_synthetic_auto_resume(text)


@pytest.mark.parametrize("notice", [RESTART, *CONTINUE_NOTICES])
def test_a_notice_inherits_the_request_its_intent_and_its_tools(notice: str) -> None:
    msgs = [SYS, _u(ZIZO), _a("الجزء الأول"), _u(notice)]
    enc = _enc(msgs)
    assert enc.turn_intent == tc.classify_turn_intent(msgs) == "question" and enc.latest_real_user_text == ZIZO
    assert WEB <= set(enc.rendered_tool_names) and notice[1:30] in enc.message
    _decoded, calls = _run([REPORT], msgs)
    assert len(calls) == 1


@pytest.mark.parametrize("notice", [RESTART, CONTINUE_NOTICES[0], CONTINUE_NOTICES[4]])
def test_a_notice_keeps_the_ledger_of_the_turn(notice: str) -> None:
    request = "أنشئ ملف report.md فيه ملخص النتائج"
    done = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "patch", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "patch", "content": "Done"}]
    msgs = [SYS, _u(request), *done, _u(notice)]
    assert tc.analyze_turn_ledger(msgs) == tc.analyze_turn_ledger(msgs[:-1]) == (0, 1, 0, False)
    assert tc.classify_turn_intent(msgs) == "execute"
    final = "الملف report.md جاهز وفيه الملخص."
    decoded, calls = _run([final], msgs)
    assert len(calls) == 1 and decoded.content == final  # not asked to write it again
    assert tc.analyze_turn_ledger([SYS, _u(request), *done, _u("كمل")]) == (0, 0, 0, False)  # a person starts a new count


# ================================================================================ 3. the wire
PROXY = "http://user-x:pass-y@proxy-one.invalid:8080"


class _Gateway:
    base_url = "http://127.0.0.1:1"

    def __init__(self) -> None:
        self.n = 0
        self.reports: List[str] = []

    async def acquire(self, **_kw: Any) -> str:
        self.n += 1
        return PROXY.replace("one", f"n{self.n}")

    async def report(self, **kw: Any) -> None:
        self.reports.append(str(kw["reason"]))


class _FastClock:
    """time, with monotonic() running `scale` times faster than the real one."""

    def __init__(self, scale: float) -> None:
        self._scale, self._t0 = scale, time.monotonic()

    def monotonic(self) -> float:
        return self._t0 + (time.monotonic() - self._t0) * self._scale

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _production_env(monkeypatch: pytest.MonkeyPatch) -> Dict[str, str]:
    env = _launcher().FIXED_ENV
    for name in ("CAPRIOLE_IDLE_TIMEOUT_SEC", "CAPRIOLE_FIRST_TEXT_TIMEOUT_SEC", "CAPRIOLE_TURN_BUDGET_SEC"):
        monkeypatch.setenv(name, env[name])
    return env


def _call(gw: _Gateway, **kw: Any) -> str:
    return asyncio.run(cw.call_capriole_guest_text(
        model_key="m", message="x", history=[], auth_ctx=AuthContext(mode="guest", headers=dict(GUEST_APP_HEADERS), cookies={}, requires_proxy=True),
        gateway=gw, stream_url="http://127.0.0.1:1/x", enable_auto_refresh=False, **kw))


def _streams(monkeypatch: pytest.MonkeyPatch, *scripts: Callable[[Any, threading.Event, Callable[[float], bool]], None], scale: float = 1.0) -> List[int]:
    """Attempt n runs scripts[n](put, cancel, wait); wait(virtual seconds) is False once the attempt is over."""
    started: List[int] = []

    def fake(*, out_q: "queue.Queue[Any]", cancel_ev: threading.Event, **_kw: Any) -> None:
        started.append(1)
        script = scripts[min(len(started), len(scripts)) - 1]
        script(out_q.put, cancel_ev, lambda sec: not cancel_ev.wait(sec / scale))

    monkeypatch.setattr(cw, "_sync_stream_once", fake)
    monkeypatch.setattr(cw.random, "uniform", lambda *_a: 0.0)
    if scale != 1.0:
        monkeypatch.setattr(cw, "time", _FastClock(scale))
    return started


def _thinks_forever(put: Any, _cancel: Any, wait: Any) -> None:
    put(("http_200", None))
    put(("signal", None))  # ": open"
    while wait(15.0):
        put(("signal", None))  # ": heartbeat"


def _answers_after(seconds: float) -> Callable[..., None]:
    def script(put: Any, _cancel: Any, wait: Any) -> None:
        put(("http_200", None))
        for _ in range(int(seconds // 15)):
            put(("signal", None))
            if not wait(15.0):
                return
        put(("text", "الرد كامل"))
        put(("done", None))
    return script


def _goes_silent(put: Any, _cancel: Any, wait: Any) -> None:
    put(("http_200", None))
    put(("signal", None))
    wait(10_000.0)


def test_a_model_that_thinks_for_220_seconds_is_heard(monkeypatch: pytest.MonkeyPatch) -> None:
    _production_env(monkeypatch)
    started = _streams(monkeypatch, _answers_after(220.0), scale=150.0)
    assert _call(_Gateway(), total_timeout_sec=270.0) == "الرد كامل"
    assert len(started) == 1  # the 180 s default used to kill this one


def test_a_silent_proxy_costs_60_seconds_and_the_next_one_answers(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _production_env(monkeypatch)
    started = _streams(monkeypatch, _goes_silent, _answers_after(120.0), scale=150.0)
    with caplog.at_level(logging.WARNING, logger="capriole_proxy.wire"):
        assert _call(_Gateway(), total_timeout_sec=270.0) == "الرد كامل"
    assert len(started) == 2
    m = re.search(r"\[WIRE_ATTEMPT_FAIL\] attempt=1/10 err=stream_idle_timeout elapsed=([\d.]+)s saw_200=1 saw_signal=1 text_chars=0 rem=", caplog.text)
    assert m and 45.0 <= float(m.group(1)) < 65.0


def test_no_hopeless_attempt_after_a_first_text_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    _production_env(monkeypatch)
    started, gw = _streams(monkeypatch, _thinks_forever, scale=60.0), _Gateway()
    with pytest.raises(cw.WireError) as exc:
        _call(gw, total_timeout_sec=270.0)
    err = exc.value
    assert len(started) == gw.n == 1 and gw.reports == ["timeout_first_text"]
    assert (err.status_code, err.error_type, err.retryable) == (504, "first_text_timeout", False)
    assert "No text content within 255s" in err.message and "no new attempt" in err.message


def test_the_old_180_plus_35_seconds_case_stops_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _streams(monkeypatch, _thinks_forever, scale=60.0)
    with pytest.raises(cw.WireError) as exc:
        _call(_Gateway(), total_timeout_sec=215.0)  # module defaults: first text 180 s, so about 35 s would be left
    assert len(started) == 1 and exc.value.error_type == "first_text_timeout" and not exc.value.retryable


def test_a_first_text_timeout_with_enough_time_left_still_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _streams(monkeypatch, _thinks_forever, _answers_after(0.0))
    assert _call(_Gateway(), total_timeout_sec=60.0, first_text_timeout_sec=0.2) == "الرد كامل" and len(started) == 2


def test_guard_short_turns_keep_the_plain_one_second_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _streams(monkeypatch, _thinks_forever, _answers_after(0.0))
    assert _call(_Gateway(), total_timeout_sec=3.0, first_text_timeout_sec=1.8) == "الرد كامل"  # only 1.2 s are left, still tried
    assert len(started) == 2


def test_the_failed_attempt_line_names_no_proxy(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def breaks(put: Any, _cancel: Any, _wait: Any) -> None:
        put(("exc", RuntimeError(f"curl: (56) failure via {PROXY} 10.20.30.40 cookie=abc")))

    _streams(monkeypatch, breaks, _answers_after(0.0))
    with caplog.at_level(logging.DEBUG, logger="capriole_proxy.wire"):
        assert _call(_Gateway(), total_timeout_sec=30.0) == "الرد كامل"
    lines = [r.getMessage() for r in caplog.records if "[WIRE_ATTEMPT_FAIL]" in r.getMessage()]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[WIRE_ATTEMPT_FAIL\] attempt=1/10 err=transport_error elapsed=\d+\.\ds saw_200=0 saw_signal=0 text_chars=0 rem=\d+\.\ds", lines[0])
    for secret in ("invalid", "user-x", "pass-y", "10.20.30.40", "cookie", "://"):
        assert secret not in lines[0]


def test_success_writes_no_failure_line(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _streams(monkeypatch, _answers_after(0.0))
    with caplog.at_level(logging.DEBUG, logger="capriole_proxy.wire"):
        _call(_Gateway(), total_timeout_sec=30.0)
    assert "WIRE_ATTEMPT_FAIL" not in caplog.text


@pytest.mark.parametrize("retryable, want", [(False, "turn_budget_exhausted"), (True, "first_text_timeout")])
def test_giving_up_reaches_opencode_as_the_error_its_retry_guard_caps(monkeypatch: pytest.MonkeyPatch, retryable: bool, want: str) -> None:
    _production_env(monkeypatch)

    async def wire(**_kw: Any) -> str:
        raise cw.WireError(504, "first_text_timeout", "No text content within 255s despite signals", retryable=retryable)

    async def go() -> None:
        llm = ch.CaprioleGuestLLM(wire_caller=wire)
        await llm._execute_with_single_repair(
            upstream_model="m", encoded=_enc([SYS, _u(ZIZO)]), auth_mode="guest", auth_params={}, turn=ch._TurnBudget())

    with pytest.raises(cw.WireError) as exc:
        asyncio.run(go())
    assert exc.value.error_type == want and exc.value.status_code == 504
    if not retryable:
        assert "275s budget" in exc.value.message and "cause first_text_timeout" in exc.value.message


# -------------------------------------------------------------------------------- the response is always closed
class _Resp:
    def __init__(self, chunks: List[Any], status: int = 200, close_fails: bool = False) -> None:
        self.status_code, self._chunks, self._close_fails, self.closed = status, chunks, close_fails, 0

    def iter_content(self, chunk_size: Any = None) -> Any:
        for chunk in self._chunks:
            if isinstance(chunk, Exception):
                raise chunk
            if callable(chunk):
                chunk = chunk()
            yield chunk

    def close(self) -> None:
        self.closed += 1
        if self._close_fails:
            raise RuntimeError("close failed")


def _one_stream(monkeypatch: pytest.MonkeyPatch, resp: _Resp, cancel: Optional[threading.Event] = None) -> List[str]:
    class Session:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> "Session":
            return self

        def __exit__(self, *_a: Any) -> None:
            assert resp.closed == 1  # before the session goes, not after

        def post(self, *_a: Any, **_kw: Any) -> _Resp:
            return resp

    monkeypatch.setattr(cw.cffi_requests, "Session", Session)
    out: "queue.Queue[Any]" = queue.Queue()
    cw._sync_stream_once(
        stream_url="http://127.0.0.1:1/x", proxy_url="", headers={}, cookies={}, model_key="m", message="x", history=[],
        impersonate="chrome131", connect_timeout_sec=1.0, read_timeout_sec=1.0, tls_verify=True, out_q=out,
        cancel_ev=cancel or threading.Event())
    kinds = []
    while not out.empty():
        kinds.append(out.get()[0])
    return kinds


TEXT = b'data: {"type":"text","content":"hi"}\n\n'


@pytest.mark.parametrize("chunks, status, want", [
    ([TEXT, b"data: [DONE]\n\n"], 200, ["http_200", "text", "done"]),
    ([b": heartbeat\n\n", TEXT, b'data: {"type":"end"}\n\n'], 200, ["http_200", "signal", "text", "done"]),
    ([TEXT], 200, ["http_200", "text", "eof"]),
    ([b'data: {"type":"error","code":"x","message":"y"}\n\n'], 200, ["http_200", "sse_error"]),
    ([TEXT, TimeoutError("operation timed out")], 200, ["http_200", "text", "exc"]),
    ([b"busy"], 503, ["http_error"]),
])
@pytest.mark.parametrize("close_fails", [False, True])
def test_the_response_is_closed_on_every_way_out(monkeypatch: pytest.MonkeyPatch, chunks: List[Any], status: int, want: List[str], close_fails: bool) -> None:
    resp = _Resp(chunks, status, close_fails)
    assert _one_stream(monkeypatch, resp) == want and resp.closed == 1


def test_the_response_is_closed_when_the_turn_was_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    cancel = threading.Event()

    def then_cancel() -> bytes:
        cancel.set()
        return TEXT

    resp = _Resp([b": open\n\n", then_cancel, TEXT])
    assert "text" not in _one_stream(monkeypatch, resp, cancel) and resp.closed == 1


# ================================================================================ 4. launcher and module defaults
def _launcher() -> Any:
    loader = importlib.machinery.SourceFileLoader("run_8030_phase10", str(ROOT / "run_8030.pyw"))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(mod)
    return mod


def test_the_launcher_sets_the_long_thinking_limits() -> None:
    before = dict(os.environ)
    try:
        os.environ["CAPRIOLE_IDLE_TIMEOUT_SEC"] = "120"  # an old Windows variable must not win
        mod = _launcher()
        boot = mod.apply_env().split()
        for name, value in (("CAPRIOLE_IDLE_TIMEOUT_SEC", "45"), ("CAPRIOLE_TURN_BUDGET_SEC", "275"), ("CAPRIOLE_FIRST_TEXT_TIMEOUT_SEC", "255")):
            assert mod.FIXED_ENV[name] == os.environ[name] == value and f"{name}={value}" in boot
        turn = ch._TurnBudget()
        assert turn.budget_sec == 275.0 and turn.budget_sec <= 300.0 - 25.0
        assert 255.0 < turn.remaining() <= 270.0  # the first-text limit fires before the turn's own deadline
    finally:
        os.environ.clear()
        os.environ.update(before)


def test_guard_the_module_defaults_did_not_move() -> None:
    assert (cw.DEFAULT_IDLE_TIMEOUT_SEC, cw.DEFAULT_FIRST_TEXT_TIMEOUT_SEC, ch.DEFAULT_TURN_BUDGET_SEC) == (120.0, 180.0, 240.0)
    assert ch._TurnBudget().budget_sec == 240.0


# ================================================================================ 5. turn status (guards: nothing changed there)
def test_guard_the_headers_opencode_267_sends_name_the_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """2.6.7 sends the real id in x-opencode-session-id and a hash in the affinity headers; a child also names its parent."""
    monkeypatch.setenv("CAPRIOLE_TURN_STATUS_ENABLED", "1")
    monkeypatch.setenv("CAPRIOLE_TURN_STATUS_DIR", str(tmp_path))
    affinity = "ses_" + "0f" * 32
    headers = {"x-opencode-session-id": SID, "x-opencode-parent-session-id": "ses_parentparentparent", "x-session-affinity": affinity,
               "x-session-id": affinity, "x-parent-session-id": "ses_parentparentparent", "x-opencode-session": affinity}
    turn_status.begin(headers)
    try:
        turn_status.update("switching", "no_text", attempt=2, max_attempts=2)
        assert [f.name for f in tmp_path.iterdir()] == [f"{SID}.json"]
        assert json.loads((tmp_path / f"{SID}.json").read_text(encoding="utf-8"))["reason"] == "no_text"
    finally:
        turn_status.end()
    assert not list(tmp_path.iterdir())
    assert turn_status.session_id_from_headers({k: v for k, v in headers.items() if k != "x-opencode-session-id"}) == ""

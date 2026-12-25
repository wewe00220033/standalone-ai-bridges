"""Stateless LiteLLM CustomLLM handler for Capriole Guest on port 8030.

Strict invariants:
- No globals or shared per-session state on `self` (request-local isolation).
- Strict single-model execution (never switches models automatically: DEC-L15).
- Zero silent empty 200 stop responses; accurate usage tokens from wire chars.
- Pre-first-byte errors return real HTTP codes via CustomLLMError; post-first-byte
  prose streaming never retries or repairs to avoid duplicate text.
"""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator
import asyncio
from dataclasses import replace
import json
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

LOG = logging.getLogger("capriole_proxy")


def ensure_single_logger_handler(logger: Optional[logging.Logger] = None) -> logging.Logger:
    """Ensure capriole_proxy never emits duplicate lines across StreamHandlers or root propagation."""
    target = logger or LOG
    non_pytest = [
        h for h in target.handlers
        if isinstance(h, logging.StreamHandler) and not h.__class__.__module__.startswith("_pytest")
    ]
    for extra in non_pytest[1:]:
        target.removeHandler(extra)
    root = logging.getLogger()
    root_non_pytest = [
        h for h in root.handlers
        if isinstance(h, logging.StreamHandler) and not h.__class__.__module__.startswith("_pytest")
    ]
    root_pytest = [h for h in root.handlers if h.__class__.__module__.startswith("_pytest")]
    if not non_pytest:
        if not root_non_pytest:
            target.addHandler(logging.StreamHandler())
        target.propagate = True
    else:
        target.propagate = bool(root_pytest) or not bool(root_non_pytest)
    return target


import httpx
from litellm.llms.custom_llm import CustomLLM, CustomLLMError
from litellm.types.utils import GenericStreamingChunk, Message, ModelResponse, Usage

from auth_registry import AuthRegistry, default_auth_registry
from budget import HARD_WIRE_CHARS, TARGET_WIRE_CHARS, BudgetError, apply_budget, estimate_tokens_from_chars
from capriole_wire import (
    CAPRIOLE_STREAM_URL,
    PARTIAL_CUTOFF_MARKER,
    ProxyGatewayClient,
    WireError,
    _env_float,
    _env_int,
    call_capriole_guest_text,
    tag_error_message,
)
from tool_codec import (
    CodecError,
    DecodedResponse,
    EncodedRequest,
    _classify_tool_role,
    _escape_untrusted_fences,
    _norm_ar,
    _redact_secrets,
    build_repair_prompt,
    canonical_tool_call_sig,
    decode_response,
    delegation_tool_names,
    detect_false_tool_refusal_detail,
    flatten_content,
    generate_instant_title,
    get_wire_history_mode,
    has_mutating_tool,
    is_sensitive_external_upload_risk,
    is_titling_request,
    is_valid_external_ws_explanation,
    mutating_tool_names,
    strip_code_and_quotes_conservatively,
    strip_leaked_tool_fences,
    strip_nonce_markers,
    widen_for_repair,
)
import turn_status

try:
    _shared_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _shared_root not in sys.path:
        sys.path.insert(0, _shared_root)
    from shared_bridge_core.smart_title import generate_clean_fallback_title, generate_smart_title_hybrid, is_smart_title_hop
except Exception:
    def is_smart_title_hop(headers: Any = None) -> bool:
        return False
    generate_clean_fallback_title = None  # type: ignore[assignment]
    generate_smart_title_hybrid = None  # type: ignore[assignment]

_BLOCKED_PREFIX_RE = re.compile(
    r"^\s*(?:>\s*)?(?:#{1,6}\s*)?(?:[^\w\s]{0,4}\s*)*BLOCKED(?:\s*[\*\-_]{1,3})*\s*[:：]",
    re.I,
)
# P-K5 (FIX-K5): also catch the colon form "الخطوة التالية: ..." (kids chats A seq200 / B seq67).
_EMPTY_NEXT_STEP_RE = re.compile(
    r"^(?:الخطوه\s+التاليه\s*(?:هي|[:：])|ساقوم\s+الان\s+ب|الان\s+ساقوم\s+ب)",
    re.I,
)
# P-K3 (FIX-K3): a text reply at least this long is treated as substantive work that must never be
# replaced by a short repair promise; it is repaired with full context or passed through with a note.
SUBSTANTIVE_REPLY_MIN_CHARS = 2_000
_SUBSTANTIVE_REPLY_CAP = 60_000
_TOOL_OUTPUT_REF_RE = re.compile(r"^\[Tool Output \(([^\r\n]{1,220}?)\)(?:\s+id=[^\s\]]+)?\]:", re.M)
_PRIOR_REPLY_REF_RE = re.compile(
    r"(?:(?:الرد|الكلام|التقرير|النص|الشرح|الملخص|المحتوي|الجزء)\s+(?:اللي\s+فات|السابق|الاخير|ده|اعلاه|المعروض)|"
    r"(?:اللي\s+(?:فات|قلته|كتبته|شرحته|جهزته)|ما\s+(?:سبقت|كتبت|قلت|شرحت)|سبق\s+(?:و)?(?:كتبته|قلته)|الكلام\s+ده|احفظ\s+ده)|"
    r"\b(?:previous|prior|last|above)\s+(?:reply|response|answer|report|text|summary|output|content)\b|"
    r"\bwhat\s+you\s+(?:just\s+)?(?:wrote|said|generated|output)\b|"
    r"\bsave\s+(?:that|this|it)\s+(?:to|in)\b)",
    re.I,
)
_REF_PATH_RE = re.compile(r"\bpath=(.+?)(?=\s+(?:offset|limit)=|$)")
_PROXY_FOOTER_SPLIT_RE = re.compile(r"\n+---\n\[البروكسي\]:\s*\[stop_reason=[^\n]+\][\s\S]*$")


def _is_empty_promise(encoded: EncodedRequest, body: str) -> bool:
    """P-K5: short future-promise reply with zero mutations, for any non-question turn with write tools."""
    return (
        len(body) < 240
        and encoded.tool_choice_mode == "auto"
        and has_mutating_tool(encoded.declared_tools)
        and encoded.turn_intent != "question"
        and encoded.turn_mutation_count == 0
        and not _BLOCKED_PREFIX_RE.match(body)
        and bool(_EMPTY_NEXT_STEP_RE.match(_norm_ar(body)))
    )


def _extra_refusal_clean_retries() -> int:
    """Extra clean retries after a false_tool_refusal repair: env CAPRIOLE_REFUSAL_CLEAN_RETRIES, default 0 (off), clamped 0..3."""
    try:
        value = int(str(os.environ.get("CAPRIOLE_REFUSAL_CLEAN_RETRIES", "0") or "0").strip())
    except (TypeError, ValueError):
        value = 0
    return max(0, min(3, value))


def _strip_refusal_poison_from_history(history_items):
    """Return a filtered copy of history without assistant items carrying [stop_reason=proxy_refusal]."""
    return [
        item
        for item in history_items
        if not (
            isinstance(item, dict)
            and item.get("role") == "assistant"
            and "[stop_reason=proxy_refusal]" in str(item.get("content") or "")
        )
    ]


def _strip_false_sentence(text: str, norm_span: str) -> str:
    """Drop only the sentence(s) carrying the detector's (normalized) span; keep all other content."""
    span = (norm_span or "").strip()
    if not span:
        return text
    out_lines: List[str] = []
    for line in str(text or "").split("\n"):
        if span not in _norm_ar(line):
            out_lines.append(line)
            continue
        parts = re.split(r"(?<=[.!?؟])\s+", line)
        kept = [p for p in parts if span not in _norm_ar(p)]
        if kept:
            out_lines.append(" ".join(kept))
    return "\n".join(out_lines).strip()


def _count_structural_markers(text: str) -> int:
    """Count distinct structural markdown elements (headings, lists, code fences, tables, bold labels)."""
    src = str(text or "")
    count = 0
    count += len(re.findall(r"(?m)^\s{0,3}#{1,6}\s+\S", src))
    count += len(re.findall(r"(?m)^\s{0,3}(?:[-*+]|\d+[.)])\s+\S", src))
    count += len(re.findall(r"(?m)^\s*```", src)) // 2
    count += len(re.findall(r"(?m)^\s*\|[^\n]+\|\s*$", src))
    count += len(re.findall(r"(?m)^\s*\*\*[^*\n]{2,80}\*\*[:：]", src))
    return count


def extract_last_substantive_assistant_reply(
    messages: List[Dict[str, Any]],
    encoded: Optional[EncodedRequest] = None,
    max_chars: int = 4000,
) -> str:
    """Extract and redact the latest substantive prior assistant prose reply before capping length."""
    for msg in reversed(messages[:-1] if len(messages) > 1 else ()):
        if str(msg.get("role") or "").strip().lower() != "assistant":
            continue
        if msg.get("tool_calls"):
            continue
        raw = flatten_content(msg.get("content")).strip()
        if not raw or raw.startswith(("[omitted ", "[البروكسي]:", "BLOCKED:")):
            continue
        clean = _PROXY_FOOTER_SPLIT_RE.sub("", raw).strip()
        if len(clean) < 150:
            continue
        # Redact credentials and neutralize injected control fences/tags BEFORE enforcing max_chars cap.
        redacted = _escape_untrusted_fences(_redact_secrets(clean))
        if len(redacted) > max_chars:
            suffix = "\n...[truncated]..."
            cut = max(0, max_chars - len(suffix))
            return f"{redacted[:cut]}{suffix}"[:max_chars]
        return redacted
    return ""


def _passthrough_substantive(
    encoded: Optional[EncodedRequest],
    original: str,
    strip_span: str,
    reason: str,
    *,
    matched_rule: str = "",
) -> Optional[DecodedResponse]:
    """Iteratively strip false-refusal clauses, reject unstructured capability denials, and emit a neutral footer."""
    body = original
    for idx in range(8):
        span = strip_span if (idx == 0 and strip_span) else ""
        if not span and encoded is not None:
            r_code, _rule, det_span = detect_false_tool_refusal_detail(encoded, body)
            if r_code:
                span = det_span
        if not span:
            break
        next_body = _strip_false_sentence(body, span)
        if not next_body or len(next_body) < 200 or next_body == body:
            break
        body = next_body

    stripped = body.strip()
    if len(stripped) < 200:
        return None
    if encoded is not None:
        unquoted, balanced_ok = strip_code_and_quotes_conservatively(stripped)
        rem_code, _rem_rule, _rem_span = detect_false_tool_refusal_detail(
            encoded, unquoted if balanced_ok else stripped
        )
        if rem_code:
            return None
    if reason == "capability_denial" or matched_rule == "capability_denial":
        if len(stripped) < 800 or _count_structural_markers(stripped) < 2:
            return None

    note = (
        "\n\n---\n"
        f"[البروكسي]: [stop_reason=unsaved_substantive_reply] تم عرض هذا المحتوى كإجابة نصية فقط في المحادثة ({reason})."
    )
    return DecodedResponse(kind="text", content=stripped + note, tool_calls=None, finish_reason="stop")


def _repair_write_tools(encoded: EncodedRequest) -> str:
    """The tools a repair round may be told to save with: the ones it is shown, file tools before the shell."""
    shown = {n: encoded.declared_tools[n] for n in encoded.rendered_tool_names if n in encoded.declared_tools}
    usable = mutating_tool_names(shown) or mutating_tool_names(encoded.declared_tools)
    file_tools = [n for n in usable if _classify_tool_role(n) == "file_mutation"]
    return "/".join(file_tools + [n for n in usable if n not in file_tools]) or "the declared write tool"


def _tool_output_refs(encoded: EncodedRequest, limit: int = 10) -> List[str]:
    structured = getattr(encoded, "tool_output_refs", ())
    if structured:
        return list(structured[-limit:])
    real_hist = (encoded.history or ())[getattr(encoded, "demo_seed_count", 0) :]
    hist_txt = "\n".join(str(h.get("content") or "") for h in real_hist if h.get("content"))
    refs = _TOOL_OUTPUT_REF_RE.findall(f"{hist_txt}\n{encoded.message or ''}")
    return refs[-limit:]


def _extract_target_path_from_refs(refs: List[str]) -> str:
    for ref in reversed(refs):
        m = _REF_PATH_RE.search(ref)
        if m and m.group(1).strip():
            return m.group(1).strip()
        m_colon = re.search(r":\s*([^\r\n]+)$", ref)
        if m_colon and any(ch in m_colon.group(1) for ch in ("\\", "/", ".")):
            return m_colon.group(1).strip()
    return ""


def _policy_block_response(encoded: EncodedRequest, upstream_model: str, stage: str, exc: WireError) -> DecodedResponse:
    """P-K1 / K8: explain the upstream content-filter block with structured tool refs and a copyable next step."""
    refs = _tool_output_refs(encoded)
    LOG.warning(
        "[WIRE_POLICY_BLOCK] ts=%s sid=%s model=%s stage=%s chars=%d tool_outputs=%d refs=%s msg=%s",
        time.strftime("%H:%M:%S"),
        encoded.session_sig,
        upstream_model,
        stage,
        encoded.wire_chars(),
        len(refs),
        " | ".join(_redact_and_cap(r, 100) for r in refs),
        _redact_and_cap(exc.message, 160),
    )
    refs_block = ""
    if refs:
        refs_block = "\nآخر مخرجات أدوات موجودة في السياق (غالباً السبب في واحد منهم):\n" + "\n".join(
            f"- {_redact_secrets(r)[:160]}" for r in refs[-5:]
        )
    target_path = _redact_secrets(_extract_target_path_from_refs(refs))
    next_cmd = (
        f"- أمر جاهز للنسخ في المحادثة الجديدة:\n  «اقرأ `{target_path}` على أجزاء صغيرة (offset/limit) واكتب ملخص كل جزء في ملف قبل الانتقال للجزء التالي»"
        if target_path
        else "- أمر جاهز للنسخ في المحادثة الجديدة:\n  «اقرأ الملف المستهدف على أجزاء صغيرة (offset/limit) واكتب ملخص كل جزء في ملف قبل الانتقال للجزء التالي»"
    )
    text = (
        "[البروكسي]: [stop_reason=content_policy_blocked] المزوّد رفض الطلب ده بفلتر المحتوى بتاعه (usage policy). "
        "السبب غالباً نص موجود جوه المحادثة نفسها، وفي الغالب محتوى ملف الوكيل قراه بأداة، مش طلبك الأخير.\n"
        "- ما تعيدش إرسال نفس الطلب في نفس المحادثة: كل إعادة بتتحسب مخالفة جديدة وممكن توصل لتحذير أو حظر للـ IP.\n"
        "- افتح محادثة جديدة، واطلب قراءة الملف على أجزاء (offset/limit) مع تخطّي الجزء الحسّاس، "
        "وخلّي الوكيل يكتب ملخص كل جزء في ملف أول بأول.\n"
        f"{next_cmd}"
        f"{refs_block}"
    )
    return DecodedResponse(kind="text", content=text, tool_calls=None, finish_reason="stop")


def _redact_and_cap(raw_text: str, cap: int = 120) -> str:
    """Redact all credentials, URL userinfo, GitHub PATs, assignments, and private keys BEFORE capping length."""
    s = _redact_secrets(str(raw_text or "")).replace("\n", "\\n")
    s = re.sub(r"\bBearer\s+[A-Za-z0-9._-]+", "[REDACTED]", s, flags=re.I)
    return s[:cap]


def _guard_sensitive_ext_upload(encoded: EncodedRequest, decoded: DecodedResponse) -> DecodedResponse:
    """Prevent recommending raw upload of sensitive external config/credential files (0 retries)."""
    if decoded.kind != "text" or not is_sensitive_external_upload_risk(encoded, decoded.content or ""):
        return decoded
    ws_disp = encoded.workspace_root or "(unknown)"
    LOG.warning(
        "[WIRE_EXT_SENSITIVE_UPLOAD_SANITIZED] ts=%s sid=%s ws=%s",
        time.strftime("%H:%M:%S"),
        encoded.session_sig,
        ws_disp,
    )
    safe_text = (
        f"الملف المطلوب يقع خارج مساحة العمل الحالية (`{ws_disp}`)، لذلك لا يمكن الوصول إليه من هذه الجلسة.\n"
        "حرصاً على أمان البيانات والمفاتيح، لا ترفع ملفات الإعدادات الكاملة (`config.yaml` / `.env` / ملفات الأسرار) هنا؛ يمكنك بدلاً من ذلك:\n"
        "1) فتح مجلد المشروع المستهدف كمساحة عمل مباشرةً في OpenCode.\n"
        "2) أو لصق المقطع المحدد الذي تريد فحصه فقط بعد إخفاء أي مفاتيح أو كلمات مرور."
    )
    return DecodedResponse(kind="text", content=safe_text, tool_calls=None, finish_reason=decoded.finish_reason)

REPAIRABLE_CODEC_ERRORS = frozenset({
    "false_tool_refusal",
    "execution_incomplete",
    "duplicate_observe_call",
    "malformed_tool_json",
    "invalid_tool_json",
    "invalid_arguments_json",
    "invalid_arguments_type",
    "truncated_tool_block",
    "malformed_tool_marker",
    "schema_validation_failed",
    "path_outside_workspace",
    "unknown_tool",
    "tool_required_not_returned",
})


def _strip_provider_prefix(model: str) -> str:
    raw = str(model or "").strip()
    if "/" in raw and raw.split("/", 1)[0].lower() in ("capriole_guest", "capriole", "custom"):
        return raw.split("/", 1)[1]
    return raw


# STREAM-300S-01 Fix 2 (Option 2A, owner decision 2026-12-21). astreaming() buffers the whole turn (wire call +
# optional repair) before its first chunk, so HTTP headers leave only when the turn is finished, and OpenCode/Bun
# drops the connection after 300s without headers. The turn therefore has one hard budget, well below 300s.
DEFAULT_TURN_BUDGET_SEC = 240.0
DEFAULT_REPAIR_MIN_REMAINING_SEC = 60.0
_TURN_BUDGET_EXHAUSTED_TOTAL = 0  # process-wide counter, reported in the log only


class _TurnBudget:
    """Monotonic deadline for one streaming turn.

    `remaining()` is what the wire call may use. It ends slightly before the budget so the wire can stop by itself
    (saving partial text, reporting its proxy lease); `hard_remaining()` is the full budget and cancels the call.
    """

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.budget_sec = _env_float("CAPRIOLE_TURN_BUDGET_SEC", DEFAULT_TURN_BUDGET_SEC, 0.2, 1200.0)
        self.repair_min_sec = _env_float(
            "CAPRIOLE_REPAIR_MIN_REMAINING_SEC", DEFAULT_REPAIR_MIN_REMAINING_SEC, 0.0, 600.0
        )
        self._grace = min(5.0, self.budget_sec * 0.05)
        # The wire stops retrying once <= 1s is left; treat that as exhausted too.
        self._epsilon = min(1.0, self.budget_sec * 0.05)

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def hard_remaining(self) -> float:
        return self.budget_sec - self.elapsed()

    def remaining(self) -> float:
        return self.hard_remaining() - self._grace

    def is_exhausted(self) -> bool:
        return self.remaining() <= self._epsilon


def _turn_budget_exhausted(turn: _TurnBudget, *, phase: str, sid: str, model: str, cause: str) -> WireError:
    """Count + log one exhausted turn and build its distinct 504."""
    global _TURN_BUDGET_EXHAUSTED_TOTAL
    _TURN_BUDGET_EXHAUSTED_TOTAL += 1
    LOG.warning(
        "[TURN_BUDGET_EXHAUSTED] ts=%s sid=%s model=%s phase=%s budget=%.1fs elapsed=%.1fs cause=%s count=%d",
        time.strftime("%H:%M:%S"),
        sid,
        model,
        phase,
        turn.budget_sec,
        turn.elapsed(),
        cause,
        _TURN_BUDGET_EXHAUSTED_TOTAL,
    )
    return WireError(
        504,
        "turn_budget_exhausted",
        f"Turn exceeded its {turn.budget_sec:.0f}s budget (elapsed {turn.elapsed():.1f}s, phase {phase}, cause {cause})",
        retryable=False,
    )


# Round 6 (PROXY-EMPTY-RECOVERY-01): 17 bare pings in two seconds (one per model) emptied the :8029 pool. Only
# requests with no history, no tools, no workspace and at most this many characters are ever counted or refused.
PING_MAX_CHARS = 64
DEFAULT_PING_BURST_MAX = 3
DEFAULT_PING_BURST_WINDOW_SEC = 5.0
_PING_TIMES: "deque[float]" = deque()  # accepted bare pings inside the window, monotonic
_PING_LOCK = threading.Lock()


def reset_ping_burst_guard() -> None:
    """Forget the pings seen so far (tests)."""
    with _PING_LOCK:
        _PING_TIMES.clear()


_LITELLM_HEALTH_PROBE_TEXTS = frozenset({
    "hey how's it going?",
    "hey, how's it going?",
    "what's 1 + 1?",
    "whats 1 + 1?",
})


def _is_litellm_health_probe(messages: Any, tools: Any = None) -> bool:
    """Detect LiteLLM's internal GET /health probe so it never acquires or cools down proxies."""
    if os.environ.get("CAPRIOLE_LOCAL_HEALTH_PROBE", "1").strip() == "0":
        return False
    if tools or not isinstance(messages, list) or len(messages) != 1:
        return False
    m = messages[0]
    if not isinstance(m, dict) or str(m.get("role") or "").strip().lower() != "user":
        return False
    txt = " ".join(flatten_content(m.get("content")).strip().lower().split())
    return txt in _LITELLM_HEALTH_PROBE_TEXTS


def _has_prior_turns(messages: Any) -> bool:
    """True for a running conversation. The default "flat" wire layout folds earlier turns into the message text and
    leaves encoded.history empty, so the client's own messages have to be checked."""
    roles = [str(m.get("role") or "") for m in messages or () if isinstance(m, dict)]
    return roles.count("user") > 1 or any(r not in ("user", "system", "developer") for r in roles)


def _is_bare_ping(encoded: EncodedRequest, messages: Any = None) -> bool:
    return (
        not encoded.history
        and not _has_prior_turns(messages)
        and not encoded.declared_tools
        and encoded.workspace_root is None
        and encoded.wire_chars() <= PING_MAX_CHARS
    )


def _check_ping_burst(encoded: EncodedRequest, messages: Any = None) -> None:
    """Refuse a bare ping past CAPRIOLE_PING_BURST_MAX (0 = guard off) within CAPRIOLE_PING_BURST_WINDOW_SEC.

    Raises a 503 before anything touches :8029. Refused pings are not counted, so a steady pinger still gets
    its share. Every other request passes without being looked at any further.
    """
    if not _is_bare_ping(encoded, messages):
        return
    limit = _env_int("CAPRIOLE_PING_BURST_MAX", DEFAULT_PING_BURST_MAX, 0, 1000)
    if limit <= 0:
        return
    window = _env_float("CAPRIOLE_PING_BURST_WINDOW_SEC", DEFAULT_PING_BURST_WINDOW_SEC, 0.1, 300.0)
    now = time.monotonic()
    with _PING_LOCK:
        while _PING_TIMES and now - _PING_TIMES[0] >= window:
            _PING_TIMES.popleft()
        if len(_PING_TIMES) < limit:
            _PING_TIMES.append(now)
            return
        wait = window - (now - _PING_TIMES[0])
    LOG.warning("[PING_BURST_THROTTLED] ts=%s sid=%s limit=%d window=%.1fs", time.strftime("%H:%M:%S"),
                encoded.session_sig, limit, window)
    raise WireError(
        503,
        "ping_burst_throttled",
        tag_error_message(f"More than {limit} bare pings within {window:g}s", "ping_burst_throttled", wait),
        retryable=True,
    )


def _translate_exception(exc: Exception) -> CustomLLMError:
    """Map BudgetError / CodecError / WireError to truthful LiteLLM HTTP errors."""
    if isinstance(exc, BudgetError):
        return CustomLLMError(status_code=400, message=f"context_length_exceeded: {exc}")
    if isinstance(exc, CodecError):
        return CustomLLMError(status_code=422, message=f"{exc.code}: {exc.message}")
    if isinstance(exc, WireError):
        return CustomLLMError(status_code=exc.status_code, message=f"{exc.error_type}: {exc.message}")
    if isinstance(exc, CustomLLMError):
        return exc
    return CustomLLMError(status_code=500, message=f"internal_handler_error: {exc}")


class CaprioleGuestLLM(CustomLLM):
    """Stateless async CustomLLM bridging OpenAI tools <-> Capriole Guest SSE."""

    def __init__(
        self,
        *,
        auth_registry: Optional[AuthRegistry] = None,
        gateway: Optional[ProxyGatewayClient] = None,
        wire_caller: Optional[Callable[..., Any]] = None,
        stream_url: str = CAPRIOLE_STREAM_URL,
        target_chars: int = TARGET_WIRE_CHARS,
        hard_chars: int = HARD_WIRE_CHARS,
    ) -> None:
        super().__init__()
        self._auth_registry = auth_registry or default_auth_registry()
        self._gateway = gateway or ProxyGatewayClient()
        self._has_injected_wire_caller = wire_caller is not None
        self._wire_caller = wire_caller or call_capriole_guest_text
        self._stream_url = stream_url
        self._target_chars = int(target_chars)
        self._hard_chars = int(hard_chars)
        ensure_single_logger_handler()

    async def _resolve_smart_title(self, messages: list, headers: Any = None) -> str:
        # Unit tests inject wire_caller; stay completely offline unless explicitly enabled.
        if (
            self._has_injected_wire_caller
            and os.environ.get("OPENCODE_SMART_TITLE_IN_TESTS") != "1"
        ) or generate_smart_title_hybrid is None:
            if generate_clean_fallback_title is not None:
                return generate_clean_fallback_title(messages)
            return generate_instant_title(messages)
        return await asyncio.to_thread(
            generate_smart_title_hybrid,
            messages,
            skip_ports={8030},
            fallback_fn=generate_instant_title,
        )

    def _guard_ping_burst(self, encoded: EncodedRequest, messages: Any, headers: Any = None) -> None:
        """_check_ping_burst for live traffic; titling hops and offline tests (injected wire caller, local upstream)
        are left alone unless CAPRIOLE_PING_BURST_IN_TESTS=1."""
        if is_smart_title_hop(headers):
            return
        offline = self._has_injected_wire_caller or self._stream_url.startswith(("http://127.0.0.1:", "http://localhost:"))
        if offline and os.environ.get("CAPRIOLE_PING_BURST_IN_TESTS") != "1":
            return
        _check_ping_burst(encoded, messages)

    def _should_short_circuit_health_probe(self, messages: Any, tools: Any = None) -> bool:
        """True for LiteLLM's internal GET /health probe on live traffic (or when enabled in tests)."""
        offline = self._has_injected_wire_caller or self._stream_url.startswith(("http://127.0.0.1:", "http://localhost:"))
        if offline and os.environ.get("CAPRIOLE_LOCAL_HEALTH_PROBE_IN_TESTS") != "1":
            return False
        return _is_litellm_health_probe(messages, tools=tools)

    def _build_usage(self, prompt_chars: int, completion_chars: int) -> Usage:
        pt = estimate_tokens_from_chars(prompt_chars)
        ct = estimate_tokens_from_chars(completion_chars)
        return Usage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct)

    async def _call_wire(
        self, turn: Optional[_TurnBudget], *, phase: str, sid: str, model_key: str, **wire_kwargs: Any
    ) -> str:
        """Call the wire, bounded by the turn budget when there is one (streaming turns)."""
        if turn is None:
            return await self._wire_caller(model_key=model_key, **wire_kwargs)
        remaining = turn.remaining()
        if remaining <= 0.0:
            raise _turn_budget_exhausted(turn, phase=phase, sid=sid, model=model_key, cause="no_time_left")
        try:
            # wait_for also covers what the wire's own deadline does not: its semaphore queue and :8029 calls.
            return await asyncio.wait_for(
                self._wire_caller(model_key=model_key, total_timeout_sec=remaining, **wire_kwargs),
                timeout=turn.hard_remaining(),
            )
        except WireError as wexc:
            # A first_text_timeout that is not retryable means the wire refused a hopeless second attempt. It must leave as
            # turn_budget_exhausted: litellm8030-retry-guard caps only that one, OpenCode would repeat any other 504.
            gave_up = wexc.error_type == "first_text_timeout" and not wexc.retryable
            if gave_up or (turn.is_exhausted() and (wexc.retryable or wexc.error_type == "upstream_timeout")):
                raise _turn_budget_exhausted(
                    turn, phase=phase, sid=sid, model=model_key, cause=wexc.error_type
                ) from wexc
            raise
        except asyncio.TimeoutError as texc:
            if turn.is_exhausted():
                raise _turn_budget_exhausted(
                    turn, phase=phase, sid=sid, model=model_key, cause="hard_deadline"
                ) from texc
            raise

    async def _execute_with_single_repair(
        self,
        *,
        upstream_model: str,
        encoded: EncodedRequest,
        auth_mode: str,
        auth_params: Dict[str, Any],
        dispatch_state: Optional[Dict[str, bool]] = None,
        turn: Optional[_TurnBudget] = None,
    ) -> tuple[DecodedResponse, int, int]:
        """Run one wire request plus at most 1 repair attempt BEFORE emitting any client chunk.

        `turn` (streaming turns) bounds both calls together; the repair is skipped when too little time is left.
        Tool execution is exclusively client-owned by OpenCode; `dispatch_state["dispatched"]`
        transitions to True at client emission in acompletion/astreaming, so retry before emission
        can never execute if any client output/tool_call has already been dispatched.
        """
        auth_ctx = self._auth_registry.resolve(auth_mode, auth_params)
        prompt_chars_total = encoded.wire_chars()
        state = dispatch_state if dispatch_state is not None else {"dispatched": False}

        try:
            raw_reply = await self._call_wire(
                turn,
                phase="initial",
                sid=encoded.session_sig,
                model_key=upstream_model,
                message=encoded.message,
                history=encoded.history,
                auth_ctx=auth_ctx,
                gateway=self._gateway,
                stream_url=self._stream_url,
            )
        except WireError as wexc:
            if wexc.error_type == "content_policy_blocked":
                return _policy_block_response(encoded, upstream_model, "initial", wexc), prompt_chars_total, 0
            raise
        completion_chars_total = len(raw_reply)

        def _safety_block_result(err: CodecError) -> Tuple[DecodedResponse, int, int]:
            safe_msg = _redact_and_cap(err.message, 160)
            LOG.warning(
                "[WIRE_SAFETY_BLOCK] ts=%s sid=%s model=%s code=%s msg=%s",
                time.strftime("%H:%M:%S"),
                encoded.session_sig,
                upstream_model,
                err.code,
                safe_msg,
            )
            terminal_text = (
                f"[البروكسي]: [stop_reason={err.code}] تم حظر أمر طرفي خارجي أو تدميري غير مصرح به تلقائياً قبل التنفيذ ({safe_msg}). "
                "إذا كنت تريد تنفيذ هذا الأمر فعلياً فأكّده صراحةً بدون صيغة سؤال أو نفي."
            )
            return (
                DecodedResponse(kind="text", content=terminal_text, tool_calls=None, finish_reason="stop"),
                prompt_chars_total,
                completion_chars_total,
            )

        matched_rule = ""
        matched_span = ""
        orig_text = ""
        is_post_mutation_verify = bool(
            encoded.session_had_prior_mutation
            and encoded.turn_observe_count >= 1
            and encoded.turn_mutation_count == 0
        )
        try:
            decoded = decode_response(raw_reply, encoded)
            if (
                decoded.kind == "tool_call"
                and not encoded.is_compaction_turn
                and encoded.turn_mutation_count == 0
                and encoded.turn_delegation_count == 0
                and len(decoded.tool_calls or ()) == 1
                and encoded.turn_observe_call_sigs
            ):
                tc0 = decoded.tool_calls[0]
                fn0 = tc0.get("function") or {}
                tc_nm = str(fn0.get("name") or "").strip()
                tc_sig = canonical_tool_call_sig(tc_nm, fn0.get("arguments"))
                if tc_sig in encoded.turn_observe_call_sigs:
                    matched_rule = "duplicate_observe_call"
                    matched_span = tc_sig[:120]
                    raise CodecError("duplicate_observe_call", f"repeated_observe_call:{tc_nm}", tc_sig[:200])
            if (
                decoded.kind == "text"
                and not encoded.is_compaction_turn
                and f"[⚠️ {PARTIAL_CUTOFF_MARKER}:" in (decoded.content or "")
            ):
                # 2026-12-21: a saved partial reply goes to OpenCode untouched so task-loop's bounded
                # auto-resume (max 3, "continue from the last sentence") can pick it up. Running the
                # refusal/stop gates here would trigger a fresh re-request that redoes the work.
                LOG.warning(
                    "[WIRE_PARTIAL_PASSTHROUGH] ts=%s sid=%s model=%s chars=%d",
                    time.strftime("%H:%M:%S"),
                    encoded.session_sig,
                    upstream_model,
                    len(decoded.content or ""),
                )
                return _guard_sensitive_ext_upload(encoded, decoded), prompt_chars_total, completion_chars_total
            if decoded.kind == "text" and not encoded.is_compaction_turn:
                orig_text = (decoded.content or "").strip()
                refusal_reason, matched_rule, matched_span = detect_false_tool_refusal_detail(encoded, decoded.content or "")
                if refusal_reason:
                    raise CodecError("false_tool_refusal", refusal_reason, matched_span or (decoded.content or "")[:240])
                txt_body = (decoded.content or "").strip()
                is_empty_narration = _is_empty_promise(encoded, txt_body)
                is_pf_prose_only = (
                    encoded.parser_first_active
                    and encoded.tool_choice_mode == "auto"
                    and not encoded.turn_last_tool_errored
                    and not _BLOCKED_PREFIX_RE.match(txt_body)
                    and len(txt_body) < SUBSTANTIVE_REPLY_MIN_CHARS
                )
                if is_empty_narration or is_pf_prose_only or (
                    encoded.tool_choice_mode == "auto"
                    and has_mutating_tool(encoded.declared_tools)
                    and encoded.turn_intent == "execute"
                    and encoded.turn_mutation_count == 0
                    and encoded.turn_delegation_count == 0
                    and not encoded.turn_last_tool_errored
                    and not _BLOCKED_PREFIX_RE.match(txt_body)
                    and not is_post_mutation_verify
                ):
                    matched_rule = (
                        "empty_next_step_narration"
                        if is_empty_narration
                        else ("parser_first_prose_only" if is_pf_prose_only else "stop_gate_zero_mutations")
                    )
                    matched_span = txt_body[:120]
                    raise CodecError(
                        "execution_incomplete",
                        f"execute_intent_zero_mutations(observes={encoded.turn_observe_count})",
                        txt_body[:240],
                    )
            decoded = _guard_sensitive_ext_upload(encoded, decoded)
            return decoded, prompt_chars_total, completion_chars_total
        except CodecError as first_err:
            if first_err.code == "unsafe_shell_command":
                return _safety_block_result(first_err)
            # Repair allowed at most once, strictly before any bytes are streamed to client
            if first_err.code not in REPAIRABLE_CODEC_ERRORS or (
                encoded.tool_choice_mode not in ("required", "named") and first_err.code == "tool_required_not_returned"
            ):
                raise

            # T-97: a refusal often means the focused schema hid the tools the turn needs. The one repair round then
            # shows them too (relevant ones only, capped); `encoded` itself, used for decoding, does not change.
            repair_encoded, widened = encoded, ()
            if first_err.code in ("false_tool_refusal", "execution_incomplete"):
                repair_encoded, widened = widen_for_repair(encoded, orig_text or raw_reply)
            repair_msg = build_repair_prompt(repair_encoded, first_err)
            # P-K3: a long substantive reply is real work; keep it in the repair context and never let a
            # short repair promise replace it.
            is_substantive = (
                first_err.code in ("false_tool_refusal", "execution_incomplete")
                and len(orig_text) >= SUBSTANTIVE_REPLY_MIN_CHARS
            )
            strip_span = matched_span if first_err.code == "false_tool_refusal" else ""
            if turn is not None and turn.remaining() < turn.repair_min_sec:
                LOG.warning(
                    "[WIRE_REPAIR_SKIPPED_BUDGET] ts=%s sid=%s model=%s err=%s remaining=%.1fs min=%.1fs substantive=%s rule=%s span=%s",
                    time.strftime("%H:%M:%S"),
                    encoded.session_sig,
                    upstream_model,
                    first_err.code,
                    turn.remaining(),
                    turn.repair_min_sec,
                    is_substantive,
                    matched_rule or first_err.code,
                    _redact_and_cap(matched_span or first_err.raw_excerpt or "", 120),
                )
                if is_substantive:
                    # P-K3 still holds: finished work is delivered with a note, never dropped for an error.
                    pt = _passthrough_substantive(
                        encoded, orig_text, strip_span, "repair_skipped_turn_budget", matched_rule=matched_rule
                    )
                    if pt is not None:
                        return pt, prompt_chars_total, completion_chars_total
                raise
            if widened:
                LOG.warning(
                    "[WIRE_REPAIR_WIDENED] ts=%s sid=%s err=%s rule=%s from=%d to=%d added=%s",
                    time.strftime("%H:%M:%S"),
                    encoded.session_sig,
                    first_err.code,
                    matched_rule or first_err.code,
                    len(encoded.rendered_tool_names),
                    len(repair_encoded.rendered_tool_names),
                    ",".join(widened),
                )
            if is_substantive:
                prior = orig_text
                if len(prior) > _SUBSTANTIVE_REPLY_CAP:
                    prior = f"{prior[:_SUBSTANTIVE_REPLY_CAP - 8_000]}\n...[truncated {len(prior) - _SUBSTANTIVE_REPLY_CAP} chars]...\n{prior[-8_000:]}"
                pinned = (encoded.latest_real_user_text or "").strip()
                if len(pinned) > 3_000:
                    pinned = f"{pinned[:2_200]}\n...\n{pinned[-800:]}"
                write_tools = _repair_write_tools(repair_encoded)
                workers = delegation_tool_names({n: 1 for n in repair_encoded.rendered_tool_names})
                workers_note = (
                    f"If the user also asked for workers, start them with {'/'.join(workers[:2])} in the NEXT turn, after this save.\n"
                    if widened and workers
                    else ""
                )
                repair_history = [
                    {"role": "user", "content": f"[USER REQUEST PINNED]:\n{pinned or '(see below)'}"},
                    {"role": "assistant", "content": prior},
                ]
                repair_msg = (
                    f"PRIOR ANSWER PRESERVED ({len(orig_text)} chars): your previous assistant reply above already contains "
                    "the finished work, but it only went to chat and NOTHING was saved to disk.\n"
                    "Do NOT re-read files, do NOT summarize again, and do NOT promise a next step.\n"
                    f"Persist that work NOW: emit ONE ```tool_call using {write_tools} that writes the content of your previous reply "
                    "(complete, not shortened) into the file the user asked for inside the workspace "
                    "(if several files were requested, write the first one now; the IDE will call you again for the rest).\n"
                    f"{workers_note}\n"
                    f"{repair_msg}"
                )
            elif first_err.code in ("tool_required_not_returned", "false_tool_refusal", "execution_incomplete"):
                # Strip synthetic cold-start demo seeds and omit refused/premature prose;
                # repair_msg already preserves the latest real user prompt and tool output.
                repair_history = list(encoded.history[encoded.demo_seed_count :])
                prior_excerpt = getattr(encoded, "prior_assistant_excerpt", "") or ""
                if (
                    prior_excerpt
                    and _PRIOR_REPLY_REF_RE.search(_norm_ar(encoded.latest_real_user_text or ""))
                    and (encoded.demo_seed_count > 0 or get_wire_history_mode() == "flat")
                ):
                    repair_msg = (
                        f"[PRIOR ASSISTANT WORK EXCERPT]:\n{prior_excerpt}\n\n"
                        f"{repair_msg}"
                    )
            else:
                # Rebuild compact repair_history instead of duplicating huge prompts (>120K -> 250K+)
                msg_raw = encoded.message or ""
                if len(msg_raw) > 12_000:
                    dropped = len(msg_raw) - 10_000
                    msg_for_hist = f"{msg_raw[:6_000]}\n...[truncated {dropped} chars for repair]...\n{msg_raw[-4_000:]}"
                else:
                    msg_for_hist = msg_raw
                if len(raw_reply) > 3_000:
                    dropped_r = len(raw_reply) - 2_400
                    reply_for_hist = f"{raw_reply[:1_200]}\n...[truncated {dropped_r} chars]...\n{raw_reply[-1_200:]}"
                else:
                    reply_for_hist = raw_reply
                repair_history = list(encoded.history[encoded.demo_seed_count :]) + [
                    {"role": "user", "content": msg_for_hist},
                    {"role": "assistant", "content": reply_for_hist},
                ]
            if first_err.code == "false_tool_refusal":
                # B-8 Auto-Drop: strip prior assistant proxy-refusal poison (raw_reply stays excluded).
                repair_history = _strip_refusal_poison_from_history(repair_history)
                LOG.warning(
                    "[WIRE_REFUSAL_AUTO_DROP] ts=%s sid=%s model=%s attempt=%d rule=%s",
                    time.strftime("%H:%M:%S"),
                    encoded.session_sig,
                    upstream_model,
                    1,
                    matched_rule or first_err.code,
                )
            repair_budget = min(int(self._target_chars), 120_000)
            while len(repair_history) >= 2 and (sum(len(str(h.get("content") or "")) for h in repair_history) + len(repair_msg)) > repair_budget:
                repair_history = repair_history[2:]
            repair_wire_chars = sum(len(str(h.get("content") or "")) for h in repair_history) + len(repair_msg)
            prompt_chars_total += repair_wire_chars
            redacted_span = _redact_and_cap(matched_span or first_err.raw_excerpt or "", 120)
            redacted_excerpt = _redact_and_cap(first_err.raw_excerpt or "", 120)
            LOG.warning(
                "[WIRE_REPAIR] ts=%s sid=%s model=%s err=%s msg=%s rule=%s span=%s orig_chars=%d raw_len=%d repair_chars=%d substantive=%s excerpt=%s",
                time.strftime("%H:%M:%S"),
                encoded.session_sig,
                upstream_model,
                first_err.code,
                first_err.message,
                matched_rule or first_err.code,
                redacted_span,
                encoded.wire_chars(),
                len(raw_reply),
                repair_wire_chars,
                is_substantive,
                redacted_excerpt,
            )
            if state.get("dispatched"):
                raise RuntimeError("No retry permitted after client dispatch")
            try:
                repaired_reply = await self._call_wire(
                    turn,
                    phase="repair",
                    sid=encoded.session_sig,
                    model_key=upstream_model,
                    message=repair_msg,
                    history=repair_history,
                    auth_ctx=auth_ctx,
                    gateway=self._gateway,
                    stream_url=self._stream_url,
                )
            except WireError as wexc:
                if wexc.error_type == "turn_budget_exhausted" and is_substantive:
                    pt = _passthrough_substantive(
                        encoded, orig_text, strip_span, "repair_turn_budget_exhausted", matched_rule=matched_rule
                    )
                    if pt is not None:
                        return pt, prompt_chars_total, completion_chars_total
                if wexc.error_type != "content_policy_blocked":
                    raise
                if is_substantive:
                    pt = _passthrough_substantive(
                        encoded,
                        orig_text,
                        strip_span,
                        "repair_content_policy_blocked",
                        matched_rule=matched_rule,
                    )
                    if pt is not None:
                        _policy_block_response(encoded, upstream_model, "repair", wexc)  # log only
                        return pt, prompt_chars_total, completion_chars_total
                return _policy_block_response(encoded, upstream_model, "repair", wexc), prompt_chars_total, completion_chars_total
            completion_chars_total += len(repaired_reply)

            def _validate_retry_reply(raw_text: str):
                decoded = decode_response(raw_text, encoded)
                if (
                    decoded.kind == "tool_call"
                    and not encoded.is_compaction_turn
                    and encoded.turn_mutation_count == 0
                    and encoded.turn_delegation_count == 0
                    and len(decoded.tool_calls or ()) == 1
                    and encoded.turn_observe_call_sigs
                ):
                    tc0_r = decoded.tool_calls[0]
                    fn0_r = tc0_r.get("function") or {}
                    tc_nm_r = str(fn0_r.get("name") or "").strip()
                    tc_sig_r = canonical_tool_call_sig(tc_nm_r, fn0_r.get("arguments"))
                    if tc_sig_r in encoded.turn_observe_call_sigs:
                        raise CodecError("duplicate_observe_call", f"attempt2_repeated_observe_call:{tc_nm_r}", tc_sig_r[:200])
                if is_substantive and decoded.kind != "tool_call":
                    # The repair did not persist anything: deliver the original work, not a shorter retelling.
                    raise CodecError("execution_incomplete", "substantive_repair_no_tool_call", (decoded.content or "")[:240])
                if decoded.kind == "text" and not encoded.is_compaction_turn:
                    l2_encoded = (
                        replace(encoded, has_external_path_in_user=True)
                        if first_err.code == "path_outside_workspace"
                        else encoded
                    )
                    second_refusal, matched_rule2, matched_span2 = detect_false_tool_refusal_detail(l2_encoded, decoded.content or "")
                    if second_refusal:
                        raise CodecError("false_tool_refusal", second_refusal, matched_span2 or (decoded.content or "")[:240])
                    rep_body = (decoded.content or "").strip()
                    if _is_empty_promise(encoded, rep_body):
                        raise CodecError("execution_incomplete", "empty_next_step_narration", rep_body[:240])
                    if (
                        not is_substantive
                        and encoded.tool_choice_mode == "auto"
                        and has_mutating_tool(encoded.declared_tools)
                        and encoded.turn_intent == "execute"
                        and encoded.turn_mutation_count == 0
                        and encoded.turn_delegation_count == 0
                        and not encoded.turn_last_tool_errored
                        and not _BLOCKED_PREFIX_RE.match(rep_body)
                        and not is_post_mutation_verify
                        and not (first_err.code == "path_outside_workspace" and is_valid_external_ws_explanation(rep_body))
                    ):
                        raise CodecError(
                            "execution_incomplete",
                            f"attempt2_zero_mutations(observes={encoded.turn_observe_count})",
                            rep_body[:240],
                        )
                return decoded

            try:
                decoded = _validate_retry_reply(repaired_reply)
            except CodecError as second_err:
                if second_err.code == "unsafe_shell_command":
                    return _safety_block_result(second_err)
                if is_substantive:
                    pt = _passthrough_substantive(
                        encoded,
                        orig_text,
                        strip_span,
                        matched_rule or first_err.code,
                        matched_rule=matched_rule,
                    )
                    if pt is not None:
                        LOG.warning(
                            "[WIRE_REPAIR_SUBSTANTIVE_PASSTHROUGH] ts=%s sid=%s model=%s first=%s second=%s msg=%s orig_len=%d",
                            time.strftime("%H:%M:%S"),
                            encoded.session_sig,
                            upstream_model,
                            first_err.code,
                            second_err.code,
                            second_err.message,
                            len(orig_text),
                        )
                        return pt, prompt_chars_total, completion_chars_total
                if not is_substantive and second_err.code == "false_tool_refusal":
                    # B-8 Bounded Clean Retry: extra refusal-free attempts while turn budget allows.
                    for extra_idx in range(1, _extra_refusal_clean_retries() + 1):
                        if state.get("dispatched") or (turn is not None and turn.remaining() < turn.repair_min_sec):
                            break
                        LOG.warning(
                            "[WIRE_REFUSAL_AUTO_DROP] ts=%s sid=%s model=%s attempt=%d rule=%s",
                            time.strftime("%H:%M:%S"),
                            encoded.session_sig,
                            upstream_model,
                            extra_idx + 1,
                            second_err.message,
                        )
                        try:
                            retry_raw = await self._call_wire(
                                turn,
                                phase="repair",
                                sid=encoded.session_sig,
                                model_key=upstream_model,
                                message=repair_msg,
                                history=repair_history,
                                auth_ctx=auth_ctx,
                                gateway=self._gateway,
                                stream_url=self._stream_url,
                            )
                        except WireError as wexc:
                            if wexc.error_type != "content_policy_blocked":
                                raise
                            return _policy_block_response(encoded, upstream_model, "repair", wexc), prompt_chars_total, completion_chars_total
                        completion_chars_total += len(retry_raw)
                        try:
                            decoded = _validate_retry_reply(retry_raw)
                        except CodecError as retry_err:
                            if retry_err.code == "unsafe_shell_command":
                                return _safety_block_result(retry_err)
                            second_err = retry_err
                            if second_err.code != "false_tool_refusal":
                                break
                        else:
                            return _guard_sensitive_ext_upload(encoded, decoded), prompt_chars_total, completion_chars_total
                if second_err.code == "path_outside_workspace":
                    LOG.warning(
                        "[WIRE_REPAIR_PATH_TERMINAL] ts=%s sid=%s model=%s ws=%s msg=%s",
                        time.strftime("%H:%M:%S"),
                        encoded.session_sig,
                        upstream_model,
                        encoded.workspace_root,
                        second_err.message,
                    )
                    ws_disp = encoded.workspace_root or "(unknown)"
                    terminal_text = (
                        f"[البروكسي]: [stop_reason=path_outside_workspace] تم إيقاف تنفيذ الأداة تلقائياً لأن المسار المطلوب يقع خارج مساحة العمل الحالية (`{ws_disp}`).\n"
                        f"التفاصيل: {second_err.message}\n"
                        "افتح مجلد المشروع المستهدف كمساحة عمل في OpenCode ثم أعد إرسال الطلب."
                    )
                    return (
                        DecodedResponse(kind="text", content=terminal_text, tool_calls=None, finish_reason="stop"),
                        prompt_chars_total,
                        completion_chars_total,
                    )
                if second_err.code in ("false_tool_refusal", "execution_incomplete", "duplicate_observe_call"):
                    stop_tag = "proxy_refusal" if second_err.code == "false_tool_refusal" else "proxy_incomplete"
                    LOG.warning(
                        "[WIRE_REPAIR_TERMINAL_NOTICE] ts=%s sid=%s model=%s code=%s stop_reason=%s msg=%s span=%s",
                        time.strftime("%H:%M:%S"),
                        encoded.session_sig,
                        upstream_model,
                        second_err.code,
                        stop_tag,
                        second_err.message,
                        _redact_and_cap(second_err.raw_excerpt or "", 120),
                    )
                    done_calls = getattr(encoded, "turn_completed_calls", ()) or ()
                    done_suffix = (
                        f" الخطوات المكتملة فعلاً في هذا الدور: {'; '.join(done_calls[-6:])}."
                        if done_calls
                        else ""
                    )
                    if second_err.code == "false_tool_refusal":
                        terminal_text = (
                            f"[البروكسي]: [stop_reason={stop_tag}] [reason=model_refused] تعذّر استكمال الطلب تلقائياً لأن النموذج أصرّ على الرفض ({second_err.message}) "
                            f"رغم توفر أدوات مساحة العمل.{done_suffix} أعد توجيه الخطوة التالية أو راجع آخر نتيجة منفّذة."
                        )
                    elif second_err.code == "duplicate_observe_call":
                        terminal_text = (
                            f"[البروكسي]: [stop_reason={stop_tag}] [reason=duplicate_loop_stopped] تم إيقاف تكرار نفس أداة الفحص/الاستعلام تلقائياً ({second_err.message})."
                            f"{done_suffix} وجّه النموذج مباشرة للخطوة التنفيذية أو التفويضية التالية."
                        )
                    else:
                        terminal_text = (
                            f"[البروكسي]: [stop_reason={stop_tag}] تعذّر استكمال الطلب لأن النموذج اكتفى بتمهيد نصي أو وعد مستقبلي دون استدعاء أي أداة ({second_err.message})."
                            f"{done_suffix} وجّه النموذج مباشرة للخطوة المطلوبة أو افتح مهمة محددة."
                        )
                    return (
                        DecodedResponse(kind="text", content=terminal_text, tool_calls=None, finish_reason="stop"),
                        prompt_chars_total,
                        completion_chars_total,
                    )
                redacted_rep = _redact_and_cap(repaired_reply, 120)
                LOG.warning(
                    "[WIRE_REPAIR_FINAL_FAIL] ts=%s sid=%s model=%s err=%s msg=%s rep_len=%d excerpt=%s",
                    time.strftime("%H:%M:%S"),
                    encoded.session_sig,
                    upstream_model,
                    second_err.code,
                    second_err.message,
                    len(repaired_reply),
                    redacted_rep,
                )
                raise
            decoded = _guard_sensitive_ext_upload(encoded, decoded)
            return decoded, prompt_chars_total, completion_chars_total

    def _prepare_request(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        optional_params: Dict[str, Any],
        litellm_params: Optional[Dict[str, Any]],
        headers: Optional[Dict[str, Any]] = None,
    ) -> tuple[str, EncodedRequest, str, Dict[str, Any], int]:
        ensure_single_logger_handler()
        tools = optional_params.get("tools") or optional_params.get("functions")
        tool_choice = optional_params.get("tool_choice")
        lp = litellm_params or {}
        upstream_model = str(lp.get("upstream_model") or _strip_provider_prefix(model))
        auth_mode = str(lp.get("auth_mode") or "guest")
        auth_params = dict(lp.get("auth_params") or {})

        raw_headers: Dict[str, Any] = {}
        extra_hdrs = optional_params.get("extra_headers")
        if isinstance(extra_hdrs, dict):
            raw_headers.update(extra_hdrs)
        if isinstance(headers, dict):
            raw_headers.update(headers)
        hdr_lc = {str(k).strip().lower(): str(v).strip() for k, v in raw_headers.items() if k and v is not None}
        session_id_hint = (
            hdr_lc.get("x-opencode-session")
            or hdr_lc.get("x-session-id")
            or hdr_lc.get("x-capriole-session-id")
            or ""
        ) or None
        # Separate from session_id_hint, which feeds the session signature and must not change.
        turn_status.begin(hdr_lc)
        disable_neg_priming: Optional[bool] = None
        reqstyle_enabled: Optional[bool] = None
        dynamic_tool_focus: Optional[bool] = None
        if os.environ.get("CAPRIOLE_ALLOW_AB_HEADER") == "1":
            ab_arm = hdr_lc.get("x-capriole-ab-arm")
            if ab_arm == "no_neg_priming":
                disable_neg_priming = True
            elif ab_arm == "v65_patched":
                reqstyle_enabled = False
                dynamic_tool_focus = False
            elif ab_arm == "v71_focus_pure":
                reqstyle_enabled = False
                dynamic_tool_focus = True
            elif ab_arm == "v71_focus_reqstyle":
                reqstyle_enabled = True
                dynamic_tool_focus = True
        eff_neg_disabled = (
            disable_neg_priming
            if disable_neg_priming is not None
            else (str(os.environ.get("CAPRIOLE_DISABLE_NEG_PRIMING", "0")).strip().lower() in ("1", "true", "yes"))
        )
        eff_focus = (
            bool(dynamic_tool_focus)
            if dynamic_tool_focus is not None
            else (str(os.environ.get("CAPRIOLE_DYNAMIC_TOOL_FOCUS", "1")).strip().lower() in ("1", "true", "yes"))
        )

        budget_res = apply_budget(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            target_chars=int(lp.get("target_chars") or self._target_chars),
            hard_chars=int(lp.get("hard_chars") or self._hard_chars),
            session_id_hint=session_id_hint,
            disable_neg_priming=disable_neg_priming,
            reqstyle_enabled=reqstyle_enabled,
            dynamic_tool_focus=dynamic_tool_focus,
        )
        encoded = budget_res.encoded
        prior_excerpt = extract_last_substantive_assistant_reply(messages, encoded, max_chars=4000)
        if prior_excerpt:
            encoded = replace(encoded, prior_assistant_excerpt=prior_excerpt)

        if budget_res.trimmed_events:
            LOG.info(
                "budget_trimmed model=%s orig=%d final=%d events=%s",
                upstream_model,
                budget_res.original_chars,
                budget_res.final_chars,
                "; ".join(budget_res.trimmed_events),
            )
        print(
            f"[WIRE_DIAG] ts={time.strftime('%H:%M:%S')} sid={encoded.session_sig} "
            f"cid={encoded.first_call_id[:12] or 'none'} "
            f"model={upstream_model} chars={budget_res.final_chars}/{budget_res.original_chars} "
            f"compact={budget_res.is_compaction_turn} hist={len(encoded.history)} tools={len(encoded.declared_tools)} "
            f"rendered={len(encoded.rendered_tool_names)} pf={1 if encoded.parser_first_active else 0} focus={'on' if eff_focus else 'off'} "
            f"mode={encoded.tool_choice_mode} intent={encoded.turn_intent} "
            f"obs={encoded.turn_observe_count} mut={encoded.turn_mutation_count} "
            f"del={encoded.turn_delegation_count} err={encoded.turn_last_tool_errored} "
            f"neg_priming={'off' if eff_neg_disabled else 'on'} "
            f"ws={encoded.workspace_root} trims={budget_res.trimmed_events}",
            flush=True,
        )
        return upstream_model, encoded, auth_mode, auth_params, budget_res.original_chars

    async def acompletion(
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: ModelResponse,
        print_verbose: Callable,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers={},
        timeout: float | httpx.Timeout | None = None,
        client=None,
    ) -> ModelResponse:
        try:
            tools = (optional_params or {}).get("tools") or (optional_params or {}).get("functions")
            if not is_smart_title_hop(headers) and is_titling_request(messages, tools=tools, optional_params=optional_params):
                title = await self._resolve_smart_title(messages, headers)
                model_response.model = model
                model_response.usage = self._build_usage(sum(len(str(m.get("content") or "")) for m in messages), len(title))
                model_response.choices[0].finish_reason = "stop"
                model_response.choices[0].message = Message(role="assistant", content=title)
                return model_response

            if self._should_short_circuit_health_probe(messages, tools=tools):
                LOG.info("[HEALTH_PROBE_LOCAL] model=%s", model)
                print(f"[HEALTH_PROBE_LOCAL] ts={time.strftime('%H:%M:%S')} model={model} stream=0", flush=True)
                model_response.model = model
                model_response.usage = self._build_usage(len(flatten_content(messages[0].get("content"))), 2)
                model_response.choices[0].finish_reason = "stop"
                model_response.choices[0].message = Message(role="assistant", content="ok")
                return model_response

            upstream_model, encoded, auth_mode, auth_params, orig_chars = self._prepare_request(
                model=model,
                messages=messages,
                optional_params=optional_params or {},
                litellm_params=litellm_params,
                headers=headers,
            )
            self._guard_ping_burst(encoded, messages, headers)
            dispatch_state = {"dispatched": False}
            decoded, prompt_chars, completion_chars = await self._execute_with_single_repair(
                upstream_model=upstream_model,
                encoded=encoded,
                auth_mode=auth_mode,
                auth_params=auth_params,
                dispatch_state=dispatch_state,
            )
        except Exception as exc:
            raise _translate_exception(exc) from exc
        finally:
            turn_status.end()  # answered, failed or cancelled: the status file goes

        model_response.model = model
        model_response.usage = self._build_usage(orig_chars, completion_chars)
        dispatch_state["dispatched"] = True
        if decoded.kind == "tool_call" and decoded.tool_calls:
            model_response.choices[0].finish_reason = "tool_calls"
            model_response.choices[0].message = Message(
                role="assistant",
                content=None,
                tool_calls=decoded.tool_calls,
            )
        else:
            model_response.choices[0].finish_reason = "stop"
            raw_out = strip_nonce_markers(decoded.content or "", encoded.nonce)
            model_response.choices[0].message = Message(
                role="assistant",
                content=raw_out if encoded.is_compaction_turn else strip_leaked_tool_fences(raw_out),
            )
        return model_response

    async def astreaming(
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: ModelResponse,
        print_verbose: Callable,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers={},
        timeout: float | httpx.Timeout | None = None,
        client=None,
    ) -> AsyncIterator[GenericStreamingChunk]:
        # Pre-first-byte buffering guarantees real HTTP status codes (400/422/502/503/504)
        # fire BEFORE LiteLLM sends HTTP 200 SSE headers, and prevents partial tool_calls.
        turn = _TurnBudget()
        try:
            tools = (optional_params or {}).get("tools") or (optional_params or {}).get("functions")
            if not is_smart_title_hop(headers) and is_titling_request(messages, tools=tools, optional_params=optional_params):
                title = await self._resolve_smart_title(messages, headers)
                usage_obj = self._build_usage(sum(len(str(m.get("content") or "")) for m in messages), len(title))
                usage_dict = {
                    "prompt_tokens": usage_obj.prompt_tokens,
                    "completion_tokens": usage_obj.completion_tokens,
                    "total_tokens": usage_obj.total_tokens,
                }
                yield {"text": title, "tool_use": None, "is_finished": False, "finish_reason": "", "usage": None, "index": 0}
                yield {"text": "", "tool_use": None, "is_finished": True, "finish_reason": "stop", "usage": usage_dict, "index": 0}
                return

            if self._should_short_circuit_health_probe(messages, tools=tools):
                LOG.info("[HEALTH_PROBE_LOCAL] model=%s", model)
                print(f"[HEALTH_PROBE_LOCAL] ts={time.strftime('%H:%M:%S')} model={model} stream=1", flush=True)
                usage_obj = self._build_usage(len(flatten_content(messages[0].get("content"))), 2)
                usage_dict = {
                    "prompt_tokens": usage_obj.prompt_tokens,
                    "completion_tokens": usage_obj.completion_tokens,
                    "total_tokens": usage_obj.total_tokens,
                }
                yield {"text": "ok", "tool_use": None, "is_finished": False, "finish_reason": "", "usage": None, "index": 0}
                yield {"text": "", "tool_use": None, "is_finished": True, "finish_reason": "stop", "usage": usage_dict, "index": 0}
                return

            upstream_model, encoded, auth_mode, auth_params, orig_chars = self._prepare_request(
                model=model,
                messages=messages,
                optional_params=optional_params or {},
                litellm_params=litellm_params,
                headers=headers,
            )
            self._guard_ping_burst(encoded, messages, headers)
            dispatch_state = {"dispatched": False}
            decoded, prompt_chars, completion_chars = await self._execute_with_single_repair(
                upstream_model=upstream_model,
                encoded=encoded,
                auth_mode=auth_mode,
                auth_params=auth_params,
                dispatch_state=dispatch_state,
                turn=turn,
            )
        except Exception as exc:
            raise _translate_exception(exc) from exc
        finally:
            turn_status.end()  # answered, failed or cancelled: the status file goes

        usage_obj = self._build_usage(orig_chars, completion_chars)
        usage_dict = {
            "prompt_tokens": usage_obj.prompt_tokens,
            "completion_tokens": usage_obj.completion_tokens,
            "total_tokens": usage_obj.total_tokens,
        }

        dispatch_state["dispatched"] = True
        if decoded.kind == "tool_call" and decoded.tool_calls:
            for tc_idx, tc in enumerate(decoded.tool_calls):
                yield {
                    "text": "",
                    "tool_use": {
                        "id": tc["id"],
                        "type": "function",
                        "function": tc["function"],
                        "index": tc_idx,
                    },
                    "is_finished": False,
                    "finish_reason": "",
                    "usage": None,
                    "index": 0,
                }
            yield {
                "text": "",
                "tool_use": None,
                "is_finished": True,
                "finish_reason": "tool_calls",
                "usage": usage_dict,
                "index": 0,
            }
            return

        raw_out = strip_nonce_markers(decoded.content or "", encoded.nonce)
        clean_text = raw_out if encoded.is_compaction_turn else strip_leaked_tool_fences(raw_out)
        yield {
            "text": clean_text,
            "tool_use": None,
            "is_finished": False,
            "finish_reason": "",
            "usage": None,
            "index": 0,
        }
        yield {
            "text": "",
            "tool_use": None,
            "is_finished": True,
            "finish_reason": "stop",
            "usage": usage_dict,
            "index": 0,
        }


capriole_guest_llm = CaprioleGuestLLM()

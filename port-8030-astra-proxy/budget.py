"""Deterministic character-based prompt budgeter (zero silent 16K wiping).

Counts exact serialized wire characters, preserves critical sticky parts
(system, real cwd, last user prompt, latest tool result with visible marker),
handles OpenCode compaction turns safely, and raises explicit 400 on overflow.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Dict, List, Optional, Tuple

from tool_codec import EncodedRequest, encode_request, flatten_content


LOG = __import__("logging").getLogger("capriole_proxy.budget")

TARGET_WIRE_CHARS = 180_000
HARD_WIRE_CHARS = 240_000
LATEST_TOOL_MAX_CHARS = 50_000
REPAIR_RESERVE_CHARS = 650

_FENCE_STRIP_RE = __import__("re").compile(r"```[\s\S]*?```")
_TOOL_OUT_STRIP_RE = __import__("re").compile(r"\[Tool Output\b[\s\S]*?(?=\n\[(?:USER|ASSISTANT)\]:|$)", __import__("re").I)
_COMPACTION_NEAR_MISS_RE = __import__("re").compile(
    r"(?:\bcheckpoint summary\b|\bstructured summary that will\b|\bcompaction summary\b)",
    __import__("re").I,
)
_STRICT_COMPACTION_MARKERS = (
    "summarize the conversation above into a structured summary",
    "update the existing checkpoint in the conversation above",
    "structured summary that will be given to another agent",
    "summarize only what the user and the assistant said and did",
    "provide a detailed prompt for continuing our conversation above",
)
_UNTOOL_ONLY_COMPACTION_MARKERS = (
    "provide a detailed summary",
    "compaction summary",
    "helpful summary for continuing",
)


@dataclass(frozen=True)
class BudgetError(Exception):
    """Explicit HTTP 400 context_length_exceeded error."""

    actual_chars: int
    limit_chars: int
    message: str

    def __str__(self) -> str:
        return f"[context_length_exceeded] {self.message} ({self.actual_chars} > {self.limit_chars} chars)"


@dataclass(frozen=True)
class BudgetResult:
    """Budgeted EncodedRequest plus transparent accounting metadata."""

    encoded: EncodedRequest
    original_chars: int
    final_chars: int
    trimmed_events: Tuple[str, ...]
    is_compaction_turn: bool


def estimate_tokens_from_chars(char_count: int) -> int:
    """Conservative char-to-token estimate (ceil(chars / 3) for mixed Arabic+code)."""
    if char_count <= 0:
        return 0
    return max(1, (char_count + 2) // 3)


def _clean_compaction_candidate(text: str) -> str:
    """Strip fenced code blocks and synthetic tool-output blocks before compaction matching."""
    if not text:
        return ""
    cleaned = _FENCE_STRIP_RE.sub(" ", text)
    cleaned = _TOOL_OUT_STRIP_RE.sub(" ", cleaned)
    return " ".join(cleaned.lower().split())


def is_compaction_request(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> bool:
    """Detect OpenCode's compaction/checkpoint summarization request even when tools are declared."""
    if not messages:
        return False
    last_msg = messages[-1]
    last_role = str(last_msg.get("role") or "").strip().lower()
    if last_role not in ("user", "system", "developer"):
        return False

    sys_txt = _clean_compaction_candidate(
        "\n".join(flatten_content(m.get("content")) for m in messages if str(m.get("role") or "").strip().lower() in ("system", "developer"))
    )
    last_txt = _clean_compaction_candidate(flatten_content(last_msg.get("content")))
    if not last_txt and not sys_txt:
        return False

    # Check strict OpenCode 2.5.1 / 2.6.0 markers anchored near prompt start or inside structural template
    head_last = last_txt[:1200]
    if any(mk in sys_txt or mk in head_last for mk in _STRICT_COMPACTION_MARKERS):
        return True

    # Only allow structural/looser compaction markers when no tools are declared (never false-positive on normal post-compaction tool turns)
    if not tools:
        if "## objective" in last_txt and "## work state" in last_txt and "## next move" in last_txt:
            return True
        combined = f"{sys_txt} {last_txt}"
        if any(mk in combined for mk in _UNTOOL_ONLY_COMPACTION_MARKERS):
            return True
    elif _COMPACTION_NEAR_MISS_RE.search(f"{sys_txt} {last_txt}"):
        LOG.warning("compaction_near_miss_with_tools role=%s head=%r", last_role, head_last[:140])

    return False


def _clip_with_marker(text: str, max_chars: int, label: str = "content") -> Tuple[str, Optional[str]]:
    if len(text) <= max_chars:
        return text, None
    marker_reserve = 64
    keep = max(40, max_chars - marker_reserve)
    head = keep // 2
    tail = keep - head
    removed = len(text) - keep
    note = f"\n[truncated {removed} of {len(text)} chars in {label}]\n"
    clipped = text[:head] + note + text[-tail:]
    return clipped, f"{label}: {len(text)}->{len(clipped)}"


def _clip_tool_call_args(msg: Dict[str, Any], max_chars: int) -> List[str]:
    """Clip oversized string arguments (patchText/content/...) of an assistant message's tool_calls.

    Keeps the JSON valid (only string *values* are clipped, each with a visible marker) and never mutates the
    caller's objects: ``tool_calls`` is replaced by a rebuilt list on ``msg`` only when something was clipped.
    """
    tcs = msg.get("tool_calls")
    if not tcs:
        return []
    notes: List[str] = []
    rebuilt: List[Any] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            rebuilt.append(tc)
            continue
        tc2 = dict(tc)
        fn = dict(tc2.get("function") or {})
        raw = fn.get("arguments")
        try:
            obj = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            obj = None
        if isinstance(obj, dict):
            changed = False
            out: Dict[str, Any] = {}
            for k, v in obj.items():
                if isinstance(v, str) and len(v) > max_chars:
                    clipped, _ = _clip_with_marker(v, max_chars, f"tool_call_arg:{k}")
                    out[k] = clipped
                    changed = True
                    notes.append(f"tool_call_arg[{fn.get('name')}.{k}]: {len(v)}->{len(clipped)}")
                else:
                    out[k] = v
            if changed:
                fn["arguments"] = json.dumps(out, ensure_ascii=False) if isinstance(raw, str) else out
        elif isinstance(raw, str) and len(raw) > max_chars:
            clipped, note = _clip_with_marker(raw, max_chars, "tool_call_args")
            fn["arguments"] = clipped
            if note:
                notes.append(note)
        tc2["function"] = fn
        rebuilt.append(tc2)
    if notes:
        msg["tool_calls"] = rebuilt
    return notes


def _split_non_system_pairs(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sys_msgs = [dict(m) for m in messages if m.get("role") in ("system", "developer")]
    conv_msgs = [dict(m) for m in messages if m.get("role") not in ("system", "developer")]
    return sys_msgs, conv_msgs


def _build_and_measure(
    sys_msgs: List[Dict[str, Any]],
    conv_msgs: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]],
    tool_choice: Any,
    nonce: Optional[str],
    include_short_desc: bool,
    is_compaction: bool = False,
    session_id_hint: Optional[str] = None,
    disable_neg_priming: Optional[bool] = None,
    reqstyle_enabled: Optional[bool] = None,
    dynamic_tool_focus: Optional[bool] = None,
) -> EncodedRequest:
    return encode_request(
        sys_msgs + conv_msgs,
        tools=tools,
        tool_choice=tool_choice,
        nonce=nonce,
        include_short_desc=include_short_desc,
        is_compaction=is_compaction,
        session_id_hint=session_id_hint,
        disable_neg_priming=disable_neg_priming,
        reqstyle_enabled=reqstyle_enabled,
        dynamic_tool_focus=dynamic_tool_focus,
    )


def apply_budget(
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Any = None,
    nonce: Optional[str] = None,
    target_chars: int = TARGET_WIRE_CHARS,
    hard_chars: int = HARD_WIRE_CHARS,
    reserve_for_repair: int = REPAIR_RESERVE_CHARS,
    session_id_hint: Optional[str] = None,
    disable_neg_priming: Optional[bool] = None,
    reqstyle_enabled: Optional[bool] = None,
    dynamic_tool_focus: Optional[bool] = None,
) -> BudgetResult:
    """Enforce deterministic wire character budget with visible markers and zero silent data loss."""
    effective_hard = max(2000, int(hard_chars) - max(0, int(reserve_for_repair)))
    compaction = is_compaction_request(messages, tools)

    initial = encode_request(
        messages,
        tools=tools,
        tool_choice=tool_choice,
        nonce=nonce,
        is_compaction=compaction,
        session_id_hint=session_id_hint,
        disable_neg_priming=disable_neg_priming,
        reqstyle_enabled=reqstyle_enabled,
        dynamic_tool_focus=dynamic_tool_focus,
    )
    orig_len = initial.wire_chars()
    if orig_len <= effective_hard:
        return BudgetResult(
            encoded=initial,
            original_chars=orig_len,
            final_chars=orig_len,
            trimmed_events=(),
            is_compaction_turn=compaction,
        )

    req_nonce = initial.nonce
    sys_msgs, conv_msgs = _split_non_system_pairs(messages)
    trims: List[str] = []

    # Step 1: Strip verbose tool descriptions while preserving exact tool names, types, and required markers
    include_short_desc = False

    def _measure(cm: List[Dict[str, Any]], *, compact: Optional[bool] = None) -> EncodedRequest:
        return _build_and_measure(
            sys_msgs,
            cm,
            tools=tools,
            tool_choice=tool_choice,
            nonce=req_nonce,
            include_short_desc=include_short_desc,
            is_compaction=compaction if compact is None else compact,
            session_id_hint=session_id_hint,
            disable_neg_priming=disable_neg_priming,
            reqstyle_enabled=reqstyle_enabled,
            dynamic_tool_focus=dynamic_tool_focus,
        )

    cand = _measure(conv_msgs)
    if cand.wire_chars() < orig_len:
        trims.append(f"tool_descriptions: {orig_len}->{cand.wire_chars()}")
    if cand.wire_chars() <= effective_hard:
        return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    def _compute_protected(msgs: List[Dict[str, Any]]) -> Tuple[Optional[int], Optional[int], Optional[int], set[int]]:
        first_u = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), None)
        last_u = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"), None)
        last_t = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "tool"), None)
        prot = {idx for idx in (first_u, last_u, last_t) if idx is not None}
        if last_t is not None:
            lt_id = str(msgs[last_t].get("tool_call_id") or "").strip()
            for ai in range(last_t - 1, -1, -1):
                if msgs[ai].get("role") == "assistant" and msgs[ai].get("tool_calls"):
                    ids = {str(tc.get("id") or "") for tc in (msgs[ai].get("tool_calls") or ()) if isinstance(tc, dict)}
                    if not lt_id or lt_id in ids:
                        prot.add(ai)
                        break
        return first_u, last_u, last_t, prot

    first_task_cap = min(4_000, max(1_500, effective_hard // 40))
    old_tool_cap = min(2_000, max(400, effective_hard // 80))
    latest_tool_cap = min(LATEST_TOOL_MAX_CHARS, max(4_000, effective_hard // 4))
    args_cap_2c = min(8_000, max(3_000, effective_hard // 20))
    args_cap_3b = min(2_000, max(800, effective_hard // 60))
    latest_tool_cap_3b = min(12_000, max(2_000, effective_hard // 15))
    first_task_cap_3b = min(1_500, max(400, effective_hard // 100))

    # Identify sticky indices inside conv_msgs: first user task, last user prompt, latest tool_call+result pair
    first_user_idx, last_user_idx, last_tool_idx, protected = _compute_protected(conv_msgs)
    if first_user_idx is not None and first_user_idx != last_user_idx:
        raw_first = flatten_content(conv_msgs[first_user_idx].get("content"))
        if len(raw_first) > first_task_cap:
            clipped_first, note_f = _clip_with_marker(raw_first, first_task_cap, "initial_user_task")
            conv_msgs[first_user_idx]["content"] = clipped_first
            if note_f:
                trims.append(note_f)

    # Step 2: Trim older tool outputs from oldest to newest (leaving sticky latest tool output for Step 2b)
    for idx, msg in enumerate(conv_msgs):
        if msg.get("role") != "tool" or idx == last_tool_idx:
            continue
        raw = flatten_content(msg.get("content"))
        if len(raw) > old_tool_cap:
            clipped, note = _clip_with_marker(raw, old_tool_cap, f"old_tool_output[{idx}]")
            conv_msgs[idx]["content"] = clipped
            if note:
                trims.append(note)
        cand = _measure(conv_msgs)
        if cand.wire_chars() <= effective_hard:
            return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # Step 2b: Cap latest tool output at latest_tool_cap with visible marker if oversized
    if last_tool_idx is not None:
        raw_last = flatten_content(conv_msgs[last_tool_idx].get("content"))
        if len(raw_last) > latest_tool_cap:
            clipped, note = _clip_with_marker(raw_last, latest_tool_cap, "latest_tool_output")
            conv_msgs[last_tool_idx]["content"] = clipped
            if note:
                trims.append(note)
            cand = _measure(conv_msgs)
            if cand.wire_chars() <= effective_hard:
                return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # Step 2c: Clip bulky tool_call ARGUMENTS (e.g. a huge patchText the model wrote). These live in the
    # protected assistant message, so Step 3 can never drop them; without this a single big write/patch
    # call + the fixed system/tool base overflows the hard limit and the whole session dead-ends with 400.
    clipped_any = False
    for idx, msg in enumerate(conv_msgs):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            notes_c = _clip_tool_call_args(msg, args_cap_2c)
            if notes_c:
                clipped_any = True
                trims.extend(f"{n} (msg[{idx}])" for n in notes_c)
    if clipped_any:
        cand = _measure(conv_msgs)
        if cand.wire_chars() <= effective_hard:
            return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # Step 3: Drop oldest non-protected turns cleanly in pairs + ContextRecovery note
    omitted_count = 0
    while len(conv_msgs) > 1:
        drop_idx = next((i for i in range(len(conv_msgs)) if i not in protected), None)
        if drop_idx is None:
            break
        dropped = conv_msgs.pop(drop_idx)
        omitted_count += 1
        removed_ids = {
            str(tc.get("id") or "")
            for tc in (dropped.get("tool_calls") or ())
            if isinstance(tc, dict) and tc.get("id")
        }
        # Remove only matching non-protected tool outputs (never drop protected latest tool result)
        first_u_tmp, last_u_tmp, last_t_tmp, _ = _compute_protected(conv_msgs)
        filtered: List[Dict[str, Any]] = []
        orphan_count = 0
        for idx_m, m in enumerate(conv_msgs):
            if removed_ids and idx_m != last_t_tmp and m.get("role") == "tool" and str(m.get("tool_call_id") or "") in removed_ids:
                orphan_count += 1
                omitted_count += 1
                continue
            filtered.append(m)
        conv_msgs = filtered
        trims.append(f"dropped_old_turn(role={dropped.get('role')}, orphans={orphan_count})")

        first_user_idx, last_user_idx, last_tool_idx, protected = _compute_protected(conv_msgs)

        # Insert visible omitted-turns marker outside any tool_call->tool pair
        check_msgs = list(conv_msgs)
        if omitted_count > 0:
            insert_at = (first_user_idx + 1) if first_user_idx is not None else 0
            while insert_at < len(check_msgs) and check_msgs[insert_at].get("role") == "tool":
                insert_at += 1
            check_msgs.insert(insert_at, {"role": "assistant", "content": f"[omitted {omitted_count} earlier turns]"})

        cand = _measure(check_msgs)
        if cand.wire_chars() <= effective_hard:
            # Deterministic ContextRecovery check: initial/last user messages and sys context preserved
            has_last_u = last_user_idx is None or any(m.get("role") == "user" for m in check_msgs)
            if not has_last_u:
                raise BudgetError(cand.wire_chars(), effective_hard, "Context integrity check failed: last user turn lost")
            return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # Step 3b: everything droppable is gone. Re-measure WITH the visible omitted-turns marker and shrink the
    # protected content progressively (tool args -> latest tool output -> last user prompt -> first task).
    # Previously this fell straight through to the error even when the state already fit (the paradoxical
    # "13394 > 37350 chars" 400), because nothing re-checked after the earlier clips.
    def _marked(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = list(msgs)
        if omitted_count > 0:
            f_u = next((i for i, m in enumerate(out) if m.get("role") == "user"), None)
            at = (f_u + 1) if f_u is not None else 0
            while at < len(out) and out[at].get("role") == "tool":
                at += 1
            out.insert(at, {"role": "assistant", "content": f"[omitted {omitted_count} earlier turns]"})
        return out

    def _measure_marked() -> EncodedRequest:
        return _measure(_marked(conv_msgs))

    cand = _measure_marked()
    if cand.wire_chars() <= effective_hard:
        return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # (i) tighter cap on every tool_call argument string
    tight_any = False
    for idx, msg in enumerate(conv_msgs):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            notes_t = _clip_tool_call_args(msg, args_cap_3b)
            if notes_t:
                tight_any = True
                trims.extend(f"{n} (msg[{idx}])" for n in notes_t)
    if tight_any:
        cand = _measure_marked()
        if cand.wire_chars() <= effective_hard:
            return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # (ii) latest tool output down to latest_tool_cap_3b
    _, _, last_tool_now, _ = _compute_protected(conv_msgs)
    if last_tool_now is not None:
        raw_lt = flatten_content(conv_msgs[last_tool_now].get("content"))
        if len(raw_lt) > latest_tool_cap_3b:
            clipped_lt, note_lt = _clip_with_marker(raw_lt, latest_tool_cap_3b, "latest_tool_output")
            conv_msgs[last_tool_now]["content"] = clipped_lt
            if note_lt:
                trims.append(note_lt)
            cand = _measure_marked()
            if cand.wire_chars() <= effective_hard:
                return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # (iii) the last user prompt: clip to whatever room is left (never below 2K), visible marker
    _, last_user_now, _, _ = _compute_protected(conv_msgs)
    if last_user_now is not None:
        raw_lu = flatten_content(conv_msgs[last_user_now].get("content"))
        room = max(2_000, len(raw_lu) - (cand.wire_chars() - effective_hard) - 200)
        if len(raw_lu) > room:
            clipped_lu, note_lu = _clip_with_marker(raw_lu, room, "last_user_prompt")
            conv_msgs[last_user_now]["content"] = clipped_lu
            if note_lu:
                trims.append(note_lu)
            cand = _measure_marked()
            if cand.wire_chars() <= effective_hard:
                return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # (iv) the original task message down to first_task_cap_3b
    first_user_now, last_user_now2, _, _ = _compute_protected(conv_msgs)
    if first_user_now is not None and first_user_now != last_user_now2:
        raw_fu = flatten_content(conv_msgs[first_user_now].get("content"))
        if len(raw_fu) > first_task_cap_3b:
            clipped_fu, note_fu = _clip_with_marker(raw_fu, first_task_cap_3b, "initial_user_task")
            conv_msgs[first_user_now]["content"] = clipped_fu
            if note_fu:
                trims.append(note_fu)
            cand = _measure_marked()
            if cand.wire_chars() <= effective_hard:
                return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)

    # Step 4: Special safe pass for OpenCode's own Compaction summarization turn so compaction never deadlocks
    cand = _measure_marked()
    if cand.wire_chars() <= effective_hard:
        return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), compaction)
    if compaction and cand.wire_chars() > effective_hard and conv_msgs:
        last_txt = flatten_content(conv_msgs[-1].get("content"))
        budget_room = max(1000, effective_hard - 1500)
        clipped, note = _clip_with_marker(last_txt, budget_room, "compaction_payload")
        conv_msgs[-1]["content"] = clipped
        if note:
            trims.append(note)
        cand = _measure(conv_msgs, compact=True)
        return BudgetResult(cand, orig_len, cand.wire_chars(), tuple(trims), True)

    # If pinned essentials + schema still exceed hard limit, fail explicitly with HTTP 400
    raise BudgetError(
        actual_chars=cand.wire_chars(),
        limit_chars=effective_hard,
        message=(
            f"Pinned context exceeds safe wire limit ({cand.wire_chars()} > {effective_hard} chars, "
            f"target={target_chars}). Run /compact or reduce oversized prompt/tool result."
        ),
    )

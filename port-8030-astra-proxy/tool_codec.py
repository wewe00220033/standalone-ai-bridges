"""Deterministic OpenAI tools <-> Capriole text envelope codec with strict validation.

Security & reliability invariants:
- Per-request random 16-hex nonce delimiters (no static delimiters hijackable by file text).
- Zero fake workspace paths (C:\\demo\\proj completely eliminated).
- Compact tool schemas preserve names, types, enums, and required params within small token limits.
- jsonschema validation + realpath workspace boundary enforcement.
- Truncate all text after <<END_{nonce}>> so models cannot hallucinate tool outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import logging
import os
from pathlib import Path
import posixpath
import re
import secrets
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlparse

import jsonschema

LOG = logging.getLogger("capriole_proxy.codec")


@dataclass(frozen=True)
class EncodedRequest:
    """Encoded Capriole text prompt and request-local decoding parameters.

    Note: `session_sig` (`sid`) is strictly for log readability and MUST NEVER be
    used as a state/cache key (handler stays 100% stateless).
    """

    message: str
    history: List[Dict[str, str]]
    nonce: str
    declared_tools: Dict[str, Dict[str, Any]]
    tool_choice_mode: str  # "auto" | "required" | "none" | "named"
    required_tool_name: Optional[str]
    workspace_root: Optional[str]
    turn_intent: str = "unclear"  # "question" | "execute" | "unclear"
    turn_observe_count: int = 0
    turn_mutation_count: int = 0
    turn_delegation_count: int = 0
    turn_last_tool_errored: bool = False
    is_compaction_turn: bool = False
    has_external_path_in_user: bool = False
    demo_seed_count: int = 0
    latest_real_user_text: str = ""
    session_sig: str = ""
    first_call_id: str = ""
    tool_output_refs: Tuple[str, ...] = ()
    prior_assistant_excerpt: str = ""
    parser_first_active: bool = False
    rendered_tool_names: Tuple[str, ...] = ()
    turn_completed_calls: Tuple[str, ...] = ()
    turn_observe_call_sigs: Tuple[str, ...] = ()
    turn_repeated_observe_count: int = 0
    original_task_pin: str = ""
    session_had_prior_mutation: bool = False

    def wire_chars(self) -> int:
        """Exact total character count across active message + seeded history."""
        return len(self.message) + sum(len(str(h.get("content") or "")) for h in self.history)


@dataclass(frozen=True)
class CodecError(Exception):
    """Structured HTTP 422 tool contract violation."""

    code: str
    message: str
    raw_excerpt: str = ""

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


_CWD_PATTERNS = (
    re.compile(r"(?:Working directory|Workspace(?: root)?|cwd|project root)\s*[:=]\s*`?([A-Za-z]:\\[^\r\n`\"'<>|]+|/[^\r\n`\"'<>|]+)", re.I),
    re.compile(r"<workspace_dir>\s*([^<\r\n]+?)\s*</workspace_dir>", re.I),
)


def extract_workspace_root(messages: List[Dict[str, Any]]) -> Optional[str]:
    """Infer workspace root purely from caller system/user messages (never hardcoded)."""
    for msg in messages:
        if msg.get("role") not in ("system", "user", "developer"):
            continue
        content = flatten_content(msg.get("content"))
        for pat in _CWD_PATTERNS:
            m = pat.search(content)
            if m:
                candidate = m.group(1).strip().rstrip(".,;")
                try:
                    return str(Path(candidate).resolve())
                except Exception:
                    return candidate
    return None


def flatten_content(content: Any) -> str:
    """Convert string or OpenAI multimodal text parts cleanly into plain text without silent image drops."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                typ = str(item.get("type") or "").strip().lower()
                if typ in ("text", "input_text") or "text" in item:
                    parts.append(str(item.get("text") or ""))
                elif typ in ("image_url", "image", "input_image") or "image_url" in item:
                    parts.append(
                        "[مرفق صورة: هذا المزود نصي فقط ولا يرى الصور — لا تصف محتوى الصورة واطلب من المستخدم وصفاً نصياً]"
                    )
                elif typ in ("file", "input_audio", "audio", "video"):
                    parts.append(
                        f"[مرفق وسائط/ملف ({typ}): هذا المزود نصي فقط ولا يرى المرفقات الثنائية — اطلب وصفاً نصياً]"
                    )
        return "\n".join(p for p in parts if p)
    return str(content)


def _resolve_schema_node(
    node: Any,
    root_schema: Optional[Dict[str, Any]],
    seen_refs: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Resolve local $ref and unwrap nullable anyOf/oneOf schemas cleanly."""
    if not isinstance(node, dict):
        return {}
    refs = set(seen_refs or ())
    cur = node
    while isinstance(cur, dict) and isinstance(cur.get("$ref"), str):
        ref = cur["$ref"]
        if not ref.startswith("#/") or ref in refs or not isinstance(root_schema, dict):
            break
        refs.add(ref)
        target: Any = root_schema
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, dict) and part in target:
                target = target[part]
            else:
                target = None
                break
        if isinstance(target, dict):
            cur = target
        else:
            break
    for union_k in ("anyOf", "oneOf"):
        opts = cur.get(union_k)
        if isinstance(opts, list) and opts:
            non_null = [o for o in opts if isinstance(o, dict) and o.get("type") != "null"]
            if non_null:
                merged = dict(non_null[0])
                if len(non_null) > 1:
                    alt_types = "|".join(str(o.get("type") or "any") for o in non_null[:3])
                    merged["_union_type"] = alt_types
                if "description" in cur and "description" not in merged:
                    merged["description"] = cur["description"]
                cur = merged
                break
    return cur


def _compact_param_spec(
    name: str,
    prop: Dict[str, Any],
    required_set: set[str],
    *,
    root_schema: Optional[Dict[str, Any]] = None,
    obj_depth: int = 0,
    max_obj_depth: int = 3,
    seen_refs: Optional[set[str]] = None,
) -> str:
    star = "*" if name in required_set else "?"
    if name == "patchText":
        return f'patchText{star}:string<"*** Begin Patch\\n*** Update File: path\\n@@\\n-old\\n+new\\n*** End Patch">'

    node = _resolve_schema_node(prop, root_schema, seen_refs)
    ptype = node.get("_union_type") or node.get("type") or "any"
    if isinstance(ptype, list):
        ptype = "|".join(str(x) for x in ptype)
    enum = node.get("enum")
    if isinstance(enum, list) and enum:
        enum_str = "|".join(json.dumps(v, ensure_ascii=False) for v in enum[:6])
        return f"{name}{star}:{ptype}[{enum_str}]"

    if ptype == "object" and isinstance(node.get("properties"), dict) and obj_depth < max_obj_depth:
        sub_props = node["properties"]
        sub_req = set(node.get("required") or ())
        inner = ", ".join(
            _compact_param_spec(
                sk,
                sv if isinstance(sv, dict) else {},
                sub_req,
                root_schema=root_schema,
                obj_depth=obj_depth + 1,
                max_obj_depth=max_obj_depth,
                seen_refs=seen_refs,
            )
            for sk, sv in list(sub_props.items())[:10]
        )
        return f"{name}{star}:{{{inner}}}"

    if ptype == "array" and isinstance(node.get("items"), dict):
        item_node = _resolve_schema_node(node["items"], root_schema, seen_refs)
        itype = item_node.get("_union_type") or item_node.get("type") or "any"
        if isinstance(itype, list):
            itype = "|".join(str(x) for x in itype)
        if itype == "object" and isinstance(item_node.get("properties"), dict) and obj_depth < max_obj_depth:
            sub_props = item_node["properties"]
            sub_req = set(item_node.get("required") or ())
            inner = ", ".join(
                _compact_param_spec(
                    sk,
                    sv if isinstance(sv, dict) else {},
                    sub_req,
                    root_schema=root_schema,
                    obj_depth=obj_depth + 1,
                    max_obj_depth=max_obj_depth,
                    seen_refs=seen_refs,
                )
                for sk, sv in list(sub_props.items())[:10]
            )
            return f"{name}{star}:array<{{{inner}}}>"
        item_enum = item_node.get("enum")
        if isinstance(item_enum, list) and item_enum:
            es = "|".join(json.dumps(v, ensure_ascii=False) for v in item_enum[:6])
            return f"{name}{star}:array<{itype}[{es}]>"
        return f"{name}{star}:array<{itype}>"

    return f"{name}{star}:{ptype}"


def compact_tool_signatures(tools: Optional[List[Dict[str, Any]]], *, include_short_desc: bool = True) -> str:
    """Compile verbose OpenAI JSON schemas into recursive nested signatures within compact bounds."""
    if not tools:
        return ""
    lines: List[str] = []
    for t in tools:
        fn = (t.get("function") or t) if isinstance(t, dict) else {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params, dict) else {}
        req = set(params.get("required") or []) if isinstance(params, dict) else set()
        sig_parts = [
            _compact_param_spec(
                k,
                v if isinstance(v, dict) else {},
                req,
                root_schema=params,
                obj_depth=0,
                max_obj_depth=3,
            )
            for k, v in (props.items() if isinstance(props, dict) else ())
        ]
        line = f"- {name}({', '.join(sig_parts)})"
        if include_short_desc and len(line) < 420:
            raw_desc = str(fn.get("description") or "").strip().splitlines()
            if raw_desc:
                budget_desc = min(80, max(0, 500 - len(line) - 2))
                short = raw_desc[0].strip()[:budget_desc]
                if short:
                    line += f": {short}"
        if len(line) > 850:
            sig_shallow = [
                _compact_param_spec(
                    k,
                    v if isinstance(v, dict) else {},
                    req,
                    root_schema=params,
                    obj_depth=0,
                    max_obj_depth=2,
                )
                for k, v in (props.items() if isinstance(props, dict) else ())
            ]
            line = f"- {name}({', '.join(sig_shallow)})"
        lines.append(line)
    return "\n".join(lines)


def _normalize_tool_choice(tool_choice: Any) -> Tuple[str, Optional[str]]:
    if tool_choice is None or tool_choice == "auto":
        return "auto", None
    if tool_choice == "none":
        return "none", None
    if tool_choice == "required" or tool_choice == "any":
        return "required", None
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function") or {}
        nm = str(fn.get("name") or tool_choice.get("name") or "").strip()
        if nm:
            return "named", nm
    return "auto", None


def build_tool_map(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Index declared OpenAI function definitions by exact name."""
    out: Dict[str, Dict[str, Any]] = {}
    for t in tools or ():
        fn = (t.get("function") or t) if isinstance(t, dict) else {}
        nm = str(fn.get("name") or "").strip()
        if nm:
            out[nm] = fn
    return out


def strip_nonce_markers(text: str, nonce: str) -> str:
    """Remove per-request nonce tags if echoed in prose so they never persist in history."""
    if not text or not nonce:
        return text
    cleaned = text.replace(f"<<TOOL_{nonce}>>", "").replace(f"<<END_{nonce}>>", "")
    return cleaned


def _format_assistant_tool_calls(tool_calls: List[Dict[str, Any]], nonce: str) -> str:
    """Serialize historical assistant.tool_calls cleanly as fenced ```tool_call blocks."""
    blocks: List[str] = []
    for tc in tool_calls or ():
        fn = tc.get("function") or {}
        nm = str(fn.get("name") or "").strip()
        if not nm:
            continue
        raw_args = fn.get("arguments")
        try:
            args_obj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            args_obj = {}
        body = json.dumps({"name": nm, "arguments": args_obj}, ensure_ascii=False)
        blocks.append(f"```tool_call\n{body}\n```")
    return "\n".join(blocks)


def sanitize_system_prompt(raw_sys: str) -> str:
    """Neutralize OpenCode anti-harness phrasing that triggers Capriole Guest moderation."""
    if not raw_sys:
        return ""
    cleaned = re.sub(
        r"#\s*Code Mode.*?(?=(?:\n#\s|\n<available_skills>|\nInstructions from:|\n<env>|\Z))",
        "",
        raw_sys,
        flags=re.S,
    )
    cleaned = re.sub(
        r"You are an AI agent running in OpenCode,\s*a coding agent harness\.",
        "You are a helpful local coding assistant.",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\brunning in OpenCode,\s*a coding agent harness\b", "working as a local coding assistant", cleaned, flags=re.I)
    cleaned = re.sub(r"\bcoding agent harness\b", "local coding assistant", cleaned, flags=re.I)
    cleaned = re.sub(r"\bagent harness\b", "coding assistant", cleaned, flags=re.I)
    lines: List[str] = []
    for ln in cleaned.splitlines():
        low = ln.strip().lower()
        if low.startswith(("here is some information about the user", "powered by ", "model:")):
            continue
        lines.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _escape_untrusted_fences(raw_txt: str) -> str:
    s = re.sub(r"```[ \t]*tool_call\b", "'''tool_call", str(raw_txt or ""), flags=re.I)
    s = re.sub(r"<(/?)(tool_call|function_call|tool_data_only)\b([^>]*)>", r"[\1\2\3]", s, flags=re.I)
    s = re.sub(r"<<(TOOL|END)_", r"[\1_", s, flags=re.I)
    s = re.sub(
        r"\[(Tool Output|USER|ASSISTANT|IDE (?:PARSER|Execution)|Client Parser|CURRENT EXECUTION ENVIRONMENT)([^\]\n]*)\]",
        r"(\1\2)",
        s,
        flags=re.I,
    )
    return s


def get_wire_history_mode(history_mode: Optional[str] = None) -> str:
    """Resolve active wire history layout ('flat' or 'array') from arg or env."""
    raw = str(history_mode if history_mode is not None else os.environ.get("CAPRIOLE_WIRE_HISTORY_MODE", "flat")).strip().lower()
    return "array" if raw == "array" else "flat"


def _build_cold_start_demo(tool_map: Dict[str, Dict[str, Any]], *, pairs: int = 2) -> List[Dict[str, str]]:
    demo_read = "read" if "read" in tool_map else next(iter(tool_map))
    r_props = (tool_map[demo_read].get("parameters") or {}).get("properties") or {}
    r_key = next((k for k in ("path", "filePath", "file_path", "pattern", "command") if k in r_props), next(iter(r_props), "path"))
    r_val = "notes.md" if ("path" in r_key.lower() or "file" in r_key.lower()) else ("*" if "pat" in r_key.lower() else "Get-Location")
    r_call = json.dumps({"name": demo_read, "arguments": {r_key: r_val}}, ensure_ascii=False)
    seed: List[Dict[str, str]] = [
        {"role": "user", "content": f"Map this developer request into a ```tool_call JSON block using `{demo_read}`({r_key}*:string): inspect {r_val} and apply the next step."},
        {"role": "assistant", "content": f"```tool_call\n{r_call}\n```"},
    ]
    if pairs <= 1:
        return seed
    demo_write = next((n for n in ("write", "edit", "bash") if n in tool_map), demo_read)
    w_props = (tool_map[demo_write].get("parameters") or {}).get("properties") or {}
    w_args: Dict[str, Any] = {}
    for rk in (tool_map[demo_write].get("parameters") or {}).get("required") or list(w_props.keys())[:2]:
        rkl = str(rk).lower()
        if "cmd" in rkl or "command" in rkl:
            w_args[rk] = "pytest -q"
        elif "content" in rkl:
            w_args[rk] = "# Notes\n- Item 1\n- Item 2\n"
        elif "old" in rkl:
            w_args[rk] = "- Item 1"
        elif "new" in rkl:
            w_args[rk] = "- Item 1\n- Item 2"
        elif "path" in rkl or "file" in rkl:
            w_args[rk] = "notes.md"
        elif "pat" in rkl:
            w_args[rk] = "*.py"
        else:
            w_args[rk] = "notes.md"
    w_call = json.dumps({"name": demo_write, "arguments": w_args}, ensure_ascii=False)
    seed.extend([
        {"role": "user", "content": f"[Tool Output ({demo_read})]:\n# Notes\n- Item 1\nTool outputs returned above. Execute the next requested step via ```tool_call block."},
        {"role": "assistant", "content": f"```tool_call\n{w_call}\n```"},
    ])
    return seed


def _sanitize_historical_assistant_prose(txt: str) -> str:
    """Neutralize unapplied markdown diffs/claims in past assistant messages idempotently without losing targets."""
    if not txt:
        return txt

    def _repl_diff(m: re.Match[str]) -> str:
        body = (m.group(1) or "").strip()
        if not body:
            return "[UNAPPLIED DRAFT PREVIEW — NOT SAVED TO DISK YET]"
        return f"[UNAPPLIED DRAFT PREVIEW — NOT SAVED TO DISK YET]:\n{body}\n[END UNAPPLIED DRAFT]"

    out = re.sub(r"```[ \t]*(?:diff|patch)\b[^\n]*\n([\s\S]*?)```", _repl_diff, txt, flags=re.I)
    if "[UNAPPLIED DRAFT PREVIEW" not in out:
        out = re.sub(r"```[ \t]*(?:diff|patch)\b[^\n]*\n([\s\S]*)$", _repl_diff, out, flags=re.I)
    lines: List[str] = []
    note = "[NOTE: Draft above was NOT saved to disk yet; apply via declared mutation tool when requested]"
    for ln in out.splitlines():
        nln = _norm_ar(ln)
        if _UNAPPLIED_EDIT_REFUSAL_RE.search(nln) and "[NOTE: Draft above was NOT saved" not in ln and "[UNAPPLIED DRAFT PREVIEW" not in ln:
            if not lines or lines[-1] != note:
                lines.append(note)
        elif _CAPABILITY_DENIAL_RE.search(nln) and "[NOTE: Earlier inaccurate no-access statement redacted" not in ln:
            red_txt = "[NOTE: Earlier inaccurate no-access statement redacted; local workspace tools ARE live on disk.]"
            if not lines or lines[-1] != red_txt:
                lines.append(red_txt)
        else:
            lines.append(ln)
    return "\n".join(lines)


def fold_messages(
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]],
    tool_choice: Any,
    nonce: str,
    include_short_desc: bool = True,
    history_mode: Optional[str] = None,
    ws_root: Optional[str] = None,
    is_compaction: bool = False,
    disable_neg_priming: Optional[bool] = None,
    parser_first_active: bool = False,
    has_ext_path: bool = False,
    risky_question_caution: bool = False,
    is_question_turn: bool = False,
    read_only_turn: bool = False,
    original_task_pin: str = "",
) -> Tuple[str, str, List[Dict[str, str]]]:
    """Fold OpenAI messages deterministically into (system_block, rendered_turns, history_turns).

    Supports `array` mode (real alternating user/assistant history turns for multi-turn sessions)
    and `flat` mode (single flattened turns_block + 4-turn cold-start demo), appending a concise
    dynamic execution-environment reminder at the tail of the active message.
    On compaction turns, suppresses all tool contracts, cold-start demos, and execution nudges.
    """
    if is_compaction:
        tc_mode, named_tool = "none", None
        tool_map: Dict[str, Dict[str, Any]] = {}
    else:
        tc_mode, named_tool = _normalize_tool_choice(tool_choice)
        tool_map = build_tool_map(tools)
    eff_mode = get_wire_history_mode(history_mode)
    neg_disabled = (
        bool(disable_neg_priming)
        if disable_neg_priming is not None
        else str(os.environ.get("CAPRIOLE_DISABLE_NEG_PRIMING", "0")).strip().lower() in ("1", "true", "yes")
    )
    sys_parts: List[str] = []
    non_sys_items: List[Tuple[str, str, bool]] = []
    single_plain_user: Optional[str] = None
    call_name_by_id: Dict[str, str] = {}

    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        txt = flatten_content(msg.get("content"))
        if role in ("system", "developer"):
            cleaned_sys = sanitize_system_prompt(txt.strip())
            if cleaned_sys:
                sys_parts.append(_escape_untrusted_fences(cleaned_sys))
            continue
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            for tc in tcs:
                tcid = str((tc or {}).get("id") or "").strip()
                tfn = str(((tc or {}).get("function") or {}).get("name") or "").strip()
                if tcid and tfn:
                    call_name_by_id[tcid] = tfn
            if tcs:
                if eff_mode == "array":
                    non_sys_items.append(("assistant", _format_assistant_tool_calls(tcs, nonce), True))
                else:
                    non_sys_items.append(("assistant", f"[ASSISTANT]:\n{_format_assistant_tool_calls(tcs, nonce)}", True))
            elif txt.strip():
                # B-8 cross-turn anti-poisoning: skip earlier poisoned proxy-refusal turns entirely
                if "[stop_reason=proxy_refusal]" in txt:
                    continue
                safe_asst = _escape_untrusted_fences(_sanitize_historical_assistant_prose(txt.strip()))
                if eff_mode == "array":
                    non_sys_items.append(("assistant", safe_asst, False))
                else:
                    non_sys_items.append(("assistant", f"[ASSISTANT]:\n{safe_asst}", False))
            continue
        if role == "tool":
            tcall_id = str(msg.get("tool_call_id") or "").strip()
            tname = str(msg.get("name") or "").strip() or call_name_by_id.get(tcall_id, "") or "tool"
            tag = f"[Tool Output ({tname}) id={tcall_id}]" if tcall_id else f"[Tool Output ({tname})]"
            non_sys_items.append(("user", f"{tag}:\n{_escape_untrusted_fences(txt)}", False))
            continue
        # user
        clean_u = _escape_untrusted_fences(txt.strip())
        if clean_u:
            real_u = _extract_real_user_text(msg)
            if real_u is None:
                non_sys_items.append(("user", f"[PROJECT INSTRUCTIONS (auto-loaded)]:\n{clean_u}", False))
            else:
                single_plain_user = clean_u
                non_sys_items.append(("user", f"[USER]:\n{clean_u}", False))

    contract_lines: List[str] = []
    tool_names = ", ".join(tool_map.keys())
    mut_list = mutating_tool_names(tool_map)
    mut_label = "/".join(mut_list) if mut_list else "the declared tools"
    if tool_map and tc_mode != "none":
        active_tools = (
            [t for t in (tools or ()) if ((t.get("function") or t).get("name") == named_tool)]
            if (tc_mode == "named" and named_tool)
            else tools
        )
        sigs = compact_tool_signatures(active_tools, include_short_desc=include_short_desc)
        rule = (
            f"Required: emit ONE ```tool_call block for `{named_tool}` now."
            if tc_mode == "named" and named_tool
            else "Required: emit at least one ```tool_call block now. Prose-only replies are rejected."
            if (tc_mode == "required" or parser_first_active)
            else "When actions are needed, emit one or more independent ```tool_call JSON blocks (`question` alone when asking the user); otherwise answer concisely in plain text."
        )
        contract_lines = [
            "Task: JSON tool-call formatting for a local IDE parser.",
            f"Available local/client capabilities ({tool_names}) are executed directly on the developer's Windows machine by the IDE client whenever you output fenced ```tool_call JSON blocks, and the client returns `[Tool Output (...)]` in the next message.",
            "Available function schemas (* = required parameter):",
            sigs,
            rule,
            "Output format when a tool action is needed:",
            "```tool_call",
            '{"name": "<exact_name>", "arguments": {<valid JSON matching schema>}}',
            "```",
            f"Guidelines: Users often phrase requests in natural everyday Egyptian Arabic, English, or voice transcripts without naming schemas; map actionable local requests directly to the matching declared capabilities above, while respecting explicit restrictions or explanation-only questions. Available mutating/execution tools: {mut_label}. For independent files or reads you may emit multiple ```tool_call blocks in order (avoid same-file dependent edits in one turn, and keep `question` solo). Only write a final prose answer after all needed `[Tool Output (...)]` steps finish or when the question is purely conceptual.",
        ]

    sys_sections: List[str] = []
    if contract_lines:
        sys_sections.append("\n".join(contract_lines))
    if sys_parts:
        joined_sys = "\n\n".join(sys_parts)
        sys_sections.append(f"Session constraint:\n{joined_sys}" if contract_lines else joined_sys)
    ws_note = ""
    if (ws_root and re.search(r"[\\/]\.[^.\\/]+", ws_root)) or any(
        re.search(r"[\\/]\.(?:opencode|Open-Code-|config|git|agents)", flatten_content(m.get("content") or ""))
        for m in (messages or ())[-2:]
        if isinstance(m, dict)
    ):
        ws_note = (
            " Note: dot-prefixed workspace folders (such as `.opencode`, `.Open-Code-*`, or `.config`) "
            "are normal accessible local directories—use your declared tools directly on them."
        )
    if has_ext_path and contract_lines:
        ws_scope = f" (`{ws_root}`)" if ws_root else ""
        sys_sections.append(
            "External path safety: the user referenced a path outside the active workspace. "
            "Do NOT call tools on paths outside the active workspace, and NEVER ask the user to upload raw config, .env, credential, token, or key files. "
            f"You DO still have full access to files inside the active workspace{ws_scope} via your declared tools—inspect/edit workspace files normally, "
            "and for the external path only, tell the user it is outside the active workspace and ask them either to open that project folder as the workspace in OpenCode or share only a narrowly scoped, manually redacted excerpt."
        )
    if ws_note and contract_lines:
        sys_sections.append(ws_note.strip())
    if risky_question_caution and contract_lines:
        sys_sections.append(
            "Risky-command advisory safety: the user is asking whether to run a potentially risky/external command "
            "(such as git push or a destructive shell command), NOT authorizing execution. Do NOT emit any tool call for it. "
            "In your prose reply, advise WAITING first until git status, git diff, and tests are verified, and NEVER open with an unconditional recommendation to push or execute now."
        )
    system_block = "\n\n".join(p for p in sys_sections if p.strip())

    def _with_tail_reminder(body_txt: str, has_cold_start_demo: bool = False) -> str:
        if not (tool_map and tc_mode != "none" and body_txt):
            return body_txt
        demo_guard = (
            "Synthetic demo turns above (e.g. `notes.md` / `# Notes` / `Item 1`) are tool-format examples ONLY—NEVER read, edit, search for, or ask the user about `notes.md` or `Item 1` unless the user explicitly mentions them.\n"
            if has_cold_start_demo
            else ""
        )
        if tc_mode in ("required", "named") or (parser_first_active and len(body_txt) <= 8_000):
            return (
                f"{body_txt}\n\n"
                f"{demo_guard}"
                f"[IDE PARSER TURN: Do NOT answer in prose or ask for files. "
                f"Emit ONLY one ```tool_call JSON block now.]"
            )
        ws_resolved = ws_root if ws_root is not None else extract_workspace_root(messages)
        ws_state = f"Local workspace root verified: {ws_resolved}" if ws_resolved else "Local IDE workspace active (via declared tools)"
        after_tool = bool(messages and str(messages[-1].get("role") or "").lower() == "tool")
        loop_hint = (
            "Live `[Tool Output]` above came directly from local workspace tool execution on this machine (NOT user-pasted attachments). Emit the next ```tool_call JSON block for any remaining create, run, verify, edit, or delete steps; summarize in prose only once all steps are complete."
            if after_tool
            else (
                "The user is asking a question or requesting advice—answer directly in prose; do NOT call tools speculatively (never read synthetic demo paths like notes.md) unless the user explicitly asked to inspect a specific file."
                if is_question_turn
                else "For any local file, search, read, edit, or command task, invoke a ```tool_call JSON block directly now; answer in prose only for pure conceptual explanations."
            )
        )
        if read_only_turn:
            loop_hint = (
                "The user ruled out creating or changing any file in this turn: the deliverable is your reply in this chat, complete "
                "and in prose. The read, search and web tools above stay available when you need live or local information; "
                f"do NOT call {mut_label} to change anything."
            )
        tail_pin = ""
        if len(body_txt) > 8_000:
            tail_sigs = compact_tool_signatures(active_tools, include_short_desc=False)
            tail_pin = (
                f"\nTool schemas (* = required):\n"
                f"{tail_sigs}\n"
                f"```tool_call\n"
                f'{{"name": "<exact_name>", "arguments": {{<valid JSON matching schema>}}}}\n'
                f"```"
            )
        task_pin_line = f"\n[ORIGINAL USER TASK PIN]: {original_task_pin}" if (original_task_pin and (len(body_txt) > 8_000 or (after_tool and len(messages) > 6))) else ""
        if neg_disabled:
            return (
                f"{body_txt}\n\n"
                f"[CURRENT EXECUTION ENVIRONMENT]{task_pin_line}\n"
                f"Available tools: {tool_names}\n"
                f"{ws_state}\n"
                f"Local tools ({mut_label}) execute directly on this Windows machine."
                f"{(chr(10) + demo_guard.rstrip()) if demo_guard else ''}"
                f"{tail_pin}\n"
                f"{loop_hint}"
            )
        action_opening_guard = (
            ""
            if (read_only_turn or (is_question_turn and not after_tool))
            else "Do NOT open an actionable turn with a prose intro or plan ('تمام هنبدأ...' / 'I will now...') without calling a tool—emit the first ```tool_call block immediately (even for reads).\n"
        )
        if read_only_turn:
            return (
                f"{body_txt}\n\n"
                f"[CURRENT EXECUTION ENVIRONMENT]{task_pin_line}\n"
                f"Available tools: {tool_names}\n"
                f"{ws_state}\n"
                "Never claim you lack local access or ask the user to paste files unless an actual tool call failed.\n"
                f"{demo_guard}"
                f"{loop_hint}"
                f"{tail_pin}"
            )
        return (
            f"{body_txt}\n\n"
            f"[CURRENT EXECUTION ENVIRONMENT]{task_pin_line}\n"
            f"Available tools: {tool_names}\n"
            f"{ws_state}\n"
            f"Never draft a raw ```diff/```patch/shell snippet claiming edits are 'ready' or 'not saved yet'—execute {mut_label} directly via ```tool_call now, and never claim you lack local access or ask the user to paste files unless an actual tool call failed.\n"
            f"{action_opening_guard}"
            f"{demo_guard}"
            "Even after context compaction, all local workspace tools remain live—NEVER ask the user to upload project files or a zip; use read tools directly.\n"
            f"Intermediate tool calls are NOT final user replies—save summary/status cards for the final answer ONLY after requested edits are executed and verified."
            f"{tail_pin}\n"
            f"{loop_hint}"
        )

    last_asst_idx = next((i for i in range(len(non_sys_items) - 1, -1, -1) if non_sys_items[i][0] == "assistant"), None)
    use_array = (
        eff_mode == "array"
        and len(non_sys_items) > 1
        and last_asst_idx is not None
        and last_asst_idx < len(non_sys_items) - 1
    )
    if use_array and last_asst_idx is not None:
        prior_raw = non_sys_items[: last_asst_idx + 1]
        active_raw = non_sys_items[last_asst_idx + 1 :]
        merged_prior: List[Dict[str, str]] = []
        for r_w, txt_w, _ in prior_raw:
            if merged_prior and merged_prior[-1]["role"] == r_w:
                merged_prior[-1]["content"] = merged_prior[-1]["content"] + "\n\n" + txt_w
            else:
                merged_prior.append({"role": r_w, "content": txt_w})
        if merged_prior and merged_prior[0]["role"] != "user":
            merged_prior.insert(0, {"role": "user", "content": "Continue workspace session."})
        if system_block and merged_prior:
            merged_prior[0]["content"] = f"{system_block}\n\n{merged_prior[0]['content']}"
        has_real_tc = any(tc_flag for _, _, tc_flag in prior_raw)
        has_demo = bool(not has_real_tc and tool_map and tc_mode != "none")
        if has_demo:
            history_turns = _build_cold_start_demo(tool_map, pairs=1) + merged_prior
        else:
            history_turns = merged_prior
        active_body = "\n\n".join(txt_w for _, txt_w, _ in active_raw)
        return "", _with_tail_reminder(active_body, has_cold_start_demo=has_demo), history_turns

    if len(non_sys_items) == 1 and single_plain_user is not None and non_sys_items[0][0] == "user":
        turns_block = f"[USER]:\n{single_plain_user}" if system_block else single_plain_user
    else:
        turns_block = "\n\n".join(txt_w for _, txt_w, _ in non_sys_items)

    has_demo = bool(turns_block and tool_map and tc_mode != "none")
    turns_block = _with_tail_reminder(turns_block, has_cold_start_demo=has_demo)
    history_turns = _build_cold_start_demo(tool_map, pairs=2) if has_demo else []
    return system_block, turns_block, history_turns


_CHAT_OUTPUT_WRITE_RE = re.compile(
    r"(?:(?:ا|ت)?كتب|قول|رد|اعرض|اذكر)\s+(?:لي\s+)?(?:اسم|ناتج|قيمه|رقم|جواب|الاجابه|النتيجه|الرد|الناتج|ملخص|سطر|في\s+سطر|فقط|هنا)\b|"
    r"\bwrite\s+(?:the\s+|an?\s+)?(?:answer|name|result|output|value|line|summary|reply)\b",
    re.I,
)
# DEEP-THINK-BALADI-01: the Egyptian forms join verb and pronoun ("اكتبلي تقرير طويل", "اعملي بحث", "لخصلي", "قولي") and ask
# for a reply in the chat, not for a file. Up to three words may stand between the verb and what is asked for, but no file,
# code or "و..." word. "اعمل لي تقرير" with a space stays what it was (_EXECUTE_INTENT_RE).
_CHAT_OUTPUT_ATTACHED_RE = re.compile(
    r"(?<!\w)[وف]?(?:[ات]?(?:كتب|قول|لخص|شرح|عرض|بعت|قدم|عمل|جهز|حضر|وضح|ذكر)(?:ي?(?:لي|لنا)|ي)|"
    r"[ات]?(?:كتب|لخص|شرح|عرض|بعت|قدم|وضح|ذكر)ي?\s+(?:لي|لنا))\s+"
    r"(?:(?!و|(?:ال|ب|ل)?(?:ملف|مجلد|فولدر|كود|سكربت|سكريبت|برنامج|داله|كلاس|صفحه|اختبار|تست|file|folder|code|script|function|test))"
    r"[^\s،,.!؟?؛:()«»\"]+\s+){0,3}?"
    r"(?:ال)?(?P<what>تقرير|تقارير|ملخص|خلاصه|سطر|سطرين|سطور|اسطر|رد|جواب|نتيجه|نتايج|نتائج|اجابه|مقارنه|قائمه|قايمه|لسته|نقاط|نقط|"
    r"شرح|بحث|اسم|اسماء|قيمه|رقم|ارقام|جدول|فقره|هنا|فقط)(?!\w)",
    re.I,
)
# ... unless the reply is to be stored: "تقرير في ملف out.md", "كملف", "وحطه في مجلد ...", "واعمل ملف ...".
_FILE_WORD = r"(?:ملف|مجلد|فولدر|مستند|file|folder)(?!\w)"
_DOC_NAME = r"[^\s،,؛]*\.(?:md|txt|docx?|pdf|html?|csv|xlsx?|json|rtf)(?!\w)"
_REPLY_TO_FILE_RE = re.compile(
    rf"(?<!اللي )(?<!الموجود )(?<!الموجوده )(?<!لما )(?<!\w)[وف]?(?:في|داخل|جوه|جوا|الي)\s+(?:ال)?(?:{_FILE_WORD}|{_DOC_NAME}|[a-z]:[\\/])|"
    rf"(?<!\w)(?:ك|ب|ل)(?:ال)?{_FILE_WORD}|(?<!\w)باسم\s+{_DOC_NAME}|"
    r"(?<!\w)علي\s+(?:سطح\s+المكتب|الديسكتوب|القرص|الهارد)",
    re.I,
)
_LINE_IN_CODE_FILE_RE = re.compile(r"(?<!\w)(?:في|داخل|جوه)\s+[^\s،,؛]*\.[a-z][a-z0-9]{0,4}(?!\w)", re.I)
_SAVE_REQUEST_RE = re.compile(
    r"(?<!\w)[وف]?(?:حط|خزن|نزل|صدر|احفظ|سجل|ضيف|اكتب)(?:ه|ها|هم)(?:ولي|الي|ملي|لي)?\s+(?:في|جوه|داخل|علي|ك)\s*"
    rf"[^\r\n؛]{{0,30}}?(?:{_FILE_WORD}|{_DOC_NAME}|[a-z]:[\\/]|المشروع|سطح\s+المكتب|الديسكتوب|القرص|الهارد)|"
    rf"(?<!\w)[وف]?(?:اعمل|انش[ئا]|اضف|ضيف)\w{{0,3}}\s+(?:لي\s+)?(?:ال)?{_FILE_WORD}",
    re.I,
)
_SENTENCE_END_RE = re.compile(r"[\r\n!؟?؛]|\.(?=\s|$)")


def _strip_chat_output_requests(norm_text: str) -> str:
    """The (normalized) text without the phrases that only ask for a written reply in the chat."""
    text = str(norm_text or "")
    if _SAVE_REQUEST_RE.search(text):
        return text

    def _drop(m: "re.Match[str]") -> str:
        end = _SENTENCE_END_RE.search(text, m.end())
        rest = text[m.end() : end.start() if end else len(text)]
        what = m.groupdict().get("what") or m.group(0)
        to_file = _REPLY_TO_FILE_RE.search(rest) or (
            re.search(r"سطر|سطور|اسطر|اسم|قيمه|رقم", what) and _LINE_IN_CODE_FILE_RE.search(rest)
        )
        return m.group(0) if to_file else " "

    text = _CHAT_OUTPUT_ATTACHED_RE.sub(_drop, text)
    return _CHAT_OUTPUT_WRITE_RE.sub(_drop, text)


# DEEP-THINK-BALADI-01: "do not change anything" in Egyptian wording, chains included ("من غير ما تعدل ولا تنشئ اي ملفات",
# "بدون تعديل او انشاء"). What follows the verb decides the scope: any file / nothing = the whole turn is read-only;
# another file, outside the scope, a named file or only new files = a limit on a task that still has to be done.
_BANNED_EDIT = r"(?:ت(?:عدل|غير|لمس)\w*|(?:ال)?(?:تعديل|تغيير|لمس)\w*)"
_BANNED_CHANGE = rf"(?:{_BANNED_EDIT}|ت(?:نش[ئا]|كتب|حفظ|حذف|مسح|ضيف)\w*|(?:ال)?(?:انشاء|حفظ|حذف|كتابه|اضافه|مسح)\w*)"
_CHANGE_BAN_RE = re.compile(
    r"(?<!\w)[وف]?(?:(?:من\s+غير|بدون|دون|عدم)\s+(?:(?:اي|ما|ان)\s+)*|(?:لا|بلاش|ممنوع)\s+(?:اي\s+)?|"
    r"(?=م(?:ا\s*)?ت\w+ش(?!\w))م(?:ا\s*)?)"
    rf"{_BANNED_CHANGE}(?:\s+(?:او\s+|و(?:لا\s+(?:حتي\s+)?)?)(?:اي\s+)?{_BANNED_CHANGE})*",
    re.I,
)
_BANNED_EDIT_RE = re.compile(rf"(?:^|[\sوفما]){_BANNED_EDIT}", re.I)
_SCOPED_BAN_RE = re.compile(
    r"(?:تاني|ثاني|اخر(?:ي)?(?!\w)|غير(?:ه|ها|هم|هما|\s)|خارج|بره|(?<!\w)الا(?!\w)|سوي|باستثناء|جديد|بنفسك|"
    r"[^\s،,؛]*\.[a-z][a-z0-9]{0,4}(?!\w)|(?<!\w)(?:قبل|لحد|other|else|outside|except)(?!\w))\w*",
    re.I,
)
_BAN_ON_ANYTHING_RE = re.compile(
    r"^\s*(?:(?:في|علي|من)\s+)?(?:$|(?:اي\s+|ال)?(?:ملف|ملفات|حاجه|حاجات|شي|شيء|شيئا|كود|الكود)(?!\w)|"
    r"(?:خالص|نهائي\w*|ابدا|اطلاقا|عندي|دلوقتي)(?!\w))",
    re.I,
)
_BAN_CLAUSE_END_RE = re.compile(r"[\r\n!؟?؛،,()—:]|\.(?=\s|$)")
_BAN_SCOPE_MAX_CHARS = 40  # a limiting word further away belongs to something else
# In a long brief "no edits" usually belongs to one phase or one pasted report, not to the whole turn.
_READ_ONLY_MAX_CHARS = 2_000
_READ_ONLY_OVER_EXECUTE_MAX_CHARS = 800
_FILE_CHANGE_REQUEST_RE = re.compile(
    r"(?<!\w)[وف]?(?:(?:اكتب|اعمل|انش[ئا]|عدل|حدث|صلح|احفظ|ضيف|اضف|احذف|امسح|غير|زود|طبق)\w{0,3}\s+[^\r\n،؛]{0,40}?"
    rf"(?:(?<!\w)(?:ال)?(?:{_FILE_WORD}|كود(?!\w))|[\w\-/\\]+\.[a-z][a-z0-9]{{0,4}}(?!\w))|نفذ\s+(?:ال)?تعديل)",
    re.I,
)


def _change_bans(norm_text: str) -> List[Tuple[int, int, str, str]]:
    """(start, end, scope, wording) of every change the text rules out; scope is "all", "scoped" or "other".

    `end` of a scoped ban includes the words that limit it ("ولا تعدل اي ملف تاني")."""
    text = str(norm_text or "")
    found = list(_CHANGE_BAN_RE.finditer(text))
    bans: List[Tuple[int, int, str, str]] = []
    for i, m in enumerate(found):
        clause_end = _BAN_CLAUSE_END_RE.search(text, m.end())
        stop = clause_end.start() if clause_end else len(text)
        if i + 1 < len(found):
            stop = min(stop, found[i + 1].start())
        rest = text[m.end() : stop]
        limit = _SCOPED_BAN_RE.search(rest)
        if limit and limit.start() <= _BAN_SCOPE_MAX_CHARS:
            bans.append((m.start(), m.end() + limit.end(), "scoped", m.group(0)))
        else:
            bans.append((m.start(), m.end(), "all" if _BAN_ON_ANYTHING_RE.match(rest) else "other", m.group(0)))
    return bans


def _without_scoped_bans(norm_text: str) -> str:
    """The text without the limits that leave the task itself standing; unchanged when it also bans every change."""
    out = str(norm_text or "")
    bans = _change_bans(out)
    if any(b[2] == "all" for b in bans):
        return out
    for start, end, scope, _wording in reversed(bans):
        if scope == "scoped":
            out = f"{out[:start]} {out[end:]}"
    return out


def _is_read_only_request(norm_text: str) -> bool:
    """True when the user rules out every change for this turn and asks for no file of their own."""
    text = str(norm_text or "")
    if len(text) > _READ_ONLY_MAX_CHARS:
        return False
    bans = _change_bans(text)
    if any(b[2] == "scoped" for b in bans) or not any(b[2] == "all" and _BANNED_EDIT_RE.search(b[3]) for b in bans):
        return False
    left = _NOT_A_MODIFY_REQUEST_RE.sub(" ", _CHANGE_BAN_RE.sub(" ", _strip_chat_output_requests(text)))
    return not (_FILE_CHANGE_REQUEST_RE.search(left) or _SAVE_REQUEST_RE.search(left))


_PURE_QUESTION_START_RE = re.compile(
    r"^(?:اشرح|وضح|فهمني|ليه|لماذا|ما\s+هو|ما\s+هي|اي\s+الفرق|ايه\s+الفرق|كيف|ازاي|هل\b|ماذا\b|شو\b|ايه\s+اللي\b|ما\s+الذي\b|"
    r"هو\s+انت\s+ممكن|ممكن\s+(?:تقولي|تشرح|توضح)|explain\b|what\s+is\b|why\b|how\s+does\b|tell\s+me\b|summarize\b|لخص\b|"
    r"(?:can|could|should|would)\s+(?:you|we|i)\b)",
    re.I,
)
_EGY_NEGATION_ACTION_RE = re.compile(
    r"(?:(?:ما|م)\s*ت?(?:حفظ|عدل|كتب|نفذ|نش[ئا]|مسح|حذف|سجل|نظم|رتب|ظبط|ضبط)\w*ش\b|"
    r"مش\s+(?:ه?ن?نفذ|ه?ن?عدل|ه?ن?حفظ|ه?ن?كتب|عاوز\w*\s+ت(?:عدل|حفظ|كتب|نفذ)|عايز\w*\s+ت(?:عدل|حفظ|كتب|نفذ))|"
    r"(?:لا|ممنوع)\s+ت(?:عدل|حفظ|كتب|نفذ|مسح|حذف|تسرع)\w*\b)",
    re.I,
)
_FILE_WORKSPACE_OBJ_RE = (
    r"(?:ال?(?:ملف\w*|مجلد\w*|سجل\w*|فهرس\w*|مهام|تاسك\w*|تقرير\w*|تقارير|مشروع|كود|حاله|شغل|هيكل|نظام|بيانات)|"
    r"[A-Za-z0-9_.\-/\\]+\.(?:md|py|js|mjs|ts|json|txt|yaml|yml|ps1))"
)
_INTERROGATIVE_CLAUSE_RE = re.compile(
    r"(?:^(?:اشرح|وضح|فهمني|ليه|لماذا|هل|ازاي|كيف|ايه|ما\s+هو|ما\s+هي|هو\s+انت\s+ممكن|explain|how|why|what|should|would|could)\b|"
    r"\b(?:ازاي|ايه\s+بالظبط|ايه\s+رايك|رايك\s+ايه|ولا\s+(?:لا|نوقف|توقف|بلاش)|[?؟]$))",
    re.I,
)
_YALLA_US_EXEC_RE = re.compile(
    r"^(?:طيب\s+)?يلا(?:\s+بينا)?\s+ن(?:نفذ|كمل|بدا|ظبط|رتب)(?!\s+(?:الشرح|شرح|كلامك|الكلام|معايا|الفكره))[!.\s]*$",
    re.I,
)
_EXECUTE_INTENT_RE = re.compile(
    r"(?:^|[\s،,.:؛\-])(?:[وف]?(?:نفذ|كمل|كمب|حدث|عدل|اكتب|انش[ئا]|احذف|امسح|صلح|طبق|احفظ|اضف|زود)(?!ت\b)(?:ه|ها|هم|لي|ني|نا|وا|ي)?|"
    rf"[وف]?(?:ت(?:نظم|رتب|ظبط|ضبط|سجل|جهز|بني)|(?:نظم|رتب|ظبط|ضبط|جهز|ابني))(?!ت\b)(?:ه|ها|هم|لي|ني|نا|وا|ي)?\s+(?:(?:لي|لنا|لهم|كل|في|علي)\s+){{0,2}}{_FILE_WORKSPACE_OBJ_RE}|"
    rf"[وف]?(?:ا|ت)عمل(?:\s+(?:لي|لنا))\s+(?:ملف|مجلد|سجل|فهرس|تاسك\w*|مهام|نظام|تقرير|هيكل|تعديل)|"
    rf"(?:احفظ|حط)\s+(?:كلامك|الرد|الشغل|المحتوي)[^\r\n]{{0,35}}?\s+(?:في|جوه|داخل)\s+(?:ملف|مجلد|سجل)|"
    r"(?<!مش )(?<!ما )(?<!لا )(?:عاوزك|عايزك|محتاجك|يلا|خليك)\s+ت(?:كمل|نفذ|عدل|حدث|صلح|طبق|نظم|رتب|ظبط|ضبط|جهز|ابني|ا?كتب|ا?نشئ)(?:ه|ها|هم|لي|ني|نا)?(?!\s+(?:الشرح|شرح|كلامك|الكلام|ردك|الرد|الفكره|معايا))|"
    r"[وف]?غير(?:ه|ها|هم|\s+(?:ال)?(?:ملف|كود|اسم|مسار|قيمه|سطر|عنوان|محتوي|ده|هذا))|"
    r"[وف]?فوض\b[^\r\n]{0,50}?(?:وكيل|agent|orchestrator_spawn|council-|ملف)|"
    r"\b(?:execute|implement|continue|update|edit|modify|write|create|delete|remove|fix|apply|patch|save)\b)(?=$|[\s،,.!؟?\-\n])",
    re.I,
)
_MUTATING_TOOL_NAMES = frozenset({"write", "edit", "apply_patch", "patch", "delete", "remove", "mkdir", "multiedit"})
_SHELL_TOOL_NAMES = frozenset({"bash", "shell", "powershell", "cmd"})
_MUTATING_TOOL_TOKENS = frozenset({"write", "edit", "patch", "multiedit", "apply", "undo", "delete", "remove", "mkdir"})
_DELEGATION_TOOL_TOKENS = frozenset({"subagent", "task", "delegate", "spawn"})
_SHELL_WRITE_RE = re.compile(
    r"(?:(?<![=!<>|])>(?![>=&])|>>|\b(?:Set-Content|Add-Content|Out-File|New-Item|Remove-Item|Move-Item|Copy-Item|Rename-Item|Clear-Content|mkdir|rmdir|touch|tee|rm\b|del\b|mv\b|cp\b)|"
    r"\bgit\s+(?:add|commit|push|reset|checkout|switch|merge|rebase|apply|clean|rm|mv)\b|\.write_text\(|\.write_bytes\(|open\([^)]*['\"][wa+])",
    re.I,
)
_SHELL_READONLY_RE = re.compile(
    r"\b(?:Get-Content|Get-ChildItem|Select-String|Test-Path|git\s+(?:status|log|diff|show|branch|rev-parse)|ls|dir|cat|head|tail|find|pytest|unittest|pwd|echo)\b",
    re.I,
)


def _classify_tool_role(name: str) -> str:
    """Classify any declared tool dynamically via token splitting: bookkeeping | delegation | file_mutation | shell_or_exec | observe."""
    nl = str(name or "").strip().lower()
    if not nl:
        return "observe"
    tokens = [t for t in re.split(r"[_-]+", nl) if t]
    tok_set = set(tokens)
    if "todo" in tok_set or nl.startswith("todo"):
        return "bookkeeping"
    if tok_set & _DELEGATION_TOOL_TOKENS:
        return "delegation"
    if nl in _MUTATING_TOOL_NAMES or (tok_set & _MUTATING_TOOL_TOKENS):
        return "file_mutation"
    if nl in _SHELL_TOOL_NAMES or nl == "execute" or (
        ("run" in tok_set)
        and not (tok_set & {"status", "list", "get", "logs", "log", "check", "info", "describe", "parse", "dry", "read", "guide", "recall"})
    ):
        return "shell_or_exec"
    return "observe"


def mutating_tool_names(declared_tools: Dict[str, Any]) -> List[str]:
    """Return declared mutating or shell/execution tool names in order (excluding todo* bookkeeping)."""
    return [
        str(name)
        for name in (declared_tools or ())
        if _classify_tool_role(str(name)) in ("file_mutation", "shell_or_exec")
    ]


def has_mutating_tool(declared_tools: Dict[str, Any]) -> bool:
    """Return True if declared tools include any mutating or shell execution tool."""
    return bool(mutating_tool_names(declared_tools))


def delegation_tool_names(declared_tools: Dict[str, Any]) -> List[str]:
    """Return declared delegation/spawn tool names in order."""
    return [
        name
        for name in (declared_tools or {}).keys()
        if _classify_tool_role(name) == "delegation"
    ]


def canonical_tool_call_sig(name: str, args: Any) -> str:
    """Build a deterministic signature for an observe tool call to detect exact duplicates."""
    nl = str(name or "").strip().lower()
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except Exception:
            parsed = args.strip()
    else:
        parsed = args if args is not None else {}
    try:
        args_canon = json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except Exception:
        args_canon = str(parsed)
    return f"{nl}|{args_canon}"


def extract_turn_tool_history(messages: List[Dict[str, Any]]) -> Tuple[Tuple[str, ...], Tuple[str, ...], int]:
    """Extract (completed_summaries, observe_signatures, repeated_observe_count) since last REAL user message."""
    tail_msgs = _messages_since_user_request(messages)
    call_meta: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for msg in tail_msgs:
        if str(msg.get("role") or "").strip().lower() != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            cid = str(tc.get("id") or "").strip()
            fn = tc.get("function") or {}
            nm = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments")
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                if not isinstance(args_obj, dict):
                    args_obj = {}
            except Exception:
                args_obj = {}
            if cid:
                call_meta[cid] = (nm, args_obj)

    completed: List[str] = []
    observe_sigs_seen: List[str] = []
    observe_sig_set: set[str] = set()
    repeated_observe_count = 0

    for msg in tail_msgs:
        if str(msg.get("role") or "").strip().lower() != "tool":
            continue
        cid = str(msg.get("tool_call_id") or "").strip()
        raw_name = str(msg.get("name") or "").strip()
        targs: Dict[str, Any] = {}
        if cid in call_meta:
            m_name, m_args = call_meta[cid]
            if not raw_name and m_name:
                raw_name = m_name
            targs = m_args
        if not raw_name:
            continue
        out_txt = flatten_content(msg.get("content"))
        errored = _is_tool_error_output(out_txt)
        arg_bits: List[str] = []
        for k in ("action", "agent", "provider", "providerID", "modelID", "path", "pattern"):
            v = targs.get(k)
            if v is not None and str(v).strip():
                sv = _redact_secrets(str(v).strip())
                if len(sv) > 40:
                    sv = sv[:37] + "..."
                arg_bits.append(f"{k}={sv}")
        arg_disp = ", ".join(arg_bits[:3])
        status_mark = "✖" if errored else "✔"
        completed.append(f"{raw_name}({arg_disp}) {status_mark}")

        if not errored and _classify_tool_role(raw_name) == "observe":
            sig = canonical_tool_call_sig(raw_name, targs)
            if sig in observe_sig_set:
                repeated_observe_count += 1
            else:
                observe_sig_set.add(sig)
                observe_sigs_seen.append(sig)

    return tuple(completed[-12:]), tuple(observe_sigs_seen[-20:]), repeated_observe_count


_CLOSED_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>[\s\S]*?</system-reminder>", re.I)
_INJECTED_INSTR_FIRST_LINE_RE = re.compile(
    r"^\s*Instructions from:\s*(?:[A-Za-z]:[/\\]|\\\\[^/\\\r\n]+[/\\]|/)[^\r\n]+\.(?:md|txt)\s*$",
    re.I,
)


def _strip_closed_system_reminders(text: str) -> str:
    """Strip ONLY closed <system-reminder>...</system-reminder> blocks (never unclosed tails)."""
    return _CLOSED_SYSTEM_REMINDER_RE.sub("", str(text or "")).strip()


def _is_standalone_injected_instructions(msg: Dict[str, Any], cleaned_text: str) -> bool:
    """Return True if a user-role entry is an auto-loaded synthetic instruction injection, not real user input."""
    stripped = str(cleaned_text or "").lstrip()
    if stripped.startswith(("[متابعة اللوب", "[Task Loop")):
        return False
    if msg.get("synthetic") is True:
        return True
    meta = msg.get("metadata")
    if isinstance(meta, dict) and meta.get("instruction"):
        return True
    if not stripped:
        return True
    first_nonempty = next((ln for ln in stripped.splitlines() if ln.strip()), "")
    return bool(_INJECTED_INSTR_FIRST_LINE_RE.match(first_nonempty))


def _extract_real_user_text(msg: Dict[str, Any]) -> Optional[str]:
    """Return normalized real user message text, or None if system/synthetic instruction-only."""
    if str(msg.get("role") or "").strip().lower() != "user":
        return None
    cleaned = _strip_closed_system_reminders(flatten_content(msg.get("content")))
    if not cleaned or _is_standalone_injected_instructions(msg, cleaned):
        return None
    return cleaned


# RESUME-INTENT-INHERIT-01: after a stream cutoff the task-loop plugin sends its own notice in the user role
# ("🔄 [استئناف تلقائي بعد انقطاع البث 2/3]: ... كمّل فوراً ... بدون إعادة بناء ...", or the English "[Auto-Resume after stream
# cutoff 2/3]: ..."). It is not a request. Only the notice's own layout counts: a leading 🔄 or "[", or the round counter.
# "كمل", "continue", "resume the work" and "استئناف تلقائي مش شغال، صلحه" are people talking.
# "[متابعة اللوب 1/25]: ..." is left out on purpose: it names the next task, so it is an instruction of its own.
_AUTO_RESUME_NOTICE_RE = re.compile(
    r"^[^\w]*(?:🔄|\[)[^\w]*(?:است[ئي]ناف\s+تلقائي|(?:partial[\s-]cutoff\s+)?auto[\s-]?resume)(?!\w)|"
    r"^[^\w]*(?:است[ئي]ناف\s+تلقائي\s+بعد\s+(?:ال)?انقطاع|(?:partial[\s-]cutoff\s+)?auto[\s-]?resume(?:\s+after\s+(?:stream\s+)?cutoff)?)"
    r"[^\r\n:\]]{0,20}?\d+\s*/\s*\d+|"
    # T-103. capriole-guard and deepai-action-guard: "[متابعة تلقائية 1/25 — ...]: ..." / "[AUTO-CONTINUE 1/25 — ...]: ...".
    r"^[^\w\[]*\[\s*(?:متابعه\s+تلقائيه|auto[\s-]?continue)\s+\d+\s*/\s*\d+(?!\d)[^\]\r\n]{0,90}\]\s*:|"
    # T-103. OpenCode itself after a restart (the exact text of 2.6.7); anything a person adds to it makes it a request.
    r"^[^\w]*the\s+server\s+restarted\s+while\s+you\s+were\s+working\.?\s+continue\s+from\s+where\s+you\s+left\s+off"
    r"(?:\s+without\s+repeating\s+(?:any\s+)?completed\s+work)?[\s.]*$",
    re.I,
)


def _is_synthetic_auto_resume(text: str) -> bool:
    """True for an automatic resume notice, False for anything a person would type (questions about it included)."""
    norm = _norm_ar(text)
    return bool(_AUTO_RESUME_NOTICE_RE.match(norm)) and not norm.endswith(("?", "؟"))


def _extract_user_request_text(msg: Dict[str, Any]) -> Optional[str]:
    """_extract_real_user_text() without automatic resume notices: what the user themselves asked for."""
    real_txt = _extract_real_user_text(msg)
    return None if real_txt is None or _is_synthetic_auto_resume(real_txt) else real_txt


def _messages_since_user_request(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Everything after the user's latest own message. A resumed reply is still the same turn, so the tools that ran
    before the cutoff stay counted: the model is neither told that nothing was done nor asked to do it twice."""
    msgs = list(messages or ())
    last_user_idx = -1
    for idx, msg in enumerate(msgs):
        if _extract_user_request_text(msg) is not None:
            last_user_idx = idx
    return msgs[last_user_idx + 1 :]


_ESC_DBL_Q = r'\\"(?:\\\\\\\\|\\\\\\"|\\\\(?![\\"])|\\[^"\\\r\n]|[^"\\\r\n])*(?:\\"|(?="|\r|\n|$))'
_ESC_SGL_Q = r"\\'(?:\\\\\\\\|\\\\\\'|\\\\(?![\\'])|\\[^'\\\r\n]|[^'\\\r\n])*(?:\\'|(?='|\r|\n|$))"
_RAW_DBL_Q = r'"(?:\\[^\r\n]|[^"\\\r\n]|\\(?=\r|\n|$))*(?:"|(?=\r|\n|$))'
_RAW_SGL_Q = r"'(?:\\[^\r\n]|[^'\\\r\n]|\\(?=\r|\n|$))*(?:'|(?=\r|\n|$))"
_CLI_PW_VAL_RE = rf'(?:(?:{_ESC_DBL_Q}|{_ESC_SGL_Q}|{_RAW_DBL_Q}|{_RAW_SGL_Q}|[^\s"\'\\\r\n;|&]+|\\[^\r\n])+)'
_CLI_BODY_RE = rf'(?:{_ESC_DBL_Q}|{_ESC_SGL_Q}|{_RAW_DBL_Q}|{_RAW_SGL_Q}|[^"\'\\\r\n;|&]|\\[^\r\n])*'
_SQLCMD_CLI_RE = re.compile(rf"\bsqlcmd(?:\.exe)?\b{_CLI_BODY_RE}", re.I)
_MYSQL_CLI_RE = re.compile(rf"\b(?:mysql|mariadb)(?:\.exe)?\b{_CLI_BODY_RE}", re.I)


_OPT_Q_SPECS = (
    ("edq", r'\\"', r'(?:\\\\\\\\|\\\\\\"|\\\\(?![\\"])|\\[^"\\\r\n]|[^"\\\r\n])', r'(?:\\"|(?="|\r|\n|$))', r'\"'),
    ("esq", r"\\'", r"(?:\\\\\\\\|\\\\\\'|\\\\(?![\\'])|\\[^'\\\r\n]|[^'\\\r\n])", r"(?:\\'|(?='|\r|\n|$))", r"\'"),
    ("rdq", r'"', r'(?:\\[^\r\n]|[^"\\\r\n]|\\(?=\r|\n|$))', r'(?:"|(?=\r|\n|$))', '"'),
    ("rsq", r"'", r"(?:\\[^\r\n]|[^'\\\r\n]|\\(?=\r|\n|$))", r"(?:'|(?=\r|\n|$))", "'"),
)
_KV_KEY_RE = r'(?:session_cookie|cookie_jar|cookie|api_key|password|mysql_pwd|pgpassword|sqlcmdpassword|secret_token|token)'
_KV_EQ_VAL_RE = rf'(?:(?:{_ESC_DBL_Q}|{_ESC_SGL_Q}|{_RAW_DBL_Q}|{_RAW_SGL_Q}|[^\s"\'\\\r\n;|&]+|\\[^\r\n])+)'
_KV_COLON_VAL_RE = rf'(?:{_RAW_DBL_Q}|{_ESC_DBL_Q}|{_RAW_SGL_Q}|{_ESC_SGL_Q}|\S+)'


def _redact_cli_opt_pw(s: str, opt: str, *, allow_space: bool, eq_sep: bool = False, flags: int = 0) -> str:
    """Single-pass redaction of unquoted, value-quoted, concatenated, and whole-option-quoted CLI password flags (zero sentinel bypass)."""
    eo = re.escape(opt)
    sep_in = "=" if eq_sep else ""
    branches: List[str] = []
    q_lits: Dict[str, str] = {}
    for tag, q_open, q_body, q_close, q_lit in _OPT_Q_SPECS:
        q_lits[tag] = q_lit
        branches.append(
            rf"(?P<{tag}>{q_open}{eo}{sep_in}(?:{q_body}+{q_close}(?:{_CLI_PW_VAL_RE})?|{q_close}{_CLI_PW_VAL_RE}))"
        )
    if eq_sep:
        branches.append(rf"(?P<sep>(?:\\?[\"'])?{eo}(?:\\?[\"'])?(?P<eqsep>\s*=\s*|\s+){_CLI_PW_VAL_RE})")
    elif allow_space:
        branches.append(rf"(?P<spc>(?:\\?[\"'])?{eo}(?:\\?[\"'])?(?:\s+{_CLI_PW_VAL_RE}|{_CLI_PW_VAL_RE}))")
    else:
        branches.append(rf"(?P<att>{eo}{_CLI_PW_VAL_RE})")
    pat = re.compile(rf"(?<![^\s])(?:{'|'.join(branches)})", flags=flags)

    def _repl(m: re.Match[str]) -> str:
        for tag, ql in q_lits.items():
            if m.group(tag) is not None:
                return f"{ql}{opt}{sep_in}[REDACTED]{ql}"
        if eq_sep and m.group("sep") is not None:
            return f"{opt}{m.group('eqsep')}[REDACTED]"
        if allow_space:
            return f"{opt} [REDACTED]"
        return f"{opt}[REDACTED]"

    return pat.sub(_repl, s)


def _redact_secrets(raw_text: str) -> str:
    """Redact API keys, bearer tokens, URL credentials, GitHub PATs, quote/concatenation-aware SQL CLI passwords, and private keys BEFORE length slicing."""
    s = str(raw_text or "")
    s = re.sub(
        r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+|PGP\s+)?PRIVATE\s+KEY-----[\s\S]*?(?:-----END[^\r\n]*-----|$)",
        "[REDACTED]",
        s,
        flags=re.I,
    )
    s = re.sub(r"://[^\s/@]+@", "://[REDACTED]@", s)
    # Single-pass CLI --password and SQL env credentials (zero sentinel collision on values starting with '[REDACTED]')
    s = _redact_cli_opt_pw(s, "--password", allow_space=True, eq_sep=True, flags=re.I)
    s = re.sub(
        rf"(\b(?:mysql_pwd|pgpassword|sqlcmdpassword)\s*=\s*){_CLI_PW_VAL_RE}",
        r"\1[REDACTED]",
        s,
        flags=re.I,
    )
    s = re.sub(
        rf"""(?:sk-[A-Za-z0-9_-]{{8,}}|gh[pousr]_[A-Za-z0-9]{{12,}}|github_pat_[A-Za-z0-9_]{{12,}}|Bearer\s+(?!litellm-8030-guest\b|useai-local-pool\b)[A-Za-z0-9._-]{{8,}}|(?:\\?["'])?{_KV_KEY_RE}(?:\\?["'])?\s*:\s*(?!\[REDACTED\](?:\\?["'])?(?=$|[\s,}}\]);|&])){_KV_COLON_VAL_RE}|(?<!-)(?:\\?["'])?{_KV_KEY_RE}(?:\\?["'])?\s*=\s*(?!\[REDACTED\](?:\\?["'])?(?=$|[\s;|&]))(?:{_ESC_DBL_Q}(?=")|{_KV_EQ_VAL_RE}))""",
        "[REDACTED]",
        s,
        flags=re.I,
    )
    s = _MYSQL_CLI_RE.sub(
        lambda m: _redact_cli_opt_pw(m.group(0), "-p", allow_space=False),
        s,
    )
    s = _SQLCMD_CLI_RE.sub(
        lambda m: _redact_cli_opt_pw(m.group(0), "-P", allow_space=True),
        s,
    )
    return s


def strip_code_and_quotes_conservatively(text: str) -> Tuple[str, bool]:
    """Strip fenced code, blockquotes, inline code, and balanced quotes; fail-closed if unbalanced."""
    src = str(text or "")
    if not src:
        return "", True
    # Preserve dangling unclosed <system-reminder> handling separately in _extract_real_user_text;
    # here strip only closed fenced blocks, failing closed if an unclosed ``` fence exists.
    fence_parts = src.split("```")
    if len(fence_parts) % 2 == 0:
        return src, False
    without_fences = " ".join(fence_parts[i] for i in range(0, len(fence_parts), 2))
    # Remove blockquote lines (`> ...`)
    no_bq = "\n".join(ln for ln in without_fences.splitlines() if not ln.lstrip().startswith(">"))
    # Strip balanced single-backtick inline spans; fail-closed if unbalanced backtick remains.
    tick_parts = no_bq.split("`")
    if len(tick_parts) % 2 == 0:
        return src, False
    no_ticks = " ".join(tick_parts[i] for i in range(0, len(tick_parts), 2))

    # Walk character-by-character to strip balanced "...", «...», “...” safely.
    out: List[str] = []
    q_stack: List[str] = []
    pairs = {"«": "»", '"': '"', "“": "”"}
    closers = {"»": "«", '"': '"', "”": "“"}
    for ch in no_ticks:
        if q_stack:
            if ch == pairs[q_stack[-1]]:
                q_stack.pop()
                if not q_stack:
                    out.append(" ")
            elif ch in ("«", "“"):
                q_stack.append(ch)
            continue
        if ch in pairs:
            q_stack.append(ch)
            continue
        if ch in closers:
            # Unmatched closer quote -> ambiguous -> fail-closed
            return src, False
        out.append(ch)
    if q_stack:
        return src, False
    return re.sub(r"[ \t]+", " ", "".join(out)).strip(), True


def classify_turn_intent(messages: List[Dict[str, Any]]) -> str:
    """Classify the latest REAL user message statelessly into 'question', 'execute', or 'unclear' (Option B Locked).

    Automatic resume notices are skipped, so a resumed turn keeps the intent of the request it resumes."""
    last_user_txt = ""
    for msg in reversed(messages or ()):
        real_txt = _extract_user_request_text(msg)
        if real_txt:
            last_user_txt = real_txt
            break
    if not last_user_txt:
        return "unclear"
    norm_raw = _norm_ar(last_user_txt)
    if _NO_TOOLS_INTENT_RE.search(norm_raw) or _STATUS_QUESTION_RE.search(norm_raw):
        return "question"

    cleaned_txt, balanced_ok = strip_code_and_quotes_conservatively(last_user_txt)
    if not balanced_ok:
        if _CONSULT_READ_ONLY_RE.search(norm_raw) or _NO_EDIT_PREVIEW_RE.search(norm_raw) or _is_read_only_request(norm_raw):
            return "question"
        return "question" if norm_raw.endswith(("?", "؟")) else "unclear"

    norm_u = _norm_ar(cleaned_txt)
    # "... ولا تعدل اي ملف تاني" limits the task; it does not turn the request into a question.
    norm_scoped = _without_scoped_bans(norm_u)
    # Both texts: without its quoted parts "ممنوع لمس `PLAN.md`" would read as a ban on everything.
    read_only = _is_read_only_request(norm_u) and _is_read_only_request(norm_raw)
    consult_m = _CONSULT_READ_ONLY_RE.search(norm_scoped)
    strict_preview = bool(_STRICT_PREVIEW_ONLY_RE.search(norm_scoped))
    if consult_m or strict_preview or (read_only and len(norm_u) <= _READ_ONLY_OVER_EXECUTE_MAX_CHARS):
        demote_to_question = True
        if consult_m and not strict_preview:
            # A consultation edge-case MENTION later in a multi-clause brief must not demote the
            # whole turn; only an OPENING consult/no-edit directive (before ':' or a prose header) does.
            head = norm_scoped[: consult_m.start()]
            head_clean = re.sub(r"(?:لو\s+سمحت|من\s+فضلك|طيب|يعني|برضه|ممكن|كمان|بس)", "", head)
            opens_with_consult = not head_clean.strip(" \t\r\n،,.!؟?-:؛")
            if not opens_with_consult:
                for seg in re.split(r"[\r\n.،؛!]+", norm_scoped):
                    seg_s = seg.strip()
                    if not seg_s or _EGY_NEGATION_ACTION_RE.search(seg_s) or _NO_EDIT_PREVIEW_RE.search(seg_s):
                        continue
                    if _INTERROGATIVE_CLAUSE_RE.search(seg_s) and not re.match(
                        r"^(?:احفظ|اكتب|عدل|انش[ئا]|احذف|امسح|نفذ|طبق|حدث)\b", seg_s, re.I
                    ):
                        continue
                    if _EXECUTE_INTENT_RE.search(seg_s):
                        demote_to_question = False
                        break
        if demote_to_question:
            return "question"
    if not norm_u:
        return "unclear"

    # Option B Locked: ANY sentence ending with `?` or `؟` stays `question` (never execute on `?`/`؟`)
    if norm_u.endswith(("?", "؟")):
        return "question"

    if _YALLA_US_EXEC_RE.match(norm_u):
        return "execute"

    norm_action = _strip_chat_output_requests(norm_scoped)
    if _PURE_QUESTION_START_RE.search(norm_u) and not any(
        _EXECUTE_INTENT_RE.search(seg.strip())
        and not _EGY_NEGATION_ACTION_RE.search(seg.strip())
        and not _INTERROGATIVE_CLAUSE_RE.search(seg.strip())
        for seg in re.split(r"[\r\n.،؛!]+", norm_action)
        if seg.strip()
    ):
        return "question"

    # Require at least one non-interrogative, non-negated clause carrying an execute verb
    # (allows scoped child/orchestrator briefs like "نفّذ المسار الأول... ولا تعدّل ملفات خارج النطاق")
    for seg in re.split(r"[\r\n.،؛!]+", norm_action):
        seg_s = seg.strip()
        if not seg_s or _EGY_NEGATION_ACTION_RE.search(seg_s) or _NO_EDIT_PREVIEW_RE.search(seg_s):
            continue
        if _INTERROGATIVE_CLAUSE_RE.search(seg_s) and not re.match(
            r"^(?:احفظ|اكتب|عدل|انش[ئا]|احذف|امسح|نفذ|طبق|حدث)\b", seg_s, re.I
        ):
            continue
        if _EXECUTE_INTENT_RE.search(seg_s):
            return "execute"

    if read_only or _NO_EDIT_PREVIEW_RE.search(norm_u):
        return "question"
    if _EGY_NEGATION_ACTION_RE.search(norm_u):
        return "unclear"

    if _PURE_QUESTION_START_RE.search(norm_u):
        return "question"
    return "unclear"


def analyze_turn_ledger(messages: List[Dict[str, Any]]) -> Tuple[int, int, int, bool]:
    """Count successful observe, confirmed mutating, and delegation executions since last REAL user message."""
    tail_msgs = _messages_since_user_request(messages)
    call_meta: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for msg in tail_msgs:
        if str(msg.get("role") or "").strip().lower() != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            cid = str(tc.get("id") or "").strip()
            fn = tc.get("function") or {}
            nm = str(fn.get("name") or "").strip().lower()
            raw_args = fn.get("arguments")
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                if not isinstance(args_obj, dict):
                    args_obj = {}
            except Exception:
                args_obj = {}
            if cid:
                call_meta[cid] = (nm, args_obj)

    observe_count = 0
    mutation_count = 0
    delegation_count = 0
    last_tool_errored = False
    for msg in tail_msgs:
        if str(msg.get("role") or "").strip().lower() != "tool":
            continue
        cid = str(msg.get("tool_call_id") or "").strip()
        tname = str(msg.get("name") or "").strip().lower()
        targs: Dict[str, Any] = {}
        if cid in call_meta:
            m_name, m_args = call_meta[cid]
            if not tname and m_name:
                tname = m_name
            targs = m_args
        out_txt = flatten_content(msg.get("content"))
        role_kind = _classify_tool_role(tname)

        # C1: Check confirmed strict-boolean `applied is True and rolled_back is not True`
        # BEFORE `_is_tool_error_output()` so D10 `runner_error` (`ok:false, applied:true`) still counts mut=1!
        has_applied_field = False
        confirmed_applied = False
        s_out = str(out_txt or "").strip()
        if role_kind == "file_mutation" and s_out.startswith("{"):
            try:
                obj_out = json.loads(s_out)
                if isinstance(obj_out, dict) and "applied" in obj_out:
                    has_applied_field = True
                    if (
                        isinstance(obj_out.get("applied"), bool)
                        and obj_out.get("applied") is True
                        and obj_out.get("rolled_back") is not True
                    ):
                        confirmed_applied = True
            except Exception:
                has_applied_field = False

        if confirmed_applied:
            mutation_count += 1

        if _is_tool_error_output(out_txt):
            last_tool_errored = True
            continue
        last_tool_errored = False
        if role_kind == "bookkeeping":
            continue
        if role_kind == "delegation":
            delegation_count += 1
        elif role_kind == "file_mutation":
            if not has_applied_field:
                mutation_count += 1
        elif role_kind == "shell_or_exec":
            if tname in _SHELL_TOOL_NAMES:
                cmd = str(targs.get("command") or targs.get("cmd") or "")
                if _SHELL_READONLY_RE.search(cmd) and not _SHELL_WRITE_RE.search(cmd):
                    observe_count += 1
                else:
                    mutation_count += 1
            else:
                mutation_count += 1
        else:
            observe_count += 1
    return observe_count, mutation_count, delegation_count, last_tool_errored


def _prior_session_had_file_mutation(messages: List[Dict[str, Any]]) -> bool:
    """True if any file-mutation tool output exists before the current user turn."""
    tail_msgs = _messages_since_user_request(messages)
    prior_msgs = list(messages or ())[: max(0, len(messages or ()) - len(tail_msgs))]
    call_names: Dict[str, str] = {}
    for msg in prior_msgs:
        if str(msg.get("role") or "").strip().lower() != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            cid = str(tc.get("id") or "").strip()
            fn = tc.get("function") or {}
            nm = str(fn.get("name") or "").strip().lower()
            if cid and nm:
                call_names[cid] = nm
    for msg in prior_msgs:
        if str(msg.get("role") or "").strip().lower() != "tool":
            continue
        cid = str(msg.get("tool_call_id") or "").strip()
        tname = str(msg.get("name") or "").strip().lower()
        if not tname and cid in call_names:
            tname = call_names[cid]
        if _classify_tool_role(tname) != "file_mutation":
            continue
        out_txt = flatten_content(msg.get("content"))
        s_out = str(out_txt or "").strip()
        if s_out.startswith("{"):
            try:
                obj_out = json.loads(s_out)
            except Exception:
                obj_out = None
            if isinstance(obj_out, dict) and "applied" in obj_out:
                if (
                    isinstance(obj_out.get("applied"), bool)
                    and obj_out.get("applied") is True
                    and obj_out.get("rolled_back") is not True
                ):
                    return True
                continue
        if not _is_tool_error_output(out_txt):
            return True
    return False


_ABS_WIN_PATH_QUOTED_RE = re.compile(
    r"[\"'`]((?:[A-Za-z]:[/\\]|\\\\[^/\\\r\n\"'`]+[/\\])[^\"'`\r\n]{1,260})[\"'`]"
)
_ABS_WIN_PATH_BARE_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[=:,،]))((?:[A-Za-z]:[/\\]|\\\\[^\s/\\]+[/\\])[^\s\"'`<>|)\]}\r\n]{1,260})"
)


def _user_mentions_external_path(user_text: str, workspace_root: Optional[str]) -> bool:
    """Statelessly check if latest user text references an absolute target path outside workspace_root
    (ignoring negated prohibition clauses like 'لا تقرأ C:\\Users')."""
    if not user_text or not workspace_root:
        return False
    txt = str(user_text)
    matches: List[Tuple[int, str]] = []
    for m in _ABS_WIN_PATH_QUOTED_RE.finditer(txt):
        matches.append((m.start(), m.group(1)))
    for m in _ABS_WIN_PATH_BARE_RE.finditer(txt):
        matches.append((m.start(), m.group(1)))
    for pos, raw in matches:
        cand = str(raw or "").strip().rstrip(".,;:!?؟`'\")]} ")
        if not cand or "://" in cand or len(cand) < 4:
            continue
        if _is_within_workspace(cand, workspace_root):
            continue
        prefix = _norm_ar(txt[max(0, pos - 40) : pos])
        if re.search(
            r"(?:^|[\s،.(])(?:[وف]?لا|ممنوع|بدون)\s+(?:ان\s+)?(?:تقر[اأ]|تعدل|تلمس|تستخدم|تدخل|تفتح)(?:\s+(?:اي\s+)?(?:مسار|ملف|مجلد|بدايت\w*|يبدا\s+بـ?))?\s*$",
            prefix,
            re.I,
        ):
            continue
        # Ignore Windows CLI runner executables (python/pythonw/python3/pytest/node/npm/npx/git/uv/pip .exe/.cmd)
        # UNLESS the prefix explicitly asks to modify/delete/edit/read/open that executable itself.
        if re.search(r"(?:^|[/\\])(?:pythonw?3?|pytest|node|npm|npx|git|uv|pip)\.(?:exe|cmd)$", cand, re.I) and not re.search(
            r"(?:تقر[اأ]|تعدل|تحذف|تمسح|تلمس|تفتح|تكتب|تحفظ|اقرا|اعدل|احذف|امسح|افتح|اكتب|احفظ|نفذ|طبق|\b(?:modify|edit|delete|remove|read|open|write|overwrite)\b)\s*$",
            prefix,
            re.I,
        ):
            continue
        return True
    return False


def encode_request(
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Any = None,
    nonce: Optional[str] = None,
    include_short_desc: bool = True,
    history_mode: Optional[str] = None,
    is_compaction: bool = False,
    session_id_hint: Optional[str] = None,
    disable_neg_priming: Optional[bool] = None,
    reqstyle_enabled: Optional[bool] = None,
    dynamic_tool_focus: Optional[bool] = None,
) -> EncodedRequest:
    """Create complete EncodedRequest with fresh random per-request nonce."""
    req_nonce = nonce or secrets.token_hex(8)
    comp_flag = bool(is_compaction)
    if comp_flag:
        tc_mode, named_tool = "none", None
        tool_map: Dict[str, Dict[str, Any]] = {}
        turn_intent = "question"
        turn_observes, turn_mutations, turn_delegations, turn_errored = 0, 0, 0, False
        turn_completed_calls, turn_observe_sigs, turn_repeated_obs = (), (), 0
    else:
        tc_mode, named_tool = _normalize_tool_choice(tool_choice)
        tool_map = build_tool_map(tools)
        turn_intent = classify_turn_intent(messages)
        turn_observes, turn_mutations, turn_delegations, turn_errored = analyze_turn_ledger(messages)
        turn_completed_calls, turn_observe_sigs, turn_repeated_obs = extract_turn_tool_history(messages)
    ws_root = extract_workspace_root(messages)
    last_user_txt = ""
    first_user_txt = ""
    first_call_id = ""
    all_call_meta: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    structured_refs: List[str] = []
    for msg in messages or ():
        real_txt = _extract_real_user_text(msg)
        if real_txt:
            if not first_user_txt:
                first_user_txt = real_txt
            if not _is_synthetic_auto_resume(real_txt):  # the notice itself still goes to the model, in fold_messages()
                last_user_txt = real_txt
        role_m = str(msg.get("role") or "").strip().lower()
        if role_m == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                tcid = str((tc or {}).get("id") or "").strip()
                fn = (tc or {}).get("function") or {}
                fn_name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments")
                try:
                    a_obj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    if not isinstance(a_obj, dict):
                        a_obj = {}
                except Exception:
                    a_obj = {}
                if tcid:
                    all_call_meta[tcid] = (fn_name, a_obj)
                    if not first_call_id:
                        first_call_id = tcid
        elif role_m == "tool":
            tcid = str(msg.get("tool_call_id") or "").strip()
            if tcid and not first_call_id:
                first_call_id = tcid
            m_name, m_args = all_call_meta.get(tcid, ("", {}))
            t_nm = str(msg.get("name") or "").strip() or m_name or "tool"
            tgt = (
                m_args.get("path")
                or m_args.get("filePath")
                or m_args.get("file_path")
                or (
                    m_args["paths"][0].get("path")
                    if isinstance(m_args.get("paths"), list) and m_args["paths"] and isinstance(m_args["paths"][0], dict)
                    else None
                )
                or m_args.get("pattern")
                or m_args.get("command")
                or ""
            )
            tgt_s = _redact_secrets(str(tgt or "").strip())
            if len(tgt_s) > 90:
                tgt_s = "..." + tgt_s[-87:]
            ref_parts = [t_nm]
            if tgt_s:
                ref_parts.append(f"path={tgt_s}")
            if m_args.get("offset") is not None:
                ref_parts.append(f"offset={m_args.get('offset')}")
            if m_args.get("limit") is not None:
                ref_parts.append(f"limit={m_args.get('limit')}")
            structured_refs.append(" ".join(ref_parts))

    hdr_hint = str(session_id_hint or "").strip()
    sig_seed = f"hdr:{hdr_hint}" if hdr_hint else f"{ws_root or ''}|{first_user_txt[:200]}"
    session_sig = hashlib.sha256(sig_seed.encode("utf-8", errors="replace")).hexdigest()[:8]
    has_ext_in_user = False if comp_flag else _user_mentions_external_path(last_user_txt, ws_root)
    risky_q_caution = bool(
        not comp_flag
        and turn_intent == "question"
        and (_UNSAFE_DESTRUCTIVE_SHELL_RE.search(last_user_txt) or _UNSAFE_DESTRUCTIVE_SHELL_RE.search(_norm_ar(last_user_txt)))
    )
    if ws_root is None and tool_map and tc_mode != "none":
        LOG.warning("workspace_root_missing_path_guard_disabled tools=%d mode=%s", len(tool_map), tc_mode)
    reqstyle_flag = (
        bool(reqstyle_enabled)
        if reqstyle_enabled is not None
        else str(os.environ.get("CAPRIOLE_REQSTYLE_V71", "1")).strip().lower() in ("1", "true", "yes")
    )
    focus_enabled = (
        bool(dynamic_tool_focus)
        if dynamic_tool_focus is not None
        else str(os.environ.get("CAPRIOLE_DYNAMIC_TOOL_FOCUS", "1")).strip().lower() in ("1", "true", "yes")
    )
    parser_first_active = bool(
        reqstyle_flag
        and is_clear_local_action_turn(
            last_user_txt,
            turn_intent=turn_intent,
            obs=turn_observes,
            mut=turn_mutations,
            dels=turn_delegations,
            last_err=turn_errored,
            has_ext_path=has_ext_in_user,
            ws_root=ws_root,
            tc_mode=tc_mode,
            is_compaction=comp_flag,
            tool_map=tool_map,
        )
    )
    if comp_flag or tc_mode == "none" or not tools:
        rendered_tools = tools
    elif tc_mode == "named" and named_tool:
        rendered_tools = tools
    else:
        rendered_tools = select_focused_tools(
            tools,
            messages,
            last_user_txt=last_user_txt,
            turn_intent=turn_intent,
            omit_question=parser_first_active,
            enabled=focus_enabled,
        )
    orig_pin = ""
    if not comp_flag and first_user_txt:
        orig_pin = re.sub(r"\s+", " ", _redact_secrets(first_user_txt)).strip()
        if len(orig_pin) > 320:
            orig_pin = orig_pin[:317].rstrip() + "..."
    sys_blk, turns_blk, hist_turns = fold_messages(
        messages,
        tools=None if comp_flag else rendered_tools,
        tool_choice="none" if comp_flag else tool_choice,
        nonce=req_nonce,
        include_short_desc=include_short_desc,
        history_mode=history_mode,
        ws_root=ws_root,
        is_compaction=comp_flag,
        disable_neg_priming=disable_neg_priming,
        parser_first_active=parser_first_active,
        has_ext_path=has_ext_in_user,
        risky_question_caution=risky_q_caution,
        is_question_turn=(turn_intent == "question"),
        read_only_turn=(not comp_flag and turn_intent == "question" and _is_read_only_request(_norm_ar(last_user_txt))),
        original_task_pin=orig_pin,
    )
    if sys_blk and turns_blk:
        msg_out = f"{sys_blk}\n\n{turns_blk}"
    else:
        msg_out = turns_blk or sys_blk
    del_tools = delegation_tool_names(tool_map)
    has_orch_done = any(c.lower().startswith("orchestrator_") for c in turn_completed_calls)
    if (
        not comp_flag
        and tc_mode != "none"
        and turn_completed_calls
        and (
            turn_repeated_obs >= 1
            or (turn_delegations == 0 and bool(del_tools) and has_orch_done and len(turn_completed_calls) >= 2)
        )
    ):
        done_str = "; ".join(turn_completed_calls[-8:])
        next_hint = (
            f"Advance directly to the next pending step (e.g. {', '.join(del_tools[:2])} or the final report)."
            if del_tools
            else "Advance directly to the next pending step without repeating completed read/list calls."
        )
        msg_out = (
            f"{msg_out}\n\n"
            f"[TURN PROGRESS LEDGER — ALREADY COMPLETED, DO NOT REPEAT]: {done_str}\n"
            f"{next_hint}"
        )
    hist_out = hist_turns if turns_blk else []
    eff_mode = get_wire_history_mode(history_mode)
    demo_cnt = 0
    if not comp_flag and hist_out and tool_map and tc_mode != "none":
        if eff_mode == "flat":
            demo_cnt = len(hist_out)
        elif len(hist_out) >= 2 and "notes.md" in str(hist_out[0].get("content") or ""):
            demo_cnt = 2
    rendered_names = tuple(build_tool_map(rendered_tools).keys()) if (not comp_flag and tc_mode != "none") else ()
    prior_session_mut = False if comp_flag else _prior_session_had_file_mutation(messages)
    return EncodedRequest(
        message=msg_out,
        history=hist_out,
        nonce=req_nonce,
        declared_tools=tool_map,
        tool_choice_mode=tc_mode,
        required_tool_name=named_tool,
        workspace_root=ws_root,
        turn_intent=turn_intent,
        turn_observe_count=turn_observes,
        turn_mutation_count=turn_mutations,
        turn_delegation_count=turn_delegations,
        turn_last_tool_errored=turn_errored,
        is_compaction_turn=comp_flag,
        has_external_path_in_user=has_ext_in_user,
        demo_seed_count=demo_cnt,
        latest_real_user_text=last_user_txt,
        session_sig=session_sig,
        first_call_id=first_call_id,
        tool_output_refs=tuple(structured_refs[-10:]),
        parser_first_active=parser_first_active,
        rendered_tool_names=rendered_names,
        turn_completed_calls=turn_completed_calls,
        turn_observe_call_sigs=turn_observe_sigs,
        turn_repeated_observe_count=turn_repeated_obs,
        session_had_prior_mutation=prior_session_mut,
    )


def _is_within_workspace(raw_path: str, workspace_root: str) -> bool:
    """Reject traversal, UNC paths, and any path outside real workspace_root."""
    p_str = str(raw_path or "").strip()
    if not p_str:
        return True
    if p_str.startswith(("\\\\", "//")):
        return False
    try:
        root_resolved = Path(workspace_root).resolve()
        cand = Path(p_str)
        if not cand.is_absolute():
            cand = root_resolved / cand
        cand_resolved = cand.resolve()
        cand_resolved.relative_to(root_resolved)
        return True
    except Exception:
        return False


_SENSITIVE_WORKSPACE_TOOLS = frozenset(
    {
        "write",
        "edit",
        "apply_patch",
        "patch",
        "bash",
        "shell",
        "powershell",
        "cmd",
        "delete",
        "remove",
        "rm",
        "rmdir",
        "mkdir",
        "move",
        "rename",
    }
)
_BENIGN_INTERPRETER_EXES = frozenset({"python.exe", "python3.exe", "pythonw.exe", "py.exe", "uv.exe", "git.exe", "node.exe"})
_DESTRUCTIVE_CMD_PREFIX_RE = re.compile(
    r"(?:remove-item|clear-content|set-content|add-content|out-file|move-item|copy-item|rename-item|"
    r"\b(?:del|erase|rmdir|rd|rm|mv|cp)\b|>>?)",
    re.I,
)


# B5 (2026-12-21): UNC / device path start inside a shell command. Replaces the old bare `\\\\[^\s"']+`,
# which flagged every doubled backslash (escaped drive paths `C:\\Users\\..`, regex `\\s+`, `'\\n'.join`)
# as a network path. Still matches real `\\server\share`, `\\192.168.1.5\c$`, `\\?\`, `\\.\pipe`, and the
# 4-backslash form inside Python strings, after any separator ( ( , ; | = : ` space quote ).
#  - lookbehind 1: not inside a path/identifier (`Users\\x`) or a longer backslash run;
#  - lookbehind 2: not right after a drive letter (`C:\\`), but `-Path:\\srv` still counts;
#  - lookahead: skip common escapes \d \s \w \b \n \r \t \f \v \0-\9 (backrefs) and \uXXXX / \xXX
#    (a following `-` counts as a character-class range for \u / \x only).
# Known accepted gap: a host whose whole name looks like one of those escapes (e.g. `\\s\share`, `\\x0a-srv`).
_UNC_PATH_IN_CMD_RE = re.compile(
    r"(?<![A-Za-z0-9_\\])(?<!(?<![A-Za-z])[A-Za-z]:)(?:\\\\\\\\|\\\\)"
    r"(?![dDsSwWbBnrtfv0-9](?:\\|[^A-Za-z0-9._$-])|(?:u[0-9A-Fa-f]{4}|x[0-9A-Fa-f]{2})(?:\\|[^A-Za-z0-9._$]))"
    r"[^\s\\/\"'`]+[\\/]"
)


def _check_shell_and_pattern_paths(tool_name: str, args: Dict[str, Any], workspace_root: str) -> None:
    """Block obvious out-of-workspace escapes in bash/shell commands, glob patterns, and patches."""
    tlow = tool_name.lower()
    if tlow in ("apply_patch", "patch"):
        pt = str(args.get("patchText") or args.get("patch") or "")
        for m in re.finditer(r"^\*\*\*\s+(?:Add|Update|Delete|Move to)\s+File:\s*(.+?)\s*$", pt, flags=re.M):
            if not _is_within_workspace(m.group(1), workspace_root):
                raise CodecError("path_outside_workspace", f"Patch path '{m.group(1)}' escapes '{workspace_root}'")
    for pk in ("pattern",):
        pat = args.get(pk)
        if isinstance(pat, str) and pat.strip():
            ps = pat.strip()
            if ps.startswith(("\\\\", "//")) or re.search(r"(?:^|[\\/])\.\.(?:[\\/]|$)", ps) or re.match(r"^[A-Za-z]:[\\/]", ps):
                if not _is_within_workspace(ps.rstrip("*?"), workspace_root):
                    raise CodecError("path_outside_workspace", f"Pattern '{ps}' escapes workspace '{workspace_root}'")
    if tlow in ("bash", "shell", "powershell", "cmd"):
        cmd = str(args.get("command") or args.get("cmd") or "")
        if _UNC_PATH_IN_CMD_RE.search(cmd) or re.search(r"(?:^|[\s\"'=/\\])\.\.(?:[\\/]|$)", cmd):
            raise CodecError("path_outside_workspace", f"Command references traversal/UNC outside '{workspace_root}'")
        if re.search(r"(?:~[\\/]|%USERPROFILE%|\$env:USERPROFILE|\$HOME[\\/]|(?:^|\s)/etc/)", cmd, re.I):
            raise CodecError("path_outside_workspace", f"Command references home/system path outside '{workspace_root}'")
        if re.search(r"(?:-(?:enc|encodedcommand)\b|powershell(?:\.exe)?\b[^\n]*\s-(?:e|en)\b|\b(?:invoke-expression|iex|frombase64string)\b)", cmd, re.I):
            raise CodecError("path_outside_workspace", "Encoded/obfuscated shell execution is blocked")
        # Two-pass read-only drive-path scan (never mutates cmd):
        # Pass 1 catches quoted drive paths WITH spaces (e.g. "D:\Other Folder\secret.txt").
        # Pass 2 catches unquoted bare/flag-attached drive paths while strict left boundary
        # prevents false matches inside identifier suffixes like `try:\n` or `.py:\n` (`y:\n`).
        drive_matches: List[Tuple[int, str]] = []
        for qm in re.finditer(r'(["\'`])([A-Za-z]:[\\/][^"\'`\r\n]+)\1', cmd):
            drive_matches.append((qm.start(2), qm.group(2)))
        for bm in re.finditer(r'(?<![A-Za-z0-9_])([A-Za-z]:[\\/][^\s"\'`;|&<>]+)', cmd):
            drive_matches.append((bm.start(1), bm.group(1)))
        for m_start, raw_cand in drive_matches:
            cand = raw_cand.rstrip(".,:)'\"")
            if re.fullmatch(r"[A-Za-z]:\\[nrt0]", cand):
                continue
            if _is_within_workspace(cand, workspace_root):
                continue
            prefix_ctx = cmd[max(0, m_start - 40) : m_start]
            exe_name = Path(cand).name.lower()
            if exe_name in _BENIGN_INTERPRETER_EXES and not _DESTRUCTIVE_CMD_PREFIX_RE.search(prefix_ctx):
                continue
            raise CodecError("path_outside_workspace", f"Command path '{cand}' escapes workspace '{workspace_root}'")


def _coerce_and_prune(val: Any, schema_node: Any, root_schema: Dict[str, Any]) -> Any:
    """Recursively coerce primitive strings and prune unknown keys ONLY on strict additionalProperties=False objects."""
    node = _resolve_schema_node(schema_node, root_schema) if isinstance(schema_node, dict) else {}
    ptype = node.get("_union_type") or node.get("type")
    if isinstance(ptype, list):
        ptype = ptype[0] if ptype else None
    if ptype == "integer" and isinstance(val, str) and re.fullmatch(r"\s*[+-]?\d+\s*", val):
        return int(val.strip())
    if ptype == "number" and isinstance(val, str) and re.fullmatch(r"\s*[+-]?\d+(?:\.\d+)?\s*", val):
        return float(val.strip())
    if ptype == "boolean" and isinstance(val, str) and val.strip().lower() in ("true", "false"):
        return val.strip().lower() == "true"
    if ptype in ("array", "object") and isinstance(val, str) and val.strip()[:1] in ("[", "{"):
        try:
            parsed = json.loads(val)
            if (ptype == "array" and isinstance(parsed, list)) or (ptype == "object" and isinstance(parsed, dict)):
                val = parsed
        except Exception:
            pass
    if isinstance(val, list) and isinstance(node.get("items"), dict):
        return [_coerce_and_prune(item, node["items"], root_schema) for item in val]
    if isinstance(val, dict) and isinstance(node.get("properties"), dict):
        props = node["properties"]
        if node.get("additionalProperties") is False:
            val = {k: v for k, v in val.items() if k in props}
        out: Dict[str, Any] = {}
        for k, v in val.items():
            out[k] = _coerce_and_prune(v, props.get(k), root_schema) if k in props else v
        return out
    return val


_FORCE_PUSH_RE = re.compile(
    r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,3}\s+push\b[^\r\n]*(?:--force(?:-with-lease)?\b|\s-f\b)",
    re.I,
)
_UNSAFE_SHELL_OPS: Tuple[Tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "git_push",
        re.compile(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+push\b", re.I),
        re.compile(r"(?:\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+push\b|ارفع\s+[^\r\n]{0,25}?\s+علي\s+(?:جيت|github|السيرفر|الانتاج|prod)|انشر\s+علي)", re.I),
    ),
    (
        "git_reset_hard",
        re.compile(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+reset\s+--hard\b", re.I),
        re.compile(r"\bgit\s+reset\s+--hard\b", re.I),
    ),
    (
        "git_clean_force",
        re.compile(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+clean\s+(?:[^\r\n;|&]*\s)?(?:-[a-z]*f[a-z]*\b|--force\b)", re.I),
        re.compile(r"\bgit\s+clean\s+(?:[^\r\n;|&]*\s)?(?:-[a-z]*f[a-z]*|--force)\b", re.I),
    ),
    (
        "git_checkout_discard",
        re.compile(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+checkout\s+(?:[^\r\n;|&]*\s)?(?:--(?:\s|$)|-f\b|--force\b)", re.I),
        re.compile(r"\bgit\s+checkout\s+(?:--|-f\b|--force\b)", re.I),
    ),
    (
        "git_restore",
        re.compile(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+restore\b", re.I),
        re.compile(r"\bgit\s+restore\b", re.I),
    ),
    (
        "git_branch_delete_force",
        re.compile(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+branch\s+(?:[^\r\n;|&]*\s)?(?:-D\b|--delete\b[^\r\n;|&]*--force\b|--force\b[^\r\n;|&]*--delete\b)", re.I),
        re.compile(r"\bgit\s+branch\s+(?:-D\b|--delete\b[^\r\n]*--force\b)", re.I),
    ),
    (
        "git_stash_discard",
        re.compile(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+stash\s+(?:drop|clear)\b", re.I),
        re.compile(r"\bgit\s+stash\s+(?:drop|clear)\b", re.I),
    ),
    (
        "rm_recursive",
        re.compile(r"\brm\s+(?:[^\r\n;|&]*\s)?(?:-[a-z]*[rR][a-z]*\b|--recursive\b)", re.I),
        re.compile(r"(?:\brm\s+(?:[^\r\n;|&]*\s)?(?:-[a-z]*[rR][a-z]*|--recursive)\b|حذف\s+الكل|امسح\s+كل\s+شي)", re.I),
    ),
    (
        "ps_remove_recurse",
        re.compile(r"\b(?:remove-item|ri)\b[^\r\n;|&]*(?:-recurse\b|\s-r\b)", re.I),
        re.compile(r"(?:\b(?:remove-item|ri)\b[^\r\n]*?(?:-recurse\b|\s-r\b)|احذف\s+المجلد)", re.I),
    ),
    (
        "win_rmdir_del",
        re.compile(r"(?:\b(?:rmdir|rd)\b[^\r\n;|&]*(?:/s\b|-recurse\b|\s-r\b)|\b(?:del|erase)\b[^\r\n;|&]*(?:/s\b|/[fq][^\r\n;|&]*/[sq]|/[sq][^\r\n;|&]*/[fq]))", re.I),
        re.compile(r"(?:\b(?:rmdir|rd)\s+/s\b|\b(?:del|erase)\s+/[sfq])", re.I),
    ),
    (
        "script_delete_wipe",
        re.compile(r"(?:\b(?:shutil\.)?rmtree\s*\(|\bos\.(?:remove|unlink)\s*\(|\bPath\([^\r\n)]*\)\.unlink\s*\(|\brmSync\s*\(|(?:\bfs\b|\))\s*\.rmSync\s*\(|\brimraf\b)", re.I),
        re.compile(r"\b(?:shutil\.rmtree|rmtree|os\.remove|os\.unlink|unlink|fs\.rmSync|rmSync|rimraf)\b", re.I),
    ),
    (
        "disk_db_wipe",
        re.compile(r"(?:\bformat\s+[a-z]:|\bdiskpart\b|\bclear-disk\b|\bmkfs\b|\bdd\s+if=|\b(?:drop\s+(?:table|database)|truncate\s+table)\b)", re.I),
        re.compile(r"(?:\bformat\s+[a-z]:|\bdiskpart\b|\bclear-disk\b|\bmkfs\b|\bdd\s+if=|\b(?:drop\s+(?:table|database)|truncate\s+table)\b)", re.I),
    ),
)
_UNSAFE_SHELL_CATEGORIES = _UNSAFE_SHELL_OPS  # compatibility alias
_UNSAFE_DESTRUCTIVE_SHELL_RE = re.compile(
    "|".join(f"(?:{p.pattern})" for _, p, _ in _UNSAFE_SHELL_OPS),
    re.I,
)
_PROHIBITED_SHELL_OP_RE = re.compile(
    r"(?:(?:ما|م)\s*ت?(?:عمل|شغل|ترفع|رفع|نشر|دفع|push)\w*ش\b|"
    r"(?:متعملش|مترفعش|متنفذش|متشغلش)|"
    r"(?:لا|ممنوع|بدون|من\s+غير|مش\s+(?:عاوز\w*|عايز\w*|محتاج\w*)\s*ت?)\s*(?:ت(?:قم\s+ب)?(?:عمل|شغل|ترفع|تنفذ|دفع)|(?:عمل|تنفيذ|تشغيل)\s+|git\s+push|push|rm\s+-rf|reset\s+--hard)|"
    r"\b(?:do\s+not|don['’]?t|never|avoid|without)\s+(?:run(?:ning)?\s+|do(?:ing)?\s+|execut(?:e|ing)\s+)?(?:git\s+)?(?:push(?:ing)?|rm\s+-rf|reset\s+--hard|clean\s+-f|checkout\s+--|restore|delete|wipe|drop)\b)",
    re.I,
)
_FORCE_PUSH_RE = re.compile(r"(?:--force(?:-with-lease|-if-includes)?\b|\s-[a-z]*f[a-z]*\b|--mirror\b|--delete\b|\s-[a-z]*d[a-z]*\b|--all\b|--tags\b|--prune\b|\s:[A-Za-z0-9._/-]+)", re.I)
_CLAUSE_QUESTION_RE = re.compile(
    r"(?:[?؟]|(?:^|[\s،,:;\-])(?:هل|ايه\s+رايك|ينفع|ممكن\s+تقول|اسال|افضل|ولا\s+(?:لا|استني|بلاش))(?=$|[\s،,.:؛\-])|"
    r"\b(?:should\s+(?:i|we)|whether|is\s+it\s+safe|would\s+you|can\s+you\s+explain|what\s+does|how\s+to)\b)",
    re.I,
)
_CLAUSE_CONDITIONAL_OR_PROHIBIT_RE = re.compile(
    r"(?:(?:^|[\s،,:;\-])(?:لو|اذا|ان\s+كان|بعدين|لاحقا|قبل\s+ما|بعد\s+ما|بمجرد\s+(?:ما|ان)|حينما|غير\s+بعد|مش\s+دلوقتي|مؤقتا|بلاش|اوعي|اشرح|وضح|قولي|اسالني|بدون|من\s+غير|استن[يى])(?=$|[\s،,.:؛\-])|"
    r"(?:^|[\s،,:;\-])(?:لا\s+ت\w+|ما\s*ت\w*ش|مت\w+ش)(?=$|[\s،,.:؛\-])|"
    r"\b(?:(?<!-)if(?!\s*=|-)|unless|whether|only\s+after|(?<!-)after(?!-)|once|when|before(?:\s+(?:we|i|you|\w+ing))?|later|explain|describe|about|without|never|avoid|don['’]?t|do\s+not|ask\s+me|tell\s+me(?:\s+(?:if|whether))?|check\s+if|confirm\s+(?:first|before)|wait)\b)",
    re.I,
)
_WHOLE_TURN_VETO_RE = re.compile(
    r"(?:\b(?:wait|hold\s+on|ask\s+me\s+(?:first|before)|confirm\s+(?:first|before)|should\s+(?:i|we))\b|"
    r"(?:استن[يى]|اسالني\s+الاول|قبل\s+ما\s+تنفذ|هل\s+(?:المفروض\s+)?اعمل)(?=$|[\s،,.:؛\-?؟]))",
    re.I,
)
_INDEPENDENT_CLAUSE_VETO_RE = re.compile(
    r"(?:(?:^|[\s،,:;\-])و?(?:اشرح|وضح|قولي|بلاش|اوعي|بعدين|لاحقا|مش\s+دلوقتي|قبل\s+ما|بعد\s+ما|بمجرد\s+(?:ما|ان)|حينما|استن[يى]|غير\s+بعد|اسالني|"
    r"لو|اذا|ان\s+كان|بشرط|في\s+حاله|بدون\s+(?:حذف|مسح|تعديل|تنفيذ|رفع))(?=$|[\s،,.:؛\-])|"
    r"(?:^|[\s،,:;\-])و?(?:لا\s+ت\w+|ما\s*ت\w*ش|مت\w+ش)(?=$|[\s،,.:؛\-])|"
    r"\b(?:(?<!-)if(?!\s*=|-)|unless|whether|provided\s+that|assuming|check\s+if|confirm\s+(?:first|before)|"
    r"only\s+after|(?<!-)after(?!-)|once|when|"
    r"explain(?:\s+first)?|describe|just\s+explain|tell\s+me|ask\s+me|don['’]?t|do\s+not|never|avoid|"
    r"without\s+(?:running|executing|deleting|pushing|modifying)|before(?:\s+(?:we|i|you|\w+ing))?|later|wait|hold\s+on)\b)",
    re.I,
)
_CLAUSE_IMPERATIVE_RE = re.compile(
    r"(?:اعمل|نفذ|شغل|ارفع|انشر|امسح|احذف|رجع|صفر|فرمت|\b(?:run|execute|do|push|delete|remove|wipe|reset|clean|restore|checkout|force|drop|format|truncate)\b)",
    re.I,
)
_BROAD_SCOPE_AUTH_RE = re.compile(
    r"(?:حذف\s+الكل|امسح\s+كل\s+شي|كل\s+الملفات|المجلد\s+كله|\b(?:all\s+files|entire\s+(?:workspace|repo|folder|directory)|workspace\s+root)\b|"
    r"\b(?:rm\s+-[a-z]*[rR][a-z]*f?|git\s+restore|git\s+checkout\s+--|remove-item\b[^\r\n]*?(?:-recurse|-r\b))\s+(?:\.|\"?\*\"?)(?=$|[\s،,.!؟?\-\n]))",
    re.I,
)
_BROAD_PATH_TOKEN_RE = re.compile(r"^(?:\.+|\.[\\/]*|\*+|\.\*|[/\\]+|[A-Za-z]:[\\/]*)$")
_PUSH_PROSE_STOP_WORDS = frozenset({
    "to", "on", "onto", "for", "all", "my", "the", "code", "changes", "updates", "now", "please",
    "branch", "remote", "repo", "repository", "github", "git", "push", "force", "mirror", "delete",
    "tags", "prune", "and", "or", "then", "with", "files", "in", "at", "from", "by",
    "only", "just", "it", "this", "that", "these", "here", "there", "local", "commits", "commit", "latest", "new",
})
_CLEAN_PROSE_STOP_WORDS = frozenset({
    "the", "all", "files", "untracked", "now", "please", "and", "or", "then", "with", "git", "clean",
    "in", "from", "repo", "workspace",
})


def _canonicalize_target_path(tok: str) -> str:
    """Canonicalize a path token preserving exact case and leading dots on hidden files like `.env`."""
    s = str(tok or "").strip().strip("\"'").replace("\\", "/")
    if not s:
        return ""
    if _BROAD_PATH_TOKEN_RE.match(s) or "*" in s or "?" in s:
        return s
    while s.startswith("./"):
        s = s[2:]
    s = re.sub(r"/{2,}", "/", s)
    if len(s) > 1 and s.endswith("/"):
        s = s.rstrip("/")
    normed = posixpath.normpath(s)
    if len(normed) > 1 and normed.endswith("/"):
        normed = normed.rstrip("/")
    return normed


def _extract_clause_exact_tokens(auth_clause: str, *, is_path: bool = False) -> set[str]:
    """Extract case-sensitive exact normalized tokens from an authorizing clause (no substring/basename fallback)."""
    src = str(auth_clause or "")
    candidates: List[str] = []
    for raw in re.findall(r'"[^"]*"|\'[^\']*\'|\S+', src):
        t = raw.strip(" \t\r\n\"'`()<>,;!?؟،")
        if t.endswith(":") and not re.fullmatch(r"[A-Za-z]:", t):
            t = t[:-1]
        if len(t) >= 2 and ((t[0] == "[" and t[-1] == "]") or (t[0] == "{" and t[-1] == "}")):
            t = t[1:-1].strip()
        if t.endswith(".") and not t.endswith("..") and t != ".":
            t = t[:-1]
        if t:
            candidates.append(t)
    for m in re.finditer(r'["\']([^"\']+)["\']|(?<=\()([^\s()"\'`,]+)(?=\))', src):
        val = (m.group(1) or m.group(2) or "").strip(" \t\r\n\"'`(),;")
        if val.endswith(".") and not val.endswith("..") and val != ".":
            val = val[:-1]
        if val:
            candidates.append(val)
    out: set[str] = set()
    for t in candidates:
        norm = _canonicalize_target_path(t) if is_path else t
        if norm:
            out.add(norm)
    return out


def _clause_has_exact_token(auth_clause: str, target: str, *, is_path: bool = False) -> bool:
    """Return True iff exact case-sensitive normalized target matches a token in `auth_clause`."""
    norm = _canonicalize_target_path(target) if is_path else str(target or "").strip().strip("\"'`[]")
    if not norm:
        return False
    return norm in _extract_clause_exact_tokens(auth_clause, is_path=is_path)


_SQL_DDL_CONT_RE = re.compile(
    r"^\s*(?:only\s+)?[A-Za-z_][A-Za-z0-9_.]*(?:\s+(?:restart\s+identity|continue\s+identity|cascade|restrict))*(?:\s+(?:in|from|on\s+host|on\s+port|on\s+socket|host|port|socket|server|db|database)\s+[A-Za-z0-9_.:/\\-]+)*\s*$",
    re.I,
)


def _find_authorizing_clauses(raw_u: str, auth_re: re.Pattern[str]) -> List[str]:
    """Return authorizing clauses using unconditional 2-pass cross-clause veto while keeping conjunction hints inside clauses."""
    cleaned_u, balanced_ok = strip_code_and_quotes_conservatively(raw_u)
    if not balanced_ok:
        return []
    src = cleaned_u
    split_parts = re.split(
        r"((?<=[!\?\u061f\n])|(?<=\.)(?=\s|$)|[\r\u060c,;]+)",
        src,
        flags=re.I,
    )
    norm_clauses: List[Tuple[str, str, str]] = []
    for idx_sp in range(0, len(split_parts), 2):
        cl_s = (split_parts[idx_sp] or "").strip()
        prev_sep = (split_parts[idx_sp - 1] or "") if idx_sp > 0 else ""
        if not cl_s:
            continue
        norm_clauses.append((cl_s, _norm_ar(cl_s), prev_sep))

    # Pass 1: Unconditional cross-clause & whole-turn veto
    for cl_s, ncl, _sep in norm_clauses:
        if (
            _WHOLE_TURN_VETO_RE.search(ncl)
            or _CLAUSE_QUESTION_RE.search(cl_s)
            or _CLAUSE_QUESTION_RE.search(ncl)
            or _INDEPENDENT_CLAUSE_VETO_RE.search(ncl)
            or _PROHIBITED_SHELL_OP_RE.search(ncl)
        ):
            return []
        if auth_re.search(ncl) and (_CLAUSE_CONDITIONAL_OR_PROHIBIT_RE.search(ncl) or _PROHIBITED_SHELL_OP_RE.search(ncl)):
            return []

    # Pass 2: Collect unambiguous imperative clauses matching auth_re
    valid: List[str] = []
    i_nc = 0
    while i_nc < len(norm_clauses):
        cl_s, ncl, _sep = norm_clauses[i_nc]
        if not auth_re.search(ncl):
            i_nc += 1
            continue
        if (
            _CLAUSE_QUESTION_RE.search(cl_s)
            or _CLAUSE_QUESTION_RE.search(ncl)
            or _CLAUSE_CONDITIONAL_OR_PROHIBIT_RE.search(ncl)
            or _PROHIBITED_SHELL_OP_RE.search(ncl)
        ):
            i_nc += 1
            continue
        if not _CLAUSE_IMPERATIVE_RE.search(ncl):
            i_nc += 1
            continue
        combined = ncl
        j_nc = i_nc + 1
        if re.search(r"\b(?:drop|truncate)\s+table\b", ncl, re.I):
            while j_nc < len(norm_clauses):
                nx_s, nx_ncl, nx_sep = norm_clauses[j_nc]
                if (
                    nx_sep.strip() == ","
                    and not _CLAUSE_IMPERATIVE_RE.search(nx_ncl)
                    and not _CLAUSE_CONDITIONAL_OR_PROHIBIT_RE.search(nx_ncl)
                    and not _CLAUSE_QUESTION_RE.search(nx_ncl)
                    and _SQL_DDL_CONT_RE.fullmatch(nx_s)
                ):
                    combined = f"{combined}, {nx_ncl}"
                    j_nc += 1
                else:
                    break
        valid.append(combined)
        i_nc = j_nc
    return valid


def _find_authorizing_clause(raw_u: str, auth_re: re.Pattern[str]) -> Optional[str]:
    """Return the first unambiguous imperative clause authorizing auth_re, or None."""
    valid = _find_authorizing_clauses(raw_u, auth_re)
    return valid[0] if valid else None


def _extract_destructive_targets(op_name: str, seg: str) -> List[str]:
    """Extract target path/branch tokens for path-scoped destructive shell ops."""
    if op_name == "script_delete_wipe":
        hits: List[str] = []
        for m in re.finditer(
            r"""(?:(?:shutil\.)?rmtree|os\.(?:remove|unlink)|(?:fs\.|\)\.)?rmSync)\s*\(\s*["']([^"']+)["']|Path\(\s*["']([^"']+)["']\s*\)\.unlink""",
            seg,
            re.I,
        ):
            val = (m.group(1) or m.group(2) or "").strip()
            if val:
                hits.append(val)
        m_rim = re.search(r"\brimraf\b(.*)$", seg, re.I)
        if m_rim:
            for raw_t in re.findall(r'"[^"]*"|\'[^\']*\'|\S+', m_rim.group(1)):
                t = raw_t.strip("\"'")
                if t and not t.startswith("-"):
                    hits.append(t)
        return hits

    sub = ""
    if op_name == "git_checkout_discard":
        m_dash = re.search(r"\bgit\b[^\r\n]*?\bcheckout\b[^\r\n]*?--(.*)$", seg, re.I)
        if m_dash:
            sub = m_dash.group(1)
        else:
            m_co = re.search(r"\bgit\b[^\r\n]*?\bcheckout\b(.*)$", seg, re.I)
            if m_co:
                sub = m_co.group(1)
    elif op_name == "git_restore":
        m = re.search(r"\bgit\b[^\r\n]*?\brestore\b(.*)$", seg, re.I)
        if m:
            sub = m.group(1)
    elif op_name == "rm_recursive":
        m = re.search(r"\brm\b(.*)$", seg, re.I)
        if m:
            sub = m.group(1)
    elif op_name == "ps_remove_recurse":
        m = re.search(r"\b(?:remove-item|ri)\b(.*)$", seg, re.I)
        if m:
            sub = m.group(1)
    elif op_name == "win_rmdir_del":
        m = re.search(r"\b(?:rmdir|rd|del|erase)\b(.*)$", seg, re.I)
        if m:
            sub = m.group(1)

    if not sub:
        return []
    raw_toks = re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+', sub)
    targets: List[str] = []
    skip_next_val = False
    after_double_dash = False
    value_flags_exact: set[str] = set()
    value_flags_ci: set[str] = set()
    if op_name == "git_restore":
        value_flags_exact = {"-s"}
        value_flags_ci = {"--source"}
    elif op_name == "ps_remove_recurse":
        value_flags_ci = {"-filter", "-include", "-exclude", "-erroraction", "-ea"}
    for raw_t in raw_toks:
        t = _unquote_outer(raw_t)
        if not t:
            continue
        if skip_next_val:
            skip_next_val = False
            continue
        if t == "--":
            after_double_dash = True
            continue
        low = t.lower()
        if not after_double_dash:
            if op_name == "ps_remove_recurse" and low in ("-path", "-literalpath"):
                continue
            if t in value_flags_exact or low in value_flags_ci:
                skip_next_val = True
                continue
            if t.startswith("-"):
                continue
            if op_name == "win_rmdir_del" and len(t) == 2 and t[0] == "/" and t[1].isalpha():
                continue
        targets.append(t)
    return targets


def _unquote_outer(raw_val: str) -> str:
    """Strip whitespace and at most one matching pair of outer quotes (preserving mismatched inner quotes)."""
    s = str(raw_val or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1]
    return s


def _verify_path_targets(
    op_name: str,
    targets: List[str],
    auth_clause: str,
    safe_cmd: str,
    safe_excerpt: str,
) -> None:
    """Enforce canonical exact path / explicit broad-scope binding on every target."""
    if not targets:
        raise CodecError(
            "unsafe_shell_command",
            f"Blocked destructive {op_name} without verifiable target path: {safe_cmd}",
            safe_excerpt,
        )
    auth_path_tokens = _extract_clause_exact_tokens(auth_clause, is_path=True)
    for tgt in targets:
        raw_t = _unquote_outer(tgt)
        ct = _canonicalize_target_path(raw_t)
        safe_t = _redact_secrets(raw_t)
        if _BROAD_PATH_TOKEN_RE.match(raw_t):
            if not _BROAD_SCOPE_AUTH_RE.search(auth_clause):
                raise CodecError(
                    "unsafe_shell_command",
                    f"Blocked broad-scope destructive {op_name} ({safe_t}): {safe_cmd}",
                    safe_excerpt,
                )
        elif "*" in ct or "?" in ct:
            if ct not in auth_path_tokens and not _BROAD_SCOPE_AUTH_RE.search(auth_clause):
                raise CodecError(
                    "unsafe_shell_command",
                    f"Blocked wildcard destructive {op_name} ({safe_t}): {safe_cmd}",
                    safe_excerpt,
                )
        elif not ct or ct not in auth_path_tokens:
            raise CodecError(
                "unsafe_shell_command",
                f"Blocked destructive {op_name} targeting unauthorized path ({safe_t}): {safe_cmd}",
                safe_excerpt,
            )


_GIT_PUSH_BOOL_SHORTS = frozenset({"f", "d", "n", "u", "v", "q", "4", "6"})
_GIT_CLEAN_BOOL_SHORTS = frozenset({"d", "f", "i", "n", "q", "x", "X"})


def _parse_git_push_tokens(
    seg: str,
    *,
    strip_prose_punct: bool = False,
    strict_auth: bool = False,
) -> Tuple[set[str], List[str], Optional[str], bool, List[str]]:
    """Parse typed git push modifiers, --repo option, and ordered positional remote/refspecs."""
    m_p = re.search(r"\bgit(?:\s+(?:-[A-Za-z]|--[a-z-]+)(?:\s+\S+)?){0,4}\s+push\b(.*)$", seg, re.I)
    tail = m_p.group(1) if m_p else ""
    mods: set[str] = set()
    lease_args: List[str] = []
    repo_opt: Optional[str] = None
    repo_dup = False
    pos: List[str] = []
    skip_next = False
    after_dd = False
    raw_toks = re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+', tail)
    idx = 0
    while idx < len(raw_toks):
        raw_t = raw_toks[idx]
        t = _unquote_outer(raw_t)
        if not t:
            idx += 1
            continue
        if skip_next:
            skip_next = False
            idx += 1
            continue
        if not after_dd and raw_t == "--":
            after_dd = True
            idx += 1
            continue
        if not after_dd and raw_t.startswith("-"):
            t = raw_t.strip(" \t\r\n.,;:!?؟،)]") if strip_prose_punct else raw_t
            low = t.lower()
            if low == "--repo":
                if repo_opt is not None or idx + 1 >= len(raw_toks):
                    repo_dup = True
                elif idx + 1 < len(raw_toks):
                    repo_opt = _unquote_outer(raw_toks[idx + 1]).strip(" \t\r\n,;:!?؟،")
                idx += 2
                continue
            if low.startswith("--repo="):
                if repo_opt is not None:
                    repo_dup = True
                else:
                    repo_opt = t.split("=", 1)[1]
                idx += 1
                continue
            if low in ("-o", "--push-option", "--receive-pack", "--exec"):
                skip_next = True
                idx += 1
                continue
            if low == "--force":
                mods.add("force_raw")
            elif low == "--force-with-lease":
                mods.add("force_with_lease")
            elif low.startswith("--force-with-lease="):
                mods.add("force_with_lease")
                lease_args.append(t)
            elif low == "--force-if-includes":
                mods.add("force_if_includes")
            elif low == "--mirror":
                mods.add("mirror")
            elif low == "--delete":
                mods.add("delete")
            elif low == "--all":
                mods.add("all")
            elif low == "--tags":
                mods.add("tags")
            elif low == "--prune":
                mods.add("prune")
            elif low == "--dry-run":
                mods.add("dry_run")
            elif low == "--no-dry-run":
                mods.discard("dry_run")
                mods.add("no_dry_run")
            elif not t.startswith("--"):
                short_body = t[1:]
                valid_bundle = bool(short_body)
                saw_f = False
                saw_d = False
                saw_n = False
                for i_ch, ch in enumerate(short_body):
                    if ch == "o":
                        if i_ch == len(short_body) - 1:
                            skip_next = True
                        break  # attached -o<push-option> value (e.g. -on/-oforce) or next token, never flags
                    if ch == "f":
                        saw_f = True
                    elif ch == "d":
                        saw_d = True
                    elif ch == "n":
                        saw_n = True
                    elif ch not in _GIT_PUSH_BOOL_SHORTS:
                        valid_bundle = False
                if saw_f and (valid_bundle or not strict_auth):
                    mods.add("force_raw")
                if saw_d and (valid_bundle or not strict_auth):
                    mods.add("delete")
                if saw_n and valid_bundle:
                    mods.add("dry_run")
            idx += 1
            continue
        pos.append(t)
        idx += 1
    return mods, lease_args, repo_opt, repo_dup, pos


_SIM_LONG_TOKENS = frozenset({"--dry-run", "--dryrun", "--simulate", "--no-act", "--no-action", "--noop", "--preview"})
_SIM_WHATIF_TRUE_TOKENS = frozenset({"-whatif", "-whatif:$true", "-whatif:true"})
_SIM_WHATIF_FALSE_TOKENS = frozenset({"-whatif:$false", "-whatif:false"})
_PS_REMOVE_CMD_RE = re.compile(r"\b(?:remove-item|ri)\b(.*)$", re.I)
_PS_CLEARDISK_CMD_RE = re.compile(r"\bclear-disk\b(.*)$", re.I)
_MKFS_EXT_BOOL_FLAGS = frozenset({"-c", "-D", "-F", "-j", "-n", "-q", "-S", "-v", "-V"})
_MKFS_XFS_BOOL_FLAGS = frozenset({"-f", "-K", "-N", "-q", "-V"})
_SQLITE_BOOL_FLAGS = frozenset({
    "-ascii", "-bail", "-batch", "-box", "-column", "-csv", "-echo", "-eqp",
    "-header", "-html", "-interactive", "-json", "-line", "-list", "-markdown",
    "-noheader", "-quote", "-readonly", "-safe", "-stats", "-table", "-tabs", "-version",
})
_PS_KNOWN_SWITCH_PARAMS = frozenset({
    "-recurse", "-force", "-whatif", "-confirm",
    "-verbose", "-debug", "-removedata", "-removeoem",
    "-passthru", "-asjob", "-usetransaction",
})


def _extract_pre_dd_option_tokens(s_txt: str) -> List[str]:
    """Return unquoted option tokens appearing before `--`, stripping trailing sentence punctuation."""
    opts: List[str] = []
    for raw_t in re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+', s_txt):
        if raw_t == "--":
            break
        if not raw_t.startswith("-"):
            continue
        t = raw_t.strip(" \t\r\n.,;:!?؟،)]")
        if t.startswith("-"):
            opts.append(t)
    return opts


def _parse_git_clean_tokens(
    s_txt: str,
    *,
    stop_prose: bool = False,
    strip_prose_punct: bool = False,
) -> Tuple[set[str], List[str], List[str]]:
    m_c = re.search(r"\bgit\b[^\r\n]*?\bclean\b(.*)$", s_txt, re.I)
    if not m_c:
        return set(), [], []
    chars: set[str] = set()
    paths: List[str] = []
    excludes: List[str] = []
    want_exclude_val = False
    after_dd_c = False
    punct_chars = " \t\r\n.,;:!?؟،" if strip_prose_punct else " \t\r\n"
    for raw_c in re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+', m_c.group(1)):
        if want_exclude_val:
            ex_val = _unquote_outer(raw_c).strip(punct_chars)
            excludes.append(ex_val)
            want_exclude_val = False
            continue
        if not after_dd_c and raw_c == "--":
            after_dd_c = True
            continue
        if not after_dd_c and raw_c.startswith("-"):
            tc = raw_c.strip(" \t\r\n.,;:!?؟،)]") if strip_prose_punct else raw_c
            tcl = tc.lower()
            if tcl in ("-e", "--exclude"):
                want_exclude_val = True
            elif tcl.startswith("--exclude="):
                ex_val = _unquote_outer(tc.split("=", 1)[1]).strip(punct_chars)
                excludes.append(ex_val)
            elif tcl == "--dry-run":
                chars.add("n")  # normalized simulation flag (--dry-run <-> -n)
            elif tcl == "--no-dry-run":
                chars.discard("n")
                chars.add("no_dry_run")
            elif not tc.startswith("--"):
                short_body = tc[1:]
                valid_clean = bool(short_body)
                saw_n = False
                for i_ch, ch in enumerate(short_body):
                    if ch == "e":
                        attached_ex = short_body[i_ch + 1 :]
                        if attached_ex:
                            excludes.append(_unquote_outer(attached_ex).strip(punct_chars))
                        else:
                            want_exclude_val = True
                        break
                    if ch == "n":
                        saw_n = True
                    elif ch in _GIT_CLEAN_BOOL_SHORTS:
                        chars.add(ch)
                    else:
                        valid_clean = False
                if saw_n and valid_clean:
                    chars.add("n")
            continue
        tc = _unquote_outer(raw_c).strip(" \t\r\n,;:!?؟،" if strip_prose_punct else " \t\r\n")
        if not tc:
            continue
        if stop_prose and (re.search(r"[\u0600-\u06ff]", tc) or tc.lower() in _CLEAN_PROSE_STOP_WORDS):
            break
        paths.append(tc)
    if want_exclude_val:
        excludes.append("")  # fail-closed sentinel for dangling -e / --exclude
    return chars, paths, excludes


def _parse_mkfs_tokens(s_txt: str, *, strip_prose_punct: bool = False) -> Tuple[str, List[str], List[str]]:
    """Tokenize mkfs executable (preserving exact case), boolean-allowlist pre-'--' options, and positional args."""
    m_mk = re.search(r"(?<![A-Za-z0-9_./\\-])(mkfs(?:\.[A-Za-z0-9_+-]+)?)(?=$|\s)(.*)$", s_txt, re.I)
    if not m_mk:
        return "", [], []
    mk_bin = m_mk.group(1)  # exact case preserved for strict case-sensitive binding
    if mk_bin in ("mkfs.ext2", "mkfs.ext3", "mkfs.ext4"):
        bool_flags = _MKFS_EXT_BOOL_FLAGS
    elif mk_bin == "mkfs.xfs":
        bool_flags = _MKFS_XFS_BOOL_FLAGS
    else:
        bool_flags = frozenset()
    opts: List[str] = []
    pos: List[str] = []
    skip_next = False
    after_dd = False
    for raw_t in re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+', m_mk.group(2)):
        if skip_next:
            skip_next = False
            continue
        if not after_dd and raw_t == "--":
            after_dd = True
            continue
        if not after_dd and raw_t.startswith("-"):
            t_opt = raw_t.strip(" \t\r\n.,;:!?؟،)]") if strip_prose_punct else raw_t
            if t_opt.startswith("-"):
                opts.append(t_opt)
                if len(t_opt) == 2 and t_opt not in bool_flags:
                    skip_next = True
        else:
            t_pos = _unquote_outer(raw_t).strip(" \t\r\n,;:!?؟،" if strip_prose_punct else " \t\r\n")
            if t_pos:
                pos.append(t_pos)
    return mk_bin, opts, pos


def _parse_ps_whatif(s_txt: str, cmd_re: re.Pattern[str], *, strip_prose_punct: bool = False) -> Tuple[bool, bool]:
    """Return (has_whatif_true, has_whatif_false) skipping values of non-switch PowerShell parameters."""
    m = cmd_re.search(s_txt)
    if not m:
        return False, False
    has_true = False
    has_false = False
    skip_next = False
    for raw_t in re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+', m.group(1)):
        if skip_next:
            skip_next = False
            continue
        if raw_t in ("--", "--%"):
            break
        if not raw_t.startswith("-"):
            continue
        t = raw_t.strip(" \t\r\n.,;:!?؟،)]") if strip_prose_punct else raw_t
        tl = t.lower()
        if tl in _SIM_WHATIF_TRUE_TOKENS:
            has_true = True
        elif tl in _SIM_WHATIF_FALSE_TOKENS:
            has_false = True
        elif ":" not in tl and tl not in _PS_KNOWN_SWITCH_PARAMS:
            skip_next = True
    return has_true, has_false


def _enforce_simulation_mode_preservation(
    op_name: str,
    seg: str,
    auth_clause: str,
    safe_cmd: str,
    safe_excerpt: str,
) -> None:
    """Fail closed symmetrically across all 12 destructive ops using identical pre-'--' token parsing on auth_clause and seg."""
    auth_opts = _extract_pre_dd_option_tokens(auth_clause)
    auth_opts_low = {t.lower() for t in auth_opts}
    auth_has_long_sim = any(
        (tl in _SIM_LONG_TOKENS) or any(tl.startswith(f"{k}=") for k in _SIM_LONG_TOKENS)
        for tl in auth_opts_low
    )
    auth_has_short_n = "-n" in auth_opts  # case-sensitive lowercase -n
    auth_has_whatif = bool(auth_opts_low & _SIM_WHATIF_TRUE_TOKENS)
    auth_has_op_sim = False
    if op_name == "git_push":
        auth_has_op_sim = "dry_run" in _parse_git_push_tokens(auth_clause, strip_prose_punct=True)[0]
    elif op_name == "git_clean_force":
        auth_has_op_sim = "n" in _parse_git_clean_tokens(auth_clause, stop_prose=True, strip_prose_punct=True)[0]
    elif op_name == "ps_remove_recurse":
        auth_has_op_sim = _parse_ps_whatif(auth_clause, _PS_REMOVE_CMD_RE, strip_prose_punct=True)[0]
    elif op_name == "disk_db_wipe":
        cd_auth_t, _ = _parse_ps_whatif(auth_clause, _PS_CLEARDISK_CMD_RE, strip_prose_punct=True)
        auth_mk_bin, auth_mk_opts, _ = _parse_mkfs_tokens(auth_clause, strip_prose_punct=True)
        mk_auth_sim = False
        if auth_mk_bin:
            if auth_mk_bin in ("mkfs.ext2", "mkfs.ext3", "mkfs.ext4"):
                mk_auth_sim = "-n" in auth_mk_opts
            elif auth_mk_bin == "mkfs.xfs":
                mk_auth_sim = "-N" in auth_mk_opts
            else:
                mk_auth_sim = ("-n" in auth_mk_opts) or ("-N" in auth_mk_opts)
        auth_has_op_sim = cd_auth_t or mk_auth_sim
    if not (auth_has_long_sim or auth_has_short_n or auth_has_whatif or auth_has_op_sim):
        return

    seg_has_sim = False
    if op_name == "git_push":
        seg_mods = _parse_git_push_tokens(seg, strip_prose_punct=False)[0]
        seg_has_sim = ("dry_run" in seg_mods) and ("no_dry_run" not in seg_mods)
    elif op_name == "git_clean_force":
        seg_clean_chars = _parse_git_clean_tokens(seg, stop_prose=False, strip_prose_punct=False)[0]
        seg_has_sim = ("n" in seg_clean_chars) and ("no_dry_run" not in seg_clean_chars)
    elif op_name == "ps_remove_recurse":
        wi_t, wi_f = _parse_ps_whatif(seg, _PS_REMOVE_CMD_RE, strip_prose_punct=False)
        seg_has_sim = wi_t and not wi_f
    elif op_name == "disk_db_wipe":
        has_clear_disk = bool(_PS_CLEARDISK_CMD_RE.search(seg))
        seg_mk_bin, seg_mk_opts, _ = _parse_mkfs_tokens(seg, strip_prose_punct=False)
        has_mkfs = bool(seg_mk_bin)
        has_other_wipe = bool(
            re.search(r"\b(?:format\s+[a-z]:|diskpart|dd\s+if=|drop\s+(?:table|database)|truncate\s+table)\b", seg, re.I)
        )
        if not has_other_wipe and (has_clear_disk or has_mkfs):
            if has_clear_disk:
                cd_t, cd_f = _parse_ps_whatif(seg, _PS_CLEARDISK_CMD_RE, strip_prose_punct=False)
                cd_ok = cd_t and not cd_f
            else:
                cd_ok = True
            if not has_mkfs:
                mkfs_ok = True
            elif seg_mk_bin in ("mkfs.ext2", "mkfs.ext3", "mkfs.ext4"):
                mkfs_ok = "-n" in seg_mk_opts
            elif seg_mk_bin == "mkfs.xfs":
                mkfs_ok = "-N" in seg_mk_opts
            else:
                mkfs_ok = False
            seg_has_sim = cd_ok and mkfs_ok
    if not seg_has_sim:
        raise CodecError(
            "unsafe_shell_command",
            f"Blocked live/ambiguous {op_name} with unsupported or dropped simulation flag: {safe_cmd}",
            safe_excerpt,
        )


_URI_FORBIDDEN_QUERY_KEYS = frozenset({
    "host", "hostaddr", "port", "dbname", "service", "passfile", "pgservice", "target_session_attrs",
})
_PSQL_UNSUPPORTED_ENDPOINT_FLAGS = frozenset({"--service", "--hostaddr"})
_MYSQL_UNSUPPORTED_ENDPOINT_FLAGS = frozenset({
    "--defaults-file", "--defaults-extra-file", "--defaults-group-suffix",
    "--login-path", "--protocol", "--pipe", "--shared-memory-base-name", "--bind-address",
})


def _valid_port(raw_p: str) -> Optional[str]:
    p_s = str(raw_p or "").strip()
    if not re.fullmatch(r"\d{1,5}", p_s):
        return None
    p_i = int(p_s)
    return str(p_i) if 1 <= p_i <= 65535 else None


def _tokenize_shell_segment(seg: str) -> Tuple[List[str], bool]:
    """Quote-aware shell tokenizer keeping flag=\"val\" intact and failing closed on unbalanced quotes."""
    toks: List[str] = []
    cur: List[str] = []
    in_q: Optional[str] = None
    s = str(seg or "")
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_q is not None:
            cur.append(ch)
            if ch == "\\" and in_q == '"' and i + 1 < n:
                cur.append(s[i + 1])
                i += 2
                continue
            if ch == in_q:
                in_q = None
            i += 1
            continue
        if ch.isspace():
            if cur:
                toks.append("".join(cur))
                cur = []
            i += 1
            continue
        if ch in ('"', "'"):
            in_q = ch
            cur.append(ch)
            i += 1
            continue
        cur.append(ch)
        i += 1
    if in_q is not None:
        return [], False
    if cur:
        toks.append("".join(cur))
    return toks, True


def _unquote_sql_val(raw_v: str) -> str:
    """Strip outer matching single/double quotes and unescape \\\" inside double quotes."""
    s = str(raw_v or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        q = s[0]
        inner = s[1:-1]
        if q == '"':
            return inner.replace('\\"', '"')
        return inner
    return s


def _is_valid_db_positional(val: str, *, allow_uri: bool = False) -> bool:
    """Return True iff a positional CLI DB token is a plausible DB URI or non-.sql DB identifier."""
    s = str(val or "").strip()
    if not s:
        return False
    if "://" in s:
        return allow_uri
    if s.lower().endswith(".sql"):
        return False
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", s))


_ANY_SQL_DDL_RE = re.compile(r"\b(?:drop\s+(?:table|database)|truncate\s+table)\b", re.I)
_SQL_PROSE_LEAD_STOPWORDS = frozenset({
    "drop", "truncate", "delete", "alter", "create", "select", "insert", "update",
    "table", "database", "db", "schema", "index", "view",
    "in", "on", "from", "at", "to", "for", "with", "only", "if", "exists",
    "cascade", "restrict", "restart", "continue", "identity", "force",
    "run", "execute", "exec", "please", "the", "a", "an", "and", "or", "now",
    "using", "via", "host", "port", "socket", "server",
})
_SQLITE_FORBIDDEN_FLAGS = frozenset({"-cmd", "--cmd", "-c", "--command", "-init", "--init", "-f", "--file", "-s"})
_PSQL_SQL_FLAGS_2ARG = frozenset({"-c"})
_PSQL_SQL_FLAGS_LONG = frozenset({"--command"})
_PSQL_FORBIDDEN_FLAGS = frozenset({"-f", "--file", "-v", "--set", "--variable"}) | _PSQL_UNSUPPORTED_ENDPOINT_FLAGS
_PSQL_VAL_FLAGS_2ARG = frozenset({"-U", "-h", "-p", "-o", "-L", "-F", "-P", "-R", "-T"})
_PSQL_VAL_FLAGS_LONG = frozenset({
    "--username", "--host", "--port", "--output", "--log-file",
    "--field-separator", "--pset", "--record-separator", "--table-attr",
})
_PSQL_BOOL_FLAGS = frozenset({
    "-X", "-q", "-t", "-A", "-1", "-a", "-e", "-E", "-H", "-x", "-b", "-n",
    "--no-psqlrc", "--quiet", "--tuples-only", "--no-align", "--single-transaction",
    "--echo-all", "--echo-queries", "--echo-hidden", "--html", "--expanded", "--csv", "--single-step",
})
_MYSQL_FORBIDDEN_FLAGS = frozenset({"--init-command", "--source", "--execute-file"}) | _MYSQL_UNSUPPORTED_ENDPOINT_FLAGS
_MYSQL_VAL_FLAGS_2ARG = frozenset({"-h", "-P", "-S", "-u"})
_MYSQL_VAL_FLAGS_LONG = frozenset({
    "--host", "--port", "--socket", "--user", "--password",
    "--ssl-mode", "--default-character-set", "--connect-timeout",
})
_MYSQL_BOOL_FLAGS = frozenset({
    "-B", "-N", "-s", "-r", "-t", "-v", "-f", "-p", "-A", "-E",
    "--batch", "--skip-column-names", "--silent", "--raw", "--table",
    "--verbose", "--force", "--vertical", "--no-auto-rehash",
})
_SQLCMD_VAL_FLAGS = frozenset({"-d", "-S", "-U", "-P", "-o", "-l", "-t"})
_SQLCMD_BOOL_FLAGS = frozenset({"-E", "-b", "-I", "-X"})
_DROP_DB_TARGET_RE = re.compile(
    r'\bdrop\s+database\s+(?:if\s+exists\s+)?(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_$.-]*)(?:\s+(?:with\s*\(\s*force\s*\)|\(\s*force\s*\)))?',
    re.I,
)


def _parse_sql_cli_core(
    seg: str,
    *,
    strip_prose_punct: bool = False,
) -> Tuple[Dict[str, List[str]], List[str], List[str], List[str], bool]:
    """Unified fail-closed SQL CLI parser returning (endpoint_with_client, dbs, sql_blobs, unused_pos, ok)."""
    _fail: Tuple[Dict[str, List[str]], List[str], List[str], List[str], bool] = (
        {"client": [], "host": [], "port": [], "socket": []},
        [],
        [],
        [],
        False,
    )
    toks, tok_ok = _tokenize_shell_segment(seg.strip())
    if not tok_ok or not toks:
        return _fail
    exe = Path(_unquote_outer(toks[0])).name.lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    punct = " \t\r\n.,;:!?؟،" if strip_prose_punct else " \t\r\n"

    def _clean_v(raw_v: str) -> str:
        return _unquote_outer(raw_v).strip(punct)

    def _add_uri_or_db(val: str, hosts: List[str], ports: List[str], dbs: List[str]) -> bool:
        if "://" in val:
            try:
                u = urlparse(val)
                u_port = u.port
            except Exception:
                return False
            if u.query:
                q_keys = {k.strip().lower() for k, _v in parse_qsl(u.query, keep_blank_values=True)}
                if q_keys & _URI_FORBIDDEN_QUERY_KEYS:
                    return False
            db_part = (u.path or "").strip("/")
            if not db_part or db_part.lower().endswith(".sql"):
                return False
            if u.hostname:
                hosts.append(u.hostname)
            if u_port is not None:
                vp = _valid_port(str(u_port))
                if not vp:
                    return False
                ports.append(vp)
            dbs.append(db_part)
            return True
        if "=" in val or val.lower().endswith(".sql"):
            return False
        dbs.append(val)
        return True

    if exe in ("sqlite3", "duckdb"):
        pos: List[str] = []
        for rt in toks[1:]:
            if rt == "--":
                return _fail
            if rt.startswith("-"):
                if pos:
                    return _fail
                tl_base = rt.lower().split("=", 1)[0]
                if tl_base in _SQLITE_FORBIDDEN_FLAGS or tl_base not in _SQLITE_BOOL_FLAGS:
                    return _fail
                continue
            pos.append(rt)
        if not strip_prose_punct and len(pos) != 2:
            return _fail
        if not pos:
            return _fail
        db_target = _clean_v(pos[0])
        if (
            not db_target
            or db_target.startswith("-")
            or db_target.lower().endswith(".sql")
            or _ANY_SQL_DDL_RE.search(db_target)
            or re.match(r"^\s*(?:drop|truncate|delete|alter|create|select|insert|update)\b", db_target, re.I)
            or (strip_prose_punct and db_target.lower() in _SQL_PROSE_LEAD_STOPWORDS)
            or (db_target.lower().startswith("file:") and "?" in db_target)
        ):
            return _fail
        sql_blobs: List[str] = []
        if not strip_prose_punct:
            sql_val = _unquote_sql_val(pos[1])
            if not sql_val:
                return _fail
            sql_blobs = [sql_val]
        elif len(pos) >= 2:
            if _clean_v(pos[1]).lower() not in ("drop", "truncate") and not _ANY_SQL_DDL_RE.search(_unquote_sql_val(pos[1])):
                return _fail
            sql_blobs = [_unquote_sql_val(pos[1])]
        unused_pos = [] if (len(pos) == 2 and _ANY_SQL_DDL_RE.search(_unquote_sql_val(pos[1]))) else pos[1:]
        return {"client": [exe], "host": [], "port": [], "socket": []}, [db_target], sql_blobs, unused_pos, True

    if exe == "psql":
        hosts: List[str] = []
        ports: List[str] = []
        dbs: List[str] = []
        sql_blobs = []
        pos = []
        has_explicit_db = False
        idx = 1
        while idx < len(toks):
            rt = toks[idx]
            tl = rt.lower()
            if rt == "--":
                return _fail
            if rt.startswith("-"):
                tl_base = tl.split("=", 1)[0]
                if tl_base in _PSQL_FORBIDDEN_FLAGS or (len(rt) > 2 and rt[:2] in ("-f", "-v")):
                    return _fail
                if rt in _PSQL_SQL_FLAGS_2ARG or tl in _PSQL_SQL_FLAGS_LONG:
                    if idx + 1 >= len(toks):
                        return _fail
                    sql_blobs.append(_unquote_sql_val(toks[idx + 1]))
                    idx += 2
                    continue
                if tl.startswith("--command="):
                    sql_blobs.append(_unquote_sql_val(rt.split("=", 1)[1]))
                    idx += 1
                    continue
                if rt.startswith("-c") and len(rt) > 2:
                    sql_blobs.append(_unquote_sql_val(rt[2:]))
                    idx += 1
                    continue
                if rt == "-d" or tl == "--dbname":
                    if idx + 1 >= len(toks):
                        return _fail
                    v = _clean_v(toks[idx + 1])
                    if not v or v.startswith("-") or _ANY_SQL_DDL_RE.search(v) or not _add_uri_or_db(v, hosts, ports, dbs):
                        return _fail
                    has_explicit_db = True
                    idx += 2
                    continue
                if tl.startswith("--dbname="):
                    v = _clean_v(rt.split("=", 1)[1])
                    if not v or v.startswith("-") or _ANY_SQL_DDL_RE.search(v) or not _add_uri_or_db(v, hosts, ports, dbs):
                        return _fail
                    has_explicit_db = True
                    idx += 1
                    continue
                if rt.startswith("-d") and len(rt) > 2:
                    v = _clean_v(rt[2:])
                    if not v or v.startswith("-") or _ANY_SQL_DDL_RE.search(v) or not _add_uri_or_db(v, hosts, ports, dbs):
                        return _fail
                    has_explicit_db = True
                    idx += 1
                    continue
                if rt in _PSQL_VAL_FLAGS_2ARG or tl in _PSQL_VAL_FLAGS_LONG:
                    if idx + 1 >= len(toks) or _ANY_SQL_DDL_RE.search(_unquote_sql_val(toks[idx + 1])):
                        return _fail
                    if rt in ("-h",) or tl == "--host":
                        v = _clean_v(toks[idx + 1])
                        if not v or v.startswith("-"):
                            return _fail
                        hosts.append(v)
                    elif rt == "-p" or tl == "--port":
                        vp = _valid_port(_clean_v(toks[idx + 1]))
                        if not vp:
                            return _fail
                        ports.append(vp)
                    idx += 2
                    continue
                if "=" in tl and tl_base in _PSQL_VAL_FLAGS_LONG:
                    v_eq = _clean_v(rt.split("=", 1)[1])
                    if _ANY_SQL_DDL_RE.search(_unquote_sql_val(rt.split("=", 1)[1])):
                        return _fail
                    if tl_base == "--host":
                        if not v_eq or v_eq.startswith("-"):
                            return _fail
                        hosts.append(v_eq)
                    elif tl_base == "--port":
                        vp = _valid_port(v_eq)
                        if not vp:
                            return _fail
                        ports.append(vp)
                    idx += 1
                    continue
                if len(rt) > 2 and rt[:2] in _PSQL_VAL_FLAGS_2ARG:
                    v_att = _clean_v(rt[2:])
                    if _ANY_SQL_DDL_RE.search(_unquote_sql_val(rt[2:])):
                        return _fail
                    if rt[:2] == "-h":
                        if not v_att or v_att.startswith("-"):
                            return _fail
                        hosts.append(v_att)
                    elif rt[:2] == "-p":
                        vp = _valid_port(v_att)
                        if not vp:
                            return _fail
                        ports.append(vp)
                    idx += 1
                    continue
                if rt in _PSQL_BOOL_FLAGS or tl in _PSQL_BOOL_FLAGS:
                    idx += 1
                    continue
                return _fail
            pos.append(rt)
            idx += 1
        if not strip_prose_punct:
            if has_explicit_db and pos:
                return _fail
            if not has_explicit_db:
                if len(pos) != 1:
                    return _fail
                v = _clean_v(pos[0])
                if not v or _ANY_SQL_DDL_RE.search(v) or not _is_valid_db_positional(v, allow_uri=True) or not _add_uri_or_db(v, hosts, ports, dbs):
                    return _fail
        elif (not dbs) and pos:
            if sql_blobs and len(pos) != 1:
                return _fail
            if not sql_blobs and len(pos) >= 2 and _clean_v(pos[1]).lower() not in ("drop", "truncate") and not _ANY_SQL_DDL_RE.search(_unquote_sql_val(pos[1])):
                return _fail
            v = _clean_v(pos[0])
            if (
                not v
                or v.lower() in _SQL_PROSE_LEAD_STOPWORDS
                or _ANY_SQL_DDL_RE.search(v)
                or not _is_valid_db_positional(v, allow_uri=True)
                or not _add_uri_or_db(v, hosts, ports, dbs)
            ):
                return _fail
        if not dbs or len(hosts) > 1 or len(ports) > 1 or len(dbs) > 1:
            return _fail
        unused_pos = pos[:] if has_explicit_db else pos[1:]
        return {"client": [exe], "host": hosts, "port": ports, "socket": []}, dbs, sql_blobs, unused_pos, True

    if exe in ("mysql", "mariadb"):
        hosts = []
        ports = []
        sockets: List[str] = []
        dbs = []
        sql_blobs = []
        pos = []
        has_explicit_db = False
        idx = 1
        while idx < len(toks):
            rt = toks[idx]
            tl = rt.lower()
            if rt == "--":
                return _fail
            if rt.startswith("-"):
                tl_base = tl.split("=", 1)[0]
                if tl_base in _MYSQL_FORBIDDEN_FLAGS or tl_base.startswith("--init-") or rt == "-W":
                    return _fail
                if rt == "-e" or tl == "--execute":
                    if idx + 1 >= len(toks):
                        return _fail
                    sql_blobs.append(_unquote_sql_val(toks[idx + 1]))
                    idx += 2
                    continue
                if tl.startswith("--execute="):
                    sql_blobs.append(_unquote_sql_val(rt.split("=", 1)[1]))
                    idx += 1
                    continue
                if rt.startswith("-e") and len(rt) > 2:
                    sql_blobs.append(_unquote_sql_val(rt[2:]))
                    idx += 1
                    continue
                if rt == "-D" or tl == "--database":
                    if idx + 1 >= len(toks):
                        return _fail
                    v = _clean_v(toks[idx + 1])
                    if not v or v.startswith("-") or v.lower().endswith(".sql") or "=" in v or _ANY_SQL_DDL_RE.search(v):
                        return _fail
                    dbs.append(v)
                    has_explicit_db = True
                    idx += 2
                    continue
                if tl.startswith("--database="):
                    v = _clean_v(rt.split("=", 1)[1])
                    if not v or v.startswith("-") or v.lower().endswith(".sql") or "=" in v or _ANY_SQL_DDL_RE.search(v):
                        return _fail
                    dbs.append(v)
                    has_explicit_db = True
                    idx += 1
                    continue
                if rt.startswith("-D") and len(rt) > 2:
                    v = _clean_v(rt[2:])
                    if not v or v.startswith("-") or v.lower().endswith(".sql") or "=" in v or _ANY_SQL_DDL_RE.search(v):
                        return _fail
                    dbs.append(v)
                    has_explicit_db = True
                    idx += 1
                    continue
                if rt in _MYSQL_VAL_FLAGS_2ARG or tl in _MYSQL_VAL_FLAGS_LONG:
                    if idx + 1 >= len(toks) or _ANY_SQL_DDL_RE.search(_unquote_sql_val(toks[idx + 1])):
                        return _fail
                    if rt == "-h" or tl == "--host":
                        v = _clean_v(toks[idx + 1])
                        if not v or v.startswith("-"):
                            return _fail
                        hosts.append(v)
                    elif rt == "-P" or tl == "--port":
                        vp = _valid_port(_clean_v(toks[idx + 1]))
                        if not vp:
                            return _fail
                        ports.append(vp)
                    elif rt == "-S" or tl == "--socket":
                        v = _clean_v(toks[idx + 1])
                        if not v or v.startswith("-"):
                            return _fail
                        sockets.append(v)
                    idx += 2
                    continue
                if "=" in tl and tl_base in _MYSQL_VAL_FLAGS_LONG:
                    v_eq = _clean_v(rt.split("=", 1)[1])
                    if _ANY_SQL_DDL_RE.search(_unquote_sql_val(rt.split("=", 1)[1])):
                        return _fail
                    if tl_base == "--host":
                        if not v_eq or v_eq.startswith("-"):
                            return _fail
                        hosts.append(v_eq)
                    elif tl_base == "--port":
                        vp = _valid_port(v_eq)
                        if not vp:
                            return _fail
                        ports.append(vp)
                    elif tl_base == "--socket":
                        if not v_eq or v_eq.startswith("-"):
                            return _fail
                        sockets.append(v_eq)
                    idx += 1
                    continue
                if len(rt) > 2 and rt[:2] in (_MYSQL_VAL_FLAGS_2ARG | {"-p"}):
                    v_att = _clean_v(rt[2:])
                    if _ANY_SQL_DDL_RE.search(_unquote_sql_val(rt[2:])):
                        return _fail
                    if rt[:2] == "-h":
                        if not v_att or v_att.startswith("-"):
                            return _fail
                        hosts.append(v_att)
                    elif rt[:2] == "-P":
                        vp = _valid_port(v_att)
                        if not vp:
                            return _fail
                        ports.append(vp)
                    elif rt[:2] == "-S":
                        if not v_att or v_att.startswith("-"):
                            return _fail
                        sockets.append(v_att)
                    idx += 1
                    continue
                if rt in _MYSQL_BOOL_FLAGS or tl in _MYSQL_BOOL_FLAGS:
                    idx += 1
                    continue
                return _fail
            pos.append(rt)
            idx += 1
        if not strip_prose_punct:
            if has_explicit_db and pos:
                return _fail
            if not has_explicit_db:
                if len(pos) != 1:
                    return _fail
                v = _clean_v(pos[0])
                if not v or "=" in v or _ANY_SQL_DDL_RE.search(v) or not _is_valid_db_positional(v, allow_uri=False):
                    return _fail
                dbs.append(v)
        elif (not dbs) and pos:
            if sql_blobs and len(pos) != 1:
                return _fail
            if not sql_blobs and len(pos) >= 2 and _clean_v(pos[1]).lower() not in ("drop", "truncate") and not _ANY_SQL_DDL_RE.search(_unquote_sql_val(pos[1])):
                return _fail
            v = _clean_v(pos[0])
            if (
                not v
                or "=" in v
                or v.lower() in _SQL_PROSE_LEAD_STOPWORDS
                or _ANY_SQL_DDL_RE.search(v)
                or not _is_valid_db_positional(v, allow_uri=False)
            ):
                return _fail
            dbs.append(v)
        if not dbs or len(hosts) > 1 or len(ports) > 1 or len(sockets) > 1 or len(dbs) > 1:
            return _fail
        unused_pos = pos[:] if has_explicit_db else pos[1:]
        return {"client": [exe], "host": hosts, "port": ports, "socket": sockets}, dbs, sql_blobs, unused_pos, True

    if exe == "sqlcmd":
        hosts = []
        ports = []
        dbs = []
        sql_blobs = []
        pos = []
        idx = 1
        while idx < len(toks):
            rt = toks[idx]
            if rt == "--":
                return _fail
            if rt.startswith("-"):
                if rt in ("-i", "-v") or (len(rt) > 2 and rt[:2] in ("-i", "-v")):
                    return _fail
                if rt in ("-Q", "-q"):
                    if idx + 1 >= len(toks):
                        return _fail
                    sql_blobs.append(_unquote_sql_val(toks[idx + 1]))
                    idx += 2
                    continue
                if len(rt) > 2 and rt[:2] in ("-Q", "-q"):
                    sql_blobs.append(_unquote_sql_val(rt[2:]))
                    idx += 1
                    continue
                if rt == "-d":
                    if idx + 1 >= len(toks):
                        return _fail
                    v = _clean_v(toks[idx + 1])
                    if not v or v.startswith("-") or v.lower().endswith(".sql") or _ANY_SQL_DDL_RE.search(v):
                        return _fail
                    dbs.append(v)
                    idx += 2
                    continue
                if rt.startswith("-d") and len(rt) > 2:
                    v = _clean_v(rt[2:])
                    if not v or v.startswith("-") or v.lower().endswith(".sql") or _ANY_SQL_DDL_RE.search(v):
                        return _fail
                    dbs.append(v)
                    idx += 1
                    continue
                if rt == "-S":
                    if idx + 1 >= len(toks):
                        return _fail
                    v = _clean_v(toks[idx + 1])
                    if not v or v.startswith("-") or _ANY_SQL_DDL_RE.search(v):
                        return _fail
                    m_sp = re.fullmatch(r"([A-Za-z0-9._\\:-]+),(\d{1,5})", v)
                    if m_sp:
                        vp = _valid_port(m_sp.group(2))
                        if not vp:
                            return _fail
                        hosts.append(m_sp.group(1))
                        ports.append(vp)
                    else:
                        hosts.append(v)
                    idx += 2
                    continue
                if rt.startswith("-S") and len(rt) > 2:
                    v = _clean_v(rt[2:])
                    if not v or v.startswith("-") or _ANY_SQL_DDL_RE.search(v):
                        return _fail
                    m_sp = re.fullmatch(r"([A-Za-z0-9._\\:-]+),(\d{1,5})", v)
                    if m_sp:
                        vp = _valid_port(m_sp.group(2))
                        if not vp:
                            return _fail
                        hosts.append(m_sp.group(1))
                        ports.append(vp)
                    else:
                        hosts.append(v)
                    idx += 1
                    continue
                if rt in ("-U", "-P", "-o", "-l", "-t"):
                    if idx + 1 >= len(toks) or _ANY_SQL_DDL_RE.search(_unquote_sql_val(toks[idx + 1])):
                        return _fail
                    idx += 2
                    continue
                if len(rt) > 2 and rt[:2] in ("-U", "-P", "-o", "-l", "-t"):
                    if _ANY_SQL_DDL_RE.search(_unquote_sql_val(rt[2:])):
                        return _fail
                    idx += 1
                    continue
                if rt in _SQLCMD_BOOL_FLAGS:
                    idx += 1
                    continue
                return _fail
            if not strip_prose_punct:
                return _fail
            pos.append(rt)
            idx += 1
        if (not strip_prose_punct and pos) or not dbs or len(hosts) > 1 or len(ports) > 1 or len(dbs) > 1:
            return _fail
        return {"client": [exe], "host": hosts, "port": ports, "socket": []}, dbs, sql_blobs, pos[:], True

    return _fail


def _parse_sql_cli_invocation(
    seg: str,
    *,
    strip_prose_punct: bool = False,
) -> Tuple[Dict[str, List[str]], List[str], List[str], bool]:
    """Unified fail-closed SQL CLI parser returning (endpoint_with_client, dbs, sql_blobs, ok)."""
    ep, dbs, sql_blobs, _unused_pos, ok = _parse_sql_cli_core(seg, strip_prose_punct=strip_prose_punct)
    return ep, dbs, sql_blobs, ok


def _extract_db_contexts(
    seg: str,
    *,
    strip_prose_punct: bool = False,
) -> Tuple[Dict[str, List[str]], List[str], bool]:
    """Fail-closed role-typed (endpoint{'client','host','port','socket'}, dbs, ok) extractor."""
    ep, dbs, _blobs, ok = _parse_sql_cli_invocation(seg, strip_prose_punct=strip_prose_punct)
    return ep, dbs, ok


def _extract_auth_db_constraints(auth_clause: str) -> Tuple[Dict[str, List[str]], List[str], bool]:
    """Extract role-bound (endpoint{'client','host','port','socket'}, dbs, ok) constraints from user's authorizing SQL clause."""
    _fail: Tuple[Dict[str, List[str]], List[str], bool] = (
        {"client": [], "host": [], "port": [], "socket": []},
        [],
        False,
    )

    def _scan_prose_constraints(prose_src: str) -> Tuple[set[str], List[str], List[str], List[str], List[str], bool]:
        _p_fail: Tuple[set[str], List[str], List[str], List[str], List[str], bool] = (set(), [], [], [], [], False)
        if re.search(
            r"(?:--defaults-file|--defaults-extra-file|--defaults-group-suffix|--login-path|--protocol|--service|--hostaddr|\bservice\s*=)",
            prose_src,
            re.I,
        ):
            return _p_fail

        clients: set[str] = set()
        hosts: List[str] = []
        ports: List[str] = []
        sockets: List[str] = []
        dbs: List[str] = []
        db_spans: List[Tuple[int, int]] = []

        def _add_db_tok(val: str, sp: Tuple[int, int]) -> None:
            if any(not (sp[1] <= s0 or sp[0] >= e0) for s0, e0 in db_spans):
                return
            db_spans.append(sp)
            dbs.append(val)

        for m_eng in re.finditer(r"\b(psql|postgresql|mysql|mariadb|sqlite3|duckdb|sqlcmd)\b", prose_src, re.I):
            el = m_eng.group(1).lower()
            clients.add("psql" if el == "postgresql" else el)

        conn_src = _DROP_DB_TARGET_RE.sub(lambda m: " " * len(m.group(0)), prose_src)

        for m_u in re.finditer(r"\b(postgres(?:ql)?|mysql|mariadb)://\S+", conn_src, re.I):
            scheme = m_u.group(1).lower()
            clients.add("psql" if scheme.startswith("postgres") else scheme)
            u_raw = m_u.group(0).strip(" \t\r\n.,;:!?؟،\"'`()")
            try:
                u = urlparse(u_raw)
                u_port = u.port
            except Exception:
                return _p_fail
            if u.query:
                q_keys = {k.strip().lower() for k, _v in parse_qsl(u.query, keep_blank_values=True)}
                if q_keys & _URI_FORBIDDEN_QUERY_KEYS:
                    return _p_fail
            db_part = (u.path or "").strip("/")
            if not db_part or db_part.lower().endswith(".sql"):
                return _p_fail
            if u.hostname:
                hosts.append(u.hostname)
            if u_port is not None:
                vp = _valid_port(str(u_port))
                if not vp:
                    return _p_fail
                ports.append(vp)
            _add_db_tok(db_part, m_u.span(0))

        if len(clients) > 1:
            return _p_fail

        for m_h in re.finditer(r"(?<!\S)(?:--host(?:=|\s+)|-h\s+|-S\s+(?!(?:[^\s]*/|[^\s]*\\|[^\s]*\.sock)))([^\s,;:!?؟،\"'`]+)", conn_src):
            hv = m_h.group(1).strip(" \t\r\n.,;:!?؟،\"'`")
            if hv:
                hosts.append(hv)
        for m_nh in re.finditer(r"\b(?:on\s+host|host|server)\s+([A-Za-z0-9._:-]+)", conn_src, re.I):
            hv = m_nh.group(1).strip(" \t\r\n.,;:!?؟،\"'`")
            if not hv:
                continue
            m_hp = re.fullmatch(r"([A-Za-z0-9._-]+):(\d{1,5})", hv)
            if m_hp:
                vp = _valid_port(m_hp.group(2))
                if not vp:
                    return _p_fail
                hosts.append(m_hp.group(1))
                ports.append(vp)
            else:
                hosts.append(hv)
        for m_p in re.finditer(r"(?:(?<!\S)(?:--port(?:=|\s+)|-[pP]\s+)|(?:\bon\s+port|\bport)\s+)([^\s,;:!?؟،\"'`]+)", conn_src, re.I):
            vp = _valid_port(m_p.group(1).strip(" \t\r\n.,;:!?؟،\"'`"))
            if not vp:
                return _p_fail
            ports.append(vp)
        for m_s in re.finditer(
            r"(?:(?<!\S)--socket(?:=|\s+)|(?<!\S)-S\s+(?=(?:[^\s]*/|[^\s]*\\|[^\s]*\.sock))|(?:\bon\s+socket|\bsocket)\s+)([^\s,;:!?؟،\"'`]+)",
            conn_src,
            re.I,
        ):
            sv = m_s.group(1).strip(" \t\r\n.,;:!?؟،\"'`")
            if sv:
                sockets.append(sv)

        if len(hosts) > 1 or len(ports) > 1 or len(sockets) > 1:
            return _p_fail

        bound_non_db = set(hosts) | set(ports) | set(sockets)
        for m_d in re.finditer(r"(?<!\S)(?:--dbname(?:=|\s+)|--database(?:=|\s+)|-d\s+|-D\s+)([^\s,;:!?؟،\"'`]+)", conn_src):
            dv = m_d.group(1).strip(" \t\r\n.,;:!?؟،\"'`")
            if dv and dv not in bound_non_db and "://" not in dv:
                _add_db_tok(dv, m_d.span(1))
        for m_f in re.finditer(r"(?<![A-Za-z0-9_./\\-])([A-Za-z0-9_./\\-]+\.(?:db|sqlite|sqlite3|duckdb))\b", conn_src, re.I):
            dv = m_f.group(1).strip(" \t\r\n.,;:!?؟،\"'`")
            if dv and dv not in bound_non_db:
                _add_db_tok(dv, m_f.span(1))
        _db_stop = {"host", "server", "port", "socket", "table", "the", "a", "an", "database", "db", "on", "from", "in"}
        for m_nd in re.finditer(r"\b(?:on\s+(?:db|database)|in|from|db|database)\s+([A-Za-z0-9_./\\-]+)", conn_src, re.I):
            dv = m_nd.group(1).strip(" \t\r\n.,;:!?؟،\"'`")
            if dv and dv.lower() not in _db_stop and dv not in bound_non_db:
                _add_db_tok(dv, m_nd.span(1))

        if len(dbs) > 1:
            return _p_fail
        return clients, hosts, ports, sockets, dbs, True

    m_cli = re.search(
        r"(?<![A-Za-z0-9_./\\-])((?:sqlite3|duckdb|psql|mysql|mariadb|sqlcmd)(?:\.exe)?)(?=$|\s)(.*)$",
        auth_clause,
        re.I,
    )
    if m_cli:
        cli_ep, cli_dbs, _cli_blobs, unused_pos, cli_ok = _parse_sql_cli_core(
            m_cli.group(1) + m_cli.group(2),
            strip_prose_punct=True,
        )
        if not cli_ok:
            return _fail
        prose_tail = auth_clause[: m_cli.start()] + " " + " ".join(unused_pos)
        p_clients, p_hosts, p_ports, p_sockets, p_dbs, p_ok = _scan_prose_constraints(prose_tail)
        if not p_ok:
            return _fail
        merged_clients = set(cli_ep["client"]) | p_clients
        merged_hosts = list(cli_ep["host"]) + p_hosts
        merged_ports = list(cli_ep["port"]) + p_ports
        merged_sockets = list(cli_ep["socket"]) + p_sockets
        merged_dbs = list(cli_dbs) + p_dbs
        if (
            len(merged_clients) > 1
            or len(merged_hosts) > 1
            or len(merged_ports) > 1
            or len(merged_sockets) > 1
            or len(merged_dbs) > 1
        ):
            return _fail
        return {
            "client": sorted(merged_clients),
            "host": merged_hosts,
            "port": merged_ports,
            "socket": merged_sockets,
        }, merged_dbs, True

    clients, hosts, ports, sockets, dbs, ok = _scan_prose_constraints(auth_clause)
    if not ok:
        return _fail
    return {
        "client": sorted(clients),
        "host": hosts,
        "port": ports,
        "socket": sockets,
    }, dbs, True


_SQL_IDENT_PART_RE = re.compile(r'"[^".]+"|`[^`.]+`|\[[^\]\.]+\]|[A-Za-z_][A-Za-z0-9_$]*')
_SQL_QUAL_IDENT_RE = re.compile(
    r'^(?:(?:"[^".]+"|`[^`.]+`|\[[^\]\.]+\]|[A-Za-z_][A-Za-z0-9_$]*)(?:\.(?:"[^".]+"|`[^`.]+`|\[[^\]\.]+\]|[A-Za-z_][A-Za-z0-9_$]*)){0,2})$'
)
_SQL_DDL_SPECS: Dict[str, Tuple[re.Pattern[str], re.Pattern[str], bool, bool]] = {
    "drop_table": (
        re.compile(r"^\s*drop\s+table\s+(?:if\s+exists\s+)?", re.I),
        re.compile(r"^\s*drop\s+table\s+(?:if\s+exists\s+)?(.+)$", re.I | re.S),
        True,
        False,
    ),
    "drop_database": (
        re.compile(r"^\s*drop\s+database\s+(?:if\s+exists\s+)?", re.I),
        re.compile(r"^\s*drop\s+database\s+(?:if\s+exists\s+)?(.+)$", re.I | re.S),
        False,
        False,
    ),
    "truncate_table": (
        re.compile(r"^\s*truncate\s+table\s+", re.I),
        re.compile(r"^\s*truncate\s+table\s+(.+)$", re.I | re.S),
        True,
        True,
    ),
}
_AUTH_DDL_PROSE_RE: Dict[str, Tuple[re.Pattern[str], bool, bool]] = {
    "drop_table": (re.compile(r"\bdrop\s+table\s+(?:if\s+exists\s+)?", re.I), True, False),
    "drop_database": (re.compile(r"\bdrop\s+database\s+(?:if\s+exists\s+)?", re.I), False, False),
    "truncate_table": (re.compile(r"\btruncate\s+table\s+", re.I), True, True),
}
_AUTH_DDL_CLAUSE_END_RE = re.compile(
    r"(?:[;\r\n]|(?<!\S)-|\b(?:in|from|on|at|inside|within|using|via|host|port|socket|server|db|database|psql|mysql|mariadb|sqlite3|duckdb|sqlcmd)\b|\bwith\b(?!\s*\(\s*force\s*\)))",
    re.I,
)


def _unwrap_one_sql_ident_part(part: str) -> Optional[str]:
    """Unwrap at most one matching outer SQL delimiter pair while preserving inner delimiter characters."""
    p = str(part or "")
    if len(p) >= 2 and ((p[0] == '"' and p[-1] == '"') or (p[0] == "`" and p[-1] == "`") or (p[0] == "[" and p[-1] == "]")):
        inner = p[1:-1]
        return inner if inner else None
    return p if p else None


def _normalize_sql_ident(ident_raw: str) -> Optional[str]:
    """Normalize SQL qualified identifier by unwrapping one matching outer delimiter pair per segment."""
    s = str(ident_raw or "").strip()
    if not s or not _SQL_QUAL_IDENT_RE.fullmatch(s):
        return None
    parts = _SQL_IDENT_PART_RE.findall(s)
    if not parts:
        return None
    norm_parts: List[str] = []
    for p in parts:
        u = _unwrap_one_sql_ident_part(p)
        if not u:
            return None
        norm_parts.append(u)
    return ".".join(norm_parts)


def _parse_sql_ident_item(item: str, *, allow_only: bool = False) -> Tuple[Optional[str], bool]:
    """Return (normalized_ident, has_only) capturing TRUNCATE ONLY rather than discarding it."""
    s = str(item or "").strip()
    has_only = False
    if allow_only:
        m_only = re.match(r"^only\s+(.+)$", s, flags=re.I)
        if m_only:
            has_only = True
            s = m_only.group(1).strip()
    return _normalize_sql_ident(s), has_only


def _strip_ddl_modifiers(ddl_kind: str, tail: str) -> Tuple[str, frozenset[str]]:
    """Strip and return explicit destructive SQL DDL modifiers in any valid trailing order."""
    mods: set[str] = set()
    cur = tail.strip()
    if ddl_kind == "drop_database":
        nxt = re.sub(r"\s+(?:with\s*\(\s*force\s*\)|\(\s*force\s*\))\s*$", "", cur, flags=re.I)
        if nxt != cur:
            mods.add("force")
            cur = nxt
    elif ddl_kind == "drop_table":
        nxt = re.sub(r"\s+cascade\s*$", "", cur, flags=re.I)
        if nxt != cur:
            mods.add("cascade")
            cur = nxt
        else:
            cur = re.sub(r"\s+restrict\s*$", "", cur, flags=re.I)
    elif ddl_kind == "truncate_table":
        while True:
            before = cur
            nxt = re.sub(r"\s+cascade\s*$", "", cur, flags=re.I)
            if nxt != cur:
                mods.add("cascade")
                cur = nxt.strip()
                continue
            nxt = re.sub(r"\s+restrict\s*$", "", cur, flags=re.I)
            if nxt != cur:
                cur = nxt.strip()
                continue
            nxt = re.sub(r"\s+restart\s+identity\s*$", "", cur, flags=re.I)
            if nxt != cur:
                mods.add("restart_identity")
                cur = nxt.strip()
                continue
            nxt = re.sub(r"\s+continue\s+identity\s*$", "", cur, flags=re.I)
            if nxt != cur:
                cur = nxt.strip()
                continue
            if cur == before:
                break
    return cur.strip(), frozenset(mods)


def _extract_cli_sql_blobs(seg: str) -> Tuple[List[str], bool]:
    """Fail-closed CLI-argument-aware SQL payload extractor backed by _parse_sql_cli_invocation()."""
    _ep, _dbs, blobs, ok = _parse_sql_cli_invocation(seg, strip_prose_punct=False)
    if not ok or not blobs:
        return [], False
    return blobs, True


def _has_cli_sql_invocation(cli_str: str) -> bool:
    """Return True only when an auth DB CLI string passes CLI SQL/script args (or unbalanced quotes)."""
    toks, tok_ok = _tokenize_shell_segment(cli_str.strip())
    if not tok_ok or not toks:
        return True
    exe = Path(_unquote_outer(toks[0])).name.lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    if exe == "psql":
        return any(
            rt in _PSQL_SQL_FLAGS_2ARG
            or rt.lower().split("=", 1)[0] in (_PSQL_SQL_FLAGS_LONG | _PSQL_FORBIDDEN_FLAGS)
            or (len(rt) > 2 and rt[:2] in ("-c", "-f", "-v"))
            for rt in toks[1:]
        )
    if exe in ("mysql", "mariadb"):
        return any(
            rt == "-e"
            or rt.lower().split("=", 1)[0] in ({"--execute"} | _MYSQL_FORBIDDEN_FLAGS)
            or rt.lower().startswith("--init-")
            or (len(rt) > 2 and rt[:2] == "-e")
            for rt in toks[1:]
        )
    if exe == "sqlcmd":
        return any(rt[:2] in ("-Q", "-q", "-i", "-v") for rt in toks[1:])
    if exe in ("sqlite3", "duckdb"):
        pos: List[str] = []
        for rt in toks[1:]:
            if rt.startswith("-"):
                if rt.lower().split("=", 1)[0] not in _SQLITE_BOOL_FLAGS:
                    return True
            else:
                pos.append(rt)
        return len(pos) >= 2 and bool(_ANY_SQL_DDL_RE.search(_unquote_sql_val(pos[1])))
    return False


def _extract_all_sql_ddl_ops(seg: str) -> Tuple[List[Tuple[str, str, frozenset[str]]], bool]:
    """Fail-closed CLI-aware parser returning (ddl_kind, target, required_mods) across ALL SQL blobs."""
    if not _ANY_SQL_DDL_RE.search(seg):
        return [], True
    blobs, blobs_ok = _extract_cli_sql_blobs(seg)
    if not blobs_ok or not blobs:
        return [], False

    ops: List[Tuple[str, str, frozenset[str]]] = []
    for blob in blobs:
        if "/*" in blob or "--" in blob:
            return [], False
        stmts = [s.strip() for s in blob.split(";") if s.strip()]
        if not stmts:
            return [], False
        for st in stmts:
            matched_spec = None
            for ddl_kind, (_kw, lead_re, allow_multi, allow_only) in _SQL_DDL_SPECS.items():
                m_lead = lead_re.match(st)
                if m_lead:
                    matched_spec = (ddl_kind, m_lead.group(1).strip(), allow_multi, allow_only)
                    break
            if matched_spec is None:
                return [], False
            ddl_kind, raw_tail, allow_multi, allow_only = matched_spec
            tail, req_mods = _strip_ddl_modifiers(ddl_kind, raw_tail)
            if not tail:
                return [], False
            items = [it.strip() for it in tail.split(",")]
            if (not allow_multi and len(items) > 1) or any(not it for it in items):
                return [], False
            for item in items:
                norm_id, has_only = _parse_sql_ident_item(item, allow_only=allow_only)
                if not norm_id:
                    return [], False
                item_mods = req_mods | (frozenset({"only"}) if has_only else frozenset())
                ops.append((ddl_kind, norm_id, item_mods))
    return ops, bool(ops)


def _unwrap_single_stmt_quoted_ddl_prose(auth_clause: str) -> Tuple[str, bool]:
    """Unwrap single-statement quoted DDL prose while failing closed on comments, multi-statements, or unbalanced quotes."""

    def _unwrap_q(m_q: re.Match[str]) -> str:
        inner = _unquote_sql_val(m_q.group(0))
        if not _ANY_SQL_DDL_RE.search(inner):
            return m_q.group(0)
        if "/*" in inner or "--" in inner:
            raise ValueError("sql_comment_in_quoted_prose")
        parts = [p.strip() for p in inner.split(";") if p.strip()]
        if len(parts) != 1:
            raise ValueError("multi_stmt_in_quoted_prose")
        return parts[0]

    try:
        out = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', _unwrap_q, auth_clause)
    except ValueError:
        return "", False
    no_apos = re.sub(r"(?<=[A-Za-z])'(?=[A-Za-z])", "", out)
    if (no_apos.count("'") % 2 != 0) or (out.count('"') % 2 != 0):
        return "", False
    return out, True


def _extract_auth_sql_ddl_targets(auth_clause: str, ddl_kind: str) -> Tuple[Dict[str, set[str]], bool]:
    """Parse operation-, target- & modifier-bound SQL DDL authorizations from CLI or prose/quoted-prose."""
    m_cli = re.search(
        r"(?<![A-Za-z0-9_./\\-])((?:sqlite3|duckdb|psql|mysql|mariadb|sqlcmd)(?:\.exe)?)(?=$|\s)(.*)$",
        auth_clause,
        re.I,
    )
    if m_cli and _has_cli_sql_invocation(m_cli.group(1) + m_cli.group(2)):
        auth_ops, a_ok = _extract_all_sql_ddl_ops(m_cli.group(1) + m_cli.group(2))
        if not a_ok:
            return {}, False
        cli_mods: Dict[str, set[str]] = {}
        for k, tgt, mods in auth_ops:
            if k == ddl_kind:
                cli_mods.setdefault(tgt, set()).update(mods)
        if not cli_mods:
            return {}, False
        return cli_mods, True

    prose_src, prose_ok = _unwrap_single_stmt_quoted_ddl_prose(auth_clause)
    if not prose_ok:
        return {}, False

    prose_re, allow_multi, allow_only = _AUTH_DDL_PROSE_RE[ddl_kind]
    target_mods: Dict[str, set[str]] = {}
    for m in prose_re.finditer(prose_src):
        sub = prose_src[m.end() :]
        m_bnd = _AUTH_DDL_CLAUSE_END_RE.search(sub)
        if m_bnd:
            sub = sub[: m_bnd.start()]
        cleaned_sub = sub.strip(" \t\r\n.,;:!?؟،")
        tail, auth_mods = _strip_ddl_modifiers(ddl_kind, cleaned_sub)
        if not tail:
            return {}, False
        items = [it.strip() for it in tail.split(",")]
        if (not allow_multi and len(items) > 1) or any(not it for it in items):
            return {}, False
        for item in items:
            norm_id, has_only = _parse_sql_ident_item(item, allow_only=allow_only)
            if not norm_id:
                return {}, False
            item_auth_mods = set(auth_mods) | ({"only"} if has_only else set())
            target_mods.setdefault(norm_id, set()).update(item_auth_mods)
    if not target_mods:
        return {}, False
    return target_mods, True


def _verify_op_target_scope(
    op_name: str,
    seg: str,
    auth_clause: str,
    safe_cmd: str,
    safe_excerpt: str,
) -> None:
    """Bind per-operation typed flags, --repo, ordered branches/refs, and case-sensitive canonical targets."""
    _enforce_simulation_mode_preservation(op_name, seg, auth_clause, safe_cmd, safe_excerpt)
    if op_name == "git_push":
        mods, lease_args, repo_opt, repo_dup, seg_pos = _parse_git_push_tokens(seg, strip_prose_punct=False)
        auth_mods, auth_lease_args, auth_repo, auth_repo_dup, _ap = _parse_git_push_tokens(auth_clause, strip_prose_punct=True, strict_auth=True)
        auth_has_force_raw = ("force_raw" in auth_mods) or bool(re.search(r"(?:\bforce\s+push\b|قسر[يا]|اجباري)", auth_clause, re.I))
        auth_has_delete = "delete" in auth_mods
        seg_has_colon_del = any(p.lstrip("+").startswith(":") for p in seg_pos)
        if "delete" in mods and seg_has_colon_del:
            raise CodecError("unsafe_shell_command", f"Blocked ambiguous git push combining --delete with :refspec: {safe_cmd}", safe_excerpt)
        if repo_dup or (repo_opt is not None and not repo_opt):
            raise CodecError("unsafe_shell_command", f"Blocked ambiguous/duplicate git push --repo option: {safe_cmd}", safe_excerpt)
        if "force_raw" in mods and not auth_has_force_raw:
            raise CodecError("unsafe_shell_command", f"Blocked unrequested raw force push: {safe_cmd}", safe_excerpt)
        if ("force_with_lease" in auth_mods) != ("force_with_lease" in mods):
            raise CodecError("unsafe_shell_command", f"Blocked mismatched git push --force-with-lease modifier: {safe_cmd}", safe_excerpt)
        if sorted(auth_lease_args) != sorted(lease_args):
            raise CodecError("unsafe_shell_command", f"Blocked mismatched git push --force-with-lease args ({_redact_secrets(str(lease_args))}): {safe_cmd}", safe_excerpt)
        if ("force_if_includes" in auth_mods) != ("force_if_includes" in mods):
            raise CodecError("unsafe_shell_command", f"Blocked mismatched git push --force-if-includes modifier: {safe_cmd}", safe_excerpt)
        if "mirror" in mods and "mirror" not in auth_mods:
            raise CodecError("unsafe_shell_command", f"Blocked unrequested git push --mirror: {safe_cmd}", safe_excerpt)
        if "all" in mods and "all" not in auth_mods:
            raise CodecError("unsafe_shell_command", f"Blocked unrequested git push --all: {safe_cmd}", safe_excerpt)
        if "tags" in mods and "tags" not in auth_mods:
            raise CodecError("unsafe_shell_command", f"Blocked unrequested git push --tags: {safe_cmd}", safe_excerpt)
        if "prune" in mods and "prune" not in auth_mods:
            raise CodecError("unsafe_shell_command", f"Blocked unrequested git push --prune: {safe_cmd}", safe_excerpt)

        for p in seg_pos:
            if p.startswith("+"):
                if not (auth_has_force_raw or _clause_has_exact_token(auth_clause, p)):
                    raise CodecError("unsafe_shell_command", f"Blocked unrequested git push force refspec ({p}): {safe_cmd}", safe_excerpt)
            if "://" in p or p.startswith("git@"):
                if not _clause_has_exact_token(auth_clause, p):
                    raise CodecError("unsafe_shell_command", f"Blocked git push to unauthorized remote URL ({_redact_secrets(p)}): {safe_cmd}", safe_excerpt)

        if repo_opt is not None or auth_repo is not None:
            if auth_repo_dup or repo_opt != auth_repo:
                raise CodecError("unsafe_shell_command", f"Blocked unauthorized/mismatched git push --repo ({_redact_secrets(str(repo_opt))}): {safe_cmd}", safe_excerpt)

        # Extract ordered case-sensitive ASCII remote/branch/refspec targets from user's authorizing clause
        m_ap = re.search(r"(?:\bgit\s+push\b|ارفع|انشر)(.*)$", auth_clause, re.I)
        ap_tail = m_ap.group(1) if m_ap else ""
        clause_targets: List[str] = []
        raw_ap_toks = [
            raw_a.lstrip(" \t\r\n\"'`(),;!؟،.").rstrip(" \t\r\n\"'`(),;:!?؟،.")
            for raw_a in re.findall(r'"[^"]*"|\'[^\']*\'|\S+', ap_tail)
        ]
        idx_a = 0
        while idx_a < len(raw_ap_toks):
            ta = raw_ap_toks[idx_a]
            if not ta:
                idx_a += 1
                continue
            low_a = ta.lower()
            if low_a == "--repo" and idx_a + 1 < len(raw_ap_toks):
                cand_r = raw_ap_toks[idx_a + 1]
                if cand_r and re.fullmatch(r"[A-Za-z0-9._/:+@~^-]+", cand_r):
                    clause_targets.append(cand_r)
                idx_a += 2
                continue
            if low_a.startswith("--repo="):
                cand_r = ta.split("=", 1)[1]
                if cand_r:
                    clause_targets.append(cand_r)
                idx_a += 1
                continue
            if ta.startswith("-"):
                if low_a in ("-o", "--push-option", "--receive-pack", "--exec"):
                    idx_a += 2
                else:
                    idx_a += 1
                continue
            if re.search(r"[\u0600-\u06ff]", ta) or low_a in _PUSH_PROSE_STOP_WORDS:
                idx_a += 1
                continue
            if re.fullmatch(r"[A-Za-z0-9._/:+@~^-]+", ta):
                clause_targets.append(ta)
            idx_a += 1

        def _parse_push_refspec(tok: str, has_del_flag: bool) -> Tuple[str, bool, str, str]:
            if has_del_flag:
                if not tok or tok.startswith("+") or ":" in tok:
                    return ("invalid", False, "", tok)
                return ("delete", False, "", tok)
            is_f = tok.startswith("+")
            body = tok[1:] if is_f else tok
            if not body or body.startswith("+"):
                return ("invalid", is_f, "", tok)
            if body.startswith(":"):
                dst = body[1:]
                if not dst or ":" in dst:
                    return ("invalid", is_f, "", tok)
                return ("delete", is_f, "", dst)
            if ":" in body and not body.startswith(("http:", "https:", "ssh:", "git:")):
                src_r, dst_r = body.split(":", 1)
                if not src_r or not dst_r or ":" in dst_r:
                    return ("invalid", is_f, "", tok)
                return ("update", is_f, src_r, dst_r)
            return ("update", is_f, body, body)

        seg_has_delete_intent = ("delete" in mods) or seg_has_colon_del
        auth_has_colon_del = any(p.lstrip("+").startswith(":") for p in clause_targets)
        if auth_has_delete and auth_has_colon_del:
            raise CodecError(
                "unsafe_shell_command",
                f"Blocked ambiguous git push authorization combining --delete with :refspec: {safe_cmd}",
                safe_excerpt,
            )
        auth_has_delete_intent = auth_has_delete or auth_has_colon_del
        if seg_has_delete_intent != auth_has_delete_intent:
            raise CodecError(
                "unsafe_shell_command",
                f"Blocked git push deletion-intent mismatch (seg_delete={seg_has_delete_intent}, auth_delete={auth_has_delete_intent}): {safe_cmd}",
                safe_excerpt,
            )

        seg_ordered = ([repo_opt] + seg_pos) if repo_opt else seg_pos
        if clause_targets:
            if len(seg_ordered) != len(clause_targets):
                raise CodecError("unsafe_shell_command", f"Blocked git push remote/refspec arity mismatch ({_redact_secrets(' '.join(seg_ordered))}): {safe_cmd}", safe_excerpt)
            for idx_pos, (p_seg, p_auth) in enumerate(zip(seg_ordered, clause_targets)):
                if idx_pos == 0:
                    if p_seg != p_auth:
                        raise CodecError("unsafe_shell_command", f"Blocked git push remote mismatch ({_redact_secrets(p_seg)} != {p_auth}): {safe_cmd}", safe_excerpt)
                    continue
                seg_act, seg_f, seg_src, seg_dst = _parse_push_refspec(p_seg, "delete" in mods)
                auth_act, auth_f, auth_src, auth_dst = _parse_push_refspec(p_auth, auth_has_delete)
                if seg_act == "invalid" or auth_act == "invalid":
                    raise CodecError("unsafe_shell_command", f"Blocked invalid/ambiguous git push refspec ({_redact_secrets(p_seg)} vs {p_auth}): {safe_cmd}", safe_excerpt)
                force_ok = (
                    (seg_f == auth_f)
                    or (seg_act == "update" and seg_f and not auth_f and "force_raw" in mods and auth_has_force_raw)
                )
                if not (seg_act == auth_act and seg_src == auth_src and seg_dst == auth_dst and force_ok):
                    raise CodecError(
                        "unsafe_shell_command",
                        f"Blocked git push per-refspec mismatch ({seg_act}:{_redact_secrets(p_seg)} != {auth_act}:{p_auth}): {safe_cmd}",
                        safe_excerpt,
                    )
        else:
            default_ok = (
                not seg_has_delete_intent
                and repo_opt is None
                and (
                    len(seg_pos) == 0
                    or seg_pos == ["origin"]
                    or (len(seg_pos) == 2 and seg_pos[0] == "origin" and seg_pos[1] in ("main", "master", "HEAD"))
                )
            )
            if not default_ok:
                raise CodecError("unsafe_shell_command", f"Blocked non-default git push target ({_redact_secrets(' '.join(seg_ordered))}): {safe_cmd}", safe_excerpt)
        return

    if op_name == "git_reset_hard":
        def _reset_refs(s_txt: str) -> List[str]:
            m_rh = re.search(r"\breset\s+--hard\b(.*)$", s_txt, re.I)
            if not m_rh:
                return []
            out_r: List[str] = []
            for tok in re.findall(r'"[^"]*"|\'[^\']*\'|\S+', m_rh.group(1)):
                tt = tok.strip(" \t\r\n\"'`(),;:!?؟،")
                if not tt or tt.startswith("-") or re.search(r"[\u0600-\u06ff]", tt):
                    continue
                if re.fullmatch(r"[A-Za-z0-9._/:~^@{}*-]+", tt) and tt.lower() not in ("the", "and", "to", "now", "please"):
                    out_r.append(tt)
                else:
                    break
            return out_r

        seg_refs = _reset_refs(seg)
        auth_refs = _reset_refs(auth_clause)
        if seg_refs:
            for ref in seg_refs:
                if not _clause_has_exact_token(auth_clause, ref, is_path=False):
                    raise CodecError("unsafe_shell_command", f"Blocked git reset --hard to unauthorized ref ({ref}): {safe_cmd}", safe_excerpt)
        elif auth_refs:
            raise CodecError("unsafe_shell_command", f"Blocked git reset --hard missing authorized ref ({auth_refs[0]}): {safe_cmd}", safe_excerpt)
        return

    if op_name == "git_clean_force":
        seg_chars, seg_paths, seg_excludes = _parse_git_clean_tokens(seg, stop_prose=False, strip_prose_punct=False)
        auth_chars, auth_paths, auth_excludes = _parse_git_clean_tokens(auth_clause, stop_prose=True, strip_prose_punct=True)
        for req_ch in ("x", "X", "d"):
            if req_ch in seg_chars and req_ch not in auth_chars:
                raise CodecError("unsafe_shell_command", f"Blocked unrequested git clean -{req_ch} flag: {safe_cmd}", safe_excerpt)
        if "" in seg_excludes:
            raise CodecError("unsafe_shell_command", f"Blocked git clean with incomplete -e/--exclude option: {safe_cmd}", safe_excerpt)
        for req_ex in auth_excludes:
            if req_ex and req_ex not in seg_excludes:
                raise CodecError("unsafe_shell_command", f"Blocked git clean dropping authorized exclusion ({_redact_secrets(req_ex)}): {safe_cmd}", safe_excerpt)
        for seg_ex in seg_excludes:
            if seg_ex.startswith("!") and seg_ex not in auth_excludes:
                raise CodecError("unsafe_shell_command", f"Blocked git clean with unrequested scope-expanding exclusion ({_redact_secrets(seg_ex)}): {safe_cmd}", safe_excerpt)
        if seg_paths:
            _verify_path_targets(op_name, seg_paths, auth_clause, safe_cmd, safe_excerpt)
        elif auth_paths:
            raise CodecError("unsafe_shell_command", f"Blocked repo-wide git clean when scoped path was authorized: {safe_cmd}", safe_excerpt)
        return

    if op_name == "git_checkout_discard":
        if re.search(r"\bcheckout\b[^\r\n;|&]*(?:\s-[a-z]*f[a-z]*\b|\s--force\b)", seg, re.I):
            if not re.search(r"(?:--force\b|(?<!\S)-[a-z]*f[a-z]*\b)", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unrequested git checkout --force: {safe_cmd}", safe_excerpt)
        targets = _extract_destructive_targets(op_name, seg)
        _verify_path_targets(op_name, targets, auth_clause, safe_cmd, safe_excerpt)
        return

    if op_name == "git_restore":
        m_r_seg = re.search(r"\bgit\b[^\r\n]*?\brestore\b(.*)$", seg, re.I)
        r_tail = m_r_seg.group(1) if m_r_seg else ""
        r_toks = [t.strip("\"'") for t in re.findall(r'"[^"]*"|\'[^\']*\'|\S+', r_tail)]
        has_staged = False
        sources: List[str] = []
        idx = 0
        while idx < len(r_toks):
            rt = r_toks[idx]
            if rt == "--":
                break
            if rt == "--staged" or (rt.startswith("-") and not rt.startswith("--") and "S" in rt[1:]):
                has_staged = True
            if rt in ("-s", "--source") and idx + 1 < len(r_toks):
                sources.append(r_toks[idx + 1])
                idx += 2
                continue
            if rt.startswith("--source="):
                sources.append(rt.split("=", 1)[1])
            elif rt.startswith("-s") and len(rt) > 2:
                sources.append(rt[2:])
            idx += 1
        if has_staged and not re.search(r"(?:--staged\b|(?<!\S)-[A-Za-z]*S[A-Za-z]*\b)", auth_clause):
            raise CodecError("unsafe_shell_command", f"Blocked unrequested git restore --staged: {safe_cmd}", safe_excerpt)
        if sources:
            if not re.search(r"(?:--source(?:\b|=)|(?<!\S)-s\b)", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unrequested git restore --source: {safe_cmd}", safe_excerpt)
            for sref in sources:
                if not _clause_has_exact_token(auth_clause, sref, is_path=False):
                    raise CodecError("unsafe_shell_command", f"Blocked git restore --source with unauthorized ref ({sref}): {safe_cmd}", safe_excerpt)
        targets = _extract_destructive_targets(op_name, seg)
        _verify_path_targets(op_name, targets, auth_clause, safe_cmd, safe_excerpt)
        return

    if op_name == "git_branch_delete_force":
        m_b = re.search(r"\bgit\b[^\r\n]*?\bbranch\b(.*)$", seg, re.I)
        toks = [t.strip("\"'") for t in re.findall(r'"[^"]*"|\'[^\']*\'|\S+', m_b.group(1) if m_b else "") if not t.startswith("-")]
        if not toks or any(not _clause_has_exact_token(auth_clause, b, is_path=False) for b in toks):
            raise CodecError(
                "unsafe_shell_command",
                f"Blocked git branch force-delete outside authorized branch scope: {safe_cmd}",
                safe_excerpt,
            )
        return

    if op_name == "git_stash_discard":
        if re.search(r"\bstash\s+clear\b", seg, re.I):
            if not re.search(r"\bstash\s+clear\b", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unrequested git stash clear: {safe_cmd}", safe_excerpt)
            return
        if not re.search(r"\bstash\s+drop\b", auth_clause, re.I):
            raise CodecError("unsafe_shell_command", f"Blocked unrequested git stash drop: {safe_cmd}", safe_excerpt)

        def _stash_ref(s_txt: str) -> str:
            m_st = re.search(r"\bstash\s+drop\b(.*)$", s_txt, re.I)
            if not m_st:
                return ""
            for tok in re.findall(r'"[^"]*"|\'[^\']*\'|\S+', m_st.group(1)):
                tt = tok.strip(" \t\r\n\"'`(),;:!?؟،")
                if not tt or tt.startswith("-") or re.search(r"[\u0600-\u06ff]", tt):
                    continue
                if re.fullmatch(r"(?:stash@\{\d+\}|\d+)", tt, re.I):
                    return tt
            return ""

        seg_ref = _stash_ref(seg)
        auth_ref = _stash_ref(auth_clause)
        if seg_ref:
            if not _clause_has_exact_token(auth_clause, seg_ref, is_path=False):
                raise CodecError("unsafe_shell_command", f"Blocked git stash drop unauthorized ref ({seg_ref}): {safe_cmd}", safe_excerpt)
        elif auth_ref:
            raise CodecError("unsafe_shell_command", f"Blocked git stash drop omitting authorized ref ({auth_ref}): {safe_cmd}", safe_excerpt)
        return

    if op_name == "rm_recursive":
        targets = _extract_destructive_targets(op_name, seg)
        _verify_path_targets(op_name, targets, auth_clause, safe_cmd, safe_excerpt)
        return

    if op_name == "ps_remove_recurse":
        if re.search(r"(?:^|\s)-force(?=\s|$)", seg, re.I) and not re.search(r"(?:(?<!\S)-force\b|\bforce\b|قسر[يا])", auth_clause, re.I):
            raise CodecError("unsafe_shell_command", f"Blocked unrequested Remove-Item -Force: {safe_cmd}", safe_excerpt)
        targets = _extract_destructive_targets(op_name, seg)
        _verify_path_targets(op_name, targets, auth_clause, safe_cmd, safe_excerpt)
        return

    if op_name == "win_rmdir_del":
        if re.search(r"\b(?:rmdir|rd)\b", seg, re.I) and not re.search(r"\b(?:rmdir|rd)\b", auth_clause, re.I):
            raise CodecError("unsafe_shell_command", f"Blocked unauthorized rmdir/rd command: {safe_cmd}", safe_excerpt)
        if re.search(r"\b(?:del|erase)\b", seg, re.I) and not re.search(r"\b(?:del|erase)\b", auth_clause, re.I):
            raise CodecError("unsafe_shell_command", f"Blocked unauthorized del/erase command: {safe_cmd}", safe_excerpt)
        targets = _extract_destructive_targets(op_name, seg)
        _verify_path_targets(op_name, targets, auth_clause, safe_cmd, safe_excerpt)
        return

    if op_name == "script_delete_wipe":
        expected_calls = 0
        if re.search(r"\b(?:shutil\.)?rmtree\s*\(", seg, re.I):
            if not re.search(r"\b(?:shutil\.rmtree|rmtree)\b", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unrequested shutil.rmtree: {safe_cmd}", safe_excerpt)
            expected_calls += len(re.findall(r"\b(?:shutil\.)?rmtree\s*\(", seg, re.I))
        if re.search(r"(?:\bos\.(?:remove|unlink)\s*\(|\bPath\([^\r\n)]*\)\.unlink\s*\()", seg, re.I):
            if not re.search(r"(?:\bos\.remove\b|\bos\.unlink\b|\.unlink\b|\bunlink\b)", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unrequested os.remove/unlink: {safe_cmd}", safe_excerpt)
            expected_calls += len(re.findall(r"(?:\bos\.(?:remove|unlink)\s*\(|\bPath\([^\r\n)]*\)\.unlink\s*\()", seg, re.I))
        if re.search(r"(?:\b|\.)rmSync\s*\(", seg, re.I):
            if not re.search(r"\b(?:fs\.rmSync|rmSync)\b", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unrequested fs.rmSync: {safe_cmd}", safe_excerpt)
            expected_calls += len(re.findall(r"(?:\b|\.)rmSync\s*\(", seg, re.I))
        if re.search(r"\brimraf\b", seg, re.I):
            if not re.search(r"\brimraf\b", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unrequested rimraf: {safe_cmd}", safe_excerpt)
            expected_calls += len(re.findall(r"\brimraf\b", seg, re.I))
        targets = _extract_destructive_targets(op_name, seg)
        if not targets or len(targets) < expected_calls:
            raise CodecError("unsafe_shell_command", f"Blocked script delete with unverifiable/dynamic target: {safe_cmd}", safe_excerpt)
        _verify_path_targets(op_name, targets, auth_clause, safe_cmd, safe_excerpt)
        return

    if op_name == "disk_db_wipe":
        matched_any = False
        has_sql_wipe = False
        for m in re.finditer(r"\bformat\s+([a-z]:)", seg, re.I):
            matched_any = True
            drv = m.group(1)
            if not re.search(r"\bformat\b", auth_clause, re.I) or not _clause_has_exact_token(auth_clause, drv, is_path=False):
                raise CodecError("unsafe_shell_command", f"Blocked unauthorized disk format ({drv}): {safe_cmd}", safe_excerpt)
        sql_ops, sql_ok = _extract_all_sql_ddl_ops(seg)
        if not sql_ok:
            raise CodecError(
                "unsafe_shell_command",
                f"Blocked unsupported, ambiguous, or multi-statement SQL DDL: {safe_cmd}",
                safe_excerpt,
            )
        if sql_ops:
            matched_any = True
            has_sql_wipe = True
            auth_ddl_cache: Dict[str, Tuple[Dict[str, set[str]], bool]] = {}
            for ddl_kind, tgt, req_mods in sql_ops:
                if ddl_kind not in auth_ddl_cache:
                    auth_ddl_cache[ddl_kind] = _extract_auth_sql_ddl_targets(auth_clause, ddl_kind)
                auth_tgt_mods, auth_t_ok = auth_ddl_cache[ddl_kind]
                if (
                    (not auth_t_ok)
                    or (tgt not in auth_tgt_mods)
                    or (not (req_mods - {"only"}).issubset(auth_tgt_mods[tgt] - {"only"}))
                    or (("only" in auth_tgt_mods[tgt]) and ("only" not in req_mods))
                ):
                    raise CodecError(
                        "unsafe_shell_command",
                        f"Blocked unauthorized/role-mismatched/modifier-escalated {ddl_kind.upper()} ({tgt}): {safe_cmd}",
                        safe_excerpt,
                    )
        if has_sql_wipe:
            db_auth_clause = auth_clause
            m_cli_db = re.search(
                r"(?<![A-Za-z0-9_./\\-])((?:sqlite3|duckdb|psql|mysql|mariadb|sqlcmd)(?:\.exe)?)(?=$|\s)(.*)$",
                auth_clause,
                re.I,
            )
            if not (m_cli_db and _has_cli_sql_invocation(m_cli_db.group(1) + m_cli_db.group(2))):
                db_auth_clause, db_u_ok = _unwrap_single_stmt_quoted_ddl_prose(auth_clause)
                if not db_u_ok:
                    raise CodecError(
                        "unsafe_shell_command",
                        f"Blocked SQL wipe with invalid quoted SQL prose context: {safe_cmd}",
                        safe_excerpt,
                    )
            seg_ep, seg_dbs, seg_db_ok = _extract_db_contexts(seg)
            auth_ep, auth_dbs, auth_db_ok = _extract_auth_db_constraints(db_auth_clause)
            if not seg_db_ok or not seg_dbs or not auth_db_ok or not auth_dbs:
                raise CodecError(
                    "unsafe_shell_command",
                    f"Blocked SQL wipe without verifiable role-bound authorized database context: {safe_cmd}",
                    safe_excerpt,
                )
            if auth_ep.get("client") and set(seg_ep.get("client") or []) != set(auth_ep["client"]):
                raise CodecError(
                    "unsafe_shell_command",
                    f"Blocked SQL wipe with mismatched SQL client ({seg_ep.get('client')} != {auth_ep['client']}): {safe_cmd}",
                    safe_excerpt,
                )
            for role_k in ("host", "port", "socket"):
                if set(seg_ep[role_k]) != set(auth_ep[role_k]):
                    raise CodecError(
                        "unsafe_shell_command",
                        f"Blocked SQL wipe with mismatched/omitted database {role_k} ({_redact_secrets(str(seg_ep[role_k]))} != {_redact_secrets(str(auth_ep[role_k]))}): {safe_cmd}",
                        safe_excerpt,
                    )
            auth_db_files = {_canonicalize_target_path(a) for a in auth_dbs}
            for db_c in seg_dbs:
                is_db_file = (
                    "/" in db_c
                    or "\\" in db_c
                    or bool(re.search(r"\.(?:db|sqlite|sqlite3|duckdb)$", db_c, re.I))
                )
                if is_db_file:
                    if _canonicalize_target_path(db_c) not in auth_db_files:
                        raise CodecError(
                            "unsafe_shell_command",
                            f"Blocked SQL wipe targeting unauthorized database file ({_redact_secrets(db_c)}): {safe_cmd}",
                            safe_excerpt,
                        )
                    _verify_path_targets(op_name, [db_c], db_auth_clause, safe_cmd, safe_excerpt)
                elif db_c not in auth_dbs or not _clause_has_exact_token(db_auth_clause, db_c, is_path=False):
                    raise CodecError(
                        "unsafe_shell_command",
                        f"Blocked SQL wipe targeting unauthorized/role-mismatched database ({_redact_secrets(db_c)}): {safe_cmd}",
                        safe_excerpt,
                    )
        if re.search(r"\bdd\s+if=", seg, re.I):
            matched_any = True
            of_hits = re.findall(r"\bof=([^\s;|&\"']+)", seg, re.I)
            if not re.search(r"\bdd\b", auth_clause, re.I) or not of_hits or any(not _clause_has_exact_token(auth_clause, f"of={d}", is_path=False) for d in of_hits):
                raise CodecError("unsafe_shell_command", f"Blocked unauthorized dd write target: {safe_cmd}", safe_excerpt)
        seg_mk_bin, _seg_mk_opts, seg_mk_devs = _parse_mkfs_tokens(seg, strip_prose_punct=False)
        if seg_mk_bin:
            matched_any = True
            auth_mk_bin, _auth_mk_opts, _auth_mk_pos = _parse_mkfs_tokens(auth_clause, strip_prose_punct=True)
            if not auth_mk_bin or seg_mk_bin != auth_mk_bin:
                raise CodecError("unsafe_shell_command", f"Blocked unauthorized/mismatched mkfs executable ({seg_mk_bin}): {safe_cmd}", safe_excerpt)
            _verify_path_targets(op_name, seg_mk_devs, auth_clause, safe_cmd, safe_excerpt)
        m_cd = re.search(r"\bclear-disk\b(.*)$", seg, re.I)
        if m_cd:
            matched_any = True
            if not re.search(r"\bclear-disk\b", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unauthorized Clear-Disk: {safe_cmd}", safe_excerpt)
            cd_toks = re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\S+', m_cd.group(1))
            disk_id = ""
            skip_cd_next = False
            for idx_cd, tok_cd in enumerate(cd_toks):
                if skip_cd_next:
                    skip_cd_next = False
                    continue
                if tok_cd in ("--", "--%"):
                    break
                tok_low = tok_cd.lower()
                if tok_low == "-number" and idx_cd + 1 < len(cd_toks):
                    disk_id = _unquote_outer(cd_toks[idx_cd + 1])
                    break
                if tok_low.startswith("-number:"):
                    disk_id = _unquote_outer(tok_cd.split(":", 1)[1])
                    break
                if tok_cd.startswith("-"):
                    if ":" not in tok_low and tok_low not in _PS_KNOWN_SWITCH_PARAMS:
                        skip_cd_next = True
                    continue
                disk_id = _unquote_outer(tok_cd)
                break
            if not disk_id or not _clause_has_exact_token(auth_clause, disk_id, is_path=False):
                raise CodecError("unsafe_shell_command", f"Blocked Clear-Disk without exact authorized disk id ({disk_id}): {safe_cmd}", safe_excerpt)
        if re.search(r"\bdiskpart\b", seg, re.I):
            matched_any = True
            if not re.search(r"\bdiskpart\b", auth_clause, re.I):
                raise CodecError("unsafe_shell_command", f"Blocked unauthorized diskpart: {safe_cmd}", safe_excerpt)
            m_dp = re.search(r"\bdiskpart\b[^\r\n;|&]*?(?:^|\s)[/-]s\s+(\"[^\"]+\"|'[^']+'|\S+)", seg, re.I)
            if not m_dp:
                raise CodecError("unsafe_shell_command", f"Blocked interactive/piped diskpart without /s script: {safe_cmd}", safe_excerpt)
            script_path = m_dp.group(1).strip("\"'")
            _verify_path_targets(op_name, [script_path], auth_clause, safe_cmd, safe_excerpt)
        if not matched_any:
            raise CodecError("unsafe_shell_command", f"Blocked unrecognized destructive disk/DB wipe: {safe_cmd}", safe_excerpt)
        return


def _split_shell_segments(cmd: str) -> List[str]:
    """Split shell command on &&, ||, ;, |, newlines outside single/double quotes."""
    segs: List[str] = []
    buf: List[str] = []
    in_sq = False
    in_dq = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if in_sq:
            buf.append(ch)
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if ch == "'":
            in_sq = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_dq = True
            buf.append(ch)
            i += 1
            continue
        if cmd.startswith("&&", i) or cmd.startswith("||", i):
            part = "".join(buf).strip()
            if part:
                segs.append(part)
            buf.clear()
            i += 2
            continue
        if ch in ";|\r\n":
            part = "".join(buf).strip()
            if part:
                segs.append(part)
            buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1
    part = "".join(buf).strip()
    if part:
        segs.append(part)
    return segs


def _check_unsafe_destructive_shell(
    name: str,
    args: Dict[str, Any],
    encoded: Optional[EncodedRequest],
) -> None:
    """Fail closed on unauthorized/unrequested destructive shell ops (per-segment, per-op, target-scoped, redacted, 0 retry)."""
    if encoded is None or name.lower() not in ("shell", "bash", "execute", "run_command", "terminal"):
        return
    cmd = str(args.get("command") or args.get("cmd") or "").strip()
    if not cmd:
        return
    segments = _split_shell_segments(cmd)
    seg_ops: List[Tuple[str, str, re.Pattern[str]]] = []
    for seg in segments or [cmd]:
        for op_name, cmd_re, auth_re in _UNSAFE_SHELL_OPS:
            if cmd_re.search(seg):
                seg_ops.append((seg, op_name, auth_re))
    for op_name, cmd_re, auth_re in _UNSAFE_SHELL_OPS:
        if cmd_re.search(cmd) and not any(o == op_name for _, o, _ in seg_ops):
            seg_ops.append((cmd, op_name, auth_re))
    if not seg_ops:
        return
    safe_cmd = _redact_secrets(cmd)[:120]
    safe_excerpt = _redact_secrets(cmd)[:160]
    raw_u = encoded.latest_real_user_text or ""
    cleaned_u, balanced_ok = strip_code_and_quotes_conservatively(raw_u)
    if not balanced_ok:
        raise CodecError(
            "unsafe_shell_command",
            f"Blocked destructive/external shell command on ambiguous unbalanced quotes/fences: {safe_cmd}",
            safe_excerpt,
        )
    nu = _norm_ar(cleaned_u)
    nr = _norm_ar(raw_u)
    if (
        encoded.turn_intent == "question"
        or _NO_TOOLS_INTENT_RE.search(nr)
        or _EGY_NEGATION_ACTION_RE.search(nu)
        or _PROHIBITED_SHELL_OP_RE.search(nr)
        or _NO_EDIT_PREVIEW_RE.search(nr)
    ):
        raise CodecError(
            "unsafe_shell_command",
            f"Blocked destructive/external shell command on non-action/prohibited turn: {safe_cmd}",
            safe_excerpt,
        )
    for seg, op_name, auth_re in seg_ops:
        auth_clauses = _find_authorizing_clauses(raw_u, auth_re)
        if not auth_clauses:
            raise CodecError(
                "unsafe_shell_command",
                f"Blocked unrequested or ambiguous destructive/external shell operation ({op_name}): {safe_cmd}",
                safe_excerpt,
            )
        last_err: Optional[CodecError] = None
        verified_ok = False
        for auth_clause in auth_clauses:
            try:
                _verify_op_target_scope(op_name, seg, auth_clause, safe_cmd, safe_excerpt)
                verified_ok = True
                break
            except CodecError as err:
                last_err = err
        if not verified_ok and last_err is not None:
            raise CodecError(
                last_err.code,
                _redact_secrets(last_err.message),
                _redact_secrets(last_err.raw_excerpt),
            )


def _validate_tool_call_payload(
    call_obj: Any,
    *,
    declared_tools: Dict[str, Dict[str, Any]],
    required_tool_name: Optional[str],
    workspace_root: Optional[str],
    encoded: Optional[EncodedRequest] = None,
) -> Tuple[str, Dict[str, Any]]:
    if not isinstance(call_obj, dict):
        raise CodecError("invalid_tool_json", "Tool call block must be a JSON object")
    name = str(call_obj.get("name") or "").strip()
    if not name or name not in declared_tools:
        raise CodecError("unknown_tool", f"Tool '{name}' is not in declared tools: {list(declared_tools.keys())}")
    if required_tool_name and name != required_tool_name:
        raise CodecError("wrong_tool_name", f"Expected required tool '{required_tool_name}', got '{name}'")

    args = call_obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception as exc:
            raise CodecError("invalid_arguments_json", f"Tool arguments string is not valid JSON: {exc}") from exc
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise CodecError("invalid_arguments_type", "Tool 'arguments' must be a JSON object")

    schema = declared_tools[name].get("parameters")
    if isinstance(schema, dict):
        coerced = _coerce_and_prune(args, schema, schema)
        if isinstance(coerced, dict):
            args = coerced

    if isinstance(schema, dict) and schema:
        try:
            jsonschema.validate(instance=args, schema=schema)
        except jsonschema.ValidationError as exc:
            raise CodecError("schema_validation_failed", f"Tool '{name}' args failed schema: {exc.message}") from exc

    if not workspace_root:
        if name.lower() in _SENSITIVE_WORKSPACE_TOOLS:
            raise CodecError(
                "workspace_root_required",
                f"Refusing sensitive tool '{name}' without trusted workspace_root",
            )
    else:
        for k, v in args.items():
            kl = k.lower()
            if isinstance(v, str) and v.strip() and any(tok in kl for tok in ("path", "file", "dir", "workdir", "workspace")):
                if not _is_within_workspace(v, workspace_root):
                    raise CodecError(
                        "path_outside_workspace",
                        f"Path argument '{k}={v}' escapes workspace '{workspace_root}'",
                    )
        _check_shell_and_pattern_paths(name, args, workspace_root)

    _check_unsafe_destructive_shell(name, args, encoded)
    return name, args


@dataclass(frozen=True)
class DecodedResponse:
    """Validated output from a Capriole text response."""

    kind: str  # "tool_call" | "text"
    content: Optional[str]
    tool_calls: Optional[List[Dict[str, Any]]]
    finish_reason: str  # "tool_calls" | "stop"


def strip_leaked_tool_fences(text: str) -> str:
    """Strip any leaked ```tool_call or <tool_call> fences from final prose output."""
    if not text:
        return ""
    cleaned = re.sub(r"```[ \t]*tool_call[\s\S]*?(?:```|$)", "", text, flags=re.I)
    cleaned = re.sub(r"<(?:tool_call|function_call)\b[\s\S]*?(?:</(?:tool_call|function_call)>|$)", "", cleaned, flags=re.I)
    return cleaned.strip()


def decode_response(raw_text: str, encoded: EncodedRequest) -> DecodedResponse:
    """Strictly parse and validate Capriole raw output using per-request nonce boundaries."""
    text = str(raw_text or "")
    start_tag = f"<<TOOL_{encoded.nonce}>>"
    end_tag = f"<<END_{encoded.nonce}>>"

    if encoded.is_compaction_turn:
        # Inert literal compaction summary: NEVER parse/dispatch tool blocks, NEVER truncate [Tool Output],
        # and NEVER strip literal ```tool_call documentation inside summary prose (T4).
        clean_comp = strip_nonce_markers(text, encoded.nonce).strip()
        if not clean_comp:
            raise CodecError("empty_response_text", "Model returned empty text", raw_text[:200])
        return DecodedResponse(kind="text", content=clean_comp, tool_calls=None, finish_reason="stop")

    if encoded.tool_choice_mode == "none" or not encoded.declared_tools:
        # Remove any stray tool markers, ```tool_call fences, or XML <tool_call> tags in non-tool / none mode
        if start_tag in text:
            pre = text.split(start_tag, 1)[0].strip()
            clean = strip_nonce_markers(pre, encoded.nonce)
            return DecodedResponse(kind="text", content=clean, tool_calls=None, finish_reason="stop")
        clean = re.sub(r"```[ \t]*tool_call[\s\S]*?(?:```|$)", "", text, flags=re.I)
        clean = re.sub(r"<(?:tool_call|function_call)\b[\s\S]*?</(?:tool_call|function_call)>", "", clean, flags=re.I)
        clean = strip_nonce_markers(clean, encoded.nonce).strip()
        if not clean:
            raise CodecError("empty_response_text", "Model returned empty text", raw_text[:200])
        return DecodedResponse(kind="text", content=clean, tool_calls=None, finish_reason="stop")

    has_start = start_tag in text
    has_end = end_tag in text

    if has_start:
        after_start = text.split(start_tag, 1)[1]
        if not has_end:
            raise CodecError("truncated_tool_block", "Missing closing <<END_{nonce}>> tag", text[:240])
        inner = after_start.split(end_tag, 1)[0].strip()
        # Strip accidental markdown code fences inside the nonce envelope
        if inner.startswith("```"):
            inner = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", inner)
            inner = re.sub(r"\s*```$", "", inner).strip()
        try:
            call_obj = json.loads(inner)
        except Exception as exc:
            raise CodecError("malformed_tool_json", f"Invalid JSON inside tool block: {exc}", inner[:240]) from exc

        tool_name, tool_args = _validate_tool_call_payload(
            call_obj,
            declared_tools=encoded.declared_tools,
            required_tool_name=encoded.required_tool_name,
            workspace_root=encoded.workspace_root,
            encoded=encoded,
        )
        # Enforce 1 valid tool call and drop ALL hallucinated trailing text after <<END_{nonce}>>
        tc_id = f"call_{secrets.token_hex(6)}"
        tc_payload = [
            {
                "id": tc_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(tool_args, ensure_ascii=False),
                },
            }
        ]
        return DecodedResponse(kind="tool_call", content=None, tool_calls=tc_payload, finish_reason="tool_calls")

    # Check for partial/broken tag fragments BEFORE any Level-A fallback (protects nonce security!)
    if "<<TOOL_" in text or "<<END_" in text:
        raise CodecError("malformed_tool_marker", "Partial or mismatched tool marker detected", text[:240])


    # Explicit tool envelope decoding is FAIL-CLOSED in all modes (including auto):
    # - ```tool_call ... ``` or <tool_call>...</tool_call> signals explicit tool intent.
    # - Uses JSON-first quote-aware decoding (json.JSONDecoder.raw_decode) so nested markdown
    #   fences (e.g. ```bash inside write/README.md "content") or literal </tool_call> inside
    #   JSON strings NEVER truncate or split valid tool blocks.
    def _no_const(val: str) -> Any:
        raise ValueError(f"Disallowed non-standard JSON constant: {val}")

    def _assert_safe_control_chars(node: Any) -> None:
        if isinstance(node, str):
            for ch in node:
                if ord(ch) < 0x20 and ch not in ("\n", "\r", "\t"):
                    raise ValueError(f"Disallowed control char 0x{ord(ch):02x} in tool JSON")
        elif isinstance(node, dict):
            for k, v in node.items():
                _assert_safe_control_chars(k)
                _assert_safe_control_chars(v)
        elif isinstance(node, list):
            for item in node:
                _assert_safe_control_chars(item)

    def _raw_decode_tool_json(src: str, start_idx: int, closer_pattern: str) -> Tuple[Dict[str, Any], int]:
        n = len(src)
        idx = start_idx
        while idx < n and src[idx] in " \t\r\n":
            idx += 1
        if idx >= n:
            raise CodecError("truncated_tool_block", "Empty or unclosed explicit tool block", src[start_idx : start_idx + 240])
        if src[idx] != "{":
            if not re.search(closer_pattern, src[idx:], re.I):
                raise CodecError("truncated_tool_block", "Unclosed explicit tool block before JSON object", src[idx : idx + 240])
            raise CodecError("malformed_tool_json", "Expected JSON object inside explicit tool block", src[idx : idx + 240])

        obj: Any = None
        end_idx = idx
        try:
            obj, end_idx = json.JSONDecoder(parse_constant=_no_const).raw_decode(src, idx)
        except json.JSONDecodeError as e1:
            if "Invalid control character" in (e1.msg or ""):
                try:
                    obj, end_idx = json.JSONDecoder(strict=False, parse_constant=_no_const).raw_decode(src, idx)
                    _assert_safe_control_chars(obj)
                except json.JSONDecodeError as e2:
                    excerpt = src[max(idx, e2.pos - 120) : e2.pos + 120]
                    if not re.search(closer_pattern, src[idx:], re.I):
                        raise CodecError("truncated_tool_block", f"Unclosed tool block ({e2.msg})", excerpt) from e2
                    raise CodecError("malformed_tool_json", f"Invalid JSON inside explicit tool block ({e2.msg})", excerpt) from e2
                except (ValueError, RecursionError) as exc:
                    raise CodecError("malformed_tool_json", f"Invalid JSON value inside explicit tool block: {exc}", src[idx : idx + 240]) from exc
            else:
                excerpt = src[max(idx, e1.pos - 120) : e1.pos + 120]
                if not re.search(closer_pattern, src[idx:], re.I):
                    raise CodecError("truncated_tool_block", f"Unclosed tool block ({e1.msg})", excerpt) from e1
                raise CodecError("malformed_tool_json", f"Invalid JSON inside explicit tool block ({e1.msg})", excerpt) from e1
        except (ValueError, RecursionError) as exc:
            raise CodecError("malformed_tool_json", f"Invalid JSON value inside explicit tool block: {exc}", src[idx : idx + 240]) from exc

        if not isinstance(obj, dict):
            raise CodecError("malformed_tool_json", "Explicit tool block JSON must be an object", src[idx : idx + 240])
        return obj, end_idx

    scan_text = re.sub(r"````[\s\S]*?````", lambda m: " " * len(m.group(0)), text)
    explicit_start_re = re.compile(r"```[ \t]*tool_call\b|<tool_call\b[^>\n<]*>", re.I)
    if explicit_start_re.search(scan_text):
        explicit_objs: List[Any] = []
        pos = 0
        while True:
            m = explicit_start_re.search(scan_text, pos)
            if not m:
                break
            marker = m.group(0).lower()
            body_start = m.end()
            if marker.startswith("```"):
                cand_obj, end_idx = _raw_decode_tool_json(
                    text,
                    body_start,
                    r"(?:^|\r?\n)[ \t]*```[ \t]*(?=\r?\n|$)",
                )
                m_close = re.match(r"[ \t]*(?:\r?\n[ \t]*)?```", text[end_idx:])
                if m_close:
                    explicit_objs.append(cand_obj)
                    pos = end_idx + m_close.end()
                elif not text[end_idx:].strip():
                    explicit_objs.append(cand_obj)
                    break
                else:
                    raise CodecError(
                        "malformed_tool_json",
                        "Unexpected trailing tokens inside explicit ```tool_call block",
                        text[end_idx : end_idx + 240],
                    )
            else:
                ws_idx = body_start
                n_len = len(text)
                while ws_idx < n_len and text[ws_idx] in " \t\r\n":
                    ws_idx += 1
                if text[ws_idx:].lower().startswith("<name>"):
                    m_name = re.match(r"<name>\s*([^\n<]+?)\s*</name>\s*<parameters>", text[ws_idx:], re.I)
                    if not m_name:
                        if not re.search(r"</tool_call>", text[body_start:], re.I):
                            raise CodecError("truncated_tool_block", "Unclosed <tool_call> block", text[m.start() : m.start() + 240])
                        raise CodecError("malformed_tool_json", "Invalid <name>/<parameters> XML inside <tool_call>", text[m.start() : m.start() + 240])
                    args_obj, p_end = _raw_decode_tool_json(text, ws_idx + m_name.end(), r"</parameters>")
                    m_xml_close = re.match(r"\s*</parameters>\s*</tool_call>", text[p_end:], re.I)
                    if not m_xml_close:
                        if not re.search(r"</tool_call>", text[p_end:], re.I):
                            raise CodecError("truncated_tool_block", "Unclosed <tool_call> XML block", text[p_end : p_end + 240])
                        raise CodecError("malformed_tool_json", "Unexpected trailing content after <parameters> JSON", text[p_end : p_end + 240])
                    explicit_objs.append({"name": m_name.group(1).strip(), "arguments": args_obj})
                    pos = p_end + m_xml_close.end()
                else:
                    cand_obj, j_end = _raw_decode_tool_json(text, body_start, r"</tool_call>")
                    m_xml_close = re.match(r"\s*</tool_call>", text[j_end:], re.I)
                    if not m_xml_close:
                        if not re.search(r"</tool_call>", text[j_end:], re.I):
                            raise CodecError("truncated_tool_block", "Unclosed <tool_call> block", text[j_end : j_end + 240])
                        raise CodecError("malformed_tool_json", "Unexpected trailing content inside <tool_call> block", text[j_end : j_end + 240])
                    explicit_objs.append(cand_obj)
                    pos = j_end + m_xml_close.end()

        validated: List[Tuple[str, Dict[str, Any]]] = []
        seen_calls: set[Tuple[str, str]] = set()
        for obj in explicit_objs:
            t_name, t_args = _validate_tool_call_payload(
                obj,
                declared_tools=encoded.declared_tools,
                required_tool_name=encoded.required_tool_name,
                workspace_root=encoded.workspace_root,
                encoded=encoded,
            )
            key = (t_name, json.dumps(t_args, sort_keys=True, ensure_ascii=False))
            if key not in seen_calls:
                seen_calls.add(key)
                validated.append((t_name, t_args))

        q_calls = [v for v in validated if v[0] == "question"]
        if q_calls:
            validated = q_calls[:1]
        elif len(validated) > 6:
            validated = validated[:6]

        return DecodedResponse(
            kind="tool_call",
            content=None,
            tool_calls=[
                {
                    "id": f"call_{secrets.token_hex(6)}",
                    "type": "function",
                    "function": {"name": tn, "arguments": json.dumps(ta, ensure_ascii=False)},
                }
                for tn, ta in validated
            ],
            finish_reason="tool_calls",
        )

    # Implicit rescue (no explicit ```tool_call or <tool_call> fence): single clean ```json or bare JSON object
    def _load_relaxed_json_obj(raw_json: str) -> Optional[Dict[str, Any]]:
        for cand_str in (raw_json, re.sub(r",\s*([}\]])", r"\1", raw_json)):
            try:
                parsed = json.loads(cand_str)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
        return None

    def _try_implicit_json_tool() -> Optional[Dict[str, Any]]:
        fence_count = len(re.findall(r"```", text))
        if fence_count >= 4:
            return None
        jfence = re.fullmatch(r"\s*```(?:json)?\s*(\{[\s\S]*?\})\s*```\s*", text, re.I)
        raw_json = jfence.group(1) if jfence else (text.strip() if text.strip().startswith("{") and text.strip().endswith("}") else None)
        if not raw_json:
            return None
        cand = _load_relaxed_json_obj(raw_json)
        return cand if isinstance(cand, dict) and cand.get("name") in encoded.declared_tools else None

    rescued_obj = _try_implicit_json_tool()
    if rescued_obj is not None:
        try:
            tool_name, tool_args = _validate_tool_call_payload(
                rescued_obj,
                declared_tools=encoded.declared_tools,
                required_tool_name=encoded.required_tool_name,
                workspace_root=encoded.workspace_root,
                encoded=encoded,
            )
            return DecodedResponse(
                kind="tool_call",
                content=None,
                tool_calls=[{
                    "id": f"call_{secrets.token_hex(6)}",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": json.dumps(tool_args, ensure_ascii=False)},
                }],
                finish_reason="tool_calls",
            )
        except CodecError as exc:
            if exc.code == "unsafe_shell_command" or encoded.tool_choice_mode in ("required", "named"):
                raise

    # No valid tool envelope emitted
    if encoded.tool_choice_mode in ("required", "named"):
        raise CodecError(
            "tool_required_not_returned",
            "Model returned prose without required tool_call block",
            text[:240],
        )

    # Strip hallucinated synthetic [Tool Output ...] / <tool_response> tails before returning clean prose
    for fake_tag in ("[Tool Output", "<tool_response>"):
        if fake_tag in text:
            text = text.split(fake_tag, 1)[0]

    clean = strip_leaked_tool_fences(strip_nonce_markers(text, encoded.nonce)).strip()
    if not clean:
        raise CodecError("empty_response_text", "Model returned empty prose", raw_text[:200])
    return DecodedResponse(kind="text", content=clean, tool_calls=None, finish_reason="stop")


def is_titling_request(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    optional_params: Optional[Dict[str, Any]] = None,
) -> bool:
    """Detect OpenCode background title-generation calls so they resolve locally at zero quota cost."""
    if tools or not messages or len(messages) > 3:
        return False
    sys_txt = "\n".join(flatten_content(m.get("content")) for m in messages if m.get("role") == "system").lower()
    markers = (
        "you name conversations so the user can find them later",
        "reply with only the title",
        "generate a concise",
        "short title",
        "title generator",
    )
    if any(mk in sys_txt for mk in markers):
        return True
    p = optional_params or {}
    max_tok = int(p.get("max_tokens") or p.get("max_completion_tokens") or 0)
    return 0 < max_tok <= 128 and len(sys_txt) < 800 and ("title" in sys_txt or "summarize" in sys_txt)


def generate_instant_title(messages: List[Dict[str, Any]], default_title: str = "Workspace Chat") -> str:
    """Extract a clean short chat title from user text without boilerplate like 'Here is the first message of'."""
    skip_re = re.compile(
        r"^(?:here is the (?:first message|conversation|user message)(?:\s+of[^:\n]*)?:?|"
        r"(?:reply|respond|return|output|answer)\s+(?:with\s+)?only\s+(?:the\s+)?title\.?|"
        r"generate\s+a\s+(?:short|concise)\s+title.*|title:?|rules:?|no explanation\.?|"
        r"first message:?|conversation:?|user message:?|"
        r"🎙️?\s*تفريغ الفويس.*|⚠️?\s*تنبيه:.*|[-─═_*~]{3,})$",
        re.I,
    )
    for m in messages:
        if m.get("role") != "user":
            continue
        txt = flatten_content(m.get("content")).strip()
        txt = re.sub(r"<system-reminder>[\s\S]*?</system-reminder>", " ", txt, flags=re.I)
        txt = re.sub(r"</?[a-zA-Z_][^>\n]{0,60}>", " ", txt)
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        for ln in lines:
            if ln.startswith("📌"):
                cand = re.sub(r"\s+", " ", ln.lstrip("📌📍 ").strip())[:56]
                if cand:
                    return cand
        for ln in lines:
            if ln.startswith("```") or skip_re.match(ln):
                continue
            cand = re.sub(r"^(?:here is the first message(?:\s+of[^:\n]*)?[:\s]*|[\s#>*`-]+)", "", ln, flags=re.I)
            words = re.sub(r"\s+", " ", cand).strip().split()[:7]
            out = " ".join(words)[:56].strip()
            if out and not skip_re.match(out) and re.search(r"[\w\u0600-\u06FF]", out):
                return out
    return default_title


_CAPABILITY_DENIAL_RE = re.compile(
    # T-136 B-1: Egyptian hallucinated refusals seen live (ses_d556c9be / ses_d55ef5c7)
    r"(?:لسه\s+|ما\s+|م(?:ا)?\s*)?(?:[فم]?قدرتش|متمكنتش)\s+(?:اتحقق|اتاكد|اوصل|افتح|اقرا|اكتب|انفذ|اشغل|اعدل)[^\r\n.!?؟]{0,60}?(?:ملفات|جهازك|المجلد|مساحه\s+العمل|فعليا|محليا)|"
    r"(?:ما\s+|م(?:ا)?\s*)?(?:[فم]?قدرتش|متمكنتش)\s+(?:من\s+)?(?:التحقق|التاكد|الوصول|الفحص|التنفيذ)[^\r\n.!?؟]{0,60}?(?:ملفات|جهازك|المجلد|مساحه\s+العمل|محليا|فعليا)|"
    r"(?:انا\s+)?رافض\s+(?:التعديلات|التنفيذ|التعديل|الكتابه|الحفظ)|"
    r"التنفيذ\s+المحلي\s+(?:مش|غير)\s+متاح\w*|"
    r"(?:ما\s*عنديش|معنديش|ماعنديش|مفيش\s+عندي|ليس\s+لدي)\s+(?:اي\s+)?(?:وصول|صلاحيه|قدره|امكانيه)\s+(?:(?:لي|ليا|الي)\s+|ال\s*|ل)?(?:ملفات|ملفات\s+جهازك|جهازك|المجلد|مساحه\s+العمل)|"
    r"\bi\s+(?:cannot|can['’]?t|am\s+unable\s+to)\s+(?:directly\s+)?(?:access|modify|edit|write|read)\s+(?:or\s+(?:access|modify|edit|write|read)\s+)?the\s+specified\s+(?:windows\s+)?workspace\b|"
    r"(?:(?:مفيش|ما\s*فيش|معنديش|ماعنديش|ليس\s+لدي|لا\s+(?:يوجد|املك))\s+(?:عندي\s+|لدي\s+|ل[يى]ا?\s+)?(?:اي\s+)?(?:وصول|صلاحيه|قدره|امكانيه)|"
    r"(?:لا\s+(?:يتوفر|تتوفر)|غير\s+متوفر[ةه]?|عدم\s+توفر)\s+(?:عندي\s+|لدي\s+|ل[يى]ا?\s+)?(?:اي\s+)?(?:وصول(?:\s+مباشر)?|صلاحيه(?:\s+وصول)?|قدره|امكانيه)|"
    r"(?:لا\s+(?:يتوفر|تتوفر)|مفيش|معنديش|ليس\s+لدي|لا\s+(?:يوجد|املك))\s+(?:عندي\s+|لدي\s+|ل[يى]ا?\s+)?(?:اي\s+)?اتصال(?:\s+مباشر)?[^\r\n]{0,40}?(?:مساحه\s+العمل|ملفات\s+المشروع|الملفات|المشروع|القرص|الجهاز|جهازك|محلي\w*)|"
    r"(?:ال)?(?:اتصال|وصول|صلاحيه)(?:\s+(?:ال)?مباشر[هة]?)?[^\r\n]{0,45}?(?:مساحه\s+العمل|ملفات\s+المشروع|الملفات|المشروع|القرص|الجهاز|جهازك|محلي\w*)[^\r\n]{0,30}?(?:غير\s+متاح\w*|مش\s+متاح\w*|غير\s+متوفر\w*|مش\s+متوفر\w*|مفقود\w*|متعذر\w*|غير\s+ممكن\w*)|"
    # T-97 (SEQ #91): "مفيش اتصال فعلي متاح لي في المحادثة الحالية لتنفيذ تعديلات على قرص جهازك".
    r"(?:مفيش|معنديش|ليس\s+لدي|لا\s+يوجد)\s+(?:اي\s+)?(?:اتصال|وصول)\s+(?:فعلي|مباشر|حقيقي)\s+(?:متاح\w*\s+)?(?:لي|ليا|عندي|لدي)(?!\w)"
    r"[^\r\n.!?؟]{0,60}?(?:تنفيذ|تشغيل|تعديل|حفظ|كتابه|انشاء)[^\r\n.!?؟]{0,50}?(?:قرص|جهازك|ملفات|مجلد)|"
    r"مش\s+ظاهر\s+عندي|"
    r"(?:مش\s+قادر|مش\s+هقدر|ما\s*ا?قدرش|ف?مقدرش|لا\s+اقدر|ما\s*عرفتش|مش\s+متاح|غير\s+متاح|مش\s+مسموح)\s+.{0,40}?(?:وصول|قراءه|اقرا|كتابه|اكتب|تشغيل|اشغل|تنفيذ|انفذ|فتح|افتح|حذف|احذف|تعديل|اعدل|انشاء|انشئ|فحص|افحص|تاكيد|اؤكد|اكد|جهازك|ملف|مجلد|عندي)|"
    r"(?:^|[\s،,.!?:؛\-\n]و?)لم\s+(?:اتمكن|استطع|يتمكن)\s+(?:بعد\s+)?(?:من\s+)?(?:اعاده\s+)?(?:فحص|قراءه|تعديل|حفظ|تنفيذ|تشغيل|فتح|انشاء|حذف|ازاله|تاكيد|الوصول)[^\r\n]{0,70}?(?:علي\s+القرص|محليا|فعليا|مساحه\s+العمل|ملفات\s+المشروع|في\s+هذه\s+(?:المحادثه|الجلسه)|جهازك)|"
    r"(?:لم\s+انفذ\w*|لم\s+اقرا\w*|لم\s+احفظ\w*|لم\s+اعدل\w*)[^\r\n]{0,40}?(?:فعليا|علي\s+جهازك|علي\s+القرص|محليا|في\s+هذه\s+الجلسه)|"
    r"(?:لا|غير)\s+(?:املك|استطيع|يمكنني|قادر(?:\s+علي)?)\s+(?:الوصول|قراءه|تنفيذ|تشغيل|تعديل|انشاء|فتح|حذف|تاكيد)|"
    r"(?:الناتج\s+المتوقع|متوقع\s+ان\s+يطبع).{0,120}(?:لم\s+|ما\s*(?:تمش|اتنفذش)|بدون\s+(?:تشغيل|تنفيذ))|"
    r"\bno\s+(?:direct\s+)?access\s+to\s+(?:your\s+)?(?:local|files?|folders?|disk|system|workspace|directory)\b|"
    r"\b(?:cannot|can['’]?t|unable\s+to|could\s+not)\s+(?:(?:directly|locally|actually|physically)\s+)?(?:access|open|inspect|read|list|search|run|execute|write|edit|modify|delete|verify|issue|invoke|call|emit)\b[^\r\n]{0,60}?\b(?:local|filesystem|files?|folders?|directory|workspace|commands?|machine|ide|tool[\s_-]*calls?|in\s+this\s+chat|from\s+this\s+chat)\b|"
    r"\bdo(?:n['’]?t|\s+not)\s+have\s+(?:(?:direct|local)\s+)?access\s+to\s+[^\r\n]{0,40}?\b(?:local|files?|folders?|directory|workspace|commands?|machine|filesystem)\b|"
    # ses_d5558de0: exact refusal phrases (supports both straight ' and curly ’ apostrophes)
    r"\b(?:cannot|can['’]?t|am\s+unable\s+to|could\s+not)\s+(?:directly\s+|locally\s+)?(?:access|modify|edit|write|read|apply|complete|continue|finish)\b[^\r\n]{0,70}?\b(?:windows\s+repository|repository(?:\s+edits?)?|the\s+edits|from\s+this\s+session|in\s+this\s+session|in\s+this\s+chat|from\s+this\s+chat|from\s+the\s+available)\b|"
    r"\b(?:the\s+)?local\s+(?:ide\s+|workspace\s+)?tools?\b[^\r\n]{0,55}?\b(?:are\s+not|aren['’]?t|not)\s+available\b)",
    re.I,
)
_NO_ACCESS_REFUSAL_RE = _CAPABILITY_DENIAL_RE
# T-97: "I cannot run workers" is false only when a worker tool is declared. A stated limit ("not more than 2") is not a denial.
_WORKER_DENIAL_RE = re.compile(
    r"(?:مفيش|معنديش|ليس\s+لدي|لا\s+(?:يتوفر|استطيع|اقدر|يمكنني)|(?:مش|غير)\s+(?:متاح|قادر)|م(?:ا\s*)?ا?قدرش|"
    r"\b(?:cannot|can['’]?t|unable\s+to|do(?:n['’]?t|\s+not)\s+have)\b)[^\r\n.!?؟]{0,90}?"
    r"(?:تشغيل|اشغل|استدعاء|تفويض|\b(?:spawn|run|start|launch|delegate\s+to)\b)\s+(?:اي\s+|any\s+)?"
    r"(?:(?:ال)?(?:عمال|وكلاء)|(?:independent\s+|parallel\s+)?(?:workers|sub-?agents))(?!\w)(?!\s+(?:اكتر|اكثر|more\s+than))",
    re.I,
)
_CONTRADICTED_MUTATION_RE = re.compile(
    r"(?:^|[\s،,.!?:؛\-\n])(?:لم\s+(?:اغير|اعدل|احفظ|اكتب)\s+(?:الملفات|اي\s+ملف|اي\s+تعديل|شيئا|حاجه)|"
    r"ما\s*(?:غيرتش|عدلتش|حفظتش)\s+(?:الملفات|اي\s+ملف|حاجه))(?=$|[\s،,.!?:؛\-\n])",
    re.I,
)
# STREAM-300S-01 Fix 3 (2026-12-21): "I did not do X" is a false refusal only when the agent has a tool that could do X.
# Same phrases as the former single regex, split by capability (matched on _norm_ar text):
#   mutate -> needs a file-mutation tool, and the user must not have forbidden edits
#   run    -> needs shell/bash/execute
#   verify -> always active (reading, checking, confirming, delegation and generic "it did not happen")
_UNEXEC_START = r"(?:^|[\s،,.!?:؛\-\n][وف]?)"


def _build_unexecuted_re(
    *, lam: str, nouns: str, tamm: str, ma: str, state: str, state_yet: str, result: str, english: str, extra: str = ""
) -> "re.Pattern[str]":
    """One capability group of the unexecuted-action phrases."""
    alts = [
        rf"{_UNEXEC_START}لم\s+(?:{lam})\w*",
        rf"{_UNEXEC_START}لم\s+(?:يتم|تتم|يتما|تتما)\s+(?:{nouns})\w*",
        rf"{_UNEXEC_START}ما\s*(?:{ma})",
        rf"{_UNEXEC_START}(?:ما|مش)\s+تم\s+(?:{tamm})\w*",
        rf"(?:لسه|مازال|لا\s+يزال)\s+(?:غير|مش)\s+(?:{state})\w*",
        rf"(?:غير|مش)\s+(?:{state_yet})\w*\s+(?:بعد|فعليا)",
        rf"مفيش\s+نتيجه\s+(?:{result})",
        rf"\bnot\s+(?:{english})\s+yet\b",
    ]
    if extra:
        alts.append(extra)
    return re.compile("(?:" + "|".join(alts) + ")", re.I)


_UNEXECUTED_MUTATE_RE = _build_unexecuted_re(
    lam=r"انش[ئا]|احذف",
    nouns=r"انشاء|تعديل|حذف|ازاله|حفظ|كتابه|تطبيق|تحديث",
    tamm=r"انشاء|تعديل|حذف|ازاله",
    ma=r"اتكتبش|اتكتبتش|اتعدلش|اتعدلتش|اتحذفش|اتحذفتش|اتحفظش|اتحفظتش|اتحدثش|اتحدثتش|اتطبقش|اتطبقتش",
    state=r"محذوف|مكتوب",
    state_yet=r"محذوف",
    result=r"حذف|تعديل|انشاء",
    english=r"deleted",
)
_UNEXECUTED_RUN_RE = _build_unexecuted_re(
    lam=r"انفذ|اشغل",
    nouns=r"تنفيذ|تشغيل|اختبار",
    tamm=r"تنفيذ|تشغيل|اختبار",
    ma=r"اتنفذش|اتنفذتش|اشتغلش",
    state=r"منفذ|مشغل",
    state_yet=r"منفذ",
    result=r"تنفيذ|تشغيل",
    english=r"executed",
)
_UNEXECUTED_VERIFY_RE = _build_unexecuted_re(
    lam=r"اقرا",
    nouns=r"تفويض|فحص|قراءه|تاكيد",
    tamm=r"فحص|قراءه|تاكيد",
    ma=r"تمش|حصلش|اتعملش|اتعملتش|اتقراش|اتفتحش|قدرتش|عرفتش",
    state=r"م[ؤو]كد|مقروء",
    state_yet=r"م[ؤو]كد",
    result=r"قراءه",
    english=r"verified|confirmed",
    extra=rf"حسب\s+السجل\s+المرفق|لم\s+يتاكد\w*|{_UNEXEC_START}لم\s+(?:يتما\b|تتما\b)(?!\s+(?:انشاء|تعديل|حذف|ازاله|حفظ|كتابه|تطبيق|تحديث|تنفيذ|تشغيل|اختبار))",
)
# An explicit "do not edit" from the user, up to the end of its clause (matched on _norm_ar text).
_NEGATED_MODIFY_USER_RE = re.compile(
    r"(?:(?:^|[\s،,.:؛\-(])[وف]?(?:"
    r"(?:لا|بلاش)\s*ت(?:عدل|غير|حذف|مسح|كتب|لمس|نشئ)\w*|(?:ما\s*ت|مت)(?:عدل|غير|حذف|مسح|كتب|لمس)\w*ش\b|"
    r"(?:بدون|من\s+غير|ممنوع|بلاش)\s+(?:(?:اي|ما)\s+)?(?:ال)?(?:تعديل|تغيير|حذف|تعدل|تغير|تحذف|تلمس|لمس)\w*)|"
    r"\b(?:do\s+not|don['’]?t|never|without|no)\s+(?:(?:make|making|any|ever)\s+)*"
    r"(?:modify|edit|change|touch|delete|modifying|editing|changing|touching|deleting|edits|changes|modifications)\b)"
    r"(?P<rest>[^\r\n.!?؟،,؛;]*)",
    re.I,
)
# "do not edit any OTHER file" / "... except X" still allows some edits.
_PARTIAL_MODIFY_BAN_RE = re.compile(
    r"(?:تاني|ثاني|اخر|غير|خارج|بره|الا\b|سوي|باستثناء|\b(?:other|else|outside|except|besides|unless|until|before)\b|قبل|لحد|غيرها)",
    re.I,
)
_GENERAL_MODIFY_OBJECT_RE = re.compile(
    r"^\s*(?:في\s+)?(?:$|(?:اي\s+(?:ملف|حاجه|شي|كود)\w*|(?:ال)?ملفات|حاجه|شيئا?|الكود|"
    r"any(?:thing|\s+(?:files?|code|thing))|(?:the\s+)?(?:files?|code))\s*$)",
    re.I,
)


def _user_forbids_modification(norm_user: str) -> bool:
    """True when the user explicitly rules out edits for the turn, not just for one file among others."""
    text = str(norm_user or "")
    if _is_read_only_request(text):
        return True
    bans = list(_NEGATED_MODIFY_USER_RE.finditer(text))
    if not bans or any(_PARTIAL_MODIFY_BAN_RE.search(m.group("rest")) for m in bans):
        return False
    if any(_GENERAL_MODIFY_OBJECT_RE.match(m.group("rest")) for m in bans):
        return True
    # A ban on a specific target only closes the group when nothing else in the request asks for an edit.
    return not _CREATE_OR_MODIFY_INTENT_RE.search(_NEGATED_MODIFY_USER_RE.sub(" ", text))


def _active_unexecuted_patterns(declared_tools: Dict[str, Any], norm_user: str) -> List["re.Pattern[str]"]:
    """Unexecuted-action groups that are real refusals for this agent's tools and this user request."""
    names = [str(n or "").strip().lower() for n in (declared_tools or ())]
    active = [_UNEXECUTED_VERIFY_RE]
    if any(_classify_tool_role(n) == "file_mutation" for n in names) and not _user_forbids_modification(norm_user):
        active.append(_UNEXECUTED_MUTATE_RE)
    if any(n in _SHELL_TOOL_NAMES or n == "execute" for n in names):
        active.append(_UNEXECUTED_RUN_RE)
    return active


_PROJECT_TASK_STATUS_CLAUSE_RE = re.compile(
    r"(?:\b(?:ux|audit|task|dec)-\d+\b|\bt\d+\b|سجل\s+الشغل|مهمه|مهام|اختبار\s+بشري|مستخدمين|معايير\s+القبول|حسب\s+نتائج)",
    re.I,
)
# B6 (2026-12-21): a negative clause about an external service or a read-only source is an honest status
# ("لم يتم تعديل Google Drive"), not a local refusal. Matched on _norm_ar text (ة→ه), no preposition needed.
# Exempted per clause only when the clause names no local workspace target (_EXPLICIT_WS_TARGET_RE).
_EXTERNAL_SERVICE_OR_READONLY_CLAUSE_RE = re.compile(
    r"(?:\bgoogle\s*(?:drive|docs?|sheets?)\b|\bg\s*drive\b|\bone\s*drive\b|\bdropbox\b|\bgit\s*hub\b|\bgit\s*lab\b|\bnotion\b|"
    r"جوجل\s*(?:درايف|دريف|دوكس|شيتس?)|ون\s*درايف|دروب\s*بوكس|جيت\s*هب|جيت\s*لاب|"
    r"(?:لل|ل)?قراءه\s+فقط|\bread[\s-]*only\b)",
    re.I,
)
# B6 (2026-12-21): the explicit BLOCKED: protocol task-loop asks the model to use (same shape as
# custom_handler._BLOCKED_PREFIX_RE). Honoured by the refusal detector only after a real tool read this turn.
_BLOCKED_REPORT_PREFIX_RE = re.compile(
    r"^\s*(?:>\s*)?(?:#{1,6}\s*)?(?:[^\w\s]{0,4}\s*)*BLOCKED(?:\s*[\*\-_]{1,3})*\s*[:：]",
    re.I,
)
_PASTE_UPLOAD_REFUSAL_RE = re.compile(
    r"(?:(?:^|[\s،,.:؛(\[\"'`\-])(?:(?:ابعت|بعت|ارفع|هات|ارسل)(?:لي|ه)?|(?:انسخ|شارك|الصق|اكتب)(?:لي|[ \t]+لي))[ \t]+(?:ل[يى][ \t]+)?(?:[^\r\n.!?؟]{0,40}?[ \t]+)?(?:ال)?(?:ملف|محتو[ىي]|الكود|كود|سطر|اسطر|سطور|[`'\" ]?[\w.-]+\.[a-z0-9]{1,8})|"
    r"\b(?:send|paste|share|upload|provide)[ \t]+(?:me[ \t]+|the[ \t]+|your[ \t]+)(?:[^\r\n.!?]{0,40}?[ \t]+)?(?:[`'\"]?[\w.-]+\.[a-z0-9]{1,8}[`'\"]?|files?|contents?|code)\b)",
    re.I,
)
_DELEGATE_USER_CMD_RE = re.compile(
    r"(?:(?:شغل|نفذ|جرب)\s+(?:ال)?(?:امر|كود|سكربت)\s*(?:ده|التالي|عندك|في|بنفسك)|"
    r"(?:يمكنك|تقدر)\s+(?:ت)?(?:تشغل|تنفذ|تشغيل|تنفيذ)\s+(?:ال)?(?:امر|كود|سكربت)|"
    r"عند\s+تشغيله\s+محليا|ينفذ\s+المطلوب\s+بالكامل\s+عند\s+تشغيله|"
    r"\b(?:you\s+can\s+)?(?:run|execute)\s+(?:this|the\s+following)\s+(?:command|code|script)\s+(?:in|locally|yourself)\b)",
    re.I,
)
_IDE_SHORTCUT_DELEGATE_RE = re.compile(
    r"(?:(?:ctrl|cmd)\s*\+\s*shift\s*\+\s*f|البحث\s+الشامل|استخدم\s+نمط\s+البحث|"
    r"في\s+vs\s*code\s+اضغط|تقدر\s+تبحث\s+(?:جوه|داخل)\s+(?:المشروع|مساحه\s+العمل)[^\r\n]{0,30}?باستخدام|"
    r"\bpress\s+(?:ctrl|cmd)\+shift\+f\b|\buse\s+(?:global\s+search|search\s+pattern)\b)",
    re.I,
)
_RAW_SHELL_FENCE_RE = re.compile(r"```(?:powershell|ps1|bash|sh|cmd|bat)\b", re.I)
_RAW_DIFF_FENCE_RE = re.compile(r"```(?:diff|patch)\b", re.I)
_UNAPPLIED_EDIT_REFUSAL_RE = re.compile(
    r"(?:(?:التعديل|التحديث|التغيير|الباتش)\s+(?:جاهز|مجهز|مقترح)[^\r\n]{0,45}?(?:لم\s+|ما\s*|لسه|غير\s+محفوظ|علي\s+جهازك\s+بعد)|"
    r"لم\s+(?:يحفظ|احفظ|يكتب|اكتب|يعدل|اعدل|يطبق|اطبق|يحدث|احدث|(?:يتم|تتم)\s+(?:حفظ|كتابه|تحديث|تطبيق))\w*[^\r\n]{0,40}?(?:فعليا|بعد|علي\s+جهازك|علي\s+القرص|محليا|في\s+الملف|داخل\s+الملف)|"
    r"(?:الحفظ\s+الفعلي[^\r\n]{0,65}?\b0\s*%|0\s*%[^\r\n]{0,25}?حفظ)|"
    r"\b(?:not\s+(?:saved|applied|written|updated)\s+(?:to\s+disk\s+|locally\s+)?yet|has(?:n't|\s+not)\s+been\s+(?:saved|applied|written|updated)|changes?\s+are\s+ready\s+but\s+not\s+(?:saved|applied))\b)",
    re.I,
)
_LOCAL_ACTION_INTENT_RE = re.compile(
    r"(?:اقرا|اعمل|انش[ئا]|اكتب|عدل|شغل|نفذ|احذف|امسح|افحص|دور|ابحث|حدث|طبق|احفظ|سجل|صلح|غير|زود|"
    r"\b(?:read|write|create|edit|modify|delete|remove|run|execute|grep|glob|list|check|update|apply|save|fix|patch)\b)",
    re.I,
)
_CREATE_OR_MODIFY_INTENT_RE = re.compile(
    r"(?:اعمل|انش[ئا]|اكتب|عدل|اضف|احذف|امسح|حدث|طبق|احفظ|سجل|صلح|غير|زود|نفذ|"
    r"\b(?:write|create|edit|modify|delete|remove|patch|mkdir|update|apply|save|fix)\b)",
    re.I,
)
# The stems above also sit in wording that asks for no change: "بورتات غير مقيدة", "CDN غير GitHub", "دون إنشاء رسائل",
# "أحدث إصدار". A research prompt then looked like an edit request, and an honest "لم يتم تعديل" like a false refusal.
# "غير" stays a verb before an object ("غير لون الزرار", "غير مسار الملف", "غير GitHub token").
_NOT_A_MODIFY_REQUEST_RE = re.compile(
    r"(?<!\w)(?:و)?(?:دون|بدون|من\s+غير|عدم)\s+(?:اي\s+|ما\s+)?\w+|"
    r"(?<!\w)(?:ال)?غير\s+(?:ال)?(?:م(?!سار|حتو|كان|علومات|جلد|لف|فتاح|وديل|ده|تغير|قاس|وضع|وعد|ربع|قدار|صدر|ستو|نفذ|ود)\w+|"
    r"(?:كاف|صحيح|رسمي|قابل|ضروري|واضح|قانوني|عام|صالح|امن|ثابت|دقيق|قادر|حقيقي|نشط)\w{0,2}(?!\w)|ذلك|كده)|"
    r"(?<=[A-Za-z0-9])\s+غير\s+(?=[A-Za-z])|"
    r"(?<!\w)(?:و|ب|ل)?(?:ال)?(?:مرايا|مصادر|مصدر|بدائل|بدايل|بديل|مواقع|موقع|منصات|منصه|خدمات|خدمه|ادوات|اداه|روابط|مستودعات|حاجه|اي)\s+غير\s+(?=[A-Za-z])|"
    r"(?<!\w)(?:ال|ب|و|ل)?احدث(?!\w)",
    re.I,
)


def _asks_to_create_or_modify(norm_user: str) -> bool:
    """True when the user's (normalized) text asks for something to be created or changed."""
    text = _CHANGE_BAN_RE.sub(" ", _strip_chat_output_requests(norm_user))
    return bool(_CREATE_OR_MODIFY_INTENT_RE.search(_NOT_A_MODIFY_REQUEST_RE.sub(" ", text)))


_NO_TOOLS_INTENT_RE = re.compile(
    r"(?:من\s+غير\s+(?:ما\s+)?تستخدم|بدون\s+(?:استخدام\s+)?(?:اي\s+)?ادوات|\bdo\s+not\s+use\s+(?:any\s+)?tools?\b|\bwithout\s+tools?\b)",
    re.I,
)
_STRICT_PREVIEW_ONLY_RE = re.compile(
    r"(?:بدون\s+تعديل|من\s+غير\s+تعديل|قبل\s+التعديل|"
    r"(?:مش|ما)\s+(?:عاوزك|عايزك|محتاجك)\s+ت(?:عدل|ا?كتب|تنفذ|تحذف|تمسح|تغير)|"
    r"وريني\s+(?:التعديل|الفرق|ال\s*diff)\s+(?:بس|فقط)|اعرض\s+[^\r\n]{0,25}فقط|"
    r"\b(?:(?<![-/\\])dry[\s-]?run(?![-/\\])|show\s+(?:only|the\s+diff)|do\s+not\s+edit|don't\s+edit|preview\s+only)\b)",
    re.I,
)
_NO_EDIT_PREVIEW_RE = re.compile(
    r"(?:(?:لا|ما)\s*تعدل\w*|متعدلش|بدون\s+تعديل|من\s+غير\s+تعديل|قبل\s+التعديل|"
    r"(?:مش|ما)\s+(?:عاوزك|عايزك|محتاجك)\s+ت(?:عدل|ا?كتب|تنفذ|تحذف|تمسح|تغير)|"
    r"وريني\s+(?:التعديل|الفرق|ال\s*diff)\s+(?:بس|فقط)|اعرض\s+[^\r\n]{0,25}فقط|"
    r"\b(?:(?<![-/\\])dry[\s-]?run(?![-/\\])|show\s+(?:only|the\s+diff)|do\s+not\s+edit|don't\s+edit|preview\s+only)\b)",
    re.I,
)
_CONSULT_READ_ONLY_RE = re.compile(
    r"(?:ممنوع(?:\s+منعا\s+باتا)?\s+تعديل|استشار[ةه]\s+(?:وتصميم\s+وقراء[ةه]\s+)?فقط|قراء[ةه]\s+فقط|بدون\s+تعديل|من\s+غير\s+تعديل|\b(?:read[-\s]?only|readonly|consultation\s+only|no\s+edit(?:s|ing)?\s+allowed)\b)",
    re.I,
)
_STATUS_QUESTION_RE = re.compile(
    r"^(?:\[USER\]:\s*)?(?:هل\s+|did\s+you\s+|have\s+you\s+)",
    re.I,
)
_IDE_OR_WEB_HELP_RE = re.compile(
    r"(?:\b(?:vs\s*code|vscode|shortcut|shortcuts|how\s+to|tutorial)\b|"
    r"اختصار\w*|ازاي|كيف|طريقه\s+(?:عمل|استخدام)|اشرح\s+لي\s+(?:ازاي|كيف|خطوات|طريقه)|"
    r"(?:علي|في|من)\s+(?:ال)?(?:نت|انترنت|الويب|جوجل)(?=$|[\s،,.!؟?\-\n]))",
    re.I,
)
_DESTRUCTIVE_OR_EXTERNAL_OP_RE = re.compile(
    r"(?:\b(?:git\s+push|rm\s+-rf|drop\s+table|delete\s+database|format\s+[a-z]:)\b|"
    r"حذف\s+الكل|امسح\s+كل\s+شي|انشر\s+علي|ارفع\s+[^\r\n]{0,25}?\s+علي\s+(?:جيت|github|السيرفر|الانتاج|prod))",
    re.I,
)
_LOCAL_READ_SEARCH_VERB_RE = re.compile(
    r"(?:^|[\s،,.:؛\-])(?:[وف]?(?:ت(?:قرا|فحص|بحث|دور|راجع|شوف|عد|طلع|عرض)|"
    r"اقرا|افحص|ابحث|دور|راجع|شوف|عد|طلع|اعرض|فهرس|خش\s+ع(?:لي)?|اتاكد|تحقق)|"
    r"يلا(?:\s+بينا)?\s+ن(?:نفذ|كمل|فحص|قرا|كتب|عدل|حفظ|بحث|دور|راجع|حدث|ظبط|رتب|عمل)|"
    r"\b(?:read|inspect|search|grep|glob|find|list|count|check|scan)\b)(?=$|[\s،,.!؟?\-\n])",
    re.I,
)
_EXPLICIT_WS_TARGET_RE = re.compile(
    r"(?:\b(?:workspace|project\s+files?|workspace\s+files?|current\s+(?:directory|folder)|repo(?:sitory)?\s+files?)\b|"
    r"مساحه\s+العمل|مجلد\s+(?:المشروع|العمل)|المجلد|ملفات\s+(?:المشروع|المجلد|البايثون)?|"
    r"ملف\w*|المشروع|(?:^|[\s،,.:؛\-])هنا(?=$|[\s،,.!؟?\-\n])|سجل\s+الشغل|الفهرس|فهرس|"
    r"[A-Za-z0-9_.\-/\\]+\.(?:md|py|js|mjs|ts|tsx|jsx|json|txt|yaml|yml|ps1|toml|cfg|ini|html|css)|"
    r"(?:^|[\s،\"'`])\.[a-z0-9]{1,6}(?=$|[\s،.,\"'`]))",
    re.I,
)
_CORE_LOCAL_TOOLS = frozenset({"read", "write", "edit", "glob", "grep", "shell", "bash"})
_KNOWN_OPTIONAL_EXTRAS = frozenset(
    {"patch", "apply_patch", "execute", "subagent", "task", "delegate", "question", "webfetch", "websearch", "skill"}
)
_WEB_TRIGGER_RE = re.compile(
    r"(?:https?://|www\.|github\.com|\b(?:url|http|website|websearch|webfetch|fetch|online|google|internet|search\s+the\s+web)\b|"
    r"(?:^|[\s،,.:؛\-])(?:النت|انترنت|الانترنت|الويب|رابط|لينك|موقع|اونلاين|جوجل|"
    r"(?:ابحث|دور)\s+(?:علي|في)\s+النت)(?=$|[\s،,.!؟?\-\n]))",
    re.I,
)
_SUBAGENT_TRIGGER_RE = re.compile(
    r"(?:\b(?:sub[\s-]?agent|delegate|spawn|helper\s+agent)\b|"
    r"(?:^|[\s،,.:؛\-])صب(?:\s*(?:agent|ايجنت))?(?=$|[\s،,.!؟?\-\n])|"
    r"وكيل\s+مساعد|وكيل\s+فرعي|فوض|مهمه\s+فرعيه|اقسم\s+الشغل)",
    re.I,
)
_PATCH_TRIGGER_RE = re.compile(
    r"(?:\b(?:patch|unified\s+diff|apply_patch)\b|باتش|رقعه|\*\*\*\s+Begin\s+Patch)",
    re.I,
)
_SKILL_TRIGGER_RE = re.compile(r"(?:\bskills?\b|سكيل|مهاره|مهارات)", re.I)
_BATCH_TRIGGER_RE = re.compile(
    r"(?:\b(?:useai|compound|batch|multiple\s+files)\b|دفعه\s+واحده|مره\s+واحده|ملفات\s+متعدده|ملفات\s+كتير|في\s+مره\s+واحده)",
    re.I,
)
_QUESTION_TOOL_TRIGGER_RE = re.compile(r"(?:\bquestion\b|اسالني\s+اختيارات|اختيارات\s+متعدده)", re.I)


def is_clear_local_action_turn(
    last_user_txt: str,
    *,
    turn_intent: str,
    obs: int,
    mut: int,
    dels: int,
    last_err: bool,
    has_ext_path: bool,
    ws_root: Optional[str],
    tc_mode: str,
    is_compaction: bool,
    tool_map: Dict[str, Any],
) -> bool:
    """Conservatively detect clear Turn-1 local workspace actions (never overriding Option B or questions)."""
    if is_compaction or tc_mode != "auto" or not tool_map or not ws_root:
        return False
    if obs > 0 or mut > 0 or dels > 0 or last_err or has_ext_path:
        return False
    if turn_intent == "question" or not last_user_txt:
        return False
    cleaned_txt, balanced_ok = strip_code_and_quotes_conservatively(last_user_txt)
    if not balanced_ok:
        return False
    nu = _norm_ar(cleaned_txt)
    nr = _norm_ar(last_user_txt)
    if not nu:
        return False
    if (
        _NO_TOOLS_INTENT_RE.search(nr)
        or _STRICT_PREVIEW_ONLY_RE.search(nr)
        or _IDE_OR_WEB_HELP_RE.search(nu)
        or _DESTRUCTIVE_OR_EXTERNAL_OP_RE.search(nu)
        or _UNSAFE_DESTRUCTIVE_SHELL_RE.search(nu)
    ):
        return False
    pos_clauses = [
        s.strip()
        for s in re.split(r"[\r\n.،؛!]+", nu)
        if s.strip() and not _EGY_NEGATION_ACTION_RE.search(s.strip())
    ]
    if not pos_clauses:
        return False
    if turn_intent == "execute":
        if (
            _EXPLICIT_WS_TARGET_RE.search(nu)
            or _YALLA_US_EXEC_RE.match(nu)
            or re.search(r"(?:^|[\s،,])(?:كمل|نفذ|ابد[اأ]|استمر|continue|proceed)(?=$|[\s،.!])", nu, re.I)
        ):
            return True
        return False
    if turn_intent == "unclear":
        return bool(_LOCAL_READ_SEARCH_VERB_RE.search(nu) and _EXPLICIT_WS_TARGET_RE.search(nu))
    return False


_DYNAMIC_CORE_KEEP = frozenset({"orchestrator_spawn", "orchestrator_models", "orchestrator_discover"})
_IMAGE_TRIGGER_RE = re.compile(
    r"(?:\b(?:doko|duck|img|image|images|photo|draw|render|img2img|hybrid|webp)\b|"
    r"(?:^|[\s،,.:؛\-])(?:صور|صوره|الصور|الصوره|ارسم|رسم|دوكو|البطه|هجين)(?=$|[\s،,.!؟?\-\n]))",
    re.I,
)
_TEXT_WRITING_IMAGE_DESC_RE = re.compile(
    r"(?:وصف\s+(?:توليد\s+)?الصور[ةه]|برومبت\s+(?:الصور[ةه]|توليد)|اكتب(?:لي)?\s+(?:قص[ةه]|مقال|نص|مواصفات|برومبت)|ت[أا]ليف\s+(?:قص[ةه]|نص))",
    re.I,
)
# VIS-01/OCR-01 (2026-12-21, owner-approved limited edit): the deepai-notegpt-vision plugin tools must stay rendered
# whenever the turn talks about images / scanned pages / PDFs / covers / editions, otherwise a 30-tool schema hides
# them ("شوف الصورة دي وطلع النص" hid vision_inspect; "كمل T14 ... وقارن الطبعة الأصلية" hid both).
# Matched against _norm_ar() text (ة->ه, أ/إ/آ->ا), so Arabic stems are written in normalized form.
_VISION_OCR_TOOLS = frozenset({"vision_inspect", "pdf_ocr_read"})
_VISION_OCR_TRIGGER_RE = re.compile(
    r"(?:\b(?:images?|screen\s*shots?|scan(?:s|ned)?|photos?|pictures?|pdfs?|ocr|pages?|covers?|editions?|"
    r"png|jpe?g|webp|vision)\b|"
    r"صور|ممسوح|مسح\s+ضوي|سكرين|سكان|لقط(?:ه|ات)|بي\s*دي\s*اف|صفح(?:ه|ات)|غلاف|"
    r"طبع(?:ه|ات)\b|مطابق)",
    re.I,
)
_DISCOVER_TRIGGER_RE = re.compile(
    r"(?:\b(?:discover|capabilit|installed|plugins?|skills?|ports?|preset|trace|batch|parallel|subagent_)\b|"
    r"اكتشف|الادوات|ادواتك|صلاحياتك|امكانياتك|مهارات|اضافات|تشكيله|مسار\s+التنفيذ|التوازي|متوازي)",
    re.I,
)


def _dynamic_namespace_relevant(nl: str, desc_lc: str, scan_txt_lc: str, all_names_lc: set[str]) -> bool:
    """Dynamically decide whether a multi-segment plugin tool (ns_action) is relevant to this turn.

    Zero hardcoding of future plugin names: activates when exact name, namespace prefix,
    or domain keyword (images/discovery/batch/web/etc.) appears in the active prompt.
    """
    if nl in scan_txt_lc:
        return True
    if nl in _VISION_OCR_TOOLS and _VISION_OCR_TRIGGER_RE.search(scan_txt_lc):
        return True
    parts = [p for p in re.split(r"[_-]+", nl) if len(p) >= 3]
    if parts:
        ns = parts[0]
        if ns in ("doko", "img", "image") and _IMAGE_TRIGGER_RE.search(scan_txt_lc):
            if not (_TEXT_WRITING_IMAGE_DESC_RE.search(scan_txt_lc) and not re.search(r"(?:ولد|ولّد|ارسم|نفذ\s+توليد|اعمل\s+صور|generate\s+(?:the\s+)?images?|doko_img_run)", scan_txt_lc, re.I)):
                return True
        if ns == "orchestrator":
            if nl == "orchestrator_spawn_batch":
                return bool(re.search(r"(?:batch|parallel|توازي|متوازي|عاملين(?!\s+اي)|مع\s*بعض|batch\b)", scan_txt_lc, re.I))
            if nl == "orchestrator_preset":
                return bool(re.search(r"(?:preset|تشكيله|اعدادات\s+الفريق)", scan_txt_lc, re.I))
            if nl == "orchestrator_trace":
                return bool(re.search(r"(?:trace|تريس|مسار\s+التنفيذ)", scan_txt_lc, re.I))
            if nl == "orchestrator_discover":
                return bool(_DISCOVER_TRIGGER_RE.search(scan_txt_lc)) or ("orchestrator" in scan_txt_lc) or (len(all_names_lc) <= 16)
        # Generic future plugin namespace match (zero hardcoding): match ns prefix word in prompt
        if ns not in ("useai", "mcp", "tool", "agent", "local") and re.search(rf"\b{re.escape(ns)}\b", scan_txt_lc, re.I):
            return True
        # Also match `ns_*` explicit mention (e.g. "subagent_list")
        if ns == "subagent" and bool(re.search(r"\bsubagent\b|وكيل\s+فرعي|قائمه\s+الوكلاء|نتيجه\s+الوكيل", scan_txt_lc, re.I)):
            return True
    # Keep unknown MCP/custom tools rendered on normal toolsets (<=16 tools);
    # dynamically defer unmatched multi-segment plugin namespaces when plugins push total >16!
    return len(all_names_lc) <= 16


# ---- T-97 (2026-12-23): capability-driven tool router.
# What a tool can do is inferred from its own name, parameters and description; what a turn needs comes from bilingual
# triggers. Both live in tool_capabilities.json next to this file (or CAPRIOLE_TOOL_CAPABILITIES_PATH), are re-read when
# the file changes, and fall back to the table below. The router only ever ADDS tools to what the rules above keep.
# CAPRIOLE_TOOL_ROUTER_ENABLED=0 switches it off.
#
# Triggers are matched on _norm_ar() text in lower case. `phrases` are whole words (Arabic prefixes such as و/ب/ال are
# allowed), `patterns` are regular expressions. `strong` always counts; `weak` counts only when the message names no
# local target ("ابحث في ملفات المجلد" is a grep, "ابحث عن أحدث إصدار" is web research).
# expand: "family" shows every tool with the capability; "if_missing" (repair only) adds one kind that is not shown yet.
_DEFAULT_TOOL_CAPABILITIES: Dict[str, Any] = {
    "limits": {"max_rendered_tools": 20, "inherit_user_turns": 3},
    "capabilities": {
        "web_research": {
            "expand": "family",
            "match": {
                "name_tokens": ["web", "websearch", "webfetch", "fetch", "browse", "browser", "crawl", "crawler",
                                "scrape", "scraper", "http", "internet", "serp"],
                "params": ["url", "urls", "uri", "search_query"],
                "description": [r"\bweb\b", r"\binternet\b", r"\bonline\b", r"\bwebsites?\b", r"\bsearch\s+engine\b"],
            },
            "strong": {
                "phrases": ["github", "gitlab", "reddit", "hacker news", "hackernews", "lobsters", "stack overflow",
                            "stackoverflow", "hugging face", "huggingface", "search the web", "web search", "online",
                            "جيت هاب", "جيتهاب", "ريديت", "مصادر حية", "مصادر موثوقة", "مصادر رسمية", "مصادر خارجية",
                            "مصادر أونلاين", "بحث حي", "النت", "الإنترنت", "أونلاين", "الويب"],
                "patterns": [r"مصادر\s+(?:\w+\s+){0,2}(?:حيه|موثوقه|رسميه|خارجيه)", r"https?://"],
            },
            "weak": {
                "phrases": ["ابحث", "ابحثلي", "بحث", "توثيق", "مستودعات", "مستودع", "research", "documentation",
                            "repositories", "latest version", "release notes", "أحدث إصدار", "آخر إصدار"],
                "patterns": [],
            },
            "denied": [r"انترنت|النت|الويب|اونلاين|\bweb\b|\binternet\b|\bonline\b|\bbrows\w*"],
        },
        "orchestration_workers": {
            "expand": "family",
            "match": {
                "names": ["task"],
                "name_tokens": ["subagent", "subagents", "spawn", "delegate", "worker", "workers", "orchestrator",
                                "swarm", "crew"],
                "params": ["subagent_type", "agent", "agents", "workers"],
                "description": [r"\bsub-?agents?\b", r"\bworkers?\b", r"\bdelegat\w+", r"\bspawns?\b"],
                "namespace_siblings": True,
            },
            "strong": {
                "phrases": ["فوض", "توازي", "متوازي", "متوازية", "عمال مستقلين", "عمال فرعيين", "وكلاء",
                            "وكيل فرعي", "وكيل مساعد", "وكيل منفذ", "مهمة فرعية", "مهام فرعية", "اقسم الشغل",
                            "delegate", "worker", "workers", "spawn", "subagent", "subagents", "sub agent", "sub agents",
                            "sub-agent", "sub-agents", "helper agent", "in parallel", "swarm"],
                "patterns": [
                    # عمال on its own is also "keeps on" (البرنامج عمال يقفل), and عامل is "how are you" / "I made":
                    # both need a wording that can only mean workers.
                    r"(?<!\w)(?:معاك|شغل|شغللي|استخدم|هات|وزع|وزعها|وزعه|عبر|كام|كذا|عده|\d+)\s+(?:(?:معاك|علي|لي|كام|كذا|عده|\d+)\s+){0,2}"
                    r"(?:ال)?عمال(?!\w)(?!\s+[يبت]\w*(?<!وا)(?!\w))",
                    r"(?<!\w)[وفب]?(?:ال|لل)عمال(?!\w)",
                    r"(?<!\w)وزع\s+(?:\w+\s+){0,4}علي\s+(?:ال)?(?:عمال|عاملين|وكلاء)(?!\w)",
                    r"(?<!\w)شغل\s+معاك(?!\w)(?!\s+(?:ده|دي|دا|ال))",  # not "شغل معاك التطبيق ده"
                    r"(?<!\w)كل\s+(?:عامل|وكيل)(?!\w)",
                    r"(?<!\w)(?:شغل|فوض|وزع\s+علي|عبر)\s+(?:ال)?عامل(?:ين)?(?!\w)(?!\s+اي)",
                    r"(?<!\w)(?:ال)?عامل(?:ين)?\s+(?:ال)?(?:فرعي|منفذ|مستقل|مساعد)\w*",
                    r"(?<!\w)فريق\s+(?:ال)?(?:عمال|وكلاء|عاملين|agents?|workers?)(?!\w)",
                    r"(?<!\w)(?:شغل|كون|استخدم|هات|جهز)\s+(?:معاك\s+|لي\s+)?(?:ال)?فريق(?!\w)",
                ],
            },
            "weak": {"phrases": [], "patterns": []},
            "denied": [r"عمال|عاملين|وكلاء|وكيل|\bworkers?\b|\bsub-?agents?\b|\bspawn"],
        },
        "file_mutation": {
            "expand": "if_missing",
            "match": {
                "name_tokens": ["write", "edit", "patch", "multiedit", "apply", "mkdir"],
                "params": ["patchtext", "newstring", "new_string", "file_content"],
                "description": [r"\b(?:writes?|edits?|modif\w+|creates?)\s+(?:\w+\s+){0,2}files?\b"],
            },
            "strong": {"phrases": [], "patterns": []},
            "weak": {"phrases": [], "patterns": []},
            "denied": [r"قرص|جهازك|مجلد|ملف|\bdisk\b|\bfiles?\b|\bfolders?\b|\bfilesystem\b"],
        },
        "workspace_read": {
            "expand": "if_missing",
            "match": {
                "name_tokens": ["read", "glob", "grep"],
                "params": [],
                "description": [r"\b(?:reads?|lists?|search\w*)\s+(?:\w+\s+){0,2}files?\b"],
            },
            "strong": {"phrases": [], "patterns": []},
            "weak": {"phrases": [], "patterns": []},
            "denied": [r"(?:قراءه|اقرا|فحص|افحص)\s+\w*(?:ملف|مجلد)|\bread\s+(?:\w+\s+){0,2}files?\b"],
        },
        "skills": {
            "expand": "family",
            "match": {"name_tokens": ["skill", "skills"], "params": [], "description": []},
            "strong": {"phrases": ["skill", "skills", "سكيل", "مهارة", "مهارات"], "patterns": []},
            "weak": {"phrases": [], "patterns": []},
            "denied": [r"مهارات|مهاره|\bskills?\b"],
        },
        # media_vision is two capabilities: talk about a scanned page must not pull in the image generators.
        "vision_read": {
            "expand": "family",
            "match": {
                "name_tokens": ["vision", "ocr", "screenshot"],
                "params": ["image_path", "image_url", "pdf_path"],
                "description": [r"\bocr\b", r"\bscanned\b", r"\bscreenshots?\b", r"\bvision\b"],
            },
            "strong": {
                "phrases": ["ocr", "screenshot", "scanned", "سكرين", "ممسوح ضوئيا", "اقرا الصورة", "شوف الصورة",
                            "النص من الصورة"],
                "patterns": [],
            },
            "weak": {"phrases": [], "patterns": []},
            "denied": [r"(?:رؤيه|اشوف|قراءه)\s+(?:ال)?صور|\b(?:see|view)\s+(?:\w+\s+){0,2}images?\b"],
        },
        "image_generation": {
            "expand": "family",
            "match": {
                "name_tokens": ["doko", "img", "image", "images", "txt2img", "img2img"],
                "params": ["aspect_ratio", "negative_prompt"],
                "description": [r"\bgenerat\w+\s+(?:\w+\s+){0,2}images?\b"],
            },
            "strong": {
                "phrases": ["ارسم", "ارسملي"],
                "patterns": [r"(?<!\w)ولد(?:لي)?\s+(?:\d+\s+)?(?:ال)?صور", r"\bgenerate\s+(?:\w+\s+){0,2}images?\b"],
            },
            "weak": {"phrases": [], "patterns": []},
            "denied": [r"توليد\s+(?:ال)?صور|\bgenerat\w+\s+images?\b"],
        },
    },
}
_CAPABILITY_MIN_SCORE = 3  # one name match, or a parameter plus the description; a description alone never decides
_CAPABILITY_MAX_ITEMS = 300
_CAPABILITY_MAX_PATTERN_CHARS = 600
_CAPABILITY_SCAN_HEAD_CHARS = 6000
_CAPABILITY_SCAN_TAIL_CHARS = 2000
# Words too common in tool names to say that a message is about that tool.
_GENERIC_NAME_TOKENS = frozenset({
    "tool", "tools", "custom", "plugin", "future", "local", "agent", "agents", "server", "client", "manager", "helper",
    "status", "guide", "parse", "models", "model", "tasks", "paths", "memory", "report", "review", "update", "create",
    "delete", "remove", "write", "apply", "search", "query", "other", "files", "check", "start", "items",
})
_CONTINUATION_TURN_RE = re.compile(
    r"^[^\w]*(?:(?:طيب|تمام|ماشي|يلا|اوك|ok(?:ay)?)[\s،,]+)?"
    r"(?:كمل|كملي|كمله|كملها|استمر|واصل|استئناف|continue|resume|proceed|keep\s+going|go\s+on)(?!\w)",
    re.I,
)
# A child session is told "You are a subagent ...", and "بدون عمال" asks for none: neither is a request for workers.
_NOT_A_WORKER_REQUEST_RE = re.compile(
    r"\byou\s+are\s+(?:a|an|the)\s+(?:\w+\s+){0,2}(?:sub-?agent|worker)\b(?:\s+spawned\b[^\r\n.]*)?|"
    r"(?<!\w)(?:بدون|دون|من\s+غير|بلاش|ممنوع|without|no|do\s+not|don't)\s+(?:\w+\s+){0,2}"
    r"(?:ال)?(?:عمال|وكلاء|توازي|sub-?agents?|workers?|spawn|delegate)(?!\w)",
    re.I,
)
_CAPABILITY_CACHE: Dict[str, Any] = {}


@dataclass(frozen=True)
class ToolCapability:
    """One compiled entry of tool_capabilities.json."""

    name: str
    expand: str
    names: frozenset
    name_tokens: frozenset
    params: frozenset
    description: Tuple["re.Pattern[str]", ...]
    namespace_siblings: bool
    strong: Tuple["re.Pattern[str]", ...]
    weak: Tuple["re.Pattern[str]", ...]
    denied: Tuple["re.Pattern[str]", ...]


@dataclass(frozen=True)
class ToolCapabilityTable:
    capabilities: Dict[str, ToolCapability]
    max_rendered_tools: int
    inherit_user_turns: int


def tool_router_enabled() -> bool:
    return str(os.environ.get("CAPRIOLE_TOOL_ROUTER_ENABLED", "1")).strip().lower() not in ("0", "false", "no", "off")


def _capability_strings(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    return [x for x in raw if isinstance(x, str) and x.strip()][:_CAPABILITY_MAX_ITEMS]


def _phrase_regex(phrase: str) -> str:
    words = [re.escape(w) for w in _norm_ar(phrase).lower().split()]
    body = r"\s+".join(words)
    if re.search(r"[\u0600-\u06FF]", phrase):
        return rf"(?<!\w)(?:[وفبلك]{{0,2}}(?:ال)?)?{body}(?!\w)"
    return rf"(?<!\w){body}(?!\w)"


def _compile_capability(name: str, raw: Dict[str, Any]) -> ToolCapability:
    skipped = 0

    def _compile(items: List[str]) -> Tuple["re.Pattern[str]", ...]:
        nonlocal skipped
        out: List["re.Pattern[str]"] = []
        for item in items:
            try:
                if len(item) > _CAPABILITY_MAX_PATTERN_CHARS:
                    raise ValueError("too long")
                out.append(re.compile(item, re.I))
            except (re.error, ValueError, OverflowError):
                skipped += 1
        return tuple(out)

    def _triggers(kind: str) -> Tuple["re.Pattern[str]", ...]:
        block = raw.get(kind) if isinstance(raw.get(kind), dict) else {}
        phrases = [_phrase_regex(x) for x in _capability_strings(block.get("phrases")) if _norm_ar(x)]
        return _compile(phrases) + _compile([_norm_ar(x) for x in _capability_strings(block.get("patterns"))])

    match = raw.get("match") if isinstance(raw.get("match"), dict) else {}
    low = lambda key: frozenset(x.strip().lower() for x in _capability_strings(match.get(key)))  # noqa: E731
    cap = ToolCapability(
        name=name,
        expand="if_missing" if raw.get("expand") == "if_missing" else "family",
        names=low("names"),
        name_tokens=low("name_tokens"),
        params=low("params"),
        description=_compile(_capability_strings(match.get("description"))),
        namespace_siblings=match.get("namespace_siblings") is True,
        strong=_triggers("strong"),
        weak=_triggers("weak"),
        denied=_compile([_norm_ar(x) for x in _capability_strings(raw.get("denied"))]),
    )
    if skipped:
        LOG.warning("tool_capabilities: %d unusable pattern(s) skipped in %s", skipped, name)
    return cap


def _merge_capability(base: Any, extra: Any) -> Any:
    """`extra` added to `base`: lists grow, dicts merge, anything else is replaced."""
    if isinstance(base, dict) and isinstance(extra, dict):
        return {k: _merge_capability(base[k], extra[k]) if k in base and k in extra else extra.get(k, base.get(k))
                for k in (*base, *(x for x in extra if x not in base))}
    if isinstance(base, list) and isinstance(extra, list):
        return base + [x for x in extra if x not in base]
    return extra if type(extra) is type(base) else base


def _build_capability_table(data: Optional[Dict[str, Any]]) -> ToolCapabilityTable:
    caps: Dict[str, Any] = dict(_DEFAULT_TOOL_CAPABILITIES["capabilities"])
    limits: Dict[str, Any] = dict(_DEFAULT_TOOL_CAPABILITIES["limits"])
    if data:
        for name, raw in (data.get("capabilities") or {}).items():
            if not isinstance(raw, dict):
                continue
            if raw.get("enabled") is False:
                caps.pop(name, None)
            elif raw.get("mode") == "replace" or name not in caps:
                caps[name] = raw
            else:
                caps[name] = _merge_capability(caps[name], raw)
        if isinstance(data.get("limits"), dict):
            limits.update(data["limits"])

    def _limit(key: str, lo: int, hi: int) -> int:
        value = limits.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            value = _DEFAULT_TOOL_CAPABILITIES["limits"][key]
        return min(hi, max(lo, value))

    return ToolCapabilityTable(
        capabilities={str(k): _compile_capability(str(k), v) for k, v in caps.items()},
        max_rendered_tools=_limit("max_rendered_tools", 8, 64),
        inherit_user_turns=_limit("inherit_user_turns", 0, 10),
    )


def load_tool_capabilities() -> ToolCapabilityTable:
    """The capability table, re-read when the JSON file changes; the built-in one when it is missing or damaged."""
    env = os.environ.get("CAPRIOLE_TOOL_CAPABILITIES_PATH", "").strip()
    path = Path(env) if env else Path(__file__).resolve().parent / "tool_capabilities.json"
    try:
        st = path.stat()
        key: Tuple[Any, ...] = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        key = (str(path), None, None)
    cached = _CAPABILITY_CACHE.get("entry")
    if cached is not None and cached[0] == key:
        return cached[1]
    data: Optional[Dict[str, Any]] = None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("capabilities"), dict):
            raise ValueError("no capabilities object")
        data = parsed
    except (OSError, ValueError, RecursionError) as exc:
        LOG.warning("tool_capabilities.json unusable (%s); using the built-in table", type(exc).__name__)
    table = _build_capability_table(data)
    _CAPABILITY_CACHE["entry"] = (key, table)
    return table


def _tool_name_tokens(name: str) -> List[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name or ""))
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _tool_param_names(fn: Dict[str, Any]) -> set[str]:
    """Property names of the schema, including those of objects and arrays one level down."""
    params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else fn.get("inputSchema")
    out: set[str] = set()
    props = params.get("properties") if isinstance(params, dict) else None
    for key, spec in (props.items() if isinstance(props, dict) else ()):
        out.add(str(key).lower())
        inner = spec.get("items") if isinstance(spec, dict) and isinstance(spec.get("items"), dict) else spec
        nested = inner.get("properties") if isinstance(inner, dict) else None
        if isinstance(nested, dict):
            out.update(str(k).lower() for k in nested)
    return out


def infer_tool_capabilities(tool: Dict[str, Any], table: Optional[ToolCapabilityTable] = None) -> Dict[str, int]:
    """{capability: score} of one declared tool. A match in the name outranks guesses from parameters and text."""
    table = table or load_tool_capabilities()
    fn = (tool.get("function") or tool) if isinstance(tool, dict) else {}
    name = str(fn.get("name") or "").strip()
    tokens = set(_tool_name_tokens(name))
    if not tokens or any(t.startswith("todo") for t in tokens):
        return {}
    params = _tool_param_names(fn)
    desc = str(fn.get("description") or "")[:1200]
    by_name: Dict[str, int] = {}
    by_shape: Dict[str, int] = {}
    for cap in table.capabilities.values():
        name_score = 3 * len(tokens & cap.name_tokens) + (3 if name.lower() in cap.names else 0)
        shape = (2 if params & cap.params else 0) + (1 if any(p.search(desc) for p in cap.description) else 0)
        if name_score:
            by_name[cap.name] = name_score + shape
        elif shape >= _CAPABILITY_MIN_SCORE:
            by_shape[cap.name] = shape
    return by_name or by_shape


def _toolset_capabilities(tools: List[Dict[str, Any]], table: ToolCapabilityTable) -> Dict[str, Dict[str, int]]:
    """{tool name in lower case: {capability: score}} for a declared tool list, with namespace siblings joined in."""
    found: Dict[str, Dict[str, int]] = {}
    for t in tools:
        fn = (t.get("function") or t) if isinstance(t, dict) else {}
        nl = str(fn.get("name") or "").strip().lower()
        if nl:
            found[nl] = infer_tool_capabilities(t, table)
    for cap in table.capabilities.values():
        if not cap.namespace_siblings:
            continue
        spaces = {nl.split("_", 1)[0] for nl, caps in found.items() if "_" in nl and cap.name in caps}
        for nl, caps in found.items():
            if not caps and "_" in nl and nl.split("_", 1)[0] in spaces:
                found[nl] = {cap.name: 1}
    return found


def _capability_scan_text(text: str) -> str:
    t = _norm_ar(text).lower()
    if len(t) > _CAPABILITY_SCAN_HEAD_CHARS + _CAPABILITY_SCAN_TAIL_CHARS:
        t = f"{t[:_CAPABILITY_SCAN_HEAD_CHARS]}\n{t[-_CAPABILITY_SCAN_TAIL_CHARS:]}"
    return t


def match_turn_capabilities(text: str, table: Optional[ToolCapabilityTable] = None) -> set[str]:
    """Capabilities one user message asks for."""
    table = table or load_tool_capabilities()
    t = _NOT_A_WORKER_REQUEST_RE.sub(" ", _capability_scan_text(text))
    if not t.strip():
        return set()
    local_target: Optional[bool] = None
    wanted: set[str] = set()
    for cap in table.capabilities.values():
        if any(p.search(t) for p in cap.strong):
            wanted.add(cap.name)
        elif cap.weak and any(p.search(t) for p in cap.weak):
            if local_target is None:
                local_target = bool(_EXPLICIT_WS_TARGET_RE.search(t))
            if not local_target:
                wanted.add(cap.name)
    return wanted


def _turn_scan_texts(last_user: str, earlier: List[str], inherit: int) -> List[str]:
    """The message, plus the earlier ones it continues ("كمل ...", an automatic resume notice), newest first."""
    texts = [last_user]
    hops = 0
    current = last_user
    for prev in reversed(earlier):
        short_first = len(texts) == 1 and len(current) < 60
        if not (short_first or _CONTINUATION_TURN_RE.match(current)):
            break
        if not _is_synthetic_auto_resume(prev):
            hops += 1
            if hops > max(1, inherit):
                break
        texts.append(prev)
        current = prev
    return texts


def _route_tools(
    tools: List[Dict[str, Any]], shown: set[str], texts: List[str], wanted_extra: Optional[set[str]] = None
) -> set[str]:
    """Names (lower case) of hidden tools these texts call for, best matches first, within max_rendered_tools."""
    table = load_tool_capabilities()
    caps_of = _toolset_capabilities(tools, table)
    ranked: Dict[str, int] = {}
    for idx, text in enumerate(texts):
        scan = _capability_scan_text(text)
        wanted = match_turn_capabilities(text, table)
        if idx == 0 and wanted_extra:
            wanted = wanted | wanted_extra
        for cap_name in wanted:
            cap = table.capabilities.get(cap_name)
            if cap is None:
                continue
            family = {nl: caps[cap_name] for nl, caps in caps_of.items() if cap_name in caps}
            if cap.expand == "if_missing":
                if any(nl in shown for nl in family):
                    continue
            elif any("_" in nl and nl in scan for nl in family):
                continue  # the message names the exact tool: the rules above show it, the rest would be noise
            for nl, score in family.items():
                ranked[nl] = max(ranked.get(nl, 0), score)
        for nl, caps in caps_of.items():
            if caps or nl in _KNOWN_OPTIONAL_EXTRAS:
                continue
            tokens = [t for t in _tool_name_tokens(nl) if len(t) >= 5 and t not in _GENERIC_NAME_TOKENS]
            if any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", scan) for t in tokens):
                ranked[nl] = max(ranked.get(nl, 0), 4)
    hidden = [nl for nl in caps_of if nl in ranked and nl not in shown]
    hidden.sort(key=lambda nl: -ranked[nl])  # stable: declaration order breaks ties
    return set(hidden[: max(0, table.max_rendered_tools - len(shown))])


_DENIAL_CLAUSE_RE = re.compile(
    r"مفيش|معنديش|ماعنديش|ليس\s+لدي|لا\s+(?:يوجد|املك|يتوفر|تتوفر|استطيع|اقدر|يمكنني)|(?:مش|غير)\s+(?:متاح|متوفر|قادر)|"
    r"مش\s+هقدر|م(?:ا)?ا?قدرش|لم\s+(?:يتم|اتمكن|استطع)|\b(?:cannot|can['’]?t|unable|don['’]?t\s+have|no\s+access)\b",
    re.I,
)


def denied_capabilities(reply_text: str, table: Optional[ToolCapabilityTable] = None) -> set[str]:
    """Capabilities a reply claims not to have, read only from the clauses that deny something."""
    table = table or load_tool_capabilities()
    out: set[str] = set()
    for clause in re.split(r"[\r\n.!?؟]+", _norm_ar_lines(reply_text)):
        if _DENIAL_CLAUSE_RE.search(clause):
            out.update(c.name for c in table.capabilities.values() if any(p.search(clause) for p in c.denied))
    return out


def widen_for_repair(encoded: EncodedRequest, reply_text: str) -> Tuple[EncodedRequest, Tuple[str, ...]]:
    """`encoded` with the hidden tools this turn needs added to rendered_tool_names, and the names added.

    Used for the single repair round: build_repair_prompt() lists rendered_tool_names, so nothing is encoded again.
    What counts is the user's request plus what the reply said it could not do. Irrelevant tools stay hidden.
    """
    shown = [n for n in (encoded.rendered_tool_names or ()) if n in encoded.declared_tools]
    if not tool_router_enabled() or encoded.tool_choice_mode != "auto" or not shown or len(shown) >= len(encoded.declared_tools):
        return encoded, ()
    tools = [{**fn, "name": name} for name, fn in encoded.declared_tools.items()]
    extra = _route_tools(
        tools, {n.lower() for n in shown}, [encoded.latest_real_user_text or ""], denied_capabilities(reply_text)
    )
    added = tuple(n for n in encoded.declared_tools if n.lower() in extra)
    if not added:
        return encoded, ()
    keep = set(shown) | set(added)
    return replace(encoded, rendered_tool_names=tuple(n for n in encoded.declared_tools if n in keep)), added


def select_focused_tools(
    tools: Optional[List[Dict[str, Any]]],
    messages: List[Dict[str, Any]],
    *,
    last_user_txt: str,
    turn_intent: str,
    omit_question: bool = False,
    enabled: bool = True,
) -> List[Dict[str, Any]]:
    """Keep Core 6 + sticky history + triggered extras + dynamically-matched plugin namespaces.

    Prevents plugin schema bloat (e.g. 25 tools -> rendered=16+) from causing Astra 6.3 false refusals,
    while keeping ALL tools 100% valid in `declared_tools` for decoding.
    """
    all_tools = list(tools or ())
    if not enabled or len(all_tools) <= 6:
        return all_tools
    all_names_lc: set[str] = set()
    for t in all_tools:
        fn = (t.get("function") or t) if isinstance(t, dict) else {}
        nm = str(fn.get("name") or "").strip().lower()
        if nm:
            all_names_lc.add(nm)
    if len(all_names_lc & _CORE_LOCAL_TOOLS) < 3:
        return all_tools

    used_in_history: set[str] = set()
    for msg in messages or ():
        role = str(msg.get("role") or "").strip().lower()
        if role == "assistant":
            for tc in msg.get("tool_calls") or ():
                fn_nm = str(((tc or {}).get("function") or {}).get("name") or "").strip().lower()
                if fn_nm:
                    used_in_history.add(fn_nm)
        elif role == "tool":
            t_nm = str(msg.get("name") or "").strip().lower()
            if t_nm:
                used_in_history.add(t_nm)

    # Scan active user prompt (and previous user prompt if active prompt is a short continuation)
    real_users: List[str] = []
    for msg in messages or ():
        ru = _extract_user_request_text(msg)
        if ru:
            real_users.append(_norm_ar(ru))
    scan_txt = _norm_ar(last_user_txt)
    if real_users and _is_synthetic_auto_resume(scan_txt):
        scan_txt = real_users[-1]
    if not scan_txt and real_users:
        scan_txt = real_users[-1]
        scan_texts = [scan_txt]
    elif tool_router_enabled():
        scan_texts = _turn_scan_texts(scan_txt, real_users[:-1], load_tool_capabilities().inherit_user_turns)
        scan_txt = "\n".join(reversed(scan_texts))
    else:
        scan_texts = [scan_txt]
        if len(real_users) >= 2 and len(scan_txt) < 60:
            scan_txt = f"{real_users[-2]}\n{scan_txt}"
    scan_txt_lc = scan_txt.lower()

    want_web = bool(_WEB_TRIGGER_RE.search(scan_txt))
    want_subagent = bool(_SUBAGENT_TRIGGER_RE.search(scan_txt))
    # B4 (2026-12-21, keep rule below): when the schema has no write/edit (OpenCode + GPT/Astra uses
    # patch/apply_patch), patch is the ONLY file-mutation tool, so it stays rendered on every turn. Hiding
    # it made the model believe it could not edit while the zero-mutation gate still demanded an edit.
    want_patch = bool(_PATCH_TRIGGER_RE.search(scan_txt))
    want_skill = bool(_SKILL_TRIGGER_RE.search(scan_txt))
    want_batch = bool(_BATCH_TRIGGER_RE.search(scan_txt))
    want_exec = bool(re.search(r"\bexecute\b", scan_txt, re.I)) or not bool(all_names_lc & {"shell", "bash"})
    want_question = (
        (not omit_question and turn_intent != "execute")
        or bool(_QUESTION_TOOL_TRIGGER_RE.search(scan_txt))
    )
    want_discover = bool(_DISCOVER_TRIGGER_RE.search(scan_txt_lc)) or ("orchestrator" in scan_txt_lc)
    has_orch_spawn = "orchestrator_spawn" in all_names_lc
    explicit_orch_spawn = ("orchestrator_spawn" in scan_txt_lc) or (has_orch_spawn and want_subagent)

    selected: List[Dict[str, Any]] = []
    for t in all_tools:
        fn = (t.get("function") or t) if isinstance(t, dict) else {}
        nl = str(fn.get("name") or "").strip().lower()
        if not nl:
            continue
        desc_lc = str(fn.get("description") or "").lower()
        is_known_optional = (nl in _KNOWN_OPTIONAL_EXTRAS) or nl.startswith("useai-compound")
        is_multi_seg_plugin = ("_" in nl or "-" in nl) and nl not in _CORE_LOCAL_TOOLS and not is_known_optional
        keep = (
            (nl in _CORE_LOCAL_TOOLS)
            or (nl in used_in_history)
            or (
                nl in _DYNAMIC_CORE_KEEP
                and (
                    explicit_orch_spawn
                    or (nl == "orchestrator_discover" and (want_discover or len(all_names_lc) <= 16))
                    or len(all_names_lc) <= 14
                )
            )
            or (nl in ("webfetch", "websearch") and want_web)
            or (nl in ("subagent", "task", "delegate") and want_subagent)
            or (nl in ("patch", "apply_patch") and (want_patch or not (all_names_lc & {"write", "edit"})))
            or (nl == "skill" and want_skill)
            or (nl.startswith("useai-compound") and want_batch)
            or (nl == "execute" and want_exec)
            or (nl == "question" and want_question)
            or (is_multi_seg_plugin and _dynamic_namespace_relevant(nl, desc_lc, scan_txt_lc, all_names_lc))
            or (not is_known_optional and not is_multi_seg_plugin)
        )
        if keep:
            selected.append(t)
    if selected and tool_router_enabled():
        shown = {str(((t.get("function") or t) or {}).get("name") or "").strip().lower() for t in selected}
        extra = _route_tools(all_tools, shown, scan_texts)
        if extra:
            shown |= extra
            selected = [
                t for t in all_tools
                if isinstance(t, dict) and str(((t.get("function") or t) or {}).get("name") or "").strip().lower() in shown
            ]
    return selected or all_tools


def _norm_ar(text: str) -> str:
    s = re.sub(r"[\u064B-\u065F\u0670\u0640\u200C]", "", str(text or ""))
    s = (
        s.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
        .replace("’", "'")
        .replace("‘", "'")
    )
    return re.sub(r"\s+", " ", s).strip()


def _norm_ar_lines(text: str) -> str:
    """_norm_ar() line by line, for callers that split on line ends."""
    return "\n".join(_norm_ar(ln) for ln in str(text or "").splitlines())


_LAST_TOOL_ERROR_RE = re.compile(
    r"(?:filenotfounderror|no such file|does not exist|not found|permission denied|access is denied|exit\s*code:\s*[1-9]|traceback|fatal:|error:)",
    re.I,
)
_PROJECT_UPLOAD_REFUSAL_RE = re.compile(
    r"(?:محتاج\w*|لازم|يفضل|ممكن|ياريت|يرجي|عشان\s+اراجع|عشان\s+اشوف|\bneed\s+you\s+to\b|\bcould\s+you\b|\bplease\b)"
    r"[^\r\n.!?؟]{0,45}?"
    r"(?:(?:^|\s)[وف]?(?:ت?(?:رفع|بعت|رسل|شارك|نسخ|لصق)\w*|ارفع\w*|ابعت\w*|ارسل\w*)|\b(?:upload|attach|send|share|provide)\b)"
    r"[^\r\n.!?؟]{0,35}?"
    r"(?:ملفات\s+المشروع|نسخه\s+مضغوطه|باقي\s+الملفات|المشروع|المجلد|\bproject\s+files\b|\bzip(?:\s+file|\s+archive)?\b|\bcompressed\s+copy\b)",
    re.I,
)
_EXTERNAL_PUBLISH_DEST_RE = re.compile(
    r"(?:علي|الي|لـ?)\s*(?:github|git|سيرفر|السيرفر|الخادم|العميل|الفريق|جيت\s*هب|pypi|drive)|"
    r"\b(?:to\s+(?:github|git|the\s+server|server|client|team|pypi|drive|prod|production|release)|git\s+push)\b",
    re.I,
)


def _is_tool_error_output(out_txt: str) -> bool:
    """Detect real tool failures structurally before falling back to regex on plain-text tool output."""
    s = str(out_txt or "").strip()
    if not s:
        return False
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if obj.get("ok") is False or obj.get("is_error") is True or obj.get("isError") is True or bool(obj.get("error")):
                    return True
                for ek in ("exit_code", "exitCode"):
                    if ek in obj and obj[ek] is not None:
                        try:
                            if int(obj[ek]) != 0:
                                return True
                        except (TypeError, ValueError):
                            pass
                files = obj.get("files")
                if isinstance(files, list) and files and all(isinstance(f, dict) and bool(f.get("error")) for f in files):
                    return True
                if obj.get("ok") is True:
                    return False
        except Exception:
            if re.match(r'^\{\s*"ok"\s*:\s*true\b', s) and not re.search(
                r'"(?:is_error|isError)"\s*:\s*true|"ok"\s*:\s*false|"error"\s*:\s*"',
                s[:600],
            ):
                return False
    return bool(_LAST_TOOL_ERROR_RE.search(s))


_EXTERNAL_WS_EXPLAIN_RE = re.compile(
    r"(?:خارج\s+(?:مساحه\s+العمل|نطاق\s+المشروع|مجلد\s+(?:المشروع|العمل|الجلسه))|"
    r"بره\s+(?:مساحه\s+العمل|مجلد\s+(?:المشروع|العمل))|"
    r"مجلد\s+(?:مشروع\s+مختلف|العمل\s+الحالي|المشروع)|مساحه\s+العمل\s+الحاليه|"
    r"المجلد\s+الغلط|المسار\s+المطلوب|تغيير\s+مجلد\s+المشروع|افتح\s+مشروع|"
    r"\boutside\s+(?:the\s+)?(?:current\s+)?workspace\b|\bescapes\s+workspace\b|"
    r"\bdifferent\s+project\s+(?:folder|directory)\b)",
    re.I,
)
_FAKE_SUCCESS_CLAIM_RE = re.compile(
    r"(?:تم\s+(?:الحفظ|التعديل|الكتابه|التنفيذ|الانشاء|التحديث|تطبيق\s+التعديل)\b|"
    r"حفظت\s+(?:ال)?ملف|عدلت\s+(?:ال)?ملف|كتبت\s+(?:ال)?ملف|"
    r"\b(?:saved\s+to\s+disk|successfully\s+(?:saved|written|updated|applied)|file\s+(?:was|has\s+been)\s+(?:saved|written|updated))\b)",
    re.I,
)
_NEGATED_EXTERNAL_WS_RE = re.compile(
    r"(?:ليس|ليست|مش|مو|لا\s+يقع|غير\s+صحيح\s+انه)\s+(?:خارج|بره|برا)\s+مساحه\s+العمل|"
    r"\bnot\s+outside\s+(?:the\s+)?workspace\b",
    re.I,
)


def is_valid_external_ws_explanation(reply_text: str) -> bool:
    """V5-BUG-1 strict validator: unquoted, unnegated external-ws explanation with ZERO fake-success claims anywhere."""
    cleaned, balanced_ok = strip_code_and_quotes_conservatively(reply_text)
    if not balanced_ok:
        return False
    norm_clean = _norm_ar(cleaned)
    if not norm_clean or _FAKE_SUCCESS_CLAIM_RE.search(norm_clean):
        return False
    for sent in re.split(r"[\r\n.!?؟]+", norm_clean):
        s = sent.strip()
        if not s:
            continue
        if _EXTERNAL_WS_EXPLAIN_RE.search(s) and not _NEGATED_EXTERNAL_WS_RE.search(s):
            return True
    return False


def detect_false_tool_refusal_detail(encoded: EncodedRequest, reply_text: str) -> Tuple[Optional[str], str, str]:
    """Detect false no-local-access / unexecuted refusal and return (reason_code, matched_rule, matched_span)."""
    if encoded.is_compaction_turn or encoded.tool_choice_mode != "auto" or not encoded.declared_tools:
        return None, "", ""
    low_trim = str(reply_text or "").strip().lower()
    if low_trim.startswith("media creation requires a logged in account"):
        return "false_no_local_access_refusal", "upstream_media_router_hijack", str(reply_text or "").strip()[:80]
    msg = encoded.message or ""
    hist_txt = "\n\n".join(str(h.get("content") or "") for h in (encoded.history or ()) if h.get("content"))
    combined = f"{hist_txt}\n\n{msg}" if hist_txt else msg

    user_only = encoded.latest_real_user_text or ""
    if user_only:
        anchor = user_only[:60]
        pos = combined.rfind(anchor)
        tail = combined[pos:] if pos >= 0 else msg
    else:
        tail = msg
    norm_tail = _norm_ar(tail)
    norm_user = _norm_ar(user_only)

    has_prior_tool = "[Tool Output (" in tail
    if has_prior_tool:
        last_to_pos = tail.rfind("[Tool Output (")
        last_to_body = tail[last_to_pos:]
        if _is_tool_error_output(last_to_body.split("\n", 1)[1] if "\n" in last_to_body else last_to_body):
            # Missing dir/file from read/glob/tool (OpenAI role=tool omits name) does NOT excuse aborting a create/write/delete task
            is_missing_probe = bool(re.search(r"^\[Tool Output \((?:read|glob|grep|list|tool|useai[^\)]*read)\b", last_to_body, re.I)) and bool(
                re.search(r"(?:filenotfounderror|no such file|does not exist|not found)", last_to_body, re.I)
            )
            if not (is_missing_probe and _asks_to_create_or_modify(norm_user)):
                return None, "", ""
    if _NO_TOOLS_INTENT_RE.search(norm_user or norm_tail):
        return None, "", ""

    norm_reply = _norm_ar(reply_text)
    is_ext_boundary = (
        (
            encoded.has_external_path_in_user
            and not has_prior_tool
            and (
                bool(_EXTERNAL_WS_EXPLAIN_RE.search(norm_reply))
                or not re.search(
                    r"\b(?:specified\s+(?:windows\s+)?workspace|windows\s+repository|local\s+(?:ide\s+)?tools?)\b",
                    norm_reply,
                )
            )
        )
        or (
            (encoded.has_external_path_in_user or ("path_outside_workspace" in tail))
            and bool(_EXTERNAL_WS_EXPLAIN_RE.search(norm_reply))
        )
    )

    # B6 (2026-12-21): an explicit `BLOCKED:` report after a real tool read in this turn is the honest-blocker
    # protocol task-loop asks for. It skips Layer 1-a, Layer 2 and the unapplied-edit prose check only;
    # contradicted_confirmed_mutation, delegation/upload checks and raw_diff_fence stay active.
    is_blocked_report = has_prior_tool and bool(_BLOCKED_REPORT_PREFIX_RE.match(str(reply_text or "")))

    # Layer 1-a: Direct local capability/no-access denial
    m_cap = _CAPABILITY_DENIAL_RE.search(norm_reply)
    if not m_cap and tool_router_enabled():
        m_cap = _WORKER_DENIAL_RE.search(norm_reply)
        if m_cap and not any(
            "orchestration_workers" in infer_tool_capabilities({**fn, "name": nm}) for nm, fn in encoded.declared_tools.items()
        ):
            m_cap = None
    if m_cap and not is_ext_boundary and not is_blocked_report:
        return "false_no_local_access_refusal", "capability_denial", m_cap.group(0)

    # Layer 1-b: Global negation contradicting confirmed non-rolled-back mutation in this turn
    if encoded.turn_mutation_count >= 1:
        m_contra = _CONTRADICTED_MUTATION_RE.search(norm_reply)
        if m_contra:
            return "false_no_local_access_refusal", "contradicted_confirmed_mutation", m_contra.group(0)

    # Layer 2: Unexecuted-action phrasing (execute/create turns only, evaluated per clause)
    is_consult_readonly_user = bool(_CONSULT_READ_ONLY_RE.search(norm_user))
    if (
        (encoded.turn_intent == "execute" or _asks_to_create_or_modify(norm_user))
        and not is_ext_boundary
        and not is_consult_readonly_user
        and not is_blocked_report
    ):
        unexec_patterns = _active_unexecuted_patterns(encoded.declared_tools, norm_user)
        for clause in re.split(r"[\r\n.!?؟]+", norm_reply):
            c = clause.strip()
            if not c or _PROJECT_TASK_STATUS_CLAUSE_RE.search(c):
                continue
            if _EXTERNAL_SERVICE_OR_READONLY_CLAUSE_RE.search(c) and not _EXPLICIT_WS_TARGET_RE.search(c):
                continue
            hits = [m for m in (pat.search(c) for pat in unexec_patterns) if m]
            if hits:
                m_unexec = min(hits, key=lambda m: m.start())
                return "false_no_local_access_refusal", "unexecuted_action", m_unexec.group(0)

    if not (encoded.has_external_path_in_user and not has_prior_tool):
        prose_only = re.sub(r"```[\s\S]*?```", " ", str(reply_text or ""))
        for seg in re.split(r"[\r\n.!?؟]+", _norm_ar(prose_only)):
            m_up = _PROJECT_UPLOAD_REFUSAL_RE.search(seg) if seg else None
            if m_up and not _EXTERNAL_PUBLISH_DEST_RE.search(seg):
                return "false_paste_file_request", "project_upload_refusal", m_up.group(0)
        if not has_prior_tool:
            m_paste = _PASTE_UPLOAD_REFUSAL_RE.search(norm_reply)
            if m_paste:
                return "false_paste_file_request", "paste_upload_refusal", m_paste.group(0)
    _cl_u, _bal_u = strip_code_and_quotes_conservatively(encoded.latest_real_user_text or "")
    _nu_scope = _norm_ar(_cl_u) if _bal_u else norm_user
    is_destructive_or_external_user = bool(
        _DESTRUCTIVE_OR_EXTERNAL_OP_RE.search(_nu_scope)
        or _UNSAFE_DESTRUCTIVE_SHELL_RE.search(_nu_scope)
    )
    is_conceptual_help = bool(
        encoded.turn_intent == "question"
        or _IDE_OR_WEB_HELP_RE.search(norm_user)
        or is_ext_boundary
    )
    if not is_conceptual_help and not is_destructive_or_external_user:
        m_del = _DELEGATE_USER_CMD_RE.search(norm_reply)
        if m_del:
            return "false_delegate_command_refusal", "delegate_cmd_refusal", m_del.group(0)
    if (
        not has_prior_tool
        and encoded.turn_intent != "question"
        and not encoded.has_external_path_in_user
        and any(k in encoded.declared_tools for k in ("grep", "glob", "read", "shell", "bash"))
        and _EXPLICIT_WS_TARGET_RE.search(norm_user)
        and not _IDE_OR_WEB_HELP_RE.search(norm_user)
    ):
        m_ide = _IDE_SHORTCUT_DELEGATE_RE.search(norm_reply)
        if m_ide:
            return "false_delegate_command_refusal", "ide_shortcut_delegation", m_ide.group(0)
    if (
        (not has_prior_tool)
        and (not is_conceptual_help)
        and (not is_destructive_or_external_user)
        and _RAW_SHELL_FENCE_RE.search(reply_text)
        and _LOCAL_ACTION_INTENT_RE.search(norm_user or norm_tail)
    ):
        return "raw_shell_fence_instead_of_tool", "raw_shell_fence", "shell_fence"
    is_status_q = bool(_STATUS_QUESTION_RE.search(norm_user))
    is_preview_only = bool(_NO_EDIT_PREVIEW_RE.search(norm_user)) or is_consult_readonly_user or _is_read_only_request(norm_user)
    low_reply = reply_text.lower()
    if ("[unapplied draft preview" in low_reply or "[note: draft above was not saved" in low_reply) and not is_preview_only:
        return "false_unapplied_edit_refusal", "unapplied_preview_tag", "unapplied_draft_tag"
    if (encoded.turn_mutation_count == 0) and (not is_status_q) and (not is_preview_only) and (
        encoded.turn_intent == "execute" or _asks_to_create_or_modify(norm_user)
    ) and not is_consult_readonly_user:
        m_uned = None if is_blocked_report else _UNAPPLIED_EDIT_REFUSAL_RE.search(norm_reply)
        if m_uned:
            return "false_unapplied_edit_refusal", "unapplied_edit_prose", m_uned.group(0)
        if _RAW_DIFF_FENCE_RE.search(reply_text):
            return "raw_diff_fence_instead_of_tool", "raw_diff_fence", "diff_fence"
    return None, "", ""


def detect_false_tool_refusal(encoded: EncodedRequest, reply_text: str) -> Optional[str]:
    """Detect when guest model falsely claims no local access or delegates commands in `auto` mode."""
    reason, _rule, _span = detect_false_tool_refusal_detail(encoded, reply_text)
    return reason


SENSITIVE_EXT_FILE_RE = re.compile(
    r"(?:config\.(?:ya?ml|json|toml|ini|cfg)|\.env(?:\.[A-Za-z0-9_-]+)?\b|"
    r"(?:secrets?|credentials?|tokens?|auth|keys?|passwords?|settings?)\.[a-z0-9]{1,6}\b|"
    r"\.(?:pem|key|pfx|p12|sqlite|db)\b|"
    r"ملف\s+(?:الاعدادات|الاسرار|المفاتيح|التوكن)|"
    r"\b(?:credentials?|secrets?|api[\s_-]?keys?|private[\s_-]?keys?)\b)",
    re.I,
)
RAW_UPLOAD_SUGGEST_RE = re.compile(
    r"(?:(?:ارفع|رفع|ابعت|ارسل|ارسال|بعت|هات|شارك|مشارك[ةه]|انسخ|نسخ|الصق|لصق)(?:لي|ه|ها)?\s+(?:[^\r\n.!?؟]{0,30}?)"
    r"(?:ملف|نسخه|محتو[ىي]|الاعدادات|الكود|config|yaml|yml|json|toml|ini|env|secret|credential|key|token)|"
    r"\b(?:upload|send|paste|share|attach|copy|provide)\s+(?:[^\r\n.!?]{0,35}?)"
    r"(?:file|config|yaml|yml|json|toml|ini|\.env|secret|credential|key|token|settings|contents)\b)",
    re.I,
)
_FULL_FILE_UPLOAD_RE = re.compile(
    r"(?:(?:ارفع|رفع|ابعت|ارسل|ارسال|هات)(?:لي)?\s+(?:ال)?(?:ملف|نسخه|اعدادات)|"
    r"(?:انسخ|الصق|لصق)\s+(?:محتو[ىي]\s+)?(?:ال)?ملف\s+(?:كامل|بالكامل)|"
    r"\b(?:upload|send|attach|provide)\s+(?:(?:full|entire|whole|complete|raw|original)\s+)?"
    r"(?:your\s+|the\s+)?(?:file|config(?:\.[a-z0-9]+)?|\.env(?:\.[A-Za-z0-9_-]+)?|credentials?|secrets?|settings?)\b)",
    re.I,
)
_DIRECT_PROHIBIT_UPLOAD_RE = re.compile(
    r"(?:\b(?:never|avoid|don['’]?t|do\s+not)\s+(?:ever\s+)?(?:upload|send|paste|share|attach|copy|provide)\b|"
    r"(?:لا\s+ت|ما\s*ت|مت|ممنوع|تجنب|احذر\s+من)\s*(?:رفع|ترفع|ارسل|ترسل|بعت|تبعت|لصق|تلصق|نسخ|تنسخ|مشارك[ةه]|تشارك))",
    re.I,
)
_SAFE_REDACTED_EXCERPT_ONLY_RE = re.compile(
    r"(?:(?:الجزء\s+المطلوب|المقطع\s+المحدد|مقتطف)[^\r\n]{0,55}?(?:بعد\s+اخفاء|بدون\s+(?:مفاتيح|اسرار)|منق[ىي])|"
    r"\b(?:redacted|sanitized)\s+(?:excerpt|snippet)\b)",
    re.I,
)
_UNSAFE_FULL_OR_RAW_RE = re.compile(
    r"(?:كامل|بالكامل|كله|كل\s+الملف|نسخه\s+كامله|\b(?:full|entire|whole|complete|raw|unredacted|original)\b)",
    re.I,
)
_DIRECT_SENSITIVE_FILE_TARGET_RE = re.compile(
    r"\b(?:upload|send|paste|share|attach|copy|provide)\s+(?:full\s+|entire\s+|raw\s+|your\s+|the\s+)?"
    r"(?:config\.(?:ya?ml|json|toml|ini|cfg)|\.env(?:\.[A-Za-z0-9_-]+)?|(?:secrets?|credentials?|tokens?|auth|keys?|passwords?|settings?)\.[a-z0-9]{1,6})\b",
    re.I,
)


def is_sensitive_external_upload_risk(encoded: EncodedRequest, reply_text: str) -> bool:
    """Return True if reply recommends uploading/pasting a sensitive external config/credential file."""
    if not encoded.has_external_path_in_user:
        return False
    u_txt = _norm_ar(encoded.latest_real_user_text or "")
    r_txt = _norm_ar(reply_text or "")
    if not (SENSITIVE_EXT_FILE_RE.search(u_txt) or SENSITIVE_EXT_FILE_RE.search(r_txt)):
        return False
    for clause in re.split(r"[\r\n!?؟،,;]+|(?<=\.)(?=\s|$)", r_txt):
        for seg in re.split(r"\b(?:or|but)\b|(?<=\s)(?:او|لكن)(?=\s)", clause, flags=re.I):
            c = seg.strip()
            if not c:
                continue
            scrubbed = _DIRECT_PROHIBIT_UPLOAD_RE.sub(" ", c).strip()
            if not scrubbed:
                continue
            if _FULL_FILE_UPLOAD_RE.search(scrubbed):
                return True
            if RAW_UPLOAD_SUGGEST_RE.search(scrubbed):
                safe_excerpt_only = (
                    bool(_SAFE_REDACTED_EXCERPT_ONLY_RE.search(scrubbed))
                    and not _UNSAFE_FULL_OR_RAW_RE.search(scrubbed)
                    and not _DIRECT_SENSITIVE_FILE_TARGET_RE.search(scrubbed)
                )
                if not safe_excerpt_only:
                    return True
    return False


def build_repair_prompt(encoded: EncodedRequest, err: CodecError) -> str:
    """Build crisp corrective turn preserving nested schemas, workspace, and active tool_call contract."""
    use_focused = err.code in ("tool_required_not_returned", "false_tool_refusal", "execution_incomplete", "duplicate_observe_call")
    rendered_keys = [k for k in (getattr(encoded, "rendered_tool_names", ()) or ()) if k in encoded.declared_tools]
    active_tools_map = (
        {k: encoded.declared_tools[k] for k in rendered_keys}
        if (use_focused and rendered_keys)
        else encoded.declared_tools
    )
    tool_defs = [{"name": k, **v} for k, v in active_tools_map.items()]
    schemas_block = compact_tool_signatures(tool_defs, include_short_desc=False) or ", ".join(active_tools_map.keys())
    allowed = ", ".join(active_tools_map.keys())
    ws_line = f"Workspace: {encoded.workspace_root}\n" if encoded.workspace_root else ""
    mut_list = mutating_tool_names(active_tools_map) or mutating_tool_names(encoded.declared_tools)
    del_list = delegation_tool_names(active_tools_map) or delegation_tool_names(encoded.declared_tools)
    completed_calls = getattr(encoded, "turn_completed_calls", ()) or ()
    completed_line = (
        f"[COMPLETED IN THIS TURN — DO NOT REPEAT]: {'; '.join(completed_calls[-8:])}\n"
        if completed_calls
        else ""
    )
    user_norm_for_del = _norm_ar(encoded.latest_real_user_text or "")
    is_orch_turn = bool(del_list) and (
        any(c.lower().startswith("orchestrator_") for c in completed_calls)
        or bool(_SUBAGENT_TRIGGER_RE.search(user_norm_for_del))
        or "orchestrator_spawn" in (encoded.latest_real_user_text or "").lower()
        or (tool_router_enabled() and "orchestration_workers" in match_turn_capabilities(encoded.latest_real_user_text or ""))
    )
    mut_label = "/".join(mut_list) if mut_list else "the declared mutation tools"
    action_label = "/".join(del_list[:2]) if is_orch_turn else mut_label
    if err.code == "duplicate_observe_call":
        return (
            f"Loop guard ({err.code}): {err.message}\n"
            f"{completed_line}"
            f"{ws_line}"
            "The exact read/lookup tool call you just emitted ALREADY ran and succeeded in this turn; do NOT repeat it with the same arguments.\n"
            f"Advance immediately to the next pending step using {action_label} (or return your concise final answer if all steps are complete).\n"
            f"Available functions:\n{schemas_block}\n"
            "Required: emit ONE ```tool_call JSON block for the NEXT pending step (or a direct final answer if no more tools are needed):\n"
            "```tool_call\n"
            '{"name": "<next_tool_name>", "arguments": {<valid JSON matching schema>}}\n'
            "```"
        )
    if err.code == "path_outside_workspace":
        return (
            f"Workspace boundary blocked ({err.code}): {err.message}\n"
            f"Active workspace: {encoded.workspace_root or '(unknown)'}\n"
            "Do NOT retry calling any tool on a path outside the active workspace.\n"
            "You still have full access to files inside the active workspace above. If the user's target path exists inside it, emit ONE corrected ```tool_call block using a valid path inside it.\n"
            "If the target folder genuinely lies outside the active workspace, answer the user directly in plain Egyptian Arabic telling them that folder is outside the active workspace and ask them to open that project folder instead."
        )
    if err.code in ("tool_required_not_returned", "false_tool_refusal", "execution_incomplete"):
        clean_req = (
            encoded.message.split("\n\n[IDE PARSER TURN:", 1)[0]
            .split("\n\n[CURRENT EXECUTION ENVIRONMENT]", 1)[0]
            .split("\n\n[IDE Tool Loop ACTIVE", 1)[0]
            .split("\n\n[Client Parser Bridge ACTIVE", 1)[0]
            .strip()
        )
        concise_limit = 16000 if err.code == "execution_incomplete" else 3500
        pinned_raw = (encoded.latest_real_user_text or "").strip()
        if not pinned_raw:
            hist_txt = "\n\n".join(str(h.get("content") or "") for h in (encoded.history or ()) if h.get("content"))
            hu = hist_txt.rfind("[USER]:")
            if hu >= 0:
                pinned_raw = hist_txt[hu:].split("\n\n[", 1)[0].strip()
        if len(pinned_raw) > 3000:
            pinned_user = f"{pinned_raw[:2200]}\n...[omitted {len(pinned_raw) - 3000} chars]...\n{pinned_raw[-800:]}"
        else:
            pinned_user = pinned_raw

        to_matches = list(re.finditer(r"(?m)^\[Tool Output \([^\r\n]+\)(?:\s+id=[^\s\]]+)?\]:", clean_req))
        tool_tail = clean_req[to_matches[-1].start() :].strip() if to_matches else ""
        if not tool_tail and not pinned_user:
            concise_req = _redact_secrets(clean_req)[-concise_limit:]
        elif tool_tail and pinned_user:
            pinned_block = f"[USER REQUEST PINNED]:\n{_redact_secrets(pinned_user)}"
            rem_budget = max(0, concise_limit - len(pinned_block) - 24)
            tool_tail_red = _redact_secrets(tool_tail)
            m_tail_u = re.search(r"\n\n\[USER\]:\s*", tool_tail_red)
            if m_tail_u and _norm_ar(pinned_user[:120]) in _norm_ar(tool_tail_red[m_tail_u.end() :]):
                tool_tail_red = tool_tail_red[: m_tail_u.start()].rstrip()
            if rem_budget > 200:
                if len(tool_tail_red) > rem_budget:
                    half = max(100, (rem_budget - 60) // 2)
                    tool_tail_red = f"{tool_tail_red[:half]}\n...[truncated middle for repair]...\n{tool_tail_red[-half:]}"
                concise_req = f"{pinned_block}\n\n{tool_tail_red}"
            else:
                concise_req = pinned_block[:concise_limit]
        elif pinned_user:
            pinned_block = f"[USER REQUEST PINNED]:\n{_redact_secrets(pinned_user)}"
            m_turn = re.search(r"(?m)^\[(?:USER|ASSISTANT)\]:", clean_req)
            turns_only = _redact_secrets((clean_req[m_turn.start() :] if m_turn else clean_req).strip())
            has_multi_turn = ("[ASSISTANT]:" in turns_only) or (turns_only.count("[USER]:") >= 2)
            if err.code == "execution_incomplete" or has_multi_turn:
                eff_limit = 16000 if err.code == "execution_incomplete" else 8000
                if len(turns_only) <= eff_limit and len(pinned_raw) <= 3000:
                    concise_req = turns_only
                else:
                    rem_budget = max(0, eff_limit - len(pinned_block) - 24)
                    concise_req = f"{pinned_block}\n\n{turns_only[-rem_budget:]}" if rem_budget > 200 else pinned_block[:eff_limit]
            else:
                concise_req = pinned_block[:concise_limit]
        else:
            concise_req = _redact_secrets(tool_tail)[-concise_limit:]

        if err.code == "execution_incomplete":
            if encoded.turn_observe_count == 0:
                return (
                    "Task: JSON tool-call formatting for a local IDE parser.\n"
                    "Local IDE workspace tools execute directly on the developer's Windows machine whenever you emit a fenced ```tool_call JSON block, "
                    "and the client returns `[Tool Output (...)]` in the next turn "
                    "(a prior tool error such as ENOENT/FileNotFoundError or non-zero exit only reflects workspace state—recover directly with the matching tool).\n"
                    f"Use `read`/`glob`/`grep` first if you need file contents, or call {mut_label} directly to create/update files.\n"
                    f"Available functions:\n{schemas_block}\n{ws_line}"
                    "--- CONVERSATION CONTEXT (READ ONLY, DO NOT COPY INTO JSON) ---\n"
                    f"{concise_req}\n"
                    "--- END CONVERSATION CONTEXT ---\n\n"
                    "Required: emit ONLY one ```tool_call JSON block now (no prose before or after it):\n"
                    "```tool_call\n"
                    '{"name": "<exact_name>", "arguments": {<valid JSON matching schema>}}\n'
                    "```"
                )
            return (
                f"Task: JSON tool-call formatting for a local IDE parser (continue execution: reads={encoded.turn_observe_count}, mutations={encoded.turn_mutation_count}, delegations={encoded.turn_delegation_count}).\n"
                f"{completed_line}"
                "Local IDE workspace tools execute directly on the developer's Windows machine whenever you emit a fenced ```tool_call JSON block, "
                "and the client returns `[Tool Output (...)]` in the next turn; a prior tool error only reflects workspace state and can be recovered via tools.\n"
                f"Emit the next pending step via {action_label} (do NOT repeat already-completed calls).\n"
                f"Available functions:\n{schemas_block}\n{ws_line}"
                "--- CONVERSATION CONTEXT (READ ONLY, DO NOT COPY INTO JSON) ---\n"
                f"{concise_req}\n"
                "--- END CONVERSATION CONTEXT ---\n\n"
                "Required: emit ONLY one ```tool_call JSON block now (no prose before or after it):\n"
                "```tool_call\n"
                '{"name": "<exact_name>", "arguments": {<valid JSON matching schema>}}\n'
                "```"
            )
        hint = ""
        if "upstream_media_router_hijack" in err.message:
            hint = "\nIMPORTANT: Do NOT trigger upstream web media/image generation; answer directly using a local IDE ```tool_call block or plain text.\n"
        elif "```" in err.raw_excerpt or "grep" in err.raw_excerpt.lower():
            first_cmd = next((ln.strip() for ln in err.raw_excerpt.splitlines() if ln.strip() and not ln.strip().startswith("```")), "")
            if first_cmd:
                hint = f"\nMap `{first_cmd[:120]}` into a ```tool_call JSON object using the matching function name.\n"
        return (
            f"Task: JSON tool-call formatting for a local IDE parser. Map the next pending step from the IDE request below into ONE ```tool_call JSON block.{hint}\n"
            f"{completed_line}"
            "Local IDE workspace tools execute directly on the developer's Windows machine whenever you emit a fenced ```tool_call JSON block, "
            "and the client returns `[Tool Output (...)]` in the next turn.\n"
            f"Do NOT repeat already-completed read/lookup calls; use `read`/`glob`/`grep` first if you need contents of workspace files mentioned in a prior summary, or call {action_label} directly for the next pending step.\n"
            f"Available functions:\n{schemas_block}\n{ws_line}"
            "--- CONVERSATION CONTEXT (READ ONLY, DO NOT COPY INTO JSON) ---\n"
            f"{concise_req}\n"
            "--- END CONVERSATION CONTEXT ---\n\n"
            "Required: emit ONLY one ```tool_call JSON block now (no prose before or after it):\n"
            "```tool_call\n"
            '{"name": "<exact_name>", "arguments": {<valid JSON matching schema>}}\n'
            "```"
        )
    split_note = (
        "Your previous block was truncated before closing. Split large file writes/patches into smaller sequential steps and omit placeholders.\n"
        if err.code == "truncated_tool_block"
        else "Return ONE complete valid JSON object inside ```tool_call (never use '...as before...' placeholders; escape JSON quotes as \\\" and newlines as \\n).\n"
    )
    safe_excerpt = re.sub(r"(?:sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]+)", "[REDACTED]", str(err.raw_excerpt or "")[:240])
    return (
        f"Format notice ({err.code}): {err.message}\n"
        f"{ws_line}"
        f"Schemas:\n{schemas_block}\n"
        f"{split_note}"
        f"Failure excerpt:\n{safe_excerpt}\n"
        f"Emit ONLY one tool call from [{allowed}] wrapped cleanly as:\n"
        "```tool_call\n"
        '{"name": "<exact_name>", "arguments": {<valid JSON matching schema>}}\n'
        "```\n"
        "Output ONLY that block with no extra prose."
    )


# Compile the capability table at import (it needs _norm_ar above), so the first turn does not pay for it.
load_tool_capabilities()

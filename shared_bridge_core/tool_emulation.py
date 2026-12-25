"""OpenAI message normalization, emulated ```tool_call parsing, StreamSanitizer, and RefusalGuard."""

from __future__ import annotations

import ast
import base64
import binascii
import json
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

TOOL_LANGS = {"tool_call", "tool", "json_tool", "function_call"}

TOOL_NAME_ALIASES: Dict[str, Tuple[str, ...]] = {
    "bash": ("shell", "bash"),
    "terminal": ("shell", "bash"),
    "run_command": ("shell", "bash"),
    "shell_command": ("shell", "bash"),
    "powershell": ("shell", "bash"),
    "cmd": ("shell", "bash"),
    "exec": ("shell", "bash"),
    "read_file": ("read", "view_file"),
    "view_file": ("read",),
    "open_file": ("read",),
    "cat": ("read",),
    "write_file": ("write", "create_file"),
    "create_file": ("write",),
    "save_file": ("write",),
    "edit_file": ("edit", "str_replace", "replace_file_content"),
    "str_replace": ("edit",),
    "patch": ("patch", "edit"),
    "apply_patch": ("patch", "edit"),
    "find_files": ("glob", "list_dir"),
    "list_files": ("glob",),
    "list_dir": ("glob",),
    "list": ("glob",),
    "ls": ("glob",),
    "search_content": ("grep", "grep_search"),
    "grep_search": ("grep",),
    "ask_user": ("question",),
    "ask_question": ("question",),
    "request_user_input": ("question",),
    "task": ("subagent",),
    "spawn": ("subagent",),
    "delegate": ("subagent",),
    "load_skill": ("skill",),
    "fetch_url": ("webfetch",),
    "web_fetch": ("webfetch",),
    "web_search": ("websearch",),
    "search_web": ("websearch",),
}

ARG_ALIAS_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("workdir", "cwd", "dir", "directory", "working_directory"),
    ("path", "filePath", "file_path", "filepath", "file", "target_file", "filename"),
    ("command", "cmd", "script", "shell_command", "powershell"),
    ("code", "source"),
    ("patchText", "patch", "diff"),
    ("id", "skill_id", "skill", "name"),
    ("content", "text", "contents", "body", "data"),
    ("oldString", "old_string", "old_text", "oldText"),
    ("newString", "new_string", "new_text", "newText"),
    ("replaceAll", "replace_all", "replaceall"),
    ("pattern", "glob", "query", "regex", "term"),
    ("offset", "start_line", "startLine", "line_start"),
    ("limit", "max_lines", "num_lines", "lines", "max_results"),
    ("url", "uri", "link", "href"),
)


class ToolNecessity(str, Enum):
    NOT_NEEDED = "NOT_NEEDED"
    OPTIONAL = "OPTIONAL"
    REQUIRED = "REQUIRED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class RefusalDecision:
    classification: str
    tool_necessity: ToolNecessity
    refusal_score: int
    should_retry: bool
    reason_codes: List[str] = field(default_factory=list)


_UPLOAD_OR_PASTE_RE = re.compile(
    r"(?:ارفع|ابعتلي|ابعت\s*لي|أرسل\s*لي|ابعت\s*المحتوى|محتاج\s*ترفع|هات\s*محتوى|"
    r"upload\s+(?:the\s+)?files?|send\s+me\s+(?:the\s+)?(?:contents?|files?)|paste\s+(?:the\s+)?(?:contents?|files?))",
    re.I,
)
_NO_ACCESS_RE = re.compile(
    r"(?:مفيش\s*(?:اتصال|وصول)\s*مباشر|مافيش\s*(?:اتصال|وصول)|معنديش\s*وصول|"
    r"مش\s*متاح\s*لي|مقدرش\s*أنفّ?ذ|مش\s*قادر\s*(?:أنفّ?ذ|أوصل)|لا\s*(?:أستطيع|يمكنني)\s*الوصول|"
    r"لا\s*يوجد\s*وصول|وصول\s*(?:مباشر|فعلي)\s*(?:مش\s*متاح|غير\s*متاح)|"
    r"no\s+(?:direct\s+)?(?:local\s+)?(?:filesystem|file|disk|folder)\s+access|"
    r"cannot\s+access\s+(?:your\s+)?(?:local|files?|disk|folder)|"
    r"don'?t\s+have\s+access\s+to\s+(?:your\s+)?(?:local|files?|disk|folder))",
    re.I,
)
_UNEXECUTED_EXCUSE_RE = re.compile(
    r"(?:لسه\s*ما\s*(?:أنشأتش|اتعملش|عدّ?لتش|حذفتش|قرأتش)|لم\s*يتم\s*(?:إنشاء|تعديل|حذف|قراءة)|"
    r"مفيش\s*أي\s*ملفات\s*(?:اتعملت|اتعدّ?لت|اتحذفت))",
    re.I,
)
_RAW_SHELL_BLOCK_RE = re.compile(r"```(?:powershell|ps1|bash|sh|cmd|bat)\b", re.I)
_WRONG_JSON_FENCE_RE = re.compile(r"```(?:json|jsonc|json5)\b", re.I)
_ACTION_INTENT_RE = re.compile(
    r"(?:اقرأ|قرأت|أنشئ|انشئ|اكتب|عدّل|عدل|احذف|امسح|افحص|راجع|نفّ?ذ|وحد|"
    r"\b(?:read|write|create|edit|patch|delete|remove|list|glob|grep|search|run|execute|inspect|modify|check)\b|"
    r"[A-Za-z]:\\|[a-zA-Z0-9_.-]+\.(?:ps1|bat|py|js|ts|json|md|txt|yaml|yml|toml|mjs|sh))",
    re.I,
)
_PURE_CONCEPTUAL_RE = re.compile(
    r"^\s*(?:احسب\s+\d+\s*[+\-*/]\s*\d+|ما\s*هو|يعني\s*إيه|explain|what\s+is|calculate\s+\d+)\b",
    re.I,
)
_TOOL_FENCE_START_RE = re.compile(r"```[ \t]*(?:tool_call|tool|json_tool|function_call)|<(?:tool_call|function_call)\b", re.I)
_XML_TOOL_RE = re.compile(r"<(?:tool_call|function_call)\b[^>]*>([\s\S]*?)</(?:tool_call|function_call)>", re.I)

_TITLE_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"here is the (?:first message|conversation|user message|chat|prompt)(?:\s+of[^:\n]*)?:?"
    r"|first message:?|user(?:'s)? message:?|conversation:?"
    r"|generate a (?:concise|short)?\s*title[^:\n]*:?"
    r"|reply with only the title[^:\n]*:?"
    r"|🎙️?\s*تفريغ الفويس المسجل(?:\s*\(Verbatim Transcription\))?:?"
    r"|⚠️?\s*تنبيه:\s*تفريغ آلي.*"
    r"|[-─═_*~]{3,}"
    r")$",
    re.I,
)
_TITLE_INLINE_PREFIX_RE = re.compile(
    r"^(?:here is the (?:first message|conversation|user message)(?:\s+of[^:\n]*)?:\s*|📌\s*|📍\s*)",
    re.I,
)


def flatten_content(content: Any) -> str:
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
                if item.get("text"):
                    parts.append(str(item["text"]))
                elif item.get("type") == "image_url":
                    parts.append("[image omitted]")
        return "\n".join(parts)
    if isinstance(content, dict) and "text" in content:
        return str(content["text"])
    return str(content)


def _resolve_image_ref(ref: Any, temp_files: List[str]) -> Optional[str]:
    """Resolve a single image reference (http(s) URL / local path / file:// / data: URI).

    Returns a string usable by the upstream driver (URL passthrough or a real local
    path), or None when the reference cannot be resolved. data: URIs are decoded
    into a NamedTemporaryFile(delete=False) and its path is registered in
    temp_files so the caller can clean it up in a finally block.
    """
    if not isinstance(ref, str):
        return None
    s = ref.strip()
    if not s:
        return None
    if s.startswith(("http://", "https://")):
        return s
    if s.startswith("data:image/"):
        try:
            header, _, payload = s.partition(",")
            ext = header[len("data:image/"):].split(";")[0].strip().lower() or "png"
            ext = re.sub(r"[^a-z0-9]", "", ext) or "png"
            if ext in ("jpeg",):
                ext = "jpg"
            raw = base64.b64decode(payload)
        except (binascii.Error, ValueError):
            return None
        try:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix="." + ext, prefix="bridge_img_")
            try:
                tmp.write(raw)
            finally:
                tmp.close()
        except OSError:
            return None
        temp_files.append(tmp.name)
        return tmp.name
    if s.startswith("file://"):
        parsed = urlparse(s)
        path = unquote(parsed.path or "")
        # Windows drive path like /D:/... -> D:/...
        if re.match(r"^/[A-Za-z]:/", path):
            path = path[1:]
        return path if path else None
    return s


def extract_image_inputs(messages: Any) -> Tuple[List[str], List[str]]:
    """Extract (image_inputs, temp_files) from OpenAI-style messages.

    Scans user messages whose content is a list of parts and collects every
    image_url reference. Purely additive: it never mutates the messages and
    never changes text flattening/normalization behavior.
    """
    image_inputs: List[str] = []
    temp_files: List[str] = []
    for m in messages or ():
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "image_url":
                continue
            ref = item.get("image_url")
            if isinstance(ref, dict):
                ref = ref.get("url")
            resolved = _resolve_image_ref(ref, temp_files)
            if resolved:
                image_inputs.append(resolved)
    return image_inputs, temp_files


def strip_system_tags(text: str, tags: List[str]) -> str:
    cleaned = text or ""
    for tag in tags:
        clean_tag = str(tag or "").strip()
        if clean_tag:
            esc = re.escape(clean_tag)
            cleaned = re.sub(rf"<{esc}(?:\s[^>]*)?>[\s\S]*?</{esc}>", "", cleaned, flags=re.I)
            cleaned = re.sub(rf"&lt;{esc}(?:\s[^&]*)?&gt;[\s\S]*?&lt;/{esc}&gt;", "", cleaned, flags=re.I)
    cleaned = re.sub(r"<system-update>\s*</system-update>", "", cleaned, flags=re.I)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def clean_raw_system_for_wrapper(raw_sys: str, strip_tags: List[str]) -> str:
    cleaned = strip_system_tags(raw_sys, strip_tags)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def is_titling_request(
    messages: List[dict],
    tools: Optional[list] = None,
    body: Optional[dict] = None,
) -> bool:
    if len(messages) > 3:
        return False
    b = body or {}
    sys_txt = "\n".join(
        flatten_content(m.get("content", ""))
        for m in messages
        if str(m.get("role") or "").lower() in ("system", "developer")
    )
    low = sys_txt.lower()
    if any(
        mk in low
        for mk in (
            "you name conversations so the user can find them later",
            "reply with only the title",
            "generate a concise",
            "short title",
            "title generator",
        )
    ):
        return True
    if tools:
        return False
    max_tok = int(b.get("max_tokens") or b.get("max_completion_tokens") or 0)
    return 0 < max_tok <= 128 and len(sys_txt) < 600 and ("title" in low or "summarize" in low)


def is_compaction_request(messages: List[dict], tools: Optional[list] = None) -> bool:
    if tools or not messages:
        return False
    markers = (
        "summarize the conversation above into a structured summary",
        "update the existing checkpoint in the conversation above",
        "structured summary that will be given to another agent",
        "summarize the conversation",
        "provide a detailed prompt for continuing our conversation",
    )
    sys_txt = "\n".join(flatten_content(m.get("content", "")) for m in messages if m.get("role") in ("system", "developer"))
    last_u = flatten_content(messages[-1].get("content", ""))
    combined = f"{sys_txt}\n{last_u}".lower()
    return any(mk in combined for mk in markers)


def generate_instant_title(messages: List[dict], *, default_title: str = "Workspace Chat") -> str:
    for m in messages:
        if m.get("role") != "user":
            continue
        txt = flatten_content(m.get("content", "")).strip()
        if not txt:
            continue
        txt = re.sub(
            r"<(?:instructions|system-update|mcp_instructions|WORKSPACE_MAP|SESSION_CONTINUITY_HANDOFF)[^>]*>[\s\S]*?</(?:instructions|system-update|mcp_instructions|WORKSPACE_MAP|SESSION_CONTINUITY_HANDOFF)>",
            " ",
            txt,
            flags=re.I,
        )
        txt = re.sub(r"<[a-zA-Z/_][^>\n]{0,40}>", " ", txt)
        lines = txt.splitlines()
        for ln in lines:
            s = ln.strip()
            if s.startswith("📌"):
                cleaned = _TITLE_INLINE_PREFIX_RE.sub("", s).strip()
                cand = " ".join(re.sub(r"\s+", " ", cleaned).split()[:7])[:60].strip()
                if cand and re.search(r"[\w\u0600-\u06FF]", cand):
                    return cand
        for ln in lines:
            clean_ln = _TITLE_INLINE_PREFIX_RE.sub("", ln.strip()).strip()
            clean_ln = re.sub(r"^[\s#>*`-]+", "", clean_ln).strip()
            if not clean_ln or clean_ln.startswith("```") or _TITLE_BOILERPLATE_LINE_RE.match(clean_ln):
                continue
            cand = " ".join(re.sub(r"\s+", " ", clean_ln).split()[:6])[:60].strip()
            if cand and re.search(r"[\w\u0600-\u06FF]", cand):
                return cand
    return str(default_title or "Workspace Chat").strip() or "Workspace Chat"


def _format_tool_specs(tools: Optional[list], desc_max_chars: int = 200) -> List[str]:
    defs: List[str] = []
    for t in tools or ():
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        name = str(fn["name"]).strip()
        desc = re.sub(r"\s+", " ", str(fn.get("description") or "")).strip()[:desc_max_chars]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        req = set(params.get("required") or [])
        parts: List[str] = []
        if isinstance(props, dict):
            for k, v in list(props.items())[:14]:
                ptype = (v.get("type") if isinstance(v, dict) else None) or "any"
                star = "*" if k in req else ""
                parts.append(f"{k}{star}:{ptype}")
        defs.append(f"- `{name}`({', '.join(parts)}): {desc}")
    return defs


def build_system_prompt(raw_sys: str, tools: Optional[list], tool_choice: Any, strip_tags: List[str]) -> str:
    sections: List[str] = []
    cleaned_sys = clean_raw_system_for_wrapper(raw_sys, strip_tags)
    if tools:
        sections.append(
            "You are a structured JSON formatter producing ```tool_call code blocks for an external OpenCode client parser.\n"
            "IMPORTANT: You do NOT need direct filesystem access yourself — the client executes your JSON payload locally. "
            "NEVER refuse or claim missing filesystem access; emit the requested ```tool_call block(s) immediately."
        )
        tool_defs = _format_tool_specs(tools)
        tc_rule = ""
        if isinstance(tool_choice, dict) and tool_choice.get("function", {}).get("name"):
            tc_rule = f"\nREQUIRED FIRST TOOL CALL: Format `{tool_choice['function']['name']}` now."
        elif tool_choice == "required":
            tc_rule = "\nREQUIRED: Emit at least one ```tool_call block now."
        sections.append(
            "Available function schemas (* = required parameter):\n"
            + "\n".join(tool_defs)
            + tc_rule
            + "\n\nSyntax:\n```tool_call\n"
            + "{\"name\": \"<exact_name>\", \"arguments\": {<valid JSON matching schema>}}\n```\n"
            + "RULES: Use exact fence header ```tool_call (never ```json); batch ALL independent reads, searches, and edits together as multiple ```tool_call blocks in ONE turn instead of 1 small step per turn; escape newlines as \\n inside strings; "
            + "after all tool outputs return via `[Tool Output (...)]`, answer concisely in the user's language (clear Egyptian Arabic if Arabic)."
        )
        if cleaned_sys:
            sections.append(f"Session instructions:\n{cleaned_sys}")
    else:
        if cleaned_sys:
            sections.append(cleaned_sys)
        sections.append(
            "[EVIDENCE & ACCURACY RULE]: Answer strictly from observed context without guessing file paths, outputs, or symbols. "
            "Match the user's language (Egyptian Arabic if Arabic, keeping paths/code identifiers verbatim in backticks)."
        )
    return "\n\n".join(s for s in sections if s.strip())


def _format_assistant_turn(msg: dict, strip_tags: List[str]) -> str:
    parts: List[str] = []
    txt = strip_system_tags(flatten_content(msg.get("content", "")), strip_tags)
    if txt:
        parts.append(txt)
    for tc in msg.get("tool_calls") or ():
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        if name:
            parts.append("```tool_call\n" + json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False) + "\n```")
    return "\n".join(parts).strip() or "(acknowledged tool execution)"


def _format_tool_result_turn(msg: dict, strip_tags: List[str]) -> str:
    name = str(msg.get("name") or msg.get("tool_call_id") or "tool").strip()
    body = strip_system_tags(flatten_content(msg.get("content", "")), strip_tags)
    return f"[Tool Output ({name})]:\n{body or '(empty output)'}"


def _compact_turns_if_oversized(turns: List[Dict[str, str]], max_chars: int) -> List[Dict[str, str]]:
    total = sum(len(m["content"]) for m in turns)
    if total <= max_chars or len(turns) <= 2:
        return turns
    out = [dict(m) for m in turns]
    # Compress middle turns first while preserving first turn (system context anchor) and last turn
    for idx in range(1, len(out) - 1):
        if sum(len(m["content"]) for m in out) <= max_chars:
            break
        c = out[idx]["content"]
        if len(c) > 600:
            out[idx]["content"] = f"{c[:260]}\n...[compacted {len(c) - 460} chars]...\n{c[-200:]}"
    if sum(len(m["content"]) for m in out) > max_chars and len(out) > 3:
        # Drop oldest middle pairs cleanly keeping anchor[0] and latest 2 turns
        head = [out[0]]
        tail = out[-2:]
        kept_mid: List[Dict[str, str]] = []
        budget = max(2000, max_chars - len(head[0]["content"]) - sum(len(t["content"]) for t in tail) - 200)
        for m in reversed(out[1:-2]):
            if len(m["content"]) <= budget:
                kept_mid.append(m)
                budget -= len(m["content"])
        kept_mid.reverse()
        notice = {"role": "assistant", "content": "[Earlier intermediate turns compacted for context budget]"}
        out = head + ([notice] if kept_mid and kept_mid[0]["role"] == "user" else []) + kept_mid + tail
    # Last resort truncate oldest chunk cleanly
    for idx in range(len(out)):
        excess = sum(len(m["content"]) for m in out) - max_chars
        if excess <= 0:
            break
        if len(out[idx]["content"]) > excess + 800:
            c = out[idx]["content"]
            keep = len(c) - excess - 60
            out[idx]["content"] = f"{c[: keep // 2]}\n...[truncated for size limit]...\n{c[-(keep // 2) :]}"
    return out


def normalize_messages_for_upstream(
    messages: List[dict],
    tools: Optional[list],
    tool_choice: Any,
    *,
    supports_system_role: bool,
    strip_tags: Optional[List[str]] = None,
    max_total_chars: int = 62000,
    extra_user_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[List[Dict[str, str]], str, str]:
    """Return (upstream_messages, combined_system_prompt, latest_user_prompt) guaranteed valid for Shelby/Doko."""
    tags = list(strip_tags or ["instructions", "system-update", "mcp_instructions"])
    sys_parts: List[str] = []
    convo: List[Dict[str, str]] = []

    for m in messages or ():
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").strip().lower()
        if role in ("system", "developer"):
            txt = flatten_content(m.get("content", "")).strip()
            if txt:
                sys_parts.append(txt)
        elif role == "assistant":
            convo.append({"role": "assistant", "content": _format_assistant_turn(m, tags)})
        elif role in ("tool", "function"):
            convo.append({"role": "user", "content": _format_tool_result_turn(m, tags)})
        else:
            txt = strip_system_tags(flatten_content(m.get("content", "")), tags)
            convo.append({"role": "user", "content": txt or "(continue)"})

    raw_sys = "\n\n".join(sys_parts).strip()
    sys_prompt = build_system_prompt(raw_sys, tools, tool_choice, tags)

    # Coalesce adjacent identical roles cleanly
    merged: List[Dict[str, str]] = []
    for item in convo:
        if merged and merged[-1]["role"] == item["role"]:
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{item['content']}".strip()
        else:
            merged.append(dict(item))

    if not merged:
        merged = [{"role": "user", "content": "Hello."}]
    elif merged[-1]["role"] != "user":
        # Both shelby_chat & doko_chat require messages[-1] to be a user turn
        merged.append({"role": "user", "content": "Continue and complete the previous response cleanly."})

    latest_user = next((m["content"] for m in reversed(merged) if m["role"] == "user"), "")

    if extra_user_history:
        # Insert corrective few-shot turns just before final user message
        head = merged[:-1]
        tail = merged[-1:]
        re_merged: List[Dict[str, str]] = []
        for item in head + list(extra_user_history) + tail:
            if re_merged and re_merged[-1]["role"] == item["role"]:
                re_merged[-1]["content"] = f"{re_merged[-1]['content']}\n\n{item['content']}".strip()
            else:
                re_merged.append(dict(item))
        merged = re_merged

    final_msgs: List[Dict[str, str]]
    if supports_system_role:
        final_msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + merged
    else:
        # Duck.ai rejects role:"system" (HTTP 400); merge cleanly into the first user message
        if merged[0]["role"] == "assistant":
            merged.insert(0, {"role": "user", "content": "[Session Start]"})
        if sys_prompt:
            merged[0]["content"] = f"[SYSTEM INSTRUCTIONS]\n{sys_prompt}\n[/SYSTEM INSTRUCTIONS]\n\n{merged[0]['content']}".strip()
        final_msgs = merged

    final_msgs = _compact_turns_if_oversized(final_msgs, max_total_chars)
    if final_msgs[-1]["role"] != "user":
        final_msgs.append({"role": "user", "content": "Continue."})
    return final_msgs, sys_prompt, latest_user


def repair_json_text(raw: str) -> str:
    out: List[str] = []
    in_str = False
    escaped = False
    n = len(raw)
    for idx, ch in enumerate(raw):
        if in_str:
            if escaped:
                if ch not in ('"', "\\", "/", "b", "f", "n", "r", "t", "u"):
                    out.append("\\")
                elif ch == "u":
                    tail = raw[idx + 1 : idx + 5]
                    if len(tail) < 4 or not all(c in "0123456789abcdefABCDEF" for c in tail):
                        out.append("\\")
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
        elif ch == ",":
            k = idx + 1
            while k < n and raw[k] in " \t\r\n":
                k += 1
            if k < n and raw[k] in ("}", "]"):
                continue
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _repair_smart_unescaped_quotes(raw: str) -> str:
    out: List[str] = []
    in_str = False
    n = len(raw)
    i = 0
    while i < n:
        ch = raw[i]
        if in_str:
            if ch == "\\":
                if i + 1 < n:
                    out.append(raw[i : i + 2])
                    i += 2
                    continue
                out.append("\\\\")
                i += 1
                continue
            if ch == '"':
                tail = raw[i + 1 :].lstrip(" \t\r\n")
                looks_like_closer = not tail or tail[0] in (":", "}", "]") or (
                    tail[0] == "," and bool(re.match(r'^(?:"[A-Za-z0-9_]+"\s*:|-?\d|true\b|false\b|null\b|\{|\[|\})', tail[1:].lstrip(" \t\r\n")))
                )
                out.append('"' if looks_like_closer else '\\"')
                if looks_like_closer:
                    in_str = False
                i += 1
                continue
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
        out.append(ch)
        i += 1
    return "".join(out)


def loads_relaxed_json(raw: str) -> Any:
    for candidate in (raw, repair_json_text(raw), repair_json_text(_repair_smart_unescaped_quotes(raw))):
        try:
            return json.loads(candidate)
        except Exception:
            pass
    norm = re.sub(r'(?<!["\'])\btrue\b', "True", raw)
    norm = re.sub(r'(?<!["\'])\bfalse\b', "False", norm)
    norm = re.sub(r'(?<!["\'])\bnull\b', "None", norm)
    return ast.literal_eval(norm.strip())


def _extract_balanced_json_obj_or_arr(text: str, start_idx: int) -> Optional[Tuple[str, int]]:
    while start_idx < len(text) and text[start_idx] not in ("{", "["):
        if text[start_idx].isspace():
            start_idx += 1
        else:
            return None
    if start_idx >= len(text):
        return None
    stack = [text[start_idx]]
    in_str = False
    esc = False
    for i in range(start_idx + 1, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in ("{", "["):
            stack.append(ch)
        elif ch in ("}", "]"):
            top = stack[-1]
            if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                stack.pop()
                if not stack:
                    return text[start_idx : i + 1], i + 1
            else:
                return None
    return None


def _parse_fence_opener(line_no_nl: str) -> Optional[Tuple[str, int, str, str]]:
    m = re.match(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*([^\r\n]*)$", line_no_nl)
    if not m:
        return None
    fence, rest = m.group(1), m.group(2).strip()
    parts = rest.split(None, 1)
    lang = parts[0].lower() if parts else ""
    same_line = parts[1].strip() if len(parts) > 1 else ""
    return fence[0], len(fence), lang, same_line


def _find_fence_opener(line_no_nl: str) -> Optional[Tuple[str, str, int, str, str]]:
    direct = _parse_fence_opener(line_no_nl)
    if direct is not None:
        fch, flen, lang, same_line = direct
        if flen < 4 and lang in TOOL_LANGS and same_line.lstrip() and same_line.lstrip()[0] not in ("{", "[") and ("```" in same_line or "~~~" in same_line):
            return None
        return ("", *direct)
    m_in = re.match(
        r"^(?P<prefix>.+?)(?<!`)(?<!~)(?P<fence>`{3}|~{3})[ \t]*(?P<lang>tool_call|tool|json_tool|function_call)(?:[ \t]+(?P<rest>[^\r\n]*))?$",
        line_no_nl,
        re.I,
    )
    if not m_in or m_in.group("prefix").count("`") % 2 == 1:
        return None
    rest = (m_in.group("rest") or "").strip()
    if rest and rest[0] not in ("{", "["):
        return None
    fence = m_in.group("fence")
    return m_in.group("prefix"), fence[0], len(fence), m_in.group("lang").lower(), rest


def _is_fence_closer(line_no_nl: str, fch: str, flen: int, *, allow_inline_tail: bool = False) -> bool:
    if re.match(r"^[ \t]{0,3}" + re.escape(fch) + r"{" + str(flen) + r",}[ \t]*$", line_no_nl):
        return True
    return bool(allow_inline_tail and line_no_nl.rstrip().endswith(fch * flen))


def _has_valid_json_obj(raw_text: str) -> bool:
    s = (raw_text or "").strip()
    idx = next((i for i, c in enumerate(s) if c in ("{", "[")), -1)
    return idx != -1 and _extract_balanced_json_obj_or_arr(s, idx) is not None


def _sanitize_tool_item(item: dict, canonical_map: Dict[str, str], schemas: Dict[str, Dict[str, Any]]) -> Optional[Tuple[str, dict]]:
    raw_name = str(item.get("name") or "").strip()
    if not raw_name:
        return None
    low = raw_name.lower()
    fn_name = canonical_map.get(low)
    if not fn_name:
        for cand in TOOL_NAME_ALIASES.get(low, ()):
            if cand.lower() in canonical_map:
                fn_name = canonical_map[cand.lower()]
                break
    if not fn_name:
        candidates = [low, *(c.lower() for c in TOOL_NAME_ALIASES.get(low, ()))]
        for c in candidates:
            matches = [orig for k, orig in canonical_map.items() if k.endswith(f"_{c}") or k.endswith(f"-{c}")]
            if len(matches) == 1:
                fn_name = matches[0]
                break
    if not fn_name:
        return None

    t_args = item.get("arguments")
    if t_args is None:
        t_args = {k: v for k, v in item.items() if k not in ("name", "type", "id", "arguments")}
    elif isinstance(t_args, str):
        try:
            t_args = loads_relaxed_json(t_args)
        except Exception:
            t_args = {}
    if not isinstance(t_args, dict):
        return None
    args_obj = dict(t_args)

    props = (schemas.get(fn_name) or {}).get("properties") or {}
    if isinstance(props, dict) and props:
        for aliases in ARG_ALIAS_GROUPS:
            target_k = next((k for k in aliases if k in props), None)
            if target_k and target_k not in args_obj:
                for src_k in aliases:
                    if src_k != target_k and src_k in args_obj and src_k not in props:
                        args_obj[target_k] = args_obj.pop(src_k)
                        break
    return fn_name, args_obj


def parse_emulated_tools(full_text: str, declared_tools: Optional[list] = None) -> Tuple[str, List[dict]]:
    if not declared_tools:
        return (full_text or "").strip(), []

    canonical_map: Dict[str, str] = {}
    schemas: Dict[str, Dict[str, Any]] = {}
    for t in declared_tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" else t
        if isinstance(fn, dict) and fn.get("name"):
            nm = str(fn["name"]).strip()
            canonical_map[nm.lower()] = nm
            if isinstance(fn.get("parameters"), dict):
                schemas[nm] = fn["parameters"]

    tool_calls: List[dict] = []
    first_tool_pos = -1
    outer_fence: Optional[Tuple[str, int]] = None
    pos, n = 0, len(full_text)

    while pos < n:
        nl = full_text.find("\n", pos)
        line_end = nl + 1 if nl != -1 else n
        no_nl = full_text[pos:line_end].rstrip("\r\n")
        if outer_fence is not None:
            if _is_fence_closer(no_nl, *outer_fence):
                outer_fence = None
            pos = line_end
            continue
        opened = _find_fence_opener(no_nl)
        if not opened:
            pos = line_end
            continue
        prefix_txt, fch, flen, lang, same_line_rest = opened
        if flen >= 4 or lang not in TOOL_LANGS:
            if not prefix_txt:
                outer_fence = (fch, flen)
            pos = line_end
            continue

        fence_start = pos + len(prefix_txt)
        scan_from = (fence_start + no_nl[len(prefix_txt) :].find(same_line_rest)) if same_line_rest else line_end
        extracted = _extract_balanced_json_obj_or_arr(full_text, scan_from)
        fallback_close = False
        if not extracted:
            m_close_f = re.search(r"(?:^|\n)[ \t]{0,3}" + re.escape(fch) + r"{" + str(flen) + r",}[ \t]*(?:\r?\n|$)", full_text[scan_from:])
            if m_close_f:
                sl = full_text[scan_from : scan_from + m_close_f.start()].strip()
                if sl.startswith(("{", "[")):
                    extracted = (sl, scan_from + m_close_f.end())
                    fallback_close = True
        if extracted:
            raw_json, json_end = extracted
            try:
                parsed = loads_relaxed_json(raw_json)
            except Exception:
                parsed = None
            items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
            sanitized = [res for it in items if isinstance(it, dict) and (res := _sanitize_tool_item(it, canonical_map, schemas))]
            after = full_text[json_end:]
            m_close = None if fallback_close else re.match(
                r"([ \t]*(?:\r?\n[ \t]*)*)(" + re.escape(fch) + r"{" + str(flen) + r",})(?=[ \t]*(?:\r?\n|$|\S))",
                after,
            )
            if sanitized and (fallback_close or m_close or not after.strip()):
                if first_tool_pos == -1:
                    first_tool_pos = fence_start
                for fn_name, args_obj in sanitized:
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": fn_name, "arguments": json.dumps(args_obj, ensure_ascii=False)},
                        }
                    )
                pos = json_end + (m_close.end() if m_close else 0)
                continue
        outer_fence = (fch, flen)
        pos = line_end

    clean = full_text[:first_tool_pos].strip() if first_tool_pos != -1 else full_text.strip()
    if _XML_TOOL_RE.search(clean):
        def _repl(m: re.Match[str]) -> str:
            ext = _extract_balanced_json_obj_or_arr(m.group(1).strip(), 0)
            if not ext:
                return m.group(0)
            try:
                parsed = loads_relaxed_json(ext[0])
            except Exception:
                return m.group(0)
            items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
            added = 0
            for it in items:
                if isinstance(it, dict):
                    res = _sanitize_tool_item(it, canonical_map, schemas)
                    if res:
                        tool_calls.append(
                            {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": {"name": res[0], "arguments": json.dumps(res[1], ensure_ascii=False)}}
                        )
                        added += 1
            return "" if added > 0 else m.group(0)

        clean = _XML_TOOL_RE.sub(_repl, clean).strip()
    return clean, tool_calls


def detect_unparsed_tool_blocks(full_text: str, tool_calls: List[dict], declared_tools: Optional[list]) -> bool:
    if not declared_tools or tool_calls or not full_text:
        return False
    return bool(
        re.search(
            r"(?:(?:`{3}|~{3})[ \t]*(?:tool_call|tool|json_tool|function_call)\b[\s\S]{0,80}?[\{\[]|<(?:tool_call|function_call)\b[^>]*>[\s\S]{0,80}?[\{\[])",
            full_text,
            re.I,
        )
    )


def handle_truncated_tool_calls(full_text: str, clean_text: str, tool_calls: List[dict], declared_tools: Optional[list]) -> Tuple[str, int]:
    if not declared_tools or not full_text or tool_calls:
        return clean_text, 0
    if re.search(r"(?:`{3}|~{3})[ \t]*(?:tool_call|tool|json_tool|function_call)\b", full_text, re.I):
        idx = clean_text.rfind("```")
        if idx != -1:
            return clean_text[:idx].rstrip(), 1
    return clean_text, 0


class StreamSanitizer:
    """Holds back ```tool_call and <tool_call> fences cleanly during live SSE streaming."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._buf = ""
        self._outer_fence: Optional[Tuple[str, int]] = None
        self._in_tool = False
        self._in_xml_tool = False
        self._tool_spec: Tuple[str, int] = ("`", 3)
        self._emitted_tool = False
        self._suppressed: List[str] = []
        self._tool_body: List[str] = []

    def feed(self, chunk: str) -> str:
        if not self.enabled or not chunk:
            return chunk
        if self._emitted_tool:
            self._suppressed.append(chunk)
            return ""
        self._buf += chunk
        out: List[str] = []
        while "\n" in self._buf:
            idx = self._buf.find("\n")
            line = self._buf[: idx + 1]
            self._buf = self._buf[idx + 1 :]
            no_nl = line.rstrip("\r\n")
            if self._in_tool:
                self._suppressed.append(line)
                body_str = "".join(self._tool_body)
                if _is_fence_closer(no_nl, *self._tool_spec, allow_inline_tail=_has_valid_json_obj(body_str)):
                    self._in_tool = False
                    self._tool_body = []
                    self._emitted_tool = True
                else:
                    self._tool_body.append(line)
                continue
            if self._in_xml_tool:
                self._suppressed.append(line)
                if re.search(r"</(?:tool_call|function_call)>", no_nl, re.I):
                    self._in_xml_tool = False
                    self._emitted_tool = True
                continue
            if self._outer_fence is not None:
                out.append(line)
                if _is_fence_closer(no_nl, *self._outer_fence):
                    self._outer_fence = None
                continue
            if re.match(r"^[ \t]*<(?:tool_call|function_call)\b", no_nl, re.I):
                self._suppressed.append(line)
                if re.search(r"</(?:tool_call|function_call)>", no_nl, re.I):
                    self._emitted_tool = True
                else:
                    self._in_xml_tool = True
                continue
            opened = _find_fence_opener(no_nl)
            if opened:
                prefix_txt, fch, flen, lang, same = opened
                if flen == 3 and lang in TOOL_LANGS:
                    if prefix_txt:
                        out.append(prefix_txt)
                    self._in_tool = True
                    self._tool_spec = (fch, flen)
                    self._suppressed.append(line[len(prefix_txt) :])
                    self._tool_body = [same + "\n"] if same else []
                    continue
                if not prefix_txt:
                    self._outer_fence = (fch, flen)
            out.append(line)
        if not self._in_tool and not self._in_xml_tool and not self._emitted_tool and self._buf:
            m_hold = re.search(r"(?:`{1,3}|~{1,3}|(?:`{3}|~{3})[ \t]*[a-z_]{0,14}|<[a-zA-Z_/]{0,14})$", self._buf, re.I)
            if m_hold:
                head = self._buf[: m_hold.start()]
                if head:
                    out.append(head)
                self._buf = self._buf[m_hold.start() :]
            else:
                out.append(self._buf)
                self._buf = ""
        return "".join(out)

    def flush(self) -> str:
        if self._in_tool or self._in_xml_tool or self._emitted_tool:
            if self._buf:
                self._suppressed.append(self._buf)
                self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def classify_tool_necessity(user_prompt: str, tool_choice: Any, declared_tools: Optional[list]) -> ToolNecessity:
    if not declared_tools or tool_choice == "none":
        return ToolNecessity.NOT_NEEDED
    if tool_choice == "required" or (isinstance(tool_choice, dict) and tool_choice.get("function", {}).get("name")):
        return ToolNecessity.REQUIRED
    txt = str(user_prompt or "").strip()
    if not txt:
        return ToolNecessity.UNKNOWN
    has_action = bool(_ACTION_INTENT_RE.search(txt))
    if _PURE_CONCEPTUAL_RE.match(txt) and not has_action:
        return ToolNecessity.OPTIONAL
    return ToolNecessity.REQUIRED if has_action else ToolNecessity.OPTIONAL


def evaluate_refusal_guard(
    user_prompt: str,
    response_text: str,
    declared_tools: Optional[list],
    tool_choice: Any = None,
    *,
    threshold: int = 2,
    tool_calls_count: int = 0,
) -> RefusalDecision:
    necessity = classify_tool_necessity(user_prompt, tool_choice, declared_tools)
    if tool_calls_count > 0 or necessity != ToolNecessity.REQUIRED:
        return RefusalDecision("pass", necessity, 0, False, [])
    txt = str(response_text or "").strip()
    score = 0
    reasons: List[str] = []
    if _UPLOAD_OR_PASTE_RE.search(txt):
        score += 3
        reasons.append("upload_or_paste_request")
    if _NO_ACCESS_RE.search(txt):
        score += 3
        reasons.append("no_local_access_claim")
    if _UNEXECUTED_EXCUSE_RE.search(txt):
        score += 2
        reasons.append("unexecuted_action_excuse")
    if _RAW_SHELL_BLOCK_RE.search(txt):
        score += 2
        reasons.append("raw_shell_instead_of_tool")
    if _WRONG_JSON_FENCE_RE.search(txt):
        score += 3
        reasons.append("wrong_json_fence_instead_of_tool_call")
    if len(txt) > 550 and score == 0:
        score -= 2
        reasons.append("long_legitimate_prose")
    should_retry = score >= max(1, int(threshold))
    return RefusalDecision("refusal_detected" if should_retry else "legitimate_prose", necessity, score, should_retry, reasons)


class StreamRefusalBuffer:
    def __init__(self, *, enabled: bool, max_buffer_chars: int = 380, max_buffer_ms: int = 1200) -> None:
        self.enabled = bool(enabled)
        self.max_buffer_chars = max(80, int(max_buffer_chars))
        self.max_buffer_ms = max(200, int(max_buffer_ms))
        self.bypassed = not self.enabled
        self._buf: List[str] = []
        self._buf_len = 0
        self._first_ts: Optional[float] = None

    def feed(self, clean_chunk: str, user_prompt: str, declared_tools: Optional[list], tool_choice: Any) -> str:
        if not clean_chunk:
            return ""
        if self.bypassed:
            return clean_chunk
        if self._first_ts is None:
            self._first_ts = time.monotonic()
        self._buf.append(clean_chunk)
        self._buf_len += len(clean_chunk)
        combined = "".join(self._buf)
        if _TOOL_FENCE_START_RE.search(combined):
            self.bypassed = True
            self._buf.clear()
            self._buf_len = 0
            return combined
        elapsed_ms = (time.monotonic() - self._first_ts) * 1000.0
        if self._buf_len >= self.max_buffer_chars or elapsed_ms >= self.max_buffer_ms:
            dec = evaluate_refusal_guard(user_prompt, combined, declared_tools, tool_choice, threshold=2)
            if dec.should_retry:
                return ""
            self.bypassed = True
            self._buf.clear()
            self._buf_len = 0
            return combined
        return ""

    def drain_buffered(self) -> str:
        if not self._buf:
            return ""
        out = "".join(self._buf)
        self._buf.clear()
        self._buf_len = 0
        self.bypassed = True
        return out


def build_dynamic_few_shot_history(declared_tools: Optional[list]) -> List[Dict[str, str]]:
    sigs: List[Tuple[str, List[str]]] = []
    for t in declared_tools or ():
        fn = t.get("function") if isinstance(t, dict) and t.get("type") == "function" else t
        if isinstance(fn, dict) and fn.get("name"):
            req = list((fn.get("parameters") or {}).get("required") or [])
            if not req and isinstance((fn.get("parameters") or {}).get("properties"), dict):
                req = list((fn["parameters"]["properties"]).keys())[:2]
            sigs.append((str(fn["name"]).strip(), [str(k) for k in req]))
    first_nm, first_req = sigs[0] if sigs else ("read", ["filePath"])
    sample_args = {k: ("README.md" if "path" in k.lower() or "file" in k.lower() else "<value>") for k in (first_req or ["filePath"])}
    return [
        {"role": "user", "content": f"Format a ```tool_call block using `{first_nm}`."},
        {"role": "assistant", "content": f"```tool_call\n{json.dumps({'name': first_nm, 'arguments': sample_args}, ensure_ascii=False)}\n```"},
    ]


def build_corrective_tool_retry_prompt(user_request: str, declared_tools: Optional[list]) -> str:
    lines: List[str] = []
    sample = '{"name": "read", "arguments": {"filePath": "README.md"}}'
    for idx, t in enumerate(declared_tools or ()):
        fn = t.get("function") if isinstance(t, dict) and t.get("type") == "function" else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        nm = str(fn["name"]).strip()
        req = list((fn.get("parameters") or {}).get("required") or [])
        lines.append(f"- `{nm}`({', '.join(req)})")
        if idx == 0:
            sample = json.dumps({"name": nm, "arguments": {k: "<target>" for k in (req or ["filePath"])}}, ensure_ascii=False)
    return (
        "TASK: Emit ONLY Markdown ```tool_call Code Blocks matching the OpenCode tool schemas.\n"
        "Use the EXACT fence ```tool_call (NEVER ```json) and do NOT refuse or ask to upload files.\n\n"
        "Schemas:\n" + "\n".join(lines[:14]) + f"\n\nExample:\n```tool_call\n{sample}\n```\n\nRequest:\n{user_request}"
    )

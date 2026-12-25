"""Hybrid multi-provider smart session titling for OpenCode local bridges (stdlib only, Python 3.12 + 3.15)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

LOG = logging.getLogger("shared_bridge_core.smart_title")

SMART_TITLE_HOP_HEADER = "x-opencode-smart-title-hop"
_CACHE_TTL_SEC = 600.0
_CACHE_MAX_ENTRIES = 256
_COOLDOWN_SEC = 60.0

_PROVIDERS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "shelby",
        "port": 8026,
        "url": "http://127.0.0.1:8026/v1/chat/completions",
        "model": "gpt-5-3-high",
        "send_system_role": False,
        "auth": None,
    },
    {
        "id": "notegpt",
        "port": 8022,
        "url": "http://127.0.0.1:8022/v1/chat/completions",
        "model": "gateway-deepseek-v4-flash",
        "send_system_role": True,
        "auth": "Bearer " + "notegpt-local-pool",
    },
    {
        "id": "doko",
        "port": 8027,
        "url": "http://127.0.0.1:8027/v1/chat/completions",
        "model": "gpt-6-luna",
        "send_system_role": False,
        "auth": None,
    },
    {
        "id": "litellm8030",
        "port": 8030,
        "url": "http://127.0.0.1:8030/v1/chat/completions",
        "model": "openai/gpt-6.3-astra-thinking",
        "send_system_role": True,
        "auth": "Bearer litellm-8030-guest",
    },
)

_LOCK = threading.Lock()
_TITLE_CACHE: Dict[str, Tuple[float, str, str]] = {}
_PORT_COOLDOWN: Dict[int, Tuple[float, str]] = {}

_SYS_REMINDER_RE = re.compile(r"<system-reminder>[\s\S]*?</system-reminder>", re.I)
_XML_TAG_RE = re.compile(r"<[^>]{1,80}>")
_MSG_BLOCK_RE = re.compile(r"<(?:message|conversation)\b[^>]*>([\s\S]*?)</(?:message|conversation)>", re.I)
_CUR_TITLE_RE = re.compile(r"^\s*Current\s+title\s*:\s*(.+)$", re.I | re.M)
_TIMESTAMP_LINE_RE = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?\s*$", re.I)
_SESSION_REF_RE = re.compile(r"@session:[A-Za-z0-9_-]+")
_WIN_PATH_ONLY_RE = re.compile(r'^\s*["\']?[A-Za-z]:\\[^"\r\n]+["\']?\s*$')
_NOISE_LINE_RE = re.compile(
    r"^(?:here is the (?:first message|conversation(?:\s+so far)?|user message)(?:\s+of[^:\n]*)?:?|"
    r"(?:reply|respond|return|output|answer)\s+(?:with\s+)?only\s+(?:a\s+different\s+|the\s+)?title\.?|"
    r"generate\s+a\s+(?:short|concise)\s+title.*|title:?|rules:?|no explanation\.?|"
    r"current\s+title\s*:.*|first message:?|conversation:?|user message:?|"
    r"🎙️?\s*تفريغ\s+الفويس.*|⚠️?\s*تنبيه:.*|[-─═_*~]{3,}|@[A-Za-z0-9_.-]+)$",
    re.I,
)
_UI_TAG_RE = re.compile(r"</?(?:box|title|badge|row|text)(?:\s[^>]*)?>", re.I)
_PREFIX_STRIP_RE = re.compile(
    r"^(?:title|name|session\s+name|العنوان|عنوان\s+المحادثة|اسم\s+المحادثة|الاسم)\s*[:：\-]\s*",
    re.I,
)
_REFUSAL_RE = re.compile(
    r"(?:لا\s+(?:أستطيع|استطيع|يمكنني)|i\s+can(?:'|no)?t|i\s+cannot|\bsorry\b|"
    r"\[\s*image\s+omitted\s*\]|\bhttp\s+[45]\d{2}\b|\berror\b|خطأ|غير\s+متاح|غير\s+مسموح)",
    re.I,
)
_PROMPT_ECHO_RE = re.compile(
    r"(?:لخّص\s+موضوع|لخص\s+موضوع|أعطني\s+اسماً|اعطني\s+اسما|reply\s+with\s+only|اسم\s+قصير\s+ومحدد)",
    re.I,
)


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def is_smart_title_hop(headers: Any) -> bool:
    """Return True if request carries X-OpenCode-Smart-Title-Hop header (prevents recursion loops)."""
    if headers is None:
        return False
    val = ""
    try:
        if hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).strip().lower() == SMART_TITLE_HOP_HEADER:
                    val = str(v or "").strip().lower()
                    break
        elif hasattr(headers, "get"):
            val = str(headers.get(SMART_TITLE_HOP_HEADER) or headers.get("X-OpenCode-Smart-Title-Hop") or "").strip().lower()
    except Exception:
        return False
    return val in ("1", "true", "yes")


def extract_title_source_context(messages: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    """Extract clean (snippet, current_title) from OpenCode's titling prompt messages."""
    user_chunks: List[str] = []
    for m in messages or ():
        if not isinstance(m, dict):
            continue
        if str(m.get("role") or "").strip().lower() == "user":
            t = _flatten_content(m.get("content")).strip()
            if t:
                user_chunks.append(t)
    raw = "\n".join(user_chunks).strip()
    if not raw:
        return "", ""

    cur_title = ""
    cm = _CUR_TITLE_RE.search(raw)
    if cm:
        cur_title = cm.group(1).strip()

    bm = _MSG_BLOCK_RE.search(raw)
    body = bm.group(1).strip() if bm else raw
    body = _SYS_REMINDER_RE.sub(" ", body)
    body = _SESSION_REF_RE.sub(" ", body)

    raw_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    kept: List[str] = []
    path_only: List[str] = []
    for ln in raw_lines:
        clean_ln = _XML_TAG_RE.sub(" ", ln).strip()
        if not clean_ln or _TIMESTAMP_LINE_RE.match(clean_ln) or _NOISE_LINE_RE.match(clean_ln):
            continue
        if _WIN_PATH_ONLY_RE.match(clean_ln):
            path_only.append(clean_ln.strip("\"' "))
            continue
        clean_ln = re.sub(r"^[#*>`\-\s]+", "", clean_ln).strip()
        if clean_ln:
            kept.append(clean_ln)

    if not kept and path_only:
        basenames = [os.path.basename(p.rstrip("\\/")) or p for p in path_only[:3]]
        kept = ["ملفات: " + "، ".join(basenames)]

    snippet = re.sub(r"\s+", " ", " ".join(kept)).strip()
    if len(snippet) > 1200:
        snippet = snippet[:1200].rsplit(" ", 1)[0].strip()
    return snippet, cur_title


def sanitize_smart_title(raw: Any) -> Optional[str]:
    """Validate and clean model output into a single concise session name (<= 60 chars), or None."""
    if not isinstance(raw, str):
        return None
    s = _UI_TAG_RE.sub(" ", raw).strip()
    if not s:
        return None
    s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()

    for line in s.splitlines():
        cand = line.strip()
        if not cand:
            continue
        cand = re.sub(r"^(?:حاضر|بالتأكيد|sure|here is)[:：\s]*$", "", cand, flags=re.I).strip()
        if not cand:
            continue
        cand = cand.strip("*`_ \t\"'«»")
        if _TIMESTAMP_LINE_RE.match(cand):
            return None
        cand = _PREFIX_STRIP_RE.sub("", cand).strip()
        cand = re.sub(r"^(?:\d+[.)]\s+|[-•*#]+\s*)", "", cand).strip()
        cand = cand.strip("\"'«»`*_").rstrip(".،؛: ").strip()
        if not cand:
            continue
        if len(cand) < 2:
            return None
        if _TIMESTAMP_LINE_RE.match(cand):
            return None
        if cand.lower().startswith("@session:"):
            return None
        if _REFUSAL_RE.search(cand) or _PROMPT_ECHO_RE.search(cand):
            return None
        if not re.search(r"[\w\u0600-\u06FF]", cand):
            return None
        cand = re.sub(r"\s+", " ", cand).strip()
        if len(cand) > 60:
            cut = cand[:60].rsplit(" ", 1)[0].strip()
            cand = cut if len(cut) >= 8 else cand[:60].strip()
        return cand or None
    return None


def generate_clean_fallback_title(messages: Sequence[Dict[str, Any]], default_title: str = "Workspace Chat") -> str:
    """Clean 0ms fallback that skips timestamps, @session refs, and voice boilerplate."""
    snippet, _ = extract_title_source_context(messages)
    if not snippet:
        return default_title
    words = snippet.split()[:6]
    cand = sanitize_smart_title(" ".join(words))
    return cand or default_title


def clear_smart_title_cache() -> None:
    with _LOCK:
        _TITLE_CACHE.clear()


def clear_smart_title_cooldowns() -> None:
    with _LOCK:
        _PORT_COOLDOWN.clear()


def _default_http_post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=max(0.5, float(timeout))) as resp:
            return int(getattr(resp, "status", 200) or 200), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return int(exc.code), body


def _build_outbound_messages(provider: Dict[str, Any], snippet: str, cur_title: str) -> List[Dict[str, str]]:
    sys_rule = (
        "You generate concise 3-5 word conversation names matching the user's language "
        "(Arabic when Arabic, English when English). "
        "Never call any tools, bash, python, read_file, list_skills, or sandbox — "
        "reply with the short session name text only, one line, no quotes, no punctuation."
    )
    user_body = (
        "لخّص موضوع المحادثة التالية في اسم قصير ومحدد "
        "(3 إلى 5 كلمات بنفس لغة المستخدم، بدون علامات تنصيص أو شرح):\n\n"
        f"<context>\n{snippet}\n</context>"
    )
    if cur_title:
        user_body += f"\nتجنب تكرار الاسم الحالي: {cur_title}"
    if provider.get("send_system_role"):
        return [
            {"role": "system", "content": sys_rule},
            {"role": "user", "content": user_body},
        ]
    return [{"role": "user", "content": f"{sys_rule}\n\n{user_body}"}]


def _extract_reply_text(raw_body: str) -> str:
    obj = json.loads(raw_body)
    if isinstance(obj, dict) and obj.get("error"):
        raise RuntimeError(str(obj["error"]))
    choices = obj.get("choices") or []
    if not choices:
        return ""
    msg = (choices[0] or {}).get("message") or {}
    return _flatten_content(msg.get("content"))


def generate_smart_title_hybrid(
    messages: Sequence[Dict[str, Any]],
    *,
    skip_ports: Iterable[int] = (),
    fallback_fn: Optional[Callable[[Sequence[Dict[str, Any]]], str]] = None,
    default_title: str = "Workspace Chat",
    timeout_per_hop: float = 10.0,
    total_budget: float = 22.0,
    http_post: Optional[Callable[[str, Dict[str, str], Dict[str, Any], float], Tuple[int, str]]] = None,
    return_meta: bool = False,
) -> Any:
    """Resolve a smart session name across local providers with failover, caching, and 0ms fallback."""
    t0 = time.monotonic()

    def _safe_fallback() -> str:
        if callable(fallback_fn):
            try:
                fb = sanitize_smart_title(str(fallback_fn(messages) or ""))
                if fb:
                    return fb
            except Exception:
                pass
        return generate_clean_fallback_title(messages, default_title=default_title)

    enabled = str(os.environ.get("OPENCODE_SMART_TITLE_ENABLED", "1")).strip().lower()
    if enabled in ("0", "false", "no", "off"):
        fb = _safe_fallback()
        meta = {"source": "disabled", "provider": None, "port": None, "model": None, "elapsed_ms": int((time.monotonic() - t0) * 1000), "attempts": []}
        return (fb, meta) if return_meta else fb

    snippet, cur_title = extract_title_source_context(messages)
    if not snippet:
        fb = _safe_fallback()
        meta = {"source": "fallback", "provider": None, "port": None, "model": None, "elapsed_ms": int((time.monotonic() - t0) * 1000), "attempts": ["empty_context"]}
        return (fb, meta) if return_meta else fb

    cache_key = hashlib.sha256(f"{snippet}|{cur_title}".encode("utf-8", errors="replace")).hexdigest()
    now_mono = time.monotonic()
    with _LOCK:
        cached = _TITLE_CACHE.get(cache_key)
        if cached and (now_mono - cached[0]) < _CACHE_TTL_SEC:
            meta = {"source": "cache", "provider": cached[2], "port": None, "model": None, "elapsed_ms": int((time.monotonic() - t0) * 1000), "attempts": []}
            return (cached[1], meta) if return_meta else cached[1]
        elif cached:
            _TITLE_CACHE.pop(cache_key, None)

    skip_set = {int(p) for p in (skip_ports or ()) if p is not None}
    poster = http_post or _default_http_post
    attempts: List[str] = []

    for prov in _PROVIDERS:
        port = int(prov["port"])
        if port in skip_set:
            attempts.append(f"{prov['id']}:{port}:skipped_self")
            continue
        with _LOCK:
            cd = _PORT_COOLDOWN.get(port)
            if cd and (time.monotonic() - cd[0]) < _COOLDOWN_SEC:
                attempts.append(f"{prov['id']}:{port}:cooldown({cd[1]})")
                continue

        remaining = total_budget - (time.monotonic() - t0)
        if remaining <= 0.4:
            attempts.append("budget_exhausted")
            break
        hop_timeout = min(float(timeout_per_hop), float(remaining))

        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "X-OpenCode-Smart-Title-Hop": "1",
        }
        if prov.get("auth"):
            headers["Authorization"] = str(prov["auth"])
        payload: Dict[str, Any] = {
            "model": prov["model"],
            "messages": _build_outbound_messages(prov, snippet, cur_title),
            "stream": False,
            "max_tokens": 48,
        }

        try:
            status_code, body_txt = poster(prov["url"], headers, payload, hop_timeout)
            if status_code >= 400:
                reason = f"http_{status_code}"
                attempts.append(f"{prov['id']}:{port}:{reason}")
                if status_code in (409, 418) or status_code >= 500:
                    with _LOCK:
                        _PORT_COOLDOWN[port] = (time.monotonic(), reason)
                continue
            raw_reply = _extract_reply_text(body_txt)
            clean = sanitize_smart_title(raw_reply)
            if not clean:
                attempts.append(f"{prov['id']}:{port}:invalid_reply")
                continue
            with _LOCK:
                if len(_TITLE_CACHE) >= _CACHE_MAX_ENTRIES:
                    oldest_key = min(_TITLE_CACHE.items(), key=lambda kv: kv[1][0])[0]
                    _TITLE_CACHE.pop(oldest_key, None)
                _TITLE_CACHE[cache_key] = (time.monotonic(), clean, str(prov["id"]))
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            LOG.info("smart_title_ok provider=%s port=%d ms=%d title=%r", prov["id"], port, elapsed_ms, clean)
            meta = {"source": "live", "provider": prov["id"], "port": port, "model": prov["model"], "elapsed_ms": elapsed_ms, "attempts": attempts}
            return (clean, meta) if return_meta else clean
        except Exception as exc:
            err_tag = type(exc).__name__
            attempts.append(f"{prov['id']}:{port}:{err_tag}")
            with _LOCK:
                _PORT_COOLDOWN[port] = (time.monotonic(), err_tag)
            continue

    fb = _safe_fallback()
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    LOG.info("smart_title_fallback ms=%d title=%r attempts=%s", elapsed_ms, fb, attempts)
    meta = {"source": "fallback", "provider": None, "port": None, "model": None, "elapsed_ms": elapsed_ms, "attempts": attempts}
    return (fb, meta) if return_meta else fb

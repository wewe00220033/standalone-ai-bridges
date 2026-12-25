# -*- coding: utf-8 -*-
"""
====================================================================================================
📱 ChatGPT Shelby Unified Engine — shelby_chat.py (Android Mobile API + Vision + Live Stream)
====================================================================================================
النسخة الموحدة والشاملة لمزود ChatGPT Shelby (بوابة تطبيق أندرويد: android.chat.openai.com)
الدمج الكامل من:
  - ChatGPT_gpt_gpt_shelby_copy_2_.py (مصادقة Sentinel + التوكن الثابت + الكوكيز)
  - ChatGPT_shelby_vision.py (تحليل وقراءة الصور عبر رفع الروابط المباشرة)

المميزات المضافة والمحدثة:
  1. البث الحي اللحظي الحقيقي (Real-time Live SSE Streaming) على الشاشة، --stream-json، و Python API
  2. دعم موديلات شلبي الأربعة (gpt-5-3-high, gpt-5-3-mini, gpt-5.3-instant, gpt-5-3-pro) + تراجع تلقائي
  3. دعم قراءة الصور المحلية (رفع تلقائي مع بدائل: tmpfiles.org -> catbox.moe -> 0x0.st) أو الروابط المباشرة
  4. محادثات متعددة الأدوار (Multi-Turn) مع تمرير السياق وحفظ chat_history.json ودعم --resume
  5. الالتزام بالحد الأقصى الآمن 1500 سطر افتراضياً من ملف chat_send.txt (قابل للتخصيص بـ --max-lines)
  6. واجهة Python API نظيفة للاستيراد المباشر (stream_ask, ask, analyze_vision, get_models)
====================================================================================================
"""

from __future__ import annotations

import argparse
import codecs
from dataclasses import dataclass, field
import json
import os
import pathlib
import random
import shlex
import sys
import time
from typing import Any, Callable, Iterator
import uuid

import requests

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

try:
    from colorama import Fore, Style, init as _colorama_init

    _colorama_init(autoreset=True)
except ImportError:
    class _NoColor:
        def __getattr__(self, _: str) -> str:
            return ""

    Fore = Style = _NoColor()


BASE_DIR = pathlib.Path(__file__).resolve().parent
BASE_URL = "https://android.chat.openai.com"
DEFAULT_MODEL = "gpt-5-3-high"
FALLBACK_MODEL = "gpt-5-3-mini"
DEFAULT_MAX_LINES = 1500
SAFE_MAX_CHARS_WARNING = 70000

# ======================================================================
# 🔑 بيانات التطبيق والتوكن الثابت والكوكيز (من مصدر شلبي المعتمد)
# ======================================================================
def _load_shelby_secrets() -> tuple[str, str]:
    token = os.environ.get("SHELBY_PLAY_INTEGRITY_TOKEN", "").strip()
    cookies = os.environ.get("SHELBY_COOKIES", "").strip()
    if token and cookies:
        return token, cookies
    secrets_path = pathlib.Path(__file__).resolve().parent / "shelby_secrets.local.json"
    try:
        data = json.loads(secrets_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if not token:
                token = str(data.get("play_integrity_token") or "").strip()
            if not cookies:
                cookies = str(data.get("cookies") or "").strip()
    except (OSError, ValueError, TypeError):
        pass
    return token, cookies


PLAY_INTEGRITY_TOKEN, COOKIES = _load_shelby_secrets()

USER_AGENT = "ChatGPT/1.2027.000 (Android 12; SM-M315F; build 2700000)"

SHELBY_DEVICE_PROFILES: list[dict[str, str]] = [
    {"name": "Samsung M31s Android 12", "ua": "ChatGPT/1.2027.000 (Android 12; SM-M315F; build 2700000)"},
    {"name": "Samsung S23 Ultra Android 13", "ua": "ChatGPT/1.2027.000 (Android 13; SM-S918B; build 2700012)"},
    {"name": "Samsung S24 Ultra Android 14", "ua": "ChatGPT/1.2027.000 (Android 14; SM-S928B; build 2700024)"},
    {"name": "Google Pixel 7 Android 14", "ua": "ChatGPT/1.2027.000 (Android 14; Pixel 7; build 2700019)"},
    {"name": "Google Pixel 8 Pro Android 15", "ua": "ChatGPT/1.2027.000 (Android 15; Pixel 8 Pro; build 2700031)"},
    {"name": "Xiaomi Redmi Note 13 Android 14", "ua": "ChatGPT/1.2027.000 (Android 14; 23117RA68G; build 2700015)"},
    {"name": "OnePlus 12 Android 14", "ua": "ChatGPT/1.2027.000 (Android 14; CPH2581; build 2700028)"},
    {"name": "Samsung A54 Android 14", "ua": "ChatGPT/1.2027.000 (Android 14; SM-A546E; build 2700021)"},
]
_ACCEPT_LANGUAGES: tuple[str, ...] = ("en-US,en;q=0.9", "ar-EG,ar;q=0.9,en-US;q=0.8", "en-GB,en;q=0.9")


def generate_dynamic_shelby_profile(prev_ua: str | None = None) -> dict[str, str]:
    """اختيار بصمة جهاز أندرويد و User-Agent مختلفة ديناميكياً في كل طلب."""
    candidates = [p for p in SHELBY_DEVICE_PROFILES if p["ua"] != prev_ua] or SHELBY_DEVICE_PROFILES
    picked = dict(random.choice(candidates))
    picked["accept_language"] = random.choice(_ACCEPT_LANGUAGES)
    return picked

# ======================================================================
# 🧠 سجل موديلات شلبي المؤكدة
# ======================================================================
SHELBY_MODELS: dict[str, dict[str, Any]] = {
    "gpt-5-3-high": {
        "display_name": "GPT-5.3 High (GPT-6 Reasoning)",
        "fallback": "gpt-5-3-mini",
        "capabilities": ("chat", "reasoning", "code", "web_search", "url_browse", "vision_via_url"),
    },
    "gpt-5-3-mini": {
        "display_name": "GPT-5.3 Mini",
        "fallback": "gpt-5-3-high",
        "capabilities": ("chat", "reasoning", "code", "web_search", "vision_via_url"),
    },
    "gpt-5.3-instant": {
        "display_name": "GPT-5.3 Instant",
        "fallback": "gpt-5-3-high",
        "capabilities": ("chat", "code", "web_search", "vision_via_url"),
    },
    "gpt-5-3-pro": {
        "display_name": "GPT-5.3 Pro",
        "fallback": "gpt-5-3-high",
        "capabilities": ("chat", "reasoning", "code", "web_search", "vision_via_url"),
    },
}

MODEL_ALIASES: dict[str, str] = {
    "high": "gpt-5-3-high",
    "gpt-6": "gpt-5-3-high",
    "mini": "gpt-5-3-mini",
    "instant": "gpt-5.3-instant",
    "gpt-5-3-instant": "gpt-5.3-instant",
    "pro": "gpt-5-3-pro",
}


class ShelbyError(RuntimeError):
    """خطأ منظم عند فشل المصادقة أو رفع الصور أو الاتصال بشلبي."""

    def __init__(self, category: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.category = category
        self.message = message
        self.status_code = status_code


@dataclass
class Config:
    """إعدادات تشغيل شلبي الموحدة."""

    model: str = DEFAULT_MODEL
    fallback_model: str = FALLBACK_MODEL

    image_inputs: list[str] = field(default_factory=list)
    file_inputs: list[str] = field(default_factory=list)

    input_file: str = "chat_send.txt"
    output_file: str = "chat_reply.txt"
    history_file: str = "chat_history.json"
    resume_session: bool = False

    max_lines: int | None = DEFAULT_MAX_LINES
    max_chars: int | None = None

    timeout_seconds: int = 120
    proxy: str | None = None
    rotate_per_turn: bool = True
    quiet: bool = False
    json_output: bool = False
    stream_json: bool = False
    save_files: bool = True

    cookies: str = COOKIES
    play_integrity_token: str = PLAY_INTEGRITY_TOKEN


# ======================================================================
# 🛠️ أدوات المساعدة، حل الموديلات، ورفع الصور والملفات
# ======================================================================
def get_all_models() -> list[dict[str, Any]]:
    """إرجاع قائمة موديلات شلبي المدعومة كقائمة قواميس للـ API."""
    return [
        {"id": k, "display_name": v["display_name"], "fallback": v["fallback"], "capabilities": list(v["capabilities"])}
        for k, v in SHELBY_MODELS.items()
    ]


def resolve_model_name(name: str) -> str:
    """تحويل الاختصارات والأسماء البديلة إلى المعرف الرسمي للموديل."""
    clean = (name or DEFAULT_MODEL).strip()
    return MODEL_ALIASES.get(clean.lower(), clean)


def generate_device_id() -> str:
    """توليد معرف جهاز رقمي عشوائي متوافق مع تطبيق الأندرويد."""
    return str(random.randint(10**19, 10**20 - 1))


def _pick_proxy(proxy_spec: str | None) -> str | None:
    if not proxy_spec:
        return None
    items = [p.strip() for p in proxy_spec.split(",") if p.strip()]
    return random.choice(items) if items else None


def create_session(proxy: str | None = None) -> requests.Session:
    """إنشاء جلسة requests مع Keep-Alive وبروكسي اختياري (أو قائمة بروكسيات دوارة)."""
    s = requests.Session()
    picked = _pick_proxy(proxy)
    if picked:
        s.proxies.update({"http": picked, "https": picked})
    return s


def resolve_file_path(path_str: str, label: str = "الملف") -> pathlib.Path | None:
    """التحقق من وجود الملف مع دعم المسارات النسبية والمطلقة."""
    if not path_str:
        return None
    raw = path_str.strip().strip('"').strip("'").strip()
    p = pathlib.Path(raw).expanduser()
    if not p.is_absolute():
        cand = BASE_DIR / p
        if cand.exists():
            p = cand
    if not p.exists() or not p.is_file():
        print(f"{Fore.RED}❌ تعذر العثور على {label}: {p}{Style.RESET_ALL}")
        return None
    return p


def upload_local_image(file_path_str: str, session: requests.Session | None = None, quiet: bool = False) -> str:
    """
    رفع صورة محلية للحصول على رابط مباشر مع بدائل تلقائية:
    1. tmpfiles.org
    2. catbox.moe
    3. 0x0.st
    """
    p = resolve_file_path(file_path_str, "الصورة")
    if not p:
        raise FileNotFoundError(f"تعذر العثور على الصورة: {file_path_str}")

    close_after = False
    if session is None:
        session = create_session()
        close_after = True

    if not quiet:
        print(f"{Fore.YELLOW}📤 جاري رفع الصورة ({p.name})...{Style.RESET_ALL}")

    raw_bytes = p.read_bytes()
    errors: list[str] = []

    try:
        # 1. tmpfiles.org
        try:
            r = session.post("https://tmpfiles.org/api/v1/upload", files={"file": (p.name, raw_bytes)}, timeout=25)
            if r.status_code == 200:
                url = r.json().get("data", {}).get("url", "")
                if url:
                    direct = url.replace("tmpfiles.org/", "tmpfiles.org/dl/")
                    if not quiet:
                        print(f"{Fore.GREEN}✅ تم الرفع (tmpfiles): {Fore.CYAN}{direct}{Style.RESET_ALL}")
                    return direct
            errors.append(f"tmpfiles HTTP {r.status_code}")
        except Exception as exc:
            errors.append(f"tmpfiles: {exc}")

        # 2. catbox.moe
        try:
            r = session.post(
                "https://catbox.moe/user/api.php",
                data={"reqtype": "fileupload"},
                files={"fileToUpload": (p.name, raw_bytes)},
                timeout=25,
            )
            if r.status_code == 200 and r.text.strip().startswith("http"):
                direct = r.text.strip()
                if not quiet:
                    print(f"{Fore.GREEN}✅ تم الرفع (catbox): {Fore.CYAN}{direct}{Style.RESET_ALL}")
                return direct
            errors.append(f"catbox HTTP {r.status_code}")
        except Exception as exc:
            errors.append(f"catbox: {exc}")

        # 3. 0x0.st
        try:
            r = session.post("https://0x0.st", files={"file": (p.name, raw_bytes)}, timeout=25)
            if r.status_code == 200 and r.text.strip().startswith("http"):
                direct = r.text.strip()
                if not quiet:
                    print(f"{Fore.GREEN}✅ تم الرفع (0x0.st): {Fore.CYAN}{direct}{Style.RESET_ALL}")
                return direct
            errors.append(f"0x0.st HTTP {r.status_code}")
        except Exception as exc:
            errors.append(f"0x0.st: {exc}")

        raise ShelbyError("upload_failed", f"فشل رفع الصورة عبر كل الخوادم: {'; '.join(errors)}")
    finally:
        if close_after:
            session.close()


def get_chat_requirements(
    device_id: str,
    session: requests.Session,
    cookies: str = COOKIES,
    user_agent: str = USER_AGENT,
    accept_language: str = "en-US,en;q=0.9",
    timeout: int = 15,
) -> str:
    """استخراج chat_requirement_token من endpoint السنتينل."""
    url = f"{BASE_URL}/backend-api/sentinel/chat-requirements"
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
        "Accept-Language": accept_language,
        "Content-Type": "application/json",
        "oai-package-name": "com.Modderme",
        "oai-client-type": "android",
        "oai-device-id": device_id,
        "chatgpt-account-id": device_id,
        "Cookie": cookies,
    }
    try:
        resp = session.post(url, json={}, headers=headers, timeout=timeout)
    except requests.Timeout as exc:
        raise ShelbyError("timeout", f"انتهت مهلة sentinel/chat-requirements: {exc}") from exc
    except requests.RequestException as exc:
        raise ShelbyError("provider_unavailable", f"خطأ شبكة في chat-requirements: {exc}") from exc

    if resp.status_code == 200:
        tok = resp.json().get("token")
        if tok:
            return str(tok)
    raise ShelbyError(
        "auth_expired",
        f"فشل الحصول على Chat Requirements Token (HTTP {resp.status_code}) — قد تحتاج تحديث الكوكيز.",
        resp.status_code,
    )


# ======================================================================
# ⚡ محرك البث اللحظي الحقيقي لـ OpenAI Android SSE (Live Stream)
# ======================================================================
def _apply_sse_json_patch(
    data: dict[str, Any],
    current_text: str,
    meta: dict[str, str | None],
) -> tuple[str, str]:
    """
    تحليل أحداث SSE الخاصة بـ ChatGPT Android بدقة وإرجاع (delta_text, updated_full_text).
    يدعم:
      - رسالة التهيئة / الرد النهائي واستخراج conversation_id و message_id
      - عمليات patch (append / replace) على /message/content/parts/0
      - أحداث v النصية المباشرة (V_STRING)
    """
    msg = data.get("message")
    if not msg and isinstance(data.get("v"), dict):
        msg = data["v"].get("message")
        if data["v"].get("conversation_id"):
            meta["conversation_id"] = str(data["v"]["conversation_id"])

    if isinstance(msg, dict):
        if msg.get("id") and msg.get("author", {}).get("role") == "assistant":
            meta["assistant_message_id"] = str(msg["id"])
        role = msg.get("author", {}).get("role", "")
        if role == "assistant":
            parts = msg.get("content", {}).get("parts", [])
            if parts and isinstance(parts[0], str) and parts[0]:
                new_val = parts[0]
                if new_val.startswith(current_text):
                    return new_val[len(current_text):], new_val
                return new_val, new_val
        return "", current_text

    if data.get("conversation_id"):
        meta["conversation_id"] = str(data["conversation_id"])

    ops: list[dict[str, Any]] = []
    if data.get("o") in ("append", "replace") and "p" in data:
        ops = [data]
    elif data.get("o") == "patch" and isinstance(data.get("v"), list):
        ops = [op for op in data["v"] if isinstance(op, dict)]
    elif isinstance(data.get("v"), list):
        ops = [op for op in data["v"] if isinstance(op, dict)]

    delta_acc: list[str] = []
    updated = current_text
    for op in ops:
        if op.get("p") != "/message/content/parts/0":
            continue
        op_type = op.get("o")
        val = op.get("v", "")
        if not isinstance(val, str):
            continue
        if op_type == "append":
            delta_acc.append(val)
            updated += val
        elif op_type == "replace":
            if val.startswith(updated):
                delta_acc.append(val[len(updated):])
            else:
                delta_acc.append(val)
            updated = val

    if delta_acc:
        return "".join(delta_acc), updated

    if isinstance(data.get("v"), str) and "o" not in data and "message" not in data and "type" not in data:
        v_str = data["v"]
        return v_str, updated + v_str

    return "", updated


def _iter_shelby_sse(
    session: requests.Session,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: int,
) -> Iterator[tuple[str, Any]]:
    """
    قراءة تدفق SSE لحظياً من android.chat.openai.com مع incremental UTF-8 decoding.
    تُرجع أحداث: ("delta", str), ("meta", dict), ("http_error", str)
    """
    stream_hdrs = {**headers, "Accept-Encoding": "identity"}
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    full_text = ""
    meta: dict[str, str | None] = {"conversation_id": None, "assistant_message_id": None}

    with session.post(url, json=payload, headers=stream_hdrs, stream=True, timeout=timeout_seconds) as resp:
        if resp.status_code not in (200, 201):
            err_body = resp.text[:300]
            yield ("http_error", f"{resp.status_code}:{err_body}")
            return

        for raw_chunk in resp.iter_content(chunk_size=None):
            if not raw_chunk:
                continue
            buf += decoder.decode(raw_chunk, final=False)
            lines = buf.split("\n")
            buf = lines.pop()

            for line in lines:
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                raw_data = line[5:].strip()
                if raw_data == "[DONE]":
                    yield ("meta", meta)
                    return
                try:
                    data = json.loads(raw_data)
                except Exception:
                    continue
                if isinstance(data, dict):
                    delta, full_text = _apply_sse_json_patch(data, full_text, meta)
                    if delta:
                        yield ("delta", delta)

        buf += decoder.decode(b"", final=True)
        if buf.strip().startswith("data:"):
            raw_tail = buf.strip()[5:].strip()
            if raw_tail and raw_tail != "[DONE]":
                try:
                    data = json.loads(raw_tail)
                    if isinstance(data, dict):
                        delta, full_text = _apply_sse_json_patch(data, full_text, meta)
                        if delta:
                            yield ("delta", delta)
                except Exception:
                    pass
        yield ("meta", meta)


def _prepare_prompt_with_attachments(
    prompt: str,
    cfg: Config,
    session: requests.Session,
) -> str:
    """دمج روابط الصور (سواء URL مباشر أو رفع محلي) ومحتوى الملفات المرفقة في البرومبت."""
    sections: list[str] = []
    img_urls: list[str] = []

    for img in cfg.image_inputs:
        if img.startswith(("http://", "https://")):
            img_urls.append(img)
        else:
            img_urls.append(upload_local_image(img, session=session, quiet=cfg.quiet or cfg.json_output or cfg.stream_json))

    if img_urls:
        links_block = "\n".join(f"- {u}" for u in img_urls)
        sections.append(f"افحص واقرأ محتوى الصور الموجودة في الروابط التالية بدقة عالية:\n{links_block}")

    for fp in cfg.file_inputs:
        p = resolve_file_path(fp, "الملف المرفق")
        if p:
            content = p.read_text(encoding="utf-8", errors="replace")
            sections.append(f"--- محتوى الملف ({p.name}) ---\n{content}\n--- نهاية الملف ---")

    if sections:
        return "\n\n".join(sections) + f"\n\nالمطلوب:\n{prompt}"
    return prompt


def iter_shelby_stream(
    prompt_text: str,
    cfg: Config,
    session: requests.Session,
    device_id: str | None = None,
    session_id: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    conversation_id: str | None = None,
    parent_message_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    """
    مولّد البث اللحظي الحقيقي لـ ChatGPT Shelby:
      - يدعم Multi-Turn عبر إرجاع conversation_id و parent_message_id مع تمرير سياق احتياطي
      - يدعم التراجع التلقائي (Auto-Fallback) بين موديلات شلبي عند الفشل
    """
    t0 = time.perf_counter()
    if cfg.rotate_per_turn:
        dyn_prof = generate_dynamic_shelby_profile()
        device_id = generate_device_id()
        session_id = str(uuid.uuid4())
        conversation_id = None
        parent_message_id = None
    else:
        dyn_prof = {"name": "Default M31s", "ua": USER_AGENT, "accept_language": "en-US,en;q=0.9"}
        device_id = device_id or generate_device_id()
        session_id = session_id or str(uuid.uuid4())
    current_history = list(history_messages or [])

    final_prompt = _prepare_prompt_with_attachments(prompt_text, cfg, session)
    if len(final_prompt) > SAFE_MAX_CHARS_WARNING and not (cfg.quiet or cfg.json_output or cfg.stream_json):
        print(f"{Fore.YELLOW}⚠️ تنبيه: طول النص ({len(final_prompt):,} حرف) يقترب من سقف OpenAI (~75,000 حرف / HTTP 413).{Style.RESET_ALL}")

    req_token = get_chat_requirements(
        device_id,
        session,
        cookies=cfg.cookies,
        user_agent=dyn_prof["ua"],
        accept_language=dyn_prof["accept_language"],
    )
    sentinel_payload = {
        "bot_token": {
            "play_integrity_token": cfg.play_integrity_token,
            "chat_requirement_token": req_token,
        }
    }

    # بناء مصفوفة الرسائل (سواء استكمال من conversation_id أو سياق مضمّن للزائر)
    api_messages: list[dict[str, Any]] = []
    if current_history and not conversation_id:
        for h in current_history:
            api_messages.append({
                "id": str(uuid.uuid4()),
                "author": {"role": h.get("role", "user")},
                "content": {"parts": [h.get("content", "")], "content_type": "text"},
                "status": "finished_successfully",
                "recipient": "all",
            })

    api_messages.append({
        "id": str(uuid.uuid4()),
        "author": {"role": "user"},
        "content": {"parts": [final_prompt], "content_type": "text"},
        "status": "finished_successfully",
        "recipient": "all",
        "metadata": {
            "is_visually_hidden_from_conversation": False,
            "exclude_after_next_user_message": False,
        },
    })

    # سلسلة الموديلات مع Auto-Fallback
    primary = resolve_model_name(cfg.model)
    candidates: list[str] = [primary]
    fb = SHELBY_MODELS.get(primary, {}).get("fallback") or cfg.fallback_model
    if fb and fb not in candidates:
        candidates.append(fb)
    if DEFAULT_MODEL not in candidates:
        candidates.append(DEFAULT_MODEL)

    headers = {
        "User-Agent": dyn_prof["ua"],
        "Accept": "text/event-stream,application/json",
        "Accept-Language": dyn_prof["accept_language"],
        "Content-Type": "application/json",
        "x-sentinel-payload": json.dumps(sentinel_payload),
        "x-oai-convo-session-id": session_id,
        "oai-device-id": device_id,
        "chatgpt-account-id": device_id,
        "Cookie": cfg.cookies,
    }

    last_err = "لم يرجع السيرفر استجابة — قد تحتاج تحديث الكوكيز أو التوكن."
    for idx, cand_model in enumerate(candidates):
        if idx > 0:
            yield {"event": "fallback", "from_model": candidates[idx - 1], "to_model": cand_model, "reason": last_err}

        payload: dict[str, Any] = {
            "action": "next",
            "messages": api_messages,
            "model": cand_model,
            "supported_encodings": ["v1"],
            "supports_buffering": True,
            "timezone": "Africa/Cairo",
            "timezone_offset_min": -180,
            "stream": True,
        }
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if parent_message_id:
            payload["parent_message_id"] = parent_message_id

        chunks: list[str] = []
        resp_meta: dict[str, str | None] = {}
        err_msg: str | None = None

        try:
            for ev_type, ev_val in _iter_shelby_sse(session, f"{BASE_URL}/backend-api/f/conversation", headers, payload, cfg.timeout_seconds):
                if ev_type == "http_error":
                    err_msg = f"HTTP {ev_val}"
                    break
                if ev_type == "meta":
                    resp_meta = ev_val
                elif ev_type == "delta":
                    chunks.append(ev_val)
                    yield {"event": "delta", "delta": ev_val, "model": cand_model, "session_id": session_id}
        except Exception as exc:
            err_msg = str(exc)

        full_text = "".join(chunks).strip()
        if full_text and not err_msg:
            new_cid = resp_meta.get("conversation_id") or conversation_id
            new_mid = resp_meta.get("assistant_message_id") or parent_message_id
            current_history.append({"role": "user", "content": final_prompt})
            current_history.append({"role": "assistant", "content": full_text})

            if cfg.save_files:
                out_p = pathlib.Path(cfg.output_file) if pathlib.Path(cfg.output_file).is_absolute() else (BASE_DIR / cfg.output_file)
                try:
                    out_p.write_text(full_text, encoding="utf-8")
                except Exception:
                    pass
                hist_p = pathlib.Path(cfg.history_file) if pathlib.Path(cfg.history_file).is_absolute() else (BASE_DIR / cfg.history_file)
                try:
                    hist_p.write_text(
                        json.dumps(
                            {
                                "sessionId": session_id,
                                "deviceId": device_id,
                                "conversationId": new_cid,
                                "parentMessageId": new_mid,
                                "model": cand_model,
                                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "turns_count": len(current_history) // 2,
                                "messages": current_history,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass

            yield {
                "event": "done",
                "text": full_text,
                "model": cand_model,
                "session_id": session_id,
                "device_id": device_id,
                "profile": dyn_prof["name"],
                "user_agent": dyn_prof["ua"],
                "conversation_id": new_cid,
                "parent_message_id": new_mid,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "history": current_history,
            }
            return

        last_err = err_msg or "استجابة فارغة من السيرفر"

    yield {"event": "error", "message": last_err}


# ======================================================================
# 🔌 واجهة Python API القابلة للاستيراد + Live Stream
# ======================================================================
def stream_ask(
    messages: list[dict[str, str]] | str,
    model: str = DEFAULT_MODEL,
    image_inputs: list[str] | None = None,
    file_inputs: list[str] | None = None,
    session_id: str | None = None,
    timeout_seconds: int = 120,
    proxy: str | None = None,
    rotate_per_turn: bool = True,
) -> Iterator[dict[str, Any]]:
    """واجهة البث اللحظي لـ ChatGPT Shelby (Generator يبث كل delta فور وصوله)."""
    if isinstance(messages, str):
        prompt_text = messages
        hist: list[dict[str, Any]] = []
    else:
        prompt_text = messages[-1]["content"] if messages else ""
        hist = [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in messages[:-1]]

    cfg = Config(
        model=model,
        image_inputs=list(image_inputs or []),
        file_inputs=list(file_inputs or []),
        timeout_seconds=timeout_seconds,
        proxy=proxy,
        rotate_per_turn=rotate_per_turn,
        quiet=True,
        save_files=False,
    )
    s = create_session(proxy=proxy)
    try:
        for ev in iter_shelby_stream(prompt_text, cfg, s, session_id=session_id, history_messages=hist):
            if ev["event"] == "error":
                raise ShelbyError("provider_unavailable", ev["message"])
            if ev["event"] == "done":
                yield {k: v for k, v in ev.items() if k != "history"}
            else:
                yield ev
    finally:
        s.close()


def ask(
    messages: list[dict[str, str]] | str,
    model: str = DEFAULT_MODEL,
    image_inputs: list[str] | None = None,
    file_inputs: list[str] | None = None,
    session_id: str | None = None,
    timeout_seconds: int = 120,
    proxy: str | None = None,
    rotate_per_turn: bool = True,
    stream: bool = False,
    on_delta: Callable[[str], None] | None = None,
) -> dict[str, Any] | Iterator[dict[str, Any]]:
    """استدعاء برمجي لشلبي يدعم الرد الكامل أو Live Stream عبر stream=True / on_delta."""
    gen = stream_ask(
        messages=messages,
        model=model,
        image_inputs=image_inputs,
        file_inputs=file_inputs,
        session_id=session_id,
        timeout_seconds=timeout_seconds,
        proxy=proxy,
        rotate_per_turn=rotate_per_turn,
    )
    if stream:
        return gen

    done_payload: dict[str, Any] | None = None
    for ev in gen:
        if ev["event"] == "delta" and on_delta:
            on_delta(ev["delta"])
        elif ev["event"] == "done":
            done_payload = ev
    if not done_payload:
        raise ShelbyError("provider_unavailable", "لم يتم استلام رد من شلبي")
    return {
        "text": done_payload["text"],
        "model": done_payload["model"],
        "session_id": done_payload["session_id"],
        "device_id": done_payload.get("device_id"),
        "profile": done_payload.get("profile"),
        "user_agent": done_payload.get("user_agent"),
        "conversation_id": done_payload.get("conversation_id"),
        "latency_ms": done_payload["latency_ms"],
    }


def analyze_vision(
    image_input: str,
    question: str = "افحص هذه الصورة واشرح بالتفصيل ماذا ترى داخلها واقرأ أي نصوص بها.",
    model: str = DEFAULT_MODEL,
    stream: bool = False,
    on_delta: Callable[[str], None] | None = None,
) -> dict[str, Any] | Iterator[dict[str, Any]]:
    """تحليل الصور عبر شلبي (رابط مباشر أو مسار محلي يُرفع تلقائياً)."""
    return ask(question, model=model, image_inputs=[image_input], stream=stream, on_delta=on_delta)


# ======================================================================
# 💻 واجهة CLI والتشغيل التفاعلي وقراءة chat_send.txt (بحد أقصى 1500 سطر)
# ======================================================================
def read_input_content(cfg: Config) -> tuple[str, str]:
    """قراءة السؤال من chat_send.txt مع تطبيق الحد الأقصى 1500 سطر افتراضياً."""
    p = resolve_file_path(cfg.input_file, "ملف الإدخال") if pathlib.Path(cfg.input_file).is_absolute() else (BASE_DIR / cfg.input_file)
    if p and p.exists() and p.is_file():
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        if raw:
            lines = raw.splitlines()
            if cfg.max_lines and len(lines) > cfg.max_lines:
                print(f"{Fore.YELLOW}✂️ تنبيه: الملف يحتوي {len(lines)} سطراً — تم اقتصاصه للحد الأقصى المسموح ({cfg.max_lines} سطر).{Style.RESET_ALL}")
                text = "\n".join(lines[: cfg.max_lines])
                label = f"{cfg.input_file} (أول {cfg.max_lines} سطر من أصل {len(lines)})"
            else:
                text = raw
                label = f"{cfg.input_file} ({len(lines)} سطر)"
            if cfg.max_chars and len(text) > cfg.max_chars:
                text = text[: cfg.max_chars]
                label += f" [حد {cfg.max_chars} حرف]"
            return text, label
    return "", ""


def send_chat_request(
    prompt_text: str,
    cfg: Config,
    session: requests.Session,
    source_label: str = "مباشر",
    device_id: str | None = None,
    session_id: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    conversation_id: str | None = None,
    parent_message_id: str | None = None,
) -> tuple[str | None, str | None, str | None, list[dict[str, Any]], str]:
    """تنفيذ الطلب مع البث الحي في الطرفية أو --stream-json."""
    stream_print = not (cfg.quiet or cfg.json_output or cfg.stream_json)
    model_id = resolve_model_name(cfg.model)

    if stream_print:
        print(f"{Fore.MAGENTA}┌─── 📊 طلب شلبي ({source_label}) ────────────────────────┐")
        print(f"│ 🤖 الموديل : {Fore.YELLOW}{model_id}{Fore.MAGENTA} | 📏 الأسطر: {len(prompt_text.splitlines()):,} | الحروف: {len(prompt_text):,}")
        if cfg.image_inputs:
            print(f"│ 🖼️  الصور   : {Fore.YELLOW}{', '.join(cfg.image_inputs)}{Fore.MAGENTA}")
        print(f"└────────────────────────────────────────────────────────┘{Style.RESET_ALL}\n")
        print(f"{Fore.GREEN}🤖 الرد المباشر ({model_id}):{Style.RESET_ALL}")
        print(f"{Fore.WHITE}{'─' * 76}{Style.RESET_ALL}")

    final_text: str | None = None
    final_cid = conversation_id
    final_mid = parent_message_id
    final_hist = list(history_messages or [])
    used_model = model_id

    try:
        for ev in iter_shelby_stream(
            prompt_text,
            cfg,
            session,
            device_id=device_id,
            session_id=session_id,
            history_messages=history_messages,
            conversation_id=conversation_id,
            parent_message_id=parent_message_id,
        ):
            name = ev["event"]
            if name == "delta":
                if cfg.stream_json:
                    print(json.dumps({"event": "delta", "delta": ev["delta"], "model": ev["model"]}, ensure_ascii=False), flush=True)
                elif stream_print:
                    print(ev["delta"], end="", flush=True)
            elif name == "fallback":
                if cfg.stream_json:
                    print(json.dumps({"event": "fallback", "from": ev["from_model"], "to": ev["to_model"], "reason": ev["reason"]}, ensure_ascii=False), flush=True)
                elif stream_print:
                    print(f"\n{Fore.RED}⚠️ تعذر [{ev['from_model']}]: {ev['reason']}{Style.RESET_ALL}")
                    print(f"{Fore.YELLOW}🔄 جاري التراجع إلى [{ev['to_model']}]...{Style.RESET_ALL}")
            elif name == "done":
                final_text = ev["text"]
                final_cid = ev.get("conversation_id")
                final_mid = ev.get("parent_message_id")
                final_hist = ev["history"]
                used_model = ev["model"]
                if cfg.stream_json:
                    print(json.dumps({"event": "done", "text": final_text, "model": used_model, "profile": ev.get("profile"), "latency_ms": ev["latency_ms"]}, ensure_ascii=False), flush=True)
                elif stream_print:
                    sec = ev["latency_ms"] / 1000.0
                    print(f"\n{Fore.WHITE}{'─' * 76}{Style.RESET_ALL}")
                    print(f"{Fore.CYAN}⏱️  الزمن: {sec:.2f}s | 📝 {len(final_text):,} حرف | 🏷️ {used_model} | 🎭 {ev.get('profile', 'Android')}{Style.RESET_ALL}")
            elif name == "error":
                if cfg.stream_json:
                    print(json.dumps({"event": "error", "message": ev["message"]}, ensure_ascii=False), flush=True)
                elif stream_print:
                    print(f"\n{Fore.RED}❌ {ev['message']}{Style.RESET_ALL}")
    except ShelbyError as exc:
        if cfg.stream_json:
            print(json.dumps({"event": "error", "message": exc.message}, ensure_ascii=False), flush=True)
        else:
            print(f"\n{Fore.RED}❌ {exc.message}{Style.RESET_ALL}")

    return final_text, final_cid, final_mid, final_hist, used_model


def load_saved_history(history_file: str) -> dict[str, Any]:
    """تحميل بيانات الجلسة السابقة من ملف JSON."""
    p = pathlib.Path(history_file) if pathlib.Path(history_file).is_absolute() else (BASE_DIR / history_file)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def interactive_loop(cfg: Config, session: requests.Session, device_id: str) -> None:
    """حلقة شات تفاعلية مستمرة مع دعم الصور والأكواد وتبديل الموديل."""
    cur_cfg = Config(**{**cfg.__dict__, "image_inputs": list(cfg.image_inputs), "file_inputs": list(cfg.file_inputs)})
    session_id = str(uuid.uuid4())
    conv_id: str | None = None
    parent_id: str | None = None
    history: list[dict[str, Any]] = []

    if cur_cfg.resume_session:
        saved = load_saved_history(cur_cfg.history_file)
        if saved.get("messages"):
            session_id = saved.get("sessionId") or session_id
            device_id = saved.get("deviceId") or device_id
            conv_id = saved.get("conversationId")
            parent_id = saved.get("parentMessageId")
            cur_cfg.model = saved.get("model") or cur_cfg.model
            history = list(saved["messages"])
            print(f"{Fore.GREEN}♻️ تم استرجاع جلسة شلبي ({len(history) // 2} أدوار){Style.RESET_ALL}")

    print(f"\n{Fore.CYAN}📱 شات ChatGPT Shelby التفاعلي — الموديل: [{Fore.YELLOW}{resolve_model_name(cur_cfg.model)}{Fore.CYAN}]{Style.RESET_ALL}")
    print(f"📌 الأوامر: /image \"مسار_أو_رابط\" [سؤال] | /file \"مسار\" [سؤال] | /model <name> | /models | /reset | exit\n")

    while True:
        try:
            turn = (len(history) // 2) + 1
            user_input = input(f"{Fore.YELLOW}أنت [دور #{turn}] > {Style.RESET_ALL}").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q", "خروج"):
                print(f"{Fore.CYAN}👋 سلام يا صاحبي!{Style.RESET_ALL}")
                break

            try:
                tokens = [t.strip('"').strip("'") for t in shlex.split(user_input, posix=False)]
            except Exception:
                tokens = user_input.split()
            cmd = tokens[0].lower() if tokens else ""
            args = tokens[1:]

            if cmd in ("/reset", "/clear", "/تصفير"):
                session_id = str(uuid.uuid4())
                conv_id = None
                parent_id = None
                history = []
                print(f"{Fore.GREEN}🧹 تم بدء محادثة جديدة.{Style.RESET_ALL}\n")
                continue

            if cmd == "/models":
                for m in get_all_models():
                    print(f"  • {Fore.YELLOW}{m['id']:<18}{Style.RESET_ALL} -> {m['display_name']}")
                print()
                continue

            if cmd == "/model" and args:
                cur_cfg.model = resolve_model_name(args[0])
                print(f"{Fore.GREEN}✅ تم التبديل إلى: {cur_cfg.model}{Style.RESET_ALL}\n")
                continue

            if cmd in ("/image", "/img", "/صورة"):
                if not args:
                    print(f"{Fore.RED}⚠️ اكتب: /image \"مسار_أو_رابط\" [سؤال]{Style.RESET_ALL}\n")
                    continue
                q = " ".join(args[1:]) if len(args) > 1 else "اشرح محتوى هذه الصورة واقرأ النصوص فيها بدقة."
                req_cfg = Config(**{**cur_cfg.__dict__, "image_inputs": [args[0]], "file_inputs": []})
                _, conv_id, parent_id, history, _ = send_chat_request(q, req_cfg, session, f"Vision #{turn}", device_id, session_id, history, conv_id, parent_id)
                continue

            if cmd in ("/file", "/code", "/ملف"):
                if not args:
                    print(f"{Fore.RED}⚠️ اكتب: /file \"مسار_الملف\" [سؤال]{Style.RESET_ALL}\n")
                    continue
                q = " ".join(args[1:]) if len(args) > 1 else "اقرأ محتوى هذا الملف واشرحه."
                req_cfg = Config(**{**cur_cfg.__dict__, "image_inputs": [], "file_inputs": [args[0]]})
                _, conv_id, parent_id, history, _ = send_chat_request(q, req_cfg, session, f"ملف #{turn}", device_id, session_id, history, conv_id, parent_id)
                continue

            req_cfg = Config(**{**cur_cfg.__dict__, "image_inputs": [], "file_inputs": []})
            _, conv_id, parent_id, history, _ = send_chat_request(user_input, req_cfg, session, f"شات #{turn}", device_id, session_id, history, conv_id, parent_id)
        except (KeyboardInterrupt, EOFError):
            print(f"\n{Fore.CYAN}👋 تم إنهاء الجلسة.{Style.RESET_ALL}")
            break


def parse_cli_arguments() -> tuple[argparse.Namespace, Config, str | None]:
    """تحليل معاملات سطر الأوامر."""
    parser = argparse.ArgumentParser(
        description="📱 ChatGPT Shelby Unified Engine (Android Token + Vision + Live Stream)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", nargs="*", help="نص السؤال المباشر")
    parser.add_argument("--cli", action="store_true", help="تشغيل جلسة الشات التفاعلي")
    parser.add_argument("-l", "--list-models", action="store_true", help="عرض موديلات شلبي المتاحة")
    parser.add_argument("-m", "--model", type=str, default=DEFAULT_MODEL, help=f"الموديل (الافتراضي: {DEFAULT_MODEL})")
    parser.add_argument("-i", "--image", action="append", default=[], help="مسار صورة محلية أو رابط مباشر")
    parser.add_argument("-u", "--upload-file", action="append", default=[], help="مسار ملف نصي/كود لإدماجه في السؤال")
    parser.add_argument("-f", "--file", type=str, default="chat_send.txt", help="ملف الإدخال النصي")
    parser.add_argument("-o", "--output", type=str, default="chat_reply.txt", help="ملف حفظ الرد")
    parser.add_argument("--history-file", type=str, default="chat_history.json", help="ملف سجل المحادثة")
    parser.add_argument("--resume", action="store_true", help="استكمال الجلسة من chat_history.json")
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help=f"أقصى عدد أسطر (الافتراضي: {DEFAULT_MAX_LINES})")
    parser.add_argument("-c", "--max-chars", type=int, default=None, help="أقصى عدد حروف")
    parser.add_argument("--timeout", type=int, default=120, help="مهلة الطلب بالثواني")
    parser.add_argument("--proxy", type=str, default=None, help="بروكسي HTTP/SOCKS أو قائمة بروكسيات مفصولة بفاصلة")
    parser.add_argument("--no-rotate", action="store_true", help="تعطيل تغيير User-Agent والهوية تلقائياً في كل طلب")
    parser.add_argument("--quiet", action="store_true", help="إخفاء البانر والإحصائيات")
    parser.add_argument("--json", action="store_true", help="إخراج JSON نهائي")
    parser.add_argument("--stream-json", action="store_true", help="بث حي لحظي NDJSON سطر بسطر")

    args = parser.parse_args()
    prompt_str = " ".join(args.prompt).strip() if args.prompt else None

    cfg = Config(
        model=resolve_model_name(args.model),
        image_inputs=list(args.image or []),
        file_inputs=list(args.upload_file or []),
        input_file=args.file,
        output_file=args.output,
        history_file=args.history_file,
        resume_session=args.resume,
        max_lines=args.max_lines,
        max_chars=args.max_chars,
        timeout_seconds=args.timeout,
        proxy=args.proxy,
        rotate_per_turn=not args.no_rotate,
        quiet=args.quiet,
        json_output=args.json,
        stream_json=args.stream_json,
    )
    return args, cfg, prompt_str


def main() -> None:
    """نقطة الدخول الرئيسية للتشغيل."""
    args, cfg, cli_prompt = parse_cli_arguments()
    if args.list_models:
        if args.json:
            print(json.dumps({"models": get_all_models()}, ensure_ascii=False, indent=2))
        else:
            print(f"\n{Fore.GREEN}📦 موديلات ChatGPT Shelby المعتمدة:{Style.RESET_ALL}")
            for m in get_all_models():
                print(f"  • {Fore.YELLOW}{m['id']:<18}{Style.RESET_ALL} -> {m['display_name']} ({', '.join(m['capabilities'])})")
        return

    session = create_session(proxy=cfg.proxy)
    device_id = generate_device_id()
    session_id = str(uuid.uuid4())

    try:
        if not (cfg.quiet or cfg.json_output or cfg.stream_json):
            print(f"\n{Fore.GREEN}╔{'═' * 72}╗")
            print(f"║  📱 ChatGPT Shelby Unified Engine (Android API + Vision + Live SSE)    ║")
            print(f"╚{'═' * 72}╝{Style.RESET_ALL}")
            rot_lbl = "✅ ديناميكي كل طلب" if cfg.rotate_per_turn else "❌ ثابت"
            print(f"{Fore.CYAN}🎯 الموديل: {Fore.YELLOW}{cfg.model}{Fore.CYAN} | 🔄 التدوير: {rot_lbl} | 📏 حد: {Fore.YELLOW}{cfg.max_lines}{Style.RESET_ALL}\n")

        if args.cli:
            interactive_loop(cfg, session, device_id)
            return

        conv_id: str | None = None
        parent_id: str | None = None
        hist: list[dict[str, Any]] = []
        if cfg.resume_session:
            saved = load_saved_history(cfg.history_file)
            if saved.get("messages"):
                session_id = saved.get("sessionId") or session_id
                device_id = saved.get("deviceId") or device_id
                conv_id = saved.get("conversationId")
                parent_id = saved.get("parentMessageId")
                hist = list(saved["messages"])

        if cli_prompt or cfg.image_inputs or cfg.file_inputs:
            q = cli_prompt or "اشرح ما تراه في الصور أو الملفات المرفقة بالتفصيل."
            reply, cid, _, _, used_m = send_chat_request(q, cfg, session, "CLI", device_id, session_id, hist, conv_id, parent_id)
            if cfg.json_output:
                print(json.dumps({"text": reply, "model": used_m, "conversation_id": cid}, ensure_ascii=False))
            elif reply is None:
                sys.exit(1)
            return

        file_prompt, label = read_input_content(cfg)
        if file_prompt:
            reply, cid, _, _, used_m = send_chat_request(file_prompt, cfg, session, label, device_id, session_id, hist, conv_id, parent_id)
            if cfg.json_output:
                print(json.dumps({"text": reply, "model": used_m, "conversation_id": cid}, ensure_ascii=False))
            elif reply is None:
                sys.exit(1)
            return

        interactive_loop(cfg, session, device_id)
    finally:
        session.close()


if __name__ == "__main__":
    main()

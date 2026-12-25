# -*- coding: utf-8 -*-
"""
====================================================================================================
🦆 ChatGPT Doko (Duck.ai) Unified Master Engine — doko_chat.py
====================================================================================================
الدمج الشامل والنهائي لكل سكربتات واكتشافات Duck.ai المستخلصة من:
  - سلسلة 01 -> 05 (01_duck_chat_fixed, 02_duck_chat_android, 03_duck_chat, 04_duck_image_gen, 05_duck_all_in_one)
  - ملفات الـ HAR الأربعة (duck.ai.har, duck2.ai.har, duck3.ai.har, duck44.ai.har)
  - البنية الحية المستخرجة من الموقع (https://duck.ai)

المميزات المدمجة:
  1. Pure Requests 100% Dynamic: بدون متصفح + بدون كوكيز + تدوير البروفايلات التلقائي عند 429 أو نفاد كوتا الصور
  2. سحب حي لنسخة الموقع `x-fe-version` وللموديلات الجديدة من الـ JS Bundle (أبرزها claude-haiku-5-5!)
  3. محلل تحدي JSA الثلاثي الهجين (V8 py_mini_racer -> Node.js -> Pure Python Analyzer من 02_duck_chat_android)
  4. تشغيل WebSearch + Reasoning (المفكر) افتراضياً دائماً وفق قدرات كل موديل مجاني
  5. قراءة الصور (Vision عبر data:image base64 + دعم moderationToken) + قراءة ملفات PDF + توليد صور (GPT Image 2.5)
  6. تفريغ الصوت لـ نص عبر نقطة /duckchat/v1/dictation المكتشفة في duck.ai.har!
  7. Live Stream لحظي حقيقي في الطرفية، --stream-json، و Python API (stream_ask, ask, generate_image, analyze_vision)
  8. الحد الأقصى الآمن 1500 سطر افتراضياً لقراءة chat_send.txt + حفظ chat_reply.txt و chat_history.json + --resume
====================================================================================================
"""

from __future__ import annotations

import argparse
import ast
import base64
import codecs
from dataclasses import dataclass, field
import hashlib
import json
import mimetypes
import os
import pathlib
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Iterator
import uuid

# اختيار أفضل طبقة HTTP متاحة: curl_cffi -> requests -> urllib
HTTP_BACKEND = "urllib"
try:
    from curl_cffi import requests as _http_lib

    HTTP_BACKEND = "curl_cffi"
except Exception:
    try:
        import requests as _http_lib  # type: ignore[no-redef]

        HTTP_BACKEND = "requests"
    except Exception:
        import urllib.error as _urllib_error
        import urllib.request as _urllib_request

        _http_lib = None
        HTTP_BACKEND = "urllib"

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
BASE_URL = "https://duck.ai"
DEFAULT_MODEL = "gpt-6-luna"
FALLBACK_MODEL = "claude-haiku-5-5"
DEFAULT_MAX_LINES = 1500
FALLBACK_FE_VERSION = "serp_20261125_165004_ET-421e0ca0e7bf99f690ffd09ecb87536f4032b1f4"

STACK = (
    "Error\n"
    "at l (https://duck.ai/dist/duckai-dist/entry.duckai.2d2656b1fcd20ced62d9.js:2:2148242)\n"
    "at async https://duck.ai/dist/duckai-dist/entry.duckai.2d2656b1fcd20ced62d9.js:2:1868221"
)

DEFAULT_PUBLIC_KEY = {
    "alg": "RSA-OAEP-256",
    "e": "AQAB",
    "ext": True,
    "key_ops": ["encrypt"],
    "kty": "RSA",
    "n": (
        "0V-1EcrOGz5ItZhL8YPc8BiLLyUV_1rMhhrdURpxctsse9jxvezspTzC-Poe5yVPN6eYk0fJm"
        "FYJsxxUuVhWTb2dYOHL8a9U1XDkv2vT4OY_MLP7HQ9SzTBjcVDWzBieMM0uaouM-D-fi6_F2wq"
        "ycOni2PJCdLHySwe6-whz2IKVYAUmsZYUuBTclm0Q0c43HOTJKPccDeFNWJlONpaOz2YNUy5n"
        "vPxnJ7L98unVKp5OwSDV7ykmmJ2jFlhCZTzKZEK72arpZHHBZp1UAs_jJf81Zfp5LIkym1H0yn"
        "1coIDPv6ZsAlxhxm_2OiGqIvy74oR4oNsm2KIE3WSfDyWxSQ"
    ),
    "use": "enc",
}

# ======================================================================
# 🌐 مولّد البروفايلات والهويات الديناميكية لتغيير User-Agent ومنع Rate Limit
# ======================================================================
_DYNAMIC_ACCEPT_LANGUAGES: tuple[str, ...] = (
    "en-US,en;q=0.9",
    "en-GB,en;q=0.9,en-US;q=0.8",
    "en-US,en;q=0.9,ar;q=0.8",
    "en-CA,en;q=0.9,en-US;q=0.8",
    "en-AU,en;q=0.9,en;q=0.8",
)

BROWSER_PROFILES: list[dict[str, Any]] = [
    {
        "name": "Chrome 131 Windows",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
        "platform": '"Windows"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome131",
    },
    {
        "name": "Edge 134 Windows",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36 Edg/134.0.0.0",
        "sec_ch_ua": '"Not:A-Brand";v="24", "Chromium";v="134", "Microsoft Edge";v="134"',
        "platform": '"Windows"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome133a",
    },
    {
        "name": "Chrome 136 Windows",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Chromium";v="136", "Google Chrome";v="136", "Not.A/Brand";v="99"',
        "platform": '"Windows"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome136",
    },
    {
        "name": "Chrome 142 macOS",
        "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Chromium";v="142", "Google Chrome";v="142", "Not_A Brand";v="99"',
        "platform": '"macOS"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome142",
    },
    {
        "name": "Edge 136 macOS",
        "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36 Edg/136.0.0.0",
        "sec_ch_ua": '"Not.A/Brand";v="99", "Chromium";v="136", "Microsoft Edge";v="136"',
        "platform": '"macOS"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome136",
    },
    {
        "name": "Chrome 145 Windows",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Not:A-Brand";v="99", "Google Chrome";v="145", "Chromium";v="145"',
        "platform": '"Windows"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome145",
    },
    {
        "name": "Chrome 146 Linux",
        "user_agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Chromium";v="146", "Not-A.Brand";v="99", "Google Chrome";v="146"',
        "platform": '"Linux"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome146",
    },
    {
        "name": "Chrome 124 Windows",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
        "platform": '"Windows"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome124",
    },
    {
        "name": "DuckDuckGo 150 Windows",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Not?A_Brand";v="24", "Chromium";v="150", "DuckDuckGo";v="150"',
        "platform": '"Windows"',
        "mobile": "?0",
        "sec_gpc": "1",
        "impersonate": "chrome150",
    },
    {
        "name": "Android Chrome 131",
        "user_agent": "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
        "sec_ch_ua": '"Chromium";v="131", "Not_A Brand";v="24", "Google Chrome";v="131"',
        "platform": '"Android"',
        "mobile": "?1",
        "sec_gpc": None,
        "impersonate": "chrome131_android",
    },
    {
        "name": "Chrome 142 Windows",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Chromium";v="142", "Google Chrome";v="142", "Not_A Brand";v="99"',
        "platform": '"Windows"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome142",
    },
    {
        "name": "Chrome 134 macOS",
        "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
        "sec_ch_ua": '"Chromium";v="134", "Not:A-Brand";v="24", "Google Chrome";v="134"',
        "platform": '"macOS"',
        "mobile": "?0",
        "sec_gpc": None,
        "impersonate": "chrome",
    },
]

_AVAILABLE_IMPERSONATES: set[str] = set()
if HTTP_BACKEND == "curl_cffi":
    try:
        _AVAILABLE_IMPERSONATES = {bt.value for bt in _http_lib.BrowserType}
    except Exception:
        _AVAILABLE_IMPERSONATES = set()


def _resolve_impersonate(preferred: str) -> str:
    if not _AVAILABLE_IMPERSONATES or preferred in _AVAILABLE_IMPERSONATES:
        return preferred
    return "chrome"


def generate_dynamic_profile(prev_ua: str | None = None, idx_hint: int | None = None) -> tuple[int, dict[str, Any]]:
    """توليد بصمة متصفح/جهاز ديناميكية متجددة بالكامل (User-Agent + sec-ch-ua + Accept-Language + TLS)."""
    candidates = [i for i, p in enumerate(BROWSER_PROFILES) if p["user_agent"] != prev_ua]
    if not candidates:
        candidates = list(range(len(BROWSER_PROFILES)))
    if idx_hint is not None and (idx_hint % len(BROWSER_PROFILES)) in candidates:
        idx = idx_hint % len(BROWSER_PROFILES)
    else:
        idx = random.choice(candidates)
    base = dict(BROWSER_PROFILES[idx])
    base["impersonate"] = _resolve_impersonate(base.get("impersonate", "chrome"))
    base["accept_language"] = random.choice(_DYNAMIC_ACCEPT_LANGUAGES)
    if base["sec_gpc"] is None and random.random() < 0.25:
        base["sec_gpc"] = "1"
    return idx, base

# ======================================================================
# 🧠 سجل الموديلات المجانية الـ 6 الحية + الموديلات الموسعة والأسماء البديلة
# ======================================================================
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "gpt-6-luna": {
        "display_name": "GPT-6 Luna",
        "created_by": "OpenAI",
        "tier": "Free",
        "default_reasoning": "low",
        "supported_reasoning": ("none", "low"),
        "supports_vision": True,
        "supports_pdf": True,
        "supports_search": True,
        "supports_image_gen": True,
        "fallback": "claude-haiku-5-5",
    },
    "gpt-5.4-mini": {
        "display_name": "GPT-5.4 Mini",
        "created_by": "OpenAI",
        "tier": "Free",
        "default_reasoning": "medium",
        "supported_reasoning": ("none", "low", "medium"),
        "supports_vision": True,
        "supports_pdf": True,
        "supports_search": True,
        "supports_image_gen": True,
        "fallback": "gpt-6-luna",
    },
    "claude-haiku-5-5": {
        "display_name": "Claude Haiku 5.5",
        "created_by": "Anthropic",
        "tier": "Free",
        "default_reasoning": "low",
        "supported_reasoning": ("none", "low"),
        "supports_vision": True,
        "supports_pdf": True,
        "supports_search": True,
        "supports_image_gen": False,
        "fallback": "gpt-6-luna",
    },
    "mistral-small-2603": {
        "display_name": "Mistral Small 4",
        "created_by": "Mistral AI",
        "tier": "Free",
        "default_reasoning": None,
        "supported_reasoning": (),
        "supports_vision": False,
        "supports_pdf": False,
        "supports_search": False,
        "supports_image_gen": False,
        "fallback": "gpt-6-luna",
    },
    "tinfoil/gpt-oss-120b": {
        "display_name": "GPT-OSS 120B (Tinfoil Encrypted)",
        "created_by": "OpenAI",
        "tier": "Free",
        "default_reasoning": "low",
        "supported_reasoning": ("low",),
        "supports_vision": False,
        "supports_pdf": False,
        "supports_search": True,
        "supports_image_gen": False,
        "fallback": "gpt-6-luna",
    },
    "tinfoil/gemma4-31b": {
        "display_name": "Gemma 4 31B (Tinfoil Encrypted)",
        "created_by": "Google",
        "tier": "Free",
        "default_reasoning": "low",
        "supported_reasoning": ("none", "low"),
        "supports_vision": True,
        "supports_pdf": False,
        "supports_search": True,
        "supports_image_gen": False,
        "fallback": "gpt-6-luna",
    },
}

MODEL_ALIASES: dict[str, str] = {
    "gpt-6": "gpt-6-luna",
    "luna": "gpt-6-luna",
    "gpt-5.6-luna": "gpt-6-luna",
    "gpt-5.4": "gpt-5.4-mini",
    "claude-haiku": "claude-haiku-5-5",
    "claude-haiku-4-5": "claude-haiku-5-5",
    "claude-haiku-5.5": "claude-haiku-5-5",
    "haiku": "claude-haiku-5-5",
    "mistral": "mistral-small-2603",
    "mistral-small": "mistral-small-2603",
    "gpt-oss": "tinfoil/gpt-oss-120b",
    "gpt-oss-120b": "tinfoil/gpt-oss-120b",
    "gemma": "tinfoil/gemma4-31b",
    "gemma4": "tinfoil/gemma4-31b",
}

IMAGE_KEYWORDS = (
    "ارسم", "رسمة", "ولد صورة", "اعمل صورة", "انفوجرافيك", "لوحة", "بوستر", "كاريكاتير",
    "draw", "paint", "generate image", "generate an image", "image of", "picture of", "illustration", "infographic",
)

_LIVE_FE_CACHE: str | None = None
_LIVE_MODELS_CACHE: list[dict[str, Any]] | None = None


class DokoError(RuntimeError):
    """خطأ منظم عند فشل التحدي أو الكوتا أو الشبكة في Duck.ai."""

    def __init__(self, category: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.category = category
        self.message = message
        self.status_code = status_code


@dataclass
class Config:
    """إعدادات تشغيل Duck.ai الموحدة."""

    model: str = DEFAULT_MODEL
    web_search: bool = True
    reasoning: bool = True
    reasoning_effort: str | None = None

    image_inputs: list[str] = field(default_factory=list)
    file_inputs: list[str] = field(default_factory=list)
    voice_path: str | None = None
    transcript_only: bool = False

    gen_image: bool = False
    image_output: str | None = None
    smart_route: bool = False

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


# ======================================================================
# 🔐 محرك التحدي الثلاثي (1: V8 py_mini_racer -> 2: Node.js -> 3: Pure Python)
# ======================================================================
_DOM_MOCK_TEMPLATE = r"""
function Node(){}
function Element(){}
Element.prototype = Object.create(Node.prototype);
Element.prototype.constructor = Element;
function HTMLElement(){}
HTMLElement.prototype = Object.create(Element.prototype);
HTMLElement.prototype.constructor = HTMLElement;
function HTMLDivElement(){}
HTMLDivElement.prototype = Object.create(HTMLElement.prototype);
HTMLDivElement.prototype.constructor = HTMLDivElement;
function HTMLIFrameElement(){}
HTMLIFrameElement.prototype = Object.create(HTMLElement.prototype);
HTMLIFrameElement.prototype.constructor = HTMLIFrameElement;
function HTMLSpanElement(){}
HTMLSpanElement.prototype = Object.create(HTMLElement.prototype);
HTMLSpanElement.prototype.constructor = HTMLSpanElement;
function HTMLMetaElement(){}
HTMLMetaElement.prototype = Object.create(HTMLElement.prototype);
HTMLMetaElement.prototype.constructor = HTMLMetaElement;
function HTMLBodyElement(){}
HTMLBodyElement.prototype = Object.create(HTMLElement.prototype);
HTMLBodyElement.prototype.constructor = HTMLBodyElement;
function HTMLDocument(){}
HTMLDocument.prototype = Object.create(Node.prototype);
HTMLDocument.prototype.constructor = HTMLDocument;
function NodeList(items){
    items = items || [];
    this.length = items.length;
    for (var i = 0; i < items.length; i++) this[i] = items[i];
}
NodeList.prototype.forEach = function(cb){ for (var i = 0; i < this.length; i++) cb(this[i], i, this); };
NodeList.prototype.item = function(i){ return this[i] || null; };
if (typeof Symbol !== 'undefined' && Symbol.toStringTag) {
    NodeList.prototype[Symbol.toStringTag] = 'NodeList';
}

var window = globalThis;
var self = window;
window.top = window;
window.self = window;
window.parent = window;
window.Node = Node;
window.Element = Element;
window.HTMLElement = HTMLElement;
window.HTMLDivElement = HTMLDivElement;
window.HTMLIFrameElement = HTMLIFrameElement;
window.HTMLSpanElement = HTMLSpanElement;
window.HTMLMetaElement = HTMLMetaElement;
window.HTMLBodyElement = HTMLBodyElement;
window.HTMLDocument = HTMLDocument;
window.NodeList = NodeList;
window.Array = Array;
window.Proxy = Proxy;
window.Symbol = Symbol;
window.JSON = JSON;
window.Window = function Window() {};
window.__DDG_BE_VERSION__ = '1';
window.__DDG_FE_CHAT_HASH__ = 'hash';
if (typeof Symbol !== 'undefined' && Symbol.toStringTag) {
    try { Object.defineProperty(window, Symbol.toStringTag, { value: 'Window', configurable: true }); } catch (e) {}
}

var navigator = { userAgent: "__UA__", webdriver: false };

function mkEl(tag){
    tag = (tag || 'div').toLowerCase();
    var protoMap = {
        div: HTMLDivElement.prototype,
        iframe: HTMLIFrameElement.prototype,
        span: HTMLSpanElement.prototype,
        meta: HTMLMetaElement.prototype,
        body: HTMLBodyElement.prototype,
        document: HTMLDocument.prototype
    };
    var el = Object.create(protoMap[tag] || HTMLElement.prototype);
    el.tagName = tag.toUpperCase();
    el._html = '';
    el._attrs = {};
    el._descendants = 0;
    el.style = { cssText: '', display: 'inline-block', getPropertyValue: function(){ return 'inline-block'; } };
    el.textContent = 'x';
    el.innerText = 'x';
    el.offsetWidth = 20;
    el.offsetHeight = 20;
    el.scrollHeight = 20;
    el.children = [];
    el.childNodes = [];
    var VOID_TAGS = {area:1,base:1,br:1,col:1,embed:1,hr:1,img:1,input:1,link:1,meta:1,param:1,source:1,track:1,wbr:1};
    var AUTO_CLOSE = {li:1,p:1,dt:1,dd:1};
    function serialize(nodes){
        var out = '';
        for (var i = 0; i < nodes.length; i++){
            var n = nodes[i];
            if (VOID_TAGS[n.tag]){ out += '<' + n.tag + '>'; continue; }
            out += '<' + n.tag + '>' + serialize(n.kids) + '</' + n.tag + '>';
        }
        return out;
    }
    function parseTree(html){
        var roots = [], stack = [], total = 0;
        if (!html) return {roots: roots, total: 0};
        var re = /<(\/?)([a-zA-Z][\w-]*)((?:[^>"']|"[^"]*"|'[^']*')*?)(\/?)>/g, m;
        function closeTop(){
            var n = stack.pop();
            if (stack.length) stack[stack.length - 1].kids.push(n); else roots.push(n);
        }
        while ((m = re.exec(html)) !== null){
            var closing = m[1] === '/', tag = m[2].toLowerCase(), selfclose = m[4] === '/';
            if (closing){
                if (tag === 'br'){
                    var bn = {tag: 'br', kids: []};
                    if (stack.length) stack[stack.length - 1].kids.push(bn); else roots.push(bn);
                    total++; continue;
                }
                var idx = -1;
                for (var i = stack.length - 1; i >= 0; i--) if (stack[i].tag === tag){ idx = i; break; }
                if (idx < 0) continue;
                while (stack.length > idx) closeTop();
                continue;
            }
            if (AUTO_CLOSE[tag] && stack.length && stack[stack.length - 1].tag === tag) closeTop();
            var item = {tag: tag, kids: []}; total++;
            if (selfclose || VOID_TAGS[tag]){
                if (stack.length) stack[stack.length - 1].kids.push(item); else roots.push(item);
            } else { stack.push(item); }
        }
        while (stack.length) closeTop();
        return {roots: roots, total: total};
    }
    Object.defineProperty(el, 'innerHTML', {
        get: function(){ return this._html ? serialize(parseTree(this._html).roots) : '<p></p>'; },
        set: function(v){
            this._html = v; var t = parseTree(v); this._descendants = t.total;
            this.children = t.roots.map(function(n){ return mkEl(n.tag); });
            this.childNodes = this.children.slice();
        }
    });
    el.getAttribute = function(a){
        if (a === 'sandbox') return "allow-scripts allow-same-origin";
        if (a === 'content') return "default-src 'none'; script-src 'unsafe-inline';";
        if (a === 'http-equiv') return 'Content-Security-Policy';
        return '';
    };
    el.setAttribute = function(a, v){ el._attrs[a] = v; };
    el.getBoundingClientRect = function(){ return { width: 20, height: 20, top: 0, left: 0, bottom: 20, right: 20 }; };
    el.querySelectorAll = function(sel){
        if (sel === '*'){
            var all = []; for (var i = 0; i < (this._descendants || 0); i++) all.push(mkEl('div')); return new NodeList(all);
        }
        return new NodeList([mkEl('div')]);
    };
    el.getElementsByTagName = function(){ return new NodeList([mkEl('span')]); };
    el.querySelector = function(sel){
        if (sel === 'meta' || (sel && sel.indexOf('meta') >= 0)){
            var m = mkEl('meta');
            m.getAttribute = function(a){ return a === 'content' ? "default-src 'none'; script-src 'unsafe-inline';" : ''; };
            return m;
        }
        return mkEl('div');
    };
    el.appendChild = function(c){
        if (this.children.indexOf(c) === -1) this.children.push(c);
        if (this.childNodes.indexOf(c) === -1) this.childNodes.push(c);
        return c;
    };
    el.removeChild = function(c){
        var i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1);
        var j = this.childNodes.indexOf(c); if (j >= 0) this.childNodes.splice(j, 1);
        return c;
    };
    return el;
}
function makeCspMeta(){
    var meta = mkEl('meta');
    var cspDoc = {
        get: function(key){
            if (key === '__DDG_BE_VERSION__' || key === '__DDG_FE_CHAT_HASH__'){
                var v = mkEl('meta');
                v.getAttribute = function(a){ return a === 'content' ? "default-src 'none'; script-src 'unsafe-inline';" : ''; };
                return v;
            }
            return null;
        },
        querySelector: function(){ return null; }, head: null, body: mkEl('body')
    };
    cspDoc.head = { querySelector: function(sel){ return (sel && sel.indexOf('Content-Security-Policy') >= 0) ? makeCspMeta() : null; } };
    meta.contentDocument = cspDoc;
    var win = { document: cspDoc, navigator: navigator, Array: Array, Proxy: Proxy, Symbol: Symbol, JSON: JSON, Window: function Window(){} };
    win.self = win; win.top = win; win.window = win;
    meta.contentWindow = win;
    meta.getAttribute = function(a){
        if (a === 'content') return "default-src 'none'; script-src 'unsafe-inline';";
        if (a === 'sandbox') return "allow-scripts allow-same-origin";
        if (a === 'http-equiv') return 'Content-Security-Policy';
        return '';
    };
    return meta;
}
function makeIframe(){
    var f = mkEl('iframe'); f.srcdoc = 'DuckDuckGo Fraud & Abuse';
    var win = { document: mkEl('document'), Array: Array, Proxy: Proxy, Symbol: Symbol, JSON: JSON, Window: function Window(){} };
    win.self = win; win.top = win; win.window = win;
    f.contentWindow = win; f.contentDocument = win.document;
    return f;
}
var document = {
    head: { querySelector: function(sel){ return (sel && sel.indexOf('Content-Security-Policy') >= 0) ? makeCspMeta() : null; } },
    body: mkEl('body'),
    createElement: function(tag){ return (tag || '').toLowerCase() === 'iframe' ? makeIframe() : mkEl(tag); },
    querySelector: function(sel){ return (sel && sel.indexOf('meta') >= 0) ? makeCspMeta() : makeIframe(); },
    querySelectorAll: function(){ return new NodeList([mkEl('div')]); },
    getElementsByTagName: function(){ return new NodeList([mkEl('div')]); },
    get: function(){ return null; }
};
window.document = document;
function getComputedStyle(){ return { getPropertyValue: function(){ return 'inline-block'; }, display: 'inline-block' }; }
"""

# --- Pure Python Fallback JSA Analyzer (من 02_duck_chat_android.py) ---
_VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_AUTO_CLOSE_TAGS = {"li", "p", "dt", "dd"}
_HTML_RE = re.compile(r'<(/?)([a-zA-Z][\w-]*)((?:[^>"\']|"[^"]*"|\'[^\']*\')*?)(/?)>')
_DEFAULT_SERVER_HASHES = [
    "8rYKdVeui5+OKhLandGnOsw3qZxlgQWwOY3Xog1A6mQ=",
    "V4hS3/4I9pYFALJRfXgYuaJImaxYsVrzHNhgsSw5fEs=",
    "/TWLSzf+qHFRUv/UKMwwzKvLjfundkP1wmuqXkCauow=",
]


def _serialize_nodes(nodes: list[tuple[str, list[Any]]]) -> str:
    out: list[str] = []
    for tag, kids in nodes:
        out.append(f"<{tag}>" if tag in _VOID_TAGS else f"<{tag}>{_serialize_nodes(kids)}</{tag}>")
    return "".join(out)


def _parse_html_tree(html: str) -> tuple[list[tuple[str, list[Any]]], int]:
    roots: list[tuple[str, list[Any]]] = []
    stack: list[tuple[str, list[Any]]] = []
    total = 0
    if not html:
        return roots, 0

    def _close_top() -> None:
        n = stack.pop()
        (stack[-1][1] if stack else roots).append(n)

    for m in _HTML_RE.finditer(html):
        closing, tag, selfclose = m.group(1) == "/", m.group(2).lower(), m.group(4) == "/"
        if closing:
            if tag == "br":
                bn: tuple[str, list[Any]] = ("br", [])
                (stack[-1][1] if stack else roots).append(bn)
                total += 1
                continue
            idx = next((i for i in range(len(stack) - 1, -1, -1) if stack[i][0] == tag), -1)
            if idx >= 0:
                while len(stack) > idx:
                    _close_top()
            continue
        if tag in _AUTO_CLOSE_TAGS and stack and stack[-1][0] == tag:
            _close_top()
        node = (tag, [])
        total += 1
        if selfclose or tag in _VOID_TAGS:
            (stack[-1][1] if stack else roots).append(node)
        else:
            stack.append(node)
    while stack:
        _close_top()
    return roots, total


def _solve_challenge_pure_python(challenge_code: str, user_agent: str) -> dict[str, Any]:
    """حل تحدي JSA ببايثون نقي 100% عند عدم توفر py_mini_racer أو Node.js."""
    tbl_match = re.findall(r"\[('[^']*'(?:,'[^']*'){10,})\]", challenge_code)
    tbl = ast.literal_eval("[" + tbl_match[0] + "]") if tbl_match else []
    bm = re.search(r"_0x[0-9a-fA-F]+=_0x[0-9a-fA-F]+-0x([0-9a-fA-F]+);", challenge_code)
    base = int(bm.group(1), 16) if bm else None
    tm = re.search(r"\}\(\s*_0x[0-9a-fA-F]+\s*,\s*(0x[0-9a-fA-F]+)\s*\)", challenge_code)
    eqm = re.search(r"try\{const _0x[0-9a-fA-F]+=(.{0,900}?);if\(_0x[0-9a-fA-F]+===_0x[0-9a-fA-F]+\)break", challenge_code, re.S)

    if tbl and base is not None and tm and eqm:
        target = int(tm.group(1), 16)
        eq = eqm.group(1)

        def _js_int(s: Any) -> int:
            mm = re.match(r"^\s*([+-]?\d+)", str(s or ""))
            return int(mm.group(1)) if mm else 0

        for shift in range(len(tbl)):
            cand = tbl[shift:] + tbl[:shift]
            expr = re.sub(
                r"parseInt\(_0x[0-9a-fA-F]+\((0x[0-9a-fA-F]+)\)\)\s*/\s*(0x[0-9a-fA-F]+)",
                lambda mm: repr(_js_int(cand[int(mm.group(1), 16) - base] if 0 <= int(mm.group(1), 16) - base < len(cand) else 0) / float(int(mm.group(2), 16))),
                eq,
            ).replace("--", "+").replace("+-", "-")
            if re.match(r"^[-+0-9eE.\s()*/]+$", expr):
                try:
                    if abs(float(eval(expr, {"__builtins__": {}}, {})) - target) < 0.5:
                        tbl = cand
                        break
                except Exception:
                    pass

    def _lookup(idx: int) -> str | None:
        if base is None:
            return None
        j = idx - base
        return tbl[j] if 0 <= j < len(tbl) else None

    anchor = re.search(r"navigator\['userAgent'\]", challenge_code) or re.search(r"navigator\[", challenge_code)
    elems: list[str] = []
    if anchor:
        start, depth = None, 0
        for k in range(anchor.start() - 1, -1, -1):
            ch = challenge_code[k]
            if ch in ")]}":
                depth += 1
            elif depth == 0 and ch == "[":
                start = k
                break
        if start is not None:
            depth, cur, in_str, esc = 0, "", None, False
            for k in range(start, len(challenge_code)):
                ch = challenge_code[k]
                if in_str:
                    cur += ch
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == in_str:
                        in_str = None
                    continue
                if ch in "'\"":
                    in_str = ch
                    cur += ch
                    continue
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                if depth == 1 and ch == ",":
                    elems.append(cur.strip())
                    cur = ""
                    continue
                cur += ch
                if depth == 0 and ch == "]":
                    elems.append(cur.strip())
                    break

    html_payload = next((t for t in tbl if isinstance(t, str) and t.startswith("<") and ">" in t), "")
    for el in elems:
        m = re.search(r"='((?:<[^']*)+)'", el)
        if m:
            html_payload = m.group(1)
            break

    computed: list[str] = []
    for el in elems:
        if "userAgent" in el and len(el) < 60:
            continue
        resolved = re.sub(
            r"_0x[0-9a-fA-F]+\((0x[0-9a-fA-F]+)\)",
            lambda mm: repr(_lookup(int(mm.group(1), 16)) or ""),
            el,
        )
        kind = None
        for txt in (resolved, el):
            if any(w in txt for w in ("offsetWidth", "getBoundingClientRect", "getComputedStyle")):
                kind = "geometry"
                break
            if "innerHTML" in txt:
                kind = "innerHTML"
                break
            if "HTMLDivElement" in txt or "HTMLElement" in txt:
                kind = "layout"
                break
            if "Content-Security-Policy" in txt:
                kind = "csp"
                break
            if "srcdoc" in txt or "contentWindow" in txt:
                kind = "iframe"
                break
        ms = re.search(r"String\((0x[0-9a-f]+)\s*\+", el)
        seed = int(ms.group(1), 16) if ms else None
        if seed is None:
            ms2 = re.findall(r",\s*(0x[0-9a-f]{2,6})\s*\)", el[-260:])
            seed = int(ms2[-1], 16) if ms2 else None
        if kind and seed is not None:
            if kind == "innerHTML":
                roots, total = _parse_html_tree(html_payload)
                computed.append(str(seed + len(_serialize_nodes(roots)) * total))
            elif kind == "layout":
                computed.append(str(seed + 5))
            elif kind == "geometry":
                computed.append(str(seed + 5))
            elif kind == "csp":
                computed.append(str(seed + 4))
            elif kind == "iframe":
                computed.append(str(seed))

    if not computed:
        raise DokoError("challenge_failed", "تعذر تحليل التحدي بـ Pure Python Analyzer")

    val_a = computed[0]
    val_c = computed[1] if len(computed) > 1 else val_a

    server_hashes: list[str] = []
    rid = re.search(r"'server_hashes':\[([^\]]{0,200})\]", challenge_code)
    if rid:
        for part in re.split(r",\s*", rid.group(1)):
            lit = re.match(r"^'([A-Za-z0-9+/=]{20,})'$", part.strip())
            if lit:
                server_hashes.append(lit.group(1))
            else:
                mm = re.match(r"^_0x[0-9a-fA-F]+\((0x[0-9a-f]+)\)$", part.strip())
                if mm:
                    val = _lookup(int(mm.group(1), 16))
                    if val:
                        server_hashes.append(val)
    while len(server_hashes) < 3:
        server_hashes.append(_DEFAULT_SERVER_HASHES[len(server_hashes)])

    cid = next((t for t in tbl if isinstance(t, str) and len(t) > 45 and re.match(r"^[0-9a-f]{40,}", t)), "")
    ts = next((t for t in tbl if isinstance(t, str) and re.match(r"^\d{13}$", t)), str(int(time.time() * 1000)))
    return {
        "server_hashes": server_hashes,
        "client_hashes": [user_agent, val_a, val_c],
        "signals": {},
        "meta": {"v": "4", "challenge_id": cid, "timestamp": ts, "debug": "AA"},
    }


def solve_duck_challenge(raw_vqd_hash: str, user_agent: str) -> str:
    """حل تحدي JSA بالترتيب الثلاثي: V8 (py_mini_racer) -> Node.js -> Pure Python."""
    challenge_code = base64.b64decode(raw_vqd_hash).decode("utf-8", errors="ignore")
    dom_env = _DOM_MOCK_TEMPLATE.replace("__UA__", user_agent.replace('"', '\\"'))
    raw_res: dict[str, Any] | None = None

    # 1. V8 (py_mini_racer)
    try:
        from py_mini_racer import MiniRacer

        ctx = MiniRacer()
        ctx.eval(dom_env)
        ctx.eval(f"var __result=null,__error=null;({challenge_code}).then(r=>{{__result=JSON.stringify(r);}}).catch(e=>{{__error=String(e);}});")
        res_str = None
        for _ in range(80):
            res_str = ctx.eval("__result")
            if res_str:
                break
            time.sleep(0.01)
        if res_str:
            raw_res = json.loads(res_str)
    except Exception:
        raw_res = None

    # 2. Node.js
    if raw_res is None:
        node_bin = shutil.which("node")
        if node_bin:
            try:
                proc = subprocess.run(
                    [node_bin, "-e", f"{dom_env}\n({challenge_code}).then(r=>console.log(JSON.stringify(r))).catch(e=>{{console.error(e);process.exit(1);}});"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=10,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    raw_res = json.loads(proc.stdout.strip())
            except Exception:
                raw_res = None

    # 3. Pure Python Fallback
    if raw_res is None:
        raw_res = _solve_challenge_pure_python(challenge_code, user_agent)

    hashed_client = [base64.b64encode(hashlib.sha256(item.encode("utf-8")).digest()).decode("utf-8") for item in raw_res.get("client_hashes", [])]
    raw_res["client_hashes"] = hashed_client
    raw_res.setdefault("meta", {})
    raw_res["meta"]["origin"] = BASE_URL
    raw_res["meta"]["stack"] = STACK
    raw_res["meta"]["duration"] = str(random.randint(6, 22))
    return base64.b64encode(json.dumps(raw_res, separators=(",", ":")).encode("utf-8")).decode("utf-8")


# ======================================================================
# 🛠️ أدوات الشبكة، السحب الحي للموديلات، والملفات
# ======================================================================
def generate_dynamic_signals() -> str:
    """توليد إشارات تفاعل حية ديناميكية متنوعة في كل طلب."""
    now_ms = int(time.time() * 1000)
    start_offset = random.randint(2400, 9200)
    t1 = random.randint(35, 160)
    t2 = random.randint(max(300, t1 + 120), max(450, start_offset // 2))
    t3 = random.randint(max(t2 + 120, 900), start_offset - 80)
    events: list[dict[str, Any]] = [
        {"name": "onboarding_impression", "delta": t1},
        {"name": random.choice(["action", "focus"]), "delta": t2, "trusted": True},
        {"name": "startNewChat_free", "delta": t3},
    ]
    payload = {"start": now_ms - start_offset, "events": events, "end": start_offset + random.randint(40, 320)}
    return base64.b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("utf-8")


def fetch_live_fe_and_models(session: Any = None, force_refresh: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """سحب `x-fe-version` الحي ومصفوفة الموديلات مباشرة من صفحة وJS Duck.ai."""
    global _LIVE_FE_CACHE, _LIVE_MODELS_CACHE, STACK
    if _LIVE_FE_CACHE and _LIVE_MODELS_CACHE is not None and not force_refresh:
        return _LIVE_FE_CACHE, _LIVE_MODELS_CACHE

    fe_ver = FALLBACK_FE_VERSION
    live_models: list[dict[str, Any]] = []

    try:
        _, dyn_prof = generate_dynamic_profile()
        ua = dyn_prof["user_agent"]
        if _http_lib is not None:
            r_html = (session or _http_lib).get(f"{BASE_URL}/", headers={"User-Agent": ua}, timeout=20)
            html_txt = r_html.text
        else:
            req = _urllib_request.Request(f"{BASE_URL}/", headers={"User-Agent": ua})
            with _urllib_request.urlopen(req, timeout=20) as resp:
                html_txt = resp.read().decode("utf-8", errors="ignore")

        m_tag = re.search(r'data-version-tag="([^"]+)"', html_txt)
        m_sha = re.search(r'data-version-sha="([^"]+)"', html_txt)
        if m_tag:
            fe_ver = f"{m_tag.group(1)}-{m_sha.group(1) if m_sha else 'hash'}"

        m_js = re.search(r'(/dist/duckai-dist/entry\.duckai\.[^"\']+\.js)', html_txt)
        if m_js:
            js_url = BASE_URL + m_js.group(1)
            STACK = f"Error\nat l ({js_url}:2:2148242)\nat async {js_url}:2:1868221"
            if _http_lib is not None:
                js_txt = (session or _http_lib).get(js_url, headers={"User-Agent": ua}, timeout=25).text
            else:
                req2 = _urllib_request.Request(js_url, headers={"User-Agent": ua})
                with _urllib_request.urlopen(req2, timeout=25) as resp2:
                    js_txt = resp2.read().decode("utf-8", errors="ignore")

            for m in re.finditer(
                r'\{model:"([^"]+)",modelName:"([^"]*)",modelVariant:("[^"]*"|null),modelShortName:"([^"]*)",createdBy:"([^"]*)",modelType:"([^"]*)"(.*?)costRank:(\d+)',
                js_txt,
            ):
                mod_id, mname, _, sname, creator, mtype, rest, _ = m.groups()
                if mod_id == "voice-mode":
                    continue
                is_free = "r.ac.Free" in rest
                eff_m = re.search(r'supportedReasoningEffort:\[([^\]]*)\]', rest)
                effs = tuple(re.findall(r'"([^"]+)"', eff_m.group(1))) if eff_m else ()
                live_models.append(
                    {
                        "id": mod_id,
                        "display_name": f"{mname} {sname}".strip() or mod_id,
                        "created_by": creator,
                        "tier": "Free" if is_free else "Plus/Pro",
                        "free": is_free,
                        "model_type": mtype,
                        "supported_reasoning": effs,
                        "supports_vision": "inputImageSupport:{isAvailable:!0" in rest,
                        "supports_pdf": "inputFileSupport:{isAvailable:!0" in rest,
                        "supports_search": '"WebSearch"' in rest,
                        "supports_image_gen": '"GenerateImage"' in rest,
                    }
                )
    except Exception:
        pass

    if not live_models:
        live_models = [
            {"id": k, **v, "free": True}
            for k, v in MODEL_REGISTRY.items()
        ]

    _LIVE_FE_CACHE = fe_ver
    _LIVE_MODELS_CACHE = live_models
    return fe_ver, live_models


def get_all_models(live: bool = True, free_only: bool = False, force_refresh: bool = False) -> list[dict[str, Any]]:
    """واجهة API لسحب وإرجاع كافة الموديلات المتاحة على Duck.ai."""
    if not live:
        return [{"id": k, **v, "free": True} for k, v in MODEL_REGISTRY.items()]
    _, live_list = fetch_live_fe_and_models(force_refresh=force_refresh)
    merged: dict[str, dict[str, Any]] = {}
    for k, v in MODEL_REGISTRY.items():
        merged[k] = {"id": k, **v, "free": True}
    for item in live_list:
        mid = item["id"]
        if mid in merged:
            merged[mid].update({k: v for k, v in item.items() if k != "fallback"})
        else:
            merged[mid] = {**item, "fallback": DEFAULT_MODEL}
    res = list(merged.values())
    return [m for m in res if not free_only or m.get("free")]


def resolve_model_config(model_name: str) -> dict[str, Any]:
    """تحليل اسم الموديل والاختصارات وإرجاع قدراته وإعدادات التفكير الصحيحة له."""
    clean = MODEL_ALIASES.get((model_name or DEFAULT_MODEL).strip().lower(), (model_name or DEFAULT_MODEL).strip())
    if clean in MODEL_REGISTRY:
        return {"id": clean, **MODEL_REGISTRY[clean]}
    for m in get_all_models(live=True):
        if m["id"].lower() == clean.lower():
            effs = m.get("supported_reasoning") or ()
            def_r = "medium" if "medium" in effs else ("low" if "low" in effs else None)
            return {
                "id": m["id"],
                "display_name": m.get("display_name", m["id"]),
                "default_reasoning": def_r,
                "supported_reasoning": effs,
                "supports_vision": bool(m.get("supports_vision", True)),
                "supports_pdf": bool(m.get("supports_pdf", False)),
                "supports_search": bool(m.get("supports_search", True)),
                "supports_image_gen": bool(m.get("supports_image_gen", False)),
                "fallback": DEFAULT_MODEL if m["id"] != DEFAULT_MODEL else FALLBACK_MODEL,
            }
    return {
        "id": clean,
        "display_name": clean,
        "default_reasoning": "low",
        "supported_reasoning": ("none", "low"),
        "supports_vision": True,
        "supports_pdf": True,
        "supports_search": True,
        "supports_image_gen": True,
        "fallback": DEFAULT_MODEL,
    }


def resolve_file_path(path_str: str, label: str = "الملف") -> pathlib.Path | None:
    """التحقق من وجود الملف ودعم المسارات المطلقة والنسبية."""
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


def _encode_image_item(image_input: str | bytes, mime_hint: str = "image/png") -> dict[str, Any]:
    """تحويل صورة محلية أو بايتات أو data-URI إلى كائن content الرسمي الخاص بـ Duck.ai (من duck.ai.har)."""
    if isinstance(image_input, bytes):
        b64 = base64.b64encode(image_input).decode("ascii")
        return {"type": "image", "mimeType": mime_hint, "image": f"data:{mime_hint};base64,{b64}"}
    if image_input.startswith("data:image/"):
        mime = image_input.split(";", 1)[0].replace("data:", "")
        return {"type": "image", "mimeType": mime, "image": image_input}
    p = resolve_file_path(image_input, "الصورة")
    if not p:
        raise FileNotFoundError(f"تعذر العثور على الصورة: {image_input}")
    mime, _ = mimetypes.guess_type(str(p))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return {"type": "image", "mimeType": mime, "image": f"data:{mime};base64,{b64}"}


def _encode_file_attachment(file_path_str: str) -> tuple[dict[str, Any] | None, str | None]:
    """معالجة ملف مرفق: إذا كان PDF يُرسل بصيغة file/page-context أو كمرجع، وإذا كان نصياً يُدمج في البرومبت."""
    p = resolve_file_path(file_path_str, "الملف المرفق")
    if not p:
        return None, None
    if p.suffix.lower() == ".pdf":
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return {
            "type": "file",
            "content": b64,
            "encoding": "base64",
            "mimeType": "application/pdf",
            "filename": p.name,
        }, None
    content = p.read_text(encoding="utf-8", errors="replace")
    return None, f"--- محتوى الملف ({p.name}) ---\n{content}\n--- نهاية الملف ---"


# ======================================================================
# 🦆 العميل الشامل المتكامل DuckAIUltimateClient (الشات + Vision + الرسم + الصوت + API)
# ======================================================================
class DuckAIUltimateClient:
    """العميل الموحد الشامل لـ Duck.ai مع تدوير البروفايلات، البث اللحظي، والرسم والصور والصوت."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        keep_history: bool = False,
        proxy: str | None = None,
        rotate_per_turn: bool = True,
    ) -> None:
        self.model_cfg = resolve_model_config(model)
        self.model = self.model_cfg["id"]
        self.keep_history = keep_history
        self._proxy_list = [x.strip() for x in (proxy or "").split(",") if x.strip()]
        self._proxy_idx = random.randrange(len(self._proxy_list)) if self._proxy_list else 0
        self.proxy = self._proxy_list[self._proxy_idx] if self._proxy_list else None
        self.rotate_per_turn = rotate_per_turn
        self._turn_counter = 0
        self.messages: list[dict[str, Any]] = []
        self.profile_idx, self.profile = generate_dynamic_profile()
        self.vqd_hash: str | None = None
        self.conversation_id = str(uuid.uuid4())
        self.journey_id = uuid.uuid4().hex
        self.fe_version, _ = fetch_live_fe_and_models()
        self.session = self._create_session()

    def _create_session(self) -> Any:
        if HTTP_BACKEND == "curl_cffi":
            s = _http_lib.Session(impersonate=self.profile.get("impersonate", "chrome"))
        elif HTTP_BACKEND == "requests":
            s = _http_lib.Session()
        else:
            return None
        if self.proxy and hasattr(s, "proxies"):
            s.proxies.update({"http": self.proxy, "https": self.proxy})
        return s

    def close(self) -> None:
        if self.session is not None and hasattr(self.session, "close"):
            try:
                self.session.close()
            except Exception:
                pass

    def rotate_profile(self, verbose: bool = False) -> None:
        """التبديل التلقائي لبروفايل و User-Agent وبروكسي جديد ديناميكياً مع حفظ ذاكرة المحادثة."""
        self.close()
        prev_ua = self.profile.get("user_agent") if isinstance(self.profile, dict) else None
        self.profile_idx, self.profile = generate_dynamic_profile(prev_ua=prev_ua)
        if len(self._proxy_list) > 1:
            self._proxy_idx = (self._proxy_idx + 1) % len(self._proxy_list)
            self.proxy = self._proxy_list[self._proxy_idx]
        self.session = self._create_session()
        self.vqd_hash = None
        self.conversation_id = str(uuid.uuid4())
        self.journey_id = uuid.uuid4().hex
        if verbose:
            print(f"{Fore.YELLOW}🔄 [تدوير ديناميكي] الهوية الجديدة: {self.profile['name']}{Style.RESET_ALL}")

    def _prepare_dynamic_turn(self) -> None:
        """تغيير User-Agent والهوية تلقائياً قبل كل طلب/جولة جديدة عند تفعيل rotate_per_turn."""
        if self.rotate_per_turn and self._turn_counter > 0:
            self.rotate_profile()
        self._turn_counter += 1

    def reset_conversation(self) -> None:
        self.messages.clear()
        self.conversation_id = str(uuid.uuid4())
        self.journey_id = uuid.uuid4().hex
        self.vqd_hash = None

    def _accept_response_vqd(self, raw_header: str | None) -> None:
        """فك وحل ترويسة x-vqd-hash-1 العائدة من السيرفر لاستخدامها في الجولة التالية بدون خطأ 418."""
        if not raw_header or not raw_header.strip():
            return
        tok = raw_header.strip()
        try:
            decoded = base64.b64decode(tok).decode("utf-8", errors="ignore")
            if "server_hashes" in decoded and "client_hashes" in decoded:
                self.vqd_hash = tok
            elif "function" in decoded or "async" in decoded or "=>" in decoded:
                self.vqd_hash = solve_duck_challenge(tok, self.profile["user_agent"])
            else:
                self.vqd_hash = None
        except Exception:
            self.vqd_hash = None

    def _base_headers(self, include_journey: bool = True) -> dict[str, str]:
        hdrs = {
            "User-Agent": self.profile["user_agent"],
            "Accept-Language": self.profile.get("accept_language", "en-US,en;q=0.9"),
            "Origin": BASE_URL,
            "Referer": f"{BASE_URL}/",
            "sec-ch-ua": self.profile["sec_ch_ua"],
            "sec-ch-ua-mobile": self.profile.get("mobile", "?0"),
            "sec-ch-ua-platform": self.profile.get("platform", '"Windows"'),
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
        }
        if include_journey:
            hdrs["x-ddg-journey-id"] = self.journey_id
        if self.profile.get("sec_gpc"):
            hdrs["sec-gpc"] = self.profile["sec_gpc"]
        return hdrs

    def _http_get(self, url: str, headers: dict[str, str], timeout: int = 25) -> tuple[int, dict[str, str], str]:
        if self.session is not None:
            r = self.session.get(url, headers=headers, timeout=timeout)
            return r.status_code, dict(r.headers), r.text
        req = _urllib_request.Request(url, headers=headers, method="GET")
        try:
            with _urllib_request.urlopen(req, timeout=timeout) as resp:
                return resp.getcode(), dict(resp.headers), resp.read().decode("utf-8", errors="ignore")
        except _urllib_error.HTTPError as e:
            return e.code, dict(e.headers or {}), e.read().decode("utf-8", errors="ignore")

    def _preflight(self) -> None:
        hdrs = {**self._base_headers(), "Accept": "*/*"}
        for path in ("/country.json", "/duckchat/v1/capabilities", "/duckchat/v1/auth/token"):
            try:
                self._http_get(f"{BASE_URL}{path}", hdrs, timeout=15)
            except Exception:
                pass

    def _init_handshake(self, for_images: bool = False, preflight: bool = True) -> str:
        """مصافحة السيرفر واستخراج التحدي وحله ثلاثياً."""
        if preflight:
            self._preflight()
        for attempt in range(len(BROWSER_PROFILES)):
            hdrs = {**self._base_headers(), "Accept": "*/*", "x-vqd-accept": "1"}
            try:
                status, res_hdrs, body = self._http_get(f"{BASE_URL}/duckchat/v1/status", hdrs, timeout=25)
            except Exception:
                time.sleep(1)
                self.rotate_profile()
                continue

            if status == 429:
                wait_s = 4 * (attempt + 1)
                time.sleep(wait_s)
                self.rotate_profile()
                continue

            if status == 200:
                try:
                    data = json.loads(body)
                    if for_images and "fixedCostWindowUsage" in data:
                        w = data["fixedCostWindowUsage"].get("windows", [{}])
                        if w and w[0].get("isBlocked"):
                            self.rotate_profile()
                            continue
                except Exception:
                    pass

                raw_hash = next((v for k, v in res_hdrs.items() if k.lower() == "x-vqd-hash-1"), None)
                if raw_hash:
                    return solve_duck_challenge(raw_hash, self.profile["user_agent"])

            self.rotate_profile()

        raise DokoError("rate_limited", "⚠️ تعذر إتمام مصافحة Duck.ai (Rate Limit 429 أو البروفايلات مستهلكة حالياً).")

    def transcribe_audio(self, audio_path_or_bytes: str | bytes, mime_type: str = "audio/webm") -> str:
        """
        تفريغ الملفات والتسجيلات الصوتية إلى نص عبر POST /duckchat/v1/dictation
        (الميزة المكتشفة في duck.ai.har).
        """
        temp_file: pathlib.Path | None = None
        try:
            if isinstance(audio_path_or_bytes, bytes):
                audio_bytes = audio_path_or_bytes
                send_mime = mime_type
            else:
                p = resolve_file_path(audio_path_or_bytes, "الملف الصوتي")
                if not p:
                    raise FileNotFoundError(f"تعذر العثور على الصوت: {audio_path_or_bytes}")
                ext = p.suffix.lower()
                if ext in (".webm", ".ogg", ".mp4", ".m4a"):
                    audio_bytes = p.read_bytes()
                    send_mime = "audio/webm" if ext == ".webm" else ("audio/ogg" if ext == ".ogg" else "audio/mp4")
                elif shutil.which("ffmpeg"):
                    temp_file = p.parent / f"_temp_duck_{p.stem}.webm"
                    subprocess.run(["ffmpeg", "-y", "-i", str(p), "-c:a", "libopus", "-b:a", "24k", str(temp_file)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    if temp_file.exists() and temp_file.stat().st_size > 0:
                        audio_bytes = temp_file.read_bytes()
                        send_mime = "audio/webm"
                    else:
                        audio_bytes = p.read_bytes()
                        send_mime = mimetypes.guess_type(str(p))[0] or "audio/webm"
                else:
                    audio_bytes = p.read_bytes()
                    send_mime = mimetypes.guess_type(str(p))[0] or "audio/webm"

            self._prepare_dynamic_turn()
            if not self.vqd_hash:
                self.vqd_hash = self._init_handshake(for_images=False)

            for attempt in range(2):
                hdrs = {
                    **self._base_headers(include_journey=False),
                    "Accept": "*/*",
                    "Content-Type": send_mime,
                    "priority": "u=1, i",
                    "x-fe-signals": generate_dynamic_signals(),
                    "x-fe-version": self.fe_version,
                    "x-vqd-hash-1": self.vqd_hash or "",
                    "x-duckai-chat-model": self.model,
                }
                if self.session is not None:
                    r = self.session.post(f"{BASE_URL}/duckchat/v1/dictation", headers=hdrs, data=audio_bytes, timeout=45)
                    st, r_hdrs, r_txt = r.status_code, dict(r.headers), r.text
                else:
                    req = _urllib_request.Request(f"{BASE_URL}/duckchat/v1/dictation", data=audio_bytes, headers=hdrs, method="POST")
                    try:
                        with _urllib_request.urlopen(req, timeout=45) as resp:
                            st, r_hdrs, r_txt = resp.getcode(), dict(resp.headers), resp.read().decode("utf-8", errors="ignore")
                    except _urllib_error.HTTPError as e:
                        st, r_hdrs, r_txt = e.code, dict(e.headers or {}), e.read().decode("utf-8", errors="ignore")

                new_vqd = next((v for k, v in r_hdrs.items() if k.lower() == "x-vqd-hash-1"), None)
                if st == 200:
                    self._accept_response_vqd(new_vqd)
                elif st in (418, 429) and attempt == 0:
                    self.vqd_hash = None
                    if st == 429:
                        time.sleep(6)
                    self.rotate_profile()
                    self.vqd_hash = self._init_handshake(for_images=False)
                    continue

                if st != 200:
                    self.vqd_hash = None
                    if "ERR_BN_LIMIT" in r_txt:
                        raise DokoError("ip_blocked", f"⛔ ERR_BN_LIMIT على /dictation: {r_txt[:200]}", st)
                    raise DokoError("dictation_failed", f"فشل تفريغ الصوت (HTTP {st}): {r_txt[:200]}", st)

                data = json.loads(r_txt)
                text = (data.get("text") or "").strip()
                if not text:
                    raise DokoError("dictation_empty", f"لم يتم استخراج نص من الصوت: {data}")
                return text

            raise DokoError("dictation_failed", "تعذر إتمام تفريغ الصوت")
        finally:
            if temp_file and temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass

    def _build_chat_headers(self) -> dict[str, str]:
        return {
            **self._base_headers(),
            "Accept": "text/event-stream",
            "Accept-Encoding": "identity",
            "Content-Type": "application/json",
            "priority": "u=1, i",
            "x-duckai-consent-purposes": "user-location,image-generation,web-search",
            "x-duckai-continuation": "resubmit-context",
            "x-duckai-response-id": str(uuid.uuid4()),
            "x-duckai-tool-approval": "web-search",
            "x-fe-signals": generate_dynamic_signals(),
            "x-fe-version": self.fe_version,
            "x-vqd-hash-1": self.vqd_hash or "",
        }

    def _iter_post_sse(self, headers: dict[str, str], payload: dict[str, Any], timeout: int = 120) -> Iterator[tuple[str, Any]]:
        """تنفيذ POST /duckchat/v1/chat وقراءة أحداث SSE لحظياً مع كشف الصور والأخطاء."""
        url = f"{BASE_URL}/duckchat/v1/chat"
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf = ""

        if self.session is not None:
            resp = self.session.post(url, headers=headers, data=body_bytes, stream=True, timeout=timeout)
            new_tok = resp.headers.get("x-vqd-hash-1")
            if resp.status_code != 200:
                self.vqd_hash = None
                err_txt = b"".join(resp.iter_content()).decode("utf-8", errors="ignore")
                yield ("http_error", (resp.status_code, err_txt))
                return
            self._accept_response_vqd(new_tok)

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
                    data_part = line[5:].strip()
                    if data_part == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data_part)
                    except Exception:
                        continue
                    if isinstance(chunk, dict):
                        if chunk.get("action") == "error":
                            yield ("sse_error", chunk)
                            return
                        if "message" in chunk:
                            yield ("delta", chunk["message"])
                        elif chunk.get("role") == "ui-component" and chunk.get("name") == "generate-image":
                            yield ("image", chunk.get("data", {}))
                        elif "moderationToken" in str(chunk):
                            yield ("meta", chunk)
            buf += decoder.decode(b"", final=True)
            if buf.strip().startswith("data:") and buf.strip()[5:].strip() != "[DONE]":
                try:
                    chunk = json.loads(buf.strip()[5:].strip())
                    if "message" in chunk:
                        yield ("delta", chunk["message"])
                except Exception:
                    pass
        else:
            req = _urllib_request.Request(url, data=body_bytes, headers=headers, method="POST")
            try:
                with _urllib_request.urlopen(req, timeout=timeout) as resp:
                    r_hdrs = dict(resp.headers)
                    new_tok = next((v for k, v in r_hdrs.items() if k.lower() == "x-vqd-hash-1"), None)
                    self._accept_response_vqd(new_tok)
                    raw = resp.read().decode("utf-8", errors="ignore")
            except _urllib_error.HTTPError as e:
                self.vqd_hash = None
                yield ("http_error", (e.code, e.read().decode("utf-8", errors="ignore")))
                return
            for line in raw.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data_part = line[5:].strip()
                if data_part == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_part)
                    if "message" in chunk:
                        yield ("delta", chunk["message"])
                    elif chunk.get("role") == "ui-component" and chunk.get("name") == "generate-image":
                        yield ("image", chunk.get("data", {}))
                except Exception:
                    pass

    def _handle_sse_retry(self, code: int, body: str, attempt: int, for_images: bool = False) -> str:
        """التعامل الموحد مع أخطاء 418 و 429 و ERR_BN_LIMIT وإعادة المصافحة أو تدوير البروفايل."""
        if "ERR_BN_LIMIT" in body:
            raise DokoError("ip_blocked", f"⛔ السيرفر حظر الـ IP (ERR_BN_LIMIT): {body[:200]}", code)
        if code == 418 and attempt < 2:
            self.rotate_profile()
            self.vqd_hash = self._init_handshake(for_images=for_images)
            return "retry"
        if code == 429 and attempt < 2:
            time.sleep((7 if for_images else 6) * (attempt + 1))
            self.rotate_profile()
            return "retry"
        return f"HTTP {code}: {body[:200]}"

    def stream_chat(
        self,
        prompt: str,
        model: str | None = None,
        web_search: bool = True,
        reasoning: bool = True,
        reasoning_effort: str | None = None,
        images: list[str | bytes] | None = None,
        files: list[str] | None = None,
        history_override: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """
        بث الشات اللحظي مع دعم:
          - الموديلات الـ 6 المجانية + التراجع التلقائي (Auto-Fallback)
          - تفعيل WebSearch و Reasoning (المفكر) افتراضياً
          - قراءة الصور (Vision) والملفات (PDF/Code)
        """
        t0 = time.perf_counter()
        self._prepare_dynamic_turn()
        target_cfg = resolve_model_config(model or self.model)

        # تجهيز محتوى الرسالة (نص + صور + PDF/ملفات)
        content_items: list[dict[str, Any]] = []
        extra_text_blocks: list[str] = []
        pdf_items: list[dict[str, Any]] = []

        for fp in (files or []):
            f_item, txt_block = _encode_file_attachment(fp)
            if f_item:
                pdf_items.append(f_item)
            elif txt_block:
                extra_text_blocks.append(txt_block)

        full_user_text = ("\n\n".join(extra_text_blocks) + "\n\n" + prompt).strip() if extra_text_blocks else prompt
        content_items.append({"type": "text", "text": full_user_text})
        content_items.extend(pdf_items)
        for img in (images or []):
            content_items.append(_encode_image_item(img))

        base_hist = list(history_override) if history_override is not None else (list(self.messages) if self.keep_history else [])
        req_messages = base_hist + [{"role": "user", "content": content_items}]

        # سلسلة الموديلات مع التراجع التلقائي
        candidates = [target_cfg]
        fb_name = target_cfg.get("fallback")
        if fb_name and fb_name != target_cfg["id"]:
            candidates.append(resolve_model_config(fb_name))
        if DEFAULT_MODEL not in [c["id"] for c in candidates]:
            candidates.append(resolve_model_config(DEFAULT_MODEL))

        last_err = "تعذر الحصول على رد"
        for c_idx, cand in enumerate(candidates):
            active_model = cand["id"]
            if c_idx > 0:
                yield {"event": "fallback", "from_model": candidates[c_idx - 1]["id"], "to_model": active_model, "reason": last_err}

            # حساب reasoningEffort الصحيح لهذا الموديل
            eff = None
            if reasoning:
                supported = cand.get("supported_reasoning") or ()
                if reasoning_effort and reasoning_effort in supported:
                    eff = reasoning_effort
                else:
                    eff = cand.get("default_reasoning")

            for attempt in range(3):
                if not self.vqd_hash:
                    self.vqd_hash = self._init_handshake(for_images=False)

                payload: dict[str, Any] = {
                    "model": active_model,
                    "messages": req_messages,
                    "canUseTools": True,
                    "canUseApproxLocation": None,
                    "canDelegateImageGeneration": None,
                    "canShowGreeting": False,
                    "durableStream": {
                        "messageId": str(uuid.uuid4()),
                        "conversationId": self.conversation_id,
                        "publicKey": DEFAULT_PUBLIC_KEY,
                    },
                }
                if eff is not None:
                    payload["reasoningEffort"] = eff
                if web_search and cand.get("supports_search", True):
                    payload["metadata"] = {"toolChoice": {"WebSearch": True}}

                collected: list[str] = []
                retry_needed = False
                err_msg: str | None = None

                for ev_type, ev_val in self._iter_post_sse(self._build_chat_headers(), payload):
                    if ev_type == "http_error":
                        res = self._handle_sse_retry(*ev_val, attempt=attempt, for_images=False)
                        if res == "retry":
                            retry_needed = True
                        else:
                            err_msg = res
                        break
                    if ev_type == "sse_error":
                        err_msg = str(ev_val)
                        break
                    if ev_type == "delta":
                        collected.append(ev_val)
                        yield {"event": "delta", "delta": ev_val, "model": active_model}

                if retry_needed:
                    continue

                full_reply = "".join(collected).strip()
                if full_reply and not err_msg:
                    new_hist = base_hist + [
                        {"role": "user", "content": content_items},
                        {"role": "assistant", "content": full_reply},
                    ]
                    if self.keep_history:
                        self.messages = new_hist
                    yield {
                        "event": "done",
                        "text": full_reply,
                        "model": active_model,
                        "conversation_id": self.conversation_id,
                        "profile": self.profile["name"],
                        "user_agent": self.profile["user_agent"],
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "history": new_hist,
                    }
                    return

                last_err = err_msg or "استجابة فارغة"
                break

        raise DokoError("provider_unavailable", last_err)

    def generate_image(self, prompt: str, output_path: str | None = None, model: str | None = None) -> dict[str, Any]:
        """توليد صور احترافية عبر محرك GPT Image 2.5 بدقة 1024x1024 مع تدوير البروفايل عند نفاد الكوتا."""
        active_model = resolve_model_config(model or self.model)["id"]
        if not resolve_model_config(active_model).get("supports_image_gen", False):
            active_model = "gpt-6-luna"
        self._prepare_dynamic_turn()

        for attempt in range(3):
            if not self.vqd_hash:
                self.vqd_hash = self._init_handshake(for_images=True)

            payload: dict[str, Any] = {
                "model": active_model,
                "metadata": {"toolChoice": {"GenerateImage": True}},
                "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                "canUseTools": True,
                "reasoningEffort": "low",
                "canUseApproxLocation": None,
                "canDelegateImageGeneration": None,
                "canShowGreeting": False,
                "durableStream": {
                    "messageId": str(uuid.uuid4()),
                    "conversationId": self.conversation_id,
                    "publicKey": DEFAULT_PUBLIC_KEY,
                },
            }

            image_data: dict[str, Any] | None = None
            text_notes: list[str] = []
            retry_needed = False

            for ev_type, ev_val in self._iter_post_sse(self._build_chat_headers(), payload):
                if ev_type == "http_error":
                    res = self._handle_sse_retry(*ev_val, attempt=attempt, for_images=True)
                    if res == "retry":
                        retry_needed = True
                        break
                    raise DokoError("image_gen_failed", f"خطأ توليد الصورة {res}", ev_val[0])
                if ev_type == "delta":
                    text_notes.append(ev_val)
                elif ev_type == "image":
                    image_data = ev_val

            if retry_needed:
                continue

            if image_data and image_data.get("b64Image"):
                img_bytes = base64.b64decode(image_data["b64Image"])
                out = pathlib.Path(output_path) if output_path else (BASE_DIR / f"duck_image_{int(time.time())}.jpg")
                if not out.is_absolute():
                    out = BASE_DIR / out
                out.write_bytes(img_bytes)
                return {
                    "success": True,
                    "file_path": str(out),
                    "bytes_count": len(img_bytes),
                    "width": image_data.get("width", 1024),
                    "height": image_data.get("height", 1024),
                    "format": image_data.get("format", "jpeg"),
                    "duration_ms": image_data.get("generationDurationMs", 0),
                    "model": image_data.get("imageModelDisplayName", "GPT Image 2.5"),
                    "text_notes": "".join(text_notes).strip(),
                }

            if text_notes:
                return {"success": False, "error": "أرجع السيرفر نصاً بدلاً من صورة", "text": "".join(text_notes).strip()}
            raise DokoError("image_gen_failed", "لم يتم استلام صورة من السيرفر")

        raise DokoError("rate_limited", "تعذر توليد الصورة بعد عدة محاولات")


# ======================================================================
# 🔌 واجهة Python API القابلة للاستيراد + Live Stream
# ======================================================================
def stream_ask(
    messages: list[dict[str, str]] | str,
    model: str = DEFAULT_MODEL,
    web_search: bool = True,
    reasoning: bool = True,
    reasoning_effort: str | None = None,
    images: list[str | bytes] | None = None,
    files: list[str] | None = None,
    proxy: str | None = None,
) -> Iterator[dict[str, Any]]:
    """واجهة البث اللحظي لـ Duck.ai (Generator يرجع delta ثم done)."""
    if isinstance(messages, str):
        prompt_text = messages
        hist: list[dict[str, Any]] = []
    else:
        prompt_text = messages[-1]["content"] if messages else ""
        hist = [{"role": m.get("role", "user"), "content": [{"type": "text", "text": m.get("content", "")}]} for m in messages[:-1]]

    client = DuckAIUltimateClient(model=model, keep_history=False, proxy=proxy)
    try:
        for ev in client.stream_chat(
            prompt_text,
            model=model,
            web_search=web_search,
            reasoning=reasoning,
            reasoning_effort=reasoning_effort,
            images=images,
            files=files,
            history_override=hist,
        ):
            if ev["event"] == "done":
                yield {k: v for k, v in ev.items() if k != "history"}
            else:
                yield ev
    finally:
        client.close()


def ask(
    messages: list[dict[str, str]] | str,
    model: str = DEFAULT_MODEL,
    web_search: bool = True,
    reasoning: bool = True,
    reasoning_effort: str | None = None,
    images: list[str | bytes] | None = None,
    files: list[str] | None = None,
    proxy: str | None = None,
    stream: bool = False,
    on_delta: Callable[[str], None] | None = None,
) -> dict[str, Any] | Iterator[dict[str, Any]]:
    """استدعاء برمجي لـ Duck.ai يدعم الرد الكامل أو Live Stream عبر stream=True / on_delta."""
    gen = stream_ask(
        messages=messages,
        model=model,
        web_search=web_search,
        reasoning=reasoning,
        reasoning_effort=reasoning_effort,
        images=images,
        files=files,
        proxy=proxy,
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
        raise DokoError("provider_unavailable", "لم يرجع السيرفر استجابة")
    return {
        "text": done_payload["text"],
        "model": done_payload["model"],
        "conversation_id": done_payload["conversation_id"],
        "profile": done_payload.get("profile"),
        "user_agent": done_payload.get("user_agent"),
        "latency_ms": done_payload["latency_ms"],
    }


def analyze_vision(
    image_input: str | bytes,
    question: str = "اشرح محتوى هذه الصورة واقرأ كل النصوص فيها بدقة.",
    model: str = DEFAULT_MODEL,
    stream: bool = False,
    on_delta: Callable[[str], None] | None = None,
) -> dict[str, Any] | Iterator[dict[str, Any]]:
    """قراءة وفحص الصور مباشرة في Duck.ai (Vision)."""
    return ask(question, model=model, images=[image_input], stream=stream, on_delta=on_delta)


def generate_image(prompt: str, output_path: str | None = None, model: str = DEFAULT_MODEL, proxy: str | None = None) -> dict[str, Any]:
    """توليد ورسم الصور عبر GPT Image 2.5 في Duck.ai."""
    client = DuckAIUltimateClient(model=model, proxy=proxy)
    try:
        return client.generate_image(prompt, output_path=output_path, model=model)
    finally:
        client.close()


def transcribe_audio_bytes(audio_path_or_bytes: str | bytes, mime_type: str = "audio/webm", proxy: str | None = None) -> str:
    """تفريغ الصوت لنص عبر نقطة /duckchat/v1/dictation."""
    client = DuckAIUltimateClient(proxy=proxy)
    try:
        return client.transcribe_audio(audio_path_or_bytes, mime_type=mime_type)
    finally:
        client.close()


# ======================================================================
# 💻 واجهة CLI، Smart Router، قراءة chat_send.txt (1500 سطر)، والشات التفاعلي
# ======================================================================
def read_input_content(cfg: Config) -> tuple[str, str]:
    """قراءة السؤال من chat_send.txt مع تطبيق الحد الأقصى 1500 سطر افتراضياً."""
    p = resolve_file_path(cfg.input_file, "ملف الإدخال") if pathlib.Path(cfg.input_file).is_absolute() else (BASE_DIR / cfg.input_file)
    if p and p.exists() and p.is_file():
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        if raw:
            lines = raw.splitlines()
            if cfg.max_lines and len(lines) > cfg.max_lines:
                print(f"{Fore.YELLOW}✂️ تنبيه: الملف يحتوي {len(lines)} سطراً — تم اقتصاصه للحد الأقصى ({cfg.max_lines} سطر).{Style.RESET_ALL}")
                text = "\n".join(lines[: cfg.max_lines])
                label = f"{cfg.input_file} (أول {cfg.max_lines} سطر من {len(lines)})"
            else:
                text = raw
                label = f"{cfg.input_file} ({len(lines)} سطر)"
            if cfg.max_chars and len(text) > cfg.max_chars:
                text = text[: cfg.max_chars]
                label += f" [حد {cfg.max_chars} حرف]"
            return text, label
    return "", ""


def _save_outputs(cfg: Config, text: str, used_model: str, conv_id: str, history: list[dict[str, Any]]) -> None:
    """حفظ آخر رد وسجل المحادثة عند تفعيل save_files."""
    if not cfg.save_files:
        return
    out_p = pathlib.Path(cfg.output_file) if pathlib.Path(cfg.output_file).is_absolute() else (BASE_DIR / cfg.output_file)
    try:
        out_p.write_text(text, encoding="utf-8")
    except Exception:
        pass
    hist_p = pathlib.Path(cfg.history_file) if pathlib.Path(cfg.history_file).is_absolute() else (BASE_DIR / cfg.history_file)
    try:
        # إخفاء بيانات base64 الضخمة من ملف سجل التاريخ النصي
        clean_hist = []
        for msg in history:
            if isinstance(msg.get("content"), list):
                c_clean = [
                    {**c, "image": "[IMAGE_BASE64_OMITTED]"} if c.get("type") == "image" else c
                    for c in msg["content"]
                ]
                clean_hist.append({**msg, "content": c_clean})
            else:
                clean_hist.append(msg)
        hist_p.write_text(
            json.dumps(
                {
                    "conversationId": conv_id,
                    "model": used_model,
                    "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "turns_count": len(clean_hist) // 2,
                    "messages": clean_hist,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def run_chat_turn(
    client: DuckAIUltimateClient,
    prompt_text: str,
    cfg: Config,
    source_label: str = "مباشر",
    history_override: list[dict[str, Any]] | None = None,
) -> str | None:
    """تنفيذ دورة شات مع البث اللحظي وحفظ المخرجات."""
    stream_print = not (cfg.quiet or cfg.json_output or cfg.stream_json)
    m_cfg = resolve_model_config(cfg.model)

    if stream_print:
        print(f"{Fore.MAGENTA}┌─── 🦆 طلب Duck.ai ({source_label}) ────────────────────────┐")
        print(f"│ 🤖 الموديل : {Fore.YELLOW}{m_cfg['id']}{Fore.MAGENTA} | 🔍 ويب سيرش: {Fore.YELLOW}{'نعم' if cfg.web_search else 'لا'}{Fore.MAGENTA} | 🧠 تفكير: {Fore.YELLOW}{m_cfg['default_reasoning'] if cfg.reasoning else 'off'}{Fore.MAGENTA}")
        if cfg.image_inputs:
            print(f"│ 🖼️  Vision  : {Fore.YELLOW}{', '.join(cfg.image_inputs)}{Fore.MAGENTA}")
        if cfg.file_inputs:
            print(f"│ 📄 الملفات : {Fore.YELLOW}{', '.join(cfg.file_inputs)}{Fore.MAGENTA}")
        print(f"└────────────────────────────────────────────────────────┘{Style.RESET_ALL}\n")
        print(f"{Fore.GREEN}🦆 الرد المباشر ({m_cfg['id']}):{Style.RESET_ALL}")
        print(f"{Fore.WHITE}{'─' * 76}{Style.RESET_ALL}")

    final_text: str | None = None
    try:
        for ev in client.stream_chat(
            prompt_text,
            model=cfg.model,
            web_search=cfg.web_search,
            reasoning=cfg.reasoning,
            reasoning_effort=cfg.reasoning_effort,
            images=cfg.image_inputs,
            files=cfg.file_inputs,
            history_override=history_override,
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
                    print(f"{Fore.YELLOW}🔄 تراجع تلقائي إلى [{ev['to_model']}]...{Style.RESET_ALL}")
            elif name == "done":
                final_text = ev["text"]
                _save_outputs(cfg, final_text, ev["model"], ev["conversation_id"], ev["history"])
                if cfg.stream_json:
                    print(json.dumps({"event": "done", "text": final_text, "model": ev["model"], "profile": ev.get("profile"), "latency_ms": ev["latency_ms"]}, ensure_ascii=False), flush=True)
                elif stream_print:
                    sec = ev["latency_ms"] / 1000.0
                    print(f"\n{Fore.WHITE}{'─' * 76}{Style.RESET_ALL}")
                    print(f"{Fore.CYAN}⏱️  الزمن: {sec:.2f}s | 📝 {len(final_text):,} حرف | 🏷️ {ev['model']} | 🎭 {ev.get('profile', client.profile['name'])}{Style.RESET_ALL}")
    except Exception as exc:
        if cfg.stream_json:
            print(json.dumps({"event": "error", "message": str(exc)}, ensure_ascii=False), flush=True)
        elif stream_print or not cfg.json_output:
            print(f"\n{Fore.RED}❌ {exc}{Style.RESET_ALL}")
        else:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
    return final_text


def interactive_loop(cfg: Config, client: DuckAIUltimateClient) -> None:
    """حلقة شات تفاعلي مستمرة تشمل الشات، قراءة الصور، رسم الصور، الصوت، تبديل الموديلات."""
    cur_cfg = Config(**{**cfg.__dict__, "image_inputs": list(cfg.image_inputs), "file_inputs": list(cfg.file_inputs)})
    client.keep_history = True

    if cur_cfg.resume_session:
        hp = pathlib.Path(cur_cfg.history_file) if pathlib.Path(cur_cfg.history_file).is_absolute() else (BASE_DIR / cur_cfg.history_file)
        if hp.exists():
            try:
                saved = json.loads(hp.read_text(encoding="utf-8"))
                client.conversation_id = saved.get("conversationId") or client.conversation_id
                client.messages = list(saved.get("messages") or [])
                cur_cfg.model = saved.get("model") or cur_cfg.model
                print(f"{Fore.GREEN}♻️ تم استرجاع الجلسة ({len(client.messages) // 2} أدوار){Style.RESET_ALL}")
            except Exception:
                pass

    print(f"\n{Fore.CYAN}🦆 شات Duck.ai التفاعلي — الموديل: [{Fore.YELLOW}{cur_cfg.model}{Fore.CYAN}] | Backend: {HTTP_BACKEND}{Style.RESET_ALL}")
    print("📌 الأوامر: /draw \"وصف\" | /image \"صورة\" [سؤال] | /file \"pdf_أو_كود\" [سؤال] | /voice \"صوت\" | /model <id> | /models | /search on|off | /reset | exit\n")

    while True:
        try:
            turn = (len(client.messages) // 2) + 1
            user_input = input(f"{Fore.YELLOW}أنت [دور #{turn}] > {Style.RESET_ALL}").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q", "خروج"):
                print(f"{Fore.CYAN}👋 تم إنهاء الجلسة.{Style.RESET_ALL}")
                break

            try:
                tokens = [t.strip('"').strip("'") for t in shlex.split(user_input, posix=False)]
            except Exception:
                tokens = user_input.split()
            cmd = tokens[0].lower() if tokens else ""
            args = tokens[1:]

            if cmd in ("/reset", "/clear", "/تصفير"):
                client.reset_conversation()
                print(f"{Fore.GREEN}🧹 تم تصفير الجلسة وتوليد هوية جديدة.{Style.RESET_ALL}\n")
                continue

            if cmd == "/models":
                for m in get_all_models(live=True, free_only=True):
                    print(f"  • {Fore.YELLOW}{m['id']:<22}{Style.RESET_ALL} -> {m['display_name']} (reason={m.get('supported_reasoning')})")
                print()
                continue

            if cmd == "/model" and args:
                resolved = resolve_model_config(args[0])
                cur_cfg.model = resolved["id"]
                client.model = resolved["id"]
                print(f"{Fore.GREEN}✅ تم التبديل إلى: {resolved['id']} ({resolved['display_name']}){Style.RESET_ALL}\n")
                continue

            if cmd == "/search":
                cur_cfg.web_search = not (args and args[0].lower() in ("off", "false", "0", "لا"))
                print(f"{Fore.GREEN if cur_cfg.web_search else Fore.RED}🔍 البحث بالويب: {'مفعل' if cur_cfg.web_search else 'معطل'}{Style.RESET_ALL}\n")
                continue

            if cmd in ("/draw", "/gen", "/رسم"):
                prompt_img = " ".join(args) if args else "Cyberpunk futuristic pyramids at sunset"
                res = client.generate_image(prompt_img, output_path=cur_cfg.image_output, model=cur_cfg.model)
                print(f"{Fore.GREEN}🎨 النتيجة: {res}{Style.RESET_ALL}\n")
                continue

            if cmd in ("/voice", "/audio", "/صوت") and args:
                txt = client.transcribe_audio(args[0])
                print(f"{Fore.GREEN}🎙️ النص المستخرج: {txt}{Style.RESET_ALL}")
                sub_q = f"{txt}\n{' '.join(args[1:])}".strip()
                run_chat_turn(client, sub_q, Config(**{**cur_cfg.__dict__, "image_inputs": [], "file_inputs": []}), f"صوت #{turn}")
                continue

            if cmd in ("/image", "/img", "/صورة") and args:
                q = " ".join(args[1:]) if len(args) > 1 else "اشرح هذه الصورة بالتفصيل واقرأ ما فيها."
                run_chat_turn(client, q, Config(**{**cur_cfg.__dict__, "image_inputs": [args[0]], "file_inputs": []}), f"Vision #{turn}")
                continue

            if cmd in ("/file", "/pdf", "/ملف") and args:
                q = " ".join(args[1:]) if len(args) > 1 else "اقرأ هذا الملف واشرح محتواه."
                run_chat_turn(client, q, Config(**{**cur_cfg.__dict__, "image_inputs": [], "file_inputs": [args[0]]}), f"ملف #{turn}")
                continue

            if cur_cfg.smart_route and any(kw in user_input.lower() for kw in IMAGE_KEYWORDS):
                res = client.generate_image(user_input, output_path=cur_cfg.image_output, model=cur_cfg.model)
                print(f"{Fore.GREEN}🎨 النتيجة: {res}{Style.RESET_ALL}\n")
                continue

            run_chat_turn(client, user_input, Config(**{**cur_cfg.__dict__, "image_inputs": [], "file_inputs": []}), f"شات #{turn}")
        except (KeyboardInterrupt, EOFError):
            print(f"\n{Fore.CYAN}👋 تم إنهاء الجلسة.{Style.RESET_ALL}")
            break


def parse_cli_arguments() -> tuple[argparse.Namespace, Config, str | None]:
    """تحليل معاملات سطر الأوامر."""
    parser = argparse.ArgumentParser(
        description="🦆 ChatGPT Doko (Duck.ai) Unified Master Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", nargs="*", help="نص السؤال أو وصف الصورة")
    parser.add_argument("--cli", action="store_true", help="تشغيل جلسة الشات التفاعلي")
    parser.add_argument("-l", "--list-models", action="store_true", help="سحب وعرض كافة موديلات Duck.ai الحية")
    parser.add_argument("--all-models", action="store_true", help="عرض الموديلات المدفوعة أيضاً مع --list-models")
    parser.add_argument("-m", "--model", type=str, default=DEFAULT_MODEL, help=f"اسم الموديل (الافتراضي: {DEFAULT_MODEL})")
    parser.add_argument("-w", "--web-search", action="store_true", default=True, help="تفعيل البحث بالويب (مفعل افتراضياً)")
    parser.add_argument("--no-search", action="store_true", help="تعطيل البحث بالويب")
    parser.add_argument("--no-reasoning", action="store_true", help="تعطيل وضع المفكر/الاستدلال")
    parser.add_argument("--reasoning-effort", type=str, default=None, choices=["none", "low", "medium"], help="مستوى التفكير يدوياً")

    parser.add_argument("-i", "--image", action="append", default=[], help="مسار صورة لقراءتها بالـ Vision")
    parser.add_argument("-u", "--upload-file", action="append", default=[], help="مسار ملف PDF أو كود/نص")
    parser.add_argument("-v", "--voice", type=str, default=None, help="مسار ملف صوتي لتفريغه عبر dictation")
    parser.add_argument("--transcript-only", action="store_true", help="تفريغ الصوت لـ نص فقط")
    parser.add_argument("--gen-image", action="store_true", help="توليد صورة عبر GPT Image 2.5 بدلاً من الشات")
    parser.add_argument("--image-out", type=str, default=None, help="مسار حفظ الصورة المولدة")
    parser.add_argument("--smart", action="store_true", help="توجيه تلقائي ذكي بين الشات وتوليد الصور")

    parser.add_argument("-f", "--file", type=str, default="chat_send.txt", help="ملف الإدخال النصي")
    parser.add_argument("-o", "--output", type=str, default="chat_reply.txt", help="ملف حفظ الرد")
    parser.add_argument("--history-file", type=str, default="chat_history.json", help="ملف سجل المحادثة")
    parser.add_argument("--resume", action="store_true", help="استكمال الجلسة من chat_history.json")
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help=f"أقصى عدد أسطر (الافتراضي: {DEFAULT_MAX_LINES})")
    parser.add_argument("-c", "--max-chars", type=int, default=None, help="أقصى عدد حروف")
    parser.add_argument("--timeout", type=int, default=120, help="مهلة الطلب بالثواني")
    parser.add_argument("--proxy", type=str, default=None, help="بروكسي HTTP/SOCKS أو عدة بروكسيات مفصولة بفاصلة")
    parser.add_argument("--no-rotate", action="store_true", help="تعطيل تغيير User-Agent والبروفايل تلقائياً في كل طلب/دور")
    parser.add_argument("--quiet", action="store_true", help="إخفاء البانر والإحصائيات")
    parser.add_argument("--json", action="store_true", help="إخراج JSON نهائي")
    parser.add_argument("--stream-json", action="store_true", help="بث حي لحظي NDJSON سطر بسطر")

    args = parser.parse_args()
    prompt_str = " ".join(args.prompt).strip() if args.prompt else None

    cfg = Config(
        model=resolve_model_config(args.model)["id"],
        web_search=not args.no_search,
        reasoning=not args.no_reasoning,
        reasoning_effort=args.reasoning_effort,
        image_inputs=list(args.image or []),
        file_inputs=list(args.upload_file or []),
        voice_path=args.voice,
        transcript_only=args.transcript_only,
        gen_image=args.gen_image,
        image_output=args.image_out,
        smart_route=args.smart,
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
        models = get_all_models(live=True, free_only=not args.all_models)
        if args.json:
            print(json.dumps({"total": len(models), "models": models}, ensure_ascii=False, indent=2))
        else:
            print(f"\n{Fore.GREEN}📦 موديلات Duck.ai الحية ({len(models)}):{Style.RESET_ALL}")
            for m in models:
                print(f"  • {Fore.YELLOW}{m['id']:<24}{Style.RESET_ALL} [{m.get('tier', 'Free')}] -> {m.get('display_name')} | reasoning={m.get('supported_reasoning')}")
        return

    client = DuckAIUltimateClient(model=cfg.model, proxy=cfg.proxy, rotate_per_turn=cfg.rotate_per_turn)
    try:
        if not (cfg.quiet or cfg.json_output or cfg.stream_json):
            print(f"\n{Fore.GREEN}╔{'═' * 76}╗")
            print(f"║  🦆 ChatGPT Doko (Duck.ai) Unified Engine — Pure Requests + Live Stream   ║")
            print(f"╚{'═' * 76}╝{Style.RESET_ALL}")
            rot_lbl = "✅ ديناميكي كل طلب" if cfg.rotate_per_turn else "❌ ثابت"
            print(f"{Fore.CYAN}🌐 HTTP: {HTTP_BACKEND} | 🏷️ الموديل: {Fore.YELLOW}{cfg.model}{Fore.CYAN} | 🔍 ويب: {'✅' if cfg.web_search else '❌'} | 🧠 مفكر: {'✅' if cfg.reasoning else '❌'} | 🔄 تدوير: {rot_lbl} | 📏 حد: {cfg.max_lines} سطر{Style.RESET_ALL}\n")

        if cfg.voice_path:
            txt = client.transcribe_audio(cfg.voice_path)
            if cfg.transcript_only:
                if cfg.json_output:
                    print(json.dumps({"text": txt}, ensure_ascii=False))
                else:
                    print(f"{Fore.GREEN}🎙️ النص المستخرج:\n{Fore.WHITE}{txt}{Style.RESET_ALL}")
                return
            combined = f"{txt}\n{cli_prompt}".strip() if cli_prompt else txt
            reply = run_chat_turn(client, combined, cfg, "تفريغ صوتي")
            if cfg.json_output:
                print(json.dumps({"text": reply, "transcript": txt, "model": cfg.model}, ensure_ascii=False))
            return

        if cfg.gen_image:
            img_prompt = cli_prompt or read_input_content(cfg)[0] or "A futuristic glowing cyber duck in neon space"
            res = client.generate_image(img_prompt, output_path=cfg.image_output, model=cfg.model)
            print(json.dumps(res, ensure_ascii=False, indent=2) if cfg.json_output else f"🎨 {res}")
            return

        if args.cli:
            interactive_loop(cfg, client)
            return

        hist_override = None
        if cfg.resume_session:
            hp = pathlib.Path(cfg.history_file) if pathlib.Path(cfg.history_file).is_absolute() else (BASE_DIR / cfg.history_file)
            if hp.exists():
                try:
                    saved = json.loads(hp.read_text(encoding="utf-8"))
                    client.conversation_id = saved.get("conversationId") or client.conversation_id
                    hist_override = list(saved.get("messages") or [])
                except Exception:
                    pass

        if cli_prompt or cfg.image_inputs or cfg.file_inputs:
            q = cli_prompt or "اشرح محتوى المرفقات بالتفصيل."
            if cfg.smart_route and not cfg.image_inputs and any(kw in q.lower() for kw in IMAGE_KEYWORDS):
                res = client.generate_image(q, output_path=cfg.image_output, model=cfg.model)
                print(json.dumps(res, ensure_ascii=False, indent=2) if cfg.json_output else f"🎨 {res}")
                return
            reply = run_chat_turn(client, q, cfg, "CLI", history_override=hist_override)
            if cfg.json_output:
                print(json.dumps({"text": reply, "model": cfg.model, "conversation_id": client.conversation_id}, ensure_ascii=False))
            elif reply is None:
                sys.exit(1)
            return

        file_prompt, label = read_input_content(cfg)
        if file_prompt:
            reply = run_chat_turn(client, file_prompt, cfg, label, history_override=hist_override)
            if cfg.json_output:
                print(json.dumps({"text": reply, "model": cfg.model, "conversation_id": client.conversation_id}, ensure_ascii=False))
            elif reply is None:
                sys.exit(1)
            return

        interactive_loop(cfg, client)
    finally:
        client.close()


if __name__ == "__main__":
    main()

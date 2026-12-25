"""Standalone auto-refresher pushing live Capriole-verified proxies into :8029 (/reload)."""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import importlib.util
import ipaddress
import json
import logging
import os
from pathlib import Path
import queue
import random
import re
import statistics
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

from curl_cffi import requests as cffi_requests
import httpx

import network_state

try:
    import yaml
except ImportError:  # proxy_sources.yaml is optional; the built-in feeds below still work without PyYAML
    yaml = None

LOG = logging.getLogger("capriole_proxy.refresher")

# Probe threads per wave (was 40): fewer parallel TLS handshakes for CPU and network.
MAX_PROBE_THREADS = 20
# Round 3: a plain TCP connect check drops dead free proxies (about 3 in 4) before any curl/TLS probe.
TCP_PREFILTER_TIMEOUT_SEC = 1.2
TCP_PREFILTER_MAX_CONCURRENT = 60
TCP_PREFILTER_BUDGET_SEC = 4.0
# Round 4: a check where nearly every connect succeeds almost at once is answered by a local transparent proxy,
# not by the remote hosts; the filter then drops nothing.
TCP_TRANSPARENT_MIN_CHECKED = 20
TCP_TRANSPARENT_ALIVE_RATIO = 0.90
TCP_TRANSPARENT_MEDIAN_MS = 10.0
# Set by collect_candidates() in the calling thread: how many fresh candidates (Tier 1 + proxy_sources.yaml)
# this call produced (yaml_count), and how many of them came from Tier 1 (tier1_count).
_COLLECT_STATE = threading.local()

# Round 4: proxies that failed the verified-TLS probe with a certificate error (curl 60, a proxy that
# intercepts TLS) are skipped for 24 h. In memory only, bounded, and filled only by the real probe.
CERT_FAIL_TTL_SEC = 86400.0
CERT_FAIL_CACHE_MAX = 2000
_CERT_FAIL_CACHE: Dict[str, float] = {}  # proxy url -> skip until (_CERT_CLOCK); insertion order = age
_CERT_FAIL_LOCK = threading.Lock()
_CERT_CLOCK: Callable[[], float] = time.monotonic
_CERT_ERROR_MARKERS: Tuple[str, ...] = (
    "curl: (60)", "curl_60", "certificate", "self signed", "self-signed", "unable to get local issuer",
)

# :8029 rejects new entries past max_pool_size = 100 ("Pool at maximum capacity"); stay below it.
SAFE_POOL_TARGET = 98
# Where the next refresh starts scanning candidates, so later calls reach entries past the first wave.
_SCAN_CURSOR = 0
_CURSOR_LOCK = threading.Lock()
# Round 6: candidates settled so far in a pass that has found nothing yet. Not empty = the last refresh ended with
# 0 hits before reaching the whole list, so the next one goes on from _SCAN_CURSOR and leaves these out, even with a
# fresh YAML batch. URLs, not positions: feeds and the certificate cache change the list between two refreshes.
_PASS_SETTLED: Set[str] = set()
# (number of finished refreshes, candidates the last one left unscanned after 0 hits). capriole_wire compares the
# number before and after a refresh to tell whether a quick second attempt has anything new to look at.
_SCAN_REPORT: Tuple[int, int] = (0, 0)

CAPRIOLE_PROBE_URL = "https://www.capriole.ai/api/ai/app/bootstrap"
# Round 5: the probe uses the same TLS fingerprint as the stream client (capriole_wire.DEFAULT_IMPERSONATE),
# and a second, shorter pass confirms each hit.
PROBE_IMPERSONATE = "chrome131"
PROBE_CONFIRM_TIMEOUT_SEC = 4.0
CAPRIOLE_APP_PROBE_HEADERS: Dict[str, str] = {
    "user-agent": "CaprioleAI/1.1.3 (Android 14; SM-S921B) build/14",
    "X-Capriole-Client": "app",
    "x-mobile": "1",
    "x-country": "eg",
    "x-expo-sdk-version": "54.0.0",
    "Accept": "application/json",
}

ROOT_DIR = Path(__file__).resolve().parent
CANDIDATE_02_DIRS: Tuple[Path, ...] = (ROOT_DIR,)
CUSTOM_PROXY_FILES: Tuple[Path, ...] = (ROOT_DIR / "custom_proxies.txt",)

EXTRA_DRIVE_SOURCE: Dict[str, str] = {
    "name": "Additional_Classic_Drive",
    "url": "",
    "type": "pipe",
}

# proxy_sources.yaml (round 2, 2026-12-22): a few weighted sources per call, a short read each, a cooldown when one fails.
PROXY_SOURCES_YAML_NAME = "proxy_sources.yaml"
YAML_ALLOWED_TIERS = frozenset({"checked", "curated_api", "public_socks5"})
YAML_ALLOWED_PARSERS = frozenset({"raw_lines", "json_geonode"})
YAML_PROTOCOL_SCHEME: Dict[str, str] = {"socks5h": "socks5h", "socks5": "socks5h", "http": "http", "https": "http"}
YAML_MAX_SOURCES_PER_CALL = 8
YAML_MAX_CANDIDATES_PER_SOURCE = 60
# Round 4: an even split between socks5h and http (HTTP CONNECT) sources, instead of 6 + 2.
YAML_MAX_SOCKS5H_SOURCES = 4
YAML_MAX_HTTP_SOURCES = 4
YAML_FETCH_TIMEOUT_SEC = 5.0
YAML_MAX_LINES_PARSED = 5000
YAML_COOLDOWN_BASE_SEC = 30.0
YAML_COOLDOWN_CAP_SEC = 3600.0
_YAML_CACHE: Dict[str, Any] = {}
_SOURCE_STATE: Dict[str, Tuple[float, int]] = {}  # source id -> (cooldown until, monotonic; consecutive failures)
_SOURCE_LOCK = threading.Lock()

# Round 4 (2026-12-22): the four feeds that passed the verified-TLS Capriole probe locally. They are fetched
# right after custom_proxies.txt. ordered=True: the files list the fastest proxies first, so the first
# YAML_MAX_CANDIDATES_PER_SOURCE entries are kept as they are (no random sample).
TIER1_VERIFIED_SOURCES: Tuple[Dict[str, Any], ...] = (
    {"id": "tier1_monosans_http", "url": "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/http.txt",
     "parser": "raw_lines", "scheme": "http", "weight": 1.0, "ordered": True},
    # Default http; lines that carry socks5:// become socks5h:// (see _yaml_candidate).
    {"id": "tier1_proxmint_elite", "url": "https://raw.githubusercontent.com/proxmint/free-proxy-list/main/proxies/elite.txt",
     "parser": "raw_lines", "scheme": "http", "weight": 1.0, "ordered": True},
    {"id": "tier1_stormsia_socks5", "url": "https://raw.githubusercontent.com/stormsia/proxy-list/main/socks5.txt",
     "parser": "raw_lines", "scheme": "socks5h", "weight": 1.0, "ordered": True},
    {"id": "tier1_monosans_socks5", "url": "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/socks5.txt",
     "parser": "raw_lines", "scheme": "socks5h", "weight": 1.0, "ordered": True},
)
# PROXY-CACHE-EVICT-HYBRID-01: a small hand-picked layer after Tier 1. Each call takes at most
# CURATED_MAX_SOURCES_PER_CALL of them (rotating, both protocols), out of the YAML_MAX_SOURCES_PER_CALL slots that
# proxy_sources.yaml otherwise fills, so a call downloads as many lists as before.
CURATED_MAX_SOURCES_PER_CALL = 4
CURATED_CHECKED_SOURCES: Tuple[Dict[str, Any], ...] = tuple(
    {"id": sid, "url": f"https://raw.githubusercontent.com/{path}", "parser": "raw_lines", "scheme": scheme, "weight": 1.0}
    for sid, scheme, path in (
        ("curated_clearproxy_http", "http", "ClearProxy/checked-proxy-list/main/http/raw/all.txt"),
        ("curated_clearproxy_socks5", "socks5h", "ClearProxy/checked-proxy-list/main/socks5/raw/all.txt"),
        ("curated_vakhov_http", "http", "vakhov/fresh-proxy-list/master/http.txt"),
        ("curated_vakhov_socks5", "socks5h", "vakhov/fresh-proxy-list/master/socks5.txt"),
        ("curated_yakumo_http", "http", "elliottophellia/yakumo/master/results/http/global/http_checked.txt"),
        ("curated_yakumo_socks5", "socks5h", "elliottophellia/yakumo/master/results/socks5/global/socks5_checked.txt"),
        ("curated_dpangestuw_http", "http", "dpangestuw/Free-Proxy/master/http_proxies.txt"),
        ("curated_dpangestuw_socks5", "socks5h", "dpangestuw/Free-Proxy/master/socks5_proxies.txt"),
    )
)
# Never fetched: the proxmint JSON API parsed to 0 lines (elite.txt above is the usable feed).
SKIPPED_SOURCE_IDS = frozenset({"proxmint_socks5_api"})
SKIPPED_SOURCE_URL_MARKERS: Tuple[str, ...] = ("proxmint.com/api",)
# Overlapping mirrors with many certificate failures or timeouts: they only fill YAML slots that are left over.
DEMOTED_SOURCE_URL_MARKERS: Tuple[str, ...] = ("hookzof/", "api.proxyscrape.com/v4/", "proxylist.geonode.com")
# Exit IPs some JSON feeds report per proxy (url -> ip), for de-duplication without extra requests.
_EXIT_IP_HINTS: Dict[str, str] = {}
_EXIT_IP_HINTS_MAX = 5000
_EXIT_IP_LOCK = threading.Lock()

FAST_PROTOCOL_SOURCES: Tuple[Tuple[str, str], ...] = (
    ("socks5h", "https://raw.githubusercontent.com/proxifly/free-proxy-list/main/proxies/protocols/socks5/data.txt"),
    ("socks5h", "https://raw.githubusercontent.com/hookzof/socks5_list/master/proxy.txt"),
    ("http", "https://raw.githubusercontent.com/proxifly/free-proxy-list/main/proxies/protocols/https/data.txt"),
    ("http", "https://raw.githubusercontent.com/roosterkid/openproxylist/main/HTTPS_RAW.txt"),
)


# LOCK360: while the local line is down every list "fails"; that says nothing about the lists.
BLIP_SOURCE_COOLDOWN_SEC = 15.0
# LOCK360: the last good set of public candidates, for the minutes after an outage when most lists cannot be read.
# Off unless CAPRIOLE_CANDIDATES_FALLBACK_ENABLED=1. Only what the public feeds listed in this file and in
# proxy_sources.yaml returned is kept: never an entry with "@", custom_proxies.txt or a private sheet.
FALLBACK_PATH = ROOT_DIR / "logs" / ".candidates_fallback.json"
FALLBACK_SAVE_MIN = 100
FALLBACK_SAVE_MAX = 600
FALLBACK_USE_BELOW = 20
FALLBACK_FILL_TO = 300
FALLBACK_MAX_AGE_SEC = 86400.0
_FALLBACK_LOCK = threading.Lock()
_FALLBACK_MEMORY: Tuple[float, List[str]] = (0.0, [])  # (saved at, wall clock; urls)

# LOCK360: elastic reserve. One turn at a time needs the base; every further one at the same time adds a few.
DEFAULT_ELASTIC_BASE = 15
DEFAULT_ELASTIC_PER_WORKER = 5
DEFAULT_ELASTIC_MAX = 45
ELASTIC_MEMORY_SEC = 600.0
_WORKERS: Deque[Tuple[float, int]] = deque()  # (monotonic, turns at once), counts falling: the first is the peak
_WORKERS_LOCK = threading.Lock()


def _load_02_helpers() -> Tuple[List[Dict[str, str]], Optional[Callable[[str], str]]]:
    for pdir in CANDIDATE_02_DIRS:
        if not pdir.is_dir():
            continue
        priv: List[Dict[str, str]] = []
        norm_fn: Optional[Callable[[str], str]] = None
        eng_path = pdir / "01_proxy_engine" / "proxy_engine.py"
        util_path = pdir / "04_proxy_auth_normalizer" / "proxy_utils.py"
        for name, path in (("_p_eng_8030", eng_path), ("_p_util_8030", util_path)):
            if not path.is_file():
                continue
            try:
                spec = importlib.util.spec_from_file_location(name, str(path))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    if "eng" in name:
                        priv = list(getattr(mod, "PRIVATE_SOURCES", []))
                    else:
                        norm_fn = getattr(mod, "normalize_proxy_url", None)
            except Exception:
                continue
        if priv or norm_fn:
            return priv, norm_fn
    return [], None


def _normalize_candidate(raw: str, norm_fn: Optional[Callable[[str], str]], default_scheme: str = "http") -> str:
    s = str(raw or "").strip()
    if not s or s.startswith("#") or ":" not in s:
        return ""
    if "://" in s:
        return s.replace("socks5://", "socks5h://", 1) if s.lower().startswith("socks5://") else s
    if norm_fn is not None and default_scheme == "http":
        try:
            res = str(norm_fn(s) or "").strip()
            if res:
                return res.replace("socks5://", "socks5h://", 1) if res.lower().startswith("socks5://") else res
        except Exception:
            pass
    parts = s.split(":")
    if len(parts) > 4:
        return f"{default_scheme}://{parts[2]}:{':'.join(parts[3:])}@{parts[0]}:{parts[1]}"
    if len(parts) == 4:
        h, p, u, pw = parts
        return f"{default_scheme}://{u}:{pw}@{h}:{p}"
    return f"{default_scheme}://{s}"


def _proxy_sources_yaml_path() -> Optional[Path]:
    env = os.environ.get("PROXY_SOURCES_YAML_PATH", "").strip()
    if env:
        return Path(env) if Path(env).is_file() else None
    for pdir in CANDIDATE_02_DIRS:
        p = pdir / PROXY_SOURCES_YAML_NAME
        if p.is_file():
            return p
    return None


def _is_skipped_source(source_id: str, url: str) -> bool:
    low = str(url or "").lower()
    return str(source_id or "") in SKIPPED_SOURCE_IDS or any(m in low for m in SKIPPED_SOURCE_URL_MARKERS)


def _layer_enabled(flag_name: str) -> bool:
    flag = os.environ.get(flag_name, "").strip()
    if flag in ("0", "1"):
        return flag == "1"
    return not os.environ.get("PROXY_SOURCES_YAML_PATH", "").strip()


def _tier1_enabled() -> bool:
    """PROXY_TIER1_SOURCES=0 turns Tier 1 off, =1 forces it on. Unset: on, unless PROXY_SOURCES_YAML_PATH
    points at a custom registry (tests and experiments that want only that file's sources)."""
    return _layer_enabled("PROXY_TIER1_SOURCES")


def _curated_enabled() -> bool:
    """PROXY_CURATED_SOURCES, with the same rules as PROXY_TIER1_SOURCES."""
    return _layer_enabled("PROXY_CURATED_SOURCES")


def load_yaml_sources() -> List[Dict[str, Any]]:
    """Enabled raw_lines/json_geonode sources of the allowed tiers and protocols; [] when unavailable or invalid."""
    if yaml is None:
        return []
    path = _proxy_sources_yaml_path()
    if path is None:
        return []
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if _YAML_CACHE.get("key") == key:
            return list(_YAML_CACHE["sources"])
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        raw = data.get("sources") if isinstance(data, dict) else None
        if not isinstance(raw, list):
            raise ValueError("no sources list")
    except Exception as exc:
        LOG.warning("proxy_sources.yaml unusable (%s); using built-in feeds", type(exc).__name__)
        _YAML_CACHE.clear()
        return []
    picked: List[Dict[str, Any]] = []
    for i, src in enumerate(raw):
        if not isinstance(src, dict) or src.get("enabled") is not True:
            continue
        url = str(src.get("url") or "").strip()
        tier = str(src.get("tier") or "").lower()
        parser = str(src.get("parser") or "").lower()
        scheme = YAML_PROTOCOL_SCHEME.get(str(src.get("protocol") or "").lower())
        if tier not in YAML_ALLOWED_TIERS or parser not in YAML_ALLOWED_PARSERS or not scheme:
            continue
        if not url.lower().startswith(("https://", "http://")):
            continue
        sid = str(src.get("id") or f"source_{i}")
        if _is_skipped_source(sid, url):
            continue
        try:
            weight = max(0.01, float(src.get("weight") or 1.0))
        except (TypeError, ValueError):
            weight = 1.0
        picked.append({
            "id": sid, "url": url, "parser": parser, "scheme": scheme, "weight": weight,
            "ordered": src.get("ordered") is True,
            "demoted": any(m in url.lower() for m in DEMOTED_SOURCE_URL_MARKERS),
        })
    _YAML_CACHE.update(key=key, sources=picked)
    return list(picked)


def _pick_by_protocol(pool: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """The first `n` of `pool`, split evenly between socks5h and http as far as the pool allows."""
    if n <= 0:
        return []
    socks = [s for s in pool if s["scheme"] == "socks5h"][: min(YAML_MAX_SOCKS5H_SOURCES, (n + 1) // 2)]
    http = [s for s in pool if s["scheme"] != "socks5h"][: min(YAML_MAX_HTTP_SOURCES, n - len(socks))]
    got = socks + http
    return got + [s for s in pool if s not in got][: n - len(got)]


def _select_yaml_sources(sources: List[Dict[str, Any]], k: int = YAML_MAX_SOURCES_PER_CALL) -> List[Dict[str, Any]]:
    """Weighted shuffle (key = u ** (1 / weight)) over the sources not cooling down; at most k.

    Up to YAML_MAX_SOCKS5H_SOURCES socks5h and YAML_MAX_HTTP_SOURCES http sources (an even split); free
    slots are filled from the rest of the shuffle. Demoted mirrors rank after every other source.
    """
    k = max(0, k)
    now = time.monotonic()
    with _SOURCE_LOCK:
        ready = [s for s in sources if _SOURCE_STATE.get(s["id"], (0.0, 0))[0] <= now]
    scoring = _scoring_enabled()
    weight_of = {s["id"]: source_score(s) if scoring else s["weight"] for s in ready}
    shuffled = sorted(ready, key=lambda s: random.random() ** (1.0 / weight_of[s["id"]]), reverse=True)
    if scoring:  # a demoted mirror has a low starting score instead, so it can earn its way up
        return _pick_by_protocol(shuffled, k)

    chosen = _pick_by_protocol([s for s in shuffled if not s.get("demoted")], k)
    return chosen + _pick_by_protocol([s for s in shuffled if s.get("demoted")], k - len(chosen))


def _mark_source(source_id: str, ok: bool) -> None:
    with _SOURCE_LOCK:
        if ok:
            _SOURCE_STATE.pop(source_id, None)
            return
        if network_state.is_blip_active():
            _SOURCE_STATE[source_id] = (time.monotonic() + BLIP_SOURCE_COOLDOWN_SEC, _SOURCE_STATE.get(source_id, (0.0, 0))[1])
            return
        fails = _SOURCE_STATE.get(source_id, (0.0, 0))[1] + 1
        wait = min(YAML_COOLDOWN_CAP_SEC, YAML_COOLDOWN_BASE_SEC * (2 ** (fails - 1)))
        _SOURCE_STATE[source_id] = (time.monotonic() + wait, fails)


_HOST_PORT_RE = re.compile(r"^(?:[^\s@/:]+:[^\s@/]+@)?[A-Za-z0-9.\-]+:\d{2,5}$")


_LOOPBACK_HOST_PREFIXES: Tuple[str, ...] = ("localhost", "127.", "::1")  # the same prefixes :8029 rejects


def _proxy_host(url: str) -> str:
    """Host of a proxy URL (IPv6 without brackets), lower case; "" when there is none."""
    s = str(url or "").strip()
    rest = s.split("://", 1)[1] if "://" in s else s
    rest = rest.rsplit("@", 1)[-1].split("/", 1)[0]
    if rest.startswith("["):
        return rest[1:].split("]", 1)[0].lower()
    return rest.split(":", 1)[0].lower() if rest.count(":") <= 1 else rest.lower()


def _host_ip(host: str) -> Any:
    """ip_address(host); an IPv6 address written without brackets still has its port at the end."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        if host.count(":") < 2:
            raise
        return ipaddress.ip_address(host.rsplit(":", 1)[0])


def _is_usable_proxy_host(url: str, *, allow_private: bool = True) -> bool:
    """False for IPv6 (this line and the target are IPv4 only), and for loopback/localhost, unspecified,
    link-local and multicast hosts, which :8029 /reload rejects or which can never be a remote proxy. allow_private=False also drops private and reserved ranges, as
    :8029 does in production (the real refresh path; tests use 10.x and 192.168.x stand-ins)."""
    host = _proxy_host(url)
    if not host:
        return False
    if host.startswith(_LOOPBACK_HOST_PREFIXES) or host.endswith(".localhost"):
        return False
    try:
        ip = _host_ip(host)
    except ValueError:
        return True  # a hostname: :8029 accepts it
    if ip.version == 6:
        return False
    if ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_multicast:
        return False
    return allow_private or not (ip.is_private or ip.is_reserved)


def _yaml_candidate(entry: str, scheme: str) -> str:
    s = str(entry or "").strip()
    if not s or s.startswith("#"):
        return ""
    s = s.split()[0]
    if "://" in s:
        given, s = s.split("://", 1)
        scheme = YAML_PROTOCOL_SCHEME.get(given.lower(), "")
        if not scheme:
            return ""  # socks4 and other schemes
    s = s.rstrip("/")
    if not _HOST_PORT_RE.match(s):
        return ""
    u = f"{scheme}://{s}"
    return u if _is_usable_proxy_host(u) else ""


def _parse_yaml_source(text: str, src: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if src["parser"] == "json_geonode":
        rows = (json.loads(text) or {}).get("data") or []
        for row in rows[:YAML_MAX_LINES_PARSED]:
            if not isinstance(row, dict) or not row.get("ip") or not row.get("port"):
                continue
            protos = [str(p).lower() for p in (row.get("protocols") or ())]
            scheme = src["scheme"]
            if protos:
                scheme = "socks5h" if "socks5" in protos else ("http" if ("http" in protos or "https" in protos) else "")
            u = _yaml_candidate(f"{row['ip']}:{row['port']}", scheme) if scheme else ""
            if u:
                out.append(u)
                exit_ip = next((str(row[k]).strip() for k in ("exit_ip", "exitIp", "outgoing_ip") if row.get(k)), "")
                if exit_ip:
                    _remember_exit_ip(u, exit_ip)
    else:
        for ln in text.splitlines()[:YAML_MAX_LINES_PARSED]:
            u = _yaml_candidate(ln, src["scheme"])
            if u:
                out.append(u)
    uniq = list(dict.fromkeys(out))
    if len(uniq) > YAML_MAX_CANDIDATES_PER_SOURCE:
        if src.get("ordered"):
            uniq = uniq[:YAML_MAX_CANDIDATES_PER_SOURCE]  # fastest-first files: keep the head as it is
        else:
            uniq = random.sample(uniq, YAML_MAX_CANDIDATES_PER_SOURCE)
    return uniq


def _remember_exit_ip(url: str, exit_ip: str) -> None:
    with _EXIT_IP_LOCK:
        if url not in _EXIT_IP_HINTS and len(_EXIT_IP_HINTS) >= _EXIT_IP_HINTS_MAX:
            _EXIT_IP_HINTS.pop(next(iter(_EXIT_IP_HINTS)))
        _EXIT_IP_HINTS[url] = exit_ip


# ---- T-97 (2026-12-23): adaptive source scoring. Off unless PROXY_DYNAMIC_SCORING_ENABLED=1; off means the code above
# and below behaves exactly as before and writes nothing.
# Every refresh credits its results to the public feeds the candidates came from, and later refreshes scan (and pick)
# the productive feeds first. Only source ids and numbers are stored: never a URL, a host, an address or a credential.
# The candidate -> feed map stays in memory. custom_proxies.txt and the private sheets are not scored.
SOURCE_SCORES_PATH = ROOT_DIR / "logs" / "proxy_source_scores.json"
SCORE_MIN, SCORE_MAX = 0.1, 5.0
SCORE_BASE_HIT_RATE = 0.008  # 26 hits in 3340 scanned, over the logged rounds that found anything
SCORE_PRIOR_CHECKS = 150.0  # how many checked candidates outweigh the starting score
SCORE_BASE_ALIVE_RATE = 0.27  # share of candidates that pass the TCP check
SCORE_ALIVE_PRIOR_CHECKS = 20.0
SCORE_BASE_MS = 2500.0
SCORE_HALF_LIFE_SEC = 48 * 3600.0  # old results fade: a feed is judged by what it gives now
SCORE_BACKOFF_ROUNDS = 8  # zero-hit rounds ...
SCORE_BACKOFF_CHECKS = 300  # ... and checked candidates without a hit, before the weight is halved once more
SCORE_BACKOFF_MAX_LEVEL = 4
SCORE_RECOVERY_SEC = 6 * 3600.0  # one level back per this long
SCORE_MIN_ROUND_CHECKS = 5  # fewer candidates than this say nothing about the feed
SCORE_EXPLORE_BELOW_CHECKS = 60.0
SCORE_EXPLORE_EVERY = 4  # every 4th of the first SCORE_EXPLORE_WINDOW places goes to feeds with little data
SCORE_EXPLORE_WINDOW = 160
SCORE_MS_KEPT = 20
SCORE_FORGET_SEC = 30 * 86400.0
SCORE_MAX_ENTRIES = 300
SCORE_LAYER_PRIOR: Dict[str, float] = {"tier1": 3.0, "curated": 1.2}
SCORE_DEMOTED_PRIOR = 0.5
_SCORE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_SCORE_IP_LIKE_RE = re.compile(r"\d{1,3}(?:[._-]\d{1,3}){3}")
_SCORE_INT_FIELDS = ("rounds", "checked", "tcp_dead", "probed", "hits", "zero_streak", "checked_since_hit", "level")
_SCORE_FLOAT_FIELDS = ("w_checked", "w_hits", "w_seen", "w_alive", "updated_at", "level_at", "last_hit_at")
_SCORES: Dict[str, Dict[str, Any]] = {}
_SCORES_LOADED_FROM: Optional[str] = None
_SCORES_LOCK = threading.Lock()


def _scoring_enabled() -> bool:
    return os.environ.get("PROXY_DYNAMIC_SCORING_ENABLED", "0").strip() == "1"


def _scores_path() -> Path:
    raw = os.environ.get("PROXY_SOURCE_SCORES_PATH", "").strip()
    return Path(raw) if raw else SOURCE_SCORES_PATH


def _score_key(source_id: Any) -> str:
    """The id as written to disk; anything that is not a plain id (or looks like an address) becomes a hash."""
    sid = str(source_id or "")
    if _SCORE_ID_RE.match(sid) and not _SCORE_IP_LIKE_RE.search(sid):
        return sid
    return "h_" + hashlib.sha256(sid.encode("utf-8", errors="replace")).hexdigest()[:12]


def _new_score() -> Dict[str, Any]:
    entry: Dict[str, Any] = {k: 0 for k in _SCORE_INT_FIELDS}
    entry.update({k: 0.0 for k in _SCORE_FLOAT_FIELDS})
    entry["ms_recent"] = []
    return entry


def _clean_score(raw: Any) -> Optional[Dict[str, Any]]:
    """One entry from disk with known numeric fields only; None when it is damaged."""
    def _num(v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < 1e12:
            raise ValueError("not a usable number")
        return float(v)

    if not isinstance(raw, dict):
        return None
    entry = _new_score()
    try:
        for k in _SCORE_INT_FIELDS:
            entry[k] = int(_num(raw.get(k, 0)))
        for k in _SCORE_FLOAT_FIELDS:
            entry[k] = _num(raw.get(k, 0.0))
        entry["ms_recent"] = [int(_num(v)) for v in list(raw.get("ms_recent") or ())[-SCORE_MS_KEPT:]]
    except (ValueError, TypeError):
        return None
    entry["level"] = min(SCORE_BACKOFF_MAX_LEVEL, entry["level"])
    return entry


def _load_scores_locked() -> None:
    """Fill _SCORES from disk once per path. A missing or damaged file is a fresh start."""
    global _SCORES_LOADED_FROM
    path = _scores_path()
    if _SCORES_LOADED_FROM == str(path):
        return
    _SCORES.clear()
    _SCORES_LOADED_FROM = str(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        items = list(data["sources"].items())
    except FileNotFoundError:
        return
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        LOG.warning("[PROXY_SOURCES] scores file unusable (%s); starting fresh", type(exc).__name__)
        return
    for sid, raw in items[:SCORE_MAX_ENTRIES]:
        entry = _clean_score(raw)
        if entry is not None and _score_key(sid) == sid:
            _SCORES[sid] = entry


def _save_scores_locked(now: float) -> bool:
    """Write _SCORES with an atomic replace."""
    for sid in [k for k, e in _SCORES.items() if now - e["updated_at"] > SCORE_FORGET_SEC]:
        del _SCORES[sid]
    keep = sorted(_SCORES.items(), key=lambda kv: -kv[1]["updated_at"])[:SCORE_MAX_ENTRIES]
    out: Dict[str, Any] = {}
    for sid, e in sorted(keep):
        row = {k: e[k] for k in _SCORE_INT_FIELDS}
        row.update({k: round(e[k], 3) for k in _SCORE_FLOAT_FIELDS})
        row["ms_recent"] = list(e["ms_recent"])
        row["ms_mean"] = int(statistics.fmean(e["ms_recent"])) if e["ms_recent"] else 0
        row["ms_median"] = int(statistics.median(e["ms_recent"])) if e["ms_recent"] else 0
        out[sid] = row
    path = _scores_path()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"v": 1, "saved_at": int(now), "sources": out}, indent=1), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError as exc:
        LOG.warning("[PROXY_SOURCES] scores not written: %s", type(exc).__name__)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def reset_source_scores() -> None:
    """Forget what is in memory; the next use reads the file again (tests)."""
    global _SCORES_LOADED_FROM
    with _SCORES_LOCK:
        _SCORES.clear()
        _SCORES_LOADED_FROM = None


def _fade(entry: Dict[str, Any], now: float) -> Tuple[float, int]:
    """(share of the weighted counts that is still valid, back-off level after the time that passed)."""
    age = max(0.0, now - entry["updated_at"])
    recovered = int(max(0.0, now - entry["level_at"]) // SCORE_RECOVERY_SEC) if entry["level"] else 0
    return 0.5 ** (age / SCORE_HALF_LIFE_SEC), max(0, entry["level"] - recovered)


def _source_prior(src: Dict[str, Any]) -> float:
    if src.get("demoted"):
        return SCORE_DEMOTED_PRIOR
    layer = str(src.get("id") or "").split("_", 1)[0]
    return SCORE_LAYER_PRIOR.get(layer) or min(1.5, max(0.5, float(src.get("weight") or 1.0)))


def source_score(src: Dict[str, Any], now: Optional[float] = None) -> float:
    """SCORE_MIN..SCORE_MAX: hit rate x share of live hosts x speed, relative to an average feed, halved per back-off
    level. A feed with no data has its starting score, which fades as results come in."""
    now = time.time() if now is None else now
    prior = _source_prior(src)
    with _SCORES_LOCK:
        _load_scores_locked()
        found = _SCORES.get(_score_key(src.get("id")))
        entry = dict(found, ms_recent=list(found["ms_recent"])) if found else None
    if entry is None:
        return min(SCORE_MAX, max(SCORE_MIN, prior))
    fade, level = _fade(entry, now)
    checked, hits = entry["w_checked"] * fade, entry["w_hits"] * fade
    seen, alive = entry["w_seen"] * fade, entry["w_alive"] * fade
    trust = SCORE_PRIOR_CHECKS / (checked + SCORE_PRIOR_CHECKS)
    hit_rate = (hits + SCORE_PRIOR_CHECKS * SCORE_BASE_HIT_RATE) / (checked + SCORE_PRIOR_CHECKS)
    alive_rate = (alive + SCORE_ALIVE_PRIOR_CHECKS * SCORE_BASE_ALIVE_RATE) / (seen + SCORE_ALIVE_PRIOR_CHECKS)
    live = min(2.0, max(0.25, alive_rate / SCORE_BASE_ALIVE_RATE))
    speed = 1.0
    if entry["ms_recent"]:
        speed = min(1.25, max(0.8, (SCORE_BASE_MS / max(1.0, statistics.median(entry["ms_recent"]))) ** 0.5))
    score = prior ** trust * (hit_rate / SCORE_BASE_HIT_RATE) * live * speed * 0.5 ** level
    return min(SCORE_MAX, max(SCORE_MIN, score))


def _source_seen(src: Dict[str, Any], now: float) -> float:
    """How many of its candidates were checked lately (faded like the score)."""
    with _SCORES_LOCK:
        _load_scores_locked()
        entry = _SCORES.get(_score_key(src.get("id")))
        return entry["w_seen"] * _fade(entry, now)[0] if entry else 0.0


def record_source_round(
    owners: Dict[str, Tuple[str, ...]],
    probed_urls: Set[str],
    dead_urls: Set[str],
    hit_ms: Dict[str, float],
    now: Optional[float] = None,
) -> bool:
    """Credit one finished refresh to the feeds its candidates came from, and save.

    A round without a single hit says more about the line or the target than about one feed: it updates the live-host
    share only, not the hit rate or the back-off. The caller leaves out rounds during a local outage altogether.
    """
    now = time.time() if now is None else now
    rows: Dict[str, List[Any]] = {}  # key -> [dead, probed, [ms of hits]]
    for url in dead_urls | probed_urls:
        for sid in owners.get(url, ()):
            row = rows.setdefault(_score_key(sid), [0, 0, []])
            row[0 if url in dead_urls else 1] += 1
            if url in hit_ms:
                row[2].append(float(hit_ms[url]))
    if not rows:
        return False
    any_hit = any(r[2] for r in rows.values())
    with _SCORES_LOCK:
        _load_scores_locked()
        for sid, (dead, probed, ms) in rows.items():
            e = _SCORES.setdefault(sid, _new_score())
            fade, level = _fade(e, now)
            if level != e["level"]:
                e["level"], e["level_at"] = level, now
            for k in ("w_checked", "w_hits", "w_seen", "w_alive"):
                e[k] *= fade
            checked, hits = dead + probed, len(ms)
            e["rounds"] += 1
            e["checked"] += checked
            e["tcp_dead"] += dead
            e["probed"] += probed
            e["hits"] += hits
            e["w_seen"] += checked
            e["w_alive"] += probed
            e["updated_at"] = now
            if any_hit:
                e["w_checked"] += checked
                e["w_hits"] += hits
            if hits:
                e["zero_streak"] = e["checked_since_hit"] = e["level"] = 0
                e["last_hit_at"] = now
                e["ms_recent"] = (e["ms_recent"] + [int(v) for v in ms])[-SCORE_MS_KEPT:]
            elif any_hit and checked >= SCORE_MIN_ROUND_CHECKS:
                e["zero_streak"] += 1
                e["checked_since_hit"] += checked
                if e["zero_streak"] >= SCORE_BACKOFF_ROUNDS and e["checked_since_hit"] >= SCORE_BACKOFF_CHECKS:
                    e["level"] = min(SCORE_BACKOFF_MAX_LEVEL, e["level"] + 1)
                    e["level_at"] = now
                    e["zero_streak"] = e["checked_since_hit"] = 0
        return _save_scores_locked(now)


def _scored_merge(pulled: List[Tuple[Dict[str, Any], List[str]]], now: Optional[float] = None) -> List[str]:
    """All feeds in one list: a feed with twice the score gets twice the places, socks5h and http still alternate, and
    feeds with little data get every SCORE_EXPLORE_EVERY-th of the first places. One entry per host/exit IP."""
    now = time.time() if now is None else now
    placed: List[Tuple[float, int, str]] = []
    little_data: Set[str] = set()
    for n, (src, items) in enumerate(pulled):
        weight = source_score(src, now)
        placed.extend(((i + 0.5) / weight, n, u) for i, u in enumerate(items))
        if _source_seen(src, now) < SCORE_EXPLORE_BELOW_CHECKS:
            little_data.update(items)
    placed.sort(key=lambda x: x[:2])
    ordered = _alternate_protocols(_dedupe_by_ip(list(dict.fromkeys(u for _, _, u in placed))))
    explore = [u for u in ordered if u in little_data]
    if not explore or len(explore) == len(ordered):
        return ordered
    out: List[str] = []
    used: Set[str] = set()
    known = iter(ordered)
    fresh = iter(explore)
    while len(out) < len(ordered):
        turn = len(out) < SCORE_EXPLORE_WINDOW and len(out) % SCORE_EXPLORE_EVERY == SCORE_EXPLORE_EVERY - 1
        pick = next((u for u in fresh if u not in used), None) if turn else None
        if pick is None:
            pick = next(u for u in known if u not in used)
        used.add(pick)
        out.append(pick)
    return out


def _dedupe_by_ip(urls: List[str], exit_ips: Optional[Dict[str, str]] = None) -> List[str]:
    """Keep the first candidate per host IP, and per exit IP when a feed reported one; order kept.

    Entries with credentials (user:pass@) are never merged: authenticated gateways often share one host
    across ports and users. Entries without a usable host:port are kept. No network request is made.
    """
    if exit_ips is None:
        with _EXIT_IP_LOCK:
            hints = dict(_EXIT_IP_HINTS)
    else:
        hints = exit_ips
    seen_hosts: Set[str] = set()
    seen_exits: Set[str] = set()
    out: List[str] = []
    for u in urls:
        hp = _host_port(u)
        if hp is None or "@" in u.split("://", 1)[-1]:
            out.append(u)
            continue
        host = hp[0].lower()
        exit_ip = str(hints.get(u) or "").strip()
        if host in seen_hosts or (exit_ip and exit_ip in seen_exits):
            continue
        seen_hosts.add(host)
        if exit_ip:
            seen_exits.add(exit_ip)
        out.append(u)
    return out


def _balanced_merge(lists: List[List[str]]) -> List[str]:
    """Round-robin across sources (one from each in turn), then alternate socks5h and http entries, so
    neither protocol waits behind the other's whole batch. Duplicate host/exit IPs go before alternating."""
    rr = [items[i] for i in range(max((len(x) for x in lists), default=0)) for items in lists if i < len(items)]
    return _alternate_protocols(_dedupe_by_ip(list(dict.fromkeys(rr))))


def _alternate_protocols(rr: List[str]) -> List[str]:
    """socks5h and http entries in turn, starting with the protocol of the first entry; order kept within each."""
    socks = [u for u in rr if u.startswith("socks5h://")]
    other = [u for u in rr if not u.startswith("socks5h://")]
    first, second = (socks, other) if rr and rr[0].startswith("socks5h://") else (other, socks)
    merged: List[str] = []
    for i in range(max(len(first), len(second))):
        if i < len(first):
            merged.append(first[i])
        if i < len(second):
            merged.append(second[i])
    return list(dict.fromkeys(merged))


def _fetch_source_lists(
    chosen: List[Dict[str, Any]], sink: Optional[List[Tuple[Dict[str, Any], List[str]]]] = None
) -> List[List[str]]:
    """One short-lived thread per source, YAML_FETCH_TIMEOUT_SEC each; a failed or empty source cools down.

    `sink` (source scoring) also receives (source, entries) pairs."""
    results: Dict[str, List[str]] = {}
    lock = threading.Lock()

    def _pull(src: Dict[str, Any]) -> None:
        items: List[str] = []
        try:
            r = cffi_requests.get(src["url"], timeout=YAML_FETCH_TIMEOUT_SEC, impersonate="chrome", allow_redirects=True)
            if r.status_code == 200 and r.text:
                items = _parse_yaml_source(r.text, src)
        except Exception:
            items = []
        _mark_source(src["id"], bool(items))
        with lock:
            results[src["id"]] = items

    threads = [threading.Thread(target=_pull, args=(src,), daemon=True) for src in chosen]
    for t in threads:
        t.start()
    end = time.monotonic() + YAML_FETCH_TIMEOUT_SEC + 1.0
    for t in threads:
        t.join(timeout=max(0.0, end - time.monotonic()))
    with lock:
        lists = [list(results.get(src["id"], ())) for src in chosen]
    if sink is not None:
        sink.extend((src, items) for src, items in zip(chosen, lists) if items)
    return lists


def _ready_tier1_sources() -> List[Dict[str, Any]]:
    if not _tier1_enabled():
        return []
    now = time.monotonic()
    with _SOURCE_LOCK:
        return [
            dict(s) for s in TIER1_VERIFIED_SOURCES
            if not _is_skipped_source(s["id"], s["url"]) and _SOURCE_STATE.get(s["id"], (0.0, 0))[0] <= now
        ]


def collect_tier1_candidates(sink: Optional[List[Tuple[Dict[str, Any], List[str]]]] = None) -> List[str]:
    """Up to YAML_MAX_CANDIDATES_PER_SOURCE entries from each TIER1_VERIFIED_SOURCES feed, in file order,
    merged round-robin with socks5h and http alternating. [] when Tier 1 is off or every feed is cooling."""
    chosen = _ready_tier1_sources()
    if not chosen:
        return []
    lists = _fetch_source_lists(chosen, sink)
    merged = _balanced_merge(lists)
    LOG.info("tier1 sources: selected=%d ok=%d candidates=%d", len(chosen), sum(1 for x in lists if x), len(merged))
    return merged


def _select_curated_sources() -> List[Dict[str, Any]]:
    if not _curated_enabled():
        return []
    return _select_yaml_sources([dict(s) for s in CURATED_CHECKED_SOURCES], CURATED_MAX_SOURCES_PER_CALL)


def collect_curated_candidates(
    chosen: Optional[List[Dict[str, Any]]] = None,
    sink: Optional[List[Tuple[Dict[str, Any], List[str]]]] = None,
) -> List[str]:
    """Candidates of this call's CURATED_CHECKED_SOURCES picks; [] when the layer is off or all are cooling."""
    chosen = _select_curated_sources() if chosen is None else chosen
    if not chosen:
        return []
    lists = _fetch_source_lists(chosen, sink)
    merged = _balanced_merge(lists)
    LOG.info("curated sources: selected=%d ok=%d candidates=%d", len(chosen), sum(1 for x in lists if x), len(merged))
    return merged


def collect_yaml_candidates(
    max_sources: int = YAML_MAX_SOURCES_PER_CALL,
    sink: Optional[List[Tuple[Dict[str, Any], List[str]]]] = None,
) -> Tuple[List[str], int]:
    """Candidates from this call's selection of proxy_sources.yaml, and how many sources were selected."""
    chosen = _select_yaml_sources(_yaml_sources_without_tier1(), max_sources)
    if not chosen:
        return [], 0
    lists = _fetch_source_lists(chosen, sink)
    merged = _balanced_merge(lists)
    LOG.info("proxy_sources.yaml: selected=%d ok=%d candidates=%d", len(chosen), sum(1 for x in lists if x), len(merged))
    return merged, len(chosen)


def _yaml_sources_without_tier1() -> List[Dict[str, Any]]:
    """proxy_sources.yaml sources, minus the feeds of the Tier 1 and curated layers that are on."""
    known = {s["url"] for s in TIER1_VERIFIED_SOURCES} if _tier1_enabled() else set()
    if _curated_enabled():
        known |= {s["url"] for s in CURATED_CHECKED_SOURCES}
    return [s for s in load_yaml_sources() if s["url"] not in known]


def _fallback_enabled() -> bool:
    return os.environ.get("CAPRIOLE_CANDIDATES_FALLBACK_ENABLED", "0").strip() == "1"


def _fallback_path() -> Path:
    raw = os.environ.get("CAPRIOLE_CANDIDATES_FALLBACK_PATH", "").strip()
    return Path(raw) if raw else FALLBACK_PATH


def _is_public_candidate(url: Any) -> bool:
    """scheme://host:port and nothing else, with a public host: the only kind that may be written to disk."""
    if not isinstance(url, str) or "@" in url or not url.startswith(("http://", "socks5h://")):
        return False
    return bool(_HOST_PORT_RE.match(url.split("://", 1)[1])) and _is_usable_proxy_host(url, allow_private=False)


def _save_fallback(public_urls: List[str]) -> bool:
    """Keep a good public list in memory and on disk (atomic replace). Fewer than FALLBACK_SAVE_MIN: keep the old one."""
    global _FALLBACK_MEMORY
    urls = [u for u in dict.fromkeys(public_urls) if _is_public_candidate(u)][:FALLBACK_SAVE_MAX]
    if len(urls) < FALLBACK_SAVE_MIN:
        return False
    saved_at = time.time()
    path = _fallback_path()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with _FALLBACK_LOCK:
        _FALLBACK_MEMORY = (saved_at, urls)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"v": 1, "saved_at": saved_at, "urls": urls}), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            LOG.warning("candidate fallback not written: %s", type(exc).__name__)
            try:
                tmp.unlink()
            except OSError:
                pass
    return True


def _load_fallback() -> List[str]:
    """The last good public list, from memory or else from disk; [] when it is missing, damaged or over 24 h old."""
    with _FALLBACK_LOCK:
        saved_at, urls = _FALLBACK_MEMORY
    if not urls:
        try:
            data = json.loads(_fallback_path().read_text(encoding="utf-8"))
            saved_at, urls = float(data["saved_at"]), list(data["urls"])
        except (OSError, ValueError, KeyError, TypeError):
            return []
    if not -300.0 <= time.time() - saved_at <= FALLBACK_MAX_AGE_SEC:
        return []
    return [u for u in dict.fromkeys(x for x in urls if isinstance(x, str)) if _is_public_candidate(u)]


def _fill_from_fallback(cands: List[str], public_count: int) -> List[str]:
    """`cands` topped up to FALLBACK_FILL_TO when the feeds returned fewer than FALLBACK_USE_BELOW public entries."""
    if public_count >= FALLBACK_USE_BELOW:
        return cands
    known = {_host_port(u) for u in cands}
    spare = [u for u in _load_fallback() if _host_port(u) not in known]
    extra = random.sample(spare, min(len(spare), max(0, FALLBACK_FILL_TO - len(cands))))
    if extra:
        LOG.warning("[PROXY_POOL] only %d public candidates; added %d from the last good list", public_count, len(extra))
    return cands + extra


def note_workers(active: int) -> None:
    """`active` turns run right now."""
    now = time.monotonic()
    with _WORKERS_LOCK:
        while _WORKERS and _WORKERS[-1][1] <= active:
            _WORKERS.pop()
        _WORKERS.append((now, int(active)))


def recent_workers() -> int:
    """The most turns that ran at once in the last ELASTIC_MEMORY_SEC."""
    now = time.monotonic()
    with _WORKERS_LOCK:
        while _WORKERS and now - _WORKERS[0][0] > ELASTIC_MEMORY_SEC:
            _WORKERS.popleft()
        return _WORKERS[0][1] if _WORKERS else 0


def elastic_target(workers: int) -> int:
    """min(45, 15 + 5 * (workers - 1)) usable proxies; each number has its CAPRIOLE_ELASTIC_* variable."""
    base = int(_env_num("CAPRIOLE_ELASTIC_BASE", DEFAULT_ELASTIC_BASE, 1, SAFE_POOL_TARGET))
    per_worker = int(_env_num("CAPRIOLE_ELASTIC_PER_WORKER", DEFAULT_ELASTIC_PER_WORKER, 0, SAFE_POOL_TARGET))
    cap = int(_env_num("CAPRIOLE_ELASTIC_MAX", DEFAULT_ELASTIC_MAX, 1, SAFE_POOL_TARGET))
    return min(cap, base + per_worker * max(0, int(workers) - 1))


def collect_candidates() -> List[str]:
    """custom_proxies.txt, then TIER1_VERIFIED_SOURCES, then this call's CURATED_CHECKED_SOURCES and
    proxy_sources.yaml picks, then the Sheet1/Drive feeds. Public entries are de-duplicated by host IP (and exit IP when a feed reports one).

    FAST_PROTOCOL_SOURCES are only fetched when none of those layers gave candidates. With
    CAPRIOLE_CANDIDATES_FALLBACK_ENABLED=1 the last good public list fills in when the feeds return almost nothing.
    With PROXY_DYNAMIC_SCORING_ENABLED=1 the public feeds are interleaved by source_score() instead of layer by layer.
    """
    _COLLECT_STATE.owners = {}
    priv_sources, norm_fn = _load_02_helpers()
    tier0: List[str] = []
    tier0_sheet1_auth: List[str] = []
    tier1_drive_auth: List[str] = []
    tier2_pub: List[str] = []
    builtin_pub: List[str] = []  # what FAST_PROTOCOL_SOURCES gave; tier2_pub also holds entries of private sheets
    lock = threading.Lock()

    for cf in CUSTOM_PROXY_FILES:
        if cf.is_file():
            for ln in cf.read_text(encoding="utf-8", errors="replace").splitlines():
                u = _normalize_candidate(ln, norm_fn, "http")
                if u:
                    tier0.append(u)

    sources = list(priv_sources)
    if EXTRA_DRIVE_SOURCE.get("url") and not any(s.get("url") == EXTRA_DRIVE_SOURCE["url"] for s in sources):
        sources.append(EXTRA_DRIVE_SOURCE)

    hdrs = {"User-Agent": "UnityPlayer/6000.2.10f1", "X-Unity-Version": "6000.2.10f1"}

    def _pull_priv(src: Dict[str, str]) -> None:
        name = str(src.get("name", "")).lower()
        url = str(src.get("url", ""))
        kind = str(src.get("type", "csv")).lower()
        if not url or "sheet2" in name or "standard" in name:
            return
        is_sheet1 = "sheet1" in name
        default_sch = "socks5h" if (is_sheet1 or kind == "pipe") else "http"
        try:
            r = cffi_requests.get(url, headers=hdrs, timeout=7, verify=False, allow_redirects=True, impersonate="chrome")
            if r.status_code != 200 or not r.text:
                return
            sep = "," if kind == "csv" else "|"
            parsed_auth: List[str] = []
            parsed_other: List[str] = []
            for ln in r.text.splitlines():
                part = ln.strip().split(sep)[0].strip()
                if ":" in part and not part.lower().startswith("ip"):
                    u = _normalize_candidate(part, norm_fn, default_sch if len(part.split(":")) >= 4 else "http")
                    if u:
                        (parsed_auth if "@" in u else parsed_other).append(u)
            with lock:
                if is_sheet1:
                    tier0_sheet1_auth.extend(parsed_auth)
                else:
                    tier1_drive_auth.extend(parsed_auth)
                tier2_pub.extend(parsed_other)
        except Exception:
            pass

    def _pull_pub(sch: str, url: str) -> None:
        try:
            r = cffi_requests.get(url, timeout=6, verify=False, impersonate="chrome")
            if r.status_code != 200 or not r.text:
                return
            items = [u for ln in r.text.splitlines() if (u := _normalize_candidate(ln, norm_fn, sch))]
            with lock:
                tier2_pub.extend(items)
                builtin_pub.extend(items)
        except Exception:
            pass

    def _run(threads: List[threading.Thread], limit: float) -> None:
        for t in threads:
            t.start()
        end = time.monotonic() + limit
        for t in threads:
            t.join(timeout=max(0.0, end - time.monotonic()))

    yaml_out: Dict[str, Any] = {"cands": [], "selected": 0, "tier1": [], "curated": []}
    curated_sources = _select_curated_sources()
    pulled: Optional[List[Tuple[Dict[str, Any], List[str]]]] = [] if _scoring_enabled() else None
    sink_args = {} if pulled is None else {"sink": pulled}

    def _pull_yaml() -> None:
        try:
            yaml_out["cands"], yaml_out["selected"] = collect_yaml_candidates(
                YAML_MAX_SOURCES_PER_CALL - len(curated_sources), **sink_args
            )
        except Exception as exc:
            LOG.warning("proxy_sources.yaml fetch failed: %s", type(exc).__name__)

    def _pull_tier1() -> None:
        try:
            yaml_out["tier1"] = collect_tier1_candidates(**sink_args)
        except Exception as exc:
            LOG.warning("tier1 sources fetch failed: %s", type(exc).__name__)

    def _pull_curated() -> None:
        try:
            yaml_out["curated"] = collect_curated_candidates(curated_sources, **sink_args)
        except Exception as exc:
            LOG.warning("curated sources fetch failed: %s", type(exc).__name__)

    # The Tier 1 and YAML picks are known before any fetch, so the built-in feeds join the same batch only when
    # there are none.
    has_fresh_sources = bool(_ready_tier1_sources()) or bool(curated_sources) or bool(_select_yaml_sources(_yaml_sources_without_tier1(), 1))
    threads = [threading.Thread(target=_pull_tier1, daemon=True), threading.Thread(target=_pull_yaml, daemon=True)]
    if curated_sources:
        threads.append(threading.Thread(target=_pull_curated, daemon=True))
    threads += [threading.Thread(target=_pull_priv, args=(s,), daemon=True) for s in sources]
    if not has_fresh_sources:
        threads += [threading.Thread(target=_pull_pub, args=(sch, u), daemon=True) for sch, u in FAST_PROTOCOL_SOURCES]
    _run(threads, 8.0)
    if has_fresh_sources and not yaml_out["cands"] and not yaml_out["tier1"] and not yaml_out["curated"]:
        _run([threading.Thread(target=_pull_pub, args=(sch, u), daemon=True) for sch, u in FAST_PROTOCOL_SOURCES], 7.0)

    random.shuffle(tier0_sheet1_auth)
    random.shuffle(tier1_drive_auth)
    random.shuffle(tier2_pub)
    tier1_cands = list(yaml_out["tier1"])
    yaml_cands = list(yaml_out["curated"]) + list(yaml_out["cands"])
    legacy = tier0_sheet1_auth[:80] + tier1_drive_auth[:60] + tier2_pub[:60]
    # custom_proxies.txt stays as written; the public feeds keep one entry per host IP (and per exit IP).
    from_sources = list(pulled or ())
    fresh = _dedupe_by_ip(_scored_merge(from_sources) if from_sources else list(dict.fromkeys(tier1_cands + yaml_cands)))
    rest = _dedupe_by_ip(list(dict.fromkeys((fresh if from_sources else tier1_cands + yaml_cands) + legacy)))[len(fresh):]
    fresh_set = set(fresh)
    _COLLECT_STATE.tier1_count = sum(1 for u in dict.fromkeys(tier1_cands) if u in fresh_set)
    _COLLECT_STATE.yaml_count = len(fresh)
    # One probe per ip:port: a public entry that repeats a custom_proxies.txt line, whatever its scheme, is left out.
    own = {_host_port(u) for u in tier0} - {None}
    public = [u for u in fresh + rest if "@" in u or _host_port(u) not in own]
    owners: Dict[str, Tuple[str, ...]] = {}
    for src, items in from_sources:
        for u in items:
            if "@" not in u and _host_port(u) not in own:
                owners[u] = (*owners.get(u, ()), src["id"])
    _COLLECT_STATE.owners = owners
    cands = [u for u in dict.fromkeys(tier0 + public) if _is_usable_proxy_host(u)]
    if not _fallback_enabled():
        return cands
    with lock:
        from_feeds = [u for u in fresh + list(builtin_pub) if _host_port(u) not in own]
    _save_fallback(from_feeds)
    return _fill_from_fallback(cands, sum(1 for u in public if "@" not in u))


def _probe_once(proxy_url: str, timeout_sec: float) -> Optional[float]:
    """One verified-TLS bootstrap request with the stream client's TLS fingerprint; ms on success."""
    t0 = time.perf_counter()
    try:
        with cffi_requests.Session(proxy=proxy_url, impersonate=PROBE_IMPERSONATE) as s:
            s.verify = True
            r = s.get(CAPRIOLE_PROBE_URL, headers=CAPRIOLE_APP_PROBE_HEADERS, timeout=timeout_sec)
            if r.status_code != 200 or '"models"' not in (r.text or ""):
                return None
        return round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception as exc:
        if _is_cert_error(exc):
            _record_cert_failure(proxy_url)
        return None


def _probe_capriole_proxy(proxy_url: str, timeout_sec: float = 5.0) -> Optional[Dict[str, Any]]:
    """Accept a proxy only after two passes in a row, each on a new session (round 5).

    Proxies that pass once and then fail the stream's own TLS handshake (curl 35/56) or time out are
    left out of the pool. `ms` is the slower of the two passes.
    """
    first = _probe_once(proxy_url, timeout_sec)
    if first is None:
        return None
    second = _probe_once(proxy_url, min(float(timeout_sec), PROBE_CONFIRM_TIMEOUT_SEC))
    if second is None:
        return None
    return {
        "url": proxy_url,
        "ms": max(first, second),
        "verified_at": time.time(),
        "cooldown_until": 0.0,
        "provider_key": "capriole",
    }


def _is_cert_error(exc: BaseException) -> bool:
    """curl error 60 or another certificate failure: the proxy answered, but it intercepts TLS."""
    try:
        if int(getattr(exc, "code", 0) or 0) == 60:
            return True
    except (TypeError, ValueError):
        pass
    text = str(exc).lower()
    return any(m in text for m in _CERT_ERROR_MARKERS)


def _record_cert_failure(proxy_url: str) -> None:
    now = _CERT_CLOCK()
    with _CERT_FAIL_LOCK:
        _CERT_FAIL_CACHE.pop(proxy_url, None)
        if len(_CERT_FAIL_CACHE) >= CERT_FAIL_CACHE_MAX:
            for u in [u for u, until in _CERT_FAIL_CACHE.items() if until <= now]:
                del _CERT_FAIL_CACHE[u]
        while len(_CERT_FAIL_CACHE) >= CERT_FAIL_CACHE_MAX:
            _CERT_FAIL_CACHE.pop(next(iter(_CERT_FAIL_CACHE)))  # oldest entry first
        _CERT_FAIL_CACHE[proxy_url] = now + CERT_FAIL_TTL_SEC


def _cert_failed_recently(proxy_url: str) -> bool:
    now = _CERT_CLOCK()
    with _CERT_FAIL_LOCK:
        until = _CERT_FAIL_CACHE.get(proxy_url)
        if until is None:
            return False
        if until <= now:
            del _CERT_FAIL_CACHE[proxy_url]
            return False
        return True


def clear_cert_fail_cache() -> None:
    """Forget every certificate failure (tests, or after the probe target changed)."""
    with _CERT_FAIL_LOCK:
        _CERT_FAIL_CACHE.clear()


def _expand_socks_variants(urls: Set[str]) -> Set[str]:
    expanded = set(urls)
    for u in urls:
        if u.startswith("socks5://"):
            expanded.add("socks5h://" + u[9:])
        elif u.startswith("socks5h://"):
            expanded.add("socks5://" + u[10:])
    return expanded


def _gateway_skip_urls(gateway_url: str) -> Tuple[Set[str], Set[str]]:
    """Return (provider_blocked_urls, already_usable_urls) from one GET /stats call."""
    blocked_raw: Set[str] = set()
    usable_raw: Set[str] = set()
    try:
        data = httpx.get(f"{gateway_url.rstrip('/')}/stats", timeout=2.0).json() or {}
        if isinstance(data, dict):
            for item in data.get("provider_cooldowns") or ():
                u = str(item.get("url") or "").strip() if isinstance(item, dict) else ""
                if u:
                    blocked_raw.add(u)
            for item in data.get("usable_urls") or ():
                u = str(item or "").strip()
                if u:
                    usable_raw.add(u)
    except Exception:
        pass
    return _expand_socks_variants(blocked_raw), _expand_socks_variants(usable_raw)


def _blocked_urls_from_gateway(gateway_url: str) -> Set[str]:
    return _gateway_skip_urls(gateway_url)[0]


_REAL_PROBE = _probe_capriole_proxy


def _host_port(url: str) -> Optional[Tuple[str, int]]:
    try:
        parts = urlsplit(url if "://" in url else f"http://{url}")
        if parts.hostname and parts.port:
            return parts.hostname, int(parts.port)
    except ValueError:
        pass
    return None


def _tcp_prefilter(
    urls: List[str],
    timeout_sec: float = TCP_PREFILTER_TIMEOUT_SEC,
    max_concurrent: int = TCP_PREFILTER_MAX_CONCURRENT,
    budget_sec: float = TCP_PREFILTER_BUDGET_SEC,
    *,
    _open: Optional[Callable[..., Any]] = None,
) -> List[str]:
    """Drop proxies that refuse a plain TCP connect within `timeout_sec`; keep order.

    Entries without a usable host:port, and entries the budget left unchecked, are kept (unchecked ones last).
    Runs on its own short-lived event loop in a helper thread, so it also works from a thread that already has
    a running loop. Any failure of the filter itself returns `urls` unchanged.
    """
    urls = list(urls)
    targets = {i: hp for i, u in enumerate(urls) if (hp := _host_port(u))}
    if not targets or budget_sec <= 0:
        return urls
    opener = _open or asyncio.open_connection
    status: Dict[int, bool] = {}
    connect_ms: Dict[int, float] = {}

    async def _main() -> None:
        sem = asyncio.Semaphore(max(1, int(max_concurrent)))

        async def _one(i: int, host: str, port: int) -> None:
            async with sem:
                started = time.perf_counter()
                try:
                    _reader, writer = await asyncio.wait_for(opener(host, port), timeout_sec)
                except Exception:
                    status[i] = False
                    return
                connect_ms[i] = (time.perf_counter() - started) * 1000.0
                status[i] = True
                try:
                    writer.close()
                    await asyncio.wait_for(writer.wait_closed(), 0.5)
                except Exception:
                    pass

        tasks = [asyncio.ensure_future(_one(i, h, p)) for i, (h, p) in targets.items()]
        _done, pending = await asyncio.wait(tasks, timeout=budget_sec)
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    box: Dict[str, BaseException] = {}

    def _runner() -> None:
        try:
            asyncio.run(_main())
        except BaseException as exc:  # noqa: BLE001 - reported below, never raised into the refresher
            box["error"] = exc

    t0 = time.monotonic()
    th = threading.Thread(target=_runner, name="tcp-prefilter", daemon=True)
    th.start()
    th.join(budget_sec + timeout_sec + 2.0)
    if th.is_alive() or "error" in box:
        LOG.warning("tcp_prefilter skipped (%s); probing all %d", type(box.get("error")).__name__ if box else "timeout", len(urls))
        return urls
    checked = len(status)
    alive_n = sum(1 for v in status.values() if v)
    if checked >= TCP_TRANSPARENT_MIN_CHECKED and alive_n / checked > TCP_TRANSPARENT_ALIVE_RATIO and connect_ms:
        median_ms = statistics.median(connect_ms.values())
        if median_ms < TCP_TRANSPARENT_MEDIAN_MS:
            LOG.warning(
                "tcp_prefilter looks answered by a transparent TCP proxy (alive=%d/%d, median connect=%.1fms); "
                "keeping all %d unfiltered", alive_n, checked, median_ms, len(urls),
            )
            return urls
    alive = [u for i, u in enumerate(urls) if i not in targets or status.get(i) is True]
    unchecked = [u for i, u in enumerate(urls) if i in targets and i not in status]
    LOG.info(
        "tcp_prefilter: checked=%d alive=%d dead=%d unchecked=%d in %.1fs",
        len(targets), len(alive), sum(1 for v in status.values() if not v), len(unchecked), time.monotonic() - t0,
    )
    return alive + unchecked


def _read_pool_health(base: str) -> Optional[Dict[str, Any]]:
    """Pool size and health from :8029 /stats, falling back to /health. None when neither answers."""
    health: Dict[str, Any] = {}
    stats: Dict[str, Any] = {}
    try:
        stats = httpx.get(f"{base}/stats", timeout=2.0).json() or {}
        health = dict(stats.get("health") or {})
    except Exception:
        stats = {}
    if "pool_size" not in health:
        try:
            alt = httpx.get(f"{base}/health", timeout=2.0).json()
            if isinstance(alt, dict) and "pool_size" in alt:
                health = alt
        except Exception:
            pass
    if "pool_size" not in health:
        return None
    blocked_default = len(stats.get("provider_cooldowns") or ())
    return {
        "pool_size": int(health.get("pool_size") or 0),
        "healthy_count": int(health.get("healthy_count") or 0),
        "provider_blocked_count": int(health.get("provider_blocked_count", blocked_default) or 0),
        "open_circuits": int(health.get("open_circuits") or 0),
        "usable_count": health.get("usable_count"),
        "top_proxies": list(stats.get("top_proxies") or ()),
    }


def scan_report() -> Tuple[int, int]:
    """(finished refreshes so far, candidates the last one left unscanned; 0 unless it had 0 hits)."""
    return _SCAN_REPORT


def reset_scan_state() -> None:
    """Forget the scan position and any unfinished pass (tests)."""
    global _SCAN_CURSOR, _SCAN_REPORT
    with _CURSOR_LOCK:
        _SCAN_CURSOR = 0
        _PASS_SETTLED.clear()
        _SCAN_REPORT = (_SCAN_REPORT[0], 0)


def _finish_scan(unscanned: int) -> None:
    global _SCAN_REPORT
    with _CURSOR_LOCK:
        _SCAN_REPORT = (_SCAN_REPORT[0] + 1, max(0, int(unscanned)))


def refresh_gateway_proxies(
    gateway_url: str = "http://127.0.0.1:8029",
    *,
    target_hits: int = 12,
    budget_sec: float = 20.0,
    timeout_sec: float = 5.0,
    wave_size: int = 90,
    background: bool = False,
    stop_fn: Optional[Callable[[], bool]] = None,
) -> int:
    """Probe candidates against Capriole bootstrap in waves and push live ones to :8029 /reload.

    Scanning starts at _SCAN_CURSOR and walks the whole list in waves of `wave_size`, stopping once
    `target_hits` proxies answered or `budget_sec` ran out. The pool never goes past SAFE_POOL_TARGET.
    A fresh YAML batch is scanned from the top, unless the previous refresh ended with 0 hits and left
    candidates unscanned: then this one goes on where it stopped (round 6).

    background=True (idle pre-warm): one wave of random candidates, `budget_sec` covers the download too, no
    emergency prune, and no trace in the scan position or report that on-demand refreshes work with. `stop_fn` ends
    the scan early; what was found by then is still pushed.
    """
    global _SCAN_CURSOR
    t0 = time.time()
    if network_state.is_blip_active():
        LOG.warning("[PROXY_POOL] proxy_refresher skipped: the local line is down")
        return 0
    blocked, already_usable = _gateway_skip_urls(gateway_url)
    _COLLECT_STATE.yaml_count = 0
    _COLLECT_STATE.tier1_count = 0
    _COLLECT_STATE.owners = {}
    cands = list(dict.fromkeys(
        u for u in collect_candidates() if u not in blocked and u not in already_usable
    ))
    # Give probing the full `budget_sec` instead of charging candidate download latency against wave probing.
    deadline = (t0 if background else time.time()) + max(0.0, float(budget_sec))
    fresh_yaml = getattr(_COLLECT_STATE, "yaml_count", 0) > 0
    # Tests and other callers that swap the probe use fake addresses: the TCP check and the certificate
    # cache (filled only by the real probe) stay out of their way.
    real_probe = _probe_capriole_proxy is _REAL_PROBE
    cert_skipped = 0
    # :8029 rejects private and reserved hosts in production: never spend a probe on them on the real path.
    # PROXY_ALLOW_PRIVATE_HOSTS=1 is for a gateway started with allow_local=True.
    allow_private = not real_probe or os.environ.get("PROXY_ALLOW_PRIVATE_HOSTS", "").strip() == "1"
    if real_probe:
        cands = [u for u in cands if _is_usable_proxy_host(u, allow_private=allow_private)]
        kept = [u for u in cands if not _cert_failed_recently(u)]
        cert_skipped = len(cands) - len(kept)
        cands = kept
    if not cands:
        LOG.warning("proxy_refresher collected 0 non-blocked candidates (cert_skipped=%d)", cert_skipped)
        if not background:
            _finish_scan(0)
        return 0

    total = len(cands)
    wave_size = max(1, int(wave_size))
    if background:
        resumed, first = False, 0
        # Scored: draw from the better-placed candidates; the draw stays random so one wave does not repeat the last.
        ranked = getattr(_COLLECT_STATE, "owners", None) and _scoring_enabled()
        pool_of = cands[: 3 * wave_size] if ranked else cands
        order = random.sample(pool_of, min(wave_size, len(pool_of)))
    else:
        with _CURSOR_LOCK:
            resumed = bool(_PASS_SETTLED) and any(u not in _PASS_SETTLED for u in cands)
            if not resumed:
                _PASS_SETTLED.clear()
            # A fresh proxy_sources.yaml batch sits right after custom_proxies.txt: scan it from the top, unless
            # the last refresh already went through the top without a hit.
            first = 0 if fresh_yaml and not resumed else _SCAN_CURSOR % total
            order = [u for u in cands[first:] + cands[:first] if u not in _PASS_SETTLED]
    use_prefilter = real_probe and os.environ.get("PROXY_TCP_PREFILTER", "1") != "0"

    hits: List[Dict[str, Any]] = []
    lock = threading.Lock()
    stop_ev = threading.Event()
    last_pos = -1  # furthest position in `order` taken by a probe or settled by the TCP check
    probed = 0
    tcp_dead = 0
    waves = 0
    settled: Set[str] = set()  # probed, or dropped by the TCP check
    finished: Set[str] = set()  # probes that ran to an end before the scan stopped
    dropped: Set[str] = set()  # by the TCP check

    def _worker(q_work: "queue.Queue[Tuple[int, str]]") -> None:
        nonlocal last_pos, probed
        while not stop_ev.is_set():
            try:
                pos, proxy_url = q_work.get_nowait()
            except queue.Empty:
                return
            with lock:
                last_pos = max(last_pos, pos)
                probed += 1
                settled.add(proxy_url)
            res = _probe_capriole_proxy(proxy_url, timeout_sec)
            with lock:
                finished.add(proxy_url)
            if res is not None:
                with lock:
                    hits.append(res)
                    if len(hits) >= target_hits:
                        stop_ev.set()

    for offset in range(0, len(order), wave_size):
        if stop_ev.is_set() or time.time() >= deadline or network_state.is_blip_active() or (stop_fn is not None and stop_fn()):
            break
        waves += 1
        chunk = order[offset:offset + wave_size]
        live = chunk
        if use_prefilter:
            live = _tcp_prefilter(chunk, budget_sec=min(TCP_PREFILTER_BUDGET_SEC, max(0.0, deadline - time.time())))
            tcp_dead += len(chunk) - len(live)
            with lock:
                settled.update(set(chunk) - set(live))
                dropped.update(set(chunk) - set(live))
        q_work: queue.Queue[Tuple[int, str]] = queue.Queue()
        pos_of = {u: offset + i for i, u in enumerate(chunk)}
        for u in live:
            q_work.put((pos_of[u], u))
        threads = [threading.Thread(target=_worker, args=(q_work,), daemon=True) for _ in range(min(MAX_PROBE_THREADS, q_work.qsize()))]
        for t in threads:
            t.start()
        while time.time() < deadline and not stop_ev.is_set():
            if all(not t.is_alive() for t in threads) or network_state.is_blip_active() or (stop_fn is not None and stop_fn()):
                break
            time.sleep(0.08)
        if q_work.empty() and all(not t.is_alive() for t in threads):
            with lock:  # the whole wave was settled, including entries the TCP check dropped
                last_pos = max(last_pos, offset + len(chunk) - 1)
    stop_ev.set()
    line_down = network_state.is_blip_active()  # what looked dead in this scan proves nothing: do not remember it

    with lock:
        # Fastest first, so a capped /reload keeps the quickest proxies. Hosts :8029 would reject are left out,
        # so one bad entry can never fail the whole /reload batch.
        found = sorted(
            (h for h in hits if _is_usable_proxy_host(str(h.get("url") or ""), allow_private=allow_private)),
            key=lambda h: float(h.get("ms") or 1e9),
        )
        done = last_pos + 1
        scanned_urls = set(settled)
        hit_ms = {str(h.get("url") or ""): float(h.get("ms") or 0.0) for h in hits}
        probed_urls, dead_urls = finished | set(hit_ms), set(dropped)
    owners = getattr(_COLLECT_STATE, "owners", None) or {}
    if owners and not line_down and _scoring_enabled():
        try:
            record_source_round(owners, probed_urls, dead_urls, hit_ms)
        except Exception as exc:  # scoring must never cost a refresh its result
            LOG.warning("[PROXY_SOURCES] round not recorded: %s", type(exc).__name__)
    unscanned_if_empty = 0
    if not background and not line_down:
        with _CURSOR_LOCK:
            # The position after the furthest settled candidate, in the full list (a resumed pass skips entries).
            _SCAN_CURSOR = (cands.index(order[last_pos]) + 1) % total if done else first
            _PASS_SETTLED.update(scanned_urls)
            unscanned_if_empty = sum(1 for u in cands if u not in _PASS_SETTLED) if len(_PASS_SETTLED) < total else 0

    def _finalize_pass(effective_added: int) -> int:
        if background or line_down:
            return 0
        unscanned = unscanned_if_empty if effective_added <= 0 else 0
        with _CURSOR_LOCK:
            if unscanned <= 0:
                _PASS_SETTLED.clear()
        _finish_scan(unscanned)
        return unscanned

    def _summary(added: int, pool_before: int, pool_after: int, mode: str, *, sent: Optional[int] = None) -> None:
        # Counts only: never log proxy URLs or credentials.
        LOG.warning(
            "[PROXY_POOL] proxy_refresher summary: candidates=%d scanned=%d probed=%d tcp_dead=%d cert_skipped=%d waves=%d hits=%d added=%d sent=%d pool_before=%d pool_after<=%d mode=%s yaml_first=%s tier1=%d resumed=%s elapsed=%.1fs",
            total, done, probed, tcp_dead, cert_skipped, waves, len(found), added,
            len(found) if sent is None else sent,
            pool_before, pool_after, mode, fresh_yaml,
            getattr(_COLLECT_STATE, "tier1_count", 0), resumed, time.time() - t0,
        )

    if not found:
        unscanned = _finalize_pass(0)
        LOG.warning(
            "[PROXY_POOL] proxy_refresher found 0 live Capriole proxies (scanned %d of %d) probed=%d tcp_dead=%d cert_skipped=%d "
            "resumed=%s left_unscanned=%d in %.1fs",
            done, total, probed, tcp_dead, cert_skipped, resumed, unscanned, time.time() - t0,
        )
        return 0

    base = gateway_url.rstrip("/")
    try:
        pool = _read_pool_health(base)
        if pool is None:
            _finalize_pass(0)
            LOG.warning("[PROXY_POOL] proxy_refresher skipped /reload: :8029 pool size unknown")
            _summary(0, -1, -1, "pool_unknown", sent=0)
            return 0
        pool_size = pool["pool_size"]
        healthy_unblocked = max(0, pool["healthy_count"] - pool["provider_blocked_count"] - pool["open_circuits"])
        pool_now = pool_size
        mode = "additive"

        if not background and pool_size + len(found) > SAFE_POOL_TARGET and healthy_unblocked < 8 and pool_size >= 95:
            # Emergency prune ONLY when the hits do not fit, near the cap, with < 8 healthy unblocked left
            top = pool["top_proxies"]
            keep = [
                {"url": str(tp["url"]), "ms": float(tp.get("ema_ms") or 5000.0), "verified_at": time.time(), "provider_key": "capriole"}
                for tp in top
                if tp.get("url") and str(tp["url"]) not in blocked and tp.get("health") == "healthy" and int(tp.get("failures") or 0) == 0
                and _is_usable_proxy_host(str(tp["url"]))
            ][:15]
            if not keep and top and top[0].get("url") and _is_usable_proxy_host(str(top[0]["url"])):
                keep = [{"url": str(top[0]["url"]), "provider_key": "capriole"}]
            if keep:
                prune_resp = httpx.post(
                    f"{base}/reload",
                    json={"proxies": keep, "replace": True, "default_provider": "capriole"},
                    timeout=3.0,
                )
                prune_resp.raise_for_status()
                mode = "emergency_prune"
                pool_now = len(keep)
                try:
                    pool_now = int((prune_resp.json() or {}).get("pool_size", pool_now))
                except Exception:
                    pass

        # Kept entries are already in the pool, so only new hits can grow it.
        added_batch = found[: max(0, SAFE_POOL_TARGET - pool_now)]
        if not added_batch:
            _finalize_pass(0)
            LOG.warning("[PROXY_POOL] proxy_refresher skipped /reload: pool %d at safe cap %d", pool_now, SAFE_POOL_TARGET)
            _summary(0, pool_size, pool_now, "pool_full", sent=0)
            return 0
        resp = httpx.post(
            f"{base}/reload",
            json={"proxies": added_batch, "replace": False, "default_provider": "capriole"},
            timeout=3.0,
        )
        resp.raise_for_status()
        try:
            reload_data = resp.json()
        except Exception:
            reload_data = {}
        if not isinstance(reload_data, dict):
            reload_data = {}
        if "newly_added" in reload_data or "circuits_closed" in reload_data:
            effective_added = max(0, int(reload_data.get("newly_added") or 0)) + max(
                0, int(reload_data.get("circuits_closed") or 0)
            )
        elif mode == "additive" and isinstance(reload_data.get("pool_size"), int) and not isinstance(reload_data.get("pool_size"), bool):
            effective_added = max(0, int(reload_data["pool_size"]) - pool_now)
        else:
            effective_added = len(added_batch)
        _finalize_pass(effective_added)
        final_pool = int(reload_data["pool_size"]) if isinstance(reload_data.get("pool_size"), int) else (pool_now + effective_added)
        _summary(effective_added, pool_size, final_pool, mode, sent=len(added_batch))
        return effective_added
    except Exception as exc:
        _finalize_pass(0)
        LOG.warning("[PROXY_POOL] proxy_refresher /reload failed: %s", type(exc).__name__)
        return 0


# ---- idle pre-warm (PROXY-CACHE-EVICT-HYBRID-01 + adaptive interval T-84). Off unless CAPRIOLE_PREWARM_ENABLED=1.
# It only ever pushes through :8029 /reload; the cache file belongs to :8029.
DEFAULT_PREWARM_INTERVAL_SEC = 600.0
DEFAULT_PREWARM_FAST_INTERVAL_SEC = 60.0
DEFAULT_PREWARM_LOW_INTERVAL_SEC = 300.0
DEFAULT_PREWARM_STARVE_THRESHOLD = 3
DEFAULT_PREWARM_INITIAL_DELAY_SEC = 5.0
DEFAULT_PREWARM_TARGET_USABLE = 15
DEFAULT_PREWARM_BUDGET_SEC = 15.0
PREWARM_STARVE_BUDGET_SEC = 20.0
PREWARM_WAVE_SIZE = 40
PREWARM_STARVE_WAVE_SIZE = 80
_PREWARM_THREAD: Optional[threading.Thread] = None
_PREWARM_STOP = threading.Event()
_PREWARM_LOCK = threading.Lock()
_PREWARM_RUN_LOCK = threading.Lock()


def _prewarm_enabled() -> bool:
    return os.environ.get("CAPRIOLE_PREWARM_ENABLED", "0").strip() == "1"


def _env_num(name: str, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(float(os.environ.get(name, "").strip() or default), hi))
    except ValueError:
        return default


def _compute_prewarm_interval_sec(
    usable: Optional[int], target: int = DEFAULT_PREWARM_TARGET_USABLE, zero_streak: int = 0
) -> float:
    """Adaptive sleep interval between idle pre-warm checks; honors explicit CAPRIOLE_PREWARM_INTERVAL_SEC."""
    if os.environ.get("CAPRIOLE_PREWARM_INTERVAL_SEC", "").strip():
        return _env_num("CAPRIOLE_PREWARM_INTERVAL_SEC", DEFAULT_PREWARM_INTERVAL_SEC, 0.05, 86400.0)
    fast = _env_num("CAPRIOLE_PREWARM_FAST_INTERVAL_SEC", DEFAULT_PREWARM_FAST_INTERVAL_SEC, 5.0, 3600.0)
    low = _env_num("CAPRIOLE_PREWARM_LOW_INTERVAL_SEC", DEFAULT_PREWARM_LOW_INTERVAL_SEC, fast, 7200.0)
    if usable is None:
        return low
    if int(usable) <= DEFAULT_PREWARM_STARVE_THRESHOLD:
        return min(low, fast * (1 + min(max(0, int(zero_streak)), 2)))
    if int(usable) < int(target):
        return low
    return DEFAULT_PREWARM_INTERVAL_SEC


def _prewarm_target() -> int:
    """CAPRIOLE_PREWARM_TARGET_USABLE, or more for ten minutes after several turns ran at once (elastic reserve)."""
    target = int(_env_num("CAPRIOLE_PREWARM_TARGET_USABLE", DEFAULT_PREWARM_TARGET_USABLE, 1, SAFE_POOL_TARGET))
    if os.environ.get("CAPRIOLE_ELASTIC_RESERVE_ENABLED", "0").strip() == "1":
        target = max(target, elastic_target(recent_workers()))
    return target


def _run_idle_prewarm_with_state(
    is_busy_fn: Optional[Callable[[], bool]] = None, *, gateway_url: str = "http://127.0.0.1:8029"
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one idle pre-warm check, returning (public_result, internal_state_for_scheduler)."""
    target_default = _prewarm_target()

    def _skip(action: str, *, usable_val: Optional[int] = None, target_val: int = target_default) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return {"action": action, "added": 0}, {"usable": usable_val, "target": target_val}

    busy = is_busy_fn or (lambda: False)
    if not _prewarm_enabled():
        return _skip("disabled")
    if busy():
        return _skip("busy")
    if network_state.is_blip_active():
        return _skip("network_down")
    if not _PREWARM_RUN_LOCK.acquire(blocking=False):
        return _skip("already_running")
    try:
        pool = _read_pool_health(gateway_url.rstrip("/"))
        if pool is None:
            return _skip("gateway_unavailable")
        usable = pool.get("usable_count")
        if usable is None:  # an older gateway
            usable = max(0, pool["healthy_count"] - pool["provider_blocked_count"] - pool["open_circuits"])
        usable_int = int(usable)
        target = _prewarm_target()
        if usable_int >= target:
            return _skip("target_reached", usable_val=usable_int, target_val=target)
        if pool["pool_size"] >= SAFE_POOL_TARGET:
            return _skip("pool_full", usable_val=usable_int, target_val=target)
        starving = usable_int <= DEFAULT_PREWARM_STARVE_THRESHOLD
        default_budget = PREWARM_STARVE_BUDGET_SEC if starving else DEFAULT_PREWARM_BUDGET_SEC
        wave = PREWARM_STARVE_WAVE_SIZE if starving else PREWARM_WAVE_SIZE
        added = int(refresh_gateway_proxies(
            gateway_url,
            target_hits=target - usable_int,
            budget_sec=_env_num("CAPRIOLE_PREWARM_BUDGET_SEC", default_budget, 1.0, 60.0),
            wave_size=wave,
            background=True,
            stop_fn=busy,
        ) or 0)
        return {"action": "ran", "added": added}, {"usable": usable_int + added, "target": target}
    finally:
        _PREWARM_RUN_LOCK.release()


def maybe_run_idle_prewarm(
    is_busy_fn: Optional[Callable[[], bool]] = None, *, gateway_url: str = "http://127.0.0.1:8029"
) -> Dict[str, Any]:
    """One light top-up of the pool while nothing else is going on. Returns {"action": ..., "added": n}.

    action: disabled, busy, network_down, already_running, gateway_unavailable, target_reached, pool_full, or ran.
    """
    res, _meta = _run_idle_prewarm_with_state(is_busy_fn, gateway_url=gateway_url)
    return res


def start_idle_prewarm_if_enabled(
    is_busy_fn: Optional[Callable[[], bool]] = None, *, gateway_url: str = "http://127.0.0.1:8029"
) -> bool:
    """Start the timer thread (one per process). False, and no thread, unless CAPRIOLE_PREWARM_ENABLED=1."""
    global _PREWARM_THREAD
    if not _prewarm_enabled():
        return False
    with _PREWARM_LOCK:
        if _PREWARM_THREAD is not None and _PREWARM_THREAD.is_alive():
            return True
        _PREWARM_STOP.clear()

        def _loop() -> None:
            explicit = bool(os.environ.get("CAPRIOLE_PREWARM_INTERVAL_SEC", "").strip())
            wait_sec = (
                _env_num("CAPRIOLE_PREWARM_INTERVAL_SEC", DEFAULT_PREWARM_INTERVAL_SEC, 0.05, 86400.0)
                if explicit
                else _env_num("CAPRIOLE_PREWARM_INITIAL_DELAY_SEC", DEFAULT_PREWARM_INITIAL_DELAY_SEC, 0.05, 600.0)
            )
            zero_streak = 0
            while not _PREWARM_STOP.wait(wait_sec):
                try:
                    res, meta = _run_idle_prewarm_with_state(is_busy_fn, gateway_url=gateway_url)
                    if res["action"] == "ran" and res["added"] == 0:
                        zero_streak += 1
                    elif res["added"] > 0 or res["action"] in ("target_reached", "pool_full"):
                        zero_streak = 0
                    wait_sec = _compute_prewarm_interval_sec(
                        meta.get("usable"), int(meta.get("target") or DEFAULT_PREWARM_TARGET_USABLE), zero_streak
                    )
                    LOG.info(
                        "[PROXY_POOL] idle pre-warm: %s added=%d usable=%s next=%.0fs",
                        res["action"], res["added"], meta.get("usable"), wait_sec,
                    )
                    print(
                        f"[PROXY_POOL] ts={time.strftime('%H:%M:%S')} idle pre-warm: "
                        f"{res['action']} added={res['added']} usable={meta.get('usable')} next={wait_sec:.0f}s",
                        flush=True,
                    )
                except Exception as exc:  # the timer outlives one bad round
                    LOG.warning("[PROXY_POOL] idle pre-warm failed: %s", type(exc).__name__)
                    wait_sec = _compute_prewarm_interval_sec(None, DEFAULT_PREWARM_TARGET_USABLE, zero_streak)

        _PREWARM_THREAD = threading.Thread(target=_loop, name="capriole-idle-prewarm", daemon=True)
        _PREWARM_THREAD.start()
        return True


def stop_idle_prewarm(timeout_sec: float = 2.0) -> None:
    """Stop the timer thread, if there is one."""
    global _PREWARM_THREAD
    with _PREWARM_LOCK:
        _PREWARM_STOP.set()
        if _PREWARM_THREAD is not None:
            _PREWARM_THREAD.join(timeout_sec)
            _PREWARM_THREAD = None

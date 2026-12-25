"""
Unified Local ProxyWhirl Gateway (:8029) for standalone-ai-bridges.

Uses real OSS libraries installed in Python 3.12:
- `proxywhirl==0.3.3` (`Proxy`, `ProxyPool`, `SelectionContext`, `SessionPersistenceStrategy`,
  `PerformanceBasedStrategy`)
- `pybreaker==1.4.1` (`CircuitBreaker`)
- FastAPI + Uvicorn HTTP JSON control plane (`127.0.0.1:8029`)

Replaced `go-gost/gost v3.3.3` (`gost.exe`) because Windows Defender blocks the raw Go tunnel binary.
Runs cleanly as pure Python 3.12 with `ensure_headless_stdio()` under `pythonw.exe`.

PROXY-CACHE-EVICT-HYBRID-01 (2026-12-23): this process is the one that keeps `proxies_capriole_cache.json` up to
date (atomic, debounced writes), drops a proxy after 10 transport failures in a row, and drops and quarantines one
that breaks certificate verification at the first report.
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, Iterable, List, Optional, Set, Tuple
from uuid import UUID
import weakref

try:
    import msvcrt  # Windows: byte-range locks that the system releases when the process dies
except ImportError:
    msvcrt = None  # type: ignore[assignment]

try:
    from filelock import FileLock, Timeout as FileLockTimeout
except ImportError:
    FileLock = None  # type: ignore[assignment,misc]
    FileLockTimeout = TimeoutError  # type: ignore[assignment,misc]

import pybreaker
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from proxywhirl.exceptions import ProxyPoolEmptyError
from proxywhirl.models import HealthStatus, Proxy, ProxyPool, SelectionContext, StrategyConfig
from proxywhirl.strategies import PerformanceBasedStrategy, SessionPersistenceStrategy

GITHUB_ROOT = Path(__file__).resolve().parents[1]
if str(GITHUB_ROOT) not in sys.path:
    sys.path.insert(0, str(GITHUB_ROOT))

from shared_bridge_core.io_utils import ensure_headless_stdio, now_cairo_iso  # noqa: E402

LOG = logging.getLogger("proxywhirl_gateway")

GATEWAY_DIR = Path(__file__).resolve().parent
_STATE_DIR = Path(os.environ.get("PROXYWHIRL_STATE_DIR", "").strip() or (GATEWAY_DIR / "state"))
PID_FILE = _STATE_DIR / "proxywhirl_gateway.pid"
LOG_DIR = _STATE_DIR / "logs"
_CACHE_OVERRIDE = os.environ.get("PROXYWHIRL_CACHE_FILE", "").strip()
DEFAULT_CACHE_FILES = [
    Path(_CACHE_OVERRIDE) if _CACHE_OVERRIDE else (_STATE_DIR / "proxies_capriole_cache.json"),
]
_STATE_DIR.mkdir(parents=True, exist_ok=True)
PID_FILE.parent.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_CACHE_FILES[0].parent.mkdir(parents=True, exist_ok=True)
# Age of the cache FILE at boot: a gateway that was off for longer than this starts without it.
DEFAULT_CACHE_MAX_AGE_SEC = 86400.0
# Age of ONE ENTRY (last verification or success) inside a file that is still being updated.
DEFAULT_CACHE_ENTRY_TTL_SEC = 172800.0
DEFAULT_CACHE_MAX_ENTRIES = 150
DEFAULT_CACHE_FLUSH_SEC = 20.0
CACHE_REPLACE_ATTEMPTS = 3
CACHE_REPLACE_WAIT_SEC = 0.05
# Transport failures in a row before a proxy is dropped, and the least time between two that count. The spacing
# only concerns this counter: pybreaker sees every failure at once.
DEFAULT_EVICT_AFTER_FAILURES = 10
DEFAULT_MIN_FAIL_SPACING_SEC = 5.0
DEFAULT_TLS_QUARANTINE_SEC = 86400.0
TLS_QUARANTINE_MAX = 2000
EVICTED_MEMORY_MAX = 2000
BOOT_TCP_TIMEOUT_SEC = 1.0
BOOT_TCP_WORKERS = 32
DEFAULT_CUSTOM_PROXY_FILES = [
    GATEWAY_DIR / "custom_proxies.txt",
    _STATE_DIR / "custom_proxies.txt",
]


TLS_FAILURE_MARKERS: Tuple[str, ...] = ("tls_cert_error", "curl_60", "cert_mismatch", "self_signed")
# Says nothing about the proxy: the client went away, the upstream or the local line is down, or nobody knows.
IGNORED_FAILURE_REASONS = frozenset({
    "cancelled_by_client", "cancelled", "upstream_service_unavailable", "network_blip", "ambiguous", "unknown", "",
})
# LOCK360: a connect timeout on a working line opens the circuit for `cooldown_sec` (or the base below), doubled with
# every further transport failure in a row, up to the maximum: 20, 40, 80, 120 s.
CONNECT_TIMEOUT_REASON = "connect_timeout"
CONNECT_COOLDOWN_BASE_SEC = 20.0
CONNECT_COOLDOWN_MAX_SEC = 120.0
# POST /network_blip takes back transport penalties at most this old.
BLIP_FORGIVE_MAX_SEC = 60.0
FAIL_JOURNAL_MAX = 32  # penalties remembered per proxy, for that request only
# Connection and timeout failures between here and the first byte, or a stream that went dead. Not listed on purpose:
# first_text and total timeouts and empty or cut answers, where a slow model looks the same as a bad proxy.
TRANSPORT_FAILURE_REASONS = frozenset({
    "transport_error", "transport_timeout", "transport_failure", "connect_timeout", "connect_error",
    "connection_error", "connection_refused", "connection_reset", "proxy_connect_error", "proxy_error",
    "read_timeout", "first_byte_timeout", "timeout_first_byte", "stream_idle_timeout", "timeout_idle", "timeout",
})


def _env_num(name: str, default: float, lo: float, hi: float) -> float:
    try:
        val = float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default
    return max(lo, min(val, hi)) if math.isfinite(val) else default


def _num(value: Any) -> float:
    """A finite, non-negative float; 0.0 for anything else a cache file or a client may hold."""
    try:
        val = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return val if math.isfinite(val) and val > 0.0 else 0.0


def redact(text: Any) -> str:
    """Hide `user:pass@` in anything that is logged or returned as an error text."""
    out = re.sub(r"://[^\s/]*@", "://***@", str(text))
    return re.sub(r"[^\s/:@]+:[^\s/@]+@", "***@", out)


def _tag(whirl_url: str) -> str:
    """Short stable id for log lines: proxy addresses never go to the log."""
    return hashlib.sha256(whirl_url.encode("utf-8", "replace")).hexdigest()[:10]


def _address_key(whirl_url: str) -> str:
    """`[user:pass@]host:port` without the scheme: a proxy that intercepts TLS does so over http and socks5 alike."""
    rest = whirl_url.split("://", 1)[-1].split("/", 1)[0]
    creds, _, host = rest.rpartition("@")
    return f"{creds}@{host.lower()}"


def _host_port(whirl_url: str) -> Optional[Tuple[str, int]]:
    host, _, port = _address_key(whirl_url).rpartition("@")[2].rpartition(":")
    return (host.strip("[]"), int(port)) if host and port.isdigit() else None


def _tcp_connect_ok(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=BOOT_TCP_TIMEOUT_SEC):
            return True
    except OSError:
        return False


def classify_failure(reason: str, provider_only: bool = False) -> str:
    """provider | tls | ignored | transport | other ("other" reaches the circuit breaker, never the counter)."""
    low = str(reason or "").strip().lower()
    norm = re.sub(r"[\s\-]+", "_", low)
    if provider_only:
        return "provider"
    if any(m in norm for m in TLS_FAILURE_MARKERS):
        return "tls"
    if "guest_warning" in low or "content" in low or "quota" in low:
        return "provider"
    if norm in IGNORED_FAILURE_REASONS:
        return "ignored"
    return "transport" if norm in TRANSPORT_FAILURE_REASONS else "other"


class _CachedEntry(dict):
    """An entry read from the cache file: its counters are trusted, unlike those of a /reload client."""


def read_cache_file(path: Path) -> Tuple[str, List[Any]]:
    """("ok" | "missing" | "empty" | "corrupt" | "unreadable", entries)."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "missing", []
    except OSError:
        return "unreadable", []
    if not raw.strip(b"\x00 \t\r\n\xef\xbb\xbf"):
        return "empty", []
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        return "corrupt", []
    return ("ok", data) if isinstance(data, list) else ("corrupt", [])


def write_cache_file(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Unique temp file in the same folder, flush, fsync, os.replace. A reader or a virus scanner that holds the
    target open makes os.replace fail on Windows, so that step is tried CACHE_REPLACE_ATTEMPTS times."""
    payload = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(1, CACHE_REPLACE_ATTEMPTS + 1):
            try:
                os.replace(tmp_name, str(path))
                return
            except PermissionError:
                if attempt == CACHE_REPLACE_ATTEMPTS:
                    raise
                time.sleep(CACHE_REPLACE_WAIT_SEC)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass  # already moved into place


# One writer process per cache file. Engines of the same process share the lock (unit tests build many).
_WRITER_LOCK_OFFSET = 1 << 20  # past the PID text, so the file stays readable while it is locked
_WRITER_LOCKS: Dict[str, Tuple[Any, Set[int]]] = {}
_WRITER_LOCKS_GUARD = threading.Lock()


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def claim_cache_writer(path: Path, owner: int = 0) -> bool:
    """True when this process holds `<cache>.writer.lock`. The system frees it when the process ends or is killed,
    so a stale lock file never blocks the next start. (`<cache>.lock` belongs to capriole_runtime.)"""
    key = _path_key(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WRITER_LOCKS_GUARD:
        if key in _WRITER_LOCKS:
            _WRITER_LOCKS[key][1].add(owner)
            return True
        try:
            fh = open(f"{path}.writer.lock", "a+", encoding="ascii")
        except OSError:
            return False
        try:
            if msvcrt is not None:
                fh.seek(_WRITER_LOCK_OFFSET)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            fh.seek(0)
            fh.truncate()
            fh.write(str(os.getpid()))
            fh.flush()
        except OSError:
            fh.close()
            return False
        _WRITER_LOCKS[key] = (fh, {owner})
        return True


def release_cache_writer(path: Path, owner: int = 0) -> None:
    with _WRITER_LOCKS_GUARD:
        held = _WRITER_LOCKS.get(_path_key(path))
        if held is None:
            return
        held[1].discard(owner)
        if not held[1]:
            del _WRITER_LOCKS[_path_key(path)]
            try:
                if msvcrt is not None:
                    held[0].seek(_WRITER_LOCK_OFFSET)
                    msvcrt.locking(held[0].fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            held[0].close()


_LIVE_ENGINES: "weakref.WeakSet[GatewayEngine]" = weakref.WeakSet()


@atexit.register
def _flush_live_engines() -> None:
    for eng in list(_LIVE_ENGINES):
        try:
            eng.flush_cache()
        except Exception:
            pass


def to_whirl_url(raw_url: str) -> Tuple[str, bool]:
    """
    Convert raw/socks5h URL into proxywhirl-compatible URL (`http/https/socks4/socks5`)
    plus a boolean indicating whether remote DNS `socks5h://` is preferred by clients.
    """
    s = str(raw_url or "").strip()
    if not s or s.startswith("#"):
        return "", False
    if "|" in s or "," in s:
        s = s.split(",", 1)[0].split("|", 1)[0].strip()
    if "://" not in s:
        parts = s.split(":")
        if len(parts) == 4:
            h, p, u, pw = parts
            s = f"http://{u}:{pw}@{h}:{p}"
        else:
            s = f"http://{s}"
    low = s.lower()
    if low.startswith("socks5h://"):
        return "socks5://" + s[len("socks5h://") :], True
    if low.startswith("socks5://"):
        return s, False
    return s, False


def to_client_url(whirl_url: str, *, prefer_socks5h: bool = True) -> str:
    """Convert `socks5://` back to `socks5h://` for curl_cffi remote DNS when preferred."""
    s = str(whirl_url or "").strip()
    if prefer_socks5h and s.lower().startswith("socks5://"):
        return "socks5h://" + s[len("socks5://") :]
    return s


class AcquireRequest(BaseModel):
    session_key: str = "__default__"
    provider_key: str = "default"
    exclude_urls: List[str] = Field(default_factory=list)
    prefer_socks5h: bool = True
    target_url: Optional[str] = None


class ReportRequest(BaseModel):
    proxy_url: str
    session_key: str = ""
    provider_key: str = "default"
    ok: bool = True
    reason: str = "ok"
    latency_ms: float = 0.0
    cooldown_sec: float = 0.0
    provider_only: bool = False


class ReloadRequest(BaseModel):
    proxies: List[Any] = Field(default_factory=list)
    replace: bool = False
    default_provider: str = "capriole"


class NetworkBlipRequest(BaseModel):
    window_sec: float = BLIP_FORGIVE_MAX_SEC


class GatewayEngine:
    """Thread-safe ProxyWhirl pool + Sticky Session Persistence + Performance EMA + PyBreaker."""

    def __init__(
        self,
        *,
        auto_load: bool = True,
        cache_files: Optional[List[Path]] = None,
        min_fail_spacing_sec: Optional[float] = None,
        tcp_probe_fn: Optional[Callable[[str, int], bool]] = None,
        boot_tcp_check: bool = False,
    ) -> None:
        """`min_fail_spacing_sec` overrides PROXYWHIRL_MIN_FAIL_SPACING_SEC. The boot TCP check runs only with
        `tcp_probe_fn` (host, port -> bool) or `boot_tcp_check=True`, which only main() sets."""
        self._lock = threading.RLock()
        self._pool = ProxyPool(name="opencode_proxywhirl_gateway")
        self._strategy = SessionPersistenceStrategy(max_sessions=5000, auto_cleanup_threshold=200)
        self._strategy.configure(StrategyConfig(session_stickiness_duration_seconds=900))
        self._strategy._fallback_strategy = PerformanceBasedStrategy(exploration_count=2)
        self._url_to_id: Dict[str, str] = {}
        self._prefer_socks5h: Dict[str, bool] = {}
        self._breakers: Dict[str, pybreaker.CircuitBreaker] = {}
        self._breaker_open_until: Dict[str, float] = {}
        self._provider_cooldowns: Dict[Tuple[str, str], float] = {}
        self._proxy_meta: Dict[str, Dict[str, Any]] = {}
        self._started_at: float = time.time()
        self._cache_files = [Path(f) for f in (DEFAULT_CACHE_FILES if cache_files is None else cache_files)]
        self._min_fail_spacing_sec = min_fail_spacing_sec
        self._last_counted_failure: Dict[str, float] = {}
        # url -> state before each recent transport penalty, oldest first (forgive_network_blip)
        self._fail_journal: Dict[str, List[Dict[str, Any]]] = {}
        self._tls_quarantine: Dict[str, float] = {}  # address -> until; insertion order = age
        self._evicted_at: Dict[str, float] = {}  # url -> time; only a newer verification brings it back
        self._cache_dirty = False
        self._flush_timer: Optional[threading.Timer] = None
        self._writer_denied = False  # logged once, not on every retry
        # The first cache file is written by this engine. An engine built with auto_load=False (unit tests) never
        # writes the real file, whatever happens to its pool.
        real = {_path_key(f) for f in DEFAULT_CACHE_FILES}
        self._persist = bool(self._cache_files) and (auto_load or _path_key(self._cache_files[0]) not in real)
        if self._persist:
            _LIVE_ENGINES.add(self)
        if auto_load:
            probe = tcp_probe_fn or (_tcp_connect_ok if boot_tcp_check else None)
            self.load_default_sources(tcp_probe_fn=probe)

    # ---- cache file
    def _mark_cache_dirty(self) -> None:
        """Ask for a write at most PROXYWHIRL_CACHE_FLUSH_SEC from now; changes until then share it."""
        self._cache_dirty = True
        if not self._persist or self._flush_timer is not None:
            return
        wait = _env_num("PROXYWHIRL_CACHE_FLUSH_SEC", DEFAULT_CACHE_FLUSH_SEC, 0.05, 3600.0)
        timer = threading.Timer(wait, self._timed_flush)
        timer.daemon = True
        self._flush_timer = timer
        timer.start()

    def _timed_flush(self) -> None:
        with self._lock:
            self._flush_timer = None
            if self._cache_dirty and not self.flush_cache():
                self._mark_cache_dirty()  # e.g. the file was held open: try again after the next interval

    def flush_cache(self) -> bool:
        """Write pending changes now. True when the file was written."""
        with self._lock:
            if not self._persist or not self._cache_dirty:
                return False
            path = self._cache_files[0]
            if not path.parent.is_dir():
                return False
            if not claim_cache_writer(path, id(self)):
                if not self._writer_denied:
                    LOG.warning("cache not written: another gateway process is its writer")
                self._writer_denied = True
                return False
            self._writer_denied = False
            try:
                if FileLock is None:
                    self._write_cache(path)
                else:  # capriole_runtime takes the same lock around its own read-modify-write
                    with FileLock(f"{path}.lock", timeout=0.2):
                        self._write_cache(path)
            except (OSError, FileLockTimeout) as exc:
                LOG.warning("cache write failed: %s", type(exc).__name__)
                return False
            self._cache_dirty = False
            if self._flush_timer is not None:
                self._flush_timer.cancel()
                self._flush_timer = None
            return True

    def _write_cache(self, path: Path) -> None:
        status, old = read_cache_file(path)
        if status == "unreadable":
            raise PermissionError("cache file is not readable right now")
        if status == "corrupt":
            shutil.copyfile(path, f"{path}.corrupt")
            LOG.warning("cache file was corrupt; its content was kept next to it as .corrupt")
        elif status == "ok" and old:
            shutil.copyfile(path, f"{path}.bak")
        write_cache_file(path, self._cache_rows(time.time()))

    def _cache_rows(self, now: float) -> List[Dict[str, Any]]:
        """Entries worth keeping, best first: fewest failures, then latest success or verification, then fastest."""
        rows: List[Dict[str, Any]] = []
        for whirl_url, meta in self._proxy_meta.items():
            if self._is_expired_entry(meta, now) or self._is_quarantined(whirl_url, now):
                continue
            proxy = self._pooled(whirl_url)
            provider = str(meta.get("provider_key") or "capriole")
            cooldown = self._provider_cooldowns.get((provider, whirl_url), 0.0)
            if proxy is None:  # an entry the pool had no room for still carries the cooldown it was saved with
                cooldown = max(cooldown, _num(meta.get("cooldown_until")))
            fails = int(_num(meta.get("consecutive_failures")))
            rows.append({
                **meta,
                "url": to_client_url(whirl_url, prefer_socks5h=self._prefer_socks5h.get(whirl_url, True)),
                "ms": round(_num(proxy.ema_response_time_ms if proxy is not None else 0) or _num(meta.get("ms")), 1),
                "verified_at": _num(meta.get("verified_at")),
                "last_success_at": _num(meta.get("last_success_at")),
                "last_failure_at": _num(meta.get("last_failure_at")),
                "cooldown_until": cooldown if cooldown > now else 0.0,
                "consecutive_failures": fails,
                "failures": fails,  # the name capriole_runtime reads
                "failure_class": str(meta.get("failure_class") or ""),
                "provider_key": provider,
            })
        rows.sort(key=lambda r: (r["consecutive_failures"], -self._entry_seen_at(r), r["ms"] or math.inf, r["url"]))
        return rows[: int(_env_num("PROXYWHIRL_CACHE_MAX_ENTRIES", DEFAULT_CACHE_MAX_ENTRIES, 1, 10000))]

    @staticmethod
    def _entry_seen_at(meta: Dict[str, Any]) -> float:
        return max(_num(meta.get(k)) for k in ("last_success_at", "verified_at", "first_seen_at"))

    def _is_expired_entry(self, meta: Dict[str, Any], now: float) -> bool:
        """Never verified, not seen working for PROXYWHIRL_CACHE_ENTRY_TTL_SEC, or at the failure limit."""
        seen = self._entry_seen_at(meta)
        ttl = _env_num("PROXYWHIRL_CACHE_ENTRY_TTL_SEC", DEFAULT_CACHE_ENTRY_TTL_SEC, 0.0, 31536000.0)
        if seen <= 0.0 or (ttl > 0.0 and now - seen > ttl):
            return True
        return _num(meta.get("consecutive_failures")) >= self._evict_after()

    def close(self) -> None:
        """Flush and give up the writer lock."""
        self.flush_cache()
        with self._lock:
            if self._flush_timer is not None:
                self._flush_timer.cancel()
                self._flush_timer = None
        if self._persist:
            release_cache_writer(self._cache_files[0], id(self))

    # ---- eviction
    @staticmethod
    def _evict_after() -> int:
        return int(_env_num("PROXYWHIRL_EVICT_AFTER_FAILURES", DEFAULT_EVICT_AFTER_FAILURES, 1, 1000))

    def _pooled(self, whirl_url: str) -> Optional[Proxy]:
        proxy_id = self._url_to_id.get(whirl_url)
        try:
            return self._pool.get_proxy_by_id(UUID(proxy_id)) if proxy_id else None
        except Exception:
            return None

    def _is_quarantined(self, whirl_url: str, now: float) -> bool:
        key = _address_key(whirl_url)
        until = self._tls_quarantine.get(key)
        if until is None:
            return False
        if until <= now:
            del self._tls_quarantine[key]
            return False
        return True

    def _quarantine(self, whirl_url: str, now: float) -> None:
        key = _address_key(whirl_url)
        self._tls_quarantine.pop(key, None)
        while len(self._tls_quarantine) >= TLS_QUARANTINE_MAX:
            del self._tls_quarantine[next(iter(self._tls_quarantine))]
        ttl = _env_num("PROXYWHIRL_TLS_QUARANTINE_SEC", DEFAULT_TLS_QUARANTINE_SEC, 1.0, 31536000.0)
        self._tls_quarantine[key] = now + ttl

    def _forget(self, whirl_url: str) -> None:
        """Remove a proxy from the pool, from the data the cache file is written from, and from every session."""
        proxy_id = self._url_to_id.pop(whirl_url, None)
        if proxy_id:
            self._pool.remove_proxy(UUID(proxy_id))
            for sess in self._strategy._session_manager.get_all_sessions():
                if str(sess.proxy_id) == proxy_id:
                    self._strategy.close_session(sess.session_id)
        for store in (
            self._proxy_meta, self._breakers, self._breaker_open_until, self._last_counted_failure, self._fail_journal,
        ):
            store.pop(whirl_url, None)
        self._mark_cache_dirty()

    def _count_transport_failure(self, whirl_url: str, meta: Dict[str, Any], now: float) -> bool:
        """Count one failure unless the last counted one is too recent. True when the limit is reached."""
        spacing = self._min_fail_spacing_sec
        if spacing is None:
            spacing = _env_num("PROXYWHIRL_MIN_FAIL_SPACING_SEC", DEFAULT_MIN_FAIL_SPACING_SEC, 0.0, 3600.0)
        last = self._last_counted_failure.get(whirl_url)
        if last is None or abs(now - last) >= spacing:
            self._last_counted_failure[whirl_url] = now
            meta["consecutive_failures"] = int(_num(meta.get("consecutive_failures"))) + 1
        return _num(meta.get("consecutive_failures")) >= self._evict_after()

    # ---- network blip
    def _journal_transport_failure(self, whirl_url: str, meta: Dict[str, Any], proxy: Proxy, now: float) -> None:
        """Remember what a transport failure is about to change, so a blip on the local line can be taken back."""
        entries = [e for e in self._fail_journal.get(whirl_url, ()) if now - e["at"] <= BLIP_FORGIVE_MAX_SEC]
        entries.append({
            "at": now,
            "meta": {k: meta.get(k) for k in ("consecutive_failures", "last_failure_at", "failure_class")},
            "last_counted": self._last_counted_failure.get(whirl_url),
            "health": proxy.health_status,
            "pool_failures": proxy.consecutive_failures,
            "circuit_open": self._is_breaker_open(whirl_url, now),
            "open_until": self._breaker_open_until.get(whirl_url),
        })
        # The oldest entry holds the state to go back to: when full, drop from the middle, not from the front.
        self._fail_journal[whirl_url] = entries if len(entries) <= FAIL_JOURNAL_MAX else entries[:1] + entries[2:]

    def forgive_network_blip(self, window_sec: float = BLIP_FORGIVE_MAX_SEC) -> Dict[str, Any]:
        """The local line was down: undo the transport penalties of the last `window_sec` (at most 60) seconds.

        Circuit, health and failure counter go back to what they were before the first of them. TLS quarantine,
        provider cooldowns, evictions, and proxies that also failed for another reason since are left alone.
        """
        now = time.time()
        window = max(0.0, min(_num(window_sec), BLIP_FORGIVE_MAX_SEC))
        forgiven = 0
        with self._lock:
            for whirl_url, entries in list(self._fail_journal.items()):
                first = next((e for e in entries if now - e["at"] <= window), None)
                if first is None:
                    continue
                older = [e for e in entries if e["at"] < first["at"]]
                if older:
                    self._fail_journal[whirl_url] = older
                else:
                    del self._fail_journal[whirl_url]
                proxy, meta = self._pooled(whirl_url), self._proxy_meta.get(whirl_url)
                if proxy is None or meta is None or self._is_quarantined(whirl_url, now):
                    continue
                self._breaker_open_until.pop(whirl_url, None)
                cb = self._breakers.get(whirl_url)
                still_open = first["circuit_open"] and (first["open_until"] is None or first["open_until"] > now)
                if cb is not None and not still_open:
                    cb.close()
                    cb._state_storage.reset_counter()
                elif still_open and first["open_until"] is not None:
                    self._breaker_open_until[whirl_url] = first["open_until"]
                meta.update(first["meta"])
                if first["last_counted"] is None:
                    self._last_counted_failure.pop(whirl_url, None)
                else:
                    self._last_counted_failure[whirl_url] = first["last_counted"]
                proxy.health_status = first["health"]
                proxy.consecutive_failures = first["pool_failures"]
                forgiven += 1
            if forgiven:
                self._mark_cache_dirty()
            self._prune_expired_cooldowns(now)
            LOG.warning("network blip: transport penalties of the last %.0fs undone for %d proxies", window, forgiven)
            return {
                "ok": True,
                "action": "network_blip_forgiven",
                "window_sec": window,
                "forgiven": forgiven,
                "usable_count": self._usable_count(now),
            }

    def _get_breaker(self, whirl_url: str) -> pybreaker.CircuitBreaker:
        cb = self._breakers.get(whirl_url)
        if cb is None:
            cb = pybreaker.CircuitBreaker(fail_max=2, reset_timeout=45, name=_tag(whirl_url))
            self._breakers[whirl_url] = cb
        return cb

    def _can_revive_health(self, whirl_url: str, now: float) -> bool:
        """True unless TLS-quarantined, evicted, or at the consecutive transport failure cap."""
        if not whirl_url or self._is_quarantined(whirl_url, now) or whirl_url in self._evicted_at:
            return False
        meta = self._proxy_meta.get(whirl_url) or {}
        return _num(meta.get("consecutive_failures")) < self._evict_after()

    def _close_breaker(self, whirl_url: str) -> bool:
        """Close any circuit breaker tracking `whirl_url` and restore UNHEALTHY/DEAD -> DEGRADED below evict cap."""
        was_until = self._breaker_open_until.pop(whirl_url, None) is not None
        cb = self._breakers.get(whirl_url)
        was_open = False
        if cb is not None and str(cb.current_state).lower() != "closed":
            was_open = True
            try:
                cb.close()
            except Exception:
                pass
        if (was_until or was_open) and self._can_revive_health(whirl_url, time.time()):
            proxy_obj = self._pooled(whirl_url)
            if proxy_obj is not None and proxy_obj.health_status in (HealthStatus.UNHEALTHY, HealthStatus.DEAD):
                proxy_obj.health_status = HealthStatus.DEGRADED
                proxy_obj.consecutive_failures = 0
        return was_until or was_open

    def _is_breaker_open(self, whirl_url: str, now: float) -> bool:
        open_until = self._breaker_open_until.get(whirl_url)
        if open_until is not None:
            if open_until > now:
                return True
            self._close_breaker(whirl_url)
            return False
        cb = self._breakers.get(whirl_url)
        if cb is None:
            return False
        if str(cb.current_state).lower() == "open":
            opened_at = getattr(getattr(cb, "_state_storage", None), "opened_at", None)
            if isinstance(opened_at, datetime):
                opened_utc = (
                    opened_at.replace(tzinfo=timezone.utc)
                    if opened_at.tzinfo is None
                    else opened_at.astimezone(timezone.utc)
                )
                reset_sec = float(getattr(cb, "reset_timeout", 45) or 45)
                if (datetime.now(timezone.utc) - opened_utc).total_seconds() >= reset_sec:
                    self._close_breaker(whirl_url)
                    return False
            return True
        return False

    def _prune_expired_cooldowns(self, now: float) -> None:
        dead_keys = [k for k, until in self._provider_cooldowns.items() if until <= now]
        for k in dead_keys:
            self._provider_cooldowns.pop(k, None)
        dead_cb = [u for u, until in self._breaker_open_until.items() if until <= now]
        for u in dead_cb:
            self._close_breaker(u)
        for u, cb in list(self._breakers.items()):
            if u not in self._breaker_open_until and str(cb.current_state).lower() == "open":
                self._is_breaker_open(u, now)
        for p in self._pool.get_all_proxies():
            if p.health_status == HealthStatus.UNHEALTHY:
                purl = str(p.url)
                if not self._is_breaker_open(purl, now) and self._can_revive_health(purl, now):
                    p.health_status = HealthStatus.DEGRADED
                    p.consecutive_failures = 0

    def _is_usable_proxy(self, p: Proxy, now: float, provider: str = "capriole") -> bool:
        if p.health_status in (HealthStatus.DEAD, HealthStatus.UNHEALTHY):
            return False
        purl = str(p.url)
        if self._is_breaker_open(purl, now):
            return False
        if self._provider_cooldowns.get((provider, purl), 0.0) > now:
            return False
        return True

    def _usable_count(self, now: float, provider: str = "capriole") -> int:
        return sum(1 for p in self._pool.get_all_proxies() if self._is_usable_proxy(p, now, provider))

    def _merge_meta(self, whirl_url: str, item: Dict[str, Any]) -> None:
        """Refresh the stored fields. The failure history is this engine's own: a /reload neither resets nor sets
        it (only a reported success resets it), and an entry from the cache file brings the history it was saved with."""
        prev = self._proxy_meta.get(whirl_url, {})
        history = prev or (item if isinstance(item, _CachedEntry) else {})
        meta = {**prev, **item}
        meta["ms"] = _num(item.get("ms")) or _num(item.get("p50_ms")) or _num(prev.get("ms"))
        meta["verified_at"] = max(_num(item.get("verified_at")), _num(prev.get("verified_at")))
        for key in ("last_success_at", "last_failure_at"):
            meta[key] = _num(history.get(key))
        meta["consecutive_failures"] = int(_num(history.get("consecutive_failures")))
        meta["failure_class"] = str(history.get("failure_class") or "")
        self._proxy_meta[whirl_url] = meta

    def _upsert_proxy_entry_detailed(
        self, item: Any, *, default_provider: str = "capriole", now: float = 0.0, rejects: Optional[Counter] = None
    ) -> Tuple[Optional[str], bool, bool]:
        rejects = Counter() if rejects is None else rejects
        if isinstance(item, dict):
            raw_url = str(item.get("url") or "").strip()
            ms_val = _num(item.get("ms")) or _num(item.get("p50_ms"))
            cooldown_until = _num(item.get("cooldown_until"))
            verified_at = _num(item.get("verified_at"))
            provider = str(item.get("provider_key") or default_provider or "capriole").strip() or "capriole"
        else:
            raw_url = str(item or "").strip()
            ms_val = 0.0
            cooldown_until = 0.0
            verified_at = 0.0
            provider = default_provider
            item = {"url": raw_url}

        whirl_url, prefer_h = to_whirl_url(raw_url)
        if not whirl_url:
            return None, False, False

        if self._is_quarantined(whirl_url, now):
            rejects["tls_quarantine"] += 1
            return None, False, False
        evicted_at = self._evicted_at.get(whirl_url)
        if evicted_at is not None:
            if verified_at < evicted_at:  # not verified again since it was dropped
                rejects["evicted"] += 1
                return None, False, False
            del self._evicted_at[whirl_url]
            self._breakers.pop(whirl_url, None)
            self._breaker_open_until.pop(whirl_url, None)

        proxy: Optional[Proxy] = None
        if self._pooled(whirl_url) is None:
            if self._pool.size >= self._pool.max_pool_size:
                rejects["pool_full"] += 1
                if isinstance(item, _CachedEntry):
                    self._merge_meta(whirl_url, item)  # no room now, but it stays in the cache file
                return None, False, False
            try:
                proxy = Proxy(url=whirl_url, source="file")
            except ValueError:  # its text quotes the URL: count it, never let it reach a traceback in the log
                rejects["invalid"] += 1
                return None, False, False

        self._prefer_socks5h[whirl_url] = self._prefer_socks5h.get(whirl_url, False) or prefer_h
        self._merge_meta(whirl_url, item)

        if cooldown_until > now:
            self._provider_cooldowns[(provider, whirl_url)] = max(
                self._provider_cooldowns.get((provider, whirl_url), 0.0),
                cooldown_until,
            )

        existing_id = self._url_to_id.get(whirl_url)
        if existing_id:
            try:
                existing_proxy = self._pool.get_proxy_by_id(UUID(existing_id))
            except Exception:
                existing_proxy = None
            if existing_proxy is not None:
                revived = False
                prov_blocked = self._provider_cooldowns.get((provider, whirl_url), 0.0) > now
                if verified_at > 0.0 and cooldown_until <= now and not prov_blocked:
                    if existing_proxy.health_status in (
                        HealthStatus.DEAD,
                        HealthStatus.UNHEALTHY,
                        HealthStatus.DEGRADED,
                    ):
                        existing_proxy.health_status = HealthStatus.HEALTHY
                        existing_proxy.consecutive_failures = 0
                        revived = True
                    if self._close_breaker(whirl_url):
                        revived = True
                    self._fail_journal.pop(whirl_url, None)  # freshly verified: better than any older state
                if ms_val > 0.0 and existing_proxy.ema_response_time_ms is None:
                    existing_proxy.ema_response_time_ms = ms_val
                return whirl_url, False, revived

        if proxy is None:  # the pool lost it between the two lookups; cannot happen under the engine lock
            return None, False, False
        if ms_val > 0.0:
            proxy.health_status = HealthStatus.HEALTHY
            proxy.ema_response_time_ms = ms_val
            proxy.latency_ms = ms_val
        self._pool.add_proxy(proxy)
        self._url_to_id[whirl_url] = str(proxy.id)
        return whirl_url, True, False

    def _upsert_proxy_entry(self, item: Any, *, default_provider: str = "capriole", now: float = 0.0) -> Optional[str]:
        return self._upsert_proxy_entry_detailed(item, default_provider=default_provider, now=now)[0]

    def reload_proxies(
        self,
        entries: Iterable[Any],
        *,
        replace: bool = False,
        default_provider: str = "capriole",
    ) -> Dict[str, Any]:
        now = time.time()
        kept_urls: Set[str] = set()
        added = 0
        newly_added = 0
        circuits_closed = 0
        rejects: Counter = Counter()
        with self._lock:
            for item in entries:
                w, is_new, revived = self._upsert_proxy_entry_detailed(
                    item, default_provider=default_provider, now=now, rejects=rejects
                )
                if w:
                    if not isinstance(item, _CachedEntry):
                        self._mark_cache_dirty()
                    kept_urls.add(w)
                    added += 1
                    if is_new:
                        newly_added += 1
                    if revived:
                        circuits_closed += 1
            if replace and kept_urls:
                for p in list(self._pool.get_all_proxies()):
                    purl = str(p.url)
                    if purl not in kept_urls:
                        self._forget(purl)
            self._prune_expired_cooldowns(now)
            return {
                "ok": True,
                "loaded_entries": added,
                "newly_added": newly_added,
                "circuits_closed": circuits_closed,
                "rejected": dict(rejects),
                "pool_size": self._pool.size,
                "healthy_count": self._pool.healthy_count,
                "usable_count": self._usable_count(now, default_provider),
            }

    def _read_cached_entries(self, cf: Path, now: float) -> List[_CachedEntry]:
        """Usable entries of one cache file. A damaged file falls back to the copy of its last good content."""
        max_age = _env_num("PROXYWHIRL_CACHE_MAX_AGE_SEC", DEFAULT_CACHE_MAX_AGE_SEC, 0.0, 31536000.0)
        for path in (cf, Path(f"{cf}.bak")):
            try:
                mtime = path.stat().st_mtime
            except OSError:
                mtime = now
            status, data = read_cache_file(path)
            if status == "missing":
                return []
            if status != "ok":
                LOG.warning("cache file %s is %s", path.name, status)
                continue
            if max_age > 0 and now - mtime > max_age:
                return []
            out: List[_CachedEntry] = []
            for raw in data:
                entry = _CachedEntry(raw if isinstance(raw, dict) else {"url": str(raw or "")})
                if self._entry_seen_at(entry) <= 0.0:
                    entry["first_seen_at"] = mtime  # older formats: count its age from the file, not as verified
                addressed = _host_port(to_whirl_url(str(entry.get("url") or ""))[0]) is not None
                if addressed and not self._is_expired_entry(entry, now):
                    out.append(entry)
            return out
        return []

    @staticmethod
    def _tcp_alive(entries: List[_CachedEntry], probe: Callable[[str, int], bool]) -> List[_CachedEntry]:
        """Entries whose port accepts a connection. All of them when none does: then the network is not up yet."""
        def _alive(entry: _CachedEntry) -> bool:
            target = _host_port(to_whirl_url(str(entry.get("url") or ""))[0])
            try:
                return target is None or bool(probe(*target))
            except Exception:
                return True

        if not entries:
            return entries
        with ThreadPoolExecutor(max_workers=min(BOOT_TCP_WORKERS, len(entries))) as pool:
            flags = list(pool.map(_alive, entries))
        LOG.info("boot TCP check: %d of %d cached proxies answer", sum(flags), len(entries))
        return [e for e, ok in zip(entries, flags) if ok] if any(flags) else entries

    def load_default_sources(self, *, tcp_probe_fn: Optional[Callable[[str, int], bool]] = None) -> Dict[str, Any]:
        now = time.time()
        cached: Dict[str, _CachedEntry] = {}
        for cf in self._cache_files:
            for entry in self._read_cached_entries(cf, now):
                cached.setdefault(to_whirl_url(str(entry.get("url") or ""))[0], entry)
        cached.pop("", None)
        ranked = sorted(cached.values(), key=lambda e: (
            _num(e.get("consecutive_failures")), -self._entry_seen_at(e), _num(e.get("ms")) or math.inf, str(e["url"]),
        ))
        custom: List[Dict[str, Any]] = []
        for tf in DEFAULT_CUSTOM_PROXY_FILES:
            if tf.exists():
                for ln in tf.read_text(encoding="utf-8", errors="replace").splitlines():
                    s = ln.strip()
                    if s and not s.startswith("#"):
                        custom.append({"url": s, "provider_key": "capriole"})
        use = ranked if tcp_probe_fn is None else self._tcp_alive(ranked, tcp_probe_fn)
        with self._lock:
            # The owner's own list always fits in; cached entries take the room that is left, best first.
            extra = {to_whirl_url(c["url"])[0] for c in custom} - set(cached) - set(self._url_to_id)
            use = use[: max(0, self._pool.max_pool_size - self._pool.size - len(extra))]
            used = {id(e) for e in use}
            for entry in ranked:
                whirl_url, prefer_h = to_whirl_url(str(entry["url"]))
                if id(entry) not in used and whirl_url not in self._proxy_meta and whirl_url not in self._evicted_at:
                    self._prefer_socks5h[whirl_url] = prefer_h
                    self._merge_meta(whirl_url, entry)  # not in the pool, but not lost from the file either
            return self.reload_proxies([*use, *custom], replace=False, default_provider="capriole")

    def acquire(
        self,
        *,
        session_key: str = "__default__",
        provider_key: str = "default",
        exclude_urls: Optional[Iterable[str]] = None,
        prefer_socks5h: bool = True,
        target_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        prov = str(provider_key or "default").strip() or "default"
        sess = str(session_key or "__default__").strip() or "__default__"
        comp_sid = f"{prov}:{sess}"

        with self._lock:
            self._prune_expired_cooldowns(now)
            if self._pool.size == 0:
                self.load_default_sources()

            excluded_whirl: Set[str] = set()
            for raw in exclude_urls or ():
                w, _ = to_whirl_url(str(raw))
                if w:
                    excluded_whirl.add(w)

            for (p_k, w_url), until in self._provider_cooldowns.items():
                if p_k == prov and until > now:
                    excluded_whirl.add(w_url)

            for w_url in list(self._url_to_id.keys()):
                if self._is_breaker_open(w_url, now):
                    excluded_whirl.add(w_url)

            excluded_ids: Set[str] = {
                self._url_to_id[u] for u in excluded_whirl if u in self._url_to_id
            }

            existing_sess = self._strategy._session_manager.get_session(comp_sid)
            if existing_sess is not None and str(existing_sess.proxy_id) in excluded_ids:
                self._strategy.close_session(comp_sid)

            ctx = SelectionContext(
                session_id=comp_sid,
                failed_proxy_ids=list(excluded_ids),
                target_url=target_url,
            )

            try:
                selected = self._strategy.select(self._pool, ctx)
            except ProxyPoolEmptyError as exc:
                raise HTTPException(
                    status_code=503,
                    detail={"ok": False, "error": f"No healthy proxies available: {redact(exc)}"},
                ) from exc

            if str(selected.id) in excluded_ids:
                self._strategy.close_session(comp_sid)
                try:
                    selected = self._strategy.select(self._pool, ctx)
                except ProxyPoolEmptyError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail={"ok": False, "error": f"All eligible proxies excluded: {redact(exc)}"},
                    ) from exc

            whirl_url = str(selected.url)
            use_5h = bool(prefer_socks5h and self._prefer_socks5h.get(whirl_url, True))
            client_url = to_client_url(whirl_url, prefer_socks5h=use_5h)
            return {
                "ok": True,
                "proxy_url": client_url,
                "whirl_url": whirl_url,
                "proxy_id": str(selected.id),
                "session_key": sess,
                "provider_key": prov,
                "strategy": "SessionPersistenceStrategy+PerformanceBasedStrategy",
                "ema_ms": selected.ema_response_time_ms,
                "pool_size": self._pool.size,
                "healthy_count": self._pool.healthy_count,
                "usable_count": self._usable_count(now, prov),
            }

    def report(
        self,
        *,
        proxy_url: str,
        session_key: str = "",
        provider_key: str = "default",
        ok: bool = True,
        reason: str = "ok",
        latency_ms: float = 0.0,
        cooldown_sec: float = 0.0,
        provider_only: bool = False,
    ) -> Dict[str, Any]:
        now = time.time()
        prov = str(provider_key or "default").strip() or "default"
        sess = str(session_key or "").strip()
        comp_sid = f"{prov}:{sess}" if sess else ""
        whirl_url, _ = to_whirl_url(proxy_url)

        with self._lock:
            proxy_id = self._url_to_id.get(whirl_url)
            proxy_obj: Optional[Proxy] = None
            if proxy_id:
                try:
                    proxy_obj = self._pool.get_proxy_by_id(UUID(proxy_id))
                except Exception:
                    proxy_obj = None

            meta = self._proxy_meta.get(whirl_url) if proxy_obj is not None else None
            if ok:
                cb = self._get_breaker(whirl_url) if whirl_url else None
                if meta is not None:
                    meta.update(consecutive_failures=0, last_success_at=now, failure_class="")
                    self._last_counted_failure.pop(whirl_url, None)
                    self._mark_cache_dirty()
                self._fail_journal.pop(whirl_url, None)
                if proxy_obj is not None:
                    self._strategy.record_result(proxy_obj, True, max(1.0, float(latency_ms or 50.0)))
                if cb is not None:
                    try:
                        cb.close()
                    except Exception:
                        pass
                self._breaker_open_until.pop(whirl_url, None)
                return {
                    "ok": True,
                    "action": "recorded_success",
                    "whirl_url": whirl_url,
                    "circuit_state": str(cb.current_state) if cb else "closed",
                }

            kind = classify_failure(reason, provider_only)
            if comp_sid:
                self._strategy.close_session(comp_sid)

            if kind == "ignored":
                if proxy_obj is not None and proxy_obj.requests_active > 0:
                    proxy_obj.requests_active -= 1  # the request is over, with no verdict on the proxy
                return {
                    "ok": True,
                    "action": "ignored_non_proxy_error",
                    "whirl_url": whirl_url,
                    "global_health": proxy_obj.health_status.value if proxy_obj else "unknown",
                }

            if kind == "tls":
                if whirl_url:
                    self._quarantine(whirl_url, now)
                    for known in [u for u in self._proxy_meta if _address_key(u) == _address_key(whirl_url)]:
                        self._forget(known)
                    LOG.warning("proxy %s dropped: certificate verification failed", _tag(whirl_url))
                return {
                    "ok": True,
                    "action": "evicted_tls_cert_error",
                    "whirl_url": whirl_url,
                    "global_health": "evicted",
                }

            if kind == "provider":
                cd = max(60.0, float(cooldown_sec or 86400.0))
                if whirl_url:
                    self._provider_cooldowns[(prov, whirl_url)] = now + cd
                    self._mark_cache_dirty()
                return {
                    "ok": True,
                    "action": "provider_isolated",
                    "provider_key": prov,
                    "whirl_url": whirl_url,
                    "cooldown_sec": cd,
                    "global_health": proxy_obj.health_status.value if proxy_obj else "unknown",
                }

            connect_timeout = re.sub(r"[\s\-]+", "_", str(reason or "").strip().lower()) == CONNECT_TIMEOUT_REASON
            if kind == "transport" and proxy_obj is not None and meta is not None:
                self._journal_transport_failure(whirl_url, meta, proxy_obj, now)
            else:
                self._fail_journal.pop(whirl_url, None)  # it also fails for a reason of its own: nothing to take back
            if proxy_obj is not None:
                self._strategy.record_result(proxy_obj, False, float(latency_ms or 5000.0))

            cb = self._get_breaker(whirl_url) if whirl_url and whirl_url not in self._evicted_at else None
            if cb is not None:
                def _trip() -> None:
                    raise RuntimeError(reason or "transport_failure")

                try:
                    cb.call(_trip)
                except (RuntimeError, pybreaker.CircuitBreakerError):
                    pass

                if connect_timeout:
                    pass  # its own, shorter steps: set below, once this failure is counted
                elif str(cb.current_state).lower() == "open" or float(cooldown_sec or 0.0) > 0.0:
                    dur = max(45.0, float(cooldown_sec or 45.0))
                    self._breaker_open_until[whirl_url] = now + dur

            if meta is not None:
                meta["last_failure_at"] = now
                meta["failure_class"] = kind
                self._mark_cache_dirty()
                if kind == "transport" and self._count_transport_failure(whirl_url, meta, now):
                    fails = int(meta["consecutive_failures"])
                    self._forget(whirl_url)
                    while len(self._evicted_at) >= EVICTED_MEMORY_MAX:
                        del self._evicted_at[next(iter(self._evicted_at))]
                    self._evicted_at[whirl_url] = now
                    LOG.warning("proxy %s dropped after %d transport failures in a row", _tag(whirl_url), fails)
                    return {
                        "ok": True,
                        "action": "evicted_consecutive_failures",
                        "whirl_url": whirl_url,
                        "consecutive_failures": fails,
                        "circuit_state": str(cb.current_state) if cb else "unknown",
                        "global_health": "evicted",
                    }

            if connect_timeout and cb is not None:
                fails = max(1, int(_num(meta.get("consecutive_failures")))) if meta is not None else 1
                base = _num(cooldown_sec) or CONNECT_COOLDOWN_BASE_SEC
                dur = min(base * (2 ** min(fails - 1, 10)), max(base, CONNECT_COOLDOWN_MAX_SEC))
                self._breaker_open_until[whirl_url] = max(self._breaker_open_until.get(whirl_url, 0.0), now + dur)

            return {
                "ok": True,
                "action": "recorded_failure",
                "whirl_url": whirl_url,
                "consecutive_failures": int(_num(meta.get("consecutive_failures"))) if meta is not None else 0,
                "circuit_state": str(cb.current_state) if cb else "unknown",
                "global_health": proxy_obj.health_status.value if proxy_obj else "unknown",
            }

    def health(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            self._prune_expired_cooldowns(now)
            stats = self._strategy.get_session_stats()
            open_circuits = sum(1 for u in self._url_to_id if self._is_breaker_open(u, now))
            usable_count = self._usable_count(now)
            return {
                "status": "ok",
                "service": "proxywhirl_gateway",
                "pid": os.getpid(),
                "port": int(os.environ.get("PROXYWHIRL_GATEWAY_PORT", "8029")),
                "pool_size": self._pool.size,
                "healthy_count": self._pool.healthy_count,
                "active_sessions": stats.get("total_sessions", 0),
                "provider_blocked_count": len(self._provider_cooldowns),
                "open_circuits": open_circuits,
                "usable_count": usable_count,
                "tls_quarantine_count": sum(1 for until in self._tls_quarantine.values() if until > now),
                "uptime_sec": round(max(0.0, now - self._started_at), 1),
                "ts": now_cairo_iso(),
            }

    def stats(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            self._prune_expired_cooldowns(now)
            proxies = self._pool.get_all_proxies()
            ranked = sorted(
                proxies,
                key=lambda p: (
                    0 if p.health_status == HealthStatus.HEALTHY else 1,
                    float(p.ema_response_time_ms or p.latency_ms or 999999.0),
                ),
            )
            top = [
                {
                    "url": to_client_url(str(p.url), prefer_socks5h=self._prefer_socks5h.get(str(p.url), True)),
                    "health": p.health_status.value,
                    "ema_ms": round(float(p.ema_response_time_ms), 1) if p.ema_response_time_ms else None,
                    "successes": p.total_successes,
                    "failures": p.total_failures,
                }
                for p in ranked[:15]
            ]
            usable_urls = [
                to_client_url(str(p.url), prefer_socks5h=self._prefer_socks5h.get(str(p.url), True))
                for p in proxies
                if self._is_usable_proxy(p, now, "capriole")
            ]
            return {
                "health": self.health(),
                "session_stats": self._strategy.get_session_stats(),
                "top_proxies": top,
                "usable_urls": usable_urls,
                "provider_cooldowns": [
                    {"provider": k[0], "url": k[1], "remaining_sec": round(v - now, 1)}
                    for k, v in self._provider_cooldowns.items()
                ],
            }


def create_gateway_app(engine: Optional[GatewayEngine] = None) -> FastAPI:
    eng = engine or GatewayEngine(auto_load=True)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        eng.flush_cache()

    app = FastAPI(title="OpenCode ProxyWhirl Gateway", version="1.0.0", lifespan=_lifespan)
    app.state.engine = eng

    @app.get("/health")
    def get_health() -> Dict[str, Any]:
        return eng.health()

    @app.get("/stats")
    def get_stats() -> Dict[str, Any]:
        return eng.stats()

    @app.post("/acquire")
    def post_acquire(req: AcquireRequest) -> Dict[str, Any]:
        return eng.acquire(
            session_key=req.session_key,
            provider_key=req.provider_key,
            exclude_urls=req.exclude_urls,
            prefer_socks5h=req.prefer_socks5h,
            target_url=req.target_url,
        )

    @app.post("/report")
    def post_report(req: ReportRequest) -> Dict[str, Any]:
        return eng.report(
            proxy_url=req.proxy_url,
            session_key=req.session_key,
            provider_key=req.provider_key,
            ok=req.ok,
            reason=req.reason,
            latency_ms=req.latency_ms,
            cooldown_sec=req.cooldown_sec,
            provider_only=req.provider_only,
        )

    @app.post("/network_blip")
    def post_network_blip(req: NetworkBlipRequest) -> Dict[str, Any]:
        return eng.forgive_network_blip(req.window_sec)

    @app.post("/reload")
    def post_reload(req: ReloadRequest) -> Dict[str, Any]:
        if not req.proxies:
            return eng.load_default_sources()
        return eng.reload_proxies(
            req.proxies,
            replace=req.replace,
            default_provider=req.default_provider,
        )

    return app


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, *, timeout_sec: float = 1.5) -> Optional[Dict[str, Any]]:
    try:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=max(0.2, float(timeout_sec))) as resp:
            if resp.status < 200 or resp.status >= 300:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except Exception:
        return None


def sync_proxywhirl_gateway(
    proxies: Iterable[Any],
    *,
    gateway_url: str = "http://127.0.0.1:8029",
    replace: bool = False,
    default_provider: str = "capriole",
    timeout_sec: float = 1.5,
) -> bool:
    items = list(proxies)
    if not items:
        return False
    res = _http_json(
        gateway_url.rstrip("/") + "/reload",
        {"proxies": items, "replace": bool(replace), "default_provider": default_provider},
        timeout_sec=timeout_sec,
    )
    return bool(res and res.get("ok"))


def acquire_from_gateway(
    session_key: str,
    *,
    provider_key: str = "default",
    exclude_urls: Optional[Iterable[str]] = None,
    prefer_socks5h: bool = True,
    gateway_url: str = "http://127.0.0.1:8029",
    timeout_sec: float = 1.5,
) -> Optional[str]:
    res = _http_json(
        gateway_url.rstrip("/") + "/acquire",
        {
            "session_key": session_key or "__default__",
            "provider_key": provider_key or "default",
            "exclude_urls": list(exclude_urls or ()),
            "prefer_socks5h": bool(prefer_socks5h),
        },
        timeout_sec=timeout_sec,
    )
    if res and res.get("ok") and res.get("proxy_url"):
        return str(res["proxy_url"])
    return None


def report_to_gateway(
    proxy_url: str,
    *,
    ok: bool,
    session_key: str = "",
    provider_key: str = "default",
    reason: str = "ok",
    latency_ms: float = 0.0,
    cooldown_sec: float = 0.0,
    provider_only: bool = False,
    gateway_url: str = "http://127.0.0.1:8029",
    timeout_sec: float = 1.0,
) -> bool:
    res = _http_json(
        gateway_url.rstrip("/") + "/report",
        {
            "proxy_url": proxy_url,
            "session_key": session_key,
            "provider_key": provider_key,
            "ok": bool(ok),
            "reason": str(reason),
            "latency_ms": float(latency_ms or 0.0),
            "cooldown_sec": float(cooldown_sec or 0.0),
            "provider_only": bool(provider_only),
        },
        timeout_sec=timeout_sec,
    )
    return bool(res and res.get("ok"))


def _kill_pid(pid: int) -> None:
    if pid <= 0 or pid == os.getpid():
        return
    try:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=5)
    except Exception:
        pass


def _kill_existing_listener(port: int) -> None:
    if PID_FILE.exists():
        try:
            old_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            _kill_pid(old_pid)
        except Exception:
            pass
    try:
        ps = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        for ln in (ps.stdout or "").splitlines():
            s = ln.strip()
            if s.isdigit():
                _kill_pid(int(s))
    except Exception:
        pass
    time.sleep(0.5)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="OpenCode ProxyWhirl Gateway (:8029)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8029)
    parser.add_argument("--replace", action="store_true", help="Terminate any previous gateway instance on this port")
    args = parser.parse_args(argv)

    os.environ["PROXYWHIRL_GATEWAY_PORT"] = str(args.port)
    ensure_headless_stdio(LOG_DIR, "proxywhirl_gateway")

    if args.replace:
        _kill_existing_listener(args.port)

    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    if not claim_cache_writer(DEFAULT_CACHE_FILES[0]):
        LOG.warning("another gateway process writes the cache file; this one only reads it")
    app = create_gateway_app(
        GatewayEngine(auto_load=True, boot_tcp_check=os.environ.get("PROXYWHIRL_BOOT_TCP_CHECK", "").strip() == "1")
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()

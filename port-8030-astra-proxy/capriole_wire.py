"""Standalone async Capriole Guest HTTP/SSE client using :8029 proxy leases cleanly.

Does NOT import capriole_runtime or touch :8025/:8029 code/files.
"""

from __future__ import annotations

import asyncio
import codecs
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import math
import os
import queue
import random
import sys
import threading
import time
import uuid
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from curl_cffi import requests as cffi_requests
import httpx

from auth_registry import AuthContext
import network_state
import turn_status


CAPRIOLE_STREAM_URL = "https://www.capriole.ai/api/ai/chat/stream"
DEFAULT_PROXY_GATEWAY_URL = "http://127.0.0.1:8029"
DEFAULT_IMPERSONATE = "chrome131"
MAX_CONCURRENT_GUEST_REQUESTS = max(
    1, min(int(os.environ.get("CAPRIOLE_MAX_CONCURRENT_GUEST", "12") or "12"), 32)
)


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(float(raw), hi))
    except ValueError:
        return default


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(int(raw), hi))
    except ValueError:
        return default


DEFAULT_CONNECT_TIMEOUT_SEC = _env_float("CAPRIOLE_CONNECT_TIMEOUT_SEC", 10.0, 1.0, 120.0)
# Connect timeouts before any byte, on distinct proxies, before the turn gives up (round 5: tunable per call
# through CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS, 1..20; the attempts cap still applies).
DEFAULT_MAX_PRE_CONNECT_TIMEOUTS = 5
DEFAULT_FIRST_BYTE_TIMEOUT_SEC = _env_float("CAPRIOLE_FIRST_BYTE_TIMEOUT_SEC", 25.0, 1.0, 300.0)
DEFAULT_IDLE_TIMEOUT_SEC = _env_float("CAPRIOLE_IDLE_TIMEOUT_SEC", 120.0, 5.0, 600.0)
DEFAULT_FIRST_TEXT_TIMEOUT_SEC = _env_float("CAPRIOLE_FIRST_TEXT_TIMEOUT_SEC", 180.0, 5.0, 900.0)
DEFAULT_TOTAL_TIMEOUT_SEC = _env_float("CAPRIOLE_TOTAL_TIMEOUT_SEC", 420.0, 10.0, 1800.0)
DEFAULT_STREAM_EXTENSION_SEC = _env_float("CAPRIOLE_STREAM_EXTENSION_SEC", 120.0, 0.0, 600.0)
DEFAULT_ABSOLUTE_TOTAL_CAP_SEC = _env_float(
    "CAPRIOLE_ABSOLUTE_TOTAL_CAP_SEC", 1200.0, DEFAULT_TOTAL_TIMEOUT_SEC, 3600.0
)
# curl_cffi maps a stream read timeout to LOW_SPEED_TIME = connect + read. The worker thread only notices
# cancel_ev when a chunk arrives, so on a silent upstream this value bounds how long a cancelled thread and
# its proxy connection survive (it used to be the 1200s absolute cap).
STREAM_READ_IDLE_GRACE_SEC = 15.0
# DEEP-THINK-BALADI-01: a model that thinks for minutes needs a real share of the turn. After a first_text_timeout with less
# than min(this, half the first-text window) left, another attempt cannot finish: the turn ends at once instead. Turns
# shorter than RETRY_GUARD_MIN_CAP_SEC keep the plain "more than a second left" rule.
RETRY_MIN_THINKING_SEC = 45.0
RETRY_GUARD_MIN_CAP_SEC = 60.0
DEFAULT_MAX_SLOW_ERRORS = _env_int("CAPRIOLE_MAX_SLOW_ERRORS", 2, 1, 5)
MAX_QUEUE_DRAIN_PER_TICK = 200

COOLDOWN_BY_ERROR: Dict[str, float] = {
    "proxy_ip_blocked": 86400.0,
    "proxy_auth_rejected": 86400.0,
    "proxy_guest_quota": 3600.0,
    "proxy_guest_warning": 1800.0,
    "upstream_http_429": 120.0,
    "upstream_service_unavailable": 60.0,
    "transport_error": 180.0,
    "transport_timeout": 120.0,
    "first_byte_timeout": 120.0,
    "stream_idle_timeout": 120.0,
    "first_text_timeout": 120.0,
    "empty_upstream_response": 120.0,
}

LOG = logging.getLogger("capriole_proxy.wire")

_GUEST_SEMAPHORE: Optional[asyncio.Semaphore] = None
_GUEST_SEMAPHORE_LOOP: Optional[asyncio.AbstractEventLoop] = None
_REFRESH_LOCK: Optional[asyncio.Lock] = None
_REFRESH_LOCK_LOOP: Optional[asyncio.AbstractEventLoop] = None
_LAST_REFRESH_AT: float = 0.0
# Proxies the last finished refresh added. Callers that waited on _REFRESH_LOCK get 0 from
# _maybe_refresh_gateway but can still use the pool that refresh filled (PROXY-POOL-RESILIENCE-01).
_LAST_REFRESH_ADDED: int = 0
MIN_REFRESH_INTERVAL_SEC = 20.0
# Round 4: when /acquire reports healthy_count <= this, one refresh starts in the background (on demand,
# no loop). CAPRIOLE_POOL_LOW_WATERMARK overrides it; 0 only reacts to an empty pool.
DEFAULT_POOL_LOW_WATERMARK = 8
# Round 5: the blocking refresh after the third failed attempt runs only when /acquire reported at most this
# many healthy proxies (or no count at all); above it the request moves on to the next proxy at once.
SYNC_REFRESH_MAX_HEALTHY = 2
# Strong references to the background refresh tasks, so they are not garbage-collected mid-run.
_LOW_WATERMARK_TASKS: "set[asyncio.Task[Any]]" = set()
# Round 6 (PROXY-EMPTY-RECOVERY-01). Refreshes in a row that added nothing; reset by the first one that adds a proxy.
# After exactly one, a second attempt may start at once if the scan left candidates untouched
# (_LAST_REFRESH_UNSCANNED > 0); from the second on, MIN_REFRESH_INTERVAL_SEC applies in full (no refresh storm).
_CONSECUTIVE_ZERO_REFRESHES: int = 0
_LAST_REFRESH_UNSCANNED: int = 0
# Refreshes a request is waiting for. They outlive the request: one that runs out of time must not stop a refresh
# half way and free the lock while its probe thread still runs.
_REFRESH_TASKS: "set[asyncio.Task[Any]]" = set()
# Typical length of a refresh, only for the retry_after_sec hint while one is running.
REFRESH_EXPECTED_SEC = 25.0
# :8029 GET /health answers are kept this long; provider_blocked_count is not part of the /acquire answer.
HEALTH_CACHE_TTL_SEC = 12.0
HEALTH_TIMEOUT_SEC = 1.0
# PROXY-CACHE-EVICT-HYBRID-01: a handshake that fails with one of these is reported as tls_cert_error, and :8029
# drops the proxy at the first report. The bare word "certificate" is too broad for that, so it is not listed.
TLS_CERT_ERROR_MARKERS: Tuple[str, ...] = (
    "curl: (60)", "curl_60", "ssl certificate problem", "certificate verify failed", "self signed certificate",
    "self-signed certificate", "unable to get local issuer",
)
# Guest turns that run or wait for a slot right now. A thread (idle pre-warm) reads it, hence the lock.
_ACTIVE_REQUESTS: int = 0
_ACTIVE_REQUESTS_LOCK = threading.Lock()
_PREWARM_REQUESTED = False
# LOCK360. A connect timeout on a working line: base of the 20 -> 40 -> 80 -> 120 s steps of :8029.
CONNECT_TIMEOUT_COOLDOWN_SEC = 20.0
# Outages of the local line one turn waits for; more than that ends it with reason=network_blip.
MAX_BLIP_WAITS = 3
# curl could not reach the proxy at all (resolve, connect). With the network adapter off this fails at once instead of
# timing out, so it raises the same suspicion as a connect timeout; its own report and cooldown do not change.
CONNECT_FAILED_MARKERS: Tuple[str, ...] = ("curl: (5)", "curl: (6)", "curl: (7)")
# Elastic reserve (CAPRIOLE_ELASTIC_RESERVE_ENABLED=1): with two or more turns at once the background refill starts
# at this share of proxy_refresher.elastic_target(). After refills that found nothing while at least
# ELASTIC_CALM_USABLE proxies are left, the next one waits 60 s, then 120 s.
ELASTIC_MARK_RATIO = 0.8
ELASTIC_CALM_USABLE = 8
ELASTIC_CALM_STEPS_SEC: Tuple[float, ...] = (60.0, 120.0)
_ELASTIC_ZERO_STREAK: int = 0
_ELASTIC_CALM_UNTIL: float = 0.0


def _get_semaphore() -> asyncio.Semaphore:
    global _GUEST_SEMAPHORE, _GUEST_SEMAPHORE_LOOP
    loop = asyncio.get_running_loop()
    if _GUEST_SEMAPHORE is None or _GUEST_SEMAPHORE_LOOP is not loop:
        _GUEST_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_GUEST_REQUESTS)
        _GUEST_SEMAPHORE_LOOP = loop
    return _GUEST_SEMAPHORE


@asynccontextmanager
async def _guest_slot() -> AsyncIterator[None]:
    """One turn: counted in _ACTIVE_REQUESTS from the moment it queues, then a slot of the semaphore."""
    global _ACTIVE_REQUESTS
    with _ACTIVE_REQUESTS_LOCK:
        _ACTIVE_REQUESTS += 1
        active = _ACTIVE_REQUESTS
    _note_workers(active)
    try:
        async with _get_semaphore():
            yield
    finally:
        with _ACTIVE_REQUESTS_LOCK:
            _ACTIVE_REQUESTS -= 1


def _elastic_enabled() -> bool:
    return os.environ.get("CAPRIOLE_ELASTIC_RESERVE_ENABLED", "0").strip() == "1"


def _note_workers(active: int) -> None:
    """Tell proxy_refresher how many turns run at once; it remembers the peak for ten minutes."""
    if not _elastic_enabled():
        return
    try:
        import proxy_refresher

        proxy_refresher.note_workers(min(active, MAX_CONCURRENT_GUEST_REQUESTS))
    except Exception as exc:  # never fail a turn over the size of the reserve
        LOG.debug("note_workers failed: %s", type(exc).__name__)


def _is_capriole_busy() -> bool:
    """True while a turn is active or a pool refresh runs (a low-watermark refill outlives its request)."""
    with _ACTIVE_REQUESTS_LOCK:
        if _ACTIVE_REQUESTS > 0:
            return True
    lock = _REFRESH_LOCK
    return lock is not None and lock.locked()


def start_idle_prewarm_once(gateway_url: str = DEFAULT_PROXY_GATEWAY_URL) -> bool:
    """Start the idle pre-warm timer of proxy_refresher, once per process and only with CAPRIOLE_PREWARM_ENABLED=1.

    The first live turn calls it; run_8030.pyw may call it at startup. True when the timer runs.
    """
    global _PREWARM_REQUESTED
    if os.environ.get("CAPRIOLE_PREWARM_ENABLED", "0").strip() != "1" or _PREWARM_REQUESTED:
        return False
    _PREWARM_REQUESTED = True
    import proxy_refresher

    return bool(proxy_refresher.start_idle_prewarm_if_enabled(is_busy_fn=_is_capriole_busy, gateway_url=gateway_url))


def _get_refresh_lock() -> asyncio.Lock:
    global _REFRESH_LOCK, _REFRESH_LOCK_LOOP
    loop = asyncio.get_running_loop()
    if _REFRESH_LOCK is None or _REFRESH_LOCK_LOOP is not loop:
        _REFRESH_LOCK = asyncio.Lock()
        _REFRESH_LOCK_LOOP = loop
    return _REFRESH_LOCK


async def _maybe_refresh_gateway(
    gateway_url: str,
    refresh_fn: Optional[Callable[[str], int]],
    *,
    force: bool = False,
) -> int:
    """Single-flight auto-refresh of :8029 proxy pool when empty.

    Returns the proxies added by this call; callers that waited for another refresh get 0
    (see _recent_refresh_added for what that refresh added).
    """
    global _LAST_REFRESH_AT, _LAST_REFRESH_ADDED, _CONSECUTIVE_ZERO_REFRESHES, _LAST_REFRESH_UNSCANNED
    async with _get_refresh_lock():
        if network_state.is_blip_active():
            return 0  # every candidate would look dead; the interval does not start either
        now = time.monotonic()
        if not force and _refresh_cooldown_left() > 0.0 and not _fast_retry_allowed():
            return 0
        _LAST_REFRESH_AT = now
        if refresh_fn is None:
            from proxy_refresher import refresh_gateway_proxies

            fn = refresh_gateway_proxies
        else:
            fn = refresh_fn
        added = 0
        scans_before = _scan_report()[0]
        try:
            added = max(0, int(await asyncio.to_thread(fn, gateway_url) or 0))
        except Exception as exc:
            LOG.warning("gateway auto-refresh raised: %s", exc)
        finally:
            # Still inside _REFRESH_LOCK; a failed or cancelled refresh records 0.
            _LAST_REFRESH_AT = time.monotonic()
            _LAST_REFRESH_ADDED = added
            _CONSECUTIVE_ZERO_REFRESHES = 0 if added > 0 else _CONSECUTIVE_ZERO_REFRESHES + 1
            scans, unscanned = _scan_report()
            # Only what this very refresh reported counts, not a leftover of an older one.
            _LAST_REFRESH_UNSCANNED = unscanned if added == 0 and scans != scans_before else 0
        return added


def _scan_report() -> Tuple[int, int]:
    """proxy_refresher.scan_report(), or (0, 0) while that module is not loaded."""
    fn = getattr(sys.modules.get("proxy_refresher"), "scan_report", None)
    return fn() if callable(fn) else (0, 0)


def _refresh_cooldown_left() -> float:
    """Seconds until MIN_REFRESH_INTERVAL_SEC has passed since the last refresh; 0 when a new one may start."""
    if _LAST_REFRESH_AT <= 0.0:
        return 0.0
    return max(0.0, MIN_REFRESH_INTERVAL_SEC - (time.monotonic() - _LAST_REFRESH_AT))


def _fast_retry_allowed() -> bool:
    """True after one refresh with no result that left candidates unscanned: the next may skip the cooldown."""
    return _CONSECUTIVE_ZERO_REFRESHES == 1 and _LAST_REFRESH_UNSCANNED > 0


def _refresh_running() -> bool:
    return _REFRESH_LOCK is not None and _REFRESH_LOCK_LOOP is asyncio.get_running_loop() and _REFRESH_LOCK.locked()


async def _refresh_within(
    gateway_url: str, refresh_fn: Optional[Callable[[str], int]], wait_sec: float
) -> Optional[int]:
    """_maybe_refresh_gateway, waited for at most `wait_sec` (lock queue included); None when time ran out.

    The refresh itself goes on in the background then, and the next request finds its result.
    """
    loop = asyncio.get_running_loop()
    # A refresh that runs or is queued already serves this request too: wait for it instead of forcing another.
    queued = _refresh_running() or any(
        not t.done() and t.get_loop() is loop for t in (*_REFRESH_TASKS, *_LOW_WATERMARK_TASKS)
    )
    task = loop.create_task(
        _maybe_refresh_gateway(gateway_url, refresh_fn, force=refresh_fn is not None and not queued),
        name="capriole-pool-refresh",
    )
    _REFRESH_TASKS.add(task)
    task.add_done_callback(_on_refresh_done)
    done, _pending = await asyncio.wait({task}, timeout=max(0.0, wait_sec))
    return task.result() if done else None


async def _recover_pool(gateway_url: str, refresh_fn: Optional[Callable[[str], int]], deadline: float) -> int:
    """After a 503 from /acquire: proxies that became available before `deadline` (monotonic), else 0.

    Counts this call's refresh or one it waited for. After an empty first refresh that left candidates unscanned
    there is one quick second attempt. The last second of the turn is kept for the /acquire that follows.
    """
    for _ in range(2):
        added = await _refresh_within(gateway_url, refresh_fn, deadline - time.monotonic() - 1.0)
        if added is None:
            return 0
        got = added or _recent_refresh_added()
        if got > 0 or not _fast_retry_allowed():
            return got
    return 0


def _pool_retry_hint() -> Tuple[str, int]:
    """(reason, retry_after_sec) for a 503 caused by an empty pool."""
    cooldown = _refresh_cooldown_left()
    if _refresh_running():
        return "pool_refreshing", max(3, math.ceil(REFRESH_EXPECTED_SEC - (time.monotonic() - _LAST_REFRESH_AT)))
    if _fast_retry_allowed() or cooldown <= 0.0:
        return "pool_refreshing", 2  # the next request may start a refresh at once
    if _LAST_REFRESH_ADDED > 0:
        return "pool_refreshing", max(1, math.ceil(cooldown))
    return "pool_exhausted", max(1, math.ceil(cooldown))


def tag_error_message(message: str, reason: str, retry_after_sec: float) -> str:
    """`<message> reason=<reason> retry_after_sec=<int>`.

    CustomLLMError carries no headers, so clients read the hint from the text (litellm8030-retry-guard).
    """
    return f"{str(message).rstrip()} reason={reason} retry_after_sec={max(1, math.ceil(retry_after_sec))}"


def _tag_pool_error(err: "WireError") -> "WireError":
    reason, retry_after = _pool_retry_hint()
    return WireError(err.status_code, err.error_type, tag_error_message(err.message, reason, retry_after), err.retryable)


def _recent_refresh_added() -> int:
    """Proxies added by a refresh that finished within MIN_REFRESH_INTERVAL_SEC, else 0."""
    if _LAST_REFRESH_ADDED > 0 and _LAST_REFRESH_AT > 0.0 and (time.monotonic() - _LAST_REFRESH_AT) < MIN_REFRESH_INTERVAL_SEC:
        return _LAST_REFRESH_ADDED
    return 0


def _pool_low_watermark() -> int:
    raw = os.environ.get("CAPRIOLE_POOL_LOW_WATERMARK", "").strip()
    try:
        return max(0, min(int(raw), 100)) if raw else DEFAULT_POOL_LOW_WATERMARK
    except ValueError:
        return DEFAULT_POOL_LOW_WATERMARK


def _on_refresh_done(task: "asyncio.Task[Any]") -> None:
    _REFRESH_TASKS.discard(task)
    if not task.cancelled() and task.exception() is not None:
        LOG.warning("pool refresh raised: %s", type(task.exception()).__name__)


def _known_healthy_count(gw: Any) -> Optional[int]:
    """healthy_count from the last /acquire; None when unknown (test fakes, older gateways)."""
    healthy = getattr(gw, "last_healthy_count", None)
    return healthy if isinstance(healthy, int) and not isinstance(healthy, bool) else None


def _known_usable_count(gw: Any) -> Optional[int]:
    """usable_count from the last /acquire; None when unknown (test fakes, a :8029 that does not send it)."""
    usable = getattr(gw, "last_usable_count", None)
    return usable if isinstance(usable, int) and not isinstance(usable, bool) else None


async def _effective_healthy(gw: Any, healthy: int) -> int:
    """Usable proxies left in :8029 (excluding provider cooldowns and open circuits); `healthy` itself when unknown."""
    usable_fn = getattr(gw, "effective_usable_count", None)
    if callable(usable_fn):
        try:
            return max(0, int(await usable_fn(healthy)))
        except Exception as exc:
            LOG.debug("effective_usable_count unavailable: %s", type(exc).__name__)
            return healthy
    blocked_fn = getattr(gw, "provider_blocked_count", None)
    if not callable(blocked_fn):
        return healthy
    try:
        return max(0, healthy - int(await blocked_fn()))
    except Exception as exc:
        LOG.debug("provider_blocked_count unavailable: %s", type(exc).__name__)
        return healthy


def _refill_mark() -> int:
    """The low watermark; with two or more turns at once (now or in the last ten minutes) 80% of the elastic target."""
    mark = _pool_low_watermark()
    if mark <= 0 or not _elastic_enabled():
        return mark
    import proxy_refresher

    workers = proxy_refresher.recent_workers()
    if workers < 2:
        return mark
    return max(mark, math.ceil(ELASTIC_MARK_RATIO * proxy_refresher.elastic_target(workers)))


def _note_refill_result(usable: int, added: int) -> None:
    global _ELASTIC_ZERO_STREAK, _ELASTIC_CALM_UNTIL
    if added > 0 or usable < ELASTIC_CALM_USABLE:
        _ELASTIC_ZERO_STREAK, _ELASTIC_CALM_UNTIL = 0, 0.0
        return
    wait = ELASTIC_CALM_STEPS_SEC[min(_ELASTIC_ZERO_STREAK, len(ELASTIC_CALM_STEPS_SEC) - 1)]
    _ELASTIC_ZERO_STREAK += 1
    _ELASTIC_CALM_UNTIL = time.monotonic() + wait


def _on_low_watermark_done(task: "asyncio.Task[Any]") -> None:
    _LOW_WATERMARK_TASKS.discard(task)
    if not task.cancelled() and task.exception() is not None:
        LOG.warning("low-watermark refresh raised: %s", type(task.exception()).__name__)


def _maybe_schedule_low_watermark_refresh(
    gw: Any, refresh_fn: Optional[Callable[[str], int]]
) -> Optional["asyncio.Task[Any]"]:
    """Start one background refresh when the usable part of the pool is at or below the low watermark.

    Usable = usable_count from the last /acquire. An older :8029 does not send it: then usable_count from GET /health
    (or healthy_count minus provider_blocked_count minus open_circuits). /health is only asked when healthy_count alone
    is above the mark and the cached answer is stale, and only in the background task. Never awaited by the request.
    """
    usable_now = _known_usable_count(gw)
    healthy = _known_healthy_count(gw)
    if healthy is None:
        healthy = usable_now
    if healthy is None or network_state.is_blip_active():
        return None
    loop = asyncio.get_running_loop()
    if any(not t.done() and t.get_loop() is loop for t in _LOW_WATERMARK_TASKS):
        return None
    if _refresh_running() or (_refresh_cooldown_left() > 0.0 and not _fast_retry_allowed()):
        return None
    mark = _refill_mark()
    if usable_now is not None:
        if usable_now > mark:
            return None
        if _elastic_enabled() and usable_now >= ELASTIC_CALM_USABLE and time.monotonic() < _ELASTIC_CALM_UNTIL:
            return None
    elif healthy > mark:
        usable_fn = getattr(gw, "effective_usable_count", None)
        blocked_fn = getattr(gw, "provider_blocked_count", None)
        if not callable(usable_fn) and not callable(blocked_fn):
            return None
        cached_usable = (
            gw.cached_effective_usable(healthy)
            if callable(getattr(gw, "cached_effective_usable", None))
            else None
        )
        if cached_usable is None:
            cached_blk = gw.cached_provider_blocked() if callable(getattr(gw, "cached_provider_blocked", None)) else None
            if cached_blk is not None:
                cached_usable = max(0, healthy - cached_blk)
        if cached_usable is not None and cached_usable > mark:
            return None

    async def _check_then_refresh() -> int:
        if usable_now is not None:
            usable = usable_now
        else:
            usable = healthy if healthy <= mark else await _effective_healthy(gw, healthy)
        if usable > mark:
            return 0
        LOG.warning("[PROXY_POOL] pool low watermark: usable=%d (healthy=%d) <= %d; background refresh started", usable, healthy, mark)
        before = _LAST_REFRESH_AT
        added = await _maybe_refresh_gateway(gw.base_url, refresh_fn)
        if _LAST_REFRESH_AT != before:  # it really ran, not just met the interval or an outage
            _note_refill_result(usable, added)
        return added

    task = loop.create_task(_check_then_refresh(), name="capriole-pool-low-watermark")
    _LOW_WATERMARK_TASKS.add(task)
    task.add_done_callback(_on_low_watermark_done)
    return task


@dataclass
class WireError(Exception):
    """Structured wire-level error carrying HTTP status semantics before first byte."""

    status_code: int
    error_type: str
    message: str
    retryable: bool = False

    def __str__(self) -> str:
        return f"[{self.error_type}] HTTP {self.status_code}: {self.message}"


class ProxyGatewayClient:
    """Thin async HTTP client consuming :8029 (/acquire & /report) without modifying it."""

    def __init__(self, base_url: str = DEFAULT_PROXY_GATEWAY_URL) -> None:
        self.base_url = base_url.rstrip("/")
        # healthy_count from the last /acquire answer (None when it carried none); no extra request.
        self.last_healthy_count: Optional[int] = None
        self.last_usable_count: Optional[int] = None  # usable_count from the same answer
        self._blocked_cache: Optional[Tuple[float, int]] = None  # (valid until, monotonic; provider_blocked_count)
        self._open_circuits_cached: int = 0
        self._usable_cached: Optional[int] = None

    def cached_provider_blocked(self) -> Optional[int]:
        """provider_blocked_count from the last /health answer; None once HEALTH_CACHE_TTL_SEC has passed."""
        if self._blocked_cache is None or time.monotonic() >= self._blocked_cache[0]:
            return None
        return self._blocked_cache[1]

    def cached_effective_usable(self, healthy: int) -> Optional[int]:
        """Usable proxy estimate from the cached /health answer; None when stale."""
        if self.cached_provider_blocked() is None:
            return None
        if self._usable_cached is not None:
            return self._usable_cached  # may exceed `healthy`: never-tried and degraded proxies are usable too
        return max(0, healthy - self._blocked_cache[1] - self._open_circuits_cached)

    async def _refresh_health_cache(self) -> Tuple[int, int, Optional[int]]:
        """Read provider_blocked_count, open_circuits, and optional usable_count from GET /health (cached)."""
        if self._blocked_cache is not None and time.monotonic() < self._blocked_cache[0]:
            return self._blocked_cache[1], self._open_circuits_cached, self._usable_cached
        blocked = 0
        open_circuits = 0
        usable: Optional[int] = None
        try:
            async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT_SEC) as client:
                resp = await client.get(f"{self.base_url}/health")
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, dict):
                    blocked = max(0, int(payload.get("provider_blocked_count") or 0))
                    open_circuits = max(0, int(payload.get("open_circuits") or 0))
                    raw_usable = payload.get("usable_count")
                    if isinstance(raw_usable, (int, float)) and not isinstance(raw_usable, bool):
                        usable = max(0, int(raw_usable))
        except Exception as exc:
            LOG.debug(":8029 /health unavailable: %s", type(exc).__name__)
        self._blocked_cache = (time.monotonic() + HEALTH_CACHE_TTL_SEC, blocked)
        self._open_circuits_cached = open_circuits
        self._usable_cached = usable
        return blocked, open_circuits, usable

    async def provider_blocked_count(self) -> int:
        """Proxies :8029 holds back for a provider cooldown, from GET /health (cached)."""
        blocked, _open_circuits, _usable = await self._refresh_health_cache()
        return blocked

    async def effective_usable_count(self, healthy: int) -> int:
        """Usable proxies from GET /health (`usable_count` if provided, else `healthy - blocked - open_circuits`)."""
        blocked, open_circuits, usable = await self._refresh_health_cache()
        if usable is not None:
            return usable
        return max(0, healthy - blocked - open_circuits)

    async def acquire(
        self,
        *,
        session_key: str,
        provider_key: str = "capriole",
        exclude_urls: Optional[List[str]] = None,
        prefer_socks5h: bool = True,
        target_url: str = CAPRIOLE_STREAM_URL,
        timeout_sec: float = 2.0,
    ) -> str:
        payload = {
            "session_key": session_key,
            "provider_key": provider_key,
            "exclude_urls": list(exclude_urls or ()),
            "prefer_socks5h": bool(prefer_socks5h),
            "target_url": target_url,
        }
        self.last_healthy_count = self.last_usable_count = None
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                resp = await client.post(f"{self.base_url}/acquire", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise WireError(503, "proxy_gateway_unavailable", f":8029 /acquire failed: {exc}", retryable=True) from exc

        hc = data.get("healthy_count") if isinstance(data, dict) else None
        if isinstance(hc, (int, float)) and not isinstance(hc, bool):
            self.last_healthy_count = max(0, int(hc))
        uc = data.get("usable_count") if isinstance(data, dict) else None
        if isinstance(uc, (int, float)) and not isinstance(uc, bool):
            self.last_usable_count = max(0, int(uc))

        proxy_url = str(data.get("proxy_url") or "").strip()
        if not data.get("ok") or not proxy_url:
            reason = str(data.get("error") or data.get("detail") or "no healthy proxy available")
            raise WireError(503, "no_healthy_proxy", f":8029 returned no proxy: {reason}", retryable=True)
        return proxy_url

    async def report(
        self,
        *,
        proxy_url: str,
        session_key: str,
        ok: bool,
        reason: str,
        latency_ms: float = 0.0,
        cooldown_sec: float = 0.0,
        provider_only: bool = False,
        provider_key: str = "capriole",
        timeout_sec: float = 1.5,
    ) -> None:
        payload = {
            "proxy_url": proxy_url,
            "session_key": session_key,
            "provider_key": provider_key,
            "ok": bool(ok),
            "reason": str(reason or ("ok" if ok else "error"))[:240],
            "latency_ms": float(latency_ms or 0.0),
            "cooldown_sec": float(cooldown_sec or 0.0),
            "provider_only": bool(provider_only),
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                await client.post(f"{self.base_url}/report", json=payload)
        except Exception:
            # Never hide primary outcome behind a telemetry report failure
            pass

    async def report_network_blip(self, window_sec: float = 60.0, timeout_sec: float = 1.5) -> None:
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                resp = await client.post(f"{self.base_url}/network_blip", json={"window_sec": float(window_sec)})
                resp.raise_for_status()
        except Exception as exc:
            LOG.warning("[NETWORK_BLIP] :8029 /network_blip failed: %s", type(exc).__name__)


async def _tell_gateway_about_blip(gw: Any) -> None:
    """Ask :8029 to take back the transport penalties of the last minute. An older gateway just answers 404."""
    fn = getattr(gw, "report_network_blip", None)
    if callable(fn):
        await fn()


async def _wait_out_network_blip(gw: Any, *, attempt: int, max_attempts: int, time_left_sec: float) -> bool:
    """The local line is down: clear the proxies of blame, then wait. True once the line is back."""
    wait = max(0.0, min(network_state.MAX_WAIT_SEC, time_left_sec))
    t0 = time.monotonic()
    LOG.warning("[NETWORK_BLIP] ts=%s local line down; proxies not blamed, waiting up to %.0fs", time.strftime("%H:%M:%S"), wait)
    turn_status.update("network_blip", "network_blip", attempt=attempt, max_attempts=max_attempts, wait_sec=wait)
    await _tell_gateway_about_blip(gw)
    back = await network_state.wait_until_back(wait)
    if back:
        await _tell_gateway_about_blip(gw)  # other turns may have reported timeouts meanwhile
        turn_status.update("switching", "network_back", attempt=attempt, max_attempts=max_attempts)
    LOG.warning("[NETWORK_BLIP] ts=%s %s after %.1fs", time.strftime("%H:%M:%S"), "line is back" if back else "still down", time.monotonic() - t0)
    return back


def _network_blip_error() -> "WireError":
    return WireError(
        503, "network_blip",
        tag_error_message("The local network is not answering; no proxy was blamed", "network_blip", network_state.RETRY_AFTER_SEC),
        retryable=True,
    )


def _classify_upstream_error(status_code: Optional[int], code: str, message: str) -> WireError:
    """Map upstream HTTP/SSE errors cleanly to non-deceptive HTTP statuses."""
    combined = f"{code} {message}".lower()
    if "guest_warning" in combined or "suspicious" in combined or "second violation" in combined:
        return WireError(503, "proxy_guest_warning", message or "Guest warning triggered on proxy IP", retryable=True)
    if "ip_blocked" in combined or "ip address has been blocked" in combined:
        return WireError(503, "proxy_ip_blocked", message or "Proxy IP blocked by upstream", retryable=True)
    if "free_messages" in combined or "guest_registration_required" in combined:
        return WireError(503, "proxy_guest_quota", message or "Guest message quota reached on proxy IP", retryable=True)
    if "breaks our usage policy" in combined or "provider_blocked" in combined or "content_policy" in combined or "content_blocked" in combined:
        return WireError(400, "content_policy_blocked", message or "Blocked by provider usage policy", retryable=False)
    if "requires a premium account" in combined or "chat_quota_exceeded" in combined or status_code == 402:
        return WireError(400, "model_locked", message or "Model requires premium account", retryable=False)
    if status_code in (401, 403):
        return WireError(503, "proxy_auth_rejected", message[:220] or f"HTTP {status_code} rejected proxy/session", retryable=True)
    if (
        "service_unavailable" in combined
        or "temporarily unavailable" in combined
        or "overloaded" in combined
        or "too many requests" in combined
        or "rate_limit" in combined
        or "try again later" in combined
    ):
        return WireError(503, "upstream_service_unavailable", message[:220] or "Upstream temporarily unavailable", retryable=True)
    if status_code in (429, 502, 503, 504):
        return WireError(503, f"upstream_http_{status_code}", message[:200], retryable=True)
    return WireError(502, code or "upstream_error", message[:240] or "Upstream failed", retryable=False)


def _sync_stream_once(
    *,
    stream_url: str,
    proxy_url: Optional[str],
    headers: Dict[str, str],
    cookies: Dict[str, str],
    model_key: str,
    message: str,
    history: List[Dict[str, str]],
    impersonate: str,
    connect_timeout_sec: float,
    read_timeout_sec: float,
    tls_verify: bool,
    out_q: queue.Queue,
    cancel_ev: threading.Event,
) -> None:
    """Execute one blocking curl_cffi SSE request pushing parsed chunks onto out_q."""
    payload = {
        "attachment_ids": [],
        "auto_title": False,
        "chat_surface": "ai_page",
        "compare_id": None,
        "comparing": False,
        "edit_message_id": None,
        "history": history,
        "local_only": True,
        "message": message,
        "mentions": [],
        "model_key": model_key,
        "no_storage": True,
        "project_id": None,
        "retry": False,
        "stream": True,
        "time_zone": "UTC",
        "thread_id": str(uuid.uuid4()),
    }
    is_local = stream_url.startswith(("http://127.0.0.1:", "http://localhost:"))
    sess_proxy = None if (is_local or not proxy_url or proxy_url.startswith("test://")) else proxy_url
    verify_flag = False if is_local else bool(tls_verify)

    try:
        with cffi_requests.Session(proxy=sess_proxy, impersonate=impersonate) as sess:
            sess.verify = verify_flag
            resp = sess.post(
                stream_url,
                headers=headers,
                cookies=cookies or None,
                data=json.dumps(payload, ensure_ascii=False),
                stream=True,
                timeout=(connect_timeout_sec, read_timeout_sec),
            )
            try:
                if resp.status_code != 200:
                    body = b"".join(resp.iter_content()).decode("utf-8", "replace")[:400]
                    out_q.put(("http_error", (resp.status_code, body)))
                    return

                out_q.put(("http_200", None))
                dec = codecs.getincrementaldecoder("utf-8")("replace")
                buf = ""
                for raw_chunk in resp.iter_content(chunk_size=None):
                    if cancel_ev.is_set():
                        break
                    if not raw_chunk:
                        continue
                    buf += dec.decode(raw_chunk, final=False)
                    while "\n" in buf:
                        line_raw, buf = buf.split("\n", 1)
                        line = line_raw.rstrip("\r")
                        if not line:
                            continue
                        if line.startswith(":"):
                            out_q.put(("signal", None))
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            out_q.put(("done", None))
                            return
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(ev, dict):
                            if ev:
                                out_q.put(("signal", None))
                            continue
                        typ = str(ev.get("type") or "")
                        if typ == "text":
                            piece = str(ev.get("content") or ev.get("text") or "")
                            out_q.put(("text", piece) if piece else ("signal", None))
                        elif typ == "error":
                            out_q.put(("sse_error", (str(ev.get("code") or ""), str(ev.get("message") or ev.get("detail") or ""))))
                            return
                        elif typ in ("end", "done"):
                            out_q.put(("done", None))
                            return
                        elif ev:
                            # STREAM-300S-01 Fix 1: status / thread_title / reasoning / thinking (any live JSON frame)
                            # proves the transport is alive while the model thinks. Liveness only: it is never text,
                            # and first_text_timeout / effective_deadline / abs_deadline do not move with it.
                            out_q.put(("signal", None))
                tail = dec.decode(b"", final=True)
                if tail.strip().startswith("data:"):
                    data_str = tail.strip()[5:].strip()
                    if data_str == "[DONE]":
                        out_q.put(("done", None))
                        return
                out_q.put(("eof", None))
            finally:
                # Always end the transfer: leaving the session with one still running kept the thread (and the proxy
                # connection) alive. What was put on out_q is already with the caller, so waiting here delays nobody.
                try:
                    resp.close()
                except Exception as exc:
                    LOG.debug("stream close failed: %s", type(exc).__name__)
    except Exception as exc:
        out_q.put(("exc", exc))


PARTIAL_SAVE_MIN_CHARS = 250


def _has_unclosed_tool_envelope(text: str) -> bool:
    if text.count("<<TOOL_") > text.count("<<END_"):
        return True
    tc_idx = text.rfind("```tool_call")
    if tc_idx != -1:
        after = text[tc_idx + len("```tool_call"):]
        if "```" not in after:
            return True
    return False


# Mid-stream cutoffs whose already-received text is worth keeping (2026-12-21: transport_* added —
# a connection drop after text arrived is the same situation as an idle stall).
PARTIAL_SAVE_ERROR_TYPES = (
    "upstream_timeout",
    "stream_idle_timeout",
    "truncated_upstream_response",
    "transport_timeout",
    "transport_error",
)
PARTIAL_CUTOFF_MARKER = "PARTIAL_STREAM_CUTOFF"


def _partial_cutoff_reply(text: str, error_type: str) -> Optional[str]:
    """Return the saved partial reply (with the resume marker task-loop looks for), or None if not eligible."""
    if error_type not in PARTIAL_SAVE_ERROR_TYPES:
        return None
    if len(text.strip()) < PARTIAL_SAVE_MIN_CHARS or _has_unclosed_tool_envelope(text):
        return None
    return (
        f"{text.rstrip()}\n\n"
        f"[⚠️ {PARTIAL_CUTOFF_MARKER}: {error_type} — "
        f"تم حفظ {len(text)} حرف من الرد قبل الانقطاع. كمّل من آخر جملة فقط بدون إعادة ما سبق.]"
    )


async def call_capriole_guest_text(
    *,
    model_key: str,
    message: str,
    history: List[Dict[str, str]],
    auth_ctx: AuthContext,
    gateway: Optional[ProxyGatewayClient] = None,
    stream_url: str = CAPRIOLE_STREAM_URL,
    impersonate: str = DEFAULT_IMPERSONATE,
    connect_timeout_sec: Optional[float] = None,
    first_byte_timeout_sec: Optional[float] = None,
    idle_timeout_sec: Optional[float] = None,
    first_text_timeout_sec: Optional[float] = None,
    total_timeout_sec: Optional[float] = None,
    stream_extension_sec: Optional[float] = None,
    absolute_total_cap_sec: Optional[float] = None,
    max_slow_errors: Optional[int] = None,
    max_proxy_attempts: int = 10,
    tls_verify: bool = True,
    refresh_fn: Optional[Callable[[str], int]] = None,
    enable_auto_refresh: bool = True,
) -> str:
    """Execute one complete Capriole Guest turn cleanly with strict :8029 lease lifecycle.

    - Bounded by asyncio.Semaphore(MAX_CONCURRENT_GUEST_REQUESTS, default 12) for :8029 bursts.
    - TIME-01: 120s idle timeout, 180s first-text timeout, 420s base total timeout extending by
      120s on non-empty text chunks up to 1200s absolute cap (monotonic clock). Pings and live JSON
      frames without text (status/thread_title/reasoning) refresh the idle timer only.
    - RETRY-01: slows/timeouts before any text cap at CAPRIOLE_MAX_SLOW_ERRORS (default 2 = 1 retry).
    - After a first_text_timeout there is no second attempt unless enough of the turn is left for one.
    - Guarantees POST /report inside finally: even upon asyncio.CancelledError.
    - Never returns empty text as success (raises 502 WireError).
    """
    # Module DEFAULT_* constants enforce production startup safety floors (5s/10s), while
    # per-call env/arg parsing permits >= 0.05s for fast deterministic offline pytest runs.
    conn_to = _env_float("CAPRIOLE_CONNECT_TIMEOUT_SEC", DEFAULT_CONNECT_TIMEOUT_SEC, 0.05, 120.0) if connect_timeout_sec is None else float(connect_timeout_sec)
    fb_to = _env_float("CAPRIOLE_FIRST_BYTE_TIMEOUT_SEC", DEFAULT_FIRST_BYTE_TIMEOUT_SEC, 0.05, 300.0) if first_byte_timeout_sec is None else float(first_byte_timeout_sec)
    idle_to = _env_float("CAPRIOLE_IDLE_TIMEOUT_SEC", DEFAULT_IDLE_TIMEOUT_SEC, 0.05, 600.0) if idle_timeout_sec is None else float(idle_timeout_sec)
    ft_to = _env_float("CAPRIOLE_FIRST_TEXT_TIMEOUT_SEC", DEFAULT_FIRST_TEXT_TIMEOUT_SEC, 0.05, 900.0) if first_text_timeout_sec is None else float(first_text_timeout_sec)
    base_total = _env_float("CAPRIOLE_TOTAL_TIMEOUT_SEC", DEFAULT_TOTAL_TIMEOUT_SEC, 0.05, 1800.0) if total_timeout_sec is None else float(total_timeout_sec)
    ext_win = _env_float("CAPRIOLE_STREAM_EXTENSION_SEC", DEFAULT_STREAM_EXTENSION_SEC, 0.0, 600.0) if stream_extension_sec is None else max(0.0, float(stream_extension_sec))
    if absolute_total_cap_sec is not None:
        abs_cap = max(base_total, float(absolute_total_cap_sec))
    elif total_timeout_sec is None:
        abs_cap = max(base_total, _env_float("CAPRIOLE_ABSOLUTE_TOTAL_CAP_SEC", DEFAULT_ABSOLUTE_TOTAL_CAP_SEC, base_total, 3600.0))
    else:
        abs_cap = base_total
    slow_cap = _env_int("CAPRIOLE_MAX_SLOW_ERRORS", DEFAULT_MAX_SLOW_ERRORS, 1, 5) if max_slow_errors is None else max(1, min(int(max_slow_errors), 5))

    gw = gateway or ProxyGatewayClient()
    excluded: List[str] = []
    last_err: Optional[WireError] = None
    env_attempts = os.environ.get("CAPRIOLE_MAX_PROXY_ATTEMPTS", "").strip()
    raw_attempts = int(env_attempts) if env_attempts and int(max_proxy_attempts) == 10 else int(max_proxy_attempts)
    attempts = max(1, min(raw_attempts, 20))
    slow_or_empty_errors = 0
    pre_connect_timeouts = 0
    pre_connect_cap = _env_int("CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS", DEFAULT_MAX_PRE_CONNECT_TIMEOUTS, 1, 20)
    suspicious_errors = 0
    refreshed_once = False

    if not stream_url.startswith(("http://127.0.0.1:", "http://localhost:")):
        try:
            start_idle_prewarm_once(getattr(gw, "base_url", DEFAULT_PROXY_GATEWAY_URL))
        except Exception as exc:  # never fail a request over the background pre-warm
            LOG.warning("idle pre-warm did not start: %s", type(exc).__name__)

    blip_on = network_state.enabled()
    blip_waits = 0
    failed_connects = 0  # proxies in a row, up to now, that could not be connected to
    failed_connect_timeouts = 0  # how many of those were timeouts, which count towards pre_connect_cap

    async with _guest_slot():
        overall_start = time.monotonic()

        async def _line_came_back() -> bool:
            """Wait for the local line, at most MAX_BLIP_WAITS times per turn."""
            nonlocal blip_waits
            if blip_waits >= MAX_BLIP_WAITS:
                return False
            blip_waits += 1
            left = abs_cap - (time.monotonic() - overall_start) - 5.0
            return await _wait_out_network_blip(gw, attempt=attempt_idx + 1, max_attempts=attempts, time_left_sec=left)

        attempt_idx = -1
        while attempt_idx + 1 < attempts:
            attempt_idx += 1
            overall_remaining = abs_cap - (time.monotonic() - overall_start)
            if (attempt_idx > 0 or blip_waits > 0) and overall_remaining <= 1.0:
                break
            if blip_on and auth_ctx.requires_proxy and network_state.is_blip_active():
                if not await _line_came_back():  # another turn found the line down
                    raise _network_blip_error()
                attempt_idx -= 1
                continue
            attempt_base_timeout = max(0.05, min(base_total, overall_remaining))
            attempt_abs_timeout = max(0.05, min(abs_cap, overall_remaining))
            req_session_key = f"litellm-8030-{uuid.uuid4().hex[:12]}"
            proxy_url = ""
            if auth_ctx.requires_proxy:
                try:
                    proxy_url = await gw.acquire(
                        session_key=req_session_key,
                        exclude_urls=excluded,
                        target_url=stream_url,
                    )
                except WireError as acq_err:
                    if not enable_auto_refresh or acq_err.error_type not in ("proxy_gateway_unavailable", "no_healthy_proxy"):
                        raise
                    if blip_on and not await network_state.network_ok():
                        if not await _line_came_back():
                            raise _network_blip_error() from acq_err
                        attempt_idx -= 1
                        continue
                    if not refreshed_once:
                        refreshed_once = True
                        turn_status.update(
                            "waiting_pool", "pool_empty", attempt=attempt_idx + 1, max_attempts=attempts, usable=0,
                            wait_sec=REFRESH_EXPECTED_SEC,
                        )
                        got = await _recover_pool(gw.base_url, refresh_fn, overall_start + abs_cap)
                        left = abs_cap - (time.monotonic() - overall_start)
                        if left <= 1.0 or got <= 0:
                            raise _tag_pool_error(acq_err) from acq_err
                        # One more acquire: this call refreshed the pool, or waited while another call did.
                        LOG.warning("[PROXY_POOL] gateway acquire retry after refresh (got=%d, left=%.1fs)", got, left)
                        try:
                            proxy_url = await asyncio.wait_for(
                                gw.acquire(
                                    session_key=req_session_key,
                                    exclude_urls=excluded,
                                    target_url=stream_url,
                                ),
                                timeout=left,
                            )
                        except asyncio.TimeoutError as exc:
                            raise _tag_pool_error(WireError(
                                503, "proxy_gateway_unavailable",
                                ":8029 /acquire retry ran out of turn budget", retryable=True,
                            )) from exc
                        except WireError as again:
                            raise _tag_pool_error(again) from again
                    else:
                        raise _tag_pool_error(acq_err) from acq_err
                excluded.append(proxy_url)
                if enable_auto_refresh and (
                    refresh_fn is not None or not stream_url.startswith(("http://127.0.0.1:", "http://localhost:"))
                ):
                    try:
                        # Pool running low: refill it in the background; this request goes on at once.
                        _maybe_schedule_low_watermark_refresh(gw, refresh_fn)
                    except Exception as exc:  # never fail a request over the background refill
                        LOG.warning("low-watermark scheduling failed: %s", type(exc).__name__)

            t0 = time.monotonic()
            last_event_ts = t0
            effective_deadline = t0 + attempt_base_timeout
            abs_deadline = t0 + attempt_abs_timeout
            report_ok = False
            report_reason = "cancelled"
            cooldown_sec = 0.0
            provider_only = False

            cancel_ev = threading.Event()
            out_q: queue.Queue = queue.Queue()
            worker = threading.Thread(
                target=_sync_stream_once,
                kwargs={
                    "stream_url": stream_url,
                    "proxy_url": proxy_url,
                    "headers": auth_ctx.headers,
                    "cookies": auth_ctx.cookies,
                    "model_key": model_key,
                    "message": message,
                    "history": history,
                    "impersonate": impersonate,
                    "connect_timeout_sec": min(conn_to, attempt_base_timeout),
                    "read_timeout_sec": min(attempt_abs_timeout, idle_to + STREAM_READ_IDLE_GRACE_SEC),
                    "tls_verify": tls_verify,
                    "out_q": out_q,
                    "cancel_ev": cancel_ev,
                },
                daemon=True,
            )
            worker.start()

            pieces: List[str] = []
            saw_done = False
            saw_http_200 = False
            saw_signal = False
            attempt_err: Optional[WireError] = None

            try:
                while True:
                    # Drain up to MAX_QUEUE_DRAIN_PER_TICK events per tick so final chunks/DONE beat
                    # deadline races while keepalive floods cannot starve timeout enforcement.
                    drained = 0
                    terminal_event = False
                    while drained < MAX_QUEUE_DRAIN_PER_TICK:
                        try:
                            kind, val = out_q.get_nowait()
                        except queue.Empty:
                            break
                        drained += 1

                        if kind == "http_200":
                            saw_http_200 = True
                            last_event_ts = time.monotonic()
                            network_state.note_answer()
                            turn_status.clear()
                            continue
                        if kind == "signal":
                            saw_signal = True
                            last_event_ts = time.monotonic()
                            continue
                        if kind == "text":
                            if not val:
                                continue
                            now_ev = time.monotonic()
                            saw_signal = True
                            last_event_ts = now_ev
                            pieces.append(val)  # Keep raw val unstripped so code indentation stays intact
                            if ext_win > 0.0 and val.strip():
                                effective_deadline = min(max(effective_deadline, now_ev + ext_win), abs_deadline)
                            continue
                        if kind == "done":
                            saw_done = True
                            terminal_event = True
                            break
                        if kind == "eof":
                            terminal_event = True
                            break
                        if kind == "http_error":
                            sc, body = val
                            network_state.note_answer()
                            attempt_err = _classify_upstream_error(sc, f"http_{sc}", body)
                            report_reason = attempt_err.error_type
                            cooldown_sec = COOLDOWN_BY_ERROR.get(attempt_err.error_type, 0.0)
                            provider_only = attempt_err.error_type in (
                                "content_policy_blocked",
                                "model_locked",
                                "proxy_ip_blocked",
                                "proxy_auth_rejected",
                                "proxy_guest_quota",
                                "proxy_guest_warning",
                            )
                            terminal_event = True
                            break
                        if kind == "sse_error":
                            ecode, emsg = val
                            attempt_err = _classify_upstream_error(None, ecode, emsg)
                            report_reason = attempt_err.error_type
                            cooldown_sec = COOLDOWN_BY_ERROR.get(attempt_err.error_type, 0.0)
                            provider_only = attempt_err.error_type in (
                                "content_policy_blocked",
                                "model_locked",
                                "proxy_ip_blocked",
                                "proxy_auth_rejected",
                                "proxy_guest_quota",
                                "proxy_guest_warning",
                            )
                            terminal_event = True
                            break
                        if kind == "exc":
                            msg = str(val)[:200]
                            low = msg.lower()
                            is_to = "timed out" in low or "timeout" in low
                            attempt_err = WireError(
                                504 if is_to else 503,
                                "transport_timeout" if is_to else "transport_error",
                                msg,
                                retryable=not bool(pieces),
                            )
                            cooldown_sec = COOLDOWN_BY_ERROR.get(attempt_err.error_type, 0.0)
                            report_reason = attempt_err.error_type
                            full = str(val).lower()
                            if any(m in full for m in TLS_CERT_ERROR_MARKERS):
                                report_reason = "tls_cert_error"  # the turn itself goes on as for any transport error
                            terminal_event = True
                            break

                    if terminal_event:
                        break

                    now = time.monotonic()
                    elapsed = now - t0
                    if now >= abs_deadline:
                        attempt_err = WireError(
                            504,
                            "upstream_timeout",
                            f"Total timeout exceeded (elapsed {elapsed:.1f}s, absolute cap {abs_cap:.0f}s)",
                            retryable=not bool(pieces),
                        )
                        report_reason = "timeout_total"
                        break
                    if now >= effective_deadline:
                        eff_limit = max(0.0, effective_deadline - t0)
                        attempt_err = WireError(
                            504,
                            "upstream_timeout",
                            f"Total timeout exceeded (elapsed {elapsed:.1f}s, deadline {eff_limit:.1f}s)",
                            retryable=not bool(pieces),
                        )
                        report_reason = "timeout_total"
                        break
                    if not saw_signal and not pieces and elapsed >= fb_to:
                        attempt_err = WireError(504, "first_byte_timeout", f"No signal within {fb_to:.0f}s", retryable=True)
                        report_reason = "timeout_first_byte"
                        break
                    if (saw_signal or pieces) and (now - last_event_ts) >= idle_to:
                        attempt_err = WireError(
                            504,
                            "stream_idle_timeout",
                            f"Stream stalled for {idle_to:.0f}s after activity",
                            retryable=not bool(pieces),
                        )
                        report_reason = "timeout_idle"
                        break
                    if saw_signal and not pieces and elapsed >= ft_to:
                        attempt_err = WireError(
                            504,
                            "first_text_timeout",
                            f"No text content within {ft_to:.0f}s despite signals",
                            retryable=True,
                        )
                        report_reason = "timeout_first_text"
                        break

                    await asyncio.sleep(0.0 if drained >= MAX_QUEUE_DRAIN_PER_TICK else 0.03)

                text = "".join(pieces)
                if attempt_err is None:
                    if not text.strip():
                        attempt_err = WireError(502, "empty_upstream_response", "Upstream closed stream with empty response", retryable=True)
                        cooldown_sec = COOLDOWN_BY_ERROR.get("empty_upstream_response", 0.0)
                        report_reason = "empty_upstream"
                    elif not saw_done:
                        attempt_err = WireError(502, "truncated_upstream_response", "Upstream closed mid-stream without [DONE]", retryable=False)
                        report_reason = "truncated_stream"
                    else:
                        report_ok = True
                        report_reason = "ok"
                        return text
                elif cooldown_sec == 0.0:
                    cooldown_sec = COOLDOWN_BY_ERROR.get(attempt_err.error_type, 0.0)

                # Do NOT retry if partial text was already streamed/received or error is terminal
                last_err = attempt_err
                # Fixed error names and numbers only: the exception text can carry the proxy address.
                LOG.warning(
                    "[WIRE_ATTEMPT_FAIL] attempt=%d/%d err=%s elapsed=%.1fs saw_200=%d saw_signal=%d text_chars=%d rem=%.1fs",
                    attempt_idx + 1,
                    attempts,
                    attempt_err.error_type,
                    time.monotonic() - t0,
                    saw_http_200,
                    saw_signal,
                    len(text),
                    max(0.0, abs_cap - (time.monotonic() - overall_start)),
                )
                # 2026-12-21: save partial text BEFORE the slow/empty retry caps below. Previously the
                # 3rd slow error raised first (log 23:59:33, sid=0f2305ab) and the received text was lost,
                # so PARTIAL_STREAM_CUTOFF never reached task-loop's auto-resume.
                if pieces:
                    partial_reply = _partial_cutoff_reply(text, attempt_err.error_type)
                    if partial_reply is not None:
                        report_ok = False
                        report_reason = f"partial_{report_reason}"
                        LOG.warning(
                            "[WIRE_PARTIAL_SAVED] ts=%s model=%s err=%s chars=%d",
                            time.strftime("%H:%M:%S"),
                            model_key,
                            attempt_err.error_type,
                            len(text),
                        )
                        return partial_reply
                if attempt_err.error_type == "proxy_guest_warning":
                    suspicious_errors += 1
                    if suspicious_errors >= 2:
                        raise attempt_err
                no_answer = not saw_http_200 and not saw_signal and not pieces
                connect_timeout = no_answer and attempt_err.error_type == "transport_timeout"
                connect_failed = connect_timeout or (
                    no_answer and attempt_err.error_type == "transport_error"
                    and any(m in attempt_err.message.lower() for m in CONNECT_FAILED_MARKERS)
                )
                if blip_on and proxy_url and connect_failed and report_reason != "tls_cert_error":
                    if connect_timeout:
                        report_reason, cooldown_sec = "connect_timeout", CONNECT_TIMEOUT_COOLDOWN_SEC
                    failed_connects += 1
                    if network_state.note_connect_failure(proxy_url) and not await network_state.network_ok():
                        report_reason, cooldown_sec = "network_blip", 0.0
                        if not await _line_came_back():
                            raise _network_blip_error() from attempt_err
                        # The outage failed these attempts, not the proxies: take them back and go on.
                        attempt_idx -= failed_connects
                        pre_connect_timeouts -= failed_connect_timeouts
                        del excluded[-failed_connects:]
                        failed_connects = failed_connect_timeouts = 0
                        continue
                    failed_connect_timeouts += int(connect_timeout)
                else:
                    failed_connects = failed_connect_timeouts = 0
                if connect_timeout:
                    pre_connect_timeouts += 1
                    if not blip_on:
                        cooldown_sec = max(cooldown_sec, 90.0)
                    if pre_connect_timeouts >= pre_connect_cap:
                        raise attempt_err
                elif attempt_err.error_type in (
                    "empty_upstream_response",
                    "first_byte_timeout",
                    "transport_timeout",
                    "stream_idle_timeout",
                    "first_text_timeout",
                ):
                    slow_or_empty_errors += 1
                    if slow_or_empty_errors >= slow_cap:
                        raise attempt_err
                if pieces or not attempt_err.retryable:
                    raise attempt_err
                if attempt_err.error_type == "first_text_timeout" and abs_cap >= RETRY_GUARD_MIN_CAP_SEC:
                    left = max(0.0, abs_cap - (time.monotonic() - overall_start))
                    needed = min(RETRY_MIN_THINKING_SEC, ft_to * 0.5)
                    if left < needed:
                        # retryable=False tells the handler that the turn itself is out of time.
                        attempt_err = last_err = WireError(
                            504,
                            "first_text_timeout",
                            f"{attempt_err.message}; no new attempt: {left:.0f}s of the turn left, {needed:.0f}s needed",
                            retryable=False,
                        )
                        raise attempt_err
                if attempt_idx + 1 < attempts:
                    if connect_timeout:
                        tries_left = pre_connect_cap - pre_connect_timeouts
                    elif slow_or_empty_errors:
                        tries_left = slow_cap - slow_or_empty_errors
                    else:
                        tries_left = attempts
                    cause = "connect_timeout" if connect_timeout else (
                        report_reason if report_reason == "tls_cert_error" else attempt_err.error_type
                    )
                    turn_status.update(
                        "switching", turn_status.REASON_BY_ERROR.get(cause, "other"), attempt=attempt_idx + 2,
                        max_attempts=min(attempts, attempt_idx + 1 + tries_left), timeout_sec=conn_to,
                        usable=_known_usable_count(gw),
                    )
                is_live_capriole = not stream_url.startswith(("http://127.0.0.1:", "http://localhost:"))
                if (
                    enable_auto_refresh
                    and not refreshed_once
                    and attempt_idx == 2
                    and (refresh_fn is not None or is_live_capriole)
                ):
                    # Round 5: with more than 2 usable proxies left, the background low-watermark refill takes care
                    # of the pool; waiting ~25 s here would only stall this request. 0-2 or unknown: refresh.
                    # Round 6: proxies in a provider cooldown do not count as usable.
                    known_healthy = _known_usable_count(gw)
                    if known_healthy is None:
                        known_healthy = _known_healthy_count(gw)
                        if known_healthy is not None and known_healthy > SYNC_REFRESH_MAX_HEALTHY:
                            known_healthy = await _effective_healthy(gw, known_healthy)
                    if known_healthy is None or known_healthy <= SYNC_REFRESH_MAX_HEALTHY:
                        refreshed_once = True
                        await _refresh_within(
                            gw.base_url, refresh_fn, overall_start + abs_cap - time.monotonic() - 1.0
                        )
                if attempt_err.error_type == "upstream_service_unavailable":
                    await asyncio.sleep(1.2)
                elif attempt_err.error_type in (
                    "first_byte_timeout",
                    "transport_timeout",
                    "stream_idle_timeout",
                    "first_text_timeout",
                ) and idle_to >= 1.0:
                    await asyncio.sleep(random.uniform(0.25, 0.75))
            except asyncio.CancelledError:
                cancel_ev.set()
                report_ok = False
                report_reason = "cancelled_by_client"
                raise
            finally:
                cancel_ev.set()
                latency_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
                if proxy_url:
                    await gw.report(
                        proxy_url=proxy_url,
                        session_key=req_session_key,
                        ok=report_ok,
                        reason=report_reason,
                        latency_ms=latency_ms,
                        cooldown_sec=cooldown_sec,
                        provider_only=provider_only,
                    )

    raise last_err or WireError(503, "proxy_attempts_exhausted", "All proxy attempts failed")

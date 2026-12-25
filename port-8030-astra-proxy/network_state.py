"""Tell a short outage of the local line from proxies that are really bad (LOCK360, 2026-12-23).

Two different proxies in a row that cannot even be connected to, within 30 s and with no answer from anywhere in
between, are suspicious. Only then three neutral addresses are tried directly with a plain TCP connect (nothing is sent,
and never to capriole.ai). Fewer than two answers = the line is down, and the proxies are not to blame.

Off unless CAPRIOLE_NETWORK_BLIP_ENABLED=1 (run_8030.pyw sets it), so offline tests never touch the network.
Nothing here keeps or logs a proxy address: only short hashes, in memory.
"""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import logging
import os
import threading
import time
from typing import Any, Awaitable, Callable, Deque, Optional, Tuple

LOG = logging.getLogger("capriole_proxy.network")

SUSPICION_WINDOW_SEC = 30.0
SUSPICION_DISTINCT_PROXIES = 2
CHECK_TIMEOUT_SEC = 2.0
CHECK_MIN_REACHABLE = 2
POLL_INTERVAL_SEC = 2.0
MAX_WAIT_SEC = 25.0
RETRY_AFTER_SEC = 10
# A failed check counts as "still down" for this long when nobody checks again; then requests go on normally.
BLIP_HOLD_SEC = 10.0
# IP addresses, so a broken DNS cannot hang the check. The last one is a single site in California (Hurricane
# Electric), not anycast: the first two may be answered nearby while the international line is down.
DEFAULT_TARGETS: Tuple[Tuple[str, int], ...] = (("1.1.1.1", 443), ("8.8.8.8", 443), ("216.218.186.2", 443))
FORBIDDEN_TARGET = "capriole"

_LOCK = threading.Lock()
_FAILURES: Deque[Tuple[float, str]] = deque(maxlen=64)  # failed connects since the last answer: (monotonic, hash)
_DOWN_SEEN_AT: float = 0.0  # last failed check (monotonic); 0 = the line works
_CHECK_TASK: Optional["asyncio.Task[bool]"] = None
_open_connection: Callable[..., Awaitable[Any]] = asyncio.open_connection  # replaced in tests


def enabled() -> bool:
    return os.environ.get("CAPRIOLE_NETWORK_BLIP_ENABLED", "0").strip() == "1"


def reset() -> None:
    """Forget everything (tests)."""
    global _DOWN_SEEN_AT, _CHECK_TASK
    with _LOCK:
        _FAILURES.clear()
        _DOWN_SEEN_AT = 0.0
        _CHECK_TASK = None


def targets() -> Tuple[Tuple[str, int], ...]:
    """CAPRIOLE_NETWORK_CHECK_TARGETS ("host:port,host:port,host:port") or the defaults; exactly three."""
    picked = []
    for part in os.environ.get("CAPRIOLE_NETWORK_CHECK_TARGETS", "").split(","):
        host, _, port = part.strip().rpartition(":")
        if host and port.isdigit() and 0 < int(port) < 65536 and FORBIDDEN_TARGET not in host.lower():
            picked.append((host, int(port)))
    return tuple(picked) if len(picked) == 3 else DEFAULT_TARGETS


def note_connect_failure(proxy_url: str) -> bool:
    """Record a connect that got no answer. True when the line itself should be checked now."""
    now = time.monotonic()
    key = hashlib.sha256(str(proxy_url).encode("utf-8", "replace")).hexdigest()[:12]
    with _LOCK:
        while _FAILURES and now - _FAILURES[0][0] > SUSPICION_WINDOW_SEC:
            _FAILURES.popleft()
        _FAILURES.append((now, key))
        return len({k for _t, k in _FAILURES}) >= SUSPICION_DISTINCT_PROXIES


def note_answer() -> None:
    """Something answered through a proxy, even with an error: the line works."""
    global _DOWN_SEEN_AT
    with _LOCK:
        _FAILURES.clear()
        _DOWN_SEEN_AT = 0.0


def is_blip_active() -> bool:
    """True from a failed check until one succeeds, or until BLIP_HOLD_SEC pass without another check."""
    if not enabled():
        return False
    with _LOCK:
        return _DOWN_SEEN_AT > 0.0 and time.monotonic() - _DOWN_SEEN_AT < BLIP_HOLD_SEC


async def _reachable(host: str, port: int) -> bool:
    try:
        _reader, writer = await asyncio.wait_for(_open_connection(host, port), CHECK_TIMEOUT_SEC)
    except Exception:
        return False
    try:
        writer.close()
    except Exception:
        pass
    return True


async def _check() -> bool:
    global _DOWN_SEEN_AT
    tasks = [asyncio.ensure_future(_reachable(h, p)) for h, p in targets()]
    up = 0
    try:
        for done in asyncio.as_completed(tasks):
            up += 1 if await done else 0
            if up >= CHECK_MIN_REACHABLE:
                break
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    ok = up >= CHECK_MIN_REACHABLE
    with _LOCK:
        if ok and _DOWN_SEEN_AT > 0.0:
            _FAILURES.clear()  # those failures were the outage
        _DOWN_SEEN_AT = 0.0 if ok else time.monotonic()
    return ok


async def network_ok() -> bool:
    """Check the line now; callers at the same moment share one check."""
    global _CHECK_TASK
    task = _CHECK_TASK
    if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
        task = _CHECK_TASK = asyncio.get_running_loop().create_task(_check(), name="network-check")
    return await asyncio.shield(task)


async def wait_until_back(max_wait_sec: float = MAX_WAIT_SEC) -> bool:
    """Check every POLL_INTERVAL_SEC until the line is back; False after `max_wait_sec` (at most 25 s)."""
    end = time.monotonic() + max(0.0, min(float(max_wait_sec), MAX_WAIT_SEC))
    while True:
        left = end - time.monotonic()
        if left <= 0.0:
            return False
        await asyncio.sleep(min(POLL_INTERVAL_SEC, left))
        try:
            if await asyncio.wait_for(network_ok(), max(0.05, end - time.monotonic())):
                return True
        except asyncio.TimeoutError:
            return False

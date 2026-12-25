"""What :8030 is doing about a turn that is in trouble, for the OpenCode panel proxy-live-status (LOCK360, 2026-12-23).

OpenCode cannot see proxy changes that happen inside one HTTP request, so the bridge leaves one small JSON file per
session while it switches proxies or waits:

    <this folder>/logs/turn_status/<session id>.json      (CAPRIOLE_TURN_STATUS_DIR overrides the folder)

    {"v": 1, "session_id": "ses_...", "turn_id": "9f2c41d07ab3", "state": "switching", "reason": "connect_timeout",
     "attempt": 3, "max_attempts": 5, "timeout_sec": 8, "usable": 14, "until_ms": null,
     "started_at_ms": 1766480000000, "updated_at_ms": 1766480008000, "expires_at_ms": 1766480068000}

No file = nothing to show. The file appears with the first problem of a turn and goes away as soon as upstream answers
or the turn ends. A reader must ignore a file whose expires_at_ms has passed (the bridge was killed half way).
`state` and `reason` come from the fixed lists below and everything else is a number or an id, so no proxy address,
password or error text can end up in it.

Off unless CAPRIOLE_TURN_STATUS_ENABLED=1. Nothing here ever raises into a turn.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, Mapping, Optional
import uuid

LOG = logging.getLogger("capriole_proxy.turn_status")

SCHEMA_VERSION = 1
STATES = frozenset({
    "switching",      # the last proxy failed; attempt `attempt` of `max_attempts` is starting
    "network_blip",   # the local line is down; waiting for it, until `until_ms` at the latest
    "waiting_pool",   # no usable proxy left; looking for new ones, until about `until_ms`
})
REASONS = frozenset({
    "connect_timeout", "connection_error", "first_byte_timeout", "stream_stalled", "no_text", "empty_reply",
    "guest_quota", "guest_warning", "ip_blocked", "auth_rejected", "tls_certificate", "upstream_busy",
    "pool_empty", "network_blip", "network_back", "other",
})
# capriole_wire error types (and the reasons it reports) -> REASONS
REASON_BY_ERROR: Dict[str, str] = {
    "connect_timeout": "connect_timeout",
    "transport_timeout": "stream_stalled",
    "transport_error": "connection_error",
    "first_byte_timeout": "first_byte_timeout",
    "stream_idle_timeout": "stream_stalled",
    "first_text_timeout": "no_text",
    "empty_upstream_response": "empty_reply",
    "proxy_guest_quota": "guest_quota",
    "proxy_guest_warning": "guest_warning",
    "proxy_ip_blocked": "ip_blocked",
    "proxy_auth_rejected": "auth_rejected",
    "tls_cert_error": "tls_certificate",
    "upstream_service_unavailable": "upstream_busy",
    "upstream_http_429": "upstream_busy",
    "upstream_http_502": "upstream_busy",
    "upstream_http_503": "upstream_busy",
    "upstream_http_504": "upstream_busy",
}
TTL_SEC = 60.0
STALE_FILE_SEC = 600.0
REPLACE_ATTEMPTS = 3
DEFAULT_DIR = Path(__file__).resolve().parent / "logs" / "turn_status"

# OpenCode's own session id. x-opencode-session is an affinity key: often "ses_" + 64 hex digits, which names no session.
_SESSION_ID_RE = re.compile(r"ses_[A-Za-z0-9]{8,60}")
_SESSION_HEADERS = ("x-opencode-session-id", "x-opencode-session", "x-session-id")

_LOCK = threading.Lock()
_OWNERS: Dict[str, str] = {}  # session id -> turn id of the last turn that wrote its file
_SWEPT_DIRS: "set[str]" = set()
_CURRENT: "contextvars.ContextVar[Optional[TurnStatus]]" = contextvars.ContextVar("capriole_turn_status", default=None)


def enabled() -> bool:
    return os.environ.get("CAPRIOLE_TURN_STATUS_ENABLED", "0").strip() == "1"


def status_dir() -> Path:
    raw = os.environ.get("CAPRIOLE_TURN_STATUS_DIR", "").strip()
    return Path(raw) if raw else DEFAULT_DIR


def session_id_from_headers(headers: Optional[Mapping[str, Any]]) -> str:
    """The OpenCode session id in lower-case request headers, or "" when there is none that is safe to use."""
    for name in _SESSION_HEADERS:
        value = str((headers or {}).get(name) or "").strip()
        if _SESSION_ID_RE.fullmatch(value):
            return value
    return ""


def _sweep(folder: Path) -> None:
    """Once per process: remove files a killed bridge left behind."""
    key = str(folder)
    if key in _SWEPT_DIRS:
        return
    _SWEPT_DIRS.add(key)
    limit = time.time() - STALE_FILE_SEC
    for f in folder.glob("ses_*"):
        try:
            if f.suffix in (".json", ".tmp") and f.stat().st_mtime < limit:
                f.unlink()
        except OSError:
            pass


class TurnStatus:
    """The status file of one turn."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.turn_id = uuid.uuid4().hex[:12]
        self.started_at_ms = int(time.time() * 1000)

    @property
    def path(self) -> Path:
        return status_dir() / f"{self.session_id}.json"

    def update(
        self, state: str, reason: str, *, attempt: int = 0, max_attempts: int = 0, timeout_sec: float = 0.0,
        usable: Optional[int] = None, wait_sec: Optional[float] = None,
    ) -> None:
        now = int(time.time() * 1000)
        until = None if wait_sec is None else now + int(max(0.0, float(wait_sec)) * 1000)
        payload = {
            "v": SCHEMA_VERSION,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "state": state if state in STATES else "switching",
            "reason": reason if reason in REASONS else "other",
            "attempt": max(0, int(attempt)),
            "max_attempts": max(0, int(max_attempts)),
            "timeout_sec": max(0, int(round(float(timeout_sec)))),
            "usable": None if usable is None else max(0, int(usable)),
            "until_ms": until,
            "started_at_ms": self.started_at_ms,
            "updated_at_ms": now,
            "expires_at_ms": max(now, until or 0) + int(TTL_SEC * 1000),
        }
        tmp = self.path.with_name(f"{self.session_id}.{self.turn_id}.tmp")
        with _LOCK:
            try:
                tmp.parent.mkdir(parents=True, exist_ok=True)
                _sweep(tmp.parent)
                tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                for left in range(REPLACE_ATTEMPTS - 1, -1, -1):
                    try:
                        os.replace(tmp, self.path)
                        break
                    except PermissionError:  # a reader holds the old file open right now
                        if not left:
                            raise
                        time.sleep(0.01)
                _OWNERS[self.session_id] = self.turn_id
            except OSError as exc:
                LOG.debug("turn status not written: %s", type(exc).__name__)
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def clear(self) -> None:
        """Remove the file, unless a newer turn of the same session wrote it."""
        with _LOCK:
            if _OWNERS.get(self.session_id) != self.turn_id:
                return
            for left in range(REPLACE_ATTEMPTS - 1, -1, -1):
                try:
                    self.path.unlink(missing_ok=True)
                    break
                except OSError as exc:
                    if not left:  # expires_at_ms hides it from readers; the owner stays, so a later clear() can retry
                        LOG.debug("turn status not removed: %s", type(exc).__name__)
                        return
                    time.sleep(0.01)
            del _OWNERS[self.session_id]


def begin(headers: Optional[Mapping[str, Any]]) -> Optional[TurnStatus]:
    """Start tracking the turn these request headers belong to; None when it is off or has no session id."""
    session_id = session_id_from_headers(headers) if enabled() else ""
    status = TurnStatus(session_id) if session_id else None
    _CURRENT.set(status)
    return status


def current() -> Optional[TurnStatus]:
    return _CURRENT.get()


def update(state: str, reason: str, **fields: Any) -> None:
    """TurnStatus.update for the current turn, if it is tracked."""
    status = _CURRENT.get()
    if status is None:
        return
    try:
        status.update(state, reason, **fields)
    except Exception as exc:  # never fail a turn over its status line
        LOG.debug("turn status failed: %s", type(exc).__name__)


def clear() -> None:
    """Remove the current turn's file, if there is one. The turn stays tracked."""
    status = _CURRENT.get()
    if status is not None:
        status.clear()


def end() -> None:
    """The turn is over."""
    clear()
    _CURRENT.set(None)

"""
Unified Proxy Resilience Core (Contracts, Guards, Engines) across all OpenCode bridges.

Combines lessons from:
- Local `00002_proxies` S1..S5 multi-sample pipeline, `proxy_compat`, and `_control_impl`
- Local `05_proxy_lease_manager` lease ownership (`in_use` / `cooldown` / `burned`)
- OSS best practices (`proxywhirl` circuit breaking, `proxybroker2` protocol/control validation,
  `pybreaker` CLOSED/OPEN/HALF-OPEN state machine, `curl_cffi` sticky connection awareness)

Key design properties:
- Zero hidden global locks blocking async chat requests (`single-flight` background warming)
- Injectable `clock_fn` (pure time control for instant deterministic tests)
- Strict separation between network/proxy failures vs provider content/WAF/quota limits
- VPN-like `StickyLeaseEngine` keeping a healthy exit IP pinned across a session
"""

from __future__ import annotations

import ipaddress
import math
import random
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlparse

import pybreaker
from proxywhirl.exceptions import ProxyPoolEmptyError
from proxywhirl.models import HealthStatus, Proxy as WhirlProxy, ProxyPool as WhirlProxyPool, SelectionContext, StrategyConfig
from proxywhirl.strategies import PerformanceBasedStrategy, SessionPersistenceStrategy
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter


# =============================================================================
# 1. CONTRACTS (Pure Domain Models & Enums)
# =============================================================================

class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class FailureReason(str, Enum):
    OK = "ok"
    TRANSPORT_TIMEOUT = "transport_timeout"
    DNS_ERROR = "dns_error"
    TLS_OR_CONNECT_ERROR = "tls_or_connect_error"
    PROXY_DEAD = "proxy_dead"
    HTTP_UPSTREAM_ERROR = "http_upstream_error"
    CONTENT_REJECTED = "content_rejected"
    QUOTA_EXHAUSTED = "quota_exhausted"
    EXIT_IP_CHANGED = "exit_ip_changed"
    UNKNOWN = "unknown"


class ProbeVerdict(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    DEAD = "dead"
    CONTROL_OK = "control_ok"
    CONTENT_REJECTED = "content_rejected"
    QUOTA_LIMITED = "quota_limited"


@dataclass(frozen=True)
class QualityThresholds:
    elite_p95_ms: float = 4500.0
    good_p95_ms: float = 8000.0
    max_jitter: float = 0.65
    min_success_ratio: float = 0.67


@dataclass(frozen=True)
class ProxyScore:
    p50_ms: float
    p95_ms: float
    jitter: float
    success_ratio: float
    grade: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProxyNode:
    url: str
    proxy_ip: str = ""
    exit_ip: str = ""
    protocol: str = "socks5h"
    source: str = "unknown"
    grade: str = "USABLE"
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    jitter: float = 0.0
    success_ratio: float = 1.0
    circuit_state: CircuitState = CircuitState.CLOSED
    fail_streak: int = 0
    cooldown_until: float = 0.0
    provider_compat: Dict[str, str] = field(default_factory=dict)
    verified_at: float = 0.0

    def contract_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "proxy_ip": self.proxy_ip,
            "exit_ip": self.exit_ip,
            "protocol": self.protocol,
            "source": self.source,
            "grade": self.grade,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "jitter": self.jitter,
            "success_ratio": self.success_ratio,
            "circuit_state": self.circuit_state.value,
            "fail_streak": self.fail_streak,
            "cooldown_until": self.cooldown_until,
            "verified_at": self.verified_at,
        }


@dataclass
class ProxyLease:
    lease_id: str
    session_key: str
    provider_key: str
    proxy_url: str
    exit_ip: str = ""
    acquired_at: float = 0.0
    expires_at: float = 0.0
    uses_count: int = 0
    max_uses: int = 4
    sticky: bool = True
    termination_reason: Optional[str] = None

    def is_valid(self, now: Optional[float] = None) -> bool:
        cur = time.time() if now is None else float(now)
        if self.termination_reason:
            return False
        if self.expires_at > 0.0 and cur >= self.expires_at:
            return False
        if self.max_uses > 0 and self.uses_count >= self.max_uses:
            return False
        return bool(self.proxy_url)

    def remaining_uses(self) -> int:
        if self.max_uses <= 0:
            return 999
        return max(0, self.max_uses - self.uses_count)


@dataclass(frozen=True)
class ProbeReport:
    proxy_url: str
    verdict: ProbeVerdict
    reason: FailureReason
    exit_ips: Tuple[str, ...]
    uniq_ips: int
    p50_ms: float
    p95_ms: float
    jitter: float
    success_ratio: float
    grade: str
    control_ok: Optional[bool]
    checked_at: float


# =============================================================================
# 2. GUARDS (Circuit Breaker, Control-Plane Diagnostic, Quota & Exit-IP)
# =============================================================================

@dataclass
class _BreakerSlot:
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    opened_count: int = 0
    cooldown_until: float = 0.0
    last_reason: str = ""
    half_open_in_flight: bool = False


class CircuitBreakerGuard:
    """Thread-safe three-state circuit breaker (CLOSED / OPEN / HALF_OPEN) with backoff."""

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_base_sec: float = 45.0,
        cooldown_cap_sec: float = 900.0,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_base_sec = max(1.0, float(cooldown_base_sec))
        self.cooldown_cap_sec = max(self.cooldown_base_sec, float(cooldown_cap_sec))
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._slots: Dict[str, _BreakerSlot] = {}

    def get_state(self, key: str) -> CircuitState:
        with self._lock:
            slot = self._slots.get(key)
            if not slot:
                return CircuitState.CLOSED
            now = self._clock()
            if slot.state == CircuitState.OPEN and now >= slot.cooldown_until:
                slot.state = CircuitState.HALF_OPEN
                slot.half_open_in_flight = False
            return slot.state

    def allow_request(self, key: str) -> bool:
        with self._lock:
            slot = self._slots.get(key)
            if not slot:
                return True
            now = self._clock()
            if slot.state == CircuitState.CLOSED:
                return True
            if slot.state == CircuitState.OPEN:
                if now >= slot.cooldown_until:
                    slot.state = CircuitState.HALF_OPEN
                    slot.half_open_in_flight = True
                    return True
                return False
            # HALF_OPEN: permit only a single probe request at a time
            if not slot.half_open_in_flight:
                slot.half_open_in_flight = True
                return True
            return False

    def record_success(self, key: str) -> CircuitState:
        with self._lock:
            slot = self._slots.get(key)
            if not slot:
                slot = _BreakerSlot()
                self._slots[key] = slot
            slot.state = CircuitState.CLOSED
            slot.failures = 0
            slot.opened_count = 0
            slot.cooldown_until = 0.0
            slot.last_reason = ""
            slot.half_open_in_flight = False
            return slot.state

    def record_transport_failure(self, key: str, reason: FailureReason = FailureReason.TRANSPORT_TIMEOUT) -> CircuitState:
        with self._lock:
            slot = self._slots.get(key)
            if not slot:
                slot = _BreakerSlot()
                self._slots[key] = slot
            now = self._clock()
            slot.last_reason = reason.value
            if slot.state == CircuitState.HALF_OPEN:
                slot.opened_count += 1
                backoff = min(self.cooldown_cap_sec, self.cooldown_base_sec * (2 ** min(6, slot.opened_count - 1)))
                slot.state = CircuitState.OPEN
                slot.cooldown_until = now + backoff
                slot.half_open_in_flight = False
                return slot.state

            slot.failures += 1
            if slot.failures >= self.failure_threshold:
                slot.opened_count += 1
                backoff = min(self.cooldown_cap_sec, self.cooldown_base_sec * (2 ** min(6, slot.opened_count - 1)))
                slot.state = CircuitState.OPEN
                slot.cooldown_until = now + backoff
                slot.half_open_in_flight = False
            return slot.state

    def snapshot(self, key: str) -> Dict[str, Any]:
        st = self.get_state(key)
        with self._lock:
            slot = self._slots.get(key)
            if not slot:
                return {"state": CircuitState.CLOSED.value, "failures": 0, "cooldown_until": 0.0}
            return {
                "state": st.value,
                "failures": slot.failures,
                "opened_count": slot.opened_count,
                "cooldown_until": slot.cooldown_until,
                "last_reason": slot.last_reason,
            }


class ControlPlaneDiagnosticGuard:
    """
    Separates true proxy/network failure from upstream provider content/WAF/quota responses.
    Never burns a healthy residential exit IP solely because of payload-level `guest_warning`.
    """

    @staticmethod
    def classify_error_text(raw_error: str) -> FailureReason:
        low = str(raw_error or "").lower()
        if not low:
            return FailureReason.OK
        if "free_messages" in low or "guest_registration_required" in low or "rate_limit" in low or "429" in low:
            return FailureReason.QUOTA_EXHAUSTED
        if "guest_warning" in low or "suspicious" in low or "content_policy" in low or "provider_blocked" in low:
            return FailureReason.CONTENT_REJECTED
        if "exit_ip_changed" in low:
            return FailureReason.EXIT_IP_CHANGED
        if "operation too slow" in low or "timed out" in low or "timeout" in low or "curl: (28)" in low:
            return FailureReason.TRANSPORT_TIMEOUT
        if "could not resolve" in low or "dns" in low or "name resolution" in low:
            return FailureReason.DNS_ERROR
        if any(tok in low for tok in ("ssl", "curl: (35)", "curl: (56)", "curl: (7)", "curl: (97)", "connection closed", "connection refused", "proxy")):
            return FailureReason.TLS_OR_CONNECT_ERROR
        if "ip_blocked" in low or "ip address has been blocked" in low or "http 403" in low:
            return FailureReason.HTTP_UPSTREAM_ERROR
        return FailureReason.UNKNOWN

    def diagnose_failure(
        self,
        proxy_url: str,
        raw_error: str,
        *,
        control_probe_fn: Optional[Callable[[str], Tuple[bool, Optional[str]]]] = None,
    ) -> Tuple[FailureReason, ProbeVerdict, Optional[bool], Optional[str]]:
        reason = self.classify_error_text(raw_error)
        if reason in (FailureReason.TRANSPORT_TIMEOUT, FailureReason.DNS_ERROR, FailureReason.TLS_OR_CONNECT_ERROR):
            return reason, ProbeVerdict.DEAD, False, None

        if reason == FailureReason.QUOTA_EXHAUSTED:
            return reason, ProbeVerdict.QUOTA_LIMITED, True, None

        if reason in (FailureReason.CONTENT_REJECTED, FailureReason.HTTP_UPSTREAM_ERROR, FailureReason.UNKNOWN) and control_probe_fn is not None:
            try:
                ok, exit_ip = control_probe_fn(proxy_url)
            except Exception:
                ok, exit_ip = False, None
            if ok:
                verdict = ProbeVerdict.CONTENT_REJECTED if reason == FailureReason.CONTENT_REJECTED else ProbeVerdict.CONTROL_OK
                return (
                    FailureReason.CONTENT_REJECTED if reason == FailureReason.CONTENT_REJECTED else FailureReason.HTTP_UPSTREAM_ERROR,
                    verdict,
                    True,
                    exit_ip,
                )
            return FailureReason.PROXY_DEAD, ProbeVerdict.DEAD, False, None

        if reason == FailureReason.CONTENT_REJECTED:
            return reason, ProbeVerdict.CONTENT_REJECTED, None, None
        return FailureReason.HTTP_UPSTREAM_ERROR, ProbeVerdict.DEGRADED, None, None


class QuotaAndExitIpGuard:
    """Tracks observed exit IPs and enforces sticky exit-IP stability plus quota usage ceilings."""

    def __init__(self, *, clock_fn: Callable[[], float] = time.time) -> None:
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._exit_ips: Dict[str, str] = {}
        self._provider_streak: Dict[str, int] = {}

    def verify_exit_ip(self, proxy_url: str, observed_exit_ip: Optional[str], *, strict_sticky: bool = True) -> bool:
        ip_txt = str(observed_exit_ip or "").strip()
        if not ip_txt:
            return True
        with self._lock:
            prev = self._exit_ips.get(proxy_url)
            self._exit_ips[proxy_url] = ip_txt
            if strict_sticky and prev and prev != ip_txt:
                return False
            return True

    def get_exit_ip(self, proxy_url: str) -> str:
        with self._lock:
            return self._exit_ips.get(proxy_url, "")

    def record_content_rejection_streak(self, provider_key: str, *, is_content_rejection: bool) -> int:
        with self._lock:
            if not is_content_rejection:
                self._provider_streak[provider_key] = 0
                return 0
            cur = self._provider_streak.get(provider_key, 0) + 1
            self._provider_streak[provider_key] = cur
            return cur


# =============================================================================
# 3. ENGINES (Staged S1..S5 Pipeline, StickyLeaseEngine, WarmStandbyPreWarmer)
# =============================================================================

def percentile_linear(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def is_private_or_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if not h or h in ("localhost",):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_multicast
    except ValueError:
        return False


class StagedVerificationEngine:
    """
    Implements S1..S5 proxy validation without `LIVE != GOOD` blind spots:
    - S1 Syntax & non-private IP check
    - S2/S3/S4 k-sample RTT measurements -> p50, p95, jitter, success_ratio, grade
    - S5 Optional exit-IP consistency verification (`uniq_ips == 1`)
    """

    @staticmethod
    def validate_syntax(proxy_url: str) -> Tuple[bool, str, int]:
        try:
            parsed = urlparse(proxy_url)
            scheme = (parsed.scheme or "").lower()
            host = parsed.hostname or ""
            port = int(parsed.port or 0)
            if scheme not in ("http", "https", "socks4", "socks4a", "socks5", "socks5h"):
                return False, "", 0
            if not host or port <= 0 or port > 65535:
                return False, "", 0
            if is_private_or_loopback_host(host):
                return False, "", 0
            return True, host, port
        except Exception:
            return False, "", 0

    @staticmethod
    def compute_score(
        latencies_ms: List[float],
        total_attempts: int,
        thresholds: Optional[QualityThresholds] = None,
    ) -> ProxyScore:
        th = thresholds or QualityThresholds()
        if not latencies_ms or total_attempts <= 0:
            return ProxyScore(p50_ms=99999.0, p95_ms=99999.0, jitter=9.9, success_ratio=0.0, grade="POOR")
        s = sorted(float(x) for x in latencies_ms)
        p50 = round(percentile_linear(s, 50.0), 1)
        p95 = round(percentile_linear(s, 95.0), 1)
        jitter = round((p95 - p50) / max(p50, 1.0), 3)
        ratio = round(len(latencies_ms) / float(total_attempts), 3)
        if ratio < th.min_success_ratio:
            grade = "POOR"
        elif p95 <= th.elite_p95_ms and jitter <= th.max_jitter:
            grade = "ELITE"
        elif p95 <= th.good_p95_ms:
            grade = "GOOD"
        else:
            grade = "USABLE"
        return ProxyScore(p50_ms=p50, p95_ms=p95, jitter=jitter, success_ratio=ratio, grade=grade)

    def verify_proxy(
        self,
        proxy_url: str,
        target_probe_fn: Callable[[str], Optional[float]],
        *,
        control_probe_fn: Optional[Callable[[str], Tuple[bool, Optional[str]]]] = None,
        samples_k: int = 3,
        thresholds: Optional[QualityThresholds] = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> ProbeReport:
        now = clock_fn()
        ok_syn, _, _ = self.validate_syntax(proxy_url)
        if not ok_syn:
            return ProbeReport(
                proxy_url=proxy_url,
                verdict=ProbeVerdict.DEAD,
                reason=FailureReason.UNKNOWN,
                exit_ips=(),
                uniq_ips=0,
                p50_ms=99999.0,
                p95_ms=99999.0,
                jitter=9.9,
                success_ratio=0.0,
                grade="POOR",
                control_ok=False,
                checked_at=now,
            )

        k = max(1, int(samples_k))
        lats: List[float] = []
        for _ in range(k):
            try:
                ms = target_probe_fn(proxy_url)
            except Exception:
                ms = None
            if ms is not None and ms > 0:
                lats.append(float(ms))

        score = self.compute_score(lats, k, thresholds)
        if not lats or score.grade == "POOR":
            ctrl_ok = None
            if control_probe_fn is not None:
                try:
                    ctrl_ok, _ = control_probe_fn(proxy_url)
                except Exception:
                    ctrl_ok = False
            verdict = ProbeVerdict.CONTROL_OK if ctrl_ok else ProbeVerdict.DEAD
            reason = FailureReason.HTTP_UPSTREAM_ERROR if ctrl_ok else FailureReason.PROXY_DEAD
            return ProbeReport(
                proxy_url=proxy_url,
                verdict=verdict,
                reason=reason,
                exit_ips=(),
                uniq_ips=0,
                p50_ms=score.p50_ms,
                p95_ms=score.p95_ms,
                jitter=score.jitter,
                success_ratio=score.success_ratio,
                grade=score.grade,
                control_ok=ctrl_ok,
                checked_at=now,
            )

        exit_ips: List[str] = []
        ctrl_ok: Optional[bool] = None
        if control_probe_fn is not None:
            checks = 2 if k >= 2 else 1
            all_ctrl_ok = True
            for _ in range(checks):
                try:
                    c_ok, e_ip = control_probe_fn(proxy_url)
                except Exception:
                    c_ok, e_ip = False, None
                if not c_ok:
                    all_ctrl_ok = False
                elif e_ip:
                    exit_ips.append(str(e_ip).strip())
            ctrl_ok = all_ctrl_ok

        uniq = len(set(exit_ips))
        verdict = ProbeVerdict.HEALTHY if score.grade in ("ELITE", "GOOD") else ProbeVerdict.DEGRADED
        reason = FailureReason.OK
        if exit_ips and uniq > 1:
            verdict = ProbeVerdict.DEGRADED
            reason = FailureReason.EXIT_IP_CHANGED

        return ProbeReport(
            proxy_url=proxy_url,
            verdict=verdict,
            reason=reason,
            exit_ips=tuple(exit_ips),
            uniq_ips=uniq,
            p50_ms=score.p50_ms,
            p95_ms=score.p95_ms,
            jitter=score.jitter,
            success_ratio=score.success_ratio,
            grade=score.grade,
            control_ok=ctrl_ok,
            checked_at=now,
        )


class StickyLeaseEngine:
    """
    Provides VPN-like session pinning on top of a healthy pre-verified pool.
    - Reuses the session's active lease immediately (0ms probe overhead!) until TTL, max_uses,
      or an explicit failure breaks it.
    - Separates transport failures (`CircuitBreakerGuard`) from content rejection (`provider_compat`).
    """

    def __init__(
        self,
        *,
        lease_ttl_sec: float = 900.0,
        max_uses_per_lease: int = 4,
        min_warm_standby: int = 6,
        max_node_age_sec: float = 1800.0,
        clock_fn: Callable[[], float] = time.time,
        breaker: Optional[CircuitBreakerGuard] = None,
        diagnostic: Optional[ControlPlaneDiagnosticGuard] = None,
        exit_guard: Optional[QuotaAndExitIpGuard] = None,
    ) -> None:
        self.max_node_age_sec = max(60.0, float(max_node_age_sec))
        self._pybreaker_map: Dict[str, pybreaker.CircuitBreaker] = {}
        self.lease_ttl_sec = max(10.0, float(lease_ttl_sec))
        self.max_uses_per_lease = max(1, int(max_uses_per_lease))
        self.min_warm_standby = max(1, int(min_warm_standby))
        self._clock = clock_fn
        self.breaker = breaker or CircuitBreakerGuard(clock_fn=clock_fn)
        self.diagnostic = diagnostic or ControlPlaneDiagnosticGuard()
        self.exit_guard = exit_guard or QuotaAndExitIpGuard(clock_fn=clock_fn)

        self._lock = threading.Lock()
        self._warm_standby: List[ProxyNode] = []
        self._session_leases: Dict[Tuple[str, str], ProxyLease] = {}
        self._provider_blocked: Dict[Tuple[str, str], float] = {}
        self._refresh_lock = threading.Lock()
        self._refresh_in_progress = False
        self._last_refresh_at = 0.0

    def seed_standby(self, nodes: Iterable[ProxyNode]) -> int:
        with self._lock:
            by_url: Dict[str, ProxyNode] = {n.url: n for n in self._warm_standby}
            for n in nodes:
                if n and n.url:
                    by_url[n.url] = n
            grade_ord = {"ELITE": 0, "GOOD": 1, "USABLE": 2, "UNVERIFIED": 3, "POOR": 4}
            ranked = sorted(
                by_url.values(),
                key=lambda x: (grade_ord.get(x.grade, 3), x.p95_ms or 99999.0, 0 if "@" in x.url else 1),
            )
            self._warm_standby = ranked
            return len(self._warm_standby)

    def _is_node_fresh(self, node: ProxyNode, now: float, *, max_age_ratio: float = 1.0) -> bool:
        """Return False when cached node verification age exceeds TTL * ratio; unverified nodes (verified_at==0) stay usable."""
        vt = float(getattr(node, "verified_at", 0.0) or 0.0)
        if vt <= 0.0:
            return True
        max_age = max(30.0, float(self.max_node_age_sec) * max(0.1, float(max_age_ratio)))
        return (float(now) - vt) < max_age

    def prune_stale(self, *, max_age_ratio: float = 1.0) -> int:
        """Remove expired verified_at nodes from standby and invalidate matching expired leases."""
        now = self._clock()
        with self._lock:
            kept: List[ProxyNode] = []
            removed_urls: Set[str] = set()
            for n in self._warm_standby:
                if self._is_node_fresh(n, now, max_age_ratio=max_age_ratio):
                    kept.append(n)
                else:
                    removed_urls.add(n.url)
            self._warm_standby = kept
            if removed_urls:
                for sk, lease in list(self._session_leases.items()):
                    if lease.proxy_url in removed_urls:
                        lease.termination_reason = "node_verified_at_expired"
                        self._session_leases.pop(sk, None)
            return len(removed_urls)

    def block_provider_node(self, provider_key: str, proxy_url: str, cooldown_sec: float = 86400.0) -> None:
        """Isolate a proxy URL for a single provider (e.g., 24h for Capriole) without poisoning global health."""
        now = self._clock()
        until = now + max(1.0, float(cooldown_sec))
        with self._lock:
            prev = float(self._provider_blocked.get((provider_key, proxy_url), 0.0) or 0.0)
            self._provider_blocked[(provider_key, proxy_url)] = max(prev, until)
            for sk, lease in list(self._session_leases.items()):
                if lease.provider_key == provider_key and lease.proxy_url == proxy_url:
                    lease.termination_reason = "provider_isolated"
                    self._session_leases.pop(sk, None)

    def cool_node(self, proxy_url: str, cooldown_sec: float = 300.0) -> None:
        """Apply in-memory cooldown on a warm standby node and drop its active leases immediately."""
        if not proxy_url:
            return
        until = self._clock() + max(1.0, float(cooldown_sec))
        with self._lock:
            for n in self._warm_standby:
                if n.url == proxy_url:
                    n.cooldown_until = max(float(n.cooldown_until or 0.0), until)
            for sk, lease in list(self._session_leases.items()):
                if lease.proxy_url == proxy_url:
                    lease.termination_reason = "node_cooled"
                    self._session_leases.pop(sk, None)

    def warm_count(self, provider_key: str = "default", *, max_age_ratio: float = 1.0) -> int:
        now = self._clock()
        with self._lock:
            cnt = 0
            for n in self._warm_standby:
                if not self._is_node_fresh(n, now, max_age_ratio=max_age_ratio):
                    continue
                if n.cooldown_until > now:
                    continue
                if self._provider_blocked.get((provider_key, n.url), 0.0) > now:
                    continue
                if self.breaker.allow_request(n.url):
                    cnt += 1
            return cnt

    def _is_provider_blocked(self, provider_key: str, proxy_url: str, now: float) -> bool:
        return self._provider_blocked.get((provider_key, proxy_url), 0.0) > now

    def _block_for_provider(self, provider_key: str, proxy_url: str, cooldown_sec: float) -> None:
        self._provider_blocked[(provider_key, proxy_url)] = self._clock() + max(1.0, float(cooldown_sec))

    def acquire_lease(
        self,
        *,
        session_key: str,
        provider_key: str = "default",
        exclude_urls: Optional[Set[str]] = None,
        candidate_loader: Optional[Callable[[], List[ProxyNode]]] = None,
    ) -> Optional[ProxyLease]:
        now = self._clock()
        ex = exclude_urls or set()
        sk = (session_key or "__default__").strip() or "__default__"
        pk = (provider_key or "default").strip() or "default"

        # 1. Fast VPN-like path: reuse healthy Sticky Lease on the same session in 0ms
        with self._lock:
            existing = self._session_leases.get((pk, sk))
            if existing and existing.proxy_url not in ex and existing.is_valid(now):
                if not self._is_provider_blocked(pk, existing.proxy_url, now):
                    if self.breaker.allow_request(existing.proxy_url):
                        return existing
            if existing and (not existing.is_valid(now) or existing.proxy_url in ex):
                self._session_leases.pop((pk, sk), None)

            chosen = self._pick_from_standby_unlocked(pk, ex, now)
            if chosen is not None:
                lease = ProxyLease(
                    lease_id=uuid.uuid4().hex[:12],
                    session_key=sk,
                    provider_key=pk,
                    proxy_url=chosen.url,
                    exit_ip=chosen.exit_ip or self.exit_guard.get_exit_ip(chosen.url),
                    acquired_at=now,
                    expires_at=now + self.lease_ttl_sec,
                    uses_count=0,
                    max_uses=self.max_uses_per_lease,
                    sticky=True,
                )
                self._session_leases[(pk, sk)] = lease
                return lease

        # 2. Standby exhausted -> Single-Flight load/refresh without blocking duplicates
        if candidate_loader is not None:
            fresh_nodes = self._single_flight_load(candidate_loader)
            if fresh_nodes:
                self.seed_standby(fresh_nodes)
            with self._lock:
                chosen = self._pick_from_standby_unlocked(pk, ex, self._clock())
                if chosen is not None:
                    cur = self._clock()
                    lease = ProxyLease(
                        lease_id=uuid.uuid4().hex[:12],
                        session_key=sk,
                        provider_key=pk,
                        proxy_url=chosen.url,
                        exit_ip=chosen.exit_ip or self.exit_guard.get_exit_ip(chosen.url),
                        acquired_at=cur,
                        expires_at=cur + self.lease_ttl_sec,
                        uses_count=0,
                        max_uses=self.max_uses_per_lease,
                        sticky=True,
                    )
                    self._session_leases[(pk, sk)] = lease
                    return lease
        return None

    def _pick_from_standby_unlocked(self, provider_key: str, ex: Set[str], now: float) -> Optional[ProxyNode]:
        active_leased_urls = {
            ls.proxy_url
            for (pk, _sk), ls in self._session_leases.items()
            if pk == provider_key and ls.is_valid(now)
        }
        # Prefer unleased standby node first, then allow shared reuse among healthy nodes
        for pass_unleased_only in (True, False):
            for node in self._warm_standby:
                if node.url in ex:
                    continue
                if not self._is_node_fresh(node, now, max_age_ratio=1.0):
                    continue
                if node.cooldown_until > now:
                    continue
                if pass_unleased_only and node.url in active_leased_urls:
                    continue
                if self._is_provider_blocked(provider_key, node.url, now):
                    continue
                if not self.breaker.allow_request(node.url):
                    continue
                return node
        return None

    def _single_flight_load(self, candidate_loader: Callable[[], List[ProxyNode]]) -> List[ProxyNode]:
        # Coalesce concurrent cold-pool refreshes cleanly (true 1-flight protection)
        with self._refresh_lock:
            now = self._clock()
            with self._lock:
                already_warm = any(self._is_node_fresh(n, now, max_age_ratio=1.0) for n in self._warm_standby)
            if already_warm and (now - self._last_refresh_at) < 5.0:
                return []
            self._refresh_in_progress = True
            try:
                res = candidate_loader() or []
                self._last_refresh_at = self._clock()
                return res
            finally:
                self._refresh_in_progress = False

    def trigger_warm_standby_async(
        self,
        candidate_loader: Callable[[], List[ProxyNode]],
        *,
        provider_key: str = "default",
        max_age_ratio: float = 0.72,
    ) -> bool:
        """Non-blocking background pre-warmer triggering before cache expiry (default 0.72 * TTL)."""
        self.prune_stale(max_age_ratio=1.0)
        if self.warm_count(provider_key, max_age_ratio=max_age_ratio) >= self.min_warm_standby:
            return False
        if not self._refresh_lock.acquire(blocking=False):
            return False

        def _worker() -> None:
            try:
                self._refresh_in_progress = True
                nodes = candidate_loader() or []
                if nodes:
                    self.seed_standby(nodes)
                self._last_refresh_at = self._clock()
            except Exception:
                pass
            finally:
                self._refresh_in_progress = False
                self._refresh_lock.release()

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def report_outcome(
        self,
        lease: ProxyLease,
        *,
        success: bool,
        raw_error: str = "",
        observed_exit_ip: Optional[str] = None,
        control_probe_fn: Optional[Callable[[str], Tuple[bool, Optional[str]]]] = None,
        content_rejection_cooldown_sec: float = 90.0,
        quota_cooldown_sec: float = 86400.0,
    ) -> FailureReason:
        now = self._clock()
        if success:
            with self._lock:
                lease.uses_count += 1
                if observed_exit_ip and not self.exit_guard.verify_exit_ip(lease.proxy_url, observed_exit_ip, strict_sticky=True):
                    lease.termination_reason = FailureReason.EXIT_IP_CHANGED.value
                    self._session_leases.pop((lease.provider_key, lease.session_key), None)
                    return FailureReason.EXIT_IP_CHANGED
                if not lease.is_valid(now):
                    # Natural lease completion (quota/TTL reached): keep proxy healthy, advance cleanly on next turn
                    lease.termination_reason = "lease_quota_rotated"
                    self._session_leases.pop((lease.provider_key, lease.session_key), None)
            self.breaker.record_success(lease.proxy_url)
            self.exit_guard.record_content_rejection_streak(lease.provider_key, is_content_rejection=False)
            return FailureReason.OK

        reason, verdict, ctrl_ok, e_ip = self.diagnostic.diagnose_failure(
            lease.proxy_url,
            raw_error,
            control_probe_fn=control_probe_fn,
        )
        if e_ip:
            self.exit_guard.verify_exit_ip(lease.proxy_url, e_ip, strict_sticky=False)

        with self._lock:
            lease.termination_reason = reason.value
            cur_ls = self._session_leases.get((lease.provider_key, lease.session_key))
            if cur_ls and cur_ls.lease_id == lease.lease_id:
                self._session_leases.pop((lease.provider_key, lease.session_key), None)

            if reason == FailureReason.CONTENT_REJECTED and ctrl_ok is True:
                # Proxy is alive (`control_ok=True`)! Isolate briefly ONLY for this provider, do NOT trip network breaker
                self._block_for_provider(lease.provider_key, lease.proxy_url, content_rejection_cooldown_sec)
                self.exit_guard.record_content_rejection_streak(lease.provider_key, is_content_rejection=True)
                return reason

            if reason == FailureReason.QUOTA_EXHAUSTED:
                self._block_for_provider(lease.provider_key, lease.proxy_url, quota_cooldown_sec)
                return reason

            if reason == FailureReason.HTTP_UPSTREAM_ERROR and ctrl_ok is True:
                self._block_for_provider(lease.provider_key, lease.proxy_url, content_rejection_cooldown_sec)
                return reason

        # Real network/proxy/dead failure -> trip transport circuit breaker immediately
        self.breaker.record_transport_failure(lease.proxy_url, reason)
        return reason

    def stats(self, provider_key: str = "default") -> Dict[str, Any]:
        now = self._clock()
        with self._lock:
            active_leases = sum(1 for (pk, _), l in self._session_leases.items() if pk == provider_key and l.is_valid(now))
            standby_urls = [n.url for n in self._warm_standby]
        healthy = sum(1 for u in standby_urls if self.breaker.get_state(u) == CircuitState.CLOSED)
        open_c = sum(1 for u in standby_urls if self.breaker.get_state(u) == CircuitState.OPEN)
        return {
            "standby_total": len(standby_urls),
            "standby_healthy": healthy,
            "circuit_open": open_c,
            "active_sticky_leases": active_leases,
            "warm_available": self.warm_count(provider_key),
        }


__all__ = [
    "CircuitBreakerGuard",
    "CircuitState",
    "ControlPlaneDiagnosticGuard",
    "FailureReason",
    "ProbeReport",
    "ProbeVerdict",
    "ProxyLease",
    "ProxyNode",
    "ProxyScore",
    "QualityThresholds",
    "QuotaAndExitIpGuard",
    "StagedVerificationEngine",
    "StickyLeaseEngine",
    "is_private_or_loopback_host",
    "percentile_linear",
]


# =============================================================================
# 4. REAL OSS HELPERS (`pybreaker`, `tenacity`, `proxywhirl`)
# =============================================================================

class PyBreakerNodeGuard:
    """Per-node CircuitBreaker backed directly by `pybreaker.CircuitBreaker`."""

    def __init__(self, *, fail_max: int = 2, reset_timeout: int = 45) -> None:
        self.fail_max = max(1, int(fail_max))
        self.reset_timeout = max(1, int(reset_timeout))
        self._lock = threading.Lock()
        self._breakers: Dict[str, pybreaker.CircuitBreaker] = {}

    def breaker_for(self, key: str) -> pybreaker.CircuitBreaker:
        with self._lock:
            cb = self._breakers.get(key)
            if cb is None:
                cb = pybreaker.CircuitBreaker(
                    fail_max=self.fail_max,
                    reset_timeout=self.reset_timeout,
                    name=str(key)[-32:],
                )
                self._breakers[key] = cb
            return cb

    def state(self, key: str) -> str:
        return str(self.breaker_for(key).current_state)

    def allow_request(self, key: str) -> bool:
        return self.state(key).lower() != "open"

    def record_failure(self, key: str, reason: str = "transport_failure") -> str:
        cb = self.breaker_for(key)

        def _fail() -> None:
            raise RuntimeError(reason)

        try:
            cb.call(_fail)
        except (RuntimeError, pybreaker.CircuitBreakerError):
            pass
        return str(cb.current_state)

    def record_success(self, key: str) -> str:
        cb = self.breaker_for(key)
        try:
            cb.call(lambda: True)
        except pybreaker.CircuitBreakerError:
            cb.close()
        return str(cb.current_state)


def run_with_retry(
    fn: Callable[[], Any],
    *,
    attempts: int = 3,
    min_wait_sec: float = 0.05,
    max_wait_sec: float = 0.5,
    retry_exceptions: Tuple[type, ...] = (Exception,),
    retry_predicate: Optional[Callable[[BaseException], bool]] = None,
) -> Any:
    """Execute callable with Tenacity exponential-jitter retries bounded by predicate and attempts."""

    def _should_retry(exc: BaseException) -> bool:
        if not isinstance(exc, retry_exceptions):
            return False
        if retry_predicate is not None:
            return bool(retry_predicate(exc))
        return True

    retrying = Retrying(
        stop=stop_after_attempt(max(1, int(attempts))),
        wait=wait_exponential_jitter(
            multiplier=max(0.01, float(min_wait_sec)),
            max=max(0.01, float(max_wait_sec)),
        ),
        retry=retry_if_exception(_should_retry),
        reraise=True,
    )
    return retrying(fn)


def proxywhirl_select_proxy(
    urls: Iterable[str],
    *,
    session_key: str = "__default__",
    failed_urls: Iterable[str] = (),
    prefer_socks5h: bool = True,
    latency_ms_map: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, Any]]:
    """In-process proxy selector backed by `proxywhirl.models.ProxyPool` and `SessionPersistenceStrategy`."""
    pool = WhirlProxyPool(name="inline_selector")
    lat_map = latency_ms_map or {}
    failed_whirl: Set[str] = set()
    for raw_f in failed_urls or ():
        s = str(raw_f or "").strip()
        if s.lower().startswith("socks5h://"):
            s = "socks5://" + s[len("socks5h://") :]
        if s:
            failed_whirl.add(s)

    url_to_id: Dict[str, str] = {}
    prefer_map: Dict[str, bool] = {}
    for raw in urls or ():
        s = str(raw or "").strip()
        if not s:
            continue
        is_5h = s.lower().startswith("socks5h://")
        whirl_url = ("socks5://" + s[len("socks5h://") :]) if is_5h else s
        prefer_map[whirl_url] = is_5h or prefer_socks5h
        p = WhirlProxy(url=whirl_url, source="file")
        ms_v = float(lat_map.get(s) or lat_map.get(whirl_url) or 0.0)
        if ms_v > 0.0:
            p.health_status = HealthStatus.HEALTHY
            p.ema_response_time_ms = ms_v
            p.latency_ms = ms_v
        pool.add_proxy(p)
        url_to_id[whirl_url] = str(p.id)

    if pool.size == 0:
        return None

    strategy = SessionPersistenceStrategy(max_sessions=256, auto_cleanup_threshold=64)
    strategy.configure(StrategyConfig(session_stickiness_duration_seconds=900))
    strategy._fallback_strategy = PerformanceBasedStrategy(exploration_count=2)

    failed_ids = [url_to_id[u] for u in failed_whirl if u in url_to_id]
    ctx = SelectionContext(session_id=session_key or "__default__", failed_proxy_ids=failed_ids)
    try:
        chosen = strategy.select(pool, ctx)
    except ProxyPoolEmptyError:
        return None

    w_url = str(chosen.url)
    out_url = (
        ("socks5h://" + w_url[len("socks5://") :])
        if (prefer_map.get(w_url, prefer_socks5h) and w_url.lower().startswith("socks5://"))
        else w_url
    )
    return {
        "proxy_url": out_url,
        "whirl_url": w_url,
        "proxy_id": str(chosen.id),
        "ema_ms": chosen.ema_response_time_ms,
    }


@dataclass
class StageTrace:
    """Per-attempt stage timing & request-acceptance trace comparing OK vs FAILED proxy runs."""

    attempt_idx: int
    proxy_masked: str
    model: str
    prompt_chars: int = 0
    t_lease_ms: float = 0.0
    t_preflight_ms: float = 0.0
    preflight_status: str = "skipped_fresh"
    t_headers_ms: Optional[float] = None
    t_first_signal_ms: Optional[float] = None
    t_first_text_ms: Optional[float] = None
    t_total_ms: float = 0.0
    request_accepted: bool = False
    outcome: str = "ok"
    error_detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PreFlightSpeedGuard:
    """
    Lightweight pre-send proxy speed & liveness gate with fresh-grace bypass for Sticky Leases.
    Catches sudden proxy degradation right before sending without slowing back-to-back sticky turns.
    """

    def __init__(
        self,
        *,
        fresh_grace_sec: float = 45.0,
        max_acceptable_ms: float = 3500.0,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.fresh_grace_sec = max(0.0, float(fresh_grace_sec))
        self.max_acceptable_ms = max(50.0, float(max_acceptable_ms))
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._last_ok_at: Dict[str, float] = {}

    def mark_live_ok(self, proxy_url: str) -> None:
        if not proxy_url:
            return
        with self._lock:
            self._last_ok_at[proxy_url] = self._clock()

    def invalidate(self, proxy_url: str) -> None:
        if not proxy_url:
            return
        with self._lock:
            self._last_ok_at.pop(proxy_url, None)

    def check(
        self,
        proxy_url: str,
        probe_fn: Callable[[str], Tuple[bool, float, str]],
    ) -> Tuple[bool, str, float, str]:
        now = self._clock()
        with self._lock:
            last_ok = float(self._last_ok_at.get(proxy_url, 0.0) or 0.0)
        if last_ok > 0.0 and (now - last_ok) < self.fresh_grace_sec:
            return True, "skipped_fresh", 0.0, ""
        try:
            ok, ms, err = probe_fn(proxy_url)
        except Exception as exc:
            return False, "failed", 0.0, str(exc)[:120]
        ms_val = max(0.0, float(ms))
        detail = str(err or "").strip()[:140]
        if not ok:
            low_d = detail.lower()
            if "http 403" in low_d:
                status = "http_403"
            elif "http 429" in low_d:
                status = "http_429"
            else:
                status = "failed"
            return False, status, ms_val, detail
        if ms_val > self.max_acceptable_ms:
            return False, "slow", ms_val, f"latency {ms_val:.0f}ms > {self.max_acceptable_ms:.0f}ms"
        self.mark_live_ok(proxy_url)
        return True, "ok", ms_val, detail

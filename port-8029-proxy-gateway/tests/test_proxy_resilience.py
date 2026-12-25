"""
Comprehensive Unit + Contract + Chaos Test Suite for Shared Proxy Resilience Core & Capriole Pool.
Covers:
1. CircuitBreakerGuard state transitions (CLOSED -> OPEN -> HALF_OPEN -> CLOSED / backoff) via ClockPort
2. StagedVerificationEngine S1..S5 (`LIVE != GOOD` speed + jitter + exit-IP consistency)
3. ControlPlaneDiagnosticGuard (separating `CONTENT_REJECTED` with `control_ok=True` from `PROXY_DEAD`)
4. StickyLeaseEngine VPN-like session pinning (0ms reuse across N turns + clean quota rotation + thundering-herd safety)
5. OptionalProxySelector (`Shelby` / `Doko` / `AgentClub`) + `CaprioleProxyPool` integration contract
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import threading
import time

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_GATEWAY_DIR = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_GATEWAY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_bridge_core import (  # noqa: E402
    CircuitBreakerGuard,
    CircuitState,
    ControlPlaneDiagnosticGuard,
    FailureReason,
    OptionalProxySelector,
    ProbeReport,
    ProbeVerdict,
    ProxyLease,
    ProxyNode,
    QualityThresholds,
    StagedVerificationEngine,
    StickyLeaseEngine,
)
try:
    from capriole_runtime.config import ConfigManager  # noqa: E402
    from capriole_runtime.proxy_pool import CaprioleProxyPool  # noqa: E402
    _HAS_CAPRIOLE_RUNTIME = True
except ImportError:
    ConfigManager = None  # type: ignore[assignment]
    CaprioleProxyPool = None  # type: ignore[assignment]
    _HAS_CAPRIOLE_RUNTIME = False


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, sec: float) -> None:
        self.now += float(sec)


def test_circuit_breaker_lifecycle_with_backoff() -> None:
    clk = FakeClock(1000.0)
    cb = CircuitBreakerGuard(failure_threshold=2, cooldown_base_sec=30.0, cooldown_cap_sec=120.0, clock_fn=clk)
    px = "socks5h://u:p@1.2.3.4:1080"

    assert cb.get_state(px) == CircuitState.CLOSED
    assert cb.allow_request(px) is True

    # 1st failure stays CLOSED
    assert cb.record_transport_failure(px, FailureReason.TRANSPORT_TIMEOUT) == CircuitState.CLOSED
    assert cb.allow_request(px) is True

    # 2nd failure trips OPEN for 30s
    assert cb.record_transport_failure(px, FailureReason.TRANSPORT_TIMEOUT) == CircuitState.OPEN
    assert cb.allow_request(px) is False

    # Still blocked at +20s, transitions to HALF_OPEN at +30s (permits 1 probe only!)
    clk.advance(20.0)
    assert cb.allow_request(px) is False
    clk.advance(11.0)
    assert cb.get_state(px) == CircuitState.HALF_OPEN
    assert cb.allow_request(px) is True
    assert cb.allow_request(px) is False  # Concurrent 2nd request blocked while probe in flight

    # Probe fails -> exponential backoff to 60s
    assert cb.record_transport_failure(px, FailureReason.TLS_OR_CONNECT_ERROR) == CircuitState.OPEN
    snap = cb.snapshot(px)
    assert snap["opened_count"] == 2
    clk.advance(40.0)
    assert cb.allow_request(px) is False
    clk.advance(21.0)
    assert cb.allow_request(px) is True

    # Probe succeeds -> CLOSED cleanly
    assert cb.record_success(px) == CircuitState.CLOSED
    assert cb.snapshot(px)["failures"] == 0


def test_staged_verification_rejects_high_latency_and_private_ips() -> None:
    eng = StagedVerificationEngine()
    assert eng.validate_syntax("http://127.0.0.1:8080")[0] is False
    assert eng.validate_syntax("socks5h://192.168.1.5:1080")[0] is False
    assert eng.validate_syntax("socks5h://DVS1:pass@146.71.100.14:19395")[0] is True

    # k=3 fast consistent samples -> ELITE
    r_fast = eng.verify_proxy(
        "socks5h://DVS1:pass@146.71.100.14:19395",
        lambda _u: 2400.0,
        control_probe_fn=lambda _u: (True, "51.235.164.94"),
        samples_k=3,
        thresholds=QualityThresholds(elite_p95_ms=4000.0, good_p95_ms=7000.0),
    )
    assert isinstance(r_fast, ProbeReport)
    assert r_fast.verdict == ProbeVerdict.HEALTHY
    assert r_fast.grade == "ELITE"
    assert r_fast.uniq_ips == 1

    # 1/3 success -> LIVE != GOOD -> POOR + DEAD verdict
    calls = iter([1800.0, None, None])
    r_flaky = eng.verify_proxy(
        "socks5h://1.1.1.1:4145",
        lambda _u: next(calls),
        control_probe_fn=lambda _u: (False, None),
        samples_k=3,
    )
    assert r_flaky.grade == "POOR"
    assert r_flaky.verdict == ProbeVerdict.DEAD

    # Rotating exit IP during verification -> DEGRADED + EXIT_IP_CHANGED
    rot_ips = iter([(True, "1.1.1.1"), (True, "2.2.2.2")])
    r_rot = eng.verify_proxy(
        "socks5h://rot:p@4.5.6.7:9000",
        lambda _u: 1900.0,
        control_probe_fn=lambda _u: next(rot_ips),
        samples_k=2,
    )
    assert r_rot.verdict == ProbeVerdict.DEGRADED
    assert r_rot.reason == FailureReason.EXIT_IP_CHANGED
    assert r_rot.uniq_ips == 2


def test_control_plane_protects_healthy_proxy_on_content_rejection() -> None:
    clk = FakeClock(2000.0)
    eng = StickyLeaseEngine(lease_ttl_sec=600.0, max_uses_per_lease=4, clock_fn=clk)
    n1 = ProxyNode(url="socks5h://DVS_A:p@146.71.100.14:19395", grade="ELITE", p95_ms=2500.0)
    n2 = ProxyNode(url="socks5h://DVS_B:p@146.71.100.14:20219", grade="ELITE", p95_ms=2700.0)
    eng.seed_standby([n1, n2])

    lease = eng.acquire_lease(session_key="ses_1", provider_key="capriole")
    assert lease is not None and lease.proxy_url == n1.url

    # Chaos 1: `guest_warning` hits, but control_probe_fn (ipify) shows tunnel is ALIVE!
    reason = eng.report_outcome(
        lease,
        success=False,
        raw_error="provider_blocked: guest_warning: marked suspicious",
        control_probe_fn=lambda _u: (True, "51.235.164.94"),
        content_rejection_cooldown_sec=60.0,
    )
    assert reason == FailureReason.CONTENT_REJECTED
    # Critical proof: Network CircuitBreaker MUST stay CLOSED (proxy was NOT burned!)
    assert eng.breaker.get_state(n1.url) == CircuitState.CLOSED

    # Next acquire on same provider picks n2 while n1 rests briefly for 60s
    lease2 = eng.acquire_lease(session_key="ses_1", provider_key="capriole")
    assert lease2 is not None and lease2.proxy_url == n2.url

    # Different provider OR after 61s cooldown can reuse n1 cleanly!
    lease_other = eng.acquire_lease(session_key="ses_x", provider_key="doko")
    assert lease_other is not None and lease_other.proxy_url == n1.url
    clk.advance(61.0)
    assert eng._is_provider_blocked("capriole", n1.url, clk()) is False

    # Chaos 2: Genuine transport timeout DOES trip circuit breaker when repeated twice
    eng.report_outcome(lease2, success=False, raw_error="curl: (28) Operation too slow")
    assert eng.breaker.get_state(n2.url) == CircuitState.CLOSED
    l2_retry = ProxyLease(lease_id="x", session_key="s2", provider_key="capriole", proxy_url=n2.url)
    eng.report_outcome(l2_retry, success=False, raw_error="curl: (35) SSL_connect failed")
    assert eng.breaker.get_state(n2.url) == CircuitState.OPEN


def test_sticky_vpn_like_session_reuse_and_quota_rotation() -> None:
    clk = FakeClock(3000.0)
    eng = StickyLeaseEngine(lease_ttl_sec=600.0, max_uses_per_lease=3, min_warm_standby=2, clock_fn=clk)
    p1 = ProxyNode(url="socks5h://DVS_1:p@146.71.100.8:12223", exit_ip="51.235.164.94", grade="ELITE", p95_ms=2200.0)
    p2 = ProxyNode(url="socks5h://DVS_2:p@146.71.100.8:29003", exit_ip="122.60.19.78", grade="ELITE", p95_ms=2400.0)
    eng.seed_standby([p1, p2])

    # Turns 1..3 on ses_alpha stay pinned to p1 (`lease_id` identical = 0ms reuse!)
    l1 = eng.acquire_lease(session_key="ses_alpha", provider_key="capriole")
    assert l1 is not None and l1.proxy_url == p1.url
    assert eng.report_outcome(l1, success=True, observed_exit_ip="51.235.164.94") == FailureReason.OK

    l2 = eng.acquire_lease(session_key="ses_alpha", provider_key="capriole")
    assert l2 is not None and l2.lease_id == l1.lease_id and l2.proxy_url == p1.url
    assert eng.report_outcome(l2, success=True, observed_exit_ip="51.235.164.94") == FailureReason.OK

    l3 = eng.acquire_lease(session_key="ses_alpha", provider_key="capriole")
    assert l3 is not None and l3.lease_id == l1.lease_id
    assert eng.report_outcome(l3, success=True, observed_exit_ip="51.235.164.94") == FailureReason.OK

    # Turn 4: lease reached max_uses=3 -> rotates cleanly to p2 from warm standby!
    l4 = eng.acquire_lease(session_key="ses_alpha", provider_key="capriole")
    assert l4 is not None and l4.lease_id != l1.lease_id

    # Chaos: Exit IP changed mid-lease -> immediately terminated as EXIT_IP_CHANGED
    r_ip = eng.report_outcome(l4, success=True, observed_exit_ip="9.9.9.9")
    assert r_ip == FailureReason.EXIT_IP_CHANGED
    assert l4.termination_reason == FailureReason.EXIT_IP_CHANGED.value


def test_single_flight_and_optional_proxy_selector_contract() -> None:
    eng = StickyLeaseEngine()
    load_calls = 0
    lock = threading.Lock()

    def slow_loader():
        nonlocal load_calls
        time.sleep(0.05)
        with lock:
            load_calls += 1
        return [ProxyNode(url="socks5h://fast:1@146.71.100.14:50874", grade="ELITE", p95_ms=2100.0)]

    results = []
    threads = [
        threading.Thread(target=lambda i=i: results.append(eng.acquire_lease(session_key=f"s{i}", provider_key="capriole", candidate_loader=slow_loader)))
        for i in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(r is not None for r in results)
    # After 1st thread seeds standby, queued threads hit warm standby with exact single-flight coalescing
    assert load_calls == 1 and eng.stats("capriole")["standby_total"] == 1

    # OptionalProxySelector contract for Shelby/Doko/AgentClub
    with tempfile.TemporaryDirectory() as td:
        sel = OptionalProxySelector(pathlib.Path(td))
        cfg = {"mode": "custom_list", "custom_proxies": ["146.71.100.14:19395:user1:pass1", "146.71.100.14:20219:user2:pass2"]}
        picked_1 = sel.pick(cfg, session_key="doko_ses_1", provider_key="doko")
        picked_2 = sel.pick(cfg, session_key="doko_ses_1", provider_key="doko")
        assert picked_1 == picked_2 and picked_1 is not None and picked_1.startswith("http://user1:pass1@")

    # Verify CaprioleProxyPool exposes StickyLeaseEngine contracts cleanly
    if _HAS_CAPRIOLE_RUNTIME:
        pool = CaprioleProxyPool(ConfigManager(_GATEWAY_DIR / "capriole_bridge_config.json"))
        st = pool.lease_engine.stats("capriole")
        assert {"standby_total", "standby_healthy", "circuit_open", "active_sticky_leases", "warm_available"}.issubset(st.keys())


def test_expired_verified_at_triggers_prewarm() -> None:
    now_box = [10_000.0]
    engine = StickyLeaseEngine(
        lease_ttl_sec=900.0,
        max_uses_per_lease=4,
        min_warm_standby=2,
        max_node_age_sec=1800.0,
        clock_fn=lambda: now_box[0],
    )
    stale_time = now_box[0] - 1000.0  # age = 1000s (fresh under 1800s)
    n1 = ProxyNode(url="socks5h://u1:p1@10.1.0.1:1001", grade="ELITE", p95_ms=900.0, verified_at=stale_time)
    n2 = ProxyNode(url="socks5h://u2:p2@10.1.0.2:1002", grade="ELITE", p95_ms=1100.0, verified_at=stale_time)
    engine.seed_standby([n1, n2])
    assert engine.warm_count("capriole", max_age_ratio=1.0) == 2

    # Advance to age=1350s (> 0.72 * 1800 = 1296s) -> prewarm threshold reached before expiry cliff!
    now_box[0] = stale_time + 1350.0
    assert engine.warm_count("capriole", max_age_ratio=0.72) == 0
    assert engine.warm_count("capriole", max_age_ratio=1.0) == 2

    lease = engine.acquire_lease(session_key="ses_age", provider_key="capriole")
    assert lease is not None

    # Advance past 1800s TTL -> warm_count=0, prune_stale cleans _session_leases, and prewarmer triggers!
    now_box[0] = stale_time + 1850.0
    assert engine.warm_count("capriole", max_age_ratio=1.0) == 0
    removed = engine.prune_stale(max_age_ratio=1.0)
    assert removed == 2
    assert lease.termination_reason == "node_verified_at_expired"

    triggered = engine.trigger_warm_standby_async(
        lambda: [
            ProxyNode(url="socks5h://u3:p3@10.1.0.3:1003", grade="ELITE", p95_ms=700.0, verified_at=now_box[0]),
            ProxyNode(url="socks5h://u4:p4@10.1.0.4:1004", grade="ELITE", p95_ms=800.0, verified_at=now_box[0]),
        ],
        provider_key="capriole",
        max_age_ratio=0.72,
    )
    assert triggered is True
    deadline = time.time() + 2.0
    while engine.warm_count("capriole", max_age_ratio=0.72) < 2 and time.time() < deadline:
        time.sleep(0.02)
    assert engine.warm_count("capriole", max_age_ratio=0.72) == 2


def test_concurrent_single_flight_refresh() -> None:
    now_val = time.time()
    engine = StickyLeaseEngine(max_node_age_sec=1800.0, min_warm_standby=2)
    # Seed expired nodes to confirm single-flight refresh ignores stale nodes
    engine.seed_standby([
        ProxyNode(url="socks5h://old:p@10.2.0.1:1001", grade="ELITE", p95_ms=800.0, verified_at=now_val - 3600.0),
    ])

    call_count = 0
    call_lock = threading.Lock()
    barrier = threading.Barrier(10)
    leases: List[Optional[ProxyLease]] = []

    def _loader() -> List[ProxyNode]:
        nonlocal call_count
        with call_lock:
            call_count += 1
        time.sleep(0.08)
        cur = time.time()
        return [
            ProxyNode(url=f"socks5h://u{i}:p@10.2.0.{i}:200{i}", grade="ELITE", p95_ms=500.0 + i, verified_at=cur)
            for i in range(1, 5)
        ]

    def _worker(idx: int) -> None:
        barrier.wait()
        ls = engine.acquire_lease(
            session_key=f"conc_{idx}",
            provider_key="capriole",
            candidate_loader=_loader,
        )
        with call_lock:
            leases.append(ls)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(leases) == 10
    assert all(ls is not None and "10.2.0." in ls.proxy_url for ls in leases)
    assert call_count == 1


def test_github_tools_and_proxywhirl_gateway_live() -> None:
    from fastapi.testclient import TestClient
    from shared_bridge_core import OptionalProxySelector, PyBreakerNodeGuard, proxywhirl_select_proxy, run_with_retry
    from proxywhirl_gateway import GatewayEngine, create_gateway_app

    # 1. Real PyBreakerNodeGuard
    guard = PyBreakerNodeGuard(fail_max=2, reset_timeout=45)
    assert guard.allow_request("n1") is True
    guard.record_failure("n1")
    guard.record_failure("n1")
    assert guard.allow_request("n1") is False

    # 2. Real Tenacity run_with_retry (transient succeeds on 3rd; non-retryable predicate stops at 1)
    tries = {"n": 0}

    def _flaky() -> str:
        tries["n"] += 1
        if tries["n"] < 3:
            raise ConnectionError("transient")
        return "ok_3"

    assert run_with_retry(_flaky, attempts=4, min_wait_sec=0.01, max_wait_sec=0.02) == "ok_3"
    assert tries["n"] == 3

    non_retry_tries = {"n": 0}

    def _content_err() -> None:
        non_retry_tries["n"] += 1
        raise RuntimeError("content_suspected_2x")

    try:
        run_with_retry(
            _content_err,
            attempts=3,
            min_wait_sec=0.01,
            retry_predicate=lambda e: "content_suspected" not in str(e),
        )
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
    assert non_retry_tries["n"] == 1

    # 3. Real ProxyWhirl selector helper
    picked = proxywhirl_select_proxy(
        ["socks5h://u1:p1@1.1.1.1:1080", "socks5h://u2:p2@2.2.2.2:1080"],
        session_key="sel_1",
        failed_urls=["socks5h://u1:p1@1.1.1.1:1080"],
    )
    assert picked is not None and picked["proxy_url"] == "socks5h://u2:p2@2.2.2.2:1080"

    # 4. Isolated GatewayEngine TestClient: 24h provider isolation keeps other_provider healthy!
    eng = GatewayEngine(auto_load=False)
    eng.reload_proxies([
        {"url": "socks5h://ua:pa@11.11.11.1:2001", "ms": 300.0},
        {"url": "socks5h://ub:pb@11.11.11.2:2002", "ms": 400.0},
    ], replace=True)
    client = TestClient(create_gateway_app(eng))
    r_acq1 = client.post("/acquire", json={"session_key": "sA", "provider_key": "capriole"})
    assert r_acq1.status_code == 200
    px_first = r_acq1.json()["proxy_url"]
    r_rep = client.post(
        "/report",
        json={
            "proxy_url": px_first,
            "session_key": "sA",
            "provider_key": "capriole",
            "ok": False,
            "reason": "content_rejected",
            "cooldown_sec": 86400.0,
            "provider_only": True,
        },
    )
    assert r_rep.status_code == 200 and r_rep.json()["global_health"] == "healthy"
    r_acq2 = client.post("/acquire", json={"session_key": "sA", "provider_key": "capriole"})
    assert r_acq2.status_code == 200 and r_acq2.json()["proxy_url"] != px_first
    r_other = client.post(
        "/acquire",
        json={"session_key": "sB", "provider_key": "other_provider", "exclude_urls": [r_acq2.json()["proxy_url"]]},
    )
    assert r_other.status_code == 200 and r_other.json()["proxy_url"] == px_first

    # 5. Isolated GatewayEngine TestClient health + acquire (no live server on port 8029 needed)
    r_h = client.get("/health")
    assert r_h.status_code == 200
    h_body = r_h.json()
    assert h_body["status"] == "ok" and h_body["pool_size"] > 0
    r_acq_iso = client.post("/acquire", json={"session_key": "pytest_gw_iso", "provider_key": "capriole"})
    assert r_acq_iso.status_code == 200
    assert r_acq_iso.json()["proxy_url"].startswith(("socks5h://", "socks5://", "http://"))


def test_preflight_speed_guard_grace_slow_and_failed() -> None:
    from shared_bridge_core import PreFlightSpeedGuard, StageTrace

    now_box = [1000.0]
    guard = PreFlightSpeedGuard(fresh_grace_sec=45.0, max_acceptable_ms=3500.0, clock_fn=lambda: now_box[0])
    probes = {"n": 0}

    def _fast_ok(u: str):
        probes["n"] += 1
        return True, 420.0, ""

    ok1, st1, ms1, det1 = guard.check("socks5h://p1", _fast_ok)
    assert ok1 is True and st1 == "ok" and ms1 == 420.0 and det1 == "" and probes["n"] == 1

    # Within 45s fresh grace -> skips probe at 0ms
    now_box[0] = 1020.0
    ok2, st2, ms2, _ = guard.check("socks5h://p1", _fast_ok)
    assert ok2 is True and st2 == "skipped_fresh" and ms2 == 0.0 and probes["n"] == 1

    # After 45s -> re-probes; slow response rejected without caching ok
    now_box[0] = 1050.0
    ok3, st3, ms3, det3 = guard.check("socks5h://p1", lambda u: (True, 5200.0, ""))
    assert ok3 is False and st3 == "slow" and ms3 == 5200.0 and "5200" in det3

    # Failed probe rejected cleanly with preserved HTTP/network detail
    ok4, st4, _, det4 = guard.check("socks5h://p2", lambda u: (False, 120.0, "HTTP 403"))
    assert ok4 is False and st4 == "http_403" and det4 == "HTTP 403"

    ok5, st5, _, det5 = guard.check("socks5h://p3", lambda u: (False, 95.0, "HTTP 429"))
    assert ok5 is False and st5 == "http_429" and det5 == "HTTP 429"

    # StageTrace serialization contract
    st = StageTrace(attempt_idx=1, proxy_masked="1.2.3.4:1080", model="gpt-6.3", t_lease_ms=1.2, request_accepted=True)
    d = st.to_dict()
    assert d["proxy_masked"] == "1.2.3.4:1080" and d["request_accepted"] is True

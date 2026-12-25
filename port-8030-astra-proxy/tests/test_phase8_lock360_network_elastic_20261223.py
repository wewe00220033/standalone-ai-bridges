"""Offline tests for LOCK360 round 2A (2026-12-23): network blips, elastic reserve, last good candidates, turn status.

Nothing here opens a real connection: the line check, the stream, the feeds and :8029 are fakes. The incident of
10:31-10:33 is replayed against the real GatewayEngine, in this process and without a cache file.
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT.parent, ROOT.parent / 'port-8029-proxy-gateway'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from auth_registry import GUEST_APP_HEADERS, AuthContext  # noqa: E402
import capriole_wire  # noqa: E402
from capriole_wire import WireError  # noqa: E402
import custom_handler  # noqa: E402
import network_state  # noqa: E402
import proxy_refresher as pr  # noqa: E402
import turn_status  # noqa: E402

GW = "http://127.0.0.1:8029"
SID = "ses_d5e821ab9ffdOLGASxJx5tNoZD"
TIMEOUT = "Failed to perform, curl: (28) Connection timed out after 8002 milliseconds"
REFUSED = "Failed to perform, curl: (7) Failed to connect to 45.70.0.9 port 1080"
OK_EVENTS = (("http_200", None), ("text", "ok"), ("done", None))


def _with_login(user: str, host_port: str) -> str:
    """An invented address with a login. Put together here, so that no such address is written in this file."""
    return "http://" + ":".join((user, user + "P")) + "@" + host_port


class Line:
    """The local line: answers the first `down_checks` checks with nothing, then works."""

    def __init__(self) -> None:
        self.up = True
        self.down_checks = 0
        self.opened: List[Any] = []

    async def open(self, host: str, port: int) -> Any:
        self.opened.append((host, port))
        if not self.up or self.down_checks * 3 >= len(self.opened):
            raise OSError("network unreachable")
        return None, type("W", (), {"close": lambda self: None})()


@pytest.fixture(autouse=True)
def line(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for name in [n for n in os.environ if n.startswith(("CAPRIOLE_", "PROXY_", "PROXYWHIRL_"))]:
        monkeypatch.delenv(name)
    fake = Line()
    monkeypatch.setattr(network_state, "_open_connection", fake.open)
    monkeypatch.setattr(network_state, "POLL_INTERVAL_SEC", 0.02)
    monkeypatch.setenv("CAPRIOLE_TURN_STATUS_DIR", str(tmp_path / "turn_status"))
    monkeypatch.setenv("CAPRIOLE_CANDIDATES_FALLBACK_PATH", str(tmp_path / "fallback.json"))
    network_state.reset()
    pr._WORKERS.clear()
    monkeypatch.setattr(pr, "_FALLBACK_MEMORY", (0.0, []))
    monkeypatch.setattr(pr, "_SOURCE_STATE", {})
    for name, value in (("_LAST_REFRESH_AT", 0.0), ("_LAST_REFRESH_ADDED", 0), ("_CONSECUTIVE_ZERO_REFRESHES", 0),
                        ("_LAST_REFRESH_UNSCANNED", 0), ("_ELASTIC_ZERO_STREAK", 0), ("_ELASTIC_CALM_UNTIL", 0.0)):
        monkeypatch.setattr(capriole_wire, name, value)
    turn_status._OWNERS.clear()
    turn_status._SWEPT_DIRS.clear()
    turn_status._CURRENT.set(None)
    yield fake
    network_state.reset()


@pytest.fixture
def blip_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPRIOLE_NETWORK_BLIP_ENABLED", "1")


@pytest.fixture
def status_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("CAPRIOLE_TURN_STATUS_ENABLED", "1")
    return tmp_path / "turn_status"


class Gateway:
    """:8029 client stand-in that records what it is told."""

    base_url = GW

    def __init__(self, healthy: Optional[int] = None, usable: Optional[int] = None) -> None:
        self.last_healthy_count, self.last_usable_count = healthy, usable
        self.reports: List[Dict[str, Any]] = []
        self.blips = 0
        self.acquires = 0

    async def acquire(self, **_kw: Any) -> str:
        self.acquires += 1
        await asyncio.sleep(0)  # like a real HTTP call: other turns get to run
        return f"http://45.70.0.{self.acquires}:8080"

    async def report(self, **kw: Any) -> None:
        self.reports.append(kw)

    async def report_network_blip(self) -> None:
        self.blips += 1

    def reasons(self) -> List[str]:
        return [r["reason"] for r in self.reports]


def _stream(monkeypatch: pytest.MonkeyPatch, plan: Callable[[int], Any]) -> Dict[str, int]:
    """plan(n) for the n-th stream (from 1): an error text, or None for a good answer."""
    seen = {"n": 0}

    def stream(**kw: Any) -> None:
        seen["n"] += 1
        error = plan(seen["n"])
        for ev in OK_EVENTS if error is None else (error if isinstance(error, tuple) else (("exc", Exception(error)),)):
            kw["out_q"].put(ev)

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", stream)
    return seen


def _turn(gw: Any, **kw: Any) -> Any:
    ctx = AuthContext(mode="guest", headers=GUEST_APP_HEADERS, cookies={}, requires_proxy=True)
    kw = {"enable_auto_refresh": False, "idle_timeout_sec": 0.5, **kw}  # 0.5: no random pause between attempts
    return capriole_wire.call_capriole_guest_text(
        model_key="m", message="hi", history=[], auth_ctx=ctx, gateway=gw, stream_url="http://127.0.0.1:1/x", **kw)


async def _drain() -> None:
    while capriole_wire._LOW_WATERMARK_TASKS or capriole_wire._REFRESH_TASKS:
        await asyncio.gather(*capriole_wire._LOW_WATERMARK_TASKS, *capriole_wire._REFRESH_TASKS)
        await asyncio.sleep(0)


# ------------------------------------------------------------------------------------------------ the line check
def test_three_neutral_targets_and_never_capriole(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(network_state.targets()) == 3 and not any("capriole" in h for h, _p in network_state.targets())
    for bad in ("a.example:443,b.example:443,www.Capriole.ai:443", "a.example:443", "x,y,z", "a:1,b:2,c:99999"):
        monkeypatch.setenv("CAPRIOLE_NETWORK_CHECK_TARGETS", bad)
        assert network_state.targets() == network_state.DEFAULT_TARGETS
    monkeypatch.setenv("CAPRIOLE_NETWORK_CHECK_TARGETS", "a.example:443, b.example:80 ,c.example:8443")
    assert network_state.targets() == (("a.example", 443), ("b.example", 80), ("c.example", 8443))
    assert (network_state.CHECK_TIMEOUT_SEC, network_state.MAX_WAIT_SEC, network_state.SUSPICION_WINDOW_SEC) == (2.0, 25.0, 30.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("up, ok", [(3, True), (2, True), (1, False), (0, False)])
async def test_the_line_is_up_when_two_of_three_answer(blip_on, monkeypatch: pytest.MonkeyPatch, up: int, ok: bool) -> None:
    alive = {h for h, _p in network_state.targets()[:up]}

    async def opener(host: str, _port: int) -> Any:
        if host not in alive:
            await asyncio.sleep(30)  # silence, not a refusal
        return None, type("W", (), {"close": lambda self: None})()

    monkeypatch.setattr(network_state, "_open_connection", opener)
    monkeypatch.setattr(network_state, "CHECK_TIMEOUT_SEC", 0.1)
    assert await network_state.network_ok() is ok and network_state.is_blip_active() is (not ok)


def test_only_two_different_proxies_in_a_row_are_suspicious(monkeypatch: pytest.MonkeyPatch) -> None:
    note = network_state.note_connect_failure
    assert [note("http://a:1"), note("http://a:1"), note("http://b:1")] == [False, False, True]
    network_state.note_answer()
    assert note("http://c:1") is False
    monkeypatch.setattr(network_state, "SUSPICION_WINDOW_SEC", 0.0)
    time.sleep(0.02)
    assert note("http://d:1") is False
    assert not any("http" in key for _t, key in network_state._FAILURES)


@pytest.mark.asyncio
async def test_callers_at_the_same_time_share_one_check(blip_on, line: Line) -> None:
    assert await asyncio.gather(*(network_state.network_ok() for _ in range(8))) == [True] * 8
    assert len(line.opened) == 3


@pytest.mark.asyncio
async def test_everything_is_off_without_the_flag(monkeypatch: pytest.MonkeyPatch, line: Line, tmp_path: Path) -> None:
    _stream(monkeypatch, lambda n: TIMEOUT if n <= 3 else None)
    turn_status.begin({"x-opencode-session-id": SID})
    gw = Gateway()
    assert await _turn(gw) == "ok"
    assert gw.reasons() == ["transport_timeout"] * 3 + ["ok"] and gw.reports[0]["cooldown_sec"] == 120.0
    assert line.opened == [] and gw.blips == 0 and list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------------------------------------ blips in a turn
class EngineGateway(Gateway):
    """The real :8029 engine behind the client's interface."""

    def __init__(self, count: int) -> None:
        super().__init__()
        from proxywhirl_gateway import GatewayEngine

        self.engine = GatewayEngine(auto_load=False, cache_files=[])
        self.engine.reload_proxies([
            {"url": f"socks5h://45.71.0.{i + 1}:1080", "ms": 2500.0, "verified_at": time.time(), "provider_key": "capriole"}
            for i in range(count)
        ])

    async def acquire(self, *, session_key: str, exclude_urls: List[str], **_kw: Any) -> str:
        self.acquires += 1
        try:
            got = self.engine.acquire(session_key=session_key, provider_key="capriole", exclude_urls=exclude_urls)
        except Exception as exc:
            raise WireError(503, "proxy_gateway_unavailable", ":8029 /acquire failed: 503", retryable=True) from exc
        self.last_healthy_count, self.last_usable_count = got["healthy_count"], got["usable_count"]
        return got["proxy_url"]

    async def report(self, **kw: Any) -> None:
        self.reports.append(kw)
        self.engine.report(provider_key="capriole", **kw)

    async def report_network_blip(self) -> None:
        self.blips += 1
        self.engine.forgive_network_blip(60.0)


@pytest.mark.asyncio
async def test_the_incident_of_1031_costs_no_proxy_and_no_scan(blip_on, monkeypatch: pytest.MonkeyPatch, line: Line) -> None:
    gw, refreshes = EngineGateway(15), []
    line.down_checks = 4
    _stream(monkeypatch, lambda _n: TIMEOUT if line.down_checks * 3 >= len(line.opened) else None)
    texts = await asyncio.gather(*(_turn(gw, enable_auto_refresh=True, refresh_fn=lambda u: refreshes.append(u) or 0) for _ in range(3)))
    await _drain()
    health = gw.engine.health()
    assert texts == ["ok"] * 3 and refreshes == [] and gw.blips >= 2
    assert (health["usable_count"], health["healthy_count"], health["open_circuits"]) == (15, 15, 0)
    assert all(m["consecutive_failures"] == 0 for m in gw.engine._proxy_meta.values())


@pytest.mark.asyncio
async def test_a_line_that_stays_down_ends_in_a_tagged_503(blip_on, monkeypatch: pytest.MonkeyPatch, line: Line) -> None:
    line.up = False
    monkeypatch.setattr(network_state, "MAX_WAIT_SEC", 0.2)
    _stream(monkeypatch, lambda _n: TIMEOUT)
    gw = Gateway()
    with pytest.raises(WireError) as exc:
        await _turn(gw)
    err = custom_handler._translate_exception(exc.value)
    assert err.status_code == 503 and exc.value.error_type == "network_blip"
    assert re.search(r"\breason=network_blip retry_after_sec=10\b", str(err.message))
    assert gw.acquires == 2 and gw.reasons() == ["connect_timeout", "network_blip"] and gw.reports[1]["cooldown_sec"] == 0.0


@pytest.mark.asyncio
async def test_on_a_working_line_each_proxy_takes_its_own_blame(blip_on, monkeypatch: pytest.MonkeyPatch, line: Line) -> None:
    _stream(monkeypatch, lambda _n: TIMEOUT)
    gw = Gateway()
    with pytest.raises(WireError) as exc:
        await _turn(gw)
    assert exc.value.error_type == "transport_timeout" and gw.acquires == 5 and gw.blips == 0
    assert gw.reasons() == ["connect_timeout"] * 5 and {r["cooldown_sec"] for r in gw.reports} == {20.0}
    assert line.opened  # it did look at the line first


@pytest.mark.asyncio
@pytest.mark.parametrize("error, reason", [(TIMEOUT, "connect_timeout"), (REFUSED, "transport_error")])
async def test_attempts_lost_to_an_outage_do_not_count(
    blip_on, monkeypatch: pytest.MonkeyPatch, line: Line, error: str, reason: str
) -> None:
    # REFUSED is what a switched-off network adapter gives: every connect fails at once instead of timing out.
    line.down_checks = 1
    _stream(monkeypatch, lambda n: error if n <= 4 else None)  # 2 in the outage, then 2 really dead proxies
    monkeypatch.setenv("CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS", "3")
    gw = Gateway()
    assert await _turn(gw, max_proxy_attempts=3) == "ok"  # 5 streams with only 3 attempts allowed
    assert gw.reasons() == [reason, "network_blip", reason, reason, "ok"] and gw.blips == 2


@pytest.mark.asyncio
async def test_a_turn_waits_only_three_times(blip_on, monkeypatch: pytest.MonkeyPatch) -> None:
    checks = {"n": 0}

    async def flapping() -> bool:
        checks["n"] += 1
        return checks["n"] % 2 == 0

    monkeypatch.setattr(network_state, "network_ok", flapping)
    _stream(monkeypatch, lambda _n: TIMEOUT)
    with pytest.raises(WireError) as exc:
        await _turn(Gateway())
    assert exc.value.error_type == "network_blip" and checks["n"] == 7


@pytest.mark.asyncio
async def test_other_turns_take_no_proxy_while_the_line_is_down(blip_on, monkeypatch: pytest.MonkeyPatch, line: Line) -> None:
    _stream(monkeypatch, lambda _n: None)
    line.up = False
    assert await network_state.network_ok() is False
    gw = Gateway()
    task = asyncio.create_task(_turn(gw))
    await asyncio.sleep(0.1)
    assert gw.acquires == 0 and not task.done()
    line.up = True
    assert await task == "ok" and gw.acquires == 1


@pytest.mark.asyncio
async def test_an_empty_pool_during_an_outage_starts_no_scan(blip_on, monkeypatch: pytest.MonkeyPatch, line: Line) -> None:
    gw, refreshes = EngineGateway(2), []
    for i in (1, 2):
        await gw.report(proxy_url=f"socks5h://45.71.0.{i}:1080", session_key="", ok=False, reason="connect_timeout", cooldown_sec=20.0)
    assert gw.engine.health()["usable_count"] == 0
    line.down_checks = 2
    _stream(monkeypatch, lambda _n: None)
    assert await _turn(gw, enable_auto_refresh=True, refresh_fn=lambda u: refreshes.append(u) or 0) == "ok"
    assert refreshes == [] and gw.engine.health()["usable_count"] == 2


@pytest.mark.asyncio
async def test_cancelling_a_waiting_turn_blames_nobody_and_removes_its_status(
    blip_on, status_on: Path, monkeypatch: pytest.MonkeyPatch, line: Line
) -> None:
    line.up = False
    _stream(monkeypatch, lambda _n: TIMEOUT)
    gw = Gateway()
    h = _handler(gw)
    task = asyncio.create_task(h.acompletion(**_args()))
    end = time.monotonic() + 5
    while not (status_on / f"{SID}.json").exists() or _read(status_on)["state"] != "network_blip":
        assert time.monotonic() < end
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gw.reasons() == ["connect_timeout", "cancelled_by_client"] and list(status_on.iterdir()) == []


# ------------------------------------------------------------------------------------------------ usable count
class _Http:
    """httpx.AsyncClient stand-in; class attributes hold the answers."""

    acquire: Dict[str, Any] = {}
    health: Dict[str, Any] = {}
    calls: List[str] = []

    def __init__(self, **_kw: Any) -> None: ...

    async def __aenter__(self) -> "_Http":
        return self

    async def __aexit__(self, *_a: Any) -> None: ...

    def _answer(self, url: str, data: Any) -> Any:
        self.calls.append(url.rsplit("/", 1)[1])
        return type("R", (), {"json": lambda self: data, "raise_for_status": lambda self: None})()

    async def post(self, url: str, json: Any = None) -> Any:
        n = len(self.calls) + 1
        return self._answer(url, {"ok": True, "proxy_url": f"http://45.72.0.{n}:8080", **self.acquire} if url.endswith("/acquire") else {})

    async def get(self, url: str) -> Any:
        return self._answer(url, self.health)


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_Http, "calls", [])
    monkeypatch.setattr(capriole_wire.httpx, "AsyncClient", _Http)
    return _Http


@pytest.mark.asyncio
async def test_usable_is_not_capped_at_healthy(http, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http, "health", {"provider_blocked_count": 0, "open_circuits": 0, "usable_count": 14})
    gw = capriole_wire.ProxyGatewayClient(GW)
    assert await gw.effective_usable_count(4) == 14 and gw.cached_effective_usable(4) == 14


@pytest.mark.asyncio
@pytest.mark.parametrize("healthy, usable, refreshes", [(4, 14, 0), (30, 5, 1), (4, 12, 1), (0, 13, 0)])
async def test_the_refill_follows_usable_count_from_acquire(
    http, monkeypatch: pytest.MonkeyPatch, healthy: int, usable: int, refreshes: int
) -> None:
    monkeypatch.setenv("CAPRIOLE_POOL_LOW_WATERMARK", "12")
    monkeypatch.setattr(http, "acquire", {"healthy_count": healthy, "usable_count": usable})
    _stream(monkeypatch, lambda _n: None)
    calls: List[str] = []
    assert await _turn(capriole_wire.ProxyGatewayClient(GW), enable_auto_refresh=True, refresh_fn=lambda u: calls.append(u) or 1) == "ok"
    await _drain()
    assert len(calls) == refreshes and "health" not in http.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("healthy, usable, waits", [(1, 14, 0), (20, 2, 1)])
async def test_the_blocking_refresh_after_three_failures_follows_usable_count(
    monkeypatch: pytest.MonkeyPatch, healthy: int, usable: int, waits: int
) -> None:
    monkeypatch.setattr(capriole_wire, "_maybe_schedule_low_watermark_refresh", lambda *_a: None)
    _stream(monkeypatch, lambda n: TIMEOUT if n <= 3 else None)
    calls: List[str] = []
    assert await _turn(Gateway(healthy, usable), enable_auto_refresh=True, refresh_fn=lambda u: calls.append(u) or 1) == "ok"
    assert len(calls) == waits


# ------------------------------------------------------------------------------------------------ elastic reserve
def test_elastic_target_table_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [pr.elastic_target(n) for n in (0, 1, 2, 4, 7, 12)] == [15, 15, 20, 30, 45, 45]
    monkeypatch.setenv("CAPRIOLE_ELASTIC_PER_WORKER", "10")
    monkeypatch.setenv("CAPRIOLE_ELASTIC_MAX", "500")
    assert pr.elastic_target(4) == 45 and pr.elastic_target(50) == pr.SAFE_POOL_TARGET == 98
    assert pr.MAX_PROBE_THREADS == 20


def test_the_peak_is_remembered_for_ten_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"t": 1000.0}
    monkeypatch.setattr(pr.time, "monotonic", lambda: clock["t"])
    for active in (1, 2, 4, 1):
        pr.note_workers(active)
        clock["t"] += 1
    assert pr.recent_workers() == 4
    clock["t"] += 590
    pr.note_workers(2)
    assert pr.recent_workers() == 4
    clock["t"] += 10
    assert pr.recent_workers() == 2
    clock["t"] += 601
    assert pr.recent_workers() == 0 and pr.elastic_target(pr.recent_workers()) == 15


def test_refill_mark_is_80_percent_from_two_workers_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPRIOLE_POOL_LOW_WATERMARK", "12")
    pr.note_workers(4)
    assert capriole_wire._refill_mark() == 12  # flag off
    monkeypatch.setenv("CAPRIOLE_ELASTIC_RESERVE_ENABLED", "1")
    marks = []
    for workers in (1, 2, 4, 7):
        pr._WORKERS.clear()
        pr.note_workers(workers)
        marks.append(capriole_wire._refill_mark())
    assert marks == [12, 16, 24, 36]
    monkeypatch.setenv("CAPRIOLE_POOL_LOW_WATERMARK", "0")
    assert capriole_wire._refill_mark() == 0  # switched off stays off


@pytest.mark.asyncio
async def test_empty_refills_calm_down_to_60_then_120_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPRIOLE_ELASTIC_RESERVE_ENABLED", "1")
    monkeypatch.setenv("CAPRIOLE_POOL_LOW_WATERMARK", "12")
    monkeypatch.setattr(capriole_wire, "MIN_REFRESH_INTERVAL_SEC", 0.0)
    gw, calls, added = Gateway(3, 9), [], {"n": 0}

    def refresh(url: str) -> int:
        calls.append(url)
        time.sleep(0.03)  # longer than one tick of the Windows monotonic clock, as any real scan
        return added["n"]

    async def refill() -> float:
        capriole_wire._maybe_schedule_low_watermark_refresh(gw, refresh)
        await _drain()
        return capriole_wire._ELASTIC_CALM_UNTIL - time.monotonic()

    assert 59 < await refill() <= 60 and len(calls) == 1
    await refill()
    assert len(calls) == 1  # calm
    monkeypatch.setattr(capriole_wire, "_ELASTIC_CALM_UNTIL", 0.0)
    assert 119 < await refill() <= 120 and len(calls) == 2
    monkeypatch.setattr(capriole_wire, "_ELASTIC_CALM_UNTIL", 0.0)
    assert 119 < await refill() <= 120 and len(calls) == 3
    gw.last_usable_count = 7  # really low: no waiting
    await refill()
    assert len(calls) == 4 and capriole_wire._ELASTIC_ZERO_STREAK == 0
    gw.last_usable_count, added["n"] = 9, 2
    await refill()
    assert len(calls) == 5 and capriole_wire._ELASTIC_CALM_UNTIL == 0.0


@pytest.mark.asyncio
async def test_parallel_turns_raise_the_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPRIOLE_ELASTIC_RESERVE_ENABLED", "1")
    monkeypatch.setenv("CAPRIOLE_POOL_LOW_WATERMARK", "12")
    _stream(monkeypatch, lambda _n: None)
    calls: List[str] = []
    refresh = lambda u: calls.append(u) or 1  # noqa: E731
    assert await _turn(Gateway(15, 15), enable_auto_refresh=True, refresh_fn=refresh) == "ok"
    await _drain()
    assert calls == []
    assert await asyncio.gather(*(_turn(Gateway(15, 15), enable_auto_refresh=True, refresh_fn=refresh) for _ in range(4))) == ["ok"] * 4
    await _drain()
    assert len(calls) == 1 and pr.recent_workers() == 4


def test_idle_prewarm_uses_the_elastic_target(blip_on, monkeypatch: pytest.MonkeyPatch, line: Line) -> None:
    monkeypatch.setenv("CAPRIOLE_PREWARM_ENABLED", "1")
    monkeypatch.setenv("CAPRIOLE_ELASTIC_RESERVE_ENABLED", "1")
    monkeypatch.setattr(pr, "_read_pool_health", lambda _b: {
        "pool_size": 20, "healthy_count": 15, "provider_blocked_count": 0, "open_circuits": 0, "usable_count": 15, "top_proxies": []})
    runs: List[int] = []
    monkeypatch.setattr(pr, "refresh_gateway_proxies", lambda _u, **kw: runs.append(kw["target_hits"]) or 0)
    assert pr.maybe_run_idle_prewarm()["action"] == "target_reached"
    pr.note_workers(4)
    assert pr.maybe_run_idle_prewarm()["action"] == "ran" and runs == [15]  # 30 - 15
    monkeypatch.setattr(network_state, "_DOWN_SEEN_AT", time.monotonic())
    assert pr.maybe_run_idle_prewarm()["action"] == "network_down"


# ------------------------------------------------------------------------------------------------ last good candidates
def _public(n: int, net: int = 80) -> List[str]:
    return [f"{'socks5h' if i % 2 else 'http'}://45.{net}.{i // 250}.{i % 250 + 1}:1080" for i in range(n)]


@pytest.fixture
def feeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """collect_candidates() with one public feed, one private sheet and the owner's file."""
    monkeypatch.setenv("CAPRIOLE_CANDIDATES_FALLBACK_ENABLED", "1")
    custom = tmp_path / "custom.txt"
    custom.write_text(_with_login("owner", "45.90.0.1:8080") + "\nhttp://45.90.0.2:8080\n", encoding="utf-8")
    state: Dict[str, Any] = {"public": _public(150)}
    monkeypatch.setattr(pr, "CUSTOM_PROXY_FILES", (custom,))
    monkeypatch.setattr(pr, "EXTRA_DRIVE_SOURCE", {"name": "Drive", "url": "https://sheet.test/d", "type": "pipe"})
    monkeypatch.setattr(pr, "_load_02_helpers", lambda: ([], None))
    monkeypatch.setattr(pr, "_ready_tier1_sources", lambda: [])
    monkeypatch.setattr(pr, "_select_curated_sources", lambda: [])
    monkeypatch.setattr(pr, "_yaml_sources_without_tier1", lambda: [])
    monkeypatch.setattr(pr, "FAST_PROTOCOL_SOURCES", (("http", "https://feed.test/x"),))

    def get(url: str, **_kw: Any) -> Any:
        if "sheet" in url:
            text = "45.91.0.1:8080:sheetU:sheetP\n45.91.0.2:8080\n"
        elif state["public"] is None:
            raise OSError("down")
        else:
            text = "\n".join(state["public"] + [_with_login("feed", "45.92.0.1:8080"), "http://192.168.1.5:80", "http://45.90.0.2:8080"])
        return type("R", (), {"status_code": 200, "text": text})()

    monkeypatch.setattr(pr.cffi_requests, "get", get)
    return state


def _forget_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pr, "_FALLBACK_MEMORY", (0.0, []))


def test_only_public_entries_reach_the_disk_and_come_back(feeds, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pr.collect_candidates()
    path = tmp_path / "fallback.json"
    raw = path.read_text(encoding="utf-8")
    saved = json.loads(raw)
    assert "@" not in raw and not any(x in raw for x in ("ownerP", "sheetP", "feedP", "45.90.", "45.91.", "192.168."))
    assert set(saved) == {"v", "saved_at", "urls"} and 60 <= len(saved["urls"]) and set(saved["urls"]) <= set(_public(150))
    assert not list(tmp_path.glob("*.tmp"))

    feeds["public"] = None  # the feeds are gone after an outage
    for fresh_process in (False, True):
        if fresh_process:
            _forget_memory(monkeypatch)
        cands = pr.collect_candidates()
        assert set(saved["urls"]) <= set(cands) and cands[0].endswith("45.90.0.1:8080")
        assert len({pr._host_port(u) for u in cands}) == len(cands)
    assert path.read_text(encoding="utf-8") == raw  # what came from the file is not saved as new


def test_fill_stops_at_300_and_only_below_20(monkeypatch: pytest.MonkeyPatch) -> None:
    assert pr._save_fallback(_public(700)) and len(pr._load_fallback()) == pr.FALLBACK_SAVE_MAX == 600
    few = _public(5, net=81)
    filled = pr._fill_from_fallback(few, 5)
    assert len(filled) == len(set(filled)) == 300 and filled[:5] == few
    many = _public(20, net=81)
    assert pr._fill_from_fallback(many, 20) == many


@pytest.mark.parametrize("age_h, kept", [(23.9, True), (24.1, False), (-2.0, False)])
def test_the_list_lives_24_hours(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, age_h: float, kept: bool) -> None:
    assert pr._save_fallback(_public(99)) is False and not (tmp_path / "fallback.json").exists()
    data = {"v": 1, "saved_at": time.time() - age_h * 3600, "urls": _public(100) + [_with_login("u", "45.1.1.1:80"), 7, "junk"]}
    (tmp_path / "fallback.json").write_text(json.dumps(data), encoding="utf-8")
    assert pr._load_fallback() == (_public(100) if kept else [])


@pytest.mark.parametrize("damage", ["", "{", "[]", '{"saved_at": "x", "urls": []}', '{"urls": []}'])
def test_a_damaged_list_is_ignored(tmp_path: Path, damage: str) -> None:
    (tmp_path / "fallback.json").write_text(damage, encoding="utf-8")
    assert pr._load_fallback() == []


def test_the_fallback_is_off_by_default(feeds, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("CAPRIOLE_CANDIDATES_FALLBACK_ENABLED")
    pr.collect_candidates()
    assert not (tmp_path / "fallback.json").exists()


# ------------------------------------------------------------------------------------------------ refresher in a blip
def test_sources_cool_down_for_15_seconds_without_doubling_in_a_blip(blip_on, monkeypatch: pytest.MonkeyPatch) -> None:
    pr._mark_source("s", False)
    monkeypatch.setattr(network_state, "_DOWN_SEEN_AT", time.monotonic())
    for _ in range(5):
        pr._mark_source("s", False)
        until, fails = pr._SOURCE_STATE["s"]
        assert 14 < until - time.monotonic() <= 15 and fails == 1
    network_state.note_answer()
    pr._mark_source("s", False)
    assert pr._SOURCE_STATE["s"][1] == 2


def test_no_scan_starts_in_a_blip_and_a_cut_one_is_not_remembered(blip_on, monkeypatch: pytest.MonkeyPatch) -> None:
    probed: List[str] = []
    collected: List[int] = []

    def probe(url: str, _t: float = 5.0) -> None:
        probed.append(url)
        if len(probed) == 30:
            monkeypatch.setattr(network_state, "_DOWN_SEEN_AT", time.monotonic())
        time.sleep(0.005)

    monkeypatch.setattr(pr, "collect_candidates", lambda: collected.append(1) or _public(400))
    monkeypatch.setattr(pr, "_probe_capriole_proxy", probe)
    monkeypatch.setattr(pr, "_gateway_skip_urls", lambda _u: (set(), set()))
    monkeypatch.setattr(pr, "_SCAN_CURSOR", 7)
    pr._PASS_SETTLED.clear()
    report = pr.scan_report()
    assert pr.refresh_gateway_proxies(GW, wave_size=50) == 0
    assert 30 <= len(probed) < 200 and pr._SCAN_CURSOR == 7 and not pr._PASS_SETTLED and pr.scan_report() == report
    assert pr.refresh_gateway_proxies(GW) == 0 and len(collected) == 1  # still down: not even a download


@pytest.mark.asyncio
async def test_the_wire_starts_no_refresh_in_a_blip(blip_on, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(network_state, "_DOWN_SEEN_AT", time.monotonic())
    calls: List[str] = []
    refresh = lambda u: calls.append(u) or 1  # noqa: E731
    assert capriole_wire._maybe_schedule_low_watermark_refresh(Gateway(1, 1), refresh) is None
    assert await capriole_wire._maybe_refresh_gateway(GW, refresh, force=True) == 0
    assert calls == [] and capriole_wire._LAST_REFRESH_AT == 0.0


# ------------------------------------------------------------------------------------------------ turn status
KEYS = {"v", "session_id", "turn_id", "state", "reason", "attempt", "max_attempts", "timeout_sec", "usable", "until_ms",
        "started_at_ms", "updated_at_ms", "expires_at_ms"}


def _read(folder: Path) -> Dict[str, Any]:
    return json.loads((folder / f"{SID}.json").read_text(encoding="utf-8"))


def _handler(gw: Any) -> Any:
    return custom_handler.CaprioleGuestLLM(gateway=gw, stream_url="http://127.0.0.1:1/x")


def _args(headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    from litellm.types.utils import ModelResponse

    return dict(
        model="capriole_guest/m", messages=[{"role": "user", "content": "اكتب سطر واحد عن القاهرة"}], api_base="", custom_prompt_dict={},
        model_response=ModelResponse(), print_verbose=lambda *_a: None, encoding=None, api_key=None, logging_obj=None,
        optional_params={}, litellm_params={"auth_mode": "guest", "upstream_model": "m"},
        headers={"X-OpenCode-Session-Id": SID, "x-opencode-session": "ses_" + "a" * 64} if headers is None else headers,
    )


@pytest.mark.parametrize("headers, want", [
    ({"x-opencode-session-id": SID, "x-opencode-session": "ses_" + "b" * 64}, SID),
    ({"x-opencode-session": "ses_" + "b" * 64}, ""),  # an affinity hash, not a session
    ({"x-opencode-session": SID}, SID), ({"x-session-id": SID}, SID),
    ({"x-opencode-session-id": "../../evil"}, ""), ({"x-opencode-session-id": "ses_abc/../../x12345"}, ""), ({}, ""), (None, ""),
])
def test_which_header_names_the_session(headers: Any, want: str) -> None:
    assert turn_status.session_id_from_headers(headers) == want


def test_the_file_holds_exactly_the_contract(status_on: Path) -> None:
    status = turn_status.begin({"x-opencode-session-id": SID})
    turn_status.update("switching", "connect_timeout", attempt=3, max_attempts=5, timeout_sec=8.0, usable=14)
    data = _read(status_on)
    assert set(data) == KEYS and data["v"] == 1 and data["session_id"] == SID and data["turn_id"] == status.turn_id
    assert (data["state"], data["reason"], data["attempt"], data["max_attempts"]) == ("switching", "connect_timeout", 3, 5)
    assert data["timeout_sec"] == 8 and data["usable"] == 14 and data["until_ms"] is None
    assert data["expires_at_ms"] == data["updated_at_ms"] + 60_000
    turn_status.update("network_blip", "network_blip", wait_sec=25)
    data = _read(status_on)
    assert data["until_ms"] == data["updated_at_ms"] + 25_000 and data["expires_at_ms"] == data["until_ms"] + 60_000
    turn_status.update(_with_login("u", "1.2.3.4:80"), _with_login("u", "1.2.3.4:80"))
    assert (_read(status_on)["state"], _read(status_on)["reason"]) == ("switching", "other")
    assert [f.name for f in status_on.iterdir()] == [f"{SID}.json"]
    turn_status.end()
    assert list(status_on.iterdir()) == [] and turn_status.current() is None


def test_an_older_turn_never_removes_the_file_of_a_newer_one(status_on: Path) -> None:
    old, new = turn_status.TurnStatus(SID), turn_status.TurnStatus(SID)
    old.update("switching", "other")
    new.update("switching", "connect_timeout")
    old.clear()
    assert _read(status_on)["turn_id"] == new.turn_id
    new.clear()
    assert list(status_on.iterdir()) == []


def test_files_of_a_killed_bridge_are_swept_and_a_bad_folder_is_harmless(status_on: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    status_on.mkdir()
    old, recent, foreign = status_on / "ses_oldoldold.json", status_on / "ses_recent123.json", status_on / "notes.txt"
    for f in (old, recent, foreign):
        f.write_text("{}", encoding="utf-8")
    for f in (old, foreign):
        os.utime(f, (time.time() - 3600,) * 2)
    turn_status.TurnStatus(SID).update("switching", "other")
    assert not old.exists() and recent.exists() and foreign.exists()
    monkeypatch.setenv("CAPRIOLE_TURN_STATUS_DIR", str(foreign / "sub"))  # a file where the folder should be
    turn_status.begin({"x-opencode-session-id": SID})
    turn_status.update("switching", "other")
    turn_status.end()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_turn_shows_its_trouble_and_cleans_up(
    blip_on, status_on: Path, monkeypatch: pytest.MonkeyPatch, line: Line, stream: bool
) -> None:
    line.down_checks = 2
    shown: List[Dict[str, Any]] = []
    real = turn_status.TurnStatus.update

    def spy(self: Any, *a: Any, **kw: Any) -> None:
        real(self, *a, **kw)
        shown.append(_read(status_on))

    monkeypatch.setattr(turn_status.TurnStatus, "update", spy)
    plan = {1: TIMEOUT, 2: TIMEOUT, 3: REFUSED, 4: "Failed, curl: (60) SSL certificate problem at 45.70.0.4",
            5: (("http_error", (503, "guest_registration_required " + _with_login("u", "45.70.0.5:80"))),)}
    on_disk_during_answer: List[bool] = []

    def plan_fn(n: int) -> Any:
        return plan.get(n)

    _stream(monkeypatch, plan_fn)
    real_clear = turn_status.clear

    def clear() -> None:
        real_clear()
        on_disk_during_answer.append((status_on / f"{SID}.json").exists())

    monkeypatch.setattr(turn_status, "clear", clear)
    h = _handler(Gateway(9, 11))
    if stream:
        text = "".join([c["text"] async for c in h.astreaming(**_args())])
    else:
        text = (await h.acompletion(**_args())).choices[0].message.content
    assert text == "ok" and list(status_on.iterdir()) == []
    assert on_disk_during_answer[0] is False  # gone with the first byte, before the turn is over
    assert [(s["state"], s["reason"]) for s in shown] == [
        ("switching", "connect_timeout"), ("network_blip", "network_blip"), ("switching", "network_back"),
        ("switching", "connection_error"), ("switching", "tls_certificate"), ("switching", "guest_quota")]
    assert shown[0]["attempt"] == 2 and shown[0]["max_attempts"] == 5 and shown[0]["timeout_sec"] == 10 and shown[0]["usable"] == 11
    everything = json.dumps(shown)
    assert "@" not in everything and "45.70" not in everything and "http" not in everything


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_failed_turn_leaves_no_file(status_on: Path, monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    _stream(monkeypatch, lambda _n: TIMEOUT)
    monkeypatch.setattr(capriole_wire.random, "uniform", lambda *_a: 0.0)
    h = _handler(Gateway(9, 9))
    with pytest.raises(custom_handler.CustomLLMError):
        if stream:
            async for _ in h.astreaming(**_args()):
                pass
        else:
            await h.acompletion(**_args())
    assert status_on.is_dir() and list(status_on.iterdir()) == []


@pytest.mark.asyncio
async def test_no_session_id_means_no_file(status_on: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stream(monkeypatch, lambda n: TIMEOUT if n == 1 else None)
    monkeypatch.setattr(capriole_wire.random, "uniform", lambda *_a: 0.0)
    await _handler(Gateway(9, 9)).acompletion(**_args(headers={"x-opencode-session": "ses_" + "c" * 64}))
    assert not status_on.exists()


# ------------------------------------------------------------------------------------------------ launcher
def test_the_launcher_wins_over_an_old_windows_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    before = dict(os.environ)
    try:
        os.environ.update(CAPRIOLE_CONNECT_TIMEOUT_SEC="5", CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS="8", CAPRIOLE_POOL_LOW_WATERMARK="9")
        loader = importlib.machinery.SourceFileLoader("run_8030_under_test", str(ROOT / "run_8030.pyw"))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(mod)
        boot = mod.apply_env()
        for part in ("CAPRIOLE_CONNECT_TIMEOUT_SEC=8", "CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS=5", "CAPRIOLE_NETWORK_BLIP_ENABLED=1",
                     "CAPRIOLE_ELASTIC_RESERVE_ENABLED=1", "CAPRIOLE_TURN_STATUS_ENABLED=1", "CAPRIOLE_POOL_LOW_WATERMARK=9",
                     "CAPRIOLE_PREWARM_ENABLED=1"):
            assert part in boot.split() and os.environ[part.split("=")[0]] == part.split("=")[1]
        assert boot.startswith("[BOOT_ENV] ")
    finally:
        os.environ.clear()
        os.environ.update(before)

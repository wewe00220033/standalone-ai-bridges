"""Offline unit tests for PROXY-POOL-RESILIENCE-01 (2026-12-22), seen in the 10-platform load test.

Fix 1 (capriole_wire): callers that waited on _REFRESH_LOCK while another call refilled :8029 retry /acquire once
    instead of failing with 503 at once; a failed refresh still ends in one clean 503 for everyone.
Fix 2 (proxy_refresher): candidates are scanned in waves from a rotating cursor (not only the first 90), and /reload
    never takes the :8029 pool past SAFE_POOL_TARGET = 98 (the gateway rejects entries past 100).
Nothing here contacts :8029, :8030 or capriole.ai: the gateway, the probe and the stream are fakes.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auth_registry import GUEST_APP_HEADERS, AuthContext  # noqa: E402
import capriole_wire  # noqa: E402
import custom_handler  # noqa: E402
from capriole_wire import WireError  # noqa: E402
import proxy_refresher as pr  # noqa: E402

GW = "http://127.0.0.1:8029"


# ------------------------------------------------------------------------------------------- fakes for :8029
class _Resp:
    def __init__(self, payload: Any) -> None:
        self._p = payload

    def json(self) -> Any:
        return self._p

    def raise_for_status(self) -> None:
        return None


class _CappedGateway:
    """Minimal :8029 stand-in: same /stats, /health and /reload shapes, and the same hard cap of 100 entries."""

    MAX = 100

    def __init__(self, pool: List[str], healthy: int, *, top: Optional[List[Dict[str, Any]]] = None,
                 blocked: int = 0, stats_ok: bool = True, health_ok: bool = True) -> None:
        self.pool = list(dict.fromkeys(pool))
        self.healthy = healthy
        self.top = top if top is not None else []
        self.blocked = blocked
        self.stats_ok = stats_ok
        self.health_ok = health_ok
        self.reloads: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.peak = len(self.pool)

    def health(self) -> Dict[str, Any]:
        return {"pool_size": len(self.pool), "healthy_count": self.healthy, "provider_blocked_count": self.blocked,
                "open_circuits": 0}

    def get(self, url: str, **_kw: Any) -> _Resp:
        if url.endswith("/stats"):
            if not self.stats_ok:
                raise ConnectionError("stats down")
            return _Resp({"health": self.health(), "top_proxies": self.top, "provider_cooldowns": []})
        if url.endswith("/health"):
            if not self.health_ok:
                raise ConnectionError("health down")
            return _Resp(self.health())
        raise AssertionError(url)

    def post(self, url: str, json: Any = None, **_kw: Any) -> _Resp:
        assert url.endswith("/reload")
        self.reloads.append(json)
        urls = [str(p["url"]) for p in json["proxies"]]
        for u in urls:  # upsert first, like the real gateway, which raises past its maximum
            if u not in self.pool:
                if len(self.pool) >= self.MAX:
                    self.errors.append("capacity")
                    raise ValueError(f"Pool at maximum capacity ({self.MAX})")
                self.pool.append(u)
                self.peak = max(self.peak, len(self.pool))
        if json["replace"] and urls:
            self.pool = [u for u in self.pool if u in urls]
        return _Resp({"ok": True, "loaded_entries": len(urls), "pool_size": len(self.pool)})


def _hit(u: str) -> Dict[str, Any]:
    return {"url": u, "ms": 100.0}


@pytest.fixture
def refresher(monkeypatch: pytest.MonkeyPatch):
    """Wire proxy_refresher to a fake gateway, a candidate list and a probe; returns a setup function."""
    monkeypatch.setattr(pr, "_SCAN_CURSOR", 0)
    probed: List[str] = []
    probed_lock = threading.Lock()

    def setup(gw: _CappedGateway, cands: List[str], live=lambda u: True, delay: float = 0.0):
        def probe(u: str, _t: float = 5.0) -> Optional[Dict[str, Any]]:
            with probed_lock:
                probed.append(u)
            if delay:
                time.sleep(delay)
            return _hit(u) if live(u) else None

        monkeypatch.setattr(pr, "collect_candidates", lambda: list(cands))
        monkeypatch.setattr(pr, "_probe_capriole_proxy", probe)
        monkeypatch.setattr(pr.httpx, "get", gw.get)
        monkeypatch.setattr(pr.httpx, "post", gw.post)
        return probed

    return setup


def _cands(n: int) -> List[str]:
    return [f"socks5h://10.0.{i // 250}.{i % 250}:1080" for i in range(n)]


def _idx(u: str) -> int:
    a, b = u.split("//")[1].split(":")[0].split(".")[2:4]
    return int(a) * 250 + int(b)


# ------------------------------------------------------------------------------- 1. waves and rotating cursor
def test_waves_reach_candidates_past_the_first_90_and_stop_early(refresher) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(300), live=lambda u: _idx(u) >= 200)
    added = pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=10.0)
    assert added >= 5
    assert len(gw.reloads) == 1 and gw.reloads[0]["replace"] is False
    assert all(_idx(p["url"]) >= 200 for p in gw.reloads[0]["proxies"])
    seen = {_idx(u) for u in probed}
    assert {0, 89, 90, 179, 180}.issubset(seen)  # first and second wave were scanned in full
    assert max(seen) < 270  # early stop: the fourth wave never started
    assert pr._SCAN_CURSOR == len(probed) and 205 <= pr._SCAN_CURSOR <= 270


def test_next_refresh_starts_at_the_cursor_instead_of_the_head(refresher) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(300), live=lambda u: _idx(u) >= 200)
    pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=10.0)
    cursor = pr._SCAN_CURSOR
    probed.clear()
    pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=10.0)
    seen = {_idx(u) for u in probed}
    assert cursor in seen and min(seen) >= cursor  # nothing from the head (0..89) was probed again
    assert pr._SCAN_CURSOR == (cursor + len(probed)) % 300


def test_cursor_wraps_and_a_full_pass_probes_every_candidate_once(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(300), live=lambda u: False)
    monkeypatch.setattr(pr, "_SCAN_CURSOR", 290)
    assert pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=10.0) == 0
    assert sorted(_idx(u) for u in probed) == list(range(300))
    assert _idx(probed[0]) >= 290  # started at the cursor
    assert pr._SCAN_CURSOR == 290 and gw.reloads == []


def test_budget_ends_the_scan_between_waves_and_keeps_the_cursor(refresher) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(400), live=lambda u: False, delay=0.05)
    t0 = time.monotonic()
    assert pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=0.3, wave_size=10) == 0
    assert time.monotonic() - t0 < 1.5
    assert 0 < len(probed) < 400 and pr._SCAN_CURSOR == len(probed)


def test_signature_stays_compatible_and_budget_default_is_20s() -> None:
    import inspect

    sig = inspect.signature(pr.refresh_gateway_proxies)
    assert list(sig.parameters)[:5] == ["gateway_url", "target_hits", "budget_sec", "timeout_sec", "wave_size"]
    assert sig.parameters["budget_sec"].default == 20.0 and sig.parameters["wave_size"].default == 90
    assert sig.parameters["target_hits"].default == 12 and sig.parameters["timeout_sec"].default == 5.0


# ------------------------------------------------------------------------------------- 2. the 100-entry cap
def _pool(n: int) -> List[str]:
    return [f"http://172.16.{i // 250}.{i % 250}:3128" for i in range(n)]


def test_normal_mode_fills_only_up_to_98(refresher) -> None:
    gw = _CappedGateway(_pool(95), healthy=15)
    refresher(gw, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 3
    assert [r["replace"] for r in gw.reloads] == [False] and len(gw.pool) == 98


@pytest.mark.parametrize("size", [98, 99, 100])
def test_normal_mode_sends_no_reload_when_pool_is_at_or_past_98(refresher, size: int) -> None:
    gw = _CappedGateway(_pool(size), healthy=15)
    refresher(gw, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 0
    assert gw.reloads == [] and len(gw.pool) == size


def test_emergency_prunes_first_then_adds_when_choked_at_100(refresher) -> None:
    top = [{"url": u, "health": "healthy", "failures": 0, "ema_ms": 300.0} for u in _pool(3)]
    gw = _CappedGateway(_pool(100), healthy=3, top=top)
    refresher(gw, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 14
    assert [r["replace"] for r in gw.reloads] == [True, False]
    assert len(gw.pool) == 17 and gw.peak == 100


def test_emergency_without_any_entry_to_keep_never_overfills(refresher) -> None:
    # The old code skipped the prune here but still sent 75 hits on top of 97 entries.
    gw = _CappedGateway(_pool(97), healthy=2, top=[])
    refresher(gw, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 1
    assert [r["replace"] for r in gw.reloads] == [False] and len(gw.pool) == 98


def test_emergency_is_skipped_when_the_hits_fit(refresher) -> None:
    gw = _CappedGateway(_pool(96), healthy=2, top=[{"url": _pool(1)[0], "health": "healthy", "failures": 0}])
    refresher(gw, _cands(2))
    assert pr.refresh_gateway_proxies(GW, target_hits=2, budget_sec=5.0) == 2
    assert [r["replace"] for r in gw.reloads] == [False] and len(gw.pool) == 98


def test_provider_blocked_count_counts_against_healthy(refresher) -> None:
    top = [{"url": _pool(1)[0], "health": "healthy", "failures": 0}]
    gw = _CappedGateway(_pool(96), healthy=10, blocked=5, top=top)  # 10 - 5 = 5 healthy unblocked < 8
    refresher(gw, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 14
    assert [r["replace"] for r in gw.reloads] == [True, False] and len(gw.pool) == 15


def test_health_is_used_when_stats_is_missing_and_nothing_is_sent_when_both_are(refresher) -> None:
    gw = _CappedGateway(_pool(90), healthy=15, stats_ok=False)
    refresher(gw, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 8 and len(gw.pool) == 98
    gw2 = _CappedGateway(_pool(50), healthy=15, stats_ok=False, health_ok=False)
    refresher(gw2, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 0 and gw2.reloads == []


def test_no_branch_ever_reaches_the_gateway_cap(refresher) -> None:
    rnd = random.Random(20261222)
    for _ in range(300):
        size = rnd.randint(0, 100)
        pool = _pool(size)
        top = [{"url": u, "health": rnd.choice(["healthy", "unhealthy"]), "failures": rnd.randint(0, 1)}
               for u in rnd.sample(pool, min(size, rnd.randint(0, 15)))]
        gw = _CappedGateway(pool, healthy=rnd.randint(0, size), top=top, blocked=rnd.randint(0, 6))
        n = rnd.randint(1, 60)
        cands = _cands(n) + rnd.sample(pool, min(size, rnd.randint(0, 5)))  # some hits are already in the pool
        refresher(gw, cands)
        pr.refresh_gateway_proxies(GW, target_hits=n, budget_sec=5.0)
        assert gw.errors == [], (size, gw.healthy, len(top), n)
        assert gw.peak <= 100 and (len(gw.pool) <= 98 or not gw.reloads)


def test_summary_log_has_counts_and_no_proxy_urls(refresher, caplog: pytest.LogCaptureFixture) -> None:
    gw = _CappedGateway(_pool(90), healthy=15)
    refresher(gw, _cands(14))
    with caplog.at_level("INFO", logger="capriole_proxy.refresher"):
        pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0)
    text = caplog.text
    assert "scanned=14" in text and "hits=14" in text and "added=8" in text and "pool_before=90" in text
    assert "socks5h://" not in text and "http://172." not in text


# ------------------------------------------------------------------------- 3 + 4. :8030 refresh single-flight
class _EmptyThenFilledGateway:
    """Fake :8029 client: /acquire answers 503 until a refresh filled the pool."""

    base_url = GW

    def __init__(self) -> None:
        self.filled = False
        self.fill_after: Optional[int] = None  # pool fills after this many acquires (a refresh by someone else)
        self.acquires = 0
        self.reported: List[str] = []

    async def acquire(self, **_kw: Any) -> str:
        self.acquires += 1
        if self.fill_after is not None and self.acquires > self.fill_after:
            self.filled = True
        await asyncio.sleep(0.01)
        if not self.filled:
            raise WireError(503, "proxy_gateway_unavailable", ":8029 /acquire failed: 503", retryable=True)
        return f"http://10.9.0.{self.acquires}:8080"

    async def report(self, **kw: Any) -> None:
        self.reported.append(str(kw.get("reason") or ""))


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(capriole_wire, "_LAST_REFRESH_AT", 0.0)
    monkeypatch.setattr(capriole_wire, "_LAST_REFRESH_ADDED", 0)

    def fake_stream(**kw: Any) -> None:
        for ev in (("http_200", None), ("text", "ok"), ("done", None)):
            kw["out_q"].put(ev)

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", fake_stream)
    gw = _EmptyThenFilledGateway()
    calls = {"n": 0}

    def install_refresh(result: Any, delay: float = 0.2) -> None:
        # Production calls _maybe_refresh_gateway without refresh_fn, which loads proxy_refresher.refresh_gateway_proxies.
        def fake_refresh(_url: str) -> int:
            calls["n"] += 1
            time.sleep(delay)
            if isinstance(result, Exception):
                raise result
            if result:
                gw.filled = True
            return result

        monkeypatch.setattr(pr, "refresh_gateway_proxies", fake_refresh)

    return gw, calls, install_refresh


def _turn(gw: Any, **kw: Any):
    ctx = AuthContext(mode="guest", headers=GUEST_APP_HEADERS, cookies={}, requires_proxy=True)
    return capriole_wire.call_capriole_guest_text(
        model_key="openai/gpt-6.3-astra-thinking", message="hi", history=[], auth_ctx=ctx, gateway=gw,
        stream_url="http://127.0.0.1:1/x", **kw)


@pytest.mark.asyncio
async def test_five_parallel_503s_share_one_refresh_and_all_succeed(wire) -> None:
    gw, calls, install_refresh = wire
    install_refresh(10)
    texts = await asyncio.gather(*(_turn(gw) for _ in range(5)))
    assert texts == ["ok"] * 5
    assert calls["n"] == 1
    assert gw.acquires == 10  # each worker: the failed acquire + exactly one retry
    assert capriole_wire._LAST_REFRESH_ADDED == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [0, RuntimeError("refresher crashed")])
async def test_failed_refresh_runs_once_and_every_worker_gets_a_clean_503(wire, outcome: Any) -> None:
    gw, calls, install_refresh = wire
    install_refresh(outcome)
    results = await asyncio.gather(*(_turn(gw) for _ in range(5)), return_exceptions=True)
    assert all(isinstance(r, WireError) and r.status_code == 503 and r.error_type == "proxy_gateway_unavailable"
               for r in results)
    assert calls["n"] == 1 and gw.acquires == 5  # no retry without a refreshed pool
    assert capriole_wire._LAST_REFRESH_ADDED == 0


@pytest.mark.asyncio
async def test_no_retry_when_one_second_or_less_of_budget_is_left(wire) -> None:
    gw, calls, install_refresh = wire
    install_refresh(10, delay=0.4)
    with pytest.raises(WireError) as exc:
        await _turn(gw, total_timeout_sec=1.3)  # 1.3s budget - 0.4s refresh -> about 0.9s left
    assert exc.value.error_type == "proxy_gateway_unavailable"
    assert calls["n"] == 1 and gw.acquires == 1


@pytest.mark.asyncio
async def test_stale_refresh_outside_the_interval_does_not_allow_a_retry(wire, monkeypatch: pytest.MonkeyPatch) -> None:
    gw, calls, install_refresh = wire
    install_refresh(10)
    # A refresh that added proxies long ago (past MIN_REFRESH_INTERVAL_SEC) gives waiters no reason to retry.
    monkeypatch.setattr(capriole_wire, "_LAST_REFRESH_ADDED", 10)
    monkeypatch.setattr(capriole_wire, "_LAST_REFRESH_AT", time.monotonic() - capriole_wire.MIN_REFRESH_INTERVAL_SEC - 1)
    assert capriole_wire._recent_refresh_added() == 0
    monkeypatch.setattr(capriole_wire, "_LAST_REFRESH_AT", time.monotonic() - 5)
    assert capriole_wire._recent_refresh_added() == 10
    # Inside the interval a waiter gets 0 from the refresh itself (unchanged contract) but still retries.
    assert await capriole_wire._maybe_refresh_gateway(GW, None) == 0 and calls["n"] == 0
    gw.fill_after = 1
    assert await _turn(gw) == "ok" and calls["n"] == 0 and gw.acquires == 2


@pytest.mark.asyncio
async def test_waiters_still_get_zero_from_the_refresh_itself(wire) -> None:
    _gw, calls, install_refresh = wire
    install_refresh(10, delay=0.08)
    burst = await asyncio.gather(*(capriole_wire._maybe_refresh_gateway(GW, None) for _ in range(3)))
    assert sorted(burst) == [0, 0, 10] and calls["n"] == 1
    assert capriole_wire._recent_refresh_added() == 10


# ------------------------------------------------- round 2: proxy_sources.yaml tier and lighter probing (2026-12-22)
_YAML_ELIGIBLE = [
    ("checked", "raw_lines", "socks5h"), ("checked", "raw_lines", "http"), ("checked", "raw_lines", "https"),
    ("curated_api", "raw_lines", "socks5h"), ("curated_api", "raw_lines", "http"), ("curated_api", "raw_lines", "https"),
    ("public_socks5", "raw_lines", "socks5h"), ("public_socks5", "raw_lines", "socks5h"),
    ("checked", "raw_lines", "socks5h"), ("curated_api", "json_geonode", "socks5h"),
]
_YAML_EXCLUDED = [
    ("private", "csv_first_col", "socks5h"), ("public", "html_or_regex", "https"), ("public", "html_table", "unknown"),
    ("checked", "raw_lines", "socks4"), ("curated_api", "raw_lines", "unknown"), ("public", "raw_lines", "http"),
]


def _mini_yaml() -> str:
    rows = ["version: 2", "sources:"]
    for i, (tier, parser, proto) in enumerate(_YAML_ELIGIBLE):
        rows += [f'  - id: "ok{i}"', f'    url: "https://ok{i}.test/list"', f'    tier: "{tier}"', f'    parser: "{parser}"',
                 f'    protocol: "{proto}"', f"    weight: {1 + i % 4}.0", "    enabled: true"]
    for i, (tier, parser, proto) in enumerate(_YAML_EXCLUDED):
        rows += [f'  - id: "no{i}"', f'    url: "https://no{i}.test/list"', f'    tier: "{tier}"', f'    parser: "{parser}"',
                 f'    protocol: "{proto}"', "    weight: 5.0", "    enabled: true"]
    rows += ['  - id: "off"', '    url: "https://off.test/list"', '    tier: "checked"', '    parser: "raw_lines"',
             '    protocol: "socks5h"', "    weight: 5.0", "    enabled: false"]
    return "\n".join(rows) + "\n"


class _FakeHttp:
    """Stands in for curl_cffi requests.get: each source gets its own IP range, so counts per source are visible."""

    def __init__(self, fail: tuple = ()) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.fail = set(fail)
        self.lock = threading.Lock()

    def get(self, url: str, **kw: Any) -> Any:
        with self.lock:
            self.calls.append({"url": url, **kw})
        host = url.split("//")[1].split("/")[0]
        if host in self.fail:
            return type("R", (), {"status_code": 500, "text": ""})()
        if host.startswith("ok9."):  # json_geonode, with socks4-only rows that must be dropped
            data = [{"ip": f"10.9.{i // 200}.{i % 200}", "port": "1080",
                     "protocols": ["socks4"] if i % 3 == 0 else ["socks5"]} for i in range(90)]
            return type("R", (), {"status_code": 200, "text": __import__("json").dumps({"data": data})})()
        if host.startswith("ok"):
            n = int(host[2:].split(".")[0])
            lines = ["# comment", "socks4://9.9.9.9:4145"] + [f"10.{n}.{i // 200}.{i % 200}:{1000 + i}" for i in range(120)]
            return type("R", (), {"status_code": 200, "text": "\n".join(lines)})()
        if host == "legacy.test":
            return type("R", (), {"status_code": 200, "text": "\n".join(f"172.30.0.{i}:8080:user:pw" for i in range(1, 30))})()
        if host == "fast.test":
            return type("R", (), {"status_code": 200, "text": "\n".join(f"172.31.0.{i}:1080" for i in range(1, 30))})()
        return type("R", (), {"status_code": 404, "text": ""})()

    def hosts(self) -> List[str]:
        return [c["url"].split("//")[1].split("/")[0] for c in self.calls]


@pytest.fixture
def sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    custom = tmp_path / "custom_proxies.txt"
    custom.write_text("http://192.168.50.1:3128\n", encoding="utf-8")
    yml = tmp_path / "proxy_sources.yaml"
    yml.write_text(_mini_yaml(), encoding="utf-8")
    monkeypatch.setenv("PROXY_SOURCES_YAML_PATH", str(yml))
    monkeypatch.setattr(pr, "_YAML_CACHE", {})
    monkeypatch.setattr(pr, "_SOURCE_STATE", {})
    monkeypatch.setattr(pr, "CUSTOM_PROXY_FILES", (custom,))
    monkeypatch.setattr(pr, "_load_02_helpers", lambda: ([{"name": "Sheet1_auth", "url": "https://legacy.test/s1", "type": "csv"}], None))
    monkeypatch.setattr(pr, "EXTRA_DRIVE_SOURCE", {"name": "Drive1", "url": "https://legacy.test/s1", "type": "pipe"})
    monkeypatch.setattr(pr, "FAST_PROTOCOL_SOURCES", (("socks5h", "https://fast.test/socks5"),))
    http = _FakeHttp()
    monkeypatch.setattr(pr.cffi_requests, "get", http.get)
    return http, yml


def _yaml_hosts(hosts: List[str]) -> List[str]:
    return [h for h in hosts if h.startswith(("ok", "no", "off"))]


def test_yaml_tier_picks_at_most_8_allowed_sources_and_60_candidates_each(sources) -> None:
    http, _ = sources
    cands = pr.collect_candidates()
    picked = _yaml_hosts(http.hosts())
    assert 1 <= len(picked) <= 8 and len(set(picked)) == len(picked)
    assert all(h.startswith("ok") for h in picked)  # private, html, socks4, unknown, public tier and disabled are never read
    yaml_cands = [u for u in cands if u.split("//")[1].startswith("10.")]
    per_source: Dict[str, int] = {}
    for u in yaml_cands:
        per_source[u.split("//")[1].split(".")[1]] = per_source.get(u.split("//")[1].split(".")[1], 0) + 1
    assert per_source and max(per_source.values()) <= pr.YAML_MAX_CANDIDATES_PER_SOURCE == 60
    assert not any(u.startswith("socks4") or "9.9.9.9" in u for u in cands)
    assert all(u.startswith(("socks5h://", "http://")) for u in yaml_cands)
    assert all(c["timeout"] <= 5.0 for c in http.calls if c["url"].split("//")[1].startswith("ok"))
    assert "fast.test" not in http.hosts()  # the built-in feeds are only a fallback


def test_yaml_candidates_come_right_after_custom_and_before_legacy_feeds(sources) -> None:
    cands = pr.collect_candidates()
    kinds = ["custom" if "192.168.50." in u else "yaml" if u.split("//")[1].startswith("10.") or "@10." in u else "legacy"
             for u in cands]
    assert kinds[0] == "custom"
    last_yaml = max(i for i, k in enumerate(kinds) if k == "yaml")
    first_legacy = kinds.index("legacy")
    assert last_yaml < first_legacy
    # With the probe's first wave of 90, YAML picks fill it before any legacy entry.
    assert kinds[1:91].count("legacy") == max(0, 90 - 1 - kinds.count("yaml"))


def test_json_geonode_rows_keep_socks5_and_http_and_drop_socks4() -> None:
    import json

    src = {"id": "g", "parser": "json_geonode", "scheme": "socks5h", "weight": 1.0}
    text = json.dumps({"data": [
        {"ip": "1.1.1.1", "port": "1080", "protocols": ["socks5"]},
        {"ip": "1.1.1.2", "port": "8080", "protocols": ["https"]},
        {"ip": "1.1.1.3", "port": "4145", "protocols": ["socks4"]},
        {"ip": "", "port": "1"}, "junk",
    ]})
    assert sorted(pr._parse_yaml_source(text, src)) == ["http://1.1.1.2:8080", "socks5h://1.1.1.1:1080"]


def test_weighted_shuffle_prefers_heavier_sources_and_cooldown_skips_failed_ones(sources, monkeypatch: pytest.MonkeyPatch) -> None:
    heavy = {"id": "h", "url": "https://h.test", "parser": "raw_lines", "scheme": "http", "weight": 5.0}
    light = {"id": "l", "url": "https://l.test", "parser": "raw_lines", "scheme": "http", "weight": 0.6}
    wins = sum(pr._select_yaml_sources([heavy, light], 1)[0]["id"] == "h" for _ in range(600))
    assert wins > 420
    pr._mark_source("h", False)
    assert [s["id"] for s in pr._select_yaml_sources([heavy, light], 8)] == ["l"]
    until, fails = pr._SOURCE_STATE["h"]
    assert fails == 1 and 25 < until - time.monotonic() <= 30.5
    pr._mark_source("h", False)
    assert pr._SOURCE_STATE["h"][1] == 2 and pr._SOURCE_STATE["h"][0] - time.monotonic() > 55
    pr._mark_source("h", True)
    assert "h" not in pr._SOURCE_STATE


def test_failed_yaml_sources_cool_down_and_the_built_in_feeds_step_in(sources, monkeypatch: pytest.MonkeyPatch) -> None:
    http, _ = sources
    http.fail = {f"ok{i}.test" for i in range(len(_YAML_ELIGIBLE))}
    cands = pr.collect_candidates()
    first = set(_yaml_hosts(http.hosts()))
    assert first and "fast.test" in http.hosts()
    assert any("172.31.0." in u for u in cands)
    assert {f"ok{i}" for i in range(len(_YAML_ELIGIBLE))} >= set(pr._SOURCE_STATE) and len(pr._SOURCE_STATE) == len(first)
    http.calls.clear()
    pr.collect_candidates()
    assert not (set(_yaml_hosts(http.hosts())) & first)  # cooling sources are not read again


@pytest.mark.parametrize("case", ["missing", "corrupt", "not_a_mapping", "no_pyyaml"])
def test_yaml_problems_fall_back_to_the_built_in_feeds(sources, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str) -> None:
    http, yml = sources
    if case == "missing":
        monkeypatch.setenv("PROXY_SOURCES_YAML_PATH", str(tmp_path / "absent.yaml"))
    elif case == "corrupt":
        yml.write_text("sources: [ {id: 'x', url: \n  - : :", encoding="utf-8")
    elif case == "not_a_mapping":
        yml.write_text("- just\n- a list\n", encoding="utf-8")
    else:
        monkeypatch.setattr(pr, "yaml", None)
    assert pr.load_yaml_sources() == []
    cands = pr.collect_candidates()
    assert _yaml_hosts(http.hosts()) == []
    assert "fast.test" in http.hosts() and "legacy.test" in http.hosts()
    assert cands[0] == "http://192.168.50.1:3128" and any("172.31.0." in u for u in cands)


def test_yaml_is_parsed_once_until_the_file_changes(sources, monkeypatch: pytest.MonkeyPatch) -> None:
    _http, yml = sources
    calls = {"n": 0}
    real = pr.yaml.safe_load

    def counting(text: str) -> Any:
        calls["n"] += 1
        return real(text)

    monkeypatch.setattr(pr.yaml, "safe_load", counting)
    assert len(pr.load_yaml_sources()) == len(_YAML_ELIGIBLE)
    pr.load_yaml_sources()
    assert calls["n"] == 1
    yml.write_text(_mini_yaml().replace('enabled: true', 'enabled: false', 1), encoding="utf-8")
    assert len(pr.load_yaml_sources()) == len(_YAML_ELIGIBLE) - 1 and calls["n"] == 2


def test_real_registry_file_loads_offline_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROXY_SOURCES_YAML_PATH", raising=False)
    monkeypatch.setattr(pr, "_YAML_CACHE", {})
    if pr._proxy_sources_yaml_path() is None or pr.yaml is None:
        pytest.skip("proxy_sources.yaml or PyYAML not on this machine")
    srcs = pr.load_yaml_sources()
    assert srcs and all(s["parser"] in pr.YAML_ALLOWED_PARSERS and s["scheme"] in ("socks5h", "http") for s in srcs)
    assert len(pr._select_yaml_sources(srcs)) <= 8


def test_probe_waves_never_run_more_than_20_threads(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    gw = _CappedGateway([], healthy=0)
    refresher(gw, _cands(200))
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def probe(_u: str, _t: float = 5.0) -> None:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.03)
        with lock:
            state["now"] -= 1
        return None

    monkeypatch.setattr(pr, "_probe_capriole_proxy", probe)
    assert pr.refresh_gateway_proxies(GW, target_hits=12, budget_sec=1.0) == 0
    assert pr.MAX_PROBE_THREADS == 20 and 2 <= state["peak"] <= 20


def test_probe_still_requires_verified_tls(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[Any] = []

    class _Session:
        def __init__(self, **_kw: Any) -> None:
            self.verify = False

        def __enter__(self) -> "_Session":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, *_a: Any, **_kw: Any) -> Any:
            seen.append(self.verify)
            raise RuntimeError("CURL_60 certificate problem")

    monkeypatch.setattr(pr.cffi_requests, "Session", _Session)
    assert pr._probe_capriole_proxy("http://10.0.0.1:8080", 1.0) is None
    assert seen == [True]


# ---------------------------------------- round 3: TCP prefilter, round-robin, fastest first, YAML batch first
import socket  # noqa: E402


class _Writer:
    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        return None


@pytest.fixture
def local_ports():
    """One listening and one closed port on 127.0.0.1 only: no traffic leaves the machine."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    dead_port = closed.getsockname()[1]
    closed.close()
    yield srv.getsockname()[1], dead_port
    srv.close()


def test_tcp_prefilter_keeps_listening_proxies_and_drops_closed_ones(local_ports) -> None:
    live, dead = local_ports
    urls = [f"socks5h://127.0.0.1:{dead}", f"http://u:p@127.0.0.1:{live}", "not a proxy", f"socks5h://127.0.0.1:{live}"]
    assert pr._tcp_prefilter(urls, timeout_sec=1.0, budget_sec=3.0) == urls[1:]  # order kept, unparsable passed through


@pytest.mark.asyncio
async def test_tcp_prefilter_works_from_a_thread_with_a_running_event_loop(local_ports) -> None:
    live, dead = local_ports
    asyncio.get_running_loop()  # inside pytest-asyncio's running loop
    urls = [f"http://127.0.0.1:{live}", f"http://127.0.0.1:{dead}"]
    assert pr._tcp_prefilter(urls, timeout_sec=1.0, budget_sec=3.0) == urls[:1]
    # The refresher itself runs through asyncio.to_thread from :8030; that thread has no loop of its own.
    assert await asyncio.to_thread(pr._tcp_prefilter, urls, 1.0, 60, 3.0) == urls[:1]


def test_tcp_prefilter_drops_slow_and_refused_hosts_and_respects_the_concurrency_cap() -> None:
    state = {"now": 0, "peak": 0}

    async def opener(host: str, port: int) -> Any:
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        try:
            last = int(host.rsplit(".", 1)[1])
            if last % 4 == 0:
                raise ConnectionRefusedError()
            await asyncio.sleep(5.0 if last % 4 == 1 else 0.02)  # % 4 == 1: never answers within the timeout
            return None, _Writer()
        finally:
            state["now"] -= 1

    urls = [f"socks5h://10.1.0.{i}:1080" for i in range(200)]
    t0 = time.monotonic()
    out = pr._tcp_prefilter(urls, timeout_sec=0.3, max_concurrent=60, budget_sec=4.0, _open=opener)
    assert out == [u for i, u in enumerate(urls) if i % 4 in (2, 3)]
    assert state["peak"] <= 60 and time.monotonic() - t0 < 3.0


def test_tcp_prefilter_budget_keeps_unchecked_entries_after_the_alive_ones() -> None:
    async def opener(host: str, port: int) -> Any:
        await asyncio.sleep(0.25)
        return None, _Writer()

    urls = [f"http://10.2.0.{i}:8080" for i in range(40)]
    out = pr._tcp_prefilter(urls, timeout_sec=1.0, max_concurrent=10, budget_sec=0.4, _open=opener)
    assert sorted(out) == sorted(urls)  # nothing confirmed dead, nothing lost
    assert out[:10] == urls[:10]  # the first ten finished and come first


def test_tcp_prefilter_returns_the_list_unchanged_when_the_filter_itself_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_run(coro: Any) -> None:
        coro.close()
        raise RuntimeError("cannot be called from a running event loop")

    monkeypatch.setattr(pr.asyncio, "run", broken_run)
    urls = ["http://10.3.0.1:8080", "socks5h://10.3.0.2:1080"]
    assert pr._tcp_prefilter(urls) == urls
    assert pr._tcp_prefilter([]) == [] and pr._tcp_prefilter(["junk"]) == ["junk"]


def test_refresher_skips_the_tcp_check_when_the_probe_is_swapped(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    # test_contract.py and the tests above swap only the probe and use fake addresses: they must not be dropped.
    def must_not_run(*_a: Any, **_kw: Any) -> List[str]:
        raise AssertionError("TCP prefilter ran with a swapped probe")

    monkeypatch.setattr(pr, "_tcp_prefilter", must_not_run)
    gw = _CappedGateway(_pool(90), healthy=15)
    refresher(gw, _cands(14))
    assert pr.refresh_gateway_proxies(GW, target_hits=14, budget_sec=5.0) == 8


def test_refresher_probes_only_what_the_tcp_check_kept_and_settles_the_whole_wave(
    refresher, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(120), live=lambda u: False)
    monkeypatch.setattr(pr, "_REAL_PROBE", pr._probe_capriole_proxy)  # make the swapped probe count as the real one
    monkeypatch.setenv("PROXY_ALLOW_PRIVATE_HOSTS", "1")  # round 5: the 10.x stand-ins are private addresses
    budgets: List[float] = []

    def keep_odd(urls: List[str], *_a: Any, budget_sec: float = 4.0, **_kw: Any) -> List[str]:
        budgets.append(budget_sec)
        return [u for u in urls if _idx(u) % 2]

    monkeypatch.setattr(pr, "_tcp_prefilter", keep_odd)
    with caplog.at_level("INFO", logger="capriole_proxy.refresher"):
        assert pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=10.0) == 0
    assert probed and all(_idx(u) % 2 for u in probed) and len(probed) == 60
    assert pr._SCAN_CURSOR == 0  # both waves (90 + 30) were settled: a full pass back to the start
    assert len(budgets) == 2 and all(0 < b <= 4.0 for b in budgets)
    assert "tcp_dead=60" in caplog.text and "probed=60" in caplog.text
    monkeypatch.setenv("PROXY_TCP_PREFILTER", "0")
    budgets.clear()
    pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=10.0)
    assert budgets == []  # switched off by environment


def test_yaml_picks_four_socks5h_and_four_http_and_alternates_them(sources) -> None:
    # Round 4 replaced round 3's 6 socks5h + 2 http (socks5h first) with an even split that alternates protocols.
    http, _ = sources
    cands, selected = pr.collect_yaml_candidates()
    picked = set(_yaml_hosts(http.hosts()))
    socks_ids = {f"ok{i}.test" for i, (_t, _p, proto) in enumerate(_YAML_ELIGIBLE) if proto == "socks5h"}
    assert selected == 8 and len(picked & socks_ids) == 4 and len(picked - socks_ids) == 4
    n_socks = sum(u.startswith("socks5h://") for u in cands)
    pairs = 2 * min(n_socks, len(cands) - n_socks)
    schemes = [u.split("://")[0] for u in cands[:pairs]]
    assert all(a != b for a, b in zip(schemes, schemes[1:]))  # http and socks5h take turns
    # Round-robin: the first four socks5h and the first four http entries each come from four different sources.
    first_socks = [u for u in cands if u.startswith("socks5h://")][:4]
    first_http = [u for u in cands if u.startswith("http://")][:4]
    assert len({u.split("//")[1].split(".")[1] for u in first_socks}) == 4
    assert len({u.split("//")[1].split(".")[1] for u in first_http}) == 4


def test_yaml_selection_fills_free_slots_when_socks5h_sources_are_cooling(sources) -> None:
    srcs = pr.load_yaml_sources()
    for s in srcs:
        if s["scheme"] == "socks5h":
            pr._mark_source(s["id"], False)
    chosen = pr._select_yaml_sources(srcs)
    assert len(chosen) == 4 and all(s["scheme"] == "http" for s in chosen)


def test_winners_go_to_reload_fastest_first(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    gw = _CappedGateway(_pool(95), healthy=15)  # room for 3
    refresher(gw, _cands(10))
    speeds = {u: ms for u, ms in zip(_cands(10), [900, 120, 450, 80, 700, 300, 60, 1000, 200, 500])}
    monkeypatch.setattr(pr, "_probe_capriole_proxy", lambda u, _t=5.0: {"url": u, "ms": float(speeds[u])})
    assert pr.refresh_gateway_proxies(GW, target_hits=10, budget_sec=5.0) == 3
    assert [p["ms"] for p in gw.reloads[0]["proxies"]] == [60.0, 80.0, 120.0]


def test_a_fresh_yaml_batch_is_scanned_from_the_top_and_the_cursor_still_works_without_one(
    refresher, monkeypatch: pytest.MonkeyPatch
) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(300), live=lambda u: _idx(u) < 3 or _idx(u) >= 150)
    yaml_count = {"n": 50}

    def collect() -> List[str]:
        pr._COLLECT_STATE.yaml_count = yaml_count["n"]
        return _cands(300)

    monkeypatch.setattr(pr, "collect_candidates", collect)
    monkeypatch.setattr(pr, "_SCAN_CURSOR", 150)
    pr.refresh_gateway_proxies(GW, target_hits=3, budget_sec=10.0, wave_size=3)
    assert sorted(_idx(u) for u in probed) == [0, 1, 2]  # started at index 0, not at the stale cursor
    probed.clear()
    yaml_count["n"] = 0
    monkeypatch.setattr(pr, "_SCAN_CURSOR", 150)
    pr.refresh_gateway_proxies(GW, target_hits=3, budget_sec=10.0, wave_size=3)
    assert sorted(_idx(u) for u in probed) == [150, 151, 152]  # static lists keep the rotating cursor


# ---------------------------- round 4: Tier 1 feeds, http/socks5h balance, cert cache, IP de-dup, low watermark
import logging  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_round4_state(monkeypatch: pytest.MonkeyPatch):
    """Every test starts with an empty certificate cache, no exit-IP hints, no unfinished scan or refresh history, and
    without the CAPRIOLE_* values this machine sets for the live :8030."""
    pr.clear_cert_fail_cache()
    pr.reset_scan_state()
    custom_handler.reset_ping_burst_guard()
    for name in ("CAPRIOLE_CONNECT_TIMEOUT_SEC", "CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS", "CAPRIOLE_POOL_LOW_WATERMARK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(capriole_wire, "_CONSECUTIVE_ZERO_REFRESHES", 0)
    monkeypatch.setattr(capriole_wire, "_LAST_REFRESH_UNSCANNED", 0)
    monkeypatch.setattr(pr, "_EXIT_IP_HINTS", {})
    yield
    pr.clear_cert_fail_cache()


_TIER1_URLS = [
    "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/http.txt",
    "https://raw.githubusercontent.com/proxmint/free-proxy-list/main/proxies/elite.txt",
    "https://raw.githubusercontent.com/stormsia/proxy-list/main/socks5.txt",
    "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/socks5.txt",
]


def _tier1_lines(url: str) -> List[str]:
    """Fastest-first files: entry i of feed n is 11.n.0.i, so file order is visible in the candidates."""
    n = _TIER1_URLS.index(url) + 1
    if n == 2:  # proxmint elite.txt: plain lines are http, socks5:// lines become socks5h://
        return [f"socks5://11.2.0.{i}:1080" if i % 5 == 0 else f"11.2.0.{i}:8080" for i in range(100)]
    lines = [f"11.{n}.0.{i}:{1080 if n > 2 else 8080}" for i in range(100)]
    if n == 3:
        lines[10] = "11.1.0.0:1080"  # same IP as monosans http entry 0 on another port: dropped as a duplicate
    return lines


@pytest.fixture
def tier1(sources, monkeypatch: pytest.MonkeyPatch):
    http, yml = sources
    monkeypatch.setenv("PROXY_TIER1_SOURCES", "1")
    inner = http.get

    def get(url: str, **kw: Any) -> Any:
        if url in _TIER1_URLS:
            with http.lock:
                http.calls.append({"url": url, **kw})
            return type("R", (), {"status_code": 200, "text": "\n".join(_tier1_lines(url))})()
        return inner(url, **kw)

    monkeypatch.setattr(pr.cffi_requests, "get", get)
    return http, yml


def test_tier1_is_the_four_verified_feeds_and_the_safety_limits_are_unchanged() -> None:
    assert [s["url"] for s in pr.TIER1_VERIFIED_SOURCES] == _TIER1_URLS
    assert [s["scheme"] for s in pr.TIER1_VERIFIED_SOURCES] == ["http", "http", "socks5h", "socks5h"]
    assert all(s["ordered"] is True and s["parser"] == "raw_lines" for s in pr.TIER1_VERIFIED_SOURCES)
    assert not any("proxmint.com/api" in s["url"] for s in pr.TIER1_VERIFIED_SOURCES)
    assert pr.MAX_PROBE_THREADS == 20 and pr.SAFE_POOL_TARGET == 98 and pr.YAML_MAX_CANDIDATES_PER_SOURCE == 60


def test_ordered_feeds_keep_the_file_head_and_never_call_random_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_sample(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("random.sample used on an ordered feed")

    monkeypatch.setattr(pr.random, "sample", no_sample)
    src = dict(pr.TIER1_VERIFIED_SOURCES[0])
    text = "\n".join(f"12.0.0.{i}:8080" for i in range(200))
    assert pr._parse_yaml_source(text, src) == [f"http://12.0.0.{i}:8080" for i in range(60)]
    elite = pr._parse_yaml_source("\n".join(_tier1_lines(_TIER1_URLS[1])), dict(pr.TIER1_VERIFIED_SOURCES[1]))
    assert elite[:3] == ["socks5h://11.2.0.0:1080", "http://11.2.0.1:8080", "http://11.2.0.2:8080"]
    monkeypatch.undo()
    shuffled = {"id": "x", "parser": "raw_lines", "scheme": "http", "weight": 1.0}
    picked = pr._parse_yaml_source(text, shuffled)
    assert len(picked) == 60 and picked != [f"http://12.0.0.{i}:8080" for i in range(60)]  # unordered feeds still sample


def test_tier1_comes_right_after_custom_and_before_yaml_and_legacy(tier1) -> None:
    http, _ = tier1
    cands = pr.collect_candidates()
    assert cands[0] == "http://192.168.50.1:3128"
    kinds = ["tier1" if u.split("//")[1].startswith("11.") else "yaml" if u.split("//")[1].startswith("10.")
             else "custom" if "192.168.50." in u else "legacy" for u in cands]
    n_tier1 = kinds.count("tier1")
    assert kinds[1:1 + n_tier1] == ["tier1"] * n_tier1
    assert max(i for i, k in enumerate(kinds) if k == "yaml") < kinds.index("legacy")
    assert min(i for i, k in enumerate(kinds) if k == "yaml") > n_tier1
    t1 = cands[1:1 + n_tier1]
    # 60 per feed, in file order; the duplicate IP from stormsia is dropped.
    assert [u for u in t1 if u.split("//")[1].startswith("11.1.")] == [f"http://11.1.0.{i}:8080" for i in range(60)]
    assert [u for u in t1 if u.split("//")[1].startswith("11.4.")] == [f"socks5h://11.4.0.{i}:1080" for i in range(60)]
    assert sum(u.split("//")[1].startswith("11.3.") for u in t1) == 59 and "socks5h://11.1.0.0:1080" not in cands
    # http and socks5h take turns, so http entries are not left behind the socks5h ones.
    n_socks = sum(u.startswith("socks5h://") for u in t1)
    schemes = [u.split("://")[0] for u in t1[:2 * min(n_socks, n_tier1 - n_socks)]]
    assert all(a != b for a, b in zip(schemes, schemes[1:]))
    assert pr._COLLECT_STATE.tier1_count == n_tier1 and pr._COLLECT_STATE.yaml_count > n_tier1
    assert sum(h == "raw.githubusercontent.com" for h in http.hosts()) == 4 and "fast.test" not in http.hosts()


def test_tier1_switch_and_custom_yaml_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROXY_TIER1_SOURCES", raising=False)
    monkeypatch.delenv("PROXY_SOURCES_YAML_PATH", raising=False)
    assert pr._tier1_enabled() is True  # production: on
    monkeypatch.setenv("PROXY_SOURCES_YAML_PATH", "x.yaml")
    assert pr._tier1_enabled() is False  # a custom registry under test gets only its own sources
    monkeypatch.setenv("PROXY_TIER1_SOURCES", "1")
    assert pr._tier1_enabled() is True
    monkeypatch.delenv("PROXY_SOURCES_YAML_PATH")
    monkeypatch.setenv("PROXY_TIER1_SOURCES", "0")
    assert pr._tier1_enabled() is False and pr.collect_tier1_candidates() == []


def test_tier1_feeds_listed_in_yaml_are_not_fetched_twice(sources, monkeypatch: pytest.MonkeyPatch) -> None:
    _http, yml = sources
    yml.write_text(_mini_yaml() + "\n".join([
        '  - id: "monosans_dup"', f'    url: "{_TIER1_URLS[3]}"', '    tier: "curated_api"', '    parser: "raw_lines"',
        '    protocol: "socks5h"', "    weight: 9.0", "    enabled: true"]) + "\n", encoding="utf-8")
    assert any(s["id"] == "monosans_dup" for s in pr._yaml_sources_without_tier1())  # Tier 1 off: YAML keeps it
    monkeypatch.setenv("PROXY_TIER1_SOURCES", "1")
    assert not any(s["url"] in _TIER1_URLS for s in pr._yaml_sources_without_tier1())


def test_proxmint_api_is_skipped_and_weak_mirrors_only_fill_leftover_slots(sources, monkeypatch: pytest.MonkeyPatch) -> None:
    http, yml = sources
    rows = ["version: 2", "sources:"]
    entries = [
        ("proxmint_socks5_api", "https://api.proxmint.test/x", "socks5h", "raw_lines"),
        ("proxmint_any", "https://proxmint.com/api/free-proxies", "socks5h", "raw_lines"),
        ("hookzof", "https://raw.githubusercontent.com/hookzof/socks5_list/master/proxy.txt", "socks5h", "raw_lines"),
        ("pscrape4", "https://api.proxyscrape.com/v4/free-proxy-list/get?protocol=socks5", "socks5h", "raw_lines"),
        ("geonode", "https://proxylist.geonode.com/api/proxy-list?protocols=http", "http", "json_geonode"),
        ("good_s1", "https://ok0.test/a", "socks5h", "raw_lines"), ("good_s2", "https://ok3.test/b", "socks5h", "raw_lines"),
        ("good_h1", "https://ok1.test/c", "http", "raw_lines"), ("good_h2", "https://ok4.test/d", "http", "raw_lines"),
    ]
    for sid, url, proto, parser in entries:
        rows += [f'  - id: "{sid}"', f'    url: "{url}"', '    tier: "checked"', f'    parser: "{parser}"',
                 f'    protocol: "{proto}"', "    weight: 9.0", "    enabled: true"]
    yml.write_text("\n".join(rows) + "\n", encoding="utf-8")
    srcs = pr.load_yaml_sources()
    ids = [s["id"] for s in srcs]
    assert "proxmint_socks5_api" not in ids and "proxmint_any" not in ids
    assert {s["id"] for s in srcs if s["demoted"]} == {"hookzof", "pscrape4", "geonode"}
    for _ in range(30):
        four = pr._select_yaml_sources(srcs, 4)
        assert {s["id"] for s in four} == {"good_s1", "good_s2", "good_h1", "good_h2"}  # 2 + 2, no weak mirror
        eight = pr._select_yaml_sources(srcs, 8)
        assert [s["demoted"] for s in eight] == [False] * 4 + [True] * 3  # weak mirrors only after the rest
    pr.collect_yaml_candidates()
    assert not any("proxmint" in c["url"] for c in http.calls)


def test_certificate_failures_are_skipped_for_24_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr(pr, "_CERT_CLOCK", lambda: clock["now"])

    class _Session:
        def __init__(self, **_kw: Any) -> None:
            self.verify = False

        def __enter__(self) -> "_Session":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, *_a: Any, **_kw: Any) -> Any:
            assert self.verify is True
            raise RuntimeError("Failed to perform, curl: (60) SSL certificate problem: self-signed certificate in chain")

    monkeypatch.setattr(pr.cffi_requests, "Session", _Session)
    url = "http://10.60.0.1:8080"
    assert pr._probe_capriole_proxy(url, 1.0) is None
    assert pr._cert_failed_recently(url)
    clock["now"] += 86400.0 - 1.0
    assert pr._cert_failed_recently(url)
    clock["now"] += 1.0
    assert not pr._cert_failed_recently(url) and url not in pr._CERT_FAIL_CACHE  # expired after 24 h


def test_only_certificate_errors_enter_the_cache() -> None:
    class _CurlErr(Exception):
        code = 60

    assert pr._is_cert_error(_CurlErr("Failed to perform"))
    assert pr._is_cert_error(RuntimeError("CURL_60 certificate problem"))
    assert not pr._is_cert_error(TimeoutError("curl: (28) Operation timed out"))
    assert not pr._is_cert_error(ConnectionError("curl: (7) Failed to connect"))


def test_certificate_cache_is_bounded_and_drops_the_oldest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pr, "CERT_FAIL_CACHE_MAX", 5)
    for i in range(8):
        pr._record_cert_failure(f"http://10.61.0.{i}:80")
    assert list(pr._CERT_FAIL_CACHE) == [f"http://10.61.0.{i}:80" for i in range(3, 8)]
    assert pr.CERT_FAIL_TTL_SEC == 86400.0 and isinstance(pr._CERT_FAIL_LOCK, type(threading.Lock()))


def test_refresher_skips_cached_certificate_failures_only_with_the_real_probe(
    refresher, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(20), live=lambda u: False)
    for u in _cands(5):
        pr._record_cert_failure(u)
    # A swapped probe (test_contract.py style) ignores the cache: every candidate is probed.
    pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=5.0)
    assert sorted(_idx(u) for u in probed) == list(range(20))
    probed.clear()
    monkeypatch.setattr(pr, "_REAL_PROBE", pr._probe_capriole_proxy)
    monkeypatch.setenv("PROXY_TCP_PREFILTER", "0")
    monkeypatch.setenv("PROXY_ALLOW_PRIVATE_HOSTS", "1")  # round 5: the 10.x stand-ins are private addresses
    with caplog.at_level("INFO", logger="capriole_proxy.refresher"):
        pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=5.0)
    assert sorted(_idx(u) for u in probed) == list(range(5, 20))
    assert "cert_skipped=5" in caplog.text


def test_dedupe_keeps_the_first_entry_per_host_ip_and_per_exit_ip() -> None:
    urls = [
        "http://1.1.1.1:80", "socks5h://1.1.1.1:1080", "http://2.2.2.2:8080", "http://u:p@1.1.1.1:81",
        "http://u2:p@1.1.1.1:82", "http://3.3.3.3:80", "http://4.4.4.4:80", "junk", "http://5.5.5.5:3128",
    ]
    out = pr._dedupe_by_ip(urls, exit_ips={"http://3.3.3.3:80": "9.9.9.9", "http://4.4.4.4:80": "9.9.9.9"})
    assert out == ["http://1.1.1.1:80", "http://2.2.2.2:8080", "http://u:p@1.1.1.1:81", "http://u2:p@1.1.1.1:82",
                   "http://3.3.3.3:80", "junk", "http://5.5.5.5:3128"]


def test_exit_ips_reported_by_a_json_feed_feed_the_dedupe_without_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    def no_network(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("de-dup made a request")

    monkeypatch.setattr(pr.cffi_requests, "get", no_network)
    monkeypatch.setattr(pr.httpx, "get", no_network)
    src = {"id": "g", "parser": "json_geonode", "scheme": "socks5h", "weight": 1.0}
    text = json.dumps({"data": [
        {"ip": "7.7.7.1", "port": "1080", "protocols": ["socks5"], "exit_ip": "8.8.0.1"},
        {"ip": "7.7.7.2", "port": "1080", "protocols": ["socks5"], "exit_ip": "8.8.0.1"},
        {"ip": "7.7.7.3", "port": "1080", "protocols": ["socks5"]},
    ]})
    cands = pr._parse_yaml_source(text, src)
    assert len(cands) == 3
    assert pr._dedupe_by_ip(cands) == ["socks5h://7.7.7.1:1080", "socks5h://7.7.7.3:1080"]


def test_tcp_prefilter_keeps_everything_when_a_transparent_proxy_answers(caplog: pytest.LogCaptureFixture) -> None:
    async def instant(host: str, port: int) -> Any:
        if host.endswith(".7"):
            raise ConnectionRefusedError()
        return None, _Writer()

    urls = [f"http://10.70.0.{i}:8080" for i in range(25)]  # 24 of 25 answer in well under 10 ms
    with caplog.at_level("WARNING", logger="capriole_proxy.refresher"):
        assert pr._tcp_prefilter(urls, timeout_sec=1.0, budget_sec=3.0, _open=instant) == urls
    assert "transparent TCP proxy" in caplog.text and "10.70." not in caplog.text


def test_tcp_prefilter_still_filters_slow_connects_and_small_batches() -> None:
    async def slow(host: str, port: int) -> Any:
        if host.endswith(".7"):
            raise ConnectionRefusedError()
        await asyncio.sleep(0.03)
        return None, _Writer()

    async def instant(host: str, port: int) -> Any:
        if host.endswith(".7"):
            raise ConnectionRefusedError()
        return None, _Writer()

    urls = [f"http://10.71.0.{i}:8080" for i in range(25)]
    assert pr._tcp_prefilter(urls, timeout_sec=1.0, budget_sec=3.0, _open=slow) == [u for u in urls if not u.endswith(".7:8080")]
    few = urls[:19]  # under 20 checked: the guard stays off
    assert pr._tcp_prefilter(few, timeout_sec=1.0, budget_sec=3.0, _open=instant) == [u for u in few if not u.endswith(".7:8080")]


class _LowPoolGateway:
    """Fake :8029 client whose /acquire succeeds and reports a configurable healthy_count."""

    base_url = GW

    def __init__(self, healthy: Optional[int]) -> None:
        self.last_healthy_count: Optional[int] = None
        self.healthy = healthy
        self.acquires = 0

    async def acquire(self, **_kw: Any) -> str:
        self.acquires += 1
        self.last_healthy_count = self.healthy
        return f"http://10.80.0.{self.acquires}:8080"

    async def report(self, **_kw: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_low_watermark_starts_one_background_refresh_and_never_blocks_the_turn(wire) -> None:
    gw = _LowPoolGateway(healthy=3)
    started, release = threading.Event(), threading.Event()
    calls = {"n": 0}

    def slow_refresh(url: str) -> int:
        calls["n"] += 1
        started.set()
        release.wait(5.0)
        return 7

    try:
        t0 = time.monotonic()
        texts = await asyncio.gather(*(_turn(gw, refresh_fn=slow_refresh) for _ in range(4)))
        assert texts == ["ok"] * 4 and time.monotonic() - t0 < 2.0  # done while the refresh still runs
        assert await asyncio.to_thread(started.wait, 2.0)
        assert texts == ["ok"] * 4 and await _turn(gw, refresh_fn=slow_refresh) == "ok"
        assert calls["n"] == 1 and len(capriole_wire._LOW_WATERMARK_TASKS) == 1
    finally:
        release.set()
    await asyncio.gather(*list(capriole_wire._LOW_WATERMARK_TASKS))
    assert calls["n"] == 1 and capriole_wire._LAST_REFRESH_ADDED == 7 and not capriole_wire._LOW_WATERMARK_TASKS
    await _turn(gw, refresh_fn=slow_refresh)  # inside MIN_REFRESH_INTERVAL_SEC: no second refresh
    await asyncio.sleep(0.05)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_low_watermark_stays_quiet_above_the_mark_without_a_count_or_when_switched_off(
    wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}

    def refresh(_url: str) -> int:
        calls["n"] += 1
        return 1

    def production_refresh(_url: str) -> int:
        raise AssertionError("the real refresher must not run against a local test upstream")

    monkeypatch.setattr(pr, "refresh_gateway_proxies", production_refresh)
    assert await _turn(_LowPoolGateway(healthy=9), refresh_fn=refresh) == "ok"  # above the default mark of 8
    assert await _turn(_LowPoolGateway(healthy=None), refresh_fn=refresh) == "ok"  # gateway sent no healthy_count
    assert await _turn(_LowPoolGateway(healthy=2), refresh_fn=refresh, enable_auto_refresh=False) == "ok"
    assert await _turn(_LowPoolGateway(healthy=0)) == "ok"  # local test upstream without refresh_fn
    monkeypatch.setenv("CAPRIOLE_POOL_LOW_WATERMARK", "2")
    assert await _turn(_LowPoolGateway(healthy=3), refresh_fn=refresh) == "ok"
    await asyncio.sleep(0.05)
    assert calls["n"] == 0 and not capriole_wire._LOW_WATERMARK_TASKS
    assert capriole_wire.DEFAULT_POOL_LOW_WATERMARK == 8


@pytest.mark.asyncio
async def test_gateway_client_keeps_healthy_count_from_acquire_without_extra_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [
        {"ok": True, "proxy_url": "socks5h://10.90.0.1:1080", "healthy_count": 5, "pool_size": 40},
        {"ok": True, "proxy_url": "socks5h://10.90.0.2:1080"},  # older gateway or test fake: no count
    ]
    posts: List[str] = []

    class _Client:
        def __init__(self, **_kw: Any) -> None:
            return None

        async def __aenter__(self) -> "_Client":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def post(self, url: str, json: Any = None) -> Any:
            posts.append(url)
            return _Resp(answers[len(posts) - 1])

    monkeypatch.setattr(capriole_wire.httpx, "AsyncClient", _Client)
    client = capriole_wire.ProxyGatewayClient(GW)
    assert client.last_healthy_count is None
    assert await client.acquire(session_key="s") == "socks5h://10.90.0.1:1080" and client.last_healthy_count == 5
    assert await client.acquire(session_key="s") == "socks5h://10.90.0.2:1080" and client.last_healthy_count is None
    assert posts == [f"{GW}/acquire", f"{GW}/acquire"]


# ------------------------- round 5: probe like the stream client, two passes, no loopback, no needless blocking
class _ScriptedSession:
    """curl_cffi Session stand-in: each new session takes the next scripted outcome ("ok", "bad" or an exception)."""

    script: List[Any] = []
    made: List[Dict[str, Any]] = []

    def __init__(self, **kw: Any) -> None:
        self.kw = kw
        self.verify = False
        _ScriptedSession.made.append({"kw": kw, "session": self})

    def __enter__(self) -> "_ScriptedSession":
        return self

    def __exit__(self, *_a: Any) -> None:
        return None

    def get(self, url: str, *, headers: Any = None, timeout: float = 0.0) -> Any:
        _ScriptedSession.made[-1].update(verify=self.verify, timeout=timeout, url=url)
        outcome = _ScriptedSession.script.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        body = '{"models": []}' if outcome == "ok" else "<html>blocked</html>"
        return type("R", (), {"status_code": 200, "text": body})()


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pr.cffi_requests, "Session", _ScriptedSession)
    _ScriptedSession.made = []

    def run(script: List[Any], timeout: float = 5.0) -> Optional[Dict[str, Any]]:
        _ScriptedSession.script = list(script)
        _ScriptedSession.made = []
        return pr._probe_capriole_proxy("http://45.10.0.1:8080", timeout)

    return run


def test_probe_uses_the_stream_clients_fingerprint_with_verified_tls(scripted) -> None:
    assert scripted(["ok", "ok"]) is not None
    assert pr.PROBE_IMPERSONATE == capriole_wire.DEFAULT_IMPERSONATE == "chrome131"
    for m in _ScriptedSession.made:
        assert m["kw"] == {"proxy": "http://45.10.0.1:8080", "impersonate": "chrome131"}
        assert m["verify"] is True and m["url"] == pr.CAPRIOLE_PROBE_URL


def test_a_proxy_is_accepted_only_after_two_passes_on_new_sessions(scripted, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([0.0, 0.3, 1.0, 1.8])  # first pass 300 ms, second pass 800 ms
    with monkeypatch.context() as m:
        m.setattr(pr.time, "perf_counter", lambda: next(ticks))
        hit = scripted(["ok", "ok"], timeout=5.0)
    assert hit is not None and hit["ms"] == 800.0  # the slower pass
    assert [m["timeout"] for m in _ScriptedSession.made] == [5.0, 4.0]  # confirmation: min(timeout, 4.0)
    assert len({id(m["session"]) for m in _ScriptedSession.made}) == 2
    assert scripted(["ok", "ok"], timeout=3.0) is not None
    assert [m["timeout"] for m in _ScriptedSession.made] == [3.0, 3.0]


@pytest.mark.parametrize("second", [
    "bad", RuntimeError("Failed to perform, curl: (35) BoringSSL SSL_connect: SSL_ERROR_SYSCALL"),
    RuntimeError("Failed to perform, curl: (56) Proxy CONNECT aborted"), TimeoutError("curl: (28) timed out"),
])
def test_a_proxy_that_passes_once_and_then_fails_is_rejected(scripted, second: Any) -> None:
    assert scripted(["ok", second]) is None
    assert len(_ScriptedSession.made) == 2 and not pr._CERT_FAIL_CACHE  # none of these is a certificate error


def test_a_failed_first_pass_skips_the_second_and_cert_errors_in_either_pass_are_cached(scripted) -> None:
    assert scripted(["bad"]) is None and len(_ScriptedSession.made) == 1
    assert scripted(["ok", RuntimeError("curl: (60) SSL certificate problem: self-signed certificate")]) is None
    assert pr._cert_failed_recently("http://45.10.0.1:8080")
    pr.clear_cert_fail_cache()
    assert scripted([RuntimeError("curl: (60) SSL certificate problem")]) is None and len(_ScriptedSession.made) == 1
    assert pr._cert_failed_recently("http://45.10.0.1:8080")


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8080", "socks5h://127.5.6.7:1080", "http://localhost:3128", "http://u:p@localhost:1",
    "http://0.0.0.0:80", "socks5h://[::1]:1080", "http://[::]:8080", "http://169.254.1.1:80",
    "http://224.0.0.5:80", "http://proxy.localhost:80", "",
])
def test_loopback_unspecified_link_local_and_multicast_hosts_are_never_usable(url: str) -> None:
    assert not pr._is_usable_proxy_host(url) and not pr._is_usable_proxy_host(url, allow_private=False)


def test_private_hosts_are_dropped_only_on_the_real_path() -> None:
    for url in ("http://10.0.0.1:8080", "socks5h://192.168.1.2:1080", "http://172.16.0.9:80", "http://240.0.0.1:80"):
        assert pr._is_usable_proxy_host(url) and not pr._is_usable_proxy_host(url, allow_private=False)
    for url in ("http://45.10.0.1:8080", "socks5h://u:p@8.8.8.8:1080", "http://proxy.example.com:3128"):
        assert pr._is_usable_proxy_host(url) and pr._is_usable_proxy_host(url, allow_private=False)


def test_feeds_and_custom_files_drop_loopback_entries_while_parsing(sources) -> None:
    _http, _yml = sources
    src = {"id": "x", "parser": "raw_lines", "scheme": "http", "weight": 1.0}
    text = "127.0.0.1:8080\nlocalhost:3128\n0.0.0.0:80\nsocks5://[::1]:1080\n45.10.0.2:8080\n"
    assert pr._parse_yaml_source(text, src) == ["http://45.10.0.2:8080"]
    custom = pr.CUSTOM_PROXY_FILES[0]
    custom.write_text("http://127.0.0.1:7890\nhttp://localhost:1\nhttp://192.168.50.1:3128\n", encoding="utf-8")
    cands = pr.collect_candidates()
    assert cands[0] == "http://192.168.50.1:3128"
    assert not {pr._proxy_host(u) for u in cands} & {"127.0.0.1", "localhost", "0.0.0.0", "::1"}


def test_reload_never_carries_a_loopback_or_unspecified_host(refresher) -> None:
    gw = _CappedGateway(_pool(50), healthy=15)
    bad = ["http://127.0.0.1:8080", "socks5h://localhost:1080", "http://0.0.0.0:80", "socks5h://[::1]:1080"]
    refresher(gw, bad + _cands(6))
    assert pr.refresh_gateway_proxies(GW, target_hits=10, budget_sec=5.0) == 6
    sent = [p["url"] for r in gw.reloads for p in r["proxies"]]
    assert sorted(sent) == sorted(_cands(6)) and not any(u in sent for u in bad)


def test_real_path_skips_private_hosts_before_probing_and_reloading(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    gw = _CappedGateway(_pool(50), healthy=15)
    public = [f"http://45.10.1.{i}:8080" for i in range(4)]
    probed = refresher(gw, _cands(5) + ["http://127.0.0.1:9"] + public)
    monkeypatch.setattr(pr, "_REAL_PROBE", pr._probe_capriole_proxy)  # the swapped probe counts as the real one
    monkeypatch.setenv("PROXY_TCP_PREFILTER", "0")
    assert pr.refresh_gateway_proxies(GW, target_hits=10, budget_sec=5.0) == 4
    assert sorted(probed) == sorted(public)
    assert sorted(p["url"] for p in gw.reloads[0]["proxies"]) == sorted(public)


class _TimeoutThenOkGateway(_LowPoolGateway):
    """/acquire always succeeds; healthy_count is configurable, or the attribute is missing altogether."""

    def __init__(self, healthy: Any, *, with_attr: bool = True) -> None:
        super().__init__(healthy)
        if not with_attr:
            del self.last_healthy_count

    async def acquire(self, **_kw: Any) -> str:
        self.acquires += 1
        if hasattr(self, "last_healthy_count"):
            self.last_healthy_count = self.healthy
        return f"http://45.20.0.{self.acquires}:8080"


@pytest.mark.asyncio
@pytest.mark.parametrize("healthy, with_attr, expected_calls", [
    (9, True, 0), (3, True, 0),  # more than 2 healthy: no blocking refresh, the turn moves on
    (2, True, 1), (0, True, 1), (None, True, 1), (None, False, 1),  # 0-2 or unknown: refresh as before
])
async def test_the_blocking_refresh_after_attempt_three_runs_only_when_the_pool_is_nearly_empty(
    wire, monkeypatch: pytest.MonkeyPatch, healthy: Any, with_attr: bool, expected_calls: int
) -> None:
    monkeypatch.setenv("CAPRIOLE_POOL_LOW_WATERMARK", "0")  # keep the background refill out of this count
    attempts = {"n": 0}

    def three_connect_timeouts_then_ok(**kw: Any) -> None:
        attempts["n"] += 1
        q = kw["out_q"]
        if attempts["n"] <= 3:
            q.put(("exc", Exception("Failed to perform, curl: (28) Connection timed out after 5004 milliseconds")))
            return
        for ev in (("http_200", None), ("text", "ok"), ("done", None)):
            q.put(ev)

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", three_connect_timeouts_then_ok)
    calls = {"n": 0}

    def refresh(_url: str) -> int:
        calls["n"] += 1
        return 0

    gw = _TimeoutThenOkGateway(healthy, with_attr=with_attr)
    assert await _turn(gw, refresh_fn=refresh, idle_timeout_sec=0.5) == "ok"
    assert attempts["n"] == 4 and gw.acquires == 4
    assert calls["n"] == expected_calls and capriole_wire.SYNC_REFRESH_MAX_HEALTHY == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("env, expected", [(None, 5), ("8", 8), ("99", 20), ("junk", 5)])
async def test_pre_connect_timeout_cap_defaults_to_5_and_follows_the_environment(
    wire, monkeypatch: pytest.MonkeyPatch, env: Optional[str], expected: int
) -> None:
    # Round 5 kept the code defaults (test_contract.py pins 5 acquires); :8030 can start with
    # CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS=8 and CAPRIOLE_CONNECT_TIMEOUT_SEC=5.
    if env is None:
        monkeypatch.delenv("CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS", raising=False)
    else:
        monkeypatch.setenv("CAPRIOLE_MAX_PRE_CONNECT_TIMEOUTS", env)
    monkeypatch.setenv("CAPRIOLE_CONNECT_TIMEOUT_SEC", "5")
    seen_connect: List[float] = []

    def connect_timeout(**kw: Any) -> None:
        seen_connect.append(kw["connect_timeout_sec"])
        kw["out_q"].put(("exc", Exception("Failed to perform, curl: (28) Connection timed out after 5004 milliseconds")))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", connect_timeout)
    gw = _TimeoutThenOkGateway(None, with_attr=False)
    with pytest.raises(WireError) as exc:
        await _turn(gw, enable_auto_refresh=False, idle_timeout_sec=0.5, max_proxy_attempts=20)
    assert exc.value.error_type == "transport_timeout" and gw.acquires == expected
    assert set(seen_connect) == {5.0}
    # DEFAULT_CONNECT_TIMEOUT_SEC is read from the environment at import; test_phase3 checks its default.
    assert capriole_wire.DEFAULT_MAX_PRE_CONNECT_TIMEOUTS == 5


# ------------------- round 6 (PROXY-EMPTY-RECOVERY-01): usable count, scan resume, quick retry, ping bursts, tags
import re  # noqa: E402

from litellm.llms.custom_llm import CustomLLMError  # noqa: E402
from litellm.types.utils import ModelResponse  # noqa: E402

HINT_RE = re.compile(r"\breason=(pool_refreshing|pool_exhausted|ping_burst_throttled) retry_after_sec=(\d+)\b")


def _hint(message: str) -> Any:
    found = HINT_RE.search(message)
    assert found, message
    return found.group(1), int(found.group(2))


@pytest.fixture
def gateway_8029(monkeypatch: pytest.MonkeyPatch):
    """The real ProxyGatewayClient on a fake httpx client; state holds what :8029 answers and what was asked."""
    state: Dict[str, Any] = {"healthy": 30, "health": {"provider_blocked_count": 0}, "delay": 0.0, "acquires": 0, "health_gets": 0}

    class _Http:
        def __init__(self, **kw: Any) -> None:
            self.timeout = kw.get("timeout")

        async def __aenter__(self) -> "_Http":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def post(self, url: str, json: Any = None) -> Any:
            if url.endswith("/acquire"):
                state["acquires"] += 1
                return _Resp({"ok": True, "proxy_url": f"http://45.30.0.{state['acquires']}:8080", "healthy_count": state["healthy"]})
            return _Resp({"ok": True})

        async def get(self, url: str) -> Any:
            assert url == f"{GW}/health" and self.timeout <= 1.5
            state["health_gets"] += 1
            await asyncio.sleep(state["delay"])
            if isinstance(state["health"], Exception):
                raise state["health"]
            return _Resp(state["health"])

    monkeypatch.setattr(capriole_wire.httpx, "AsyncClient", _Http)
    return capriole_wire.ProxyGatewayClient(GW), state


async def _drain() -> None:
    while capriole_wire._LOW_WATERMARK_TASKS or capriole_wire._REFRESH_TASKS:
        await asyncio.gather(*capriole_wire._LOW_WATERMARK_TASKS, *capriole_wire._REFRESH_TASKS)
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("health, refreshes", [
    ({"provider_blocked_count": 25}, 1),  # 30 healthy, 25 in a provider cooldown: 5 usable <= 8
    ({"provider_blocked_count": 5}, 0),
    ({"status": "ok"}, 0), ("not a dict", 0), (RuntimeError("404 Not Found"), 0),  # no usable answer: healthy_count alone
])
async def test_low_watermark_counts_only_proxies_outside_a_provider_cooldown(wire, gateway_8029, health: Any, refreshes: int) -> None:
    gw, state = gateway_8029
    state["health"] = health
    calls = {"n": 0}

    def refresh(_url: str) -> int:
        calls["n"] += 1
        return 4

    for _ in range(3):
        assert await _turn(gw, refresh_fn=refresh) == "ok"
        await _drain()
    assert calls["n"] == refreshes and state["health_gets"] == 1  # one cached answer, a failed one included


@pytest.mark.asyncio
async def test_health_is_not_asked_when_the_count_is_low_anyway_and_never_delays_the_turn(wire, gateway_8029) -> None:
    gw, state = gateway_8029
    calls: List[str] = []
    state.update(healthy=30, delay=0.6, health={"provider_blocked_count": 28})
    t0 = time.monotonic()
    assert await _turn(gw, refresh_fn=lambda u: calls.append(u) or 1) == "ok"
    assert time.monotonic() - t0 < 0.4 and not calls  # /health is still being read in the background
    await _drain()
    assert len(calls) == 1 and state["health_gets"] == 1
    capriole_wire._LAST_REFRESH_AT, state["healthy"] = 0.0, 3
    gw._blocked_cache = None
    assert await _turn(gw, refresh_fn=lambda u: calls.append(u) or 1) == "ok"
    await _drain()
    assert len(calls) == 2 and state["health_gets"] == 1


@pytest.mark.asyncio
async def test_health_answer_is_cached_for_10_to_15_seconds(gateway_8029, monkeypatch: pytest.MonkeyPatch) -> None:
    gw, state = gateway_8029
    state["health"] = {"provider_blocked_count": 7}
    assert 10 <= capriole_wire.HEALTH_CACHE_TTL_SEC <= 15
    assert [await gw.provider_blocked_count() for _ in range(3)] == [7, 7, 7] and state["health_gets"] == 1
    gw._blocked_cache = (time.monotonic() - 0.01, 7)  # expired
    state["health"] = {"provider_blocked_count": 2}
    assert await gw.provider_blocked_count() == 2 and state["health_gets"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("health, sync_refreshes", [
    ({"provider_blocked_count": 19}, 1), ({"provider_blocked_count": 0}, 0), (RuntimeError("down"), 0),
])
async def test_blocking_refresh_after_attempt_three_uses_the_usable_count(
    wire, gateway_8029, monkeypatch: pytest.MonkeyPatch, health: Any, sync_refreshes: int
) -> None:
    gw, state = gateway_8029
    state.update(healthy=20, health=health)
    monkeypatch.setattr(capriole_wire, "_maybe_schedule_low_watermark_refresh", lambda *_a: None)
    attempts, calls = {"n": 0}, {"n": 0}

    def stream(**kw: Any) -> None:
        attempts["n"] += 1
        events = [("exc", Exception("curl: (28) Connection timed out after 5004 milliseconds"))]
        for ev in events if attempts["n"] <= 3 else (("http_200", None), ("text", "ok"), ("done", None)):
            kw["out_q"].put(ev)

    def refresh(_url: str) -> int:
        calls["n"] += 1
        return 0

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", stream)
    assert await _turn(gw, refresh_fn=refresh, idle_timeout_sec=0.5) == "ok"
    assert calls["n"] == sync_refreshes and state["health_gets"] == 1


# ---- scan resume
def _fresh(monkeypatch: pytest.MonkeyPatch, cands: List[str]) -> None:
    def collect() -> List[str]:
        pr._COLLECT_STATE.yaml_count = len(cands)
        return list(cands)

    monkeypatch.setattr(pr, "collect_candidates", collect)


def test_after_zero_hits_a_fresh_yaml_scan_goes_on_and_returns_to_the_top_once_something_is_found(
    refresher, monkeypatch: pytest.MonkeyPatch
) -> None:
    gw = _CappedGateway([], healthy=0)
    live = {"from": 10_000}
    probed = refresher(gw, _cands(400), live=lambda u: _idx(u) >= live["from"], delay=0.03)
    _fresh(monkeypatch, _cands(400))
    seq = pr.scan_report()[0]
    assert pr.refresh_gateway_proxies(GW, budget_sec=0.25, wave_size=20) == 0
    first = {_idx(u) for u in probed}
    cursor = pr._SCAN_CURSOR
    assert 0 in first and 0 < cursor < 400 and pr.scan_report() == (seq + 1, 400 - len(first))
    probed.clear()
    live["from"] = cursor  # everything after the first scan's reach is alive
    assert pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=5.0, wave_size=20) >= 5
    assert min(_idx(u) for u in probed) == cursor and not first & {_idx(u) for u in probed}
    assert pr.scan_report()[1] == 0
    probed.clear()
    live["from"] = 0
    pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=5.0, wave_size=20)
    assert 0 in {_idx(u) for u in probed}  # after a success: from the top again


def test_a_finished_pass_without_hits_starts_over_from_the_top(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    probed = refresher(_CappedGateway([], healthy=0), _cands(120), live=lambda u: False, delay=0.03)
    _fresh(monkeypatch, _cands(120))
    seen: List[int] = []
    for _ in range(30):
        assert pr.refresh_gateway_proxies(GW, budget_sec=0.1, wave_size=20) == 0
        if pr.scan_report()[1] == 0:
            break
    seen = [_idx(u) for u in probed]
    assert sorted(seen) == list(range(120))  # several refreshes, every candidate exactly once
    probed.clear()
    pr.refresh_gateway_proxies(GW, budget_sec=0.1, wave_size=20)
    assert 0 in {_idx(u) for u in probed}


def test_resume_does_not_jump_over_candidates_when_the_list_got_shorter(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    probed = refresher(_CappedGateway([], healthy=0), _cands(200), live=lambda u: False, delay=0.03)
    _fresh(monkeypatch, _cands(200))
    pr.refresh_gateway_proxies(GW, budget_sec=0.2, wave_size=20)
    first = {_idx(u) for u in probed}
    assert 20 <= len(first) < 200
    probed.clear()
    _fresh(monkeypatch, [u for u in _cands(200) if not (_idx(u) in first and _idx(u) % 2)])  # e.g. certificate failures
    pr.refresh_gateway_proxies(GW, budget_sec=10.0, wave_size=20)
    assert {_idx(u) for u in probed} == set(range(200)) - first


# ---- quick second attempt, cooldown, waiting within the turn budget
@pytest.fixture
def scripted_refresh(wire, monkeypatch: pytest.MonkeyPatch):
    """refresh_gateway_proxies stand-in: each run takes the next (added, left unscanned) pair, the last one repeats."""
    gw, _calls, _install = wire
    log: Dict[str, Any] = {"n": 0, "now": 0, "peak": 0}

    def install(*script: Any, delay: float = 0.05) -> Dict[str, Any]:
        def refresh(_url: str) -> int:
            log["n"] += 1
            log["now"] += 1
            log["peak"] = max(log["peak"], log["now"])
            added, unscanned = script[min(log["n"], len(script)) - 1]
            time.sleep(delay)
            pr._finish_scan(unscanned)
            gw.filled = gw.filled or added > 0
            log["now"] -= 1
            return added

        monkeypatch.setattr(pr, "refresh_gateway_proxies", refresh)
        return log

    return gw, install


@pytest.mark.asyncio
async def test_one_quick_second_attempt_after_zero_hits_can_save_the_turn(scripted_refresh) -> None:
    gw, install = scripted_refresh
    log = install((0, 600), (6, 0))
    texts = await asyncio.gather(*(_turn(gw) for _ in range(5)))
    assert texts == ["ok"] * 5 and log["n"] == 2 and log["peak"] == 1
    assert capriole_wire._CONSECUTIVE_ZERO_REFRESHES == 0  # reset by the refresh that added proxies


@pytest.mark.asyncio
async def test_two_empty_refreshes_in_a_row_start_the_full_cooldown(scripted_refresh, monkeypatch: pytest.MonkeyPatch) -> None:
    gw, install = scripted_refresh
    log = install((0, 600), (0, 400))
    results = await asyncio.gather(*(_turn(gw) for _ in range(10)), return_exceptions=True)
    assert log["n"] == 2 and capriole_wire._CONSECUTIVE_ZERO_REFRESHES == 2  # ten requests, no refresh storm
    for r in results:
        assert isinstance(r, WireError) and r.status_code == 503 and r.error_type == "proxy_gateway_unavailable"
    reason, wait = _hint(results[-1].message)
    assert reason == "pool_exhausted" and 15 <= wait <= capriole_wire.MIN_REFRESH_INTERVAL_SEC
    with pytest.raises(WireError):
        await _turn(gw)
    assert log["n"] == 2  # still cooling down
    monkeypatch.setattr(capriole_wire, "_LAST_REFRESH_AT", time.monotonic() - capriole_wire.MIN_REFRESH_INTERVAL_SEC - 1)
    with pytest.raises(WireError):
        await _turn(gw)
    assert log["n"] == 3  # one more after the cooldown, and again no quick second one


@pytest.mark.asyncio
async def test_no_quick_retry_when_the_whole_list_was_scanned(scripted_refresh) -> None:
    gw, install = scripted_refresh
    pr._finish_scan(500)  # an older refresh's leftover must not count
    log = install((0, 0))
    with pytest.raises(WireError) as exc:
        await _turn(gw)
    assert log["n"] == 1 and _hint(exc.value.message)[0] == "pool_exhausted"


@pytest.mark.asyncio
async def test_a_request_that_finds_a_refresh_running_waits_for_it_and_uses_its_proxies(scripted_refresh) -> None:
    gw, install = scripted_refresh
    log = install((8, 0), delay=0.5)
    running = asyncio.create_task(capriole_wire._maybe_refresh_gateway(GW, None))
    await asyncio.sleep(0.1)
    t0 = time.monotonic()
    assert await _turn(gw, total_timeout_sec=10.0) == "ok"
    assert 0.3 <= time.monotonic() - t0 < 2.0 and log["n"] == 1 and await running == 8


@pytest.mark.asyncio
async def test_waiting_for_a_refresh_stops_with_the_turn_budget_and_the_refresh_goes_on(scripted_refresh) -> None:
    gw, install = scripted_refresh
    log = install((8, 0), delay=1.2)
    t0 = time.monotonic()
    results = await asyncio.gather(*(_turn(gw, total_timeout_sec=1.4) for _ in range(3)), return_exceptions=True)
    assert time.monotonic() - t0 < 0.9
    for r in results:
        assert isinstance(r, WireError) and r.error_type == "proxy_gateway_unavailable"
        reason, wait = _hint(r.message)
        assert reason == "pool_refreshing" and 3 <= wait <= 25
    assert await _turn(gw, total_timeout_sec=10.0) == "ok"  # the next request finds the same refresh and its proxies
    await _drain()
    assert log["n"] == 1 and log["peak"] == 1 and capriole_wire._LAST_REFRESH_ADDED == 8


# ---- error text
@pytest.mark.asyncio
async def test_pool_errors_keep_their_old_text_and_end_with_the_hint(scripted_refresh) -> None:
    gw, install = scripted_refresh
    install((0, 0))
    with pytest.raises(WireError) as exc:
        await _turn(gw)
    text = custom_handler._translate_exception(exc.value).message
    assert re.fullmatch(r"proxy_gateway_unavailable: :8029 /acquire failed: 503 reason=pool_exhausted retry_after_sec=\d+", text)
    with pytest.raises(WireError) as plain:  # no refresh in play: nothing to promise, text as before
        await _turn(gw, enable_auto_refresh=False)
    assert plain.value.message == ":8029 /acquire failed: 503"


# ---- bare ping bursts
class _PingHandler:
    """CaprioleGuestLLM with a counting wire; the guard is on, as for live traffic."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, enable: bool = True) -> None:
        self.wire_calls = 0
        if enable:
            monkeypatch.setenv("CAPRIOLE_PING_BURST_IN_TESTS", "1")

        async def fake_wire(**_kw: Any) -> str:
            self.wire_calls += 1
            await asyncio.sleep(0.01)
            return "pong"

        self.fake_wire = fake_wire
        self.llm = custom_handler.CaprioleGuestLLM(wire_caller=fake_wire)

    def args(self, messages: List[Dict[str, Any]], model: str = "m", **params: Any) -> Dict[str, Any]:
        return dict(
            model=f"capriole_guest/{model}", messages=messages, api_base="", custom_prompt_dict={}, model_response=ModelResponse(),
            print_verbose=lambda *_a, **_k: None, encoding=None, api_key=None, logging_obj=None, optional_params=params,
            litellm_params={"auth_mode": "guest", "upstream_model": model})

    async def ask(self, messages: List[Dict[str, Any]], model: str = "m", headers: Any = None, **params: Any) -> str:
        return (await self.llm.acompletion(**self.args(messages, model, **params), headers=headers or {})).choices[0].message.content


PING = [{"role": "user", "content": "ping"}]
_READ_TOOL = [{"type": "function", "function": {"name": "read", "description": "Read", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


@pytest.mark.asyncio
async def test_a_burst_of_bare_pings_across_models_is_cut_after_three(monkeypatch: pytest.MonkeyPatch) -> None:
    h = _PingHandler(monkeypatch)
    results = await asyncio.gather(*(h.ask(PING, model=f"model-{i}") for i in range(17)), return_exceptions=True)
    refused = [r for r in results if isinstance(r, Exception)]
    assert results.count("pong") == 3 and len(refused) == 14 and h.wire_calls == 3  # refused before any proxy is used
    for r in refused:
        assert isinstance(r, CustomLLMError) and r.status_code == 503 and r.message.startswith("ping_burst_throttled: ")
        reason, wait = _hint(r.message)
        assert reason == "ping_burst_throttled" and 1 <= wait <= 5
        assert "proxy_gateway_unavailable" not in r.message
    with pytest.raises(CustomLLMError) as exc:  # the streaming path is covered as well
        async for _ in h.llm.astreaming(**h.args(PING)):
            pass
    assert exc.value.status_code == 503 and _hint(exc.value.message)[0] == "ping_burst_throttled"


@pytest.mark.asyncio
async def test_real_requests_are_never_throttled_even_during_a_ping_burst(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = _PingHandler(monkeypatch)
    await asyncio.gather(*(h.ask(PING) for _ in range(10)), return_exceptions=True)
    h.wire_calls = 0
    with_ws = [{"role": "system", "content": f"Working directory: {tmp_path}"}, *PING]
    with_history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, *PING]
    long_text = [{"role": "user", "content": "p" * 65}]
    jobs = [h.ask(PING, tools=_READ_TOOL) for _ in range(12)]
    jobs += [h.ask(m) for m in (with_ws, with_history, long_text) for _ in range(12)]
    results = await asyncio.gather(*jobs, return_exceptions=True)
    assert [r for r in results if isinstance(r, Exception)] == [] and h.wire_calls >= 48


@pytest.mark.asyncio
async def test_single_pings_pass_and_the_window_slides(monkeypatch: pytest.MonkeyPatch) -> None:
    h = _PingHandler(monkeypatch)
    monkeypatch.setenv("CAPRIOLE_PING_BURST_WINDOW_SEC", "0.4")
    for _ in range(2):
        assert [await h.ask(PING) for _ in range(3)] == ["pong"] * 3
        with pytest.raises(CustomLLMError):
            await h.ask(PING)
        await asyncio.sleep(0.45)
    monkeypatch.setenv("CAPRIOLE_PING_BURST_MAX", "0")  # switched off
    assert [await h.ask(PING) for _ in range(8)] == ["pong"] * 8


@pytest.mark.asyncio
async def test_the_ping_guard_is_on_for_live_traffic_and_off_for_offline_tests_and_title_hops(monkeypatch: pytest.MonkeyPatch) -> None:
    h = _PingHandler(monkeypatch, enable=False)
    monkeypatch.delenv("CAPRIOLE_PING_BURST_IN_TESTS", raising=False)
    assert [await h.ask(PING) for _ in range(6)] == ["pong"] * 6  # injected wire caller
    monkeypatch.setattr(custom_handler, "call_capriole_guest_text", h.fake_wire)
    h.llm = custom_handler.CaprioleGuestLLM(stream_url="http://127.0.0.1:1/x")
    assert [await h.ask(PING) for _ in range(6)] == ["pong"] * 6  # local upstream
    h.llm = custom_handler.CaprioleGuestLLM()  # as :8030 builds it
    hop = {"X-OpenCode-Smart-Title-Hop": "1"}
    if custom_handler.is_smart_title_hop(hop):
        assert [await h.ask(PING, headers=hop) for _ in range(6)] == ["pong"] * 6
    assert [await h.ask(PING) for _ in range(3)] == ["pong"] * 3
    with pytest.raises(CustomLLMError):
        await h.ask(PING)


# ---- round 8 (POOL-ZOMBIE-CIRCUITS-01): open_circuits/usable_count awareness and honest /reload counting
@pytest.mark.asyncio
@pytest.mark.parametrize("health, refreshes", [
    ({"provider_blocked_count": 5, "open_circuits": 20}, 1),          # 30 - 5 - 20 = 5 <= 8 (without usable_count key)
    ({"provider_blocked_count": 5, "open_circuits": 2, "usable_count": 4}, 1),  # explicit usable_count=4 <= 8
    ({"provider_blocked_count": 5, "open_circuits": 2, "usable_count": 15}, 0), # explicit usable_count=15 > 8
])
async def test_low_watermark_and_sync_refresh_account_for_open_circuits_and_usable_count(
    wire, gateway_8029, health: Any, refreshes: int
) -> None:
    gw, state = gateway_8029
    state["health"] = health
    calls = {"n": 0}

    def refresh(_url: str) -> int:
        calls["n"] += 1
        return 3

    assert await _turn(gw, refresh_fn=refresh) == "ok"
    await _drain()
    assert calls["n"] == refreshes and state["health_gets"] == 1


@pytest.mark.asyncio
async def test_blocking_refresh_after_attempt_three_triggers_when_open_circuits_exhaust_pool(
    wire, gateway_8029, monkeypatch: pytest.MonkeyPatch
) -> None:
    gw, state = gateway_8029
    state.update(healthy=23, health={"provider_blocked_count": 7, "open_circuits": 16, "usable_count": 0})
    monkeypatch.setattr(capriole_wire, "_maybe_schedule_low_watermark_refresh", lambda *_a: None)
    attempts, calls = {"n": 0}, {"n": 0}

    def stream(**kw: Any) -> None:
        attempts["n"] += 1
        events = [("exc", Exception("curl: (28) Connection timed out after 5004 milliseconds"))]
        for ev in events if attempts["n"] <= 3 else (("http_200", None), ("text", "ok"), ("done", None)):
            kw["out_q"].put(ev)

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", stream)
    assert await _turn(gw, refresh_fn=lambda _u: calls.__setitem__("n", calls["n"] + 1) or 2, idle_timeout_sec=0.5) == "ok"
    assert calls["n"] == 1 and state["health_gets"] == 1


def test_duplicate_reload_with_zero_new_or_revived_returns_zero_and_keeps_scan_moving(
    refresher, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _DupGateway(_CappedGateway):
        def post(self, url: str, json: Any = None, **_kw: Any) -> _Resp:
            assert url.endswith("/reload")
            self.reloads.append(json)
            return _Resp({
                "ok": True, "loaded_entries": len(json["proxies"]),
                "newly_added": 0, "circuits_closed": 0,
                "pool_size": len(self.pool), "usable_count": 0,
            })

    gw = _DupGateway(_pool(40), healthy=20)
    cands = _cands(200)
    probed = refresher(gw, cands, live=lambda u: _idx(u) < 10)
    monkeypatch.setattr(pr, "_SCAN_CURSOR", 0)
    with caplog.at_level("WARNING", logger="capriole_proxy.refresher"):
        added = pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=5.0, wave_size=50)
    assert added == 0
    assert pr.scan_report()[1] > 0  # kept unscanned remainder so the next refresh advances past duplicates
    cursor = pr._SCAN_CURSOR
    assert cursor == len(probed) and cursor > 0
    assert "[PROXY_POOL] proxy_refresher summary:" in caplog.text and "added=0" in caplog.text
    probed.clear()
    # Second call resumes from `cursor` rather than repeating indices < cursor
    pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=5.0, wave_size=50)
    assert min(_idx(u) for u in probed) == cursor


def test_reload_returning_circuits_closed_counts_revived_proxies_and_clears_pass(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    class _ReviveGateway(_CappedGateway):
        def post(self, url: str, json: Any = None, **_kw: Any) -> _Resp:
            assert url.endswith("/reload")
            self.reloads.append(json)
            return _Resp({
                "ok": True, "loaded_entries": len(json["proxies"]),
                "newly_added": 1, "circuits_closed": 2,
                "pool_size": len(self.pool) + 1, "usable_count": 3,
            })

    gw = _ReviveGateway(_pool(40), healthy=20)
    refresher(gw, _cands(200), live=lambda u: _idx(u) < 3)
    assert pr.refresh_gateway_proxies(GW, target_hits=3, budget_sec=5.0, wave_size=50) == 3
    assert pr.scan_report()[1] == 0


def test_refresher_skips_already_usable_urls_before_probing_while_keeping_blocked_separate(
    refresher, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _cands(6)
    usable_already = cands[:2]
    blocked_only = cands[2:3]

    class _UsableGateway(_CappedGateway):
        def get(self, url: str, **_kw: Any) -> _Resp:
            if url.endswith("/stats"):
                return _Resp({
                    "health": self.health(),
                    "top_proxies": self.top,
                    "provider_cooldowns": [{"provider": "capriole", "url": u.replace("socks5h://", "socks5://")} for u in blocked_only],
                    "usable_urls": list(usable_already),
                })
            return super().get(url, **_kw)

    gw = _UsableGateway(usable_already + blocked_only, healthy=2, blocked=1)
    probed = refresher(gw, cands)
    added = pr.refresh_gateway_proxies(GW, target_hits=5, budget_sec=5.0, wave_size=20)
    assert added == 3
    assert set(probed) == set(cands[3:6])
    assert not (set(probed) & set(usable_already))
    assert not (set(probed) & set(blocked_only))
    assert pr._blocked_urls_from_gateway(GW) == {blocked_only[0], blocked_only[0].replace("socks5h://", "socks5://")}



# ------------------- PROXY-CACHE-EVICT-HYBRID-01: TLS reason, IPv4 only, curated feeds, active requests, idle pre-warm
@pytest.fixture(autouse=True)
def _no_prewarm_left_running(monkeypatch: pytest.MonkeyPatch):
    for name in ("CAPRIOLE_PREWARM_ENABLED", "CAPRIOLE_PREWARM_INTERVAL_SEC", "CAPRIOLE_PREWARM_TARGET_USABLE",
                 "CAPRIOLE_PREWARM_BUDGET_SEC", "PROXY_CURATED_SOURCES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(capriole_wire, "_PREWARM_REQUESTED", False, raising=False)
    yield
    getattr(pr, "stop_idle_prewarm", lambda: None)()


class _ReportingGateway:
    base_url = GW
    last_healthy_count = 50

    def __init__(self) -> None:
        self.reports: List[Dict[str, Any]] = []
        self.n = 0

    async def acquire(self, **_kw: Any) -> str:
        self.n += 1
        return f"http://45.40.0.{self.n}:8080"

    async def report(self, **kw: Any) -> None:
        self.reports.append(kw)


@pytest.mark.asyncio
@pytest.mark.parametrize("text, reason", [
    ("Failed to perform, curl: (60) SSL certificate problem: self signed certificate", "tls_cert_error"),
    ("CURL_60 while connecting", "tls_cert_error"),
    ("SSL certificate problem: unable to get local issuer certificate", "tls_cert_error"),
    ("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed", "tls_cert_error"),
    ("x" * 400 + " self-signed certificate in chain", "tls_cert_error"),
    ("Failed to perform, curl: (35) TLS connect error, no certificate received", "transport_error"),
    ("Failed to perform, curl: (56) CONNECT tunnel failed, response 502", "transport_error"),
    ("Failed to perform, curl: (28) Connection timed out after 5004 milliseconds", "transport_timeout"),
])
async def test_only_the_listed_tls_texts_are_reported_as_tls_cert_error(
    wire, monkeypatch: pytest.MonkeyPatch, text: str, reason: str
) -> None:
    attempts = {"n": 0}

    def stream(**kw: Any) -> None:
        attempts["n"] += 1
        for ev in [("exc", Exception(text))] if attempts["n"] == 1 else [("http_200", None), ("text", "ok"), ("done", None)]:
            kw["out_q"].put(ev)

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", stream)
    gw = _ReportingGateway()
    assert await _turn(gw, enable_auto_refresh=False, idle_timeout_sec=0.5) == "ok"  # the turn moves on to the next proxy
    assert [r["reason"] for r in gw.reports] == [reason, "ok"] and gw.reports[0]["provider_only"] is False


@pytest.mark.asyncio
async def test_active_requests_are_counted_through_success_error_and_cancel(wire, monkeypatch: pytest.MonkeyPatch) -> None:
    release, seen = threading.Event(), []

    def stream(**kw: Any) -> None:
        seen.append(capriole_wire._ACTIVE_REQUESTS)
        release.wait(5)
        kw["out_q"].put(("exc", Exception("curl: (56) reset")) if kw["message"] == "bad" else ("done", None))

    monkeypatch.setattr(capriole_wire, "_sync_stream_once", stream)
    monkeypatch.setattr(capriole_wire, "_REFRESH_LOCK", None)
    assert capriole_wire._ACTIVE_REQUESTS == 0 and capriole_wire._is_capriole_busy() is False
    gw = _ReportingGateway()
    tasks = [asyncio.create_task(_turn(gw, enable_auto_refresh=False, max_proxy_attempts=1)) for _ in range(3)]
    while len(seen) < 3:
        await asyncio.sleep(0.01)
    assert capriole_wire._ACTIVE_REQUESTS == 3 and capriole_wire._is_capriole_busy() is True
    tasks[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]
    assert capriole_wire._ACTIVE_REQUESTS == 2 and gw.reports[0]["reason"] == "cancelled_by_client"
    release.set()
    assert all(isinstance(r, WireError) for r in await asyncio.gather(*tasks[1:], return_exceptions=True))
    assert capriole_wire._ACTIVE_REQUESTS == 0 and capriole_wire._is_capriole_busy() is False


@pytest.mark.asyncio
async def test_a_running_pool_refresh_counts_as_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capriole_wire, "_REFRESH_LOCK", None)
    async with capriole_wire._get_refresh_lock():
        assert capriole_wire._is_capriole_busy() is True
    assert capriole_wire._is_capriole_busy() is False


# ---- IPv4 only
@pytest.mark.parametrize("url, ok", [
    ("http://[2606:4700::1111]:8080", False), ("socks5h://[2a00:1450:4001::5]:1080", False),
    ("http://user:pw@[2606:4700::1111]:8080", False), ("http://2606:4700::1111:8080", False),
    ("socks5h://2606:4700:1:2:3:4:5:6:1080", False), ("http://45.10.0.1:8080", True), ("http://proxy.example.com:8080", True),
])
def test_ipv6_proxies_are_refused(url: str, ok: bool) -> None:
    assert pr._is_usable_proxy_host(url) is ok and pr._is_usable_proxy_host(url, allow_private=False) is ok


def test_ipv6_lines_never_become_candidates(sources) -> None:
    _http, _yml = sources
    pr.CUSTOM_PROXY_FILES[0].write_text("http://[2606:4700::1111]:8080\nhttp://45.10.0.9:8080\n", encoding="utf-8")
    cands = pr.collect_candidates()
    assert "http://45.10.0.9:8080" in cands and not any("2606" in u for u in cands)


# ---- curated feeds
_CURATED_URLS = [
    "https://raw.githubusercontent.com/ClearProxy/checked-proxy-list/main/http/raw/all.txt",
    "https://raw.githubusercontent.com/ClearProxy/checked-proxy-list/main/socks5/raw/all.txt",
    "https://raw.githubusercontent.com/vakhov/fresh-proxy-list/master/http.txt",
    "https://raw.githubusercontent.com/vakhov/fresh-proxy-list/master/socks5.txt",
    "https://raw.githubusercontent.com/elliottophellia/yakumo/master/results/http/global/http_checked.txt",
    "https://raw.githubusercontent.com/elliottophellia/yakumo/master/results/socks5/global/socks5_checked.txt",
    "https://raw.githubusercontent.com/dpangestuw/Free-Proxy/master/http_proxies.txt",
    "https://raw.githubusercontent.com/dpangestuw/Free-Proxy/master/socks5_proxies.txt",
]


def test_the_eight_curated_feeds_are_exactly_the_approved_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [s["url"] for s in pr.CURATED_CHECKED_SOURCES] == _CURATED_URLS
    assert all(s["scheme"] == ("socks5h" if "socks5" in s["url"] else "http") for s in pr.CURATED_CHECKED_SOURCES)
    assert not any(m in u for u in _CURATED_URLS for m in ("hookzof", "proxifly"))
    monkeypatch.delenv("PROXY_SOURCES_YAML_PATH", raising=False)
    assert pr._curated_enabled() is True
    monkeypatch.setenv("PROXY_CURATED_SOURCES", "0")
    assert pr._curated_enabled() is False and pr.collect_curated_candidates() == []
    monkeypatch.delenv("PROXY_CURATED_SOURCES")
    monkeypatch.setenv("PROXY_SOURCES_YAML_PATH", "x.yaml")
    assert pr._curated_enabled() is False


def test_curated_feeds_share_the_source_slots_and_repeat_no_address(sources, monkeypatch: pytest.MonkeyPatch) -> None:
    http, yml = sources
    yml.write_text(_mini_yaml() + "\n".join([
        '  - id: "vakhov_dup"', f'    url: "{_CURATED_URLS[3]}"', '    tier: "curated_api"', '    parser: "raw_lines"',
        '    protocol: "socks5h"', "    weight: 9.0", "    enabled: true"]) + "\n", encoding="utf-8")
    monkeypatch.setenv("PROXY_CURATED_SOURCES", "1")
    base_get, curated_calls = http.get, []

    def get(url: str, **kw: Any) -> Any:
        if url not in _CURATED_URLS:
            return base_get(url, **kw)
        curated_calls.append(url)
        n = _CURATED_URLS.index(url)
        lines = [f"45.{60 + n}.0.{i}:8080" for i in range(1, 101)] + ["45.99.0.1:3128", "192.168.50.1:3128"]
        random.shuffle(lines)
        return type("R", (), {"status_code": 200, "text": "\n".join(lines)})()

    monkeypatch.setattr(pr.cffi_requests, "get", get)
    monkeypatch.setattr(pr, "YAML_MAX_CANDIDATES_PER_SOURCE", 102)
    seen: set = set()
    for _ in range(12):
        monkeypatch.setattr(pr, "_SOURCE_STATE", {})
        curated_calls.clear()
        http.calls.clear()
        cands = pr.collect_candidates()
        assert len(curated_calls) == 4 == len(set(curated_calls)) and sum("socks5" in u for u in curated_calls) == 2
        assert len(_yaml_hosts(http.hosts())) <= pr.YAML_MAX_SOURCES_PER_CALL - 4
        ports = [pr._host_port(u) for u in cands if "@" not in u]
        assert len(ports) == len(set(ports)) and ("45.99.0.1", 3128) in ports
        assert cands[0] == "http://192.168.50.1:3128"  # the owner's own line wins over the public copy
        seen |= set(curated_calls)
    assert seen == set(_CURATED_URLS)  # all of them get their turn
    monkeypatch.undo()
    assert pr.YAML_MAX_CANDIDATES_PER_SOURCE == 60


# ---- idle pre-warm
@pytest.fixture
def prewarm(monkeypatch: pytest.MonkeyPatch):
    state: Dict[str, Any] = {"health": {"pool_size": 20, "healthy_count": 20, "provider_blocked_count": 0, "open_circuits": 0,
                                         "usable_count": 4, "top_proxies": []}, "runs": []}
    monkeypatch.setattr(pr, "_read_pool_health", lambda _base: state["health"])
    monkeypatch.setattr(pr, "refresh_gateway_proxies", lambda url, **kw: state["runs"].append({"url": url, **kw}) or 3)
    monkeypatch.setenv("CAPRIOLE_PREWARM_ENABLED", "1")
    return state


def test_prewarm_runs_once_with_a_small_budget_when_the_pool_is_low(prewarm) -> None:
    assert pr.maybe_run_idle_prewarm(lambda: False, gateway_url=GW) == {"action": "ran", "added": 3}
    run = prewarm["runs"][0]
    assert run["url"] == GW and run["background"] is True and run["target_hits"] == 11 and run["budget_sec"] == 15.0
    assert run["wave_size"] <= 60 and run["stop_fn"]() is False
    assert pr.DEFAULT_PREWARM_INTERVAL_SEC == 600.0


@pytest.mark.parametrize("busy, health, action", [
    (True, {}, "busy"), (False, {"usable_count": 15}, "target_reached"), (False, {"pool_size": 98}, "pool_full"),
    (False, None, "gateway_unavailable"), (False, {"usable_count": None, "healthy_count": 30, "open_circuits": 5}, "target_reached"),
])
def test_prewarm_skips(prewarm, busy: bool, health: Any, action: str) -> None:
    prewarm["health"] = None if health is None else {**prewarm["health"], **health}
    assert pr.maybe_run_idle_prewarm(lambda: busy) == {"action": action, "added": 0} and prewarm["runs"] == []


def test_prewarm_is_off_by_default_and_starts_no_thread(prewarm, monkeypatch: pytest.MonkeyPatch) -> None:
    for flag in (None, "0", "true"):
        monkeypatch.delenv("CAPRIOLE_PREWARM_ENABLED") if flag is None else monkeypatch.setenv("CAPRIOLE_PREWARM_ENABLED", flag)
        assert pr.maybe_run_idle_prewarm(lambda: False)["action"] == "disabled"
        assert pr.start_idle_prewarm_if_enabled(lambda: False) is False
        assert capriole_wire.start_idle_prewarm_once() is False
    assert prewarm["runs"] == [] and not any(t.name == "capriole-idle-prewarm" for t in threading.enumerate())


def test_prewarm_timer_is_single_survives_errors_and_stops(prewarm, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPRIOLE_PREWARM_INTERVAL_SEC", "0.05")
    calls = {"n": 0}

    def busy() -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return calls["n"] < 4

    assert pr.start_idle_prewarm_if_enabled(busy) is True and pr.start_idle_prewarm_if_enabled(busy) is True
    assert sum(t.name == "capriole-idle-prewarm" for t in threading.enumerate()) == 1
    end = time.monotonic() + 5
    while not prewarm["runs"] and time.monotonic() < end:
        time.sleep(0.02)
    pr.stop_idle_prewarm()
    assert prewarm["runs"] and not any(t.name == "capriole-idle-prewarm" for t in threading.enumerate())


@pytest.mark.asyncio
async def test_the_first_live_turn_starts_prewarm_once_and_local_turns_never(wire, monkeypatch: pytest.MonkeyPatch) -> None:
    started: List[Dict[str, Any]] = []
    monkeypatch.setattr(pr, "start_idle_prewarm_if_enabled", lambda **kw: started.append(kw) or True)
    monkeypatch.setenv("CAPRIOLE_PREWARM_ENABLED", "1")
    gw = _ReportingGateway()
    assert await _turn(gw, enable_auto_refresh=False) == "ok" and started == []  # local upstream: an offline test
    auth = AuthContext(mode="guest", headers=GUEST_APP_HEADERS, cookies={}, requires_proxy=True)
    for _ in range(3):  # the stream itself is a fake; only the address is not a local one
        assert await capriole_wire.call_capriole_guest_text(
            model_key="m", message="hi", history=[], auth_ctx=auth, gateway=gw, enable_auto_refresh=False,
            stream_url="https://upstream.test/x") == "ok"
    assert started == [{"is_busy_fn": capriole_wire._is_capriole_busy, "gateway_url": GW}]


def test_background_refresh_is_one_wave_and_leaves_the_on_demand_scan_state_alone(refresher, monkeypatch: pytest.MonkeyPatch) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(400), live=lambda u: _idx(u) % 10 == 0)
    monkeypatch.setattr(pr, "_SCAN_CURSOR", 123)
    report = pr.scan_report()
    added = pr.refresh_gateway_proxies(GW, target_hits=99, budget_sec=5.0, wave_size=40, background=True)
    assert len(probed) == 40 and added == sum(_idx(u) % 10 == 0 for u in probed)
    assert pr._SCAN_CURSOR == 123 and pr.scan_report() == report and not pr._PASS_SETTLED


def test_background_refresh_stops_as_soon_as_a_request_arrives(refresher) -> None:
    gw = _CappedGateway([], healthy=0)
    probed = refresher(gw, _cands(400), live=lambda u: True, delay=0.1)
    t0 = time.monotonic()
    pr.refresh_gateway_proxies(GW, target_hits=999, budget_sec=10.0, wave_size=200, background=True,
                               stop_fn=lambda: time.monotonic() - t0 > 0.25)
    assert time.monotonic() - t0 < 1.5 and 0 < len(probed) < 150


def test_nothing_in_8030_names_the_cache_file() -> None:
    for name in ("proxy_refresher.py", "capriole_wire.py"):
        assert "proxies_capriole_cache" not in (ROOT / name).read_text(encoding="utf-8")


# ------------------- PROXY-HEALTH-UNHEALTHY-FIX-01 (T-84 Fix B + Fix C): local health probe + adaptive prewarm
@pytest.mark.asyncio
async def test_litellm_health_probe_short_circuits_locally_with_zero_wire_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    h = _PingHandler(monkeypatch, enable=False)
    monkeypatch.setenv("CAPRIOLE_LOCAL_HEALTH_PROBE_IN_TESTS", "1")
    for text in ("Hey how's it going?", "  hey,   how's it going? ", "What's 1 + 1?"):
        msg = [{"role": "user", "content": text}]
        assert await h.ask(msg) == "ok"
        streamed: List[str] = []
        async for chunk in h.llm.astreaming(**h.args(msg)):
            if chunk.get("text"):
                streamed.append(chunk["text"])
        assert "".join(streamed) == "ok"
    assert h.wire_calls == 0

    # Non-health user questions, multi-turn history, and tool-bearing requests still hit the wire normally
    assert await h.ask([{"role": "user", "content": "6+6؟"}]) == "pong"
    assert await h.ask([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "What's 1 + 1?"},
    ]) == "pong"
    assert await h.ask([{"role": "user", "content": "Hey how's it going?"}], tools=_READ_TOOL) == "pong"
    assert h.wire_calls == 3

    # Opt-out flag CAPRIOLE_LOCAL_HEALTH_PROBE=0 restores forwarding
    monkeypatch.setenv("CAPRIOLE_LOCAL_HEALTH_PROBE", "0")
    assert await h.ask([{"role": "user", "content": "What's 1 + 1?"}]) == "pong"
    assert h.wire_calls == 4


def test_adaptive_prewarm_interval_and_starvation_wave_size(prewarm, monkeypatch: pytest.MonkeyPatch) -> None:
    assert pr._compute_prewarm_interval_sec(0, 15, zero_streak=0) == 60.0
    assert pr._compute_prewarm_interval_sec(3, 15, zero_streak=1) == 120.0
    assert pr._compute_prewarm_interval_sec(2, 15, zero_streak=2) == 180.0
    assert pr._compute_prewarm_interval_sec(2, 15, zero_streak=9) == 180.0
    assert pr._compute_prewarm_interval_sec(8, 15, zero_streak=0) == 300.0
    assert pr._compute_prewarm_interval_sec(15, 15, zero_streak=0) == 600.0

    monkeypatch.setenv("CAPRIOLE_PREWARM_INTERVAL_SEC", "42")
    assert pr._compute_prewarm_interval_sec(0, 15, zero_streak=0) == 42.0
    monkeypatch.delenv("CAPRIOLE_PREWARM_INTERVAL_SEC")

    prewarm["health"]["usable_count"] = 2
    assert pr.maybe_run_idle_prewarm(lambda: False, gateway_url=GW) == {"action": "ran", "added": 3}
    assert prewarm["runs"][-1]["wave_size"] == pr.PREWARM_STARVE_WAVE_SIZE == 80
    assert prewarm["runs"][-1]["budget_sec"] == pr.PREWARM_STARVE_BUDGET_SEC == 20.0

    prewarm["health"]["usable_count"] = 8
    assert pr.maybe_run_idle_prewarm(lambda: False, gateway_url=GW) == {"action": "ran", "added": 3}
    assert prewarm["runs"][-1]["wave_size"] == pr.PREWARM_WAVE_SIZE == 40
    assert prewarm["runs"][-1]["budget_sec"] == pr.DEFAULT_PREWARM_BUDGET_SEC == 15.0

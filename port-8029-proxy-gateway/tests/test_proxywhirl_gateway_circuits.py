"""Unit + regression tests for :8029 ProxyWhirl Gateway circuit-breaker recovery (POOL-ZOMBIE-CIRCUITS-01)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import pathlib
import sys
import time

from fastapi import HTTPException
import pybreaker
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_GATEWAY_DIR = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_GATEWAY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from proxywhirl_gateway import GatewayEngine, HealthStatus  # noqa: E402


def _make_engine(proxies: list[dict]) -> GatewayEngine:
    eng = GatewayEngine(auto_load=False, cache_files=[])
    eng.reload_proxies(proxies, replace=True, default_provider="capriole")
    return eng


def test_breaker_closes_automatically_after_cooldown_expires() -> None:
    url = "socks5://45.10.0.1:1080"
    eng = _make_engine([{"url": url, "ms": 250.0, "verified_at": time.time(), "provider_key": "capriole"}])

    acq = eng.acquire(session_key="s1", provider_key="capriole")
    assert acq["ok"] is True

    # Two failed reports trip pybreaker (fail_max=2) -> open_circuits=1, usable_count=0
    eng.report(proxy_url=url, session_key="s1", provider_key="capriole", ok=False, reason="transport_timeout")
    eng.report(proxy_url=url, session_key="s1", provider_key="capriole", ok=False, reason="transport_timeout")
    h1 = eng.health()
    assert h1["open_circuits"] == 1
    assert h1["usable_count"] == 0
    with pytest.raises(HTTPException) as exc:
        eng.acquire(session_key="s2", provider_key="capriole")
    assert exc.value.status_code == 503

    # Once _breaker_open_until expires, health()/acquire() close the pybreaker state so proxy isn't a permanent zombie
    eng._breaker_open_until[url] = time.time() - 1.0
    h2 = eng.health()
    assert h2["open_circuits"] == 0
    assert h2["usable_count"] == 1
    acq2 = eng.acquire(session_key="s2", provider_key="capriole")
    assert acq2["ok"] is True


def test_expired_pybreaker_without_deadline_map_closes_via_opened_at() -> None:
    url = "socks5://45.10.0.2:1080"
    eng = _make_engine([{"url": url, "ms": 220.0, "verified_at": time.time(), "provider_key": "capriole"}])
    cb = eng._get_breaker(url)
    for _ in range(2):
        try:
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        except (RuntimeError, pybreaker.CircuitBreakerError):
            pass
    assert eng.health()["open_circuits"] == 1

    # Simulate opened_at older than reset_timeout without calling cb.call()
    cb._state_storage.opened_at = datetime.now(timezone.utc) - timedelta(seconds=60)
    h = eng.health()
    assert h["open_circuits"] == 0
    assert h["usable_count"] == 1
    assert eng.acquire(session_key="s3", provider_key="capriole")["ok"] is True


def test_reload_with_verified_at_closes_open_breaker_and_respects_provider_cooldown() -> None:
    p_open = "socks5://45.10.0.3:1080"
    p_blocked = "socks5://45.10.0.4:1080"
    p_clean = "socks5://45.10.0.5:1080"
    now = time.time()
    eng = _make_engine([
        {"url": p_open, "ms": 180.0, "verified_at": now, "provider_key": "capriole"},
        {"url": p_blocked, "ms": 190.0, "verified_at": now, "provider_key": "capriole"},
        {"url": p_clean, "ms": 200.0, "verified_at": now, "provider_key": "capriole"},
    ])

    # Open circuit on p_open and mark DEAD; put p_blocked into provider cooldown
    eng.report(proxy_url=p_open, provider_key="capriole", ok=False, reason="transport_timeout")
    eng.report(proxy_url=p_open, provider_key="capriole", ok=False, reason="transport_timeout")
    pid_open = eng._url_to_id[p_open]
    eng._pool.get_proxy_by_id(eng._pool.get_proxy_by_id and __import__("uuid").UUID(pid_open)).health_status = HealthStatus.DEAD
    eng.report(proxy_url=p_blocked, provider_key="capriole", ok=False, reason="guest_warning", cooldown_sec=600.0, provider_only=True)

    assert eng.health()["usable_count"] == 1  # only p_clean
    st_before = eng.stats()
    assert st_before["usable_urls"] == [p_clean]

    # Reload p_open (verified) + p_clean (duplicate) + p_blocked (must stay provider-blocked!)
    res = eng.reload_proxies([
        {"url": p_open, "ms": 150.0, "verified_at": time.time(), "provider_key": "capriole"},
        {"url": p_clean, "ms": 200.0, "verified_at": time.time(), "provider_key": "capriole"},
        {"url": p_blocked, "ms": 160.0, "verified_at": time.time(), "provider_key": "capriole"},
    ], replace=False, default_provider="capriole")
    assert res["newly_added"] == 0
    assert res["circuits_closed"] == 1
    assert res["usable_count"] == 2
    assert set(eng.stats()["usable_urls"]) == {p_open, p_clean}
    assert eng._provider_cooldowns[("capriole", p_blocked)] > time.time()

    # Reloading same healthy duplicates reports 0 newly_added and 0 circuits_closed
    res_dup = eng.reload_proxies([
        {"url": p_clean, "ms": 200.0, "verified_at": time.time(), "provider_key": "capriole"},
    ], replace=False, default_provider="capriole")
    assert res_dup["newly_added"] == 0
    assert res_dup["circuits_closed"] == 0


def test_load_default_sources_skips_stale_cache_files_and_loads_fresh_ones(tmp_path: pathlib.Path) -> None:
    stale = tmp_path / "stale_cache.json"
    fresh = tmp_path / "fresh_cache.json"
    stale_url = "socks5://45.10.0.91:1080"
    fresh_url = "socks5://45.10.0.92:1080"
    stale.write_text(json.dumps([{"url": stale_url, "ms": 100.0, "provider_key": "capriole"}]), encoding="utf-8")
    fresh.write_text(json.dumps([{"url": fresh_url, "ms": 120.0, "provider_key": "capriole"}]), encoding="utf-8")
    old = time.time() - (26 * 3600)
    os.utime(stale, (old, old))

    eng = GatewayEngine(auto_load=True, cache_files=[stale, fresh])
    assert stale_url not in eng._url_to_id
    assert fresh_url in eng._url_to_id


# ---------------------------------------------------------------- PROXY-CACHE-EVICT-HYBRID-01: cache file and eviction
import subprocess  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

import proxywhirl_gateway as gwmod  # noqa: E402

HOUR = 3600.0


@pytest.fixture(autouse=True)
def _isolated_gateway(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    """No PROXYWHIRL_* value of this machine, and neither the real cache file nor the owner's own lists in reach."""
    for name in [n for n in os.environ if n.startswith("PROXYWHIRL_")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(gwmod, "DEFAULT_CUSTOM_PROXY_FILES", [])
    monkeypatch.setattr(gwmod, "DEFAULT_CACHE_FILES", [tmp_path / "real" / "proxies_capriole_cache.json"])
    yield
    for eng in list(getattr(gwmod, "_LIVE_ENGINES", ())):
        if eng._flush_timer is not None:
            eng._flush_timer.cancel()
        eng._cache_dirty = False
        eng.close()


def _url(n: int, scheme: str = "socks5h") -> str:
    return f"{scheme}://45.11.{n // 200}.{n % 200 + 1}:1080"


def _whirl(n: int) -> str:
    return _url(n, "socks5")


def _entry(n: int, **kw) -> dict:
    return {"url": _url(n), "ms": 200.0 + n, "verified_at": time.time(), "provider_key": "capriole", **kw}


def _cache_engine(path: pathlib.Path, **kw) -> GatewayEngine:
    return GatewayEngine(auto_load=True, cache_files=[path], min_fail_spacing_sec=kw.pop("spacing", 0.0), **kw)


def _fail(eng: GatewayEngine, n: int, reason: str = "transport_timeout", **kw) -> dict:
    return eng.report(proxy_url=_url(n), provider_key="capriole", ok=False, reason=reason, **kw)


def _fails(eng: GatewayEngine, n: int) -> int:
    return eng._proxy_meta[_whirl(n)]["consecutive_failures"]


def _saved(path: pathlib.Path) -> dict:
    return {r["url"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


# ---- failure rules
def test_ten_transport_failures_in_a_row_evict_and_a_success_starts_over(tmp_path: pathlib.Path) -> None:
    eng = _cache_engine(tmp_path / "c.json")
    eng.reload_proxies([_entry(1), _entry(2)])
    for i in range(9):
        assert _fail(eng, 1)["consecutive_failures"] == i + 1
    assert eng.report(proxy_url=_url(1), provider_key="capriole", ok=True, latency_ms=90.0)["action"] == "recorded_success"
    meta = eng._proxy_meta[_whirl(1)]
    assert meta["consecutive_failures"] == 0 and meta["failure_class"] == "" and meta["last_success_at"] > 0
    actions = [_fail(eng, 1)["action"] for _ in range(10)]
    assert actions == ["recorded_failure"] * 9 + ["evicted_consecutive_failures"]
    assert _whirl(1) not in eng._url_to_id and eng.health()["pool_size"] == 1
    assert eng.flush_cache() and set(_saved(tmp_path / "c.json")) == {_url(2)}
    assert _fail(eng, 1)["action"] == "recorded_failure" and _whirl(1) not in eng._breakers  # a late report changes nothing


def test_an_evicted_proxy_returns_only_with_a_newer_verification(tmp_path: pathlib.Path) -> None:
    eng = _cache_engine(tmp_path / "c.json")
    old = time.time() - 60
    eng.reload_proxies([_entry(1, verified_at=old), _entry(2)])
    for _ in range(10):
        _fail(eng, 1)
    for item in (_entry(1, verified_at=old), _entry(1, verified_at=0.0), _url(1)):
        assert eng.reload_proxies([item])["rejected"] == {"evicted": 1} and _whirl(1) not in eng._url_to_id
    res = eng.reload_proxies([_entry(1, consecutive_failures=10)])
    assert res["newly_added"] == 1 and res["usable_count"] == 2 and _fails(eng, 1) == 0


def test_spacing_protects_the_counter_but_never_delays_the_breaker() -> None:
    eng = _make_engine([_entry(1), _entry(2)])  # default spacing: 5 s
    states = [_fail(eng, 1) for _ in range(12)]
    assert _fails(eng, 1) == 1 and states[-1]["action"] == "recorded_failure"
    assert states[1]["circuit_state"] == "open" and eng.health()["open_circuits"] == 1
    eng._last_counted_failure[_whirl(1)] -= 5.1
    assert _fail(eng, 1)["consecutive_failures"] == 2


def test_spacing_and_limit_follow_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXYWHIRL_MIN_FAIL_SPACING_SEC", "0")
    monkeypatch.setenv("PROXYWHIRL_EVICT_AFTER_FAILURES", "3")
    eng = _make_engine([_entry(1)])
    assert [_fail(eng, 1)["action"] for _ in range(3)][-1] == "evicted_consecutive_failures"


@pytest.mark.parametrize("reason, kw", [
    ("proxy_guest_quota", {"provider_only": True}), ("transport_timeout", {"provider_only": True}),
    ("guest_warning", {}), ("content_rejected", {}), ("quota_exhausted", {}),
])
def test_provider_reasons_only_cool_down_that_provider(reason: str, kw: dict) -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1)])
    for _ in range(15):
        assert _fail(eng, 1, reason, cooldown_sec=600.0, **kw)["action"] == "provider_isolated"
    assert _fails(eng, 1) == 0 and eng._provider_cooldowns[("capriole", _whirl(1))] > time.time()
    assert eng.acquire(session_key="x", provider_key="other")["ok"] and eng.health()["open_circuits"] == 0


@pytest.mark.parametrize("reason", ["cancelled_by_client", "upstream_service_unavailable", "ambiguous", "unknown", ""])
def test_reasons_that_say_nothing_about_the_proxy_are_ignored(reason: str) -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1)])
    for _ in range(15):
        assert _fail(eng, 1, reason, cooldown_sec=60.0)["action"] == "ignored_non_proxy_error"
    h = eng.health()
    assert _fails(eng, 1) == 0 and h["usable_count"] == 1 and h["open_circuits"] == 0


@pytest.mark.parametrize("reason", ["timeout_first_text", "timeout_total", "empty_upstream", "upstream_http_429"])
def test_undecided_failures_reach_the_breaker_but_not_the_counter(reason: str) -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1)])
    for _ in range(12):
        assert _fail(eng, 1, reason)["action"] == "recorded_failure"
    assert _fails(eng, 1) == 0 and eng.health()["open_circuits"] == 1


@pytest.mark.parametrize("reason", [
    "transport_error", "transport_timeout", "connect_timeout", "first_byte_timeout", "timeout_first_byte", "timeout_idle",
])
def test_transport_reasons_count(reason: str) -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1)])
    assert _fail(eng, 1, reason)["consecutive_failures"] == 1


@pytest.mark.parametrize("reason", ["tls_cert_error", "curl_60", "cert_mismatch", "self_signed", "self-signed certificate"])
def test_tls_failure_evicts_at_once_and_reload_refuses_the_address(tmp_path: pathlib.Path, reason: str) -> None:
    eng = _cache_engine(tmp_path / "c.json", spacing=None)
    eng.reload_proxies([_entry(1), _entry(2), {**_entry(1), "url": _url(1, "http")}])
    sess = eng.acquire(session_key="s", provider_key="capriole", exclude_urls=[_url(2)])
    assert sess["whirl_url"] != _whirl(2)
    assert _fail(eng, 1, reason)["action"] == "evicted_tls_cert_error"
    assert eng.health()["pool_size"] == 1 and eng.health()["tls_quarantine_count"] == 1  # both schemes of the address
    res = eng.reload_proxies([_entry(1), {**_entry(1), "url": _url(1, "http")}, _entry(3)])
    assert res["rejected"] == {"tls_quarantine": 2} and res["newly_added"] == 1
    assert eng.acquire(session_key="s", provider_key="capriole")["whirl_url"] in (_whirl(2), _whirl(3))
    assert eng.flush_cache() and set(_saved(tmp_path / "c.json")) == {_url(2), _url(3)}


def test_tls_quarantine_expires_and_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXYWHIRL_TLS_QUARANTINE_SEC", "100")
    monkeypatch.setattr(gwmod, "TLS_QUARANTINE_MAX", 5)
    eng = GatewayEngine(auto_load=False, cache_files=[])
    for n in range(8):
        _fail(eng, n, "tls_cert_error")
    assert len(eng._tls_quarantine) == 5 and not eng._is_quarantined(_whirl(0), time.time())
    assert 99 <= eng._tls_quarantine[gwmod._address_key(_whirl(7))] - time.time() <= 100
    assert not eng._is_quarantined(_whirl(7), time.time() + 101)


# ---- cache file
def test_cache_round_trip_keeps_history_and_old_fields(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "c.json"
    eng = _cache_engine(path)
    eng.reload_proxies([_entry(1, identity="legacy", subnet_score=4), _entry(2)])
    _fail(eng, 1), _fail(eng, 1, "transport_error")
    _fail(eng, 2, "guest_warning", cooldown_sec=900.0, provider_only=True)
    eng.report(proxy_url=_url(2), provider_key="capriole", ok=True, latency_ms=120.0)
    eng.close()
    rows = _saved(path)
    assert set(rows) == {_url(1), _url(2)}
    one = rows[_url(1)]
    assert {"url", "ms", "verified_at", "last_success_at", "last_failure_at", "cooldown_until", "consecutive_failures",
            "failure_class", "provider_key"} <= set(one)
    assert one["consecutive_failures"] == 2 and one["failure_class"] == "transport" and one["last_failure_at"] > 0
    assert one["identity"] == "legacy" and one["subnet_score"] == 4 and one["failures"] == 2
    assert rows[_url(2)]["cooldown_until"] > time.time() + 800 and rows[_url(2)]["last_success_at"] > 0
    again = _cache_engine(path)
    assert _fails(again, 1) == 2 and again._provider_cooldowns[("capriole", _whirl(2))] > time.time() + 800
    assert [_fail(again, 1)["action"] for _ in range(8)][-1] == "evicted_consecutive_failures"  # 2 + 8


def test_reload_neither_resets_nor_sets_the_failure_history() -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1, consecutive_failures=7, last_success_at=5.0)])
    assert _fails(eng, 1) == 0 and eng._proxy_meta[_whirl(1)]["last_success_at"] == 0
    for _ in range(4):
        _fail(eng, 1)
    eng.reload_proxies([_entry(1)])
    assert _fails(eng, 1) == 4


def test_unit_test_engines_never_write_the_real_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXYWHIRL_CACHE_FLUSH_SEC", "0.05")
    real = gwmod.DEFAULT_CACHE_FILES[0]
    real.parent.mkdir()
    for eng in (GatewayEngine(auto_load=False), GatewayEngine(auto_load=False, cache_files=[]),
                GatewayEngine(auto_load=False, cache_files=[real])):
        eng.reload_proxies([_entry(1)])
        eng.report(proxy_url=_url(1), provider_key="capriole", ok=True)
        assert eng.flush_cache() is False and eng._flush_timer is None
    time.sleep(0.15)
    assert list(real.parent.iterdir()) == []


def test_changes_are_written_once_after_the_debounce_interval(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXYWHIRL_CACHE_FLUSH_SEC", "0.3")
    path, writes = tmp_path / "c.json", []
    real_write = gwmod.write_cache_file
    monkeypatch.setattr(gwmod, "write_cache_file", lambda p, rows: (writes.append(len(rows)), real_write(p, rows)))
    eng = _cache_engine(path)
    for n in range(20):
        eng.reload_proxies([_entry(n)])
    assert not path.exists() and writes == []
    deadline = time.time() + 5
    while not writes and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.1)
    assert writes == [20] and len(_saved(path)) == 20 and eng.flush_cache() is False  # nothing left to write
    assert gwmod.DEFAULT_CACHE_FLUSH_SEC == 20.0


def test_replace_is_retried_on_permission_error_and_leaves_no_temp_file(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "c.json"
    real_replace, tries, fail_first = os.replace, [], {"n": 2}

    def flaky(src, dst) -> None:
        tries.append(time.perf_counter())
        if len(tries) <= fail_first["n"]:
            raise PermissionError(13, "in use")
        real_replace(src, dst)

    monkeypatch.setattr(gwmod.os, "replace", flaky)
    eng = _cache_engine(path)
    eng.reload_proxies([_entry(1)])
    assert eng.flush_cache() is True and len(tries) == 3 and tries[2] - tries[0] >= 0.09
    before = path.read_bytes()
    tries.clear()
    fail_first["n"] = 99
    eng.reload_proxies([_entry(2)])
    assert eng.flush_cache() is False and len(tries) == 3  # gives up, keeps the change for the next flush
    assert path.read_bytes() == before and eng._cache_dirty and not list(tmp_path.glob(".*.tmp"))
    fail_first["n"] = 0
    assert eng.flush_cache() is True and len(_saved(path)) == 2


@pytest.mark.parametrize("damage", [b"", b"  \n", b"\x00" * 64, b'[{"url": "socks5', b'{"a": 1}'])
def test_a_damaged_cache_falls_back_to_the_last_good_copy(tmp_path: pathlib.Path, damage: bytes) -> None:
    path = tmp_path / "c.json"
    eng = _cache_engine(path)
    eng.reload_proxies([_entry(1)])
    eng.flush_cache()
    eng.reload_proxies([_entry(2)])
    eng.close()  # the .bak now holds the first version
    path.write_bytes(damage)
    again = _cache_engine(path)
    assert set(again._url_to_id) == {_whirl(1)} and path.read_bytes() == damage  # reading alone changes nothing
    again.reload_proxies([_entry(3)])
    assert again.flush_cache() and set(_saved(path)) == {_url(1), _url(3)}
    if damage.strip(b"\x00 \n"):
        assert (tmp_path / "c.json.corrupt").read_bytes() == damage


def test_saved_entries_are_capped_in_a_fixed_order_and_a_full_file_still_boots(tmp_path: pathlib.Path) -> None:
    path, now = tmp_path / "c.json", time.time()
    rows = [_entry(n, verified_at=now - n, consecutive_failures=n % 3, ms=100.0) for n in range(200)]
    path.write_text(json.dumps(rows), encoding="utf-8")
    eng = _cache_engine(path)  # more entries than the pool takes (100)
    assert eng.health()["pool_size"] == 100
    eng.report(proxy_url=_url(0), provider_key="capriole", ok=True)
    assert eng.flush_cache()
    got = json.loads(path.read_text(encoding="utf-8"))
    want = sorted(range(200), key=lambda n: (n % 3, n))[:150]
    assert [r["url"] for r in got] == [_url(n) for n in want]
    ties = [{"consecutive_failures": 0, "verified_at": now, "url": _url(n), "ms": ms} for n, ms in ((5, 900), (6, 100), (7, 0))]
    small = GatewayEngine(auto_load=False, cache_files=[])
    small.reload_proxies(ties)
    assert [r["url"] for r in small._cache_rows(now)] == [_url(6), _url(5), _url(7)]


def test_entry_age_and_file_age_are_two_different_limits(tmp_path: pathlib.Path) -> None:
    path, now = tmp_path / "c.json", time.time()
    path.write_text(json.dumps([
        _entry(1, verified_at=now - 47 * HOUR), _entry(2, verified_at=now - 49 * HOUR),
        _entry(3, verified_at=now - 90 * HOUR, last_success_at=now - HOUR), _entry(4, consecutive_failures=10),
        _entry(5, consecutive_failures=9), _entry(6, verified_at="junk", ms="x"), 7, None,
    ]), encoding="utf-8")
    assert set(_cache_engine(path)._url_to_id) == {_whirl(n) for n in (1, 3, 5, 6)}
    old = now - 25 * HOUR  # every entry is younger than 48 h, but the file is older than 24 h
    path.write_text(json.dumps([_entry(1, verified_at=old)]), encoding="utf-8")
    os.utime(path, (old, old))
    assert _cache_engine(path)._url_to_id == {}


def test_only_one_process_writes_and_a_killed_writer_frees_the_lock(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "c.json"
    code = ("import sys, time, pathlib; sys.path.insert(0, sys.argv[1]);"
            "sys.path.insert(0, sys.argv[2]);"
            "from proxywhirl_gateway import claim_cache_writer;"
            "print(claim_cache_writer(pathlib.Path(sys.argv[3])), flush=True); time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-B", "-c", code, str(_REPO_ROOT), str(_GATEWAY_DIR), str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "True"
        eng, second = _cache_engine(path), _cache_engine(path)
        eng.reload_proxies([_entry(1)])
        assert eng.flush_cache() is False and not path.exists() and eng._cache_dirty
        assert eng.acquire(session_key="s", provider_key="capriole")["ok"]  # it still serves
    finally:
        proc.kill()
        proc.wait(10)
        proc.stdout.close()
    assert eng.flush_cache() is True and _saved(path)
    second.reload_proxies([_entry(1), _entry(2)])
    assert second.flush_cache() is True  # engines of one process share the lock


def test_shutdown_hook_flushes_the_cache(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "c.json"
    with TestClient(gwmod.create_gateway_app(_cache_engine(path))) as client:
        assert client.post("/reload", json={"proxies": [_entry(1)]}).json()["newly_added"] == 1
        assert client.post("/report", json={"proxy_url": _url(1), "ok": False, "reason": "cancelled_by_client"}).json()["ok"]
        assert not path.exists()
    assert set(_saved(path)) == {_url(1)}


# ---- boot TCP check
def test_boot_tcp_check_is_off_by_default_and_filters_without_touching_the_history(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps([_entry(1, consecutive_failures=4), _entry(2, consecutive_failures=3)]), encoding="utf-8")

    def no_network(*_a, **_k):
        raise AssertionError("network touched")

    monkeypatch.setattr(gwmod.socket, "create_connection", no_network)
    monkeypatch.setenv("PROXYWHIRL_BOOT_TCP_CHECK", "1")  # only main() reads it
    assert len(_cache_engine(path)._url_to_id) == 2
    seen: list = []
    eng = _cache_engine(path, tcp_probe_fn=lambda host, port: seen.append((host, port)) or host.endswith(".2"))
    assert sorted(seen) == [("45.11.0.2", 1080), ("45.11.0.3", 1080)]
    verified = eng._proxy_meta[_whirl(1)]["verified_at"]
    assert set(eng._url_to_id) == {_whirl(1)} and _fails(eng, 1) == 4 and _fails(eng, 2) == 3
    assert verified == json.loads(path.read_text(encoding="utf-8"))[0]["verified_at"]  # an open port verifies nothing
    assert len(_cache_engine(path, tcp_probe_fn=lambda *_a: False)._url_to_id) == 2  # no network yet: keep them all


# ---- secrets
def test_credentials_never_reach_logs_or_error_texts(tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture) -> None:
    secret = "http://userX:passY@45.12.0.1:8080"
    assert gwmod.redact(f"bad {secret} and userX:passY@45.12.0.1") == "bad http://***@45.12.0.1:8080 and ***@45.12.0.1"
    caplog.set_level("DEBUG")
    eng = _cache_engine(tmp_path / "c.json")
    res = eng.reload_proxies([{"url": secret, "ms": 5, "verified_at": time.time()}, "http://userX:passY@127.0.0.1:1", _entry(2)])
    assert res["newly_added"] == 2 and res["rejected"] == {"invalid": 1}  # one bad entry does not fail the batch
    for _ in range(10):
        eng.report(proxy_url=secret, provider_key="capriole", ok=False, reason="transport_error")
    eng.report(proxy_url=_url(2), ok=False, reason="curl_60")
    with pytest.raises(HTTPException) as exc:
        eng.acquire(session_key="s", provider_key="capriole")
    text = caplog.text + str(exc.value.detail)
    assert "dropped" in text and not any(x in text for x in ("userX", "passY", "45.12.0.1", "45.11.0."))


# ---- PROXY-HEALTH-UNHEALTHY-FIX-01 (T-84 Fix A): UNHEALTHY recovers to DEGRADED below eviction cap
def test_unhealthy_proxy_recovers_to_degraded_when_breaker_expires_below_evict_cap(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "c.json"
    eng = _cache_engine(path)
    eng.reload_proxies([_entry(10)])

    # 3 spaced transport failures flip proxywhirl's internal HealthStatus to UNHEALTHY while meta failures == 3 (< 10)
    for _ in range(3):
        res = _fail(eng, 10, "transport_timeout")
        assert res["action"] == "recorded_failure"
    assert _fails(eng, 10) == 3
    proxy_obj = eng._pooled(_whirl(10))
    assert proxy_obj is not None and proxy_obj.health_status == HealthStatus.UNHEALTHY
    assert eng.health()["usable_count"] == 0 and eng.health()["open_circuits"] == 1

    # Expiring the breaker restores HealthStatus -> DEGRADED and keeps _proxy_meta failure history at 3
    eng._breaker_open_until[_whirl(10)] = time.time() - 1.0
    h = eng.health()
    assert h["open_circuits"] == 0 and h["usable_count"] == 1
    assert proxy_obj.health_status == HealthStatus.DEGRADED
    assert _fails(eng, 10) == 3
    assert eng.acquire(session_key="recover-s1", provider_key="capriole")["ok"] is True

    # Eviction at 10 still works (7 more failures evict on the 10th)
    actions = [_fail(eng, 10, "transport_error")["action"] for _ in range(7)]
    assert actions == ["recorded_failure"] * 6 + ["evicted_consecutive_failures"]
    assert _whirl(10) not in eng._url_to_id


def test_unhealthy_sweep_does_not_revive_quarantined_or_evicted(tmp_path: pathlib.Path) -> None:
    eng = _cache_engine(tmp_path / "c.json")
    eng.reload_proxies([_entry(11), _entry(12), _entry(13)])
    for _ in range(3):
        _fail(eng, 11, "transport_timeout")
    p11 = eng._pooled(_whirl(11))
    assert p11 is not None and p11.health_status == HealthStatus.UNHEALTHY

    # Quarantine p11 explicitly while its entry is still checked -> _can_revive_health must block revival
    eng._quarantine(_whirl(11), time.time())
    assert eng._can_revive_health(_whirl(11), time.time()) is False
    eng._breaker_open_until[_whirl(11)] = time.time() - 1.0
    eng.health()
    assert p11.health_status == HealthStatus.UNHEALTHY

    # TLS failure and 10-failure eviction still remove entries completely
    assert _fail(eng, 12, "tls_cert_error")["action"] == "evicted_tls_cert_error"
    assert [(_fail(eng, 13, "transport_timeout")["action"]) for _ in range(10)][-1] == "evicted_consecutive_failures"
    eng.health()
    assert _whirl(12) not in eng._url_to_id and _whirl(13) not in eng._url_to_id

# ---- LOCK360: connect timeouts in steps, network blips, usable_count in /acquire
def _open_for(eng: GatewayEngine, n: int) -> float:
    return eng._breaker_open_until[_whirl(n)] - time.time()


def test_connect_timeout_opens_the_circuit_in_steps_of_20_40_80_120() -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1), _entry(2)])
    for want in (20, 40, 80, 120, 120):
        _fail(eng, 1, "connect_timeout", cooldown_sec=20.0)
        assert want - 1 < _open_for(eng, 1) <= want and eng.health()["usable_count"] == 1
        eng._breaker_open_until[_whirl(1)] = time.time() - 1
        assert eng.health()["usable_count"] == 2  # back as soon as its own step is over, also after pybreaker opened
    eng.report(proxy_url=_url(1), provider_key="capriole", ok=True)
    _fail(eng, 1, "connect_timeout")  # no cooldown given: the same base
    assert 19 < _open_for(eng, 1) <= 20
    _fail(eng, 2, "transport_timeout", cooldown_sec=120.0)  # other reasons keep their rules
    assert 119 < _open_for(eng, 2) <= 120


def test_two_turns_that_time_out_together_are_one_step() -> None:
    eng = _make_engine([_entry(1)])  # default spacing: 5 s
    _fail(eng, 1, "connect_timeout", cooldown_sec=20.0), _fail(eng, 1, "connect_timeout", cooldown_sec=20.0)
    assert _fails(eng, 1) == 1 and 19 < _open_for(eng, 1) <= 20


def test_network_blip_reports_are_ignored() -> None:
    eng = _make_engine([_entry(1)])
    for _ in range(5):
        assert _fail(eng, 1, "network_blip", cooldown_sec=60.0)["action"] == "ignored_non_proxy_error"
    assert _fails(eng, 1) == 0 and eng.health()["usable_count"] == 1


def test_a_blip_gives_the_whole_pool_back() -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(n) for n in range(15)])
    for n in range(15):
        for reason in ("connect_timeout", "transport_timeout", "transport_error")[: n % 3 + 1]:
            _fail(eng, n, reason, cooldown_sec=120.0)
    assert eng.health()["usable_count"] == 0
    res = eng.forgive_network_blip()
    h = eng.health()
    assert res["ok"] and res["forgiven"] == 15 and res["usable_count"] == 15
    assert (h["usable_count"], h["healthy_count"], h["open_circuits"]) == (15, 15, 0)
    assert all(_fails(eng, n) == 0 and eng._proxy_meta[_whirl(n)]["failure_class"] == "" for n in range(15))
    assert eng.forgive_network_blip()["forgiven"] == 0  # nothing is taken back twice
    _fail(eng, 0, "transport_error")
    assert eng._breakers[_whirl(0)].current_state == "closed"  # the breaker starts counting from zero again


def test_forgiveness_stops_at_60_seconds_and_keeps_older_failures() -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1), _entry(2)])
    _fail(eng, 1, "transport_error", cooldown_sec=180.0)
    _fail(eng, 2, "transport_error", cooldown_sec=180.0)
    for n in (1, 2):
        eng._fail_journal[_whirl(n)][0]["at"] -= 61
    eng._breaker_open_until[_whirl(1)] -= 61
    _fail(eng, 1, "connect_timeout")
    assert eng.forgive_network_blip(9999)["window_sec"] == 60.0
    assert _fails(eng, 1) == 1 and _fails(eng, 2) == 1  # only the recent failure of proxy 1 went away
    assert 115 < _open_for(eng, 1) < 120 and _open_for(eng, 2) > 175 and eng.health()["usable_count"] == 0


def test_forgiveness_never_touches_tls_quarantine_or_provider_cooldowns(tmp_path: pathlib.Path) -> None:
    eng = _cache_engine(tmp_path / "c.json")
    eng.reload_proxies([_entry(n) for n in range(1, 6)])
    for n in (1, 2, 3, 4):
        _fail(eng, n, "connect_timeout")
    _fail(eng, 1, "tls_cert_error")
    _fail(eng, 2, "proxy_guest_quota", cooldown_sec=3600.0, provider_only=True)
    _fail(eng, 3, "empty_upstream", cooldown_sec=120.0)  # failed for a reason of its own as well
    quarantine, cooldowns = dict(eng._tls_quarantine), dict(eng._provider_cooldowns)
    assert eng.forgive_network_blip()["forgiven"] == 2  # 2 and 4
    assert eng._tls_quarantine == quarantine and quarantine and eng._provider_cooldowns == cooldowns and cooldowns
    assert _whirl(1) not in eng._url_to_id and eng._is_breaker_open(_whirl(3), time.time())
    assert set(eng.stats()["usable_urls"]) == {_url(4), _url(5)}


def test_a_success_or_a_new_verification_ends_the_story() -> None:
    eng = GatewayEngine(auto_load=False, cache_files=[], min_fail_spacing_sec=0.0)
    eng.reload_proxies([_entry(1), _entry(2)])
    _fail(eng, 1), _fail(eng, 2)
    eng.report(proxy_url=_url(1), provider_key="capriole", ok=True, latency_ms=50.0)
    eng.reload_proxies([_entry(2)])
    assert eng.forgive_network_blip()["forgiven"] == 0 and eng.health()["usable_count"] == 2


def test_network_blip_endpoint_and_usable_count_in_acquire(tmp_path: pathlib.Path) -> None:
    with TestClient(gwmod.create_gateway_app(_cache_engine(tmp_path / "c.json"))) as client:
        client.post("/reload", json={"proxies": [_url(1), _entry(2), _entry(3)]})  # 1 was never tried: UNKNOWN
        got = client.post("/acquire", json={"session_key": "s", "provider_key": "capriole"}).json()
        assert got["healthy_count"] == 2 and got["usable_count"] == 3 == client.get("/health").json()["usable_count"]
        client.post("/report", json={"proxy_url": _url(2), "ok": False, "reason": "connect_timeout", "cooldown_sec": 20})
        assert client.post("/acquire", json={"provider_key": "capriole"}).json()["usable_count"] == 2
        res = client.post("/network_blip", json={}).json()
        assert res["forgiven"] == 1 and res["usable_count"] == 3 and "45." not in json.dumps(res)

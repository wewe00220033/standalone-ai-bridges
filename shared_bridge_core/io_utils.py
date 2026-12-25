"""Shared atomic JSON, hot-reload ConfigManager, RAW JSONL logger, and optional proxy picker."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def get_zone(tz_name: str = "Africa/Cairo") -> ZoneInfo:
    try:
        return ZoneInfo(tz_name.strip() or "Africa/Cairo")
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def now_cairo_iso(tz_name: str = "Africa/Cairo") -> str:
    return datetime.now(get_zone(tz_name)).isoformat()


def now_cairo_str(tz_name: str = "Africa/Cairo") -> str:
    dt = datetime.now(get_zone(tz_name))
    offset = dt.utcoffset() or timedelta(0)
    hours = int(offset.total_seconds() // 3600)
    sign = "+" if hours >= 0 else ""
    return dt.strftime(f"%Y-%m-%d %H:%M:%S UTC{sign}{hours}")


def safe_key(raw: str, fallback: str = "unknown") -> str:
    cleaned = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(raw or "").strip().lower())
    cleaned = cleaned.strip("._-")
    return cleaned[:96] or fallback


def load_json_safe(path: Path, default: Any = None) -> Any:
    try:
        if not path.exists():
            return copy.deepcopy(default)
        raw = path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return copy.deepcopy(default)
        return json.loads(raw)
    except Exception:
        return copy.deepcopy(default)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class ConfigManager:
    """Thread-safe JSON config loader with mtime hot-reload."""

    def __init__(self, config_path: Path, defaults: Optional[Dict[str, Any]] = None) -> None:
        self.config_path = Path(config_path)
        self.defaults = copy.deepcopy(defaults or {})
        self._lock = threading.RLock()
        self._last_mtime: Optional[float] = None
        self._cached: Dict[str, Any] = copy.deepcopy(self.defaults)
        self.last_error: Optional[str] = None
        self.reload(force=True)

    @staticmethod
    def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        out = copy.deepcopy(base)
        for k, v in (override or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = ConfigManager._deep_merge(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
        return out

    def reload(self, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            try:
                if not self.config_path.exists():
                    atomic_write_json(self.config_path, self.defaults)
                st = self.config_path.stat()
                if not force and self._last_mtime is not None and st.st_mtime == self._last_mtime:
                    return copy.deepcopy(self._cached)
                raw = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
                if not isinstance(raw, dict):
                    raise ValueError("Config root must be JSON object")
                self._cached = self._deep_merge(self.defaults, raw)
                self._last_mtime = st.st_mtime
                self.last_error = None
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
            return copy.deepcopy(self._cached)

    def get(self) -> Dict[str, Any]:
        return self.reload(force=False)

    def update_and_save(self, updater: Any) -> Dict[str, Any]:
        with self._lock:
            cur = self.reload(force=True)
            updated = updater(cur)
            if isinstance(updated, dict):
                atomic_write_json(self.config_path, updated)
                self._cached = updated
                self._last_mtime = self.config_path.stat().st_mtime
                self.last_error = None
            return copy.deepcopy(self._cached)


class RawJsonlLogger:
    """Thread-safe unredacted JSONL logger (preserves full raw traces as requested)."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, filename: str, record: Dict[str, Any]) -> None:
        rec = dict(record)
        rec.setdefault("timestamp", now_cairo_iso())
        target = self.log_dir / filename
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
                fh.flush()


def _load_gateway_helper(attr_name: str) -> Any:
    try:
        from proxy_gateway import proxywhirl_gateway as gw
    except ImportError:
        gw_dir = str(Path(__file__).resolve().parents[1] / "port-8029-proxy-gateway")
        if gw_dir not in sys.path:
            sys.path.insert(0, gw_dir)
        import proxywhirl_gateway as gw
    return getattr(gw, attr_name)


class OptionalProxySelector:
    """Flexible proxy resolver supporting none (direct), custom_list, custom, or pool_file with StickyLease + CircuitBreaker."""

    def __init__(self, base_dir: Path) -> None:
        from .proxy_resilience import StickyLeaseEngine

        self.base_dir = Path(base_dir)
        self._lock = threading.Lock()
        self._last_proxy: Optional[str] = None
        self.lease_engine = StickyLeaseEngine(lease_ttl_sec=900.0, max_uses_per_lease=8, min_warm_standby=2)

    @staticmethod
    def _normalize_proxy(raw: str) -> str:
        s = raw.strip()
        if not s or s.startswith("#"):
            return ""
        if "://" in s:
            return s
        if "|" in s or "," in s:
            s = s.split(",", 1)[0].split("|", 1)[0].strip()
        # Handle host:port:user:pass or host:port
        parts = s.split(":")
        if len(parts) == 4:
            h, p, u, pw = parts
            return f"http://{u}:{pw}@{h}:{p}"
        return f"http://{s}"

    def _load_file_proxies(self, file_spec: str) -> List[str]:
        p = Path(file_spec)
        if not p.is_absolute():
            p = (self.base_dir / p).resolve()
        if not p.exists():
            return []
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        out = [self._normalize_proxy(ln) for ln in lines]
        return [x for x in out if x]

    def _collect_candidates(self, proxy_cfg: Optional[Dict[str, Any]], *, override_proxy: Optional[str] = None) -> List[str]:
        if override_proxy:
            norm = self._normalize_proxy(override_proxy)
            return [norm] if norm else []
        cfg = proxy_cfg if isinstance(proxy_cfg, dict) else {}
        mode = str(cfg.get("mode") or "none").strip().lower()
        if mode in ("none", "direct", "off", "disabled", ""):
            return []

        candidates: List[str] = []
        if mode in ("custom", "custom_list", "fixed"):
            if cfg.get("single_proxy"):
                candidates.append(self._normalize_proxy(str(cfg["single_proxy"])))
            for p in (cfg.get("custom_proxies") or ()):
                candidates.append(self._normalize_proxy(str(p)))
        if mode in ("pool", "pool_file", "file", "proxywhirl_gateway", "gateway", "proxywhirl") or (not candidates and cfg.get("proxies_file")):
            fspec = str(cfg.get("proxies_file") or "proxies/custom_proxies.txt").strip()
            candidates.extend(self._load_file_proxies(fspec))
        return [c for c in dict.fromkeys(candidates) if c]

    def _acquire_from_gateway(
        self,
        proxy_cfg: Optional[Dict[str, Any]],
        *,
        session_key: str,
        provider_key: str,
        exclude_urls: Optional[set] = None,
    ) -> Any:
        from .proxy_resilience import ProxyLease

        cfg = proxy_cfg if isinstance(proxy_cfg, dict) else {}
        gw_url = str(cfg.get("proxywhirl_gateway_url") or cfg.get("gateway_url") or "http://127.0.0.1:8029").strip()
        try:
            acquire_from_gateway = _load_gateway_helper("acquire_from_gateway")

            picked = acquire_from_gateway(
                session_key=session_key,
                provider_key=provider_key,
                exclude_urls=exclude_urls,
                gateway_url=gw_url,
                timeout_sec=float(cfg.get("gateway_timeout_sec") or 1.5),
            )
            if picked:
                now = time.time()
                return ProxyLease(
                    lease_id=f"gw_{int(now * 1000)}",
                    session_key=session_key,
                    provider_key=provider_key,
                    proxy_url=picked,
                    acquired_at=now,
                    expires_at=now + 900.0,
                    max_uses=8,
                    sticky=True,
                )
        except Exception:
            return None
        return None

    def acquire_lease(
        self,
        proxy_cfg: Optional[Dict[str, Any]],
        *,
        session_key: str = "__default__",
        provider_key: str = "default",
        override_proxy: Optional[str] = None,
        exclude_urls: Optional[set] = None,
    ) -> Any:
        from .proxy_resilience import ProxyNode

        cfg = proxy_cfg if isinstance(proxy_cfg, dict) else {}
        mode = str(cfg.get("mode") or "none").strip().lower()
        if not override_proxy and mode in ("proxywhirl_gateway", "gateway", "proxywhirl"):
            gw_lease = self._acquire_from_gateway(
                cfg,
                session_key=session_key,
                provider_key=provider_key,
                exclude_urls=exclude_urls,
            )
            if gw_lease is not None:
                return gw_lease

        candidates = self._collect_candidates(proxy_cfg, override_proxy=override_proxy)
        if not candidates:
            return None
        nodes = [ProxyNode(url=u, protocol=u.split("://", 1)[0] if "://" in u else "http", source="config") for u in candidates]
        self.lease_engine.seed_standby(nodes)
        return self.lease_engine.acquire_lease(
            session_key=session_key,
            provider_key=provider_key,
            exclude_urls=exclude_urls,
        )

    def report_outcome(
        self,
        proxy_cfg: Optional[Dict[str, Any]],
        lease: Any,
        *,
        ok: bool,
        reason: str = "ok",
        latency_ms: float = 0.0,
        cooldown_sec: float = 0.0,
        provider_only: bool = False,
    ) -> None:
        if lease is None:
            return
        cfg = proxy_cfg if isinstance(proxy_cfg, dict) else {}
        mode = str(cfg.get("mode") or "none").strip().lower()
        if mode in ("proxywhirl_gateway", "gateway", "proxywhirl") and str(getattr(lease, "lease_id", "")).startswith("gw_"):
            gw_url = str(cfg.get("proxywhirl_gateway_url") or cfg.get("gateway_url") or "http://127.0.0.1:8029").strip()
            try:
                report_to_gateway = _load_gateway_helper("report_to_gateway")

                report_to_gateway(
                    str(getattr(lease, "proxy_url", "")),
                    ok=ok,
                    session_key=str(getattr(lease, "session_key", "")),
                    provider_key=str(getattr(lease, "provider_key", "default")),
                    reason=reason,
                    latency_ms=latency_ms,
                    cooldown_sec=cooldown_sec,
                    provider_only=provider_only,
                    gateway_url=gw_url,
                )
            except Exception:
                pass
            return
        self.lease_engine.report_outcome(lease, success=ok, raw_error="" if ok else reason)

    def pick(
        self,
        proxy_cfg: Optional[Dict[str, Any]],
        *,
        override_proxy: Optional[str] = None,
        session_key: str = "__default__",
        provider_key: str = "default",
    ) -> Optional[str]:
        lease = self.acquire_lease(
            proxy_cfg,
            session_key=session_key,
            provider_key=provider_key,
            override_proxy=override_proxy,
        )
        if lease is not None:
            with self._lock:
                self._last_proxy = lease.proxy_url
            return lease.proxy_url
        return None


def load_module_from_path(module_name: str, script_path: Path) -> Any:
    """Dynamically load an unmodified upstream Python provider script cleanly."""
    p = Path(script_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Provider script not found: {p}")
    spec = importlib.util.spec_from_file_location(module_name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to build module spec for {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_headless_stdio(log_dir: Path, name: str = "service") -> None:
    """Redirect None stdout/stderr under pythonw.exe to a UTF-8 log file so uvicorn/logging never crashes."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{safe_key(name)}_stdio.log"
    if sys.stdout is None or sys.stderr is None:
        fh = log_path.open("a", encoding="utf-8", errors="replace", buffering=1)
        if sys.stdout is None:
            sys.stdout = fh  # type: ignore[assignment]
        if sys.stderr is None:
            sys.stderr = fh  # type: ignore[assignment]



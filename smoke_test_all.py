"""Isolated smoke test for all four standalone AI bridges on Python 3.12.

Spawns Shelby (18026), Doko (18027), ProxyWhirl Gateway (18029), and Astra (18030)
using temporary configuration/state under tempfile.TemporaryDirectory() and
WITHOUT --replace. Production ports 8026/8027/8029/8030 are never touched, and
only the child process trees created here are terminated in `finally:`.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PRODUCTION_PORTS = (8026, 8027, 8029, 8030)
STARTUP_TIMEOUT_SEC = 45.0
MODELS_AUTH_HEADER = {"Authorization": "Bearer litellm-8030-guest"}


def _listening_pids_on_windows(ports: tuple[int, ...]) -> dict[int, int]:
    """Return {port: pid} for listening sockets on the given ports (best effort)."""
    if os.name != "nt":
        return {}
    try:
        out = subprocess.check_output(
            ["netstat", "-ano", "-p", "TCP"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except Exception:
        return {}
    wanted = set(ports)
    pids: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[3].upper() == "LISTENING":
            local = parts[1]
            try:
                port = int(local.rsplit(":", 1)[1])
            except (ValueError, IndexError):
                continue
            if port in wanted:
                try:
                    pids[port] = int(parts[4])
                except ValueError:
                    pass
    return pids


def _check_temp_ports_free(ports: tuple[int, ...]) -> list[str]:
    failures: list[str] = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                failures.append(f"port {port} is already in use: {exc}")
    return failures


def _load_seed_config(example_path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    if example_path.is_file():
        try:
            data = json.loads(example_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                merged = dict(fallback)
                merged.update(data)
                return merged
        except Exception:
            pass
    return dict(fallback)


def _http_probe(url: str, headers: dict[str, str] | None = None, timeout: float = 3.0) -> tuple[bool, str]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            body_preview = resp.read(512).decode("utf-8", errors="replace")
            if status == 200:
                return True, f"HTTP {status}: {body_preview[:200]}"
            return False, f"unexpected HTTP {status}: {body_preview[:200]}"
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read(512).decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        return False, f"HTTP {exc.code}: {detail[:200]}"
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _tail(text: str, max_chars: int = 4000) -> str:
    text = (text or "").strip()
    return text if len(text) <= max_chars else text[-max_chars:]


def _terminate_spawned_tree(proc: subprocess.Popen[str]) -> None:
    """Kill ONLY the spawned child process tree for `proc.pid`."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=25,
                check=False,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def main() -> int:
    started_at = time.time()
    prod_pids_before = _listening_pids_on_windows(PRODUCTION_PORTS)
    temp_ports = (18026, 18027, 18029, 18030)
    port_conflicts = _check_temp_ports_free(temp_ports)

    proc_handles: list[tuple[str, subprocess.Popen[str], Path, Path, dict[str, str]]] = []
    checks: dict[str, Any] = {}
    all_passed = False
    summary: dict[str, Any] = {}
    captured_logs: dict[str, Any] = {}
    failure_reasons: list[str] = list(port_conflicts)

    tmp_dir = Path(tempfile.mkdtemp(prefix="standalone-bridges-smoke-"))
    try:
        gw_state_dir = tmp_dir / "gw_state"
        gw_state_dir.mkdir(parents=True, exist_ok=True)

        shelby_cfg_path = tmp_dir / "shelby_cfg.json"
        doko_cfg_path = tmp_dir / "doko_cfg.json"

        shelby_cfg = _load_seed_config(
            ROOT / "port-8026-shelby" / "shelby_config.example.json",
            {"host": "127.0.0.1"},
        )
        shelby_cfg["port"] = 18026
        shelby_cfg["provider_script"] = str(ROOT / "port-8026-shelby" / "shelby_chat.py")
        shelby_cfg_path.write_text(json.dumps(shelby_cfg, indent=2), encoding="utf-8")

        doko_cfg = _load_seed_config(
            ROOT / "port-8027-doko" / "doko_config.example.json",
            {"host": "127.0.0.1"},
        )
        doko_cfg["port"] = 18027
        doko_cfg["provider_script"] = str(ROOT / "port-8027-doko" / "doko_chat.py")
        doko_cfg_path.write_text(json.dumps(doko_cfg, indent=2), encoding="utf-8")

        base_env = os.environ.copy()
        # Keep child processes isolated from repo-local Python path overrides.
        base_env.pop("PYTHONHOME", None)
        base_env["PYTHONUTF8"] = "1"
        base_env["PYTHONIOENCODING"] = "utf-8"

        server_specs = [
            (
                "shelby_18026",
                ROOT / "port-8026-shelby" / "start.py",
                18026,
                {
                    **base_env,
                    "SHELBY_CONFIG_FILE": str(shelby_cfg_path),
                },
            ),
            (
                "doko_18027",
                ROOT / "port-8027-doko" / "start.py",
                18027,
                {
                    **base_env,
                    "DOKO_CONFIG_FILE": str(doko_cfg_path),
                },
            ),
            (
                "gateway_18029",
                ROOT / "port-8029-proxy-gateway" / "start.py",
                18029,
                {
                    **base_env,
                    "PROXYWHIRL_STATE_DIR": str(gw_state_dir),
                },
            ),
            (
                "astra_18030",
                ROOT / "port-8030-astra-proxy" / "start.py",
                18030,
                {
                    **base_env,
                    "PROXY_GATEWAY_URL": "http://127.0.0.1:18029",
                    "ASTRA_PORT": "18030",
                    "CAPRIOLE_PREWARM_ENABLED": "0",
                    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                },
            ),
        ]

        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

        for name, start_script, _port, env in server_specs:
            stdout_path = tmp_dir / f"{name}.stdout.log"
            stderr_path = tmp_dir / f"{name}.stderr.log"
            out_fh = open(stdout_path, "w", encoding="utf-8", errors="replace")
            err_fh = open(stderr_path, "w", encoding="utf-8", errors="replace")
            try:
                cmd = [
                    sys.executable,
                    str(start_script),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(_port),
                ]
                popen_kwargs: dict[str, Any] = {
                    "cwd": str(ROOT),
                    "env": env,
                    "stdout": out_fh,
                    "stderr": err_fh,
                    "text": True,
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = creationflags
                else:
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kwargs)
            finally:
                out_fh.close()
                err_fh.close()
            proc_handles.append((name, proc, stdout_path, stderr_path, env))

        endpoints = [
            ("shelby_health", "http://127.0.0.1:18026/health", None, 18026),
            ("doko_health", "http://127.0.0.1:18027/health", None, 18027),
            ("gateway_health", "http://127.0.0.1:18029/health", None, 18029),
            ("astra_liveliness", "http://127.0.0.1:18030/health/liveliness", None, 18030),
            ("astra_models", "http://127.0.0.1:18030/v1/models", MODELS_AUTH_HEADER, 18030),
        ]

        remaining = {key: (url, hdrs) for key, url, hdrs, _p in endpoints}
        deadline = time.time() + STARTUP_TIMEOUT_SEC
        while remaining and time.time() < deadline:
            for key in list(remaining.keys()):
                url, hdrs = remaining[key]
                ok, detail = _http_probe(url, hdrs, timeout=3.0)
                if ok:
                    checks[key] = {"passed": True, "url": url, "detail": detail}
                    del remaining[key]
            if remaining:
                time.sleep(0.8)

        for key, (url, _hdrs) in remaining.items():
            last_ok, last_detail = _http_probe(url, _hdrs, timeout=3.0)
            checks[key] = {"passed": last_ok, "url": url, "detail": last_detail}

        # Also verify early-exited child processes are reported clearly.
        for name, proc, _out, _err, _env in proc_handles:
            rc = proc.poll()
            checks[f"process_{name}_running"] = {
                "passed": rc is None,
                "pid": proc.pid,
                "returncode": rc,
            }

        port_ok = len(port_conflicts) == 0
        all_passed = port_ok and all(v.get("passed") for v in checks.values())

        if not all_passed:
            failure_reasons.extend(port_conflicts)
            for name, _proc, out_path, err_path, _env in proc_handles:
                try:
                    out_txt = out_path.read_text(encoding="utf-8", errors="replace") if out_path.exists() else ""
                except OSError as exc:
                    out_txt = f"<read error: {exc}>"
                try:
                    err_txt = err_path.read_text(encoding="utf-8", errors="replace") if err_path.exists() else ""
                except OSError as exc:
                    err_txt = f"<read error: {exc}>"
                captured_logs[name] = {
                    "stdout_tail": _tail(out_txt),
                    "stderr_tail": _tail(err_txt),
                }

    except Exception as exc:
        failure_reasons.append(f"{type(exc).__name__}: {exc}")
        all_passed = False
    finally:
        # Terminate ONLY the child process trees spawned by this script.
        for _name, proc, _out, _err, _env in reversed(proc_handles):
            _terminate_spawned_tree(proc)

        # Give OS sockets a brief moment to close before verifying production ports.
        time.sleep(0.5)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        prod_pids_after = _listening_pids_on_windows(PRODUCTION_PORTS)
        prod_untouched = True
        for port, pid_before in prod_pids_before.items():
            if prod_pids_after.get(port) != pid_before:
                prod_untouched = False

        summary = {
            "all_passed": bool(all_passed and prod_untouched),
            "checks": checks,
            "production_ports_untouched": prod_untouched,
            "production_pids_before": prod_pids_before,
            "production_pids_after": prod_pids_after,
            "duration_sec": round(time.time() - started_at, 2),
        }
        # Attach failure details (stdout/stderr tails, reasons) on failure only.
        if captured_logs:
            summary["logs"] = captured_logs
        if failure_reasons:
            summary["failure_reasons"] = failure_reasons

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

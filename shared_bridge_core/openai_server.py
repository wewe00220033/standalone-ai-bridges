"""Shared FastAPI OpenAI-compatible bridge server parameterized by provider driver."""

from __future__ import annotations

import asyncio
import json
import os
import random
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .io_utils import (
    ConfigManager,
    OptionalProxySelector,
    RawJsonlLogger,
    atomic_write_json,
    ensure_headless_stdio,
    now_cairo_iso,
    now_cairo_str,
    safe_key,
)
from .openai_sse import (
    make_chat_chunk,
    make_chat_completion,
    openai_error_json,
    sse_line,
)
from .tool_emulation import (
    StreamRefusalBuffer,
    StreamSanitizer,
    build_corrective_tool_retry_prompt,
    build_dynamic_few_shot_history,
    detect_unparsed_tool_blocks,
    evaluate_refusal_guard,
    extract_image_inputs,
    generate_instant_title,
    handle_truncated_tool_calls,
    is_titling_request,
    normalize_messages_for_upstream,
    parse_emulated_tools,
)
from .smart_title import generate_smart_title_hybrid, is_smart_title_hop


class BridgeError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 502, code: str = "provider_error") -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code


class PinViolationError(BridgeError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=409, code="FAIL_PIN_VIOLATION")


class PacingLimiter:
    """Thread-safe randomized inter-request cooldown (e.g. 10-15s for Doko)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_finished = 0.0

    def wait_if_needed(self, min_delay_sec: float, max_delay_sec: float) -> float:
        lo = max(0.0, float(min_delay_sec or 0.0))
        hi = max(lo, float(max_delay_sec or lo))
        if hi <= 0.0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            if self._last_finished <= 0.0:
                return 0.0
            target_gap = random.uniform(lo, hi)
            wait_sec = (self._last_finished + target_gap) - now
            if wait_sec > 0.0:
                time.sleep(wait_sec)
                return round(wait_sec, 3)
            return 0.0

    def mark_finished(self) -> None:
        with self._lock:
            self._last_finished = time.monotonic()


@dataclass
class BridgeDriver:
    provider_id: str
    display_name: str
    base_dir: Path
    config_manager: ConfigManager
    supports_system_role: bool
    call_stream_fn: Callable[[List[Dict[str, str]], str, Dict[str, Any]], Iterator[Dict[str, Any]]]
    default_thinking_forced: bool = False
    max_total_chars: int = 62000
    extra_health_fn: Optional[Callable[[], Dict[str, Any]]] = None


def _exposed_model_entries(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = cfg.get("exposed_models") or []
    out: List[Dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append({"id": item.strip(), "name": item.strip(), "thinking": True, "locked": False})
        elif isinstance(item, dict) and item.get("id"):
            entry = dict(item)
            entry.setdefault("thinking", True)
            entry.setdefault("locked", False)
            out.append(entry)
    return out


def _resolve_requested_model(cfg: Dict[str, Any], requested: str) -> str:
    models = _exposed_model_entries(cfg)
    req = str(requested or "").strip()
    if "/" in req:
        req_tail = req.split("/", 1)[1].strip()
    else:
        req_tail = req
    ids = [m["id"] for m in models]
    if req in ids:
        return req
    if req_tail in ids:
        return req_tail
    if not req_tail:
        return ids[0] if ids else ""
    if cfg.get("strict_exposed_models", True):
        raise BridgeError(
            f"Model '{requested}' is not enabled on this bridge. Allowed: {ids}",
            status_code=400,
            code="model_not_enabled",
        )
    return req_tail


def _extract_session_id(request: Request, body: Dict[str, Any]) -> str:
    for hdr in ("x-opencode-session", "x-session-id", "x-conversation-id"):
        val = request.headers.get(hdr)
        if val and val.strip():
            return val.strip()
    meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
    return str(body.get("user") or meta.get("session_id") or "default").strip() or "default"


def _persist_session_turn(
    sessions_dir: Path,
    session_id: str,
    record: Dict[str, Any],
) -> None:
    skey = safe_key(session_id)
    sdir = sessions_dir / skey
    sdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        sdir / "session.json",
        {
            "session_id": session_id,
            "session_key": skey,
            "last_model": record.get("model"),
            "last_status": record.get("status"),
            "last_run_id": record.get("run_id"),
            "updated_at": now_cairo_iso(),
        },
    )
    with (sdir / "turns.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _update_health_snapshot(
    driver: BridgeDriver,
    telemetry: Dict[str, Any],
) -> Dict[str, Any]:
    cfg = driver.config_manager.get()
    models = _exposed_model_entries(cfg)
    snap = {
        "status": "ok",
        "service": f"{driver.provider_id}-opencode-bridge",
        "provider_id": driver.provider_id,
        "display_name": driver.display_name,
        "port": int(cfg.get("port") or 8026),
        "supports_system_role": driver.supports_system_role,
        "thinking_forced": driver.default_thinking_forced,
        "proxy_mode": (cfg.get("proxy") or {}).get("mode", "none"),
        "rate_limit": cfg.get("rate_limit") or {},
        "exposed_models": [m["id"] for m in models],
        "config_reload_error": driver.config_manager.last_error,
        "telemetry": dict(telemetry),
        "timestamp": now_cairo_str(),
    }
    if driver.extra_health_fn:
        try:
            snap["driver_meta"] = driver.extra_health_fn()
        except Exception as exc:
            snap["driver_meta_error"] = str(exc)
    atomic_write_json(driver.base_dir / "health.json", snap)
    return snap


def create_bridge_app(driver: BridgeDriver) -> FastAPI:
    app = FastAPI(title=driver.display_name, version="1.0.0")
    raw_logger = RawJsonlLogger(driver.base_dir / "raw_logs")
    proxy_selector = OptionalProxySelector(driver.base_dir)
    pacer = PacingLimiter()
    sessions_dir = driver.base_dir / "sessions"
    stats_lock = threading.Lock()
    telemetry: Dict[str, Any] = {
        "requests_total": 0,
        "requests_ok": 0,
        "requests_failed": 0,
        "titling_bypassed": 0,
        "refusal_retries": 0,
        "pin_violations": 0,
        "last_error": None,
        "last_run_id": None,
        "started_at": now_cairo_iso(),
    }

    def _bump(field_name: str, val: int = 1, last_err: Optional[str] = None, run_id: Optional[str] = None) -> None:
        with stats_lock:
            telemetry[field_name] = int(telemetry.get(field_name, 0)) + val
            if last_err is not None:
                telemetry["last_error"] = last_err
            if run_id is not None:
                telemetry["last_run_id"] = run_id

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(_update_health_snapshot(driver, telemetry))

    @app.get("/v1/models")
    def list_models() -> JSONResponse:
        cfg = driver.config_manager.get()
        now_ts = int(time.time())
        data = []
        for m in _exposed_model_entries(cfg):
            mid = m["id"]
            data.append(
                {
                    "id": mid,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": driver.provider_id,
                    "display_name": m.get("name") or mid,
                    "thinking": bool(m.get("thinking", True)),
                    "locked": bool(m.get("locked", False)),
                }
            )
        return JSONResponse({"object": "list", "data": data})

    def _invoke_upstream_turn(
        *,
        run_id: str,
        session_id: str,
        cfg: Dict[str, Any],
        model_id: str,
        messages: List[dict],
        tools: Optional[list],
        tool_choice: Any,
        strict_pin: bool,
        proxy_override: Optional[str],
        has_tools: bool,
        image_inputs: Optional[List[str]] = None,
        img_temp_files: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        max_chars = int(cfg.get("max_total_chars") or driver.max_total_chars)
        strip_tags = list(cfg.get("strip_tags") or ["instructions", "system-update", "mcp_instructions"])
        proxy_used = proxy_selector.pick(cfg.get("proxy"), override_proxy=proxy_override)
        rl_cfg = cfg.get("rate_limit") or {}
        min_d = float(rl_cfg.get("min_delay_sec") or 0.0)
        max_d = float(rl_cfg.get("max_delay_sec") or 0.0)

        def _single_attempt(extra_hist: Optional[List[Dict[str, str]]] = None, override_user: Optional[str] = None) -> Dict[str, Any]:
            work_msgs = list(messages)
            if override_user is not None and work_msgs:
                # Replace last user message with corrective retry prompt preserving conversation
                copied = [dict(m) for m in work_msgs]
                for idx in range(len(copied) - 1, -1, -1):
                    if str(copied[idx].get("role") or "").lower() == "user":
                        copied[idx] = {"role": "user", "content": override_user}
                        break
                work_msgs = copied

            up_msgs, sys_prompt, latest_user = normalize_messages_for_upstream(
                work_msgs,
                tools,
                tool_choice,
                supports_system_role=driver.supports_system_role,
                strip_tags=strip_tags,
                max_total_chars=max_chars,
                extra_user_history=extra_hist,
            )

            wait_sec = pacer.wait_if_needed(min_d, max_d)
            opts = {
                "run_id": run_id,
                "session_id": session_id,
                "proxy": proxy_used,
                "has_tools": has_tools,
                "strict_pin": strict_pin,
                "cfg": cfg,
                "image_inputs": list(image_inputs or []),
            }
            chunks: List[str] = []
            done_meta: Dict[str, Any] = {}
            saw_fallback: Optional[Dict[str, Any]] = None
            t0 = time.perf_counter()
            try:
                for ev in driver.call_stream_fn(up_msgs, model_id, opts):
                    etype = str(ev.get("event") or "")
                    if etype == "fallback":
                        saw_fallback = dict(ev)
                        if strict_pin:
                            raise PinViolationError(
                                f"Upstream attempted fallback from '{model_id}' to '{ev.get('to_model')}' under strict_pin (reason: {ev.get('reason')})"
                            )
                    elif etype == "delta":
                        d = str(ev.get("delta") or "")
                        if d:
                            chunks.append(d)
                    elif etype == "done":
                        done_meta = dict(ev)
                    elif etype == "error":
                        raise BridgeError(str(ev.get("message") or "Upstream error"), status_code=502, code="upstream_error")
            finally:
                pacer.mark_finished()
                for _tf in img_temp_files or ():
                    try:
                        os.remove(_tf)
                    except OSError:
                        pass

            full_text = "".join(chunks).strip() or str(done_meta.get("text") or "").strip()
            actual_model = str(done_meta.get("model") or model_id).strip()
            if strict_pin and actual_model != model_id:
                raise PinViolationError(
                    f"Model mismatch under strict_pin: requested '{model_id}', got '{actual_model}'"
                )

            return {
                "full_text": full_text,
                "actual_model": actual_model,
                "done_meta": done_meta,
                "saw_fallback": saw_fallback,
                "wait_sec": wait_sec,
                "proxy_used": proxy_used,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "sys_prompt": sys_prompt,
                "latest_user": latest_user,
                "normalized_msgs_count": len(up_msgs),
            }

        res = _single_attempt()
        clean_txt, tool_calls = parse_emulated_tools(res["full_text"], tools)
        refusal_cfg = cfg.get("refusal_guard") or {}
        if refusal_cfg.get("enabled", True) and tools and not tool_calls:
            dec = evaluate_refusal_guard(
                res["latest_user"],
                res["full_text"],
                tools,
                tool_choice,
                threshold=int(refusal_cfg.get("threshold", 2)),
                tool_calls_count=0,
            )
            if dec.should_retry or detect_unparsed_tool_blocks(res["full_text"], tool_calls, tools):
                _bump("refusal_retries", 1)
                raw_logger.append(
                    "turns_raw.jsonl",
                    {
                        "kind": "refusal_guard_retry",
                        "run_id": run_id,
                        "session_id": session_id,
                        "provider": driver.provider_id,
                        "model": model_id,
                        "reasons": dec.reason_codes,
                        "first_attempt_raw": res["full_text"],
                    },
                )
                retry_prompt = build_corrective_tool_retry_prompt(res["latest_user"], tools)
                few_shot = build_dynamic_few_shot_history(tools)
                res = _single_attempt(extra_hist=few_shot, override_user=retry_prompt)
                clean_txt, tool_calls = parse_emulated_tools(res["full_text"], tools)

        clean_txt, trunc_cnt = handle_truncated_tool_calls(res["full_text"], clean_txt, tool_calls, tools)
        res["clean_text"] = clean_txt
        res["tool_calls"] = tool_calls
        res["truncated_count"] = trunc_cnt
        return res

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        t0 = time.perf_counter()
        run_id = request.headers.get("x-bridge-run-id") or f"run_{uuid.uuid4().hex[:12]}"
        _bump("requests_total", 1, run_id=run_id)
        try:
            body = await request.json()
        except Exception as exc:
            _bump("requests_failed", 1, last_err=f"invalid_json: {exc}", run_id=run_id)
            return JSONResponse(openai_error_json(f"Invalid JSON body: {exc}", code="invalid_json"), status_code=400)

        cfg = driver.config_manager.get()
        session_id = _extract_session_id(request, body)
        messages = list(body.get("messages") or ())
        tools = body.get("tools") if isinstance(body.get("tools"), list) and body.get("tools") else None
        tool_choice = body.get("tool_choice")
        stream = bool(body.get("stream", False))
        image_inputs, img_temp_files = extract_image_inputs(messages)
        strict_pin_hdr = str(request.headers.get("x-strict-pin") or "").strip().lower() in ("1", "true", "yes")
        strict_pin = bool(strict_pin_hdr or not cfg.get("allow_internal_fallback", False))
        proxy_override = request.headers.get("x-proxy-override")

        try:
            model_id = _resolve_requested_model(cfg, str(body.get("model") or ""))
        except BridgeError as exc:
            _bump("requests_failed", 1, last_err=str(exc), run_id=run_id)
            return JSONResponse(openai_error_json(str(exc), code=exc.code), status_code=exc.status_code)

        # Smart multi-provider session titling (hybrid cascade + 0ms clean fallback; bypassed on internal smart-title hops)
        if cfg.get("titling_bypass", True) and not is_smart_title_hop(request.headers) and is_titling_request(messages, tools, body):
            _bump("titling_bypassed", 1, run_id=run_id)
            _bump("requests_ok", 1, run_id=run_id)
            own_port = request.url.port or getattr(driver, "default_port", None)
            title = await asyncio.to_thread(
                generate_smart_title_hybrid,
                messages,
                skip_ports={own_port} if own_port else (),
                fallback_fn=generate_instant_title,
            )
            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            raw_logger.append(
                "turns_raw.jsonl",
                {
                    "kind": "titling_bypass",
                    "run_id": run_id,
                    "session_id": session_id,
                    "provider": driver.provider_id,
                    "model": model_id,
                    "status": "ok",
                    "title": title,
                },
            )
            headers = {
                "X-Bridge-Provider": driver.provider_id,
                "X-Bridge-Model": model_id,
                "X-Bridge-Run-Id": run_id,
            }
            if stream:
                def _title_sse():
                    yield sse_line(make_chat_chunk(cmpl_id, created, model_id, role="assistant"))
                    yield sse_line(make_chat_chunk(cmpl_id, created, model_id, content=title))
                    yield sse_line(make_chat_chunk(cmpl_id, created, model_id, finish_reason="stop"))
                    yield sse_line("[DONE]")

                return StreamingResponse(_title_sse(), media_type="text/event-stream", headers=headers)
            return JSONResponse(make_chat_completion(cmpl_id, created, model_id, content=title), headers=headers)

        try:
            res = _invoke_upstream_turn(
                run_id=run_id,
                session_id=session_id,
                cfg=cfg,
                model_id=model_id,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                strict_pin=strict_pin,
                proxy_override=proxy_override,
                has_tools=bool(tools),
                image_inputs=image_inputs,
                img_temp_files=img_temp_files,
            )
        except PinViolationError as exc:
            _bump("pin_violations", 1)
            _bump("requests_failed", 1, last_err=str(exc), run_id=run_id)
            err_rec = {
                "kind": "pin_violation",
                "run_id": run_id,
                "session_id": session_id,
                "provider": driver.provider_id,
                "model": model_id,
                "status": "failed",
                "code": exc.code,
                "error": str(exc),
                "raw_body": body,
            }
            raw_logger.append("errors_raw.jsonl", err_rec)
            _persist_session_turn(sessions_dir, session_id, err_rec)
            return JSONResponse(openai_error_json(str(exc), code=exc.code), status_code=exc.status_code)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            _bump("requests_failed", 1, last_err=err_msg, run_id=run_id)
            err_rec = {
                "kind": "upstream_error",
                "run_id": run_id,
                "session_id": session_id,
                "provider": driver.provider_id,
                "model": model_id,
                "status": "failed",
                "code": getattr(exc, "code", "upstream_error"),
                "error": err_msg,
                "traceback": traceback.format_exc(),
                "raw_request_preview": messages[-3:],
            }
            raw_logger.append("errors_raw.jsonl", err_rec)
            raw_logger.append("turns_raw.jsonl", err_rec)
            _persist_session_turn(sessions_dir, session_id, err_rec)
            status_code = getattr(exc, "status_code", 502)
            return JSONResponse(openai_error_json(err_msg, code=err_rec["code"]), status_code=status_code)

        _bump("requests_ok", 1, run_id=run_id)
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        clean_txt = res["clean_text"]
        tool_calls = res["tool_calls"]
        actual_model = res["actual_model"]
        finish_reason = "tool_calls" if tool_calls else "stop"
        total_ms = int((time.perf_counter() - t0) * 1000)

        turn_rec = {
            "kind": "chat_completion",
            "run_id": run_id,
            "session_id": session_id,
            "provider": driver.provider_id,
            "requested_model": model_id,
            "model": actual_model,
            "status": "ok",
            "finish_reason": finish_reason,
            "stream": stream,
            "proxy_used": res["proxy_used"],
            "pacing_wait_sec": res["wait_sec"],
            "latency_ms": total_ms,
            "tools_declared": len(tools or ()),
            "tool_calls_count": len(tool_calls),
            "raw_user_prompt": res["latest_user"],
            "raw_upstream_response": res["full_text"],
            "parsed_tool_calls": tool_calls,
            "done_meta": res["done_meta"],
            "saw_fallback": res["saw_fallback"],
        }
        raw_logger.append("turns_raw.jsonl", turn_rec)
        _persist_session_turn(sessions_dir, session_id, turn_rec)

        headers = {
            "X-Bridge-Provider": driver.provider_id,
            "X-Bridge-Model": actual_model,
            "X-Bridge-Run-Id": run_id,
            "X-Bridge-Latency-Ms": str(total_ms),
        }

        if not stream:
            payload = make_chat_completion(
                cmpl_id,
                created,
                actual_model,
                content=clean_txt,
                tool_calls=tool_calls or None,
                finish_reason=finish_reason,
                extra_meta={
                    "provider": driver.provider_id,
                    "run_id": run_id,
                    "proxy_used": res["proxy_used"],
                    "latency_ms": total_ms,
                },
            )
            return JSONResponse(payload, headers=headers)

        def _sse_gen():
            yield sse_line(make_chat_chunk(cmpl_id, created, actual_model, role="assistant"))
            if clean_txt:
                step = 64
                for idx in range(0, len(clean_txt), step):
                    yield sse_line(make_chat_chunk(cmpl_id, created, actual_model, content=clean_txt[idx : idx + step]))
            if tool_calls:
                yield sse_line(make_chat_chunk(cmpl_id, created, actual_model, tool_calls=tool_calls))
            yield sse_line(make_chat_chunk(cmpl_id, created, actual_model, finish_reason=finish_reason))
            yield sse_line("[DONE]")

        return StreamingResponse(_sse_gen(), media_type="text/event-stream", headers=headers)

    return app


def run_bridge_cli(
    driver_factory: Callable[[], BridgeDriver],
    argv: Optional[List[str]] = None,
) -> None:
    import argparse
    import subprocess

    parser = argparse.ArgumentParser(description="OpenCode Provider Bridge Runner")
    parser.add_argument("--replace", action="store_true", help="Terminate previous instance via pid file before starting")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    driver = driver_factory()
    ensure_headless_stdio(driver.base_dir / "raw_logs", driver.provider_id)
    cfg = driver.config_manager.get()
    host = str(cfg.get("host") or args.host or "127.0.0.1")
    port = int(args.port or cfg.get("port") or 8026)
    pid_file = driver.base_dir / "bridge.pid"

    if args.replace and pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if old_pid and old_pid != os.getpid():
                subprocess.run(["taskkill", "/F", "/PID", str(old_pid)], capture_output=True)
                time.sleep(0.4)
        except Exception:
            pass

    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    app = create_bridge_app(driver)
    _update_health_snapshot(driver, {"status": "booting", "pid": os.getpid()})
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)

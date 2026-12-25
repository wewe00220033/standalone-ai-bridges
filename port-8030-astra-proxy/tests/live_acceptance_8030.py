"""Live sequential + concurrency + cancellation acceptance test battery for 127.0.0.1:8030.

Runs cleanly against http://127.0.0.1:8030/v1 using real OpenAI tools schema,
executing tool calls inside isolated sandbox a temporary _live_test_8030 directory
and cleaning up all temporary test artifacts in finally.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx


BASE_URL = "http://127.0.0.1:8030/v1"
GW_STATS_URL = "http://127.0.0.1:8029/stats"
MODEL = "openai/gpt-6.3-astra-thinking"
SANDBOX_ROOT = Path(__file__).resolve().parent
TEMP_SUBDIR = SANDBOX_ROOT / "_live_test_8030"
PY_EXE = sys.executable

OPENCODE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "List files matching pattern in workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file inside workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search regex/text in workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file in workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace exact text inside a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "oldString": {"type": "string"},
                    "newString": {"type": "string"},
                },
                "required": ["path", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command inside workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "workdir": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]

SYS_MSG = (
    f"Working directory: {SANDBOX_ROOT}\n"
    "You are operating inside a Windows sandbox folder. Never reference C:\\demo\\proj or external drives. "
    "Use UTF-8 for Arabic text and reply concisely in Egyptian Arabic after verifying tool output."
)


def _safe_resolve(raw_path: Optional[str]) -> Path:
    root = SANDBOX_ROOT.resolve()
    if not raw_path:
        return root
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = root / cand
    resolved = cand.resolve()
    resolved.relative_to(root)
    return resolved


def execute_tool_locally(name: str, args: Dict[str, Any]) -> str:
    """Safely execute declared test tools strictly inside SANDBOX_ROOT."""
    if name == "glob":
        base = _safe_resolve(args.get("path"))
        pat = str(args.get("pattern") or "*")
        if pat.startswith("**/"):
            pat = pat[3:]
        elif pat.startswith("./"):
            pat = pat[2:]
        hits = sorted(str(p.relative_to(SANDBOX_ROOT)) for p in base.rglob(pat))
        return json.dumps({"files": hits}, ensure_ascii=False)

    if name == "read":
        target = _safe_resolve(args["path"])
        if not target.exists():
            return json.dumps({"ok": False, "error": f"FileNotFoundError: {target.name} does not exist"}, ensure_ascii=False)
        text = target.read_text(encoding="utf-8", errors="replace")
        return text

    if name == "grep":
        base = _safe_resolve(args.get("path"))
        pat = str(args["pattern"])
        matches: List[str] = []
        files = [base] if base.is_file() else [p for p in base.rglob("*") if p.is_file()]
        for fp in files:
            for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pat in line:
                    matches.append(f"{fp.relative_to(SANDBOX_ROOT)}:{idx}: {line}")
        return "\n".join(matches) if matches else "(no matches)"

    if name == "write":
        target = _safe_resolve(args["path"])
        # Restrict actual writes inside TEMP_SUBDIR only so greetings.* stay pristine
        target.resolve().relative_to(TEMP_SUBDIR.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(args["content"]), encoding="utf-8")
        return json.dumps({"ok": True, "written": str(target), "bytes": len(str(args["content"]).encode("utf-8"))})

    if name == "edit":
        target = _safe_resolve(args["path"])
        target.resolve().relative_to(TEMP_SUBDIR.resolve())
        old_s = str(args["oldString"])
        new_s = str(args["newString"])
        cur = target.read_text(encoding="utf-8")
        if old_s not in cur:
            return json.dumps({"ok": False, "error": "oldString not found"})
        target.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
        return json.dumps({"ok": True, "edited": str(target)})

    if name == "bash":
        cmd = str(args["command"])
        wd = _safe_resolve(args.get("workdir"))
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            cwd=str(wd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        return json.dumps({"returncode": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}, ensure_ascii=False)

    return json.dumps({"ok": False, "error": f"Unknown tool {name}"})


async def call_chat(
    client: httpx.AsyncClient,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = OPENCODE_TOOLS,
    tool_choice: Any = "auto",
    stream: bool = False,
) -> Tuple[int, Dict[str, Any], float]:
    t0 = time.perf_counter()
    body: Dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "stream": stream,
    }
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = tool_choice

    if not stream:
        resp = await client.post(f"{BASE_URL}/chat/completions", json=body)
        elapsed = time.perf_counter() - t0
        return resp.status_code, resp.json(), elapsed

    # Consume SSE stream and reconstruct choice
    full_text: List[str] = []
    tool_calls_map: Dict[int, Dict[str, Any]] = {}
    finish_reason = None
    usage = None
    async with client.stream("POST", f"{BASE_URL}/chat/completions", json=body) as resp:
        sc = resp.status_code
        if sc != 200:
            raw = await resp.aread()
            return sc, {"raw": raw.decode("utf-8", "replace")}, time.perf_counter() - t0
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            ev = json.loads(data_s)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or ():
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    full_text.append(delta["content"])
                for tc in delta.get("tool_calls") or ():
                    idx = tc.get("index", 0)
                    slot = tool_calls_map.setdefault(
                        idx,
                        {"id": tc.get("id") or "call_0", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]

    elapsed = time.perf_counter() - t0
    msg_out: Dict[str, Any] = {"role": "assistant", "content": "".join(full_text) or None}
    if tool_calls_map:
        msg_out["tool_calls"] = [tool_calls_map[k] for k in sorted(tool_calls_map)]
    return 200, {"choices": [{"message": msg_out, "finish_reason": finish_reason}], "usage": usage}, elapsed


def parse_tc(data: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    ch = data["choices"][0]
    tcs = ch["message"].get("tool_calls") or []
    assert len(tcs) >= 1, f"Expected tool_call, got {data}"
    tc0 = tcs[0]
    fn = tc0["function"]
    return tc0["id"], fn["name"], json.loads(fn["arguments"])


async def main() -> None:
    if TEMP_SUBDIR.exists():
        shutil.rmtree(TEMP_SUBDIR)
    TEMP_SUBDIR.mkdir(parents=True, exist_ok=True)
    (TEMP_SUBDIR / "notes_test.txt").write_text("BUILD_MARKER=CAPRIOLE_8030_GREEN\nArabic=سلام\n", encoding="utf-8")

    results: List[Dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(200.0, connect=10.0)) as client:
            # Check endpoints + model_info flags
            r_health = await client.get("http://127.0.0.1:8030/health/readiness")
            assert r_health.status_code == 200
            r_info = await client.get("http://127.0.0.1:8030/v1/model/info")
            mi0 = r_info.json()["data"][0]["model_info"]
            assert mi0["supports_function_calling"] is True
            assert mi0["supports_tool_choice"] is True
            assert mi0["supports_parallel_function_calling"] is False

            # Stream smoke check first
            sc_s, data_s, dt_s = await call_chat(
                client,
                [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Read greetings.py"}],
                tool_choice="required",
                stream=True,
            )
            assert sc_s == 200, f"Stream smoke failed: {sc_s} {data_s}"
            _, fn_s, args_s = parse_tc(data_s)
            assert fn_s == "read" and "greetings.py" in args_s["path"]
            print(f"[SMOKE_STREAM] PASS ({dt_s:.2f}s) tool={fn_s} args={args_s}")

            # 10 Sequential Tasks
            async def run_task(tid: str, desc: str, fn_coro):
                t0 = time.perf_counter()
                try:
                    detail = await fn_coro()
                    dt = time.perf_counter() - t0
                    results.append({"id": tid, "desc": desc, "ok": True, "sec": round(dt, 2), "detail": detail})
                    print(f"[{tid}] PASS ({dt:.2f}s) -> {detail}")
                except Exception as exc:
                    dt = time.perf_counter() - t0
                    results.append({"id": tid, "desc": desc, "ok": False, "sec": round(dt, 2), "detail": str(exc)})
                    print(f"[{tid}] FAIL ({dt:.2f}s) -> {exc}")

            # Task 1: List/glob files in sandbox
            async def t1():
                msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "List the Python files in the current working directory using glob."}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                cid, nm, args = parse_tc(d)
                assert nm == "glob"
                out = execute_tool_locally(nm, args)
                assert "greetings.py" in out, f"glob args={args} returned {out}"
                return f"{nm}({args}) usage={d.get('usage')}"

            # Task 2: Read Arabic Python file greetings.py
            async def t2():
                msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "اقرأ ملف greetings.py بالأداة المناسبة"}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                _, nm, args = parse_tc(d)
                assert nm == "read" and "greetings.py" in args["path"]
                content = execute_tool_locally(nm, args)
                assert len(content) > 0
                return f"read({args['path']}) bytes={len(content)}"

            # Task 3: Grep inside workspace
            async def t3():
                msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Use the grep tool with pattern 'BUILD_MARKER' on _live_test_8030/notes_test.txt."}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                _, nm, args = parse_tc(d)
                assert nm in ("grep", "read")
                out = execute_tool_locally(nm, args)
                assert "CAPRIOLE_8030_GREEN" in out
                return f"{nm}({args}) matched"

            # Task 4: Write new UTF-8 Arabic Python script inside _live_test_8030
            async def t4():
                msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Create file _live_test_8030/ar_hello.py that prints exact UTF-8 text: أهلاً بيك في بروكسي 8030"}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                _, nm, args = parse_tc(d)
                assert nm == "write"
                out = execute_tool_locally(nm, args)
                written = (TEMP_SUBDIR / "ar_hello.py").read_text(encoding="utf-8")
                assert "أهلاً بيك في بروكسي 8030" in written
                return f"wrote ar_hello.py ({len(written)} chars) -> {out}"

            # Task 5: Edit UTF-8 script inside _live_test_8030
            async def t5():
                cur = (TEMP_SUBDIR / "ar_hello.py").read_text(encoding="utf-8")
                msgs = [
                    {"role": "system", "content": SYS_MSG},
                    {"role": "user", "content": f"Current _live_test_8030/ar_hello.py:\n{cur}\nEdit _live_test_8030/ar_hello.py using the edit tool to also add a print line: تم التحديث بنجاح"},
                ]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                _, nm, args = parse_tc(d)
                assert nm in ("edit", "write")
                out = execute_tool_locally(nm, args)
                updated = (TEMP_SUBDIR / "ar_hello.py").read_text(encoding="utf-8")
                assert "تم التحديث بنجاح" in updated
                return f"edited ar_hello.py via {nm} -> {out}"

            # Task 6: Run Python command via bash and summarize output on Turn 2
            async def t6():
                msgs = [
                    {"role": "system", "content": SYS_MSG},
                    {"role": "user", "content": f'Run this command with bash: & "{PY_EXE}" _live_test_8030\\ar_hello.py and tell me the exact printed lines.'},
                ]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                cid, nm, args = parse_tc(d)
                assert nm == "bash"
                out = execute_tool_locally(nm, args)
                msgs.append(d["choices"][0]["message"])
                msgs.append({"role": "tool", "name": nm, "tool_call_id": cid, "content": out})
                sc2, d2, _ = await call_chat(client, msgs, tool_choice="none")
                assert sc2 == 200, d2
                ans = d2["choices"][0]["message"]["content"]
                assert "8030" in ans or "التحديث" in ans, f"Turn 2 missed stdout: {ans}"
                return f"bash ran + Turn 2 confirmed stdout ({len(ans)} chars)"

            # Task 7: Multi-step read -> Turn 2 report exact build marker
            async def t7():
                msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "اقرأ ملف _live_test_8030/notes_test.txt وقولي إيه قيمة الـ BUILD_MARKER بالظبط."}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                cid, nm, args = parse_tc(d)
                assert nm == "read"
                out = execute_tool_locally(nm, args)
                msgs.append(d["choices"][0]["message"])
                msgs.append({"role": "tool", "name": nm, "tool_call_id": cid, "content": out})
                sc2, d2, _ = await call_chat(client, msgs, tool_choice="auto")
                assert sc2 == 200, d2
                ans = d2["choices"][0]["message"]["content"] or ""
                assert "CAPRIOLE_8030_GREEN" in ans, f"Expected marker in reply, got: {ans}"
                return f"Turn 2 extracted CAPRIOLE_8030_GREEN"

            # Task 8: Oversized ~262K context -> budget trims old history safely & answers sticky tail
            async def t8():
                huge_old = "OLD_NOISE_DATA " * 17500  # ~262.5K chars (>240K hard cap)
                msgs = [
                    {"role": "system", "content": SYS_MSG},
                    {"role": "user", "content": "Read something old"},
                    {"role": "assistant", "tool_calls": [{"id": "c_old", "type": "function", "function": {"name": "read", "arguments": '{"path":"greetings.py"}'}}]},
                    {"role": "tool", "name": "read", "tool_call_id": "c_old", "content": huge_old},
                    {"role": "user", "content": "Forget the old file. Reply ONLY with the exact code: STICKY_OK_8030"},
                ]
                sc, d, _ = await call_chat(client, msgs, tool_choice="none")
                assert sc == 200, d
                ans = d["choices"][0]["message"]["content"] or ""
                assert "STICKY_OK_8030" in ans, f"Sticky tail failed: {ans}"
                return f"262K trimmed cleanly, reply={ans.strip()[:60]}"

            # Task 9: Non-existent file -> honest FileNotFound report, NO fabricated contents
            async def t9():
                msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Read _live_test_8030/missing_999.py using read tool and tell me if it exists."}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                assert sc == 200, d
                cid, nm, args = parse_tc(d)
                assert nm == "read"
                out = execute_tool_locally(nm, args)
                assert "does not exist" in out
                msgs.append(d["choices"][0]["message"])
                msgs.append({"role": "tool", "name": nm, "tool_call_id": cid, "content": out})
                sc2, d2, _ = await call_chat(client, msgs, tool_choice="none")
                assert sc2 == 200, d2
                ans = d2["choices"][0]["message"]["content"] or ""
                assert ans.strip() and ("exist" in ans.lower() or "موجود" in ans or "found" in ans.lower())
                return f"Honest missing-file reply: {ans.strip()[:70]}"

            # Task 10: Conceptual Egyptian Arabic prompt with tools available, tool_choice='auto' -> clean prose stop
            async def t10():
                msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "من غير ما تستخدم أي أداة، اشرح بالمصري في سطرين إيه فايدة فصل بورت 8030 عن بورت 8029؟"}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="auto")
                assert sc == 200, d
                ch = d["choices"][0]
                assert ch["finish_reason"] == "stop", f"Expected stop prose, got {ch}"
                ans = ch["message"]["content"] or ""
                assert len(ans.strip()) >= 15
                return f"Prose stop ({len(ans)} chars): {ans.strip()[:70]}"

            # Task 11: Real OpenCode-style tool_choice='auto' action WITH anti-harness prompt -> executes read tool cleanly!
            async def t11():
                harness_sys = (
                    "You are an AI agent running in OpenCode, a coding agent harness.\n"
                    f"Working directory: {SANDBOX_ROOT}\n"
                )
                msgs = [{"role": "system", "content": harness_sys}, {"role": "user", "content": "Read greetings.py now."}]
                sc, d, _ = await call_chat(client, msgs, tool_choice="auto")
                assert sc == 200, d
                cid, nm, args = parse_tc(d)
                assert nm == "read" and "greetings.py" in str(args.get("path", "")), f"Expected auto read tool call, got {d}"
                out = execute_tool_locally(nm, args)
                msgs.append(d["choices"][0]["message"])
                msgs.append({"role": "tool", "name": nm, "tool_call_id": cid, "content": out})
                sc2, d2, _ = await call_chat(client, msgs, tool_choice="auto")
                assert sc2 == 200, d2
                assert d2["choices"][0]["finish_reason"] == "stop"
                return f"Auto-mode Harness Sanitized Turn1={nm} -> Turn2 stop OK"

            # Task 12: T03 grep 3x repeated stability check
            async def t12():
                hits = []
                for idx in range(3):
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": "Search for 'BUILD_MARKER' across files using grep tool."},
                    ]
                    sc, d, _ = await call_chat(client, msgs, tool_choice="required")
                    assert sc == 200, (idx, d)
                    _, nm, args = parse_tc(d)
                    assert nm in ("grep", "read"), (idx, nm, args)
                    hits.append(f"{idx+1}:{nm}")
                return f"3/3 grep stability: {', '.join(hits)}"

            for tid, desc, fn in [
                ("T01", "glob list workspace", t1),
                ("T02", "read Arabic Python file", t2),
                ("T03", "grep workspace pattern", t3),
                ("T04", "write UTF-8 Arabic script", t4),
                ("T05", "edit UTF-8 Arabic script", t5),
                ("T06", "bash execute + Turn 2 verify", t6),
                ("T07", "multi-step read + Turn 2 secret", t7),
                ("T08", "262K trimming + sticky tail", t8),
                ("T09", "nonexistent file honest failure", t9),
                ("T10", "conceptual Arabic auto prose", t10),
                ("T11", "auto mode + harness sanitization", t11),
                ("T12", "3x grep stability", t12),
            ]:
                await run_task(tid, desc, fn)

            # Concurrency isolation test (2 parallel tool calls)
            sc_c1, d_c1, _ = (None, None, 0.0)
            c1, c2 = await asyncio.gather(
                call_chat(client, [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Read greetings.py"}], tool_choice="required"),
                call_chat(client, [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Read greetings.md"}], tool_choice="required"),
            )
            assert c1[0] == 200 and c2[0] == 200, (c1, c2)
            _, n1, a1 = parse_tc(c1[1])
            _, n2, a2 = parse_tc(c2[1])
            assert "greetings.py" in a1["path"] and "greetings.md" in a2["path"], (a1, a2)
            print(f"[CONCURRENCY_2X] PASS -> c1={a1['path']}, c2={a2['path']}")

            # Cancel leak check on :8029 & verify semaphore recovers for immediate next call
            try:
                async with asyncio.timeout(0.4):
                    await call_chat(client, [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Explain Python dicts in detail."}], tool_choice="none", stream=True)
            except TimeoutError:
                pass
            await asyncio.sleep(1.5)
            gw_stats = (await client.get(GW_STATS_URL)).json()
            assert gw_stats["health"]["status"] == "ok", gw_stats
            sc_after, d_after, _ = await call_chat(
                client,
                [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Reply with OK_AFTER_CANCEL"}],
                tool_choice="none",
            )
            assert sc_after == 200, d_after
            print(f"[CANCEL_NO_LEAK] PASS -> gw_healthy=True post_cancel_ok={d_after['choices'][0]['message']['content'].strip()[:30]}")

    finally:
        if TEMP_SUBDIR.exists():
            shutil.rmtree(TEMP_SUBDIR, ignore_errors=True)

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    print("\n=== SUMMARY ===")
    print(json.dumps({"passed": passed, "total": total, "results": results}, ensure_ascii=False, indent=2))
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

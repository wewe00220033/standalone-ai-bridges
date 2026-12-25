"""OpenAI-compatible SSE, completion JSON, and error envelope helpers."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional


def sse_line(payload: Any) -> str:
    if isinstance(payload, str):
        return f"data: {payload}\n\n"
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def make_chat_chunk(
    cmpl_id: str,
    created: int,
    model: str,
    *,
    role: Optional[str] = None,
    content: Optional[str] = None,
    reasoning_content: Optional[str] = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    finish_reason: Optional[str] = None,
    usage: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    delta: Dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        tc_deltas = []
        for idx, tc in enumerate(tool_calls):
            tc_deltas.append(
                {
                    "index": idx,
                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": tc.get("function") or {},
                }
            )
        delta["tool_calls"] = tc_deltas

    chunk: Dict[str, Any] = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def make_chat_completion(
    cmpl_id: str,
    created: int,
    model: str,
    *,
    content: Optional[str] = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    reasoning_content: Optional[str] = None,
    finish_reason: Optional[str] = None,
    usage: Optional[Dict[str, int]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant"}
    if tool_calls:
        msg["content"] = content if content else None
        msg["tool_calls"] = tool_calls
        fr = finish_reason or "tool_calls"
    else:
        msg["content"] = content or ""
        fr = finish_reason or "stop"
    if reasoning_content:
        msg["reasoning_content"] = reasoning_content

    resp: Dict[str, Any] = {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": fr,
            }
        ],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    if extra_meta:
        resp["bridge_meta"] = extra_meta
    return resp


def openai_error_json(
    message: str,
    *,
    code: str = "provider_error",
    err_type: str = "api_error",
    param: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "error": {
            "message": str(message),
            "type": err_type,
            "param": param,
            "code": code,
        }
    }


def single_completion_response(model: str, text: str, *, finish_reason: str = "stop") -> Dict[str, Any]:
    return make_chat_completion(
        f"chatcmpl-{uuid.uuid4().hex[:16]}",
        int(time.time()),
        model,
        content=text,
        finish_reason=finish_reason,
    )

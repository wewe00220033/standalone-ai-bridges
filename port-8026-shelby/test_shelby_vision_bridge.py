"""Vision bridge wiring tests for the Shelby OpenCode bridge (port 8026).

Covers:
  (a) text-only messages pass through with image_inputs == [] (behaviour unchanged),
  (b) multi-image messages (https URL + data:image/jpeg;base64) forward BOTH images
      to shelby_chat.stream_ask(..., image_inputs=[...]), decode the data URI into a
      real temp file with the exact bytes while running, and clean it up in the
      finally block after the response completes (uploads are NEVER blocked),
  (c) /health exposes the precise capabilities block
      {"gpt-5-3-high": {"vision": True, "image_gen": False, "role": "visual_judge_primary"}}.

Run with:
  py -3.12 -B -X utf8 -m pytest -q .Open-Code-ChatGPT_Shelby/test_shelby_vision_bridge.py
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest

BRIDGE_DIR = Path(__file__).resolve().parent
SHARED_PARENT = BRIDGE_DIR.parent
for _p in (str(SHARED_PARENT), str(BRIDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shelby_bridge  # noqa: E402
from shared_bridge_core.openai_server import create_bridge_app  # noqa: E402
from shared_bridge_core.tool_emulation import (  # noqa: E402
    extract_image_inputs,
    flatten_content,
    normalize_messages_for_upstream,
)

TestClient = pytest.importorskip(
    "fastapi.testclient", reason="fastapi TestClient required"
).TestClient

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00\x10JFIF\x00" + b"fake-jpeg-payload-0123456789"
DATA_URI_JPEG = "data:image/jpeg;base64," + base64.b64encode(JPEG_BYTES).decode("ascii")
HTTPS_URL = "https://example.com/a.png"


# ---------------------------------------------------------------------------
# Fakes / fixtures
# ---------------------------------------------------------------------------
class _FakeConfigManager:
    def __init__(self, cfg: Dict[str, Any]):
        self._cfg = cfg
        self.last_error = None

    def get(self) -> Dict[str, Any]:
        return self._cfg


def _fake_stream(up_msgs, model_id, opts) -> Iterator[Dict[str, Any]]:
    yield {"event": "delta", "delta": "pong"}
    yield {"event": "done", "model": model_id, "text": "pong"}


def _base_cfg() -> Dict[str, Any]:
    cfg = dict(shelby_bridge.DEFAULT_CONFIG)
    cfg["allow_internal_fallback"] = False
    cfg["rate_limit"] = {"min_delay_sec": 0, "max_delay_sec": 0}
    return cfg


@pytest.fixture()
def bridge_setup(tmp_path, monkeypatch):
    """Real shelby driver with a stubbed shelby_chat.stream_ask; temp app dir."""
    driver = shelby_bridge.build_driver()
    driver.base_dir = tmp_path

    captured: List[Any] = []
    monkeypatch.setattr(
        driver,
        "call_stream_fn",
        lambda up_msgs, model_id, opts: (
            captured.append((up_msgs, model_id, opts)),
            _fake_stream(up_msgs, model_id, opts),
        )[-1],
    )

    client = TestClient(create_bridge_app(driver))
    return client, captured


# ---------------------------------------------------------------------------
# (a) Text-only messages: behaviour completely unchanged
# ---------------------------------------------------------------------------
def test_text_only_messages_forward_empty_image_inputs(bridge_setup):
    client, captured = bridge_setup
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5-3-high",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello, plain text only."},
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "pong"
    assert len(captured) == 1
    _, model_id, opts = captured[0]
    assert model_id == "gpt-5-3-high"
    # Vision wiring is additive: text-only requests must see an empty list
    assert opts.get("image_inputs") == []


def test_text_only_normalization_unchanged():
    msgs = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "first"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "second part"}],
        },
    ]
    up_msgs, sys_prompt, latest_user = normalize_messages_for_upstream(
        msgs, None, None, supports_system_role=True
    )
    assert "sys prompt" in sys_prompt
    # Adjacent same-role user turns are coalesced (original unchanged behaviour):
    # "first" and the text part "second part" merge into one user turn.
    assert latest_user == "first\n\nsecond part"
    assert up_msgs[-1]["role"] == "user"
    assert up_msgs[-1]["content"] == "first\n\nsecond part"
    # flatten_content handles strings and text-part lists exactly as before
    assert flatten_content("abc") == "abc"
    assert flatten_content([{"type": "text", "text": "t1"}]) == "t1"
    assert flatten_content(None) == ""


# ---------------------------------------------------------------------------
# (b) Multi-image messages: https + data:jpeg base64 -> both forwarded, temp cleaned
# ---------------------------------------------------------------------------
def _post_image_message(client: TestClient, stream: bool):
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5-3-high",
            "stream": stream,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in these images?"},
                        {"type": "image_url", "image_url": {"url": HTTPS_URL}},
                        {"type": "image_url", "image_url": {"url": DATA_URI_JPEG}},
                    ],
                }
            ],
        },
    )


@pytest.mark.parametrize("stream", [False, True])
def test_multi_image_message_forwards_both_and_cleans_temp(bridge_setup, stream):
    client, captured = bridge_setup
    resp = _post_image_message(client, stream)
    assert resp.status_code == 200, resp.text

    assert len(captured) == 1
    _, model_id, opts = captured[0]
    assert model_id == "gpt-5-3-high"

    image_inputs = opts.get("image_inputs") or []
    # Both images forwarded, never blocked
    assert len(image_inputs) == 2
    assert image_inputs[0] == HTTPS_URL

    temp_path = image_inputs[1]
    assert temp_path != HTTPS_URL
    # The finally-cleanup must have removed the decoded temp file after completion
    assert not os.path.exists(temp_path), f"temp file not cleaned up: {temp_path}"


def test_data_uri_decodes_exact_bytes_and_cleanup():
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": HTTPS_URL}},
                {"type": "image_url", "image_url": {"url": DATA_URI_JPEG}},
            ],
        }
    ]
    image_inputs, temp_files = extract_image_inputs(msgs)
    try:
        assert image_inputs[0] == HTTPS_URL
        assert len(temp_files) == 1
        tmp_path = temp_files[0]
        assert image_inputs[1] == tmp_path
        # File exists during the turn with the exact decoded bytes
        assert os.path.exists(tmp_path)
        assert tmp_path.lower().endswith(".jpg")
        with open(tmp_path, "rb") as fh:
            assert fh.read() == JPEG_BYTES
    finally:
        for tf in temp_files:
            try:
                os.remove(tf)
            except OSError:
                pass
    # Cleanup verified: file gone from disk after the finally block
    assert not os.path.exists(tmp_path)


# ---------------------------------------------------------------------------
# (c) /health exposes the precise capabilities block
# ---------------------------------------------------------------------------
def test_health_exposes_exact_capabilities(bridge_setup):
    client, _ = bridge_setup
    resp = client.get("/health")
    assert resp.status_code == 200, resp.text
    body = resp.json()

    # Existing fields preserved
    assert body["status"] == "ok"
    assert body["provider_id"] == "shelby"
    assert "exposed_models" in body

    caps = body.get("driver_meta", {}).get("capabilities")
    assert caps == {
        "gpt-5-3-high": {
            "vision": True,
            "image_gen": False,
            "role": "visual_judge_primary",
        }
    }
    assert caps["gpt-5-3-high"]["vision"] is True
    assert caps["gpt-5-3-high"]["image_gen"] is False


def test_shared_bridge_core_imports_cleanly():
    import importlib

    for mod_name in (
        "shared_bridge_core",
        "shared_bridge_core.openai_server",
        "shared_bridge_core.tool_emulation",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None
    from shared_bridge_core.tool_emulation import extract_image_inputs as fn

    assert callable(fn)

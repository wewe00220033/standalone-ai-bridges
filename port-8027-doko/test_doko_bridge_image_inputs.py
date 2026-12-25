"""Offline tests (2026-12-21, VIS-01 round 2): doko_bridge.call_stream must forward opts["image_inputs"]
to DuckAIUltimateClient.stream_chat(images=...). No network: the upstream doko_chat module is faked and the
bridge config lives in tmp_path (the real doko_config.json is never read or written).

Run: python -B -m pytest -q -p no:cacheprovider test_doko_bridge_image_inputs.py
"""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

import doko_bridge as db

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-png-body"
DATA_URI = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")


class _FakeClient:
    calls: List[Dict[str, Any]] = []

    def __init__(self, model: str, keep_history: bool, proxy: Any) -> None:
        self.model = model

    def stream_chat(self, prompt: str, **kw: Any):
        _FakeClient.calls.append({"prompt": prompt, **kw})
        yield {"event": "delta", "text": "نص منقول"}
        yield {"event": "done", "text": "نص منقول", "history": ["dropped"]}

    def close(self) -> None:
        pass


@pytest.fixture()
def driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _FakeClient.calls = []
    monkeypatch.setattr(db, "BASE_DIR", tmp_path)
    monkeypatch.setattr(db, "load_module_from_path", lambda name, path: SimpleNamespace(DuckAIUltimateClient=_FakeClient))
    return db.build_driver()


def _run(driver, image_inputs: Any) -> Dict[str, Any]:
    msgs = [{"role": "user", "content": "اقرأ الصورة\n[image omitted]"}]
    events = list(driver.call_stream_fn(msgs, "gpt-6-luna", {"image_inputs": image_inputs}))
    assert events[-1] == {"event": "done", "text": "نص منقول"}, "history is still stripped from the done event"
    assert len(_FakeClient.calls) == 1
    return _FakeClient.calls[0]


def test_local_temp_file_from_data_uri_is_forwarded(driver, tmp_path: Path) -> None:
    # openai_server.extract_image_inputs decodes data: URIs into a temp file and passes its path.
    img = tmp_path / "bridge_img_x.png"
    img.write_bytes(PNG)
    call = _run(driver, [str(img)])
    assert call["images"] == [str(img)]
    assert call["prompt"].startswith("اقرأ الصورة")


def test_data_uri_is_forwarded(driver) -> None:
    assert _run(driver, [DATA_URI])["images"] == [DATA_URI]


def test_no_images_keeps_previous_call_shape(driver) -> None:
    call = _run(driver, [])
    assert call["images"] is None
    assert call["model"] == "gpt-6-luna" and call["history_override"] == []


def test_missing_empty_and_remote_refs_are_skipped(driver, tmp_path: Path) -> None:
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    good = tmp_path / "good.png"
    good.write_bytes(PNG)
    call = _run(driver, [str(tmp_path / "missing.png"), str(empty), "https://tmpfiles.org/dl/x.png", "", None, str(good)])
    assert call["images"] == [str(good)]


def test_image_args_helper_directly(tmp_path: Path) -> None:
    good = tmp_path / "a.webp"
    good.write_bytes(b"RIFF\x00\x00\x00\x00WEBPx")
    assert db._doko_image_args(None) == []
    assert db._doko_image_args([str(good), DATA_URI, "http://x/y.png"]) == [str(good), DATA_URI]


def test_real_doko_chat_accepts_images_keyword() -> None:
    """Contract check against the real upstream script (signature only, nothing is called)."""
    import inspect

    cfg_path = Path(db.DEFAULT_CONFIG["provider_script"])
    if not cfg_path.exists():
        pytest.skip("upstream doko_chat.py not present")
    src = cfg_path.read_text(encoding="utf-8")
    assert "def stream_chat(" in src
    start = src.index("def stream_chat(")
    sig = src[start : src.index(")", src.index("history_override", start)) + 1]
    assert "images:" in sig and "history_override" in sig, sig
    assert inspect.isfunction(db._doko_image_args)

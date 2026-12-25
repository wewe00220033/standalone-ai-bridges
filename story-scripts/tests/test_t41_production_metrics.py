"""اختبار T41 — مؤشرات PoC مسجلة في ``production`` داخل ``storyboard.json``.

معيار النجاح: القيم مسجلة فعلاً في ``production`` (زمن كلي، تكلفة تقديرية،
ومعدل نجاح توليد المشاهد ≥ 90%).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.record_production_metrics import record  # noqa: E402

SB = ROOT / "stories" / "salim_sweets" / "storyboard.json"


@pytest.fixture(scope="module")
def production() -> dict:
    record()  # إعادة حساب وكتابة الكتلة (idempotent) قبل الفحص
    return json.loads(SB.read_text(encoding="utf-8"))["production"]


def test_t41_production_block_recorded(production: dict) -> None:
    for key in ("recorded_at", "timeline", "scene_generation", "estimated_cost"):
        assert key in production, f"missing production key: {key}"


def test_t41_total_production_time(production: dict) -> None:
    tl = production["timeline"]
    assert tl["total_production_seconds"] > 0
    assert tl["story_generation_seconds"] >= 0
    assert tl["compose_seconds"] >= 0
    for k in ("input_at", "storyboard_at", "pdf_at", "qr_pdf_at"):
        assert tl[k].endswith("Z"), f"{k} not ISO-UTC: {tl[k]!r}"


def test_t41_scene_success_rate_meets_target(production: dict) -> None:
    sg = production["scene_generation"]
    assert sg["scenes_total"] == 8
    assert sg["scenes_succeeded"] == sg["scenes_total"]
    assert sg["scenes_failed"] == 0
    assert sg["success_rate"] >= 0.90
    assert sg["target"] == 0.90
    assert sg["target_met"] is True


def test_t41_estimated_cost(production: dict) -> None:
    cost = production["estimated_cost"]
    assert cost["currency"] == "USD"
    assert cost["poc_actual_usd"] >= 0
    est = cost["per_story_estimate_usd"]
    assert est["total"] > 0
    parts = est["text_generation"] + est["image_generation_8_scenes"] + est["pdf_compose"]
    assert abs(est["total"] - parts) < 1e-9

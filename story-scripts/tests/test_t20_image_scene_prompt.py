# -*- coding: utf-8 -*-
"""اختبارات T20 — قالب وصف المشهد لتوليد الصور (D08) مع قاعدة reference-first (D06)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "prompts" / "image_scene_prompt.md"


def _text() -> str:
    return TEMPLATE.read_text(encoding="utf-8")


def test_t20_template_file_exists():
    assert TEMPLATE.exists()


def test_t20_required_placeholders_present():
    text = _text()
    required = [
        "{scene_id}",
        "{scene_title}",
        "{character_name}",
        "{character_age}",
        "{character_card}",
        "{reference_image}",
        "{setting}",
        "{action}",
        "{emotion}",
        "{props}",
        "{composition}",
        "{color_palette}",
        "{style_block}",
        "{negative_prompt}",
    ]
    for var in required:
        assert var in text, f"متغير مفقود من القالب: {var}"


def test_t20_reference_first_rule_documented():
    text = _text()
    assert "reference-first" in text
    assert "D06" in text
    assert "D08" in text
    assert "إلزامي" in text
    # المسارات المرجعية التجريبية المعتمدة في T19a
    assert "assets/reference/salim_demo_ref.png" in text


def test_t20_retry_policy_documented():
    text = _text()
    assert "3" in text
    assert "محاولات" in text
    assert "retry_count" in text
    assert "error_log" in text


def test_t20_filled_example_and_checklist():
    text = _text()
    # مثال معبأ لسيناريو الطائرة (موضوع 5) تمهيداً لـ T21
    assert "SC-01" in text
    assert "Negative prompt:" in text
    # قائمة فحص قبل الإرسال
    assert "Checklist" in text or "قائمة فحص" in text

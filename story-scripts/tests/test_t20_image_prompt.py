# -*- coding: utf-8 -*-
"""اختبارات T20 — توثيق prompts/image_scene_prompt.md (قالب مستقل D08 + reference-first إلزامي D06)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "prompts" / "image_scene_prompt.md"


def _text() -> str:
    return DOC.read_text(encoding="utf-8")


def test_t20_doc_exists_and_substantial():
    assert DOC.is_file(), "prompts/image_scene_prompt.md غير موجود"
    assert DOC.stat().st_size > 800, "الملف صغير جداً — التوثيق غير مكتمل"


def test_t20_documents_decisions_d06_d08():
    t = _text()
    assert "D06" in t and "D08" in t
    assert "reference-first" in t


def test_t20_reference_image_is_mandatory():
    t = _text()
    assert "إلزامي" in t
    assert "reference_image" in t
    assert "assets/reference/" in t
    assert "بدون" in t or "بلا" in t  # لا توليد بدون صورة مرجعية


def test_t20_required_placeholders_present():
    t = _text()
    for ph in ("{{child_name}}", "{{age_group}}", "{{reference_image}}",
               "{{page_number}}", "{{scene_description}}", "{{characters}}",
               "{{background}}"):
        assert ph in t, f"المتغير {ph} مفقود من القالب"


def test_t20_retry_limit_and_parental_consent():
    t = _text()
    assert "retry_count" in t and "3" in t
    assert "ولي الأمر" in t
    assert "صور حقيقية" in t


def test_t20_scene_fields_match_schema():
    schema = json.loads((ROOT / "schemas" / "story_storyboard.schema.json").read_text(encoding="utf-8"))
    scene_props = set(schema["properties"]["scenes"]["items"]["properties"].keys())
    t = _text()
    for field in ("page_number", "scene_description", "reference_image",
                  "characters", "background", "text_position"):
        assert field in scene_props, f"الحقل {field} غير موجود في المخطط"
        assert field in t, f"الحقل {field} غير موثق في القالب"

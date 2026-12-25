"""T09 — التحقق من مدخلات التجربة المحدودة (سليم والحلويات)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "stories" / "salim_sweets" / "input.json"
SCHEMA = ROOT / "schemas" / "story_storyboard.schema.json"


def load():
    return json.loads(INPUT.read_text(encoding="utf-8"))


def test_input_exists_and_is_valid_json():
    assert INPUT.is_file(), f"missing {INPUT}"
    data = load()
    assert isinstance(data, dict)


def test_required_blocks_present():
    data = load()
    for key in ("story_meta", "child_profile", "educational_objective"):
        assert key in data, key
        assert isinstance(data[key], dict)


def test_values_match_schema_enums():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    sm = schema["properties"]["story_meta"]["properties"]
    cp = schema["properties"]["child_profile"]["properties"]
    eo = schema["properties"]["educational_objective"]["properties"]
    data = load()
    meta, child, obj = data["story_meta"], data["child_profile"], data["educational_objective"]
    assert meta["language"] in sm["language"]["enum"]
    assert 1 <= meta["topic_id"] <= 5
    assert sm["target_pages"]["minimum"] <= meta["target_pages"] <= sm["target_pages"]["maximum"]
    assert child["age_group"] in cp["age_group"]["enum"]
    assert obj["skill_type"] in eo["skill_type"]["enum"]
    assert child["reference_images"], "D06: reference_images لازم تكون موجودة"
    assert len(child["reference_images"]) >= cp["reference_images"]["minItems"]


def test_poc_salim_and_sweets_lesson():
    data = load()
    assert data["child_profile"]["child_name"] == "سليم"
    assert data["story_meta"]["target_pages"] == 8
    lesson = data["educational_objective"]["lesson"]
    assert "الاعتدال" in lesson and "الحلويات" in lesson
    assert len(data["educational_objective"]["success_criteria"]) > 20


def test_no_pii_leaked():
    raw = INPUT.read_text(encoding="utf-8")
    data = load()
    joined = json.dumps(data, ensure_ascii=False)
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", joined), "email leaked"
    assert not re.search(r"(?:\+?966|\+?20|\+?971)?5\d{8}\b", joined), "phone leaked"
    for bad in ("birth_date", "birthdate", "address", "school_name", "national_id", "password"):
        assert bad not in raw.lower(), f"PII field {bad} not allowed"
    assert data.get("input_constraints", {}).get("contains_pii") is False


def test_tone_constraints_documented():
    c = load()["input_constraints"]
    assert c["max_chars_per_page"] <= 200
    assert "تخويف" in " ".join(c["forbidden_tones"])
    assert c["placeholders_pending"], "لازم توثيق العناصر المؤجلة (T19/T19a)"

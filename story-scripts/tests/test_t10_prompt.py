"""اختبار T10: وجود برومبت توليد القصة العربية ومتغيراته المطلوبة."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "prompts" / "story_generation_ar.md"


def test_prompt_exists():
    assert PROMPT.is_file(), "prompts/story_generation_ar.md مفقود"


def test_prompt_required_variables():
    txt = PROMPT.read_text(encoding="utf-8")
    for var in ("{{child_name}}", "{{lesson}}", "{{pages}}"):
        assert var in txt, f"المتغير {var} غير موجود في البرومبت"


def test_prompt_has_core_rules():
    txt = PROMPT.read_text(encoding="utf-8")
    for token in ("JSON", "forbidden_tones", "max_chars_per_page", "page_number"):
        assert token in txt, f"العنصر {token} غير موجود في البرومبت"

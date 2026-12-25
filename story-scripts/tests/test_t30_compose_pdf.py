"""T30/T30a/T30b — اختبار قالب HTML/CSS العربي وتوليد PDF والتحقق الآلي."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import compose_pdf  # noqa: E402

SB = ROOT / "stories" / "salim_sweets" / "storyboard.json"
PDF = ROOT / "output" / "salim_sweets.pdf"


def _storyboard() -> dict:
    return json.loads(SB.read_text(encoding="utf-8"))


def test_html_rtl_and_embedded_font():
    sb = _storyboard()
    out = compose_pdf.build_html(sb, SB.parent)
    plain = html.unescape(out)
    assert 'lang="ar"' in out and 'dir="rtl"' in out
    assert "@font-face" in out and "data:font/ttf;base64," in out
    assert out.count('class="page"') == len(sb["scenes"]) == 8
    assert out.count('class="art') == 8
    for scene in sb["scenes"]:
        assert scene["text"] in plain
    assert "StoryArabic" in out


def test_pdf_generated_and_verified():
    assert compose_pdf.main([str(SB)]) == 0
    assert PDF.is_file() and PDF.stat().st_size > 20000
    report = compose_pdf.verify_pdf(PDF, _storyboard())
    assert report["pages"] == 8 == report["expected_pages"]
    assert report["missing_text"] == []
    assert report["missing_image"] == []
    assert report["boxes"] == 0
    assert report["font_embedded"] is True
    assert report["positions_ok"] is True

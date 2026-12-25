"""اختبار T31 — صفحة ثنائية اللغة: استخراج pypdf يُظهر العربية والإنجليزية سليمة."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import render_bilingual_sample as t31


@pytest.fixture(scope="module")
def report() -> dict:
    pdf = t31.render()
    assert pdf.is_file() and pdf.stat().st_size > 0
    return t31.verify(pdf)


def test_t31_pdf_rendered(report: dict) -> None:
    assert report["pages"] >= 1


def test_t31_pypdf_extracts_arabic_and_english(report: dict) -> None:
    assert report["ok"], f"T31 failed: {report['checks']} | {report['text_sample']!r}"

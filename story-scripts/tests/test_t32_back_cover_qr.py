"""T32 — اختبار QR الغلاف الخلفي: فك الترميز من PDF ومطابقة الوجهة بلا بيانات طفل."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import qr_back_cover as t32  # noqa: E402

SB = ROOT / "stories" / "salim_sweets" / "storyboard.json"
PDF = ROOT / "output" / "salim_sweets_qr.pdf"


@pytest.fixture(scope="module")
def report() -> dict:
    info = t32.render_back_cover_pdf(SB, PDF)
    assert PDF.is_file() and PDF.stat().st_size > 0
    return t32.verify_back_cover(PDF, info["storyboard"], info["url"], info["qr_png"])


def test_t32_qr_decodes_to_expected_url(report: dict) -> None:
    assert report["ok"], f"T32 failed: {report['checks']} | decoded={report['decoded']!r}"
    assert report["decoded"] == report["url"]


def test_t32_qr_has_no_child_data(report: dict) -> None:
    assert report["leaks"] == []
    assert report["checks"]["no_child_data_in_url"] is True


def test_t32_back_cover_is_last_page(report: dict) -> None:
    assert report["pages"] == 9

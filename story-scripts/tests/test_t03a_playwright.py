"""T03a — اختبار Playwright + Chrome وتصدير صفحة عربية سليمة."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.render_arabic_sample import (  # noqa: E402
    SAMPLE_HTML,
    arabic_word_matches,
    normalize_pdf_text,
    render,
)


def test_playwright_importable():
    import playwright  # noqa: F401


def _verify_arabic_pdf_roundtrip(out_dir: Path) -> None:
    import pymupdf

    html_path = out_dir / "sample.html"
    pdf_path = out_dir / "sample.pdf"
    html_path.write_text(SAMPLE_HTML, encoding="utf-8")
    render(html_path, pdf_path)

    assert pdf_path.exists() and pdf_path.stat().st_size > 5000

    doc = pymupdf.open(str(pdf_path))
    assert doc.page_count == 1
    flat = normalize_pdf_text("".join(page.get_text() for page in doc))
    doc.close()

    for word in ("سليم", "الحلويات", "الاعتدال", "بسعادة"):
        assert arabic_word_matches(word, flat), f"كلمة مفقودة من الـ PDF: {word}"
    assert "Sample" in flat and "12345" in flat


def test_arabic_pdf_roundtrip(tmp_path):
    _verify_arabic_pdf_roundtrip(tmp_path)


def test_bidi_helpers_available():
    import arabic_reshaper
    from bidi.algorithm import get_display

    shaped = arabic_reshaper.reshape("سليم والحلويات")
    assert get_display(shaped)


if __name__ == "__main__":
    test_playwright_importable()
    test_bidi_helpers_available()
    with tempfile.TemporaryDirectory() as td:
        _verify_arabic_pdf_roundtrip(Path(td))
    print("T03a tests passed")

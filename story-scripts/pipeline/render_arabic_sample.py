"""T03a — تصدير صفحة عربية تجريبية إلى PDF عبر Playwright + Chrome المثبت."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "experiments"

SAMPLE_HTML = """<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<title>T03a Arabic sample</title>
<style>
  @page { size: A4; margin: 18mm; }
  body { font-family: "Dubai", "Tahoma", "Arial", sans-serif; direction: rtl; line-height: 1.9; color: #1f2937; }
  .card { border: 2px solid #0f766e; border-radius: 14px; padding: 10mm; }
  h1 { color: #0f766e; font-size: 26pt; margin: 0 0 6mm 0; }
  p { font-size: 14pt; margin: 0 0 4mm 0; }
  .en { direction: ltr; text-align: left; }
</style>
</head>
<body>
  <div class="card">
    <h1>سليم والحلويات</h1>
    <p>ذات يوم جمع سليم كل الحلويات في سلته، ثم أكل منها كثيراً فشعر بألم في بطنه.</p>
    <p>تعلّم سليم أن الاعتدال في الأكل يحفظ صحته ويجعله يلعب بسعادة.</p>
    <p class="en" lang="en">Sample English line - bilingual check 12345.</p>
  </div>
</body>
</html>
"""


def render(html_path: Path, pdf_path: Path) -> Path:
    """يحوّل HTML إلى PDF باستخدام Chrome المثبت على الجهاز (channel=chrome)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until="load")
        page.evaluate("() => document.fonts.ready")
        page.pdf(path=str(pdf_path), format="A4", print_background=True, prefer_css_page_size=True)
        browser.close()
    return pdf_path


def normalize_pdf_text(text: str) -> str:
    """يزيل المسافات فقط من النص المستخرج دون حذف أي أحرف أصلية."""
    return "".join(text.split())


def arabic_word_matches(word: str, extracted_flat: str) -> bool:
    """يطابق الكلمة العربية، مع السماح فقط بتحول ربطة «لا» إلى «ل» في طبقة ToUnicode."""
    if word in extracted_flat:
        return True
    if "لا" in word:
        return word.replace("لا", "ل") in extracted_flat
    return False


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    html_path = OUT / "t03a_arabic_sample.html"
    pdf_path = OUT / "t03a_arabic_sample.pdf"
    html_path.write_text(SAMPLE_HTML, encoding="utf-8")
    render(html_path, pdf_path)

    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    text = "".join(page.get_text() for page in doc)
    pages = doc.page_count
    doc.close()

    # ملاحظة: Chromium يربط تشكيل «لا» فقط برمز ToUnicode يقرأ كـ «ل»؛ المطابقة تسمح بذلك استثنائياً بلا حذف عام للألف.
    wanted = ["سليم", "الحلويات", "الاعتدال", "بسعادة"]
    flat = normalize_pdf_text(text)
    checks = {w: arabic_word_matches(w, flat) for w in wanted}
    result = {
        "pdf": str(pdf_path),
        "bytes": pdf_path.stat().st_size,
        "pages": pages,
        "arabic_checks": checks,
        "english_ok": "Sample" in text and "12345" in text,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ok = pages == 1 and all(checks.values()) and result["english_ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

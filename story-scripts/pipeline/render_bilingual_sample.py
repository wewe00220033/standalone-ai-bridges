"""T31 — صفحة تجريبية ثنائية اللغة (ar+en) بنفس قالب البطاقة.

المحرك: PyMuPDF Story + خط Tahoma من C:/Windows/Fonts (خريطة ToUnicode نظيفة،
بعكس Amiri الذي ينتج رموزاً رياضية U+1EE00+ تُهشّم استخراج pypdf).

ملاحظة جوهرية عن الاستخراج: نص Story العربي المُشكَّل يخرج من pypdf بترتيب
منطقي صحيح للكلمات، لكن حروف كل كلمة معكوسة، والحروف بصور عرض presentation
forms. لذلك التصحيح الصحيح = عكس حروف كل كلمة على حدة دون لمس ترتيب كلمات
السطر، ثم NFKC. NFKC قبل العكس يفكك وصلات لام-ألف (ﻷ/ﻻ) فيتبادل حرفاها خطأً —
لذا العكس أولاً ثم NFKC أخيراً. عكس ترتيب الكلمات (أو bidi.get_display على
النص المرئي) يقلب السطر الصحيح فيفسده.
القيد المعروف: الأسطر المختلطة عربي/إنجليزي في سطر واحد غير مدعومة؛
القالب يفصل الفقرات العربية عن الإنجليزية فلا تختلط في سطر واحد.
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "experiments"
WINDOWS_FONTS = Path(r"C:\Windows\Fonts")
FONT_FILE = "tahoma.ttf"
PDF_PATH = OUT / "t31_bilingual_sample.pdf"
HTML_PATH = OUT / "t31_bilingual_sample.html"
TXT_PATH = OUT / "t31_bilingual_extracted.txt"

AR_TITLE = "سليم والحلويات"
AR_LINE_1 = "ذات يوم جمع سليم كل الحلويات في سلته، ثم أكل منها كثيراً فشعر بألم في بطنه."
AR_LINE_2 = "تعلّم سليم أن الاعتدال في الأكل يحفظ صحته ويجعله يلعب بسعادة."
EN_LINE = "Sample English line - bilingual check 12345."
DASHES = "\u00ad\u2010\u2011\u2012\u2013\u2014\u2015\u2212"

HTML_DOC = f"""<!doctype html>
<html lang="ar" dir="rtl">
<head><meta charset="utf-8"><title>T31 bilingual sample</title></head>
<body>
  <div class="card">
    <h1>{AR_TITLE}</h1>
    <p>{AR_LINE_1}</p>
    <p>{AR_LINE_2}</p>
    <p class="en" lang="en" dir="ltr">{EN_LINE}</p>
  </div>
</body>
</html>
"""

USER_CSS = """
@font-face { font-family: StoryArabic; src: url(tahoma.ttf); }
body { font-family: StoryArabic, sans-serif; line-height: 1.9; color: #1f2937; }
.card { border: 2px solid #0f766e; border-radius: 14px; padding: 10mm; }
h1 { color: #0f766e; font-size: 26pt; margin: 0 0 6mm 0; }
p { font-size: 14pt; margin: 0 0 4mm 0; text-align: right; }
.en { text-align: left; }
"""


def render(pdf_path: Path = PDF_PATH) -> Path:
    """يرسم الصفحة الثنائية عبر PyMuPDF Story ويعيد مسار الـ PDF."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(HTML_DOC, encoding="utf-8")
    archive = pymupdf.Archive(str(WINDOWS_FONTS))
    story = pymupdf.Story(html=HTML_DOC, user_css=USER_CSS, archive=archive)
    writer = pymupdf.DocumentWriter(str(pdf_path))
    mediabox = pymupdf.paper_rect("a4")
    margin = 18 * 72 / 25.4  # 18mm بنفس هامش قالب T03a
    where = pymupdf.Rect(margin, margin, mediabox.width - margin, mediabox.height - margin)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _filled = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return pdf_path


def _is_arabic_char(ch: str) -> bool:
    return (
        "\u0600" <= ch <= "\u06ff"
        or "\u0750" <= ch <= "\u077f"
        or "\u08a0" <= ch <= "\u08ff"
        or "\ufb50" <= ch <= "\ufeff"
    )


_MIRROR = str.maketrans("()[]{}«»", ")(][}{»«")


def _fix_token(token: str) -> str:
    """يعكس حروف الكلمة العربية (بصري -> منطقي) ثم NFKC لتوحيد الصور."""
    if not any(_is_arabic_char(ch) for ch in token):
        return token
    return unicodedata.normalize("NFKC", token[::-1].translate(_MIRROR))


def _fix_line(line: str) -> str:
    """يصحح سطراً مستخرجاً: الكلمات بترتيبها المنطقي الصحيح لكن حروف كل
    كلمة معكوسة، فيعكس حروف كل كلمة على حدة دون قلب ترتيب الكلمات.
    الأسطر اللاتينية الخالصة تبقى كما هي."""
    if not any(_is_arabic_char(ch) for ch in line):
        return line
    return " ".join(_fix_token(tok) for tok in line.split())


def normalize_extracted(raw: str) -> str:
    """يحوّل استخراج pypdf البصري إلى عربي قياسي بترتيب منطقي،
    مع توحيد الشرطات والحفاظ على المقاطع الإنجليزية كما هي."""
    fixed_lines = []
    for line in raw.splitlines():
        fixed = _fix_line(line)
        for dash in DASHES:
            fixed = fixed.replace(dash, "-")
        fixed_lines.append(fixed)
    return "\n".join(fixed_lines)


def verify(pdf_path: Path = PDF_PATH) -> dict:
    """يفحص استخراج pypdf: عربية قياسية + إنجليزية + بلا تهشيم."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    raw = "\n".join((page.extract_text() or "") for page in reader.pages)
    normalized = normalize_extracted(raw)
    flat = " ".join(normalized.split())
    TXT_PATH.write_text(
        "=== RAW pypdf ===\n" + raw + "\n\n=== NORMALIZED (line word-order + per-word reverse + NFKC) ===\n" + normalized + "\n",
        encoding="utf-8",
    )
    checks = {
        "arabic_title": AR_TITLE in flat,
        "arabic_line_1": "ذات يوم جمع سليم" in flat,
        "arabic_line_2": "سليم أن الاعتدال في الأكل" in flat,
        "english_line": EN_LINE in flat,
        "arabic_present_in_raw": sum(1 for ch in raw if _is_arabic_char(ch)) >= 20,
        "no_mojibake": not any("\U0001ee00" <= ch <= "\U0001eeff" or ch == "\ufffd" for ch in raw),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "pages": len(reader.pages),
        "pdf": str(pdf_path),
        "text_sample": flat[:400],
    }


if __name__ == "__main__":
    pdf = render()
    report = verify(pdf)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if report["ok"] else 1)

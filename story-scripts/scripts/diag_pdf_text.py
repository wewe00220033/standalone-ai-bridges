# -*- coding: utf-8 -*-
"""تشخيص دقيق للنص العربي المستخرج من PDF عبر pypdf — T31."""
import sys
import unicodedata

from pypdf import PdfReader

sys.stdout.reconfigure(encoding="utf-8")


def report(txt: str) -> None:
    pres = sum("\uFE70" <= ch <= "\uFEFF" for ch in txt)
    std = sum("\u0620" <= ch <= "\u064A" for ch in txt)
    sample = "".join(ch for ch in txt if "\u0600" <= ch <= "\u06FF")[:60]
    print("  presentation_forms:", pres, "| standard_arabic:", std)
    print("  raw_arabic_chars:", sample)
    rev = sample[::-1]
    print("  reversed_chars  :", rev)
    try:
        from bidi.algorithm import get_display  # type: ignore

        print("  bidi_visual     :", get_display(sample))
    except Exception as e:  # noqa: BLE001
        print("  bidi            : MISSING (", type(e).__name__, ")")
    try:
        import arabic_reshaper  # type: ignore

        print("  reshaper        : OK")
    except Exception as e:  # noqa: BLE001
        print("  reshaper        : MISSING (", type(e).__name__, ")")


for f in sys.argv[1:]:
    r = PdfReader(f)
    for i, p in enumerate(r.pages):
        t = p.extract_text() or ""
        print(f"== {f} | page {i + 1}")
        report(t)

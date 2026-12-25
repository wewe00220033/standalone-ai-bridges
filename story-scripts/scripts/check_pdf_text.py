# -*- coding: utf-8 -*-
"""فحص استخراج نص PDF عبر pypdf — دعم T31 (ثنائي اللغة ar+en)."""
import glob
import sys

from pypdf import PdfReader

sys.stdout.reconfigure(encoding="utf-8")

targets = sys.argv[1:] or sorted(glob.glob("output/**/*.pdf", recursive=True))

for f in targets:
    r = PdfReader(f)
    print("=" * 60)
    print(f, "| pages:", len(r.pages))
    for i, p in enumerate(r.pages):
        t = (p.extract_text() or "").strip()
        has_ar = any("\u0600" <= ch <= "\u06FF" for ch in t)
        has_en = any("a" <= ch.lower() <= "z" for ch in t)
        print(f"--- page {i + 1} | chars={len(t)} | arabic={has_ar} | english={has_en}")
        print(t[:500])

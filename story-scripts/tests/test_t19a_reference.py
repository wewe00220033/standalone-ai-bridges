# -*- coding: utf-8 -*-
"""اختبارات T19a — توفر مراجع تجريبية غير حساسة لكل طفل.

تتحقق من:
1. وجود ملف placeholder لكل طفل (سليم/كارما/كنده).
2. أن الملف صورة PNG صالحة يمكن فتحها.
3. أن المسارات المسجلة في ملفات input.json تشير إلى ملفات موجودة فعلاً.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "assets" / "reference"

EXPECTED_PLACEHOLDERS = [
    "salim_demo_ref.png",
    "karma_demo_ref.png",
    "kinda_demo_ref.png",
]

STORY_INPUTS = [
    ROOT / "stories" / "salim_sweets" / "input.json",
    ROOT / "stories" / "salim_honesty" / "input.json",
    ROOT / "stories" / "karma_religious" / "input.json",
    ROOT / "stories" / "kinda_manners" / "input.json",
]


@pytest.mark.parametrize("fname", EXPECTED_PLACEHOLDERS)
def test_placeholder_exists_and_is_valid_png(fname):
    """كل placeholder موجود وهو صورة PNG صالحة بأبعاد معقولة."""
    path = REF_DIR / fname
    assert path.is_file(), f"المرجع التجريبي غير موجود: {path}"
    assert path.stat().st_size > 1000, "الملف صغير جداً ليكون صورة صالحة"
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        assert img.format == "PNG"
        w, h = img.size
        assert 256 <= w <= 2048 and 256 <= h <= 2048


def test_reference_readme_documents_placeholders():
    """ملف README يشرح طبيعة المراجع المؤقتة وقاعدة الاستبدال."""
    readme = REF_DIR / "README.md"
    assert readme.is_file(), "README.md غير موجود في assets/reference"
    text = readme.read_text(encoding="utf-8")
    assert "T19a" in text
    assert "placeholder" in text.lower() or "مؤقت" in text
    assert "T19" in text  # شرط موافقة ولي الأمر قبل الصور الحقيقية


@pytest.mark.parametrize("input_file", STORY_INPUTS)
def test_input_reference_images_resolve(input_file):
    """كل مسار reference_images في input.json يشير إلى ملف موجود على القرص."""
    data = json.loads(input_file.read_text(encoding="utf-8"))
    refs = data.get("child_profile", {}).get("reference_images", [])
    assert refs, f"{input_file.name} لا يحتوي reference_images (D06 إلزامي)"
    for ref in refs:
        ref_path = (ROOT / ref).resolve()
        assert ref_path.is_file(), f"المسار {ref} غير موجود على القرص (مطلوب في {input_file.name})"


def test_placeholders_are_synthetic_not_photos():
    """المراجع التجريبية صغيرة الحجم (رسوم رمزية) وليست صوراً فوتوغرافية حقيقية."""
    for fname in EXPECTED_PLACEHOLDERS:
        size = (REF_DIR / fname).stat().st_size
        # رسم رمزي 512x512 بألوان مسطحة يكون عادة < 100KB؛ الصور الحقيقية أكبر بكثير
        assert size < 200_000, f"{fname} كبير بشكل مريب ({size} bytes) — تأكد أنه placeholder وليس صورة حقيقية"

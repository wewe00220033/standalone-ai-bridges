"""اختبار T42 — آلية retry عند فشل مشهد.

معيار النجاح: اختبار فشل مصطنع يمر بالآلية (فشل متعمّد ثم نجاح عبر
برومبت معدّل، وفشل دائم يتوقف عند ``retry_count == 3`` مع ``error_log`` كامل).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.retry_scene import (  # noqa: E402
    MAX_RETRIES,
    modify_prompt,
    retry_scene,
    retry_storyboard,
)


class FlakyGenerator:
    """مولّد مصطنع: يفشل أول ``fail_times`` محاولة ثم ينجح."""

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if len(self.calls) <= self.fail_times:
            raise RuntimeError(f"synthetic failure #{len(self.calls)}")
        return f"asset-for:{prompt[:20]}"


def _scene() -> dict:
    return {
        "id": "scene-x",
        "image_prompt": "سليم يأكل الحلويات في المطبخ",
        "generation_status": "pending",
    }


def test_t42_synthetic_failure_then_success() -> None:
    """فشل مصطنع مرتين ثم نجاح — الآلية تسترجع المشهد."""
    scene = _scene()
    gen = FlakyGenerator(fail_times=2)
    retry_scene(scene, gen)
    assert scene["generation_status"] == "ok"
    assert scene["retry_count"] == 2  # فشلتان قبل النجاح
    assert len(scene["error_log"]) == 2
    assert len(gen.calls) == 3
    assert scene["generated_asset"].startswith("asset-for:")


def test_t42_retry_count_capped_at_3() -> None:
    """فشل دائم: يتوقف عند retry_count == 3 مع error_log موثّق."""
    scene = _scene()
    gen = FlakyGenerator(fail_times=99)
    retry_scene(scene, gen)
    assert scene["generation_status"] == "failed"
    assert scene["retry_count"] == 3
    assert scene["retry_count"] <= MAX_RETRIES
    assert len(gen.calls) == 3  # لا محاولات إضافية فوق السقف
    assert len(scene["error_log"]) == 3
    for i, entry in enumerate(scene["error_log"], start=1):
        assert entry["attempt"] == i
        assert "synthetic failure" in entry["error"]
        assert entry["prompt_used"]
        assert entry["at"].endswith("Z")


def test_t42_prompt_is_modified_on_retry() -> None:
    """إعادة التوليد تستخدم برومبت معدّل (تبسيط متدرج) وليس الأصلي."""
    original = "سليم يأكل الحلويات"
    assert modify_prompt(original, 1) == original
    modified2 = modify_prompt(original, 2)
    modified3 = modify_prompt(original, 3)
    assert modified2 != original and "simplify" in modified2
    assert modified3 != modified2 and "simple children's book illustration" in modified3


def test_t42_ok_scene_not_retried() -> None:
    """مشهد ناجح مسبقاً لا تُعاد محاولته إطلاقاً."""
    scene = _scene()
    scene["generation_status"] = "ok"
    gen = FlakyGenerator(fail_times=0)
    retry_scene(scene, gen)
    assert gen.calls == []
    assert scene["retry_count"] == 0
    assert scene["error_log"] == []


def test_t42_retry_storyboard_end_to_end(tmp_path) -> None:
    """تطبيق الآلية على storyboard كامل: استرجاع الفاشل وحفظ الملف."""
    sb = {
        "scenes": [
            {"id": "s1", "image_prompt": "p1", "generation_status": "ok", "generated_asset": "a1"},
            {"id": "s2", "image_prompt": "p2", "generation_status": "failed"},
            {"id": "s3", "image_prompt": "p3", "generation_status": "failed"},
        ]
    }
    path = tmp_path / "storyboard.json"
    path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    gen = FlakyGenerator(fail_times=1)  # أول محاولة فاشلة إجمالاً ثم نجاح دائم
    summary = retry_storyboard(path, gen)

    assert summary["scenes_total"] == 3
    assert summary["skipped_ok"] == 1
    assert summary["recovered"] == 2
    assert summary["still_failed"] == 0

    saved = json.loads(path.read_text(encoding="utf-8"))
    s2, s3 = saved["scenes"][1], saved["scenes"][2]
    assert s2["generation_status"] == "ok" and s2["retry_count"] == 1
    assert len(s2["error_log"]) == 1
    assert s3["generation_status"] == "ok" and s3["retry_count"] == 0
    assert saved["scenes"][0]["generated_asset"] == "a1"  # الناجح لم يُمَس

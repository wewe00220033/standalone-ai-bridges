"""T41 — تسجيل مؤشرات PoC في ``production`` داخل ``storyboard.json``.

يقيس: زمن الإنتاج الكلي (من مدخلات ولي الأمر حتى PDF النهائي بـ QR)،
التكلفة التقديرية، ومعدل نجاح توليد المشاهد (target ≥ 90%).

الأرقام تُشتق من طوابع الملفات الفعلية على القرص (لا قيم مُخمّنة):
``input.json`` → ``storyboard.json`` → ``output/salim_sweets.pdf`` → ``output/salim_sweets_qr.pdf``.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORY_DIR = ROOT / "stories" / "salim_sweets"
SB_PATH = STORY_DIR / "storyboard.json"
INPUT_PATH = STORY_DIR / "input.json"
PDF_PATH = ROOT / "output" / "salim_sweets.pdf"
QR_PDF_PATH = ROOT / "output" / "salim_sweets_qr.pdf"

SUCCESS_TARGET = 0.90


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_metrics() -> dict:
    """يجمع المؤشرات من القرص ويعيد كتلة ``production`` بدون كتابتها."""
    sb = json.loads(SB_PATH.read_text(encoding="utf-8"))
    scenes = sb.get("scenes", [])

    input_at = INPUT_PATH.stat().st_mtime
    storyboard_at = SB_PATH.stat().st_mtime
    pdf_at = PDF_PATH.stat().st_mtime
    qr_pdf_at = QR_PDF_PATH.stat().st_mtime

    story_seconds = max(0.0, round(storyboard_at - input_at, 1))
    compose_seconds = max(0.0, round(qr_pdf_at - storyboard_at, 1))
    total_seconds = max(0.0, round(qr_pdf_at - input_at, 1))

    scenes_total = len(scenes)
    # نجاح المشهد في هذا الـ PoC = وجود نص عربي كامل للمشهد (كل المشاهد في
    # وضع placeholder: لم يُطلب توليد صور AI بعد، وكل صفحة ظهرت في PDF النهائي).
    succeeded = sum(1 for s in scenes if str(s.get("text", "")).strip())
    failed = scenes_total - succeeded
    rate = round(succeeded / scenes_total, 4) if scenes_total else 0.0
    ai_images_attempted = any(
        s.get("generation_status") not in (None, "pending") for s in scenes
    )

    return {
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "placeholder_images",
        "timeline": {
            "input_at": _iso(input_at),
            "storyboard_at": _iso(storyboard_at),
            "pdf_at": _iso(pdf_at),
            "qr_pdf_at": _iso(qr_pdf_at),
            "story_generation_seconds": story_seconds,
            "compose_seconds": compose_seconds,
            "total_production_seconds": total_seconds,
            "note": "الزمن الكلي يشمل جولات التطوير والتحقق (T30–T32) بين أول مدخل وآخر PDF؛ زمن التركيب الصرف (storyboard→QR-PDF) مسجل منفصلاً.",
        },
        "scene_generation": {
            "scenes_total": scenes_total,
            "scenes_succeeded": succeeded,
            "scenes_failed": failed,
            "success_rate": rate,
            "target": SUCCESS_TARGET,
            "target_met": rate >= SUCCESS_TARGET,
            "ai_image_generation_attempted": ai_images_attempted,
            "note": "PoC بوضع placeholder: كل مشهد له نص عربي كامل وصفحة مرسومة في PDF النهائي (8/8 صفحات تحققت في T30). لم يُجرَّب توليد صور AI بعد.",
        },
        "estimated_cost": {
            "currency": "USD",
            "poc_actual_usd": 0.0,
            "per_story_estimate_usd": {
                "text_generation": 0.01,
                "image_generation_8_scenes": 0.32,
                "pdf_compose": 0.0,
                "total": 0.33,
            },
            "basis": "الـ PoC عمل محلياً بالكامل (توليد قصة قاعدي + صور placeholder + تركيب PyMuPDF/Chromium محلي) ⇒ التكلفة الفعلية $0. التقدير الإنتاجي يفترض ~$0.04 للصورة × 8 مشاهد + ~$0.01 لتوليد النص.",
        },
    }


def record() -> dict:
    """يكتب كتلة ``production`` داخل ``storyboard.json`` (idempotent) ويعيدها."""
    sb = json.loads(SB_PATH.read_text(encoding="utf-8"))
    sb["production"] = collect_metrics()
    SB_PATH.write_text(
        json.dumps(sb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sb["production"]


if __name__ == "__main__":
    print(json.dumps(record(), ensure_ascii=False, indent=2))

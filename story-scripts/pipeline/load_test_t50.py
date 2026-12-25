#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T50 — اختبار حمل تدريجي: 10 ثم 100 قصة دفعياً عبر نفس الـ pipeline.

يولّد مدخلات اصطناعية (بلا أي بيانات شخصية حقيقية) موزعة على المواضيع
المدعومة (BLUEPRINTS 1..5)، ثم يشغّل نفس مراحل الإنتاج الحقيقية لكل قصة:
    generate_story  →  compose_pdf  →  qr_back_cover
ويسجّل الزمن (بالمللي ثانية) والتكلفة التقديرية لكل قصة ولكل طور، ويكتب:
  - output/experiments/t50_load_inputs/lt50_XXXX/input.json + storyboard.json
  - output/experiments/t50_load_report.json  (ملخص شامل + تفاصيل كل قصة)
  - output/experiments/t50_load_report.csv   (صف لكل قصة)

حتمي (deterministic): البذرة ثابتة، وأسماء/قيم اصطناعية من قوائم مغلقة.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import compose_pdf, generate_story, qr_back_cover  # noqa: E402

EXPERIMENTS = ROOT / "output" / "experiments"
INPUTS_DIR = EXPERIMENTS / "t50_load_inputs"
REPORT_JSON = EXPERIMENTS / "t50_load_report.json"
REPORT_CSV = EXPERIMENTS / "t50_load_report.csv"

# أساس التكلفة التقديرية لكل قصة (من T41 — placeholder mode: توليد محلي ⇒ $0 فعلي،
# والتقدير الإنتاجي $0.33/قصة = $0.01 نص + $0.32 صور 8 مشاهد + $0 تركيب).
EST_COST_PER_STORY_USD = {
    "text_generation": 0.01,
    "image_generation_8_scenes": 0.32,
    "pdf_compose": 0.0,
}
EST_COST_TOTAL_PER_STORY = round(sum(EST_COST_PER_STORY_USD.values()), 4)

# قوائم مغلقة اصطناعية (بلا بيانات شخصية — أسماء شائعة مجردة + اهتمامات عامة).
SYNTH_NAMES = ["سليم", "كارما", "كنده", "عمر", "لينا", "يوسف", "مريم", "آدم", "سارة", "زين"]
SYNTH_AGES = ["3-5", "6-8", "9-12"]
SYNTH_INTERESTS = ["الرسم", "اللعب بالكرة", "القراءة", "السباحة", "البناء بالمكعبات"]
SYNTH_LIKES = ["الحلويات", "الشوكولاتة", "البسكويت", "الفواكه", "العصير"]
SYNTH_DISLIKES = ["الخضروات", "النوم مبكراً", "الضجيج"]
SYNTH_CHARACTERS = ["الأرنب الصغير", "القطة الظريفة", "الفيل الودود", "العصفور المغرد"]
TOPIC_LESSONS = {
    1: "الاعتدال في تناول الحلويات يحافظ على صحة الجسم وطاقة اللعب",
    2: "الصدق يريح القلب ويبني ثقة الأهل والأصدقاء",
    3: "شكر الله على النعم والمحافظة على العادات الجميلة",
    4: "الكلام الطيب والأدب مع الآخرين يجعل الجميع سعداء",
    5: "تعلّم جدول الضرب باللعب والتحدي خطوة خطوة",
}
# skill_type مقيّد بـ enum في schemas/story_storyboard.schema.json:
# ['behavioral', 'academic', 'moral', 'religious', 'health']
SKILL_TYPES = {1: "health", 2: "moral", 3: "religious", 4: "behavioral", 5: "academic"}
TOPICS = sorted(TOPIC_LESSONS)  # 1..5


def synth_input(index: int) -> dict:
    """يبني input.json اصطناعياً صالحاً حتمياً للقصة رقم ``index`` (1-based)."""
    topic = TOPICS[(index - 1) % len(TOPICS)]
    name = SYNTH_NAMES[(index - 1) % len(SYNTH_NAMES)]
    i1 = SYNTH_INTERESTS[index % len(SYNTH_INTERESTS)]
    i2 = SYNTH_INTERESTS[(index + 1) % len(SYNTH_INTERESTS)]
    l1 = SYNTH_LIKES[index % len(SYNTH_LIKES)]
    l2 = SYNTH_LIKES[(index + 2) % len(SYNTH_LIKES)]
    return {
        "input_version": "1.0",
        "data_policy": "بيانات اصطناعية بالكامل لاختبار حمل T50 — لا بيانات شخصية حقيقية",
        "story_meta": {
            "story_id": f"lt50_{index:04d}",
            "title": f"{name} — قصة اختبار الحمل {index}",
            "language": "ar",
            "topic_id": topic,
            "target_pages": 8,
            "version": "1.0",
        },
        "child_profile": {
            "child_name": name,
            "age_group": SYNTH_AGES[index % len(SYNTH_AGES)],
            "interests": [i1, i2],
            "likes": [l1, l2],
            "dislikes": SYNTH_DISLIKES[:2],
            "favorite_character": SYNTH_CHARACTERS[index % len(SYNTH_CHARACTERS)],
            "reference_images": ["assets/reference/salim_demo_ref.png"],
        },
        "educational_objective": {
            "lesson": TOPIC_LESSONS[topic],
            "skill_type": SKILL_TYPES[topic],
            "success_criteria": "يذكر الطفل الفكرة الأساسية دون تلقين أو تخويف",
        },
        "input_constraints": {
            "max_chars_per_page": 180,
            "forbidden_tones": ["تخويف", "عقاب", "سخرية", "تلقين مباشر"],
            "tone": "لطيف، بسيط، مناسب للفئة العمرية",
            "contains_pii": False,
        },
    }


def write_inputs(count: int) -> list[Path]:
    """يكتب ``count`` ملف input.json اصطناعي ويعيد مساراتها."""
    paths = []
    for index in range(1, count + 1):
        story_dir = INPUTS_DIR / f"lt50_{index:04d}"
        story_dir.mkdir(parents=True, exist_ok=True)
        path = story_dir / "input.json"
        path.write_text(
            json.dumps(synth_input(index), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 1)


def run_one(input_path: Path) -> dict:
    """يشغّل نفس الـ pipeline الحقيقية لقصة واحدة ويقيس زمن كل مرحلة."""
    story_dir = input_path.parent
    row = {
        "story_id": story_dir.name,
        "input": str(input_path.relative_to(ROOT)),
        "ok": False,
        "error": "",
    }
    t0 = time.perf_counter()
    try:
        sb_path = generate_story.generate(input_path)
        t1 = time.perf_counter()

        storyboard = json.loads(sb_path.read_text(encoding="utf-8"))
        html_text = compose_pdf.build_html(storyboard, story_dir)
        pdf_path = story_dir / f"{story_dir.name}.pdf"
        compose_pdf.render_pdf(html_text, pdf_path)
        t2 = time.perf_counter()

        out_pdf = story_dir / f"{story_dir.name}_qr.pdf"
        qr_back_cover.render_back_cover_pdf(sb_path, out_pdf)
        t3 = time.perf_counter()

        row.update({
            "ok": True,
            "storyboard": str(sb_path.relative_to(ROOT)),
            "pdf": str(pdf_path.relative_to(ROOT)),
            "qr_pdf": str(out_pdf.relative_to(ROOT)),
            "pages": len(storyboard.get("scenes", [])),
            "ms_generate": _ms(t1 - t0),
            "ms_compose": _ms(t2 - t1),
            "ms_qr": _ms(t3 - t2),
            "ms_total": _ms(t3 - t0),
            "est_cost_usd": EST_COST_TOTAL_PER_STORY,
        })
    except Exception as exc:  # noqa: BLE001 — نسجّل الخطأ ونكمل الدفعة
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["ms_total"] = _ms(time.perf_counter() - t0)
        row["est_cost_usd"] = 0.0
    return row


def _phase_stats(rows: list[dict]) -> dict:
    ok_rows = [r for r in rows if r["ok"]]
    totals = [r["ms_total"] for r in ok_rows]
    return {
        "stories_attempted": len(rows),
        "stories_succeeded": len(ok_rows),
        "stories_failed": len(rows) - len(ok_rows),
        "success_rate": round(len(ok_rows) / len(rows), 4) if rows else 0.0,
        "ms_total_min": min(totals) if totals else 0.0,
        "ms_total_avg": round(statistics.fmean(totals), 1) if totals else 0.0,
        "ms_total_median": round(statistics.median(totals), 1) if totals else 0.0,
        "ms_total_max": max(totals) if totals else 0.0,
        "ms_stage_avg": {
            "generate": round(statistics.fmean(r["ms_generate"] for r in ok_rows), 1) if ok_rows else 0.0,
            "compose": round(statistics.fmean(r["ms_compose"] for r in ok_rows), 1) if ok_rows else 0.0,
            "qr": round(statistics.fmean(r["ms_qr"] for r in ok_rows), 1) if ok_rows else 0.0,
        },
        "est_cost_total_usd": round(len(ok_rows) * EST_COST_TOTAL_PER_STORY, 4),
    }


def run_phase(count: int) -> dict:
    """يشغّل طوراً واحداً بعدد ``count`` قصة دفعياً ويعيد إحصاءاته + الصفوف."""
    inputs = write_inputs(count)
    rows = [run_one(p) for p in inputs]
    return {"count": count, "stats": _phase_stats(rows), "rows": rows}


def run(counts: tuple[int, ...] = (10, 100)) -> dict:
    """يشغّل الاختبار التدريجي كاملاً ويكتب تقريري JSON وCSV."""
    started = time.perf_counter()
    phases = [run_phase(c) for c in counts]
    report = {
        "task": "T50",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pipeline": ["generate_story", "compose_pdf", "qr_back_cover"],
        "mode": "placeholder_images",
        "phases": {str(p["count"]): p["stats"] for p in phases},
        "est_cost_per_story_usd": EST_COST_PER_STORY_USD | {"total": EST_COST_TOTAL_PER_STORY},
        "grand": {
            "stories_attempted": sum(p["stats"]["stories_attempted"] for p in phases),
            "stories_succeeded": sum(p["stats"]["stories_succeeded"] for p in phases),
            "wall_seconds": round(time.perf_counter() - started, 1),
            "est_cost_total_usd": round(
                sum(p["stats"]["stories_succeeded"] for p in phases) * EST_COST_TOTAL_PER_STORY, 4
            ),
        },
        "rows": [r for p in phases for r in p["rows"]],
    }
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fieldnames = [
        "story_id", "ok", "pages", "ms_generate", "ms_compose", "ms_qr",
        "ms_total", "est_cost_usd", "error",
    ]
    with REPORT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in report["rows"]:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T50 — gradual load test 10 → 100 stories")
    parser.add_argument(
        "--counts",
        default="10,100",
        help="أطوار العدد مفصولة بفواصل (الافتراضي: 10,100)",
    )
    args = parser.parse_args(argv)
    counts = tuple(int(c) for c in args.counts.split(",") if c.strip())
    report = run(counts)
    summary = {k: v for k, v in report.items() if k != "rows"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["grand"]["stories_succeeded"] == report["grand"]["stories_attempted"] else 1


if __name__ == "__main__":
    sys.exit(main())

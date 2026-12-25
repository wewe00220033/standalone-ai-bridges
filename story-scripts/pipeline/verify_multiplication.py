"""T40b — التحقق الآلي من صحة جميع مسائل الضرب في قصة سليم وعدم وجود تناقضات.

يقرأ stories/salim_multiplication/storyboard.json ويستخرج كل تعبيرات الضرب
بصيغة «a × b = c» (بأرقام غربية أو عربية-هندية)، ثم يتحقق من:
1) كل نتيجة مذكورة تساوي حاصل الضرب الحقيقي.
2) لا يوجد زوج عوامل واحد بنتيجتين مختلفتين (تناقض داخل القصة).
3) وجود عدد كافٍ من المسائل وتغطية جدولي 5 و10 (موضوع القصة).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORYBOARD = ROOT / "stories" / "salim_multiplication" / "storyboard.json"
REPORT_PATH = ROOT / "output" / "experiments" / "t40b_multiplication_report.json"

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
EXPR_RE = re.compile(r"(\d{1,3})\s*[×xX*]\s*(\d{1,3})\s*=\s*(\d{1,5})")
STORY_TABLES = (5, 10)
MIN_PROBLEMS = 3


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(ARABIC_DIGITS)


def _iter_strings(node, path: str = "$"):
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _iter_strings(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _iter_strings(value, f"{path}[{index}]")


def extract_problems(data) -> list[dict]:
    problems: list[dict] = []
    for path, text in _iter_strings(data):
        normalized = _normalize(text)
        for match in EXPR_RE.finditer(normalized):
            a = int(match.group(1))
            b = int(match.group(2))
            stated = int(match.group(3))
            problems.append(
                {
                    "path": path,
                    "expression": match.group(0).strip(),
                    "a": a,
                    "b": b,
                    "stated": stated,
                    "expected": a * b,
                }
            )
    return problems


def verify(storyboard_path: Path | None = None, write_report: bool = True) -> dict:
    storyboard_path = storyboard_path or STORYBOARD
    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    problems = extract_problems(data)

    wrong = [p for p in problems if p["expected"] != p["stated"]]
    off_theme = [
        p
        for p in problems
        if p["a"] not in STORY_TABLES and p["b"] not in STORY_TABLES
    ]

    seen: dict[tuple[int, int], int] = {}
    contradictions: list[dict] = []
    for p in problems:
        key = (min(p["a"], p["b"]), max(p["a"], p["b"]))
        if key in seen and seen[key] != p["stated"]:
            contradictions.append(
                {
                    "pair": [key[0], key[1]],
                    "first_result": seen[key],
                    "conflicting_result": p["stated"],
                    "path": p["path"],
                }
            )
        else:
            seen[key] = p["stated"]

    tables_covered = {
        t for t in STORY_TABLES if any(t == p["a"] or t == p["b"] for p in problems)
    }

    checks = {
        "problems_found": len(problems),
        "min_problems_required": MIN_PROBLEMS,
        "enough_problems": len(problems) >= MIN_PROBLEMS,
        "all_answers_correct": not wrong,
        "wrong_count": len(wrong),
        "no_contradictions": not contradictions,
        "contradiction_count": len(contradictions),
        "table_5_covered": 5 in tables_covered,
        "table_10_covered": 10 in tables_covered,
        "off_theme_count": len(off_theme),
    }
    ok = (
        checks["enough_problems"]
        and checks["all_answers_correct"]
        and checks["no_contradictions"]
        and checks["table_5_covered"]
        and checks["table_10_covered"]
    )
    report = {
        "ok": ok,
        "storyboard": "stories/salim_multiplication/storyboard.json",
        "checks": checks,
        "problems": problems,
        "wrong": wrong,
        "contradictions": contradictions,
        "off_theme": off_theme,
    }
    if write_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, ensure_ascii=True, indent=2))
    raise SystemExit(0 if result["ok"] else 1)

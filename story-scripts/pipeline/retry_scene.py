"""T42 — آلية retry عند فشل توليد مشهد.

عند فشل توليد مشهد (نص/صورة) تُعاد المحاولة ببرومبت معدّل تلقائياً حتى
``retry_count <= 3``، مع تسجيل كل محاولة فاشلة في ``error_log`` داخل المشهد
(رقم المحاولة، الخطأ، البرومبت المستخدم، والتوقيت).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Union

MAX_RETRIES = 3

Generator = Callable[[str], str]
PathLike = Union[str, Path]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def modify_prompt(prompt: str, attempt: int, last_error: str | None = None) -> str:
    """يعيد البرومبت المناسب للمحاولة ``attempt`` (1-based).

    المحاولة الأولى = البرومبت الأصلي. كل إعادة تبسّط البرومبت أكثر:
    تبسيط المشهد، ثم برومبت minimal آمن بالكامل عند المحاولة الأخيرة.
    """
    base = str(prompt or "").strip()
    if attempt <= 1:
        return base
    if attempt == 2:
        suffix = "simplify: children's book scene, flat colors, no text overlay"
        return f"{base}\n[{suffix}]" if base else f"[{suffix}]"
    return (
        "simple children's book illustration, single character, "
        "bright flat colors, safe content, no text"
    )


def _base_prompt(scene: dict) -> str:
    for key in ("image_prompt", "prompt", "text"):
        value = str(scene.get(key) or "").strip()
        if value:
            return value
    return ""


def retry_scene(scene: dict, generator: Generator, max_retries: int = MAX_RETRIES) -> dict:
    """يولّد المشهد مع إعادة المحاولة ببرومبت معدّل عند كل فشل.

    ``generator`` دالة تستقبل البرومبت وتعيد النتيجة أو ترفع استثناء.
    عند النجاح: ``generation_status='ok'`` + ``generated_asset``.
    عند استنفاد ``max_retries``: ``generation_status='failed'``.
    ``retry_count`` يحسب المحاولات الفاشلة (≤ ``max_retries``) ولا يتجاوزه أبداً.
    """
    scene.setdefault("error_log", [])
    scene.setdefault("retry_count", 0)
    if scene.get("generation_status") == "ok":
        return scene

    prompt = _base_prompt(scene)
    failures = int(scene.get("retry_count") or 0)
    while failures < max_retries:
        attempt = failures + 1
        last_error = scene["error_log"][-1]["error"] if scene["error_log"] else None
        modified = modify_prompt(prompt, attempt, last_error)
        try:
            result = generator(modified)
        except Exception as exc:  # noqa: BLE001 — أي فشل توليد يُسجَّل ثم تُعاد المحاولة
            failures = attempt
            scene["error_log"].append(
                {
                    "attempt": attempt,
                    "error": f"{type(exc).__name__}: {exc}",
                    "prompt_used": modified,
                    "at": _now(),
                }
            )
            scene["retry_count"] = failures
            continue
        scene["generation_status"] = "ok"
        scene["generated_asset"] = result
        scene["retry_count"] = failures
        return scene

    scene["generation_status"] = "failed"
    scene["retry_count"] = failures
    return scene


def retry_storyboard(sb_path: PathLike, generator: Generator, max_retries: int = MAX_RETRIES) -> dict:
    """يطبّق آلية retry على كل مشاهد ``storyboard.json`` غير الناجحة ويحفظ الملف."""
    path = Path(sb_path)
    sb = json.loads(path.read_text(encoding="utf-8"))
    scenes = sb.get("scenes", [])
    summary = {"scenes_total": len(scenes), "skipped_ok": 0, "recovered": 0, "still_failed": 0}
    for scene in scenes:
        if scene.get("generation_status") == "ok":
            summary["skipped_ok"] += 1
            continue
        retry_scene(scene, generator, max_retries)
        if scene.get("generation_status") == "ok":
            summary["recovered"] += 1
        else:
            summary["still_failed"] += 1
    path.write_text(json.dumps(sb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary

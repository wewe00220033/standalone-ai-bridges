# -*- coding: utf-8 -*-
"""اختبارات T40a — القصة التفاعلية لجدولي الضرب 5 و10: التحديات والمراجعة النهائية."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.generate_story import build_storyboard, generate  # noqa: E402

SCHEMA = ROOT / "schemas" / "story_storyboard.schema.json"
INPUT = ROOT / "stories" / "salim_multiplication" / "input.json"


def _load() -> dict:
    return json.loads(INPUT.read_text(encoding="utf-8"))


def test_t40a_multiplication_schema_and_content():
    """يتأكد أن القصة التفاعلية تتوافق مع الـ schema وتحتوي على تحديات ومراجعة."""
    import jsonschema

    board = build_storyboard(_load())
    jsonschema.validate(instance=board, schema=json.loads(SCHEMA.read_text(encoding="utf-8")))

    assert len(board["scenes"]) == 8
    assert [s["page_number"] for s in board["scenes"]] == list(range(1, 9))
    assert board["story_meta"]["topic_id"] == 5
    assert board["educational_objective"]["skill_type"] == "academic"

    joined = " ".join(s["text"] for s in board["scenes"])
    assert "سليم" in joined
    assert "جدول" in joined or "ضرب" in joined
    assert "5" in joined
    assert "10" in joined

    # التحقق من وجود تحديات تفاعلية (أسئلة أو مطالبات)
    challenge_markers = ("؟", "جرّب", "كم", "احسب")
    has_challenge = any(marker in joined for marker in challenge_markers)
    assert has_challenge, "القصة يجب أن تتضمن تحديات تفاعلية"

    # التحقق من وجود مراجعة نهائية في المشهد الأخير
    final_scene = board["scenes"][-1]["text"]
    assert "جرّب" in final_scene or "كم يساوي" in final_scene

    # عدم وجود نبرة سلبية
    forbidden = ("تخويف", "عقاب", "سخرية", "تلقين")
    for tone in forbidden:
        assert tone not in joined


def test_t40a_cli_generates_multiplication_story(tmp_path):
    """يتأكد أن الـ CLI يولّد storyboard.json للقصة الجديدة بنجاح."""
    out = tmp_path / "storyboard.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "generate_story.py"), str(INPUT), "-o", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK:" in proc.stdout
    assert out.exists()

    board = json.loads(out.read_text(encoding="utf-8"))
    assert board["story_meta"]["story_id"] == "salim_multiplication_0001"
    assert len(board["scenes"]) == 8
    assert board["scenes"][0]["text"].startswith("في صباحٍ")
    assert board["scenes"][-1]["text"].startswith("تعلّم سليم")


def test_t40a_unknown_topic_still_rejected():
    """يتأكد أن الموضوع 6 ما زال مرفوضاً (حماية الحدود)."""
    data = _load()
    data["story_meta"]["topic_id"] = 6
    with pytest.raises(ValueError, match="topic_id"):
        build_storyboard(data)

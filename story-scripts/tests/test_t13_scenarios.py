# -*- coding: utf-8 -*-
"""اختبارات T13 — السيناريوهات المستقلة: الصدق والقيم الدينية والأخلاق."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.generate_story import build_storyboard, select_blueprint  # noqa: E402

SCHEMA = ROOT / "schemas" / "story_storyboard.schema.json"
FORBIDDEN = ("تخويف", "عقاب", "سخرية", "تلقين")

SCENARIOS = {
    "salim_honesty": ("stories/salim_honesty/input.json", "سليم", "الصدق", "moral", 2),
    "karma_religious": ("stories/karma_religious/input.json", "كارما", "الحمد لله", "religious", 3),
    "kinda_manners": ("stories/kinda_manners/input.json", "كنده", "شكراً", "moral", 4),
    "salim_multiplication": ("stories/salim_multiplication/input.json", "سليم", "جدول", "academic", 5),
}


def _load(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_t13_scenario_matches_schema(key):
    import jsonschema

    rel, child, keyword, skill, topic = SCENARIOS[key]
    board = build_storyboard(_load(rel))
    jsonschema.validate(instance=board, schema=json.loads(SCHEMA.read_text(encoding="utf-8")))

    assert len(board["scenes"]) == 8
    assert [s["page_number"] for s in board["scenes"]] == list(range(1, 9))
    assert board["story_meta"]["topic_id"] == topic
    assert board["educational_objective"]["skill_type"] == skill
    for scene in board["scenes"]:
        assert "{" not in scene["scene_description"] and "{" not in scene["image_prompt"]
        assert len(scene["text"]) <= 180
    joined = " ".join(s["text"] for s in board["scenes"])
    assert child in joined and keyword in joined
    for tone in FORBIDDEN:
        assert tone not in joined


def test_t13_unknown_topic_rejected():
    data = _load("stories/salim_sweets/input.json")
    data["story_meta"]["topic_id"] = 99
    with pytest.raises(ValueError, match="topic_id"):
        build_storyboard(data)


def test_t13_select_blueprint_direct():
    assert len(select_blueprint(1)) == 8
    assert len(select_blueprint(2)) == 8
    assert len(select_blueprint(3)) == 8
    assert len(select_blueprint(4)) == 8
    assert len(select_blueprint(5)) == 8
    with pytest.raises(ValueError):
        select_blueprint(6)


def test_t13_cli_generates_all(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "generate_story.py"), "--all"],
        capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT), timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    for line in proc.stdout.splitlines():
        assert line.startswith("OK:"), line
    assert proc.stdout.count("OK:") == 5

    for rel, *_ in SCENARIOS.values():
        board_path = ROOT / rel.replace("input.json", "storyboard.json")
        assert board_path.exists(), board_path
        board = json.loads(board_path.read_text(encoding="utf-8"))
        assert len(board["scenes"]) == 8
        assert "{" not in board["scenes"][0]["scene_description"]

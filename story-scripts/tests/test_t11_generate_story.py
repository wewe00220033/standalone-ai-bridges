# -*- coding: utf-8 -*-
"""اختبارات T11 / T11a — مولّد القصة ورفض المدخلات الناقصة والتسلسل الصارم."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.generate_story import build_storyboard, validate_input, validate_output  # noqa: E402

INPUT = ROOT / "stories" / "salim_sweets" / "input.json"
SCHEMA = ROOT / "schemas" / "story_storyboard.schema.json"


def _data():
    return json.loads(INPUT.read_text(encoding="utf-8"))


def test_t11_generates_8_scenes_and_matches_schema():
    import jsonschema

    board = build_storyboard(_data())
    assert len(board["scenes"]) == 8
    assert [s["page_number"] for s in board["scenes"]] == list(range(1, 9))
    jsonschema.validate(instance=board, schema=json.loads(SCHEMA.read_text(encoding="utf-8")))
    for scene in board["scenes"]:
        assert scene["scene_description"] and scene["text"] and scene["image_prompt"]
        assert "{" not in scene["scene_description"] and "{" not in scene["image_prompt"]
        assert scene["reference_image"]
        assert 0 <= scene["retry_count"] <= 3
        assert len(scene["text"]) <= 180
    joined = " ".join(s["text"] for s in board["scenes"])
    assert "سليم" in joined and "الحلوى" in joined
    assert "تخويف" not in joined and "عقاب" not in joined


def test_t11a_rejects_missing_and_mismatched_fields():
    base = _data()
    for path in (("story_meta",), ("child_profile",), ("educational_objective",)):
        broken = copy.deepcopy(base)
        broken.pop(path[0])
        with pytest.raises(ValueError):
            validate_input(broken)

    broken = copy.deepcopy(base)
    broken["child_profile"].pop("child_name")
    with pytest.raises(ValueError, match="child_name"):
        build_storyboard(broken)

    broken = copy.deepcopy(base)
    broken["educational_objective"].pop("lesson")
    with pytest.raises(ValueError, match="lesson"):
        build_storyboard(broken)

    # تحقق تسلسل الصفحات ومطابقة target_pages (ملاحظة المراجعة)
    valid = build_storyboard(base)
    dup = copy.deepcopy(valid)
    dup["scenes"][1]["page_number"] = 1
    with pytest.raises(ValueError, match="page_number"):
        validate_output(dup)

    short = copy.deepcopy(valid)
    short["scenes"] = short["scenes"][:4]
    with pytest.raises(ValueError, match="target_pages"):
        validate_output(short)

    over = copy.deepcopy(base)
    over["story_meta"]["target_pages"] = 12
    with pytest.raises(ValueError, match="صفحات"):
        build_storyboard(over)


def test_t11_cli_writes_storyboard(tmp_path):
    tmp_input = tmp_path / "input.json"
    tmp_input.write_text(INPUT.read_text(encoding="utf-8"), encoding="utf-8")
    out_file = tmp_path / "storyboard.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "generate_story.py"), str(tmp_input), "--output", str(out_file)],
        capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT), timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_file.exists()
    board = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(board["scenes"]) == 8
    assert "{" not in board["scenes"][0]["scene_description"]

# -*- coding: utf-8 -*-
"""Backward-compatibility smoke suite for doko_image_loop v2 (Stage 2B-1 must not break these)."""
from __future__ import annotations

import pathlib

import pytest

import doko_image_loop as dil


class TestExtractionBackwardCompat:
    def test_numbered_lines_extract(self):
        text = "1. First prompt line with enough characters\n2. Second prompt line with enough characters\n3. Third prompt line with enough characters"
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 3
        assert out[0]["index"] == 1

    def test_fenced_prompt_block(self):
        text = "```\nA standalone fenced block prompt with plenty of descriptive text inside\n```"
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 1

    def test_paragraph_fallback(self):
        text = "A first long paragraph describing an image in detail.\n\nA second long paragraph describing another image."
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 2

    def test_single_blob_fallback(self):
        text = "just one single blob of text with no structure at all"
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 1 and out[0]["title"] == "prompt_001"

    def test_empty_text_returns_empty(self):
        assert dil._extract_from_markdown_or_text("   \n  \n") == []


class TestHelpersBackwardCompat:
    def test_parse_approvals(self):
        assert dil._parse_approvals("run, img2img, HYBRID") == {"run", "img2img", "hybrid"}
        assert dil._parse_approvals("") == set()

    def test_required_approvals_hybrid(self):
        reqs = dil._required_approvals("hybrid", "on", "vision-dna", True, True)
        for r in ("run", "img2img", "hybrid", "vision-dna", "multi-turn", "delay", "overwrite"):
            assert r in reqs

    def test_required_approvals_none_minimal(self):
        assert dil._required_approvals("none", "off", "none", False, False) == ["run"]

    def test_slugify(self):
        s = dil._slugify("Hello World! هذا اختبار 123")
        assert isinstance(s, str) and len(s) <= 36

    def test_safe_folder_name(self):
        p = pathlib.Path("My Story File.md")
        assert dil._safe_folder_name(p) == dil._slugify("My Story File", max_len=55)
        assert dil._safe_folder_name(p, out_suffix="v2").endswith(dil._slugify("v2", max_len=24))

    def test_compose_hybrid_prompt(self):
        both = dil._compose_hybrid_prompt("BASE", True, True)
        assert both.startswith("[REFERENCE GUIDE") and both.endswith("BASE")
        prev_only = dil._compose_hybrid_prompt("BASE", False, True)
        assert prev_only.startswith("[REFERENCE GUIDE")
        assert dil._compose_hybrid_prompt("BASE", False, False) == "BASE"

    def test_arg_parser_has_confirm_count(self):
        parser = dil.build_arg_parser()
        args = parser.parse_args(["--input", "x.md", "--confirm-count", "25"])
        assert args.confirm_count == 25
        args2 = parser.parse_args(["--input", "x.md"])
        assert args2.confirm_count == 0


class TestDryRunNoGeneration:
    def test_dry_run_parses_without_generating(self, tmp_path):
        src = tmp_path / "scene.md"
        src.write_text("1. First prompt line with enough characters\n2. Second prompt line with enough characters", encoding="utf-8")
        res = dil.run_file_loop(src, tmp_path / "out", dry_run=True)
        assert res["ok"] is True
        assert res["dry_run"] is True
        assert res["selected_count"] == 2
        assert len(res["prompts"]) == 2

    def test_empty_selection_status(self, tmp_path):
        src = tmp_path / "scene.md"
        src.write_text("1. First prompt line with enough characters", encoding="utf-8")
        res = dil.run_file_loop(src, tmp_path / "out", dry_run=True, start_index=99)
        assert res["status"] == "empty_selection"

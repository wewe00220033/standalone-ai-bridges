# -*- coding: utf-8 -*-
"""Stage 2B-1 tests: inline backtick parsing, double-count guard, global rate limiter, /health capabilities."""
from __future__ import annotations

import json
import pathlib

import pytest

import doko_image_loop as dil


# ---------------------------------------------------------------------------
# (1) Inline single-backtick extraction on the SAME line
# ---------------------------------------------------------------------------

class TestInlineBacktickExtraction:
    def test_inline_backtick_same_line_after_label(self):
        text = "1. Prompt: `A cinematic 3D render of a boy standing in a sunny garden, ultra detailed`"
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 1
        assert "cinematic 3D render" in out[0]["prompt"]

    def test_inline_backtick_same_line_after_numbering_arabic(self):
        text = "1- برومبت: `وصف مشهد سينمائي ثلاثي الأبعاد لطفل يقف في حديقة مشمسة`"
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 1
        assert "مشهد سينمائي" in out[0]["prompt"]

    def test_inline_backtick_multiple_lines(self):
        text = (
            "1. Prompt: `First cinematic scene with a boy and his dog in the park`\n"
            "2. Prompt: `Second cinematic scene with a boy flying a kite at sunset`\n"
            "3. Prompt: `Third cinematic scene inside a cozy treehouse at night time`"
        )
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 3
        assert out[0]["index"] == 1 and out[2]["index"] == 3
        assert "kite" in out[1]["prompt"]

    def test_fenced_block_still_works(self):
        """Backward-compat: fenced ``` blocks must keep working untouched."""
        text = "```prompt\nA very long detailed cinematic prompt inside a fenced code block here\n```"
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 1
        assert "fenced code block" in out[0]["prompt"]

    def test_scene_header_backtick_next_line_still_works(self):
        """Backward-compat: backtick on the NEXT line after label still parses."""
        text = (
            "## Scene 1 🎬\n"
            "Image Generation Prompt:\n"
            "`A cinematic 3D render of a boy standing in a sunny garden, ultra detailed`"
        )
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 1
        assert "cinematic 3D render" in out[0]["prompt"]

    def test_prompt_tag_marker_still_works(self):
        """Backward-compat: labeled 'Prompt:' plain-text lines keep working."""
        text = "Prompt: A detailed plain text prompt without any backticks at all here"
        out = dil._extract_from_markdown_or_text(text)
        assert len(out) == 1
        assert "plain text prompt" in out[0]["prompt"]


# ---------------------------------------------------------------------------
# (2) Double-count guard: 10 passes, 11 requires confirmation, confirmation passes
# ---------------------------------------------------------------------------

def _mk_prompts(n: int) -> list[dict]:
    return [{"index": i + 1, "title": f"prompt_{i+1:03d}", "prompt": f"x prompt number {i+1} with enough chars"} for i in range(n)]


class TestPromptCountGuard:
    def test_ten_prompts_pass_without_confirmation(self):
        assert dil.enforce_prompt_count_guard(_mk_prompts(10)) is None

    def test_five_seven_eight_pass(self):
        for n in (5, 7, 8):
            assert dil.enforce_prompt_count_guard(_mk_prompts(n)) is None

    def test_eleven_requires_confirmation(self):
        res = dil.enforce_prompt_count_guard(_mk_prompts(11))
        assert res is not None
        assert res["status"] == "confirmation_required"
        assert res["confirmation_required"] is True
        assert res["detected_count"] == 11
        assert res["max_unconfirmed_prompts"] == 10
        assert isinstance(res["prompts_preview"], list) and len(res["prompts_preview"]) > 0
        assert res["message"]

    def test_huge_count_154_requires_confirmation(self):
        res = dil.enforce_prompt_count_guard(_mk_prompts(154))
        assert res is not None and res["detected_count"] == 154

    def test_eleven_with_explicit_confirmation_passes(self):
        assert dil.enforce_prompt_count_guard(_mk_prompts(11), confirmed=True) is None

    def test_eleven_with_confirmed_count_match_passes(self):
        assert dil.enforce_prompt_count_guard(_mk_prompts(11), confirmed_count=11) is None

    def test_eleven_with_wrong_confirmed_count_still_blocks(self):
        res = dil.enforce_prompt_count_guard(_mk_prompts(11), confirmed_count=9)
        assert res is not None and res["status"] == "confirmation_required"

    def test_run_file_loop_blocks_before_generation(self, tmp_path, monkeypatch):
        """>10 prompts must return confirmation_required WITHOUT calling generation."""
        src = tmp_path / "many.md"
        src.write_text("\n".join(f"{i+1}. Prompt line number {i+1} with sufficient length here" for i in range(12)), encoding="utf-8")
        monkeypatch.setattr(dil, "_load_doko_module", lambda: pytest.fail("must not load doko module / generate"))
        res = dil.run_file_loop(src, tmp_path / "out")
        assert res["status"] == "confirmation_required"
        assert res["confirmation_required"] is True
        assert res["detected_count"] == 12
        assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("**/*.jpg"))

    def test_run_file_loop_confirmed_proceeds_to_approval_gate(self, tmp_path):
        """With explicit confirmation the guard passes (then approval gate can trigger)."""
        src = tmp_path / "many.md"
        src.write_text("\n".join(f"{i+1}. Prompt line number {i+1} with sufficient length here" for i in range(12)), encoding="utf-8")
        res = dil.run_file_loop(src, tmp_path / "out", approval_mode="ask", approved_features=set(), confirmed=True)
        assert res["status"] == "approval_required"
        assert res.get("confirmation_required") is not True


# ---------------------------------------------------------------------------
# (3) Global rate limiter: cooldown range + 429 escalation + snap-back to level 0
# ---------------------------------------------------------------------------

class _Clock:
    def __init__(self):
        self.t = 1000.0
        self.slept: list[float] = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class TestGlobalRateLimiter:
    def _make(self, tmp_path):
        clock = _Clock()
        limiter = dil.GlobalRateLimiter(
            state_path=tmp_path / ".duck_global_rate.json",
            sleep_fn=clock.sleep,
            now_fn=clock.now,
            rand_fn=lambda a, b: a,  # deterministic: always pick lower bound
        )
        return limiter, clock

    def test_first_request_no_wait(self, tmp_path):
        limiter, clock = self._make(tmp_path)
        assert limiter.wait_before_request() == 0.0

    def test_second_request_enforces_10_to_15s(self, tmp_path):
        limiter, clock = self._make(tmp_path)
        limiter.wait_before_request()
        clock.t += 2.0  # only 2s since last request
        waited = limiter.wait_before_request()
        assert 10.0 <= waited <= 15.0
        assert clock.slept[-1] == waited

    def test_no_wait_after_cooldown_elapsed(self, tmp_path):
        limiter, clock = self._make(tmp_path)
        limiter.wait_before_request()
        clock.t += 20.0
        assert limiter.wait_before_request() == 0.0

    def test_429_escalation_tiers(self, tmp_path):
        limiter, _ = self._make(tmp_path)
        lvl, rng = limiter.report_429()
        assert lvl == 1 and rng == (30.0, 60.0)
        lvl, rng = limiter.report_429()
        assert lvl == 2 and rng == (60.0, 120.0)
        lvl, rng = limiter.report_429()
        assert lvl == 3 and rng == (120.0, 240.0)
        # capped at tier 3
        lvl, rng = limiter.report_429()
        assert lvl == 3 and rng == (120.0, 240.0)

    def test_escalated_level_waits_in_tier_range(self, tmp_path):
        limiter, clock = self._make(tmp_path)
        limiter.report_429()  # level 1 -> 30-60s
        limiter.wait_before_request()
        clock.t += 5.0
        waited = limiter.wait_before_request()
        assert 30.0 <= waited <= 60.0

    def test_success_resets_only_after_n_consecutive_successes(self, tmp_path):
        """DEC-L42 (3-A): level resets to 0 ONLY after 3 consecutive successes (configurable)."""
        limiter, clock = self._make(tmp_path)
        limiter.report_429()
        limiter.report_429()
        assert limiter.current_level() == 2
        # 1st and 2nd successes MUST keep level 2
        assert limiter.report_success() == 2
        assert limiter.current_level() == 2
        assert limiter.report_success() == 2
        assert limiter.current_level() == 2
        # A 429 resets streak to 0 and escalates to level 3
        lvl, rng = limiter.report_429(retry_after_sec=45.0)
        assert lvl == 3 and rng == (120.0, 240.0)
        # Need 3 fresh consecutive successes to reset level 3 -> 0
        assert limiter.report_success() == 3 and limiter.current_level() == 3
        assert limiter.report_success() == 3 and limiter.current_level() == 3
        assert limiter.report_success() == 3 and limiter.current_level() == 0
        # Wait honors Retry-After if remaining > cooldown
        limiter2, clock2 = self._make(tmp_path)
        limiter2.report_429(retry_after_sec=75.0)
        waited = limiter2.wait_before_request()
        assert waited >= 75.0

    def test_central_rate_coordinator_concurrency_one_and_reset_after_n(self, tmp_path):
        import doko_bridge

        t = [2000.0]
        coord = doko_bridge.DokoCentralRateCoordinator(
            state_path=tmp_path / ".duck_central_rate.json",
            reset_after_successes=3,
            now_fn=lambda: t[0],
            rand_fn=lambda a, b: a,
        )
        g1 = coord.acquire("worker-a")
        assert g1["granted"] is True and g1["wait_s"] == 0.0
        # Second concurrent caller must wait (concurrency=1)
        g2 = coord.acquire("worker-b")
        assert g2["granted"] is False and g2["busy"] is True and g2["holder"] == "worker-a"
        # After release, worker-b acquires with 10s cooldown
        coord.release("worker-a")
        t[0] += 1.0
        g2b = coord.acquire("worker-b")
        assert g2b["granted"] is True and 10.0 <= g2b["wait_s"] <= 15.0
        # 429 escalates & requires 3 consecutive successes to reset
        r429 = coord.report(owner="worker-b", outcome="429", retry_after_sec=50.0)
        assert r429["level"] == 1 and r429["retry_after_remaining_sec"] == 50.0
        assert coord.report(owner="worker-b", outcome="success")["level"] == 1
        assert coord.report(owner="worker-b", outcome="success")["level"] == 1
        r3 = coord.report(owner="worker-b", outcome="success")
        assert r3["level"] == 0 and r3["consecutive_successes"] == 0

    def test_state_file_persisted(self, tmp_path):
        limiter, _ = self._make(tmp_path)
        limiter.report_429()
        data = json.loads((tmp_path / ".duck_global_rate.json").read_text(encoding="utf-8"))
        assert data["level"] == 1
        # New instance ("another process") sees the same level
        other = dil.GlobalRateLimiter(state_path=tmp_path / ".duck_global_rate.json")
        assert other.current_level() == 1

    def test_corrupt_state_recovers_to_default(self, tmp_path):
        (tmp_path / ".duck_global_rate.json").write_text("{corrupt", encoding="utf-8")
        limiter = dil.GlobalRateLimiter(state_path=tmp_path / ".duck_global_rate.json", rand_fn=lambda a, b: b)
        assert limiter.current_level() == 0
        assert limiter.wait_before_request() == 0.0

    def test_upper_bound_rand(self, tmp_path):
        """With rand picking the upper bound, wait stays <= 15.0 at level 0."""
        clock = _Clock()
        limiter = dil.GlobalRateLimiter(
            state_path=tmp_path / ".duck_global_rate.json",
            sleep_fn=clock.sleep,
            now_fn=clock.now,
            rand_fn=lambda a, b: b,
        )
        limiter.wait_before_request()
        clock.t += 3.0
        assert 10.0 <= limiter.wait_before_request() <= 15.0


# ---------------------------------------------------------------------------
# (4) /health capabilities in doko_bridge
# ---------------------------------------------------------------------------

class TestBridgeCapabilities:
    def test_extra_health_fn_contains_capabilities(self):
        import doko_bridge
        driver = doko_bridge.build_driver()
        assert hasattr(driver, "extra_health_fn"), "BridgeDriver must expose extra_health_fn"
        health = driver.extra_health_fn()
        assert "capabilities" in health
        caps = health["capabilities"]
        assert caps["gpt-6-luna"]["vision"] is True
        assert caps["gpt-6-luna"]["image_gen"] is True
        assert caps["gpt-6-luna"]["role"] == "visual_judge_backup_1"
        assert caps["claude-haiku-5-5"]["vision"] is False
        assert caps["claude-haiku-5-5"]["image_gen"] is False
        # Backward-compat: existing fields preserved
        assert "provider_script" in health
        assert "web_search_chat_default" in health
        assert "allow_web_search_with_tools" in health

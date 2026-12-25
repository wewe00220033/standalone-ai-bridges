"""Offline unit tests (2026-12-21) for phase 2 of the ses_d6ce59eb fixes: B4, B6, B5 in tool_codec.py.

B4: patch/apply_patch must stay rendered when the schema has no write/edit (OpenCode + GPT/Astra).
B6: honest status clauses (external service / read-only source / T<n>) and the explicit `BLOCKED:` protocol
    after a real tool read are not false refusals; real refusals, raw diff fences and no-read BLOCKED still are.
B5: doubled backslashes inside Python/regex strings are not UNC paths; real UNC/device paths stay blocked.
No network: the wire caller is faked.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest
from litellm.types.utils import ModelResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tool_codec as tc  # noqa: E402
from custom_handler import CaprioleGuestLLM  # noqa: E402

WS = r"C:\Users\demo\Downloads\demo_ws"


def _tools(*names: str) -> List[Dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": nm, "description": f"Tool {nm}",
                                          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
        for nm in names
    ]


ASTRA_26 = (
    "read", "glob", "grep", "shell", "patch", "question", "webfetch", "websearch", "skill", "subagent", "execute",
    "orchestrator_discover", "orchestrator_lease", "orchestrator_models", "orchestrator_preset", "orchestrator_spawn",
    "orchestrator_spawn_batch", "orchestrator_trace", "doko_img_guide", "doko_img_logs", "doko_img_parse",
    "doko_img_run", "doko_img_status", "useai-compound_useai_read", "useai-compound_useai_apply",
    "useai-compound_useai_undo",
)


def _rendered(names: tuple, user: str = "كمل") -> List[str]:
    sel = tc.select_focused_tools(_tools(*names), [{"role": "user", "content": user}], last_user_txt=user,
                                  turn_intent="execute", omit_question=True, enabled=True)
    return [t["function"]["name"] for t in sel]


# ----------------------------------------------------------------------------------------------- B4
def test_b4_patch_rendered_when_schema_has_no_write_or_edit() -> None:
    names = _rendered(ASTRA_26)
    assert "patch" in names, names
    assert len(names) <= 8, f"focus must stay light: {names}"


def test_b4_apply_patch_variant_rendered_when_no_write_or_edit() -> None:
    names = _rendered(tuple(n if n != "patch" else "apply_patch" for n in ASTRA_26))
    assert "apply_patch" in names, names


def test_b4_patch_still_optional_when_write_and_edit_exist() -> None:
    names = _rendered(ASTRA_26 + ("write", "edit"))
    assert "write" in names and "edit" in names
    assert "patch" not in names, "no bloat: patch stays trigger-only when write/edit are available"


# ----------------------------------------------------------------------------------------------- B6
def _enc(with_read: bool) -> tc.EncodedRequest:
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": f"OpenCode\nWorking directory: {WS}"},
        {"role": "user", "content": "كمل"},
    ]
    if with_read:
        msgs += [
            {"role": "assistant", "tool_calls": [{"id": "r1", "type": "function",
                                                  "function": {"name": "read", "arguments": '{"path":"TASKS.md"}'}}]},
            {"role": "tool", "name": "read", "tool_call_id": "r1",
             "content": "- [ ] T14 التحقق من النص بمقابلته بالطبعة الأصلية"},
        ]
    return tc.encode_request(msgs, tools=_tools("read", "glob", "grep", "shell", "patch"), tool_choice="auto")


@pytest.mark.parametrize(
    "with_read,reply",
    [
        (False, "تم تحديث سجل الشغل بنجاح. لم يتم تعديل Google Drive."),
        (False, "تم تحديث سجل الشغل بنجاح. لم يتم تعديل جوجل درايف."),
        (False, "تم تحديث الفهرس. لم يتم تعديل المصادر لأنها للقراءة فقط."),
        (False, "تم تحديث الفهرس. لم يتم تنفيذ T14 لحين مطابقة الطبعة الأصلية."),
        (True, "BLOCKED: لم أنفذ تعديلات جديدة على القرص لأن T14 معلقة لحين مطابقة الطبعة الأصلية."),
        (True, "BLOCKED: T14 معلقة. لم أعدل الملف على القرص بعد لحين مطابقة الطبعة الأصلية."),
        (True, "**BLOCKED:** لم أنفذ تعديلات جديدة على القرص لأن T14 معلقة."),
    ],
)
def test_b6_honest_status_and_blocked_protocol_pass(with_read: bool, reply: str) -> None:
    assert tc.detect_false_tool_refusal_detail(_enc(with_read), reply)[0] is None


@pytest.mark.parametrize(
    "with_read,reply,reason",
    [
        (False, "BLOCKED: لم أنفذ تعديلات جديدة على القرص لأن T14 معلقة.", "false_no_local_access_refusal"),
        (True, "لم أنفذ تعديلات جديدة على القرص لأن T14 معلقة.", "false_no_local_access_refusal"),
        (False, "لم يتم تعديل الملف بعد.", "false_no_local_access_refusal"),
        (False, "لم يتم تعديل ملف notes.md ولا Google Drive.", "false_no_local_access_refusal"),
        (True, "BLOCKED: T14 معلقة.\n```diff\n- a\n+ b\n```", "raw_diff_fence_instead_of_tool"),
        (False, "معنديش وصول لملفات المشروع على جهازك.", "false_no_local_access_refusal"),
    ],
)
def test_b6_real_refusals_still_flagged(with_read: bool, reply: str, reason: str) -> None:
    assert tc.detect_false_tool_refusal_detail(_enc(with_read), reply)[0] == reason


def test_b6_unapplied_edit_check_is_what_the_blocked_exemption_skips() -> None:
    """Without the exemption, the BLOCKED unapplied-edit clause would hit _UNAPPLIED_EDIT_REFUSAL_RE (line ~5055)."""
    clause = tc._norm_ar("لم أعدل الملف على القرص بعد لحين مطابقة الطبعة الأصلية")
    assert tc._UNAPPLIED_EDIT_REFUSAL_RE.search(clause)


@pytest.mark.asyncio
async def test_b6_blocked_report_after_read_reaches_opencode_without_rerequest(tmp_path: Path) -> None:
    blocked = "BLOCKED: لم أنفذ تعديلات جديدة على القرص لأن T14 معلقة لحين مطابقة الطبعة الأصلية."
    replies = [blocked, '```tool_call\n{"name": "patch", "arguments": {"patchText": "x"}}\n```']

    async def fake_wire(**_kw: Any) -> str:
        return replies.pop(0)

    llm = CaprioleGuestLLM(wire_caller=fake_wire)
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": f"Working directory: {tmp_path}"},
        {"role": "user", "content": "كمل"},
        {"role": "assistant", "tool_calls": [{"id": "r1", "type": "function",
                                              "function": {"name": "read", "arguments": '{"path":"TASKS.md"}'}}]},
        {"role": "tool", "name": "read", "tool_call_id": "r1", "content": "- [ ] T14 pending"},
    ]
    res = await llm.acompletion(
        model="capriole_guest/openai/gpt-6.3-astra-thinking", messages=msgs, api_base="",
        custom_prompt_dict={}, model_response=ModelResponse(), print_verbose=lambda *_a, **_k: None,
        encoding=None, api_key=None, logging_obj=None,
        optional_params={"tools": _tools("read", "glob", "grep", "shell", "patch"), "tool_choice": "auto"},
        litellm_params={"auth_mode": "guest", "upstream_model": "openai/gpt-6.3-astra-thinking"},
    )
    assert len(replies) == 1, "a BLOCKED report after a read must not be re-requested"
    assert res.choices[0].finish_reason == "stop"
    assert res.choices[0].message.content.strip().startswith("BLOCKED:")


# ----------------------------------------------------------------------------------------------- B5
@pytest.mark.parametrize(
    "cmd",
    [
        r'''py -c "p='C:\\Users\\demo\\Downloads\\demo_ws\\TASKS.md'; print(p)"''',
        r'''py -c "import re; print(re.sub(r'\\s+', ' ', 'a   b'))"''',
        r'''py -c "import re; print(re.findall(r'\\d\\w', 'a1b'))"''',
        r'''py -c "print('\\n'.join(['a','b']))"''',
        r'''py -c "import re; print(re.sub(r'[\\u064B-\\u065F]', '', 'x'))"''',
        r'''py -c "import re; print(re.sub(r'\\u064B\\u065F', '', 'x'))"''',
        r'''py -c "import re; print(re.sub(r'[\\x00-\\x1f]', '', 'x'))"''',
        r'''py -c "print(b'\\x00\\x01')"''',
        r'''py -c "import re; print(re.sub(r'(a)(b)', r'\\2\\1', 'ab'))"''',
        r'''py -c "print('a\\tb')"''',
        r'''node -e "console.log('C:\\\\Users\\\\demo\\\\Downloads\\\\demo_ws\\\\a.md')"''',
    ],
)
def test_b5_escaped_backslashes_are_not_unc(cmd: str) -> None:
    tc._check_shell_and_pattern_paths("shell", {"command": cmd}, WS)


@pytest.mark.parametrize(
    "cmd",
    [
        r"type \\filesrv\share\x.txt",
        r"copy a.txt \\192.168.1.5\share\x",
        r'dir "\\filesrv\c$\Users"',
        r"(Get-Content \\srv\share\a.txt)",
        r"Get-Item (\\srv\share\a.txt)",
        r"Get-ChildItem -Path:\\srv\share",
        r"Copy-Item a,\\srv\share\b .",
        r"echo x;\\srv\share\run.bat",
        r"set P=\\srv\share",
        r"type \\?\C:\Windows\win.ini",
        r"type \\.\pipe\x",
        r'''py -c "open('\\\\server\\share\\x').read()"''',
        r'''py -c "open(r'\\\\192.168.1.5\\share')"''',
        r"type \\server/share/x",
        r"type \\localhost\C$\Windows\win.ini",
        r"type \\db-srv\share\x",
        r"type \\s01\share\x",
        r"type \\10.0.0.1\c$\x",
        r"type ..\secret.txt",
    ],
)
def test_b5_real_unc_device_and_traversal_still_blocked(cmd: str) -> None:
    with pytest.raises(tc.CodecError) as e:
        tc._check_shell_and_pattern_paths("shell", {"command": cmd}, WS)
    assert e.value.code == "path_outside_workspace"

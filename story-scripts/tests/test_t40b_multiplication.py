"""اختبار T40b — صحة مسائل الضرب في قصة «سليم وجداول الضرب 5 و10» وخلوّها من التناقض."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_verifier():
    module_path = ROOT / "pipeline" / "verify_multiplication.py"
    spec = importlib.util.spec_from_file_location("verify_multiplication", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_t40b_all_answers_correct_and_consistent() -> None:
    verifier = _load_verifier()
    report = verifier.verify(write_report=True)
    assert report["ok"], (
        f"T40b failed: {report['checks']} | "
        f"wrong={report['wrong']} | contradictions={report['contradictions']}"
    )


def test_t40b_enough_problems_and_tables_5_10_covered() -> None:
    verifier = _load_verifier()
    report = verifier.verify(write_report=False)
    checks = report["checks"]
    assert checks["enough_problems"], f"problems_found={checks['problems_found']}"
    assert checks["table_5_covered"], "جدول 5 غير مغطى في القصة"
    assert checks["table_10_covered"], "جدول 10 غير مغطى في القصة"

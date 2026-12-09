import argparse
import json

from scripts.verify_p5_demo_gate import run


def _report(score: float) -> dict:
    return {
        "demo_items": 200,
        "api": {
            "none": {"overall": {"gated_score": score}},
            "latest": {"overall": {"gated_score": score}},
        },
        "open_models": {
            "qwen": {
                "none": {"overall": {"gated_score": score}},
                "latest": {"overall": {"gated_score": score}},
            }
        },
    }


def test_verify_demo_gate_matches(tmp_path) -> None:
    actual = tmp_path / "actual.json"
    expected = tmp_path / "expected.json"
    out = tmp_path / "check.json"
    actual.write_text(json.dumps(_report(0.5)), encoding="utf-8")
    expected.write_text(json.dumps(_report(0.5)), encoding="utf-8")
    args = argparse.Namespace(actual=actual, expected=expected, out=out)
    assert run(args) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["all_match"] is True

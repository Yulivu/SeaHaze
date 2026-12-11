import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts.reset_p7_hf_main import CONDITIONS
from scripts.reset_p7_hf_report import PAIRS, markdown, run, tables


def row(condition, *, kind="T1", operation="keep", base="base", item="item"):
    correct = condition == "v4-auto"
    return {"item_id": item, "base_id": base, "condition": condition, "reset_type": kind,
            "operation": operation, "r_count": 1, "valid": True, "gated_correct": correct,
            "raw_correct": correct, "old_match": False, "cross_use": False, "target_unique": 1}


def test_all_subsets_pairs_and_invalid_filter():
    scored = [row(condition) for condition in CONDITIONS]
    scored += [row(condition, kind="T6", operation="revise", base="bad", item="bad")
               for condition in CONDITIONS]
    result = tables(scored, draws=10, include_invalid=False)
    assert set(result) == {"all", "clue", "universal", "measurable_v2", "r1", "r_ge_4"}
    assert result["all"]["conditions"]["none"]["n"] == 1
    assert len(result["all"]["paired"]) == len(PAIRS)
    assert result["all"]["paired"]["v4-auto minus none"]["target"]["mean"] == 1
    assert result["universal"]["conditions"]["none"] == {}
    assert tables(scored, draws=10, include_invalid=True)["all"]["conditions"]["none"]["n"] == 2


def test_markdown_discloses_ledger_failures_and_invalid_opt_in():
    report = {"run_id": "run", "run_code_commit": "code", "report_code_commit": "report",
              "complete_prefix": 1, "total_items": 2, "include_invalid": False,
              "ledger_quality": {"parse_failures": 2, "calls": 20, "items_with_parse_failures": 1},
              "tables": tables([row(condition) for condition in CONDITIONS], draws=5, include_invalid=False)}
    text = markdown(report)
    assert "2 parsing failures in 20 calls" in text and "Failed updates were skipped" in text
    assert "design-invalid included: False" in text and "v4-auto minus none" in text


def test_nonunique_is_excluded_by_default():
    scored = [row(condition) for condition in CONDITIONS]
    nonunique = [{**row(condition, base="b", item="b"), "target_unique": 0} for condition in CONDITIONS]
    assert tables(scored + nonunique, draws=5, include_invalid=False)["all"]["conditions"]["none"]["n"] == 1
    assert tables(scored + nonunique, draws=5, include_invalid=False,
                  include_nonunique=True)["all"]["conditions"]["none"]["n"] == 2


def test_historical_hf_report_cannot_consume_failed_p12_selfchecks(tmp_path, monkeypatch):
    import scripts.reset_p7_hf_report as report

    raw = b'{"item_id":"synthetic","messages":[{"role":"system","content":"role"}]}\n'
    items = tmp_path / "items"
    items.write_bytes(raw)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {"backend": "huggingface", "conditions": list(CONDITIONS), "items": 1,
                "max_new_tokens": 64, "thinking": False, "temperature": 0,
                "items_digest_private": hashlib.sha256(raw).hexdigest()}
    (run_dir / "manifest_private.json").write_text(json.dumps(manifest))
    p12 = tmp_path / "p12"
    p12.mkdir()
    (p12 / "report_private.json").write_text("{}")
    monkeypatch.setattr(report, "validate_items", lambda _: None)
    args = SimpleNamespace(items=items, run_dir=run_dir, p12_report_dir=p12)
    with pytest.raises(ValueError, match="self-check gate"):
        run(args)

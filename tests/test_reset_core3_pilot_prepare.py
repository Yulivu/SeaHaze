import json
import hashlib
from pathlib import Path

import pytest

from scripts.reset_core3_pilot_plan import make_plan
from scripts.reset_core3_pilot_prepare import create, prepare_candidates
from seahaze.reset.design import P7_ALLOWED_OPERATIONS


def test_event_plans_preserve_frozen_assignments_and_explicit_cues():
    table = json.loads((Path(__file__).resolve().parents[1] / "data/reset/phrase_table_draft_v1.json").read_bytes())
    pool = [f"pippa|{index:06d}" for index in range(32)]
    assignments = make_plan(pool, split="demo", seed="test-seed")
    cues = {key: "earlier setting" for key in P7_ALLOWED_OPERATIONS}
    records = prepare_candidates(assignments, table=table, cues=cues)
    assert [r["assignment"] for r in records] == assignments
    for record in records:
        if record["status"] != "event_plan_only":
            continue
        for event in record["events"]:
            if event["operation"] == "mention":
                assert event["metadata"]["mention_cue"] == "earlier setting"
            if event["operation"] == "revoke":
                assert event["new_value"] is None
            if event["reset_type"] == "T3" and event["operation"] == "revise":
                assert event["update_position"] == 1.0
    with pytest.raises(ValueError, match="cue map"):
        prepare_candidates(assignments, table=table, cues={})


def test_preparation_checks_source_split_plan_and_audited_phrase_table(tmp_path):
    record = {"bot_name": "A", "conversation": [{"is_human": True, "message": "Hi."},
              {"is_human": False, "message": "Hello."}]}
    source = tmp_path / "pippa_deduped.jsonl"
    source.write_text("".join(json.dumps(record) + "\n" for _ in range(61)))
    ids = tmp_path / "ids"
    ids.mkdir()
    ready = {"provenance": {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                            "source_rows": 61}, "counts": {}, "split_digests": {}}
    for name, indices in (("dev3", range(1)), ("demo", range(1, 31)), ("core3", range(31, 61))):
        path = ids / f"{name}.jsonl"
        path.write_text("".join(json.dumps(f"pippa|{i:06d}") + "\n" for i in indices))
        ready["counts"][name] = len(indices)
        ready["split_digests"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ids / "READY.json").write_text(json.dumps(ready))
    pool = [f"pippa|{index:06d}" for index in range(1, 31)]
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "summary.json").write_text(json.dumps({"stage": "pilot_plan_only", "split": "demo", "seed": "x",
                                                    "split_sha256": ready["split_digests"]["demo"]}))
    (plan / "plan_private.json").write_text(json.dumps({"assignments": make_plan(pool, split="demo", seed="x")}))
    table = Path(__file__).resolve().parents[1] / "data/reset/phrase_table_draft_v1.json"
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"passed": True, "issue_count": 0}))
    cues = tmp_path / "cues.json"
    cues.write_text(json.dumps({key: "earlier setting" for key in P7_ALLOWED_OPERATIONS}))
    out = tmp_path / "prepared"
    kwargs = dict(source=source, ids=ids, plan=plan, table=table, audited_table=table, audit=audit,
                  cues=cues, out=out, commit="a" * 40)
    result = create(**kwargs)
    assert result["planned"] == 60 and len(list((out / "items").glob("*.json"))) == 60
    assert not (ids / "sealed.jsonl").exists()
    with pytest.raises(ValueError, match="existing output"):
        create(**kwargs)
    audit.write_text(json.dumps({"passed": False, "issue_count": 1}))
    with pytest.raises(ValueError, match="phrase audit"):
        create(**{**kwargs, "out": tmp_path / "invalid"})

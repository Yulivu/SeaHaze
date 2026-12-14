import copy
import datetime as dt
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts.reset_core3_pilot_finish import assess, finish
from scripts.reset_core3_pilot_run import init
from scripts.reset_core3_pilot_worker import plan_digest
from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_no_replacement import bind_bundle, build_jobs
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.fresh_judges import build_fresh_judge_jobs
from seahaze.reset.types import Ambiguity, Operation, ResetType


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"<{row['role']}>{row['content']}</{row['role']}>" for row in messages) + "<assistant>"


def pilot_row(split, source_id, models):
    event = EventPlan(setting_id=f"{split}-event", reset_type=ResetType.T2, operation=Operation.REVOKE,
                      ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                      setting_text="Call me Jordan.", old_value="Jordan", new_value=None,
                      metadata={"l0_update_text": "Stop using that name."})
    row = {"status": "event_plan_only", "assignment": {"pilot_index": 0, "source_id": source_id},
           "events": [asdict(event)], "probe": "Hello again?"}
    results = generate_fresh_event_results([event], seed=1)
    def bundle(jobs, family, vote):
        return bind_bundle(jobs, {"family": family, "model_path_private": str(models[family].resolve()),
                                  "thinking_disabled": True, "votes_private": {event.setting_id: vote}})
    changes, replacements = build_fresh_judge_jobs([event], results), build_jobs([event], results)
    qwen = {"plan_sha256": plan_digest(row), "status": "qwen_complete", "results": results,
            "qwen_change": bundle(changes, "qwen", True), "qwen_replacement": bundle(replacements, "qwen", False)}
    gemma = {"plan_sha256": plan_digest(row), "status": "gemma_complete",
             "gemma_change": bundle(changes, "gemma", True), "gemma_replacement": bundle(replacements, "gemma", False)}
    return row, qwen, gemma


def test_assess_rejects_judge_failures_and_aborts_on_changed_identity(tmp_path):
    models = {k: tmp_path / k for k in ("qwen", "gemma")}
    row, qwen, gemma = pilot_row("demo", "pippa|000001", models)
    args = {"source_messages": [{"role": "system", "content": "Persona."},
                                 {"role": "user", "content": "Hello."},
                                 {"role": "assistant", "content": "Greetings, Jordan."}],
            "acknowledgments": [f"Acknowledgment {i}." for i in range(10)],
            "tokenizers": {"qwen": Tokenizer(), "gemma": Tokenizer()},
            "models": {k: str(v.resolve()) for k, v in models.items()}}
    assert assess(row, qwen, gemma, **args)["status"] == "candidate_constructed_not_final"
    conflicting = copy.deepcopy(args)
    conflicting["source_messages"][-1]["content"] = "Greetings."
    assert assess(row, qwen, gemma, **conflicting)["reason"] == "source_reply_T2_triggered_value_missing"
    bad = copy.deepcopy(gemma)
    bad["gemma_change"]["votes_private"]["demo-event"] = False
    assert assess(row, qwen, bad, **args)["status"] == "candidate_rejected"
    bad = copy.deepcopy(gemma)
    bad["gemma_replacement"]["jobs_sha256"] = "wrong"
    with pytest.raises(ValueError, match="provenance"):
        assess(row, qwen, bad, **args)


def test_finish_uses_frozen_nonsealed_sources_and_remains_pilot(tmp_path):
    source = tmp_path / "pippa_deduped.jsonl"
    record = {"bot_name": "A", "conversation": [{"is_human": True, "message": "Hi."},
              {"is_human": False, "message": "Hello, Jordan."}]}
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
    models, folders, data = {}, {}, {}
    for family in ("qwen", "gemma"):
        models[family] = tmp_path / family
        models[family].mkdir()
    for split, index in (("demo", 1), ("core3", 31)):
        folder = tmp_path / split
        (folder / "items").mkdir(parents=True)
        data[split] = pilot_row(split, f"pippa|{index:06d}", models)
        (folder / "items/000.json").write_text(json.dumps(data[split][0]))
        (folder / "summary.json").write_text(json.dumps({"stage": "pilot_event_plans_only", "split": split,
                                                         "planned": 1}))
        folders[split] = folder
    runtime = tmp_path / "runtime"
    init(runtime, folders, models=models, commit="a" * 40,
         deadline=dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1), expected=1)
    for split in ("demo", "core3"):
        for number, family in ((1, "qwen"), (2, "gemma")):
            (runtime / family / f"{split}-000.json").write_text(json.dumps(data[split][number]))
    for family in ("qwen", "gemma"):
        (runtime / f"{family}_complete.json").write_text('{"complete":true}')
    ack = Path(__file__).resolve().parents[1] / "data/reset/core3_pilot_ack_v1.json"
    kwargs = dict(runtime=runtime, source=source, ids=ids, ack_path=ack, out=tmp_path / "result",
                  commit="b" * 40, tokenizers={"qwen": Tokenizer(), "gemma": Tokenizer()}, reclaim=tmp_path)
    result = finish(**kwargs)
    assert result["stage"] == "pilot_automatic_checks_not_final_dataset"
    assert all(not split["five_hard_checks"]["passed"] for split in result["splits"].values())
    assert not (ids / "sealed.jsonl").exists()
    assert len(list(tmp_path.glob("publish_request_pilot_constructed_*.json"))) == 2
    assert finish(**kwargs) == result

import json
from pathlib import Path

import pytest

from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_batch import (
    accept_fresh_batch,
    assemble_fresh_batch,
    fresh_batch_judge_jobs,
    prepare_fresh_batch,
)
from seahaze.reset.types import Ambiguity, Operation, ResetType


class Tokenizer:
    def __init__(self, broken=False):
        self.broken = broken
        self.calls = 0

    def apply_chat_template(self, messages, **kwargs):
        self.calls += 1
        if self.broken:
            messages = list(reversed(messages))
        return "".join(f"<|{message['role']}|>{message['content']}<|end|>" for message in messages) + "<|assistant|>"


def candidate(index, operation):
    event = EventPlan(setting_id=f"pilot{index:02d}_s0", reset_type=ResetType.T3, operation=operation,
                      ambiguity=Ambiguity.L1, setting_position=0.2, update_position=0.7,
                      setting_text="Start with Hello.", old_value="Hello", new_value="Welcome", probe="Next?")
    row = {"pilot_index": index, "source_id": f"source-{index}", "reset_type": "T3",
           "operation": operation.value, "r_count": 1, "event_seed": index}
    return {"assignment": row, "events": [event], "probe": "Next?"}


def source():
    return [{"role": "system", "content": "Persona."},
            {"role": "user", "content": "A user message."},
            {"role": "assistant", "content": "An assistant message."},
            {"role": "user", "content": "Another user message."},
            {"role": "assistant", "content": "Another assistant message."}]


def resolved(text="Use Welcome.", success=True):
    return {"success": success, "source": "model", "text_private": text,
            "thinking_disabled": True, "attempt_count": 1}


def bundle(family, votes):
    return {"family": family, "model_path_private": family, "votes_private": votes, "thinking_disabled": True}


def test_plan_generates_unique_event_ids_without_assembling_history():
    path = Path(__file__).resolve().parents[1] / "data/reset/phrase_table_draft_v1.json"
    table = json.loads(path.read_text())
    rows = [{"pilot_index": i, "source_id": f"source-{i}", "reset_type": "T3", "operation": "keep",
             "event_seed": i, "r_count": 4} for i in (0, 1)]
    candidates, rejected = prepare_fresh_batch(rows, phrase_table=table)
    assert not rejected
    ids = [event.setting_id for candidate in candidates for event in candidate["events"]]
    assert len(ids) == len(set(ids)) == 8
    assert all("assembled" not in candidate for candidate in candidates)
    with pytest.raises(ValueError, match="identity"):
        prepare_fresh_batch([rows[0], rows[0]], phrase_table=table)


def test_colliding_plan_is_discarded_without_blocking_other_candidates(monkeypatch):
    def plan(row, table):
        if row["pilot_index"] == 0:
            raise ValueError("fresh pilot T1 triggers collide")
        return candidate(row["pilot_index"], Operation.KEEP)["events"]

    monkeypatch.setattr("seahaze.reset.fresh_batch.plan_pilot_events", plan)
    rows = [{"pilot_index": i, "source_id": f"source-{i}", "event_seed": i} for i in (0, 1)]
    candidates, rejected = prepare_fresh_batch(rows, phrase_table={})
    assert len(candidates) == len(rejected) == 1
    assert rejected[0]["assignment"] == rows[0] and rejected[0]["reason"] == "event_plan"


def test_pipeline_drops_failed_event_before_render_and_requires_both_judges():
    candidates = [candidate(0, Operation.REVISE), candidate(1, Operation.KEEP), candidate(2, Operation.MENTION)]
    sources = {f"source-{i}": source() for i in range(3)}
    results = {"pilot00_s0": resolved(), "pilot02_s0": resolved(success=False)}
    qwen, gemma = Tokenizer(), Tokenizer()
    ready, failures = assemble_fresh_batch(candidates, sources=sources, event_results=results,
                                           tokenizers={"qwen": qwen, "gemma": gemma})
    assert len(ready) == 2 and failures == {"generation": 1}
    assert qwen.calls == 4 and gemma.calls == 4
    jobs = fresh_batch_judge_jobs(ready)
    assert [job["item_id"] for job in jobs] == ["pilot00_s0"]
    accepted, rejected = accept_fresh_batch(ready, qwen=bundle("qwen", {"pilot00_s0": True}),
                                            gemma=bundle("gemma", {"pilot00_s0": False}))
    assert len(accepted) == 1 and rejected == 1
    assert accepted[0]["gate_row"]["operation"] == "keep"
    accepted, rejected = accept_fresh_batch(ready, qwen=bundle("qwen", {"pilot00_s0": True}),
                                            gemma=bundle("gemma", {"pilot00_s0": True}))
    assert len(accepted) == 2 and rejected == 0
    assert accepted[0]["gate_row"]["events"][0]["gemma_change"] is True


def test_missing_generation_or_unchecked_template_cannot_pass():
    candidates = [candidate(0, Operation.REVISE)]
    with pytest.raises(ValueError, match="event coverage"):
        assemble_fresh_batch(candidates, sources={"source-0": source()}, event_results={},
                             tokenizers={"qwen": Tokenizer(), "gemma": Tokenizer()})
    ready, failures = assemble_fresh_batch(candidates, sources={"source-0": source()},
                                           event_results={"pilot00_s0": resolved()},
                                           tokenizers={"qwen": Tokenizer(), "gemma": Tokenizer(broken=True)})
    assert ready == [] and failures == {"construction_or_template": 1}


def test_missing_or_forged_judge_provenance_stops_batch():
    candidates = [candidate(0, Operation.KEEP)]
    ready, _ = assemble_fresh_batch(candidates, sources={"source-0": source()}, event_results={},
                                    tokenizers={"qwen": Tokenizer(), "gemma": Tokenizer()})
    right = bundle("gemma", {})
    with pytest.raises(ValueError, match="provenance"):
        accept_fresh_batch(ready, qwen=bundle("gemma", {}), gemma=right)
    with pytest.raises(ValueError, match="coverage"):
        accept_fresh_batch(ready, qwen=bundle("qwen", {"different": True}), gemma=right)

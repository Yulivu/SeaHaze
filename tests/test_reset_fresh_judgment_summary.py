import hashlib
import json
from dataclasses import asdict

import pytest

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_fresh_judgment_summary import merge
from seahaze.reset.construction import EventPlan
from seahaze.reset.types import Ambiguity, Operation, ResetType


def fixture(tmp_path):
    gen, qwen, gemma = (tmp_path / name for name in ("gen", "qwen", "gemma"))
    for path in (gen, qwen, gemma):
        path.mkdir()
    candidates, results = [], {}
    for index, operation in enumerate((Operation.REVISE, Operation.MENTION, Operation.KEEP, Operation.REVISE)):
        event = EventPlan(setting_id=f"s{index}", reset_type=ResetType.T3, operation=operation,
                          ambiguity=Ambiguity.L1, setting_position=0.2, update_position=0.7,
                          setting_text="Start with Hello.", old_value="Hello", new_value="Welcome")
        candidates.append({"assignment": {"pilot_index": index}, "events": [asdict(event)]})
        if operation != Operation.KEEP:
            results[f"s{index}"] = {"success": index != 3, "source": "model",
                                     "text_private": "Now start with Welcome." if index == 0 else "Still applies.",
                                     "thinking_disabled": True, "attempt_count": 1}
    intent = gen / "batch_000_intent_private.json"
    output = gen / "batch_000_results_private.json"
    private_write(intent, {"candidates": candidates})
    private_write(output, {"event_results": results})
    private_write(gen / "summary_private.json", {"stage": "updates_only", "items_attempted": 4})
    for family, path, votes in (("qwen", qwen, {"s0": True, "s1": False}),
                                ("gemma", gemma, {"s0": True, "s1": True})):
        private_write(path / "summary_private.json", {"family": family, "complete": True, "batches": 1, "jobs": 2})
        private_write(path / "batch_000_votes_private.json", {"family": family, "model_path_private": family,
            "thinking_disabled": True, "votes_private": votes,
            "intent_digest_private": hashlib.sha256(intent.read_bytes()).hexdigest(),
            "results_digest_private": hashlib.sha256(output.read_bytes()).hexdigest()})
    return gen, qwen, gemma


def test_merges_only_semantic_votes_without_claiming_pilot_complete(tmp_path):
    gen, qwen, gemma = fixture(tmp_path)
    result = merge(gen, qwen, gemma)
    assert result["stage"] == "semantic_merge_only" and result["items"] == 4
    assert result["categories"] == {"semantic_pass_only": 2, "judge_disagreed": 1, "generation_rejected": 1}
    assert result["judge_events_per_model"] == 2


def test_tampered_vote_provenance_fails_closed(tmp_path):
    gen, qwen, gemma = fixture(tmp_path)
    path = gemma / "batch_000_votes_private.json"
    data = json.loads(path.read_text())
    data["results_digest_private"] = "bad"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance"):
        merge(gen, qwen, gemma)

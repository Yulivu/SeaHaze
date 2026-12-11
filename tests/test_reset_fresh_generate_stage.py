import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.reset_fresh_generate_stage import generate_batches, prepare
from seahaze.reset.api import APIResult
from seahaze.reset.fresh_pilot import plan_pilot
from seahaze.reset.runner import VLLMTextProvider


class Fake(VLLMTextProvider):
    def __init__(self, directory, fail=False):
        self.config = SimpleNamespace(chat_template_kwargs={"enable_thinking": False})
        self.directory, self.fail, self.calls = directory, fail, 0

    def generate(self, jobs, *, max_new_tokens, seed):
        assert list(self.directory.glob("*_intent_private.json"))
        self.calls += 1
        if self.fail:
            raise RuntimeError("interrupted")
        return [APIResult(text="Please change that now.", input_tokens=1, output_tokens=5,
                          provider_status="stop") for _ in jobs]


def fixture(tmp_path):
    ids = [f"pippa|{index:06d}" for index in range(80)]
    path = tmp_path / "dev3.jsonl"
    path.write_text("".join(json.dumps(value) + "\n" for value in ids))
    assignments, reserve = plan_pilot(ids, seed="test")
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "plan_private.json").write_text(json.dumps({"assignments": assignments, "reserve": reserve}))
    (plan / "READY_private.json").write_text(json.dumps({"stage": "fresh_pilot_plan_only",
        "dev3_id_digest_private": hashlib.sha256(path.read_bytes()).hexdigest()}))
    table = Path(__file__).resolve().parents[1] / "data/reset/phrase_table_draft_v1.json"
    audit = tmp_path / "audit.json"
    audit.write_text('{"passed":true,"issue_count":0,"issues":[]}')
    return plan, path, table, audit


def test_prepare_and_batch_results_are_private_and_journaled(tmp_path):
    plan, ids, table, audit = fixture(tmp_path)
    candidates, rejected = prepare(plan, ids, table, table, audit)
    assert len(candidates) + len(rejected) == 60
    out = tmp_path / "out"
    out.mkdir()
    fake = Fake(out)
    result = generate_batches(candidates[:10], provider=fake, out=out, seed=2, batch_size=5)
    assert result["items_attempted"] == 10
    assert fake.calls <= 2
    assert len(list(out.glob("*_intent_private.json"))) == 2
    assert len(list(out.glob("*_results_private.json"))) == 2
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in out.iterdir())


def test_interrupted_attempt_is_never_overwritten_or_retried(tmp_path):
    plan, ids, table, audit = fixture(tmp_path)
    candidates, _ = prepare(plan, ids, table, table, audit)
    out = tmp_path / "out"
    out.mkdir()
    fake = Fake(out, fail=True)
    with pytest.raises(RuntimeError, match="interrupted"):
        generate_batches(candidates, provider=fake, out=out, seed=2)
    assert fake.calls == 1 and not list(out.glob("*_results_private.json"))
    with pytest.raises(FileExistsError):
        generate_batches(candidates, provider=fake, out=out, seed=2)
    assert fake.calls == 1


def test_invalid_audit_and_changed_ids_fail(tmp_path):
    plan, ids, table, audit = fixture(tmp_path)
    audit.write_text('{"passed":false,"issue_count":1}')
    with pytest.raises(ValueError, match="provenance"):
        prepare(plan, ids, table, table, audit)
    audit.write_text('{"passed":true,"issue_count":0}')
    ids.write_text(ids.read_text() + '"pippa|999999"\n')
    with pytest.raises(ValueError, match="provenance"):
        prepare(plan, ids, table, table, audit)

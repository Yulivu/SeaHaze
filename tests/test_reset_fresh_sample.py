import json
from dataclasses import asdict

import pytest

from scripts import reset_fresh_sample as sample
from seahaze.reset.construction import EventPlan
from seahaze.reset.types import Ambiguity, Operation, ResetType


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"


def test_sample_is_private_reproducible_and_not_final(tmp_path, monkeypatch):
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "summary_private.json").write_text('{}\n')
    rows = []
    for i in range(25):
        assignment = {"pilot_index": i, "source_id": f"pippa|{i:06d}"}
        event = EventPlan(setting_id=f"s{i}", reset_type=ResetType.T3, operation=Operation.KEEP,
                          ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                          setting_text="Start with Hello.", old_value="Hello", probe="Next?")
        rows.append({"assignment": assignment, "events": [asdict(event)], "probe": "Next?"})
    (gen / "batch_000_intent_private.json").write_text(json.dumps({"candidates": rows}))
    (gen / "batch_000_results_private.json").write_text('{"event_results":{}}')
    merged = {"entries_private": [{"assignment": row["assignment"], "batch_index": 0,
                                   "category": "semantic_pass_only"} for row in rows]}
    source = [{"role": "system", "content": "Persona."}, {"role": "user", "content": "Hi."},
              {"role": "assistant", "content": "Hello."}]
    monkeypatch.setattr(sample, "merge", lambda *args: merged)
    monkeypatch.setattr(sample, "load_fresh_dev3_sources", lambda **kw: (
        {key: source for key in kw["selected_ids"]}, {}))
    out = tmp_path / "sample.md"
    kwargs = {"generation": gen, "qwen": tmp_path, "gemma": tmp_path, "source": tmp_path,
              "ids": tmp_path, "out": out, "tokenizers": {"qwen": Tokenizer(), "gemma": Tokenizer()}, "seed": 123}
    result = sample.write_sample(**kwargs)
    assert result == {"sample_size": 20, "two_templates_passed": 20, "construction_or_template_failed": 0}
    assert out.stat().st_mode & 0o777 == 0o600
    text = out.read_text()
    assert text.count('"final_acceptance": false') == 20
    assert text.count('"template_verified": true') == 20
    assert sample.choose(merged, 123) == sample.choose(merged, 123)
    with pytest.raises(ValueError, match="output"):
        sample.write_sample(**kwargs)

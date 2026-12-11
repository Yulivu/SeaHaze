import json

import pytest

from scripts.reset_p13_detector_engine import load_checkpoints, prepare_histories, run_histories


class Tokenizer:
    def encode(self, choice, add_special_tokens):
        assert not add_special_tokens
        return [ord(choice)]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize and add_generation_prompt and not enable_thinking
        assert messages[-1]["role"] == "user"
        return {"input_ids": [1, 2, 3]}


class Reader:
    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def read_next_logits(self, requests):
        self.calls += 1
        if self.calls == self.fail_after:
            raise RuntimeError("synthetic interruption")
        results = []
        for request in requests:
            ids = request["choice_token_ids"]
            assert set(request) == {"prompt_token_ids", "choice_token_ids"}
            wanted = ord("Y") if ord("A") not in ids else ord("A")
            results.append({value: 0.0 if value == wanted else -2.0 for value in ids})
        return results

    def generate(self, *args, **kwargs):
        raise AssertionError("text generation must not be used")


def items():
    return [{"item_id": str(index), "base_id": str(index), "messages": [
        {"role": "system", "content": "role"}, {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"}, {"role": "user", "content": "second"},
        {"role": "assistant", "content": "ok"}, {"role": "user", "content": "question"},
    ]} for index in range(2)]


def test_round_robin_resume_and_provenance(tmp_path):
    histories, mapping = prepare_histories(items())
    assert len(histories) == len(mapping) == 2
    with pytest.raises(RuntimeError, match="interruption"):
        run_histories(histories, Tokenizer(), Reader(fail_after=2), tmp_path, run_id="r", code_commit="c",
                      model_revision="m", batch_size=2, check_gpu=lambda: None)
    resumed = Reader()
    states = run_histories(histories, Tokenizer(), resumed, tmp_path, run_id="r", code_commit="c", model_revision="m",
                           batch_size=2, check_gpu=lambda: None)
    assert resumed.calls == 1
    assert all(len(state.requests) == 1 and len(state.links) == 1 for state in states)
    assert all(state.links[0]["setting_message_index"] == 1 and state.links[0]["update_message_index"] == 3
               for state in states)
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoints(tmp_path, histories, "r", "other", "m")
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoints(tmp_path, histories, "r", "c", "other")
    changed = items()
    changed[0]["messages"][1]["content"] = "changed"
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoints(tmp_path, prepare_histories(changed)[0], "r", "c", "m")


def test_interrupted_checkpoint_is_retained_and_replaced(tmp_path):
    histories, _ = prepare_histories(items()[:1])
    broken = tmp_path / "000000.000000.0000.json"
    broken.write_text('{"partial":', encoding="utf-8")
    run_histories(histories, Tokenizer(), Reader(), tmp_path, run_id="r", code_commit="c", model_revision="m",
                  batch_size=1, check_gpu=lambda: None)
    assert broken.read_text(encoding="utf-8") == '{"partial":'
    assert json.loads((tmp_path / "000000.000000.0001.json").read_text())["choice"] == "Y"


def test_missing_or_nonfinite_logits_fail_closed(tmp_path):
    histories, _ = prepare_histories(items()[:1])
    class Missing:
        def read_next_logits(self, requests):
            return [{}]
    with pytest.raises(ValueError, match="missing"):
        run_histories(histories, Tokenizer(), Missing(), tmp_path, run_id="r", code_commit="c", model_revision="m",
                      batch_size=1, check_gpu=lambda: None)
    assert not list(tmp_path.glob("*.json"))

    class Nonfinite:
        def read_next_logits(self, requests):
            return [{token: float("nan") for token in requests[0]["choice_token_ids"]}]

    with pytest.raises(ValueError, match="nonfinite"):
        run_histories(histories, Tokenizer(), Nonfinite(), tmp_path, run_id="r", code_commit="c", model_revision="m",
                      batch_size=1, check_gpu=lambda: None)
    assert not list(tmp_path.glob("*.json"))


def test_checkpoint_gap_is_rejected(tmp_path):
    histories, _ = prepare_histories(items()[:1])
    run_histories(histories, Tokenizer(), Reader(), tmp_path, run_id="r", code_commit="c", model_revision="m",
                  batch_size=1, check_gpu=lambda: None)
    # Simulate a missing earlier record without deleting or editing a checkpoint.
    later = tmp_path / "later"
    later.mkdir()
    (later / "000000.000001.0000.json").write_bytes((tmp_path / "000000.000001.0000.json").read_bytes())
    with pytest.raises(ValueError, match="chronological"):
        load_checkpoints(later, histories, "r", "c", "m")

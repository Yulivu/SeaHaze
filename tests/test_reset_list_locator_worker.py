from types import SimpleNamespace

import pytest

from scripts.reset_list_locator_worker import detector_keys, locator_keys, predict, predict_all, stage_keys
from seahaze.reset.private_checkpoints import Checkpoints, digest


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert add_generation_prompt and enable_thinking is False
        text = "|".join(f'{m["role"]}:{m["content"]}' for m in messages) + "|assistant:"
        return self.encode(text, add_special_tokens=False) if tokenize else text


class Reader:
    def __init__(self):
        self.calls = 0

    def read_next_logits(self, requests):
        self.calls += len(requests)
        return [{token: float(token % 7) for token in request["choice_token_ids"]} for request in requests]


def messages():
    return [{"role": "system", "content": "role"}, {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ack"}, {"role": "user", "content": "second"},
            {"role": "assistant", "content": "ack"}, {"role": "user", "content": "third"},
            {"role": "assistant", "content": "ack"}, {"role": "user", "content": "probe"}]


def test_real_forward_interface_replays_checkpoints(tmp_path):
    data, reader = messages(), Reader()
    with Checkpoints(tmp_path / "d", {"model": "a"}, detector_keys(data)) as detector:
        with Checkpoints(tmp_path / "l", {"model": "a"}, locator_keys(data)) as locator:
            pair = predict(data, Tokenizer(), reader, detector, locator)
            assert pair["old_index"] in {1, 3} and pair["update_index"] in {3, 5}
            assert reader.calls == 5
            assert predict(data, Tokenizer(), reader, detector, locator) == pair
            assert reader.calls == 5


def test_non_roundtrip_template_fails_closed(tmp_path):
    class Broken(Tokenizer):
        all_special_ids = [1]

        def decode(self, ids, *, skip_special_tokens):
            return "?"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking,
                                continue_final_message=False):
            if not add_generation_prompt:
                assert continue_final_message
                return [2, 3]
            value = super().apply_chat_template(messages, tokenize=tokenize,
                                                add_generation_prompt=add_generation_prompt,
                                                enable_thinking=enable_thinking)
            return value + [99] if tokenize else value

    data = messages()
    with Checkpoints(tmp_path / "d", {"model": "a"}, detector_keys(data)) as detector:
        with Checkpoints(tmp_path / "l", {"model": "a"}, locator_keys(data)) as locator:
            with pytest.raises(ValueError, match="native template"):
                predict(data, Broken(), Reader(), detector, locator)


def test_native_non_roundtrip_choice_tokens(tmp_path):
    class Native(Tokenizer):
        all_special_ids = [1]

        def decode(self, ids, *, skip_special_tokens):
            return chr(ids[0])

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking,
                                continue_final_message=False):
            if not add_generation_prompt:
                assert continue_final_message and messages[-1]["role"] == "assistant"
                prefix = super().apply_chat_template(messages[:-1], tokenize=True,
                                                     add_generation_prompt=True, enable_thinking=False)
                return SimpleNamespace(input_ids=prefix + [99, ord(messages[-1]["content"])])
            value = super().apply_chat_template(messages, tokenize=tokenize,
                                                add_generation_prompt=True, enable_thinking=False)
            return value + [99] if tokenize else value

    data = messages()
    with Checkpoints(tmp_path / "d", {"model": "a"}, detector_keys(data)) as detector:
        with Checkpoints(tmp_path / "l", {"model": "a"}, locator_keys(data)) as locator:
            pair = predict(data, Native(), Reader(), detector, locator)
            assert pair["old_index"] in {1, 3}


def test_all_items_share_history_work_and_freeze_crossfit(tmp_path):
    items = [{"item_id": f"{base}-{op}", "base_id": base, "operation": op, "messages": messages()}
             for base in ("a", "b", "c", "d") for op in ("revise", "mention")]
    detector_keys_all, locator_keys_all = stage_keys(items)
    identity = {"input_sha256": digest(items)}
    reader = Reader()
    with Checkpoints(tmp_path / "d", identity, detector_keys_all) as detector:
        with Checkpoints(tmp_path / "l", identity, locator_keys_all) as locator:
            frozen = predict_all(items, Tokenizer(), reader, detector, locator)
            assert len(frozen) == 8 and reader.calls == 5
            assert predict_all(items, Tokenizer(), reader, detector, locator) == frozen
            assert reader.calls == 5
            for row in frozen:
                assert row["fold"] in (0, 1)
                assert all(other["fold"] == row["fold"] for other in frozen
                           if other["base_id"] == row["base_id"])


def test_all_histories_load_checkpoint_rows_once_per_store(tmp_path, monkeypatch):
    items = []
    for base in ("a", "b", "c", "d"):
        history = messages()
        history[1]["content"] += base
        items.extend({"item_id": f"{base}-{op}", "base_id": base, "operation": op, "messages": history}
                     for op in ("revise", "mention"))
    detector_keys_all, locator_keys_all = stage_keys(items)
    identity = {"input_sha256": digest(items)}
    reader, counts = Reader(), {"detector": 0, "locator": 0}
    with Checkpoints(tmp_path / "d", identity, detector_keys_all) as detector:
        with Checkpoints(tmp_path / "l", identity, locator_keys_all) as locator:
            for name, store in (("detector", detector), ("locator", locator)):
                original = store.load

                def counted(original=original, name=name):
                    counts[name] += 1
                    return original()

                monkeypatch.setattr(store, "load", counted)
            frozen = predict_all(items, Tokenizer(), reader, detector, locator)
            assert len(frozen) == 8 and reader.calls == 20
            assert counts == {"detector": 1, "locator": 1}
            assert predict_all(items, Tokenizer(), reader, detector, locator) == frozen
            assert reader.calls == 20 and counts == {"detector": 2, "locator": 2}

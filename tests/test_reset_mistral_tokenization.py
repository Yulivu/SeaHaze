from types import SimpleNamespace

import pytest

from scripts.reset_mistral_tokenization import prepare_messages
from seahaze.reset.p7_action_span import action_token_span


class ByteModel:
    def decode_single_token_bytes(self, token):
        return bytes([token])


class Tokenizer:
    def __init__(self):
        self.tokenizer = SimpleNamespace(instruct_tokenizer=SimpleNamespace(
            tokenizer=SimpleNamespace(num_special_tokens=1000, _model=ByteModel())))

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["tokenize"] is True
        result, previous = [1], None
        for message in messages:
            role, text = message["role"], message["content"]
            if role == previous == "user":
                result.extend(1000 + x for x in b"\n\n")
            else:
                result.append(2)
            if role == "assistant":
                text = text.strip()
            result.extend(1000 + x for x in text.encode())
            previous = role
        return result + [3]


def test_native_tokens_exact_spans_unicode_and_merged_users():
    tokenizer = Tokenizer()
    messages = [{"role": "system", "content": "x" * 100},
                {"role": "user", "content": 'When I greet you, call me "friend".'},
                {"role": "assistant", "content": " Okay.  "},
                {"role": "user", "content": "café 🚀"},
                {"role": "user", "content": "Hello!"}]
    result = prepare_messages(tokenizer, messages, preserve_thinking=False)
    assert result["full_ids"] == tokenizer.apply_chat_template(messages, tokenize=True)
    assert result["prefix_ids"] + result["tail_ids"] == result["full_ids"]
    for message, (start, end) in zip(messages, result["message_char_spans"], strict=True):
        assert result["full_text"][start:end] == message["content"].strip()
    item = {"reset_type": "T2", "setting": {"old_value": "friend"},
            "positions": {"setting_message_index": 1}}
    start, end = action_token_span(item, result)
    assert bytes(x - 1000 for x in result["full_ids"][start:end]).decode() == 'call me "friend".'


def test_native_content_mismatch_fails_closed():
    class Changed(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            changed = [dict(message) for message in messages]
            changed[-1]["content"] = "different"
            return super().apply_chat_template(changed, **kwargs)

    with pytest.raises(ValueError, match="cannot be aligned"):
        prepare_messages(Changed(), [{"role": "system", "content": "x" * 100},
                                     {"role": "user", "content": "original"}])

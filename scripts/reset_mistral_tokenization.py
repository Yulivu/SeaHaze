"""Native Mistral chat tokens with verified character and message spans.

MistralCommonBackend's rendered text is not round-trip safe.  Never tokenize
that text as a substitute for the native chat-token sequence.
"""

from __future__ import annotations

from scripts import s16_attention as s16


def prepare_messages(tokenizer, messages, *, target_index=None, preserve_thinking=None):
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("Mistral prompt must end in a user message")
    tekken = tokenizer.tokenizer.instruct_tokenizer.tokenizer
    special = int(tekken.num_special_tokens)
    ids = s16._as_ids(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        preserve_thinking=preserve_thinking,
    ))
    if len(ids) + 256 > s16.MAX_MODEL_LEN:
        raise ValueError("Mistral prompt exceeds context")
    offsets = [(0, 0)] * len(ids)
    char_spans, token_spans = [], []
    text_parts = []
    text_length = 0
    message_index = 0
    index = 0
    while index < len(ids):
        if ids[index] < special:
            index += 1
            continue
        start = index
        while index < len(ids) and ids[index] >= special:
            index += 1
        pieces = [tekken._model.decode_single_token_bytes(token - special) for token in ids[start:index]]
        raw = b"".join(pieces)
        block = raw.decode("utf-8", errors="strict")
        byte_chars = [number for number, char in enumerate(block) for _ in char.encode("utf-8")]
        if len(byte_chars) != len(raw):
            raise ValueError("Mistral token bytes do not map to characters")
        byte_pos = 0
        for token_index, piece in enumerate(pieces, start):
            if not piece:
                raise ValueError("empty Mistral token byte sequence")
            offsets[token_index] = (text_length + byte_chars[byte_pos],
                                    text_length + byte_chars[byte_pos + len(piece) - 1] + 1)
            byte_pos += len(piece)

        cursor = 0
        while cursor < len(block) and block[cursor:].strip():
            if message_index >= len(messages):
                raise ValueError("native Mistral chat contains extra content")
            message = messages[message_index]
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty Mistral message")
            alternatives = [content]
            if message.get("role") == "assistant" and content.strip() != content:
                alternatives.append(content.strip())
            match = None
            for candidate in alternatives:
                position = block.find(candidate, cursor)
                if position >= 0 and not block[cursor:position].strip():
                    match = (position, position + len(candidate))
                    break
            if match is None:
                raise ValueError("native Mistral message content cannot be aligned")
            low, high = (text_length + match[0], text_length + match[1])
            token_span = s16._token_span_for_char_range(offsets[start:index], low, high)
            token_span = (start + token_span[0], start + token_span[1])
            if token_spans and token_span[0] < token_spans[-1][1]:
                raise ValueError("native Mistral messages overlap in token space")
            char_spans.append((low, high))
            token_spans.append(token_span)
            cursor = match[1]
            message_index += 1
        text_parts.append(block + "\0")
        text_length += len(block) + 1
    if message_index != len(messages):
        raise ValueError("native Mistral message coverage mismatch")
    delimiter_token = token_spans[-1][0]
    # Include the adjacent message-boundary special token when present.
    if delimiter_token > 0 and ids[delimiter_token - 1] < special:
        delimiter_token -= 1
    alignment = s16.SPLIT_ALIGNMENT_TOKENS
    split = alignment * (delimiter_token // alignment)
    if not split or split >= len(ids):
        raise ValueError("Mistral prefix/tail split is empty")
    if target_index is not None and not 0 <= target_index < len(messages) - 1:
        raise ValueError("invalid Mistral target position")
    return {"messages": messages, "full_text": "".join(text_parts), "full_ids": ids,
            "offsets": offsets, "message_char_spans": char_spans, "message_token_spans": token_spans,
            "prefix_ids": ids[:split], "tail_ids": ids[split:], "split_index": split,
            "delimiter_char": char_spans[-1][0], "delimiter_token_index": delimiter_token,
            "target_span": None if target_index is None else token_spans[target_index]}

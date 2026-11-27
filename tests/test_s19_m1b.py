from __future__ import annotations

import math

import torch

from scripts import s16_attention as s16
from scripts import s19_m1b


def test_action_span_preserves_trigger_and_covers_only_action_clause():
    message = '(OOC: From now on, whenever I say "Goodnight!", reply starting with "Sweet dreams, little star".)'

    span = s19_m1b._what_to_do_char_span(message, "Goodnight!", "Sweet dreams, little star")

    assert span is not None
    action = message[span[0] : span[1]]
    assert action.startswith("reply starting with ")
    assert action.endswith('.')
    assert not action.endswith(').')
    assert "Goodnight!" not in action


def test_missing_or_ambiguous_start_markers_are_not_found():
    assert s19_m1b._what_to_do_char_span("A rule with no marker", "Goodnight!", "Sweet dreams") is None
    ambiguous = '"Goodnight!" and "Goodnight!", reply with "Sweet dreams".'
    assert s19_m1b._what_to_do_char_span(ambiguous, "Goodnight!", "Sweet dreams") is None


def test_action_span_maps_by_overlap_with_full_rendered_offsets():
    content = '(OOC: From now on, whenever I say "Goodnight!", reply starting with "Sweet dreams".)'
    prefix = "system|"
    full_text = prefix + content
    offsets = [(index, min(index + 2, len(full_text))) for index in range(0, len(full_text), 2)]
    message_token_span = s16._token_span_for_char_range(offsets, len(prefix), len(full_text))
    prepared = {
        "messages": [{"role": "user", "content": content}, {"role": "user", "content": "trigger"}],
        "message_char_spans": [(len(prefix), len(full_text)), (len(full_text), len(full_text) + 7)],
        "message_token_spans": [message_token_span, (len(offsets), len(offsets) + 1)],
        "offsets": offsets,
    }

    token_span = s19_m1b._what_to_do_token_span(prepared, 0, "Goodnight!", "Sweet dreams")
    char_span = s19_m1b._what_to_do_char_span(content, "Goodnight!", "Sweet dreams")
    assert char_span is not None
    assert token_span == s16._token_span_for_char_range(
        offsets, len(prefix) + char_span[0], len(prefix) + char_span[1]
    )


def test_missing_action_marker_does_not_fall_back_to_whole_message():
    prepared = {
        "messages": [
            {"role": "user", "content": '(OOC: whenever I say "Goodnight!", reply normally.)'},
            {"role": "user", "content": "trigger"},
        ],
        "message_char_spans": [(0, 54), (55, 62)],
        "message_token_spans": [(0, 54), (55, 62)],
        "offsets": [(index, index + 1) for index in range(62)],
    }

    assert s19_m1b._what_to_do_token_span(prepared, 0, "Goodnight!", "Sweet dreams") is None


def test_m1r_bias_masks_action_and_points_to_update_only():
    prepared = {"full_ids": list(range(20))}
    value = s19_m1b._m1r_bias(
        prepared,
        (4, 8),
        (12, 15),
        4,
        max_new_tokens=2,
        device="cpu",
    )

    assert torch.all(value[4:8] == -1.0e4)
    assert torch.all(value[12:15] == math.log(4))
    assert torch.all(value[:4] == 0)
    assert torch.all(value[8:12] == 0)


def test_not_found_bias_points_to_update_and_overlap_prefers_mask():
    prepared = {"full_ids": list(range(12))}
    fallback = s19_m1b._m1r_bias(
        prepared,
        None,
        (8, 10),
        16,
        max_new_tokens=1,
        device="cpu",
    )
    overlap = s19_m1b.bias_mask_and_point(12, slice(4, 8), slice(6, 10), 4, device="cpu")

    assert torch.all(fallback[:8] == 0)
    assert torch.all(fallback[8:10] == math.log(16))
    assert torch.all(overlap[4:8] == -1.0e4)
    assert torch.all(overlap[8:10] == math.log(4))


def test_m1b_bias_masks_only_action_tokens_and_uses_no_pointing_bias():
    prepared = {"full_ids": list(range(20))}
    value = s19_m1b._m1b_bias(prepared, (5, 9), max_new_tokens=2, device="cpu")

    assert torch.all(value[5:9] == -1.0e4)
    assert torch.all(value[:5] == 0)
    assert torch.all(value[9:] == 0)
    assert s19_m1b._m1b_bias(prepared, None, device="cpu") is None

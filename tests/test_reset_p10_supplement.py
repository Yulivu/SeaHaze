import json
from types import SimpleNamespace

import pytest
import torch

from scripts.reset_p10_diagnostic import _append
from scripts.reset_p10_supplement import (
    capture_core,
    capture_dev,
    freeze_heads,
    graph_users,
    message_content_spans,
    write_report,
)
from seahaze.reset.p9_data import HistoryRecord, SettingEvent
from seahaze.reset.p10_supplement import (
    choice_probabilities,
    excess_scores,
    ranked_targets,
)
from seahaze.reset.version_flow import excess_vector


def test_headwise_excess_matches_original_even_median():
    raw = {
        0: {},
        1: {0: 0.2},
        2: {0: 0.6, 1: 0.3},
        3: {0: 0.4, 1: 0.1, 2: 0.2},
    }
    matrix = torch.zeros(2, 4, 4, dtype=torch.float64)
    for source, targets in raw.items():
        for target, value in targets.items():
            matrix[0, source, target] = value
            matrix[1, source, target] = value * 2
    expected = excess_vector(raw, 2, range(4))
    result = excess_scores(matrix, 2)
    assert result[0].tolist() == pytest.approx(list(expected.values()))
    assert result[1].tolist() == pytest.approx([2 * v for v in expected.values()])


def test_ranked_targets_respects_ties_and_zero_edges():
    values = torch.tensor([[0.2, 0.2, 0.0], [0.0, 0.0, 0.0]])
    assert ranked_targets(values).tolist() == [[0, 1, -1], [-1, -1, -1]]


def test_choice_probability_includes_the_whole_vocabulary():
    logits = torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    lam, mass = choice_probabilities(logits, [0, 1], [2])
    assert lam == pytest.approx(0.5)
    assert mass == pytest.approx(0.6)


def test_core_freeze_and_dev_report(tmp_path):
    event = SettingEvent("s", "T1", "revise", "L0", 0, 1)
    messages = tuple({"role": "user", "content": "x"} for _ in range(3))
    history = HistoryRecord("h", "base", messages, (0, 1, 2), (0,), (event,), ())
    matrix = torch.zeros(10, 3, 3, dtype=torch.float64)
    matrix[:, 1, 0] = 0.5
    matrix[:, 2, 0] = 0.1
    heads = [(layer, 0) for layer in range(10)]
    core_row = capture_core(history, matrix, heads)
    args = SimpleNamespace(out=tmp_path, prior_lambda=tmp_path / "prior.jsonl")
    _append(tmp_path / "core_rows_private.jsonl", core_row)
    freeze_heads(args, [history])
    freeze_heads(args, [history])
    selection = json.loads((tmp_path / "selected_heads.json").read_text())
    assert selection["selected_heads"] == [[layer, 0] for layer in range(8)]
    probabilities = {
        0: {"lambda": 0.1, "yes_no_mass": 0.8},
        1: {"lambda": 0.6, "yes_no_mass": 0.7},
        2: {"lambda": 0.2, "yes_no_mass": 0.3},
    }
    dev_row = capture_dev(history, matrix[:8], probabilities, {
        "r_count": 1, "history_bucket": "8K",
    })
    _append(tmp_path / "dev_rows_private.jsonl", dev_row)
    for index, values in probabilities.items():
        _append(args.prior_lambda, {
            "history_id": "h", "message_index": index, "lambda": values["lambda"],
        })
    write_report(args, [history])
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["G1"]["all"]["top1_recall"] == 1
    assert report["G1"]["all"]["top3_recall"] == 1
    assert report["G2"]["auc_update_vs_mention_ordinary"] == 1
    assert report["G2"]["yes_no_mass_below_0_5"] == 1
    assert report["G2"]["prior_lambda_absolute_difference"]["p90"] == 0


def test_empty_user_keeps_its_turn_but_not_a_content_attention_node():
    messages = (
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": " "},
        {"role": "assistant", "content": "next"},
        {"role": "user", "content": "hello"},
    )
    text = (
        "<|im_start|>assistant\nok<|im_end|>\n"
        "<|im_start|>user\n<|im_end|>\n"
        "<|im_start|>assistant\nnext<|im_end|>\n"
        "<|im_start|>user\nhello<|im_end|>\n"
    )
    offsets = [(i, i + 1) for i in range(len(text))]
    spans, token_spans = message_content_spans(messages, text, offsets)
    assert spans[1][0] == text.index("<|im_start|>user\n") + len("<|im_start|>user\n")
    assert token_spans[1] == (0, 0)
    history = HistoryRecord("h", "base", messages, (1, 3), (), (), ())
    assert graph_users(history) == [3]


def test_single_character_is_not_matched_in_a_template_marker():
    messages = (
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "i"},
    )
    text = "<|im_start|>assistant\nok<|im_end|>\n<|im_start|>user\ni<|im_end|>\n"
    offsets = [(i, i + 1) for i in range(len(text))]
    spans, token_spans = message_content_spans(messages, text, offsets)
    content_start = text.index("\ni<|im_end|>") + 1
    assert spans[1] == (content_start, content_start + 1)
    assert token_spans[1] == (content_start, content_start + 1)

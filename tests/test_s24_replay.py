from __future__ import annotations

import torch

from scripts.s24_replay import build_d16_links, dependence, pick_theta, replay


def _rule(index, action, msg, update):
    return {
        "rule_index": index,
        "update_index": index + 10,
        "action": action,
        "msg": msg,
        "update": update,
    }


def test_dependence_uses_largest_positive_delta_or_zero():
    none = torch.tensor([1.0, 2.0, 3.0])
    assert dependence(none, torch.tensor([0.5, 2.4, 2.0])) == 0.40000009536743164
    assert dependence(none, torch.tensor([0.5, 1.0, 2.0])) == 0.0


def test_pick_theta_has_exactly_ten_strictly_above():
    negatives = list(range(201))
    theta = pick_theta(negatives, max_fire=10)
    assert sum(value > theta for value in negatives) == 10
    tied = [1.0] * 201
    tied_theta = pick_theta(tied)
    assert sum(value > tied_theta for value in tied) <= 10


class _FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class _FakeModel:
    def __init__(self, logits):
        self.logits = logits
        self.inputs = []

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        self.inputs.append(input_ids)
        return _FakeOutput(self.logits)


def test_replay_nll_uses_the_token_before_each_draft_token():
    # Tail length 2, draft length 2. Row 1 predicts draft[0], row 2 predicts draft[1].
    logits = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    model = _FakeModel(logits)
    nll, hit = replay(model, None, torch.tensor([[1, 2]]), [1, 0])
    expected = -torch.log_softmax(logits[0, 1:3], dim=-1)
    assert torch.allclose(nll, torch.tensor([
        expected[0, 1],
        expected[1, 0],
    ]), atol=1e-5)
    assert hit.tolist() == [True, True]


def test_d16_uses_b1_when_no_rule_exceeds_theta():
    rules = [
        _rule(1, [1], [1, 2], [11, 12]),
        _rule(3, [3], [3, 4], [13, 14]),
    ]
    links, winner = build_d16_links(rules, [0.2, 0.1], theta=0.5, device="cpu")
    assert winner is None
    assert all(float(link["g"]) == 1.0 for link in links)
    assert all(link["move"].tolist()[0] == 1 for link in links[:1])


def test_d16_uses_l16_only_for_largest_rule():
    rules = [
        _rule(1, [1], [1, 2], [11, 12]),
        _rule(3, [3], [3, 4], [13, 14]),
    ]
    links, winner = build_d16_links(rules, [0.2, 0.9], theta=0.5, device="cpu")
    assert winner == 1
    assert float(links[0]["g"]) == 1.0
    assert float(links[1]["g"]) == 16.0

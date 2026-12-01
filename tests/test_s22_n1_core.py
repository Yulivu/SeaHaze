from __future__ import annotations

from scripts.s22_link2 import make_links2
from scripts.s22_n1_core import make_links3, overlap_tokens


def _kwargs(**overrides):
    value = {
        "edges": [("T", "U")],
        "what_idx": {"T": [2]},
        "msg_idx": {"T": [1, 2, 3], "U": [5, 6]},
        "order": {"T": 0, "U": 1},
        "shape": "L",
        "g": 1.0,
        "gate": "const",
        "device": "cpu",
    }
    value.update(overrides)
    return value


def test_no_new_idx_matches_make_links2():
    old = make_links2(**_kwargs())
    new = make_links3(**_kwargs())
    assert len(new) == len(old)
    for actual, expected in zip(new, old, strict=True):
        assert actual["g"] == expected["g"]
        for key in ("move", "copy", "new"):
            assert actual[key].tolist() == expected[key].tolist()


def test_new_idx_uses_only_given_update_tokens():
    links = make_links3(**_kwargs(new_idx={"U": [6]}))
    assert links[0]["new"].tolist() == [6]
    assert links[0]["move"].tolist() == [2]


def test_without_new_idx_uses_whole_update():
    make_links3(**_kwargs(new_idx={"U": [6]}))
    other = make_links3(**_kwargs())
    assert other[0]["new"].tolist() == [5, 6]


def test_chain_updates_point_to_all_tokens_of_final_update():
    links = make_links3(
        **_kwargs(
            edges=[("T", "U1"), ("U1", "U2")],
            what_idx={"T": [2], "U1": [5]},
            msg_idx={"T": [1, 2, 3], "U1": [5, 6], "U2": [8, 9]},
            order={"T": 0, "U1": 1, "U2": 2},
            new_idx={"U1": [6], "U2": [9]},
        )
    )
    assert links[0]["new"].tolist() == [9]


def test_overlap_tokens_includes_mid_token_and_all_occurrences():
    offsets = [(0, 2), (3, 5), (6, 9), (10, 12), (13, 16)]
    assert overlap_tokens(offsets, [(1, 4), (11, 16)]) == [0, 1, 3, 4]

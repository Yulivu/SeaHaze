from __future__ import annotations

from scripts.s22_chain_filter import chain_filter


def test_chain_filter_drops_edge_whose_parent_has_older_edge():
    assert chain_filter({("T", "U"), ("U", "X")}) == {("T", "U")}


def test_chain_filter_keeps_shared_parent_edges():
    assert chain_filter({("T", "U1"), ("T", "U2"), ("U1", "U2")}) == {
        ("T", "U1"),
        ("T", "U2"),
        ("U1", "U2"),
    }


def test_chain_filter_keeps_single_edge():
    assert chain_filter({("T", "U")}) == {("T", "U")}

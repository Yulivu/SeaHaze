from scripts.reset_p4_main import _random_links


def test_random_links_preserve_rule_count_and_old_width():
    prepared = {
        "messages": [
            {"role": "user", "content": "u0"},
            {"role": "assistant", "content": "a0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "probe"},
        ],
        "message_token_spans": [(0, 2), (2, 3), (3, 5), (5, 6), (6, 8), (8, 9), (9, 10)],
    }
    links = _random_links(
        prepared,
        [{"target_index": 0}, {"target_index": 2}],
        20261209,
        given=True,
        device="cpu",
    )

    assert len(links) == 2
    assert all(len(link["old"]) == 2 for link in links)
    assert all(len(link["new"]) > 0 for link in links)

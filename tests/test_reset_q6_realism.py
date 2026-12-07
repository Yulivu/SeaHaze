from scripts.reset_q6_realism import _split_base_ids


def test_split_base_ids_is_deterministic_and_disjoint():
    values = {str(index) for index in range(20)}

    train, test = _split_base_ids(values, 0.3, 20261207)
    train_again, test_again = _split_base_ids(values, 0.3, 20261207)

    assert (train, test) == (train_again, test_again)
    assert not train & test
    assert train | test == values
    assert len(test) == 6


def test_split_base_ids_keeps_at_least_one_training_group():
    train, test = _split_base_ids({"a", "b"}, 0.9, 1)

    assert len(train) == 1
    assert len(test) == 1

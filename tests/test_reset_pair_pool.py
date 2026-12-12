import math

import pytest

from scripts.reset_pair_pool import normalized_scores, pair_prompt, pool_from_rows


def test_pool_limits_and_order_only_earlier_messages():
    rows = [{"index": i, "p_y": (i + 1) / 11, "p_x": (10 - i) / 11} for i in range(10)]
    pairs = pool_from_rows(rows, limit=3)
    assert len(pairs) == 9
    assert all(i < j for i, j in pairs)
    assert set(j for _, j in pairs) == {7, 8, 9}
    assert (6, 9) in pairs and (0, 9) not in pairs


def test_pool_rejects_duplicate_indices():
    rows = [{"index": 1, "p_y": .5, "p_x": .5}] * 2
    with pytest.raises(ValueError):
        pool_from_rows(rows)


def test_four_choice_normalization_and_prompt():
    result = normalized_scores({1: -1., 2: -2., 3: -3., 4: -4.}, [1, 2, 3, 4])
    assert math.isclose(sum(result), 1)
    assert result == sorted(result, reverse=True)
    prompt = pair_prompt('old', 'new')
    assert len(prompt) == 1 and prompt[0]['role'] == 'user'
    assert 'old' in prompt[0]['content'] and 'new' in prompt[0]['content']

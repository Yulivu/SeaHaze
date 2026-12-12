import pytest

from scripts.reset_pair_pool import pool_from_rows
from scripts.reset_pair_tie_audit import reverse_ties


def test_reverse_tie_policy_changes_only_tied_selection():
    rows = [{"index": i, "p_y": .5, "p_x": .5} for i in range(4)]
    assert pool_from_rows(rows, limit=2) == [(0, 1)]
    assert reverse_ties(rows, limit=2) == [(2, 3), (1, 3), (1, 2), (0, 2)]
    rows[3]["p_x"] = .1
    assert reverse_ties(rows, limit=1) == [(2, 3)]
    with pytest.raises(ValueError):
        reverse_ties(rows + [rows[0]])

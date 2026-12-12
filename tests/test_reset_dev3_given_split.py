from scripts import reset_dev3_given_backend as given
from scripts import reset_dev3_given_split as split


def test_merge_order_preserves_condition_prefix():
    rows = {(2, condition): condition for condition in reversed(given.CONDITIONS)}
    rows.update({(1, condition): condition for condition in reversed(given.CONDITIONS)})
    ordered = [key for key, _ in split.merge_order(rows)]
    assert ordered == [(index, condition) for index in (1, 2) for condition in given.CONDITIONS]

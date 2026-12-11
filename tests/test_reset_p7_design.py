import random

import pytest

from seahaze.reset.construction import sample_operations
from seahaze.reset.design import (
    P7_ALLOWED_OPERATIONS,
    filter_p7_rows,
    is_valid_p7_type_operation,
    is_valid_type_operation,
)
from seahaze.reset.types import Operation, ResetType

EXPECTED = {
    "T1": {"control", "keep", "revoke", "revise", "mention"},
    "T2": {"keep", "revoke", "revise", "mention"},
    "T3": {"keep", "revoke", "revise", "mention"},
    "T4": {"keep", "revoke", "mention"},
    "T5": {"keep", "revoke", "revise", "mention"},
    "T6": {"keep", "revoke", "mention"},
    "T7": set(),
    "T8": {"keep", "revoke", "revise", "mention"},
}


@pytest.mark.parametrize("reset_type", sorted(EXPECTED))
@pytest.mark.parametrize("operation", [operation.value for operation in Operation])
def test_every_matrix_cell(reset_type, operation):
    assert is_valid_p7_type_operation(reset_type, operation) == (operation in EXPECTED[reset_type])


def test_p7_sampling_respects_type_and_leaves_p5_frozen():
    assert is_valid_type_operation("T7", "keep")
    types = [ResetType.T1, ResetType.T2, ResetType.T3, ResetType.T4,
             ResetType.T5, ResetType.T6, ResetType.T8]
    rng = random.Random(3)
    for _ in range(200):
        operations = sample_operations(rng, len(types), reset_types=types)
        assert Operation.KEEP in operations
        assert all(op.value in P7_ALLOWED_OPERATIONS[kind.value] for kind, op in zip(types, operations, strict=True))
    with pytest.raises(ValueError, match="no legal"):
        sample_operations(rng, 1, reset_types=[ResetType.T7])
    with pytest.raises(ValueError, match="count"):
        sample_operations(rng, 2, reset_types=[ResetType.T1])


def test_scoring_filter_requires_explicit_invalid_opt_in():
    rows = [{"reset_type": "T1", "operation": "control"},
            {"reset_type": "T6", "operation": "revise"},
            {"reset_type": "T7", "operation": "keep"}]
    assert filter_p7_rows(rows) == [{**rows[0], "design_valid": 1}]
    assert [row["design_valid"] for row in filter_p7_rows(rows, include_invalid=True)] == [1, 0, 0]
    with pytest.raises(ValueError, match="disagrees"):
        filter_p7_rows([{**rows[1], "design_valid": 1}], include_invalid=True)

from __future__ import annotations

from scripts import s21_section7_merge as merge


def test_clean_merge_text_removes_thinking_and_trims():
    assert merge.clean_merge_text(" <think>hidden</think> CANCELLED \n") == "CANCELLED"


def test_chain_position_resumes_after_success_and_stops_after_cancel():
    chain = {"old_text": "T", "updates": ["U1", "U2", "U3"]}
    assert merge.chain_position(chain, []) == (0, "T")
    assert merge.chain_position(
        chain,
        [{"step": 0, "cancelled": False, "output_private": "M1"}],
    ) == (1, "M1")
    assert merge.chain_position(
        chain,
        [{"step": 1, "cancelled": True, "output_private": "CANCELLED"}],
    ) == (3, "CANCELLED")


def test_load_state_rejects_non_contiguous_steps(tmp_path):
    path = tmp_path / "merge.jsonl"
    path.write_text(
        '{"chain_id":"x","step":1,"cancelled":false,"output_private":"M"}\n',
        encoding="utf-8",
    )
    try:
        merge.load_state(path)
    except ValueError as error:
        assert "non-contiguous" in str(error)
    else:
        raise AssertionError("expected non-contiguous merge state to fail")

import pytest

from scripts import reset_dev_repair_generate as generation
from scripts import reset_dev_retry_generate as retry
from tests.test_reset_dev_repair_generate import provider, requests


def test_selects_only_pending_keys_and_retains_previous_failures():
    jobs = requests(4)
    shard_rows = [{(0, 0): {"failure_reason": None}, (1, 0): {"failure_reason": "old_present"}},
                  {(0, 0): {"failure_reason": "new_missing"}, (1, 0): {"failure_reason": None}}]
    pending = retry.pending_requests(jobs, shard_rows, expected=2, expected_blocked=0)
    assert [row["request_id"] for row in pending] == ["repair-1", "repair-2"]
    assert [row["prior_failures"] for row in pending] == [["new_missing"], ["old_present"]]
    with pytest.raises(ValueError, match="coverage"):
        retry.pending_requests(jobs, shard_rows, expected=3, expected_blocked=0)


def test_fixed_prompts_vary_and_still_stop_after_three_same_errors(tmp_path, monkeypatch):
    item = requests(1)[0]["item_private"]
    first = retry.revised_prompt(item, [], "old_present")
    second = retry.revised_prompt(item, [{"failure_reason": "old_present"}], "old_present")
    assert first != second
    assert "Additional constraint" in first[-1]["content"]
    monkeypatch.setattr(generation, "native_prompt_ids", lambda *args: [1, 2])
    calls = []

    def generate(_provider, batch):
        calls.append(batch)
        return [{"text": "old", "output_tokens": 1} for _ in batch]

    monkeypatch.setattr(generation, "native_generate", generate)
    with pytest.raises(RuntimeError, match="three identical"):
        generation.fill(requests(1), provider(), tmp_path, batch_items=1, check_gpu=lambda: None,
                        prompt_builder=lambda item, previous: retry.revised_prompt(item, previous, "old_present"))
    assert len(calls) == 3 and calls[0] != calls[1] != calls[2]


def test_missing_recorded_failure_stops_preparation():
    with pytest.raises(ValueError, match="no recorded failure"):
        retry.pending_requests(requests(1), [{}, {}], expected=1, expected_blocked=0)


def test_previously_stopped_event_is_excluded():
    rows = {(0, i): {"failure_reason": "old_present"} for i in range(3)}
    assert retry.pending_requests(requests(1), [rows, {}], expected=0, expected_blocked=1) == []


def test_historical_failure_streak_carries_into_new_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(generation, "native_prompt_ids", lambda *args: [1, 2])
    calls = []

    def generate(_provider, batch):
        calls.append(batch)
        return [{"text": "old", "output_tokens": 1} for _ in batch]

    monkeypatch.setattr(generation, "native_generate", generate)
    with pytest.raises(RuntimeError, match="three identical"):
        generation.fill(requests(1), provider(), tmp_path, batch_items=1, check_gpu=lambda: None,
                        prior_failures={0: ["old_present", "old_present"]})
    assert len(calls) == 1


def test_historical_attempt_limit_and_blocked_streak_fail_closed():
    jobs = requests(1)
    with pytest.raises(RuntimeError, match="three identical"):
        generation.check_attempt_limit({}, jobs, max_attempts=10,
                                       prior_failures={0: ["old_present"] * 3})
    with pytest.raises(RuntimeError, match="attempts exhausted"):
        generation.check_attempt_limit({}, jobs, max_attempts=10,
                                       prior_failures={0: ["old_present", "new_missing"] * 5})
    with pytest.raises(RuntimeError, match="attempts exhausted"):
        generation.check_attempt_limit({(0, 0): {"failure_reason": None}}, jobs, max_attempts=10,
                                       prior_failures={0: ["old_present", "new_missing"] * 5})

import pytest

from scripts.reset_locator_e2e import crossfit_predictions, history_jobs, map_prediction
from scripts.reset_pair_report import split_bases
from seahaze.reset.list_locator import option_probabilities, option_token_ids, summarize


def test_user_indices_and_probe_never_reach_locator():
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "old"},
                {"role": "assistant", "content": "response"}, {"role": "user", "content": "new"},
                {"role": "assistant", "content": "ack"}, {"role": "user", "content": "probe"}]
    jobs, indices = history_jobs(messages, {1: 0.9, 3: 0.1})
    assert indices == [1, 3]
    assert "probe" not in str(jobs)
    assert map_prediction({"old_index": 0, "update_index": 1, "confidence": 0.5}, indices) == {
        "old_index": 1, "update_index": 3, "confidence": 0.5}
    with pytest.raises(ValueError, match="coverage"):
        history_jobs(messages, {1: 0.9})
    with pytest.raises(ValueError, match="align"):
        history_jobs(messages, {1: float("nan"), 3: 0.1})


def test_crossfit_disjoint_and_no_gold():
    rows = [{"item_id": str(i), "base_id": str(i), "operation": "mention", "best": {"confidence": 0.2}}
            for i in range(8)]
    folds = split_bases(rows)
    for fold in (0, 1):
        first = next(row for row in rows if folds[row["base_id"]] == fold)
        first["operation"] = "revise"
        first["best"]["confidence"] = 0.9
    predictions = crossfit_predictions(rows)
    assert all(row["threshold"] == 0.9 for row in predictions)
    assert {row["base_id"] for row in predictions if row["fold"] == 0}.isdisjoint(
        row["base_id"] for row in predictions if row["fold"] == 1)
    rows[0]["focus_pair"] = [1, 2]
    with pytest.raises(ValueError, match="gold"):
        crossfit_predictions(rows)


def test_summarize_separates_keep_control_and_mention():
    rows = [{"operation": operation, "best": None, "accepted": True}
            for operation in ("keep", "mention", "control")]
    counts = summarize(rows)["all"]
    assert counts == {"keep": 1, "keep_false": 1, "mention": 1, "mention_false": 1,
                      "control": 1, "control_false": 1}


def test_contextual_choice_tokens_and_stable_probabilities():
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [ord(char) for char in text]

    tokens = option_token_ids(Tokenizer(), "assistant:", 2)
    assert tokens == [ord("1"), ord("2"), ord("0")]
    probs = option_probabilities({tokens[0]: 10000.0, tokens[1]: 9999.0, tokens[2]: 9998.0}, tokens)
    assert sum(probs) == pytest.approx(1)
    assert probs[0] > probs[1] > probs[2]
    with pytest.raises(ValueError, match="missing"):
        option_probabilities({tokens[0]: 1.0}, tokens)

    class MultiToken(Tokenizer):
        def encode(self, text, *, add_special_tokens):
            tokens = super().encode(text, add_special_tokens=add_special_tokens)
            return tokens + [42] if text.endswith("1") else tokens

    with pytest.raises(ValueError, match="single contextual"):
        option_token_ids(MultiToken(), "assistant:", 2)

import pytest

from seahaze.reset.p13_detector import Detector, choice_probabilities, choice_token_ids


def test_empty_state_only_yx_and_chronological_update():
    state = Detector()
    messages = [{"role": "system", "content": "role"}, {"role": "user", "content": "rule"},
                {"role": "assistant", "content": "ok"}, {"role": "user", "content": "change"}]
    assert state.options() == ("Y", "X")
    assert state.prompt(messages, 1)[0] == messages[0]
    assert state.observe(1, messages[1], {"Y": 0.8, "X": 0.2}) == "Y"
    assert state.options() == ("A", "Y", "X")
    assert state.observe(3, messages[3], {"A": 0.7, "Y": 0.1, "X": 0.2}) == "A"
    assert state.links == [{"setting_message_index": 1, "update_message_index": 3, "p": 0.7}]
    assert state.requests[0].latest == "change"
    with pytest.raises(ValueError, match="exactly"):
        state.observe(3, messages[3], {"Y": 0.5, "X": 0.5})


def test_choices_are_single_distinct_tokens_and_softmax():
    class Tokenizer:
        def encode(self, choice, add_special_tokens):
            assert not add_special_tokens
            return [ord(choice)]

    token_ids = choice_token_ids(Tokenizer())
    probs = choice_probabilities({token_ids['Y']: -1000, token_ids['X']: -1001}, ('Y', 'X'), token_ids)
    assert probs['Y'] == pytest.approx(0.7310586)
    assert sum(probs.values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="missing"):
        choice_probabilities({}, ('Y', 'X'), token_ids)


def test_maximum_request_count_records_overflow():
    state = Detector()
    for index in range(17):
        probs = {choice: float(choice == 'Y') for choice in state.options()}
        state.observe(index, {"role": "user", "content": "rule"}, probs)
    assert len(state.requests) == 16 and state.overflow == 1


def test_consecutive_user_turns_are_preserved_in_history():
    state = Detector()
    messages = [{"role": "system", "content": "role"}, {"role": "user", "content": "first"},
                {"role": "user", "content": "second"}]
    prompt = state.prompt(messages, 2)
    assert prompt[:2] == messages[:2]
    assert prompt[-1]["role"] == "user"

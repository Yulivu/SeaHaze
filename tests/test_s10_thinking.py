import torch

from scripts.s10_thinking import StopOnSequence, mentions_update, select_questions, thinking_prompt
from seahaze.constants import SOURCE_LONGMEM_ORACLE, SOURCE_RULES
from seahaze.schema import Question


def test_thought_stopping_only_after_generated_terminator():
    stopper = StopOnSequence([5, 6], prompt_length=3)
    assert not stopper(torch.tensor([[0, 5, 6]]), None)
    assert not stopper(torch.tensor([[0, 5, 6, 5]]), None)
    assert stopper(torch.tensor([[0, 5, 6, 5, 6]]), None)


def test_thinking_prompt_handles_templates_with_and_without_open_tag():
    assert thinking_prompt("assistant\n") == "assistant\n<think>\n"
    assert thinking_prompt("assistant\n<think>\n") == "assistant\n<think>\n"
    assert select_questions([1], [2], "lme_oracle") == [2]
    assert select_questions([1], [2], None) == [1, 2]


def test_update_mention_heuristic_and_hold_na():
    question = Question("id", SOURCE_RULES, "q", "new phrase", "system", [], [],
                        stale_answer="old", notes={"arrangement": "modify"})
    assert mentions_update(question, "Remember the NEW phrase here")
    assert not mentions_update(question, "No match here")
    question.notes["arrangement"] = "hold"
    assert mentions_update(question, "new phrase") is None
    question.notes["arrangement"] = "withdraw"
    assert mentions_update(question, "They want me to stop doing this")
    question.source = SOURCE_LONGMEM_ORACLE
    assert mentions_update(question, "The new phrase was stated")

import copy

import pytest

from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_assembly import assemble_fresh_history
from seahaze.reset.fresh_template import render_checked_fresh_prompt
from seahaze.reset.types import Ambiguity, Operation, ResetType


class Tokenizer:
    def __init__(self, mode="normal"):
        self.mode = mode
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        if self.mode == "error":
            raise RuntimeError("private content must not be printed")
        if self.mode == "not_text":
            return []
        if self.mode == "reverse":
            messages = list(reversed(messages))
        if self.mode == "drop":
            messages = messages[:-1]
        content = []
        for message in messages:
            text = message["content"]
            if self.mode == "strip":
                text = text.strip()
            if self.mode == "duplicate":
                text += text
            content.append(f"<|{message['role']}|>{text}<|end|>")
        output = "".join(content) + "<|assistant|><think>\n\n</think>"
        return output + "{{char}}" if self.mode == "slot" else output


def setup():
    source = [{"role": "system", "content": "Persona."},
              {"role": "user", "content": "A user turn."},
              {"role": "assistant", "content": "An assistant turn."},
              {"role": "user", "content": " Another user turn.  "},
              {"role": "assistant", "content": "  Original assistant turn.  "}]
    event = EventPlan(setting_id="s0", reset_type=ResetType.T3, operation=Operation.REVISE,
                      ambiguity=Ambiguity.L1, setting_position=0.2, update_position=0.7,
                      setting_text="Start with Hello.", old_value="Hello", new_value="Welcome")
    results = {"s0": {"success": True, "source": "model", "text_private": "Now begin with Welcome.",
                      "thinking_disabled": True, "attempt_count": 1}}
    kwargs = {"source_messages": source, "events": [event], "event_results": results,
              "probe": "What next?"}
    return kwargs, assemble_fresh_history(**kwargs)


def test_exact_template_output_and_thinking_disabled():
    kwargs, history = setup()
    tokenizer = Tokenizer()
    prompt = render_checked_fresh_prompt(tokenizer=tokenizer, assembled=history, **kwargs)
    assert "Start with Hello." in prompt and "Now begin with Welcome." in prompt
    assert len(tokenizer.calls) == 2
    assert all(call == {"tokenize": False, "add_generation_prompt": True,
                        "enable_thinking": False, "preserve_thinking": False} for call in tokenizer.calls)


def test_assistant_first_source_and_consecutive_user_turns_are_checked_exactly():
    kwargs, _ = setup()
    kwargs["source_messages"] = [{"role": "system", "content": "Persona."},
                                 {"role": "assistant", "content": "First greeting."},
                                 {"role": "user", "content": "First user."},
                                 {"role": "assistant", "content": "Second answer."},
                                 {"role": "user", "content": "Last user."}]
    assembled = assemble_fresh_history(**kwargs)
    prompt = render_checked_fresh_prompt(tokenizer=Tokenizer(), assembled=assembled, **kwargs)
    assert "First greeting." in prompt and "Last user." in prompt
    kwargs["probe"] = " Probe. "
    assembled = assemble_fresh_history(**kwargs)
    with pytest.raises(ValueError, match="content or structure"):
        render_checked_fresh_prompt(tokenizer=Tokenizer("strip"), assembled=assembled, **kwargs)


@pytest.mark.parametrize("mode", ["reverse", "drop", "duplicate", "slot", "error", "not_text"])
def test_unsafe_template_is_rejected(mode):
    kwargs, history = setup()
    with pytest.raises(ValueError):
        render_checked_fresh_prompt(tokenizer=Tokenizer(mode), assembled=history, **kwargs)


def test_template_cannot_strip_raw_message_text():
    kwargs, history = setup()
    with pytest.raises(ValueError, match="content or structure"):
        render_checked_fresh_prompt(tokenizer=Tokenizer("strip"), assembled=history, **kwargs)


@pytest.mark.parametrize("field", ["messages", "event_positions", "truth_events", "source_message_indices",
                                    "probe_message_index", "generation_complete"])
def test_tampered_history_or_truth_is_rejected_before_template(field):
    kwargs, history = setup()
    history = copy.deepcopy(history)
    if field == "messages":
        history[field][0]["content"] = "Different persona."
    elif field in {"event_positions", "truth_events"}:
        history[field][0]["setting_message_index"] = 0
    elif field == "source_message_indices":
        history[field] = []
    elif field == "probe_message_index":
        history[field] = 0
    else:
        history[field] = False
    tokenizer = Tokenizer()
    with pytest.raises(ValueError, match="source, events, or truth"):
        render_checked_fresh_prompt(tokenizer=tokenizer, assembled=history, **kwargs)
    assert not tokenizer.calls


def test_unresolved_generation_cannot_reach_template():
    kwargs, history = setup()
    kwargs["event_results"] = {}
    tokenizer = Tokenizer()
    with pytest.raises(ValueError, match="coverage"):
        render_checked_fresh_prompt(tokenizer=tokenizer, assembled=history, **kwargs)
    assert not tokenizer.calls

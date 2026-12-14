import math

import pytest

from scripts import reset_p4_main, s31_version
from scripts.reset_selected_v4 import generate


@pytest.fixture
def backend(monkeypatch):
    calls = []
    monkeypatch.setattr(s31_version, "make_link", lambda rule, ratio: {"predicted": rule, "r": ratio})

    def run(model, tokenizer, prepared, cache, eos, links, g, max_new, *, switches):
        calls.append({"links": links, "g": g, "max_new": max_new, "switches": switches})
        return "reply"

    monkeypatch.setattr(reset_p4_main, "_run_version", run)
    return calls


def prepared():
    return {"messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "old request"},
                         {"role": "assistant", "content": "ack"}, {"role": "user", "content": "later"},
                         {"role": "assistant", "content": "ack"}, {"role": "user", "content": "probe"}]}


@pytest.mark.parametrize("answer", ["UNKNOWN", "REPLACE", "unknown!", "", None])
def test_unknown_and_replace_keep_link_and_frozen_run_arguments(backend, answer):
    rule = {"rule_index": 1, "update_index": 3}
    prompts = []
    got = generate(None, None, prepared(), None, None, rule, 256, enable_revoke_switch=True,
                   classify=lambda prompt: (prompts.append(prompt), answer)[1])
    assert got == "reply" and len(prompts) == 1
    assert prompts[0].endswith("Reply with one word: CANCEL, REPLACE or UNKNOWN.")
    assert backend == [{"links": [{"predicted": rule, "r": math.exp(4)}], "g": 16,
                        "max_new": 256, "switches": None}]


def test_only_cancel_enables_switch_and_default_never_classifies(backend):
    rule = {"rule_index": 1, "update_index": 3}
    generate(None, None, prepared(), None, None, rule, 256, classify=lambda _: pytest.fail("unexpected request"))
    assert backend[-1]["switches"] is None
    generate(None, None, prepared(), None, None, rule, 256, enable_revoke_switch=True, classify=lambda _: "CANCEL")
    assert backend[-1]["switches"].revoke_suppress_only is True
    assert backend[-1]["links"][0]["operation"] == "revoke"
    generate(None, None, prepared(), None, None, None, 256, enable_revoke_switch=True,
             classify=lambda _: pytest.fail("no selected link"))
    assert backend[-1]["links"] == [] and backend[-1]["switches"] is None


def test_classifier_error_is_not_swallowed(backend):
    def fail(_):
        raise RuntimeError("classifier failure")
    with pytest.raises(RuntimeError, match="classifier failure"):
        generate(None, None, prepared(), None, None, {"rule_index": 1, "update_index": 3}, 256,
                 enable_revoke_switch=True, classify=fail)
    assert backend == []

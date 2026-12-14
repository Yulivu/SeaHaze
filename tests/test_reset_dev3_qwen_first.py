import json
import sys
from types import SimpleNamespace

from scripts import reset_dev3_qwen_first as entry


def test_two_stages_reuse_same_provider(monkeypatch):
    seen = []
    monkeypatch.setattr(sys, "argv", ["qwen-first", "--execute", "--selfcheck-args",
                                     json.dumps(["--model", "weights", "--execute"]), "--reissue-args",
                                     json.dumps(["--qwen-model", "weights", "--execute"])])
    monkeypatch.setattr(entry.reset_list_judge_selfcheck, "main",
                        lambda args, provider_factory: seen.append(provider_factory()))
    monkeypatch.setattr(entry.reset_dev3_reissue_run, "main",
                        lambda args, provider_factory: seen.append(provider_factory()))
    calls = []
    fake = SimpleNamespace(LocalRuntimeConfig=lambda **kwargs: kwargs,
                           VLLMTextProvider=lambda config: calls.append(config) or object())
    monkeypatch.setitem(sys.modules, "seahaze.reset.runner", fake)
    entry.main()
    assert len(calls) == 1 and seen[0] is seen[1]

"""P13 section-one changed-item backend on a separate attention interface."""

from __future__ import annotations

import copy
import math

from scripts import reset_p4_main as p4
from scripts import reset_p13_attention, reset_p13_decode, reset_p13_positions, s24_replay, s31_version
from scripts import s16_attention as s16
from seahaze.reset.p7_action_span import action_token_span

MAX_NEW = 256
CONDITIONS = ("none", "v4-given", "VS-inf-given", "SA-1", "SA-2", "SA-3",
              "SpotLight-0.1", "SpotLight-0.2", "SpotLight-0.3", "SpotLight-0.4",
              "fixed-0.1", "fixed-0.3", "replay-update", "replay-both")


def replay_messages(item, both):
    messages = copy.deepcopy(item["messages"])
    target, update = item["positions"]["setting_message_index"], item["positions"]["update_message_index"]
    if (not isinstance(target, int) or isinstance(target, bool) or not isinstance(update, int)
            or isinstance(update, bool) or not 0 <= target < update < len(messages) - 1
            or any(messages[index]["role"] != "user" for index in (target, update, len(messages) - 1))):
        raise ValueError("invalid P13 replay message positions")
    old, new = messages[target]["content"], messages[update]["content"]
    replay = f'(Earlier I said: "{old}" and later: "{new}")' if both else f'(Earlier I told you: "{new}")'
    messages[-1]["content"] = replay + "\n" + messages[-1]["content"]
    return messages


class Backend:
    def __init__(self, model_path):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.torch = torch
        name = reset_p13_attention.register()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(model_path), torch_dtype=torch.bfloat16, attn_implementation=name,
            low_cpu_mem_usage=True, local_files_only=True,
        )
        self.model.eval()
        self.model.to("cuda:0")
        self.structure = s16.inspect_structure(self.model)
        self.structure["transformers_version"] = transformers.__version__
        self.structure["torch_version"] = torch.__version__
        self.eos = s16._eos_ids(self.model, self.tokenizer)

    def prepare(self, item):
        if item["operation"] not in {"revoke", "revise"}:
            raise ValueError("P13 section-one changed backend requires a change")
        self.item = item
        self.base = p4.s17._prepare_messages(self.tokenizer, item["messages"], target_index=None,
                                              preserve_thinking=False)
        if len(self.base["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
            raise ValueError("P13 prompt exceeds generation context")
        reset_p13_positions.given_spec(item, self.base, "SA-1")
        target, update = item["positions"]["setting_message_index"], item["positions"]["update_message_index"]
        action = action_token_span(item, self.base)
        self.rule = {"rule_index": target, "update_index": update,
                     "action": list(range(*action)), "msg": list(range(*self.base["message_token_spans"][target])),
                     "update": list(range(*self.base["message_token_spans"][update]))}
        self.cache = p4.s22_f_run.s21_core.read_prefix(self.model, self.base["prefix_ids"])

    def generate(self, condition):
        if condition == "none":
            return reset_p13_decode.generate(self.model, self.tokenizer, self.base, self.cache, self.eos)
        if condition == "v4-given":
            link = s31_version.make_link(self.rule, math.exp(4))
            return p4._run_version(self.model, self.tokenizer, self.base, self.cache, self.eos, [link], 16, MAX_NEW)
        if condition == "VS-inf-given":
            link = s24_replay._rule_link(self.rule, "b", 1.0, "cuda:0")
            return p4._run_link(self.model, self.tokenizer, self.base, self.cache, self.eos, [link], MAX_NEW)
        if condition in {"SA-1", "SA-2", "SA-3", "fixed-0.1", "fixed-0.3"}:
            variant = "SA-2" if condition.startswith("fixed-") else condition
            target = float(condition.removeprefix("fixed-")) if condition.startswith("fixed-") else None
            spec = reset_p13_positions.given_spec(self.item, self.base, variant, fixed_target=target)
            return reset_p13_decode.generate(self.model, self.tokenizer, self.base, self.cache, self.eos, spec=spec)
        if condition.startswith("SpotLight-") and condition in CONDITIONS:
            change = reset_p13_positions.given_spec(self.item, self.base, "SA-1")["links"][0]["change"]
            spec = {"kind": "spotlight", "change": change, "psi": float(condition.removeprefix("SpotLight-"))}
            return reset_p13_decode.generate(self.model, self.tokenizer, self.base, self.cache, self.eos, spec=spec)
        if condition in {"replay-update", "replay-both"}:
            messages = replay_messages(self.item, condition == "replay-both")
            prepared = p4.s17._prepare_messages(self.tokenizer, messages, target_index=None, preserve_thinking=False)
            if len(prepared["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("P13 replay prompt exceeds generation context")
            cache = p4.s22_f_run.s21_core.read_prefix(self.model, prepared["prefix_ids"])
            return reset_p13_decode.generate(self.model, self.tokenizer, prepared, cache, self.eos)
        raise ValueError("unknown P13 condition")

    def finish_item(self):
        for name in ("cache", "base", "rule", "item"):
            if hasattr(self, name):
                delattr(self, name)
        self.torch.cuda.empty_cache()

    def close(self):
        s16._reset_ctx()
        del self.model
        self.torch.cuda.empty_cache()

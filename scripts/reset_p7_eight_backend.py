"""Eight-condition P7 backend with freshly mapped given action spans."""

from __future__ import annotations

import math

from scripts import reset_p4_main as p4
from scripts import s12_vsteer, s24_replay, s29_methods, s31_version
from scripts import s16_attention as s16
from scripts.reset_p7_hf_backend import HFBackend
from seahaze.reset.conditions import given_positions
from seahaze.reset.p7_action_span import action_token_span

MAX_NEW = 256
CONDITIONS = ("none", "latest", "v4-given", "v-steer-given-action", "VS-inf-given",
              "CICM-extended-given", "CICM-original-given", "InstABoost-given")


class EightBackend(HFBackend):
    def __init__(self, model_path, selection, ranking):
        super().__init__(model_path, selection, ranking)
        # These legacy decoders consult this process-local limit.
        s29_methods.MAX_NEW = MAX_NEW

    def prepare(self, item):
        self.item = item
        prepare = p4.s17._prepare_messages
        self.base = prepare(self.tokenizer, item["messages"], target_index=None, preserve_thinking=False)
        self.latest = prepare(self.tokenizer, p4._latest_messages(item), target_index=None, preserve_thinking=False)
        for prepared in (self.base, self.latest):
            if len(prepared["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("prompt plus generation budget exceeds context limit")
        self.base["_item_positions"] = item["positions"]
        self.rule = None
        if item["operation"] in {"revoke", "revise"}:
            positions = given_positions(item)
            target, update = positions["setting_message_index"], positions["update_message_index"]
            if (not isinstance(target, int) or isinstance(target, bool) or not isinstance(update, int)
                    or isinstance(update, bool) or not 0 <= target < update < len(item["messages"]) - 1
                    or item["messages"][update]["role"] != "user"):
                raise ValueError("invalid recorded focus positions")
            action = action_token_span(item, self.base)
            target_tokens = list(range(*self.base["message_token_spans"][target]))
            update_tokens = list(range(*self.base["message_token_spans"][update]))
            if not target_tokens or not update_tokens:
                raise ValueError("empty recorded focus span")
            self.rule = {"rule_index": target, "update_index": update, "msg": target_tokens,
                         "action": list(range(*action)), "update": update_tokens}
        read_prefix = p4.s22_f_run.s21_core.read_prefix
        self.base_cache = read_prefix(self.model, self.base["prefix_ids"])
        self.latest_cache = read_prefix(self.model, self.latest["prefix_ids"])
        self.logit_store = None

    def generate(self, condition):
        if condition in {"none", "latest"}:
            prepared, cache = (self.base, self.base_cache) if condition == "none" else (self.latest, self.latest_cache)
            return p4._run_link(self.model, self.tokenizer, prepared, cache, self.eos, [], MAX_NEW)
        if condition not in CONDITIONS or self.rule is None:
            raise ValueError("given intervention requires a recorded changed focus")
        if condition == "v4-given":
            link = s31_version.make_link(self.rule, math.exp(4))
            return p4._run_version(self.model, self.tokenizer, self.base, self.base_cache, self.eos,
                                   [link], 16, MAX_NEW)
        if condition == "v-steer-given-action":
            length = len(self.base["full_ids"])
            update = self.rule["update"]
            action = self.rule["action"]
            a_mask = s12_vsteer._span_mask(length, update[0], update[-1] + 1)
            b_mask = s12_vsteer._span_mask(length, action[0], action[-1] + 1)
            return s12_vsteer._vsteer_generate(
                self.model, self.tokenizer, self.base, self.selected_heads, a_mask, b_mask, self.eos, MAX_NEW,
            )
        if condition == "VS-inf-given":
            link = s24_replay._rule_link(self.rule, "b", 1.0, "cuda:0")
            return p4._run_link(self.model, self.tokenizer, self.base, self.base_cache, self.eos, [link], MAX_NEW)
        if condition in {"CICM-original-given", "CICM-extended-given"}:
            if self.logit_store is None:
                spans = s29_methods._capture_spans(self.base, [self.rule])
                self.logit_store = s29_methods._capture_logit_store(
                    self.model, self.base, spans, prefix_cache=self.base_cache,
                )
            original = condition == "CICM-original-given"
            bias = s29_methods._cicm_bias(
                prepared=self.base, rules=[self.rule], logit_store=self.logit_store, multiplier=8,
                selected_heads=self.original_heads if original else self.extended_heads, full_layers=self.full_layers,
            )
            return s29_methods._decode_cicm(self.model, self.tokenizer, self.base, bias, self.eos,
                                            base_cache=self.base_cache, last_only=original)
        bias = s29_methods._full_bias(self.base, [self.rule], 15)
        return s29_methods._decode_full(self.model, self.tokenizer, self.base, bias, self.eos)

    @staticmethod
    def copy_none(condition, item):
        return condition not in {"none", "latest"} and item["operation"] not in {"revoke", "revise"}

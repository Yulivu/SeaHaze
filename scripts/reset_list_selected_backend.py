"""HF behavior backend using only predicted links and automatic action spans."""

from __future__ import annotations

from scripts import reset_p13_backend as p13
from scripts import reset_p13_decode, s26_detect38, s29_methods
from scripts.reset_pair_selected_generate_split import selected_rule
from scripts.reset_selected_v4 import generate as generate_selected_v4

CONDITIONS = ("none", "v4-selected", "CICM-selected")


class SelectedBackend(p13.Backend):
    def __init__(self, model_path, *, model_family):
        if model_family not in {"qwen", "mistral"}:
            raise ValueError("explicit Qwen or Mistral model family required")
        super().__init__(model_path)
        try:
            self.model_family = model_family
            self.num_heads = int(self.structure["num_attention_heads"])
            self.full_layers = sorted(int(layer) for layer in p13.s16.CTX["full_layers"])
            if self.num_heads < 1 or not self.full_layers:
                raise ValueError("invalid full-attention layers or head count")
            self.heads = [(layer, head) for layer in self.full_layers for head in range(self.num_heads)]
            self.extended_heads = {layer: set(range(self.num_heads)) for layer in self.full_layers}
            s29_methods.MAX_NEW = p13.MAX_NEW
        except BaseException:
            self.close()
            raise

    def prepare(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"messages", "predicted_pair"}:
            raise ValueError("backend accepts messages and predicted pair only")
        messages, pair = payload["messages"], payload["predicted_pair"]
        if self.model_family == "mistral":
            from scripts.reset_mistral_tokenization import prepare_messages
        else:
            prepare_messages = p13.p4.s17._prepare_messages
        self.base = prepare_messages(self.tokenizer, messages, target_index=None, preserve_thinking=False)
        if len(self.base["full_ids"]) + p13.MAX_NEW > p13.s16.MAX_MODEL_LEN:
            raise ValueError("selected prompt exceeds generation context")
        self.rule = None
        if pair is not None:
            old = pair.get("old_index")
            if type(old) is not int or not 0 <= old < len(messages) - 1 or messages[old].get("role") != "user":
                raise ValueError("invalid predicted old index")
            span, _attention, _generated = s26_detect38._capture_auto_full(
                self.model, self.tokenizer, self.base, self.base["message_token_spans"][old], self.heads, max_new=8)
            self.rule = selected_rule(pair, messages, self.base, tuple(map(int, span)))
        self.cache = p13.p4.s22_f_run.s21_core.read_prefix(self.model, self.base["prefix_ids"])

    def generate(self, condition):
        if condition not in CONDITIONS:
            raise ValueError("unknown selected condition")
        if condition == "v4-selected":
            return generate_selected_v4(self.model, self.tokenizer, self.base, self.cache,
                                        self.eos, self.rule, p13.MAX_NEW)
        if condition == "none" or self.rule is None:
            return reset_p13_decode.generate(self.model, self.tokenizer, self.base, self.cache, self.eos)
        spans = s29_methods._capture_spans(self.base, [self.rule])
        store = s29_methods._capture_logit_store(self.model, self.base, spans, prefix_cache=self.cache)
        bias = s29_methods._cicm_bias(prepared=self.base, rules=[self.rule], logit_store=store, multiplier=8,
                                      selected_heads=self.extended_heads, full_layers=self.full_layers,
                                      heads_per_layer=self.num_heads)
        return s29_methods._decode_cicm(self.model, self.tokenizer, self.base, bias, self.eos,
                                        base_cache=self.cache, last_only=False)

    def checkpoint_metadata(self):
        if self.rule is None:
            return {"selected_pair": None, "auto_action_span": None}
        return {"selected_pair": {"old_index": self.rule["rule_index"], "update_index": self.rule["update_index"]},
                "auto_action_span": [self.rule["action"][0], self.rule["action"][-1] + 1]}

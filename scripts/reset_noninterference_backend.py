"""Three given-position conditions, without V-Steer calibration.

Library only: no CLI, sharding, resume or dataset publication is provided here.
The caller must separately validate the data, GPU authorization and template.
"""

from __future__ import annotations

from scripts import reset_p13_positions, s29_methods
from scripts import s16_attention as s16
from scripts.reset_p13_backend import MAX_NEW, Backend
from seahaze.reset.p7_action_span import action_token_span

CONDITIONS = ("none", "v4-given", "CICM-extended-given")


class NoninterferenceBackend(Backend):
    @classmethod
    def sharing_selected_model(cls, selected):
        """Reuse a selected-position backend's already loaded model on one GPU."""
        backend = cls.__new__(cls)
        backend.__dict__.update(selected.__dict__)
        backend.num_attention_heads = selected.num_heads
        return backend

    def __init__(self, model_path, *, model_family):
        if model_family not in {"qwen", "mistral"}:
            raise ValueError("explicit Qwen or Mistral model family required")
        super().__init__(model_path)
        try:
            self.model_family = model_family
            self.num_attention_heads = int(self.structure["num_attention_heads"])
            self.full_layers = sorted(int(layer) for layer in s16.CTX["full_layers"])
            if self.num_attention_heads < 1 or not self.full_layers:
                raise ValueError("CICM requires valid attention heads and full layers")
            self.extended_heads = {layer: set(range(self.num_attention_heads)) for layer in self.full_layers}
            s29_methods.MAX_NEW = MAX_NEW
        except BaseException:
            self.close()
            raise

    def prepare(self, item):
        if self.model_family == "qwen":
            super().prepare(item)
        else:
            # Do not round-trip Mistral's rendered chat through a text tokenizer.
            from scripts import reset_mistral_tokenization

            if item["operation"] not in {"revoke", "revise"}:
                raise ValueError("noninterference requires a changed focus rule")
            self.item = item
            self.base = reset_mistral_tokenization.prepare_messages(
                self.tokenizer, item["messages"], target_index=None, preserve_thinking=False,
            )
            if len(self.base["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("noninterference prompt exceeds generation context")
            reset_p13_positions.given_spec(item, self.base, "SA-1")
            target = item["positions"]["setting_message_index"]
            update = item["positions"]["update_message_index"]
            action = action_token_span(item, self.base)
            self.rule = {"rule_index": target, "update_index": update,
                         "action": list(range(*action)),
                         "msg": list(range(*self.base["message_token_spans"][target])),
                         "update": list(range(*self.base["message_token_spans"][update]))}
            from scripts.reset_p13_backend import p4

            self.cache = p4.s22_f_run.s21_core.read_prefix(self.model, self.base["prefix_ids"])
        self.logit_store = None

    def generate(self, condition):
        if condition not in CONDITIONS:
            raise ValueError("unknown noninterference condition")
        if condition != "CICM-extended-given":
            return super().generate(condition)
        if self.logit_store is None:
            spans = s29_methods._capture_spans(self.base, [self.rule])
            self.logit_store = s29_methods._capture_logit_store(
                self.model, self.base, spans, prefix_cache=self.cache,
            )
        bias = s29_methods._cicm_bias(prepared=self.base, rules=[self.rule], logit_store=self.logit_store,
                                      multiplier=8, selected_heads=self.extended_heads,
                                      full_layers=self.full_layers, heads_per_layer=self.num_attention_heads)
        return s29_methods._decode_cicm(self.model, self.tokenizer, self.base, bias, self.eos,
                                        base_cache=self.cache, last_only=False)

    def finish_item(self):
        if hasattr(self, "logit_store"):
            del self.logit_store
        super().finish_item()

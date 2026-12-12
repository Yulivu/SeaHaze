"""Eight given-position methods on one P13 HF model and attention interface.

Head selection must be supplied from a separately documented calibration;
this module does not load any legacy dev set or legacy selection output.
"""

from __future__ import annotations

from scripts import s12_vsteer, s29_methods
from scripts import s16_attention as s16
from scripts.reset_p13_backend import MAX_NEW, Backend

CONDITIONS = ("none", "v4-given", "v-steer-given-action", "CICM-extended-given",
              "SA-1", "SA-2", "SA-3", "replay-update")


class GivenBackend(Backend):
    def __init__(self, model_path, selection=None, *, calibration_dir=None, calibration_span="value"):
        if calibration_span not in {"value", "whole_rule"}:
            raise ValueError("unknown V-Steer calibration span")
        super().__init__(model_path)
        if selection is None:
            if calibration_dir is None:
                self.close()
                raise ValueError("V-Steer needs an independent calibration")
            selection = s12_vsteer._discover_heads(
                self.model, self.tokenizer, self.structure, synthetic_calibration(), calibration_dir, calibration_span,
            )
        self.num_attention_heads = int(self.structure["num_attention_heads"])
        if self.num_attention_heads < 1:
            self.close()
            raise ValueError("CICM requires a positive attention head count")
        self.selected_heads = s12_vsteer._selected_heads(
            selection["stats_private"], n_q=int(self.structure["num_attention_heads"]),
            n_kv=int(self.structure["num_key_value_heads"]),
        )
        if not self.selected_heads:
            self.close()
            raise ValueError("V-Steer calibration selected no heads")
        self.full_layers = sorted(int(layer) for layer in s16.CTX["full_layers"])
        self.extended_heads = {
            layer: set(range(int(self.structure["num_attention_heads"]))) for layer in self.full_layers
        }
        s29_methods.MAX_NEW = MAX_NEW

    def prepare(self, item):
        super().prepare(item)
        self.logit_store = None

    def generate(self, condition):
        if condition not in CONDITIONS:
            raise ValueError("unknown dev3 given-position condition")
        if condition == "v-steer-given-action":
            update, action = self.rule["update"], self.rule["action"]
            length = len(self.base["full_ids"])
            a_mask = s12_vsteer._span_mask(length, update[0], update[-1] + 1)
            b_mask = s12_vsteer._span_mask(length, action[0], action[-1] + 1)
            return s12_vsteer._vsteer_generate(
                self.model, self.tokenizer, self.base, self.selected_heads, a_mask, b_mask, self.eos, MAX_NEW,
            )
        if condition == "CICM-extended-given":
            if self.logit_store is None:
                spans = s29_methods._capture_spans(self.base, [self.rule])
                self.logit_store = s29_methods._capture_logit_store(
                    self.model, self.base, spans, prefix_cache=self.cache,
                )
            bias = s29_methods._cicm_bias(
                prepared=self.base, rules=[self.rule], logit_store=self.logit_store, multiplier=8,
                selected_heads=self.extended_heads, full_layers=self.full_layers,
                heads_per_layer=self.num_attention_heads,
            )
            return s29_methods._decode_cicm(self.model, self.tokenizer, self.base, bias, self.eos,
                                            base_cache=self.cache, last_only=False)
        return super().generate(condition)

    def finish_item(self):
        if hasattr(self, "logit_store"):
            del self.logit_store
        super().finish_item()


def synthetic_calibration():
    """Fixed model-only calibration, independent of all dev or sealed examples."""
    cases = (("friend", "guest"), ("traveler", "visitor"), ("captain", "partner"))
    return [{"setting": {"old_value": old},
             "positions": {"setting_message_index": 1, "update_message_index": 3},
             "messages": [{"role": "system", "content": "You are a helpful assistant. " * 80},
                          {"role": "user", "content": f'When I greet you, call me "{old}".'},
                          {"role": "assistant", "content": "Understood."},
                          {"role": "user", "content": f'Call me "{new}" instead.'},
                          {"role": "assistant", "content": "Okay."},
                          {"role": "user", "content": "Hello!"}]} for old, new in cases]

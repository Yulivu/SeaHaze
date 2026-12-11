"""P7's frozen HF intervention implementations, one item at a time."""

from __future__ import annotations

import math

from scripts import reset_p4_given_compare as given
from scripts import reset_p4_main as p4
from scripts import s12_vsteer, s24_replay, s26_auto38, s29_methods, s31_version
from scripts import s16_attention as s16
from seahaze.reset.conditions import given_positions
from seahaze.reset.hf_p7_preflight import validate_detection_spans
from seahaze.reset.ledger import ledger_messages


class HFBackend:
    def __init__(self, model_path, selection, ranking, *, cicm_heads=128):
        import torch

        self.torch = torch
        self.model, self.tokenizer, self.structure = p4.s22_f_run._load_runtime(model_path)
        if int(self.structure["num_attention_heads"]) != s29_methods.HEADS_PER_LAYER:
            raise ValueError("CICM head count does not match the frozen implementation")
        # Existing CICM and InstABoost helpers use this shared module constant.
        # This worker is isolated and P7 prescribes 64 for every condition.
        s29_methods.MAX_NEW = 64
        self.eos = s16._eos_ids(self.model, self.tokenizer)
        self.selected_heads = s12_vsteer._selected_heads(
            selection["stats_private"], n_q=int(self.structure["num_attention_heads"]),
            n_kv=int(self.structure["num_key_value_heads"]),
        )
        self.original_heads = {}
        for row in ranking[:cicm_heads]:
            self.original_heads.setdefault(int(row["layer"]), set()).add(int(row["head"]))
        self.full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
        self.extended_heads = {
            layer: set(range(int(self.structure["num_attention_heads"]))) for layer in self.full_layers
        }

    def prepare(self, item, entries, ledger):
        prepare = p4.s17._prepare_messages
        self.item = item
        self.base = prepare(self.tokenizer, item["messages"], target_index=None, preserve_thinking=False)
        self.base["_item_positions"] = item["positions"]
        self.latest = prepare(self.tokenizer, p4._latest_messages(item), target_index=None, preserve_thinking=False)
        self.ledger = prepare(
            self.tokenizer, ledger_messages(item["messages"], ledger), target_index=None, preserve_thinking=False,
        )
        read_prefix = p4.s22_f_run.s21_core.read_prefix
        self.base_cache = read_prefix(self.model, self.base["prefix_ids"])
        self.latest_cache = read_prefix(self.model, self.latest["prefix_ids"])
        self.ledger_cache = read_prefix(self.model, self.ledger["prefix_ids"])
        self.set_entries(entries)

    def set_entries(self, entries):
        validate_detection_spans(self.base, entries)
        self.entries = entries
        self.rules = s26_auto38._rules(self.base, entries) if entries else []
        self.logit_store = None

    def generate(self, condition):
        if condition in {"none", "latest", "ledger"}:
            prepared, cache = {
                "none": (self.base, self.base_cache),
                "latest": (self.latest, self.latest_cache),
                "ledger": (self.ledger, self.ledger_cache),
            }[condition]
            return p4._run_link(self.model, self.tokenizer, prepared, cache, self.eos, [], 64)
        if condition == "v4-auto":
            links = [s31_version.make_link(rule, math.exp(4)) for rule in self.rules]
            return p4._run_version(self.model, self.tokenizer, self.base, self.base_cache, self.eos, links, 16, 64)
        if condition == "VS-inf":
            links = [s24_replay._rule_link(rule, "b", 1.0, "cuda:0") for rule in self.rules]
            return p4._run_link(self.model, self.tokenizer, self.base, self.base_cache, self.eos, links, 64)
        if condition in {"CICM-original-auto", "CICM-extended-auto"}:
            if self.logit_store is None:
                spans = s29_methods._capture_spans(self.base, self.rules)
                self.logit_store = s29_methods._capture_logit_store(
                    self.model, self.base, spans, prefix_cache=self.base_cache,
                )
            original = condition == "CICM-original-auto"
            bias = s29_methods._cicm_bias(
                prepared=self.base, rules=self.rules, logit_store=self.logit_store, multiplier=8,
                selected_heads=self.original_heads if original else self.extended_heads, full_layers=self.full_layers,
            )
            return s29_methods._decode_cicm(
                self.model, self.tokenizer, self.base, bias, self.eos, base_cache=self.base_cache, last_only=original,
            )
        if condition == "InstABoost-auto":
            bias = s29_methods._full_bias(self.base, self.rules, 15)
            return s29_methods._decode_full(self.model, self.tokenizer, self.base, bias, self.eos)
        if condition == "v4-random-20261209":
            links = p4._random_links(self.base, self.entries, 20261209, given=False)
            return p4._run_version(self.model, self.tokenizer, self.base, self.base_cache, self.eos, links, 16, 64)
        if condition in {"v4-given", "v-steer-given-whole", "VS-inf-given", "CICM-extended-given",
                         "CICM-original-given", "InstABoost-given"}:
            return given._run_condition(
                self.model, self.tokenizer, self.base, self.base_cache, self.eos, condition,
                self.selected_heads, self.original_heads, self.full_layers, self.structure, 64,
            )
        raise ValueError("unknown P7 condition")

    @staticmethod
    def copy_none(condition, item, entries):
        if condition in {"v4-auto", "VS-inf", "CICM-original-auto", "CICM-extended-auto",
                         "InstABoost-auto", "v4-random-20261209"}:
            return not entries
        if condition in {"v4-given", "v-steer-given-whole", "VS-inf-given", "CICM-extended-given",
                         "CICM-original-given", "InstABoost-given"}:
            positions = given_positions(item)
            return (item["operation"] not in {"revoke", "revise"}
                    or positions["setting_message_index"] is None or positions["update_message_index"] is None)
        return False

    def finish_item(self):
        for name in ("base_cache", "latest_cache", "ledger_cache", "base", "latest", "ledger", "logit_store"):
            if hasattr(self, name):
                delattr(self, name)
        self.torch.cuda.empty_cache()

    def close(self):
        s16._reset_ctx()
        del self.model
        self.torch.cuda.empty_cache()

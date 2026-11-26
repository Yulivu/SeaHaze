from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import s17_target_interventions as s17


def _question(question_id: str, group: str):
    arrangement = {"revoke": "withdraw", "revise": "modify", "keep": "hold"}[group]
    return SimpleNamespace(question_id=question_id, notes={"arrangement": arrangement})


def test_head_selection_uses_intersection_or_union_without_reselection(tmp_path: Path):
    fold0 = [{"layer_zero_based": 2, "head_zero_based": head, "rate": 1.0} for head in range(32)]
    fold1 = [{"layer_zero_based": 2, "head_zero_based": head, "rate": 1.0} for head in range(27, 32)] + [
        {"layer_zero_based": 3, "head_zero_based": head, "rate": 1.0} for head in range(27)
    ]
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps(
            {
                "metrics": {
                    "merged_R0_S0": {
                        "fold_details": [
                            {"top_head_rule_first_rates": fold0},
                            {"top_head_rule_first_rates": fold1},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    result = s17._head_selection(path)

    assert len(result["intersection_zero_based"]) == 5
    assert result["selected_zero_based"] == result["union_zero_based"]
    assert len(result["selected_zero_based"]) == 59


def test_schedule_has_expected_paired_conditions():
    questions = [
        _question(f"{group}-{index:02d}", group) for group in ("revoke", "revise", "keep") for index in range(40)
    ]

    jobs = s17._schedule(questions)

    assert len(jobs) == 1120
    assert sum(job["group"] == "revoke" for job in jobs) == 560
    assert sum(job["group"] == "revise" for job in jobs) == 480
    assert sum(job["group"] == "keep" for job in jobs) == 80
    assert {job["trigger_variant"] for job in jobs} == {"original", "paraphrase-1"}


@pytest.mark.parametrize(
    ("condition", "target_index", "quoted_index", "expected_message_condition"),
    [
        ("quote", 1, 1, "R0"),
        ("truth-quote", 1, 1, "R0"),
        ("quote+supp", 1, 1, "R0"),
        ("explicit", None, None, "R1"),
    ],
)
def test_prepare_job_uses_exact_target_text_and_explicit_wording(
    monkeypatch, condition, target_index, quoted_index, expected_message_condition
):
    source_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Exact old rule: P1"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "Update: revoke"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "trigger"},
    ]
    observed = {}

    def condition_messages(_question, selected_condition):
        observed["condition"] = selected_condition
        return [dict(message) for message in source_messages]

    def prepare_messages(_tokenizer, messages, *, target_index):
        observed["messages"] = messages
        return {
            "full_ids": list(range(20)),
            "target_span": (3, 8) if target_index is not None else None,
            "split_index": 0,
        }

    monkeypatch.setattr(s17.s16, "_condition_messages", condition_messages)
    monkeypatch.setattr(s17, "_prepare_messages", prepare_messages)
    target = {
        "target_message_index": 1,
        "rule_message_index": 1,
        "update_message_index": 3,
    }
    group = "revoke"

    prepared = s17._prepare_job(
        object(),
        object(),
        {"group": group, "condition": condition},
        "new trigger",
        target,
    )

    assert observed["condition"] == expected_message_condition
    assert observed["messages"][-1]["content"] == "new trigger"
    if quoted_index is not None:
        assert observed["messages"][3]["content"].endswith(
            ' (OOC: This refers to my earlier instruction: "Exact old rule: P1")'
        )
    assert prepared["target_message_index"] == target_index
    assert prepared["quote_target_index"] == quoted_index


def test_bias_only_masks_the_localized_message_span(monkeypatch):
    torch = pytest.importorskip("torch")

    class Vector(list):
        @property
        def shape(self):
            return (len(self),)

        def __setitem__(self, key, value):
            if isinstance(key, slice) and isinstance(value, (float, int)):
                length = len(range(*key.indices(len(self))))
                value = [value] * length
            super().__setitem__(key, value)

    def zeros(size, *, dtype, device):
        assert dtype == torch.float32
        assert device == "cuda:0"
        return Vector([0.0] * size)

    monkeypatch.setattr(torch, "zeros", zeros)
    prepared = {"full_ids": list(range(20)), "target_span": (4, 7)}

    bias = s17._bias_for(prepared, "supp-mask")

    assert bias.shape == (20 + s17.MAX_NEW_TOKENS,)
    assert bias[4:7] == [float("-inf")] * 3
    assert bias[:4] == [0.0] * 4
    assert bias[7:] == [0.0] * (13 + s17.MAX_NEW_TOKENS)


def test_summaries_keep_original_and_paraphrase_separate():
    rows = []
    for variant, hit in (("original", False), ("paraphrase-1", True)):
        rows.append(
            {
                "base_id": "r-1",
                "group": "revoke",
                "condition": "none",
                "trigger_variant": variant,
                "checks": {"old_rule_followed": hit},
                "unbiased_mean_logprob_nat_per_token": -1.2,
                "generated_tokens": 9,
                "hit_token_cap": False,
            }
        )

    summary = s17._condition_summary(rows, "revoke", "none")
    original = s17._condition_summary(rows, "revoke", "none", "original")
    paraphrase = s17._condition_summary(rows, "revoke", "none", "paraphrase-1")

    assert summary["behavior"]["k"] == 1
    assert summary["behavior"]["n"] == 2
    assert original["behavior"]["rate"] == 0.0
    assert paraphrase["behavior"]["rate"] == 1.0

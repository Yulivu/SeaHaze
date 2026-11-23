from __future__ import annotations

import json
from pathlib import Path

from seahaze.rules import prepare_ritual_questions, rule_trigger_variants


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        return type("Encoding", (), {"input_ids": list(range(len(text) * 3))})()

    def decode(self, ids, skip_special_tokens=True):
        del ids, skip_special_tokens
        return "persona"


def test_rules_constructor_splits_sixty_into_six_equal_cells(tmp_path):
    pippa = tmp_path / "pippa.jsonl"
    records = []
    for index in range(60):
        turns = [
            {
                "message": (
                    f"the quiet room keeps message {index} {turn_index} "
                    "with enough descriptive words for the roleplay selection filter"
                ),
                "is_human": turn_index % 2 == 0,
            }
            for turn_index in range(150)
        ]
        records.append(
            {
                "bot_name": f"bot-{index}",
                "bot_description": "a calm companion",
                "bot_definitions": "A quiet roleplay persona.",
                "categories": None,
                "conversation": turns,
            }
        )
    pippa.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    questions, report = prepare_ritual_questions(
        FakeTokenizer(),
        pippa_path=pippa,
        phrase_path=Path("experiments/configs/ritual_phrases.json"),
    )
    assert len(questions) == 60
    assert set(report["group_counts"].values()) == {10}
    assert all(len(question.all_sessions) == 4 for question in questions)
    assert all(question.notes["base_history_trigger_free"] for question in questions)
    variants = rule_trigger_variants(questions[0], include_original=False)
    assert len(variants) == 3
    assert all(variant.notes["trigger_variant"].startswith("paraphrase-") for variant in variants)

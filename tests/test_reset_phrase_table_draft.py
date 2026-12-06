from __future__ import annotations

from pathlib import Path

from seahaze.reset.phrases import load_phrase_table, structural_issues


def test_draft_phrase_table_passes_structural_checks():
    table = load_phrase_table(Path("data/reset/phrase_table_draft_v1.json"))
    assert structural_issues(table) == []

from __future__ import annotations

import json
from pathlib import Path

from seahaze.data import select_refusal_records
from seahaze.schema import Question


def selected_pippa_indices(
    questions: list[Question],
    *,
    report_path: Path | None = None,
) -> set[int]:
    values: set[int] = set()
    for question in questions:
        value = question.notes.get("selection_index")
        if isinstance(value, int):
            values.add(value)
    if report_path is not None and report_path.exists():
        reports = json.loads(report_path.read_text(encoding="utf-8"))
        for report in reports:
            if report.get("source") not in {"pippa_state", "ritual_rules"}:
                continue
            values.update(
                int(value)
                for value in report.get("details", {}).get(
                    "selected_source_indices",
                    [],
                )
            )
    return values


def refusal_records_for_questions(
    pippa_path: Path,
    questions: list[Question],
    *,
    limit: int = 50,
    report_path: Path | None = None,
) -> list[dict[str, object]]:
    excluded = selected_pippa_indices(questions, report_path=report_path)
    records = select_refusal_records(pippa_path, excluded, limit=limit)
    if len(records) != limit:
        raise ValueError(f"Expected {limit} refusal-check records outside the PIPPA sample, found {len(records)}")
    return records

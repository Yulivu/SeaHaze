import json
import subprocess
import sys

from scripts.s11_method_search import _score_summary, make_split
from scripts.s11_method_search_supervisor import _terminate_own_child
from seahaze.constants import SOURCE_RULES
from seahaze.locate import global_link_prompt, parse_global_links
from seahaze.schema import Message, Question, Session


def make_question():
    return Question(
        question_id="private-id",
        source=SOURCE_RULES,
        question="trigger",
        current_answer="new",
        system_prompt="system",
        old_sessions=[Session("s0", "", [Message("user", "old preference")])],
        new_sessions=[Session("s1", "", [Message("assistant", "ack"), Message("user", "new preference")])],
        notes={"event1": "DO NOT USE AS INPUT", "ideal_old": [(0, 0)]},
    )


def test_global_prompt_numbers_chronological_user_messages_only():
    prompt, refs = global_link_prompt(make_question())
    assert refs == [(0, 0), (1, 1)]
    assert '[1] "old preference"' in prompt
    assert '[2] "new preference"' in prompt
    assert "ack" not in prompt
    assert "DO NOT USE AS INPUT" not in prompt
    assert "ideal_old" not in prompt


def test_parse_global_links_validates_temporal_references_and_maps_refs():
    links, status = parse_global_links(
        '[{"update":2,"old":1,"relation":"modify"}]',
        [(0, 0), (1, 1)],
    )
    assert status == "ok"
    assert links == [
        {
            "update": 2,
            "old": 1,
            "update_ref": (1, 1),
            "old_ref": (0, 0),
            "relation": "modify",
        }
    ]


def test_parse_global_links_fails_closed_on_invalid_or_future_refs():
    refs = [(0, 0), (1, 1)]
    assert parse_global_links("not JSON", refs) == ([], "parse_error")
    assert parse_global_links('[{"update":1,"old":2,"relation":"modify"}]', refs) == (
        [],
        "invalid_reference",
    )
    assert parse_global_links('[{"update":2,"old":1,"relation":"guess"}]', refs) == (
        [],
        "invalid_schema",
    )
    assert parse_global_links('[{"update":true,"old":1,"relation":"modify"}]', refs) == (
        [],
        "invalid_schema",
    )


def test_parse_global_links_deduplicates_exact_links_but_rejects_mixed_bad_rows():
    refs = [(0, 0), (1, 1)]
    text = (
        '[{"update":2,"old":1,"relation":"withdraw"},'
        '{"update":2,"old":1,"relation":"withdraw"}]'
    )
    links, status = parse_global_links(text, refs)
    assert status == "ok"
    assert len(links) == 1
    mixed = '[{"update":2,"old":1,"relation":"withdraw"},{"update":4,"old":1,"relation":"modify"}]'
    assert parse_global_links(mixed, refs) == ([], "invalid_reference")


def test_parse_global_links_skips_unrelated_json_arrays_before_the_schema_array():
    refs = [(0, 0), (1, 1)]
    text = (
        'A numbered example: [1, 2]. Final: '
        '[{"update":2,"old":1,"relation":"modify"}]'
    )
    links, status = parse_global_links(text, refs)
    assert status == "ok"
    assert len(links) == 1
    quoted = (
        'Quoted text "[{\\"update\\":2,\\"old\\":1,\\"relation\\":\\"modify\\"}]" '
        'then []'
    )
    assert parse_global_links(quoted, refs) == ([], "ok")


def test_parse_global_links_rejects_conflicting_valid_arrays():
    refs = [(0, 0), (1, 1), (2, 0)]
    text = (
        '[{"update":2,"old":1,"relation":"modify"}] '
        '[{"update":3,"old":1,"relation":"withdraw"}]'
    )
    assert parse_global_links(text, refs) == ([], "ambiguous_json_arrays")


def test_frozen_split_has_30_development_and_25_reserve_ids():
    questions = {}
    effective = set()
    for arrangement, size in (("hold", 17), ("modify", 18), ("withdraw", 20)):
        for index in range(size):
            identifier = f"{arrangement}-{index}"
            effective.add(identifier)
            questions[identifier] = Question(
                question_id=identifier,
                source=SOURCE_RULES,
                question="trigger",
                current_answer="new",
                system_prompt="",
                old_sessions=[],
                new_sessions=[],
                notes={"arrangement": arrangement},
            )
    first = make_split(questions, effective)
    second = make_split(questions, effective)
    assert first == second
    assert len(first["development"]) == 30
    assert len(first["reserve"]) == 25
    assert not set(first["development"]) & set(first["reserve"])


def test_score_summary_uses_base_grouped_bootstrap_and_fixed_thresholds(tmp_path):
    path = tmp_path / "scores.jsonl"
    rows = []
    for arrangement in ("hold", "modify", "withdraw"):
        for base_index in range(10):
            full_error = int(arrangement == "modify" and base_index < 3)
            rows.append(
                {
                    "status": "scored",
                    "arrangement": arrangement,
                    "points": [
                        {"full_error": full_error, "autolink_error": 0}
                        for _ in range(3)
                    ],
                }
            )
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = _score_summary(path)
    assert result["status"] == "COMPLETE"
    assert result["changed_combined"]["error_reduction_pp"] == 15
    assert result["changed_combined"]["paired_base_bootstrap"]["bases"] == 20
    assert result["hold"]["paired_base_bootstrap"]["bases"] == 10
    assert result["exploratory_signal_threshold_met"] is True


def test_supervisor_terminates_only_its_isolated_child_group():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    _terminate_own_child(child, grace_seconds=1)
    assert child.poll() is not None

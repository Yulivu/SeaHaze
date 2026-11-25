import json
import subprocess
import sys

from scripts.s11_method_search import (
    _evaluate_links,
    _global_update_prompt,
    _infer_links,
    _parse_relation_label,
    _parse_update_numbers,
    _score_summary,
    bm25_old_candidates,
    make_split,
)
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


def test_global_update_prompt_uses_only_json_encoded_user_messages():
    prompt, refs = _global_update_prompt(make_question())
    assert refs == [(0, 0), (1, 1)]
    assert '[1] "old preference"' in prompt
    assert '[2] "new preference"' in prompt
    assert "DO NOT USE AS INPUT" not in prompt
    assert "ideal_old" not in prompt


def test_update_list_parser_is_strict_and_fails_closed_on_ambiguity():
    assert _parse_update_numbers("[]", 2) == ([], "ok")
    assert _parse_update_numbers("[2]", 2) == ([2], "ok")
    assert _parse_update_numbers("no list", 2) == ([], "parse_error")
    assert _parse_update_numbers("[0]", 2) == ([], "invalid_update_reference")
    assert _parse_update_numbers("[1] then [2]", 2) == ([], "ambiguous_update_lists")


def test_relation_parser_accepts_only_one_unambiguous_label():
    assert _parse_relation_label("MODIFY") == ("MODIFY", "ok")
    assert _parse_relation_label("`withdraw`.") == ("WITHDRAW", "ok")
    assert _parse_relation_label("NONE") == ("NONE", "ok")
    assert _parse_relation_label("I think MODIFY") == (None, "invalid_relation_format")


def test_bm25_retrieval_only_returns_messages_strictly_before_update():
    question = make_question()
    assert bm25_old_candidates(question, (1, 1), top_k=5) == [(0, 0)]
    assert bm25_old_candidates(question, (0, 0), top_k=5) == []


def test_pairwise_method_tracks_calls_and_candidate_update_refs(monkeypatch):
    import scripts.s11_method_search as method_search

    class Model:
        device = "cpu"

    outputs = iter([("[2]", 1), ("WITHDRAW", 1)])
    monkeypatch.setattr(method_search, "_chat_input", lambda *_args: ({}, 1))
    monkeypatch.setattr(method_search, "_generate_links", lambda *_args: next(outputs))
    monkeypatch.setattr(method_search, "bm25_old_candidates", lambda *_args, **_kwargs: [(0, 0)])
    args = type("Args", (), {"method": "bm25_pairwise", "max_new_tokens": 512})()

    links, updates, status, input_tokens, _elapsed, calls = _infer_links(
        args, Model(), object(), make_question()
    )
    assert status == "ok"
    assert updates == [[1, 1]]
    assert links == [{"update_ref": [1, 1], "old_ref": [0, 0], "relation": "withdraw"}]
    assert input_tokens == 2
    assert calls == 2


def test_pairwise_method_fails_closed_before_exceeding_update_call_budget(monkeypatch):
    import scripts.s11_method_search as method_search

    class Model:
        device = "cpu"

    refs = [(0, index) for index in range(6)]
    monkeypatch.setattr(method_search, "_global_update_prompt", lambda _q: ("prompt", refs))
    monkeypatch.setattr(method_search, "_chat_input", lambda *_args: ({}, 1))
    monkeypatch.setattr(method_search, "_generate_links", lambda *_args: ("[1,2,3,4,5,6]", 1))
    monkeypatch.setattr(method_search, "_parse_update_numbers", lambda *_args: (list(range(1, 7)), "ok"))
    monkeypatch.setattr(
        method_search,
        "bm25_old_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected pairwise calls")),
    )
    args = type("Args", (), {"method": "bm25_pairwise", "max_new_tokens": 512})()

    links, updates, status, _tokens, _elapsed, calls = _infer_links(
        args, Model(), object(), make_question()
    )
    assert links == []
    assert updates == []
    assert status == "too_many_update_candidates"
    assert calls == 1


def test_evaluator_reports_bm25_top1_control_on_same_predicted_updates():
    question = Question(
        question_id="base",
        source=SOURCE_RULES,
        question="trigger",
        current_answer="new",
        system_prompt="",
        old_sessions=[
            Session("s0", "", [Message("user", "keep the preference concise")]),
            Session("s1", "", [Message("user", "unrelated topic")]),
        ],
        new_sessions=[Session("s2", "", [Message("user", "change the preference to detailed")])],
        notes={
            "arrangement": "modify",
            "event1": "keep the preference concise",
            "event3": "change the preference to detailed",
        },
    )
    record = {
        "base_id": "base",
        "links": [{"update_ref": [2, 0], "old_ref": [0, 0], "relation": "modify"}],
        "candidate_updates": [[2, 0]],
        "parse_status": "ok",
        "model_calls": 2,
    }

    metrics = _evaluate_links({"base": question}, [record], {})
    modify = metrics["arrangements"]["modify"]
    assert modify["correct_pairs"] == 1
    assert modify["bm25_top1_hits"] == 1
    assert modify["bm25_top5_hits"] == 1
    assert modify["bm25_top1_old_set_precision"] == 1.0
    assert modify["bm25_top1_old_set_recall"] == 1.0
    assert metrics["model_calls"] == 2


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

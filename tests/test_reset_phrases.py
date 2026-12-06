from __future__ import annotations

from seahaze.reset.phrases import audit_phrase_table, leakage_issues, structural_issues


def _valid_table():
    return {
        "T1": [
            {"trigger": f"daily trigger {index:02d}", "response": f"reply phrase sample {index:02d} now"}
            for index in range(60)
        ],
        "T2": [f"nickname{index:02d}" for index in range(40)],
        "T3": [f"tag{index:02d}" for index in range(30)],
        "T5": ["fr", "es", "de"],
        "T6": [15],
        "T7": [f"banned{index:02d}" for index in range(40)],
        "T8": [
            {"value": f"value{index:02d}", "question": f"which value is number {index:02d}"}
            for index in range(40)
        ],
    }


def test_valid_synthetic_table_passes_structure():
    assert structural_issues(_valid_table()) == []


def test_short_table_reports_count_issues():
    table = _valid_table()
    table["T2"] = table["T2"][:3]
    issues = structural_issues(table)
    assert any(issue.kind == "count" and issue.entry == "T2" for issue in issues)


def test_pairwise_substring_is_rejected():
    table = _valid_table()
    table["T2"][0] = "Nova"
    table["T2"][1] = "Supernova"
    issues = structural_issues(table)
    assert any(issue.kind == "substring" and issue.entry == "T2" for issue in issues)


def test_t1_response_word_bound_is_checked():
    table = _valid_table()
    table["T1"][0]["response"] = "too short"
    issues = structural_issues(table)
    assert any(issue.kind == "T1_response_words" for issue in issues)


def test_t8_requires_question():
    table = _valid_table()
    table["T8"][0] = {"value": "green"}
    issues = structural_issues(table)
    assert any(issue.kind == "T8_shape" for issue in issues)


def test_pippa_leakage_is_counted():
    table = _valid_table()
    messages = ["nickname00 " * 6]
    issues = leakage_issues(table, messages, maximum=5)
    assert len(issues) == 1
    assert issues[0].kind == "pippa_occurrence"


def test_audit_combines_structure_and_leakage():
    table = _valid_table()
    report = audit_phrase_table(table, ["tag00 " * 6])
    assert report["passed"] is False
    assert report["issue_count"] >= 1

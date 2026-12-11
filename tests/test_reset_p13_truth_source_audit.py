from scripts import reset_p13_truth_source_audit as runner
from tests.test_reset_p13_truth_source import sources


def test_audit_reports_only_recorded_improvement(monkeypatch):
    original, v1, v2 = sources()
    monkeypatch.setattr(runner, "select_items", lambda items, expected: items)
    summary = runner.audit(original, v1, v2, expected_total=1)
    assert summary["baseline"]["events"] == summary["recovered"]["events"] == 2
    assert summary["baseline"]["unknown"] == 1
    assert summary["recovered"]["unknown"] == 0
    assert summary["truth_complete"] is True

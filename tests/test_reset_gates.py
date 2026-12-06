from __future__ import annotations

from seahaze.reset.gates import mark_unmeasurable, s4_gate, s6a_decision, s9_gate


def _items(count, reset_type="T1", operation="keep"):
    return [{"reset_type": reset_type, "operation": operation} for _ in range(count)]


def test_s4_gate_detects_sparse_demo_cell():
    report = s4_gate(_items(1200), _items(2))
    assert report["dev_ok"] is True
    assert report["demo_ok"] is False


def test_s6a_decision_paths():
    assert s6a_decision(0.2, 0.4, 0.3)["reason"] == "v4_gain"
    assert s6a_decision(0.2, 0.3, 0.4)["reason"] == "detection_gap"
    assert s6a_decision(0.2, 0.25, 0.25)["mode"] == "reduced"


def test_s9_gate_exact_boundaries():
    report = s9_gate(
        ji_degenerate_rate=0.12,
        ji_changed_correct=120,
        ji_changed_n=134,
        ji_keep_correct=59,
        ji_keep_n=67,
        dev2_target_total=174,
        dev2_target_n=228,
    )
    assert report["pass"] is True


def test_mark_unmeasurable():
    assert mark_unmeasurable(80, 100)["measurable"] is True
    assert mark_unmeasurable(79, 100)["measurable"] is False

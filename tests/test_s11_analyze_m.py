import math

import pytest

from scripts import s10_analyze_m as old
from scripts.s11_analyze_m import analyze


def fixture_data():
    bases = [f"base{i}" for i in range(40)]
    arms = {arm: {"folds": {fold: {"selected": {"param": [1, 1] if arm.startswith("both") else 1}}
                            for fold in ("a", "b")}} for arm in old.ARMS}
    analysis = {"full": {"groups": {"modify": {b: [0] for b in bases[:20]},
                                    "withdraw": {b: [0] for b in bases[20:]}}}, "methods": arms}
    gate = {"status": "PASS", "bases": 240, "m_u_matches": 40, "fresh_checked_bases": 5,
            "fresh_max_abs": 0.0, "m_u_max_row_abs": 0.0, "m_u_max_margin_abs": 0.0,
            "m_u_error_label_flips": 0}
    rows = []
    for i, base in enumerate(bases):
        for k in (0, 6):
            for pos in (1, 2, 3):
                identifier = f"{base}-m-k{k}-p{pos}"
                scores = {"full": [-1, 0] if k == 6 else [1, 0]}
                scores.update({old.config(arm, [1, 1] if arm.startswith("both") else 1): [1, 0]
                               for arm in old.ARMS})
                rows.append({"info": {"base_id": identifier}, "points": [{"scores": scores,
                             "arrangement": "modify" if i < 20 else "withdraw"}]})
    return rows, analysis, gate, [row["info"]["base_id"] for row in rows]


def test_reduced_m_analysis_reports_cells_and_two_level_slope(monkeypatch):
    monkeypatch.setattr(old, "DRAWS", 20)
    result = analyze(*fixture_data())
    assert result["status"] == "VALID_GATED_REDUCED_M"
    assert len(result["cells"]) == 12
    assert result["cells"]["modify|k6|p2"]["full"]["sum"] == 20
    assert result["cells"]["withdraw|k0|p1"]["amp|det"]["n_points"] == 20
    assert result["slopes_log1p_k"]["all"]["full"]["slope"] == pytest.approx(1 / math.log(7))
    assert result["slopes_log1p_k"]["all"]["gain|amp|det"]["slope"] == pytest.approx(1 / math.log(7))


def test_reduced_m_analysis_refuses_invalid_gate_or_partial_results():
    rows, analysis, gate, ids = fixture_data()
    gate["m_u_error_label_flips"] = 1
    with pytest.raises(ValueError, match="gate"):
        analyze(rows, analysis, gate, ids)
    gate["m_u_error_label_flips"] = 0
    with pytest.raises(ValueError, match="incomplete"):
        analyze(rows[:-1], analysis, gate, ids)

from copy import deepcopy

from scripts import s10_analyze_m as m


def test_stage_m_bootstrap_analysis_and_self_check(monkeypatch):
    monkeypatch.setattr(m, "DRAWS", 20)
    bases = [f"ritual-{i:04d}" for i in range(40)]
    methods = {arm: {"folds": {f: {"selected": {"param": [1, 1] if arm.startswith("both") else 1}}
                              for f in ("a", "b")}} for arm in m.ARMS}
    analysis = {"full": {"groups": {"modify": {b: [0] for b in bases[:20]},
                                     "withdraw": {b: [0] for b in bases[20:]}}}, "methods": methods}
    original, repaired, u_rows = [], [], []
    for i, base in enumerate(bases):
        arrangement = "modify" if i < 20 else "withdraw"
        u_rows.append({"info": {"base_id": base}, "points": [
            {"variant": "paraphrase-1", "scores": {"full": [1, 0]}}]})
        for k in (0, 2, 6):
            for pos in (1, 2, 3):
                scores = {"full": [-1 if k == 6 else 1, 0]}
                scores.update({m.config(arm, [1, 1] if arm.startswith("both") else 1): [1, 0]
                               for arm in m.ARMS})
                row = {"info": {"base_id": f"{base}-m-k{k}-p{pos}", "ideal_upd": [[pos, 0]]},
                       "points": [{"variant": "paraphrase-1", "arrangement": arrangement, "scores": scores}]}
                original.append(row)
                if pos == 1:
                    fixed = deepcopy(row)
                    fixed["info"]["ideal_upd"] = [[1, 0]]
                    repaired.append(fixed)
    result = m.analyze(original, repaired, u_rows, analysis)
    assert result["status"] == "VALID"
    assert result["self_check_k0_p2"]["matched"] == 40
    assert result["cells"]["modify|k6|p1"]["full"]["sum"] == 20
    assert result["slopes_log1p_k"]["full"]["slope"] > 0
    assert result["slopes_log1p_k"]["gain|amp|ideal"]["slope"] > 0
    u_rows[0]["points"][0]["scores"]["full"] = [-1, 0]
    result = m.analyze(original, repaired, u_rows, analysis)
    assert result["status"] == "INVALID_M_U_SELF_CHECK"
    assert result["self_check_k0_p2"]["error_label_flips"] == 1

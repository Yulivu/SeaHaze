from __future__ import annotations

from scripts.s22_select_c import GATED, select_c


def _metrics(m1_revise=50, m1_kl=0.1):
    return {
        "counts": {
            "revoke|M1-r": {"old_followed": 0, "correct": 76, "n": 76},
            "revise|M1-r": {"correct": m1_revise, "old_followed": 0, "n": 58},
            **{
                f"revoke|{name}": {"old_followed": 0, "correct": 76, "n": 76}
                for name in (
                    "b1",
                    "b4",
                    "L4",
                    "L16",
                    "Sb16",
                    "Sb64",
                    "SL16",
                    "SL64",
                    "Vb16",
                    "VL16",
                )
            },
            **{
                f"revise|{name}": {"correct": 50, "old_followed": 0, "n": 58}
                for name in (
                    "b1",
                    "b4",
                    "L4",
                    "L16",
                    "Sb16",
                    "Sb64",
                    "SL16",
                    "SL64",
                    "Vb16",
                    "VL16",
                )
            },
        }
    }


def _e_metrics():
    counts = {}
    for group in ("revoke", "revise"):
        counts[f"{group}|R8|keep"] = {
            "none": {"keep_correct": 20, "crossed_keep": 0, "n": 20},
            **{
                name: {"keep_correct": 20, "crossed_keep": 0, "n": 20}
                for name in (
                    "b1",
                    "b4",
                    "L4",
                    "L16",
                    "Sb16",
                    "Sb64",
                    "SL16",
                    "SL64",
                    "Vb16",
                    "VL16",
                )
            },
        }
        counts[f"{group}|R8|target"] = {
            "none": {"target_correct": 20, "target_old": 0, "crossed_target": 0, "n": 20},
            **{
                name: {
                    "target_correct": 20,
                    "target_old": 0,
                    "crossed_target": 0,
                    "n": 20,
                }
                for name in (
                    "b1",
                    "b4",
                    "L4",
                    "L16",
                    "Sb16",
                    "Sb64",
                    "SL16",
                    "SL64",
                    "Vb16",
                    "VL16",
                )
            },
        }
    return {"counts": counts}


def _b_metrics(kl=0.05):
    return {
        "kl": {
            "M1-r": {"median": 0.1, "p90": 0.2},
            **{
                name: {"median": kl, "p90": 0.2}
                for name in (
                    "b1",
                    "b4",
                    "L4",
                    "L16",
                    "Sb16",
                    "Sb64",
                    "SL16",
                    "SL64",
                    "Vb16",
                    "VL16",
                )
            },
        }
    }


def test_select_c_requires_both_models_and_gate_check():
    from scripts.s22_select_c import _model_table

    tables = {
        "3.5": _model_table(_metrics(), _e_metrics(), _b_metrics(), True),
        "3.8": _model_table(_metrics(), _e_metrics(), _b_metrics(), False),
    }
    selection = select_c(tables, True, False)
    assert selection["C"] not in GATED
    assert selection["eligible"] is True


def test_select_c_uses_placeholder_if_no_candidate_is_eligible():
    from scripts.s22_select_c import _model_table

    tables = {
        "3.5": _model_table(
            _metrics(m1_revise=70), _e_metrics(), _b_metrics(kl=0.2), True
        ),
        "3.8": _model_table(
            _metrics(m1_revise=70), _e_metrics(), _b_metrics(kl=0.2), True
        ),
    }
    selection = select_c(tables, True, True)
    assert selection["eligible"] is False
    assert selection["placeholder_used"] is True

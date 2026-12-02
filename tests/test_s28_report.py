from __future__ import annotations

from scripts import s28_report


def test_report_uses_aggregate_fields():
    counts = {
        condition: {
            "n": 1,
            "correct": 0,
            "has_p1": 0,
            "both_missing": 1,
        }
        for condition in s28_report.CONDITIONS
    }
    detailed = {
        condition: {**value, "keep_phrase": 0, "by_rule_type": {}}
        for condition, value in counts.items()
    }
    for condition in detailed:
        detailed[condition]["by_rule_type"] = {
            str(rule_type): {"correct": 0, "n": 0}
            for rule_type in range(6)
        }
    cpu = {
        "detailed": {
            **{
                condition: {
                    "total": {
                        "correct": 0,
                        "has_p1": 0,
                        "both_missing": 1,
                        "keep_phrase": 0,
                        "n": 1,
                    },
                    "by_rule_type": {
                        str(rule_type): {"correct": 0, "n": 0}
                        for rule_type in range(6)
                    },
                }
                for condition in ("none", "explicit", "edit", "b1", "D16n")
            },
            "D16n_trigger": {
                "triggered": 1,
                "triggered_correct": 0,
                "not_triggered": 0,
                "not_triggered_correct": 0,
            },
            "update_mentions_scene": {
                str(rule_type): {
                    "segments_k": 0,
                    "segments": 0,
                    "question_rows_k": 0,
                    "question_rows": 0,
                }
                for rule_type in range(6)
            },
        },
        "common": {
            "update_mentions_scene": {
                name: {
                    "segments_k": 0,
                    "segments_n": 0,
                    "question_rows_k": 0,
                    "question_rows_n": 0,
                }
                for name in ("goodnight", "back")
            }
        },
    }
    gpu = {
        "counts": {"detailed": detailed, "common": counts},
        "differences": {
            dataset: {
                "update-near_minus_none": {
                    "mean_per_question": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                }
            }
            for dataset in ("detailed", "common")
        },
        "validation": {
            "detailed_kept": 1,
            "detailed_removed": 0,
            "common_kept": 1,
            "common_removed": 0,
        },
        "merge": {"rows": 8, "expected": 8, "missing": 0, "duplicates": 0},
        "metadata": {"code_commit": "base"},
    }

    report = s28_report.build(cpu, gpu, "implementation")

    assert "Answer totals:" in report
    assert "implementation" in report
    assert "base" in report

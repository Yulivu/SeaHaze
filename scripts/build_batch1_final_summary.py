#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from seahaze.text import write_json


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _interval_text(value: dict[str, Any]) -> str:
    return f"`{float(value['mean']):.4f} [{float(value['low']):.4f}, {float(value['high']):.4f}]`"


def _metadata_commits(metadata: dict[str, Any]) -> list[str]:
    values = set(metadata.get("data_commits", []))
    if metadata.get("commit"):
        values.add(str(metadata["commit"]))
    return sorted(values)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    data = args.project_data
    addendum_dir = data / "runs/final_summary/batch1-addendum-20261124-r1"
    stage_a_path = data / "runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json"
    stage_a_inputs_path = addendum_dir / "rule_stage_a_inputs.json"
    stage_bc_addendum_path = addendum_dir / "stage_bc_addendum.json"
    rules_b3_path = data / "runs/stage_b/batch1-b3-rules-20261124-r1/stage_b_summary.json"
    rules_c_path = data / "runs/stage_c/batch1-c-rules-20261124-r2/stage_c_summary.json"
    distractor_path = (
        data
        / "runs/stage_b/batch1-b3-knowledge_update_distractor-20261124-r1/stage_b_summary.json"
    )
    oracle_path = data / "runs/stage_b/batch1-b3-knowledge_update_oracle-20261124-r1/stage_b_summary.json"
    pippa_path = data / "runs/stage_b/batch1-b3-pippa_state-20261124-r1/stage_b_summary.json"
    pippa_c_partial_path = (
        data / "runs/stage_c/batch1-c-pippa-shard1-20261124-r2/stage_c_summary.json"
    )

    stage_a = _load(stage_a_path)
    stage_a_inputs = _load(stage_a_inputs_path)
    stage_bc = _load(stage_bc_addendum_path)
    rules_b3 = _load(rules_b3_path)
    rules_c = _load(rules_c_path)
    distractor = _load(distractor_path)
    oracle = _load(oracle_path)
    pippa = _load(pippa_path)
    pippa_c_partial = _load(pippa_c_partial_path)

    rules_b3_source = rules_b3["sources"]["ritual_rules"]
    rules_c_source = rules_c["sources"]["ritual_rules"]
    distractor_source = distractor["sources"]["knowledge_update_distractor"]
    oracle_source = oracle["sources"]["knowledge_update_oracle"]
    pippa_source = pippa["sources"]["pippa_state"]
    pippa_c_source = pippa_c_partial["sources"]["pippa_state"]

    artifacts = {
        "stage_a": {
            "run_dir": str(stage_a_path.parent),
            "summary": str(stage_a_path),
            "scores": str(stage_a_path.parent / "stage_a_scores.csv"),
            "log": str(data / "logs/batch1-stage-a-20261123-r3.log"),
            "commit": stage_a["metadata"]["commit"],
            "data_commits": _metadata_commits(stage_a["metadata"]),
        },
        "stage_a_rule_input_supplement": {
            "output": str(stage_a_inputs_path),
            "log": str(data / "logs/batch1-stage-a-rule-input-supplement-20261124-r1.log"),
            "commit": stage_a_inputs["metadata"]["commit"],
        },
        "rules_b3": {
            "run_dir": str(rules_b3_path.parent),
            "summary": str(rules_b3_path),
            "csv": str(rules_b3_path.parent / "stage_b_rules_b3.csv"),
            "log": str(data / "logs/batch1-b3-rules-20261124-r1.log"),
            "commit": rules_b3["metadata"]["commit"],
            "data_commits": _metadata_commits(rules_b3["metadata"]),
        },
        "rules_c": {
            "run_dir": str(rules_c_path.parent),
            "summary": str(rules_c_path),
            "status": str(rules_c_path.parent / "stage_c_status.csv"),
            "recall": str(rules_c_path.parent / "stage_c_recall.csv"),
            "commit": rules_c["metadata"]["commit"],
            "data_commits": _metadata_commits(rules_c["metadata"]),
        },
        "knowledge_update_distractor": {
            "run_dir": str(distractor_path.parent),
            "summary": str(distractor_path),
            "scores": str(distractor_path.parent / "stage_b_scores.csv"),
            "log": str(data / "logs/batch1-b3-knowledge_update_distractor-20261124-r1.log"),
            "commit": distractor["metadata"]["commit"],
        },
        "knowledge_update_oracle": {
            "run_dir": str(oracle_path.parent),
            "summary": str(oracle_path),
            "scores": str(oracle_path.parent / "stage_b_scores.csv"),
            "log": str(data / "logs/batch1-b3-knowledge_update_oracle-20261124-r1.log"),
            "commit": oracle["metadata"]["commit"],
        },
        "pippa_b3": {
            "run_dir": str(pippa_path.parent),
            "summary": str(pippa_path),
            "scores": str(pippa_path.parent / "stage_b_scores.csv"),
            "log": str(data / "logs/batch1-b3-pippa_state-20261124-r2.log"),
            "commit": pippa["metadata"]["commit"],
        },
        "pippa_c_partial": {
            "completed_shard": str(pippa_c_partial_path.parent),
            "partial_summary": str(pippa_c_partial_path),
            "failed_shards": [
                str(data / "runs/stage_c/batch1-c-pippa-shard0-20261124-r2"),
                str(data / "runs/stage_c/batch1-c-pippa-shard0-20261124-r3"),
            ],
            "log": str(data / "logs/batch1-c-pippa-shard1-20261124-r2.log"),
            "commit": pippa_c_partial["metadata"]["commit"],
        },
    }

    machine_summary = {
        "project": "ACL_SeaHaze P0b Batch 1",
        "date": "2026-11-24",
        "gates": {
            "ritual_b3": rules_b3_source["decision"],
            "ritual_c": rules_c_source["decision"],
            "knowledge_update_distractor_b3": distractor_source["decision"],
            "knowledge_update_oracle_b3": oracle_source["decision"],
            "pippa_b3": pippa_source["decision"],
            "pippa_c": {
                "complete": False,
                "completed_status_rows": pippa_c_source["status_n"],
                "expected_status_rows": 16,
                "partial_decision_not_valid_as_full_gate": pippa_c_source["decision"],
            },
            "stage_d": {
                "run": False,
                "reason": "Ritual C-1 failed; Stage D is gated on ritual B3 and C-1 passing.",
            },
        },
        "rule_stage_a_error_by_arrangement_and_input": stage_a_inputs[
            "error_by_arrangement_and_input"
        ],
        "rules_b3_default": stage_bc["b3_default"],
        "rules_c_errors": stage_bc["c_error_by_arrangement_and_setting"],
        "rules_c_counts": stage_bc["c_counts"],
        "rules_c1_definition": stage_bc["c1_definition"],
        "rules_c2_denominator": stage_bc["c2_denominator"],
        "other_sources": {
            "knowledge_update_distractor": distractor_source,
            "knowledge_update_oracle": oracle_source,
            "pippa_b3": pippa_source,
            "pippa_c_partial_shard": pippa_c_source,
        },
        "artifacts": artifacts,
        "anomalies": [
            "PIPPA B3 first attempt OOM on shared GPU0; resumed successfully on GPU0 after it freed.",
            "Ritual C r1 rejected reused patches because loaded CPU tensors were not moved "
            "to the model device; fixed by ad047ed.",
            "PIPPA C r1 exited before model load because non-ritual C still required a ritual reference-set field.",
            "PIPPA C r2 shard0 OOM on GPU0; no rows persisted.",
            "PIPPA C r3 shard0 retried on GPU1 and OOM again at the same long-context "
            "attention allocation; no rows persisted.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "final_summary.json", machine_summary)

    rules_demo_paraphrase = rules_b3_source["reference_sets"]["demonstration"]["paraphrase"]
    lines = [
        "# ACL SeaHaze P0b Batch 1 Final Summary",
        "",
        "Date: 2026-11-24",
        "",
        "## Gate summary",
        "",
        "| Gate | Result | Key finding |",
        "|---|---:|---|",
        "| Ritual B3 | PASS | Demonstration set: 55 segments; "
        f"paraphrase Δ_patch {rules_demo_paraphrase['delta_patch']['mean']:.4f}, "
        f"Δ_ctx {rules_demo_paraphrase['delta_context']['mean']:.4f} |",
        f"| Ritual C | FAIL | C-1 high {rules_c_source['c1_b_minus_a']['high']:.4f} > 0; "
        f"C-2 low {rules_c_source['c2_rec_b']['low']:.4f} < 0 |",
        f"| Knowledge update short distractor B3 | FAIL | "
        f"Δ_patch {distractor_source['delta_patch']['mean']:.4f} < "
        f"0.5 × Δ_ctx {distractor_source['delta_context']['mean']:.4f} |",
        f"| Knowledge update oracle B3 | FAIL | "
        f"Δ_patch {oracle_source['delta_patch']['mean']:.4f} < "
        f"0.5 × Δ_ctx {oracle_source['delta_context']['mean']:.4f} |",
        f"| PIPPA state B3 | PASS | Δ_patch {pippa_source['delta_patch']['mean']:.4f}, "
        f"interval low {pippa_source['delta_patch']['low']:.4f} |",
        "| PIPPA state C | INCOMPLETE | 8/16 questions completed; "
        "shard0 OOMed twice, so a full gate cannot be computed |",
        "| Stage D | NOT RUN | Blocked by ritual C-1 failure |",
        "",
        "## Rule Stage A: error by arrangement and input",
        "",
        "Cells are error rate with 95% bootstrap interval. `last` is the final session; `third` is session 3.",
        "",
        "| Arrangement | n | full | last | third | ideal | append |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arrangement in ("hold", "modify", "withdraw"):
        values = stage_a_inputs["error_by_arrangement_and_input"][arrangement]
        n = stage_a_inputs["n_by_arrangement"][arrangement]
        cells = " | ".join(_interval_text(values[name]) for name in ("full", "last", "third", "ideal", "append"))
        lines.append(f"| {arrangement} | {n} | {cells} |")

    lines.extend(
        [
            "",
            "The original Stage A run is `53e0c2d`. The `last`/`third` supplement ran at "
            f"`{stage_a_inputs['metadata']['commit']}` and does not overwrite the original scores.",
            "",
            "## Ritual B3: default reference set",
            "",
            "| Trigger form | n | Δ_patch | Δ_ctx |",
            "|---|---:|---:|---:|",
        ]
    )
    for trigger in ("original", "paraphrase"):
        value = stage_bc["b3_default"][trigger]
        lines.append(
            f"| {trigger} | {value['delta_patch']['n']} | "
            f"{_interval_text(value['delta_patch'])} | {_interval_text(value['delta_context'])} |"
        )

    lines.extend(
        [
            "",
            "## Ritual C: error by arrangement and setting",
            "",
            "- a = full context",
            "- b = patch + new context",
            "- c = new context only",
            "- d = patch only",
            "",
            "| Arrangement | a | b | c | d |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for arrangement in ("modify", "withdraw"):
        values = stage_bc["c_error_by_arrangement_and_setting"][arrangement]
        lines.append(
            "| "
            + arrangement
            + " | "
            + " | ".join(_interval_text(values[name]) for name in ("a", "b", "c", "d"))
            + " |"
        )

    c1 = stage_bc["c1_definition"]
    c2 = stage_bc["c2_denominator"]
    lines.extend(
        [
            "",
            "### C-1 and C-2 definitions",
            "",
            f"- C-1 = paired bootstrap mean of `b_margin - a_margin`: "
            f"{c1['estimate_mean_nats']:.4f} nats, 95% CI "
            f"[{c1['interval_nats'][0]:.4f}, {c1['interval_nats'][1]:.4f}]. "
            "The highlighted 20.2535 is the upper bound. Positive direction means b is less stale-biased than a.",
            "- Margins are summed token log-probability differences in nats, not token averages.",
            "- 114 questions = 18 effective modify + 20 effective withdraw base segments, "
            "each expanded to 3 paraphrased triggers.",
            f"- C-2 denominator Σ(ℓ_a−ℓ_c) = {c2['total']:.6f} nats; "
            f"modify = {c2['by_arrangement']['modify']:.6f}, "
            f"withdraw = {c2['by_arrangement']['withdraw']:.6f}; recall rows = {c2['recall_rows']}.",
            "",
            "## Other sources",
            "",
            "| Source | n | Δ_patch | Δ_ctx | Decision |",
            "|---|---:|---:|---:|---:|",
            f"| short distractor | {distractor_source['n']} | "
            f"{_interval_text(distractor_source['delta_patch'])} | "
            f"{_interval_text(distractor_source['delta_context'])} | FAIL |",
            f"| oracle | {oracle_source['n']} | {_interval_text(oracle_source['delta_patch'])} | "
            f"{_interval_text(oracle_source['delta_context'])} | FAIL |",
            f"| PIPPA state | {pippa_source['n']} | {_interval_text(pippa_source['delta_patch'])} | "
            f"{_interval_text(pippa_source['delta_context'])} | PASS |",
            "",
            "## PIPPA C partial result",
            "",
            "Only shard1 completed (8/8). The failed shard0 has no persisted status or recall rows after two OOMs.",
            "",
            f"- Partial C-1: mean {pippa_c_source['c1_b_minus_a']['mean']:.6f}, "
            f"95% CI [{pippa_c_source['c1_b_minus_a']['low']:.6f}, {pippa_c_source['c1_b_minus_a']['high']:.6f}].",
            f"- Partial C-2: mean {pippa_c_source['c2_rec_b']['mean']:.6f}, "
            f"95% CI [{pippa_c_source['c2_rec_b']['low']:.6f}, {pippa_c_source['c2_rec_b']['high']:.6f}].",
            "- These are descriptive only; the 8-question shard summary is not a valid 16-question gate.",
            "",
            "## Artifacts and commits",
            "",
        ]
    )
    for name, values in artifacts.items():
        commits = values.get("data_commits") or [values.get("commit")]
        location = values.get("run_dir", values.get("output", values.get("completed_shard")))
        commit_text = ", ".join(str(value) for value in commits if value)
        lines.append(f"- `{name}`: {location}; commits `{commit_text}`")
        for key in ("summary", "scores", "csv", "status", "recall", "log", "partial_summary"):
            if values.get(key):
                lines.append(f"  - {key}: `{values[key]}`")

    lines.extend(["", "## Anomalies", ""])
    lines.extend(f"- {value}" for value in machine_summary["anomalies"])
    lines.extend(
        [
            "",
            "## Final interpretation",
            "",
            "Ritual B3 transferred enough behavior for the demonstration-reference gate, but the C test "
            "did not preserve old content and did not beat full context, so Stage D is correctly blocked. "
            "PIPPA B3 passed, but C could not be completed under shared-GPU memory constraints. "
            "The knowledge-update variants retained positive patch transfer but remained below half of "
            "their full-context advantage.",
        ]
    )
    (args.output_dir / "FINAL_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

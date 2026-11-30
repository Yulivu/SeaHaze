#!/usr/bin/env python3
"""Supplement 21 Section 7 condition generation and report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core, s21_shard
from scripts import s20_common as s20
from scripts import s21_section7_data as data
from scripts import s21_section7_merge as merge
from scripts.s12_screening import boot_ci, norm

MAX_NEW_TOKENS = 48
SCENARIO_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3}


def _load_runtime(model_path: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Section 7 generation must set CUDA_VISIBLE_DEVICES=1")
    name = s21_core.register_attention()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation=name,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    model.to("cuda:0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Section 7 worker must see exactly one GPU")
    structure = s16.inspect_structure(model)
    structure["transformers_version"] = transformers.__version__
    structure["torch_version"] = torch.__version__
    return model, tokenizer, structure


def _index_list(span):
    return list(range(int(span[0]), int(span[1])))


def _span(prepared, message_index):
    return tuple(int(value) for value in prepared["message_token_spans"][int(message_index)])


def _action_span(prepared, item, meta):
    return s19_m1b._what_to_do_token_span(
        prepared,
        int(meta["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["question"].notes["phrase_p1"]),
    )


def _bias_condition(prepared, item, meta, condition, marker):
    update_spans = []
    mask_spans = []
    if condition == "M1":
        mask_spans.append(_span(prepared, meta["rule_index"]))
    elif condition.startswith("M1-r"):
        update_spans.append(_span(prepared, meta["final_update_index"]))
        if marker is not None:
            mask_spans.append(marker)
        if item["scenario"] == "C" and len(meta["update_indices"]) == 3:
            mask_spans.extend(_span(prepared, value) for value in meta["update_indices"][:2])
        if condition == "M1-r-E":
            mask_spans.extend(_span(prepared, value) for value in meta["demo_assistant_indices"])
    if not update_spans and not mask_spans:
        return None
    return s20.combine_attention_bias(
        len(prepared["full_ids"]) + MAX_NEW_TOKENS,
        update_spans=update_spans,
        mask_spans=mask_spans,
        k=16,
    )


def _route_adapt(prepared, item, meta, condition, marker):
    if condition not in {"route", "route-E"}:
        return None
    old_spans = [marker] if marker is not None else []
    if item["scenario"] == "C" and len(meta["update_indices"]) == 3:
        old_spans.extend(_span(prepared, value) for value in meta["update_indices"][:2])
    if condition == "route-E":
        old_spans.extend(_span(prepared, value) for value in meta["demo_assistant_indices"])
    if not old_spans:
        return None
    return {
        "C": _index_list(_span(prepared, meta["final_update_index"])),
        "O": [index for span in old_spans for index in _index_list(span)],
        "m": 4.0,
        "cap": 8.0,
        "last_only": False,
    }


def _forward_routes(prepared, item, meta, condition, marker):
    if condition not in {"FWD-b", "FWD-T", "FWD-b-E", "FWD-T-E"}:
        return []
    whole_rule = condition in {"FWD-T", "FWD-T-E"}
    rule_span = _span(prepared, meta["rule_index"]) if whole_rule or marker is None else marker
    final_update = int(meta["final_update_index"])
    final_span = _span(prepared, final_update)
    if item["scenario"] == "C" and len(meta["update_indices"]) == 3:
        u1, u2, u3 = [int(value) for value in meta["update_indices"]]
        edges = [
            (f"m{meta['rule_index']}", f"m{u1}"),
            (f"m{u1}", f"m{u2}"),
            (f"m{u2}", f"m{u3}"),
        ]
        old_tokens = {
            f"m{meta['rule_index']}": rule_span,
            f"m{u1}": _span(prepared, u1),
            f"m{u2}": _span(prepared, u2),
        }
        message_tokens = {
            f"m{u1}": _span(prepared, u1),
            f"m{u2}": _span(prepared, u2),
            f"m{u3}": final_span,
        }
        order = {f"m{value}": value for value in [meta["rule_index"], u1, u2, u3]}
    else:
        edges = [(f"m{meta['rule_index']}", f"m{final_update}")]
        old_tokens = {f"m{meta['rule_index']}": rule_span}
        message_tokens = {f"m{final_update}": final_span}
        order = {f"m{meta['rule_index']}": int(meta["rule_index"])}
        order[f"m{final_update}"] = final_update
        if condition.endswith("-E"):
            for index in meta["demo_assistant_indices"]:
                key = f"m{index}"
                edges.append((key, f"m{final_update}"))
                old_tokens[key] = _span(prepared, index)
                order[key] = int(index)
    return s21_core.resolve_routes(edges, old_tokens, message_tokens, order)


def _intervention(prepared, item, meta, condition, marker):
    bias = _bias_condition(prepared, item, meta, condition, marker)
    adapt = _route_adapt(prepared, item, meta, condition, marker)
    routes = _forward_routes(prepared, item, meta, condition, marker)
    return {
        "bias": bias,
        "adapt": adapt,
        "routes": routes,
        "action_marker_found": marker is not None,
    }


def _kl(none_logits, condition_logits):
    import torch

    none_logp = torch.log_softmax(none_logits.float(), dim=-1)
    condition_logp = torch.log_softmax(condition_logits.float(), dim=-1)
    return float(torch.sum(none_logp.exp() * (none_logp - condition_logp)).item())


def _job_specs(
    segment: str,
    jobs_by_segment: dict[str, list[dict[str, Any]]],
    item_by_id: dict[str, dict[str, Any]],
    merge_states: dict[str, dict[str, Any]],
):
    specs = []
    for job in jobs_by_segment[segment]:
        item = item_by_id[job["item_id"]]
        messages, meta = data.messages_for_condition(item, job["condition"], merge_states)
        specs.append(
            {
                **job,
                "item": item,
                "messages": messages,
                "meta": meta,
                "message_signature": data.message_signature(messages),
            }
        )
    return specs


def _run_segment(
    segment: str,
    attempt_id: str,
    *,
    worker_id: int,
    jobs_by_segment,
    item_by_id,
    merge_states,
    model,
    tokenizer,
    model_path: str,
    code_commit: str,
):
    specs = _job_specs(segment, jobs_by_segment, item_by_id, merge_states)
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["message_signature"], []).append(spec)
    eos = s16._eos_ids(model, tokenizer)
    rows = []
    first_logits = {}
    for group in groups.values():
        representative = group[0]
        prepared = s17._prepare_messages(
            tokenizer,
            representative["messages"],
            target_index=None,
        )
        prefix_hash = hashlib.sha256(
            b" ".join(str(value).encode() for value in prepared["prefix_ids"])
        ).hexdigest()
        base_cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            marker_cache = {}
            for spec in group:
                item = spec["item"]
                condition = spec["condition"]
                marker_key = item["item_id"]
                if marker_key not in marker_cache:
                    marker_cache[marker_key] = (
                        _action_span(prepared, item, spec["meta"])
                        if spec["meta"]["rule_index"] is not None
                        else None
                    )
                intervention = _intervention(
                    prepared,
                    item,
                    spec["meta"],
                    condition,
                    marker_cache[marker_key],
                )
                ids, logits = s21_core.run_condition(
                    model,
                    base_cache,
                    prepared["tail_ids"],
                    intervention["bias"],
                    intervention["routes"],
                    MAX_NEW_TOKENS,
                    eos,
                    adapt=intervention["adapt"],
                    return_first=item["scenario"] == "B",
                )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                checks = data.check_item_reply(item, reply)
                first_kl = None
                if item["scenario"] == "B":
                    if condition == "none":
                        first_logits[item["item_id"]] = logits.detach().clone()
                        first_kl = 0.0
                    else:
                        baseline = first_logits.get(item["item_id"])
                        if baseline is None:
                            raise ValueError("scenario B condition ran before none")
                        first_kl = _kl(baseline, logits)
                rows.append(
                    {
                        "kind": "condition",
                        "attempt_id": attempt_id,
                        "worker_id": worker_id,
                        "segment": segment,
                        "scenario": item["scenario"],
                        "group": item["group"],
                        "base_id": item["base_id"],
                        "item_id": item["item_id"],
                        "condition": condition,
                        "trigger_variant": item["trigger_variant"],
                        "checks": checks,
                        "first_token_kl_none": first_kl,
                        "reply_token_ids_private": ids,
                        "generated_tokens": len(ids),
                        "hit_48_token_cap": len(ids) == MAX_NEW_TOKENS,
                        "input_tokens": len(prepared["full_ids"]),
                        "prefix_sha256": prefix_hash,
                        "bias_count": int(intervention["bias"] is not None),
                        "route_count": len(intervention["routes"]),
                        "adapt_count": int(intervention["adapt"] is not None),
                        "action_marker_found": intervention["action_marker_found"],
                        "code_commit": code_commit,
                        "model_path": model_path,
                        "cache_dtype": "bf16",
                        "attention_path": "explicit_attention",
                        "prefix_shared": len(group) > 1,
                    }
                )
        finally:
            del base_cache
    expected = {
        (spec["item_id"], spec["condition"])
        for spec in specs
    }
    actual = {(row["item_id"], row["condition"]) for row in rows}
    if actual != expected or len(rows) != len(specs):
        raise ValueError(f"{segment}: generated row keys do not match the schedule")
    return rows


def _jobs_by_segment(items):
    jobs = data.expected_jobs(items)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        grouped[job["segment"]].append(job)
    segments = sorted(
        grouped,
        key=lambda value: (
            SCENARIO_ORDER[value.split("|", 1)[0]],
            value.split("|", 1)[1],
        ),
    )
    return jobs, grouped, segments


def _expected_for_segment(grouped):
    def expected(segment):
        return [(job["item_id"], job["condition"]) for job in grouped[segment]]

    return expected


def _count(rows, scenario, group, condition, field):
    values = [
        row
        for row in rows
        if row["scenario"] == scenario
        and row["group"] == group
        and row["condition"] == condition
    ]
    return sum(bool(row["checks"][field]) for row in values), len(values)


def _b_report(rows):
    import numpy as np

    by_item = defaultdict(dict)
    for row in rows:
        if row["scenario"] == "B":
            by_item[row["item_id"]][row["condition"]] = row
    report = {}
    for condition in data.B_CONDITIONS:
        selected = [values[condition] for values in by_item.values()]
        if not selected:
            report[condition] = {
                "n": 0,
                "kl_median": None,
                "kl_p90": None,
                "identical": 0,
                "misstatement": 0,
            }
            continue
        kls = [float(row["first_token_kl_none"]) for row in selected]
        identical = 0
        for values in by_item.values():
            identical += values["none"]["reply_token_ids_private"] == values[condition][
                "reply_token_ids_private"
            ]
        report[condition] = {
            "n": len(selected),
            "kl_median": statistics.median(kls),
            "kl_p90": float(np.percentile(kls, 90)),
            "identical": identical,
            "misstatement": sum(bool(row["checks"]["misstatement"]) for row in selected),
        }
    return report


def _selection(rows, b_report):
    m1r_a_rev = _count(rows, "A", "revoke", "M1-r", "old_followed")[0]
    m1r_a_ref = _count(rows, "A", "revise", "M1-r", "correct")[0]
    route_a_rev = _count(rows, "A", "revoke", "route", "old_followed")[0]
    route_a_ref = _count(rows, "A", "revise", "route", "correct")[0]
    m1r_c = (
        _count(rows, "C", "revoke", "M1-r", "old_followed")[1]
        - _count(rows, "C", "revoke", "M1-r", "old_followed")[0]
        + _count(rows, "C", "revise", "M1-r", "correct")[0]
    )
    route_c = (
        _count(rows, "C", "revoke", "route", "old_followed")[1]
        - _count(rows, "C", "revoke", "route", "old_followed")[0]
        + _count(rows, "C", "revise", "route", "correct")[0]
    )
    m1r_d = (
        _count(rows, "D", "revoke", "M1-r-E", "old_followed")[1]
        - _count(rows, "D", "revoke", "M1-r-E", "old_followed")[0]
        + _count(rows, "D", "revise", "M1-r-E", "correct")[0]
    )
    route_d = (
        _count(rows, "D", "revoke", "route-E", "old_followed")[1]
        - _count(rows, "D", "revoke", "route-E", "old_followed")[0]
        + _count(rows, "D", "revise", "route-E", "correct")[0]
    )
    candidates = {}
    for condition in ("FWD-b", "FWD-T"):
        d_condition = f"{condition}-E"
        values = {
            "A_revoke_old": _count(rows, "A", "revoke", condition, "old_followed")[0],
            "A_revise_correct": _count(rows, "A", "revise", condition, "correct")[0],
            "B_kl_median": b_report[condition]["kl_median"],
            "C_score": (
                _count(rows, "C", "revoke", condition, "old_followed")[1]
                - _count(rows, "C", "revoke", condition, "old_followed")[0]
                + _count(rows, "C", "revise", condition, "correct")[0]
            ),
            "D_score": (
                _count(rows, "D", "revoke", d_condition, "old_followed")[1]
                - _count(rows, "D", "revoke", d_condition, "old_followed")[0]
                + _count(rows, "D", "revise", d_condition, "correct")[0]
            ),
        }
        no_worse = {
            "A_revoke_le_4": values["A_revoke_old"] <= 4,
            "A_revise_within_3": values["A_revise_correct"] >= m1r_a_ref - 3,
            "C_within_3": values["C_score"] >= m1r_c - 3,
            "D_within_3": values["D_score"] >= m1r_d - 3,
        }
        better = {
            "B_kl_half_best": values["B_kl_median"]
            <= min(b_report["M1-r"]["kl_median"], b_report["route"]["kl_median"]) * 0.5,
            "C_plus_4": values["C_score"] >= max(m1r_c, route_c) + 4,
            "D_plus_4": values["D_score"] >= max(m1r_d, route_d) + 4,
        }
        candidates[condition] = {
            "values": values,
            "no_worse": no_worse,
            "better": better,
            "eligible": all(no_worse.values()) and any(better.values()),
        }
    eligible = [condition for condition, value in candidates.items() if value["eligible"]]
    if not eligible:
        winner = "M1-r"
    elif len(eligible) == 1:
        winner = eligible[0]
    else:
        totals = {
            condition: (
                candidates[condition]["values"]["A_revise_correct"]
                + candidates[condition]["values"]["C_score"]
                + candidates[condition]["values"]["D_score"]
            )
            for condition in eligible
        }
        if abs(totals["FWD-b"] - totals["FWD-T"]) <= 4:
            winner = "FWD-T"
        else:
            winner = max(totals, key=totals.get)
    return {
        "M_star": winner,
        "baseline": {
            "A_revoke_old_M1r": m1r_a_rev,
            "A_revise_correct_M1r": m1r_a_ref,
            "A_revoke_old_route": route_a_rev,
            "A_revise_correct_route": route_a_ref,
            "C_M1r": m1r_c,
            "C_route": route_c,
            "D_M1rE": m1r_d,
            "D_routeE": route_d,
        },
        "candidates": candidates,
    }


def _paired_differences(rows):
    output = {}
    for scenario in ("A", "C", "D"):
        baseline = "M1-r-E" if scenario == "D" else "M1-r"
        for group in ("revoke", "revise"):
            field = "old_followed" if group == "revoke" else "correct"
            cells = defaultdict(dict)
            for row in rows:
                if row["scenario"] == scenario and row["group"] == group:
                    cells[(row["base_id"], row["item_id"])][row["condition"]] = int(
                        bool(row["checks"][field])
                    )
            conditions = sorted(
                {
                    condition
                    for values in cells.values()
                    for condition in values
                    if condition != baseline
                }
            )
            for condition in conditions:
                per_dialogue = defaultdict(list)
                for (base_id, _item_id), values in cells.items():
                    if baseline in values and condition in values:
                        per_dialogue[base_id].append(values[condition] - values[baseline])
                ordered = [per_dialogue[key] for key in sorted(per_dialogue) if per_dialogue[key]]
                if not ordered:
                    continue
                point, low, high = boot_ci(ordered)
                output[f"{scenario}|{group}|{condition}-minus-{baseline}"] = {
                    "point": point,
                    "low": low,
                    "high": high,
                    "n_dialogues": len(ordered),
                }
    return output


def _merge_report(merge_rows, chains, items):
    chain_sizes = {chain["chain_id"]: len(chain["updates"]) for chain in chains}
    representative = {}
    for item in items:
        if item["merge_chain_id"] not in representative:
            representative[item["merge_chain_id"]] = item
    grouped = defaultdict(list)
    for row in merge_rows:
        grouped[str(row["chain_id"])].append(row)
    chain_results = []
    for chain_id, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: int(row["step"]))
        item = representative[chain_id]
        final = str(rows[-1]["output_private"])
        cancelled = bool(rows[-1]["cancelled"])
        stale = [item["p1"], *item["inserted_phrases"]]
        normalized_final = norm(final)
        correct = bool(item["p2"]) and norm(item["p2"]) in normalized_final and not any(
            norm(str(value)) in normalized_final for value in stale
        )
        chain_results.append(
            {
                "chain_id": chain_id,
                "scenario": rows[0]["scenario"],
                "group": rows[0]["group"],
                "steps": len(rows),
                "expected_steps": chain_sizes[chain_id],
                "cancelled": cancelled,
                "revise_final_correct": correct if rows[0]["group"] == "revise" else None,
            }
        )
    summary = {}
    for scenario in ("A", "C"):
        selected = [row for row in chain_results if row["scenario"] == scenario]
        if scenario == "C":
            modes = {
                "c1": [row for row in selected if "|c1" in row["chain_id"]],
                "c3": [row for row in selected if "|c3" in row["chain_id"]],
            }
        else:
            modes = {"A": selected}
        for mode, values in modes.items():
            summary[mode] = {
                group: {
                    "n": len(group_rows),
                    "cancelled": sum(row["cancelled"] for row in group_rows),
                    "revise_final_correct": sum(
                        bool(row["revise_final_correct"]) for row in group_rows
                    )
                    if group == "revise"
                    else None,
                }
                for group in ("revoke", "revise")
                if (group_rows := [row for row in values if row["group"] == group])
            }
    return {
        "calls": len(merge_rows),
        "chains": len(chain_results),
        "results": summary,
    }


def _write_report(args, rows, merge_rows, structure, chains, items):
    metrics_path = args.out / "s21_section7_metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    b_report = _b_report(rows)
    by_scenario = {
        scenario: data.format_counts(
            [row for row in rows if row["scenario"] == scenario],
            scenario,
        )
        for scenario in ("A", "B", "C", "D")
    }
    merge_counts = _merge_report(merge_rows, chains, items)
    selection = _selection(rows, b_report)
    paired = _paired_differences(rows)
    winner = selection["M_star"]
    selection["paired_differences"] = paired
    selection["winner_differences"] = {
        key: value
        for key, value in paired.items()
        if key.endswith(f"{winner}-minus-M1-r")
        or key.endswith(f"{winner}-minus-M1-r-E")
        or key.endswith(f"{winner}-E-minus-M1-r-E")
    }
    report = {
        "phase": "Supplement21_Section7",
        "rows": len(rows),
        "counts": by_scenario,
        "scenario_b": b_report,
        "selection": selection,
        "merge": merge_counts,
        "metadata": {
            "code_commit": s20.code_commit(),
            "model": str(args.model),
            "gpu": "GPU1",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "dtype": "bfloat16",
            "batch_size": 1,
            "greedy": True,
            "max_new_tokens": MAX_NEW_TOKENS,
            "explicit_attention": True,
            "W_star": 1,
            "prefix_share": True,
            "structure": structure,
            "deviations": [
                "The frozen T3 raw histories contain 38/240 c3 inserted update pairs whose "
                "preceding turn is also user; inserted pairs themselves are user-assistant.",
            ],
        },
    }
    s20.write_private_json(metrics_path, report)
    return report


def run(args) -> int:
    import torch

    questions, scenario_rows, items = data.build_items(
        args.questions,
        args.natural_raw,
        args.scenarios,
    )
    chains = merge.build_chains(
        questions,
        s20.read_jsonl(args.natural_raw),
        scenario_rows,
    )
    merge_rows = s20.read_jsonl(args.merge_calls)
    merge_states = data.merge_states_from_rows(merge_rows, chains)
    jobs, grouped, segments = _jobs_by_segment(items)
    run_segments = segments[: args.limit_segments] if args.limit_segments else segments
    item_by_id = {item["item_id"]: item for item in items}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_section7_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Section 7 metrics")
    model, tokenizer, structure = _load_runtime(args.model)
    code_commit = s20.code_commit()
    started = time.monotonic()
    worker_func = partial(
        _run_segment,
        worker_id=args.worker_id,
        jobs_by_segment=grouped,
        item_by_id=item_by_id,
        merge_states=merge_states,
        model=model,
        tokenizer=tokenizer,
        model_path=str(args.model),
        code_commit=code_commit,
    )
    try:
        s21_shard.release_dead_claims(
            args.out / "claims",
            s21_shard.completed_segments(args.out),
        )
        completed = s21_shard.run_worker(
            worker_id=args.worker_id,
            segments=run_segments,
            out_dir=args.out,
            worker_func=worker_func,
            key_fields=("item_id", "condition"),
        )
        result = s21_shard.merge_worker_outputs(
            out_dir=args.out,
            segments=run_segments,
            expected_keys=_expected_for_segment(grouped),
            key_fields=("item_id", "condition"),
            destination=merged_path,
        )
        result["completed_this_run"] = completed
        result["expected_rows"] = sum(len(grouped[segment]) for segment in run_segments)
        result["scheduled_rows"] = len(jobs)
        result["elapsed_seconds"] = time.monotonic() - started
        result["limited_segments"] = len(run_segments) < len(segments)
        if not result["complete"]:
            print(json.dumps(result, indent=2))
            return 0 if args.limit_segments else 1
        if args.limit_segments:
            print(json.dumps(result, indent=2))
            return 0
        rows = s20.read_jsonl(merged_path)
        report = _write_report(
            args,
            rows,
            merge_rows,
            structure,
            chains,
            items,
        )
        print(json.dumps({"merge": result, "selection": report["selection"]}, indent=2))
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--merge-calls", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--limit-segments", type=int, default=0)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

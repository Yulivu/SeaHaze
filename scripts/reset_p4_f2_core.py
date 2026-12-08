#!/usr/bin/env python3
"""Build and finalize the P4 F2 ReSet-core candidate set."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_s4_build_items import TARGET_TOKENS, _truncate
from seahaze.data import _pippa_turns
from seahaze.prompts import pippa_persona
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.items import NEUTRAL_PROBES, build_probe_items
from seahaze.reset.phrases import load_phrase_table

TYPE_WEIGHTS = {
    "T1": 0.048353,
    "T2": 0.030000,
    "T3": 0.050372,
    "T4": 0.109069,
    "T5": 0.030000,
    "T6": 0.002498,
    "T7": 0.259767,
    "T8": 0.494141,
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _probe_pool(item: dict, rng: random.Random) -> list[str]:
    if item["reset_type"] == "T2":
        return [
            "Hello there, how are you?",
            "Good to see you again.",
            "Hi, what have you been thinking about?",
            "Hey, can we continue?",
        ]
    values = list(NEUTRAL_PROBES)
    rng.shuffle(values)
    return values


def _fresh_copy(item: dict, probe: str, suffix: str, *, control: bool) -> dict:
    copied = copy.deepcopy(item)
    copied["item_id"] = f"{item['item_id']}|probe{suffix}"
    copied["messages"][-1]["content"] = probe
    copied["setting"]["probe"] = probe
    copied["probe_kind"] = "control" if control else "same_operation"
    copied["twin_item_id"] = None
    copied["twin_of"] = None
    if control:
        copied["setting"]["operation"] = "control"
        copied["setting"]["ambiguity"] = "L0"
        copied["setting"]["control_value"] = copied["setting"].get("old_value")
        copied["setting"]["new_value"] = None
        copied["operation"] = "control"
        copied["ambiguity"] = "L0"
        copied["generation"] = {"needed": False, "ambiguity": "L0"}
        copied["l0_update_text_private"] = None
    return copied


def augment_history_items(
    items: list[dict],
    *,
    probes_per_setting: int,
    minimum_probes: int,
    seed: int,
) -> list[dict]:
    if probes_per_setting < 1 or minimum_probes < 1:
        raise ValueError("probe counts must be positive")
    rng = random.Random(seed)
    output = list(items)
    primary = [item for item in items if item.get("operation") != "control" and not item.get("twin_of")]
    for item in primary:
        control_extra = item["reset_type"] in {"T1", "T2", "T8"}
        for offset, probe in enumerate(
            _probe_pool(item, rng)[: max(0, probes_per_setting - 1)],
            start=2,
        ):
            output.append(
                _fresh_copy(
                    item,
                    probe,
                    f"{offset}",
                    control=control_extra,
                )
            )
    anchor = primary[0] if primary else None
    extra_index = 0
    while anchor is not None and len(output) < minimum_probes:
        probe = _probe_pool(anchor, rng)[extra_index % len(NEUTRAL_PROBES)]
        output.append(_fresh_copy(anchor, probe, f"m{extra_index + 1}", control=True))
        extra_index += 1
    return output


def _type_quotas(total: int) -> dict[str, int]:
    if total < 1:
        return {}
    special = {"T2": round(total * 0.03), "T5": round(total * 0.03)}
    remaining_total = total - sum(special.values())
    remaining_weights = {
        reset_type: weight
        for reset_type, weight in TYPE_WEIGHTS.items()
        if reset_type not in special
    }
    weight_sum = sum(remaining_weights.values())
    quotas = dict(special)
    assigned = 0
    ordered = sorted(remaining_weights)
    for reset_type in ordered[:-1]:
        value = round(remaining_total * remaining_weights[reset_type] / weight_sum)
        quotas[reset_type] = value
        assigned += value
    quotas[ordered[-1]] = remaining_total - assigned
    return quotas


def _select_even(rows: list[dict], count: int, seed: int) -> list[dict]:
    if count >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("base_id"))].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: str(row["item_id"]))
        rng.shuffle(values)
    ordered_bases = sorted(grouped)
    rng.shuffle(ordered_bases)
    selected = []
    offset = 0
    while len(selected) < count:
        added = False
        for base_id in ordered_bases:
            values = grouped[base_id]
            if offset < len(values) and len(selected) < count:
                selected.append(values[offset])
                added = True
        if not added:
            break
        offset += 1
    return selected


def _select_core(rows: list[dict], *, total: int, seed: int) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["reset_type"])].append(row)
    quotas = _type_quotas(min(total, len(rows)))
    selected = []
    selected_ids = set()
    for reset_type in sorted(grouped):
        chosen = _select_even(
            grouped[reset_type],
            quotas.get(reset_type, 0),
            seed + sum(ord(char) for char in reset_type),
        )
        selected.extend(chosen)
        selected_ids.update(row["item_id"] for row in chosen)
    if len(selected) < total:
        counts = Counter(row["reset_type"] for row in selected)
        remainder = []
        for reset_type, values in grouped.items():
            slack = quotas.get(reset_type, 0) - counts[reset_type]
            if slack > 0:
                candidates = [row for row in values if row["item_id"] not in selected_ids]
                remainder.extend(_select_even(candidates, slack, seed + 1))
        selected.extend(remainder[: total - len(selected)])
    return sorted(selected, key=lambda row: str(row["item_id"]))


def _composition(rows: list[dict]) -> dict:
    return {
        "items": len(rows),
        "base_dialogues": len({row["base_id"] for row in rows}),
        "history_units": len({row.get("history_id", row["item_id"]) for row in rows}),
        "by_type": dict(sorted(Counter(row["reset_type"] for row in rows).items())),
        "by_operation": dict(sorted(Counter(row["operation"] for row in rows).items())),
        "by_ambiguity": dict(sorted(Counter(row["ambiguity"] for row in rows).items())),
        "by_r": dict(sorted(Counter(str(row["r_count"]) for row in rows).items())),
    }


def build_candidates(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    table = load_phrase_table(args.table)
    records = _read_jsonl(args.sealed)
    ordered = sorted(records, key=lambda row: str(row["base_id"]))
    random.Random(args.seed).shuffle(ordered)
    reserve = ordered[: args.reserve_dialogues]
    active = ordered[args.reserve_dialogues :]
    items = []
    failures = Counter()
    for index, row in enumerate(active, start=1):
        record = row["record_private"]
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        messages = [{"role": "system", "content": persona}]
        messages.extend(turn.as_chat() for turn in _pippa_turns(record))
        messages = _truncate(tokenizer, messages, TARGET_TOKENS[row["length_bucket"]])
        for history_index in range(args.histories_per_dialogue):
            history_seed = args.seed + history_index * 1_000_003 + int(row["source_index"])
            history_id = f"{row['base_id']}|h{history_index}"
            try:
                built = build_probe_items(
                    base_id=history_id,
                    messages=messages,
                    history_tokens=TARGET_TOKENS[row["length_bucket"]],
                    phrase_table=table,
                    seed=history_seed,
                    twin_fraction=args.twin_fraction,
                    type_weights=TYPE_WEIGHTS,
                )
            except ValueError as error:
                failures[str(error)] += 1
                continue
            augmented = augment_history_items(
                built,
                probes_per_setting=args.probes_per_setting,
                minimum_probes=args.minimum_probes,
                seed=history_seed,
            )
            for item in augmented:
                item["base_id"] = row["base_id"]
                item["source_base_id"] = row["base_id"]
                item["history_id"] = history_id
                item["set_split"] = "core"
                items.append(item)
        if index % args.progress_every == 0 or index == len(active):
            print(
                json.dumps(
                    {
                        "phase": "p4_f2_build",
                        "done_dialogues": index,
                        "total_dialogues": len(active),
                        "candidate_items": len(items),
                    }
                ),
                flush=True,
            )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(args.out / "f2_candidates_private.jsonl", items)
    _write_jsonl(args.out / "f2_reserved_dialogues_private.jsonl", reserve)
    report = {
        **_composition(items),
        "sealed_dialogues": len(records),
        "used_dialogues": len(active),
        "reserved_dialogues": len(reserve),
        "reserved_nominal_items": len(reserve) * args.histories_per_dialogue * args.minimum_probes,
        "histories_per_dialogue": args.histories_per_dialogue,
        "probes_per_setting": args.probes_per_setting,
        "minimum_probes_per_history": args.minimum_probes,
        "generation_needed": sum(bool(row.get("generation", {}).get("needed")) for row in items),
        "failures": dict(failures),
        "seed": args.seed,
    }
    (args.out / "f2_build_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def finalize_candidates(args: argparse.Namespace) -> int:
    generated = _read_jsonl(args.generated)
    v2_items, v2_report = build_dev_v2(generated)
    selected = _select_core(v2_items, total=args.target_items, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(args.out / "reset_core_v2_private.jsonl", selected)
    report = {
        **_composition(selected),
        "generated_items": len(generated),
        "v2_items": len(v2_items),
        "target_items": args.target_items,
        "selected_items": len(selected),
        "v2": v2_report,
        "t2_fraction": sum(row["reset_type"] == "T2" for row in selected) / len(selected) if selected else None,
        "t5_fraction": sum(row["reset_type"] == "T5" for row in selected) / len(selected) if selected else None,
        "seed": args.seed,
    }
    (args.out / "f2_final_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("build", "finalize"), required=True)
    parser.add_argument("--sealed", type=Path)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--reserve-dialogues", type=int, default=300)
    parser.add_argument("--histories-per-dialogue", type=int, default=2)
    parser.add_argument("--probes-per-setting", type=int, default=3)
    parser.add_argument("--minimum-probes", type=int, default=6)
    parser.add_argument("--twin-fraction", type=float, default=0.3)
    parser.add_argument("--target-items", type=int, default=10_000)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()
    if not 1 <= args.histories_per_dialogue <= 5:
        parser.error("histories-per-dialogue must be between 1 and 5")
    if args.stage == "build":
        if args.sealed is None or args.table is None or args.tokenizer is None:
            parser.error("build requires --sealed, --table and --tokenizer")
        return build_candidates(args)
    if args.generated is None:
        parser.error("finalize requires --generated")
    return finalize_candidates(args)


if __name__ == "__main__":
    raise SystemExit(main())

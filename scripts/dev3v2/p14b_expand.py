#!/usr/bin/env python3
"""Task 3: expand the 10 existing type x operation benchmark cells to >=250.

Existing benchmark = core3 scale1 (360) + content-extra curated release (83),
443 items in 10 cells.  We fill each cell to 84 items per R in {1,4,8}
(252 per cell, 2520 total) from unused PIPPA source dialogs:
  * no source used by dev3, demo, core3/content-extra, sealed split, item7
    long8k runs, or item 479;
  * at most 3 new items per source dialog across all expansion phases;
  * content T1/T8 cells are planned/settled first (phase `content`), then the
    remaining six cells (phase `other`); T4/T6 revise cells are never touched;
  * same construction pipeline as core3 (plan_events/build_item, kind-only-v14
    prompt, checks + dual Qwen/Gemma list judges through p14b_core3 gen/settle).

Subcommands:
  plan    : build phase `content` or `other` candidate items/records/sources.
  curate  : select accepted items from a settled phase to fill cell deficits.
  combine : merge existing 443 + selected new items into expanded release.
  probes  : derive keep/mention probes on the new selected histories.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.dev3v2 import p14b_core3 as C
from scripts.dev3v2.p14b_probe_items import probe_items
from seahaze.prompts import pippa_persona
from seahaze.reset.fresh_assembly import _check_source, has_fresh_turn_boundaries
from seahaze.reset.fresh_source import normalize_source_macros

ROOT = C.ROOT
BASE_RELEASES = (
    ROOT / "runs/p14b/core3/scale1/release_private.json",
    ROOT / "runs/p14b/content_style/core3_content_extra/release_private.json",
)
BASE_ITEM_FILES = (
    ROOT / "runs/p14b/core3/scale1/items_private.json",
    ROOT / "runs/p14b/content_style/core3_content_extra/items_private.json",
)
CONTENT_CELLS = (("T1", "revoke"), ("T8", "revoke"), ("T1", "revise"), ("T8", "revise"))
OTHER_CELLS = (("T2", "revoke"), ("T2", "revise"), ("T3", "revoke"),
               ("T3", "revise"), ("T4", "revoke"), ("T6", "revoke"))
ALL_CELLS = CONTENT_CELLS + OTHER_CELLS
TARGET_PER_R = 84
SEED = "20261216-expand-v1"
PLAN_MARGIN = 1.4
MAX_SOURCE_ITEMS = 3
MAX_ITEM_TOKENS = 38000


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def base_items_by_cell():
    counts = Counter()
    sources = defaultdict(set)
    items = []
    for path in BASE_RELEASES:
        data = load(path)
        for item in data["items"]:
            items.append(item)
            key = (item["reset_type"], item["operation"], item["r_count"])
            counts[key] += 1
            sources[(item["reset_type"], item["operation"])].add(item["base_id"])
    return items, counts, sources


def excluded_sources():
    """All source dialogs used before Task 3 (metadata only; sealed split IDs)."""
    used: set[str] = set()
    # dev3 release
    dev = load(C.ROOT / C.RELEASE)
    used.update(i["base_id"] for i in dev["items"] if isinstance(i.get("base_id"), str))
    # demo pilot assignments
    raw = load(C.ROOT / C.DEMO)
    for row in raw.get("assignments", raw if isinstance(raw, list) else []):
        if isinstance(row, dict) and isinstance(row.get("source_id"), str):
            used.add(row["source_id"])
    # core3 scale1 + content-extra construction pools and releases
    for path in BASE_ITEM_FILES + BASE_RELEASES:
        data = load(path)
        rows = data["items"] if isinstance(data, dict) else data
        for item in rows:
            if isinstance(item, dict):
                for field in ("base_id", "source_id"):
                    value = item.get(field)
                    if isinstance(value, str) and value.startswith("pippa|"):
                        used.add(value)
    # sealed split IDs (IDs only; never open sealed item/release content here)
    from scripts.dev3v2.p14b_sealed300_plan import sealed_ids
    used.update(sealed_ids())
    # item7 long8k families (items, releases, source maps)
    for directory in (C.ROOT / "runs/p14b/long8k").glob("*"):
        if not directory.is_dir():
            continue
        for name in ("items_private.json", "release_private.json",
                     "sources_private.json", "plan_private.json"):
            path = directory / name
            data = load(path) if path.exists() else None
            if not isinstance(data, dict):
                continue
            rows = data.get("items")
            if isinstance(rows, list):
                for item in rows:
                    if isinstance(item, dict):
                        for field in ("base_id", "source_id"):
                            value = item.get(field)
                            if isinstance(value, str) and value.startswith("pippa|"):
                                used.add(value)
            if isinstance(data.get("sources"), dict):
                used.update(k for k in data["sources"] if k.startswith("pippa|"))
    # sealed source split ids from release metadata is forbidden; split covers it.
    used.add("pippa|000479")
    return used


def eligible_pool():
    cache = load(C.ROOT / "runs/p14b/core3/scale1/eligible_private.json")
    if not cache:
        raise FileNotFoundError("eligible_private.json missing")
    if cache.get("source_sha256") != hashlib.sha256(C.PIPPA.read_bytes()).hexdigest():
        raise RuntimeError("eligible cache hash mismatch")
    ids = cache["ids"]
    used = excluded_sources()
    pool = [sid for sid in ids if sid not in used]
    return ids, used, pool




def merged_source_messages(record):
    """PIPPA source messages with adjacent same-speaker turns merged by newline.

    Dataset eligibility (scripts/reset_fresh_pippa_ids.eligible) uses
    seahaze.data._pippa_turns, which merges adjacent raw PIPPA turns before
    dialogue checks.  ``fresh_source._messages`` keeps raw turns unmerged and
    therefore fails the alternation gate for many eligible dialogues.  Task 3
    uses the same merged representation for the new sources: persona and turn
    text normalisation are identical to ``_messages``; only adjacent turns from
    the same speaker are joined with a newline, preserving order and all text.
    """
    if not isinstance(record, dict) or not isinstance(record.get("conversation"), list):
        raise ValueError("invalid fresh source record")
    bot_name = str(record.get("bot_name", "Assistant"))
    persona = normalize_source_macros(
        pippa_persona(bot_name, str(record.get("bot_description", "")),
                      str(record.get("bot_definitions", ""))), bot_name)
    raw = [{"role": "system", "content": persona}]
    for turn in record["conversation"]:
        if (not isinstance(turn, dict) or type(turn.get("is_human")) is not bool
                or not isinstance(turn.get("message"), str)):
            raise ValueError("invalid fresh source turn")
        raw.append({"role": "user" if turn["is_human"] else "assistant",
                    "content": normalize_source_macros(turn["message"], bot_name)})
    merged = [raw[0]]
    for message in raw[1:]:
        if merged[-1]["role"] == message["role"]:
            merged[-1] = {"role": message["role"],
                          "content": f"{merged[-1]['content']}\n{message['content']}".strip()}
        else:
            merged.append(message)
    _check_source(merged)
    if not has_fresh_turn_boundaries(merged):
        raise ValueError("merged source does not alternate turns")
    return merged

def cell_key(kind, op, r):
    return f"{kind}:{op}:R{r}"


def source_token_len(tokenizer, source_messages, item):
    idx = item["positions"]["probe_message_index"]
    msgs = item["messages"][:idx + 1]
    ids = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=False)
    return len(ids)


def plan(args):
    phase = args.phase
    cells = CONTENT_CELLS if phase == "content" else OTHER_CELLS
    prefix = "expc" if phase == "content" else "expo"
    out = args.out / phase
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out / "items_private.json").exists():
        raise FileExistsError(f"expansion plan already exists: {out}")
    base, existing, _ = base_items_by_cell()
    if len(base) != 443:
        raise RuntimeError(f"expected 443 existing benchmark items, got {len(base)}")
    if {(k, op) for k, op, _ in existing} != set(ALL_CELLS):
        raise RuntimeError(f"unexpected existing cell set: {sorted(existing)}")

    ids, used, pool = eligible_pool()
    rng = random.Random(int.from_bytes(C.rank(SEED, "pool-order"), "big"))
    order = list(pool)
    rng.shuffle(order)
    order_index = {sid: i for i, sid in enumerate(order)}
    ledger_path = args.out / "source_usage_private.json"
    ledger = load(ledger_path, {"version": 1, "usage": {}})
    usage = Counter(ledger.get("usage", {}))
    for sid, n in list(usage.items()):
        if n > MAX_SOURCE_ITEMS:
            raise RuntimeError(f"source usage exceeds limit: {sid} {n}")

    targets = []
    target_summary = {}
    for kind, op in cells:
        for r in (1, 4, 8):
            need = max(0, TARGET_PER_R - existing.get((kind, op, r), 0))
            planned = int(math.ceil(need * args.margin)) if need else 0
            targets.extend([(kind, op, r)] * planned)
            target_summary[cell_key(kind, op, r)] = {
                "existing": existing.get((kind, op, r), 0),
                "need": need, "planned": planned,
            }
    trng = random.Random(int.from_bytes(C.rank(SEED, phase, "targets"), "big"))
    trng.shuffle(targets)

    phrases = load(C.PHRASES)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    offsets = C.source_offsets(C.PIPPA)
    failed_sources: set[str] = set()
    failures: Counter = Counter()
    failure_examples = []
    items, records, sources = [], {}, {}

    # Iterate shuffled source pool in passes.  Within a pass each source is
    # offered at most once; across passes a source may contribute up to 3
    # successfully constructed items in total.
    pass_index = 0
    source_cursor = 0
    current_pass: list[str] = []
    while len(items) < len(targets) and pass_index < MAX_SOURCE_ITEMS + 1:
        available = [sid for sid in order
                     if sid not in failed_sources and usage[sid] < MAX_SOURCE_ITEMS]
        if not available:
            break
        # least-used first, stable by shuffled order; re-sort each pass
        current_pass = sorted(available, key=lambda sid: (usage[sid], order_index[sid]))
        source_cursor = 0
        pass_index += 1
        while source_cursor < len(current_pass) and len(items) < len(targets):
            sid = current_pass[source_cursor]
            source_cursor += 1
            if usage[sid] >= MAX_SOURCE_ITEMS:
                continue
            index = int(sid.split("|")[1])
            try:
                with C.PIPPA.open("rb") as handle:
                    handle.seek(offsets[index])
                    record = json.loads(handle.readline())
                messages = merged_source_messages(record)
                if not C.has_fresh_turn_boundaries(messages):
                    failed_sources.add(sid)
                    failures["boundaries"] += 1
                    continue
            except Exception as exc:  # noqa: BLE001
                failed_sources.add(sid)
                failures["source"] += 1
                failure_examples.append({"reason": "source", "error": type(exc).__name__})
                continue
            kind, op, r_count = targets[len(items)]
            number = len(items) + 1
            assignment = {
                "source_id": sid, "reset_type": kind, "operation": op,
                "r_count": r_count,
                "event_seed": int.from_bytes(
                    C.rank(SEED, phase, sid, usage[sid]), "big") % (2**63),
            }
            try:
                events = C.plan_events(assignment, phrases)
                item, recs = C.build_item(sid, messages, assignment, events,
                                          {"qwen": tok}, number)
                length = source_token_len(tok, messages, item)
            except Exception as exc:  # noqa: BLE001
                failures["construction"] += 1
                if len(failure_examples) < 10:
                    failure_examples.append({"reason": "construction",
                                             "error": type(exc).__name__})
                continue
            if length > MAX_ITEM_TOKENS:
                failed_sources.add(sid)
                failures["too_long"] += 1
                continue
            item_id = f"{prefix}|{number:04d}|{sid}|R{r_count}|{op}"
            item["item_id"] = item_id
            item["token_len_qwen"] = length
            items.append(item)
            records[item_id] = recs
            sources.setdefault(sid, messages)
            usage[sid] += 1
            if len(items) % 50 == 0:
                ledger["usage"] = {k: v for k, v in sorted(usage.items()) if v}
                dump(ledger_path, ledger)
                print(json.dumps({"phase": "expand_plan", "stage": phase,
                                  "items": len(items), "target": len(targets)}), flush=True)
    ledger["usage"] = {k: v for k, v in sorted(usage.items()) if v}
    dump(ledger_path, ledger)
    if len(items) != len(targets):
        raise RuntimeError(f"planned {len(items)}/{len(targets)} items; failures={dict(failures)}")
    C.private_write(out / "items_private.json", items)
    C.private_write(out / "records_private.json", records)
    C.private_write(out / "sources_private.json", sources)
    summary = {
        "stage": "expand_plan", "phase": phase,
        "items": len(items), "targets": len(targets),
        "seed": SEED, "margin": args.margin,
        "cells": target_summary,
        "planned_by_cell_r": dict(sorted(Counter(
            cell_key(i["reset_type"], i["operation"], i["r_count"]) for i in items).items())),
        "distinct_sources": len({i["base_id"] for i in items}),
        "max_items_per_source_phase": max(Counter(i["base_id"] for i in items).values()),
        "source_usage_after": {
            "sources_used": len(usage),
            "max": max(usage.values()) if usage else 0,
            "counts": dict(sorted(Counter(usage.values()).items())),
        },
        "pool": len(pool), "eligible": len(ids), "excluded_before": len(used),
        "failures": dict(failures), "failure_examples": failure_examples[:5],
    }
    C.dump(out / "plan_private.json", summary)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("failure_examples",)}, ensure_ascii=False), flush=True)
    return summary



def topup(args):
    """Build a small same-cell top-up plan using the shared source ledger."""
    phase = args.phase
    kind, op, r_count = args.cell.split(":")
    r_count = int(r_count.lstrip("R"))
    out = args.run_dir
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out / "items_private.json").exists():
        raise FileExistsError(f"topup plan already exists: {out}")
    ids, used, pool = eligible_pool()
    rng = random.Random(int.from_bytes(
        C.rank(SEED, phase, "topup", args.cell, args.round), "big"))
    order = list(pool)
    rng.shuffle(order)
    order_index = {sid: i for i, sid in enumerate(order)}
    ledger_path = args.ledger
    ledger = load(ledger_path, {"version": 1, "usage": {}})
    usage = Counter(ledger.get("usage", {}))
    targets = [(kind, op, r_count)] * args.count
    phrases = load(C.PHRASES)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    offsets = C.source_offsets(C.PIPPA)
    failed_sources: set[str] = set()
    failures: Counter = Counter()
    failure_examples = []
    items, records, sources = [], {}, {}
    pass_index = 0
    while len(items) < len(targets) and pass_index < MAX_SOURCE_ITEMS + 1:
        available = [sid for sid in order
                     if sid not in failed_sources and usage[sid] < MAX_SOURCE_ITEMS]
        if not available:
            break
        current_pass = sorted(available, key=lambda sid: (usage[sid], order_index[sid]))
        source_cursor = 0
        pass_index += 1
        while source_cursor < len(current_pass) and len(items) < len(targets):
            sid = current_pass[source_cursor]
            source_cursor += 1
            if usage[sid] >= MAX_SOURCE_ITEMS:
                continue
            index = int(sid.split("|")[1])
            try:
                with C.PIPPA.open("rb") as handle:
                    handle.seek(offsets[index])
                    record = json.loads(handle.readline())
                messages = merged_source_messages(record)
                if not C.has_fresh_turn_boundaries(messages):
                    failed_sources.add(sid)
                    failures["boundaries"] += 1
                    continue
            except Exception as exc:  # noqa: BLE001
                failed_sources.add(sid)
                failures["source"] += 1
                if len(failure_examples) < 10:
                    failure_examples.append({"reason": "source", "error": type(exc).__name__})
                continue
            kk, oo, rr = targets[len(items)]
            number = len(items) + 1
            assignment = {
                "source_id": sid, "reset_type": kk, "operation": oo,
                "r_count": rr,
                "event_seed": int.from_bytes(
                    C.rank(SEED, phase, "topup", args.round, sid, usage[sid]), "big") % (2**63),
            }
            try:
                events = C.plan_events(assignment, phrases)
                item, recs = C.build_item(sid, messages, assignment, events,
                                          {"qwen": tok}, number)
                length = source_token_len(tok, messages, item)
            except Exception as exc:  # noqa: BLE001
                failures["construction"] += 1
                if len(failure_examples) < 10:
                    failure_examples.append({"reason": "construction",
                                             "error": type(exc).__name__})
                continue
            if length > MAX_ITEM_TOKENS:
                failed_sources.add(sid)
                failures["too_long"] += 1
                continue
            item_id = f"expct{args.round}|{number:04d}|{sid}|R{rr}|{oo}"
            item["item_id"] = item_id
            item["token_len_qwen"] = length
            items.append(item)
            records[item_id] = recs
            sources.setdefault(sid, messages)
            usage[sid] += 1
    ledger["usage"] = {k: v for k, v in sorted(usage.items()) if v}
    dump(ledger_path, ledger)
    if len(items) != len(targets):
        raise RuntimeError(f"topup planned {len(items)}/{len(targets)}: {dict(failures)}")
    C.private_write(out / "items_private.json", items)
    C.private_write(out / "records_private.json", records)
    C.private_write(out / "sources_private.json", sources)
    summary = {"stage": "expand_topup", "phase": phase, "cell": args.cell,
               "round": args.round, "items": len(items),
               "distinct_sources": len({i["base_id"] for i in items}),
               "max_per_source": max(Counter(i["base_id"] for i in items).values()),
               "failure_counts": dict(failures), "failure_examples": failure_examples[:5],
               "source_usage_after": {
                   "sources_used": len(usage), "max": max(usage.values()) if usage else 0,
                   "counts": dict(sorted(Counter(usage.values()).items()))},
               "pool": len(pool), "eligible": len(ids), "excluded_before": len(used)}
    dump(out / "plan_private.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def curate(args):
    run = Path(args.run)
    phase = args.phase
    cells = set(CONTENT_CELLS if phase == "content" else OTHER_CELLS)
    base, existing, _ = base_items_by_cell()
    settled = load(run / "release_private.json")
    if not settled:
        raise FileNotFoundError(f"no settled release in {run}")
    settled_items = list(settled["items"])
    settled_mapping = list(settled.get("mapping", []))
    for extra in getattr(args, "extra_settled", None) or []:
        data = load(extra)
        if not data:
            raise FileNotFoundError(f"missing extra settled release: {extra}")
        settled_items.extend(data.get("items", []))
        settled_mapping.extend(data.get("mapping", []))
    pools = defaultdict(list)
    for item in settled_items:
        key = (item["reset_type"], item["operation"])
        if key not in cells:
            continue
        pools[(item["reset_type"], item["operation"], item["r_count"])].append(item)
    selected = []
    shortages = {}
    selection_cells = {}
    for kind, op in sorted(cells):
        for r in (1, 4, 8):
            candidates = sorted(pools.get((kind, op, r), []), key=lambda x: x["item_id"])
            need = max(0, TARGET_PER_R - existing.get((kind, op, r), 0))
            chosen = candidates[:need]
            if len(chosen) < need:
                shortages[cell_key(kind, op, r)] = {
                    "need": need, "accepted": len(candidates)}
            selected.extend(chosen)
            selection_cells[cell_key(kind, op, r)] = {
                "need": need, "accepted": len(candidates), "selected": len(chosen)}
    if shortages:
        dump(run / "curate_shortage_private.json", {
            "stage": "expand_curate_shortage", "phase": phase,
            "shortages": shortages, "accepted_total": len(settled_items)})
        raise RuntimeError(f"curation shortage: {json.dumps(shortages, sort_keys=True)}")
    selected.sort(key=lambda x: x["item_id"])
    selected_ids = {i["item_id"] for i in selected}
    cur = {
        "version": f"expand-{phase}-v1",
        "items": selected,
        "mapping": [row for row in settled_mapping
                    if row.get("item_id") in selected_ids],
        "differences": settled.get("differences"),
    }
    dump(run / "selected_private.json", cur)
    rec_pool = dict(load(run / "records_private.json", {}) or {})
    for extra in getattr(args, "extra_settled", None) or []:
        extra_records = load(Path(extra).parent / "records_private.json", {})
        if extra_records:
            rec_pool.update(extra_records)
    selected_records = {i["item_id"]: rec_pool[i["item_id"]]
                        for i in selected if i["item_id"] in rec_pool}
    if len(selected_records) != len(selected):
        raise RuntimeError(f"missing records for selected items: "
                           f"{len(selected) - len(selected_records)}")
    dump(run / "selected_records_private.json", selected_records)
    plateau = Counter(i["base_id"] for i in selected)
    summary = {
        "stage": "expand_curate", "phase": phase,
        "accepted_pool": len(settled_items),
        "selected": len(selected),
        "distinct_sources": len(plateau),
        "max_items_per_source_selected": max(plateau.values()) if plateau else 0,
        "cells": selection_cells,
        "cell_totals": {
            f"{k}:{op}": sum(existing.get((k, op, rr), 0) for rr in (1, 4, 8)) + sum(
                1 for i in selected if i["reset_type"] == k and i["operation"] == op)
            for k, op in sorted(cells)},
    }
    dump(run / "curate_private.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def combine(args):
    base, existing, _ = base_items_by_cell()
    content = load(args.out / "content/selected_private.json")
    other = load(args.out / "other/selected_private.json")
    new_items = content["items"] + other["items"]
    new_items.sort(key=lambda x: x["item_id"])
    records = {}
    for phase in ("content", "other"):
        recs = (load(args.out / phase / "selected_records_private.json")
                or load(args.out / phase / "records_private.json"))
        for item in (content if phase == "content" else other)["items"]:
            records[item["item_id"]] = recs[item["item_id"]]
    mapping_base = []
    for path in BASE_RELEASES:
        mapping_base.extend(load(path).get("mapping", []))
    mapping = mapping_base + content.get("mapping", []) + other.get("mapping", [])
    # verify source constraints
    ids, used, pool = eligible_pool()
    pool_set = set(pool)
    bad = [i["item_id"] for i in new_items if i["base_id"] not in pool_set]
    if bad:
        raise RuntimeError(f"new items use excluded sources: {len(bad)}")
    source_counts = Counter(i["base_id"] for i in new_items)
    if max(source_counts.values(), default=0) > MAX_SOURCE_ITEMS:
        raise RuntimeError("source item limit exceeded")
    cell_totals = Counter((i["reset_type"], i["operation"]) for i in base + new_items)
    cell_r_totals = Counter((i["reset_type"], i["operation"], i["r_count"])
                            for i in base + new_items)
    if set(cell_totals) != set(ALL_CELLS):
        raise RuntimeError(f"bad cell set: {sorted(cell_totals)}")
    for key in ALL_CELLS:
        if key in {("T4", "revise"), ("T6", "revise")}:
            raise RuntimeError("excluded cell appeared")
        if cell_totals[key] < 250:
            raise RuntimeError(f"cell below 250: {key}={cell_totals[key]}")
    expanded = {
        "version": "core3-expanded-v1",
        "prompt_policy": "kind-only-v14",
        "items": sorted(base + new_items, key=lambda x: x["item_id"]),
        "mapping": mapping,
        "components": {
            "core3_scale1": str(BASE_RELEASES[0].resolve().relative_to(Path(ROOT).resolve())),
            "core3_content_extra": str(BASE_RELEASES[1].resolve().relative_to(Path(ROOT).resolve())),
            "expand_content": str((args.out / "content/selected_private.json").resolve().relative_to(Path(ROOT).resolve())),
            "expand_other": str((args.out / "other/selected_private.json").resolve().relative_to(Path(ROOT).resolve())),
        },
    }
    new_release = {"version": "core3-expanded-new-v1", "items": new_items,
                   "mapping": content.get("mapping", []) + other.get("mapping", [])}
    dump(args.out / "release_private.json", expanded)
    dump(args.out / "release_new_private.json", new_release)
    dump(args.out / "records_new_private.json", records)
    summary = {
        "stage": "expand_combine", "existing": len(base), "new": len(new_items),
        "total": len(base) + len(new_items),
        "new_distinct_sources": len(source_counts),
        "new_max_items_per_source": max(source_counts.values(), default=0),
        "source_usage_distribution": dict(sorted(Counter(source_counts.values()).items())),
        "cells": {f"{k}:{op}": cell_totals[(k, op)] for k, op in sorted(ALL_CELLS)},
        "cells_by_r": {f"{k}:{op}:R{r}": cell_r_totals[(k, op, r)]
                       for k, op in sorted(ALL_CELLS) for r in (1, 4, 8)},
        "new_cells": dict(sorted(Counter(
            f'{i["reset_type"]}:{i["operation"]}' for i in new_items).items())),
        "new_cells_by_r": dict(sorted(Counter(
            cell_key(i["reset_type"], i["operation"], i["r_count"])
            for i in new_items).items())),
    }
    dump(args.out / "combine_private.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def probes(args):
    phase = getattr(args, "phase", None)
    if phase:
        selected = load(args.out / phase / "selected_private.json")
        if selected is None:
            raise FileNotFoundError(f"no selected release for phase {phase}")
        release = {"items": selected["items"]}
        records = (load(args.out / phase / "selected_records_private.json")
                   or load(args.out / phase / "records_private.json"))
        probe_dir = args.out / f"probes_{phase}"
    else:
        release = load(args.out / "release_new_private.json")
        records = load(args.out / "records_new_private.json")
        probe_dir = args.out / "probes"
    summary = {"stage": "expand_probes", "phase": phase or "all",
               "source_items": len(release["items"]),
               "kinds": {}, "files": {}}
    probe_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    for operation in ("keep", "mention"):
        items = probe_items(release, records, operation)
        path = probe_dir / f"{operation}_probes_private.json"
        dump(path, {"version": "expand-probe-v1", "kind": operation, "items": items})
        summary["kinds"][operation] = {
            "items": len(items),
            "by_sibling_type": dict(sorted(Counter(
                i["probe"]["sibling_reset_type"] for i in items).items())),
            "by_r": dict(sorted(Counter(str(i["r_count"]) for i in items).items())),
            "by_source_cell": dict(sorted(Counter(
                f'{i["reset_type"]}:{i["operation"]}' for i in items).items())),
        }
        summary["files"][operation] = str(path)
    dump(probe_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary




def phase_release(args):
    """Write an existing + selected-new release for one expansion phase."""
    phase = args.phase
    cells = set(CONTENT_CELLS if phase == "content" else OTHER_CELLS)
    base, existing, _ = base_items_by_cell()
    selected = load(args.out / phase / "selected_private.json")
    if selected is None:
        raise FileNotFoundError(f"no selected release for phase {phase}")
    base_cell = [i for i in base if (i["reset_type"], i["operation"]) in cells]
    new_cell = selected["items"]
    items = sorted(base_cell + new_cell, key=lambda x: x["item_id"])
    new_ids = {i["item_id"] for i in new_cell}
    mapping = [row for row in base_cell if False]
    mapping = []
    for path in BASE_RELEASES:
        mapping.extend(row for row in load(path).get("mapping", [])
                       if row.get("item_id") not in new_ids)
    mapping.extend(selected.get("mapping", []))
    release = {"version": f"expand-{phase}-v1", "prompt_policy": "kind-only-v14",
               "items": items, "mapping": mapping}
    path = args.out / f"release_{phase}_private.json"
    dump(path, release)
    summary = {
        "stage": "expand_phase_release", "phase": phase,
        "existing": len(base_cell), "new": len(new_cell), "total": len(items),
        "distinct_sources_new": len({i["base_id"] for i in new_cell}),
        "cells": {f"{k}:{op}": sum(1 for i in items
                                    if i["reset_type"] == k and i["operation"] == op)
                  for k, op in sorted(cells)},
    }
    dump(args.out / f"phase_release_{phase}.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--phase", choices=("content", "other"), required=True)
    p.add_argument("--out", type=Path, default=Path("runs/p14b/expand"))
    p.add_argument("--margin", type=float, default=PLAN_MARGIN)
    c = sub.add_parser("curate")
    c.add_argument("--phase", choices=("content", "other"), required=True)
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--extra-settled", type=Path, action="append", default=[])
    t = sub.add_parser("topup")
    t.add_argument("--phase", choices=("content", "other"), required=True)
    t.add_argument("--cell", required=True)
    t.add_argument("--count", type=int, default=24)
    t.add_argument("--round", default="1")
    t.add_argument("--ledger", type=Path, default=Path("runs/p14b/expand/source_usage_private.json"))
    t.add_argument("--run-dir", type=Path, required=True)
    b = sub.add_parser("combine")
    b.add_argument("--out", type=Path, default=Path("runs/p14b/expand"))
    q = sub.add_parser("probes")
    q.add_argument("--out", type=Path, default=Path("runs/p14b/expand"))
    q.add_argument("--phase", choices=("content", "other"), default=None)
    r = sub.add_parser("phase-release")
    r.add_argument("--phase", choices=("content", "other"), required=True)
    r.add_argument("--out", type=Path, default=Path("runs/p14b/expand"))
    args = ap.parse_args()
    if args.cmd == "plan":
        plan(args)
    elif args.cmd == "curate":
        curate(args)
    elif args.cmd == "topup":
        topup(args)
    elif args.cmd == "combine":
        combine(args)
    elif args.cmd == "phase-release":
        phase_release(args)
    else:
        probes(args)


if __name__ == "__main__":
    main()

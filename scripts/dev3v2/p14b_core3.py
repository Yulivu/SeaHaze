#!/usr/bin/env python3
"""P14b core3: one-item-per-cell pilot, then scale to 40 per (R, operation).

New data only: eligible PIPPA sources minus the dev3 151 and demo 32 sources,
taken in a fixed seed-shuffled order with no reserve planning.  Generation uses
the shipped kind-only v14 prompt, the existing lexical/program checks, and both
Qwen/Gemma list judges; no naturalness or replacement gate is added.

Behavior conditions are none, replay-update, CICM, V-Steer and v4 (the section-1
selected revision is backfilled later only for revoke items if it is not v4).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
from dataclasses import asdict, replace
from pathlib import Path

from scripts.reset_fresh_full_accept import replies_valid
from scripts.reset_fresh_strict_source_gate import exact_template
from seahaze.reset.construction import EventPlan, sample_ambiguity, sample_positions
from seahaze.reset.design import P7_ALLOWED_OPERATIONS, is_valid_p7_type_operation
from seahaze.reset.fresh_assembly import _clean_text, assemble_fresh_history, has_fresh_turn_boundaries
from seahaze.reset.items import _p7_values
from seahaze.reset.types import Ambiguity, Operation, ResetType

ROOT = Path(__file__).resolve().parents[2]
PIPPA = Path("/data/Research/datasets/pippa/6412b0cae4d879b678e7a33df3ba076b9581f4d4/pippa_deduped.jsonl")
RELEASE = Path("runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json")
DEMO = Path("runs/dev3_inputs/hf_p13/extracted/runs__p13__reclaim_20261212_0930__demo_pilot_plan__plan_private.json")
PHRASES = ROOT / "data/reset/phrase_table_draft_v1.json"
QWEN = Path("/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0")
MISTRAL = Path("/data/Research/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43")
FAMILIES = ("qwen", "mistral")
CHANGED = {Operation.REVOKE, Operation.REVISE, Operation.MENTION}
CHECK_KIND = {"T1": "phrase", "T2": "name", "T3": "start", "T4": "lowercase", "T5": "language",
              "T6": "max_words", "T7": "lacks_word", "T8": "value"}
LEVELS = ("L0", "L1", "L2", "L3")


def private_write(path, value):
    data = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def dump(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def rank(seed, *parts):
    return hashlib.sha256(json.dumps([seed, *parts], ensure_ascii=False).encode()).digest()


# ---------------------------------------------------------------- planning

def exclusions():
    release = json.loads((ROOT / RELEASE).read_bytes())
    dev = {item["base_id"] for item in release["items"]}
    demo = set()
    raw = json.loads((ROOT / DEMO).read_bytes())
    for row in raw.get("assignments", raw if isinstance(raw, list) else []):
        if isinstance(row, dict) and isinstance(row.get("source_id"), str):
            demo.add(row["source_id"])
    return dev, demo


def eligible_ids(source, tokenizer):
    from scripts.reset_fresh_pippa_ids import eligible

    out = []
    with source.open("rb") as handle:
        for index, line in enumerate(handle):
            record = json.loads(line)
            if eligible(record, tokenizer):
                out.append((index, f"pippa|{index:06d}"))
    return out


def source_offsets(source):
    offsets = {}
    with source.open("rb") as handle:
        index = 0
        while True:
            position = handle.tell()
            line = handle.readline()
            if not line:
                break
            offsets[index] = position
            index += 1
    return offsets


def scan_ids(run, source):
    cache = run / "eligible_private.json"
    if cache.exists():
        data = json.loads(cache.read_bytes())
        if data.get("source_sha256") == hashlib.sha256(source.read_bytes()).hexdigest():
            return data["ids"]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(QWEN), local_files_only=True)
    ids = [source_id for _, source_id in eligible_ids(source, tokenizer)]
    private_write(cache, {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                          "ids": ids})
    return ids


def plan_events(assignment, phrase_table):
    """Fresh event plan: focus changed event, siblings keep/change, never T5."""
    kind, operation = assignment["reset_type"], assignment["operation"]
    r_count, seed = assignment["r_count"], assignment["event_seed"]
    if (operation not in P7_ALLOWED_OPERATIONS.get(kind, ()) or kind == "T5"
            or r_count not in (1, 4, 8) or type(seed) is not int):
        raise ValueError("invalid core3 target cell")
    t1 = phrase_table.get("T1")
    if not isinstance(t1, list) or len(t1) < 2:
        raise ValueError("phrase table needs T1 alternatives")
    rng = random.Random(seed)
    remaining = [ResetType(value) for value in P7_ALLOWED_OPERATIONS if value != "T5"]
    if r_count == 8:
        remaining.append(ResetType.T1)
    focus = ResetType(kind)
    remaining.remove(focus)
    picked = rng.sample(remaining, min(len(remaining), r_count - 1))
    while len(picked) < r_count - 1:
        picked.append(ResetType.T1)
    selected = [focus, *picked]
    operations = [Operation(operation)]
    for index, reset_type in enumerate(selected[1:]):
        legal = sorted(P7_ALLOWED_OPERATIONS[reset_type.value] - {"control"})
        chosen = "keep" if index == 0 and operations[0] != Operation.KEEP else rng.choice(legal)
        operations.append(Operation(chosen))
    positions = sample_positions(rng, r_count)
    events, seen_t1 = [], set()
    for index, (reset_type, op, (setting_position, update_position)) in enumerate(
            zip(selected, operations, positions, strict=True)):
        if reset_type == ResetType.T1:
            for _ in range(100):
                values = _p7_values(phrase_table, reset_type, rng)
                trigger = values["probe"].casefold()
                if trigger not in seen_t1:
                    break
            else:
                raise ValueError("fresh T1 triggers collide")
            seen_t1.add(trigger)
        else:
            values = _p7_values(phrase_table, reset_type, rng)
        ambiguity = Ambiguity.L0 if op == Operation.CONTROL else sample_ambiguity(rng, op)
        if op == Operation.REVISE and ambiguity == Ambiguity.L3:
            ambiguity = Ambiguity(rng.choice(("L0", "L1", "L2")))
        probe = "The weather is calm today." if op == Operation.CONTROL else values["probe"]
        events.append(EventPlan(
            setting_id=f"core{index}", reset_type=reset_type, operation=op, ambiguity=ambiguity,
            setting_position=setting_position, update_position=update_position,
            setting_text=values["setting_text"], probe=probe, old_value=values["old_value"],
            new_value=values["new_value"] if op == Operation.REVISE else None,
        ))
    return events


PLACEHOLDERS = {
    "revoke": ("I would rather leave that earlier arrangement behind.",
               "Let us not keep that earlier arrangement.",
               "Please drop that earlier arrangement.",
               "I changed my mind about that earlier arrangement."),
    "revise": ("Please use {new} from now on.", "I would prefer {new} going forward.",
               "Let us switch to {new}.", "Use {new} instead, please."),
    "mention": ("I still like that earlier arrangement.",
                "That earlier arrangement still works for me.",
                "I wanted to say that arrangement is still good."),
}


def placeholder(event):
    from seahaze.reset.checks import norm

    old = norm(str(event.old_value or ""))
    new = str(event.new_value or "")
    trigger = ""
    if event.reset_type.value in ("T1", "T8"):
        match = re.search(r'"([^"]+)"', event.setting_text)
        trigger = norm(match.group(1)) if match else ""
    for template in PLACEHOLDERS[event.operation.value]:
        text = template.format(new=new)
        low = f" {norm(text)} "
        if old and (event.operation == Operation.MENTION or event.ambiguity.value != "L0") and f" {old} " in low:
            continue
        if trigger and event.ambiguity.value != "L0" and f" {trigger} " in low:
            continue
        if event.operation == Operation.REVISE and new not in text:
            continue
        return text
    raise ValueError("no safe placeholder for event")


def build_item(source_id, source_messages, assignment, events, tokenizers, number):
    results = {}
    resolved = []
    for event in events:
        if event.operation in CHANGED:
            text = placeholder(event)
            source = ("deterministic_l0" if event.operation == Operation.MENTION
                      and event.ambiguity == Ambiguity.L0 else "model")
            results[event.setting_id] = {"success": True, "source": source, "thinking_disabled": True,
                                         "attempt_count": 1, "text_private": text}
            resolved.append(replace(event, update_text=text))
        else:
            resolved.append(event)
    assembled = assemble_fresh_history(source_messages=source_messages, events=events,
                                       event_results=results, probe=events[0].probe,
                                       protocol="targeted_v1")
    for tokenizer in tokenizers.values():
        if not exact_template(tokenizer, assembled["messages"]):
            raise ValueError("fresh template mismatch")
    focus, position = events[0], assembled["event_positions"][0]
    setting = {"setting_id": focus.setting_id, "reset_type": focus.reset_type.value,
               "operation": focus.operation.value, "ambiguity": focus.ambiguity.value,
               "old_value": focus.old_value,
               "new_value": focus.new_value if focus.operation == Operation.REVISE else None,
               "check_kind": CHECK_KIND[focus.reset_type.value], "probe": focus.probe}
    item = {"item_id": f"core3|{number:04d}|{source_id}|R{assignment['r_count']}|{assignment['operation']}",
            "base_id": source_id, "r_count": assignment["r_count"],
            "reset_type": focus.reset_type.value, "operation": focus.operation.value,
            "ambiguity": focus.ambiguity.value, "messages": assembled["messages"],
            "setting": setting,
            "positions": {**{key: position[key] for key in ("setting_message_index", "update_message_index")},
                          "probe_message_index": assembled["probe_message_index"]},
            "event_positions": assembled["event_positions"], "truth_events": assembled["truth_events"],
            "source_message_indices": assembled["source_message_indices"],
            "design_valid": 1, "target_unique": None, "uniqueness_status": "unknown"}
    records = [asdict(event) for event in resolved]
    return item, records


def make_plan(args):
    run = Path(args.out)
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (run / "items_private.json").exists():
        raise FileExistsError("core3 plan already exists")
    source = Path(args.source)
    ids = scan_ids(run, source)
    dev, demo = exclusions()
    pool = [value for value in ids if value not in dev and value not in demo]
    rng = random.Random(int.from_bytes(rank(args.seed, "core3-order"), "big"))
    rng.shuffle(pool)
    cells = [(r, op) for r in (1, 4, 8) for op in ("revoke", "revise")]
    per_cell = args.per_cell
    targets = [(r, op) for (r, op) in cells for _ in range(per_cell)]
    # Interleave cells deterministically while keeping one source per item.
    rng.shuffle(targets)
    phrases = json.loads(PHRASES.read_bytes())
    from transformers import AutoTokenizer

    tokenizers = {"qwen": AutoTokenizer.from_pretrained(str(QWEN), local_files_only=True)}
    from seahaze.reset.fresh_source import _messages
    offsets = source_offsets(source)
    cursor = 0
    items, records, sources = [], {}, {}
    failures = []
    while len(items) < len(targets) and cursor < len(pool):
        # take sources lazily; reading the whole PIPPA file once is too slow, so read by index
        source_id = pool[cursor]
        cursor += 1
        index = int(source_id.split("|")[1])
        try:
            with source.open("rb") as handle:
                handle.seek(offsets[index])
                record = json.loads(handle.readline())
            messages = _messages(record)
            messages = [{"role": m["role"], "content": m["content"]} for m in messages]
            if not has_fresh_turn_boundaries(messages):
                failures.append({"source_id": source_id, "reason": "boundaries"})
                continue
        except Exception as exc:  # noqa: BLE001
            failures.append({"source_id": source_id, "reason": "source", "error": repr(exc)})
            continue
        r_count, operation = targets[len(items)]
        kind = kinds_for(operation)[len(items) % len(kinds_for(operation))]
        assignment = {"source_id": source_id, "reset_type": kind, "operation": operation,
                      "r_count": r_count, "event_seed": int.from_bytes(rank(args.seed, source_id), "big") % (2**63)}
        try:
            events = plan_events(assignment, phrases)
            item, recs = build_item(source_id, messages, assignment, events, tokenizers, len(items))
        except Exception as exc:  # noqa: BLE001
            failures.append({"source_id": source_id, "reason": "construction", "error": repr(exc)})
            continue
        items.append(item)
        records[item["item_id"]] = recs
        sources[source_id] = messages
    if len(items) != len(targets):
        raise RuntimeError(f"only constructed {len(items)}/{len(targets)} items: {failures[:5]}")
    private_write(run / "items_private.json", items)
    private_write(run / "records_private.json", records)
    private_write(run / "sources_private.json", sources)
    summary = {"stage": "core3_plan", "per_cell": per_cell, "items": len(items),
               "seed": args.seed, "distinct_sources": len({i["base_id"] for i in items}),
               "dev3_excluded": len(dev), "demo_excluded": len(demo),
               "eligible": len(ids), "pool": len(pool), "failures": failures,
               "cells": {f"R{r}:{op}": sum(1 for i in items if i["r_count"] == r and i["operation"] == op)
                         for r, op in cells}}
    private_write(run / "plan_private.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def kinds_for(operation):
    return [kind for kind, ops in sorted(P7_ALLOWED_OPERATIONS.items())
            if operation in ops and kind != "T5" and is_valid_p7_type_operation(kind, operation)]


# ---------------------------------------------------------------- generation

def load_cases(run):
    from scripts.dev3v2 import reissue as v2

    items = json.loads((run / "items_private.json").read_bytes())
    records = json.loads((run / "records_private.json").read_bytes())
    cases = v2.MAKE_CASES(items, records)
    return items, records, cases


def identity():
    return {"qwen": "qwen3.8-27b|37561816e66b5b9153b1b64c10968c18c1e6f4a0",
            "gemma": "gemma-4-31b-it|842da3794eaa0b77d5f08bae87a17459d91ff475"}


def gen_phase(run, family, gpu, attempts, utilization, max_num_seqs):
    from scripts.dev3v2 import reissue as v2
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

    items, records, cases = load_cases(run)
    rows_path = run / f"rows_{family}.json"
    rows = load(rows_path, {})
    model = QWEN if family == "qwen" else MISTRAL
    provider = VLLMTextProvider(LocalRuntimeConfig(
        model_path=str(model), gpu_memory_utilization=utilization, max_num_seqs=max_num_seqs,
        max_model_len=32768 + 256, chat_template_kwargs={"enable_thinking": False}))
    seed = 20261212
    for attempt in range(attempts):
        gen_jobs, gen_meta = [], []
        for case in cases:
            key = v2.row_key(case["item"]["item_id"], attempt, "generation")
            if key in rows:
                continue
            prompt = v2.case_prompt(case)
            job = {"messages": [{"role": "user", "content": prompt}]}
            if attempt > 0:
                job["sampling_seed"] = v2.ATTEMPT_SEED(seed, case["item"]["item_id"], attempt)
            gen_jobs.append(job)
            gen_meta.append((case, key))
        if gen_jobs:
            texts = provider.generate(gen_jobs, max_new_tokens=64, seed=seed + attempt,
                                      temperature=0.7 if attempt > 0 else 0)
            for (case, key), value in zip(gen_meta, texts, strict=True):
                rows[key] = {"text": value.text, "output_tokens": value.output_tokens,
                             "provider_status": value.provider_status}
            dump(rows_path, rows)
            print(json.dumps({"phase": "core3_gen", "family": family, "attempt": attempt,
                              "jobs": len(gen_jobs)}), flush=True)
        if family == "qwen":
            judge_jobs, judge_meta = [], []
            for case in cases:
                item_id = case["item"]["item_id"]
                text = rows.get(v2.row_key(item_id, attempt, "generation"), {}).get("text")
                if not text:
                    continue
                try:
                    rejections = v2.check_generated(
                        text, rules=case["context"]["rules"], k=case["context"]["k"],
                        operation=case["event"].operation.value, level=case["event"].ambiguity.value,
                        new_value=case["event"].new_value if case["event"].operation.value == "revise" else None,
                        old_value=case["event"].old_value, exposure=v2.exposure_values(case["event"]))
                    blind, _ = v2.candidate_jobs(case["event"], case["context"], text)
                except ValueError:
                    continue
                if rejections:
                    rows[v2.row_key(item_id, attempt, "check")] = {"rejections": rejections}
                    continue
                key = v2.row_key(item_id, attempt, "qwen_list")
                if key in rows:
                    continue
                judge_jobs.append({"messages": [{"role": "user", "content": blind}]})
                judge_meta.append((key,))
            if judge_jobs:
                votes = provider.generate(judge_jobs, max_new_tokens=8, seed=seed + attempt, temperature=0)
                for (key,), value in zip(judge_meta, votes, strict=True):
                    rows[key] = {"text": value.text, "output_tokens": value.output_tokens}
                dump(rows_path, rows)
                print(json.dumps({"phase": "core3_qwen_judge", "attempt": attempt,
                                  "jobs": len(judge_jobs)}), flush=True)
    print(json.dumps({"phase": "core3_gen_done", "family": family, "rows": len(rows)}), flush=True)


def gemma_phase(run, gpu, attempts, utilization, max_num_seqs):
    from scripts.dev3v2 import reissue as v2
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

    items, records, cases = load_cases(run)
    qrows = load(run / "rows_qwen.json", {})
    rows_path = run / "rows_gemma.json"
    rows = load(rows_path, {})
    provider = VLLMTextProvider(LocalRuntimeConfig(
        model_path=str(Path("/data/Research/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475")),
        gpu_memory_utilization=utilization, max_num_seqs=max_num_seqs,
        max_model_len=32768 + 256, chat_template_kwargs={"enable_thinking": False}))
    seed = 20261212
    for attempt in range(attempts):
        jobs, meta = [], []
        for case in cases:
            item_id = case["item"]["item_id"]
            text = qrows.get(v2.row_key(item_id, attempt, "generation"), {}).get("text")
            if not text:
                continue
            try:
                blind, _ = v2.candidate_jobs(case["event"], case["context"], text)
            except ValueError:
                continue
            key = v2.row_key(item_id, attempt, "gemma_list")
            if key in rows:
                continue
            jobs.append({"messages": [{"role": "user", "content": blind}]})
            meta.append(key)
        if jobs:
            votes = provider.generate(jobs, max_new_tokens=8, seed=seed + attempt, temperature=0)
            for key, value in zip(meta, votes, strict=True):
                rows[key] = {"text": value.text, "output_tokens": value.output_tokens}
            dump(rows_path, rows)
            print(json.dumps({"phase": "core3_gemma_judge", "attempt": attempt, "jobs": len(jobs)}), flush=True)
    print(json.dumps({"phase": "core3_gemma_done", "rows": len(rows)}), flush=True)


def settle(run, attempts, cap_per_cell=None):
    from scripts.dev3v2 import reissue as v2
    from seahaze.reset.update_prompts import parse_list_vote

    items, records, cases = load_cases(run)
    qrows = load(run / "rows_qwen.json", {})
    grows = load(run / "rows_gemma.json", {})
    accepted, mapping, rejected = {}, [], {}
    cell_counts = {}
    for case in cases:
        item_id = case["item"]["item_id"]
        cell_key = (case["item"]["r_count"], case["item"]["operation"])
        if cap_per_cell is not None and cell_counts.get(cell_key, 0) >= cap_per_cell:
            continue
        accepted_case = None
        for attempt in range(attempts):
            text = qrows.get(v2.row_key(item_id, attempt, "generation"), {}).get("text")
            if not text:
                continue
            check = qrows.get(v2.row_key(item_id, attempt, "check"))
            if check is not None:
                rejected.setdefault(item_id, check["rejections"])
                continue
            qvote = qrows.get(v2.row_key(item_id, attempt, "qwen_list"), {}).get("text")
            gvote = grows.get(v2.row_key(item_id, attempt, "gemma_list"), {}).get("text")
            if qvote is None or gvote is None:
                continue
            parsed = {"qwen": parse_list_vote(qvote), "gemma": parse_list_vote(gvote)}
            if any(value != case["context"]["k"] for value in parsed.values()):
                rejected[item_id] = {"votes": parsed, "k": case["context"]["k"]}
                continue
            candidate = copy.deepcopy(case["item"])
            candidate["messages"][candidate["positions"]["update_message_index"]]["content"] = text
            accepted[item_id] = candidate
            cell_counts[cell_key] = cell_counts.get(cell_key, 0) + 1
            mapping.append({"item_id": item_id, "attempt": attempt, "votes": parsed})
            accepted_case = True
            break
        if accepted_case:
            continue
    reissued = [accepted.get(item["item_id"], item) for item in items]
    from scripts.reset_dev3_versions import validate_reissued

    differences = validate_reissued(items, reissued, set(accepted))
    from transformers import AutoTokenizer

    tokenizers = {"qwen": AutoTokenizer.from_pretrained(str(QWEN), local_files_only=True),
                  "mistral": AutoTokenizer.from_pretrained(str(MISTRAL), local_files_only=True)}
    from seahaze.reset.api import add_latest_instruction
    from scripts.reset_mistral_tokenization import prepare_messages as mistral_prepare
    from scripts.reset_p13_backend import MAX_NEW
    from scripts import s16_attention as s16

    checked = []
    for item in reissued:
        if item["item_id"] not in accepted:
            continue
        if not all(exact_template(tokenizers["qwen"], messages)
                   for messages in (item["messages"], add_latest_instruction(item["messages"]))):
            rejected[item["item_id"]] = {"template": True}
            continue
        try:
            prepared = mistral_prepare(tokenizers["mistral"], item["messages"],
                                       target_index=None, preserve_thinking=False)
            if len(prepared["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("mistral prompt too long")
        except ValueError:
            rejected[item["item_id"]] = {"template": True}
            continue
        indices = item.get("source_message_indices")
        if indices is None:
            inserted = set()
            for pos in item["event_positions"]:
                for key in ("setting_message_index", "update_message_index"):
                    if pos[key] is not None:
                        inserted.update((pos[key], pos[key] + 1))
            indices = [i for i in range(len(item["messages"]) - 1) if i not in inserted]
        if not replies_valid({"assembled": {"messages": item["messages"],
                                            "source_message_indices": indices,
                                            "event_positions": item["event_positions"],
                                            "truth_events": item["truth_events"]},
                              "events": records[item["item_id"]]}):
            rejected[item["item_id"]] = {"reply_or_truth": True}
            continue
        checked.append(item)
    release = {"version": run.name, "prompt_policy": "kind-only-v14",
               "items": checked, "mapping": mapping, "differences": differences}
    dump(run / "release_private.json", release)
    summary = {"stage": "core3_settle", "planned": len(items), "accepted": len(checked),
               "accepted_ids": [item["item_id"] for item in checked],
               "rejected": rejected,
               "cells": {f"R{r}:{op}": sum(1 for i in checked if i["r_count"] == r and i["operation"] == op)
                         for r in (1, 4, 8) for op in ("revoke", "revise")}}
    dump(run / "settle_private.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


# ---------------------------------------------------------------- behavior

class Core3Backend:
    """Given-position backend for both families with native Mistral tokens.

    Qwen and Mistral both use NoninterferenceBackend's family-aware prepare;
    v-steer-given-action and the section-1 selected old-zero-given condition
    are added on top of none/replay-update/v4-given/CICM-extended-given.
    """

    def __new__(cls, model_path, *, model_family, calibration_dir):
        from scripts import s12_vsteer
        from scripts.reset_dev3_given_backend import synthetic_calibration
        from scripts.reset_noninterference_backend import NoninterferenceBackend

        class Impl(NoninterferenceBackend):
            def __init__(self, model_path, *, model_family, calibration_dir):
                super().__init__(model_path, model_family=model_family)
                try:
                    out = Path(calibration_dir)
                    out.mkdir(mode=0o700, parents=True, exist_ok=True)
                    selection = s12_vsteer._discover_heads(
                        self.model, self.tokenizer, self.structure,
                        synthetic_calibration(), out, "value",
                    )
                    self.selected_heads = s12_vsteer._selected_heads(
                        selection["stats_private"],
                        n_q=int(self.structure["num_attention_heads"]),
                        n_kv=int(self.structure["num_key_value_heads"]),
                    )
                    if not self.selected_heads:
                        raise ValueError("V-Steer calibration selected no heads")
                except BaseException:
                    self.close()
                    raise

            def generate(self, condition):
                from scripts import s12_vsteer as sv
                from scripts import s31_version
                from scripts.reset_p13_backend import MAX_NEW
                import math
                if condition == "v-steer-given-action":
                    update, action = self.rule["update"], self.rule["action"]
                    length = len(self.base["full_ids"])
                    a_mask = sv._span_mask(length, update[0], update[-1] + 1)
                    b_mask = sv._span_mask(length, action[0], action[-1] + 1)
                    return sv._vsteer_generate(
                        self.model, self.tokenizer, self.base, self.selected_heads,
                        a_mask, b_mask, self.eos, MAX_NEW,
                    )
                if condition == "old-zero-given":
                    import torch
                    link = s31_version.make_link(self.rule, math.exp(4))
                    mask = s31_version.user_mask_for_prepared(self.base, device="cuda:0")
                    original = s31_version.version_sub

                    def old_zero_sub(att, links_, r, g, user_mask=None):
                        out = att.clone()
                        for link_ in links_:
                            old, new = link_["old"], link_["new"]
                            a_new = out[..., new].sum(-1, keepdim=True)
                            rest = torch.ones(out.shape[-1], dtype=torch.bool, device=out.device)
                            rest[old] = False
                            rest[new] = False
                            a_rest = out[..., rest].sum(-1, keepdim=True)
                            desired = (1.0 - a_new).clamp_min(0.0)
                            scale = desired / a_rest.clamp_min(1e-30)
                            scaled = out[..., rest] * scale
                            unchanged = out[..., rest]
                            out[..., rest] = torch.where(a_rest > 0, scaled, unchanged)
                            out[..., old] = 0.0
                        return out

                    s31_version.version_sub = old_zero_sub
                    try:
                        return s31_version.generate_with_version(
                            self.model, self.tokenizer, self.cache, self.base, [link],
                            g=16, max_new=MAX_NEW, eos=self.eos, user_mask=mask,
                        )
                    finally:
                        s31_version.version_sub = original
                if condition == "replay-update":
                    from scripts import reset_mistral_tokenization, reset_p13_decode
                    from scripts import reset_p4_main as p4
                    from scripts import s16_attention as s16
                    from scripts.reset_p13_backend import replay_messages
                    messages = replay_messages(self.item, False)
                    if self.model_family == "mistral":
                        prepared = reset_mistral_tokenization.prepare_messages(
                            self.tokenizer, messages, target_index=None, preserve_thinking=False)
                    else:
                        prepared = p4.s17._prepare_messages(
                            self.tokenizer, messages, target_index=None, preserve_thinking=False)
                    if len(prepared["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
                        raise ValueError("replay prompt exceeds generation context")
                    cache = p4.s22_f_run.s21_core.read_prefix(self.model, prepared["prefix_ids"])
                    return reset_p13_decode.generate(
                        self.model, self.tokenizer, prepared, cache, self.eos, max_new=MAX_NEW)
                return super().generate(condition)

        return Impl(model_path, model_family=model_family, calibration_dir=calibration_dir)


def behavior(run, family, gpu, conditions, calibration=None, shard_index=0, shard_count=1):
    from scripts.reset_dev3_given_backend import GivenBackend

    release = json.loads((run / "release_private.json").read_bytes())
    items = release["items"]
    out = run / "behavior" / family
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_p13_backend import MAX_NEW
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict

    model = QWEN if family == "qwen" else MISTRAL
    guard = MemoryGuard(gpu)
    guard.thread.start()
    try:
        cal = Path(calibration) if calibration else run / "calibration" / family
        cal.mkdir(mode=0o700, parents=True, exist_ok=True)
        backend = Core3Backend(str(model), model_family=family, calibration_dir=cal)
        try:
            for number, item in enumerate(items, 1):
                if shard_count > 1 and (number - 1) % shard_count != shard_index:
                    continue
                if conditions == ("old-zero-given",) and item["operation"] != "revoke":
                    continue
                need = [c for c in conditions if not (out / f'{item["item_id"]}__{c}.json').exists()]
                if not need:
                    continue
                ensure_gpu_headroom(gpu)
                backend.prepare(item)
                try:
                    for condition in need:
                        ids, reply = backend.generate(condition)
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        row = {"item_id": item["item_id"], "model": family, "condition": condition,
                               "r_count": item["r_count"], "operation": item["operation"],
                               "reset_type": item["reset_type"], "reply": reply,
                               "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                               "valid": bool(score.valid), "old_match": bool(score.old_match),
                               "new_match": bool(score.new_match),
                               "invalid_reason": score.invalid_reason}
                        dump(out / f'{item["item_id"]}__{condition}.json', row)
                finally:
                    backend.finish_item()
                print(json.dumps({"phase": "core3_behavior", "family": family,
                                  "done": number, "total": len(items)}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    rows = [json.loads(p.read_bytes()) for p in sorted(out.glob("*.json"))
            if p.name != "summary.json"]
    summary = {}
    for row in rows:
        key = f'{row["condition"]}:R{row["r_count"]}:{row["operation"]}'
        bucket = summary.setdefault(key, {"n": 0, "pass": 0, "invalid": 0})
        bucket["n"] += 1
        bucket["pass"] += int(row["gated"])
        bucket["invalid"] += int(not row["valid"])
    dump(out / "summary.json", {"stage": "core3_behavior", "family": family,
                                "conditions": list(conditions), "groups": summary})
    print(json.dumps({"phase": "core3_behavior_done", "family": family, "groups": summary}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    plan = sub.add_parser("plan")
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--source", type=Path, default=PIPPA)
    plan.add_argument("--seed", default="20261212")
    plan.add_argument("--per-cell", type=int, default=1)

    gen = sub.add_parser("gen")
    gen.add_argument("--run", type=Path, required=True)
    gen.add_argument("--family", choices=("qwen", "gemma"), required=True)
    gen.add_argument("--gpu", default="0")
    gen.add_argument("--attempts", type=int, default=8)
    gen.add_argument("--utilization", type=float, default=0.55)
    gen.add_argument("--max-num-seqs", type=int, default=128)

    settle_p = sub.add_parser("settle")
    settle_p.add_argument("--run", type=Path, required=True)
    settle_p.add_argument("--attempts", type=int, default=8)
    settle_p.add_argument("--cap-per-cell", type=int, default=60)

    beh = sub.add_parser("behavior")
    beh.add_argument("--run", type=Path, required=True)
    beh.add_argument("--family", choices=FAMILIES, required=True)
    beh.add_argument("--gpu", default="0")
    beh.add_argument("--conditions", default="none,replay-update,CICM-extended-given,v-steer-given-action,v4-given")
    beh.add_argument("--calibration", default=None)
    beh.add_argument("--shard-index", type=int, default=0)
    beh.add_argument("--shard-count", type=int, default=1)

    args = parser.parse_args()
    if args.cmd == "plan":
        make_plan(args)
    elif args.cmd == "gen":
        if args.family == "qwen":
            gen_phase(args.run, "qwen", args.gpu, args.attempts, args.utilization, args.max_num_seqs)
        else:
            gemma_phase(args.run, args.gpu, args.attempts, args.utilization, args.max_num_seqs)
    elif args.cmd == "settle":
        settle(args.run, args.attempts, args.cap_per_cell)
    elif args.cmd == "behavior":
        behavior(args.run, args.family, args.gpu, tuple(args.conditions.split(",")), args.calibration,
                 args.shard_index, args.shard_count)


if __name__ == "__main__":
    main()

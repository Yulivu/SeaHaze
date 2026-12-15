#!/usr/bin/env python3
"""Item 8: unknown-position online chain on core3 360 + item-4 probe questions.

Runs the frozen Qwen detector/list-locator forward reader over the unique
source histories (shared by core3 focus items and item-4 probe items), fits
two-fold detector thresholds on base_id hash parity, reports chained-correct
counts and false-positive rates, and writes chained positions for behavior.
No item contents are printed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

from scripts.reset_list_locator_worker import (
    _locator_request, detector_keys, history_digest, locator_keys,
)
from scripts.reset_locator_e2e import history_jobs
from seahaze.reset.list_locator import normalize_option_scores, option_probabilities
from seahaze.reset.p12_unique import native_prompt_ids
from seahaze.reset.p13_detector import Detector, choice_probabilities, choice_token_ids
from seahaze.reset.private_checkpoints import Checkpoints, digest

QWEN = "/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def dump(path, value):
    import os
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def fold_for(base_id):
    return int(hashlib.sha256(base_id.encode()).hexdigest(), 16) % 2


def load_all(core3_path, keep_path, mention_path):
    core = json.loads(core3_path.read_bytes())["items"]
    keep = json.loads(keep_path.read_bytes())["items"]
    mention = json.loads(mention_path.read_bytes())["items"]
    entries = []
    for subset, items in (("core3", core), ("keep_probe", keep), ("mention_probe", mention)):
        for item in items:
            entries.append((subset, item))
    histories, labels, meta = {}, {}, []
    for subset, item in entries:
        messages = item["messages"]
        hkey = history_digest(messages)
        histories.setdefault(hkey, messages)
        lab = labels.setdefault(hkey, {})
        for event in item.get("truth_events", []):
            setting, update = event.get("setting_message_index"), event.get("update_message_index")
            op = event.get("operation")
            if setting is not None:
                lab[setting] = "setting"
            if update is not None and update != setting:
                if op == "mention":
                    lab[update] = "mention"
                elif op in ("revoke", "revise"):
                    lab[update] = "update"
                else:
                    lab[update] = str(op)
        pos = item["positions"]
        meta.append({
            "item_id": item["item_id"], "subset": subset, "base_id": item["base_id"],
            "operation": item["operation"], "reset_type": item["reset_type"],
            "r_count": item["r_count"], "hkey": hkey,
            "gold": pos["update_message_index"], "setting": pos["setting_message_index"],
            "probe": pos["probe_message_index"],
        })
    return histories, labels, meta


def collect_keys(histories):
    dkeys, lkeys = set(), set()
    for messages in histories.values():
        dkeys.update(detector_keys(messages))
        lkeys.update(locator_keys(messages))
    return sorted(dkeys), sorted(lkeys)


def _extract_logprobs(completion, requested_ids):
    if not completion.logprobs:
        raise ValueError("missing first-token logprobs")
    raw = completion.logprobs[0]
    values = {}
    for candidate_id, candidate in raw.items():
        cid = int(candidate_id)
        values[cid] = float(candidate.logprob if hasattr(candidate, "logprob") else candidate)
    missing = [cid for cid in requested_ids if cid not in values]
    if missing:
        raise ValueError("requested choice logprob missing from vLLM output")
    return values


def run_forward(histories, det_store, loc_store, gpu, *, utilization, max_model_len,
                max_num_seqs, loc_batch):
    det_rows = det_store.load()
    loc_rows = loc_store.load()
    if len(det_rows) == len(det_store.keys) and len(loc_rows) == len(loc_store.keys):
        print(json.dumps({"phase": "item8_chain", "forward": "cached"}), flush=True)
        return
    import os
    from scripts.dev3v2.p14b_core3 import QWEN as QWEN_PATH
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    provider = VLLMTextProvider(LocalRuntimeConfig(
        model_path=str(QWEN_PATH), gpu_memory_utilization=utilization,
        max_num_seqs=max_num_seqs, max_model_len=max_model_len,
        chat_template_kwargs={"enable_thinking": False}))
    tokenizer = provider.tokenizer
    token_ids = choice_token_ids(tokenizer)
    t0 = time.time()
    entries = sorted(histories.items())

    # Detector phase: replay saved chronological rows, then advance all
    # pending histories one user message per vLLM grid call per history.
    states = []
    for hkey, messages in entries:
        user_indices = [i for i, m in enumerate(messages[:-1]) if m["role"] == "user"]
        keys = detector_keys(messages)
        if len(keys) != len(user_indices):
            raise ValueError("detector key coverage mismatch")
        state, step = Detector(), 0
        while step < len(user_indices) and keys[step] in det_rows:
            row = det_rows[keys[step]]
            index = user_indices[step]
            choices = state.options()
            prompt = state.prompt(messages[:-1], index)
            prompt_ids = native_prompt_ids(tokenizer, prompt)
            prompt_sha = digest([prompt_ids, choices])
            if (set(row) != {"prompt_sha256", "message_index", "probabilities", "choice"}
                    or row["prompt_sha256"] != prompt_sha or row["message_index"] != index):
                raise ValueError("detector checkpoint prompt mismatch")
            choice = state.observe(index, messages[index], row["probabilities"])
            if row["choice"] != choice:
                raise ValueError("detector checkpoint decision mismatch")
            step += 1
        states.append({"hkey": hkey, "messages": messages, "user_indices": user_indices,
                       "keys": keys, "state": state, "step": step})
    total_det = sum(len(s["keys"]) for s in states)
    done_det = sum(s["step"] for s in states)
    det_union = sorted(set(token_ids.values()))
    params_det = provider.SamplingParams(
        temperature=0, max_tokens=1, logprob_token_ids=det_union)
    wave = 0
    while done_det < total_det:
        wave += 1
        pending = [s for s in states if s["step"] < len(s["keys"])]
        prompts, meta = [], []
        for s in pending:
            step = s["step"]
            index = s["user_indices"][step]
            choices = s["state"].options()
            prompt = s["state"].prompt(s["messages"][:-1], index)
            prompt_ids = native_prompt_ids(tokenizer, prompt)
            prompts.append({"prompt_token_ids": prompt_ids})
            meta.append((s, step, index, choices, prompt_ids))
        wave_t0 = time.time()
        outputs = provider.llm.generate(prompts, params_det, use_tqdm=False)
        if len(outputs) != len(prompts):
            raise ValueError("detector vLLM incomplete batch")
        for output, (s, step, index, choices, prompt_ids) in zip(outputs, meta, strict=True):
            if len(output.outputs) != 1 or len(output.outputs[0].token_ids) != 1:
                raise ValueError("detector vLLM unexpected completion")
            values = _extract_logprobs(output.outputs[0], [token_ids[c] for c in choices])
            logprobs = {token_ids[c]: values[token_ids[c]] for c in choices}
            probabilities = choice_probabilities(logprobs, choices, token_ids)
            choice = s["state"].observe(index, s["messages"][index], probabilities)
            key = s["keys"][step]
            row = {"prompt_sha256": digest([prompt_ids, choices]), "message_index": index,
                   "probabilities": probabilities, "choice": choice}
            det_store.save(key, row)
            det_rows[key] = row
            s["step"] += 1
        done_det = sum(s["step"] for s in states)
        if wave <= 2 or wave % 5 == 0 or done_det == total_det:
            print(json.dumps({
                "phase": "item8_detector", "wave": wave, "done": done_det,
                "total": total_det, "wave_seconds": round(time.time() - wave_t0, 1),
                "elapsed_seconds": round(time.time() - t0, 1)}), flush=True)

    # Locator phase: all per-update jobs have no chronological dependency
    # once detector scores are known, so stream them through vLLM in batches.
    total_loc = len(loc_store.keys)
    done_loc = 0
    pending = []
    loc_batch_count = 0

    def flush_loc(batch):
        nonlocal done_loc, loc_batch_count
        if not batch:
            return
        union = sorted({cid for _, _, _, choices, _ in batch for cid in choices})
        params = provider.SamplingParams(
            temperature=0, max_tokens=1, logprob_token_ids=union)
        prompts = [{"prompt_token_ids": req["prompt_token_ids"]} for _, _, req, _, _ in batch]
        outputs = provider.llm.generate(prompts, params, use_tqdm=False)
        if len(outputs) != len(batch):
            raise ValueError("locator vLLM incomplete batch")
        for output, (key, req_sha, req, choices, n_options) in zip(outputs, batch, strict=True):
            if len(output.outputs) != 1 or len(output.outputs[0].token_ids) != 1:
                raise ValueError("locator vLLM unexpected completion")
            values = _extract_logprobs(output.outputs[0], choices)
            probabilities = option_probabilities(
                {cid: values[cid] for cid in choices}, choices)
            row = {"request_sha256": req_sha, "probabilities": probabilities}
            loc_store.save(key, row)
            loc_rows[key] = row
        done_loc += len(batch)
        loc_batch_count += 1
        if loc_batch_count <= 2 or loc_batch_count % 8 == 0 or done_loc >= total_loc:
            print(json.dumps({
                "phase": "item8_locator", "batches": loc_batch_count, "done": done_loc,
                "total": total_loc, "elapsed_seconds": round(time.time() - t0, 1)}), flush=True)

    for s in states:
        messages = s["messages"]
        p_y = {idx: det_rows[key]["probabilities"]["Y"]
               for idx, key in zip(s["user_indices"], s["keys"], strict=True)}
        jobs, _ = history_jobs(messages, p_y)
        lkeys = locator_keys(messages)
        if len(jobs) != len(lkeys):
            raise ValueError("locator job coverage mismatch")
        for job, key in zip(jobs, lkeys, strict=True):
            req = _locator_request(tokenizer, job)
            req_sha = digest(req)
            old = loc_rows.get(key)
            if old is not None:
                if (set(old) != {"request_sha256", "probabilities"}
                        or old["request_sha256"] != req_sha):
                    raise ValueError("locator checkpoint request mismatch")
                done_loc += 1
                continue
            pending.append((key, req_sha, req, req["choice_token_ids"], len(job["options"])))
            if len(pending) >= loc_batch:
                flush_loc(pending)
                pending = []
    flush_loc(pending)
    if done_loc != total_loc:
        raise ValueError(f"locator forward incomplete {done_loc}/{total_loc}")
    print(json.dumps({"phase": "item8_chain_forward_done",
                      "detector_rows": len(det_rows), "locator_rows": len(loc_rows),
                      "elapsed_seconds": round(time.time() - t0, 1)}), flush=True)


def reconstruct(histories, labels, meta, det_rows, loc_rows, det_thresholds):
    by_history = {}
    for hkey, messages in histories.items():
        dkeys = detector_keys(messages)
        user_indices = [i for i, m in enumerate(messages[:-1]) if m["role"] == "user"]
        p_y = {idx: det_rows[key]["probabilities"]["Y"]
               for idx, key in zip(user_indices, dkeys, strict=True)}
        p_x = {idx: det_rows[key]["probabilities"]["X"]
               for idx, key in zip(user_indices, dkeys, strict=True)}
        probs = {idx: 1.0 - val for idx, val in p_x.items()}
        jobs, uis = history_jobs(messages, p_y)
        lkeys = locator_keys(messages)
        choices = {}
        for job, key in zip(jobs, lkeys, strict=True):
            raw = normalize_option_scores(loc_rows[key]["probabilities"], len(job["options"]))
            option_probs = raw[:-1]
            p_none = raw[-1]
            chosen = max(range(len(option_probs)), key=lambda j: option_probs[j])
            old_global = uis[job["options"][chosen]["index"]]
            update_global = uis[job["update_index"]]
            choices[update_global] = {
                "old": old_global, "confidence": 1.0 - p_none,
                "option_prob": option_probs[chosen], "p_none": p_none,
                "non_none": bool(option_probs[chosen] > p_none), "top_index": chosen,
            }
        base_id = next(m["base_id"] for m in meta if m["hkey"] == hkey)
        by_history[hkey] = {"messages": messages, "probs": probs, "choices": choices,
                            "labels": labels.get(hkey, {}), "fold": fold_for(base_id)}
    records = []
    for m in meta:
        h = by_history[m["hkey"]]
        r = dict(m)
        r.update({"probs": h["probs"], "choices": h["choices"],
                  "labels": h["labels"], "fold": h["fold"]})
        records.append(r)
    return records


def fit_detector_threshold(unique_records):
    candidates = sorted({round(p, 6) for r in unique_records for p in r["probs"].values()})
    pos = len(unique_records)
    neg = sum(len(r["probs"]) - 1 for r in unique_records)
    best = None
    for t in candidates:
        tp = sum(1 for r in unique_records if r["probs"].get(r["gold"], 0.0) >= t)
        fp = sum(1 for r in unique_records for idx, p in r["probs"].items()
                 if idx != r["gold"] and p >= t)
        j = tp / pos - fp / neg
        if best is None or j > best[0]:
            best = (j, t)
    return best[1], {"pos": pos, "neg": neg, "objective": best[0]}


def evaluate(records, thresholds, *, list_threshold=None):
    summary = {
        "items": len(records), "gold_correct": 0, "wrong_links": 0,
        "all_links": 0, "non_gold_user_messages": 0, "items_with_wrong_link": 0,
        "unique_gold_correct": 0, "unique_items": 0, "unique_wrong_links": 0,
        "by_subset": {}, "by_op": {}, "by_kind": {}, "details": [],
    }
    seen = set()
    for r in records:
        t = thresholds[r["fold"]]
        links = []
        for index, choice in sorted(r["choices"].items()):
            p = r["probs"].get(index)
            if p is None or p < t or not choice["non_none"]:
                continue
            if list_threshold is not None and choice["confidence"] < list_threshold:
                continue
            kind = r["labels"].get(index, "chat")
            correct = bool(index == r["gold"] and choice["old"] == r["setting"])
            links.append({"update": index, "old": choice["old"],
                          "confidence": choice["confidence"], "kind": kind,
                          "correct": correct, "detector_prob": p})
        gold_link = next((link for link in links if link["update"] == r["gold"]), None)
        gold_correct = bool(gold_link and gold_link["correct"])
        wrong = [link for link in links if not link["correct"]]
        non_gold = sum(1 for idx in r["probs"] if idx != r["gold"])
        summary["gold_correct"] += int(gold_correct)
        summary["wrong_links"] += len(wrong)
        summary["all_links"] += len(links)
        summary["non_gold_user_messages"] += non_gold
        summary["items_with_wrong_link"] += int(bool(wrong))
        bucket = summary["by_subset"].setdefault(
            r["subset"], {"n": 0, "gold_correct": 0, "wrong_links": 0, "all_links": 0,
                          "non_gold_user_messages": 0, "items_with_wrong_link": 0})
        op_bucket = summary["by_op"].setdefault(
            r["operation"], {"n": 0, "gold_correct": 0, "wrong_links": 0, "all_links": 0,
                             "non_gold_user_messages": 0, "items_with_wrong_link": 0})
        for b in (bucket, op_bucket):
            b["n"] += 1
            b["gold_correct"] += int(gold_correct)
            b["wrong_links"] += len(wrong)
            b["all_links"] += len(links)
            b["non_gold_user_messages"] += non_gold
            b["items_with_wrong_link"] += int(bool(wrong))
        for link in links:
            k = summary["by_kind"].setdefault(link["kind"], {"links": 0, "wrong": 0})
            k["links"] += 1
            k["wrong"] += int(not link["correct"])
        if r["hkey"] not in seen:
            seen.add(r["hkey"])
            summary["unique_items"] += 1
            summary["unique_gold_correct"] += int(gold_correct)
            summary["unique_wrong_links"] += len(wrong)
        summary["details"].append({
            "item_id": r["item_id"], "subset": r["subset"], "operation": r["operation"],
            "hkey": r["hkey"], "r_count": r["r_count"], "fold": r["fold"], "t_det": t,
            "gold": r["gold"], "setting": r["setting"],
            "gold_correct": gold_correct, "links": links, "wrong_links": wrong,
        })
    for key in ("by_subset", "by_op", "by_kind"):
        if key != "by_kind":
            for stats in summary[key].values():
                stats["false_positive_rate_wrong_per_non_gold_message"] = (
                    stats["wrong_links"] / stats["non_gold_user_messages"]
                    if stats["non_gold_user_messages"] else 0.0)
                stats["false_positive_rate_wrong_per_link"] = (
                    stats["wrong_links"] / stats["all_links"] if stats["all_links"] else 0.0)
                stats["false_positive_rate_items_with_wrong_link"] = (
                    stats["items_with_wrong_link"] / stats["n"] if stats["n"] else 0.0)
    summary["false_positive_rate_wrong_per_non_gold_message"] = (
        summary["wrong_links"] / summary["non_gold_user_messages"]
        if summary["non_gold_user_messages"] else 0.0)
    summary["false_positive_rate_wrong_per_link"] = (
        summary["wrong_links"] / summary["all_links"] if summary["all_links"] else 0.0)
    summary["false_positive_rate_items_with_wrong_link"] = (
        summary["items_with_wrong_link"] / summary["items"] if summary["items"] else 0.0)
    return summary


def chosen_link(record, threshold):
    links = []
    for index, choice in sorted(record["choices"].items()):
        p = record["probs"].get(index)
        if p is None or p < threshold or not choice["non_none"]:
            continue
        links.append((p, choice["confidence"], index, choice["old"]))
    if not links:
        return None
    p, conf, update, old = max(links, key=lambda x: (x[0], x[1], x[2]))
    return {"update": update, "old": old, "detector_prob": p, "confidence": conf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core3", type=Path, default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--keep", type=Path, default=Path("runs/p14b/probes/core3/keep_probes_private.json"))
    ap.add_argument("--mention", type=Path, default=Path("runs/p14b/probes/core3/mention_probes_private.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/online_chain/core3"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--utilization", type=float, default=0.40)
    ap.add_argument("--max-model-len", type=int, default=33024)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--loc-batch", type=int, default=128)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    histories, labels, meta = load_all(args.core3, args.keep, args.mention)
    dkeys, lkeys = collect_keys(histories)
    identity = {"stage": "p14b_item8_chain", "model": QWEN,
                "histories_sha256": digest(sorted(histories))}
    det_identity = {**identity, "part": "detector"}
    loc_identity = {**identity, "part": "locator"}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with Checkpoints(args.out / "detector", det_identity, dkeys) as det_store:
        with Checkpoints(args.out / "locator", loc_identity, lkeys) as loc_store:
            if not args.eval_only:
                run_forward(histories, det_store, loc_store, args.gpu,
                            utilization=args.utilization, max_model_len=args.max_model_len,
                            max_num_seqs=args.max_num_seqs, loc_batch=args.loc_batch)
            det_rows, loc_rows = det_store.load(), loc_store.load()
            if len(det_rows) != len(dkeys) or len(loc_rows) != len(lkeys):
                raise ValueError("chain forward incomplete")
            unique_core = [m for m in meta if m["subset"] == "core3"]
            prelim = reconstruct(histories, labels, unique_core, det_rows, loc_rows, {0: 0.5, 1: 0.5})
            thresholds, fit_info = {}, {}
            for fold in (0, 1):
                train = [r for r in prelim if r["fold"] != fold]
                thresholds[fold], fit_info[fold] = fit_detector_threshold(train)
            records = reconstruct(histories, labels, meta, det_rows, loc_rows, thresholds)
            result = evaluate(records, thresholds)
            chained = {}
            for r in records:
                link = chosen_link(r, thresholds[r["fold"]])
                chained[r["item_id"]] = link
            report = {
                "stage": "item8_chain_report",
                "unique_histories": len(histories),
                "detector_keys": len(dkeys), "locator_keys": len(lkeys),
                "detector_thresholds": thresholds, "detector_fit_info": fit_info,
                "items": result["items"], "gold_correct": result["gold_correct"],
                "wrong_links": result["wrong_links"], "all_links": result["all_links"],
                "non_gold_user_messages": result["non_gold_user_messages"],
                "items_with_wrong_link": result["items_with_wrong_link"],
                "unique_items": result["unique_items"],
                "unique_gold_correct": result["unique_gold_correct"],
                "unique_wrong_links": result["unique_wrong_links"],
                "false_positive_rate_wrong_per_non_gold_message": result["false_positive_rate_wrong_per_non_gold_message"],
                "false_positive_rate_wrong_per_link": result["false_positive_rate_wrong_per_link"],
                "false_positive_rate_items_with_wrong_link": result["false_positive_rate_items_with_wrong_link"],
                "by_subset": result["by_subset"], "by_op": result["by_op"],
                "by_kind": result["by_kind"],
            }
            dump(args.out / "report.json", report)
            dump(args.out / "chained_positions.json", chained)
            dump(args.out / "details_private.json", result["details"])
            print(json.dumps({k: report[k] for k in (
                "unique_histories", "detector_thresholds", "items", "gold_correct",
                "wrong_links", "all_links", "non_gold_user_messages",
                "items_with_wrong_link", "unique_items", "unique_gold_correct",
                "unique_wrong_links", "false_positive_rate_wrong_per_non_gold_message",
                "false_positive_rate_wrong_per_link",
                "false_positive_rate_items_with_wrong_link", "by_subset", "by_op")},
                ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

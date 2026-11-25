#!/usr/bin/env python3
"""Diagnose M/U scoring paths without writing dialogue or generated text."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from seahaze.constants import SOURCE_RULES
from seahaze.contrast import (
    CtxSpec,
    Rows,
    candidate_head,
    render_messages,
    render_prompt,
    score_prefixes,
    score_targets,
)
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import read_questions
from seahaze.s10 import point_variants


def read_rows(path: Path) -> list[dict]:
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"incomplete JSONL: {path}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def select_samples(m_rows: list[dict], u_rows: list[dict]) -> list[dict]:
    u = {row["info"]["base_id"]: row for row in u_rows}
    matches = []
    for row in m_rows:
        mid = row["info"]["base_id"]
        suffix = "-m-k0-p2"
        if not mid.endswith(suffix):
            continue
        bid = mid.removesuffix(suffix)
        if bid not in u or len(row["points"]) != 1:
            raise ValueError(f"missing U/M pair: {bid}")
        mp = row["points"][0]
        ups = [point for point in u[bid]["points"] if point["variant"] == mp["variant"]]
        if len(ups) != 1:
            raise ValueError(f"ambiguous U variant: {bid}")
        um = float(ups[0]["scores"]["full"][0]) - float(ups[0]["scores"]["full"][1])
        mm = float(mp["scores"]["full"][0]) - float(mp["scores"]["full"][1])
        if not math.isfinite(um) or not math.isfinite(mm):
            raise ValueError(f"nonfinite historic margin: {bid}")
        matches.append({"base_id": bid, "m_id": mid, "group": mp["arrangement"],
                        "historic_u_margin": um, "historic_m_margin": mm, "difference": abs(um - mm)})
    if len(matches) != 40 or len({r["base_id"] for r in matches}) != 40:
        raise ValueError("expected 40 distinct matched M/U points")
    selected = []
    for group in ("modify", "withdraw"):
        group_rows = sorted((r for r in matches if r["group"] == group),
                            key=lambda r: (-r["difference"], r["base_id"]))
        if len(group_rows) != 20:
            raise ValueError(f"expected 20 matches in {group}")
        selected.extend(group_rows[:2])
    chosen = {r["base_id"] for r in selected}
    selected.append(min((r for r in matches if r["base_id"] not in chosen),
                        key=lambda r: (r["difference"], r["base_id"])))
    return selected


def render_full(question, tokenizer) -> list[str]:
    prompts = []
    for variant in point_variants(question):
        messages, _ = render_messages(variant, CtxSpec(), tokenizer)
        prompts.append(render_prompt(tokenizer, messages))
    return prompts


@torch.inference_mode()
def uncached(model, tokenizer, prefix: str, candidates: list[str], frame: str | None) -> Rows:
    rows, targets = {}, {}
    for candidate in candidates:
        head = candidate_head(frame, candidate)
        prefix_ids = tokenizer(prefix + head, add_special_tokens=False).input_ids
        target = tokenizer(candidate, add_special_tokens=False).input_ids
        if not target:
            raise ValueError("empty target")
        inputs = torch.tensor([prefix_ids + target], device=model.device)
        result = model(input_ids=inputs, use_cache=False, logits_to_keep=len(target) + 1)
        scores = result.logits[0].float().log_softmax(dim=-1)[:len(target)].cpu()
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite uncached log-softmax")
        rows[candidate], targets[candidate] = scores, target
        del result, inputs
    return Rows(rows, targets)


def margin(rows: Rows, candidates: list[str]) -> float:
    values = [score_targets(rows.rows[candidate], rows.targets[candidate]) for candidate in candidates]
    return values[0] - values[1]


def max_difference(left: Rows, right: Rows, candidates: list[str]) -> float:
    largest = 0.0
    for candidate in candidates:
        if (left.targets[candidate] != right.targets[candidate]
                or left.rows[candidate].shape != right.rows[candidate].shape):
            raise ValueError("candidate targets or vocabulary dimensions differ")
        if not torch.isfinite(left.rows[candidate]).all() or not torch.isfinite(right.rows[candidate]).all():
            raise ValueError("non-finite candidate log-softmax")
        largest = max(largest, float((left.rows[candidate] - right.rows[candidate]).abs().max()))
    if not math.isfinite(largest):
        raise ValueError("non-finite row difference")
    return largest


def main() -> None:
    parser = argparse.ArgumentParser()
    for arg in ("model", "u-questions", "m-questions", "u-results", "m-results", "out-dir"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    samples = select_samples(read_rows(args.m_results), read_rows(args.u_results))
    u = {q.question_id: q for q in read_questions(args.u_questions) if q.source == SOURCE_RULES}
    m = {q.question_id: q for q in read_questions(args.m_questions) if q.source == SOURCE_RULES}
    args.out_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    model, tokenizer = load_model_and_tokenizer(str(args.model), local_files_only=True, device_map={"": 0})
    outputs = []
    started = time.monotonic()
    for index, sample in enumerate(samples):
        uq, mq = u[sample["base_id"]], m[sample["m_id"]]
        u_variants, m_variants = point_variants(uq), point_variants(mq)
        u_index = next(i for i, v in enumerate(u_variants) if v.notes["trigger_variant"] == "paraphrase-1")
        if len(u_variants) != 4 or len(m_variants) != 1:
            raise ValueError("unexpected U/M variant count")
        up, mp = render_full(uq, tokenizer), render_full(mq, tokenizer)
        if up[u_index] != mp[0] or uq.candidate_frame != mq.candidate_frame:
            raise ValueError(f"actual M/U prompt mismatch: {sample['base_id']}")
        candidates = [uq.current_answer, uq.stale_answer or ""]
        if candidates != [mq.current_answer, mq.stale_answer or ""]:
            raise ValueError("candidate mismatch")
        u_score = score_prefixes(model, tokenizer, up, candidates, uq.candidate_frame, store_device="cpu")[u_index]
        m_score = score_prefixes(model, tokenizer, mp, candidates, mq.candidate_frame, store_device="cpu")[0]
        saved = uncached(model, tokenizer, mp[0], candidates, mq.candidate_frame)
        tensor_path = args.out_dir / f"point-{index + 1:02d}.pt"
        payload = {f"candidate_{i}": {"log_softmax": saved.rows[c], "targets": saved.targets[c]}
                   for i, c in enumerate(candidates)}
        with tensor_path.open("xb") as handle:
            os.chmod(tensor_path, 0o600)
            torch.save(payload, handle)
        with tensor_path.open("rb") as handle:
            loaded = torch.load(handle, map_location="cpu", weights_only=True)
        reloaded = Rows({c: loaded[f"candidate_{i}"]["log_softmax"] for i, c in enumerate(candidates)},
                        {c: loaded[f"candidate_{i}"]["targets"] for i, c in enumerate(candidates)})
        fresh = uncached(model, tokenizer, mp[0], candidates, mq.candidate_frame)
        max_recheck = max_difference(reloaded, fresh, candidates)
        result = {**sample, "prompt_identical": True, "u_path_margin": margin(u_score, candidates),
                  "m_path_margin": margin(m_score, candidates), "uncached_margin": margin(saved, candidates),
                  "fresh_margin": margin(fresh, candidates),
                  "u_vs_uncached_max_logp_diff": max_difference(u_score, saved, candidates),
                  "m_vs_uncached_max_logp_diff": max_difference(m_score, saved, candidates),
                  "saved_vs_fresh_max_logp_diff": max_recheck, "saved_vs_fresh_pass": max_recheck < 1e-2,
                  "tensor_file": tensor_path.name}
        outputs.append(result)
        with (args.out_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            handle.write(json.dumps(result, allow_nan=False) + "\n")
        print(f"[s11-diagnostic] {index + 1}/{len(samples)} base={sample['base_id']} "
              f"selfcheck={result['saved_vs_fresh_pass']} elapsed={time.monotonic() - started:.1f}s", flush=True)
    summary = {"sample_selection": "two largest discrepancies in each group plus smallest remaining",
               "status": "DIAGNOSTIC_ONLY", "results": outputs,
               "all_new_saved_vs_fresh_pass": all(r["saved_vs_fresh_pass"] for r in outputs),
               "note": "New diagnostic tensors do not validate missing historical tensors."}
    with (args.out_dir / "summary.json").open("x", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()

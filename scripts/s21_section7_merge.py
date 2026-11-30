#!/usr/bin/env python3
"""Supplement 21 Section 7 merge-text generation with resumable output."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s20_common as s20

MAX_NEW_TOKENS = 128
MERGE_PROMPT = """Below is an earlier message from a user, followed by a newer message from the same user.
Rewrite the earlier message so that it says only what is still in force after the newer message.
Keep every part that the newer message does not change, word for word.
If the newer message cancels the earlier message entirely, output exactly: CANCELLED
Output only the rewritten message.

Earlier message:
{OLD}

Newer message:
{NEW}"""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_merge_text(text: str) -> str:
    return s20.TAG_RE.sub("", s20.THINK_RE.sub("", text)).strip()


def build_chains(questions, natural_rows, scenario_rows) -> list[dict[str, Any]]:
    items = s20.build_ab_items(questions, natural_rows, [])
    natural = [
        item
        for item in items
        if item["group"] in {"revoke", "revise"} and item["trigger_variant"] == "original"
    ]
    if len(natural) != 67:
        raise ValueError(f"expected 67 natural merge pairs, got {len(natural)}")
    chains = []
    for item in sorted(natural, key=lambda value: value["base_id"]):
        messages = item["messages"]
        chains.append(
            {
                "chain_id": f"A|{item['base_id']}",
                "scenario": "A",
                "group": item["group"],
                "base_id": item["base_id"],
                "old_text": str(messages[int(item["rule_index"])]["content"]),
                "updates": [str(messages[int(item["update_index"])]["content"])],
            }
        )
    scenarios = {row["base_id"]: row for row in scenario_rows}
    if len(scenarios) != 80:
        raise ValueError(f"expected 80 scenario rows, got {len(scenarios)}")
    for base_id, row in sorted(scenarios.items()):
        c1 = row["c1"]
        c1_messages = c1["messages"]
        chains.append(
            {
                "chain_id": f"C|{base_id}|c1",
                "scenario": "C",
                "group": row["group"],
                "base_id": base_id,
                "old_text": str(c1_messages[int(c1["rule_index"])]["content"]),
                "updates": [str(c1_messages[int(c1["update_index"])]["content"])],
            }
        )
        c3 = row["c3"]
        c3_messages = c3["messages"]
        chains.append(
            {
                "chain_id": f"C|{base_id}|c3",
                "scenario": "C",
                "group": row["group"],
                "base_id": base_id,
                "old_text": str(c3_messages[int(c3["rule_index"])]["content"]),
                "updates": [
                    str(c3_messages[int(index)]["content"])
                    for index in c3["update_indices"]
                ],
            }
        )
    if len(chains) != 227:
        raise ValueError(f"expected 227 merge chains, got {len(chains)}")
    planned = sum(len(chain["updates"]) for chain in chains)
    if planned != 387:
        raise ValueError(f"expected at most 387 merge calls, got {planned}")
    return chains


def load_state(path: Path):
    rows = s20.read_jsonl(path) if path.exists() else []
    by_chain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen = set()
    for row in rows:
        key = (str(row["chain_id"]), int(row["step"]))
        if key in seen:
            raise ValueError(f"duplicate merge key {key}")
        seen.add(key)
        by_chain[str(row["chain_id"])].append(row)
    for chain_id, values in by_chain.items():
        values.sort(key=lambda row: int(row["step"]))
        if [int(row["step"]) for row in values] != list(range(len(values))):
            raise ValueError(f"non-contiguous merge steps for {chain_id}")
    return rows, by_chain


def chain_position(chain, rows):
    if not rows:
        return 0, chain["old_text"]
    if bool(rows[-1]["cancelled"]):
        return len(chain["updates"]), str(rows[-1]["output_private"])
    return len(rows), str(rows[-1]["output_private"])


def _generate(model, tokenizer, old_text: str, new_text: str):
    import torch

    prompt = MERGE_PROMPT.format(OLD=old_text, NEW=new_text)
    rendered = s16._render_chat(
        tokenizer,
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
    )
    input_ids, _ = s16._tokenize_with_offsets(tokenizer, rendered)
    eos = s16._eos_ids(model, tokenizer)
    generated = []
    with torch.inference_mode():
        output = model(input_ids=s16._ids_tensor(input_ids), use_cache=True)
        for _ in range(MAX_NEW_TOKENS):
            next_token = output.logits[0, -1].argmax().view(1, 1)
            token_id = int(next_token.item())
            if token_id in eos:
                break
            generated.append(token_id)
            output = model(input_ids=next_token, use_cache=True)
    return prompt, generated


def _load_runtime(model_path: Path):
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("merge generation must set CUDA_VISIBLE_DEVICES=1")
    model, tokenizer, structure = s16._load_runtime(model_path)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("merge generation must see exactly one GPU")
    return model, tokenizer, structure


def run(args) -> int:
    import torch

    questions = s16._ordered_questions(args.questions)
    natural_rows = s20.read_jsonl(args.natural_raw)
    scenario_rows = s20.read_jsonl(args.scenarios)
    chains = build_chains(questions, natural_rows, scenario_rows)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    path = args.out / "merge_calls_private.jsonl"
    metrics_path = args.out / "merge_metrics.json"
    _, state = load_state(path)
    model, tokenizer, structure = _load_runtime(args.model)
    started = time.monotonic()
    calls = 0
    chain_sizes = {chain["chain_id"]: len(chain["updates"]) for chain in chains}
    try:
        for chain in chains:
            rows = state.get(chain["chain_id"], [])
            position, old_text = chain_position(chain, rows)
            if rows and bool(rows[-1]["cancelled"]):
                continue
            for step in range(position, len(chain["updates"])):
                new_text = chain["updates"][step]
                prompt, token_ids = _generate(model, tokenizer, old_text, new_text)
                output = clean_merge_text(tokenizer.decode(token_ids, skip_special_tokens=True))
                cancelled = output == "CANCELLED"
                row = {
                    "kind": "merge_call",
                    "chain_id": chain["chain_id"],
                    "scenario": chain["scenario"],
                    "group": chain["group"],
                    "base_id": chain["base_id"],
                    "step": step,
                    "old_sha256": _sha(old_text),
                    "new_sha256": _sha(new_text),
                    "prompt_sha256": _sha(prompt),
                    "output_sha256": _sha(output),
                    "output_private": output,
                    "cancelled": cancelled,
                    "generated_tokens": len(token_ids),
                }
                s20.append_private(path, row)
                state[chain["chain_id"]].append(row)
                calls += 1
                old_text = output
                if calls % 10 == 0:
                    print(
                        json.dumps(
                            {
                                "phase": "S21_S7_MERGE",
                                "calls": calls,
                                "completed_chains": sum(
                                    bool(values)
                                    and (
                                        bool(values[-1]["cancelled"])
                                        or len(values) == chain_sizes[chain_id]
                                    )
                                    for chain_id, values in state.items()
                                    if chain_id in chain_sizes
                                ),
                            }
                        ),
                        flush=True,
                    )
                if cancelled:
                    break
        all_rows, final_state = load_state(path)
        incomplete = [
            chain["chain_id"]
            for chain in chains
            if chain["chain_id"] not in final_state
            or (
                not bool(final_state[chain["chain_id"]][-1]["cancelled"])
                and len(final_state[chain["chain_id"]]) != len(chain["updates"])
            )
        ]
        if incomplete:
            raise RuntimeError(f"{len(incomplete)} merge chains are incomplete")
        metrics = {
            "phase": "Supplement21_Section7_merge",
            "chains": len(chains),
            "calls": len(all_rows),
            "cancelled_chains": sum(bool(values[-1]["cancelled"]) for values in final_state.values()),
            "counts": [
                {
                    "scenario": scenario,
                    "group": group,
                    "cancelled": cancelled,
                    "calls": count,
                }
                for (scenario, group, cancelled), count in sorted(
                    Counter(
                        (row["scenario"], row["group"], bool(row["cancelled"]))
                        for row in all_rows
                    ).items()
                )
            ],
            "elapsed_seconds": time.monotonic() - started,
            "new_calls_this_run": calls,
            "model": str(args.model),
            "code_commit": s20.code_commit(),
            "structure": structure,
            "max_new_tokens": MAX_NEW_TOKENS,
            "merge_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if not metrics_path.exists():
            s20.write_private_json(metrics_path, metrics)
        print(json.dumps(metrics, indent=2))
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

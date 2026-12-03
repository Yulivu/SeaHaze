#!/usr/bin/env python3
"""Supplement 31 Section 4: public CICM data with equal information."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s21_core, s26_cicm, s29_methods, s31_version
from scripts import s22_f_run as f

CONDITIONS = ("OURS", "VS-inf")


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _value_indices(prepared, row):
    """Return C (current value tokens) and O (stale value tokens) indices."""
    old, current_span, _update = s26_cicm._spans(prepared, row)
    old_indices = sorted(
        {int(index) for values, _message in old for index in values}
    )
    return list(range(*current_span)), old_indices


def _decode(model, tokenizer, prepared, cache, row, ratios, g, eos):
    import copy

    import torch

    base_cache = copy.deepcopy(cache)
    current, old = _value_indices(prepared, row)
    if not current or not old:
        raise ValueError("public CICM row has empty value span")
    link = {
        "old": s31_version._indices(old),
        "new": s31_version._indices(current),
    }
    if ratios is not None:
        link["r"] = float(ratios)
    record = {}
    ids = []
    s16.CTX.update(
        sub_links=[link],
        sub_g=float(g),
        sub_record=record,
    )
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=base_cache,
                use_cache=True,
            )
            for _step in range(s26_cicm.MAX_NEW):
                token = int(output.logits[0, -1].argmax().item())
                if token in eos:
                    break
                ids.append(token)
                output = model(
                    input_ids=torch.tensor(
                        [[token]], dtype=torch.long, device="cuda:0"
                    ),
                    past_key_values=base_cache,
                    use_cache=True,
                )
    finally:
        s16.CTX.update(sub_links=None, sub_g=1.0, sub_record=None)
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S31 public run requires CUDA_VISIBLE_DEVICES=1")
    raw = list(s20.read_jsonl(args.data))
    dropped = Counter()
    valid = []
    for row in raw:
        ok, reason = s26_cicm._validate(row)
        if ok:
            valid.append(row)
        else:
            dropped[reason] += 1
    if len(valid) != 1200:
        raise ValueError(f"expected 1200 valid public rows, got {len(valid)}")
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    ours_name = str(freeze["ours"])
    ours_g = int(freeze.get("g", 1))
    s_hi = float(freeze["s_hi"])
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for index, row in enumerate(valid, start=1):
            messages = s26_cicm._messages(row, "none")
            prepared = s17._prepare_messages(
                tokenizer,
                messages,
                target_index=None,
                preserve_thinking=False,
            )
            cache = s29_methods._build_normal_prefix_cache(
                model, prepared["prefix_ids"]
            )
            try:
                for condition in CONDITIONS:
                    path = rows_dir / f"{row['id']}_{condition}.json"
                    if path.exists():
                        continue
                    if condition == "VS-inf":
                        ratios = math.inf
                        g = 1
                    else:
                        ratios, g = _ours_ratio(
                            ours_name, row, s_hi, ours_g
                        )
                    ids, reply = _decode(
                        model,
                        tokenizer,
                        prepared,
                        cache,
                        row,
                        ratios,
                        g,
                        eos,
                    )
                    saved = {
                        "item_id": row["id"],
                        "k_overwrites": int(row["k_overwrites"]),
                        "condition": condition,
                        "classification": s26_cicm.classify(
                            reply,
                            str(row["current_value"]),
                            list(row["stale_values"]),
                            list(row["all_controlled_values"]),
                        ),
                        "output_token_ids_private": ids,
                    }
                    _save(path, saved)
            finally:
                del cache, prepared
            if index % 50 == 0 or index == len(valid):
                print(
                    json.dumps(
                        {
                            "phase": "S31_public",
                            "completed": index,
                            "total": len(valid),
                        }
                    ),
                    flush=True,
                )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        summary = defaultdict(lambda: defaultdict(lambda: Counter()))
        totals = defaultdict(Counter)
        for row in rows:
            condition = row["condition"]
            k = int(row["k_overwrites"])
            summary[condition][k][row["classification"]] += 1
            totals[condition][row["classification"]] += 1
        report = {
            "phase": "S31_public_equal_info",
            "ours": ours_name,
            "ours_g": ours_g,
            "summary": {
                condition: {
                    "total": {
                        "n": sum(totals[condition].values()),
                        **dict(totals[condition]),
                    },
                    "by_k": {
                        str(k): {
                            "n": sum(counts.values()),
                            **dict(counts),
                        }
                        for k, counts in sorted(summary[condition].items())
                    },
                }
                for condition in CONDITIONS
            },
            "dropped": dict(dropped),
            "deviations": (
                [
                    "OURS-graded has no public detection scores; the frozen "
                    "graded rule therefore uses its finite branch (r=e^2) "
                    "on every public row."
                ]
                if ours_name == "OURS-graded"
                else []
            ),
            "metadata": {
                "code_commit": s20.code_commit(),
                "dataset_revision": args.revision,
                "rows": len(rows),
                "max_new_tokens": s26_cicm.MAX_NEW,
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        _save(args.out / "s31_public_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def _ours_ratio(name, row, s_hi, g):
    """Public rows only need the frozen OURS family; scores are not available."""
    finite = math.exp(2)
    if name in {"VS-inf", "VS-inf-auto", "OURS-inf"}:
        return math.inf, g
    if name in {"VS-e4", "OURS-e4"}:
        return math.exp(4), g
    if name in {"VS-e2", "OURS-e2"}:
        return finite, g
    if name in {"VS-graded", "OURS-graded"}:
        return finite, g
    raise ValueError(f"unknown frozen OURS setting: {name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

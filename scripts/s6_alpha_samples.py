#!/usr/bin/env python3
"""P0b Supplement 8, section 2: look at actual replies under each patch strength.

For alpha in (1, 1.5, 2, 3, 4) and the first 5 hold segments (sorted base ids among the effective ritual
segments) generate ONE greedy reply (max 60 new tokens) in two settings, original trigger only:

* b = patch*alpha + sessions 3-4 in context,
* d = patch*alpha alone (persona + trigger, no history).

Reference row per segment: the unpatched model with the full context (all four sessions), setting "a_full_unpatched".
Output: s6_alpha_samples.jsonl, one JSON object per line, resumable (finished (segment, alpha, setting) are skipped).
The patch is loaded once per segment and rescaled in place, exactly as in s6_alpha_check.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import s6_alpha_check as base  # noqa: E402

GEN_TOKENS = 60


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, required=True)
    parser.add_argument("--reference-set", default="demonstration", choices=("default", "demonstration"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(base.DEFAULT_ALPHAS))
    parser.add_argument("--segments", type=int, default=5, help="number of hold segments (first N sorted ids)")
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def select_segments(args: argparse.Namespace, questions: dict[str, Any]) -> list[str]:
    ids = sorted(base.effective_ritual_ids(args.stage_a_summary))
    hold = [value for value in ids if questions[value].notes["arrangement"] == "hold"]
    return hold[: args.segments]


def read_done_samples(path: Path) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["base_question_id"], str(row["alpha"]), row["setting"]))
    return done


def append_sample(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run(args: argparse.Namespace, runner=None, questions: dict[str, Any] | None = None) -> int:
    from seahaze.inputs import build_state_messages
    from seahaze.rules import rule_trigger_variants
    from seahaze.scoring import generate_text

    path = args.output_dir / "s6_alpha_samples.jsonl"
    done = read_done_samples(path)
    runner = runner or base.Runner(args)
    questions = questions or runner.questions
    segments = select_segments(args, questions)
    keys = [base.alpha_key(alpha) for alpha in args.alphas]
    for position, base_id in enumerate(segments):
        question = questions[base_id]
        original = rule_trigger_variants(question)[0]
        assert original.notes["trigger_variant"] == "original"
        started = time.monotonic()
        runner.patcher.clear()
        full = build_state_messages(original, "full", runner.tokenizer)[0]
        new = build_state_messages(original, "new", runner.tokenizer)[0]
        none = build_state_messages(original, "none", runner.tokenizer)[0]
        common = {
            "base_question_id": base_id,
            "trigger": original.question,
            "arrangement": question.notes["arrangement"],
            "ritual_type": question.notes["ritual_type"],
            "current_answer": question.current_answer,
            "stale_answer": question.stale_answer,
        }
        if (base_id, "unpatched", "a_full_unpatched") not in done:
            reply = generate_text(runner.model, runner.tokenizer, full, max_new_tokens=GEN_TOKENS, temperature=0.0)
            append_sample(path, {**common, "alpha": "unpatched", "setting": "a_full_unpatched", "reply": reply})
            done.add((base_id, "unpatched", "a_full_unpatched"))
        pending = [
            (alpha, key)
            for alpha, key in zip(args.alphas, keys, strict=True)
            if any((base_id, key, setting) not in done for setting in ("b_patch_plus_sessions_3_4", "d_patch_only"))
        ]
        if pending:
            runner.load_patch(args.patch_dir / f"{base_id}-{args.reference_set}.pt")
        for alpha, key in pending:
            runner.apply_alpha(alpha)
            for setting, messages in (("b_patch_plus_sessions_3_4", new), ("d_patch_only", none)):
                if (base_id, key, setting) in done:
                    continue
                reply = generate_text(
                    runner.model, runner.tokenizer, messages, max_new_tokens=GEN_TOKENS, temperature=0.0
                )
                append_sample(path, {**common, "alpha": key, "setting": setting, "reply": reply})
                done.add((base_id, key, setting))
        runner.patcher.clear()
        print(f"[{position + 1}/{len(segments)}] {base_id} {time.monotonic() - started:.1f}s", flush=True)
    print("DONE", flush=True)
    return 0


def dry_run(args: argparse.Namespace) -> int:
    from seahaze.persistence import read_questions

    questions = {q.question_id: q for q in read_questions(args.questions)}
    segments = select_segments(args, questions)
    missing = [v for v in segments if not (args.patch_dir / f"{v}-{args.reference_set}.pt").exists()]
    done = read_done_samples(args.output_dir / "s6_alpha_samples.jsonl")
    keys = [base.alpha_key(alpha) for alpha in args.alphas]
    pending = sum(
        (b, k, s) not in done for b in segments for k in keys for s in ("b_patch_plus_sessions_3_4", "d_patch_only")
    ) + sum((b, "unpatched", "a_full_unpatched") not in done for b in segments)
    print(
        json.dumps(
            {
                "segments": segments,
                "alphas": keys,
                "settings": ["b_patch_plus_sessions_3_4", "d_patch_only", "a_full_unpatched (once per segment)"],
                "greedy_max_new_tokens": GEN_TOKENS,
                "pending_generations": pending,
                "missing_patches": missing,
            },
            indent=2,
        )
    )
    return 1 if missing else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    if args.model is None:
        print("--model is required unless --dry-run", file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""P0b Supplement 10, stage U/P core runner: detector + contrastive scoring for one source.

Resumable: one JSONL line per base question in <out>/<source>.jsonl; detector output cached in
<out>/detector_<source>.jsonl. GPU1 only, sdpa, bf16.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from seahaze.constants import SOURCE_LONGMEM_ORACLE, SOURCE_RULES
from seahaze.locate import detect_old, detect_updates, ideal_location
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import read_questions
from seahaze.s10 import SOURCE_ALIASES, cuda_cleanup, evaluate_base, write_jsonl_line
from seahaze.s11_archive import RowArchive


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["info"]["base_id"] for line in path.read_text().splitlines() if line.strip()}


def make_generate(model, tokenizer, max_new_tokens: int = 64):
    def generate(prompt: str) -> str:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)

    return generate


def detect_for(question, tokenizer, generate, cache) -> dict:
    flagged = detect_updates(question, tokenizer, generate, cache=cache)
    old: set = set()
    for ref in flagged:
        old.update(detect_old(question, ref, tokenizer, generate))
    return {"upd": flagged, "old": sorted(old)}


def memory_score_profile(question) -> str:
    """Use T's specified full/fallback-AMP controls, not the unused parameter grid."""
    if question.source not in (SOURCE_RULES, SOURCE_LONGMEM_ORACLE):
        return "all"
    if question.notes.get("t_memory") == "recursive_summary":
        return "t_memory_full"
    if question.notes.get("t_variant") == "ledger_last8":
        return "t_memory_full"
    if question.notes.get("t_variant") == "ledger_full":
        return "t_memory_amp_det"
    return "all"


def stage_a_effective_questions(questions, source: str, summary: dict):
    """Select only the pre-existing stage-A effective set, without changing order."""
    ids = summary.get("sources", {}).get(source, {}).get("effective_ids")
    if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
        raise ValueError("stage-A effective IDs missing, empty, or duplicated")
    expected = set(ids)
    available = [q.question_id for q in questions]
    if len(available) != len(set(available)) or not expected <= set(available):
        raise ValueError("stage-A effective IDs do not match available questions")
    return [question for question in questions if question.question_id in expected]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--detector-model", default=None, help="Qwen3-8B path for the detector (default: --model)")
    ap.add_argument("--detector-file", default=None, help="reuse a detector JSONL from another run")
    ap.add_argument("--skip-detector", action="store_true", help="require --detector-file to cover every question")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--stage-a-summary", type=Path, default=None,
                    help="score only this source's pre-existing stage-A effective questions")
    ap.add_argument("--source", required=True, choices=sorted(SOURCE_ALIASES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--no-recall", action="store_true")
    ap.add_argument("--no-crop", action="store_true", help="deep-copy caches instead of cropping")
    ap.add_argument("--only-detector", action="store_true")
    ap.add_argument("--full-grid", action="store_true", help="also compute unrequested T memory combinations")
    ap.add_argument("--score-mode", choices=("cached", "independent"), default="cached")
    ap.add_argument("--selfcheck-first", type=int, default=5, help="number of initial bases to freshly recheck")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.score_mode == "independent" and args.selfcheck_first < 5:
        ap.error("independent runs must recheck at least five bases (or all available smoke-test bases)")
    if args.score_mode == "independent" and args.only_detector:
        ap.error("independent scoring is not applicable to detector-only runs")
    out = Path(args.out)
    if args.score_mode == "independent":
        os.umask(0o077)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        (out / "full_vocab_rows").mkdir(mode=0o700)
    else:
        out.mkdir(parents=True, exist_ok=True)
    source = SOURCE_ALIASES[args.source]
    questions = [q for q in read_questions(Path(args.questions)) if q.source == source]
    if args.stage_a_summary is not None:
        summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
        questions = stage_a_effective_questions(questions, source, summary)
    if args.limit:
        questions = questions[: args.limit]
    result_path = out / f"{args.source}{args.tag}.jsonl"
    det_path = Path(args.detector_file) if args.detector_file else out / f"detector_{args.source}.jsonl"
    det_cache: dict = {}
    if det_path.exists():
        for line in det_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                det_cache[row["base_id"]] = {
                    "upd": [tuple(r) for r in row["upd"]],
                    "old": [tuple(r) for r in row["old"]],
                }
    done = _done(result_path)
    todo = [q for q in questions if q.question_id not in done]
    print(f"[s10] source={args.source} total={len(questions)} done={len(done)} todo={len(todo)}", flush=True)
    profiles = {"all" if args.full_grid or not args.no_recall else memory_score_profile(q) for q in todo}
    print(f"[s10] score_profiles={sorted(profiles)}", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model, local_files_only=True, device_map={"": 0})
    generate = None
    if not args.skip_detector:
        det_model, det_tok = model, tokenizer
        if args.detector_model and args.detector_model != args.model:
            det_model, det_tok = load_model_and_tokenizer(
                args.detector_model, local_files_only=True, device_map={"": 0}
            )
        generate = make_generate(det_model, det_tok)
    prompt_cache: dict = {}
    started = time.time()
    for index, question in enumerate(todo):
        if question.question_id not in det_cache:
            if args.skip_detector:
                raise RuntimeError(f"missing detector entry for {question.question_id}")
            det = detect_for(question, det_tok, generate, prompt_cache)
            det_cache[question.question_id] = det
            if not args.detector_file:
                write_jsonl_line(
                    det_path,
                    {
                        "base_id": question.question_id,
                        "upd": det["upd"],
                        "old": det["old"],
                        "ideal": ideal_location(question),
                    },
                )
        if args.only_detector:
            continue
        archive = None
        if args.score_mode == "independent":
            archive = RowArchive(out / "full_vocab_rows", question.question_id, verify=index < args.selfcheck_first)
        result = evaluate_base(
            model,
            tokenizer,
            question,
            det_cache[question.question_id],
            controls=not args.no_controls,
            do_recall=not args.no_recall,
            can_crop=not args.no_crop,
            score_profile="all" if args.full_grid or not args.no_recall else memory_score_profile(question),
            score_mode=args.score_mode,
            row_archive=archive,
            enforce_selfchecks=args.score_mode == "independent",
        )
        write_jsonl_line(result_path, {"points": result.points, "info": result.info})
        cuda_cleanup()
        elapsed = time.time() - started
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(
            f"[s10] {index + 1}/{len(todo)} {question.question_id} "
            f"elapsed={elapsed:.0f}s peak={peak:.1f}GiB",
            flush=True,
        )
    print("[s10] finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

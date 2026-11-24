#!/usr/bin/env python3
"""P0b Supplement 6, section 2: patch-strength (alpha) check, forward only.

For each effective ritual segment the stored B3 patch (default + rule-demonstration reference set,
fitted on sessions 1-2) is scaled by alpha and evaluated:

* b = patch + sessions 3-4 in context ("new" variant, as Stage C), d = patch only (no history);
  error = margin <= 0 with margin = S(current) - S(stale); 3 paraphrase triggers are primary,
  the original trigger is reported too. a (full context) and c (sessions 3-4 only) are
  alpha-independent and computed once per segment.
* C-2 recall (modify / withdraw only): the Stage C recall machinery. Replies are sampled once per
  segment from the full context (temperature 1.0, 48 tokens) and cached in JSONL, so every alpha
  and every later run scores identical replies.
* Side effect: mean (patched - unpatched) log-prob per token on ~2K tokens of Alpaca outputs
  (instruction-only rows, fixed seed). Alpaca is not used by any reference set.
* RecKL (hold only, report only): 1 - KL(full||method) / KL(full||window) over the next 4 real
  assistant replies after the evaluation point; method = patch + sessions 3-4, window = sessions 3-4.
  The replies are not stored in p0b_questions.jsonl, so they are read from the raw PIPPA file via
  notes["selection_index"] / notes["evaluation_index"].

Everything is appended to per-purpose CSVs after each (segment, alpha); a done-log makes the run
resumable. Use --dry-run to validate inputs and print the work plan without loading a model.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SEED = 20261122
DEFAULT_ALPHAS = (1.0, 1.5, 2.0, 3.0, 4.0)
PRIMARY_VARIANT_PREFIX = "paraphrase-"
RECKL_REPLIES = 4
RECKL_MAX_TOKENS = 64
ALPACA_TARGET_TOKENS = 2000
ALPACA_MAX_OUTPUT_TOKENS = 96
ALPACA_MIN_OUTPUT_TOKENS = 8

MAIN_FIELDS = [
    "base_question_id",
    "question_id",
    "arrangement",
    "ritual_type",
    "trigger_variant",
    "alpha",
    "b_margin",
    "d_margin",
    "run_commit",
]
FIXED_FIELDS = [
    "base_question_id",
    "question_id",
    "arrangement",
    "ritual_type",
    "trigger_variant",
    "a_margin",
    "c_margin",
    "run_commit",
]
RECALL_FIXED_FIELDS = ["base_question_id", "arrangement", "recall_index", "a_sum", "c_sum", "tokens"]
RECALL_FIELDS = ["base_question_id", "arrangement", "recall_index", "alpha", "b_sum", "d_sum", "tokens"]
SIDE_FIELDS = ["base_question_id", "alpha", "patched_sum", "unpatched_sum", "tokens", "side_effect_nat_per_token"]
RECKL_FIELDS = ["base_question_id", "alpha", "kl_method_sum", "kl_window_sum", "tokens", "reckl"]

FILES = {
    "main": ("s6_alpha_scores.csv", MAIN_FIELDS),
    "fixed": ("s6_alpha_fixed.csv", FIXED_FIELDS),
    "recall_fixed": ("s6_alpha_recall_fixed.csv", RECALL_FIXED_FIELDS),
    "recall": ("s6_alpha_recall.csv", RECALL_FIELDS),
    "side": ("s6_alpha_side_effect.csv", SIDE_FIELDS),
    "reckl": ("s6_alpha_reckl.csv", RECKL_FIELDS),
}


def alpha_key(alpha: float) -> str:
    return f"{alpha:g}"


def append_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def read_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((str(row["base_question_id"]), str(row["key"])))
    return done


def mark_done(path: Path, base_id: str, key: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"base_question_id": base_id, "key": key}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl_dict(path: Path) -> dict[tuple[str, int], str]:
    replies: dict[tuple[str, int], str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                replies[(str(row["base_question_id"]), int(row["recall_index"]))] = str(row["reply"])
    return replies


def append_reply(path: Path, base_id: str, index: int, recall: str, reply: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {"base_question_id": base_id, "recall_index": index, "recall_text": recall, "reply": reply},
                ensure_ascii=True,
            )
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def load_pippa_records(path: Path, indices: set[int]) -> dict[int, dict[str, Any]]:
    """Read only the wanted lines; the index is the count of non-blank lines, as in select_pippa_records."""
    found: dict[int, dict[str, Any]] = {}
    position = -1
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            position += 1
            if position in indices:
                found[position] = json.loads(line)
                if len(found) == len(indices):
                    break
    return found


def real_followup(question, record: dict[str, Any]):
    """Return (turns after the evaluation point, positions of the next 4 assistant replies) or raise."""
    from seahaze.rules import _turns

    turns = _turns(record)
    eval_index = int(question.notes["evaluation_index"])
    last_history = question.new_sessions[-1].messages[-1].content
    if turns[eval_index - 1].content != last_history:
        raise ValueError(f"{question.question_id}: raw PIPPA turn {eval_index - 1} differs from stored history end")
    after = turns[eval_index:]
    # A scored reply must directly follow a user message so the context ends in a user turn.
    reply_positions = [
        i for i, message in enumerate(after) if message.role == "assistant" and i > 0 and after[i - 1].role == "user"
    ][:RECKL_REPLIES]
    if len(reply_positions) < RECKL_REPLIES:
        raise ValueError(f"{question.question_id}: fewer than {RECKL_REPLIES} real replies after the evaluation point")
    return after, reply_positions


def effective_ritual_ids(summary_path: Path) -> list[str]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return [str(value) for value in summary["sources"]["ritual_rules"]["effective_ids"]]


def find_pippa(raw_root: Path) -> Path:
    matches = sorted(glob.glob(str(raw_root / "pippa" / "*" / "pippa_deduped.jsonl")))
    if not matches:
        raise FileNotFoundError(f"No pippa_deduped.jsonl under {raw_root / 'pippa'}")
    return Path(matches[-1])


def find_alpaca(alpaca_dir: Path) -> Path:
    matches = sorted(glob.glob(str(alpaca_dir / "data" / "*.parquet")))
    if not matches:
        raise FileNotFoundError(f"No parquet under {alpaca_dir / 'data'}")
    return Path(matches[0])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="Qwen3-8B snapshot directory (required unless --dry-run)")
    parser.add_argument("--questions", type=Path, required=True, help="p0b_questions.jsonl")
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, required=True, help="B3 patch_cache directory")
    parser.add_argument("--reference-set", default="demonstration", choices=("default", "demonstration"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--raw-root", type=Path, default=None, help="default: $RAW_DATA or /data/yuli/raw_data")
    parser.add_argument("--pippa-path", type=Path, default=None)
    parser.add_argument("--alpaca-dir", type=Path, default=None)
    parser.add_argument("--base-ids", nargs="*", default=None, help="restrict to these base question ids")
    parser.add_argument("--max-segments", type=int, default=None, help="smoke-test: only the first N segments")
    parser.add_argument("--shard", default="0/1", help="k/n: process segments with index %% n == k")
    parser.add_argument("--no-reckl", action="store_true")
    parser.add_argument("--no-recall", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def plan_segments(args: argparse.Namespace) -> list[str]:
    ids = effective_ritual_ids(args.stage_a_summary)
    if args.base_ids:
        wanted = set(args.base_ids)
        ids = [value for value in ids if value in wanted]
    shard_index, shard_count = (int(part) for part in args.shard.split("/"))
    ids = [value for position, value in enumerate(ids) if position % shard_count == shard_index]
    if args.max_segments:
        ids = ids[: args.max_segments]
    return ids


def dry_run(args: argparse.Namespace) -> int:
    from seahaze.persistence import read_questions

    raw_root = args.raw_root or Path(os.environ.get("RAW_DATA", "/data/yuli/raw_data"))
    ids = plan_segments(args)
    questions = {q.question_id: q for q in read_questions(args.questions)}
    missing_questions = [value for value in ids if value not in questions]
    patch_paths = {value: args.patch_dir / f"{value}-{args.reference_set}.pt" for value in ids}
    missing_patches = [value for value, path in patch_paths.items() if not path.exists()]
    arrangements: dict[str, int] = {}
    for value in ids:
        if value in questions:
            arrangement = str(questions[value].notes["arrangement"])
            arrangements[arrangement] = arrangements.get(arrangement, 0) + 1
    done = read_done(args.output_dir / "s6_alpha_done.jsonl")
    keys = [alpha_key(alpha) for alpha in args.alphas]
    pending = [(value, key) for value in ids for key in keys if (value, key) not in done]
    report: dict[str, Any] = {
        "segments": len(ids),
        "arrangements": arrangements,
        "alphas": keys,
        "segment_alpha_pairs_total": len(ids) * len(keys),
        "segment_alpha_pairs_pending": len(pending),
        "fixed_pending": sum((value, "fixed") not in done for value in ids),
        "missing_questions": missing_questions,
        "missing_patches": missing_patches,
        "patch_gib_per_segment": round(patch_paths[ids[0]].stat().st_size / 2**30, 2)
        if ids and not missing_patches
        else None,
        "reference_set": args.reference_set,
        "output_dir": str(args.output_dir),
    }
    problems = bool(missing_questions or missing_patches)
    try:
        alpaca = find_alpaca(args.alpaca_dir or (raw_root / "alpaca" / "dce01c9b08f87459cf36a430d809084718273017"))
        import pandas as pd

        frame = pd.read_parquet(alpaca, columns=["instruction", "input", "output"])
        report["alpaca_rows"] = int(len(frame))
        report["alpaca_instruction_only_rows"] = int((frame["input"] == "").sum())
    except Exception as error:  # noqa: BLE001 - report any data problem
        report["alpaca_error"] = repr(error)
        problems = True
    if not args.no_reckl:
        try:
            pippa = args.pippa_path or find_pippa(raw_root)
            hold = [questions[v] for v in ids if v in questions and questions[v].notes["arrangement"] == "hold"]
            records = load_pippa_records(pippa, {int(q.notes["selection_index"]) for q in hold})
            checked = 0
            for question in hold:
                real_followup(question, records[int(question.notes["selection_index"])])
                checked += 1
            report["reckl_hold_segments_verified"] = checked
        except Exception as error:  # noqa: BLE001
            report["reckl_error"] = repr(error)
            problems = True
    forwards = {"per_alpha_main": 4 * 4, "per_alpha_recall_modify_withdraw": 5 * 2, "per_alpha_reckl_hold": 4}
    report["forward_budget_note"] = forwards
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if problems else 0


def build_alpaca_items(tokenizer, parquet_path: Path) -> list[dict[str, Any]]:
    import random

    import pandas as pd

    frame = pd.read_parquet(parquet_path, columns=["instruction", "input", "output"])
    frame = frame[frame["input"] == ""].reset_index(drop=True)
    order = list(range(len(frame)))
    random.Random(SEED).shuffle(order)
    items: list[dict[str, Any]] = []
    total = 0
    for row_index in order:
        instruction = str(frame.at[row_index, "instruction"]).strip()
        output = str(frame.at[row_index, "output"]).strip()
        ids = tokenizer(output, add_special_tokens=False).input_ids
        if len(ids) < ALPACA_MIN_OUTPUT_TOKENS or not instruction:
            continue
        ids = ids[:ALPACA_MAX_OUTPUT_TOKENS]
        output = tokenizer.decode(ids, skip_special_tokens=True)
        items.append({"row": int(row_index), "instruction": instruction, "output": output, "tokens": len(ids)})
        total += len(ids)
        if total >= ALPACA_TARGET_TOKENS:
            break
    return items


class Runner:
    def __init__(self, args: argparse.Namespace, model=None, tokenizer=None) -> None:
        import torch

        from seahaze.modeling import load_model_and_tokenizer, seed_everything
        from seahaze.patching import Patcher
        from seahaze.persistence import drop_page_cache, read_questions
        from seahaze.provenance import run_metadata

        self.torch = torch
        self.args = args
        self.raw_root = args.raw_root or Path(os.environ.get("RAW_DATA", "/data/yuli/raw_data"))
        self.out = args.output_dir
        self.out.mkdir(parents=True, exist_ok=True)
        seed_everything(SEED)
        if model is not None:  # injected (CPU smoke test with a tiny random model)
            self.model, self.tokenizer = model, tokenizer
        else:
            self.model, self.tokenizer = load_model_and_tokenizer(str(args.model), attention=args.attention)
            for shard in Path(args.model).glob("*.safetensors"):
                drop_page_cache(shard)
        self.patcher = Patcher(self.model)
        self.metadata = run_metadata(self.model, self.tokenizer)
        self.commit = str(self.metadata["commit"])
        self.questions = {q.question_id: q for q in read_questions(args.questions)}
        self.done_path = self.out / "s6_alpha_done.jsonl"
        self.done = read_done(self.done_path)
        self.replies_path = self.out / "s6_recall_replies.jsonl"
        self.replies = read_jsonl_dict(self.replies_path)
        self.base_buf: dict[int, Any] = {}
        self.scaled_buf: dict[int, Any] = {}
        (self.out / "s6_alpha_run_meta.json").write_text(
            json.dumps(
                {
                    "metadata": self.metadata,
                    "alphas": [alpha_key(a) for a in args.alphas],
                    "reference_set": args.reference_set,
                    "patch_dir": str(args.patch_dir),
                    "argv": sys.argv,
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        self._read_questions_fn = read_questions

    # ---- scoring helpers -------------------------------------------------------------------
    def margin(self, messages, question) -> float:
        from seahaze.scoring import score_preference

        return score_preference(
            self.model,
            self.tokenizer,
            messages,
            question.current_answer,
            str(question.stale_answer),
            question.candidate_frame,
        ).margin

    def sum_logprob(self, messages, text: str) -> tuple[float, int]:
        from seahaze.scoring import score_candidates

        score = score_candidates(self.model, self.tokenizer, messages, [text], "{c}")[0]
        return score.sum_logprob, score.num_tokens

    def reply_logprobs(self, messages, target_ids: list[int]):
        from seahaze.scoring import _chat_prefix

        torch = self.torch
        prefix_ids = self.tokenizer(_chat_prefix(self.tokenizer, messages), add_special_tokens=False).input_ids
        ids = torch.tensor([prefix_ids + target_ids], device=self.model.device)
        with torch.inference_mode():
            output = self.model(ids, logits_to_keep=len(target_ids) + 1)
            return output.logits[0, : len(target_ids)].float().log_softmax(dim=-1)

    # ---- patch handling --------------------------------------------------------------------
    def load_patch(self, path: Path) -> None:
        from seahaze.persistence import load_tensors

        torch = self.torch
        cpu = load_tensors(path)
        for layer, tensor in cpu.items():
            layer = int(layer)
            if layer not in self.base_buf:
                self.base_buf[layer] = torch.empty(tensor.shape, dtype=torch.float32, device=self.model.device)
                self.scaled_buf[layer] = torch.empty_like(self.base_buf[layer])
            self.base_buf[layer].copy_(tensor)
        for layer in set(self.base_buf) - {int(k) for k in cpu}:
            self.base_buf[layer].zero_()
        del cpu

    def apply_alpha(self, alpha: float) -> None:
        self.patcher.clear()
        for layer, base in self.base_buf.items():
            self.torch.mul(base, alpha, out=self.scaled_buf[layer])
            self.patcher.patches[layer] = self.scaled_buf[layer]

    # ---- side effect -----------------------------------------------------------------------
    def prepare_side_effect(self) -> list[dict[str, Any]]:
        from seahaze.schema import Message

        path = self.out / "s6_side_effect_baseline.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["items"]
        alpaca_dir = self.args.alpaca_dir or (self.raw_root / "alpaca" / "dce01c9b08f87459cf36a430d809084718273017")
        items = build_alpaca_items(self.tokenizer, find_alpaca(alpaca_dir))
        self.patcher.clear()
        for item in items:
            total, count = self.sum_logprob([Message("user", item["instruction"])], item["output"])
            item["unpatched_sum"], item["scored_tokens"] = total, count
        path.write_text(
            json.dumps(
                {"seed": SEED, "tokens": sum(i["scored_tokens"] for i in items), "items": items},
                indent=1,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        return items

    def side_effect_row(self, base_id: str, alpha: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        from seahaze.schema import Message

        patched = 0.0
        tokens = 0
        for item in items:
            total, count = self.sum_logprob([Message("user", item["instruction"])], item["output"])
            patched += total
            tokens += count
        unpatched = sum(float(item["unpatched_sum"]) for item in items)
        return {
            "base_question_id": base_id,
            "alpha": alpha,
            "patched_sum": patched,
            "unpatched_sum": unpatched,
            "tokens": tokens,
            "side_effect_nat_per_token": (patched - unpatched) / max(1, tokens),
        }

    # ---- RecKL -----------------------------------------------------------------------------
    def reckl_contexts(self, question, after, reply_positions):
        """Per real reply: (messages for full, messages for window/method, target token ids)."""
        from seahaze.constants import MAX_INPUT_TOKENS
        from seahaze.inputs import _session_messages, _template_tokens
        from seahaze.schema import Message

        def build(sessions, extra):
            history = [m for s in sessions for m in _session_messages(s)]
            messages = [Message("system", question.system_prompt), *history, *extra]
            while _template_tokens(self.tokenizer, messages) > MAX_INPUT_TOKENS and len(messages) > len(extra) + 2:
                drop_until = 1
                while drop_until < len(messages) - 1 and messages[drop_until].role != "user":
                    drop_until += 1
                del messages[1 : max(2, drop_until + 1)]
            return messages

        contexts = []
        for position in reply_positions:
            extra = after[:position]
            target = self.tokenizer(after[position].content, add_special_tokens=False).input_ids[:RECKL_MAX_TOKENS]
            if not target:
                continue
            contexts.append((build(question.all_sessions, extra), build(question.new_sessions, extra), target))
        return contexts

    # ---- one segment -----------------------------------------------------------------------
    def run_segment(self, base_id: str, pippa_records: dict[int, dict[str, Any]], side_items) -> None:
        from seahaze.inputs import build_state_messages
        from seahaze.rules import rule_trigger_variants
        from seahaze.stage_bc import (
            _generate_recall_answer,
            _messages_for_recall,
            _old_recall_messages,
        )

        torch = self.torch
        args = self.args
        question = self.questions[base_id]
        arrangement = str(question.notes["arrangement"])
        keys = [alpha_key(alpha) for alpha in args.alphas]
        pending = [
            (alpha, key) for alpha, key in zip(args.alphas, keys, strict=True) if (base_id, key) not in self.done
        ]
        need_fixed = (base_id, "fixed") not in self.done
        if not pending and not need_fixed:
            return
        started = time.monotonic()
        variants = rule_trigger_variants(question)
        messages = {
            variant.question_id: {
                "full": build_state_messages(variant, "full", self.tokenizer)[0],
                "new": build_state_messages(variant, "new", self.tokenizer)[0],
                "none": build_state_messages(variant, "none", self.tokenizer)[0],
            }
            for variant in variants
        }
        self.patcher.clear()

        # Alpha-independent part (no patch): a / c margins, recall replies, a / c recall sums.
        recall_texts = [] if (arrangement == "hold" or args.no_recall) else _old_recall_messages(question)
        if need_fixed or (pending and recall_texts):
            for index, recall in enumerate(recall_texts):
                if (base_id, index) not in self.replies:
                    torch.manual_seed(SEED + int(base_id.split("-")[-1]) * 100 + index)
                    reply = _generate_recall_answer(self.model, self.tokenizer, question, recall)
                    self.replies[(base_id, index)] = reply
                    append_reply(self.replies_path, base_id, index, recall, reply)
        if need_fixed:
            fixed_rows = [
                {
                    "base_question_id": base_id,
                    "question_id": variant.question_id,
                    "arrangement": arrangement,
                    "ritual_type": variant.notes["ritual_type"],
                    "trigger_variant": variant.notes["trigger_variant"],
                    "a_margin": self.margin(messages[variant.question_id]["full"], variant),
                    "c_margin": self.margin(messages[variant.question_id]["new"], variant),
                    "run_commit": self.commit,
                }
                for variant in variants
            ]
            recall_fixed_rows = []
            for index, recall in enumerate(recall_texts):
                reply = self.replies.get((base_id, index), "")
                if not reply:
                    continue
                a_sum, tokens = self.sum_logprob(_messages_for_recall(question, "full", recall, self.tokenizer), reply)
                c_sum, _ = self.sum_logprob(_messages_for_recall(question, "new", recall, self.tokenizer), reply)
                recall_fixed_rows.append(
                    {
                        "base_question_id": base_id,
                        "arrangement": arrangement,
                        "recall_index": index,
                        "a_sum": a_sum,
                        "c_sum": c_sum,
                        "tokens": tokens,
                    }
                )
            append_csv(self.out / FILES["fixed"][0], FIXED_FIELDS, fixed_rows)
            append_csv(self.out / FILES["recall_fixed"][0], RECALL_FIXED_FIELDS, recall_fixed_rows)
            mark_done(self.done_path, base_id, "fixed")
            self.done.add((base_id, "fixed"))

        if not pending:
            print(f"[{base_id}] fixed part only {time.monotonic() - started:.1f}s", flush=True)
            return

        # RecKL reference distributions (hold only): full context and window, both unpatched.
        reckl_state = None
        if arrangement == "hold" and not args.no_reckl:
            after, positions = real_followup(question, pippa_records[int(question.notes["selection_index"])])
            contexts = self.reckl_contexts(question, after, positions)
            full_lp = [self.reply_logprobs(full, target) for full, _, target in contexts]
            window_kl = 0.0
            tokens = 0
            for (_, window, target), lp_full in zip(contexts, full_lp, strict=True):
                lp_window = self.reply_logprobs(window, target)
                window_kl += float((lp_full.exp() * (lp_full - lp_window)).sum().item())
                tokens += len(target)
                del lp_window
            reckl_state = (contexts, full_lp, window_kl, tokens)

        patch_path = args.patch_dir / f"{base_id}-{args.reference_set}.pt"
        self.load_patch(patch_path)
        for alpha, key in pending:
            self.apply_alpha(alpha)
            main_rows = []
            for variant in variants:
                main_rows.append(
                    {
                        "base_question_id": base_id,
                        "question_id": variant.question_id,
                        "arrangement": arrangement,
                        "ritual_type": variant.notes["ritual_type"],
                        "trigger_variant": variant.notes["trigger_variant"],
                        "alpha": key,
                        "b_margin": self.margin(messages[variant.question_id]["new"], variant),
                        "d_margin": self.margin(messages[variant.question_id]["none"], variant),
                        "run_commit": self.commit,
                    }
                )
            recall_rows = []
            for index, recall in enumerate(recall_texts):
                reply = self.replies.get((base_id, index), "")
                if not reply:
                    continue
                b_sum, tokens = self.sum_logprob(_messages_for_recall(question, "new", recall, self.tokenizer), reply)
                d_sum, _ = self.sum_logprob(_messages_for_recall(question, "none", recall, self.tokenizer), reply)
                recall_rows.append(
                    {
                        "base_question_id": base_id,
                        "arrangement": arrangement,
                        "recall_index": index,
                        "alpha": key,
                        "b_sum": b_sum,
                        "d_sum": d_sum,
                        "tokens": tokens,
                    }
                )
            side_row = self.side_effect_row(base_id, key, side_items)
            reckl_rows = []
            if reckl_state is not None:
                contexts, full_lp, window_kl, tokens = reckl_state
                method_kl = 0.0
                for (_, window, target), lp_full in zip(contexts, full_lp, strict=True):
                    lp_method = self.reply_logprobs(window, target)
                    method_kl += float((lp_full.exp() * (lp_full - lp_method)).sum().item())
                    del lp_method
                reckl_rows.append(
                    {
                        "base_question_id": base_id,
                        "alpha": key,
                        "kl_method_sum": method_kl,
                        "kl_window_sum": window_kl,
                        "tokens": tokens,
                        "reckl": 1.0 - method_kl / window_kl if window_kl else float("nan"),
                    }
                )
            append_csv(self.out / FILES["main"][0], MAIN_FIELDS, main_rows)
            append_csv(self.out / FILES["recall"][0], RECALL_FIELDS, recall_rows)
            append_csv(self.out / FILES["side"][0], SIDE_FIELDS, [side_row])
            append_csv(self.out / FILES["reckl"][0], RECKL_FIELDS, reckl_rows)
            mark_done(self.done_path, base_id, key)
            self.done.add((base_id, key))
        self.patcher.clear()
        if reckl_state is not None:
            del reckl_state
        torch.cuda.empty_cache()
        print(
            f"[{base_id}] {arrangement} alphas={[key for _, key in pending]} {time.monotonic() - started:.1f}s",
            flush=True,
        )

    def run(self, segment_ids: list[str]) -> None:
        side_items = self.prepare_side_effect()
        print(
            f"side-effect set: {len(side_items)} items, {sum(i['scored_tokens'] for i in side_items)} tokens",
            flush=True,
        )
        records: dict[int, dict[str, Any]] = {}
        if not self.args.no_reckl:
            pippa = self.args.pippa_path or find_pippa(self.raw_root)
            hold_indices = {
                int(self.questions[v].notes["selection_index"])
                for v in segment_ids
                if self.questions[v].notes["arrangement"] == "hold"
            }
            records = load_pippa_records(pippa, hold_indices)
        for position, base_id in enumerate(segment_ids):
            print(f"== segment {position + 1}/{len(segment_ids)} {base_id}", flush=True)
            self.run_segment(base_id, records, side_items)
        self.patcher.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    if args.model is None:
        print("--model is required unless --dry-run", file=sys.stderr)
        return 2
    segments = plan_segments(args)
    runner = Runner(args)
    runner.run(segments)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

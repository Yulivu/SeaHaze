#!/usr/bin/env python3
"""P0b Supplement 8, section 3: write-strength probe for the ritual (hold / modify / withdraw) segments.

For every chosen base segment and every tier a NEW patch is written from sessions 1-2 with the verified slow
student-reforward path (``seahaze.patching.fit_reference_patch``; sequential layers, every layer re-fits against a
student that already carries the earlier layers). The reference set is the cached "default + rule demonstration"
set that B3 used (``<b3 run>/reference_cache/<id>-demonstration.jsonl``), read as-is, so tiers differ only in the
knob that is being probed. Tiers are independent, never stacked:

  P0   control: default configuration (should reproduce the B3 patch; not part of the default tier list)
  P1a  lambda0 = default / 10          (ridge strength lambda = lambda0 * ||H^T H||_F^2 / tr(H^T H))
  P1b  lambda0 = default / 100
  P2a  rows of H and E of the rule_demo references multiplied by sqrt(3)   (weight 3 in the least squares)
  P2b  same with sqrt(10)                                                  (weight 10)
  P3   nine example exchanges per rule instead of three: the teacher regenerates every rule_demo reference with
       the prompt below (greedy, up to --demo9-max-new tokens), cached as JSONL in <out>/demo9_cache/.

Note on P2: scaling the rows also scales H^T H, so the ridge term lambda grows by the same factor as the data
term and the weighting is a pure reweighting of references, not a change of regularisation strength.

Each written patch is evaluated at alpha = 1 exactly as in s6_alpha_check.py: b = patch + sessions 3-4 in
context, d = patch only, margin = S(current) - S(stale), error = margin <= 0, paraphrase triggers primary and the
original trigger also reported; Rec(b) for modify/withdraw uses the recall replies that were sampled once from
the unpatched full-context model in the alpha check (same replies, so tiers are comparable); the side effect is
nat/token on the same Alpaca set (cached unpatched baseline). The patch itself is only kept in GPU memory and is
written to <out>/patches/ (fp32, page cache dropped) only when --keep is given.

Per-tier files: probe_<tier>_scores.csv, probe_<tier>_recall.csv, probe_<tier>_summary.csv (one row per
segment with timing, ||patch||_F summed over layers, side effect). Resumable per (segment, tier).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import s6_alpha_check as base  # noqa: E402

DEMO_PROMPT_REPLACE = ("three short example exchanges", "nine short example exchanges")
DEFAULT_TIERS = ("P1a", "P1b", "P2a", "P2b", "P3")
TIER_CONFIG: dict[str, dict[str, Any]] = {
    "P0": {"lambda_divisor": 1.0, "demo_weight": 1.0, "demo9": False},
    "P1a": {"lambda_divisor": 10.0, "demo_weight": 1.0, "demo9": False},
    "P1b": {"lambda_divisor": 100.0, "demo_weight": 1.0, "demo9": False},
    "P2a": {"lambda_divisor": 1.0, "demo_weight": 3.0, "demo9": False},
    "P2b": {"lambda_divisor": 1.0, "demo_weight": 10.0, "demo9": False},
    "P3": {"lambda_divisor": 1.0, "demo_weight": 1.0, "demo9": True},
}
ARRANGEMENTS = ("hold", "modify", "withdraw")
B3_RUN = "stage_b/b300-b3-rules-recompute-20261124-r1"

SCORE_FIELDS = [
    "base_question_id",
    "question_id",
    "arrangement",
    "ritual_type",
    "trigger_variant",
    "tier",
    "alpha",
    "b_margin",
    "d_margin",
    "run_commit",
]
RECALL_FIELDS = ["base_question_id", "arrangement", "recall_index", "tier", "alpha", "b_sum", "d_sum", "tokens"]
SUMMARY_FIELDS = [
    "base_question_id",
    "arrangement",
    "tier",
    "reference_count",
    "rule_demo_refs",
    "rule_demo_tokens",
    "rule_demo_user_lines",
    "lambda0",
    "demo_weight",
    "reference_seconds",
    "teacher_seconds",
    "student_seconds",
    "solve_seconds",
    "fit_seconds",
    "student_forward_count",
    "eval_seconds",
    "frobenius_sum",
    "frobenius_mean",
    "frobenius_per_layer",
    "lambda_mean",
    "fallbacks",
    "side_effect_nat_per_token",
    "side_tokens",
    "run_commit",
]


def demo9_prompt(bot_name: str) -> str:
    """The probe's nine-exchange variant of RULE_DEMO_PROMPT; every other word is unchanged."""
    from seahaze.rules import RULE_DEMO_PROMPT

    old, new = DEMO_PROMPT_REPLACE
    if old not in RULE_DEMO_PROMPT:
        raise ValueError("RULE_DEMO_PROMPT no longer contains the phrase to replace")
    return RULE_DEMO_PROMPT.replace(old, new).replace("{bot_name}", bot_name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True, help="B3 run reference_cache directory")
    parser.add_argument("--alpha-dir", type=Path, required=True, help="alpha-check output (recall replies, baseline)")
    parser.add_argument("--b3-patch-dir", type=Path, default=None, help="B3 patch_cache (only for --measure-one)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tiers", nargs="+", default=list(DEFAULT_TIERS), choices=sorted(TIER_CONFIG))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--segments", type=int, default=18, help="total, split evenly over hold/modify/withdraw")
    group.add_argument("--per-arrangement", type=int, default=None)
    group.add_argument("--all", action="store_true", help="all effective segments")
    group.add_argument("--base-ids", nargs="+", default=None)
    parser.add_argument("--measure-one", nargs="?", const="", default=None, metavar="BASE_ID")
    parser.add_argument("--demo9-max-new", type=int, default=1200)
    parser.add_argument("--keep", action="store_true", help="save each written fp32 patch under <out>/patches")
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.alphas = [1.0]
    args.reference_set = "demonstration"
    args.patch_dir = args.reference_dir
    args.alpaca_dir = None
    args.pippa_path = None
    return args


def select_segments(args: argparse.Namespace, questions: dict[str, Any]) -> list[str]:
    ids = sorted(base.effective_ritual_ids(args.stage_a_summary))
    if args.base_ids:
        return [value for value in args.base_ids if value in ids]
    if args.all:
        return ids
    per = args.per_arrangement if args.per_arrangement is not None else args.segments // 3
    grouped = {a: [i for i in ids if questions[i].notes["arrangement"] == a][:per] for a in ARRANGEMENTS}
    # Round robin so a partial run still covers all three arrangements.
    ordered: list[str] = []
    for position in range(per):
        for arrangement in ARRANGEMENTS:
            if position < len(grouped[arrangement]):
                ordered.append(grouped[arrangement][position])
    return ordered


def tier_files(out: Path, tier: str) -> dict[str, Path]:
    return {
        "scores": out / f"probe_{tier}_scores.csv",
        "recall": out / f"probe_{tier}_recall.csv",
        "summary": out / f"probe_{tier}_summary.csv",
    }


def dry_run(args: argparse.Namespace) -> int:
    from seahaze.persistence import read_questions

    questions = {q.question_id: q for q in read_questions(args.questions)}
    segments = select_segments(args, questions)
    if args.measure_one is not None:
        segments = [args.measure_one or segments[0]]
    done = base.read_done(args.output_dir / "s6_probe_done.jsonl")
    tiers = ["P0"] if args.measure_one is not None else list(args.tiers)
    missing_refs = [v for v in segments if not (args.reference_dir / f"{v}-demonstration.jsonl").exists()]
    replies = base.read_jsonl_dict(args.alpha_dir / "s6_recall_replies.jsonl")
    per_arrangement: dict[str, int] = {}
    for value in segments:
        arrangement = str(questions[value].notes["arrangement"])
        per_arrangement[arrangement] = per_arrangement.get(arrangement, 0) + 1
    pending = [(v, t) for v in segments for t in tiers if (v, t) not in done]
    needs_replies = [
        v for v in segments if questions[v].notes["arrangement"] != "hold" and not any(k[0] == v for k in replies)
    ]
    required = ("s6_recall_replies.jsonl", "s6_side_effect_baseline.json", "s6_alpha_recall_fixed.csv")
    report = {
        "segments": segments,
        "per_arrangement": per_arrangement,
        "tiers": tiers,
        "tier_config": {t: TIER_CONFIG[t] for t in tiers},
        "pairs_total": len(segments) * len(tiers),
        "pairs_pending": len(pending),
        "missing_reference_caches": missing_refs,
        "alpha_dir_files_missing": [name for name in required if not (args.alpha_dir / name).exists()],
        "modify_withdraw_without_recall_replies": needs_replies,
        "demo9_prompt_example": demo9_prompt("{bot_name}"),
        "demo9_max_new_tokens": args.demo9_max_new,
        "keep_patches": bool(args.keep),
        "note": "no model is loaded in --dry-run",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    problem = missing_refs or report["alpha_dir_files_missing"] or needs_replies
    return 1 if problem else 0


class Probe:
    def __init__(self, args: argparse.Namespace, model=None, tokenizer=None) -> None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in ("s6_recall_replies.jsonl", "s6_side_effect_baseline.json", "s6_alpha_recall_fixed.csv"):
            target = args.output_dir / name
            if not target.exists():
                shutil.copyfile(args.alpha_dir / name, target)
        self.args = args
        self.runner = base.Runner(args, model=model, tokenizer=tokenizer)
        self.out = args.output_dir
        self.done_path = self.out / "s6_probe_done.jsonl"
        self.done = base.read_done(self.done_path)
        self.torch = self.runner.torch
        self.side_items: list[dict[str, Any]] = []

    # ---- references ------------------------------------------------------------------------
    def load_references(self, question) -> tuple[list, float]:
        from seahaze.patch_references import references_for_sessions

        started = time.monotonic()
        references, removed = references_for_sessions(
            self.runner.model,
            self.runner.tokenizer,
            question.old_sessions,
            system_prompt=question.system_prompt,
            eval_question=question.question,
            include_self_study=True,
            rule_question=question,
            include_rule_demo=True,
            cache_path=self.args.reference_dir / f"{question.question_id}-demonstration.jsonl",
        )
        if removed or not any(reference.kind == "rule_demo" for reference in references):
            raise ValueError(f"{question.question_id}: reference cache is missing or has no rule demonstration")
        return references, time.monotonic() - started

    def nine_demo_references(self, question, references: list) -> tuple[list, float]:
        """Regenerate every rule_demo reference with the nine-exchange prompt (greedy), cached as JSONL."""
        from seahaze.schema import Message, PatchReference
        from seahaze.scoring import generate_text
        from seahaze.text import jaccard

        cache = self.out / "demo9_cache" / f"{question.question_id}.jsonl"
        prompt = demo9_prompt(str(question.notes.get("bot_name", "Assistant")))
        demo_positions = [i for i, ref in enumerate(references) if ref.kind == "rule_demo"]
        cached: list[dict[str, Any]] = []
        if cache.exists():
            cached = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(cached) != len(demo_positions) or any(row["prompt"] != prompt for row in cached):
            cached = []
            self.runner.patcher.clear()
            for position in demo_positions:
                reference = references[position]
                teacher = [*reference.teacher_messages[:-1], Message("user", prompt)]
                started = time.monotonic()
                reply = generate_text(
                    self.runner.model,
                    self.runner.tokenizer,
                    teacher,
                    max_new_tokens=self.args.demo9_max_new,
                    temperature=0.0,
                )
                cached.append(
                    {
                        "reference_index": position,
                        "prompt": prompt,
                        "max_new_tokens": self.args.demo9_max_new,
                        "reply": reply,
                        "seconds": time.monotonic() - started,
                    }
                )
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text("\n".join(json.dumps(row, ensure_ascii=True) for row in cached) + "\n", encoding="utf-8")
        replaced = list(references)
        for position, row in zip(demo_positions, cached, strict=True):
            reference = references[position]
            if not row["reply"] or jaccard(row["reply"], question.question) >= 0.5:
                raise ValueError(f"{question.question_id}: unusable nine-exchange demonstration")
            replaced[position] = PatchReference(
                teacher_messages=[*reference.teacher_messages[:-1], Message("user", prompt)],
                student_messages=[*reference.student_messages[:-1], Message("user", prompt)],
                suffix_text=row["reply"],
                kind="rule_demo",
            )
        return replaced, float(sum(row["seconds"] for row in cached))

    # ---- writing and evaluating ------------------------------------------------------------
    def write_patch(self, references: list, tier: str):
        from seahaze.constants import PATCHKV_LAMBDA0
        from seahaze.patching import fit_reference_patch

        config = TIER_CONFIG[tier]
        weight = float(config["demo_weight"])
        scales = None
        if weight != 1.0:
            scales = [math.sqrt(weight) if ref.kind == "rule_demo" else 1.0 for ref in references]
        self.runner.patcher.clear()
        lambda0 = PATCHKV_LAMBDA0 / float(config["lambda_divisor"])
        result = fit_reference_patch(
            self.runner.model,
            self.runner.tokenizer,
            self.runner.patcher,
            references,
            method="patchkv",
            lambda0=lambda0,
            row_scales=scales,
        )
        return result, lambda0

    def evaluate(self, question, tier: str) -> tuple[list[dict], list[dict], dict[str, Any]]:
        from seahaze.inputs import build_state_messages
        from seahaze.rules import rule_trigger_variants
        from seahaze.stage_bc import _messages_for_recall, _old_recall_messages

        runner = self.runner
        arrangement = str(question.notes["arrangement"])
        score_rows = []
        for variant in rule_trigger_variants(question):
            score_rows.append(
                {
                    "base_question_id": question.question_id,
                    "question_id": variant.question_id,
                    "arrangement": arrangement,
                    "ritual_type": variant.notes["ritual_type"],
                    "trigger_variant": variant.notes["trigger_variant"],
                    "tier": tier,
                    "alpha": "1",
                    "b_margin": runner.margin(build_state_messages(variant, "new", runner.tokenizer)[0], variant),
                    "d_margin": runner.margin(build_state_messages(variant, "none", runner.tokenizer)[0], variant),
                    "run_commit": runner.commit,
                }
            )
        recall_rows = []
        if arrangement != "hold":
            for index, recall in enumerate(_old_recall_messages(question)):
                reply = runner.replies.get((question.question_id, index), "")
                if not reply:
                    continue
                new_messages = _messages_for_recall(question, "new", recall, runner.tokenizer)
                none_messages = _messages_for_recall(question, "none", recall, runner.tokenizer)
                b_sum, tokens = runner.sum_logprob(new_messages, reply)
                d_sum, _ = runner.sum_logprob(none_messages, reply)
                recall_rows.append(
                    {
                        "base_question_id": question.question_id,
                        "arrangement": arrangement,
                        "recall_index": index,
                        "tier": tier,
                        "alpha": "1",
                        "b_sum": b_sum,
                        "d_sum": d_sum,
                        "tokens": tokens,
                    }
                )
        side = runner.side_effect_row(question.question_id, "1", self.side_items)
        return score_rows, recall_rows, side

    def run_pair(self, question, tier: str, references: list, reference_seconds: float, evaluate: bool = True):
        torch = self.torch
        demo_refs = [ref for ref in references if ref.kind == "rule_demo"]
        tokenizer = self.runner.tokenizer
        demo_tokens = sum(len(tokenizer(ref.suffix_text, add_special_tokens=False).input_ids) for ref in demo_refs)
        user_lines = sum(
            1
            for ref in demo_refs
            for line in ref.suffix_text.splitlines()
            if line.strip().casefold().startswith("user:")
        )
        result, lambda0 = self.write_patch(references, tier)
        norms = [float(torch.linalg.norm(t).item()) for _, t in sorted(self.runner.patcher.patches.items())]
        started = time.monotonic()
        score_rows: list[dict] = []
        recall_rows: list[dict] = []
        side: dict[str, Any] = {}
        if evaluate:
            score_rows, recall_rows, side = self.evaluate(question, tier)
        summary = {
            "base_question_id": question.question_id,
            "arrangement": question.notes["arrangement"],
            "tier": tier,
            "reference_count": len(references),
            "rule_demo_refs": len(demo_refs),
            "rule_demo_tokens": demo_tokens,
            "rule_demo_user_lines": user_lines,
            "lambda0": lambda0,
            "demo_weight": TIER_CONFIG[tier]["demo_weight"],
            "reference_seconds": reference_seconds,
            "teacher_seconds": result.teacher_seconds,
            "student_seconds": result.student_seconds,
            "solve_seconds": result.solve_seconds,
            "fit_seconds": result.elapsed_seconds,
            "student_forward_count": result.student_forward_count,
            "eval_seconds": time.monotonic() - started,
            "frobenius_sum": sum(norms),
            "frobenius_mean": sum(norms) / max(1, len(norms)),
            "frobenius_per_layer": json.dumps([round(v, 4) for v in norms]),
            "lambda_mean": sum(s.lambda_value for s in result.stats) / max(1, len(result.stats)),
            "fallbacks": sum(bool(s.fallback) for s in result.stats),
            "side_effect_nat_per_token": side.get("side_effect_nat_per_token", ""),
            "side_tokens": side.get("tokens", ""),
            "run_commit": self.runner.commit,
        }
        if self.args.keep:
            from seahaze.persistence import save_tensors

            target = self.out / "patches"
            target.mkdir(exist_ok=True)
            cpu = {layer: tensor.detach().cpu() for layer, tensor in self.runner.patcher.patches.items()}
            save_tensors(cpu, target / f"{question.question_id}-{tier}.pt")
            del cpu
        return summary, score_rows, recall_rows, result

    def run(self, segments: list[str], tiers: list[str]) -> None:
        self.side_items = self.runner.prepare_side_effect()
        for position, base_id in enumerate(segments):
            todo = [tier for tier in tiers if (base_id, tier) not in self.done]
            if not todo:
                continue
            question = self.runner.questions[base_id]
            references, load_seconds = self.load_references(question)
            nine: tuple[list, float] | None = None
            for tier in todo:
                started = time.monotonic()
                refs, ref_seconds = references, load_seconds
                if TIER_CONFIG[tier]["demo9"]:
                    if nine is None:
                        nine = self.nine_demo_references(question, references)
                    refs, ref_seconds = nine[0], load_seconds + nine[1]
                summary, scores, recall, _ = self.run_pair(question, tier, refs, ref_seconds)
                files = tier_files(self.out, tier)
                base.append_csv(files["scores"], SCORE_FIELDS, scores)
                base.append_csv(files["recall"], RECALL_FIELDS, recall)
                base.append_csv(files["summary"], SUMMARY_FIELDS, [summary])
                base.mark_done(self.done_path, base_id, tier)
                self.done.add((base_id, tier))
                self.runner.patcher.clear()
                if self.torch.cuda.is_available():
                    self.torch.cuda.empty_cache()
                print(
                    f"[{position + 1}/{len(segments)}] {base_id} {question.notes['arrangement']} {tier} "
                    f"{time.monotonic() - started:.1f}s fit={summary['fit_seconds']:.1f}s",
                    flush=True,
                )
        print("DONE", flush=True)

    def measure_one(self, base_id: str) -> dict[str, Any]:
        """One default-configuration write with a timing breakdown; compare it with the stored B3 patch."""
        from seahaze.persistence import load_tensors

        torch = self.torch
        question = self.runner.questions[base_id]
        references, load_seconds = self.load_references(question)
        summary, _, _, result = self.run_pair(question, "P0", references, load_seconds, evaluate=False)
        written = {layer: t.detach().cpu() for layer, t in self.runner.patcher.patches.items()}
        self.runner.patcher.clear()
        relative: list[float] = []
        if self.args.b3_patch_dir is not None:
            stored = load_tensors(self.args.b3_patch_dir / f"{base_id}-demonstration.pt")
            for layer, tensor in sorted(written.items()):
                reference = stored[layer].float()
                relative.append(float(torch.linalg.norm(tensor.float() - reference) / torch.linalg.norm(reference)))
            del stored
        report = {
            "base_question_id": base_id,
            "reference_load_seconds": load_seconds,
            "teacher_forward_seconds": result.teacher_seconds,
            "student_fit_seconds": result.student_seconds,
            "solve_seconds": result.solve_seconds,
            "fit_total_seconds": result.elapsed_seconds,
            "student_forward_count": result.student_forward_count,
            "references": len(references),
            "relative_difference_to_b3_patch": (
                {"max": max(relative), "mean": sum(relative) / len(relative)} if relative else None
            ),
            "frobenius_sum": summary["frobenius_sum"],
        }
        (self.out / "s6_probe_measure_one.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    if args.model is None:
        print("--model is required unless --dry-run", file=sys.stderr)
        return 2
    probe = Probe(args)
    segments = select_segments(args, probe.runner.questions)
    if args.measure_one is not None:
        probe.measure_one(args.measure_one or segments[0])
        return 0
    probe.run(segments, list(args.tiers))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())

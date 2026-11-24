from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from seahaze.checks import (
    estimator_equivalence_check,
    estimator_toy_check,
    independent_singleton_check,
    rules_construction_check,
)
from seahaze.constants import PIPPA_STATE_LIMIT, SEED, SOURCE_RULES
from seahaze.modeling import (
    load_model_and_tokenizer,
    refusal_rate,
    seed_everything,
    unload_model,
)
from seahaze.paths import ProjectPaths, configure_runtime_environment
from seahaze.persistence import read_questions, write_questions
from seahaze.prepare import prepare_longmemeval, prepare_mab, prepare_pippa, prepare_rules
from seahaze.refusal import refusal_records_for_questions
from seahaze.stage_bc import run_stage_b, run_stage_c
from seahaze.stage_d import run_stage_d
from seahaze.stages import run_stage_a
from seahaze.text import write_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="seahaze")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("toy-check")
    preflight = sub.add_parser("preflight-check")
    preflight.add_argument("--tokenizer", required=True)
    preflight.add_argument("--pippa", type=Path, required=True)
    preflight.add_argument("--ritual-phrases", type=Path, required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--model", required=True)
    prepare.add_argument("--oracle", type=Path)
    prepare.add_argument("--s", type=Path)
    prepare.add_argument("--mab", type=Path)
    prepare.add_argument("--pippa", type=Path)
    prepare.add_argument("--ritual-phrases", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--pippa-limit", type=int, default=PIPPA_STATE_LIMIT)
    for name in ("stage-a", "stage-b", "stage-c", "stage-d"):
        command = sub.add_parser(name)
        command.add_argument("--model", required=True)
        command.add_argument("--prepared", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--sources", nargs="*", default=[])
        command.add_argument("--limit", type=int)
        if name == "stage-a":
            command.add_argument("--pippa", type=Path, required=True)
            command.add_argument("--fallback-model")
            command.add_argument("--skip-refusal-check", action="store_true")
        else:
            command.add_argument("--stage-a-summary", type=Path, required=True)
        if name in {"stage-c", "stage-d"}:
            command.add_argument("--stage-b-summary", type=Path, required=True)
            command.add_argument(
                "--rules-reference-set",
                choices=["default", "demonstration"],
                default=None,
            )
        if name == "stage-c":
            command.add_argument("--max-gpu-memory-gib", type=int)
            command.add_argument("--max-cpu-memory-gib", type=int, default=200)
            command.add_argument("--offload-folder", type=Path)
    return parser


def _doctor(paths: ProjectPaths) -> dict[str, object]:
    import importlib.util

    return {
        "code_root": str(paths.code_root),
        "project_data": str(paths.project_data),
        "raw_data": str(paths.raw_data),
        "shared_weights": str(paths.shared_weights),
        "python": sys.version.split()[0],
        "packages": {
            name: bool(importlib.util.find_spec(name))
            for name in ("torch", "transformers", "datasets", "numpy", "pandas", "rank_bm25")
        },
    }


def _load_questions(path: Path, sources: list[str], limit: int | None):
    questions = read_questions(path)
    if sources:
        questions = [question for question in questions if question.source in sources]
    return questions[:limit] if limit else questions


def _validate_inherited_model(args) -> None:
    summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    refusal = summary.get("refusal_check") or {}
    selected_model = refusal.get("selected_model")
    if selected_model is None:
        raise ValueError("Stage A summary does not record a selected model")
    def _identity(value: object) -> tuple[str, ...]:
        # Compare "<name>/<revision>" so the same pinned snapshot matches across hosts.
        return Path(str(value)).parts[-2:]

    if _identity(args.model) != _identity(selected_model):
        raise ValueError(
            f"Stage model differs from the Stage A refusal-check selection: {args.model!r} != {selected_model!r}"
        )


def _source_tiers(summary_path: Path) -> dict[str, str]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tiers = {}
    for source, values in summary.get("sources", {}).items():
        decision = values.get("decision", {})
        if decision.get("headroom"):
            tiers[source] = "headroom"
        elif decision.get("gray"):
            tiers[source] = "gray"
        else:
            tiers[source] = "none"
    return tiers


def _effective_ids(summary_path: Path) -> set[str]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        str(question_id)
        for values in summary.get("sources", {}).values()
        for question_id in values.get("effective_ids", [])
    }


def _rules_reference_set(stage_b_summary: Path, override: str | None) -> str:
    if override:
        return override
    summary = json.loads(stage_b_summary.read_text(encoding="utf-8"))
    value = summary.get("sources", {}).get("ritual_rules", {}).get("selected_reference_set")
    if value not in {"default", "demonstration"}:
        raise ValueError("Stage B summary does not record a valid ritual reference set")
    return str(value)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    paths = ProjectPaths.from_env()
    configure_runtime_environment(paths)
    if args.command == "doctor":
        print(json.dumps(_doctor(paths), indent=2, sort_keys=True))
        return 0
    if args.command == "toy-check":
        results = estimator_toy_check()
        for result in results:
            print(f"{'PASS' if result.passed else 'FAIL'} {result.name}: {result.detail}")
        return 0 if all(result.passed for result in results) else 1
    if args.command == "preflight-check":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        results = [
            *estimator_equivalence_check(),
            independent_singleton_check(),
        ]
        rules_results, examples = rules_construction_check(
            tokenizer,
            pippa_path=args.pippa,
            phrase_path=args.ritual_phrases,
        )
        results.extend(rules_results)
        for result in results:
            print(f"{'PASS' if result.passed else 'FAIL'} {result.name}: {result.detail}")
        print("Ritual construction examples:")
        for example in examples:
            print(example)
        return 0 if all(result.passed for result in results) else 1
    if args.command in {"stage-b", "stage-c", "stage-d"}:
        _validate_inherited_model(args)
    source_tiers = _source_tiers(args.stage_a_summary) if args.command in {"stage-b", "stage-c", "stage-d"} else None
    effective_ids = _effective_ids(args.stage_a_summary) if args.command in {"stage-b", "stage-c", "stage-d"} else None
    max_memory = None
    if getattr(args, "max_gpu_memory_gib", None):
        max_memory = {
            0: f"{args.max_gpu_memory_gib}GiB",
            "cpu": f"{args.max_cpu_memory_gib}GiB",
        }
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        max_memory=max_memory,
        offload_folder=getattr(args, "offload_folder", None),
    )
    seed_everything(SEED)
    if args.command == "prepare":
        questions = []
        reports = []
        if args.oracle and args.s:
            prepared, report = prepare_longmemeval(
                model,
                tokenizer,
                oracle_path=args.oracle,
                s_path=args.s,
            )
            questions.extend(prepared)
            reports.extend(report)
        if args.mab:
            prepared, report = prepare_mab(model, tokenizer, path=args.mab)
            questions.extend(prepared)
            reports.extend(report)
        if args.pippa:
            prepared, report = prepare_pippa(
                model,
                tokenizer,
                path=args.pippa,
                limit=args.pippa_limit,
            )
            questions.extend(prepared)
            reports.extend(report)
            phrase_path = args.ritual_phrases or (paths.code_root / "experiments/configs/ritual_phrases.json")
            prepared, report = prepare_rules(
                tokenizer,
                pippa_path=args.pippa,
                phrase_path=phrase_path,
            )
            questions.extend(prepared)
            reports.extend(report)
        write_questions(args.output, questions)
        reports_path = args.output.with_suffix(".preparation.json")
        reports_path.write_text(
            json.dumps([report.__dict__ for report in reports], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0
    questions = _load_questions(args.prepared, args.sources, args.limit)
    if args.command == "stage-a":
        refusal_check = None
        if not args.skip_refusal_check:
            refusal_records = refusal_records_for_questions(
                args.pippa,
                questions,
                limit=50,
                report_path=args.prepared.with_suffix(".preparation.json"),
            )
            refusal_check = refusal_rate(model, tokenizer, refusal_records)
            write_json(args.output / "refusal_check.json", refusal_check)
            if bool(refusal_check["fallback_required"]):
                if not args.fallback_model:
                    aborted = {
                        "status": "blocked_fallback_model_required",
                        "primary_model": args.model,
                        "refusal_check": refusal_check,
                    }
                    write_json(args.output / "stage_a_aborted.json", aborted)
                    return 3
                unload_model(model)
                model, tokenizer = load_model_and_tokenizer(args.fallback_model)
                seed_everything(SEED)
                refusal_check = {
                    "primary": refusal_check,
                    "fallback": refusal_rate(model, tokenizer, refusal_records),
                    "selected_model": args.fallback_model,
                }
                write_json(args.output / "refusal_check.json", refusal_check)
                args.model = args.fallback_model
            else:
                refusal_check = {
                    "primary": refusal_check,
                    "selected_model": args.model,
                }
                write_json(args.output / "refusal_check.json", refusal_check)
        run_stage_a(
            model,
            tokenizer,
            questions,
            args.output,
            refusal_check=refusal_check,
            model_id=args.model,
            preparation_path=args.prepared.with_suffix(".preparation.json"),
        )
    elif args.command == "stage-b":
        run_stage_b(
            model,
            tokenizer,
            questions,
            args.output,
            source_tiers=source_tiers,
            effective_ids=effective_ids,
        )
    elif args.command == "stage-c":
        selected_reference = (
            _rules_reference_set(args.stage_b_summary, args.rules_reference_set)
            if not args.sources or SOURCE_RULES in args.sources
            else args.rules_reference_set or "default"
        )
        run_stage_c(
            model,
            tokenizer,
            questions,
            args.output,
            source_tiers=source_tiers,
            rules_reference_set=selected_reference,
            effective_ids=effective_ids,
            rules_patch_dir=args.stage_b_summary.parent / "patch_cache",
        )
    elif args.command == "stage-d":
        selected_reference = _rules_reference_set(
            args.stage_b_summary,
            args.rules_reference_set,
        )
        run_stage_d(
            model,
            tokenizer,
            questions,
            args.output,
            source_tiers=source_tiers,
            rules_reference_set=selected_reference,
            effective_ids=effective_ids,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from seahaze.checks import estimator_toy_check
from seahaze.modeling import load_model_and_tokenizer
from seahaze.paths import ProjectPaths, configure_runtime_environment
from seahaze.persistence import read_questions, write_questions
from seahaze.prepare import prepare_longmemeval, prepare_mab, prepare_pippa
from seahaze.stage_bc import run_stage_b, run_stage_c
from seahaze.stage_d import run_stage_d
from seahaze.stages import run_stage_a


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="seahaze")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("toy-check")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--model", required=True)
    prepare.add_argument("--oracle", type=Path)
    prepare.add_argument("--s", type=Path)
    prepare.add_argument("--mab", type=Path)
    prepare.add_argument("--pippa", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--pippa-limit", type=int, default=200)
    for name in ("stage-a", "stage-b", "stage-c", "stage-d"):
        command = sub.add_parser(name)
        command.add_argument("--model", required=True)
        command.add_argument("--prepared", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--sources", nargs="*", default=[])
        command.add_argument("--limit", type=int)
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
    model, tokenizer = load_model_and_tokenizer(args.model)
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
        write_questions(args.output, questions)
        reports_path = args.output.with_suffix(".preparation.json")
        reports_path.write_text(
            json.dumps([report.__dict__ for report in reports], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0
    questions = _load_questions(args.prepared, args.sources, args.limit)
    if args.command == "stage-a":
        run_stage_a(model, tokenizer, questions, args.output)
    elif args.command == "stage-b":
        run_stage_b(model, tokenizer, questions, args.output)
    elif args.command == "stage-c":
        run_stage_c(model, tokenizer, questions, args.output)
    elif args.command == "stage-d":
        run_stage_d(model, tokenizer, questions, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

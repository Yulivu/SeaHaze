#!/usr/bin/env python3
"""Report maximum context metadata for the three ReSet models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.reset.contexts import effective_context_limit, model_context_metadata


def run(args) -> int:
    models = {}
    for spec in args.model:
        name, raw_path = spec.split("=", 1)
        metadata = model_context_metadata(Path(raw_path))
        models[name] = {**metadata, "effective_limit": effective_context_limit(metadata)}
    report = {"models": models, "longest_observed_history_tokens": args.longest_history_tokens}
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="NAME=/model/path")
    parser.add_argument("--longest-history-tokens", type=int)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

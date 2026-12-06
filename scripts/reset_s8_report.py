#!/usr/bin/env python3
"""Render aggregate-only ReSet metrics into Markdown."""

from __future__ import annotations

import argparse
from pathlib import Path

from seahaze.reset.report import render_json_metric, render_report


def run(args) -> int:
    sections = [
        render_json_metric(path, path.stem.replace("_", " ").title())
        for path in sorted(args.metrics)
    ]
    text = render_report(args.title, sections)
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text(text, encoding="utf-8")
    print(str(args.out))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", default="ReSet Week 1 Report")
    parser.add_argument("--metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

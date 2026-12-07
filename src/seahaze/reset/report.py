"""Markdown-only aggregate report rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PRIVATE_MARKERS = ("private", "messages", "prompt", "response_text", "judge_text", "target", "update")


def _safe(value: Any) -> bool:
    if isinstance(value, dict):
        return all(marker not in str(key).lower() for key in value for marker in PRIVATE_MARKERS) and all(
            _safe(item) for item in value.values()
        )
    if isinstance(value, list):
        return all(_safe(item) for item in value)
    return not isinstance(value, str) or len(value) <= 120


def _scalar(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value).replace("|", "\\|")


def _flatten(value: Any, prefix: str = ""):
    if isinstance(value, dict):
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            label = f"{prefix}.{key}" if prefix else str(key)
            if any(marker in str(key).lower() for marker in PRIVATE_MARKERS):
                continue
            yield from _flatten(item, label)
        return
    if isinstance(value, list):
        if _safe(value):
            yield prefix, "[" + ", ".join(_scalar(item) for item in value) + "]"
        return
    if _safe(value):
        yield prefix, value


def dict_table(value: dict[str, Any]) -> str:
    lines = ["| Key | Value |", "| --- | --- |"]
    for key, item in _flatten(value):
        lines.append(f"| {key} | {_scalar(item)} |")
    return "\n".join(lines)


def render_json_metric(path: Path, heading: str) -> str:
    value = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join([f"## {heading}", dict_table(value)])


def render_report(title: str, sections: list[str]) -> str:
    return "\n\n".join([f"# {title}", *sections]).strip() + "\n"

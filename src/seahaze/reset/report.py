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


def dict_table(value: dict[str, Any]) -> str:
    lines = ["| Key | Value |", "| --- | --- |"]
    for key, item in sorted(value.items()):
        if _safe(item) and not isinstance(item, (dict, list)):
            lines.append(f"| {key} | {_scalar(item)} |")
    return "\n".join(lines)


def render_json_metric(path: Path, heading: str) -> str:
    value = json.loads(path.read_text(encoding="utf-8"))
    parts = [f"## {heading}", dict_table(value)]
    for key, item in sorted(value.items()):
        if isinstance(item, dict) and _safe(item):
            parts.extend(["", f"### {key}", dict_table(item)])
    return "\n".join(parts)


def render_report(title: str, sections: list[str]) -> str:
    return "\n\n".join([f"# {title}", *sections]).strip() + "\n"

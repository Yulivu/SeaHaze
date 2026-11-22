from __future__ import annotations

import json
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from seahaze.constants import PATCHKV_IMPLEMENTATION_DETAILS
from seahaze.paths import ProjectPaths
from seahaze.text import write_json


def git_state(root: Path) -> dict[str, object]:
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            text=True,
        ).strip()
    )
    branch = subprocess.check_output(
        ["git", "-C", str(root), "branch", "--show-current"],
        text=True,
    ).strip()
    return {"commit": commit, "dirty": dirty, "branch": branch}


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def run_metadata(
    model,
    tokenizer,
    *,
    model_id: str | None = None,
) -> dict[str, Any]:
    paths = ProjectPaths.from_env()
    state = git_state(paths.code_root)
    config = getattr(model, "config", None)
    resolved_model = model_id or str(getattr(config, "_name_or_path", getattr(model, "name_or_path", "unknown")))
    return {
        "commit": state["commit"],
        "dirty": state["dirty"],
        "branch": state["branch"],
        "model": resolved_model,
        "tokenizer": getattr(tokenizer, "name_or_path", "unknown"),
        "python": {
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "datasets": package_version("datasets"),
            "accelerate": package_version("accelerate"),
        },
        "attention": str(getattr(config, "_attn_implementation", "unknown")),
        "seed": 20261122,
        "patchkv": PATCHKV_IMPLEMENTATION_DETAILS,
    }


def write_stage_note(
    output_dir: Path,
    stage: str,
    summary: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    decisions = summary.get("decision", summary.get("sources", {}))
    lines = [
        f"# Stage {stage.upper()} Result",
        "",
        f"- Commit: `{metadata['commit']}`",
        f"- Dirty worktree: `{str(metadata['dirty']).lower()}`",
        f"- Branch: `{metadata['branch']}`",
        f"- Model: `{metadata['model']}`",
        f"- Attention: `{metadata['attention']}`",
        f"- Seed: `{metadata['seed']}`",
        "",
        "## Decisions",
        "",
        "```json",
        json.dumps(decisions, indent=2, sort_keys=True),
        "```",
        "",
    ]
    if stage.lower() == "a":
        lines.extend(
            [
                "## PatchKV Implementation Audit",
                "",
                "```json",
                json.dumps(PATCHKV_IMPLEMENTATION_DETAILS, indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
    (output_dir / "RESULT_NOTE.md").write_text("\n".join(lines), encoding="utf-8")


def write_summary(path: Path, value: dict[str, Any]) -> None:
    write_json(path, value)

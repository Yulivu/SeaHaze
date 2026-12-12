"""Single-GPU queue: token preflight, ordered stages, push after each item."""

from __future__ import annotations

import subprocess

STAGES = (
    "download_models",
    "dev3_locator_and_switches",
    "core3_judge_selfcheck_and_updates",
    "core3_baseline_and_v4",
    "core3_locator_chain",
    "sealed_300",
    "breakdown_and_cost",
)


def preflight(github_push, hf_push):
    """Return (ok, reason); callbacks must perform a real push probe."""
    if not github_push():
        return False, "GitHub token cannot push"
    if not hf_push():
        return False, "HF token cannot push"
    return True, "ok"


def run(stages=STAGES, *, github_push, hf_push, runner, pusher):
    ok, reason = preflight(github_push, hf_push)
    if not ok:
        raise RuntimeError(reason)
    for stage in stages:
        runner(stage)
        pusher(stage)
    return list(stages)


def git_push_probe(repo):
    result = subprocess.run(["git", "-C", str(repo), "push", "--dry-run", "origin", "HEAD"],
                            capture_output=True, timeout=60)
    return result.returncode == 0

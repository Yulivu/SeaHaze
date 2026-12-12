"""Single-GPU queue: token preflight, ordered stages, push after each item."""

from __future__ import annotations

import subprocess
from pathlib import Path

GATES = {
    "core3_judge_selfcheck_and_updates": "APPROVE_CORE3",
    "core3_baseline_and_v4": "APPROVE_CORE3",
    "core3_locator_chain": "APPROVE_CORE3",
    "sealed_300": "APPROVE_SEALED",
}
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


def run(stages=STAGES, *, github_push, hf_push, runner, pusher, approval_root=None):
    ok, reason = preflight(github_push, hf_push)
    if not ok:
        raise RuntimeError(reason)
    for stage in stages:
        gate = GATES.get(stage)
        if gate:
            if approval_root is None or not (Path(approval_root) / gate).exists():
                raise RuntimeError(f"missing approval file: {gate}")
        runner(stage)
        pusher(stage)
    return list(stages)


def hf_upload_probe(api, repo_id, path=".queue_probe.json"):
    try:
        api.upload_file(path_or_fileobj=b"probe\n", path_in_repo=path,
                        repo_id=repo_id, repo_type="dataset",
                        commit_message="Queue push probe")
        return True
    except Exception:
        return False


def git_push_probe(repo):
    result = subprocess.run(["git", "-C", str(repo), "push", "--dry-run", "origin", "HEAD"],
                            capture_output=True, timeout=60)
    return result.returncode == 0

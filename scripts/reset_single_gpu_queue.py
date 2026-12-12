"""Single-GPU queue: token preflight, ordered stages, push after each item."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import tempfile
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


def _save(path, state):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".queue-state-")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(state, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def run(stages=STAGES, *, github_push, hf_push, runner, pusher, state_root, approval_root=None):
    """Resume persisted stages; uncertain interrupted execution fails closed.

    runner/pusher are still injected backends, not a GPU command dispatcher.
    A run interrupted inside runner needs manual reconciliation, not a blind rerun.
    """
    stages = list(stages)
    if not stages or len(stages) != len(set(stages)) or any(
        not isinstance(stage, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", stage) for stage in stages
    ):
        raise ValueError("invalid stages")
    root = Path(state_root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / "queue_state.json"
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(path.read_text()) if path.exists() else {"version": 1, "stages": stages, "status": {}}
        if state.get("version") != 1 or state.get("stages") != stages or not isinstance(state.get("status"), dict):
            raise ValueError("queue state does not match this stage plan")
        if any(name not in stages or status not in {"running", "ran", "done"}
               for name, status in state["status"].items()):
            raise ValueError("invalid queue stage state")
        ok, reason = preflight(github_push, hf_push)
        if not ok:
            raise RuntimeError(reason)
        for stage in stages:
            status = state["status"].get(stage)
            if status == "done":
                continue
            gate = GATES.get(stage)
            if gate and (approval_root is None or not (Path(approval_root) / gate).is_file()):
                raise RuntimeError(f"missing approval file: {gate}")
            if status == "running":
                raise RuntimeError(f"stage interrupted; reconcile before resuming: {stage}")
            if status is None:
                state["status"][stage] = "running"
                _save(path, state)
                runner(stage)
                state["status"][stage] = "ran"
                _save(path, state)
            pusher(stage)
            state["status"][stage] = "done"
            _save(path, state)
        return stages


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

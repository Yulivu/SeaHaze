#!/usr/bin/env python3
"""Run the checked dev3 none/latest shards independently of an SSH session.

This is a partial queue: generation retries and the subsequent method and
detector stages are not implemented here and are reported as such.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.reset_fresh_behavior_report import collect


def save_status(path, state):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(tmp, 0o600)
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def alive(pid):
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().split()[2] != "Z"
    except (OSError, IndexError):
        return False


def launch(command, *, env, log):
    with log.open("ab") as output:
        os.chmod(log, 0o600)
        return subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)


def run(args):
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    status_file = args.out / "result_status.json"
    state = {"stage": "preflight", "queue_complete": False,
             "event_retry": "NOT_IMPLEMENTED", "given_methods": "NOT_IMPLEMENTED",
             "relevance": "NOT_IMPLEMENTED", "detector": "NOT_IMPLEMENTED",
             "quota_complete": False, "uniqueness": "unknown", "gpus": {}}
    save_status(status_file, state)
    base_env = dict(os.environ, RESET_ALLOW_LOCAL_MODEL="1", TRANSFORMERS_OFFLINE="1",
                    HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    revision = args.model.name
    shards = args.out / "shards"
    cpu_env = dict(base_env, CUDA_VISIBLE_DEVICES="")
    prep = [sys.executable, "-m", "scripts.reset_fresh_behavior_shards", "--strict", str(args.accepted),
            "--out", str(shards), "--model", str(args.model), "--commit", args.commit]
    try:
        with (args.out / "preflight.log").open("ab") as output:
            os.chmod(output.name, 0o600)
            subprocess.run(prep, env=cpu_env, check=True, stdout=output, stderr=subprocess.STDOUT)
        manifest = json.loads((shards / "manifest_private.json").read_text())
        state["items"] = manifest["items"]
        state["quota_complete"] = manifest["quota_complete"]
        # Only touch the known, user-authorized synthetic load handoff files.
        for gpu in (0, 1):
            (args.old_load / f"fallback_gpu{gpu}" / "handoff").touch(exist_ok=True)
        deadline = time.monotonic() + args.seconds
        workers, fallbacks, fallback_last_start = {}, {}, {}
        for gpu in (0, 1):
            metadata = json.loads((args.old_load / f"fallback_launch_gpu{gpu}_private.json").read_text())
            state["gpus"][str(gpu)] = {"old_fallback_pid": metadata["pid"], "state": "handoff"}
        state["stage"] = "none_latest"
        save_status(status_file, state)
        start_wait = time.monotonic()
        while True:
            for gpu in (0, 1):
                entry = state["gpus"][str(gpu)]
                env = dict(base_env, CUDA_VISIBLE_DEVICES=str(gpu))
                if entry["state"] == "handoff" and not alive(entry["old_fallback_pid"]):
                    command = [sys.executable, "-m", "scripts.reset_fresh_behavior_run",
                               "--items", str(shards / f"gpu{gpu}_items_private.jsonl"),
                               "--model", str(args.model), "--model-repo", "qwen3.8-27b",
                               "--model-revision", revision, "--code-commit", args.commit,
                               "--run-id", f"dev3-rechecked-gpu{gpu}", "--out", str(args.out / f"run_gpu{gpu}"),
                               "--physical-gpu", str(gpu), "--expected-items", str(manifest["gpu_items"][gpu]),
                               "--gpu-memory-utilization", "0.35", "--batch-items", "4", "--execute"]
                    worker = launch(command, env=env, log=args.out / f"worker_gpu{gpu}.log")
                    workers[gpu] = worker
                    entry.update(state="running", worker_pid=worker.pid)
                    save_status(status_file, state)
                elif entry["state"] == "handoff" and time.monotonic() - start_wait > 120:
                    entry.update(state="handoff_failed")
                    save_status(status_file, state)
                if entry["state"] == "running" and workers[gpu].poll() is not None:
                    entry.update(state="complete" if workers[gpu].returncode == 0 else "failed",
                                 exit_code=workers[gpu].returncode)
                    save_status(status_file, state)
                if entry["state"] in {"complete", "failed"} and time.monotonic() < deadline:
                    if ((gpu not in fallbacks or fallbacks[gpu].poll() is not None)
                            and time.monotonic() - fallback_last_start.get(gpu, float("-inf")) >= 60):
                        handoff = args.out / f"fallback_gpu{gpu}.handoff"
                        command = [sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu", str(gpu),
                                   "--allow-shared-compute", "--until-handoff", "--handoff-file", str(handoff)]
                        fallback = launch(command, env=env, log=args.out / f"fallback_gpu{gpu}.log")
                        fallbacks[gpu] = fallback
                        fallback_last_start[gpu] = time.monotonic()
                        entry["fallback_pid"] = fallback.pid
                        save_status(status_file, state)
            if all(state["gpus"][str(g)]["state"] not in {"handoff", "running"} for g in (0, 1)):
                if "none_latest" not in state:
                    try:
                        state["none_latest"] = collect(args.out, shards, commit=args.commit, model_revision=revision)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        state["none_latest"] = {"status": "incomplete", "error": type(exc).__name__}
                    state["stage"] = "synthetic_fallback_until_deadline"
                    save_status(status_file, state)
                if time.monotonic() >= deadline:
                    break
            time.sleep(2)
        for gpu in fallbacks:
            (args.out / f"fallback_gpu{gpu}.handoff").touch(exist_ok=True)
        for process in fallbacks.values():
            process.wait()
        state["stage"] = "partial_queue_finished"
        save_status(status_file, state)
    except Exception as exc:
        state.update(stage="failed", error=type(exc).__name__, error_detail=str(exc))
        save_status(status_file, state)
        raise


def main():
    parser = argparse.ArgumentParser()
    for name in ("accepted", "old-load", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--seconds", type=int, default=28800)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("seconds must be positive")
    run(args)


if __name__ == "__main__":
    main()

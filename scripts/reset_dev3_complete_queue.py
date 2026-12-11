#!/usr/bin/env python3
"""Detached fresh-dev3 formal queue; no synthetic load is scheduled."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts.reset_dev3_behavior_queue import alive, launch, save_status
from scripts.reset_dev3_direction_queue import aggregate_detector
from scripts.reset_dev3_retry_prepare import prepare


def command_is(pid, module):
    try:
        return module.encode() in (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return False


def handoff_previous(root, pid):
    status = json.loads((root / "result_status.json").read_bytes())
    if status.get("direction_pid") != pid or not command_is(pid, "scripts.reset_dev3_direction_queue"):
        raise RuntimeError("previous supervisor identity mismatch")
    given = status.get("given_methods")
    worker = given.get("pid") if isinstance(given, dict) and given.get("status") == "running" else None
    if worker is not None and alive(worker) and not command_is(worker, "scripts.reset_dev3_given_run"):
        raise RuntimeError("previous formal worker identity mismatch")
    os.kill(pid, signal.SIGTERM)
    if worker is not None and alive(worker):
        os.kill(worker, signal.SIGTERM)
    (root / "direction_fallback_gpu1.handoff").touch(exist_ok=True)
    fallback = status.get("gpus", {}).get("1", {}).get("fallback_pid")
    # The direction fallback is an immediate child, and is independently sessioned.
    for child in Path("/proc").iterdir():
        if not child.name.isdigit():
            continue
        try:
            stat = (child / "stat").read_text().split()
            cmd = (child / "cmdline").read_bytes().split(b"\0")
        except (OSError, IndexError):
            continue
        if int(stat[3]) in {pid, 1} and b"scripts.reset_gpu_bounded_load" in cmd and any(
                str(root / "direction_fallback_gpu1.handoff").encode() == part for part in cmd):
            fallback = int(child.name)
    for _ in range(120):
        if not alive(pid) and (worker is None or not alive(worker)) and (fallback is None or not alive(fallback)):
            return
        time.sleep(1)
    raise RuntimeError("previous queue did not hand off")


def run_pair(jobs, *, env, root, state, status):
    """Restart only failed workers, preserving their independent checkpoints."""
    processes, attempts, codes = {}, {}, {}
    for name, (gpu, command) in jobs.items():
        processes[name] = launch(command, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), log=root / f"{name}.log")
        attempts[name] = 1
    while processes:
        for name, process in list(processes.items()):
            code = process.poll()
            if code is None:
                continue
            if code == 0:
                codes[name] = code
                del processes[name]
            elif attempts[name] < 3:
                gpu, command = jobs[name]
                time.sleep(5)
                processes[name] = launch(command, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)),
                                         log=root / f"{name}.log")
                attempts[name] += 1
            else:
                codes[name] = code
                for other in processes.values():
                    if other.poll() is None:
                        os.killpg(other.pid, signal.SIGTERM)
                for other in processes.values():
                    if other.poll() is None:
                        try:
                            other.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            raise RuntimeError("failed worker partner did not stop") from None
                state["workers"] = {"exit_codes": codes, "attempts": attempts}
                save_status(status, state)
                return False
        state["workers"] = {name: {"pid": process.pid, "attempt": attempts[name]}
                            for name, process in processes.items()}
        state["workers_complete"] = codes
        save_status(status, state)
        if processes:
            time.sleep(10)
    return True


def run(args):
    os.umask(0o077)
    status = args.out / "result_status.json"
    if args.resume_event_retry:
        state = json.loads(status.read_bytes())
        if state.get("stage") != "event_retry" or not (args.out / "retry" / "manifest_private.json").is_file():
            raise ValueError("resume requires an existing event retry stage")
        state["previous_code_commit"] = state["code_commit"]
        state["code_commit"] = args.commit
        state["resumed_event_retry"] = True
    else:
        args.out.mkdir(mode=0o700)
        state = {"stage": "preparing", "code_commit": args.commit, "queue_complete": False,
                 "event_retry": "preparing", "none_latest": "pending", "given_methods": "pending",
                 "relevance": "pending", "detector": "pending", "synthetic_load": False}
    save_status(status, state)
    env = dict(os.environ, RESET_ALLOW_LOCAL_MODEL="1", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    root, retry = args.out, args.out / "retry"
    try:
        if not args.resume_event_retry:
            state["preparation"] = prepare(previous=args.previous, accepted=args.accepted, table=args.phrase_table,
                                           out=retry, commit=args.commit)
            state["stage"] = "handoff"
            save_status(status, state)
            handoff_previous(args.previous_root, args.previous_pid)
        state["stage"] = "event_retry"
        state["event_retry"] = "running"
        save_status(status, state)
        common = ["--root", str(retry), "--memory-utilization", "0.35", "--code-commit", args.commit]
        jobs = {
            "retry_qwen": (0, [sys.executable, "-m", "scripts.reset_dev3_retry_worker", "--family", "qwen",
                               "--gpu", "0", "--model", str(args.model), "--gemma-model", str(args.gemma_model),
                               "--source", str(args.source), "--ids", str(args.ids), *common]),
            "retry_gemma": (1, [sys.executable, "-m", "scripts.reset_dev3_retry_worker", "--family", "gemma",
                                "--gpu", "1", "--model", str(args.gemma_model), *common]),
        }
        if run_pair(jobs, env=env, root=root, state=state, status=status):
            source = retry
            state["event_retry"] = json.loads((retry / "summary_private.json").read_bytes())
        else:
            source = args.accepted
            state["event_retry"] = {"status": "failed_using_existing_accepted"}
        state["stage"] = "none_latest"
        save_status(status, state)
        from transformers import AutoTokenizer

        from scripts.reset_fresh_behavior_shards import create

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        shards = root / "behavior_shards"
        info = create(strict=source, out=shards, tokenizer=tokenizer, commit=args.commit)
        del tokenizer
        jobs = {}
        for gpu in (0, 1):
            jobs[f"behavior_gpu{gpu}"] = (gpu, [sys.executable, "-m", "scripts.reset_fresh_behavior_run",
                "--items", str(shards / f"gpu{gpu}_items_private.jsonl"), "--model", str(args.model),
                "--model-repo", "qwen3.8-27b", "--model-revision", args.model.name,
                "--code-commit", args.commit, "--run-id", f"dev3-complete-gpu{gpu}",
                "--out", str(root / f"run_gpu{gpu}"), "--physical-gpu", str(gpu),
                "--expected-items", str(info["gpu_items"][gpu]), "--gpu-memory-utilization", "0.35",
                "--batch-items", "4", "--execute"])
        if not run_pair(jobs, env=env, root=root, state=state, status=status):
            raise RuntimeError("none/latest workers failed")
        from scripts.reset_fresh_behavior_report import collect

        state["none_latest"] = collect(root, shards, commit=args.commit, model_revision=args.model.name)
        state["stage"] = "given_eight"
        save_status(status, state)
        jobs = {}
        for gpu in (0, 1):
            jobs[f"given_gpu{gpu}"] = (gpu, [sys.executable, "-m", "scripts.reset_dev3_given_run",
                "--items", str(shards / f"gpu{gpu}_items_private.jsonl"), "--model", str(args.model),
                "--out", str(root / f"given_gpu{gpu}"), "--gpu", str(gpu), "--code-commit", args.commit])
        if not run_pair(jobs, env=env, root=root, state=state, status=status):
            raise RuntimeError("given-position workers failed")
        state["given_methods"] = {"status": "complete"}
        state["stage"] = "dual_relevance"
        save_status(status, state)
        reports = []
        for part in (0, 1):
            given = root / f"given_gpu{part}"
            relevance = root / f"relevance_part{part}"
            count = json.loads((given / "selection_manifest_private.json").read_bytes())["changed_eligible"]
            cmd = [sys.executable, "-m", "scripts.reset_dev3_relevance_run", "prepare", "--items",
                   str(given / "eligible_items_private.jsonl"), "--source-run", str(given / "run"),
                   "--original-model", str(args.model), "--out", str(relevance), "--code-commit", args.commit,
                   "--expected-total", str(count), "--expected-changed", str(count)]
            with (root / f"relevance_prepare{part}.log").open("ab") as output:
                subprocess.run(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=output,
                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=True)
            jobs = {}
            for gpu, family, model in ((0, "qwen", args.model), (1, "gemma", args.gemma_model)):
                jobs[f"relevance_{family}_{part}"] = (gpu, [sys.executable, "-m", "scripts.reset_dev3_relevance_run",
                    "judge", "--model", str(model), "--out", str(relevance), "--family", family,
                    "--model-revision", model.name, "--code-commit", args.commit, "--physical-gpu", str(gpu),
                    "--gpu-memory-utilization", "0.35", "--batch-items", "4", "--execute"])
            if not run_pair(jobs, env=env, root=root, state=state, status=status):
                raise RuntimeError("dual relevance workers failed")
            from scripts.reset_dev3_given_report import collect as collect_given

            reports.append(collect_given(given_root=given, relevance_root=relevance, model=args.model,
                                         phrase_table=args.phrase_table))
        state["relevance"] = {"status": "complete", "shards": reports}
        state["stage"] = "hf_detector"
        save_status(status, state)
        jobs = {}
        for gpu in (0, 1):
            jobs[f"detector_gpu{gpu}"] = (gpu, [sys.executable, "-m", "scripts.reset_dev3_detector_run",
                "--items", str(source / "items_private.jsonl"), "--model", str(args.model),
                "--out", str(root / f"detector_gpu{gpu}"), "--gpu", str(gpu), "--code-commit", args.commit])
        if not run_pair(jobs, env=env, root=root, state=state, status=status):
            raise RuntimeError("detector workers failed")
        summaries = [json.loads((root / f"detector_gpu{gpu}" / "summary_private.json").read_bytes()) for gpu in (0, 1)]
        state["detector"] = {"status": "complete", "focus_counts": aggregate_detector(summaries),
                             "false_link_scope": "annotated_focus_update_only; other user turns unknown"}
        state.update(stage="complete", queue_complete=True)
    except Exception as exc:
        state.update(stage="failed", error=type(exc).__name__, error_detail=str(exc), queue_complete=False)
        raise
    finally:
        save_status(status, state)


def main():
    parser = argparse.ArgumentParser()
    for name in ("out", "previous", "accepted", "previous-root", "source", "ids", "model", "gemma-model",
                 "phrase-table"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--previous-pid", type=int, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--resume-event-retry", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

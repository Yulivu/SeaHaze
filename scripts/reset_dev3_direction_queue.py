#!/usr/bin/env python3
"""Continue checked dev3 behavior with given methods, dual relevance, and HF detection.

This queue does not implement event regeneration. It records that shortfall and
never presents synthetic GPU load as experiment progress.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from scripts.reset_dev3_behavior_queue import alive, launch, save_status


def stop_load(process, marker):
    if process is None:
        return
    marker.touch(exist_ok=True)
    try:
        process.wait(timeout=120)
    except subprocess.TimeoutExpired:
        raise RuntimeError("synthetic handoff did not complete") from None


def wait_old(pid):
    path = Path("/proc") / str(pid) / "cmdline"
    try:
        command = path.read_bytes().split(b"\0")
    except FileNotFoundError:
        return
    if b"scripts.reset_dev3_behavior_queue" not in command:
        raise RuntimeError("previous supervisor identity changed")
    os.kill(pid, signal.SIGTERM)
    for _ in range(120):
        if not alive(pid):
            return
        time.sleep(1)
    raise RuntimeError("previous supervisor did not exit")


def aggregate_detector(summaries):
    totals = {}
    for summary in summaries:
        for group, counts in summary["focus_counts"].items():
            totals.setdefault(group, Counter()).update(counts)
    return {group: dict(counts) for group, counts in totals.items()}


def run(args):
    os.umask(0o077)
    root = args.previous_root
    status = root / "result_status.json"
    state = json.loads(status.read_bytes())
    if (state.get("stage") != "synthetic_fallback_until_deadline"
            or any(state["gpus"][str(g)]["state"] != "complete" for g in (0, 1))
            or state.get("none_latest", {}).get("stage") != "fresh_behavior_report"):
        raise RuntimeError("behavior stage has not completed")
    env = dict(os.environ, RESET_ALLOW_LOCAL_MODEL="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    deadline = time.monotonic() + args.seconds
    state.update(stage="direction_takeover", direction_pid=os.getpid(),
                 direction_commit=args.code_commit, event_retry="NOT_IMPLEMENTED", queue_complete=False)
    wait_old(args.previous_pid)
    save_status(status, state)
    active = {0: [], 1: []}
    try:
        for gpu in (0, 1):
            (root / f"fallback_gpu{gpu}.handoff").touch(exist_ok=True)
        for gpu in (0, 1):
            pid = state["gpus"][str(gpu)].get("fallback_pid")
            for _ in range(120):
                if pid is None or not alive(pid):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("previous synthetic handoff did not complete")

        def worker(command, gpu, name):
            child_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
            child = launch(command, env=child_env, log=root / f"{name}.log")
            active[gpu].append(child)
            return child

        def fallback(gpu):
            marker = root / f"direction_fallback_gpu{gpu}.handoff"
            if marker.exists():
                return None
            return worker([sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu", str(gpu),
                           "--allow-shared-compute", "--until-handoff", "--handoff-file", str(marker)],
                          gpu, f"direction_fallback_gpu{gpu}")

        load1 = fallback(1)
        chosen = root / "direction_given"
        state["stage"] = "given_eight"
        save_status(status, state)
        given_code = None
        for attempt in range(3):
            if chosen.exists() and not (chosen / "selection_manifest_private.json").exists():
                chosen = root / f"direction_given_attempt{attempt + 1}"
            command = [sys.executable, "-m", "scripts.reset_dev3_given_run", "--items", str(args.items),
                       "--model", str(args.model), "--out", str(chosen), "--code-commit", args.code_commit]
            process = worker(command, 0, "direction_given_worker")
            state["given_methods"] = {"status": "running", "pid": process.pid, "attempt": attempt + 1}
            save_status(status, state)
            while True:
                try:
                    given_code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    if load1 is None or load1.poll() is not None:
                        load1 = fallback(1)
                    state["given_methods"]["checkpoints"] = len(list((chosen / "run" / "rows_private").glob("*.json")))
                    save_status(status, state)
            if given_code == 0:
                break
            time.sleep(5)
        state["given_methods"] = {"status": "complete" if given_code == 0 else "failed",
                                  "exit_code": given_code, "attempts": attempt + 1}
        save_status(status, state)

        if given_code == 0:
            state["stage"] = "dual_relevance_prepare"
            save_status(status, state)
            count = json.loads((chosen / "selection_manifest_private.json").read_bytes())["changed_eligible"]
            relevance = root / "direction_relevance"
            command = [sys.executable, "-m", "scripts.reset_dev3_relevance_run", "prepare", "--items",
                       str(chosen / "eligible_items_private.jsonl"), "--source-run", str(chosen / "run"),
                       "--original-model", str(args.model), "--out", str(relevance), "--code-commit", args.code_commit,
                       "--expected-total", str(count), "--expected-changed", str(count)]
            with (root / "direction_relevance_prepare.log").open("ab") as output:
                prep = subprocess.run(command, env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=output,
                                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if prep.returncode == 0:
                stop_load(load1, root / "direction_fallback_gpu1.handoff")
                state["stage"] = "dual_relevance"
                save_status(status, state)
                jobs = {}
                for gpu, family, model in ((0, "qwen", args.model), (1, "gemma", args.gemma_model)):
                    command = [sys.executable, "-m", "scripts.reset_dev3_relevance_run", "judge", "--model",
                               str(model), "--out", str(relevance), "--family", family, "--model-revision", model.name,
                               "--code-commit", args.code_commit, "--physical-gpu", str(gpu),
                               "--gpu-memory-utilization", "0.35", "--batch-items", "4", "--execute"]
                    jobs[family] = (worker(command, gpu, f"direction_relevance_{family}"), command, gpu)
                results = {}
                for family, (process, command, gpu) in jobs.items():
                    code = process.wait()
                    for _ in range(2):
                        if code == 0:
                            break
                        code = worker(command, gpu, f"direction_relevance_{family}").wait()
                    results[family] = code
                state["relevance"] = {"status": "complete" if all(code == 0 for code in results.values()) else "failed",
                                      "exit_codes": results}
                if state["relevance"]["status"] == "complete":
                    try:
                        from scripts.reset_dev3_given_report import collect

                        state["given_report"] = collect(given_root=chosen, relevance_root=relevance, model=args.model,
                                                        phrase_table=args.phrase_table)
                    except Exception as exc:
                        state["given_report"] = {"status": "failed", "error": type(exc).__name__}
                save_status(status, state)
            else:
                state["relevance"] = {"status": "prepare_failed", "exit_code": prep.returncode}
                save_status(status, state)

        else:
            state["relevance"] = {"status": "skipped_given_failed"}
            save_status(status, state)
        if load1 is not None:
            stop_load(load1, root / "direction_fallback_gpu1.handoff")
        state["stage"] = "hf_detector"
        save_status(status, state)
        jobs = {}
        for gpu in (0, 1):
            command = [sys.executable, "-m", "scripts.reset_dev3_detector_run", "--items", str(args.items),
                       "--model", str(args.model), "--out", str(root / f"direction_detector_gpu{gpu}"),
                       "--gpu", str(gpu), "--code-commit", args.code_commit]
            jobs[gpu] = (worker(command, gpu, f"direction_detector_gpu{gpu}"), command)
        codes = {}
        for gpu, (process, command) in jobs.items():
            code = process.wait()
            for _ in range(2):
                if code == 0:
                    break
                code = worker(command, gpu, f"direction_detector_gpu{gpu}").wait()
            codes[str(gpu)] = code
        state["detector"] = {"status": "complete" if all(code == 0 for code in codes.values()) else "failed",
                             "exit_codes": codes}
        if state["detector"]["status"] == "complete":
            summaries = [json.loads((root / f"direction_detector_gpu{gpu}" / "summary_private.json").read_bytes())
                         for gpu in (0, 1)]
            state["detector"]["focus_counts"] = aggregate_detector(summaries)
            state["detector"]["false_link_scope"] = "annotated_focus_update_only; other user turns unknown"
        state["stage"] = "formal_stages_finished"
        save_status(status, state)
        # Synthetic load is explicitly labelled and is never counted as evidence.
        loads = {}
        for gpu in (0, 1):
            marker = root / f"end_fallback_gpu{gpu}.handoff"
            if time.monotonic() < deadline:
                loads[gpu] = worker([sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu",
                                     str(gpu), "--allow-shared-compute", "--until-handoff", "--handoff-file",
                                     str(marker)], gpu, f"end_fallback_gpu{gpu}")
        state["stage"] = "synthetic_fallback_until_deadline"
        save_status(status, state)
        while time.monotonic() < deadline:
            time.sleep(min(30, max(0, deadline - time.monotonic())))
            for gpu, process in list(loads.items()):
                if process.poll() is not None and time.monotonic() < deadline:
                    marker = root / f"end_fallback_gpu{gpu}.handoff"
                    loads[gpu] = worker([sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu",
                                         str(gpu), "--allow-shared-compute", "--until-handoff", "--handoff-file",
                                         str(marker)], gpu, f"end_fallback_gpu{gpu}")
        for gpu, process in loads.items():
            stop_load(process, root / f"end_fallback_gpu{gpu}.handoff")
        state["stage"] = "direction_queue_finished"
        save_status(status, state)
    except Exception as exc:
        state.update(stage="direction_queue_failed_fallback", error=type(exc).__name__, error_detail=str(exc))
        save_status(status, state)
        emergency, started = {}, {}
        while time.monotonic() < deadline:
            for gpu in (0, 1):
                old_pid = state["gpus"][str(gpu)].get("fallback_pid")
                running = any(child.poll() is None for child in active[gpu])
                if (not running and (old_pid is None or not alive(old_pid))
                        and time.monotonic() - started.get(gpu, float("-inf")) >= 60):
                    marker = root / f"emergency_fallback_gpu{gpu}.handoff"
                    command = [sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu", str(gpu),
                               "--allow-shared-compute", "--until-handoff", "--handoff-file", str(marker)]
                    try:
                        child = launch(command, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)),
                                       log=root / f"emergency_fallback_gpu{gpu}.log")
                    except OSError:
                        pass
                    else:
                        emergency[gpu] = child
                        active[gpu].append(child)
                    started[gpu] = time.monotonic()
            time.sleep(min(30, max(0, deadline - time.monotonic())))
        for gpu, child in emergency.items():
            stop_load(child, root / f"emergency_fallback_gpu{gpu}.handoff")
        state["stage"] = "direction_queue_failed"
        save_status(status, state)


def main():
    parser = argparse.ArgumentParser()
    for name in ("previous-root", "items", "model", "gemma-model", "phrase-table"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--previous-pid", type=int, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--seconds", type=int, default=28800)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("seconds must be positive")
    run(args)


if __name__ == "__main__":
    main()

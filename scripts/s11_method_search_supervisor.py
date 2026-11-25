#!/usr/bin/env python3
"""Single-run B300/GPU1 supervisor with preflight, smoke gate, and hard stop."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EXPECTED_GPU_UUID = "GPU-95f7bed8-be93-501d-b266-59504ed186d8"
MIN_FREE_MIB = 40_960
MAX_ANON_BYTES = 200 * 1024**3
MAX_RUNTIME_SECONDS = 10 * 60 * 60
STOP_REQUESTED = False


def _request_stop(_signum, _frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def _write_status(path: Path, value: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def _nvidia_query(query: str) -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", "-i", EXPECTED_GPU_UUID, f"--query-{query}", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _preflight(args: argparse.Namespace) -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_GPU_UUID:
        raise RuntimeError("CUDA_VISIBLE_DEVICES does not match the sole authorized GPU1 UUID")
    code_root = Path(os.environ["CODE_ROOT"]).resolve()
    project_root = Path(os.environ["PROJECT_DATA"]).resolve()
    out = args.out.resolve()
    if out != project_root and project_root not in out.parents:
        raise RuntimeError("run output is outside PROJECT_DATA")
    if not out.is_dir() or not (out / "manifest.json").is_file():
        raise RuntimeError("prepared run directory or manifest is missing")
    if not Path(args.model).exists():
        raise RuntimeError("local model path is missing; offline run will not download weights")
    head = subprocess.run(
        ["git", "-C", str(code_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(code_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != args.commit or dirty:
        raise RuntimeError(f"B300 code tree must be clean at requested commit; HEAD={head}, dirty={bool(dirty)}")

    apps = _nvidia_query("compute-apps=pid,process_name,used_gpu_memory")
    if apps:
        raise RuntimeError("GPU1 has compute apps; will not share or preempt the GPU")
    gpu_rows = _nvidia_query("gpu=uuid,memory.free,memory.total,utilization.gpu")
    if len(gpu_rows) != 1:
        raise RuntimeError("GPU1 query returned an unexpected number of rows")
    gpu = next(csv.reader([gpu_rows[0]], skipinitialspace=True))
    if gpu[0] != EXPECTED_GPU_UUID or int(gpu[1]) < MIN_FREE_MIB:
        raise RuntimeError(f"GPU1 UUID/free-memory preflight failed: {gpu_rows[0]}")

    memory_stat = Path("/sys/fs/cgroup/memory.stat").read_text(encoding="utf-8")
    memory = {line.split()[0]: int(line.split()[1]) for line in memory_stat.splitlines() if len(line.split()) == 2}
    if memory.get("anon", MAX_ANON_BYTES + 1) >= MAX_ANON_BYTES:
        raise RuntimeError("container anon memory is at/over the 200 GiB safety limit")
    memory_events = Path("/sys/fs/cgroup/memory.events").read_text(encoding="utf-8")
    events = {line.split()[0]: int(line.split()[1]) for line in memory_events.splitlines() if len(line.split()) == 2}
    if events.get("oom_kill", 0) != 0:
        raise RuntimeError("cgroup reports a prior OOM kill; stop for investigation")
    disk = shutil.disk_usage(project_root)
    if disk.free < 100 * 1024**3:
        raise RuntimeError("less than 100 GiB free in project data filesystem")
    if time.time() >= args.deadline_epoch:
        raise TimeoutError("hard deadline has already passed")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("code_commit") != args.commit
        or manifest.get("taskbook_deadline_epoch") != args.deadline_epoch
        or manifest.get("method") != args.method
        or manifest.get("partition") != args.partition
    ):
        raise RuntimeError("prepared run manifest does not match commit/deadline/method/partition")
    return {
        "code_head": head,
        "code_dirty": False,
        "gpu_uuid": gpu[0],
        "gpu_free_mib": int(gpu[1]),
        "gpu_total_mib": int(gpu[2]),
        "gpu_utilization_percent": int(gpu[3]),
        "gpu_compute_apps": 0,
        "cgroup_anon_bytes": memory["anon"],
        "cgroup_file_bytes": memory.get("file"),
        "cgroup_oom_kill": events.get("oom_kill", 0),
        "project_disk_free_bytes": disk.free,
    }


def _terminate_own_child(child: subprocess.Popen, grace_seconds: int = 15) -> None:
    if child.poll() is not None:
        return
    try:
        pgid = os.getpgid(child.pid)
    except ProcessLookupError:
        child.wait(timeout=10)
        return
    if pgid != child.pid:
        raise RuntimeError("refusing to signal child: its process group does not match its Popen PID")
    os.killpg(pgid, signal.SIGTERM)
    try:
        child.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    if child.poll() is None and os.getpgid(child.pid) == child.pid:
        os.killpg(pgid, signal.SIGKILL)
        child.wait(timeout=10)


def _check_live_resources(child: subprocess.Popen, baseline_oom_kill: int) -> str | None:
    app_rows = _nvidia_query("compute-apps=pid,process_name,used_gpu_memory")
    app_pids = set()
    for row in app_rows:
        try:
            app_pids.add(int(next(csv.reader([row], skipinitialspace=True))[0]))
        except (ValueError, IndexError):
            return "GPU process list became unparsable"
    if any(pid != child.pid for pid in app_pids):
        return "a non-supervised process appeared on GPU1"
    memory_stat = Path("/sys/fs/cgroup/memory.stat").read_text(encoding="utf-8")
    memory = {line.split()[0]: int(line.split()[1]) for line in memory_stat.splitlines() if len(line.split()) == 2}
    if memory.get("anon", MAX_ANON_BYTES + 1) >= MAX_ANON_BYTES:
        return "container anon memory reached the 200 GiB safety limit"
    events = Path("/sys/fs/cgroup/memory.events").read_text(encoding="utf-8")
    values = {line.split()[0]: int(line.split()[1]) for line in events.splitlines() if len(line.split()) == 2}
    if values.get("oom_kill", 0) > baseline_oom_kill:
        return "cgroup OOM-kill counter increased"
    return None


def _run_phase(args: argparse.Namespace, phase: str, log_handle, started: float, status: dict[str, Any]) -> int:
    if time.time() >= args.deadline_epoch or time.monotonic() - started >= MAX_RUNTIME_SECONDS:
        return 124
    command = [
        sys.executable,
        str(Path(os.environ["CODE_ROOT"]) / "scripts/s11_method_search.py"),
        "--phase",
        phase,
        "--questions",
        args.questions,
        "--stage-a-summary",
        args.stage_a_summary,
        "--detector-file",
        args.detector_file,
        "--out",
        str(args.out),
        "--model",
        args.model,
        "--commit",
        args.commit,
        "--deadline-epoch",
        str(args.deadline_epoch),
        "--method",
        args.method,
        "--partition",
        args.partition,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--selfcheck-first",
        str(args.selfcheck_first),
    ]
    child = subprocess.Popen(
        command,
        cwd=os.environ["CODE_ROOT"],
        env=os.environ.copy(),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    status["active_phase"] = phase
    status["active_child_pid"] = child.pid
    status["child_pids"].append(child.pid)
    _write_status(args.out / "supervisor_status.json", status)
    baseline_oom_kill = status["preflight"]["cgroup_oom_kill"]
    while child.poll() is None:
        if STOP_REQUESTED:
            _terminate_own_child(child)
            status["active_phase"] = None
            status["active_child_pid"] = None
            status["last_stop_reason"] = "supervisor received a termination signal"
            _write_status(args.out / "supervisor_status.json", status)
            return 143
        if time.time() >= args.deadline_epoch or time.monotonic() - started >= MAX_RUNTIME_SECONDS:
            _terminate_own_child(child)
            status["active_phase"] = None
            status["active_child_pid"] = None
            status["last_stop_reason"] = "hard deadline or 10-hour runtime cap"
            _write_status(args.out / "supervisor_status.json", status)
            return 124
        try:
            reason = _check_live_resources(child, baseline_oom_kill)
        except Exception as error:
            reason = f"resource monitor failed closed: {type(error).__name__}"
        if reason:
            _terminate_own_child(child)
            status["active_phase"] = None
            status["active_child_pid"] = None
            status["last_stop_reason"] = reason
            _write_status(args.out / "supervisor_status.json", status)
            return 125
        time.sleep(5)
    status["active_phase"] = None
    status["active_child_pid"] = None
    _write_status(args.out / "supervisor_status.json", status)
    return int(child.returncode or 0)


def _reuse_development_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.development_run_dir is None:
        raise ValueError("reserve evaluation requires a passed development run directory")
    project_root = Path(os.environ["PROJECT_DATA"]).resolve()
    source = args.development_run_dir.resolve()
    if source != project_root and project_root not in source.parents:
        raise ValueError("development run directory is outside PROJECT_DATA")
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_gate = json.loads((source / "gate.json").read_text(encoding="utf-8"))
    smoke = json.loads((source / "smoke_summary.json").read_text(encoding="utf-8"))
    source_run = json.loads((source / "run_metadata.json").read_text(encoding="utf-8"))
    reserve_manifest = json.loads((args.out / "manifest.json").read_text(encoding="utf-8"))
    if (
        source_manifest.get("code_commit") != args.commit
        or source_manifest.get("method") != args.method
        or source_manifest.get("partition") != "development"
        or source_manifest.get("taskbook_deadline_epoch") != args.deadline_epoch
        or source_manifest.get("split") != reserve_manifest.get("split")
        or source_manifest.get("model_path") != reserve_manifest.get("model_path")
        or source_run.get("status") != "COMPLETE_LOCALIZATION_ONLY"
        or source_gate.get("status") != "DEVELOPMENT_LOCALIZATION_PASS"
        or source_gate.get("localization_pass") is not True
        or smoke.get("decision") != "CONTINUE"
        or smoke.get("valid_rows", 0) < 2
    ):
        raise ValueError("development method/smoke gate is not a valid prerequisite for reserve run")
    target = args.out / "smoke_summary.json"
    if target.exists():
        raise FileExistsError("refusing to overwrite reserve smoke provenance")
    _write_status(
        target,
        {
            **smoke,
            "reused_development_smoke": str(source),
            "reserve_rows_probed": 0,
        },
    )
    return {"source": str(source), "decision": smoke["decision"], "reserve_rows_probed": 0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--stage-a-summary", required=True)
    parser.add_argument("--detector-file", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--deadline-epoch", type=int, required=True)
    parser.add_argument(
        "--method",
        choices=("global_link", "bm25_pairwise", "lexical_bm25_pairwise", "lexical_bm25_pairwise_v2"),
        default="global_link",
    )
    parser.add_argument("--partition", choices=("development", "reserve"), default="development")
    parser.add_argument("--development-run-dir", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--selfcheck-first", type=int, default=5)
    args = parser.parse_args()
    if args.partition == "reserve" and args.method != "lexical_bm25_pairwise_v2":
        parser.error("reserve partition is only supported for the frozen lexical v2 method")
    if args.partition != "reserve" and args.development_run_dir is not None:
        parser.error("development-run-dir is only valid for reserve evaluation")
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    out = args.out.resolve()
    lock_path = out / ".supervisor.lock"
    with lock_path.open("x", encoding="utf-8") as lock:
        os.chmod(lock_path, 0o600)
        lock.write(f"pid={os.getpid()}\nstarted_epoch={time.time()}\n")
        lock.flush()
        os.fsync(lock.fileno())

    status_path = out / "supervisor_status.json"
    log_path = out / "supervisor.log"
    status: dict[str, Any] = {
        "status": "PREFLIGHT",
        "started_epoch": time.time(),
        "hard_deadline_epoch": args.deadline_epoch,
        "max_runtime_seconds": MAX_RUNTIME_SECONDS,
        "child_pids": [],
    }
    _write_status(status_path, status)
    try:
        status["preflight"] = _preflight(args)
        status["status"] = "PREFLIGHT_PASS"
        _write_status(status_path, status)
        started = time.monotonic()
        with log_path.open("x", encoding="utf-8") as log_handle:
            os.chmod(log_path, 0o600)
            if args.partition == "reserve":
                smoke = _reuse_development_smoke(args)
                status["smoke_source"] = smoke
            else:
                rc = _run_phase(args, "smoke", log_handle, started, status)
                if rc != 0:
                    status.update(status="STOPPED_SMOKE_FAILED", smoke_exit_code=rc)
                    _write_status(status_path, status)
                    return rc
                smoke = json.loads((out / "smoke_summary.json").read_text(encoding="utf-8"))
                if smoke.get("decision") != "CONTINUE":
                    status.update(status="STOPPED_SMOKE_GATE", smoke=smoke)
                    _write_status(status_path, status)
                    return 1
            status.update(status="SMOKE_PASS", smoke=smoke)
            _write_status(status_path, status)
            rc = _run_phase(args, "run", log_handle, started, status)
            if rc != 0:
                status.update(status="STOPPED_RUN_FAILED", run_exit_code=rc)
                _write_status(status_path, status)
                return rc
        gate = json.loads((out / "gate.json").read_text(encoding="utf-8"))
        status.update(
            status="FINISHED",
            gate=gate,
            finished_epoch=time.time(),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        _write_status(status_path, status)
        return 0
    except Exception as error:
        status.update(status="STOPPED_ERROR", error_type=type(error).__name__, error=str(error))
        _write_status(status_path, status)
        return 1
    finally:
        terminal = {
            "FINISHED",
            "STOPPED_SMOKE_GATE",
            "STOPPED_SMOKE_FAILED",
            "STOPPED_RUN_FAILED",
            "STOPPED_ERROR",
        }
        if status.get("status") not in terminal:
            _write_status(status_path, status)


if __name__ == "__main__":
    raise SystemExit(main())

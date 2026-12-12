#!/usr/bin/env python3
"""Resume incremental publishing without replacing the independent cutoff guard."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import tarfile
import time
from pathlib import Path

from scripts.reset_active_rejudge import private_create
from scripts.reset_reclaim_watch import eligible_process, publish, report_text


def pending_requests(root):
    for request in sorted(root.glob("publish_request_*.json")):
        if request.name.endswith(".result.json"):
            continue
        if not (root / (request.stem + ".result.json")).exists():
            yield request


def request_paths(root, request):
    paths = [Path(value).resolve() for value in json.loads(request.read_bytes())["paths"]]
    base = root.resolve()
    if not paths or any(path != base and base not in path.parents for path in paths):
        raise ValueError("publish request outside run root")
    return paths


def owned_active(registry):
    if not registry.exists():
        return 0
    count = 0
    for line in registry.read_text().splitlines():
        try:
            count += bool(eligible_process(json.loads(line)))
        except (ValueError, KeyError, OSError):
            continue
    return count


def resume(args, token):
    root, repo = args.root, args.root / "_git_private"
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or not repo.is_dir() or not token:
        raise ValueError("missing repo, token, or timezone-aware deadline")
    with (root / "resume_publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        private_create(root / "resume_publisher_started.json", {"pid": os.getpid(), "deadline": args.deadline})
        while dt.datetime.now(dt.timezone.utc) < deadline:
            for request in pending_requests(root):
                result = root / (request.stem + ".result.json")
                try:
                    paths = request_paths(root, request)
                    success, detail = publish(repo, token, args.branch, root, paths, request.stem)
                except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
                    success, detail = False, f"publish exception: {type(exc).__name__}"
                private_create(result, {"ok": success, "detail": detail})
            time.sleep(min(2.0, max(0, (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds())))
        registry = root / "registered_processes.jsonl"
        until = time.monotonic() + 100
        while time.monotonic() < until and (not (root / "deadline_stop.json").exists() or owned_active(registry)):
            time.sleep(1)
        survivors = owned_active(registry)
        sources = [root, *args.final_path]
        try:
            success, detail = publish(repo, token, args.branch, root, sources, "reclaim_final_data_resume")
        except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
            success, detail = False, f"publish exception: {type(exc).__name__}"
        samples = root / "gpu_samples.jsonl"
        rows = [json.loads(line) for line in samples.read_text().splitlines()] if samples.exists() else []
        continuation = root / "continuation.txt"
        todo = continuation.read_text().splitlines() if continuation.exists() else [
            "P1 位置未知、441题 v4、P2 core3/demo、P3/P4 尚须根据各阶段检查点核对后续跑；命令未就绪。"
        ]
        status = ("成功" if success else "未完全成功") + f"（{detail}；未确认退出的任务 {survivors}）"
        final = root / "MIGRATION_FINAL.md"
        fd = os.open(final, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf8") as handle:
            handle.write(report_text(rows, status, todo))
        try:
            ok, report_detail = publish(repo, token, args.branch, root, [final], "reclaim_final_report_resume")
        except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
            ok, report_detail = False, f"publish exception: {type(exc).__name__}"
        private_create(root / "resume_publisher_result.json", {"data_ok": success, "data": detail,
                       "report_ok": ok, "report": report_detail, "survivors": survivors})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--final-path", type=Path, action="append", default=[])
    parser.add_argument("--daemon", action="store_true")
    args = parser.parse_args()
    token = input().strip()
    if args.daemon:
        pid = os.fork()
        if pid:
            print(json.dumps({"pid": pid}), flush=True)
            return
        os.setsid()
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        if null > 2:
            os.close(null)
    resume(args, token)


if __name__ == "__main__":
    main()

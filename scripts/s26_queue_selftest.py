#!/usr/bin/env python3
"""Five non-GPU tests for the Supplement 26 queue runner."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "s26_queue.py"
HANG = 60


def wait_for(path: Path, timeout: float = 15) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return
        time.sleep(0.1)
    raise TimeoutError(path)


def start(root: Path, items: list[dict]) -> subprocess.Popen:
    (root / "queue.json").write_text(json.dumps(items), encoding="utf-8")
    return subprocess.Popen(
        [
            sys.executable,
            str(RUNNER),
            str(root / "queue.json"),
            str(root / "state.json"),
            str(root / "queue.lock"),
            str(root / "beat.json"),
            str(HANG),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def item(root: Path, name: str, code: str, *, ready=(), after=()) -> dict:
    return {
        "name": str(root / name),
        "cmd": [sys.executable, "-c", code, str(root)],
        "ready": [str(value) for value in ready],
        "done": str(root / f"{name}.done"),
        "dead": str(root / f"{name}.dead"),
        "after": list(after),
        "watch": [str(root / f"{name}.watch")],
    }


def finish(root: Path) -> dict:
    return json.loads((root / "beat.json").read_text(encoding="utf-8"))


def test_success_then_next(root: Path) -> None:
    code = (
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "(p/'a.watch').touch(); (p/'a.done').touch()"
    )
    code_b = (
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "(p/'b.watch').touch(); (p/'b.done').touch()"
    )
    process = start(root, [item(root, "a", code), item(root, "b", code_b)])
    assert process.wait(timeout=20) == 0
    assert (root / "a.done").exists() and (root / "b.done").exists()
    assert finish(root)["item"] == "ALL_DONE"


def test_two_failures_then_dead(root: Path) -> None:
    fail = (
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "(p/'fail.watch').touch()"
    )
    success = (
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "(p/'next.watch').touch(); (p/'next.done').touch()"
    )
    process = start(root, [item(root, "fail", fail), item(root, "next", success)])
    assert process.wait(timeout=45) == 0
    assert (root / "fail.dead").exists()
    assert (root / "next.done").exists()


def test_hang_is_killed_then_next(root: Path) -> None:
    hang = (
        "import pathlib,sys,time; p=pathlib.Path(sys.argv[1]); "
        "(p/'hang.watch').touch(); time.sleep(75)"
    )
    success = (
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "(p/'afterhang.watch').touch(); (p/'afterhang.done').touch()"
    )
    process = start(root, [item(root, "hang", hang), item(root, "afterhang", success)])
    assert process.wait(timeout=260) == 0
    assert (root / "hang.dead").exists()
    assert (root / "afterhang.done").exists()


def test_late_ready_starts(root: Path) -> None:
    code = (
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "(p/'late.watch').touch(); (p/'late.done').touch()"
    )
    ready = root / "late.ready"
    process = start(root, [item(root, "late", code, ready=[ready])])
    time.sleep(2)
    assert not (root / "late.watch").exists()
    ready.touch()
    assert process.wait(timeout=90) == 0
    assert (root / "late.done").exists()


def test_parent_restart_does_not_duplicate_child(root: Path) -> None:
    code = (
        "import pathlib,sys,time; p=pathlib.Path(sys.argv[1]); "
        "f=p/'child.started'; f.write_text(str(time.time())+'\\n', encoding='utf-8'); "
        "time.sleep(5); (p/'child.watch').touch(); (p/'child.done').touch()"
    )
    first = start(root, [item(root, "child", code)])
    wait_for(root / "child.started")
    first.kill()
    first.wait(timeout=10)
    second = start(root, [item(root, "child", code)])
    time.sleep(2)
    assert (root / "child.started").read_text(encoding="utf-8").count("\n") == 1
    assert second.wait(timeout=20) == 0
    assert (root / "child.done").exists()
    assert (root / "child.started").read_text(encoding="utf-8").count("\n") == 1


def main() -> int:
    tests = (
        test_success_then_next,
        test_two_failures_then_dead,
        test_hang_is_killed_then_next,
        test_late_ready_starts,
        test_parent_restart_does_not_duplicate_child,
    )
    for test in tests:
        with tempfile.TemporaryDirectory(prefix="s26-queue-") as directory:
            root = Path(directory)
            test(root)
            print(f"PASS {test.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

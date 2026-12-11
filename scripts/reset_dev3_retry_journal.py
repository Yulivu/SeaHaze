"""Append-only private snapshots for fresh dev3 event retries."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path


def append(directory, state):
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = (json.dumps(state, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    for sequence in range(1_000_000):
        path = directory / f"{sequence:06d}.json"
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return path
    raise RuntimeError("retry journal exhausted")


def latest(directory):
    directory = Path(directory)
    paths = sorted(directory.glob("*.json"), reverse=True)
    for path in paths:
        if not re.fullmatch(r"\d{6}\.json", path.name):
            raise ValueError("unexpected retry journal file")
        try:
            raw = path.read_bytes()
            if not raw.endswith(b"\n"):
                continue
            state = json.loads(raw)
        except (OSError, ValueError):
            continue
        if not isinstance(state, dict):
            raise ValueError("invalid retry journal state")
        return state
    raise ValueError("no complete retry journal snapshot")

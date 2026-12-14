"""Immutable, locked private checkpoints; callers own task-specific validation."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path


def encode(value):
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (serialized + "\n").encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def _directory(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError(f"private directory must not be a symlink or accessible to others: {path}")


def _read(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError(f"invalid private file: {path}")
    return json.loads(path.read_bytes())


def _publish(path, value):
    """Publish once without overwriting; fsync both contents and directory."""
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encode(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.link(name, path)  # exclusive: never replace an existing checkpoint
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(name)


class Checkpoints:
    """One locked phase with an immutable identity and per-key checksummed rows."""

    def __init__(self, root, identity, keys):
        self.root = Path(root)
        self.identity = identity
        self.keys = list(keys)
        if (not self.keys or len(set(self.keys)) != len(self.keys)
                or any(not isinstance(key, str) or not key for key in self.keys)):
            raise ValueError("checkpoint keys must be nonempty and unique")
        self.identity_digest = digest(identity)
        self.lock = None

    def __enter__(self):
        _directory(self.root)
        lock_path = self.root / "phase.lock"
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        self.lock = os.fdopen(fd, "r+")
        try:
            if stat.S_IMODE(os.fstat(fd).st_mode) & 0o077:
                raise ValueError("insecure lock file")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = {"schema": 1, "identity": self.identity, "identity_sha256": self.identity_digest,
                        "keys_sha256": digest(self.keys)}
            path = self.root / "manifest.json"
            if path.exists():
                if _read(path) != manifest:
                    raise ValueError("checkpoint identity or coverage mismatch")
            else:
                if any(entry.name != "phase.lock" for entry in self.root.iterdir()):
                    raise ValueError("checkpoint directory has no manifest but is not empty")
                _publish(path, manifest)
            _directory(self.root / "rows")
            self.load()  # detect corrupt or unexpected rows before provider initialization
            return self
        except BaseException:
            self.lock.close()
            self.lock = None
            raise

    def __exit__(self, *args):
        self.lock.close()
        self.lock = None

    def _path(self, key):
        return self.root / "rows" / (hashlib.sha256(key.encode()).hexdigest() + ".json")

    def load(self):
        if self.lock is None:
            raise RuntimeError("checkpoint lock required")
        expected = {self._path(key).name: key for key in self.keys}
        rows = {}
        for path in (self.root / "rows").iterdir():
            key = expected.get(path.name)
            if key is None:
                raise ValueError("unexpected checkpoint row")
            envelope = _read(path)
            if (not isinstance(envelope, dict) or set(envelope) != {"key", "identity_sha256", "result", "sha256"}
                    or envelope["key"] != key or envelope["identity_sha256"] != self.identity_digest
                    or envelope["sha256"] != digest(envelope["result"])):
                raise ValueError("corrupt checkpoint row")
            rows[key] = envelope["result"]
        return rows

    def save(self, key, result):
        if self.lock is None or key not in self.keys:
            raise ValueError("checkpoint lock and known key required")
        envelope = {"key": key, "identity_sha256": self.identity_digest, "result": result,
                    "sha256": digest(result)}
        _publish(self._path(key), envelope)

    def report(self):
        if self.lock is None:
            raise RuntimeError("checkpoint lock required")
        path = self.root / "report.json"
        if not os.path.lexists(path):
            return None
        envelope = _read(path)
        if (not isinstance(envelope, dict) or set(envelope) != {"identity_sha256", "result", "sha256"}
                or envelope["identity_sha256"] != self.identity_digest
                or envelope["sha256"] != digest(envelope["result"])):
            raise ValueError("corrupt checkpoint report")
        return envelope["result"]

    def save_report(self, result):
        if self.lock is None:
            raise RuntimeError("checkpoint lock required")
        old = self.report()
        if old is not None:
            if old != result:
                raise ValueError("checkpoint report conflicts with rows")
            return
        _publish(self.root / "report.json", {"identity_sha256": self.identity_digest, "result": result,
                                              "sha256": digest(result)})

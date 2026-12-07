"""File, hash, and timestamp helpers for a construction run."""

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


@contextmanager
def lock(root):
    with (root / "coordinator.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if not handle.tell():
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError(
                    "Another coordinator owns this run directory."
                ) from None
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Another coordinator owns this run directory."
                ) from None
        yield


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    with Path(p).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def text_sha(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def load(p, default=None):
    return (
        json.loads(Path(p).read_text(encoding="utf8")) if Path(p).exists() else default
    )


def rows(p):
    if Path(p).exists():
        with Path(p).open(encoding="utf8") as f:
            for s in f:
                if s.strip():
                    yield json.loads(s)


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, p)


def write_rows(p, items):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def emit(event, **kw):
    print(json.dumps({"event": event, "at": now(), **kw}), flush=True)

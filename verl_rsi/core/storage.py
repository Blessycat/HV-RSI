"""Local, atomic run state and advisory locks. Linux/macOS only."""
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def dump(path: Path, payload, mode="w"):
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if mode == "x":
        with path.open("x", encoding="utf-8") as fp:
            fp.write(text)
        return
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as fp:
        fp.write(text)
    os.replace(fp.name, path)


def append(path, payload):
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def locked(path, *, wait=False):
    with path.open("a+") as fp:
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"another process owns {path}") from None
        yield

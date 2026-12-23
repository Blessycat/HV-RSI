"""Round-boundary steering and pause/stop commands, based on the RedRSI-RL control inbox."""
import json
import time
from pathlib import Path

from .storage import append, locked


def send_control_command(run: Path, action, text=""):
    if action not in ("direct", "pause", "stop") or (action == "direct" and not text.strip()):
        raise ValueError("expected pause, stop or direct with a nonempty message")
    with locked(run / ".control.lock", wait=True):
        state = json.loads((run / "state.json").read_text())
        if state.get("simulation"):
            raise ValueError("the offline demonstration does not accept control commands")
        if state["status"] not in ("running", "paused"):
            raise ValueError("this run is not active")
        append(run / "inbox.jsonl", {"action": action, "text": text, "timestamp": time.time()})
    return {"run": str(run), "queued": action}


def read_commands(run, offset):
    with locked(run / ".control.lock", wait=True):
        path = run / "inbox.jsonl"
        lines = path.read_text().splitlines() if path.is_file() else []
        return [json.loads(line) for line in lines[offset:] if line], len(lines)

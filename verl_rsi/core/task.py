"""Optimization loop boundary. An adapter translates a framework within a task."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .memory_bank import MemoryBank


class TuningTask(Protocol):
    """The controller schedules work and compares accepted, higher-is-better scores."""

    device: str
    resources: list[int]
    metadata: dict
    settings_files: tuple[str, ...]
    label: str
    tags: list[str]

    def memory(self, run: Path) -> MemoryBank: ...
    def plan(self, client, memory, target, step, best, recent, timeout_s) -> dict: ...
    def explore(self, client, node, worktree, step, response) -> dict: ...
    def allowed(self, branch_id, changed) -> bool: ...
    def evaluate(self, run: Path, repo: Path, *, probe=False, namespace=None) -> dict: ...
    def verify(self, repo: Path, result: dict) -> None: ...
    def summary(self, baseline: dict, best: dict, repo: Path) -> dict: ...
    def refresh(self, run: Path) -> None: ...


def rejected(message: str, **context) -> dict:
    return dict(accepted=False, smoke_ok=False, parity_ok=False, primary_score=0.0,
                speedup=0.0, stderr=message[-800:], details={"error": message[-800:]}, **context)

"""Shared RL search policy and gate. Only the framework binding changes across RL stacks."""
from __future__ import annotations

from .. import planning
from ..adapters import binding, scopes
from ..core.memory_bank import MemoryBank
from ..devices import selection
from ..evaluation.gate_runner import execute_single_gate
from ..gate import read_knobs, validate_tree
from ..report import refresh_report


class RLTask:
    refresh = staticmethod(refresh_report)

    def __init__(self, cfg):
        self.cfg = cfg
        self.adapter = binding(cfg)
        self.metadata = self.adapter.metadata(cfg)
        self.device, ids = selection(cfg)
        self.resources = list(map(int, ids.split(",")))
        self.settings_files = tuple(branch.filename for branch in scopes(cfg))
        self.label = self.adapter.description(cfg)
        self.tags = [self.device, self.adapter.name, cfg["rollout_backend"],
                     self.adapter.training_backend, self.adapter.algorithm.lower()]

    def memory(self, run):
        path = run / "demo_memory.json" if self.cfg.get("simulation") else self.adapter.bank_path(run.parent, self.cfg)
        return MemoryBank(path, run, references=self.adapter.references, engines=tuple(self.adapter.rollouts))

    def plan(self, client, memory, target, step, best, recent, timeout_s):
        return planning.plan(client, memory, self.cfg, target, step, best, recent, timeout_s)

    def explore(self, client, node, worktree, step, response):
        return planning.explore(client, self.cfg, node, worktree, step, response)

    def allowed(self, branch_id, changed):
        return planning.check_scope(self.cfg, branch_id, changed)

    def evaluate(self, run, repo, *, probe=False, namespace=None):
        if namespace is None:
            return execute_single_gate(run, repo, self.cfg)
        return execute_single_gate(run, repo, self.cfg, "probe" if probe else "full",
                                   "perf", namespace.to_env_overrides(self.device) |
                                   self.adapter.worker_env(self.cfg, namespace))

    def verify(self, repo, result):
        _, files = validate_tree(repo, self.cfg, False)
        if files != result["details"]["files"]:
            raise RuntimeError("candidate changed after measurement")

    def summary(self, baseline, best, repo):
        return dict(warnings=baseline["details"].get("warnings", []),
                    baseline_tps=baseline["tokens_per_s"], best_tps=best["tokens_per_s"],
                    best_settings=read_knobs(repo, self.cfg))

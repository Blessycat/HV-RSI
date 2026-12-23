# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/core/controller.py. HV-RSI implements a veRL-specific
# controller, round checkpoints, fixed numerical gates and verified-only promotion.
"""The campaign state machine. Workers train in isolated, disposable worktrees."""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import time

from .. import planning
from ..agents.client import CodexClient, CodexConfig
from ..backends import ROLLOUTS
from ..devices import selection
from ..evaluation.gate_runner import execute_single_gate, rejected
from ..gate import read_knobs, validate_tree
from .control import read_commands
from .dag_scheduler import DAGResourceScheduler
from .memory_bank import MemoryBank
from .storage import append, dump
from .workflow_evolver import WorkflowEvolver
from .yaml_lite import load_yaml_file, save_yaml_file


def agent_config(cfg, run=None):
    return CodexConfig(mode=cfg["agent"], model=cfg["model"],
                       session_file=run / "session_history.jsonl" if run else None)


def validate_agent(cfg):
    """Resolve the planner before spending GPU time. Grid has no model client."""
    if cfg["agent"] == "grid":
        if cfg["rounds"] != 1 or cfg["model"] or cfg["allow_source_edits"]:
            raise ValueError("grid requires --rounds 1, no --model and no --allow-source-edits")
        return ""
    provider = agent_config(cfg)
    provider.validate()
    return provider.model


class RSIController:
    def __init__(self, run: Path, cfg: dict, checkpoint=None, *, client=None):
        self.root = run
        self.cfg = cfg
        self.max_steps = cfg["rounds"]
        self.target = run / "target"
        self.backend = ROLLOUTS[cfg["rollout_backend"]]
        self.device, ids = selection(cfg)
        bank = run / "demo_memory.json" if cfg.get("simulation") else self.backend.bank_path(run.parent, self.device)
        self.memory = MemoryBank(bank, run)
        self.client = client
        if cfg["agent"] != "grid" and client is None:
            self.client = CodexClient(agent_config(cfg, run))
        self.scheduler = DAGResourceScheduler(target_repo=self.target, run_dir=run,
                                              gpu_pool=list(map(int, ids.split(","))))
        self.mvcc = self.scheduler.mvcc
        history = run / "workflow_history"
        self.evolver = WorkflowEvolver(run / "workflow.yaml", history, history, self.target)
        self.workflow = load_yaml_file(run / "profile.yaml")
        self.state = dict(current_step=0, best_metrics={}, baseline_metrics={}, measured_candidates=0,
                          verified_best_commit=cfg["base"], cursor=0, directives=[], recent=[])
        if cfg.get("simulation"):
            self.state["simulation"] = True
        self.gantt = []
        if checkpoint is not None:
            self.state.update(checkpoint["state"])
            self.workflow = checkpoint["workflow"]
            self.evolver.load_state_dict(checkpoint["evolver"])
            self.gantt = checkpoint["gantt"]
            for text in self.state["directives"]:
                self.client.inject_steering(text, sticky=True)
            if self.mvcc.get_head_commit() != self.state["verified_best_commit"]:
                raise RuntimeError("target changed since the last committed round")
            if self.mvcc.compute_modified_files(self.target):
                raise RuntimeError("cannot resume a modified target")
            if self._baseline_hash() != self.state["baseline_sha256"]:
                raise RuntimeError("baseline changed since the last checkpoint")
        save_yaml_file(run / "workflow.yaml", self.workflow)

    def _baseline_hash(self):
        return hashlib.sha256((self.root / "baseline.json").read_bytes()).hexdigest()

    def _usage(self):
        return self.client.get_usage_summary() if self.client is not None else dict(call_count=0, total_tokens=0)

    def _persist(self, status, phase, *, checkpoint=False):
        self.state.update(status=status, current_phase=phase, max_steps=self.max_steps,
                          workflow_version=self.workflow["version"], updated_at=time.time(),
                          best_commit=self.state["verified_best_commit"],
                          agent=self.cfg["agent"], device=self.device, codex_usage=self._usage(), **self.backend.metadata)
        dump(self.root / "state.json", self.state)
        if checkpoint:
            dump(self.root / "checkpoint.json", dict(state=self.state, workflow=self.workflow,
                 evolver=self.evolver.state_dict(), gantt=self.gantt, config=self.cfg))
            if status == "running":
                from ..report import refresh_report
                refresh_report(self.root)

    def _commands(self):
        items, self.state["cursor"] = read_commands(self.root, self.state["cursor"])
        action = None
        for item in items:
            if item["action"] == "direct" and self.client is not None:
                self.state["directives"].append(item["text"])
                self.client.inject_steering(item["text"], sticky=True)
            elif item["action"] == "stop":
                action = "stopped"
            elif item["action"] == "pause" and action is None:
                action = "paused"
        return action

    def _check_candidate(self, repo, result):
        _, files = validate_tree(repo, self.cfg, False)
        if files != result["details"]["files"]:
            raise RuntimeError("candidate changed after measurement")

    def _execute(self, node, ns, upstream):
        step = self.state["current_step"] + 1
        worktree = Path(ns.worktree_path)
        event = dict(step=step, node_id=node.id, timestamp=time.time(), gpu_ids=ns.gpu_ids)
        append(self.root / "events.jsonl", {**event, "event": "started"})
        if any(r.get("status") == "failed" for r in upstream.values()):
            return {"status": "failed", "error": "upstream node failed", "rung_aborted": True}
        parent = next(iter(upstream.values()), {})
        out = dict(worktree_path=str(worktree), status="ok")
        if node.type == "plan":
            out.update(planning.plan(self.client, self.memory, self.cfg, self.target, step,
                                     self.state["best_metrics"], self.state["recent"], node.resources.timeout_s))
            dump(self.root / f"plan_{step:03d}.json", out)
        elif node.type == "explore":
            out.update(planning.explore(self.client, self.cfg, node, worktree, step, parent["plan_response"]))
        elif node.type in ("probe", "verify"):
            probe = node.type == "probe"
            changed = self.mvcc.compute_modified_files(worktree)
            if not probe and not parent["mvcc"]["merged_branches"]:
                result = rejected("no eligible branch to verify", short_circuited=True)
            elif probe and parent.get("abstained") and not changed:
                result = rejected("no candidate edits proposed", short_circuited=True)
            elif probe and not planning.check_scope(self.cfg, node.id, changed):
                result = rejected("out-of-scope branch edit")
            elif self._baseline_hash() != self.state["baseline_sha256"]:
                raise RuntimeError("baseline changed during the campaign")
            else:
                result = execute_single_gate(self.root, worktree, self.cfg,
                                             "probe" if probe else "full", "perf", ns.to_env_overrides(self.device))
            if result["accepted"]:
                self._check_candidate(worktree, result)
            out.update(eval=result, speedup=result.get("speedup", 0), branch_id=node.branch_id or node.id,
                       modified_files=changed, rung_aborted=not result["accepted"] and probe,
                       status="ok" if result["accepted"] else ("preempted" if probe else "rejected"))
            if result.get("short_circuited"):
                out["status"] = "skipped"
        elif node.type == "merge":
            # The probe barrier is outside every measured training window.
            from ..report import refresh_report
            refresh_report(self.root)
            candidates = []
            for proposal in upstream.values():
                if not proposal["eval"]["accepted"]:
                    continue
                self._check_candidate(Path(proposal["worktree_path"]), proposal["eval"])
                candidates.append({"branch_id": proposal["branch_id"], "score": proposal["speedup"],
                                   "modified_files": proposal["modified_files"],
                                   "worktree_path": proposal["worktree_path"]})
            merged = self.mvcc.merge_candidates(step, candidates)
            out.update(mvcc=merged, worktree_path=merged["merge_worktree"])
        elif node.type != "evolve":
            raise ValueError(f"unrecognized workflow node {node.type}")
        append(self.root / "events.jsonl", {**event, "event": out["status"], "timestamp": time.time()})
        return out

    def _record_lesson(self, step, completed, verdict):
        observations = []
        for node_id, info in completed.items():
            if "eval" not in info:
                continue
            result = info["eval"]
            details = result["details"]
            if details.get("log"):
                self.state["measured_candidates"] += 1
            knobs = ",".join(details.get("strategies", []))
            reason = details.get("failed") or ("pass" if result["accepted"] else "reject")
            if details.get("error"):
                # Keep control messages compact. Do not send arbitrary stderr to the memory service.
                reason = next((m for m in ("no change", "no candidate edits", "no eligible branch",
                                          "out-of-scope", "training exited", "Gate timed out", "invalid keys")
                               if m in details["error"]), "measurement failed")
            observations.append(f"{node_id} {knobs} {reason} {result.get('speedup', 0):.4f}x")
        summary = " | ".join(observations)
        self.state["recent"] = [*self.state["recent"][-2:], summary]
        self.memory.write_lesson(step=step, task_name=f"veRL GRPO {self.backend.label} Megatron",
                                 title=f"Round {step} {verdict} {self.backend.label} Megatron",
                                 summary=summary, outcome=verdict, speedup=completed["verify_full"]["speedup"],
                                 tags=[self.device, self.backend.name, "megatron", "grpo", verdict])

    def _round(self, step):
        self._persist("running", "search")
        schedule = self.scheduler.execute_step(step=step, workflow_dict=self.workflow,
                                               executor_fn=self._execute)
        done = schedule["completed_nodes"]
        telemetry = schedule["telemetry"]
        self.gantt.append(dict(step=step, workflow_version=self.workflow["version"],
                               telemetry=telemetry.to_dict(), nodes=schedule["gantt"]))
        dump(self.root / "dag_gantt.json", {"steps": self.gantt})
        for key, node in done.items():
            if node["status"] == "failed":
                raise RuntimeError(f"{key}: {node.get('error', 'execution failed')}")
        verify = done["verify_full"]
        result = verify["eval"]
        improved = result["accepted"] and result["primary_score"] > self.state["best_metrics"]["primary_score"]
        commit = None
        if improved:
            wt = Path(verify["worktree_path"])
            self._check_candidate(wt, result)
            commit = self.mvcc.promote_worktree_to_target(wt, f"HV-RSI round {step}: {result['speedup']:.4f}x")
            if not commit:
                raise RuntimeError("no promotable verified change")
            self.state.update(verified_best_commit=commit, best_metrics=result)
        self.workflow, diff = self.evolver.evolve(step=step, current_workflow=self.workflow,
            telemetry=telemetry, eval_metrics=result, improved=improved)
        verdict = "promoted" if improved else ("accepted" if result["accepted"] else "rejected")
        self._record_lesson(step, done, verdict)
        record = dict(step=step, timestamp=time.time(), eval_metrics=result, improved=improved,
                      accepted=result["accepted"], committed_sha=commit, telemetry=telemetry.to_dict(),
                      best_speedup=self.state["best_metrics"]["speedup"], workflow_version=self.workflow["version"],
                      workflow_mutations=diff["mutations"], codex_usage=self._usage(),
                      probes={k: v["eval"] for k, v in done.items() if k.startswith("probe_")})
        append(self.root / "steps.jsonl", record)
        self.state["current_step"] = step
        self._persist("running", "round_complete", checkpoint=True)

    def _summary(self, status):
        best = self.state["verified_best_commit"]
        patch = None
        if best != self.cfg["base"]:
            patch = self.root / "best.patch"
            patch.write_bytes(subprocess.check_output(["git", "-C", str(self.target), "diff", "--binary",
                                                        self.cfg["base"], best, "--"]))
        summary = dict(**self.backend.metadata, run=str(self.root), status=status, agent=self.cfg["agent"], device=self.device,
                       base=self.cfg["base"], verified_best=best, improved=bool(patch),
                       measured_candidates=self.state["measured_candidates"],
                       speedup=self.state["best_metrics"]["speedup"], patch=str(patch) if patch else None,
                       warnings=self.state["baseline_metrics"]["details"].get("warnings", []),
                       baseline_tps=self.state["baseline_metrics"]["tokens_per_s"],
                       best_tps=self.state["best_metrics"]["tokens_per_s"], best_settings=read_knobs(self.target, self.cfg))
        if self.cfg.get("simulation"):
            summary["simulation"] = True
        dump(self.root / "summary.json", summary)
        return summary

    def run(self, pause_after=None, max_steps=None):
        if max_steps is not None:
            self.max_steps = max_steps
        try:
            if not self.state["baseline_metrics"]:
                self._persist("running", "baseline")
                result = execute_single_gate(self.root, self.target, self.cfg)
                if not result["accepted"]:
                    raise RuntimeError(f"baseline failed: {result.get('stderr') or result['details']}")
                self.state.update(baseline_metrics=result, best_metrics=result, baseline_sha256=self._baseline_hash())
                self._persist("running", "baseline_complete", checkpoint=True)
            status = self._commands()
            while not status and self.state["current_step"] < self.max_steps:
                step = self.state["current_step"] + 1
                try:
                    self._round(step)
                finally:
                    self.mvcc.cleanup_step_worktrees(step)
                status = self._commands()
                if pause_after == step and step < self.max_steps and status is None:
                    status = "paused"
            if not status and not self.state["measured_candidates"]:
                raise RuntimeError(f"no complete candidate measurements, inspect {self.root}/steps.jsonl")
            status = status or "completed"
            summary = self._summary(status)
            self._persist(status, status, checkpoint=True)
            return summary
        except (Exception, KeyboardInterrupt) as exc:
            self.state["error"] = str(exc)[:600]
            self._persist("failed", "failed")
            raise
        finally:
            from ..report import refresh_report
            refresh_report(self.root)

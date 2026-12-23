"""Wire the real RedRSI-RL controller to the veRL gate in a private clone."""
from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .backends import ROLLOUTS, Rollout
from .gate import KNOBS, ROOT, dump, git, read_knobs

GATE = str(ROOT / "gate.sh")


def profile(args, run, policy):
    from core.yaml_lite import load_yaml_file, save_yaml_file

    workflow = load_yaml_file(args.redrsi / "workflow/default_workflow.yaml")
    backend = ROLLOUTS[args.rollout_backend]
    workflow["name"] = f"hv_rsi_verl_grpo_{backend.name}_megatron"
    workflow["evolution_policy"].update(min_fork_width=2, max_fork_width=2,
                                        plateau_expand_fork=False)
    scopes = [[name] + ([src + "**/*.py"] if args.allow_source_edits else [])
              for name, src in zip(KNOBS, backend.source_dirs, strict=True)]
    for node in workflow["nodes"]:
        kind = node["type"]
        if kind in ("explore", "probe"):
            index = int(node["id"].rsplit("_", 1)[-1])
            node["role"] = (f"{backend.label} rollout", "Megatron actor and log probabilities")[index] + " " + kind
            node["scope_globs"] = scopes[index]
        elif kind != "evolve":
            node["scope_globs"] = scopes[0] + scopes[1]
        if kind == "verify":
            node["role"] = "GRPO correctness and end-to-end throughput"
        if kind in ("verify", "probe"):
            node["resources"].update(gpus=policy.devices, affinity="full_node",
                                     timeout_s=args.timeout, mem_gb=policy.devices * 40)
    path = run / "profile.yaml"
    save_yaml_file(path, workflow)
    return str(path)


def prepare(args, policy):
    for key in ("MODEL_PATH", "TRAIN_FILE", "VAL_FILE"):
        p = Path(os.environ.get(key, ""))
        if not p.is_absolute() or not (p / "config.json" if key == "MODEL_PATH" else p).is_file():
            raise ValueError(f"set {key} to an existing absolute local path")
    repo = args.verl
    if not (args.redrsi / "core/controller.py").is_file():
        raise ValueError(f"missing RedRSI-RL at {args.redrsi}. Run git submodule update --init "
                         "or pass --redrsi /path/to/RedRSI-RL")
    if not (repo / ".git").exists() or not (repo / "verl/trainer/main_ppo.py").is_file():
        raise ValueError("expected a veRL Git checkout at --verl")
    if args.out.is_relative_to(repo) or args.out.is_relative_to(args.redrsi):
        raise ValueError("--out must be outside both input repositories")
    if git(repo, "status", "--porcelain"):
        raise ValueError("veRL tree is dirty. Commit your changes first or use a clean checkout.")
    if args.timeout < 1 or args.rounds < 1:
        raise ValueError("timeout and rounds must be positive")
    if args.command == "run" and not shutil.which(os.environ.get("CODEX_BIN", "codex")):
        raise ValueError("run requires an authenticated Codex CLI on PATH or CODEX_BIN")
    base = git(repo, "rev-parse", "HEAD").strip()
    args.out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=args.out, prefix="hv-"))
    print(f"Run directory: {run}", file=sys.stderr, flush=True)
    target = run / "target"
    git(repo, "clone", "-q", "--no-hardlinks", "--no-checkout", str(repo), str(target))
    git(target, "checkout", "-q", "--detach", base)
    git(target, "remote", "remove", "origin")
    git(target, "config", "user.email", "hv-rsi@localhost")
    git(target, "config", "user.name", "HV-rsi")
    (run / "trials").mkdir()
    backend = ROLLOUTS[args.rollout_backend]
    dump(run / "adapter.json", dict(**backend.metadata, base=base, gpus=args.gpus, policy=asdict(policy),
                                    allow_source_edits=args.allow_source_edits,
                                    workload={k: os.environ.get(k, default) for k, default in
                                              (("TRAIN_BATCH_SIZE", "8"), ("ROLLOUT_N", "4"))}))
    os.environ.update(VRSI_ROOT=str(ROOT), VRSI_PYTHON=sys.executable, VRSI_RUN_DIR=str(run),
                      RELAX_RSI_GATE_TIMEOUT_S=str(args.timeout), CUDA_VISIBLE_DEVICES=args.gpus,
                      VRSI_ROLLOUT_BACKEND=backend.name, CODEX_SANDBOX_MODE="workspace-write")
    sys.path.insert(0, str(args.redrsi))
    return run


def guidance(backend: Rollout, allow_source):
    lines = [
        "Only Explorer agents may edit. Other agents inspect and advise only.",
        f"Optimize colocated veRL GRPO ({backend.label} + Megatron). Never launch a job, change "
        "backends, workload, metrics, reward or gates. Do not git add or commit. "
        "Each Explorer creates or updates its own JSON object in the worktree root. "
        "Omitted values use defaults. Keep differing prior values if still useful.",
    ]
    for i, (name, knobs) in enumerate(KNOBS.items()):
        params = ", ".join(f"{k} default {v} range [{lo}, {hi}]"
                           for k, (_, v, lo, hi) in knobs.items())
        lines.append(f"explore_{i} may only edit {name} ({params}).")
        if allow_source:
            lines.append(f"explore_{i} may also optimize Python files under {backend.source_dirs[i]}.")
    return "\n".join(lines)


def require_baseline(result):
    if not result.get("accepted") or result.get("returncode") != 0:
        raise RuntimeError("baseline failed: " + (result.get("stderr") or str(result.get("details"))))


def launch(args, policy):
    backend = ROLLOUTS[args.rollout_backend]
    run = prepare(args, policy)
    target = run / "target"
    if args.command == "baseline":
        from evaluation.gate_runner import execute_single_gate
        result = execute_single_gate({"path": GATE, "kind": "manual_sh"}, target,
                                     target_repo=target, run_dir=run, phase="auto")
        require_baseline(result)
        return dict(**backend.metadata, run=str(run), tokens_per_s=result["tokens_per_s"],
                    per_device_tps=result["details"]["per_device_tps"])

    from core.controller import RSIController, RSIRunConfig
    from core.memory_bank import MemoryBank
    from core.metrics_schema import build_metrics_schema, save_metrics_schema
    from core.relax_autotune import RelaxServerStatus

    class ProcessOnly:
        last_status = RelaxServerStatus(False, "", "veRL process evaluation", 0.0)

        def probe(self):
            return self.last_status

        def run_five_tier_autotune(self, **kwargs):
            return dict(enabled=False, online=False, tiers=[], relax_gain=0.0, hot_swapped_kernels=0)

    class TrialMemory(MemoryBank):
        """Attach the effective knob values to the controller's round lesson."""
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.recent = []

        def write_lesson(self, *, summary, **kwargs):
            summary = " | ".join([*self.recent, summary])
            self.recent.clear()
            return super().write_lesson(summary=summary, **kwargs)

    class Controller(RSIController):
        measured_candidates = 0

        def _run_evaluator(self, *a, **kw):
            result = super()._run_evaluator(*a, **kw)
            if not self.baseline_metrics:
                require_baseline(result)
            else:
                details = result.get("details", {})
                if details.get("log"):
                    self.measured_candidates += 1
                knobs = ",".join(details.get("strategies", []))
                verdict = "pass" if result.get("accepted") else "reject"
                message = f"{result.get('rung')} {knobs} {verdict} {result.get('speedup')}x"
                if details.get("failed"):
                    message += " " + ",".join(details["failed"])
                self.memory_bank.recent.insert(0, message)
            return result

        def _make_node_executor(self, step):
            execute = super()._make_node_executor(step)

            def checked(node, ns, upstream):
                # The scheduler converts exceptions to status=failed, then proceeds.
                # Never evaluate a partial edit from a crashed agent.
                if any(res.get("status") == "failed" for res in upstream.values()):
                    return {"status": "failed", "rung_aborted": True}
                try:
                    return execute(node, ns, upstream)
                except Exception as exc:
                    failures.append(f"{node.id}: {exc}")
                    raise

            return checked

    failures = []
    task = f"Improve veRL GRPO tokens/s with {backend.label} and Megatron under fixed numerical gates"
    config = RSIRunConfig(run_id=run.name, logs_root=str(args.out), target_repo=str(target),
                          task_name=task, eval_script=GATE, gate_scripts=[GATE],
                          workflow_path=profile(args, run, policy), codex_mode="cli",
                          gpu_ids=list(map(int, args.gpus.split(","))), max_steps=args.rounds,
                          step_delay_s=0, relax_bearer_token="", codex_api_key="", codex_proxy="")
    schema = build_metrics_schema(task_type="rl")
    for item in schema["metrics"]:
        if item["key"] in ("train/loss", "reward/mean", "train/kl"):
            item["parity_tol"] = {"train/loss": policy.loss_tol, "reward/mean": policy.reward_drop,
                                  "train/kl": policy.kl_tol}[item["key"]]
    save_metrics_schema(run, schema)
    controller = Controller(config)
    controller.relax_client = ProcessOnly()
    controller.stage_plan = {"determined_by": "HV-rsi", "stages": [
        {"id": "perf", "title": "GRPO throughput", "objective": task,
         "required_subgates": ["smoke", "parity", "perf"]}]}
    bank = backend.bank_path(args.out)
    seed = args.redrsi / "memory/experience_bank.json"
    if not bank.exists() and seed.is_file():
        shutil.copyfile(seed, bank)
    controller.memory_bank = TrialMemory(json_path=bank, run_dir=run)
    controller.codex.inject_steering(guidance(backend, args.allow_source_edits), source="HV-rsi", sticky=True)
    state = controller.run()
    best = controller.verified_best_commit
    if not best or state["status"] != "completed":
        raise RuntimeError(f"run not complete, inspect {run}/state.json")
    patch = None
    if best != controller.base_commit:
        patch = str(run / "best.patch")
        with open(patch, "wb") as f:
            subprocess.run(["git", "-C", str(target), "diff", "--binary", controller.base_commit,
                            best, "--"], stdout=f, check=True)
    summary = dict(**backend.metadata, run=str(run), base=controller.base_commit, verified_best=best,
                   measured_candidates=controller.measured_candidates,
                   improved=bool(patch), speedup=controller.best_metrics["speedup"], patch=patch,
                   baseline_tps=controller.baseline_metrics["tokens_per_s"],
                   best_tps=controller.best_metrics["tokens_per_s"])
    if git(target, "rev-parse", "HEAD").strip() == best:
        summary["best_settings"] = read_knobs(target)
    dump(run / "summary.json", summary)
    if failures:
        raise RuntimeError("DAG error: " + failures[0])
    if not controller.measured_candidates:
        raise RuntimeError(f"no candidate produced complete metrics, inspect {run}/trials and steps.jsonl")
    return summary

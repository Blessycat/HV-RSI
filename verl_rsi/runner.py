"""Prepare isolated veRL campaigns. No upstream checkout or runtime import is needed."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

from .backends import ROLLOUTS
from .devices import npu_version, validate_npus
from .core.controller import RSIController, validate_agent
from .core.metrics_schema import build_metrics_schema, save_metrics_schema
from .core.storage import dump, locked
from .core.yaml_lite import load_yaml_file, save_yaml_file
from .evaluation.gate_runner import execute_single_gate
from .gate import KNOBS, NPU_OPTIONS, git, knob_definitions, npu_options

RESOURCES = Path(__file__).resolve().parent / "resources"


def profile(cfg, run):
    workflow = load_yaml_file(RESOURCES / "workflow.yaml")
    backend = ROLLOUTS[cfg["rollout_backend"]]
    workflow["name"] = f"hv_rsi_verl_grpo_{backend.name}_megatron"
    workflow["evolution_policy"].update(
        bubble_prune_threshold_s=150.0, min_fork_width=1 if cfg["adaptive"] else 2, plateau_expand_fork=cfg["adaptive"],
        enable_self_evolution=cfg["evolve"])
    if npu_options(cfg) and cfg["agent"] == "grid":
        # A focused rollout experiment. Keep merge and an independent full verification.
        workflow["evolution_policy"].update(min_fork_width=1, max_fork_width=1,
                                            enable_self_evolution=False, plateau_expand_fork=False)
        workflow["nodes"] = [n for n in workflow["nodes"] if n["id"] not in ("explore_1", "probe_1")]
        for node in workflow["nodes"]:
            if node["type"] == "merge":
                node["depends_on"] = ["probe_0"]
    scopes = [[name] + [src + "**/*.py" for src in dirs if cfg["allow_source_edits"]]
              for name, dirs in zip(KNOBS, backend.branch_dirs(cfg.get("device", "cuda")), strict=True)]
    for node in workflow["nodes"]:
        kind = node["type"]
        if kind in ("explore", "probe"):
            index = int(node["id"].rsplit("_", 1)[-1])
            node["role"] = (f"{backend.label} rollout", "Megatron actor and log probabilities")[index] + " " + kind
            node["scope_globs"] = scopes[index]
        elif kind != "evolve":
            node["scope_globs"] = scopes[0] + scopes[1]
        if kind in ("plan", "explore"):
            node["resources"]["timeout_s"] = 300 if kind == "plan" else 600
        if kind in ("verify", "probe"):
            node["resources"].update(gpus=cfg["policy"]["devices"], affinity="full_node",
                                     timeout_s=cfg["timeout"], mem_gb=cfg["policy"]["devices"] * 40)
    save_yaml_file(run / "profile.yaml", workflow)


def check_inputs(paths):
    for key, value in paths.items():
        p = Path(value)
        if not p.is_absolute() or not (p / "config.json" if key == "MODEL_PATH" else p).is_file():
            raise ValueError(f"set {key} to an existing absolute local path")


def prepare(args, policy, *, simulation=False):
    inputs = {k: os.environ.get(k, "") for k in ("MODEL_PATH", "TRAIN_FILE", "VAL_FILE")}
    check_inputs(inputs)
    repo = args.verl
    if not (repo / ".git").exists() or not (repo / "verl/trainer/main_ppo.py").is_file():
        raise ValueError("expected a veRL Git checkout at --verl")
    if (repo / ".hv-rsi-simulation").exists() != simulation:
        raise ValueError("Quick Start fixtures can only run inside the offline simulation")
    if args.out.is_relative_to(repo):
        raise ValueError("--out must be outside the veRL checkout")
    if git(repo, "status", "--porcelain"):
        raise ValueError("veRL tree is dirty. Commit your changes first or use a clean checkout.")
    if args.timeout < 1 or args.rounds < 1:
        raise ValueError("timeout and rounds must be positive")
    probe_steps = args.probe_steps if args.probe_steps is not None else policy.steps
    if not policy.warmup < probe_steps <= policy.steps:
        raise ValueError("need warmup < probe-steps <= steps")
    if not math.isfinite(args.probe_min_speedup) or args.probe_min_speedup < 0:
        raise ValueError("probe-min-speedup must be finite and nonnegative")
    if args.agent != "cli" and args.allow_source_edits:
        raise ValueError("source edits require the CLI agent. HTTP agents can tune settings.")
    for script in args.check:
        if not script.is_file() or script.suffix not in (".sh", ".py"):
            raise ValueError("each --check must be a trusted .sh or .py file")
    batch = int(os.getenv("TRAIN_BATCH_SIZE", "8"))
    n = int(os.getenv("ROLLOUT_N", "4"))
    if batch < 1 or n < 2 or (batch * n) % policy.devices:
        raise ValueError("need a positive batch, ROLLOUT_N >= 2 and answers divisible by device count")
    base = git(repo, "rev-parse", "HEAD").strip()
    backend = ROLLOUTS[args.rollout_backend]
    devices = dict(device="cuda", gpus=args.gpus)
    if args.npus is not None:
        validate_npus(args.npus)
        devices = dict(device="npu", npus=args.npus, verl_version=npu_version(repo))
    cfg = dict(format_version=2, **backend.metadata, **devices, base=base, policy=asdict(policy), inputs=inputs,
               workload=dict(TRAIN_BATCH_SIZE=str(batch), ROLLOUT_N=str(n)),
               timeout=args.timeout, probe_steps=probe_steps, probe_min_speedup=args.probe_min_speedup,
               rounds=args.rounds, goal=args.goal, adaptive=args.adaptive, evolve=not args.fixed_workflow,
               agent=args.agent, model=args.model, allow_source_edits=args.allow_source_edits, checks={})
    if devices["device"] == "npu":
        cfg["trial_cache"] = True
    if getattr(args, "paired_sampling", False):
        if (cfg.get("device"), cfg["rollout_backend"], cfg.get("verl_version")) != ("npu", "sglang", "0.10.0"):
            raise ValueError("Paired sampling requires Ascend, SGLang and veRL v0.10.0")
        cfg["paired_sampling"] = True
    if getattr(args, "profile_base", None):
        from .report import profile_summary
        if devices["device"] != "npu":
            raise ValueError("torch_npu evidence needs an NPU campaign")
        cfg["profile_base"] = profile_summary(args.profile_base)
    cfg.update({k: True for k in NPU_OPTIONS if getattr(args, k, False)})
    if npu_options(cfg):
        knob_definitions(cfg)  # validate backend and version before launching any jobs
        if args.agent == "grid":
            cfg.update(adaptive=False, evolve=False)
    if simulation:
        cfg.update(simulation=True, agent="demo", model="offline-rules")
    elif args.command == "run":
        cfg["model"] = validate_agent(cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=args.out, prefix="demo-" if simulation else "hv-"))
    print(f"Run directory: {run}", file=sys.stderr, flush=True)
    target = run / "target"
    git(repo, "clone", "-q", "--no-hardlinks", "--no-checkout", str(repo), str(target))
    git(target, "checkout", "-q", "--detach", base)
    git(target, "remote", "remove", "origin")
    git(target, "config", "user.email", "hv-rsi@localhost")
    git(target, "config", "user.name", "HV-rsi")
    (run / "trials").mkdir()
    (run / "checks").mkdir()
    for i, script in enumerate(args.check):
        name = f"{i:02d}_{script.name}"
        shutil.copyfile(script, run / "checks" / name)
        cfg["checks"][name] = hashlib.sha256((run / "checks" / name).read_bytes()).hexdigest()
    dump(run / "adapter.json", cfg)
    schema = build_metrics_schema(task_type="rl")
    tolerances = {"train/loss": policy.loss_tol, "reward/mean": policy.reward_drop, "train/kl": policy.kl_tol}
    for item in schema["metrics"]:
        if item["key"] in tolerances:
            item["parity_tol"] = tolerances[item["key"]]
    save_metrics_schema(run, schema)
    profile(cfg, run)
    return run, cfg


def launch(args, policy):
    run, cfg = prepare(args, policy)
    with locked(run / ".run.lock"):
        if args.command == "baseline":
            result = execute_single_gate(run, run / "target", cfg)
            dump(run / "state.json", dict(status="completed" if result["accepted"] else "failed",
                                          baseline_metrics=result))
            from .report import refresh_report
            refresh_report(run)
            if not result["accepted"]:
                raise RuntimeError("baseline failed: " + (result.get("stderr") or str(result["details"])))
            return dict(**ROLLOUTS[cfg["rollout_backend"]].metadata, run=str(run), device=cfg["device"],
                        tokens_per_s=result["tokens_per_s"], per_device_tps=result["details"]["per_device_tps"],
                        step_time_s=result["step_time_s"], warnings=result["details"]["warnings"],
                        phase_seconds=result["details"]["phase_seconds"])
        return RSIController(run, cfg).run(args.pause_after)


def resume(run, rounds=None):
    """Resume at a durable round boundary without re-running the original baseline."""
    with locked(run / ".run.lock"):
        checkpoint = json.loads((run / "checkpoint.json").read_text())
        cfg = json.loads((run / "adapter.json").read_text())
        if cfg.get("simulation"):
            raise ValueError("Quick Start is a fixed offline exercise. Run quickstart again to replay it.")
        if cfg["agent"] == "grid":
            raise ValueError("grid has one fixed round and cannot resume. Start a new run.")
        if cfg != checkpoint.get("config") or cfg.get("format_version") != 2:
            raise ValueError("experiment configuration differs from checkpoint")
        check_inputs(cfg["inputs"])
        if cfg.get("device") == "npu":
            validate_npus(cfg["npus"])
        validate_agent(cfg)
        budget = rounds if rounds is not None else checkpoint["state"]["max_steps"]
        if budget <= checkpoint["state"]["current_step"]:
            raise ValueError("use --rounds to set a larger total round budget")
        # Leave the original adapter.json immutable. A resumed budget belongs to the checkpoint.
        return RSIController(run, cfg, checkpoint).run(max_steps=budget)

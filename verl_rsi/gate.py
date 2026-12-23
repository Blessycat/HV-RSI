"""HV-RSI veRL gate. Keep training output separate from the gate protocol."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from dataclasses import replace

from .backends import ROLLOUTS
from .core.storage import dump
from .devices import npu_version, selection, visibility
from .diagnostics import workload_profile
from .score import Policy, compare, measure, summarize

ROOT = Path(__file__).resolve().parents[1]
# filename -> knob -> (environment key, default, inclusive minimum, maximum)
KNOBS = {
    "verl_rsi_rollout.json": {
        "gpu_memory_utilization": ("VRSI_MEMORY", 0.5, 0.1, 0.9),
        "max_num_seqs": ("VRSI_MAX_SEQS", 256, 1, 1024),
    },
    "verl_rsi_actor.json": {
        "ppo_max_token_len_per_gpu": ("VRSI_ACTOR_TOKENS", 16384, 1024, 65536),
        "log_prob_max_token_len_per_gpu": ("VRSI_LOGPROB_TOKENS", 16384, 1024, 65536),
    },
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


# Each execution option requires explicit permission from the campaign owner.
NPU_OPTIONS = {
    "npu_graph": ("sglang_npu_graph", "VRSI_NPU_GRAPH", "capture decode graphs, keep prefill eager"),
    "npu_resident": ("sglang_resident", "VRSI_NPU_RESIDENT", "retain rollout buffers between updates, requires HBM headroom"),
    "npu_fast_poll": ("fast_poll", "VRSI_NPU_FAST_POLL", "poll ready trajectories every 200 ms instead of 2 s"),
}


def npu_options(cfg):
    return {key: (env, hint) for flag, (key, env, hint) in NPU_OPTIONS.items() if cfg.get(flag) is True}


def knob_definitions(cfg=None):
    options = npu_options(cfg or {})
    if not options:
        return KNOBS
    if (cfg.get("device"), cfg.get("rollout_backend"), cfg.get("verl_version")) != ("npu", "sglang", "0.10.0"):
        raise ValueError("NPU rollout probes require Ascend, SGLang and veRL v0.10.0")
    rollout = "verl_rsi_rollout.json"
    knobs = {key: (env, 0, 0, 1) for key, (env, _) in options.items()}
    return {**KNOBS, rollout: {**KNOBS[rollout], **knobs}}


def read_knobs(repo: Path, cfg=None) -> dict:
    env = {}
    for name, allowed in knob_definitions(cfg).items():
        path = repo / name
        if path.is_symlink():
            raise ValueError("symlink rejected: " + name)
        values = json.loads(path.read_text()) if path.exists() else {}
        if not isinstance(values, dict) or set(values) - allowed.keys():
            raise ValueError(f"invalid keys in {name}, allowed: {list(allowed)}")
        for key, (var, default, low, high) in allowed.items():
            value = values.get(key, default)
            if type(value) is not type(default) or not low <= value <= high:
                raise ValueError(f"{key} must be {type(default).__name__} in [{low}, {high}]")
            env[var] = str(value)
    return env


def validate_tree(repo: Path, cfg: dict, baseline: bool):
    if not (repo / ".git").exists() or not (repo / "verl/__init__.py").is_file():
        raise ValueError("not a veRL worktree")
    base = cfg["base"]
    rollout_dirs, training_dirs = ROLLOUTS[cfg["rollout_backend"]].branch_dirs(cfg.get("device", "cuda"))
    source_dirs = rollout_dirs + training_dirs
    # Include ignored files so a shadow module cannot slip past the change check.
    extras = git(repo, "ls-files", "--others", "-z")
    diff = git(repo, "diff", "--no-renames", "--name-only", "-z", base, "--")
    files = set((diff + extras).split("\0")) - {""}
    if baseline:
        if files or git(repo, "rev-parse", "HEAD").strip() != base:
            raise ValueError("baseline must use the clean initial commit")
    elif not extras and not git(repo, "diff", "--name-only", "HEAD", "--"):
        raise ValueError("no candidate edits to evaluate")
    digests = {}
    for name in files:
        path = repo / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"missing or linked candidate file: {name}")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in KNOBS:
            continue
        if cfg["allow_source_edits"] and name.startswith(source_dirs) and name.endswith(".py"):
            continue
        raise ValueError(f"out-of-scope edit: {name}")
    return read_knobs(repo, cfg), digests


def evaluate(repo, rung, phase):
    run = Path(os.environ["VRSI_RUN_DIR"]).resolve()
    target = run / "target"
    if (target != Path(os.environ["HV_RSI_TARGET"]).resolve() or
            rung not in ("full", "probe")):
        raise ValueError("wrong gate invocation")
    cfg = json.loads((run / "adapter.json").read_text())
    if (repo / ".hv-rsi-simulation").exists() != cfg.get("simulation", False):
        raise ValueError("Quick Start fixtures cannot be used for real experiments")
    backend = ROLLOUTS[os.environ["VRSI_ROLLOUT_BACKEND"]]
    if any(cfg.get(k) != v for k, v in backend.metadata.items()):
        raise ValueError("backend differs from campaign configuration")
    policy = Policy(**cfg["policy"])
    device, ids = selection(cfg)
    if os.getenv("VRSI_DEVICE", "cuda") != device or os.getenv(visibility(device)) != ids:
        raise ValueError("candidate device set differs from baseline")
    if device == "npu" and npu_version(repo) != cfg["verl_version"]:
        raise ValueError("Ascend veRL version changed during training")
    metadata = dict(**backend.metadata, device=device, device_ids=ids)
    ref = run / "baseline.json"
    initial = repo == target and rung == "full" and phase == "auto" and not ref.exists()
    if not initial and (not ref.is_file() or not repo.is_relative_to(run / "worktrees")):
        raise ValueError("a candidate needs the original baseline and an isolated worktree")
    reference = None if initial else json.loads(ref.read_text())
    if reference is not None and any(reference.get(k) != v for k, v in backend.metadata.items()):
        raise ValueError("candidate and baseline must use the same rollout and training engines")
    if reference is not None and (reference.get("device", "cuda") != device or reference.get("device_ids", ids) != ids):
        raise ValueError("baseline belongs to a different device selection")
    sampling_reference = reference
    if rung == "probe":
        policy = replace(policy, steps=cfg["probe_steps"])
        reference = summarize(reference["rows"][:policy.steps], policy)
    prefix = "baseline" if initial else rung
    knobs, files = validate_tree(repo, cfg, initial)
    if not initial:
        if git(repo, "rev-parse", "HEAD") != git(target, "rev-parse", "HEAD"):
            raise ValueError("candidate must not commit changes")
        if not cfg["allow_source_edits"] and knobs == read_knobs(target, cfg):
            raise ValueError("no change to effective settings")
    trial = Path(tempfile.mkdtemp(dir=run / "trials", prefix=prefix + "-"))
    dump(trial / "settings.json", dict(**metadata, worktree=str(repo), rung=rung, knobs=knobs, files=files))
    env = dict(os.environ)
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "ANTHROPIC_API_KEY",
                "GITHUB_TOKEN", "GH_TOKEN", "HV_RSI_MEMORY_SKILL_TOKEN"):
        env.pop(key, None)
    env.update(cfg["inputs"])
    env.update(cfg["workload"])
    for key in ("VRSI_PROFILE_START", "VRSI_PROFILE_END"):
        env.pop(key, None)
    for _, var, _ in NPU_OPTIONS.values():
        env.pop(var, None)
    # Give the initial baseline and every challenger the same starting condition.
    if cfg.get("trial_cache"):
        env["TRITON_CACHE_DIR"] = str(trial / "triton_cache")
    env["VRSI_PAIRED_SAMPLING"] = "1" if cfg.get("paired_sampling") else "0"
    import_paths = [str(repo)]
    if cfg.get("paired_sampling"):
        from .sglang_plugin import prepare_trial
        import_paths.extend([str(ROOT), prepare_trial(trial, env, "sampling")])
    if env.get("VRSI_TRAIN_PYTHONPATH"):
        import_paths.append(env["VRSI_TRAIN_PYTHONPATH"])
    env.update(knobs, VRSI_ROLLOUT_BACKEND=backend.name,
               VERL_RSI_OUTPUT_DIR=str(trial), PYTHONPATH=os.pathsep.join(import_paths),
               PYTHONDONTWRITEBYTECODE="1", GPUS_PER_NODE=str(policy.devices),
               TOTAL_STEPS=str(policy.steps))
    log = trial / "train.log"
    with log.open("wb") as f:
        proc = subprocess.run(["bash", str(Path(__file__).parent / "resources/grpo_megatron.sh")],
                              cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"training exited {proc.returncode}, see {log}")
    if validate_tree(repo, cfg, initial) != (knobs, files):
        raise ValueError("candidate changed during training")
    stats = measure(log, policy)
    if cfg.get("paired_sampling"):
        from .seed_plugin import verify_trial
        answers = int(env["TRAIN_BATCH_SIZE"]) * int(env["ROLLOUT_N"])
        stats["sampling_digests"] = verify_trial(trial, policy.steps, answers, sampling_reference)
    stats.update(metadata)
    if cfg.get("simulation"):
        stats["simulation"] = True
    if initial:
        dump(ref, stats, "x")
        reference = stats
    result = compare(reference, stats, policy)
    if cfg.get("simulation"):
        result["simulation"] = True
    if rung == "probe" and result["accepted"] and result["speedup"] < cfg["probe_min_speedup"]:
        result.update(accepted=False, primary_score=0.0)
        result["details"]["failed"].append("probe_min_speedup")
    result["details"].update(metadata)
    result["details"]["reference_tps"] = reference["tokens_per_s"]
    result["details"]["profile"] = workload_profile(stats, cfg["workload"], policy, knobs)
    result["details"]["log"] = str(log)
    result["details"]["files"] = files
    result["details"]["strategies"] = [k.removeprefix("VRSI_") + "=" + v for k, v in knobs.items()]
    dump(trial / "result.json", {"metrics": result, "stats": stats})
    for i, row in enumerate(stats["rows"], 1):
        print("GATE_CURVE", json.dumps({"step": i, "train/loss": row["loss"],
                                         "reward/mean": row["reward"], "train/kl": row["kl"]}))
    return result


def main():
    try:
        repo, rung, phase = sys.argv[1:]
        result = evaluate(Path(repo).resolve(), rung, phase)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        result = dict(smoke_ok=False, parity_ok=False, accepted=False, primary_score=0,
                      speedup=0, details={"error": str(exc)})
    print("GATE_METRIC", json.dumps(result, allow_nan=False))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())

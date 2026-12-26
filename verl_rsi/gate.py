"""Shared RL measurement and quality gate. Keep training output separate from the gate protocol."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from dataclasses import replace

from .adapters import DEFAULT, Trial, binding, resolve, scopes
from .core.storage import dump
from .devices import selection, visibility
from .score import Policy, compare, measure, summarize

ROOT = Path(__file__).resolve().parents[1]


def __getattr__(name):
    """Preserve old imports without loading the original adapter for every campaign."""
    if name in {"KNOBS", "NPU_OPTIONS", "knob_definitions", "npu_options"}:
        from .adapters import verl
        return getattr(verl, name)
    raise AttributeError(name)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def read_knobs(repo: Path, cfg=None) -> dict:
    env = {}
    for branch in scopes(cfg or {"rollout_backend": next(iter(resolve(DEFAULT).rollouts))}):
        name, allowed = branch.filename, branch.knobs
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
    if not (repo / ".git").exists():
        raise ValueError("not an isolated Git worktree")
    binding(cfg).validate_repo(repo, cfg)
    base = cfg["base"]
    branches = scopes(cfg)
    settings = {branch.filename for branch in branches}
    source_dirs = tuple(d for branch in branches for d in branch.source_dirs)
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
        if name in settings:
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
    adapter = binding(cfg)
    identity = adapter.metadata(cfg)
    if any(cfg.get(k) != v for k, v in identity.items()):
        raise ValueError("backend differs from campaign configuration")
    if os.environ.get("HV_RSI_ADAPTER", adapter.name) != adapter.name:
        raise ValueError("adapter differs from campaign configuration")
    expected = os.environ.get("HV_RSI_ROLLOUT", os.environ.get("VRSI_ROLLOUT_BACKEND"))
    if expected is not None and expected != cfg["rollout_backend"]:
        raise ValueError("backend differs from campaign configuration")
    policy = Policy(**cfg["policy"])
    device, ids = selection(cfg)
    if os.getenv("VRSI_DEVICE", "cuda") != device or os.getenv(visibility(device)) != ids:
        raise ValueError("candidate device set differs from baseline")
    metadata = dict(**identity, device=device, device_ids=ids)
    ref = run / "baseline.json"
    initial = repo == target and rung == "full" and phase == "auto" and not ref.exists()
    if not initial and (not ref.is_file() or not repo.is_relative_to(run / "worktrees")):
        raise ValueError("a candidate needs the original baseline and an isolated worktree")
    reference = None if initial else json.loads(ref.read_text())
    if reference is not None and any(reference.get(k) != v for k, v in identity.items()):
        raise ValueError("candidate and baseline must use the same adapter, version and engines")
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
    if cfg.get("trial_cache"):
        env["TRITON_CACHE_DIR"] = str(trial / "triton_cache")
    env.update(knobs, PYTHONDONTWRITEBYTECODE="1")
    context = Trial(repo, trial, cfg, policy, env, knobs)
    command = adapter.command(context)
    if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
        raise ValueError("expected an explicit training argument list")
    log = trial / "train.log"
    with log.open("wb") as f:
        proc = subprocess.run(command, cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"training exited {proc.returncode}, see {log}")
    if validate_tree(repo, cfg, initial) != (knobs, files):
        raise ValueError("candidate changed during training")
    stats = measure(log, policy, parser=adapter.parse)
    digests = adapter.verify_sampling(context, sampling_reference)
    if digests is not None:
        stats["sampling_digests"] = digests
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
    result["details"]["profile"] = adapter.diagnostics(stats, cfg, policy, knobs)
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

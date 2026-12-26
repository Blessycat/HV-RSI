"""HV-RSI command line."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from .core.control import send_control_command
from .observability import export_run, serve, status
from .adapters import DEFAULT, installed, resolve
from .runner import launch, resume, select
from . import recipe
from .score import Policy, compare, measure


def parser():
    cli = argparse.ArgumentParser(prog="hv-rsi", description="PostTrain-RSI optimization with pluggable RL adapters")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("adapters", help="list installed RL adapters without launching training")
    demo = commands.add_parser("quickstart", help="run a three-round offline simulation without GPUs or API keys")
    demo.add_argument("--out", type=Path, default=Path("runs/quickstart"))
    demo.add_argument("--rollout-backend")
    demo.add_argument("--json", action="store_true", help="print machine-readable results")
    init = commands.add_parser("init", help="write a veRL job recipe without replacing an existing file")
    init.add_argument("path", type=Path, nargs="?", default=Path("hv-rsi.yaml"))
    init.add_argument("--npus", help="write an Ascend recipe for these logical device IDs")
    up = commands.add_parser("up", help="launch an RL adapter from a YAML recipe")
    up.add_argument("path", type=Path)
    up.add_argument("--baseline-only", action="store_true")
    up.add_argument("--check-only", action="store_true", help="check prerequisites locally without starting training")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--steps", type=int, default=5, help="training steps including warmup")
    common.add_argument("--warmup", type=int, default=1)
    for flag in ("loss_tol", "kl_tol", "reward_drop", "token_drift"):
        common.add_argument("--" + flag.replace("_", "-"), type=float, default=getattr(Policy, flag))
    logs = commands.add_parser("compare", parents=[common], help="compare two RL logs offline")
    common_adapter = dict(default=DEFAULT, help="packaged RL adapter name (default: %(default)s)")
    logs.add_argument("--adapter", **common_adapter)
    logs.add_argument("--reference", type=Path, required=True)
    logs.add_argument("--candidate", type=Path, required=True)
    logs.add_argument("--devices", type=int, required=True)
    for cmd, msg in (("baseline", "measure the original checkout without an agent"),
                     ("run", "start a new optimization campaign")):
        job = commands.add_parser(cmd, parents=[common], help=msg)
        job.add_argument("--adapter", **common_adapter)
        job.add_argument("--adapter-config", type=Path, help="typed settings file for adapters that declare support")
        job.add_argument("--rollout-backend", help="inference engine supported by the selected adapter")
        target = job.add_mutually_exclusive_group(required=True)
        target.add_argument("--repo", type=Path, help="framework checkout")
        target.add_argument("--verl", type=Path, help="legacy veRL checkout path")
        cards = job.add_mutually_exclusive_group(required=True)
        cards.add_argument("--npus", help="Ascend logical IDs starting at 0, e.g. 0,1")
        cards.add_argument("--gpus", help="ordered CUDA IDs, e.g. 0,1")
        job.add_argument("--paired-sampling", action="store_true",
                         help="match per-request random streams for both arms using SGLang on Ascend veRL v0.10.0")
        job.add_argument("--check-only", action="store_true", help="check local prerequisites without launching training")
        job.add_argument("--out", type=Path, default=Path("runs"))
        job.add_argument("--timeout", type=int, default=3600, help="seconds per training or check process")
        job.add_argument("--check", type=Path, action="append", default=[], help="trusted extra acceptance check")
        if cmd == "baseline":
            job.set_defaults(rounds=1, agent="cli", goal="", allow_source_edits=False, probe_steps=None,
                             probe_min_speedup=0.0, model="", adaptive=False, fixed_workflow=True)
            continue
        job.add_argument("--profile-base", type=Path,
                         help="feed an independent torch_npu summary to the planner, never to scoring")
        job.add_argument("--npu-graph", action="store_true",
                         help="allow SGLang NPU decode graphs (veRL v0.10.0). Grid tests all selected NPU options together")
        job.add_argument("--npu-resident", action="store_true",
                         help="allow retaining the SGLang rollout allocation during training, needs spare NPU memory")
        job.add_argument("--npu-fast-poll", action="store_true",
                         help="allow more frequent veRL v1 sampler polling (200 ms) on Ascend SGLang")
        job.add_argument("--rounds", type=int, default=1)
        job.add_argument("--pause-after", type=int, help="pause at the end of this round")
        job.add_argument("--probe-steps", type=int, help="screening steps, default same as --steps")
        job.add_argument("--probe-min-speedup", type=float, default=0.0,
                         help="minimum ratio to the matching baseline prefix for a branch to reach merge")
        job.add_argument("--agent", choices=("cli", "openai", "anthropic", "grid"), default="cli",
                         help="grid tests two fixed settings in one round of real training without an LLM")
        job.add_argument("--model", default="", help="model used by the planning and exploration agents")
        job.add_argument("--goal", default="Improve end-to-end training throughput while preserving numerical parity.")
        job.add_argument("--allow-source-edits", action="store_true", help="also execute CLI agent worker edits")
        modes = job.add_mutually_exclusive_group()
        modes.add_argument("--adaptive", action="store_true", help="allow one or two exploration branches")
        modes.add_argument("--fixed-workflow", action="store_true", help="disable workflow mutations")
    for name, desc in (("status", "inspect a campaign"), ("pause", "pause after the current round"),
                       ("direct", "give the planner a persistent instruction"), ("stop", "stop after the current round"),
                       ("resume", "continue from a checkpoint"), ("export", "write a standalone .html report or filtered .zip archive")):
        sub = commands.add_parser(name, help=desc)
        sub.add_argument("run", type=Path)
        if name == "direct":
            sub.add_argument("text")
        if name == "resume":
            sub.add_argument("--rounds", type=int, help="new total round budget, including completed rounds")
        if name == "export":
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--include-run", type=Path, action="append", default=[],
                             help="include another campaign in the HTML selector (repeatable)")
            sub.add_argument("--profile-base", type=Path, help="optional baseline diagnostic JSON for HTML")
            sub.add_argument("--profile-candidate", type=Path, help="optional candidate diagnostic JSON for HTML")
    capture = commands.add_parser("npu-profile", help="capture an unscored SGLang decode window with torch_npu")
    capture.add_argument("--verl", type=Path, required=True)
    capture.add_argument("--npus", required=True)
    capture.add_argument("--out", type=Path, required=True, help="new directory for private profiler output")
    capture.add_argument("--start", type=int, default=24, help="first SGLang forward index")
    capture.add_argument("--count", type=int, default=12, help="number of forwards to request")
    capture.add_argument("--timeout", type=int, default=1800)
    capture.add_argument("--npu-graph", action="store_true", help="profile decode graph mode")
    ui = commands.add_parser("ui", help="serve the read-only dashboard on localhost")
    ui.add_argument("--out", type=Path, default=Path("runs"))
    ui.add_argument("--port", type=int, default=18880)
    return cli


def dispatch(a):
    if a.command == "adapters":
        return {"adapters": installed()}
    if a.command == "quickstart":
        from .quickstart import start
        choices = resolve(DEFAULT).rollouts
        name = a.rollout_backend if a.rollout_backend is not None else next(iter(choices))
        if name not in choices:
            raise ValueError("unsupported demo rollout backend")
        return start(a.out.resolve(), name, a.json)
    if a.command == "init":
        return recipe.init_recipe(a.path, a.npus)
    if a.command == "up":
        job = parser().parse_args(recipe.arguments(a.path, a.baseline_only))
        job.check_only = a.check_only
        return dispatch(job)
    if a.command == "npu-profile":
        from .npu_profile import collect
        return collect(a)
    if a.command == "ui":
        if not 1 <= a.port <= 65535:
            raise ValueError("port must be in 1..65535")
        return serve(a.out.resolve(), a.port)
    if hasattr(a, "run"):
        run = a.run.resolve()
        if a.command == "status":
            return status(run)
        if a.command == "resume":
            return resume(run, a.rounds)
        if a.command == "export":
            if a.out.suffix.lower() == ".html" and not a.out.is_dir():
                from .report import export_html
                out = export_html(a.run.absolute(), a.out.absolute(), a.include_run, a.profile_base, a.profile_candidate)
                return {"report": str(out)}
            if a.include_run or a.profile_base or a.profile_candidate:
                raise ValueError("extra runs and diagnostics require an .html output")
            return {"archive": str(export_run(run, a.out.absolute()))}
        return send_control_command(run, a.command, getattr(a, "text", ""))
    if a.command != "compare":
        ids = (a.npus if a.npus is not None else a.gpus).split(",")
        if len(set(ids)) != len(ids) or not all(re.fullmatch("0|[1-9][0-9]*", s) for s in ids):
            raise ValueError("provide distinct comma-separated numeric device IDs")
        if a.command == "run" and a.pause_after is not None and not 1 <= a.pause_after <= a.rounds:
            raise ValueError("pause-after must be within the requested round budget")
        a.devices = len(ids)
        a.out = a.out.resolve()
    policy = Policy(a.devices, a.steps, a.warmup, a.loss_tol, a.reward_drop, a.kl_tol, a.token_drift)
    if a.command == "compare":
        parse = resolve(a.adapter).parse
        return compare(measure(a.reference, policy, parser=parse), measure(a.candidate, policy, parser=parse), policy)
    if getattr(a, "check_only", False):
        return select(a).check(a, policy, baseline_only=a.command == "baseline")
    return launch(a, policy)


def main():
    cli = parser()
    try:
        result = dispatch(cli.parse_args())
        if result is None:
            return 0
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result.get("accepted", True) else 1
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        cli.exit(2, f"HV-RSI: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

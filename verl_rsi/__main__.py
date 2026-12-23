"""HV-rsi CLI."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .backends import DEFAULT_ROLLOUT, ROLLOUTS
from .gate import ROOT
from .runner import launch
from .score import Policy, compare, measure


def main():
    parser = argparse.ArgumentParser(prog="python -m verl_rsi",
                                     description="HV-rsi | veRL GRPO, SGLang or vLLM + Megatron")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--steps", type=int, default=5, help="total training steps including warmup")
    common.add_argument("--warmup", type=int, default=1)
    for flag in ("loss_tol", "kl_tol", "reward_drop", "token_drift"):
        common.add_argument("--" + flag.replace("_", "-"), type=float, default=getattr(Policy, flag))
    compare_cmd = commands.add_parser("compare", parents=[common], help="compare two veRL logs offline")
    compare_cmd.add_argument("--reference", type=Path, required=True)
    compare_cmd.add_argument("--candidate", type=Path, required=True)
    compare_cmd.add_argument("--devices", type=int, required=True)
    for cmd, help_msg in (("baseline", "one training job without an agent"),
                          ("run", "baseline plus RedRSI optimization rounds")):
        cmd_parser = commands.add_parser(cmd, parents=[common], help=help_msg)
        cmd_parser.add_argument("--redrsi", type=Path,
                                default=Path(os.environ.get("REDRSI_SRC") or ROOT / "third_party/RedRSI-RL"),
                                help="override REDRSI_SRC or the pinned RedRSI-RL submodule")
        cmd_parser.add_argument("--rollout-backend", choices=tuple(ROLLOUTS), default=DEFAULT_ROLLOUT,
                                help="rollout engine for all trials (default: sglang). Training always uses Megatron.")
        cmd_parser.add_argument("--verl", type=Path, required=True)
        cmd_parser.add_argument("--gpus", required=True, help="ordered CUDA IDs, e.g. 0,1")
        cmd_parser.add_argument("--out", type=Path, default=Path("runs"))
        cmd_parser.add_argument("--timeout", type=int, default=3600, help="seconds per training job")
        cmd_parser.set_defaults(rounds=1, allow_source_edits=False)
        if cmd == "run":
            cmd_parser.add_argument("--rounds", type=int)
            cmd_parser.add_argument("--allow-source-edits", action="store_true",
                                    help="also execute candidate Python changes in backend workers")
    a = parser.parse_args()
    if a.command != "compare":
        ids = a.gpus.split(",")
        if len(set(ids)) != len(ids) or not all(re.fullmatch("0|[1-9][0-9]*", s) for s in ids):
            parser.error("provide distinct comma-separated numeric GPU IDs")
        a.devices = len(ids)
        a.redrsi, a.verl, a.out = a.redrsi.resolve(), a.verl.resolve(), a.out.resolve()
    try:
        policy = Policy(a.devices, a.steps, a.warmup, a.loss_tol, a.reward_drop, a.kl_tol, a.token_drift)
        if a.command == "compare":
            result = compare(measure(a.reference, policy), measure(a.candidate, policy), policy)
        else:
            result = launch(a, policy)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result.get("accepted", True) else 1
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"HV-rsi: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
# Reworked from RedRSI-RL's CLI recipe flow for explicit veRL arguments.
"""Portable, declarative job recipes. No shell expansion, credentials or commands."""
from __future__ import annotations

import os
from pathlib import Path

from .core.yaml_lite import load_yaml_file
from .devices import validate_npus

TEMPLATE = Path(__file__).resolve().parent / "resources/recipe.yaml"
_JOB = {"adapter": str, "adapter_config": str, "repo": str, "verl": str, "out": str, "gpus": str, "npus": str, "rollout_backend": str, "steps": int, "warmup": int,
        "paired_sampling": bool,
        "timeout": int, "loss_tol": float, "reward_drop": float, "kl_tol": float, "token_drift": float}
_RUN = {"goal": str, "agent": str, "model": str, "rounds": int, "adaptive": bool,
        "profile_base": str, "npu_graph": bool, "npu_resident": bool, "npu_fast_poll": bool,
        "fixed_workflow": bool, "probe_steps": int, "probe_min_speedup": float, "pause_after": int}


def init_recipe(path, npus=None):
    content = TEMPLATE.read_text(encoding="utf-8")
    if npus is not None:
        validate_npus(npus)
        content = content.replace('gpus: "0,1"', f'npus: "{npus}"')
    with path.open("x", encoding="utf-8") as f:
        f.write(content)
    return dict(recipe=str(path.resolve()))


def arguments(path: Path, baseline_only=False):
    """Use the same validation and execution path as direct CLI jobs."""
    raw = load_yaml_file(path)
    if not isinstance(raw, dict) or len({"repo", "verl"} & raw.keys()) != 1 or len({"npus", "gpus"} & raw.keys()) != 1:
        raise ValueError("the recipe must define one repo or verl and exactly one of npus or gpus")
    args = ["baseline" if baseline_only else "run"]
    for key, value in raw.items():
        kind = (_JOB | _RUN).get(key)
        if kind is None:
            raise ValueError(f"unsupported recipe field {key!r}")
        if type(value) is not kind and not (kind is float and type(value) is int):
            raise ValueError(f"recipe field {key} must be {kind.__name__}")
        if baseline_only and key in _RUN:
            continue
        flag = "--" + key.replace("_", "-")
        if kind is bool:
            if value:
                args.append(flag)
            continue
        if key in ("repo", "verl", "out", "profile_base", "adapter_config"):
            if key == "verl" and value == "${VERL_SRC}":
                value = os.environ.get("VERL_SRC")
                if not value or not Path(value).is_absolute():
                    raise ValueError("set VERL_SRC to an absolute path or edit the recipe")
            if not value:
                raise ValueError(f"missing recipe path {key}")
            value = (path.resolve().parent / value).resolve()
        args.append(f"{flag}={value}")
    if "out" not in raw:
        args.append(f"--out={path.resolve().parent / 'runs'}")
    return args

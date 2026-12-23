# SPDX-License-Identifier: Apache-2.0
# Reworked from RedRSI-RL's CLI recipe flow for explicit veRL arguments.
"""Portable, declarative job recipes. No shell expansion, credentials or commands."""
from __future__ import annotations

import os
from pathlib import Path

from .core.yaml_lite import load_yaml_file

TEMPLATE = Path(__file__).resolve().parent / "resources/recipe.yaml"
_JOB = {"verl": str, "out": str, "gpus": str, "rollout_backend": str, "steps": int, "warmup": int,
        "timeout": int, "loss_tol": float, "reward_drop": float, "kl_tol": float, "token_drift": float}
_RUN = {"goal": str, "agent": str, "model": str, "rounds": int, "adaptive": bool,
        "fixed_workflow": bool, "probe_steps": int, "probe_min_speedup": float, "pause_after": int}


def init_recipe(path):
    with path.open("x", encoding="utf-8") as f:
        f.write(TEMPLATE.read_text(encoding="utf-8"))
    return dict(recipe=str(path.resolve()))


def arguments(path: Path, baseline_only=False):
    """Use the same validation and execution path as direct CLI jobs."""
    raw = load_yaml_file(path)
    if not isinstance(raw, dict) or not {"verl", "gpus"} <= raw.keys():
        raise ValueError("the recipe must be a mapping containing verl and gpus")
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
        if key in ("verl", "out"):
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

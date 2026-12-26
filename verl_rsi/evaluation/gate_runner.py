# Adapted from RedRSI-RL/evaluation/gate_runner.py (Apache-2.0). Modified for HV-RSI.
"""Isolate training, parse explicit gate records and persist comparable curves."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..adapters import binding
from ..core.storage import dump
from ..core.task import rejected
from ..devices import selection, training_paths, validate_npus, visibility

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _extract_training_curve_from_stdout(stdout_text: str) -> dict[str, list[list[float]]]:
    """Extract per-step training curves (loss, mtp_loss, reward, grad_norm, etc.) from gate stdout.

    Supports:
      1. Explicit `GATE_CURVE {json}` lines (single-step dict or bulk `{"steps": [...], "train/loss": [...]}`)
      2. Historical Megatron log lines `=> step <k>: {'train/loss': ..., 'train/reward': ..., ...}`
    Returns `{metric_name: [[step, value], ...]}` sorted by step.
    """
    import ast
    import math

    series_map: dict[str, dict[int, float]] = {}

    def _add_point(metric: str, step_idx: int, raw_val: Any) -> None:
        try:
            v = float(raw_val)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v):
            return
        series_map.setdefault(metric, {})[int(step_idx)] = round(v, 6)

    for line in stdout_text.splitlines():
        stripped = line.strip()
        if "GATE_CURVE" in stripped:
            idx = stripped.find("GATE_CURVE")
            payload_str = stripped[idx + len("GATE_CURVE") :].strip()
            if payload_str.startswith("{"):
                try:
                    obj = json.loads(payload_str)
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    if isinstance(obj.get("steps"), list):
                        steps_list = obj["steps"]
                        for k, vals in obj.items():
                            if k == "steps" or not isinstance(vals, list):
                                continue
                            for s_idx, v in zip(steps_list, vals):
                                _add_point(str(k), int(s_idx), v)
                    elif "step" in obj:
                        s_idx = int(obj["step"])
                        for k, v in obj.items():
                            if k != "step":
                                _add_point(str(k), s_idx, v)
        elif "=> step " in stripped and "{" in stripped:
            m = re.search(r"=> step (\d+): (\{[^\n]+\})", stripped)
            if m:
                s_idx = int(m.group(1))
                try:
                    rec = ast.literal_eval(m.group(2))
                except Exception:
                    rec = None
                if isinstance(rec, dict):
                    for k, v in rec.items():
                        if any(
                            tok in str(k).lower()
                            for tok in ("loss", "reward", "grad_norm", "acceptance", "kl", "entropy", "score")
                        ):
                            _add_point(str(k), s_idx, v)

    return {
        metric: [[float(s), val] for s, val in sorted(pts.items())]
        for metric, pts in series_map.items()
        if pts
    }


def _persist_training_curve(
    run_dir: Path | None,
    *,
    gate_name: str,
    rung: str,
    worktree: Path,
    accepted: bool,
    speedup: float,
    max_abs_err: float,
    step_time_s: float,
    tokens_per_s: float,
    series: dict[str, list[list[float]]],
) -> None:
    if run_dir is None or not series:
        return
    try:
        curves_file = run_dir / "training_curves.jsonl"
        curves_file.parent.mkdir(parents=True, exist_ok=True)
        # Derive a readable label from worktree name (e.g. s016_merged_candidate -> Step 16 (full))
        wt_name = worktree.name
        m = re.match(r"s(\d+)_(.+)", wt_name)
        if m:
            step_num = int(m.group(1))
            branch = m.group(2)
            label = f"Step {step_num} ({'full' if rung == 'full' else branch})"
        else:
            step_num = 0
            label = f"Baseline ({rung})"
        rec = {
            "timestamp": time.time(),
            "step": step_num,
            "label": label,
            "rung": rung,
            "gate_name": gate_name,
            "worktree": wt_name,
            "accepted": bool(accepted),
            "speedup": round(float(speedup), 4),
            "max_abs_err": round(float(max_abs_err), 6),
            "step_time_s": round(float(step_time_s), 4),
            "tokens_per_s": round(float(tokens_per_s), 2),
            "series": series,
        }
        with curves_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"Cannot record training curve: {exc}", file=sys.stderr)


def _invoke(command, env, timeout, cwd):
    # All workers started in this process group are reaped even on timeout.
    proc = subprocess.Popen(command, env=env, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, errors="replace",
                            start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"Gate timed out after {timeout}s"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if proc.poll() is None:
            proc.communicate(timeout=5)


def _parse(stdout, stderr, code):
    records = [line[len("GATE_METRIC "):] for line in stdout.splitlines()
               if line.startswith("GATE_METRIC ")]
    if len(records) != 1:
        return rejected(stderr or "expected one explicit GATE_METRIC object")
    try:
        row = json.loads(records[0])
        if not isinstance(row, dict) or not isinstance(row.get("details"), dict):
            raise ValueError("invalid gate details")
        if row.get("accepted") is True:
            if code or row.get("smoke_ok") is not True or row.get("parity_ok") is not True:
                raise ValueError("gate failed")
            for key in ("tokens_per_s", "step_time_s", "speedup", "primary_score"):
                if type(row.get(key)) not in (int, float) or not math.isfinite(row[key]) or row[key] <= 0:
                    raise ValueError(f"invalid {key}")
        else:
            row.update(accepted=False, primary_score=0.0, stderr=stderr[-800:])
        json.dumps(row, allow_nan=False)
        return row
    except (TypeError, ValueError, OverflowError) as exc:
        return rejected(f"invalid gate result: {exc}")


def execute_single_gate(run: Path, repo: Path, cfg: dict, rung="full", phase="auto",
                        env_overrides=None) -> dict:
    """Run the trusted RL evaluator, with optional veto-only checks."""
    adapter = binding(cfg)
    if cfg != json.loads((run / "adapter.json").read_text()):
        raise RuntimeError("experiment configuration changed during the campaign")
    env = dict(os.environ)
    for name in tuple(env):
        if (name.startswith(("CODEX_", "ANTHROPIC_", "OPENAI_", "HV_RSI_MEMORY_"))
                or name.upper().endswith(("_TOKEN", "_SECRET", "_PASSWORD", "_API_KEY"))):
            env.pop(name)
    for name in ("PYTHONPATH", "GH_TOKEN", "GITHUB_TOKEN", "BASH_ENV", "PYTHONHOME"):
        env.pop(name, None)
    device, ids = selection(cfg)
    if device == "npu":
        validate_npus(ids)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)
        env["VRSI_TRAIN_PYTHONPATH"] = training_paths(True)
    env.pop("VRSI_ROLLOUT_BACKEND", None)
    env.pop("SGLANG_PORT_RANGE", None)
    env.update(adapter.worker_env(cfg, None))
    env.update(VRSI_PYTHON=sys.executable, VRSI_RUN_DIR=str(run), VRSI_DEVICE=device,
               HV_RSI_ROLLOUT=cfg["rollout_backend"], HV_RSI_ADAPTER=adapter.name,
               HV_RSI_TARGET=str(run / "target"))
    env[visibility(device)] = ids
    env.update(env_overrides or {})
    started = time.monotonic()
    args = [str(repo), rung, phase]
    command = [sys.executable, "-B", "-m", "verl_rsi.gate", *args]
    code, stdout, stderr = _invoke(command, env, cfg["timeout"], PACKAGE_ROOT)
    result = _parse(stdout, stderr, code)
    if result["accepted"]:
        for check, digest in cfg.get("checks", {}).items():
            script = run / "checks" / check
            if script.is_symlink() or hashlib.sha256(script.read_bytes()).hexdigest() != digest:
                raise RuntimeError("acceptance check changed after launch")
            command = ["bash" if script.suffix == ".sh" else sys.executable, str(script), *args]
            env["HV_RSI_RESULT"] = str(Path(result["details"]["log"]).with_name("result.json"))
            code, _, err = _invoke(command, env, cfg["timeout"], run)
            if code:
                result.update(accepted=False, primary_score=0.0, stderr=err[-500:])
                result["details"]["failed"].append(check)
                break
    result.update(returncode=code, rung=rung, phase=phase, eval_wall_s=time.monotonic() - started)
    if result["details"].get("log"):
        # Persist process wall time (including startup) and any additional veto.
        # The primary throughput still comes exclusively from the timed training steps.
        path = Path(result["details"]["log"]).with_name("result.json")
        snapshot = json.loads(path.read_text())
        snapshot["metrics"] = result
        dump(path, snapshot)
    _persist_training_curve(run, gate_name=adapter.name, rung=rung, worktree=repo,
                            accepted=result["accepted"], speedup=result.get("speedup", 0),
                            max_abs_err=result.get("max_abs_err", 0),
                            step_time_s=result.get("step_time_s", 0), tokens_per_s=result.get("tokens_per_s", 0),
                            series=_extract_training_curve_from_stdout(stdout))
    return result

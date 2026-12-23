# Adapted from RedRSI-RL/core/metrics_schema.py (Apache-2.0). Modified for HV-RSI.
"""Metrics contract for run snapshots and local dashboards."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

SCHEMA_FILENAME = "metrics_schema.json"
NO_DATA_LABEL = "无此数据"

KNOWN_METRICS: dict[str, dict[str, Any]] = {
    "train/loss": {"label": "Train Loss", "kind": "curve", "direction": "lower", "fmt": "float4", "unit": "", "parity_tol": 0.005},
    "train/mtp_loss": {"label": "MTP Loss", "kind": "curve", "direction": "lower", "fmt": "float4", "unit": "", "parity_tol": 0.006},
    "train/grad_norm": {"label": "Grad Norm", "kind": "curve", "direction": "neutral", "fmt": "float4", "unit": "", "parity_tol": None},
    "train/kl": {"label": "KL Divergence", "kind": "curve", "direction": "lower", "fmt": "float4", "unit": "", "parity_tol": 0.02},
    "reward/mean": {"label": "Reward Mean", "kind": "curve", "direction": "higher", "fmt": "float4", "unit": "", "parity_tol": 0.02},
    "perf/tokens_per_s": {"label": "吞吐 (tok/s)", "kind": "kpi", "direction": "higher", "fmt": "tok_s", "unit": "tok/s", "positive_only": True, "state_key": "tokens_per_s"},
    "perf/step_time_s": {"label": "单步耗时", "kind": "kpi", "direction": "lower", "fmt": "seconds", "unit": "s", "positive_only": True, "state_key": "step_time_s"},
    "perf/mfu": {"label": "端到端 MFU", "kind": "kpi", "direction": "higher", "fmt": "pct", "unit": "%", "positive_only": True, "state_key": "mfu_e2e_pct"},
    "perf/speedup": {"label": "实际加速比", "kind": "kpi", "direction": "higher", "fmt": "speedup", "unit": "x", "positive_only": True, "state_key": "speedup"},
    "eval/max_abs_err": {"label": "最大误差 |Δ|", "kind": "kpi", "direction": "lower", "fmt": "err", "unit": "", "positive_only": False, "state_key": "max_abs_err"},
}

DEFAULT_WATCH_BY_TASK: dict[str, list[str]] = {
    "rl": ["reward/mean", "train/loss", "train/kl", "perf/tokens_per_s", "perf/step_time_s"],
    "sft": ["train/loss", "train/mtp_loss", "perf/tokens_per_s", "perf/step_time_s", "eval/max_abs_err"],
    "kernel": ["perf/speedup", "perf/mfu", "perf/step_time_s", "eval/max_abs_err"],
    "auto": ["train/loss", "reward/mean", "perf/tokens_per_s", "perf/step_time_s"],
}


def _spec_for_metric(name: str) -> dict[str, Any]:
    key = str(name).strip()
    if key in KNOWN_METRICS:
        out = copy.deepcopy(KNOWN_METRICS[key])
        out["key"] = key
        return out
    is_curve = any(tok in key.lower() for tok in ("loss", "reward", "kl", "grad", "acc", "score", "entropy"))
    return {
        "key": key,
        "label": key,
        "kind": "curve" if is_curve else "kpi",
        "direction": "lower" if ("loss" in key.lower() or "time" in key.lower() or "err" in key.lower()) else "higher",
        "fmt": "float4",
        "unit": "",
        "positive_only": "time" in key.lower() or "tok" in key.lower() or "speedup" in key.lower(),
        "parity_tol": None,
    }


def build_metrics_schema(
    watch: list[str] | None = None,
    task_type: str = "auto",
    mode: str = "optimization",
    gate_text: str = "",
) -> dict[str, Any]:
    """Create the immutable launch-time dashboard metrics schema."""
    tt = (task_type or "auto").strip().lower()
    if tt not in DEFAULT_WATCH_BY_TASK:
        tt = "auto"
    raw_list = [x.strip() for x in (watch or DEFAULT_WATCH_BY_TASK[tt]) if str(x).strip()]
    specs = [_spec_for_metric(m) for m in dict.fromkeys(raw_list)]
    return {
        "version": 2,
        "task_type": tt,
        "mode": mode if mode in ("implementation", "optimization") else "optimization",
        "gate_text": gate_text,
        "no_data_label": NO_DATA_LABEL,
        "watch": raw_list,
        "metrics": specs,
        "curves": [s for s in specs if s.get("kind") == "curve"],
        "kpis": specs,
    }


def save_metrics_schema(run_dir: Path, schema: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / SCHEMA_FILENAME
    path.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path

"""Compare complete GRPO windows. The trial objective is whole-node tokens/s."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .metrics import PHASE_FIELDS


@dataclass(frozen=True)
class Policy:
    devices: int
    steps: int = 5
    warmup: int = 1
    loss_tol: float = 0.05
    reward_drop: float = 0.15
    kl_tol: float = 0.02
    token_drift: float = 0.10

    def __post_init__(self):
        if self.devices not in (1, 2, 4, 8, 16):
            raise ValueError("expected 1, 2, 4, 8 or 16 devices")
        if not (0 <= self.warmup < self.steps):
            raise ValueError("need steps > warmup >= 0")
        for v in (self.loss_tol, self.reward_drop, self.kl_tol, self.token_drift):
            if not math.isfinite(v) or v < 0:
                raise ValueError("invalid tolerance")


def measure(log: Path, policy: Policy, *, parser=None) -> dict:
    """Adapters supply raw rows. The same window and integrity checks apply to every engine."""
    if parser is None:  # compatibility for callers of measure(path, policy)
        from .adapters import DEFAULT, resolve
        parser = resolve(DEFAULT).parse
    with log.open(encoding="utf-8", errors="replace") as source:
        rows = parser(source)
    if not isinstance(rows, dict) or any(type(i) is not int or not isinstance(r, dict) for i, r in rows.items()):
        raise ValueError("expected integer-indexed RL step records")
    if set(rows) != set(range(1, policy.steps + 1)):
        raise ValueError(f"expected training steps 1..{policy.steps}, got {sorted(rows)[:20]}")
    for step, row in rows.items():
        for key in ("step_time_s", "throughput", "tokens", "loss", "reward", "kl"):
            if type(row.get(key)) not in (int, float) or not math.isfinite(row[key]):
                raise ValueError(f"step {step}: missing or non-finite {key}")
        if min(row["step_time_s"], row["throughput"], row["tokens"]) <= 0:
            raise ValueError(f"step {step}: non-positive performance metric")
        expected = row["tokens"] / row["step_time_s"] / policy.devices
        if not math.isclose(expected, row["throughput"], rel_tol=0.01):
            raise ValueError(f"step {step}: per-device throughput inconsistent with tokens/time/device count")
    return summarize([rows[s] for s in sorted(rows)], policy)


def summarize(ordered: list[dict], policy: Policy) -> dict:
    """Use the matching prefix of a full baseline when a shorter probe is requested."""
    if len(ordered) != policy.steps:
        raise ValueError("incomplete measurement window")
    for row in ordered:
        if any(key in row and (not math.isfinite(row[key]) or row[key] < 0) for key in PHASE_FIELDS.values()):
            raise ValueError("invalid stage timing")
    measured = ordered[policy.warmup:]
    seconds = sum(r["step_time_s"] for r in measured)
    tokens = sum(r["tokens"] for r in measured)
    stages = {name: sum(r[key] for r in measured) / len(measured)
              for name, key in PHASE_FIELDS.items() if all(key in r for r in measured)}
    return {"rows": ordered, "step_time_s": seconds / len(measured), "tokens": tokens,
            "phase_seconds": stages,
            "tokens_per_s": tokens / seconds, "per_device_tps": tokens / seconds / policy.devices}


def compare(ref: dict, trial: dict, policy: Policy) -> dict:
    # Include warmup for correctness, exclude it from performance.
    pairs = list(zip(ref["rows"], trial["rows"], strict=True))
    errors = {
        "loss_tol": max(abs(b["loss"] - a["loss"]) for a, b in pairs),
        "reward_drop": max(0, max(a["reward"] - b["reward"] for a, b in pairs)),
        "kl_tol": max(abs(b["kl"] - a["kl"]) for a, b in pairs),
        "token_drift": abs(trial["tokens"] / ref["tokens"] - 1),
    }
    failed = [k for k, v in errors.items() if v > getattr(policy, k) + 1e-12]
    gain = trial["tokens_per_s"] / ref["tokens_per_s"]
    warnings = []
    if all(a["reward"] == 0 for a, _ in pairs):
        warnings.append("All baseline mean rewards are zero. Check generated answers and the reward format before interpreting quality.")
    return dict(smoke_ok=True, parity_ok=not failed, accepted=not failed,
                tokens_per_s=trial["tokens_per_s"], step_time_s=trial["step_time_s"],
                max_abs_err=max(errors["loss_tol"], errors["kl_tol"]),
                speedup=gain, primary_score=0.0 if failed else gain,
                details={"per_device_tps": trial["per_device_tps"], "errors": errors, "warnings": warnings,
                         "phase_seconds": trial["phase_seconds"],
                         "failed": failed, "measured_tokens": trial["tokens"]})

"""Parse veRL LocalLogger output without importing veRL, torch or numpy."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator

# See verl/trainer/ppo/metric_utils.py. throughput is tokens/s/device,
# whereas tokens is the count for the whole batch. Never substitute score
# for reward (e.g. after a KL penalty) or approximate KL for the loss term.
_FIELDS = {
    "critic/rewards/mean": "reward",
    "critic/reward/mean": "reward",
    "reward/mean": "reward",
    "actor/pg_loss": "loss",
    "actor/kl_loss": "kl",
    "kl_loss": "kl",
    "timing_s/step": "step_time_s",
    "perf/time_per_step": "step_time_s",
    "perf/throughput": "throughput",
    "perf/total_num_tokens": "tokens",
}
DIAGNOSTICS = {
    "global_seqlen/balanced_max": "max_rank_tokens",
    "response_length/mean": "response_length",
    "response_length/clip_ratio": "clip_ratio",
    "timing_per_token_ms/gen": "gen_ms_per_token",
    "actor/grad_norm": "grad_norm",
    "perf/max_memory_allocated_gb": "memory_allocated_gb",
    "perf/max_memory_reserved_gb": "memory_reserved_gb",
}
_FIELDS.update(DIAGNOSTICS)
PHASES = ("gen", "old_log_prob", "ref", "reward", "adv", "update_actor", "update_weights",
          "switch_to_rollout", "switch_to_trainer")
# A reward can be negative. It must never be validated as a timer or used as a
# duration when timing_s/reward is absent.
PHASE_FIELDS = {name: "reward_time_s" if name == "reward" else name for name in PHASES}
_FIELDS.update({f"timing_s/{name}": key for name, key in PHASE_FIELDS.items()})
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_STEP = re.compile(r"(?<![\w/.-])step\s*[:=]\s*(\d+)(?=\s|$)")
_PAIR = re.compile(r"(?<![\w/.-])([\w/.-]+)\s*[:=]\s*([^\s,]*)")
_NUMPY = re.compile(r"(?:np|numpy)\.(?:float|u?int)\d+\(([^()]*)\)")


def _number(value: object) -> float:
    if isinstance(value, str):
        match = _NUMPY.fullmatch(value.strip())
        if match:
            value = match.group(1)
    if type(value) not in (str, int, float):
        return math.nan
    try:
        return float(value)
    except (ValueError, OverflowError):
        return math.nan


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # json.loads normally drops all but the last occurrence of duplicate keys.
    data: dict[str, object] = {}
    for key, value in pairs:
        if key in data and (key in _FIELDS or key in {"metrics", "step", "training/global_step"}):
            raise ValueError(f"duplicate field in veRL JSON: {key}")
        data[key] = value
    return data


def _records(line: str) -> Iterator[tuple[int, Iterable[tuple[str, object]]]]:
    # veRL LocalLogger: "step:1 - actor/pg_loss:... - critic/rewards/mean:..."
    # A Ray prefix or tqdm progress bar can precede the first token.
    header = _STEP.search(line)
    if header:
        yield int(header[1]), _PAIR.findall(line, header.end())
        return

    # Also accept flat JSONL and {"step": n, "metrics": {...}} from wrappers.
    start = line.find("{")
    if start < 0 or not line.rstrip().endswith("}"):
        return
    try:
        row = json.loads(line[start:], object_pairs_hook=_unique_fields)
    except json.JSONDecodeError:
        return
    metrics = row.get("metrics", row)
    if not isinstance(metrics, dict):
        return
    step = row.get("step", metrics.get("step", metrics.get("training/global_step")))
    if str(step).isdecimal():
        yield int(step), metrics.items()


def parse_lines(lines: Iterable[str]) -> dict[int, dict[str, float]]:
    """Collect only reported metrics, keyed by training step.

    Invalid measurements remain nonfinite for rejection by the gate. Split
    records at one step are merged; a conflicting value indicates mixed runs.
    """
    result: dict[int, dict[str, float]] = {}
    for raw in lines:
        for line in _ANSI.sub("", raw).split("\r"):
            for step, pairs in _records(line):
                for key, value in pairs:
                    if key in {"step", "training/global_step"} and _number(value) != step:
                        raise ValueError(f"inconsistent training step in veRL record {step}")
                    field = _FIELDS.get(key)
                    if not field:
                        continue
                    num = _number(value)
                    if field == "grad_norm" and not math.isfinite(num):
                        raise ValueError(f"non-finite actor gradient norm at step {step}")
                    if key in DIAGNOSTICS and not math.isfinite(num):
                        continue
                    row = result.setdefault(step, {})
                    if field in row and row[field] != num:
                        if not math.isfinite(row[field]):
                            continue
                        if math.isfinite(num):
                            raise ValueError(f"conflicting {field} at veRL step {step}")
                    row[field] = num
    return result

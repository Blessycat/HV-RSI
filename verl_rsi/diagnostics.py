"""Low-overhead observations from completed veRL steps, independent of scoring."""
from __future__ import annotations

import hashlib
import statistics

from .metrics import DIAGNOSTICS


def request_seed(root, step, index, session):
    """Match trajectories across runs while keeping the samples in each group distinct."""
    parts = [int(v) for v in (root, step, index, session)]
    if any(x < 0 for x in parts):
        raise ValueError("expected non-negative sample coordinates")
    coordinates = ",".join(map(str, parts)).encode("ascii")
    return int.from_bytes(hashlib.blake2s(coordinates, digest_size=4).digest(), "big")


def evidence_for_planner(summary):
    """Bound the diagnostic context independently of the number of captured steps."""
    steps = summary["steps"]
    peaks = {}
    for key in ("peak", "waiting_max", "cap", "actor_microbatches", "actor_max_tokens"):
        values = [row[key] for row in steps if key in row]
        if values:
            peaks[key] = max(values)
    return {"source": "separate unscored NPU capture", "maxima": peaks, "window": summary["trace"]}


def workload_profile(stats, workload, policy, knobs):
    """Report observed costs and workload bounds. No timing is inferred from coverage."""
    rows = stats["rows"][policy.warmup:]
    phases = stats["phase_seconds"]
    step = stats["step_time_s"]
    rates = [r["tokens"] / r["step_time_s"] for r in rows]
    answers = int(workload["TRAIN_BATCH_SIZE"]) * int(workload["ROLLOUT_N"])
    profile = {
        "timed_steps": len(rows),
        "responses_per_step": answers,
        "sequence_limit": int(knobs["VRSI_MAX_SEQS"]),
        "phase_fraction": {key: val / step for key, val in phases.items()},
        "tps_range": [min(rates), max(rates)],
    }
    if len(rates) > 1:
        profile["step_tps_cv"] = statistics.stdev(rates) / statistics.mean(rates)
    # A whole-batch bound, not the observed concurrency or KV allocation of a replica.
    profile["limit_covers_whole_batch"] = profile["sequence_limit"] >= answers
    for key in DIAGNOSTICS.values():
        if all(key in r for r in rows):
            profile["peak_" + key] = max(r[key] for r in rows)
    peak = profile.get("peak_max_rank_tokens")
    if peak is not None:
        profile["actor_budget_below_rank_peak"] = int(knobs["VRSI_ACTOR_TOKENS"]) < peak
        profile["logprob_budget_below_rank_peak"] = int(knobs["VRSI_LOGPROB_TOKENS"]) < peak
    return profile

"""One independent veRL run using the native torch_npu profiler on SGLang rank 0."""
from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import sys

from .core.storage import dump
from .devices import npu_version, training_paths, validate_npus
from .evaluation.gate_runner import _invoke
from .gate import ROOT, git
from .sglang_plugin import prepare_trial
from .adapters.verl import check_inputs
from .runner import RESOURCES


def kernel_window(path: Path):
    """Measure interval union within one rank, not aggregate device utilization."""
    spans = []
    devices = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                if "Device_id" in row:
                    device = int(row["Device_id"])
                    devices.add(device)
                    if device < 0 or len(devices) != 1:
                        raise ValueError("expected kernels from a single device")
                start = Decimal(row["Start Time(us)"].strip())
                duration = Decimal(row["Duration(us)"].strip())
                if not (start.is_finite() and duration.is_finite() and start >= 0 and duration >= 0):
                    raise ValueError("invalid kernel timing")
                spans.append((start, start + duration))
            except (KeyError, InvalidOperation, AttributeError, TypeError) as exc:
                raise ValueError("invalid torch_npu kernel_details.csv") from exc
    if not spans:
        raise ValueError("no completed kernels in the capture")
    spans.sort()
    first = end = spans[0][0]
    covered = total = Decimal(0)
    for t0, t1 in spans:
        total += t1 - t0
        covered += max(0, t1 - max(end, t0))
        end = max(end, t1)
    if end <= first:
        raise ValueError("empty kernel window")
    return dict(device_kernels=len(spans), kernel_span_ms=float((end - first) / 1000),
                kernel_union_ms=float(covered / 1000), kernel_sum_ms=float(total / 1000),
                coverage=float(covered / (end - first)))


def _dispatch_counts(path):
    """Include recognized ACL calls only. An unavailable table is not a zero."""
    if not path.is_file() or path.is_symlink():
        return {}
    launches = replays = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("Level") != "acl":
                continue
            name = row.get("API Name") or ""
            if not (name.startswith("aclrtLaunchKernel") or name == "aclmdlRIExecuteAsync"):
                continue
            try:
                count = int(row["Count"])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError("invalid ACL call count") from exc
            if count < 0:
                raise ValueError("negative ACL call count")
            if name == "aclmdlRIExecuteAsync":
                replays += count
            else:
                launches += count
    return dict(launch_calls=launches, replay_calls=replays) if launches or replays else {}


def summarize_trace(folder):
    """Only consume one finished, analyzed rank. Never mix stale traces or devices."""
    candidates = list(folder.rglob("ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
    if len(candidates) != 1:
        raise ValueError("expected one analyzed rank under the trace folder")
    csv_path = candidates[0]
    rank = csv_path.parent.parent
    metadata = list(rank.glob("profiler_info*.json"))
    if (not rank.name.endswith("_ascend_pt") or len(metadata) != 1 or csv_path.is_symlink()
            or csv_path.resolve() != Path(os.path.abspath(csv_path)) or metadata[0].is_symlink()
            or not json.loads(metadata[0].read_text()).get("end_info")):
        raise ValueError("missing completion metadata or unsafe trace path")
    return kernel_window(csv_path) | _dispatch_counts(csv_path.with_name("api_statistic.csv"))


def collect(args):
    """A fresh destination and a separate process. No training score or promotion."""
    validate_npus(args.npus)
    repo, out = args.verl.resolve(), args.out.resolve()
    if not (repo / ".git").exists() or npu_version(repo) != "0.10.0" or git(repo, "status", "--porcelain"):
        raise ValueError("expected a clean veRL v0.10.0 checkout")
    if out.is_relative_to(repo) or min(args.start, args.count, args.timeout) < 1:
        raise ValueError("choose an output outside veRL and positive start, count and timeout")
    inputs = {k: os.environ.get(k, "") for k in ("MODEL_PATH", "TRAIN_FILE", "VAL_FILE")}
    check_inputs(inputs)
    batch, n = int(os.getenv("TRAIN_BATCH_SIZE", "8")), int(os.getenv("ROLLOUT_N", "4"))
    devices = len(args.npus.split(","))
    if devices not in (1, 2, 4, 8, 16) or batch < 1 or n < 2 or batch * n % devices:
        raise ValueError("invalid GRPO batch or NPU count")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = out / "source"
    git(repo, "clone", "-q", "--no-hardlinks", str(repo), str(work))
    git(work, "remote", "remove", "origin")
    # Match the gate's import path and training settings. Drop inherited knobs and credentials.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("VRSI_", "CODEX_", "ANTHROPIC_", "OPENAI_", "HV_RSI_MEMORY_"))
           and not k.upper().endswith(("_TOKEN", "_SECRET", "_PASSWORD", "_API_KEY"))
           and k not in ("BASH_ENV", "PYTHONHOME", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_MAX_CONNECTIONS")}
    plugin = prepare_trial(out, env, "profiling")
    paths = [str(work), str(ROOT), plugin, training_paths(True)]
    env.update(VRSI_DEVICE="npu", VRSI_ROLLOUT_BACKEND="sglang", ASCEND_RT_VISIBLE_DEVICES=args.npus,
               VRSI_PYTHON=sys.executable, PYTHONPATH=os.pathsep.join(filter(None, paths)),
               PYTHONDONTWRITEBYTECODE="1", VERL_RSI_OUTPUT_DIR=str(out), TRITON_CACHE_DIR=str(out / "triton_cache"),
               GPUS_PER_NODE=str(devices), TRAIN_BATCH_SIZE=str(batch), ROLLOUT_N=str(n), TOTAL_STEPS="1",
               VRSI_PROFILE_START=str(args.start), VRSI_PROFILE_END=str(args.start + args.count),
               VRSI_NPU_GRAPH=str(int(args.npu_graph)))
    code, stdout, stderr = _invoke(["bash", str(RESOURCES / "grpo_megatron.sh")], env, args.timeout, work)
    (out / "profile.log").write_text(stdout + "\n" + stderr, encoding="utf-8")
    if code:
        raise RuntimeError(f"diagnostic exited {code}, see {out / 'profile.log'}")
    trace = summarize_trace(out / "trace")
    trace.update(requested_forwards=args.count, card=0)
    summary = out / "profile.json"
    dump(summary, dict(source="torch_npu", trace=trace, steps=[], knobs={"VRSI_NPU_GRAPH": int(args.npu_graph)}), "x")
    return dict(profile=str(summary), scored=False, trace=trace)

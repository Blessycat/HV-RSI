"""Trial-local SGLang plug-in for independent, paired random streams on Ascend.

The model, attention and sampler implementations stay unchanged. Supply the
explicit request seeds to the native sampling batch, independently of SGLang's
global batch-invariant model mode. No training extensions are installed.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import os
from pathlib import Path


def record(kind, lines):
    # Each single-node worker writes its own numeric ledger. Never store prompts.
    path = Path(os.environ["VERL_RSI_OUTPUT_DIR"]) / f"streams-{kind}-{os.getpid()}.txt"
    with path.open("a", encoding="ascii") as stream:
        stream.writelines(lines)


def _bind(info, cls, batch, vocab_size):
    import torch
    seeds = [r.sampling_params.sampling_seed for r in batch.reqs]
    if not seeds or all(s is None for s in seeds):
        return  # engine initialization
    if None in seeds or info.sampling_seed is not None:
        raise ValueError("expected one explicit seed per GRPO request and no other seed provider")
    info.sampling_seed = torch.tensor(seeds, dtype=torch.int64).to(batch.device, non_blocking=True)
    fresh = set(seeds) - _seen
    if fresh:
        record("bound", (f"{seed}\n" for seed in sorted(fresh)))
        _seen.update(fresh)


_seen = set()
_observed = False


def _observe(result, *args, **kwargs):
    global _observed
    if _seen and not _observed:
        record("used", ["1\n"])
        _observed = True


def register():
    if os.environ.get("VRSI_PAIRED_SAMPLING") != "1":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register("sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.from_schedule_batch",
                          _bind, HookType.AFTER)
    HookRegistry.register("sglang.srt.layers.sampler.multinomial_with_seed", _observe, HookType.AFTER)


def verify_trial(trial, steps, answers, reference=None):
    """Require complete matching streams before allowing either arm to score."""
    groups = defaultdict(list)
    for path in trial.glob("streams-sent-*.txt"):
        for line in path.read_text().splitlines():
            step, seed = map(int, line.split())
            groups[step].append(seed)
    sent = {s for seeds in groups.values() for s in seeds}
    if len(sent) != steps * answers or len(groups) != steps or any(len(v) != answers for v in groups.values()):
        raise ValueError("missing or repeated GRPO request seeds")
    bound = set()
    for path in trial.glob("streams-bound-*.txt"):
        usage = path.with_name(path.name.replace("-bound-", "-used-"))
        if not usage.is_file() or usage.read_text().strip() != "1":
            raise ValueError("no native seeded sampling observed on a rollout worker")
        bound.update(map(int, path.read_text().splitlines()))
    if sent != bound:
        raise ValueError("SGLang did not bind every request seed")
    digests = [hashlib.sha256(",".join(map(str, sorted(seeds))).encode("ascii")).hexdigest()
               for _, seeds in sorted(groups.items())]
    if reference is not None and reference.get("sampling_digests", [])[:steps] != digests:
        raise ValueError("candidate request seeds differ from the matched baseline")
    return digests

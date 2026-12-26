"""The original veRL GRPO recipe, including the Megatron/MindSpeed Ascend path."""
from __future__ import annotations

import os
from pathlib import Path

from . import Branch, RLAdapter, Setup
from .._compat import REFERENCES
from ..backends import ROLLOUTS
from ..devices import npu_version
from ..diagnostics import workload_profile
from ..metrics import parse_lines

PACKAGE = Path(__file__).resolve().parents[1]
# filename -> knob -> (environment key, default, inclusive minimum, maximum)
KNOBS = {
    "verl_rsi_rollout.json": {
        "gpu_memory_utilization": ("VRSI_MEMORY", 0.5, 0.1, 0.9),
        "max_num_seqs": ("VRSI_MAX_SEQS", 256, 1, 1024),
    },
    "verl_rsi_actor.json": {
        "ppo_max_token_len_per_gpu": ("VRSI_ACTOR_TOKENS", 16384, 1024, 65536),
        "log_prob_max_token_len_per_gpu": ("VRSI_LOGPROB_TOKENS", 16384, 1024, 65536),
    },
}


# Each execution option requires explicit permission from the campaign owner.
NPU_OPTIONS = {
    "npu_graph": ("sglang_npu_graph", "VRSI_NPU_GRAPH", "capture decode graphs, keep prefill eager"),
    "npu_resident": ("sglang_resident", "VRSI_NPU_RESIDENT", "retain rollout buffers between updates, requires HBM headroom"),
    "npu_fast_poll": ("fast_poll", "VRSI_NPU_FAST_POLL", "poll ready trajectories every 200 ms instead of 2 s"),
}


def npu_options(cfg):
    return {key: (env, hint) for flag, (key, env, hint) in NPU_OPTIONS.items() if cfg.get(flag) is True}


def knob_definitions(cfg=None):
    options = npu_options(cfg or {})
    if not options:
        return KNOBS
    if (cfg.get("device"), cfg.get("rollout_backend"), cfg.get("verl_version")) != ("npu", "sglang", "0.10.0"):
        raise ValueError("NPU rollout probes require Ascend, SGLang and veRL v0.10.0")
    rollout = "verl_rsi_rollout.json"
    knobs = {key: (env, 0, 0, 1) for key, (env, _) in options.items()}
    return {**KNOBS, rollout: {**KNOBS[rollout], **knobs}}


def check_inputs(paths):
    for key, value in paths.items():
        p = Path(value)
        if not p.is_absolute() or not (p / "config.json" if key == "MODEL_PATH" else p).is_file():
            raise ValueError(f"set {key} to an existing absolute local path")


class VeRLMegatron(RLAdapter):
    name = "verl"
    framework = "veRL"
    training_backend = "megatron"
    rollouts = {name: backend.label for name, backend in ROLLOUTS.items()}
    marker = "verl/trainer/main_ppo.py"
    references = REFERENCES
    supported_flags = (*NPU_OPTIONS, "paired_sampling", "profile_base")
    validate_inputs = staticmethod(check_inputs)
    parse = staticmethod(parse_lines)

    def bank_path(self, out, cfg):
        return ROLLOUTS[cfg["rollout_backend"]].bank_path(out, cfg.get("device", "cuda"))

    def training_label(self, cfg):
        return "Megatron + MindSpeed" if cfg.get("device") == "npu" else "Megatron"

    def worker_env(self, cfg, namespace):
        environment = {"VRSI_ROLLOUT_BACKEND": cfg["rollout_backend"]}
        if namespace and cfg["rollout_backend"] == "sglang":
            environment["SGLANG_PORT_RANGE"] = f"{namespace.port_min}-{namespace.port_max}"
        return environment

    def description(self, cfg):
        backend = ROLLOUTS[cfg["rollout_backend"]]
        platform = "Ascend NPU with MindSpeed" if cfg.get("device") == "npu" else "CUDA"
        return f"veRL GRPO ({backend.label} + Megatron) on {platform}"

    def validate_repo(self, repo, cfg):
        super().validate_repo(repo, cfg)
        if not (repo / "verl/__init__.py").is_file():
            raise ValueError("not a veRL worktree")
        if cfg.get("device") == "npu" and npu_version(repo) != cfg["verl_version"]:
            raise ValueError("Ascend veRL version changed during training")

    def check(self, args, policy, *, baseline_only):
        from ..preflight import check
        return check(args, policy, baseline_only=baseline_only)

    def setup(self, args, policy):
        inputs = {k: os.environ.get(k, "") for k in ("MODEL_PATH", "TRAIN_FILE", "VAL_FILE")}
        check_inputs(inputs)
        batch, n = int(os.getenv("TRAIN_BATCH_SIZE", "8")), int(os.getenv("ROLLOUT_N", "4"))
        if batch < 1 or n < 2 or (batch * n) % policy.devices:
            raise ValueError("need a positive batch, ROLLOUT_N >= 2 and answers divisible by device count")
        options = {}
        if args.npus is not None:
            options.update(verl_version=npu_version(args.repo), trial_cache=True)
        if getattr(args, "paired_sampling", False):
            if (args.rollout_backend, options.get("verl_version")) != ("sglang", "0.10.0"):
                raise ValueError("Paired sampling requires Ascend, SGLang and veRL v0.10.0")
            options["paired_sampling"] = True
        if getattr(args, "profile_base", None):
            from ..report import profile_summary
            if args.npus is None:
                raise ValueError("torch_npu evidence needs an NPU campaign")
            options["profile_base"] = profile_summary(args.profile_base)
        options.update({k: True for k in NPU_OPTIONS if getattr(args, k, False)})
        return Setup(inputs, {"TRAIN_BATCH_SIZE": str(batch), "ROLLOUT_N": str(n)}, options)

    def branches(self, cfg):
        backend = ROLLOUTS[cfg["rollout_backend"]]
        rollout, training = backend.branch_dirs(cfg.get("device", "cuda"))
        first, second = knob_definitions(cfg).items()
        options = npu_options(cfg)
        return (
            Branch(first[0], f"{backend.label} rollout", first[1],
                   dict.fromkeys(options, 1) if options else {"max_num_seqs": 16}, rollout),
            Branch(second[0], "Megatron actor and log probabilities", second[1],
                   None if options else {"ppo_max_token_len_per_gpu": 4096}, training),
        )

    def hints(self, cfg):
        options = " ".join(f"Rollout can set {key}=1 to {hint}."
                           for key, (_, hint) in npu_options(cfg).items())
        return ("Do not lower a non-binding concurrency cap without evidence of a memory or scheduling benefit. "
                "A token budget below peak balanced tokens can split a microbatch. Explain the expected trade-off. "
                + options)

    def command(self, trial):
        env, cfg = trial.env, trial.cfg
        for key in ("VRSI_PROFILE_START", "VRSI_PROFILE_END"):
            env.pop(key, None)
        for _, var, _ in NPU_OPTIONS.values():
            if var not in trial.knobs:
                env.pop(var, None)
        env["VRSI_PAIRED_SAMPLING"] = "1" if cfg.get("paired_sampling") else "0"
        paths = [str(trial.repo)]
        if cfg.get("paired_sampling"):
            from ..sglang_plugin import prepare_trial
            paths.extend([str(PACKAGE.parent), prepare_trial(trial.directory, env, "sampling")])
        if env.get("VRSI_TRAIN_PYTHONPATH"):
            paths.append(env["VRSI_TRAIN_PYTHONPATH"])
        env.update(VRSI_ROLLOUT_BACKEND=cfg["rollout_backend"], VERL_RSI_OUTPUT_DIR=str(trial.directory),
                   PYTHONPATH=os.pathsep.join(paths), GPUS_PER_NODE=str(trial.policy.devices),
                   TOTAL_STEPS=str(trial.policy.steps))
        return ["bash", str(PACKAGE / "resources/grpo_megatron.sh")]

    def verify_sampling(self, trial, reference):
        if trial.cfg.get("paired_sampling"):
            from ..seed_plugin import verify_trial
            answers = int(trial.env["TRAIN_BATCH_SIZE"]) * int(trial.env["ROLLOUT_N"])
            return verify_trial(trial.directory, trial.policy.steps, answers, reference)
        return None

    def diagnostics(self, stats, cfg, policy, knobs):
        return workload_profile(stats, cfg["workload"], policy, knobs)


ADAPTER = VeRLMegatron()

"""Synthetic veRL log source for the offline walkthrough. No model code runs here."""
import json
import os
from pathlib import Path
import sys


def main():
    if not Path(".hv-rsi-simulation").is_file():
        raise SystemExit("This fixture only runs inside an HV-RSI Quick Start checkout.")
    # Read the actual Hydra overrides from the packaged shell recipe. Changing the
    # fixture's timing model never changes how the scheduler or scoring rules work.
    cfg = dict(arg.split("=", 1) for arg in sys.argv[1:])
    if (cfg["model_engine"] != "megatron" or cfg["algorithm.adv_estimator"] != "grpo"
            or cfg["actor_rollout_ref.rollout.name"] != os.environ["VRSI_ROLLOUT_BACKEND"]):
        raise SystemExit("unexpected GRPO recipe")
    seqs = int(cfg["actor_rollout_ref.rollout.max_num_seqs"])
    budget = int(cfg["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"])
    devices = int(cfg["trainer.n_gpus_per_node"])
    gen = {256: 7, 128: 6, 64: 5, 32: 10}[seqs]
    actor = {16384: 4, 8192: 3, 4096: 2}[budget]
    # Force one fast-but-unacceptable candidate to exercise the quality gate.
    reward = 0.2 if budget == 4096 else 0.5
    for step in range(1, int(cfg["trainer.total_training_steps"]) + 1):
        seconds = gen + actor + 1 + (3 if step == 1 else 0)
        print(json.dumps({
            "simulation": True, "step": step, "actor/pg_loss": -0.01, "actor/kl_loss": 0.003,
            "critic/rewards/mean": reward, "timing_s/reward": 0.25,
            "timing_s/gen": gen, "timing_s/update_actor": actor,
            "perf/time_per_step": seconds, "perf/total_num_tokens": 12000,
            "perf/throughput": 12000 / seconds / devices,
        }))


if __name__ == "__main__":
    main()

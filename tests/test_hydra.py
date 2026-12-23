"""Optional CPU integration checks for an unpacked veRL v0.10.0 + hydra-core.

VERL_SRC=/path/to/verl python3 -m unittest discover -s tests -p test_hydra.py
"""

import contextlib
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from verl_rsi.metrics import parse_lines


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "grpo_megatron_sglang.sh"


@unittest.skipUnless(os.environ.get("VERL_SRC"), "set VERL_SRC to a trusted veRL v0.10.0 checkout")
class VeRLIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.repo = Path(os.environ["VERL_SRC"]).resolve()

    def test_hydra_composition(self):
        from hydra import compose, initialize_config_dir

        config_dir = self.repo / "verl/trainer/config"
        with tempfile.TemporaryDirectory() as tmp:
            # Capture the exact argv created by the recipe without starting torch/Ray.
            capture = Path(tmp) / "capture"
            capture.write_text('#!/bin/bash\nprintf "%s\\0" "$@"\n')
            capture.chmod(0o700)
            model = Path(tmp) / "local model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            train = Path(tmp) / "train.parquet"
            val = Path(tmp) / "val.parquet"
            train.touch()
            val.touch()
            env = {k: v for k, v in os.environ.items() if not k.startswith("VRSI_")}
            env.update(
                MODEL_PATH=str(model), TRAIN_FILE=str(train), VAL_FILE=str(val),
                VERL_RSI_OUTPUT_DIR=tmp, CUDA_VISIBLE_DEVICES="0,1", GPUS_PER_NODE="2",
                TOTAL_STEPS="5", VRSI_PYTHON=str(capture), TRAIN_BATCH_SIZE="8", ROLLOUT_N="4",
            )
            overrides = dict(VRSI_MEMORY="0.45", VRSI_MAX_SEQS="128",
                             VRSI_ACTOR_TOKENS="8192", VRSI_LOGPROB_TOKENS="4096")
            for knobs, expected in [({}, (0.5, 256, 16384, 16384)), (overrides, (0.45, 128, 8192, 4096))]:
                with self.subTest(knobs=knobs), patch.dict(os.environ, env | knobs, clear=True):
                    raw = subprocess.check_output(["bash", str(SCRIPT)], cwd=self.repo, timeout=10)
                    args = raw.decode().rstrip("\0").split("\0")
                    self.assertEqual(args[:2], ["-m", "verl.trainer.main_ppo"])
                    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
                        cfg = compose(config_name="ppo_trainer", overrides=args[2:], return_hydra_config=True)
                    ref, actor, rollout = cfg.actor_rollout_ref.ref, cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.rollout
                    self.assertEqual((cfg.algorithm.adv_estimator, actor.strategy, ref.strategy, rollout.name),
                                     ("grpo", "megatron", "megatron", "sglang"))
                    self.assertTrue(actor.use_kl_loss)
                    self.assertTrue(actor.use_dynamic_bsz)
                    self.assertTrue(rollout.log_prob_use_dynamic_bsz)
                    self.assertTrue(ref.log_prob_use_dynamic_bsz)
                    self.assertEqual((rollout.gpu_memory_utilization, rollout.max_num_seqs,
                                      actor.ppo_max_token_len_per_gpu, rollout.log_prob_max_token_len_per_gpu), expected)
                    self.assertEqual(ref.log_prob_max_token_len_per_gpu, expected[-1])
                    self.assertEqual(cfg.actor_rollout_ref.model.path, str(model))
                    self.assertEqual((cfg.data.train_files, cfg.data.val_files), (str(train), str(val)))
                    self.assertEqual(cfg.trainer.default_local_dir, tmp + "/checkpoints")
                    self.assertEqual(cfg.hydra.run.dir, tmp + "/hydra")
                    self.assertFalse(cfg.hydra.job.chdir)
                    self.assertEqual(cfg.trainer.logger, ["console"])
                    self.assertEqual((cfg.trainer.n_gpus_per_node, cfg.trainer.total_training_steps), (2, 5))
                    self.assertEqual(cfg.trainer.resume_mode, "disable")

    def test_console_log_roundtrip(self):
        # Exercise the actual veRL console formatter with representative metrics.
        # Only the distributed logger helpers in this module use torch.
        logger_file = self.repo / "verl/utils/logger/aggregate_logger.py"
        with patch.dict(sys.modules, {"torch": object()}):
            logger = runpy.run_path(str(logger_file))["LocalLogger"]()
        sample = {
            "training/global_step": 1, "actor/pg_loss": -0.012, "actor/kl_loss": 0.003,
            "critic/rewards/mean": 0.5, "perf/total_num_tokens": 4096,
            "timing_s/step": 2.0, "perf/time_per_step": 2.0, "perf/throughput": 1024.0,
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            logger.log(data=sample, step=1)
        self.assertEqual(parse_lines(out.getvalue().splitlines()), {
            1: dict(loss=-0.012, kl=0.003, reward=0.5, tokens=4096, step_time_s=2.0, throughput=1024)
        })

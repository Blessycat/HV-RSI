"""Offline contracts for Ascend routing. The trainer below contains only CPU fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_campaign
from verl_rsi import recipe
from verl_rsi.__main__ import dispatch, parser
from verl_rsi.devices import validate_npus
from verl_rsi.gate import ROOT, git
from verl_rsi.observability import status
from verl_rsi.planning import check_scope


NPU_ENV = """
assert os.environ["VRSI_DEVICE"] == "npu"
assert os.environ["VERL_PLATFORM"] == "huawei"
assert os.environ["ASCEND_VISIBLE_DEVICES"] == "4,5"
assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
assert os.environ["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] == "1"
assert os.environ["HCCL_CONNECT_TIMEOUT"] == "1500"
assert "CUDA_VISIBLE_DEVICES" not in os.environ and "CUDA_DEVICE_MAX_CONNECTIONS" not in os.environ
assert "trainer.device=npu" in sys.argv and "trainer.n_gpus_per_node=2" in sys.argv
assert "actor_rollout_ref.actor.use_torch_compile=false" in sys.argv
assert ("+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=ascend" in sys.argv) == (backend == "sglang")
assert Path(os.environ["MEGATRON_CONFIG_LOCK_DIR"]).parent == Path(os.environ["VERL_RSI_OUTPUT_DIR"])
"""


class Ascend(unittest.TestCase):
    setUp = test_campaign.Campaign.setUp

    def add_version(self):
        directory = self.repo / "verl/version"
        directory.mkdir()
        (directory / "version").write_text("0.10.0.dev\n")
        path = self.repo / "verl/trainer/main_ppo.py"
        path.write_text(test_campaign.TRAINER.replace("assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,3'", NPU_ENV))
        git(self.repo, "add", ".")
        git(self.repo, "-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qm", "fixture")

    def test_ascend_all_gates_use_same_mask(self):
        self.add_version()
        out = self.root / "out"
        for backend in ("sglang", "vllm"):
            env = dict(HOME=str(self.root), PATH=os.environ["PATH"], CUDA_VISIBLE_DEVICES="5",
                       ASCEND_VISIBLE_DEVICES="4,5", ASCEND_RT_VISIBLE_DEVICES="0,1",
                       CUDA_DEVICE_MAX_CONNECTIONS="1", MODEL_PATH=str(self.root), TEST_CASE="good",
                       TEST_BACKEND=backend, TRAIN_FILE=str(self.root / "data.parquet"),
                       VAL_FILE=str(self.root / "data.parquet"))
            command = [sys.executable, "-B", "-m", "verl_rsi", "run", "--agent", "grid", "--fixed-workflow",
                       "--rollout-backend", backend, "--npus", "0,1", "--verl", str(self.repo), "--out", str(out),
                       "--steps", "3", "--probe-steps", "2"]
            result = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True, timeout=50)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            run = Path(summary["run"])
            self.assertEqual(summary["device"], "npu")
            self.assertEqual(status(run)["device"], "npu")
            settings = list((run / "trials").glob("*/settings.json"))
            self.assertEqual(len(settings), 4)
            for path in settings + [run / "baseline.json"]:
                info = json.loads(path.read_text())
                self.assertEqual((info["device"], info["device_ids"]), ("npu", "0,1"))
            self.assertTrue((out / f"experience_bank.npu.{backend}.json").is_file())
            self.assertFalse((out / "experience_bank.json").exists())

    def test_npu_preflight_uses_only_ascend_dependencies(self):
        self.add_version()
        path = self.root / "npu.yaml"
        path.write_text('verl: "./test verl"\nnpus: "0"\nagent: grid\n')
        modules = self.root / "modules"
        for name in ("torch", "torch_npu", "mindspeed", "megatron/core", "megatron/bridge", "ray", "hydra",
                     "transformers", "pyarrow", "transfer_queue", "tensordict", "torchdata", "sglang", "sgl_kernel_npu"):
            p = modules / name
            p.mkdir(parents=True)
            (p / "__init__.py").write_text("raise AssertionError('do not import')")
        env = dict(PATH=os.environ["PATH"], MODEL_PATH=str(self.root), TRAIN_FILE=str(self.root / "data.parquet"),
                   VAL_FILE=str(self.root / "data.parquet"), VRSI_TRAIN_PYTHONPATH=str(modules))
        with patch.dict(os.environ, env, clear=True), patch("verl_rsi.preflight._editable", return_value=False):
            def preflight():
                return dispatch(parser().parse_args(["up", str(path), "--check-only"]))
            self.assertTrue(preflight()["accepted"])
            (modules / "torch_npu").rename(modules / "other")
            report = preflight()
            self.assertFalse(report["accepted"])
            self.assertIn("torch_npu", next(c["detail"] for c in report["checks"] if not c["ok"]))
        path.write_text(path.read_text() + 'gpus: "0"\n')
        with self.assertRaises(ValueError):
            recipe.arguments(path)

    def test_ascend_ids_and_source_scopes(self):
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1"):
            dst = self.root / "recipe.yaml"
            dispatch(parser().parse_args(["init", "--npus", "0,1", str(dst)]))
            self.assertIn('npus: "0,1"', dst.read_text())
            self.assertNotIn("gpus:", dst.read_text())
            validate_npus("0")
            for ids in ("1", "1,0", "0,0", "0,1,2,3"):
                with self.assertRaises(ValueError):
                    validate_npus(ids)
        cfg = {"device": "npu", "rollout_backend": "sglang", "allow_source_edits": True}
        paths = ["verl/workers/engine/mindspeed/transformer_impl.py"]
        self.assertTrue(check_scope(cfg, "explore_1", paths))
        self.assertFalse(check_scope(cfg, "explore_0", paths))
        self.assertFalse(check_scope(cfg | {"device": "cuda"}, "explore_1", paths))

    def test_wrapper_rejects_shadow_device_before_download(self):
        for name in ("git", "npu-smi"):
            executable = self.root / name
            executable.write_text('#!/bin/bash\ntouch "$HOME/unexpected"\nexit 3\n')
            executable.chmod(0o700)
        script = ROOT / "examples/ascend_grpo.sh"
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", HOME=str(self.root), HV_NPUS="0,1",
                   ASCEND_RT_VISIBLE_DEVICES="0", HV_RSI_WORK=str(self.root / "cloud"))
        result = subprocess.run(["bash", str(script), "prepare"], env=env, capture_output=True, text=True, timeout=10)
        self.assertIn("conflict", result.stderr)
        self.assertFalse((self.root / "unexpected").exists())
        self.assertFalse((self.root / "cloud").exists())

"""Checks use temporary package and Git metadata only."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from verl_rsi import preflight
from verl_rsi.__main__ import parser, dispatch
from verl_rsi.score import Policy


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        self.repo = repo = root / "test verl"
        (repo / "verl/trainer").mkdir(parents=True)
        (repo / "verl/__init__.py").touch()
        (repo / "verl/trainer/main_ppo.py").write_text("raise AssertionError('training started')")
        for command in (["init", "-q"], ["add", "."], ["-c", "user.email=test@localhost", "-c",
                          "user.name=fixture", "-c", "commit.gpgSign=false", "commit", "-qm", "fixture"]):
            subprocess.run(["git", "-C", str(repo), *command], check=True)
        (root / "config.json").touch()
        (root / "data.parquet").touch()
        packages = root / "packages"
        for name in ("torch", "ray", "hydra", "transformers", "pyarrow", "megatron/core", "megatron/bridge",
                     "transfer_queue", "torchdata", "tensordict", "transformer_engine", "flash_attn", "sglang"):
            path = packages / name
            path.mkdir(parents=True)
            (path / "__init__.py").write_text("raise AssertionError('training package imported')")
        env = patch.dict(os.environ, MODEL_PATH=str(root), TRAIN_FILE=str(root / "data.parquet"),
                         VAL_FILE=str(root / "data.parquet"), VRSI_TRAIN_PYTHONPATH=str(packages),
                         OPENAI_API_KEY="secret-must-not-appear", CODEX_API_KEY="", CODEX_ENDPOINT_STYLE="chat_completions",
                         CODEX_BASE_URL="", OPENAI_BASE_URL="", TRAIN_BATCH_SIZE="8", ROLLOUT_N="4")
        env.start()
        self.addCleanup(env.stop)
        self.args = parser().parse_args(["run", "--gpus", "0,1", "--verl", str(repo), "--out", str(root / "out"),
                                         "--agent", "openai", "--model", "test"])

    def report(self, baseline_only=False):
        # Ensure results do not depend on the developer's installed packages.
        with patch.object(preflight.sys, "path", []):
            result = preflight.check(self.args, Policy(2), baseline_only=baseline_only)
        self.assertNotIn("secret-must-not-appear", json.dumps(result))
        self.assertFalse(self.args.out.exists())
        return result

    def test_static_only_checks_the_requested_backend(self):
        index = (self.repo / ".git/index").stat().st_mtime_ns
        self.assertTrue(self.report()["accepted"])
        self.assertEqual(index, (self.repo / ".git/index").stat().st_mtime_ns)
        self.args.rollout_backend = "vllm"
        result = self.report()
        self.assertFalse(result["accepted"])
        self.assertIn("vllm", next(c["detail"] for c in result["checks"] if not c["ok"]))

    def test_multiple_problems_and_no_secret_echo(self):
        (self.repo / "extra").touch()
        self.args.probe_steps = 1
        self.args.out = self.repo / "runs"
        with patch.dict(os.environ, TRAIN_FILE="relative.parquet", MODEL_PATH="", ROLLOUT_N="nan",
                        OPENAI_BASE_URL="https://example.org/v1?key=secret-must-not-appear"):
            result = self.report()
        self.assertFalse(result["accepted"])
        self.assertEqual({c["name"] for c in result["checks"] if not c["ok"]},
                         {"verl", "TRAIN_FILE", "MODEL_PATH", "batch", "budget", "out", "agent"})

    def test_baseline_does_not_require_an_agent(self):
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            self.assertFalse(self.report()["accepted"])
            result = self.report(baseline_only=True)
            self.assertTrue(result["accepted"])
            self.assertNotIn("agent", {c["name"] for c in result["checks"]})

    def test_cloud_preflight_is_keyless_and_never_launches(self):
        flags = ["--verl", str(self.repo), "--out", str(self.root / "out"), "--gpus", "0", "--check-only"]
        with patch.object(preflight.sys, "path", []), patch.dict(os.environ, OPENAI_API_KEY=""):
            self.assertTrue(dispatch(parser().parse_args(["baseline", *flags]))["accepted"])
            grid = ["run", *flags, "--agent", "grid"]
            self.assertTrue(dispatch(parser().parse_args(grid))["accepted"])
            self.assertFalse(dispatch(parser().parse_args(grid + ["--rounds", "2"]))["accepted"])
            (self.root / "packages/transfer_queue").rename(self.root / "hidden")
            report = dispatch(parser().parse_args(grid))
            self.assertFalse(report["accepted"])
            self.assertIn("transfer_queue", next(c["detail"] for c in report["checks"] if not c["ok"]))
        self.assertFalse((self.root / "out").exists())

    def test_recipe_preflight_uses_normal_parser_without_launch(self):
        path = self.root / "job.yaml"
        path.write_text('verl: "./test verl"\nout: ./out\ngpus: "2,3"\nagent: openai\nmodel: test\n')
        args = ["up", str(path), "--check-only"]
        with patch.object(preflight.sys, "path", []), patch.dict(os.environ, OPENAI_API_KEY=""):
            self.assertFalse(dispatch(parser().parse_args(args))["accepted"])
            result = dispatch(parser().parse_args([*args, "--baseline-only"]))
        self.assertTrue(result["accepted"])
        self.assertTrue(result["baseline_only"])
        self.assertFalse(self.args.out.exists())

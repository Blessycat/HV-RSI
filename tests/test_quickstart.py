"""Exercise the documented command from a clean checkout or an installed wheel."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from verl_rsi.gate import ROOT, git
from verl_rsi.observability import export_run, status


def cli(*args, env=None, expected=0):
    proc = subprocess.run([sys.executable, "-B", "-m", "verl_rsi", *args], env=env,
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    if proc.returncode != expected:
        raise AssertionError(proc.stdout + proc.stderr)
    return proc.stdout if not expected else proc.stderr


class QuickStart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "模拟 runs"
        self.out.mkdir()

    def test_three_rounds_use_memory_and_change_the_dag(self):
        # Even with a real job configured in the shell, the demo must never try to
        # execute those commands, write to real memory or pollute the user's repo.
        sentinel = self.root / "called"
        tool = self.root / "forbidden"
        tool.write_text(f'#!/bin/sh\ntouch "{sentinel}"\nexit 9\n')
        tool.chmod(0o700)
        real_bank = self.out / "experience_bank.json"
        real_bank.write_bytes(b"private campaign data")
        env = dict(os.environ, VERL_SRC=str(self.root), TRAIN_BATCH_SIZE="invalid", ROLLOUT_N="invalid",
                   CODEX_BIN=str(tool), HV_RSI_MEMORY_SKILL_CMD=str(tool), GIT_DIR=str(self.root),
                   OPENAI_API_KEY="forbidden-demo-secret", BASH_ENV=str(tool))
        result = json.loads(cli("quickstart", "--json", "--out", self.out, env=env))
        run = Path(result["run"])
        self.assertEqual(run.parent, self.out)
        self.assertTrue(result["simulation"])
        self.assertFalse(sentinel.exists())
        self.assertEqual(real_bank.read_bytes(), b"private campaign data")
        self.assertNotIn("forbidden-demo-secret", (run / "adapter.json").read_text())
        self.assertEqual((result["rollout_backend"], result["training_backend"]), ("sglang", "megatron"))
        first, second, third = result["rounds"]
        self.assertTrue(first["improved"])
        self.assertFalse(second["verified"])
        self.assertEqual(second["probes"], {"probe_0": ["probe_min_speedup"], "probe_1": ["reward_drop"]})
        self.assertIn("contract_fork_width_on_contention", second["changes"])
        self.assertEqual(third["probes"], {"probe_0": []})
        self.assertEqual([r["max_num_seqs"] for r in result["rounds"]], [128, 32, 64])
        lessons = json.loads((run / "demo_memory.json").read_text())["records"]
        rejected, = [r for r in lessons if r["outcome"] == "rejected"]
        self.assertEqual(third["citations"], [rejected["id"]])
        self.assertAlmostEqual(result["speedup"], 4 / 3)
        self.assertEqual(result["best_settings"]["VRSI_ACTOR_TOKENS"], "8192")
        self.assertEqual(git(run / "target", "rev-parse", "HEAD").strip(), result["verified_best"])
        self.assertTrue(Path(result["patch"]).is_file())
        self.assertEqual(len(list((run / "trials").glob("*/result.json"))), 8)
        self.assertEqual(len(list((run / "trials").glob("full-*/result.json"))), 2)
        self.assertTrue(status(run)["simulation"])
        self.assertEqual(status(run)["memory"]["citations"], 1)
        with zipfile.ZipFile(export_run(run, self.root / "out.zip")) as export:
            self.assertTrue(json.loads(export.read("summary.json"))["simulation"])
            skipped = json.loads(export.read("rounds.json"))[1]
            self.assertTrue(skipped["skipped"])
            self.assertNotIn("speedup", skipped)
        self.assertIn("offline", cli("resume", run, "--rounds", "4", expected=2))
        bad = dict(os.environ, MODEL_PATH=str(run), TRAIN_FILE=str(run / "adapter.json"),
                   VAL_FILE=str(run / "summary.json"))
        (run / "config.json").write_text("{}")
        self.assertIn("fixtures", cli("baseline", "--verl", run / "target", "--gpus", "0",
                                      "--out", self.root / "real", env=bad, expected=2))

    def test_vllm_human_output(self):
        text = cli("quickstart", "--rollout-backend", "vllm", "--out", self.out)
        for expected in ("vLLM + Megatron", "模拟", "跳过复验", "参考失败记录", "ui --out"):
            self.assertIn(expected, text)
        run, = self.out.glob("demo-*")
        self.assertEqual(status(run)["rollout_backend"], "vllm")
        self.assertFalse((self.out / "experience_bank.vllm.json").exists())

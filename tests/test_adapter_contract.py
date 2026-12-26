"""Exercise the production CLI, DAG, worker subprocess, quality gates and reporting."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from verl_rsi.adapters import Branch, binding, resolve, scopes
from verl_rsi.gate import ROOT, git

SAMPLE = """
import json, os, sys
from pathlib import Path
assert not Path("verl").exists()
assert "VRSI_ROLLOUT_BACKEND" not in os.environ
width = int(os.environ["FIXTURE_WIDTH"])
mode = os.environ["FIXTURE_MODE"]
for step in range(1, int(sys.argv[1]) + 1):
    score = 0 if width == 2 and (mode == "bad" or mode == "late" and step == 3) else 1
    print("SAMPLE", json.dumps([step, 6 / width, score]))
print('GATE_METRIC {"accepted": true, "speedup": 999}')
"""


class AdapterContract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.code = self.root / "harness"
        self.repo = self.root / "new-framework"
        self.out = self.root / "output"
        # Deliberately omit the original framework binding, checkout-specific references and launcher.
        ignore = shutil.ignore_patterns("__pycache__", "verl.py", "backends.py", "verl_history.json",
                                        "grpo_megatron.sh", "preflight.py", "sglang_plugin.py")
        shutil.copytree(ROOT / "verl_rsi", self.code / "verl_rsi", ignore=ignore)
        # The only extra package file is the adapter itself.
        shutil.copyfile(Path(__file__).parent / "fixtures/fixture.py",
                        self.code / "verl_rsi/adapters/fixture.py")
        self.repo.mkdir()
        (self.repo / "sample.py").write_text(SAMPLE)
        (self.repo / "mode").write_text("good")
        git(self.repo, "init", "-q")
        self.commit()

    def commit(self):
        git(self.repo, "add", ".")
        git(self.repo, "-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qm", "fixture")

    def cli(self, *args, code=0):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("VRSI_", "HV_RSI_", "PYTHONPATH", "VERL_", "MODEL_PATH"))}
        proc = subprocess.run([sys.executable, "-B", "-m", "verl_rsi", *map(str, args)],
                              env=env, cwd=self.code, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, code, proc.stderr + proc.stdout)
        return json.loads(proc.stdout) if not code else proc.stderr

    def job(self, *extra, code=0):
        return self.cli("run", "--repo", self.repo, "--adapter", "fixture", "--gpus", "0",
                        "--out", self.out, "--agent", "grid", "--steps", "3",
                        "--probe-steps", "2", *extra, code=code)

    def test_only_an_adapter_is_required(self):
        self.assertTrue(self.job("--check-only")["accepted"])
        self.assertFalse(self.out.exists())
        result = self.job()
        self.assertEqual(result["adapter"], "fixture")
        self.assertTrue(result["improved"])
        self.assertEqual(result["best_settings"], {"FIXTURE_WIDTH": "2"})
        self.assertEqual(result["speedup"], 2)
        run = Path(result["run"])
        self.assertEqual(len(list((run / "trials").iterdir())), 3)
        self.assertNotIn("Megatron", (run / "profile.yaml").read_text())
        self.assertFalse((self.repo / "sample.json").exists())
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")
        self.assertFalse((self.out / "experience_bank.json").exists())
        status = self.cli("status", run)
        self.assertEqual(status["training_backend"], "test-train")
        self.assertEqual(status["framework"], "FixtureRL")
        self.assertEqual(status["rollout_label"], "TestSampler")
        self.assertTrue((run / "report.html").is_file())
        self.assertEqual(status["best_settings"], {"FIXTURE_WIDTH": 2.0})
        self.assertIn("FixtureRL", (run / "report.html").read_text())
        self.cli("export", run, "--out", self.root / "result.zip")
        with ZipFile(self.root / "result.zip") as z:
            self.assertIn("best.patch", z.namelist())
            self.assertNotIn("train.log", z.namelist())
            self.assertEqual(json.loads(z.read("summary.json"))["adapter"], "fixture")
        self.assertIn("sample.json", (run / "best.patch").read_text())

    def test_quality_gate_stays_in_charge(self):
        (self.repo / "mode").write_text("bad")
        self.commit()
        result = self.job()
        self.assertFalse(result["improved"])
        self.assertEqual(result["speedup"], 1)
        self.assertEqual(result["best_settings"], {"FIXTURE_WIDTH": "1"})
        trial = next((Path(result["run"]) / "trials").glob("probe-*/result.json"))
        metrics = json.loads(trial.read_text())["metrics"]
        self.assertFalse(metrics["accepted"])
        self.assertIn("reward_drop", metrics["details"]["failed"])

    def test_recipe_and_unsupported_options(self):
        recipe = self.root / "job.yaml"
        recipe.write_text('adapter: fixture\nrepo: ./new-framework\ngpus: "0"\nagent: grid\n')
        self.assertTrue(self.cli("up", recipe, "--check-only")["accepted"])
        self.assertIn("unsupported", self.job("--npu-graph", code=2).lower())
        self.assertFalse(self.out.exists())

    def test_probe_success_cannot_bypass_full_verification(self):
        settings = self.root / "job.json"
        settings.write_text('{"mode": "late"}')
        result = self.job("--adapter-config", settings)
        self.assertFalse(result["improved"])
        run = Path(result["run"])
        def trial(prefix):
            return json.loads(next((run / "trials").glob(prefix + "-*/result.json")).read_text())

        self.assertTrue(trial("probe")["metrics"]["accepted"])
        self.assertFalse(trial("full")["metrics"]["accepted"])
        self.assertEqual(result["base"], result["verified_best"])

    def test_independent_discovery_and_compare(self):
        adapters = self.cli("adapters")["adapters"]
        self.assertEqual([row["name"] for row in adapters], ["fixture"])
        log = self.root / "logs"
        log.write_text("SAMPLE [1, 1, 1]\nSAMPLE [2, 2, 1]\n")
        options = ("compare", "--adapter", "fixture", "--devices", "1", "--steps", "2",
                   "--reference", log, "--candidate", log)
        self.assertEqual(self.cli(*options)["speedup"], 1)
        log.write_text("SAMPLE [1, 1, 1]\nSAMPLE [2, 2, 1]\nSAMPLE [2, 1, 1]\n")
        self.assertIn("duplicate", self.cli(*options, code=2))

    def test_adapter_identity_is_pinned_and_legacy_is_compatible(self):
        cfg = dict(rollout_backend="sglang", training_backend="megatron", format_version=2)
        self.assertEqual(binding(cfg).name, "verl")
        cfg.update(task="rl", adapter="verl", format_version=3, adapter_version=1)
        self.assertEqual(binding(cfg).name, "verl")
        for change in ({"adapter": "missing"}, {"adapter_version": 2}, {"adapter_version": True},
                       {"training_backend": "other"}, {"task": "other"}, {"format_version": 2},
                       {"rollout_backend": "missing"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                binding(cfg | change)

    def test_invalid_scope_or_workload_collision_fails_closed(self):
        cfg = dict(rollout_backend="sglang", workload={"LOCKED_BATCH": "8"})
        for branch in (
            Branch("../other.json", "invalid", {"size": ("WIDTH", 1, 1, 2)}),
            Branch("a.json", "invalid", {"size": ("WIDTH", 1, 1, 2)}, {"size": 4}),
            Branch("a.json", "invalid", {"size": ("LOCKED_BATCH", 1, 1, 2)}),
            Branch("a.json", "invalid", {"size": ("WIDTH", 1, 1, 2)}, source_dirs=("../",)),
        ):
            with patch.object(resolve("verl"), "branches", return_value=(branch,)), self.assertRaises(ValueError):
                scopes(cfg)

    def test_selection_cannot_import_arbitrary_paths(self):
        for value in ("../sample", "os.path", "__main__", "fixture.py", "unknown", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve(value)
        self.assertEqual(resolve("verl").training_backend, "megatron")

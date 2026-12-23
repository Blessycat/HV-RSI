"""CPU checks for the single-GPU container script. No downloads or model runs."""
import importlib.util
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

from examples.cloud_inputs import inspect_split

SCRIPT = Path(__file__).resolve().parents[1] / "examples/cloud_grpo.sh"


class Cloud(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "cloud work"
        self.env = dict(HOME=str(self.root), PATH=f"{self.root}:/usr/bin:/bin", HV_RSI_WORK=str(self.work))

    def stub(self, name, script):
        path = self.root / name
        path.write_text("#!/bin/bash\n" + script + "\n")
        path.chmod(0o700)

    def invoke(self, mode, **env):
        return subprocess.run(["bash", str(SCRIPT), mode], env=self.env | env, cwd=self.root,
                              capture_output=True, text=True, timeout=10)

    def test_check_only_is_read_only(self):
        self.stub("nvidia-smi", 'echo 580.42.00')
        self.stub("uv", '[[ $1 == --version ]]')
        proc = self.invoke("check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Host checks only", proc.stdout)
        self.assertFalse(self.work.exists())

    def test_bad_host_or_missing_credentials_never_download(self):
        self.stub("git", 'touch "$HOME/contacted"; exit 1')
        self.stub("uv", 'touch "$HOME/contacted"; exit 1')
        self.stub("nvidia-smi", 'echo 550.0')
        for mode, env, message in [
                ("prepare", {}, "driver 580"),
                ("grid", {"CUDA_VISIBLE_DEVICES": "0,1"}, "one numeric"),
                ("tune", {}, "OPENAI_API_KEY"),
                ("prepare", {"HV_RSI_WORK": "./data"}, "absolute")]:
            result = self.invoke(mode, **env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)
        self.assertFalse((self.root / "contacted").exists())
        self.assertFalse(self.work.exists())

    def test_unprepared_grid_cannot_fall_back_to_demo(self):
        self.stub("nvidia-smi", "echo 580.42.00")
        self.stub("uv", "exit 0")
        self.stub("git", "exit 1")
        result = self.invoke("grid")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prepare first", result.stderr)
        self.assertFalse(self.work.exists())

    @unittest.skipUnless(os.getenv("VERL_SRC") and importlib.util.find_spec("pyarrow"),
                         "needs a trusted veRL checkout and PyArrow")
    def test_parquet_contract_with_verl_scorer(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        scorer = Path(os.environ["VERL_SRC"]) / "verl/utils/reward_score/gsm8k.py"
        compute = runpy.run_path(str(scorer))["compute_score"]
        # Test fixture only. prepare downloads the real data via veRL.
        path = self.root / "train.parquet"
        row = dict(data_source="openai/gsm8k", prompt=[dict(role="user", content="1+2? End with ####")],
                   reward_model=dict(style="rule", ground_truth="3"),
                   extra_info=dict(split="train", answer="#### 3"))
        pq.write_table(pa.Table.from_pylist([row] * 24), path)
        self.assertEqual(inspect_split(path, "train", compute)["rows"], 24)
        row["reward_model"]["ground_truth"] = "4"
        pq.write_table(pa.Table.from_pylist([row] * 24), path)
        with self.assertRaisesRegex(ValueError, "label"):
            inspect_split(path, "train", compute)

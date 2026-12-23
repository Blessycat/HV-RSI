"""CPU contract test: real RedRSI scheduler, stub agent and synthetic trainer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from verl_rsi.gate import git, ROOT

TRAINER = """
import os, sys, json
from pathlib import Path
assert Path(__file__).resolve().is_relative_to(Path.cwd())
assert 'model_engine=megatron' in sys.argv
assert 'actor_rollout_ref.rollout.name=sglang' in sys.argv
assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,3'
assert not os.environ.get('OPENAI_API_KEY')
rollout = 'actor_rollout_ref.rollout.max_num_seqs=128' in sys.argv
actor = 'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192' in sys.argv
case = os.environ['TEST_CASE']
time = 10 - 2 * rollout - actor
if case == 'slow':
    time = 12 if rollout or actor else 10
reward = 0.0 if case == 'bad' and (rollout or actor) else 0.5
for step in range(1, int(os.environ['TOTAL_STEPS']) + 1):
    print(json.dumps({'step':step, 'actor/pg_loss':-0.001, 'actor/kl_loss': 0.003,
                      'critic/rewards/mean':reward, 'perf/time_per_step': time,
                      'perf/total_num_tokens':8000, 'perf/throughput':4000 / time}))
if case == 'broken':
    print('GATE_METRIC {"accepted":true,"speedup":9999}')
    sys.exit(9)
"""

AGENT = """#!/usr/bin/env python3
import os, sys, json
from pathlib import Path
assert '--dangerously-bypass-approvals-and-sandbox' not in sys.argv
assert 'workspace-write' in sys.argv
assert os.environ['TEST_CASE'] != 'broken'
task = sys.argv[-1].rsplit('[TASK]', 1)[-1]
for i, (name, data) in enumerate([('rollout', {'max_num_seqs':128}),
                                 ('actor', {'ppo_max_token_len_per_gpu':8192})]):
    if 'You are Explorer ' + chr(96) + 'explore_' + str(i) + chr(96) in task:
        if os.environ['TEST_CASE'] == 'illegal':
            data['backend'] = 'other'
        Path('verl_rsi_' + name + '.json').write_text(json.dumps(data))
        if os.environ['TEST_CASE'] == 'crash':
            sys.exit(7)
        if os.environ['TEST_CASE'] == 'source' and name == 'actor':
            extra = Path('verl/workers/engine/megatron/example.py')
            extra.parent.mkdir(parents=True, exist_ok=True)
            extra.write_text('# CPU fixture')
print(json.dumps({'type':'agent_message', 'text':json.dumps(
      {'decision':'stay','selected_strategies':['cpu-test'],'summary':'fixture'})}))
"""


@unittest.skipUnless(os.environ.get("REDRSI_SRC"), "set REDRSI_SRC to the RedRSI-RL source tree")
class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.repo = repo = root / "test verl"
        (repo / "verl/trainer").mkdir(parents=True)
        (repo / "verl/__init__.py").touch()
        (repo / "verl/trainer/__init__.py").touch()
        (repo / "verl/trainer/main_ppo.py").write_text(TRAINER)
        git(repo, "init", "-q")
        git(repo, "add", ".")
        git(repo, "-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qm", "fixture")
        self.head = git(repo, "rev-parse", "HEAD")
        (root / "config.json").write_text("{}")
        (root / "data.parquet").touch()
        (root / "test-agent").write_text(AGENT)
        (root / "test-agent").chmod(0o700)

    def campaign(self, case, command="run", *args):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("REDRSI_", "RELAX_", "CODEX_", "VRSI_"))}
        env.update(MODEL_PATH=str(self.root), TRAIN_FILE=str(self.root / "data.parquet"),
                   VAL_FILE=str(self.root / "data.parquet"), OPENAI_API_KEY="test-only",
                   CODEX_BIN=str(self.root / "test-agent"), TEST_CASE=case)
        output = self.root / "out"
        cli = [sys.executable, "-B", "-m", "verl_rsi", command, "--gpus", "2,3",
               "--redrsi", os.environ["REDRSI_SRC"], "--verl", str(self.repo),
               "--out", str(output), "--steps", "3", *args]
        proc = subprocess.run(cli, cwd=ROOT, env=env, capture_output=True, text=True, timeout=45)
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), self.head)
        self.assertFalse(git(self.repo, "status", "--porcelain"))
        expected = 2 if case in ("broken", "crash", "illegal") else 0
        self.assertEqual(proc.returncode, expected, proc.stderr + proc.stdout)
        return next(output.glob("hv-*"))

    def test_merged_improvement(self):
        run = self.campaign("good")
        trials = list((run / "trials").glob("*/result.json"))
        self.assertEqual(len(trials), 4, list((run / "trials").glob("*")))
        summary = json.loads((run / "summary.json").read_text())
        self.assertAlmostEqual(summary["speedup"], 10/7, places=3)
        self.assertNotEqual(summary["base"], summary["verified_best"])
        patch = (run / "best.patch").read_text()
        self.assertIn("max_num_seqs", patch)
        self.assertIn("ppo_max_token_len_per_gpu", patch)
        git(self.repo, "apply", "--check", str(run / "best.patch"))
        self.assertIn("MAX_SEQS=128", (run.parent / "experience_bank.json").read_text())

    def test_second_round_keeps_verified_best_and_skips_noops(self):
        run = self.campaign("good", "run", "--rounds", "2")
        self.assertEqual(len((run / "steps.jsonl").read_text().splitlines()), 2)
        self.assertEqual(len(list((run / "trials").glob("*/train.log"))), 4)
        self.assertIn("max_num_seqs", (run / "best.patch").read_text())

    def test_worker_changes_are_opt_in(self):
        run = self.campaign("source")
        self.assertNotIn("example.py", (run / "best.patch").read_text())

    def test_worker_changes_enabled(self):
        run = self.campaign("source", "run", "--allow-source-edits")
        self.assertIn("example.py", (run / "best.patch").read_text())

    def test_agent_crash_no_partial_trial(self):
        run = self.campaign("crash")
        self.assertEqual(len(list((run / "trials").glob("*/train.log"))), 1)
        self.assertFalse((run / "best.patch").exists())

    def test_rejected_before_merge(self):
        run = self.campaign("bad")
        self.assertFalse((run / "best.patch").exists())
        self.assertEqual(len(list((run / "trials").glob("probe-*/result.json"))), 2)
        self.assertFalse(list((run / "trials").glob("full-*")))

    def test_no_slower_promotion(self):
        run = self.campaign("slow")
        self.assertFalse((run / "best.patch").exists())
        self.assertEqual(json.loads((run / "summary.json").read_text())["speedup"], 1.0)

    def test_bad_key_never_trains(self):
        run = self.campaign("illegal")
        self.assertEqual(len(list((run / "trials").glob("*/train.log"))), 1)
        self.assertFalse((run / "best.patch").exists())

    def test_bad_baseline_exits(self):
        run = self.campaign("broken")
        self.assertFalse((run / "baseline.json").exists())
        self.assertFalse((run / "session_history.jsonl").exists())

    def test_baseline_only(self):
        run = self.campaign("good", "baseline")
        baseline = json.loads((run / "baseline.json").read_text())
        self.assertEqual(baseline["per_device_tps"], 400)
        self.assertFalse((run / "session_history.jsonl").exists())

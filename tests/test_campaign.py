"""CPU contract test: in-tree scheduler, stub agent and synthetic trainer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from verl_rsi.gate import evaluate, git, ROOT


TRAINER = """
import os, sys, json
from pathlib import Path
assert Path(__file__).resolve().is_relative_to(Path.cwd())
assert [v for v in sys.argv if v.startswith('model_engine=')] == ['model_engine=megatron']
backend = os.environ['TEST_BACKEND']
assert [v for v in sys.argv if v.startswith('actor_rollout_ref.rollout.name=')] == [
    'actor_rollout_ref.rollout.name=' + backend]
assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,3'
assert not os.environ.get('OPENAI_API_KEY')
assert not os.environ.get('HV_RSI_MEMORY_SKILL_TOKEN')
rollout = 'actor_rollout_ref.rollout.max_num_seqs=128' in sys.argv
actor = 'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192' in sys.argv
case = os.environ['TEST_CASE']
time = 10 - 2 * rollout - actor
if case == 'slow':
    time = 12 if rollout or actor else 10
reward = 0.0 if case == 'bad' and (rollout or actor) else 0.5
for step in range(1, int(os.environ['TOTAL_STEPS']) + 1):
    if case == 'prefix' and step == 3:
        time *= 3
    print(json.dumps({'step':step, 'actor/pg_loss':-0.001, 'actor/kl_loss': 0.003,
                      'critic/rewards/mean':reward, 'perf/time_per_step': time,
                      'timing_s/gen':time * 0.6, 'timing_s/update_actor':time * 0.2,
                      'perf/total_num_tokens':8000, 'perf/throughput':4000 / time}))
if case == 'broken':
    print('GATE_METRIC {"accepted":true,"speedup":9999}')
    sys.exit(9)
"""

AGENT = """#!/usr/bin/env python3
import os, sys, json
from pathlib import Path
assert '--dangerously-bypass-approvals-and-sandbox' not in sys.argv
assert os.environ['TEST_CASE'] != 'broken'
task = sys.argv[-1].rsplit('[TASK]', 1)[-1]
assert ('workspace-write' if 'You are Explorer ' in task else 'read-only') in sys.argv
backend = os.environ['TEST_BACKEND']
for i, (name, data) in enumerate([('rollout', {'max_num_seqs':128}),
                                 ('actor', {'ppo_max_token_len_per_gpu':8192})]):
    if 'You are Explorer ' + chr(96) + 'explore_' + str(i) + chr(96) in task:
        assert f'({backend} + megatron)' in task.lower()
        if os.environ['TEST_CASE'] == 'illegal':
            data['backend'] = 'other'
        Path('verl_rsi_' + name + '.json').write_text(json.dumps(data))
        if os.environ['TEST_CASE'] == 'crash':
            sys.exit(7)
        if os.environ['TEST_CASE'] == 'source' and name == 'actor':
            extra = Path('verl/workers/engine/megatron/example.py')
            extra.parent.mkdir(parents=True, exist_ok=True)
            extra.write_text('# CPU fixture')
        if os.environ['TEST_CASE'] in ('right_dir', 'wrong_dir') and name == 'rollout':
            assert f'verl/workers/rollout/{backend}_rollout/' in task
            other = 'vllm' if backend == 'sglang' else 'sglang'
            engine = backend if os.environ['TEST_CASE'] == 'right_dir' else other
            source = Path(f'verl/workers/rollout/{engine}_rollout/example.py')
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text('# CPU fixture')
print(json.dumps({'type':'agent_message', 'text':json.dumps(
      {'decision':'stay','selected_strategies':['cpu-test'],'summary':'fixture'})}))
"""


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
               if not k.startswith(("HV_RSI_", "CODEX_", "VRSI_"))}
        backend = args[args.index("--rollout-backend") + 1] if "--rollout-backend" in args else "sglang"
        env.update(TEST_BACKEND=backend, VRSI_ROLLOUT_BACKEND="vllm" if backend == "sglang" else "sglang",
                   MODEL_PATH=str(self.root), TRAIN_FILE=str(self.root / "data.parquet"),
                   VAL_FILE=str(self.root / "data.parquet"), OPENAI_API_KEY="test-only", HV_RSI_MEMORY_SKILL_TOKEN="example",
                   CODEX_BIN=str(self.root / "test-agent"), TEST_CASE=case)
        output = self.root / "out"
        before = set(output.glob("hv-*"))
        cli = [sys.executable, "-B", "-m", "verl_rsi", command, "--gpus", "2,3",
               "--verl", str(self.repo),
               "--out", str(output), "--steps", "3", *args]
        proc = subprocess.run(cli, cwd=ROOT, env=env, capture_output=True, text=True, timeout=45)
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), self.head)
        self.assertFalse(git(self.repo, "status", "--porcelain"))
        expected = 2 if case in ("broken", "crash", "illegal") else 0
        self.assertEqual(proc.returncode, expected, proc.stderr + proc.stdout)
        run, = set(output.glob("hv-*")) - before
        return run

    def test_explicit_ve_rl_binding_and_revision_guard(self):
        run = self.campaign("good", "run", "--adapter", "verl", "--rounds", "2", "--pause-after", "1")
        cfg = json.loads((run / "adapter.json").read_text())
        snapshot = json.loads((run / "checkpoint.json").read_text())
        baseline = json.loads((run / "baseline.json").read_text())
        self.assertEqual((cfg["task"], cfg["adapter"], cfg["adapter_version"]), ("rl", "verl", 1))
        self.assertEqual(baseline["adapter_version"], cfg["adapter_version"])
        before = set((run / "trials").iterdir())
        # Even matching snapshots may not silently bind to a different installed revision.
        snapshot["config"]["adapter_version"] = cfg["adapter_version"] = 2
        (run / "adapter.json").write_text(json.dumps(cfg))
        (run / "checkpoint.json").write_text(json.dumps(snapshot))
        self.assertIn("version", self.command("resume", run, expected=2))
        self.assertEqual(before, set((run / "trials").iterdir()))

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

    def test_backends_have_separate_runs_and_memory(self):
        first = self.campaign("good")
        old_memory = first.parent / "experience_bank.json"
        before = old_memory.read_bytes()
        second = self.campaign("good", "run", "--rollout-backend", "vllm")
        self.assertEqual(before, old_memory.read_bytes())
        self.assertIn("vLLM", (second.parent / "experience_bank.vllm.json").read_text())
        for run, backend in ((first, "sglang"), (second, "vllm")):
            trials = list((run / "trials").glob("*/settings.json"))
            self.assertEqual(len(trials), 4)
            for path in [*trials, run / "adapter.json", run / "baseline.json", run / "summary.json"]:
                record = json.loads(path.read_text())
                self.assertEqual(record["rollout_backend"], backend)
                self.assertEqual(record["training_backend"], "megatron")
            self.assertIn(backend + " rollout", (run / "profile.yaml").read_text().lower())

    def test_edit_scope_follows_selected_backend(self):
        for engine in ("vllm", "sglang"):
            for case in ("right_dir", "wrong_dir"):
                with self.subTest(engine=engine, case=case):
                    run = self.campaign(case, "run", "--allow-source-edits", "--rollout-backend", engine)
                    patch = (run / "best.patch").read_text()
                    self.assertIn("ppo_max_token_len_per_gpu", patch)
                    if case == "right_dir":
                        self.assertIn(f"{engine}_rollout/example.py", patch)
                    else:
                        self.assertNotIn("example.py", patch)
                        self.assertNotIn("max_num_seqs", patch)
                        self.assertEqual(len(list((run / "trials").glob("probe-*/train.log"))), 1)

    def test_vllm_baseline_only(self):
        run = self.campaign("good", "baseline", "--rollout-backend", "vllm")
        record = json.loads((run / "baseline.json").read_text())
        self.assertEqual(record["rollout_backend"], "vllm")
        self.assertEqual(record["training_backend"], "megatron")

    def test_mismatched_baseline_rejected_before_training(self):
        run = self.campaign("good", "baseline")
        baseline = json.loads((run / "baseline.json").read_text())
        env = dict(HV_RSI_TARGET=str(run / "target"),
                   VRSI_RUN_DIR=str(run), VRSI_ROLLOUT_BACKEND="sglang", CUDA_VISIBLE_DEVICES="2,3")
        with patch.dict(os.environ, env):
            for change in ({"rollout_backend": "vllm"}, {"training_backend": "fsdp"}):
                (run / "baseline.json").write_text(json.dumps(baseline | change))
                with self.assertRaisesRegex(ValueError, "candidate and baseline"):
                    evaluate(run / "worktrees/modified", "probe", "perf")
        self.assertFalse(list((run / "trials").glob("probe-*")))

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

    def command(self, action, run, *args, expected=0):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HV_RSI_", "CODEX_", "VRSI_"))}
        env.update(TEST_CASE="good", TEST_BACKEND="sglang", CODEX_BIN=str(self.root / "test-agent"))
        result = subprocess.run([sys.executable, "-B", "-m", "verl_rsi", action, str(run), *args],
                                env=env, cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stderr if expected else json.loads(result.stdout)

    def test_pause_direct_resume_and_export(self):
        from zipfile import ZipFile
        run = self.campaign("good", "run", "--rounds", "2", "--pause-after", "1")
        self.assertEqual(self.command("status", run)["status"], "paused")
        self.command("direct", run, "focus on rollout latency")
        before = (run / "baseline.json").read_bytes()
        self.assertEqual(self.command("resume", run)["status"], "completed")
        self.assertIn("focus on rollout latency", (run / "session_history.jsonl").read_text())
        self.assertEqual((run / "baseline.json").read_bytes(), before)
        self.assertEqual(len(list((run / "trials").glob("baseline-*"))), 1)
        self.assertEqual(self.command("status", run)["current_step"], 2)
        self.assertIn("larger total round budget", self.command("resume", run, expected=2))
        archive = self.command("export", run, "--out", str(self.root / "exported.zip"))
        with ZipFile(archive["archive"]) as z:
            self.assertIn("best.patch", z.namelist())
            self.assertNotIn("session_history.jsonl", z.namelist())
            self.assertEqual(len(json.loads(z.read("trials.json"))), 4)
        self.assertEqual(self.command("resume", run, "--rounds", "3")["status"], "completed")
        self.assertEqual(self.command("status", run)["current_step"], 3)

    def test_resume_checks_baseline_and_configuration(self):
        run = self.campaign("good", "run", "--rounds", "2", "--pause-after", "1")
        config = (run / "adapter.json").read_text()
        (run / "adapter.json").write_text(config.replace("sglang", "vllm"))
        self.assertIn("configuration differs", self.command("resume", run, expected=2))
        (run / "adapter.json").write_text(config)
        (run / "baseline.json").write_text("{}")
        self.assertIn("baseline changed", self.command("resume", run, expected=2))

    def test_short_probes_use_baseline_prefix(self):
        run = self.campaign("prefix", "run", "--probe-steps", "2")
        results = [json.loads(f.read_text()) for f in (run / "trials").glob("probe-*/result.json")]
        self.assertEqual(len(results), 2)
        self.assertTrue(all(len(r["stats"]["rows"]) == 2 for r in results))
        self.assertEqual(sorted(r["metrics"]["speedup"] for r in results), sorted([10/8, 10/9]))
        self.assertEqual(json.loads((run / "plan_001.json").read_text())["observations"]["largest_reported_phase"],
                         "gen")
        check, = (run / "trials").glob("full-*/result.json")
        self.assertEqual(len(json.loads(check.read_text())["stats"]["rows"]), 3)

    def test_short_slow_probes_pruned_before_merge(self):
        run = self.campaign("slow", "run", "--probe-steps", "2", "--probe-min-speedup", "0.9")
        self.assertFalse(list((run / "trials").glob("full-*")))
        results = [json.loads(f.read_text()) for f in (run / "trials").glob("probe-*/result.json")]
        self.assertEqual(len(results), 2)
        self.assertTrue(all("probe_min_speedup" in r["metrics"]["details"]["failed"] for r in results))

    def test_veto_after_full_validation(self):
        script = self.root / "quality.py"
        script.write_text("import os, sys\nfrom pathlib import Path\n"
                          "assert Path(os.environ['HV_RSI_RESULT']).is_file()\n"
                          "assert not os.environ.get('HV_RSI_MEMORY_SKILL_TOKEN')\n"
                          "sys.exit(1 if sys.argv[2:] == ['full', 'perf'] else 0)\n")
        run = self.campaign("good", "run", "--check", str(script))
        self.assertFalse((run / "best.patch").exists())
        result, = (run / "trials").glob("full-*/result.json")
        self.assertFalse(json.loads(result.read_text())["metrics"]["accepted"])
        self.assertEqual(self.command("status", run)["speedup"], 1.0)

    def test_pause_then_stop_preserves_best(self):
        run = self.campaign("good", "run", "--rounds", "2", "--pause-after", "1")
        self.command("stop", run)
        self.assertEqual(self.command("resume", run)["status"], "stopped")
        self.assertEqual(self.command("status", run)["current_step"], 1)
        self.assertTrue((run / "best.patch").exists())

    def test_recipe_baseline_and_run(self):
        recipe = self.root / "job.yaml"
        self.command("init", recipe)
        recipe.write_text(recipe.read_text().replace('gpus: "0,1"', 'gpus: "2,3"').replace("rounds: 3", "rounds: 1"))
        with patch.dict(os.environ, VERL_SRC=str(self.repo), MODEL_PATH=str(self.root),
                        TRAIN_FILE=str(self.root / "data.parquet"), VAL_FILE=str(self.root / "data.parquet")):
            base = self.command("up", recipe, "--baseline-only")
            best = self.command("up", recipe)
        self.assertNotEqual(base["run"], best["run"])
        self.assertEqual(Path(best["run"]).parent, self.root / "runs")
        self.assertEqual(best["rollout_backend"], "sglang")
        self.assertEqual(best["training_backend"], "megatron")
        self.assertTrue(best["improved"])

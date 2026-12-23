"""CPU contracts for the opt-in NPU rollout branches. No performance assertions."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_ascend
import test_campaign
from verl_rsi.__main__ import dispatch, parser
from verl_rsi.diagnostics import request_seed, workload_profile
from verl_rsi.gate import KNOBS, ROOT, git, knob_definitions, read_knobs
from verl_rsi.metrics import parse_lines
from verl_rsi.score import Policy, summarize


class Probes(unittest.TestCase):
    setUp = test_campaign.Campaign.setUp
    add_version = test_ascend.Ascend.add_version

    def test_knobs_require_opt_in_and_exact_type(self):
        cfg = dict(device="npu", verl_version="0.10.0", rollout_backend="sglang", npu_graph=True)
        path = self.repo / "verl_rsi_rollout.json"
        path.write_text('{"sglang_npu_graph":1}')
        self.assertEqual(read_knobs(self.repo, cfg)["VRSI_NPU_GRAPH"], "1")
        self.assertNotIn("sglang_npu_graph", KNOBS[path.name])
        with self.assertRaises(ValueError):
            read_knobs(self.repo)
        for key, value in (("device", "cuda"), ("rollout_backend", "vllm"), ("verl_version", "0.9.1")):
            with self.assertRaises(ValueError):
                knob_definitions(cfg | {key: value})
        for value in (True, "1", 2, -1, 1.0, None):
            path.write_text(json.dumps({"sglang_npu_graph": value}))
            with self.assertRaises(ValueError):
                read_knobs(self.repo, cfg)

    def test_sample_coordinates_are_stable_and_distinct(self):
        coordinates = [(42, step, prompt, sample) for step in range(1, 9)
                       for prompt in range(8) for sample in range(4)]
        ahead = [request_seed(*key) for key in coordinates]
        self.assertEqual(len(ahead), len(set(ahead)))
        self.assertEqual(ahead[::-1], [request_seed(*key) for key in reversed(coordinates)])
        with self.assertRaises(ValueError):
            request_seed(42, 1, 0, -1)

    def test_paired_dependencies_are_opt_in(self):
        from verl_rsi import preflight
        self.add_version()
        args = parser().parse_args(["run", "--agent", "grid", "--npus", "0,1",
                                    "--rollout-backend", "sglang", "--verl", str(self.repo),
                                    "--out", str(self.root / "jobs")])

        def packages():
            checks = preflight.check(args, Policy(2))["checks"]
            return next(c for c in checks if c["name"] == "packages")

        with patch.object(preflight, "_available", side_effect=lambda name, paths: not name.startswith("sglang.srt.")), \
                patch.object(preflight, "_editable", return_value=False):
            self.assertTrue(packages()["ok"])
            args.paired_sampling = True
            result = packages()
            self.assertFalse(result["ok"])
            self.assertIn("sglang.srt.plugins.hook_registry", result["detail"])
            self.assertIn("sglang.srt.sampling.sampling_batch_info", result["detail"])

    def test_npu_only(self):
        self.add_version()
        data = str(self.root / "data.parquet")
        with patch.dict(os.environ, MODEL_PATH=str(self.root), TRAIN_FILE=data, VAL_FILE=data):
            for mask, backend in (("--gpus", "sglang"), ("--npus", "vllm")):
                args = parser().parse_args(["run", "--agent", "grid", "--npu-graph", mask, "0,1",
                                            "--rollout-backend", backend, "--verl", str(self.repo),
                                            "--out", str(self.root / "jobs")])
                with self.assertRaisesRegex(ValueError, "NPU rollout probes"):
                    dispatch(args)
                self.assertFalse((self.root / "jobs").exists())

    def test_grid_fresh_cache_and_independent_verification(self):
        self.add_version()
        src = self.repo / "verl/trainer/main_ppo.py"
        src.write_text(src.read_text() + """
trial = Path(os.environ['VERL_RSI_OUTPUT_DIR'])
assert Path(os.environ['TRITON_CACHE_DIR']) == trial / 'triton_cache'
changed = not trial.name.startswith('baseline-')
if changed:
    snapshot = (trial.parent.parent / 'report.html').read_text()
    assert '"kind":"baseline"' in snapshot
    if trial.name.startswith('full-'):
        assert '"kind":"probe"' in snapshot
assert ('actor_rollout_ref.rollout.enforce_eager=false' in sys.argv) == changed
assert ('actor_rollout_ref.rollout.enforce_eager=true' in sys.argv) != changed
assert ('+actor_rollout_ref.rollout.engine_kwargs.sglang.disable_prefill_cuda_graph=true' in sys.argv) == changed
assert ('actor_rollout_ref.rollout.free_cache_engine=false' in sys.argv) == changed
assert ('trainer.v1.sampler.poll_interval=0.2' in sys.argv) == changed
assert not any('enable_deterministic_inference' in s for s in sys.argv)
from importlib.metadata import entry_points
from verl_rsi.seed_plugin import record
assert 'hv_rsi_sampling' in entry_points(group="sglang.srt.plugins").names
for step in range(1, int(os.environ['TOTAL_STEPS']) + 1):
    record('sent', (f'{step} {step * 100 + i}\\n' for i in range(32)))
    record('bound', (f'{step * 100 + i}\\n' for i in range(32)))
record('used', ['1\\n'])
assert any(s.endswith('paired_sampling.yaml') for s in sys.argv)
assert not any('global_profiler.steps' in s for s in sys.argv)
assert 'data.train_batch_size=8' in sys.argv and 'actor_rollout_ref.rollout.n=4' in sys.argv
assert 'data.max_response_length=512' in sys.argv and 'actor_rollout_ref.actor.megatron.seed=42' in sys.argv
""")
        git(self.repo, "-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qam", "fixture")
        data = str(self.root / "data.parquet")
        env = dict(PATH=os.environ["PATH"], HOME=str(self.root), ASCEND_VISIBLE_DEVICES="4,5",
                   MODEL_PATH=str(self.root), TEST_CASE="good", TEST_BACKEND="sglang", TRAIN_FILE=data,
                   VAL_FILE=data, VRSI_NPU_GRAPH="1", VRSI_NPU_FAST_POLL="1",
                   VRSI_NPU_RESIDENT="1", VRSI_PROFILE_START="32", VRSI_PROFILE_END="48")
        cmd = [sys.executable, "-B", "-m", "verl_rsi", "run", "--agent", "grid", "--npus", "0,1",
               "--verl", str(self.repo), "--steps", "3", "--probe-steps", "2", "--out", str(self.root / "jobs"),
               "--npu-graph", "--npu-fast-poll", "--npu-resident", "--paired-sampling"]
        done = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, timeout=50)
        self.assertEqual(done.returncode, 0, done.stderr)
        summary = json.loads(done.stdout)
        run = Path(summary["run"])
        self.assertEqual(summary["measured_candidates"], 2)
        self.assertFalse(summary["improved"])
        self.assertTrue((run / "report.html").is_file())
        plan = json.loads((run / "plan_001.json").read_text())
        self.assertEqual(plan["observations"]["profile"]["responses_per_step"], 32)
        self.assertEqual(list(json.loads(plan["plan_response"])), ["explore_0"])
        records = {f.parent.name.split("-")[0]: json.loads(f.read_text()) for f in (run / "trials").glob("*/result.json")}
        self.assertEqual({k: len(r["stats"]["rows"]) for k, r in records.items()}, {"baseline": 3, "probe": 2, "full": 3})
        self.assertTrue(all(r["metrics"]["eval_wall_s"] > 0 for r in records.values()))

    def test_nonfinite_gradient_is_not_hidden(self):
        with self.assertRaisesRegex(ValueError, "gradient norm"):
            parse_lines(["step:1 - actor/grad_norm:nan"])

    def test_profile_excludes_warmup_and_uses_measured_bounds(self):
        policy = Policy(2, 3, 1)
        data = parse_lines(["step:1 - global_seqlen/balanced_max:9000 - timing_s/gen:99",
                            "step:2 - global_seqlen/balanced_max:4000 - timing_s/gen:2 - timing_per_token_ms/gen:nan",
                            "step:3 - global_seqlen/balanced_max:4500 - timing_s/gen:4"])
        rows = [dict(row, step_time_s=5, tokens=100) for row in data.values()]
        self.assertNotIn("gen_ms_per_token", rows[1])
        result = workload_profile(summarize(rows, policy), {"TRAIN_BATCH_SIZE": "8", "ROLLOUT_N": "4"},
                                  policy, dict(VRSI_MAX_SEQS="32", VRSI_ACTOR_TOKENS="4096", VRSI_LOGPROB_TOKENS="8192"))
        self.assertTrue(result["actor_budget_below_rank_peak"])
        self.assertFalse(result["logprob_budget_below_rank_peak"])
        self.assertTrue(result["limit_covers_whole_batch"])
        self.assertEqual(result["phase_fraction"]["gen"], .6)
        self.assertEqual(result["step_tps_cv"], 0)

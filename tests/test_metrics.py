"""Synthetic examples matching veRL's LocalLogger and structured wrappers."""

import math
import unittest

from verl_rsi.metrics import parse_lines


class MetricsTest(unittest.TestCase):
    def test_ray_console(self):
        lines = [
            "Loading...\r\033[36m(TaskRunner pid=4242)\033[0m step:4 - actor/pg_loss:-1.234e-4"
            " - actor/kl_loss:0.01 - training/global_step:4 - critic/score/mean:0.9"
            " - critic/rewards/mean:np.float64(0.8) - timing_s/step:10.5"
            " - perf/total_num_tokens:np.int64(84000) - perf/time_per_step:10.5"
            " - perf/throughput:1000.0 [repeated 2x across cluster]\n"
        ]
        self.assertEqual(parse_lines(lines), {4: {
            "reward": 0.8, "loss": -1.234e-4, "kl": 0.01,
            "step_time_s": 10.5, "tokens": 84000.0, "throughput": 1000,
        }})

    def test_ignore_unrelated_logs(self):
        self.assertEqual(parse_lines([
            "timing_s/step:3 - perf/throughput:8",
            "step:0 - val-core/reward/mean:1 - val/actor/pg_loss:3",
            "step:2 - critic/score/mean:1 - actor/ppo_kl:0.3",
            "step:3 - perf/mfu/actor:19 - train/loss:2",
            '{"step":true,"actor/pg_loss":0}',
            "invalid json {x}",
        ]), {})

    def test_missing_metrics_are_not_fabricated(self):
        self.assertEqual(parse_lines(["step:7 - perf/time_per_step:4.5"]), {7: {"step_time_s": 4.5}})

    def test_json(self):
        self.assertEqual(parse_lines(iter([
            '(TaskRunner pid=4) {"step":3, "metrics":{"critic/rewards/mean":0.5,"actor/pg_loss":-0.2}}',
            '{"training/global_step":3, "perf/throughput":20}',
        ])), {3: {"reward": 0.5, "loss": -0.2, "throughput": 20}})

    def test_nonfinite_cannot_be_hidden_by_repeated_step(self):
        rows = parse_lines([
            "step:1 - actor/pg_loss:nan - critic/rewards/mean:-inf - perf/throughput:1.0",
            "step:1 - actor/pg_loss:0.01 - perf/throughput:inf",
            '{"step":2, "perf/throughput":null, "actor/pg_loss":false}',
            "step:3 - critic/rewards/mean:np.float64(bad)",
        ])
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(not math.isfinite(x) for row in rows.values() for x in row.values()))

    def test_repeated_step(self):
        lines = ["step:8 - perf/throughput:3"] * 2
        self.assertEqual(parse_lines(lines), {8: {"throughput": 3}})
        with self.assertRaisesRegex(ValueError, "conflicting throughput"):
            parse_lines(lines + ["step:8 - perf/throughput:4"])

    def test_inconsistent_input(self):
        with self.assertRaisesRegex(ValueError, "duplicate field"):
            parse_lines(['{"step":2,"actor/pg_loss":NaN,"actor/pg_loss":0.1}'])
        with self.assertRaisesRegex(ValueError, "inconsistent training step"):
            parse_lines(["step:8 - training/global_step:9 - perf/throughput:90"])

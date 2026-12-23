"""Gate invariants for short, colocated veRL GRPO runs."""

import tempfile
import unittest
from pathlib import Path

from verl_rsi.score import Policy, compare, measure


def line(step, *, tokens=4000, seconds=2, loss=-0.01, reward=0.6, kl=0.03):
    return (
        f"step:{step} - actor/pg_loss:{loss} - critic/rewards/mean:{reward} - actor/kl_loss:{kl}"
        f" - timing_s/step:{seconds} - perf/time_per_step:{seconds}"
        f" - perf/total_num_tokens:{tokens} - perf/throughput:{tokens / seconds / 4}"
    )


class ScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "console.log"
        self.policy = Policy(devices=4, steps=3, warmup=1)

    def read(self, *lines):
        self.log.write_text("\n".join(lines), encoding="utf-8")
        return measure(self.log, self.policy)

    def test_weighted_tps_and_warmup(self):
        # Deliberately out of order. Warmup still participates in numeric checks.
        result = self.read(line(3, tokens=6000, seconds=3), line(1, seconds=80), line(2, seconds=1))
        self.assertEqual(result["tokens"], 10000)
        self.assertEqual(result["step_time_s"], 2)
        self.assertEqual(result["tokens_per_s"], 2500)  # 10000 / 4, not mean(4000, 2000)
        self.assertEqual(result["per_device_tps"], 625)
        self.assertEqual([r["step_time_s"] for r in result["rows"]], [80, 1, 3])

    def test_wrong_or_partial_window(self):
        for steps in [(), (1, 3), (1, 2, 3, 4), (0, 1, 2), (2, 3, 4)]:
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                self.read(*(line(i) for i in steps))

    def test_zero_reward_baseline_is_flagged_without_faking_a_failure(self):
        stats = self.read(*(line(i, reward=0) for i in (1, 2, 3)))
        result = compare(stats, stats, self.policy)
        self.assertTrue(result["accepted"])
        self.assertIn("zero", result["details"]["warnings"][0])

    def test_reward_and_reward_timer_are_independent(self):
        rows = [line(i, reward=-0.25) for i in (1, 2, 3)]
        self.assertNotIn("reward", self.read(*rows)["phase_seconds"])
        timed = self.read(*(r + f" - timing_s/reward:{t}" for r, t in zip(rows, [5, 0.1, 0.3])))
        self.assertEqual(timed["phase_seconds"]["reward"], 0.2)
        self.assertEqual(timed["rows"][1]["reward"], -0.25)
        with self.assertRaisesRegex(ValueError, "timing"):
            self.read(*(r + " - timing_s/reward:-0.1" for r in rows))
        with self.assertRaisesRegex(ValueError, "reward"):
            self.read(*(r.replace("critic/rewards/mean", "timing_s/reward") for r in rows))

    def test_missing_nonfinite_and_invalid_metrics(self):
        for bad in [
            line(1).replace("actor/kl_loss", "actor/ppo_kl"),
            line(1, loss="nan"),
            line(1, reward="-inf"),
            line(1, kl="inf"),
            line(1, tokens=0),
            line(1, seconds=-1),
            line(1).replace("perf/throughput:500.0", "perf/throughput:2000.0"),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.read(bad, line(2), line(3))

    def test_fast_candidate_fails_on_each_guard(self):
        ref = self.read(line(1), line(2), line(3))
        for key, changes in [
            ("loss_tol", {"loss": 0.1}),
            ("loss_tol", {"loss": -0.1}),
            ("reward_drop", {"reward": 0.4}),
            ("kl_tol", {"kl": 0.0}),
            ("kl_tol", {"kl": 0.06}),
            ("token_drift", {"tokens": 5000}),
            ("token_drift", {"tokens": 3000}),
        ]:
            with self.subTest(changes=changes):
                trial = self.read(line(1), line(2, seconds=1, **changes), line(3, seconds=1))
                result = compare(ref, trial, self.policy)
                self.assertGreater(result["speedup"], 1)
                self.assertFalse(result["accepted"])
                self.assertFalse(result["parity_ok"])
                self.assertEqual(result["primary_score"], 0)
                self.assertEqual(result["details"]["failed"], [key])

    def test_bad_warmup_loss_rejects_trial(self):
        ref = self.read(line(1), line(2), line(3))
        trial = self.read(line(1, loss=1.0), line(2), line(3))
        self.assertFalse(compare(ref, trial, self.policy)["accepted"])

    def test_boundary_values_and_reward_improvement(self):
        ref = self.read(line(1), line(2), line(3))
        trial = self.read(
            line(1, reward=1),
            line(2, loss=0.04, reward=0.45, kl=0.05, seconds=1, tokens=4400),
            line(3, seconds=1, tokens=4400),
        )
        result = compare(ref, trial, self.policy)
        self.assertTrue(result["accepted"])
        self.assertAlmostEqual(result["speedup"], 2.2)
        self.assertEqual(result["primary_score"], result["speedup"])

    def test_invalid_policy(self):
        for options in [
            {"devices": 3}, {"steps": 1, "warmup": 1}, {"warmup": -1},
            {"kl_tol": -0.01}, {"loss_tol": float("nan")}, {"token_drift": float("inf")},
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                Policy(**{"devices": 4, **options})

"""CPU contract tests. Only the training process is a fixture."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import test_campaign
from verl_rsi.__main__ import dispatch, parser
from verl_rsi.runner import resume


class GridCampaign(unittest.TestCase):
    setUp = test_campaign.Campaign.setUp

    def run_grid(self, *opts):
        args = parser().parse_args(["run", "--agent", "grid", "--gpus", "2,3", "--verl", str(self.repo),
                                    "--out", str(self.root / "out"), "--steps", "3", "--probe-steps", "2", *opts])
        data = str(self.root / "data.parquet")
        with (patch.dict(os.environ, MODEL_PATH=str(self.root), TRAIN_FILE=data, VAL_FILE=data,
                         TEST_BACKEND="sglang", TEST_CASE="good", CODEX_MODEL="unused", OPENAI_API_KEY="",
                         HV_RSI_MEMORY_SKILL_URL="https://invalid.example"),
              patch("verl_rsi.core.controller.CodexClient", side_effect=AssertionError("unexpected LLM")),
              patch("verl_rsi.core.memory_bank.MemoryBank.query", side_effect=AssertionError("unexpected lookup"))):
            return dispatch(args)

    def test_grid_uses_measured_gates(self):
        result = self.run_grid()
        run = Path(result["run"])
        self.assertEqual(result["agent"], "grid")
        self.assertFalse(result.get("simulation"))
        self.assertFalse((run / "session_history.jsonl").exists())
        self.assertEqual(result["measured_candidates"], 3)
        self.assertFalse(result["improved"])  # Fixture gives identical timings to both settings.
        observed = set()
        for path in (run / "trials").glob("*/settings.json"):
            knobs = json.loads(path.read_text())["knobs"]
            observed.add((knobs["VRSI_MAX_SEQS"], knobs["VRSI_ACTOR_TOKENS"]))
            stats = json.loads(path.with_name("result.json").read_text())["stats"]
            self.assertEqual(len(stats["rows"]), 2 if path.parent.name.startswith("probe-") else 3)
        self.assertEqual(observed, {("256", "16384"), ("16", "16384"), ("256", "4096"), ("16", "4096")})
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            resume(run, 2)

    def test_grid_rejects_invalid_options_before_launch(self):
        for opts in [("--model", "unused"), ("--allow-source-edits",), ("--rounds", "2")]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.run_grid(*opts)
        self.assertFalse((self.root / "out").exists())

"""Exercise job configuration and persistent experience without model or GPU access."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from verl_rsi import recipe
from verl_rsi.__main__ import parser
from verl_rsi.core import yaml_lite
from verl_rsi.core.memory_bank import MemoryBank, REFERENCES


class RecipeAndMemory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.recipe = self.root / "job.yaml"
        self.bank = self.root / "experience_bank.json"
        env = patch.dict(os.environ, VERL_SRC=str(self.root / "verl"), HV_RSI_MEMORY_SKILL_URL="",
                         HV_RSI_MEMORY_SKILL_CMD="")
        env.start()
        self.addCleanup(env.stop)

    def test_bundled_recipe_both_parsers(self):
        recipe.init_recipe(self.recipe)
        with self.assertRaises(FileExistsError):
            recipe.init_recipe(self.recipe)
        for parser_impl in [yaml_lite._pyyaml, None]:
            with patch.object(yaml_lite, "_pyyaml", parser_impl):
                args = parser().parse_args(recipe.arguments(self.recipe))
                self.assertEqual(args.command, "run")
                self.assertEqual(args.out, self.root / "runs")
                self.assertEqual(args.verl, self.root / "verl")
                self.assertEqual((args.rollout_backend, args.probe_steps, args.steps), ("sglang", 3, 5))
                self.assertTrue(args.adaptive)
                baseline = parser().parse_args(recipe.arguments(self.recipe, baseline_only=True))
                self.assertEqual((baseline.command, baseline.steps, baseline.gpus), ("baseline", 5, "0,1"))

    def test_do_not_execute_arbitrary_recipe_fields(self):
        for key in ("cmd", "allow_source_edits", "check", "api_key"):
            self.recipe.write_text(f'verl: ./verl\ngpus: "2,3"\n{key}: true\n')
            with self.assertRaisesRegex(ValueError, "unsupported"):
                recipe.arguments(self.recipe)

    def test_references_are_independent_of_measured_lessons(self):
        before = REFERENCES.read_bytes()
        records = json.loads(before)["records"]
        self.assertEqual(len({r["id"] for r in records}), 274)
        first = MemoryBank(self.bank, self.root)
        for outcome in ("promoted", "rejected"):
            first.write_lesson(step=1, task_name="sglang Megatron", title="rollout sglang",
                               summary="throughput", outcome=outcome, tags=["sglang"])
        second = MemoryBank(self.bank, self.root)
        hits = second.query("sglang rollout", step=2, top_k=100)
        self.assertIn("promoted", [r["outcome"] for r in second._records])
        self.assertEqual(hits[0]["id"], second._records[1]["id"])
        self.assertTrue(all("vllm" not in h["tags"] or "sglang" in h["tags"] for h in hits))
        second.mark_cited(2, "plan_root", [hits[0]["id"]])
        events = [json.loads(s)["action"] for s in (self.root / "memory_audit.jsonl").read_text().splitlines()]
        self.assertEqual(events, ["write", "write", "query", "cite"])
        self.assertEqual(json.loads(self.bank.read_text())["count"], 2)
        self.assertEqual(before, REFERENCES.read_bytes())

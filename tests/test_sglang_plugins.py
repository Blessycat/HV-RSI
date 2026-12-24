"""Exercise SGLang boundaries without starting a runtime or importing a model."""
import asyncio
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from verl_rsi import seed_plugin
from verl_rsi.sglang_plugin import _start, _stop, prepare_trial


class Plugins(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_trial_entrypoint(self):
        env = {"SGLANG_PLUGINS": "existing"}
        location = Path(prepare_trial(self.root, env, "profiling"))
        self.assertEqual(env["SGLANG_PLUGINS"], "existing,hv_rsi_profiling")
        text = next(location.glob("*.dist-info/entry_points.txt")).read_text()
        self.assertIn("sglang_plugin:register_profile", text)
        self.assertNotIn("seed_plugin", text)
        with self.assertRaises(KeyError):
            prepare_trial(self.root, env, "../other")

    def test_profile_request_finite_window_stops_once(self):
        events = []

        async def modern(manager, req=None):
            events.append((req.start_step, req.num_steps))

        async def legacy(manager, **options):
            events.append(options["output_dir"])

        async def stop(manager):
            events.append("stop")

        m = SimpleNamespace()
        args = dict(output_dir="capture", start_step=24, num_steps=12)
        with patch.dict(sys.modules, {"sglang.srt.managers.io_struct": SimpleNamespace(ProfileReq=SimpleNamespace)}):
            asyncio.run(_start(modern, m, **args))
            asyncio.run(_stop(stop, m))
            asyncio.run(_start(legacy, m, **args))
            asyncio.run(_stop(stop, m))
        self.assertEqual(events, [(24, 12), "capture", "stop"])

    def test_paired_gate_requires_complete_matching_sets(self):
        def write(name, text):
            (self.root / ("streams-" + name + "-8.txt")).write_text(text)

        write("sent", "1 41\n1 42\n2 31\n2 32\n")
        with self.assertRaisesRegex(ValueError, "did not bind"):
            seed_plugin.verify_trial(self.root, 2, 2)
        write("bound", "32\n31\n42\n41\n")
        with self.assertRaisesRegex(ValueError, "no native"):
            seed_plugin.verify_trial(self.root, 2, 2)
        write("used", "1\n")
        ref = seed_plugin.verify_trial(self.root, 2, 2)
        write("sent", "1 42\n1 41\n")
        write("bound", "41\n42\n")
        self.assertEqual(seed_plugin.verify_trial(self.root, 1, 2, {"sampling_digests": ref}), ref[:1])
        with self.assertRaisesRegex(ValueError, "differ"):
            seed_plugin.verify_trial(self.root, 1, 2, {"sampling_digests": ref[::-1]})
        write("sent", "1 41\n1 41\n")
        with self.assertRaisesRegex(ValueError, "repeated"):
            seed_plugin.verify_trial(self.root, 1, 2)

    def test_request_binding_has_no_effect_on_engine_warmup(self):
        req = lambda seed: SimpleNamespace(sampling_params=SimpleNamespace(sampling_seed=seed))
        batch = SimpleNamespace(reqs=[req(None)], device="npu")
        info = SimpleNamespace(sampling_seed=None)
        torch = SimpleNamespace(int64="i64", tensor=lambda ids, dtype: SimpleNamespace(to=lambda *a, **kw: ids))
        with patch.dict(os.environ, VERL_RSI_OUTPUT_DIR=str(self.root)), patch.dict(sys.modules, torch=torch), \
                patch.object(seed_plugin, "_seen", set()), patch.object(seed_plugin, "_observed", False):
            seed_plugin._bind(info, None, batch, 100)
            self.assertIsNone(info.sampling_seed)
            self.assertEqual(list(self.root.iterdir()), [])
            batch.reqs.append(req(123))
            with self.assertRaisesRegex(ValueError, "explicit"):
                seed_plugin._bind(info, None, batch, 100)
            batch.reqs[0] = req(456)
            seed_plugin._bind(info, None, batch, 100)
            self.assertEqual(info.sampling_seed, [456, 123])
            seed_plugin._observe(None)
            seed_plugin._observe(None)
            marker = next(self.root.glob("streams-used-*.txt"))
            self.assertEqual(marker.read_text(), "1\n")

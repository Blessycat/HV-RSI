"""Exercise Ascend probe decisions on CPU with stand-ins, never real NPU metrics."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from examples import ascend_probe


class AscendProbe(unittest.TestCase):
    def setUp(self):
        self.engine = type("MindspeedEngineWithLMHead", (), {})
        self.registry = MagicMock()
        self.registry.get_engine_cls.return_value = self.engine
        self.torch = MagicMock(__version__="test")
        self.torch.npu.device_count.return_value = 2
        product = self.torch.ones.return_value.__matmul__.return_value
        product.device.type = "npu"
        product.dtype = self.torch.bfloat16
        product.__getitem__.return_value.item.return_value = 64
        self.modules = {
            "torch": self.torch,
            "torch_npu": SimpleNamespace(__version__="test"),
            "verl": SimpleNamespace(__version__="0.10.0.dev", __file__=str(Path.cwd() / "verl/__init__.py")),
            "verl.plugin.platform": SimpleNamespace(
                get_platform=lambda: SimpleNamespace(device_name="npu", vendor_name="huawei")),
            "verl.workers.engine": SimpleNamespace(EngineRegistry=self.registry),
            "verl.workers.engine.mindspeed.transformer_impl":
                SimpleNamespace(MindspeedEngineWithLMHead=self.engine, repatch=lambda: None),
            "verl.models.mcore.mbridge": SimpleNamespace(AutoBridge=object),
            "verl.models.mcore.bridge": SimpleNamespace(AutoBridge=object),
            "verl.utils.device": SimpleNamespace(is_support_ipc=MagicMock(return_value=True)),
        }
        for ctx in (patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="2,4", VERL_SRC=str(Path.cwd()),
                               VRSI_ROLLOUT_BACKEND="sglang", HV_VERL_VERSION="0.10.0"),
                    patch("builtins.print")):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.imports = []

        def package(name):
            self.imports.append(name)
            return self.modules.get(name, SimpleNamespace())

        ctx = patch.object(ascend_probe, "import_module", package)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_check_respects_runtime_mapping_without_a_checkout(self):
        ascend_probe.probe("check")
        self.assertEqual([call.kwargs["device"] for call in self.torch.ones.call_args_list], ["npu:0", "npu:1"])
        self.assertIn("sgl_kernel_npu", self.imports)
        self.assertNotIn("vllm_ascend", self.imports)
        self.assertNotIn("verl", self.imports)

    def test_device_mask_and_cpu_fallback_are_rejected(self):
        for mask in ("", "0,0", "0,1,2", "all", "0,1,"):
            with self.subTest(mask=mask), self.assertRaises((ValueError, RuntimeError)):
                ascend_probe._devices(mask)
        self.assertFalse(self.torch.ones.called)
        self.torch.ones.return_value.__matmul__.return_value.device.type = "cpu"
        with self.assertRaisesRegex(RuntimeError, "BF16"):
            ascend_probe.probe("check")

    def test_selected_engine_and_version_specific_bridge(self):
        for version, backend, bridge in [("0.9.1", "sglang", "mbridge"), ("0.10.0", "sglang", "bridge"),
                                         ("0.9.1", "vllm", "bridge"), ("0.10.0", "vllm", "bridge")]:
            self.imports.clear()
            self.modules["verl"].__version__ = version
            ipc = self.modules["verl.utils.device"].is_support_ipc
            ipc.reset_mock()
            with patch.dict(os.environ, HV_VERL_VERSION=version, VRSI_ROLLOUT_BACKEND=backend):
                ascend_probe.probe("prepare")
            self.registry.get_engine_cls.assert_called_with("language_model", "megatron")
            self.assertLess(self.imports.index("verl.workers.engine"),
                            self.imports.index("verl.models.mcore." + bridge))
            self.assertEqual("vllm_ascend" in self.imports, backend == "vllm")
            self.assertEqual(ipc.called, backend == "vllm")

    def test_wrong_checkout_or_engine_is_rejected(self):
        with patch.dict(os.environ, VERL_SRC=str(Path.cwd().parent)), self.assertRaisesRegex(RuntimeError, "veRL"):
            ascend_probe.probe("prepare")
        self.registry.get_engine_cls.return_value = object
        with self.assertRaisesRegex(RuntimeError, "Megatron engine"):
            ascend_probe.probe("prepare")

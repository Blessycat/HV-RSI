"""Probe a prebuilt Ascend training image without starting Ray or a training job."""
from importlib import import_module
import os
from pathlib import Path
import re
import sys


def _devices(mask):
    ids = mask.split(",")
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"0|[1-9][0-9]*", value) for value in ids):
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must list distinct numeric NPU IDs")
    torch = import_module("torch")
    torch_npu = import_module("torch_npu")
    if not torch.npu.is_available():
        raise RuntimeError("torch.npu is unavailable; check NPU passthrough, the driver and the CANN environment")
    count = torch.npu.device_count()
    if count != len(ids):
        raise RuntimeError(f"ASCEND_RT_VISIBLE_DEVICES={mask} requested {len(ids)} devices, torch.npu sees {count}")
    print(f"torch {torch.__version__}, torch_npu {torch_npu.__version__}, ASCEND_RT_VISIBLE_DEVICES={mask}")
    # The runtime mask remaps allocated IDs to logical ordinals starting at zero.
    for i in range(count):
        x = torch.ones((64, 64), dtype=torch.bfloat16, device=f"npu:{i}")
        y = x @ x
        if y.device.type != "npu" or y.dtype != torch.bfloat16 or y[0, 0].item() != 64:
            raise RuntimeError(f"BF16 NPU matrix multiplication failed on npu:{i}")
        print(f"npu:{i} {torch.npu.get_device_name(i)} BF16 matmul OK")


def _training_stack(version, backend):
    root = Path(os.environ["VERL_SRC"]).resolve(strict=True)
    verl = import_module("verl")
    # Upstream tag v0.10.0 has version 0.10.0.dev until the wheel is built.
    supported = ("0.10.0", "0.10.0.dev") if version == "0.10.0" else (version,)
    if Path(verl.__file__).resolve() != root / "verl/__init__.py" or verl.__version__ not in supported:
        raise RuntimeError(f"expected veRL {version} from {root}, found {verl.__version__} at {verl.__file__}")
    platform = import_module("verl.plugin.platform").get_platform()
    if platform.device_name != "npu" or platform.vendor_name != "huawei":
        raise RuntimeError("veRL must detect Ascend NPU; check VERL_PLATFORM=huawei")
    # Let veRL import MindSpeed before Megatron. Optional imports in its engine
    # registry can suppress ImportError, so verify the selected engine explicitly.
    registry = import_module("verl.workers.engine").EngineRegistry
    module = import_module("verl.workers.engine.mindspeed.transformer_impl")
    if not callable(module.repatch):
        raise RuntimeError("missing mindspeed.megatron_adaptor.repatch; check the MindSpeed / MegatronAdaptor install")
    engine = registry.get_engine_cls("language_model", "megatron")
    if engine is not module.MindspeedEngineWithLMHead:
        raise RuntimeError(f"unexpected veRL Megatron engine {engine}; check VERL_ENGINE_DEVICE and VERL_ENGINE_VENDOR")
    bridge = "mbridge" if (version, backend) == ("0.9.1", "sglang") else "bridge"
    auto_bridge = import_module(f"verl.models.mcore.{bridge}").AutoBridge
    print(f"veRL {version} from {root}, {engine.__name__}, {auto_bridge.__module__}.AutoBridge")


def probe(mode):
    backend = os.environ["VRSI_ROLLOUT_BACKEND"]
    version = os.environ["HV_VERL_VERSION"]
    if backend not in ("sglang", "vllm") or version not in ("0.10.0", "0.9.1"):
        raise ValueError(f"unsupported veRL {version} / {backend} combination")
    _devices(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    if mode == "prepare":
        _training_stack(version, backend)
    for name in ("ray", "hydra", "transfer_queue", "tensordict", "torchdata", "pyarrow", "transformers", "mindspeed"):
        import_module(name)
    rollout = import_module(backend)
    extension = "sgl_kernel_npu" if backend == "sglang" else "vllm_ascend"
    import_module(extension)
    print(f"{backend} {getattr(rollout, '__version__', '')} + {extension} imported")
    if mode == "prepare":
        if backend == "sglang":
            import_module("verl.workers.rollout.sglang_rollout.async_sglang_server")
        else:
            import_module("verl.workers.rollout.vllm_rollout.vllm_async_server")
            # veRL selects host shared memory when the NPU lacks device IPC.
            # A probe error is different: it would also prevent worker startup.
            try:
                ipc = import_module("verl.utils.device").is_support_ipc()
            except Exception as exc:
                raise RuntimeError(f"veRL IPC detection failed; check npu-smi, ASCEND_VISIBLE_DEVICES "
                                   f"and ASCEND_HOME_PATH ({exc})") from exc
            print("vLLM weight transfer:", "NPU IPC supported" if ipc else "host shared memory (no NPU IPC)")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("check", "prepare"):
        raise SystemExit("usage: python3 examples/ascend_probe.py check|prepare")
    # MindSpeed reads process arguments during import.
    action = sys.argv.pop()
    try:
        probe(action)
    except (ImportError, OSError) as error:
        raise SystemExit(f"Ascend {action} failed: {error}. Check the Ascend image, active Python environment "
                         "and CANN/ATB library paths.") from error
    except Exception as error:
        raise SystemExit(f"Ascend {action} failed: {type(error).__name__}: {error}") from error

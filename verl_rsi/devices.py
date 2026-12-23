"""The device selection is fixed for every stage of an experiment."""
from __future__ import annotations

import os
from pathlib import Path
import re


def selection(cfg):
    device = cfg.get("device", "cuda")  # Pre-NPU checkpoints contained only gpus.
    if device not in ("cuda", "npu"):
        raise ValueError(f"unrecognized device {device}")
    return device, cfg["npus" if device == "npu" else "gpus"]


def validate_npus(ids: str):
    # Ray preserves the original IDs. Nonzero masks can otherwise give veRL a
    # physical ID that isn't a valid torch.npu local rank inside this process.
    values = ids.split(",")
    if values != [str(i) for i in range(len(values))]:
        raise ValueError("use contiguous local NPU IDs from 0 inside an isolated container (e.g. --npus 0,1)")
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible is not None and visible.split(",")[:len(values)] != values:
        raise ValueError("requested NPUs conflict with ASCEND_RT_VISIBLE_DEVICES; check container allocation")


def visibility(device):
    return "ASCEND_RT_VISIBLE_DEVICES" if device == "npu" else "CUDA_VISIBLE_DEVICES"


def npu_version(repo: Path):
    version = (repo / "verl/version/version").read_text().strip()
    # The v0.10.0 Git tag (769b3e6) still contains the pre-build suffix.
    if version == "0.10.0.dev":
        version = "0.10.0"
    if version not in ("0.9.1", "0.10.0"):
        raise ValueError("Ascend recipes target veRL v0.9.1 or v0.10.0")
    return version


def training_paths(npu):
    extra = os.getenv("VRSI_TRAIN_PYTHONPATH", "")
    if not npu:
        return extra
    # CANN/ATB's set_env scripts add required Python directories. Only inherit
    # Ascend runtime paths, never the caller's entire PYTHONPATH or old veRL.
    trusted = [p for p in extra.split(os.pathsep) if os.path.isabs(p)]
    for path in os.getenv("PYTHONPATH", "").split(os.pathsep):
        if os.path.isabs(path) and re.match(r"^/usr/local/Ascend/", os.path.realpath(path)):
            trusted.append(path)
    return os.pathsep.join(dict.fromkeys(trusted))

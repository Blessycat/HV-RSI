"""Scoped SGLang entry points for the optional sampling and profiling paths."""
from __future__ import annotations

import inspect
import os


def prepare_trial(trial, env, kind):
    """Expose just the requested entry point in this trainer's import path."""
    entry = {"sampling": "seed_plugin:register", "profiling": "sglang_plugin:register_profile"}[kind]
    name = "hv_rsi_" + kind
    root = trial / (kind + "-plugin")
    info = root / (name + "-1.dist-info")
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1\n")
    (info / "entry_points.txt").write_text(f"[sglang.srt.plugins]\n{name} = verl_rsi.{entry}\n")
    if env.get("SGLANG_PLUGINS"):
        env["SGLANG_PLUGINS"] += "," + name
    return str(root)


async def _start(original, manager, *args, **kwargs):
    """Translate the veRL keyword API only for newer request-based tokenizers."""
    if args or "output_dir" not in kwargs or "req" not in inspect.signature(original).parameters:
        return await original(manager, *args, **kwargs)
    from sglang.srt.managers.io_struct import ProfileReq
    request = ProfileReq(**kwargs)
    result = await original(manager, req=request)
    if request.num_steps:
        manager._hv_profile_auto_stop = True
    return result


async def _stop(original, manager, *args, **kwargs):
    # A finite ProfileReq stops at its scheduled forward count. A second manual
    # stop would fail or truncate an incomplete window. collect() requires end_info.
    if getattr(manager, "_hv_profile_auto_stop", False):
        manager._hv_profile_auto_stop = False
        return None
    return await original(manager, *args, **kwargs)


def register_profile():
    if not os.environ.get("VRSI_PROFILE_START"):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    target = "sglang.srt.managers.tokenizer_control_mixin.TokenizerControlMixin."
    HookRegistry.register(target + "start_profile", _start, HookType.AROUND)
    HookRegistry.register(target + "stop_profile", _stop, HookType.AROUND)

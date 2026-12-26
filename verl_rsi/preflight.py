"""Read-only launch checks. Do not import the training stack or contact the agent."""
from __future__ import annotations

from importlib.machinery import PathFinder
from importlib import metadata, util
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .core.controller import validate_agent
from .devices import npu_version, training_paths, validate_npus
from .adapters.verl import check_inputs, npu_options
from .backends import DEFAULT_ROLLOUT


def _available(name: str, paths: list[str]) -> bool:
    # find_spec("megatron.core") via importlib.util would import its parent.
    for segment in name.split("."):
        spec = PathFinder.find_spec(segment, paths)
        if spec is None:
            return False
        paths = list(spec.submodule_search_locations or ())
    return True


def _clean_checkout(repo: Path) -> bool:
    if ((repo / ".hv-rsi-simulation").exists() or not (repo / ".git").exists()
            or not (repo / "verl/trainer/main_ppo.py").is_file() or not (repo / "verl/__init__.py").is_file()):
        return False
    # Disable Git's optional index refresh and fsmonitor hook during status.
    git = ["git", "--no-optional-locks", "-C", str(repo), "-c", "core.fsmonitor=false"]
    try:
        subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True, check=True, timeout=10)
        status = subprocess.run([*git, "status", "--porcelain"], capture_output=True, check=True, timeout=10)
        return not status.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def _editable(name):
    # Some Ascend images install via PEP 660 meta path finders instead of
    # directories discoverable by PathFinder. Only a runtime import proves ABI compatibility.
    if name.startswith("sglang.srt."):
        # Top-level discovery consults PEP 660 finders without importing SGLang.
        spec = util.find_spec("sglang")
        roots = list(spec.submodule_search_locations or ()) if spec else []
        return bool(roots) and _available(name.split(".", 1)[1], roots)
    dist = {"megatron.core": "megatron-core", "megatron.bridge": "megatron-bridge"}.get(name, name)
    try:
        return bool(metadata.version(dist))
    except metadata.PackageNotFoundError:
        return False


def check(args, policy, *, baseline_only=False):
    """Collect independent problems in a single pass without creating a run."""
    checks = []

    if args.rollout_backend is None:
        args.rollout_backend = DEFAULT_ROLLOUT

    def record(name, ok, hint, success="通过"):
        checks.append(dict(name=name, ok=bool(ok), detail=success if ok else hint))

    for tool in ("git", "bash"):
        record(tool, shutil.which(tool), f"请安装 {tool} 并加入 PATH")
    record("verl", _clean_checkout(args.verl),
           "请将 verl 指向有提交、含 verl/trainer/main_ppo.py 的干净 Git 仓库，检查 git status")
    parent = args.out
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    record("out", not args.out.is_relative_to(args.verl) and parent.is_dir() and os.access(parent, os.W_OK | os.X_OK),
           "请将 out 设在 veRL 目录之外，并确认父目录可写")

    for key in ("MODEL_PATH", "TRAIN_FILE", "VAL_FILE"):
        try:
            check_inputs({key: os.getenv(key, "")})
            valid = True
        except (OSError, ValueError):
            valid = False
        target = "含 config.json 的本地模型目录" if key == "MODEL_PATH" else "本地 Parquet 文件"
        record(key, valid, f"请用绝对路径设置 {key}，指向{target}")

    try:
        batch, n = int(os.getenv("TRAIN_BATCH_SIZE", "8")), int(os.getenv("ROLLOUT_N", "4"))
        valid = batch > 0 and n >= 2 and (batch * n) % policy.devices == 0
    except ValueError:
        valid = False
    record("batch", valid, f"请设置正整数 TRAIN_BATCH_SIZE 和整数 ROLLOUT_N ≥ 2，两者乘积要能被 {policy.devices} 整除")
    probe = policy.steps if args.probe_steps is None else args.probe_steps
    record("budget", args.rounds > 0 and args.timeout > 0 and policy.warmup < probe <= policy.steps
           and math.isfinite(args.probe_min_speedup) and args.probe_min_speedup >= 0,
           "需要 rounds 和 timeout 大于零、warmup < probe_steps ≤ steps、probe_min_speedup 非负且有限")

    # The gate replaces the caller's PYTHONPATH with the checkout and optional training paths.
    inherited = set(os.getenv("PYTHONPATH", "").split(os.pathsep))
    npu = args.npus is not None
    extra = training_paths(npu).split(os.pathsep)
    paths = [str(args.verl), *(p for p in extra if os.path.isabs(p)),
             *(p for p in sys.path if p not in inherited and p != os.getcwd())]
    packages = ("torch", "ray", "hydra", "transformers", "pyarrow", "megatron.core",
                "transfer_queue", "torchdata", "tensordict", args.rollout_backend)
    if npu:
        version = None
        try:
            validate_npus(args.npus)
            version = npu_version(args.verl)
            record("ascend", True, "", f"Ascend NPU {args.npus}, veRL {version}")
        except (ValueError, OSError) as exc:
            record("ascend", False, str(exc))
        legacy = version == "0.9.1" and args.rollout_backend == "sglang"
        packages += ("torch_npu", "mindspeed", "mbridge" if legacy else "megatron.bridge")
        packages += ("vllm_ascend" if args.rollout_backend == "vllm" else "sgl_kernel_npu",)
        if getattr(args, "paired_sampling", False):
            packages += ("sglang.srt.plugins.hook_registry", "sglang.srt.sampling.sampling_batch_info")
    else:
        packages += ("megatron.bridge", "transformer_engine", "flash_attn")
    if getattr(args, "profile_base", None):
        from .report import profile_summary
        try:
            profile_summary(args.profile_base)
            record("profile_base", npu, "torch_npu evidence needs an NPU campaign")
        except ValueError as exc:
            record("profile_base", False, str(exc))
    if npu_options(vars(args)) or getattr(args, "paired_sampling", False):
        record("npu_probes", npu and version == "0.10.0" and args.rollout_backend == "sglang",
               "NPU rollout probes require Ascend, SGLang and veRL v0.10.0")
    missing = [name for name in packages if not _available(name, paths) and not (npu and _editable(name))]
    record("packages", not missing, "请切换到 veRL 训练环境或检查 VRSI_TRAIN_PYTHONPATH，缺少 " + ", ".join(missing),
           "可找到 " + ", ".join(packages))

    if not baseline_only:
        try:
            validate_agent(vars(args))
            valid = not args.allow_source_edits or args.agent == "cli"
        except (ValueError, RuntimeError, OSError):
            valid = False
        hint = ("grid 只运行一轮，不能指定模型或修改源码" if args.agent == "grid" else
                "请按 docs/agents.md 检查 Codex CLI 路径，或 HTTP 服务的模型、地址和密钥配置")
        record("agent", valid, hint)
    return dict(accepted=all(c["ok"] for c in checks), checks=checks, rollout_backend=args.rollout_backend,
                training_backend="megatron", device="npu" if npu else "cuda", baseline_only=baseline_only,
                scope="只检查本地文件、配置和模块路径。加速卡、依赖兼容性、训练数据内容和 Agent 服务连通性尚未验证。")

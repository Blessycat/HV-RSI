"""Trusted RL adapters. Run files select a packaged name, never a module path or shell command."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from importlib import import_module
import math
from pathlib import Path
import re
from typing import Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from ..score import Policy

DEFAULT = "verl"
_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
_ENGINE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,47}")
# environment variable, default, low, high. Only finite numerical knobs are editable.
Knob = tuple[str, float | int, float | int, float | int]


@dataclass(frozen=True)
class Branch:
    filename: str
    role: str
    knobs: dict[str, Knob]
    grid: dict[str, float | int] | None = None
    source_dirs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Setup:
    inputs: dict[str, str]
    workload: dict[str, str]
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Trial:
    repo: Path
    directory: Path
    cfg: dict
    policy: Policy
    env: dict[str, str]
    knobs: dict[str, str]


class RLAdapter(ABC):
    """Stateless framework binding. The RL task owns scoring, the controller owns promotion."""

    name: str
    framework: str
    training_backend: str
    rollouts: dict[str, str]
    marker: str
    revision = 1
    algorithm = "GRPO"
    references: Path | None = None
    supported_flags: tuple[str, ...] = ()

    def metadata(self, cfg):
        backend = cfg.get("rollout_backend", next(iter(self.rollouts)))
        if not isinstance(backend, str) or backend not in self.rollouts:
            raise ValueError(f"unsupported rollout backend for {self.name}")
        metadata = dict(rollout_backend=backend, training_backend=self.training_backend)
        if cfg.get("format_version") == 3:
            metadata.update(task="rl", adapter=self.name, adapter_version=self.revision)
        return metadata

    def description(self, cfg):
        rollout = self.rollouts[self.metadata(cfg)["rollout_backend"]]
        return f"{self.framework} {self.algorithm} ({rollout} + {self.training_backend})"

    def training_label(self, cfg) -> str:
        return self.training_backend

    def worker_env(self, cfg, namespace) -> dict[str, str]:
        return {}

    def bank_path(self, out, cfg):
        return out / (f"experience_bank.{self.name}.v{self.revision}.{cfg['device']}."
                      f"{cfg['rollout_backend']}.{self.training_backend}.json")

    def validate_repo(self, repo, cfg):
        if not (repo / self.marker).is_file():
            raise ValueError(f"expected a {self.framework} Git checkout at --repo")

    def validate_inputs(self, inputs):
        pass

    @abstractmethod
    def check(self, args, policy, *, baseline_only: bool) -> dict:
        """Read-only preflight. Must not start training."""

    @abstractmethod
    def setup(self, args, policy) -> Setup:
        """Capture immutable inputs, workload and framework options."""

    @abstractmethod
    def branches(self, cfg) -> tuple[Branch, ...]:
        """Return ordered tuning scopes. None for grid means no fixed proposal."""

    @abstractmethod
    def command(self, trial: Trial) -> list[str]:
        """Set framework environment on trial.env and return argv for one fixed window."""

    @abstractmethod
    def parse(self, lines: Iterable[str]) -> dict[int, dict[str, float]]:
        """Translate native log fields into 1-based RL rows. Never return a verdict."""

    def hints(self, cfg) -> str:
        return ""

    def diagnostics(self, stats, cfg, policy, knobs) -> dict:
        return {}

    def verify_sampling(self, trial, reference) -> list[str] | None:
        return None


def resolve(name: str) -> RLAdapter:
    """Only a direct child of this trusted package is eligible, never a run/worktree path."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("invalid adapter name")
    source = Path(__file__).with_name(name + ".py")
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"unknown RL adapter: {name}")
    adapter = getattr(import_module(f"{__name__}.{name}"), "ADAPTER", None)
    if (not isinstance(adapter, RLAdapter) or getattr(adapter, "name", None) != name
            or type(adapter.revision) is not int or adapter.revision < 1
            or not adapter.rollouts or not all(_ENGINE.fullmatch(k) for k in adapter.rollouts)
            or not _ENGINE.fullmatch(adapter.training_backend)):
        raise ValueError(f"invalid adapter declaration: {name}")
    return adapter


def installed() -> list[dict]:
    """Report capabilities declared in this installation, without probing any training devices."""
    result = []
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if _NAME.fullmatch(path.stem):
            adapter = resolve(path.stem)
            result.append(dict(name=adapter.name, version=adapter.revision, framework=adapter.framework,
                               algorithm=adapter.algorithm, training_backend=adapter.training_backend,
                               rollout_backends=list(adapter.rollouts)))
    return result


def binding(cfg: dict) -> RLAdapter:
    """Old v2 campaigns predate adapter IDs and are exclusively the original recipe."""
    version = cfg.get("format_version", 2)
    if version == 2 and not any(key in cfg for key in ("task", "adapter", "adapter_version")):
        adapter = resolve(DEFAULT)
        if cfg.get("training_backend", adapter.training_backend) != adapter.training_backend:
            raise ValueError("legacy campaign training backend mismatch")
        return adapter
    if version != 3 or cfg.get("task") != "rl":
        raise ValueError("unsupported campaign format or task")
    adapter = resolve(cfg.get("adapter"))
    if type(cfg.get("adapter_version")) is not int or any(
            cfg.get(k) != v for k, v in adapter.metadata(cfg).items()):
        raise ValueError("adapter, version or backend differs from campaign configuration")
    return adapter


def scopes(cfg) -> tuple[Branch, ...]:
    branches = binding(cfg).branches(cfg)
    files = set()
    variables = set(cfg.get("inputs", {})) | set(cfg.get("workload", {}))
    variables.update({"PATH", "PYTHONPATH", "BASH_ENV", "CUDA_VISIBLE_DEVICES",
                      "ASCEND_RT_VISIBLE_DEVICES", "GPUS_PER_NODE", "TOTAL_STEPS"})
    if not branches:
        raise ValueError("adapter declared no tuning branches")
    for branch in branches:
        if (not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.json", branch.filename)
                or branch.filename in files or not branch.knobs):
            raise ValueError("expected distinct, flat JSON settings files")
        files.add(branch.filename)
        for directory in branch.source_dirs:
            if not re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)+", directory):
                raise ValueError("unsafe adapter source directory")
        if branch.grid is not None and not branch.grid.keys() <= branch.knobs.keys():
            raise ValueError("grid proposal exceeds adapter scope")
        for key, (var, default, low, high) in branch.knobs.items():
            if (not _NAME.fullmatch(key) or not re.fullmatch(r"[A-Z][A-Z0-9_]+", var)
                    or var in variables or not all(type(v) in (float, int) and math.isfinite(v)
                                                   for v in (default, low, high))
                    or not low <= default <= high):
                raise ValueError(f"invalid adapter knob {key}")
            if branch.grid is not None and key in branch.grid:
                value = branch.grid[key]
                if type(value) is not type(default) or not low <= value <= high:
                    raise ValueError(f"invalid fixed proposal for {key}")
            variables.add(var)
    return branches

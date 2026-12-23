# SPDX-License-Identifier: Apache-2.0
# Original work copyright RedRSI-RL contributors (redai-studio/RedRSI-RL, ad8ba7b).
# Modified for HV-RSI: scoped branch merges, strict GPU reservations and failure handling.
"""Parallel planning and coding, GPU scheduling and verified worktree promotion."""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
VALID_GPU_COUNTS = (0, 1, 2, 4, 8, 16)
VALID_AFFINITIES = ("none", "nvlink_pair", "socket_quad", "full_node")
VALID_NODE_TYPES = ("plan", "explore", "probe", "merge", "verify", "evolve")


@dataclass
class ExecutionNamespace:
    """Isolated runtime environment `ns(v)` assigned to a scheduled DAG node."""

    slot_id: int
    gpu_ids: list[int]
    cuda_visible_devices: str
    master_port: int
    sglang_port_min: int
    sglang_port_max: int
    triton_cache_dir: str
    worktree_path: str

    def to_env_overrides(self) -> dict[str, str]:
        overrides = {
            "CUDA_VISIBLE_DEVICES": self.cuda_visible_devices,
            "MASTER_PORT": str(self.master_port),
            "SGLANG_PORT_RANGE": f"{self.sglang_port_min}-{self.sglang_port_max}",
            "TRITON_CACHE_DIR": self.triton_cache_dir,
        }
        # Reserve distinct HCCL port ranges for small slices.
        if 0 < len(self.gpu_ids) < 8:
            hccl_host_base = 60000 + (self.slot_id % 20) * 150
            hccl_npu_base = 63000 + (self.slot_id % 16) * 150
            overrides["HCCL_HOST_SOCKET_PORT_RANGE"] = f"{hccl_host_base}-{hccl_host_base + 140}"
            overrides["HCCL_NPU_SOCKET_PORT_RANGE"] = f"{hccl_npu_base}-{hccl_npu_base + 140}"
        if self.cuda_visible_devices:
            overrides["ASCEND_RT_VISIBLE_DEVICES"] = self.cuda_visible_devices
        return overrides

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ResourceTuple:
    """Formal node resource specification `(g(v), tau_aff(v), m_peak(v), d_hat(v), ns(v), Delta_files(v))`."""

    gpus: int = 0
    affinity: str = "none"
    mem_gb: float = 4.0
    est_duration_s: float = 2.0
    timeout_s: int = 180
    scope_globs: list[str] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    namespace: ExecutionNamespace | None = None

    def validate(self) -> None:
        if self.gpus not in VALID_GPU_COUNTS:
            raise ValueError(f"Invalid GPU cardinality g(v)={self.gpus}; expected {VALID_GPU_COUNTS}")
        if self.affinity not in VALID_AFFINITIES:
            raise ValueError(f"Invalid affinity tau_aff(v)={self.affinity!r}; expected {VALID_AFFINITIES}")


@dataclass
class DAGNode:
    r"""Single node $v \in V_t$ in the multi-agent execution DAG."""

    id: str
    role: str
    type: str
    depends_on: list[str]
    resources: ResourceTuple
    branch_id: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DAGNode":
        ntype = str(raw.get("type", "explore"))
        if ntype not in VALID_NODE_TYPES:
            raise ValueError(f"Node {raw.get('id')}: invalid type {ntype!r}")
        res_raw = dict(raw.get("resources", {}))
        gpus = int(res_raw.get("gpus", 0))
        affinity = str(res_raw.get("affinity", "none"))
        if gpus == 2 and affinity == "none":
            affinity = "nvlink_pair"
        elif gpus == 4 and affinity == "none":
            affinity = "socket_quad"
        elif gpus in (8, 16) and affinity == "none":
            affinity = "full_node"
        rt = ResourceTuple(
            gpus=gpus,
            affinity=affinity,
            mem_gb=float(res_raw.get("mem_gb", 4.0 if gpus == 0 else gpus * 20.0)),
            est_duration_s=float(res_raw.get("est_duration_s", 2.0)),
            timeout_s=int(res_raw.get("timeout_s", 180)),
            scope_globs=[str(g) for g in raw.get("scope_globs", [])],
        )
        rt.validate()
        node_id = str(raw["id"])
        branch_id = raw.get("branch_id")
        if not _IDENTIFIER.fullmatch(node_id) or (branch_id and not _IDENTIFIER.fullmatch(branch_id)):
            raise ValueError("Invalid workflow node or branch ID")
        if branch_id is None and "_" in node_id and ntype in ("explore", "probe"):
            suffix = node_id.rsplit("_", 1)[-1]
            if suffix.isdigit():
                branch_id = f"branch_{suffix}"
        return cls(
            id=node_id,
            role=str(raw.get("role", node_id)),
            type=ntype,
            depends_on=[str(d) for d in raw.get("depends_on", [])],
            resources=rt,
            branch_id=branch_id,
        )


@dataclass
class SchedulerTelemetry:
    """Closed-loop scheduler telemetry vector $\\mathbf{\\Psi}_t$ fed to `WorkflowEvolver`."""

    step: int
    step_wall_s: float
    gang_wait_s: float
    gang_wait_ratio: float
    gpu_fragmentation: float
    cpu_to_gpu_bubble_s: float
    mvcc_conflict_rate: float
    mvcc_conflicts: int
    mvcc_merged_branches: int
    rung_abort_rate: float
    rung_aborted_probes: int
    total_probes: int
    conflicting_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class BuddyGPUAllocator:
    """Allocate aligned blocks in user-supplied device order and prioritize full-node jobs."""

    def __init__(self, gpu_pool: list[int] | None = None, drain_budget_s: float = 0.25) -> None:
        self.gpu_pool = list(gpu_pool if gpu_pool is not None else [0, 1, 2, 3, 4, 5, 6, 7])
        if (not self.gpu_pool or len(set(self.gpu_pool)) != len(self.gpu_pool)
                or any(g < 0 for g in self.gpu_pool)):
            raise ValueError("Expected distinct physical GPU IDs")
        self.total_gpus = len(self.gpu_pool)
        self.drain_budget_s = drain_budget_s
        self._lock = threading.Lock()
        self._in_use: set[int] = set()
        self._gang_waiting_since: float | None = None
        self._gang_wait_accum_s: float = 0.0
        self._frag_samples: list[float] = []

    def _candidate_blocks(self, count: int, affinity: str) -> list[list[int]]:
        """Generate topology-aligned buddy blocks of size `effective_count`."""
        eff = count
        if eff <= 0:
            return [[]]

        blocks: list[list[int]] = []
        step = eff if affinity in ("nvlink_pair", "socket_quad", "full_node") else 1
        for start in range(0, self.total_gpus - eff + 1, step):
            blocks.append(self.gpu_pool[start : start + eff])
        return blocks

    def try_acquire(self, gpus: int, affinity: str) -> list[int] | None:
        """Attempt to allocate a topology-aligned GPU buddy slice."""
        if gpus <= 0:
            return []

        if gpus > self.total_gpus:
            raise ValueError(f"Requested {gpus} GPUs, but the pool has {self.total_gpus}")
        eff = self.total_gpus if affinity == "full_node" else gpus
        is_full_gang = eff == self.total_gpus

        with self._lock:
            now = time.monotonic()
            # Bounded-drain barrier: if a full-node task has waited past drain_budget_s,
            # prevent smaller sub-slices from starving the full-node gang barrier.
            if not is_full_gang and self._gang_waiting_since is not None:
                if (now - self._gang_waiting_since) >= self.drain_budget_s:
                    return None

            free_count = self.total_gpus - len(self._in_use)
            for block in self._candidate_blocks(eff, affinity):
                if all(g not in self._in_use for g in block):
                    for g in block:
                        self._in_use.add(g)
                    if is_full_gang and self._gang_waiting_since is not None:
                        self._gang_wait_accum_s += now - self._gang_waiting_since
                        self._gang_waiting_since = None
                    self._frag_samples.append(0.0)
                    return block

            # Could not allocate: check if external buddy fragmentation occurred
            if free_count >= eff:
                self._frag_samples.append(round((free_count - eff + 1) / max(self.total_gpus, 1), 4))
            elif 0 < free_count < eff:
                self._frag_samples.append(round(free_count / max(self.total_gpus, 1) * 0.5, 4))

            if is_full_gang and self._gang_waiting_since is None:
                self._gang_waiting_since = now
            return None

    def release(self, gpu_ids: list[int]) -> None:
        with self._lock:
            for g in gpu_ids:
                self._in_use.discard(g)

    def metrics(self) -> tuple[float, float]:
        with self._lock:
            frag = (
                sum(self._frag_samples) / len(self._frag_samples)
                if self._frag_samples
                else 0.0
            )
            return round(self._gang_wait_accum_s, 4), round(frag, 4)


class WorktreeMVCC:
    """Isolate edits and merge candidate branches in descending probe score order."""

    def __init__(self, target_repo: Path, worktree_root: Path) -> None:
        self.target_repo = target_repo.resolve()
        self.worktree_root = worktree_root.resolve()
        self.worktree_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._branch_worktrees: dict[str, Path] = {}

    def _git(self, *args: str, cwd: Path | None = None) -> str:
        proc = subprocess.run(
            ["git", "--literal-pathspecs", *args],
            cwd=cwd or self.target_repo,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(f"git {args[0]} failed: {proc.stderr.strip()}")
        return proc.stdout

    def get_head_commit(self) -> str:
        return self._git("rev-parse", "--verify", "HEAD").strip()

    def ensure_branch_worktree(self, step: int, branch_id: str) -> Path:
        """Never substitute a copy of the source tree on worktree creation failure."""
        if not _IDENTIFIER.fullmatch(branch_id):
            raise ValueError(f"Invalid branch ID {branch_id!r}")
        key = f"s{step:03d}_{branch_id}"
        with self._lock:
            if key in self._branch_worktrees:
                return self._branch_worktrees[key]
            path = self.worktree_root / key
            if path.exists() or path.is_symlink():
                # A resumed job may have an interrupted trial. Keep it for inspection.
                path = Path(tempfile.mkdtemp(prefix=key + "-", dir=self.worktree_root))
            self._git("worktree", "add", "--detach", str(path), "HEAD")
            self._branch_worktrees[key] = path
            return path

    def compute_modified_files(self, worktree_path: Path) -> list[str]:
        """Use the gate's file set relative to this round, including ignored new files."""
        diff = self._git("diff", "--name-only", "--no-renames", "-z", "HEAD", "--", cwd=worktree_path)
        new = self._git("ls-files", "--others", "-z", cwd=worktree_path)
        return sorted(set((diff + new).split("\0")) - {""})

    @staticmethod
    def _file(root: Path, name: str) -> Path:
        rel = Path(name)
        path = root / rel
        if (rel.is_absolute() or ".." in rel.parts or ".git" in rel.parts or
                path.resolve() != path or (path.exists() and not path.is_file())):
            raise ValueError(f"Invalid worktree file: {name}")
        return path

    @staticmethod
    def _merge_settings(base: Path, ours: Path, theirs: Path) -> bytes | None:
        """Three-way merge flat tuning dictionaries. Conflicts reject the lower-ranked branch."""
        before = json.loads(base.read_bytes()) if base.exists() else {}
        left, right = json.loads(ours.read_bytes()), json.loads(theirs.read_bytes())
        if not all(isinstance(obj, dict) for obj in (before, left, right)):
            return None
        missing = object()
        result = {}
        for key in sorted(before.keys() | left.keys() | right.keys()):
            old = before.get(key, missing)
            a, b = left.get(key, missing), right.get(key, missing)
            if a != b and a != old and b != old:
                return None
            value = b if a == old else a
            if value is not missing:
                result[key] = value
        return (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()

    def _merge_file(self, name: str, ours: Path, theirs: Path) -> bytes | None:
        base = self._file(self.target_repo, name)
        if ours.read_bytes() == theirs.read_bytes():
            return ours.read_bytes()
        if name in ("verl_rsi_rollout.json", "verl_rsi_actor.json"):
            return self._merge_settings(base, ours, theirs)
        if not base.exists():
            return None
        proc = subprocess.run(["git", "merge-file", "-p", str(ours), str(base), str(theirs)],
                              cwd=self.target_repo, capture_output=True)
        if proc.returncode == 0:
            return proc.stdout
        if 0 < proc.returncode <= 127:
            return None
        raise RuntimeError(f"Cannot merge {name}")

    def merge_candidates(self, step: int, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """Commit a branch to the merged candidate only after all its files merge."""
        merged = self.ensure_branch_worktree(step, "merged_candidate")
        ranked = sorted(candidates, key=lambda c: float(c.get("score", 0)), reverse=True)
        owners: dict[str, set[str]] = {}
        conflicts: set[str] = set()
        pairs: set[tuple[str, str]] = set()
        accepted, rejected = [], []
        for candidate in ranked:
            branch = str(candidate["branch_id"])
            source = Path(candidate["worktree_path"])
            if source not in self._branch_worktrees.values() or source == merged:
                raise ValueError(f"Unregistered candidate worktree: {source}")
            pending: dict[str, tuple[Path, Path, bytes]] = {}
            blocked = False
            for name in sorted(set(candidate.get("modified_files", []))):
                src, dst = self._file(source, name), self._file(merged, name)
                if not src.is_file():
                    raise ValueError(f"Deletion is not supported by the veRL gate: {name}")
                data = self._merge_file(name, dst, src) if name in owners else src.read_bytes()
                if data is None:
                    conflicts.add(name)
                    pairs.update((owner, branch) for owner in owners[name])
                    blocked = True
                else:
                    pending[name] = (src, dst, data)
            if blocked:
                rejected.append(dict(candidate))
                continue
            if not pending:
                continue
            for name, (src, dst, data) in pending.items():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                shutil.copymode(src, dst)
                owners.setdefault(name, set()).add(branch)
            accepted.append(branch)
        total_pairs = len(ranked) * (len(ranked) - 1) // 2
        return {
            "merge_worktree": str(merged), "merged_branches": accepted, "fallback_branches": rejected,
            "total_pairs": total_pairs, "conflicting_pairs": len(pairs),
            "mvcc_conflict_rate": round(len(pairs) / max(total_pairs, 1), 4),
            "conflicting_files": sorted(conflicts), "merged_files": sorted(owners),
        }

    def promote_worktree_to_target(self, source_worktree: Path, commit_message: str) -> str | None:
        """Commit the verified tree first. Only fast-forward a clean, unchanged target."""
        if source_worktree not in self._branch_worktrees.values():
            raise ValueError("Promotion requires an isolated candidate worktree")
        modified = self.compute_modified_files(source_worktree)
        if not modified:
            return None
        trial_base = self._git("rev-parse", "HEAD", cwd=source_worktree).strip()
        if (self.get_head_commit() != trial_base or self.compute_modified_files(self.target_repo)
                or self._git("status", "--porcelain")):
            raise RuntimeError("Target changed since the trial started")
        for name in modified:
            if not self._file(source_worktree, name).is_file():
                raise ValueError(f"Missing candidate file: {name}")
        # Stage the measured paths even under a global ignore rule. Commit only
        # those paths so unrelated staged data never enters the promoted tree.
        self._git("add", "--force", "--", *modified, cwd=source_worktree)
        self._git("commit", "--only", "-m", commit_message, "--", *modified, cwd=source_worktree)
        sha = self._git("rev-parse", "HEAD", cwd=source_worktree).strip()
        self._git("merge", "--ff-only", sha)
        if self.get_head_commit() != sha:
            raise RuntimeError("Failed to advance the target to the verified commit")
        return sha

    def cleanup_step_worktrees(self, step: int) -> None:
        prefix = f"s{step:03d}_"
        with self._lock:
            for key in list(self._branch_worktrees):
                if key.startswith(prefix):
                    path = self._branch_worktrees[key]
                    self._git("worktree", "remove", "--force", str(path))
                    del self._branch_worktrees[key]


NodeExecutorFn = Callable[[DAGNode, ExecutionNamespace, dict[str, dict[str, Any]]], dict[str, Any]]


class DAGResourceScheduler:
    """Executes $G_t = (V_t, E_t)$ with 2D Buddy GPU allocation, MVCC, and telemetry."""

    def __init__(
        self,
        *,
        target_repo: Path,
        run_dir: Path,
        gpu_pool: list[int] | None = None,
        max_parallel_agents: int = 4,
        base_master_port: int = 29500,
        base_sglang_port: int = 31000,
    ) -> None:
        self.target_repo = target_repo.resolve()
        self.run_dir = run_dir.resolve()
        self.gpu_pool = list(gpu_pool if gpu_pool is not None else [0, 1, 2, 3, 4, 5, 6, 7])
        self.max_parallel_agents = max(1, max_parallel_agents)
        self.base_master_port = base_master_port
        self.base_sglang_port = base_sglang_port
        self.mvcc = WorktreeMVCC(self.target_repo, self.run_dir / "worktrees")
        self._slot_counter = 0
        self._slot_lock = threading.Lock()

    def parse_workflow(self, workflow_dict: dict[str, Any]) -> list[DAGNode]:
        raw_nodes = workflow_dict.get("nodes", [])
        if not raw_nodes:
            raise ValueError("workflow.yaml contains zero nodes")
        nodes = [DAGNode.from_dict(n) for n in raw_nodes]
        self._validate_acyclic(nodes)
        branches = [n.branch_id or n.id for n in nodes if n.type == "explore"]
        if len(branches) != len(set(branches)) or "merged_candidate" in branches:
            raise ValueError("Explorers must use distinct, non-reserved branch IDs")
        for node in nodes:
            if node.resources.gpus > len(self.gpu_pool):
                raise ValueError(f"{node.id}: insufficient GPUs in scheduler pool")
        return nodes

    def _validate_acyclic(self, nodes: list[DAGNode]) -> None:
        id_map = {n.id: n for n in nodes}
        if len(id_map) != len(nodes):
            raise ValueError("Duplicate node IDs in workflow DAG")
        indeg: dict[str, int] = {n.id: 0 for n in nodes}
        children: dict[str, list[str]] = {n.id: [] for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                if dep not in id_map:
                    raise ValueError(f"Node {n.id!r} depends on unknown node {dep!r}")
                indeg[n.id] += 1
                children[dep].append(n.id)

        queue = [nid for nid, d in indeg.items() if d == 0]
        visited = 0
        while queue:
            cur = queue.pop(0)
            visited += 1
            for ch in children[cur]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    queue.append(ch)
        if visited != len(nodes):
            raise ValueError("Cycle detected in workflow.yaml DAG")

    def _compute_bottom_level_priority(self, nodes: list[DAGNode]) -> dict[str, float]:
        """Critical-path bottom-level $\\hat{d}(v)$ priority for list scheduling."""
        id_map = {n.id: n for n in nodes}
        children: dict[str, list[str]] = {n.id: [] for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                children[dep].append(n.id)

        memo: dict[str, float] = {}

        def dfs(nid: str) -> float:
            if nid in memo:
                return memo[nid]
            node = id_map[nid]
            best_child = max((dfs(c) for c in children[nid]), default=0.0)
            memo[nid] = node.resources.est_duration_s + best_child
            return memo[nid]

        return {n.id: dfs(n.id) for n in nodes}

    def _allocate_namespace(
        self,
        step: int,
        node: DAGNode,
        gpu_ids: list[int],
        upstream_outputs: dict[str, dict[str, Any]],
    ) -> ExecutionNamespace:
        with self._slot_lock:
            self._slot_counter += 1
            slot = self._slot_counter

        master_port = self.base_master_port + (slot % 200) * 10
        sglang_min = self.base_sglang_port + (slot % 200) * 16
        sglang_max = sglang_min + 15
        triton_dir = self.run_dir / "triton_cache" / f"s{step:03d}_{node.id}"
        triton_dir.mkdir(parents=True, exist_ok=True)

        if node.type == "explore":
            b_id = node.branch_id or node.id
            wt_path = self.mvcc.ensure_branch_worktree(step, b_id)
        elif node.type == "probe":
            # Inherit worktree from upstream explore node
            wt_str = ""
            for dep in node.depends_on:
                if dep in upstream_outputs and upstream_outputs[dep].get("worktree_path"):
                    wt_str = str(upstream_outputs[dep]["worktree_path"])
                    break
            wt_path = Path(wt_str) if wt_str else self.mvcc.ensure_branch_worktree(step, node.branch_id or node.id)
        elif node.type == "verify":
            wt_str = ""
            for dep in node.depends_on:
                if dep in upstream_outputs and upstream_outputs[dep].get("worktree_path"):
                    wt_str = str(upstream_outputs[dep]["worktree_path"])
                    break
            wt_path = Path(wt_str) if wt_str else self.target_repo
        else:
            wt_path = self.target_repo

        cuda_str = ",".join(str(g) for g in gpu_ids)
        ns = ExecutionNamespace(
            slot_id=slot,
            gpu_ids=gpu_ids,
            cuda_visible_devices=cuda_str,
            master_port=master_port,
            sglang_port_min=sglang_min,
            sglang_port_max=sglang_max,
            triton_cache_dir=str(triton_dir),
            worktree_path=str(wt_path),
        )
        node.resources.namespace = ns
        return ns

    def execute_step(
        self,
        *,
        step: int,
        workflow_dict: dict[str, Any],
        executor_fn: NodeExecutorFn,
        should_pause_fn: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Schedule and execute all nodes in $G_t$, returning node results, Gantt, and $\\mathbf{\\Psi}_t$."""
        nodes = self.parse_workflow(workflow_dict)
        priorities = self._compute_bottom_level_priority(nodes)
        allocator = BuddyGPUAllocator(self.gpu_pool)

        step_t0 = time.monotonic()
        pending: dict[str, DAGNode] = {n.id: n for n in nodes}
        running: dict[concurrent.futures.Future[dict[str, Any]], tuple[DAGNode, ExecutionNamespace, float]] = {}
        completed: dict[str, dict[str, Any]] = {}
        gantt_records: list[dict[str, Any]] = []

        first_gpu_active_t: float | None = None
        paused_early = False

        max_workers = self.max_parallel_agents + len(self.gpu_pool) + 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            while pending or running:
                if should_pause_fn and should_pause_fn() and not running:
                    paused_early = True
                    break

                # Find ready nodes sorted by critical-path priority (and full-gang priority)
                ready = [
                    n
                    for n in pending.values()
                    if all(dep in completed for dep in n.depends_on)
                ]
                ready.sort(
                    key=lambda n: (n.resources.affinity == "full_node", priorities[n.id]),
                    reverse=True,
                )

                launched_any = False
                if not (should_pause_fn and should_pause_fn()):
                    for node in ready:
                        if len(running) >= max_workers:
                            break
                        if node.type in ("explore", "plan"):
                            active_agents = sum(n.type in ("explore", "plan") for n, _, _ in running.values())
                            if active_agents >= self.max_parallel_agents:
                                continue
                        gpu_slice = allocator.try_acquire(node.resources.gpus, node.resources.affinity)
                        if gpu_slice is None:
                            continue

                        now = time.monotonic()
                        if node.resources.gpus > 0 and first_gpu_active_t is None:
                            first_gpu_active_t = now

                        upstream = {dep: completed[dep] for dep in node.depends_on}
                        ns = self._allocate_namespace(step, node, gpu_slice, upstream)
                        del pending[node.id]
                        fut = pool.submit(executor_fn, node, ns, upstream)
                        running[fut] = (node, ns, now)
                        launched_any = True

                if not running:
                    if not pending:
                        break
                    time.sleep(0.02)
                    continue

                done, _ = concurrent.futures.wait(
                    list(running.keys()),
                    timeout=0.04 if not launched_any else 0.01,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    node, ns, start_ts = running.pop(fut)
                    end_ts = time.monotonic()
                    allocator.release(ns.gpu_ids)
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = {
                            "status": "failed",
                            "error": str(exc),
                            "worktree_path": ns.worktree_path,
                        }

                    if node.type in ("explore", "probe") and Path(ns.worktree_path).exists():
                        mod_files = self.mvcc.compute_modified_files(Path(ns.worktree_path))
                        node.resources.modified_files = mod_files
                        res.setdefault("modified_files", mod_files)
                    if res.get("status") == "failed":
                        res["rung_aborted"] = True
                    res.setdefault("worktree_path", ns.worktree_path)
                    completed[node.id] = res

                    gantt_records.append(
                        {
                            "step": step,
                            "node_id": node.id,
                            "role": node.role,
                            "type": node.type,
                            "depends_on": node.depends_on,
                            "gpus_requested": node.resources.gpus,
                            "affinity": node.resources.affinity,
                            "gpu_ids": ns.gpu_ids,
                            "master_port": ns.master_port,
                            "sglang_ports": f"{ns.sglang_port_min}-{ns.sglang_port_max}",
                            "triton_cache_dir": ns.triton_cache_dir,
                            "worktree_path": ns.worktree_path,
                            "modified_files": res.get("modified_files", []),
                            "start_offset_s": round(start_ts - step_t0, 4),
                            "end_offset_s": round(end_ts - step_t0, 4),
                            "duration_s": round(end_ts - start_ts, 4),
                            "status": res.get("status", "ok"),
                            "rung_aborted": bool(res.get("rung_aborted", False)),
                            "speedup": res.get("speedup"),
                        }
                    )

        step_wall_s = max(round(time.monotonic() - step_t0, 4), 1e-4)
        gang_wait_s, gpu_frag = allocator.metrics()
        cpu_bubble_s = (
            round(first_gpu_active_t - step_t0, 4)
            if first_gpu_active_t is not None
            else step_wall_s
        )

        probe_results = [
            completed[n.id] for n in nodes if n.type == "probe" and n.id in completed
        ]
        total_probes = len(probe_results)
        aborted_probes = sum(1 for r in probe_results if r.get("rung_aborted", False))
        rung_abort_rate = round(aborted_probes / total_probes, 4) if total_probes > 0 else 0.0

        merge_res = next(
            (completed[n.id] for n in nodes if n.type == "merge" and n.id in completed),
            {},
        )
        mvcc_info = merge_res.get("mvcc", {})

        telemetry = SchedulerTelemetry(
            step=step,
            step_wall_s=step_wall_s,
            gang_wait_s=gang_wait_s,
            gang_wait_ratio=round(min(1.0, gang_wait_s / step_wall_s), 4),
            gpu_fragmentation=gpu_frag,
            cpu_to_gpu_bubble_s=cpu_bubble_s,
            mvcc_conflict_rate=float(mvcc_info.get("mvcc_conflict_rate", 0.0)),
            mvcc_conflicts=int(mvcc_info.get("conflicting_pairs", 0)),
            mvcc_merged_branches=len(mvcc_info.get("merged_branches", [])),
            rung_abort_rate=rung_abort_rate,
            rung_aborted_probes=aborted_probes,
            total_probes=total_probes,
            conflicting_files=list(mvcc_info.get("conflicting_files", [])),
        )

        return {
            "paused_early": paused_early,
            "completed_nodes": completed,
            "gantt": gantt_records,
            "telemetry": telemetry,
        }

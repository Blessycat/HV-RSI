"""Run against the built-in workflow and temporary repositories, without GPU workers."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from verl_rsi.core import yaml_lite
from verl_rsi.core.dag_scheduler import BuddyGPUAllocator, DAGResourceScheduler, SchedulerTelemetry, WorktreeMVCC
from verl_rsi.core.workflow_evolver import WorkflowEvolver

SEED = Path(yaml_lite.__file__).resolve().parents[1] / "resources/workflow.yaml"


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.workflow = yaml_lite.load_yaml_file(SEED)
        for node in self.workflow["nodes"]:
            if node["type"] in ("probe", "verify"):
                node["resources"].update(gpus=2, affinity="full_node")
            if node["id"] == "explore_0":
                node["role"] = "vLLM rollout"

    def evolver(self):
        return WorkflowEvolver(self.root / "workflow.yaml", self.root / "history", self.root / "history")

    def advance(self, engine, step, speedup=1.0, improved=False, **stats):
        telemetry = SchedulerTelemetry(step, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2)
        for name, value in stats.items():
            setattr(telemetry, name, value)
        self.workflow, diff = engine.evolve(step=step, current_workflow=self.workflow,
                                           telemetry=telemetry, improved=improved,
                                           eval_metrics={"accepted": speedup > 0, "speedup": speedup})
        return diff

    def test_fixed_width_and_affinity(self):
        original = deepcopy(self.workflow)
        result = self.advance(self.evolver(), 1, gang_wait_ratio=0.99, rung_abort_rate=1.0)
        self.assertFalse(result["mutated"])
        self.assertEqual(self.workflow, original)
        self.assertEqual(yaml_lite.load_yaml_file(self.root / "history/workflow_step_001.yaml"), original)
        self.assertTrue((self.root / "history/workflow_diff_001.json").is_file())

    def test_resume_restores_branch_templates(self):
        self.workflow["evolution_policy"].update(min_fork_width=1, max_fork_width=2, plateau_expand_fork=True)
        original = deepcopy(self.workflow["nodes"])
        engine = self.evolver()
        self.advance(engine, 1, speedup=0, rung_abort_rate=1.0)
        self.assertEqual(sum(n["type"] == "explore" for n in self.workflow["nodes"]), 1)
        self.assertTrue(engine._validate_workflow_structure(self.workflow)[0])
        resumed = self.evolver()
        resumed.load_state_dict(json.loads(json.dumps(engine.state_dict())))
        self.advance(resumed, 2, speedup=0.95)
        self.assertEqual(self.workflow["nodes"], original)

    def test_repeated_probe_rejections_retry_megatron_after_resume(self):
        self.workflow["evolution_policy"].update(min_fork_width=1, plateau_expand_fork=True)
        engine = self.evolver()
        original = deepcopy(self.workflow["nodes"])
        for step in range(1, 5):
            self.advance(engine, step, speedup=0.0, rung_abort_rate=1.0)
            if step % 2:
                probes = [n["id"] for n in self.workflow["nodes"] if n["type"] == "probe"]
                self.assertEqual(probes, ["probe_0"])
                checkpoint = json.loads(json.dumps(engine.state_dict()))
                engine = self.evolver()
                engine.load_state_dict(checkpoint)
            else:
                self.assertEqual(self.workflow["nodes"], original)

    def test_narrow_best_retries_actor_only_when_capacity_returns(self):
        self.workflow["evolution_policy"].update(min_fork_width=1, plateau_expand_fork=True)
        engine = self.evolver()
        original = deepcopy(self.workflow["nodes"])
        self.advance(engine, 1, speedup=0, rung_abort_rate=1.0)
        self.advance(engine, 2, speedup=1.2, improved=True)
        self.advance(engine, 3, speedup=0, rung_abort_rate=1.0, gpu_fragmentation=0.60)
        self.assertEqual(sum(n["type"] == "explore" for n in self.workflow["nodes"]), 1)
        self.advance(engine, 4, speedup=0, rung_abort_rate=1.0, gpu_fragmentation=0.0)
        self.assertEqual(self.workflow["nodes"], original)

    def test_regression_restores_best_accepted_graph(self):
        engine = self.evolver()
        original = deepcopy(self.workflow["nodes"])
        self.advance(engine, 1, 1.3, improved=True, cpu_to_gpu_bubble_s=10)
        self.assertNotEqual(original, self.workflow["nodes"])
        self.advance(engine, 2, 1.0)
        self.assertTrue(self.advance(engine, 3, 0.9)["reverted_to_best"])
        self.assertEqual(self.workflow["nodes"], original)
        self.assertEqual(self.workflow["version"], 3)

    def test_partition_cannot_grant_extra_scopes(self):
        for n in self.workflow["nodes"]:
            if n["type"] == "explore":
                n["scope_globs"].append("verl/workers/shared.py")
        previous = {n["id"]: set(n["scope_globs"]) for n in self.workflow["nodes"] if n["type"] == "explore"}
        self.advance(self.evolver(), 1, mvcc_conflict_rate=1.0)
        scopes = {n["id"]: set(n["scope_globs"]) for n in self.workflow["nodes"] if n["type"] == "explore"}
        self.assertFalse(scopes["explore_0"] & scopes["explore_1"])
        for key, paths in scopes.items():
            self.assertTrue(paths and paths <= previous[key])

    def test_yaml_without_pyyaml(self):
        with patch.object(yaml_lite, "_pyyaml", None):
            data = yaml_lite.load_yaml_file(SEED)
            self.assertEqual(yaml_lite.load_yaml(yaml_lite.dump_yaml(data)), data)

    def test_invalid_dependency_or_duplicate_id(self):
        scheduler = DAGResourceScheduler(target_repo=self.root, run_dir=self.root)
        self.workflow["nodes"][0]["depends_on"] = ["verify_full"]
        with self.assertRaisesRegex(ValueError, "Cycle"):
            scheduler.parse_workflow(self.workflow)
        self.workflow["nodes"].append(self.workflow["nodes"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            scheduler.parse_workflow(self.workflow)

    def test_full_node_reservation_and_invalid_requests(self):
        allocator = BuddyGPUAllocator([3, 1, 0, 2], drain_budget_s=0)
        first = allocator.try_acquire(2, "nvlink_pair")
        self.assertEqual(first, [3, 1])
        self.assertIsNone(allocator.try_acquire(2, "full_node"))
        self.assertIsNone(allocator.try_acquire(1, "none"))
        allocator.release(first)
        self.assertEqual(allocator.try_acquire(2, "full_node"), [3, 1, 0, 2])
        with self.assertRaises(ValueError):
            allocator.try_acquire(8, "none")
        with self.assertRaises(ValueError):
            BuddyGPUAllocator([2, 2])


class WorktreeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.target = self.root / "repo"
        self.target.mkdir()
        self.git("init", "-q")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@localhost")
        (self.target / "test.txt").write_text("initial\n")
        self.git("add", ".")
        self.git("commit", "-qm", "test")
        self.mvcc = WorktreeMVCC(self.target, self.root / "tests")
        self.addCleanup(self.mvcc.cleanup_step_worktrees, 1)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.target, text=True).strip()

    def candidate(self, name, score, files):
        path = self.mvcc.ensure_branch_worktree(1, name)
        for file, text in files.items():
            (path / file).write_text(text)
        return dict(branch_id=name, score=score, worktree_path=str(path),
                    modified_files=self.mvcc.compute_modified_files(path))

    def test_conflict_drops_entire_runner_up(self):
        lower = self.candidate("lower", 1.1, {"extra.txt": "no", "test.txt": "lower\n"})
        higher = self.candidate("higher", 1.2, {"test.txt": "higher\n"})
        result = self.mvcc.merge_candidates(1, [lower, higher])
        self.assertEqual(result["merged_branches"], ["higher"])
        self.assertEqual(result["mvcc_conflict_rate"], 1.0)
        merged = Path(result["merge_worktree"])
        self.assertFalse((merged / "extra.txt").exists())
        self.assertEqual((merged / "test.txt").read_text(), "higher\n")
        self.assertEqual((self.target / "test.txt").read_text(), "initial\n")
        sha = self.mvcc.promote_worktree_to_target(merged, "verified")
        self.assertEqual(sha, self.git("rev-parse", "HEAD"))
        self.assertEqual((self.target / "test.txt").read_text(), "higher\n")
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_scheduler_parallel_exploration_serial_probing_and_verification(self):
        scheduler = DAGResourceScheduler(target_repo=self.target, run_dir=self.root, gpu_pool=[7, 5])
        self.addCleanup(scheduler.mvcc.cleanup_step_worktrees, 1)
        workflow = yaml_lite.load_yaml_file(SEED)
        for node in workflow["nodes"]:
            if node["type"] in ("probe", "verify"):
                node["resources"].update(gpus=2, affinity="full_node")
        barrier = threading.Barrier(2, timeout=4)

        def execute(node, ns, upstream):
            if node.type == "explore":
                barrier.wait()
                (Path(ns.worktree_path) / f"{node.id}.txt").write_text(node.id)
            elif node.type == "probe":
                self.assertEqual(ns.gpu_ids, [7, 5])
                self.assertEqual(ns.worktree_path, upstream[node.depends_on[0]]["worktree_path"])
                return {"branch_id": node.branch_id}
            elif node.type == "merge":
                merged = scheduler.mvcc.merge_candidates(1, list(upstream.values()))
                return {"mvcc": merged, "worktree_path": merged["merge_worktree"]}
            elif node.type == "verify":
                self.assertEqual(ns.gpu_ids, [7, 5])
                self.assertEqual(len(list(Path(ns.worktree_path).glob("explore_*.txt"))), 2)
            return {}

        result = scheduler.execute_step(step=1, workflow_dict=workflow, executor_fn=execute)
        for record in result["completed_nodes"].values():
            self.assertNotIn("error", record)
        probes = [g for g in result["gantt"] if g["type"] == "probe"]
        self.assertEqual(len(probes), 2)
        self.assertLessEqual(probes[0]["end_offset_s"], probes[1]["start_offset_s"])
        self.assertEqual(result["telemetry"].mvcc_merged_branches, 2)
        self.assertFalse(result["paused_early"])
        paused = scheduler.execute_step(step=2, workflow_dict=workflow, executor_fn=execute,
                                        should_pause_fn=lambda: True)
        self.assertTrue(paused["paused_early"])
        self.assertFalse(paused["completed_nodes"])

    def test_merge_disjoint_settings_and_preserve_dirty_target(self):
        name = "verl_rsi_rollout.json"
        first = self.candidate("first", 1.2, {name: '{"max_num_seqs":64}'})
        second = self.candidate("second", 1.1, {name: '{"gpu_memory_utilization":0.6}'})
        merged = Path(self.mvcc.merge_candidates(1, [first, second])["merge_worktree"])
        self.assertEqual(json.loads((merged / name).read_text()), {"max_num_seqs":64, "gpu_memory_utilization":0.6})
        (self.target / "private").touch()
        with self.assertRaisesRegex(RuntimeError, "Target changed"):
            self.mvcc.promote_worktree_to_target(merged, "do not promote")
        self.assertFalse((self.target / name).exists())

    def test_ignored_files_are_visible_to_scope_checks_and_measured_settings_survive(self):
        name = "verl_rsi_rollout.json"
        (self.target / ".git/info/exclude").write_text("*.json\n*.py\n")
        first = self.candidate("rollout", 1.1, {name: '{"max_num_seqs":64}'})
        self.assertEqual(first["modified_files"], [name])
        merged = Path(self.mvcc.merge_candidates(1, [first])["merge_worktree"])
        # A custom check can stage a file and then restore its working copy.
        # Promotion must never copy an unmeasured index entry into the target.
        (merged / "test.txt").write_text("unmeasured\n")
        self.git("-C", str(merged), "add", "test.txt")
        (merged / "test.txt").write_text("initial\n")
        (self.target / "ignored.py").touch()
        with self.assertRaisesRegex(RuntimeError, "Target changed"):
            self.mvcc.promote_worktree_to_target(merged, "unsafe")
        (self.target / "ignored.py").unlink()
        self.mvcc.promote_worktree_to_target(merged, "verified")
        self.assertEqual(json.loads((self.target / name).read_text()), {"max_num_seqs": 64})
        self.assertEqual((self.target / "test.txt").read_text(), "initial\n")
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_worktree_failure_never_copies_target(self):
        isolated = WorktreeMVCC(self.root, self.root / "empty")
        with self.assertRaisesRegex(RuntimeError, "worktree"):
            isolated.ensure_branch_worktree(1, "branch")
        self.assertFalse((self.root / "empty/s001_branch").exists())
        with self.assertRaises(ValueError):
            self.mvcc.ensure_branch_worktree(1, "../../escape")

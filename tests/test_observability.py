"""Reports must never expose raw campaign contents or accept arbitrary file paths."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from verl_rsi.observability import _server, _snapshot, export_run, status


PATCH = r"""diff --git a/verl_rsi_actor.json b/verl_rsi_actor.json
new file mode 100644
index 0000000..a323afd
--- /dev/null
+++ b/verl_rsi_actor.json
@@ -0,0 +1 @@
+{"ppo_max_token_len_per_gpu":8192}
\ No newline at end of file
"""


def write(path, **data):
    path.write_text(json.dumps(data), encoding="utf-8")


class Reports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.run = run = root / "hv-example"
        self.trial = trial = run / "trials/probe-test"
        trial.mkdir(parents=True)
        write(run / "adapter.json", policy={"devices": 2, "steps": 5, "warmup": 1},
              training_backend="megatron", rollout_backend="sglang", other="secret")
        write(run / "state.json", status="running", current_step=1, max_steps=2, author="secret",
              config={"codex_api_key": "secret"}, workflow_version=2, best_metrics={"tokens_per_s": 95})
        write(run / "steps.jsonl", step=1, accepted=True, improved=True, applied_steering=["secret"],
              eval_metrics={"tokens_per_s": 95, "speedup": 1.1, "stdout_tail": "secret"},
              workflow_mutations=[{"rule": "partition_mvcc_scopes", "action": "secret"}])
        write(run / "memory_audit.jsonl", action="query", hit_count=2, query="secret")
        write(run / "dag_gantt.json", steps=[{"step": 1, "nodes": [
            {"node_id": "probe_0", "status": "ok", "duration_s": 32.3, "gpus_requested": 2,
             "depends_on": ["explore_0"], "worktree_path": "secret", "start_offset_s": 1.1}]}])
        write(trial / "settings.json", worktree="/secret/s001_branch_0", knobs={
            "VRSI_MEMORY": "0.43", "VRSI_MAX_SEQS": "secret", "other": "secret"})
        write(trial / "result.json", metrics={"accepted": True, "tokens_per_s": 95},
              stats={"rows": [{"loss": .2, "reward": .3, "throughput": 47.5, "raw": "secret"}],
                     "phase_seconds": {"gen": 2.7, "update_actor": 5.2, "secret": 1}})
        (run / "best.patch").write_text(PATCH)
        (trial / "train.log").write_text("secret")
        (run / "session_history.jsonl").write_text("secret")

    def test_live_status_when_last_event_incomplete(self):
        write(self.run / "summary.json", status="paused", best_tps=20)
        with (self.run / "steps.jsonl").open("a") as f:
            f.write('\n{"step": 2,')
        result = status(self.run)
        self.assertEqual(result["last_round"]["step"], 1)
        self.assertEqual(result["last_round"]["changes"], ["partition_mvcc_scopes"])
        self.assertEqual(result["last_dag"]["nodes"][0]["depends_on"], ["explore_0"])
        self.assertEqual(result["best_tps"], 95)
        self.assertEqual(result["memory"]["hits"], 2)
        self.assertNotIn("secret", json.dumps(result))

    def test_numeric_patch_export_and_summary(self):
        write(self.run / "state.json", status="completed")
        out = export_run(self.run, self.root / "export")
        with ZipFile(out) as archive:
            self.assertEqual(archive.read("best.patch").decode(), PATCH)
            self.assertTrue(json.loads(archive.read("summary.json"))["patch_included"])
            trial, = json.loads(archive.read("trials.json"))
            self.assertEqual(trial["knobs"], {"VRSI_MEMORY": 0.43})
            self.assertEqual(trial["step"], 1)
            self.assertEqual(trial["phase_seconds"]["gen"], 2.7)
            self.assertNotIn(b"secret", b"".join(archive.read(n) for n in archive.namelist()))
        with self.assertRaises(FileExistsError):
            export_run(self.run, out)

    def test_simulation_label_in_status_and_export(self):
        write(self.run / "adapter.json", simulation=True, simulation_notice="secret")
        live = status(self.run)
        self.assertTrue(live["simulation"])
        self.assertIn("未启动 GPU 训练", live["simulation_notice"])
        write(self.run / "state.json", status="completed")
        with ZipFile(export_run(self.run, self.root)) as archive:
            summary = json.loads(archive.read("summary.json"))
            self.assertTrue(summary["simulation"])
            self.assertEqual(summary["simulation_notice"], live["simulation_notice"])
            self.assertNotIn("secret", json.dumps(summary))

    def test_simulation_label_survives_partial_snapshots(self):
        for filename in ("adapter.json", "state.json", "summary.json"):
            with self.subTest(filename=filename):
                path = self.run / filename
                write(path, simulation=True)
                self.assertTrue(_snapshot(self.run)["summary"]["simulation"])
                write(path, simulation="false")
                self.assertNotIn("simulation", status(self.run))
                self.assertNotIn("simulation_notice", status(self.run))

    def test_omit_entire_patch_if_source_or_unrecognized_config(self):
        write(self.run / "state.json", status="completed")
        for index, raw in enumerate((PATCH + "diff --git a/secret b/secret\n", PATCH.replace("8192", '"secret"'))):
            (self.run / "best.patch").write_text(raw)
            with ZipFile(export_run(self.run, self.root / f"{index}.zip")) as archive:
                self.assertNotIn("best.patch", archive.namelist())
                self.assertFalse(json.loads(archive.read("summary.json"))["patch_included"])

    def test_reject_symlink_and_non_finite_metrics(self):
        (self.run / "trials/probe-forged").symlink_to(self.trial)
        write(self.run / "summary.json", speedup=float("nan"))
        (self.run / "best.patch").unlink()
        (self.run / "best.patch").symlink_to(self.trial / "train.log")
        snapshot = _snapshot(self.run)
        self.assertEqual(len(snapshot["trials"]), 1)
        self.assertNotIn("NaN", json.dumps(snapshot, allow_nan=False))
        with ZipFile(export_run(self.run, self.root)) as archive:
            self.assertNotIn("best.patch", archive.namelist())

    def test_local_dashboard_is_read_only(self):
        (self.root / "hv-link").symlink_to(self.run)
        with _server(self.root, 0) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            address = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(address, timeout=5) as response:
                    self.assertIn(b"HV-RSI", response.read())
                    self.assertIn("connect-src 'self'", response.headers["Content-Security-Policy"])
                with urlopen(address + "/api/runs", timeout=5) as response:
                    self.assertEqual([r["run_id"] for r in json.load(response)], ["hv-example"])
                with urlopen(address + "/api/runs/hv-example", timeout=5) as response:
                    self.assertNotIn(b"secret", response.read())
                for path in ("/api/runs/hv-link", "/api/runs/..", "/api/runs/hv-example/state.json",
                             "/api/runs/%2e%2e%2fstate.json", "/state.json"):
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(address + path, timeout=5)
                    self.assertEqual(ctx.exception.code, 404)
                for req, code in [(Request(address, headers={"Host": "example.invalid"}), 403),
                                  (Request(address, data=b"bad"), 501)]:
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(req, timeout=5)
                    self.assertEqual(ctx.exception.code, code)
            finally:
                server.shutdown()
                worker.join()

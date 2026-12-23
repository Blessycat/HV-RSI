"""Safety and rendering contracts for the single-file report."""
import base64
import hashlib
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import test_observability
from verl_rsi.__main__ import dispatch, parser
from verl_rsi.observability import _server
from verl_rsi.report import export_html, refresh_report, render_html


def payload(page):
    return json.loads(page.split('id="evidence">', 1)[1].split("</script>", 1)[0])


class OfflineReport(unittest.TestCase):
    setUp = test_observability.Reports.setUp

    def test_self_contained_allowlist_and_script_hash(self):
        page = render_html(self.run)
        self.assertNotIn("secret", page)
        self.assertNotIn("fetch(", page)
        self.assertNotIn("innerHTML", page)
        self.assertNotRegex(page, r"<(?:script|link|img)\b[^>]*\b(?:src|href)=")
        self.assertIn("default-src 'none'", page)
        program = page.split("<script>", 1)[1].split("</script>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(program.encode()).digest()).decode()
        self.assertIn(f"script-src 'sha256-{digest}'", page)
        data = payload(page)["campaigns"][0]
        self.assertEqual(data["trials"][0]["phase_seconds"], {"gen": 2.7, "update_actor": 5.2})
        self.assertEqual(data["workflow"][0]["nodes"][0]["id"], "probe_0")

    def test_show_step_count_without_exporting_seed_material(self):
        group = "a" * 64
        ref = self.run / "baseline.json"
        ref.write_text(json.dumps({"sampling_digests": [group, "b" * 64]}))
        path = self.trial / "result.json"
        data = json.loads(path.read_text())
        data["stats"]["sampling_digests"] = [group]
        path.write_text(json.dumps(data))
        html = render_html(self.run)
        self.assertEqual(payload(html)["campaigns"][0]["trials"][0]["paired_steps"], 1)
        self.assertNotIn(group, html)
        ref.write_text(json.dumps({"sampling_digests": ["c" * 64]}))
        self.assertNotIn("paired_steps", payload(render_html(self.run))["campaigns"][0]["trials"][0])

    def test_export_new_only_and_escaped_data(self):
        other = self.root / "a<&>雪\u2028"
        other.mkdir()
        (other / "summary.json").write_text('{"simulation":true}')
        dest = self.root / "new" / "output.html"
        args = parser().parse_args(["export", str(self.run), "--out", str(dest), "--include-run", str(other)])
        self.assertEqual(dispatch(args), {"report": str(dest)})
        html = dest.read_text(encoding="utf-8")
        self.assertNotIn("a<&>", html)
        self.assertIn(r"\u003c\u0026\u003e", html)
        self.assertEqual(payload(html)["campaigns"][1]["summary"]["run_id"], other.name)
        self.assertTrue(payload(html)["campaigns"][1]["summary"]["simulation"])
        with self.assertRaises(FileExistsError):
            dispatch(args)
        with self.assertRaisesRegex(ValueError, "html"):
            dispatch(parser().parse_args(["export", str(other), "--out", str(self.root / "out.zip"),
                                          "--include-run", str(self.run)]))

    def test_refresh_owns_only_its_own_regular_file(self):
        target = self.run / "report.html"
        refresh_report(self.run)
        self.assertTrue(target.exists())
        (self.run / "state.json").write_text('{"status":"failed"}')
        refresh_report(self.run)
        self.assertEqual(payload(target.read_text())["campaigns"][0]["summary"]["status"], "failed")
        target.write_text("user file")
        refresh_report(self.run)
        self.assertEqual(target.read_text(), "user file")
        target.unlink()
        target.symlink_to(self.trial / "train.log")
        refresh_report(self.run)
        self.assertTrue(target.is_symlink())
        self.assertEqual(target.read_text(), "secret")
        with self.assertRaises(FileExistsError):
            export_html(self.run, target)

    def test_matched_prefix_and_diagnostic_isolation(self):
        ref = self.run / "trials/baseline-test"
        ref.mkdir()
        rows = [dict(step_time_s=duration, tokens=100, gen=1) for duration in (40, 10, 2, 3, 5)]
        for path, values in ((ref, rows), (self.trial, rows[:2])):
            result = dict(stats=dict(rows=values), metrics=dict(accepted=True, details={"errors": {"kl_tol": .01}}))
            (path / "result.json").write_text(json.dumps(result))
        diag = self.root / "profile.json"
        diag.write_text(json.dumps({"source": "torch_npu", "trace": {"device_kernels": 80, "forward_count": 2,
              "kernel_span_ms": 8, "kernel_union_ms": 2, "coverage": 99, "user_data": "secret"},
              "steps": [{"step": 1, "sample": "secret", "cards": {"secret": {"median_gap_ms": 11}}}]}))
        html = render_html(self.run, profile_base=diag)
        self.assertNotIn("secret", html)
        report = payload(html)
        self.assertEqual(report["profiles"]["base"]["trace"]["coverage"], .25)
        self.assertEqual(report["profiles"]["base"]["steps"][0]["median_gaps_ms"], [11])
        base, trial = report["campaigns"][0]["trials"]
        self.assertEqual(base["reference_tps"], 20)
        self.assertEqual(trial["reference_tps"], 10)
        self.assertEqual(trial["errors"], {"kl_tol": .01})
        diag.write_text('{"source":"torch_npu","trace":{"kernel_span_ms":1,"kernel_union_ms":2}}')
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            render_html(self.run, profile_base=diag)

    def test_download_uses_run_registry(self):
        with _server(self.root, 0) as server:
            url = f"http://127.0.0.1:{server.server_port}/reports/"
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
            worker.start()
            try:
                with urlopen(url + self.run.name, timeout=5) as res:
                    self.assertIn("attachment", res.headers["Content-Disposition"])
                    self.assertEqual(res.headers["Cache-Control"], "no-store")
                    self.assertNotIn(b"secret", res.read())
                for name in ("..", "hv-example/trials", "%2e%2e", "missing"):
                    with self.assertRaises(HTTPError) as failure:
                        urlopen(url + name, timeout=5)
                    self.assertEqual(failure.exception.code, 404)
            finally:
                server.shutdown()
                worker.join(5)

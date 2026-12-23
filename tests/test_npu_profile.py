"""Synthetic interval tests only. These fixtures never enter an experiment."""
import tempfile
import unittest
from pathlib import Path

from verl_rsi.npu_profile import kernel_window, summarize_trace


class KernelTrace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rank = self.root / "rank0_ascend_pt"
        self.csv = self.rank / "ASCEND_PROFILER_OUTPUT/kernel_details.csv"
        self.csv.parent.mkdir(parents=True)
        self.info = self.rank / "profiler_info_0.json"
        self.info.write_text('{"end_info":{"time":1}}')
        self.csv.write_text("Start Time(us),Duration(us)\n1003,6\n1000,5\n1012,3\n1001,1\n")

    def test_union_deduplicates_nested_and_overlapping_spans(self):
        trace = summarize_trace(self.root)
        self.assertEqual(trace, summarize_trace(self.rank / ".."))
        self.assertEqual(trace["device_kernels"], 4)
        self.assertAlmostEqual(trace["kernel_span_ms"], .015)
        self.assertAlmostEqual(trace["kernel_union_ms"], .012)
        self.assertAlmostEqual(trace["kernel_sum_ms"], .015)
        self.assertAlmostEqual(trace["coverage"], .8)

    def test_single_device_and_optional_api_counts(self):
        self.assertNotIn("launch_calls", summarize_trace(self.root))
        api = self.csv.with_name("api_statistic.csv")
        api.write_text("Level,API Name,Count\nacl,aclrtLaunchKernelWithHostArgs,17\n"
                       "acl,aclmdlRIExecuteAsync,3\nother,aclrtLaunchKernel,20\n")
        trace = summarize_trace(self.root)
        self.assertEqual((trace["launch_calls"], trace["replay_calls"]), (17, 3))
        api.write_text("Level,API Name,Count\nacl,aclmdlRIExecuteAsync,-8\n")
        with self.assertRaisesRegex(ValueError, "negative ACL"):
            summarize_trace(self.root)
        self.csv.write_text("Device_id,Start Time(us),Duration(us)\n0,1,2\n1,1,4\n")
        with self.assertRaisesRegex(ValueError, "single device"):
            kernel_window(self.csv)

    def test_bad_capture_rejected(self):
        self.info.write_text("{}")
        with self.assertRaises(ValueError):
            summarize_trace(self.root)
        for raw in ("", "1,nan", "0,0", "2,-1", "oops,1", "3,Infinity"):
            self.csv.write_text("Start Time(us),Duration(us)\n" + raw)
            with self.assertRaises(ValueError):
                kernel_window(self.csv)
        more = self.root / "rank1_ascend_pt" / "ASCEND_PROFILER_OUTPUT/kernel_details.csv"
        more.parent.mkdir(parents=True)
        more.write_text(self.csv.read_text())
        with self.assertRaisesRegex(ValueError, "one analyzed rank"):
            summarize_trace(self.root)

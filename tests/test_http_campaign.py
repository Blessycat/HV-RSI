"""Exercise the CLI, HTTP agent, synthetic training and promotion without network services."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from threading import Thread
import unittest
from unittest.mock import patch

import test_campaign


class Chat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if (self.path != "/v1/chat/completions" or request["model"] != "fixture"
                or self.headers.get("Authorization") != "Bearer test-only"):
            return self.send_error(400)
        prompt = request["messages"][-1]["content"]
        if "You are Explorer `explore_0`" in prompt:
            reply = '{"knobs":{"max_num_seqs":128}}'
        elif "You are Explorer `explore_1`" in prompt:
            reply = '{"knobs":{"ppo_max_token_len_per_gpu":8192}}'
        else:
            # Simulate an accidental credential echo from the planner.
            reply = "Tune both branches. " + self.headers["Authorization"]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())


class HttpCampaign(unittest.TestCase):
    setUp = test_campaign.Campaign.setUp

    def test_http_promotion_and_redaction(self):
        with HTTPServer(("127.0.0.1", 0), Chat) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1"
                with patch.dict(os.environ, OPENAI_BASE_URL=url, no_proxy="127.0.0.1"):
                    run = test_campaign.Campaign.campaign(
                        self, "good", "run", "--agent", "openai", "--model", "fixture")
            finally:
                server.shutdown()
                thread.join()

        summary = json.loads((run / "summary.json").read_text())
        self.assertAlmostEqual(summary["speedup"], 10 / 7, places=3)
        self.assertNotEqual(summary["base"], summary["verified_best"])
        head = test_campaign.git(run / "target", "rev-parse", "HEAD").strip()
        self.assertEqual(head, summary["verified_best"])
        self.assertIn("[redacted]", (run / "session_history.jsonl").read_text())
        for path in run.parent.rglob("*"):
            if path.is_file():
                self.assertFalse(b"test-only" in path.read_bytes(), str(path))

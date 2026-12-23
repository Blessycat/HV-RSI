"""Coding agent contracts. No GPU, login or external service required."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from verl_rsi.agents import CodexClient, CodexConfig
from verl_rsi.core.controller import agent_config
from verl_rsi.core.dag_scheduler import DAGNode
from verl_rsi.planning import explore


class AgentTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.session = self.root / "session_history.jsonl"
        env = patch.dict(os.environ, {"PATH": os.environ["PATH"], "CODEX_SANDBOX_MODE": "danger-full-access"},
                         clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_cli_sandbox_roles_and_final_text(self):
        binary = self.root / "codex-test"
        binary.write_text(f"#!{sys.executable}\n" + """
import sys, json, os
assert sys.argv[1] == "exec" and "--json" in sys.argv
assert "--dangerously-bypass-approvals-and-sandbox" not in sys.argv
assert "--add-dir" not in sys.argv and "CODEX_SANDBOX_MODE" not in os.environ
assert "ANTHROPIC_API_KEY" not in os.environ and "GH_TOKEN" not in os.environ
assert not any(k.startswith("HV_RSI_MEMORY_SKILL_") for k in os.environ)
assert sys.argv[sys.argv.index("-C")+1] == os.getcwd()
assert sys.argv[sys.argv.index("-s")+1] == sys.argv[-1].rsplit("[TASK]", 1)[-1].strip()
print(json.dumps({"type":"item.completed","item":{"type":"reasoning","text":"ignored"}}))
print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"answer"}}))
print(json.dumps({"type":"turn.completed","usage":{"input_tokens":14,"output_tokens":7}}))
""")
        binary.chmod(0o700)
        os.environ.update(CODEX_BIN=str(binary), ANTHROPIC_API_KEY="unused-key", GH_TOKEN="secret-ignored",
                          HV_RSI_MEMORY_SKILL_TOKEN="memory-test-token",
                          HV_RSI_MEMORY_SKILL_CMD="unused command", HV_RSI_MEMORY_SKILL_URL="unused url")
        client = CodexClient(CodexConfig(session_file=self.session))
        for agent, request, expected in [("plan_root", False, "read-only"),
                                        ("stage_evolver", True, "read-only"),
                                        ("explore_0", True, "workspace-write"),
                                        ("explore_1", False, "read-only")]:
            answer = client.complete(expected, agent_id=agent, cwd=self.root, write_access=request)
            self.assertEqual(answer.content, "answer")
            self.assertEqual(answer.total_tokens, 21)
        with self.assertRaises(ValueError):
            client.complete("test", agent_id="explore_0", write_access=True, extra_writable_dirs=["/tmp"])
        self.assertNotIn("ignored", self.session.read_text())

    def test_provider_protocols_and_edit_json(self):
        plan = json.dumps({"knobs": {"ppo_max_token_len_per_gpu": 8192}})
        os.environ.update(OPENAI_API_KEY="test-openai", ANTHROPIC_API_KEY="test-anthropic")
        for provider, style, endpoint, data in (
            ("openai", "chat_completions", "https://api.openai.com/v1/chat/completions",
             {"choices": [{"message": {"content": plan}}], "usage": {"prompt_tokens": 3, "completion_tokens": 4}}),
            ("openai", "responses", "https://api.openai.com/v1/responses",
             {"output": [{"content": [{"type": "output_text", "text": plan}]}],
              "usage": {"input_tokens": 3, "output_tokens": 4}}),
            ("anthropic", "", "https://api.anthropic.com/v1/messages",
             {"content": [{"type": "text", "text": plan}], "usage": {"input_tokens": 3, "output_tokens": 4}}),
        ):
            with self.subTest(style=style), patch("urllib.request.build_opener") as opener:
                config = CodexConfig(mode=provider, model="coding-model", endpoint_style=style)
                opener.return_value.open.return_value = io.BytesIO(json.dumps(data).encode())
                answer = CodexClient(config).complete("generate", agent_id="explore_0", timeout_s=17)
                self.assertEqual(answer.content, plan)
                self.assertEqual(answer.total_tokens, 7)
                call = opener.return_value.open.call_args
                self.assertEqual(call.kwargs["timeout"], 17)
                req = call.args[0]
                self.assertEqual(req.full_url, endpoint)
                payload = json.loads(req.data)
                self.assertEqual(payload["model"], "coding-model")
                self.assertEqual(payload["input" if style == "responses" else "messages"][-1]["content"], "generate")
                if provider == "anthropic":
                    self.assertEqual(req.get_header("X-api-key"), "test-anthropic")
                    self.assertIsNone(req.get_header("Authorization"))
                else:
                    self.assertEqual(req.get_header("Authorization"), "Bearer test-openai")
                    self.assertIsNone(req.get_header("X-api-key"))

    @patch("urllib.request.build_opener")
    def test_http_explorer_only_applies_its_own_knobs(self, opener):
        os.environ["OPENAI_API_KEY"] = "test-openai"
        cfg = dict(agent="openai", model="optimizer", rollout_backend="sglang",
                   goal="Optimize throughput", allow_source_edits=False)
        client = CodexClient(agent_config(cfg, self.root))
        node = DAGNode.from_dict(dict(id="explore_0", role="SGLang rollout", type="explore"))

        def propose(data):
            body = {"choices": [{"message": {"content": json.dumps(data)}}]}
            opener.return_value.open.return_value = io.BytesIO(json.dumps(body).encode())
            return explore(client, cfg, node, self.root, 1, "Consider adjusting rollout concurrency")

        proposal = self.root / "verl_rsi_rollout.json"
        propose({"knobs": {"max_num_seqs": 128}})
        self.assertEqual(json.loads(proposal.read_text()), {"max_num_seqs": 128, "gpu_memory_utilization": 0.5})
        for bad in ({"knobs": {"ppo_max_token_len_per_gpu": 8192}},
                    {"knobs": {"backend": "vllm"}}, {"file_edits": []}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                propose(bad)
        self.assertFalse((self.root / "verl_rsi_actor.json").exists())
        self.assertEqual(json.loads(proposal.read_text())["max_num_seqs"], 128)

    @patch("urllib.request.build_opener")
    def test_context_steering_resume_and_redaction(self, opener):
        inbox = self.root / "control.jsonl"
        inbox.write_text('{"action":"inject","instruction":"temporary"}\n')
        config = CodexConfig(mode="openai", model="model", api_key="test-secret",
                             base_url="https://example.invalid/v1", session_file=self.session,
                             control_inbox_file=inbox)
        captured = []

        def request(req, **kwargs):
            captured.append(req.data.decode())
            data = {"choices": [{"message": {"content": "reply test-secret"}}]}
            return io.BytesIO(json.dumps(data).encode())

        opener.return_value.open.side_effect = request
        client = CodexClient(config)
        client.inject_steering("persistent", sticky=True)
        first = client.complete("shared test-secret", agent_id="plan_root", metadata={"api_key": "test-secret"})
        self.assertEqual(first.applied_steering, ["persistent", "temporary"])
        self.assertEqual(client.complete("rollout", agent_id="explore_0").applied_steering, ["persistent"])
        client.complete("actor", agent_id="explore_1")
        self.assertIn("shared", captured[-1])
        self.assertNotIn("rollout", captured[-1])
        self.assertNotIn("temporary", captured[-1])
        self.assertNotIn("test-secret", str(config.to_dict()) + repr(config) + str(captured) + self.session.read_text())
        self.assertNotIn("test-secret", first.content)
        with self.session.open("a") as stream:
            stream.write("incomplete record\n")
        reloaded = CodexClient(config)
        self.assertEqual(reloaded.get_usage_summary(), client.get_usage_summary())
        self.assertEqual(reloaded.get_usage_summary()["estimated_calls"], 3)
        self.assertEqual(reloaded.get_usage_summary()["by_agent"]["explore_1"]["calls"], 1)
        self.assertEqual(reloaded.get_recent_context(0), [])

    @patch("subprocess.run")
    def test_concurrent_writers(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout='{"type":"agent_message","text":"done"}')
        agent = CodexClient(CodexConfig(codex_bin=sys.executable, session_file=self.session))
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(agent.complete, [str(i) for i in range(12)]))
        turns = [json.loads(line)["turn_id"] for line in self.session.read_text().splitlines()]
        self.assertEqual(turns, list(range(1, 13)))
        self.assertEqual(len(results), 12)

    def test_missing_credentials_and_offline_disabled(self):
        with self.assertRaises(ValueError):
            CodexConfig(mode="offline")
        with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
            CodexConfig(mode="anthropic", model="configured").validate()
        with self.assertRaisesRegex(ValueError, "explicit model"):
            CodexConfig(mode="openai", api_key="test-secret").validate()
        with self.assertRaisesRegex(ValueError, "without credentials"):
            CodexConfig(mode="openai", api_key="test-secret", model="model",
                        base_url="https://user:password@example.invalid").validate()

    @patch("urllib.request.build_opener")
    @patch("subprocess.run")
    def test_error_never_becomes_a_candidate(self, run, opener):
        agent = CodexClient(CodexConfig(mode="cli", codex_bin=sys.executable))
        run.return_value = subprocess.CompletedProcess([], 1, stderr="sensitive-stderr")
        with self.assertRaises(RuntimeError) as failure:
            agent.complete("test")
        self.assertNotIn("sensitive-stderr", str(failure.exception))
        run.return_value = subprocess.CompletedProcess([], 0, stdout='{"type":"turn.failed"}')
        with self.assertRaises(RuntimeError):
            agent.complete("test")
        run.side_effect = subprocess.TimeoutExpired("sensitive-prompt", 1)
        with self.assertRaisesRegex(RuntimeError, "exceeded") as timeout:
            agent.complete("test")
        self.assertNotIn("sensitive-prompt", str(timeout.exception))
        self.assertEqual(agent.get_usage_summary()["call_count"], 0)
        http = CodexClient(CodexConfig(mode="openai", model="test", api_key="test-secret"))
        opener.return_value.open.side_effect = urllib.error.HTTPError(
            "https://example.invalid", 401, "test-secret", {}, io.BytesIO(b"test-secret"))
        with self.assertRaisesRegex(RuntimeError, "401") as failure:
            http.complete("test")
        self.assertNotIn("test-secret", str(failure.exception))
        self.assertEqual(http.get_usage_summary()["call_count"], 0)

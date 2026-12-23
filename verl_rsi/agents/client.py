# SPDX-License-Identifier: Apache-2.0
# Derived from redai-studio/RedRSI-RL codex_api/client.py at
# ad8ba7bac6747e849553eeb49ab87dcdd6450c6e, under the Apache License 2.0.
# Modified for HV-RSI: local session management, provider isolation, guarded CLI
# permissions and explicit failures instead of synthetic fallback completions.
"""Coding agents for veRL experiments. These APIs are independent of rollout."""
from __future__ import annotations

import dataclasses
import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


@dataclass
class CodexConfig:
    mode: str = "cli"
    model: str = ""
    api_key: str = field(default="", repr=False)
    base_url: str = field(default="", repr=False)
    endpoint_style: str = ""
    proxy: str = field(default="", repr=False)
    codex_bin: str = field(default_factory=lambda: os.getenv("CODEX_BIN", "codex"))
    reasoning_effort: str = field(default_factory=lambda: os.getenv("CODEX_REASONING_EFFORT", "high"))
    session_file: str | Path | None = None
    control_inbox_file: str | Path | None = None
    max_context_turns: int = 8
    timeout_s: int = 600

    def __post_init__(self):
        self.mode = {"codex": "cli", "http": "openai"}.get(self.mode, self.mode)
        if self.mode == "auto":
            self.mode = "openai" if self.api_key or os.getenv("CODEX_API_KEY") or os.getenv("OPENAI_API_KEY") else "cli"
            if self.mode == "cli" and os.getenv("ANTHROPIC_API_KEY"):
                self.mode = "anthropic"
        self.proxy = self.proxy or os.getenv("CODEX_PROXY", "")
        self.model = self.model or os.getenv("CODEX_MODEL", "")
        if self.mode == "anthropic":
            self.model = self.model or os.getenv("ANTHROPIC_MODEL", "")
            self.api_key = self.api_key or os.getenv("ANTHROPIC_API_KEY", "")
            self.base_url = self.base_url or os.getenv("ANTHROPIC_BASE_URL", "") or "https://api.anthropic.com/v1"
            self.endpoint_style = "anthropic"
        elif self.mode == "openai":
            self.api_key = self.api_key or os.getenv("CODEX_API_KEY") or os.getenv("OPENAI_API_KEY", "")
            self.base_url = (self.base_url or os.getenv("CODEX_BASE_URL")
                             or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1")
            self.endpoint_style = self.endpoint_style or os.getenv("CODEX_ENDPOINT_STYLE", "chat_completions")
            if self.endpoint_style not in ("chat_completions", "responses"):
                raise ValueError("CODEX_ENDPOINT_STYLE must be chat_completions or responses")
        elif self.mode != "cli":
            raise ValueError("choose a coding agent: cli, openai or anthropic")

    def validate(self) -> None:
        """Check prerequisites locally, without spending tokens or contacting a provider."""
        if self.timeout_s <= 0 or self.max_context_turns < 0:
            raise ValueError("invalid coding agent timeout or history length")
        if self.mode == "cli":
            if not shutil.which(self.codex_bin):
                raise RuntimeError("Codex CLI not found. Set CODEX_BIN to its executable.")
            return
        if not self.model or self.model in ("auto", "default"):
            raise ValueError("an HTTP coding agent requires an explicit model or CODEX_MODEL")
        if not self.api_key:
            variable = "ANTHROPIC_API_KEY" if self.mode == "anthropic" else "OPENAI_API_KEY or CODEX_API_KEY"
            raise ValueError(f"set {variable} for the selected coding agent")
        parsed = urlsplit(self.base_url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or
                parsed.username is not None or parsed.query or parsed.fragment):
            raise ValueError("use an HTTP(S) coding agent URL without credentials, query or fragment")

    def to_dict(self) -> dict:
        return {name: str(value) if isinstance(value, Path) else value
                for name, value in dataclasses.asdict(self).items()
                if name not in ("api_key", "proxy", "base_url")}


@dataclass
class CodexResponse:
    turn_id: int
    agent_id: str
    backend: str
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    applied_steering: list[str] = field(default_factory=list)
    raw_metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward authorization headers to a redirected endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _usage(raw: dict, prompt: str, response: str) -> dict:
    """Normalize provider counters and flag the approximation if counters are absent."""
    incoming = raw.get("input_tokens", raw.get("prompt_tokens"))
    outgoing = raw.get("output_tokens", raw.get("completion_tokens"))
    estimated = incoming is None or outgoing is None
    prompt_tokens = int(incoming) if incoming is not None else (len(prompt) + 3) // 4
    completion_tokens = int(outgoing) if outgoing is not None else (len(response) + 3) // 4
    return dict(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                total_tokens=int(raw.get("total_tokens") or prompt_tokens + completion_tokens),
                estimated=estimated)


def _http(config: CodexConfig, system: str, messages: list, timeout: int) -> tuple[str, dict]:
    style = config.endpoint_style
    suffix = {"anthropic": "/messages", "responses": "/responses", "chat_completions": "/chat/completions"}[style]
    base = config.base_url.rstrip("/")
    if not urlsplit(base).path:
        base += "/v1"
    url = base if base.endswith(suffix) else base + suffix
    headers = {"Content-Type": "application/json"}
    payload: dict[str, Any] = {"model": config.model}
    if style == "anthropic":
        headers.update({"x-api-key": config.api_key,
                        "anthropic-version": os.getenv("ANTHROPIC_VERSION", "2023-06-01")})
        payload.update(system=system, messages=messages, max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "8192")))
    else:
        headers["Authorization"] = f"Bearer {config.api_key}"
        items = [{"role": "system", "content": system}, *messages]
        if style == "responses":
            payload.update(input=items, store=False)
            if config.reasoning_effort:
                payload["reasoning"] = {"effort": config.reasoning_effort}
        else:
            payload.update(messages=items)

    handlers = [_NoRedirect()]
    if config.proxy:
        handlers.append(urllib.request.ProxyHandler({"https": config.proxy, "http": config.proxy}))
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        with urllib.request.build_opener(*handlers).open(req, timeout=timeout) as response:
            data = json.load(response)
        if style == "anthropic":
            text = "\n".join(b["text"] for b in data["content"] if b.get("type") == "text")
        elif style == "responses":
            text = data.get("output_text") or "\n".join(
                b["text"] for item in data.get("output", []) for b in item.get("content", [])
                if b.get("type") == "output_text")
        else:
            text = data["choices"][0]["message"]["content"]
        return text, data.get("usage") or {}
    except urllib.error.HTTPError as exc:
        exc.close()
        raise RuntimeError(f"{style} coding agent returned HTTP {exc.code}") from None
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError, IndexError):
        raise RuntimeError(f"{style} coding agent request failed or returned malformed JSON") from None


def _cli(config: CodexConfig, prompt: str, cwd: str | Path | None,
         writable: bool, timeout: int) -> tuple[str, dict]:
    if writable and not cwd:
        raise ValueError("a writable Explorer requires an explicit candidate worktree")
    sandbox = "workspace-write" if writable else "read-only"
    cmd = [config.codex_bin, "exec", "--skip-git-repo-check", "--json", "-s", sandbox]
    if cwd:
        cmd.extend(["-C", str(Path(cwd).resolve())])
    if config.model and config.model not in ("auto", "default"):
        cmd.extend(["--model", config.model])
    if config.reasoning_effort:
        cmd.extend(["-c", "model_reasoning_effort=" + json.dumps(config.reasoning_effort)])
    cmd.append(prompt)
    # Memory services and other tools have separate credentials. Never pass their
    # tokens, memory command lines or service URLs to a coding agent subprocess.
    env = {name: value for name, value in os.environ.items()
           if name != "CODEX_SANDBOX_MODE" and not name.startswith("HV_RSI_MEMORY_SKILL_")
           and (name in {"OPENAI_API_KEY", "CODEX_API_KEY"}
                or not name.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")))}
    if config.proxy:
        env.update(HTTP_PROXY=config.proxy, HTTPS_PROXY=config.proxy)
    if config.api_key:
        env["CODEX_API_KEY"] = config.api_key
    try:
        proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Codex CLI exceeded {timeout}s") from None
    except OSError:
        raise RuntimeError("Codex CLI could not start. Check CODEX_BIN and the worktree.") from None
    if proc.returncode:
        raise RuntimeError(f"Codex CLI exited with status {proc.returncode}. Check login and sandbox support.")
    text, usage = "", {}
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "turn.failed":
            raise RuntimeError("Codex CLI reported a failed turn")
        item = event.get("item", {}) if event.get("type") == "item.completed" else event
        if isinstance(item, dict) and item.get("type") in ("message", "agent_message"):
            text = item.get("text") or item.get("content") or ""
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
    return text, usage


class CodexClient:
    """Share planning context while keeping parallel Explorer conversations separate."""

    def __init__(self, config: CodexConfig | None = None):
        self.config = config or CodexConfig()
        self._lock = threading.Lock()
        self._history: list[dict] = []
        self._sticky: list[str] = []
        self._pending: list[str] = []
        self._read_lines = 0
        sensitive = {self.config.api_key, self.config.proxy}
        sensitive.update(value for key, value in os.environ.items()
                         if key.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PROXY")))
        self._secrets = sorted(filter(None, sensitive), key=len, reverse=True)
        self._session = Path(self.config.session_file) if self.config.session_file else None
        if self._session and self._session.exists():
            with self._session.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict) or not isinstance(record.get("usage"), dict):
                        continue
                    if not all(isinstance(record.get(k), str) for k in ("agent_id", "prompt", "response")):
                        continue
                    if all(isinstance(record["usage"].get(k, 0), int)
                           for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
                        self._history.append(self._clean(record))

    def _clean(self, value):
        if isinstance(value, str):
            for secret in self._secrets:
                if len(secret) >= 6:
                    value = value.replace(secret, "[redacted]")
                elif secret in value:
                    value = re.sub(r"(?<!\w)" + re.escape(secret) + r"(?!\w)", "[redacted]", value)
            return value
        if isinstance(value, dict):
            return {str(k): self._clean(v) for k, v in value.items()
                    if str(k).lower() not in {"api_key", "authorization", "proxy", "token", "password", "secret"}}
        if isinstance(value, (tuple, list)):
            return [self._clean(v) for v in value]
        return value

    def resolve_backend(self) -> str:
        return "http" if self.config.mode == "openai" else self.config.mode

    def inject_steering(self, instruction: str, source: str = "human", sticky: bool = False):
        with self._lock:
            self._enqueue(instruction, sticky)

    def _enqueue(self, instruction, sticky):
        item = self._clean(instruction.strip())
        if item:
            directives = self._sticky if sticky else self._pending
            if item not in directives:
                directives.append(item)

    def pop_steering_for_prompt(self) -> list[str]:
        with self._lock:
            if self.config.control_inbox_file:
                inbox = Path(self.config.control_inbox_file)
                if inbox.is_file():
                    lines = inbox.read_text(encoding="utf-8").splitlines()
                    for line in lines[self._read_lines:]:
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(item, dict) and item.get("action") == "inject" and item.get("instruction"):
                            self._enqueue(str(item["instruction"]), item.get("sticky", False))
                    self._read_lines = len(lines)
            directives = list(dict.fromkeys(self._sticky + self._pending))
            self._pending.clear()
            return directives

    def peek_pending_steering(self) -> list[str]:
        with self._lock:
            return list(dict.fromkeys(self._sticky + self._pending))

    def get_usage_summary(self) -> dict:
        keys = ("prompt_tokens", "completion_tokens", "total_tokens")
        with self._lock:
            by_agent: dict[str, dict[str, int]] = {}
            for turn in self._history:
                bucket = by_agent.setdefault(turn["agent_id"], dict.fromkeys((*keys, "calls"), 0))
                bucket["calls"] += 1
                for key in keys:
                    bucket[key] += turn["usage"].get(key, 0)
            count = len(self._history)
            totals = {k: sum(b[k] for b in by_agent.values()) for k in keys}
            return dict(**totals, by_agent=by_agent, call_count=count, history_turns=count,
                        estimated_calls=sum(bool(t["usage"].get("estimated")) for t in self._history))

    def get_recent_context(self, max_turns: int | None = None, agent_id: str | None = None) -> list[dict]:
        limit = self.config.max_context_turns if max_turns is None else max_turns
        with self._lock:
            matching = [h for h in self._history if not agent_id or h["agent_id"] in
                        (agent_id, "plan_root", "coordinator")]
            return matching[-limit:] if limit > 0 else []

    def complete(
        self, prompt: str, *, system_prompt: str = "You are an ML systems optimization engineer.",
        agent_id: str = "default", cwd: str | Path | None = None, include_history: bool = True,
        write_access: bool = False, extra_writable_dirs: list[str | Path] | None = None,
        timeout_s: int | None = None, metadata: dict[str, Any] | None = None,
    ) -> CodexResponse:
        """Run exactly one real model turn. The controller owns review and application of HTTP edits."""
        self.config.validate()
        started = time.monotonic()
        backend = self.resolve_backend()
        timeout = timeout_s or self.config.timeout_s
        if extra_writable_dirs:
            raise ValueError("agent writes are restricted to the candidate worktree")
        steering = self.pop_steering_for_prompt()
        context = self.get_recent_context(agent_id=agent_id) if include_history else []
        prompt, system_prompt = self._clean(prompt), self._clean(system_prompt)
        messages = []
        for turn in context:
            messages.append({"role": "user", "content": turn["prompt"][:1500]})
            messages.append({"role": "assistant", "content": turn["response"][:1500]})
        task = "[GUIDANCE]\n" + "\n".join(steering) + "\n\n" + prompt if steering else prompt
        history = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        composed = f"[SYSTEM]\n{system_prompt}\n\n[SESSION_CONTEXT]\n{history}\n\n[TASK]\n{task}"
        if backend == "cli":
            writable = write_access and agent_id.startswith("explore_")
            answer, raw_usage = _cli(self.config, composed, cwd, writable, timeout)
        else:
            messages.append({"role": "user", "content": task})
            answer, raw_usage = _http(self.config, system_prompt, messages, timeout)
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("coding agent returned no final text")
        answer = self._clean(answer.strip())
        try:
            usage = _usage(raw_usage, composed, answer)
        except (TypeError, ValueError, AttributeError, OverflowError):
            usage = _usage({}, composed, answer)
        elapsed = round(time.monotonic() - started, 4)
        meta = self._clean(metadata or {})
        with self._lock:
            turn_id = len(self._history) + 1
            model = self.config.model or "default"
            record = dict(turn_id=turn_id, timestamp=time.time(), agent_id=agent_id, backend=backend,
                          model=model, system_prompt=system_prompt, prompt=prompt, applied_steering=steering,
                          response=answer, usage=usage, latency_s=elapsed, metadata=meta)
            if self._session:
                self._session.parent.mkdir(parents=True, exist_ok=True)
                with self._session.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._history.append(record)
        return CodexResponse(turn_id, agent_id, backend, model, answer, usage["prompt_tokens"],
                             usage["completion_tokens"], usage["total_tokens"], elapsed, steering, meta)

"""Read-only, local campaign reporting. Never serve the filesystem or raw logs."""
from __future__ import annotations

import json
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from .adapters import binding, scopes
from .metrics import DIAGNOSTICS, PHASE_FIELDS, PHASES

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_TRIAL_ID = re.compile(r"(baseline|probe|full)-[A-Za-z0-9_-]{1,64}")
_NODE_ID = re.compile(r"plan_root|explore_\d+|probe_\d+|merge_mvcc|verify_full|evolve_dag")
_KNOBS = ("VRSI_MEMORY", "VRSI_MAX_SEQS", "VRSI_ACTOR_TOKENS", "VRSI_LOGPROB_TOKENS",
          "VRSI_NPU_GRAPH", "VRSI_NPU_RESIDENT", "VRSI_NPU_FAST_POLL")
_TOLERANCES = ("loss_tol", "reward_drop", "kl_tol", "token_drift")
_RULES = ("revert_to_best_topology", "partition_mvcc_scopes", "contract_fork_width_on_contention",
          "expand_fork_width_on_plateau", "compress_planner_bubble", "bound_fork_width",
          "reject_invalid_mutation", "insert_prefilter_probes", "downsize_probe_gpus_on_gang_wait",
          "remerge_coupled_scopes_on_saturation", "specialize_parallel_subsystems")
_STATES = ("running", "paused", "completed", "failed", "stopped", "pending", "initializing")
_DEMO_NOTICE = "本次演示使用模拟 Agent 和训练数据，未启动 GPU 训练。吞吐和加速比仅供流程演示。"


def _read(path):
    """Ignore partial snapshots and symlinks, including non-regular files."""
    try:
        if path.is_symlink() or not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""


def _obj(value):
    return value if isinstance(value, dict) else {}


def _items(value):
    return value if isinstance(value, list) else []


def _parse(text):
    try:
        return _obj(json.loads(text))
    except (ValueError, RecursionError):
        return {}


def _json(path):
    return _parse(_read(path))


def _records(path):
    return [row for line in _read(path).splitlines() if (row := _parse(line))]


def _number(value):
    if type(value) in (int, float) and -1e100 < value < 1e100:
        return value
    return None


def _numbers(data, keys):
    return {k: v for k in keys if (v := _number(_obj(data).get(k))) is not None}


def _public_fields(cfg):
    """Allow only identifiers and numeric settings declared by a trusted packaged adapter."""
    try:
        adapter = binding(cfg)
        if cfg.get("format_version", 2) == 2:
            # Older snapshots may have no engine, device or knob flags.
            return adapter, _KNOBS
        keys = tuple(info[0] for branch in scopes(cfg) for info in branch.knobs.values())
        return adapter, keys
    except (KeyError, ValueError, TypeError, OSError, ImportError, AttributeError):
        return None, ()


def _knobs(data, keys=_KNOBS):
    result = {}
    for key in keys:
        raw = _obj(data).get(key)
        if isinstance(raw, str) and re.fullmatch(r"[0-9.]{1,12}", raw):
            try:
                raw = float(raw)
            except ValueError:
                continue
        if _number(raw) is not None:
            result[key] = raw
    return result


def _known(value, choices, default=None):
    return value if isinstance(value, str) and value in choices else default


def _check_run(run):
    if run.is_symlink() or not run.is_dir() or not any(
        (run / k).is_file() and not (run / k).is_symlink()
        for k in ("adapter.json", "state.json", "summary.json", "baseline.json")
    ):
        raise ValueError("not an HV-RSI run directory")


def _overview(run):
    cfg = _json(run / "adapter.json")
    state = _json(run / "state.json")
    summary = _json(run / "summary.json")
    adapter, public_keys = _public_fields(cfg)
    simulation = any(record.get("simulation") is True for record in (cfg, state, summary))
    # A resumed campaign still has the prior pause summary until it finishes.
    if state.get("status") in ("running", "failed"):
        summary = {}
    baseline = _json(run / "baseline.json")
    best = _obj(state.get("best_metrics"))
    initial_tps = (_number(summary.get("baseline_tps")) or _number(baseline.get("tokens_per_s"))
                   or _number(_obj(state.get("baseline_metrics")).get("tokens_per_s")))
    fallback = _known(summary.get("status"), _STATES, "completed") if summary else "baseline" if baseline else "pending"
    revisions = {"base": cfg.get("base"), "verified_best": state.get("verified_best_commit")}
    return {
        "run_id": run.name,
        **({"simulation": True, "simulation_notice": _DEMO_NOTICE} if simulation else {}),
        "status": _known(state.get("status"), _STATES, fallback),
        "current_phase": _known(state.get("current_phase"),
                                (*_STATES, "baseline", "baseline_complete", "search", "round_complete")),
        **{k: v for k, v in revisions.items() if isinstance(v, str) and re.fullmatch("[a-f0-9]{40,64}", v)},
        "adapter": adapter.name if adapter else None,
        "framework": adapter.framework if adapter else None,
        "algorithm": adapter.algorithm if adapter else None,
        "rollout_label": (adapter.rollouts.get(cfg.get("rollout_backend")) if adapter and
                          isinstance(cfg.get("rollout_backend"), str) else None),
        "training_label": (adapter.training_label(cfg) if adapter and
                           cfg.get("training_backend") == adapter.training_backend else None),
        "rollout_backend": _known(cfg.get("rollout_backend", summary.get("rollout_backend")),
                                  adapter.rollouts if adapter else ()),
        "training_backend": _known(cfg.get("training_backend", summary.get("training_backend")),
                                   (adapter.training_backend,) if adapter else ()),
        "device": _known(cfg.get("device", "cuda"), ("cuda", "npu")),
        "agent": _known(cfg.get("agent"), ("grid", "demo", "cli", "openai", "anthropic")),
        "workload": {key: int(value) for key in ("TRAIN_BATCH_SIZE", "ROLLOUT_N")
                     if re.fullmatch("[1-9][0-9]{0,8}", str(value := _obj(cfg.get("workload")).get(key)))},
        "paired_sampling": cfg.get("paired_sampling") is True,
        "trial_cache": cfg.get("trial_cache") is True,
        "agent_calls": _number(_obj(state.get("codex_usage")).get("call_count")),
        "baseline_tps": initial_tps,
        "best_tps": _number(summary.get("best_tps", best.get("tokens_per_s"))),
        "speedup": _number(summary.get("speedup", best.get("speedup"))),
        "best_settings": _knobs(summary.get("best_settings"), public_keys),
        "improved": summary["improved"] if type(summary.get("improved")) is bool else None,
        **_numbers(cfg, ("probe_steps", "probe_min_speedup")),
        "policy": _numbers(cfg.get("policy"), ("devices", "steps", "warmup", *_TOLERANCES)),
        **_numbers(state, ("current_step", "max_steps", "workflow_version", "updated_at", "measured_candidates")),
        **_numbers(summary, ("measured_candidates",)),
    }


def _rounds(run):
    rounds = []
    for row in _records(run / "steps.jsonl"):
        rules = [_obj(m).get("rule") for m in _items(row.get("workflow_mutations"))]
        skipped = _obj(row.get("eval_metrics")).get("short_circuited") is True
        rounds.append({
            **_numbers(row, ("step", "best_speedup", "workflow_version")),
            **({"skipped": True} if skipped else
               _numbers(row.get("eval_metrics"), ("tokens_per_s", "speedup", "step_time_s"))),
            "accepted": row.get("accepted") is True,
            "improved": row.get("improved") is True,
            "changes": [r for r in rules if r in _RULES],
        })
    return rounds


def _workflow(run):
    result = []
    for entry in _items(_json(run / "dag_gantt.json").get("steps")):
        step = _obj(entry)
        nodes = []
        for item in _items(step.get("nodes")):
            node = _obj(item)
            node_id = node.get("node_id")
            if not isinstance(node_id, str) or not _NODE_ID.fullmatch(node_id):
                continue
            nodes.append({
                "id": node_id,
                "depends_on": [k for k in _items(node.get("depends_on")) if isinstance(k, str) and _NODE_ID.fullmatch(k)],
                "status": _known(node.get("status"), (*_STATES, "ok", "rejected", "preempted", "skipped")),
                **_numbers(node, ("gpus_requested", "start_offset_s", "duration_s", "speedup")),
            })
        result.append({**_numbers(step, ("step", "workflow_version")), "nodes": nodes})
    return result


def _memory(run):
    events = _records(run / "memory_audit.jsonl")
    actions = Counter(_known(e.get("action"), ("query", "cite", "write")) for e in events)
    return {"queries": actions["query"], "writes": actions["write"], "citations": actions["cite"],
            "hits": sum(_number(e.get("hit_count")) or 0 for e in events if e.get("action") == "query")}


def _wall_times(run):
    """Older trial snapshots stored process elapsed time only in the controller."""
    records = [_json(run / "state.json").get("baseline_metrics")]
    for step in _records(run / "steps.jsonl"):
        records.extend(_obj(step.get("probes")).values())
        records.append(step.get("eval_metrics"))
    result = {}
    for record in map(_obj, records):
        path = _obj(record.get("details")).get("log")
        seconds = _number(record.get("eval_wall_s"))
        if isinstance(path, str) and seconds is not None and seconds >= 0:
            result[Path(path).parent.name] = seconds
    return result


def _trials(run):
    root = run / "trials"
    if root.is_symlink() or not root.is_dir():
        return []
    result = []
    _, public_keys = _public_fields(_json(run / "adapter.json"))
    elapsed = _wall_times(run)
    streams = _items(_json(run / "baseline.json").get("sampling_digests"))
    for path in root.iterdir():
        match = _TRIAL_ID.fullmatch(path.name)
        if not match or path.is_symlink() or not path.is_dir():
            continue
        config = _json(path / "settings.json")
        trial = _json(path / "result.json")
        metrics = _obj(trial.get("metrics"))
        stats = _obj(trial.get("stats"))
        details = _obj(metrics.get("details"))
        keys = _items(stats.get("sampling_digests"))
        matched = (keys and len(keys) == len(_items(stats.get("rows"))) and keys == streams[:len(keys)]
                   and all(isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k) for k in keys))
        worktree = Path(str(config.get("worktree", ""))).name
        branch = re.fullmatch(r"s(\d{1,8})_(branch_\d+|merged_candidate)", worktree)
        result.append({
            "id": path.name, "kind": match[1], "step": int(branch[1]) if branch else 0,
            "branch": branch[2] if branch else None, "knobs": _knobs(config.get("knobs"), public_keys),
            "accepted": metrics["accepted"] if type(metrics.get("accepted")) is bool else None,
            "failed": [k for k in _items(details.get("failed")) if k in (*_TOLERANCES, "probe_min_speedup")],
            "errors": _numbers(details.get("errors"), _TOLERANCES),
            **({"paired_steps": len(keys)} if matched else {}),
            "other_veto": any(k not in (*_TOLERANCES, "probe_min_speedup") for k in _items(details.get("failed"))),
            **({"eval_wall_s": elapsed[path.name]} if path.name in elapsed else {}),
            **_numbers(metrics, ("speedup", "tokens_per_s", "step_time_s", "eval_wall_s")),
            **_numbers(details, ("reference_tps",)),
            **_numbers(stats, ("per_device_tps", "tokens")),
            "phase_seconds": _numbers(stats.get("phase_seconds") or details.get("phase_seconds"), PHASES),
            "rows": [_numbers(row, ("reward", "kl", "loss", "throughput", "step_time_s", "tokens",
                                    *PHASE_FIELDS.values(), *DIAGNOSTICS.values()))
                     for row in _items(stats.get("rows"))],
        })
    return sorted(result, key=lambda t: (t["step"], ("baseline", "probe", "full").index(t["kind"]),
                                         t["branch"] or "", t["id"]))


def status(run: Path) -> dict:
    """A compact, serializable overview including the most recent round."""
    _check_run(run)
    return {**_overview(run), "memory": _memory(run), "last_round": next(reversed(_rounds(run)), None),
            "last_dag": next(reversed(_workflow(run)), None)}


def _snapshot(run):
    _check_run(run)
    return {"summary": _overview(run), "memory": _memory(run), "rounds": _rounds(run),
            "workflow": _workflow(run), "trials": _trials(run)}


def _config_patch(run):
    # Arbitrary source code may contain credentials. Only export a complete numeric
    # knob patch. Never silently include a partial diff or an unreviewed source edit.
    patch = _read(run / "best.patch")
    config = r"verl_rsi_(?:actor|rollout)\.json"
    key = (r'"(?:gpu_memory_utilization|max_num_seqs|ppo_max_token_len_per_gpu|log_prob_max_token_len_per_gpu|'
           r'sglang_npu_graph|sglang_resident|fast_poll)"')
    cfg = _json(run / "adapter.json")
    if cfg.get("format_version", 2) != 2:
        adapter, _ = _public_fields(cfg)
        if adapter is None:
            return None
        branches = scopes(cfg)
        config = "(?:" + "|".join(re.escape(b.filename) for b in branches) + ")"
        key = '"(?:' + "|".join(re.escape(k) for b in branches for k in b.knobs) + ')"'
    header = re.compile(
        rf"diff --git a/{config} b/{config}|(?:new|deleted) file mode 100644|"
        rf"index [0-9a-f]+\.\.[0-9a-f]+(?: 100644)?|(?:---|\+\+\+) (?:[ab]/{config}|/dev/null)|"
        r"@@ -[0-9,]+ \+[0-9,]+ @@|\\ No newline at end of file"
    )
    if not patch.startswith("diff --git "):
        return None
    for line in patch.splitlines():
        if not (header.fullmatch(line) or re.fullmatch(r"[+ -][0-9 {}.,:\t]*", re.sub(key, "", line))):
            return None
    return patch


def export_run(run: Path, out: Path) -> Path:
    """Export allowlisted data to a new ZIP. Never include configuration secrets or raw logs."""
    snapshot = _snapshot(run)
    patch = None if snapshot["summary"]["status"] in ("running", "failed") else _config_patch(run)
    snapshot["summary"]["patch_included"] = bool(patch)
    if out.is_dir() or out.suffix.lower() != ".zip":
        out = out / f"{run.name}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as archive:
        for key, value in snapshot.items():
            archive.writestr(key + ".json", json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
        if patch:
            archive.writestr("best.patch", patch)
    return out


def _runs(root):
    runs = {}
    for path in root.iterdir():
        if not _RUN_ID.fullmatch(path.name):
            continue
        try:
            _check_run(path)
        except ValueError:
            continue
        runs[path.name] = path
    return runs


def _server(root: Path, port: int):
    if not root.is_dir():
        raise ValueError("logs_root must be an existing directory")
    page = files(__package__).joinpath("dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Do not log arbitrary request paths or fill the console on every refresh.
            pass

        def do_GET(self):
            allowed = {"127.0.0.1", "localhost"}
            if self.headers.get("Host", "").split(":")[0] not in allowed:
                self.send_error(403)
                return
            request = urlsplit(self.path).path
            download = None
            if request == "/":
                body, mime = page, "text/html"
            elif request.startswith("/reports/") and (run := _runs(root).get(request[len("/reports/"):])):
                from .report import render_html
                body, mime = render_html(run).encode("utf-8"), "text/html"
                download = f'attachment; filename="{run.name}.html"'
            elif request == "/api/runs":
                data = [_overview(run) for run in _runs(root).values()]
                data.sort(key=lambda r: r.get("updated_at", 0), reverse=True)
                body, mime = json.dumps(data, allow_nan=False).encode(), "application/json"
            elif request.startswith("/api/runs/") and (run := _runs(root).get(request[len("/api/runs/"):])):
                body = json.dumps(_snapshot(run), allow_nan=False).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if download:
                self.send_header("Content-Disposition", download)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(logs_root: Path, port: int):
    """Serve only the read-only dashboard and its sanitized JSON on loopback."""
    with _server(logs_root.resolve(), port) as server:
        print(f"HV-RSI dashboard http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return

"""Offline walkthrough with a deterministic planner and a synthetic veRL checkout."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from .backends import ROLLOUTS
from .core.controller import RSIController
from .core.storage import locked
from .gate import ROOT, git, read_knobs
from .recipe import TEMPLATE, arguments
from .runner import prepare
from .score import Policy


class LocalRules:
    """Return structured proposals through the same path as a remote JSON agent."""

    @staticmethod
    def resolve_backend():
        return "offline"

    @staticmethod
    def get_usage_summary():
        return {"call_count": 0, "total_tokens": 0}

    def complete(self, prompt, *, agent_id, cwd, metadata=None, **kwargs):
        if agent_id == "plan_root":
            best = read_knobs(cwd)
            # Use only retrieved local lessons, not the PR titles or the round number.
            lessons = metadata["lessons"]
            slow = [key for key, text in lessons.items() if "probe_min_speedup" in text and "MAX_SEQS=32," in text]
            seqs = int(best["VRSI_MAX_SEQS"])
            budget = int(best["VRSI_ACTOR_TOKENS"])
            next_seqs = seqs // 2 if slow or seqs == 256 else seqs // 4
            self.proposals = {
                "explore_0": {"max_num_seqs": next_seqs},
                "explore_1": {"ppo_max_token_len_per_gpu": budget if slow else budget // 2},
            }
            return SimpleNamespace(content=json.dumps({"proposals": self.proposals, "cited": slow}))
        return SimpleNamespace(content=json.dumps({"knobs": self.proposals[agent_id]}))


def _fixture(root):
    repo = root / "demo-verl"
    trainer = repo / "verl/trainer"
    trainer.mkdir(parents=True)
    (repo / ".hv-rsi-simulation").write_text("Synthetic data only.\n")
    (repo / "verl/__init__.py").touch()
    (trainer / "__init__.py").touch()
    shutil.copyfile(Path(__file__).with_name("demo_trainer.py"), trainer / "main_ppo.py")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=HV-RSI demo", "-c", "user.email=demo@localhost",
        "commit", "-qm", "Synthetic trainer for the offline walkthrough")
    (root / "config.json").write_text("{}")
    for name in ("train.parquet", "val.parquet"):
        (root / name).touch()
    os.environ.update(VERL_SRC=str(repo), MODEL_PATH=str(root),
                      TRAIN_FILE=str(root / "train.parquet"), VAL_FILE=str(root / "val.parquet"))


def _worker(out, backend):
    """Only called in a child process. Keep user settings and services out of the demo."""
    from .__main__ import parser

    with tempfile.TemporaryDirectory(prefix="hv-simulation-") as tmp:
        root = Path(tmp).resolve()
        os.environ.update(HOME=str(root), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                          HV_RSI_MEMORY_SKILL_CMD="", HV_RSI_MEMORY_SKILL_URL="")
        _fixture(root)
        args = parser().parse_args(arguments(TEMPLATE))
        args.out, args.rollout_backend = out, backend
        policy = Policy(len(args.gpus.split(",")), args.steps, args.warmup, args.loss_tol,
                        args.reward_drop, args.kl_tol, args.token_drift)
        run, cfg = prepare(args, policy, simulation=True)
        with locked(run / ".run.lock"):
            summary = RSIController(run, cfg, client=LocalRules()).run()
        rounds = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
        summary["rounds"] = []
        for row in rounds:
            plan = json.loads((run / f"plan_{row['step']:03d}.json").read_text())
            advice = json.loads(plan["plan_response"])
            summary["rounds"].append(dict(
                step=row["step"], improved=row["improved"], speedup=row["best_speedup"],
                verified=not row["eval_metrics"].get("short_circuited", False),
                workflow_version=row["workflow_version"], citations=advice["cited"],
                changes=[m["rule"] for m in row["workflow_mutations"]],
                probes={k: v["details"].get("failed", []) for k, v in sorted(row["probes"].items())},
                max_num_seqs=advice["proposals"]["explore_0"]["max_num_seqs"],
            ))
        return summary


def _show(result, out):
    root = Path(result["run"])
    backend = ROLLOUTS[result["rollout_backend"]].label
    print(f"\nGRPO · {backend} + Megatron（模拟）    基线 {result['baseline_tps']:.0f} tokens/s")
    reasons = {"probe_min_speedup": "吞吐低于门槛", "reward_drop": "奖励下降超限"}
    for row in result["rounds"]:
        decisions = ["参考失败记录"] if row["citations"] else []
        for key, failed in row["probes"].items():
            name = f"生成侧并发上限 {row['max_num_seqs']} " if key == "probe_0" else "训练侧"
            label = "通过" if not failed else "、".join(reasons.get(f, f) for f in failed)
            decisions.append(name + label)
        if not row["verified"]:
            decisions.append("跳过复验")
        else:
            decisions.append("复验后更新最佳配置" if row["improved"] else "保留原配置")
        print(f"第 {row['step']} 轮   {'，'.join(decisions)}   最佳 {row['speedup']:.2f}×")
        if "contract_fork_width_on_contention" in row["changes"]:
            print("          两个候选都被淘汰，下一轮只探索生成侧。")
    print(f"\n模拟完成 · {result['best_tps']:.1f} tokens/s（仅用于演示）")
    print(f"结果目录  {root}")
    print(f"查看记录  python3 -m verl_rsi status {shlex.quote(str(root))}")
    print(f"打开看板  python3 -m verl_rsi ui --out {shlex.quote(str(out))}")
    print("看板地址  http://127.0.0.1:18880")


def start(out, backend, as_json=False):
    for tool in ("git", "bash"):
        if not shutil.which(tool):
            raise RuntimeError(f"Quick Start 需要 {tool}，请先安装并将它加入 PATH。")
    if not as_json:
        print("HV-RSI Quick Start · 离线模拟三轮调优，无 GPU 或模型调用。", flush=True)
    # Do not inherit model keys, training paths, user Git settings, shell startup
    # scripts, proxy settings or an optional remote memory service.
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "TMPDIR")
           if k in os.environ}
    env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-B", "-m", "verl_rsi.quickstart", str(out), backend]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "offline simulation failed")
    result = json.loads(proc.stdout)
    if as_json:
        return result
    _show(result, out)


if __name__ == "__main__":
    try:
        if len(sys.argv) != 3 or sys.argv[2] not in ROLLOUTS:
            sys.exit("Use python3 -m verl_rsi quickstart")
        print(json.dumps(_worker(Path(sys.argv[1]).resolve(), sys.argv[2]), allow_nan=False))
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))

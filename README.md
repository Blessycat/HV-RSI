# HV-rsi

用 [RedRSI-RL](https://github.com/redai-studio/RedRSI-RL) 的多 Agent 工作流调优 [veRL](https://github.com/verl-project/verl) 的 GRPO 训练。veRL 负责训练编排，SGLang 负责生成，Megatron 负责 Actor 和 Reference 的计算。

当前配方面向 **单机 CUDA、训推共卡、TP=1**。每次评测都重新启动 veRL 和本地 Ray。未接入 Relax 的常驻引擎热更新，也没有做多机、昇腾或异步分离部署的验证。

## 一轮调优做什么

1. 从本地 veRL 的干净提交复制一份独立 Git 仓库，跑一遍基线。基线失败就停止，暂不调用 Agent。
2. RedRSI 的规划节点查询历史经验。两个 Explorer 并行工作，一个调整 SGLang 显存和请求并发，另一个调整 Megatron 组批的 token 预算。
3. 两份候选各在一个 Git 工作树里，用基线的同一组卡依次跑训练。缺步、非有限数、数值偏差过大、越界改动都会挡在合并前。
4. RedRSI 合并通过检查的改动，重新启动一次 veRL 验证组合效果。仅当复验通过且吞吐超过当前最佳值时，更新最佳提交。
5. 每轮保存试过的参数、结果和工作流变化。同一输出目录下的后续任务可以继续检索经验。实验结束后导出相对初始提交的 `best.patch`。不会向原始仓库提交。

一次 `run --rounds 1` 通常启动 4 个训练进程，分别是基线、两次候选评测、一次合并复验。默认每次 5 步，最多约 20 个训练步。所有候选都失败时跳过合并复验。每轮使用两个分支，保留上游的工作流演化逻辑，固定卡组和分支数。

## 准备环境

以下命令都在 HV-rsi 根目录执行。推荐 Linux、Python 3.10–3.12、Git、Bash。适配层只使用标准库。训练需要已有可运行的 veRL 环境，含 Ray、PyTorch、SGLang、Megatron Core、Megatron Bridge 和对应的 CUDA 扩展。请按 [veRL v0.10.0 的安装说明和依赖](https://github.com/verl-project/verl/tree/v0.10.0) 选择匹配的环境。`run` 还需要已登录的 Codex CLI，`baseline` 和 `compare` 不需要。

```bash
git clone https://github.com/redai-studio/RedRSI-RL.git ../RedRSI-RL
git -C ../RedRSI-RL checkout ad8ba7bac6747e849553eeb49ab87dcdd6450c6e
git clone --branch v0.10.0 https://github.com/verl-project/verl.git ../verl

export REDRSI_SRC="$(realpath ../RedRSI-RL)"
export VERL_SRC="$(realpath ../verl)"
export MODEL_PATH=/models/Qwen3-0.6B
export TRAIN_FILE="$HOME/data/gsm8k/train.parquet"
export VAL_FILE="$HOME/data/gsm8k/test.parquet"
```

使用带 `config.json` 的本地 Hugging Face 模型。训练时关闭在线下载。需要准备 veRL 格式的 GSM8K 数据时，在可联网的 veRL 环境执行以下命令。

```bash
mkdir -p "$HOME/data/gsm8k"
python "$VERL_SRC/examples/data_preprocess/gsm8k.py" --local_save_dir "$HOME/data/gsm8k"
```

启动器优先加载本次实验的 veRL 代码。若训练依赖的其他源码没有安装到当前解释器，可将它们的绝对路径放入 `VRSI_TRAIN_PYTHONPATH`，多项用冒号分隔。保持 veRL 工作区干净，已有本地修改请先提交到自己的分支。

## 先跑基线

```bash
python -m verl_rsi baseline --redrsi "$REDRSI_SRC" --verl "$VERL_SRC" \
  --gpus 0,1 --steps 5 --warmup 1 --out ./runs
```

默认每批 8 条 prompt，每条生成 4 个回答，输入和输出分别限制 512 token。不续训、不保存 checkpoint、不跑验证集评估。基线输出整机和单卡吞吐。若启动失败，先看本次运行目录下 `trials/baseline-*/train.log`。

## 启动调优

```bash
python -m verl_rsi run --redrsi "$REDRSI_SRC" --verl "$VERL_SRC" \
  --gpus 0,1 --rounds 1 --steps 5 --warmup 1 --timeout 3600 --out ./runs
```

每次 `run` 都会重新测基线。`--timeout` 按每个训练进程计秒。`--gpus` 支持 1、2、4、8、16 个互不重复的数字 ID。训练数据量要够跑完指定步数。可以用 `CODEX_MODEL` 选择模型，用 `CODEX_BIN` 指定 CLI 的绝对路径。

默认小批量适合检查链路，可能根本触及不到并发或组批上限。做性能实验前，请换成有代表性的 `TRAIN_BATCH_SIZE` 和 `ROLLOUT_N`，再固定这些值。两者乘积需能整除卡数。多个并发实验请分开 `--out` 目录和卡组。

| 候选文件 | 配置项 | 默认值 | 可选范围 |
| --- | --- | ---: | --- |
| `verl_rsi_rollout.json` | `gpu_memory_utilization` | 0.5 | 0.1–0.9 |
| `verl_rsi_rollout.json` | `max_num_seqs` | 256 | 1–1024 |
| `verl_rsi_actor.json` | `ppo_max_token_len_per_gpu` | 16384 | 1024–65536 |
| `verl_rsi_actor.json` | `log_prob_max_token_len_per_gpu` | 16384 | 1024–65536 |

两个文件都是平铺 JSON 对象，省略的键取默认值。log-prob 预算同时作用于 rollout 和 reference。脚本将 JSON 映射为 Hydra 参数，veRL 自身不会自动读取它们。

默认只接受以上配置的改动。加上 `--allow-source-edits` 会允许实际执行候选修改的 `verl/workers/engine/megatron/` 和 `verl/workers/rollout/sglang_rollout/` 下的 Python 文件。请先在隔离容器里试，限制凭据和可写目录。Git 工作树只能隔离代码版本。Codex 会读取候选源码和历史经验，请确认内容适合发给所选模型服务。

## 如何判定提速

从 veRL 的 console 日志读取 `perf/total_num_tokens`、`perf/time_per_step`、`perf/throughput`。去掉预热步，整机 TPS 等于剩余步的总 token 数除以总耗时，单卡 TPS 再除以卡数。每步用 veRL 报告的单卡吞吐反查这个关系，允许 1% 的相对误差。启动和加载模型的时间不计入 TPS。

| 检查 | 默认阈值 | CLI 选项 |
| --- | ---: | --- |
| 各步 `actor/pg_loss` 绝对差 | ≤ 0.05 | `--loss-tol` |
| 各步 `actor/kl_loss` 绝对差 | ≤ 0.02 | `--kl-tol` |
| 各步 `critic/rewards/mean` 下降量 | ≤ 0.15 | `--reward-drop` |
| 计时窗口总 token 数相对变化 | ≤ 10% | `--token-drift` |

数值检查包含预热步。这些默认值只用于短跑筛选。GRPO 采样存在波动，先用多次相同配置估计自然波动，再设阈值。短跑通过不能证明收敛等价。最后用代表性任务重复验证收益和训练质量。

只想核对已有日志时，可离线运行下面的命令。两份日志都应从第 1 步开始，包含连续的完整窗口。`accepted` 表示通过数值和数据量检查，是否提速看 `speedup`。

```bash
python -m verl_rsi compare --reference base.log --candidate trial.log \
  --devices 2 --steps 5 --warmup 1
```

## 结果与复现

每次运行都会打印独立目录 `runs/hv-...`。`summary.json` 记录初始和最佳提交、吞吐、有效候选次数、最优配置。`trials/*/` 中可以检查具体的 `settings.json`、`train.log` 和成功解析后的 `result.json`。每轮判断见 `steps.jsonl`，跨运行经验在 `runs/experience_bank.json`。没有候选产出完整指标时命令会返回非零状态。正常跑完但没有提速时 `patch` 为空。

复验最佳配置前，确认 `summary.json` 的 `base` 与本地 veRL 的 HEAD 一致。在新工作树应用补丁并提交，再用同一套参数运行 `baseline`。若用了源码搜索，先审查补丁。

```bash
RUN=/absolute/path/to/runs/hv-REPLACE
git -C "$VERL_SRC" worktree add --detach "$RUN/replay" HEAD
git -C "$RUN/replay" apply --check "$RUN/best.patch"
git -C "$RUN/replay" apply "$RUN/best.patch"
git -C "$RUN/replay" add -A
git -C "$RUN/replay" commit -m "Replay HV-rsi candidate"
python -m verl_rsi baseline --redrsi "$REDRSI_SRC" --verl "$RUN/replay" \
  --gpus 0,1 --steps 5 --warmup 1 --out ./runs
```

## 开发和测试

入口在 [__main__.py](verl_rsi/__main__.py)。[runner.py](verl_rsi/runner.py) 接入上游控制器，[gate.py](verl_rsi/gate.py) 控制候选范围并执行[训练脚本](examples/grpo_megatron_sglang.sh)，[metrics.py](verl_rsi/metrics.py) 和 [score.py](verl_rsi/score.py) 解析日志并比较结果。

```bash
python -m pip install hydra-core==1.3.2
REDRSI_SRC="$(realpath ../RedRSI-RL)" VERL_SRC="$(realpath ../verl)" \
  python -B -m unittest discover -s tests -v
```

CPU 测试使用真实的 RedRSI 控制器、Git 工作树、veRL Hydra 配置和日志格式化代码。测试里的 Agent 与训练程序是替身，只检查调度、参数传递、验收和补丁生成。未设置源码目录时，相关集成测试会跳过。当前未完成真实 GPU 训练验收。

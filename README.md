# PostTrain-RSI

PostTrain-RSI 把性能调优分成通用内核、任务策略和框架适配器。当前聚焦 **veRL 的 GRPO 训练**，训练后端为 Megatron，昇腾通过 MindSpeed 适配。现有的 `hv-rsi` 命令和 `verl_rsi` 包名保持兼容。

![通用性能调优内核与 RL 适配器](docs/architecture.svg)

[适配器开发指南](docs/adapters.md) · [源码导读](docs/architecture.md) · [当前 veRL 适配器](verl_rsi/adapters/verl.py)

运行 `python3 -m verl_rsi adapters` 可查看本版本包含的适配器。新框架若能提供相同的训练窗口和 RL 指标，可通过适配器接入现有调优、复验和看板流程。仓库目前只包含一个正式适配器。

默认配方先测量基线，让两个 Agent 分别优化样本生成和训练组批，再用独立复验结果选择要保留的改动。下一轮从已验证的最佳版本出发，结合之前的成功和失败记录继续搜索。

## Quick Start

| 我想做什么 | 入口 | 结果来源 |
| --- | --- | --- |
| 在昇腾 NPU 上试跑小模型 | [昇腾容器与操作指南](docs/ascend.md) | veRL 训练日志，NPU 端到端尚待验证 |
| 使用已有 CUDA 环境 | [GPU 容器指南](docs/cloud.md) | veRL 训练日志，GPU 端到端尚待验证 |
| 在本机看调优流程 | [离线演示](docs/quickstart.md) | 模拟日志，仅用于演示 |

### 昇腾 NPU · Qwen3-0.6B + GSM8K

先选[配好昇腾 veRL 的容器镜像](docs/ascend.md#1-开机前选镜像)。默认用一个逻辑 NPU、SGLang 和 MindSpeed 适配的 Megatron。下面的命令无需调优模型 API Key。

```bash
git clone https://github.com/Blessycat/PostTrain-RSI.git
cd PostTrain-RSI
export HV_NPUS=0
export HV_ROLLOUT=sglang
bash examples/ascend_grpo.sh check
bash examples/ascend_grpo.sh prepare
bash examples/ascend_grpo.sh baseline
```

确认基线有 3 步完整指标后，运行 `bash examples/ascend_grpo.sh grid` 实测两组固定参数。也可配置模型服务后运行 `bash examples/ascend_grpo.sh tune` 让 Agent 提方案。两者都会重测基线，最多再启动 4 次训练。

一张双 Die A3 若映射为 0 和 1，可在检查前设置 `export HV_NPUS=0,1`。使用 vLLM-Ascend 时需换用匹配的镜像，并设置 `export HV_ROLLOUT=vllm`。支持提前挂载模型和数据。

### 离线演示（模拟数据）

在 Linux、macOS 或 WSL 上准备 Python 3.10+、Git 和 Bash。下面三行命令可以跑完一次离线演示，无需安装依赖、GPU、训练数据或 API 密钥。

```bash
git clone https://github.com/Blessycat/PostTrain-RSI.git
cd PostTrain-RSI
python3 -m verl_rsi quickstart
```

你会看到三轮调优。第一轮合并两项改动，第二轮淘汰一个吞吐过低、一个奖励下降的候选。第三轮读取失败记录，缩减到一个探索分支，重新选择生成并发上限。演示用本地规则和模拟日志驱动实际调度与验收流程，输出的加速比仅供理解流程。

```bash
python3 -m verl_rsi ui --out ./runs/quickstart
```

打开 [本地看板](http://127.0.0.1:18880)，点「第 2 轮 · 训练侧」，将指标切到 Reward，就能看到为什么更快的候选也会被淘汰。

**[Quick Start 图文指南](docs/quickstart.md)** · [接入真实 veRL 训练](docs/quickstart.md#3-换成真实的-verl-训练) · [源码导读](docs/architecture.md)

## 技术栈

| 层次 | 当前实现 |
| --- | --- |
| 调优控制 | HV-RSI 内置多 Agent、DAG 调度、Git 工作树隔离、经验检索、评测和工作流演化 |
| 强化学习 | [veRL v0.10.0](https://github.com/verl-project/verl/tree/v0.10.0) 的 GRPO 训练流程 |
| 推理后端 | 默认 SGLang，可选 vLLM。一次实验固定一种 |
| 训练后端 | Actor 和 Reference 都用 Megatron，昇腾通过 MindSpeed 适配 |
| 调优方案 | Codex CLI、OpenAI 兼容 API、Anthropic 兼容 API，或免密钥的单轮固定参数试验 |

HV-RSI 直接包含从 [RedRSI-RL](https://github.com/redai-studio/RedRSI-RL/tree/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e) 移植和改写的通用代码。普通克隆即可获得完整控制器，无需下载或安装 RedRSI-RL。[模型服务接入](docs/agents.md) · [来源说明](NOTICE)

**验证范围**　训练配方针对单机、训推共卡、TP=1。每个候选启动独立的 veRL 训练进程。当前用 CPU 测试控制流程，并用 veRL v0.10.0、v0.9.1 的配置和日志格式做了兼容性测试。NPU 和 GPU 实机训练都待验证，暂未实现常驻引擎热调优。

## 安装

在仓库根目录执行下面的命令安装 `hv-rsi`。控制器只依赖 Python 标准库。也可以在仓库根目录直接使用 `python3 -m verl_rsi` 代替 `hv-rsi`。

```bash
python3 -m pip install -e .
hv-rsi --help
```

只查看已有实验、对比日志或运行 CPU 测试，可以跳过训练环境。需要实际训练时，请使用装好相应硬件扩展、训练引擎和推理后端的 veRL 环境。`--verl` 指向待调优的干净 Git 工作区。运行时会复制指定提交，随后只在副本上改代码和提交。

```bash
# 如已有对应版本的 veRL，可以直接设置 VERL_SRC
git clone --branch v0.10.0 https://github.com/verl-project/verl.git ../verl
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

## 选择推理后端

通用 CLI 通过 `--npus 0,1` 选择昇腾，通过 `--gpus 0,1` 选择 CUDA，二者互斥。YAML 对应字段为 `npus` 或 `gpus`。昇腾任务使用独立的 `experience_bank.npu.sglang.json` 或 `experience_bank.npu.vllm.json`。下表列出原有 CUDA 经验库。

| 运行方式 | rollout | Actor 和 Reference | 本地经验库 |
| --- | --- | --- | --- |
| 省略参数或 `--rollout-backend sglang` | SGLang | Megatron | `<out>/experience_bank.json` |
| `--rollout-backend vllm` | vLLM | Megatron | `<out>/experience_bank.vllm.json` |

一次任务从基线到合并复验固定同一后端。启动失败会报错，避免中途切换后端影响比较。建议为两套推理后端分别准备匹配的训练环境。下面用一个变量把选择传给各条命令。

```bash
ROLLOUT=sglang
# 使用 vLLM 时，在对应的训练环境中设置 ROLLOUT=vllm
```

## 用一份配置启动

在准备好训练环境后，下面的 [YAML 模板](verl_rsi/resources/recipe.yaml) 将使用上面设置的 `VERL_SRC`。先检查卡号和模型服务。若要使用 vLLM，只需要在相应训练环境里把 `rollout_backend` 设为 `vllm`。相对路径按配方所在的目录解析。模板不会覆盖已有文件。

```bash
hv-rsi init --npus 0 hv-rsi.yaml
# 只检查本地路径、配置和训练依赖，不启动训练或调用模型
hv-rsi up hv-rsi.yaml --check-only --baseline-only
# 检查通过后再实际运行基线
hv-rsi up hv-rsi.yaml --baseline-only
# 配置 Agent 后，先预检再启动一个独立的调优任务
hv-rsi up hv-rsi.yaml --check-only
hv-rsi up hv-rsi.yaml
```

下面的命令行用法与配方共用同一个启动器，任选一种方式即可。

## 先跑基线

```bash
hv-rsi baseline --rollout-backend "$ROLLOUT" --verl "$VERL_SRC" \
  --npus 0,1 --steps 5 --warmup 1 --out ./runs
```

默认每批 8 条 prompt，每条生成 4 个回答，输入和输出分别限制 512 token。不续训、不保存 checkpoint、不跑验证集评估。基线输出整机和单卡吞吐。若启动失败，先看本次运行目录下 `trials/baseline-*/train.log`。

## 启动调优

下例使用已登录的 Codex CLI。确认当前环境可以实际运行 veRL 并允许向 Agent 服务发送相关信息。

```bash
hv-rsi run --rollout-backend "$ROLLOUT" --verl "$VERL_SRC" \
  --npus 0,1 --rounds 3 --steps 5 --warmup 1 --probe-steps 3 \
  --probe-min-speedup 0.90 --adaptive --timeout 3600 --out ./runs
```

`--rounds` 是调优轮数，`--steps` 是每次完整训练验证的步数。上面的命令先测 5 步基线。每个候选用 3 步初筛，和基线前 3 步比较，双方都去掉第 1 步计算吞吐。如果吞吐低于基线的 90%，该候选不进合并。合并后重新跑满 5 步。第一轮至多跑 5 + 3 + 3 + 5 = 16 个训练步，后续轮复用基线。

默认跑 1 轮，初筛和复验步数相同，初筛不设最低加速比。默认保留两个探索分支。`--adaptive` 允许根据失败率和资源利用调整为一到两个分支。`--fixed-workflow` 可以关闭所有工作流变化。

每个新 `run` 都会重新测基线。`--timeout` 按每个训练进程计秒。`--npus` 支持从 0 开始的 1、2、4、8、16 个连续逻辑设备。`--gpus` 支持相同数量的互不重复的数字 ID。训练数据量要够跑完指定步数。可以用 `CODEX_MODEL` 选择模型，用 `CODEX_BIN` 指定 CLI 的绝对路径。使用 HTTP 模型服务可换成 `--agent openai` 或 `--agent anthropic`，见 [Agent 接入说明](docs/agents.md)。

默认小批量适合检查链路，可能根本触及不到并发或组批上限。做性能实验前，请换成有代表性的 `TRAIN_BATCH_SIZE` 和 `ROLLOUT_N`，再固定这些值。两者乘积需能被卡数整除。多个并发实验请分开 `--out` 目录和卡组。

| 候选文件 | 配置项 | 默认值 | 可选范围 |
| --- | --- | ---: | --- |
| `verl_rsi_rollout.json` | `gpu_memory_utilization` | 0.5 | 0.1–0.9 |
| `verl_rsi_rollout.json` | `max_num_seqs` | 256 | 1–1024 |
| `verl_rsi_actor.json` | `ppo_max_token_len_per_gpu` | 16384 | 1024–65536 |
| `verl_rsi_actor.json` | `log_prob_max_token_len_per_gpu` | 16384 | 1024–65536 |

两个文件都是平铺 JSON 对象，省略的键取默认值。log-prob 预算同时作用于 rollout 和 reference。脚本将 JSON 映射为 Hydra 参数，veRL 自身不会自动读取它们。

默认只接受以上配置的改动。加上 `--allow-source-edits` 会允许实际执行候选修改的 `verl/workers/engine/megatron/` 和当前所选的 `verl/workers/rollout/sglang_rollout/` 或 `verl/workers/rollout/vllm_rollout/` 下的 Python 文件。请先在隔离容器里试，限制凭据和可写目录。Git 工作树只能隔离代码版本。Codex 会读取候选源码和历史经验，请确认内容适合发给所选模型服务。

使用 Ascend、SGLang 与 veRL v0.10.0 时，还可显式开放解码图回放、推理显存常驻和采样轮询三个选项。规划器会先读取实测阶段耗时与负载上界。接入设备采集摘要和逐项对照的命令见[昇腾调优流程](docs/ascend.md#按基线数据选择候选)。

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
hv-rsi compare --reference base.log --candidate trial.log \
  --devices 2 --steps 5 --warmup 1
```

## 查看、干预和恢复实验

启动时会打印运行目录。将下面的 `RUN` 换成该路径。控制命令在轮次边界生效，`pause` 和 `stop` 都会等待正在进行的轮次结束。也可以在启动时指定 `--pause-after 1`。

```bash
RUN=./runs/hv-REPLACE
hv-rsi status "$RUN"
hv-rsi direct "$RUN" "优先降低生成耗时，注意显存余量"
hv-rsi pause "$RUN"
# 确认 status 显示 paused 后继续。--rounds 包含已完成的轮数
hv-rsi resume "$RUN" --rounds 5
```

`hv-rsi stop "$RUN"` 会在轮次边界收尾。`resume` 从最近一次完整的调优轮次恢复，保留原基线、经验、会话和最佳工作树。启动时需提供相同的训练环境、文件路径和 Agent 访问权限。这里保存的是调优任务状态，不保存 GRPO 优化器和模型的中间训练状态。

```bash
hv-rsi ui --out ./runs --port 18880
# 另开终端导出选定实验
hv-rsi export "$RUN" --out ./report.zip
hv-rsi export "$RUN" --out ./report.html
hv-rsi export "$RUN" --include-run "$PREVIOUS_RUN" --out ./comparison.html
```

可在浏览器直接打开运行目录中的 `report.html`。控制器在基线完成、候选筛选结束、每轮结束和任务退出时更新文件，重新加载页面即可查看最新快照。单文件内含逐步吞吐、奖励、PG 损失、KL、阶段计时、数值偏差和工作流时间线。它保留拒收的候选，标出预热步，并为每个短筛选重新计算基线同窗吞吐。多次使用 `--include-run` 可以在同一文件中切换实验，各实验保留自己的基线。导出时请使用新文件名。

打开 [本地看板](http://127.0.0.1:18880) 可查看吞吐、曲线、阶段时间和 DAG，也能随时下载当前的离线快照。导出的 ZIP 仅收录筛选后的指标、工作流记录、经验统计以及符合格式的纯数值配置补丁。源码补丁、Agent 会话和原始日志留在本地。

## 使用实验结果

先看 `summary.json` 的 `improved`、`speedup` 和 `best_settings`。未超过历史最佳值时仍保留原来的最佳版本。没有提速时不会生成补丁。更细的记录在 `steps.jsonl`、`trials/*/train.log`、`trials/*/result.json` 和 `workflow_history/`。如果所有候选都未能完成有效测量，命令会返回非零状态。

`target/` 始终指向当前已验证的版本。保持数据、后端和训练批量不变，可以用它重测最佳版本，无需调用 Agent。含源码改动时先审查 `best.patch`。

```bash
hv-rsi baseline --verl "$RUN/target" --rollout-backend "$ROLLOUT" \
  --npus 0,1 --steps 5 --warmup 1 --out ./recheck
```

`best.patch` 是相对初始 veRL 提交的累计差异。如果把配置移入已有训练脚本，请按照[训练配方](verl_rsi/resources/grpo_megatron.sh)映射成 Hydra 参数。仅将两个 JSON 文件放进原生 veRL 目录不会改变其运行参数。

## 开发和测试

```bash
# 无需模型、GPU 或外部服务
env -u VERL_SRC python -B -m unittest discover -s tests -v

# 额外校验 veRL v0.10.0 的 Hydra 配置和 LocalLogger
python -m pip install hydra-core==1.3.2
VERL_SRC="$(realpath ../verl)" python -B -m unittest discover -s tests -v
```

测试在临时 Git 仓库内执行，使用本地模拟 Agent 与训练器。完整链路测试见 [test_campaign.py](tests/test_campaign.py)，双后端配置测试见 [test_hydra.py](tests/test_hydra.py)。

[Apache-2.0](LICENSE) · [NOTICE](NOTICE)

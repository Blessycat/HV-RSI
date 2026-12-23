# HV-RSI Quick Start

在公网容器试跑 Qwen3-0.6B 请看[昇腾 NPU 指南](ascend.md)或 [CUDA 指南](cloud.md)。下文的本地演示使用模拟日志。

| 想做什么 | 使用的命令 | 是否使用加速卡 | 是否请求调优模型 |
| --- | --- | --- | --- |
| 看完整调优流程 | `quickstart` | 否 | 否 |
| 检查本地训练环境 | `up hv-rsi.yaml --check-only` | 否 | 否 |
| 测一次真实训练基线 | `up hv-rsi.yaml --baseline-only` | 是 | 否 |
| 昇腾上试两组固定参数 | `bash examples/ascend_grpo.sh grid`（先完成容器准备） | 是 | 否 |
| 运行真实调优任务 | `up hv-rsi.yaml` | 是 | 是 |

## 1. 在本地跑三轮

需要 Linux、macOS 或 WSL，使用 Python 3.10 及以上版本、Git 和 Bash。克隆后可以离线运行，无需安装 Python 依赖或准备模型。

```bash
git clone https://github.com/Blessycat/HV-RSI.git
cd HV-RSI
python3 -m verl_rsi quickstart
```

默认使用 SGLang 参数。也可以试试 vLLM 的配置路径。

```bash
python3 -m verl_rsi quickstart --rollout-backend vllm
```

两种演示都会经过 HV-RSI 的实际调度器、独立 Git 工作树、GRPO 启动脚本、日志解析、数值检查、合并复验和经验库。提方案的是本地规则，训练日志由模拟程序生成。**下面所有数字都只用于解释流程，无法比较两种后端的实际性能。**

### 观察第二轮为何没有更新最佳配置

| 轮次 | 尝试了什么 | 决定 |
| --- | --- | --- |
| 1 | 生成并发上限从 256 调到 128，训练 token 预算从 16384 调到 8192 | 两个分支都通过，合并复验后整机模拟吞吐从 1000 升到 1200 tokens/s |
| 2 | 生成侧把并发降到 32，训练侧尝试把预算降到 4096 | 生成吞吐只有基线的 85.7%，低于 90% 门槛。训练侧虽快，奖励却从 0.5 降到 0.2，降幅超过 0.15。两条都被淘汰，跳过复验 |
| 3 | 工作流收缩为一条分支。规划器检索到并发 32 的失败记录，从上一轮最佳值 128 出发，改试 64 | 沿用训练预算 8192，完整复验通过，模拟吞吐达到 1333.3 tokens/s |

第二轮训练侧和第三轮生成侧的模拟吞吐相同。只有第三轮满足数值约束。这正是用训练结果验收方案的原因。

## 2. 在看板里核对决策

```bash
python3 -m verl_rsi ui --out ./runs/quickstart
```

打开 [本机看板](http://127.0.0.1:18880)。点击「试验明细」里的「第 2 轮 · 训练侧」，将曲线指标切到 `Reward`。蓝线是基线，绿线是被淘汰的候选。初筛只跑 3 步，完整基线有 5 步，绿线在第 3 步结束。右边的任务调度显示 `verify_full` 已跳过。按 `Ctrl+C` 关闭看板。

![本地演示的第 2 轮，训练侧候选因奖励下降被剪枝](quickstart.png)

每次运行都会创建新的 `runs/quickstart/demo-…/` 目录。即使指定 `--out`，演示经验也只写进本次目录的 `demo_memory.json`。演示不接受 `resume`，重复运行 `quickstart` 即可从头开始。

| 想确认的事 | 到哪里看 |
| --- | --- |
| 最终留下了哪些参数 | `summary.json` 中的 `best_settings` 和 `best.patch` |
| 第二轮具体因何被拒绝 | `steps.jsonl` 第二条记录的 `probes` |
| 为什么第三轮只剩一个分支 | `workflow_history/workflow_diff_002.json` |
| 第三轮是否真的引用了失败记录 | `plan_003.json` 里 `plan_response` 的 `cited` 与 `demo_memory.json` 中的记录 ID |
| 每一步的原始指标 | `trials/*/train.log` |

需要通过脚本获取实验路径时加 `--json`。下面的命令会再运行一次独立演示并导出报告。

```bash
RUN="$(python3 -m verl_rsi quickstart --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["run"])')"
python3 -m verl_rsi status "$RUN"
python3 -m verl_rsi export "$RUN" --out ./runs/reports
```

## 3. 换成真实的 veRL 训练

当前训练配方针对单机 CUDA、训推共卡、TP=1，Actor 和 Reference 使用 Megatron。实际训练需要已有的 [veRL v0.10.0 环境](https://github.com/verl-project/verl/tree/v0.10.0)，包括匹配的推理引擎、Megatron 和 CUDA 扩展。HV-RSI 安装命令只安装控制器。

### 准备训练输入

在该环境中进入 HV-RSI 仓库根目录。将示例路径替换为本机绝对路径。模型目录应有 `config.json` 及权重，数据应是 veRL 可用的 Parquet 文件。训练脚本默认关闭在线下载。

```bash
python3 -m pip install -e .
export VERL_SRC=/workspace/verl
export MODEL_PATH=/models/Qwen3-0.6B
export TRAIN_FILE=/data/gsm8k/train.parquet
export VAL_FILE=/data/gsm8k/test.parquet

hv-rsi init hv-rsi.yaml
```

`init` 只需执行一次。编辑 [配方](../verl_rsi/resources/recipe.yaml) 中的 `gpus` 和 `rollout_backend`。默认用 `"0,1"` 和 `sglang`，可改为 `vllm`。只跑一轮时将 `rounds` 改成 `1`，保留 `steps: 5` 和 `probe_steps: 3`。保持 veRL 的 Git 工作区干净，控制器会复制该提交，在副本里测试。

### 先做静态预检，再测基线

```bash
hv-rsi up hv-rsi.yaml --baseline-only --check-only
```

预检会列出缺少的模块、不可用的路径和不合法的配置。出现 `"accepted": true` 表示静态检查通过。它不初始化 GPU，也无法判断显存是否够用、数据是否正确、训练依赖能否同时运行。

确认卡组空闲后，下面这条命令会实际启动一次训练。

```bash
hv-rsi up hv-rsi.yaml --baseline-only
```

成功后看 `tokens_per_s`（整机）和 `per_device_tps`（单卡）。失败时先看命令打印的运行目录下的 `trials/baseline-*/train.log`。这次基线仅用于排查环境，后续新任务会重新测量基线。

### 启动调优

准备已登录的 Codex CLI，或按 [Agent 接入说明](agents.md) 配置 OpenAI / Anthropic 兼容服务。`MODEL_PATH` 指的是要训练的模型。配方中的 `model` 用来指定提出优化方案的模型。请确认允许把相关实验信息发送给所选服务。

```bash
hv-rsi up hv-rsi.yaml --check-only
```

完整预检还会检查本机 Agent 配置。确认日志和资源预算后再启动，实际训练和模型调用都可能产生费用。

```bash
hv-rsi up hv-rsi.yaml
```

若 `rounds: 1`，基线 5 步、两个候选各 3 步、合并复验 5 步，最多启动 4 次训练，合计 16 步。默认模板为 3 轮，最多 10 次训练共 38 步。每次重新启动 veRL，初始化与加载权重的耗时另计。

真实实验默认写到 `runs/hv-…/`。在另一终端执行 `hv-rsi ui --out ./runs` 查看进展。用 `summary.json` 的 `improved` 判断是否刷新最佳，`best.patch` 只在有改进时生成。短跑结果需要进一步在目标工作负载上复测。

[完整参数和验收标准](../README.md) · [调度、记忆与工作流源码](architecture.md)

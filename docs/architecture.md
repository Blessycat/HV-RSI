# 一次 HV-RSI 实验是怎么跑起来的

在 veRL 中，一次 GRPO 训练步包括生成回答、计算奖励与 log probability、计算优势、更新策略和同步权重。HV-RSI 关注的是另一层循环。它先测量原始配置，再尝试几种修改，比较相同工作量下哪一版跑得更快。**一次 RSI 迭代中可以启动多次 veRL，每次 veRL 又跑多个训练步。**

## 先找三个入口

| 从哪里看 | 谁负责 | 先弄清的问题 |
| --- | --- | --- |
| [HV-RSI 的 launch](../verl_rsi/runner.py) | HV-RSI | 什么代码可以改，怎么运行 veRL，结果怎么判 |
| [RSIController.run](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1950) | RedRSI-RL | 哪个 Agent 先工作，怎样合并候选，什么时候进入下一轮 |
| [main_ppo.py](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/main_ppo.py) | veRL | 如何调度生成、奖励、训练和权重更新 |

首版把 RedRSI-RL 当作外部源码依赖。现在 [Git 子模块](../.gitmodules) 固定了上游提交。`--redrsi` 仍可指向独立检出的目录。veRL 仓库由 `--verl` 指定，每次运行会在输出目录克隆一份副本。RedRSI 在这份副本里创建工作树和提交候选。上游控制器源码与输入的 veRL 仓库都无需改动。

## 跟着 run 读一轮

```mermaid
flowchart TD
    Base["用选定后端测基线"] -->|基线完整| Plan["规划节点检索经验"]
    Base -->|失败| Stop["终止本次任务"]
    Plan --> R["生成侧 Explorer"]
    Plan --> A["Megatron 侧 Explorer"]
    R --> PR["单独试跑生成侧修改"]
    A --> PA["单独试跑训练侧修改"]
    PR --> M{"有候选通过检查吗"}
    PA --> M
    M -->|有| V["合并后重新跑 veRL"]
    M -->|无| L["记录结果并评估工作流"]
    V --> B{"数值合格且超过当前最佳吗"}
    B -->|是| K["保存最佳提交"]
    B -->|否| L
    K --> L
    L -->|仍有轮次| Plan
    L -->|结束| E["汇总结果，有提升才导出补丁"]
```

图中的两条分支表示依赖关系。两个 Explorer 可以同时写代码。两个 Probe 都申请同一组卡，实际排队运行。

1. [CLI](../verl_rsi/__main__.py) 解析 `--rollout-backend`、卡号和步数。[prepare](../verl_rsi/runner.py) 固定原始提交和本次配置，写入 `adapter.json`。`baseline` 仅调用一次评测，`run` 会先重新测基线。
2. [profile](../verl_rsi/runner.py) 读取上游的 [默认 DAG](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/workflow/default_workflow.yaml)，给两个 Explorer 分配生成侧和训练侧的任务，设置 GPU 资源和修改范围。`Controller` 继承上游 `RSIController`，保留上游的主循环。
3. 规划节点从 [MemoryBank.query](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L145) 取回经验。默认本地检索按关键词重合度打分，对历次实验记录加权。成功和失败都可能被检索到，记录会标明结果。Coding Agent 使用 Codex CLI，它和负责生成 GRPO 样本的推理引擎分开运行。
4. [调度器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L651) 为每个 Explorer 创建 Git 工作树。默认允许调整两个 JSON 文件。`--allow-source-edits` 额外允许改 veRL 内相应 worker 的 Python 文件，范围见 [backends.py](../verl_rsi/backends.py)。这不涉及直接修改 SGLang、vLLM 或 Megatron-Core 安装包。
5. 每个 Probe 走上游 [Gate Runner](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/gate_runner.py#L424)，依次调用 [gate.sh](../gate.sh)、[gate.py](../verl_rsi/gate.py)、[训练脚本](../examples/grpo_megatron.sh)。训练脚本从当前工作树执行 `python -m verl.trainer.main_ppo`。每次试验独立启动进程。
6. [metrics.py](../verl_rsi/metrics.py) 从日志提取指标，[score.py](../verl_rsi/score.py) 计算结果。Gate 用 `GATE_CURVE` 回传逐步曲线，用 `GATE_METRIC` 回传验收结果与相对基线的吞吐比。只有评分完整的实验才会计入 `measured_candidates`。
7. [WorktreeMVCC](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L325) 合并存活的分支。单项通过只表示它可以参与合并。两项合起来是否更快，交给 Verify 实测。控制器比较 [当前最佳分数](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2106)，再决定是否更新最佳提交。
8. 每轮结束后 [WorkflowEvolver](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L137) 读取调度和验收信息。`TrialMemory` 将实际参数及通过或失败原因加入经验摘要。下一轮从当前工作提交继续，原始基线保持不变。

## 两种生成引擎怎么接入

[启动脚本](../examples/grpo_megatron.sh) 把 `model_engine=megatron` 和 `algorithm.adv_estimator=grpo` 固定下来。生成引擎通过 `actor_rollout_ref.rollout.name` 选择。下面是 veRL 接收到调优参数后的对应关系。

| 候选参数 | [SGLang 封装](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/sglang_rollout/async_sglang_server.py#L336) | [vLLM 封装](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L432) |
| --- | --- | --- |
| `gpu_memory_utilization` | `mem_fraction_static` | `gpu_memory_utilization` |
| `max_num_seqs` | `max_running_requests` | `max_num_seqs` |

Megatron 侧的 `ppo_max_token_len_per_gpu` 控制策略更新的动态组批预算，`log_prob_max_token_len_per_gpu` 用于旧策略和参考策略的 log probability 计算。默认不允许 Agent 改算法、模型、后端、全局批量或奖励规则。两个生成引擎独立建基线、存放本地实验记录。相同的参数值在两个引擎上可能有不同效果。

## 哪些能力还有限制

| 能力 | HV-RSI 当前行为 |
| --- | --- |
| 多 Agent、经验库、工作树和合并 | 直接调用 RedRSI-RL 的实现，额外记录实际试跑参数 |
| 工作流自适应 | 保留每轮评估、历史版本和范围调整逻辑。探索宽度固定为 2，不能自动增减分支或缩小 Probe 卡组 |
| 验收和剪枝 | 拒绝越界文件、缺失指标和超过阈值的数值偏差。Probe 与 Verify 使用相同步数和卡组。数值合格但较慢的候选仍可能参与合并 |
| Relax 热调优 | `ProcessOnly` 禁用在线接口，试验之间不复用显存里的模型和 worker |
| 上游通用能力 | 当前入口只开放 `baseline`、`run`、`compare`。没有接入原有 WebUI、任务恢复、任意训练命令、自动生成验收脚本或其他上游配方 |
| 适用范围 | 单机 CUDA、训推共卡、TP=1 的 GRPO 短跑。CPU 测试覆盖配置、调度和验收。实际显存、吞吐、训练稳定性仍需上卡验证 |

## 第一次看实验结果

先看 `summary.json` 的 `improved` 和 `best_tps`。再看 `steps.jsonl` 里的 `accepted` 和 `improved`。前者表示合并复验达到验收条件，后者表示同时超过历史最佳。最后到 `trials/` 对照 `settings.json`、`train.log` 和 `result.json`。若运行失败，日志及 `steps.jsonl` 的错误信息比加速比更有用。

要确认这次经验有没有被下一轮使用，可对照 `memory_bank_writes.jsonl`、`memory_audit.jsonl` 中的记录 ID。要确认工作流有没有变化，检查 `steps.jsonl` 中的 `workflow_mutations` 和 `workflow_history/`。调用了演化函数并不保证每一轮都会改动 DAG。

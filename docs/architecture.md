# PostTrain-RSI 源码导读

通用控制器通过 [TuningTask](../verl_rsi/core/task.py) 调用任务逻辑。当前 [RLTask](../verl_rsi/tasks/rl.py) 复用指标校验和复验规则，由 [veRL 适配器](../verl_rsi/adapters/verl.py) 定义训练入口、参数、设备特有选项和日志解析。新增同类框架请看[适配器开发指南](adapters.md)。以下以首个适配器为例。

理解这个项目，先分清两次迭代。veRL 的一个 GRPO step 会生成样本、算奖励和优势、更新策略。HV-RSI 的一轮调优会启动几次这样的训练，对比候选方案。`--steps` 管一次训练跑多久，`--rounds` 管调优循环跑几轮。

## 一轮里谁在做决定

```mermaid
flowchart TD
    B["原始 veRL 提交和基线"] --> P["Planner 读取计时、当前参数和历史结果"]
    M["分后端经验库"] --> P
    P --> A["生成侧 Explorer"]
    P --> T["训练侧 Explorer"]
    A --> AP["生成侧初筛"]
    T --> TP["训练侧初筛"]
    AP --> G{"有通过的分支吗"}
    TP --> G
    G -->|有| J["合并到新工作树"]
    J --> V{"完整复验通过且超过历史最佳吗"}
    V -->|是| H["更新最佳提交"]
    V -->|否| K["保留原最佳提交"]
    G -->|无| K
    K --> S["写入经验并调整下一轮工作流"]
    H --> S
    S --> M
    S -->|还有预算| P
    S -->|已结束| O["输出摘要和可用补丁"]
```

**两个 Explorer 可以同时提方案。两次训练初筛按卡组排队。** 两者的训练都要用基线的整组卡。调度器可以在一个分支准备好时启动训练，同时让另一个分支继续工作。即使只有一个分支通过，合并后仍然执行一次独立复验。

### 1. 从命令行到基线

[__main__.py](../verl_rsi/__main__.py) 把 `up` 的 YAML 字段和 `run` 的命令行参数交给同一个入口。[runner.py](../verl_rsi/runner.py) 中的 `prepare` 检查模型、数据、卡号、工作树和阈值。它记录 veRL 的 Git 提交，在本轮运行目录里复制出 `target/`，移除副本的远端。原始 veRL 仓库不会接收自动提交。

`adapter.json` 保存本次任务实际使用的配置。`profile.yaml` 是按用户选择的后端、设备和源码权限生成的初始 DAG，`workflow.yaml` 保存最新 DAG。`metrics_schema.json` 记录观测指标。

[RSIController.run](../verl_rsi/core/controller.py) 首先在 `target/` 上测一次基线。若基线失败，控制器不会请求模型。基线成功后，初始最佳值就是本次基线，后面各轮都用这份原始测量计算加速比。

### 2. 谁看了什么信息

[planning.py](../verl_rsi/planning.py) 从当前最佳结果读取整机 TPS 和阶段耗时。veRL 若上报 `timing_s/gen`、`timing_s/ref`、`timing_s/update_actor` 或 `timing_s/update_weights` 等字段，规划 Agent 会收到相应均值和用时最长的已报告阶段。计时可能重叠，不能直接相加。缺失的阶段会被省略。

[MemoryBank.query](../verl_rsi/core/memory_bank.py) 按任务、引擎、目标、阶段等关键词检索，优先考虑本地验证过的经验。规划 Agent 会收到至多 5 条检索结果和最近两轮摘要。每个 Explorer 收到共享计划、当前参数、自己负责的文件以及本角色的近期对话。会话与 token 用量由 [Agent 客户端](../verl_rsi/agents/client.py) 管理。

| 信息 | 持久化位置 | 如何使用 |
| --- | --- | --- |
| 274 条 veRL 历史提交线索 | [verl_history.json](../verl_rsi/resources/verl_history.json) | 从上游 300 条 veRL 记录中筛出带可识别短提交号的条目，只读。标题可供查找实现，不代表性能收益 |
| SGLang 任务记录 | 输出根目录 `experience_bank.json` | 记录配置、各分支结果、失败原因、复验结果和加速比 |
| vLLM 任务记录 | 输出根目录 `experience_bank.vllm.json` | 和 SGLang 的本地结果分开保存 |
| 单次任务的检索、引用、写入 | `memory_audit.jsonl` 和 `memory_bank_writes.jsonl` | 追踪计划引用了哪些经验，以及这一轮学到了什么 |

经验只给规划提供线索。即使同一配置曾经有效，仍要在本次模型、数据和卡组上重新验证。若两个实验的硬件或数据差异很大，可以选择不同的 `--out` 目录。

### 3. 两个方向怎么进入训练

[DAGResourceScheduler.execute_step](../verl_rsi/core/dag_scheduler.py) 按依赖关系和资源分配任务。每个 Explorer 都从最新的最佳提交创建一个独立 Git worktree。候选代码不能改动训练批量、数据集、卡数、验收器或后端选择。

| 负责范围 | 默认配置文件 | 启用 `--allow-source-edits` 后额外允许的目录 |
| --- | --- | --- |
| SGLang 生成 | `verl_rsi_rollout.json` | `verl/workers/rollout/sglang_rollout/` |
| vLLM 生成 | `verl_rsi_rollout.json` | `verl/workers/rollout/vllm_rollout/` |
| Megatron 训练 | `verl_rsi_actor.json` | `verl/workers/engine/megatron/` |

[gate.py](../verl_rsi/gate.py) 检查改动范围、配置类型、候选文件哈希和卡组。[训练配方](../verl_rsi/resources/grpo_megatron.sh) 从候选目录启动 `python -m verl.trainer.main_ppo`。`model_engine=megatron` 决定训练引擎，`actor_rollout_ref.rollout.name` 选择推理引擎。`MODEL_PATH` 是 GRPO 的初始权重，`--model` 是给调优 Agent 使用的模型。

`gpu_memory_utilization` 影响生成引擎的显存预算。`max_num_seqs` 在 SGLang 路径映射到 `max_running_requests`，在 vLLM 路径映射到 `max_num_seqs`。Megatron 一侧的两个参数分别控制策略更新和对数概率计算的单卡 token 预算。小批量下，提高上限可能没有任何效果。

### 4. 哪些改动可以留下

[evaluation/gate_runner.py](../verl_rsi/evaluation/gate_runner.py) 管理子进程、超时和结果协议。训练日志直接落入独立文件。外层只接收评测器输出的 `GATE_METRIC`，避免把训练进程打印的同名文本认作验收结论。

[metrics.py](../verl_rsi/metrics.py) 解析 veRL 日志。[score.py](../verl_rsi/score.py) 检查步数是否连续、指标是否有限、每步的吞吐是否与 token 数和耗时匹配。初筛可缩短窗口，基线也截取同样的前缀。数值比较包含预热步，计算吞吐时去掉预热步。

1. 单个分支先过数值和数据量检查。可用 `--probe-min-speedup` 淘汰明显偏慢的候选。
2. `WorktreeMVCC.merge_candidates` 把通过的改动放进新工作树。遇到无法三方合并的文件时，舍弃得分较低分支的全部改动，避免只应用半份方案。
3. `verify_full` 在相同后端和设备上重新跑满指定步数。通过验收仅表示候选满足约束。只有整机 TPS 严格超过已验证最佳值，控制器才提交并快进 `target/`。
4. 无改动、越界或无合格分支时跳过相应训练。候选全部测不出有效指标时，命令返回错误。有效测量未提速时，保留上一轮的最佳结果。

可重复指定 `--check /path/to/check.py` 或 `--check /path/to/check.sh` 追加受信任的检查脚本。每个脚本收到三个位置参数，依次是工作树目录、`full` 或 `probe`、`auto` 或 `perf`。`HV_RSI_RESULT` 指向当前结果文件。基线也会执行检查。退出码非零可否决候选，脚本无法让未通过内置规则的候选进入下一阶段。脚本会被复制并校验哈希，请使用独立脚本并在受控环境运行。

### 5. 下一轮为何会不同

第一层变化发生在被调优的 veRL 工作树。通过复验并提速的改动成为下一轮起点。另一个变化发生在调优流程本身。[WorkflowEvolver.evolve](../verl_rsi/core/workflow_evolver.py) 读取调度统计和验收结果，生成下一轮 DAG。每轮的工作流快照和变化原因保存在 `workflow_history/`。

- 默认保留生成和训练两个分支，允许按观测到的等待时间收紧规划预算。
- `--adaptive` 允许在一个和两个分支之间切换。连续初筛失败或资源碎片较多时可先缩减到生成侧。资源允许且没有进展时恢复另一个分支。保留的最佳工作流可用于连续退化后的回退。
- `--fixed-workflow` 固定拓扑和预算，仍会记录经验。适合对照实验。

工作流改变不影响卡数、后端、数值阈值或最终复验要求。`checkpoint.json` 保存已完成的轮数、工作流、历史最佳、基线摘要及控制指令位置。`resume` 会核对任务配置、基线哈希和最佳提交。恢复的是调优进度，每次实际训练仍然从指定模型开始。

## 与 RedRSI-RL 的对应关系

参考版本为 [ad8ba7b](https://github.com/redai-studio/RedRSI-RL/tree/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e)。具体来源见 [NOTICE](../NOTICE)。

| 上游模块或能力 | HV-RSI 的处理 |
| --- | --- |
| DAG、资源分配、Git 工作树合并 | 移植到 `core/dag_scheduler.py`，调整同卡组比较、版本检查、配置合并和冲突处理 |
| 工作流演化、轻量 YAML、默认 DAG | 移植到 `core/` 和 `resources/`，限制演化范围，保留设备与后端约束 |
| 经验库、Agent 客户端、指标定义和评测器 | 改写为包内模块，按后端隔离经验、限制写入、处理真实 veRL 指标 |
| 控制器、配方入口、用户干预 | 按 veRL 实验周期重写，保留轮次恢复、指令和额外验收能力 |
| 运行监控 | 在 `observability.py` 和 `dashboard.html` 内独立实现只读看板及筛选导出 |
| Relax 专用热更新、其他训练配方、由 Agent 生成和修改验收脚本 | 未移植。当前使用独立 veRL 进程、固定数值判据和用户提供的额外检查 |

这套实现没有运行时的上游路径、包导入或 Git 子模块。需要继续扩展训练配方时，应同时更新真实训练参数、指标解析和 [Hydra 配置测试](../tests/test_hydra.py)，避免只增加命令行选项而未传入 veRL。

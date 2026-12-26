# 如何新增一个 RL 框架适配器

同一类 RL 实验可以共用调优循环和验收规则。首个适配器 `verl` 面向 veRL 的 GRPO 流程，训练后端为 Megatron，昇腾使用 MindSpeed 适配。推理默认选 SGLang，也保留 vLLM 配置入口。声明可选后端不代表每个版本组合都通过了实机验证。

![PostTrain-RSI 的通用内核、RL 任务和适配器](architecture.svg)

## 先确定改动范围

| 需求 | 改动位置 |
| --- | --- |
| 更换训练入口、参数或日志格式，仍使用相同的 RL 试验与验收口径 | 在 `verl_rsi/adapters/` 下增加一个适配器模块 |
| 按现有 veRL 配方调 Megatron 和 MindSpeed | 保留 [verl.py](../verl_rsi/adapters/verl.py)，按需调整其参数范围与训练配方 |
| 换成另一类任务，或异步训练无法提供同义的逐步指标 | 实现 [TuningTask](../verl_rsi/core/task.py) 定义的任务职责，另行设计计量、验收和展示方式 |

[调优内核](../verl_rsi/core/controller.py) 组织规划、隔离试验、合并、复验、择优和恢复。[RL 任务层](../verl_rsi/tasks/rl.py) 连接调优计划、工作树校验、统一评分和报告。训练进程只写原始日志。能否采纳候选由独立的 [RL 评测器](../verl_rsi/gate.py) 和[评分规则](../verl_rsi/score.py) 决定。

## 当前配方

在已经安装完成的环境中，可以先查看适配器清单，再执行只读预检。下例要求设置 `VERL_SRC`、`MODEL_PATH`、`TRAIN_FILE` 和 `VAL_FILE`，卡号要与实际分配一致。

```bash
python3 -m verl_rsi adapters
python3 -m verl_rsi baseline --adapter verl --repo "$VERL_SRC" \
    --npus 0,1 --rollout-backend sglang --check-only
```

`--verl` 和旧版 YAML 的 `verl` 字段仍可使用。省略 `--adapter` 时默认选 `verl`。已有的 `npu-profile` 仍针对原来的昇腾 SGLang 配方，采集结果只提供诊断证据。

## 实现一个新适配器

在可信的源码包目录新增 `verl_rsi/adapters/<name>.py`，定义 [RLAdapter](../verl_rsi/adapters/__init__.py) 的子类并导出实例 `ADAPTER`。文件名与 `name` 相同，使用小写字母开头，可包含小写字母、数字和下划线。内部辅助模块以 `_` 开头。若通过 wheel 部署，需重新打包并在控制器和评测进程中使用同一份包。

声明 `framework`、`algorithm`、`training_backend`、`rollouts`、仓库标记文件 `marker` 和正整数 `revision`。第一个推理后端为默认选择。适配器是受信任的 Python 代码，运行目录与候选工作树不参与模块发现。不要在模块导入时初始化引擎或调用模型。

| 必需方法 | 职责 |
| --- | --- |
| `check(args, policy, *, baseline_only)` | 只读检查依赖、版本、数据与设备，返回含 `accepted` 的预检结果 |
| `setup(args, policy)` | 返回 `Setup(inputs, workload, options)`。将固定输入和实验条件保存到快照，不保存密钥 |
| `branches(cfg)` | 声明各分支的设置文件、参数类型和边界、可选固定候选以及允许改动的源码目录 |
| `command(trial)` | 按 `trial.policy.steps` 和 `trial.env` 构造原生训练参数列表。框架负责启动和记录日志 |
| `parse(lines)` | 将原生训练日志转换为按正整数步号索引的逐步指标字典，拒绝冲突和缺失信息 |

`Branch.knobs` 的每一项为 `参数名: (环境变量, 默认值, 下界, 上界)`。默认值决定整数或浮点类型。每个分支使用独立的扁平 JSON 文件。声明的变量不能覆盖固定输入或负载。无固定候选的分支把 `grid` 设为 `None`。默认禁止源码改动。允许源码改动时，范围仅限声明目录下的 Python 文件。

若新框架需要额外参数，可在 `supported_flags` 中声明 `"adapter_config"`。命令行的 `--adapter-config` 和 YAML 的 `adapter_config` 都指向配置文件。适配器应在 `check` 和 `setup` 里校验字段和类型，保存经校验的不可变值。不要让候选方案改变模型、数据量、设备数、训练算法或验收阈值。

可选的 `verify_sampling` 校验采样一致性，`diagnostics` 补充阶段证据，`hints` 给规划器提供调优知识。新增适配器默认按名称、版本、设备及两种后端分开存放经验，原 veRL 适配器继续使用旧经验库路径。

## 统一指标口径

每次试验必须提供完整的第 1 至第 N 步，N 由试验窗口确定。返回 `{step: row}`，每行至少包含六项有限数值。

| 字段 | 含义 |
| --- | --- |
| `tokens` | 本步整机处理的 Token 总数，保持基线和候选的统计口径相同 |
| `step_time_s` | 本步端到端耗时，单位为秒 |
| `throughput` | 单设备每秒 Token 数，与整机 Token 数除以耗时和设备数的偏差不超过 1% |
| `loss`、`reward`、`kl` | 与基线同义的策略损失、平均奖励和 KL 项 |

预热步参与数值检查，不参与吞吐计算。整机吞吐为计时窗口的总 Token 数除以总耗时。短试验和基线相同长度的前缀比较。完整复验必须通过损失、奖励、KL 和 Token 数偏差检查，并且快于历史最佳才会采纳。短跑结果无法证明长期训练质量等价。

## 验证与兼容

```bash
python3 -m unittest discover -s tests -p test_adapter_contract.py -v
python3 -m unittest discover -s tests -v
```

[测试适配器](../tests/fixtures/fixture.py) 仅存在于测试目录。[契约测试](../tests/test_adapter_contract.py) 在临时副本中移除 veRL 适配器、后端表、预检脚本、启动配方和历史库，再单独放入该模块。测试运行真实控制器与评测进程，训练数据由样例生成。测试验证发现、命令行、配置、一次初筛、合并复验、质量拒绝、报告和导出，不代表硬件性能。

新实验使用 v3 配置，将适配器名称、版本、任务和引擎绑定到基线与检查点。旧 v2 配置按原 veRL 路径恢复。若参数含义或日志口径发生不兼容变化，应递增 `revision`，重新建立基线。

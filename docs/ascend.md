# 昇腾 NPU 试跑指南

用 Qwen3-0.6B 在 GSM8K 上做 GRPO，测量样本生成、策略更新和权重同步在内的训练吞吐。默认用 SGLang 生成回答，Actor 和 Reference 使用 Megatron，由 MindSpeed 适配昇腾。可以在另一套镜像里选 vLLM-Ascend。每次试验重新加载同一份权重，不保存微调后的模型。

**验证进度**　已对照 veRL 源码检查配置，用真实 Hydra 配置做了 CPU 解析测试，并用测试替身检查调度和指标解析。尚未在昇腾上拉起 Ray、完成权重同步或执行 GRPO。没有实测显存门槛或加速比。建议先短租，设置自动关机。

## 1. 开机前选镜像

优先选提供昇腾设备透传、驱动和完整 veRL 训练环境的独占容器。单独安装 CANN 和 torch_npu 还缺训练引擎、推理引擎和算子。容器中要有 `npu-smi`、Git、Python、可写磁盘和充足的 `/dev/shm`。确认宿主机驱动支持所选 CANN。无需开放 Ray 或推理端口。

以下名称取自上游构建记录。请让平台先确认标签或对应的镜像摘要仍可拉取。HV-RSI 不会在云机器上重新编译或替换 CANN、torch_npu 和训练引擎。

| 硬件 | 推理 | veRL v0.10.0 对应镜像 |
| --- | --- | --- |
| A3 | SGLang | `quay.io/ascend/verl:latest-sglang-cann9.1.0-a3-ubuntu` |
| A2 / 910B | SGLang | `quay.io/ascend/verl:latest-sglang-cann9.1.0-910b-ubuntu` |
| A3 | vLLM-Ascend | `quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12-vllm` |
| A2 / 910B | vLLM-Ascend | `quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-910b-ubuntu22.04-py3.12-vllm` |
| 950 | vLLM-Ascend | `quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-950-ubuntu22.04-py3.12-vllm` |

SGLang 这组镜像针对 CANN 9.1.0、Python 3.12、SGLang 0.5.20 和 Megatron-Bridge 0.5.0。保留镜像入口脚本。`latest` 标签可能变化，优先按发布记录核对版本。若要在有 Docker 权限的机器上先检查清单，可执行以下命令。

```bash
docker buildx imagetools inspect quay.io/ascend/verl:latest-sglang-cann9.1.0-a3-ubuntu
```

上游资料包括 [SGLang A3 发布记录](https://github.com/verl-project/verl/actions/runs/46852726208/job/143382219156)、[A2 发布记录](https://github.com/verl-project/verl/actions/runs/46852725734/job/143383255162)、[SGLang 镜像配方](https://github.com/verl-project/verl/blob/v0.10.0/docker/ascend/Dockerfile.ascend.sglang_9.1.0_a3)、[vLLM A3 构建工作流](https://github.com/verl-project/verl/blob/main/.github/workflows/docker-build-ascend-a3.yml)和[昇腾镜像说明](https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/dockerfile_build_guidance.html)。

## 2. 先试 1 个逻辑 NPU

在容器的可写目录执行。以下示例使用 0 号逻辑设备。`HV_NPUS` 是容器内部的逻辑编号。若整张 A3 分配给你，容器内显示两个逻辑设备，想使用两者就设 `export HV_NPUS=0,1`。双 Die A3 的一张物理卡常对应两个逻辑设备。请按实际分配核对。

```bash
git clone https://github.com/Blessycat/HV-RSI.git
cd HV-RSI
export HV_NPUS=0
export HV_ROLLOUT=sglang
bash examples/ascend_grpo.sh check
```

- `check` 显示 `npu-smi info`，检查 torch_npu 的设备数量，逐个执行 BF16 矩阵乘法，并导入所选推理后端和必要依赖。此步不下载模型，也不启动训练。
- 脚本保留平台注入的 `ASCEND_VISIBLE_DEVICES`。当前配方使用从 0 开始的连续逻辑设备，避免 Ray 分配的编号和本地 rank 不一致。遇到 `ASCEND_RT_VISIBLE_DEVICES` 冲突时请核对平台的容器映射，不要清空平台的设备限制。
- 需要 vLLM-Ascend 时请选匹配镜像并在 `check` 前设置 `export HV_ROLLOUT=vllm`。不会在训练失败时自动切换后端。

检查通过后执行以下命令。

```bash
bash examples/ascend_grpo.sh prepare
bash examples/ascend_grpo.sh baseline
```

`prepare` 会克隆固定提交的 veRL，检查实际选中的训练类是 `MindspeedEngineWithLMHead`，检查 Bridge、推理服务和配置。然后下载 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，用 [veRL 官方脚本](https://github.com/verl-project/verl/blob/v0.10.0/examples/data_preprocess/gsm8k.py) 转换 [GSM8K](https://huggingface.co/datasets/openai/gsm8k)，抽查标签并记录文件哈希。此步不启动 GRPO。

`baseline` 训练 3 步，首步预热，后两步统计吞吐。每步 8 个问题，各生成 4 个回答，输入和回答分别限 512 token，学习率 `5e-7`。使用动态组批、TP=PP=1，关闭思考模式、Torch Compile、融合内核和图捕获以降低首次联调复杂度。小规模参数由 HV-RSI 选择。[上游 SGLang 示例](https://github.com/verl-project/verl/blob/v0.10.0/tests/special_npu/quick_start/run_qwen3_0_6b_megatron_sglang_ascend.sh)和 [vLLM 示例](https://github.com/verl-project/verl/blob/v0.10.0/tests/special_npu/quick_start/run_qwen3_0_6b_megatron_vllm_ascend.sh)使用 8 个逻辑设备和不同的并行配置。

## 3. 看完基线再选调优方式

每次运行终端都会打印 `Run directory`。在该目录检查 `trials/baseline-*/train.log` 和 `baseline.json`，确认 3 步都有 token 数、耗时、策略损失、KL 和奖励。平均奖励连续为零时先检查回答是否被截断以及是否按 `#### 数字` 的格式结束。只看到吞吐不能说明模型质量正常。

```bash
# 不需要模型 API，试两组固定参数
bash examples/ascend_grpo.sh grid

# 或使用 Agent 提方案，需要配置 OPENAI_API_KEY 和 CODEX_MODEL
bash examples/ascend_grpo.sh tune
```

`grid` 分别测试生成并发上限从 256 调至 16，以及 Actor 每个微批的单设备 token 上限从 16384 调至 4096。`tune` 调用[模型服务](agents.md)提出参数，可能产生 API 费用，使用前确认允许发送指标和经验。两种方式都重新跑 3 步基线，依次对两个候选各测 2 步，再对通过初筛的改动合并复验 3 步。最多 4 次训练启动，合计 10 步，另算上一步独立的基线。每次启动都有初始化开销。

`steps.jsonl` 记录验收原因，`summary.json` 给出 `baseline_tps`、`best_tps` 和 `improved`。通过复验且快于基线时才生成 `best.patch`。短跑只能检查流程并初筛配置，正式性能结论需要更长窗口和多次复测。实例需在云平台手动释放或设置自动关机。

### 按基线数据选择候选

在已配置好模型、训练集、验证集和 veRL 环境的终端里运行。下面的网格实验将推理显存常驻作为唯一候选，重新测量正常基线。先确认卡上有足够的剩余显存容纳训练引擎和推理缓冲区。

```bash
hv-rsi run --agent grid --npus 0,1 --verl "$VERL_SRC" \
  --rollout-backend sglang --npu-resident --steps 6 --warmup 2 \
  --probe-steps 4 --probe-min-speedup 1.0 --out ./runs
```

每次新的 NPU 实验对基线和候选分别分配空的 Triton 缓存目录。第 1、2 步只参与数值检查。用第 3、4 步筛选，通过后启动独立进程，用第 3 至第 6 步做完整复验。比较平均步时和整机吞吐，同时查看进程用时，避免把编译开销忽略在短作业的成本之外。

以下选项仅面向 veRL v0.10.0 的 Ascend SGLang 后端。默认全部关闭。每项在 `verl_rsi_rollout.json` 里用整数 0 或 1 表示。使用网格时只测试显式选中的组合，建议先逐个检验，再试组合。使用 Agent 时仅开放选中的键，允许探索者放弃没有依据的改动。

| CLI 选项 | 配置项 | 改动和适用条件 |
| --- | --- | --- |
| `--npu-graph` | `sglang_npu_graph` | 仅对解码捕获图，捕获批量上限为 32，保持预填充逐次执行。适合小批量解码时设备频繁等待下发的情况。需支持 SGLang 0.5.20 对应图参数。 |
| `--npu-resident` | `sglang_resident` | 设置 `free_cache_engine=false`，减少推理内存反复释放与恢复。继续每步更新权重并刷新 KV。显存不足时关闭。 |
| `--npu-fast-poll` | `fast_poll` | 将 veRL v1 采样器的轮询间隔从 2 秒调到 0.2 秒。短采样任务可减少等待，也会增加主机轮询频率。 |

`plan_001.json` 的 `observations` 包含去预热后的阶段耗时、步间吞吐变异系数、整批回答总数和可用的分卡 token 峰值。整批回答总数只能用作并发上界。判断实际队列与设备执行情况时，先独立采集，再关闭采集重跑正式基线和候选。

#### 采集独立的 NPU 诊断窗口

在同一训练环境中使用 `npu-profile`。命令用单独的 veRL 工作树训练 1 步，调用 SGLang 的 torch_npu 采集器，在第 0 个副本请求一个短窗口。采集的步不会进入基线或候选。输出目录必须是新目录。保留原始 trace 供 MindStudio 查看，只向规划器传递数值摘要。

```bash
hv-rsi npu-profile --verl "$VERL_SRC" --npus 0,1 --out ./profile-a --start 24 --count 12
hv-rsi npu-profile --verl "$VERL_SRC" --npus 0,1 --out ./profile-b --start 24 --count 12 --npu-graph
hv-rsi run --agent grid --npus 0,1 --verl "$VERL_SRC" --profile-base ./profile-a/profile.json \
  --npu-graph --steps 6 --warmup 2 --probe-steps 4 --probe-min-speedup 1 --out ./runs
hv-rsi export "$RUN" --out ./profile-comparison.html \
  --profile-base ./profile-a/profile.json --profile-candidate ./profile-b/profile.json
```

用命令输出的运行目录设置 `RUN`。请根据负载调整起点和采集长度。采集器需要已完成的 `profiler_info*.json` 与同一副本的 `ASCEND_PROFILER_OUTPUT/kernel_details.csv`。报告用首个核开始至最后一个核结束的跨度作分母，以核执行时间区间并集作分子。该比例只描述采集窗口。若同目录的 `api_statistic.csv` 提供可识别的 ACL 记录，会同时给出 `aclrtLaunchKernel*` 和 `aclmdlRIExecuteAsync` 的调用次数。用外部摘要时，检查模型、设备、采样阶段和负载是否可比，工具无法自动证明外部文件来自当前实验。

#### 配对采样

先对相同原始配置重复测量，记录数值与耗时波动。若普通异步采样的波动妨碍短窗比较，`--paired-sampling` 可在支持 SGLang 插件的环境中为基线、筛选、复验同时开启逐请求随机数。每个种子由原始种子、步号、样本编号和同组回答序号计算。采样温度、每题回答数和训练目标保持不变，仍实时生成回答。该选项只适用于内置单轮 GRPO 配方，数据必须提供稳定的样本编号。

插件只在当次训练的子进程中注册。它给 SGLang 的采样批次绑定请求种子，由引擎原生的 `multinomial_with_seed` 采样。模型前向仍走原有算子。建议先执行 `--check-only` 检查插件接口。每次计分前，框架检查请求数、种子唯一性、每个工作进程的采样调用记录以及每步种子集合与基线是否一致。任一检查失败会阻止该次计分。

配对能够减小采样顺序带来的干扰，无法保证不同执行路径的浮点结果或回答逐位相同。采样实现本身有额外成本。请分别报告配对实验和常规实验的吞吐，保留相同的验收门槛，避免把两种采样方式的成绩直接相除。

## 4. 复用已有环境和输入

下列变量可按需独立设置。保持同一组变量执行 `prepare`、`baseline` 和 `grid`。模型和数据都已挂载时可跳过 Hugging Face 下载。

```bash
export HV_RSI_WORK=/data/hv-ascend
export HV_VERL_SRC=/data/verl
export HV_MODEL_PATH=/data/Qwen3-0.6B
export HV_GSM8K_DIR=/data/gsm8k
```

- `HV_RSI_WORK` 默认为 `./runs/ascend`，选专用可写目录。配置和日志按版本、后端、设备编号分开。
- `HV_VERL_SRC` 要求干净的 veRL Git 工作区，默认锁定 v0.10.0 的 `769b3e6`。该提交的版本文件写作 `0.10.0.dev`。脚本会检查完整提交号。镜像内置源码可能有修改，默认会另行克隆一份。
- `HV_MODEL_PATH` 应指向完整 Qwen3-0.6B 模型，包含 `model.safetensors` 和 tokenizer。`HV_GSM8K_DIR` 应包含 veRL 格式的 `train.parquet` 和 `test.parquet`。
- 使用旧的 veRL v0.9.1 镜像时设 `export HV_VERL_VERSION=0.9.1`。SGLang 旧镜像对应 CANN 8.5.0 和 mbridge，启动器会对 Actor、Reference 设置 `vanilla_mbridge=true`。vLLM 旧镜像对应 CANN 9.1.0 和 Megatron-Bridge。不要跨版本混装。
- 已有其他模型或数据时，直接设置 `MODEL_PATH`、`TRAIN_FILE`、`VAL_FILE`、`VERL_SRC`，使用通用 CLI。初始化命令为 `python3 -m verl_rsi init --npus 0 ascend.yaml`，只跑基线用 `python3 -m verl_rsi up ascend.yaml --baseline-only`。通用 CLI 的 `--check-only` 只做静态检查。

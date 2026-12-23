# 在一张 GPU 上试跑 Qwen3-0.6B

这条路径会启动 veRL 的 GRPO 训练。目标是找到吞吐更高的训练配置。为了让各次实验从同一组权重出发，默认不续训、不保存微调后的模型。**尚未完成 GPU 端到端验证**。先按量短租，给实例设自动关机时间。仓库里的 `quickstart` 使用模拟数据，不能当性能基线。

## 选容器

| 项目 | 首次试跑建议 |
| --- | --- |
| 计算资源 | 单机单卡，独占 H100 80 GB，Linux x86_64。选大显存给两套引擎和首次编译留余量，最低显存尚未测定 |
| 镜像 | [verlai/verl:uv.cu130.dev5](https://hub.docker.com/r/verlai/verl/tags)，启动命令用 `bash` 或平台提供的常驻终端 |
| 宿主机 | NVIDIA 驱动 580 或更高，平台已启用 GPU 透传 |
| 容器资源 | 建议至少 16 vCPU、64 GB 内存、100 GB 可用磁盘、16 GB 共享内存。这是预留建议，未实测资源峰值 |
| 网络 | 允许访问 GitHub、Hugging Face 和依赖下载站点。使用私有终端，无需向公网开放 Ray、SGLang 或看板端口 |

让平台先确认镜像可拉取、驱动版本和 `/dev/shm` 大小。镜像已经缓存了不少依赖，首次启动仍需创建虚拟环境。可查阅 [veRL 安装说明](https://github.com/verl-project/verl/blob/v0.10.0/docs/start/install.rst)、[镜像构建文件](https://github.com/verl-project/verl/blob/v0.10.0/docker/Dockerfile.uv.cu130)和 [CUDA 驱动要求](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。

## 先测基线

在容器终端按顺序执行，每步成功再继续。默认使用容器的 0 号卡。若平台分配了其他逻辑编号，先设置 `CUDA_VISIBLE_DEVICES` 为单个可用编号。

```bash
cd /workspace
git clone https://github.com/Blessycat/HV-RSI.git
cd HV-RSI
bash examples/cloud_grpo.sh check
bash examples/cloud_grpo.sh prepare
bash examples/cloud_grpo.sh baseline
```

- `check` 只检查驱动、工具和目录，展示显存、磁盘与共享内存。此时还不知道依赖是否兼容。
- `prepare` 默认在 `./runs/cloud` 建独立环境。也可在第一步前执行 `export HV_RSI_WORK=/mnt/data/hv-cloud`，指向专用空目录，后续命令保持该变量不变。脚本锁定 [veRL v0.10.0](https://github.com/verl-project/verl/tree/769b3e600203af5257caad7b7cdb4588b75e4e2e)，按其 `uv.lock` 安装 SGLang 和 Megatron，执行 BF16 矩阵乘法、导入扩展、检查输入、解析训练配置。没有执行 GRPO 更新。
- `baseline` 加载 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)。每步取 8 道题，每道生成 4 个回答，prompt 和回答各限 512 token。关闭 Qwen3 思考模式，Actor 学习率为 `1e-6`。共跑 3 步，首步预热，后两步用总 token 数除以总时间。单卡时 `per_device_tps` 与 `tokens_per_s` 相同。

题目和参考答案来自 [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) 的 main 子集，使用 [veRL 原版脚本](https://github.com/verl-project/verl/blob/v0.10.0/examples/data_preprocess/gsm8k.py) 转为训练和测试 Parquet。`inputs.json` 记录文件行数和 SHA-256。预检会用 [veRL 评分函数](https://github.com/verl-project/verl/blob/v0.10.0/verl/utils/reward_score/gsm8k.py) 抽查参考答案与标签是否匹配。实际训练的奖励来自模型回答。此任务不跑测试集评估。

**先看日志再开调优。** 终端会打印 `Run directory`。要看进度，在另一个终端进入 HV-RSI 目录，复制打印出的实际目录到 `RUN`。

```bash
RUN=/path/to/experiments/hv-xxxxxx
tail -f "$RUN"/trials/baseline-*/train.log
```

结束后检查 `baseline.json` 里是否有完整 3 步的 `tokens`、`step_time_s`、`loss`、`kl` 和 `reward`。如果每步平均奖励都为零，先检查输出是否被截断、是否以 `#### 数字` 作答。这时即使有吞吐数字也很难判断训练质量。

## 选一种方式调优

**无需密钥，先测两组固定参数。** 运行下面的命令会重新测量一次基线。两组参数来自脚本设定，结果由真实日志决定。

```bash
bash examples/cloud_grpo.sh grid
```

| 阶段 | 控制变量 | 训练步数 |
| --- | --- | --- |
| 基线 | 原始配置 | 3 |
| 生成候选 | SGLang 并发上限 `max_num_seqs` 从 256 调到 16 | 2 |
| 训练候选 | Actor 每卡每个微批的 token 预算从 16384 调到 4096 | 2 |
| 复验 | 合并通过初筛的改动。若两者都被淘汰就跳过 | 3 |

两次初筛各自与基线前两步比较。检查策略损失、KL、奖励和 token 数偏差，吞吐低于基线的候选不进入复验。每个阶段都会重启训练，最多 4 次启动、10 个训练步。先前独立执行的 `baseline` 额外占 3 步。每次训练的超时是 1800 秒，不能代替平台的费用上限或自动关机。

**使用大模型提方案。** 如需试验多 Agent，先确认允许将指标、调优提示和经验发给模型服务，并通过平台的密钥管理注入 `OPENAI_API_KEY`。`CODEX_MODEL` 填调优服务实际支持的模型 ID，兼容网关另设 `OPENAI_BASE_URL`。这条命令独立发起一轮，可能产生模型调用费用。详见 [Agent 接入](agents.md)。

```bash
bash examples/cloud_grpo.sh tune
```

`grid` 和 `tune` 都会在 `experiments/hv-*/` 下生成新任务，限定 SGLang + Megatron、只调配置。其他已有训练环境和 vLLM 接入见 [通用说明](../README.md#选择推理后端)。

## 怎么看结果

- `trials/*/settings.json` 和 `train.log` 记录每次启动的参数和原始输出。启动失败先看日志末尾，再排查磁盘、显存、扩展依赖或 Ray 的共享内存。
- `steps.jsonl` 记录候选是否通过和失败原因。`summary.json` 展示 `baseline_tps`、`best_tps` 和 `improved`。若 `improved=false`，保留原始配置，查看 `steps.jsonl` 区分无收益、指标超限和训练异常。
- `best.patch` 只在复验通过且吞吐提高时生成，保存的是配置差异。短跑容易受采样长度、编译和调度抖动影响。正式汇报前需要多次重复更长窗口的对比实验，另做质量评估。

保存实验目录到持久盘后，在云平台停止或释放实例。Shell 命令结束不会自动停止计费。

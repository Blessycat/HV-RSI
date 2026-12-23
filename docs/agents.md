# 让 HV-RSI 调用 Coding Agent

同一个实验会用到两类模型。训练模型由 veRL 加载，在 SGLang 或 vLLM 上生成回答，由 Megatron 更新参数。负责分析训练表现、生成候选方案的模型由 HV-RSI 的 [Agent 客户端](../verl_rsi/agents/client.py) 调用。两者可以分别配置。

| 选项 | 决定什么 | 可选值 |
| --- | --- | --- |
| `--agent` | 通过什么方式请求调优建议 | `cli`、`openai`、`anthropic` |
| `--model` | 哪个模型负责写代码和提方案 | 所选服务支持的模型 ID |
| `--rollout-backend` | veRL 用哪个推理引擎生成训练样本 | 默认 `sglang`，也可以选 `vllm` |
| 环境变量 `MODEL_PATH` | GRPO 要训练哪份权重 | 本地 Hugging Face 模型目录 |

先按 [README](../README.md) 准备 `VERL_SRC`、`MODEL_PATH`、`TRAIN_FILE`、`VAL_FILE` 和训练环境。第一次可用 `baseline` 单独检查训练。下面的 `run` 命令会实际启动训练并调用模型，选择一种接入方式即可。

## 1. 使用 Codex CLI

适合需要 Agent 读取 veRL 工作树、检查源码或直接修改候选文件的实验。先在执行任务的账号下完成 CLI 登录，确认 `codex` 在 PATH 中。也可以通过 `CODEX_BIN` 指向可执行文件的绝对路径。

```bash
python -m verl_rsi run --verl "$VERL_SRC" --gpus 0,1 \
  --rollout-backend sglang --agent cli --rounds 1
```

客户端用 `codex exec --json` 获取最终答复和 token 用量。只有获准写入的 Explorer 使用 `workspace-write`，其他角色使用 `read-only`。若 CLI 因沙箱或登录问题失败，请检查执行环境。客户端不会自动绕过沙箱或返回模拟建议。

默认验收范围是两个候选 JSON 文件。只在隔离环境内、确实需要改动 veRL worker 源码时，才给上面的命令加 `--allow-source-edits`。候选代码会在测试中执行。验收范围由 [gate.py](../verl_rsi/gate.py) 检查，Git 工作树用于隔离版本，无法替代容器的文件与凭据隔离。

## 2. 使用 OpenAI 兼容服务

从密钥管理工具向当前进程注入 `OPENAI_API_KEY`，将 `CODEX_MODEL` 设置为实际模型 ID。下面使用 Chat Completions 接口。

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export CODEX_ENDPOINT_STYLE=chat_completions
python -m verl_rsi run --verl "$VERL_SRC" --gpus 0,1 \
  --rollout-backend sglang --agent openai --model "$CODEX_MODEL" --rounds 1
```

使用内部兼容网关时，把地址替换为对应服务的 API 根路径。默认追加 `/chat/completions`。若服务支持 Responses 接口，改用 `CODEX_ENDPOINT_STYLE=responses`，客户端会请求 `/responses`。Responses 模式和 CLI 可通过 `CODEX_REASONING_EFFORT` 设置推理强度，默认 `high`。服务不支持该选项时可将其设为空字符串。

同一环境中，`CODEX_BASE_URL` 优先于 `OPENAI_BASE_URL`，`CODEX_API_KEY` 优先于 `OPENAI_API_KEY`。更换网关时检查两组变量，确保访问地址和密钥属于同一服务。地址中不要包含凭据或查询参数。

## 3. 使用 Anthropic 兼容服务

注入 `ANTHROPIC_API_KEY`，将 `ANTHROPIC_MODEL` 设置为服务提供的实际模型 ID。客户端使用 Messages 接口并把系统指令与对话消息分开发送。

```bash
export ANTHROPIC_BASE_URL=https://api.anthropic.com/v1
python -m verl_rsi run --verl "$VERL_SRC" --gpus 0,1 \
  --rollout-backend sglang --agent anthropic --model "$ANTHROPIC_MODEL" --rounds 1
```

该模式默认追加 `/messages`，读取 `ANTHROPIC_VERSION` 和 `ANTHROPIC_MAX_TOKENS`，默认值分别为 `2023-06-01` 和 `8192`。两种 HTTP 模式均可通过 `CODEX_PROXY` 指定代理。切换到 vLLM 时，请在对应的训练环境内将 `--rollout-backend` 改为 `vllm`。

## 4. HTTP 模式怎样生成候选

HTTP 服务只能看到请求中的提示、历史上下文和控制器提供的实验信息，不能自行浏览本地 Git 目录。Explorer 按约定返回 `knobs` 对象，由本地控制器处理。生成侧的一条配置建议可以写成下面的结构。

```json
{"knobs": {"gpu_memory_utilization": 0.45, "max_num_seqs": 128}}
```

训练侧使用 `ppo_max_token_len_per_gpu` 和 `log_prob_max_token_len_per_gpu`。这些建议还需要经过本地校验和真实训练复验。两个 HTTP 模式均只支持配置建议，源码修改仅在 CLI 模式开放。

## 5. 上下文和数据边界

每个 Agent 获取本角色近期对话和共享规划信息。并行 Explorer 的对话彼此分开。客户端支持单次或持续的人工指令，在模型请求前合入任务提示。会话记录和用量可以从运行目录的 `session_history.jsonl` 恢复。服务未返回用量时，客户端会估算 token 数并用 `usage.estimated` 标记。

CLI 可能向模型服务发送读取到的源码。HTTP 请求也可能包含实验配置、路径、日志摘要、历史经验和人工指令。请先确认相应服务获准处理这些数据。不要在提示词、训练脚本或配置文件里写密钥。会话与训练日志都可能含有内部信息，请限制运行目录的访问范围，分享前检查内容。

[客户端测试](../tests/test_agents.py) 使用临时 CLI 和模拟 HTTP 响应，检查接口格式、角色权限、上下文、用量和失败处理。测试不连接真实模型服务，不验证具体账号的权限、余额或模型可用性。

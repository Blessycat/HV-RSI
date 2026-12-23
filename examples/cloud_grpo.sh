#!/usr/bin/env bash
# A disposable, single-GPU Linux container. See docs/cloud.md before renting.
set -euo pipefail
umask 077
die() { printf 'HV-RSI: %s\n' "$*" >&2; exit 2; }
[[ $# == 1 ]] || die 'usage: bash examples/cloud_grpo.sh check|prepare|baseline|grid|tune'
mode=$1
case "$mode" in
    check|prepare|baseline|grid) unset OPENAI_API_KEY CODEX_API_KEY ANTHROPIC_API_KEY ;;
    tune)
        [[ -n "${OPENAI_API_KEY:-}" && -n "${CODEX_MODEL:-}" ]] || die 'tune requires OPENAI_API_KEY and CODEX_MODEL'
        unset CODEX_API_KEY CODEX_BASE_URL
        ;;
    *) die 'choose check, prepare, baseline, grid or tune' ;;
esac
cd "$(dirname "$0")/.."
root=$PWD
work=${HV_RSI_WORK:-$PWD/runs/cloud}
[[ $work == /* && $work != / ]] || die 'use a dedicated absolute HV_RSI_WORK directory'
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
[[ $CUDA_VISIBLE_DEVICES =~ ^(0|[1-9][0-9]*)$ ]] || die 'select one numeric CUDA_VISIBLE_DEVICES ID'
for tool in nvidia-smi git uv; do
    command -v "$tool" >/dev/null || die "missing $tool; check GPU passthrough and the verlai/verl:uv.cu130.dev5 image"
done
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader) || die 'nvidia-smi failed'
major=${driver%%.*}
[[ $major =~ ^[0-9]+$ && $major -ge 580 ]] || die 'this CUDA 13 recipe targets NVIDIA driver 580 or newer'
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
uv --version
echo "Work directory: $work"
parent=$work
while [[ ! -d $parent ]]; do parent=$(dirname "$parent"); done
df -h "$parent" /dev/shm
[[ -w $parent ]] || die "not writable: $parent"
if [[ $mode == check ]]; then
    echo 'Host checks only. Packages, CUDA kernels, model and network are still untested.'
    exit 0
fi

unset VIRTUAL_ENV PYTHONPATH PYTHONHOME VRSI_TRAIN_PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TRAIN_BATCH_SIZE=8 ROLLOUT_N=4
export VERL_SRC="$work/verl-v0.10.0" UV_PROJECT_ENVIRONMENT="$work/venv"
export MODEL_PATH="$work/Qwen3-0.6B" TRAIN_FILE="$work/gsm8k/train.parquet" VAL_FILE="$work/gsm8k/test.parquet"
rev=769b3e600203af5257caad7b7cdb4588b75e4e2e
if [[ $mode == prepare && ! -e $VERL_SRC ]]; then
    [[ ! -e $UV_PROJECT_ENVIRONMENT && ! -e $MODEL_PATH && ! -e $work/gsm8k ]] ||
        die 'use an empty, dedicated HV_RSI_WORK directory'
    mkdir -p "$work"
    git clone --branch v0.10.0 --depth 1 https://github.com/verl-project/verl.git "$VERL_SRC"
fi
[[ -d $VERL_SRC/.git ]] || die 'run bash examples/cloud_grpo.sh prepare first'
[[ $(git -C "$VERL_SRC" rev-parse HEAD) == "$rev" ]] || die 'unexpected veRL version; use a fresh HV_RSI_WORK'
dirty=$(git -C "$VERL_SRC" status --porcelain)
[[ -z $dirty ]] || die 'veRL checkout is dirty; inspect git status or use a fresh HV_RSI_WORK'
if [[ $mode == prepare ]]; then
    # Never sync into the image's /workspace/verl/.venv or a caller's active venv.
    [[ ! -e $UV_PROJECT_ENVIRONMENT || -f $work/.hv-venv ]] || die 'refusing to sync an unrelated venv'
    touch "$work/.hv-venv"
    (cd "$VERL_SRC" && uv sync --frozen --all-packages --extra sglang --extra megatron --python 3.12)
fi
export VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"
export PATH="$VIRTUAL_ENV/bin:$PATH"
py="$VIRTUAL_ENV/bin/python"
[[ -x $py ]] || die 'missing Python environment; run prepare first'
if [[ $mode == prepare ]]; then
    mkdir -p "$work/gsm8k"
    "$py" - <<'PY'
import os
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("PyTorch needs a visible BF16-capable CUDA GPU")
x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
if (x @ x)[0, 0].item() != 64:
    raise SystemExit("BF16 CUDA matrix multiply failed")
print("CUDA BF16 OK:", torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
import transfer_queue, flash_attn, transformer_engine.pytorch, megatron.core, sglang
from verl.models.mcore.bridge import AutoBridge
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
                  local_dir=os.environ["MODEL_PATH"],
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "LICENSE"])
PY
    "$py" "$VERL_SRC/examples/data_preprocess/gsm8k.py" --local_save_dir "$work/gsm8k"
    "$py" examples/cloud_inputs.py
    (cd "$VERL_SRC" && VERL_RSI_OUTPUT_DIR="$work" GPUS_PER_NODE=1 TOTAL_STEPS=3 VRSI_PYTHON="$py" \
        bash "$root/verl_rsi/resources/grpo_megatron.sh" --config-only) > "$work/config.txt"
fi

[[ -s $MODEL_PATH/model.safetensors && -s $TRAIN_FILE && -s $VAL_FILE && -s $work/config.txt && -s $work/inputs.json ]] ||
    die 'incomplete model, data or configuration; run prepare first'
job=(baseline)
case "$mode" in
    grid) job=(run --agent grid --fixed-workflow) ;;
    tune) job=(run --agent openai --model "$CODEX_MODEL") ;;
esac
if [[ $mode == grid || $mode == tune ]]; then
    job+=(--rounds 1 --probe-steps 2 --probe-min-speedup 1.0)
fi
job+=(--verl "$VERL_SRC" --rollout-backend sglang --gpus "$CUDA_VISIBLE_DEVICES"
      --steps 3 --warmup 1 --out "$work/experiments" --timeout 1800)
"$py" -m verl_rsi "${job[@]}" --check-only
if [[ $mode == prepare ]]; then
    echo 'Prepared. No GRPO step has run yet. Next: bash examples/cloud_grpo.sh baseline'
    exit 0
fi
echo "Starting real veRL training ($mode). Logs: $work/experiments/hv-*/trials/*/train.log"
exec "$py" -m verl_rsi "${job[@]}"

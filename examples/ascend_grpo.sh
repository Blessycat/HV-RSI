#!/usr/bin/env bash
# In a prebuilt Ascend veRL image. No CUDA, uv sync or package replacement.
set -euo pipefail
umask 077
die() { printf 'HV-RSI Ascend: %s\n' "$*" >&2; exit 2; }
[[ $# == 1 ]] || die 'usage: bash examples/ascend_grpo.sh check|prepare|baseline|grid|tune'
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
export VRSI_DEVICE=npu
export VRSI_ROLLOUT_BACKEND="${HV_ROLLOUT:-sglang}"
export HV_VERL_VERSION="${HV_VERL_VERSION:-0.10.0}"
case "$VRSI_ROLLOUT_BACKEND" in sglang|vllm) ;; *) die 'HV_ROLLOUT must be sglang or vllm' ;; esac
case "$HV_VERL_VERSION" in
    0.10.0) revision=769b3e600203af5257caad7b7cdb4588b75e4e2e ;;
    0.9.1) revision=1876b06d0a3e4e71e06230be10af14492ca8a75b ;;
    *) die 'select HV_VERL_VERSION=0.10.0 or 0.9.1' ;;
esac
work=${HV_RSI_WORK:-$root/runs/ascend}
[[ $work == /* && $work != / ]] || die 'HV_RSI_WORK needs a dedicated absolute directory'
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
for tool in python3 git npu-smi; do
    command -v "$tool" >/dev/null || die "missing $tool; use an Ascend veRL container with device passthrough"
done
ids=${HV_NPUS-0}
python3 - "$ids" <<'PY'
import sys
from verl_rsi.devices import validate_npus
try:
    validate_npus(sys.argv[1])
    if len(sys.argv[1].split(",")) not in (1, 2, 4, 8, 16):
        raise ValueError("expected 1, 2, 4, 8 or 16 logical NPUs")
except ValueError as exc:
    raise SystemExit(str(exc))
PY
# ASCEND_VISIBLE_DEVICES is owned by the container runtime. Do not remap it.
export ASCEND_RT_VISIBLE_DEVICES="$ids"
IFS=, read -ra devices <<< "$ids"
source "$root/verl_rsi/resources/ascend_env.sh"
py=$(command -v python3)
echo "veRL $HV_VERL_VERSION / $VRSI_ROLLOUT_BACKEND / MindSpeed + Megatron / logical NPU IDs $ids"
echo "Work directory: $work"
if [[ $mode == check || $mode == prepare ]]; then
    npu-smi info
    df -h "$root" /dev/shm
    "$py" examples/ascend_probe.py check
    if [[ $mode == check ]]; then
        echo 'Device and package checks passed. Run prepare to check the veRL stack and download inputs.'
        exit 0
    fi
fi

export VERL_SRC="${HV_VERL_SRC:-$work/verl-v$HV_VERL_VERSION}"
[[ $VERL_SRC == /* ]] || die 'HV_VERL_SRC must be absolute'
if [[ $mode == prepare && ! -e $VERL_SRC && -z ${HV_VERL_SRC:-} ]]; then
    mkdir -p "$work"
    git clone --depth 1 --branch "v$HV_VERL_VERSION" https://github.com/verl-project/verl.git "$VERL_SRC"
fi
[[ -e $VERL_SRC/.git ]] || die 'run bash examples/ascend_grpo.sh prepare first or check HV_VERL_SRC'
[[ $(git -C "$VERL_SRC" rev-parse HEAD) == "$revision" ]] || die "need an unmodified veRL v$HV_VERL_VERSION checkout"
dirty=$(git -C "$VERL_SRC" status --porcelain)
[[ -z $dirty ]] || die 'dirty veRL checkout; inspect git status or use a separate checkout'
export TRAIN_BATCH_SIZE=8 ROLLOUT_N=4
export MODEL_PATH="${HV_MODEL_PATH:-$work/Qwen3-0.6B}"
data=${HV_GSM8K_DIR:-$work/gsm8k}
[[ $MODEL_PATH == /* && $data == /* ]] || die 'HV_MODEL_PATH and HV_GSM8K_DIR must be absolute'
export TRAIN_FILE="$data/train.parquet" VAL_FILE="$data/test.parquet"
profile="$work/$HV_VERL_VERSION-$VRSI_ROLLOUT_BACKEND-$ids"
export MEGATRON_CONFIG_LOCK_DIR="$profile/megatron_locks"
if [[ $mode == prepare ]]; then
    mkdir -p "$MEGATRON_CONFIG_LOCK_DIR"
    # Use exactly the import search path used by the isolated training processes.
    extra=$("$py" -c 'from verl_rsi.devices import training_paths; print(training_paths(True))')
    (
        export PYTHONPATH="$VERL_SRC${extra:+:$extra}"
        "$py" examples/ascend_probe.py prepare
        if [[ -z ${HV_MODEL_PATH:-} ]]; then "$py" examples/cloud_inputs.py --download; fi
        if [[ -z ${HV_GSM8K_DIR:-} ]]; then
            mkdir -p "$data"
            "$py" "$VERL_SRC/examples/data_preprocess/gsm8k.py" --local_save_dir "$data"
        fi
        "$py" examples/cloud_inputs.py --manifest "$profile/inputs.json"
        cd "$VERL_SRC"
        VERL_RSI_OUTPUT_DIR="$profile" GPUS_PER_NODE="${#devices[@]}" TOTAL_STEPS=3 VRSI_PYTHON="$py" \
            bash "$root/verl_rsi/resources/grpo_megatron.sh" --config-only > "$profile/config.txt"
    )
fi
[[ -s $MODEL_PATH/model.safetensors && -s $TRAIN_FILE && -s $VAL_FILE && -s $profile/inputs.json && -s $profile/config.txt ]] ||
    die 'missing inputs or config; run prepare with the same backend, version and logical device IDs'
job=(baseline)
case "$mode" in
    grid) job=(run --agent grid --fixed-workflow) ;;
    tune) job=(run --agent openai --model "$CODEX_MODEL") ;;
esac
if [[ $mode == grid || $mode == tune ]]; then
    job+=(--rounds 1 --probe-steps 2 --probe-min-speedup 1.0)
fi
job+=(--verl "$VERL_SRC" --rollout-backend "$VRSI_ROLLOUT_BACKEND" --npus "$ids"
      --steps 3 --warmup 1 --out "$profile/experiments" --timeout 1800)
"$py" -m verl_rsi "${job[@]}" --check-only
if [[ $mode == prepare ]]; then
    echo 'Prepared. No GRPO step has run yet. Next: bash examples/ascend_grpo.sh baseline'
    exit 0
fi
echo "Starting real Ascend GRPO ($mode). Logs: $profile/experiments/hv-*/trials/*/train.log"
exec "$py" -m verl_rsi "${job[@]}"

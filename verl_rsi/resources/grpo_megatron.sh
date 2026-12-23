#!/usr/bin/env bash
# Single-node, small dense HF model (e.g. Qwen3-0.6B) + veRL GSM8K parquet.
# Target veRL v0.10.0: https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/config/ppo_trainer.yaml
# Run from the veRL candidate root. The only optional argument prints Hydra's job config.
set -euo pipefail

die() { echo "GRPO example: $*" >&2; exit 2; }
config_args=()
if [[ $# == 1 && $1 == --config-only ]]; then
    config_args=(--cfg job)
elif (( $# != 0 )); then
    die "usage: bash grpo_megatron.sh [--config-only]"
fi

# Select the backend once for the entire campaign. Never fall back mid-run.
rollout_backend=${VRSI_ROLLOUT_BACKEND-sglang}
case "$rollout_backend" in
    sglang|vllm) ;;
    *) die "VRSI_ROLLOUT_BACKEND must be sglang or vllm" ;;
esac

[[ -f verl/trainer/main_ppo.py ]] || die "expected a veRL candidate worktree as the current directory"
: "${MODEL_PATH:?absolute path to a local Hugging Face model}"
: "${TRAIN_FILE:?absolute path to a veRL training parquet}"
: "${VAL_FILE:?absolute path to a veRL validation parquet}"
: "${VERL_RSI_OUTPUT_DIR:?absolute trial output directory}"
[[ $MODEL_PATH == /* && -f $MODEL_PATH/config.json ]] || die "model directory needs config.json"
[[ $TRAIN_FILE == /* && -f $TRAIN_FILE && $VAL_FILE == /* && -f $VAL_FILE ]] || die "check local parquet paths"
[[ $VERL_RSI_OUTPUT_DIR == /* ]] || die "use an absolute trial output directory"

device=${VRSI_DEVICE:-cuda}
device_args=()
case "$device" in
    cuda)
        ids=${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES}
        export CUDA_DEVICE_MAX_CONNECTIONS=1
        actor_lr=1e-6
        ;;
    npu)
        ids=${ASCEND_RT_VISIBLE_DEVICES:?set ASCEND_RT_VISIBLE_DEVICES}
        HV_VERL_VERSION=$(cat verl/version/version)
        if [[ $HV_VERL_VERSION == 0.10.0.dev ]]; then HV_VERL_VERSION=0.10.0; fi
        export HV_VERL_VERSION
        [[ $HV_VERL_VERSION == 0.10.0 || $HV_VERL_VERSION == 0.9.1 ]] || die "unsupported Ascend veRL version"
        export VRSI_ROLLOUT_BACKEND="$rollout_backend"
        source "$(dirname "${BASH_SOURCE[0]}")/ascend_env.sh"
        export MEGATRON_CONFIG_LOCK_DIR="$VERL_RSI_OUTPUT_DIR/megatron_locks"
        mkdir -p "$MEGATRON_CONFIG_LOCK_DIR"
        actor_lr=5e-7
        device_args=(trainer.device=npu actor_rollout_ref.actor.use_torch_compile=false
                     actor_rollout_ref.ref.use_torch_compile=false actor_rollout_ref.model.use_fused_kernels=false
                     actor_rollout_ref.rollout.enforce_eager=true)
        if [[ $rollout_backend == sglang ]]; then
            device_args+=(+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=ascend
                          +actor_rollout_ref.rollout.engine_kwargs.sglang.device=npu)
            if [[ $HV_VERL_VERSION == 0.9.1 ]]; then
                device_args+=(actor_rollout_ref.actor.megatron.vanilla_mbridge=true
                              actor_rollout_ref.ref.megatron.vanilla_mbridge=true)
            fi
        fi
        ;;
    *) die "unknown VRSI_DEVICE" ;;
esac
[[ $ids =~ ^[0-9]+(,[0-9]+)*$ ]] || die "expected comma-separated device IDs"
IFS=, read -ra devices <<< "$ids"
seen=,
for id in "${devices[@]}"; do
    [[ $id =~ ^(0|[1-9][0-9]*)$ && $seen != *",$id,"* ]] || die "invalid or duplicate device ID $id"
    seen+="$id,"
done
: "${GPUS_PER_NODE:?set the expected logical device count}"
: "${TOTAL_STEPS:?set the number of measured and warmup steps combined}"
: "${TRAIN_BATCH_SIZE:=8}" "${ROLLOUT_N:=4}"
: "${VRSI_MEMORY:=0.5}" "${VRSI_MAX_SEQS:=256}"
: "${VRSI_ACTOR_TOKENS:=16384}" "${VRSI_LOGPROB_TOKENS:=16384}"
[[ $VRSI_MEMORY =~ ^0\.[0-9]*[1-9][0-9]*$ ]] || die "VRSI_MEMORY must be a decimal in (0, 1)"
for value in "$GPUS_PER_NODE" "$TOTAL_STEPS" "$TRAIN_BATCH_SIZE" "$ROLLOUT_N" \
    "$VRSI_MAX_SEQS" "$VRSI_ACTOR_TOKENS" "$VRSI_LOGPROB_TOKENS"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || die "positive integer required, got $value"
done
(( VRSI_ACTOR_TOKENS >= 1024 && VRSI_LOGPROB_TOKENS >= 1024 )) || die "token budgets must fit a prompt plus response"
(( GPUS_PER_NODE == ${#devices[@]} )) || die "device count does not match visibility"
(( ROLLOUT_N >= 2 )) || die "GRPO requires at least two responses per prompt"
(( TRAIN_BATCH_SIZE * ROLLOUT_N % GPUS_PER_NODE == 0 )) || die "responses must divide evenly across workers"

# Start local Ray so workers inherit this candidate's imports and device mask.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local RAY_DEDUP_LOGS=0 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# Keep CPU worker counts small on a single rented GPU. The prompt + response
# window is 1024; the rollout server needn't allocate for the full HF context.
workers=8
if (( GPUS_PER_NODE == 1 )); then workers=1; fi
exec "${VRSI_PYTHON:-python3}" -m verl.trainer.main_ppo "${config_args[@]}" \
    model_engine=megatron "${device_args[@]}" \
    ray_kwargs.ray_init.runtime_env.py_executable=null \
    algorithm.adv_estimator=grpo \
    'data.train_files=${oc.env:TRAIN_FILE}' \
    'data.val_files=${oc.env:VAL_FILE}' \
    data.train_batch_size="$TRAIN_BATCH_SIZE" data.shuffle=false data.seed=42 \
    data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=true \
    data.dataloader_num_workers="$workers" reward.num_workers="$workers" \
    +data.apply_chat_template_kwargs.enable_thinking=false \
    'actor_rollout_ref.model.path=${oc.env:MODEL_PATH}' \
    actor_rollout_ref.actor.optim.lr="$actor_lr" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$TRAIN_BATCH_SIZE" \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$VRSI_ACTOR_TOKENS" \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.seed=42 \
    actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.name="$rollout_backend" actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.agent.num_workers="$workers" actor_rollout_ref.rollout.max_model_len=2048 \
    actor_rollout_ref.rollout.gpu_memory_utilization="$VRSI_MEMORY" \
    actor_rollout_ref.rollout.max_num_seqs="$VRSI_MAX_SEQS" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$VRSI_LOGPROB_TOKENS" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$VRSI_LOGPROB_TOKENS" \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.seed=42 \
    trainer.nnodes=1 trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.total_training_steps="$TOTAL_STEPS" trainer.resume_mode=disable \
    trainer.val_before_train=false trainer.save_freq=-1 trainer.test_freq=-1 \
    'trainer.logger=[console]' \
    'trainer.default_local_dir=${oc.env:VERL_RSI_OUTPUT_DIR}/checkpoints' \
    'hydra.run.dir=${oc.env:VERL_RSI_OUTPUT_DIR}/hydra' hydra.job.chdir=false

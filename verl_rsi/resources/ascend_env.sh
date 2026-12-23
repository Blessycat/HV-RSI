# Sourced by the Ascend container example and every veRL training process.
# An image may already have sourced all of these in its entrypoint.
ascend_setup() {
    local toolkit=/usr/local/Ascend/ascend-toolkit/set_env.sh
    local atb=/usr/local/Ascend/nnal/atb/set_env.sh
    local ir=/usr/local/Ascend/cann-9.1.0/share/info/ascendnpu-ir/bin/set_env.sh
    local vendor
    # Vendor setup scripts use optional variables and inspect their own arguments.
    set +u
    if [[ -z $ASCEND_HOME_PATH && -f $toolkit ]]; then source "$toolkit"; fi
    if [[ $VRSI_ROLLOUT_BACKEND == sglang && $HV_VERL_VERSION == 0.10.0 ]]; then
        if [[ -f $ir ]]; then source "$ir"; fi
        if [[ -z $ATB_HOME_PATH && -f $atb ]]; then source "$atb" --cxx_abi=1; fi
        for vendor in customize custom_transformer; do
            local envfile="$ASCEND_HOME_PATH/opp/vendors/$vendor/bin/set_env.bash"
            if [[ -n $ASCEND_HOME_PATH && -f $envfile ]]; then source "$envfile"; fi
        done
        export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python SGLANG_ZBAL_LOCAL_MEM_SIZE=0
    elif [[ -z $ATB_HOME_PATH && -f $atb ]]; then
        source "$atb"
    fi
    set -u
    unset CUDA_VISIBLE_DEVICES CUDA_DEVICE_MAX_CONNECTIONS VERL_ENGINE_DEVICE VERL_ENGINE_VENDOR
    export VERL_PLATFORM=huawei RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1500}"
    export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
    export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
}
ascend_setup

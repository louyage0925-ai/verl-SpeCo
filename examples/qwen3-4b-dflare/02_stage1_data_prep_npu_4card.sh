#!/usr/bin/env bash
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail

# Ascend 910B 4-card Stage 1 offline data preparation for Qwen3-4B DFlare two-stage
# training (36 target layers, hidden_size=2560, 9 uniformly spaced aux layers).
#
# Matches AngelSlim/Qwen3-4b-dflare & DFlare paper (Sec. 4 / Appendix A.1):
#   1) STAGE=responses (Stage 1a):
#      Launches 4x TP=1 vLLM-Ascend Qwen3-4B servers across cards 0..3 and regenerates
#      on-policy target responses at temperature=0.6 on the sampled prompts.
#   2) STAGE=hidden (Stage 1b):
#      Launches 4x TP=1 vLLM-Ascend Qwen3-4B servers with method=extract_hidden_states
#      capturing vLLM 1-based layer outputs [2,6,10,14,18,22,26,30,34] (0-based decoder
#      target_layer_ids [1,5,9,13,17,21,25,29,33]), and saves a standalone_raw_hidden
#      directory consumed by Stage 2 (DATA_SOURCE=saved_hidden).
#
# Usage:
#   MODEL_PATH=/models/Qwen3-4B \
#   PROMPT_INPUT=/data/dflare_sampled_100000_prompt_only.jsonl \
#   RESPONSE_OUTPUT=/data/qwen3_4b_dflare_100k_responses.jsonl \
#   HIDDEN_OUTPUT_DIR=/data/qwen3_4b_dflare_100k_raw_hidden \
#   STAGE=all \
#   bash examples/qwen3-4b-dflare/02_stage1_data_prep_npu_4card.sh

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../.." && pwd)
cd "${repo_root}"

# ARM host memory hygiene for 9-layer hidden-state extraction on Ascend 910B.
case "${LD_PRELOAD:-}" in
    *libjemalloc*) ;;
    *)
        if [ -f /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 ]; then
            export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
        elif [ -f /usr/lib64/libjemalloc.so.2 ]; then
            export LD_PRELOAD="/usr/lib64/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
        fi
        ;;
esac
export MALLOC_CONF="${MALLOC_CONF:-narenas:8,thp:never,metadata_thp:disabled,dirty_decay_ms:0,muzzy_decay_ms:0}"
export SPECO_JEMALLOC_RECLAIM_MODE="${SPECO_JEMALLOC_RECLAIM_MODE:-purge}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# ---------- Paths & stage selector ----------
STAGE=${STAGE:-all} # responses | hidden | all
PYTHON_BIN=${PYTHON_BIN:-python3}
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3-4B}
PROMPT_INPUT=${PROMPT_INPUT:-/path/to/dflare_sampled_prompts.jsonl}
RESPONSE_OUTPUT=${RESPONSE_OUTPUT:-/path/to/qwen3_4b_dflare_responses.jsonl}
HIDDEN_OUTPUT_DIR=${HIDDEN_OUTPUT_DIR:-/path/to/qwen3_4b_dflare_raw_hidden_dir}
HIDDEN_STATES_TMP_DIR=${HIDDEN_STATES_TMP_DIR:-/tmp/speco-qwen3-4b-dflare-vllm-hidden-states-4card}

# ---------- Ascend 910B 4-card vLLM-Ascend service pool ----------
# Qwen3-4B bf16 (~8 GB weights) runs comfortably at TP=1 on 64 GB 910B -> 4 parallel replicas.
DEVICE_ENV=${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}
VLLM_DEVICES=${VLLM_DEVICES:-0,1,2,3}
VLLM_TP=${VLLM_TP:-1}
VLLM_HOST=${VLLM_HOST:-127.0.0.1}
VLLM_BASE_PORT=${VLLM_BASE_PORT:-8000}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.85}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-256}
VLLM_READY_TIMEOUT_SECONDS=${VLLM_READY_TIMEOUT_SECONDS:-300}
VLLM_LOG_DIR=${VLLM_LOG_DIR:-/tmp/speco-qwen3-4b-dflare-stage1-vllm-logs-4card}

# Qwen3-4B (36 layers) DFlare 9-layer capture contract (matches AngelSlim/Qwen3-4b-dflare):
#   vLLM 1-based aux output IDs [2,6,10,14,18,22,26,30,34]
#   -> 0-based decoder target_layer_ids [1,5,9,13,17,21,25,29,33].
# Pure CE DFlare (paper default, dflare_lk_loss_alpha=0) does not need final layer 36.
VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS:-'[2,6,10,14,18,22,26,30,34]'}
INCLUDE_FINAL_HIDDEN=${INCLUDE_FINAL_HIDDEN:-false}
if [[ "${INCLUDE_FINAL_HIDDEN}" == "true" ]]; then
    VLLM_HIDDEN_STATE_LAYER_IDS=${VLLM_HIDDEN_STATE_LAYER_IDS:-'[2,6,10,14,18,22,26,30,34,36]'}
else
    VLLM_HIDDEN_STATE_LAYER_IDS=${VLLM_HIDDEN_STATE_LAYER_IDS:-"${VLLM_AUX_HIDDEN_STATE_LAYER_IDS}"}
fi

# ---------- Paper generation & sequence settings ----------
TEMPERATURE=${TEMPERATURE:-0.6}
TOP_P=${TOP_P:-0.95}
SEED=${SEED:-42}
PRODUCER_MAX_SEQUENCE_LENGTH=${PRODUCER_MAX_SEQUENCE_LENGTH:-3072}
PRODUCER_GENERATION_MAX_TOKENS=${PRODUCER_GENERATION_MAX_TOKENS:-2560}
MAX_SAMPLES=${MAX_SAMPLES:-0} # 0 = all rows in input
RESUME=${RESUME:-true}
ON_ERROR=${ON_ERROR:-skip}

# Concurrency across 4x Qwen3-4B TP=1 endpoints (hidden_size=2560).
RESP_MAX_INFLIGHT=${RESP_MAX_INFLIGHT:-128}
RESP_PER_ENDPOINT_CONCURRENCY=${RESP_PER_ENDPOINT_CONCURRENCY:-32}
HIDDEN_MAX_INFLIGHT=${HIDDEN_MAX_INFLIGHT:-32}
HIDDEN_PER_ENDPOINT_CONCURRENCY=${HIDDEN_PER_ENDPOINT_CONCURRENCY:-8}
HIDDEN_FILE_CONCURRENCY=${HIDDEN_FILE_CONCURRENCY:-8}
VALIDATE_HIDDEN_OUTPUTS=${VALIDATE_HIDDEN_OUTPUTS:-false}

PIDS=()
cleanup() {
    if (( ${#PIDS[@]} > 0 )); then
        kill "${PIDS[@]}" 2>/dev/null || true
        wait "${PIDS[@]}" 2>/dev/null || true
        PIDS=()
    fi
}
trap cleanup EXIT INT TERM

IFS=',' read -r -a DEVICE_IDS <<< "${VLLM_DEVICES}"
device_count=${#DEVICE_IDS[@]}
if (( device_count % VLLM_TP != 0 )); then
    echo "VLLM_DEVICES count (${device_count}) must be divisible by VLLM_TP (${VLLM_TP})" >&2
    exit 2
fi
service_count=$((device_count / VLLM_TP))

build_endpoints() {
    local endpoints=()
    for ((i = 0; i < service_count; i++)); do
        endpoints+=("http://${VLLM_HOST}:$((VLLM_BASE_PORT + i))/v1")
    done
    local joined
    joined=$(IFS=,; echo "[${endpoints[*]}]")
    printf '%s' "${joined}"
}

start_vllm_pool() {
    local mode=$1 # responses | hidden
    cleanup
    mkdir -p "${VLLM_LOG_DIR}"
    local spec_cfg
    spec_cfg=$(printf '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":%s}}}' "${VLLM_HIDDEN_STATE_LAYER_IDS}")

    for ((service_index = 0; service_index < service_count; service_index++)); do
        local first_device=$((service_index * VLLM_TP))
        local service_devices=${DEVICE_IDS[first_device]}
        for ((tp_index = 1; tp_index < VLLM_TP; tp_index++)); do
            service_devices+=",${DEVICE_IDS[first_device + tp_index]}"
        done
        local port=$((VLLM_BASE_PORT + service_index))
        local log_file="${VLLM_LOG_DIR}/vllm_${mode}_svc${service_index}_port${port}.log"

        if [[ "${mode}" == "responses" ]]; then
            env "${DEVICE_ENV}=${service_devices}" vllm serve "${MODEL_PATH}" \
                --host "${VLLM_HOST}" \
                --port "${port}" \
                --tensor-parallel-size "${VLLM_TP}" \
                --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
                --max-num-seqs "${VLLM_MAX_NUM_SEQS}" \
                --max-model-len "${PRODUCER_MAX_SEQUENCE_LENGTH}" \
                >"${log_file}" 2>&1 &
        else
            local svc_hs_dir="${HIDDEN_STATES_TMP_DIR}/service-${service_index}"
            mkdir -p "${svc_hs_dir}"
            local kv_cfg
            kv_cfg=$(printf '{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"%s","use_synchronization_lock":true}}' "${svc_hs_dir}")
            env "${DEVICE_ENV}=${service_devices}" vllm serve "${MODEL_PATH}" \
                --host "${VLLM_HOST}" \
                --port "${port}" \
                --tensor-parallel-size "${VLLM_TP}" \
                --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
                --max-num-seqs "${VLLM_MAX_NUM_SEQS}" \
                --max-model-len "${PRODUCER_MAX_SEQUENCE_LENGTH}" \
                --speculative-config "${spec_cfg}" \
                --kv-transfer-config "${kv_cfg}" \
                --no-enable-chunked-prefill \
                >"${log_file}" 2>&1 &
        fi
        PIDS+=("$!")
    done

    local endpoints
    endpoints=$(build_endpoints)
    echo "[Qwen3-4B 4-card Stage 1:${mode}] Started ${service_count} vLLM-Ascend servers (${endpoints}); logs in ${VLLM_LOG_DIR}"
    "${PYTHON_BIN}" tools/wait_for_vllm_endpoints.py \
        --endpoints "${endpoints}" \
        --timeout-seconds "${VLLM_READY_TIMEOUT_SECONDS}"
}

ENDPOINTS=$(build_endpoints)

if [[ "${STAGE}" == "responses" || "${STAGE}" == "all" ]]; then
    start_vllm_pool "responses"
    MODEL_PATH="${MODEL_PATH}" \
    TASK=responses \
    INPUT_PATH="${PROMPT_INPUT}" \
    OUTPUT_PATH="${RESPONSE_OUTPUT}" \
    RESUME="${RESUME}" \
    ON_ERROR="${ON_ERROR}" \
    MAX_SAMPLES="${MAX_SAMPLES}" \
    SPECO_VLLM_ENDPOINTS="${ENDPOINTS}" \
    VLLM_MAX_INFLIGHT_REQUESTS="${RESP_MAX_INFLIGHT}" \
    VLLM_PER_ENDPOINT_CONCURRENCY="${RESP_PER_ENDPOINT_CONCURRENCY}" \
    PRODUCER_GENERATION_MAX_TOKENS="${PRODUCER_GENERATION_MAX_TOKENS}" \
    TEMPERATURE="${TEMPERATURE}" \
    TOP_P="${TOP_P}" \
    SEED="${SEED}" \
        bash tools/run_standalone_data_generation.sh
    cleanup
fi

if [[ "${STAGE}" == "hidden" || "${STAGE}" == "all" ]]; then
    start_vllm_pool "hidden"
    MODEL_PATH="${MODEL_PATH}" \
    TASK=hidden \
    INPUT_PATH="${RESPONSE_OUTPUT}" \
    OUTPUT_PATH="${HIDDEN_OUTPUT_DIR}" \
    RESUME="${RESUME}" \
    ON_ERROR="${ON_ERROR}" \
    MAX_SAMPLES="${MAX_SAMPLES}" \
    SPECO_VLLM_ENDPOINTS="${ENDPOINTS}" \
    VLLM_MAX_INFLIGHT_REQUESTS="${HIDDEN_MAX_INFLIGHT}" \
    VLLM_PER_ENDPOINT_CONCURRENCY="${HIDDEN_PER_ENDPOINT_CONCURRENCY}" \
    VLLM_AUX_HIDDEN_STATE_LAYER_IDS="${VLLM_AUX_HIDDEN_STATE_LAYER_IDS}" \
    INCLUDE_FINAL_HIDDEN="${INCLUDE_FINAL_HIDDEN}" \
    VALIDATE_HIDDEN_OUTPUTS="${VALIDATE_HIDDEN_OUTPUTS}" \
    HIDDEN_FILE_CONCURRENCY="${HIDDEN_FILE_CONCURRENCY}" \
    PRODUCER_MAX_SEQUENCE_LENGTH="${PRODUCER_MAX_SEQUENCE_LENGTH}" \
        bash tools/run_standalone_data_generation.sh
    cleanup
fi

echo "[Qwen3-4B 4-card Stage 1] Completed STAGE=${STAGE}."

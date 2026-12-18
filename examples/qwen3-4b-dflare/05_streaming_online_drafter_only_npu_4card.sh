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

# Ascend 910B 4-card (4 x 64 GB HBM) single-node ONLINE STREAMING training script
# that FREEZES Qwen3-4B (target) and trains ONLY the DFlare draft model — with
# NO Stage-1 disk cache and NO RL reward dataset required.
#
# Default 4-card split (overridable via VLLM_DEVICES / TRAIN_DEVICES):
#   - NPUs 0,1 (2x TP=1): Frozen Qwen3-4B vLLM-Ascend extract_hidden_states servers
#     streaming 9-layer hidden states [2,6,10,14,18,22,26,30,34] live.
#   - NPUs 2,3 (2x DDP) : DFlare 7-layer draft model training (paper mode:
#     mask_token_id=151669, block_size=16, max_seq=3072, DFLARE_MAX_PACKED_LEN=3072,
#     full_vocab chunked CE, epoch_step gamma 4.5->9.5).
#
# Input JSONL modes:
#   - prompt_only JSONL (direct output of 01_sample_offline_dataset.py):
#       keep ON_MISSING_RESPONSE=generate (target vLLM generates responses & extracts
#       hidden states on the fly).
#   - responses JSONL (already contains assistant responses, e.g. from Stage 1a):
#       set ON_MISSING_RESPONSE=skip for maximum prefill-only extraction speed.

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

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../.." && pwd)
cd "${repo_root}"

# ---------- Paths ----------
PYTHON_BIN=${PYTHON_BIN:-python3}
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3-4B}
TRAIN_FILE=${TRAIN_FILE:-/path/to/dflare_sampled_100000_prompt_only.jsonl}
DRAFTER_PATH=${DRAFTER_PATH:-}
DRAFT_CKPTS_DIR=${DRAFT_CKPTS_DIR:-/path/to/qwen3_4b_dflare_streaming_ckpts_npu_4card}

# ---------- 4-card NPU split: Frozen Target vLLM + Drafter Training ----------
DEVICE_ENV=${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}
VLLM_DEVICES=${VLLM_DEVICES:-0,1}
VLLM_TP=${VLLM_TP:-1}
TRAIN_DEVICES=${TRAIN_DEVICES:-2,3}
VLLM_HOST=${VLLM_HOST:-127.0.0.1}
VLLM_BASE_PORT=${VLLM_BASE_PORT:-8000}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.85}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-128}
VLLM_READY_TIMEOUT_SECONDS=${VLLM_READY_TIMEOUT_SECONDS:-300}
VLLM_LOG_DIR=${VLLM_LOG_DIR:-/tmp/speco-qwen3-4b-dflare-streaming-vllm-logs-4card}
HIDDEN_STATES_TMP_DIR=${HIDDEN_STATES_TMP_DIR:-/tmp/speco-qwen3-4b-dflare-streaming-hs-4card}

IFS=',' read -r -a VLLM_DEV_ARR <<< "${VLLM_DEVICES}"
IFS=',' read -r -a TRAIN_DEV_ARR <<< "${TRAIN_DEVICES}"
TRAIN_NPUS=${TRAIN_NPUS:-${#TRAIN_DEV_ARR[@]}}
vllm_dev_count=${#VLLM_DEV_ARR[@]}
if (( vllm_dev_count % VLLM_TP != 0 )); then
    echo "VLLM_DEVICES count (${vllm_dev_count}) must be divisible by VLLM_TP (${VLLM_TP})" >&2
    exit 2
fi
service_count=$((vllm_dev_count / VLLM_TP))

# ---------- Qwen3-4B DFlare contract & paper hyperparameters ----------
VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS:-'[2,6,10,14,18,22,26,30,34]'}
DFLARE_BLOCK_SIZE=${DFLARE_BLOCK_SIZE:-16}
DFLARE_NUM_ANCHORS=${DFLARE_NUM_ANCHORS:-256}
DFLARE_NUM_HIDDEN_LAYERS=${DFLARE_NUM_HIDDEN_LAYERS:-7}
DFLARE_NUM_TARGET_LAYERS=${DFLARE_NUM_TARGET_LAYERS:-9}
DFLARE_MASK_TOKEN_ID=${DFLARE_MASK_TOKEN_ID:-151669}
DFLARE_FUSION_INIT_MODE=${DFLARE_FUSION_INIT_MODE:-distance_prior}
DFLARE_FUSION_INIT_ALPHA=${DFLARE_FUSION_INIT_ALPHA:-2.0}
DFLARE_USE_HETEROGENEOUS_KV=${DFLARE_USE_HETEROGENEOUS_KV:-true}
DFLARE_USE_FUSION_SOFTMAX=${DFLARE_USE_FUSION_SOFTMAX:-true}

DFLARE_MAX_WINDOW=${DFLARE_MAX_WINDOW:-0}
DFLARE_LOSS_MODE=${DFLARE_LOSS_MODE:-full_vocab}
DFLARE_CE_CHUNK_SIZE=${DFLARE_CE_CHUNK_SIZE:-1024}
DFLARE_ACTIVATION_CHECKPOINTING=${DFLARE_ACTIVATION_CHECKPOINTING:-true}
DFLARE_NPU_FUSION_ATTENTION=${DFLARE_NPU_FUSION_ATTENTION:-false}
DFLARE_PACKING_ENABLE=${DFLARE_PACKING_ENABLE:-true}
DFLARE_MAX_PACKED_LEN=${DFLARE_MAX_PACKED_LEN:-3072}

DFLARE_GAMMA_SCHEDULE=${DFLARE_GAMMA_SCHEDULE:-epoch_step} # epoch_step | linear | fixed
DFLARE_LOSS_DECAY_GAMMA=${DFLARE_LOSS_DECAY_GAMMA:-7.0}
DFLARE_GAMMA_START=${DFLARE_GAMMA_START:-4.5}
DFLARE_GAMMA_MAX=${DFLARE_GAMMA_MAX:-9.5}
DFLARE_GAMMA_EPOCH_INCREMENT=${DFLARE_GAMMA_EPOCH_INCREMENT:-1.0}

TRAINING_STRATEGY=${TRAINING_STRATEGY:-ddp}
PRODUCER_MAX_SEQUENCE_LENGTH=${PRODUCER_MAX_SEQUENCE_LENGTH:-3072}
PRODUCER_MAX_FEATURE_LENGTH=${PRODUCER_MAX_FEATURE_LENGTH:-0}
PRODUCER_GENERATION_MAX_TOKENS=${PRODUCER_GENERATION_MAX_TOKENS:-2560}
ON_MISSING_RESPONSE=${ON_MISSING_RESPONSE:-generate}

BATCH_SIZE_PER_GPU=${BATCH_SIZE_PER_GPU:-4} # 2 NPUs x 4 = GBS 8 (or 8 -> GBS 16)
EPOCHS=${EPOCHS:-6}
LEARNING_RATE=${LEARNING_RATE:-6e-4}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-global_cosine}
WARMUP_RATIO=${WARMUP_RATIO:-0.04}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.0}

if [[ -z "${NUM_SAMPLES:-}" ]]; then
    if [[ -f "${TRAIN_FILE}" && "${TRAIN_FILE,,}" == *.jsonl ]]; then
        NUM_SAMPLES=$(wc -l < "${TRAIN_FILE}" | tr -d '[:space:]')
    else
        NUM_SAMPLES=100000
    fi
fi
GLOBAL_BATCH_SIZE=$((TRAIN_NPUS * BATCH_SIZE_PER_GPU))
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-$((NUM_SAMPLES / GLOBAL_BATCH_SIZE))}
if (( STEPS_PER_EPOCH < 1 )); then
    STEPS_PER_EPOCH=1
fi
MAX_STEPS=${MAX_STEPS:-$((STEPS_PER_EPOCH * EPOCHS))}
LR_DECAY_STEPS=${LR_DECAY_STEPS:-${MAX_STEPS}}
if [[ -z "${LR_WARMUP_STEPS:-}" ]]; then
    LR_WARMUP_STEPS=$("${PYTHON_BIN}" -c "m=int(${MAX_STEPS}); r=float(${WARMUP_RATIO}); print(min(max(int(round(m*r)), 1), max(m-1, 0)))")
fi
SAVE_INTERVAL_STEPS=${SAVE_INTERVAL_STEPS:-${STEPS_PER_EPOCH}}
DFLARE_GAMMA_STEPS_PER_EPOCH=${DFLARE_GAMMA_STEPS_PER_EPOCH:-${STEPS_PER_EPOCH}}
DFLARE_GAMMA_TOTAL_STEPS=${DFLARE_GAMMA_TOTAL_STEPS:-${MAX_STEPS}}

SCHEDULER_MAX_PENDING=${PRODUCER_MAX_PENDING_SAMPLES:-512}
CONSUMER_BATCH_WORKERS=${CONSUMER_BATCH_WORKERS:-4}
CONSUMER_PREFETCH_BATCHES=${CONSUMER_PREFETCH_BATCHES:-4}
if [[ -z "${PRODUCER_SHUFFLE:-}" ]]; then
    case "${TRAIN_FILE,,}" in
        *.parquet|*.pq) PRODUCER_SHUFFLE=false ;;
        *) PRODUCER_SHUFFLE=true ;;
    esac
fi

PIDS=()
cleanup() {
    if (( ${#PIDS[@]} > 0 )); then
        kill "${PIDS[@]}" 2>/dev/null || true
        wait "${PIDS[@]}" 2>/dev/null || true
        PIDS=()
    fi
}
trap cleanup EXIT INT TERM

mkdir -p "${VLLM_LOG_DIR}"
SPEC_CFG=$(printf '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":%s}}}' "${VLLM_AUX_HIDDEN_STATE_LAYER_IDS}")
ENDPOINTS=()
for ((service_index = 0; service_index < service_count; service_index++)); do
    first_device=$((service_index * VLLM_TP))
    service_devices=${VLLM_DEV_ARR[first_device]}
    for ((tp_index = 1; tp_index < VLLM_TP; tp_index++)); do
        service_devices+=",${VLLM_DEV_ARR[first_device + tp_index]}"
    done
    port=$((VLLM_BASE_PORT + service_index))
    svc_hs_dir="${HIDDEN_STATES_TMP_DIR}/service-${service_index}"
    mkdir -p "${svc_hs_dir}"
    kv_cfg=$(printf '{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"%s","use_synchronization_lock":true}}' "${svc_hs_dir}")
    log_file="${VLLM_LOG_DIR}/vllm_svc${service_index}_port${port}.log"
    env "${DEVICE_ENV}=${service_devices}" vllm serve "${MODEL_PATH}" \
        --host "${VLLM_HOST}" \
        --port "${port}" \
        --tensor-parallel-size "${VLLM_TP}" \
        --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
        --max-num-seqs "${VLLM_MAX_NUM_SEQS}" \
        --max-model-len "${PRODUCER_MAX_SEQUENCE_LENGTH}" \
        --speculative-config "${SPEC_CFG}" \
        --kv-transfer-config "${kv_cfg}" \
        --no-enable-chunked-prefill \
        >"${log_file}" 2>&1 &
    PIDS+=("$!")
    ENDPOINTS+=("http://${VLLM_HOST}:${port}/v1")
done

SPECO_VLLM_ENDPOINTS=$(IFS=,; echo "[${ENDPOINTS[*]}]")
echo "[Qwen3-4B 4-card Streaming Frozen-Target] vllm_devices=${VLLM_DEVICES} (${service_count}x TP=${VLLM_TP}) " \
     "train_devices=${TRAIN_DEVICES} (${TRAIN_NPUS} NPUs) gbs=${GLOBAL_BATCH_SIZE} max_steps=${MAX_STEPS}"
"${PYTHON_BIN}" tools/wait_for_vllm_endpoints.py \
    --endpoints "${SPECO_VLLM_ENDPOINTS}" \
    --timeout-seconds "${VLLM_READY_TIMEOUT_SECONDS}"

export "${DEVICE_ENV}=${TRAIN_DEVICES}" SPECO_VLLM_ENDPOINTS

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m verl_speco.standalone_tq_training_launcher \
    speco.draft_training.runtime_backend=ray \
    speco.draft_training.standalone=True \
    speco.draft_training.nnodes=1 \
    "speco.draft_training.num_gpus_per_node=${TRAIN_NPUS}" \
    speco.draft_training.data_source=online \
    "speco.draft_training.scheduler.low_watermark_samples=${SCHEDULER_LOW_WATERMARK_SAMPLES:-$((SCHEDULER_MAX_PENDING / 2))}" \
    "speco.draft_training.scheduler.high_watermark_samples=${SCHEDULER_HIGH_WATERMARK_SAMPLES:-${SCHEDULER_MAX_PENDING}}" \
    "data.train_files=${TRAIN_FILE}" \
    "actor_rollout_ref.model.path=${MODEL_PATH}" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DFLARE \
    "actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH}" \
    "actor_rollout_ref.rollout.drafter.checkpoint_path=${DRAFT_CKPTS_DIR}" \
    actor_rollout_ref.rollout.drafter.training.mode=offline \
    "actor_rollout_ref.rollout.drafter.training.strategy=${TRAINING_STRATEGY}" \
    actor_rollout_ref.rollout.drafter.training.gradient_accumulation_steps=1 \
    actor_rollout_ref.rollout.drafter.training.use_logits=False \
    actor_rollout_ref.rollout.drafter.training.preserve_prompt_hidden_states=true \
    "actor_rollout_ref.rollout.drafter.training.packing.enable=${DFLARE_PACKING_ENABLE}" \
    "actor_rollout_ref.rollout.drafter.training.packing.max_packed_len=${DFLARE_MAX_PACKED_LEN}" \
    "actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_batch_workers=${CONSUMER_BATCH_WORKERS}" \
    "actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_prefetch_batches=${CONSUMER_PREFETCH_BATCHES}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_block_size=${DFLARE_BLOCK_SIZE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_anchors=${DFLARE_NUM_ANCHORS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_hidden_layers=${DFLARE_NUM_HIDDEN_LAYERS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_target_layers=${DFLARE_NUM_TARGET_LAYERS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_mask_token_id=${DFLARE_MASK_TOKEN_ID}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_fusion_init_mode=${DFLARE_FUSION_INIT_MODE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_fusion_init_alpha=${DFLARE_FUSION_INIT_ALPHA}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_use_heterogeneous_kv=${DFLARE_USE_HETEROGENEOUS_KV}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_use_fusion_softmax=${DFLARE_USE_FUSION_SOFTMAX}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_schedule=${DFLARE_GAMMA_SCHEDULE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_loss_decay_gamma=${DFLARE_LOSS_DECAY_GAMMA}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_start=${DFLARE_GAMMA_START}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_max=${DFLARE_GAMMA_MAX}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_steps_per_epoch=${DFLARE_GAMMA_STEPS_PER_EPOCH}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_epoch_increment=${DFLARE_GAMMA_EPOCH_INCREMENT}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_total_steps=${DFLARE_GAMMA_TOTAL_STEPS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_max_window=${DFLARE_MAX_WINDOW}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_loss_mode=${DFLARE_LOSS_MODE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_ce_chunk_size=${DFLARE_CE_CHUNK_SIZE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_activation_checkpointing=${DFLARE_ACTIVATION_CHECKPOINTING}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_npu_fusion_attention=${DFLARE_NPU_FUSION_ATTENTION}" \
    "actor_rollout_ref.rollout.drafter.training.max_steps=${MAX_STEPS}" \
    "actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${BATCH_SIZE_PER_GPU}" \
    actor_rollout_ref.rollout.drafter.training.optimizer=adamw \
    "actor_rollout_ref.rollout.drafter.training.lr=${LEARNING_RATE}" \
    "actor_rollout_ref.rollout.drafter.training.lr_warmup_steps=${LR_WARMUP_STEPS}" \
    "actor_rollout_ref.rollout.drafter.training.lr_scheduler_type=${LR_SCHEDULER_TYPE}" \
    "actor_rollout_ref.rollout.drafter.training.lr_decay_steps=${LR_DECAY_STEPS}" \
    "actor_rollout_ref.rollout.drafter.training.min_lr_ratio=${MIN_LR_RATIO}" \
    "actor_rollout_ref.rollout.drafter.training.save_interval_steps=${SAVE_INTERVAL_STEPS}" \
    actor_rollout_ref.rollout.drafter.training.save_final_checkpoint=true \
    "speco.standalone_tq_producer.vllm_aux_hidden_state_layer_ids=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS}" \
    "speco.standalone_tq_producer.on_missing_response=${ON_MISSING_RESPONSE}" \
    "speco.standalone_tq_producer.max_pending_samples=${SCHEDULER_MAX_PENDING}" \
    "speco.standalone_tq_producer.max_inflight_requests=${VLLM_MAX_INFLIGHT_REQUESTS:-32}" \
    "speco.standalone_tq_producer.per_endpoint_concurrency=${VLLM_PER_ENDPOINT_CONCURRENCY:-16}" \
    "speco.standalone_tq_producer.max_sequence_length=${PRODUCER_MAX_SEQUENCE_LENGTH}" \
    "speco.standalone_tq_producer.max_feature_length=${PRODUCER_MAX_FEATURE_LENGTH}" \
    "speco.standalone_tq_producer.generation_max_tokens=${PRODUCER_GENERATION_MAX_TOKENS}" \
    "speco.standalone_tq_producer.shuffle=${PRODUCER_SHUFFLE}" \
    "speco.standalone_tq_producer.shuffle_seed=${PRODUCER_SHUFFLE_SEED:-42}" \
    trainer.device=npu \
    trainer.project_name=verl_dflare_drafter \
    trainer.experiment_name=qwen3_4b_dflare_streaming_frozen_target_npu_4card \
    'trainer.logger=["console"]' \
    "$@"

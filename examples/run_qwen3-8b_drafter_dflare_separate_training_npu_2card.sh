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

# Ascend 910B 2-card (64 GB HBM each) two-stage / standalone training example
# for a Qwen3-8B DFlare drafter (7 draft layers over 9 target layers, B=16).
#
# Tuned for 910B 2-card memory envelope:
#   - ASCEND_RT_VISIBLE_DEVICES=0,1 (2 NPU ranks)
#   - dflare_activation_checkpointing=true (bounds 7-layer dense SDPA activations)
#   - dflare_ce_chunk_size=1024 (avoids [active, 151936] fp32 logits OOM spike)
#   - dflare_num_anchors=128 & packing.enable=true
#   - ARM libjemalloc purge for 9-layer hidden-state host memory hygiene
#
# Stage 1 (external vLLM 0.26.0 + vllm_ascend 0.26.0rc2 raw hidden extraction):
#   VLLM_AUX_HIDDEN_STATE_LAYER_IDS='[2,6,10,14,18,22,26,30,34]'
#   -> maps to 0-based decoder target_layer_ids [1,5,9,13,17,21,25,29,33].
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
repo_root=$(cd -- "${script_dir}/.." && pwd)
cd "${repo_root}"

DATA_SOURCE=${DATA_SOURCE:-saved_hidden} # saved_hidden | online
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3-8B}
TRAIN_FILE=${TRAIN_FILE:-/path/to/dflare_raw_hidden_dir}
DRAFTER_PATH=${DRAFTER_PATH:-}
DRAFT_CKPTS_DIR=${DRAFT_CKPTS_DIR:-/path/to/dflare_draft_checkpoints_npu}
PYTHON_BIN=${PYTHON_BIN:-python3}
DEVICE_ENV=${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}
TRAIN_DEVICES=${TRAIN_DEVICES:-0,1}
TRAIN_NPUS=${TRAIN_NPUS:-2}
SPECO_VLLM_ENDPOINTS=${SPECO_VLLM_ENDPOINTS:-'[http://127.0.0.1:8000/v1]'}
VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS:-'[2,6,10,14,18,22,26,30,34]'}

DFLARE_BLOCK_SIZE=${DFLARE_BLOCK_SIZE:-16}
DFLARE_NUM_ANCHORS=${DFLARE_NUM_ANCHORS:-128}
DFLARE_NUM_HIDDEN_LAYERS=${DFLARE_NUM_HIDDEN_LAYERS:-7}
DFLARE_NUM_TARGET_LAYERS=${DFLARE_NUM_TARGET_LAYERS:-9}
DFLARE_GAMMA_SCHEDULE=${DFLARE_GAMMA_SCHEDULE:-fixed} # fixed | linear | epoch_step
DFLARE_LOSS_DECAY_GAMMA=${DFLARE_LOSS_DECAY_GAMMA:-7.0}
DFLARE_MAX_WINDOW=${DFLARE_MAX_WINDOW:-1024} # 0 keeps all feature rows (paper-faithful full sequence)
DFLARE_ACTIVATION_CHECKPOINTING=${DFLARE_ACTIVATION_CHECKPOINTING:-true}
DFLARE_CE_CHUNK_SIZE=${DFLARE_CE_CHUNK_SIZE:-1024}
DFLARE_NPU_FUSION_ATTENTION=${DFLARE_NPU_FUSION_ATTENTION:-false}
TRAINING_STRATEGY=${TRAINING_STRATEGY:-ddp} # ddp | fsdp2

PRODUCER_MAX_SEQUENCE_LENGTH=${PRODUCER_MAX_SEQUENCE_LENGTH:-4096}
PRODUCER_MAX_FEATURE_LENGTH=${PRODUCER_MAX_FEATURE_LENGTH:-0}
PRODUCER_GENERATION_MAX_TOKENS=${PRODUCER_GENERATION_MAX_TOKENS:-4096}
MAX_STEPS=${MAX_STEPS:-10000}
BATCH_SIZE_PER_GPU=${BATCH_SIZE_PER_GPU:-2}
LEARNING_RATE=${LEARNING_RATE:-6e-4}
SAVE_INTERVAL_STEPS=${SAVE_INTERVAL_STEPS:-2000}
SCHEDULER_MAX_PENDING=${PRODUCER_MAX_PENDING_SAMPLES:-512}
CONSUMER_BATCH_WORKERS=${CONSUMER_BATCH_WORKERS:-4}
if [[ -z "${PRODUCER_SHUFFLE:-}" ]]; then
    case "${TRAIN_FILE,,}" in
        *.parquet|*.pq) PRODUCER_SHUFFLE=false ;;
        *) PRODUCER_SHUFFLE=true ;;
    esac
fi

export "${DEVICE_ENV}=${TRAIN_DEVICES}" SPECO_VLLM_ENDPOINTS
source_overrides=()
if [[ "${DATA_SOURCE}" == "online" ]]; then
    "${PYTHON_BIN}" tools/wait_for_vllm_endpoints.py \
        --endpoints "${SPECO_VLLM_ENDPOINTS}" \
        --timeout-seconds "${VLLM_READY_TIMEOUT_SECONDS:-120}"
    source_overrides+=(
        "speco.standalone_tq_producer.vllm_aux_hidden_state_layer_ids=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS}"
    )
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m verl_speco.standalone_tq_training_launcher \
    speco.draft_training.runtime_backend=ray \
    speco.draft_training.standalone=True \
    speco.draft_training.nnodes=1 \
    "speco.draft_training.num_gpus_per_node=${TRAIN_NPUS}" \
    "speco.draft_training.data_source=${DATA_SOURCE}" \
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
    actor_rollout_ref.rollout.drafter.training.use_logits=False \
    actor_rollout_ref.rollout.drafter.training.packing.enable=true \
    "actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_batch_workers=${CONSUMER_BATCH_WORKERS}" \
    "actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_prefetch_batches=${CONSUMER_PREFETCH_BATCHES:-4}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_block_size=${DFLARE_BLOCK_SIZE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_anchors=${DFLARE_NUM_ANCHORS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_hidden_layers=${DFLARE_NUM_HIDDEN_LAYERS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_target_layers=${DFLARE_NUM_TARGET_LAYERS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_schedule=${DFLARE_GAMMA_SCHEDULE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_loss_decay_gamma=${DFLARE_LOSS_DECAY_GAMMA}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_max_window=${DFLARE_MAX_WINDOW}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_activation_checkpointing=${DFLARE_ACTIVATION_CHECKPOINTING}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_ce_chunk_size=${DFLARE_CE_CHUNK_SIZE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_npu_fusion_attention=${DFLARE_NPU_FUSION_ATTENTION}" \
    "actor_rollout_ref.rollout.drafter.training.max_steps=${MAX_STEPS}" \
    "actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${BATCH_SIZE_PER_GPU}" \
    "actor_rollout_ref.rollout.drafter.training.lr=${LEARNING_RATE}" \
    "actor_rollout_ref.rollout.drafter.training.lr_warmup_steps=${LR_WARMUP_STEPS:-100}" \
    "actor_rollout_ref.rollout.drafter.training.lr_scheduler_type=${LR_SCHEDULER_TYPE:-global_cosine}" \
    "actor_rollout_ref.rollout.drafter.training.lr_decay_steps=${LR_DECAY_STEPS:-10000}" \
    "actor_rollout_ref.rollout.drafter.training.min_lr_ratio=${MIN_LR_RATIO:-0.1}" \
    "actor_rollout_ref.rollout.drafter.training.save_interval_steps=${SAVE_INTERVAL_STEPS}" \
    actor_rollout_ref.rollout.drafter.training.save_final_checkpoint=true \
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
    trainer.experiment_name=qwen3_8b_dflare_separate_training_npu_2card \
    'trainer.logger=["console"]' \
    "${source_overrides[@]}" \
    "$@"

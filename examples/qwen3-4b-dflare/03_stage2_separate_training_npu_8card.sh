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

# Ascend 910B 8-card (8 x 64 GB HBM) Stage 2 / standalone paper-faithful training
# script for a Qwen3-4B DFlare drafter (7 draft layers over 9 target layers, B=16).
#
# Matches AngelSlim/Qwen3-4b-dflare & DFlare paper (Sec. 4 & Appendix A.1) combined
# with verl-SpeCo DFlare adaptations:
#   - Target Qwen3-4B: 36 layers, hidden_size=2560, intermediate_size=9728, 32 heads
#   - 7 draft layers over 9 uniformly spaced target layers:
#       vLLM 1-based [2,6,10,14,18,22,26,30,34] -> 0-based [1,5,9,13,17,21,25,29,33]
#   - mask_token_id=151669, block_size=16, max_sequence_length=3072
#   - Full sequence (no window crop): dflare_max_window=0, preserve_prompt_hidden_states=true,
#     max_feature_length=0
#   - Exact full-vocabulary CE (dflare_loss_mode=full_vocab) with chunked CE
#     (dflare_ce_chunk_size=1024) + activation checkpointing for 64 GB 910B HBM safety
#   - Progressive position-weight decay schedule (Appendix A.1):
#       dflare_gamma_schedule=epoch_step (gamma: 4.5 -> 9.5, +1.0 per epoch over 6 epochs)
#       (also supports DFLARE_GAMMA_SCHEDULE=linear for Eq. 6 or fixed for constant 7.0)
#   - AdamW, lr=6e-4, cosine schedule with 4% warmup over 6 epochs
#   - Global batch size = TRAIN_NPUS(8) * BATCH_SIZE_PER_GPU:
#       BATCH_SIZE_PER_GPU=4 -> GBS=32 (paper 800K/ablation setting, safe 910B default)
#       BATCH_SIZE_PER_GPU=8 -> GBS=64 (paper 2.4M main setting)
#     Note: verl-SpeCo saved_hidden reference training requires gradient_accumulation_steps=1.
#
# Prerequisites:
#   Run Stage 1 first (examples/qwen3-4b-dflare/02_stage1_data_prep_npu_8card.sh) to
#   produce the standalone_raw_hidden directory, then point TRAIN_FILE to that directory.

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

# ---------- Paths & 8-card NPU resources ----------
DATA_SOURCE=${DATA_SOURCE:-saved_hidden} # saved_hidden (Stage 2) | online
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3-4B}
TRAIN_FILE=${TRAIN_FILE:-/path/to/qwen3_4b_dflare_raw_hidden_dir}
DRAFTER_PATH=${DRAFTER_PATH:-}
DRAFT_CKPTS_DIR=${DRAFT_CKPTS_DIR:-/path/to/qwen3_4b_dflare_draft_checkpoints_npu_8card}
PYTHON_BIN=${PYTHON_BIN:-python3}

DEVICE_ENV=${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}
TRAIN_DEVICES=${TRAIN_DEVICES:-0,1,2,3,4,5,6,7}
TRAIN_NPUS=${TRAIN_NPUS:-8}
TRAINING_STRATEGY=${TRAINING_STRATEGY:-ddp} # ddp | fsdp2

SPECO_VLLM_ENDPOINTS=${SPECO_VLLM_ENDPOINTS:-'[http://127.0.0.1:8000/v1]'}
VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS:-'[2,6,10,14,18,22,26,30,34]'}

# ---------- Paper-faithful Qwen3-4B DFlare architecture & loss ----------
DFLARE_BLOCK_SIZE=${DFLARE_BLOCK_SIZE:-16}
# Paper uses 512 anchors/seq with CUDA FlexAttention. Because Qwen3-4B still has 32
# attention heads, 256 anchors is the safe 910B 64 GB HBM default under dense SDPA
# (DFLARE_NPU_FUSION_ATTENTION=false) with BATCH_SIZE_PER_GPU=4 packed; set 512 when
# DFLARE_NPU_FUSION_ATTENTION=true is verified on your CANN version or BATCH_SIZE_PER_GPU=2.
DFLARE_NUM_ANCHORS=${DFLARE_NUM_ANCHORS:-256}
DFLARE_NUM_HIDDEN_LAYERS=${DFLARE_NUM_HIDDEN_LAYERS:-7}
DFLARE_NUM_TARGET_LAYERS=${DFLARE_NUM_TARGET_LAYERS:-9}
DFLARE_MASK_TOKEN_ID=${DFLARE_MASK_TOKEN_ID:-151669} # matches AngelSlim/Qwen3-4b-dflare
DFLARE_FUSION_INIT_MODE=${DFLARE_FUSION_INIT_MODE:-distance_prior}
DFLARE_FUSION_INIT_ALPHA=${DFLARE_FUSION_INIT_ALPHA:-2.0}
DFLARE_USE_HETEROGENEOUS_KV=${DFLARE_USE_HETEROGENEOUS_KV:-true}
DFLARE_USE_FUSION_SOFTMAX=${DFLARE_USE_FUSION_SOFTMAX:-true}

# Full-sequence & exact full-vocab CE with 910B 64 GB HBM guards.
DFLARE_MAX_WINDOW=${DFLARE_MAX_WINDOW:-0} # 0 disables trainer-side sequence cropping
DFLARE_LOSS_MODE=${DFLARE_LOSS_MODE:-full_vocab}
DFLARE_CE_CHUNK_SIZE=${DFLARE_CE_CHUNK_SIZE:-1024}
DFLARE_ACTIVATION_CHECKPOINTING=${DFLARE_ACTIVATION_CHECKPOINTING:-true}
DFLARE_NPU_FUSION_ATTENTION=${DFLARE_NPU_FUSION_ATTENTION:-false}
DFLARE_PACKING_ENABLE=${DFLARE_PACKING_ENABLE:-true}
# Bound packed sequence length to 3072 (exact multiple of block_size=16 and paper max_seq_len)
# for a strict Ascend 910B 64 GB HBM ceiling. Note: when BATCH_SIZE_PER_GPU > 1, samples beyond
# max_packed_len in a micro-batch are skipped by _pack(); set DFLARE_MAX_PACKED_LEN=0 (or
# >= BATCH_SIZE_PER_GPU * 3072) to disable dropping if HBM permits.
DFLARE_MAX_PACKED_LEN=${DFLARE_MAX_PACKED_LEN:-3072}

# Progressive position-weight decay (paper Appendix A.1: gamma0=4.5, +1.0/epoch -> 9.5).
DFLARE_GAMMA_SCHEDULE=${DFLARE_GAMMA_SCHEDULE:-epoch_step} # epoch_step | linear | fixed
DFLARE_LOSS_DECAY_GAMMA=${DFLARE_LOSS_DECAY_GAMMA:-7.0}
DFLARE_GAMMA_START=${DFLARE_GAMMA_START:-4.5}
DFLARE_GAMMA_MAX=${DFLARE_GAMMA_MAX:-9.5}
DFLARE_GAMMA_EPOCH_INCREMENT=${DFLARE_GAMMA_EPOCH_INCREMENT:-1.0}

# ---------- Paper training schedule (auto-derived from dataset size & 6 epochs) ----------
PRODUCER_MAX_SEQUENCE_LENGTH=${PRODUCER_MAX_SEQUENCE_LENGTH:-3072}
PRODUCER_MAX_FEATURE_LENGTH=${PRODUCER_MAX_FEATURE_LENGTH:-0}
PRODUCER_GENERATION_MAX_TOKENS=${PRODUCER_GENERATION_MAX_TOKENS:-2560}
BATCH_SIZE_PER_GPU=${BATCH_SIZE_PER_GPU:-4} # 4 -> GBS=32 (800K/ablation); 8 -> GBS=64 (2.4M)
EPOCHS=${EPOCHS:-6}
LEARNING_RATE=${LEARNING_RATE:-6e-4}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-global_cosine}
WARMUP_RATIO=${WARMUP_RATIO:-0.04}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.0}

# Auto-detect sample count from saved_hidden manifest.jsonl or JSONL input when NUM_SAMPLES is unset.
if [[ -z "${NUM_SAMPLES:-}" ]]; then
    if [[ "${DATA_SOURCE}" == "saved_hidden" && -f "${TRAIN_FILE}/manifest.jsonl" ]]; then
        NUM_SAMPLES=$(wc -l < "${TRAIN_FILE}/manifest.jsonl" | tr -d '[:space:]')
    elif [[ -f "${TRAIN_FILE}" && "${TRAIN_FILE,,}" == *.jsonl ]]; then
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

SCHEDULER_MAX_PENDING=${PRODUCER_MAX_PENDING_SAMPLES:-1024}
CONSUMER_BATCH_WORKERS=${CONSUMER_BATCH_WORKERS:-8}
CONSUMER_PREFETCH_BATCHES=${CONSUMER_PREFETCH_BATCHES:-4}
if [[ -z "${PRODUCER_SHUFFLE:-}" ]]; then
    case "${TRAIN_FILE,,}" in
        *.parquet|*.pq) PRODUCER_SHUFFLE=false ;;
        *) PRODUCER_SHUFFLE=true ;;
    esac
fi

echo "[Qwen3-4B DFlare Stage 2 NPU 8-card] samples=${NUM_SAMPLES} gbs=${GLOBAL_BATCH_SIZE} " \
     "epochs=${EPOCHS} steps_per_epoch=${STEPS_PER_EPOCH} max_steps=${MAX_STEPS} " \
     "warmup=${LR_WARMUP_STEPS} gamma_schedule=${DFLARE_GAMMA_SCHEDULE}"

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
    "speco.standalone_tq_producer.max_pending_samples=${SCHEDULER_MAX_PENDING}" \
    "speco.standalone_tq_producer.max_inflight_requests=${VLLM_MAX_INFLIGHT_REQUESTS:-64}" \
    "speco.standalone_tq_producer.per_endpoint_concurrency=${VLLM_PER_ENDPOINT_CONCURRENCY:-16}" \
    "speco.standalone_tq_producer.max_sequence_length=${PRODUCER_MAX_SEQUENCE_LENGTH}" \
    "speco.standalone_tq_producer.max_feature_length=${PRODUCER_MAX_FEATURE_LENGTH}" \
    "speco.standalone_tq_producer.generation_max_tokens=${PRODUCER_GENERATION_MAX_TOKENS}" \
    "speco.standalone_tq_producer.shuffle=${PRODUCER_SHUFFLE}" \
    "speco.standalone_tq_producer.shuffle_seed=${PRODUCER_SHUFFLE_SEED:-42}" \
    trainer.device=npu \
    trainer.project_name=verl_dflare_drafter \
    trainer.experiment_name=qwen3_4b_dflare_separate_training_npu_8card \
    'trainer.logger=["console"]' \
    "${source_overrides[@]}" \
    "$@"

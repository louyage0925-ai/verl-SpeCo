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
set -x

# Ascend 910B 8-card (8 x 64 GB HBM) paper-faithful online GRPO co-training script
# for a Qwen3-4B DFlare drafter against:
#   - verl-SpeCo v0.2.1 + DFlare adaptation (full-sequence collection + sp=1 sparse capture)
#   - vllm 0.26.0 + vllm-0.26.0-dflare.patch (or import-only fallback)
#   - vllm_ascend 0.26.0rc2.dev45+g57179dd3e + vllm-ascend-0.26.0rc2-dflare.patch
#
# Supports both MRV1 (AscendDflashProposer, VLLM_USE_V2_MODEL_RUNNER=0, default)
# and MRV2 (AscendDFlashSpeculator, VLLM_USE_V2_MODEL_RUNNER=1).
#
# Key Qwen3-4B paper-faithful & 910B 8-card adaptations:
#   1) Parallel layout tailored for Qwen3-4B (hidden_size=2560, ~8 GB bf16 weights):
#      - 8x 910B (0..7), gen_tp=1 (8 independent vLLM rollout replicas, zero TP AllReduce
#        during speculative decoding; override GEN_TP=2 if preferred)
#      - train_sp=2 (Ulysses SP=2 for 4096-token responses; TRAIN_SP=1 also stays sparse
#        automatically via OLD_LOGPROB_SPARSE_CAPTURE_KEY)
#   2) Paper-faithful full-sequence mode ON by default (DFLARE_FULL_SEQUENCE=1):
#      - hidden_state_window_mode=full (variable-length full prompt+response capture)
#      - dflare_max_window=0 (no 512-token trainer-side cropping)
#      - max_collect_tokens_per_step_per_replica=0 (no per-replica token truncation)
#      - uniform random anchor sampling over the full response (block_size=16, mask_token_id=151669)
#      - exact full-vocab CE (dflare_loss_mode=full_vocab) with chunked CE
#        (dflare_ce_chunk_size=1024) + activation checkpointing for 64 GB HBM safety
#      - rollout.temperature=0.6 (matches DFlare paper target sampling temperature)
#      - spec_verify_tokens=15 (= dflare_block_size - 1)
#   3) Gamma schedule in online co-training:
#      - Warm-starting from Stage 2 / AngelSlim/Qwen3-4b-dflare: DFLARE_GAMMA_SCHEDULE=fixed (7.0).
#      - Progressive paper Eq. 6 ramp: set DFLARE_GAMMA_SCHEDULE=linear (4.5 -> 9.5).
#   4) Mandatory 910B runtime guards:
#      - additional_config.weight_nz_mode=0 (required for in-place SHM kv_proj_target sync)
#      - compilation_config.cudagraph_mode=FULL_DECODE_ONLY (ACLGraph capture/replay)
#      - ARM libjemalloc purge + actor/ref/drafter offload + park_hccl_after_drafter_training

export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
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

project_name=${PROJECT_NAME:-verl_grpo_example_dflare_drafter}
exp_name=${EXP_NAME:-qwen3_4b_dflare_drafter_vllm_npu_8card_paper}

# ---------- 8-card 910B topology for Qwen3-4B ----------
gen_tp=${GEN_TP:-1} # 8 parallel rollout replicas (no TP comm overhead on Qwen3-4B)
train_sp=${TRAIN_SP:-2}
ppo_npus_per_node=${SPECO_ACCELERATOR_COUNT:-8}
ray_num_cpus=${SPECO_RAY_NUM_CPUS:-64}
ray_worker_soft_limit=${SPECO_RAY_WORKER_SOFT_LIMIT:-8}

# ---------- Model & RL dataset paths ----------
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3-4B}
CKPTS_DIR=${CKPTS_DIR:-/path/to/qwen3_4b_dflare_online_rl_checkpoints_npu_8card}
# Online GRPO training requires RL parquet datasets (with prompt, data_source, reward_model, etc.).
TRAIN_FILE=${TRAIN_FILE:-/path/to/rl_train.parquet}
TEST_FILE=${TEST_FILE:-/path/to/rl_val.parquet}
# Point to Stage-2 Qwen3-4B DFlare checkpoint (or AngelSlim/Qwen3-4b-dflare).
DRAFTER_PATH=${DRAFTER_PATH:-/path/to/qwen3_4b_dflare_stage2_checkpoint}

# ---------- Paper-faithful full-sequence collection & loss ----------
# Default DFLARE_FULL_SEQUENCE=1 enables full prompt+response capture and uniform random
# anchor sampling across the full response (paper mode). Set =0 for legacy 512-token window.
DFLARE_FULL_SEQUENCE=${DFLARE_FULL_SEQUENCE:-1}
DFLARE_NPU_FUSION_ATTENTION=${DFLARE_NPU_FUSION_ATTENTION:-false}
DFLARE_MASK_TOKEN_ID=${DFLARE_MASK_TOKEN_ID:-151669} # matches AngelSlim/Qwen3-4b-dflare
if [[ "${DFLARE_FULL_SEQUENCE}" == "1" ]]; then
    HIDDEN_STATE_WINDOW_MODE=${HIDDEN_STATE_WINDOW_MODE:-full}
    DFLARE_MAX_WINDOW=${DFLARE_MAX_WINDOW:-0}
    # 128 anchors/packed-row is safe under dense SDPA on 64 GB HBM; raise to 256/512 when
    # DFLARE_NPU_FUSION_ATTENTION=true is verified on your CANN version.
    DFLARE_NUM_ANCHORS=${DFLARE_NUM_ANCHORS:-128}
    DFLARE_LOSS_MODE=${DFLARE_LOSS_MODE:-full_vocab}
    DFLARE_CE_CHUNK_SIZE=${DFLARE_CE_CHUNK_SIZE:-1024}
    DRAFTER_BATCH_SIZE_PER_GPU=${DRAFTER_BATCH_SIZE_PER_GPU:-1}
    MAX_COLLECT_TOKENS_PER_STEP_PER_REPLICA=${MAX_COLLECT_TOKENS_PER_STEP_PER_REPLICA:-0}
    DFLARE_PACKING_ENABLE=${DFLARE_PACKING_ENABLE:-true}
    # Paper max_sequence_length=3072 (exact multiple of block_size=16): bounds both
    # per-sample full-sequence capture and packed row length inside 910B 64 GB HBM.
    HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE=${HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE:-3072}
    DFLARE_MAX_PACKED_LEN=${DFLARE_MAX_PACKED_LEN:-3072}
else
    HIDDEN_STATE_WINDOW_MODE=${HIDDEN_STATE_WINDOW_MODE:-front}
    DFLARE_MAX_WINDOW=${DFLARE_MAX_WINDOW:-512}
    DFLARE_NUM_ANCHORS=${DFLARE_NUM_ANCHORS:-64}
    DFLARE_LOSS_MODE=${DFLARE_LOSS_MODE:-restricted_ce}
    DFLARE_CE_CHUNK_SIZE=${DFLARE_CE_CHUNK_SIZE:-0}
    DRAFTER_BATCH_SIZE_PER_GPU=${DRAFTER_BATCH_SIZE_PER_GPU:-4}
    MAX_COLLECT_TOKENS_PER_STEP_PER_REPLICA=${MAX_COLLECT_TOKENS_PER_STEP_PER_REPLICA:-16384}
    DFLARE_PACKING_ENABLE=${DFLARE_PACKING_ENABLE:-false}
    HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE=${HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE:-null}
    DFLARE_MAX_PACKED_LEN=${DFLARE_MAX_PACKED_LEN:-0}
fi
HIDDEN_STATE_WINDOW_TOKENS_PER_SAMPLE=${HIDDEN_STATE_WINDOW_TOKENS_PER_SAMPLE:-512}
HIDDEN_STATE_MIN_RESPONSE_TOKENS=${HIDDEN_STATE_MIN_RESPONSE_TOKENS:-null}

# ---------- Online RL & Drafter optimization schedule ----------
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-200}
COLLECT_INTERVAL_STEPS=${COLLECT_INTERVAL_STEPS:-5}
TRAINING_INTERVAL_STEPS=${TRAINING_INTERVAL_STEPS:-5}
DRAFTER_TRAIN_STEPS_PER_CYCLE=${DRAFTER_TRAIN_STEPS_PER_CYCLE:-10}
DRAFTER_LR=${DRAFTER_LR:-1e-4}
# fixed (7.0) for warm-started Stage-2 drafter; set linear (4.5 -> 9.5) for paper Eq. 6 ramp.
DFLARE_GAMMA_SCHEDULE=${DFLARE_GAMMA_SCHEDULE:-fixed} # fixed | linear | epoch_step
DFLARE_LOSS_DECAY_GAMMA=${DFLARE_LOSS_DECAY_GAMMA:-7.0}
DFLARE_GAMMA_START=${DFLARE_GAMMA_START:-4.5}
DFLARE_GAMMA_MAX=${DFLARE_GAMMA_MAX:-9.5}
DFLARE_GAMMA_TOTAL_STEPS=${DFLARE_GAMMA_TOTAL_STEPS:-$(( (TOTAL_TRAINING_STEPS / TRAINING_INTERVAL_STEPS) * DRAFTER_TRAIN_STEPS_PER_CYCLE ))}

ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.70}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}

PYTHONUNBUFFERED=1 python3 -m verl_speco.main \
    algorithm.adv_estimator=grpo \
    transfer_queue.enable=False \
    ray_kwargs.ray_init.num_cpus=${ray_num_cpus} \
    +ray_kwargs.ray_init._system_config.prestart_worker_first_driver=false \
    +ray_kwargs.ray_init._system_config.num_workers_soft_limit=${ray_worker_soft_limit} \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${TEST_FILE} \
    data.train_batch_size=64 \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=128 \
    data.truncation='error' \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.calculate_entropy=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${train_sp} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${train_sp} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 144, 160, 176, 192, 208, 224, 240, 256, 320, 384, 448, 512]" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=512 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.max_num_seqs=128 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH} \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DFLARE \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=True \
    actor_rollout_ref.rollout.drafter.training.old_logprob_hidden_capture_impl=forward_hook \
    actor_rollout_ref.rollout.drafter.training.dflare_block_size=16 \
    actor_rollout_ref.rollout.drafter.training.dflare_num_anchors=${DFLARE_NUM_ANCHORS} \
    actor_rollout_ref.rollout.drafter.training.dflare_num_hidden_layers=7 \
    actor_rollout_ref.rollout.drafter.training.dflare_num_target_layers=9 \
    actor_rollout_ref.rollout.drafter.training.dflare_mask_token_id=${DFLARE_MASK_TOKEN_ID} \
    actor_rollout_ref.rollout.drafter.training.dflare_max_window=${DFLARE_MAX_WINDOW} \
    actor_rollout_ref.rollout.drafter.training.dflare_loss_mode=${DFLARE_LOSS_MODE} \
    actor_rollout_ref.rollout.drafter.training.dflare_ce_chunk_size=${DFLARE_CE_CHUNK_SIZE} \
    actor_rollout_ref.rollout.drafter.training.dflare_gamma_schedule=${DFLARE_GAMMA_SCHEDULE} \
    actor_rollout_ref.rollout.drafter.training.dflare_loss_decay_gamma=${DFLARE_LOSS_DECAY_GAMMA} \
    actor_rollout_ref.rollout.drafter.training.dflare_gamma_start=${DFLARE_GAMMA_START} \
    actor_rollout_ref.rollout.drafter.training.dflare_gamma_max=${DFLARE_GAMMA_MAX} \
    actor_rollout_ref.rollout.drafter.training.dflare_gamma_total_steps=${DFLARE_GAMMA_TOTAL_STEPS} \
    actor_rollout_ref.rollout.drafter.training.dflare_activation_checkpointing=true \
    actor_rollout_ref.rollout.drafter.training.dflare_npu_fusion_attention=${DFLARE_NPU_FUSION_ATTENTION} \
    actor_rollout_ref.rollout.drafter.training.lr=${DRAFTER_LR} \
    actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${DRAFTER_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.drafter.training.packing.enable=${DFLARE_PACKING_ENABLE} \
    actor_rollout_ref.rollout.drafter.training.packing.max_packed_len=${DFLARE_MAX_PACKED_LEN} \
    actor_rollout_ref.rollout.drafter.training.is_offload_param=True \
    actor_rollout_ref.rollout.drafter.training.is_offload_optimizer=True \
    actor_rollout_ref.rollout.drafter.training.park_hccl_after_drafter_training=True \
    actor_rollout_ref.rollout.drafter.rollout.spec_steps=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_topk=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=15 \
    actor_rollout_ref.rollout.drafter.training.step=${DRAFTER_TRAIN_STEPS_PER_CYCLE} \
    actor_rollout_ref.rollout.drafter.training.max_collect_samples_per_step_per_replica=16 \
    actor_rollout_ref.rollout.drafter.training.max_collect_tokens_per_step_per_replica=${MAX_COLLECT_TOKENS_PER_STEP_PER_REPLICA} \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_mode=${HIDDEN_STATE_WINDOW_MODE} \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=${HIDDEN_STATE_WINDOW_TOKENS_PER_SAMPLE} \
    actor_rollout_ref.rollout.drafter.training.hidden_state_min_response_tokens=${HIDDEN_STATE_MIN_RESPONSE_TOKENS} \
    actor_rollout_ref.rollout.drafter.training.hidden_state_max_tokens_per_sample=${HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE} \
    actor_rollout_ref.rollout.drafter.training.collect_interval_steps=${COLLECT_INTERVAL_STEPS} \
    actor_rollout_ref.rollout.drafter.training.training_interval_steps=${TRAINING_INTERVAL_STEPS} \
    actor_rollout_ref.rollout.drafter.training.publish_async=False \
    actor_rollout_ref.rollout.drafter.training.publish_dtype=bf16 \
    actor_rollout_ref.rollout.drafter.training.publish_trainable_only_export=True \
    actor_rollout_ref.rollout.drafter.training.draft_update_weights_bucket_megabytes=512 \
    actor_rollout_ref.rollout.drafter.training.draft_update_pause_generation=True \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_before=False \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_after=True \
    actor_rollout_ref.rollout.load_format="auto" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    algorithm.use_kl_in_reward=False \
    trainer.device=npu \
    trainer.val_before_train=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${exp_name} \
    trainer.n_gpus_per_node=${ppo_npus_per_node} \
    trainer.nnodes=1 \
    trainer.default_local_dir=${CKPTS_DIR} \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=6 "$@"

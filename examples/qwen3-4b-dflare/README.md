# Qwen3-4B DFlare 昇腾 910B（4 卡 / 8 卡）训练套件

本目录提供 **Qwen3-4B + DFlare** 在 **Ascend 910B（4 卡 / 8 卡 × 64 GB HBM）** 上按论文方法模式运行的全流程脚本，涵盖：离线 HuggingFace 数据集按比例抽样、二阶段训练（Stage 1 回复重生成与 9 层隐状态提取 + Stage 2 独立 Drafter 训练）、在线 GRPO 协同训练，以及单机 4 卡流式冻结 Target 仅训练草稿模型。

---

## 目录结构

```text
examples/qwen3-4b-dflare/
├── README.md                                        # 本使用说明
├── 01_sample_offline_dataset.py                     # 离线 HF 数据集流式按比例抽样（仅传采样数即可）
├── 02_stage1_data_prep_npu_4card.sh                 # 910B 4卡 Stage 1：4路 TP=1 回复重生成(T=0.6) + 9层隐状态提取
├── 02_stage1_data_prep_npu_8card.sh                 # 910B 8卡 Stage 1：8路 TP=1 回复重生成(T=0.6) + 9层隐状态提取
├── 03_stage2_separate_training_npu_4card.sh         # 910B 4卡 Stage 2：消费离线隐状态，4卡仅训练草稿模型
├── 03_stage2_separate_training_npu_8card.sh         # 910B 8卡 Stage 2：消费离线隐状态，8卡仅训练草稿模型
├── 04_online_rl_cotrain_npu_4card.sh                # 910B 4卡 在线 GRPO 协同训练（全序列 + 3072 上限）
├── 04_online_rl_cotrain_npu_8card.sh                # 910B 8卡 在线 GRPO 协同训练（全序列 + 3072 上限）
└── 05_streaming_online_drafter_only_npu_4card.sh    # 910B 4卡 单机流式：2卡冻结 Target vLLM + 2卡仅训练草稿（免落盘）
```

端到端数据流：

```text
离线 HF 数据集目录 (Nemotron-v2 / Step-3.5-Flash-SFT / CodeAlpaca ...)
   │
   ▼  [01_sample_offline_dataset.py]  仅输入总采样数，按论文预设比例流式抽样
sampled_prompts.jsonl (prompt_only)
   │
   ▼  [02_stage1_data_prep_npu_8card.sh]  Stage 1a (T=0.6 重生成) → Stage 1b (9层隐状态提取)
raw_hidden_dir/ (standalone_raw_hidden: manifest.jsonl + *.safetensors)
   │
   ▼  [03_stage2_separate_training_npu_8card.sh]  Stage 2 (6 epochs, epoch_step γ: 4.5→9.5, full_vocab)
dflare_stage2_ckpt/ (vLLM 兼容 DFlare 7层 Drafter 权重)
   │
   ▼  [04_online_rl_cotrain_npu_8card.sh]  在线 GRPO 协同训练 (full 序列采集 + 3072 长度/packing 上限 + SHM 热更新)
dflare_online_rl_ckpt/
```

---

## 前置环境与架构契约

1. **运行环境与补丁**（详见 `patches/dflare/README.md`）：
   - `verl-SpeCo`：分支 `feat/dflare-v0.2.1`（或对 `v0.2.1` 应用 `patches/dflare/verl-speco-0.2.1-dflare.patch`）
   - `vllm`：`0.26.0`（推荐应用 `patches/dflare/vllm-0.26.0-dflare.patch`；在 `verl-SpeCo` 内未打补丁也会自动回退到 import-only 注册）
   - `vllm-ascend`：`0.26.0rc2.dev45+g57179dd3e`（需应用 `patches/dflare/vllm-ascend-0.26.0rc2-dflare.patch`）
2. **Qwen3-4B DFlare 模型契约**（对齐 `Qwen/Qwen3-4B` 与官方 `AngelSlim/Qwen3-4b-dflare`）：
   - 目标模型：`num_hidden_layers=36`、`hidden_size=2560`、`intermediate_size=9728`、`num_attention_heads=32`
   - Draft 模型：`dflare_num_hidden_layers=7`、`dflare_num_target_layers=9`、`dflare_block_size=16`、`dflare_mask_token_id=151669`
   - 目标层映射：vLLM 1-based 输出层 `[2,6,10,14,18,22,26,30,34]` ↔ 0-based `target_layer_ids=[1,5,9,13,17,21,25,29,33]`
   - 推理验证长度：`spec_steps=1`、`spec_topk=1`、`spec_verify_tokens=15`（$= \text{block\_size} - 1$）

---

## Step 1：离线数据集按比例抽样

脚本：`examples/qwen3-4b-dflare/01_sample_offline_dataset.py`

### 1.1 离线数据目录组织

将从 HuggingFace 离线下载的数据集放在同一根目录（例如 `/data/hf`），脚本会自动识别 `huggingface-cli download` / `snapshot_download`（`.parquet`/`.jsonl`/`.json`/`.arrow`）以及 `datasets.save_to_disk` 目录：

```text
/data/hf/
├── Nemotron-Post-Training-Dataset-v2/   # 或 nvidia/Nemotron-Post-Training-Dataset-v2/
├── Step-3.5-Flash-SFT/                  # 或 stepfun-ai/Step-3.5-Flash-SFT/
├── CodeAlpaca_20K/                      # 或 CodeAlpaca-20k/ / HuggingFaceH4/CodeAlpaca_20K/
├── ultrachat_200k/                      # 可选（dflare_ablation 预设）
└── ShareGPT/                            # 可选（dflare_ablation 预设）
```

### 1.2 内置论文预设比例（`--preset`）

| 预设名 | 数据集组成与比例 | 说明 |
| :--- | :--- | :--- |
| `dflare_2.4m`（默认） | `Nemotron-Post-Training-Dataset-v2` **45%** + `Step-3.5-Flash-SFT` **45%** + `CodeAlpaca` **10%** | DFlare 论文 2.4M 主语料配方 |
| `dflare_800k` | `Nemotron chat` **30%** + `Nemotron code` **30%** + `Nemotron math` **30%** + `CodeAlpaca` **10%** | DFlare / DFlash 800K 基线配方 |
| `dflare_ablation` | `UltraChat` **50%** + `ShareGPT` **50%** | 论文消融配方 |

> **自动缺口重分配**：当小数据集（如 `CodeAlpaca_20K` 仅 2 万条）可用条数低于名义配额时，脚本会自动将缺口按剩余数据集的权重比例补齐，确保最终严格产出你指定的总条数（如不需要可加 `--no-redistribute-shortfall`）。

### 1.3 运行示例

```bash
# 最简用法：配置一次根目录环境变量后，仅传入总采样数即可
export DFLARE_HF_DATA_ROOT=/data/hf
python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py 100000

# 指定输出路径、切换预设并开启去重与 Qwen3-4B token 长度过滤
python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py 100000 \
  --preset dflare_2.4m \
  --data-root /data/hf \
  --deduplicate \
  --tokenizer-path /models/Qwen3-4B \
  --max-prompt-tokens 512 \
  -o /data/qwen3_4b_dflare_100k_prompts.jsonl

# 自定义路径与比例（@比例 写法）
python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py -n 100000 \
  --source nemotron_v2=/data/hf/Nemotron-Post-Training-Dataset-v2@0.45 \
  --source step35_sft=/data/hf/Step-3.5-Flash-SFT@0.45 \
  --source codealpaca=/data/hf/CodeAlpaca_20K@0.10 \
  -o /data/qwen3_4b_dflare_100k_prompts.jsonl
```

- 默认 `--mode prompt_only`：去掉原始末尾 assistant 回复，供 Stage 1a 由 Qwen3-4B 在 `temperature=0.6` 下重生成对齐目标分布的回复。
- 若想直接使用原数据集回复跳过 Stage 1a，加 `--mode keep_response`。

---

## Step 2：二阶段训练 — Stage 1 离线数据制备（910B 4卡 / 8卡）

脚本：`02_stage1_data_prep_npu_4card.sh`（4 卡 `0..3`）/ `02_stage1_data_prep_npu_8card.sh`（8 卡 `0..7`）

- 自动按 `TP=1` 拉起 **4 路或 8 路 Qwen3-4B vLLM-Ascend 服务**，依次执行：
  1. `STAGE=responses`（Stage 1a）：按论文 `TEMPERATURE=0.6`、`PRODUCER_MAX_SEQUENCE_LENGTH=3072` 生成目标模型回复 JSONL。
  2. `STAGE=hidden`（Stage 1b）：开启 `method=extract_hidden_states` 提取 `[2,6,10,14,18,22,26,30,34]` 9 层原始隐状态，默认 `INCLUDE_FINAL_HIDDEN=false`（纯 CE 论文目标不需第 36 层，节省约 10% 磁盘与 I/O），产出 `standalone_raw_hidden` 目录。

```bash
# 4 卡运行示例（8 卡替换为 02_stage1_data_prep_npu_8card.sh）
MODEL_PATH=/models/Qwen3-4B \
PROMPT_INPUT=/data/qwen3_4b_dflare_100k_prompts.jsonl \
RESPONSE_OUTPUT=/data/qwen3_4b_dflare_100k_responses.jsonl \
HIDDEN_OUTPUT_DIR=/data/qwen3_4b_dflare_100k_raw_hidden \
STAGE=all \
bash examples/qwen3-4b-dflare/02_stage1_data_prep_npu_4card.sh
```

> 若 Step 1 采用了 `--mode keep_response`，可直接设置 `STAGE=hidden` 跳过 Stage 1a，把抽样文件填到 `RESPONSE_OUTPUT`。

---

## Step 3：二阶段训练 — Stage 2 独立 DFlare 训练（910B 4卡 / 8卡，论文模式）

脚本：`03_stage2_separate_training_npu_4card.sh`（4 卡）/ `03_stage2_separate_training_npu_8card.sh`（8 卡）

核心配置与论文对齐：
- **输入**：`DATA_SOURCE=saved_hidden`，`TRAIN_FILE` 指向 Stage 1b 生成的目录（不是 `manifest.jsonl` 文件）。
- **全序列与 packing 上限**：`PRODUCER_MAX_SEQUENCE_LENGTH=3072`、`PRODUCER_MAX_FEATURE_LENGTH=0`、`dflare_max_window=0`、`preserve_prompt_hidden_states=true`、`packing.enable=true`、`DFLARE_MAX_PACKED_LEN=3072`。
- **精确全词表 CE + 64 GB 显存护栏**：`dflare_loss_mode=full_vocab` + `dflare_ce_chunk_size=1024` + `dflare_activation_checkpointing=true`。
- **渐进式位置衰减（论文 Appendix A.1）**：`dflare_gamma_schedule=epoch_step`（$\gamma_0=4.5$，每 epoch $+1.0$ 至 $9.5$）；支持切为 `linear`（Eq. 6）或 `fixed`（常数 `7.0`）。
- **优化器与调度**：AdamW，`lr=6e-4`，`global_cosine`，`warmup_ratio=0.04`，`min_lr_ratio=0.0`，`epochs=6`，步数自动按 `manifest.jsonl` 行数与全局 batch 计算。

```bash
# 4 卡运行示例（4x4=GBS 16；设 BATCH_SIZE_PER_GPU=8 可达 GBS 32）
DATA_SOURCE=saved_hidden \
MODEL_PATH=/models/Qwen3-4B \
TRAIN_FILE=/data/qwen3_4b_dflare_100k_raw_hidden \
DRAFT_CKPTS_DIR=/checkpoints/qwen3_4b_dflare_stage2_npu_4card \
BATCH_SIZE_PER_GPU=4 \
DFLARE_MAX_PACKED_LEN=3072 \
bash examples/qwen3-4b-dflare/03_stage2_separate_training_npu_4card.sh
```

> **单机 4 卡免落盘流式模式（冻结 Target 仅训练草稿）**：
> 若不想落盘 Stage 1 隐状态，可直接运行 `05_streaming_online_drafter_only_npu_4card.sh`（默认卡 `0,1` 跑 2 路冻结 Qwen3-4B vLLM 提取隐状态，卡 `2,3` 跑 2 卡 DDP 训练草稿模型）：
> ```bash
> MODEL_PATH=/models/Qwen3-4B \
> TRAIN_FILE=/data/qwen3_4b_dflare_100k_prompts.jsonl \
> ON_MISSING_RESPONSE=generate \
> DRAFT_CKPTS_DIR=/checkpoints/qwen3_4b_dflare_streaming_npu_4card \
> bash examples/qwen3-4b-dflare/05_streaming_online_drafter_only_npu_4card.sh
> ```

> **关于 Stage 2 的 `DFLARE_MAX_PACKED_LEN=3072` 与 `BATCH_SIZE_PER_GPU`**：
> - `saved_hidden` 参考训练要求 `gradient_accumulation_steps=1`，因此全局 batch $= 8 \times \text{BATCH\_SIZE\_PER\_GPU}$（`4` → GBS=32，`8` → GBS=64）。
> - 开启 `packing.enable=true` 且 `DFLARE_MAX_PACKED_LEN=3072` 时，单卡单步拼接长度严格不超过 `3072`（恰为 `block_size=16` 的整数倍），能牢牢锁住 910B 64 GB HBM 峰值；但当 `BATCH_SIZE_PER_GPU > 1` 且该微批中多条样本总长超过 `3072` 时，`_pack()` 会跳过超出 `3072` 的样本。
> - 如需在 `BATCH_SIZE_PER_GPU=4` 时**零样本跳过**，请视显存余量将 `DFLARE_MAX_PACKED_LEN` 调大（如 `6144` / `0`）或启用 `DFLARE_NPU_FUSION_ATTENTION=true`。

---

## Step 4：在线 RL（GRPO）协同训练（910B 4卡 / 8卡，论文模式）

脚本：`04_online_rl_cotrain_npu_4card.sh`（4 卡）/ `04_online_rl_cotrain_npu_8card.sh`（8 卡）

核心配置与项目最新改造对齐：
- **Qwen3-4B 4卡 / 8卡拓扑**：`GEN_TP=1`（4 卡为 4 路独立推理副本、`data.train_batch_size=32`、`rollout.n=4`、`ROLLOUT_GPU_MEM_UTIL=0.65`；8 卡为 8 路副本、`train_batch_size=64`、`rollout.n=5`、`ROLLOUT_GPU_MEM_UTIL=0.70`），`TRAIN_SP=2`（Ulysses SP=2；即便设 `TRAIN_SP=1`，底层 `OLD_LOGPROB_SPARSE_CAPTURE_KEY` 也能保持稀疏捕获）。
- **论文全序列采集默认开启（`DFLARE_FULL_SEQUENCE=1`）**：
  - `hidden_state_window_mode=full` + `dflare_max_window=0` + `max_collect_tokens_per_step_per_replica=0`
  - `HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE=3072` + `DFLARE_MAX_PACKED_LEN=3072`（与论文 `max_sequence_length=3072` 及 `block_size=16` 精确对齐，杜绝长样本撑爆 64 GB HBM）
  - `dflare_loss_mode=full_vocab` + `dflare_ce_chunk_size=1024` + `dflare_activation_checkpointing=true`
  - `rollout.temperature=0.6`、`spec_verify_tokens=15`、`dflare_mask_token_id=151669`
- **910B 强制护栏**：`additional_config.weight_nz_mode=0`（SHM 原地热更新 `kv_proj_target` 必需）、`cudagraph_mode=FULL_DECODE_ONLY`（ACLGraph）、`is_offload_param/optimizer=True`、`park_hccl_after_drafter_training=True`、`publish_async=False`。

```bash
# 4 卡运行示例（8 卡替换为 04_online_rl_cotrain_npu_8card.sh）
MODEL_PATH=/models/Qwen3-4B \
DRAFTER_PATH=/checkpoints/qwen3_4b_dflare_stage2_npu_4card/latest \
TRAIN_FILE=/data/rl_train.parquet \
TEST_FILE=/data/rl_val.parquet \
CKPTS_DIR=/checkpoints/qwen3_4b_dflare_online_rl_npu_4card \
DFLARE_FULL_SEQUENCE=1 \
HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE=3072 \
DFLARE_MAX_PACKED_LEN=3072 \
bash examples/qwen3-4b-dflare/04_online_rl_cotrain_npu_4card.sh
```

> **说明**：在线 GRPO 的 `TRAIN_FILE` / `TEST_FILE` 需使用标准 verl RL Parquet 数据集（含 `prompt`、`data_source`、`reward_model` 等字段）。若希望在线阶段也启用论文 Eq. 6 渐进式 $\gamma$ 升温，额外传入 `DFLARE_GAMMA_SCHEDULE=linear` 即可。

---

## 常用环境变量速查与 910B 显存调优

| 环境变量 | Stage 2 默认值 | Online 默认值 | 作用说明 |
| :--- | :--- | :--- | :--- |
| `MODEL_PATH` | `/path/to/Qwen3-4B` | `/path/to/Qwen3-4B` | Qwen3-4B 目标模型路径 |
| `DFLARE_MASK_TOKEN_ID` | `151669` | `151669` | 与 `AngelSlim/Qwen3-4b-dflare` 对齐 |
| `DFLARE_MAX_WINDOW` | `0` | `0` | `0` 关闭训练端 512 截断 |
| `HIDDEN_STATE_MAX_TOKENS_PER_SAMPLE` | — | `3072` | 在线全序列采集单样本最大 token 数 |
| `DFLARE_MAX_PACKED_LEN` | `3072` | `3072` | Packing 单行最大长度（`16` 的倍数） |
| `DFLARE_NUM_ANCHORS` | `256` | `128` | 稠密 SDPA 下的 64 GB 安全值；开启 `DFLARE_NPU_FUSION_ATTENTION=true` 后可调至 `256`~`512` |
| `DFLARE_CE_CHUNK_SIZE` | `1024` | `1024` | 分块全词表 CE，防止 `[active, 151936]` fp32 峰值 OOM |
| `DFLARE_NPU_FUSION_ATTENTION` | `false` | `false` | 设为 `true` 启用 `torch_npu.npu_fusion_attention`，显著降低长序列注意力显存 |
| `DFLARE_GAMMA_SCHEDULE` | `epoch_step` | `fixed` | `epoch_step`（4.5→9.5）/ `linear` / `fixed`（7.0） |
| `VLLM_USE_V2_MODEL_RUNNER` | — | `0` | `0` 走 MRV1（`AscendDflashProposer`），`1` 走 MRV2（`AscendDFlashSpeculator`） |

### 910B 常见问题排查

1. **热更新报错或权重不同步**：确认未覆盖 `+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0`。
2. **Drafter 训练阶段 HBM OOM**：保持 `dflare_activation_checkpointing=true` 与 `dflare_ce_chunk_size=1024`；在确认当前 CANN 支持后优先尝试 `DFLARE_NPU_FUSION_ATTENTION=true`，或降低 `DFLARE_NUM_ANCHORS` / `ROLLOUT_GPU_MEM_UTIL`（如 `0.60`）。
3. **ARM 宿主机内存持续增长**：脚本已自动 `LD_PRELOAD` `libjemalloc.so.2` 并设置 `SPECO_JEMALLOC_RECLAIM_MODE=purge`，请确保容器内已安装 `libjemalloc`。

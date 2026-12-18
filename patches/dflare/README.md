# DFlare Patch Bundle (`verl-SpeCo v0.2.1` + `vLLM 0.26.0` + `vLLM-Ascend 0.26.0rc2`)

This directory packages the full DFlare training (standalone / two-stage + online RL co-training) and inference adaptation (CUDA + Ascend 910B) as three standalone unified diffs pinned to exact upstream baselines.

## Target Baselines

| Component | Baseline Version / Ref | Patch File | Diff Summary |
| :--- | :--- | :--- | :--- |
| `verl-SpeCo` | tag `v0.2.1` (`1946c53`) | `verl-speco-0.2.1-dflare.patch` | 46 files (`+8484 / -131`) |
| `vllm` | `0.26.0+empty` (`vllm-project/vllm@v0.26.0`) | `vllm-0.26.0-dflare.patch` | 3 files (`+789 / -1`) |
| `vllm-ascend` | `0.26.0rc2.dev45+g57179dd3e.d20260929` (`vllm-project/vllm-ascend@57179dd3e`) | `vllm-ascend-0.26.0rc2-dflare.patch` | 2 files (`+79 / -0`) |

## What Each Patch Includes

1. **`verl-speco-0.2.1-dflare.patch`**
   - `verl_speco/models/dflare/` (`DFlareConfig` with source `model_type` preservation for vLLM-servable online RL exports, `DFlareDraftModel` with per-layer adaptive target fusion, heterogeneous `k_proj_target`/`v_proj_target`, activation checkpointing, and Ascend NPU attention paths).
   - `verl_speco/backends/dflare_trainer_backend.py` & `dflash_trainer_backend.py` (`DFlareTrainerBackend`, `DFlareTrainingModel`, `dflare_gamma_schedule=fixed` default with opt-in `linear`/`epoch_step`, `dflare_ce_chunk_size` chunked full-vocab CE for 64 GB 910B HBM, `dflare_max_window=0/null` full-sequence support).
   - Full `verl-SpeCo v0.2.1` pipeline integration: standalone / two-stage (`online` & `saved_hidden`), online RL co-training (`oldlogprob_layer_ids`, `oldlogprob_runtime` `sp_size=1` sparse capture, `hidden_state_window_mode=full` variable-length collection, `rollout_publish`, `base_trainer`, `draft_training_loop`, `speco_ray_trainer`, `v1/speco_mixin`, `vllm_runtime`), plus import-only vLLM fallback (`verl_speco/integration/vllm_dflare_model.py`) and 910B `weight_nz_mode=0` safety enforcement.
   - Launch scripts & suites: Qwen3-8B GPU / Ascend 910B 2-card scripts (`examples/run_qwen3-8b_drafter_dflare_*.sh`), Qwen3-4B Ascend 910B 4-card / 8-card sampling, two-stage, streaming drafter-only, and online RL co-training suite (`examples/qwen3-4b-dflare/`), contract tests, and GPU/NPU smoke scripts.

2. **`vllm-0.26.0-dflare.patch`**
   - `vllm/model_executor/models/qwen3_dflare.py`: native `DFlareQwen3Attention` (`kv_proj_target` with `_ReplicatedKVTargetLinear` fallback when `tp_size > num_key_value_heads`), `DFlareQwen3DecoderLayer`, `DFlareQwen3Model` (BLAS `matmul` adaptive fusion, ACLGraph/CUDAGraph-safe static `DFlareContextBufferState`, live projection reads for hot weight publishing, trailing-dot `WeightsMapper`), and `DFlareQwen3ForCausalLM` (subclasses `DFlashQwen3ForCausalLM` to satisfy all MRV1/MRV2 proposer assertions).
   - `vllm/model_executor/models/registry.py`: registers both `DFlareDraftModel` and `DFlashDFlareDraftModel`.
   - `vllm/v1/worker/gpu/spec_decode/dflash/utils.py`: forwards `load_config=speculative_config.draft_load_config` in MRV2 `load_dflash_model` so `verl` target `load_format=dummy` never initializes draft weights with dummy tensors.

3. **`vllm-ascend-0.26.0rc2-dflare.patch`**
   - `vllm_ascend/patch/worker/patch_qwen3_dflare.py`: patches `DFlareQwen3Model._normalize_and_rope_context_k` to use Ascend-safe per-layer 3D `k_norm` and non-`None` `rotary_emb` key buffer (handling both in-place and out-of-place `rotary_emb` returns, mirroring `patch_qwen3_dflash.py`), plus offline-safe `_read_mask_embedding`.
   - `vllm_ascend/patch/worker/__init__.py`: imports `patch_qwen3_dflare` alongside `patch_qwen3_dflash` on non-310P Ascend targets (with `ImportError` guard if `vllm` is unpatched).

> **Note on Import-Only vs. Patched Mode**:
> - For standalone `vllm serve` (outside `verl-SpeCo`), apply `vllm-0.26.0-dflare.patch` (and `vllm-ascend-0.26.0rc2-dflare.patch` on Ascend NPU).
> - Inside `verl-SpeCo`, applying all three patches uses native `vllm.model_executor.models.qwen3_dflare`; if `vllm` is left unpatched, `verl-SpeCo` automatically falls back to registering `verl_speco.integration.vllm_dflare_model:DFlareQwen3ForCausalLM`.

## Applying the Patches

### 1. Apply to `verl-SpeCo` (`v0.2.1`)

```bash
cd /path/to/verl-SpeCo
git checkout v0.2.1
git apply --check /path/to/patches/dflare/verl-speco-0.2.1-dflare.patch
git apply /path/to/patches/dflare/verl-speco-0.2.1-dflare.patch
```

*(Alternatively, checkout branch `feat/dflare-v0.2.1` directly without re-applying the patch.)*

### 2. Apply to `vllm` (`v0.26.0`)

For a git checkout of `vllm`:

```bash
cd /path/to/vllm
git checkout v0.26.0
git apply --check /path/to/patches/dflare/vllm-0.26.0-dflare.patch
git apply /path/to/patches/dflare/vllm-0.26.0-dflare.patch
```

For an installed wheel / `site-packages` directory (non-git):

```bash
VLLM_SITE=$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')
patch -d "${VLLM_SITE}" -p1 --dry-run < /path/to/patches/dflare/vllm-0.26.0-dflare.patch
patch -d "${VLLM_SITE}" -p1 < /path/to/patches/dflare/vllm-0.26.0-dflare.patch
```

### 3. Apply to `vllm-ascend` (`0.26.0rc2.dev45+g57179dd3e`) — Ascend NPU Only

For a git checkout of `vllm-ascend`:

```bash
cd /path/to/vllm-ascend
git checkout 57179dd3e
git apply --check /path/to/patches/dflare/vllm-ascend-0.26.0rc2-dflare.patch
git apply /path/to/patches/dflare/vllm-ascend-0.26.0rc2-dflare.patch
```

For an installed `site-packages` directory (non-git):

```bash
ASCEND_SITE=$(python3 -c 'import pathlib, vllm_ascend; print(pathlib.Path(vllm_ascend.__file__).resolve().parent.parent)')
patch -d "${ASCEND_SITE}" -p1 --dry-run < /path/to/patches/dflare/vllm-ascend-0.26.0rc2-dflare.patch
patch -d "${ASCEND_SITE}" -p1 < /path/to/patches/dflare/vllm-ascend-0.26.0rc2-dflare.patch
```

## Verification Commands

### Contract & Smoke Tests

```bash
# Unit & runtime contract tests (CPU / GPU / NPU)
pytest tests/integration/test_dflare_backend_contract.py \
       tests/integration/test_vllm_dflare_runtime_contract.py \
       tests/integration/test_dflare_ascend_contract.py \
       tests/integration/test_drafter_runtime_control_contract.py

# CUDA GPU smoke test
python3 tests/special_standalone/dflare_gpu_smoke.py

# Ascend 910B NPU smoke test
python3 tests/special_standalone/dflare_npu_smoke.py
```

### Standalone `vllm serve` (After Applying `vllm` / `vllm-ascend` Patches)

```bash
vllm serve /path/to/Qwen3-8B \
  --speculative-config '{"method":"dflash","model":"/path/to/dflare_draft_ckpt","num_speculative_tokens":15}'
```

### Training & Co-Training Launchers

```bash
# CUDA standalone / two-stage training
bash examples/run_qwen3-8b_drafter_dflare_separate_training.sh

# CUDA online RL co-training with vLLM (add DFLARE_FULL_SEQUENCE=1 for full-sequence uniform anchor sampling)
bash examples/run_qwen3-8b_drafter_dflare_vllm.sh

# Ascend 910B 2-card standalone / two-stage training
bash examples/run_qwen3-8b_drafter_dflare_separate_training_npu_2card.sh

# Ascend 910B 2-card online RL co-training with vLLM-Ascend (add DFLARE_FULL_SEQUENCE=1 for full-sequence mode)
bash examples/run_qwen3-8b_drafter_dflare_vllm_npu_2card.sh

# Qwen3-4B Ascend 910B 4-card / 8-card end-to-end suite (see examples/qwen3-4b-dflare/README.md)
python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py 100000
bash examples/qwen3-4b-dflare/02_stage1_data_prep_npu_4card.sh         # or *_8card.sh
bash examples/qwen3-4b-dflare/03_stage2_separate_training_npu_4card.sh # or *_8card.sh
bash examples/qwen3-4b-dflare/04_online_rl_cotrain_npu_4card.sh        # or *_8card.sh
bash examples/qwen3-4b-dflare/05_streaming_online_drafter_only_npu_4card.sh
```

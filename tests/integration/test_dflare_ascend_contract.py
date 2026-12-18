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
"""Contract tests for Ascend 910B & vLLM-Ascend 0.26.0rc2 DFlare adaptations."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from verl_speco.integration.vllm_dflare_model import (
    DFlareContextBufferState,
    apply_dflare_ascend_context_k_norm_and_rope,
)
from verl_speco.integration.vllm_runtime import _enforce_npu_dflare_engine_contract

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_aclgraph_static_context_buffer_preserves_address_and_updates_in_place() -> None:
    torch = pytest.importorskip("torch")

    state = DFlareContextBufferState(num_layers=7, hidden_size=16, static_capacity=32)

    # 1. ACLGraph capture (AscendDflashProposer.dummy_run is_profile=False):
    #    allocates static_buffer at fixed address even before combine_hidden_states.
    dummy_ctx = torch.zeros(16, 16)
    dummy_slots = torch.arange(16, dtype=torch.int32)
    captured_view = state.consume(dummy_ctx, dummy_slots)
    assert captured_view.shape == (7, 16, 16)
    captured_ptr = state.static_buffer.data_ptr()

    # 2. Live decode step 1 (N=16 <= static_capacity=32): copies in-place,
    #    keeping the exact same storage address captured by ACLGraph.
    fused1 = torch.randn(7, 16, 16)
    state.store(fused1)
    assert state.static_buffer.data_ptr() == captured_ptr
    replayed1 = state.consume(dummy_ctx, dummy_slots)
    assert replayed1.data_ptr() == captured_ptr
    assert torch.allclose(replayed1, fused1)

    # 3. Live decode step 2 (N=8 <= static_capacity=32): refreshes in-place.
    fused2 = torch.randn(7, 8, 16)
    state.store(fused2)
    assert state.static_buffer.data_ptr() == captured_ptr
    replayed2 = state.consume(torch.zeros(8, 16), torch.arange(8, dtype=torch.int32))
    assert replayed2.data_ptr() == captured_ptr
    assert torch.allclose(replayed2, fused2)

    # 4. Eager long prefill (N=48 > static_capacity=32): uses eager handoff,
    #    pops once, and does not reallocate static_buffer.
    fused_long = torch.randn(7, 48, 16)
    state.store(fused_long)
    assert state.static_buffer.data_ptr() == captured_ptr
    consumed_long = state.consume(
        torch.zeros(48, 16), torch.arange(48, dtype=torch.int32)
    )
    assert torch.allclose(consumed_long, fused_long)
    assert state.eager_context is None

    # 5. Live large num_ctx without eager context fails closed.
    with pytest.raises(RuntimeError, match="without an eager fused context"):
        state.consume(torch.zeros(48, 16), torch.arange(48, dtype=torch.int32))

    # 6. Profiling dummy_run (context_slot_mapping=None) expands cleanly.
    prof_ctx = torch.randn(48, 16)
    prof_out = state.consume(prof_ctx, None)
    assert prof_out.shape == (7, 48, 16)
    assert torch.allclose(prof_out[0], prof_ctx)


def test_ascend_context_k_norm_and_rope_uses_per_layer_norm_and_non_none_tmpv() -> None:
    torch = pytest.importorskip("torch")

    num_layers, num_ctx, nkv, hd = 3, 5, 2, 8
    all_k = torch.randn(num_layers, num_ctx, nkv, hd)
    positions = torch.arange(num_ctx, dtype=torch.int32)

    norm_calls: list[tuple[int, tuple[int, ...]]] = []

    def make_k_norm(idx: int):
        def _fn(x):
            norm_calls.append((idx, tuple(x.shape)))
            return x * float(idx + 1)

        return _fn

    rope_calls: list[dict] = []

    def fake_rotary_emb(pos, q_or_k, key):
        assert key is not None, "vllm_ascend rotary_emb requires a non-None tmpv key"
        assert key.shape == q_or_k.shape
        assert key.data_ptr() != q_or_k.data_ptr()
        rope_calls.append({"pos_len": int(pos.shape[0]), "shape": tuple(q_or_k.shape)})
        q_or_k.add_(1.0)
        return q_or_k, key

    out = apply_dflare_ascend_context_k_norm_and_rope(
        all_k,
        positions,
        [make_k_norm(i) for i in range(num_layers)],
        fake_rotary_emb,
    )
    assert norm_calls == [(0, (5, 2, 8)), (1, (5, 2, 8)), (2, (5, 2, 8))]
    assert rope_calls == [{"pos_len": 15, "shape": (15, 16)}]
    assert out.shape == (num_layers, num_ctx, nkv, hd)
    assert torch.allclose(out[1], all_k[1] * 2.0 + 1.0)

    # Also verify out-of-place rotary_emb (returning a new tensor without mutating input).
    def fake_out_of_place_rotary_emb(pos, q_or_k, key):
        assert key is not None
        assert pos.shape[0] == num_layers * num_ctx
        return q_or_k + 2.0, key

    out_oop = apply_dflare_ascend_context_k_norm_and_rope(
        all_k,
        positions,
        [make_k_norm(i) for i in range(num_layers)],
        fake_out_of_place_rotary_emb,
    )
    assert out_oop.shape == (num_layers, num_ctx, nkv, hd)
    assert torch.allclose(out_oop[1], all_k[1] * 2.0 + 2.0)


def test_npu_dflare_engine_contract_enforces_weight_nz_mode_zero() -> None:
    drafter_cfg = {
        "enable": True,
        "enable_drafter_training": True,
        "speculative_algorithm": "DFLARE",
    }

    # Defaults weight_nz_mode to 0 on NPU when unset.
    engine_kwargs: dict = {}
    _enforce_npu_dflare_engine_contract(drafter_cfg, engine_kwargs, is_npu=True)
    assert engine_kwargs["additional_config"]["weight_nz_mode"] == 0

    # Rejects explicit non-zero weight_nz_mode during online DFLARE co-train.
    bad_kwargs = {"additional_config": {"weight_nz_mode": 1}}
    with pytest.raises(ValueError, match="weight_nz_mode=0"):
        _enforce_npu_dflare_engine_contract(drafter_cfg, bad_kwargs, is_npu=True)

    # No-op on CUDA.
    cuda_kwargs: dict = {}
    _enforce_npu_dflare_engine_contract(drafter_cfg, cuda_kwargs, is_npu=False)
    assert "additional_config" not in cuda_kwargs


def test_chunked_full_vocab_ce_matches_unchunked_loss_metrics_and_grads() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.dflare_trainer_backend import DFlareTrainingModel
    from verl_speco.models.dflare import DFlareConfig, DFlareDraftModel

    torch.manual_seed(42)
    cfg = DFlareConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=64,
        num_target_layers=12,
        num_context_layers=4,
        target_hidden_size=16,
        target_num_hidden_layers=12,
        target_layer_ids=[1, 4, 7, 10],
        mask_token_id=63,
        block_size=4,
        num_anchors=4,
    )
    m_ref = DFlareDraftModel(cfg)
    m_chk = DFlareDraftModel(cfg)
    m_chk.load_state_dict(m_ref.state_dict())
    m_ref.freeze_embedding()
    m_chk.freeze_embedding()

    w_ref = DFlareTrainingModel(
        draft_model=m_ref, block_size=4, num_anchors=4, ce_chunk_size=0
    )
    w_chk = DFlareTrainingModel(
        draft_model=m_chk, block_size=4, num_anchors=4, ce_chunk_size=3
    )

    bsz, seq_len = 2, 12
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    hidden_list = [torch.randn(bsz, seq_len, cfg.hidden_size) for _ in range(4)]
    loss_mask = torch.ones(bsz, seq_len)
    lm_head = torch.randn(cfg.vocab_size, cfg.hidden_size)
    anchors = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.long)
    keep = torch.ones_like(anchors, dtype=torch.bool)

    loss_r, acc_r, _, _, _, diag_r = w_ref(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head,
        preselected_anchor_positions=anchors,
        preselected_anchor_keep_mask=keep,
    )
    loss_c, acc_c, _, _, _, diag_c = w_chk(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head,
        preselected_anchor_positions=anchors,
        preselected_anchor_keep_mask=keep,
    )
    assert torch.allclose(loss_r, loss_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(acc_r, acc_c, atol=1e-5)
    assert torch.allclose(
        diag_r["top1_correct_count"], diag_c["top1_correct_count"], atol=1e-5
    )
    assert torch.allclose(
        diag_r["top5_correct_count"], diag_c["top5_correct_count"], atol=1e-5
    )

    loss_r.backward()
    loss_c.backward()
    for (n1, p1), (n2, p2) in zip(
        m_ref.named_parameters(), m_chk.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), n1


def test_ascend_910b_2card_example_scripts_syntax_and_guardrails() -> None:
    sep_script = (
        REPO_ROOT / "examples/run_qwen3-8b_drafter_dflare_separate_training_npu_2card.sh"
    )
    cotrain_script = (
        REPO_ROOT / "examples/run_qwen3-8b_drafter_dflare_vllm_npu_2card.sh"
    )
    for script in (sep_script, cotrain_script):
        assert script.is_file()
        proc = subprocess.run(
            ["bash", "-n", str(script)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr

    sep_text = sep_script.read_text(encoding="utf-8")
    assert "ASCEND_RT_VISIBLE_DEVICES" in sep_text
    assert "TRAIN_DEVICES:-0,1" in sep_text
    assert "DFLARE_ACTIVATION_CHECKPOINTING:-true" in sep_text
    assert "DFLARE_CE_CHUNK_SIZE:-1024" in sep_text
    assert "libjemalloc.so.2" in sep_text

    co_text = cotrain_script.read_text(encoding="utf-8")
    assert "ASCEND_RT_VISIBLE_DEVICES:-0,1" in co_text
    assert "weight_nz_mode=0" in co_text
    assert 'cudagraph_mode="FULL_DECODE_ONLY"' in co_text
    assert "dflare_activation_checkpointing=true" in co_text
    assert "dflare_loss_mode=restricted_ce" in co_text
    assert "spec_verify_tokens=15" in co_text
    assert "park_hccl_after_drafter_training=True" in co_text
    assert "libjemalloc.so.2" in co_text

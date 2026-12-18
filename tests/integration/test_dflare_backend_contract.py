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
"""Contract and numerical tests for the DFlare drafter model, backend, and pipelines."""

from __future__ import annotations

import json
import math

import pytest


def _tiny_dflare_config(**overrides):
    from verl_speco.models.dflare import DFlareConfig

    kwargs = dict(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=3,
        vocab_size=64,
        num_target_layers=12,
        num_context_layers=5,
        target_hidden_size=16,
        target_num_hidden_layers=12,
        target_layer_ids=[1, 3, 5, 7, 9],
        mask_token_id=63,
        block_size=4,
        num_anchors=8,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )
    kwargs.update(overrides)
    return DFlareConfig(**kwargs)


def _dflare_backend(**training_overrides):
    from omegaconf import OmegaConf

    from verl_speco.backends.dflare_trainer_backend import DFlareTrainerBackend

    training = {
        "dflare_block_size": 4,
        "dflare_num_hidden_layers": 3,
        "dflare_num_target_layers": 5,
    }
    training.update(training_overrides)
    return DFlareTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DFLARE",
                        "model_path": "",
                        "training": training,
                    }
                },
                "model": {"path": ""},
            }
        ),
        None,
    )


def test_dflare_config_defaults_and_fail_closed_hidden_size() -> None:
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareConfig

    cfg = DFlareConfig()
    assert cfg.model_type == "dflare"
    assert cfg.architectures == ["DFlareDraftModel"]
    assert cfg.num_hidden_layers == 7
    assert cfg.num_context_layers == 9
    assert cfg.block_size == 16
    assert cfg.fusion_init_mode == "distance_prior"
    assert cfg.use_heterogeneous_kv is True
    assert cfg.use_fusion_softmax is True
    serialized = cfg.to_dict()
    assert serialized["dflash_config"]["block_size"] == 16
    assert serialized["dflash_config"]["use_heterogeneous_kv"] is True

    # Explicit target_layer_ids without num_context_layers infers length cleanly.
    custom = DFlareConfig(target_layer_ids=[1, 5, 9, 13, 17])
    assert custom.num_context_layers == 5

    # target_hidden_size != hidden_size must fail closed.
    with pytest.raises(ValueError, match="target_hidden_size must equal hidden_size"):
        DFlareConfig(hidden_size=16, target_hidden_size=32)


def test_dflare_model_architecture_fusion_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareDraftModel

    torch.manual_seed(0)
    cfg = _tiny_dflare_config()
    model = DFlareDraftModel(cfg)
    model.freeze_embedding()

    # No fc projection; adaptive layer fusion + heterogeneous target KV present.
    assert not hasattr(model, "fc")
    assert model.layer_fusion_weights.shape == (3, 5)
    assert model._no_split_modules == ["DFlareDecoderLayer"]
    for layer in model.layers:
        assert layer.self_attn.k_proj_target is not None
        assert layer.self_attn.v_proj_target is not None

    # Distance-prior initialization puts peak weight at the mapped target center.
    probs = model.get_fusion_probabilities()
    assert probs.shape == (3, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert int(probs[0].argmax()) == 0
    assert int(probs[1].argmax()) == 2
    assert int(probs[2].argmax()) == 4

    # Verify broadcast-sum fusion equals mathematical einsum reference.
    bsz, ctx_len, draft_len = 2, 6, 8
    raw_layers = [torch.randn(bsz, ctx_len, cfg.hidden_size) for _ in range(5)]
    ctx_4d = model.extract_context_feature(raw_layers)
    assert ctx_4d.shape == (bsz, ctx_len, 5, cfg.hidden_size)
    fused_layer0 = model._fuse_layer_context(ctx_4d, probs[0])
    einsum_ref = model.hidden_norm(torch.einsum("t,bstd->bsd", probs[0], ctx_4d))
    assert torch.allclose(fused_layer0, einsum_ref, atol=1e-5, rtol=1e-5)

    # Full forward + backward touches every trainable parameter (no dead params).
    draft_ids = torch.randint(0, cfg.vocab_size, (bsz, draft_len))
    ctx_pos = torch.arange(ctx_len).unsqueeze(0).expand(bsz, -1)
    draft_pos = torch.arange(draft_len).unsqueeze(0).expand(bsz, -1)
    out = model(
        draft_input_ids=draft_ids,
        context_feature=ctx_4d,
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
    )
    assert out.shape == (bsz, draft_len, cfg.hidden_size)
    out.pow(2).mean().backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"


def test_dflare_activation_checkpointing_matches_eager_gradients() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareDraftModel

    torch.manual_seed(7)
    cfg_eager = _tiny_dflare_config(activation_checkpointing=False)
    cfg_ckpt = _tiny_dflare_config(activation_checkpointing=True)

    m_eager = DFlareDraftModel(cfg_eager).train()
    m_ckpt = DFlareDraftModel(cfg_ckpt).train()
    m_ckpt.load_state_dict(m_eager.state_dict())
    m_eager.freeze_embedding()
    m_ckpt.freeze_embedding()

    bsz, ctx_len, draft_len = 2, 6, 8
    raw_layers = [torch.randn(bsz, ctx_len, cfg_eager.hidden_size) for _ in range(5)]
    draft_ids = torch.randint(0, cfg_eager.vocab_size, (bsz, draft_len))
    ctx_pos = torch.arange(ctx_len).unsqueeze(0).expand(bsz, -1)
    draft_pos = torch.arange(draft_len).unsqueeze(0).expand(bsz, -1)

    out_e = m_eager(
        draft_input_ids=draft_ids,
        context_feature=m_eager.extract_context_feature(raw_layers),
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
    )
    out_c = m_ckpt(
        draft_input_ids=draft_ids,
        context_feature=m_ckpt.extract_context_feature(raw_layers),
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
    )
    assert torch.allclose(out_e, out_c, atol=1e-5, rtol=1e-5)

    out_e.pow(2).mean().backward()
    out_c.pow(2).mean().backward()
    for (n1, p1), (n2, p2) in zip(
        m_eager.named_parameters(), m_ckpt.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), n1


def test_dflare_muon_optimizer_routes_layer_fusion_weights_to_adamw() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.optimizers import split_named_params_for_muon
    from verl_speco.models.dflare import DFlareDraftModel

    model = DFlareDraftModel(_tiny_dflare_config())
    model.freeze_embedding()
    muon_params, adamw_params = split_named_params_for_muon(model)
    muon_names = {name for name, _ in muon_params}
    adamw_names = {name for name, _ in adamw_params}

    assert "layer_fusion_weights" in adamw_names
    assert "layer_fusion_weights" not in muon_names
    assert "layers.0.self_attn.k_proj_target.weight" in muon_names
    assert "layers.0.self_attn.v_proj_target.weight" in muon_names


def test_dflare_gamma_schedules_and_training_model_forward() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.dflare_trainer_backend import (
        DFlareTrainingModel,
        compute_dflare_decay_gamma,
    )
    from verl_speco.models.dflare import DFlareDraftModel

    # Fixed (default)
    assert (
        compute_dflare_decay_gamma(schedule="fixed", step=0, base_gamma=7.0) == 7.0
    )
    assert (
        compute_dflare_decay_gamma(schedule="fixed", step=5000, base_gamma=7.0) == 7.0
    )

    # Linear schedule
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="linear",
            step=0,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            total_steps=100,
        ),
        4.5,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="linear",
            step=50,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            total_steps=100,
        ),
        7.0,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="linear",
            step=200,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            total_steps=100,
        ),
        9.5,
    )

    # Epoch-step schedule (Appendix A.1: 4.5 -> +1.0/epoch up to 9.5)
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="epoch_step",
            step=99,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            steps_per_epoch=100,
            epoch_increment=1.0,
        ),
        4.5,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="epoch_step",
            step=100,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            steps_per_epoch=100,
            epoch_increment=1.0,
        ),
        5.5,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="epoch_step",
            step=999,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            steps_per_epoch=100,
            epoch_increment=1.0,
        ),
        9.5,
    )

    # Invalid schedule fails closed.
    with pytest.raises(ValueError, match="Unsupported dflare_gamma_schedule"):
        compute_dflare_decay_gamma(schedule="cosine", step=0, base_gamma=7.0)

    # Full DFlareTrainingModel forward + diagnostics.
    cfg = _tiny_dflare_config()
    draft = DFlareDraftModel(cfg)
    wrapper = DFlareTrainingModel(
        draft_model=draft,
        block_size=4,
        num_anchors=4,
        loss_decay_gamma=7.0,
        gamma_schedule="linear",
        gamma_start=4.5,
        gamma_max=9.5,
        gamma_total_steps=10,
    )
    wrapper.set_optimizer_step(5)

    bsz, seq_len = 2, 12
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    hidden_list = [torch.randn(bsz, seq_len, cfg.hidden_size) for _ in range(5)]
    loss_mask = torch.ones(bsz, seq_len)
    lm_head = torch.randn(cfg.vocab_size, cfg.hidden_size)
    loss, acc, _, _, _, diag = wrapper(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head,
    )
    assert torch.isfinite(loss)
    assert math.isclose(float(diag["decay_gamma"].item()), 7.0, rel_tol=1e-5)
    assert float(diag["fusion_entropy_mean"].item()) > 0.0
    assert float(diag["dflare_metric_count"].item()) == 1.0


def test_dflare_checkpoint_loader_validates_required_keys() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareDraftModel

    backend = _dflare_backend()
    cfg = _tiny_dflare_config()
    model = DFlareDraftModel(cfg)
    good_state = {k: v.clone() for k, v in model.state_dict().items()}

    assert backend._infer_num_context_layers_from_state(good_state, 16) == 5
    backend._load_draft_checkpoint(model, "/fake/ckpt", normalized_state=good_state)

    # Missing k_proj_target must fail closed.
    bad_state = dict(good_state)
    bad_state.pop("layers.0.self_attn.k_proj_target.weight")
    with pytest.raises(ValueError, match="k_proj_target"):
        backend._load_draft_checkpoint(model, "/fake/ckpt", normalized_state=bad_state)

    # Missing layer_fusion_weights must fail closed.
    bad_state2 = dict(good_state)
    bad_state2.pop("layer_fusion_weights")
    with pytest.raises(ValueError, match="layer_fusion_weights"):
        backend._load_draft_checkpoint(model, "/fake/ckpt", normalized_state=bad_state2)


def test_dflare_layer_ids_not_shadowed_by_domino_default() -> None:
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
        resolve_oldlogprob_aux_layer_ids,
    )
    from verl_speco.standalone_layer_ids import normalize_standalone_layer_ids

    # Simulate speco_base.yaml where domino_num_target_layers=5 is always present.
    drafter_cfg = {
        "speculative_algorithm": "DFLARE",
        "training": {
            "dflash_num_target_layers": 5,
            "domino_num_target_layers": 5,
            "dflash2_num_target_layers": 5,
            "dflare_num_target_layers": 9,
            "dflare_lk_loss_alpha": 0.0,
        },
    }
    layer_ids = resolve_oldlogprob_aux_layer_ids(
        drafter_cfg, target_num_hidden_layers=36
    )
    assert layer_ids == [1, 5, 9, 13, 17, 21, 25, 29, 33]
    assert resolve_drafter_hidden_states_layout("DFLARE", drafter_cfg["training"]) == (
        "dflash_aux"
    )
    assert (
        resolve_drafter_hidden_states_layout(
            "DFLARE", {"dflare_lk_loss_alpha": 0.5}
        )
        == "dflash_aux_plus_last"
    )

    train_ids, vllm_ids = normalize_standalone_layer_ids(
        "DFLARE",
        target_layer_ids=[1, 5, 9, 13, 17, 21, 25, 29, 33],
        vllm_aux_hidden_state_layer_ids=None,
        num_hidden_layers=36,
    )
    assert train_ids == (1, 5, 9, 13, 17, 21, 25, 29, 33)
    assert vllm_ids == (2, 6, 10, 14, 18, 22, 26, 30, 34)


def test_dflare_auto_config_and_factory_registration(tmp_path) -> None:
    pytest.importorskip("transformers")
    from verl_speco.backends.factory import SUPPORTED_DRAFTER_ALGORITHMS
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.dflare import DFlareConfig

    assert "DFLARE" in SUPPORTED_DRAFTER_ALGORITHMS

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "architectures": ["DFlareDraftModel"],
                "model_type": "qwen3",
                "hidden_size": 16,
                "target_hidden_size": 16,
                "num_hidden_layers": 7,
                "dflash_config": {
                    "block_size": 16,
                    "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29, 33],
                    "use_heterogeneous_kv": True,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = AutoDraftModelConfig.from_file(str(cfg_path))
    assert isinstance(loaded, DFlareConfig)
    assert loaded.num_hidden_layers == 7
    assert loaded.num_context_layers == 9
    assert loaded.target_layer_ids == [1, 5, 9, 13, 17, 21, 25, 29, 33]

    # Saving an online-trained checkpoint must preserve runtime model_type="qwen3"
    # and mirror updated DFlare fields into dflash_config without leaking internals.
    loaded.block_size = 8
    exported = loaded.to_diff_dict()
    assert exported["model_type"] == "qwen3"
    assert exported["architectures"] == ["DFlareDraftModel"]
    assert exported["block_size"] == 8
    assert exported["dflash_config"]["block_size"] == 8
    assert "_source_checkpoint_config" not in exported

    # External HF checkpoints omitting target_hidden_size inherit hidden_size cleanly.
    ext_cfg = DFlareConfig.from_dflare_dict(
        {
            "architectures": ["DFlareDraftModel"],
            "model_type": "qwen3",
            "hidden_size": 2560,
            "num_hidden_layers": 7,
            "dflash_config": {
                "block_size": 16,
                "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29, 33],
            },
        }
    )
    assert ext_cfg.target_hidden_size == 2560
    assert ext_cfg.to_dict()["model_type"] == "qwen3"


def test_dflare_max_window_zero_and_none_keep_full_sequence() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.dflare_trainer_backend import DFlareTrainingModel
    from verl_speco.models.dflare import DFlareDraftModel

    cfg = _tiny_dflare_config(max_position_embeddings=256)
    prompt_len = 24
    response_len = 72
    total_len = prompt_len + response_len
    input_ids = torch.arange(total_len, dtype=torch.long) % cfg.vocab_size
    hidden_states = torch.randn(total_len - 1, cfg.hidden_size * cfg.num_context_layers)
    loss_mask = torch.cat([torch.zeros(prompt_len), torch.ones(response_len)])
    item = {
        "input_ids": input_ids,
        "hidden_states": hidden_states,
        "loss_mask": loss_mask,
        "hidden_states_layout": "dflash_aux",
    }

    for disabled_window in (0, None):
        backend = _dflare_backend(
            dflare_max_window=disabled_window, dflash_max_window=32
        )
        assert backend._max_window() is None
        preprocessed = backend.preprocess_individual_items(
            [item], torch.device("cpu"), cfg
        )
        assert int(preprocessed["ids"][0].size(0)) == total_len
        assert int(preprocessed["h_states"][0].size(0)) == total_len - 1
        assert int(preprocessed["masks"][0].size(0)) == total_len
        assert float(preprocessed["masks"][0][:prompt_len].sum().item()) == 0.0
        assert float(preprocessed["masks"][0][prompt_len:].sum().item()) == float(
            response_len
        )

    # Positive dflare_max_window still crops around first response token.
    cropped_backend = _dflare_backend(dflare_max_window=32)
    assert cropped_backend._max_window() == 32
    cropped = cropped_backend.preprocess_individual_items(
        [item], torch.device("cpu"), cfg
    )
    assert int(cropped["ids"][0].size(0)) == 32
    assert int(cropped["h_states"][0].size(0)) == 32

    # Negative dflare_max_window fails closed.
    bad_backend = _dflare_backend(dflare_max_window=-4)
    with pytest.raises(ValueError, match="dflare_max_window must be non-negative"):
        bad_backend._max_window()

    # Full-sequence anchor sampling covers tail positions well past the prompt.
    torch.manual_seed(123)
    draft = DFlareDraftModel(cfg)
    wrapper = DFlareTrainingModel(draft_model=draft, block_size=4, num_anchors=32)
    anchors, keep = wrapper._sample_anchor_positions(
        total_len, loss_mask.unsqueeze(0), torch.device("cpu")
    )
    valid_anchors = anchors[keep]
    assert int(valid_anchors.min().item()) >= prompt_len
    assert int(valid_anchors.max().item()) <= total_len - 4
    assert int(valid_anchors.max().item()) > prompt_len + (response_len // 2)


def test_dflare_oldlogprob_sparse_capture_sp1_preserves_variable_length_rows(
    monkeypatch,
) -> None:
    import sys
    import types
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from verl_speco.integration import oldlogprob_runtime as runtime

    for name in (
        "verl",
        "verl.utils",
        "verl.utils.tensordict_utils",
        "verl.utils.dataset",
        "verl.utils.dataset.dataset_utils",
    ):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(
        sys.modules["verl.utils.tensordict_utils"],
        "get_non_tensor_data",
        lambda data, key, default=None: data.get(key, default),
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["verl.utils.dataset.dataset_utils"],
        "DatasetPadMode",
        SimpleNamespace(NO_PADDING="no_padding"),
        raising=False,
    )
    monkeypatch.setattr(runtime, "_BATCH_POSTPROCESS_PATCHED", True)
    monkeypatch.setattr(runtime, "_POSTPROCESS_PATCHED", True)

    stored = {}

    def fake_put(value):
        key = f"ref-{len(stored)}"
        stored[key] = value
        return key

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(put=fake_put))

    # 3 samples with variable lengths (6, 4, 10); sample 1 is not collected.
    offsets = torch.tensor([0, 6, 10, 20], dtype=torch.long)
    positions = torch.zeros((3, 9), dtype=torch.long)
    pos_mask = torch.zeros((3, 9), dtype=torch.bool)
    positions[0, :5] = torch.arange(5)
    pos_mask[0, :5] = True
    positions[2, :9] = torch.arange(9)
    pos_mask[2, :9] = True
    collect_mask = torch.tensor([True, False, True], dtype=torch.bool)

    micro_batch = {
        "input_ids": SimpleNamespace(
            offsets=lambda: offsets, values=lambda: torch.zeros(20, dtype=torch.long)
        ),
        runtime.OLD_LOGPROB_COLLECT_MASK_KEY: collect_mask,
        runtime.OLD_LOGPROB_HIDDEN_POSITIONS_KEY: positions,
        runtime.OLD_LOGPROB_HIDDEN_POSITION_MASK_KEY: pos_mask,
        runtime.OLD_LOGPROB_OWNER_RANK_KEY: torch.tensor([0, -1, 0], dtype=torch.long),
        runtime.OLD_LOGPROB_HIDDEN_OBJECT_REF_KEY: True,
        runtime.OLD_LOGPROB_SPARSE_CAPTURE_KEY: True,
    }
    context = runtime._build_selection_context(
        SimpleNamespace(use_ulysses_sp=False, ulysses_sequence_parallel_size=1),
        {"pad_size": 0},
        micro_batch,
    )
    assert context["sparse_sp_merge"] is False
    assert context["sparse_capture"] is True

    layer0 = torch.arange(20 * 2, dtype=torch.float32).reshape(20, 2)
    layer1 = layer0 + 1000.0
    selected, owner_mask = runtime._select_and_merge_concatenated_hidden(
        context, [layer0, layer1]
    )
    assert runtime._is_sparse_selected(selected)
    assert owner_mask is None
    assert selected["rows"].shape == (14, 4)

    exported = runtime._put_oldlogprob_hidden_refs(
        {runtime.OLD_LOGPROB_HIDDEN_STATES_KEY: selected}, micro_batch
    )
    metas = exported[runtime.OLD_LOGPROB_HIDDEN_REF_META_KEY]
    refs = exported[runtime.OLD_LOGPROB_HIDDEN_REFS_KEY]
    assert metas[1] is None and refs[1] is None

    from verl_speco.integration.tensor_wire import decode_cpu_tensors

    for batch_idx, (seq_offset, length) in ((0, (0, 5)), (2, (10, 9))):
        meta = metas[batch_idx]
        payload = decode_cpu_tensors(stored[refs[batch_idx]])
        tensor = payload["hidden"] if isinstance(payload, dict) else payload
        actual = tensor[meta["chunk_start"] : meta["chunk_start"] + meta["chunk_length"]]
        expected = torch.cat(
            [
                layer0[seq_offset : seq_offset + length],
                layer1[seq_offset : seq_offset + length],
            ],
            dim=-1,
        )
        assert actual.shape == (length, 4)
        torch.testing.assert_close(actual, expected)

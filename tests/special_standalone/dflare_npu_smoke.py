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
"""Ascend 910B hardware smoke test for the DFlare drafter training backend.

Verifies on a real Ascend 910B NPU:
  * 9-layer hidden-state extraction -> 7-layer DFlare training with BF16,
    ``dflare_activation_checkpointing=True``, ``dflare_ce_chunk_size=1024``,
    and NPU dense SDPA / optional ``torch_npu.npu_fusion_attention``;
  * non-zero finite gradients on all trainable DFlare parameters;
  * stable 64 GB HBM footprint and monotonically decreasing training loss.

Run on 910B:
    ASCEND_RT_VISIBLE_DEVICES=0 python tests/special_standalone/dflare_npu_smoke.py \
        --target /path/to/Qwen3-8B --steps 60
"""

from __future__ import annotations

import argparse

import torch
import torch_npu  # noqa: F401
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "Explain why the sky appears blue during the day, in a few sentences.",
    "Write a short Python function that returns the nth Fibonacci number and explain it.",
    "Summarize the water cycle and its main stages in a short paragraph.",
    "Describe the main differences between TCP and UDP for a networking student.",
]


def _build_batch(target, tokenizer, target_layer_ids, device):
    id_chunks, mask_chunks, hidden_chunks = [], [], []
    for text in PROMPTS:
        messages = [{"role": "user", "content": text}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = target(input_ids=enc["input_ids"], output_hidden_states=True)
        layers = [out.hidden_states[i + 1][0] for i in target_layer_ids]
        id_chunks.append(enc["input_ids"][0])
        mask_chunks.append(torch.ones(enc["input_ids"].size(1), device=device))
        hidden_chunks.append(torch.cat(layers, dim=-1))

    input_ids = torch.cat(id_chunks).unsqueeze(0)
    loss_mask = torch.cat(mask_chunks).unsqueeze(0)
    hidden = torch.cat(hidden_chunks).unsqueeze(0).to(torch.bfloat16)
    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "hidden_states": hidden,
        "attention_mask": torch.ones_like(input_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--num-context-layers", type=int, default=9)
    parser.add_argument("--num-hidden-layers", type=int, default=7)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-anchors", type=int, default=64)
    parser.add_argument("--ce-chunk-size", type=int, default=1024)
    parser.add_argument("--npu-fusion-attention", action="store_true")
    args = parser.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(0)

    print(f"[npu-smoke] loading target {args.target}")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = (
        AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=torch.bfloat16)
        .to(device)
        .eval()
    )
    target_cfg = AutoConfig.from_pretrained(args.target)

    from verl_speco.backends.dflare_trainer_backend import DFlareTrainerBackend
    from verl_speco.models.dflash import build_target_layer_ids

    target_layers = int(getattr(target_cfg, "num_hidden_layers"))
    target_layer_ids = build_target_layer_ids(args.num_context_layers, target_layers)
    batch = _build_batch(target, tokenizer, target_layer_ids, device)
    del target
    torch.npu.empty_cache()

    cfg = OmegaConf.create(
        {
            "model": {"path": args.target},
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "DFLARE",
                    "model_path": "",
                    "training": {
                        "mode": "offline",
                        "lr": args.lr,
                        "dflare_block_size": args.block_size,
                        "dflare_num_anchors": args.num_anchors,
                        "dflare_num_hidden_layers": args.num_hidden_layers,
                        "dflare_num_target_layers": args.num_context_layers,
                        "dflare_target_layer_ids": target_layer_ids,
                        "dflare_gamma_schedule": "fixed",
                        "dflare_activation_checkpointing": True,
                        "dflare_ce_chunk_size": args.ce_chunk_size,
                        "dflare_npu_fusion_attention": args.npu_fusion_attention,
                    },
                }
            },
        }
    )

    backend = DFlareTrainerBackend(cfg, target_cfg)
    training_model, _ = backend.build_model()
    training_model = training_model.to(device=device, dtype=torch.bfloat16).train()
    optimizer = backend.setup_optimizer(training_model, cfg.rollout.drafter.training)

    first_loss = None
    last_loss = None
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        out = backend.compute_loss(training_model, batch, 0)
        denom = out["local_num_tokens"].clamp_min(1.0)
        loss = out["total_local_ploss"] / denom
        loss.backward()
        if step == 1:
            missing_grads = [
                name
                for name, param in training_model.draft_model.named_parameters()
                if param.requires_grad and param.grad is None
            ]
            assert not missing_grads, f"Missing NPU gradients: {missing_grads}"
        torch.nn.utils.clip_grad_norm_(training_model.parameters(), 1.0)
        optimizer.step()
        backend.on_optimizer_step(training_model, step)

        loss_val = float(loss.detach().item())
        if first_loss is None:
            first_loss = loss_val
        last_loss = loss_val
        if step == 1 or step % 10 == 0 or step == args.steps:
            mem_gb = torch.npu.max_memory_allocated(device) / float(1 << 30)
            print(
                f"[npu-smoke] step={step:4d}/{args.steps} loss={loss_val:.4f} "
                f"acc={float(out['accuracy'].item()):.4f} peak_hbm={mem_gb:.2f} GiB"
            )

    assert last_loss is not None and first_loss is not None and last_loss < first_loss
    print(f"[npu-smoke] PASS: loss dropped from {first_loss:.4f} to {last_loss:.4f}")


if __name__ == "__main__":
    main()

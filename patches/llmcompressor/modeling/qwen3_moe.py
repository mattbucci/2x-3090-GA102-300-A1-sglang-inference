# coding=utf-8
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# All rights reserved.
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

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from transformers.models import Qwen3MoeConfig

from llmcompressor.modeling.moe_context import MoECalibrationModule
from llmcompressor.utils.dev import skip_weights_initialize

if TYPE_CHECKING:
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts


class Qwen3MoeExpertsList(torch.nn.ModuleList):
    """Unpack 3D expert parameters into individual Qwen3MoeMLP nn.Linear modules.

    transformers ≥5 stores Qwen3MoeExperts weights as fused 3D tensors
    (``gate_up_proj`` [E, 2*I, H], ``down_proj`` [E, H, I]).  GPTQ with
    ``targets="Linear"`` cannot target 3D ``nn.Parameter``, so for calibration
    we split them into per-expert ``Qwen3MoeMLP`` modules whose
    ``gate_proj``, ``up_proj`` and ``down_proj`` are real ``nn.Linear`` layers.
    """

    def __init__(self, config, original: Qwen3MoeExperts):
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP

        self.num_experts = config.num_experts
        moe_intermediate = config.moe_intermediate_size

        with skip_weights_initialize():
            super().__init__(
                [
                    Qwen3MoeMLP(config, intermediate_size=moe_intermediate)
                    for _ in range(self.num_experts)
                ]
            )

        gate_up = original.gate_up_proj.data  # [E, 2*I, H]
        down = original.down_proj.data  # [E, H, I]

        for i in range(self.num_experts):
            # gate_up_proj stores [gate; up] stacked along dim 0
            self[i].gate_proj.weight.data = (
                gate_up[i, :moe_intermediate, :].clone().contiguous()
            )
            self[i].up_proj.weight.data = (
                gate_up[i, moe_intermediate:, :].clone().contiguous()
            )
            self[i].down_proj.weight.data = down[i].clone().contiguous()

        # Release the fused 3D tensors.  The clones above otherwise double the
        # MoE memory footprint during unfusing (source + destination both live);
        # on a 30B-A3B model that's ~20 GB extra and OOMs a 64 GB system
        # partway through the 48-layer replacement pass.  Deleting from
        # ``_parameters`` (rather than reassigning to a zero-sized Parameter)
        # also keeps the empty entries out of the saved state_dict —
        # transformers' chunking save path raises ``chunk expects chunks to be
        # greater than 0`` on zero-size parameters.
        del gate_up, down
        if "gate_up_proj" in original._parameters:
            del original._parameters["gate_up_proj"]
        if "down_proj" in original._parameters:
            del original._parameters["down_proj"]


@MoECalibrationModule.register("Qwen3MoeExperts")
class SequentialQwen3MoeExperts(MoECalibrationModule):
    """Unfuse Qwen3MoeExperts into per-expert nn.Linear modules at calibration.

    Mirror of :class:`SequentialGemma4TextExperts`: only the experts module
    needs replacement.  The parent ``Qwen3MoeSparseMoeBlock``'s own forward
    in transformers ≥5 already handles the new router output (3-tuple) and
    delegates per-expert routing to ``self.experts(...)`` — once that points
    at this Sequential, the block "just works" without an additional wrapper.

    ``is_permanent = True`` so the unfused per-expert key layout is what gets
    saved.  SGLang's qwen3_moe loader (and our Qwen3.5/3.6 calibration ships)
    already expect that layout.
    """

    is_permanent = True

    def __init__(
        self,
        original: Qwen3MoeExperts,
        config: Qwen3MoeConfig,
        calibrate_all_experts: bool = True,
    ):
        super().__init__()
        self.num_experts = original.num_experts
        self.hidden_dim = original.hidden_dim
        self.intermediate_dim = original.intermediate_dim
        self.calibrate_all_experts = calibrate_all_experts

        expert_list = Qwen3MoeExpertsList(config, original)
        for i, expert in enumerate(expert_list):
            self.add_module(str(i), expert)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = torch.nn.functional.one_hot(
            top_k_index, num_classes=self.num_experts
        )
        expert_mask = expert_mask.permute(2, 1, 0)

        for expert_idx in range(self.num_experts):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            expert_layer = getattr(self, str(expert_idx))

            if self.calibrate_all_experts:
                # Pass all tokens through this expert so GPTQ accumulates
                # Hessian stats from every sample regardless of routing.
                # Only gather the routed outputs for the actual forward result
                # so downstream layers see correct activations.
                expert_out = expert_layer(hidden_states)[token_idx]
            else:
                expert_out = expert_layer(hidden_states[token_idx])

            if len(token_idx) > 0:
                current_hidden_states = (
                    expert_out * top_k_weights[token_idx, top_k_pos, None]
                )
                final_hidden_states.index_add_(
                    0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
                )

        return final_hidden_states

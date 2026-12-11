"""Cohere2 MoE experts → per-expert Linears for GPTQ, as an llmcompressor MoE
calibration module.

For the **Cohere2 MoE family** (`Cohere2MoeForCausalLM`, e.g.
`CohereLabs/North-Mini-Code-1.0`). Importing this file registers
`SequentialCohere2MoeExperts` for the class name `Cohere2MoeExperts`;
`oneshot(...)` then swaps every experts module itself, inside its MoE
calibration context:

    import cohere2_moe_unfused_experts          # registers; nothing to call
    model = AutoModelForCausalLM.from_pretrained(...)
    oneshot(model=model, ..., moe_calibrate_all_experts=True)

Same mechanism llmcompressor uses for `Qwen3MoeExperts` and
`Gemma4TextExperts`. No model surgery in the recipe.

Why it is needed
----------------
In memory, transformers stores the expert weights of a `Cohere2MoeExperts` as
two fused 3-D `nn.Parameter`s:

    gate_up_proj : [num_experts, 2*intermediate_size, hidden_size]
    down_proj    : [num_experts, hidden_size, intermediate_size]

These are raw parameters, not `nn.Linear` modules, so
`GPTQModifier(targets="Linear")` walks past them and quantizes zero experts.
Caught 2026-06-17 on the North-Mini-Code-1.0 run: only the 3 dense-prefix +
49×4 attention Linears were quantized (199 of 18,631) and the MoE bulk would
have shipped at BF16.

What it produces
----------------
The checkpoint on disk is NOT fused. Upstream ships, and SGLang's
`cohere2_moe.py` loads, one tensor per expert and projection:

    model.layers.N.mlp.experts.E.gate_proj.weight   [intermediate, hidden]
    model.layers.N.mlp.experts.E.up_proj.weight     [intermediate, hidden]
    model.layers.N.mlp.experts.E.down_proj.weight   [hidden, intermediate]

(transformers fuses them at load through its `qwen2_moe` conversion mapping
and splits them again at save.) The replacement mirrors the disk layout: child
modules `0`…`E-1`, each with `gate_proj`, `up_proj`, `down_proj` Linears, no
state-dict hooks, and it is permanent. So GPTQ sees three Linears per expert
under the checkpoint's own names, and a compressed save writes
`…experts.E.gate_proj.weight_packed` etc. — the per-expert layout
`convert_moe_ct_to_awq.py` and the serving loader expect.

Three things the first version of this helper got wrong
-------------------------------------------------------
It was a function the recipe called after `from_pretrained`, which kept
`gate_up_proj` as one Linear per expert and re-stacked everything into the
fused 3-D names in a state-dict hook.

1. The compressed save crashed. Compression renames `weight` to
   `weight_packed` before the hook runs, and the hook raised `KeyError` —
   after the whole calibration.
2. Rare experts were starved. `moe_calibrate_all_experts=True` only does
   something for registered classes, and nothing was registered for Cohere2:
   each expert was calibrated on the tokens routed to it alone, and an expert
   with no tokens gets a zero Hessian.
3. It could not run on a dispatched model. The 57 GiB base does not fit two
   24 GiB cards, so part of it is offloaded, and an offloaded parameter has no
   data for a plain copy. The calibration context replaces modules after the
   offload is set up and re-applies it to the replacement.

All three were found 2026-12-10 by the miniature run in
`scripts/quantize/test_cohere2_moe_unfuse.py`, before any real run reached
the save.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from llmcompressor.modeling.moe_context import MoECalibrationModule
from llmcompressor.utils.dev import skip_weights_initialize

__all__ = ["Cohere2MoeExpertMLP", "SequentialCohere2MoeExperts"]


class Cohere2MoeExpertMLP(nn.Module):
    """One expert, laid out like the checkpoint: `gate_proj`, `up_proj`, `down_proj`."""

    def __init__(self, hidden: int, inter: int, act_fn, device=None, dtype=None):
        super().__init__()
        kw = {"bias": False, "device": device, "dtype": dtype}
        self.gate_proj = nn.Linear(hidden, inter, **kw)
        self.up_proj = nn.Linear(hidden, inter, **kw)
        self.down_proj = nn.Linear(inter, hidden, **kw)
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@MoECalibrationModule.register("Cohere2MoeExperts")
class SequentialCohere2MoeExperts(MoECalibrationModule):
    """Per-expert replacement for `Cohere2MoeExperts`, same call signature.

    `calibrate_all_experts=True`: every expert runs on ALL tokens, so its
    Linears collect calibration statistics from every sample whatever the
    router chose; only the routed rows enter the result, so the block's output
    — and everything downstream — is what the fused module would have
    produced.
    """

    is_permanent = True

    def __init__(self, original: nn.Module, config=None, calibrate_all_experts: bool = True):
        super().__init__()
        self.num_experts = original.num_experts
        self.hidden_dim = original.hidden_dim
        self.intermediate_dim = original.intermediate_dim
        self.calibrate_all_experts = calibrate_all_experts

        inter = self.intermediate_dim
        gate_up = original.gate_up_proj.data   # [E, 2I, H]: gate rows first, then up
        down = original.down_proj.data         # [E, H, I]
        want = (self.num_experts, 2 * inter, self.hidden_dim)
        if tuple(gate_up.shape) != want or tuple(down.shape) != (self.num_experts, self.hidden_dim, inter):
            raise ValueError(f"unexpected expert shapes {tuple(gate_up.shape)} / {tuple(down.shape)}, "
                             f"want {want} / {(self.num_experts, self.hidden_dim, inter)}")

        with skip_weights_initialize():
            for e in range(self.num_experts):
                # built where the fused tensor lives (a GPU, the CPU, or the
                # meta device of a weightless skeleton), in its dtype
                mlp = Cohere2MoeExpertMLP(self.hidden_dim, inter, original.act_fn,
                                          device=gate_up.device, dtype=gate_up.dtype)
                mlp.gate_proj.weight.data = gate_up[e, :inter].clone().contiguous()
                mlp.up_proj.weight.data = gate_up[e, inter:].clone().contiguous()
                mlp.down_proj.weight.data = down[e].clone().contiguous()
                self.add_module(str(e), mlp)

        # Drop the fused tensors: otherwise source and copy are both alive
        # (about 1.2 GiB a layer on North-Mini). Removing the entries, rather
        # than leaving empty parameters, also keeps them out of any state dict.
        del gate_up, down
        for name in ("gate_up_proj", "down_proj"):
            if name in original._parameters:
                del original._parameters[name]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            # num_experts + 1 classes: upstream reserves index num_experts as
            # "no expert"; the loop below never visits it
            expert_mask = nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)

        for expert_idx in range(self.num_experts):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            expert = getattr(self, str(expert_idx))
            if self.calibrate_all_experts:
                expert_out = expert(hidden_states)[token_idx]
            elif len(token_idx) == 0:
                continue
            else:
                expert_out = expert(hidden_states[token_idx])
            if len(token_idx) > 0:
                expert_out = expert_out * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, expert_out.to(final_hidden_states.dtype))
        return final_hidden_states

"""Forward-hook gate wrapper and fractional gate folding for HuggingFace Lfm2ForCausalLM.

Supports three clean operating modes on any Lfm2ForCausalLM without modifying the
base HF model weights or state_dict keys:
  - "learned":    Samples hard-concrete gates once per forward pass (gradient-checkpointing safe).
  - "fixed_mask": Applies a fixed GateValues mask (0/1 or fractional) on every forward pass,
                  including direct calls to `model(...)` (e.g. inside lm-eval).
  - "disabled":   Passes through untouched.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from transformers import Lfm2ForCausalLM

from .config import LFM2ArchSpec
from .gates import HardConcreteConfig, LFM2GateModule
from .masks import GateValues

GateMode = Literal["learned", "fixed_mask", "disabled"]


@torch.no_grad()
def fold_gates_into_model(
    model: Lfm2ForCausalLM,
    gate_values: GateValues,
    spec: LFM2ArchSpec | None = None,
) -> None:
    """Fold fractional (or binary) gate values in-place into `w2` and `out_proj`.

    For each layer l:
      - Attention: self_attn.out_proj.weight[:, j*d_h:(j+1)*d_h] *= head[l][j] * op[l]
      - Conv:      conv.out_proj.weight[:, k]                    *= conv[l][k] * op[l]
      - MLP:       feed_forward.w2.weight[:, i]                  *= neuron[l][i] * mlp[l]

    After folding, replacing the fractional gates with their binary support mask
    (or removing gates entirely for inference) produces identical logits.
    """
    spec = spec or LFM2ArchSpec.from_model(model)

    for ls in spec.layers:
        l = ls.layer_idx
        layer = model.model.layers[l]

        if ls.is_attention:
            op_scale = gate_values.op[l].to(dtype=torch.float32)
            head_scale = (gate_values.head[l].to(dtype=torch.float32) * op_scale).repeat_interleave(ls.head_dim)
            w = layer.self_attn.out_proj.weight
            w.copy_((w.float() * head_scale.to(device=w.device).unsqueeze(0)).to(dtype=w.dtype))
        else:
            op_scale = gate_values.op[l].to(dtype=torch.float32)
            conv_scale = gate_values.conv[l].to(dtype=torch.float32) * op_scale
            w = layer.conv.out_proj.weight
            w.copy_((w.float() * conv_scale.to(device=w.device).unsqueeze(0)).to(dtype=w.dtype))

        mlp_scale = gate_values.mlp[l].to(dtype=torch.float32)
        neuron_scale = gate_values.neuron[l].to(dtype=torch.float32) * mlp_scale
        w2 = layer.feed_forward.w2.weight
        w2.copy_((w2.float() * neuron_scale.to(device=w2.device).unsqueeze(0)).to(dtype=w2.dtype))


class GatedLfm2Wrapper(nn.Module):
    """Attaches hard-concrete or fixed gates to an Lfm2ForCausalLM via forward hooks.

    Key design guarantees:
    - Samples all gates ONCE per forward pass (so gradient checkpointing recomputes with
      the exact same gate sample).
    - Casts gate values to activation dtype inside hooks while keeping `log_alpha` and
      parameter accounting strictly in fp32.
    - Keeps `model.state_dict()` untouched and compatible with HF `save_pretrained` / `lm-eval`.
    - Supports passing an explicit `gate_values` override to `forward(...)` (e.g., all-ones
      with `requires_grad=True` for Taylor/squared-gradient importance scoring).
    """

    def __init__(
        self,
        model: Lfm2ForCausalLM,
        mode: GateMode = "learned",
        gate_cfg: HardConcreteConfig | None = None,
        fixed_mask: GateValues | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.spec = LFM2ArchSpec.from_model(model)
        self.mode: GateMode = mode

        self.gates: LFM2GateModule | None = None
        if mode == "learned":
            self.gates = LFM2GateModule(self.spec, cfg=gate_cfg)
            device = next(model.parameters()).device
            self.gates.to(device=device)

        self._fixed_mask: GateValues | None = fixed_mask
        self._active_gates: GateValues | None = fixed_mask if mode == "fixed_mask" else None
        self._hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        self.remove_hooks()
        for ls in self.spec.layers:
            l = ls.layer_idx
            layer = self.model.model.layers[l]

            if ls.is_attention:
                head_dim = ls.head_dim

                def _make_attn_pre_hook(layer_idx: int, d_h: int):
                    def _hook(_module, args):
                        active = self._active_gates
                        if active is None:
                            return args
                        x = args[0]
                        z_head = active.head[layer_idx].to(device=x.device, dtype=x.dtype)
                        scale = z_head.repeat_interleave(d_h)
                        return (x * scale, *args[1:])

                    return _hook

                def _make_attn_out_hook(layer_idx: int):
                    def _hook(_module, _args, output):
                        active = self._active_gates
                        if active is None:
                            return output
                        attn_out, attn_weights = output
                        z_op = active.op[layer_idx].to(device=attn_out.device, dtype=attn_out.dtype)
                        return (attn_out * z_op, attn_weights)

                    return _hook

                self._hook_handles.append(
                    layer.self_attn.out_proj.register_forward_pre_hook(_make_attn_pre_hook(l, head_dim))
                )
                self._hook_handles.append(
                    layer.self_attn.register_forward_hook(_make_attn_out_hook(l))
                )
            else:

                def _make_conv_pre_hook(layer_idx: int):
                    def _hook(_module, args):
                        active = self._active_gates
                        if active is None:
                            return args
                        y = args[0]
                        z_conv = active.conv[layer_idx].to(device=y.device, dtype=y.dtype)
                        return (y * z_conv, *args[1:])

                    return _hook

                def _make_conv_out_hook(layer_idx: int):
                    def _hook(_module, _args, output):
                        active = self._active_gates
                        if active is None:
                            return output
                        z_op = active.op[layer_idx].to(device=output.device, dtype=output.dtype)
                        return output * z_op

                    return _hook

                self._hook_handles.append(
                    layer.conv.out_proj.register_forward_pre_hook(_make_conv_pre_hook(l))
                )
                self._hook_handles.append(
                    layer.conv.register_forward_hook(_make_conv_out_hook(l))
                )

            # MLP hooks (every layer)
            def _make_mlp_pre_hook(layer_idx: int):
                def _hook(_module, args):
                    active = self._active_gates
                    if active is None:
                        return args
                    act = args[0]
                    z_neuron = active.neuron[layer_idx].to(device=act.device, dtype=act.dtype)
                    return (act * z_neuron, *args[1:])

                return _hook

            def _make_mlp_out_hook(layer_idx: int):
                def _hook(_module, _args, output):
                    active = self._active_gates
                    if active is None:
                        return output
                    z_mlp = active.mlp[layer_idx].to(device=output.device, dtype=output.dtype)
                    return output * z_mlp

                return _hook

            self._hook_handles.append(
                layer.feed_forward.w2.register_forward_pre_hook(_make_mlp_pre_hook(l))
            )
            self._hook_handles.append(
                layer.feed_forward.register_forward_hook(_make_mlp_out_hook(l))
            )

    def remove_hooks(self) -> None:
        """Detach all forward hooks from the underlying HF model."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def set_mode(self, mode: GateMode) -> None:
        self.mode = mode
        if mode == "fixed_mask":
            self._active_gates = self._fixed_mask
        elif mode == "disabled":
            self._active_gates = None

    def set_fixed_mask(self, mask: GateValues) -> None:
        """Switch to `fixed_mask` mode using the provided GateValues."""
        self._fixed_mask = mask
        self.mode = "fixed_mask"
        self._active_gates = mask

    def clear_active_gates(self) -> None:
        """Release reference to the last sampled gate tensors (call after backward if desired)."""
        self._active_gates = self._fixed_mask if self.mode == "fixed_mask" else None

    @property
    def last_gates(self) -> GateValues | None:
        return self._active_gates

    def forward(
        self,
        *args,
        gate_values: GateValues | None = None,
        deterministic_gates: bool | None = None,
        **kwargs,
    ):
        """Run the wrapped Lfm2ForCausalLM with active gates."""
        if gate_values is not None:
            self._active_gates = gate_values
        elif self.mode == "learned":
            if self.gates is None:
                raise RuntimeError("GatedLfm2Wrapper is in 'learned' mode but `self.gates` is None.")
            self._active_gates = self.gates.sample_gates(deterministic=deterministic_gates)
        elif self.mode == "fixed_mask":
            if self._fixed_mask is None:
                raise RuntimeError("GatedLfm2Wrapper is in 'fixed_mask' mode but no mask is set.")
            self._active_gates = self._fixed_mask
        elif self.mode == "disabled":
            self._active_gates = None
        else:
            raise ValueError(f"Unknown gate mode: {self.mode}")

        return self.model(*args, **kwargs)

"""Physical structured pruning of Lfm2ForCausalLM (for verification and latency benchmarks).

Produces an independent, physically shrunk copy of an Lfm2ForCausalLM given a hard 0/1
GateValues mask. Handles all edge cases cleanly:
  - Ragged GQA (KV groups with 0, 1, or 2 alive query heads in the same layer)
  - Operator dropped (op=0 OR all heads/conv channels=0) -> removes operator + operator_norm
  - MLP dropped (mlp=0 OR all neurons=0) -> removes feed_forward + ffn_norm
  - Full layer dropped (both operator and MLP dropped) -> 0-parameter identity layer
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
import torch.nn as nn
from transformers import Lfm2ForCausalLM
from transformers.cache_utils import Cache
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.lfm2.modeling_lfm2 import (
    Lfm2Attention,
    Lfm2DecoderLayer,
    Lfm2MLP,
    Lfm2RMSNorm,
    Lfm2ShortConv,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from .config import LFM2ArchSpec
from .masks import GateValues


class DroppedLfm2DecoderLayer(GradientCheckpointingLayer):
    """Zero-parameter identity layer used when both operator and MLP are pruned."""

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return hidden_states


class PrunedLfm2Attention(nn.Module):
    """Physically pruned LFM2 GQA attention supporting ragged KV-group sharing."""

    def __init__(
        self,
        src: Lfm2Attention,
        alive_heads: torch.Tensor,
        group_size: int,
    ) -> None:
        super().__init__()
        self.config = src.config
        self.layer_idx = src.layer_idx
        self.head_dim = src.head_dim
        self.scaling = src.scaling
        self.is_causal = src.is_causal
        # We expand KV explicitly via q_to_kv_idx before attention_interface, so n_rep = 1.
        self.num_key_value_groups = 1

        alive_heads_list = [int(j) for j in alive_heads.tolist()]
        alive_kv_list = sorted({j // group_size for j in alive_heads_list})
        kv_old_to_new = {old_m: new_m for new_m, old_m in enumerate(alive_kv_list)}
        q_to_kv = [kv_old_to_new[j // group_size] for j in alive_heads_list]

        self.num_heads = len(alive_heads_list)
        self.num_kv_heads = len(alive_kv_list)
        self.register_buffer(
            "q_to_kv_idx",
            torch.tensor(q_to_kv, dtype=torch.long, device=src.q_proj.weight.device),
            persistent=False,
        )

        d_h = self.head_dim
        h = src.q_proj.in_features
        dtype = src.q_proj.weight.dtype
        device = src.q_proj.weight.device

        q_idx = torch.cat(
            [torch.arange(j * d_h, (j + 1) * d_h, dtype=torch.long, device=device) for j in alive_heads_list]
        )
        kv_idx = torch.cat(
            [torch.arange(m * d_h, (m + 1) * d_h, dtype=torch.long, device=device) for m in alive_kv_list]
        )

        self.q_proj = nn.Linear(h, self.num_heads * d_h, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(h, self.num_kv_heads * d_h, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(h, self.num_kv_heads * d_h, bias=False, device=device, dtype=dtype)
        self.out_proj = nn.Linear(self.num_heads * d_h, h, bias=False, device=device, dtype=dtype)

        with torch.no_grad():
            self.q_proj.weight.copy_(src.q_proj.weight.index_select(0, q_idx))
            self.k_proj.weight.copy_(src.k_proj.weight.index_select(0, kv_idx))
            self.v_proj.weight.copy_(src.v_proj.weight.index_select(0, kv_idx))
            self.out_proj.weight.copy_(src.out_proj.weight.index_select(1, q_idx))

        self.q_layernorm = copy.deepcopy(src.q_layernorm)
        self.k_layernorm = copy.deepcopy(src.k_layernorm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_layernorm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        key_states = self.k_layernorm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        key_expanded = key_states.index_select(1, self.q_to_kv_idx)
        value_expanded = value_states.index_select(1, self.q_to_kv_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_expanded,
            value_expanded,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        output = self.out_proj(attn_output)
        return output, attn_weights


def _prune_short_conv(src: Lfm2ShortConv, alive_channels: torch.Tensor) -> Lfm2ShortConv:
    """Return a physically pruned Lfm2ShortConv keeping `alive_channels`."""
    pruned = copy.deepcopy(src)
    device = src.in_proj.weight.device
    dtype = src.in_proj.weight.dtype
    h = src.in_proj.in_features
    l_c = src.conv.kernel_size[0]
    idx = alive_channels.to(device=device, dtype=torch.long)
    n_c = idx.numel()

    in_idx = torch.cat([idx, idx + h, idx + 2 * h])
    pruned.in_proj = nn.Linear(h, 3 * n_c, bias=False, device=device, dtype=dtype)
    pruned.conv = nn.Conv1d(
        in_channels=n_c,
        out_channels=n_c,
        kernel_size=l_c,
        groups=n_c,
        bias=False,
        padding=l_c - 1,
        device=device,
        dtype=dtype,
    )
    pruned.out_proj = nn.Linear(n_c, h, bias=False, device=device, dtype=dtype)

    with torch.no_grad():
        pruned.in_proj.weight.copy_(src.in_proj.weight.index_select(0, in_idx))
        pruned.conv.weight.copy_(src.conv.weight.index_select(0, idx))
        pruned.out_proj.weight.copy_(src.out_proj.weight.index_select(1, idx))

    return pruned


def _prune_mlp(src: Lfm2MLP, alive_neurons: torch.Tensor) -> Lfm2MLP:
    """Return a physically pruned Lfm2MLP keeping `alive_neurons`."""
    pruned = copy.deepcopy(src)
    device = src.w1.weight.device
    dtype = src.w1.weight.dtype
    h = src.w1.in_features
    idx = alive_neurons.to(device=device, dtype=torch.long)
    n_r = idx.numel()

    pruned.w1 = nn.Linear(h, n_r, bias=False, device=device, dtype=dtype)
    pruned.w3 = nn.Linear(h, n_r, bias=False, device=device, dtype=dtype)
    pruned.w2 = nn.Linear(n_r, h, bias=False, device=device, dtype=dtype)

    with torch.no_grad():
        pruned.w1.weight.copy_(src.w1.weight.index_select(0, idx))
        pruned.w3.weight.copy_(src.w3.weight.index_select(0, idx))
        pruned.w2.weight.copy_(src.w2.weight.index_select(1, idx))

    return pruned


class PrunedLfm2DecoderLayer(GradientCheckpointingLayer):
    """Physically pruned decoder layer supporting optional operator and/or optional MLP."""

    def __init__(
        self,
        is_attention_layer: bool,
        operator: nn.Module | None,
        operator_norm: Lfm2RMSNorm | None,
        feed_forward: Lfm2MLP | None,
        ffn_norm: Lfm2RMSNorm | None,
    ) -> None:
        super().__init__()
        self.is_attention_layer = is_attention_layer
        self.has_operator = operator is not None
        self.has_mlp = feed_forward is not None

        if self.has_operator:
            if is_attention_layer:
                self.self_attn = operator
            else:
                self.conv = operator
            self.operator_norm = operator_norm
        if self.has_mlp:
            self.feed_forward = feed_forward
            self.ffn_norm = ffn_norm

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if self.has_operator:
            residual = hidden_states
            normed = self.operator_norm(hidden_states)
            if self.is_attention_layer:
                op_out, _ = self.self_attn(
                    hidden_states=normed,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )
            else:
                op_out = self.conv(
                    hidden_states=normed,
                    cache=cache,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            hidden_states = op_out + residual

        if self.has_mlp:
            hidden_states = hidden_states + self.feed_forward(self.ffn_norm(hidden_states))

        return hidden_states


def physically_prune_model(
    model: Lfm2ForCausalLM,
    mask: GateValues,
    spec: LFM2ArchSpec | None = None,
) -> Lfm2ForCausalLM:
    """Return a physically pruned copy of `model` matching the hard 0/1 `mask`.

    Does not mutate `model`. Tied word embeddings remain tied on the returned copy.
    """
    spec = spec or LFM2ArchSpec.from_model(model)
    canon = mask.canonicalize_hard_mask()

    pruned = copy.deepcopy(model)
    # Ensure tied weights stay tied after deepcopy
    if pruned.config.tie_word_embeddings:
        pruned.tie_weights()

    new_layers = nn.ModuleList()
    for ls in spec.layers:
        l = ls.layer_idx
        src_layer: Lfm2DecoderLayer = model.model.layers[l]

        op_alive = bool(canon.op[l].item() > 0.5)
        mlp_alive = bool(canon.mlp[l].item() > 0.5)

        if not op_alive and not mlp_alive:
            new_layers.append(DroppedLfm2DecoderLayer())
            continue

        operator: nn.Module | None = None
        operator_norm: Lfm2RMSNorm | None = None
        if op_alive:
            operator_norm = copy.deepcopy(src_layer.operator_norm)
            if ls.is_attention:
                alive_heads = torch.nonzero(canon.head[l] > 0.5, as_tuple=False).squeeze(-1)
                operator = PrunedLfm2Attention(src_layer.self_attn, alive_heads, group_size=ls.group_size)
            else:
                alive_channels = torch.nonzero(canon.conv[l] > 0.5, as_tuple=False).squeeze(-1)
                operator = _prune_short_conv(src_layer.conv, alive_channels)

        feed_forward: Lfm2MLP | None = None
        ffn_norm: Lfm2RMSNorm | None = None
        if mlp_alive:
            ffn_norm = copy.deepcopy(src_layer.ffn_norm)
            alive_neurons = torch.nonzero(canon.neuron[l] > 0.5, as_tuple=False).squeeze(-1)
            feed_forward = _prune_mlp(src_layer.feed_forward, alive_neurons)

        new_layers.append(
            PrunedLfm2DecoderLayer(
                is_attention_layer=ls.is_attention,
                operator=operator,
                operator_norm=operator_norm,
                feed_forward=feed_forward,
                ffn_norm=ffn_norm,
            )
        )

    pruned.model.layers = new_layers
    # Ensure no forward hooks carried over if `model` was wrapped when passed in
    for mod in pruned.modules():
        mod._forward_hooks.clear()
        mod._forward_pre_hooks.clear()
    return pruned


def count_model_unique_params(model: nn.Module) -> int:
    """Count unique parameters in a model (counting tied weights once)."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += p.numel()
    return total


def count_model_prunable_params(model: Lfm2ForCausalLM) -> int:
    """Count parameters inside `model.model.layers` (all prunable parameters)."""
    return sum(p.numel() for p in model.model.layers.parameters())

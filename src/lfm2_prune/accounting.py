"""Exact hierarchical parameter accounting for LFM2 (soft expectations and hard 0/1 masks).

All computations run in fp32 (with fp64 intermediate for clamp-free log-products when
log_1m_* is not provided) to ensure exact integer counts on 0/1 masks and smooth,
NaN-free gradients during gate training.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import LFM2ArchSpec, LayerSpec
from .masks import GateValues


@dataclass
class ParamCountBreakdown:
    """Detailed parameter count breakdown across layer types and components."""

    total: torch.Tensor
    attn_total: torch.Tensor
    conv_total: torch.Tensor
    mlp_total: torch.Tensor
    per_layer_op: list[torch.Tensor]
    per_layer_mlp: list[torch.Tensor]


def _acc_dtype(device: torch.device, dtype: torch.dtype | None = None) -> torch.dtype:
    """Use float64 for exact integer parameter accumulation (>2^24 params) except on MPS."""
    if dtype is not None:
        return dtype
    return torch.float32 if device.type == "mps" else torch.float64


def _prob_any_alive(
    p: torch.Tensor,
    log_1m_p: torch.Tensor | None = None,
    dim: int | None = None,
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute A = 1 - prod(1 - p) accurately and differentiably.

    When `log_1m_p = log(1 - p)` is provided (e.g. via `F.logsigmoid(-logits)`),
    uses `-torch.expm1(log_1m_p.sum(dim))`, which is exact and NaN-free for all
    finite logits.

    Otherwise computes with `clamp(min=1e-300)` in float64 (or `1e-30` in float32) so:
    - All zeros -> exact 0.0
    - Any 1.0   -> exact 1.0
    - Interior  -> exact 1 - prod(1 - p).
    """
    dt = _acc_dtype(p.device, acc_dtype)
    if log_1m_p is not None:
        log_1m = log_1m_p.to(dt)
        log_all_off = log_1m.sum() if dim is None else log_1m.sum(dim=dim)
        return -torch.expm1(log_all_off)

    p_dt = p.to(dt)
    min_val = 1e-300 if dt == torch.float64 else 1e-30
    log_1m = torch.log((1.0 - p_dt).clamp(min=min_val))
    log_all_off = log_1m.sum() if dim is None else log_1m.sum(dim=dim)
    return -torch.expm1(log_all_off)


def count_layer_attn_params(
    p_op: torch.Tensor,
    q: torch.Tensor,
    ls: LayerSpec,
    log_1m_q: torch.Tensor | None = None,
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Expected or exact parameter count for one GQA attention operator + operator_norm.

    E_attn = P_op * [ 2*h*d_h * (sum_j q_j + sum_m g_m) + A_q * (h + 2*d_h) ]
    where g_m = 1 - prod_{j in group m} (1 - q_j) and A_q = 1 - prod_j (1 - q_j).
    """
    dt = _acc_dtype(q.device, acc_dtype)
    h = ls.hidden_size
    d_h = ls.head_dim
    q_f = q.to(dt)
    p_op_f = p_op.to(dt)

    q_groups = q_f.view(ls.num_kv_heads, ls.group_size)
    log_1m_groups = log_1m_q.view(ls.num_kv_heads, ls.group_size) if log_1m_q is not None else None
    g_m = _prob_any_alive(q_groups, log_1m_groups, dim=-1, acc_dtype=dt)  # (num_kv_heads,)
    a_q = _prob_any_alive(q_f, log_1m_q, dim=None, acc_dtype=dt)

    proj_params = float(2 * h * d_h) * (q_f.sum() + g_m.sum())
    norm_params = a_q * float(h + 2 * d_h)
    return p_op_f * (proj_params + norm_params)


def count_layer_conv_params(
    p_op: torch.Tensor,
    c: torch.Tensor,
    ls: LayerSpec,
    log_1m_c: torch.Tensor | None = None,
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Expected or exact parameter count for one short-conv operator + operator_norm.

    E_conv = P_op * [ (4h + L_c) * sum_k c_k + A_c * h ]
    """
    dt = _acc_dtype(c.device, acc_dtype)
    h = ls.hidden_size
    l_c = ls.conv_kernel_size
    c_f = c.to(dt)
    p_op_f = p_op.to(dt)

    a_c = _prob_any_alive(c_f, log_1m_c, dim=None, acc_dtype=dt)
    return p_op_f * (float(4 * h + l_c) * c_f.sum() + a_c * float(h))


def count_layer_mlp_params(
    p_mlp: torch.Tensor,
    r: torch.Tensor,
    ls: LayerSpec,
    log_1m_r: torch.Tensor | None = None,
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Expected or exact parameter count for one SwiGLU MLP + ffn_norm.

    E_mlp = P_mlp * [ 3h * sum_i r_i + A_r * h ]
    """
    dt = _acc_dtype(r.device, acc_dtype)
    h = ls.hidden_size
    r_f = r.to(dt)
    p_mlp_f = p_mlp.to(dt)

    a_r = _prob_any_alive(r_f, log_1m_r, dim=None, acc_dtype=dt)
    return p_mlp_f * (float(3 * h) * r_f.sum() + a_r * float(h))


def count_params_breakdown(
    gates: GateValues,
    spec: LFM2ArchSpec,
    acc_dtype: torch.dtype | None = None,
) -> ParamCountBreakdown:
    """Compute expected (for soft probabilities) or exact (for 0/1 masks) prunable
    parameter count, broken down by component and layer.
    """
    device = gates.op.device
    dt = _acc_dtype(device, acc_dtype)
    attn_total = torch.zeros((), device=device, dtype=dt)
    conv_total = torch.zeros((), device=device, dtype=dt)
    mlp_total = torch.zeros((), device=device, dtype=dt)
    per_layer_op: list[torch.Tensor] = []
    per_layer_mlp: list[torch.Tensor] = []

    for ls in spec.layers:
        idx = ls.layer_idx
        if ls.is_attention:
            log_1m_q = gates.log_1m_head[idx] if gates.log_1m_head is not None else None
            op_count = count_layer_attn_params(gates.op[idx], gates.head[idx], ls, log_1m_q, acc_dtype=dt)
            attn_total = attn_total + op_count
        else:
            log_1m_c = gates.log_1m_conv[idx] if gates.log_1m_conv is not None else None
            op_count = count_layer_conv_params(gates.op[idx], gates.conv[idx], ls, log_1m_c, acc_dtype=dt)
            conv_total = conv_total + op_count

        log_1m_r = gates.log_1m_neuron[idx] if gates.log_1m_neuron is not None else None
        mlp_count = count_layer_mlp_params(gates.mlp[idx], gates.neuron[idx], ls, log_1m_r, acc_dtype=dt)
        mlp_total = mlp_total + mlp_count

        per_layer_op.append(op_count)
        per_layer_mlp.append(mlp_count)

    total = attn_total + conv_total + mlp_total
    return ParamCountBreakdown(
        total=total,
        attn_total=attn_total,
        conv_total=conv_total,
        mlp_total=mlp_total,
        per_layer_op=per_layer_op,
        per_layer_mlp=per_layer_mlp,
    )


def count_params(
    gates: GateValues,
    spec: LFM2ArchSpec,
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute the scalar expected/exact prunable parameter count."""
    return count_params_breakdown(gates, spec, acc_dtype=acc_dtype).total


def total_prunable_params(spec: LFM2ArchSpec) -> int:
    """Exact prunable parameter count of the unpruned model."""
    total = 0
    for ls in spec.layers:
        h = ls.hidden_size
        if ls.is_attention:
            total += 2 * h * ls.head_dim * (ls.num_heads + ls.num_kv_heads) + (h + 2 * ls.head_dim)
        else:
            total += (4 * h + ls.conv_kernel_size) * ls.conv_channels + h
        total += 3 * h * ls.intermediate_size + h
    return total


def count_exact_int(mask: GateValues, spec: LFM2ArchSpec) -> int:
    """Exact integer prunable parameter count for a 0/1 mask (pure integer math)."""
    total = 0
    for ls in spec.layers:
        idx = ls.layer_idx
        h = ls.hidden_size
        op_on = bool(mask.op[idx].item() > 0.5)
        if op_on:
            if ls.is_attention:
                q_alive = mask.head[idx] > 0.5
                n_q = int(q_alive.sum().item())
                if n_q > 0:
                    n_kv = int(q_alive.view(ls.num_kv_heads, ls.group_size).any(dim=-1).sum().item())
                    total += 2 * h * ls.head_dim * (n_q + n_kv) + (h + 2 * ls.head_dim)
            else:
                n_c = int((mask.conv[idx] > 0.5).sum().item())
                if n_c > 0:
                    total += (4 * h + ls.conv_kernel_size) * n_c + h

        mlp_on = bool(mask.mlp[idx].item() > 0.5)
        if mlp_on:
            n_r = int((mask.neuron[idx] > 0.5).sum().item())
            if n_r > 0:
                total += 3 * h * n_r + h
    return total

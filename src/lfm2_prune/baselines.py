"""Baseline pruning methods for LFM2: squared-gradient importance (R4, R5, R7)
and ShortGPT Block Influence layer dropping (R6).
"""

from __future__ import annotations

import heapq
import math
from typing import Iterable, Literal

import torch
import torch.nn.functional as F
from transformers import Lfm2ForCausalLM

from .accounting import count_exact_int, total_prunable_params
from .config import LFM2ArchSpec, LayerSpec
from .losses import chunked_ce_kl_loss
from .masks import GateValues
from .wrapper import GatedLfm2Wrapper


def forward_hidden_states(
    wrapper: GatedLfm2Wrapper,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    gate_values: GateValues | None = None,
    deterministic_gates: bool | None = None,
) -> torch.Tensor:
    """Run wrapped LFM2 backbone and return `last_hidden_state` without materializing logits.

    Applies the exact same gate selection logic as `GatedLfm2Wrapper.forward`,
    invoking `wrapper.model.model(...)` directly so `lm_head` is deferred to
    `chunked_ce_kl_loss`.
    """
    if gate_values is not None:
        wrapper._active_gates = gate_values
    elif wrapper.mode == "learned":
        if wrapper.gates is None:
            raise RuntimeError("GatedLfm2Wrapper is in 'learned' mode but `self.gates` is None.")
        wrapper._active_gates = wrapper.gates.sample_gates(deterministic=deterministic_gates)
    elif wrapper.mode == "fixed_mask":
        if wrapper._fixed_mask is None:
            raise RuntimeError("GatedLfm2Wrapper is in 'fixed_mask' mode but no mask is set.")
        wrapper._active_gates = wrapper._fixed_mask
    elif wrapper.mode == "disabled":
        wrapper._active_gates = None
    else:
        raise ValueError(f"Unknown gate mode: {wrapper.mode}")

    outputs = wrapper.model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    return outputs.last_hidden_state


def compute_gate_importance(
    model: Lfm2ForCausalLM,
    dataloader: Iterable[dict[str, torch.Tensor]],
    num_tokens: int,
    device: torch.device | str,
    kl_teacher: Lfm2ForCausalLM | None = None,
    ce_weight: float = 1.0,
    kl_weight: float | None = None,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    amp_dtype: torch.dtype | None = None,
) -> GateValues:
    """Compute squared-gradient importance scores for every LFM2 gate.

    Sets all gates to 1 with `requires_grad=True`, runs forward + backward over
    calibration batches until at least `num_tokens` tokens are processed, and
    accumulates the mean squared gradient `(grad ** 2).mean()` across batches.
    """
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")

    dev = torch.device(device)
    spec = LFM2ArchSpec.from_model(model)
    eff_kl_weight = (1.0 if kl_teacher is not None else 0.0) if kl_weight is None else kl_weight

    # Save and temporarily freeze model parameter grads so we only compute gate grads
    orig_req_grad = [p.requires_grad for p in model.parameters()]
    was_training = model.training
    wrapper = GatedLfm2Wrapper(model, mode="disabled")

    op_acc = torch.zeros(spec.num_layers, dtype=torch.float64, device=dev)
    mlp_acc = torch.zeros(spec.num_layers, dtype=torch.float64, device=dev)
    head_acc = {
        ls.layer_idx: torch.zeros(ls.num_heads, dtype=torch.float64, device=dev)
        for ls in spec.layers
        if ls.is_attention
    }
    conv_acc = {
        ls.layer_idx: torch.zeros(ls.conv_channels, dtype=torch.float64, device=dev)
        for ls in spec.layers
        if not ls.is_attention
    }
    neuron_acc = {
        ls.layer_idx: torch.zeros(ls.intermediate_size, dtype=torch.float64, device=dev)
        for ls in spec.layers
    }

    tokens_seen = 0
    num_batches = 0
    use_amp = amp_dtype is not None and dev.type in ("cuda", "cpu", "mps")

    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if kl_teacher is not None:
            kl_teacher.eval()
            for p in kl_teacher.parameters():
                p.requires_grad_(False)

        for batch in dataloader:
            if tokens_seen >= num_tokens:
                break

            input_ids = batch["input_ids"].to(device=dev, non_blocking=True)
            labels = batch.get("labels", input_ids).to(device=dev, non_blocking=True)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device=dev, non_blocking=True)

            gates = GateValues.ones(spec, device=dev, dtype=torch.float32, requires_grad=True)

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                s_hidden = forward_hidden_states(
                    wrapper,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    gate_values=gates,
                )
                if kl_teacher is not None and eff_kl_weight != 0.0:
                    with torch.no_grad():
                        t_hidden = kl_teacher.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        ).last_hidden_state
                else:
                    t_hidden = None

            loss_out = chunked_ce_kl_loss(
                student_hidden=s_hidden,
                teacher_hidden=t_hidden,
                student_lm_head=model.lm_head,
                teacher_lm_head=kl_teacher.lm_head if kl_teacher is not None else None,
                labels=labels,
                ce_weight=ce_weight,
                kl_weight=eff_kl_weight,
                temperature=temperature,
                chunk_size=chunk_size,
            )
            loss_out.total.backward()
            wrapper.clear_active_gates()

            with torch.no_grad():
                if gates.op.grad is not None:
                    op_acc += gates.op.grad.detach().to(torch.float64).pow(2)
                if gates.mlp.grad is not None:
                    mlp_acc += gates.mlp.grad.detach().to(torch.float64).pow(2)
                for l, g in gates.head.items():
                    if g.grad is not None:
                        head_acc[l] += g.grad.detach().to(torch.float64).pow(2)
                for l, g in gates.conv.items():
                    if g.grad is not None:
                        conv_acc[l] += g.grad.detach().to(torch.float64).pow(2)
                for l, g in gates.neuron.items():
                    if g.grad is not None:
                        neuron_acc[l] += g.grad.detach().to(torch.float64).pow(2)

            tokens_seen += int(input_ids.numel())
            num_batches += 1
    finally:
        wrapper.remove_hooks()
        for p, rg in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(rg)
        model.train(was_training)

    if num_batches == 0:
        raise ValueError("Calibration dataloader yielded zero batches.")

    denom = float(num_batches)
    return GateValues(
        op=(op_acc / denom).to(torch.float32).cpu(),
        mlp=(mlp_acc / denom).to(torch.float32).cpu(),
        head={l: (t / denom).to(torch.float32).cpu() for l, t in head_acc.items()},
        conv={l: (t / denom).to(torch.float32).cpu() for l, t in conv_acc.items()},
        neuron={l: (t / denom).to(torch.float32).cpu() for l, t in neuron_acc.items()},
        metadata={
            "method": "squared_grad_importance",
            "num_tokens": tokens_seen,
            "num_batches": num_batches,
            "used_kl_teacher": kl_teacher is not None and eff_kl_weight != 0.0,
        },
    )


def _head_marginal_cost(ls: LayerSpec, group_alive_count: int, layer_alive_count: int) -> int:
    """Exact marginal parameter savings of pruning one alive query head."""
    cost = 2 * ls.hidden_size * ls.head_dim
    if group_alive_count == 1:
        cost += 2 * ls.hidden_size * ls.head_dim  # KV group dies too
    if layer_alive_count == 1:
        cost += ls.hidden_size + 2 * ls.head_dim  # operator_norm + QK-norms die too
    return cost


def _conv_marginal_cost(ls: LayerSpec, layer_alive_count: int) -> int:
    """Exact marginal parameter savings of pruning one alive conv channel."""
    cost = 4 * ls.hidden_size + ls.conv_kernel_size
    if layer_alive_count == 1:
        cost += ls.hidden_size  # operator_norm dies too
    return cost


def _neuron_marginal_cost(ls: LayerSpec, layer_alive_count: int) -> int:
    """Exact marginal parameter savings of pruning one alive MLP neuron."""
    cost = 3 * ls.hidden_size
    if layer_alive_count == 1:
        cost += ls.hidden_size  # ffn_norm dies too
    return cost


def build_global_importance_mask(
    spec: LFM2ArchSpec,
    importance: GateValues,
    target_kept_fraction: float = 0.5,
) -> GateValues:
    """R4: Global importance-per-parameter leaf ranking with exact GQA marginal costs.

    Divides each leaf unit's importance score by its exact marginal parameter cost
    (updating a sibling query head's cost from `2*h*d_h` to `4*h*d_h` as soon as
    its KV group drops to 1 alive head, and accounting for norm removal when the
    last unit in a block dies), and greedily removes the lowest score-per-param
    unit until `count_exact_int(mask, spec) <= floor(target_kept_fraction * total_prunable)`.
    """
    total_prunable = total_prunable_params(spec)
    target_params = int(math.floor(target_kept_fraction * total_prunable))

    if target_params >= total_prunable:
        mask = GateValues.ones(spec)
        mask.metadata = {
            "method": "R4_global_importance",
            "target_kept_fraction": target_kept_fraction,
            "target_params": target_params,
            "achieved_params": total_prunable,
            "achieved_kept_fraction": 1.0,
            "total_prunable_params": total_prunable,
        }
        return mask

    if target_params <= 0:
        mask = GateValues.zeros(spec)
        mask.metadata = {
            "method": "R4_global_importance",
            "target_kept_fraction": target_kept_fraction,
            "target_params": target_params,
            "achieved_params": 0,
            "achieved_kept_fraction": 0.0,
            "total_prunable_params": total_prunable,
        }
        return mask

    op_alive = [True] * spec.num_layers
    mlp_alive = [True] * spec.num_layers
    head_alive = {ls.layer_idx: [True] * ls.num_heads for ls in spec.layers if ls.is_attention}
    conv_alive = {ls.layer_idx: [True] * ls.conv_channels for ls in spec.layers if not ls.is_attention}
    neuron_alive = {ls.layer_idx: [True] * ls.intermediate_size for ls in spec.layers}

    head_scores = {ls.layer_idx: importance.head[ls.layer_idx].detach().cpu().tolist() for ls in spec.layers if ls.is_attention}
    conv_scores = {ls.layer_idx: importance.conv[ls.layer_idx].detach().cpu().tolist() for ls in spec.layers if not ls.is_attention}
    neuron_scores = {ls.layer_idx: importance.neuron[ls.layer_idx].detach().cpu().tolist() for ls in spec.layers}

    alive_neurons = [ls.intermediate_size for ls in spec.layers]
    alive_conv = {ls.layer_idx: ls.conv_channels for ls in spec.layers if not ls.is_attention}
    alive_heads = {ls.layer_idx: ls.num_heads for ls in spec.layers if ls.is_attention}
    alive_kv_groups = {
        ls.layer_idx: [ls.group_size] * ls.num_kv_heads
        for ls in spec.layers
        if ls.is_attention
    }

    # Min-heap of (score / cost, kind, layer_idx, unit_idx, pushed_cost)
    heap: list[tuple[float, str, int, int, int]] = []

    for ls in spec.layers:
        l = ls.layer_idx
        if ls.is_attention:
            for j in range(ls.num_heads):
                m = j // ls.group_size
                cost = _head_marginal_cost(ls, alive_kv_groups[l][m], alive_heads[l])
                heap.append((head_scores[l][j] / float(cost), "head", l, j, cost))
        else:
            cost = _conv_marginal_cost(ls, alive_conv[l])
            inv_cost = 1.0 / float(cost)
            for k in range(ls.conv_channels):
                heap.append((conv_scores[l][k] * inv_cost, "conv", l, k, cost))

        n_cost = _neuron_marginal_cost(ls, alive_neurons[l])
        inv_n_cost = 1.0 / float(n_cost)
        for i in range(ls.intermediate_size):
            heap.append((neuron_scores[l][i] * inv_n_cost, "neuron", l, i, n_cost))

    heapq.heapify(heap)
    running = total_prunable

    while running > target_params and heap:
        _, kind, l, u, pushed_cost = heapq.heappop(heap)
        ls = spec.layers[l]

        if kind == "neuron":
            if not neuron_alive[l][u]:
                continue
            cur_cost = _neuron_marginal_cost(ls, alive_neurons[l])
            if cur_cost != pushed_cost:
                heapq.heappush(heap, (neuron_scores[l][u] / float(cur_cost), "neuron", l, u, cur_cost))
                continue

            neuron_alive[l][u] = False
            running -= cur_cost
            alive_neurons[l] -= 1
            if alive_neurons[l] == 0:
                mlp_alive[l] = False
            elif alive_neurons[l] == 1:
                for i_rem, is_on in enumerate(neuron_alive[l]):
                    if is_on:
                        new_cost = _neuron_marginal_cost(ls, 1)
                        heapq.heappush(
                            heap,
                            (neuron_scores[l][i_rem] / float(new_cost), "neuron", l, i_rem, new_cost),
                        )
                        break

        elif kind == "conv":
            if not conv_alive[l][u]:
                continue
            cur_cost = _conv_marginal_cost(ls, alive_conv[l])
            if cur_cost != pushed_cost:
                heapq.heappush(heap, (conv_scores[l][u] / float(cur_cost), "conv", l, u, cur_cost))
                continue

            conv_alive[l][u] = False
            running -= cur_cost
            alive_conv[l] -= 1
            if alive_conv[l] == 0:
                op_alive[l] = False
            elif alive_conv[l] == 1:
                for k_rem, is_on in enumerate(conv_alive[l]):
                    if is_on:
                        new_cost = _conv_marginal_cost(ls, 1)
                        heapq.heappush(
                            heap,
                            (conv_scores[l][k_rem] / float(new_cost), "conv", l, k_rem, new_cost),
                        )
                        break

        elif kind == "head":
            if not head_alive[l][u]:
                continue
            m = u // ls.group_size
            cur_cost = _head_marginal_cost(ls, alive_kv_groups[l][m], alive_heads[l])
            if cur_cost != pushed_cost:
                heapq.heappush(heap, (head_scores[l][u] / float(cur_cost), "head", l, u, cur_cost))
                continue

            head_alive[l][u] = False
            running -= cur_cost
            alive_kv_groups[l][m] -= 1
            alive_heads[l] -= 1

            if alive_heads[l] == 0:
                op_alive[l] = False
            else:
                # If this KV group dropped to 1 surviving head, re-rank that sibling immediately
                if alive_kv_groups[l][m] == 1:
                    g_start = m * ls.group_size
                    for j_sib in range(g_start, g_start + ls.group_size):
                        if head_alive[l][j_sib]:
                            new_cost = _head_marginal_cost(ls, 1, alive_heads[l])
                            heapq.heappush(
                                heap,
                                (head_scores[l][j_sib] / float(new_cost), "head", l, j_sib, new_cost),
                            )
                            break
                # If the whole attention layer dropped to 1 surviving head, re-rank it too
                if alive_heads[l] == 1:
                    for j_last, is_on in enumerate(head_alive[l]):
                        if is_on:
                            m_last = j_last // ls.group_size
                            new_cost = _head_marginal_cost(ls, alive_kv_groups[l][m_last], 1)
                            heapq.heappush(
                                heap,
                                (head_scores[l][j_last] / float(new_cost), "head", l, j_last, new_cost),
                            )
                            break

    mask = GateValues(
        op=torch.tensor(op_alive, dtype=torch.float32),
        mlp=torch.tensor(mlp_alive, dtype=torch.float32),
        head={k: torch.tensor(v, dtype=torch.float32) for k, v in head_alive.items()},
        conv={k: torch.tensor(v, dtype=torch.float32) for k, v in conv_alive.items()},
        neuron={k: torch.tensor(v, dtype=torch.float32) for k, v in neuron_alive.items()},
    ).canonicalize_hard_mask()

    verified = count_exact_int(mask, spec)
    if verified != running:
        raise RuntimeError(f"R4 incremental count mismatch: running={running} vs exact={verified}")

    mask.metadata = {
        "method": "R4_global_importance",
        "target_kept_fraction": target_kept_fraction,
        "target_params": target_params,
        "achieved_params": verified,
        "achieved_kept_fraction": verified / float(total_prunable),
        "total_prunable_params": total_prunable,
    }
    return mask


def build_uniform_importance_mask(
    spec: LFM2ArchSpec,
    importance: GateValues,
    target_kept_fraction: float = 0.5,
) -> GateValues:
    """R5: Uniform per-layer keep fraction using squared-gradient importance scores.

    For every layer:
    - MLP neurons: keep top `round(f * intermediate_size)` neurons (2304 at 50% on 350M).
    - Conv channels: keep top `round(f * conv_channels)` channels (512 at 50% on 350M).
    - Attention heads: select top `round(f * num_kv_heads)` complete KV groups ranked
      by the sum of their query heads' scores (4 KV groups = 8 query heads at 50% on 350M).
    """
    f = float(target_kept_fraction)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"target_kept_fraction must be in [0, 1], got {f}")

    total_prunable = total_prunable_params(spec)
    op = torch.zeros(spec.num_layers, dtype=torch.float32)
    mlp = torch.zeros(spec.num_layers, dtype=torch.float32)
    head: dict[int, torch.Tensor] = {}
    conv: dict[int, torch.Tensor] = {}
    neuron: dict[int, torch.Tensor] = {}

    for ls in spec.layers:
        l = ls.layer_idx

        # MLP neurons
        k_neurons = max(0, min(ls.intermediate_size, int(round(f * ls.intermediate_size))))
        n_mask = torch.zeros(ls.intermediate_size, dtype=torch.float32)
        if k_neurons > 0:
            top_idx = torch.topk(importance.neuron[l].detach().cpu().float(), k_neurons, largest=True).indices
            n_mask[top_idx] = 1.0
            mlp[l] = 1.0
        neuron[l] = n_mask

        # Operator (Attention or Conv)
        if ls.is_attention:
            k_kv = max(0, min(ls.num_kv_heads, int(round(f * ls.num_kv_heads))))
            h_mask = torch.zeros(ls.num_heads, dtype=torch.float32)
            if k_kv > 0:
                scores_grouped = importance.head[l].detach().cpu().float().view(ls.num_kv_heads, ls.group_size)
                group_scores = scores_grouped.sum(dim=-1)
                top_groups = torch.topk(group_scores, k_kv, largest=True).indices
                for g in top_groups.tolist():
                    h_mask[g * ls.group_size : (g + 1) * ls.group_size] = 1.0
                op[l] = 1.0
            head[l] = h_mask
        else:
            k_conv = max(0, min(ls.conv_channels, int(round(f * ls.conv_channels))))
            c_mask = torch.zeros(ls.conv_channels, dtype=torch.float32)
            if k_conv > 0:
                top_idx = torch.topk(importance.conv[l].detach().cpu().float(), k_conv, largest=True).indices
                c_mask[top_idx] = 1.0
                op[l] = 1.0
            conv[l] = c_mask

    mask = GateValues(op=op, mlp=mlp, head=head, conv=conv, neuron=neuron).canonicalize_hard_mask()
    achieved = count_exact_int(mask, spec)
    mask.metadata = {
        "method": "R5_uniform_importance",
        "target_kept_fraction": f,
        "target_params": int(math.floor(f * total_prunable)),
        "achieved_params": achieved,
        "achieved_kept_fraction": achieved / float(total_prunable),
        "total_prunable_params": total_prunable,
    }
    return mask


@torch.no_grad()
def compute_block_influence(
    model: Lfm2ForCausalLM,
    dataloader: Iterable[dict[str, torch.Tensor]],
    num_tokens: int,
    device: torch.device | str,
    amp_dtype: torch.dtype | None = None,
) -> list[float]:
    """Compute ShortGPT Block Influence per decoder layer over calibration tokens.

    `BI_l = 1 - mean_t cosine_similarity(x_in[t], x_out[t])` in fp32.
    """
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")

    dev = torch.device(device)
    num_layers = len(model.model.layers)
    cos_sums = [0.0] * num_layers
    tok_counts = [0] * num_layers
    active_attn_mask: list[torch.Tensor | None] = [None]

    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_idx: int):
        def _hook(_module, args, kwargs, output):
            x_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
            x_out = output[0] if isinstance(output, tuple) else output
            cos = F.cosine_similarity(x_in.float(), x_out.float(), dim=-1, eps=1e-8)
            am = active_attn_mask[0]
            if am is not None:
                valid = am.to(device=cos.device, dtype=torch.bool)
                cos = cos[valid]
            cos_sums[layer_idx] += float(cos.sum().item())
            tok_counts[layer_idx] += int(cos.numel())

        return _hook

    was_training = model.training
    use_amp = amp_dtype is not None and dev.type in ("cuda", "cpu", "mps")
    tokens_seen = 0

    try:
        model.eval()
        for l, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_hook(_make_hook(l), with_kwargs=True))

        for batch in dataloader:
            if tokens_seen >= num_tokens:
                break
            input_ids = batch["input_ids"].to(device=dev, non_blocking=True)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device=dev, non_blocking=True)
            active_attn_mask[0] = attention_mask

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                model.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            tokens_seen += int(input_ids.numel())
    finally:
        active_attn_mask[0] = None
        for h in handles:
            h.remove()
        model.train(was_training)

    if any(c == 0 for c in tok_counts):
        raise ValueError("Calibration dataloader yielded zero tokens for Block Influence.")

    return [1.0 - (cos_sums[l] / float(tok_counts[l])) for l in range(num_layers)]


def _full_layer_prunable_params(ls: LayerSpec) -> int:
    h = ls.hidden_size
    if ls.is_attention:
        op_params = 2 * h * ls.head_dim * (ls.num_heads + ls.num_kv_heads) + (h + 2 * ls.head_dim)
    else:
        op_params = (4 * h + ls.conv_kernel_size) * ls.conv_channels + h
    mlp_params = 3 * h * ls.intermediate_size + h
    return op_params + mlp_params


def build_layer_drop_mask(
    spec: LFM2ArchSpec,
    block_influence: list[float] | tuple[float, ...],
    target_kept_fraction: float = 0.5,
    mode: Literal["leq", "closest"] = "leq",
) -> GateValues:
    """R6: ShortGPT whole-layer dropping (`op[l]=0, mlp[l]=0`) by ascending Block Influence.

    - `mode="leq"` (default): drop lowest-BI layers until `achieved_params <= floor(target * total)`.
    - `mode="closest"`: drop a prefix of lowest-BI layers whose remaining params are
      closest to `floor(target * total)` (breaking ties in favor of `<= target`).
    """
    if len(block_influence) != spec.num_layers:
        raise ValueError(
            f"Expected {spec.num_layers} Block Influence scores, got {len(block_influence)}"
        )
    if mode not in ("leq", "closest"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'leq' or 'closest'")

    total_prunable = total_prunable_params(spec)
    target_params = int(math.floor(target_kept_fraction * total_prunable))
    layer_costs = [_full_layer_prunable_params(ls) for ls in spec.layers]

    # Ascending by Block Influence (most redundant layers dropped first)
    order = sorted(range(spec.num_layers), key=lambda l: (float(block_influence[l]), l))

    if mode == "leq":
        running = total_prunable
        dropped: list[int] = []
        for l in order:
            if running <= target_params:
                break
            dropped.append(l)
            running -= layer_costs[l]
    else:
        best_k = 0
        best_diff = abs(total_prunable - target_params)
        best_running = total_prunable
        running = total_prunable
        for k, l in enumerate(order, start=1):
            running -= layer_costs[l]
            diff = abs(running - target_params)
            if diff < best_diff or (diff == best_diff and running <= target_params and best_running > target_params):
                best_diff = diff
                best_k = k
                best_running = running
        dropped = order[:best_k]

    mask = GateValues.ones(spec)
    for l in dropped:
        mask.op[l] = 0.0
        mask.mlp[l] = 0.0
    mask = mask.canonicalize_hard_mask()

    achieved = count_exact_int(mask, spec)
    mask.metadata = {
        "method": "R6_layer_drop",
        "mode": mode,
        "target_kept_fraction": target_kept_fraction,
        "target_params": target_params,
        "achieved_params": achieved,
        "achieved_kept_fraction": achieved / float(total_prunable),
        "total_prunable_params": total_prunable,
        "num_dropped_layers": len(dropped),
        "dropped_layers": dropped,
        "block_influence": [float(x) for x in block_influence],
    }
    return mask


def _select_heads_exact_kv_groups(
    scores: torch.Tensor,
    num_kv_heads: int,
    group_size: int,
    target_heads: int,
    target_kv_groups: int,
) -> torch.Tensor:
    """Select `target_heads` query heads spanning exact `target_kv_groups` KV groups
    with maximum total importance score (exact DP over KV groups).
    """
    num_heads = num_kv_heads * group_size
    out = torch.zeros(num_heads, dtype=torch.float32)
    if target_heads == 0 or target_kv_groups == 0:
        return out

    scores_cpu = scores.detach().cpu().float().tolist()
    # Pre-sort heads descending inside each KV group
    group_sorted: list[list[tuple[float, int]]] = []
    group_prefix_sums: list[list[float]] = []
    for m in range(num_kv_heads):
        g_items = sorted(
            [(scores_cpu[m * group_size + r], m * group_size + r) for r in range(group_size)],
            key=lambda x: x[0],
            reverse=True,
        )
        group_sorted.append(g_items)
        ps = [0.0]
        for s, _ in g_items:
            ps.append(ps[-1] + s)
        group_prefix_sums.append(ps)

    neg_inf = float("-inf")
    # dp[m][k][q] = max score using first m groups, k active groups, q total heads
    dp = [
        [[neg_inf] * (target_heads + 1) for _ in range(target_kv_groups + 1)]
        for _ in range(num_kv_heads + 1)
    ]
    choice = [
        [[-1] * (target_heads + 1) for _ in range(target_kv_groups + 1)]
        for _ in range(num_kv_heads + 1)
    ]
    dp[0][0][0] = 0.0

    for m in range(num_kv_heads):
        ps = group_prefix_sums[m]
        for k in range(min(m, target_kv_groups) + 1):
            for q in range(min(m * group_size, target_heads) + 1):
                base = dp[m][k][q]
                if base == neg_inf:
                    continue
                # Option c = 0 (skip group m)
                if base > dp[m + 1][k][q]:
                    dp[m + 1][k][q] = base
                    choice[m + 1][k][q] = 0
                # Option c in 1..group_size (activate group m with its top c heads)
                if k + 1 <= target_kv_groups:
                    max_c = min(group_size, target_heads - q)
                    for c in range(1, max_c + 1):
                        cand = base + ps[c]
                        if cand > dp[m + 1][k + 1][q + c]:
                            dp[m + 1][k + 1][q + c] = cand
                            choice[m + 1][k + 1][q + c] = c

    if dp[num_kv_heads][target_kv_groups][target_heads] == neg_inf:
        raise RuntimeError(
            f"Infeasible head/KV-group target: heads={target_heads}, kv_groups={target_kv_groups}"
        )

    # Backtrack chosen head counts per group
    k = target_kv_groups
    q = target_heads
    for m in range(num_kv_heads, 0, -1):
        c = choice[m][k][q]
        if c > 0:
            for idx_in_g in range(c):
                _, head_idx = group_sorted[m - 1][idx_in_g]
                out[head_idx] = 1.0
            k -= 1
            q -= c

    return out


def build_learned_shape_importance_mask(
    spec: LFM2ArchSpec,
    r2_mask: GateValues,
    importance: GateValues,
) -> GateValues:
    """R7: Keep the exact per-layer survival counts of an R2 learned mask while
    selecting the top-importance units within each layer.

    Preserves per-layer `(op_on, mlp_on, n_heads, n_kv_groups, n_conv, n_neurons)`
    so the exact parameter count matches R2 down to the single parameter.
    """
    r2 = r2_mask.canonicalize_hard_mask()
    total_prunable = total_prunable_params(spec)

    op = torch.zeros(spec.num_layers, dtype=torch.float32)
    mlp = torch.zeros(spec.num_layers, dtype=torch.float32)
    head: dict[int, torch.Tensor] = {}
    conv: dict[int, torch.Tensor] = {}
    neuron: dict[int, torch.Tensor] = {}

    for ls in spec.layers:
        l = ls.layer_idx

        # MLP
        n_neurons = int((r2.neuron[l] > 0.5).sum().item()) if r2.mlp[l].item() > 0.5 else 0
        n_mask = torch.zeros(ls.intermediate_size, dtype=torch.float32)
        if n_neurons > 0:
            top_n = torch.topk(importance.neuron[l].detach().cpu().float(), n_neurons, largest=True).indices
            n_mask[top_n] = 1.0
            mlp[l] = 1.0
        neuron[l] = n_mask

        # Operator
        op_on = r2.op[l].item() > 0.5
        if ls.is_attention:
            if op_on:
                q_alive = r2.head[l] > 0.5
                n_heads = int(q_alive.sum().item())
                n_kv = int(q_alive.view(ls.num_kv_heads, ls.group_size).any(dim=-1).sum().item())
            else:
                n_heads = 0
                n_kv = 0
            h_mask = _select_heads_exact_kv_groups(
                importance.head[l],
                num_kv_heads=ls.num_kv_heads,
                group_size=ls.group_size,
                target_heads=n_heads,
                target_kv_groups=n_kv,
            )
            if n_heads > 0:
                op[l] = 1.0
            head[l] = h_mask
        else:
            n_conv = int((r2.conv[l] > 0.5).sum().item()) if op_on else 0
            c_mask = torch.zeros(ls.conv_channels, dtype=torch.float32)
            if n_conv > 0:
                top_c = torch.topk(importance.conv[l].detach().cpu().float(), n_conv, largest=True).indices
                c_mask[top_c] = 1.0
                op[l] = 1.0
            conv[l] = c_mask

    mask = GateValues(op=op, mlp=mlp, head=head, conv=conv, neuron=neuron).canonicalize_hard_mask()
    r2_params = count_exact_int(r2, spec)
    r7_params = count_exact_int(mask, spec)
    if r7_params != r2_params:
        raise RuntimeError(f"R7 param count ({r7_params}) did not match R2 ({r2_params})")

    mask.metadata = {
        "method": "R7_learned_shape_importance",
        "r2_achieved_params": r2_params,
        "achieved_params": r7_params,
        "achieved_kept_fraction": r7_params / float(total_prunable),
        "total_prunable_params": total_prunable,
    }
    return mask

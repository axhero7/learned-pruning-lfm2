"""Evaluation utilities for LFM2 pruning: mask survival, perplexity, and bootstrap CIs.

All core functions depend only on PyTorch, NumPy, and Track A modules so they run
cleanly without optional eval dependencies (`lm-eval`, `datasets`, `scipy`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .accounting import count_exact_int, total_prunable_params
from .config import LFM2ArchSpec
from .masks import GateValues

CORE_LM_EVAL_TASKS: tuple[str, ...] = (
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "piqa",
    "winogrande",
)


def summarize_mask_survival(mask: GateValues, spec: LFM2ArchSpec) -> dict[str, Any]:
    """Summarize exact per-layer and global survival statistics for a hard mask.

    Canonicalizes non-canonical hard masks (e.g., `op=0` with non-zero children, or
    `op=1` with all children zero) using threshold `0.5` so every count matches
    `count_exact_int(mask, spec)` and `physically_prune_model(model, mask, spec)`.
    """
    canon = mask.binarize(threshold=0.5).canonicalize_hard_mask()
    prunable_total = total_prunable_params(spec)

    layers_summary: list[dict[str, Any]] = []

    attn_kept_params = 0
    attn_full_params = 0
    conv_kept_params = 0
    conv_full_params = 0
    mlp_kept_params = 0
    mlp_full_params = 0

    kept_heads_total = 0
    full_heads_total = 0
    kept_kv_total = 0
    full_kv_total = 0
    kept_conv_total = 0
    full_conv_total = 0
    kept_neurons_total = 0
    full_neurons_total = 0

    alive_attn_ops = 0
    alive_conv_ops = 0
    alive_mlps = 0
    alive_layers = 0

    dropped_layers: list[int] = []
    dropped_ops: list[int] = []
    dropped_mlps: list[int] = []

    for ls in spec.layers:
        idx = ls.layer_idx
        h = ls.hidden_size

        op_alive = bool(canon.op[idx].item() > 0.5)
        mlp_alive = bool(canon.mlp[idx].item() > 0.5)
        layer_alive = op_alive or mlp_alive

        if not op_alive:
            dropped_ops.append(idx)
        if not mlp_alive:
            dropped_mlps.append(idx)
        if layer_alive:
            alive_layers += 1
        else:
            dropped_layers.append(idx)

        # Operator stats
        if ls.is_attention:
            q_alive = canon.head[idx] > 0.5
            kept_heads = int(q_alive.sum().item()) if op_alive else 0
            group_counts_t = q_alive.view(ls.num_kv_heads, ls.group_size).sum(dim=-1)
            heads_per_kv_group = [int(c) for c in group_counts_t.tolist()] if op_alive else [0] * ls.num_kv_heads
            kept_kv = sum(1 for c in heads_per_kv_group if c > 0)

            head_survival: float | None = kept_heads / ls.num_heads if ls.num_heads > 0 else 0.0
            kv_group_survival: float | None = kept_kv / ls.num_kv_heads if ls.num_kv_heads > 0 else 0.0
            conv_survival: float | None = None
            op_survival = head_survival

            op_full = 2 * h * ls.head_dim * (ls.num_heads + ls.num_kv_heads) + (h + 2 * ls.head_dim)
            op_kept = (
                2 * h * ls.head_dim * (kept_heads + kept_kv) + (h + 2 * ls.head_dim)
                if (op_alive and kept_heads > 0)
                else 0
            )

            attn_full_params += op_full
            attn_kept_params += op_kept
            full_heads_total += ls.num_heads
            kept_heads_total += kept_heads
            full_kv_total += ls.num_kv_heads
            kept_kv_total += kept_kv
            if op_alive:
                alive_attn_ops += 1

            kept_conv: int | None = None
            total_conv: int | None = None
            kept_heads_out: int | None = kept_heads
            total_heads_out: int | None = ls.num_heads
            kept_kv_out: int | None = kept_kv
            total_kv_out: int | None = ls.num_kv_heads
            heads_per_kv_out: list[int] | None = heads_per_kv_group
        else:
            c_alive = canon.conv[idx] > 0.5
            kept_conv_int = int(c_alive.sum().item()) if op_alive else 0
            conv_survival = kept_conv_int / ls.conv_channels if ls.conv_channels > 0 else 0.0
            head_survival = None
            kv_group_survival = None
            op_survival = conv_survival

            op_full = (4 * h + ls.conv_kernel_size) * ls.conv_channels + h
            op_kept = (4 * h + ls.conv_kernel_size) * kept_conv_int + h if (op_alive and kept_conv_int > 0) else 0

            conv_full_params += op_full
            conv_kept_params += op_kept
            full_conv_total += ls.conv_channels
            kept_conv_total += kept_conv_int
            if op_alive:
                alive_conv_ops += 1

            kept_conv = kept_conv_int
            total_conv = ls.conv_channels
            kept_heads_out = None
            total_heads_out = None
            kept_kv_out = None
            total_kv_out = None
            heads_per_kv_out = None

        # MLP stats
        r_alive = canon.neuron[idx] > 0.5
        kept_neurons = int(r_alive.sum().item()) if mlp_alive else 0
        neuron_survival = kept_neurons / ls.intermediate_size if ls.intermediate_size > 0 else 0.0

        mlp_full = 3 * h * ls.intermediate_size + h
        mlp_kept = 3 * h * kept_neurons + h if (mlp_alive and kept_neurons > 0) else 0

        mlp_full_params += mlp_full
        mlp_kept_params += mlp_kept
        full_neurons_total += ls.intermediate_size
        kept_neurons_total += kept_neurons
        if mlp_alive:
            alive_mlps += 1

        layer_kept = op_kept + mlp_kept
        layer_full = op_full + mlp_full

        layers_summary.append(
            {
                "layer_idx": idx,
                "layer_type": "attn" if ls.is_attention else "conv",
                "op_alive": op_alive,
                "mlp_alive": mlp_alive,
                "layer_alive": layer_alive,
                "op_survival": op_survival,
                "head_survival": head_survival,
                "kept_heads": kept_heads_out,
                "total_heads": total_heads_out,
                "kv_group_survival": kv_group_survival,
                "kept_kv_groups": kept_kv_out,
                "total_kv_groups": total_kv_out,
                "heads_per_kv_group": heads_per_kv_out,
                "conv_survival": conv_survival,
                "kept_conv": kept_conv,
                "total_conv": total_conv,
                "neuron_survival": neuron_survival,
                "kept_neurons": kept_neurons,
                "total_neurons": ls.intermediate_size,
                "op_params": op_kept,
                "op_params_total": op_full,
                "mlp_params": mlp_kept,
                "mlp_params_total": mlp_full,
                "layer_params": layer_kept,
                "layer_params_total": layer_full,
                "layer_param_survival": layer_kept / layer_full if layer_full > 0 else 0.0,
            }
        )

    prunable_kept = attn_kept_params + conv_kept_params + mlp_kept_params
    exact_check = count_exact_int(canon, spec)
    if prunable_kept != exact_check:
        raise RuntimeError(
            f"Internal survival accounting mismatch: {prunable_kept} != count_exact_int={exact_check}"
        )

    kept_fraction = prunable_kept / prunable_total if prunable_total > 0 else 0.0
    non_prunable = spec.non_prunable_params

    def _component_entry(kept: int, full: int) -> dict[str, Any]:
        return {
            "kept_params": kept,
            "total_params": full,
            "kept_fraction": kept / full if full > 0 else 0.0,
            "share_of_kept": kept / prunable_kept if prunable_kept > 0 else 0.0,
            "share_of_full": full / prunable_total if prunable_total > 0 else 0.0,
        }

    num_attn_layers = len(spec.attn_layer_indices)
    num_conv_layers = len(spec.conv_layer_indices)

    return {
        "num_layers": spec.num_layers,
        "attn_layer_indices": list(spec.attn_layer_indices),
        "conv_layer_indices": list(spec.conv_layer_indices),
        "prunable_params_kept": prunable_kept,
        "prunable_params_total": prunable_total,
        "kept_fraction": kept_fraction,
        "kept_pct": 100.0 * kept_fraction,
        "non_prunable_params": non_prunable,
        "total_params_kept": prunable_kept + non_prunable,
        "total_params_full": prunable_total + non_prunable,
        "breakdown": {
            "attn": _component_entry(attn_kept_params, attn_full_params),
            "conv": _component_entry(conv_kept_params, conv_full_params),
            "mlp": _component_entry(mlp_kept_params, mlp_full_params),
        },
        "unit_totals": {
            "heads": {
                "kept": kept_heads_total,
                "total": full_heads_total,
                "survival": kept_heads_total / full_heads_total if full_heads_total > 0 else 0.0,
            },
            "kv_groups": {
                "kept": kept_kv_total,
                "total": full_kv_total,
                "survival": kept_kv_total / full_kv_total if full_kv_total > 0 else 0.0,
            },
            "conv_channels": {
                "kept": kept_conv_total,
                "total": full_conv_total,
                "survival": kept_conv_total / full_conv_total if full_conv_total > 0 else 0.0,
            },
            "neurons": {
                "kept": kept_neurons_total,
                "total": full_neurons_total,
                "survival": kept_neurons_total / full_neurons_total if full_neurons_total > 0 else 0.0,
            },
            "attn_ops": {
                "kept": alive_attn_ops,
                "total": num_attn_layers,
                "survival": alive_attn_ops / num_attn_layers if num_attn_layers > 0 else 0.0,
            },
            "conv_ops": {
                "kept": alive_conv_ops,
                "total": num_conv_layers,
                "survival": alive_conv_ops / num_conv_layers if num_conv_layers > 0 else 0.0,
            },
            "mlps": {
                "kept": alive_mlps,
                "total": spec.num_layers,
                "survival": alive_mlps / spec.num_layers if spec.num_layers > 0 else 0.0,
            },
            "layers": {
                "kept": alive_layers,
                "total": spec.num_layers,
                "survival": alive_layers / spec.num_layers if spec.num_layers > 0 else 0.0,
            },
        },
        "dropped_layers": dropped_layers,
        "dropped_ops": dropped_ops,
        "dropped_mlps": dropped_mlps,
        "layers": layers_summary,
    }


def _to_1d_long_tensor(token_ids: torch.Tensor | np.ndarray | Sequence[int]) -> torch.Tensor:
    if isinstance(token_ids, torch.Tensor):
        t = token_ids.detach().cpu().to(dtype=torch.long)
    elif isinstance(token_ids, np.ndarray):
        t = torch.from_numpy(np.asarray(token_ids, dtype=np.int64))
    else:
        t = torch.tensor(list(token_ids), dtype=torch.long)
    if t.ndim != 1:
        raise ValueError(f"Expected 1D token_ids, got shape {tuple(t.shape)}")
    return t


def evaluate_perplexity(
    model: nn.Module,
    token_ids: torch.Tensor | np.ndarray | Sequence[int],
    seq_len: int = 1024,
    stride: int = 1024,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
    show_progress: bool = False,
    bos_token_id: int | None = None,
) -> dict[str, Any]:
    """Evaluate causal LM perplexity and mean NLL in fp32 accumulation.

    Handles both non-overlapping chunks (`stride == seq_len`) and sliding-window
    evaluation (`stride < seq_len`). When `bos_token_id` is provided (essential for
    LFM2.5-350M-Base which uses `<|startoftext|>` as a position-0 attention sink),
    prepends `bos_token_id` to every window (using `seq_len - 1` real tokens per window)
    and scores only real tokens (`first_scored = max(prev_end, begin + 1)`).

    Returns a dictionary containing `ppl`, `mean_nll`, `num_tokens`, `num_chunks`,
    `chunk_nlls` (per-chunk mean NLL for bootstrap CIs), `chunk_token_counts`,
    `seq_len`, and `stride`.
    """
    min_seq = 3 if bos_token_id is not None else 2
    if seq_len < min_seq:
        raise ValueError(f"seq_len must be >= {min_seq}, got {seq_len}")
    payload_len = seq_len - 1 if bos_token_id is not None else seq_len
    eff_stride = min(stride, payload_len) if bos_token_id is not None and stride == seq_len else stride
    if eff_stride < 1 or eff_stride > payload_len:
        raise ValueError(f"stride must satisfy 1 <= stride <= {payload_len}, got {stride}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    tokens = _to_1d_long_tensor(token_ids)
    n_total = int(tokens.numel())
    if n_total < 2:
        raise ValueError(f"Need at least 2 tokens to evaluate perplexity, got {n_total}")

    # Build (begin, end, first_scored_global) windows without padding ambiguity.
    windows: list[tuple[int, int, int]] = []
    prev_end = 0
    for begin in range(0, n_total, eff_stride):
        end = min(begin + payload_len, n_total)
        first_scored = max(prev_end, begin + 1)
        if first_scored < end:
            windows.append((begin, end, first_scored))
        prev_end = end
        if end >= n_total:
            break

    if not windows:
        raise ValueError("No valid evaluation windows produced from token_ids.")

    # Group consecutive windows of identical length into batches (all full windows
    # have length `payload_len`; at most one final window may be shorter).
    batches: list[list[tuple[int, int, int]]] = []
    cur_batch: list[tuple[int, int, int]] = []
    cur_len: int | None = None
    for win in windows:
        win_len = win[1] - win[0]
        if cur_batch and (win_len != cur_len or len(cur_batch) >= batch_size):
            batches.append(cur_batch)
            cur_batch = []
        cur_batch.append(win)
        cur_len = win_len
    if cur_batch:
        batches.append(cur_batch)

    iterator: Any = batches
    if show_progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(batches, desc="Evaluating perplexity", leave=False)
        except ImportError:
            iterator = batches

    dev = torch.device(device)
    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    chunk_nlls: list[float] = []
    chunk_token_counts: list[int] = []

    try:
        with torch.no_grad():
            for batch in iterator:
                if bos_token_id is not None:
                    bos_t = torch.tensor([int(bos_token_id)], dtype=torch.long)
                    batch_ids = torch.stack(
                        [torch.cat([bos_t, tokens[b:e]], dim=0) for b, e, _ in batch], dim=0
                    ).to(dev)
                else:
                    batch_ids = torch.stack([tokens[b:e] for b, e, _ in batch], dim=0).to(dev)
                outputs = model(input_ids=batch_ids, use_cache=False)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

                # Strictly fp32 loss computation
                shift_logits = logits[:, :-1, :].float()
                shift_labels = batch_ids[:, 1:]
                bsz, pred_len, vocab = shift_logits.shape
                token_losses = F.cross_entropy(
                    shift_logits.reshape(-1, vocab),
                    shift_labels.reshape(-1),
                    reduction="none",
                ).view(bsz, pred_len)

                bos_offset = 1 if bos_token_id is not None else 0
                for i, (begin, end, first_scored) in enumerate(batch):
                    # Without BOS: shift pos p predicts global token (begin + p + 1)
                    # With BOS:    shift pos 0 predicts tokens[begin]; pos p predicts tokens[begin + p]
                    start_pos = (first_scored - begin) if bos_offset else (first_scored - (begin + 1))
                    scored_losses = token_losses[i, start_pos:]
                    n_scored = int(scored_losses.numel())
                    nll_sum = float(scored_losses.double().sum().item())
                    total_nll += nll_sum
                    total_tokens += n_scored
                    chunk_nlls.append(nll_sum / n_scored)
                    chunk_token_counts.append(n_scored)
    finally:
        model.train(was_training)

    mean_nll = total_nll / total_tokens
    ppl = math.exp(min(mean_nll, 700.0))

    return {
        "ppl": float(ppl),
        "mean_nll": float(mean_nll),
        "num_tokens": int(total_tokens),
        "num_chunks": int(len(chunk_nlls)),
        "chunk_nlls": chunk_nlls,
        "chunk_token_counts": chunk_token_counts,
        "seq_len": int(seq_len),
        "stride": int(eff_stride),
        "bos_token_id": bos_token_id,
    }


def _to_1d_float_array(values: Sequence[float] | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D values, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    return arr


def _bootstrap_means(
    arr: np.ndarray,
    num_resamples: int,
    rng: np.random.Generator,
    max_elements_per_chunk: int = 5_000_000,
) -> np.ndarray:
    """Compute bootstrap sample means in memory-bounded chunks."""
    n = int(arr.size)
    if num_resamples < 1:
        raise ValueError(f"num_resamples must be >= 1, got {num_resamples}")
    if n == 1:
        return np.full(num_resamples, float(arr[0]), dtype=np.float64)

    chunk_size = max(1, min(num_resamples, max_elements_per_chunk // n))
    means = np.empty(num_resamples, dtype=np.float64)
    done = 0
    while done < num_resamples:
        b = min(chunk_size, num_resamples - done)
        idx = rng.integers(0, n, size=(b, n))
        means[done : done + b] = arr[idx].mean(axis=1)
        done += b
    return means


def bootstrap_ci(
    values: Sequence[float] | np.ndarray | torch.Tensor,
    num_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute percentile bootstrap confidence interval for the sample mean."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr = _to_1d_float_array(values)
    n = int(arr.size)
    point_mean = float(np.mean(arr))

    if n == 1:
        return {
            "mean": point_mean,
            "std_err": 0.0,
            "ci_low": point_mean,
            "ci_high": point_mean,
            "n": 1,
            "alpha": float(alpha),
            "num_resamples": int(num_resamples),
        }

    rng = np.random.default_rng(seed)
    boot_means = _bootstrap_means(arr, num_resamples=num_resamples, rng=rng)
    std_err = float(np.std(boot_means, ddof=1)) if num_resamples > 1 else 0.0
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    return {
        "mean": point_mean,
        "std_err": std_err,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n": n,
        "alpha": float(alpha),
        "num_resamples": int(num_resamples),
    }


def paired_bootstrap_diff_ci(
    values_a: Sequence[float] | np.ndarray | torch.Tensor,
    values_b: Sequence[float] | np.ndarray | torch.Tensor,
    num_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap CI and two-sided p-value for `mean(A - B)`.

    Two-sided p-value is computed from the paired bootstrap distribution so that
    `p_value < alpha` aligns directly with the `(1 - alpha)` bootstrap CI excluding 0.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr_a = _to_1d_float_array(values_a)
    arr_b = _to_1d_float_array(values_b)
    if arr_a.size != arr_b.size:
        raise ValueError(f"Paired arrays must have equal length, got {arr_a.size} vs {arr_b.size}")

    n = int(arr_a.size)
    diffs = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    mean_diff = float(np.mean(diffs))

    if np.all(diffs == 0.0):
        return {
            "mean_a": mean_a,
            "mean_b": mean_b,
            "mean_diff": 0.0,
            "std_err": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "p_a_gt_b": 0.0,
            "n": n,
            "alpha": float(alpha),
            "num_resamples": int(num_resamples),
        }

    rng = np.random.default_rng(seed)
    boot_diffs = _bootstrap_means(diffs, num_resamples=num_resamples, rng=rng)
    std_err = float(np.std(boot_diffs, ddof=1)) if num_resamples > 1 else 0.0
    ci_low = float(np.quantile(boot_diffs, alpha / 2.0))
    ci_high = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))

    p_le = (float(np.sum(boot_diffs <= 0.0)) + 1.0) / (num_resamples + 1.0)
    p_ge = (float(np.sum(boot_diffs >= 0.0)) + 1.0) / (num_resamples + 1.0)
    p_value = float(min(1.0, 2.0 * min(p_le, p_ge)))
    p_a_gt_b = float(np.mean(boot_diffs > 0.0))

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "std_err": std_err,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "p_a_gt_b": p_a_gt_b,
        "n": n,
        "alpha": float(alpha),
        "num_resamples": int(num_resamples),
    }


def extract_lm_eval_bootstrap_stats(
    samples_by_task: Mapping[str, Sequence[float]],
    num_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    core_tasks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute per-task and stratified macro-average bootstrap stats from per-item scores.

    For the macro average, each task is resampled independently with replacement on
    every bootstrap replicate, and the replicate macro score is the unweighted mean
    across the selected macro tasks (by default the 5 core tasks present in
    `samples_by_task`, falling back to all tasks if none of the 5 core tasks exist).
    """
    if not samples_by_task:
        raise ValueError("samples_by_task must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    target_core = tuple(core_tasks) if core_tasks is not None else CORE_LM_EVAL_TASKS
    per_task: dict[str, dict[str, Any]] = {}
    boot_by_task: dict[str, np.ndarray] = {}

    for idx, task_name in enumerate(samples_by_task.keys()):
        arr = _to_1d_float_array(samples_by_task[task_name])
        rng = np.random.default_rng(seed + idx)
        boot_means = _bootstrap_means(arr, num_resamples=num_resamples, rng=rng)
        boot_by_task[task_name] = boot_means

        point_mean = float(np.mean(arr))
        n = int(arr.size)
        if n == 1:
            per_task[task_name] = {
                "mean": point_mean,
                "std_err": 0.0,
                "ci_low": point_mean,
                "ci_high": point_mean,
                "n": 1,
                "alpha": float(alpha),
                "num_resamples": int(num_resamples),
            }
        else:
            per_task[task_name] = {
                "mean": point_mean,
                "std_err": float(np.std(boot_means, ddof=1)) if num_resamples > 1 else 0.0,
                "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
                "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
                "n": n,
                "alpha": float(alpha),
                "num_resamples": int(num_resamples),
            }

    macro_tasks = [t for t in target_core if t in per_task]
    if not macro_tasks:
        macro_tasks = list(per_task.keys())

    macro_point = float(np.mean([per_task[t]["mean"] for t in macro_tasks]))
    macro_boot = np.mean(np.stack([boot_by_task[t] for t in macro_tasks], axis=0), axis=0)

    macro = {
        "tasks": macro_tasks,
        "mean": macro_point,
        "std_err": float(np.std(macro_boot, ddof=1)) if num_resamples > 1 else 0.0,
        "ci_low": float(np.quantile(macro_boot, alpha / 2.0)),
        "ci_high": float(np.quantile(macro_boot, 1.0 - alpha / 2.0)),
        "n_tasks": len(macro_tasks),
        "n_items_total": int(sum(per_task[t]["n"] for t in macro_tasks)),
        "alpha": float(alpha),
        "num_resamples": int(num_resamples),
    }

    return {
        "tasks": per_task,
        "macro": macro,
    }


def paired_macro_bootstrap_diff_ci(
    samples_a: Mapping[str, Sequence[float]],
    samples_b: Mapping[str, Sequence[float]],
    num_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    core_tasks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute paired bootstrap differences per task and on the macro average."""
    shared_tasks = [t for t in samples_a.keys() if t in samples_b]
    if not shared_tasks:
        raise ValueError("No shared tasks between samples_a and samples_b")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    target_core = tuple(core_tasks) if core_tasks is not None else CORE_LM_EVAL_TASKS
    per_task: dict[str, dict[str, Any]] = {}
    boot_diffs_by_task: dict[str, np.ndarray] = {}

    for idx, task_name in enumerate(shared_tasks):
        arr_a = _to_1d_float_array(samples_a[task_name])
        arr_b = _to_1d_float_array(samples_b[task_name])
        if arr_a.size != arr_b.size:
            raise ValueError(
                f"Task '{task_name}' has mismatched item counts: {arr_a.size} vs {arr_b.size}"
            )
        diffs = arr_a - arr_b
        rng = np.random.default_rng(seed + idx)
        if np.all(diffs == 0.0):
            boot_diffs = np.zeros(num_resamples, dtype=np.float64)
        else:
            boot_diffs = _bootstrap_means(diffs, num_resamples=num_resamples, rng=rng)
        boot_diffs_by_task[task_name] = boot_diffs

        if np.all(diffs == 0.0):
            p_value = 1.0
            p_a_gt_b = 0.0
        else:
            p_le = (float(np.sum(boot_diffs <= 0.0)) + 1.0) / (num_resamples + 1.0)
            p_ge = (float(np.sum(boot_diffs >= 0.0)) + 1.0) / (num_resamples + 1.0)
            p_value = float(min(1.0, 2.0 * min(p_le, p_ge)))
            p_a_gt_b = float(np.mean(boot_diffs > 0.0))

        per_task[task_name] = {
            "mean_a": float(np.mean(arr_a)),
            "mean_b": float(np.mean(arr_b)),
            "mean_diff": float(np.mean(diffs)),
            "std_err": float(np.std(boot_diffs, ddof=1)) if num_resamples > 1 else 0.0,
            "ci_low": float(np.quantile(boot_diffs, alpha / 2.0)),
            "ci_high": float(np.quantile(boot_diffs, 1.0 - alpha / 2.0)),
            "p_value": p_value,
            "p_a_gt_b": p_a_gt_b,
            "n": int(arr_a.size),
        }

    macro_tasks = [t for t in target_core if t in per_task]
    if not macro_tasks:
        macro_tasks = shared_tasks

    macro_a = float(np.mean([per_task[t]["mean_a"] for t in macro_tasks]))
    macro_b = float(np.mean([per_task[t]["mean_b"] for t in macro_tasks]))
    macro_diff = macro_a - macro_b
    macro_boot = np.mean(np.stack([boot_diffs_by_task[t] for t in macro_tasks], axis=0), axis=0)

    if np.all(macro_boot == 0.0):
        macro_p = 1.0
        macro_p_gt = 0.0
    else:
        p_le = (float(np.sum(macro_boot <= 0.0)) + 1.0) / (num_resamples + 1.0)
        p_ge = (float(np.sum(macro_boot >= 0.0)) + 1.0) / (num_resamples + 1.0)
        macro_p = float(min(1.0, 2.0 * min(p_le, p_ge)))
        macro_p_gt = float(np.mean(macro_boot > 0.0))

    macro = {
        "tasks": macro_tasks,
        "mean_a": macro_a,
        "mean_b": macro_b,
        "mean_diff": macro_diff,
        "std_err": float(np.std(macro_boot, ddof=1)) if num_resamples > 1 else 0.0,
        "ci_low": float(np.quantile(macro_boot, alpha / 2.0)),
        "ci_high": float(np.quantile(macro_boot, 1.0 - alpha / 2.0)),
        "p_value": macro_p,
        "p_a_gt_b": macro_p_gt,
        "n_tasks": len(macro_tasks),
    }

    return {
        "tasks": per_task,
        "macro": macro,
    }


def extract_scores_from_lm_eval_output(
    lm_eval_output: Mapping[str, Any],
    preferred_metrics: Sequence[str] = ("acc_norm", "acc", "exact_match", "em"),
) -> tuple[dict[str, list[float]], dict[str, str]]:
    """Extract per-item numeric scores from `lm_eval.evaluator.simple_evaluate(..., log_samples=True)`.

    Returns `(samples_by_task, metric_used_by_task)`.
    For each task, picks the first preferred metric present in the sample dicts
    (choosing `acc_norm` over `acc` when available, matching standard lm-eval reporting
    for ARC-Challenge, HellaSwag, and PIQA).
    """
    raw_samples = lm_eval_output.get("samples")
    if not isinstance(raw_samples, Mapping) or not raw_samples:
        raise ValueError(
            "lm_eval output has no 'samples' dict. Make sure `log_samples=True` was passed."
        )

    samples_by_task: dict[str, list[float]] = {}
    metric_used: dict[str, str] = {}

    for task_name, task_samples in raw_samples.items():
        if not task_samples:
            continue
        # Sort by doc_id when available so paired bootstrap between two runs aligns items identically!
        ordered = sorted(
            task_samples,
            key=lambda s: (s.get("doc_id", 0), s.get("doc_hash", "")),
        )
        first = ordered[0]
        chosen_metric: str | None = None
        for m in preferred_metrics:
            if m in first and isinstance(first[m], (int, float, bool)):
                chosen_metric = m
                break
        if chosen_metric is None:
            # Fallback: inspect `metrics` list in sample if present
            sample_metrics = first.get("metrics")
            if isinstance(sample_metrics, list):
                for m in sample_metrics:
                    if m in first and isinstance(first[m], (int, float, bool)):
                        chosen_metric = m
                        break
        if chosen_metric is None:
            raise KeyError(
                f"Could not find a numeric score metric in lm-eval samples for task '{task_name}'. "
                f"Available keys: {sorted(first.keys())}"
            )

        samples_by_task[task_name] = [float(s[chosen_metric]) for s in ordered]
        metric_used[task_name] = chosen_metric

    return samples_by_task, metric_used

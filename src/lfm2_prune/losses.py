"""Memory-efficient chunked CE + forward KL distillation loss for LFM2 pruning.

Never materializes full `[B*T, vocab_size]` fp32 logits all at once: processes
only valid (non-`ignore_index`) tokens in chunks with activation checkpointing
so peak logit memory is `O(chunk_size * vocab_size)` during both forward and
backward while matching naive full-vocab fp32 CE + KL to machine precision.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class CeKlLossOutput(NamedTuple):
    """Combined CE + forward KL loss output."""

    total: torch.Tensor
    ce: torch.Tensor
    kl: torch.Tensor
    num_tokens: int


def _prepare_shifted(
    student_tensor: torch.Tensor,
    teacher_tensor: torch.Tensor | None,
    labels: torch.Tensor,
    shift_labels: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Optionally apply causal LM 1-token shift and flatten to `[N, D]` / `[N]`."""
    if shift_labels and student_tensor.ndim == 3:
        s = student_tensor[:, :-1, :].reshape(-1, student_tensor.shape[-1])
        t = (
            teacher_tensor[:, :-1, :].reshape(-1, teacher_tensor.shape[-1])
            if teacher_tensor is not None
            else None
        )
        lbl = labels[:, 1:].reshape(-1)
    else:
        s = student_tensor.reshape(-1, student_tensor.shape[-1])
        t = (
            teacher_tensor.reshape(-1, teacher_tensor.shape[-1])
            if teacher_tensor is not None
            else None
        )
        lbl = labels.reshape(-1)
    return s, t, lbl


def dense_ce_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    labels: torch.Tensor,
    ce_weight: float = 1.0,
    kl_weight: float = 1.0,
    temperature: float = 1.0,
    ignore_index: int = -100,
    shift_labels: bool = True,
) -> CeKlLossOutput:
    """Reference full-vocab fp32 CE + forward KL loss (`KL(p_teacher || p_student)`).

    Computes both CE and KL strictly in fp32 over valid (`labels != ignore_index`)
    tokens, matching `chunked_ce_kl_loss` to machine precision.
    """
    s_logits, t_logits, lbl = _prepare_shifted(
        student_logits, teacher_logits, labels, shift_labels=shift_labels
    )

    valid_mask = lbl != ignore_index
    num_tokens = int(valid_mask.sum().item())
    device = s_logits.device

    if num_tokens == 0:
        zero = (s_logits.sum() * 0.0).float()
        return CeKlLossOutput(total=zero, ce=zero, kl=zero, num_tokens=0)

    s_valid = s_logits[valid_mask].float()
    lbl_valid = lbl[valid_mask].long()

    log_p_s = F.log_softmax(s_valid, dim=-1)
    ce = F.nll_loss(log_p_s, lbl_valid, reduction="mean")

    if kl_weight != 0.0 and t_logits is not None:
        with torch.no_grad():
            t_valid = t_logits[valid_mask].float()
            log_p_t = F.log_softmax(t_valid / temperature, dim=-1)

        if temperature == 1.0:
            log_p_s_temp = log_p_s
        else:
            log_p_s_temp = F.log_softmax(s_valid / temperature, dim=-1)

        kl = F.kl_div(log_p_s_temp, log_p_t, log_target=True, reduction="batchmean") * (
            temperature * temperature
        )
    else:
        kl = torch.zeros((), device=device, dtype=torch.float32)

    total = ce_weight * ce + kl_weight * kl
    return CeKlLossOutput(total=total, ce=ce, kl=kl, num_tokens=num_tokens)


def chunked_ce_kl_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor | None,
    student_lm_head: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    teacher_lm_head: nn.Module | Callable[[torch.Tensor], torch.Tensor] | None,
    labels: torch.Tensor,
    ce_weight: float = 1.0,
    kl_weight: float = 1.0,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    shift_labels: bool = True,
) -> CeKlLossOutput:
    """Memory-efficient chunked fp32 CE + forward KL (`KL(p_teacher || p_student)`).

    Filters out `ignore_index` tokens before projecting through `lm_head`, then
    computes fp32 log-softmax, CE sum, and KL sum per chunk of size `chunk_size`
    under non-reentrant activation checkpointing so full `[N, V]` fp32 logits are
    never retained across chunks.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    use_kl = kl_weight != 0.0 and teacher_hidden is not None and teacher_lm_head is not None
    s_h, t_h, lbl = _prepare_shifted(
        student_hidden,
        teacher_hidden if use_kl else None,
        labels,
        shift_labels=shift_labels,
    )

    valid_mask = lbl != ignore_index
    num_tokens = int(valid_mask.sum().item())
    device = s_h.device

    if num_tokens == 0:
        zero = (s_h.sum() * 0.0).float()
        return CeKlLossOutput(total=zero, ce=zero, kl=zero, num_tokens=0)

    s_valid = s_h[valid_mask]
    lbl_valid = lbl[valid_mask].long()
    t_valid = t_h[valid_mask].detach() if (use_kl and t_h is not None) else None

    use_checkpoint = torch.is_grad_enabled() and (
        s_valid.requires_grad
        or (
            isinstance(student_lm_head, nn.Module)
            and any(p.requires_grad for p in student_lm_head.parameters())
        )
    )

    def _chunk_loss_with_kl(
        s_chunk: torch.Tensor,
        t_chunk: torch.Tensor,
        lbl_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_logits = student_lm_head(s_chunk).float()
        log_p_s = F.log_softmax(s_logits, dim=-1)
        ce_sum = F.nll_loss(log_p_s, lbl_chunk, reduction="sum")

        with torch.no_grad():
            t_logits = teacher_lm_head(t_chunk).float()  # type: ignore[misc]
            log_p_t = F.log_softmax(t_logits / temperature, dim=-1)

        if temperature == 1.0:
            log_p_s_temp = log_p_s
        else:
            log_p_s_temp = F.log_softmax(s_logits / temperature, dim=-1)

        kl_sum = F.kl_div(log_p_s_temp, log_p_t, log_target=True, reduction="sum") * (
            temperature * temperature
        )
        return ce_sum, kl_sum

    def _chunk_loss_ce_only(
        s_chunk: torch.Tensor,
        lbl_chunk: torch.Tensor,
    ) -> torch.Tensor:
        s_logits = student_lm_head(s_chunk).float()
        log_p_s = F.log_softmax(s_logits, dim=-1)
        return F.nll_loss(log_p_s, lbl_chunk, reduction="sum")

    ce_total = torch.zeros((), device=device, dtype=torch.float32)
    kl_total = torch.zeros((), device=device, dtype=torch.float32)

    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        s_chunk = s_valid[start:end]
        lbl_chunk = lbl_valid[start:end]

        if use_kl and t_valid is not None:
            t_chunk = t_valid[start:end]
            if use_checkpoint:
                c_ce, c_kl = checkpoint(
                    _chunk_loss_with_kl,
                    s_chunk,
                    t_chunk,
                    lbl_chunk,
                    use_reentrant=False,
                )
            else:
                c_ce, c_kl = _chunk_loss_with_kl(s_chunk, t_chunk, lbl_chunk)
            ce_total = ce_total + c_ce
            kl_total = kl_total + c_kl
        else:
            if use_checkpoint:
                c_ce = checkpoint(
                    _chunk_loss_ce_only,
                    s_chunk,
                    lbl_chunk,
                    use_reentrant=False,
                )
            else:
                c_ce = _chunk_loss_ce_only(s_chunk, lbl_chunk)
            ce_total = ce_total + c_ce

    denom = float(num_tokens)
    ce_mean = ce_total / denom
    kl_mean = kl_total / denom if use_kl else torch.zeros((), device=device, dtype=torch.float32)
    total = ce_weight * ce_mean + kl_weight * kl_mean
    return CeKlLossOutput(total=total, ce=ce_mean, kl=kl_mean, num_tokens=num_tokens)

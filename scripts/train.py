#!/usr/bin/env python3
"""Unified training CLI for all LFM2 pruning experiments (R1-R7).

Supports:
  - R1: Dense continued training (no mask, T = T_gate + T_rec tokens)
  - R2: Learned joint gates + weights (T_gate) -> mask extraction & folding -> recovery (T_rec)
  - R3: Gates-only (T_gate, weights frozen) -> recovery (T = T_gate + T_rec weight-update tokens)
  - R4: Global importance mask recovery (T tokens)
  - R5: Uniform importance mask recovery (T tokens)
  - R6: Layer dropping mask recovery (T tokens)
  - R7: Learned shape + importance select mask recovery (T tokens)

Every method shares the exact same FineWeb-Edu token stream, CE + KL teacher
objective, and two-stage cosine LR schedule with a restart at `gate_steps`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import Lfm2ForCausalLM

from lfm2_prune.config import LFM25_350M_MODEL_ID
from lfm2_prune.data import TokenizedBinDataset
from lfm2_prune.masks import GateValues
from lfm2_prune.train import TrainConfig, run_gate_stage, run_recovery_stage


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-type",
        choices=["R1", "R2", "R3", "R4", "R5", "R6", "R7"],
        required=True,
    )
    p.add_argument(
        "--stage",
        choices=["gate", "recovery", "full"],
        default="full",
        help="Run gate stage only, recovery stage only, or full pipeline.",
    )
    p.add_argument("--model-id", type=str, default=LFM25_350M_MODEL_ID)
    p.add_argument(
        "--teacher-id",
        type=str,
        default=None,
        help="Frozen teacher model ID (defaults to --model-id when kl_weight > 0).",
    )
    p.add_argument("--train-bin", type=Path, required=True)
    p.add_argument("--data-dtype", choices=["uint32", "int32"], default="uint32")
    p.add_argument("--start-token", type=int, default=0)
    p.add_argument("--mask", type=Path, default=None, help="Fixed mask .pt path for recovery.")
    p.add_argument("--save-dir", type=Path, required=True)

    # Budget (specify either tokens or explicit steps)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--gate-tokens", type=int, default=20_000_000)
    p.add_argument("--recovery-tokens", type=int, default=20_000_000)
    p.add_argument("--gate-steps", type=int, default=None)
    p.add_argument("--recovery-steps", type=int, default=None)

    # Optimization
    p.add_argument("--model-lr", type=float, default=3e-5)
    p.add_argument("--gate-lr", type=float, default=1e-1)
    p.add_argument("--lag-lr", type=float, default=1e-1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--gate-weight-decay", type=float, default=0.0)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--stage2-warmup-steps", type=int, default=None)
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    # Losses & pruning
    p.add_argument("--ce-weight", type=float, default=1.0)
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--loss-chunk-size", type=int, default=1024)
    p.add_argument("--target-kept", type=float, default=0.5)
    p.add_argument("--target-warmup-frac", type=float, default=0.4)
    p.add_argument("--prob-threshold", type=float, default=0.5)
    p.add_argument("--init-lambda1", type=float, default=0.0)
    p.add_argument("--init-lambda2", type=float, default=0.0)

    # Runtime
    p.add_argument("--no-prepend-bos", action="store_true", help="Do not prepend model BOS token to each sequence.")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _make_dataloader(
    path: Path,
    seq_len: int,
    start_token: int,
    max_tokens: int | None,
    batch_size: int,
    dtype: str,
    num_workers: int,
    bos_token_id: int | None = None,
) -> DataLoader:
    ds = TokenizedBinDataset(
        path=path,
        seq_len=seq_len,
        start_token=start_token,
        max_tokens=max_tokens,
        dtype=dtype,
        bos_token_id=bos_token_id,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    tokens_per_step = args.seq_len * args.micro_batch_size * args.grad_accum_steps

    gate_steps = (
        args.gate_steps
        if args.gate_steps is not None
        else max(1, int(math.ceil(args.gate_tokens / float(tokens_per_step))))
    )
    rec_steps_stage2 = (
        args.recovery_steps
        if args.recovery_steps is not None
        else max(1, int(math.ceil(args.recovery_tokens / float(tokens_per_step))))
    )
    total_steps = gate_steps + rec_steps_stage2

    run_type = args.run_type
    stage = args.stage

    if run_type in ("R1", "R4", "R5", "R6", "R7") and stage == "gate":
        raise SystemExit(f"Run type {run_type} does not have a gate stage.")
    if run_type in ("R4", "R5", "R6", "R7") and args.mask is None:
        raise SystemExit(f"Run type {run_type} requires --mask <path/to/mask.pt>.")

    # The optimizer updates the student weights in place, so keep them in fp32. At
    # lr=3e-5, most AdamW updates round to zero in bf16. Autocast runs the bf16 forward.
    print(f"[{run_type}/{stage}] Loading student {args.model_id} on {device} ({torch.float32})...")
    model = Lfm2ForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32).to(device)

    teacher = None
    if args.kl_weight != 0.0:
        teacher_id = args.teacher_id or args.model_id
        teacher_dtype = torch.bfloat16 if args.bf16 else torch.float32
        print(f"[{run_type}/{stage}] Loading frozen teacher {teacher_id} ({teacher_dtype})...")
        teacher = Lfm2ForCausalLM.from_pretrained(teacher_id, torch_dtype=teacher_dtype).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    base_cfg_kwargs = dict(
        model_lr=args.model_lr,
        gate_lr=args.gate_lr,
        lag_lr=args.lag_lr,
        weight_decay=args.weight_decay,
        gate_weight_decay=args.gate_weight_decay,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        stage2_warmup_steps=args.stage2_warmup_steps,
        max_grad_norm=args.max_grad_norm,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        ce_weight=args.ce_weight,
        kl_weight=args.kl_weight,
        temperature=args.temperature,
        loss_chunk_size=args.loss_chunk_size,
        target_kept_fraction=args.target_kept,
        target_warmup_frac=args.target_warmup_frac,
        prob_threshold=args.prob_threshold,
        init_lambda1=args.init_lambda1,
        init_lambda2=args.init_lambda2,
        bf16=args.bf16,
        grad_checkpointing=args.grad_checkpointing,
        log_interval=args.log_interval,
        save_dir=args.save_dir,
        seed=args.seed,
    )

    bos_token_id = None if args.no_prepend_bos else model.config.bos_token_id
    payload_len = args.seq_len - 1 if bos_token_id is not None else args.seq_len
    payload_per_step = payload_len * args.micro_batch_size * args.grad_accum_steps

    # Gate stage (R2 or R3)
    learned_mask: GateValues | None = None
    if run_type in ("R2", "R3") and stage in ("gate", "full"):
        gate_tokens_needed = gate_steps * payload_per_step
        gate_dl = _make_dataloader(
            path=args.train_bin,
            seq_len=args.seq_len,
            start_token=args.start_token,
            max_tokens=gate_tokens_needed,
            batch_size=args.micro_batch_size,
            dtype=args.data_dtype,
            num_workers=args.num_workers,
            bos_token_id=bos_token_id,
        )
        gate_cfg = TrainConfig(
            **base_cfg_kwargs,
            gate_steps=gate_steps,
            recovery_steps=rec_steps_stage2,
            freeze_model_weights=(run_type == "R3"),
            lr_step_offset=0,
            lr_gate_steps=gate_steps,
            lr_total_steps=total_steps,
        )
        print(
            f"[{run_type}] Starting gate stage: {gate_steps} steps "
            f"({gate_tokens_needed:,} tokens, freeze_weights={gate_cfg.freeze_model_weights})"
        )
        gate_res = run_gate_stage(model, teacher, gate_dl, gate_cfg, device=device)
        learned_mask = gate_res.binary_mask
        print(
            f"[{run_type}] Gate stage complete. Mask -> {gate_res.mask_path}, "
            f"achieved_kept={learned_mask.metadata.get('achieved_kept_fraction', 0.0):.4f}"
        )

    # Recovery stage
    if stage in ("recovery", "full"):
        if run_type == "R1":
            mask = None
            rec_steps = total_steps if args.recovery_steps is None else args.recovery_steps
            rec_start_token = args.start_token
            lr_offset = 0
        elif run_type == "R2":
            mask = learned_mask if learned_mask is not None else (
                GateValues.load(args.mask) if args.mask is not None else None
            )
            if mask is None:
                raise SystemExit("R2 recovery stage requires --mask when --stage recovery is used.")
            rec_steps = rec_steps_stage2
            rec_start_token = args.start_token + gate_steps * payload_per_step
            lr_offset = gate_steps
        elif run_type == "R3":
            mask = learned_mask if learned_mask is not None else (
                GateValues.load(args.mask) if args.mask is not None else None
            )
            if mask is None:
                raise SystemExit("R3 recovery stage requires --mask when --stage recovery is used.")
            # R3 weights were frozen during gate stage, so recovery gets full T weight-update tokens
            rec_steps = total_steps if args.recovery_steps is None else args.recovery_steps
            rec_start_token = args.start_token
            lr_offset = 0
        else:
            # R4, R5, R6, R7: full T tokens under fixed mask with restart at gate_steps
            assert args.mask is not None
            mask = GateValues.load(args.mask)
            rec_steps = total_steps if args.recovery_steps is None else args.recovery_steps
            rec_start_token = args.start_token
            lr_offset = 0

        rec_tokens_needed = rec_steps * payload_per_step
        rec_dl = _make_dataloader(
            path=args.train_bin,
            seq_len=args.seq_len,
            start_token=rec_start_token,
            max_tokens=rec_tokens_needed,
            batch_size=args.micro_batch_size,
            dtype=args.data_dtype,
            num_workers=args.num_workers,
            bos_token_id=bos_token_id,
        )
        rec_cfg = TrainConfig(
            **base_cfg_kwargs,
            gate_steps=gate_steps,
            recovery_steps=rec_steps,
            lr_step_offset=lr_offset,
            lr_gate_steps=gate_steps,
            lr_total_steps=total_steps,
        )
        print(
            f"[{run_type}] Starting recovery stage: {rec_steps} steps "
            f"({rec_tokens_needed:,} tokens, start_token={rec_start_token:,}, lr_offset={lr_offset})"
        )
        rec_res = run_recovery_stage(model, teacher, rec_dl, rec_cfg, device=device, mask=mask)
        print(f"[{run_type}] Recovery complete. Checkpoint -> {rec_res.checkpoint_dir}")


if __name__ == "__main__":
    main()

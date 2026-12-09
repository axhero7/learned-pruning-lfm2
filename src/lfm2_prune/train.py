"""Training loops and two-stage LR schedule for LFM2 learned pruning and recovery.

Supports all experiments in PLAN.md:
- Gate stage (`run_gate_stage`): joint gates + weights (R2) or gates-only (R3)
  with chunked CE + KL distillation to a frozen unpruned teacher and a
  CoFi-style augmented Lagrangian size controller.
- Recovery stage (`run_recovery_stage`): fixed 0/1 mask recovery (R2, R3, R4,
  R5, R6, R7) or unmasked dense continuation (R1) with the same chunked CE + KL
  objective and two-stage cosine LR schedule with restart at `gate_steps`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch
from transformers import Lfm2ForCausalLM

from .baselines import forward_hidden_states
from .gates import HardConcreteConfig, LagrangianSizeController
from .losses import chunked_ce_kl_loss
from .masks import GateValues
from .wrapper import GatedLfm2Wrapper, fold_gates_into_model


@dataclass
class TrainConfig:
    """Configuration for gate training and/or recovery stages."""

    # Optimization
    model_lr: float = 3e-5
    gate_lr: float = 1e-1
    lag_lr: float = 1e-1
    weight_decay: float = 0.01
    gate_weight_decay: float = 0.0
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    stage2_warmup_steps: int | None = None
    max_grad_norm: float = 1.0

    # Batching and step budgets
    seq_len: int = 1024
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    gate_steps: int = 0
    recovery_steps: int = 0

    # Distillation / LM loss
    ce_weight: float = 1.0
    kl_weight: float = 1.0
    temperature: float = 1.0
    loss_chunk_size: int = 1024

    # Pruning / Lagrangian size control
    target_kept_fraction: float = 0.5
    target_warmup_frac: float = 0.4
    freeze_model_weights: bool = False  # True for R3 gates-only
    prob_threshold: float = 0.5
    init_lambda1: float = 0.0
    init_lambda2: float = 0.0

    # Precision and memory
    bf16: bool = False
    grad_checkpointing: bool = False

    # Logging and checkpointing
    log_interval: int = 10
    save_dir: str | Path = "runs/default"
    seed: int = 42

    # Schedule coordination across stages (so R1, R2, R4-R7 share identical LR at every token)
    lr_step_offset: int = 0
    lr_total_steps: int | None = None
    lr_gate_steps: int | None = None

    @property
    def tokens_per_step(self) -> int:
        return self.seq_len * self.micro_batch_size * self.grad_accum_steps


@dataclass
class GateStageResult:
    """Artifacts and metrics produced by `run_gate_stage`."""

    binary_mask: GateValues
    fractional_gates: GateValues
    metrics: list[dict[str, Any]]
    mask_path: Path
    fractional_gates_path: Path
    checkpoint_dir: Path
    log_path: Path


@dataclass
class RecoveryStageResult:
    """Artifacts and metrics produced by `run_recovery_stage`."""

    metrics: list[dict[str, Any]]
    checkpoint_dir: Path
    log_path: Path


def _single_stage_cosine_lr(
    local_step: int,
    stage_steps: int,
    base_lr: float,
    min_lr_ratio: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay from `base_lr` to `base_lr * min_lr_ratio`."""
    stage_steps = max(1, int(stage_steps))
    w = max(0, min(int(warmup_steps), stage_steps))
    s = max(0, int(local_step))

    if w > 0 and s < w:
        return base_lr * float(s + 1) / float(w)

    decay_steps = max(1, stage_steps - w)
    progress = min(1.0, max(0.0, float(s - w) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def two_stage_cosine_lr(
    step: int,
    gate_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 0,
    stage2_warmup_steps: int | None = None,
) -> float:
    """Two-stage cosine LR schedule with a restart at `gate_steps`.

    - Stage 1 (`0 <= step < gate_steps`): warmup (`warmup_steps`) + cosine decay
      from `base_lr` to `base_lr * min_lr_ratio`.
    - Stage 2 (`step >= gate_steps`): restarts at `step == gate_steps` with
      warmup (`stage2_warmup_steps`, defaulting to `warmup_steps`) + cosine decay
      over `total_steps - gate_steps` down to `base_lr * min_lr_ratio`.

    Every method (R1, R2, R4, R5, R6, R7) evaluates this exact function across
    `step in [0, total_steps)` so all runs share the identical schedule.
    """
    if gate_steps <= 0 or total_steps <= 0:
        return _single_stage_cosine_lr(
            local_step=step,
            stage_steps=max(1, total_steps),
            base_lr=base_lr,
            min_lr_ratio=min_lr_ratio,
            warmup_steps=warmup_steps,
        )

    if step < gate_steps or total_steps <= gate_steps:
        return _single_stage_cosine_lr(
            local_step=step,
            stage_steps=gate_steps,
            base_lr=base_lr,
            min_lr_ratio=min_lr_ratio,
            warmup_steps=warmup_steps,
        )

    w2 = warmup_steps if stage2_warmup_steps is None else stage2_warmup_steps
    rec_steps = max(1, total_steps - gate_steps)
    return _single_stage_cosine_lr(
        local_step=step - gate_steps,
        stage_steps=rec_steps,
        base_lr=base_lr,
        min_lr_ratio=min_lr_ratio,
        warmup_steps=w2,
    )


def _infinite_batches(
    dataloader: Iterable[dict[str, torch.Tensor]],
) -> Iterator[dict[str, torch.Tensor]]:
    """Cycle through a dataloader indefinitely (raises if empty)."""
    while True:
        yielded = False
        for batch in dataloader:
            yielded = True
            yield batch
        if not yielded:
            raise ValueError("Training dataloader yielded zero batches.")


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _require_fp32(params: Iterable[torch.nn.Parameter]) -> None:
    """Raise if any trainable weight is not fp32.

    AdamW updates weights in place. In bf16, an update smaller than half the spacing
    between adjacent values rounds to zero, so most weights never change.
    """
    bad = sorted({str(p.dtype) for p in params if p.dtype != torch.float32})
    if bad:
        raise ValueError(
            f"Trainable weights must be fp32, got {', '.join(bad)}. "
            "Load the student in fp32 and set cfg.bf16=True for bf16 autocast."
        )


def _maybe_sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _write_config_json(save_dir: Path, filename: str, cfg: TrainConfig, extra: dict[str, Any]) -> None:
    payload = asdict(cfg)
    payload["save_dir"] = str(cfg.save_dir)
    payload.update(extra)
    (save_dir / filename).write_text(json.dumps(payload, indent=2) + "\n")


def run_gate_stage(
    model: Lfm2ForCausalLM,
    teacher: Lfm2ForCausalLM | None,
    dataloader: Iterable[dict[str, torch.Tensor]],
    cfg: TrainConfig,
    device: torch.device | str,
    gate_cfg: HardConcreteConfig | None = None,
) -> GateStageResult:
    """Run learned hard-concrete gate training (joint R2 or gates-only R3).

    Trains hard-concrete gates (and model weights unless `cfg.freeze_model_weights=True`)
    with chunked CE + KL distillation to a frozen unpruned teacher and a CoFi-style
    augmented Lagrangian size controller (`Adam(..., maximize=True)` for `lambda1, lambda2`
    with linear target ramp `1.0 -> target_kept_fraction` over the first `target_warmup_frac`
    of gate steps).

    After training, extracts the final hard binary mask + deterministic fractional
    gate values, folds fractional gates into `model`, and saves mask, logs, and checkpoint.
    """
    if cfg.gate_steps <= 0:
        raise ValueError(f"cfg.gate_steps must be positive, got {cfg.gate_steps}")

    torch.manual_seed(cfg.seed)
    dev = torch.device(device)
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / "gate_metrics.jsonl"
    mask_path = save_dir / "mask.pt"
    frac_path = save_dir / "fractional_gates.pt"
    ckpt_dir = save_dir / "gate_checkpoint"

    _write_config_json(save_dir, "gate_config.json", cfg, {"stage": "gate"})

    use_bf16 = bool(cfg.bf16) and dev.type in ("cuda", "cpu")
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    orig_req_grad = [p.requires_grad for p in model.parameters()]
    if cfg.freeze_model_weights:
        for p in model.parameters():
            p.requires_grad_(False)
    else:
        for p in model.parameters():
            p.requires_grad_(True)

    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    model.train()
    wrapper = GatedLfm2Wrapper(model, mode="learned", gate_cfg=gate_cfg)
    assert wrapper.gates is not None
    wrapper.gates.train()

    controller = LagrangianSizeController(
        init_lambda1=cfg.init_lambda1,
        init_lambda2=cfg.init_lambda2,
    ).to(device=dev)

    model_params = [p for p in model.parameters() if p.requires_grad]
    _require_fp32(model_params)
    model_opt = (
        torch.optim.AdamW(model_params, lr=cfg.model_lr, weight_decay=cfg.weight_decay)
        if model_params
        else None
    )
    gate_opt = torch.optim.AdamW(
        wrapper.gates.parameters(),
        lr=cfg.gate_lr,
        weight_decay=cfg.gate_weight_decay,
    )
    lag_opt = torch.optim.Adam(controller.parameters(), lr=cfg.lag_lr, maximize=True)

    lr_gate_steps = cfg.gate_steps if cfg.lr_gate_steps is None else cfg.lr_gate_steps
    lr_total_steps = (
        cfg.gate_steps + cfg.recovery_steps
        if cfg.lr_total_steps is None
        else cfg.lr_total_steps
    )

    batch_iter = _infinite_batches(dataloader)
    metrics: list[dict[str, Any]] = []
    tokens_seen = 0

    try:
        with log_path.open("w", encoding="utf-8") as log_f:
            for step in range(cfg.gate_steps):
                t0 = time.perf_counter()
                global_step = cfg.lr_step_offset + step
                cur_lr = two_stage_cosine_lr(
                    step=global_step,
                    gate_steps=lr_gate_steps,
                    total_steps=lr_total_steps,
                    base_lr=cfg.model_lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                    warmup_steps=cfg.warmup_steps,
                    stage2_warmup_steps=cfg.stage2_warmup_steps,
                )
                if model_opt is not None:
                    _set_optimizer_lr(model_opt, cur_lr)
                    model_opt.zero_grad(set_to_none=True)
                gate_opt.zero_grad(set_to_none=True)
                lag_opt.zero_grad(set_to_none=True)

                target_kept = LagrangianSizeController.target_kept_at_step(
                    step=step,
                    total_gate_steps=cfg.gate_steps,
                    target_kept=cfg.target_kept_fraction,
                    warmup_frac=cfg.target_warmup_frac,
                )

                ce_accum = 0.0
                kl_accum = 0.0
                step_tokens = 0

                for _ in range(cfg.grad_accum_steps):
                    batch = next(batch_iter)
                    input_ids = batch["input_ids"].to(device=dev, non_blocking=True)
                    labels = batch.get("labels", input_ids).to(device=dev, non_blocking=True)
                    attention_mask = batch.get("attention_mask")
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device=dev, non_blocking=True)

                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        s_hidden = forward_hidden_states(
                            wrapper,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                        )
                        if teacher is not None and cfg.kl_weight != 0.0:
                            with torch.no_grad():
                                t_hidden = teacher.model(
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
                        teacher_lm_head=teacher.lm_head if teacher is not None else None,
                        labels=labels,
                        ce_weight=cfg.ce_weight,
                        kl_weight=cfg.kl_weight,
                        temperature=cfg.temperature,
                        chunk_size=cfg.loss_chunk_size,
                    )
                    (loss_out.total / float(cfg.grad_accum_steps)).backward()
                    wrapper.clear_active_gates()

                    ce_accum += float(loss_out.ce.detach().item()) / float(cfg.grad_accum_steps)
                    kl_accum += float(loss_out.kl.detach().item()) / float(cfg.grad_accum_steps)
                    step_tokens += int(input_ids.numel())

                # Lagrangian size penalty in fp32 (independent of batch, once per step)
                exp_kept = wrapper.gates.expected_kept_fraction()
                lag_loss, shadow_price = controller(exp_kept, target_kept)
                lag_loss.backward()

                if model_opt is not None:
                    if cfg.max_grad_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(model_params, cfg.max_grad_norm)
                    model_opt.step()
                gate_opt.step()
                lag_opt.step()

                _maybe_sync_device(dev)
                elapsed = max(1e-9, time.perf_counter() - t0)
                tokens_seen += step_tokens

                should_log = (
                    step == 0
                    or (step + 1) % max(1, cfg.log_interval) == 0
                    or step == cfg.gate_steps - 1
                )
                if should_log:
                    record: dict[str, Any] = {
                        "step": step,
                        "global_step": global_step,
                        "tokens": tokens_seen,
                        "ce_loss": ce_accum,
                        "kl_loss": kl_accum,
                        "lag_loss": float(lag_loss.detach().item()),
                        "total_loss": cfg.ce_weight * ce_accum
                        + cfg.kl_weight * kl_accum
                        + float(lag_loss.detach().item()),
                        "expected_kept": float(exp_kept.detach().item()),
                        "target_kept": float(target_kept),
                        "shadow_price": float(shadow_price.item()),
                        "lambda1": float(controller.lambda1.detach().item()),
                        "lambda2": float(controller.lambda2.detach().item()),
                        "model_lr": float(cur_lr if model_opt is not None else 0.0),
                        "tok_per_sec": float(step_tokens) / elapsed,
                    }
                    metrics.append(record)
                    log_f.write(json.dumps(record) + "\n")
                    log_f.flush()

        # Extract final binary mask + deterministic fractional gate values
        binary_mask, fractional_gates = wrapper.gates.extract_final_mask(
            target_kept_fraction=cfg.target_kept_fraction,
            prob_threshold=cfg.prob_threshold,
            include_fractional_values=True,
        )
        extra_meta = {
            "method": "R3_gates_only" if cfg.freeze_model_weights else "R2_learned_joint",
            "freeze_model_weights": cfg.freeze_model_weights,
            "gate_steps": cfg.gate_steps,
            "tokens": tokens_seen,
            "final_shadow_price": float(metrics[-1]["shadow_price"]) if metrics else 0.0,
        }
        binary_mask.metadata.update(extra_meta)
        fractional_gates.metadata.update(extra_meta)
        spec = wrapper.spec
    finally:
        wrapper.remove_hooks()
        for p, rg in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(rg)

    # Fold fractional gate values into model weights and save artifacts
    fold_gates_into_model(model, fractional_gates, spec=spec)
    binary_mask.save(mask_path)
    fractional_gates.save(frac_path)
    model.save_pretrained(ckpt_dir)

    return GateStageResult(
        binary_mask=binary_mask,
        fractional_gates=fractional_gates,
        metrics=metrics,
        mask_path=mask_path,
        fractional_gates_path=frac_path,
        checkpoint_dir=ckpt_dir,
        log_path=log_path,
    )


def run_recovery_stage(
    model: Lfm2ForCausalLM,
    teacher: Lfm2ForCausalLM | None,
    dataloader: Iterable[dict[str, torch.Tensor]],
    cfg: TrainConfig,
    device: torch.device | str,
    mask: GateValues | None = None,
) -> RecoveryStageResult:
    """Run recovery training under a fixed 0/1 mask (or unmasked for R1).

    Uses chunked CE + KL distillation to a frozen unpruned teacher and the shared
    `two_stage_cosine_lr` schedule. Saves final HF checkpoint and JSONL metrics.
    """
    if cfg.recovery_steps <= 0:
        raise ValueError(f"cfg.recovery_steps must be positive, got {cfg.recovery_steps}")

    torch.manual_seed(cfg.seed)
    dev = torch.device(device)
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / "recovery_metrics.jsonl"
    ckpt_dir = save_dir / "recovery_checkpoint"

    _write_config_json(
        save_dir,
        "recovery_config.json",
        cfg,
        {"stage": "recovery", "has_mask": mask is not None},
    )

    use_bf16 = bool(cfg.bf16) and dev.type in ("cuda", "cpu")
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    _require_fp32(model.parameters())
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()

    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    if mask is not None:
        dev_mask = mask.to(device=dev, dtype=torch.float32)
        wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=dev_mask)
    else:
        wrapper = GatedLfm2Wrapper(model, mode="disabled")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.model_lr,
        weight_decay=cfg.weight_decay,
    )

    lr_gate_steps = cfg.gate_steps if cfg.lr_gate_steps is None else cfg.lr_gate_steps
    lr_total_steps = (
        cfg.lr_step_offset + cfg.recovery_steps
        if cfg.lr_total_steps is None
        else cfg.lr_total_steps
    )

    batch_iter = _infinite_batches(dataloader)
    metrics: list[dict[str, Any]] = []
    tokens_seen = 0

    try:
        with log_path.open("w", encoding="utf-8") as log_f:
            for step in range(cfg.recovery_steps):
                t0 = time.perf_counter()
                global_step = cfg.lr_step_offset + step
                cur_lr = two_stage_cosine_lr(
                    step=global_step,
                    gate_steps=lr_gate_steps,
                    total_steps=lr_total_steps,
                    base_lr=cfg.model_lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                    warmup_steps=cfg.warmup_steps,
                    stage2_warmup_steps=cfg.stage2_warmup_steps,
                )
                _set_optimizer_lr(optimizer, cur_lr)
                optimizer.zero_grad(set_to_none=True)

                ce_accum = 0.0
                kl_accum = 0.0
                step_tokens = 0

                for _ in range(cfg.grad_accum_steps):
                    batch = next(batch_iter)
                    input_ids = batch["input_ids"].to(device=dev, non_blocking=True)
                    labels = batch.get("labels", input_ids).to(device=dev, non_blocking=True)
                    attention_mask = batch.get("attention_mask")
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device=dev, non_blocking=True)

                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        s_hidden = forward_hidden_states(
                            wrapper,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                        )
                        if teacher is not None and cfg.kl_weight != 0.0:
                            with torch.no_grad():
                                t_hidden = teacher.model(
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
                        teacher_lm_head=teacher.lm_head if teacher is not None else None,
                        labels=labels,
                        ce_weight=cfg.ce_weight,
                        kl_weight=cfg.kl_weight,
                        temperature=cfg.temperature,
                        chunk_size=cfg.loss_chunk_size,
                    )
                    (loss_out.total / float(cfg.grad_accum_steps)).backward()

                    ce_accum += float(loss_out.ce.detach().item()) / float(cfg.grad_accum_steps)
                    kl_accum += float(loss_out.kl.detach().item()) / float(cfg.grad_accum_steps)
                    step_tokens += int(input_ids.numel())

                if cfg.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                _maybe_sync_device(dev)
                elapsed = max(1e-9, time.perf_counter() - t0)
                tokens_seen += step_tokens

                should_log = (
                    step == 0
                    or (step + 1) % max(1, cfg.log_interval) == 0
                    or step == cfg.recovery_steps - 1
                )
                if should_log:
                    record: dict[str, Any] = {
                        "step": step,
                        "global_step": global_step,
                        "tokens": tokens_seen,
                        "ce_loss": ce_accum,
                        "kl_loss": kl_accum,
                        "total_loss": cfg.ce_weight * ce_accum + cfg.kl_weight * kl_accum,
                        "model_lr": float(cur_lr),
                        "tok_per_sec": float(step_tokens) / elapsed,
                    }
                    metrics.append(record)
                    log_f.write(json.dumps(record) + "\n")
                    log_f.flush()
    finally:
        wrapper.remove_hooks()

    model.save_pretrained(ckpt_dir)
    if mask is not None and not (save_dir / "mask.pt").exists():
        mask.save(save_dir / "mask.pt")

    return RecoveryStageResult(
        metrics=metrics,
        checkpoint_dir=ckpt_dir,
        log_path=log_path,
    )

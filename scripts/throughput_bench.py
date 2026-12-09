#!/usr/bin/env python3
"""2-minute throughput benchmark comparing dense recovery vs joint gate+KL stage.

Measures actual tokens/sec and peak GPU memory for both training stages on LFM2
and prints projected wall-clock time for 200M tokens (Tier 1 budget in PLAN.md).

Usage:
    python scripts/throughput_bench.py --bf16 --grad-checkpointing
    python scripts/throughput_bench.py --random-init-350m --bf16 --duration-sec 60
"""

from __future__ import annotations

import argparse
import time

import torch
from transformers import Lfm2ForCausalLM

from lfm2_prune.baselines import forward_hidden_states
from lfm2_prune.config import LFM25_350M_MODEL_ID, LFM2ArchSpec, make_lfm2_350m_config
from lfm2_prune.gates import LagrangianSizeController
from lfm2_prune.losses import chunked_ce_kl_loss
from lfm2_prune.masks import GateValues
from lfm2_prune.wrapper import GatedLfm2Wrapper


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=LFM25_350M_MODEL_ID)
    p.add_argument(
        "--random-init-350m",
        action="store_true",
        help="Benchmark random-initialized 350M config without downloading weights.",
    )
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--loss-chunk-size", type=int, default=1024)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument(
        "--duration-sec",
        type=float,
        default=60.0,
        help="Seconds to benchmark each mode (60s x 2 modes = 2 minutes total).",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional hard cap on measured steps per mode.",
    )
    p.add_argument("--project-tokens", type=int, default=200_000_000)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _peak_mem_gb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated(dev) / (1024.0**3)
    return 0.0


def _bench_mode(
    mode: str,
    model: Lfm2ForCausalLM,
    teacher: Lfm2ForCausalLM,
    args: argparse.Namespace,
    dev: torch.device,
) -> dict[str, float]:
    spec = LFM2ArchSpec.from_model(model)
    use_bf16 = bool(args.bf16) and dev.type in ("cuda", "cpu")
    vocab_size = model.config.vocab_size

    if mode == "recovery":
        mask = GateValues.ones(spec, device=dev, dtype=torch.float32)
        wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=mask)
        gate_opt = None
        controller = None
        lag_opt = None
    else:
        wrapper = GatedLfm2Wrapper(model, mode="learned")
        assert wrapper.gates is not None
        gate_opt = torch.optim.AdamW(wrapper.gates.parameters(), lr=1e-1)
        controller = LagrangianSizeController().to(dev)
        lag_opt = torch.optim.Adam(controller.parameters(), lr=1e-1, maximize=True)

    model_opt = torch.optim.AdamW(model.parameters(), lr=3e-5)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tokens_per_step = args.seq_len * args.micro_batch_size * args.grad_accum_steps

    def _run_step() -> None:
        model_opt.zero_grad(set_to_none=True)
        if gate_opt is not None:
            gate_opt.zero_grad(set_to_none=True)
        if lag_opt is not None:
            lag_opt.zero_grad(set_to_none=True)

        for _ in range(args.grad_accum_steps):
            input_ids = torch.randint(
                0, vocab_size, (args.micro_batch_size, args.seq_len), device=dev
            )
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                s_h = forward_hidden_states(wrapper, input_ids=input_ids)
                with torch.no_grad():
                    t_h = teacher.model(input_ids=input_ids, use_cache=False).last_hidden_state

            loss_out = chunked_ce_kl_loss(
                student_hidden=s_h,
                teacher_hidden=t_h,
                student_lm_head=model.lm_head,
                teacher_lm_head=teacher.lm_head,
                labels=input_ids,
                ce_weight=1.0,
                kl_weight=1.0,
                chunk_size=args.loss_chunk_size,
            )
            (loss_out.total / float(args.grad_accum_steps)).backward()
            if mode == "gate":
                wrapper.clear_active_gates()

        if mode == "gate":
            assert wrapper.gates is not None and controller is not None
            exp_kept = wrapper.gates.expected_kept_fraction()
            lag_loss, _ = controller(exp_kept, 0.5)
            lag_loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        model_opt.step()
        if gate_opt is not None:
            gate_opt.step()
        if lag_opt is not None:
            lag_opt.step()

    try:
        for _ in range(args.warmup_steps):
            _run_step()
        _sync(dev)

        steps = 0
        t0 = time.perf_counter()
        while True:
            _run_step()
            _sync(dev)
            steps += 1
            elapsed = time.perf_counter() - t0
            if args.max_steps is not None and steps >= args.max_steps:
                break
            if elapsed >= args.duration_sec:
                break
        total_elapsed = max(1e-9, time.perf_counter() - t0)
        tps = (steps * tokens_per_step) / total_elapsed
        peak_gb = _peak_mem_gb(dev)
    finally:
        wrapper.remove_hooks()

    return {
        "steps": float(steps),
        "elapsed_sec": total_elapsed,
        "tok_per_sec": tps,
        "peak_mem_gb": peak_gb,
    }


def main() -> None:
    args = parse_args()
    dev = torch.device(args.device)
    # Match scripts/train.py: fp32 student, bf16 teacher.
    teacher_dtype = torch.bfloat16 if args.bf16 else torch.float32

    if args.random_init_350m:
        print(f"Building random-init LFM2-350M on {dev} (teacher {teacher_dtype})...")
        cfg = make_lfm2_350m_config()
        model = Lfm2ForCausalLM(cfg).to(device=dev, dtype=torch.float32)
        teacher = Lfm2ForCausalLM(cfg).to(device=dev, dtype=teacher_dtype)
    else:
        print(f"Loading {args.model_id} on {dev} (teacher {teacher_dtype})...")
        model = Lfm2ForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32).to(dev)
        teacher = Lfm2ForCausalLM.from_pretrained(args.model_id, torch_dtype=teacher_dtype).to(dev)

    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    print(
        f"Benchmark config: seq_len={args.seq_len}, micro_bs={args.micro_batch_size}, "
        f"grad_accum={args.grad_accum_steps}, chunk_size={args.loss_chunk_size}, bf16={args.bf16}"
    )

    rec_stats = _bench_mode("recovery", model, teacher, args, dev)
    gate_stats = _bench_mode("gate", model, teacher, args, dev)

    rec_tps = rec_stats["tok_per_sec"]
    gate_tps = gate_stats["tok_per_sec"]
    overhead_ratio = rec_tps / max(1e-9, gate_tps)

    # Tier 1 projection: 200M tokens (~20M gate + 180M recovery across R2/R4/R5)
    gate_20m_min = (20_000_000 / max(1e-9, gate_tps)) / 60.0
    rec_180m_min = (180_000_000 / max(1e-9, rec_tps)) / 60.0
    proj_rec_only_min = (args.project_tokens / max(1e-9, rec_tps)) / 60.0
    proj_gate_only_min = (args.project_tokens / max(1e-9, gate_tps)) / 60.0

    print("\n=== Throughput Benchmark Results ===")
    print(
        f"Recovery (fixed mask + CE+KL): {rec_tps:,.0f} tok/s "
        f"({int(rec_stats['steps'])} steps in {rec_stats['elapsed_sec']:.1f}s, "
        f"peak_mem={rec_stats['peak_mem_gb']:.2f} GB)"
    )
    print(
        f"Gate stage (joint + CE+KL+Lag): {gate_tps:,.0f} tok/s "
        f"({int(gate_stats['steps'])} steps in {gate_stats['elapsed_sec']:.1f}s, "
        f"peak_mem={gate_stats['peak_mem_gb']:.2f} GB)"
    )
    print(f"Gate-stage slowdown factor: {overhead_ratio:.3f}x")
    print(f"\nProjected wall-clock for {args.project_tokens:,} tokens:")
    print(f"  All recovery:            {proj_rec_only_min:.1f} min ({proj_rec_only_min / 60.0:.2f} h)")
    print(f"  All gate stage:          {proj_gate_only_min:.1f} min ({proj_gate_only_min / 60.0:.2f} h)")
    print(
        f"  Tier 1 mix (20M gate + 180M rec): "
        f"{gate_20m_min + rec_180m_min:.1f} min ({(gate_20m_min + rec_180m_min) / 60.0:.2f} h)"
    )


if __name__ == "__main__":
    main()

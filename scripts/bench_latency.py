#!/usr/bin/env python3
"""Stretch latency benchmark comparing unpruned vs physically pruned LFM2 shapes.

Measures both prefill latency and cached token-by-token decode latency across
unpruned (R0) and physically pruned shapes (R2 learned, R4 global, R5 uniform,
R6 layer-drop) via `physically_prune_model`.

Supports `--random-weights` (and `--synthetic-shapes`) fallback per PLAN.md so
shape latency can be benchmarked cleanly even without pretrained weights or
trained masks.

Examples:
  # Benchmark saved masks on LFM2.5-350M-Base (or random weights fallback)
  python scripts/bench_latency.py --random-weights \
      --mask R2=masks/r2_50.pt --mask R4=masks/r4_50.pt \
      --mask R5=masks/r5_50.pt --mask R6=masks/r6_49.pt \
      --bf16 --output results/latency.json

  # Quick synthetic shape benchmark with random 350M weights (or --tiny on CPU)
  python scripts/bench_latency.py --random-weights --synthetic-shapes --tiny
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import Lfm2Config, Lfm2ForCausalLM

from lfm2_prune.accounting import count_exact_int, total_prunable_params
from lfm2_prune.config import LFM25_350M_MODEL_ID, LFM2ArchSpec, make_lfm2_350m_config
from lfm2_prune.masks import GateValues
from lfm2_prune.physical_prune import count_model_prunable_params, physically_prune_model


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _summarize_timings(ms_samples: list[float]) -> dict[str, float]:
    arr = np.asarray(ms_samples, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p95_ms": float(np.quantile(arr, 0.95)),
        "min_ms": float(np.min(arr)),
    }


@torch.no_grad()
def benchmark_model_latency(
    model: Lfm2ForCausalLM,
    batch_size: int = 1,
    prompt_len: int = 512,
    decode_steps: int = 64,
    warmup: int = 5,
    iters: int = 20,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark prefill and cached autoregressive decode latency on `model`."""
    dev = torch.device(device)
    model.eval()
    vocab = int(model.config.vocab_size)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    prompt_ids = torch.randint(0, vocab, (batch_size, prompt_len), generator=gen, dtype=torch.long).to(dev)
    decode_toks = torch.randint(0, vocab, (decode_steps, batch_size, 1), generator=gen, dtype=torch.long).to(dev)

    # 1. Prefill benchmark (no cache allocation overhead)
    for _ in range(warmup):
        _ = model(input_ids=prompt_ids, use_cache=False)
    _sync_device(dev)

    prefill_ms: list[float] = []
    for _ in range(iters):
        _sync_device(dev)
        t0 = time.perf_counter()
        _ = model(input_ids=prompt_ids, use_cache=False)
        _sync_device(dev)
        prefill_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Cached token-by-token decode benchmark
    def _run_decode_once() -> float:
        out = model(input_ids=prompt_ids, use_cache=True)
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        use_cache_kwarg = hasattr(out, "cache")

        _sync_device(dev)
        t0 = time.perf_counter()
        for step in range(decode_steps):
            pos = torch.full((batch_size, 1), prompt_len + step, dtype=torch.long, device=dev)
            if use_cache_kwarg:
                out = model(input_ids=decode_toks[step], cache=cache, position_ids=pos, use_cache=True)
                cache = out.cache
            else:
                out = model(input_ids=decode_toks[step], past_key_values=cache, position_ids=pos, use_cache=True)
                cache = out.past_key_values
        _sync_device(dev)
        return (time.perf_counter() - t0) * 1000.0

    for _ in range(warmup):
        _ = _run_decode_once()
    _sync_device(dev)

    decode_total_ms: list[float] = []
    for _ in range(iters):
        decode_total_ms.append(_run_decode_once())

    prefill_stats = _summarize_timings(prefill_ms)
    decode_stats = _summarize_timings(decode_total_ms)
    decode_ms_per_tok = decode_stats["median_ms"] / max(decode_steps, 1)

    return {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "prefill": prefill_stats,
        "prefill_tok_per_s": float((batch_size * prompt_len) / (prefill_stats["median_ms"] / 1000.0)),
        "decode_total": decode_stats,
        "decode_ms_per_token": float(decode_ms_per_tok),
        "decode_tok_per_s": float((batch_size * decode_steps) / (decode_stats["median_ms"] / 1000.0)),
    }


def make_synthetic_masks(spec: LFM2ArchSpec, target_fraction: float = 0.5, seed: int = 42) -> dict[str, GateValues]:
    """Construct representative synthetic masks matching R5 uniform, R2/R4 nonuniform, and R6 layer-drop."""
    gen = torch.Generator().manual_seed(seed)

    # R5 Uniform ~50%
    r5 = GateValues.ones(spec)
    for ls in spec.layers:
        l = ls.layer_idx
        n_mlp = max(1, int(round(ls.intermediate_size * target_fraction)))
        r5.neuron[l].zero_()
        r5.neuron[l][:n_mlp] = 1.0
        if ls.is_attention:
            # Keep full KV groups uniformly
            n_kv = max(1, int(round(ls.num_kv_heads * target_fraction)))
            n_q = n_kv * ls.group_size
            r5.head[l].zero_()
            r5.head[l][:n_q] = 1.0
        else:
            n_c = max(1, int(round(ls.conv_channels * target_fraction)))
            r5.conv[l].zero_()
            r5.conv[l][:n_c] = 1.0

    # R2-like learned nonuniform (~50%): higher survival in early/late layers + ragged GQA
    r2 = GateValues.ones(spec)
    n_layers = spec.num_layers
    for ls in spec.layers:
        l = ls.layer_idx
        # U-shaped depth profile centered around target_fraction
        depth_pos = abs((2.0 * l / max(n_layers - 1, 1)) - 1.0)
        frac = min(0.95, max(0.15, target_fraction - 0.25 + 0.50 * depth_pos))
        n_mlp = max(1, int(round(ls.intermediate_size * frac)))
        r2.neuron[l].zero_()
        r2.neuron[l][:n_mlp] = 1.0
        if ls.is_attention:
            # Include ragged GQA head counts
            keep_q = max(1, int(round(ls.num_heads * min(0.95, frac + 0.1))))
            perm = torch.randperm(ls.num_heads, generator=gen)[:keep_q]
            r2.head[l].zero_()
            r2.head[l][perm] = 1.0
        else:
            n_c = max(1, int(round(ls.conv_channels * min(0.95, frac + 0.05))))
            r2.conv[l].zero_()
            r2.conv[l][:n_c] = 1.0

    # R6 Layer dropping: drop ~half of conv layers (matches PLAN.md 8/10 conv layers -> 48.9% on 350M)
    r6 = GateValues.ones(spec)
    conv_idxs = list(spec.conv_layer_indices)
    n_drop = max(1, int(round(len(conv_idxs) * 0.8 * (1.0 - target_fraction) / 0.5)))
    n_drop = min(len(conv_idxs), n_drop)
    for l in conv_idxs[-n_drop:]:
        r6.op[l] = 0.0
        r6.mlp[l] = 0.0
    r6 = r6.canonicalize_hard_mask()

    return {
        "R2_synth_nonuniform": r2.canonicalize_hard_mask(),
        "R5_synth_uniform": r5.canonicalize_hard_mask(),
        "R6_synth_layer_drop": r6,
    }


def _make_tiny_config() -> Lfm2Config:
    return Lfm2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        block_auto_adjust_ff_dim=False,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=4,
        full_attn_idxs=[1, 4],
        conv_L_cache=3,
        conv_bias=False,
        tie_word_embeddings=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark prefill & decode latency of physically pruned LFM2 shapes.")
    parser.add_argument("--model", type=str, default=LFM25_350M_MODEL_ID, help="HF model ID or checkpoint dir.")
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="Instantiate random weights matching LFM2.5-350M-Base (or --tiny) without loading a checkpoint.",
    )
    parser.add_argument("--tiny", action="store_true", help="Use tiny 6-layer LFM2 config (implies --random-weights).")
    parser.add_argument(
        "--mask",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Mask to benchmark (repeatable), e.g. --mask R2=masks/r2_50.pt.",
    )
    parser.add_argument(
        "--synthetic-shapes",
        action="store_true",
        help="Include synthetic nonuniform/uniform/layer-drop 50%% masks for shape timing.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    dtype = torch.bfloat16 if args.bf16 else torch.float32

    torch.manual_seed(args.seed)
    if args.tiny:
        base_model = Lfm2ForCausalLM(_make_tiny_config()).to(device=device, dtype=dtype).eval()
    elif args.random_weights:
        base_model = Lfm2ForCausalLM(make_lfm2_350m_config()).to(device=device, dtype=dtype).eval()
    else:
        base_model = Lfm2ForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    spec = LFM2ArchSpec.from_model(base_model)
    full_prunable = total_prunable_params(spec)

    named_masks: list[tuple[str, GateValues | None]] = [("R0_unpruned", None)]
    for item in args.mask:
        if "=" in item:
            name, path_str = item.split("=", 1)
        else:
            path_str = item
            name = Path(path_str).stem
        named_masks.append((name, GateValues.load(path_str, map_location="cpu")))

    if args.synthetic_shapes:
        for name, m in make_synthetic_masks(spec, target_fraction=0.5, seed=args.seed).items():
            named_masks.append((name, m))

    results: list[dict[str, Any]] = []
    base_prefill_ms: float | None = None
    base_decode_ms: float | None = None

    print(
        f"[bench_latency] device={device} dtype={dtype} batch={args.batch_size} "
        f"prompt_len={args.prompt_len} decode_steps={args.decode_steps} iters={args.iters}"
    )

    for name, mask in named_masks:
        if mask is None:
            model = base_model
            kept_params = full_prunable
        else:
            model = physically_prune_model(base_model, mask, spec).to(device=device, dtype=dtype).eval()
            kept_params = count_model_prunable_params(model)
            expected_kept = count_exact_int(mask, spec)
            if kept_params != expected_kept:
                raise RuntimeError(f"Physical param mismatch for {name}: {kept_params} != {expected_kept}")

        bench = benchmark_model_latency(
            model,
            batch_size=args.batch_size,
            prompt_len=args.prompt_len,
            decode_steps=args.decode_steps,
            warmup=args.warmup,
            iters=args.iters,
            device=device,
            seed=args.seed,
        )
        if base_prefill_ms is None:
            base_prefill_ms = bench["prefill"]["median_ms"]
            base_decode_ms = bench["decode_total"]["median_ms"]

        prefill_speedup = base_prefill_ms / bench["prefill"]["median_ms"]
        decode_speedup = base_decode_ms / bench["decode_total"]["median_ms"]

        row = {
            "name": name,
            "prunable_params_kept": kept_params,
            "prunable_params_total": full_prunable,
            "kept_pct": 100.0 * kept_params / full_prunable,
            "prefill_speedup": prefill_speedup,
            "decode_speedup": decode_speedup,
            **bench,
        }
        results.append(row)

        # Free pruned copy promptly on GPU
        if mask is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("\n| Shape | Kept (%) | Prefill (ms) | Prefill Speedup | Decode (ms/tok) | Decode tok/s | Decode Speedup |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        print(
            f"| {r['name']} | {r['kept_pct']:.1f} | {r['prefill']['median_ms']:.2f} | "
            f"{r['prefill_speedup']:.2f}x | {r['decode_ms_per_token']:.2f} | "
            f"{r['decode_tok_per_s']:.1f} | {r['decode_speedup']:.2f}x |"
        )

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": str(device),
            "dtype": str(dtype),
            "config": {
                "batch_size": args.batch_size,
                "prompt_len": args.prompt_len,
                "decode_steps": args.decode_steps,
                "warmup": args.warmup,
                "iters": args.iters,
                "tiny": args.tiny,
                "random_weights": args.random_weights,
            },
            "results": results,
        }
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"\n[bench_latency] Saved benchmark JSON to '{out_p}'.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

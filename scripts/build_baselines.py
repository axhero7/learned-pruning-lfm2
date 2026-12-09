#!/usr/bin/env python3
"""Compute calibration importance scores & Block Influence and build baseline masks (R4, R5, R6, R7).

Usage:
    python scripts/build_baselines.py \
        --model-id LiquidAI/LFM2.5-350M-Base \
        --data-bin data/fineweb_edu/val.bin \
        --calib-tokens 2000000 \
        --target-kept 0.5 \
        --bf16 \
        --out-dir masks/50pct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import Lfm2ForCausalLM

from lfm2_prune.accounting import count_exact_int, total_prunable_params
from lfm2_prune.baselines import (
    build_global_importance_mask,
    build_layer_drop_mask,
    build_learned_shape_importance_mask,
    build_uniform_importance_mask,
    compute_block_influence,
    compute_gate_importance,
)
from lfm2_prune.config import LFM25_350M_MODEL_ID, LFM2ArchSpec
from lfm2_prune.data import TokenizedBinDataset
from lfm2_prune.masks import GateValues


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=LFM25_350M_MODEL_ID)
    p.add_argument("--data-bin", type=Path, required=True, help="Flat uint32/int32 token binary file.")
    p.add_argument("--data-dtype", choices=["uint32", "int32"], default="uint32")
    p.add_argument("--start-token", type=int, default=0)
    p.add_argument("--calib-tokens", type=int, default=2_000_000)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--target-kept", type=float, default=0.5)
    p.add_argument("--r6-mode", choices=["leq", "closest"], default="leq")
    p.add_argument("--r2-mask", type=Path, default=None, help="Optional R2 mask .pt to also build R7.")
    p.add_argument(
        "--load-importance",
        type=Path,
        default=None,
        help="Load precomputed importance.pt instead of re-running calibration.",
    )
    p.add_argument(
        "--load-bi",
        type=Path,
        default=None,
        help="Load precomputed block_influence.json instead of re-running calibration.",
    )
    p.add_argument("--skip-r6", action="store_true", help="Skip Block Influence & R6 mask.")
    p.add_argument("--use-kl-teacher", action="store_true", help="Include KL term in importance scoring.")
    p.add_argument("--loss-chunk-size", type=int, default=1024)
    p.add_argument("--no-prepend-bos", action="store_true", help="Do not prepend model BOS token to each sequence.")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args()


def _summarize_mask(name: str, mask: GateValues, spec: LFM2ArchSpec) -> dict:
    total = total_prunable_params(spec)
    kept = count_exact_int(mask, spec)
    frac = kept / float(total)
    print(f"[{name}] kept={kept:,} / {total:,} ({frac * 100:.2f}%)")
    return {"name": name, "kept_params": kept, "total_prunable": total, "kept_fraction": frac}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if args.bf16 else None

    model_dtype = torch.bfloat16 if args.bf16 else torch.float32
    print(f"Loading model {args.model_id} on {device} ({model_dtype})...")
    model = Lfm2ForCausalLM.from_pretrained(args.model_id, torch_dtype=model_dtype).to(device)
    model.eval()
    spec = LFM2ArchSpec.from_model(model)

    bos_token_id = None if args.no_prepend_bos else model.config.bos_token_id
    need_calib = args.load_importance is None or (not args.skip_r6 and args.load_bi is None)
    dataloader = None
    if need_calib:
        ds = TokenizedBinDataset(
            args.data_bin,
            seq_len=args.seq_len,
            start_token=args.start_token,
            max_tokens=args.calib_tokens + args.seq_len * args.batch_size,
            dtype=args.data_dtype,
            bos_token_id=bos_token_id,
        )
        dataloader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    # 1. Squared-gradient importance scores
    if args.load_importance is not None:
        print(f"Loading importance scores from {args.load_importance}")
        importance = GateValues.load(args.load_importance)
    else:
        assert dataloader is not None
        kl_teacher = model if args.use_kl_teacher else None
        print(f"Computing squared-gradient importance over {args.calib_tokens:,} tokens...")
        importance = compute_gate_importance(
            model=model,
            dataloader=dataloader,
            num_tokens=args.calib_tokens,
            device=device,
            kl_teacher=kl_teacher,
            chunk_size=args.loss_chunk_size,
            amp_dtype=amp_dtype,
        )
        imp_path = args.out_dir / "importance.pt"
        importance.save(imp_path)
        print(f"Saved importance scores -> {imp_path}")

    summary: dict[str, object] = {"target_kept": args.target_kept, "masks": []}

    # 2. R4 Global importance
    r4_mask = build_global_importance_mask(spec, importance, target_kept_fraction=args.target_kept)
    r4_path = args.out_dir / "r4_global_mask.pt"
    r4_mask.save(r4_path)
    summary["masks"].append(_summarize_mask("R4_global", r4_mask, spec))  # type: ignore[union-attr]

    # 3. R5 Uniform importance
    r5_mask = build_uniform_importance_mask(spec, importance, target_kept_fraction=args.target_kept)
    r5_path = args.out_dir / "r5_uniform_mask.pt"
    r5_mask.save(r5_path)
    summary["masks"].append(_summarize_mask("R5_uniform", r5_mask, spec))  # type: ignore[union-attr]

    # 4. R6 Layer dropping (ShortGPT Block Influence)
    if not args.skip_r6:
        if args.load_bi is not None:
            bi_data = json.loads(args.load_bi.read_text())
            bi = bi_data["block_influence"] if isinstance(bi_data, dict) else bi_data
        else:
            assert dataloader is not None
            print(f"Computing ShortGPT Block Influence over {args.calib_tokens:,} tokens...")
            bi = compute_block_influence(
                model=model,
                dataloader=dataloader,
                num_tokens=args.calib_tokens,
                device=device,
                amp_dtype=amp_dtype,
            )
            bi_path = args.out_dir / "block_influence.json"
            bi_path.write_text(json.dumps({"block_influence": bi}, indent=2) + "\n")
            print(f"Saved Block Influence -> {bi_path}")

        r6_mask = build_layer_drop_mask(
            spec,
            block_influence=bi,
            target_kept_fraction=args.target_kept,
            mode=args.r6_mode,
        )
        r6_path = args.out_dir / "r6_layer_drop_mask.pt"
        r6_mask.save(r6_path)
        info = _summarize_mask("R6_layer_drop", r6_mask, spec)
        info["dropped_layers"] = r6_mask.metadata["dropped_layers"]
        summary["masks"].append(info)  # type: ignore[union-attr]

    # 5. Optional R7 Learned shape + importance select
    if args.r2_mask is not None:
        print(f"Building R7 mask matching learned shape from {args.r2_mask}...")
        r2_mask = GateValues.load(args.r2_mask)
        r7_mask = build_learned_shape_importance_mask(spec, r2_mask=r2_mask, importance=importance)
        r7_path = args.out_dir / "r7_learned_shape_mask.pt"
        r7_mask.save(r7_path)
        summary["masks"].append(_summarize_mask("R7_learned_shape", r7_mask, spec))  # type: ignore[union-attr]

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved baseline summary -> {summary_path}")


if __name__ == "__main__":
    main()

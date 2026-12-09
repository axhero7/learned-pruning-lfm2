#!/usr/bin/env python3
"""CLI to generate publication-quality figures for LFM2 pruning experiments.

Supports generating any combination of:
  1. Per-layer unit survival heatmap from a saved `mask.pt`
  2. Accuracy (and optional PPL) vs prunable parameters kept from eval JSONs
  3. Gate training trajectory (expected kept fraction + shadow price) from a JSONL log

Examples:
  python scripts/plot_results.py \
      --survival-mask masks/r2_50.pt --survival-out figures/r2_50_heatmap.png \
      --eval-jsons results/r0.json results/r2_50.json results/r4_50.json results/r5_50.json \
      --acc-out figures/acc_vs_params.png \
      --trajectory-jsonl logs/r2_50_gates.jsonl --trajectory-out figures/r2_50_trajectory.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, Lfm2ForCausalLM

from lfm2_prune.config import LFM2ArchSpec, make_lfm2_350m_config
from lfm2_prune.masks import GateValues
from lfm2_prune.plotting import (
    plot_accuracy_vs_params,
    plot_gate_trajectory,
    plot_survival_heatmap,
)


def _build_arch_spec(model_or_config: str | None) -> LFM2ArchSpec:
    """Build LFM2ArchSpec on meta device (fast, zero weight memory/download by default)."""
    cfg = make_lfm2_350m_config() if model_or_config is None else AutoConfig.from_pretrained(model_or_config)
    with torch.device("meta"):
        meta_model = Lfm2ForCausalLM(cfg)
    return LFM2ArchSpec.from_model(meta_model)


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LFM2 pruning figures.")

    # Survival heatmap
    parser.add_argument("--survival-mask", type=str, default=None, help="Path to saved GateValues `.pt` mask.")
    parser.add_argument("--survival-out", type=str, default="figures/survival_heatmap.png")
    parser.add_argument("--survival-title", type=str, default=None)
    parser.add_argument(
        "--model-config",
        type=str,
        default=None,
        help="Optional HF model/config path if mask is not for LFM2.5-350M-Base.",
    )

    # Accuracy vs params
    parser.add_argument("--eval-jsons", nargs="+", default=None, help="Saved eval JSON files.")
    parser.add_argument("--acc-out", type=str, default="figures/accuracy_vs_params.png")
    parser.add_argument("--acc-title", type=str, default=None)
    parser.add_argument("--ppl-key", type=str, default="fineweb_ppl", help="PPL metric key (fineweb_ppl or wikitext2_ppl).")
    parser.add_argument("--no-ppl", action="store_true", help="Omit perplexity subplot.")

    # Gate trajectory
    parser.add_argument("--trajectory-jsonl", type=str, default=None, help="Path to gate training metrics `.jsonl`.")
    parser.add_argument("--trajectory-out", type=str, default="figures/gate_trajectory.png")
    parser.add_argument("--trajectory-title", type=str, default=None)

    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    did_anything = False

    if args.survival_mask is not None:
        spec = _build_arch_spec(args.model_config)
        mask = GateValues.load(args.survival_mask, map_location="cpu")
        out = plot_survival_heatmap(mask, spec, args.survival_out, title=args.survival_title, dpi=args.dpi)
        print(f"[plot_results] Saved survival heatmap -> {out}")
        did_anything = True

    if args.eval_jsons:
        records = [json.loads(Path(p).read_text()) for p in args.eval_jsons]
        out = plot_accuracy_vs_params(
            records,
            args.acc_out,
            title=args.acc_title,
            show_ppl=False if args.no_ppl else None,
            ppl_key=args.ppl_key,
            dpi=args.dpi,
        )
        print(f"[plot_results] Saved accuracy-vs-params figure -> {out}")
        did_anything = True

    if args.trajectory_jsonl is not None:
        rows = _load_jsonl(Path(args.trajectory_jsonl))
        out = plot_gate_trajectory(rows, args.trajectory_out, title=args.trajectory_title, dpi=args.dpi)
        print(f"[plot_results] Saved gate trajectory figure -> {out}")
        did_anything = True

    if not did_anything:
        print("[plot_results] Nothing requested. Pass --survival-mask, --eval-jsons, and/or --trajectory-jsonl.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

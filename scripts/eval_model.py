#!/usr/bin/env python3
"""Unified evaluation CLI for LFM2 unpruned (R0) and masked pruned runs.

Evaluates:
  - Exact mask survival summary (per-layer & overall prunable parameter counts)
  - Held-out FineWeb-Edu validation perplexity (from tokenized .bin / .npy / .pt)
  - WikiText-2 test perplexity (lazy `datasets` import)
  - lm-eval 0-shot benchmarks (`arc_easy,arc_challenge,hellaswag,piqa,winogrande`
    plus optional `--extras mmlu,triviaqa`) with `log_samples=True` and 10,000-resample
    bootstrap 95% CIs on every task + macro average.

Masked models use `GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=mask)` so
`lm-eval`'s `HFLM(pretrained=model, tokenizer=tokenizer)` runs transparently with
zero weight or config modification.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, Lfm2ForCausalLM

from lfm2_prune.config import LFM25_350M_MODEL_ID, LFM2ArchSpec
from lfm2_prune.eval_utils import (
    CORE_LM_EVAL_TASKS,
    bootstrap_ci,
    evaluate_perplexity,
    extract_lm_eval_bootstrap_stats,
    extract_scores_from_lm_eval_output,
    paired_macro_bootstrap_diff_ci,
    summarize_mask_survival,
)
from lfm2_prune.masks import GateValues
from lfm2_prune.wrapper import GatedLfm2Wrapper


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_token_bin(path: str | Path, dtype_name: str = "auto", max_tokens: int | None = None) -> np.ndarray:
    """Load tokenized 1D token IDs from `.bin`, `.npy`, or `.pt`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Token file not found: {p}")

    if p.suffix == ".npy":
        arr = np.load(p, mmap_mode="r")
        arr = np.asarray(arr).reshape(-1)
    elif p.suffix in (".pt", ".pth"):
        t = torch.load(p, map_location="cpu", weights_only=True)
        arr = t.numpy().reshape(-1) if isinstance(t, torch.Tensor) else np.asarray(t).reshape(-1)
    else:
        dt_str = dtype_name
        if dt_str == "auto":
            # Check sidecar metadata json if Track B saved one (e.g., val.bin.json or val.json)
            for sidecar in (p.with_suffix(p.suffix + ".json"), p.with_suffix(".json")):
                if sidecar.exists():
                    meta = json.loads(sidecar.read_text())
                    if "dtype" in meta:
                        dt_str = str(meta["dtype"])
                        break
            if dt_str == "auto":
                dt_str = "uint32"
        dtype_map = {
            "uint16": np.uint16,
            "uint32": np.uint32,
            "int32": np.int32,
            "int64": np.int64,
        }
        if dt_str not in dtype_map:
            raise ValueError(f"Unsupported bin dtype '{dt_str}'. Choose from {sorted(dtype_map)}")
        arr = np.memmap(p, dtype=dtype_map[dt_str], mode="r")

    if max_tokens is not None and max_tokens > 0:
        arr = arr[:max_tokens]
    return np.asarray(arr, dtype=np.int64)


def load_wikitext2_tokens(tokenizer: Any, max_tokens: int | None = None) -> np.ndarray:
    """Load and tokenize WikiText-2 raw test split lazily."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Evaluating WikiText-2 requires `datasets`. Install with `uv pip install datasets`."
        ) from exc

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(line for line in ds["text"] if line)
    encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    tokens = np.asarray(encoded["input_ids"], dtype=np.int64)
    if max_tokens is not None and max_tokens > 0:
        tokens = tokens[:max_tokens]
    return tokens


def _ppl_with_bootstrap(
    ppl_res: dict[str, Any],
    num_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    out = dict(ppl_res)
    if len(ppl_res["chunk_nlls"]) >= 2:
        nll_ci = bootstrap_ci(ppl_res["chunk_nlls"], num_resamples=num_bootstrap, seed=seed)
        out["nll_ci"] = nll_ci
        out["ppl_ci_low"] = float(math.exp(min(nll_ci["ci_low"], 700.0)))
        out["ppl_ci_high"] = float(math.exp(min(nll_ci["ci_high"], 700.0)))
    return out


def run_lm_eval(
    model: Lfm2ForCausalLM,
    tokenizer: Any,
    tasks: list[str],
    batch_size: str | int = "auto",
    limit: int | float | None = None,
    num_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Run lm-eval 0-shot evaluation with `log_samples=True` and compute bootstrap CIs."""
    try:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise ImportError(
            "Running --lm-eval requires `lm-eval`. Install with `uv pip install lm-eval`."
        ) from exc

    parsed_bs: int | str = batch_size
    if isinstance(batch_size, str) and batch_size.isdigit():
        parsed_bs = int(batch_size)

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=parsed_bs)
    raw = evaluator.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=0,
        log_samples=True,
        limit=limit,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
    )

    samples_by_task, metric_used = extract_scores_from_lm_eval_output(raw)
    boot_stats = extract_lm_eval_bootstrap_stats(
        samples_by_task,
        num_resamples=num_bootstrap,
        seed=seed,
        core_tasks=CORE_LM_EVAL_TASKS,
    )
    boot_stats["metric_used"] = metric_used
    boot_stats["raw_results"] = raw.get("results", {})
    return boot_stats, samples_by_task


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate unpruned or masked LFM2 models.")
    parser.add_argument("--model", type=str, default=LFM25_350M_MODEL_ID, help="HF model ID or local checkpoint dir.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer ID/dir (defaults to --model).")
    parser.add_argument("--mask", type=str, default=None, help="Optional GateValues `.pt` mask file (omit for R0).")
    parser.add_argument("--run-name", type=str, default=None, help="Run label (e.g. R0, R2_50, R4_50).")

    # Perplexity options
    parser.add_argument("--fineweb-val-bin", type=str, default=None, help="Path to FineWeb-Edu val tokens (.bin/.npy/.pt).")
    parser.add_argument("--bin-dtype", type=str, default="auto", choices=["auto", "uint16", "uint32", "int32", "int64"])
    parser.add_argument("--wikitext2", action="store_true", help="Evaluate WikiText-2 test perplexity.")
    parser.add_argument("--ppl-seq-len", type=int, default=1024)
    parser.add_argument("--ppl-stride", type=int, default=1024)
    parser.add_argument("--ppl-batch-size", type=int, default=4)
    parser.add_argument("--ppl-max-tokens", type=int, default=None, help="Optional token cap for quick PPL runs.")
    parser.add_argument("--no-prepend-bos", action="store_true", help="Do not prepend model BOS token to PPL windows.")

    # lm-eval options
    parser.add_argument("--lm-eval", action="store_true", help="Run 0-shot lm-eval benchmarks.")
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(CORE_LM_EVAL_TASKS),
        help="Comma-separated core lm-eval tasks.",
    )
    parser.add_argument("--extras", type=str, default=None, help="Optional extra lm-eval tasks (e.g. mmlu,triviaqa).")
    parser.add_argument("--lm-eval-batch-size", type=str, default="auto")
    parser.add_argument("--limit", type=float, default=None, help="Optional lm-eval per-task sample limit.")

    # Execution & output options
    parser.add_argument("--bf16", action="store_true", help="Load model in bfloat16 (default fp32).")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, mps, cpu.")
    parser.add_argument("--num-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, required=True, help="Output JSON path (e.g. results/r2_50.json).")
    parser.add_argument("--samples-output", type=str, default=None, help="Companion per-item samples JSON path.")
    parser.add_argument(
        "--compare-with",
        type=str,
        default=None,
        help="Optional path to another eval JSON (e.g. R4) to print paired bootstrap comparison.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    device = resolve_device(args.device)
    dtype = torch.bfloat16 if args.bf16 else torch.float32

    print(f"[eval_model] Loading model '{args.model}' on {device} (dtype={dtype})...")
    model = Lfm2ForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to(device)
    model.eval()

    spec = LFM2ArchSpec.from_model(model)
    wrapper: GatedLfm2Wrapper | None = None

    if args.mask is not None:
        print(f"[eval_model] Loading fixed mask from '{args.mask}'...")
        mask = GateValues.load(args.mask, map_location=device)
        wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=mask)
    else:
        mask = GateValues.ones(spec)

    survival = summarize_mask_survival(mask, spec)
    run_name = args.run_name or (Path(args.output).stem if args.output else ("R0" if args.mask is None else "masked"))
    print(
        f"[eval_model] Run={run_name} | Prunable kept: "
        f"{survival['prunable_params_kept']:,} / {survival['prunable_params_total']:,} "
        f"({survival['kept_pct']:.2f}%)"
    )

    result: dict[str, Any] = {
        "run_name": run_name,
        "model": args.model,
        "mask_path": str(args.mask) if args.mask is not None else None,
        "dtype": str(dtype),
        "device": str(device),
        "params_kept_pct": survival["kept_pct"],
        "survival": survival,
        "perplexity": {},
        "lm_eval": None,
        "samples_path": None,
    }

    tokenizer = None
    if args.wikitext2 or args.lm_eval:
        tok_src = args.tokenizer or args.model
        tokenizer = AutoTokenizer.from_pretrained(tok_src)

    bos_token_id = None if args.no_prepend_bos else model.config.bos_token_id
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # 1. FineWeb-Edu validation perplexity
        if args.fineweb_val_bin is not None:
            print(f"[eval_model] Evaluating FineWeb-Edu perplexity on '{args.fineweb_val_bin}'...")
            fw_tokens = load_token_bin(args.fineweb_val_bin, dtype_name=args.bin_dtype, max_tokens=args.ppl_max_tokens)
            fw_ppl = evaluate_perplexity(
                model,
                fw_tokens,
                seq_len=args.ppl_seq_len,
                stride=args.ppl_stride,
                batch_size=args.ppl_batch_size,
                device=device,
                show_progress=True,
                bos_token_id=bos_token_id,
            )
            result["perplexity"]["fineweb_edu"] = _ppl_with_bootstrap(fw_ppl, args.num_bootstrap, args.seed)
            print(
                f"  FineWeb-Edu PPL: {fw_ppl['ppl']:.4f} "
                f"(mean NLL={fw_ppl['mean_nll']:.5f}, tokens={fw_ppl['num_tokens']:,})"
            )

        # 2. WikiText-2 test perplexity
        if args.wikitext2:
            print("[eval_model] Evaluating WikiText-2 test perplexity...")
            wt2_tokens = load_wikitext2_tokens(tokenizer, max_tokens=args.ppl_max_tokens)
            wt2_ppl = evaluate_perplexity(
                model,
                wt2_tokens,
                seq_len=args.ppl_seq_len,
                stride=args.ppl_stride,
                batch_size=args.ppl_batch_size,
                device=device,
                show_progress=True,
                bos_token_id=bos_token_id,
            )
            result["perplexity"]["wikitext2"] = _ppl_with_bootstrap(wt2_ppl, args.num_bootstrap, args.seed + 1)
            print(
                f"  WikiText-2 PPL:  {wt2_ppl['ppl']:.4f} "
                f"(mean NLL={wt2_ppl['mean_nll']:.5f}, tokens={wt2_ppl['num_tokens']:,})"
            )

        # 3. lm-eval 0-shot benchmarks
        samples_by_task: dict[str, list[float]] | None = None
        if args.lm_eval:
            task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
            if args.extras:
                for extra in args.extras.split(","):
                    extra = extra.strip()
                    if extra and extra not in task_list:
                        task_list.append(extra)
            print(f"[eval_model] Running lm-eval 0-shot on tasks: {task_list}...")
            limit_val: int | float | None = args.limit
            if limit_val is not None and limit_val >= 1.0 and float(limit_val).is_integer():
                limit_val = int(limit_val)
            lm_stats, samples_by_task = run_lm_eval(
                model=model,
                tokenizer=tokenizer,
                tasks=task_list,
                batch_size=args.lm_eval_batch_size,
                limit=limit_val,
                num_bootstrap=args.num_bootstrap,
                seed=args.seed,
            )
            result["lm_eval"] = lm_stats

            samples_path = (
                Path(args.samples_output)
                if args.samples_output
                else out_path.with_name(f"{out_path.stem}_samples.json")
            )
            samples_path.parent.mkdir(parents=True, exist_ok=True)
            samples_payload = {
                "run_name": run_name,
                "metric_used": lm_stats["metric_used"],
                "samples": samples_by_task,
            }
            samples_path.write_text(json.dumps(samples_payload, indent=2))
            result["samples_path"] = str(samples_path)

            macro = lm_stats["macro"]
            print(
                f"  Macro 0-shot ({len(macro['tasks'])} tasks): "
                f"{macro['mean'] * 100:.2f}% "
                f"[95% CI: {macro['ci_low'] * 100:.2f}%, {macro['ci_high'] * 100:.2f}%]"
            )
            for t_name, t_stat in lm_stats["tasks"].items():
                print(
                    f"    - {t_name:15s}: {t_stat['mean'] * 100:.2f}% "
                    f"[{t_stat['ci_low'] * 100:.2f}%, {t_stat['ci_high'] * 100:.2f}%] (n={t_stat['n']})"
                )

        result["elapsed_seconds"] = round(time.time() - t_start, 2)
        out_path.write_text(json.dumps(result, indent=2))
        print(f"[eval_model] Saved results to '{out_path}'.")

        # Optional inline paired comparison
        if args.compare_with and samples_by_task is not None:
            other = json.loads(Path(args.compare_with).read_text())
            other_samples_path = other.get("samples_path")
            if other_samples_path and Path(other_samples_path).exists():
                other_samples = json.loads(Path(other_samples_path).read_text())["samples"]
                cmp = paired_macro_bootstrap_diff_ci(
                    samples_by_task,
                    other_samples,
                    num_resamples=args.num_bootstrap,
                    seed=args.seed,
                )
                m = cmp["macro"]
                print(
                    f"\n[Paired Bootstrap] {run_name} minus {other.get('run_name', args.compare_with)}:"
                )
                print(
                    f"  Macro diff: {m['mean_diff'] * 100:+.2f} pp "
                    f"[95% CI: {m['ci_low'] * 100:+.2f}, {m['ci_high'] * 100:+.2f}], p={m['p_value']:.4f}"
                )
    finally:
        if wrapper is not None:
            wrapper.remove_hooks()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

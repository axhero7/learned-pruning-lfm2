#!/usr/bin/env python3
"""Stream and tokenize HuggingFaceFW/fineweb-edu into deterministic uint32 binaries.

Writes held-out `val.bin` first (~2M tokens) followed by `train.bin` (~250M tokens)
so validation and training streams are strictly disjoint and every experiment
(R1-R7) sees the exact same FineWeb-Edu token order.

Usage:
    python scripts/prepare_data.py \
        --out-dir data/fineweb_edu \
        --train-tokens 250000000 \
        --val-tokens 2000000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=str,
        default="HuggingFaceFW/fineweb-edu",
        help="HuggingFace dataset ID to stream.",
    )
    p.add_argument(
        "--subset",
        type=str,
        default="sample-10BT",
        help="Dataset config/subset name (e.g. 'sample-10BT' or 'default').",
    )
    p.add_argument("--split", type=str, default="train", help="Dataset split.")
    p.add_argument(
        "--model-id",
        type=str,
        default="LiquidAI/LFM2.5-350M-Base",
        help="Tokenizer model ID.",
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/fineweb_edu"))
    p.add_argument("--train-tokens", type=int, default=250_000_000)
    p.add_argument("--val-tokens", type=int, default=2_000_000)
    p.add_argument("--text-column", type=str, default="text")
    p.add_argument("--batch-docs", type=int, default=256, help="Documents tokenized per batch.")
    p.add_argument(
        "--flush-tokens",
        type=int,
        default=1_000_000,
        help="Buffer size in tokens before flushing to disk.",
    )
    p.add_argument("--dtype", choices=["uint32", "int32"], default="uint32")
    return p.parse_args()


def _write_split(
    doc_iter,
    tokenizer,
    out_path: Path,
    target_tokens: int,
    text_column: str,
    batch_docs: int,
    flush_tokens: int,
    np_dtype: np.dtype,
    desc: str,
) -> tuple[int, int]:
    """Stream documents from `doc_iter`, tokenize, and write exact `target_tokens` to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eos_id = tokenizer.eos_token_id
    written = 0
    docs_used = 0
    buf: list[int] = []

    pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=desc)
    try:
        with out_path.open("wb") as f:
            while written < target_tokens:
                texts: list[str] = []
                for _ in range(batch_docs):
                    try:
                        row = next(doc_iter)
                    except StopIteration:
                        break
                    text = row.get(text_column, "")
                    if text:
                        texts.append(text)
                        docs_used += 1

                if not texts:
                    break

                encoded = tokenizer(
                    texts,
                    add_special_tokens=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )["input_ids"]

                for ids in encoded:
                    buf.extend(ids)
                    if eos_id is not None:
                        buf.append(int(eos_id))

                if len(buf) >= flush_tokens or written + len(buf) >= target_tokens:
                    remaining = target_tokens - written
                    take = min(len(buf), remaining)
                    arr = np.asarray(buf[:take], dtype=np_dtype)
                    arr.tofile(f)
                    written += take
                    pbar.update(take)
                    buf = buf[take:]
                    if written >= target_tokens:
                        break

            if written < target_tokens and buf:
                take = min(len(buf), target_tokens - written)
                np.asarray(buf[:take], dtype=np_dtype).tofile(f)
                written += take
                pbar.update(take)
    finally:
        pbar.close()

    return written, docs_used


def main() -> None:
    args = parse_args()
    # Lazy imports so library code & tests do not require `datasets`
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The `datasets` package is required for scripts/prepare_data.py. "
            "Install it with `pip install datasets`."
        ) from exc
    from transformers import AutoTokenizer

    np_dtype = np.dtype(args.dtype)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"Loading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    print(f"Streaming {args.dataset} ({args.subset}, split={args.split})...")
    ds = load_dataset(args.dataset, name=args.subset, split=args.split, streaming=True)
    doc_iter = iter(ds)

    val_path = args.out_dir / "val.bin"
    train_path = args.out_dir / "train.bin"

    val_written, val_docs = _write_split(
        doc_iter=doc_iter,
        tokenizer=tokenizer,
        out_path=val_path,
        target_tokens=args.val_tokens,
        text_column=args.text_column,
        batch_docs=args.batch_docs,
        flush_tokens=args.flush_tokens,
        np_dtype=np_dtype,
        desc="Tokenizing val.bin",
    )

    train_written, train_docs = _write_split(
        doc_iter=doc_iter,
        tokenizer=tokenizer,
        out_path=train_path,
        target_tokens=args.train_tokens,
        text_column=args.text_column,
        batch_docs=args.batch_docs,
        flush_tokens=args.flush_tokens,
        np_dtype=np_dtype,
        desc="Tokenizing train.bin",
    )

    elapsed = time.perf_counter() - t0
    meta = {
        "dataset": args.dataset,
        "subset": args.subset,
        "split": args.split,
        "model_id": args.model_id,
        "dtype": args.dtype,
        "eos_token_id": tokenizer.eos_token_id,
        "val_bin": str(val_path),
        "val_tokens": val_written,
        "val_docs": val_docs,
        "train_bin": str(train_path),
        "train_tokens": train_written,
        "train_docs": train_docs,
        "elapsed_sec": round(elapsed, 2),
    }
    meta_path = args.out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Done in {elapsed:.1f}s.")
    print(f"  val.bin:   {val_written:,} tokens ({val_docs:,} docs) -> {val_path}")
    print(f"  train.bin: {train_written:,} tokens ({train_docs:,} docs) -> {train_path}")
    print(f"  meta.json: {meta_path}")


if __name__ == "__main__":
    main()

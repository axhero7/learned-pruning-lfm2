"""Modal compute runner for Learned Pruning of LFM2.5-350M-Base.

Uses a single shared persistent Modal Volume (`lfm2-prune-vol` mounted at `/vol`) for:
  - `/vol/hf_cache`         HuggingFace model & dataset cache
  - `/vol/data/fineweb_edu` Tokenized FineWeb-Edu `train.bin` (250M) and `val.bin` (2M)
  - `/vol/outputs/...`      Masks, checkpoints, JSONL metrics, eval JSONs, and figures

Examples:
    modal run modal_app.py --task prepare-data
    modal run modal_app.py --task throughput
    modal run modal_app.py --task eval-r0
    modal run modal_app.py --task build-baselines
    modal run modal_app.py --task pilot
    modal run modal_app.py --task train --extra-args "--run-type R2 --stage full --train-bin /vol/data/fineweb_edu/train.bin --save-dir /vol/outputs/r2_50 --bf16"
    modal run modal_app.py --task eval --extra-args "--model /vol/outputs/r2_50/recovery_checkpoint --tokenizer LiquidAI/LFM2.5-350M-Base --mask /vol/outputs/r2_50/mask.pt --fineweb-val-bin /vol/data/fineweb_edu/val.bin --wikitext2 --lm-eval --bf16 --output /vol/outputs/eval/r2_50.json"
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "lfm2-prune"
VOL_NAME = "lfm2-prune-vol"
VOL_MOUNT = "/vol"
MODEL_ID = "LiquidAI/LFM2.5-350M-Base"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.56.0",
        "safetensors>=0.4.0",
        "numpy>=1.26.0",
        "datasets>=3.0.0,<4.0.0",
        "accelerate>=1.0.0",
        "tqdm>=4.66.0",
        "lm-eval>=0.4.5",
        "matplotlib>=3.9.0",
        "scipy>=1.14.0",
        "huggingface_hub>=0.26.0",
        "sentencepiece",
    )
    .env(
        {
            "HF_HOME": f"{VOL_MOUNT}/hf_cache",
            "HF_DATASETS_CACHE": f"{VOL_MOUNT}/hf_cache/datasets",
            "TOKENIZERS_PARALLELISM": "true",
            "PYTHONPATH": "/root/project/src",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("scripts", remote_path="/root/project/scripts")
)


def _run_script(script_rel: str, args: list[str]) -> str:
    cmd = [sys.executable, f"/root/project/{script_rel}", *args]
    print(f"[modal] Running: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Script {script_rel} exited with code {proc.returncode}")
    return f"OK: {script_rel}"


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=8.0,
    memory=32768,
    timeout=3600,
)
def prepare_data(
    train_tokens: int = 250_000_000,
    val_tokens: int = 2_000_000,
    out_dir: str = f"{VOL_MOUNT}/data/fineweb_edu",
    subset: str = "sample-10BT",
    skip_if_exists: bool = True,
) -> dict:
    """Stream and tokenize FineWeb-Edu onto the shared Modal Volume."""
    vol.reload()
    out_path = Path(out_dir)
    train_bin = out_path / "train.bin"
    val_bin = out_path / "val.bin"
    expected_train_bytes = train_tokens * 4
    expected_val_bytes = val_tokens * 4

    if (
        skip_if_exists
        and train_bin.exists()
        and val_bin.exists()
        and train_bin.stat().st_size == expected_train_bytes
        and val_bin.stat().st_size == expected_val_bytes
    ):
        print(f"[prepare_data] Already exists with exact sizes at {out_dir}, skipping.")
        return {
            "status": "cached",
            "train_bin": str(train_bin),
            "val_bin": str(val_bin),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        }

    _run_script(
        "scripts/prepare_data.py",
        [
            "--model-id",
            MODEL_ID,
            "--subset",
            subset,
            "--out-dir",
            out_dir,
            "--train-tokens",
            str(train_tokens),
            "--val-tokens",
            str(val_tokens),
            "--batch-docs",
            "512",
            "--flush-tokens",
            "2000000",
        ],
    )
    vol.commit()
    return {
        "status": "written",
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=16384,
    timeout=600,
)
def build_masks_from_cache(extra_args: list[str]) -> str:
    """Fast CPU mask construction reusing precomputed importance.pt & block_influence.json."""
    vol.reload()
    res = _run_script("scripts/build_baselines.py", extra_args)
    vol.commit()
    return res


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    cpu=4.0,
    memory=32768,
    timeout=1200,
)
def throughput_bench(
    micro_batch_size: int = 8,
    grad_accum_steps: int = 2,
    seq_len: int = 1024,
    duration_sec: float = 30.0,
    grad_checkpointing: bool = False,
) -> str:
    """Run throughput benchmark on H100 in bf16 using real LiquidAI/LFM2.5-350M-Base."""
    vol.reload()
    args = [
        "--model-id",
        MODEL_ID,
        "--seq-len",
        str(seq_len),
        "--micro-batch-size",
        str(micro_batch_size),
        "--grad-accum-steps",
        str(grad_accum_steps),
        "--duration-sec",
        str(duration_sec),
        "--bf16",
    ]
    if grad_checkpointing:
        args.append("--grad-checkpointing")
    res = _run_script("scripts/throughput_bench.py", args)
    vol.commit()
    return res


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    cpu=4.0,
    memory=32768,
    timeout=1800,
)
def build_baselines(
    data_bin: str = f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
    out_dir: str = f"{VOL_MOUNT}/outputs/masks_50",
    target_kept: float = 0.5,
    calib_tokens: int = 2_000_000,
    batch_size: int = 8,
    r2_mask: str | None = None,
) -> str:
    """Compute squared-gradient importance & Block Influence and save R4/R5/R6 (and optional R7) masks."""
    vol.reload()
    args = [
        "--model-id",
        MODEL_ID,
        "--data-bin",
        data_bin,
        "--calib-tokens",
        str(calib_tokens),
        "--batch-size",
        str(batch_size),
        "--target-kept",
        str(target_kept),
        "--bf16",
        "--out-dir",
        out_dir,
    ]
    if r2_mask:
        args.extend(["--r2-mask", r2_mask])
    res = _run_script("scripts/build_baselines.py", args)
    vol.commit()
    return res


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    cpu=4.0,
    memory=32768,
    timeout=7200,
)
def run_train(extra_args: list[str]) -> str:
    """Run `scripts/train.py` on H100 and commit checkpoints/masks/logs to `/vol`."""
    vol.reload()
    res = _run_script("scripts/train.py", extra_args)
    vol.commit()
    return res


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    cpu=4.0,
    memory=32768,
    timeout=3600,
)
def run_eval(extra_args: list[str]) -> str:
    """Run `scripts/eval_model.py` on GPU and commit JSON results + per-item samples to `/vol`."""
    vol.reload()
    res = _run_script("scripts/eval_model.py", extra_args)
    vol.commit()
    return res


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=2.0,
    memory=8192,
    timeout=600,
)
def run_plot(extra_args: list[str]) -> str:
    """Run `scripts/plot_results.py` and commit figures to `/vol`."""
    vol.reload()
    res = _run_script("scripts/plot_results.py", extra_args)
    vol.commit()
    return res


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    cpu=4.0,
    memory=16384,
    timeout=1800,
)
def bench_latency(extra_args: list[str]) -> str:
    """Run `scripts/bench_latency.py` on GPU and commit latency JSON to `/vol`."""
    vol.reload()
    res = _run_script("scripts/bench_latency.py", extra_args)
    vol.commit()
    return res


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    cpu=4.0,
    memory=16384,
    timeout=600,
)
def diag_bos() -> dict:
    """Compare R0 WikiText-2 and FineWeb-Edu val PPL with vs without BOS at position 0."""
    import math
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoTokenizer, Lfm2ForCausalLM

    vol.reload()
    device = torch.device("cuda")
    model = Lfm2ForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device).eval()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    bos_id = tok.bos_token_id

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n\n".join(line for line in ds["text"] if line)
    wt2_toks = np.asarray(tok(wt2_text, add_special_tokens=False)["input_ids"], dtype=np.int64)
    fw_toks = np.asarray(np.memmap(f"{VOL_MOUNT}/data/fineweb_edu/val.bin", dtype=np.uint32, mode="r")[:200_000], dtype=np.int64)

    def _eval(arr: np.ndarray, prepend_bos: bool, seq_len: int = 1024, max_chunks: int = 64) -> float:
        step = seq_len - 1 if prepend_bos else seq_len
        n_chunks = min(max_chunks, (len(arr) - 1) // step)
        tot_nll, tot_tok = 0.0, 0
        with torch.no_grad():
            for i in range(0, n_chunks, 16):
                batch = []
                for j in range(i, min(i + 16, n_chunks)):
                    sl = arr[j * step : j * step + step]
                    if prepend_bos:
                        seq = np.concatenate(([bos_id], sl))
                    else:
                        seq = sl
                    batch.append(torch.from_numpy(seq))
                x = torch.stack(batch, dim=0).to(device)
                logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
                labels = x[:, 1:]
                # If prepend_bos, skip predicting first real token from BOS for fair comparison
                if prepend_bos:
                    logits = logits[:, 1:, :]
                    labels = labels[:, 1:]
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum")
                tot_nll += float(nll.item())
                tot_tok += int(labels.numel())
        return math.exp(tot_nll / tot_tok)

    res = {
        "bos_token_id": bos_id,
        "wt2_no_bos": _eval(wt2_toks, False),
        "wt2_with_bos": _eval(wt2_toks, True),
        "fw_no_bos": _eval(fw_toks, False),
        "fw_with_bos": _eval(fw_toks, True),
    }
    print("BOS diagnostic:", res, flush=True)
    return res


@app.local_entrypoint()
def main(
    task: str = "throughput",
    extra_args: str = "",
    train_tokens: int = 250_000_000,
    val_tokens: int = 2_000_000,
    target_kept: float = 0.5,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 2,
    grad_checkpointing: bool = False,
    duration_sec: float = 30.0,
) -> None:
    parsed_extra = shlex.split(extra_args) if extra_args else []

    if task == "prepare-data":
        out = prepare_data.remote(train_tokens=train_tokens, val_tokens=val_tokens)
        print(out)
    elif task == "throughput":
        print(
            throughput_bench.remote(
                micro_batch_size=micro_batch_size,
                grad_accum_steps=grad_accum_steps,
                duration_sec=duration_sec,
                grad_checkpointing=grad_checkpointing,
            )
        )
    elif task == "build-baselines":
        print(build_baselines.remote(target_kept=target_kept))
    elif task == "eval-r0":
        args = [
            "--model",
            MODEL_ID,
            "--run-name",
            "R0_unpruned",
            "--wikitext2",
            "--lm-eval",
            "--lm-eval-batch-size",
            "32",
            "--ppl-batch-size",
            "16",
            "--bf16",
            "--output",
            f"{VOL_MOUNT}/outputs/eval/r0_unpruned.json",
            *parsed_extra,
        ]
        print(run_eval.remote(args))
    elif task == "pilot":
        args = [
            "--run-type",
            "R2",
            "--stage",
            "gate",
            "--model-id",
            MODEL_ID,
            "--train-bin",
            f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
            "--save-dir",
            f"{VOL_MOUNT}/outputs/pilot_50",
            "--gate-tokens",
            "4000000",
            "--recovery-tokens",
            "4000000",
            "--micro-batch-size",
            str(micro_batch_size),
            "--grad-accum-steps",
            str(grad_accum_steps),
            "--target-kept",
            str(target_kept),
            "--bf16",
            "--log-interval",
            "10",
            *parsed_extra,
        ]
        print(run_train.remote(args))
    elif task == "train":
        print(run_train.remote(parsed_extra))
    elif task == "eval":
        print(run_eval.remote(parsed_extra))
    elif task == "plot":
        print(run_plot.remote(parsed_extra))
    elif task == "latency":
        print(bench_latency.remote(parsed_extra))
    elif task == "diag-bos":
        print(diag_bos.remote())
    elif task == "finish-extras":
        print("[finish-extras] Launching R3_50 recovery + R7_50/R2_70/R4_70/R5_70 evals in parallel...")
        h_r3_rec = run_train.spawn(
            [
                "--run-type",
                "R3",
                "--stage",
                "recovery",
                "--model-id",
                f"{VOL_MOUNT}/outputs/r3_50/gate_checkpoint",
                "--teacher-id",
                MODEL_ID,
                "--mask",
                f"{VOL_MOUNT}/outputs/r3_50/mask.pt",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/r3_50",
                "--train-bin",
                f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
                "--gate-tokens",
                "20000000",
                "--recovery-tokens",
                "20000000",
                "--micro-batch-size",
                "8",
                "--grad-accum-steps",
                "2",
                "--model-lr",
                "3e-5",
                "--target-kept",
                "0.5",
                "--bf16",
                "--log-interval",
                "50",
            ]
        )
        ready_evals = [
            ("R7_50", f"{VOL_MOUNT}/outputs/r7_50/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_50/r7_learned_shape_mask.pt", f"{VOL_MOUNT}/outputs/eval/r7_50.json"),
            ("R2_70", f"{VOL_MOUNT}/outputs/r2_70/recovery_checkpoint", f"{VOL_MOUNT}/outputs/r2_70/mask.pt", f"{VOL_MOUNT}/outputs/eval/r2_70.json"),
            ("R4_70", f"{VOL_MOUNT}/outputs/r4_70/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_70/r4_global_mask.pt", f"{VOL_MOUNT}/outputs/eval/r4_70.json"),
            ("R5_70", f"{VOL_MOUNT}/outputs/r5_70/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_70/r5_uniform_mask.pt", f"{VOL_MOUNT}/outputs/eval/r5_70.json"),
        ]
        eval_handles = []
        for run_name, ckpt, mask_p, out_json in ready_evals:
            eval_handles.append(
                (
                    run_name,
                    run_eval.spawn(
                        [
                            "--model",
                            ckpt,
                            "--tokenizer",
                            MODEL_ID,
                            "--mask",
                            mask_p,
                            "--run-name",
                            run_name,
                            "--fineweb-val-bin",
                            f"{VOL_MOUNT}/data/fineweb_edu/val.bin",
                            "--wikitext2",
                            "--lm-eval",
                            "--lm-eval-batch-size",
                            "32",
                            "--ppl-batch-size",
                            "16",
                            "--bf16",
                            "--output",
                            out_json,
                        ]
                    ),
                )
            )
        for name, h in eval_handles:
            print(f"[finish-extras] eval {name} -> {h.get()}")

        print("[finish-extras] Waiting for R3_50 recovery...")
        print(f"[finish-extras] train R3_50 -> {h_r3_rec.get()}")

        print("[finish-extras] Running R3_50 eval...")
        print(
            run_eval.remote(
                [
                    "--model",
                    f"{VOL_MOUNT}/outputs/r3_50/recovery_checkpoint",
                    "--tokenizer",
                    MODEL_ID,
                    "--mask",
                    f"{VOL_MOUNT}/outputs/r3_50/mask.pt",
                    "--run-name",
                    "R3_50",
                    "--fineweb-val-bin",
                    f"{VOL_MOUNT}/data/fineweb_edu/val.bin",
                    "--wikitext2",
                    "--lm-eval",
                    "--lm-eval-batch-size",
                    "32",
                    "--ppl-batch-size",
                    "16",
                    "--bf16",
                    "--output",
                    f"{VOL_MOUNT}/outputs/eval/r3_50.json",
                ]
            )
        )

        print("[finish-extras] Generating final Pareto & 70% survival figures...")
        print(
            run_plot.remote(
                [
                    "--survival-mask",
                    f"{VOL_MOUNT}/outputs/r2_70/mask.pt",
                    "--survival-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_70_survival_heatmap.png",
                    "--survival-title",
                    "LFM2 Per-Layer Unit Survival Heatmap (R2, 70% Kept)",
                    "--eval-jsons",
                    f"{VOL_MOUNT}/outputs/eval/r0_unpruned.json",
                    f"{VOL_MOUNT}/outputs/eval/r1_dense.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_50_v2.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_70.json",
                    f"{VOL_MOUNT}/outputs/eval/r3_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r4_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r4_70.json",
                    f"{VOL_MOUNT}/outputs/eval/r5_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r5_70.json",
                    f"{VOL_MOUNT}/outputs/eval/r6_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r7_50.json",
                    "--acc-out",
                    f"{VOL_MOUNT}/outputs/figures/accuracy_vs_params_pareto.png",
                    "--trajectory-jsonl",
                    f"{VOL_MOUNT}/outputs/r2_70/gate_metrics.jsonl",
                    "--trajectory-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_70_gate_trajectory.png",
                    "--trajectory-title",
                    "LFM2 Learned Gate Trajectory (R2, 70% Target)",
                ]
            )
        )
    elif task == "extras-full":
        print("[extras-full] Wave 1: Building R7_50 + 70% baseline masks (CPU) and running H100 physical latency benchmark...")
        h_r7_mask = build_masks_from_cache.spawn(
            [
                "--model-id",
                MODEL_ID,
                "--data-bin",
                f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
                "--load-importance",
                f"{VOL_MOUNT}/outputs/masks_50/importance.pt",
                "--load-bi",
                f"{VOL_MOUNT}/outputs/masks_50/block_influence.json",
                "--r2-mask",
                f"{VOL_MOUNT}/outputs/r2_50_v2/mask.pt",
                "--target-kept",
                "0.5",
                "--device",
                "cpu",
                "--out-dir",
                f"{VOL_MOUNT}/outputs/masks_50",
            ]
        )
        h_70_masks = build_masks_from_cache.spawn(
            [
                "--model-id",
                MODEL_ID,
                "--data-bin",
                f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
                "--load-importance",
                f"{VOL_MOUNT}/outputs/masks_50/importance.pt",
                "--load-bi",
                f"{VOL_MOUNT}/outputs/masks_50/block_influence.json",
                "--target-kept",
                "0.7",
                "--device",
                "cpu",
                "--out-dir",
                f"{VOL_MOUNT}/outputs/masks_70",
            ]
        )
        h_lat = bench_latency.spawn(
            [
                "--model",
                MODEL_ID,
                "--mask",
                f"R2_50={VOL_MOUNT}/outputs/r2_50_v2/mask.pt",
                "--mask",
                f"R4_50={VOL_MOUNT}/outputs/masks_50/r4_global_mask.pt",
                "--mask",
                f"R5_50={VOL_MOUNT}/outputs/masks_50/r5_uniform_mask.pt",
                "--mask",
                f"R6_49={VOL_MOUNT}/outputs/masks_50/r6_layer_drop_mask.pt",
                "--batch-size",
                "1",
                "--prompt-len",
                "512",
                "--decode-steps",
                "64",
                "--warmup",
                "5",
                "--iters",
                "20",
                "--bf16",
                "--output",
                f"{VOL_MOUNT}/outputs/eval/latency_50_bs1.json",
            ]
        )
        h_lat_bs16 = bench_latency.spawn(
            [
                "--model",
                MODEL_ID,
                "--mask",
                f"R2_50={VOL_MOUNT}/outputs/r2_50_v2/mask.pt",
                "--mask",
                f"R4_50={VOL_MOUNT}/outputs/masks_50/r4_global_mask.pt",
                "--mask",
                f"R5_50={VOL_MOUNT}/outputs/masks_50/r5_uniform_mask.pt",
                "--mask",
                f"R6_49={VOL_MOUNT}/outputs/masks_50/r6_layer_drop_mask.pt",
                "--batch-size",
                "16",
                "--prompt-len",
                "512",
                "--decode-steps",
                "32",
                "--warmup",
                "5",
                "--iters",
                "15",
                "--bf16",
                "--output",
                f"{VOL_MOUNT}/outputs/eval/latency_50_bs16.json",
            ]
        )
        print("  r7_mask:", h_r7_mask.get())
        print("  masks_70:", h_70_masks.get())

        print("[extras-full] Wave 2: Launching R3_50, R7_50, R2_70, R4_70, R5_70 in parallel on H100s...")
        common_train = [
            "--model-id",
            MODEL_ID,
            "--train-bin",
            f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
            "--gate-tokens",
            "20000000",
            "--recovery-tokens",
            "20000000",
            "--micro-batch-size",
            "8",
            "--grad-accum-steps",
            "2",
            "--model-lr",
            "3e-5",
            "--bf16",
            "--log-interval",
            "50",
        ]
        train_jobs = [
            (
                "R3_50",
                [
                    "--run-type",
                    "R3",
                    "--stage",
                    "full",
                    "--save-dir",
                    f"{VOL_MOUNT}/outputs/r3_50",
                    "--target-kept",
                    "0.5",
                    "--gate-lr",
                    "0.08",
                    "--lag-lr",
                    "0.015",
                    "--init-lambda2",
                    "50.0",
                    *common_train,
                ],
            ),
            (
                "R7_50",
                [
                    "--run-type",
                    "R7",
                    "--stage",
                    "recovery",
                    "--mask",
                    f"{VOL_MOUNT}/outputs/masks_50/r7_learned_shape_mask.pt",
                    "--save-dir",
                    f"{VOL_MOUNT}/outputs/r7_50",
                    "--target-kept",
                    "0.5",
                    *common_train,
                ],
            ),
            (
                "R2_70",
                [
                    "--run-type",
                    "R2",
                    "--stage",
                    "full",
                    "--save-dir",
                    f"{VOL_MOUNT}/outputs/r2_70",
                    "--target-kept",
                    "0.7",
                    "--gate-lr",
                    "0.08",
                    "--lag-lr",
                    "0.015",
                    "--init-lambda2",
                    "50.0",
                    *common_train,
                ],
            ),
            (
                "R4_70",
                [
                    "--run-type",
                    "R4",
                    "--stage",
                    "recovery",
                    "--mask",
                    f"{VOL_MOUNT}/outputs/masks_70/r4_global_mask.pt",
                    "--save-dir",
                    f"{VOL_MOUNT}/outputs/r4_70",
                    "--target-kept",
                    "0.7",
                    *common_train,
                ],
            ),
            (
                "R5_70",
                [
                    "--run-type",
                    "R5",
                    "--stage",
                    "recovery",
                    "--mask",
                    f"{VOL_MOUNT}/outputs/masks_70/r5_uniform_mask.pt",
                    "--save-dir",
                    f"{VOL_MOUNT}/outputs/r5_70",
                    "--target-kept",
                    "0.7",
                    *common_train,
                ],
            ),
        ]
        train_handles = [(name, run_train.spawn(args)) for name, args in train_jobs]

        # Collect Wave 1 latency benchmarks while Wave 2 trains
        for label, h in [("latency_bs1", h_lat), ("latency_bs16", h_lat_bs16)]:
            try:
                print(f"  {label}: {h.get()}")
            except Exception as exc:
                print(f"  ERROR {label}: {exc}")

        train_errors: list[str] = []
        for name, h in train_handles:
            try:
                print(f"[extras-full] train {name} -> {h.get()}")
            except Exception as exc:
                print(f"[extras-full] ERROR train {name}: {exc}")
                train_errors.append(f"train {name}: {exc}")
        if train_errors:
            raise RuntimeError("Extras training errors: " + "; ".join(train_errors))

        print("[extras-full] Wave 3: Running all 5 full evals in parallel...")
        eval_jobs = [
            ("R3_50", f"{VOL_MOUNT}/outputs/r3_50/recovery_checkpoint", f"{VOL_MOUNT}/outputs/r3_50/mask.pt", f"{VOL_MOUNT}/outputs/eval/r3_50.json"),
            ("R7_50", f"{VOL_MOUNT}/outputs/r7_50/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_50/r7_learned_shape_mask.pt", f"{VOL_MOUNT}/outputs/eval/r7_50.json"),
            ("R2_70", f"{VOL_MOUNT}/outputs/r2_70/recovery_checkpoint", f"{VOL_MOUNT}/outputs/r2_70/mask.pt", f"{VOL_MOUNT}/outputs/eval/r2_70.json"),
            ("R4_70", f"{VOL_MOUNT}/outputs/r4_70/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_70/r4_global_mask.pt", f"{VOL_MOUNT}/outputs/eval/r4_70.json"),
            ("R5_70", f"{VOL_MOUNT}/outputs/r5_70/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_70/r5_uniform_mask.pt", f"{VOL_MOUNT}/outputs/eval/r5_70.json"),
        ]
        eval_handles = []
        for run_name, ckpt, mask_p, out_json in eval_jobs:
            eval_handles.append(
                (
                    run_name,
                    run_eval.spawn(
                        [
                            "--model",
                            ckpt,
                            "--tokenizer",
                            MODEL_ID,
                            "--mask",
                            mask_p,
                            "--run-name",
                            run_name,
                            "--fineweb-val-bin",
                            f"{VOL_MOUNT}/data/fineweb_edu/val.bin",
                            "--wikitext2",
                            "--lm-eval",
                            "--lm-eval-batch-size",
                            "32",
                            "--ppl-batch-size",
                            "16",
                            "--bf16",
                            "--output",
                            out_json,
                        ]
                    ),
                )
            )
        eval_errors: list[str] = []
        for name, h in eval_handles:
            try:
                print(f"[extras-full] eval {name} -> {h.get()}")
            except Exception as exc:
                print(f"[extras-full] ERROR eval {name}: {exc}")
                eval_errors.append(f"eval {name}: {exc}")
        if eval_errors:
            raise RuntimeError("Extras eval errors: " + "; ".join(eval_errors))

        print("[extras-full] Wave 4: Generating final Pareto & 70% survival figures...")
        print(
            run_plot.remote(
                [
                    "--survival-mask",
                    f"{VOL_MOUNT}/outputs/r2_70/mask.pt",
                    "--survival-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_70_survival_heatmap.png",
                    "--survival-title",
                    "LFM2 Per-Layer Unit Survival Heatmap (R2, 70% Kept)",
                    "--eval-jsons",
                    f"{VOL_MOUNT}/outputs/eval/r0_unpruned.json",
                    f"{VOL_MOUNT}/outputs/eval/r1_dense.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_50_v2.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_70.json",
                    f"{VOL_MOUNT}/outputs/eval/r3_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r4_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r4_70.json",
                    f"{VOL_MOUNT}/outputs/eval/r5_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r5_70.json",
                    f"{VOL_MOUNT}/outputs/eval/r6_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r7_50.json",
                    "--acc-out",
                    f"{VOL_MOUNT}/outputs/figures/accuracy_vs_params_pareto.png",
                    "--trajectory-jsonl",
                    f"{VOL_MOUNT}/outputs/r2_70/gate_metrics.jsonl",
                    "--trajectory-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_70_gate_trajectory.png",
                    "--trajectory-title",
                    "LFM2 Learned Gate Trajectory (R2, 70% Target)",
                ]
            )
        )
    elif task == "tier12-50":
        print("[tier12-50] Launching R2_50 (damped Lagrangian), R6_50 (layer drop), and R1_dense in parallel...")
        common_train = [
            "--model-id",
            MODEL_ID,
            "--train-bin",
            f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
            "--gate-tokens",
            "20000000",
            "--recovery-tokens",
            "20000000",
            "--micro-batch-size",
            "8",
            "--grad-accum-steps",
            "2",
            "--model-lr",
            "3e-5",
            "--target-kept",
            "0.5",
            "--bf16",
            "--log-interval",
            "50",
        ]
        h_r2 = run_train.spawn(
            [
                "--run-type",
                "R2",
                "--stage",
                "full",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/r2_50_v2",
                "--gate-lr",
                "0.08",
                "--lag-lr",
                "0.015",
                "--init-lambda2",
                "50.0",
                *common_train,
            ]
        )
        h_r6 = run_train.spawn(
            [
                "--run-type",
                "R6",
                "--stage",
                "recovery",
                "--mask",
                f"{VOL_MOUNT}/outputs/masks_50/r6_layer_drop_mask.pt",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/r6_50",
                *common_train,
            ]
        )
        h_r1 = run_train.spawn(
            [
                "--run-type",
                "R1",
                "--stage",
                "recovery",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/r1_dense",
                *common_train,
            ]
        )
        train_errors: list[str] = []
        for label, handle in [("R2_50_v2", h_r2), ("R6_50", h_r6), ("R1_dense", h_r1)]:
            try:
                print(f"[tier12-50] train {label} -> {handle.get()}")
            except Exception as exc:
                print(f"[tier12-50] ERROR train {label}: {exc}")
                train_errors.append(f"train {label}: {exc}")
        if train_errors:
            raise RuntimeError("Tier 1/2 training errors: " + "; ".join(train_errors))

        print("[tier12-50] Training complete! Launching R2_50_v2, R6_50, R1_dense full evals in parallel...")
        eval_jobs = [
            ("R2_50", f"{VOL_MOUNT}/outputs/r2_50_v2/recovery_checkpoint", f"{VOL_MOUNT}/outputs/r2_50_v2/mask.pt", f"{VOL_MOUNT}/outputs/eval/r2_50_v2.json"),
            ("R6_50", f"{VOL_MOUNT}/outputs/r6_50/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_50/r6_layer_drop_mask.pt", f"{VOL_MOUNT}/outputs/eval/r6_50.json"),
            ("R1_dense", f"{VOL_MOUNT}/outputs/r1_dense/recovery_checkpoint", None, f"{VOL_MOUNT}/outputs/eval/r1_dense.json"),
        ]
        eval_handles = []
        for run_name, ckpt, mask_p, out_json in eval_jobs:
            args = [
                "--model",
                ckpt,
                "--tokenizer",
                MODEL_ID,
                "--run-name",
                run_name,
                "--fineweb-val-bin",
                f"{VOL_MOUNT}/data/fineweb_edu/val.bin",
                "--wikitext2",
                "--lm-eval",
                "--lm-eval-batch-size",
                "32",
                "--ppl-batch-size",
                "16",
                "--bf16",
                "--output",
                out_json,
            ]
            if mask_p is not None:
                args.extend(["--mask", mask_p])
            eval_handles.append((run_name, run_eval.spawn(args)))

        eval_errors: list[str] = []
        for label, handle in eval_handles:
            try:
                print(f"[tier12-50] eval {label} -> {handle.get()}")
            except Exception as exc:
                print(f"[tier12-50] ERROR eval {label}: {exc}")
                eval_errors.append(f"eval {label}: {exc}")
        if eval_errors:
            raise RuntimeError("Tier 1/2 eval errors: " + "; ".join(eval_errors))

        print("[tier12-50] Generating updated Tier 1 + Tier 2 figures...")
        print(
            run_plot.remote(
                [
                    "--survival-mask",
                    f"{VOL_MOUNT}/outputs/r2_50_v2/mask.pt",
                    "--survival-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_50_v2_survival_heatmap.png",
                    "--eval-jsons",
                    f"{VOL_MOUNT}/outputs/eval/r0_unpruned.json",
                    f"{VOL_MOUNT}/outputs/eval/r1_dense.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_50_v2.json",
                    f"{VOL_MOUNT}/outputs/eval/r4_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r5_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r6_50.json",
                    "--acc-out",
                    f"{VOL_MOUNT}/outputs/figures/accuracy_vs_params_all.png",
                    "--trajectory-jsonl",
                    f"{VOL_MOUNT}/outputs/r2_50_v2/gate_metrics.jsonl",
                    "--trajectory-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_50_v2_gate_trajectory.png",
                ]
            )
        )
    elif task == "tier1-50":
        print("[tier1-50] Launching R2, R4, R5 (T=40M tokens each, 50% kept) in parallel on H100s...")
        common_train = [
            "--model-id",
            MODEL_ID,
            "--train-bin",
            f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
            "--gate-tokens",
            "20000000",
            "--recovery-tokens",
            "20000000",
            "--micro-batch-size",
            "8",
            "--grad-accum-steps",
            "2",
            "--model-lr",
            "3e-5",
            "--target-kept",
            "0.5",
            "--bf16",
            "--log-interval",
            "50",
        ]
        h_r2 = run_train.spawn(
            [
                "--run-type",
                "R2",
                "--stage",
                "full",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/r2_50",
                "--gate-lr",
                "0.05",
                "--lag-lr",
                "0.05",
                *common_train,
            ]
        )
        h_r4 = run_train.spawn(
            [
                "--run-type",
                "R4",
                "--stage",
                "recovery",
                "--mask",
                f"{VOL_MOUNT}/outputs/masks_50/r4_global_mask.pt",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/r4_50",
                *common_train,
            ]
        )
        h_r5 = run_train.spawn(
            [
                "--run-type",
                "R5",
                "--stage",
                "recovery",
                "--mask",
                f"{VOL_MOUNT}/outputs/masks_50/r5_uniform_mask.pt",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/r5_50",
                *common_train,
            ]
        )
        train_errors: list[str] = []
        for label, handle in [("R2_50", h_r2), ("R4_50", h_r4), ("R5_50", h_r5)]:
            try:
                print(f"[tier1-50] train {label} -> {handle.get()}")
            except Exception as exc:
                print(f"[tier1-50] ERROR train {label}: {exc}")
                train_errors.append(f"train {label}: {exc}")
        if train_errors:
            raise RuntimeError("Tier 1 training errors: " + "; ".join(train_errors))

        print("[tier1-50] Training complete! Launching R2, R4, R5 full evaluations in parallel...")
        eval_jobs = [
            ("R2_50", f"{VOL_MOUNT}/outputs/r2_50/recovery_checkpoint", f"{VOL_MOUNT}/outputs/r2_50/mask.pt", f"{VOL_MOUNT}/outputs/eval/r2_50.json"),
            ("R4_50", f"{VOL_MOUNT}/outputs/r4_50/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_50/r4_global_mask.pt", f"{VOL_MOUNT}/outputs/eval/r4_50.json"),
            ("R5_50", f"{VOL_MOUNT}/outputs/r5_50/recovery_checkpoint", f"{VOL_MOUNT}/outputs/masks_50/r5_uniform_mask.pt", f"{VOL_MOUNT}/outputs/eval/r5_50.json"),
        ]
        eval_handles = []
        for run_name, ckpt, mask_p, out_json in eval_jobs:
            h = run_eval.spawn(
                [
                    "--model",
                    ckpt,
                    "--tokenizer",
                    MODEL_ID,
                    "--mask",
                    mask_p,
                    "--run-name",
                    run_name,
                    "--fineweb-val-bin",
                    f"{VOL_MOUNT}/data/fineweb_edu/val.bin",
                    "--wikitext2",
                    "--lm-eval",
                    "--lm-eval-batch-size",
                    "32",
                    "--ppl-batch-size",
                    "16",
                    "--bf16",
                    "--output",
                    out_json,
                ]
            )
            eval_handles.append((run_name, h))
        eval_errors: list[str] = []
        for label, handle in eval_handles:
            try:
                print(f"[tier1-50] eval {label} -> {handle.get()}")
            except Exception as exc:
                print(f"[tier1-50] ERROR eval {label}: {exc}")
                eval_errors.append(f"eval {label}: {exc}")
        if eval_errors:
            raise RuntimeError("Tier 1 eval errors: " + "; ".join(eval_errors))

        print("[tier1-50] Generating survival heatmap, accuracy-vs-params, and gate trajectory figures...")
        print(
            run_plot.remote(
                [
                    "--survival-mask",
                    f"{VOL_MOUNT}/outputs/r2_50/mask.pt",
                    "--survival-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_50_survival_heatmap.png",
                    "--eval-jsons",
                    f"{VOL_MOUNT}/outputs/eval/r0_unpruned.json",
                    f"{VOL_MOUNT}/outputs/eval/r2_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r4_50.json",
                    f"{VOL_MOUNT}/outputs/eval/r5_50.json",
                    "--acc-out",
                    f"{VOL_MOUNT}/outputs/figures/accuracy_vs_params_50.png",
                    "--trajectory-jsonl",
                    f"{VOL_MOUNT}/outputs/r2_50/gate_metrics.jsonl",
                    "--trajectory-out",
                    f"{VOL_MOUNT}/outputs/figures/r2_50_gate_trajectory.png",
                ]
            )
        )
    elif task == "pilot-sweep":
        print("[pilot-sweep] Running 2-point (gate_lr, lag_lr) sweep (4M tokens, 244 steps each) in parallel...")
        configs = [
            ("pilot_glr0.1_llr0.5", "0.1", "0.5"),
            ("pilot_glr0.2_llr1.0", "0.2", "1.0"),
        ]
        handles = []
        for name, glr, llr in configs:
            h = run_train.spawn(
                [
                    "--run-type",
                    "R2",
                    "--stage",
                    "gate",
                    "--model-id",
                    MODEL_ID,
                    "--train-bin",
                    f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
                    "--save-dir",
                    f"{VOL_MOUNT}/outputs/{name}",
                    "--gate-tokens",
                    "4000000",
                    "--recovery-tokens",
                    "4000000",
                    "--micro-batch-size",
                    "8",
                    "--grad-accum-steps",
                    "2",
                    "--gate-lr",
                    glr,
                    "--lag-lr",
                    llr,
                    "--model-lr",
                    "3e-5",
                    "--target-kept",
                    "0.5",
                    "--bf16",
                    "--log-interval",
                    "20",
                ]
            )
            handles.append((name, h))
        for name, h in handles:
            print(f"[pilot-sweep] {name} -> {h.get()}")
    elif task == "tuesday-pilot":
        print("[tuesday-pilot] Spawning R0 full eval (Track C), build_baselines 50% (Track B), and 4M-token pilot gate run (Track A) in parallel...")
        h_r0 = run_eval.spawn(
            [
                "--model",
                MODEL_ID,
                "--run-name",
                "R0_unpruned",
                "--fineweb-val-bin",
                f"{VOL_MOUNT}/data/fineweb_edu/val.bin",
                "--wikitext2",
                "--lm-eval",
                "--lm-eval-batch-size",
                "32",
                "--ppl-batch-size",
                "16",
                "--bf16",
                "--output",
                f"{VOL_MOUNT}/outputs/eval/r0_unpruned.json",
            ]
        )
        h_base = build_baselines.spawn(
            data_bin=f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
            out_dir=f"{VOL_MOUNT}/outputs/masks_50",
            target_kept=0.5,
            calib_tokens=2_000_000,
            batch_size=16,
        )
        h_pilot = run_train.spawn(
            [
                "--run-type",
                "R2",
                "--stage",
                "gate",
                "--model-id",
                MODEL_ID,
                "--train-bin",
                f"{VOL_MOUNT}/data/fineweb_edu/train.bin",
                "--save-dir",
                f"{VOL_MOUNT}/outputs/pilot_50",
                "--gate-tokens",
                "4000000",
                "--recovery-tokens",
                "4000000",
                "--micro-batch-size",
                "16",
                "--grad-accum-steps",
                "2",
                "--gate-lr",
                "0.1",
                "--lag-lr",
                "0.1",
                "--model-lr",
                "3e-5",
                "--target-kept",
                "0.5",
                "--bf16",
                "--log-interval",
                "10",
            ]
        )
        errors: list[str] = []
        for label, handle in [("build_baselines", h_base), ("pilot_50", h_pilot), ("eval_r0", h_r0)]:
            try:
                print(f"[tuesday-pilot] {label} -> {handle.get()}")
            except Exception as exc:
                print(f"[tuesday-pilot] ERROR in {label}: {exc}")
                errors.append(f"{label}: {exc}")
        if errors:
            raise RuntimeError("tuesday-pilot had errors: " + "; ".join(errors))
        # Generate pilot survival heatmap + gate trajectory plots!
        print(
            run_plot.remote(
                [
                    "--survival-mask",
                    f"{VOL_MOUNT}/outputs/pilot_50/mask.pt",
                    "--survival-out",
                    f"{VOL_MOUNT}/outputs/pilot_50/figures/survival_heatmap.png",
                    "--trajectory-jsonl",
                    f"{VOL_MOUNT}/outputs/pilot_50/gate_metrics.jsonl",
                    "--trajectory-out",
                    f"{VOL_MOUNT}/outputs/pilot_50/figures/gate_trajectory.png",
                ]
            )
        )
    elif task == "monday-gate":
        # Kick off Track B data prep + Track C R0 eval in parallel (throughput already measured, or pass --extra-args "--with-throughput")
        print("[monday-gate] Spawning prepare_data (CPU) and eval_r0 (H100) in parallel...")
        h_data = prepare_data.spawn(train_tokens=train_tokens, val_tokens=val_tokens)
        h_r0 = run_eval.spawn(
            [
                "--model",
                MODEL_ID,
                "--run-name",
                "R0_unpruned",
                "--wikitext2",
                "--lm-eval",
                "--lm-eval-batch-size",
                "32",
                "--ppl-batch-size",
                "16",
                "--bf16",
                "--output",
                f"{VOL_MOUNT}/outputs/eval/r0_unpruned.json",
            ]
        )
        errors: list[str] = []
        for label, handle in [("prepare_data", h_data), ("eval_r0", h_r0)]:
            try:
                print(f"[monday-gate] {label} -> {handle.get()}")
            except Exception as exc:
                print(f"[monday-gate] ERROR in {label}: {exc}")
                errors.append(f"{label}: {exc}")
        if errors:
            raise RuntimeError("Monday gate had errors: " + "; ".join(errors))
    else:
        raise ValueError(f"Unknown task: {task}")

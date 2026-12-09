# Learned Pruning of LFM2 (`LFM2.5-350M-Base`)

Structured pruning of **`LiquidAI/LFM2.5-350M-Base`** (10 ShortConv + 6 GQA attention layers, 287.4M prunable parameters) using learned hard-concrete gates with an exact hierarchical parameter cost (including GQA KV-group sharing) and CoFi-style augmented Lagrangian size control.

> *Sheared LLaMA fixes the shape and CoFi fixes the total. We prune a hybrid conv–attention model with gates that price every parameter, report the shadow price, and test whether learned gates beat a global importance ranking at the same size and the same training tokens.*

See **[RESULTS.md](RESULTS.md)** for the full experimental report, paired bootstrap CIs, shadow-price analysis, and H100 latency benchmarks, and **[PLAN.md](PLAN.md)** for the original experimental design.

---

## Headline Results (`T = 40M` FineWeb-Edu tokens, H100 `bf16`)

| Run | Method | Kept % | FineWeb PPL ↓ | WikiText-2 PPL ↓ | 5-Task 0-Shot Macro ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `R0` | Unpruned | 100.0% | 18.47 | 19.35 | 55.63 ± 1.00% |
| `R1` | Dense continued | 100.0% | 17.34 | 19.14 | 55.12 ± 0.99% |
| `R2_70` | **Learned joint gates (Ours)** | 69.4% | 23.06 | 27.30 | 45.02 ± 0.97% |
| `R4_70` | Global importance | 70.0% | 23.02 | 26.99 | 46.79 ± 0.97% |
| `R5_70` | Uniform importance | 70.3% | 25.54 | 31.24 | 45.10 ± 0.98% |
| `R2_50` | **Learned joint gates (Ours)** | **50.0%** | **30.18** | **37.42** | **41.94 ± 0.98%** |
| `R4_50` | Global importance | 50.0% | 30.38 | 36.98 | 42.61 ± 0.97% |
| `R7_50` | **R2 learned shape + importance** | **50.0%** | **29.74** | **36.68** | **42.17 ± 0.99%** |
| `R5_50` | Uniform importance | 50.0% | 39.81 | 53.56 | 40.16 ± 0.97% |
| `R6_50` | ShortGPT layer dropping | 49.3% | 42.79 | 65.12 | 41.11 ± 0.95% |
| `R2_41` | Learned joint gates (41%) | 40.9% | 35.56 | 46.19 | 40.26 ± 0.96% |

### Key Takeaways
1. **Learned hybrid shape (`R2_50`):** Under one unified price per parameter, gates keep **100% of GQA attention** (96/96 heads, 48/48 KV groups), preserve early/late ShortConv (`55.0%` overall), and aggressively prune middle MLPs (`44.9%` overall), dropping **L8 & L9 MLPs completely to 0**.
2. **Shadow price rises `1.75×`:** Equilibrium Lagrangian shadow price increases from **`10.8`** at 70% kept to **`18.9`** at 50% kept.
3. **Learned shape beats importance shape (`R7_50 > R4_50`):** Swapping global importance's shape for `R2_50`'s learned shape (with the same unit selector and 40M recovery budget) achieves the **best 50% perplexity overall** on both FineWeb-Edu (`29.74` vs `30.38`, `p = 0.0002`) and WikiText-2 (`36.68` vs `36.98`, `p = 0.0002`).
4. **Equal-token `R2_50` vs `R4_50`:** `R2_50` crushes uniform `R5_50` (`+1.79 pp`, `p = 0.0002`), beats `R4_50` on FineWeb-Edu PPL (`p = 0.0002`), and statistically ties 0-shot macro (`p = 0.1226`) despite spending half its 40M token budget searching under stochastic gates.

![50% Survival Heatmap](outputs/figures/r2_50_v2_survival_heatmap.png)
![Accuracy and Perplexity vs Parameters Kept](outputs/figures/accuracy_vs_params_pareto.png)

---

## Repository Structure

- **Track A — Gates, Accounting & Physical Pruning**
  - `src/lfm2_prune/config.py` — `LFM2ArchSpec`, `LayerSpec`, and `LFM2.5-350M-Base` geometry
  - `src/lfm2_prune/masks.py` — `GateValues` container, hierarchy canonicalization, and `.pt` serialization
  - `src/lfm2_prune/accounting.py` — Exact & expected hierarchical parameter accounting (`count_params`, `count_exact_int`)
  - `src/lfm2_prune/gates.py` — Hard-concrete gates (`LFM2GateModule`) and `LagrangianSizeController`
  - `src/lfm2_prune/wrapper.py` — Forward-hook gate wrapper (`GatedLfm2Wrapper`) and fractional gate folding
  - `src/lfm2_prune/physical_prune.py` — Physical pruning with ragged GQA support (`physically_prune_model`)
- **Track B — Data, Chunked CE+KL, Training & Baselines**
  - `src/lfm2_prune/losses.py` — Memory-efficient chunked CE + KL distillation loss
  - `src/lfm2_prune/data.py` — Deterministic memmap dataset (`TokenizedBinDataset`, with mandatory BOS attention sink `id=1`)
  - `src/lfm2_prune/baselines.py` — Squared-gradient importance (`R4`, `R5`), ShortGPT Block Influence (`R6`), learned-shape + importance (`R7`)
  - `src/lfm2_prune/train.py` — Joint/frozen gate stage, fixed-mask recovery stage, and two-stage cosine LR schedule
  - `modal_app.py` — Reproducible Modal H100 orchestration for all runs and evals
- **Track C — Evals, Bootstrap CIs, Plotting, Latency & Slides**
  - `src/lfm2_prune/eval_utils.py` — Perplexity, mask summaries, and 10k-resample paired bootstrap CIs
  - `src/lfm2_prune/plotting.py` — Survival heatmaps, Pareto plots, and shadow-price trajectories
  - `scripts/` — CLI scripts for data prep, training, evaluation, comparisons, plotting, latency benchmarking, and slide generation
  - `outputs/eval/` & `outputs/figures/` — All evaluation JSONs, paired bootstrap sample files, latency benchmarks, and figures
  - `presentation/` — Talk slide decks (PDF, PPTX, HTML)

## Setup & Tests

```bash
# Core + unit tests (47 tests covering exact accounting, ragged GQA physical pruning, folding, Monte Carlo, Track B & C)
uv sync --extra dev
.venv/bin/pytest

# Full GPU training & evaluation stack (FineWeb-Edu, lm-eval, matplotlib)
uv sync --extra dev --extra train --extra eval
```

## Quick Workflow (GPU)

```bash
# 1. Tokenize 250M FineWeb-Edu train + 2M val tokens
.venv/bin/python scripts/prepare_data.py --out-dir data/fineweb_edu

# 2. Build R4 / R5 / R6 baseline masks
.venv/bin/python scripts/build_baselines.py --train-bin data/fineweb_edu/train.bin --out-dir outputs/masks_50 --target-kept 0.5 --bf16

# 3. Run R2 (joint gate stage with damped Lagrangian -> extract & fold -> recovery)
.venv/bin/python scripts/train.py --run R2 --stage full --train-bin data/fineweb_edu/train.bin --out-dir outputs/r2_50_v2 --target-kept 0.5 --gate-lr 0.08 --lag-lr 0.015 --init-lambda2 50.0 --bf16 --grad-checkpointing

# 4. Evaluate (FineWeb PPL, WikiText-2 PPL, 5 0-shot lm-eval tasks + bootstrap CIs) & plot
.venv/bin/python scripts/eval_model.py --model outputs/r2_50_v2/recovery/checkpoint --mask outputs/r2_50_v2/gate/final_mask.pt --fineweb-val-bin data/fineweb_edu/val.bin --wikitext2 --lm-eval --bf16 --output outputs/eval/r2_50_v2.json
.venv/bin/python scripts/compare_runs.py outputs/eval/*.json --pair outputs/eval/r2_50_v2.json outputs/eval/r4_50.json
.venv/bin/python scripts/plot_results.py --mask outputs/r2_50_v2/gate/final_mask.pt --eval-jsons outputs/eval/*.json --gate-metrics outputs/r2_50_v2/gate/gate_metrics.jsonl --out-dir outputs/figures
```

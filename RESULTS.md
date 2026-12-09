# Experimental Results: Learned Pruning of LFM2.5-350M-Base

All runs trained on Modal H100 (`bf16`, `bos_token_id=1` prepended at position 0, chunked fp32 `CE + KL` to frozen unpruned `LiquidAI/LFM2.5-350M-Base`, exact same FineWeb-Edu token order, `T = 40M` weight-update tokens = `20M + 20M` with two-stage cosine LR restart at `T_gate`).

## 1. Main Results Table (11 Evaluated Models)

| Run | Method | Kept (%) | FW PPL ↓ | WT2 PPL ↓ | ARC-E | ARC-C | HellaSwag | PIQA | WinoG | Macro 0-shot (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R0** | Unpruned (`LFM2.5-350M-Base`) | 100.0 | 18.47 | 19.35 | 68.98 | 41.13 | 45.20 | 67.57 | 55.25 | **55.63 ± 1.00** |
| **R1** | Dense Continued (40M FW-Edu) | 100.0 | 17.34 | 19.14 | 68.60 | 40.02 | 45.58 | 67.19 | 54.22 | **55.12 ± 0.99** |
| **R2_70** | Learned Joint Gates (Ours, 70%) | 69.4 | 23.06 | 27.30 | 48.48 | 26.62 | **37.09** | 60.88 | 52.01 | **45.02 ± 0.97** |
| **R4_70** | Global Importance (70%) | 70.0 | **23.02** | **26.99** | **55.22** | **28.50** | 36.63 | **61.26** | 52.33 | **46.79 ± 0.97** |
| **R5_70** | Uniform Importance (70%) | 70.3 | 25.54 | 31.24 | 49.54 | 26.62 | 35.51 | 60.72 | **53.12** | **45.10 ± 0.98** |
| **R2_50** | Learned Joint Gates (Ours, 50%) | 50.0 | 30.18 | 37.42 | 44.07 | **24.40** | **32.45** | **58.60** | 50.20 | **41.94 ± 0.98** |
| **R4_50** | Global Importance (50%) | 50.0 | 30.38 | 36.98 | **46.51** | 24.32 | 32.23 | 58.43 | 51.54 | **42.61 ± 0.97** |
| **R7_50** | Learned Shape + Imp. Select (50%) | 50.0 | **29.74** | **36.68** | 45.29 | 24.15 | 32.10 | 58.00 | 51.30 | **42.17 ± 0.99** |
| **R5_50** | Uniform Importance (50%) | 50.0 | 39.81 | 53.56 | 38.68 | 23.12 | 29.64 | 57.18 | **52.17** | **40.16 ± 0.97** |
| **R6_50** | ShortGPT Layer Drop (8 layers) | 49.3 | 42.79 | 65.12 | 42.51 | 23.72 | 29.54 | 57.94 | 51.85 | **41.11 ± 0.95** |
| **R2_41** | Learned Joint Gates (41% overshoot) | 40.9 | 35.56 | 46.19 | 41.08 | 23.55 | 30.32 | 57.18 | 49.17 | **40.26 ± 0.96** |

## 2. Paired 10,000-Resample Bootstrap Significance Tests

| Comparison | Macro Diff (pp) | 95% CI (pp) | Macro p-val | FW ΔNLL (p-val) | WT2 ΔNLL (p-val) | Takeaway |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **R2_50 − R5_50** | **+1.79** | [+0.87, +2.68] | **0.0002** | **−0.2767** (0.0002) | **−0.3588** (0.0002) | Nonuniform gates crush uniform |
| **R2_50 − R4_50** | −0.66 | [−1.49, +0.17] | 0.1226 | **−0.0064** (0.0002) | +0.0118 (0.0002) | R2 wins FW PPL; 0-shot tied |
| **R7_50 − R4_50** | −0.44 | [−1.21, +0.34] | 0.2682 | **−0.0213** (0.0002) | **−0.0080** (0.0002) | Learned shape beats global-imp shape on both PPLs |
| **R2_70 − R5_70** | −0.08 | [−0.96, +0.78] | 0.8549 | **−0.1019** (0.0002) | **−0.1349** (0.0002) | Huge PPL win at 0.9% smaller size |
| **R2_70 − R4_70** | −1.77 | [−2.60, −0.95] | 0.0002 | +0.0018 (0.0014) | +0.0116 (0.0002) | R4 wins ARC-E (all 40M rec tokens) |

## 3. Learned Hybrid Structure & Shadow Price Progression

| Target / Landed | Shadow Price (λ₁ + 2λ₂(s−t)) | Attn Kept | Conv Kept | MLP Kept | Dropped Sub-blocks |
| --- | ---: | ---: | ---: | ---: | --- |
| **R2_70** (69.4%) | **10.8** (0.038 nats/M-param) | **100.0%** (96/96 heads) | 73.7% | 66.0% | None |
| **R2_50** (50.0%) | **18.9** (0.066 nats/M-param) | **100.0%** (96/96 heads) | 55.0% | 44.9% | MLPs `L8, L9` |
| **R2_41** (40.9%) | (overshot run) | **97.9%** (L10: 7/8 KV grp) | 48.1% | 34.8% | MLPs `L3, L5, L6, L8, L9` |

## 4. Physical Pruning Latency Benchmark (H100 `bf16`, `prompt_len=512`)

| Shape | Kept (%) | Prefill `bs=16` (ms) | Speedup | Decode `bs=1` (ms/tok) | Decode Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| **R0** Unpruned | 100.0 | 20.42 | 1.00× | 8.74 | 1.00× |
| **R2_50** Learned Nonuniform | 50.0 | 29.03 | 0.70× | **8.30** | **1.05×** |
| **R4_50** Global Importance | 50.0 | 26.62 | 0.77× | 8.79 | 0.99× |
| **R5_50** Uniform Importance | 50.0 | **14.57** | **1.40×** | 9.25 | 0.94× |
| **R6_49** Layer Dropping | 49.3 | **12.54** | **1.63×** | **5.53** | **1.58×** |

- **Systems takeaway:** Unaligned nonuniform widths (e.g., 339 conv channels, 742 MLP neurons) break Tensor Core / `conv1d` alignment and hurt compute-bound `bs=16` prefill (`0.70×–0.77×` vs `1.40×` for power-of-two uniform), while dropping whole sub-blocks (`R2` drops 2 MLPs → `1.05×`; `R6` drops 8 layers → `1.58×`) wins on kernel-launch-bound `bs=1` decode.

## 5. Talk Figures

- **50% Survival Heatmap:** `outputs/figures/r2_50_v2_survival_heatmap.png`
- **70% Survival Heatmap:** `outputs/figures/r2_70_survival_heatmap.png`
- **41% Survival Heatmap:** `outputs/figures/r2_50_survival_heatmap.png`
- **Full Pareto Curve (Accuracy & PPL vs Size):** `outputs/figures/accuracy_vs_params_pareto.png`
- **50% Gate & Shadow Price Trajectory:** `outputs/figures/r2_50_v2_gate_trajectory.png`
- **70% Gate & Shadow Price Trajectory:** `outputs/figures/r2_70_gate_trajectory.png`

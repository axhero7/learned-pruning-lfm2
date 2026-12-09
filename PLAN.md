# NMEP Plan: Learned Pruning of LFM2
Dec 6, 2026

## Goal and claim
We prune LFM2.5-350M-Base with learned hard-concrete gates and test whether they beat a global importance ranking at the same size and the same training tokens. The talk is mid to late RRR week (Dec 7 to 11); finals start Dec 15, so nothing happens after it.

**Slide sentence:** Sheared LLaMA fixes the shape and CoFi fixes the total. We prune a hybrid conv-attention model with gates that price every parameter, report the shadow price, and test whether learned gates beat a global importance ranking at the same size and the same training tokens.

**What is new, strongest first:**
1. First learned-gate pruning of a conv-attention hybrid: one price trades conv channels, attention heads and MLP neurons against each other. The closest hybrid work (Minitron-SSM) uses importance scores.
2. Learned gates vs global importance at equal size and equal weight-update tokens.
3. An exact hierarchical parameter cost that handles GQA KV sharing.
4. Latency of the learned nonuniform shapes (stretch).

**Not claimed:** more per-layer freedom than CoFi. CoFi already learns nonuniform shapes under a total-sparsity target and also gates the hidden dimension, which we do not.

**Why LFM2:** 10 short-conv layers and 6 GQA layers (2, 5, 8, 10, 12, 14), each with a SwiGLU MLP. Liquid chose the layout by hardware-in-the-loop search but gave every layer the same MLP width and head count; pruning tests whether that left slack. The model is small enough (about 84k gates) to train gates and weights together in hours.

**Caveat to state:** 78.8% of prunable params are MLP, 14.6% conv, 6.6% attention. The price is mostly a price on MLP neurons.

## Cut line
These must exist for the talk, all at 50% size: R0, R2, R4 and R5 with perplexity and the five 0-shot tasks, the survival heatmap, and the novelty slide.
- [ ] R0 unpruned evals
- [ ] R2 learned joint gates, recovered and evaluated
- [ ] R4 global importance, recovered and evaluated
- [ ] R5 uniform importance, recovered and evaluated
- [ ] Survival heatmap from R2
- [ ] Accuracy vs params kept figure
- [ ] Novelty slide (CoFi, Sheared LLaMA, ours)

Extras, in the order to add them if time allows:
1. R6 layer dropping and R1 dense continued
2. R3 gates-only and R7 learned shape + importance select
3. Latency of the five shapes
4. The 70% size column
5. MMLU and TriviaQA

## Method
Hard-concrete gates on five unit types, priced by an exact hierarchical parameter count, steered to a fixed target size with a CoFi-style Lagrangian.

**Model.** LFM2.5-350M-Base: same architecture and 354,483,968 params as LFM2-350M, but a base model, which makes perplexity cleaner. 287,374,080 params are prunable; the 67.1M tied embeddings are outside the price.

| Part | Shape | Params |
| --- | --- | --- |
| Attention layer (x6) | q, o 1024x1024; k, v 512x1024; QK-norm 64 | 3,145,856 |
| Conv layer (x10) | in_proj 3072x1024, depthwise conv [1024,1,3], out_proj 1024x1024 | 4,197,376 |
| MLP (x16) | w1, w3 4608x1024; w2 1024x4608 | 14,155,776 |
| Tied embeddings | 65536x1024 | 67,108,864 |

**Gates** (gamma = -0.1, zeta = 1.1, beta = 2/3, one sample per gate per step, init P(on) = 0.99):

| Gate | Count | Removes | Params |
| --- | --- | --- | --- |
| Operator, per layer | 16 | whole attention or conv operator + operator_norm | per layer |
| MLP, per layer | 16 | whole MLP + ffn_norm | per layer |
| MLP neuron | 16 x 4608 | w1 row, w3 row, w2 column | 3,072 |
| Conv channel | 10 x 1024 | 3 in_proj rows, the channel's 3 conv weights, out_proj column | 4,099 |
| Query head | 6 x 16 | q rows and o columns; its KV group's k, v when the group's last head goes | 131,072 (+131,072 per group) |

A layer is dropped when both its operator gate and MLP gate are off. Head j belongs to KV group j // 2. Not gated: hidden dimension, head dim, QK-norm.

**Expected parameter count.** Each weight slice sits in one term, multiplied by the probability that all its ancestors are on. q_j, c_k, r_i are head, channel and neuron P(on); g_m = 1 - prod(1 - q_j) over group m; A = P(any child alive).
```
E_attn = P_op * [ 2*h*d_h * (sum_j q_j + sum_m g_m) + A_q * (h + 2*d_h) ]
E_conv = P_op * [ (4h + 3) * sum_k c_k + A_c * h ]
E_mlp  = P_mlp * [ 3h * sum_i r_i + A_r * h ]
```
P(z > 0) = sigmoid(log alpha + 1.599). With 0/1 masks the same function gives the exact count of the pruned model. Keep log alpha and the count in fp32.

**Unit tests before any training run:**
- [ ] Random hard masks, including edge cases (all heads off, operator on with no heads, a fully dropped layer): pruned model's numel equals count_params, logits match in fp32
- [ ] Fractional gates folded into w2 and out_proj give matching logits
- [ ] Monte Carlo mean of the exact count matches the expected count

**Size control.** Loss = CE + KL to the frozen unpruned model + lambda1 (s - t) + lambda2 (s - t)^2, with lambdas trained by gradient ascent. Target t ramps from 1.0 to 0.5 over the first 40% of gate steps. Log the shadow price lambda1 + 2 lambda2 (s - t).

**Final mask.** Keep units with P(on) of at least 0.5, then trim the lowest-probability units until the exact count is at most the target. Fold remaining fractional gate values into the weights.

**Masks, not physical pruning, for the main results.** A model with fixed 0/1 masks gives the same outputs as the physically pruned one, and masked units get no gradient. Run recovery and lm-eval on the masked full-size model. Build physical pruning only for unit test 1 and for latency. This removes the custom ragged-GQA attention, replaced modules and per-layer config from the critical path.

## Experiments
Every method gets the same weight-update tokens T = T_gate + T_rec (start at 20M + 20M, rescale after the Monday throughput test), the same FineWeb-Edu order, the same loss (CE + KL to the unpruned model) and the same two-stage LR schedule with a restart at T_gate.

| Row | Gate stage | Recovery | Tier | What it isolates |
| --- | --- | --- | --- | --- |
| R0 Unpruned | none | none | 1 | Upper bound |
| R2 Learned joint gates | T_gate, gates + weights | T_rec | 1 | Our method |
| R4 Global importance | none | T | 1 | Nonuniform cut without learning |
| R5 Uniform importance | none | T | 1 | Same fraction in every layer |
| R6 Layer dropping | none | T | 2 | ShortGPT Block Influence |
| R1 Dense continued | none | T | 2 | Gain from FineWeb-Edu training alone |
| R3 Gates-only | T_gate, weights frozen | T | 3 | Effect of training weights under the gates |
| R7 Learned shape + importance select | none | T | 3 | Which units vs how many per layer |
| R4' FLOP-matched global importance | none | T_gate / s + T_rec | 3 | Equal compute, not just tokens |

**Baselines.**
- R4: set all gates to 1, average the squared gradient of the loss per gate over about 2M calibration tokens, divide by the unit's param cost, and remove the lowest across all layers and unit types until the exact count hits the target.
- R5: the same score, but a fixed keep fraction per layer. At 50%: 512 conv channels, 8 heads (4 KV groups), 2304 MLP neurons per layer.
- R6: drop whole layers with the lowest Block Influence. It cannot hit 50% exactly (8 conv layers out gives 48.9%); report the landed size.

**Evaluation.** Perplexity on held-out FineWeb-Edu and WikiText-2. lm-eval 0-shot: ARC-Easy, ARC-Challenge, HellaSwag, PIQA, WinoGrande. Bootstrap confidence intervals on every benchmark; with one seed, a small gap between R2 and R4 is not a result.

**Figures.** Survival heatmap (fraction of conv channels, heads and neurons kept per layer, attention and conv layers marked); accuracy vs params kept for every method.

## Schedule
Numbers freeze Thursday evening, Dec 10. If the slot turns out to be Dec 9 or 10, merge Wednesday and Thursday and drop everything below the cut line. Assign A, B and C among Arjun, Trishanth and Rohan.

| Day | A: gates and masks | B: training and baselines | C: evals and slides |
| --- | --- | --- | --- |
| Mon Dec 7 | Gate modules on the HF LFM2 model; count_params; unit tests passing | Rent GPU; tokenize about 250M FineWeb-Edu tokens; training loop with chunked CE + KL; 2-minute throughput test | Ask staff for the slot; R0 evals and perplexity; slide skeleton with the novelty slide |
| Tue Dec 8 | Pilot gate run at 50% (a few M tokens) to set gate and Lagrangian LRs; then the full R2 gate stage | Importance scores; build R4 and R5 masks; start their recovery | Eval script that loads any mask file; heatmap plotting code |
| Wed Dec 9 | Final R2 mask; R2 recovery; survival heatmap | R6 and R1 if Tier 1 is safe | Eval R2, R4, R5; accuracy vs size figure; results slides |
| Thu Dec 10 | R3 or R7 if time; latency (stretch) | Finish any Tier 2 runs | Freeze numbers by evening; rehearse |

Monday's gate: by end of day, unit tests pass and the training loop runs one step on the GPU. If not, Tuesday morning goes to fixing that before anything else.

## Compute
Train on one rented A100 80GB or H100 in bf16; keep honeydew for evals and latency. Tier 1 at one size is about 200M training tokens. The throughput figures are estimates from 6N FLOPs per token; the Monday test replaces them.

| GPU | Est. time for 200M tokens | Approx. price per hour |
| --- | --- | --- |
| H100 | 21 to 36 min | $2 to $4.30 |
| A100 80GB | 1.1 to 1.9 h | $1.20 to $2.70 |
| RTX 2080 Ti (honeydew) | 7 to 14 h per card | free, shared |

Expected total: roughly $15 to $50. Avoid training on honeydew: no bf16 (LFM2 may overflow in fp16), 11 GB memory, and no FlashAttention 2.

## Risks and fallbacks
| Risk | Fallback |
| --- | --- |
| Gate code or count_params not working by Monday night | Tuesday morning on it; cut R6, R1 and all Tier 3 rows |
| Gates do not reach the target size, or collapse | Pilot run sets gate and Lagrangian LRs; raise the Lagrangian LR or lengthen the ramp |
| Heatmap shows only MLP pruning | Report it as the finding: the price is 79% MLP; show conv and attention survival separately |
| Recovery erases the gap between R2 and R4 | Report it; lead with the heatmap and the R2 vs R4 comparison as an honest null |
| Single seed makes gaps unreadable | Bootstrap intervals; second data order for R2 and R4 if time |
| Physical pruning for latency breaks (ragged GQA, HF cache) | Latency is a stretch goal; time uniform vs learned shapes on random weights, or skip |

## Open questions and next steps
- [ ] Exact presentation slot, length, and whether a written report is due (ask staff Dec 7)
- [ ] What Arjun, Trishanth and Rohan have built so far
- [ ] Who is A, B and C
- [ ] Which GPU provider, and who holds the account
- [ ] Send the status reply to Aditya with the status line filled in
- [ ] Measured tokens per second and gate-stage cost ratio (Monday)
- [ ] Gate LR, gate weight decay and Lagrangian LR (Tuesday pilot)

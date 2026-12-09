"""Unit tests for Track C: survival summaries, perplexity evaluation, bootstrap CIs,
plotting data-prep & rendering, run comparison, and latency benchmarking.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Lfm2Config, Lfm2ForCausalLM

from lfm2_prune.accounting import count_exact_int, count_params_breakdown, total_prunable_params
from lfm2_prune.config import LFM2ArchSpec, make_lfm2_350m_config
from lfm2_prune.eval_utils import (
    CORE_LM_EVAL_TASKS,
    bootstrap_ci,
    evaluate_perplexity,
    extract_lm_eval_bootstrap_stats,
    extract_scores_from_lm_eval_output,
    paired_bootstrap_diff_ci,
    paired_macro_bootstrap_diff_ci,
    summarize_mask_survival,
)
from lfm2_prune.masks import GateValues
from lfm2_prune.physical_prune import physically_prune_model
from lfm2_prune.plotting import (
    plot_accuracy_vs_params,
    plot_gate_trajectory,
    plot_survival_heatmap,
    prepare_accuracy_vs_params_data,
    prepare_gate_trajectory_data,
    prepare_survival_heatmap_data,
)
from lfm2_prune.wrapper import GatedLfm2Wrapper

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_tiny_lfm2(seed: int = 42, attn_implementation: str = "eager") -> Lfm2ForCausalLM:
    """Small hybrid conv-attention LFM2 (6 layers: 4 conv + 2 GQA attn) for fast fp32 tests."""
    torch.manual_seed(seed)
    cfg = Lfm2Config(
        vocab_size=128,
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
    cfg._attn_implementation = attn_implementation
    return Lfm2ForCausalLM(cfg).float().eval()


def make_mixed_edge_case_mask(spec: LFM2ArchSpec) -> GateValues:
    """Build a non-canonical mixed mask exercising every structural edge case."""
    mask = GateValues.ones(spec)

    # Layer 0 (conv): op=0 while conv channels remain 1 -> tests parent-off canonicalization
    mask.op[0] = 0.0
    mask.neuron[0][48:] = 0.0  # 50% MLP

    # Layer 1 (attn): ragged GQA -> KV group 0: 2 heads, group 1: 1 head, group 2: 0 heads, group 3: 1 head
    # Total: 4/8 Q-heads, 3/4 KV groups
    mask.head[1] = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    mask.neuron[1][24:] = 0.0  # 25% MLP

    # Layer 2 (conv): op=1 with all channels=0 AND mlp=0 with non-zero neurons -> fully dropped layer!
    mask.op[2] = 1.0
    mask.conv[2].zero_()
    mask.mlp[2] = 0.0

    # Layer 3 (conv): partial conv (16/64) and mlp=1 with all neurons=0 -> dropped MLP
    mask.conv[3][16:] = 0.0
    mask.mlp[3] = 1.0
    mask.neuron[3].zero_()

    # Layer 4 (attn): fully alive
    # Layer 5 (conv): 32/64 conv, 64/96 MLP
    mask.conv[5][32:] = 0.0
    mask.neuron[5][64:] = 0.0

    return mask


# ---------------------------------------------------------------------------
# 1. summarize_mask_survival
# ---------------------------------------------------------------------------


def test_summarize_mask_survival_mixed_edge_cases():
    model = make_tiny_lfm2(seed=7)
    spec = LFM2ArchSpec.from_model(model)
    mask = make_mixed_edge_case_mask(spec)

    summary = summarize_mask_survival(mask, spec)
    canon = mask.binarize(0.5).canonicalize_hard_mask()
    bd = count_params_breakdown(canon, spec)

    assert summary["prunable_params_kept"] == count_exact_int(mask, spec)
    assert summary["prunable_params_kept"] == int(bd.total.item())
    assert summary["prunable_params_total"] == total_prunable_params(spec)
    assert math.isclose(
        summary["kept_fraction"],
        summary["prunable_params_kept"] / summary["prunable_params_total"],
        rel_tol=1e-12,
    )

    assert summary["breakdown"]["attn"]["kept_params"] == int(bd.attn_total.item())
    assert summary["breakdown"]["conv"]["kept_params"] == int(bd.conv_total.item())
    assert summary["breakdown"]["mlp"]["kept_params"] == int(bd.mlp_total.item())

    layers = summary["layers"]
    assert len(layers) == 6

    # Layer 0: op dropped by parent gate, MLP 50%
    assert layers[0]["layer_type"] == "conv"
    assert layers[0]["op_alive"] is False
    assert layers[0]["conv_survival"] == 0.0
    assert layers[0]["kept_conv"] == 0
    assert layers[0]["mlp_alive"] is True
    assert layers[0]["neuron_survival"] == pytest.approx(0.5)

    # Layer 1: ragged GQA (4/8 heads, 3/4 KV groups)
    assert layers[1]["layer_type"] == "attn"
    assert layers[1]["op_alive"] is True
    assert layers[1]["kept_heads"] == 4
    assert layers[1]["head_survival"] == pytest.approx(0.5)
    assert layers[1]["kept_kv_groups"] == 3
    assert layers[1]["kv_group_survival"] == pytest.approx(0.75)
    assert layers[1]["heads_per_kv_group"] == [2, 1, 0, 1]
    assert layers[1]["conv_survival"] is None

    # Layer 2: fully dropped layer (op=1 with 0 children + mlp=0 with non-zero children)
    assert layers[2]["op_alive"] is False
    assert layers[2]["mlp_alive"] is False
    assert layers[2]["layer_alive"] is False
    assert layers[2]["layer_params"] == 0

    # Layer 3: dropped MLP via 0 alive neurons
    assert layers[3]["op_alive"] is True
    assert layers[3]["conv_survival"] == pytest.approx(16 / 64)
    assert layers[3]["mlp_alive"] is False
    assert layers[3]["neuron_survival"] == 0.0
    assert layers[3]["mlp_params"] == 0

    assert summary["dropped_layers"] == [2]
    assert summary["dropped_ops"] == [0, 2]
    assert summary["dropped_mlps"] == [2, 3]


def test_summarize_mask_survival_350m_meta_spec():
    cfg = make_lfm2_350m_config()
    with torch.device("meta"):
        model = Lfm2ForCausalLM(cfg)
    spec = LFM2ArchSpec.from_model(model)

    # Unpruned R0
    s_full = summarize_mask_survival(GateValues.ones(spec), spec)
    assert s_full["prunable_params_kept"] == 287_374_080
    assert s_full["prunable_params_total"] == 287_374_080
    assert s_full["total_params_kept"] == 354_483_968
    assert s_full["kept_fraction"] == pytest.approx(1.0)
    assert s_full["breakdown"]["mlp"]["share_of_full"] == pytest.approx(0.7882, abs=1e-3)
    assert s_full["breakdown"]["conv"]["share_of_full"] == pytest.approx(0.1461, abs=1e-3)
    assert s_full["breakdown"]["attn"]["share_of_full"] == pytest.approx(0.0657, abs=1e-3)

    # R5 Uniform 50% (PLAN.md: 512 conv channels, 8 heads / 4 KV groups, 2304 MLP neurons)
    r5 = GateValues.ones(spec)
    for ls in spec.layers:
        l = ls.layer_idx
        r5.neuron[l][2304:] = 0.0
        if ls.is_attention:
            r5.head[l][8:] = 0.0
        else:
            r5.conv[l][512:] = 0.0
    s_r5 = summarize_mask_survival(r5, spec)
    assert s_r5["prunable_params_kept"] == count_exact_int(r5, spec)
    assert s_r5["kept_fraction"] == pytest.approx(0.5, abs=2e-4)
    assert s_r5["unit_totals"]["heads"]["survival"] == pytest.approx(0.5)
    assert s_r5["unit_totals"]["kv_groups"]["survival"] == pytest.approx(0.5)
    assert s_r5["unit_totals"]["conv_channels"]["survival"] == pytest.approx(0.5)
    assert s_r5["unit_totals"]["neurons"]["survival"] == pytest.approx(0.5)

    # R6 Layer drop: 8 conv layers dropped -> 48.9% (matches PLAN.md)
    r6 = GateValues.ones(spec)
    for l in spec.conv_layer_indices[:8]:
        r6.op[l] = 0.0
        r6.mlp[l] = 0.0
    s_r6 = summarize_mask_survival(r6, spec)
    assert len(s_r6["dropped_layers"]) == 8
    assert s_r6["kept_pct"] == pytest.approx(48.9, abs=0.05)


# ---------------------------------------------------------------------------
# 2. evaluate_perplexity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len,stride", [(16, 16), (16, 8)])
def test_evaluate_perplexity_masked_equals_physically_pruned(seq_len: int, stride: int):
    model = make_tiny_lfm2(seed=13)
    spec = LFM2ArchSpec.from_model(model)
    mask = make_mixed_edge_case_mask(spec)

    gen = torch.Generator().manual_seed(99)
    # 55 tokens exercises multiple full batches + a shorter tail window!
    token_ids = torch.randint(0, model.config.vocab_size, (55,), generator=gen)

    # Unpruned baseline
    res_unpruned = evaluate_perplexity(model, token_ids, seq_len=seq_len, stride=stride, batch_size=2, device="cpu")
    assert math.isfinite(res_unpruned["ppl"]) and res_unpruned["ppl"] > 1.0
    if stride < seq_len:
        assert res_unpruned["num_tokens"] == len(token_ids) - 1

    # Verify chunk_nlls weighted average matches mean_nll exactly
    weighted_nll = sum(
        nll * cnt for nll, cnt in zip(res_unpruned["chunk_nlls"], res_unpruned["chunk_token_counts"], strict=True)
    ) / sum(res_unpruned["chunk_token_counts"])
    assert weighted_nll == pytest.approx(res_unpruned["mean_nll"], rel=1e-12, abs=1e-12)

    # Physically pruned model
    pruned_model = physically_prune_model(model, mask, spec).eval()
    res_pruned = evaluate_perplexity(
        pruned_model, token_ids, seq_len=seq_len, stride=stride, batch_size=2, device="cpu"
    )

    # Masked model via GatedLfm2Wrapper (fixed_mask mode)
    wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=mask)
    try:
        res_masked_wrapper = evaluate_perplexity(
            wrapper, token_ids, seq_len=seq_len, stride=stride, batch_size=2, device="cpu"
        )
        # Direct call to wrapped underlying HF model (same path lm-eval uses)
        res_masked_direct = evaluate_perplexity(
            model, token_ids, seq_len=seq_len, stride=stride, batch_size=2, device="cpu"
        )
    finally:
        wrapper.remove_hooks()

    assert res_masked_wrapper["num_tokens"] == res_pruned["num_tokens"]
    assert abs(res_masked_wrapper["ppl"] - res_pruned["ppl"]) < 1e-4
    assert abs(res_masked_wrapper["mean_nll"] - res_pruned["mean_nll"]) < 1e-5
    assert abs(res_masked_direct["ppl"] - res_pruned["ppl"]) < 1e-4
    # Pruning should change logits/PPL noticeably relative to unpruned
    assert abs(res_pruned["ppl"] - res_unpruned["ppl"]) > 1e-2


def test_evaluate_perplexity_matches_manual_reference():
    model = make_tiny_lfm2(seed=21)
    tokens = torch.tensor([1, 5, 12, 3, 9, 4, 7, 2, 11, 8], dtype=torch.long)

    # Reference for seq_len=6, stride=3:
    # Window 0: [0:6] -> score targets 1..5 (5 tokens)
    # Window 1: [3:9] -> score targets 6..8 (3 tokens, local shift pos 2..4)
    # Window 2: [6:10] -> score target 9 (1 token, local shift pos 2)
    with torch.no_grad():
        l0 = model(input_ids=tokens[0:6].unsqueeze(0), use_cache=False).logits[0, :-1].float()
        loss0 = F.cross_entropy(l0, tokens[1:6], reduction="sum").item()

        l1 = model(input_ids=tokens[3:9].unsqueeze(0), use_cache=False).logits[0, :-1].float()
        loss1 = F.cross_entropy(l1[2:], tokens[6:9], reduction="sum").item()

        l2 = model(input_ids=tokens[6:10].unsqueeze(0), use_cache=False).logits[0, :-1].float()
        loss2 = F.cross_entropy(l2[2:], tokens[9:10], reduction="sum").item()

    ref_mean_nll = (loss0 + loss1 + loss2) / 9.0
    res = evaluate_perplexity(model, tokens, seq_len=6, stride=3, batch_size=2, device="cpu")
    assert res["num_tokens"] == 9
    assert res["mean_nll"] == pytest.approx(ref_mean_nll, rel=1e-6, abs=1e-6)
    assert res["ppl"] == pytest.approx(math.exp(ref_mean_nll), rel=1e-6)


# ---------------------------------------------------------------------------
# 3. Bootstrap CIs & lm-eval stats
# ---------------------------------------------------------------------------


def test_bootstrap_ci_determinism_and_statistical_sanity():
    rng = np.random.default_rng(123)
    vals_small = rng.binomial(1, 0.65, size=200).astype(float)
    vals_large = rng.binomial(1, 0.65, size=4000).astype(float)

    ci1 = bootstrap_ci(vals_small, num_resamples=5_000, alpha=0.05, seed=42)
    ci2 = bootstrap_ci(vals_small, num_resamples=5_000, alpha=0.05, seed=42)
    assert ci1 == ci2  # exact determinism

    assert ci1["n"] == 200
    assert ci1["ci_low"] < ci1["mean"] < ci1["ci_high"]
    assert ci1["std_err"] > 0.0

    ci_large = bootstrap_ci(vals_large, num_resamples=5_000, alpha=0.05, seed=42)
    assert ci_large["ci_low"] <= 0.65 <= ci_large["ci_high"]
    # Larger sample -> tighter CI
    assert (ci_large["ci_high"] - ci_large["ci_low"]) < 0.5 * (ci1["ci_high"] - ci1["ci_low"])

    # Constant array
    ci_const = bootstrap_ci([0.5] * 25, num_resamples=1000, seed=42)
    assert ci_const["mean"] == 0.5
    assert ci_const["std_err"] == 0.0
    assert ci_const["ci_low"] == 0.5 and ci_const["ci_high"] == 0.5


def test_paired_bootstrap_diff_ci():
    rng = np.random.default_rng(7)
    base = rng.binomial(1, 0.50, size=1000).astype(float)

    # Identical arrays -> zero diff, p=1.0
    same = paired_bootstrap_diff_ci(base, base, num_resamples=5_000, seed=42)
    assert same["mean_diff"] == 0.0
    assert same["ci_low"] == 0.0 and same["ci_high"] == 0.0
    assert same["p_value"] == 1.0

    # Clearly better A (flips 80 zeros to ones)
    better_a = base.copy()
    zero_idx = np.flatnonzero(better_a == 0.0)[:80]
    better_a[zero_idx] = 1.0
    sig = paired_bootstrap_diff_ci(better_a, base, num_resamples=5_000, seed=42)
    assert sig["mean_diff"] == pytest.approx(0.08, abs=1e-12)
    assert sig["ci_low"] > 0.0
    assert sig["p_value"] < 0.005
    assert sig["p_a_gt_b"] > 0.99

    # Balanced noise around zero diff -> non-significant
    noisy_a = rng.normal(0.0, 1.0, size=500)
    noisy_b = noisy_a + rng.normal(0.0, 0.2, size=500)
    # Center the diff to near zero
    noisy_b = noisy_b - np.mean(noisy_b - noisy_a)
    null_res = paired_bootstrap_diff_ci(noisy_a, noisy_b, num_resamples=5_000, seed=42)
    assert null_res["ci_low"] < 0.0 < null_res["ci_high"]
    assert null_res["p_value"] > 0.5

    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci([1.0, 0.0], [1.0])


def test_extract_lm_eval_bootstrap_stats_and_paired_macro():
    rng = np.random.default_rng(2026)
    samples_r2 = {
        "arc_easy": rng.binomial(1, 0.72, size=400).astype(float).tolist(),
        "arc_challenge": rng.binomial(1, 0.45, size=300).astype(float).tolist(),
        "hellaswag": rng.binomial(1, 0.58, size=500).astype(float).tolist(),
        "piqa": rng.binomial(1, 0.74, size=350).astype(float).tolist(),
        "winogrande": rng.binomial(1, 0.62, size=300).astype(float).tolist(),
        # Extra non-core task should NOT pollute the 5-task core macro average
        "mmlu": rng.binomial(1, 0.25, size=200).astype(float).tolist(),
    }

    stats1 = extract_lm_eval_bootstrap_stats(samples_r2, num_resamples=3_000, seed=42)
    stats2 = extract_lm_eval_bootstrap_stats(samples_r2, num_resamples=3_000, seed=42)
    assert stats1 == stats2

    assert set(stats1["tasks"].keys()) == set(samples_r2.keys())
    assert stats1["macro"]["tasks"] == list(CORE_LM_EVAL_TASKS)
    expected_macro = float(np.mean([stats1["tasks"][t]["mean"] for t in CORE_LM_EVAL_TASKS]))
    assert stats1["macro"]["mean"] == pytest.approx(expected_macro, rel=1e-12)
    assert stats1["macro"]["ci_low"] < stats1["macro"]["mean"] < stats1["macro"]["ci_high"]

    # Create weaker R4 (flip ~5% of items from 1 to 0 on each task)
    samples_r4 = {}
    for k, vals in samples_r2.items():
        arr = np.array(vals, dtype=float)
        ones = np.flatnonzero(arr == 1.0)
        arr[ones[: max(1, len(ones) // 10)]] = 0.0
        samples_r4[k] = arr.tolist()

    paired = paired_macro_bootstrap_diff_ci(samples_r2, samples_r4, num_resamples=3_000, seed=42)
    assert paired["macro"]["tasks"] == list(CORE_LM_EVAL_TASKS)
    assert paired["macro"]["mean_diff"] > 0.03
    assert paired["macro"]["ci_low"] > 0.0
    assert paired["macro"]["p_value"] < 0.005


def test_extract_scores_from_lm_eval_output():
    fake_output = {
        "samples": {
            "arc_challenge": [
                {"doc_id": 2, "acc": 1.0, "acc_norm": 0.0},
                {"doc_id": 0, "acc": 0.0, "acc_norm": 1.0},
                {"doc_id": 1, "acc": 1.0, "acc_norm": 1.0},
            ],
            "winogrande": [
                {"doc_id": 1, "acc": 0.0},
                {"doc_id": 0, "acc": 1.0},
            ],
        }
    }
    scores, metrics = extract_scores_from_lm_eval_output(fake_output)
    assert metrics == {"arc_challenge": "acc_norm", "winogrande": "acc"}
    # Sorted by doc_id (0, 1, 2)
    assert scores["arc_challenge"] == [1.0, 1.0, 0.0]
    assert scores["winogrande"] == [1.0, 0.0]


# ---------------------------------------------------------------------------
# 4. Plotting data preparation & rendering
# ---------------------------------------------------------------------------


def _sample_eval_records() -> list[dict]:
    return [
        {
            "run_name": "R0",
            "params_kept_pct": 100.0,
            "perplexity": {"fineweb_edu": {"ppl": 10.2}, "wikitext2": {"ppl": 11.4}},
            "lm_eval": {"macro": {"mean": 0.620, "ci_low": 0.608, "ci_high": 0.632}},
        },
        {
            "run_name": "R2_70",
            "params_kept_pct": 70.0,
            "perplexity": {"fineweb_edu": {"ppl": 11.1}, "wikitext2": {"ppl": 12.6}},
            "lm_eval": {"macro": {"mean": 0.595, "ci_low": 0.583, "ci_high": 0.607}},
        },
        {
            "run_name": "R2_50",
            "params_kept_pct": 50.0,
            "perplexity": {"fineweb_edu": {"ppl": 12.8}, "wikitext2": {"ppl": 14.5}},
            "lm_eval": {"macro": {"mean": 0.562, "ci_low": 0.550, "ci_high": 0.574}},
        },
        {
            "run_name": "R4_70",
            "params_kept_pct": 70.0,
            "perplexity": {"fineweb_edu": {"ppl": 11.5}, "wikitext2": {"ppl": 13.0}},
            "lm_eval": {"macro": {"mean": 0.585, "ci_low": 0.573, "ci_high": 0.597}},
        },
        {
            "run_name": "R4_50",
            "params_kept_pct": 50.0,
            "perplexity": {"fineweb_edu": {"ppl": 13.4}, "wikitext2": {"ppl": 15.1}},
            "lm_eval": {"macro": {"mean": 0.548, "ci_low": 0.536, "ci_high": 0.560}},
        },
        {
            "run_name": "R5_50",
            "params_kept_pct": 50.0,
            "perplexity": {"fineweb_edu": {"ppl": 14.1}, "wikitext2": {"ppl": 16.0}},
            "lm_eval": {"macro": {"mean": 0.531, "ci_low": 0.519, "ci_high": 0.543}},
        },
        {
            "run_name": "R6_49",
            "params_kept_pct": 48.9,
            "perplexity": {"fineweb_edu": {"ppl": 15.8}, "wikitext2": {"ppl": 18.2}},
            "lm_eval": {"macro": {"mean": 0.498, "ci_low": 0.486, "ci_high": 0.510}},
        },
    ]


def _sample_trajectory_rows() -> list[dict]:
    rows = []
    for step in [20, 0, 10, 30, 40, 50]:  # intentionally unsorted to test sorting
        t = max(0.5, 1.0 - 0.5 * (step / 20.0))
        s = t + 0.04 * math.exp(-step / 25.0)
        l1 = 0.05 * step
        l2 = 2.0
        rows.append({"step": step, "s": s, "t": t, "lambda1": l1, "lambda2": l2})
    return rows


def test_plotting_data_prep_unconditional():
    # 1. Survival heatmap data on 350M meta spec
    cfg = make_lfm2_350m_config()
    with torch.device("meta"):
        model = Lfm2ForCausalLM(cfg)
    spec = LFM2ArchSpec.from_model(model)

    mask = GateValues.ones(spec)
    mask.op[0] = 0.0
    mask.mlp[0] = 0.0  # fully dropped conv layer
    mask.head[2][:4] = 0.0  # 12/16 heads, 6/8 KV groups on attn layer 2
    mask.neuron[5][:2304] = 0.0  # 50% MLP on attn layer 5

    hm = prepare_survival_heatmap_data(mask, spec)
    assert hm["matrix"].shape == (3, 16)
    assert hm["dropped_layers"][0] is True
    assert hm["is_attention"] == [i in (2, 5, 8, 10, 12, 14) for i in range(16)]
    assert math.isnan(hm["matrix"][1, 0])  # KV group row is NaN on conv layer 0
    assert hm["matrix"][0, 2] == pytest.approx(12 / 16)
    assert hm["matrix"][1, 2] == pytest.approx(6 / 8)
    assert hm["matrix"][2, 5] == pytest.approx(0.5)
    assert "DROP" in hm["annotations"][0][0]

    # 2. Accuracy vs params data
    acc_data = prepare_accuracy_vs_params_data(_sample_eval_records(), ppl_key="fineweb_ppl")
    assert acc_data["has_acc"] is True
    assert acc_data["has_ppl"] is True
    assert set(acc_data["grouped"].keys()) == {"R0", "R2", "R4", "R5", "R6"}
    assert [p["params_kept_pct"] for p in acc_data["grouped"]["R2"]] == [50.0, 70.0]
    assert acc_data["grouped"]["R2"][0]["accuracy"] == pytest.approx(56.2)

    # 3. Gate trajectory data (sorted + shadow price formula + Track B log keys)
    traj = prepare_gate_trajectory_data(_sample_trajectory_rows())
    assert traj["step"].tolist() == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    expected_sp = traj["lambda1"] + 2.0 * traj["lambda2"] * (traj["s"] - traj["t"])
    np.testing.assert_allclose(traj["shadow_price"], expected_sp)

    track_b_rows = [
        {"step": 0, "expected_kept": 0.99, "target_kept": 1.0, "shadow_price": -0.02, "lambda1": 0.0, "lambda2": 1.0},
        {"step": 1, "expected_kept": 0.85, "target_kept": 0.8, "shadow_price": 0.12, "lambda1": 0.02, "lambda2": 1.0},
    ]
    traj_b = prepare_gate_trajectory_data(track_b_rows)
    np.testing.assert_allclose(traj_b["s"], [0.99, 0.85])
    np.testing.assert_allclose(traj_b["t"], [1.0, 0.8])
    np.testing.assert_allclose(traj_b["shadow_price"], [-0.02, 0.12])


def test_plotting_renders_pngs(tmp_path: Path):
    pytest.importorskip("matplotlib")

    cfg = make_lfm2_350m_config()
    with torch.device("meta"):
        model = Lfm2ForCausalLM(cfg)
    spec = LFM2ArchSpec.from_model(model)
    mask = GateValues.ones(spec)
    mask.op[0] = 0.0
    mask.mlp[0] = 0.0
    mask.head[2][:6] = 0.0
    mask.conv[1][:512] = 0.0
    mask.neuron[2][:2304] = 0.0

    p1 = plot_survival_heatmap(mask, spec, tmp_path / "heatmap.png")
    p2 = plot_accuracy_vs_params(_sample_eval_records(), tmp_path / "acc_vs_params.png")
    p3 = plot_gate_trajectory(_sample_trajectory_rows(), tmp_path / "trajectory.png")

    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 1_000


# ---------------------------------------------------------------------------
# 5. CLI scripts smoke tests (compare_runs & bench_latency)
# ---------------------------------------------------------------------------


def test_compare_runs_script_end_to_end(tmp_path: Path):
    compare_runs = _load_script_module("compare_runs.py")

    rng = np.random.default_rng(11)
    samples_r2 = {t: rng.binomial(1, 0.65, size=200).astype(float).tolist() for t in CORE_LM_EVAL_TASKS}
    samples_r4 = {}
    for t, vals in samples_r2.items():
        arr = np.array(vals)
        ones = np.flatnonzero(arr == 1.0)[:20]
        arr[ones] = 0.0
        samples_r4[t] = arr.tolist()

    s2_path = tmp_path / "r2_50_samples.json"
    s4_path = tmp_path / "r4_50_samples.json"
    s2_path.write_text(json.dumps({"samples": samples_r2}))
    s4_path.write_text(json.dumps({"samples": samples_r4}))

    r2_json = {
        "run_name": "R2_50",
        "params_kept_pct": 50.0,
        "perplexity": {"fineweb_edu": {"ppl": 12.5, "chunk_nlls": [2.5, 2.6, 2.4, 2.5]}},
        "lm_eval": extract_lm_eval_bootstrap_stats(samples_r2, num_resamples=500, seed=42),
        "samples_path": str(s2_path),
    }
    r4_json = {
        "run_name": "R4_50",
        "params_kept_pct": 50.0,
        "perplexity": {"fineweb_edu": {"ppl": 13.5, "chunk_nlls": [2.6, 2.7, 2.5, 2.6]}},
        "lm_eval": extract_lm_eval_bootstrap_stats(samples_r4, num_resamples=500, seed=42),
        "samples_path": str(s4_path),
    }
    p2 = tmp_path / "r2_50.json"
    p4 = tmp_path / "r4_50.json"
    p2.write_text(json.dumps(r2_json))
    p4.write_text(json.dumps(r4_json))

    md_table = compare_runs.format_results_table([(p2, r2_json), (p4, r4_json)], fmt="markdown")
    tex_table = compare_runs.format_results_table([(p2, r2_json), (p4, r4_json)], fmt="latex")
    assert "R2_50" in md_table and "R4_50" in md_table
    assert "\\begin{tabular}" in tex_table

    cmp = compare_runs.compare_pair(p2, p4, num_resamples=1_000, seed=42)
    assert cmp["lm_eval"]["macro"]["mean_diff"] > 0.05
    assert cmp["lm_eval"]["macro"]["p_value"] < 0.01
    assert cmp["perplexity_nll"]["fineweb_edu"]["mean_diff"] < 0.0
    report = compare_runs.format_pair_report(cmp)
    assert "Paired Bootstrap Comparison" in report


def test_bench_latency_tiny_synthetic_shapes(tmp_path: Path):
    bench_latency = _load_script_module("bench_latency.py")
    out_json = tmp_path / "latency.json"
    rc = bench_latency.main(
        [
            "--tiny",
            "--synthetic-shapes",
            "--batch-size",
            "1",
            "--prompt-len",
            "16",
            "--decode-steps",
            "4",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--device",
            "cpu",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    payload = json.loads(out_json.read_text())
    names = [r["name"] for r in payload["results"]]
    assert names[0] == "R0_unpruned"
    assert len(names) == 4
    for r in payload["results"]:
        assert r["prefill"]["median_ms"] > 0.0
        assert r["decode_ms_per_token"] > 0.0
        assert r["prefill_speedup"] > 0.0
        assert r["decode_speedup"] > 0.0


def test_eval_model_cli_end_to_end(tmp_path: Path):
    eval_model = _load_script_module("eval_model.py")

    model = make_tiny_lfm2(seed=5)
    spec = LFM2ArchSpec.from_model(model)
    model_dir = tmp_path / "tiny_model"
    model.save_pretrained(model_dir)

    mask = make_mixed_edge_case_mask(spec)
    mask_path = tmp_path / "mask.pt"
    mask.save(mask_path)

    # Save raw uint32 FineWeb-Edu-style validation bin + sidecar metadata
    val_tokens = np.arange(1, 65, dtype=np.uint32) % model.config.vocab_size
    bin_path = tmp_path / "val.bin"
    val_tokens.tofile(bin_path)
    bin_path.with_suffix(".bin.json").write_text(json.dumps({"dtype": "uint32"}))

    r0_out = tmp_path / "r0.json"
    masked_out = tmp_path / "r2_masked.json"

    assert (
        eval_model.main(
            [
                "--model",
                str(model_dir),
                "--run-name",
                "R0",
                "--fineweb-val-bin",
                str(bin_path),
                "--ppl-seq-len",
                "16",
                "--ppl-stride",
                "16",
                "--ppl-batch-size",
                "2",
                "--device",
                "cpu",
                "--num-bootstrap",
                "200",
                "--output",
                str(r0_out),
            ]
        )
        == 0
    )
    assert (
        eval_model.main(
            [
                "--model",
                str(model_dir),
                "--mask",
                str(mask_path),
                "--run-name",
                "R2_50",
                "--fineweb-val-bin",
                str(bin_path),
                "--ppl-seq-len",
                "16",
                "--ppl-stride",
                "16",
                "--ppl-batch-size",
                "2",
                "--device",
                "cpu",
                "--num-bootstrap",
                "200",
                "--output",
                str(masked_out),
            ]
        )
        == 0
    )

    r0_data = json.loads(r0_out.read_text())
    r2_data = json.loads(masked_out.read_text())
    assert r0_data["params_kept_pct"] == pytest.approx(100.0)
    assert r2_data["survival"]["prunable_params_kept"] == count_exact_int(mask, spec)
    assert r0_data["perplexity"]["fineweb_edu"]["ppl"] > 1.0
    assert r2_data["perplexity"]["fineweb_edu"]["ppl"] > 1.0
    assert "ppl_ci_low" in r2_data["perplexity"]["fineweb_edu"]


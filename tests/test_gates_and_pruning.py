"""Unit tests for Track A: hard-concrete gates, exact parameter accounting,
gate folding, physical pruning, gradient isolation, and Monte Carlo expectation.

Matches all three required unit tests in PLAN.md:
  1. Random hard masks + edge cases -> pruned model numel == count_params, logits match in fp32
  2. Fractional gates folded into w2 and out_proj -> matching logits in fp32
  3. Monte Carlo mean of exact count == expected count
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from transformers import Lfm2Config, Lfm2ForCausalLM

from lfm2_prune import (
    GatedLfm2Wrapper,
    GateValues,
    HardConcreteConfig,
    LFM2ArchSpec,
    LFM2GateModule,
    LagrangianSizeController,
    count_exact_int,
    count_model_prunable_params,
    count_model_unique_params,
    count_params,
    count_params_breakdown,
    fold_gates_into_model,
    make_lfm2_350m_config,
    physically_prune_model,
    total_prunable_params,
)


def make_tiny_lfm2(seed: int = 42, attn_implementation: str = "eager") -> Lfm2ForCausalLM:
    """Small hybrid conv-attention LFM2 model (6 layers: 4 conv + 2 GQA attn) for fast fp32 tests."""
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
    model = Lfm2ForCausalLM(cfg).float().eval()
    return model


def make_random_hard_mask(
    spec: LFM2ArchSpec,
    keep_prob: float,
    op_keep_prob: float = 0.9,
    mlp_keep_prob: float = 0.9,
    seed: int = 0,
) -> GateValues:
    gen = torch.Generator().manual_seed(seed)
    op = (torch.rand(spec.num_layers, generator=gen) < op_keep_prob).float()
    mlp = (torch.rand(spec.num_layers, generator=gen) < mlp_keep_prob).float()
    head = {
        ls.layer_idx: (torch.rand(ls.num_heads, generator=gen) < keep_prob).float()
        for ls in spec.layers
        if ls.is_attention
    }
    conv = {
        ls.layer_idx: (torch.rand(ls.conv_channels, generator=gen) < keep_prob).float()
        for ls in spec.layers
        if not ls.is_attention
    }
    neuron = {
        ls.layer_idx: (torch.rand(ls.intermediate_size, generator=gen) < keep_prob).float()
        for ls in spec.layers
    }
    return GateValues(op=op, mlp=mlp, head=head, conv=conv, neuron=neuron)


# ---------------------------------------------------------------------------
# Architecture & exact LFM2.5-350M-Base parameter verification
# ---------------------------------------------------------------------------


def test_lfm2_350m_exact_param_counts_on_meta():
    """Verify exact parameter counts for LFM2.5-350M-Base match PLAN.md down to the single param."""
    cfg = make_lfm2_350m_config()
    with torch.device("meta"):
        model = Lfm2ForCausalLM(cfg)
    spec = LFM2ArchSpec.from_model(model)

    assert spec.num_layers == 16
    assert spec.attn_layer_indices == (2, 5, 8, 10, 12, 14)
    assert len(spec.conv_layer_indices) == 10
    assert spec.total_gates == 16 + 16 + 16 * 4608 + 10 * 1024 + 6 * 16  # 84,096

    prunable = total_prunable_params(spec)
    assert prunable == 287_374_080
    assert count_model_prunable_params(model) == 287_374_080

    # Unique params = prunable + tied embed_tokens (67,108,864) + embedding_norm (1,024)
    assert spec.non_prunable_params == 67_108_864 + 1_024
    assert prunable + spec.non_prunable_params == 354_483_968

    # Breakdown shares match caveat in PLAN.md (~78.8% MLP, ~14.6% conv, ~6.6% attn)
    ones = GateValues.ones(spec)
    bd = count_params_breakdown(ones, spec)
    assert int(bd.total.item()) == 287_374_080
    assert int(bd.attn_total.item()) == 6 * (3_145_856 + 1_024)
    assert int(bd.conv_total.item()) == 10 * (4_197_376 + 1_024)
    assert int(bd.mlp_total.item()) == 16 * (14_155_776 + 1_024)
    assert abs(bd.mlp_total.item() / prunable - 0.7882) < 1e-3
    assert abs(bd.conv_total.item() / prunable - 0.1461) < 1e-3
    assert abs(bd.attn_total.item() / prunable - 0.0657) < 1e-3


def test_hard_concrete_init_prob_on():
    """Initial P(on) should equal 0.99 and offset should equal (2/3)*log(11) ~= 1.5986."""
    cfg = HardConcreteConfig()
    assert math.isclose(cfg.prob_offset, (2.0 / 3.0) * math.log(11.0), rel_tol=1e-12)
    assert math.isclose(cfg.prob_offset, 1.5985968483, abs_tol=1e-6)

    model = make_tiny_lfm2()
    spec = LFM2ArchSpec.from_model(model)
    gates = LFM2GateModule(spec, cfg=cfg)
    probs = gates.probs_on()

    for t in probs.all_tensors():
        assert t.dtype == torch.float32
        assert torch.allclose(t, torch.full_like(t, 0.99), atol=1e-5)


# ---------------------------------------------------------------------------
# Required Unit Test 1: Hard masks + edge cases == physical pruning (numel + logits)
# ---------------------------------------------------------------------------


def _assert_masked_equals_pruned(model: Lfm2ForCausalLM, mask: GateValues, input_ids: torch.Tensor):
    spec = LFM2ArchSpec.from_model(model)

    # 1. Exact parameter accounting check (float64 count_params == integer count_exact_int == physical numel)
    expected_num = count_params(mask, spec)
    expected_int = count_exact_int(mask, spec)
    assert expected_num.dtype in (torch.float32, torch.float64)
    assert int(round(expected_num.item())) == expected_int
    assert abs(expected_num.item() - expected_int) == 0.0

    pruned = physically_prune_model(model, mask, spec).eval()
    actual_prunable = count_model_prunable_params(pruned)
    actual_total = count_model_unique_params(pruned)
    assert actual_prunable == expected_int, f"prunable numel {actual_prunable} != count_params {expected_int}"
    assert actual_total == expected_int + spec.non_prunable_params

    # 2. Exact logit equivalence in fp32
    wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=mask)
    try:
        with torch.no_grad():
            masked_logits = wrapper(input_ids=input_ids).logits
            pruned_logits = pruned(input_ids=input_ids).logits
    finally:
        wrapper.remove_hooks()

    max_diff = (masked_logits - pruned_logits).abs().max().item()
    assert torch.allclose(masked_logits, pruned_logits, atol=1e-4, rtol=1e-4), f"max logit diff: {max_diff}"


@pytest.mark.parametrize("seed,keep_prob", [(0, 0.5), (1, 0.25), (2, 0.75), (3, 0.1)])
def test_unit1_random_hard_masks_match_physical_pruning(seed: int, keep_prob: float):
    """Unit test 1 (random hard masks): pruned numel == count_params and logits match in fp32."""
    model = make_tiny_lfm2(seed=10)
    spec = LFM2ArchSpec.from_model(model)
    mask = make_random_hard_mask(spec, keep_prob=keep_prob, op_keep_prob=0.8, mlp_keep_prob=0.8, seed=seed)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12))
    _assert_masked_equals_pruned(model, mask, input_ids)


def test_unit1_edge_cases_match_physical_pruning():
    """Unit test 1 (edge cases):
    - all heads off with op=1
    - all conv channels off with op=1
    - all MLP neurons off with mlp=1
    - op=0 with heads/conv marked 1
    - mlp=0 with neurons marked 1
    - fully dropped attention layer (op=0, mlp=0)
    - fully dropped conv layer (op=0, mlp=0)
    - ragged GQA: KV groups with 0, 1, and 2 heads alive in the SAME attention layer
    - all-zeros mask (every layer dropped)
    - all-ones mask (unpruned)
    """
    model = make_tiny_lfm2(seed=7)
    spec = LFM2ArchSpec.from_model(model)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 10))

    # Edge case A: mixed edge cases in one mask
    mask = GateValues.ones(spec)
    # Layer 0 (conv): op=1, ALL conv channels off (operator_norm must drop!)
    mask.op[0] = 1.0
    mask.conv[0].zero_()
    # Layer 1 (attn): op=1, ALL heads off (operator_norm + q/k_layernorm must drop!)
    mask.op[1] = 1.0
    mask.head[1].zero_()
    # Layer 2 (conv): fully dropped layer (op=0, mlp=0, even with children=1!)
    mask.op[2] = 0.0
    mask.mlp[2] = 0.0
    # Layer 3 (conv): mlp=1, ALL neurons off (ffn_norm must drop!), op=1 with 3 channels
    mask.mlp[3] = 1.0
    mask.neuron[3].zero_()
    mask.conv[3].zero_()
    mask.conv[3][[2, 17, 63]] = 1.0
    # Layer 4 (attn): ragged GQA!
    # group 0 (heads 0,1): 0 alive -> KV group 0 dropped
    # group 1 (heads 2,3): 1 alive (head 3 only) -> KV group 1 kept
    # group 2 (heads 4,5): 2 alive (heads 4,5) -> KV group 2 kept
    # group 3 (heads 6,7): 1 alive (head 6 only) -> KV group 3 kept
    mask.head[4] = torch.tensor([0, 0, 0, 1, 1, 1, 1, 0], dtype=torch.float32)
    mask.mlp[4] = 0.0  # MLP dropped with neurons still marked 1
    # Layer 5 (conv): fully dropped via zero children
    mask.conv[5].zero_()
    mask.neuron[5].zero_()

    _assert_masked_equals_pruned(model, mask, input_ids)

    # Edge case B: fully dropped attention layer explicitly (op=0, mlp=0)
    mask_drop_attn = GateValues.ones(spec)
    mask_drop_attn.op[1] = 0.0
    mask_drop_attn.mlp[1] = 0.0
    mask_drop_attn.op[4] = 0.0
    mask_drop_attn.mlp[4] = 0.0
    _assert_masked_equals_pruned(model, mask_drop_attn, input_ids)

    # Edge case C: all zeros (every layer dropped -> only embeddings + embedding_norm)
    mask_zeros = GateValues.zeros(spec)
    _assert_masked_equals_pruned(model, mask_zeros, input_ids)

    # Edge case D: all ones (unpruned)
    mask_ones = GateValues.ones(spec)
    _assert_masked_equals_pruned(model, mask_ones, input_ids)


def test_unit1_sdpa_attention_backend_equivalence():
    """Verify ragged GQA physical pruning also matches under SDPA attention."""
    model = make_tiny_lfm2(seed=19, attn_implementation="sdpa")
    spec = LFM2ArchSpec.from_model(model)
    mask = make_random_hard_mask(spec, keep_prob=0.5, seed=99)
    # Force ragged GQA on layer 1
    mask.op[1] = 1.0
    mask.head[1] = torch.tensor([1, 0, 0, 0, 1, 1, 0, 1], dtype=torch.float32)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 10))
    _assert_masked_equals_pruned(model, mask, input_ids)


# ---------------------------------------------------------------------------
# Required Unit Test 2: Fractional gates folded into w2 and out_proj
# ---------------------------------------------------------------------------


def test_unit2_fractional_gate_folding_matches_logits():
    """Unit test 2: folding fractional gates into w2 and out_proj gives matching logits in fp32."""
    model = make_tiny_lfm2(seed=21)
    spec = LFM2ArchSpec.from_model(model)
    gen = torch.Generator().manual_seed(123)

    # Mix of exact 0.0, fractional values in (0, 1), and exact 1.0
    def _rand_frac(shape):
        vals = torch.rand(shape, generator=gen)
        vals = torch.where(vals < 0.25, torch.zeros_like(vals), vals)
        vals = torch.where(vals > 0.80, torch.ones_like(vals), vals)
        return vals

    frac_gates = GateValues(
        op=torch.tensor([0.7, 1.0, 0.0, 0.45, 0.85, 0.3], dtype=torch.float32),
        mlp=torch.tensor([1.0, 0.6, 0.0, 0.9, 0.25, 0.8], dtype=torch.float32),
        head={ls.layer_idx: _rand_frac((ls.num_heads,)) for ls in spec.layers if ls.is_attention},
        conv={ls.layer_idx: _rand_frac((ls.conv_channels,)) for ls in spec.layers if not ls.is_attention},
        neuron={ls.layer_idx: _rand_frac((ls.intermediate_size,)) for ls in spec.layers},
    )

    input_ids = torch.randint(0, model.config.vocab_size, (2, 12))

    # Forward with fractional gates active via hooks
    wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=frac_gates)
    with torch.no_grad():
        gated_logits = wrapper(input_ids=input_ids).logits
    wrapper.remove_hooks()

    # Fold fractional gates into a clean copy of the model
    folded_model = copy.deepcopy(model)
    fold_gates_into_model(folded_model, frac_gates, spec)

    with torch.no_grad():
        folded_logits_no_hooks = folded_model(input_ids=input_ids).logits

    # Also verify folded model + binary support mask gives identical logits
    binary_support = frac_gates.binarize(threshold=0.0).canonicalize_hard_mask()
    folded_wrapper = GatedLfm2Wrapper(folded_model, mode="fixed_mask", fixed_mask=binary_support)
    with torch.no_grad():
        folded_logits_binary_mask = folded_wrapper(input_ids=input_ids).logits
    folded_wrapper.remove_hooks()

    assert torch.allclose(gated_logits, folded_logits_no_hooks, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gated_logits, folded_logits_binary_mask, atol=1e-4, rtol=1e-4)


def test_unit2_extract_final_mask_and_fold_end_to_end():
    """Verify extract_final_mask hits <= target budget and folding preserves exact logits."""
    model = make_tiny_lfm2(seed=33)
    spec = LFM2ArchSpec.from_model(model)
    wrapper = GatedLfm2Wrapper(model, mode="learned")

    # Perturb log_alpha to get a realistic spread of P(on) across (0.05, 0.99)
    torch.manual_seed(77)
    with torch.no_grad():
        for p in wrapper.gates.parameters():
            p.copy_(torch.randn_like(p) * 2.0 - 0.5)

    target_kept = 0.5
    binary_mask, fractional_gates = wrapper.gates.extract_final_mask(target_kept_fraction=target_kept)
    achieved = count_exact_int(binary_mask, spec)
    budget = int(math.floor(target_kept * total_prunable_params(spec)))
    assert achieved <= budget
    assert achieved > 0

    input_ids = torch.randint(0, model.config.vocab_size, (2, 10))
    with torch.no_grad():
        # Logits using kept fractional deterministic gates
        pre_fold_logits = wrapper(input_ids=input_ids, gate_values=fractional_gates).logits

    wrapper.remove_hooks()
    fold_gates_into_model(model, fractional_gates, spec)
    post_wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=binary_mask)
    with torch.no_grad():
        post_fold_logits = post_wrapper(input_ids=input_ids).logits
    post_wrapper.remove_hooks()

    assert torch.allclose(pre_fold_logits, post_fold_logits, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Required Unit Test 3: Monte Carlo mean of exact count == expected count
# ---------------------------------------------------------------------------


def test_unit3_monte_carlo_mean_matches_expected_count():
    """Unit test 3: Monte Carlo mean of exact count on hard-concrete samples matches
    `expected_params()` for total, attn, conv, and MLP — including nontrivial `g_m` and `A`.
    """
    torch.manual_seed(2026)
    cfg = Lfm2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=8,
        block_auto_adjust_ff_dim=False,
        num_hidden_layers=4,
        num_attention_heads=6,
        num_key_value_heads=3,
        full_attn_idxs=[1, 3],
        conv_L_cache=3,
        conv_bias=False,
        tie_word_embeddings=True,
    )
    with torch.device("meta"):
        model = Lfm2ForCausalLM(cfg)
    spec = LFM2ArchSpec.from_model(model)
    gates = LFM2GateModule(spec)

    # Choose mixed log_alpha values so P_op, P_mlp, q_j, g_m, A_q, A_c, A_r are ALL in (0.1, 0.9)
    with torch.no_grad():
        gates.op_gates.log_alpha.copy_(torch.tensor([-1.5, -1.0, -2.0, -0.8]))
        gates.mlp_gates.log_alpha.copy_(torch.tensor([-1.2, -1.8, -0.9, -1.6]))
        for g in gates.head_gates.values():
            g.log_alpha.copy_(torch.randn_like(g.log_alpha) * 0.8 - 2.2)
        for g in gates.conv_gates.values():
            g.log_alpha.copy_(torch.randn_like(g.log_alpha) * 0.6 - 3.5)
        for g in gates.neuron_gates.values():
            g.log_alpha.copy_(torch.randn_like(g.log_alpha) * 0.8 - 2.4)

    expected = gates.expected_params_breakdown()

    # Vectorized Monte Carlo simulation using exact same hard-concrete sampler
    num_samples = 25_000
    hc = gates.cfg

    def _sample_binary(log_alpha: torch.Tensor) -> torch.Tensor:
        u = torch.empty((num_samples, *log_alpha.shape), dtype=torch.float32).uniform_(hc.eps, 1.0 - hc.eps)
        logit_u = torch.log(u) - torch.log1p(-u)
        s = torch.sigmoid((logit_u + log_alpha.unsqueeze(0)) / hc.beta)
        s_bar = s * (hc.zeta - hc.gamma) + hc.gamma
        return (s_bar > 0.0).to(torch.float64)

    op_s = _sample_binary(gates.op_gates.log_alpha)  # (N, L)
    mlp_s = _sample_binary(gates.mlp_gates.log_alpha)  # (N, L)

    attn_samples = torch.zeros(num_samples, dtype=torch.float64)
    conv_samples = torch.zeros(num_samples, dtype=torch.float64)
    mlp_samples = torch.zeros(num_samples, dtype=torch.float64)

    for ls in spec.layers:
        l = ls.layer_idx
        h = ls.hidden_size
        if ls.is_attention:
            q_s = _sample_binary(gates.head_gates[str(l)].log_alpha)  # (N, num_heads)
            g_s = (q_s.view(num_samples, ls.num_kv_heads, ls.group_size).sum(dim=-1) > 0).to(torch.float64)
            a_q = (q_s.sum(dim=-1) > 0).to(torch.float64)
            attn_samples += op_s[:, l] * (2 * h * ls.head_dim * (q_s.sum(dim=-1) + g_s.sum(dim=-1)) + a_q * (h + 2 * ls.head_dim))
        else:
            c_s = _sample_binary(gates.conv_gates[str(l)].log_alpha)  # (N, conv_channels)
            a_c = (c_s.sum(dim=-1) > 0).to(torch.float64)
            conv_samples += op_s[:, l] * ((4 * h + ls.conv_kernel_size) * c_s.sum(dim=-1) + a_c * h)

        r_s = _sample_binary(gates.neuron_gates[str(l)].log_alpha)  # (N, intermediate_size)
        a_r = (r_s.sum(dim=-1) > 0).to(torch.float64)
        mlp_samples += mlp_s[:, l] * (3 * h * r_s.sum(dim=-1) + a_r * h)

    total_samples = attn_samples + conv_samples + mlp_samples

    for name, samples, analytic in [
        ("total", total_samples, expected.total.item()),
        ("attn", attn_samples, expected.attn_total.item()),
        ("conv", conv_samples, expected.conv_total.item()),
        ("mlp", mlp_samples, expected.mlp_total.item()),
    ]:
        mc_mean = samples.mean().item()
        mc_se = samples.std(unbiased=True).item() / math.sqrt(num_samples)
        z_score = abs(mc_mean - analytic) / max(mc_se, 1e-6)
        assert z_score < 3.5, f"{name}: MC mean={mc_mean:.2f} vs analytic={analytic:.2f} (SE={mc_se:.2f}, z={z_score:.2f})"


# ---------------------------------------------------------------------------
# Additional robustness checks for Tracks B & C
# ---------------------------------------------------------------------------


def test_masked_units_receive_zero_gradient():
    """During recovery with a fixed 0/1 mask, masked-out weights must receive exactly zero grad."""
    model = make_tiny_lfm2(seed=55).train()
    spec = LFM2ArchSpec.from_model(model)
    mask = GateValues.ones(spec)

    # Prune specific units:
    # - Layer 0 (conv): channel 3 off, neuron 5 off
    mask.conv[0][3] = 0.0
    mask.neuron[0][5] = 0.0
    # - Layer 1 (attn): head 0 off (head 1 still on -> KV group 0 alive), heads 2 & 3 BOTH off (KV group 1 dead!)
    mask.head[1][0] = 0.0
    mask.head[1][2] = 0.0
    mask.head[1][3] = 0.0
    # - Layer 2 (conv): whole operator off (op=0), whole MLP off (mlp=0)
    mask.op[2] = 0.0
    mask.mlp[2] = 0.0

    wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=mask)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 8))
    loss = wrapper(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    wrapper.remove_hooks()

    h = spec.hidden_size
    d_h = spec.layers[1].head_dim

    # Layer 0 conv channel 3
    l0 = model.model.layers[0]
    assert l0.conv.out_proj.weight.grad[:, 3].abs().max().item() == 0.0
    assert l0.conv.conv.weight.grad[3].abs().max().item() == 0.0
    assert l0.conv.in_proj.weight.grad[3].abs().max().item() == 0.0
    assert l0.conv.in_proj.weight.grad[h + 3].abs().max().item() == 0.0
    assert l0.conv.in_proj.weight.grad[2 * h + 3].abs().max().item() == 0.0
    # Alive conv channel 0 DOES get grad
    assert l0.conv.out_proj.weight.grad[:, 0].abs().max().item() > 0.0

    # Layer 0 neuron 5
    assert l0.feed_forward.w2.weight.grad[:, 5].abs().max().item() == 0.0
    assert l0.feed_forward.w1.weight.grad[5].abs().max().item() == 0.0
    assert l0.feed_forward.w3.weight.grad[5].abs().max().item() == 0.0
    assert l0.feed_forward.w2.weight.grad[:, 0].abs().max().item() > 0.0

    # Layer 1 attention heads & KV groups
    l1 = model.model.layers[1]
    # Head 0 dead -> q_proj[0:d_h] and out_proj[:, 0:d_h] zero grad
    assert l1.self_attn.q_proj.weight.grad[0:d_h].abs().max().item() == 0.0
    assert l1.self_attn.out_proj.weight.grad[:, 0:d_h].abs().max().item() == 0.0
    # KV group 0 still alive via head 1 -> k_proj[0:d_h] and v_proj[0:d_h] nonzero grad
    assert l1.self_attn.k_proj.weight.grad[0:d_h].abs().max().item() > 0.0
    assert l1.self_attn.v_proj.weight.grad[0:d_h].abs().max().item() > 0.0
    # KV group 1 dead (heads 2 & 3 both off) -> k_proj[d_h:2*d_h] and v_proj[d_h:2*d_h] zero grad!
    assert l1.self_attn.k_proj.weight.grad[d_h : 2 * d_h].abs().max().item() == 0.0
    assert l1.self_attn.v_proj.weight.grad[d_h : 2 * d_h].abs().max().item() == 0.0

    # Layer 2 completely dropped -> norms and all weights zero grad
    l2 = model.model.layers[2]
    assert l2.operator_norm.weight.grad.abs().max().item() == 0.0
    assert l2.ffn_norm.weight.grad.abs().max().item() == 0.0
    assert l2.conv.in_proj.weight.grad.abs().max().item() == 0.0
    assert l2.feed_forward.w1.weight.grad.abs().max().item() == 0.0


def test_learned_gate_step_with_lagrangian_and_gradient_checkpointing():
    """Verify full joint gate + weight + Lagrangian step works cleanly with gradient checkpointing."""
    model = make_tiny_lfm2(seed=88).train()
    model.gradient_checkpointing_enable()
    wrapper = GatedLfm2Wrapper(model, mode="learned")
    lagrangian = LagrangianSizeController()

    weight_opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    gate_opt = torch.optim.AdamW(wrapper.gates.parameters(), lr=1e-2)
    lag_opt = torch.optim.Adam(lagrangian.parameters(), lr=1e-2, maximize=True)

    input_ids = torch.randint(0, model.config.vocab_size, (2, 8))

    for step in range(3):
        weight_opt.zero_grad()
        gate_opt.zero_grad()
        lag_opt.zero_grad()

        out = wrapper(input_ids=input_ids, labels=input_ids, use_cache=False)
        s = wrapper.gates.expected_kept_fraction()
        t = lagrangian.target_kept_at_step(step, total_gate_steps=10, target_kept=0.5, warmup_frac=0.4)
        l_lag, shadow_price = lagrangian(s, t)
        loss = out.loss + l_lag
        loss.backward()

        for p in wrapper.gates.parameters():
            assert p.dtype == torch.float32
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
        assert torch.isfinite(lagrangian.lambda1.grad)
        assert torch.isfinite(lagrangian.lambda2.grad)
        assert torch.isfinite(shadow_price)

        weight_opt.step()
        gate_opt.step()
        lag_opt.step()

    wrapper.remove_hooks()


def test_importance_gradient_mode_and_mask_roundtrip(tmp_path):
    """Verify Track B importance scoring (all-ones gates with requires_grad=True) and mask save/load."""
    model = make_tiny_lfm2(seed=101).eval()
    spec = LFM2ArchSpec.from_model(model)
    wrapper = GatedLfm2Wrapper(model, mode="disabled")

    ones = GateValues.ones(spec, requires_grad=True)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 8))
    loss = wrapper(input_ids=input_ids, labels=input_ids, gate_values=ones).loss
    loss.backward()
    wrapper.remove_hooks()

    for t in ones.all_tensors():
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()
        assert (t.grad ** 2).sum().item() > 0.0

    # Save/load roundtrip
    mask = make_random_hard_mask(spec, keep_prob=0.5, seed=5)
    mask.metadata["method"] = "R4_global_importance"
    save_path = tmp_path / "mask.pt"
    mask.save(save_path)
    loaded = GateValues.load(save_path)

    assert loaded.metadata == mask.metadata
    assert torch.equal(loaded.op, mask.op)
    assert torch.equal(loaded.mlp, mask.mlp)
    for k in mask.head:
        assert torch.equal(loaded.head[k], mask.head[k])
    for k in mask.conv:
        assert torch.equal(loaded.conv[k], mask.conv[k])
    for k in mask.neuron:
        assert torch.equal(loaded.neuron[k], mask.neuron[k])


def test_bf16_model_keeps_gates_and_counts_in_fp32():
    """Model in bf16 must keep log_alpha, lambdas, and count_params strictly in fp32."""
    model = make_tiny_lfm2(seed=111).to(torch.bfloat16).train()
    wrapper = GatedLfm2Wrapper(model, mode="learned")
    lagrangian = LagrangianSizeController()

    # Even if caller casts wrapper/lagrangian to bfloat16, gate params stay fp32
    wrapper.to(dtype=torch.bfloat16)
    lagrangian.to(dtype=torch.bfloat16)

    for p in wrapper.gates.parameters():
        assert p.dtype == torch.float32
    assert lagrangian.lambda1.dtype == torch.float32
    assert lagrangian.lambda2.dtype == torch.float32

    input_ids = torch.randint(0, model.config.vocab_size, (2, 8))
    out = wrapper(input_ids=input_ids, labels=input_ids)
    s = wrapper.gates.expected_kept_fraction()
    assert s.dtype == torch.float32
    l_lag, shadow = lagrangian(s, 0.5)
    assert l_lag.dtype == torch.float32
    assert shadow.dtype == torch.float32

    (out.loss.float() + l_lag).backward()
    for p in wrapper.gates.parameters():
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
    wrapper.remove_hooks()


def test_cached_prefill_and_decode_matches_physical_pruning():
    """Verify use_cache=True prefill + single-token decode matches between masked and pruned models."""
    model = make_tiny_lfm2(seed=202).eval()
    spec = LFM2ArchSpec.from_model(model)
    mask = make_random_hard_mask(spec, keep_prob=0.5, op_keep_prob=0.85, mlp_keep_prob=0.85, seed=12)
    # Force ragged GQA on layer 1 and dropped layer 2
    mask.op[1] = 1.0
    mask.head[1] = torch.tensor([1, 0, 0, 1, 1, 1, 0, 0], dtype=torch.float32)
    mask.op[2] = 0.0
    mask.mlp[2] = 0.0

    pruned = physically_prune_model(model, mask, spec).eval()
    wrapper = GatedLfm2Wrapper(model, mode="fixed_mask", fixed_mask=mask)

    prefill_ids = torch.randint(0, model.config.vocab_size, (2, 6))
    next_id = torch.randint(0, model.config.vocab_size, (2, 1))

    try:
        with torch.no_grad():
            m_pre = wrapper(input_ids=prefill_ids, use_cache=True)
            p_pre = pruned(input_ids=prefill_ids, use_cache=True)
            assert torch.allclose(m_pre.logits, p_pre.logits, atol=1e-4, rtol=1e-4)

            m_dec = wrapper(input_ids=next_id, cache=m_pre.cache, use_cache=True)
            p_dec = pruned(input_ids=next_id, cache=p_pre.cache, use_cache=True)
            assert torch.allclose(m_dec.logits, p_dec.logits, atol=1e-4, rtol=1e-4)
    finally:
        wrapper.remove_hooks()


def test_extract_final_mask_full_350m_scale():
    """Verify O(1) incremental trimming works accurately and quickly on all 84,096 gates of LFM2-350M."""
    cfg = make_lfm2_350m_config()
    with torch.device("meta"):
        model = Lfm2ForCausalLM(cfg)
    spec = LFM2ArchSpec.from_model(model)
    gates = LFM2GateModule(spec)

    torch.manual_seed(42)
    with torch.no_grad():
        for p in gates.parameters():
            # Keep most gates above P(on)=0.5 so trimming must remove ~40% of params
            p.copy_(torch.randn_like(p) * 1.5 + 1.0)

    binary, frac = gates.extract_final_mask(target_kept_fraction=0.5)
    achieved = count_exact_int(binary, spec)
    budget = 287_374_080 // 2
    assert achieved <= budget
    # Should land within one unit (~131k params max for a head, usually <= 3,072 for a neuron) of budget
    assert budget - achieved < 265_000
    assert abs(count_params(binary, spec).item() - achieved) == 0.0
    # Pruned units must be exact 0.0 in fractional values too
    for b_t, f_t in zip(binary.all_tensors(), frac.all_tensors()):
        assert (f_t[b_t == 0.0] == 0.0).all()


"""Unit and end-to-end smoke tests for Track B (losses, data, baselines, training)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import Lfm2Config, Lfm2ForCausalLM

from lfm2_prune.accounting import count_exact_int, total_prunable_params
from lfm2_prune.baselines import (
    build_global_importance_mask,
    build_layer_drop_mask,
    build_learned_shape_importance_mask,
    build_uniform_importance_mask,
    compute_block_influence,
    compute_gate_importance,
)
from lfm2_prune.config import LFM2ArchSpec, make_lfm2_350m_config
from lfm2_prune.data import TokenizedBinDataset, write_token_bin
from lfm2_prune.losses import chunked_ce_kl_loss, dense_ce_kl_loss
from lfm2_prune.masks import GateValues
from lfm2_prune.train import (
    TrainConfig,
    run_gate_stage,
    run_recovery_stage,
    two_stage_cosine_lr,
)


def make_tiny_lfm2(seed: int = 42) -> Lfm2ForCausalLM:
    """Small 6-layer hybrid conv-attention LFM2 (4 conv + 2 GQA attn) for fast tests."""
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
    cfg._attn_implementation = "eager"
    return Lfm2ForCausalLM(cfg).float()


def make_synthetic_loader(
    vocab_size: int = 128,
    seq_len: int = 32,
    num_batches: int = 8,
    batch_size: int = 2,
    seed: int = 0,
) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(num_batches):
        ids = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)
        batches.append({"input_ids": ids, "labels": ids.clone()})
    return batches


# ---------------------------------------------------------------------------
# 1. Chunked CE + KL loss equivalence (values + gradients + ignore_index)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("chunk_size", [5, 13, 64])
def test_chunked_ce_kl_matches_dense_values_and_grads(temperature: float, chunk_size: int) -> None:
    torch.manual_seed(123)
    B, T, H, V = 3, 17, 32, 97

    s_hidden_base = torch.randn(B, T, H, dtype=torch.float32)
    t_hidden = torch.randn(B, T, H, dtype=torch.float32)
    labels = torch.randint(0, V, (B, T), dtype=torch.long)
    # Inject -100 ignored tokens including an entire sequence & scattered positions
    labels[0, :] = -100
    labels[1, 3:7] = -100
    labels[2, -1] = -100

    s_head_dense = nn.Linear(H, V, bias=False)
    s_head_chunk = copy.deepcopy(s_head_dense)
    t_head = nn.Linear(H, V, bias=False)
    for p in t_head.parameters():
        p.requires_grad_(False)

    # Dense reference
    s_h_dense = s_hidden_base.clone().requires_grad_(True)
    s_logits = s_head_dense(s_h_dense)
    with torch.no_grad():
        t_logits = t_head(t_hidden)
    out_dense = dense_ce_kl_loss(
        student_logits=s_logits,
        teacher_logits=t_logits,
        labels=labels,
        ce_weight=0.7,
        kl_weight=1.3,
        temperature=temperature,
        ignore_index=-100,
        shift_labels=True,
    )
    out_dense.total.backward()

    # Chunked implementation
    s_h_chunk = s_hidden_base.clone().requires_grad_(True)
    out_chunk = chunked_ce_kl_loss(
        student_hidden=s_h_chunk,
        teacher_hidden=t_hidden,
        student_lm_head=s_head_chunk,
        teacher_lm_head=t_head,
        labels=labels,
        ce_weight=0.7,
        kl_weight=1.3,
        temperature=temperature,
        chunk_size=chunk_size,
        ignore_index=-100,
        shift_labels=True,
    )
    out_chunk.total.backward()

    assert out_chunk.num_tokens == out_dense.num_tokens
    assert torch.allclose(out_chunk.ce, out_dense.ce, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_chunk.kl, out_dense.kl, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_chunk.total, out_dense.total, atol=1e-5, rtol=1e-5)

    assert s_h_chunk.grad is not None and s_h_dense.grad is not None
    assert torch.allclose(s_h_chunk.grad, s_h_dense.grad, atol=1e-5, rtol=1e-5)
    assert s_head_chunk.weight.grad is not None and s_head_dense.weight.grad is not None
    assert torch.allclose(
        s_head_chunk.weight.grad, s_head_dense.weight.grad, atol=1e-5, rtol=1e-5
    )


def test_chunked_ce_kl_ce_only_and_all_ignored() -> None:
    torch.manual_seed(7)
    H, V = 16, 40
    s_head = nn.Linear(H, V, bias=False)
    s_h = torch.randn(2, 10, H, requires_grad=True)

    # CE only (no teacher)
    labels = torch.randint(0, V, (2, 10))
    out_chunk = chunked_ce_kl_loss(
        s_h, None, s_head, None, labels, ce_weight=1.0, kl_weight=0.0, chunk_size=4
    )
    out_dense = dense_ce_kl_loss(
        s_head(s_h.detach()), None, labels, ce_weight=1.0, kl_weight=0.0
    )
    assert torch.allclose(out_chunk.ce, out_dense.ce, atol=1e-5)
    assert out_chunk.kl.item() == 0.0
    out_chunk.total.backward()
    assert s_h.grad is not None and torch.isfinite(s_h.grad).all()

    # All -100 labels
    s_h2 = torch.randn(2, 6, H, requires_grad=True)
    all_ign = torch.full((2, 6), -100, dtype=torch.long)
    out_zero = chunked_ce_kl_loss(s_h2, None, s_head, None, all_ign, chunk_size=4)
    assert out_zero.num_tokens == 0
    assert out_zero.total.item() == 0.0
    out_zero.total.backward()
    assert s_h2.grad is not None and torch.all(s_h2.grad == 0.0)


# ---------------------------------------------------------------------------
# 2. TokenizedBinDataset deterministic ordering and slicing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint32, np.int32])
def test_tokenized_bin_dataset_deterministic_and_slicing(tmp_path: Path, dtype) -> None:
    tokens = np.arange(1000, 1100, dtype=dtype)
    bin_path = tmp_path / f"tokens_{np.dtype(dtype).name}.bin"
    written = write_token_bin(bin_path, tokens, dtype=dtype)
    assert written == 100

    ds_full = TokenizedBinDataset(bin_path, seq_len=16, dtype=dtype)
    assert len(ds_full) == 6  # 100 // 16 = 6 full chunks
    assert ds_full.effective_tokens == 96

    # Deterministic order across repeated reads
    first_pass = [ds_full[i]["input_ids"].tolist() for i in range(len(ds_full))]
    second_pass = [ds_full[i]["input_ids"].tolist() for i in range(len(ds_full))]
    assert first_pass == second_pass
    assert first_pass[0] == list(range(1000, 1016))
    assert first_pass[1] == list(range(1016, 1032))
    assert torch.equal(ds_full[0]["input_ids"], ds_full[0]["labels"])

    # Slicing with start_token and max_tokens
    ds_slice = TokenizedBinDataset(
        bin_path, seq_len=16, start_token=20, max_tokens=50, dtype=dtype
    )
    assert len(ds_slice) == 3  # 50 // 16 = 3
    assert ds_slice[0]["input_ids"].tolist() == list(range(1020, 1036))
    assert ds_slice[2]["input_ids"].tolist() == list(range(1052, 1068))

    # Works cleanly with PyTorch DataLoader
    dl = DataLoader(ds_slice, batch_size=2, shuffle=False)
    batches = list(dl)
    assert len(batches) == 2
    assert batches[0]["input_ids"].shape == (2, 16)
    assert batches[1]["input_ids"].shape == (1, 16)


# ---------------------------------------------------------------------------
# 3. Baselines: Importance, R4, R5, R6, R7
# ---------------------------------------------------------------------------


def test_compute_gate_importance_and_cleanup() -> None:
    model = make_tiny_lfm2(seed=1)
    teacher = make_tiny_lfm2(seed=2)
    batches = make_synthetic_loader(seq_len=16, num_batches=4, batch_size=2)

    scores = compute_gate_importance(
        model=model,
        dataloader=batches,
        num_tokens=64,
        device="cpu",
        kl_teacher=teacher,
        chunk_size=16,
    )

    # All tensors non-negative, finite, and at least some strictly positive
    for t in scores.all_tensors():
        assert torch.isfinite(t).all()
        assert (t >= 0).all()
    assert scores.op.sum().item() > 0.0
    assert scores.mlp.sum().item() > 0.0
    assert scores.metadata["num_tokens"] >= 64
    assert scores.metadata["used_kl_teacher"] is True

    # Model params requires_grad restored & hooks removed
    assert all(p.requires_grad for p in model.parameters())
    for layer in model.model.layers:
        assert len(layer.feed_forward._forward_hooks) == 0
        assert len(layer.feed_forward.w2._forward_pre_hooks) == 0


def test_r4_global_importance_budget_and_gqa_sibling_repricing() -> None:
    model = make_tiny_lfm2(seed=3)
    spec = LFM2ArchSpec.from_model(model)
    batches = make_synthetic_loader(seq_len=16, num_batches=3, batch_size=2)
    importance = compute_gate_importance(model, batches, num_tokens=48, device="cpu", chunk_size=16)

    total = total_prunable_params(spec)
    for target in (0.5, 0.7, 0.3):
        mask = build_global_importance_mask(spec, importance, target_kept_fraction=target)
        kept = count_exact_int(mask, spec)
        target_params = int(math.floor(target * total))
        assert kept <= target_params
        # Should be tight (within one largest single-unit cost of target)
        assert kept >= target_params - 4 * spec.hidden_size * 8 - 256
        assert mask.metadata["achieved_params"] == kept

    # Dedicated test verifying GQA sibling marginal cost update (2*h*d_h -> 4*h*d_h):
    # Construct importance where in attn layer 1, group 0 has heads (0, 1) with scores
    # (1.0, 3.0) and group 1 has heads (2, 3) with scores (2.0, 2.5).
    # Initially per-param ratios (divided by 2*h*d_h):
    #   head 0: 1.0, head 2: 2.0, head 3: 2.5, head 1: 3.0
    # After head 0 is pruned, head 1 becomes the last head in group 0, so its marginal
    # cost DOUBLES to 4*h*d_h -> its effective ratio drops from 3.0 to 1.5, which is
    # LOWER than head 2 (2.0)! So head 1 MUST be pruned second, BEFORE head 2!
    synth = GateValues.ones(spec)
    # Give neurons and conv channels huge scores so only heads in layer 1 are pruned first
    for l in synth.neuron:
        synth.neuron[l].fill_(1e9)
    for l in synth.conv:
        synth.conv[l].fill_(1e9)
    for l in synth.head:
        synth.head[l].fill_(1e9)
    synth.head[1] = torch.tensor([1.0, 3.0, 2.0, 2.5, 1e9, 1e9, 1e9, 1e9])

    # Target budget removes exactly 1 KV group = 4 * h * d_h params (head 0 + head 1)
    ls1 = spec.layers[1]
    kv_group_params = 4 * ls1.hidden_size * ls1.head_dim
    target_frac = (total - kv_group_params) / float(total)
    mask_gqa = build_global_importance_mask(spec, synth, target_kept_fraction=target_frac)

    # Head 0 and its sibling head 1 should BOTH be pruned, while heads 2 and 3 survive!
    assert mask_gqa.head[1][0].item() == 0.0
    assert mask_gqa.head[1][1].item() == 0.0
    assert mask_gqa.head[1][2].item() == 1.0
    assert mask_gqa.head[1][3].item() == 1.0


def test_r5_uniform_importance_exact_per_layer_counts() -> None:
    # Verify on tiny LFM2
    model = make_tiny_lfm2(seed=4)
    spec = LFM2ArchSpec.from_model(model)
    torch.manual_seed(11)
    imp = GateValues(
        op=torch.rand(spec.num_layers),
        mlp=torch.rand(spec.num_layers),
        head={ls.layer_idx: torch.rand(ls.num_heads) for ls in spec.layers if ls.is_attention},
        conv={ls.layer_idx: torch.rand(ls.conv_channels) for ls in spec.layers if not ls.is_attention},
        neuron={ls.layer_idx: torch.rand(ls.intermediate_size) for ls in spec.layers},
    )

    mask_50 = build_uniform_importance_mask(spec, imp, target_kept_fraction=0.5)
    for ls in spec.layers:
        l = ls.layer_idx
        assert int(mask_50.neuron[l].sum().item()) == ls.intermediate_size // 2
        if ls.is_attention:
            q_alive = mask_50.head[l] > 0.5
            assert int(q_alive.sum().item()) == ls.num_heads // 2
            # Must be complete KV groups
            per_group = q_alive.view(ls.num_kv_heads, ls.group_size).sum(dim=-1)
            assert int((per_group == ls.group_size).sum().item()) == ls.num_kv_heads // 2
            assert int((per_group == 0).sum().item()) == ls.num_kv_heads // 2
        else:
            assert int(mask_50.conv[l].sum().item()) == ls.conv_channels // 2

    # Verify exact 350M spec counts at 50% (512 conv, 8 heads / 4 KV groups, 2304 neurons)
    with torch.device("meta"):
        model_350m = Lfm2ForCausalLM(make_lfm2_350m_config())
        spec_350m = LFM2ArchSpec.from_model(model_350m)
    imp_350m = GateValues(
        op=torch.rand(spec_350m.num_layers),
        mlp=torch.rand(spec_350m.num_layers),
        head={ls.layer_idx: torch.rand(ls.num_heads) for ls in spec_350m.layers if ls.is_attention},
        conv={ls.layer_idx: torch.rand(ls.conv_channels) for ls in spec_350m.layers if not ls.is_attention},
        neuron={ls.layer_idx: torch.rand(ls.intermediate_size) for ls in spec_350m.layers},
    )
    mask_350m = build_uniform_importance_mask(spec_350m, imp_350m, target_kept_fraction=0.5)
    for ls in spec_350m.layers:
        l = ls.layer_idx
        assert int(mask_350m.neuron[l].sum().item()) == 2304
        if ls.is_attention:
            q_alive = mask_350m.head[l] > 0.5
            assert int(q_alive.sum().item()) == 8
            per_group = q_alive.view(ls.num_kv_heads, ls.group_size).sum(dim=-1)
            assert int((per_group == 2).sum().item()) == 4
            assert int((per_group == 0).sum().item()) == 4
        else:
            assert int(mask_350m.conv[l].sum().item()) == 512

    # Also test 70% generalization on 350M spec
    mask_350m_70 = build_uniform_importance_mask(spec_350m, imp_350m, target_kept_fraction=0.7)
    assert 0.68 <= mask_350m_70.metadata["achieved_kept_fraction"] <= 0.72


def test_r6_block_influence_and_layer_drop() -> None:
    model = make_tiny_lfm2(seed=5)
    spec = LFM2ArchSpec.from_model(model)
    batches = make_synthetic_loader(seq_len=16, num_batches=3, batch_size=2)

    bi = compute_block_influence(model, batches, num_tokens=48, device="cpu")
    assert len(bi) == spec.num_layers
    assert all(math.isfinite(x) and -0.01 <= x <= 2.01 for x in bi)
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0

    # Controlled BI scores: layers 2, 0, 5 have the lowest BI
    fixed_bi = [0.2, 0.9, 0.1, 0.8, 0.7, 0.3]
    total = total_prunable_params(spec)

    mask_leq = build_layer_drop_mask(spec, fixed_bi, target_kept_fraction=0.5, mode="leq")
    kept_leq = count_exact_int(mask_leq, spec)
    assert kept_leq <= int(math.floor(0.5 * total))
    assert mask_leq.metadata["achieved_params"] == kept_leq
    assert mask_leq.metadata["dropped_layers"][:2] == [2, 0]
    # Dropped layers have both op=0 and mlp=0; kept layers have op=1 and mlp=1
    for l in range(spec.num_layers):
        if l in mask_leq.metadata["dropped_layers"]:
            assert mask_leq.op[l].item() == 0.0 and mask_leq.mlp[l].item() == 0.0
        else:
            assert mask_leq.op[l].item() == 1.0 and mask_leq.mlp[l].item() == 1.0

    mask_closest = build_layer_drop_mask(spec, fixed_bi, target_kept_fraction=0.5, mode="closest")
    assert mask_closest.metadata["achieved_params"] == count_exact_int(mask_closest, spec)


def test_r7_learned_shape_importance_matches_r2_per_layer_counts_and_params() -> None:
    model = make_tiny_lfm2(seed=6)
    spec = LFM2ArchSpec.from_model(model)

    # Create a nonuniform R2-like mask with ragged GQA (mixed full + singleton KV groups)
    # and a dropped operator / dropped MLP
    r2_mask = GateValues.zeros(spec)
    r2_mask.op = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    r2_mask.mlp = torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    # Attention layer 1: 5 heads across 3 KV groups (2 full + 1 singleton)
    r2_mask.head[1] = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    # Attention layer 4: 3 heads across 2 KV groups (1 full + 1 singleton)
    r2_mask.head[4] = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    r2_mask.conv[0][:20] = 1.0
    r2_mask.conv[3][:45] = 1.0
    r2_mask.conv[5][:10] = 1.0
    for l, cnt in [(0, 30), (2, 60), (3, 15), (4, 80), (5, 42)]:
        r2_mask.neuron[l][:cnt] = 1.0
    r2_mask = r2_mask.canonicalize_hard_mask()

    torch.manual_seed(99)
    imp = GateValues(
        op=torch.rand(spec.num_layers),
        mlp=torch.rand(spec.num_layers),
        head={ls.layer_idx: torch.rand(ls.num_heads) for ls in spec.layers if ls.is_attention},
        conv={ls.layer_idx: torch.rand(ls.conv_channels) for ls in spec.layers if not ls.is_attention},
        neuron={ls.layer_idx: torch.rand(ls.intermediate_size) for ls in spec.layers},
    )

    r7_mask = build_learned_shape_importance_mask(spec, r2_mask=r2_mask, importance=imp)

    # Exact total param match
    assert count_exact_int(r7_mask, spec) == count_exact_int(r2_mask, spec)

    # Exact per-layer survival counts match
    assert torch.equal(r7_mask.op, r2_mask.op)
    assert torch.equal(r7_mask.mlp, r2_mask.mlp)
    for ls in spec.layers:
        l = ls.layer_idx
        assert int(r7_mask.neuron[l].sum().item()) == int(r2_mask.neuron[l].sum().item())
        if ls.is_attention:
            r2_q = r2_mask.head[l] > 0.5
            r7_q = r7_mask.head[l] > 0.5
            assert int(r7_q.sum().item()) == int(r2_q.sum().item())
            r2_kv = int(r2_q.view(ls.num_kv_heads, ls.group_size).any(dim=-1).sum().item())
            r7_kv = int(r7_q.view(ls.num_kv_heads, ls.group_size).any(dim=-1).sum().item())
            assert r7_kv == r2_kv
        else:
            assert int(r7_mask.conv[l].sum().item()) == int(r2_mask.conv[l].sum().item())
            # Verify top-importance channels were actually chosen
            k = int(r7_mask.conv[l].sum().item())
            if k > 0:
                chosen = set(torch.where(r7_mask.conv[l] > 0.5)[0].tolist())
                expected = set(torch.topk(imp.conv[l], k).indices.tolist())
                assert chosen == expected


# ---------------------------------------------------------------------------
# 4. Two-stage cosine LR schedule
# ---------------------------------------------------------------------------


def test_two_stage_cosine_lr_restart_at_gate_steps() -> None:
    base_lr = 1e-4
    min_ratio = 0.1
    gate_steps = 100
    total_steps = 200

    # Without warmup: instant peak at 0 and restart peak at gate_steps
    assert two_stage_cosine_lr(0, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=0) == pytest.approx(base_lr)
    lr_end_stage1 = two_stage_cosine_lr(
        gate_steps - 1, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=0
    )
    assert lr_end_stage1 < base_lr * 0.15
    lr_restart = two_stage_cosine_lr(
        gate_steps, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=0
    )
    assert lr_restart == pytest.approx(base_lr)
    assert lr_restart > lr_end_stage1 * 5.0
    lr_end_stage2 = two_stage_cosine_lr(
        total_steps - 1, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=0
    )
    assert lr_end_stage2 < base_lr * 0.15

    # With warmup: ramps up in stage 1, decays, restarts & ramps up at gate_steps
    w = 10
    assert two_stage_cosine_lr(0, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=w) == pytest.approx(base_lr / w)
    assert two_stage_cosine_lr(w - 1, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=w) == pytest.approx(base_lr)
    lr_before = two_stage_cosine_lr(gate_steps - 1, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=w)
    lr_after_warmup = two_stage_cosine_lr(
        gate_steps + w - 1, gate_steps, total_steps, base_lr, min_ratio, warmup_steps=w
    )
    assert lr_before < base_lr * 0.15
    assert lr_after_warmup == pytest.approx(base_lr)


# ---------------------------------------------------------------------------
# 5. End-to-end smoke test: gate stage -> mask fold -> recovery stage
# ---------------------------------------------------------------------------


def test_end_to_end_gate_and_recovery_smoke(tmp_path: Path) -> None:
    student = make_tiny_lfm2(seed=10)
    teacher = copy.deepcopy(student)
    spec = LFM2ArchSpec.from_model(student)

    # Save initial weight snapshot to verify updates
    init_w = student.model.layers[0].feed_forward.w1.weight.detach().clone()

    # Build a small deterministic binary dataset
    bin_path = tmp_path / "train.bin"
    rng = np.random.default_rng(0)
    write_token_bin(bin_path, rng.integers(0, 128, size=2048, dtype=np.uint32))
    ds = TokenizedBinDataset(bin_path, seq_len=16)
    dl = DataLoader(ds, batch_size=2, shuffle=False)

    run_dir = tmp_path / "r2_run"
    gate_cfg = TrainConfig(
        model_lr=1e-3,
        gate_lr=1e-1,
        lag_lr=1e-1,
        warmup_steps=1,
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        gate_steps=3,
        recovery_steps=3,
        ce_weight=1.0,
        kl_weight=1.0,
        loss_chunk_size=16,
        target_kept_fraction=0.5,
        target_warmup_frac=0.4,
        log_interval=1,
        save_dir=run_dir,
        seed=42,
    )

    gate_res = run_gate_stage(student, teacher, dl, gate_cfg, device="cpu")

    # Verify JSONL gate logs contain shadow_price and all required keys
    assert gate_res.log_path.is_file()
    gate_lines = [json.loads(line) for line in gate_res.log_path.read_text().splitlines()]
    assert len(gate_lines) == 3
    for rec in gate_lines:
        for key in (
            "step",
            "tokens",
            "ce_loss",
            "kl_loss",
            "lag_loss",
            "expected_kept",
            "target_kept",
            "shadow_price",
            "lambda1",
            "lambda2",
            "tok_per_sec",
        ):
            assert key in rec
            assert math.isfinite(rec[key])

    # Verify mask file saved, loadable, and meets exact budget
    assert gate_res.mask_path.is_file()
    loaded_mask = GateValues.load(gate_res.mask_path)
    total = total_prunable_params(spec)
    assert count_exact_int(loaded_mask, spec) <= int(math.floor(0.5 * total))
    assert gate_res.checkpoint_dir.is_dir()

    # Weights updated during joint gate stage
    after_gate_w = student.model.layers[0].feed_forward.w1.weight.detach().clone()
    assert not torch.equal(after_gate_w, init_w)

    # Recovery stage (3 steps) under the loaded binary mask
    rec_cfg = TrainConfig(
        model_lr=1e-3,
        warmup_steps=1,
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        gate_steps=3,
        recovery_steps=3,
        lr_step_offset=3,
        lr_total_steps=6,
        ce_weight=1.0,
        kl_weight=1.0,
        loss_chunk_size=16,
        log_interval=1,
        save_dir=run_dir,
        seed=43,
    )
    rec_res = run_recovery_stage(student, teacher, dl, rec_cfg, device="cpu", mask=loaded_mask)

    assert rec_res.log_path.is_file()
    rec_lines = [json.loads(line) for line in rec_res.log_path.read_text().splitlines()]
    assert len(rec_lines) == 3
    assert [r["global_step"] for r in rec_lines] == [3, 4, 5]
    assert rec_res.checkpoint_dir.is_dir()

    # Weights updated cleanly during recovery stage and hooks are detached
    after_rec_w = student.model.layers[0].feed_forward.w1.weight.detach().clone()
    assert not torch.equal(after_rec_w, after_gate_w)
    assert torch.isfinite(after_rec_w).all()
    for layer in student.model.layers:
        assert len(layer.feed_forward._forward_hooks) == 0


def test_r3_gates_only_freezes_non_folded_weights(tmp_path: Path) -> None:
    student = make_tiny_lfm2(seed=20)
    teacher = copy.deepcopy(student)
    # w1 is NOT modified by fold_gates_into_model (only w2 and out_proj are folded),
    # so w1 must be bit-for-bit identical after R3 gates-only stage!
    init_w1 = student.model.layers[0].feed_forward.w1.weight.detach().clone()

    batches = make_synthetic_loader(seq_len=16, num_batches=4, batch_size=2)
    cfg = TrainConfig(
        gate_lr=1e-1,
        lag_lr=1e-1,
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        gate_steps=2,
        recovery_steps=2,
        loss_chunk_size=16,
        freeze_model_weights=True,
        log_interval=1,
        save_dir=tmp_path / "r3_run",
    )
    res = run_gate_stage(student, teacher, batches, cfg, device="cpu")
    assert torch.equal(student.model.layers[0].feed_forward.w1.weight.detach(), init_w1)
    assert all(p.requires_grad for p in student.parameters())
    assert res.binary_mask.metadata["method"] == "R3_gates_only"


def test_training_requires_fp32_weights(tmp_path: Path) -> None:
    batches = make_synthetic_loader(seq_len=16, num_batches=2, batch_size=2)
    cfg = TrainConfig(
        warmup_steps=1,
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        gate_steps=1,
        recovery_steps=1,
        loss_chunk_size=16,
        bf16=True,
        save_dir=tmp_path / "fp32_run",
    )

    # bf16 weights are rejected before any training step
    bf16_student = make_tiny_lfm2(seed=30).to(torch.bfloat16)
    with pytest.raises(ValueError, match="must be fp32"):
        run_gate_stage(bf16_student, None, batches, cfg, device="cpu")
    with pytest.raises(ValueError, match="must be fp32"):
        run_recovery_stage(bf16_student, None, batches, cfg, device="cpu")

    # An fp32 student with a bf16 teacher trains under bf16 autocast, as in scripts/train.py
    student = make_tiny_lfm2(seed=30)
    student.config._attn_implementation = "sdpa"
    teacher = copy.deepcopy(student).to(torch.bfloat16)
    gate_res = run_gate_stage(student, teacher, batches, cfg, device="cpu")
    rec_res = run_recovery_stage(student, teacher, batches, cfg, device="cpu", mask=gate_res.binary_mask)
    assert all(p.dtype == torch.float32 for p in student.parameters())
    assert all(math.isfinite(r["total_loss"]) for r in [*gate_res.metrics, *rec_res.metrics])

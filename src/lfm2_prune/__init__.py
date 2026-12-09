"""Learned hard-concrete structured pruning for LFM2."""

from .accounting import (
    ParamCountBreakdown,
    count_exact_int,
    count_layer_attn_params,
    count_layer_conv_params,
    count_layer_mlp_params,
    count_params,
    count_params_breakdown,
    total_prunable_params,
)
from .baselines import (
    build_global_importance_mask,
    build_layer_drop_mask,
    build_learned_shape_importance_mask,
    build_uniform_importance_mask,
    compute_block_influence,
    compute_gate_importance,
    forward_hidden_states,
)
from .config import LFM25_350M_MODEL_ID, LFM2ArchSpec, LayerSpec, make_lfm2_350m_config
from .data import TokenizedBinDataset, write_token_bin
from .eval_utils import (
    CORE_LM_EVAL_TASKS,
    bootstrap_ci,
    evaluate_perplexity,
    extract_lm_eval_bootstrap_stats,
    extract_scores_from_lm_eval_output,
    paired_bootstrap_diff_ci,
    paired_macro_bootstrap_diff_ci,
    summarize_mask_survival,
)
from .gates import HardConcreteConfig, HardConcreteGate, LFM2GateModule, LagrangianSizeController
from .losses import CeKlLossOutput, chunked_ce_kl_loss, dense_ce_kl_loss
from .masks import GateValues
from .physical_prune import (
    DroppedLfm2DecoderLayer,
    PrunedLfm2Attention,
    PrunedLfm2DecoderLayer,
    count_model_prunable_params,
    count_model_unique_params,
    physically_prune_model,
)
from .plotting import (
    plot_accuracy_vs_params,
    plot_gate_trajectory,
    plot_survival_heatmap,
    prepare_accuracy_vs_params_data,
    prepare_gate_trajectory_data,
    prepare_survival_heatmap_data,
)
from .train import (
    GateStageResult,
    RecoveryStageResult,
    TrainConfig,
    run_gate_stage,
    run_recovery_stage,
    two_stage_cosine_lr,
)
from .wrapper import GatedLfm2Wrapper, fold_gates_into_model

__all__ = [
    # Track A: config, masks, accounting, gates, wrapper, physical pruning
    "LFM25_350M_MODEL_ID",
    "LFM2ArchSpec",
    "LayerSpec",
    "make_lfm2_350m_config",
    "GateValues",
    "ParamCountBreakdown",
    "count_exact_int",
    "count_layer_attn_params",
    "count_layer_conv_params",
    "count_layer_mlp_params",
    "count_params",
    "count_params_breakdown",
    "total_prunable_params",
    "HardConcreteConfig",
    "HardConcreteGate",
    "LFM2GateModule",
    "LagrangianSizeController",
    "GatedLfm2Wrapper",
    "fold_gates_into_model",
    "DroppedLfm2DecoderLayer",
    "PrunedLfm2Attention",
    "PrunedLfm2DecoderLayer",
    "physically_prune_model",
    "count_model_unique_params",
    "count_model_prunable_params",
    # Track B: losses, data, baselines, training
    "CeKlLossOutput",
    "chunked_ce_kl_loss",
    "dense_ce_kl_loss",
    "TokenizedBinDataset",
    "write_token_bin",
    "forward_hidden_states",
    "compute_gate_importance",
    "build_global_importance_mask",
    "build_uniform_importance_mask",
    "compute_block_influence",
    "build_layer_drop_mask",
    "build_learned_shape_importance_mask",
    "TrainConfig",
    "GateStageResult",
    "RecoveryStageResult",
    "two_stage_cosine_lr",
    "run_gate_stage",
    "run_recovery_stage",
    # Track C: evals, bootstrap CIs, plotting
    "CORE_LM_EVAL_TASKS",
    "summarize_mask_survival",
    "evaluate_perplexity",
    "bootstrap_ci",
    "paired_bootstrap_diff_ci",
    "extract_lm_eval_bootstrap_stats",
    "paired_macro_bootstrap_diff_ci",
    "extract_scores_from_lm_eval_output",
    "prepare_survival_heatmap_data",
    "plot_survival_heatmap",
    "prepare_accuracy_vs_params_data",
    "plot_accuracy_vs_params",
    "prepare_gate_trajectory_data",
    "plot_gate_trajectory",
]

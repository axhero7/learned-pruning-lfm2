"""Architecture specifications and constants for LFM2 pruning."""

from __future__ import annotations

from dataclasses import dataclass

from transformers import Lfm2Config, Lfm2ForCausalLM


LFM25_350M_MODEL_ID = "LiquidAI/LFM2.5-350M-Base"


def make_lfm2_350m_config() -> Lfm2Config:
    """Return an Lfm2Config matching LiquidAI/LFM2.5-350M-Base (354,483,968 params)."""
    return Lfm2Config(
        vocab_size=65536,
        hidden_size=1024,
        intermediate_size=4608,
        block_auto_adjust_ff_dim=False,
        num_hidden_layers=16,
        num_attention_heads=16,
        num_key_value_heads=8,
        full_attn_idxs=[2, 5, 8, 10, 12, 14],
        conv_L_cache=3,
        conv_bias=False,
        tie_word_embeddings=True,
    )


@dataclass(frozen=True)
class LayerSpec:
    """Prunable structure of a single LFM2 decoder layer."""

    layer_idx: int
    is_attention: bool
    hidden_size: int
    intermediate_size: int
    # Attention-only fields
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    # Conv-only fields
    conv_channels: int = 0
    conv_kernel_size: int = 0
    conv_bias: bool = False

    @property
    def group_size(self) -> int:
        if not self.is_attention:
            return 0
        return self.num_heads // self.num_kv_heads


@dataclass(frozen=True)
class LFM2ArchSpec:
    """Full prunable architecture specification extracted from an Lfm2ForCausalLM."""

    hidden_size: int
    vocab_size: int
    tie_word_embeddings: bool
    layers: tuple[LayerSpec, ...]

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def attn_layer_indices(self) -> tuple[int, ...]:
        return tuple(ls.layer_idx for ls in self.layers if ls.is_attention)

    @property
    def conv_layer_indices(self) -> tuple[int, ...]:
        return tuple(ls.layer_idx for ls in self.layers if not ls.is_attention)

    @classmethod
    def from_model(cls, model: Lfm2ForCausalLM) -> LFM2ArchSpec:
        """Inspect an instantiated Lfm2ForCausalLM (works even on meta device)."""
        cfg = model.config
        h = cfg.hidden_size
        layer_specs: list[LayerSpec] = []

        for idx, layer in enumerate(model.model.layers):
            intermediate_size = layer.feed_forward.w1.out_features
            if layer.is_attention_layer:
                attn = layer.self_attn
                head_dim = attn.head_dim
                num_heads = attn.q_proj.out_features // head_dim
                num_kv_heads = attn.k_proj.out_features // head_dim
                if num_heads % num_kv_heads != 0:
                    raise ValueError(
                        f"Layer {idx}: num_heads ({num_heads}) not divisible by num_kv_heads ({num_kv_heads})"
                    )
                layer_specs.append(
                    LayerSpec(
                        layer_idx=idx,
                        is_attention=True,
                        hidden_size=h,
                        intermediate_size=intermediate_size,
                        num_heads=num_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                    )
                )
            else:
                conv = layer.conv
                conv_channels = conv.conv.out_channels
                conv_kernel_size = conv.conv.kernel_size[0]
                conv_bias = conv.conv.bias is not None
                if conv_bias:
                    raise NotImplementedError("LFM2 pruning currently assumes conv_bias=False.")
                layer_specs.append(
                    LayerSpec(
                        layer_idx=idx,
                        is_attention=False,
                        hidden_size=h,
                        intermediate_size=intermediate_size,
                        conv_channels=conv_channels,
                        conv_kernel_size=conv_kernel_size,
                        conv_bias=conv_bias,
                    )
                )

        return cls(
            hidden_size=h,
            vocab_size=cfg.vocab_size,
            tie_word_embeddings=bool(cfg.tie_word_embeddings),
            layers=tuple(layer_specs),
        )

    @property
    def non_prunable_params(self) -> int:
        """Exact parameter count outside the prunable decoder layers."""
        embed = self.vocab_size * self.hidden_size
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size
        embedding_norm = self.hidden_size
        return embed + lm_head + embedding_norm

    @property
    def total_gates(self) -> int:
        """Total number of hard-concrete gates."""
        total = 0
        for ls in self.layers:
            total += 2  # op + mlp
            total += ls.intermediate_size
            if ls.is_attention:
                total += ls.num_heads
            else:
                total += ls.conv_channels
        return total

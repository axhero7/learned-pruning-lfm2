"""Mask / gate value containers and serialization shared by Tracks A, B, and C."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .config import LFM2ArchSpec


@dataclass
class GateValues:
    """Container for one complete set of LFM2 gate values (soft probabilities,
    sampled hard-concrete z, or fixed 0/1 masks).

    Keys in dicts are layer indices (int).
    - op:      Tensor of shape (num_layers,) — operator gate per layer
    - mlp:     Tensor of shape (num_layers,) — MLP gate per layer
    - head:    dict[layer_idx, Tensor(num_heads,)] — query head gates (attention layers)
    - conv:    dict[layer_idx, Tensor(conv_channels,)] — conv channel gates (conv layers)
    - neuron:  dict[layer_idx, Tensor(intermediate_size,)] — MLP neuron gates (all layers)

    Optional log(1 - p) tensors (same shapes) for exact, clamp-free probability
    calculations when derived directly from gate logits.
    """

    op: torch.Tensor
    mlp: torch.Tensor
    head: dict[int, torch.Tensor]
    conv: dict[int, torch.Tensor]
    neuron: dict[int, torch.Tensor]
    log_1m_head: dict[int, torch.Tensor] | None = None
    log_1m_conv: dict[int, torch.Tensor] | None = None
    log_1m_neuron: dict[int, torch.Tensor] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ones(
        cls,
        spec: LFM2ArchSpec,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        requires_grad: bool = False,
    ) -> GateValues:
        """Create an all-ones mask (unpruned model)."""
        kw = {"device": device, "dtype": dtype, "requires_grad": requires_grad}
        return cls(
            op=torch.ones(spec.num_layers, **kw),
            mlp=torch.ones(spec.num_layers, **kw),
            head={ls.layer_idx: torch.ones(ls.num_heads, **kw) for ls in spec.layers if ls.is_attention},
            conv={ls.layer_idx: torch.ones(ls.conv_channels, **kw) for ls in spec.layers if not ls.is_attention},
            neuron={ls.layer_idx: torch.ones(ls.intermediate_size, **kw) for ls in spec.layers},
        )

    @classmethod
    def zeros(
        cls,
        spec: LFM2ArchSpec,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> GateValues:
        """Create an all-zeros mask (every decoder layer dropped)."""
        kw = {"device": device, "dtype": dtype}
        return cls(
            op=torch.zeros(spec.num_layers, **kw),
            mlp=torch.zeros(spec.num_layers, **kw),
            head={ls.layer_idx: torch.zeros(ls.num_heads, **kw) for ls in spec.layers if ls.is_attention},
            conv={ls.layer_idx: torch.zeros(ls.conv_channels, **kw) for ls in spec.layers if not ls.is_attention},
            neuron={ls.layer_idx: torch.zeros(ls.intermediate_size, **kw) for ls in spec.layers},
        )

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> GateValues:
        """Move tensors to device/dtype."""
        def _mv(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, dtype=dtype)

        return GateValues(
            op=_mv(self.op),
            mlp=_mv(self.mlp),
            head={k: _mv(v) for k, v in self.head.items()},
            conv={k: _mv(v) for k, v in self.conv.items()},
            neuron={k: _mv(v) for k, v in self.neuron.items()},
            log_1m_head={k: _mv(v) for k, v in self.log_1m_head.items()} if self.log_1m_head is not None else None,
            log_1m_conv={k: _mv(v) for k, v in self.log_1m_conv.items()} if self.log_1m_conv is not None else None,
            log_1m_neuron=(
                {k: _mv(v) for k, v in self.log_1m_neuron.items()} if self.log_1m_neuron is not None else None
            ),
            metadata=dict(self.metadata),
        )

    def detach(self) -> GateValues:
        return GateValues(
            op=self.op.detach(),
            mlp=self.mlp.detach(),
            head={k: v.detach() for k, v in self.head.items()},
            conv={k: v.detach() for k, v in self.conv.items()},
            neuron={k: v.detach() for k, v in self.neuron.items()},
            log_1m_head={k: v.detach() for k, v in self.log_1m_head.items()} if self.log_1m_head is not None else None,
            log_1m_conv={k: v.detach() for k, v in self.log_1m_conv.items()} if self.log_1m_conv is not None else None,
            log_1m_neuron=(
                {k: v.detach() for k, v in self.log_1m_neuron.items()} if self.log_1m_neuron is not None else None
            ),
            metadata=dict(self.metadata),
        )

    def clone(self) -> GateValues:
        return GateValues(
            op=self.op.clone(),
            mlp=self.mlp.clone(),
            head={k: v.clone() for k, v in self.head.items()},
            conv={k: v.clone() for k, v in self.conv.items()},
            neuron={k: v.clone() for k, v in self.neuron.items()},
            log_1m_head={k: v.clone() for k, v in self.log_1m_head.items()} if self.log_1m_head is not None else None,
            log_1m_conv={k: v.clone() for k, v in self.log_1m_conv.items()} if self.log_1m_conv is not None else None,
            log_1m_neuron=(
                {k: v.clone() for k, v in self.log_1m_neuron.items()} if self.log_1m_neuron is not None else None
            ),
            metadata=dict(self.metadata),
        )

    def binarize(self, threshold: float = 0.0) -> GateValues:
        """Convert values to hard 0.0/1.0 mask via `(x > threshold).float()`."""
        return GateValues(
            op=(self.op > threshold).to(torch.float32),
            mlp=(self.mlp > threshold).to(torch.float32),
            head={k: (v > threshold).to(torch.float32) for k, v in self.head.items()},
            conv={k: (v > threshold).to(torch.float32) for k, v in self.conv.items()},
            neuron={k: (v > threshold).to(torch.float32) for k, v in self.neuron.items()},
            metadata=dict(self.metadata),
        )

    def canonicalize_hard_mask(self) -> GateValues:
        """Normalize a 0/1 mask so parent/child zeros are mutually consistent.

        - If op[l] == 0, zero out all heads/conv channels in layer l.
        - If all heads/conv channels in layer l are 0, set op[l] = 0.
        - If mlp[l] == 0, zero out all neurons in layer l.
        - If all neurons in layer l are 0, set mlp[l] = 0.
        """
        op = self.op.clone().to(torch.float32)
        mlp = self.mlp.clone().to(torch.float32)
        head = {k: v.clone().to(torch.float32) for k, v in self.head.items()}
        conv = {k: v.clone().to(torch.float32) for k, v in self.conv.items()}
        neuron = {k: v.clone().to(torch.float32) for k, v in self.neuron.items()}

        for idx in range(op.numel()):
            if idx in head:
                if op[idx].item() == 0.0:
                    head[idx].zero_()
                elif head[idx].sum().item() == 0.0:
                    op[idx] = 0.0
            elif idx in conv:
                if op[idx].item() == 0.0:
                    conv[idx].zero_()
                elif conv[idx].sum().item() == 0.0:
                    op[idx] = 0.0

            if mlp[idx].item() == 0.0:
                neuron[idx].zero_()
            elif neuron[idx].sum().item() == 0.0:
                mlp[idx] = 0.0

        return GateValues(
            op=op,
            mlp=mlp,
            head=head,
            conv=conv,
            neuron=neuron,
            metadata=dict(self.metadata),
        )

    def all_tensors(self) -> list[torch.Tensor]:
        """Return a flat list of all gate tensors (useful for grad inspection)."""
        out = [self.op, self.mlp]
        out.extend(self.head[k] for k in sorted(self.head))
        out.extend(self.conv[k] for k in sorted(self.conv))
        out.extend(self.neuron[k] for k in sorted(self.neuron))
        return out

    def save(self, path: str | Path) -> None:
        """Save mask tensors and metadata to a `.pt` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "lfm2_prune_mask_v1",
            "op": self.op.detach().cpu(),
            "mlp": self.mlp.detach().cpu(),
            "head": {int(k): v.detach().cpu() for k, v in self.head.items()},
            "conv": {int(k): v.detach().cpu() for k, v in self.conv.items()},
            "neuron": {int(k): v.detach().cpu() for k, v in self.neuron.items()},
            "metadata": self.metadata,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> GateValues:
        """Load a saved mask `.pt` file."""
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        return cls(
            op=payload["op"],
            mlp=payload["mlp"],
            head={int(k): v for k, v in payload["head"].items()},
            conv={int(k): v for k, v in payload["conv"].items()},
            neuron={int(k): v for k, v in payload["neuron"].items()},
            metadata=payload.get("metadata", {}),
        )

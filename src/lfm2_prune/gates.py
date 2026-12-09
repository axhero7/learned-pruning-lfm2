"""Hard-concrete gates and CoFi-style Lagrangian size controller for LFM2."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .accounting import ParamCountBreakdown, count_exact_int, count_params, count_params_breakdown, total_prunable_params
from .config import LFM2ArchSpec
from .masks import GateValues


@dataclass(frozen=True)
class HardConcreteConfig:
    """Hyperparameters for stretched hard-concrete gates (Louizos et al. 2018 / CoFi)."""

    gamma: float = -0.1
    zeta: float = 1.1
    beta: float = 2.0 / 3.0
    init_prob_on: float = 0.99
    eps: float = 1e-6

    @property
    def prob_offset(self) -> float:
        """Exact offset c = -beta * log(-gamma / zeta) so P(z > 0) = sigmoid(log_alpha + c)."""
        return -self.beta * math.log(-self.gamma / self.zeta)

    @property
    def init_log_alpha(self) -> float:
        """Initial log_alpha so P(z > 0) == init_prob_on."""
        logit_p = math.log(self.init_prob_on / (1.0 - self.init_prob_on))
        return logit_p - self.prob_offset


class HardConcreteGate(nn.Module):
    """Vector of independent hard-concrete gates kept strictly in fp32."""

    def __init__(self, size: int, cfg: HardConcreteConfig | None = None) -> None:
        super().__init__()
        self.size = size
        self.cfg = cfg or HardConcreteConfig()
        self.log_alpha = nn.Parameter(
            torch.full((size,), self.cfg.init_log_alpha, dtype=torch.float32)
        )

    def prob_on(self) -> torch.Tensor:
        """Exact P(z > 0) = sigmoid(log_alpha + prob_offset) in fp32."""
        return torch.sigmoid(self.log_alpha.float() + self.cfg.prob_offset)

    def log_prob_off(self) -> torch.Tensor:
        """Exact log P(z == 0) = logsigmoid(-(log_alpha + prob_offset)) in fp32."""
        return F.logsigmoid(-(self.log_alpha.float() + self.cfg.prob_offset))

    def deterministic_gate(self) -> torch.Tensor:
        """Deterministic eval hard-concrete value clamp(sigmoid(log_alpha) * (zeta - gamma) + gamma, 0, 1)."""
        s = torch.sigmoid(self.log_alpha.float())
        s_bar = s * (self.cfg.zeta - self.cfg.gamma) + self.cfg.gamma
        return s_bar.clamp(0.0, 1.0)

    def sample(self) -> torch.Tensor:
        """Draw one reparameterized hard-concrete sample per gate in fp32."""
        la = self.log_alpha.float()
        u = torch.empty_like(la).uniform_(self.cfg.eps, 1.0 - self.cfg.eps)
        logit_u = torch.log(u) - torch.log1p(-u)
        s = torch.sigmoid((logit_u + la) / self.cfg.beta)
        s_bar = s * (self.cfg.zeta - self.cfg.gamma) + self.cfg.gamma
        return s_bar.clamp(0.0, 1.0)

    def forward(self, deterministic: bool | None = None) -> torch.Tensor:
        use_det = (not self.training) if deterministic is None else deterministic
        if use_det:
            return self.deterministic_gate()
        return self.sample()


class LFM2GateModule(nn.Module):
    """Complete collection of LFM2 hard-concrete gates across all 5 unit types.

    Always keeps gate parameters (`log_alpha`) and parameter counts in fp32.
    """

    def __init__(
        self,
        spec: LFM2ArchSpec,
        cfg: HardConcreteConfig | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.cfg = cfg or HardConcreteConfig()
        self.total_prunable = total_prunable_params(spec)

        self.op_gates = HardConcreteGate(spec.num_layers, self.cfg)
        self.mlp_gates = HardConcreteGate(spec.num_layers, self.cfg)

        self.head_gates = nn.ModuleDict()
        self.conv_gates = nn.ModuleDict()
        self.neuron_gates = nn.ModuleDict()

        for ls in spec.layers:
            key = str(ls.layer_idx)
            if ls.is_attention:
                self.head_gates[key] = HardConcreteGate(ls.num_heads, self.cfg)
            else:
                self.conv_gates[key] = HardConcreteGate(ls.conv_channels, self.cfg)
            self.neuron_gates[key] = HardConcreteGate(ls.intermediate_size, self.cfg)

    def _apply(self, fn):
        """Ensure gate parameters remain fp32 even if parent model is cast to bf16/fp16."""
        super()._apply(fn)
        for p in self.parameters():
            if p.dtype != torch.float32:
                p.data = p.data.float()
        return self

    def sample_gates(self, deterministic: bool | None = None) -> GateValues:
        """Sample (or deterministically evaluate) all gates once."""
        return GateValues(
            op=self.op_gates(deterministic=deterministic),
            mlp=self.mlp_gates(deterministic=deterministic),
            head={int(k): g(deterministic=deterministic) for k, g in self.head_gates.items()},
            conv={int(k): g(deterministic=deterministic) for k, g in self.conv_gates.items()},
            neuron={int(k): g(deterministic=deterministic) for k, g in self.neuron_gates.items()},
        )

    def probs_on(self) -> GateValues:
        """Exact P(z > 0) for every gate, along with exact log(1 - P(z > 0))."""
        return GateValues(
            op=self.op_gates.prob_on(),
            mlp=self.mlp_gates.prob_on(),
            head={int(k): g.prob_on() for k, g in self.head_gates.items()},
            conv={int(k): g.prob_on() for k, g in self.conv_gates.items()},
            neuron={int(k): g.prob_on() for k, g in self.neuron_gates.items()},
            log_1m_head={int(k): g.log_prob_off() for k, g in self.head_gates.items()},
            log_1m_conv={int(k): g.log_prob_off() for k, g in self.conv_gates.items()},
            log_1m_neuron={int(k): g.log_prob_off() for k, g in self.neuron_gates.items()},
        )

    def expected_params_breakdown(self) -> ParamCountBreakdown:
        """Exact differentiable expected prunable parameter count breakdown in fp32."""
        return count_params_breakdown(self.probs_on(), self.spec)

    def expected_params(self) -> torch.Tensor:
        """Exact differentiable expected prunable parameter count in fp32."""
        return count_params(self.probs_on(), self.spec)

    def expected_kept_fraction(self) -> torch.Tensor:
        """Expected fraction of prunable parameters kept (in [0, 1]), returned in fp32."""
        return (self.expected_params() / float(self.total_prunable)).to(torch.float32)

    @torch.no_grad()
    def extract_final_mask(
        self,
        target_kept_fraction: float,
        prob_threshold: float = 0.5,
        include_fractional_values: bool = True,
    ) -> tuple[GateValues, GateValues]:
        """Extract final 0/1 mask and corresponding deterministic fractional gate values.

        Procedure (per PLAN.md):
        1. Keep all units with P(on) >= `prob_threshold` (default 0.5).
        2. Canonicalize hierarchy (dead parent zeroes children; all-dead children zero parent).
        3. If exact prunable param count exceeds `floor(target_kept_fraction * total_prunable)`,
           trim the lowest-probability currently-alive units until exact count <= target.
        4. Return `(binary_mask, fractional_gates)` where `fractional_gates` holds the
           deterministic eval gate value `z_det` for kept units and `0.0` for pruned units,
           ready to be folded into `w2` and `out_proj`.
        """
        probs = self.probs_on().detach()
        det = self.sample_gates(deterministic=True).detach()
        target_params = int(math.floor(target_kept_fraction * self.total_prunable))

        # Step 1 & 2: threshold at P(on) >= prob_threshold and canonicalize
        binary = GateValues(
            op=(probs.op >= prob_threshold).to(torch.float32),
            mlp=(probs.mlp >= prob_threshold).to(torch.float32),
            head={k: (v >= prob_threshold).to(torch.float32) for k, v in probs.head.items()},
            conv={k: (v >= prob_threshold).to(torch.float32) for k, v in probs.conv.items()},
            neuron={k: (v >= prob_threshold).to(torch.float32) for k, v in probs.neuron.items()},
        ).canonicalize_hard_mask()

        # Move to CPU for fast O(1) incremental trimming
        op_cpu = binary.op.cpu().bool().tolist()
        mlp_cpu = binary.mlp.cpu().bool().tolist()
        head_cpu = {k: v.cpu().bool().tolist() for k, v in binary.head.items()}
        conv_cpu = {k: v.cpu().bool().tolist() for k, v in binary.conv.items()}
        neuron_cpu = {k: v.cpu().bool().tolist() for k, v in binary.neuron.items()}

        probs_op_cpu = probs.op.cpu().tolist()
        probs_mlp_cpu = probs.mlp.cpu().tolist()
        probs_head_cpu = {k: v.cpu().tolist() for k, v in probs.head.items()}
        probs_conv_cpu = {k: v.cpu().tolist() for k, v in probs.conv.items()}
        probs_neuron_cpu = {k: v.cpu().tolist() for k, v in probs.neuron.items()}

        # Track alive counts per layer for O(1) exact param updates
        alive_neurons = [sum(neuron_cpu[ls.layer_idx]) for ls in self.spec.layers]
        alive_conv = {
            ls.layer_idx: sum(conv_cpu[ls.layer_idx])
            for ls in self.spec.layers
            if not ls.is_attention
        }
        alive_heads = {
            ls.layer_idx: sum(head_cpu[ls.layer_idx])
            for ls in self.spec.layers
            if ls.is_attention
        }
        alive_kv_groups = {
            ls.layer_idx: [
                sum(head_cpu[ls.layer_idx][m * ls.group_size : (m + 1) * ls.group_size])
                for m in range(ls.num_kv_heads)
            ]
            for ls in self.spec.layers
            if ls.is_attention
        }

        running = count_exact_int(binary, self.spec)

        if running > target_params:
            # Build list of all currently-alive candidates: (prob, kind, layer_idx, unit_idx)
            candidates: list[tuple[float, str, int, int]] = []
            for ls in self.spec.layers:
                l = ls.layer_idx
                if op_cpu[l]:
                    candidates.append((probs_op_cpu[l], "op", l, -1))
                    if ls.is_attention:
                        for j, alive in enumerate(head_cpu[l]):
                            if alive:
                                candidates.append((probs_head_cpu[l][j], "head", l, j))
                    else:
                        for k, alive in enumerate(conv_cpu[l]):
                            if alive:
                                candidates.append((probs_conv_cpu[l][k], "conv", l, k))
                if mlp_cpu[l]:
                    candidates.append((probs_mlp_cpu[l], "mlp", l, -1))
                    for i, alive in enumerate(neuron_cpu[l]):
                        if alive:
                            candidates.append((probs_neuron_cpu[l][i], "neuron", l, i))

            # Sort ascending by P(on) — trim lowest probability first
            candidates.sort(key=lambda item: item[0])

            for _, kind, l, u in candidates:
                if running <= target_params:
                    break
                ls = self.spec.layers[l]
                h = ls.hidden_size

                if kind == "neuron":
                    if not mlp_cpu[l] or not neuron_cpu[l][u]:
                        continue
                    neuron_cpu[l][u] = False
                    running -= 3 * h
                    alive_neurons[l] -= 1
                    if alive_neurons[l] == 0:
                        running -= h
                        mlp_cpu[l] = False
                elif kind == "conv":
                    if not op_cpu[l] or not conv_cpu[l][u]:
                        continue
                    conv_cpu[l][u] = False
                    running -= 4 * h + ls.conv_kernel_size
                    alive_conv[l] -= 1
                    if alive_conv[l] == 0:
                        running -= h
                        op_cpu[l] = False
                elif kind == "head":
                    if not op_cpu[l] or not head_cpu[l][u]:
                        continue
                    head_cpu[l][u] = False
                    running -= 2 * h * ls.head_dim
                    m = u // ls.group_size
                    alive_kv_groups[l][m] -= 1
                    if alive_kv_groups[l][m] == 0:
                        running -= 2 * h * ls.head_dim
                    alive_heads[l] -= 1
                    if alive_heads[l] == 0:
                        running -= h + 2 * ls.head_dim
                        op_cpu[l] = False
                elif kind == "mlp":
                    if not mlp_cpu[l]:
                        continue
                    n_r = alive_neurons[l]
                    if n_r > 0:
                        running -= 3 * h * n_r + h
                        neuron_cpu[l] = [False] * ls.intermediate_size
                        alive_neurons[l] = 0
                    mlp_cpu[l] = False
                elif kind == "op":
                    if not op_cpu[l]:
                        continue
                    if ls.is_attention:
                        n_q = alive_heads[l]
                        if n_q > 0:
                            n_kv = sum(1 for c in alive_kv_groups[l] if c > 0)
                            running -= 2 * h * ls.head_dim * (n_q + n_kv) + (h + 2 * ls.head_dim)
                            head_cpu[l] = [False] * ls.num_heads
                            alive_heads[l] = 0
                            alive_kv_groups[l] = [0] * ls.num_kv_heads
                    else:
                        n_c = alive_conv[l]
                        if n_c > 0:
                            running -= (4 * h + ls.conv_kernel_size) * n_c + h
                            conv_cpu[l] = [False] * ls.conv_channels
                            alive_conv[l] = 0
                    op_cpu[l] = False

        device = probs.op.device
        final_binary = GateValues(
            op=torch.tensor(op_cpu, dtype=torch.float32, device=device),
            mlp=torch.tensor(mlp_cpu, dtype=torch.float32, device=device),
            head={k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in head_cpu.items()},
            conv={k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in conv_cpu.items()},
            neuron={k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in neuron_cpu.items()},
            metadata={
                "target_kept_fraction": target_kept_fraction,
                "target_params": target_params,
                "achieved_params": running,
                "achieved_kept_fraction": running / float(self.total_prunable),
                "total_prunable_params": self.total_prunable,
            },
        )
        verified = count_exact_int(final_binary, self.spec)
        if verified != running:
            raise RuntimeError(f"Incremental param count mismatch: running={running} vs exact={verified}")

        if include_fractional_values:
            fractional = GateValues(
                op=det.op * final_binary.op,
                mlp=det.mlp * final_binary.mlp,
                head={k: det.head[k] * final_binary.head[k] for k in final_binary.head},
                conv={k: det.conv[k] * final_binary.conv[k] for k in final_binary.conv},
                neuron={k: det.neuron[k] * final_binary.neuron[k] for k in final_binary.neuron},
                metadata=dict(final_binary.metadata),
            )
        else:
            fractional = final_binary.clone()

        return final_binary, fractional


class LagrangianSizeController(nn.Module):
    """CoFi-style augmented Lagrangian size controller.

    Loss term:
        L_lag = lambda1 * (s - t) + lambda2 * (s - t)^2
    where:
        s = expected kept parameter fraction in [0, 1]
        t = target kept parameter fraction (ramps 1.0 -> target_kept over warmup_frac)

    Train `lambda1` and `lambda2` by **gradient ascent** (e.g., `Adam(..., maximize=True)`
    or by negating their gradients before stepping a standard minimizer).
    """

    def __init__(self, init_lambda1: float = 0.0, init_lambda2: float = 0.0) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(torch.tensor(init_lambda1, dtype=torch.float32))
        self.lambda2 = nn.Parameter(torch.tensor(init_lambda2, dtype=torch.float32))

    def _apply(self, fn):
        super()._apply(fn)
        for p in self.parameters():
            if p.dtype != torch.float32:
                p.data = p.data.float()
        return self

    @staticmethod
    def target_kept_at_step(
        step: int,
        total_gate_steps: int,
        target_kept: float = 0.5,
        warmup_frac: float = 0.4,
        start_kept: float = 1.0,
    ) -> float:
        """Linear target schedule ramping from `start_kept` (1.0) to `target_kept` (0.5)
        over the first `warmup_frac` (40%) of gate steps, then flat at `target_kept`.
        """
        warmup_steps = max(1, int(round(total_gate_steps * warmup_frac)))
        progress = min(1.0, max(0.0, step / float(warmup_steps)))
        return start_kept + progress * (target_kept - start_kept)

    def forward(
        self,
        expected_kept_fraction: torch.Tensor,
        target_kept_fraction: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(lagrangian_loss, shadow_price)` both in fp32.

        shadow_price = d L_lag / ds = lambda1 + 2 * lambda2 * (s - t).
        """
        s = expected_kept_fraction.float()
        diff = s - target_kept_fraction
        loss = self.lambda1.float() * diff + self.lambda2.float() * (diff * diff)
        shadow_price = (self.lambda1.float() + 2.0 * self.lambda2.float() * diff).detach()
        return loss, shadow_price

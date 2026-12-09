"""Publication-quality matplotlib plotting helpers for LFM2 pruning results.

`matplotlib` is imported lazily inside rendering functions so this module and all
its data-preparation helpers import cleanly even when `matplotlib` is not installed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .config import LFM2ArchSpec
from .eval_utils import summarize_mask_survival
from .masks import GateValues

# Consistent visual style across methods R0..R7
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "R0": {"label": "R0 Unpruned", "color": "#222222", "marker": "*", "size": 140, "zorder": 6},
    "R1": {"label": "R1 Dense Continued", "color": "#666666", "marker": "P", "size": 95, "zorder": 5},
    "R2": {"label": "R2 Learned Joint Gates (Ours)", "color": "#0072B2", "marker": "o", "size": 110, "zorder": 7},
    "R3": {"label": "R3 Gates-Only", "color": "#56B4E9", "marker": "v", "size": 90, "zorder": 4},
    "R4": {"label": "R4 Global Importance", "color": "#D55E00", "marker": "s", "size": 95, "zorder": 6},
    "R4'": {"label": "R4' FLOP-Matched Global", "color": "#E69F00", "marker": "D", "size": 85, "zorder": 5},
    "R5": {"label": "R5 Uniform Importance", "color": "#009E73", "marker": "^", "size": 95, "zorder": 5},
    "R6": {"label": "R6 Layer Dropping", "color": "#CC79A7", "marker": "X", "size": 95, "zorder": 5},
    "R7": {"label": "R7 Learned Shape + Imp.", "color": "#8C564B", "marker": "h", "size": 90, "zorder": 4},
}


def _import_pyplot():
    """Import matplotlib lazily with non-interactive Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return matplotlib, plt


def _canonical_method_id(raw_name: str) -> str:
    """Normalize run names like 'R2_50', 'r2-70', 'R4p_50', 'R4_prime' to 'R0'..'R7'."""
    name = raw_name.strip()
    if name in METHOD_STYLES:
        return name
    m = re.match(r"^(r\d+)(?:'|_?prime|p)?(?:[_\-\s].*)?$", name, flags=re.IGNORECASE)
    if m:
        base = m.group(1).upper()
        if re.match(r"^r4(?:'|_?prime|p)(?:[_\-\s].*)?$", name, flags=re.IGNORECASE):
            return "R4'"
        if base in METHOD_STYLES:
            return base
    return name


# ---------------------------------------------------------------------------
# 1. Survival Heatmap
# ---------------------------------------------------------------------------


def prepare_survival_heatmap_data(mask: GateValues, spec: LFM2ArchSpec) -> dict[str, Any]:
    """Prepare structured matrix, labels, and cell annotations for the survival heatmap."""
    summary = summarize_mask_survival(mask, spec)
    layers = summary["layers"]
    n_layers = len(layers)

    row_labels = [
        "Operator\n(Conv ch / Q-heads)",
        "Attn KV Groups",
        "MLP Neurons",
    ]
    matrix = np.full((3, n_layers), np.nan, dtype=np.float64)
    annotations: list[list[str]] = [["" for _ in range(n_layers)] for _ in range(3)]
    is_attention: list[bool] = []
    layer_labels: list[str] = []
    dropped_layers: list[bool] = []
    dropped_ops: list[bool] = []
    dropped_mlps: list[bool] = []

    for j, layer in enumerate(layers):
        attn = layer["layer_type"] == "attn"
        is_attention.append(attn)
        layer_labels.append(f"L{layer['layer_idx']}\n{'Attn' if attn else 'Conv'}")
        dropped_layers.append(not layer["layer_alive"])
        dropped_ops.append(not layer["op_alive"])
        dropped_mlps.append(not layer["mlp_alive"])

        # Row 0: Operator (Q-heads for attn, channels for conv)
        if attn:
            frac = float(layer["head_survival"])
            matrix[0, j] = frac
            if not layer["op_alive"]:
                annotations[0][j] = "DROP\n0"
            else:
                annotations[0][j] = f"{layer['kept_heads']}/{layer['total_heads']}\n({frac * 100:.0f}%)"

            # Row 1: KV Groups (attention layers only)
            kv_frac = float(layer["kv_group_survival"])
            matrix[1, j] = kv_frac
            if not layer["op_alive"]:
                annotations[1][j] = "DROP\n0"
            else:
                annotations[1][j] = f"{layer['kept_kv_groups']}/{layer['total_kv_groups']}\n({kv_frac * 100:.0f}%)"
        else:
            frac = float(layer["conv_survival"])
            matrix[0, j] = frac
            if not layer["op_alive"]:
                annotations[0][j] = "DROP\n0"
            else:
                annotations[0][j] = f"{layer['kept_conv']}\n({frac * 100:.0f}%)"

            # Row 1: N/A for conv layers
            matrix[1, j] = np.nan
            annotations[1][j] = "—"

        # Row 2: MLP Neurons
        mlp_frac = float(layer["neuron_survival"])
        matrix[2, j] = mlp_frac
        if not layer["mlp_alive"]:
            annotations[2][j] = "DROP\n0"
        else:
            annotations[2][j] = f"{layer['kept_neurons']}\n({mlp_frac * 100:.0f}%)"

    bd = summary["breakdown"]
    kept_m = summary["prunable_params_kept"] / 1e6
    total_m = summary["prunable_params_total"] / 1e6
    subtitle = (
        f"Prunable kept: {kept_m:.2f}M / {total_m:.2f}M ({summary['kept_pct']:.1f}%)  |  "
        f"Attn: {bd['attn']['kept_fraction'] * 100:.1f}%  |  "
        f"Conv: {bd['conv']['kept_fraction'] * 100:.1f}%  |  "
        f"MLP: {bd['mlp']['kept_fraction'] * 100:.1f}%"
    )
    if summary["dropped_layers"]:
        subtitle += f"  |  Dropped layers: {summary['dropped_layers']}"

    return {
        "matrix": matrix,
        "row_labels": row_labels,
        "layer_labels": layer_labels,
        "annotations": annotations,
        "is_attention": is_attention,
        "dropped_layers": dropped_layers,
        "dropped_ops": dropped_ops,
        "dropped_mlps": dropped_mlps,
        "subtitle": subtitle,
        "summary": summary,
    }


def plot_survival_heatmap(
    mask: GateValues,
    spec: LFM2ArchSpec,
    out_path: str | Path,
    title: str | None = None,
    dpi: int = 200,
) -> Path:
    """Plot a crisp per-layer unit survival heatmap for an LFM2 pruning mask."""
    _, plt = _import_pyplot()
    from matplotlib.patches import Rectangle

    data = prepare_survival_heatmap_data(mask, spec)
    matrix = data["matrix"]
    n_rows, n_layers = matrix.shape

    fig_w = max(11.0, 0.78 * n_layers + 2.6)
    fig_h = 4.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#EFEFEF")

    masked_mat = np.ma.masked_invalid(matrix)
    im = ax.imshow(masked_mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)

    # Cell gridlines & annotations
    ax.set_xticks(np.arange(n_layers))
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(data["row_labels"], fontsize=10, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, n_layers, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Style x-axis labels: highlight Attention layers distinctly from Conv layers
    ax.set_xticklabels(data["layer_labels"], fontsize=9)
    for tick_label, is_attn, is_dropped in zip(
        ax.get_xticklabels(), data["is_attention"], data["dropped_layers"], strict=True
    ):
        if is_dropped:
            tick_label.set_color("#B00020")
            tick_label.set_fontweight("bold")
        elif is_attn:
            tick_label.set_color("#005A9C")
            tick_label.set_fontweight("bold")
        else:
            tick_label.set_color("#333333")

    # Top layer-type strip markers (Attention vs Conv, and dropped-layer indicator)
    for j in range(n_layers):
        is_attn = data["is_attention"][j]
        is_dropped = data["dropped_layers"][j]
        marker_text = "✕ DROP" if is_dropped else ("★ ATTN" if is_attn else "▪ CONV")
        marker_color = "#B00020" if is_dropped else ("#005A9C" if is_attn else "#555555")
        ax.text(
            j,
            -0.62,
            marker_text,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if (is_attn or is_dropped) else "normal",
            color=marker_color,
            clip_on=False,
        )

    # Cell text & border highlight for dropped units / attention columns
    for i in range(n_rows):
        for j in range(n_layers):
            val = matrix[i, j]
            text = data["annotations"][i][j]
            if np.isnan(val):
                color = "#888888"
                weight = "normal"
            elif val == 0.0:
                color = "#B00020"
                weight = "bold"
                rect = Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=True,
                    facecolor="#FDECEC",
                    edgecolor="#B00020",
                    linewidth=1.2,
                    zorder=2,
                )
                ax.add_patch(rect)
            else:
                color = "white" if val >= 0.58 else "#1A1A1A"
                weight = "bold" if data["is_attention"][j] else "normal"

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7.8,
                color=color,
                fontweight=weight,
                zorder=3,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Unit Survival Fraction", fontsize=9.5, fontweight="bold")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

    main_title = title or "LFM2 Per-Layer Unit Survival Heatmap"
    fig.suptitle(main_title, fontsize=13, fontweight="bold", y=0.98)
    ax.set_title(data["subtitle"], fontsize=9.5, color="#333333", pad=22)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 2. Accuracy (and optional Perplexity) vs Prunable Parameters Kept
# ---------------------------------------------------------------------------


def _as_pct(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    v = float(val)
    return v * 100.0 if v <= 1.0 else v


def _extract_ppl(entry: Mapping[str, Any], ppl_key: str) -> float | None:
    # Support nested eval_model.py schema (`perplexity: {fineweb_edu: {ppl: ...}, wikitext2: {ppl: ...}}`)
    # as well as flat keys (`fineweb_ppl`, `wikitext2_ppl`, `ppl`).
    alias_map = {
        "fineweb_ppl": ("fineweb_edu", "fineweb", "fineweb_ppl"),
        "fineweb_edu": ("fineweb_edu", "fineweb", "fineweb_ppl"),
        "wikitext2_ppl": ("wikitext2", "wikitext2_ppl", "wt2_ppl"),
        "wikitext2": ("wikitext2", "wikitext2_ppl", "wt2_ppl"),
    }
    candidates = alias_map.get(ppl_key, (ppl_key,))

    ppl_dict = entry.get("perplexity")
    if isinstance(ppl_dict, Mapping):
        for key in candidates:
            sub = ppl_dict.get(key)
            if isinstance(sub, Mapping) and "ppl" in sub and sub["ppl"] is not None:
                return float(sub["ppl"])
            if isinstance(sub, (int, float)):
                return float(sub)

    for key in (*candidates, "ppl"):
        if key in entry and entry[key] is not None:
            return float(entry[key])
    return None


def prepare_accuracy_vs_params_data(
    results: Sequence[Mapping[str, Any]],
    ppl_key: str = "fineweb_ppl",
) -> dict[str, Any]:
    """Normalize evaluation records into method-grouped series for plotting."""
    if not results:
        raise ValueError("results must be non-empty")

    points: list[dict[str, Any]] = []
    for i, entry in enumerate(results):
        raw_name = str(
            entry.get("method")
            or entry.get("run_name")
            or entry.get("name")
            or entry.get("label")
            or f"Run {i}"
        )
        method_id = _canonical_method_id(raw_name)

        # Kept percentage of prunable params
        kept_pct: float | None = None
        if "params_kept_pct" in entry and entry["params_kept_pct"] is not None:
            kept_pct = float(entry["params_kept_pct"])
        elif "kept_pct" in entry and entry["kept_pct"] is not None:
            kept_pct = float(entry["kept_pct"])
        elif "kept_fraction" in entry and entry["kept_fraction"] is not None:
            kept_pct = float(entry["kept_fraction"]) * 100.0
        elif isinstance(entry.get("survival"), Mapping):
            surv = entry["survival"]
            if "kept_pct" in surv:
                kept_pct = float(surv["kept_pct"])
            elif "kept_fraction" in surv:
                kept_pct = float(surv["kept_fraction"]) * 100.0
        if kept_pct is None:
            raise KeyError(f"Result '{raw_name}' is missing params_kept_pct / kept_fraction / survival.")

        # Macro accuracy & 95% bootstrap CI
        acc: float | None = None
        ci_low: float | None = None
        ci_high: float | None = None
        lm_eval = entry.get("lm_eval")
        if isinstance(lm_eval, Mapping) and isinstance(lm_eval.get("macro"), Mapping):
            macro = lm_eval["macro"]
            acc = _as_pct(macro.get("mean"))
            ci_low = _as_pct(macro.get("ci_low"))
            ci_high = _as_pct(macro.get("ci_high"))
        else:
            for k in ("macro_acc", "accuracy", "acc"):
                if k in entry and entry[k] is not None:
                    acc = _as_pct(entry[k])
                    break
            ci_low = _as_pct(entry.get("acc_ci_low", entry.get("ci_low")))
            ci_high = _as_pct(entry.get("acc_ci_high", entry.get("ci_high")))

        ppl = _extract_ppl(entry, ppl_key=ppl_key)

        points.append(
            {
                "raw_name": raw_name,
                "method": method_id,
                "params_kept_pct": kept_pct,
                "accuracy": acc,
                "acc_ci_low": ci_low,
                "acc_ci_high": ci_high,
                "ppl": ppl,
            }
        )

    # Group by method, sorted by params_kept_pct ascending
    grouped: dict[str, list[dict[str, Any]]] = {}
    for pt in points:
        grouped.setdefault(pt["method"], []).append(pt)
    for pts in grouped.values():
        pts.sort(key=lambda p: p["params_kept_pct"])

    has_acc = any(p["accuracy"] is not None for p in points)
    has_ppl = any(p["ppl"] is not None for p in points)
    r0_points = grouped.get("R0", [])
    r0_ref = r0_points[-1] if r0_points else None

    return {
        "points": points,
        "grouped": grouped,
        "has_acc": has_acc,
        "has_ppl": has_ppl,
        "r0_ref": r0_ref,
        "ppl_key": ppl_key,
    }


def plot_accuracy_vs_params(
    results: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    title: str | None = None,
    show_ppl: bool | None = None,
    ppl_key: str = "fineweb_ppl",
    dpi: int = 200,
) -> Path:
    """Plot 0-shot macro accuracy (with 95% bootstrap CIs) and optional PPL vs kept params (%)."""
    _, plt = _import_pyplot()

    data = prepare_accuracy_vs_params_data(results, ppl_key=ppl_key)
    include_ppl = data["has_ppl"] if show_ppl is None else bool(show_ppl)

    n_panels = 2 if (include_ppl and data["has_acc"]) else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7.2 * n_panels, 5.0), squeeze=False)
    ax_list = axes[0]

    fallback_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    fallback_markers = ["o", "s", "^", "D", "v", "P"]

    def _style_for(method: str, idx: int) -> dict[str, Any]:
        if method in METHOD_STYLES:
            return METHOD_STYLES[method]
        return {
            "label": method,
            "color": fallback_colors[idx % len(fallback_colors)],
            "marker": fallback_markers[idx % len(fallback_markers)],
            "size": 90,
            "zorder": 4,
        }

    # Panel 1: Accuracy
    panel_idx = 0
    if data["has_acc"]:
        ax = ax_list[panel_idx]
        panel_idx += 1

        r0 = data["r0_ref"]
        if r0 is not None and r0["accuracy"] is not None:
            ax.axhline(
                r0["accuracy"],
                color="#444444",
                linestyle="--",
                linewidth=1.1,
                alpha=0.75,
                zorder=1,
            )

        for idx, (method, pts) in enumerate(data["grouped"].items()):
            valid = [p for p in pts if p["accuracy"] is not None]
            if not valid:
                continue
            st = _style_for(method, idx)
            xs = [p["params_kept_pct"] for p in valid]
            ys = [p["accuracy"] for p in valid]

            if len(valid) > 1:
                ax.plot(xs, ys, color=st["color"], linewidth=1.8, alpha=0.85, zorder=st["zorder"] - 1)

            has_ci = all(p["acc_ci_low"] is not None and p["acc_ci_high"] is not None for p in valid)
            if has_ci:
                yerr_low = [max(0.0, p["accuracy"] - p["acc_ci_low"]) for p in valid]
                yerr_high = [max(0.0, p["acc_ci_high"] - p["accuracy"]) for p in valid]
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[yerr_low, yerr_high],
                    fmt="none",
                    ecolor=st["color"],
                    elinewidth=1.5,
                    capsize=4,
                    alpha=0.9,
                    zorder=st["zorder"],
                )

            ax.scatter(
                xs,
                ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                s=st["size"],
                edgecolors="white",
                linewidths=0.7,
                zorder=st["zorder"] + 1,
            )

        ax.set_xlabel("Prunable Parameters Kept (%)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean 0-Shot Accuracy (%) ± 95% CI", fontsize=11, fontweight="bold")
        ax.set_title("5-Task 0-Shot Accuracy vs Size", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.set_xlim(left=max(0.0, min(p["params_kept_pct"] for p in data["points"]) - 6.0), right=105.0)
        ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    # Panel 2: Perplexity
    if include_ppl and data["has_ppl"]:
        ax = ax_list[panel_idx]

        r0 = data["r0_ref"]
        if r0 is not None and r0["ppl"] is not None:
            ax.axhline(
                r0["ppl"],
                color="#444444",
                linestyle="--",
                linewidth=1.1,
                alpha=0.75,
                zorder=1,
            )

        for idx, (method, pts) in enumerate(data["grouped"].items()):
            valid = [p for p in pts if p["ppl"] is not None]
            if not valid:
                continue
            st = _style_for(method, idx)
            xs = [p["params_kept_pct"] for p in valid]
            ys = [p["ppl"] for p in valid]

            if len(valid) > 1:
                ax.plot(xs, ys, color=st["color"], linewidth=1.8, alpha=0.85, zorder=st["zorder"] - 1)
            ax.scatter(
                xs,
                ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                s=st["size"],
                edgecolors="white",
                linewidths=0.7,
                zorder=st["zorder"] + 1,
            )

        ppl_label = "WikiText-2 Perplexity (↓)" if "wiki" in ppl_key.lower() else "FineWeb-Edu Perplexity (↓)"
        ax.set_xlabel("Prunable Parameters Kept (%)", fontsize=11, fontweight="bold")
        ax.set_ylabel(ppl_label, fontsize=11, fontweight="bold")
        ax.set_title("Validation Perplexity vs Size", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.set_xlim(left=max(0.0, min(p["params_kept_pct"] for p in data["points"]) - 6.0), right=105.0)
        if not data["has_acc"]:
            ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.suptitle(title or "LFM2.5-350M Pruning: Performance vs Parameters Kept", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 3. Gate Training Trajectory (Kept Fraction vs Target + Shadow Price)
# ---------------------------------------------------------------------------


def prepare_gate_trajectory_data(metrics_rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Extract sorted step, expected kept fraction `s`, target `t`, and shadow price arrays."""
    if not metrics_rows:
        raise ValueError("metrics_rows must be non-empty")

    steps: list[float] = []
    kept_s: list[float] = []
    target_t: list[float] = []
    shadow_price: list[float] = []
    lambda1_list: list[float] = []
    lambda2_list: list[float] = []

    for idx, row in enumerate(metrics_rows):
        step = float(row.get("step", row.get("global_step", idx)))
        s_val = row.get(
            "expected_kept",
            row.get("expected_kept_fraction", row.get("kept_fraction", row.get("s"))),
        )
        t_val = row.get(
            "target_kept",
            row.get("target_kept_fraction", row.get("target_s", row.get("t"))),
        )
        if s_val is None or t_val is None:
            raise KeyError(
                f"Metrics row {idx} missing expected kept fraction ('s'/'expected_kept_fraction') "
                f"or target ('t'/'target_kept_fraction'). Keys: {sorted(row.keys())}"
            )
        s = float(s_val)
        t = float(t_val)
        l1 = row.get("lambda1")
        l2 = row.get("lambda2")
        sp = row.get("shadow_price")
        if sp is None:
            if l1 is None or l2 is None:
                raise KeyError(
                    f"Metrics row {idx} must provide 'shadow_price' or both 'lambda1' and 'lambda2'."
                )
            sp = float(l1) + 2.0 * float(l2) * (s - t)
        else:
            sp = float(sp)

        steps.append(step)
        kept_s.append(s)
        target_t.append(t)
        shadow_price.append(sp)
        lambda1_list.append(float(l1) if l1 is not None else np.nan)
        lambda2_list.append(float(l2) if l2 is not None else np.nan)

    order = np.argsort(np.asarray(steps, dtype=np.float64))
    return {
        "step": np.asarray(steps, dtype=np.float64)[order],
        "s": np.asarray(kept_s, dtype=np.float64)[order],
        "t": np.asarray(target_t, dtype=np.float64)[order],
        "shadow_price": np.asarray(shadow_price, dtype=np.float64)[order],
        "lambda1": np.asarray(lambda1_list, dtype=np.float64)[order],
        "lambda2": np.asarray(lambda2_list, dtype=np.float64)[order],
    }


def plot_gate_trajectory(
    metrics_rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    title: str | None = None,
    dpi: int = 200,
) -> Path:
    """Dual-panel plot of (a) expected kept fraction `s` vs target ramp `t`
    and (b) shadow price `lambda1 + 2*lambda2*(s - t)` over gate training steps.
    """
    _, plt = _import_pyplot()

    data = prepare_gate_trajectory_data(metrics_rows)
    steps = data["step"]
    s_pct = data["s"] * 100.0
    t_pct = data["t"] * 100.0
    sp = data["shadow_price"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)

    # Panel (a): Expected kept fraction vs target ramp
    ax1.plot(steps, s_pct, label="Expected Kept Fraction s (%)", color="#0072B2", linewidth=2.2)
    ax1.plot(steps, t_pct, label="Target Ramp t (%)", color="#D55E00", linestyle="--", linewidth=1.8)
    ax1.fill_between(steps, s_pct, t_pct, color="#0072B2", alpha=0.12)
    ax1.set_ylabel("Prunable Params Kept (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Expected Kept Fraction vs Target Ramp", fontsize=11, fontweight="bold", loc="left")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    ax1.set_ylim(max(0.0, min(s_pct.min(), t_pct.min()) - 5.0), min(105.0, max(s_pct.max(), t_pct.max()) + 5.0))

    # Panel (b): Shadow price
    ax2.plot(steps, sp, label=r"Shadow Price $\lambda_1 + 2\lambda_2(s - t)$", color="#009E73", linewidth=2.2)
    if np.isfinite(data["lambda1"]).any():
        ax2.plot(
            steps,
            data["lambda1"],
            label=r"$\lambda_1$ (linear multiplier)",
            color="#666666",
            linestyle=":",
            linewidth=1.5,
            alpha=0.85,
        )
    ax2.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.6)
    ax2.set_xlabel("Gate Training Step", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Shadow Price (Loss / Unit Fraction)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Lagrangian Shadow Price", fontsize=11, fontweight="bold", loc="left")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="best", frameon=True, fontsize=9)

    fig.suptitle(title or "LFM2 Learned Gate Training Trajectory", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out

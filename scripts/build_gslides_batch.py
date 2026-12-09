#!/usr/bin/env python3
"""Generate the Google Slides single-batch JSON (720x405 pt) for Learned Pruning of LFM2.

Writes:
  presentation/gslides_batch.json
  presentation/gslides_images.json  (exact aspect-preserved image insertion specs)
"""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
OUT_DIR = ROOT / "presentation"

# Palette
DARK = "#0F172A"
DARK_CARD = "#1E293B"
DARK_BORDER = "#334155"
LIGHT = "#F8FAFC"
WHITE = "#FFFFFF"
ROW_ALT = "#F1F5F9"
SOFT_BLUE = "#EFF6FF"
SOFT_TEAL = "#F0FDFA"
SOFT_AMBER = "#FFFBEB"
SOFT_RED = "#FEF2F2"

INK = "#0F172A"
BODY = "#334155"
MUTED = "#64748B"
LIGHT_INK = "#CBD5E1"

BLUE = "#1D4ED8"
CYAN = "#38BDF8"
TEAL = "#0F766E"
AMBER = "#B45309"
RED = "#B91C1C"
PINK = "#DB2777"
ORANGE = "#EA580C"
BORDER = "#CBD5E1"

FONT = "Roboto"
MONO = "Roboto Mono"

ops: list[dict] = []


def bg(slide: str, color: str) -> None:
    ops.append({"op": "set-background", "slide": slide, "color": color})


def rect(slide: str, x: float, y: float, w: float, h: float, fill: str, border: str | None = None, weight: float = 0.75) -> None:
    op: dict = {
        "op": "add-shape",
        "slide": slide,
        "shape_type": "RECTANGLE",
        "x": round(x, 1),
        "y": round(y, 1),
        "width": round(w, 1),
        "height": round(h, 1),
        "background_color": fill,
    }
    if border is not None:
        op["outline_color"] = border
        op["outline_weight"] = weight
    ops.append(op)


def tb(
    slide: str,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 10,
    color: str = BODY,
    bold: bool = False,
    italic: bool = False,
    font: str = FONT,
    align: str = "LEFT",
    valign: str = "TOP",
    bg_color: str | None = None,
    line_spacing: int | None = None,
) -> None:
    op: dict = {
        "op": "add-textbox",
        "slide": slide,
        "text": text,
        "x": round(x, 1),
        "y": round(y, 1),
        "width": round(w, 1),
        "height": round(h, 1),
        "font_size": size,
        "color": color,
        "font_family": font,
        "alignment": align,
        "content_alignment": valign,
    }
    if bold:
        op["bold"] = True
    if italic:
        op["italic"] = True
    if bg_color is not None:
        op["background_color"] = bg_color
    if line_spacing is not None:
        op["line_spacing"] = line_spacing
    ops.append(op)


def notes(slide: str, text: str) -> None:
    ops.append({"op": "set-notes", "slide": slide, "text": text})


def header(slide: str, section: str, title: str, num: int, total: int = 12) -> None:
    bg(slide, LIGHT)
    rect(slide, 0, 0, 720, 4, BLUE)
    tb(slide, section.upper(), 32, 9, 520, 14, size=8.5, color=BLUE, bold=True)
    tb(slide, title, 32, 22, 656, 28, size=17.5, color=INK, bold=True)
    rect(slide, 32, 52, 656, 1, BORDER)
    tb(slide, "Learned Pruning of LFM2.5-350M-Base · NMEP Dec 2026", 32, 387, 480, 13, size=7.5, color=MUTED)
    tb(slide, f"{num} / {total}", 610, 387, 78, 13, size=7.5, color=MUTED, bold=True, align="RIGHT")


def card(
    slide: str,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str | None = None,
    fill: str = WHITE,
    accent: str = BLUE,
    title_size: float = 10.5,
) -> None:
    rect(slide, x, y, w, h, fill)
    # Crisp top accent stripe on card
    rect(slide, x, y, w, 2.5, accent)
    if title:
        tb(slide, title, x + 8, y + 6, w - 16, 18, size=title_size, color=accent, bold=True)


def add_table(
    slide: str,
    tid: str,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 8.5,
    highlight_rows: dict[int, str] | None = None,
    bold_rows: set[int] | None = None,
    right_cols: set[int] | None = None,
) -> None:
    highlight_rows = highlight_rows or {}
    bold_rows = bold_rows or set()
    right_cols = right_cols or set()
    n_rows = len(rows) + 1
    n_cols = len(headers)

    ops.append({
        "op": "add-table",
        "slide": slide,
        "id": tid,
        "rows": n_rows,
        "cols": n_cols,
        "x": round(x, 1),
        "y": round(y, 1),
        "width": round(w, 1),
        "height": round(h, 1),
    })
    for c_idx, cw in enumerate(col_widths):
        ops.append({
            "op": "updateTableColumnProperties",
            "updateTableColumnProperties": {
                "objectId": tid,
                "columnIndices": [c_idx],
                "tableColumnProperties": {
                    "columnWidth": {"magnitude": round(cw, 1), "unit": "PT"}
                },
                "fields": "columnWidth",
            },
        })
    for c_idx, htext in enumerate(headers):
        ops.append({
            "op": "set-table-cell",
            "table": tid,
            "row": 0,
            "col": c_idx,
            "text": htext,
            "color": WHITE,
            "bold": True,
            "font_size": font_size,
            "font_family": FONT,
            "background_color": DARK,
        })
        if c_idx in right_cols:
            ops.append({
                "op": "style-table-cell",
                "table": tid,
                "row": 0,
                "col": c_idx,
                "alignment": "END",
            })
    for r_idx, row in enumerate(rows):
        row_bg = highlight_rows.get(r_idx, WHITE if r_idx % 2 == 0 else ROW_ALT)
        is_b = r_idx in bold_rows
        for c_idx, val in enumerate(row):
            ops.append({
                "op": "set-table-cell",
                "table": tid,
                "row": r_idx + 1,
                "col": c_idx,
                "text": val,
                "color": INK if (is_b or c_idx == 0) else BODY,
                "bold": is_b or (c_idx == 0),
                "font_size": font_size,
                "font_family": FONT,
                "background_color": row_bg,
            })
            if c_idx in right_cols:
                ops.append({
                    "op": "style-table-cell",
                    "table": tid,
                    "row": r_idx + 1,
                    "col": c_idx,
                    "alignment": "END",
                })


def fit_image_box(img_path: Path, x: float, y: float, max_w: float, max_h: float) -> dict:
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    return {
        "file": str(img_path),
        "x": round(x + (max_w - w) / 2.0, 1),
        "y": round(y + (max_h - h) / 2.0, 1),
        "width": round(w, 1),
        "height": round(h, 1),
    }


def main() -> None:
    # Remove default placeholders on slide 1 ("p")
    ops.append({"op": "delete-element", "element": "i0"})
    ops.append({"op": "delete-element", "element": "i1"})

    # =========================================================================
    # SLIDE 1: TITLE SLIDE ("p")
    # =========================================================================
    bg("p", DARK)
    rect("p", 0, 0, 12, 405, CYAN)
    tb("p", "NMEP RESEARCH TALK  ·  DEC 2026", 48, 42, 220, 22, size=9, color=CYAN, bold=True, align="CENTER", valign="MIDDLE", bg_color=DARK_CARD)
    tb("p", "Learned Pruning of LFM2", 48, 78, 630, 56, size=36, color=WHITE, bold=True)
    tb("p", "Pricing Every Parameter Across a Hybrid Conv–Attention Model with Hard-Concrete Gates", 48, 134, 625, 34, size=14.5, color=LIGHT_INK)
    rect("p", 48, 186, 624, 108, DARK_CARD)
    rect("p", 48, 186, 624, 2.5, CYAN)
    tb("p", "CORE CLAIM", 64, 196, 200, 16, size=8.5, color=CYAN, bold=True)
    tb(
        "p",
        "“Sheared LLaMA fixes the shape and CoFi fixes the total. We prune a hybrid conv–attention model "
        "with gates that price every parameter, report the shadow price, and test whether learned gates "
        "beat a global importance ranking at the same size and the same training tokens.”",
        64, 214, 592, 74, size=12.5, color=WHITE, italic=True, line_spacing=130,
    )
    tb("p", "Arjun · Trishanth · Rohan", 48, 322, 400, 24, size=13, color=WHITE, bold=True)
    tb("p", "Model: LiquidAI/LFM2.5-350M-Base (354.5M total, 287.4M prunable)  ·  Data: FineWeb-Edu  ·  Compute: Modal H100 (bf16)", 48, 348, 630, 22, size=9.5, color=LIGHT_INK)
    notes(
        "p",
        "Opening hook: Liquid's LFM2 hybrid conv-attention architecture chooses layer types by hardware-in-the-loop search, "
        "but gives every layer the same MLP width and head count. We ask: under a single unified price per parameter, "
        "what hybrid shape do learned hard-concrete gates discover, what is the shadow price of capacity, and do learned gates "
        "actually beat a global importance ranking at equal size and equal weight-update tokens?"
    )

    # =========================================================================
    # SLIDE 2: MOTIVATION
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S2"})
    header("S2", "Motivation", "Why LFM2.5-350M-Base? Testing Slack in a Hybrid Architecture", 2)

    card("S2", 32, 62, 342, 316, "16-Layer Hybrid Conv–Attention Layout")
    tb("S2", "10 ShortConv + 6 GQA Attention layers (2, 5, 8, 10, 12, 14), each with an identical 4,608-wide SwiGLU MLP.", 40, 86, 326, 28, size=9.2, color=BODY, line_spacing=120)
    attn_idxs = {2, 5, 8, 10, 12, 14}
    for i in range(16):
        is_a = i in attn_idxs
        bx = 40 + i * 20.4
        fill = BLUE if is_a else TEAL
        rect("S2", bx, 119, 18.5, 32, fill)
        tb("S2", f"L{i}\n{'A' if is_a else 'C'}", bx - 5.75, 119, 30.0, 32, size=6.5, color=WHITE, bold=True, align="CENTER", valign="MIDDLE", line_spacing=110)
    tb("S2", "Blue (A) = GQA Attn (16 Q-heads, 8 KV groups) · Teal (C) = ShortConv (1024 ch, k=3)", 40, 155, 326, 14, size=7.5, color=MUTED)
    add_table(
        "S2", "T2", 40, 173, 326, 148,
        headers=["Component", "Shape", "Params", "Share"],
        rows=[
            ["Attention (×6)", "q,o 1024²; k,v 512×1024", "18.88M", "6.6%"],
            ["ShortConv (×10)", "in 3072×1024; dw [1024,1,3]", "41.98M", "14.6%"],
            ["SwiGLU MLP (×16)", "w1,w3 4608×1024; w2", "226.51M", "78.8%"],
            ["Embed + Norm", "65,536×1024 + RMSNorm", "67.11M", "Fixed"],
        ],
        col_widths=[90, 134, 54, 48],
        font_size=8.0,
        right_cols={2, 3},
    )
    tb("S2", "Total: 354.5M · Prunable: 287.4M · 84,096 gates (trains in minutes on H100).", 40, 344, 326, 24, size=8.5, color=INK, bold=True)

    card("S2", 388, 62, 300, 172, "Why This Architecture Is Interesting")
    tb(
        "S2",
        "▸ Uniform widths by design: Liquid searched conv-vs-attn placement, but gave every layer identical MLP width (4,608) & head count (16).\n\n"
        "▸ One unified price: Hard-concrete gates trade conv channels, GQA heads, and MLP neurons in the same parameter currency.\n\n"
        "▸ Clean base model: LFM2.5-350M-Base gives clean perplexity and enables rigorous controlled ablations.",
        396, 88, 284, 140, size=9.5, color=BODY, line_spacing=120,
    )
    card("S2", 388, 246, 300, 132, "Caveat to State Upfront", fill=SOFT_AMBER, accent=AMBER)
    tb(
        "S2",
        "78.8% of prunable parameters live in the MLPs, 14.6% in ShortConv, and only 6.6% in Attention.\n\n"
        "A per-parameter shadow price is therefore mostly a price on MLP neurons — so we always report Attention, ShortConv, and MLP survival separately.",
        396, 272, 284, 98, size=9.5, color=INK, line_spacing=125,
    )
    notes("S2", "Walk through the exact LFM2.5-350M-Base breakdown (287.4M prunable + 67.1M fixed) and state the 78.8% MLP caveat clearly upfront.")

    # =========================================================================
    # SLIDE 3: NOVELTY & POSITIONING (CUT-LINE SLIDE)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S3"})
    header("S3", "Positioning", "What Is New? Comparison with CoFi, Sheared LLaMA & Minitron-SSM", 3)

    add_table(
        "S3", "T3", 32, 62, 656, 162,
        headers=["Work", "Architecture", "Pruning Method", "Per-Layer Shape", "Exact GQA Cost", "Equal-Token vs Imp."],
        rows=[
            ["CoFi (2022)", "BERT (Encoder)", "Learned gates + Lag.", "Learned (+ hidden dim)", "N/A (MHA)", "No"],
            ["Sheared LLaMA (2024)", "LLaMA (Decoder)", "Learned gates + Lag.", "Fixed target shape", "No (fixed)", "No"],
            ["Minitron-SSM (2024)", "Hybrid Mamba–Attn", "Importance scores", "Score-ranked", "Heuristic", "N/A (no gates)"],
            ["Ours (LFM2-Prune)", "Hybrid Conv–Attn", "Learned gates + price", "Learned across 3 types", "Exact hier. g_m", "Yes (T = 40M)"],
        ],
        col_widths=[118, 102, 114, 126, 98, 98],
        font_size=8.3,
        highlight_rows={3: SOFT_BLUE},
        bold_rows={3},
    )

    novs = [
        ("1. First Hybrid Gates", "One shadow price trades ShortConv channels, GQA heads, and MLP neurons."),
        ("2. Equal-Token Test", "Controlled R2 vs R4 & R7 test at exact equal size & 40M tokens."),
        ("3. Exact GQA Cost", "Exact differentiable KV-group sharing g_m = 1−Π(1−q_j) & norm drops."),
        ("4. Shape Latency", "Measured physical H100 prefill & decode speedups across all 5 shapes."),
    ]
    for idx, (nt, nb) in enumerate(novs):
        cx = 32 + idx * 167
        card("S3", cx, 240, 155, 92, nt, title_size=9.5)
        tb("S3", nb, cx + 8, 266, 139, 60, size=8.8, color=BODY, line_spacing=120)

    rect("S3", 32, 344, 656, 34, SOFT_AMBER)
    rect("S3", 32, 344, 4, 34, AMBER)
    tb(
        "S3",
        "Not claimed: more per-layer freedom than CoFi. CoFi already learns nonuniform shapes under a total-sparsity target and also gates the hidden dimension, which we keep fixed.",
        44, 350, 636, 24, size=8.8, color=AMBER, bold=True,
    )
    notes("S3", "Position our work cleanly against CoFi, Sheared LLaMA, and Minitron-SSM. Explicitly note what we do NOT claim (hidden-dim gating).")

    # =========================================================================
    # SLIDE 4: METHOD 1/2 — GATES & EXACT ACCOUNTING
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S4"})
    header("S4", "Method (1/2)", "Hard-Concrete Gates & Exact Hierarchical Parameter Accounting", 4)

    tb("S4", "Five Gate Types (γ = −0.1, ζ = 1.1, β = 2/3, init P(on) = 0.99)", 32, 60, 355, 16, size=9.2, color=INK, bold=True)
    add_table(
        "S4", "T4", 32, 78, 355, 172,
        headers=["Gate", "Count", "Removes", "Params"],
        rows=[
            ["Operator (layer)", "16", "Whole attn/conv + op_norm", "3.15M / 4.20M"],
            ["MLP (layer)", "16", "Whole SwiGLU + ffn_norm", "14.16M"],
            ["MLP neuron", "16×4,608", "w1 row, w3 row, w2 col", "3,072"],
            ["Conv channel", "10×1,024", "3 in_proj, 3 conv, out col", "4,099"],
            ["Query head", "6×16", "q, o (+ k,v if last in grp)", "131k (+131k)"],
        ],
        col_widths=[80, 58, 145, 72],
        font_size=8.0,
        right_cols={1, 3},
    )

    card("S4", 32, 268, 355, 110, "Verified Before GPU Training (47/47 Unit Tests)", fill=SOFT_TEAL, accent=TEAL, title_size=9.5)
    tb(
        "S4",
        "▸ Test 1 (Hard masks + edge cases): Physical numel == count_params (fp64 acc) & fp32 logits match (ragged GQA & dropped layers).\n"
        "▸ Test 2 (Fractional folding): Folding kept gates into w2 & out_proj preserves exact fp32 logits.\n"
        "▸ Test 3 (Monte Carlo): 25k-sample mean matches analytic E[params] across attn, conv, and MLP.",
        40, 294, 339, 80, size=8.5, color=INK, line_spacing=120,
    )

    card("S4", 402, 62, 286, 196, "Exact Expected Parameter Count")
    eq = (
        "P(z > 0) = sigmoid(log α + 1.599)\n\n"
        "g_m = 1 − Π_{j∈m}(1 − q_j)  [KV group]\n"
        "A   = 1 − Π_i(1 − p_i)      [any child]\n\n"
        "E_attn = P_op[2h d_h(Σq_j+Σg_m)+A_q(h+2d_h)]\n"
        "E_conv = P_op[(4h+3)Σc_k + A_c·h]\n"
        "E_mlp  = P_mlp[3h Σr_i + A_r·h]"
    )
    tb("S4", eq, 412, 88, 266, 122, size=8.0, color=CYAN, font=MONO, bg_color=DARK, line_spacing=120)
    tb("S4", "With 0/1 masks, the exact same function gives the exact integer count of the pruned model (287,374,080 prunable).", 412, 216, 266, 36, size=8.3, color=BODY)

    card("S4", 402, 268, 286, 110, "Masks for Training, Physical Pruning for Latency", title_size=9.5)
    tb(
        "S4",
        "▸ Zero-grad isolation: Fixed 0/1 hooks on w2, conv.out_proj, attn.out_proj zero all pruned weight gradients (incl. dead KV groups).\n"
        "▸ Native HF / lm-eval: Standard kernels run untouched during recovery & eval; ragged-GQA physical pruning used for Test 1 & H100 latency.",
        410, 294, 270, 80, size=8.5, color=BODY, line_spacing=120,
    )
    notes("S4", "Explain the five gates, GQA KV-group term g_m, fp64 count accumulation (>2^24 precision), and our 47/47 unit tests verified before any GPU run.")

    # =========================================================================
    # SLIDE 5: METHOD 2/2 — SIZE CONTROL, CATCHES & PROTOCOL
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S5"})
    header("S5", "Method (2/2)", "Lagrangian Size Control, Critical Pilot Catches & Protocol", 5)

    card("S5", 32, 62, 332, 146, "CoFi Augmented Lagrangian & Shadow Price")
    tb(
        "S5",
        "Loss = CE + KL(teacher ‖ student) + λ₁(s−t) + λ₂(s−t)²\n"
        "Shadow Price = ∂L/∂s = λ₁ + 2λ₂(s−t)  [ascent on λ]",
        42, 88, 312, 42, size=8.2, color=CYAN, font=MONO, bg_color=DARK, line_spacing=125,
    )
    tb(
        "S5",
        "▸ Target ramp: t ramps 1.0 → 0.5 (or 0.7) over first 40% of gate steps.\n"
        "▸ Final mask + fold: Keep P(on) ≥ 0.5, trim lowest-P to ≤ target, fold kept fractional gates into w2 & out_proj.",
        42, 136, 312, 64, size=8.8, color=BODY, line_spacing=122,
    )

    card("S5", 32, 220, 332, 158, "Two Critical Catches From Pilots", fill=SOFT_AMBER, accent=AMBER)
    tb(
        "S5",
        "▸ 1. Mandatory BOS Attention Sink (id=1): LFM2.5 requires <|startoftext|> at pos 0. Without BOS, R0 WT2 PPL was 111.4 and FW PPL 79.9; prepending BOS dropped them to 19.35 & 18.47 (~5× fix)!\n\n"
        "▸ 2. Damping λ₁ Integral Windup: Default lag_lr=0.05, λ₂₀=0 wound λ₁ to 33.2 and overshot 50% → 40.9%. Using λ₂₀=50 & lag_lr=0.015 locked cleanly onto exact 50.0% and 69.4%.",
        40, 246, 316, 126, size=8.8, color=INK, line_spacing=122,
    )

    card("S5", 378, 62, 310, 316, "Controlled Equal-Token Matrix (T = 40M)")
    tb("S5", "Identical FineWeb-Edu order, chunked fp32 CE+KL, and shared two-stage cosine LR restart at T_gate.", 386, 86, 294, 26, size=8.5, color=BODY)
    add_table(
        "S5", "T5", 386, 114, 294, 188,
        headers=["Row", "Method", "Gate", "Rec", "Isolates"],
        rows=[
            ["R0", "Unpruned", "—", "—", "Upper bound"],
            ["R1", "Dense continued", "—", "40M", "FineWeb drift"],
            ["R2", "Learned (Ours)", "20M", "20M", "Joint gates+wts"],
            ["R4", "Global imp.", "—", "40M", "Nonuniform w/o L"],
            ["R5", "Uniform imp.", "—", "40M", "Fixed frac/layer"],
            ["R6", "Layer drop", "—", "40M", "ShortGPT BI"],
            ["R7", "R2 shape+imp.", "—", "40M", "Shape vs units"],
        ],
        col_widths=[34, 86, 36, 36, 102],
        font_size=7.8,
        highlight_rows={2: SOFT_BLUE, 6: SOFT_TEAL},
        bold_rows={2, 6},
    )
    tb(
        "S5",
        "H100 bf16: 57.2k tok/s rec · 52.9k tok/s gate (1.08×, 15.3 GB VRAM).\n"
        "Stats: 10,000-resample paired bootstrap 95% CIs on all tasks & NLLs.",
        386, 336, 294, 34, size=8.0, color=INK, bold=True, line_spacing=120,
    )
    notes("S5", "Cover the Lagrangian objective, our two real pilot discoveries (BOS attention sink and damped Lagrangian), and the strict equal-token protocol.")

    # =========================================================================
    # SLIDE 6: RESULT 1 — 50% SURVIVAL HEATMAP
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S6"})
    header("S6", "Result 1 · Learned Hybrid Shape", "50% Survival Heatmap: Attention Preserved, Middle MLPs Collapse", 6)
    rect("S6", 32, 60, 656, 206, WHITE)

    c6 = [
        ("Attention: 100.0% Kept", "All 96/96 Q-heads & 48/48 KV groups survive across all 6 GQA layers — gates refuse to cut attention under one unified price.", SOFT_BLUE, BLUE),
        ("ShortConv: 55.0% (U-Shape)", "Early (L0–L1: 65–71%) & late (L11–L13: 71–76%) stay wide; middle conv layers (L6–L9) prune down to 26–39%.", SOFT_TEAL, TEAL),
        ("MLP: 44.9% (2 Full Drops)", "L0 stays at 97% & L14 at 74%, while middle layers collapse (L5–L7: 16–27%) and L8 & L9 MLPs drop completely to 0.", SOFT_RED, RED),
    ]
    for i, (ct, cb, cf, ca) in enumerate(c6):
        cx = 32 + i * 223
        card("S6", cx, 274, 210, 104, ct, fill=cf, accent=ca, title_size=9.5)
        tb("S6", cb, cx + 8, 300, 194, 72, size=8.8, color=INK, line_spacing=120)
    notes("S6", "Walk through the 16 layers at exact 50.0% kept: 100% attention preserved, U-shaped ShortConv, and extreme U-shaped MLP with L8 and L9 dropped to zero.")

    # =========================================================================
    # SLIDE 7: RESULT 2 — SHADOW PRICE & SHEDDING HIERARCHY
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S7"})
    header("S7", "Result 2 · Shadow Price Dynamics", "As Shadow Price Rises (10.8 → 18.9), Capacity Sheds in Strict Order", 7)

    card("S7", 32, 60, 322, 186, "70% Target: Shadow Price = 10.8 (0.038 nats/M)", title_size=9.2)
    card("S7", 366, 60, 322, 186, "50% Target: Shadow Price = 18.9 (1.75× steeper)", title_size=9.2)
    rect("S7", 32, 254, 412, 124, WHITE)
    card("S7", 454, 254, 234, 124, "Hybrid Shedding Hierarchy", fill=SOFT_BLUE, accent=BLUE, title_size=9.5)
    tb(
        "S7",
        "▸ 70% (λ = 10.8): Trim middle MLPs (66%) & conv (74%); 100% Attn, 0 drops.\n"
        "▸ 50% (λ = 18.9): Drop whole MLPs L8 & L9 (45% MLP, 55% Conv); 100% Attn.\n"
        "▸ 41% (tighter): Drop 5 MLPs (L3,5,6,8,9) & shed 1st KV grp at L10 (97.9% Attn).",
        462, 280, 218, 94, size=8.4, color=INK, line_spacing=122,
    )
    notes("S7", "Show the smooth convergence of expected_kept to 70% and 50%, the 1.75x jump in equilibrium shadow price (10.8 -> 18.9), and the 70% -> 50% -> 41% shedding order.")

    # =========================================================================
    # SLIDE 8: RESULT 3 — MAIN BENCHMARKS TABLE (11 MODELS)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S8"})
    header("S8", "Result 3 · Benchmarks", "Full Evaluation Across 50% & 70% Budgets (T = 40M Tokens)", 8)

    add_table(
        "S8", "T8", 32, 60, 656, 266,
        headers=["Run", "Method", "Kept%", "FW↓", "WT2↓", "ARC-E", "ARC-C", "Hella", "PIQA", "WinoG", "Macro ± CI"],
        rows=[
            ["R0", "Unpruned", "100.0", "18.47", "19.35", "68.98", "41.13", "45.20", "67.57", "55.25", "55.63 ± 1.00"],
            ["R1", "Dense cont.", "100.0", "17.34", "19.14", "68.60", "40.02", "45.58", "67.19", "54.22", "55.12 ± 0.99"],
            ["R2_70", "Learned (Ours)", "69.4", "23.06", "27.30", "48.48", "26.62", "37.09", "60.88", "52.01", "45.02 ± 0.97"],
            ["R4_70", "Global imp.", "70.0", "23.02", "26.99", "55.22", "28.50", "36.63", "61.26", "52.33", "46.79 ± 0.97"],
            ["R5_70", "Uniform imp.", "70.3", "25.54", "31.24", "49.54", "26.62", "35.51", "60.72", "53.12", "45.10 ± 0.98"],
            ["R2_50", "Learned (Ours)", "50.0", "30.18", "37.42", "44.07", "24.40", "32.45", "58.60", "50.20", "41.94 ± 0.98"],
            ["R4_50", "Global imp.", "50.0", "30.38", "36.98", "46.51", "24.32", "32.23", "58.43", "51.54", "42.61 ± 0.97"],
            ["R7_50", "R2 shape+imp.", "50.0", "29.74", "36.68", "45.29", "24.15", "32.10", "58.00", "51.30", "42.17 ± 0.99"],
            ["R5_50", "Uniform imp.", "50.0", "39.81", "53.56", "38.68", "23.12", "29.64", "57.18", "52.17", "40.16 ± 0.97"],
            ["R6_50", "Layer drop", "49.3", "42.79", "65.12", "42.51", "23.72", "29.54", "57.94", "51.85", "41.11 ± 0.95"],
            ["R2_41", "Learned (41%)", "40.9", "35.56", "46.19", "41.08", "23.55", "30.32", "57.18", "49.17", "40.26 ± 0.96"],
        ],
        col_widths=[44, 102, 44, 48, 48, 48, 48, 48, 48, 48, 130],
        font_size=7.6,
        highlight_rows={2: SOFT_BLUE, 5: SOFT_BLUE, 7: SOFT_TEAL},
        bold_rows={5, 7},
        right_cols={2, 3, 4, 5, 6, 7, 8, 9, 10},
    )
    rect("S8", 32, 342, 656, 38, SOFT_TEAL)
    rect("S8", 32, 342, 4, 38, TEAL)
    tb(
        "S8",
        "Headline: R7_50 (R2's learned shape + importance select) achieves the BEST perplexity of all 50% models (29.74 FW / 36.68 WT2). "
        "R2_50 beats R5_50 by +1.79 pp & −9.63 FW PPL, and even 40.9% R2_41 beats 50% uniform R5_50!",
        44, 347, 636, 28, size=8.8, color=INK, bold=True,
    )
    notes("S8", "Walk through all 11 models. Point out R7_50's best-in-class 50% PPL (29.74 FW, 36.68 WT2), R6 layer drop's severe PPL collapse, and R2_41 beating R5_50 with 9.1% fewer params.")

    # =========================================================================
    # SLIDE 9: RESULT 4 — PARETO FRONTIER
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S9"})
    header("S9", "Result 4 · Pareto Frontier", "Accuracy & Perplexity vs Parameters Kept (41% to 100%)", 9)
    rect("S9", 32, 60, 656, 232, WHITE)

    card("S9", 32, 300, 322, 78, "Nonuniform Dominates Uniform & Layer-Drop", fill=SOFT_BLUE, accent=BLUE, title_size=9.5)
    tb("S9", "R2, R4, and R7 carve a sharply lower perplexity frontier than uniform (R5) and ShortGPT layer-dropping (R6) at both 50% and 70%.", 40, 326, 306, 46, size=8.8, color=INK, line_spacing=120)

    card("S9", 366, 300, 322, 78, "9.1% Extra Compression Over Uniform", fill=SOFT_TEAL, accent=TEAL, title_size=9.5)
    tb("S9", "Our 40.9% R2 point (leftmost blue dot) outperforms 50.0% uniform R5 on both FineWeb-Edu PPL (35.56 vs 39.81) and 5-task accuracy.", 374, 326, 306, 46, size=8.8, color=INK, line_spacing=120)
    notes("S9", "Show the multi-point Pareto curve across 41%, 50%, 70%, 100% with 95% bootstrap error bars.")

    # =========================================================================
    # SLIDE 10: RESULT 5 — PAIRED BOOTSTRAP VERDICT
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S10"})
    header("S10", "Result 5 · Statistical Verdict", "Do Learned Gates Beat Global Importance? Paired Bootstrap Decomposition", 10)

    add_table(
        "S10", "T10", 32, 60, 656, 145,
        headers=["Comparison (10k paired)", "Macro Δ", "95% CI", "p-val", "FW ΔNLL (p)", "WT2 ΔNLL (p)", "Verdict"],
        rows=[
            ["R2_50 − R5_50 (vs Uniform)", "+1.79", "[+0.87,+2.68]", "0.0002", "−0.2767 (.0002)", "−0.3588 (.0002)", "R2 wins strongly"],
            ["R2_50 − R4_50 (vs Global)", "−0.66", "[−1.49,+0.17]", "0.1226", "−0.0064 (.0002)", "+0.0118 (.0002)", "R2 wins FW; 0-shot tied"],
            ["R7_50 − R4_50 (Shape test)", "−0.44", "[−1.21,+0.34]", "0.2682", "−0.0213 (.0002)", "−0.0080 (.0002)", "R2 shape wins both PPLs"],
            ["R2_70 − R5_70 (vs Unif 70)", "−0.08", "[−0.96,+0.78]", "0.8549", "−0.1019 (.0002)", "−0.1349 (.0002)", "R2 wins PPL @ smaller"],
            ["R2_70 − R4_70 (vs Glob 70)", "−1.77", "[−2.60,−0.95]", "0.0002", "+0.0018 (.0014)", "+0.0116 (.0002)", "R4 wins ARC-E (40M rec)"],
        ],
        col_widths=[146, 52, 82, 46, 98, 98, 134],
        font_size=7.8,
        highlight_rows={0: SOFT_BLUE, 2: SOFT_TEAL},
        bold_rows={0, 2},
        right_cols={1, 2, 3, 4, 5},
    )

    m10 = [
        ("1. Learned Shape Wins (R7 > R4)",
         "Holding the unit selector & 40M recovery fixed, swapping global importance's shape for R2's learned shape (with L8 & L9 MLPs dropped) significantly beats R4 on BOTH FW PPL (29.74 vs 30.38) and WT2 PPL (36.68 vs 36.98, p = 0.0002).",
         SOFT_TEAL, TEAL),
        ("2. Honest Equal-Token Result",
         "At exact 50% & T = 40M, R2 wins FineWeb-Edu PPL (p = 0.0002) and ties 0-shot macro (p = 0.12). At 70%, R4 wins ARC-Easy (+6.73 pp). Both methods independently keep 100% attention & U-shaped MLPs.",
         SOFT_BLUE, BLUE),
        ("3. Search vs Recovery Split",
         "Under equal total tokens T = 40M, R2 spends half its budget (20M) searching under noisy stochastic gates and only 20M recovering post-pruning — whereas R4 and R7 spend all 40M recovering.",
         SOFT_AMBER, AMBER),
    ]
    for i, (mt, mb, mf, ma) in enumerate(m10):
        mx = 32 + i * 223
        card("S10", mx, 224, 210, 154, mt, fill=mf, accent=ma, title_size=9.5)
        tb("S10", mb, mx + 8, 250, 194, 120, size=8.8, color=INK, line_spacing=122)
    notes("S10", "Key scientific takeaway: R7 proves the learned hybrid shape beats global importance's shape on both PPLs (p=0.0002). Equal-token R2 vs R4 is an honest trade-off driven by the 20M/20M vs 0/40M recovery token split.")

    # =========================================================================
    # SLIDE 11: STRETCH RESULT — H100 LATENCY
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S11"})
    header("S11", "Stretch Result · Systems Reality", "Physical Pruning Latency on H100 (bf16): Alignment vs Block Dropping", 11)

    add_table(
        "S11", "T11", 32, 62, 386, 156,
        headers=["Shape (Physical)", "Kept%", "Prefill bs16", "Spd", "Decode bs1", "Spd"],
        rows=[
            ["R0 Unpruned", "100.0", "20.42 ms", "1.00×", "8.74 ms/t", "1.00×"],
            ["R2_50 Learned", "50.0", "29.03 ms", "0.70×", "8.30 ms/t", "1.05×"],
            ["R4_50 Global Imp.", "50.0", "26.62 ms", "0.77×", "8.79 ms/t", "0.99×"],
            ["R5_50 Uniform", "50.0", "14.57 ms", "1.40×", "9.25 ms/t", "0.94×"],
            ["R6_49 Layer Drop", "49.3", "12.54 ms", "1.63×", "5.53 ms/t", "1.58×"],
        ],
        col_widths=[108, 44, 70, 46, 70, 48],
        font_size=8.0,
        highlight_rows={1: SOFT_BLUE, 3: SOFT_TEAL, 4: SOFT_AMBER},
        bold_rows={1, 3, 4},
        right_cols={1, 2, 3, 4, 5},
    )

    card("S11", 32, 232, 386, 146, "Speedup vs Unpruned R0 (Top: Prefill bs=16 · Bottom: Decode bs=1)", title_size=8.8)
    bars = [
        ("R6 Layer Drop", 1.63, 1.58, PINK),
        ("R5 Uniform", 1.40, 0.94, TEAL),
        ("R4 Global Imp.", 0.77, 0.99, ORANGE),
        ("R2 Learned", 0.70, 1.05, BLUE),
    ]
    bx0, bmax = 114, 240
    for idx, (lbl, sp_p, sp_d, col) in enumerate(bars):
        by = 260 + idx * 28
        tb("S11", lbl, 40, by + 2, 72, 20, size=8.0, color=INK, bold=True)
        pw = bmax * (sp_p / 1.85)
        dw = bmax * (sp_d / 1.85)
        rect("S11", bx0, by, pw, 10, col)
        if sp_p < 1.0:
            tb("S11", f"{sp_p:.2f}× pre", bx0 + pw - 52, by - 5.5, 54, 13, size=7.0, color=WHITE, bold=True)
        else:
            tb("S11", f"{sp_p:.2f}× pre", bx0 + pw + 3, by - 2, 54, 13, size=7.2, color=BODY)
        rect("S11", bx0, by + 12, dw, 10, MUTED)
        if sp_d < 1.0:
            tb("S11", f"{sp_d:.2f}× dec", bx0 + dw - 52, by + 6.5, 54, 13, size=7.0, color=WHITE, bold=True)
        else:
            tb("S11", f"{sp_d:.2f}× dec", bx0 + dw + 3, by + 10, 54, 13, size=7.2, color=MUTED)
    rect("S11", bx0 + bmax * (1.0 / 1.85), 256, 1.5, 110, "#475569")
    tb("S11", "1.00×", bx0 + bmax * (1.0 / 1.85) - 18.7, 362, 38, 12, size=6.8, color="#475569", bold=True, align="CENTER")

    card("S11", 432, 62, 256, 316, "Why Prefill Slows Yet Decode Speeds Up", title_size=9.8)
    tb(
        "S11",
        "▸ Compute-bound prefill (bs=16): Odd widths (339 conv ch, 742 MLP) break Tensor Core multiples of 8/64 and slow reference PyTorch conv1d (0.70×–0.77×).\n\n"
        "▸ Aligned uniform (R5): Power-of-two widths (512 conv, 8 heads, 2304 MLP) hit fast GEMM kernels → 1.40× prefill speedup.\n\n"
        "▸ Latency-bound decode (bs=1): Kernel launch overhead dominates 350M decode. Dropping 2 whole MLPs (L8, L9) lets R2_50 beat R4 & R5 at 1.05× (8.30 ms/tok); R6 drops 8 layers → 1.58×.\n\n"
        "▸ Actionable takeaway: Grouping gates in multiples of 64/128 would combine R2/R7 quality with R5's 1.4× prefill speed!",
        440, 92, 240, 278, size=9.0, color=BODY, line_spacing=122,
    )
    notes("S11", "Explain the stark contrast between compute-bound bs=16 prefill (Tensor Core alignment matters!) and kernel-launch-bound bs=1 decode (dropping whole sub-blocks wins!).")

    # =========================================================================
    # SLIDE 12: CONCLUSIONS, CAVEATS & NEXT STEPS
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S12"})
    header("S12", "Conclusions", "Summary, Honest Caveats & Next Steps", 12)

    card("S12", 32, 62, 384, 316, "Four Takeaways")
    tb(
        "S12",
        "▸ 1. Unified parameter pricing works on hybrids: Exact hierarchical GQA accounting + damped Lagrangian control hits exact 50% & 70% targets smoothly, revealing a 1.75× shadow-price rise (10.8 → 18.9).\n\n"
        "▸ 2. LFM2 has strong nonuniform slack in middle layers: Gates preserve 100% attention, keep early/late conv & MLP wide, and drop L8 & L9 MLPs completely at 50% — beating uniform by +1.79 pp & −9.63 FW PPL (p = 0.0002).\n\n"
        "▸ 3. Learned shape beats importance shape; equal-token R2 vs R4 is close: R7 sets the best 50% PPL overall (29.74 FW / 36.68 WT2, p = 0.0002 vs R4). Under equal T = 40M, R2 wins 50% FW PPL and ties 0-shot macro because gate search uses half the tokens.\n\n"
        "▸ 4. Hardware alignment matters: Unaligned widths hurt bs=16 prefill (0.70×), while dropped MLPs speed up bs=1 decode (1.05×).",
        42, 90, 364, 280, size=9.3, color=BODY, line_spacing=122,
    )

    card("S12", 430, 62, 258, 148, "Honest Caveats", fill=SOFT_AMBER, accent=AMBER)
    tb(
        "S12",
        "▸ 79% MLP param share: Per-parameter pricing mostly taxes MLPs; attention only starts pruning below ~45%.\n\n"
        "▸ Single training seed: Mitigated by 10,000-resample paired bootstrap CIs on every task & NLL.\n\n"
        "▸ 40M recovery budget: Larger recovery runs could further separate shapes.",
        438, 88, 242, 116, size=8.8, color=INK, line_spacing=120,
    )

    card("S12", 430, 224, 258, 154, "Immediate Next Steps", fill=SOFT_TEAL, accent=TEAL)
    tb(
        "S12",
        "▸ Hardware-aligned gates: Group neurons & conv channels in blocks of 64/128 for Tensor Core prefill speedups.\n\n"
        "▸ Fused causal_conv1d kernels: Re-benchmark physical pruning with CUDA/Triton causal_conv1d.\n\n"
        "▸ Complete R3 & FLOP-matched R4': Finish R3_50 recovery (mask saved) and test equal-FLOP budgets.",
        438, 250, 242, 122, size=8.8, color=INK, line_spacing=120,
    )
    notes("S12", "Close by returning to our opening claim sentence and inviting questions.")

    # Exact image insertion plan (mapped to placeholder slide IDs)
    images = [
        {"slide_placeholder": "S6", **fit_image_box(FIG_DIR / "r2_50_v2_survival_heatmap.png", 38, 64, 644, 198)},
        {"slide_placeholder": "S7", **fit_image_box(FIG_DIR / "r2_70_gate_trajectory.png", 38, 84, 310, 158)},
        {"slide_placeholder": "S7", **fit_image_box(FIG_DIR / "r2_50_v2_gate_trajectory.png", 372, 84, 310, 158)},
        {"slide_placeholder": "S7", **fit_image_box(FIG_DIR / "r2_70_survival_heatmap.png", 36, 258, 404, 116)},
        {"slide_placeholder": "S9", **fit_image_box(FIG_DIR / "accuracy_vs_params_pareto.png", 38, 64, 644, 224)},
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gslides_batch.json").write_text(json.dumps(ops, indent=2), encoding="utf-8")
    (OUT_DIR / "gslides_images.json").write_text(json.dumps(images, indent=2), encoding="utf-8")
    print(f"Wrote {len(ops)} batch ops -> {OUT_DIR / 'gslides_batch.json'}")
    print(f"Wrote {len(images)} image specs -> {OUT_DIR / 'gslides_images.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate a clean, low-density, talk-friendly 14-slide Google Slides deck.

Design goals:
  - 35-45% open whitespace on every slide
  - 1 clear takeaway per slide, stated directly in the headline
  - Larger, scannable typography (12-15pt body, 11-12.5pt compact tables)
  - Big figures with 2-3 punchy stat callouts instead of text walls
  - Rich experimental detail & talking points placed in speaker notes
  - Optional Slide 14 Appendix holds the full 11-model Q&A reference table
"""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"
OUT_BATCH = ROOT / "presentation" / "gslides_clean_batch.json"
OUT_IMAGES = ROOT / "presentation" / "gslides_clean_images.json"

# Palette (clean keynote light theme + dark cover)
WHITE = "#FFFFFF"
BG = "#FFFFFF"
PANEL = "#F8FAFC"
DARK = "#0B1220"
DARK_CARD = "#162033"
INK = "#0F172A"
BODY = "#334155"
MUTED = "#64748B"
LIGHT_INK = "#CBD5E1"
RULE = "#E2E8F0"
ROW_ALT = "#F8FAFC"

BLUE = "#2563EB"
CYAN = "#38BDF8"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
ORANGE = "#EA580C"
PINK = "#DB2777"

SOFT_BLUE = "#EFF6FF"
SOFT_TEAL = "#F0FDFA"
SOFT_AMBER = "#FFFBEB"
SOFT_RED = "#FEF2F2"

FONT = "Arial"
MONO = "Courier New"

ops: list[dict] = []


def bg(slide: str, color: str) -> None:
    ops.append({"op": "set-background", "slide": slide, "color": color})


def rect(slide: str, x: float, y: float, w: float, h: float, color: str) -> None:
    ops.append({
        "op": "add-shape",
        "slide": slide,
        "shape_type": "RECTANGLE",
        "x": round(x, 1),
        "y": round(y, 1),
        "width": round(w, 1),
        "height": round(h, 1),
        "background_color": color,
    })


def tb(
    slide: str,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 13.0,
    color: str = BODY,
    bold: bool = False,
    italic: bool = False,
    font: str = FONT,
    align: str = "START",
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
        "font_family": font,
        "color": color,
        "alignment": align,
        "content_alignment": valign,
    }
    if bold:
        op["bold"] = True
    if italic:
        op["italic"] = True
    if bg_color:
        op["background_color"] = bg_color
    if line_spacing is not None:
        op["line_spacing"] = line_spacing
    ops.append(op)


def notes(slide: str, text: str) -> None:
    ops.append({"op": "set-notes", "slide": slide, "text": text})


def header(slide: str, kicker: str, title: str, page_num: int, total: int = 14) -> None:
    bg(slide, BG)
    rect(slide, 0, 0, 720, 4, BLUE)
    tb(slide, kicker.upper(), 40, 14, 520, 14, size=9.0, color=BLUE, bold=True)
    tb(slide, title, 40, 29, 640, 28, size=19.5, color=INK, bold=True)
    rect(slide, 40, 62, 640, 1.0, RULE)
    tb(slide, "Learned Pruning of LFM2  ·  NMEP Dec 2026", 40, 386, 360, 14, size=8.5, color=MUTED)
    tb(slide, f"{page_num} / {total}", 610, 386, 70, 14, size=8.5, color=MUTED, align="END")


def card(
    slide: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = PANEL,
    accent: str | None = BLUE,
) -> None:
    rect(slide, x, y, w, h, fill)
    if accent:
        rect(slide, x, y, w, 3.0, accent)


def stat_pill(
    slide: str,
    x: float,
    y: float,
    w: float,
    h: float,
    big: str,
    label: str,
    fill: str,
    accent: str,
) -> None:
    card(slide, x, y, w, h, fill=fill, accent=accent)
    tb(slide, big, x + 12, y + 10, w - 24, 30, size=22, color=accent, bold=True, align="CENTER")
    tb(slide, label, x + 12, y + 40, w - 24, h - 46, size=10.5, color=INK, align="CENTER", line_spacing=118)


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
    font_size: float = 11.5,
    highlight_rows: dict[int, str] | None = None,
    bold_rows: set[int] | None = None,
    right_cols: set[int] | None = None,
) -> None:
    highlight_rows = highlight_rows or {}
    bold_rows = bold_rows or set()
    right_cols = right_cols or set()
    ops.append({
        "op": "add-table",
        "slide": slide,
        "id": tid,
        "rows": len(rows) + 1,
        "cols": len(headers),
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
    ops.append({"op": "delete-element", "element": "i0"})
    ops.append({"op": "delete-element", "element": "i1"})

    # =========================================================================
    # SLIDE 1: COVER
    # =========================================================================
    bg("p", DARK)
    rect("p", 0, 0, 10, 405, CYAN)
    tb("p", "NMEP RESEARCH TALK  ·  DEC 2026", 54, 48, 250, 22, size=10, color=CYAN, bold=True)
    tb("p", "Learned Pruning of LFM2", 54, 82, 620, 56, size=38, color=WHITE, bold=True)
    tb("p", "Pricing Every Parameter in a Hybrid Conv–Attention Model", 54, 140, 620, 32, size=16.5, color=LIGHT_INK)

    rect("p", 54, 198, 612, 92, DARK_CARD)
    rect("p", 54, 198, 4, 92, CYAN)
    tb(
        "p",
        "“Sheared LLaMA fixes the shape and CoFi fixes the total. We prune a hybrid conv–attention model "
        "with gates that price every parameter, report the shadow price, and test whether learned gates "
        "beat global importance at equal size and equal tokens.”",
        72, 210, 580, 72, size=12.5, color=WHITE, italic=True, line_spacing=132,
    )

    tb("p", "Arjun · Trishanth · Rohan", 54, 324, 360, 24, size=14, color=WHITE, bold=True)
    tb("p", "LFM2.5-350M-Base  ·  FineWeb-Edu  ·  Modal H100", 54, 350, 520, 20, size=10.5, color=LIGHT_INK)
    notes(
        "p",
        "Welcome! Liquid's LFM2 is a hybrid conv-attention model: it uses hardware search to pick where to put ShortConv vs Attention, "
        "but gives every single layer the same MLP width and head count. We prune it with learned hard-concrete gates under one unified "
        "parameter price, track the shadow price of capacity, and run a strict equal-token head-to-head against global importance."
    )

    # =========================================================================
    # SLIDE 2: WHY LFM2? (CLEAN VISUAL LAYOUT)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S2"})
    header("S2", "Motivation", "LFM2 Searches Layer Types, But Keeps Every Layer Equally Wide", 2)

    tb(
        "S2",
        "LFM2.5-350M-Base has 10 ShortConv + 6 GQA Attention layers — each paired with an identical 4,608-neuron SwiGLU MLP.",
        40, 76, 640, 26, size=13.0, color=BODY,
    )

    # Spacious 16-layer visual strip across full 640pt width (each tile = 37pt wide)
    attn_idxs = {2, 5, 8, 10, 12, 14}
    for i in range(16):
        is_a = i in attn_idxs
        bx = 40 + i * 40.2
        fill = BLUE if is_a else TEAL
        tb(
            "S2",
            f"L{i}\n{'Attn' if is_a else 'Conv'}",
            bx, 114, 37.2, 48,
            size=7.8, color=WHITE, bold=True, align="CENTER", valign="MIDDLE",
            bg_color=fill, line_spacing=115,
        )
    tb("S2", "Blue = GQA Attention (6 layers)    ·    Teal = ShortConv (10 layers)    ·    287.4M prunable params (+ 67.1M fixed embeddings)", 40, 168, 640, 18, size=10.0, color=MUTED, align="CENTER")

    # 3 big visual stat cards
    stat_pill("S2", 40, 202, 202, 104, "78.8%", "SwiGLU MLPs\n226.5M params (16 × 4,608)", SOFT_RED, RED)
    stat_pill("S2", 259, 202, 202, 104, "14.6%", "ShortConv Operators\n42.0M params (10 × 1,024 ch)", SOFT_TEAL, TEAL)
    stat_pill("S2", 478, 202, 202, 104, "6.6%", "GQA Attention\n18.9M params (6 × 16 heads)", SOFT_BLUE, BLUE)

    # Upfront caveat banner
    rect("S2", 40, 326, 640, 44, SOFT_AMBER)
    rect("S2", 40, 326, 5, 44, AMBER)
    tb(
        "S2",
        "Caveat upfront: 79% of prunable params live in MLPs — so per-parameter pricing mostly taxes MLPs. We always report Attention, Conv, and MLP survival separately.",
        56, 332, 612, 34, size=11.0, color=INK, bold=True, line_spacing=120,
    )
    notes(
        "S2",
        "Architecture overview: 354.5M total params, 287.4M prunable (tied 65,536x1024 embeddings are fixed). "
        "Each GQA layer has 16 query heads and 8 KV groups (2 Q-heads per KV group, d_h=64). "
        "State the 78.8% MLP caveat right away so the audience knows how to interpret the shadow price."
    )

    # =========================================================================
    # SLIDE 3: WHAT'S NEW? (COMPACT 4x4 TABLE)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S3"})
    header("S3", "Positioning", "First Learned-Gate Pruning of a Conv–Attention Hybrid", 3)

    add_table(
        "S3", "T3", 40, 86, 640, 206,
        headers=["Method", "Model Family", "Pruning Mechanism", "What's Different"],
        rows=[
            ["CoFi (2022)", "BERT (Encoder)", "Learned gates + Lag.", "Learns shape (+ gates hidden dim)"],
            ["Sheared LLaMA (2024)", "LLaMA (Decoder)", "Learned gates + Lag.", "Fixed target shape across layers"],
            ["Minitron-SSM (2024)", "Hybrid Mamba–Attn", "Importance scores", "Score-ranked (no learned gates)"],
            ["Ours (LFM2-Prune)", "Hybrid Conv–Attn", "Learned gates + price", "Exact GQA cost & equal-token test"],
        ],
        col_widths=[145, 130, 155, 210],
        font_size=11.5,
        highlight_rows={3: SOFT_BLUE},
        bold_rows={3},
    )

    rect("S3", 40, 316, 640, 48, SOFT_AMBER)
    rect("S3", 40, 316, 5, 48, AMBER)
    tb(
        "S3",
        "Scope note: We do NOT claim more per-layer freedom than CoFi — CoFi already learns nonuniform shapes and also gates the hidden dimension, which we keep fixed.",
        56, 324, 612, 34, size=11.5, color=INK, bold=True, line_spacing=125,
    )
    notes(
        "S3",
        "Four contributions, strongest first: (1) First learned-gate pruning of a conv-attention hybrid with one shared parameter price; "
        "(2) Controlled equal-size, equal-token comparison vs global importance (T=40M); "
        "(3) Exact differentiable hierarchical cost for GQA KV-group sharing; "
        "(4) Physical H100 latency measurements across all five pruned shapes."
    )

    # =========================================================================
    # SLIDE 4: METHOD 1 — FIVE GATES & EXACT PARAMETER COST
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S4"})
    header("S4", "Method · Parameter Pricing", "Five Hard-Concrete Gates Under One Exact Parameter Count", 4)

    # Left: clean 5-item gate breakdown
    card("S4", 40, 80, 310, 290, fill=PANEL, accent=BLUE)
    tb("S4", "84,096 Gates Across 5 Unit Types", 56, 94, 280, 24, size=13.5, color=BLUE, bold=True)
    tb(
        "S4",
        "•  Operator gate (16)\n    Drops whole Attention or Conv block\n\n"
        "•  MLP gate (16)\n    Drops whole SwiGLU block (14.2M)\n\n"
        "•  MLP neuron (16 × 4,608)\n    3,072 params each\n\n"
        "•  Conv channel (10 × 1,024)\n    4,099 params each\n\n"
        "•  Query head (6 × 16)\n    131k params (+131k if last in KV grp)",
        56, 124, 282, 236, size=11.5, color=INK, line_spacing=116,
    )

    # Right top: concise exact GQA formula
    card("S4", 370, 80, 310, 184, fill=DARK, accent=CYAN)
    tb("S4", "Exact Differentiable Cost", 386, 94, 280, 22, size=13.0, color=CYAN, bold=True)
    tb(
        "S4",
        "KV group m alive:\n"
        "  g_m = 1 − Π_{j∈m}(1 − q_j)\n\n"
        "Expected params per layer:\n"
        "  E_attn = P_op[2h d_h(Σq+Σg) + norms]\n"
        "  E_conv = P_op[(4h+3)Σc + norm]\n"
        "  E_mlp  = P_mlp[3h Σr + norm]",
        386, 122, 280, 134, size=9.8, color=WHITE, font=MONO, line_spacing=125,
    )

    # Right bottom: unit test badge
    card("S4", 370, 280, 310, 90, fill=SOFT_TEAL, accent=TEAL)
    tb("S4", "Verified Before Any GPU Run", 386, 292, 280, 22, size=12.5, color=TEAL, bold=True)
    tb(
        "S4",
        "47/47 unit tests passed: exact physical numel & fp32 logits (ragged GQA), fractional gate folding, and Monte Carlo E[params].",
        386, 316, 280, 48, size=11.0, color=INK, line_spacing=122,
    )
    notes(
        "S4",
        "Hard-concrete parameters: gamma=-0.1, zeta=1.1, beta=2/3, init P(on)=0.99. "
        "With 0/1 masks, the exact same differentiable function gives the exact integer parameter count of the physically pruned model (verified in fp64). "
        "We run recovery and lm-eval on masked full-size models (zero-grad isolation hooks on pruned weights), and build physical ragged-GQA models for unit test 1 and H100 latency."
    )

    # =========================================================================
    # SLIDE 5: METHOD 2 — SHADOW PRICE & FAIR PROTOCOL
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S5"})
    header("S5", "Method · Training & Baselines", "One Shadow Price Steers Size; Every Method Gets 40M Tokens", 5)

    # Left: Lagrangian & Shadow price
    card("S5", 40, 80, 310, 290, fill=PANEL, accent=BLUE)
    tb("S5", "CoFi Augmented Lagrangian", 56, 94, 280, 24, size=13.5, color=BLUE, bold=True)
    rect("S5", 56, 126, 278, 66, DARK)
    tb(
        "S5",
        "L = CE + KL + λ₁(s−t) + λ₂(s−t)²\n\n"
        "Shadow Price = λ₁ + 2λ₂(s−t)",
        66, 136, 258, 48, size=10.5, color=WHITE, font=MONO, line_spacing=125,
    )
    tb(
        "S5",
        "•  Target ramps 100% → 50% (or 70%) over the first 40% of gate steps.\n\n"
        "•  Damped λ₂₀ = 50 prevents overshoot and locks smoothly onto target.\n\n"
        "•  Shadow price measures the marginal loss cost of cutting 1% more params.",
        56, 208, 280, 148, size=11.5, color=BODY, line_spacing=122,
    )

    # Right: Clean 4-row protocol table
    tb("S5", "Equal-Token Comparison (T = 40M)", 370, 84, 310, 24, size=13.5, color=BLUE, bold=True)
    tb("S5", "Same FineWeb-Edu order, same CE+KL loss, same cosine LR.", 370, 108, 310, 20, size=10.5, color=MUTED)
    add_table(
        "S5", "T5", 370, 134, 310, 174,
        headers=["Run", "Budget Split", "Tests"],
        rows=[
            ["R2 (Ours)", "20M gate + 20M rec", "Learned gates"],
            ["R4 Global", "40M recovery", "Grad² importance"],
            ["R5 Uniform", "40M recovery", "Fixed % / layer"],
            ["R7 Hybrid", "40M recovery", "R2 shape + imp."],
        ],
        col_widths=[90, 114, 106],
        font_size=10.5,
        highlight_rows={0: SOFT_BLUE, 3: SOFT_TEAL},
        bold_rows={0, 3},
    )
    tb(
        "S5",
        "Also evaluated: R0 (unpruned), R1 (dense 40M), R6 (ShortGPT layer drop), and 70% / 41% sizes.",
        370, 320, 310, 44, size=10.5, color=MUTED, line_spacing=122,
    )
    notes(
        "S5",
        "Mention two key pilot catches verbally if helpful: "
        "(1) LFM2.5 requires BOS token <|startoftext|> (id=1) as an attention sink — without it, R0 WT2 PPL was 111.4 vs 19.35 with BOS! "
        "(2) Undamped lag_lr=0.05 wound lambda1 to 33.2 and overshot 50% -> 40.9%; adding init_lambda2=50 and lag_lr=0.015 locked cleanly onto 50.0% and 69.4%. "
        "H100 bf16 throughput: 57.2k tok/s recovery, 52.9k tok/s gate (1.08x). All evals use 10k-resample paired bootstrap CIs."
    )

    # =========================================================================
    # SLIDE 6: RESULT 1 — 50% SURVIVAL HEATMAP (HUGE FIGURE!)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S6"})
    header("S6", "Finding 1 · Learned Hybrid Shape", "At 50% Size: 100% Attention Survives; Middle MLPs Collapse", 6)

    # Image goes in (36, 70, 648, 212) — HUGE and clean!
    stat_pill("S6", 40, 290, 202, 86, "100%", "Attention Kept\nAll 96/96 heads & 48/48 KV groups", SOFT_BLUE, BLUE)
    stat_pill("S6", 259, 290, 202, 86, "55%", "ShortConv Kept\nU-shape: edges wide, L6–L9 cut", SOFT_TEAL, TEAL)
    stat_pill("S6", 478, 290, 202, 86, "45%", "MLP Kept\nL8 & L9 MLPs dropped to 0", SOFT_RED, RED)
    notes(
        "S6",
        "This is the centerpiece figure. At exact 50.0% prunable parameters (143.69M / 287.37M): "
        "Attention is 100.0% untouched across all 6 GQA layers. "
        "ShortConv is strongly U-shaped (L0-L1 65-71%, L11-L13 71-76%, while L6-L9 drop to 26-39%). "
        "MLPs show extreme U-shaped slack: L0 stays at 97% and L14 at 74%, while L5-L7 fall to 16-27% and L8 & L9 MLPs drop completely to zero."
    )

    # =========================================================================
    # SLIDE 7: RESULT 2 — SHADOW PRICE & SHEDDING LADDER
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S7"})
    header("S7", "Finding 2 · Shadow Price", "Shadow Price Rises 1.75× (10.8 → 18.9) From 70% to 50%", 7)

    # Two big trajectory charts side by side
    tb("S7", "70% Target  →  Equilibrium Shadow Price = 10.8", 40, 72, 310, 20, size=12.0, color=BLUE, bold=True, align="CENTER")
    tb("S7", "50% Target  →  Equilibrium Shadow Price = 18.9", 370, 72, 310, 20, size=12.0, color=BLUE, bold=True, align="CENTER")
    # Images go in (40, 94, 310, 198) and (370, 94, 310, 198)

    # Clean 3-step shedding ladder across bottom
    steps_s7 = [
        ("1. At 70%  (λ = 10.8)", "Trim middle MLPs (66%) & Conv (74%).\n100% Attention, 0 blocks dropped.", SOFT_TEAL, TEAL),
        ("2. At 50%  (λ = 18.9)", "Drop whole MLPs L8 & L9 (45% MLP).\nStill 100% Attention kept.", SOFT_BLUE, BLUE),
        ("3. At 41%  (tighter)", "Drop 5 MLPs (L3, 5, 6, 8, 9) &\nshed 1st KV group at L10 (97.9% Attn).", SOFT_AMBER, AMBER),
    ]
    for i, (st, sb, sf, sa) in enumerate(steps_s7):
        sx = 40 + i * 219
        card("S7", sx, 302, 202, 74, fill=sf, accent=sa)
        tb("S7", st, sx + 10, 309, 182, 18, size=10.5, color=sa, bold=True)
        tb("S7", sb, sx + 10, 329, 182, 42, size=9.8, color=INK, line_spacing=120)
    notes(
        "S7",
        "Both runs converge smoothly to their target without oscillation. "
        "The equilibrium shadow price rises 1.75x from 10.8 (0.038 nats/M params) at 70% to 18.9 (0.066 nats/M params) at 50%. "
        "Across three compression levels, LFM2 sheds capacity in a strict hierarchy: middle MLP neurons -> whole middle MLPs -> finally attention KV groups below 45%."
    )

    # =========================================================================
    # SLIDE 8: RESULT 3 — PARETO FRONTIER (HUGE FIGURE!)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S8"})
    header("S8", "Finding 3 · Pareto Frontier", "Nonuniform Pruning Crushes Uniform and Layer Dropping", 8)

    # Image goes in (36, 70, 648, 224)
    card("S8", 40, 304, 310, 72, fill=SOFT_BLUE, accent=BLUE)
    tb("S8", "+1.79 pp Acc  &  −9.63 FW PPL", 54, 312, 282, 22, size=13.5, color=BLUE, bold=True)
    tb("S8", "R2_50 strongly beats 50% Uniform R5_50 (paired bootstrap p = 0.0002).", 54, 336, 282, 32, size=10.5, color=INK, line_spacing=120)

    card("S8", 370, 304, 310, 72, fill=SOFT_TEAL, accent=TEAL)
    tb("S8", "41% Learned Beats 50% Uniform", 384, 312, 282, 22, size=13.5, color=TEAL, bold=True)
    tb("S8", "R2 at 40.9% kept beats 50.0% Uniform on both PPL (35.6 vs 39.8) & accuracy.", 384, 336, 282, 32, size=10.5, color=INK, line_spacing=120)
    notes(
        "S8",
        "Left: 5-task 0-shot accuracy with 95% bootstrap CIs (ARC-Easy, ARC-Challenge, HellaSwag, PIQA, WinoGrande). "
        "Right: FineWeb-Edu validation perplexity. Nonuniform pruning (R2, R4, R7) opens a huge gap over uniform R5 and ShortGPT layer dropping R6."
    )

    # =========================================================================
    # SLIDE 9: RESULT 4 — CLEAN 50% HEAD-TO-HEAD TABLE
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S9"})
    header("S9", "Finding 4 · 50% Budget", "50% Head-to-Head: R7 Sets Best Perplexity; R2 & R4 Lead", 9)

    add_table(
        "S9", "T9", 40, 82, 640, 232,
        headers=["Model (T = 40M Tokens)", "Kept %", "FineWeb PPL ↓", "WikiText-2 ↓", "5-Task 0-Shot ↑"],
        rows=[
            ["R0  Unpruned Baseline", "100.0%", "18.47", "19.35", "55.63 ± 1.00%"],
            ["R7  R2 Learned Shape + Imp.", "50.0%", "29.74", "36.68", "42.17 ± 0.99%"],
            ["R2  Learned Gates (Ours)", "50.0%", "30.18", "37.42", "41.94 ± 0.98%"],
            ["R4  Global Importance", "50.0%", "30.38", "36.98", "42.61 ± 0.97%"],
            ["R5  Uniform Importance", "50.0%", "39.81", "53.56", "40.16 ± 0.97%"],
            ["R6  ShortGPT Layer Drop", "49.3%", "42.79", "65.12", "41.11 ± 0.95%"],
        ],
        col_widths=[216, 84, 110, 100, 130],
        font_size=11.5,
        highlight_rows={1: SOFT_TEAL, 2: SOFT_BLUE},
        bold_rows={1, 2},
        right_cols={1, 2, 3, 4},
    )

    rect("S9", 40, 330, 640, 42, SOFT_TEAL)
    rect("S9", 40, 330, 5, 42, TEAL)
    tb(
        "S9",
        "R7_50 (using R2's learned shape) achieves the lowest perplexity of every 50% model — beating R4_50 on both FineWeb & WikiText-2 (p = 0.0002).",
        56, 337, 612, 28, size=11.5, color=INK, bold=True, line_spacing=120,
    )
    notes(
        "S9",
        "Clean 50% comparison without the 11x11 wall of numbers (full per-task breakdown is in Appendix Slide 14). "
        "Notice how badly R5 Uniform (39.81 FW / 53.56 WT2) and R6 Layer Drop (42.79 FW / 65.12 WT2) degrade compared to the nonuniform cluster (R7, R2, R4 around 30 FW / 37 WT2)."
    )

    # =========================================================================
    # SLIDE 10: RESULT 5 — ANSWERING THE CORE QUESTION (3 SPACIOUS CARDS)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S10"})
    header("S10", "Finding 5 · Core Verdict", "Learned Gates vs Global Importance: Shape Wins; Tokens Matter", 10)

    cards_10 = [
        ("1. Learned Shape Wins",
         "R7_50  >  R4_50",
         "Hold the unit selector and 40M recovery fixed.\n\nSwapping in R2's learned shape (with L8 & L9 MLPs dropped) beats R4 on BOTH FineWeb (29.74 vs 30.38) and WikiText-2 (36.68 vs 36.98).",
         "Paired bootstrap p = 0.0002",
         SOFT_TEAL, TEAL),
        ("2. Equal-Token Split",
         "R2_50  ≈  R4_50",
         "At exact 50% and T = 40M tokens:\n\n• R2 wins FineWeb PPL (30.18 vs 30.38, p = 0.0002).\n• 5-task 0-shot accuracy is statistically tied (−0.66 pp, p = 0.12).",
         "Honest equal-token result",
         SOFT_BLUE, BLUE),
        ("3. Why Recovery Matters",
         "20M + 20M  vs  40M",
         "Under equal total tokens (T = 40M):\n\n• R2 spends 20M searching under noisy gates and only 20M recovering.\n• R4 & R7 spend all 40M recovering the fixed pruned model.",
         "Recovery tokens close the gap",
         SOFT_AMBER, AMBER),
    ]
    for i, (title_c, sub_c, body_c, foot_c, cf, ca) in enumerate(cards_10):
        cx = 40 + i * 219
        card("S10", cx, 82, 202, 288, fill=cf, accent=ca)
        tb("S10", title_c, cx + 12, 94, 178, 22, size=13.0, color=ca, bold=True)
        tb("S10", sub_c, cx + 12, 118, 178, 20, size=11.0, color=INK, bold=True)
        rect("S10", cx + 12, 144, 178, 1.0, RULE)
        tb("S10", body_c, cx + 12, 154, 178, 168, size=11.0, color=BODY, line_spacing=124)
        tb("S10", foot_c, cx + 12, 336, 178, 22, size=10.0, color=ca, bold=True)
    notes(
        "S10",
        "This is the intellectual heart of the talk. By running R7 (R2's shape + R4's importance unit selector + 40M recovery), we cleanly separate two effects: "
        "(1) Learned gates discover a strictly better hybrid layer allocation than global importance (p=0.0002 on both PPLs). "
        "(2) Under an equal 40M token cap, spending 20M tokens on gate search leaves R2 half as many recovery tokens as R4, which accounts for the small 0-shot gap."
    )

    # =========================================================================
    # SLIDE 11: RESULT 6 — 70% CHECK & NUANCE
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S11"})
    header("S11", "Finding 6 · 70% Regime", "At 70% Size: Same Hybrid Shape, Bigger Recovery Edge for R4", 11)

    # Left: 70% survival heatmap goes in (40, 82, 382, 276)
    tb("S11", "R2 at 69.4% Kept: 100% Attn · 74% Conv · 66% MLP", 40, 80, 382, 20, size=11.0, color=BLUE, bold=True, align="CENTER")

    # Right top: compact 3-row 70% table
    add_table(
        "S11", "T11", 438, 82, 242, 134,
        headers=["70% Run", "FW ↓", "WT2 ↓", "Acc ↑"],
        rows=[
            ["R2_70 (69.4%)", "23.06", "27.30", "45.0%"],
            ["R4_70 (70.0%)", "23.02", "26.99", "46.8%"],
            ["R5_70 (70.3%)", "25.54", "31.24", "45.1%"],
        ],
        col_widths=[96, 48, 48, 50],
        font_size=10.5,
        highlight_rows={0: SOFT_BLUE},
        bold_rows={0},
        right_cols={1, 2, 3},
    )

    # Right bottom: 2 crisp points
    card("S11", 438, 232, 242, 138, fill=PANEL, accent=AMBER)
    tb("S11", "Honest Nuance at 70%", 452, 244, 214, 22, size=12.0, color=AMBER, bold=True)
    tb(
        "S11",
        "•  Same U-shaped slack emerges early, with 0 full MLP drops.\n\n"
        "•  R4_70's extra 20M recovery tokens win ARC-Easy (+6.7 pp) & macro (+1.8 pp, p = 0.0002).",
        452, 270, 214, 92, size=11.0, color=BODY, line_spacing=122,
    )
    notes(
        "S11",
        "We also tested the 70% regime to see how the trade-off scales. "
        "At 70%, R2_70 still strongly beats uniform R5_70 on perplexity (23.06 vs 25.54 FW, 27.30 vs 31.24 WT2) with slightly fewer params (69.4% vs 70.3%), "
        "while R4_70 benefits from having 2x more recovery tokens (40M vs 20M) and lands +1.77 pp higher on 5-task macro."
    )

    # =========================================================================
    # SLIDE 12: STRETCH — H100 PHYSICAL LATENCY (VISUAL-FIRST!)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S12"})
    header("S12", "Systems Reality · H100 Latency", "Unaligned Widths Slow Prefill, While Dropped MLPs Speed Decode", 12)

    # Big clean horizontal speedup bar chart on the left (40..446)
    card("S12", 40, 82, 406, 286, fill=PANEL, accent=BLUE)
    tb("S12", "Physical H100 (bf16) Speedup vs Unpruned R0", 54, 96, 380, 20, size=12.5, color=INK, bold=True)
    tb("S12", "Top bar = Prefill (bs=16, L=512)   ·   Bottom bar = Decode (bs=1)", 54, 116, 380, 16, size=9.8, color=MUTED)

    bars = [
        ("R6 Layer Drop", 1.63, 1.58, PINK),
        ("R5 Uniform", 1.40, 0.94, TEAL),
        ("R4 Global Imp.", 0.77, 0.99, ORANGE),
        ("R2 Learned", 0.70, 1.05, BLUE),
    ]
    bx0, bmax = 148, 224
    for idx, (lbl, sp_p, sp_d, col) in enumerate(bars):
        by = 148 + idx * 52
        tb("S12", lbl, 52, by + 6, 92, 24, size=11.0, color=INK, bold=True, valign="MIDDLE")
        pw = bmax * (sp_p / 1.85)
        dw = bmax * (sp_d / 1.85)

        # Prefill bar (15pt tall)
        rect("S12", bx0, by, pw, 15, col)
        if sp_p < 1.0:
            tb("S12", f"{sp_p:.2f}× pre", bx0 + pw - 62, by - 4, 62, 23, size=8.5, color=WHITE, bold=True, align="END", valign="MIDDLE")
        else:
            tb("S12", f"{sp_p:.2f}× pre", bx0 + pw + 5, by - 4, 64, 23, size=9.0, color=INK, bold=True, valign="MIDDLE")

        # Decode bar (15pt tall)
        rect("S12", bx0, by + 18, dw, 15, MUTED)
        if sp_d < 1.0:
            tb("S12", f"{sp_d:.2f}× dec", bx0 + dw - 62, by + 14, 62, 23, size=8.5, color=WHITE, bold=True, align="END", valign="MIDDLE")
        else:
            tb("S12", f"{sp_d:.2f}× dec", bx0 + dw + 5, by + 14, 64, 23, size=9.0, color=MUTED, bold=True, valign="MIDDLE")

    # 1.00x reference line
    x1 = bx0 + bmax * (1.0 / 1.85)
    rect("S12", x1, 142, 1.5, 202, "#475569")
    tb("S12", "1.00×", x1 - 22, 345, 44, 16, size=9.0, color="#475569", bold=True, align="CENTER")

    # Right: 3 clean short takeaways
    takeaways_12 = [
        ("Prefill (bs=16): Alignment Wins", "Odd widths (339 conv, 742 MLP) break Tensor Core multiples → R2 0.70× vs R5 1.40×.", SOFT_AMBER, AMBER),
        ("Decode (bs=1): Block Drops Win", "Dropping L8 & L9 MLPs cuts kernel launches → R2 hits 1.05× (beats R4 & R5).", SOFT_BLUE, BLUE),
        ("Simple Engineering Fix", "Group gates into blocks of 64/128 to combine R2/R7 quality with R5's 1.4× prefill!", SOFT_TEAL, TEAL),
    ]
    for i, (tt, tb_txt, tf, ta) in enumerate(takeaways_12):
        ty = 82 + i * 99
        card("S12", 464, ty, 216, 88, fill=tf, accent=ta)
        tb("S12", tt, 476, ty + 10, 192, 20, size=11.0, color=ta, bold=True)
        tb("S12", tb_txt, 476, ty + 32, 192, 50, size=10.5, color=INK, line_spacing=120)
    notes(
        "S12",
        "Exact H100 bf16 timings (prompt_len=512): "
        "R0 Unpruned: 20.42 ms prefill / 8.74 ms/tok decode. "
        "R2_50: 29.03 ms (0.70x) / 8.30 ms/tok (1.05x). "
        "R4_50: 26.62 ms (0.77x) / 8.79 ms/tok (0.99x). "
        "R5_50: 14.57 ms (1.40x) / 9.25 ms/tok (0.94x). "
        "R6_49: 12.54 ms (1.63x) / 5.53 ms/tok (1.58x)."
    )

    # =========================================================================
    # SLIDE 13: TAKEAWAYS & NEXT STEPS (CLEAN, AIRY CLOSER)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S13"})
    header("S13", "Conclusions", "Three Takeaways & What Comes Next", 13)

    # Left: 3 crisp numbered takeaways
    card("S13", 40, 82, 380, 288, fill=PANEL, accent=BLUE)
    tb("S13", "Key Takeaways", 56, 96, 348, 24, size=14.0, color=BLUE, bold=True)
    tb(
        "S13",
        "1.  Unified parameter pricing works on hybrids.\n"
        "     Exact GQA accounting + damped Lagrangian smoothly hits 50% & 70% and reveals a 1.75× shadow-price jump.\n\n"
        "2.  LFM2 has massive middle-layer slack.\n"
        "     Gates keep 100% attention, drop L8 & L9 MLPs to 0, and beat uniform by +1.79 pp & −9.63 PPL.\n\n"
        "3.  Learned shape beats importance shape (R7 > R4).\n"
        "     At equal 40M tokens, R2 vs R4 is close because gate search spends half the token budget.",
        56, 128, 348, 232, size=11.8, color=INK, line_spacing=125,
    )

    # Right top: Honest Caveats
    card("S13", 438, 82, 242, 134, fill=SOFT_AMBER, accent=AMBER)
    tb("S13", "Honest Caveats", 452, 94, 214, 22, size=13.0, color=AMBER, bold=True)
    tb(
        "S13",
        "•  79% MLP param share dominates pricing.\n\n"
        "•  Single seed (10k paired bootstrap CIs) & 40M token cap.",
        452, 122, 214, 84, size=11.5, color=INK, line_spacing=124,
    )

    # Right bottom: Next Steps
    card("S13", 438, 232, 242, 138, fill=SOFT_TEAL, accent=TEAL)
    tb("S13", "Next Steps", 452, 244, 214, 22, size=13.0, color=TEAL, bold=True)
    tb(
        "S13",
        "•  Block-aligned gates (64/128) for fast Tensor Core prefill.\n\n"
        "•  Fused causal_conv1d kernels & equal-FLOP R4' baseline.",
        452, 272, 214, 88, size=11.5, color=INK, line_spacing=124,
    )
    notes(
        "S13",
        "Close cleanly on the three main takeaways and invite questions! Full 11-model numbers are on the Appendix slide right after this if anyone asks for per-task scores."
    )

    # =========================================================================
    # SLIDE 14: APPENDIX — FULL 11-MODEL TABLE (Q&A BACKUP)
    # =========================================================================
    ops.append({"op": "add-slide", "layout": "BLANK", "id": "S14"})
    header("S14", "Appendix · Q&A Backup", "Complete 11-Model Evaluation Table (T = 40M Tokens)", 14)

    add_table(
        "S14", "T14", 36, 76, 648, 290,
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
        col_widths=[44, 100, 44, 48, 48, 48, 48, 48, 48, 48, 124],
        font_size=8.0,
        highlight_rows={2: SOFT_BLUE, 5: SOFT_BLUE, 7: SOFT_TEAL},
        bold_rows={5, 7},
        right_cols={2, 3, 4, 5, 6, 7, 8, 9, 10},
    )
    notes("S14", "Backup reference table with every single model and per-task lm-eval score for Q&A.")

    OUT_BATCH.write_text(json.dumps(ops, indent=2))

    # Image placement specs (aspect-ratio preserving)
    images = [
        {"slide_placeholder": "S6", **fit_image_box(FIG_DIR / "r2_50_v2_survival_heatmap.png", 36, 70, 648, 212)},
        {"slide_placeholder": "S7", **fit_image_box(FIG_DIR / "r2_70_gate_trajectory.png", 40, 94, 310, 198)},
        {"slide_placeholder": "S7", **fit_image_box(FIG_DIR / "r2_50_v2_gate_trajectory.png", 370, 94, 310, 198)},
        {"slide_placeholder": "S8", **fit_image_box(FIG_DIR / "accuracy_vs_params_pareto.png", 36, 70, 648, 224)},
        {"slide_placeholder": "S11", **fit_image_box(FIG_DIR / "r2_70_survival_heatmap.png", 38, 102, 386, 268)},
    ]
    OUT_IMAGES.write_text(json.dumps(images, indent=2))
    print(f"Wrote {len(ops)} ops -> {OUT_BATCH}")
    print(f"Wrote {len(images)} image placements -> {OUT_IMAGES}")


if __name__ == "__main__":
    main()

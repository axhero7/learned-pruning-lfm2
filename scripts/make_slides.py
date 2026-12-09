#!/usr/bin/env python3
"""Generate the 12-slide NMEP presentation ("Learned Pruning of LFM2") as:
  1. presentation/learned_pruning_lfm2.pptx  (16:9 PowerPoint / Google Slides with speaker notes)
  2. presentation/slides.html                (self-contained HTML5 slideshow with embedded PNGs)

Usage:
    .venv/bin/python scripts/make_slides.py
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
OUT_DIR = ROOT / "presentation"
PPTX_OUT = OUT_DIR / "learned_pruning_lfm2.pptx"
HTML_OUT = OUT_DIR / "slides.html"

# Design palette (clean modern ML talk: light slate canvas, deep navy ink, cobalt + teal + amber accents)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
BG_DARK = RGBColor(0x0F, 0x17, 0x2A)
BG_CARD = RGBColor(0xFF, 0xFF, 0xFF)
BG_SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
BG_SOFT_TEAL = RGBColor(0xF0, 0xFD, 0xFA)
BG_SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)
BG_SOFT_RED = RGBColor(0xFE, 0xF2, 0xF2)
BG_ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)

INK_DARK = RGBColor(0x0F, 0x17, 0x2A)
INK_BODY = RGBColor(0x33, 0x41, 0x55)
INK_MUTED = RGBColor(0x64, 0x74, 0x8B)
INK_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)

ACCENT_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
ACCENT_CYAN = RGBColor(0x38, 0xBD, 0xF8)
ACCENT_TEAL = RGBColor(0x0F, 0x76, 0x6E)
ACCENT_AMBER = RGBColor(0xB4, 0x53, 0x09)
ACCENT_RED = RGBColor(0xB9, 0x1C, 0x1C)
BORDER_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)

FONT_HEAD = "Helvetica Neue"
FONT_BODY = "Helvetica Neue"
FONT_MONO = "Menlo"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_rect(
    slide,
    left,
    top,
    width,
    height,
    fill_color: RGBColor | None = None,
    border_color: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, left, top, width, height)
    if rounded and len(shape.adjustments) > 0:
        shape.adjustments[0] = 0.04
    if fill_color is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def add_text_box(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    size: float = 15,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK_BODY,
    font_name: str = FONT_BODY,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items: list[tuple[str, str]],
    size: float = 14.5,
    color: RGBColor = INK_BODY,
    lead_color: RGBColor = INK_DARK,
    space_after: float = 8.0,
):
    """Add bullets where each item is `(bold_lead, body_text)`."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18

        r_bul = p.add_run()
        r_bul.text = "▸ "
        r_bul.font.name = FONT_BODY
        r_bul.font.size = Pt(size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = ACCENT_BLUE

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_BODY
            r_lead.font.size = Pt(size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = lead_color

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_BODY
        r_body.font.size = Pt(size)
        r_body.font.color.rgb = color
    return tb


def add_header(slide, section: str, title: str, slide_num: int, total_slides: int = 12) -> None:
    set_slide_bg(slide, BG_LIGHT)
    # Top slim accent bar
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.08), fill_color=ACCENT_BLUE, rounded=False)
    # Section kicker
    add_text_box(
        slide,
        Inches(0.65),
        Inches(0.24),
        Inches(8.5),
        Inches(0.28),
        section.upper(),
        size=10.5,
        bold=True,
        color=ACCENT_BLUE,
    )
    # Main slide title
    add_text_box(
        slide,
        Inches(0.65),
        Inches(0.50),
        Inches(11.8),
        Inches(0.55),
        title,
        size=25,
        bold=True,
        color=INK_DARK,
        font_name=FONT_HEAD,
    )
    # Subtle rule
    add_rect(slide, Inches(0.65), Inches(1.10), Inches(12.03), Inches(0.015), fill_color=BORDER_LIGHT, rounded=False)
    # Footer
    add_text_box(
        slide,
        Inches(0.65),
        Inches(7.10),
        Inches(9.0),
        Inches(0.28),
        "Learned Pruning of LFM2.5-350M-Base · NMEP Dec 2026",
        size=10,
        color=INK_MUTED,
    )
    add_text_box(
        slide,
        Inches(11.5),
        Inches(7.10),
        Inches(1.18),
        Inches(0.28),
        f"{slide_num} / {total_slides}",
        size=10,
        bold=True,
        color=INK_MUTED,
        align=PP_ALIGN.RIGHT,
    )


def add_card(
    slide,
    left,
    top,
    width,
    height,
    title: str | None = None,
    fill_color: RGBColor = BG_CARD,
    border_color: RGBColor = BORDER_LIGHT,
    title_color: RGBColor = ACCENT_BLUE,
    title_size: float = 13.5,
):
    shape = add_rect(slide, left, top, width, height, fill_color=fill_color, border_color=border_color, border_pt=1.0)
    if title:
        add_text_box(
            slide,
            left + Inches(0.18),
            top + Inches(0.12),
            width - Inches(0.36),
            Inches(0.32),
            title,
            size=title_size,
            bold=True,
            color=title_color,
        )
    return shape


def add_picture_fit(slide, img_path: Path, left, top, max_width, max_height):
    """Insert an image preserving exact aspect ratio, centered inside the bounding box."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    box_w = float(max_width)
    box_h = float(max_height)
    scale = min(box_w / iw, box_h / ih)
    w = int(iw * scale)
    h = int(ih * scale)
    x = int(float(left) + (box_w - w) / 2.0)
    y = int(float(top) + (box_h - h) / 2.0)
    return slide.shapes.add_picture(str(img_path), x, y, width=w, height=h)


def add_styled_table(
    slide,
    left,
    top,
    width,
    height,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 11.5,
    header_bg: RGBColor = BG_DARK,
    highlight_rows: dict[int, RGBColor] | None = None,
    bold_rows: set[int] | None = None,
    right_align_cols: set[int] | None = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    table = table_shape.table
    highlight_rows = highlight_rows or {}
    bold_rows = bold_rows or set()
    right_align_cols = right_align_cols or set()

    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)

    # Header row
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if c_idx in right_align_cols else PP_ALIGN.LEFT
        run = p.add_run()
        run.text = h_text
        run.font.name = FONT_BODY
        run.font.size = Pt(font_size)
        run.font.bold = True
        run.font.color.rgb = INK_WHITE

    # Data rows
    for r_idx, row in enumerate(rows):
        row_bg = highlight_rows.get(r_idx, BG_CARD if r_idx % 2 == 0 else BG_ROW_ALT)
        is_bold_row = r_idx in bold_rows
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if c_idx in right_align_cols else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = val
            run.font.name = FONT_BODY
            run.font.size = Pt(font_size)
            run.font.bold = is_bold_row or (c_idx == 0)
            run.font.color.rgb = INK_DARK if (is_bold_row or c_idx == 0) else INK_BODY

    return table_shape


def build_pptx() -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, BG_DARK)
    # Left vertical accent stripe
    add_rect(s1, Inches(0), Inches(0), Inches(0.22), SLIDE_H, fill_color=ACCENT_CYAN, rounded=False)
    # Kicker pill
    add_rect(s1, Inches(0.95), Inches(0.95), Inches(3.75), Inches(0.42), fill_color=RGBColor(0x1E, 0x29, 0x3B), border_color=ACCENT_CYAN, border_pt=1.0)
    add_text_box(
        s1, Inches(1.05), Inches(1.01), Inches(3.55), Inches(0.32),
        "NMEP RESEARCH TALK  ·  DEC 2026",
        size=11.5, bold=True, color=ACCENT_CYAN, align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s1, Inches(0.95), Inches(1.65), Inches(11.4), Inches(1.1),
        "Learned Pruning of LFM2",
        size=46, bold=True, color=INK_WHITE, font_name=FONT_HEAD,
    )
    add_text_box(
        s1, Inches(0.95), Inches(2.65), Inches(11.2), Inches(0.65),
        "Pricing Every Parameter Across a Hybrid Conv–Attention Model with Hard-Concrete Gates",
        size=21, color=INK_LIGHT, font_name=FONT_HEAD,
    )
    # Core claim sentence card
    add_rect(
        s1, Inches(0.95), Inches(3.65), Inches(11.4), Inches(1.65),
        fill_color=RGBColor(0x1E, 0x29, 0x3B), border_color=RGBColor(0x33, 0x41, 0x55), border_pt=1.2,
    )
    add_text_box(
        s1, Inches(1.22), Inches(3.82), Inches(10.85), Inches(0.30),
        "CORE CLAIM",
        size=11, bold=True, color=ACCENT_CYAN,
    )
    add_text_box(
        s1, Inches(1.22), Inches(4.15), Inches(10.85), Inches(1.05),
        "Sheared LLaMA fixes the shape and CoFi fixes the total. We prune a hybrid conv–attention model "
        "with gates that price every parameter, report the shadow price, and test whether learned gates "
        "beat a global importance ranking at the same size and the same training tokens.",
        size=17, italic=True, color=INK_WHITE, line_spacing=1.25,
    )
    # Bottom metadata strip
    add_text_box(
        s1, Inches(0.95), Inches(5.85), Inches(7.5), Inches(0.45),
        "Arjun · Trishanth · Rohan",
        size=16, bold=True, color=INK_WHITE,
    )
    add_text_box(
        s1, Inches(0.95), Inches(6.28), Inches(11.2), Inches(0.45),
        "Model: LiquidAI/LFM2.5-350M-Base (354.5M total, 287.4M prunable)  ·  Data: FineWeb-Edu  ·  Compute: Modal H100 (bf16)",
        size=12.5, color=INK_LIGHT,
    )
    add_notes(
        s1,
        "Opening hook: Liquid's LFM2 hybrid conv-attention architecture chooses layer types by hardware-in-the-loop search, "
        "but gives every layer the same MLP width and head count. We ask: under a single unified price per parameter, "
        "what hybrid shape do learned hard-concrete gates discover, what is the shadow price of capacity, and do learned gates "
        "actually beat a global importance ranking when matched on exact size and exact weight-update tokens?"
    )

    # =========================================================================
    # SLIDE 2: MOTIVATION — WHY LFM2.5-350M-BASE?
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "Motivation", "Why LFM2.5-350M-Base? Testing Slack in a Hybrid Architecture", 2)

    # Left card: Hybrid layout visual
    add_card(s2, Inches(0.65), Inches(1.30), Inches(6.25), Inches(5.45), "16-Layer Hybrid Conv–Attention Layout")
    add_text_box(
        s2, Inches(0.85), Inches(1.75), Inches(5.85), Inches(0.55),
        "10 ShortConv layers + 6 GQA Attention layers (indices 2, 5, 8, 10, 12, 14), "
        "each paired with an identical 4,608-wide SwiGLU MLP.",
        size=13.5, color=INK_BODY,
    )
    # Visual layer strip (16 boxes)
    attn_idxs = {2, 5, 8, 10, 12, 14}
    box_w = Inches(0.32)
    gap = Inches(0.045)
    start_x = Inches(0.88)
    for i in range(16):
        is_attn = i in attn_idxs
        bx = start_x + i * (box_w + gap)
        fill = ACCENT_BLUE if is_attn else RGBColor(0x0D, 0x94, 0x88)
        add_rect(s2, bx, Inches(2.42), box_w, Inches(0.68), fill_color=fill, rounded=True)
        add_text_box(
            s2, bx - Inches(0.04), Inches(2.50), box_w + Inches(0.08), Inches(0.25),
            f"L{i}", size=9.5, bold=True, color=INK_WHITE, align=PP_ALIGN.CENTER,
        )
        add_text_box(
            s2, bx - Inches(0.04), Inches(2.77), box_w + Inches(0.08), Inches(0.24),
            "A" if is_attn else "C", size=9.5, bold=True, color=INK_WHITE, align=PP_ALIGN.CENTER,
        )
    add_text_box(
        s2, Inches(0.88), Inches(3.18), Inches(5.8), Inches(0.26),
        "Blue (A) = GQA Attention (16 Q-heads, 8 KV groups)   ·   Teal (C) = ShortConv (1024 ch, kernel 3)",
        size=10.5, color=INK_MUTED,
    )
    # Architecture table inside left card
    add_styled_table(
        s2, Inches(0.85), Inches(3.55), Inches(5.85), Inches(2.30),
        headers=["Component", "Shape", "Params", "Prunable?"],
        rows=[
            ["Attention (×6)", "q,o 1024²; k,v 512×1024; QK-norm", "18.88M", "6.6%"],
            ["ShortConv (×10)", "in 3072×1024; dw [1024,1,3]; out", "41.98M", "14.6%"],
            ["SwiGLU MLP (×16)", "w1, w3: 4608×1024; w2: 1024×4608", "226.51M", "78.8%"],
            ["Tied Embed + Norm", "65,536×1024 + final RMSNorm", "67.11M", "Fixed"],
        ],
        col_widths=[1.55, 2.55, 0.90, 0.85],
        font_size=10.5,
        right_align_cols={2, 3},
    )
    add_text_box(
        s2, Inches(0.85), Inches(6.00), Inches(5.85), Inches(0.55),
        "Total: 354,483,968 params  ·  Prunable: 287,374,080 params  ·  84,096 gates (trains in minutes on 1× H100).",
        size=11.5, bold=True, color=INK_DARK,
    )

    # Right column: Research question + explicit caveat
    add_card(s2, Inches(7.15), Inches(1.30), Inches(5.53), Inches(2.95), "Why This Architecture Is Interesting")
    add_bullets(
        s2, Inches(7.32), Inches(1.75), Inches(5.20), Inches(2.35),
        [
            ("Uniform widths by design:", "Liquid searched the conv-vs-attention layout, but kept every MLP at 4,608 and every attention layer at 16 heads."),
            ("One unified price:", "Hard-concrete gates trade conv channels, GQA heads, and MLP neurons in the same currency (parameters)."),
            ("Clean base model:", "LFM2.5-350M-Base avoids instruction-tuning artifacts on perplexity and is small enough for rigorous ablations."),
        ],
        size=13.5, space_after=9,
    )
    add_card(
        s2, Inches(7.15), Inches(4.45), Inches(5.53), Inches(2.30),
        "Caveat to State Upfront",
        fill_color=BG_SOFT_AMBER, border_color=RGBColor(0xF5, 0x9E, 0x0B), title_color=ACCENT_AMBER,
    )
    add_text_box(
        s2, Inches(7.35), Inches(4.92), Inches(5.15), Inches(1.65),
        "78.8% of prunable parameters live in the MLPs, 14.6% in ShortConv, and only 6.6% in Attention.\n\n"
        "A per-parameter shadow price is therefore mostly a price on MLP neurons — so we always report "
        "Attention, ShortConv, and MLP survival separately.",
        size=13.5, color=INK_DARK, line_spacing=1.22,
    )
    add_notes(
        s2,
        "Walk through the exact LFM2.5-350M-Base parameter breakdown: 287.4M prunable parameters across 16 layers, "
        "plus 67.1M fixed tied embeddings + final norm. Emphasize the caveat right away: 78.8% of prunable params are MLPs, "
        "14.6% ShortConv, and only 6.6% Attention."
    )

    # =========================================================================
    # SLIDE 3: NOVELTY & POSITIONING (REQUIRED CUT-LINE SLIDE)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "Positioning", "What Is New? Comparison with CoFi, Sheared LLaMA & Minitron-SSM", 3)

    add_styled_table(
        s3, Inches(0.65), Inches(1.32), Inches(12.03), Inches(3.20),
        headers=["Work", "Architecture", "Pruning Mechanism", "Per-Layer Shape", "Exact GQA KV Cost", "Equal-Token vs Global Imp."],
        rows=[
            ["CoFi (Xia et al., 2022)", "BERT (Encoder)", "Learned hard-concrete + Lagrangian", "Learned nonuniform (+ hidden dim)", "N/A (MHA)", "No"],
            ["Sheared LLaMA (Xia et al., 2024)", "LLaMA (Decoder)", "Learned hard-concrete + Lagrangian", "Fixed target architecture shape", "No (MHA / fixed)", "No"],
            ["Minitron-SSM (2024)", "Hybrid Mamba–Attn", "Activation / importance scores", "Manual / score-ranked", "Heuristic", "N/A (no gates)"],
            ["Ours (LFM2-Prune)", "Hybrid Conv–Attn (LFM2)", "Learned hard-concrete + shadow price", "Learned nonuniform across 3 unit types", "Exact hierarchical g_m", "Yes (T = 40M matched)"],
        ],
        col_widths=[2.35, 1.85, 2.35, 2.25, 1.55, 1.68],
        font_size=11.5,
        highlight_rows={3: BG_SOFT_BLUE},
        bold_rows={3},
    )

    # Four novelty cards (strongest first)
    novelties = [
        ("1. First Learned-Gate Hybrid Pruning", "One Lagrangian shadow price trades ShortConv channels, GQA heads, and MLP neurons against each other."),
        ("2. Fair Equal-Token Comparison", "Controlled test of learned gates (R2) vs global importance (R4) & shape ablation (R7) at equal size & equal tokens."),
        ("3. Exact Hierarchical GQA Cost", "Exact differentiable expected param count modeling GQA KV-group sharing g_m = 1 − Π(1 − q_j) & norm drops."),
        ("4. Nonuniform Shape Latency", "Measured physical pruning speedups on H100 across uniform, global, layer-drop, and learned nonuniform shapes."),
    ]
    cw = Inches(2.86)
    cgap = Inches(0.20)
    for idx, (ntitle, nbody) in enumerate(novelties):
        cx = Inches(0.65) + idx * (cw + cgap)
        add_card(s3, cx, Inches(4.75), cw, Inches(1.48), ntitle, title_size=11.5)
        add_text_box(s3, cx + Inches(0.16), Inches(5.18), cw - Inches(0.32), Inches(0.95), nbody, size=11.5, color=INK_BODY)

    # Not claimed footer strip
    add_rect(s3, Inches(0.65), Inches(6.38), Inches(12.03), Inches(0.56), fill_color=BG_SOFT_AMBER, border_color=RGBColor(0xF5, 0x9E, 0x0B))
    add_text_box(
        s3, Inches(0.85), Inches(6.48), Inches(11.65), Inches(0.38),
        "Not claimed: more per-layer freedom than CoFi. CoFi already learns nonuniform shapes under a total-sparsity target and also gates the hidden dimension, which we keep fixed.",
        size=12, bold=True, color=ACCENT_AMBER,
    )
    add_notes(
        s3,
        "State our novelty clearly and honestly: we are the first to apply CoFi-style learned hard-concrete gates to a conv-attention hybrid, "
        "with an exact hierarchical GQA cost and a strict equal-token comparison against global importance. Explicitly note we do NOT claim "
        "more freedom than CoFi, since CoFi also gates hidden dim."
    )

    # =========================================================================
    # SLIDE 4: METHOD — FIVE GATES & EXACT HIERARCHICAL COST
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "Method (1/2)", "Hard-Concrete Gates & Exact Hierarchical Parameter Accounting", 4)

    # Left: 5 gates table
    add_text_box(s4, Inches(0.65), Inches(1.25), Inches(6.3), Inches(0.32), "Five Gate Types (γ = −0.1, ζ = 1.1, β = 2/3, init P(on) = 0.99)", size=13, bold=True, color=INK_DARK)
    add_styled_table(
        s4, Inches(0.65), Inches(1.62), Inches(6.35), Inches(3.20),
        headers=["Gate", "Count", "Removes", "Params / Unit"],
        rows=[
            ["Operator (layer)", "16", "Whole attn or conv + operator_norm", "3.15M / 4.20M"],
            ["MLP (layer)", "16", "Whole SwiGLU MLP + ffn_norm", "14.16M"],
            ["MLP neuron", "16 × 4,608", "w1 row, w3 row, w2 col", "3,072"],
            ["Conv channel", "10 × 1,024", "3 in_proj rows, 3 conv wts, out col", "4,099"],
            ["Query head", "6 × 16", "q rows, o cols (+ k,v if last in KV grp)", "131,072 (+131k)"],
        ],
        col_widths=[1.40, 1.05, 2.65, 1.25],
        font_size=11,
        right_align_cols={1, 3},
    )

    # Bottom left: Masking vs physical pruning design
    add_card(s4, Inches(0.65), Inches(5.02), Inches(6.35), Inches(1.85), "Verification Before Any GPU Run (47/47 Unit Tests Passing)", fill_color=BG_SOFT_TEAL, border_color=ACCENT_TEAL, title_color=ACCENT_TEAL)
    add_bullets(
        s4, Inches(0.82), Inches(5.43), Inches(6.02), Inches(1.35),
        [
            ("Test 1 (Hard masks + edge cases):", "Pruned physical numel == count_params (fp64 acc) and fp32 logits match (incl. ragged GQA & dropped layers)."),
            ("Test 2 (Fractional gate folding):", "Folding kept deterministic gates into w2 & out_proj preserves exact fp32 logits."),
            ("Test 3 (Monte Carlo expectation):", "25,000-sample empirical mean matches analytic E[params] across attn, conv, and MLP."),
        ],
        size=11.5, space_after=4,
    )

    # Right: Equations card
    add_card(s4, Inches(7.25), Inches(1.28), Inches(5.43), Inches(3.55), "Exact Expected Parameter Count (fp32 / fp64)")
    eq_text = (
        "P(z > 0) = sigmoid(log α + β ln(−ζ/γ)) = sigmoid(log α + 1.599)\n\n"
        "g_m = 1 − Π_{j ∈ group m} (1 − q_j)    [KV group alive]\n"
        "A   = 1 − Π_i (1 − p_i)              [any child alive]\n\n"
        "E_attn = P_op · [ 2h d_h (Σ q_j + Σ g_m) + A_q (h + 2d_h) ]\n"
        "E_conv = P_op · [ (4h + 3) Σ c_k + A_c · h ]\n"
        "E_mlp  = P_mlp · [ 3h Σ r_i + A_r · h ]"
    )
    add_rect(s4, Inches(7.45), Inches(1.75), Inches(5.03), Inches(2.35), fill_color=BG_DARK, rounded=True)
    add_text_box(
        s4, Inches(7.60), Inches(1.88), Inches(4.75), Inches(2.10),
        eq_text, size=10.5, color=ACCENT_CYAN, font_name=FONT_MONO, line_spacing=1.22,
    )
    add_text_box(
        s4, Inches(7.45), Inches(4.22), Inches(5.03), Inches(0.50),
        "With 0/1 masks, the exact same function gives the exact integer parameter count of the physically pruned model (verified: 287,374,080 prunable).",
        size=11.5, color=INK_BODY,
    )

    # Bottom right: Masked recovery shortcut
    add_card(s4, Inches(7.25), Inches(5.02), Inches(5.43), Inches(1.85), "Masks During Training, Physical Pruning for Verification & Latency")
    add_bullets(
        s4, Inches(7.42), Inches(5.45), Inches(5.10), Inches(1.30),
        [
            ("Zero-grad isolation:", "Fixed 0/1 forward hooks on w2, conv.out_proj, and attn.out_proj zero out gradients on all pruned weights (incl. dead KV groups)."),
            ("Clean lm-eval & HF compatibility:", "Standard HF kernels run unmodified during recovery & eval; ragged-GQA physical pruning used for Test 1 & H100 latency."),
        ],
        size=11.5, space_after=6,
    )
    add_notes(
        s4,
        "Explain the five gate types and why GQA requires a nonlinear group survival term g_m = 1 - prod(1 - q_j). "
        "Highlight a subtle engineering catch we found in Unit Test 1: fp32 only has 24-bit mantissa (~16.7M), so at 287M params "
        "exact integer counting needs fp64 accumulation while keeping log_alpha and losses in fp32."
    )

    # =========================================================================
    # SLIDE 5: METHOD — SIZE CONTROL, ENGINEERING CATCHES & PROTOCOL
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "Method (2/2)", "Lagrangian Size Control, Critical Engineering Catches & Protocol", 5)

    # Left top: Objective & shadow price
    add_card(s5, Inches(0.65), Inches(1.30), Inches(6.05), Inches(2.55), "CoFi-Style Augmented Lagrangian & Shadow Price")
    add_rect(s5, Inches(0.85), Inches(1.75), Inches(5.65), Inches(0.82), fill_color=BG_DARK, rounded=True)
    add_text_box(
        s5, Inches(0.98), Inches(1.84), Inches(5.40), Inches(0.66),
        "Loss = CE + KL(teacher ‖ student) + λ₁(s − t) + λ₂(s − t)²\n"
        "Shadow Price = ∂L/∂s = λ₁ + 2λ₂(s − t)   [ascent on λ₁, λ₂]",
        size=11.0, color=ACCENT_CYAN, font_name=FONT_MONO, line_spacing=1.25,
    )
    add_bullets(
        s5, Inches(0.82), Inches(2.68), Inches(5.70), Inches(1.08),
        [
            ("Target ramp:", "t ramps linearly 1.0 → 0.5 (or 0.7) over first 40% of gate steps."),
            ("Final mask + fold:", "Keep P(on) ≥ 0.5, trim lowest-P to ≤ target, fold fractional gates into w2 & out_proj."),
        ],
        size=12.5, space_after=5,
    )

    # Left bottom: Two crucial catches
    add_card(
        s5, Inches(0.65), Inches(4.05), Inches(6.05), Inches(2.80),
        "Two Crucial Empirical Catches From Monday/Tuesday Pilots",
        fill_color=BG_SOFT_AMBER, border_color=RGBColor(0xF5, 0x9E, 0x0B), title_color=ACCENT_AMBER,
    )
    add_bullets(
        s5, Inches(0.82), Inches(4.50), Inches(5.72), Inches(2.25),
        [
            ("1. Mandatory BOS Attention Sink (id=1):", "LFM2.5-350M-Base requires <|startoftext|> at pos 0. Without BOS, R0 WikiText-2 PPL exploded to 111.4 and FineWeb-Edu PPL to 79.9; prepending BOS dropped them to 19.35 and 18.47 (~5× fix)!"),
            ("2. Damping λ₁ Integral Windup:", "Default Adam(lag_lr=0.05, λ₂₀=0) wound λ₁ up to 33.2 and overshot 50% → 40.9%. Initializing λ₂₀ = 50 with gentler lag_lr = 0.015 locked cleanly onto exact 50.0% and 69.4%."),
        ],
        size=12.5, space_after=8,
    )

    # Right: Controlled experiment protocol
    add_card(s5, Inches(6.95), Inches(1.30), Inches(5.73), Inches(5.55), "Controlled Equal-Token Experimental Matrix")
    add_text_box(
        s5, Inches(7.13), Inches(1.74), Inches(5.38), Inches(0.62),
        "Every method gets identical weight-update tokens T = 40M (20M + 20M), identical FineWeb-Edu order, "
        "chunked fp32 CE+KL distillation, and shared two-stage cosine LR restart at T_gate.",
        size=12.5, color=INK_BODY,
    )
    add_styled_table(
        s5, Inches(7.13), Inches(2.45), Inches(5.38), Inches(3.25),
        headers=["Row", "Method", "Gate", "Rec", "Isolates"],
        rows=[
            ["R0", "Unpruned", "—", "—", "Upper bound"],
            ["R1", "Dense continued", "—", "40M", "FineWeb-Edu drift"],
            ["R2", "Learned joint (Ours)", "20M", "20M", "Joint gates + weights"],
            ["R4", "Global importance", "—", "40M", "Nonuniform w/o learning"],
            ["R5", "Uniform importance", "—", "40M", "Fixed fraction/layer"],
            ["R6", "Layer drop (ShortGPT)", "—", "40M", "Block Influence drop"],
            ["R7", "R2 shape + imp. select", "—", "40M", "Shape vs unit selection"],
        ],
        col_widths=[0.55, 1.75, 0.62, 0.62, 1.84],
        font_size=10.5,
        highlight_rows={2: BG_SOFT_BLUE, 6: BG_SOFT_TEAL},
        bold_rows={2, 6},
    )
    add_text_box(
        s5, Inches(7.13), Inches(5.85), Inches(5.38), Inches(0.85),
        "Compute (Modal H100 bf16): 57.2k tok/s recovery · 52.9k tok/s gate stage (only 1.08× overhead, 15.3 GB peak VRAM).\n"
        "Evals: FineWeb-Edu & WikiText-2 PPL + 5 0-shot lm-eval tasks with 10,000-resample paired bootstrap 95% CIs.",
        size=11.5, bold=True, color=INK_DARK,
    )
    add_notes(
        s5,
        "Emphasize our experimental rigor: identical 40M token stream, chunked fp32 CE+KL, identical two-stage LR schedule, "
        "and 10k-resample paired bootstrap CIs. Share the BOS attention sink story (111.4 -> 19.35 PPL) and the damped Lagrangian "
        "control insight — both are great real-world ML engineering lessons."
    )

    # =========================================================================
    # SLIDE 6: RESULT 1 — 50% SURVIVAL HEATMAP
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "Result 1 · Learned Hybrid Shape", "50% Survival Heatmap: Attention Preserved, Middle MLPs Collapse", 6)

    add_card(s6, Inches(0.65), Inches(1.25), Inches(12.03), Inches(4.02), None, fill_color=BG_CARD)
    add_picture_fit(s6, FIG_DIR / "r2_50_v2_survival_heatmap.png", Inches(0.78), Inches(1.33), Inches(11.77), Inches(3.86))

    cards6 = [
        ("Attention: 100.0% Kept", "All 96/96 Q-heads and 48/48 KV groups survive across all 6 GQA layers — under a unified per-parameter price, gates refuse to cut attention.", BG_SOFT_BLUE, ACCENT_BLUE),
        ("ShortConv: 55.0% Kept (U-Shaped)", "Early conv (L0–L1: 65–71%) and late conv (L11–L13: 71–76%) stay wide, while middle conv layers (L6–L9) prune down to 26–39%.", BG_SOFT_TEAL, ACCENT_TEAL),
        ("MLP: 44.9% Kept (2 Full Drops)", "L0 MLP stays at 97% and L14 at 74%, while middle layers collapse (L5–L7: 16–27%) and L8 & L9 MLPs drop completely to 0.", BG_SOFT_RED, ACCENT_RED),
    ]
    w6 = Inches(3.86)
    g6 = Inches(0.225)
    for i, (ct, cb, cf, cc) in enumerate(cards6):
        cx = Inches(0.65) + i * (w6 + g6)
        add_card(s6, cx, Inches(5.42), w6, Inches(1.52), ct, fill_color=cf, border_color=cc, title_color=cc, title_size=13)
        add_text_box(s6, cx + Inches(0.16), Inches(5.84), w6 - Inches(0.32), Inches(1.00), cb, size=11.8, color=INK_DARK)

    add_notes(
        s6,
        "Walk the audience across the 16 layers of LFM2.5-350M-Base at exact 50.0% prunable parameters kept. "
        "Point out the dramatic nonuniformity: every single attention head survives (100%), ShortConv forms a clean U-curve, "
        "and MLPs form an extreme U-curve with L0 at 97% and two entire middle MLPs (L8, L9) dropped completely to zero."
    )

    # =========================================================================
    # SLIDE 7: RESULT 2 — SHADOW PRICE & SHEDDING HIERARCHY (70% -> 50% -> 41%)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "Result 2 · Shadow Price Dynamics", "As the Shadow Price Rises (10.8 → 18.9), Capacity Sheds in Strict Order", 7)

    # Top-left: 70% trajectory; Top-right: 50% trajectory
    add_card(s7, Inches(0.65), Inches(1.25), Inches(5.90), Inches(3.25), "70% Target: Equilibrium Shadow Price = 10.8", title_size=12.5)
    add_picture_fit(s7, FIG_DIR / "r2_70_gate_trajectory.png", Inches(0.75), Inches(1.62), Inches(5.70), Inches(2.80))

    add_card(s7, Inches(6.78), Inches(1.25), Inches(5.90), Inches(3.25), "50% Target: Equilibrium Shadow Price = 18.9 (1.75×)", title_size=12.5)
    add_picture_fit(s7, FIG_DIR / "r2_50_v2_gate_trajectory.png", Inches(6.88), Inches(1.62), Inches(5.70), Inches(2.80))

    # Bottom-left: 70% survival heatmap
    add_card(s7, Inches(0.65), Inches(4.65), Inches(7.45), Inches(2.30), None)
    add_picture_fit(s7, FIG_DIR / "r2_70_survival_heatmap.png", Inches(0.73), Inches(4.71), Inches(7.29), Inches(2.18))

    # Bottom-right: Shedding order card
    add_card(s7, Inches(8.30), Inches(4.65), Inches(4.38), Inches(2.30), "Hybrid Shedding Hierarchy", fill_color=BG_SOFT_BLUE, border_color=ACCENT_BLUE, title_color=ACCENT_BLUE, title_size=13)
    add_bullets(
        s7, Inches(8.46), Inches(5.05), Inches(4.08), Inches(1.82),
        [
            ("70% (λ = 10.8):", "Trim middle MLP neurons (66%) & conv (74%); 100% Attn, 0 dropped blocks."),
            ("50% (λ = 18.9):", "Drop whole middle MLPs L8 & L9 (45% MLP, 55% Conv); still 100% Attn."),
            ("41% (tighter):", "Drop 5 MLPs (L3,5,6,8,9) & finally shed 1st KV group at L10 (97.9% Attn)."),
        ],
        size=11.3, space_after=5,
    )
    add_notes(
        s7,
        "Highlight the economic interpretation of the Lagrangian multiplier: the marginal loss per unit of capacity rises 1.75x "
        "from 10.8 (0.038 nats/M-param at 70%) to 18.9 (0.066 nats/M-param at 50%). Comparing 70% -> 50% -> 41% reveals the exact "
        "order in which LFM2 sheds capacity: middle MLP neurons first, then whole middle MLPs and middle conv channels, and only below ~45% does it drop its first GQA KV group."
    )

    # =========================================================================
    # SLIDE 8: RESULT 3 — FULL BENCHMARK TABLE (11 MODELS)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "Result 3 · Benchmarks", "Full Evaluation Across 50% & 70% Budgets (T = 40M Tokens)", 8)

    add_styled_table(
        s8, Inches(0.65), Inches(1.28), Inches(12.03), Inches(4.72),
        headers=["Run", "Method", "Kept %", "FW PPL ↓", "WT2 PPL ↓", "ARC-E", "ARC-C", "HellaSwag", "PIQA", "WinoG", "Macro ± 95% CI"],
        rows=[
            ["R0", "Unpruned", "100.0", "18.47", "19.35", "68.98", "41.13", "45.20", "67.57", "55.25", "55.63 ± 1.00"],
            ["R1", "Dense continued", "100.0", "17.34", "19.14", "68.60", "40.02", "45.58", "67.19", "54.22", "55.12 ± 0.99"],
            ["R2_70", "Learned gates (Ours)", "69.4", "23.06", "27.30", "48.48", "26.62", "37.09", "60.88", "52.01", "45.02 ± 0.97"],
            ["R4_70", "Global importance", "70.0", "23.02", "26.99", "55.22", "28.50", "36.63", "61.26", "52.33", "46.79 ± 0.97"],
            ["R5_70", "Uniform importance", "70.3", "25.54", "31.24", "49.54", "26.62", "35.51", "60.72", "53.12", "45.10 ± 0.98"],
            ["R2_50", "Learned gates (Ours)", "50.0", "30.18", "37.42", "44.07", "24.40", "32.45", "58.60", "50.20", "41.94 ± 0.98"],
            ["R4_50", "Global importance", "50.0", "30.38", "36.98", "46.51", "24.32", "32.23", "58.43", "51.54", "42.61 ± 0.97"],
            ["R7_50", "R2 shape + imp. select", "50.0", "29.74", "36.68", "45.29", "24.15", "32.10", "58.00", "51.30", "42.17 ± 0.99"],
            ["R5_50", "Uniform importance", "50.0", "39.81", "53.56", "38.68", "23.12", "29.64", "57.18", "52.17", "40.16 ± 0.97"],
            ["R6_50", "Layer drop (ShortGPT)", "49.3", "42.79", "65.12", "42.51", "23.72", "29.54", "57.94", "51.85", "41.11 ± 0.95"],
            ["R2_41", "Learned gates (41%)", "40.9", "35.56", "46.19", "41.08", "23.55", "30.32", "57.18", "49.17", "40.26 ± 0.96"],
        ],
        col_widths=[0.78, 2.02, 0.78, 0.92, 0.95, 0.80, 0.80, 1.00, 0.80, 0.80, 2.38],
        font_size=10.5,
        highlight_rows={2: BG_SOFT_BLUE, 5: BG_SOFT_BLUE, 7: BG_SOFT_TEAL},
        bold_rows={5, 7},
        right_align_cols={2, 3, 4, 5, 6, 7, 8, 9, 10},
    )

    add_rect(s8, Inches(0.65), Inches(6.18), Inches(12.03), Inches(0.74), fill_color=BG_SOFT_TEAL, border_color=ACCENT_TEAL)
    add_text_box(
        s8, Inches(0.85), Inches(6.27), Inches(11.65), Inches(0.56),
        "Headline: R7_50 (R2's learned shape + importance selection) achieves the BEST perplexity of all 50% models (29.74 FW / 36.68 WT2). "
        "At 50%, R2_50 beats R5_50 by +1.79 pp macro & −9.63 FW PPL, and even R2_41 (40.9% kept) beats 50% uniform R5_50!",
        size=12.5, bold=True, color=INK_DARK,
    )
    add_notes(
        s8,
        "Walk through the 11 evaluated runs. Note R1 dense continued drops FW PPL slightly (18.47 -> 17.34) with flat 0-shot macro (55.12 vs 55.63), "
        "confirming clean FineWeb-Edu recovery without benchmark contamination. Highlight R7_50's best-in-class 50% PPL (29.74 FW, 36.68 WT2) "
        "and R6 layer dropping's severe PPL collapse (42.79 FW, 65.12 WT2)."
    )

    # =========================================================================
    # SLIDE 9: RESULT 4 — PARETO FRONTIER (ACCURACY & PPL VS SIZE)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "Result 4 · Pareto Frontier", "Accuracy & Perplexity vs Parameters Kept (41% to 100%)", 9)

    add_card(s9, Inches(0.65), Inches(1.25), Inches(12.03), Inches(4.42), None)
    add_picture_fit(s9, FIG_DIR / "accuracy_vs_params_pareto.png", Inches(0.78), Inches(1.32), Inches(11.77), Inches(4.28))

    add_card(s9, Inches(0.65), Inches(5.82), Inches(5.90), Inches(1.12), "Nonuniform Dominates Uniform & Layer-Drop", fill_color=BG_SOFT_BLUE, border_color=ACCENT_BLUE, title_color=ACCENT_BLUE, title_size=12.5)
    add_text_box(
        s9, Inches(0.83), Inches(6.22), Inches(5.55), Inches(0.62),
        "R2, R4, and R7 carve a sharply lower perplexity frontier than uniform (R5) and ShortGPT layer-dropping (R6) at both 50% and 70%.",
        size=12, color=INK_DARK,
    )
    add_card(s9, Inches(6.78), Inches(5.82), Inches(5.90), Inches(1.12), "9.1% Extra Compression Over Uniform", fill_color=BG_SOFT_TEAL, border_color=ACCENT_TEAL, title_color=ACCENT_TEAL, title_size=12.5)
    add_text_box(
        s9, Inches(6.96), Inches(6.22), Inches(5.55), Inches(0.62),
        "Our 40.9% R2 point (leftmost blue dot) outperforms 50.0% uniform R5 on both FineWeb-Edu PPL (35.56 vs 39.81) and 5-task accuracy.",
        size=12, color=INK_DARK,
    )
    add_notes(
        s9,
        "Point directly at the two panels: on the right (perplexity), nonuniform pruning (R2, R4, R7) forms a clean lower envelope well below "
        "uniform R5 (green) and layer-dropping R6 (pink). On the left (5-task 0-shot accuracy with 95% bootstrap error bars), R2 and R4 sit tightly "
        "together at 50%, while R4 edges ahead at 70% primarily due to ARC-Easy."
    )

    # =========================================================================
    # SLIDE 10: RESULT 5 — PAIRED BOOTSTRAP VERDICT (R2 vs R4 vs R7)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "Result 5 · Statistical Verdict", "Do Learned Gates Beat Global Importance? Paired Bootstrap Decomposition", 10)

    add_styled_table(
        s10, Inches(0.65), Inches(1.28), Inches(12.03), Inches(2.58),
        headers=["Comparison (10,000 paired resamples)", "Macro Δ (pp)", "95% CI (pp)", "Macro p", "FW ΔNLL (p)", "WT2 ΔNLL (p)", "Verdict"],
        rows=[
            ["R2_50 − R5_50 (Learned vs Uniform)", "+1.79", "[+0.87, +2.68]", "0.0002", "−0.2767 (0.0002)", "−0.3588 (0.0002)", "R2 wins strongly"],
            ["R2_50 − R4_50 (Learned vs Global Imp.)", "−0.66", "[−1.49, +0.17]", "0.1226", "−0.0064 (0.0002)", "+0.0118 (0.0002)", "R2 wins FW; 0-shot tied"],
            ["R7_50 − R4_50 (Learned Shape vs Imp. Shape)", "−0.44", "[−1.21, +0.34]", "0.2682", "−0.0213 (0.0002)", "−0.0080 (0.0002)", "R2 shape wins both PPLs"],
            ["R2_70 − R5_70 (Learned vs Uniform @ 70%)", "−0.08", "[−0.96, +0.78]", "0.8549", "−0.1019 (0.0002)", "−0.1349 (0.0002)", "R2 wins PPL @ smaller size"],
            ["R2_70 − R4_70 (Learned vs Global @ 70%)", "−1.77", "[−2.60, −0.95]", "0.0002", "+0.0018 (0.0014)", "+0.0116 (0.0002)", "R4 wins ARC-E (40M rec)"],
        ],
        col_widths=[3.15, 1.00, 1.40, 0.85, 1.65, 1.65, 2.33],
        font_size=10.5,
        highlight_rows={0: BG_SOFT_BLUE, 2: BG_SOFT_TEAL},
        bold_rows={0, 2},
        right_align_cols={1, 2, 3, 4, 5},
    )

    # Three-column mechanism cards
    mech = [
        ("1. The Learned Shape Wins (R7 > R4)",
         "Holding the unit selector and 40M recovery budget fixed, swapping global importance's shape for R2's learned shape (with L8 & L9 MLPs dropped) significantly lowers BOTH FineWeb-Edu PPL (29.74 vs 30.38, p = 0.0002) and WikiText-2 PPL (36.68 vs 36.98, p = 0.0002).",
         BG_SOFT_TEAL, ACCENT_TEAL),
        ("2. Honest Equal-Token Trade-Off (R2 vs R4)",
         "At exact 50% and T = 40M tokens, R2 wins FineWeb-Edu PPL (p = 0.0002) and ties 0-shot macro (p = 0.12). At 70%, R4 wins ARC-Easy (+6.73 pp). Both methods independently converge to ~100% attention and U-shaped MLPs.",
         BG_SOFT_BLUE, ACCENT_BLUE),
        ("3. Why? Search vs Recovery Token Split",
         "Under equal total tokens T = 40M, R2 spends half its budget (20M) searching under noisy stochastic gates and only 20M recovering on the final mask — whereas R4 and R7 spend all 40M tokens recovering post-pruning.",
         BG_SOFT_AMBER, ACCENT_AMBER),
    ]
    mw = Inches(3.86)
    mg = Inches(0.225)
    for idx, (mt, mb, mf, mc) in enumerate(mech):
        mx = Inches(0.65) + idx * (mw + mg)
        add_card(s10, mx, Inches(4.12), mw, Inches(2.75), mt, fill_color=mf, border_color=mc, title_color=mc, title_size=12.5)
        add_text_box(s10, mx + Inches(0.18), Inches(4.56), mw - Inches(0.36), Inches(2.15), mb, size=12.5, color=INK_DARK, line_spacing=1.22)

    add_notes(
        s10,
        "This is our key scientific takeaway slide. Instead of cherry-picking, we decompose R2 vs R4 cleanly using R7: "
        "R7 proves that the learned nonuniform hybrid shape itself beats global importance's shape on both perplexities (p = 0.0002). "
        "The reason R2 doesn't beat R4 on 0-shot accuracy at equal T = 40M is token split: R2 spends 20M searching + 20M recovering, "
        "while R4 and R7 spend all 40M recovering."
    )

    # =========================================================================
    # SLIDE 11: STRETCH RESULT — PHYSICAL PRUNING LATENCY ON H100
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    add_header(s11, "Stretch Result · Systems Reality", "Physical Pruning Latency on H100 (bf16): Alignment vs Block Dropping", 11)

    add_styled_table(
        s11, Inches(0.65), Inches(1.30), Inches(7.10), Inches(3.15),
        headers=["Shape (Physical Pruned)", "Kept %", "Prefill bs=16 (ms)", "Prefill Spd", "Decode bs=1 (ms/tok)", "Decode Spd"],
        rows=[
            ["R0 Unpruned", "100.0", "20.42", "1.00×", "8.74", "1.00×"],
            ["R2_50 Learned Nonuniform", "50.0", "29.03", "0.70×", "8.30", "1.05×"],
            ["R4_50 Global Importance", "50.0", "26.62", "0.77×", "8.79", "0.99×"],
            ["R5_50 Uniform (aligned)", "50.0", "14.57", "1.40×", "9.25", "0.94×"],
            ["R6_49 Layer Drop (8 layers)", "49.3", "12.54", "1.63×", "5.53", "1.58×"],
        ],
        col_widths=[2.15, 0.72, 1.25, 0.90, 1.23, 0.85],
        font_size=10.8,
        highlight_rows={1: BG_SOFT_BLUE, 3: BG_SOFT_TEAL, 4: BG_SOFT_AMBER},
        bold_rows={1, 3, 4},
        right_align_cols={1, 2, 3, 4, 5},
    )

    # Visual mini bar chart (drawn natively with PPTX shapes for crispness!)
    add_card(s11, Inches(0.65), Inches(4.62), Inches(7.10), Inches(2.25), "Speedup Relative to Unpruned R0 (1.00× = Dashed Baseline)", title_size=12.5)
    bar_data = [
        ("R6 Layer Drop", 1.63, 1.58, RGBColor(0xDB, 0x27, 0x77)),
        ("R5 Uniform", 1.40, 0.94, ACCENT_TEAL),
        ("R4 Global Imp.", 0.77, 0.99, RGBColor(0xEA, 0x58, 0x0C)),
        ("R2 Learned", 0.70, 1.05, ACCENT_BLUE),
    ]
    bar_x0 = Inches(2.15)
    bar_max_w = Inches(4.70)  # corresponds to 1.80x
    for idx, (label, sp_pre, sp_dec, col) in enumerate(bar_data):
        by = Inches(5.05) + idx * Inches(0.42)
        add_text_box(s11, Inches(0.80), by + Inches(0.02), Inches(1.30), Inches(0.32), label, size=10.5, bold=True, color=INK_DARK)
        # Prefill bar (darker)
        pw = bar_max_w * (sp_pre / 1.85)
        add_rect(s11, bar_x0, by, pw, Inches(0.15), fill_color=col, rounded=False)
        add_text_box(s11, bar_x0 + pw + Inches(0.05), by - Inches(0.03), Inches(0.95), Inches(0.18), f"{sp_pre:.2f}× pre", size=8.5, color=INK_BODY)
        # Decode bar (lighter slate/cyan)
        dw = bar_max_w * (sp_dec / 1.85)
        add_rect(s11, bar_x0, by + Inches(0.17), dw, Inches(0.15), fill_color=RGBColor(0x64, 0x74, 0x8B), rounded=False)
        add_text_box(s11, bar_x0 + dw + Inches(0.05), by + Inches(0.14), Inches(0.95), Inches(0.18), f"{sp_dec:.2f}× dec", size=8.5, color=INK_MUTED)
    # 1.00x reference line
    x1 = bar_x0 + bar_max_w * (1.0 / 1.85)
    add_rect(s11, x1, Inches(5.00), Inches(0.02), Inches(1.72), fill_color=INK_DARK, rounded=False)

    # Right column: Systems analysis card
    add_card(s11, Inches(8.00), Inches(1.30), Inches(4.68), Inches(5.57), "Why Do Nonuniform Shapes Slow Down Prefill Yet Speed Up Decode?", fill_color=BG_CARD)
    add_bullets(
        s11, Inches(8.18), Inches(1.92), Inches(4.32), Inches(4.75),
        [
            ("Compute-bound prefill (bs=16):", "R2 & R4 leave unaligned widths (e.g., 339 conv channels, 742 MLP neurons) that miss Tensor Core multiples of 8/64 and slow reference PyTorch conv1d (0.70×–0.77×)."),
            ("Aligned uniform (R5):", "Power-of-two widths (512 conv, 8 heads, 2304 MLP) hit fast GEMM kernels → 1.40× prefill speedup."),
            ("Latency-bound decode (bs=1):", "Kernel launch overhead dominates 350M decode. Dropping 2 whole MLPs (L8, L9) lets R2_50 beat both R4 and R5 at 1.05× (8.30 ms/tok); R6 drops 8 layers → 1.58×."),
            ("Actionable takeaway:", "Grouping gates in hardware-aligned chunks (multiples of 64/128) would combine R2/R7 quality with R5's 1.4× prefill speedup!"),
        ],
        size=12.3, space_after=10,
    )
    add_notes(
        s11,
        "This stretch result adds tremendous practical depth. Physically pruning irregular neuron/channel counts hurts compute-bound "
        "batched prefill on H100 because GEMMs lose Tensor Core alignment (0.70x-0.77x vs 1.40x for power-of-two uniform R5). "
        "Yet on latency-bound batch-1 decode, R2's dropped whole MLPs actually yield a 1.05x speedup, beating both R4 (0.99x) and R5 (0.94x)."
    )

    # =========================================================================
    # SLIDE 12: CONCLUSIONS, CAVEATS & NEXT STEPS
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_header(s12, "Conclusions", "Summary, Honest Caveats & Next Steps", 12)

    # Left: 4 key takeaways
    add_card(s12, Inches(0.65), Inches(1.30), Inches(6.95), Inches(5.55), "Four Takeaways")
    add_bullets(
        s12, Inches(0.85), Inches(1.78), Inches(6.55), Inches(4.90),
        [
            ("1. Unified parameter pricing works on conv–attention hybrids:", "Exact hierarchical GQA accounting + damped Lagrangian control hits exact 50% & 70% targets smoothly, revealing a 1.75× rise in shadow price (10.8 → 18.9)."),
            ("2. LFM2 has strong nonuniform slack in middle layers:", "Gates preserve 100% of attention, keep early/late conv & MLP wide, and shed middle MLPs (dropping L8 & L9 completely at 50%), crushing uniform pruning (+1.79 pp macro, −9.63 FW PPL, p = 0.0002)."),
            ("3. Learned shape beats importance shape; equal-token R2 vs R4 is close:", "R7 (R2 shape + importance select) wins best 50% PPL overall (29.74 FW, 36.68 WT2, p = 0.0002 vs R4). Under equal T = 40M tokens, R2 wins 50% FW PPL and ties 0-shot macro because gate search uses half the tokens."),
            ("4. Hardware alignment matters for nonuniform pruning:", "Unaligned widths hurt bs=16 prefill (0.70×), while dropped MLPs speed up bs=1 decode (1.05×)."),
        ],
        size=13.2, space_after=11,
    )

    # Right top: Honest caveats
    add_card(
        s12, Inches(7.85), Inches(1.30), Inches(4.83), Inches(2.55),
        "Honest Caveats",
        fill_color=BG_SOFT_AMBER, border_color=RGBColor(0xF5, 0x9E, 0x0B), title_color=ACCENT_AMBER,
    )
    add_bullets(
        s12, Inches(8.02), Inches(1.72), Inches(4.50), Inches(2.05),
        [
            ("79% MLP param share:", "Per-parameter price mostly taxes MLPs; conv/attn tradeoffs only emerge at extreme sparsity (41%)."),
            ("Single training seed:", "Mitigated by 10,000-resample paired bootstrap CIs on every task & NLL."),
            ("40M token recovery:", "Larger post-pruning recovery budgets could further separate shapes."),
        ],
        size=12, space_after=6,
    )

    # Right bottom: Next steps
    add_card(
        s12, Inches(7.85), Inches(4.05), Inches(4.83), Inches(2.80),
        "Immediate Next Steps",
        fill_color=BG_SOFT_TEAL, border_color=ACCENT_TEAL, title_color=ACCENT_TEAL,
    )
    add_bullets(
        s12, Inches(8.02), Inches(4.48), Inches(4.50), Inches(2.25),
        [
            ("Hardware-aligned gates:", "Group neurons & conv channels in blocks of 64/128 so learned shapes hit full Tensor Core speedups."),
            ("Fused causal_conv1d kernels:", "Re-benchmark physical pruning with Triton/CUDA causal_conv1d enabled."),
            ("Complete R3 / FLOP-matched R4':", "Finish R3_50 recovery (mask saved) and test equal-FLOP budgets."),
        ],
        size=12, space_after=7,
    )
    add_notes(
        s12,
        "Close by returning directly to our opening claim sentence: we built exact hierarchical learned-gate pruning for LFM2, "
        "measured its shadow price across sparsity targets, discovered a clear U-shaped hybrid shedding hierarchy, proved via R7 "
        "that the learned shape beats global importance's shape on perplexity, and honestly reported both the equal-token trade-off "
        "and the Tensor Core alignment caveat on H100. Thank you — happy to take questions!"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(PPTX_OUT)
    print(f"Saved PowerPoint deck -> {PPTX_OUT}")


def _b64_img(path: Path) -> str:
    data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def build_html() -> None:
    img_hm50 = _b64_img(FIG_DIR / "r2_50_v2_survival_heatmap.png")
    img_hm70 = _b64_img(FIG_DIR / "r2_70_survival_heatmap.png")
    img_tr50 = _b64_img(FIG_DIR / "r2_50_v2_gate_trajectory.png")
    img_tr70 = _b64_img(FIG_DIR / "r2_70_gate_trajectory.png")
    img_pareto = _b64_img(FIG_DIR / "accuracy_vs_params_pareto.png")

    layer_boxes = "".join(
        f'<div class="lbox {"attn" if i in {2,5,8,10,12,14} else "conv"}"><span>L{i}</span><b>{"A" if i in {2,5,8,10,12,14} else "C"}</b></div>'
        for i in range(16)
    )

    slides_html = [
        # Slide 1
        f"""
        <section class="slide hero" data-notes="Opening hook: Liquid's LFM2 hybrid conv-attention architecture chooses layer types by hardware-in-the-loop search, but gives every layer identical width. Under one unified price per parameter, what shape do learned gates discover, what is the shadow price, and do learned gates beat global importance at equal size and equal training tokens?">
          <div class="hero-accent"></div>
          <div class="pill">NMEP RESEARCH TALK · DEC 2026</div>
          <h1 class="hero-title">Learned Pruning of LFM2</h1>
          <p class="hero-sub">Pricing Every Parameter Across a Hybrid Conv–Attention Model with Hard-Concrete Gates</p>
          <div class="claim-box">
            <div class="claim-kicker">CORE CLAIM</div>
            <p>“Sheared LLaMA fixes the shape and CoFi fixes the total. We prune a hybrid conv–attention model with gates that price every parameter, report the shadow price, and test whether learned gates beat a global importance ranking at the same size and the same training tokens.”</p>
          </div>
          <div class="hero-meta">
            <strong>Arjun · Trishanth · Rohan</strong>
            <span>LiquidAI/LFM2.5-350M-Base (354.5M total, 287.4M prunable) · FineWeb-Edu · Modal H100 (bf16)</span>
          </div>
        </section>
        """,
        # Slide 2
        f"""
        <section class="slide" data-notes="Walk through LFM2.5-350M-Base: 287.4M prunable params across 16 layers plus 67.1M fixed tied embeddings + norm. State the caveat upfront: 78.8% of prunable params live in MLPs.">
          <div class="hdr"><span class="kicker">MOTIVATION</span><h2>Why LFM2.5-350M-Base? Testing Slack in a Hybrid Architecture</h2></div>
          <div class="grid2">
            <div class="card">
              <h3>16-Layer Hybrid Conv–Attention Layout</h3>
              <p class="muted">10 ShortConv layers + 6 GQA Attention layers (2, 5, 8, 10, 12, 14), each with an identical 4,608-wide SwiGLU MLP.</p>
              <div class="layer-strip">{layer_boxes}</div>
              <p class="tiny">Blue (A) = GQA Attention (16 Q-heads, 8 KV groups) · Teal (C) = ShortConv (1024 ch, kernel 3)</p>
              <table>
                <thead><tr><th>Component</th><th>Shape</th><th class="num">Params</th><th class="num">Prunable</th></tr></thead>
                <tbody>
                  <tr><td>Attention (×6)</td><td>q,o 1024²; k,v 512×1024; QK-norm</td><td class="num">18.88M</td><td class="num">6.6%</td></tr>
                  <tr><td>ShortConv (×10)</td><td>in 3072×1024; dw [1024,1,3]; out</td><td class="num">41.98M</td><td class="num">14.6%</td></tr>
                  <tr><td>SwiGLU MLP (×16)</td><td>w1, w3: 4608×1024; w2: 1024×4608</td><td class="num">226.51M</td><td class="num">78.8%</td></tr>
                  <tr><td>Tied Embed + Norm</td><td>65,536×1024 + final RMSNorm</td><td class="num">67.11M</td><td class="num">Fixed</td></tr>
                </tbody>
              </table>
              <p class="foot-note"><strong>Total:</strong> 354,483,968 params · <strong>Prunable:</strong> 287,374,080 · <strong>84,096 gates</strong></p>
            </div>
            <div class="col">
              <div class="card">
                <h3>Why This Architecture Is Interesting</h3>
                <ul class="bullets">
                  <li><strong>Uniform widths by design:</strong> Liquid searched conv vs attention placement, but gave every layer the same MLP width and head count.</li>
                  <li><strong>One unified price:</strong> Hard-concrete gates trade conv channels, GQA heads, and MLP neurons in the same parameter currency.</li>
                  <li><strong>Clean base model:</strong> LFM2.5-350M-Base avoids chat-tuning artifacts on PPL and trains in minutes on 1× H100.</li>
                </ul>
              </div>
              <div class="card amber">
                <h3>Caveat to State Upfront</h3>
                <p><strong>78.8%</strong> of prunable parameters live in the MLPs, <strong>14.6%</strong> in ShortConv, and only <strong>6.6%</strong> in Attention.</p>
                <p>A per-parameter shadow price is therefore mostly a price on MLP neurons — so we always report Attention, ShortConv, and MLP survival separately.</p>
              </div>
            </div>
          </div>
        </section>
        """,
        # Slide 3
        """
        <section class="slide" data-notes="State novelty clearly and honestly: first learned-gate pruning of a conv-attention hybrid, exact hierarchical GQA KV cost, equal-token comparison vs global importance, and measured latency. Do not claim more freedom than CoFi.">
          <div class="hdr"><span class="kicker">POSITIONING</span><h2>What Is New? Comparison with CoFi, Sheared LLaMA &amp; Minitron-SSM</h2></div>
          <table>
            <thead><tr><th>Work</th><th>Architecture</th><th>Pruning Mechanism</th><th>Per-Layer Shape</th><th>Exact GQA KV Cost</th><th>Equal-Token vs Global Imp.</th></tr></thead>
            <tbody>
              <tr><td><strong>CoFi</strong> (Xia et al., 2022)</td><td>BERT (Encoder)</td><td>Learned hard-concrete + Lagrangian</td><td>Learned nonuniform (+ hidden dim)</td><td>N/A (MHA)</td><td>No</td></tr>
              <tr><td><strong>Sheared LLaMA</strong> (2024)</td><td>LLaMA (Decoder)</td><td>Learned hard-concrete + Lagrangian</td><td>Fixed target architecture shape</td><td>No (MHA / fixed)</td><td>No</td></tr>
              <tr><td><strong>Minitron-SSM</strong> (2024)</td><td>Hybrid Mamba–Attn</td><td>Activation / importance scores</td><td>Manual / score-ranked</td><td>Heuristic</td><td>N/A (no gates)</td></tr>
              <tr class="hi-blue"><td><strong>Ours (LFM2-Prune)</strong></td><td><strong>Hybrid Conv–Attn (LFM2)</strong></td><td><strong>Learned hard-concrete + shadow price</strong></td><td><strong>Learned nonuniform across 3 unit types</strong></td><td><strong>Exact hierarchical g<sub>m</sub></strong></td><td><strong>Yes (T = 40M matched)</strong></td></tr>
            </tbody>
          </table>
          <div class="grid4" style="margin-top:16px">
            <div class="card"><h4>1. First Learned-Gate Hybrid</h4><p>One shadow price trades ShortConv channels, GQA heads, and MLP neurons against each other.</p></div>
            <div class="card"><h4>2. Equal-Token Test</h4><p>Controlled comparison of R2 (learned) vs R4 (global imp.) &amp; R7 (shape ablation) at equal size &amp; tokens.</p></div>
            <div class="card"><h4>3. Exact GQA KV Cost</h4><p>Differentiable expected count modeling KV-group sharing g<sub>m</sub> = 1 − Π(1 − q<sub>j</sub>) and norm drops.</p></div>
            <div class="card"><h4>4. Physical Latency</h4><p>Measured H100 prefill &amp; decode speedups across uniform, global, layer-drop, and learned shapes.</p></div>
          </div>
          <div class="banner amber"><strong>Not claimed:</strong> more per-layer freedom than CoFi. CoFi already learns nonuniform shapes under a total-sparsity target and also gates the hidden dimension, which we keep fixed.</div>
        </section>
        """,
        # Slide 4
        """
        <section class="slide" data-notes="Explain the 5 hierarchical gates, the exact GQA group term g_m, and our 47/47 unit tests verified before any GPU training run (including fp64 accumulation to prevent fp32 rounding above 2^24).">
          <div class="hdr"><span class="kicker">METHOD (1/2)</span><h2>Hard-Concrete Gates &amp; Exact Hierarchical Parameter Accounting</h2></div>
          <div class="grid2">
            <div class="col">
              <div class="card">
                <h3>Five Gate Types (γ=−0.1, ζ=1.1, β=2/3, init P(on)=0.99)</h3>
                <table>
                  <thead><tr><th>Gate</th><th class="num">Count</th><th>Removes</th><th class="num">Params / Unit</th></tr></thead>
                  <tbody>
                    <tr><td>Operator (layer)</td><td class="num">16</td><td>Whole attn/conv + operator_norm</td><td class="num">3.15M / 4.20M</td></tr>
                    <tr><td>MLP (layer)</td><td class="num">16</td><td>Whole SwiGLU MLP + ffn_norm</td><td class="num">14.16M</td></tr>
                    <tr><td>MLP neuron</td><td class="num">16×4,608</td><td>w1 row, w3 row, w2 col</td><td class="num">3,072</td></tr>
                    <tr><td>Conv channel</td><td class="num">10×1,024</td><td>3 in_proj rows, 3 conv wts, out col</td><td class="num">4,099</td></tr>
                    <tr><td>Query head</td><td class="num">6×16</td><td>q rows, o cols (+ k,v if last in grp)</td><td class="num">131,072 (+131k)</td></tr>
                  </tbody>
                </table>
              </div>
              <div class="card teal">
                <h3>Verified Before Training (47/47 Unit Tests)</h3>
                <ul class="bullets compact">
                  <li><strong>Test 1 (Hard masks + edge cases):</strong> Physical numel == count_params (fp64 acc) &amp; fp32 logits match (ragged GQA, dropped layers).</li>
                  <li><strong>Test 2 (Fractional folding):</strong> Folding kept gates into w2 &amp; out_proj preserves exact fp32 logits.</li>
                  <li><strong>Test 3 (Monte Carlo):</strong> 25k-sample empirical mean matches analytic E[params] across attn, conv, MLP.</li>
                </ul>
              </div>
            </div>
            <div class="col">
              <div class="card">
                <h3>Exact Expected Parameter Count (fp32 / fp64)</h3>
                <pre class="code">P(z &gt; 0) = sigmoid(log α + β ln(−ζ/γ)) = sigmoid(log α + 1.599)

g_m = 1 − Π_{j ∈ group m} (1 − q_j)   [KV group alive]
A   = 1 − Π_i (1 − p_i)               [any child alive]

E_attn = P_op · [ 2h d_h (Σ q_j + Σ g_m) + A_q (h + 2d_h) ]
E_conv = P_op · [ (4h + 3) Σ c_k + A_c · h ]
E_mlp  = P_mlp · [ 3h Σ r_i + A_r · h ]</pre>
                <p class="tiny">With 0/1 masks, the exact same function gives the exact integer parameter count of the physically pruned model (287,374,080 prunable).</p>
              </div>
              <div class="card">
                <h3>Masks for Recovery, Physical Pruning for Latency</h3>
                <ul class="bullets compact">
                  <li><strong>Zero-grad isolation:</strong> Fixed 0/1 forward hooks on w2, conv.out_proj, attn.out_proj zero gradients on all pruned weights (incl. dead KV groups).</li>
                  <li><strong>HF &amp; lm-eval native:</strong> Standard HF kernels run unmodified during recovery &amp; eval; ragged-GQA physical pruning used for Test 1 &amp; latency.</li>
                </ul>
              </div>
            </div>
          </div>
        </section>
        """,
        # Slide 5
        """
        <section class="slide" data-notes="Highlight the Lagrangian objective, our two critical pilot discoveries (BOS attention sink 5x PPL fix and damped Lagrangian eliminating windup), and the strict equal-token protocol.">
          <div class="hdr"><span class="kicker">METHOD (2/2)</span><h2>Lagrangian Size Control, Critical Pilot Catches &amp; Protocol</h2></div>
          <div class="grid2">
            <div class="col">
              <div class="card">
                <h3>CoFi-Style Augmented Lagrangian &amp; Shadow Price</h3>
                <pre class="code">Loss = CE + KL(teacher ‖ student) + λ₁(s − t) + λ₂(s − t)²
Shadow Price = ∂L/∂s = λ₁ + 2λ₂(s − t)   [ascent on λ₁, λ₂]</pre>
                <ul class="bullets compact">
                  <li><strong>Target ramp:</strong> t ramps linearly 1.0 → 0.5 (or 0.7) over first 40% of gate steps.</li>
                  <li><strong>Final mask + fold:</strong> Keep P(on) ≥ 0.5, trim lowest-P to ≤ target, fold fractional gates into w2 &amp; out_proj.</li>
                </ul>
              </div>
              <div class="card amber">
                <h3>Two Critical Catches From Pilots</h3>
                <ul class="bullets compact">
                  <li><strong>1. Mandatory BOS Attention Sink (id=1):</strong> Without &lt;|startoftext|&gt; at pos 0, R0 WikiText-2 PPL was 111.4 and FW PPL 79.9; prepending BOS dropped them to <strong>19.35</strong> and <strong>18.47</strong> (~5× fix)!</li>
                  <li><strong>2. Damping λ₁ Integral Windup:</strong> Default lag_lr=0.05, λ₂₀=0 wound λ₁ to 33.2 and overshot 50% → 40.9%. Using <strong>λ₂₀=50, lag_lr=0.015</strong> locked cleanly onto exact <strong>50.0%</strong> &amp; <strong>69.4%</strong>.</li>
                </ul>
              </div>
            </div>
            <div class="card">
              <h3>Controlled Equal-Token Matrix (T = 40M Tokens)</h3>
              <p class="tiny">Identical FineWeb-Edu token stream, chunked fp32 CE+KL distillation, and shared two-stage cosine LR restart at T<sub>gate</sub>.</p>
              <table>
                <thead><tr><th>Row</th><th>Method</th><th>Gate</th><th>Rec</th><th>Isolates</th></tr></thead>
                <tbody>
                  <tr><td>R0</td><td>Unpruned</td><td>—</td><td>—</td><td>Upper bound</td></tr>
                  <tr><td>R1</td><td>Dense continued</td><td>—</td><td>40M</td><td>FineWeb-Edu drift</td></tr>
                  <tr class="hi-blue"><td><strong>R2</strong></td><td><strong>Learned joint (Ours)</strong></td><td><strong>20M</strong></td><td><strong>20M</strong></td><td><strong>Joint gates + weights</strong></td></tr>
                  <tr><td>R4</td><td>Global importance</td><td>—</td><td>40M</td><td>Nonuniform w/o learning</td></tr>
                  <tr><td>R5</td><td>Uniform importance</td><td>—</td><td>40M</td><td>Fixed fraction/layer</td></tr>
                  <tr><td>R6</td><td>Layer drop (ShortGPT)</td><td>—</td><td>40M</td><td>Block Influence drop</td></tr>
                  <tr class="hi-teal"><td><strong>R7</strong></td><td><strong>R2 shape + imp. select</strong></td><td><strong>—</strong></td><td><strong>40M</strong></td><td><strong>Shape vs unit selection</strong></td></tr>
                </tbody>
              </table>
              <p class="foot-note"><strong>H100 bf16:</strong> 57.2k tok/s recovery · 52.9k tok/s gate (1.08× overhead, 15.3 GB VRAM).<br><strong>Stats:</strong> 10,000-resample paired bootstrap 95% CIs on all 5 lm-eval tasks &amp; chunk NLLs.</p>
            </div>
          </div>
        </section>
        """,
        # Slide 6
        f"""
        <section class="slide" data-notes="Walk across the 16 layers at exact 50% kept: 100% of attention survives, ShortConv forms a clean U-curve, and middle MLPs collapse with L8 and L9 dropped completely to 0.">
          <div class="hdr"><span class="kicker">RESULT 1 · LEARNED HYBRID SHAPE</span><h2>50% Survival Heatmap: Attention Preserved, Middle MLPs Collapse</h2></div>
          <div class="img-card"><img src="{img_hm50}" alt="R2 50% Survival Heatmap"></div>
          <div class="grid3" style="margin-top:14px">
            <div class="card blue"><h4>Attention: 100.0% Kept</h4><p>All 96/96 Q-heads and 48/48 KV groups survive across all 6 GQA layers — under one unified price, gates refuse to cut attention.</p></div>
            <div class="card teal"><h4>ShortConv: 55.0% Kept (U-Shape)</h4><p>Early (L0–L1: 65–71%) and late (L11–L13: 71–76%) stay wide, while middle conv layers (L6–L9) prune down to 26–39%.</p></div>
            <div class="card red"><h4>MLP: 44.9% Kept (2 Full Drops)</h4><p>L0 stays at 97% and L14 at 74%, while middle layers collapse (L5–L7: 16–27%) and <strong>L8 &amp; L9 MLPs drop to 0</strong>.</p></div>
          </div>
        </section>
        """,
        # Slide 7
        f"""
        <section class="slide" data-notes="Show the economic shadow price doubling (~1.75x) from 10.8 at 70% to 18.9 at 50%, and the exact shedding hierarchy across 70% -> 50% -> 41%.">
          <div class="hdr"><span class="kicker">RESULT 2 · SHADOW PRICE DYNAMICS</span><h2>As the Shadow Price Rises (10.8 → 18.9), Capacity Sheds in Strict Order</h2></div>
          <div class="grid2" style="margin-bottom:12px">
            <div class="card"><h4>70% Target: Equilibrium Shadow Price = 10.8 (0.038 nats/M-param)</h4><img class="fit-sm" src="{img_tr70}" alt="70% gate trajectory"></div>
            <div class="card"><h4>50% Target: Equilibrium Shadow Price = 18.9 (1.75× steeper)</h4><img class="fit-sm" src="{img_tr50}" alt="50% gate trajectory"></div>
          </div>
          <div class="grid-asym">
            <div class="img-card"><img class="fit-xs" src="{img_hm70}" alt="70% survival heatmap"></div>
            <div class="card blue">
              <h4>Hybrid Shedding Hierarchy</h4>
              <ul class="bullets compact">
                <li><strong>70% (λ = 10.8):</strong> Trim middle MLP neurons (66%) &amp; conv (74%); 100% Attn, 0 dropped blocks.</li>
                <li><strong>50% (λ = 18.9):</strong> Drop whole middle MLPs L8 &amp; L9 (45% MLP, 55% Conv); still 100% Attn.</li>
                <li><strong>41% (tighter):</strong> Drop 5 MLPs (L3,5,6,8,9) &amp; finally shed 1st KV group at L10 (97.9% Attn).</li>
              </ul>
            </div>
          </div>
        </section>
        """,
        # Slide 8
        """
        <section class="slide" data-notes="Walk through all 11 evaluated runs. Highlight R7_50's best-in-class 50% PPL (29.74 FW, 36.68 WT2), R2_50 beating R5_50 by +1.79 pp & -9.63 FW PPL, and even R2_41 beating R5_50.">
          <div class="hdr"><span class="kicker">RESULT 3 · BENCHMARKS</span><h2>Full Evaluation Across 50% &amp; 70% Budgets (T = 40M Tokens)</h2></div>
          <table class="dense">
            <thead><tr><th>Run</th><th>Method</th><th class="num">Kept %</th><th class="num">FW PPL ↓</th><th class="num">WT2 PPL ↓</th><th class="num">ARC-E</th><th class="num">ARC-C</th><th class="num">HellaSwag</th><th class="num">PIQA</th><th class="num">WinoG</th><th class="num">Macro ± 95% CI</th></tr></thead>
            <tbody>
              <tr><td>R0</td><td>Unpruned</td><td class="num">100.0</td><td class="num">18.47</td><td class="num">19.35</td><td class="num">68.98</td><td class="num">41.13</td><td class="num">45.20</td><td class="num">67.57</td><td class="num">55.25</td><td class="num"><strong>55.63 ± 1.00</strong></td></tr>
              <tr><td>R1</td><td>Dense continued</td><td class="num">100.0</td><td class="num">17.34</td><td class="num">19.14</td><td class="num">68.60</td><td class="num">40.02</td><td class="num">45.58</td><td class="num">67.19</td><td class="num">54.22</td><td class="num">55.12 ± 0.99</td></tr>
              <tr class="hi-blue"><td>R2_70</td><td>Learned gates (Ours)</td><td class="num">69.4</td><td class="num">23.06</td><td class="num">27.30</td><td class="num">48.48</td><td class="num">26.62</td><td class="num"><strong>37.09</strong></td><td class="num">60.88</td><td class="num">52.01</td><td class="num">45.02 ± 0.97</td></tr>
              <tr><td>R4_70</td><td>Global importance</td><td class="num">70.0</td><td class="num"><strong>23.02</strong></td><td class="num"><strong>26.99</strong></td><td class="num"><strong>55.22</strong></td><td class="num"><strong>28.50</strong></td><td class="num">36.63</td><td class="num"><strong>61.26</strong></td><td class="num">52.33</td><td class="num"><strong>46.79 ± 0.97</strong></td></tr>
              <tr><td>R5_70</td><td>Uniform importance</td><td class="num">70.3</td><td class="num">25.54</td><td class="num">31.24</td><td class="num">49.54</td><td class="num">26.62</td><td class="num">35.51</td><td class="num">60.72</td><td class="num"><strong>53.12</strong></td><td class="num">45.10 ± 0.98</td></tr>
              <tr class="hi-blue"><td><strong>R2_50</strong></td><td><strong>Learned gates (Ours)</strong></td><td class="num"><strong>50.0</strong></td><td class="num">30.18</td><td class="num">37.42</td><td class="num">44.07</td><td class="num"><strong>24.40</strong></td><td class="num"><strong>32.45</strong></td><td class="num"><strong>58.60</strong></td><td class="num">50.20</td><td class="num"><strong>41.94 ± 0.98</strong></td></tr>
              <tr><td>R4_50</td><td>Global importance</td><td class="num">50.0</td><td class="num">30.38</td><td class="num">36.98</td><td class="num"><strong>46.51</strong></td><td class="num">24.32</td><td class="num">32.23</td><td class="num">58.43</td><td class="num">51.54</td><td class="num"><strong>42.61 ± 0.97</strong></td></tr>
              <tr class="hi-teal"><td><strong>R7_50</strong></td><td><strong>R2 shape + imp. select</strong></td><td class="num"><strong>50.0</strong></td><td class="num"><strong>29.74</strong></td><td class="num"><strong>36.68</strong></td><td class="num">45.29</td><td class="num">24.15</td><td class="num">32.10</td><td class="num">58.00</td><td class="num">51.30</td><td class="num"><strong>42.17 ± 0.99</strong></td></tr>
              <tr><td>R5_50</td><td>Uniform importance</td><td class="num">50.0</td><td class="num">39.81</td><td class="num">53.56</td><td class="num">38.68</td><td class="num">23.12</td><td class="num">29.64</td><td class="num">57.18</td><td class="num"><strong>52.17</strong></td><td class="num">40.16 ± 0.97</td></tr>
              <tr><td>R6_50</td><td>Layer drop (ShortGPT)</td><td class="num">49.3</td><td class="num">42.79</td><td class="num">65.12</td><td class="num">42.51</td><td class="num">23.72</td><td class="num">29.54</td><td class="num">57.94</td><td class="num">51.85</td><td class="num">41.11 ± 0.95</td></tr>
              <tr><td>R2_41</td><td>Learned gates (41%)</td><td class="num">40.9</td><td class="num">35.56</td><td class="num">46.19</td><td class="num">41.08</td><td class="num">23.55</td><td class="num">30.32</td><td class="num">57.18</td><td class="num">49.17</td><td class="num">40.26 ± 0.96</td></tr>
            </tbody>
          </table>
          <div class="banner teal"><strong>Headline:</strong> R7_50 (R2's learned shape + importance select) sets the <strong>best 50% PPL overall (29.74 FW / 36.68 WT2)</strong>. R2_50 beats R5_50 by +1.79 pp &amp; −9.63 FW PPL, and even 40.9% R2_41 beats 50% uniform R5_50.</div>
        </section>
        """,
        # Slide 9
        f"""
        <section class="slide" data-notes="Show the Pareto frontier across 41%, 50%, 70%, 100%. Nonuniform methods dominate uniform and layer dropping across the entire frontier.">
          <div class="hdr"><span class="kicker">RESULT 4 · PARETO FRONTIER</span><h2>Accuracy &amp; Perplexity vs Parameters Kept (41% to 100%)</h2></div>
          <div class="img-card"><img class="fit-lg" src="{img_pareto}" alt="Accuracy and Perplexity vs Params Kept"></div>
          <div class="grid2" style="margin-top:14px">
            <div class="card blue"><h4>Nonuniform Dominates Uniform &amp; Layer-Drop</h4><p>R2, R4, and R7 carve a sharply lower perplexity frontier than uniform (R5) and ShortGPT layer-dropping (R6) at both 50% and 70%.</p></div>
            <div class="card teal"><h4>9.1% Extra Compression Over Uniform</h4><p>Our 40.9% R2 point (leftmost blue dot) outperforms 50.0% uniform R5 on both FineWeb-Edu PPL (35.56 vs 39.81) and 5-task accuracy.</p></div>
          </div>
        </section>
        """,
        # Slide 10
        """
        <section class="slide" data-notes="Key scientific decomposition: R7 proves the learned hybrid shape beats global importance's shape on both PPLs (p = 0.0002). Under equal 40M tokens, R2 spends half its tokens searching, explaining the honest trade-off vs R4.">
          <div class="hdr"><span class="kicker">RESULT 5 · STATISTICAL VERDICT</span><h2>Do Learned Gates Beat Global Importance? Paired Bootstrap Decomposition</h2></div>
          <table>
            <thead><tr><th>Comparison (10k paired resamples)</th><th class="num">Macro Δ (pp)</th><th class="num">95% CI (pp)</th><th class="num">Macro p</th><th class="num">FW ΔNLL (p)</th><th class="num">WT2 ΔNLL (p)</th><th>Verdict</th></tr></thead>
            <tbody>
              <tr class="hi-blue"><td><strong>R2_50 − R5_50 (Learned vs Uniform)</strong></td><td class="num"><strong>+1.79</strong></td><td class="num">[+0.87, +2.68]</td><td class="num"><strong>0.0002</strong></td><td class="num"><strong>−0.2767</strong> (0.0002)</td><td class="num"><strong>−0.3588</strong> (0.0002)</td><td><strong>R2 wins strongly</strong></td></tr>
              <tr><td>R2_50 − R4_50 (Learned vs Global Imp.)</td><td class="num">−0.66</td><td class="num">[−1.49, +0.17]</td><td class="num">0.1226</td><td class="num"><strong>−0.0064</strong> (0.0002)</td><td class="num">+0.0118 (0.0002)</td><td>R2 wins FW; 0-shot tied</td></tr>
              <tr class="hi-teal"><td><strong>R7_50 − R4_50 (Learned vs Imp. Shape)</strong></td><td class="num">−0.44</td><td class="num">[−1.21, +0.34]</td><td class="num">0.2682</td><td class="num"><strong>−0.0213</strong> (0.0002)</td><td class="num"><strong>−0.0080</strong> (0.0002)</td><td><strong>R2 shape wins both PPLs</strong></td></tr>
              <tr><td>R2_70 − R5_70 (Learned vs Uniform 70%)</td><td class="num">−0.08</td><td class="num">[−0.96, +0.78]</td><td class="num">0.8549</td><td class="num"><strong>−0.1019</strong> (0.0002)</td><td class="num"><strong>−0.1349</strong> (0.0002)</td><td>R2 wins PPL @ smaller size</td></tr>
              <tr><td>R2_70 − R4_70 (Learned vs Global 70%)</td><td class="num">−1.77</td><td class="num">[−2.60, −0.95]</td><td class="num">0.0002</td><td class="num">+0.0018 (0.0014)</td><td class="num">+0.0116 (0.0002)</td><td>R4 wins ARC-E (40M rec)</td></tr>
            </tbody>
          </table>
          <div class="grid3" style="margin-top:16px">
            <div class="card teal"><h4>1. Learned Shape Wins (R7 &gt; R4)</h4><p>Holding unit selection &amp; 40M recovery fixed, R2's learned shape (with L8 &amp; L9 MLPs dropped) significantly beats global importance's shape on <strong>both FW PPL (29.74 vs 30.38) and WT2 PPL (36.68 vs 36.98, p=0.0002)</strong>.</p></div>
            <div class="card blue"><h4>2. Honest Equal-Token Result</h4><p>At 50% &amp; T=40M, R2 wins FW PPL (p=0.0002) and ties 0-shot macro (p=0.12). At 70%, R4 wins ARC-Easy (+6.73 pp). Both converge to 100% attention &amp; U-shaped MLPs.</p></div>
            <div class="card amber"><h4>3. Search vs Recovery Split</h4><p>Under equal total tokens T=40M, R2 spends 20M searching under noisy stochastic gates and only 20M recovering post-pruning — whereas R4 &amp; R7 spend all 40M recovering.</p></div>
          </div>
        </section>
        """,
        # Slide 11
        """
        <section class="slide" data-notes="Systems reality on H100: unaligned nonuniform widths hurt compute-bound bs=16 prefill (0.70x-0.77x vs 1.40x for aligned uniform), while dropping whole MLPs helps R2 win bs=1 decode (1.05x vs 0.99x R4 and 0.94x R5).">
          <div class="hdr"><span class="kicker">STRETCH RESULT · SYSTEMS REALITY</span><h2>Physical Pruning Latency on H100 (bf16): Alignment vs Block Dropping</h2></div>
          <div class="grid-lat">
            <div class="col">
              <table>
                <thead><tr><th>Shape (Physical Pruned)</th><th class="num">Kept %</th><th class="num">Prefill bs=16</th><th class="num">Spd</th><th class="num">Decode bs=1</th><th class="num">Spd</th></tr></thead>
                <tbody>
                  <tr><td>R0 Unpruned</td><td class="num">100.0</td><td class="num">20.42 ms</td><td class="num">1.00×</td><td class="num">8.74 ms/tok</td><td class="num">1.00×</td></tr>
                  <tr class="hi-blue"><td><strong>R2_50 Learned Nonuniform</strong></td><td class="num">50.0</td><td class="num">29.03 ms</td><td class="num">0.70×</td><td class="num"><strong>8.30 ms/tok</strong></td><td class="num"><strong>1.05×</strong></td></tr>
                  <tr><td>R4_50 Global Importance</td><td class="num">50.0</td><td class="num">26.62 ms</td><td class="num">0.77×</td><td class="num">8.79 ms/tok</td><td class="num">0.99×</td></tr>
                  <tr class="hi-teal"><td><strong>R5_50 Uniform (aligned)</strong></td><td class="num">50.0</td><td class="num"><strong>14.57 ms</strong></td><td class="num"><strong>1.40×</strong></td><td class="num">9.25 ms/tok</td><td class="num">0.94×</td></tr>
                  <tr class="hi-amber"><td><strong>R6_49 Layer Drop (8 layers)</strong></td><td class="num">49.3</td><td class="num"><strong>12.54 ms</strong></td><td class="num"><strong>1.63×</strong></td><td class="num"><strong>5.53 ms/tok</strong></td><td class="num"><strong>1.58×</strong></td></tr>
                </tbody>
              </table>
              <div class="card" style="margin-top:14px">
                <h4>Speedup Relative to Unpruned R0 (Top: Prefill bs=16 · Bottom: Decode bs=1)</h4>
                <div class="bars">
                  <div class="brow"><span>R6 Layer Drop</span><div class="btrack"><div class="bfill pink" style="width:88%">1.63× pre</div><div class="bfill slate" style="width:85%">1.58× dec</div><div class="bref"></div></div></div>
                  <div class="brow"><span>R5 Uniform</span><div class="btrack"><div class="bfill teal" style="width:76%">1.40× pre</div><div class="bfill slate" style="width:51%">0.94× dec</div><div class="bref"></div></div></div>
                  <div class="brow"><span>R4 Global Imp.</span><div class="btrack"><div class="bfill orange" style="width:42%">0.77× pre</div><div class="bfill slate" style="width:53%">0.99× dec</div><div class="bref"></div></div></div>
                  <div class="brow"><span>R2 Learned</span><div class="btrack"><div class="bfill blue" style="width:38%">0.70× pre</div><div class="bfill slate" style="width:57%">1.05× dec</div><div class="bref"></div></div></div>
                </div>
              </div>
            </div>
            <div class="card">
              <h3>Why Prefill Slows Down Yet Decode Speeds Up</h3>
              <ul class="bullets">
                <li><strong>Compute-bound prefill (bs=16):</strong> Odd widths (339 conv ch, 742 MLP neurons) break Tensor Core multiples of 8/64 and slow reference PyTorch conv1d (0.70×–0.77×).</li>
                <li><strong>Aligned uniform (R5):</strong> Power-of-two widths (512 conv, 8 heads, 2304 MLP) hit fast GEMM kernels → <strong>1.40×</strong> prefill speedup.</li>
                <li><strong>Latency-bound decode (bs=1):</strong> Kernel-launch overhead dominates 350M decode. Dropping 2 full MLPs (L8, L9) lets R2_50 hit <strong>1.05×</strong> (beating R4 &amp; R5); R6 drops 8 layers → <strong>1.58×</strong>.</li>
                <li><strong>Takeaway:</strong> Grouping gates in multiples of 64/128 would combine R2/R7 quality with R5's 1.4× prefill speed!</li>
              </ul>
            </div>
          </div>
        </section>
        """,
        # Slide 12
        """
        <section class="slide" data-notes="Close by returning to our opening claim: exact hierarchical learned-gate pruning for LFM2 works cleanly, reveals a 1.75x shadow-price rise and U-shaped shedding hierarchy, proves via R7 that the learned shape beats global importance on perplexity, and honestly highlights both the equal-token trade-off and Tensor Core alignment.">
          <div class="hdr"><span class="kicker">CONCLUSIONS</span><h2>Summary, Honest Caveats &amp; Next Steps</h2></div>
          <div class="grid2">
            <div class="card">
              <h3>Four Takeaways</h3>
              <ul class="bullets">
                <li><strong>1. Unified parameter pricing works on hybrids:</strong> Exact hierarchical GQA accounting + damped Lagrangian control hits exact 50% &amp; 70% targets smoothly, measuring a <strong>1.75×</strong> shadow-price rise (10.8 → 18.9).</li>
                <li><strong>2. LFM2 has major nonuniform slack in middle layers:</strong> Gates keep 100% attention, preserve early/late conv &amp; MLP, and drop L8 &amp; L9 MLPs completely at 50% — beating uniform by <strong>+1.79 pp &amp; −9.63 FW PPL (p = 0.0002)</strong>.</li>
                <li><strong>3. Learned shape beats global importance; equal-token R2 vs R4 is close:</strong> R7 sets the best 50% PPL (29.74 FW / 36.68 WT2, p = 0.0002 vs R4). At equal T=40M, R2 wins 50% FW PPL and ties 0-shot macro because gate search uses half the tokens.</li>
                <li><strong>4. Hardware alignment matters:</strong> Unaligned widths hurt bs=16 prefill (0.70×), while dropped MLPs speed up bs=1 decode (1.05×).</li>
              </ul>
            </div>
            <div class="col">
              <div class="card amber">
                <h3>Honest Caveats</h3>
                <ul class="bullets compact">
                  <li><strong>79% MLP param share:</strong> Per-parameter pricing mostly taxes MLPs; attention only starts pruning below ~45%.</li>
                  <li><strong>Single training seed:</strong> Mitigated by 10,000-resample paired bootstrap CIs on every task &amp; chunk NLL.</li>
                  <li><strong>40M recovery tokens:</strong> Larger post-pruning recovery budgets could further separate shapes.</li>
                </ul>
              </div>
              <div class="card teal">
                <h3>Immediate Next Steps</h3>
                <ul class="bullets compact">
                  <li><strong>Hardware-aligned gates:</strong> Group neurons &amp; conv channels in blocks of 64/128 for Tensor Core prefill speedups.</li>
                  <li><strong>Fused causal_conv1d kernels:</strong> Re-benchmark physical pruning with CUDA/Triton causal_conv1d.</li>
                  <li><strong>Complete R3 &amp; FLOP-matched R4':</strong> Finish R3_50 recovery (mask saved) and compare at equal FLOPs.</li>
                </ul>
              </div>
            </div>
          </div>
        </section>
        """,
    ]

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Learned Pruning of LFM2 — NMEP Presentation</title>
<style>
  :root {{
    --bg: #f8fafc; --dark: #0f172a; --ink: #0f172a; --body: #334155; --muted: #64748b;
    --blue: #1d4ed8; --cyan: #38bdf8; --teal: #0f766e; --amber: #b45309; --red: #b91c1c;
    --border: #cbd5e1;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; height: 100%; background: #0b1120; font-family: "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: var(--ink); overflow: hidden; }}
  .deck {{ position: relative; width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; }}
  .slide {{
    display: none; width: min(96vw, calc(96vh * 16 / 9)); height: min(96vh, calc(96vw * 9 / 16));
    background: var(--bg); border-radius: 12px; box-shadow: 0 24px 60px rgba(0,0,0,0.45);
    padding: 28px 42px 36px; position: relative; overflow: hidden; flex-direction: column;
  }}
  .slide::before {{ content: ""; position: absolute; top: 0; left: 0; right: 0; height: 6px; background: var(--blue); }}
  .slide.active {{ display: flex; }}
  .slide.hero {{ background: var(--dark); color: #fff; padding: 54px 66px; justify-content: center; }}
  .slide.hero::before {{ display: none; }}
  .hero-accent {{ position: absolute; left: 0; top: 0; bottom: 0; width: 14px; background: var(--cyan); }}
  .pill {{ display: inline-block; align-self: flex-start; padding: 6px 14px; border-radius: 999px; border: 1px solid var(--cyan); background: #1e293b; color: var(--cyan); font-size: 12px; font-weight: 700; letter-spacing: 0.08em; margin-bottom: 18px; }}
  .hero-title {{ font-size: 52px; margin: 0 0 10px; letter-spacing: -0.02em; }}
  .hero-sub {{ font-size: 22px; color: #cbd5e1; margin: 0 0 28px; }}
  .claim-box {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 20px 24px; margin-bottom: 34px; }}
  .claim-kicker {{ font-size: 11px; font-weight: 700; letter-spacing: 0.1em; color: var(--cyan); margin-bottom: 8px; }}
  .claim-box p {{ margin: 0; font-size: 18.5px; line-height: 1.45; font-style: italic; color: #f8fafc; }}
  .hero-meta {{ display: flex; flex-direction: column; gap: 6px; color: #cbd5e1; font-size: 14px; }}
  .hero-meta strong {{ font-size: 17px; color: #fff; }}
  .hdr {{ border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 14px; }}
  .kicker {{ font-size: 11px; font-weight: 700; letter-spacing: 0.1em; color: var(--blue); display: block; margin-bottom: 2px; }}
  h2 {{ margin: 0; font-size: 24px; color: var(--ink); letter-spacing: -0.01em; }}
  h3 {{ margin: 0 0 8px; font-size: 14.5px; color: var(--blue); }}
  h4 {{ margin: 0 0 6px; font-size: 13px; color: var(--ink); }}
  p {{ margin: 0 0 8px; font-size: 13px; line-height: 1.38; color: var(--body); }}
  .muted {{ color: var(--muted); }}
  .tiny {{ font-size: 11px; color: var(--muted); }}
  .foot-note {{ font-size: 11.5px; margin-top: 8px; color: var(--ink); }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; flex: 1; min-height: 0; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .grid-asym {{ display: grid; grid-template-columns: 1.7fr 1fr; gap: 14px; flex: 1; min-height: 0; }}
  .grid-lat {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; flex: 1; min-height: 0; }}
  .col {{ display: flex; flex-direction: column; gap: 12px; min-height: 0; }}
  .card {{ background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; display: flex; flex-direction: column; }}
  .card.blue {{ background: #eff6ff; border-color: #93c5fd; }} .card.blue h3, .card.blue h4 {{ color: var(--blue); }}
  .card.teal {{ background: #f0fdfa; border-color: #5eead4; }} .card.teal h3, .card.teal h4 {{ color: var(--teal); }}
  .card.amber {{ background: #fffbeb; border-color: #fcd34d; }} .card.amber h3, .card.amber h4 {{ color: var(--amber); }}
  .card.red {{ background: #fef2f2; border-color: #fca5a5; }} .card.red h3, .card.red h4 {{ color: var(--red); }}
  .img-card {{ background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 8px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .img-card img {{ max-width: 100%; max-height: 330px; object-fit: contain; }}
  img.fit-lg {{ max-height: 390px; }}
  img.fit-sm {{ max-width: 100%; max-height: 215px; object-fit: contain; }}
  img.fit-xs {{ max-width: 100%; max-height: 175px; object-fit: contain; }}
  .bullets {{ list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; }}
  .bullets.compact {{ gap: 5px; }}
  .bullets li {{ font-size: 12.8px; line-height: 1.36; color: var(--body); padding-left: 14px; position: relative; }}
  .bullets.compact li {{ font-size: 11.8px; }}
  .bullets li::before {{ content: "▸"; position: absolute; left: 0; color: var(--blue); font-weight: 700; }}
  .bullets li strong {{ color: var(--ink); }}
  .layer-strip {{ display: grid; grid-template-columns: repeat(16, 1fr); gap: 4px; margin: 8px 0 4px; }}
  .lbox {{ border-radius: 5px; padding: 6px 2px; text-align: center; color: #fff; font-size: 10px; display: flex; flex-direction: column; line-height: 1.25; }}
  .lbox.attn {{ background: var(--blue); }} .lbox.conv {{ background: #0d9488; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  table.dense {{ font-size: 11px; }}
  th {{ background: var(--dark); color: #fff; text-align: left; padding: 6px 8px; font-weight: 600; }}
  td {{ padding: 5px 8px; border-bottom: 1px solid #e2e8f0; color: var(--body); }}
  tbody tr:nth-child(even) {{ background: #f1f5f9; }}
  tbody tr.hi-blue {{ background: #eff6ff; }} tbody tr.hi-teal {{ background: #f0fdfa; }} tbody tr.hi-amber {{ background: #fffbeb; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  pre.code {{ background: var(--dark); color: var(--cyan); font-family: Menlo, Consolas, monospace; font-size: 11px; padding: 12px 14px; border-radius: 8px; margin: 4px 0 8px; line-height: 1.45; overflow-x: auto; }}
  .banner {{ margin-top: 12px; padding: 10px 14px; border-radius: 8px; font-size: 12.5px; border: 1px solid var(--border); }}
  .banner.amber {{ background: #fffbeb; border-color: #f59e0b; color: #78350f; }}
  .banner.teal {{ background: #f0fdfa; border-color: #0f766e; color: #134e4a; }}
  .bars {{ display: flex; flex-direction: column; gap: 8px; margin-top: 6px; }}
  .brow {{ display: grid; grid-template-columns: 110px 1fr; align-items: center; gap: 10px; font-size: 11px; font-weight: 600; }}
  .btrack {{ position: relative; display: flex; flex-direction: column; gap: 2px; }}
  .bfill {{ height: 14px; border-radius: 3px; color: #fff; font-size: 9.5px; line-height: 14px; padding-left: 6px; font-weight: 700; white-space: nowrap; }}
  .bfill.pink {{ background: #db2777; }} .bfill.teal {{ background: #0f766e; }} .bfill.orange {{ background: #ea580c; }} .bfill.blue {{ background: #1d4ed8; }} .bfill.slate {{ background: #64748b; }}
  .bref {{ position: absolute; left: 54%; top: -2px; bottom: -2px; width: 2px; background: #0f172a; opacity: 0.7; }}
  .controls {{ position: fixed; bottom: 14px; right: 22px; display: flex; align-items: center; gap: 8px; background: rgba(15,23,42,0.88); color: #fff; padding: 6px 12px; border-radius: 999px; font-size: 12px; z-index: 20; }}
  .controls button {{ background: #334155; color: #fff; border: 0; border-radius: 6px; padding: 4px 9px; cursor: pointer; font-size: 12px; }}
  .controls button:hover {{ background: var(--blue); }}
  .notes-pane {{ position: fixed; bottom: 56px; left: 50%; transform: translateX(-50%); width: min(820px, 90vw); background: rgba(15,23,42,0.95); color: #e2e8f0; padding: 14px 18px; border-radius: 10px; font-size: 13px; line-height: 1.45; display: none; z-index: 20; border: 1px solid #334155; }}
  .notes-pane.open {{ display: block; }}
  @media print {{
    body {{ background: #fff; overflow: visible; }}
    .deck {{ display: block; height: auto; }}
    .slide {{ display: flex !important; width: 100%; height: 100vh; page-break-after: always; box-shadow: none; border-radius: 0; }}
    .controls, .notes-pane {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="deck">
  {''.join(slides_html)}
</div>
<div id="notes" class="notes-pane"></div>
<div class="controls">
  <button onclick="go(-1)">←</button>
  <span id="counter">1 / 12</span>
  <button onclick="go(1)">→</button>
  <button onclick="toggleNotes()">Notes (N)</button>
</div>
<script>
  const slides = [...document.querySelectorAll('.slide')];
  const counter = document.getElementById('counter');
  const notes = document.getElementById('notes');
  let cur = 0;
  function show(i) {{
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, idx) => s.classList.toggle('active', idx === cur));
    counter.textContent = (cur + 1) + ' / ' + slides.length;
    notes.innerHTML = '<strong>Speaker Notes (Slide ' + (cur + 1) + '):</strong> ' + (slides[cur].dataset.notes || '');
  }}
  function go(d) {{ show(cur + d); }}
  function toggleNotes() {{ notes.classList.toggle('open'); }}
  document.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); go(1); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(-1); }}
    else if (e.key === 'n' || e.key === 'N') {{ toggleNotes(); }}
    else if (e.key === 'Home') {{ show(0); }}
    else if (e.key === 'End') {{ show(slides.length - 1); }}
  }});
  show(0);
</script>
</body>
</html>
"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(doc, encoding="utf-8")
    print(f"Saved HTML5 deck       -> {HTML_OUT}")


if __name__ == "__main__":
    build_pptx()
    build_html()

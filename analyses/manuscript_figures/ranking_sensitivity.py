"""Fig. 3 (`fig:ranking-sensitivity`): evaluation choices change which model performs best.

Reads only the exported census and ranking-sensitivity source data; nothing is recomputed here:

    A  workflow: literature protocols → protocol implementation → benchmark evaluation (B–E)
    B  all-pairs disagreement: fraction of protocol pairs selecting a different winning model, per benchmark task
    C  single-choice sensitivity: fraction of single-choice pairs selecting a different winning model (3 × 5 matrix)
    D  concrete contrasts: selected single-choice option pairs across the three tasks
    E  rank-reversal examples: two model rank bump plots illustrating single-choice winner reversals

From the repository root:

    uv run python -m analyses.manuscript_figures.ranking_sensitivity \\
      --ranking figures/ranking-sensitivity-atlas/source-data
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from analyses.figure_style import (
    BASE_SIZE,
    BENCHMARK_TASK_COLORS,
    LIGHT,
    SMALL_SIZE,
    TAG_SIZE,
    TEXT_WIDTH_IN,
    colors,
    font_family,
    stage_tokens,
)
from analyses.manuscript_figures.evaluation_practice import (
    DEFAULT_CENSUS,
    SCOPE_AUDIT,
    disagreement_data,
    draw_horizontal_flow,
    draw_section_badge,
    workflow_numbers,
)
from analyses.manuscript_figures.ranking_supplement import contrast_data
from analyses.ranking_sensitivity.atlas_figures import MODEL_LABELS
from analyses.vocabulary import BENCHMARK_TASKS, CENSUS_TASKS

DEFAULT_OUTPUT = Path("figures/ranking-sensitivity")
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FIGURE_HEIGHT_IN = 5.58


def _rel_luminance(color_hex: str) -> float:
    r, g, b = to_rgb(color_hex)

    def _lin(ch: float) -> float:
        return ch / 12.92 if ch <= 0.03928 else ((ch + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _text_width_pt(fig: Any, ax: Any, text: str, **kwargs: Any) -> float:
    t = ax.text(0, 0, text, **kwargs)
    fig.canvas.draw()
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    t.remove()
    return bb.width * 72.0 / fig.dpi


def _draw_two_protocol_header(
    fig: Any,
    rect: tuple[float, float, float, float],
    *,
    title_bold: str,
    title_sub: str,
    row1: list[tuple[str, bool, str]],
    row2: list[tuple[str, bool, str]],
    box_ws: list[float],
    arrow_x_frac: float,
    dark: bool,
    fam: str,
) -> None:
    c = colors(dark)
    stages = stage_tokens(dark)
    card_bg = "#141923" if dark else "#FFFFFF"
    fixed_edge = "#475569" if dark else "#CBD5E1"
    fixed_ink = "#94A3B8" if dark else "#64748B"

    ax = fig.add_axes(rect)
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    w_pt = rect[2] * TEXT_WIDTH_IN * 72.0
    h_pt = rect[3] * fig.get_figheight() * 72.0
    ax.set_xlim(0, w_pt)
    ax.set_ylim(0, h_pt)

    ax.text(
        w_pt / 2,
        h_pt - 4.5,
        f"{title_bold} ({title_sub})",
        ha="center",
        va="center",
        fontsize=SMALL_SIZE,
        fontweight="bold",
        family=fam,
        color=c["foreground"],
    )

    gap = 1.8
    eg_w = 13.5
    seq_w = sum(box_ws) + gap * (len(box_ws) - 1)
    start_x = (w_pt - (eg_w + seq_w)) / 2 + eg_w
    ph = 9.6
    y1 = h_pt - 16.2
    y2 = h_pt - 27.6

    ax.text(
        start_x - 3.5,
        0.5 * (y1 + y2),
        "e.g.",
        ha="right",
        va="center",
        fontsize=SMALL_SIZE - 0.85,
        style="italic",
        family=fam,
        color=fixed_ink,
    )

    for y_row, cells in ((y1, row1), (y2, row2)):
        ax.plot([start_x + 2.0, start_x + seq_w - 2.0], [y_row, y_row], color=fixed_edge, linewidth=0.75, zorder=2)
        sx = start_x
        for (txt, differs, st_key), bw in zip(cells, box_ws, strict=True):
            st = stages[st_key]
            if differs:
                fill, edge, lw, ink, wt = st["chip_bg"], st["accent"], 0.85, st["accent_text"], "bold"
            else:
                fill, edge, lw, ink, wt = card_bg, fixed_edge, 0.55, fixed_ink, "normal"
            ax.add_patch(
                FancyBboxPatch(
                    (sx, y_row - ph / 2),
                    bw,
                    ph,
                    boxstyle="round,pad=0,rounding_size=1.8",
                    facecolor=fill,
                    edgecolor=edge,
                    linewidth=lw,
                    zorder=3,
                )
            )
            ax.text(
                sx + bw / 2,
                y_row,
                txt,
                ha="center",
                va="center",
                fontsize=SMALL_SIZE - 1.15,
                fontweight=wt,
                family=fam,
                color=ink,
                zorder=4,
            )
            sx += bw + gap

    ax_x = arrow_x_frac * w_pt
    ax.add_patch(
        FancyArrowPatch(
            (ax_x, y2 - ph / 2 - 1.2),
            (ax_x, 0.5),
            arrowstyle="-|>,head_length=2.8,head_width=1.9",
            linewidth=0.75,
            color=c["muted"],
            zorder=2,
            clip_on=False,
        )
    )


def _draw_single_bump(
    fig: Any,
    col_x: float,
    col_w: float,
    e_body_bot: float,
    e_body_top: float,
    df: pd.DataFrame,
    *,
    task_id: str,
    task_title: str,
    fixed_text: str,
    comp_name: str,
    badges: list[tuple[str, str]],
    label_a: str,
    label_b: str,
    dark: bool,
    fam: str,
) -> None:
    c = colors(dark)
    bg_line = "#374151" if dark else "#CBD5E1"
    win_colors = ("#F8FAFC", "#FB7185") if dark else ("#0F172A", "#BE123C")
    fig_w_pt, fig_h_pt = fig.get_figwidth() * 72.0, fig.get_figheight() * 72.0

    top_h = 31.0 / fig_h_pt
    bot_h = 15.0 / fig_h_pt
    bump_rect = (col_x, e_body_bot + bot_h, col_w, (e_body_top - top_h) - (e_body_bot + bot_h))

    ax = fig.add_axes(bump_rect)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor(c["background"])

    n_models = len(df)
    ax.set_xlim(-0.88, 2.15)
    ax.set_ylim(n_models + 0.60, 0.30)
    ax.set_xticks([])
    ax.set_yticks([])

    for xv in (0.0, 1.0):
        ax.plot([xv, xv], [1.0, n_models], color=c["grid"], linewidth=0.7, zorder=1)

    for r in df.itertuples(index=False):
        ra, rb = float(r.rank_a), float(r.rank_b)
        wa = str(r.winner_a).lower() == "true"
        wb = str(r.winner_b).lower() == "true"
        if not (wa or wb):
            ax.plot([0.0, 1.0], [ra, rb], color=bg_line, linewidth=0.75, zorder=2)
            ax.scatter([0.0, 1.0], [ra, rb], s=7.0, color=bg_line, zorder=2)

    used_left: set[int] = set()
    for r in df.itertuples(index=False):
        ra, rb = float(r.rank_a), float(r.rank_b)
        wa = str(r.winner_a).lower() == "true"
        wb = str(r.winner_b).lower() == "true"
        if not (wa or wb):
            continue
        used_left.add(round(ra))
        col = win_colors[0] if wa else win_colors[1]
        m_lbl = MODEL_LABELS.get(r.model, r.model)
        ax.plot([0.0, 1.0], [ra, rb], color=col, linewidth=1.7, zorder=4)
        ax.scatter([0.0, 1.0], [ra, rb], s=18, color=col, zorder=5)
        ax.text(
            -0.08,
            ra,
            f"#1 {m_lbl}" if wa else f"#{round(ra)}",
            ha="right",
            va="center",
            fontsize=SMALL_SIZE - 0.35,
            fontweight="bold" if wa else "normal",
            family=fam,
            color=col if wa else c["muted"],
            zorder=6,
            clip_on=False,
        )
        ax.text(
            1.08,
            rb,
            f"{m_lbl} #1" if wb else f"#{round(rb)}",
            ha="left",
            va="center",
            fontsize=SMALL_SIZE - 0.35,
            fontweight="bold" if wb else "normal",
            family=fam,
            color=col if wb else c["muted"],
            zorder=6,
            clip_on=False,
        )

    if n_models not in used_left:
        ax.text(
            -0.08,
            n_models,
            f"#{n_models}",
            ha="right",
            va="center",
            fontsize=SMALL_SIZE - 0.65,
            family=fam,
            color="#64748B" if dark else "#94A3B8",
        )

    col_w_pt = col_w * fig_w_pt
    xmid_pt = (0.5 - (-0.88)) / 3.03 * col_w_pt

    # Top header: task color swatch + bold task title, then `Fixed: ...` and `Varied: [badge] ...` together
    th_pt = top_h * fig_h_pt
    ax_h = fig.add_axes((col_x, e_body_top - top_h, col_w, top_h))
    ax_h.set_facecolor("none")
    for spine in ax_h.spines.values():
        spine.set_visible(False)
    ax_h.set_xticks([])
    ax_h.set_yticks([])
    ax_h.set_xlim(0, col_w_pt)
    ax_h.set_ylim(0, th_pt)

    title_w = _text_width_pt(fig, ax_h, task_title, fontsize=SMALL_SIZE - 0.1, fontweight="bold", family=fam)
    sw_w, sw_h = 8.4, 4.8
    sx = max(2.0, xmid_pt - (sw_w + 3.0 + title_w) / 2)
    ty = th_pt - 5.2
    ax_h.add_patch(
        Rectangle((sx, ty - sw_h / 2), sw_w, sw_h, facecolor=BENCHMARK_TASK_COLORS[task_id], edgecolor="none", zorder=5)
    )
    ax_h.text(
        sx + sw_w + 3.0,
        ty,
        task_title,
        ha="left",
        va="center",
        fontsize=SMALL_SIZE - 0.1,
        fontweight="bold",
        family=fam,
        color=c["foreground"],
        clip_on=False,
    )
    ax_h.text(
        xmid_pt,
        14.5,
        f"Fixed: {fixed_text}",
        ha="center",
        va="center",
        fontsize=SMALL_SIZE - 0.70,
        family=fam,
        color=c["muted"],
        clip_on=False,
    )

    pre_txt = "Varied: "
    pre_w = _text_width_pt(fig, ax_h, pre_txt, fontsize=SMALL_SIZE - 0.70, family=fam)
    b_ws = [9.0 if len(sec) == 1 else 11.8 for sec, _ in badges]
    b_gap = 1.3
    comp_w = _text_width_pt(fig, ax_h, comp_name, fontsize=SMALL_SIZE - 0.70, fontweight="bold", family=fam)
    tot_w = pre_w + sum(b_ws) + b_gap * max(0, len(b_ws) - 1) + 2.4 + comp_w
    cur_x = xmid_pt - tot_w / 2
    vy = 5.2
    ax_h.text(
        cur_x,
        vy,
        pre_txt,
        ha="left",
        va="center",
        fontsize=SMALL_SIZE - 0.70,
        family=fam,
        color=c["muted"],
        clip_on=False,
    )
    cur_x += pre_w
    for (sec, st_key), bw in zip(badges, b_ws, strict=True):
        draw_section_badge(ax_h, cur_x, vy, sec, st_key, dark=dark, fam=fam, h=6.8, fontsize=4.25, fixed_w=bw)
        cur_x += bw + b_gap
    ax_h.text(
        cur_x + 1.1,
        vy,
        comp_name,
        ha="left",
        va="center",
        fontsize=SMALL_SIZE - 0.70,
        fontweight="bold",
        family=fam,
        color=c["foreground"],
        clip_on=False,
    )

    # Bottom axis: bold `label_a vs. label_b`
    bh_pt = bot_h * fig_h_pt
    ax_bt = fig.add_axes((col_x, e_body_bot, col_w, bot_h))
    ax_bt.set_facecolor("none")
    for spine in ax_bt.spines.values():
        spine.set_visible(False)
    ax_bt.set_xticks([])
    ax_bt.set_yticks([])
    ax_bt.set_xlim(0, col_w_pt)
    ax_bt.set_ylim(0, bh_pt)

    is_multiline = "\n" in label_a or "\n" in label_b
    lbl_top_y = bh_pt - (1.2 if is_multiline else 3.2)
    vs_top_y = bh_pt - (3.6 if is_multiline else 3.5)
    ax_bt.text(
        xmid_pt - 6.0,
        lbl_top_y,
        label_a,
        ha="right",
        va="top",
        fontsize=SMALL_SIZE - 0.40,
        fontweight="bold",
        linespacing=0.95,
        family=fam,
        color=c["foreground"],
        clip_on=False,
    )
    ax_bt.text(
        xmid_pt,
        vs_top_y,
        "vs.",
        ha="center",
        va="top",
        fontsize=SMALL_SIZE - 0.85,
        style="italic",
        family=fam,
        color=c["muted"],
        clip_on=False,
    )
    ax_bt.text(
        xmid_pt + 6.0,
        lbl_top_y,
        label_b,
        ha="left",
        va="top",
        fontsize=SMALL_SIZE - 0.40,
        fontweight="bold",
        linespacing=0.95,
        family=fam,
        color=c["foreground"],
        clip_on=False,
    )


def ranking_sensitivity_figure(
    census: Path,
    ranking: Path,
    *,
    dark: bool = False,
    scope_audit: Path = SCOPE_AUDIT,
) -> Any:
    """Compose Fig. 3 (Ranking sensitivity + inline comparison headers + concrete contrasts + bump plots)."""
    numbers = workflow_numbers(census, ranking, scope_audit=scope_audit)
    disagreement = pd.read_csv(ranking / "task-protocol-disagreement.csv")
    factors = pd.read_csv(ranking / "factor-sensitivity.csv")
    contrasts = pd.read_csv(ranking / "concrete-factor-contrasts.csv", keep_default_na=False)
    bump_src = pd.read_csv(ranking / "bump-plot-source.csv", keep_default_na=False)
    shares = pd.read_csv(ranking / "winner-shares.csv")

    c = colors(dark)
    stages = stage_tokens(dark)
    fam = font_family()
    fig_h = FIGURE_HEIGHT_IN
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, fig_h), dpi=300, facecolor=c["background"])
    height_pt = fig_h * 72.0
    width_pt = TEXT_WIDTH_IN * 72.0
    tag_x = 0.008

    # 1. Panel A: Ranking workflow with per-task model, protocol, and unique-pair counts
    wf_pt = 55.0
    wf_bottom = 1.0 - (3.0 + wf_pt) / height_pt
    dis = disagreement_data(disagreement)
    per_task_stats = {}
    for task in BENCHMARK_TASKS:
        sub_s = shares[shares["task"] == task]
        sub_d = dis[dis["task"] == task]
        per_task_stats[task] = (
            str(int(sub_s["model"].nunique())),
            str(int(sub_s["n_protocols"].max())),
            f"{int(sub_d['n_protocol_pairs'].iloc[0]):,}",
        )

    short_task_names = {
        "essential_perturbation_generalization": "Genetic, few-shot",
        "genetic_context_transfer": "Genetic, zero-shot",
        "chemical_context_transfer": "Chemical, zero-shot",
    }
    logo_path = ASSETS_DIR / ("scPertEval-logo-dark.png" if dark else "scPertEval-logo-light.png")
    boxes_a = [
        (
            "Literature protocols",
            [
                (f"{numbers['distinct_protocols']:,}", "distinct protocols"),
                (f"{numbers['recurring_protocols']}", "in at least 2 studies"),
            ],
        ),
        (
            "Protocol implementation",
            [
                (
                    "__LOGO__",
                    (f"{numbers['implemented_protocols']} of {numbers['recurring_protocols']}", "implemented via"),
                    logo_path,
                ),
            ],
        ),
        (
            "Model benchmark (B\u2013E)",
            [
                (
                    short_task_names[t],
                    *per_task_stats[t],
                    BENCHMARK_TASK_COLORS[t],
                    CENSUS_TASKS[t].endswith("Few-shot"),
                )
                for t in BENCHMARK_TASKS
            ],
        ),
    ]
    draw_horizontal_flow(
        fig,
        (0.0, wf_bottom, 1.0, wf_pt / height_pt),
        boxes_a,
        box_weights=[0.64, 0.72, 1.64],
        dark=dark,
        tag="A",
        tag_x=tag_x,
    )

    # 2. Inline comparison headers + 5-slot pipeline schematics aligned 1-to-1 with Panel C columns
    x0_b = 0.190
    x_max = 1.05
    bars_w = 0.268
    x0_c = 0.498
    heat_w = 0.992 - x0_c

    hdr_c_pt = 42.0
    hdr_top = wf_bottom - 9.0 / height_pt
    hdr_c_bot = hdr_top - hdr_c_pt / height_pt

    bc_top = hdr_c_bot - 2.0 / height_pt
    bc_header_pt = 38.0
    bc_panel_top = bc_top - bc_header_pt / height_pt
    bc_panel_h = 72.0 / height_pt
    bc_panel_bottom = bc_panel_top - bc_panel_h

    left_w = (x0_b + bars_w) - 0.032
    left_arrow_frac = ((x0_b + bars_w * (0.45 / x_max)) - 0.032) / left_w
    _draw_two_protocol_header(
        fig,
        (0.032, bc_panel_top + 3.0 / height_pt, left_w, hdr_top - (bc_panel_top + 3.0 / height_pt)),
        title_bold="All protocol pairs",
        title_sub="differ in one or more choices",
        row1=[
            ("All genes", True, "representation"),
            ("Pseudobulk", True, "representation"),
            ("Ctrl-cent.", True, "representation"),
            ("Pearson", True, "metrics"),
            ("Mean", False, "reporting"),
        ],
        row2=[
            ("2,000 HVGs", True, "representation"),
            ("Single-cell", True, "representation"),
            ("Uncentered", True, "representation"),
            ("MMD", True, "metrics"),
            ("Mean", False, "reporting"),
        ],
        box_ws=[38.0, 36.5, 36.5, 28.0, 23.0],
        arrow_x_frac=left_arrow_frac,
        dark=dark,
        fam=fam,
    )

    # Panel C column geometry (exact 5-slot pipeline order 2.2 | 2.4+3 | 2.5 | 3 | 5.2,
    # shared across top schematic, headers, and bar lanes for exact 1-to-1 alignment)
    cw_total_pt = heat_w * width_pt
    cell_gap_pt = 4.2
    cell_w_pt = (cw_total_pt - 4 * cell_gap_pt) / 5.0
    col_lefts = [i * (cell_w_pt + cell_gap_pt) for i in range(5)]
    col_centers = [x + cell_w_pt / 2 for x in col_lefts]

    card_bg = "#141923" if dark else "#FFFFFF"
    fixed_edge = "#475569" if dark else "#CBD5E1"
    fixed_ink = "#94A3B8" if dark else "#64748B"

    ax_c_top = fig.add_axes((x0_c, hdr_c_bot, heat_w, hdr_c_pt / height_pt))
    ax_c_top.set_facecolor("none")
    for spine in ax_c_top.spines.values():
        spine.set_visible(False)
    ax_c_top.set_xticks([])
    ax_c_top.set_yticks([])
    ax_c_top.set_xlim(0, cw_total_pt)
    ax_c_top.set_ylim(0, hdr_c_pt)

    ax_c_top.text(
        cw_total_pt / 2,
        hdr_c_pt - 4.5,
        "Matched protocol pairs (one choice or coupled set varied)",
        ha="center",
        va="center",
        fontsize=SMALL_SIZE - 0.15,
        fontweight="bold",
        family=fam,
        color=c["foreground"],
    )

    ph = 9.6
    y1 = hdr_c_pt - 16.2
    y2 = hdr_c_pt - 27.6
    pill_w = min(cell_w_pt - 0.4, (cw_total_pt - 4 * 2.6) / 5.0 - 1.4)

    ax_c_top.text(
        -2.4,
        0.5 * (y1 + y2),
        "e.g.",
        ha="right",
        va="center",
        fontsize=SMALL_SIZE - 0.9,
        style="italic",
        family=fam,
        color=fixed_ink,
        clip_on=False,
    )

    c_row1 = [
        ("All genes", True, "representation"),
        ("Pseudobulk", False, "representation"),
        ("Uncentered", False, "representation"),
        ("R\u00b2", False, "metrics"),
        ("Mean", False, "reporting"),
    ]
    c_row2 = [
        ("Top-50 DEGs", True, "representation"),
        ("Pseudobulk", False, "representation"),
        ("Uncentered", False, "representation"),
        ("R\u00b2", False, "metrics"),
        ("Mean", False, "reporting"),
    ]
    for y_row, cells in ((y1, c_row1), (y2, c_row2)):
        ax_c_top.plot([col_centers[0], col_centers[4]], [y_row, y_row], color=fixed_edge, linewidth=0.75, zorder=2)
        for col_i, (txt, differs, st_key) in enumerate(cells):
            st = stages[st_key]
            if differs:
                fill, edge, lw, ink, wt = st["chip_bg"], st["accent"], 0.85, st["accent_text"], "bold"
            else:
                fill, edge, lw, ink, wt = card_bg, fixed_edge, 0.55, fixed_ink, "normal"
            px = col_centers[col_i] - pill_w / 2
            ax_c_top.add_patch(
                FancyBboxPatch(
                    (px, y_row - ph / 2),
                    pill_w,
                    ph,
                    boxstyle="round,pad=0,rounding_size=1.8",
                    facecolor=fill,
                    edgecolor=edge,
                    linewidth=lw,
                    zorder=3,
                )
            )
            ax_c_top.text(
                col_centers[col_i],
                y_row,
                txt,
                ha="center",
                va="center",
                fontsize=SMALL_SIZE - 1.15,
                fontweight=wt,
                family=fam,
                color=ink,
                zorder=4,
            )

    ax_c_top.add_patch(
        FancyArrowPatch(
            (cw_total_pt / 2, y2 - ph / 2 - 1.2),
            (cw_total_pt / 2, 0.5),
            arrowstyle="-|>,head_length=2.6,head_width=1.8",
            linewidth=0.75,
            color=c["muted"],
            zorder=2,
            clip_on=False,
        )
    )

    # 3. Panels B & C (shared horizontal row dividers + consistent task-colored 0-100% bars)
    n_tasks = len(BENCHMARK_TASKS)
    y_pos = [n_tasks - 1 - i for i in range(n_tasks)]
    lane_bg = "#141923" if dark else "#F8FAFC"
    zero_col = "#64748B" if dark else "#94A3B8"
    bc_sep_col = "#242D3D" if dark else "#DCE2EA"
    lane_sep_col = "#1E2636" if dark else "#E5EAF0"

    ax_bg = fig.add_axes((0.028, bc_panel_bottom, 0.992 - 0.028, bc_panel_h))
    ax_bg.set_facecolor("none")
    for spine in ax_bg.spines.values():
        spine.set_visible(False)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(-0.5, n_tasks - 0.5)
    ax_bg.set_xticks([])
    ax_bg.set_yticks([])
    for sep_y in (0.5, 1.5):
        ax_bg.axhline(sep_y, color=bc_sep_col, linewidth=0.55, zorder=0)

    ax_b = fig.add_axes((x0_b, bc_panel_bottom, bars_w, bc_panel_h))
    ax_b.set_facecolor("none")
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    ax_b.set_xlim(0, x_max)
    ax_b.set_ylim(-0.5, n_tasks - 0.5)
    ax_b.axvline(0.0, color=zero_col, linewidth=0.55, zorder=1)
    ax_b.axvline(0.5, color=c["grid"], linewidth=0.45, linestyle=":", zorder=0)
    ax_b.axvline(1.0, color=c["grid"], linewidth=0.45, linestyle=":", zorder=0)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(
        [short_task_names[t] for t in BENCHMARK_TASKS], fontsize=BASE_SIZE - 0.4, family=fam, color=c["foreground"]
    )
    ax_b.tick_params(axis="y", length=0, pad=5)
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_xticklabels(["0%", "50%", "100%"], fontsize=BASE_SIZE - 0.5, family=fam, color=c["foreground"])
    ax_b.tick_params(axis="x", length=0, pad=2)

    for i, row in enumerate(dis.itertuples(index=False)):
        y = n_tasks - 1 - i
        rate = float(row.winner_disagreement_rate)
        ax_b.barh(y, rate, height=0.60, color=BENCHMARK_TASK_COLORS[row.task], edgecolor="none", zorder=2)
        ax_b.text(
            rate + 0.03,
            y,
            f"{rate:.0%}",
            ha="left",
            va="center",
            fontsize=SMALL_SIZE,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )

    cleaned_f = factors.assign(
        n_matched_contrasts=factors["n_matched_contrasts"].astype(int),
        n_winner_changes=factors["n_winner_changes"].replace({"True": 1, "False": 0, True: 1, False: 0}).astype(int),
    )

    c_cols = [
        (
            [("2.2", "representation")],
            "Feature\nselection &\nweighting",
            ["feature_panel", "target_policy", "weighting"],
        ),
        (
            [("2.3", "representation"), ("2.4", "representation"), ("3", "metrics")],
            "Embedding +\npopulation\nsummarization\n+ metric",
            ["evaluation_family"],
        ),
        ([("2.5", "representation")], "Perturbation\neffect isolation", ["centering"]),
        ([("3", "metrics")], "Metric", ["score_function"]),
        ([("5.2", "reporting")], "Aggregation", ["aggregation"]),
    ]

    ax_c = fig.add_axes((x0_c, bc_panel_bottom, heat_w, bc_panel_h))
    ax_c.set_facecolor("none")
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    ax_c.set_xlim(0, cw_total_pt)
    ax_c.set_ylim(-0.5, n_tasks - 0.5)
    ax_c.set_xticks([])
    ax_c.set_yticks([])

    ax_c_hdr = fig.add_axes((x0_c, bc_panel_top, heat_w, bc_header_pt / height_pt))
    ax_c_hdr.set_facecolor("none")
    for spine in ax_c_hdr.spines.values():
        spine.set_visible(False)
    ax_c_hdr.set_xticks([])
    ax_c_hdr.set_yticks([])
    ax_c_hdr.set_xlim(0, cw_total_pt)
    ax_c_hdr.set_ylim(0, bc_header_pt)

    # Subtle dotted vertical guides framing the coupled column (index 1)
    for gx_pt in (col_lefts[1] - cell_gap_pt / 2, col_lefts[1] + cell_w_pt + cell_gap_pt / 2):
        ax_c_hdr.plot([gx_pt, gx_pt], [0.0, bc_header_pt], color=c["muted"], linewidth=0.55, linestyle=":", zorder=1)
        ax_c.plot([gx_pt, gx_pt], [-0.46, n_tasks - 0.54], color=c["muted"], linewidth=0.55, linestyle=":", zorder=1)

    for col_idx, (col_badges, col_title, factor_keys) in enumerate(c_cols):
        cx_pt = col_lefts[col_idx]
        cc_pt = col_centers[col_idx]
        if len(col_badges) == 1:
            st = stages[col_badges[0][1]]
            ax_c_hdr.plot(
                [cx_pt + 1.0, cx_pt + cell_w_pt - 1.0],
                [1.2, 1.2],
                color=st["accent"],
                linewidth=1.6,
                solid_capstyle="butt",
            )
            sec, st_key = col_badges[0]
            bw = 14.5
            draw_section_badge(
                ax_c_hdr,
                cc_pt - bw / 2,
                bc_header_pt - 4.0,
                sec,
                st_key,
                dark=dark,
                fam=fam,
                h=7.8,
                fontsize=4.9,
                fixed_w=bw,
            )
        else:
            st0 = stages[col_badges[0][1]]
            st1 = stages[col_badges[-1][1]]
            ax_c_hdr.plot(
                [cx_pt + 1.0, cc_pt + 4.5], [1.2, 1.2], color=st0["accent"], linewidth=1.6, solid_capstyle="butt"
            )
            ax_c_hdr.plot(
                [cc_pt + 4.5, cx_pt + cell_w_pt - 1.0],
                [1.2, 1.2],
                color=st1["accent"],
                linewidth=1.6,
                solid_capstyle="butt",
            )
            b_ws = [9.8 if len(sec) == 1 else 13.0 for sec, _ in col_badges]
            b_gap = 1.6
            tot_bw = sum(b_ws) + b_gap * (len(col_badges) - 1)
            cur_bx = cc_pt - tot_bw / 2
            for (sec, st_key), bw in zip(col_badges, b_ws, strict=True):
                draw_section_badge(
                    ax_c_hdr,
                    cur_bx,
                    bc_header_pt - 4.0,
                    sec,
                    st_key,
                    dark=dark,
                    fam=fam,
                    h=7.6,
                    fontsize=4.55,
                    fixed_w=bw,
                )
                cur_bx += bw + b_gap

        ax_c_hdr.text(
            cc_pt,
            3.5,
            col_title,
            ha="center",
            va="bottom",
            fontsize=SMALL_SIZE - 0.55,
            fontweight="bold",
            linespacing=0.96,
            family=fam,
            color=c["foreground"],
            clip_on=False,
        )

        pad_x = 1.5
        bx0 = cx_pt + pad_x
        bw_full = cell_w_pt - 2 * pad_x
        ax_c.add_patch(
            Rectangle((cx_pt, -0.46), cell_w_pt, n_tasks - 0.08, facecolor=lane_bg, edgecolor="none", zorder=0)
        )
        ax_c.plot([bx0, bx0], [-0.46, n_tasks - 0.54], color=zero_col, linewidth=0.55, zorder=1)
        ax_c.plot(
            [bx0 + 0.5 * bw_full, bx0 + 0.5 * bw_full],
            [-0.46, n_tasks - 0.54],
            color=c["grid"],
            linewidth=0.50,
            linestyle=":",
            zorder=1,
        )
        for sep_y in (0.5, 1.5):
            ax_c.plot([cx_pt, cx_pt + cell_w_pt], [sep_y, sep_y], color=lane_sep_col, linewidth=0.50, zorder=1)

        ax_c.text(
            bx0,
            -0.56,
            "0%",
            ha="left",
            va="top",
            fontsize=SMALL_SIZE - 1.25,
            family=fam,
            color=c["muted"],
            clip_on=False,
        )
        ax_c.text(
            bx0 + bw_full,
            -0.56,
            "100%",
            ha="right",
            va="top",
            fontsize=SMALL_SIZE - 1.25,
            family=fam,
            color=c["muted"],
            clip_on=False,
        )

        sub_f = (
            cleaned_f[cleaned_f["factor"].isin(factor_keys)]
            .groupby("task")[["n_matched_contrasts", "n_winner_changes"]]
            .sum()
        )
        for row_idx, task in enumerate(BENCHMARK_TASKS):
            y = n_tasks - 1 - row_idx
            n = int(sub_f.loc[task, "n_matched_contrasts"]) if task in sub_f.index else 0
            k = int(sub_f.loc[task, "n_winner_changes"]) if task in sub_f.index else 0
            rate = k / n if n else 0.0
            tcol = BENCHMARK_TASK_COLORS[task]
            bar_is_dark = _rel_luminance(tcol) < 0.25

            bar_h = 0.60
            if rate > 0:
                ax_c.add_patch(
                    Rectangle((bx0, y - bar_h / 2), rate * bw_full, bar_h, facecolor=tcol, edgecolor="none", zorder=2)
                )
            else:
                ax_c.plot(
                    [bx0, bx0], [y - 0.18, y + 0.18], color=tcol, linewidth=1.35, solid_capstyle="round", zorder=3
                )

            if rate >= 0.55:
                ax_c.text(
                    bx0 + rate * bw_full - 2.2,
                    y,
                    f"{rate:.0%}",
                    ha="right",
                    va="center",
                    fontsize=SMALL_SIZE - 0.55,
                    family=fam,
                    color="#FFFFFF" if bar_is_dark else LIGHT["foreground"],
                    zorder=3,
                )
            elif rate > 0:
                ax_c.text(
                    bx0 + rate * bw_full + 2.2,
                    y,
                    f"{rate:.0%}",
                    ha="left",
                    va="center",
                    fontsize=SMALL_SIZE - 0.55,
                    family=fam,
                    color=c["foreground"],
                    zorder=3,
                )

    bc_title_y = bc_panel_bottom - 11.5 / height_pt
    fig.text(
        x0_b + bars_w * (0.5 / x_max),
        bc_title_y,
        "Fraction of protocol pairs selecting\na different winning model",
        ha="center",
        va="top",
        fontsize=BASE_SIZE - 0.25,
        linespacing=1.10,
        family=fam,
        color=c["foreground"],
    )
    fig.text(
        x0_c + heat_w / 2,
        bc_title_y,
        "Fraction of matched protocol pairs selecting\na different winning model",
        ha="center",
        va="top",
        fontsize=BASE_SIZE - 0.25,
        linespacing=1.10,
        family=fam,
        color=c["foreground"],
    )
    for tag, xp in (("B", tag_x), ("C", x0_c - 0.022)):
        fig.text(
            xp,
            hdr_top + 1.0 / height_pt,
            tag,
            fontsize=TAG_SIZE,
            fontweight="bold",
            va="top",
            ha="left",
            family=fam,
            color=c["foreground"],
        )

    # 4. Panel D (3 separated task bar columns) & Panel E (2 model rank-reversal bump plots)
    de_top = bc_panel_bottom - 34.0 / height_pt
    de_bottom = 29.0 / height_pt
    de_h = de_top - de_bottom

    _, points_all = (
        contrast_data(contrasts)
        if not contrasts.empty
        else (
            pd.DataFrame(columns=["contrast", "rate", "label"]),
            pd.DataFrame(columns=["contrast", "task", "winner_change_rate"]),
        )
    )

    # Each row: (raw_name, badges, display_label, y_coord, is_coupled)
    selected_switches = [
        ("All genes \u2194 2,000 HVGs", [("2.2", "representation")], "All genes vs. 2,000 HVGs", 6.45, False),
        ("All genes \u2194 Top-50 DEGs", [("2.2", "representation")], "All genes vs. Top-50 DEGs", 5.45, False),
        (
            "Control-centered \u2194 Uncentered",
            [("2.5", "representation")],
            "Uncentered vs. Control-centered",
            4.45,
            False,
        ),
        ("Pearson \u2194 MSE", [("3", "metrics")], "Pearson vs. MSE", 3.45, False),
        ("Mean \u2194 Median", [("5.2", "reporting")], "Mean vs. Median", 2.45, False),
        (
            "Pseudobulk \u2194 Single-cell",
            [("2.3", "representation"), ("2.4", "representation"), ("3", "metrics")],
            "Pseudobulk vs. Single-cell",
            0.78,
            True,
        ),
        (
            "DE statistics \u2194 Pseudobulk",
            [("2.4", "representation"), ("3", "metrics")],
            "Pseudobulk vs. DE statistics",
            -0.22,
            True,
        ),
    ]
    d_y_min, d_y_max = -0.72, 7.10
    d_div_y = 1.72
    row_seps = (5.95, 4.95, 3.95, 2.95, 0.28)
    short_hdrs = ["Genetic\nfew-shot", "Genetic\nzero-shot", "Chemical\nzero-shot"]

    x0_cols = [0.284, 0.352, 0.420]
    col_w = 0.058
    lbl_end = 0.280
    plot_h = de_h - 24.0 / height_pt
    row_sep_col = "#1E2636" if dark else "#ECEFF4"

    for ti, tid in enumerate(BENCHMARK_TASKS):
        ax_t = fig.add_axes((x0_cols[ti], de_bottom, col_w, plot_h))
        ax_t.set_facecolor(lane_bg)
        for spine in ax_t.spines.values():
            spine.set_visible(False)
        ax_t.set_xlim(0.0, 1.02)
        ax_t.set_ylim(d_y_min, d_y_max)
        ax_t.axvline(0.0, color=zero_col, linewidth=0.55, zorder=1)
        ax_t.axvline(0.5, color=c["grid"], linewidth=0.50, linestyle=":", zorder=0)
        ax_t.axvline(1.0, color=c["grid"], linewidth=0.45, linestyle=":", zorder=0)
        ax_t.axhline(d_div_y, color=c["muted"], linewidth=0.55, linestyle=":", zorder=1)
        for sep_y in row_seps:
            ax_t.axhline(sep_y, color=row_sep_col, linewidth=0.45, zorder=0)
        ax_t.set_yticks([])
        ax_t.set_xticks([])

        ax_t.text(
            0.0,
            d_y_min - 0.14,
            "0%",
            ha="left",
            va="top",
            fontsize=SMALL_SIZE - 1.25,
            family=fam,
            color=c["muted"],
            clip_on=False,
        )
        ax_t.text(
            1.0,
            d_y_min - 0.14,
            "100%",
            ha="right",
            va="top",
            fontsize=SMALL_SIZE - 1.25,
            family=fam,
            color=c["muted"],
            clip_on=False,
        )

        col = BENCHMARK_TASK_COLORS[tid]
        hdr_ax_y = de_bottom + plot_h + 15.5 / height_pt
        ax_sw = fig.add_axes((x0_cols[ti], hdr_ax_y, col_w, 7.0 / height_pt))
        ax_sw.set_facecolor("none")
        for spine in ax_sw.spines.values():
            spine.set_visible(False)
        sw_w_pt = col_w * width_pt
        ax_sw.set_xlim(0, sw_w_pt)
        ax_sw.set_ylim(0, 7.0)
        ax_sw.set_xticks([])
        ax_sw.set_yticks([])
        bar_sw = 11.0
        ax_sw.add_patch(Rectangle(((sw_w_pt - bar_sw) / 2, 1.4), bar_sw, 4.4, facecolor=col, edgecolor="none"))

        ax_t.set_title(
            short_hdrs[ti],
            fontsize=SMALL_SIZE - 0.95,
            fontweight="bold",
            linespacing=0.94,
            color=c["foreground"],
            family=fam,
            pad=2.8,
        )

        sub_t = points_all[points_all["task"] == tid].set_index("contrast") if not points_all.empty else pd.DataFrame()
        for raw_name, _, _, y, _ in selected_switches:
            alt_name = " \u2194 ".join(reversed(raw_name.split(" \u2194 ")))
            key_name = raw_name if (not sub_t.empty and raw_name in sub_t.index) else alt_name
            if not sub_t.empty and key_name in sub_t.index:
                r = float(sub_t.loc[key_name, "winner_change_rate"])
                if r > 0:
                    ax_t.barh(y, r, height=0.56, color=col, edgecolor="none", zorder=2)
                else:
                    ax_t.plot(
                        [0.0, 0.0],
                        [y - 0.17, y + 0.17],
                        color=col,
                        linewidth=1.35,
                        solid_capstyle="round",
                        zorder=3,
                        clip_on=False,
                    )

    ax_d_lbl = fig.add_axes((0.0, de_bottom, lbl_end, plot_h))
    ax_d_lbl.set_facecolor("none")
    for spine in ax_d_lbl.spines.values():
        spine.set_visible(False)
    ax_d_lbl.set_xticks([])
    ax_d_lbl.set_yticks([])
    dl_w = lbl_end * width_pt
    dl_h = plot_h * height_pt
    ax_d_lbl.set_xlim(0, dl_w)
    ax_d_lbl.set_ylim(0, dl_h)

    def _y_to_pt(yv: float) -> float:
        return (yv - d_y_min) / (d_y_max - d_y_min) * dl_h

    for sep_y in row_seps:
        ax_d_lbl.plot([8.0, dl_w - 2.0], [_y_to_pt(sep_y), _y_to_pt(sep_y)], color=row_sep_col, linewidth=0.5, zorder=0)
    div_yp = _y_to_pt(d_div_y)
    ax_d_lbl.plot([8.0, dl_w - 2.0], [div_yp, div_yp], color=c["muted"], linewidth=0.55, linestyle=":", zorder=1)
    ax_d_lbl.text(
        dl_w - 3.0,
        div_yp - 2.0,
        "Coupled choices",
        ha="right",
        va="top",
        fontsize=SMALL_SIZE - 1.15,
        style="italic",
        family=fam,
        color=c["muted"],
    )

    badge_left_x = 8.0
    for _, row_badges, disp_lbl, yd, is_coupled in selected_switches:
        yp = _y_to_pt(yd)
        cur_bx = badge_left_x
        if not is_coupled:
            sec, st_key = row_badges[0]
            draw_section_badge(ax_d_lbl, cur_bx, yp, sec, st_key, dark=dark, fam=fam, h=7.2, fontsize=4.5, fixed_w=13.5)
        else:
            for sec, st_key in row_badges:
                bw = 9.2 if len(sec) == 1 else 11.8
                draw_section_badge(
                    ax_d_lbl, cur_bx, yp, sec, st_key, dark=dark, fam=fam, h=7.0, fontsize=4.3, fixed_w=bw
                )
                cur_bx += bw + 1.3
        ax_d_lbl.text(
            dl_w - 3.0,
            yp,
            disp_lbl,
            ha="right",
            va="center",
            fontsize=SMALL_SIZE - 0.50,
            family=fam,
            color=c["foreground"],
        )

    d_cols_center = 0.5 * (x0_cols[0] + (x0_cols[-1] + col_w))
    fig.text(
        d_cols_center,
        (29.0 - 11.5) / height_pt,
        "Fraction of matched protocol pairs selecting\na different winning model",
        ha="center",
        va="top",
        fontsize=BASE_SIZE - 0.35,
        linespacing=1.1,
        family=fam,
        color=c["foreground"],
    )
    fig.text(
        tag_x,
        de_top + 2.0 / height_pt,
        "D",
        fontsize=TAG_SIZE,
        fontweight="bold",
        va="top",
        ha="left",
        family=fam,
        color=c["foreground"],
    )

    x0_e = 0.514
    fig.text(
        x0_e - 0.012,
        de_top + 2.0 / height_pt,
        "E",
        fontsize=TAG_SIZE,
        fontweight="bold",
        va="top",
        ha="left",
        family=fam,
        color=c["foreground"],
    )

    e_body_top = de_top + 0.5 / height_pt
    e_body_bot = 6.0 / height_pt

    ex1 = bump_src[bump_src["selection_order"] == 1] if "selection_order" in bump_src.columns else pd.DataFrame()
    ex3 = bump_src[bump_src["selection_order"] == 3] if "selection_order" in bump_src.columns else pd.DataFrame()
    if not ex1.empty:
        if "level_a" in ex1.columns and not str(ex1["level_a"].iloc[0]).lower().startswith("all"):
            ex1 = ex1.rename(
                columns={"rank_a": "rank_b", "rank_b": "rank_a", "winner_a": "winner_b", "winner_b": "winner_a"}
            )
        _draw_single_bump(
            fig,
            0.516,
            0.224,
            e_body_bot,
            e_body_top,
            ex1,
            task_id="essential_perturbation_generalization",
            task_title="Genetic, few-shot",
            fixed_text="Pseudobulk R\u00b2, uncentered",
            comp_name="Feature selection",
            badges=[("2.2", "representation")],
            label_a="All genes",
            label_b="Top-50 DEGs",
            dark=dark,
            fam=fam,
        )
    if not ex3.empty:
        if "level_a" in ex3.columns and str(ex3["level_a"].iloc[0]) not in {"single_cell", "SC"}:
            ex3 = ex3.rename(
                columns={"rank_a": "rank_b", "rank_b": "rank_a", "winner_a": "winner_b", "winner_b": "winner_a"}
            )
        _draw_single_bump(
            fig,
            0.746,
            0.242,
            e_body_bot,
            e_body_top,
            ex3,
            task_id="chemical_context_transfer",
            task_title="Chemical, zero-shot",
            fixed_text="Top-100 DEGs, uncentered",
            comp_name="Population + metric",
            badges=[("2.4", "representation"), ("3", "metrics")],
            label_a="Single-cell\n(Energy distance)",
            label_b="Pseudobulk\n(MAE)",
            dark=dark,
            fam=fam,
        )

    return fig


def render(census: Path, ranking: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for dark in (False, True):
        fig = ranking_sensitivity_figure(census, ranking, dark=dark)
        mode = "dark" if dark else "light"
        for suffix in ("png", "pdf"):
            with mpl.rc_context({"pdf.fonttype": 42}):
                fig.savefig(output / f"ranking-sensitivity-{mode}.{suffix}", dpi=300, facecolor=fig.get_facecolor())
        with mpl.rc_context({"svg.fonttype": "none"}):
            fig.savefig(output / f"ranking-sensitivity-{mode}.svg", dpi=300, facecolor=fig.get_facecolor())
        plt.close(fig)

    inputs = [
        census / "corpus-summary.csv",
        census / "task-summary.csv",
        ranking / "winner-shares.csv",
        ranking / "task-protocol-disagreement.csv",
        ranking / "factor-sensitivity.csv",
        ranking / "concrete-factor-contrasts.csv",
        ranking / "bump-plot-source.csv",
        SCOPE_AUDIT,
    ]
    (output / "figure-manifest.json").write_text(
        json.dumps(
            {
                "workflow_numbers": workflow_numbers(census, ranking),
                "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            },
            indent=2,
        )
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--census", type=Path, default=DEFAULT_CENSUS)
    parser.add_argument("--ranking", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(args.census, args.ranking, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

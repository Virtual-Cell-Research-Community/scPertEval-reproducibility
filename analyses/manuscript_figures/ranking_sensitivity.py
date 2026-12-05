"""Fig. 3 (`fig:ranking-sensitivity`): evaluation choices change which model performs best.

Reads only the exported census and ranking-sensitivity source data; nothing is recomputed here:

    A  workflow: literature protocols → protocol implementation → model benchmark (B–E)
    B  all protocol pairs: fraction of protocol pairs picking a different #1 model, per benchmark task
    C  single-component sensitivity: 3 × 5 table with bottom 0–100% task-styled meters aligned with B's row lanes
    D  specific component choices: per-task 0–100% comparisons across seven common component-choice switches
    E  rank-reversal examples: full model rankings for two individual protocol pairs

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
from matplotlib.patches import FancyBboxPatch, Rectangle

from analyses.figure_style import (
    BASE_SIZE,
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
    _text_width_pt,
    disagreement_data,
    draw_section_badge,
    workflow_numbers,
)
from analyses.manuscript_figures.ranking_supplement import contrast_data
from analyses.ranking_sensitivity.atlas_figures import MODEL_LABELS
from analyses.vocabulary import BENCHMARK_TASKS

DEFAULT_OUTPUT = Path("figures/ranking-sensitivity")
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FIGURE_HEIGHT_IN = 5.72

SHORT_TASK_LABELS: dict[str, str] = {
    "essential_perturbation_generalization": "Genetic, few-shot",
    "genetic_context_transfer": "Genetic, zero-shot",
    "chemical_context_transfer": "Chemical, zero-shot",
}

C_COLS: list[tuple[list[tuple[str, str]], str, str, list[str]]] = [
    (
        [("2.2", "representation")],
        "Feature selection\n& weighting",
        "All / HVG / DEG",
        ["feature_panel", "target_policy", "weighting"],
    ),
    (
        [("2.3", "representation"), ("2.4", "representation"), ("3", "metrics")],
        "Embedding +\npopulation\nsummarization\n+ metric",
        "Pseudobulk / SC / DE",
        ["evaluation_family"],
    ),
    (
        [("2.5", "representation")],
        "Perturbation\neffect isolation",
        "Uncent. vs. Ctrl-cent.",
        ["centering"],
    ),
    (
        [("3", "metrics")],
        "Metric",
        "Pearson / MSE / R\u00b2",
        ["score_function"],
    ),
    (
        [("5.2", "reporting")],
        "Aggregation",
        "Mean vs. Median",
        ["aggregation"],
    ),
]

D_ROWS: list[tuple[str, list[tuple[str, str]], str, str, bool]] = [
    ("All genes \u2194 2,000 HVGs", [("2.2", "representation")], "All genes", "2,000 HVGs", False),
    ("All genes \u2194 Top-50 DEGs", [("2.2", "representation")], "All genes", "Top-50 DEGs", False),
    ("Control-centered \u2194 Uncentered", [("2.5", "representation")], "Uncentered", "Control-centered", False),
    ("Pearson \u2194 MSE", [("3", "metrics")], "Pearson", "MSE", False),
    ("Mean \u2194 Median", [("5.2", "reporting")], "Mean", "Median", False),
    (
        "Pseudobulk \u2194 Single-cell",
        [("2.3", "representation"), ("2.4", "representation"), ("3", "metrics")],
        "Pseudobulk",
        "Single-cell",
        True,
    ),
    (
        "DE statistics \u2194 Pseudobulk",
        [("2.4", "representation"), ("3", "metrics")],
        "Pseudobulk",
        "DE statistics",
        True,
    ),
]


def _task_mono_style(task_id: str, *, dark: bool = False) -> dict[str, Any]:
    """Three distinct monochrome task encodings so task identity never collides with colored section pills."""
    if not dark:
        if task_id == "essential_perturbation_generalization":
            return {
                "face": "#1E293B",
                "edge": "#1E293B",
                "hatch": "",
                "lw": 0.75,
                "hatch_lw": 0.6,
                "inside_ink": "#FFFFFF",
            }
        if task_id == "genetic_context_transfer":
            return {
                "face": "#FFFFFF",
                "edge": "#1E293B",
                "hatch": "////",
                "lw": 0.75,
                "hatch_lw": 0.6,
                "inside_ink": "#171717",
            }
        return {"face": "#CBD5E1", "edge": "#334155", "hatch": "", "lw": 0.8, "hatch_lw": 0.6, "inside_ink": "#0F172A"}

    if task_id == "essential_perturbation_generalization":
        return {"face": "#F1F5F9", "edge": "#F1F5F9", "hatch": "", "lw": 0.75, "hatch_lw": 0.6, "inside_ink": "#0F172A"}
    if task_id == "genetic_context_transfer":
        return {
            "face": "#141923",
            "edge": "#CBD5E1",
            "hatch": "////",
            "lw": 0.75,
            "hatch_lw": 0.6,
            "inside_ink": "#F3F4F6",
        }
    return {"face": "#475569", "edge": "#CBD5E1", "hatch": "", "lw": 0.8, "hatch_lw": 0.6, "inside_ink": "#F8FAFC"}


def _draw_task_swatch(
    ax: Any,
    x: float,
    cy: float,
    w: float,
    h: float,
    task_id: str,
    *,
    dark: bool = False,
    zorder: int = 5,
) -> None:
    st = _task_mono_style(task_id, dark=dark)
    with mpl.rc_context({"hatch.color": st["edge"], "hatch.linewidth": st["hatch_lw"]}):
        ax.add_patch(
            Rectangle(
                (x, cy - h / 2),
                w,
                h,
                facecolor=st["face"],
                edgecolor=st["edge"],
                linewidth=st["lw"],
                hatch=st["hatch"],
                zorder=zorder,
                clip_on=False,
            )
        )


def _draw_panel_a(
    fig: Any,
    numbers: dict[str, Any],
    per_task_stats: dict[str, tuple[str, str, str]],
    height_pt: float,
    *,
    dark: bool = False,
) -> float:
    """Draw Panel A workflow banner with monochrome task swatches and tabular-aligned counts."""
    c = colors(dark)
    fam = font_family()
    w_pt = TEXT_WIDTH_IN * 72.0
    wf_pt = 54.0
    wf_bot = 1.0 - (3.0 + wf_pt) / height_pt

    ax = fig.add_axes((0.0, wf_bot, 1.0, wf_pt / height_pt))
    ax.set_facecolor(c["background"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, w_pt)
    ax.set_ylim(0, wf_pt)
    fig.text(
        0.008,
        1.0 - 3.0 / height_pt,
        "A",
        fontsize=TAG_SIZE,
        fontweight="bold",
        va="top",
        ha="left",
        family=fam,
        color=c["foreground"],
    )

    pad_l, pad_r, gap = 18.0, 4.0, 16.0
    avail = w_pt - pad_l - pad_r - 2 * gap
    weights = [0.64, 0.72, 1.64]
    tot_w = sum(weights)
    bws = [avail * w / tot_w for w in weights]
    bxs = [pad_l, pad_l + bws[0] + gap, pad_l + bws[0] + gap + bws[1] + gap]
    bh = wf_pt - 4.0
    by = 2.0
    card_bg = "#141923" if dark else "#FFFFFF"
    card_edge = "#64748B" if dark else "#334155"
    arrow_col = "#94A3B8" if dark else "#475569"

    titles = ("Literature protocols", "Protocol implementation", "Model benchmark (B\u2013E)")
    for bx, bw, title in zip(bxs, bws, titles, strict=True):
        ax.add_patch(
            FancyBboxPatch(
                (bx, by),
                bw,
                bh,
                boxstyle="round,pad=0,rounding_size=4.5",
                facecolor=card_bg,
                edgecolor=card_edge,
                linewidth=0.85,
                zorder=1,
            )
        )
        ax.text(
            bx + bw / 2,
            by + bh - 8.0,
            title,
            ha="center",
            va="center",
            fontsize=BASE_SIZE + 0.1,
            fontweight="bold",
            family=fam,
            color=c["foreground"],
            zorder=2,
        )

    for i in range(2):
        x_start = bxs[i] + bws[i] + 2.5
        x_end = bxs[i + 1] - 2.5
        ym = by + bh / 2
        ax.annotate(
            "",
            xy=(x_end, ym),
            xytext=(x_start, ym),
            arrowprops={
                "arrowstyle": "-|>,head_length=3.5,head_width=2.2",
                "mutation_scale": 1.0,
                "color": arrow_col,
                "lw": 1.1,
            },
        )

    # Box 1: recurring literature protocol counts
    b0x, b0w = bxs[0], bws[0]
    box1_rows = [
        (f"{numbers['distinct_protocols']:,}", "distinct protocols", by + 23.5, c["foreground"]),
        (f"{numbers['recurring_protocols']}", "in at least 2 studies", by + 10.5, c["muted"]),
    ]
    fs_row = SMALL_SIZE
    num_w = max(
        _text_width_pt(fig, ax, num, fontsize=fs_row, fontweight="bold", family=fam) for num, _, _, _ in box1_rows
    )
    lbl_w = max(
        _text_width_pt(fig, ax, lbl, fontsize=fs_row, fontweight="normal", family=fam) for _, lbl, _, _ in box1_rows
    )
    split_x = b0x + (b0w - (num_w + 3.6 + lbl_w)) / 2 + num_w
    for num, lbl, ry, lbl_col in box1_rows:
        ax.text(
            split_x,
            ry,
            num,
            ha="right",
            va="center",
            fontsize=fs_row,
            fontweight="bold",
            family=fam,
            color=lbl_col,
            zorder=3,
        )
        ax.text(split_x + 3.6, ry, lbl, ha="left", va="center", fontsize=fs_row, family=fam, color=lbl_col, zorder=3)

    # Box 2: scPertEval implementation + logo
    b1x, b1w = bxs[1], bws[1]
    impl_num = f"{numbers['implemented_protocols']} of {numbers['recurring_protocols']}"
    impl_lbl = "implemented via"
    inum_w = _text_width_pt(fig, ax, impl_num, fontsize=SMALL_SIZE, fontweight="bold", family=fam)
    ilbl_w = _text_width_pt(fig, ax, impl_lbl, fontsize=SMALL_SIZE, fontweight="normal", family=fam)
    isplit_x = b1x + (b1w - (inum_w + 3.4 + ilbl_w)) / 2 + inum_w
    text_y = by + 29.5
    ax.text(
        isplit_x,
        text_y,
        impl_num,
        ha="right",
        va="center",
        fontsize=SMALL_SIZE,
        fontweight="bold",
        family=fam,
        color=c["foreground"],
        zorder=3,
    )
    ax.text(
        isplit_x + 3.4,
        text_y,
        impl_lbl,
        ha="left",
        va="center",
        fontsize=SMALL_SIZE,
        family=fam,
        color=c["foreground"],
        zorder=3,
    )

    logo_path = ASSETS_DIR / ("scPertEval-logo-dark.png" if dark else "scPertEval-logo-light.png")
    if logo_path.exists():
        img = plt.imread(str(logo_path))
        aspect = img.shape[1] / img.shape[0]
        lh = 19.5
        lw = min(b1w - 14.0, lh * aspect)
        lh = lw / aspect
        cx = b1x + b1w / 2
        cy = by + 4.5 + lh / 2
        ax.imshow(
            img,
            extent=(cx - lw / 2, cx + lw / 2, cy - lh / 2, cy + lh / 2),
            aspect="auto",
            interpolation="antialiased",
            zorder=3,
        )

    # Box 3: monochrome task swatches + tabular-aligned counts
    b2x = bxs[2]
    row_ys = [by + 28.5, by + 18.0, by + 7.5]
    fs_stat = SMALL_SIZE - 0.15
    for ri, tid in enumerate(BENCHMARK_TASKS):
        ry = row_ys[ri]
        _draw_task_swatch(ax, b2x + 8.0, ry, 9.0, 6.2, tid, dark=dark, zorder=3)
        ax.text(
            b2x + 20.5,
            ry,
            SHORT_TASK_LABELS[tid],
            ha="left",
            va="center",
            fontsize=SMALL_SIZE,
            fontweight="bold",
            family=fam,
            color=c["foreground"],
            zorder=3,
        )
        m_num, p_num, pair_num = per_task_stats[tid]
        ax.text(
            b2x + 99.0,
            ry,
            m_num,
            ha="right",
            va="center",
            fontsize=fs_stat,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )
        ax.text(
            b2x + 101.0,
            ry,
            "models \u00b7",
            ha="left",
            va="center",
            fontsize=fs_stat,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )
        ax.text(
            b2x + 144.0,
            ry,
            p_num,
            ha="right",
            va="center",
            fontsize=fs_stat,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )
        ax.text(
            b2x + 146.0,
            ry,
            "protocols \u2192",
            ha="left",
            va="center",
            fontsize=fs_stat,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )
        ax.text(
            b2x + 201.5,
            ry,
            pair_num,
            ha="right",
            va="center",
            fontsize=fs_stat,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )
        ax.text(
            b2x + 203.5,
            ry,
            "pairs",
            ha="left",
            va="center",
            fontsize=fs_stat,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )

    return wf_bot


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

    top_h = 20.0 / fig_h_pt
    bot_h = 22.5 / fig_h_pt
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

    # Top header: task swatch + bold task title, then explicit `Fixed: ...` context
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
    sx = max(2.0, xmid_pt + 3.0 - (7.6 + 2.8 + title_w) / 2)
    _draw_task_swatch(ax_h, sx, th_pt - 5.2, 7.6, 5.4, task_id, dark=dark, zorder=5)
    ax_h.text(
        sx + 10.4,
        th_pt - 5.2,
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
        xmid_pt + 3.0,
        4.2,
        f"Fixed: {fixed_text}",
        ha="center",
        va="center",
        fontsize=SMALL_SIZE - 0.65,
        family=fam,
        color=c["muted"],
        clip_on=False,
    )

    # Bottom axis: bold `label_a  vs.  label_b` + snugly spaced `[badge] Component` centered directly below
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
    lbl_top_y = bh_pt - 1.2 if is_multiline else bh_pt - 3.6
    vs_top_y = bh_pt - 2.6 if is_multiline else bh_pt - 3.9
    ax_bt.text(
        xmid_pt - 6.0,
        lbl_top_y,
        label_a,
        ha="right",
        va="top",
        fontsize=SMALL_SIZE - 0.35,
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
        fontsize=SMALL_SIZE - 0.35,
        fontweight="bold",
        linespacing=0.95,
        family=fam,
        color=c["foreground"],
        clip_on=False,
    )

    bws = [11.8 if len(s) > 1 else 8.8 for s, _ in badges]
    tot_b = sum(bws) + 1.3 * (len(bws) - 1)
    comp_w = _text_width_pt(fig, ax_bt, comp_name, fontsize=SMALL_SIZE - 0.75, fontweight="normal", family=fam)
    cur = xmid_pt - (tot_b + 2.8 + comp_w) / 2
    by_c = 4.2
    for (sec, stk), b_w in zip(badges, bws, strict=True):
        draw_section_badge(ax_bt, cur, by_c, sec, stk, dark=dark, fam=fam, h=6.5, fontsize=4.15, fixed_w=b_w)
        cur += b_w + 1.3
    ax_bt.text(
        cur + 1.5,
        by_c,
        comp_name,
        ha="left",
        va="center",
        fontsize=SMALL_SIZE - 0.75,
        family=fam,
        color=c["muted"],
        clip_on=False,
    )


def ranking_sensitivity_figure(
    census: Path,
    ranking: Path,
    *,
    dark: bool = False,
    scope_audit: Path = SCOPE_AUDIT,
) -> Any:
    """Compose Fig. 3 (A workflow, B all pairs, C single-choice table+meters, D option pairs, E bump reversals)."""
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
    w_pt, h_pt = TEXT_WIDTH_IN * 72.0, fig_h * 72.0

    # 1. Panel A: workflow banner
    dis = disagreement_data(disagreement)
    dis_by_task = dis.set_index("task")
    per_task_stats: dict[str, tuple[str, str, str]] = {}
    for task in BENCHMARK_TASKS:
        sub_s = shares[shares["task"] == task]
        sub_d = dis_by_task.loc[task]
        per_task_stats[task] = (
            str(int(sub_s["model"].nunique())),
            str(int(sub_s["n_protocols"].max())),
            f"{int(sub_d['n_protocol_pairs']):,}",
        )
    wf_bot = _draw_panel_a(fig, numbers, per_task_stats, h_pt, dark=dark)

    # 2. Panels B & C headers and continuous horizontal row lanes
    hdr_top = wf_bot - 8.0 / h_pt
    for tag, xp, title, sub in (
        (
            "B",
            0.008,
            "All protocol pairs",
            "Protocols differ in 1 or more components (feature selection, metric, etc.)",
        ),
        (
            "C",
            0.456,
            "Vary one protocol component at a time",
            "All other components held identical",
        ),
    ):
        fig.text(xp, hdr_top, tag, fontsize=TAG_SIZE, fontweight="bold", va="top", family=fam, color=c["foreground"])
        fig.text(
            xp + 0.020,
            hdr_top - 0.5 / h_pt,
            title,
            fontsize=BASE_SIZE - 0.05,
            fontweight="bold",
            va="top",
            family=fam,
            color=c["foreground"],
        )
        fig.text(
            xp + 0.020,
            hdr_top - 10.5 / h_pt,
            sub,
            fontsize=SMALL_SIZE - 0.4,
            va="top",
            family=fam,
            color=c["muted"],
        )

    c_hdr_pt = 45.0
    bc_panel_pt = 74.0
    bc_panel_h = bc_panel_pt / h_pt
    bc_panel_bot = hdr_top - 21.0 / h_pt - c_hdr_pt / h_pt - bc_panel_h

    x0_lane, lane_w = 0.010, 0.982
    x0_b, bars_w = 0.192, 0.216
    x0_c, heat_w = 0.464, 0.524

    # Shared bar-scale key for B–D in the open 38 pt band directly above Panel B
    key_bg = "#141923" if dark else "#F8FAFC"
    key_edge = "#27303F" if dark else "#DCE3EC"
    key_sub_col = "#94A3B8" if dark else "#475569"
    key_track_bg = "#0E1117" if dark else "#EEF2F6"
    key_track_edge = "#334155" if dark else "#CBD5E1"
    key_bar_fill = "#94A3B8" if dark else "#64748B"
    key_bar_edge = "#CBD5E1" if dark else "#475569"

    ax_bk = fig.add_axes((0.010, bc_panel_bot + bc_panel_h, 0.438, c_hdr_pt / h_pt))
    ax_bk.set_facecolor("none")
    for spine in ax_bk.spines.values():
        spine.set_visible(False)
    bkw_pt = 0.438 * w_pt
    ax_bk.set_xlim(0, bkw_pt)
    ax_bk.set_ylim(0, c_hdr_pt)
    ax_bk.set_xticks([])
    ax_bk.set_yticks([])

    key_h, key_y = 22.0, 9.5
    ax_bk.add_patch(
        FancyBboxPatch(
            (0.5, key_y),
            bkw_pt - 6.0,
            key_h,
            boxstyle="round,pad=0,rounding_size=3.0",
            facecolor=key_bg,
            edgecolor=key_edge,
            lw=0.65,
            zorder=1,
        )
    )
    icon_x, icon_cy, icon_w, icon_h = 8.0, key_y + key_h / 2, 16.5, 5.0
    ax_bk.add_patch(
        Rectangle(
            (icon_x, icon_cy - icon_h / 2),
            icon_w,
            icon_h,
            facecolor=key_track_bg,
            edgecolor=key_track_edge,
            lw=0.5,
            zorder=2,
        )
    )
    ax_bk.add_patch(
        Rectangle(
            (icon_x, icon_cy - icon_h / 2),
            icon_w * 0.62,
            icon_h,
            facecolor=key_bar_fill,
            edgecolor=key_bar_edge,
            lw=0.55,
            zorder=3,
        )
    )
    ax_bk.text(
        29.5,
        key_y + key_h - 6.8,
        "Bar scale in B\u2013D (0\u2013100%)",
        ha="left",
        va="center",
        fontsize=SMALL_SIZE - 0.35,
        fontweight="bold",
        family=fam,
        color=c["foreground"],
        zorder=3,
    )
    ax_bk.text(
        29.5,
        key_y + 6.5,
        "% of protocol pairs selecting a different winning model",
        ha="left",
        va="center",
        fontsize=SMALL_SIZE - 0.55,
        family=fam,
        color=key_sub_col,
        zorder=3,
    )

    def row_cy_pt(ri: int) -> float:
        return ((2 - ri) - (-0.5)) / 3.0 * bc_panel_pt

    lane_bg = "#141923" if dark else "#F8FAFC"
    lane_edge = "#27303F" if dark else "#E2E8F0"
    ax_lanes = fig.add_axes((x0_lane, bc_panel_bot, lane_w, bc_panel_h))
    ax_lanes.set_facecolor("none")
    for spine in ax_lanes.spines.values():
        spine.set_visible(False)
    lw_pt = lane_w * w_pt
    ax_lanes.set_xlim(0, lw_pt)
    ax_lanes.set_ylim(0, bc_panel_pt)
    ax_lanes.set_xticks([])
    ax_lanes.set_yticks([])

    lane_box_h = 0.84 / 3.0 * bc_panel_pt
    for ri, tid in enumerate(BENCHMARK_TASKS):
        cy = row_cy_pt(ri)
        ax_lanes.add_patch(
            FancyBboxPatch(
                (0.5, cy - lane_box_h / 2),
                lw_pt - 1.0,
                lane_box_h,
                boxstyle="round,pad=0,rounding_size=3.2",
                facecolor=lane_bg,
                edgecolor=lane_edge,
                linewidth=0.65,
                zorder=0,
            )
        )
        _draw_task_swatch(ax_lanes, 6.0, cy, 9.4, 6.6, tid, dark=dark, zorder=3)
        ax_lanes.text(
            18.5,
            cy,
            SHORT_TASK_LABELS[tid],
            ha="left",
            va="center",
            fontsize=BASE_SIZE - 0.35,
            fontweight="bold",
            family=fam,
            color=c["foreground"],
            zorder=3,
        )

    # Panel B: monochrome task-styled bars
    ax_b = fig.add_axes((x0_b, bc_panel_bot, bars_w, bc_panel_h))
    ax_b.set_facecolor("none")
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    ax_b.set_xlim(0, 1.05)
    ax_b.set_ylim(-0.5, 2.5)
    zero_line_col = "#475569" if dark else "#CBD5E1"
    grid_line_col = "#27303F" if dark else "#E2E8F0"
    for gx in (0.0, 0.5, 1.0):
        ax_b.axvline(gx, color=zero_line_col if gx == 0.0 else grid_line_col, lw=0.6 if gx == 0.0 else 0.45, zorder=1)
    ax_b.set_yticks([])
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_xticklabels(["0%", "50%", "100%"], fontsize=SMALL_SIZE - 0.35, family=fam, color=c["muted"])
    ax_b.tick_params(axis="x", length=0, pad=1.2)
    for ri, tid in enumerate(BENCHMARK_TASKS):
        y = 2 - ri
        row_d = dis_by_task.loc[tid]
        rate = float(row_d["winner_disagreement_rate"])
        st = _task_mono_style(tid, dark=dark)
        with mpl.rc_context({"hatch.color": st["edge"], "hatch.linewidth": st["hatch_lw"]}):
            ax_b.barh(
                y,
                rate,
                height=0.56,
                facecolor=st["face"],
                edgecolor=st["edge"],
                linewidth=st["lw"],
                hatch=st["hatch"],
                zorder=2,
            )
        ax_b.text(
            rate + 0.028,
            y,
            str(row_d["label"]),
            ha="left",
            va="center",
            fontsize=SMALL_SIZE - 0.3,
            linespacing=1.0,
            family=fam,
            color=c["foreground"],
            zorder=3,
        )

    # Panel C: unshaded table cards + compact bottom 0–100% task-styled meter
    cw_pt = heat_w * w_pt
    gap_pt = 3.2
    cell_w_pt = (cw_pt - 4 * gap_pt) / 5.0
    col_lefts = [i * (cell_w_pt + gap_pt) for i in range(5)]
    col_centers = [x + cell_w_pt / 2 for x in col_lefts]

    ax_c = fig.add_axes((x0_c, bc_panel_bot, heat_w, bc_panel_h))
    ax_c.set_facecolor("none")
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    ax_c.set_xlim(0, cw_pt)
    ax_c.set_ylim(0, bc_panel_pt)
    ax_c.set_xticks([])
    ax_c.set_yticks([])

    ax_ch = fig.add_axes((x0_c, bc_panel_bot + bc_panel_h, heat_w, c_hdr_pt / h_pt))
    ax_ch.set_facecolor("none")
    for spine in ax_ch.spines.values():
        spine.set_visible(False)
    ax_ch.set_xlim(0, cw_pt)
    ax_ch.set_ylim(0, c_hdr_pt)
    ax_ch.set_xticks([])
    ax_ch.set_yticks([])

    guide_col = "#64748B" if dark else "#94A3B8"
    for gx in (col_lefts[1] - gap_pt / 2, col_lefts[1] + cell_w_pt + gap_pt / 2):
        ax_ch.plot([gx, gx], [0, c_hdr_pt - 1.0], color=guide_col, lw=0.55, ls=":")
        ax_c.plot([gx, gx], [1.0, bc_panel_pt - 1.0], color=guide_col, lw=0.55, ls=":")

    cleaned_f = factors.assign(
        n_matched_contrasts=factors["n_matched_contrasts"].astype(int),
        n_winner_changes=factors["n_winner_changes"].replace({"True": 1, "False": 0, True: 1, False: 0}).astype(int),
    )
    cell_h_pt = 0.74 / 3.0 * bc_panel_pt
    card_bg = "#181F2C" if dark else "#FFFFFF"
    card_border = "#384252" if dark else "#CBD5E1"
    track_bg = "#0E1117" if dark else "#EEF2F6"
    track_border = "#2B3444" if dark else "#DCE3EC"
    zero_ink = "#64748B" if dark else "#94A3B8"

    for ci, (badges, title, concrete_sub, fkeys) in enumerate(C_COLS):
        cx, cc = col_lefts[ci], col_centers[ci]
        if len(badges) == 1:
            st_tok = stages[badges[0][1]]
            ax_ch.plot([cx + 1, cx + cell_w_pt - 1], [1.2, 1.2], color=st_tok["accent"], lw=1.6)
            draw_section_badge(
                ax_ch,
                cc - 7.0,
                c_hdr_pt - 4.5,
                badges[0][0],
                badges[0][1],
                dark=dark,
                fam=fam,
                h=7.4,
                fontsize=4.6,
                fixed_w=14.0,
            )
        else:
            st0, st1 = stages[badges[0][1]], stages[badges[-1][1]]
            ax_ch.plot([cx + 1, cc + 4], [1.2, 1.2], color=st0["accent"], lw=1.6)
            ax_ch.plot([cc + 4, cx + cell_w_pt - 1], [1.2, 1.2], color=st1["accent"], lw=1.6)
            bws = [11.8 if len(s) > 1 else 9.0 for s, _ in badges]
            cur = cc - (sum(bws) + 1.2 * (len(bws) - 1)) / 2
            for (sec, stk), bw in zip(badges, bws, strict=True):
                draw_section_badge(
                    ax_ch, cur, c_hdr_pt - 4.5, sec, stk, dark=dark, fam=fam, h=7.1, fontsize=4.25, fixed_w=bw
                )
                cur += bw + 1.2

        ax_ch.text(
            cc,
            11.8,
            title,
            ha="center",
            va="bottom",
            fontsize=SMALL_SIZE - 0.55,
            fontweight="bold",
            linespacing=0.92,
            family=fam,
            color=c["foreground"],
        )
        ax_ch.text(
            cc,
            2.8,
            concrete_sub,
            ha="center",
            va="bottom",
            fontsize=SMALL_SIZE - 1.35,
            style="italic",
            family=fam,
            color=c["muted"],
        )

        sub_f = (
            cleaned_f[cleaned_f["factor"].isin(fkeys)]
            .groupby("task")[["n_matched_contrasts", "n_winner_changes"]]
            .sum()
        )
        for ri, tid in enumerate(BENCHMARK_TASKS):
            cy = row_cy_pt(ri)
            y0 = cy - cell_h_pt / 2
            n = int(sub_f.loc[tid, "n_matched_contrasts"]) if tid in sub_f.index else 0
            k = int(sub_f.loc[tid, "n_winner_changes"]) if tid in sub_f.index else 0
            rate = k / n if n else 0.0
            st_m = _task_mono_style(tid, dark=dark)

            ax_c.add_patch(
                Rectangle((cx, y0), cell_w_pt, cell_h_pt, facecolor=card_bg, edgecolor=card_border, lw=0.6, zorder=1)
            )
            ax_c.text(
                cc,
                y0 + cell_h_pt - 4.6,
                f"{rate:.0%}" if n else "\u2013",
                ha="center",
                va="center",
                fontsize=SMALL_SIZE - 0.15,
                fontweight="bold",
                family=fam,
                color=zero_ink if (n == 0 or rate == 0) else c["foreground"],
                zorder=4,
            )
            ax_c.text(
                cc,
                y0 + cell_h_pt - 10.3,
                f"{k}/{n}" if n else "",
                ha="center",
                va="center",
                fontsize=SMALL_SIZE - 1.2,
                family=fam,
                color=zero_ink if (n == 0 or rate == 0) else c["muted"],
                zorder=4,
            )

            pad_x = 3.0
            track_w = cell_w_pt - 2 * pad_x
            track_h = 3.6
            track_y = y0 + 1.6
            ax_c.add_patch(
                Rectangle(
                    (cx + pad_x, track_y),
                    track_w,
                    track_h,
                    facecolor=track_bg,
                    edgecolor=track_border,
                    lw=0.4,
                    zorder=2,
                )
            )
            if n and rate > 0:
                with mpl.rc_context({"hatch.color": st_m["edge"], "hatch.linewidth": 0.5}):
                    ax_c.add_patch(
                        Rectangle(
                            (cx + pad_x, track_y),
                            rate * track_w,
                            track_h,
                            facecolor=st_m["face"],
                            edgecolor=st_m["edge"],
                            lw=0.6,
                            hatch=st_m["hatch"],
                            zorder=3,
                        )
                    )

    # 3. Panel D: specific component choices across the 3 benchmark tasks
    de_top = bc_panel_bot - 20.0 / h_pt
    de_bot = 16.0 / h_pt
    de_h = de_top - de_bot
    fig.text(
        0.008,
        de_top + 2.0 / h_pt,
        "D",
        fontsize=TAG_SIZE,
        fontweight="bold",
        va="top",
        family=fam,
        color=c["foreground"],
    )
    fig.text(
        0.026,
        de_top + 1.5 / h_pt,
        "Compare specific component choices",
        fontsize=BASE_SIZE - 0.05,
        fontweight="bold",
        va="top",
        family=fam,
        color=c["foreground"],
    )
    fig.text(
        0.026,
        de_top - 8.2 / h_pt,
        "Protocols differ only in the two listed choices",
        fontsize=SMALL_SIZE - 0.45,
        va="top",
        family=fam,
        color=c["muted"],
    )

    _, points_all = (
        contrast_data(contrasts)
        if not contrasts.empty
        else (
            pd.DataFrame(columns=["contrast", "rate", "label"]),
            pd.DataFrame(columns=["contrast", "task", "winner_change_rate"]),
        )
    )
    ys = [6.45, 5.45, 4.45, 3.45, 2.45, 0.78, -0.22]
    plot_h = de_h - 30.0 / h_pt
    x0_cols = [0.288, 0.354, 0.420]
    col_w = 0.055
    short_hdrs = ["Genetic\nfew-shot", "Genetic\nzero-shot", "Chemical\nzero-shot"]
    row_sep_col = "#1E2636" if dark else "#EEF2F6"
    lbl_sep_col = "#1E2636" if dark else "#F1F5F9"
    inside_halo_bg = "#141923" if dark else "#FFFFFF"

    for ti, tid in enumerate(BENCHMARK_TASKS):
        ax_t = fig.add_axes((x0_cols[ti], de_bot, col_w, plot_h))
        ax_t.set_facecolor(lane_bg)
        for spine in ax_t.spines.values():
            spine.set_visible(False)
        ax_t.set_xlim(0, 1.05)
        ax_t.set_ylim(-0.72, 7.10)
        ax_t.axvline(0.0, color=zero_line_col, lw=0.6, zorder=1)
        ax_t.axvline(0.5, color=grid_line_col, lw=0.45, ls=":", zorder=0)
        ax_t.axhline(1.72, color=guide_col, lw=0.55, ls=":")
        for sep_y in (5.95, 4.95, 3.95, 2.95, 0.28):
            ax_t.axhline(sep_y, color=row_sep_col, lw=0.5, zorder=0)
        ax_t.set_yticks([])
        ax_t.set_xticks([])
        ax_t.text(
            0.0,
            -0.85,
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
            -0.85,
            "100%",
            ha="right",
            va="top",
            fontsize=SMALL_SIZE - 1.25,
            family=fam,
            color=c["muted"],
            clip_on=False,
        )

        ax_hdr_sw = fig.add_axes((x0_cols[ti], de_bot + plot_h + 13.5 / h_pt, col_w, 6.5 / h_pt))
        ax_hdr_sw.set_facecolor("none")
        for spine in ax_hdr_sw.spines.values():
            spine.set_visible(False)
        ax_hdr_sw.set_xlim(0, col_w * w_pt)
        ax_hdr_sw.set_ylim(0, 6.5)
        ax_hdr_sw.set_xticks([])
        ax_hdr_sw.set_yticks([])
        _draw_task_swatch(ax_hdr_sw, (col_w * w_pt - 10.0) / 2, 3.2, 10.0, 5.2, tid, dark=dark)

        ax_t.set_title(
            short_hdrs[ti],
            fontsize=SMALL_SIZE - 0.9,
            fontweight="bold",
            linespacing=0.92,
            color=c["foreground"],
            family=fam,
            pad=2.5,
        )

        st_m = _task_mono_style(tid, dark=dark)
        sub_t = points_all[points_all["task"] == tid].set_index("contrast") if not points_all.empty else pd.DataFrame()
        for (raw_name, _, _, _, _), y in zip(D_ROWS, ys, strict=True):
            if not sub_t.empty and raw_name in sub_t.index:
                r = float(sub_t.loc[raw_name, "winner_change_rate"])
                if r > 0:
                    with mpl.rc_context({"hatch.color": st_m["edge"], "hatch.linewidth": st_m["hatch_lw"]}):
                        ax_t.barh(
                            y,
                            r,
                            height=0.54,
                            facecolor=st_m["face"],
                            edgecolor=st_m["edge"],
                            linewidth=st_m["lw"],
                            hatch=st_m["hatch"],
                            zorder=2,
                        )
                if r < 0.58:
                    ax_t.text(
                        r + 0.06,
                        y,
                        f"{r:.0%}",
                        ha="left",
                        va="center",
                        fontsize=SMALL_SIZE - 1.05,
                        fontweight="bold",
                        family=fam,
                        color=c["foreground"],
                        zorder=4,
                    )
                elif st_m["hatch"]:
                    ax_t.text(
                        r - 0.06,
                        y,
                        f"{r:.0%}",
                        ha="right",
                        va="center",
                        fontsize=SMALL_SIZE - 1.05,
                        fontweight="bold",
                        family=fam,
                        color=st_m["inside_ink"],
                        bbox={
                            "boxstyle": "round,pad=0.14,rounding_size=0.15",
                            "facecolor": inside_halo_bg,
                            "edgecolor": "none",
                            "alpha": 0.94,
                        },
                        zorder=4,
                    )
                else:
                    ax_t.text(
                        r - 0.06,
                        y,
                        f"{r:.0%}",
                        ha="right",
                        va="center",
                        fontsize=SMALL_SIZE - 1.05,
                        fontweight="bold",
                        family=fam,
                        color=st_m["inside_ink"],
                        zorder=4,
                    )

    # Left label axis of D: dedicated left-margin colored section badges + plain-text choice pairs
    ax_dl = fig.add_axes((0.0, de_bot, x0_cols[0], plot_h))
    ax_dl.set_facecolor("none")
    for spine in ax_dl.spines.values():
        spine.set_visible(False)
    ax_dl.set_xticks([])
    ax_dl.set_yticks([])
    dl_w, dl_h = x0_cols[0] * w_pt, plot_h * h_pt
    ax_dl.set_xlim(0, dl_w)
    ax_dl.set_ylim(0, dl_h)

    def y_to_pt(yv: float) -> float:
        return (yv - (-0.72)) / (7.10 - (-0.72)) * dl_h

    for sep_y in (5.95, 4.95, 3.95, 2.95, 0.28):
        ax_dl.plot([8.0, dl_w - 2.0], [y_to_pt(sep_y), y_to_pt(sep_y)], color=lbl_sep_col, lw=0.6, zorder=0)
    ax_dl.plot([8.0, dl_w - 3.0], [y_to_pt(1.72), y_to_pt(1.72)], color=guide_col, lw=0.55, ls=":")
    ax_dl.text(
        dl_w - 4.5,
        y_to_pt(1.36),
        "Coupled components",
        ha="right",
        va="center",
        fontsize=SMALL_SIZE - 1.0,
        style="italic",
        family=fam,
        color=c["muted"],
    )

    badge_left_x = 8.0
    text_right_x = dl_w - 5.0
    for (_, rbadges, opt_a, opt_b, _), yd in zip(D_ROWS, ys, strict=True):
        yp = y_to_pt(yd)
        cur = badge_left_x
        for sec, stk in rbadges:
            bw = 8.8 if len(sec) == 1 else 11.8
            draw_section_badge(ax_dl, cur, yp, sec, stk, dark=dark, fam=fam, h=6.9, fontsize=4.2, fixed_w=bw)
            cur += bw + 1.2
        ax_dl.text(
            text_right_x,
            yp,
            f"{opt_a}  vs.  {opt_b}",
            ha="right",
            va="center",
            fontsize=SMALL_SIZE - 0.65,
            family=fam,
            color=c["foreground"],
        )

    # 4. Panel E: full model rankings for two individual protocol pairs
    fig.text(
        0.510,
        de_top + 2.0 / h_pt,
        "E",
        fontsize=TAG_SIZE,
        fontweight="bold",
        va="top",
        family=fam,
        color=c["foreground"],
    )
    fig.text(
        0.528,
        de_top + 1.5 / h_pt,
        "Example model-rank reversals",
        fontsize=BASE_SIZE - 0.05,
        fontweight="bold",
        va="top",
        family=fam,
        color=c["foreground"],
    )
    fig.text(
        0.528,
        de_top - 8.2 / h_pt,
        "Full model rankings for two individual protocol pairs",
        fontsize=SMALL_SIZE - 0.45,
        va="top",
        family=fam,
        color=c["muted"],
    )

    e_body_top = de_top - 17.0 / h_pt
    e_body_bot = 10.5 / h_pt
    ex1 = bump_src[bump_src["selection_order"] == 1] if "selection_order" in bump_src.columns else pd.DataFrame()
    ex3 = bump_src[bump_src["selection_order"] == 3] if "selection_order" in bump_src.columns else pd.DataFrame()
    if not ex1.empty:
        _draw_single_bump(
            fig,
            0.514,
            0.222,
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
        _draw_single_bump(
            fig,
            0.742,
            0.242,
            e_body_bot,
            e_body_top,
            ex3,
            task_id="chemical_context_transfer",
            task_title="Chemical, zero-shot",
            fixed_text="All genes, uncentered",
            comp_name="Population + metric",
            badges=[("2.4", "representation"), ("3", "metrics")],
            label_a="Single-cell\n(MMD)",
            label_b="Pseudobulk\n(Pearson)",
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

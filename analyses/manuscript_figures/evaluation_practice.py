"""Fig. 2 (`fig:evaluation-practice`): evaluation practice differs widely across the literature.

Reads only the exported census source data; nothing is recomputed here:

    A  workflow: literature corpus → taxonomy annotation → within-task census (B–D)
    B  schematic: how two works reporting multiple protocols are compared on each choice and on full protocols
    C  census: fraction of pairs of works within each task that disagree on each choice or on the full protocol
    D  prevalence: marginal prevalence of choices across the 1,384 reported protocols (2.5 split into operator & reference)

From the repository root:

    uv run python -m analyses.manuscript_figures.evaluation_practice
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from analyses.figure_style import (
    BASE_SIZE,
    SMALL_SIZE,
    TAG_SIZE,
    TASK_COLORS,
    TEXT_WIDTH_IN,
    colors,
    font_family,
    stage_tokens,
)
from analyses.protocol_diversity.figure import MIN_TASK_PAPERS, task_order
from analyses.vocabulary import AXIS_LABELS, BENCHMARK_TASKS, CENSUS_TASKS, RANKING_FACTORS

REPO_ROOT = Path(__file__).resolve().parents[2]
SCOPE_AUDIT = REPO_ROOT / "configs/evaluation/atlas-protocol-scope-audit.csv"
DEFAULT_CENSUS = Path("figures/protocol-diversity/source-data")
DEFAULT_OUTPUT = Path("figures/evaluation-practice")
MIN_FACTOR_CONTRASTS = 10
MIN_CENSUS_TASK_WORKS = 20
FIGURE_HEIGHT_IN = 4.78


# Shared data helpers --------------------------------------------------------------------------------


def workflow_numbers(census: Path, ranking: Path | None = None, scope_audit: Path = SCOPE_AUDIT) -> dict[str, Any]:
    """Read summary counts for workflow banners from exported census (and optional ranking) source data."""
    corpus = dict(pd.read_csv(census / "corpus-summary.csv").values.tolist())
    tasks = pd.read_csv(census / "task-summary.csv")
    shown = tasks[tasks["papers"] >= MIN_CENSUS_TASK_WORKS].copy()
    pair_counts = (shown["papers"] * (shown["papers"] - 1) // 2).tolist() if not shown.empty else [0]
    paper_counts = shown["papers"].astype(int).tolist() if not shown.empty else [0]

    result: dict[str, Any] = {
        "works": int(corpus["works"]),
        "model_papers": int(corpus.get("works_model_paper", 0)),
        "benchmarks": int(corpus.get("works_benchmark_paper", 0)),
        "competitions": int(corpus.get("works_competition", 0)),
        "protocol_records": int(corpus["protocol_records"]),
        "distinct_protocols": int(corpus["distinct_protocols"]),
        "census_tasks": len(shown),
        "min_works": int(min(paper_counts)),
        "max_works": int(max(paper_counts)),
        "min_pairs": int(min(pair_counts)),
        "max_pairs": int(max(pair_counts)),
        "total_pairs": int(sum(pair_counts)),
    }
    if ranking is not None:
        shares = pd.read_csv(ranking / "winner-shares.csv")
        scope = pd.read_csv(scope_audit)
        per_task = shares.groupby("task").agg(models=("model", "nunique"), protocols=("n_protocols", "max"))
        implemented = int((scope["scope_decision"] == "included").sum())
        if int(per_task["protocols"].max()) > implemented:
            raise ValueError(
                f"ranking source data rank up to {int(per_task['protocols'].max())} protocols per task but the scope "
                f"audit {scope_audit.name} implements only {implemented}; the inputs come from different universes"
            )
        result.update(
            {
                "recurring_protocols": len(scope),
                "implemented_protocols": implemented,
                "protocols_per_task": [int(v) for v in sorted(per_task["protocols"].unique())],
                "models_per_task": [int(v) for v in sorted(per_task["models"].unique())],
                "benchmark_tasks": len(per_task),
            }
        )
    return result


def disagreement_data(disagreement: pd.DataFrame) -> pd.DataFrame:
    """Format task-level ranking disagreement rows in canonical benchmark-task order."""
    order = list(BENCHMARK_TASKS)
    rows = disagreement.set_index("task").loc[order].reset_index()
    ticks = [CENSUS_TASKS[t] for t in reversed(order)]
    rows["tick"] = pd.Categorical([CENSUS_TASKS[t] for t in rows["task"]], categories=ticks, ordered=True)
    rows["label"] = [
        f"{r:.0%}\n{int(k):,}/{int(n):,}"
        for r, k, n in zip(
            rows["winner_disagreement_rate"],
            rows["n_winner_disagreements"],
            rows["n_protocol_pairs"],
            strict=True,
        )
    ]
    return rows


def _counts(series: pd.Series) -> pd.Series:
    return series.replace({"True": 1, "False": 0, True: 1, False: 0}).astype(int)


def factor_data(factors: pd.DataFrame) -> pd.DataFrame:
    """Pool factor-level sensitivity counts onto taxonomy choices, omitting sparse (< 10) choices."""
    cleaned = factors.assign(
        choice=factors["factor"].map(RANKING_FACTORS),
        n_matched_contrasts=factors["n_matched_contrasts"].astype(int),
        n_winner_changes=_counts(factors["n_winner_changes"]),
    )
    pooled = cleaned.groupby(["choice", "task"], as_index=False)[["n_matched_contrasts", "n_winner_changes"]].sum()
    max_by_choice = pooled.groupby("choice")["n_matched_contrasts"].max()
    kept_choices = [
        ch
        for ch in ("representation", "effect_isolation", "feature_selection", "metric", "aggregation")
        if max_by_choice.get(ch, 0) >= MIN_FACTOR_CONTRASTS
    ]
    indexed = pooled.set_index(["choice", "task"])
    records = []
    for ch in kept_choices:
        for task in BENCHMARK_TASKS:
            if (ch, task) in indexed.index:
                n = int(indexed.loc[(ch, task), "n_matched_contrasts"])
                k = int(indexed.loc[(ch, task), "n_winner_changes"])
            else:
                n, k = 0, 0
            enough = n >= MIN_FACTOR_CONTRASTS
            rate = k / n if enough else np.nan
            records.append(
                {
                    "choice": ch,
                    "column": AXIS_LABELS[ch],
                    "task": task,
                    "n": n,
                    "k": k,
                    "rate": rate,
                    "label": f"{rate:.0%}" if enough else "\u2013",
                    "count": f"{k}/{n}" if enough else "",
                }
            )
    out = pd.DataFrame.from_records(records)
    out["column"] = pd.Categorical(out["column"], categories=[AXIS_LABELS[ch] for ch in kept_choices], ordered=True)
    return out


# Shared vector primitives ---------------------------------------------------------------------------


def draw_icon(ax: Any, cx: float, cy: float, w: float, h: float, *, agree: bool, color: str, lw: float = 1.1) -> None:
    if agree:
        xs = [cx - 0.42 * w, cx - 0.10 * w, cx + 0.46 * w]
        ys = [cy - 0.02 * h, cy - 0.36 * h, cy + 0.38 * h]
        ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=6)
    else:
        dx, dy = 0.34 * w, 0.34 * h
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, linewidth=lw, solid_capstyle="round", zorder=6)
        ax.plot([cx - dx, cx + dx], [cy + dy, cy - dy], color=color, linewidth=lw, solid_capstyle="round", zorder=6)


def draw_vertical_dots(ax: Any, cx: float, cy: float, *, color: str = "#94A3B8") -> None:
    ax.scatter([cx, cx, cx], [cy + 2.3, cy, cy - 2.3], s=2.2, color=color, edgecolors="none", zorder=4)


def draw_section_badge(
    ax: Any,
    x: float,
    cy: float,
    tag: str,
    stage_key: str,
    *,
    dark: bool = False,
    fam: str,
    h: float = 9.2,
    pad_x: float = 3.2,
    fontsize: float = 5.3,
) -> float:
    st = stage_tokens(dark)[stage_key]
    w = max(12.5, len(tag) * 3.3 + 2 * pad_x)
    ax.add_patch(
        FancyBboxPatch(
            (x, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=2.0",
            facecolor=st["accent"],
            edgecolor="none",
            zorder=4,
        )
    )
    ax.text(
        x + w / 2,
        cy - 0.15,
        tag,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        family=fam,
        color=st["badge_text"],
        zorder=5,
        clip_on=False,
    )
    return w


def draw_horizontal_flow(
    fig: Any,
    rect: tuple[float, float, float, float],
    boxes: list[tuple[str, list[Any]]],
    *,
    box_weights: list[float] | None = None,
    dark: bool = False,
    tag: str = "A",
    tag_x: float = 0.008,
) -> None:
    c = colors(dark)
    fam = font_family()
    _, bottom, width, height = rect

    ax = fig.add_axes(rect)
    ax.set_facecolor(c["background"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    w_pt = width * TEXT_WIDTH_IN * 72.0
    h_pt = height * fig.get_figheight() * 72.0
    ax.set_xlim(0, w_pt)
    ax.set_ylim(0, h_pt)

    fig.text(
        tag_x,
        bottom + height + 1.0 / (fig.get_figheight() * 72.0),
        tag,
        fontsize=TAG_SIZE,
        fontweight="bold",
        va="top",
        ha="left",
        family=fam,
        color=c["foreground"],
    )

    pad_l = 16.0
    pad_r = 4.0
    arrow_gap = 16.0
    n_boxes = len(boxes)
    avail_w = w_pt - pad_l - pad_r - arrow_gap * (n_boxes - 1)
    weights = box_weights if box_weights is not None else [1.0] * n_boxes
    w_sum = sum(weights)
    box_ws = [avail_w * w / w_sum for w in weights]

    box_h = h_pt - 5.0
    box_y = 2.5
    card_bg = "#141923" if dark else "#FFFFFF"
    card_edge = "#64748B" if dark else "#475569"

    cur_bx = pad_l
    for idx, ((title, rows), box_w) in enumerate(zip(boxes, box_ws, strict=True)):
        bx = cur_bx
        cur_bx += box_w + arrow_gap
        ax.add_patch(
            FancyBboxPatch(
                (bx, box_y),
                box_w,
                box_h,
                boxstyle="round,pad=0,rounding_size=3.5",
                facecolor=card_bg,
                edgecolor=card_edge,
                linewidth=0.8,
                zorder=2,
            )
        )
        title_y = box_y + box_h - 8.5
        ax.text(
            bx + box_w / 2,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=BASE_SIZE - 0.1,
            fontweight="bold",
            family=fam,
            color=c["foreground"],
            zorder=3,
        )

        avail_h = (title_y - 6.5) - (box_y + 5.0)
        step = avail_h / max(len(rows), 1)
        top_row_y = (title_y - 7.5) - (avail_h - step * (len(rows) - 1)) / 2 + 1.0

        if rows and len(rows[0]) == 6:
            dot_x = bx + 7.5
            task_x = dot_x + 5.8
            mod_num_r = bx + 90.0
            mod_lbl_l = mod_num_r + 2.5
            dot_sep_x = mod_lbl_l + 22.8
            pro_num_r = dot_sep_x + 14.5
            pro_lbl_l = pro_num_r + 2.5
            arr_x = pro_lbl_l + 30.5
            pair_num_r = arr_x + 24.5
            pair_lbl_l = pair_num_r + 2.5
            fs = SMALL_SIZE - 0.35
            for r_idx, (t_name, m_num, p_num, pair_num, dot_col, dot_fill) in enumerate(rows):
                ry = top_row_y - r_idx * step
                ax.scatter(
                    [dot_x],
                    [ry],
                    s=13.5,
                    facecolors=dot_col if dot_fill else card_bg,
                    edgecolors=dot_col,
                    linewidths=0.95,
                    zorder=4,
                )
                ax.text(task_x, ry, t_name, ha="left", va="center", fontsize=fs, fontweight="bold", family=fam, color=c["foreground"], zorder=3)
                ax.text(mod_num_r, ry, m_num, ha="right", va="center", fontsize=fs, fontweight="bold", family=fam, color=c["foreground"], zorder=3)
                ax.text(mod_lbl_l, ry, "models", ha="left", va="center", fontsize=fs, family=fam, color=c["foreground"], zorder=3)
                ax.text(dot_sep_x, ry, "\u00b7", ha="center", va="center", fontsize=fs, family=fam, color=c["muted"], zorder=3)
                ax.text(pro_num_r, ry, p_num, ha="right", va="center", fontsize=fs, fontweight="bold", family=fam, color=c["foreground"], zorder=3)
                ax.text(pro_lbl_l, ry, "protocols", ha="left", va="center", fontsize=fs, family=fam, color=c["foreground"], zorder=3)
                ax.text(arr_x, ry, "\u2192", ha="center", va="center", fontsize=fs, family=fam, color=c["muted"], zorder=3)
                ax.text(pair_num_r, ry, pair_num, ha="right", va="center", fontsize=fs, fontweight="bold", family=fam, color=c["foreground"], zorder=3)
                ax.text(pair_lbl_l, ry, "pairs", ha="left", va="center", fontsize=fs, family=fam, color=c["foreground"], zorder=3)
        else:
            num_w = max((len(num) for num, _ in rows), default=0) * 3.55
            lbl_w = max((max(len(part) for part in lbl.split("\n")) for _, lbl in rows), default=0) * 3.15
            block_w = num_w + 4.5 + lbl_w
            split_x = bx + (box_w - block_w) / 2 + num_w
            for r_idx, (num, lbl) in enumerate(rows):
                ry = top_row_y - r_idx * step
                ax.text(
                    split_x,
                    ry,
                    num,
                    ha="right",
                    va="center",
                    fontsize=SMALL_SIZE,
                    fontweight="bold",
                    family=fam,
                    color=c["foreground"],
                    zorder=3,
                )
                ax.text(
                    split_x + 4.2,
                    ry,
                    lbl,
                    ha="left",
                    va="center",
                    fontsize=SMALL_SIZE,
                    linespacing=1.12,
                    family=fam,
                    color=c["foreground"],
                    zorder=3,
                )

        if idx < n_boxes - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (bx + box_w + 2.0, box_y + box_h / 2),
                    (bx + box_w + arrow_gap - 2.0, box_y + box_h / 2),
                    arrowstyle="-|>,head_length=3.5,head_width=2.2",
                    linewidth=0.9,
                    color=card_edge,
                    zorder=3,
                )
            )


# Figure 2 builder -----------------------------------------------------------------------------------


def _draw_verdict_badge(ax: Any, vx: float, cy: float, vw: float, vh: float, *, agree: bool, dark: bool, fam: str) -> None:
    if agree:
        bfill = "#1E2530" if dark else "#F3F5F8"
        bedge = "#64748B" if dark else "#94A3B8"
        bink = "#E2E8F0" if dark else "#334155"
        btxt, bweight = "Agree", "normal"
        icon_dx, txt_dx = -10.5, 3.8
    else:
        bfill = "#F3F4F6" if dark else "#1E293B"
        bedge = bfill
        bink = "#0E1117" if dark else "#FFFFFF"
        btxt, bweight = "Disagree", "bold"
        icon_dx, txt_dx = -14.2, 4.0

    ax.add_patch(
        FancyBboxPatch(
            (vx, cy - vh / 2),
            vw,
            vh,
            boxstyle="round,pad=0,rounding_size=2.0",
            facecolor=bfill,
            edgecolor=bedge,
            linewidth=0.65,
            zorder=3,
        )
    )
    draw_icon(ax, vx + vw / 2 + icon_dx, cy, 4.4, 4.6, agree=agree, color=bink)
    ax.text(
        vx + vw / 2 + txt_dx,
        cy,
        btxt,
        ha="center",
        va="center",
        fontsize=SMALL_SIZE - 0.45,
        fontweight=bweight,
        family=fam,
        color=bink,
        zorder=4,
    )


def evaluation_practice_figure(
    census: Path,
    ranking: Path | None = None,
    *,
    dark: bool = False,
    scope_audit: Path = SCOPE_AUDIT,
) -> Any:
    """Compose Fig. 2 (Literature census + 2-work schematic + marginal prevalence) from source-data CSVs."""
    del ranking, scope_audit  # retained in signature for backwards compatibility
    numbers = workflow_numbers(census)
    tax_agree = pd.read_csv(census / "taxonomy-choice-agreement.csv", keep_default_na=False)
    marg_df = pd.read_csv(census / "marginal-choice-prevalence.csv", keep_default_na=False)

    census_df = tax_agree.assign(disagreement=1.0 - tax_agree["pair_sharing"])
    marginals: dict[str, list[tuple[str, float]]] = {}
    for bar, grp in marg_df.sort_values("order").groupby("bar", sort=False):
        marginals[str(bar)] = [(str(r.segment), float(r.fraction)) for r in grp.itertuples(index=False)]
    n_reported = int(marg_df["total"].iloc[0]) if not marg_df.empty else numbers["protocol_records"]

    c = colors(dark)
    stages = stage_tokens(dark)
    fam = font_family()
    fig_h = FIGURE_HEIGHT_IN
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, fig_h), dpi=300, facecolor=c["background"])
    height_pt = fig_h * 72.0
    width_pt = TEXT_WIDTH_IN * 72.0
    tag_x = 0.008
    card_bg = "#141923" if dark else "#FFFFFF"
    unshared_ink = "#CBD5E1" if dark else "#475569"

    # 1. Panel A: Census workflow
    wf_pt = 55.0
    wf_bottom = 1.0 - (3.0 + wf_pt) / height_pt
    boxes_a = [
        (
            f"Literature corpus ({numbers['works']} works)",
            [
                (f"{numbers['model_papers']}", "model papers"),
                (f"{numbers['benchmarks']}", "benchmark papers"),
                (f"{numbers['competitions']}", "competitions"),
            ],
        ),
        (
            "Taxonomy annotation (Fig. 1)",
            [
                (f"{numbers['protocol_records']:,}", "reported protocols"),
                (f"{numbers['distinct_protocols']:,}", "distinct protocols"),
                ("1\u201315+", "protocols per work"),
            ],
        ),
        (
            "Within-task census (B\u2013D)",
            [
                (f"{numbers['census_tasks']}", f"tasks (with at least {MIN_TASK_PAPERS} works)"),
                (f"{numbers['min_works']}\u2013{numbers['max_works']}", "works per task"),
                (f"{numbers['min_pairs']:,}\u2013{numbers['max_pairs']:,}", f"work pairs per task ({numbers['total_pairs']:,})"),
            ],
        ),
    ]
    draw_horizontal_flow(
        fig,
        (0.0, wf_bottom, 1.0, wf_pt / height_pt),
        boxes_a,
        box_weights=[0.87, 0.88, 1.25],
        dark=dark,
        tag="A",
        tag_x=tag_x,
    )

    # 2. Panel B: Two-work multi-protocol schematic
    schem_pt = 124.0
    schem_top = wf_bottom - 7.5 / height_pt
    schem_bottom = schem_top - schem_pt / height_pt

    ax_b = fig.add_axes((0.0, schem_bottom, 1.0, schem_pt / height_pt))
    ax_b.set_facecolor(c["background"])
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.set_xlim(0, width_pt)
    ax_b.set_ylim(0, schem_pt)

    fig.text(
        tag_x,
        schem_top + 1.0 / height_pt,
        "B",
        fontsize=TAG_SIZE,
        fontweight="bold",
        va="top",
        ha="left",
        family=fam,
        color=c["foreground"],
    )

    leg_left_frac = 0.742
    leg_right_frac = 0.992

    stub_x = 2.0
    stub_w = 37.5
    cols_spec = [
        ("2.2", "Feature selection\n& weighting", "representation", 60.0),
        ("2.3", "Embedding &\nenrichment", "representation", 44.0),
        ("2.4", "Population\nsummarization", "representation", 44.5),
        ("2.5", "Perturbation\neffect isolation", "representation", 48.5),
        ("3", "Metric", "metrics", 39.0),
    ]
    col_gap = 2.8
    cur_x = stub_x + stub_w + 2.0
    col_bounds: list[tuple[str, str, str, float, float]] = []
    for sec, title, st_key, cw in cols_spec:
        col_bounds.append((sec, title, st_key, cur_x, cw))
        cur_x += cw + col_gap

    div_x = cur_x + 0.5
    full_x = div_x + 3.8
    full_w = 40.0

    verdict_y = 9.0
    rule_y = 19.0
    pill_h = 11.8
    wb_dots_y = 26.5
    wb_p2_y = 37.0
    wb_p1_y = 50.5
    wa_dots_y = 63.0
    wa_p2_y = 73.5
    wa_p1_y = 87.0
    header_rule_y = 96.5
    header_text_y = 99.0
    badge_y = 117.5

    for sec, title, st_key, cx, cw in col_bounds:
        st = stages[st_key]
        ax_b.plot([cx, cx + cw], [header_rule_y, header_rule_y], color=st["accent"], linewidth=1.6, solid_capstyle="butt", zorder=3)
        bw = max(12.0, len(sec) * 3.2 + 5.6)
        draw_section_badge(ax_b, cx + (cw - bw) / 2, badge_y, sec, st_key, dark=dark, fam=fam, h=8.2, pad_x=2.6, fontsize=5.0)
        ax_b.text(
            cx + cw / 2,
            header_text_y,
            title,
            ha="center",
            va="bottom",
            fontsize=SMALL_SIZE - 0.55,
            fontweight="bold",
            linespacing=1.02,
            family=fam,
            color=c["foreground"],
            clip_on=False,
        )

    ax_b.plot([full_x, full_x + full_w], [header_rule_y, header_rule_y], color=c["muted"], linewidth=1.6, solid_capstyle="butt", zorder=3)
    ax_b.text(
        full_x + full_w / 2,
        header_text_y,
        "All choices\n(full protocol)",
        ha="center",
        va="bottom",
        fontsize=SMALL_SIZE - 0.55,
        fontweight="bold",
        linespacing=1.02,
        family=fam,
        color=c["foreground"],
        clip_on=False,
    )

    ax_b.plot([div_x, div_x], [verdict_y - 6.0, badge_y + 4.0], color=c["muted"], linewidth=0.6, linestyle=":", zorder=1)
    ax_b.plot([stub_x, full_x + full_w], [rule_y, rule_y], color=c["grid"], linewidth=0.7, zorder=1)

    bracket_x = stub_x + stub_w - 4.0
    for work_label, y_top, y_bot in (("Work A", wa_p1_y, wa_dots_y), ("Work B", wb_p1_y, wb_dots_y)):
        ymid = 0.5 * (y_top + y_bot) + 1.5
        ax_b.text(bracket_x - 3.2, ymid, work_label, ha="right", va="center", fontsize=BASE_SIZE - 0.4, fontweight="bold", family=fam, color=c["foreground"])
        bx0, bx1 = bracket_x, bracket_x + 2.6
        yt, yb = y_top + 4.5, y_bot - 2.2
        ax_b.plot([bx1, bx0, bx0, bx1], [yt, yt, yb, yb], color=c["muted"], linewidth=0.8, solid_capstyle="butt")

    protocols = [
        (
            wa_p1_y,
            [
                ("All genes", False),
                ("Gene expr.", True),
                ("Pseudobulk", True),
                ("Control-centered", False),
                ("MSE", False),
            ],
            "Protocol 1",
        ),
        (
            wa_p2_y,
            [
                ("Top-20 DEGs", True),
                ("Gene expr.", True),
                ("Pseudobulk", True),
                ("Uncentered", True),
                ("MAE", False),
            ],
            "Protocol 2",
        ),
        (
            wb_p1_y,
            [
                ("Top-20 DEGs", True),
                ("Gene expr.", True),
                ("Pseudobulk", True),
                ("Uncentered", True),
                ("Pearson", False),
            ],
            "Protocol 3",
        ),
        (
            wb_p2_y,
            [
                ("2,000 HVGs + target", False),
                ("PCA", False),
                ("Single-cell", False),
                ("Uncentered", True),
                ("MMD", False),
            ],
            "Protocol 4",
        ),
    ]

    first_cx = col_bounds[0][3]
    conn_col = "#475569" if dark else "#CBD5E1"
    for y, cells, proto_name in protocols:
        ax_b.plot([first_cx + 3.0, full_x - 2.4], [y, y], color=conn_col, linewidth=0.8, zorder=1)
        ax_b.plot(
            [full_x - 3.8, full_x - 1.3, full_x - 3.8],
            [y + 1.6, y, y - 1.6],
            color=c["muted"],
            linewidth=0.8,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )
        for (_, _, st_key, cx, cw), (label, shared) in zip(col_bounds, cells, strict=True):
            st = stages[st_key]
            if shared:
                fill, edge, lw, ink, weight = st["chip_bg"], st["accent"], 0.85, st["accent_text"], "bold"
            else:
                fill, edge, lw, ink, weight = card_bg, st["pill_border"], 0.55, unshared_ink, "normal"
            ax_b.add_patch(
                FancyBboxPatch((cx, y - pill_h / 2), cw, pill_h, boxstyle="round,pad=0,rounding_size=2.0", facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2)
            )
            ax_b.text(cx + cw / 2, y, label, ha="center", va="center", fontsize=SMALL_SIZE - 0.7, fontweight=weight, family=fam, color=ink, zorder=3)

        ax_b.add_patch(
            FancyBboxPatch((full_x, y - pill_h / 2), full_w, pill_h, boxstyle="round,pad=0,rounding_size=2.0", facecolor=card_bg, edgecolor=c["grid"], linewidth=0.55, zorder=2)
        )
        ax_b.text(full_x + full_w / 2, y, proto_name, ha="center", va="center", fontsize=SMALL_SIZE - 0.7, family=fam, color=unshared_ink, zorder=3)

    for yd in (wa_dots_y, wb_dots_y):
        for _, _, _, cx, cw in col_bounds:
            draw_vertical_dots(ax_b, cx + cw / 2, yd, color=c["muted"])
        draw_vertical_dots(ax_b, full_x + full_w / 2, yd, color=c["muted"])

    ax_b.text(stub_x + stub_w - 1.5, verdict_y, "Work pair", ha="right", va="center", fontsize=SMALL_SIZE - 0.3, fontweight="bold", family=fam, color=c["foreground"])
    for vx, vw, agree in [
        (col_bounds[0][3], col_bounds[0][4], True),
        (col_bounds[1][3], col_bounds[1][4], True),
        (col_bounds[2][3], col_bounds[2][4], True),
        (col_bounds[3][3], col_bounds[3][4], True),
        (col_bounds[4][3], col_bounds[4][4], False),
        (full_x, full_w, False),
    ]:
        _draw_verdict_badge(ax_b, vx, verdict_y, vw, 11.8, agree=agree, dark=dark, fam=fam)

    leg_x = leg_left_frac * width_pt
    leg_w = (leg_right_frac - leg_left_frac) * width_pt
    leg_y = verdict_y - 5.5
    leg_h = header_rule_y - leg_y + 2.0
    ax_b.add_patch(Rectangle((leg_x, leg_y), leg_w, leg_h, facecolor=card_bg, edgecolor=c["muted"], linewidth=0.6, zorder=2))

    lx = leg_x + 5.5
    ax_b.text(lx, leg_y + leg_h - 8.5, "Work-pair comparison", ha="left", va="center", fontsize=SMALL_SIZE, fontweight="bold", family=fam, color=c["foreground"])

    y_i1 = leg_y + leg_h - 21.5
    ax_b.add_patch(
        FancyBboxPatch((lx, y_i1 - 4.3), 15.5, 8.6, boxstyle="round,pad=0,rounding_size=1.8", facecolor=stages["representation"]["chip_bg"], edgecolor=stages["representation"]["accent"], linewidth=0.8, zorder=3)
    )
    ax_b.text(lx + 19.5, y_i1, "Choice used in both works", ha="left", va="center", fontsize=SMALL_SIZE - 0.45, family=fam, color=c["foreground"])

    y_i2 = leg_y + leg_h - 38.0
    agree_bg = "#1E2530" if dark else "#F3F5F8"
    agree_ink = "#E2E8F0" if dark else "#334155"
    ax_b.add_patch(FancyBboxPatch((lx, y_i2 - 4.6), 15.5, 9.2, boxstyle="round,pad=0,rounding_size=1.8", facecolor=agree_bg, edgecolor=c["muted"], linewidth=0.6, zorder=3))
    draw_icon(ax_b, lx + 7.75, y_i2, 3.9, 4.1, agree=True, color=agree_ink)
    ax_b.text(lx + 19.5, y_i2, "Agree: at least one shared\nchoice across protocols", ha="left", va="center", fontsize=SMALL_SIZE - 0.5, linespacing=1.08, family=fam, color=c["foreground"])

    y_i3 = leg_y + leg_h - 59.0
    dis_bg = "#F3F4F6" if dark else "#1E293B"
    dis_ink = "#0E1117" if dark else "#FFFFFF"
    ax_b.add_patch(FancyBboxPatch((lx, y_i3 - 4.6), 15.5, 9.2, boxstyle="round,pad=0,rounding_size=1.8", facecolor=dis_bg, edgecolor=dis_bg, linewidth=0.6, zorder=3))
    draw_icon(ax_b, lx + 7.75, y_i3, 3.9, 4.1, agree=False, color=dis_ink)
    ax_b.text(lx + 19.5, y_i3, "Disagree: not a single\nshared choice or protocol\n(counted in C)", ha="left", va="center", fontsize=SMALL_SIZE - 0.5, linespacing=1.08, family=fam, color=c["foreground"])

    y_i4 = leg_y + 8.0
    draw_vertical_dots(ax_b, lx + 7.75, y_i4, color=c["muted"])
    ax_b.text(lx + 19.5, y_i4, "Further protocols in work", ha="left", va="center", fontsize=SMALL_SIZE - 0.5, family=fam, color=c["foreground"])

    # 3. Bottom Row: Panel C (Census disagreement) + Panel D (Disentangled marginal prevalence)
    cd_top = schem_bottom - 9.0 / height_pt
    cd_bottom = 52.0 / height_pt
    cd_h = cd_top - cd_bottom

    x0_c_plot = 0.278
    c_width = 0.228
    x0_d_plot = x0_c_plot + c_width + 0.068
    d_width = 0.978 - x0_d_plot

    ax_c = fig.add_axes((x0_c_plot, cd_bottom, c_width, cd_h))
    ax_c.set_facecolor(c["background"])
    for spine in ax_c.spines.values():
        spine.set_visible(False)

    y_map = {
        "fsw": 5.95,
        "emb": 4.95,
        "pop": 3.95,
        "eff": 2.75,
        "met": 1.45,
        "full": 0.0,
    }
    y_min_c, y_max_c = -0.55, 6.55

    c_rows = [
        ("fsw", "2.2", "representation", "Feature selection & weighting"),
        ("emb", "2.3", "representation", "Embedding & enrichment"),
        ("pop", "2.4", "representation", "Population summarization"),
        ("eff", "2.5", "representation", "Perturbation effect isolation"),
        ("met", "3", "metrics", "Metric"),
        ("full", "", "", "All choices (full protocol)"),
    ]

    ax_c.set_xlim(-0.03, 1.03)
    ax_c.set_ylim(y_min_c, y_max_c)
    for gx in (0.0, 0.5, 1.0):
        ax_c.axvline(gx, color=c["grid"], linewidth=0.45, zorder=0)
    ax_c.axhline(0.75, color=c["muted"], linewidth=0.5, linestyle=":", zorder=1)

    ax_c.set_yticks([])
    ax_c.set_xticks([0.0, 0.5, 1.0])
    ax_c.set_xticklabels(["0%", "50%", "100%"], fontsize=BASE_SIZE - 0.5, family=fam, color=c["foreground"])
    ax_c.tick_params(axis="x", length=0, pad=2)

    tasks = task_order(census_df["group"])
    offsets = {t: 0.24 - 0.48 * i / max(len(tasks) - 1, 1) for i, t in enumerate(tasks)}

    med = census_df.groupby("axis", as_index=False)["disagreement"].median()
    for r in med.itertuples(index=False):
        if r.axis in y_map:
            y = y_map[r.axis]
            ax_c.plot([0.0, r.disagreement], [y, y], color=c["grid"], linewidth=6.0, solid_capstyle="butt", zorder=1)

    for r in census_df.itertuples(index=False):
        if r.axis in y_map:
            y = y_map[r.axis] + offsets[r.group]
            col = TASK_COLORS[r.group]
            face = col if r.group.endswith("Few-shot") else c["background"]
            ax_c.scatter([r.disagreement], [y], s=13.5, facecolors=face, edgecolors=col, linewidths=0.85, zorder=3)

    ax_c_lbl = fig.add_axes((0.0, cd_bottom, x0_c_plot, cd_h))
    ax_c_lbl.set_facecolor("none")
    for spine in ax_c_lbl.spines.values():
        spine.set_visible(False)
    ax_c_lbl.set_xticks([])
    ax_c_lbl.set_yticks([])
    lbl_w_pt = x0_c_plot * width_pt
    lbl_h_pt = cd_h * height_pt
    ax_c_lbl.set_xlim(0, lbl_w_pt)
    ax_c_lbl.set_ylim(0, lbl_h_pt)
    bw_c = 15.0
    bx_c = lbl_w_pt - bw_c - 4.0
    for key, sec, st_key, label in c_rows:
        yd = y_map[key]
        yp = (yd - y_min_c) / (y_max_c - y_min_c) * lbl_h_pt
        if sec:
            draw_section_badge(ax_c_lbl, bx_c, yp, sec, st_key, dark=dark, fam=fam, h=8.3, pad_x=2.4, fontsize=4.9)
            ax_c_lbl.text(bx_c - 3.2, yp, label, ha="right", va="center", fontsize=BASE_SIZE - 0.45, family=fam, color=c["foreground"])
        else:
            ax_c_lbl.text(bx_c - 3.2, yp, label, ha="right", va="center", fontsize=BASE_SIZE - 0.45, fontweight="bold", family=fam, color=c["foreground"])

    y_min_d = 0.85
    d_frac_bottom = cd_bottom + cd_h * (y_min_d - y_min_c) / (y_max_c - y_min_c)
    d_frac_h = (cd_bottom + cd_h) - d_frac_bottom

    ax_d = fig.add_axes((x0_d_plot, d_frac_bottom, d_width, d_frac_h))
    ax_d.set_facecolor(c["background"])
    for spine in ax_d.spines.values():
        spine.set_visible(False)
    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(y_min_d, y_max_c)
    ax_d.set_yticks([])
    ax_d.set_xticks([0.0, 0.5, 1.0])
    ax_d.set_xticklabels(["0%", "50%", "100%"], fontsize=BASE_SIZE - 0.5, family=fam, color=c["foreground"])
    ax_d.tick_params(axis="x", length=0, pad=2)

    palettes = {
        "representation": [("#6D4C9E", "#FFFFFF"), ("#9577C3", "#FFFFFF"), ("#C7B8E0", "#1E293B")],
        "metrics": [("#1F6FA8", "#FFFFFF"), ("#5596C9", "#FFFFFF")],
    }
    other_style = ("#2A3240", "#CBD5E1") if dark else ("#E6EBF1", "#475569")

    def _draw_stacked_bar(y_center: float, segs: list[tuple[str, float]], st_key: str, bh: float, *, sub_lbl: str = "") -> None:
        if sub_lbl:
            ax_d.text(
                -0.018,
                y_center,
                sub_lbl,
                ha="right",
                va="center",
                fontsize=SMALL_SIZE - 0.95,
                family=fam,
                color=c["muted"],
                clip_on=False,
            )
        pal = palettes[st_key]
        lx_bar = 0.0
        for s_idx, (s_lbl, frac) in enumerate(segs):
            is_other = s_lbl.startswith("Other")
            fill, ink = other_style if is_other else pal[min(s_idx, len(pal) - 1)]
            ax_d.add_patch(
                Rectangle(
                    (lx_bar, y_center - bh / 2),
                    frac,
                    bh,
                    facecolor=fill,
                    edgecolor=c["background"],
                    linewidth=0.7,
                    zorder=2,
                )
            )
            pct_str = f"{frac:.0%}"
            full_lbl = f"{s_lbl} {pct_str}"
            seg_pt = frac * d_width * width_pt
            if seg_pt >= len(full_lbl) * 2.25 + 2.0:
                ax_d.text(
                    lx_bar + frac / 2,
                    y_center,
                    full_lbl,
                    ha="center",
                    va="center",
                    fontsize=SMALL_SIZE - 0.95,
                    fontweight="bold" if ink == "#FFFFFF" else "normal",
                    family=fam,
                    color=ink,
                    zorder=3,
                )
            elif seg_pt >= 14.5:
                ax_d.text(
                    lx_bar + frac / 2,
                    y_center,
                    pct_str,
                    ha="center",
                    va="center",
                    fontsize=SMALL_SIZE - 0.95,
                    family=fam,
                    color=ink,
                    zorder=3,
                )
            lx_bar += frac

    for bar_key, st_key in (("fsw", "representation"), ("emb", "representation"), ("pop", "representation"), ("met", "metrics")):
        if bar_key in marginals:
            _draw_stacked_bar(y_map[bar_key], marginals[bar_key], st_key, 0.62)
    if "eff_op" in marginals:
        _draw_stacked_bar(y_map["eff"] + 0.30, marginals["eff_op"], "representation", 0.50, sub_lbl="Operator")
    if "eff_ref" in marginals:
        _draw_stacked_bar(y_map["eff"] - 0.30, marginals["eff_ref"], "representation", 0.50, sub_lbl="Reference")
    ax_d.plot([-0.158, -0.168, -0.168, -0.158], [y_map["eff"] + 0.46, y_map["eff"] + 0.46, y_map["eff"] - 0.46, y_map["eff"] - 0.46], color=c["muted"], linewidth=0.65, clip_on=False)

    c_title_y = (52.0 - 12.5) / height_pt
    d_title_y = d_frac_bottom - 12.5 / height_pt
    fig.text(x0_c_plot + c_width / 2, c_title_y, "Pairs of works that disagree", ha="center", va="top", fontsize=BASE_SIZE - 0.2, family=fam, color=c["foreground"])
    fig.text(
        x0_d_plot + d_width / 2,
        d_title_y,
        f"Prevalence across {n_reported:,} reported protocols\n(grey: other choices)",
        ha="center",
        va="top",
        fontsize=BASE_SIZE - 0.25,
        linespacing=1.12,
        family=fam,
        color=c["foreground"],
    )
    for tag, xp in (("C", tag_x), ("D", x0_d_plot - 0.056)):
        fig.text(xp, cd_top + 2.0 / height_pt, tag, fontsize=TAG_SIZE, fontweight="bold", va="top", ha="left", family=fam, color=c["foreground"])

    # Horizontal 2 x 3 bottom task legend
    leg_bot_h_pt = 26.0
    ax_bot_leg = fig.add_axes((0.08, 2.0 / height_pt, 0.84, leg_bot_h_pt / height_pt))
    ax_bot_leg.set_facecolor(card_bg)
    for spine in ax_bot_leg.spines.values():
        spine.set_visible(False)
    ax_bot_leg.set_xticks([])
    ax_bot_leg.set_yticks([])
    blw = 0.84 * width_pt
    ax_bot_leg.set_xlim(0, blw)
    ax_bot_leg.set_ylim(0, leg_bot_h_pt)
    ax_bot_leg.add_patch(Rectangle((0, 0.5), blw, leg_bot_h_pt - 1.0, facecolor=card_bg, edgecolor=c["muted"], linewidth=0.5))

    for idx, t in enumerate(tasks):
        col_i = idx % 3
        row_i = idx // 3
        ix = 8.0 + col_i * (blw / 3.0)
        iy = 18.2 if row_i == 0 else 7.5
        col = TASK_COLORS[t]
        face = col if t.endswith("Few-shot") else card_bg
        ax_bot_leg.plot([ix, ix + 10.5], [iy, iy], color=col, linewidth=0.9, zorder=2)
        ax_bot_leg.scatter([ix + 5.25], [iy], s=13, facecolors=face, edgecolors=col, linewidths=0.85, zorder=3)
        ax_bot_leg.text(ix + 14.0, iy, t, ha="left", va="center", fontsize=SMALL_SIZE - 0.45, family=fam, color=c["foreground"])

    return fig


def render(census: Path, output: Path, ranking: Path | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for dark in (False, True):
        fig = evaluation_practice_figure(census, ranking, dark=dark)
        mode = "dark" if dark else "light"
        for suffix in ("png", "pdf"):
            with mpl.rc_context({"pdf.fonttype": 42}):
                fig.savefig(output / f"evaluation-practice-{mode}.{suffix}", dpi=300, facecolor=fig.get_facecolor())
        with mpl.rc_context({"svg.fonttype": "none"}):
            fig.savefig(output / f"evaluation-practice-{mode}.svg", dpi=300, facecolor=fig.get_facecolor())
        plt.close(fig)

    inputs = [
        census / "corpus-summary.csv",
        census / "task-summary.csv",
        census / "taxonomy-choice-agreement.csv",
        census / "marginal-choice-prevalence.csv",
    ]
    (output / "figure-manifest.json").write_text(
        json.dumps(
            {
                "workflow_numbers": workflow_numbers(census),
                "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            },
            indent=2,
        )
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--census", type=Path, default=DEFAULT_CENSUS)
    parser.add_argument("--ranking", type=Path, default=None, help="Optional (unused for split Fig. 2)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(args.census, args.output, args.ranking)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

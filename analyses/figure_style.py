"""Shared Plotnine style and colours for every manuscript figure.

All figures are authored at the manuscript text width so that LaTeX never
rescales them; font sizes below are therefore final printed sizes in points.

Colour encodes the prediction task consistently across figures: hue is the
intervention modality and shade is the target-context data (dark few-shot,
light zero-shot). The palette is Okabe–Ito; the light shades fall below 3:1
contrast on white, so they are always paired with a second encoding (line type
or a direct label) and text is never drawn in a series colour.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from plotnine import element_blank, element_line, element_rect, element_text, theme, theme_minimal

from analyses.vocabulary import BENCHMARK_TASKS, CENSUS_TASKS

TEXT_WIDTH_IN = 16.5 / 2.54
"""MetricsPaper ``main.tex`` text width (16.5 cm)."""

BASE_SIZE = 7.0
TAG_SIZE = 9.0
SMALL_SIZE = 6.0

LIGHT = {"background": "#FFFFFF", "foreground": "#171717", "grid": "#E3E5E8", "muted": "#68707D"}
DARK = {"background": "#0E1117", "foreground": "#F3F4F6", "grid": "#343A46", "muted": "#AAB1BC"}

TASK_COLORS = {
    "Genetic single, Few-shot": "#0072B2",
    "Genetic single, Zero-shot": "#56B4E9",
    "Genetic combination, Few-shot": "#CC79A7",
    "Genetic combination, Zero-shot": "#CC79A7",
    "Chemical single, Few-shot": "#D55E00",
    "Chemical single, Zero-shot": "#E69F00",
    "Chemical combination, Few-shot": "#8C3B00",
    "Chemical combination, Zero-shot": "#B85D19",
    "Biological single, Few-shot": "#006B4E",
    "Biological single, Zero-shot": "#009E73",
    "Biological combination, Few-shot": "#2B5C4F",
    "Biological combination, Zero-shot": "#528577",
}
"""Census task → colour (hue by intervention modality/order, darker shade for few-shot than zero-shot)."""

TARGET_CONTEXT_LINETYPES = {"Few-shot": "solid", "Zero-shot": "dashed"}

BENCHMARK_TASK_COLORS = {task: TASK_COLORS[CENSUS_TASKS[task]] for task in BENCHMARK_TASKS}
"""Benchmark task id → the colour of the census task it belongs to."""

STAGE_TOKENS_LIGHT = {
    "representation": {
        "accent": "#6D4C9E",
        "accent_text": "#4C3275",
        "badge_text": "#FFFFFF",
        "pill_border": "#C9BBE0",
        "chip_bg": "#F3EFF9",
    },
    "metrics": {
        "accent": "#1F6FA8",
        "accent_text": "#175582",
        "badge_text": "#FFFFFF",
        "pill_border": "#B5D2E8",
        "chip_bg": "#EDF5FB",
    },
    "cross_perturbation": {
        "accent": "#1B7F6B",
        "accent_text": "#136050",
        "badge_text": "#FFFFFF",
        "pill_border": "#ACD8CE",
        "chip_bg": "#E9F6F3",
    },
    "reporting": {
        "accent": "#B4691E",
        "accent_text": "#854B12",
        "badge_text": "#FFFFFF",
        "pill_border": "#E2C5A1",
        "chip_bg": "#F7EFE3",
    },
}
"""Figure 1 taxonomy stage palette (light mode), synchronized with MetricsPaper design tokens."""

STAGE_TOKENS_DARK = {
    "representation": {
        "accent": "#A78BD6",
        "accent_text": "#D5C5F0",
        "badge_text": "#0E1820",
        "pill_border": "#4D4173",
        "chip_bg": "#23233A",
    },
    "metrics": {
        "accent": "#5CAEE0",
        "accent_text": "#A9D8F5",
        "badge_text": "#0E1820",
        "pill_border": "#2E5B7D",
        "chip_bg": "#1A3246",
    },
    "cross_perturbation": {
        "accent": "#4DC2A8",
        "accent_text": "#9DE2D2",
        "badge_text": "#0E1820",
        "pill_border": "#296157",
        "chip_bg": "#183430",
    },
    "reporting": {
        "accent": "#E0A455",
        "accent_text": "#F2CCA0",
        "badge_text": "#0E1820",
        "pill_border": "#634C2C",
        "chip_bg": "#2F271C",
    },
}
"""Figure 1 taxonomy stage palette (dark mode), synchronized with MetricsPaper design tokens."""


def stage_tokens(dark: bool = False) -> dict[str, dict[str, str]]:
    return STAGE_TOKENS_DARK if dark else STAGE_TOKENS_LIGHT


def colors(dark: bool = False) -> dict[str, str]:
    return DARK if dark else LIGHT


@cache
def font_family() -> str:
    """Arial for print; DejaVu Sans where Arial is not installed (e.g. Linux servers)."""

    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return "Arial" if "Arial" in installed else "DejaVu Sans"


def paper_theme(dark: bool = False, base_size: float = BASE_SIZE) -> Any:
    """Base theme: no axis lines or ticks, recessive major grid, bold lower-case panel tags."""

    c = colors(dark)
    return theme_minimal(base_family=font_family(), base_size=base_size) + theme(
        text=element_text(color=c["foreground"]),
        axis_text=element_text(color=c["foreground"], size=base_size - 0.5),
        axis_title=element_text(color=c["foreground"], size=base_size),
        axis_ticks=element_blank(),
        panel_grid_major=element_line(color=c["grid"], size=0.35),
        panel_grid_minor=element_blank(),
        panel_background=element_rect(fill=c["background"], color=c["background"]),
        plot_background=element_rect(fill=c["background"], color=c["background"]),
        plot_tag=element_text(size=TAG_SIZE, weight="bold", color=c["foreground"]),
        plot_tag_location="plot",
        plot_tag_position="topleft",
        legend_background=element_rect(fill=c["background"], color=c["background"]),
        legend_key=element_rect(fill=c["background"], color=c["background"]),
        legend_text=element_text(color=c["foreground"], size=SMALL_SIZE),
        legend_title=element_text(color=c["foreground"], size=base_size - 0.5),
        svg_usefonts=True,
    )


def percent(values) -> list[str]:
    return [f"{value:.0%}" for value in values]

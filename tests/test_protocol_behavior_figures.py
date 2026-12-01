from __future__ import annotations

import numpy as np
import pandas as pd

from analyses.figure_style import LIGHT
from analyses.manuscript_figures.protocol_behavior import (
    PROTOCOLS,
    UNITS,
    criterion_latex,
    drf_table,
    protocol_configuration,
    timing_table,
)


def test_configuration_follows_scperteval_protocols_and_default_controls():
    config = protocol_configuration().set_index("protocol")

    assert list(config.index) == PROTOCOLS
    assert config.loc["pearson_pert", ["centering", "negative"]].tolist() == ["Pert.", "Ctrl mean"]
    assert config.loc["pearson", ["positive", "negative"]].tolist() == ["Interp. TD", "Pert. mean"]
    assert config.loc["rank", "negative"] == "Global mean"
    assert config.loc["de_auroc", ["representation", "positive", "negative"]].tolist() == ["DE", "TD", "Pert. cells"]
    assert config.loc["energy_distance_pca_k=50", "space"] == "PCA-50"
    assert config.loc["wmse_exp4", "weight"] == "4"


def test_criterion_latex_labels():
    assert criterion_latex("Welch t-test |stat|>2") == "$t$-test, $|t| > 2$"
    assert criterion_latex("MWU |delta|>0.15") == r"MWU, $|\delta| > 0.15$"
    assert criterion_latex("MWU padj<0.05") == r"MWU, $p_{\mathrm{adj}} < 0.05$"


def test_dark_mode_tables_keep_dark_ink_on_light_value_tiles(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    drf = pd.DataFrame({"protocol": PROTOCOLS})
    timing = pd.DataFrame({"protocol": PROTOCOLS})
    for index, unit in enumerate(UNITS):
        drf[unit] = -0.9 if index == 0 else (0.9 if index == 1 else 0.0)
        timing[unit] = 1000.0 if index == 0 else 1.0
    drf.loc[0, UNITS[2]] = np.nan
    timing["TOTAL"] = timing[UNITS].sum(axis=1)
    drf.to_csv(tmp_path / "drf_table_mean.csv", index=False)
    timing.to_csv(tmp_path / "metric_timing_table.csv", index=False)

    drf_fig = drf_table(tmp_path, statistic="mean", dark=True).draw()
    try:
        by_text = {}
        for item in drf_fig.axes[0].texts:
            by_text.setdefault(item.get_text(), set()).add(to_hex(item.get_color()).upper())
        assert by_text["+0.00"] == {LIGHT["foreground"].upper()}
        assert by_text["-0.90"] == {"#FFFFFF"}
        assert by_text["+0.90"] == {"#FFFFFF"}
        assert "–" in by_text
    finally:
        plt.close(drf_fig)

    timing_fig = timing_table(tmp_path, dark=True).draw()
    try:
        by_text = {}
        for item in timing_fig.axes[0].texts:
            by_text.setdefault(item.get_text(), set()).add(to_hex(item.get_color()).upper())
        assert by_text["1.0"] == {LIGHT["foreground"].upper()}
        assert by_text["1,000"] == {"#FFFFFF"}
    finally:
        plt.close(timing_fig)

"""Figures 4 and 5 of the paper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
# Every method has the same color in all panels.
COLORS = {"TRACE-NN": "#257de0", "FIDDLE (target only)": "#f47230",
          "FIDDLE (source only)": "#00b894", "l1-TCL (DragonNet)": "#f2a600",
          "l1-TCL (TARNet)": "#ee7fac", "Finetune Vanilla-NN": "#008a17",
          "Finetune LASSO": "#6a4ce2"}
MARKERS = dict(zip(COLORS, "osD^vPX", strict=True))
ORACLE = "Oracle AIPW"


def _pyplot():
    """Load matplotlib with the settings of our figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c2c2c2",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def _save(fig, path: Path) -> list[Path]:
    """Write a figure as PDF and PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    files = [path.with_suffix(s) for s in (".pdf", ".png")]
    for file in files:
        fig.savefig(file)
    return files


def budget_heatmap(grid: pd.DataFrame, path: Path) -> list[Path]:
    """Figure 4: error for every pair of outcome and propensity budgets."""
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap

    blues = LinearSegmentedColormap.from_list("error", ["#eaf3fe", "#84b9f3", "#0f4a96"])
    values = grid.to_numpy()
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(values, cmap=blues)
    middle = (values.min() + values.max()) / 2
    for (i, j), value in pd.DataFrame(values).stack().items():
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                color="white" if value > middle else INK)
    last = len(grid) - 1.5          # a gap before the row and column of the true nuisances
    ax.axhline(last, color="white", linewidth=3)
    ax.axvline(last, color="white", linewidth=3)
    ax.set_xticks(range(len(grid)), grid.columns)
    ax.set_yticks(range(len(grid)), grid.index)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="Propensity optimization rounds", ylabel="Outcome optimization rounds")
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("ATE RMSE")
    bar.outline.set_visible(False)
    files = _save(fig, path)
    plt.close(fig)
    return files


def simulation_panels(scores: pd.DataFrame, path: Path) -> list[Path]:
    """Figure 5: error by target size, with one panel per dimension.

    ``scores`` has the columns ``method``, ``p``, ``n_target``, ``rmse`` and ``se``.
    """
    plt = _pyplot()
    dimensions = sorted(scores["p"].unique())
    fig, axes = plt.subplots(1, len(dimensions), figsize=(2.7 * len(dimensions), 2.9),
                             sharey=True, squeeze=False)
    for ax, p in zip(axes[0], dimensions, strict=True):
        panel = scores[scores["p"] == p]
        for method in [ORACLE, *COLORS]:
            line = panel[panel["method"] == method].sort_values("n_target")
            if line.empty:
                continue
            style = (dict(color=MUTED, linestyle="--", linewidth=1.4) if method == ORACLE else
                     dict(color=COLORS[method], marker=MARKERS[method], markersize=4,
                          markeredgecolor="white", markeredgewidth=0.5, linewidth=1.8))
            ax.plot(line["n_target"], line["rmse"], label=method, **style)
            ax.fill_between(line["n_target"], (line["rmse"] - 1.96 * line["se"]).clip(lower=1e-4),
                            line["rmse"] + 1.96 * line["se"], color=style["color"], alpha=0.12,
                            linewidth=0)
        ax.set(xscale="log", yscale="log", xlabel="Target sample size", title=f"p = {p:,}")
        ax.set_xticks([500, 1000, 2000, 5000], ["500", "1,000", "2,000", "5,000"])
        ax.minorticks_off()
        ax.grid(True)
    axes[0][0].set_ylabel("ATE RMSE")
    handles = {label: h for ax in axes[0]
               for h, label in zip(*ax.get_legend_handles_labels(), strict=True)}
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    files = _save(fig, path)
    plt.close(fig)
    return files

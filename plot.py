"""Charts for the regime detection pipeline.

All three helpers write a PNG to disk and close the figure, so they can be
called from a script with no display attached.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# One colour per regime name.
REGIME_COLORS = {
    "calm": "#8ecae6",
    "trending": "#90be6d",
    "volatile": "#f4a261",
}
DEFAULT_COLOR = "#adb5bd"


def _color(label: str) -> str:
    return REGIME_COLORS.get(label, DEFAULT_COLOR)


def _runs(labels: Sequence[str], index: pd.Index) -> Iterator[Tuple[object, object, str]]:
    """Yield (start, end, label) for each run of equal labels."""
    labels = list(labels)
    if not labels:
        return
    start = 0
    for position in range(1, len(labels)):
        if labels[position] != labels[start]:
            yield index[start], index[position], labels[start]
            start = position
    yield index[start], index[len(labels) - 1], labels[start]


def plot_price_regimes(
    prices: pd.Series,
    labels: Sequence[str],
    path: str,
    title: str = "Price history shaded by detected regime",
) -> str:
    """Price line with the background coloured by the decoded regime."""
    if len(prices) != len(labels):
        raise ValueError("prices and labels must have the same length")

    figure, axes = plt.subplots(figsize=(12, 5.5))
    axes.plot(prices.index, prices.to_numpy(dtype=float), color="#1d1d1d", linewidth=0.9)

    for start, end, label in _runs(labels, prices.index):
        axes.axvspan(start, end, color=_color(label), alpha=0.35, linewidth=0)

    present = [label for label in ("calm", "trending", "volatile") if label in set(labels)]
    present += sorted({label for label in labels} - set(present))
    handles = [Patch(facecolor=_color(label), alpha=0.45, label=label) for label in present]
    axes.legend(handles=handles, loc="upper left", frameon=False)

    axes.set_title(title)
    axes.set_xlabel("Date")
    axes.set_ylabel("Price")
    axes.grid(alpha=0.25)
    figure.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return str(path)


def plot_transition_matrix(matrix: pd.DataFrame, path: str) -> str:
    """Heatmap of the learned transition probabilities."""
    figure, axes = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        square=True,
        cbar_kws={"label": "probability"},
        ax=axes,
    )
    axes.set_title("Transition matrix: P(tomorrow's regime | today's regime)")
    axes.set_xlabel("To regime")
    axes.set_ylabel("From regime")
    figure.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return str(path)


def plot_strategy_comparison(curves: pd.DataFrame, path: str) -> str:
    """Equity curves for buy-and-hold and the regime-aware strategy."""
    figure, axes = plt.subplots(figsize=(11, 5))
    styles = {
        "buy_and_hold": ("#1d1d1d", "-", "Buy and hold"),
        "regime_aware": ("#e76f51", "-", "Regime aware"),
    }
    for column in curves.columns:
        color, linestyle, label = styles.get(column, ("#457b9d", "--", column))
        axes.plot(curves.index, curves[column], color=color, linestyle=linestyle, linewidth=1.3, label=label)

    axes.set_title("Strategy comparison on the decoded regimes (both start at 1.0)")
    axes.set_xlabel("Date")
    axes.set_ylabel("Growth of 1.0")
    axes.grid(alpha=0.25)
    axes.legend(frameon=False)
    figure.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return str(path)

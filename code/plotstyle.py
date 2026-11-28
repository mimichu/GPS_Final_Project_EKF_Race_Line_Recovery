"""Shared figure style: muted palette, offset drop-shadow bars, monospace labels."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PAL = {"G": "#9a9a9a", "K": "#e0907c", "K+RTS": "#8a6fb0", "A": "#7aa0c8", "A+RTS": "#4f7aa8",
       "B": "#8ea58a", "C": "#e7bf5c"}   # Figure-3-like: steel blue, coral (K), plum (K+RTS), sage, mustard
LAB = {"G": "GNSS interpolation", "K": "GNSS-only KF", "K+RTS": "GNSS-only KF + RTS smoother",
       "A": "A: GNSS/INS EKF", "A+RTS": "A: GNSS/INS EKF + RTS smoother",
       "B": "B: bicycle EKF", "C": "C: bicycle EKF + RTS smoother", "T": "RTK truth"}
EDGE = "#1f1f1f"
SHADOW = "#2a2a2a"


def setup():
    plt.rcParams.update({
        "font.family": "monospace", "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
        "legend.fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444",
        "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "ytick.direction": "out", "xtick.direction": "out"})


def shadow_bar(ax, x, h, w, color, label=None, yerr=None, dx=None, dy=None, zorder=3):
    """Bar with a solid dark rectangle offset to the lower right (drop shadow)."""
    x = np.atleast_1d(x); h = np.atleast_1d(h)
    if dx is None:
        dx = 0.12 * w
    if dy is None:
        ylim = ax.get_ylim(); dy = -0.012 * (ylim[1] - ylim[0])
    for xi, hi in zip(x, h):
        ax.add_patch(Rectangle((xi - w / 2 + dx, dy), w, hi, facecolor=SHADOW, edgecolor="none", zorder=zorder - 1))
    bars = ax.bar(x, h, w, color=color, edgecolor=EDGE, linewidth=1.3, label=label, zorder=zorder)
    if yerr is not None:
        ax.errorbar(x, h, yerr=yerr, fmt="none", ecolor=EDGE, elinewidth=1.3, capsize=4, capthick=1.3, zorder=zorder + 1)
    return bars


def legend_patches(keys):
    from matplotlib.patches import Patch
    return [Patch(facecolor=PAL[k], edgecolor=EDGE, label=LAB[k]) for k in keys]

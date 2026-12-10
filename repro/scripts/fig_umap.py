"""Fig.3: 4x2 UMAP grid — clean-room adapter results.

Usage (from the package root):
    python scripts/fig_umap.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIG_DIR as OUT_DIR, load_run  # noqa: E402
CACHE_PATH = DATA / "umap_coords.npz"

LAST_GEN = 1000

CONDITIONS = [
    {"label": "Base",    "key": "cond001", "color": "#808080"},
    {"label": "KNN-Pr",  "key": "cond015", "color": "#1F78B4"},
    {"label": "KNN-Sv",  "key": "cond018", "color": "#6BAED6"},
    {"label": "OutEx",   "key": "cond027", "color": "#D55E00"},
    {"label": "Sim",     "key": "cond006", "color": "#009E73"},
    {"label": "MO-Acc",  "key": "cond002", "color": "#6A4C93"},
    {"label": "MO-Sim",  "key": "cond024", "color": "#B59AD6"},
]

BG_COLOR = "#D0D0D0"
BG_ALPHA = 0.04
ALL_GEN_ALPHA = 0.08
FINAL_GEN_ALPHA = 0.9


def main():
    if not CACHE_PATH.exists():
        print(f"Cache not found: {CACHE_PATH}")
        print("Run fig3_build_cache.py first (via PBS).")
        return

    print("Loading cache...")
    cache = np.load(CACHE_PATH)
    bg_xy = np.concatenate([cache["bg_pretrain_xy"], cache["bg_supervised_xy"]], axis=0)
    print(f"  Background: {bg_xy.shape[0]:,} points")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes_flat = axes.flatten()

    xlim = [bg_xy[:, 0].min() - 1, bg_xy[:, 0].max() + 1]
    ylim = [bg_xy[:, 1].min() - 1, bg_xy[:, 1].max() + 1]

    for i, cond in enumerate(CONDITIONS):
        ax = axes_flat[i]
        key = cond["key"]
        color = cond["color"]

        xy = cache[f"{key}_xy"]
        gen = cache[f"{key}_gen"]
        final_mask = gen == LAST_GEN

        print(f"  {cond['label']}: {xy.shape[0]:,} total, {final_mask.sum():,} final gen")

        ax.scatter(bg_xy[:, 0], bg_xy[:, 1], marker="o",
                   c=BG_COLOR, s=0.3, alpha=BG_ALPHA, linewidths=0, rasterized=True)

        ax.scatter(xy[~final_mask, 0], xy[~final_mask, 1], marker="o",
                   c=color, s=0.5, alpha=ALL_GEN_ALPHA, linewidths=0, rasterized=True)

        ax.scatter(xy[final_mask, 0], xy[final_mask, 1], marker="o",
                   c=color, s=12, alpha=FINAL_GEN_ALPHA, linewidths=0.3,
                   edgecolors="white", rasterized=True, zorder=5)

        ax.set_title(cond["label"], fontsize=20, fontweight="bold", color=color, pad=10)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    ax_legend = axes_flat[7]
    ax_legend.set_xlim(0, 1)
    ax_legend.set_ylim(0, 1)
    ax_legend.set_xticks([])
    ax_legend.set_yticks([])
    for spine in ax_legend.spines.values():
        spine.set_visible(False)

    example_color = "#5A7DA6"
    legend_handles = [
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor=BG_COLOR,
                      markersize=5, alpha=0.6, label="Training data", linestyle="None"),
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor=example_color,
                      markersize=5, alpha=0.3, label="All generations", linestyle="None"),
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor=example_color,
                      markersize=7, alpha=1.0, label="Final generation", linestyle="None"),
    ]
    ax_legend.legend(handles=legend_handles, loc="center", fontsize=18,
                     frameon=False, handletextpad=0.8, borderpad=1.5)

    ax_legend.text(0.5, 0.15, "UMAP-1 →", ha="center", va="center",
                   fontsize=18, color="#666666", transform=ax_legend.transAxes)
    ax_legend.text(0.08, 0.5, "UMAP-2 →", ha="center", va="center",
                   fontsize=18, color="#666666", rotation=90, transform=ax_legend.transAxes)

    plt.tight_layout(pad=1.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / "fig3_umap.svg"
    png_path = OUT_DIR / "fig3_umap.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", dpi=150)
    fig.savefig(png_path, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()

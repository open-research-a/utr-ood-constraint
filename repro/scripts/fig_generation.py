"""Fig.5: 3x7 generation progression grid — clean-room adapter results.

Usage (from the package root):
    python scripts/fig_generation.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIG_DIR as OUT_DIR, load_run  # noqa: E402

CONDITIONS = [
    {"label": "Base",    "key": "base_seed42",                                          "color": "#808080", "bg_color": "#C7CBD1", "group": 0},
    {"label": "KNN-Pr",  "key": "knnpr-p95_seed42",                "color": "#1F78B4", "bg_color": "#C7CBD1", "group": 1},
    {"label": "KNN-Sv",  "key": "knnsv-p95_seed42",              "color": "#6BAED6", "bg_color": "#C7CBD1", "group": 1},
    {"label": "OutEx",   "key": "outex-p95_seed42",                   "color": "#D55E00", "bg_color": "#C7CBD1", "group": 2},
    {"label": "Sim",     "key": "sim-0.80_seed42",                              "color": "#009E73", "bg_color": "#C7CBD1", "group": 3},
    {"label": "MO-Acc",  "key": "moacc_seed42",                            "color": "#6A4C93", "bg_color": "#C7CBD1", "group": 4},
    {"label": "MO-Sim",  "key": "mosim-0.80_seed42",                           "color": "#B59AD6", "bg_color": "#C7CBD1", "group": 4},
]

METRICS = [
    {"col": "obj_translation",                              "label": "Predicted\nMRL"},
    {"col": "knn_distance__encoder_pretrain",                "label": "Pretrain\nKNN distance"},
    {"col": "knn_distance__utrinsight_supervised_train",     "label": "Supervised\nKNN distance"},
]

OOD_THRESHOLD_PRETRAIN_P95 = 0.027540527097880817
OOD_THRESHOLD_SUPERVISED_P95 = 0.028576508164405812
MRL_P95 = 8.28


def load_gen_stats(cond: dict) -> dict[str, pd.DataFrame]:
    df = load_run(cond["key"])
    stats = {}
    for m in METRICS:
        g = df.groupby("generation")[m["col"]]
        stats[m["col"]] = pd.DataFrame({
            "median": g.median(),
            "q25": g.quantile(0.25),
            "q75": g.quantile(0.75),
        })
    return stats


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
    })

    print("Loading data...")
    all_stats = {}
    for cond in CONDITIONS:
        all_stats[cond["label"]] = load_gen_stats(cond)
        print(f"  {cond['label']}: loaded")

    n_rows = len(METRICS)
    col_layout = [1, 0.15, 1, 1, 0.15, 1, 0.15, 1, 0.15, 1, 1]
    data_col_indices = [0, 2, 3, 5, 7, 9, 10]

    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(n_rows, len(col_layout), width_ratios=col_layout,
                           hspace=0.4, wspace=0.05)

    axes = []
    for row in range(n_rows):
        row_axes = []
        first_ax = None
        for gi in data_col_indices:
            if first_ax is None:
                ax = fig.add_subplot(gs[row, gi])
                first_ax = ax
            else:
                ax = fig.add_subplot(gs[row, gi], sharey=first_ax)
            row_axes.append(ax)
        axes.append(row_axes)

    base_stats = all_stats["Base"]

    for row_idx, metric in enumerate(METRICS):
        col_name = metric["col"]
        for col_idx, cond in enumerate(CONDITIONS):
            ax = axes[row_idx][col_idx]
            cond_stats = all_stats[cond["label"]][col_name]
            gens = cond_stats.index.values

            if col_idx > 0:
                bs = base_stats[col_name]
                ax.fill_between(bs.index, bs["q25"], bs["q75"],
                                color="#C7CBD1", alpha=0.15, linewidth=0)
                ax.plot(bs.index, bs["median"], color="#C7CBD1", linewidth=1)

            color = cond["color"]
            ax.fill_between(gens, cond_stats["q25"], cond_stats["q75"],
                            color=color, alpha=0.2, linewidth=0)
            ax.plot(gens, cond_stats["median"], color=color, linewidth=1.5)

            if row_idx == 0:
                ax.axhline(MRL_P95, color="#6b7280", linewidth=0.8,
                           linestyle="--", alpha=0.5, zorder=1)
            elif row_idx == 1:
                ax.axhline(OOD_THRESHOLD_PRETRAIN_P95, color="#6b7280",
                           linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)
            elif row_idx == 2:
                ax.axhline(OOD_THRESHOLD_SUPERVISED_P95, color="#6b7280",
                           linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)

            ax.tick_params(labelsize=14)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if col_idx > 0:
                ax.spines["left"].set_visible(False)
                ax.tick_params(left=False, labelleft=False)

            ax.set_xticks([0, 250, 500, 750, 1000])
            if row_idx < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xticklabels(["0", "", "500", "", "1000"], fontsize=14)

            if row_idx == 0:
                ax.set_title(cond["label"], fontsize=18, fontweight="bold",
                             color=cond["color"], pad=10)

        axes[row_idx][0].set_ylabel(metric["label"], fontsize=18)

    mid_col = len(CONDITIONS) // 2
    axes[-1][mid_col].set_xlabel("Generation", fontsize=18)

    group_labels = {
        0: ("Baseline", [0]),
        1: ("OOD-\nconstrained", [1, 2]),
        2: ("Extrapolation-\nconstrained", [3]),
        3: ("Similarity-\nconstrained", [4]),
        4: ("Multi-\nobjective", [5, 6]),
    }

    for group_id, (glabel, col_indices) in group_labels.items():
        left_ax = axes[0][col_indices[0]]
        right_ax = axes[0][col_indices[-1]]
        left_bbox = left_ax.get_position()
        right_bbox = right_ax.get_position()
        center_x = (left_bbox.x0 + right_bbox.x1) / 2
        top_y = left_bbox.y1 + 0.05
        fig.text(center_x, top_y, glabel, ha="center", va="bottom",
                 fontsize=16, fontstyle="italic", color="#4b5563")

    for row_idx in range(n_rows):
        ax = axes[row_idx][-1]
        xlim = ax.get_xlim()
        if row_idx == 0:
            ax.annotate("p95", xy=(xlim[1], MRL_P95),
                        xytext=(3, 0), textcoords="offset points",
                        fontsize=14, color="#6b7280", va="center")
        elif row_idx == 1:
            ax.annotate("p95", xy=(xlim[1], OOD_THRESHOLD_PRETRAIN_P95),
                        xytext=(3, 0), textcoords="offset points",
                        fontsize=14, color="#6b7280", va="center")
        elif row_idx == 2:
            ax.annotate("p95", xy=(xlim[1], OOD_THRESHOLD_SUPERVISED_P95),
                        xytext=(3, 0), textcoords="offset points",
                        fontsize=14, color="#6b7280", va="center")

    svg_path = OUT_DIR / "fig5_generation.svg"
    png_path = OUT_DIR / "fig5_generation.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", dpi=150)
    fig.savefig(png_path, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()

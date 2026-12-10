"""Fig.2: 3x7 violin plot grid — clean-room adapter results.

Usage (from the package root):
    python scripts/fig_violins.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIG_DIR as OUT_DIR, load_run  # noqa: E402

CONDITIONS = [
    {"label": "Base",    "key": "base_seed42",                                          "color": "#808080", "group": 0},
    {"label": "KNN-Pr",  "key": "knnpr-p95_seed42",                "color": "#1F78B4", "group": 1},
    {"label": "KNN-Sv",  "key": "knnsv-p95_seed42",              "color": "#6BAED6", "group": 1},
    {"label": "OutEx",   "key": "outex-p95_seed42",                   "color": "#D55E00", "group": 2},
    {"label": "Sim",     "key": "sim-0.80_seed42",                              "color": "#009E73", "group": 3},
    {"label": "MO-Acc",  "key": "moacc_seed42",                            "color": "#6A4C93", "group": 4},
    {"label": "MO-Sim",  "key": "mosim-0.80_seed42",                           "color": "#B59AD6", "group": 4},
]

METRICS = [
    {"col": "obj_translation",                              "label": "Predicted\nMRL"},
    {"col": "knn_distance__encoder_pretrain",                "label": "Pretrain\nKNN distance"},
    {"col": "knn_distance__utrinsight_supervised_train",     "label": "Supervised\nKNN distance"},
]

OOD_THRESHOLD_PRETRAIN_P95 = 0.027540527097880817
OOD_THRESHOLD_SUPERVISED_P95 = 0.028576508164405812
MRL_MEDIAN = 6.42
MRL_P95 = 8.28

LAST_GEN = 1000


def load_last_gen(cond: dict) -> pd.DataFrame:
    return load_run(cond["key"], last_gen_only=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    data = {}
    for cond in CONDITIONS:
        df = load_last_gen(cond)
        data[cond["label"]] = df
        print(f"  {cond['label']}: {len(df)} sequences")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
    })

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

    for row_idx, metric in enumerate(METRICS):
        col_name = metric["col"]
        for col_idx, cond in enumerate(CONDITIONS):
            ax = axes[row_idx][col_idx]
            values = data[cond["label"]][col_name].dropna().values

            color = cond["color"]

            data_range = values.max() - values.min()
            # A near-degenerate distribution is drawn as a band spanning its own
            # min-max.  The band used to be a fixed +-0.001 around the mean,
            # which is fine against a predicted-MRL axis spanning ~2 but
            # overstates the spread by an order of magnitude on a KNN-distance
            # axis spanning ~0.008, as the retrained evaluator's does.  The pad
            # is only used when the values are exactly constant.
            if data_range < 1e-3:
                pad = max(data_range / 2, abs(values.mean()) * 1e-4)
                mid = values.mean()
                ax.axhspan(mid - pad, mid + pad, xmin=0.3, xmax=0.7,
                           color=color, alpha=0.6)
            else:
                try:
                    kde = gaussian_kde(values, bw_method="scott")
                    y_grid = np.linspace(values.min() - data_range * 0.1,
                                         values.max() + data_range * 0.1, 200)
                    density = kde(y_grid)
                    density = density / density.max() * 0.4
                    ax.fill_betweenx(y_grid, -density, density,
                                     color=color, alpha=0.6, edgecolor=color, linewidth=0.5)
                except np.linalg.LinAlgError:
                    ax.axhspan(values.min(), values.max(), xmin=0.3, xmax=0.7,
                               color=color, alpha=0.6)

            q1, median, q3 = np.percentile(values, [25, 50, 75])
            ax.vlines(0, q1, q3, color=color, linewidth=4, zorder=3)
            ax.scatter([0], [median], color="white", s=20, zorder=4, edgecolors=color, linewidth=1)

            if row_idx == 0:
                ax.axhline(MRL_P95, color="#6b7280", linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)
            elif row_idx == 1:
                ax.axhline(OOD_THRESHOLD_PRETRAIN_P95, color="#6b7280", linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)
            elif row_idx == 2:
                ax.axhline(OOD_THRESHOLD_SUPERVISED_P95, color="#6b7280", linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)

            ax.set_xticks([])
            ax.tick_params(labelsize=14)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if col_idx > 0:
                ax.spines["left"].set_visible(False)
                ax.tick_params(left=False, labelleft=False)

            if row_idx == 0:
                ax.set_title(cond["label"], fontsize=18, fontweight="bold", color=color, pad=10)

        axes[row_idx][0].set_ylabel(metric["label"], fontsize=18)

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

    svg_path = OUT_DIR / "fig2_violins.svg"
    png_path = OUT_DIR / "fig2_violins.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", dpi=150)
    fig.savefig(png_path, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()

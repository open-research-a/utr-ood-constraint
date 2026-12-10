"""Fig.4(b): Similarity distribution — clean-room adapter results.

Usage (from the package root):
    python scripts/fig_sim_distribution.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIG_DIR as OUT_DIR, load_run  # noqa: E402

CONDITIONS = [
    {
        "label": "Sim",
        "key": "sim-0.80_seed42",
        "color": "#009E73",
    },
    {
        "label": "MO-Sim",
        "key": "mosim-0.80_seed42",
        "color": "#B59AD6",
    },
]

SIM_OBJ_INDEX = 1
LAST_GEN = 1000
CONSTRAINT_THRESHOLD = 0.80


def load_similarity(cond: dict) -> np.ndarray:
    return load_run(cond["key"], last_gen_only=True)["similarity"].values


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
    })

    print("Loading data...")
    data = {}
    for cond in CONDITIONS:
        sim = load_similarity(cond)
        data[cond["label"]] = sim
        print(f"  {cond['label']}: n={len(sim)}, "
              f"min={sim.min():.4f}, max={sim.max():.4f}, mean={sim.mean():.4f}")

    x_lo, x_hi = 0.52, 1.02
    x_grid = np.linspace(x_lo, x_hi, 500)

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))

    for cond in CONDITIONS:
        sim = data[cond["label"]]
        color = cond["color"]

        kde = gaussian_kde(sim)
        kde_vals = kde(x_grid)
        kde_norm = kde_vals / kde_vals.max()
        ax.fill_between(x_grid, kde_norm, alpha=0.3, color=color)
        ax.plot(x_grid, kde_norm, color=color, linewidth=1.8,
                label=f"{cond['label']} (n={len(sim)})")

    ax.axvline(CONSTRAINT_THRESHOLD, color="#6b7280", linestyle="--",
               linewidth=1, zorder=1)
    ax.text(CONSTRAINT_THRESHOLD - 0.008, 1.06,
            "Threshold", fontsize=12, color="#6b7280",
            va="top", ha="right")

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Similarity to reference", fontsize=16)
    ax.set_ylabel("Density", fontsize=16)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=14, framealpha=0.8, edgecolor="none",
              loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    svg_path = OUT_DIR / "fig4b_sim_distribution.svg"
    png_path = OUT_DIR / "fig4b_sim_distribution.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", dpi=150)
    fig.savefig(png_path, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()

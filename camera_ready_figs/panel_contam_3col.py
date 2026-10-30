"""
Rare-state detection panel (paper Figure 3): AUROC (top) and AUPRC (bottom)
against contamination fraction f, for the three established-response pairs.

Reads per-pair results.json files written by trainset_contamination_benchmark.py
($PROJECT_ROOT/figures/trainset_contamination/<pair>/results.json) and writes
panel_contam_3col.png and .pdf to --out-dir. Drawn at 5.5 in wide, the NeurIPS
\\linewidth, so text prints at its set size (nothing below 6 pt).

Usage:
    PROJECT_ROOT=<root> python panel_contam_3col.py --out-dir <dir>
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


COLORS = {
    "jepa":         "#1B6CA8",
    "pca_knn":      "#D4645C",
    "pca_mahal":    "#E09850",
    "iforest":      "#9B5D8C",
    "scvi_iforest": "#B07A8A",
    "scvi_recon":   "#7A6E8A",
    "scvi_mahal":   "#CC9E76",
    "scvi_knn":     "#5B7F95",
}

METHOD_NAMES = {
    "jepa":         "LeCellModel",
    "pca_knn":      "PCA k-NN",
    "pca_mahal":    "PCA Mahal.",
    "iforest":      "PCA IForest",
    "scvi_iforest": "scVI IForest",
    "scvi_recon":   "scVI Recon",
    "scvi_mahal":   "scVI Mahal.",
    "scvi_knn":     "scVI k-NN",
}

# Baselines first (background), LeCellModel last (foreground).
DRAW_ORDER = [
    "scvi_recon", "scvi_knn", "scvi_mahal", "scvi_iforest",
    "iforest", "pca_mahal", "pca_knn", "jepa",
]

METHOD_STYLES = {
    "jepa":         {"marker": "o", "ls": "-",  "lw": 1.8, "ms": 4.2, "zorder": 10, "alpha": 1.0},
    "pca_knn":      {"marker": "s", "ls": "--", "lw": 0.8, "ms": 2.9, "zorder": 5,  "alpha": 0.8},
    "pca_mahal":    {"marker": "D", "ls": "--", "lw": 0.8, "ms": 2.9, "zorder": 5,  "alpha": 0.8},
    "iforest":      {"marker": "^", "ls": "--", "lw": 0.8, "ms": 2.9, "zorder": 5,  "alpha": 0.8},
    "scvi_iforest": {"marker": "<", "ls": ":",  "lw": 0.8, "ms": 2.9, "zorder": 5,  "alpha": 0.8},
    "scvi_recon":   {"marker": ">", "ls": ":",  "lw": 0.8, "ms": 2.9, "zorder": 5,  "alpha": 0.8},
    "scvi_mahal":   {"marker": "*", "ls": ":",  "lw": 0.8, "ms": 3.9, "zorder": 5,  "alpha": 0.8},
    "scvi_knn":     {"marker": "X", "ls": ":",  "lw": 0.8, "ms": 2.9, "zorder": 5,  "alpha": 0.8},
}

# (results folder, title, subtitle), in the published column order.
COLUMNS = [
    ("il4_cd14",  "IL-4 × CD14 Mono",  "M2-like polarization"),
    ("il10_cd16", "IL-10 × CD16 Mono", "CD16-linked STAT3 shift"),
    ("il10_cd14", "IL-10 × CD14 Mono", "anti-inflammatory STAT3"),
]

ROWS = [("auroc", "AUROC", (0.45, 1.02)), ("auprc", "AUPRC", (0.0, 0.5))]


def _apply_style():
    plt.rcParams.update({
        "font.family":           "sans-serif",
        "font.sans-serif":       ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":             7,
        "axes.labelsize":        7.5,
        "xtick.labelsize":       6.5,
        "ytick.labelsize":       6.5,
        "legend.fontsize":       6.5,
        "legend.title_fontsize": 6.5,
        "axes.linewidth":        0.6,
        "xtick.major.width":     0.6,
        "ytick.major.width":     0.6,
        "xtick.major.size":      2.5,
        "ytick.major.size":      2.5,
        "ps.fonttype":           42,
        "pdf.fonttype":          42,
    })


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_results(base_dir, folder):
    with open(os.path.join(base_dir, folder, "results.json")) as f:
        results = json.load(f)["results"]
    return [results[k] for k in sorted(results, key=float)]


def _handle(name):
    st = METHOD_STYLES[name]
    return Line2D([], [], color=COLORS[name], marker=st["marker"], ls=st["ls"],
                  lw=st["lw"], markersize=st["ms"], alpha=st["alpha"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    _apply_style()
    base_dir = os.path.join(os.environ["PROJECT_ROOT"], "figures", "trainset_contamination")
    os.makedirs(args.out_dir, exist_ok=True)

    fig, axes = plt.subplots(len(ROWS), len(COLUMNS), figsize=(5.5, 3.9), sharex=True)

    for c, (folder, title, subtitle) in enumerate(COLUMNS):
        rows = load_results(base_dir, folder)
        f = np.array([r.get("requested_frac", r["contamination_frac"]) for r in rows])
        x = f * 100

        for r, (metric, ylabel, ylim) in enumerate(ROWS):
            ax = axes[r, c]
            if metric == "auroc":
                ax.axhline(0.5, color="#BBBBBB", lw=0.5, zorder=0)
            else:
                # Random ranking has expected AUPRC equal to the positive fraction f.
                ax.plot(x, f, color="#222222", ls="--", lw=1.0, zorder=6)
                ax.fill_between(x, 0, f, color="#DDDDDD", alpha=0.5, zorder=0)
                # Label at the bottom of the shaded area, clear of every curve.
                ax.text(x[-1] - 0.3, 0.012, "Random (= f)", ha="right", va="bottom",
                        fontsize=6, style="italic", color="#333333", zorder=7)

            for name in DRAW_ORDER:
                vals = [row.get(f"{metric}_{name}", np.nan) for row in rows]
                if all(np.isnan(v) for v in vals):
                    continue
                st = METHOD_STYLES[name]
                ax.plot(x, vals, marker=st["marker"], linestyle=st["ls"], color=COLORS[name],
                        lw=st["lw"], markersize=st["ms"], zorder=st["zorder"], alpha=st["alpha"])

            ax.set_ylim(*ylim)
            ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{v:.0f}" for v in x])
            ax.grid(axis="y", alpha=0.15, linewidth=0.3)
            _despine(ax)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == len(ROWS) - 1:
                ax.set_xlabel(r"Contamination $f$ (%)")

        axes[0, c].set_title(f"{title}\n", fontsize=8, fontweight="bold", pad=1)
        axes[0, c].text(0.5, 1.02, subtitle, transform=axes[0, c].transAxes, ha="center",
                        va="bottom", fontsize=6.5, style="italic", color="#444444")

    # Legend in three aligned groups: ours + random, PCA-embedding scores, scVI-embedding scores.
    groups = [
        (" ", [(_handle("jepa"), METHOD_NAMES["jepa"]),
               (Line2D([], [], color="#222222", ls="--", lw=1.0), "Random (= f)")], 1, 0.15),
        ("PCA embedding", [(_handle(n), METHOD_NAMES[n].replace("PCA ", ""))
                           for n in ("pca_knn", "pca_mahal", "iforest")], 2, 0.48),
        ("scVI embedding", [(_handle(n), METHOD_NAMES[n].replace("scVI ", ""))
                            for n in ("scvi_knn", "scvi_mahal", "scvi_iforest", "scvi_recon")], 2, 0.84),
    ]
    for title, items, ncol, xc in groups:
        hs, ls = zip(*items)
        fig.legend(hs, ls, title=title, loc="upper center", bbox_to_anchor=(xc, 0.125), ncol=ncol,
                   frameon=False, handlelength=2.0, columnspacing=0.9, handletextpad=0.4,
                   borderaxespad=0.0)

    fig.tight_layout(rect=[0, 0.13, 1, 1], h_pad=1.6, w_pad=1.4)
    for ext in ("png", "pdf"):
        out = os.path.join(args.out_dir, f"panel_contam_3col.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()

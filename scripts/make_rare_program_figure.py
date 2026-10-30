#!/usr/bin/env python3
"""Rare-Program-Discovery main-text figure v3.

Layout: 2 rows (MDM, CD4 T) × 4 columns, white background, no excess spacing.
  (A) UMAP coloured by JEPA score      [RdYlBu: low=red, high=blue]
  (B) Disease enrichment density        [KNN-smoothed z-score, contourf]
  (C) Gene influence bar chart          [dark red bars, value labels]
  (D) Mini gene-expression UMAPs        [2 stacked per row]

Run from repo root:
    python scripts/make_rare_program_figure_v3.py
"""
import argparse
import sys
from pathlib import Path

import anndata
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde, zscore
from sklearn.neighbors import NearestNeighbors

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 9,
    "svg.fonttype": "none",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))
from paper_plots import finalize_umap_panel  # noqa: E402

COHORTS = [
    dict(
        label="Monocyte-derived\nmacrophages",
        adata=FIGS / "hlca_monocyte_normal_ipf" / "adata_with_embeddings_clean.h5ad",
        cell_type="Monocyte-derived Mph",
        gradient_csv=FIGS / "hlca_monocyte_normal_ipf" / "gradient_attribution"
                     / "cluster_0" / "ranked_ixg.csv",
        genes=[("ENSG00000100985", "MMP9"),      # top mini-UMAP
               ("ENSG00000197046", "SIGLEC15")], # bottom mini-UMAP
    ),
    dict(
        label="CD4 T cells",
        adata=FIGS / "hlca_lymphoid_normal_ipf" / "adata_with_embeddings_clean.h5ad",
        cell_type="CD4 T cells",
        gradient_csv=FIGS / "hlca_lymphoid_normal_ipf"
                     / "cd4_gradient_attribution" / "cluster_0" / "ranked_ixg.csv",
        genes=[("ENSG00000049768", "FOXP3"),      # top mini-UMAP
               ("ENSG00000204936", "CD177")],     # bottom mini-UMAP
    ),
]

SCORE_COL = "jepa_score"
CELL_TYPE_COL = "cell_type"
DISEASE_COL = "disease"
TOP_K = 10
BAR_COLOR = "#7B1C1C"

CMAP_SCORE = "RdYlBu"   # vmin (low score) → red, vmax (high score) → blue

CMAP_DISEASE_FILL = LinearSegmentedColormap.from_list("disease_fill", [
    (0.15, 0.35, 0.65, 0.90),
    (0.94, 0.95, 0.96, 1.00),
    (0.85, 0.15, 0.20, 0.90),
], N=256)

CMAP_DISEASE_LINES = LinearSegmentedColormap.from_list("disease_lines", [
    (0.05, 0.15, 0.40, 0.90),
    (0.90, 0.90, 0.90, 0.00),
    (0.50, 0.05, 0.05, 0.90),
], N=256)

CMAP_EXPR = LinearSegmentedColormap.from_list(
    "expr", ["#F7F7F7", "#D4817F", "#7B1C1C"], N=256
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _inset_cb(ax, sc_or_sm, ticks, labels,
              loc="upper right", w="4%", h="35%", bx=(0.0, 0.0)):
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _ia
    cbax = _ia(ax, width=w, height=h, loc=loc,
               bbox_to_anchor=(bx[0], bx[1], 1, 1),
               bbox_transform=ax.transAxes, borderpad=0.3)
    cb = plt.colorbar(sc_or_sm, cax=cbax, ticks=ticks)
    cbax.yaxis.set_ticks_position("right")
    cb.ax.set_yticklabels(labels, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(size=0, pad=3)


def _smooth_knn(scores, embs, k=15, n_iter=1):
    """KNN-average smoothing of per-cell scores on the embedding."""
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_n = embs / np.where(norms > 0, norms, 1.0)
    _, idx = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(embs_n).kneighbors(embs_n)
    idx = idx[:, 1:]
    s = scores.astype(np.float64).copy()
    for _ in range(n_iter):
        s = (s + s[idx].mean(axis=1)) / 2
    return s.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Panel drawers
# ─────────────────────────────────────────────────────────────────────────────

def draw_jepa(ax, adata):
    """Returns scatter object; shared colorbar added after loop."""
    umap = adata.obsm["X_umap"]
    s_raw = adata.obs[SCORE_COL].to_numpy()
    embs = adata.obsm.get("X_scjepa_proj", umap)
    s = _smooth_knn(s_raw, embs, k=15)
    vmin, vmax = np.percentile(s, [1, 99])
    sc = ax.scatter(umap[:, 0], umap[:, 1], c=s, s=1.5, alpha=0.9,
                    cmap=CMAP_SCORE, vmin=vmin, vmax=vmax,
                    rasterized=True, edgecolors="none")
    return sc


def draw_gene_mini(ax, adata, ensg, symbol):
    """Minimal gene-expression UMAP: no colorbar, clean axes, returns scatter for shared cb."""
    umap = adata.obsm["X_umap"]
    X = adata[:, ensg].X
    expr = X.toarray().flatten() if hasattr(X, "toarray") else np.asarray(X).flatten()

    nonzero_vals = expr[expr > 0]
    vmax = float(np.percentile(nonzero_vals, 95)) if len(nonzero_vals) else 1.0

    zero = expr == 0
    ax.scatter(umap[zero, 0], umap[zero, 1], s=0.5, alpha=0.35,
               c="#D8D8D8", rasterized=True, linewidths=0)

    nonzero = ~zero
    order = np.argsort(expr[nonzero])
    idx = np.where(nonzero)[0][order]
    sc = ax.scatter(umap[idx, 0], umap[idx, 1],
                    c=expr[idx], s=0.5, alpha=0.75,
                    cmap=CMAP_EXPR, vmin=0, vmax=vmax,
                    rasterized=True, linewidths=0, edgecolors="none")

    ax.axis("off")
    ax.text(0.5, 0.95, f"$\\it{{{symbol}}}$", fontsize=10, fontweight="semibold",
            ha="center", va="top", transform=ax.transAxes)
    return sc


def compute_disease_enrichment(adata, grid=150):
    """KNN-smoothed disease enrichment on a 2-D grid. Computed once per cell type."""
    umap = adata.obsm["X_umap"]
    embs = adata.obsm.get("X_scjepa_proj", umap)
    categories = adata.obs[DISEASE_COL].astype(str).str.lower()

    is_disease = (categories != "normal").astype(np.float32).to_numpy()
    p_disease = _smooth_knn(is_disease, embs, k=30, n_iter=2)
    enrichment_z = zscore(p_disease)

    xmin, xmax = umap[:, 0].min(), umap[:, 0].max()
    ymin, ymax = umap[:, 1].min(), umap[:, 1].max()
    dx, dy = (xmax - xmin) * 0.05, (ymax - ymin) * 0.05
    grid_x, grid_y = np.mgrid[(xmin - dx):(xmax + dx):complex(grid),
                               (ymin - dy):(ymax + dy):complex(grid)]

    grid_z_raw = griddata(umap, enrichment_z, (grid_x, grid_y), method="linear")
    grid_z = gaussian_filter(np.nan_to_num(grid_z_raw, nan=0.0), sigma=4.0)

    density = gaussian_kde(umap.T)(np.vstack([grid_x.ravel(), grid_y.ravel()]))
    grid_density = density.reshape(grid_x.shape)
    thresh = grid_density.max() * 0.015
    grid_z_masked = np.ma.masked_where(grid_density < thresh, grid_z)

    return grid_x, grid_y, grid_z_masked, thresh, grid_density


def draw_disease_enrichment(ax, grid_x, grid_y, grid_z_masked, thresh, grid_density):
    """Shared colorbar added after loop; no per-panel colorbar."""
    levels = np.linspace(-2.5, 2.5, 14)
    ax.contour(grid_x, grid_y, grid_density, levels=[thresh],
               colors="#d0d4d8", linewidths=0.8, zorder=1)
    ax.contourf(grid_x, grid_y, grid_z_masked, levels=levels,
                cmap=CMAP_DISEASE_FILL, zorder=2, extend="both")
    ax.contour(grid_x, grid_y, grid_z_masked, levels=levels,
               cmap=CMAP_DISEASE_LINES, linewidths=0.5, zorder=3)


def draw_bar(ax, grad_df):
    col = "abs_inputxgrad" if "abs_inputxgrad" in grad_df.columns else "inputxgrad_mean"
    df = grad_df.copy()
    df["val"] = df[col].abs() if col == "inputxgrad_mean" else df[col]
    df = df.sort_values("val", ascending=False).head(TOP_K).iloc[::-1]

    y = np.arange(len(df))
    vals = df["val"].values
    vmax = vals.max()

    # Gradient bar color: darkest for highest influence
    dark = np.array([0.47, 0.09, 0.09])
    light = np.array([0.65, 0.30, 0.30])
    fracs = vals / vmax
    colors = [tuple(light + f * (dark - light)) for f in fracs]

    ax.barh(y, vals, color=colors, height=0.65, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels([f"$\\it{{{s}}}$" for s in df["symbol"].values], fontsize=10)
    for i, v in enumerate(vals):
        ax.text(v + vmax * 0.015, i, f"{v:.1f}",
                va="center", ha="left", fontsize=9, color="#222222")

    ax.set_xlim(0, vmax * 1.1)
    ax.xaxis.set_visible(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="y", length=0)


def _umap_arrows(ax):
    """Single L-shaped axis indicator, anchored at the bottom-left corner of the axes (outside data)."""
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    xs, ys = xmax - xmin, ymax - ymin
    alen = min(xs, ys) * 0.18
    # Place origin in the bottom-left corner of the axis bounding box — always outside the data cloud
    ox = xmin + xs * 0.03
    oy = ymin + ys * 0.03
    kw = dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=7)
    ax.annotate("", xy=(ox + alen, oy), xytext=(ox, oy),
                arrowprops=kw, annotation_clip=False)
    ax.annotate("", xy=(ox, oy + alen), xytext=(ox, oy),
                arrowprops=kw, annotation_clip=False)
    ax.text(ox + alen * 0.5, oy - ys * 0.03, "UMAP 1",
            ha="center", va="top", fontsize=9)
    ax.text(ox - xs * 0.03, oy + alen * 0.5, "UMAP 2",
            ha="right", va="center", fontsize=9, rotation=90)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(FIGS / "paper" / "rare_program_figure_v3.png"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    fig = plt.figure(figsize=(22, 6.0 * len(COHORTS)), facecolor="white", dpi=args.dpi)

    # 3 outer columns: JEPA | Disease | (Bar + Mini-UMAPs, tightly grouped via nested GridSpec)
    outer = gridspec.GridSpec(
        len(COHORTS), 3,
        figure=fig,
        width_ratios=[2.2, 1.8, 2.6],
        hspace=0.28,
        wspace=0.20,
        left=0.08, right=0.97,
        top=0.92, bottom=0.05,
    )

    score_axes, disease_axes, all_gene_axes = [], [], []

    for row, cfg in enumerate(COHORTS):
        print(f"[{cfg['label'].replace(chr(10), ' ')}] loading ...")
        a = anndata.read_h5ad(cfg["adata"])
        a = a[a.obs[CELL_TYPE_COL].astype(str) == cfg["cell_type"]].copy()
        grad = pd.read_csv(cfg["gradient_csv"])

        umap = a.obsm["X_umap"]
        half = max(np.ptp(umap[:, 0]), np.ptp(umap[:, 1])) / 2 * 1.08
        cx_u = (umap[:, 0].min() + umap[:, 0].max()) / 2
        cy_u = (umap[:, 1].min() + umap[:, 1].max()) / 2
        xlim = (cx_u - half, cx_u + half)
        ylim = (cy_u - half, cy_u + half)

        ax_score   = fig.add_subplot(outer[row, 0])
        ax_disease = fig.add_subplot(outer[row, 1])
        score_axes.append(ax_score)
        disease_axes.append(ax_disease)

        # Right panel: bar + mini-UMAPs in a nested 2-column GridSpec (no gap between them)
        n_genes = len(cfg["genes"])
        right_gs = gridspec.GridSpecFromSubplotSpec(
            1, 2,
            subplot_spec=outer[row, 2],
            width_ratios=[2.0, 1.5],
            wspace=0.00,
        )
        ax_bar = fig.add_subplot(right_gs[0, 0])
        mini_gs = gridspec.GridSpecFromSubplotSpec(
            n_genes + 1, 1,
            subplot_spec=right_gs[0, 1],
            hspace=0.04,
            height_ratios=[0.1] + [1] * n_genes,
        )
        gene_axes = [fig.add_subplot(mini_gs[i + 1]) for i in range(n_genes)]
        all_gene_axes.extend(gene_axes)

        print(f"  computing disease enrichment ...")
        grid_x, grid_y, grid_z_m, thresh, grid_dens = compute_disease_enrichment(a)

        draw_jepa(ax_score, a)
        draw_disease_enrichment(ax_disease, grid_x, grid_y, grid_z_m, thresh, grid_dens)
        draw_bar(ax_bar, grad)

        for ax_g, (ensg, symbol) in zip(gene_axes, cfg["genes"]):
            draw_gene_mini(ax_g, a, ensg, symbol)
            ax_g.set_xlim(xlim)
            ax_g.set_ylim(ylim)
            ax_g.set_aspect("equal", adjustable="box")

        for ax in [ax_score, ax_disease]:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            finalize_umap_panel(ax, labels=False, aspect_equal=False)
            ax.set_facecolor("white")

        # row label + n= combined into a single rotated text block
        ax_score.text(
            -0.10, 0.5, f"{cfg['label']}\n$n$={a.n_obs:,}",
            transform=ax_score.transAxes,
            ha="right", va="center",
            fontsize=14, fontweight="semibold",
            color="#222222", rotation=90, linespacing=1.4, multialignment="center",
        )

        if row == 0:
            # ── Panel letters ──
            for ax, letter in [(ax_score, "A"), (ax_disease, "B"), (ax_bar, "C")]:
                ax.text(-0.15, 1.06, letter,
                        transform=ax.transAxes,
                        fontsize=16, fontweight="bold",
                        va="bottom", ha="left")

            # ── Column A title + inset colorbar ──
            ax_score.set_title("JEPA score", fontweight="semibold", fontsize=19)
            ax_bar.set_title(
                r"Gene Influence ($|x\odot\nabla_x S|$, cluster-mean)",
                fontsize=19, fontweight="semibold", pad=6, loc="left",
            )
            sm_score = plt.cm.ScalarMappable(
                cmap=CMAP_SCORE, norm=mcolors.Normalize(vmin=0, vmax=1))
            sm_score.set_array([])
            _inset_cb(ax_score, sm_score, [0, 1], ["Low", "High"],
                      loc="lower right", w="4%", h="30%", bx=(0.0, 0.0))

            # ── Column B title + inset colorbar ──
            ax_disease.set_title("Disease enrichment (z-score)",
                                 fontsize=19, fontweight="semibold", pad=5)
            sm_dis = plt.cm.ScalarMappable(
                cmap=CMAP_DISEASE_FILL, norm=mcolors.Normalize(vmin=-2.5, vmax=2.5))
            sm_dis.set_array([])
            _inset_cb(ax_disease, sm_dis, [-2, 0, 2], ["< −2", "0", "> 2"],
                      loc="lower right", w="4%", h="30%", bx=(0.0, 0.0))

    # ── Single UMAP axis indicator — drawn once on the bottom-left JEPA panel ──
    _umap_arrows(score_axes[-1])

    # ── Shared expression colorbar below bottom gene mini-UMAPs ──────────────
    sm_expr = plt.cm.ScalarMappable(cmap=CMAP_EXPR,
                                    norm=mcolors.Normalize(vmin=0, vmax=1))
    sm_expr.set_array([])
    cb_expr = fig.colorbar(sm_expr, ax=all_gene_axes[-2:], location="bottom",
                           shrink=0.65, pad=0.05, aspect=16, ticks=[0, 1])
    cb_expr.ax.set_xticklabels(["0", "High"], fontsize=8)
    cb_expr.set_label("Expression", fontsize=9, labelpad=2)
    cb_expr.outline.set_visible(False)
    cb_expr.ax.tick_params(size=0)


    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"[done] wrote {out}")

    out_pdf = out.with_suffix(".pdf")
    fig.savefig(out_pdf, format="pdf", dpi=args.dpi, facecolor="white")
    print(f"[done] wrote {out_pdf}")


if __name__ == "__main__":
    main()

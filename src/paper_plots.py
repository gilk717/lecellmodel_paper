"""
Paper-ready figures for LeCellModel.

Each function takes a dict (or path to a JSON) and writes a publication-quality
figure to disk. Keep plots minimal and consistent — one style across the paper.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


# ──────────────────────────────────────────────────────────────────────────
# Style
# ──────────────────────────────────────────────────────────────────────────

_DEFAULT_PALETTE = [
    "#5EC5CA",  # cyan       (scVI)
    "#E07B3F",  # orange     (Harmony)
    "#8A4A4A",  # maroon     (Seurat)
    "#C53EA7",  # magenta    (BBKNN)
    "#D4B545",  # mustard    (Scanorama)
    "#3E7DCF",  # blue       (INSCT)
    "#8FC78C",  # light green(LIGER)
    "#8A5A2B",  # brown      (iMAP)
    "#6F4DA8",  # purple     (scDML)
    "#2E7D32",  # dark green (highlight / our method)
]

_HIGHLIGHT_COLOR = "#2E7D32"    # deep green reserved for our method

_BAR_LABEL_FONTSIZE = 9
_AXIS_FONTSIZE = 11
_YLABEL_FONTSIZE = 12


def _apply_paper_style(ax: plt.Axes) -> None:
    """Clean journal style: no top/right spines, no grid, rotated x-ticks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.yaxis.grid(False)
    ax.xaxis.grid(False)
    ax.tick_params(axis="x", labelrotation=45, labelsize=_AXIS_FONTSIZE, length=4)
    ax.tick_params(axis="y", labelsize=_AXIS_FONTSIZE, length=4)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")


def _assign_colors(
    methods: list[str],
    highlight: str | None,
    palette: list[str] | None = None,
    colors: Mapping[str, str] | None = None,
) -> list[str]:
    """Pick one color per method.

    Order of precedence:
    1. Explicit ``colors`` dict (exact method name → color).
    2. ``highlight`` matched method → ``_HIGHLIGHT_COLOR``.
    3. Fall back to cycling through ``palette``.
    """
    pal = palette or _DEFAULT_PALETTE
    out = []
    cycle_idx = 0
    for m in methods:
        if colors and m in colors:
            out.append(colors[m])
        elif highlight is not None and m == highlight:
            out.append(_HIGHLIGHT_COLOR)
        else:
            out.append(pal[cycle_idx % len(pal)])
            cycle_idx += 1
    return out


# ──────────────────────────────────────────────────────────────────────────
# scIB composite bar plot
# ──────────────────────────────────────────────────────────────────────────

_SCIB_AGGREGATES = ("Bio conservation", "Batch correction", "Total")
_SCIB_YLABELS = {
    "Bio conservation": "Composite bio-conservation score",
    "Batch correction": "Composite batch-correction score",
    "Total": "Combined composite score",
}


def plot_scib_bars(
    results: Mapping[str, Mapping[str, float]] | str | Path,
    out_path: str | Path,
    highlight: str | None = "LeCellModel",
    method_order: list[str] | None = None,
    colors: Mapping[str, str] | None = None,
    palette: list[str] | None = None,
    figsize: tuple[float, float] = (13.0, 4.0),
) -> Path:
    """
    Bar plot of composite scIB scores across methods.

    Produces three side-by-side panels: Bio conservation, Batch correction, Total.
    Each method gets its own distinct color; the y-axis label carries the
    panel's meaning (no titles above panels).

    Parameters
    ----------
    results
        Either a dict ``{method: {metric: value}}`` or a path to a JSON file.
        Each inner dict must contain the keys ``"Bio conservation"``,
        ``"Batch correction"``, ``"Total"``.
    out_path
        Where to save the figure (``.pdf`` for papers, ``.png`` for previews).
    highlight
        Method name whose bar uses the reserved deep-green highlight color.
        Set to ``None`` to disable.
    method_order
        Explicit method ordering along the x-axis. Defaults to dict order.
    colors
        Optional exact method → color mapping, overrides palette/highlight.
    palette
        List of hex colors cycled through for non-highlighted methods.
    figsize
        Figure size in inches.
    """
    if isinstance(results, (str, Path)):
        with open(results) as f:
            results = json.load(f)

    methods = list(method_order) if method_order is not None else list(results.keys())
    missing = [m for m in methods if m not in results]
    if missing:
        raise KeyError(f"Methods not found in results: {missing}")

    for m in methods:
        for key in _SCIB_AGGREGATES:
            if key not in results[m]:
                raise KeyError(f"Metric '{key}' missing for method '{m}'")

    bar_colors = _assign_colors(methods, highlight, palette=palette, colors=colors)

    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=False)
    for ax, agg_key in zip(axes, _SCIB_AGGREGATES):
        values = [float(results[m][agg_key]) for m in methods]
        bars = ax.bar(methods, values, color=bar_colors, width=0.5, linewidth=0)

        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=_BAR_LABEL_FONTSIZE,
            )

        ymax = max(1.0, max(values) + 0.1)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(
            _SCIB_YLABELS[agg_key],
            fontsize=_YLABEL_FONTSIZE,
            fontweight="bold",
            labelpad=8,
        )
        _apply_paper_style(ax)

    fig.tight_layout(pad=1.5, w_pad=3.0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# UMAP panels — thin wrapper around scanpy
# ══════════════════════════════════════════════════════════════════════════


def ensure_umap(
    adata,
    embedding_key: str = "X_scjepa_proj",
    n_neighbors: int = 15,
    min_dist: float = 0.3,
    force: bool = False,
) -> None:
    """Compute ``adata.obsm["X_umap"]`` from an embedding if missing.

    Defaults match the rest of this repo (``min_dist=0.3, n_neighbors=15``),
    which also matches the UMAPs pre-computed in the ``_clean.h5ad`` files.

    Uses ``rapids_singlecell`` (GPU) when available, else scanpy.
    """
    import scanpy as sc

    if "X_umap" in adata.obsm and not force:
        return

    if embedding_key not in adata.obsm:
        raise KeyError(
            f"'{embedding_key}' not in adata.obsm; cannot compute UMAP."
        )

    try:
        import rapids_singlecell as rsc  # type: ignore
        rsc.pp.neighbors(adata, use_rep=embedding_key, n_neighbors=n_neighbors)
        rsc.tl.umap(adata, min_dist=min_dist)
    except Exception:
        sc.pp.neighbors(adata, use_rep=embedding_key, n_neighbors=n_neighbors)
        sc.tl.umap(adata, min_dist=min_dist)


def plot_umap_panels(
    adata,
    color: Sequence[str],
    out_path: str | Path,
    *,
    embedding_key: str | None = None,
    legend_loc: str = "right margin",
    size: float | None = None,
    alpha: float | None = None,
    ncols: int | None = None,
    **kwargs,
) -> Path:
    """
    Paper-ready UMAP panels via ``sc.pl.umap``.

    Parameters
    ----------
    adata
        AnnData. ``X_umap`` will be computed if missing and ``embedding_key``
        is provided.
    color
        List of ``adata.obs`` columns to color by, one per panel.
    out_path
        Output figure path.
    embedding_key
        If set, compute ``X_umap`` from ``adata.obsm[embedding_key]`` when
        not already present.
    legend_loc
        ``"right margin"`` (default) or ``"on data"``.
    size
        Dot size. ``None`` = scanpy default (``120000 / n_cells``).
    alpha
        Dot transparency. ``None`` = scanpy default (``1.0``).
    ncols
        Panels per row.
    **kwargs
        Forwarded to ``sc.pl.umap``.
    """
    import scanpy as sc

    if embedding_key is not None:
        ensure_umap(adata, embedding_key=embedding_key)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if ncols is not None:
        kwargs["ncols"] = ncols
    if alpha is not None:
        kwargs["alpha"] = alpha

    axes = sc.pl.umap(
        adata,
        color=list(color),
        legend_loc=legend_loc,
        size=size,
        frameon=False,
        show=False,
        return_fig=False,
        **kwargs,
    )

    fig = axes[0].figure if isinstance(axes, (list, tuple)) else axes.figure
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# Gene concentration × JEPA score
# ══════════════════════════════════════════════════════════════════════════

# Category palette (distinct from method palette above)
_CAT_COLORS = {
    "rare":     "#C0392B",   # deep red
    "abundant": "#2980B9",   # steel blue
    "subtype":  "#27AE60",   # medium green
}
_CAT_LABELS = {
    "rare": "Rare type",
    "abundant": "Abundant type",
    "subtype": "Subtype",
}


def _collect_gene_concentration_data(
    adata,
    model,
    rare_types: list[str],
    abundant_types: list[str],
    subtype_pairs: list[tuple[str, str]],
    n_cells: int,
    batch_size: int,
    seed: int,
    device: str,
) -> "pd.DataFrame":
    """
    Compute per-cell JEPA score and best-2-gene cosine similarity for every
    requested cell type. Returns a tidy DataFrame with columns
    [cell_type, category, jepa, cos2].
    """
    import scipy.sparse as sp
    import torch
    import torch.nn.functional as F
    from torch.func import vmap, jacrev
    import pandas as pd

    rng = np.random.default_rng(seed)

    m = model.module if hasattr(model, "module") else model
    m.to(device)
    m.eval()

    # Assemble category → [cell_types] map (flatten subtype pairs)
    cats: dict[str, list[str]] = {
        "rare":     list(rare_types),
        "abundant": list(abundant_types),
        "subtype":  [t for pair in subtype_pairs for t in pair],
    }

    # ── inner helpers ────────────────────────────────────────────────────

    def _full_proj(X_t: "torch.Tensor") -> "torch.Tensor":
        with torch.no_grad():
            _, p = m(X_t)
        return p

    def _jepa_scores(X_t: "torch.Tensor") -> np.ndarray:
        def _fn(x):
            _, p = m(x.unsqueeze(0))
            return p.squeeze(0)
        parts = []
        for i in range(0, len(X_t), batch_size):
            b = X_t[i: i + batch_size].clone().requires_grad_(True)
            J = vmap(jacrev(_fn))(b)
            with torch.inference_mode():
                sv = torch.linalg.svdvals(J).clamp(min=1e-7)
                parts.append(sv.log().sum(1).cpu())
        return torch.cat(parts).numpy()

    def _best2_cos(X_t: "torch.Tensor") -> np.ndarray:
        """Per-cell best-2-gene cosine similarity to full projection."""
        N, G = X_t.shape
        p_full = _full_proj(X_t)

        best1_cos = torch.full((N,), -1.0, device=device)
        best1_gi  = torch.zeros(N, dtype=torch.long, device=device)
        idx_all   = torch.arange(N, device=device)

        for g in range(G):
            X_s = torch.zeros_like(X_t)
            X_s[:, g] = X_t[:, g]
            cos = F.cosine_similarity(_full_proj(X_s), p_full, dim=1)
            mask = cos > best1_cos
            best1_cos[mask] = cos[mask]
            best1_gi[mask]  = g

        # Second gene: add to best-first-gene input
        X_b1 = torch.zeros_like(X_t)
        X_b1[idx_all, best1_gi] = X_t[idx_all, best1_gi]
        best2_cos = best1_cos.clone()

        for g in range(G):
            X_two = X_b1.clone()
            X_two[:, g] = X_t[:, g]
            cos = F.cosine_similarity(_full_proj(X_two), p_full, dim=1)
            mask = cos > best2_cos
            best2_cos[mask] = cos[mask]

        return best2_cos.cpu().numpy()

    # ── iterate over cell types ──────────────────────────────────────────

    rows = []
    for cat, types in cats.items():
        for ct in types:
            idx = np.where(adata.obs["cell_type"].values == ct)[0]
            if len(idx) == 0:
                raise ValueError(f"Cell type '{ct}' not found in adata.obs['cell_type']")
            sampled = rng.choice(idx, min(n_cells, len(idx)), replace=False)

            X = adata.X[sampled]
            if sp.issparse(X):
                X = X.toarray()
            X_t = torch.tensor(X, dtype=torch.float32, device=device)

            scores = _jepa_scores(X_t)
            cos2   = _best2_cos(X_t)

            for s, c in zip(scores.tolist(), cos2.tolist()):
                rows.append({"cell_type": ct, "category": cat, "jepa": s, "cos2": c})

    return pd.DataFrame(rows)


def plot_gene_concentration_jepa(
    adata,
    model,
    out_path: str | Path,
    *,
    rare_types: list[str],
    abundant_types: list[str],
    subtype_pairs: list[tuple[str, str]],
    n_cells_per_group: int = 500,
    seed: int = 42,
    batch_size: int = 64,
    device: str | None = None,
) -> Path:
    """
    Two-panel figure: gene concentration vs JEPA score.

    Panel A  — Horizontal box + strip chart of per-cell best-2-gene cosine
               similarity (cos₂), one row per cell type, ordered by median
               cos₂ (descending). Rows are colour-coded by category:
               rare (deep red), abundant (steel blue), subtype (green).
               Rare types cluster at the top (high cos₂ = gene-concentrated),
               abundant types at the bottom.

    Panel B  — Scatter of JEPA score S(x) vs cos₂, one point per cell,
               colour-coded by category with per-category OLS regression
               lines. Overall Spearman ρ and per-category ρ are annotated.

    Parameters
    ----------
    adata
        AnnData with raw counts in ``adata.X`` and ``adata.obs['cell_type']``.
    model
        Trained ``JEPA`` model (``eval()`` will be called internally).
    out_path
        Output path. A ``.pdf`` copy is also saved alongside a ``.png``.
    rare_types
        Cell types considered rare. E.g. ``["Mast cell", "Adipocyte"]``.
    abundant_types
        Cell types considered abundant. E.g. ``["Fibroblast", "Endothelial cell"]``.
    subtype_pairs
        Pairs of cell types that are subtypes of the same major type.
        E.g. ``[("Atrial Cardiomyocyte", "Ventricular Cardiomyocyte")]``.
    n_cells_per_group
        Number of cells sampled per cell type (default 500).
    seed
        Random seed for reproducibility.
    batch_size
        Batch size for Jacobian computation.
    device
        Torch device. Defaults to ``"cuda"`` if available, else ``"cpu"``.
    """
    from scipy.stats import spearmanr

    dev = device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")

    df = _collect_gene_concentration_data(
        adata, model,
        rare_types=rare_types,
        abundant_types=abundant_types,
        subtype_pairs=subtype_pairs,
        n_cells=n_cells_per_group,
        batch_size=batch_size,
        seed=seed,
        device=dev,
    )

    # Order for panel A: descending median cos₂
    type_order = (
        df.groupby("cell_type")["cos2"]
        .median()
        .sort_values(ascending=True)   # ascending → top of horizontal axis = highest
        .index.tolist()
    )
    cat_of = df.drop_duplicates("cell_type").set_index("cell_type")["category"].to_dict()

    rng = np.random.default_rng(seed + 1)

    # ── Figure setup ─────────────────────────────────────────────────────────

    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    n_types = len(type_order)
    fig_h = max(5.0, 0.45 * n_types + 1.2)  # height scales with number of types

    with plt.rc_context({
        "font.family":       "sans-serif",
        "font.size":         9,
        "axes.linewidth":    1.1,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.major.size":  4,
        "ytick.major.size":  4,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
    }):
        fig = plt.figure(figsize=(14, fig_h), constrained_layout=False)
        gs = gridspec.GridSpec(
            1, 2,
            figure=fig,
            width_ratios=[1.7, 1.3],
            left=0.22, right=0.97,
            bottom=0.12, top=0.94,
            wspace=0.45,
        )
        ax_A = fig.add_subplot(gs[0])
        ax_B = fig.add_subplot(gs[1])

        # ── Panel A: horizontal box + strip ──────────────────────────────────

        ax_A.xaxis.grid(True, color="0.88", linewidth=0.6, zorder=0)
        ax_A.set_axisbelow(True)

        for i, ct in enumerate(type_order):
            sub  = df[df["cell_type"] == ct]["cos2"].values
            cat  = cat_of[ct]
            col  = _CAT_COLORS[cat]

            q1, med, q3 = np.percentile(sub, [25, 50, 75])
            iqr  = q3 - q1
            wlo  = sub[sub >= q1 - 1.5 * iqr].min()
            whi  = sub[sub <= q3 + 1.5 * iqr].max()

            # Whiskers
            ax_A.plot([wlo, q1], [i, i], color=col, lw=1.0, zorder=2)
            ax_A.plot([q3, whi], [i, i], color=col, lw=1.0, zorder=2)
            ax_A.plot([wlo, wlo], [i - 0.12, i + 0.12], color=col, lw=1.0, zorder=2)
            ax_A.plot([whi, whi], [i - 0.12, i + 0.12], color=col, lw=1.0, zorder=2)

            # IQR box
            ax_A.barh(i, q3 - q1, left=q1, height=0.48,
                      color=col, alpha=0.70, linewidth=0, zorder=3)

            # Median line (white, inside box)
            ax_A.plot([med, med], [i - 0.24, i + 0.24],
                      color="white", lw=2.0, zorder=4, solid_capstyle="butt")

            # Strip (jittered)
            jitter  = rng.uniform(-0.20, 0.20, len(sub))
            ax_A.scatter(sub, i + jitter,
                         color=col, alpha=0.18, s=2.5, linewidths=0, zorder=1)

        ax_A.set_yticks(range(n_types))
        ax_A.set_yticklabels(type_order, fontsize=8.5)
        ax_A.set_ylim(-0.6, n_types - 0.4)
        ax_A.set_xlabel("Best 2-gene cosine similarity  $\\cos_2(x)$", fontsize=9.5)
        ax_A.spines["top"].set_visible(False)
        ax_A.spines["right"].set_visible(False)
        ax_A.spines["left"].set_visible(False)
        ax_A.tick_params(axis="y", length=0)

        # Category legend
        legend_handles = [
            Line2D([0], [0], marker="s", color="none",
                   markerfacecolor=_CAT_COLORS[c], markersize=8,
                   label=_CAT_LABELS[c])
            for c in ["rare", "abundant", "subtype"]
        ]
        ax_A.legend(handles=legend_handles, frameon=False, fontsize=8.5,
                    loc="lower right", handletextpad=0.4)

        ax_A.text(-0.20, 1.03, "A", transform=ax_A.transAxes,
                  fontsize=13, fontweight="bold", va="top")

        # ── Panel B: JEPA score vs cos₂ scatter ──────────────────────────────

        # Per-category: scatter + OLS line (no legend inside axes)
        cat_r = {}
        for cat, col in _CAT_COLORS.items():
            sub = df[df["category"] == cat]
            if sub.empty:
                continue
            x, y = sub["jepa"].values, sub["cos2"].values
            ax_B.scatter(x, y, color=col, alpha=0.35, s=8, linewidths=0, zorder=2)

            xr = np.linspace(x.min(), x.max(), 200)
            ax_B.plot(xr, np.polyval(np.polyfit(x, y, 1), xr),
                      color=col, lw=2.0, zorder=3)

            r_cat, _ = spearmanr(x, y)
            cat_r[cat] = r_cat

        # Stat annotation — clean box, lower-right
        r_all, p_all = spearmanr(df["jepa"], df["cos2"])
        pstr = "p < 0.001" if p_all < 0.001 else f"p = {p_all:.3f}"
        stat_rows = (
            f"Spearman ρ  ({pstr})\n"
            f"  Overall         {r_all:+.2f}\n"
            + "\n".join(
                f"  {_CAT_LABELS[c]:<15s} {cat_r[c]:+.2f}"
                for c in ["rare", "abundant", "subtype"]
                if c in cat_r
            )
        )
        ax_B.text(0.97, 0.04, stat_rows,
                  transform=ax_B.transAxes, fontsize=8.5,
                  va="bottom", ha="right", family="monospace",
                  bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="0.75", lw=0.9))

        # Category legend — placed above Panel B, horizontal, outside axes
        legend_handles = [
            Line2D([0], [0], marker="o", color="none",
                   markerfacecolor=_CAT_COLORS[c], markersize=8,
                   label=_CAT_LABELS[c])
            for c in ["rare", "abundant", "subtype"]
        ]
        ax_B.legend(handles=legend_handles, frameon=False, fontsize=9,
                    loc="upper center", bbox_to_anchor=(0.5, 1.13),
                    ncol=3, handletextpad=0.3, columnspacing=0.8)

        ax_B.set_xlabel("JEPA score  $S(x)$", fontsize=10)
        ax_B.set_ylabel("Best 2-gene cosine similarity  $\\cos_2(x)$", fontsize=10)
        ax_B.spines["top"].set_visible(False)
        ax_B.spines["right"].set_visible(False)
        ax_B.spines["left"].set_linewidth(1.1)
        ax_B.spines["bottom"].set_linewidth(1.1)
        ax_B.text(-0.18, 1.03, "B", transform=ax_B.transAxes,
                  fontsize=13, fontweight="bold", va="top")

        # ── Save ─────────────────────────────────────────────────────────────

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

        # PDF copy alongside PNG
        pdf_path = out_path.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight")

        plt.close(fig)

    return out_path


# ══════════════════════════════════════════════════════════════════════════
# Single-method UMAP panel (cell type + batch)
# ══════════════════════════════════════════════════════════════════════════


def plot_umap_single(
    adata,
    out_path: str | Path,
    *,
    cell_type_col: str = "cell_type",
    batch_col: str = "batch",
    title: str = "",
    umap_key: str = "X_umap",
    figsize: tuple[float, float] = (14, 5),
    dot_size: float | None = None,
    legend_fontsize: int = 11,
    batch_legend: bool = False,
    dpi: int = 300,
) -> Path:
    """
    Two-panel UMAP via scanpy defaults.

    Left  — cell type, legend right margin, one column, large font.
    Right — batch, no legend by default; set batch_legend=True to show it.
    """
    import scanpy as sc

    if umap_key != "X_umap":
        adata = adata.copy()
        adata.obsm["X_umap"] = adata.obsm[umap_key]

    size = dot_size or (120_000 / adata.n_obs)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    sc.pl.umap(adata, color=cell_type_col, ax=axes[0], show=False,
               frameon=False, legend_loc="right margin",
               legend_fontsize=legend_fontsize, size=size)

    sc.pl.umap(adata, color=batch_col, ax=axes[1], show=False,
               frameon=False,
               legend_loc="right margin" if batch_legend else "none",
               legend_fontsize=legend_fontsize, size=size)

    for ax, label, header in zip(axes, ["a", "b"], ["cell type", "batch"]):
        ax.set_title(header, fontsize=14, fontweight="bold", pad=14)
        ax.text(-0.02, 1.08, label, transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="top", ha="left")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# Marker gene UMAP panels
# ══════════════════════════════════════════════════════════════════════════

_EXPR_CMAP = ["#f7f7f7", "#FFA500", "#CC0000"]  # white → orange → red


def draw_disease_panel(
    ax,
    adata,
    *,
    disease_col: str = "disease",
    palette: Mapping[str, str] | None = None,
    point_size: float = 0.6,
    alpha: float = 0.25,
    umap_key: str = "X_umap",
) -> None:
    """Disease categorical UMAP panel. Matches plot_umap_markers styling."""
    default_palette = {"normal": "#BDBDBD", "pulmonary fibrosis": "#C0392B"}
    palette = {**default_palette, **(palette or {})}
    pal_cycle = ["#BDBDBD", "#C0392B", "#2980B9", "#27AE60", "#8E44AD", "#E67E22"]

    umap = adata.obsm[umap_key]
    categories = adata.obs[disease_col].astype(str)
    for j, cat in enumerate(sorted(categories.unique())):
        mask = (categories == cat).to_numpy()
        color = palette.get(cat, pal_cycle[j % len(pal_cycle)])
        ax.scatter(umap[mask, 0], umap[mask, 1], s=point_size * 0.7, alpha=alpha,
                   c=color, label=cat.capitalize(), rasterized=True, linewidths=0)
    leg = ax.legend(markerscale=10, fontsize=10, frameon=False,
                    loc="best", handletextpad=0.4)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    ax.set_title(disease_col.replace("_", " ").capitalize(), fontweight="semibold")


def draw_gene_panel(
    ax,
    adata,
    gene: str,
    *,
    point_size: float = 0.6,
    expr_alpha: float = 0.75,
    bg_alpha: float = 0.10,
    vmax_pct: float = 95.0,
    cmap: Sequence[str] | None = None,
    obs_cmap: str = "viridis",
    obs_vmin_pct: float = 2.0,
    obs_vmax_pct: float = 98.0,
    obs_no_clip: bool = False,
    umap_key: str = "X_umap",
    colorbar_inside: bool = False,
) -> None:
    """Single gene/obs UMAP panel. Matches plot_umap_markers styling.

    If `gene` is in `adata.obs`, treat as a continuous obs and use `obs_cmap`;
    otherwise treat as an expression panel with the white→orange→red ramp.

    colorbar_inside: place colorbar as an inset within the axes rather than
        stealing space from the right — use for panels adjacent to narrow columns.
    """
    from matplotlib.colors import LinearSegmentedColormap
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _inset_axes

    def _add_colorbar(sc, ticks, labels):
        if colorbar_inside:
            cbax = _inset_axes(ax, width="4%", height="35%", loc="lower left",
                               bbox_to_anchor=(0.04, 0.04, 1, 1),
                               bbox_transform=ax.transAxes, borderpad=0)
            cb = plt.colorbar(sc, cax=cbax, ticks=ticks)
            cbax.yaxis.set_ticks_position("right")
        else:
            cb = plt.colorbar(sc, ax=ax, shrink=0.72, pad=0.02, ticks=ticks)
        cb.ax.set_yticklabels(labels, fontsize=6.5)
        cb.outline.set_visible(False)
        return cb

    umap = adata.obsm[umap_key]
    is_obs = gene in adata.obs.columns

    if is_obs:
        expr = adata.obs[gene].values.astype(float)
        if obs_no_clip:
            vmin, vmax = float(expr.min()), float(expr.max())
        else:
            vmin = float(np.percentile(expr, obs_vmin_pct))
            vmax = float(np.percentile(expr, obs_vmax_pct))
        order = np.argsort(expr)
        sc = ax.scatter(umap[order, 0], umap[order, 1],
                        c=expr[order], s=point_size, alpha=expr_alpha,
                        cmap=obs_cmap, vmin=vmin, vmax=vmax,
                        rasterized=True, linewidths=0)
        mid = (vmin + vmax) / 2
        _add_colorbar(sc, [vmin, mid, vmax],
                      [f"{vmin:.1f}", f"{mid:.1f}", f"{vmax:.1f}"])
        ax.set_title(gene.replace("_", " "), fontweight="semibold")
    else:
        expr_cmap = LinearSegmentedColormap.from_list("expr", cmap or _EXPR_CMAP)
        X = adata[:, gene].X
        expr = X.toarray().flatten() if hasattr(X, "toarray") else np.asarray(X).flatten()
        nonzero_vals = expr[expr > 0]
        vmax = float(np.percentile(nonzero_vals, vmax_pct)) if len(nonzero_vals) else 1.0

        zero = expr == 0
        ax.scatter(umap[zero, 0], umap[zero, 1], s=point_size * 0.5, alpha=bg_alpha,
                   c="#EBEBEB", rasterized=True, linewidths=0)
        nonzero = ~zero
        order = np.argsort(expr[nonzero])
        idx = np.where(nonzero)[0][order]
        sc = ax.scatter(umap[idx, 0], umap[idx, 1],
                        c=expr[idx], s=point_size, alpha=expr_alpha,
                        cmap=expr_cmap, vmin=0, vmax=vmax,
                        rasterized=True, linewidths=0)
        _add_colorbar(sc, [0, vmax * 0.5, vmax],
                      ["0", f"{vmax*0.5:.1f}", f"{vmax:.1f}"])
        ax.set_title(f"$\\it{{{gene}}}$", fontweight="semibold")


def finalize_umap_panel(ax, *, labels: bool = True, aspect_equal: bool = False) -> None:
    """Strip spines/ticks, match plot_umap_markers styling.

    Args:
        labels: include "UMAP 1" / "UMAP 2" axis labels.
        aspect_equal: force equal-aspect data limits (keeps UMAP shape consistent
            across panels when the axes rectangle varies, e.g. due to colorbars).
    """
    if labels:
        ax.set_xlabel("UMAP 1", labelpad=2)
        ax.set_ylabel("UMAP 2", labelpad=2)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")
    if aspect_equal:
        ax.set_aspect("equal", adjustable="datalim")


def plot_umap_markers(
    adata,
    genes: Sequence[str],
    out_path: str | Path,
    *,
    disease_col: str = "disease",
    disease_palette: Mapping[str, str] | None = None,
    title: str = "",
    ncols: int = 4,
    figsize: tuple[float, float] | None = None,
    point_size: float = 0.6,
    bg_alpha: float = 0.10,
    expr_alpha: float = 0.75,
    vmax_pct: float = 95.0,
    cmap: Sequence[str] | None = None,
    umap_key: str = "X_umap",
) -> Path:
    """
    Publication-quality UMAP marker panel.

    Produces one panel per gene (white→orange→red expression gradient) plus a
    leading disease/condition panel. Zero-expressing cells are shown as a light
    grey background; expressing cells are sorted low→high so bright spots are
    never occluded.

    Parameters
    ----------
    adata
        AnnData. Must have ``adata.obsm[umap_key]`` pre-computed.
    genes
        Gene names (must match ``adata.var_names``).
    out_path
        Output path (.png or .pdf).
    disease_col
        ``adata.obs`` column used for the first categorical panel.
    disease_palette
        ``{category: hex_color}`` for the disease panel.
        Defaults to grey (normal) / deep-red (pulmonary fibrosis).
    title
        Figure suptitle.
    ncols
        Panels per row (disease panel counts as one).
    figsize
        Override automatic figure size.
    point_size
        Scatter point size for expressing cells.
    bg_alpha
        Alpha for zero-expressing background cells.
    expr_alpha
        Alpha for expressing cells.
    vmax_pct
        Percentile of non-zero expression used as colorbar maximum.
    cmap
        List of colors for the expression gradient. Defaults to white→orange→red.
    umap_key
        Key in ``adata.obsm`` for UMAP coordinates.
    """
    from matplotlib.colors import LinearSegmentedColormap

    n_panels = 1 + len(genes)
    nrows = int(np.ceil(n_panels / ncols))
    fw = ncols * 4.5
    fh = nrows * 4.2
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (fw, fh))
    axes = np.array(axes).flatten()

    umap = adata.obsm[umap_key]
    expr_cmap = LinearSegmentedColormap.from_list("expr", cmap or _EXPR_CMAP)

    default_palette = {
        "normal": "#BDBDBD",
        "pulmonary fibrosis": "#C0392B",
    }
    palette = disease_palette or default_palette

    # ── Disease panel ──────────────────────────────────────────────────────
    ax = axes[0]
    categories = adata.obs[disease_col].astype(str)
    unique_cats = sorted(categories.unique())
    pal_cycle = ["#BDBDBD", "#C0392B", "#2980B9", "#27AE60", "#8E44AD", "#E67E22"]
    for j, cat in enumerate(unique_cats):
        mask = categories == cat
        color = palette.get(cat, pal_cycle[j % len(pal_cycle)])
        ax.scatter(umap[mask, 0], umap[mask, 1], s=point_size * 0.7, alpha=0.25,
                   c=color, label=cat.capitalize(), rasterized=True, linewidths=0)
    leg = ax.legend(markerscale=6, fontsize=7.5, frameon=False,
                    loc="best", handletextpad=0.3)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    ax.set_title(disease_col.replace("_", " ").capitalize(), fontweight="semibold")

    # ── Gene / obs panels ──────────────────────────────────────────────────
    for i, gene in enumerate(genes):
        ax = axes[i + 1]

        is_obs = gene in adata.obs.columns

        if is_obs:
            expr = adata.obs[gene].values.astype(float)
            vmin = float(np.percentile(expr, 2))
            vmax = float(np.percentile(expr, 98))
            order = np.argsort(expr)
            sc_plot = ax.scatter(
                umap[order, 0], umap[order, 1],
                c=expr[order], s=point_size, alpha=expr_alpha,
                cmap="viridis", vmin=vmin, vmax=vmax,
                rasterized=True, linewidths=0,
            )
            cb = plt.colorbar(sc_plot, ax=ax, shrink=0.72, pad=0.02,
                              ticks=[vmin, (vmin + vmax) / 2, vmax])
            cb.ax.set_yticklabels([f"{vmin:.1f}", f"{(vmin+vmax)/2:.1f}", f"{vmax:.1f}"],
                                  fontsize=6.5)
            cb.outline.set_visible(False)
            ax.set_title(gene.replace("_", " "), fontweight="semibold")
        else:
            X = adata[:, gene].X
            expr = X.toarray().flatten() if hasattr(X, "toarray") else np.asarray(X).flatten()

            nonzero_vals = expr[expr > 0]
            vmax = float(np.percentile(nonzero_vals, vmax_pct)) if len(nonzero_vals) else 1.0

            zero = expr == 0
            ax.scatter(umap[zero, 0], umap[zero, 1], s=point_size * 0.5, alpha=bg_alpha,
                       c="#EBEBEB", rasterized=True, linewidths=0)

            nonzero = ~zero
            order = np.argsort(expr[nonzero])
            idx = np.where(nonzero)[0][order]
            sc_plot = ax.scatter(
                umap[idx, 0], umap[idx, 1],
                c=expr[idx], s=point_size, alpha=expr_alpha,
                cmap=expr_cmap, vmin=0, vmax=vmax,
                rasterized=True, linewidths=0,
            )
            cb = plt.colorbar(sc_plot, ax=ax, shrink=0.72, pad=0.02,
                              ticks=[0, vmax * 0.5, vmax])
            cb.ax.set_yticklabels(["0", f"{vmax*0.5:.1f}", f"{vmax:.1f}"], fontsize=6.5)
            cb.outline.set_visible(False)
            ax.set_title(f"$\\it{{{gene}}}$", fontweight="semibold")

    # ── Shared formatting ──────────────────────────────────────────────────
    for ax in axes[:n_panels]:
        ax.set_xlabel("UMAP 1", labelpad=2)
        ax.set_ylabel("UMAP 2", labelpad=2)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_facecolor("white")

    for ax in axes[n_panels:]:
        ax.set_visible(False)

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)

    plt.tight_layout(h_pad=2.5, w_pad=2.0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ──────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paper-ready plots for LeCellModel.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scib = sub.add_parser("scib", help="scIB composite bar plot")
    p_scib.add_argument("json_path", type=str, help="Path to scib JSON file")
    p_scib.add_argument("--out", type=str, required=True, help="Output figure path")
    p_scib.add_argument("--highlight", type=str, default="LeCellModel")
    p_scib.add_argument("--title", type=str, default=None)

    args = parser.parse_args()

    if args.cmd == "scib":
        out = plot_scib_bars(
            args.json_path,
            out_path=args.out,
            highlight=args.highlight,
            title=args.title,
        )
        print(f"Wrote {out}")

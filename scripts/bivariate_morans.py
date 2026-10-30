#!/usr/bin/env python3
"""
Gene module discovery via bivariate Moran's I against JEPA score.

Three steps:
  1. Score each gene by bivariate spatial cross-correlation with JEPA score in the
     embedding KNN graph — negative I means the gene marks anomalous (low-JEPA) cells.
     Optional logistic transform sharpens focus on the anomalous tail.
  2. Filter to genes with significant JEPA coupling (FDR < threshold, optionally top-N).
  3. Cluster filtered genes by gene-gene conditional Z-scores (shared spatial co-expression
     pattern in the KNN graph) → modules of genes that co-vary in the same cell neighborhoods.

Module modes:
  - "standard":        gene-gene local correlation (Hotspot-aligned)
  - "autocorrelation": univariate Moran's I per gene, no JEPA (pure Hotspot)
  - "jepa_coupling":   genes grouped by which cells they couple to JEPA in
                       (per-cell product of gene expression × local JEPA neighborhood score)

Outputs:
  - CSV of per-gene bivariate/autocorrelation I with analytical Z-scores
  - CSV of module gene memberships
  - Multi-panel diagnostic figure + per-module UMAP panels

Usage:

    # With UPGMA + top genes:
    python scripts/bivariate_morans.py \\
        --adata <PROJECT_ROOT>/... \\
        --cell-type "CD4 T cells" \\
        --cluster-method upgma --module-top-genes 100 \\
        --output-dir figures/hlca_lymphoid_normal_ipf/bivariate_morans_cd4_v2 --module-mode jepa_coupling


        
    # With condition + JEPA-coupling mode:
    python scripts/bivariate_morans.py \\
        --adata figures/hlca_monocyte_normal_ipf/adata_with_embeddings.h5ad \\
        --cell-type "Monocyte-derived Mph" \\
        --module-mode jepa_coupling \\
        --condition-col disease --condition-val "pulmonary fibrosis" \\
        --condition-label IPF \\
        --output-dir figures/hlca_monocyte_normal_ipf/bivariate_morans_mdm
"""
import argparse
import os
import sys
import warnings
from math import ceil

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import norm, spearmanr, fisher_exact
try:
    import hdbscan as _hdbscan
    _HDBSCAN_AVAILABLE = True
except ImportError:
    _HDBSCAN_AVAILABLE = False
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import SCJEPA_PROJ_KEY, CELL_TYPE_KEY

# -- Constants ----------------------------------------------------------------
JEPA_COL = "jepa_score"
MIN_EXPR_FRAC = 0.0005


# -- Graph construction -------------------------------------------------------
def build_gaussian_knn(
    adata, embed_key: str, k: int, neighborhood_factor: int = 3,
) -> sp.csr_matrix:
    """Build Gaussian-kernel-weighted KNN graph.

    Matches Hotspot's knn.py: adaptive bandwidth per cell, Gaussian decay,
    row-normalized so each row sums to 1.
    """
    sc.pp.neighbors(adata, use_rep=embed_key, n_neighbors=k)
    D = adata.obsp["distances"].copy().tocsr()

    for i in range(D.shape[0]):
        row_start, row_end = D.indptr[i], D.indptr[i + 1]
        dists = D.data[row_start:row_end]
        if len(dists) == 0:
            continue
        sorted_dists = np.sort(dists)
        radius_idx = min(ceil(len(sorted_dists) / neighborhood_factor) - 1,
                         len(sorted_dists) - 1)
        sigma = sorted_dists[max(radius_idx, 0)]
        if sigma == 0:
            sigma = 1.0
        D.data[row_start:row_end] = np.exp(-(dists ** 2) / (sigma ** 2))

    # Row-normalize
    row_sums = np.array(D.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1.0
    W = D.multiply(1.0 / row_sums[:, None]).tocsr()
    return W


# -- Standardization ----------------------------------------------------------
def _standardize(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance standardization."""
    s = x.std()
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - x.mean()) / s


# -- Shared helpers -----------------------------------------------------------
def _find_gene_idx(adata, gene_name, gene_id=None):
    """Find column index of a gene in adata by gene_id then symbol fallbacks."""
    if gene_id is not None:
        mask = adata.var_names == gene_id
        if mask.any():
            return np.where(mask)[0][0]
    for col in ["gene_name-new", "gene_name", "gene_symbol", "feature_name"]:
        if col in adata.var.columns:
            mask = adata.var[col].values == gene_name
            if mask.any():
                return np.where(mask)[0][0]
    mask = adata.var_names == gene_name
    if mask.any():
        return np.where(mask)[0][0]
    return None


def _plot_gene_umap(ax, umap, expr, title, cmap="YlOrRd", s_bg=1, s_fg=2):
    """Plot gene expression on UMAP: gray background for non-expressing, colored for expressing."""
    expressing = expr > 0
    ax.scatter(
        umap[~expressing, 0], umap[~expressing, 1],
        s=s_bg, c="#e8e8e8", rasterized=True, linewidths=0, alpha=0.4,
    )
    if expressing.any():
        expr_pos = expr[expressing]
        vmin_g = np.percentile(expr_pos, 3)
        vmax_g = np.percentile(expr_pos, 97)
        order_pos = np.argsort(expr_pos)
        sc_plot = ax.scatter(
            umap[expressing][order_pos, 0], umap[expressing][order_pos, 1],
            c=expr_pos[order_pos], cmap=cmap, s=s_fg,
            rasterized=True, linewidths=0, vmin=vmin_g, vmax=vmax_g,
        )
        plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


# -- Analytical bivariate Moran's I ------------------------------------------
def bivariate_morans_analytical(
    X: np.ndarray,
    y: np.ndarray,
    W: sp.csr_matrix,
) -> tuple:
    """Bivariate Moran's I with analytical Z-scores (no permutations).

    Uses the symmetric statistic:
        H_g = sum_ij w_ij (z_g_i * z_y_j + z_y_i * z_g_j) / 2

    Z-scores via conditional null (conditioning on y fixed), following
    Hotspot's conditional_eg2.

    Returns (I_values, Z_scores, p_values, fdr) each of shape (n_genes,).
    """
    n = X.shape[0]
    z_y = _standardize(y)
    X_z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)

    WT = W.T.tocsr()

    # Symmetric H: (forward + backward) / 2
    Wy = np.asarray(W.dot(z_y)).ravel()
    WTy = np.asarray(WT.dot(z_y)).ravel()

    term_fwd = X_z.T @ Wy       # (n_genes,) -- sum_i z_g_i * (W z_y)_i
    term_bwd = X_z.T @ WTy      # (n_genes,) -- sum_i z_g_i * (W^T z_y)_i
    H = (term_fwd + term_bwd) / 2
    I_values = H / n             # scaled for reporting

    # Conditional EG2_y: variance of H when y is fixed
    # t1[i] = sum of w * z_y[other] over all edges touching node i
    # Hotspot: for each directed edge i->j: t1[i] += w_ij*y[j], t1[j] += w_ij*y[i]
    t1 = Wy + WTy  # forward neighbors + backward neighbors
    EG2_y = np.sum(t1 ** 2)

    # Z = H / sqrt(EG2_y)
    std_H = np.sqrt(EG2_y) if EG2_y > 0 else 1.0
    Z_scores = H / std_H

    # Two-sided p-values
    p_values = 2.0 * norm.sf(np.abs(Z_scores))
    p_values = np.clip(p_values, 1e-300, 1.0)

    # BH FDR
    _, fdr, _, _ = multipletests(p_values, method="fdr_bh")

    return I_values, Z_scores, p_values, fdr


# -- Univariate Moran's I (autocorrelation, pure Hotspot) --------------------
def univariate_morans_analytical(
    X: np.ndarray,
    W: sp.csr_matrix,
) -> tuple:
    """Univariate Moran's I per gene — pure Hotspot, no JEPA involved.

    H_g = sum_ij w_ij (z_g_i * z_g_j + z_g_i * z_g_j) / 2 = sum_ij w_ij z_g_i z_g_j

    Z-scores via conditional null (EG2 for each gene).

    Returns (I_values, Z_scores, p_values, fdr) each of shape (n_genes,).
    """
    n, n_genes = X.shape
    X_z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)

    WT = W.T.tocsr()

    # H_g = z_g^T W z_g (symmetric part cancels to just this for self-correlation)
    # But using symmetric form: H = (z^T W z + z^T W^T z) / 2
    WX = np.asarray(W.dot(X_z))   # (n, n_genes)
    WTX = np.asarray(WT.dot(X_z)) # (n, n_genes)
    # For each gene: H_g = (z_g . Wz_g + z_g . W^Tz_g) / 2
    H = (np.sum(X_z * WX, axis=0) + np.sum(X_z * WTX, axis=0)) / 2
    I_values = H / n

    # Conditional EG2 per gene
    eg2 = np.zeros(n_genes)
    for g in range(n_genes):
        z_g = X_z[:, g]
        t1 = np.asarray(W.dot(z_g)).ravel() + np.asarray(WT.dot(z_g)).ravel()
        eg2[g] = np.sum(t1 ** 2)

    std_H = np.sqrt(eg2 + 1e-30)
    Z_scores = H / std_H

    p_values = 2.0 * norm.sf(np.abs(Z_scores))
    p_values = np.clip(p_values, 1e-300, 1.0)
    _, fdr, _, _ = multipletests(p_values, method="fdr_bh")

    return I_values, Z_scores, p_values, fdr


# -- Conditional EG2 for gene-gene pairs -------------------------------------
def compute_conditional_eg2(X_z: np.ndarray, W: sp.csr_matrix) -> np.ndarray:
    """Per-gene EG2 for conditional Z-scores.

    For gene g: EG2_g = sum_i t1_g_i^2
    where t1_g_i = (W z_g)_i + (W^T z_g)_i
    = sum of weighted gene values over all edges touching node i.

    Matches Hotspot local_stats_pairs.py::conditional_eg2.
    """
    WT = W.T.tocsr()
    n_genes = X_z.shape[1]
    eg2 = np.zeros(n_genes)
    for g in range(n_genes):
        z_g = X_z[:, g]
        t1 = np.asarray(W.dot(z_g)).ravel() + np.asarray(WT.dot(z_g)).ravel()
        eg2[g] = np.sum(t1 ** 2)
    return eg2


# -- Gene-gene Z-score matrix ------------------------------------------------
def compute_gene_gene_z(
    X_z: np.ndarray, W: sp.csr_matrix, eg2: np.ndarray,
) -> np.ndarray:
    """Compute gene-gene conditional Z-score matrix.

    1. Symmetric bivariate I: C = (X^T W X + (X^T W X)^T) / (2n)
    2. Convert to raw H = C * 2 * n
    3. Conditional Z: Z_ij = min(|H/sqrt(eg2_i)|, |H/sqrt(eg2_j)|) * sign(H)

    Returns (n_genes, n_genes) Z-score matrix.
    """
    n = X_z.shape[0]

    # Symmetric bivariate I matrix
    WX = np.asarray(W.dot(X_z))
    C_asym = X_z.T @ WX / n
    C = (C_asym + C_asym.T) / 2
    np.fill_diagonal(C, 0)

    # Raw H values (un-scale)
    H_raw = C * 2 * n

    # Conditional Z from both directions
    sqrt_eg2 = np.sqrt(eg2 + 1e-30)
    Z_cond_row = H_raw / sqrt_eg2[:, None]  # condition on row gene
    Z_cond_col = H_raw / sqrt_eg2[None, :]  # condition on col gene

    # Conservative: minimum absolute Z, preserve sign
    Z_final = np.where(
        np.abs(Z_cond_row) < np.abs(Z_cond_col),
        Z_cond_row, Z_cond_col,
    )
    np.fill_diagonal(Z_final, 0)
    return Z_final


# -- FDR-based Z threshold ----------------------------------------------------
def fdr_z_threshold(Z_matrix: np.ndarray, fdr_thresh: float = 0.05) -> float:
    """Find minimum Z where FDR < threshold (one-sided, positive Z only).

    For module construction, only positive Z (gene-gene similarity) is
    meaningful. Negative Z = anti-correlation, not used for module edges.
    Matches Hotspot modules.py::compute_modules lines 332-345.
    """
    from scipy.spatial.distance import squareform

    sym = (Z_matrix + Z_matrix.T) / 2
    np.fill_diagonal(sym, 0)
    allZ = squareform(sym)
    allZ = np.sort(allZ)

    # One-sided p-values (only positive Z matters for similarity)
    allP = norm.sf(allZ)
    _, allP_c, _, _ = multipletests(allP, method="fdr_bh")

    ii = np.nonzero(allP_c < fdr_thresh)[0]
    if ii.size > 0:
        return allZ[ii[0]]
    return allZ[-1] + 1  # nothing passes


# -- UPGMA module assignment (Hotspot-style) ----------------------------------
def _assign_modules_upgma(Z_linkage, offset, n_leaves, min_threshold, z_threshold):
    """Bottom-up module assignment from linkage, adapted from Hotspot modules.py."""
    labels = np.full(Z_linkage.shape[0], -1, dtype=int)
    clust_i = 0

    for i in range(Z_linkage.shape[0]):
        ca, cb = int(Z_linkage[i, 0]), int(Z_linkage[i, 1])

        n_a = 1 if ca < n_leaves else int(Z_linkage[ca - n_leaves, 3])
        n_b = 1 if cb < n_leaves else int(Z_linkage[cb - n_leaves, 3])
        clust_a = -1 if ca < n_leaves else labels[ca - n_leaves]
        clust_b = -1 if cb < n_leaves else labels[cb - n_leaves]

        if Z_linkage[i, 2] > offset - z_threshold:
            new_label = -1
        elif n_a >= min_threshold and n_b >= min_threshold:
            new_label = -1  # don't merge two large clusters
        elif n_a >= min_threshold:
            new_label = clust_a
        elif n_b >= min_threshold:
            new_label = clust_b
        elif (n_a + n_b) >= min_threshold:
            new_label = clust_i
            clust_i += 1
        else:
            new_label = -1

        labels[i] = new_label

    # Propagate labels to leaves
    out = np.full(n_leaves, -1, dtype=int)

    def _propagate(node_idx, parent_label):
        if node_idx < n_leaves:
            out[node_idx] = parent_label
            return
        ii = node_idx - n_leaves
        lbl = labels[ii] if labels[ii] != -1 else parent_label
        _propagate(int(Z_linkage[ii, 0]), lbl)
        _propagate(int(Z_linkage[ii, 1]), lbl)

    top = Z_linkage.shape[0] - 1
    _propagate(int(Z_linkage[top, 0]), labels[top])
    _propagate(int(Z_linkage[top, 1]), labels[top])

    return out


def discover_modules_upgma(
    Z_scores: np.ndarray,
    min_gene_threshold: int = 10,
    fdr_threshold: float = 0.05,
    z_threshold: float = None,
) -> np.ndarray:
    """UPGMA hierarchical clustering matching Hotspot's modules.py."""
    from scipy.spatial.distance import squareform
    from scipy.cluster.hierarchy import linkage

    n = Z_scores.shape[0]
    if n < 2:
        return np.full(n, -1, dtype=int)

    if z_threshold is None:
        z_threshold = fdr_z_threshold(Z_scores, fdr_threshold)

    # Z -> distance: negate so high Z = small distance
    dd = (Z_scores + Z_scores.T) / 2
    np.fill_diagonal(dd, 0)
    condensed = squareform(dd) * -1
    offset = condensed.min() * -1
    condensed += offset

    Z_link = linkage(condensed, method="average")
    labels = _assign_modules_upgma(Z_link, offset, n, min_gene_threshold, z_threshold)

    return labels


# -- Leiden clustering on Z matrix --------------------------------------------
def discover_modules_leiden(
    Z_scores: np.ndarray,
    z_threshold: float = None,
    fdr_threshold: float = 0.05,
    resolution: float = None,
) -> np.ndarray:
    """Leiden clustering on thresholded gene-gene Z matrix."""
    import igraph as ig
    import leidenalg

    n = Z_scores.shape[0]
    if n < 2:
        return np.full(n, -1, dtype=int)

    if z_threshold is None:
        z_threshold = fdr_z_threshold(Z_scores, fdr_threshold)

    # Build graph from positive Z above threshold
    rows, cols = np.where(
        (Z_scores > z_threshold)
        & (np.arange(n)[:, None] < np.arange(n)[None, :])
    )
    if len(rows) == 0:
        return np.full(n, -1, dtype=int)

    weights = Z_scores[rows, cols]
    g = ig.Graph(n=n, edges=list(zip(rows.tolist(), cols.tolist())), directed=False)
    g.es["weight"] = weights.tolist()

    if resolution is not None:
        partition = leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition,
            weights="weight", resolution_parameter=resolution, seed=42,
        )
    else:
        partition = leidenalg.find_partition(
            g, leidenalg.ModularityVertexPartition, weights="weight", seed=42,
        )
    return np.array(partition.membership)


# -- Main module discovery ----------------------------------------------------
def discover_modules(
    X: np.ndarray,
    y: np.ndarray,
    W: sp.csr_matrix,
    gene_names: np.ndarray,
    gene_ids: np.ndarray,
    gene_bivar_I: np.ndarray,
    gene_z: np.ndarray,
    gene_fdr: np.ndarray,
    cluster_method: str = "leiden",
    module_mode: str = "standard",
    module_top_genes: int = None,
    z_threshold: float = None,
    fdr_thresh: float = 0.05,
    module_fdr_thresh: float = 0.05,
    min_module_size: int = 3,
    module_min_genes: int = 10,
    leiden_resolution: float = None,
) -> tuple:
    """Discover gene modules with Hotspot-aligned statistics.

    Steps:
      1. Filter to FDR-significant genes, optionally restrict to top N by |Z|
      2. Compute gene-gene similarity matrix:
         - "standard": symmetric local correlation + conditional Z-scores
         - "jepa_coupling": per-cell JEPA coupling profiles -> correlation
      3. Cluster via Leiden or UPGMA
      4. Score each module and compute module-level bivariate I with JEPA

    Returns (module_df, gene_membership_df, cell_scores_matrix).
    """
    n_cells, n_genes = X.shape
    X_z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    z_y = _standardize(y)

    # Step 1: filter to significant genes
    sig_mask = gene_fdr < fdr_thresh
    n_sig = sig_mask.sum()
    if n_sig < min_module_size:
        print(f"  WARNING: only {n_sig} significant genes at FDR<{fdr_thresh}. "
              f"Using all genes.")
        sig_mask = np.ones(n_genes, dtype=bool)
        n_sig = n_genes

    sig_idx = np.where(sig_mask)[0]

    # Optional: restrict to top N genes by |Z|
    if module_top_genes is not None and len(sig_idx) > module_top_genes:
        ranking = np.argsort(np.abs(gene_z[sig_idx]))[::-1]
        sig_idx = sig_idx[ranking[:module_top_genes]]
        n_sig = len(sig_idx)
        print(f"  {n_sig} genes selected (top {module_top_genes} by |Z| from "
              f"{sig_mask.sum()} FDR-significant)")
    else:
        print(f"  {n_sig} significant genes for module discovery (FDR<{fdr_thresh})")

    X_z_sig = X_z[:, sig_idx]

    # Step 2: gene-gene similarity matrix
    if module_mode == "jepa_coupling":
        print("  Computing JEPA-coupling profiles ...")
        Wy = np.asarray(W.dot(z_y)).ravel()
        # profiles[g, i] = z_g_i * Wy_i
        profiles = (X_z_sig * Wy[:, np.newaxis]).T  # (n_sig, n_cells)
        # Standardize per gene
        p_mean = profiles.mean(axis=1, keepdims=True)
        p_std = profiles.std(axis=1, keepdims=True)
        p_std[p_std < 1e-12] = 1.0
        profiles_z = (profiles - p_mean) / p_std
        # Pearson correlation as similarity -> treat as Z-scores for clustering
        Z_gg = profiles_z @ profiles_z.T / profiles.shape[1]
        np.fill_diagonal(Z_gg, 0)
        # Scale to approximate Z-score range (correlation * sqrt(n))
        Z_gg = Z_gg * np.sqrt(n_cells)
    else:
        print("  Computing gene-gene conditional Z-scores ...")
        eg2 = compute_conditional_eg2(X_z_sig, W)
        Z_gg = compute_gene_gene_z(X_z_sig, W, eg2)

    n_edges_above = np.sum((Z_gg > 0) & (np.arange(n_sig)[:, None] < np.arange(n_sig)[None, :]))
    print(f"  Gene-gene Z matrix: {n_sig} genes, "
          f"{n_edges_above} positive-Z pairs")

    # Step 3: cluster
    if cluster_method == "upgma":
        labels = discover_modules_upgma(
            Z_gg,
            min_gene_threshold=module_min_genes,
            fdr_threshold=module_fdr_thresh,
            z_threshold=z_threshold,
        )
    else:
        labels = discover_modules_leiden(
            Z_gg, z_threshold=z_threshold,
            fdr_threshold=module_fdr_thresh,
            resolution=leiden_resolution,
        )

    # Step 4: score modules
    WT = W.T.tocsr()
    use_autocorr = np.allclose(z_y, 0)  # autocorrelation mode: y is zeros

    mod_info = []
    cell_scores_by_mod = {}
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        local_mask = labels == cid
        if local_mask.sum() < min_module_size:
            continue
        orig_indices = sig_idx[local_mask]
        mod_score = X_z[:, orig_indices].mean(axis=1)
        cell_scores_by_mod[cid] = mod_score
        mod_z = _standardize(mod_score)
        if use_autocorr:
            # Module autocorrelation I: (z^T W z + z^T W^T z) / (2n)
            Wz = np.asarray(W.dot(mod_z)).ravel()
            WTz = np.asarray(WT.dot(mod_z)).ravel()
            I_mod = (mod_z @ Wz + mod_z @ WTz) / (2 * n_cells)
        else:
            Wy_full = np.asarray(W.dot(z_y)).ravel()
            I_mod = (mod_z @ Wy_full) / n_cells
        mod_info.append((I_mod, cid, orig_indices))

    # Sort by significance-weighted score: I * sqrt(n_genes)
    # A 67-gene module at I=-0.56 ranks higher than a 24-gene module at I=-0.57
    mod_info.sort(key=lambda x: x[0] * np.sqrt(len(x[2])))
    n_mods = len(mod_info)
    n_unassigned = int((labels == -1).sum())
    n_small = sum(1 for c in set(labels) if c != -1 and (labels == c).sum() < min_module_size)
    print(f"  {n_mods} modules (>={min_module_size} genes), "
          f"{n_unassigned} unassigned, {n_small} small clusters dropped")

    # Build output DataFrames
    module_rows = []
    old_to_new = {}
    for new_id, (I_mod, cid, orig_indices) in enumerate(mod_info, 1):
        old_to_new[cid] = new_id
        member_Is = gene_bivar_I[orig_indices]
        top_order = np.argsort(np.abs(member_Is))[::-1][:15]

        module_rows.append(dict(
            module=new_id,
            bivariate_I=I_mod,
            n_genes=int(len(orig_indices)),
            top_genes=" | ".join(gene_names[orig_indices[top_order]]),
            top_gene_Is=" | ".join(f"{member_Is[i]:+.3f}" for i in top_order),
        ))
    module_df = pd.DataFrame(module_rows)

    membership_rows = []
    for cid in sorted(set(labels)):
        if cid == -1 or cid not in old_to_new:
            continue
        orig_indices = sig_idx[labels == cid]
        if len(orig_indices) < min_module_size:
            continue
        for j in orig_indices:
            membership_rows.append(dict(
                module=old_to_new[cid],
                gene=gene_names[j],
                gene_id=gene_ids[j],
                bivariate_I=gene_bivar_I[j],
            ))
    gene_membership_df = pd.DataFrame(membership_rows)
    if len(gene_membership_df) > 0:
        gene_membership_df = gene_membership_df.sort_values(
            ["module", "bivariate_I"], ascending=[True, True],
        )

    cell_scores_matrix = np.zeros((n_cells, n_mods))
    for cid, new_id in old_to_new.items():
        cell_scores_matrix[:, new_id - 1] = cell_scores_by_mod[cid]

    # Module internals for visualization
    module_internals = dict(
        Z_gg=Z_gg,
        sig_idx=sig_idx,
        labels=labels,
        gene_names_sig=gene_names[sig_idx],
        old_to_new=old_to_new,
    )

    return module_df, gene_membership_df, cell_scores_matrix, module_internals


# -- Condition enrichment analysis --------------------------------------------
def analyze_condition(
    jepa_scores: np.ndarray,
    cond_binary: np.ndarray,
    cell_scores: np.ndarray,
    module_df: pd.DataFrame,
    n_bins: int = 5,
) -> dict:
    """Analyze how a binary condition relates to JEPA score and gene modules."""
    bin_labels = pd.qcut(jepa_scores, n_bins, labels=False, duplicates="drop")
    unique_bins = sorted(np.unique(bin_labels))
    quantile_rows = []
    global_frac = cond_binary.mean()
    for b in unique_bins:
        mask = bin_labels == b
        frac = cond_binary[mask].mean()
        n_total = mask.sum()
        n_cond = cond_binary[mask].sum()
        score_lo = jepa_scores[mask].min()
        score_hi = jepa_scores[mask].max()
        quantile_rows.append(dict(
            bin=b,
            score_range=f"[{score_lo:.1f}, {score_hi:.1f}]",
            n_cells=int(n_total),
            n_condition=int(n_cond),
            condition_frac=frac,
            enrichment=frac / global_frac if global_frac > 0 else np.nan,
        ))
    quantile_df = pd.DataFrame(quantile_rows)

    mod_rows = []
    for _, mrow in module_df.iterrows():
        m_idx = int(mrow["module"]) - 1
        scores_m = cell_scores[:, m_idx]
        thr = np.percentile(scores_m, 70)
        high = scores_m >= thr
        low = ~high
        a = int((high & (cond_binary == 1)).sum())
        b_val = int((high & (cond_binary == 0)).sum())
        c = int((low & (cond_binary == 1)).sum())
        d = int((low & (cond_binary == 0)).sum())
        odds, pval = fisher_exact([[a, b_val], [c, d]])
        frac_high = cond_binary[high].mean() if high.any() else 0
        frac_low = cond_binary[low].mean() if low.any() else 0
        mod_rows.append(dict(
            module=int(mrow["module"]),
            bivariate_I=mrow["bivariate_I"],
            cond_frac_high=frac_high,
            cond_frac_low=frac_low,
            odds_ratio=odds,
            fisher_p=pval,
        ))
    module_cond_df = pd.DataFrame(mod_rows)

    rho, pval = spearmanr(jepa_scores, cond_binary)

    return dict(
        quantile_df=quantile_df,
        module_cond_df=module_cond_df,
        spearman_rho=rho,
        spearman_p=pval,
        global_frac=global_frac,
    )


# -- Plotting -----------------------------------------------------------------
def plot_results(
    adata,
    gene_df: pd.DataFrame,
    module_df: pd.DataFrame,
    cell_scores: np.ndarray,
    jepa_scores: np.ndarray,
    fig_path: str,
    W_analysis: sp.csr_matrix = None,
    title_suffix: str = "",
    cond_info: dict = None,
    cond_binary: np.ndarray = None,
    cond_label: str = "",
    module_mode: str = "standard",
):
    """Multi-panel diagnostic figure."""
    if "X_umap" not in adata.obsm:
        sc.tl.umap(adata)
    umap = adata.obsm["X_umap"]

    # Show Module 1 and Module 2 (already ranked by significance-weighted score)
    modules_by_rank = module_df.sort_values("module")
    top_neg_mod = modules_by_rank.iloc[0]  # Module 1
    top_pos_mod = modules_by_rank.iloc[1] if len(modules_by_rank) > 1 else modules_by_rank.iloc[0]  # Module 2

    # Use the same W as the analysis for smoothing (not adata.obsp["connectivities"])
    if W_analysis is not None:
        W_smooth = W_analysis
    else:
        W_smooth = adata.obsp["connectivities"]
    row_sums = np.array(W_smooth.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1.0
    jepa_smooth = np.asarray(W_smooth.dot(jepa_scores)).ravel() / row_sums

    is_autocorr = module_mode == "autocorrelation"
    i_label = "Autocorrelation I" if is_autocorr else "Bivariate Moran's I"

    n_rows = 3 if cond_info is not None else 2
    fig = plt.figure(figsize=(20, 6.0 * n_rows))
    gs = gridspec.GridSpec(n_rows, 3, hspace=0.40, wspace=0.35)

    # Panel (0,0): UMAP by smoothed JEPA score (or cell type for autocorrelation)
    ax = fig.add_subplot(gs[0, 0])
    if is_autocorr:
        # For autocorrelation mode, show cell type or just a plain UMAP
        if "cell_type" in adata.obs.columns:
            cats = adata.obs["cell_type"].astype("category")
            codes = cats.cat.codes.values
            cmap = plt.cm.get_cmap("tab20", len(cats.cat.categories))
            order = np.random.RandomState(42).permutation(len(codes))
            ax.scatter(
                umap[order, 0], umap[order, 1], c=codes[order],
                cmap=cmap, s=2, rasterized=True, linewidths=0, alpha=0.7,
            )
            ax.set_title("UMAP (cell type)", fontsize=10)
        else:
            ax.scatter(umap[:, 0], umap[:, 1], s=2, c="steelblue",
                       rasterized=True, linewidths=0, alpha=0.5)
            ax.set_title("UMAP", fontsize=10)
    else:
        order = np.argsort(np.abs(jepa_smooth))
        sc_plot = ax.scatter(
            umap[order, 0], umap[order, 1], c=jepa_smooth[order],
            cmap="RdYlBu", s=2, rasterized=True, linewidths=0,
        )
        plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("JEPA score (KNN-smoothed, analysis graph)", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    # Panel (0,1): Top negative module
    neg_mod_idx = int(top_neg_mod["module"]) - 1
    ax = fig.add_subplot(gs[0, 1])
    vals = cell_scores[:, neg_mod_idx]
    order = np.argsort(vals)
    sc_plot = ax.scatter(
        umap[order, 0], umap[order, 1], c=vals[order],
        cmap="YlOrRd", s=2, rasterized=True, linewidths=0,
    )
    plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
    top_genes_str = " | ".join(top_neg_mod["top_genes"].split(" | ")[:5])
    ax.set_title(
        f"Module {top_neg_mod['module']} (I={top_neg_mod['bivariate_I']:.3f})\n{top_genes_str}",
        fontsize=8,
    )
    ax.set_xticks([]); ax.set_yticks([])

    # Panel (0,2): Top positive module
    pos_mod_idx = int(top_pos_mod["module"]) - 1
    ax = fig.add_subplot(gs[0, 2])
    vals = cell_scores[:, pos_mod_idx]
    order = np.argsort(vals)
    sc_plot = ax.scatter(
        umap[order, 0], umap[order, 1], c=vals[order],
        cmap="YlGnBu", s=2, rasterized=True, linewidths=0,
    )
    plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
    top_genes_str = " | ".join(top_pos_mod["top_genes"].split(" | ")[:5])
    ax.set_title(
        f"Module {top_pos_mod['module']} (I={top_pos_mod['bivariate_I']:.3f})\n{top_genes_str}",
        fontsize=8,
    )
    ax.set_xticks([]); ax.set_yticks([])

    # Panel (1,0): Volcano
    ax = fig.add_subplot(gs[1, 0])
    I_vals = gene_df["bivariate_I"].values
    pvals = gene_df["p_value"].values.clip(1e-300)
    neg_log_p = -np.log10(pvals)
    sig = gene_df["fdr_bh"].values < 0.05

    ax.scatter(
        I_vals[~sig], neg_log_p[~sig],
        s=4, c="#cccccc", alpha=0.5, linewidths=0, rasterized=True,
    )
    if is_autocorr:
        ax.scatter(
            I_vals[sig], neg_log_p[sig],
            s=8, c="#2ca02c", alpha=0.7, linewidths=0, rasterized=True,
            label=f"FDR<0.05 ({sig.sum()})",
        )
    else:
        ax.scatter(
            I_vals[sig & (I_vals < 0)], neg_log_p[sig & (I_vals < 0)],
            s=8, c="#d62728", alpha=0.7, linewidths=0, rasterized=True,
            label=f"FDR<0.05, I<0 ({(sig & (I_vals < 0)).sum()})",
        )
        ax.scatter(
            I_vals[sig & (I_vals > 0)], neg_log_p[sig & (I_vals > 0)],
            s=8, c="#1f77b4", alpha=0.7, linewidths=0, rasterized=True,
            label=f"FDR<0.05, I>0 ({(sig & (I_vals > 0)).sum()})",
        )

    n_label = 8
    if is_autocorr:
        top_genes_label = gene_df.nlargest(n_label * 2, "bivariate_I")
    else:
        top_genes_label = pd.concat([
            gene_df.nsmallest(n_label, "bivariate_I"),
            gene_df.nlargest(n_label, "bivariate_I"),
        ])
    for _, row in top_genes_label.iterrows():
        ax.annotate(
            row["gene"], (row["bivariate_I"], -np.log10(max(row["p_value"], 1e-300))),
            fontsize=5.5, ha="center", va="bottom", fontweight="bold",
        )

    ax.axvline(0, color="gray", ls="--", lw=0.5)
    ax.set_xlabel(i_label, fontsize=9)
    ax.set_ylabel("-log10(p-value)", fontsize=9)
    volcano_title = "Gene autocorrelation (volcano)" if is_autocorr else "Gene-JEPA bivariate I (volcano)"
    ax.set_title(volcano_title, fontsize=10)
    ax.legend(fontsize=7, loc="upper left" if is_autocorr else "upper right")

    # Panel (1,1): Module bar chart
    ax = fig.add_subplot(gs[1, 1])
    mod_sorted = module_df.sort_values("bivariate_I")
    colors = ["#d62728" if v < 0 else "#1f77b4" for v in mod_sorted["bivariate_I"]]
    y_pos = np.arange(len(mod_sorted))
    ax.barh(
        y_pos, mod_sorted["bivariate_I"].values,
        color=colors, edgecolor="black", linewidth=0.4, height=0.7,
    )
    labels_list = []
    has_batch = "dominant_batch_frac" in mod_sorted.columns
    for _, row in mod_sorted.iterrows():
        top3 = ", ".join(row["top_genes"].split(" | ")[:3])
        lbl = f"M{int(row['module'])} ({top3})"
        if has_batch and row["dominant_batch_frac"] > 0.6:
            lbl += f"  [!batch: {row['dominant_batch_frac']:.0%}]"
        labels_list.append(lbl)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_list, fontsize=6.5)
    bar_title = "Module autocorrelation I" if is_autocorr else "Module-JEPA bivariate I"
    ax.set_xlabel(i_label, fontsize=9)
    ax.set_title(bar_title, fontsize=10)
    ax.axvline(0, color="gray", ls="--", lw=0.5)

    # Panel (1,2): Top gene UMAP
    ax = fig.add_subplot(gs[1, 2])
    if is_autocorr:
        top_gene = gene_df.nlargest(1, "bivariate_I").iloc[0]
    else:
        top_gene = gene_df.nsmallest(1, "bivariate_I").iloc[0]
    gidx = _find_gene_idx(adata, top_gene["gene"], top_gene["gene_id"])
    if gidx is not None:
        X_dense = adata.X.toarray() if sp.issparse(adata.X) else adata.X
        expr = X_dense[:, gidx]
        pct_expr = 100 * (expr > 0).mean()
        _plot_gene_umap(
            ax, umap, expr,
            f"{top_gene['gene']} (I={top_gene['bivariate_I']:.3f}, {pct_expr:.0f}% cells)",
            s_bg=1.5, s_fg=3,
        )
        ax.title.set_fontsize(9)
    else:
        ax.set_title("Top gene (not found)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 3 (optional): Condition
    if cond_info is not None and cond_binary is not None:
        label = cond_label or "Condition"

        ax = fig.add_subplot(gs[2, 0])
        colors_cond = np.where(cond_binary == 1, "#d62728", "#d0d0d0")
        order = np.argsort(cond_binary)
        ax.scatter(
            umap[order, 0], umap[order, 1], c=colors_cond[order],
            s=3, rasterized=True, linewidths=0, alpha=0.6,
        )
        n_pos = int(cond_binary.sum())
        n_neg = int((~cond_binary.astype(bool)).sum())
        ax.set_title(
            f"{label} on UMAP (red={n_pos}, gray={n_neg})\n"
            f"Spearman(JEPA, {label}) = {cond_info['spearman_rho']:.3f}, "
            f"p = {cond_info['spearman_p']:.1e}",
            fontsize=8,
        )
        ax.set_xticks([]); ax.set_yticks([])

        ax = fig.add_subplot(gs[2, 1])
        qdf = cond_info["quantile_df"]
        x_pos = np.arange(len(qdf))
        ax.bar(
            x_pos, qdf["condition_frac"].values,
            color=["#d62728" if e > 1.1 else "#1f77b4" if e < 0.9 else "#888888"
                   for e in qdf["enrichment"].values],
            edgecolor="black", linewidth=0.4,
        )
        ax.axhline(cond_info["global_frac"], color="gray", ls="--", lw=1.2,
                    label=f"Global {label} frac = {cond_info['global_frac']:.2%}")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(qdf["score_range"].values, fontsize=6, rotation=30, ha="right")
        ax.set_ylabel(f"{label} fraction", fontsize=9)
        ax.set_xlabel("JEPA score bin", fontsize=9)
        ax.set_title(f"{label} fraction per JEPA quantile", fontsize=10)
        ax.legend(fontsize=7)
        for xi, (_, row) in zip(x_pos, qdf.iterrows()):
            ax.text(xi, row["condition_frac"] + 0.005, f"{row['enrichment']:.2f}x",
                    ha="center", va="bottom", fontsize=7)

        ax = fig.add_subplot(gs[2, 2])
        mcdf = cond_info["module_cond_df"].sort_values("bivariate_I")
        y_pos = np.arange(len(mcdf))
        log_or = np.log2(mcdf["odds_ratio"].values.clip(0.01, 100))
        colors_or = ["#d62728" if v > 0 else "#1f77b4" for v in log_or]
        ax.barh(y_pos, log_or, color=colors_or, edgecolor="black", linewidth=0.4)
        mod_labels = []
        for _, row in mcdf.iterrows():
            sig_str = "*" if row["fisher_p"] < 0.05 else ""
            mod_labels.append(f"M{int(row['module'])}{sig_str}")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(mod_labels, fontsize=8)
        ax.axvline(0, color="gray", ls="--", lw=0.5)
        ax.set_xlabel(f"log2(Odds Ratio) - {label} in top-30% module cells", fontsize=8)
        ax.set_title(f"Module {label} enrichment (* = p<0.05)", fontsize=10)

    if is_autocorr:
        suptitle = "Hotspot Autocorrelation: Gene Spatial Co-expression Modules"
    else:
        suptitle = "Bivariate Moran's I: Gene-JEPA Spatial Autocorrelation"
    if title_suffix:
        suptitle += f"\n{title_suffix}"
    fig.suptitle(suptitle, fontsize=13, y=1.01)
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {fig_path}")


# -- Publication module overview figure ----------------------------------------
def plot_module_overview(
    adata,
    module_df: pd.DataFrame,
    cell_scores: np.ndarray,
    module_internals: dict,
    output_dir: str,
    prefix: str = "bivar_morans",
    title_suffix: str = "",
):
    """Publication-quality module overview: clustermap + module UMAP grid."""

    if "X_umap" not in adata.obsm:
        sc.tl.umap(adata)
    umap = adata.obsm["X_umap"]

    Z_gg = module_internals["Z_gg"]
    gene_names_sig = module_internals["gene_names_sig"]
    labels = module_internals["labels"]
    old_to_new = module_internals["old_to_new"]

    n_mods = len(module_df)
    if n_mods == 0:
        return

    # ---- Panel A: Gene-gene Z heatmap with module color sidebar ----
    # Order genes by module, then by bivariate I within module
    assigned_mask = labels != -1
    assigned_valid = np.array([
        old_to_new.get(labels[i], -1) != -1 for i in range(len(labels))
    ]) & assigned_mask
    if assigned_valid.sum() < 3:
        return

    # Build ordered indices
    gene_order = []
    mod_colors_order = []
    mod_cmap = plt.cm.get_cmap("tab20", n_mods)
    mod_color_map = {int(row["module"]): mod_cmap(i) for i, (_, row) in enumerate(module_df.iterrows())}

    for _, mrow in module_df.sort_values("bivariate_I").iterrows():
        mod_id = int(mrow["module"])
        # Get gene indices in Z_gg for this module
        members = []
        for i in range(len(labels)):
            if labels[i] != -1 and old_to_new.get(labels[i]) == mod_id:
                members.append(i)
        if not members:
            continue
        # Sort within module by gene name for consistency
        gene_order.extend(members)
        mod_colors_order.extend([mod_color_map[mod_id]] * len(members))

    gene_order = np.array(gene_order)
    Z_ordered = Z_gg[np.ix_(gene_order, gene_order)]
    gene_labels_ordered = gene_names_sig[gene_order]

    # Figure with two panels side by side
    fig = plt.figure(figsize=(8 + 4.5 * min(n_mods, 4), 8))
    n_umap_cols = min(n_mods, 4)
    n_umap_rows = (n_mods + n_umap_cols - 1) // n_umap_cols

    gs = gridspec.GridSpec(
        n_umap_rows, 1 + n_umap_cols,
        width_ratios=[2.5] + [1] * n_umap_cols,
        hspace=0.4, wspace=0.3,
    )

    # Heatmap
    ax_heat = fig.add_subplot(gs[:, 0])
    vmax = np.percentile(np.abs(Z_ordered), 95)
    im = ax_heat.imshow(
        Z_ordered, cmap="RdBu_r", aspect="auto",
        vmin=-vmax, vmax=vmax, interpolation="none",
    )
    plt.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, label="Gene-gene Z")

    # Module color sidebar
    n_genes_shown = len(gene_order)
    for i, c in enumerate(mod_colors_order):
        ax_heat.add_patch(plt.Rectangle(
            (-3, i - 0.5), 2, 1, color=c, clip_on=False, linewidth=0,
        ))

    # Label modules on the sidebar
    pos = 0
    for _, mrow in module_df.sort_values("bivariate_I").iterrows():
        mod_id = int(mrow["module"])
        n_in_mod = sum(1 for i in range(len(labels))
                       if labels[i] != -1 and old_to_new.get(labels[i]) == mod_id)
        if n_in_mod == 0:
            continue
        mid = pos + n_in_mod / 2
        ax_heat.text(
            -5, mid, f"M{mod_id}", fontsize=7, fontweight="bold",
            ha="center", va="center", color=mod_color_map[mod_id],
            clip_on=False,
        )
        pos += n_in_mod

    # Gene labels on axis (only if <60 genes)
    if n_genes_shown <= 60:
        ax_heat.set_yticks(range(n_genes_shown))
        ax_heat.set_yticklabels(gene_labels_ordered, fontsize=5)
        ax_heat.set_xticks(range(n_genes_shown))
        ax_heat.set_xticklabels(gene_labels_ordered, fontsize=5, rotation=90)
    else:
        ax_heat.set_xticks([])
        ax_heat.set_yticks([])
    ax_heat.set_title("Gene-gene Z-score matrix\n(ordered by module)", fontsize=10)

    # ---- Panel B: Module score UMAPs in grid ----
    for mi, (_, mrow) in enumerate(module_df.sort_values("bivariate_I").iterrows()):
        mod_id = int(mrow["module"])
        mod_idx = mod_id - 1
        row_i = mi // n_umap_cols
        col_i = mi % n_umap_cols
        if row_i >= n_umap_rows:
            break

        ax = fig.add_subplot(gs[row_i, 1 + col_i])
        vals = cell_scores[:, mod_idx]
        order = np.argsort(vals)
        vmin_u, vmax_u = np.percentile(vals, [2, 98])
        sc_plot = ax.scatter(
            umap[order, 0], umap[order, 1], c=vals[order],
            cmap="RdYlBu_r", s=0.8, rasterized=True, linewidths=0,
            vmin=vmin_u, vmax=vmax_u,
        )
        plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
        top3 = ", ".join(mrow["top_genes"].split(" | ")[:3])
        ax.set_title(
            f"M{mod_id} (I={mrow['bivariate_I']:.3f})\n{top3}",
            fontsize=7, color=mod_color_map[mod_id], fontweight="bold",
        )
        ax.set_xticks([]); ax.set_yticks([])

    suptitle = "Gene Module Overview"
    if title_suffix:
        suptitle += f" — {title_suffix}"
    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.02)

    fig_path = os.path.join(output_dir, f"{prefix}_module_overview.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Module overview figure saved: {fig_path}")


# -- Per-module UMAP panels ---------------------------------------------------
def plot_module_umaps(
    adata,
    module_df: pd.DataFrame,
    gene_membership_df: pd.DataFrame,
    cell_scores: np.ndarray,
    output_dir: str,
    prefix: str = "bivar_morans",
    jepa_scores: np.ndarray = None,
):
    """Save one UMAP figure per module showing module score + top gene expressions."""
    if "X_umap" not in adata.obsm:
        sc.tl.umap(adata)
    umap = adata.obsm["X_umap"]

    X_dense = adata.X
    if sp.issparse(X_dense):
        X_dense = X_dense.toarray()

    mod_dir = os.path.join(output_dir, "module_umaps")
    os.makedirs(mod_dir, exist_ok=True)

    for _, mrow in module_df.iterrows():
        mod_id = int(mrow["module"])
        mod_idx = mod_id - 1
        mod_I = mrow["bivariate_I"]
        n_genes_mod = int(mrow["n_genes"])

        # Get member genes
        members = gene_membership_df[gene_membership_df["module"] == mod_id]

        # Show more genes for larger modules: up to 15
        max_genes = min(15, n_genes_mod)
        top_gene_names = mrow["top_genes"].split(" | ")[:max_genes]

        # Extra panels: top-scoring cells + lowest-JEPA core
        has_jepa = jepa_scores is not None and not np.allclose(jepa_scores, 0)
        n_extra = 3 if has_jepa else 1  # module score + top cells + JEPA core (or just score)
        n_gene_panels = min(len(top_gene_names), max_genes)
        n_panels = n_extra + n_gene_panels
        n_cols = min(n_panels, 4)
        n_fig_rows = (n_panels + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_fig_rows, n_cols,
                                 figsize=(4.5 * n_cols, 4.0 * n_fig_rows),
                                 squeeze=False)

        vals = cell_scores[:, mod_idx]

        # Panel 0: module score (continuous)
        ax = axes[0, 0]
        order = np.argsort(vals)
        vmin, vmax = np.percentile(vals, [2, 98])
        sc_plot = ax.scatter(
            umap[order, 0], umap[order, 1], c=vals[order],
            cmap="RdYlBu_r", s=1.5, rasterized=True, linewidths=0,
            vmin=vmin, vmax=vmax,
        )
        plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"Module {mod_id} score\n(I={mod_I:.3f}, {n_genes_mod} genes)",
                     fontsize=9, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

        # Panel 1: top 1% module-score cells highlighted
        ax = axes[0, 1]
        thr_top = np.percentile(vals, 99)
        is_top = vals >= thr_top
        ax.scatter(umap[~is_top, 0], umap[~is_top, 1],
                   s=1, c="#e0e0e0", rasterized=True, linewidths=0, alpha=0.3)
        ax.scatter(umap[is_top, 0], umap[is_top, 1],
                   s=3, c="#d62728", rasterized=True, linewidths=0, alpha=0.8)
        n_top = int(is_top.sum())
        ax.set_title(f"Top 1% module score\n({n_top} cells)", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

        # Panel 2: lowest 5% JEPA within top 10% module-score cells
        if has_jepa:
            ax = axes[0, 2]
            thr_mod = np.percentile(vals, 90)
            mod_high = vals >= thr_mod
            jepa_in_high = jepa_scores[mod_high]
            thr_jepa = np.percentile(jepa_in_high, 5)
            is_core = mod_high & (jepa_scores <= thr_jepa)
            ax.scatter(umap[~is_core, 0], umap[~is_core, 1],
                       s=1, c="#e0e0e0", rasterized=True, linewidths=0, alpha=0.3)
            ax.scatter(umap[is_core, 0], umap[is_core, 1],
                       s=3, c="#9467bd", rasterized=True, linewidths=0, alpha=0.8)
            n_core = int(is_core.sum())
            ax.set_title(f"Module core: top 10% score + bottom 5% JEPA\n({n_core} cells)",
                         fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])

        # Remaining panels: top genes
        for gi, gname in enumerate(top_gene_names):
            panel_idx = n_extra + gi
            row_idx = panel_idx // n_cols
            col_idx = panel_idx % n_cols
            if row_idx >= n_fig_rows:
                break
            ax = axes[row_idx, col_idx]

            gid = None
            if "gene_id" in members.columns:
                gid_rows = members.loc[members["gene"] == gname, "gene_id"]
                if len(gid_rows) > 0:
                    gid = gid_rows.iloc[0]
            gidx = _find_gene_idx(adata, gname, gid)
            if gidx is not None:
                expr = X_dense[:, gidx]
                gene_I = members.loc[members["gene"] == gname, "bivariate_I"]
                I_str = f"I={gene_I.iloc[0]:.3f}" if len(gene_I) > 0 else ""
                pct = 100 * (expr > 0).mean()
                _plot_gene_umap(ax, umap, expr, f"{gname} {I_str} ({pct:.0f}%)")
            else:
                ax.set_title(f"{gname} (not found)", fontsize=8)
                ax.text(0.5, 0.5, "Gene not found in adata",
                        ha="center", va="center", transform=ax.transAxes, fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])

        # Hide unused axes
        for idx in range(n_panels, n_fig_rows * n_cols):
            r, c = idx // n_cols, idx % n_cols
            axes[r, c].set_visible(False)

        fig.suptitle(
            f"Module {mod_id}: {', '.join(top_gene_names[:4])} ... "
            f"({n_genes_mod} genes, I={mod_I:.3f})",
            fontsize=11, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig_path = os.path.join(mod_dir, f"{prefix}_module_{mod_id}.png")
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"  Per-module UMAPs saved in: {mod_dir}/")


# -- Module core drill-down ---------------------------------------------------
def analyze_module_cores(
    adata,
    X: np.ndarray,
    gene_names: np.ndarray,
    gene_ids: np.ndarray,
    jepa_scores: np.ndarray,
    cell_scores: np.ndarray,
    module_df: pd.DataFrame,
    gene_membership_df: pd.DataFrame,
    embed_key: str,
    output_dir: str,
    prefix: str = "bivar_morans",
    k: int = 15,
    neighborhood_factor: int = 3,
):
    """For each module, subset to high-scoring cells and re-run bivariate I.

    Tests only module-member genes to reduce multiple testing burden and improve power.
    Top genes always shown by raw p-value; FDR used only for counting n_sig.
    """
    if "X_umap" not in adata.obsm:
        sc.tl.umap(adata)
    umap_full = adata.obsm["X_umap"]

    core_dir = os.path.join(output_dir, "module_cores")
    os.makedirs(core_dir, exist_ok=True)

    for _, mrow in module_df.iterrows():
        mod_id = int(mrow["module"])
        vals = cell_scores[:, mod_id - 1]

        # Initial core: top 2% or 150 cells by module score
        n_total = len(vals)
        n_core = max(int(0.02 * n_total), 150)
        subset_mask = vals >= np.percentile(vals, 100.0 * (1.0 - n_core / n_total))

        if subset_mask.sum() < 50:
            print(f"  Module {mod_id}: too few core cells, skipping")
            continue

        # HDBSCAN refinement on raw scJEPA projection:
        # if clusters exist, take the largest; otherwise pre-filter is already one cluster
        n_pre = subset_mask.sum()
        method = "top 2%/150 cells"
        if _HDBSCAN_AVAILABLE and "X_scjepa_proj" in adata.obsm:
            pre_idx = np.where(subset_mask)[0]
            labs = _hdbscan.HDBSCAN(min_cluster_size=40, metric="euclidean").fit(
                adata.obsm["X_scjepa_proj"][pre_idx]
            ).labels_
            uniq, counts = np.unique(labs[labs >= 0], return_counts=True)
            n_noise = (labs == -1).sum()
            if len(uniq) >= 1:
                biggest = uniq[np.argmax(counts)]
                core_idx = pre_idx[labs == biggest]
                subset_mask = np.zeros(n_total, dtype=bool)
                subset_mask[core_idx] = True
                method = "HDBSCAN"
                cluster_info = ", ".join(f"{c}:{n}" for c, n in zip(uniq, counts))
                print(f"    HDBSCAN: {len(uniq)} clusters [{cluster_info}], "
                      f"noise={n_noise} → kept cluster {biggest} (n={counts.max()})")
            else:
                print(f"    HDBSCAN: no clusters found (all {n_noise} noise) → keeping pre-filter")

        n_subset = subset_mask.sum()
        print(f"  Module {mod_id}: {n_subset} core cells ({method}, pre-filter was {n_pre})")

        # Restrict to module-member genes (reduces multiple testing)
        mod_members = gene_membership_df[gene_membership_df["module"] == mod_id]
        if len(mod_members) == 0:
            print(f"  Module {mod_id}: no member genes, skipping")
            continue
        gene_col_mask = np.isin(gene_ids, mod_members["gene_id"].values)
        gene_names_mod = gene_names[gene_col_mask]
        gene_ids_mod = gene_ids[gene_col_mask]

        # Subset cells
        adata_sub = adata[subset_mask].copy()
        X_sub = X[:, gene_col_mask][subset_mask]
        jepa_sub = jepa_scores[subset_mask]
        umap_sub = umap_full[subset_mask]

        # Build graph on subset
        k_sub = max(min(k, n_subset // 3), 3)
        W_sub = build_gaussian_knn(adata_sub, embed_key, k_sub, neighborhood_factor)

        # Bivariate I within subset (module genes only — much less multiple testing)
        I_sub, z_sub, p_sub, fdr_sub = bivariate_morans_analytical(X_sub, jepa_sub, W_sub)

        core_df = pd.DataFrame({
            "gene_id": gene_ids_mod,
            "gene": gene_names_mod,
            "core_bivariate_I": I_sub,
            "core_z_score": z_sub,
            "core_p_value": p_sub,
            "core_fdr": fdr_sub,
        }).sort_values("core_bivariate_I")

        csv_path = os.path.join(core_dir, f"{prefix}_module_{mod_id}_core_genes.csv")
        core_df.to_csv(csv_path, index=False, float_format="%.6f")

        # Plot: 3 panels — UMAP with core highlighted, volcano, top gene UMAPs
        n_sig = (fdr_sub < 0.05).sum()
        # Always show top genes by raw p-value (FDR only used for n_sig count/volcano coloring)
        neg_df = core_df[core_df["core_bivariate_I"] < 0].sort_values("core_p_value")
        pos_df = core_df[core_df["core_bivariate_I"] > 0].sort_values("core_p_value")
        top_neg = neg_df.head(10)
        top_pos = pos_df.head(10)

        fig = plt.figure(figsize=(20, 15))
        gs = gridspec.GridSpec(3, 4, hspace=0.35, wspace=0.35)

        # Panel (0,0): full UMAP with core highlighted
        ax = fig.add_subplot(gs[0, 0])
        ax.scatter(umap_full[~subset_mask, 0], umap_full[~subset_mask, 1],
                   s=1, c="#e0e0e0", rasterized=True, linewidths=0, alpha=0.3)
        sc_plot = ax.scatter(
            umap_sub[:, 0], umap_sub[:, 1], c=jepa_sub,
            cmap="RdYlBu", s=3, rasterized=True, linewidths=0,
        )
        plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"Module {mod_id} core cells ({n_subset})\ncolored by JEPA score",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

        # Panel (0,1): volcano within core
        ax = fig.add_subplot(gs[0, 1])
        I_vals = core_df["core_bivariate_I"].values
        pvals = core_df["core_p_value"].values.clip(1e-300)
        neg_log_p = -np.log10(pvals)
        sig = core_df["core_fdr"].values < 0.05

        ax.scatter(I_vals[~sig], neg_log_p[~sig],
                   s=4, c="#cccccc", alpha=0.5, linewidths=0, rasterized=True)
        ax.scatter(I_vals[sig & (I_vals < 0)], neg_log_p[sig & (I_vals < 0)],
                   s=8, c="#d62728", alpha=0.7, linewidths=0, rasterized=True,
                   label=f"I<0 ({(sig & (I_vals < 0)).sum()})")
        ax.scatter(I_vals[sig & (I_vals > 0)], neg_log_p[sig & (I_vals > 0)],
                   s=8, c="#1f77b4", alpha=0.7, linewidths=0, rasterized=True,
                   label=f"I>0 ({(sig & (I_vals > 0)).sum()})")

        for _, row in pd.concat([top_neg.head(6), top_pos.head(6)]).iterrows():
            ax.annotate(row["gene"],
                        (row["core_bivariate_I"], -np.log10(max(row["core_p_value"], 1e-300))),
                        fontsize=5.5, ha="center", va="bottom", fontweight="bold")
        ax.axvline(0, color="gray", ls="--", lw=0.5)
        ax.set_xlabel("Bivariate I (within core)", fontsize=9)
        ax.set_ylabel("-log10(p)", fontsize=9)
        ax.set_title(f"Core volcano ({n_sig} sig genes)", fontsize=10)
        ax.legend(fontsize=7)

        # Panels (0,2), (0,3), (1,0-3): top genes within core, plotted on full UMAP
        X_dense = adata.X.toarray() if sp.issparse(adata.X) else adata.X

        show_genes = pd.concat([top_neg.head(4), top_pos.head(3)])
        for gi, (_, grow) in enumerate(show_genes.iterrows()):
            panel_idx = gi + 2
            ax = fig.add_subplot(gs[panel_idx // 4, panel_idx % 4])
            gname, gid = grow["gene"], grow["gene_id"]
            gidx = _find_gene_idx(adata, gname, gid)
            if gidx is not None:
                expr = X_dense[:, gidx]
                pct = 100 * (expr > 0).mean()
                _plot_gene_umap(
                    ax, umap_full, expr,
                    f"{gname} core_I={grow['core_bivariate_I']:.3f} ({pct:.0f}%)",
                )
            else:
                ax.set_title(f"{gname} (not found)", fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])

        # Hide unused
        for idx in range(2 + len(show_genes), 12):
            r, c = idx // 4, idx % 4
            fig.add_subplot(gs[r, c]).set_visible(False)

        top3_neg = ", ".join(top_neg["gene"].values[:3])
        top3_pos = ", ".join(top_pos["gene"].values[:3])
        sig_label = f"{n_sig} FDR sig" if n_sig > 0 else "top by p-value"
        fig.suptitle(
            f"Module {mod_id} Core Analysis (top 1%/150 cells, n={n_subset}, {sig_label})\n"
            f"Core-negative: {top3_neg}  |  Core-positive: {top3_pos}",
            fontsize=11, fontweight="bold",
        )

        fig_path = os.path.join(core_dir, f"{prefix}_module_{mod_id}_core.png")
        fig.savefig(fig_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        # Print summary
        print(f"    {n_sig} significant genes in core")
        if len(top_neg) > 0:
            print(f"    Top core-negative: "
                  + ", ".join(f"{r['gene']}({r['core_bivariate_I']:.3f})"
                              for _, r in top_neg.head(5).iterrows()))
        if len(top_pos) > 0:
            print(f"    Top core-positive: "
                  + ", ".join(f"{r['gene']}({r['core_bivariate_I']:+.3f})"
                              for _, r in top_pos.head(5).iterrows()))

    print(f"  Core analyses saved in: {core_dir}/")


# -- Batch QC ----------------------------------------------------------------
def compute_batch_qc(module_df, cell_scores, batch_labels):
    """Add batch entropy columns to module_df. Flags batch-dominated modules."""
    unique_batches = np.unique(batch_labels)
    n_batches = len(unique_batches)
    print(f"  Batch analysis: {n_batches} batches")

    entropies, dominants, dominant_fracs = [], [], []
    for _, mrow in module_df.iterrows():
        scores_m = cell_scores[:, int(mrow["module"]) - 1]
        high_mask = scores_m >= np.percentile(scores_m, 70)
        batch_counts = pd.Series(batch_labels[high_mask]).value_counts(normalize=True)
        probs = batch_counts.values
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        max_entropy = np.log(n_batches) if n_batches > 1 else 1.0
        entropies.append(round(entropy / max_entropy, 3))
        dominants.append(batch_counts.index[0])
        dominant_fracs.append(round(batch_counts.iloc[0], 3))

    module_df["batch_entropy"] = entropies
    module_df["dominant_batch"] = dominants
    module_df["dominant_batch_frac"] = dominant_fracs

    flagged = module_df[module_df["dominant_batch_frac"] > 0.6]
    if len(flagged) > 0:
        print(f"  WARNING: {len(flagged)} module(s) may be batch-driven:")
        for _, row in flagged.iterrows():
            print(f"    Module {int(row['module'])}: "
                  f"{row['dominant_batch_frac']:.0%} from batch '{row['dominant_batch']}' "
                  f"(entropy={row['batch_entropy']:.2f})")


# -- Null comparison ----------------------------------------------------------
def run_null_comparison(
    X: np.ndarray,
    jepa_scores: np.ndarray,
    W: sp.csr_matrix,
    obs_n_sig: int,
    obs_max_absI: float,
    module_df: pd.DataFrame,
    n_perms: int = 20,
    cluster_method: str = "leiden",
    module_top_genes: int = None,
    fdr_thresh: float = 0.05,
    module_fdr_thresh: float = 0.05,
    module_min_genes: int = 10,
    leiden_resolution: float = None,
    z_threshold: float = None,
):
    """Shuffle JEPA scores N times and compare observed module I to null distribution.

    Returns dict with null distributions and per-module empirical p-values.
    """
    rng = np.random.default_rng(42)
    n_cells, n_genes = X.shape
    X_z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)

    print(f"  Running {n_perms} JEPA permutations for null comparison ...")
    null_n_sig, null_max_absI, null_max_mod_I, null_n_modules = [], [], [], []

    for pi in range(n_perms):
        jepa_perm = rng.permutation(jepa_scores)
        I_perm, z_perm, _, fdr_perm = bivariate_morans_analytical(X, jepa_perm, W)
        null_n_sig.append(int((fdr_perm < 0.05).sum()))
        null_max_absI.append(float(np.max(np.abs(I_perm))))

        # Module-level: top genes → gene-gene Z → cluster → strongest module I
        sig_mask = fdr_perm < fdr_thresh
        if sig_mask.sum() < 3:
            sig_mask = np.ones(n_genes, dtype=bool)
        sig_idx = np.where(sig_mask)[0]
        if module_top_genes is not None and len(sig_idx) > module_top_genes:
            sig_idx = sig_idx[np.argsort(np.abs(z_perm[sig_idx]))[::-1][:module_top_genes]]
        if len(sig_idx) < 3:
            null_max_mod_I.append(0.0); null_n_modules.append(0); continue

        X_z_sig = X_z[:, sig_idx]
        eg2 = compute_conditional_eg2(X_z_sig, W)
        Z_gg = compute_gene_gene_z(X_z_sig, W, eg2)
        if cluster_method == "upgma":
            labels = discover_modules_upgma(Z_gg, min_gene_threshold=module_min_genes,
                                            fdr_threshold=module_fdr_thresh, z_threshold=z_threshold)
        else:
            labels = discover_modules_leiden(Z_gg, z_threshold=z_threshold,
                                             fdr_threshold=module_fdr_thresh, resolution=leiden_resolution)

        Wy = np.asarray(W.dot(_standardize(jepa_perm))).ravel()
        best_mod_I, n_mods = 0.0, 0
        for cid in set(labels):
            if cid == -1 or (labels == cid).sum() < 3:
                continue
            n_mods += 1
            mod_z = _standardize(X_z[:, sig_idx[labels == cid]].mean(axis=1))
            I_mod = (mod_z @ Wy) / n_cells
            if abs(I_mod) > abs(best_mod_I):
                best_mod_I = I_mod
        null_max_mod_I.append(float(best_mod_I))
        null_n_modules.append(n_mods)

        if (pi + 1) % 5 == 0:
            print(f"    Permutation {pi + 1}/{n_perms} done")

    null_n_sig = np.array(null_n_sig)
    null_max_absI = np.array(null_max_absI)
    null_max_mod_I = np.array(null_max_mod_I)
    null_n_modules = np.array(null_n_modules)

    mod_null_pvals = [
        round((np.sum(np.abs(null_max_mod_I) >= abs(r["bivariate_I"])) + 1) / (n_perms + 1), 4)
        for _, r in module_df.iterrows()
    ]

    print(f"\n  NULL COMPARISON ({n_perms} permutations):")
    print(f"    Gene-level: observed {obs_n_sig} sig genes, null {null_n_sig.mean():.1f} ± {null_n_sig.std():.1f} (max: {null_n_sig.max()})")
    print(f"    Max |I|:    observed {obs_max_absI:.4f}, null {null_max_absI.mean():.4f} ± {null_max_absI.std():.4f}")
    print(f"    Modules:    observed {len(module_df)}, null {null_n_modules.mean():.1f} ± {null_n_modules.std():.1f}")
    for i, (_, mrow) in enumerate(module_df.iterrows()):
        n_ext = int(np.sum(np.abs(null_max_mod_I) >= abs(mrow["bivariate_I"])))
        tag = "REAL" if mod_null_pvals[i] < 0.05 else "SUSPECT"
        print(f"    Module {int(mrow['module'])}: I={mrow['bivariate_I']:+.4f}, "
              f"p_null={mod_null_pvals[i]:.2f} ({n_ext}/{n_perms} perms as extreme) ← {tag}")

    return dict(null_n_sig=null_n_sig, null_max_absI=null_max_absI,
                null_max_mod_I=null_max_mod_I, null_n_modules=null_n_modules,
                mod_null_pvals=mod_null_pvals)


# -- CLI ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Bivariate Moran's I: gene-JEPA spatial autocorrelation"
    )
    p.add_argument("--adata", required=True)
    p.add_argument("--cell-type", default=None)
    p.add_argument("--cell-state", default=None)
    p.add_argument("--cell-type-col", default=CELL_TYPE_KEY)
    p.add_argument("--cell-state-col", default="cell_state")
    p.add_argument("--k", type=int, default=15, help="KNN neighbors (default 15)")
    p.add_argument("--neighborhood-factor", type=int, default=3,
                   help="Gaussian kernel bandwidth factor (default 3)")
    p.add_argument("--embed-key", default=SCJEPA_PROJ_KEY)
    p.add_argument("--jepa-col", default=JEPA_COL)
    p.add_argument("--jepa-transform", choices=["raw", "logistic"], default="raw",
                   help="Transform JEPA scores before bivariate analysis. "
                        "logistic: sigmoid squash around percentile cutoff")
    p.add_argument("--logistic-percentile", type=float, default=5,
                   help="Cutoff percentile for logistic transform (default 5)")
    p.add_argument("--logistic-steepness", type=float, default=2,
                   help="Steepness of logistic transform (default 2)")
    p.add_argument("--max-cells", type=int, default=50000)
    p.add_argument("--min-expr-frac", type=float, default=MIN_EXPR_FRAC)
    p.add_argument("--fdr-thresh", type=float, default=0.05,
                   help="FDR threshold for genes entering module discovery")

    # Module discovery
    p.add_argument("--cluster-method", choices=["leiden", "upgma"], default="leiden")
    p.add_argument("--module-mode", choices=["standard", "autocorrelation", "jepa_coupling"],
                   default="standard",
                   help="standard=bivariate with JEPA, autocorrelation=pure Hotspot (no JEPA), "
                        "jepa_coupling=custom JEPA coupling mode")
    p.add_argument("--module-top-genes", type=int, default=None,
                   help="Restrict module input to top N genes by |Z|")
    p.add_argument("--module-min-genes", type=int, default=10,
                   help="Min genes per module for UPGMA (default 10)")
    p.add_argument("--module-fdr-thresh", type=float, default=0.05,
                   help="FDR threshold for gene-gene Z cutoff")
    p.add_argument("--z-thresh", type=float, default=None,
                   help="Direct Z-score threshold for module edges (overrides FDR-based)")
    p.add_argument("--leiden-resolution", type=float, default=None,
                   help="Leiden resolution (default: None = ModularityVertexPartition; "
                        "set >1 for finer modules, e.g. 2.0)")

    # Condition analysis
    p.add_argument("--condition-col", default=None)
    p.add_argument("--condition-val", default=None)
    p.add_argument("--condition-label", default=None)

    # Null comparison
    p.add_argument("--null-perms", type=int, default=20,
                   help="Number of JEPA permutations for null comparison (0 to skip, default 20)")

    # Output
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prefix", default="bivar_morans")

    return p.parse_args()


# -- Main ---------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load & subset
    print(f"Loading {args.adata} ...")
    adata = sc.read_h5ad(args.adata)
    print(f"  Full dataset: {adata.shape[0]:,} cells, {adata.shape[1]:,} genes")

    title_parts = []

    if args.cell_type:
        mask = adata.obs[args.cell_type_col] == args.cell_type
        adata = adata[mask].copy()
        print(f"  Subset to cell type '{args.cell_type}': {adata.shape[0]:,} cells")
        title_parts.append(f"Cell type: {args.cell_type}")

    if args.cell_state:
        if args.cell_state_col not in adata.obs.columns:
            raise ValueError(
                f"Cell state column '{args.cell_state_col}' not in adata.obs. "
                f"Available: {list(adata.obs.columns)}"
            )
        mask = adata.obs[args.cell_state_col] == args.cell_state
        adata = adata[mask].copy()
        print(f"  Subset to cell state '{args.cell_state}': {adata.shape[0]:,} cells")
        title_parts.append(f"Cell state: {args.cell_state}")

    if adata.shape[0] < 50:
        raise ValueError(f"Too few cells ({adata.shape[0]}). Need at least 50.")

    is_autocorr = args.module_mode == "autocorrelation"

    if not is_autocorr:
        if args.jepa_col not in adata.obs.columns:
            raise ValueError(f"'{args.jepa_col}' not in adata.obs.")
    if args.embed_key not in adata.obsm:
        raise ValueError(f"'{args.embed_key}' not in adata.obsm.")

    # Subsample
    if adata.shape[0] > args.max_cells:
        print(f"  Subsampling {adata.shape[0]:,} -> {args.max_cells:,} cells")
        rng = np.random.default_rng(42)
        idx = rng.choice(adata.shape[0], args.max_cells, replace=False)
        adata = adata[idx].copy()

    # Normalize only if data looks like raw counts (max >> 10 means not log-transformed)
    X_check = adata.X
    if sp.issparse(X_check):
        data_max = X_check.data.max() if X_check.nnz > 0 else 0
    else:
        data_max = X_check.max()
    if data_max > 20:
        print(f"Normalizing expression (max={data_max:.1f}, looks like raw counts) ...")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    else:
        print(f"Skipping normalization (max={data_max:.2f}, data appears already log-normalized)")

    # Gene filtering
    X = adata.X
    if sp.issparse(X):
        X = X.toarray()
    X = X.astype(np.float64)

    expr_frac = (X > 0).mean(axis=0)
    keep = expr_frac >= args.min_expr_frac
    X_filt = X[:, keep]
    gene_ids = adata.var_names[keep].values

    # Resolve gene names
    name_col = None
    for col in ["gene_name-new", "gene_name", "gene_symbol", "feature_name"]:
        if col in adata.var.columns:
            name_col = col
            break
    if name_col:
        gene_names = adata.var[name_col].values[keep]
    else:
        mapped_path = os.path.join(os.path.dirname(__file__), "..", "mapped_genes.csv")
        if not os.path.exists(mapped_path):
            mapped_path = "mapped_genes.csv"
        ensg_to_sym = {}
        if os.path.exists(mapped_path):
            mg = pd.read_csv(mapped_path)
            for _, row in mg.iterrows():
                sym = str(row.get("Symbol", ""))
                if sym and sym not in ("NOT_FOUND", "nan", ""):
                    ensg_to_sym[str(row["ENSG_ID"])] = sym
            print(f"  Loaded {len(ensg_to_sym)} ENSG->symbol mappings from {mapped_path}")
        gene_names = np.array([ensg_to_sym.get(g, g) for g in gene_ids])

    print(f"  {keep.sum()} genes pass >={args.min_expr_frac:.0%} expression filter")

    if is_autocorr:
        jepa_scores = np.zeros(adata.shape[0])  # placeholder, not used
        print("  Autocorrelation mode: JEPA score not used")
    else:
        jepa_scores = adata.obs[args.jepa_col].values.astype(np.float64)
        print(f"  JEPA score range: [{jepa_scores.min():.1f}, {jepa_scores.max():.1f}], "
              f"mean={jepa_scores.mean():.1f}")

        if args.jepa_transform == "logistic":
            cutoff = np.percentile(jepa_scores, args.logistic_percentile)
            # Normalize to unit std before applying steepness
            std = jepa_scores.std()
            if std < 1e-12:
                std = 1.0
            jepa_scores = 1.0 / (1.0 + np.exp(-args.logistic_steepness * (jepa_scores - cutoff) / std))
            print(f"  Logistic transform: cutoff=p{args.logistic_percentile:.0f} ({cutoff:.1f}), "
                  f"steepness={args.logistic_steepness}, "
                  f"new range=[{jepa_scores.min():.3f}, {jepa_scores.max():.3f}]")

    # Build graph
    print(f"Building Gaussian KNN graph (k={args.k}, "
          f"neighborhood_factor={args.neighborhood_factor}) ...")
    W = build_gaussian_knn(adata, args.embed_key, args.k, args.neighborhood_factor)

    # UMAP
    print("Computing UMAP ...")
    sc.tl.umap(adata)

    # Per-gene scores
    if is_autocorr:
        print("Computing univariate Moran's I (autocorrelation, analytical Z-scores) ...")
        observed_I, z_scores, p_values, fdr = univariate_morans_analytical(X_filt, W)
    else:
        print("Computing bivariate Moran's I (analytical Z-scores) ...")
        observed_I, z_scores, p_values, fdr = bivariate_morans_analytical(
            X_filt, jepa_scores, W,
        )

    gene_df = pd.DataFrame({
        "gene_id": gene_ids,
        "gene": gene_names,
        "bivariate_I": observed_I,
        "z_score": z_scores,
        "p_value": p_values,
        "fdr_bh": fdr,
        "expr_frac": expr_frac[keep],
    }).sort_values("bivariate_I")

    csv_path = os.path.join(args.output_dir, f"{args.prefix}_gene_scores.csv")
    gene_df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"  Gene scores saved: {csv_path}")

    # Module discovery
    mode_label = args.module_mode
    if args.module_mode == "jepa_coupling":
        mode_label = "jepa_coupling (custom, not Hotspot)"
    elif is_autocorr:
        mode_label = "autocorrelation (pure Hotspot, no JEPA)"
    print(f"Discovering spatial gene modules "
          f"(mode={mode_label}, cluster={args.cluster_method}) ...")

    # For autocorrelation mode, use "standard" gene-gene co-expression for modules
    # (the only difference is gene selection: by autocorrelation Z, not bivariate Z)
    module_mode_for_discovery = "standard" if is_autocorr else args.module_mode

    module_df, gene_membership_df, cell_scores, module_internals = discover_modules(
        X_filt, jepa_scores, W, gene_names, gene_ids,
        gene_bivar_I=observed_I,
        gene_z=z_scores,
        gene_fdr=fdr,
        cluster_method=args.cluster_method,
        module_mode=module_mode_for_discovery,
        module_top_genes=args.module_top_genes,
        z_threshold=args.z_thresh,
        fdr_thresh=args.fdr_thresh,
        module_fdr_thresh=args.module_fdr_thresh,
        min_module_size=3,
        module_min_genes=args.module_min_genes,
        leiden_resolution=args.leiden_resolution,
    )

    # Batch analysis per module
    from config import BATCH_KEY
    if BATCH_KEY in adata.obs.columns:
        compute_batch_qc(module_df, cell_scores, adata.obs[BATCH_KEY].values)
    else:
        print(f"  No '{BATCH_KEY}' column in obs — skipping batch analysis")

    mod_csv = os.path.join(args.output_dir, f"{args.prefix}_modules.csv")
    module_df.to_csv(mod_csv, index=False, float_format="%.6f")
    print(f"  Module summary saved: {mod_csv}")

    members_csv = os.path.join(args.output_dir, f"{args.prefix}_module_members.csv")
    gene_membership_df.to_csv(members_csv, index=False, float_format="%.6f")
    print(f"  Gene membership saved: {members_csv}")

    # Null comparison (permuted JEPA)
    null_info = None
    if not is_autocorr and args.null_perms > 0 and len(module_df) > 0:
        null_info = run_null_comparison(
            X_filt, jepa_scores, W,
            obs_n_sig=int((fdr < 0.05).sum()),
            obs_max_absI=float(np.max(np.abs(observed_I))),
            module_df=module_df,
            n_perms=args.null_perms,
            cluster_method=args.cluster_method,
            module_top_genes=args.module_top_genes,
            fdr_thresh=args.fdr_thresh,
            module_fdr_thresh=args.module_fdr_thresh,
            module_min_genes=args.module_min_genes,
            leiden_resolution=args.leiden_resolution,
            z_threshold=args.z_thresh,
        )
        # Add null p-values to module_df
        module_df["null_pval"] = null_info["mod_null_pvals"]

        # Re-save module CSV with null p-values
        module_df.to_csv(mod_csv, index=False, float_format="%.6f")

    # Condition analysis (optional)
    cond_info = None
    cond_binary = None
    cond_label = ""
    if args.condition_col:
        if args.condition_col not in adata.obs.columns:
            raise ValueError(
                f"Condition column '{args.condition_col}' not in adata.obs.")
        if args.condition_val is None:
            raise ValueError("--condition-val is required when --condition-col is set")
        cond_label = args.condition_label or args.condition_val
        cond_binary = (adata.obs[args.condition_col] == args.condition_val).values.astype(np.float64)
        n_pos = int(cond_binary.sum())
        n_neg = int((cond_binary == 0).sum())
        print(f"\n  Condition: {cond_label} ({args.condition_col} == '{args.condition_val}')")
        print(f"    {n_pos} positive, {n_neg} negative ({n_pos / len(cond_binary):.1%})")

        cond_info = analyze_condition(
            jepa_scores, cond_binary, cell_scores, module_df,
        )
        title_parts.append(f"Condition: {cond_label}")

        cond_csv = os.path.join(args.output_dir, f"{args.prefix}_condition_quantiles.csv")
        cond_info["quantile_df"].to_csv(cond_csv, index=False, float_format="%.6f")
        print(f"  Condition quantile enrichment saved: {cond_csv}")

        cond_mod_csv = os.path.join(args.output_dir, f"{args.prefix}_condition_modules.csv")
        cond_info["module_cond_df"].to_csv(cond_mod_csv, index=False, float_format="%.6f")
        print(f"  Condition module enrichment saved: {cond_mod_csv}")

    # Plot
    print("Generating figures ...")
    fig_path = os.path.join(args.output_dir, f"{args.prefix}_figure.png")
    title_suffix = ", ".join(title_parts) if title_parts else ""
    plot_results(
        adata, gene_df, module_df, cell_scores,
        jepa_scores, fig_path,
        W_analysis=W,
        title_suffix=title_suffix,
        cond_info=cond_info,
        cond_binary=cond_binary,
        cond_label=cond_label,
        module_mode=args.module_mode,
    )

    # Per-module UMAPs
    if len(module_df) > 0:
        print("Generating per-module UMAP panels ...")
        plot_module_umaps(
            adata, module_df, gene_membership_df, cell_scores,
            args.output_dir, args.prefix,
            jepa_scores=jepa_scores,
        )

    # Publication module overview
    if len(module_df) > 0:
        print("Generating module overview figure ...")
        plot_module_overview(
            adata, module_df, cell_scores,
            module_internals, args.output_dir, args.prefix,
            title_suffix=title_suffix,
        )

    # Module core drill-down (re-run bivariate I within each module's top cells)
    if len(module_df) > 0 and not is_autocorr:
        print("\nModule core analysis (bivariate I within top 1% or 150 cells) ...")
        analyze_module_cores(
            adata, X_filt, gene_names, gene_ids, jepa_scores,
            cell_scores, module_df, gene_membership_df, args.embed_key,
            args.output_dir, args.prefix,
            k=args.k, neighborhood_factor=args.neighborhood_factor,
        )

    # Print summary
    print("\n" + "=" * 78)
    summary_title = "AUTOCORRELATION SUMMARY" if is_autocorr else "BIVARIATE MORAN'S I SUMMARY"
    print(summary_title)
    print("=" * 78)

    n_sig = (fdr < 0.05).sum()
    n_sig_neg = ((fdr < 0.05) & (observed_I < 0)).sum()
    n_sig_pos = ((fdr < 0.05) & (observed_I > 0)).sum()
    print(f"\n  Significant genes (FDR < 0.05): {n_sig} / {len(gene_df)}")
    if is_autocorr:
        print(f"    Positive I (spatially autocorrelated): {n_sig_pos}")
    else:
        print(f"    Negative I (co-locate with low JEPA): {n_sig_neg}")
        print(f"    Positive I (co-locate with high JEPA): {n_sig_pos}")

    if is_autocorr:
        print("\n  Top 15 genes by autocorrelation I:")
        for _, row in gene_df.tail(15).iloc[::-1].iterrows():
            sig_str = "*" if row["fdr_bh"] < 0.05 else " "
            print(f"    {sig_str} {row['gene']:20s}  I={row['bivariate_I']:+.4f}  "
                  f"z={row['z_score']:+.1f}  FDR={row['fdr_bh']:.1e}")
    else:
        print("\n  Top 15 genes - negative I (spatially coupled to low JEPA):")
        for _, row in gene_df.head(15).iterrows():
            sig_str = "*" if row["fdr_bh"] < 0.05 else " "
            print(f"    {sig_str} {row['gene']:20s}  I={row['bivariate_I']:+.4f}  "
                  f"z={row['z_score']:+.1f}  FDR={row['fdr_bh']:.1e}")

        print("\n  Top 15 genes - positive I (spatially coupled to high JEPA):")
        for _, row in gene_df.tail(15).iloc[::-1].iterrows():
            sig_str = "*" if row["fdr_bh"] < 0.05 else " "
            print(f"    {sig_str} {row['gene']:20s}  I={row['bivariate_I']:+.4f}  "
                  f"z={row['z_score']:+.1f}  FDR={row['fdr_bh']:.1e}")

    print(f"\n  Spatial gene modules (mode={args.module_mode}, "
          f"cluster={args.cluster_method}):")
    for _, row in module_df.iterrows():
        top3 = ", ".join(row["top_genes"].split(" | ")[:4])
        extra = ""
        if "null_pval" in module_df.columns:
            p = row["null_pval"]
            tag = "REAL" if p < 0.05 else "SUSPECT"
            extra += f"  p_null={p:.2f} [{tag}]"
        if "dominant_batch_frac" in module_df.columns:
            frac = row["dominant_batch_frac"]
            if frac > 0.6:
                extra += f"  !! batch '{row['dominant_batch']}' = {frac:.0%}"
            else:
                extra += f"  (entropy={row['batch_entropy']:.2f})"
        print(f"    Module {int(row['module']):2d}  I={row['bivariate_I']:+.4f}  "
              f"({int(row['n_genes'])} genes)  [{top3}]{extra}")

    if cond_info is not None:
        print(f"\n  Condition: {cond_label}")
        print(f"    Spearman(JEPA score, {cond_label}): "
              f"rho={cond_info['spearman_rho']:+.3f}, p={cond_info['spearman_p']:.1e}")
        print(f"\n    {cond_label} fraction per JEPA quantile:")
        for _, row in cond_info["quantile_df"].iterrows():
            bar = "\u2588" * int(row["enrichment"] * 10)
            print(f"      Bin {int(row['bin'])} {row['score_range']:>22s}  "
                  f"frac={row['condition_frac']:.3f}  enrichment={row['enrichment']:.2f}x  {bar}")
        print(f"\n    Module {cond_label} enrichment (top-30% module cells):")
        for _, row in cond_info["module_cond_df"].sort_values("bivariate_I").iterrows():
            sig_str = "*" if row["fisher_p"] < 0.05 else " "
            print(f"      {sig_str} Module {int(row['module']):2d}  OR={row['odds_ratio']:.2f}  "
                  f"p={row['fisher_p']:.1e}  "
                  f"(high={row['cond_frac_high']:.1%}, low={row['cond_frac_low']:.1%})")

    print()


if __name__ == "__main__":
    main()

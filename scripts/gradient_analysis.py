#!/usr/bin/env python3
"""
Gradient-descent pit-finding for biological substate discovery.

Algorithm:
  1. Build cosine KNN subgraph on bottom GRAPH_PCT% JEPA cells (excludes bulk).
  2. From each cell in the bottom SEED_START% (of all cells), follow KNN edges
     to strictly lower-JEPA neighbors until no lower neighbor exists.
     → Each path converges to a local JEPA minimum ("pit bottom").
  3. Group cells by their pit bottom.  Pits with < MIN_PIT seeds are dropped
     (filters isolated contamination that forms singleton pits).
  4. BFS expansion from surviving pits into the rest of the subgraph (majority vote).
     Expansion is bounded by the GRAPH_PCT% threshold — never reaches bulk.
  5. For each cluster (top candidates by std_jepa, n >= 200):
       - Spearman(gene, JEPA) within cluster → ranked gradient genes.
       - Sliding-window stability_curves → stab_score; skip if > STAB_MAX.
       - plot_gradient: 12-panel figure.

Usage:
    python scripts/gradient_analysis.py mdm
    python scripts/gradient_analysis.py cd4
"""
import sys, os, argparse, warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse, stats
from scipy.ndimage import uniform_filter1d
from sklearn.neighbors import NearestNeighbors
from sklearn.mixture import GaussianMixture

import os as _os

def _root_path(*parts):
    root = _os.environ.get("PROJECT_ROOT")
    if root is None:
        raise RuntimeError("Set PROJECT_ROOT env var. See README.md.")
    return _os.path.join(root, *parts)


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# ── Fixed global constants ────────────────────────────────────────────────────
# TODO: Based on autocorrelation analysis (figures/autocorrelation_combined/):
#   - Widen GRAPH_PCT from 10 → 20 (bin_1 at 10-20% is also structured)
#   - Symmetrize KNN graph (union: edge if i→j OR j→i) for consistency
#     with autocorrelation analysis and more stable neighborhoods
EMB_KEY     = "X_scjepa_proj"
JEPA_COL    = "jepa_score"
K                = 10    # KNN neighbours
GRAPH_PCT        = 10    # subgraph: bottom GRAPH_PCT% JEPA cells (excludes bulk)
SEED_START       = 0.5     # gradient descent starts from bottom SEED_START% of all cells
MIN_PIT_FRAC     = 0.05  # min fraction of seeds that must converge to same pit (data-adaptive)
DIST_PCT_TIGHT   = 10    # KNN edge dist percentile for pit-finding (tight)
DIST_PCT_EXPAND  = 10    # KNN edge dist percentile for core cluster BFS expansion
DIST_PCT_GRAD    = 20    # KNN edge dist percentile for gradient-analysis zone (wider, Spearman only)
SCORE_SMOOTH_ITER = 1    # KNN-graph smoothing iterations on JEPA scores before pit-finding
                         # merges shallow noise bumps within same cluster → fewer spurious pits
PROM_SIGMA       = 0.3   # prominence threshold for post-hoc pit merging (sigma × score_std)
STAB_MAX    = 3.0   # mean CV of local ρ(gene,JEPA); above = unstable, skip
N_TOP_GENES = 20    # gradient genes per direction
SMOOTH_WIN  = 10    # rolling window (cells) for expression line plots
EDGE_PCT    = 10    # % of cells used to define geometric gradient axis

# ── Dataset profiles ──────────────────────────────────────────────────────────
PROFILES = {
    "mdm": dict(
        adata_path        = _root_path("figures/hlca_monocyte_normal_ipf/adata_with_embeddings_clean.h5ad"),
        cell_type         = "Monocyte-derived Mph",
        out_dir           = _root_path("figures/hlca_monocyte_normal_ipf/gradient_analysis"),
        out_prefix        = "mdm",
        condition_col     = "disease",
        condition_val     = "pulmonary fibrosis",
        condition_label   = "IPF",
        score_smooth_iter = 1,
    ),
    "cd4": dict(
        adata_path        = _root_path("figures/hlca_lymphoid_normal_ipf/adata_with_embeddings_clean.h5ad"),
        cell_type         = "CD4 T cells",
        out_dir           = _root_path("figures/hlca_lymphoid_normal_ipf/cd4_gradient_analysis"),
        out_prefix        = "cd4",
        condition_col     = "disease",
        condition_val     = "pulmonary fibrosis",
        condition_label   = "IPF",
        score_smooth_iter = 1,
    ),
}


# ── Utility ───────────────────────────────────────────────────────────────────
def get_X(adata):
    """Return expression matrix as dense float32 — already log1p-normalised."""
    X = adata.X
    if sparse.issparse(X):
        return X.toarray().astype(np.float32)
    return np.asarray(X, dtype=np.float32)


def smooth(arr, win):
    return uniform_filter1d(arr.astype(float), size=win, mode="nearest")


def split_heterogeneous_clusters(labels_full, labels_full_grad, embs, scores,
                                 threshold=10, max_split_rho=0.5):
    """
    For each cluster whose GMM delta_BIC/n > threshold, split it — unless the
    GMM assignment is just following the JEPA gradient (|ρ(sub_label, jepa)| >
    max_split_rho), which indicates a continuous gradient rather than two
    distinct populations.

    Returns updated (labels_full, labels_full_grad, n_clusters).
    """
    unique   = sorted(set(labels_full[labels_full >= 0]))
    new_l    = labels_full.copy()
    new_lg   = labels_full_grad.copy()
    next_id  = max(unique) + 1
    n_splits = 0

    for cl in unique:
        m_core = labels_full == cl
        delta_bic, sub_labels = check_cluster_heterogeneity(embs[m_core])
        if delta_bic <= threshold:
            continue

        # Guard: skip if the split just follows the JEPA gradient
        rho = abs(float(stats.spearmanr(sub_labels.astype(float), scores[m_core])[0]))
        if rho > max_split_rho:
            print(f"  Cluster {cl}: delta_BIC/n={delta_bic:.1f} but gradient-only split "
                  f"(|ρ_JEPA|={rho:.2f}) — skipping")
            continue

        core_idx = np.where(m_core)[0]
        c0 = embs[core_idx[sub_labels == 0]].mean(0)
        c1 = embs[core_idx[sub_labels == 1]].mean(0)

        # Split core: sub 0 keeps cl, sub 1 gets next_id
        new_l[core_idx[sub_labels == 1]] = next_id

        # Split grad-zone fringe: nearest centroid
        m_fringe = (labels_full_grad == cl) & (~m_core)
        if m_fringe.any():
            fi = np.where(m_fringe)[0]
            d0 = np.linalg.norm(embs[fi] - c0, axis=1)
            d1 = np.linalg.norm(embs[fi] - c1, axis=1)
            new_lg[fi[d1 < d0]] = next_id

        n0 = int((sub_labels == 0).sum())
        n1 = int((sub_labels == 1).sum())
        print(f"  Split cluster {cl}: delta_BIC/n={delta_bic:.1f}, |ρ_JEPA|={rho:.2f} "
              f"→ {cl} (n={n0}) + {next_id} (n={n1})")
        next_id += 1
        n_splits += 1

    # Renumber consecutively
    unique_new = sorted(set(new_l[new_l >= 0]))
    remap = {old: new for new, old in enumerate(unique_new)}
    out  = new_l.copy()
    outg = new_lg.copy()
    for old, new_id in remap.items():
        out[new_l  == old] = new_id
        outg[new_lg == old] = new_id

    print(f"  {n_splits} cluster(s) split → {len(unique_new)} total clusters")
    return out, outg, len(unique_new)


def check_cluster_heterogeneity(emb_cl, random_state=42):
    """
    Check whether a cluster contains multiple sub-populations via GMM BIC comparison.

    Fits GMM(k=1) and GMM(k=2) on the JEPA embeddings and returns
    delta_BIC = BIC(k=1) - BIC(k=2).  Positive = k=2 fits better.
    BIC penalises the extra parameters of k=2, so a large positive delta
    means the two-component model is genuinely justified.

    Returns
    -------
    delta_bic  : float  BIC(k=1) - BIC(k=2); larger = more heterogeneous
    sub_labels : (n,) int  0/1 GMM component assignments

    Interpretation (per-cell, n-normalised)
    --------------
    < 0  : single Gaussian is preferred — homogeneous
    0–10 : weak evidence for two components
    > 10 : clear two-population structure — consider splitting
    """
    n_cells = len(emb_cl)
    if n_cells < 20:
        return 0.0, np.zeros(n_cells, dtype=int)

    gmm1 = GaussianMixture(n_components=1, covariance_type="diag",
                            random_state=random_state)
    gmm2 = GaussianMixture(n_components=2, covariance_type="diag",
                            n_init=5, random_state=random_state)
    gmm1.fit(emb_cl)
    gmm2.fit(emb_cl)

    delta_bic  = float(gmm1.bic(emb_cl) - gmm2.bic(emb_cl)) / n_cells
    sub_labels = gmm2.predict(emb_cl)

    if len(np.unique(sub_labels)) < 2:
        return 0.0, sub_labels

    return delta_bic, sub_labels


# ── Pit-finding via gradient descent on KNN graph ─────────────────────────────
def build_knn_idx(embs, k):
    """
    Build cosine KNN, return (idx, dists) both shape (n, k).
    Uses unit-normalised embeddings + euclidean (= cosine metric for unit vecs).
    dists are euclidean on unit-normalised vecs: d=0 identical, d=2 opposite.
    """
    n = len(embs)
    k_eff = min(k, n - 1)
    norms  = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_n = embs / np.where(norms > 0, norms, 1.0)
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean",
                            algorithm="ball_tree").fit(embs_n)
    dists, idx = nbrs.kneighbors(embs_n)
    return idx[:, 1:], dists[:, 1:]   # (n, k_eff), self excluded


def smooth_scores_knn(scores, knn_idx, knn_dists, n_iter, max_dist):
    """
    Smooth JEPA scores on the KNN graph: replace each cell's score with the
    mean of itself + close neighbours (dist <= max_dist).
    n_iter passes. Merges shallow noise bumps → fewer spurious pits.
    Returns smoothed scores (original scores unchanged).
    """
    s = scores.copy().astype(np.float64)
    for _ in range(n_iter):
        s_new = s.copy()
        for i in range(len(s)):
            close = knn_dists[i] <= max_dist
            nbrs  = knn_idx[i][close]
            if len(nbrs) > 0:
                s_new[i] = np.mean(np.concatenate([[s[i]], s[nbrs]]))
        s = s_new
    return s.astype(np.float32)


def gradient_descent_pits(scores, knn_idx, knn_dists, seed_mask, min_pit, max_dist):
    """
    From each seed cell follow KNN edges to strictly lower-JEPA neighbours
    until no lower neighbour exists (local minimum = pit bottom).

    Only follows edges where distance <= max_dist (prevents jumping across the space).
    Multiple seeds converging to the same pit bottom form one cluster.
    Pits with fewer than min_pit seeds are discarded (filters contamination).

    Returns
    -------
    labels   : (n,) int; -1 = unassigned, >= 0 = pit id  (only seed cells labelled)
    n_pits   : number of surviving pits
    """
    from collections import defaultdict
    n = len(scores)
    seed_idx = np.where(seed_mask)[0]
    pit_of = {}

    for i in seed_idx:
        current = int(i)
        visited = {current}
        while True:
            nbrs  = knn_idx[current]
            dists = knn_dists[current]
            # Only follow close neighbours
            reachable = dists <= max_dist
            lower = nbrs[reachable & (scores[nbrs] < scores[current])]
            if len(lower) == 0:
                break                          # local minimum found
            nxt = int(lower[np.argmin(scores[lower])])
            if nxt in visited:
                break                          # cycle protection
            visited.add(nxt)
            current = nxt
        pit_of[int(i)] = current

    # Group by pit bottom, filter small pits
    pit_groups = defaultdict(list)
    for seed, pit in pit_of.items():
        pit_groups[pit].append(seed)

    labels = np.full(n, -1, dtype=int)
    pit_id = 0
    n_small = 0
    pit_bottom_map = {}  # pit_id → cell index of pit bottom
    for pit_bottom, members in pit_groups.items():
        if len(members) < min_pit:
            n_small += 1
            continue
        for m in members:
            labels[m] = pit_id
        labels[pit_bottom] = pit_id    # ensure pit bottom itself is labelled
        pit_bottom_map[pit_id] = pit_bottom
        pit_id += 1

    print(f"  Gradient descent → {len(pit_groups)} pits total, "
          f"{pit_id} survive (>= {min_pit} seeds), {n_small} discarded")
    return labels, pit_id, pit_bottom_map


def merge_pits_by_prominence(scores, knn_idx, knn_dists, labels_in, pit_bottom_map, max_dist, prom_thresh):
    """
    Iteratively merge the lowest-prominence adjacent pit pair until all remaining
    pairs exceed prom_thresh.

    prominence(B relative to A) = saddle_score(A,B) - scores[pit_bottom_B]
    where saddle_score(A,B) = min over cross-boundary edges of max(scores[i], scores[j])
    (the lowest "pass" between two basins — higher score = less aberrant = ridge top).

    Shallower pit (higher pit_bottom score) is merged into the deeper one.
    """
    labels = labels_in.copy()
    pit_bottoms = dict(pit_bottom_map)
    n_merged = 0

    while True:
        unique_labels = sorted(set(labels[labels >= 0]))
        if len(unique_labels) <= 1:
            break

        # Compute saddle score for each adjacent pair
        saddle = {}
        for i in range(len(labels)):
            if labels[i] < 0:
                continue
            close = knn_dists[i] <= max_dist
            for j in knn_idx[i][close]:
                if labels[j] >= 0 and labels[j] != labels[i]:
                    pair = (min(int(labels[i]), int(labels[j])),
                            max(int(labels[i]), int(labels[j])))
                    s = max(float(scores[i]), float(scores[j]))
                    if pair not in saddle or s < saddle[pair]:
                        saddle[pair] = s

        if not saddle:
            break

        # Find the lowest-prominence adjacent pair
        best_prom = prom_thresh
        best_merge = None
        for (a, b), saddle_score in saddle.items():
            score_a = float(scores[pit_bottoms[a]])
            score_b = float(scores[pit_bottoms[b]])
            if score_a <= score_b:          # a is deeper
                deeper, shallower = a, b
                prom = saddle_score - score_b
            else:
                deeper, shallower = b, a
                prom = saddle_score - score_a
            if prom < best_prom:
                best_prom = prom
                best_merge = (shallower, deeper)

        if best_merge is None:
            break

        shallower, deeper = best_merge
        labels[labels == shallower] = deeper
        pit_bottoms.pop(shallower)
        n_merged += 1
        print(f"  Merge pit {shallower}→{deeper}  prominence={best_prom:.1f} < {prom_thresh:.1f}")

    # Relabel consecutively
    unique = sorted(set(labels[labels >= 0]))
    remap = {old: new for new, old in enumerate(unique)}
    out = labels.copy()
    for old, new in remap.items():
        out[labels == old] = new
    n_pits = len(unique)
    print(f"  Prominence merging: {n_merged} merges → {n_pits} pits remain")
    return out, n_pits


def pit_expand(labels, knn_idx, knn_dists, max_dist, max_passes=None):
    """
    BFS expansion: assign unassigned subgraph cells to the majority label
    among their already-labelled KNN neighbours within max_dist.
    Cells whose nearest labelled neighbour is too far are left unassigned (-1).
    Bounded by the subgraph (callers pass only subgraph cells).
    max_passes: if set, stop after this many BFS passes (1 = single-hop shell only).
    """
    labels = labels.copy()
    n_passes = 0
    while True:
        changed    = False
        candidates = np.where(labels == -1)[0]
        for i in candidates:
            nbrs     = knn_idx[i]
            dists    = knn_dists[i]
            close    = dists <= max_dist
            nbr_labs = labels[nbrs[close]]
            valid    = nbr_labs >= 0
            if not valid.any():
                continue
            best = int(np.bincount(nbr_labs[valid]).argmax())
            labels[i] = best
            changed   = True
        n_passes += 1
        if not changed:
            break
        if max_passes is not None and n_passes >= max_passes:
            break
    n_assigned = int((labels >= 0).sum())
    n_total    = len(labels)
    print(f"  Pit expansion converged in {n_passes} passes  "
          f"(assigned={n_assigned:,} / {n_total:,})")
    return labels


# ── Gradient analysis ─────────────────────────────────────────────────────────
def spearman_all_genes(expr, jepa):
    """
    Exact Spearman ρ between jepa and every gene column of expr.
    Uses rank-then-Pearson identity. Returns (n_genes,).
    """
    n  = len(jepa)
    jr = stats.rankdata(jepa).astype(float)
    jr = (jr - jr.mean()) / (jr.std() + 1e-8)
    gr = stats.rankdata(expr, axis=0).astype(float)
    gr = (gr - gr.mean(0, keepdims=True)) / (gr.std(0, keepdims=True) + 1e-8)
    return (jr @ gr) / n


def stability_curves(X_ord, jepa_ord, gene_idx, win=200, step=50):
    """
    Sliding-window local Spearman ρ(gene, JEPA) along JEPA-sorted cell order.

    Returns
    -------
    positions  : (n_windows,)
    rho_local  : (n_genes, n_windows)
    stab_score : scalar — mean CV of local ρ; low = stable gradient, high = artifact
    """
    n = len(jepa_ord)
    centers   = list(range(win // 2, n - win // 2, step))
    positions = np.array(centers, dtype=float)
    X_sel     = X_ord[:, gene_idx]
    rho_local = np.zeros((len(gene_idx), len(centers)))

    for j, c in enumerate(centers):
        lo = max(0, c - win // 2)
        hi = min(n, c + win // 2)
        j_win = jepa_ord[lo:hi]
        x_win = X_sel[lo:hi]
        n_win = len(j_win)
        jr = stats.rankdata(j_win).astype(float)
        jr = (jr - jr.mean()) / (jr.std() + 1e-8)
        gr = stats.rankdata(x_win, axis=0).astype(float)
        gr = (gr - gr.mean(0, keepdims=True)) / (gr.std(0, keepdims=True) + 1e-8)
        rho_local[:, j] = (jr @ gr) / n_win

    cv = rho_local.std(axis=1) / (np.abs(rho_local.mean(axis=1)) + 0.05)
    stab_score = float(cv.mean())
    return positions, rho_local, stab_score


def geometric_projection(emb, jepa, pct=EDGE_PCT):
    """
    Gradient axis = mean(top-pct% JEPA cells) − mean(bottom-pct% JEPA cells) in emb space.
    Returns scalar projection per cell and the axis vector.
    """
    lo_thr = np.percentile(jepa, pct)
    hi_thr = np.percentile(jepa, 100 - pct)
    center = emb[jepa >= hi_thr].mean(0)
    edge   = emb[jepa <= lo_thr].mean(0)
    axis   = center - edge
    axis   = axis / (np.linalg.norm(axis) + 1e-8)
    proj   = (emb - emb.mean(0)) @ axis
    return proj, axis


def analyze_cluster(adata_cl, cluster_name, P):
    """Full gradient analysis for one cluster. Returns result dict."""
    cond_col = P["condition_col"]
    cond_val = P["condition_val"]
    out_dir  = P["out_dir"]

    print(f"\n{'='*60}")
    print(f"  Cluster: {cluster_name}  (n={len(adata_cl):,})")
    print(f"{'='*60}")

    jepa    = adata_cl.obs[JEPA_COL].values.astype(float)
    is_cond = adata_cl.obs[cond_col].values == cond_val
    emb     = adata_cl.obsm[EMB_KEY].astype(float)
    umap    = adata_cl.obsm["X_umap"].astype(float)

    print(f"  JEPA: {jepa.mean():.1f} ± {jepa.std():.1f}  "
          f"[{jepa.min():.0f}, {jepa.max():.0f}]")
    print(f"  {cond_val}: {is_cond.mean():.1%}")

    proj, _ = geometric_projection(emb, jepa)
    r_proj, _ = stats.spearmanr(proj, jepa)
    print(f"  Geometric projection vs JEPA:  ρ={r_proj:+.3f}")

    order      = np.argsort(jepa)
    jepa_ord   = jepa[order]
    is_cond_ord = is_cond[order]

    X     = get_X(adata_cl)
    X_ord = X[order]

    if "feature_name" in adata_cl.var.columns:
        gene_syms = adata_cl.var["feature_name"].values
    elif "gene_name-new" in adata_cl.var.columns:
        gene_syms = adata_cl.var["gene_name-new"].values
    else:
        # Fall back to mapped_genes.csv for ENSG→symbol translation
        ensg_to_sym = {}
        if os.path.exists("mapped_genes.csv"):
            mg = pd.read_csv("mapped_genes.csv")
            for _, row in mg.iterrows():
                sym = str(row["Symbol"])
                if sym and sym not in ("NOT_FOUND", "nan"):
                    ensg_to_sym[str(row["ENSG_ID"])] = sym
        gene_syms = np.array([ensg_to_sym.get(g, g) for g in adata_cl.var_names])

    print(f"  Computing Spearman for {adata_cl.shape[1]:,} genes ...")
    rho = spearman_all_genes(X, jepa)

    df = pd.DataFrame({
        "gene_id": adata_cl.var_names,
        "symbol":  gene_syms,
        "rho":     rho,
    }).sort_values("rho")
    df.to_csv(os.path.join(out_dir, f"gradient_{cluster_name}.csv"), index=False)

    top_neg = df.head(N_TOP_GENES)
    top_pos = df.tail(N_TOP_GENES)

    print(f"\n  Top {N_TOP_GENES} genes UP at low-JEPA edge:")
    for _, r in top_neg.iterrows():
        print(f"    {r['symbol']:<14}  ρ={r['rho']:+.3f}")
    print(f"\n  Top {N_TOP_GENES} genes UP at high-JEPA center:")
    for _, r in top_pos.iloc[::-1].iterrows():
        print(f"    {r['symbol']:<14}  ρ={r['rho']:+.3f}")

    return dict(
        jepa=jepa, jepa_ord=jepa_ord,
        is_cond=is_cond, is_cond_ord=is_cond_ord,
        X=X, X_ord=X_ord, umap=umap, emb=emb, proj=proj,
        gene_syms=gene_syms, var_names=adata_cl.var_names,
        df=df, top_neg=top_neg, top_pos=top_pos, order=order, n=len(adata_cl),
    )


# ── Plotting ──────────────────────────────────────────────────────────────────
def plot_cluster_overview(adata_m, labels_full, P):
    """UMAP overview: expanded clusters, JEPA score, condition."""
    umap    = adata_m.obsm["X_umap"].astype(float)
    jepa    = adata_m.obs[JEPA_COL].values.astype(float)
    is_cond = adata_m.obs[P["condition_col"]].values == P["condition_val"]

    unique_clusters = sorted(set(labels_full[labels_full >= 0]))
    cmap   = plt.cm.get_cmap("tab10", max(len(unique_clusters), 1))
    colors = {cl: cmap(i) for i, cl in enumerate(unique_clusters)}

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Panel 0: cluster labels
    ax = axes[0]
    noise = labels_full == -1
    ax.scatter(umap[noise, 0], umap[noise, 1], c="lightgray", s=1,
               alpha=0.15, rasterized=True, label=f"unassigned ({noise.sum():,})")
    for cl in unique_clusters:
        m = labels_full == cl
        ax.scatter(umap[m, 0], umap[m, 1], c=[colors[cl]], s=4, alpha=0.7,
                   rasterized=True, label=f"C{cl} (n={m.sum():,})")
    ax.legend(fontsize=7, markerscale=3, framealpha=0.6)
    ax.set_title("MEW-expanded clusters", fontsize=11)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

    # Panel 1: JEPA score
    ax = axes[1]
    vmin, vmax = np.percentile(jepa, [2, 98])
    sc1 = ax.scatter(umap[:, 0], umap[:, 1], c=jepa, cmap="plasma",
                     vmin=vmin, vmax=vmax, s=2, alpha=0.6, rasterized=True)
    plt.colorbar(sc1, ax=ax, shrink=0.8, label="JEPA score")
    ax.set_title("JEPA score", fontsize=11)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

    # Panel 2: condition
    ax = axes[2]
    ax.scatter(umap[~is_cond, 0], umap[~is_cond, 1], c="#2196F3", s=2, alpha=0.4,
               rasterized=True, label=f"Normal ({(~is_cond).sum():,})")
    ax.scatter(umap[is_cond, 0],  umap[is_cond, 1],  c="#F44336", s=2, alpha=0.4,
               rasterized=True, label=f"{P['condition_label']} ({is_cond.sum():,})")
    ax.legend(fontsize=9, markerscale=4)
    ax.set_title(f"Condition: {P['condition_col']}", fontsize=11)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

    plt.suptitle(
        f"{P['cell_type']} (n={len(adata_m):,})  ",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    out = os.path.join(P["out_dir"], "cluster_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


def plot_gradient(res, cluster_name, umap_all, is_cl_all, P, donor_df=None, dataset_df=None):
    """12-panel gradient figure (adapted from spp1_mdm_jepa_gradient.py)."""
    n          = res["n"]
    jepa       = res["jepa"]
    jepa_ord   = res["jepa_ord"]
    is_cond    = res["is_cond"]
    is_cond_ord = res["is_cond_ord"]
    X_ord      = res["X_ord"]
    umap       = res["umap"]
    top_neg    = res["top_neg"]
    top_pos    = res["top_pos"]
    df         = res["df"]
    proj       = res["proj"]
    cond_label = P["condition_label"]

    # Heatmap: bin cells into 10 bins
    N_BINS   = 10
    hm_genes = pd.concat([top_neg, top_pos])
    hm_syms  = hm_genes["symbol"].values
    hm_gidx  = [np.where(res["var_names"] == gid)[0][0]
                for gid in hm_genes["gene_id"].values]
    hm_data  = X_ord[:, hm_gidx].T   # (n_genes, n_cells_sorted)

    bin_size  = max(1, n // N_BINS)
    hm_binned = np.zeros((len(hm_gidx), N_BINS))
    jepa_bins = np.zeros(N_BINS)
    ipf_bins  = np.zeros(N_BINS)
    for b in range(N_BINS):
        sl = slice(b * bin_size, (b + 1) * bin_size if b < N_BINS - 1 else n)
        hm_binned[:, b] = hm_data[:, sl].mean(1)
        jepa_bins[b]    = jepa_ord[sl].mean()
        ipf_bins[b]     = is_cond_ord[sl].mean()
    row_z = (hm_binned - hm_binned.mean(1, keepdims=True)) / (hm_binned.std(1, keepdims=True) + 1e-8)

    key_neg = top_neg["symbol"].values[:6]
    key_pos = top_pos["symbol"].values[-6:][::-1]

    def get_line(sym):
        gid = hm_genes.loc[hm_genes["symbol"] == sym, "gene_id"]
        if len(gid) == 0:
            row = df[df["symbol"] == sym]
            if len(row) == 0:
                return None
            gid = row["gene_id"].values[0]
        else:
            gid = gid.values[0]
        gi = np.where(res["var_names"] == gid)[0]
        if len(gi) == 0:
            return None
        return smooth(X_ord[:, gi[0]], SMOOTH_WIN)

    # Figure
    fig = plt.figure(figsize=(24, 17))
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.42, wspace=0.32)

    # 0-0: UMAP colored by JEPA
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(umap_all[~is_cl_all, 0], umap_all[~is_cl_all, 1],
               c="lightgray", s=0.3, alpha=0.1, rasterized=True)
    vmin, vmax = np.percentile(jepa, [2, 98])
    sc0 = ax.scatter(umap[:, 0], umap[:, 1], c=jepa, cmap="plasma",
                     vmin=vmin, vmax=vmax, s=12, alpha=0.9, rasterized=True)
    plt.colorbar(sc0, ax=ax, shrink=0.75, label="JEPA score")
    ax.set_title(f"Cluster: {cluster_name} (n={n:,})\nJEPA gradient", fontsize=10)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

    # 0-1: UMAP colored by condition
    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(umap_all[~is_cl_all, 0], umap_all[~is_cl_all, 1],
               c="lightgray", s=0.3, alpha=0.1, rasterized=True)
    ax.scatter(umap[~is_cond, 0], umap[~is_cond, 1], c="#2196F3", s=8, alpha=0.7,
               label=f"Normal ({(~is_cond).sum():,})", rasterized=True)
    ax.scatter(umap[is_cond, 0],  umap[is_cond, 1],  c="#F44336", s=8, alpha=0.7,
               label=f"{cond_label} ({is_cond.sum():,})", rasterized=True)
    ax.legend(fontsize=8, markerscale=3)
    ax.set_title("Condition", fontsize=10)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

    # 0-2: Geometric projection vs JEPA
    ax = fig.add_subplot(gs[0, 2])
    r_proj, _ = stats.spearmanr(proj, jepa)
    ax.scatter(proj[~is_cond], jepa[~is_cond], s=3, alpha=0.3, c="#2196F3", rasterized=True)
    ax.scatter(proj[is_cond],  jepa[is_cond],  s=3, alpha=0.3, c="#F44336", rasterized=True)
    ax.set_xlabel("Geometric projection (X_scjepa_proj axis)")
    ax.set_ylabel("JEPA score")
    ax.set_title(f"Geometry vs JEPA  ρ={r_proj:+.3f}", fontsize=10)

    # 0-3: Condition fraction along JEPA rank
    ax = fig.add_subplot(gs[0, 3])
    ipf_s = smooth(is_cond_ord.astype(float), SMOOTH_WIN) * 100
    ax.fill_between(range(n), ipf_s, alpha=0.25, color="#F44336")
    ax.plot(range(n), ipf_s, color="#C62828", lw=2)
    ax.axhline(is_cond.mean() * 100, color="gray", ls="--", lw=1,
               label=f"Overall: {is_cond.mean()*100:.0f}%")
    for q in [0.25, 0.5, 0.75]:
        ax.axvline(int(q * n), color="black", ls=":", lw=0.8, alpha=0.4)
    ax.set_xlim(0, n); ax.set_ylim(0, 100)
    ax.set_xlabel("Cells (low JEPA → high JEPA)")
    ax.set_ylabel(f"% {cond_label} (smoothed)")
    ax.set_title(f"{cond_label} fraction along gradient", fontsize=10)
    ax.legend(fontsize=8)

    # 1-0 to 1-2: Heatmap (3 cols)
    ax_hm = fig.add_subplot(gs[1, :3])
    im = ax_hm.imshow(row_z, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    plt.colorbar(im, ax=ax_hm, shrink=0.55, label="Z-score")
    ticks_i = [0, N_BINS // 4, N_BINS // 2, 3 * N_BINS // 4, N_BINS - 1]
    ax_hm.set_xticks(ticks_i)
    ax_hm.set_xticklabels([f"{jepa_bins[i]:.0f}" for i in ticks_i], fontsize=9)
    ax_hm.set_xlabel("JEPA score  (low → high)", fontsize=11)
    ax_hm.set_yticks(range(len(hm_syms)))
    ax_hm.set_yticklabels(hm_syms, fontsize=8)
    ax_hm.axhline(N_TOP_GENES - 0.5, color="black", lw=2)
    ax_hm.text(2, N_TOP_GENES // 2, "↑ low-JEPA edge", fontsize=8,
               color="darkred", fontweight="bold", va="center")
    ax_hm.text(2, N_TOP_GENES + N_TOP_GENES // 2, "↑ high-JEPA center", fontsize=8,
               color="darkblue", fontweight="bold", va="center")
    ax_hm.set_title(
        f"Expression gradient ordered by JEPA  ({N_BINS} cell bins, top {N_TOP_GENES} each direction)",
        fontsize=10)

    # 1-3: ρ bar chart
    ax = fig.add_subplot(gs[1, 3])
    show = pd.concat([top_neg.head(12), top_pos.tail(12)])
    bcol = ["#E57373"] * 12 + ["#42A5F5"] * 12
    ax.barh(range(len(show)), show["rho"], color=bcol, alpha=0.85,
            edgecolor="black", lw=0.3)
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels(show["symbol"], fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    ax.axhline(11.5, color="black", lw=1.5)
    ax.set_xlabel("Spearman ρ with JEPA")
    ax.set_title(f"Gradient genes\n(red=edge/{cond_label}, blue=center/normal)", fontsize=9)

    # 2-0: Low-JEPA edge genes
    ax = fig.add_subplot(gs[2, 0])
    colors_lo = plt.cm.Reds(np.linspace(0.5, 0.95, len(key_neg)))
    for sym, col in zip(key_neg, colors_lo):
        y = get_line(sym)
        if y is not None:
            ax.plot(range(n), y, color=col, lw=1.5, label=sym, alpha=0.9)
    ax.set_xlabel("Cells (low JEPA → high JEPA)")
    ax.set_ylabel("Expression (log-norm, smoothed)")
    ax.set_title(f"Edge genes (↑ at low JEPA / {cond_label})", fontsize=10)
    ax.legend(fontsize=7, loc="upper right")

    # 2-1: High-JEPA center genes
    ax = fig.add_subplot(gs[2, 1])
    colors_hi = plt.cm.Blues(np.linspace(0.5, 0.95, len(key_pos)))
    for sym, col in zip(key_pos, colors_hi):
        y = get_line(sym)
        if y is not None:
            ax.plot(range(n), y, color=col, lw=1.5, label=sym, alpha=0.9)
    ax.set_xlabel("Cells (low JEPA → high JEPA)")
    ax.set_ylabel("Expression (log-norm, smoothed)")
    ax.set_title("Center genes (↑ at high JEPA / normal)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")

    # 2-2: Batch composition — donor distribution (top) + by dataset (bottom)
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    from matplotlib.patches import Patch
    gs22 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2, 2], hspace=0.45)

    # donor_df / dataset_df passed in from caller (computed on core cluster)
    cond_colors = {"Normal": "#2196F3", cond_label: "#F44336"}

    # top: donor distribution — unlabeled bars, one per donor sorted by count
    ax = fig.add_subplot(gs22[0])
    if donor_df is not None and len(donor_df) > 0:
        bar_colors = ["#F44336" if c else "#2196F3" for c in donor_df["is_cond"]]
        ax.bar(range(len(donor_df)), donor_df["count"].values,
               color=bar_colors, width=1.0, linewidth=0)
        ax.set_xticks([])
        ax.set_ylabel("Cells", fontsize=8)
        ax.legend(handles=[Patch(facecolor="#2196F3", label="Normal"),
                            Patch(facecolor="#F44336", label=cond_label)],
                  fontsize=7, loc="upper right")
    ax.set_title("Donor distribution", fontsize=9)

    # bottom: by dataset — labeled
    ax = fig.add_subplot(gs22[1])
    if dataset_df is not None and len(dataset_df) > 0:
        bar_colors = ["#F44336" if c else "#2196F3" for c in dataset_df["is_cond"]]
        ax.barh(range(len(dataset_df)), dataset_df["count"].values,
                color=bar_colors, alpha=0.85)
        ax.set_yticks(range(len(dataset_df)))
        ax.set_yticklabels(dataset_df[dataset_df.columns[0]].values, fontsize=6)
        ax.invert_yaxis()
        ax.set_xlabel("Cells", fontsize=8)
    ax.set_title("Dataset composition", fontsize=9)

    # 2-3: JEPA distribution by condition
    ax = fig.add_subplot(gs[2, 3])
    bins = np.linspace(jepa.min(), jepa.max(), 40)
    ax.hist(jepa[~is_cond], bins=bins, color="#2196F3", alpha=0.6, label="Normal", density=True)
    ax.hist(jepa[is_cond],  bins=bins, color="#F44336", alpha=0.6,
            label=cond_label, density=True)
    ax.set_xlabel("JEPA score")
    ax.set_ylabel("Density")
    ax.set_title("JEPA distribution by condition", fontsize=10)
    ax.legend(fontsize=8)

    plt.suptitle(
        f"JEPA gradient within cluster '{cluster_name}'\n"
        f"Valley seeds (MEW) → MEW-expansion (no ceiling)  |  No gene priors",
        fontsize=12, fontweight="bold", y=1.005,
    )
    out = os.path.join(P["out_dir"], f"gradient_{cluster_name}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


# ── Autocorrelation diagnostic ────────────────────────────────────────────────
def autocorrelation_diagnostic(labels_full, embs, out_dir, n_clusters,
                                n_perms=199, k=30):
    """Post-hoc validation: do discovered clusters form spatially coherent
    neighborhoods in JEPA embedding space?

    For each cluster, computes binary-membership autocorrelation I and
    edge enrichment on a symmetric euclidean KNN graph.
    """
    from jepa_score_autocorrelation import (
        build_symmetric_knn_graph, compute_graph_autocorrelation,
        compute_edge_enrichment, permutation_test,
    )

    print(f"  Building symmetric KNN (k={k}) on full embedding ...")
    W = build_symmetric_knn_graph(embs.astype(np.float32), k)

    rows = []
    for cid in range(n_clusters):
        binary = (labels_full == cid).astype(np.float64)
        n_cl = int(binary.sum())
        if n_cl == 0:
            continue
        centered = binary - binary.mean()
        res = permutation_test(centered, W, n_perms=n_perms)
        enrich = compute_edge_enrichment(binary, W)
        rows.append({
            "cluster": cid,
            "n_cells": n_cl,
            "autocorr_I": res["observed_I"],
            "z_score": res["z_score"],
            "p_onesided": res["p_value_onesided"],
            "edge_enrichment": enrich["enrichment_ratio"],
            "obs_low_low_frac": enrich["obs_low_low_frac"],
            "exp_low_low_frac": enrich["exp_low_low_frac"],
        })
        sig = "*" if res["p_value_onesided"] < 0.05 else " "
        print(f"  Cl {cid:>2}  n={n_cl:>5,}  I={res['observed_I']:.3f}  "
              f"z={res['z_score']:.1f}  enrich={enrich['enrichment_ratio']:.1f}x {sig}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "cluster_autocorrelation.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved {csv_path}")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────
def main(profile_name, args=None):
    P = PROFILES[profile_name]
    os.makedirs(P["out_dir"], exist_ok=True)
    print(f"=== {profile_name.upper()} | {P['cell_type']} ===")

    print("Loading data ...")
    adata_full = ad.read_h5ad(P["adata_path"])
    cells = adata_full[adata_full.obs["cell_type"] == P["cell_type"]].copy()
    n     = len(cells)
    print(f"  {n:,} cells")

    scores  = cells.obs[JEPA_COL].values.astype(np.float32)
    embs    = cells.obsm[EMB_KEY].astype(np.float32)
    umap_all = cells.obsm["X_umap"].astype(np.float32)
    is_cond = cells.obs[P["condition_col"]].values == P["condition_val"]

    # ── Subgraph: bottom GRAPH_PCT% JEPA ──────────────────────────────────────
    graph_thr  = float(np.percentile(scores, GRAPH_PCT))
    graph_mask = scores < graph_thr
    graph_idx  = np.where(graph_mask)[0]
    n_graph    = int(graph_mask.sum())
    print(f"\nSubgraph: bottom {GRAPH_PCT}%  n={n_graph:,}  thr={graph_thr:.1f}")

    embs_graph   = embs[graph_idx]
    scores_graph = scores[graph_idx]

    print(f"Building KNN (k={K}) on subgraph ...")
    knn_sub, knn_dists_sub = build_knn_idx(embs_graph, K)

    # Data-adaptive distance thresholds from KNN edge distribution
    max_expand_dist = float(np.percentile(knn_dists_sub, DIST_PCT_TIGHT))
    expand_dist     = float(np.percentile(knn_dists_sub, DIST_PCT_EXPAND))
    grad_dist       = float(np.percentile(knn_dists_sub, DIST_PCT_GRAD))
    print(f"  KNN edge dist: median={np.median(knn_dists_sub):.3f}  "
          f"p{DIST_PCT_TIGHT}={max_expand_dist:.3f} (pit-finding)  "
          f"p{DIST_PCT_EXPAND}={expand_dist:.3f} (core)  "
          f"p{DIST_PCT_GRAD}={grad_dist:.3f} (gradient zone)")

    # Seeds: bottom SEED_START% of ALL cells, mapped into the subgraph
    seed_global_thr  = float(np.percentile(scores, SEED_START))
    seed_in_sub      = scores_graph < seed_global_thr
    n_seeds          = int(seed_in_sub.sum())
    min_pit          = max(3, int(n_seeds * MIN_PIT_FRAC))
    print(f"Seeds: bottom {SEED_START}% of all cells → "
          f"{n_seeds:,} cells in subgraph  thr={seed_global_thr:.1f}  min_pit={min_pit}")

    n_smooth = P.get("score_smooth_iter", SCORE_SMOOTH_ITER)
    print(f"Smoothing JEPA scores ({n_smooth} KNN passes) ...")
    scores_smooth = smooth_scores_knn(
        scores_graph, knn_sub, knn_dists_sub, n_smooth, max_expand_dist)
    print(f"  Score std before={scores_graph.std():.1f}  after={scores_smooth.std():.1f}")

    print("Gradient descent to pit bottoms ...")
    labels_sub, n_pits, pit_bottom_map = gradient_descent_pits(
        scores_smooth, knn_sub, knn_dists_sub, seed_in_sub, min_pit, max_expand_dist)

    if n_pits > 1:
        print("Prominence-based pit merging ...")
        prom_thresh = PROM_SIGMA * float(scores_graph.std())
        print(f"  prom_thresh = {PROM_SIGMA} × {scores_graph.std():.1f} = {prom_thresh:.1f}")
        labels_sub, n_pits = merge_pits_by_prominence(
            scores_smooth, knn_sub, knn_dists_sub, labels_sub,
            pit_bottom_map, max_expand_dist, prom_thresh)

    print("BFS expansion (core) ...")
    labels_sub = pit_expand(labels_sub, knn_sub, knn_dists_sub, expand_dist)

    print("BFS expansion (gradient zone, 1 hop) ...")
    labels_sub_grad = pit_expand(labels_sub, knn_sub, knn_dists_sub, grad_dist, max_passes=1)

    # Map subgraph labels → full arrays
    labels_full = np.full(n, -1, dtype=int)
    labels_full[graph_idx] = labels_sub
    labels_full_grad = np.full(n, -1, dtype=int)
    labels_full_grad[graph_idx] = labels_sub_grad

    n_clusters = n_pits
    print(f"  {n_clusters} clusters discovered")

    # ── Optional: split heterogeneous clusters ─────────────────────────────────
    do_split    = getattr(args, "split", False)
    if do_split:
        print("\nSplitting heterogeneous clusters (--split) ...")
        labels_full, labels_full_grad, n_clusters = split_heterogeneous_clusters(
            labels_full, labels_full_grad, embs, scores)

    # ── Overview UMAP ─────────────────────────────────────────────────────────
    print("\nSaving cluster overview ...")
    plot_cluster_overview(cells, labels_full, P)

    # ── Detect cell-state column ──────────────────────────────────────────────
    _state_col_candidates = ["cell_state", "cell_state_HCAv1", "cell_state_scNym",
                             "leiden_scVI", "leiden_scArches", "clus20"]
    state_col = next((c for c in _state_col_candidates if c in cells.obs.columns), None)
    if state_col:
        print(f"  Cell-state column: '{state_col}'")

    # ── Cluster summary ───────────────────────────────────────────────────────
    check_split = do_split or getattr(args, "check_split", False)
    hdr_extra   = f"  {'delta_BIC':>10}  {'split_rho':>9}  {'split?':>7}" if check_split else ""
    state_hdr   = f"  {'top_state':<22}  {'state_frac':>10}  {'enrich':>7}" if state_col else ""
    print(f"\nCluster summary ({n_clusters} clusters):")
    print(f"  {'Cl':>3}  {'n':>6}  {'mean_JEPA':>10}  {'std_JEPA':>9}  {'cond':>7}{hdr_extra}{state_hdr}")
    cluster_stats = []
    state_vals_all = cells.obs[state_col].values if state_col else None
    for cid in range(n_clusters):
        m_full  = labels_full == cid
        j_cl    = scores[m_full]
        cond_f  = float(is_cond[m_full].mean())
        row = {
            "cluster": cid, "n": int(m_full.sum()),
            "mean_jepa": float(j_cl.mean()), "std_jepa": float(j_cl.std()),
            "cond_frac": cond_f,
        }
        extra_str = ""
        if check_split:
            delta_bic, sub_labels = check_cluster_heterogeneity(embs[m_full])
            rho = abs(float(stats.spearmanr(sub_labels.astype(float), scores[m_full])[0])) \
                  if len(np.unique(sub_labels)) == 2 else 0.0
            suggest = bool(delta_bic > 10 and rho < 0.5)
            row["delta_BIC"]     = round(delta_bic, 1)
            row["split_rho"]     = round(rho, 3)
            row["suggest_split"] = suggest
            flag      = "  <-- split?" if suggest else ""
            extra_str = f"  {delta_bic:>10.1f}  {rho:>9.3f}{flag}"
        state_str = ""
        if state_col is not None:
            cl_states  = state_vals_all[m_full]
            bg_frac    = pd.Series(state_vals_all).value_counts(normalize=True)
            cl_counts  = pd.Series(cl_states).value_counts()
            cl_frac    = cl_counts / cl_counts.sum()
            top_state  = cl_frac.index[0]
            top_f      = float(cl_frac.iloc[0])
            bg_f       = float(bg_frac.get(top_state, 1e-6))
            enrich     = top_f / bg_f
            row["top_state"] = top_state; row["top_state_frac"] = round(top_f, 3)
            row["top_state_enrich"] = round(enrich, 2)
            state_str  = f"  {str(top_state):<22}  {top_f:>10.1%}  {enrich:>7.1f}x"
        cluster_stats.append(row)
        print(f"  {cid:>3}  {m_full.sum():>6,}  {j_cl.mean():>10.1f}  "
              f"{j_cl.std():>9.1f}  {cond_f:>7.1%}{extra_str}{state_str}")
    stats_df = pd.DataFrame(cluster_stats)
    stats_df.to_csv(os.path.join(P["out_dir"], "cluster_summary.csv"), index=False)

    # ── Autocorrelation diagnostic ─────────────────────────────────────────────
    print("\nAutocorrelation diagnostic ...")
    autocorrelation_diagnostic(labels_full, embs, P["out_dir"], n_clusters)

    # ── Analyze candidates ────────────────────────────────────────────────────
    candidates = stats_df[
        (stats_df["n"] >= 20) &
        (stats_df["std_jepa"] >= 10)
    ].sort_values("std_jepa", ascending=False)
    print(f"\nTop 3 candidates by std_jepa (n>=20, std>=10):")

    for _, row in candidates.iterrows():
        cl = int(row["cluster"])
        is_cl      = (labels_full == cl)       # core — for UMAP overlay and stats
        is_cl_grad = (labels_full_grad == cl)  # gradient zone — for Spearman/stability
        n_grad = int(is_cl_grad.sum())
        print(f"\n>>> Cluster {cl}  "
              f"(core n={row['n']:,}, gradient zone n={n_grad:,}, "
              f"mean_JEPA={row['mean_jepa']:.1f}, std={row['std_jepa']:.1f})")
        adata_grad = cells[is_cl_grad].copy()
        res = analyze_cluster(adata_grad, cluster_name=str(cl), P=P)

        # Batch composition from core cluster only
        def _batch_df(adata_core, col):
            if col not in adata_core.obs.columns:
                return None
            cond_col_ = P["condition_col"]; cond_val_ = P["condition_val"]
            obs_sub = adata_core.obs[[col, cond_col_]].copy()
            obs_sub["_is_cond"] = obs_sub[cond_col_] == cond_val_
            return (
                obs_sub.groupby(col)
                .agg(count=(col, "count"), is_cond=("_is_cond", "any"))
                .reset_index()
                .sort_values("count", ascending=False)
                .reset_index(drop=True)
            )
        adata_core = cells[is_cl].copy()
        donor_df   = _batch_df(adata_core, "donor_id")
        dataset_df = _batch_df(adata_core, P.get("dataset_col", "dataset"))

        # ── Cell-state enrichment in core cluster ─────────────────────────────
        if state_col is not None:
            cl_states = adata_core.obs[state_col].values
            bg_frac   = pd.Series(state_vals_all).value_counts(normalize=True)
            cl_frac   = pd.Series(cl_states).value_counts(normalize=True)
            enrich_df = pd.DataFrame({
                "state":   cl_frac.index,
                "cl_frac": cl_frac.values,
                "bg_frac": [float(bg_frac.get(s, 1e-6)) for s in cl_frac.index],
            })
            enrich_df["enrichment"] = enrich_df["cl_frac"] / enrich_df["bg_frac"]
            enrich_df = enrich_df.sort_values("cl_frac", ascending=False)
            print(f"\n  Cell-state composition ('{state_col}', core n={len(adata_core):,}):")
            for _, sr in enrich_df.iterrows():
                bar = "█" * int(sr["cl_frac"] * 40)
                print(f"    {str(sr['state']):<30}  {sr['cl_frac']:>6.1%}  "
                      f"enrich={sr['enrichment']:>5.1f}x  {bar}")
            print()

        plot_gradient(res, cluster_name=str(cl), umap_all=umap_all,
                      is_cl_all=is_cl, P=P,
                      donor_df=donor_df, dataset_df=dataset_df)

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hybrid gradient-substate discovery: valley seeds → MEW-expansion → Spearman")
    parser.add_argument("profile", choices=list(PROFILES.keys()) + ["all_gse"],
                        help="Dataset profile to run")
    parser.add_argument("--check-split", action="store_true",
                        help="Run GMM BIC comparison (k=1 vs k=2) on JEPA embeddings per cluster "
                             "and report delta_BIC — flags clusters that may need splitting")
    parser.add_argument("--split", action="store_true",
                        help="Like --check-split but also actually splits flagged clusters "
                             "(delta_BIC/n > 10) into two sub-clusters before analysis")
    args = parser.parse_args()
    main(args.profile, args)

#!/usr/bin/env python3
"""
JEPA score gradient attribution for identified aberrant cell clusters.

For each cluster found by gradient_analysis.py, compute:
    g_i = ∂(JEPA_score_i) / ∂x_i   [vector in gene space, per cell]

Theory:
    JEPA_score = Σ log σ_i(∂p/∂x)  ≈  log p(x)
    ∇_x(JEPA_score) ≈ ∇ log p(x) → points toward nearest normal prototype.
    For low-JEPA (aberrant) cells, g reveals which genes drive the aberrance.

The gradient is computed via second-order autodiff:
    torch.func.grad(jacrev(model)) — composable functional transforms.

Usage:
    python scripts/jepa_gradient_attribution.py mdm
    python scripts/jepa_gradient_attribution.py cd4
"""
import sys, os, warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import anndata as ad
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from torch.func import grad, jacrev, vmap

# ── Paths ─────────────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR    = os.path.join(_SCRIPT_DIR, "..", "src")
sys.path.insert(0, _SRC_DIR)
sys.path.insert(0, _SCRIPT_DIR)

def _root_path(*parts):
    root = os.environ.get("PROJECT_ROOT")
    if root is None:
        raise RuntimeError("Set PROJECT_ROOT env var. See README.md.")
    return os.path.join(root, *parts)

import gradient_analysis as ga          # reuse cluster-finding pipeline
# TODO: Inherit symmetric KNN and wider GRAPH_PCT from gradient_analysis.py
#   once those changes land there.
from config import ExperimentConfig, DatasetName
from model import ScJEPA

# ── Profiles ──────────────────────────────────────────────────────────────────
def _profile(base_key, model_path, out_dir, parent_module_genes=None):
    p = dict(ga.PROFILES[base_key])
    p["model_path"] = model_path
    p["out_dir"]    = out_dir
    if parent_module_genes:
        p["parent_module_genes"] = parent_module_genes
    return p

PROFILES = {
    "mdm": _profile("mdm",
        _root_path("figures/hlca_monocyte_normal_ipf/scjepa_model_clean.pt"),
        _root_path("figures/hlca_monocyte_normal_ipf/gradient_attribution"),
        parent_module_genes=["SPP1", "LPL", "FDX1", "MMP9", "CTSK", "CHI3L1"]),
    "cd4": _profile("cd4",
        _root_path("figures/hlca_lymphoid_normal_ipf/scjepa_model_clean.pt"),
        _root_path("figures/hlca_lymphoid_normal_ipf/cd4_gradient_attribution")),
}

BATCH_SIZE = 8    # cells per vmap batch (double backprop is memory-heavy)
N_TOP      = 15   # top genes to show in bar plot


# ── Model loading ─────────────────────────────────────────────────────────────
def load_model(path: str, n_genes: int, device: str) -> ScJEPA:
    cfg = ExperimentConfig()
    cfg.data.input_dim = n_genes
    cfg.model.latent_dim = 256
    cfg.data.name = DatasetName.LUNG
    model = ScJEPA(cfg)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ── Gradient attribution ───────────────────────────────────────────────────────
def compute_gradient_attribution(model, X: np.ndarray, device: str,
                                  batch_size: int = BATCH_SIZE) -> np.ndarray:
    """
    Compute d(JEPA_score)/d(x) for each cell via second-order autodiff.

    Uses torch.func.grad(jacrev(model)) — composable functional transforms.
    Returns G: (n_cells, n_genes) float32.
    """
    m = model.module if hasattr(model, "module") else model

    def _cell_proj(x):
        _, p = m(x.unsqueeze(0))
        return p.squeeze(0)                         # (proj_dim,)

    def _jepa_score(x):
        J = jacrev(_cell_proj)(x)                   # (proj_dim, n_genes)
        return torch.linalg.svdvals(J).clamp(min=1e-7).log().sum()  # scalar

    _grad_fn = grad(_jepa_score)                    # x → grad (n_genes,)

    results = []
    n = len(X)
    n_batches = (n + batch_size - 1) // batch_size
    for i, start in enumerate(range(0, n, batch_size)):
        batch = torch.tensor(X[start:start + batch_size],
                             dtype=torch.float32, device=device)
        g = vmap(_grad_fn)(batch)                   # (batch, n_genes)
        results.append(g.detach().cpu().numpy())
        if (i + 1) % 10 == 0 or (i + 1) == n_batches:
            print(f"    batch {i+1}/{n_batches}", end="\r", flush=True)
    print()
    return np.concatenate(results, axis=0)          # (n_cells, n_genes)


# ── Integrated Gradients ──────────────────────────────────────────────────────
def compute_ig_attribution(model, X: np.ndarray, baseline: np.ndarray,
                            device: str, n_steps: int = 50,
                            batch_size: int = BATCH_SIZE) -> np.ndarray:
    """
    Integrated Gradients (Sundararajan et al. 2017):
        IG_j(x) = (x_j - b_j) × ∫_0^1 ∂score/∂x_j (b + α(x - b)) dα

    Goal: attribute the JEPA-score difference  f(x) − f(baseline)  to individual
    genes, where f(x) = Σ_i log σ_i(∂proj/∂x) is the log-volume of the encoder
    Jacobian (the JEPA score).

    Interpretation:
      IG_j > 0  →  gene j's expression (relative to baseline) contributes to
                   a HIGHER JEPA score (encoder is more confident / normal-like).
      IG_j < 0  →  gene j's expression explains part of the JEPA score DROP,
                   i.e. it is a driver of aberrance.
    The completeness axiom guarantees  Σ_j IG_j(x) = f(x) − f(baseline)  exactly
    (up to quadrature error), so attributions are budget-complete.

    baseline : (n_genes,) reference point.
               'zeros'  → canonical but may hit degenerate encoder geometry.
               'mean'   → mean of non-aberrant same-cell-type cells (recommended).
    Returns IG : (n_cells, n_genes) float32.
    """
    if n_steps < 50:
        warnings.warn(f"n_steps={n_steps} may give inaccurate IG — recommend ≥50")

    m = model.module if hasattr(model, "module") else model

    def _cell_proj(x):
        _, p = m(x.unsqueeze(0))
        return p.squeeze(0)

    def _jepa_score(x):
        J = jacrev(_cell_proj)(x)
        return torch.linalg.svdvals(J).clamp(min=1e-7).log().sum()

    _grad_fn = grad(_jepa_score)

    # Midpoint Riemann rule: α_k = (2k-1)/(2*n_steps)  for k=1..n_steps.
    # More accurate than right-endpoint (O(1/n²) vs O(1/n) bias) at the same cost.
    alphas  = np.linspace(1 / (2 * n_steps), 1 - 1 / (2 * n_steps), n_steps)
    X_t     = torch.tensor(X,        dtype=torch.float32, device=device)
    b_t     = torch.tensor(baseline, dtype=torch.float32, device=device)
    delta_t = X_t - b_t                                 # (n_cells, n_genes)

    avg_grads = np.zeros_like(X, dtype=np.float32)      # accumulate per cell

    for step_i, alpha in enumerate(alphas):
        X_interp = b_t + alpha * delta_t                # (n_cells, n_genes)
        step_grads = []
        for start in range(0, len(X), batch_size):
            batch = X_interp[start:start + batch_size]
            g = vmap(_grad_fn)(batch)                   # (batch, n_genes)
            step_grads.append(g.detach().cpu().numpy())
        avg_grads += np.concatenate(step_grads, axis=0)
        if (step_i + 1) % 10 == 0 or (step_i + 1) == n_steps:
            print(f"    IG step {step_i+1}/{n_steps}", end="\r", flush=True)

    print()
    avg_grads /= n_steps                                # midpoint Riemann average
    IG = delta_t.cpu().numpy() * avg_grads              # element-wise (x - b) × avg_grad

    # ── Completeness sanity check ──────────────────────────────────────────────
    # Axiom: Σ_j IG_j(x) = f(x) − f(baseline).  Failure → increase n_steps.
    n_check  = min(10, len(X))
    scores_x = vmap(_jepa_score)(X_t[:n_check]).detach().cpu().numpy()
    score_b  = _jepa_score(b_t).detach().item()
    ig_sum   = IG[:n_check].sum(axis=1)
    expected = scores_x - score_b
    scale    = np.abs(expected).mean() + 1e-7
    rel_err  = np.abs(ig_sum - expected).mean() / scale
    print(f"  IG completeness (n={n_check}): Σ_j IG_j vs f(x)−f(b)  "
          f"mean_rel_err={rel_err:.2%}", end="")
    if rel_err > 0.05:
        print(f"  ← WARNING: increase --ig-steps (current={n_steps})")
    else:
        print()

    return IG


# ── Cluster-finding (reuse gradient_analysis pipeline) ────────────────────────
def find_clusters(cells, P):
    """
    Re-run the gradient_analysis pit-finding pipeline.
    Returns labels_full (n_cells,) core cluster IDs or -1,
            labels_grad  (n_cells,) gradient-zone expanded IDs or -1,
            n_pits.
    """
    scores = cells.obs[ga.JEPA_COL].values.astype(np.float32)
    embs   = cells.obsm[ga.EMB_KEY].astype(np.float32)
    n      = len(cells)

    graph_thr  = float(np.percentile(scores, ga.GRAPH_PCT))
    graph_mask = scores < graph_thr
    graph_idx  = np.where(graph_mask)[0]
    scores_graph = scores[graph_idx]
    embs_graph   = embs[graph_idx]

    knn_sub, knn_dists_sub = ga.build_knn_idx(embs_graph, ga.K)

    max_expand_dist = float(np.percentile(knn_dists_sub, ga.DIST_PCT_TIGHT))
    expand_dist     = float(np.percentile(knn_dists_sub, ga.DIST_PCT_EXPAND))
    grad_dist       = float(np.percentile(knn_dists_sub, ga.DIST_PCT_GRAD))

    seed_global_thr = float(np.percentile(scores, ga.SEED_START))
    seed_in_sub     = scores_graph < seed_global_thr
    n_seeds         = int(seed_in_sub.sum())
    min_pit         = max(3, int(n_seeds * ga.MIN_PIT_FRAC))

    n_smooth = P.get("score_smooth_iter", ga.SCORE_SMOOTH_ITER)
    scores_smooth = ga.smooth_scores_knn(
        scores_graph, knn_sub, knn_dists_sub, n_smooth, max_expand_dist)

    labels_sub, n_pits, pit_bottom_map = ga.gradient_descent_pits(
        scores_smooth, knn_sub, knn_dists_sub, seed_in_sub, min_pit, max_expand_dist)

    if n_pits > 1:
        prom_thresh = ga.PROM_SIGMA * float(scores_graph.std())
        labels_sub, n_pits = ga.merge_pits_by_prominence(
            scores_smooth, knn_sub, knn_dists_sub, labels_sub,
            pit_bottom_map, max_expand_dist, prom_thresh)

    labels_sub      = ga.pit_expand(labels_sub, knn_sub, knn_dists_sub, expand_dist)
    labels_sub_grad = ga.pit_expand(labels_sub, knn_sub, knn_dists_sub, grad_dist, max_passes=1)

    labels_full = np.full(n, -1, dtype=int)
    labels_full[graph_idx] = labels_sub

    labels_grad = np.full(n, -1, dtype=int)
    labels_grad[graph_idx] = labels_sub_grad

    return labels_full, labels_grad, n_pits


# ── Gene symbols ──────────────────────────────────────────────────────────────
def get_gene_symbols(adata):
    if "feature_name" in adata.var.columns:
        return adata.var["feature_name"].values
    if "gene_name-new" in adata.var.columns:
        return adata.var["gene_name-new"].values
    ensg_to_sym = {}
    if os.path.exists("mapped_genes.csv"):
        mg = pd.read_csv("mapped_genes.csv")
        for _, row in mg.iterrows():
            sym = str(row["Symbol"])
            if sym and sym not in ("NOT_FOUND", "nan"):
                ensg_to_sym[str(row["ENSG_ID"])] = sym
    return np.array([ensg_to_sym.get(g, g) for g in adata.var_names])


# ── Plotting ──────────────────────────────────────────────────────────────────
def plot_attribution(G, gene_syms, var_names, jepa, is_cond, umap_all, is_cl_all,
                     cluster_name, P, out_dir, df_attr=None):
    """
    6-panel attribution figure.
    Row 0: UMAP gradient norm | top-gene bar | norm vs JEPA scatter
    Row 1: IPF vs Normal mean gradient | PCA by JEPA | PCA by condition
    """
    cond_label = P["condition_label"]
    n = len(G)

    grad_norm = np.linalg.norm(G, axis=1)           # (n_cells,)
    g_mean    = G.mean(0)                            # (n_genes,)
    is_ipf    = is_cond
    g_ipf     = G[is_ipf].mean(0)  if is_ipf.sum() > 0  else np.zeros_like(g_mean)
    g_norm_c  = G[~is_ipf].mean(0) if (~is_ipf).sum() > 0 else np.zeros_like(g_mean)

    # PCA of gradient matrix
    pca = PCA(n_components=2)
    G_pca = pca.fit_transform(G)                    # (n_cells, 2)

    # Top genes by |mean gradient| — filtered by expression and JEPA correlation
    order_abs = np.argsort(np.abs(g_mean))[::-1]
    if df_attr is not None:
        df_filt = df_attr[
            (df_attr["frac_expr"] > 0.1) &
            (df_attr["rho_jepa"].abs() > 0.1)
        ]
        filt_ids = set(df_filt["gene_id"].values)
        top_idx  = [i for i in order_abs if var_names[i] in filt_ids][:N_TOP]
    else:
        top_idx = list(order_abs[:N_TOP])
    top_syms = gene_syms[top_idx]
    top_vals = g_mean[top_idx]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        f"JEPA score gradient attribution — cluster '{cluster_name}'\n"
        f"n={n:,}  |  {cond_label}: {is_ipf.sum():,} ({is_ipf.mean():.1%})",
        fontsize=13, fontweight="bold",
    )

    # 0-0: UMAP coloured by gradient norm (cluster highlighted)
    ax = axes[0, 0]
    norm_full = np.zeros(len(umap_all))
    norm_full[is_cl_all] = grad_norm
    ax.scatter(umap_all[~is_cl_all, 0], umap_all[~is_cl_all, 1],
               c="lightgray", s=0.3, alpha=0.1, rasterized=True)
    sc = ax.scatter(umap_all[is_cl_all, 0], umap_all[is_cl_all, 1],
                    c=grad_norm, cmap="plasma", s=10, vmin=0,
                    vmax=np.percentile(grad_norm, 95), rasterized=True)
    plt.colorbar(sc, ax=ax, label="‖∂score/∂x‖")
    ax.set_title("Gradient norm (cluster)", fontsize=10)
    ax.axis("off")

    # 0-1: Top genes by |mean gradient|
    ax = axes[0, 1]
    n_top = len(top_idx)
    colors = ["#F44336" if v < 0 else "#2196F3" for v in top_vals]
    ax.barh(range(n_top), top_vals[::-1], color=colors[::-1], alpha=0.85)
    ax.set_yticks(range(n_top))
    ax.set_yticklabels(top_syms[::-1], fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Mean ∂score/∂x")
    ax.set_title(f"Top {n_top} genes by |mean gradient|\n"
                 f"(frac_expr>10%, |ρ_JEPA|>0.15)", fontsize=9)

    # 0-2: Gradient norm vs JEPA score
    ax = axes[0, 2]
    rho, pval = stats.spearmanr(grad_norm, jepa)
    ax.scatter(jepa, grad_norm, s=4, alpha=0.5,
               c=["#F44336" if c else "#2196F3" for c in is_cond], rasterized=True)
    ax.set_xlabel("JEPA score (low = aberrant)")
    ax.set_ylabel("‖∂score/∂x‖")
    ax.set_title(f"Gradient norm vs JEPA\nSpearman ρ={rho:+.3f}  p={pval:.2e}", fontsize=10)

    # 1-0: IPF mean gradient vs Normal mean gradient (per gene)
    ax = axes[1, 0]
    lim = max(np.abs(g_ipf).max(), np.abs(g_norm_c).max()) * 1.05
    ax.scatter(g_norm_c, g_ipf, s=3, alpha=0.3, c="gray", rasterized=True)
    # highlight top genes
    for idx in order_abs[:10]:
        ax.annotate(gene_syms[idx],
                    (g_norm_c[idx], g_ipf[idx]),
                    fontsize=6, alpha=0.8)
    rho2, _ = stats.spearmanr(g_norm_c, g_ipf)
    ax.axline((0, 0), slope=1, color="red", lw=0.8, ls="--")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Mean grad — Normal cells")
    ax.set_ylabel(f"Mean grad — {cond_label} cells")
    ax.set_title(f"Gradient direction: {cond_label} vs Normal\nSpearman ρ={rho2:+.3f}", fontsize=10)

    # 1-1: PCA coloured by JEPA score
    ax = axes[1, 1]
    sc2 = ax.scatter(G_pca[:, 0], G_pca[:, 1], c=jepa, cmap="viridis",
                     s=8, alpha=0.7, rasterized=True)
    plt.colorbar(sc2, ax=ax, label="JEPA score")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("PCA of gradient matrix (by JEPA)", fontsize=10)

    # 1-2: PCA coloured by condition
    ax = axes[1, 2]
    ax.scatter(G_pca[~is_ipf, 0], G_pca[~is_ipf, 1], c="#2196F3",
               s=8, alpha=0.7, label="Normal", rasterized=True)
    ax.scatter(G_pca[is_ipf, 0],  G_pca[is_ipf, 1],  c="#F44336",
               s=8, alpha=0.7, label=cond_label, rasterized=True)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title(f"PCA of gradient matrix (by condition)", fontsize=10)
    ax.legend(fontsize=8, markerscale=2)

    plt.tight_layout()
    out = os.path.join(out_dir, f"gradient_attribution_{cluster_name}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


# ── Gradient-vector decomposition ─────────────────────────────────────────────
def decompose_cluster(G, X_cl, jepa_cl, scores_full, X_full, is_cl,
                      gene_syms, var_names, cells, n_sub, out_dir, cl_id):
    """
    Cluster per-cell gradient vectors into n_sub sub-clusters.
    For each sub-cluster run attribution and save CSV + print top genes.
    """
    print(f"\n  Decomposing cluster {cl_id} into {n_sub} sub-clusters via G-space k-means ...")

    # Normalise gradient vectors, PCA, then k-means
    G_norm = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
    n_pca  = min(30, G_norm.shape[0] - 1, G_norm.shape[1])
    pca    = PCA(n_components=n_pca)
    G_pca  = pca.fit_transform(G_norm)
    km     = KMeans(n_clusters=n_sub, n_init=20, random_state=42)
    sub_labels = km.fit_predict(G_pca)

    sub_summaries = []
    for sub in range(n_sub):
        mask      = sub_labels == sub
        n_sub_cl  = int(mask.sum())
        G_sub     = G[mask]
        X_sub     = X_cl[mask]
        jepa_sub  = jepa_cl[mask]

        g_mean_sub = G_sub.mean(0)
        rho_sub    = np.array([
            stats.spearmanr(X_sub[:, j], jepa_sub).statistic
            for j in range(X_sub.shape[1])
        ])
        mean_expr_rest_sub = X_full[~is_cl].mean(0)

        df_sub = pd.DataFrame({
            "gene_id":        var_names,
            "symbol":         gene_syms,
            "mean_grad":      g_mean_sub,
            "abs_mean_grad":  np.abs(g_mean_sub),
            "std_grad":       G_sub.std(0),
            "snr":            np.abs(g_mean_sub) / (G_sub.std(0) + 1e-7),
            "frac_positive":  (G_sub > 0).mean(0),
            "mean_expr":      X_sub.mean(0),
            "frac_expr":      (X_sub > 0).mean(0),
            "mean_expr_rest": mean_expr_rest_sub,
            "rho_jepa":       rho_sub,
        }).sort_values("abs_mean_grad", ascending=False).reset_index(drop=True)

        df_sub_filt = df_sub[
            (df_sub["frac_expr"] > 0.1) &
            (df_sub["rho_jepa"].abs() > 0.15)
        ].reset_index(drop=True)

        G_sub_norm  = G_sub / (np.linalg.norm(G_sub, axis=1, keepdims=True) + 1e-8)
        sub_consist = float((G_sub_norm @ G_sub_norm.T).mean())

        csv_path = os.path.join(out_dir, f"gene_attribution_{cl_id}_sub{sub}.csv")
        df_sub.to_csv(csv_path, index=False)
        csv_filt_path = os.path.join(out_dir, f"gene_attribution_{cl_id}_sub{sub}_filtered.csv")
        df_sub_filt.to_csv(csv_filt_path, index=False)

        top_gene = df_sub_filt.iloc[0]["symbol"] if len(df_sub_filt) > 0 else ""
        print(f"\n  Sub-cluster {sub}  n={n_sub_cl}  consistency={sub_consist:.3f}"
              f"  filtered={len(df_sub_filt)}  top={top_gene}")
        print(f"    Top negative (drive aberrance):")
        for _, row in df_sub_filt[df_sub_filt["mean_grad"] < 0].head(8).iterrows():
            print(f"      {row['symbol']:<14}  grad={row['mean_grad']:+.3f}  "
                  f"frac={row['frac_expr']:.2f}  rho={row['rho_jepa']:+.3f}")

        sub_summaries.append({
            "sub_cluster": sub, "n": n_sub_cl,
            "grad_consistency": sub_consist,
            "n_genes_filtered": len(df_sub_filt),
            "top_gene": top_gene,
        })

    return pd.DataFrame(sub_summaries)


# ── Partial correlation vs parent module ──────────────────────────────────────
def partial_corr_vs_module(X_cl, jepa_cl, gene_syms, module_genes):
    """
    For each gene g, compute the partial Spearman correlation with JEPA
    after removing variance explained by the parent-module genes.

    Method: residualize both JEPA and each gene column on the control matrix
    C = [module_gene_1, ..., module_gene_k, 1] via OLS, then Spearman on
    residuals.  np.linalg.lstsq solves all n_genes at once.

    Returns
    -------
    rho_partial : (n_genes,) float array — NaN for module genes themselves
    mod_idx     : list of gene indices used as controls
    """
    mod_idx = []
    for sym in module_genes:
        hits = np.where(gene_syms == sym)[0]
        if len(hits) == 0:
            print(f"  [partial_corr] Warning: '{sym}' not found in gene symbols — skipping")
        else:
            mod_idx.append(int(hits[0]))

    if not mod_idx:
        print("  [partial_corr] No module genes found — returning zeros")
        return np.zeros(X_cl.shape[1]), mod_idx

    # Control matrix: module gene expressions + intercept
    C = np.column_stack([X_cl[:, mod_idx], np.ones(len(X_cl))])   # (n, k+1)

    # Residualize JEPA on C
    beta_y  = np.linalg.lstsq(C, jepa_cl, rcond=None)[0]
    y_resid = jepa_cl - C @ beta_y                                  # (n,)

    # Residualize all genes on C at once
    beta_X  = np.linalg.lstsq(C, X_cl, rcond=None)[0]             # (k+1, n_genes)
    X_resid = X_cl - C @ beta_X                                    # (n, n_genes)

    rho_partial = np.array([
        stats.spearmanr(X_resid[:, j], y_resid).statistic
        for j in range(X_cl.shape[1])
    ])
    # Module genes themselves: partial rho is undefined (set to NaN)
    rho_partial[mod_idx] = np.nan

    return rho_partial, mod_idx


# ── Main ──────────────────────────────────────────────────────────────────────
def main(profile_name, use_expanded=False, decompose=False, n_subclusters=2,
         partial_corr=False, delta_grad=False,
         ig=False, ig_steps=20, ig_baseline="zeros",
         hotspot=False):
    P = PROFILES[profile_name]
    out_dir = P["out_dir"] + ("_expanded" if use_expanded else "")
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    grad_zone = "core+expanded" if use_expanded else "core"
    print(f"=== {profile_name.upper()} | {P['cell_type']} | gradient_zone={grad_zone} | device={device} ===")

    # Load data
    print("Loading data ...")
    adata_full = ad.read_h5ad(P["adata_path"])
    cells = adata_full[adata_full.obs["cell_type"] == P["cell_type"]].copy()
    n = len(cells)
    print(f"  {n:,} cells,  {cells.shape[1]:,} genes")

    scores  = cells.obs[ga.JEPA_COL].values.astype(np.float32)
    umap_all = cells.obsm["X_umap"].astype(np.float32)
    is_cond  = cells.obs[P["condition_col"]].values == P["condition_val"]
    gene_syms = get_gene_symbols(cells)

    # Load model
    print(f"Loading model from {P['model_path']} ...")
    model = load_model(P["model_path"], cells.shape[1], device)
    print(f"  Model loaded  (input_dim={cells.shape[1]})")

    # Hotspot analysis (optional — run once on full cell-type population)
    hs_result = None
    if hotspot:
        from hotspot_utils import run_hotspot_analysis
        print("\nRunning Hotspot analysis on full cell-type population ...")
        hs_result = run_hotspot_analysis(cells, latent_key="X_scjepa_proj")

    # Find clusters (same pipeline as gradient_analysis.py)
    print("\nFinding clusters ...")
    labels_full, labels_grad, n_clusters = find_clusters(cells, P)
    print(f"  {n_clusters} cluster(s) found")

    if n_clusters == 0:
        print("No clusters found — exiting.")
        return

    # Autocorrelation diagnostic
    print("\nAutocorrelation diagnostic ...")
    embs = np.array(cells.obsm[ga.EMB_KEY], dtype=np.float32)
    ga.autocorrelation_diagnostic(labels_full, embs, out_dir, n_clusters)

    # Get expression matrix
    X_full = ga.get_X(cells)                        # (n_cells, n_genes) float32

    cluster_summaries = []

    # Process each cluster
    for cl in range(n_clusters):
        is_cl = labels_full == cl
        n_cl  = int(is_cl.sum())
        cl_dir = os.path.join(out_dir, f"cluster_{cl}")
        os.makedirs(cl_dir, exist_ok=True)
        print(f"\n>>> Cluster {cl}  (n={n_cl:,})  -> {cl_dir}")

        is_grad = labels_grad == cl           # core + expanded zone (union)
        X_cl    = X_full[is_cl]
        X_grad  = X_full[is_grad]             # core + expanded
        jepa_cl   = scores[is_cl]
        jepa_grad = scores[is_grad]
        cond_cl = is_cond[is_cl]
        print(f"  Core: {n_cl:,}  |  Core+Expanded: {int(is_grad.sum()):,}")

        # Compute gradient attribution (core only, or core+expanded)
        X_for_grad  = X_grad  if use_expanded else X_cl
        jepa_for_grad = jepa_grad if use_expanded else jepa_cl
        n_for_grad  = len(X_for_grad)
        print(f"  Computing ∂(JEPA_score)/∂x on {grad_zone} ({n_for_grad:,} cells)  "
              f"[batch_size={BATCH_SIZE}, n_batches={(n_for_grad + BATCH_SIZE - 1) // BATCH_SIZE}] ...")
        G = compute_gradient_attribution(model, X_for_grad, device, BATCH_SIZE)
        print(f"  Gradient matrix: {G.shape}  "
              f"mean_norm={np.linalg.norm(G, axis=1).mean():.4f}")

        # Input × gradient (free — element-wise)
        IxG = G * X_for_grad                           # (n_cells, n_genes)

        # Integrated gradients (optional)
        if ig:
            if ig_baseline == "mean":
                # X_full is already restricted to this cell type (cells was filtered
                # upstream). ~is_cl selects non-cluster cells within the same type.
                baseline = X_full[~is_cl].mean(0)
                baseline_label = "mean(same-cell-type, non-cluster)"
            else:
                baseline = np.zeros(X_for_grad.shape[1], dtype=np.float32)
                baseline_label = "zeros"
            print(f"  Computing Integrated Gradients "
                  f"(n_steps={ig_steps}, baseline={baseline_label}) ...")
            IG = compute_ig_attribution(model, X_for_grad, baseline,
                                        device, n_steps=ig_steps,
                                        batch_size=BATCH_SIZE)
            print(f"  IG matrix: {IG.shape}  "
                  f"mean_|IG|={np.abs(IG).mean():.4f}")
        else:
            IG = None

        # Save gene attribution CSV
        g_mean = G.mean(0)
        rho_jepa_core = np.array([
            stats.spearmanr(X_cl[:, j], jepa_cl).statistic
            for j in range(X_cl.shape[1])
        ])
        rho_jepa_exp = np.array([
            stats.spearmanr(X_grad[:, j], jepa_grad).statistic
            for j in range(X_grad.shape[1])
        ])
        is_rest = ~(is_grad if use_expanded else is_cl)
        mean_expr_rest = X_full[is_rest].mean(0)

        # Optional: delta gradient vs random background cells of the same cell type
        if delta_grad:
            bg_pool = np.where(~is_cl)[0]
            n_bg    = min(len(X_for_grad), 500, len(bg_pool))
            rng     = np.random.default_rng(42)
            bg_idx  = rng.choice(bg_pool, size=n_bg, replace=False)
            X_bg    = X_full[bg_idx]
            print(f"  Computing background gradients on {n_bg} random non-cluster cells ...")
            G_bg      = compute_gradient_attribution(model, X_bg, device, BATCH_SIZE)
            g_mean_bg = G_bg.mean(0)
            delta_g   = g_mean - g_mean_bg
        else:
            delta_g = np.full(len(g_mean), np.nan)

        # Optional: partial correlation vs parent module (e.g. SPP1/LPL/FDX1 for MDM)
        module_genes = P.get("parent_module_genes", [])
        if partial_corr and module_genes:
            print(f"  Computing partial correlation vs module {module_genes} ...")
            rho_partial, mod_idx = partial_corr_vs_module(
                X_cl, jepa_cl, gene_syms, module_genes)
            print(f"  Module genes resolved: "
                  f"{[gene_syms[i] for i in mod_idx]}")
        else:
            rho_partial = np.full(X_cl.shape[1], np.nan)

        ixg_mean = IxG.mean(0)                              # input × gradient

        _nan = np.full(len(g_mean), np.nan)
        if IG is not None:
            ig_mean     = IG.mean(0)
            ig_std      = IG.std(0)
            ig_snr      = np.abs(ig_mean) / (ig_std + 1e-7)
            # fraction of cells where this gene drives the score DOWN (negative IG)
            ig_frac_neg = (IG < 0).mean(0)
        else:
            ig_mean = ig_std = ig_snr = ig_frac_neg = _nan

        df_attr = pd.DataFrame({
            "gene_id":           cells.var_names,
            "symbol":            gene_syms,
            "mean_grad":         g_mean,
            "abs_mean_grad":     np.abs(g_mean),
            "std_grad":          G.std(0),
            "snr":               np.abs(g_mean) / (G.std(0) + 1e-7),
            "frac_positive":     (G > 0).mean(0),
            "mean_expr":         X_for_grad.mean(0),
            "frac_expr":         (X_for_grad > 0).mean(0),
            "mean_expr_rest":    mean_expr_rest,
            "rho_jepa":          rho_jepa_core,
            "rho_jepa_exp":      rho_jepa_exp,
            "rho_partial":       rho_partial,
            "delta_grad":        delta_g,
            "abs_delta_grad":    np.abs(delta_g),
            "inputxgrad_mean":   ixg_mean,
            "abs_inputxgrad":    np.abs(ixg_mean),
            # IG columns: mean + per-cell variability stats
            "ig_mean":           ig_mean,
            "abs_ig_mean":       np.abs(ig_mean),
            "ig_std":            ig_std,        # cell-to-cell spread of IG
            "ig_snr":            ig_snr,        # |mean| / std — directional consistency
            "ig_frac_neg":       ig_frac_neg,   # fraction of cells where gene drives score DOWN
        }).sort_values("abs_mean_grad", ascending=False).reset_index(drop=True)
        # Hotspot annotation (optional)
        if hs_result is not None:
            from hotspot_utils import annotate_attribution_df, compute_module_summary
            df_attr = annotate_attribution_df(df_attr, hs_result)

        csv_out = os.path.join(cl_dir, "gene_attribution.csv")
        df_attr.to_csv(csv_out, index=False)
        print(f"  Saved {csv_out}")

        # Filter: base criteria + partial rho when available
        base_filt = (df_attr["frac_expr"] > 0.1) & (df_attr["rho_jepa"].abs() > 0.15)
        if partial_corr and module_genes:
            partial_filt = df_attr["rho_partial"].abs() > 0.10
            df_filt = df_attr[base_filt & partial_filt].reset_index(drop=True)
        else:
            df_filt = df_attr[base_filt].reset_index(drop=True)
        csv_filt_out = os.path.join(cl_dir, "gene_attribution_filtered.csv")
        df_filt.to_csv(csv_filt_out, index=False)
        print(f"\n  Top genes filtered (frac_expr>10%, |rho_jepa|>0.15)  "
              f"n_pass={len(df_filt)}/{len(df_attr)}  -> {csv_filt_out}")
        has_partial = partial_corr and module_genes
        def _fmt_row(row):
            s = (f"    {row['symbol']:<16}  mean_grad={row['mean_grad']:+.4f}  "
                 f"frac={row['frac_expr']:.2f}  rho_jepa={row['rho_jepa']:+.3f}  "
                 f"rho_exp={row['rho_jepa_exp']:+.3f}")
            if has_partial and not np.isnan(row["rho_partial"]):
                s += f"  rho_partial={row['rho_partial']:+.3f}"
            return s

        print(f"\n  Top genes (positive gradient — push toward normal):")
        for _, row in df_filt[df_filt["mean_grad"] > 0].head(10).iterrows():
            print(_fmt_row(row))
        print(f"\n  Top genes (negative gradient — drive aberrance):")
        for _, row in df_filt[df_filt["mean_grad"] < 0].head(10).iterrows():
            print(_fmt_row(row))

        # Hotspot-coherent filter + module summary
        n_hs_modules = 0
        n_hs_coherent = 0
        if hs_result is not None:
            hs_filt = base_filt & df_attr["hs_significant"]
            df_hs_filt = df_attr[hs_filt].reset_index(drop=True)
            n_hs_coherent = len(df_hs_filt)
            csv_hs = os.path.join(cl_dir, "gene_attribution_hotspot_filtered.csv")
            df_hs_filt.to_csv(csv_hs, index=False)
            print(f"\n  Hotspot-coherent genes (base filter + FDR<0.05): "
                  f"{n_hs_coherent}/{len(df_attr)}  -> {csv_hs}")
            if n_hs_coherent > 0:
                print(f"    {'symbol':<16}  {'abs_grad':>9}  {'rho_jepa':>9}  {'hs_FDR':>9}  {'module':>6}")
                for _, row in df_hs_filt.head(15).iterrows():
                    print(f"    {row['symbol']:<16}  {row['abs_mean_grad']:>9.4f}  "
                          f"{row['rho_jepa']:>+9.3f}  {row['hs_FDR']:>9.2e}  "
                          f"{int(row['hs_module']):>6}")

            # Module-level summary
            cluster_idx = np.where(is_cl)[0]
            df_mod = compute_module_summary(
                df_attr, hs_result, jepa_cl, cluster_idx,
                grad_col="abs_mean_grad", rho_col="rho_jepa",
            )
            if df_mod is not None and len(df_mod) > 0:
                n_hs_modules = len(df_mod)
                mod_csv = os.path.join(cl_dir, "module_gradient_summary.csv")
                df_mod.to_csv(mod_csv, index=False)
                print(f"\n  Gene modules (n={n_hs_modules})  -> {mod_csv}")
                for _, mrow in df_mod.iterrows():
                    print(f"    Module {int(mrow['module']):>2}  "
                          f"({int(mrow['n_genes'])} genes, {mrow['direction']})  "
                          f"grad={mrow['mean_abs_grad']:.4f}  "
                          f"rho_jepa={mrow['mean_rho_jepa']:.3f}  "
                          f"mod_score_rho={mrow['module_score_rho_jepa']:+.3f}  "
                          f"top: {mrow['top_genes']}")

        if delta_grad:
            df_delta = df_attr[base_filt].dropna(subset=["delta_grad"])
            df_delta = df_delta.reindex(df_delta["abs_delta_grad"].sort_values(ascending=False).index)
            print(f"\n  Top genes by |Δgradient| (cluster − background, filtered):")
            print(f"    {'symbol':<16}  {'delta_grad':>11}  {'mean_grad':>10}  {'rho_jepa':>9}")
            for _, row in df_delta.head(20).iterrows():
                print(f"    {row['symbol']:<16}  {row['delta_grad']:>+11.4f}  "
                      f"{row['mean_grad']:>+10.4f}  {row['rho_jepa']:>+9.3f}")

        # Input × gradient ranking (always) — unfiltered + filtered
        df_ixg_all = df_attr.copy().sort_values("abs_inputxgrad", ascending=False)
        df_ixg_filt = df_attr[base_filt].copy().sort_values("abs_inputxgrad", ascending=False)
        df_ixg_all.to_csv(os.path.join(cl_dir, "ranked_ixg.csv"), index=False)
        df_ixg_filt.to_csv(os.path.join(cl_dir, "ranked_ixg_filtered.csv"), index=False)
        print(f"\n  Input×gradient rankings saved: ranked_ixg.csv  |  ranked_ixg_filtered.csv")
        print(f"    {'symbol':<16}  {'ixg':>10}  {'mean_grad':>10}  {'rho_jepa':>9}")
        for _, row in df_ixg_filt.head(15).iterrows():
            print(f"    {row['symbol']:<16}  {row['inputxgrad_mean']:>+10.4f}  "
                  f"{row['mean_grad']:>+10.4f}  {row['rho_jepa']:>+9.3f}")

        # Integrated gradients ranking (when --ig) — unfiltered + filtered
        if ig and IG is not None:
            df_ig_all  = df_attr.dropna(subset=["ig_mean"]).copy().sort_values(
                "abs_ig_mean", ascending=False)
            df_ig_filt = df_attr[base_filt].dropna(subset=["ig_mean"]).copy().sort_values(
                "abs_ig_mean", ascending=False)
            df_ig_all.to_csv(os.path.join(cl_dir, "ranked_ig.csv"), index=False)
            df_ig_filt.to_csv(os.path.join(cl_dir, "ranked_ig_filtered.csv"), index=False)
            print(f"\n  IG rankings (n_steps={ig_steps}, baseline={ig_baseline}) saved: "
                  f"ranked_ig.csv  |  ranked_ig_filtered.csv")
            print(f"    {'symbol':<16}  {'IG':>10}  {'mean_grad':>10}  {'ixg':>10}  {'rho':>9}")
            for _, row in df_ig_filt.head(15).iterrows():
                print(f"    {row['symbol']:<16}  {row['ig_mean']:>+10.4f}  "
                      f"{row['mean_grad']:>+10.4f}  {row['inputxgrad_mean']:>+10.4f}  "
                      f"{row['rho_jepa']:>+9.3f}")

        # Gradient consistency (mean pairwise cosine similarity)
        G_norm = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
        consistency = float((G_norm @ G_norm.T).mean())
        print(f"\n  Gradient consistency (mean cosine sim): {consistency:.3f}")

        if decompose:
            decompose_cluster(
                G, X_cl, jepa_cl, scores, X_full, is_cl,
                gene_syms, cells.var_names, cells,
                n_sub=n_subclusters, out_dir=cl_dir, cl_id=cl,
            )

        cluster_summaries.append({
            "cluster":           cl,
            "n_core":            n_cl,
            "n_expanded":        int(is_grad.sum()),
            "mean_jepa":         float(jepa_cl.mean()),
            "std_jepa":          float(jepa_cl.std()),
            "pct_cond":          float(cond_cl.mean()),
            "grad_consistency":  consistency,
            "n_genes_filtered":  len(df_filt),
            "top_gene":          df_filt.iloc[0]["symbol"] if len(df_filt) > 0 else "",
            "top_gene_grad":     float(df_filt.iloc[0]["abs_mean_grad"]) if len(df_filt) > 0 else 0.0,
            "top20_mean_rho":    float(df_filt.head(20)["rho_jepa"].abs().mean()) if len(df_filt) > 0 else 0.0,
            **({"n_hs_modules": n_hs_modules, "n_hs_coherent_genes": n_hs_coherent} if hs_result is not None else {}),
        })

        # Plot
        is_plot = is_grad if use_expanded else is_cl
        plot_attribution(
            G, gene_syms, cells.var_names, jepa_for_grad, is_cond[is_plot],
            umap_all, is_plot,
            cluster_name=str(cl), P=P, out_dir=cl_dir, df_attr=df_attr,
        )

    summary_path = os.path.join(out_dir, "cluster_summary.csv")
    pd.DataFrame(cluster_summaries).to_csv(summary_path, index=False)
    print(f"\nCluster summary saved -> {summary_path}")
    print(pd.DataFrame(cluster_summaries).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="JEPA score gradient attribution for aberrant cell clusters")
    parser.add_argument("profile", choices=list(PROFILES.keys()))
    parser.add_argument("--expanded", action="store_true",
                        help="Compute gradients on core+expanded zone instead of core only")
    parser.add_argument("--decompose", action="store_true",
                        help="Decompose each cluster by clustering gradient vectors")
    parser.add_argument("--n_subclusters", type=int, default=2,
                        help="Number of sub-clusters for --decompose (default: 2)")
    parser.add_argument("--delta-grad", action="store_true",
                        help="Compute Δgradient = cluster mean grad − background mean grad "
                             "using up to 500 random same-cell-type non-cluster cells. "
                             "Adds delta_grad column and prints ranking by |Δgrad|.")
    parser.add_argument("--partial-corr", action="store_true",
                        help="Compute partial correlation of each gene with JEPA after "
                             "controlling for the profile's parent_module_genes "
                             "(MDM: SPP1, LPL, FDX1).  Adds rho_partial column and "
                             "requires |rho_partial| > 0.10 in filtered CSV.")
    parser.add_argument("--ig", action="store_true",
                        help="Compute Integrated Gradients: "
                             "IG_j(x) = (x_j−b_j) × avg_α[∂score/∂x_j(b+α(x−b))]. "
                             "Adds ig_mean and abs_ig_mean columns. "
                             "~20× slower than plain gradients.")
    parser.add_argument("--ig-steps", type=int, default=50,
                        help="Riemann sum steps for --ig (default: 50)")
    parser.add_argument("--ig-baseline", choices=["zeros", "mean"], default="mean",
                        help="IG baseline: 'mean' (mean of non-aberrant same-cell-type cells, "
                             "recommended) or 'zeros' (canonical but may hit degenerate "
                             "encoder geometry at all-zero input).  Default: mean")
    parser.add_argument("--hotspot", action="store_true",
                        help="Run Hotspot autocorrelation + module detection on JEPA "
                             "projection space. Annotates genes with spatial coherence "
                             "(hs_C, hs_FDR, hs_module) and outputs hotspot-filtered "
                             "gene lists and module-level gradient summaries.")
    args = parser.parse_args()
    main(args.profile, use_expanded=args.expanded,
         decompose=args.decompose, n_subclusters=args.n_subclusters,
         partial_corr=args.partial_corr, delta_grad=args.delta_grad,
         ig=args.ig, ig_steps=args.ig_steps, ig_baseline=args.ig_baseline,
         hotspot=args.hotspot)

"""
Local autocorrelation analysis of JEPA scores in embedding space.

Computes graph autocorrelation (Moran-style) for JEPA scores under multiple
transformations (raw, binary tail, logistic, bin-membership) with
permutation-based p-values.

Raw score autocorrelation is expected to be positive (score is derived from
the same representation), so it serves as a baseline smoothness check.
The primary analysis uses tail-emphasizing transforms to test whether
extreme low-score cells form coherent neighborhoods.

Usage:
    python scripts/jepa_score_autocorrelation.py \\
        --adata figures/lung/adata_with_embeddings.h5ad \\
        --cell-type "Monocyte-derived Mph" \\
        --output-dir ./autocorrelation_results
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import SCJEPA_PROJ_KEY, CELL_TYPE_KEY

# ── Constants ──────────────────────────────────────────────────────────────
JEPA_COL = "jepa_score"
BINARY_TAIL_PERCENTILES = [1, 5, 10, 20]


# ── Graph construction ─────────────────────────────────────────────────────
def _knn_faiss(embeddings: np.ndarray, k: int) -> np.ndarray:
    """Exact KNN using FAISS (CPU). Returns indices (N, k)."""
    import faiss

    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings.astype(np.float32))
    _, indices = index.search(embeddings.astype(np.float32), k + 1)
    return indices[:, 1:]  # drop self


def _knn_pynndescent(embeddings: np.ndarray, k: int) -> np.ndarray:
    """Approximate KNN using pynndescent. Returns indices (N, k)."""
    from pynndescent import NNDescent

    index = NNDescent(embeddings, n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
    indices, _ = index.neighbor_graph
    return indices[:, 1:]


def build_symmetric_knn_graph(embeddings: np.ndarray, k: int) -> sp.csr_matrix:
    """Build symmetric binary KNN adjacency from JEPA projections.

    Uses FAISS GPU if available, falls back to pynndescent.
    Symmetrizes via union: edge exists if i→j OR j→i in directed KNN.
    """
    try:
        import faiss  # noqa: F401
        print("  Using FAISS (CPU) for KNN")
        indices = _knn_faiss(embeddings, k)
    except ImportError:
        print("  Using pynndescent for KNN")
        indices = _knn_pynndescent(embeddings, k)

    N = embeddings.shape[0]
    rows = np.repeat(np.arange(N), k)
    cols = indices.ravel()
    data = np.ones(len(rows), dtype=np.float32)
    A = sp.csr_matrix((data, (rows, cols)), shape=(N, N))
    # Symmetrize: union (max)
    A = A.maximum(A.T).tocsr()
    A.data[:] = 1.0  # ensure binary
    return A


# ── Autocorrelation statistic ─────────────────────────────────────────────
def compute_graph_autocorrelation(
    z: np.ndarray, W: sp.csr_matrix, W_total: float = None
) -> float:
    """Moran-style graph autocorrelation with binary KNN weights.

    I = (N / W_total) * (z^T W z) / (z^T z)

    z must already be mean-centered. W_total can be precomputed for speed.
    """
    N = len(z)
    denom = z @ z
    if denom == 0:
        return np.nan
    if W_total is None:
        W_total = W.sum()
    numer = z @ W.dot(z)
    return (N / W_total) * numer / denom


def permutation_test(
    z: np.ndarray, W: sp.csr_matrix, n_perms: int = 999, rng=None
) -> dict:
    """Permutation test for graph autocorrelation.

    Shuffles z while keeping graph fixed. Returns observed statistic,
    null distribution, z-score, and both one-sided (positive clustering)
    and two-sided p-values.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    W_total = W.sum()
    observed = compute_graph_autocorrelation(z, W, W_total)
    null_dist = np.empty(n_perms)
    for i in range(n_perms):
        z_perm = rng.permutation(z)
        null_dist[i] = compute_graph_autocorrelation(z_perm, W, W_total)
    expected = np.nanmean(null_dist)
    std_null = np.nanstd(null_dist)
    z_score = (observed - expected) / std_null if std_null > 0 else 0.0
    # One-sided: positive clustering
    p_one = (np.sum(null_dist >= observed) + 1) / (n_perms + 1)
    # Two-sided
    p_two = (np.sum(np.abs(null_dist - expected) >= abs(observed - expected)) + 1) / (
        n_perms + 1
    )
    return dict(
        observed_I=observed,
        expected_I=expected,
        std_null=std_null,
        z_score=z_score,
        p_value_onesided=p_one,
        p_value_twosided=p_two,
        null_dist=null_dist,
    )


# ── Edge enrichment for binary indicators ──────────────────────────────────
def compute_edge_enrichment(binary: np.ndarray, W: sp.csr_matrix) -> dict:
    """Compute enrichment of same-label edges for a binary indicator.

    Returns observed low-low edge fraction, expected under random, and
    enrichment ratio.
    """
    p = binary.mean()
    total_edges = W.sum()
    low_low_edges = binary @ W.dot(binary)
    obs_frac = low_low_edges / total_edges if total_edges > 0 else 0.0
    exp_frac = p**2
    enrichment = obs_frac / exp_frac if exp_frac > 0 else np.nan
    return dict(
        obs_low_low_frac=obs_frac,
        exp_low_low_frac=exp_frac,
        enrichment_ratio=enrichment,
    )


# ── BH correction ─────────────────────────────────────────────────────────
def bh_correction(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction."""
    n = len(p_values)
    if n == 0:
        return np.array([])
    order = np.argsort(p_values)
    ranked_p = p_values[order]
    fdr = np.empty(n)
    fdr[-1] = ranked_p[-1]
    for i in range(n - 2, -1, -1):
        fdr[i] = min(fdr[i + 1], ranked_p[i] * n / (i + 1))
    fdr = np.clip(fdr, 0, 1)
    result = np.empty(n)
    result[order] = fdr
    return result


# ── Score transformations ──────────────────────────────────────────────────
def transform_raw(scores: np.ndarray) -> dict:
    """Standardize raw scores (baseline smoothness check)."""
    z = (scores - scores.mean()) / (scores.std() + 1e-12)
    return dict(name="raw", params="standardized", values=z, category="baseline")


def transform_binary_tail(scores: np.ndarray, percentile: float) -> dict:
    """Binary indicator: 1 if score ≤ percentile threshold, else 0. Centered."""
    threshold = np.percentile(scores, percentile)
    binary = (scores <= threshold).astype(np.float64)
    centered = binary - binary.mean()
    return dict(
        name=f"binary_tail_p{percentile:g}",
        params=f"≤{percentile}th pctile (thr={threshold:.3f})",
        values=centered,
        values_raw=binary,
        category="binary_tail",
    )


def transform_bin_membership(
    bin_labels: np.ndarray, bin_idx: int, n_bins: int
) -> dict:
    """One-hot indicator for a single quantile bin. Centered.

    bin_labels: pre-computed output of pd.qcut (integer bin assignments).
    """
    membership = (bin_labels == bin_idx).astype(np.float64)
    if membership.sum() == 0:
        return None
    centered = membership - membership.mean()
    return dict(
        name=f"bin_{bin_idx}_of_{n_bins}",
        params=f"quantile bin {bin_idx}/{n_bins} ({membership.mean():.1%} of cells)",
        values=centered,
        values_raw=membership,
        category="bin_membership",
    )


def transform_logistic(
    scores: np.ndarray, percentile: float, steepness: float
) -> dict:
    """Logistic S-curve emphasizing the low tail. Centered."""
    cutoff = np.percentile(scores, percentile)
    sigma = scores.std() + 1e-12
    a = steepness / sigma
    transformed = 1.0 / (1.0 + np.exp(-a * (cutoff - scores)))
    centered = transformed - transformed.mean()
    return dict(
        name=f"logistic_p{percentile:g}_a{steepness:g}",
        params=f"σ({steepness}·(p{percentile}-s)/σ)",
        values=centered,
        values_raw=transformed,
        category="logistic",
    )


# ── Main analysis ─────────────────────────────────────────────────────────
def run_all_transformations(
    scores: np.ndarray,
    W: sp.csr_matrix,
    n_perms: int,
    logistic_percentile: float,
    logistic_steepness: float,
    n_bins: int,
) -> tuple:
    """Run autocorrelation analysis for all score transformations.

    Returns (results_df, null_dists, transform_vals).
    """
    transforms = []

    # Raw (baseline)
    transforms.append(transform_raw(scores))

    # Binary tail indicators
    for pct in BINARY_TAIL_PERCENTILES:
        transforms.append(transform_binary_tail(scores, pct))

    # Bin membership (one test per bin)
    bin_labels = pd.qcut(scores, n_bins, labels=False, duplicates="drop")
    unique_bins = sorted(np.unique(bin_labels))
    for b in unique_bins:
        t = transform_bin_membership(bin_labels, b, n_bins)
        if t is not None:
            transforms.append(t)

    # Logistic
    transforms.append(
        transform_logistic(scores, logistic_percentile, logistic_steepness)
    )

    # Run tests
    results = []
    null_dists = {}
    transform_vals = {}
    rng = np.random.default_rng(42)

    for t in tqdm(transforms, desc="Autocorrelation tests"):
        z = t["values"]
        res = permutation_test(z, W, n_perms, rng=rng)
        null_dists[t["name"]] = res["null_dist"]
        transform_vals[t["name"]] = t

        row = dict(
            transformation=t["name"],
            category=t["category"],
            params=t["params"],
            observed_I=res["observed_I"],
            expected_I=res["expected_I"],
            z_score=res["z_score"],
            p_onesided=res["p_value_onesided"],
            p_twosided=res["p_value_twosided"],
        )

        # Edge enrichment for binary transforms
        if "values_raw" in t and t["category"] == "binary_tail":
            enrich = compute_edge_enrichment(t["values_raw"], W)
            row["edge_enrichment"] = enrich["enrichment_ratio"]
            row["obs_low_low_frac"] = enrich["obs_low_low_frac"]
            row["exp_low_low_frac"] = enrich["exp_low_low_frac"]

        results.append(row)

    df = pd.DataFrame(results)
    df["fdr_bh"] = bh_correction(df["p_onesided"].values)
    return df, null_dists, transform_vals


# ── Plotting ───────────────────────────────────────────────────────────────
def plot_results(
    adata,
    scores: np.ndarray,
    results_df: pd.DataFrame,
    null_dists: dict,
    transform_vals: dict,
    args,
    fig_path: str,
):
    """3x3 diagnostic figure."""
    umap_key = args.umap_key

    # Ensure UMAP exists (visualization only)
    if umap_key not in adata.obsm:
        print("Computing UMAP for visualization...")
        sc.pp.neighbors(adata, use_rep=args.embed_key, n_neighbors=args.k)
        sc.tl.umap(adata)
        umap_key = "X_umap"

    umap = adata.obsm[umap_key]

    # Find best binary tail transform (lowest p-value)
    binary_rows = results_df[results_df["category"] == "binary_tail"]
    best_binary_name = (
        binary_rows.loc[binary_rows["p_onesided"].idxmin(), "transformation"]
        if len(binary_rows) > 0
        else None
    )

    # Logistic transform name
    logistic_rows = results_df[results_df["category"] == "logistic"]
    logistic_name = logistic_rows.iloc[0]["transformation"] if len(logistic_rows) > 0 else None

    fig = plt.figure(figsize=(16, 14))
    gs = gridspec.GridSpec(3, 3, hspace=0.35, wspace=0.3)

    # ── Row 1: UMAPs ──
    # Panel (0,0): raw JEPA score
    ax = fig.add_subplot(gs[0, 0])
    sc_plot = ax.scatter(
        umap[:, 0], umap[:, 1], c=scores, cmap="plasma_r", s=1.5,
        rasterized=True, linewidths=0,
    )
    plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Raw JEPA score", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel (0,1): logistic transform
    ax = fig.add_subplot(gs[0, 1])
    if logistic_name and logistic_name in transform_vals:
        vals = transform_vals[logistic_name].get("values_raw", transform_vals[logistic_name]["values"])
        sc_plot = ax.scatter(
            umap[:, 0], umap[:, 1], c=vals, cmap="RdYlBu", s=1.5,
            rasterized=True, linewidths=0,
        )
        plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
        row = logistic_rows.iloc[0]
        ax.set_title(f"Logistic transform (I={row['observed_I']:.3f}, p={row['p_onesided']:.1e})", fontsize=8)
    else:
        ax.set_title("Logistic (N/A)", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel (0,2): best binary tail
    ax = fig.add_subplot(gs[0, 2])
    if best_binary_name and best_binary_name in transform_vals:
        vals = transform_vals[best_binary_name].get("values_raw", transform_vals[best_binary_name]["values"])
        sc_plot = ax.scatter(
            umap[:, 0], umap[:, 1], c=vals, cmap="coolwarm", s=1.5,
            rasterized=True, linewidths=0,
        )
        plt.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04)
        row = binary_rows.loc[binary_rows["transformation"] == best_binary_name].iloc[0]
        ax.set_title(
            f"Best binary tail: {best_binary_name}\n(I={row['observed_I']:.3f}, p={row['p_onesided']:.1e}, "
            f"enrich={row.get('edge_enrichment', np.nan):.1f}x)",
            fontsize=7,
        )
    else:
        ax.set_title("Binary tail (N/A)", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    # ── Row 2: Permutation null distributions ──
    for col_idx, (label, name) in enumerate(
        [("Raw", "raw"), ("Logistic", logistic_name), ("Best binary", best_binary_name)]
    ):
        ax = fig.add_subplot(gs[1, col_idx])
        if name and name in null_dists:
            null = null_dists[name]
            row = results_df[results_df["transformation"] == name].iloc[0]
            ax.hist(null, bins=50, alpha=0.7, color="steelblue", density=True)
            ax.axvline(row["observed_I"], color="red", lw=2, label=f"Observed I={row['observed_I']:.3f}")
            ax.axvline(row["expected_I"], color="gray", ls="--", lw=1, label=f"Expected={row['expected_I']:.3f}")
            ax.legend(fontsize=6)
            ax.set_title(f"{label}: p={row['p_onesided']:.1e}", fontsize=8)
        else:
            ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center")
            ax.set_title(label, fontsize=8)
        ax.set_xlabel("Graph autocorrelation", fontsize=7)
        ax.set_ylabel("Density", fontsize=7)

    # ── Row 3: Diagnostics ──
    # Panel (2,0): Score histogram with threshold lines
    ax = fig.add_subplot(gs[2, 0])
    ax.hist(scores, bins=80, alpha=0.7, color="gray", density=True)
    colors = ["red", "orange", "gold", "green"]
    for pct, c in zip(BINARY_TAIL_PERCENTILES, colors):
        thr = np.percentile(scores, pct)
        ax.axvline(thr, color=c, lw=1.5, ls="--", label=f"p{pct} = {thr:.2f}")
    ax.legend(fontsize=6)
    ax.set_title("JEPA score distribution + thresholds", fontsize=8)
    ax.set_xlabel("JEPA score", fontsize=7)
    ax.set_ylabel("Density", fontsize=7)

    # Panel (2,1): S-curve shape
    ax = fig.add_subplot(gs[2, 1])
    s_sorted = np.sort(scores)
    cutoff = np.percentile(scores, args.logistic_percentile)
    sigma = scores.std() + 1e-12
    a = args.logistic_steepness / sigma
    s_curve = 1.0 / (1.0 + np.exp(-a * (cutoff - s_sorted)))
    ax.plot(s_sorted, s_curve, color="darkblue", lw=1.5)
    ax.axvline(cutoff, color="red", ls="--", lw=1, label=f"cutoff (p{args.logistic_percentile:g})")
    ax.set_xlabel("JEPA score", fontsize=7)
    ax.set_ylabel("Logistic-transformed value", fontsize=7)
    ax.set_title(f"S-curve (steepness={args.logistic_steepness:g})", fontsize=8)
    ax.legend(fontsize=6)

    # Panel (2,2): Bar chart of all autocorrelation values
    ax = fig.add_subplot(gs[2, 2])
    names = results_df["transformation"].values
    obs_I = results_df["observed_I"].values
    sig = results_df["fdr_bh"].values < 0.05
    bar_colors = ["firebrick" if s else "lightgray" for s in sig]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, obs_I, color=bar_colors, edgecolor="black", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=5)
    ax.set_xlabel("Graph autocorrelation (I)", fontsize=7)
    ax.set_title("All transforms (red = FDR < 0.05)", fontsize=8)
    ax.invert_yaxis()

    fig.suptitle("JEPA Score Local Autocorrelation Analysis", fontsize=12, y=0.98)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {fig_path}")


# ── CLI ────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Local autocorrelation of JEPA scores in embedding space"
    )
    p.add_argument("--adata", required=True, help="Path to .h5ad file with JEPA scores and embeddings")
    p.add_argument("--cell-type", default=None, help="Subset to this cell type")
    p.add_argument("--cell-type-col", default=CELL_TYPE_KEY)
    p.add_argument("--k", type=int, default=30, help="KNN neighbors (default 30)")
    p.add_argument("--n-perms", type=int, default=999, help="Permutations (default 999)")
    p.add_argument("--output-dir", default="./autocorrelation_results")
    p.add_argument("--prefix", default="jepa_autocorr", help="Output file prefix")
    p.add_argument("--logistic-percentile", type=float, default=10,
                   help="Percentile for logistic cutoff (default 10)")
    p.add_argument("--logistic-steepness", type=float, default=5,
                   help="Steepness for logistic transform (default 5)")
    p.add_argument("--n-bins", type=int, default=5, help="Quantile bins (default 5)")
    p.add_argument("--jepa-col", default=JEPA_COL)
    p.add_argument("--embed-key", default=SCJEPA_PROJ_KEY)
    p.add_argument("--umap-key", default="X_umap")
    p.add_argument("--max-cells", type=int, default=50000,
                   help="Subsample to this many cells for large datasets (default 50000)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load ──
    print(f"Loading {args.adata} ...")
    adata = sc.read_h5ad(args.adata)
    print(f"  Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")

    if args.cell_type:
        mask = adata.obs[args.cell_type_col] == args.cell_type
        adata = adata[mask].copy()
        print(f"  Subset to '{args.cell_type}': {adata.shape[0]} cells")

    if args.jepa_col not in adata.obs:
        raise ValueError(f"Column '{args.jepa_col}' not found in adata.obs. "
                         f"Available: {list(adata.obs.columns)}")
    if args.embed_key not in adata.obsm:
        raise ValueError(f"Key '{args.embed_key}' not found in adata.obsm. "
                         f"Available: {list(adata.obsm.keys())}")

    # ── Subsample for large datasets ──
    if adata.shape[0] > args.max_cells:
        print(f"  Subsampling {adata.shape[0]} → {args.max_cells} cells")
        rng = np.random.default_rng(42)
        idx = rng.choice(adata.shape[0], args.max_cells, replace=False)
        adata = adata[idx].copy()

    scores = adata.obs[args.jepa_col].values.astype(np.float64)
    embeddings = np.array(adata.obsm[args.embed_key], dtype=np.float32)

    print(f"  Score range: [{scores.min():.3f}, {scores.max():.3f}], "
          f"mean={scores.mean():.3f}, std={scores.std():.3f}")

    # ── Build symmetric KNN graph ──
    print(f"Building symmetric KNN graph (k={args.k}) ...")
    W = build_symmetric_knn_graph(embeddings, args.k)
    n_edges = W.nnz
    print(f"  Graph: {W.shape[0]} nodes, {n_edges} edges "
          f"(avg degree {n_edges / W.shape[0]:.1f})")

    # ── Run all transformations ──
    print(f"Running autocorrelation tests ({args.n_perms} permutations each) ...")
    results_df, null_dists, transform_vals = run_all_transformations(
        scores, W, args.n_perms,
        args.logistic_percentile, args.logistic_steepness, args.n_bins,
    )

    # ── Save CSV ──
    csv_path = os.path.join(args.output_dir, f"{args.prefix}_summary.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Summary saved: {csv_path}")

    # ── Plot ──
    fig_path = os.path.join(args.output_dir, f"{args.prefix}_figure.png")
    plot_results(adata, scores, results_df, null_dists, transform_vals, args, fig_path)

    # ── Print summary ──
    print("\n" + "=" * 78)
    print("JEPA SCORE AUTOCORRELATION SUMMARY")
    print("=" * 78)
    print()
    print("NOTE: Raw score autocorrelation is a baseline smoothness check")
    print("      (expected positive since score is derived from the embedding).")
    print("      Primary results are the tail-focused transforms below.")
    print()

    cols = ["transformation", "observed_I", "z_score", "p_onesided", "fdr_bh"]
    extra = ["edge_enrichment"]
    show_cols = cols + [c for c in extra if c in results_df.columns]
    print(results_df[show_cols].to_string(index=False, float_format="%.4f"))
    print()

    # Highlight best binary tail result
    binary_rows = results_df[results_df["category"] == "binary_tail"]
    if len(binary_rows) > 0:
        best = binary_rows.loc[binary_rows["p_onesided"].idxmin()]
        print(f"Best binary tail: {best['transformation']}")
        print(f"  I = {best['observed_I']:.4f}, z = {best['z_score']:.2f}, "
              f"p = {best['p_onesided']:.1e}, FDR = {best['fdr_bh']:.1e}")
        if "edge_enrichment" in best and not np.isnan(best["edge_enrichment"]):
            print(f"  Low-low edge enrichment: {best['edge_enrichment']:.2f}x over random")
    print()


if __name__ == "__main__":
    main()

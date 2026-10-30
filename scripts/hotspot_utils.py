"""
Hotspot integration for gradient attribution pipeline.

Provides functions to:
1. Run Hotspot autocorrelation + module detection on JEPA projection space
2. Annotate gene attribution DataFrames with Hotspot results
3. Compute module-level gradient summaries
"""

from collections import namedtuple

import numpy as np
import pandas as pd
from scipy import stats

HotspotResult = namedtuple("HotspotResult", [
    "autocorr_df",      # DataFrame: index=gene_id, columns=[C, Z, Pval, FDR]
    "modules_sr",       # Series: gene_id -> module_id (-1 = unassigned), or None
    "module_scores_df", # DataFrame: cells x modules (per-cell activity), or None
])


def run_hotspot_analysis(
    cells,
    latent_key="X_scjepa_proj",
    n_neighbors=30,
    fdr_threshold=0.05,
    min_gene_threshold=20,
    n_jobs=4,
):
    """Run Hotspot autocorrelation and module detection.

    Parameters
    ----------
    cells : AnnData
        Full cell-type subset (log1p-CP10k in .X, with `latent_key` in .obsm).
    latent_key : str
        Key in cells.obsm for cell-cell similarity (default: JEPA projections).
    n_neighbors : int
        Number of neighbors for KNN graph.
    fdr_threshold : float
        FDR cutoff for selecting genes for local correlation / modules.
    min_gene_threshold : int
        Minimum genes per module for `create_modules`.
    n_jobs : int
        Parallel jobs for autocorrelation / local correlation.

    Returns
    -------
    HotspotResult
    """
    from hotspot import Hotspot

    # Filter zero-variance genes before Hotspot initialization
    import scipy.sparse as _sp
    X = cells.X
    if _sp.issparse(X):
        variances = np.asarray(X.power(2).mean(0) - np.square(X.mean(0))).ravel()
    else:
        variances = np.var(X, axis=0)
    zero_var = variances == 0
    if zero_var.any():
        n_drop = int(zero_var.sum())
        print(f"  [Hotspot] Filtering {n_drop} zero-variance genes ...")
        cells = cells[:, ~zero_var].copy()

    print("  [Hotspot] Initializing (model='none', latent=%s) ..." % latent_key)
    hs = Hotspot(
        cells,
        layer_key=None,               # use .X (log1p-CP10k normalized)
        model="none",                  # data is pre-standardized
        latent_obsm_key=latent_key,
    )

    print("  [Hotspot] Building KNN graph (k=%d) ..." % n_neighbors)
    hs.create_knn_graph(
        weighted_graph=True,
        n_neighbors=n_neighbors,
    )

    print("  [Hotspot] Computing autocorrelations ...")
    autocorr_df = hs.compute_autocorrelations(jobs=n_jobs)
    n_sig = int((autocorr_df["FDR"] < fdr_threshold).sum())
    print(f"  [Hotspot] {n_sig} / {len(autocorr_df)} genes with FDR < {fdr_threshold}")

    modules_sr = None
    module_scores_df = None

    if n_sig >= min_gene_threshold:
        sig_genes = autocorr_df.loc[autocorr_df["FDR"] < fdr_threshold].index.tolist()
        print(f"  [Hotspot] Computing local correlations on {len(sig_genes)} genes ...")
        hs.compute_local_correlations(sig_genes, jobs=n_jobs)

        print(f"  [Hotspot] Creating modules (min_gene_threshold={min_gene_threshold}) ...")
        modules_sr = hs.create_modules(
            min_gene_threshold=min_gene_threshold,
            core_only=True,
            fdr_threshold=fdr_threshold,
        )
        n_modules = len(set(modules_sr.values) - {-1})
        print(f"  [Hotspot] {n_modules} module(s) detected")

        if n_modules > 0:
            module_scores_df = hs.calculate_module_scores()
            print(f"  [Hotspot] Module scores computed: {module_scores_df.shape}")
    else:
        print(f"  [Hotspot] Too few significant genes ({n_sig}) for module detection — skipping.")

    return HotspotResult(
        autocorr_df=autocorr_df,
        modules_sr=modules_sr,
        module_scores_df=module_scores_df,
    )


def annotate_attribution_df(df_attr, hs_result, fdr_threshold=0.05):
    """Add Hotspot columns to an existing gene attribution DataFrame.

    Adds columns: hs_C, hs_Z, hs_FDR, hs_module, hs_significant.
    Modifies df_attr in place and also returns it.
    """
    ac = hs_result.autocorr_df

    # Build lookup by gene_id (index of autocorr_df)
    ac_lookup = ac[["C", "Z", "FDR"]].rename(
        columns={"C": "hs_C", "Z": "hs_Z", "FDR": "hs_FDR"}
    )

    df_attr = df_attr.merge(
        ac_lookup, left_on="gene_id", right_index=True, how="left"
    )
    df_attr["hs_significant"] = df_attr["hs_FDR"].lt(fdr_threshold).fillna(False)

    # Module assignment
    if hs_result.modules_sr is not None:
        mod_map = hs_result.modules_sr.rename("hs_module")
        df_attr = df_attr.merge(
            mod_map, left_on="gene_id", right_index=True, how="left"
        )
        df_attr["hs_module"] = df_attr["hs_module"].fillna(-1).astype(int)
    else:
        df_attr["hs_module"] = -1

    return df_attr


def compute_module_summary(
    df_attr,
    hs_result,
    jepa_scores_cluster,
    cluster_cell_indices,
    grad_col="abs_mean_grad",
    rho_col="rho_jepa",
):
    """Compute per-module gradient summary.

    Parameters
    ----------
    df_attr : DataFrame
        Annotated attribution DataFrame (must have hs_module column).
    hs_result : HotspotResult
        From run_hotspot_analysis.
    jepa_scores_cluster : array
        JEPA scores for cluster cells.
    cluster_cell_indices : array of int
        Indices of cluster cells within the full cell-type adata
        (used to index module_scores_df).
    grad_col : str
        Column name for absolute gradient magnitude.
    rho_col : str
        Column name for JEPA correlation.

    Returns
    -------
    DataFrame with one row per module, or None if no modules.
    """
    if hs_result.modules_sr is None or hs_result.module_scores_df is None:
        return None

    module_ids = sorted(set(df_attr["hs_module"].values) - {-1})
    if not module_ids:
        return None

    rows = []
    for mid in module_ids:
        mask = df_attr["hs_module"] == mid
        mod_genes = df_attr.loc[mask]

        n_genes = len(mod_genes)
        mean_abs_grad = mod_genes[grad_col].mean()
        mean_rho = mod_genes[rho_col].abs().mean()

        # Mean gradient direction (sign consensus)
        sign_col = grad_col.replace("abs_", "")  # mean_grad or smooth_mean_grad
        if sign_col in mod_genes.columns:
            mean_direction = "up" if mod_genes[sign_col].mean() > 0 else "down"
        else:
            mean_direction = "unknown"

        # Top 5 genes by gradient
        top5 = mod_genes.nlargest(5, grad_col)
        top_genes = ", ".join(top5["symbol"].values)

        # Module score correlation with JEPA score in cluster cells
        mod_score_rho = np.nan
        if mid in hs_result.module_scores_df.columns:
            ms = hs_result.module_scores_df[mid].values
            ms_cluster = ms[cluster_cell_indices]
            if len(ms_cluster) > 5:
                mod_score_rho = stats.spearmanr(ms_cluster, jepa_scores_cluster).statistic

        rows.append({
            "module": mid,
            "n_genes": n_genes,
            "mean_abs_grad": mean_abs_grad,
            "mean_rho_jepa": mean_rho,
            "module_score_rho_jepa": mod_score_rho,
            "direction": mean_direction,
            "top_genes": top_genes,
        })

    return pd.DataFrame(rows).sort_values("mean_abs_grad", ascending=False).reset_index(drop=True)

#!/usr/bin/env python3
"""
Gradient attribution vs differential expression for a low-JEPA-score program.

For a cluster found by the gradient_analysis pit-finding pipeline, compare two
gene rankings of the same cells:
  - gradient: |mean dS/dx| over the cluster, as written by
    jepa_gradient_attribution.py (cluster_<k>/gene_attribution.csv)
  - DE: Wilcoxon rank-sum, cluster vs the rest of the same cell type
    (scanpy rank_genes_groups on the log-normalized adata.X), by signed score

The cluster is not stored with barcodes; it is reproduced with find_clusters,
which needs only the precomputed jepa_score (obs) and X_scjepa_proj (obsm), so
no model forward pass is run. Its size is checked against cluster_summary.csv.

Usage (after jepa_gradient_attribution.py <profile> has been run):
    python scripts/program_gradient_vs_de.py cd4    # CD4 T cells   (CD177+ Treg program)
    python scripts/program_gradient_vs_de.py mdm    # Mo-derived Mph (profibrotic program)

Writes de_cluster<k>_vs_rest.csv and gradient_vs_de.csv to --out-dir
(default: the cluster's attribution directory).
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT  = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _SCRIPT_DIR)

import jepa_gradient_attribution as jga


def run_de(cells, in_cluster, cluster):
    """Wilcoxon DE of the cluster vs the rest of the cell type, most up first."""
    group = f"cluster_{cluster}"
    cells.obs["de_group"] = pd.Categorical(np.where(in_cluster, group, "rest"))
    sc.tl.rank_genes_groups(cells, groupby="de_group", groups=[group],
                            reference="rest", method="wilcoxon", pts=True)
    de = sc.get.rank_genes_groups_df(cells, group=group)
    ensg2sym = dict(zip(cells.var_names, jga.get_gene_symbols(cells)))
    de.insert(1, "symbol", de["names"].map(ensg2sym))
    de = de.rename(columns={"names": "gene_id"})
    return de.sort_values("scores", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile", choices=list(jga.PROFILES.keys()))
    parser.add_argument("--cluster", type=int, default=0)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--top", type=int, default=20,
                        help="genes to print, by gradient rank")
    args = parser.parse_args()

    os.chdir(_REPO_ROOT)  # get_gene_symbols reads mapped_genes.csv from here
    P = jga.PROFILES[args.profile]
    cl_dir = os.path.join(P["out_dir"], f"cluster_{args.cluster}")
    out_dir = args.out_dir or cl_dir
    os.makedirs(out_dir, exist_ok=True)

    attr = pd.read_csv(os.path.join(cl_dir, "gene_attribution.csv"))
    summary = pd.read_csv(os.path.join(P["out_dir"], "cluster_summary.csv"))
    n_expected = int(summary.loc[summary["cluster"] == args.cluster, "n_core"].iloc[0])

    print(f"Loading {P['adata_path']} ...")
    adata = ad.read_h5ad(P["adata_path"])
    cells = adata[adata.obs["cell_type"] == P["cell_type"]].copy()
    del adata
    print(f"  {P['cell_type']}: {cells.n_obs:,} cells, {cells.n_vars:,} genes")

    labels_full, _, _ = jga.find_clusters(cells, P)
    in_cluster = labels_full == args.cluster
    n_found = int(in_cluster.sum())
    if n_found != n_expected:
        raise SystemExit(f"cluster_{args.cluster} has {n_found} cells, but "
                         f"cluster_summary.csv says {n_expected}: clustering did not reproduce")
    print(f"  cluster_{args.cluster}: {n_found} cells (matches cluster_summary.csv)")

    de = run_de(cells, in_cluster, args.cluster)
    de.to_csv(os.path.join(out_dir, f"de_cluster{args.cluster}_vs_rest.csv"), index=False)

    # gene_attribution.csv is already sorted by |mean gradient|
    grad = attr[["gene_id", "symbol", "mean_grad", "abs_mean_grad"]].copy()
    grad["grad_rank"] = np.arange(1, len(grad) + 1)
    de_rank = de[["gene_id", "scores", "logfoldchanges", "pvals_adj", "pct_nz_group",
                  "pct_nz_reference"]].copy()
    de_rank["de_rank"] = np.arange(1, len(de_rank) + 1)
    both = grad.merge(de_rank, on="gene_id", how="left")
    both = both.rename(columns={"pct_nz_group": "frac_expr_in_program",
                                "pct_nz_reference": "frac_expr_in_rest"})
    out_csv = os.path.join(out_dir, "gradient_vs_de.csv")
    both.to_csv(out_csv, index=False)

    cols = ["symbol", "grad_rank", "de_rank", "mean_grad", "logfoldchanges",
            "frac_expr_in_program", "frac_expr_in_rest"]
    print(f"\n=== Top {args.top} genes by gradient, with their DE rank ===")
    print(both.head(args.top)[cols].to_string(index=False, float_format="%.3g"))
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()

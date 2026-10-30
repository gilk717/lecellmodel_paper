"""
Prepare a raw atlas h5ad for LeCellModel training by subsetting to a pre-computed HVG list
and writing a compact file with raw counts in X.

Usage
-----
# HLCA Core (downloaded from HCA Data Portal)
python scripts/prepare_atlas.py \
    --src /path/to/hlca_core_raw.h5ad \
    --hvg-list hvg_lists/hvg_2000_lung.txt \
    --out $PROJECT_ROOT/data/hlca_core_hvg_seurat_v3.h5ad \
    --batch-key batch \
    --cell-type-key cell_type

# Heart Cell Atlas v2 (downloaded from heartcellatlas.org)
python scripts/prepare_atlas.py \
    --src /path/to/heart_global_raw.h5ad \
    --hvg-list hvg_lists/hvg_3000_heart_global.txt \
    --out $PROJECT_ROOT/data/heart_global_hvg3000.h5ad \
    --batch-key batch \
    --cell-type-key cell_type \
    --counts-layer counts

Raw-count extraction priority:
  1. --counts-layer (explicit layer name, e.g. "counts")
  2. adata.raw  (if present, used for full-gene raw access)
  3. adata.X    (fallback; assumed to already be raw counts)
"""

import argparse
import os
import numpy as np
import scanpy as sc
import scipy.sparse


def load_hvg_list(path: str) -> list[str]:
    with open(path) as f:
        genes = [line.strip() for line in f if line.strip()]
    return genes


def extract_raw_counts(adata, gene_list: list[str], counts_layer: str | None):
    """Subset adata to gene_list and place raw counts in X."""
    if counts_layer is not None:
        if counts_layer not in adata.layers:
            raise ValueError(
                f"Layer '{counts_layer}' not found. Available: {list(adata.layers.keys())}"
            )
        print(f"  Extracting raw counts from layers['{counts_layer}']...")
        valid = [g for g in gene_list if g in adata.var_names]
        print(f"  Matched {len(valid)}/{len(gene_list)} HVGs in var_names")
        out = adata[:, valid].copy()
        X = adata[:, valid].layers[counts_layer]
        if scipy.sparse.issparse(X):
            out.X = X.astype(np.float32).tocsr()
        else:
            out.X = scipy.sparse.csr_matrix(X.astype(np.float32))
        del out.layers[counts_layer]
        return out

    if adata.raw is not None:
        print("  Extracting raw counts from adata.raw...")
        raw = adata.raw.to_adata()
        valid = [g for g in gene_list if g in raw.var_names]
        print(f"  Matched {len(valid)}/{len(gene_list)} HVGs in raw.var_names")
        out = raw[:, valid].copy()
        out.obs = adata.obs.copy()
        if not scipy.sparse.issparse(out.X):
            out.X = scipy.sparse.csr_matrix(out.X.astype(np.float32))
        else:
            out.X = out.X.astype(np.float32).tocsr()
        return out

    print("  WARNING: no .raw or --counts-layer specified; using X directly.")
    valid = [g for g in gene_list if g in adata.var_names]
    print(f"  Matched {len(valid)}/{len(gene_list)} HVGs in var_names")
    out = adata[:, valid].copy()
    if not scipy.sparse.issparse(out.X):
        out.X = scipy.sparse.csr_matrix(out.X.astype(np.float32))
    else:
        out.X = out.X.astype(np.float32).tocsr()
    return out


def main():
    parser = argparse.ArgumentParser(description="Subset atlas to HVGs for LeCellModel training")
    parser.add_argument("--src",           required=True, help="Path to raw source h5ad")
    parser.add_argument("--hvg-list",      required=True, help="Path to HVG gene list (.txt, one gene per line)")
    parser.add_argument("--out",           required=True, help="Output path for processed h5ad")
    parser.add_argument("--batch-key",     required=True, help="obs column name for batch labels")
    parser.add_argument("--cell-type-key", required=True, help="obs column name for cell type labels")
    parser.add_argument("--counts-layer",  default=None,  help="Layer name holding raw counts (e.g. 'counts')")
    args = parser.parse_args()

    print(f"Loading {args.src} ...")
    adata = sc.read_h5ad(args.src)
    print(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    if args.batch_key not in adata.obs.columns:
        raise SystemExit(f"--batch-key '{args.batch_key}' not found in obs. Available: {list(adata.obs.columns)}")
    if args.cell_type_key not in adata.obs.columns:
        raise SystemExit(f"--cell-type-key '{args.cell_type_key}' not found in obs. Available: {list(adata.obs.columns)}")

    gene_list = load_hvg_list(args.hvg_list)
    print(f"HVG list: {len(gene_list)} genes from {args.hvg_list}")

    out = extract_raw_counts(adata, gene_list, args.counts_layer)
    del adata

    # Standardize obs to only the required columns
    out.obs = out.obs[[args.batch_key, args.cell_type_key]].rename(
        columns={args.batch_key: "batch", args.cell_type_key: "cell_type"}
    )
    out.obs["batch"]     = out.obs["batch"].astype("category")
    out.obs["cell_type"] = out.obs["cell_type"].astype("category")

    # Verify raw counts (no negative values, integer-valued)
    sample = out.X[:1000] if scipy.sparse.issparse(out.X) else out.X[:1000]
    if scipy.sparse.issparse(sample):
        sample = sample.toarray()
    if sample.min() < 0:
        print("  WARNING: negative values in X — are these raw counts?")
    max_deviation = np.abs(sample - np.round(sample)).max()
    if max_deviation > 0.1:
        print(f"  WARNING: non-integer values in X (max deviation {max_deviation:.3f}) — are these raw counts?")
    else:
        print("  ✓ X looks like raw counts (integer-valued)")

    # Mirror raw counts into layers['counts'] so scVI and other tools can find them
    out.layers["counts"] = out.X.copy()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"Writing {out.n_obs:,} cells x {out.n_vars:,} genes → {args.out}")
    out.write_h5ad(args.out)
    print("Done.")


if __name__ == "__main__":
    main()

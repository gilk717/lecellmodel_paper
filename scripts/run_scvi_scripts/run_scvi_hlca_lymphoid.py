"""
Run scVI + PCA on the HLCA lymphoid normal+IPF subset (3000 HVGs).
Architecture: n_hidden=256, n_layers=2, n_latent=40

Saves scVI model and a single adata with both embeddings (X_scvi, X_pca)
to figures/hlca_lymphoid_normal_ipf_scvi/.

obs_names are guaranteed to match
figures/hlca_lymphoid_normal_ipf/adata_with_embeddings_clean.h5ad
so the comparison script can do a direct index-aligned join.
"""

import os
import scanpy as sc
import scvi

import os as _os

def _root_path(*parts):
    root = _os.environ.get("PROJECT_ROOT")
    if root is None:
        raise RuntimeError("Set PROJECT_ROOT env var. See README.md.")
    return _os.path.join(root, *parts)


DATA_PATH  = _root_path("FullHLCA_lymphoid_normal_ipf.h5ad")
HVG_PATH   = _root_path("hvg_lists/hvg_3000_lymphoid_subset.txt")
CLEAN_PATH = _root_path("figures/hlca_lymphoid_normal_ipf/adata_with_embeddings_clean.h5ad")
OUTPUT_DIR = _root_path("figures/hlca_lymphoid_normal_ipf_scvi")

N_GENES = 3000
CELL_TYPE_KEY = "cell_type"
BATCH_KEY = "batch"


def load_hvg_list(path, max_genes):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()][:max_genes]


def extract_raw_counts(adata_full, gene_list):
    if adata_full.raw is not None:
        print("  Extracting raw counts from adata.raw...")
        raw_adata = adata_full.raw.to_adata()
        valid_genes = [g for g in gene_list if g in raw_adata.var_names]
        print(f"  Matched {len(valid_genes)}/{len(gene_list)} HVGs in raw")
        adata = raw_adata[:, valid_genes].copy()
        adata.obs = adata_full.obs.copy()
        del raw_adata, adata_full
    else:
        print("  WARNING: No raw data found, using X directly")
        valid_genes = [g for g in gene_list if g in adata_full.var_names]
        adata = adata_full[:, valid_genes].copy()
        del adata_full
    return adata


def load_data():
    print("Loading HLCA lymphoid normal+IPF subset...")
    gene_list = load_hvg_list(HVG_PATH, N_GENES)
    print(f"  HVGs from list: {len(gene_list)}")

    adata_full = sc.read_h5ad(DATA_PATH)
    adata = extract_raw_counts(adata_full, gene_list)
    adata.var_names_make_unique()

    # Keep only cells present in the clean LeCellModel adata
    print("  Filtering to cells in clean adata...")
    clean = sc.read_h5ad(CLEAN_PATH, backed="r")
    keep = set(clean.obs_names)
    clean.file.close()
    mask = adata.obs_names.isin(keep)
    adata = adata[mask].copy()
    print(f"  Cells after filter: {adata.n_obs:,}")

    import scipy.sparse as sp
    x_max = adata.X.toarray().max() if sp.issparse(adata.X) else adata.X.max()
    print(f"  X.max() = {x_max:.2f} (should be >50 for raw counts)")

    adata.obs[CELL_TYPE_KEY] = adata.obs["ann_finest_level"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset"].astype("category")

    print(f"  Shape: {adata.shape}")
    print(f"  Cell types: {adata.obs[CELL_TYPE_KEY].nunique()}")
    print(f"  Batches: {adata.obs[BATCH_KEY].nunique()}")
    return adata


def train_scvi(adata):
    print("\n" + "=" * 60)
    print("Training scVI (n_hidden=256, n_layers=2, n_latent=40)...")
    print("=" * 60)

    # Snapshot raw counts before setup_anndata touches anything
    import scipy.sparse as sp
    adata.layers["counts"] = adata.X.copy()

    scvi.model.SCVI.setup_anndata(adata, batch_key=BATCH_KEY)

    model = scvi.model.SCVI(
        adata,
        n_latent=40,
        n_hidden=256,
        n_layers=2,
        gene_likelihood="nb",
    )
    print(model)

    model.train(
        max_epochs=200,
        early_stopping=True,
        early_stopping_patience=15,
        batch_size=512,
    )

    adata.obsm["X_scvi"] = model.get_latent_representation()
    print("  scVI embedding added to adata.obsm['X_scvi']")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model_path = os.path.join(OUTPUT_DIR, "scvi_model")
    model.save(model_path, overwrite=True)
    print(f"  scVI model saved to {model_path}")

    return model


def compute_pca(adata, n_comps=50):
    print("\n" + "=" * 60)
    print(f"Computing PCA (n_comps={n_comps}) on log-normalized counts...")
    print("=" * 60)

    adata_tmp = adata.copy()
    sc.pp.normalize_total(adata_tmp, target_sum=1e4)
    sc.pp.log1p(adata_tmp)
    sc.pp.pca(adata_tmp, n_comps=n_comps, use_highly_variable=False)
    adata.obsm["X_pca"] = adata_tmp.obsm["X_pca"]
    del adata_tmp
    print(f"  PCA embedding added to adata.obsm['X_pca'] ({n_comps} dims)")


def main():
    adata = load_data()
    train_scvi(adata)
    compute_pca(adata, n_comps=50)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    adata_path = os.path.join(OUTPUT_DIR, "adata_with_scvi_pca.h5ad")
    adata.write_h5ad(adata_path)
    print(f"\nadata saved to {adata_path}")
    print("Embeddings: adata.obsm['X_scvi'], adata.obsm['X_pca']")
    print("Layers: counts (raw)")
    print("\nDone!")


if __name__ == "__main__":
    main()

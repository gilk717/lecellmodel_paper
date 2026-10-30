"""
One-off script: compute PCA, Harmony, Scanorama, scVI baselines for heart_global (2000 HVGs)
and save to figures/heart_global/adata_with_baselines.h5ad

Raw counts are in layers['counts']. Normalization happens here as needed.
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import scanpy as sc
import scvi
import harmonypy as hm
import scanorama
from config import SCJEPA_EMBED_KEY, SCJEPA_PROJ_KEY

import os as _os

def _root_path(*parts):
    root = _os.environ.get("PROJECT_ROOT")
    if root is None:
        raise RuntimeError("Set PROJECT_ROOT env var. See README.md.")
    return _os.path.join(root, *parts)


parser = argparse.ArgumentParser()
parser.add_argument("--save-dir", default=_root_path("figures/heart_global"),
                    help="Output directory; also used to find adata_with_embeddings_clean.h5ad for LeCellModel merge")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

np.random.seed(args.seed)
scvi.settings.seed = args.seed

DATA_PATH  = _root_path("data/heart_global_hvg2000.h5ad")
OUT_PATH   = os.path.join(args.save_dir, "adata_with_baselines_final.h5ad")
LECELLMODEL_PATH = os.path.join(args.save_dir, "adata_with_embeddings_clean.h5ad")
os.makedirs(args.save_dir, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading...")
adata = sc.read_h5ad(DATA_PATH)
adata.obs['batch']     = adata.obs['batch'].astype('category')
adata.obs['cell_type'] = adata.obs['cell_type'].astype('category')
# X = raw counts (float32 csr), counts layer is the same
print(f"  {adata.shape}, batches={adata.obs['batch'].nunique()}")

# If output already exists, copy over any previously computed embeddings
if os.path.exists(OUT_PATH):
    print(f"Found existing {OUT_PATH}, loading pre-computed embeddings...")
    existing = sc.read_h5ad(OUT_PATH)
    for key in existing.obsm.keys():
        adata.obsm[key] = existing.obsm[key]
        print(f"  Loaded existing {key}")
    del existing

# ── PCA ───────────────────────────────────────────────────────────────────────
if 'X_pca' not in adata.obsm:
    print("Normalizing for PCA...")
    adata_norm = adata.copy()
    sc.pp.normalize_total(adata_norm, target_sum=1e4)
    sc.pp.log1p(adata_norm)
    print("Running PCA (unscaled — for PCR reference and PCA baseline)...")
    sc.tl.pca(adata_norm, n_comps=50)
    adata.obsm['X_pca'] = np.array(adata_norm.obsm['X_pca'])
    sc.pp.scale(adata_norm, max_value=10)
    sc.tl.pca(adata_norm, n_comps=50)
    adata.obsm['X_pca_scaled'] = np.array(adata_norm.obsm['X_pca'])
    del adata_norm
    print(f"  PCA done: {adata.obsm['X_pca'].shape}")
else:
    print("Skipping PCA (already present)")

# ── Harmony ───────────────────────────────────────────────────────────────────
if 'X_harmony' not in adata.obsm:
    print("Running Harmony...")
    harmony_input = adata.obsm.get('X_pca_scaled', adata.obsm['X_pca'])
    ho = hm.run_harmony(harmony_input, adata.obs, 'batch')
    adata.obsm['X_harmony'] = np.array(ho.Z_corr)
    print(f"  Harmony done: {adata.obsm['X_harmony'].shape}")
else:
    print("Skipping Harmony (already present)")

# ── Scanorama ─────────────────────────────────────────────────────────────────
if 'X_scanorama' in adata.obsm:
    print("Skipping Scanorama (already present)")
else:
    print("Running Scanorama...")
    # Scanorama needs log-normalized dense matrices per batch (unscaled)
    adata_log = adata.copy()
    sc.pp.normalize_total(adata_log, target_sum=1e4)
    sc.pp.log1p(adata_log)

    batches      = adata_log.obs['batch'].cat.categories.tolist()
    batch_adatas = [adata_log[adata_log.obs['batch'] == b] for b in batches]
    batch_mats   = [a.X.toarray() if hasattr(a.X, 'toarray') else np.array(a.X) for a in batch_adatas]
    genes        = adata_log.var_names.tolist()

    corrected, _ = scanorama.integrate(batch_mats, [genes] * len(batches))
    del batch_mats, batch_adatas, adata_log

    scanorama_emb = np.zeros((adata.n_obs, corrected[0].shape[1]), dtype=np.float32)
    batch_labels  = adata.obs['batch'].values
    for i, b in enumerate(batches):
        mask = batch_labels == b
        scanorama_emb[mask] = corrected[i]
    adata.obsm['X_scanorama'] = scanorama_emb
    print(f"  Scanorama done: {adata.obsm['X_scanorama'].shape}")

# ── scVI ──────────────────────────────────────────────────────────────────────
FORCE_SCVI = True  # Set to True to re-run scVI even if already present
if 'X_scvi' in adata.obsm and not FORCE_SCVI:
    print("Skipping scVI (already present)")
else:
    print("Running scVI...")
    adata_scvi = adata.copy()
    adata_scvi.X = adata_scvi.layers['counts'].copy()  # raw counts
    scvi.model.SCVI.setup_anndata(adata_scvi, layer='counts', batch_key='batch')
    model = scvi.model.SCVI(adata_scvi, n_latent=40, n_hidden=256, n_layers=2)
    model.train(max_epochs=200, early_stopping=True)
    adata.obsm['X_scvi'] = model.get_latent_representation()
    print(f"  scVI done: {adata.obsm['X_scvi'].shape}")

if os.path.exists(LECELLMODEL_PATH):
    print(f"Merging LeCellModel embeddings from {LECELLMODEL_PATH}...")
    lecellmodel = sc.read_h5ad(LECELLMODEL_PATH)
    for key in (SCJEPA_PROJ_KEY, SCJEPA_EMBED_KEY):
        if key in lecellmodel.obsm:
            adata.obsm[key] = lecellmodel.obsm[key]
            print(f"  Copied {key}")
    del lecellmodel
else:
    print(f"WARNING: LeCellModel output not found at {LECELLMODEL_PATH}, skipping merge.")

print(f"Saving to {OUT_PATH}...")
adata.write_h5ad(OUT_PATH)
print("Done. obsm keys:", list(adata.obsm.keys()))

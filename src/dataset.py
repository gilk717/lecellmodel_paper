"""
Dataset loading and preprocessing for scJEPA.
Organized into: Torch Components, Preprocessing, Raw Loaders, and Public API.
"""

from __future__ import annotations

import torch
from typing import Callable, Dict, Optional
import scanpy as sc
from anndata import AnnData
import pandas as pd
import numpy as np
import scvi
from scvi.dataloaders import AnnDataLoader

from config import BATCH_KEY, CELL_TYPE_KEY, DatasetName, ExperimentConfig

import os as _os

def _root_path(*parts: str) -> str:
    """Resolve a path under $PROJECT_ROOT (repo root)."""
    root = _os.environ.get("PROJECT_ROOT")
    if root is None:
        raise RuntimeError(
            "Set the PROJECT_ROOT environment variable to the repository root. "
            "Data goes under $PROJECT_ROOT/data/ and outputs under $PROJECT_ROOT/figures/. "
            "See README.md for details."
        )
    return _os.path.join(root, *parts)


# =============================================================================
# 1. PREPROCESSING
# =============================================================================


def apply_qc(adata: AnnData, qc_params: Optional[Dict[str, float]] = None) -> AnnData:
    # Set defaults if not provided
    if qc_params is None:
        qc_params = {"min_genes": 10, "min_cells": 3, "max_mito": 20}

    print(f"Input shape: {adata.shape}")

    # --- 1. GENE QC ---
    sc.pp.filter_genes(adata, min_cells=qc_params["min_cells"])

    # --- 2. CELL QC ---
    adata.var["mt"] = adata.var_names.str.startswith(("MT-", "mt-"))
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )

    # Filter cells based on thresholds
    print("  Filtering low quality cells...")
    adata = adata[adata.obs.n_genes_by_counts >= qc_params["min_genes"], :]
    adata = adata[adata.obs.pct_counts_mt < qc_params["max_mito"], :]

    print(f"  Shape after QC: {adata.shape}")
    return adata


def standard_preprocessing(
    adata: sc.AnnData,
    cfg: ExperimentConfig,
) -> sc.AnnData:
    """
    Standard preprocessing. Note: This assumes adata is in RAM.
    """
    print(f"  Selecting {cfg.data.input_dim} Highly Variable Genes...")

    # Seurat_v3 expects raw counts. If we already logged, this would fail.
    # But since we use AnnDataLoader, we keep raw counts in X.
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=cfg.data.input_dim,
        subset=True,
        flavor="seurat_v3",
        batch_key=BATCH_KEY if BATCH_KEY in adata.obs else None,
    )

    return adata


# =============================================================================
# 2. PRIVATE HELPERS
# =============================================================================


def _load_hvg_list(path: str, max_genes) -> list:
    with open(path) as f:
        gene_list = [line.strip() for line in f if line.strip()]
    return gene_list[:max_genes]


def _check_raw_counts(adata: AnnData) -> None:
    if hasattr(adata.X, 'toarray'):
        x_max = adata.X.toarray().max()
    else:
        x_max = adata.X.max()
    print(f"  X.max() = {x_max:.2f} (should be >50 for raw counts)")


def _extract_raw_counts(adata_full: AnnData, gene_list: list) -> AnnData:
    if adata_full.raw is not None:
        print("  Extracting RAW COUNTS from adata.raw...")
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


# =============================================================================
# 3. RAW DATA LOADERS
# =============================================================================


def _load_pbmc3k(**kwargs) -> AnnData:
    adata = sc.datasets.pbmc3k_processed()
    # pbmc3k_processed() has normalized X; raw counts are stored in adata.raw
    if adata.raw is not None:
        raw_adata = adata.raw.to_adata()
        raw_adata.obs = adata.obs.copy()
        adata = raw_adata
    else:
        raise ValueError("pbmc3k_processed() has no .raw — cannot recover raw counts.")
    adata.obs[CELL_TYPE_KEY] = adata.obs["louvain"]
    adata.obs[BATCH_KEY] = "batch_0"
    return adata


def _load_pbmc_scvi(**kwargs) -> AnnData:
    adata = scvi.data.pbmc_dataset()
    adata.obs[CELL_TYPE_KEY] = adata.obs["str_labels"]
    return adata


def _load_heart(**kwargs) -> AnnData:
    adata = scvi.data.heart_cell_atlas_subsampled()
    # Use cell_source as batch (avoids confounding with cell type)
    if "cell_source" in adata.obs.columns:
        adata.obs[BATCH_KEY] = adata.obs["cell_source"].astype("category")
    elif "donor" in adata.obs.columns:
        adata.obs[BATCH_KEY] = adata.obs["donor"].astype("category")
    return adata


def _load_small_lung(**kwargs) -> AnnData:
    adata = sc.read_h5ad(_root_path("data/lung_atlas.h5ad"))
    # Use cell_source as batch (avoids confounding with cell type)
    # data is log normalized, so we need to use counts
    if 'counts' in adata.layers:
        print("  Moving raw counts from layers['counts'] to X for HVG selection...")
        adata.X = adata.layers['counts'].copy()
    return adata


def _load_immune(**kwargs) -> AnnData:
    """Load Immune_ALL_human dataset (33K cells, 12K genes)"""
    from scipy import sparse
    path = _root_path("Immune_ALL_human.h5ad")
    adata = sc.read_h5ad(path)
    adata.obs_names_make_unique()
    
    # X contains normalized data, but HVG selection needs raw counts
    # Move raw counts from layers['counts'] to X and convert to proper integer type
    if 'counts' in adata.layers:
        print("  Moving raw counts from layers['counts'] to X for HVG selection...")
        counts = adata.layers['counts']
        
        # Verify counts are actually integers (stored as floats)
        # Sample a few non-zero values to check
        sample_size = min(10000, counts.size)
        if sparse.issparse(counts):
            sample_vals = counts.data[:sample_size]
        else:
            flat = counts.flatten()
            sample_vals = flat[flat > 0][:sample_size]
        
        # Check if values are close to integers (tolerance for floating point errors)
        max_deviation = np.max(np.abs(sample_vals - np.round(sample_vals)))
        if max_deviation > 0.01:
            print(f"  WARNING: Counts layer has non-integer values (max deviation: {max_deviation:.4f})")
            print(f"  Sample values: {sample_vals[:10]}")
        
        # Round to integers and convert to float32 (standard dtype for compatibility)
        counts_float = np.round(counts).astype(np.float32)
        # Convert to sparse if needed for memory efficiency
        if not sparse.issparse(counts_float):
            adata.X = sparse.csr_matrix(counts_float)
        else:
            adata.X = counts_float.astype(np.float32)
    
    # Set standard keys
    adata.obs[CELL_TYPE_KEY] = adata.obs["final_annotation"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")
    
    return adata


def _load_immune_hum_mou(**kwargs) -> AnnData:
    """Load Immune_ALL_hum_mou dataset (98K cells, 8K genes, human + mouse)"""
    from scipy import sparse
    path = _root_path("Immune_ALL_hum_mou.h5ad")
    adata = sc.read_h5ad(path)
    adata.obs_names_make_unique()
    
    # X contains normalized data, move raw counts from layers['counts']
    if 'counts' in adata.layers:
        print("  Moving raw counts from layers['counts'] to X for HVG selection...")
        counts = adata.layers['counts']
        
        # Verify and convert to float32
        sample_size = min(10000, counts.size)
        if sparse.issparse(counts):
            sample_vals = counts.data[:sample_size]
        else:
            flat = counts.flatten()
            sample_vals = flat[flat > 0][:sample_size]
        
        max_deviation = np.max(np.abs(sample_vals - np.round(sample_vals)))
        if max_deviation > 0.01:
            print(f"  WARNING: Counts layer has non-integer values (max deviation: {max_deviation:.4f})")
        
        counts_float = np.round(counts).astype(np.float32)
        if not sparse.issparse(counts_float):
            adata.X = sparse.csr_matrix(counts_float)
        else:
            adata.X = counts_float.astype(np.float32)
    
    # Set standard keys
    adata.obs[CELL_TYPE_KEY] = adata.obs["final_annotation"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")
    
    print(f"  Human cells: {(adata.obs['species'] == 'Human').sum()}")
    print(f"  Mouse cells: {(adata.obs['species'] == 'Mouse').sum()}")

    return adata


def _load_heart_global(cfg: ExperimentConfig = None, **kwargs) -> AnnData:
    """Load full Heart Cell Atlas (704K cells, 32 batches, 12 cell types).

    Supports 2000 (default) or 3000 HVGs via cfg.data.input_dim.
    """
    n_hvg = cfg.data.input_dim if (cfg is not None and cfg.data.input_dim is not None) else 2000
    path = (
        _root_path("data/heart_global_hvg3000.h5ad")
        if n_hvg > 2000
        else _root_path("data/heart_global_hvg2000.h5ad")
    )
    print(f"Loading Heart Cell Atlas from {path}...")
    adata = sc.read_h5ad(path)
    adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")
    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    from scipy import sparse
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].astype(np.float32).tocsr()
    elif not sparse.issparse(adata.X):
        adata.X = sparse.csr_matrix(adata.X.astype(np.float32))
    else:
        adata.X = adata.X.astype(np.float32).tocsr()
    return adata


def _load_pancreas(**kwargs) -> AnnData:
    """Load human pancreas dataset (16K cells, 19K genes, 9 technologies)."""
    path = _root_path("human_pancreas_norm_complexBatch.h5ad")
    adata = sc.read_h5ad(path)
    adata.obs[CELL_TYPE_KEY] = adata.obs["celltype"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["tech"].astype("category")
    from scipy import sparse
    counts = adata.layers["counts"]
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(np.array(counts, dtype=np.float32))
    else:
        counts = counts.astype(np.float32).tocsr()
    adata.X = counts
    return adata


# =============================================================================
# 2. SMART LOADERS
# =============================================================================


def load_large_dataset(
    cfg,
    *,
    path: str,
    cell_type_col: str,
    batch_col: str,
    hvg_csv_path: str | None = None,
) -> AnnData:
    """
    Generic large dataset loader:
      - loads only HVGs (from CSV or computed)
      - keeps X as RAW COUNTS (extracts from adata.raw if needed)
      - sets obs[CELL_TYPE_KEY], obs[BATCH_KEY]
      - optionally creates GPU-resident tensors in adata.uns

    Returns in-memory AnnData.
    """

    # ----- 1) choose genes -----
    adata_meta = sc.read_h5ad(path, backed="r")
    var_names = adata_meta.var_names
    
    # Check if raw data exists and get its var_names
    has_raw = adata_meta.raw is not None
    if has_raw:
        raw_var_names = adata_meta.raw.var_names
        print(f"  Raw data available with {len(raw_var_names)} genes")
    del adata_meta

    if hvg_csv_path is not None:
        hvg_df = pd.read_csv(hvg_csv_path)
        # Use raw var_names if available, otherwise use main var_names
        reference_var_names = raw_var_names if has_raw else var_names
        
        if reference_var_names[0].startswith("ENSG"):
            gene_list = hvg_df["gene_id"].tolist()
        else:
            gene_list = hvg_df["gene_symbol"].tolist()

        gene_list = [g for g in gene_list if g in reference_var_names]
        if cfg.data.input_dim is not None:
            gene_list = gene_list[: cfg.data.input_dim]
        print(f"  HVGs from CSV: {len(gene_list)}")

    else:
        # compute HVGs (loads full var; still only loads once)
        raise NotImplementedError("HVG computation not implemented in this loader.")

    # ----- 2) load data and extract raw counts -----
    print("  Loading subset into RAM...")
    adata_full = sc.read_h5ad(path)
    adata = _extract_raw_counts(adata_full, gene_list)
    adata.var_names_make_unique()
    _check_raw_counts(adata)

    # ----- 3) standardize obs -----
    adata.obs[CELL_TYPE_KEY] = adata.obs[cell_type_col].astype("category")
    adata.obs[BATCH_KEY] = adata.obs[batch_col].astype("category")

    return adata


def _load_lung(
    cfg: ExperimentConfig,
    path=None,
) -> sc.AnnData:
    """Load pre-processed HLCA Core (HVG-subsetted, raw counts).

    Uses seurat_v3 batch-aware HVGs (2000 genes).
    """
    if path is None:
        path = _root_path("data/hlca_core_hvg_seurat_v3.h5ad")
    print(f"Loading pre-processed HLCA Core from {path}...")
    adata = sc.read_h5ad(path)
    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")
    print(f"  {adata.shape[0]} cells x {adata.shape[1]} genes")
    return adata


# def _load_lung(
#     cfg: ExperimentConfig,
#     path=None,
# ) -> sc.AnnData:
#     """Load pre-processed HLCA Core (HVG-subsetted, raw counts).
#
#     Supports 2000 (default) or 3000 HVGs via cfg.data.input_dim.
#     """
#     if path is None:
#         n_hvg = cfg.data.input_dim if cfg.data.input_dim is not None else 2000
#         path = (
#             _root_path("data/hlca_core_hvg3000.h5ad")
#             if n_hvg > 2000
#             else _root_path("data/hlca_core_hvg.h5ad")
#         )
#     print(f"Loading pre-processed HLCA Core from {path}...")
#     adata = sc.read_h5ad(path)
#     adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
#     adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")
#     print(f"  {adata.shape[0]} cells x {adata.shape[1]} genes")
#     return adata


def _load_ia(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load blood census"""
    from scipy import sparse
    path = _root_path("ia_2000hvgs.h5ad")
    adata = sc.read_h5ad(path)
    adata.obs_names_make_unique()

    # Recover raw counts if X is already normalized
    if adata.raw is not None:
        print("  Extracting RAW COUNTS from adata.raw...")
        raw_adata = adata.raw.to_adata()
        # Subset to the HVGs already selected in X
        valid_genes = [g for g in adata.var_names if g in raw_adata.var_names]
        raw_adata = raw_adata[:, valid_genes].copy()
        raw_adata.obs = adata.obs.copy()
        adata = raw_adata
    elif 'counts' in adata.layers:
        print("  Extracting RAW COUNTS from layers['counts']...")
        adata.X = adata.layers['counts'].copy()

    x_max = adata.X.data.max() if sparse.issparse(adata.X) else adata.X.max()
    print(f"  X.max() = {x_max:.2f} (should be >50 for raw counts)")
    if x_max < 50:
        raise ValueError(
            f"_load_ia: X.max()={x_max:.2f} — data appears already normalized. "
            "Raw counts are required. Check the h5ad file."
        )

    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["donor_id"].astype("category")
    return adata


def _load_tahoe(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load Tahoe dataset"""
    import os
    from scipy import sparse
    path = _root_path("plate1_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab_2000hvgs.h5ad")
    adata = sc.read_h5ad(path)
    # Make sure names are unique even when loading cached version
    adata.obs_names_make_unique()

    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_line"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["sublibrary"].astype("category")
    return adata


def _load_brain_census(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load brain census dataset (already HVG filtered to 2000 genes, ~3M cells)"""
    path = _root_path("train_brain_census_2k_cross_cohort_new.h5ad")
    print(f"Loading brain census from {path}...")
    print("  WARNING: This dataset has ~3.1M cells - loading may take a while")

    adata = sc.read_h5ad(path)
    adata.obs_names_make_unique()

    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset_id"].astype("category")

    print(f"  Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
    print(f"  Batches (datasets): {adata.obs[BATCH_KEY].nunique()}")
    print(f"  Cell types: {adata.obs[CELL_TYPE_KEY].nunique()}")
    return adata


def _load_tahoe_combined(cfg: ExperimentConfig, subsample_frac: float = 0.25, **kwargs) -> AnnData:
    """Load Tahoe combined dataset (plate1 + plate2) with plate as batch

    Args:
        subsample_frac: Fraction of cells to keep from each plate (default 0.25 = 1/4)
    """
    import anndata as ad
    import gc
    import os

    plate1_path = _root_path("plate1_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab_2000hvgs.h5ad")
    plate2_path = _root_path("plate2_filt_Vevo_Tahoe100M_WServicesFrom_ParseGigalab_2000hvgs.h5ad")
    temp1_path = "/tmp/tahoe_plate1_subset.h5ad"
    temp2_path = "/tmp/tahoe_plate2_subset.h5ad"
    temp_combined_path = "/tmp/tahoe_combined_temp.h5ad"

    # Process plate1: load backed, subsample, save
    print(f"  Loading plate1 (backed mode), subsampling to {subsample_frac:.0%}...")
    adata1 = ad.read_h5ad(plate1_path, backed='r')
    n_cells1 = adata1.n_obs
    n_keep1 = int(n_cells1 * subsample_frac)
    idx1 = np.random.choice(n_cells1, n_keep1, replace=False)
    idx1.sort()  # Keep sorted for efficient backed access
    adata1_subset = adata1[idx1].to_memory()
    adata1.file.close()
    del adata1
    adata1_subset.write_h5ad(temp1_path)
    print(f"    Plate1: {n_cells1} -> {n_keep1} cells")
    del adata1_subset
    gc.collect()

    # Process plate2: load backed, subsample, save
    print(f"  Loading plate2 (backed mode), subsampling to {subsample_frac:.0%}...")
    adata2 = ad.read_h5ad(plate2_path, backed='r')
    n_cells2 = adata2.n_obs
    n_keep2 = int(n_cells2 * subsample_frac)
    idx2 = np.random.choice(n_cells2, n_keep2, replace=False)
    idx2.sort()
    adata2_subset = adata2[idx2].to_memory()
    adata2.file.close()
    del adata2
    adata2_subset.write_h5ad(temp2_path)
    print(f"    Plate2: {n_cells2} -> {n_keep2} cells")
    del adata2_subset
    gc.collect()

    # Concatenate the subsampled files on disk
    print("  Concatenating subsampled plates on disk...")
    ad.experimental.concat_on_disk(
        [temp1_path, temp2_path],
        temp_combined_path,
        join="inner"
    )

    # Clean up temp subset files
    os.remove(temp1_path)
    os.remove(temp2_path)
    gc.collect()

    print("  Loading combined dataset...")
    adata = sc.read_h5ad(temp_combined_path)
    os.remove(temp_combined_path)

    # Note: concat_on_disk may output CSC format which is slower for row access.
    # We skip CSR conversion here to avoid OOM (tocsr briefly doubles memory).
    # Training will be ~2x slower but memory-safe.

    adata.obs_names_make_unique()
    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_line"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["plate"].astype("category")

    print(f"  Combined dataset: {adata.n_obs} cells, {adata.n_vars} genes")
    return adata

def _load_hlca_fibroblast(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load HLCA fibroblast/stromal subset (85K cells, 7 cell types).
    Uses pre-computed HVG list and extracts raw counts from .raw."""
    path = _root_path("FullHLCA_fibroblast_stromal_subset.h5ad")
    hvg_path = _root_path("hvg_lists/hvg_3000_clean.txt")

    print("Loading HLCA fibroblast subset...")

    gene_list = _load_hvg_list(hvg_path, cfg.data.input_dim)
    print(f"  HVGs from list: {len(gene_list)}")

    adata_full = sc.read_h5ad(path)
    adata = _extract_raw_counts(adata_full, gene_list)
    adata.var_names_make_unique()
    _check_raw_counts(adata)

    # Standardize obs
    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset"].astype("category")

    return adata


def _load_hlca_monocyte(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load HLCA monocyte/macrophage/DC subset (503K cells, 12 cell types).
    Uses pre-computed HVG list and extracts raw counts from .raw."""
    path = _root_path("FullHLCA_monocyte_subset.h5ad")
    hvg_path = _root_path("hvg_lists/hvg_3000_monocyte.txt")

    print("Loading HLCA monocyte subset...")

    gene_list = _load_hvg_list(hvg_path, cfg.data.input_dim)
    print(f"  HVGs from list: {len(gene_list)}")

    adata_full = sc.read_h5ad(path)
    adata = _extract_raw_counts(adata_full, gene_list)
    adata.var_names_make_unique()
    _check_raw_counts(adata)

    adata.obs[CELL_TYPE_KEY] = adata.obs["ann_finest_level"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset"].astype("category")

    return adata


def _load_hlca_monocyte_normal_ipf(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load HLCA monocyte subset filtered to normal + IPF only (374K cells).
    Uses pre-computed HVG list and extracts raw counts from .raw."""
    path = _root_path("FullHLCA_monocyte_normal_ipf.h5ad")
    hvg_path = _root_path("hvg_lists/hvg_3000_monocyte_normal_ipf.txt")
    hvg_path_2000 = _root_path("hvg_lists/hvg_2000_monocyte_normal_ipf.txt")
    print("Loading HLCA monocyte normal+IPF subset...")
    if cfg.data.input_dim == 2000:
        print("  Using 2000-HVG list")
        hvg_path = hvg_path_2000
    gene_list = _load_hvg_list(hvg_path, cfg.data.input_dim)
    print(f"  HVGs from list: {len(gene_list)}")

    adata_full = sc.read_h5ad(path)
    adata = _extract_raw_counts(adata_full, gene_list)
    adata.var_names_make_unique()
    _check_raw_counts(adata)

    adata.obs[CELL_TYPE_KEY] = adata.obs["ann_finest_level"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset"].astype("category")

    return adata


def _load_hlca_lymphoid(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load HLCA lymphoid subset (T/NK/B/plasma cells, all diseases).
    Uses pre-computed HVG list and extracts raw counts from .raw."""
    path = _root_path("FullHLCA_lymphoid_subset.h5ad")
    hvg_path = _root_path("hvg_lists/hvg_3000_lymphoid_subset.txt")

    print("Loading HLCA lymphoid subset...")

    gene_list = _load_hvg_list(hvg_path, cfg.data.input_dim)
    print(f"  HVGs from list: {len(gene_list)}")

    adata_full = sc.read_h5ad(path)
    adata = _extract_raw_counts(adata_full, gene_list)
    adata.var_names_make_unique()
    _check_raw_counts(adata)

    adata.obs[CELL_TYPE_KEY] = adata.obs["ann_finest_level"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset"].astype("category")

    return adata


def _load_hlca_lymphoid_normal_ipf(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load HLCA lymphoid subset filtered to normal + IPF only (192K cells).
    Uses pre-computed HVG list and extracts raw counts from .raw."""
    path = _root_path("FullHLCA_lymphoid_normal_ipf.h5ad")
    hvg_path = _root_path("hvg_lists/hvg_3000_lymphoid_subset.txt")

    print("Loading HLCA lymphoid normal+IPF subset...")

    gene_list = _load_hvg_list(hvg_path, cfg.data.input_dim)
    print(f"  HVGs from list: {len(gene_list)}")

    adata_full = sc.read_h5ad(path)
    adata = _extract_raw_counts(adata_full, gene_list)
    adata.var_names_make_unique()
    _check_raw_counts(adata)

    # Remove Kaminski_2020 (low-quality / problematic batch)
    n_before = adata.n_obs
    adata = adata[adata.obs["dataset"] != "Kaminski_2020"].copy()
    print(f"  Removed Kaminski_2020: {n_before - adata.n_obs:,} cells → {adata.n_obs:,} remaining")

    adata.obs[CELL_TYPE_KEY] = adata.obs["ann_finest_level"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset"].astype("category")

    return adata


def _load_blood_census(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load blood census dataset (13.4M cells, 2000 HVGs, raw counts as int16).

    Uses dataset_id (97 categories) as the batch column.
    The original 'batch' column is preserved as 'batch_orig'.
    No HVG selection needed — file is already filtered to 2000 HVGs.
    """
    path = _root_path("blood_census_2000hvg.h5ad")
    print(f"Loading blood census from {path}...")
    print("  WARNING: 13.4M cells x 2000 genes — loading will take a few minutes")

    adata = sc.read_h5ad(path)
    adata.obs_names_make_unique()

    # Clear any stale scvi manager that may have been saved into the h5ad from a
    # previous run (different batch column → different category list → scvi error)
    adata.uns.pop("_scvi", None)

    # Preserve original batch column before overwriting
    adata.obs["batch_orig"] = adata.obs["batch"].astype("category")

    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["dataset_id"].astype("category")

    print(f"  Loaded: {adata.n_obs:,} cells, {adata.n_vars} genes")
    print(f"  Batches (dataset_id): {adata.obs[BATCH_KEY].nunique()}")
    print(f"  Cell types: {adata.obs[CELL_TYPE_KEY].nunique()}")
    return adata


def _load_gse236581(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load GSE236581 (CRC immunotherapy, ~798K cells).
    Pre-processed h5ad with raw counts in layers['counts'] and X = log-normalized.
    Picks 2000-HVG or 3000-HVG file based on cfg.data.input_dim.
    """
    n_hvg = cfg.data.input_dim if cfg.data.input_dim in (2000, 3000) else 2000
    path = f_root_path("data/GSE236581/GSE236581_processed_{n_hvg}hvg.h5ad")
    print(f"Loading GSE236581 (n_hvg={n_hvg})...")

    adata = sc.read_h5ad(path)

    # Restore raw counts into X for the training pipeline
    adata.X = adata.layers["counts"].copy()
    _check_raw_counts(adata)

    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")

    print(f"  Shape: {adata.shape}, batches: {adata.obs[BATCH_KEY].nunique()}, cell types: {adata.obs[CELL_TYPE_KEY].nunique()}")
    return adata


def _load_gse236581_blood_census(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load GSE236581 subset to the 2000 blood-census HVGs (for fine-tuning).

    Gene order matches blood_census_2000hvg.h5ad exactly. Missing genes are
    zero-filled. Raw counts in both X and layers['counts'].
    """
    path = _root_path("data/GSE236581/GSE236581_blood_census_genes.h5ad")
    print(f"Loading GSE236581 (blood-census gene set)...")
    adata = sc.read_h5ad(path)
    _check_raw_counts(adata)
    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")
    print(f"  Shape: {adata.shape}, batches: {adata.obs[BATCH_KEY].nunique()}, cell types: {adata.obs[CELL_TYPE_KEY].nunique()}")
    return adata


def _load_gse236581_subset(cfg: ExperimentConfig, major_cell_type: str) -> AnnData:
    n_hvg = cfg.data.input_dim if cfg.data.input_dim in (2000, 3000) else 2000
    path = f_root_path("data/GSE236581/GSE236581_processed_{n_hvg}hvg.h5ad")
    print(f"Loading GSE236581 (MajorCellType={major_cell_type}, n_hvg={n_hvg})...")
    adata = sc.read_h5ad(path)
    adata = adata[adata.obs["MajorCellType"] == major_cell_type].copy()
    adata.X = adata.layers["counts"].copy()
    _check_raw_counts(adata)
    adata.obs[CELL_TYPE_KEY] = adata.obs["cell_type"].astype("category")
    adata.obs[BATCH_KEY] = adata.obs["batch"].astype("category")
    print(f"  Shape: {adata.shape}, batches: {adata.obs[BATCH_KEY].nunique()}, cell types: {adata.obs[CELL_TYPE_KEY].nunique()}")
    return adata


def _load_gse236581_mye(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load GSE236581 myeloid subset (MajorCellType == 'Mye')."""
    return _load_gse236581_subset(cfg, "Mye")


def _load_gse236581_t(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load GSE236581 T cell subset (MajorCellType == 'T')."""
    return _load_gse236581_subset(cfg, "T")



def _load_es_d0(cfg: ExperimentConfig, **kwargs) -> AnnData:
    """Load mouse ES cell CSV (genes x cells, raw UMI counts).

    Computes HVGs on the fly and force-includes Zscan4 family genes.
    """
    import re

    csv_path = "./GSM1599495_ES_d0_biorep_techrep1.csv"
    ZSCAN4_GENES = ["Zscan4a", "Zscan4b", "Zscan4c", "Zscan4d", "Zscan4f"]

    print(f"  Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path, index_col=0, header=None)
    # CSV is genes (rows) x cells (cols), transpose to cells x genes
    adata = AnnData(X=df.values.T.astype(np.float32))
    adata.var_names = pd.Index(df.index)
    adata.obs_names = pd.Index([f"cell_{i:05d}" for i in range(adata.n_obs)])
    adata.var_names_make_unique()
    print(f"  Shape: {adata.shape} (cells x genes)")

    # HVG selection
    n_hvg = cfg.data.input_dim if cfg.data.input_dim else 2000
    adata_hvg = adata.copy()
    sc.pp.normalize_total(adata_hvg, target_sum=1e4)
    sc.pp.log1p(adata_hvg)
    sc.pp.highly_variable_genes(adata_hvg, n_top_genes=n_hvg, flavor="seurat_v3",
                                 layer=None)
    hvg_set = set(adata_hvg.var_names[adata_hvg.var.highly_variable])
    del adata_hvg

    # Force-include Zscan4 genes
    zscan4_in_data = [g for g in adata.var_names if re.match(r"(?i)^Zscan4", g)]
    forced = [g for g in zscan4_in_data if g not in hvg_set]
    if forced:
        hvg_set.update(forced)
        print(f"  Force-included Zscan4 genes: {forced}")
    print(f"  HVGs: {len(hvg_set)} (including {len(zscan4_in_data)} Zscan4 genes)")

    # Subset to HVGs (raw counts)
    keep = [g for g in adata.var_names if g in hvg_set]
    adata = adata[:, keep].copy()

    # Single-sample: dummy batch and cell type
    adata.obs[CELL_TYPE_KEY] = pd.Categorical(["mESC"] * adata.n_obs)
    adata.obs[BATCH_KEY] = pd.Categorical(["ES_d0"] * adata.n_obs)

    print(f"  Final shape: {adata.shape}, X.max()={adata.X.max():.0f}")
    return adata


LOADER_REGISTRY: Dict[DatasetName, Callable[..., AnnData]] = {
    DatasetName.PBMC3K: _load_pbmc3k,
    DatasetName.PBMC_SCVI: _load_pbmc_scvi,
    DatasetName.HEART: _load_heart,
    DatasetName.LUNG: _load_lung,
    DatasetName.SMALL_LUNG: _load_small_lung,
    DatasetName.IA: _load_ia,
    DatasetName.TAHOE: _load_tahoe,
    DatasetName.TAHOE_COMBINED: _load_tahoe_combined,
    DatasetName.BRAIN_CENSUS: _load_brain_census,
    DatasetName.IMMUNE: _load_immune,
    DatasetName.IMMUNE_HUM_MOU: _load_immune_hum_mou,
    DatasetName.HLCA_FIBROBLAST: _load_hlca_fibroblast,
    DatasetName.HLCA_MONOCYTE: _load_hlca_monocyte,
    DatasetName.HLCA_MONOCYTE_NORMAL_IPF: _load_hlca_monocyte_normal_ipf,
    DatasetName.HLCA_LYMPHOID: _load_hlca_lymphoid,
    DatasetName.HLCA_LYMPHOID_NORMAL_IPF: _load_hlca_lymphoid_normal_ipf,
    DatasetName.ES_D0: _load_es_d0,
    DatasetName.GSE236581: _load_gse236581,
    DatasetName.GSE236581_BLOOD_CENSUS: _load_gse236581_blood_census,
    DatasetName.PANCREAS: _load_pancreas,
    DatasetName.HEART_GLOBAL: _load_heart_global,
    DatasetName.BLOOD_CENSUS: _load_blood_census,
    DatasetName.GSE236581_MYE: _load_gse236581_mye,
    DatasetName.GSE236581_T: _load_gse236581_t,
}


# =============================================================================
# 4. PUBLIC API
# =============================================================================
def load_dataset(cfg: ExperimentConfig, apply_preprocessing: bool = True) -> sc.AnnData:
    dataset_name = cfg.data.name
    dataset_enum = (
        dataset_name
        if isinstance(dataset_name, DatasetName)
        else DatasetName(dataset_name)
    )
    dataset_label = dataset_enum.value
    print(f"Loading dataset: {dataset_name}...")

    # Load data (All loaders now return in-memory AnnData)
    if dataset_name == DatasetName.LUNG:
        adata = _load_lung(cfg=cfg)
    elif dataset_name == DatasetName.IA:
        adata = _load_ia(cfg=cfg)
    elif dataset_name == DatasetName.BRAIN_CENSUS:
        adata = _load_brain_census(cfg=cfg)
    elif dataset_name == DatasetName.BLOOD_CENSUS:
        adata = _load_blood_census(cfg=cfg)
    elif dataset_name == DatasetName.HLCA_FIBROBLAST:
        adata = _load_hlca_fibroblast(cfg=cfg)
    elif dataset_name == DatasetName.HLCA_MONOCYTE:
        adata = _load_hlca_monocyte(cfg=cfg)
    elif dataset_name == DatasetName.HLCA_MONOCYTE_NORMAL_IPF:
        adata = _load_hlca_monocyte_normal_ipf(cfg=cfg)
    elif dataset_name == DatasetName.HLCA_LYMPHOID:
        adata = _load_hlca_lymphoid(cfg=cfg)
    elif dataset_name == DatasetName.HLCA_LYMPHOID_NORMAL_IPF:
        adata = _load_hlca_lymphoid_normal_ipf(cfg=cfg)
    elif dataset_name == DatasetName.ES_D0:
        adata = _load_es_d0(cfg=cfg)
    elif dataset_name == DatasetName.GSE236581:
        adata = _load_gse236581(cfg=cfg)
    elif dataset_name == DatasetName.GSE236581_BLOOD_CENSUS:
        adata = _load_gse236581_blood_census(cfg=cfg)
    elif dataset_name == DatasetName.GSE236581_MYE:
        adata = _load_gse236581_mye(cfg=cfg)
    elif dataset_name == DatasetName.GSE236581_T:
        adata = _load_gse236581_t(cfg=cfg)
    elif cfg.data.path:
        adata = sc.read_h5ad(cfg.data.path)
    elif dataset_name == DatasetName.TAHOE:
        adata = _load_tahoe(cfg=cfg)
    elif dataset_name == DatasetName.TAHOE_COMBINED:
        adata = _load_tahoe_combined(cfg=cfg)
    else:
        # Fallback to standard loaders for smaller datasets
        adata = LOADER_REGISTRY[DatasetName(dataset_name)]()

    # # Standardize batch column
    # if cfg.data.batch_key in adata.obs:
    #     adata.obs[BATCH_KEY] = adata.obs[cfg.data.batch_key].astype("category")

    # ---- held-out-donor experiments: drop donors from TRAINING only ----
    # Applied before the batch/condition category counts are taken, so the model
    # heads are sized for the data actually trained on.
    if getattr(cfg.data, "exclude_donors_file", None):
        dk = cfg.data.donor_key
        if dk not in adata.obs:
            raise ValueError(f"exclude_donors_file set but obs['{dk}'] missing")
        with open(cfg.data.exclude_donors_file) as fh:
            drop = {l.strip() for l in fh if l.strip()}
        present = set(adata.obs[dk].astype(str))
        missing = drop - present
        if missing:
            raise ValueError(f"{len(missing)} excluded donors not found in obs['{dk}'], "
                             f"e.g. {sorted(missing)[:3]} — wrong cohort or donor list?")
        keep = ~adata.obs[dk].astype(str).isin(drop).to_numpy()
        print(f"  HELD-OUT: excluding {len(drop)} donors -> dropping "
              f"{(~keep).sum():,} of {adata.n_obs:,} cells; {keep.sum():,} remain")
        adata = adata[keep].copy()
        for c in adata.obs.columns:
            if str(adata.obs[c].dtype) == "category":
                adata.obs[c] = adata.obs[c].cat.remove_unused_categories()

    # Pre-calculate batch count for the model head
    cfg.model.num_batches = len(adata.obs[BATCH_KEY].unique())

    # Pre-calculate condition category count for conditional adversary
    cond_key = cfg.adversary.condition_key or CELL_TYPE_KEY
    if cond_key in adata.obs:
        if not isinstance(adata.obs[cond_key].dtype, pd.CategoricalDtype):
            adata.obs[cond_key] = adata.obs[cond_key].astype("category")
        cfg.adversary.num_cell_types = len(adata.obs[cond_key].cat.categories)
    else:
        if cfg.adversary.conditional:
            raise ValueError(f"Condition key '{cond_key}' not found in adata.obs")
        cfg.adversary.num_cell_types = 1

    # We skip 'standard_preprocessing' for datasets that are already HVG filtered or need special handling
    if apply_preprocessing and dataset_name not in {DatasetName.LUNG, DatasetName.IA, DatasetName.TAHOE, DatasetName.TAHOE_COMBINED, DatasetName.BRAIN_CENSUS, DatasetName.IMMUNE_HUM_MOU, DatasetName.HLCA_FIBROBLAST, DatasetName.HLCA_MONOCYTE, DatasetName.HLCA_MONOCYTE_NORMAL_IPF, DatasetName.HLCA_LYMPHOID, DatasetName.HLCA_LYMPHOID_NORMAL_IPF, DatasetName.ES_D0, DatasetName.GSE236581, DatasetName.GSE236581_BLOOD_CENSUS, DatasetName.GSE236581_MYE, DatasetName.GSE236581_T, DatasetName.HEART_GLOBAL, DatasetName.BLOOD_CENSUS}:
        adata = standard_preprocessing(adata, cfg)
    elif apply_preprocessing and dataset_name == DatasetName.IMMUNE_HUM_MOU:
        # For cross-species data, need to normalize first due to extreme count values
        print(f"  Normalizing and selecting {cfg.data.input_dim} HVGs (cross-species, using seurat)...")
        # Store raw counts for later
        adata.layers['raw_counts'] = adata.X.copy()
        # Normalize for HVG selection
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        # Select HVGs
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=cfg.data.input_dim,
            subset=True,
            flavor="seurat",  
        )
        # Restore raw counts for the selected genes
        adata.X = adata.layers['raw_counts']
        del adata.layers['raw_counts']
        # Remove log1p metadata to prevent false warnings
        if 'log1p' in adata.uns:
            del adata.uns['log1p']

    print(f"✓ Dataset Ready: {adata.shape} | Batches: {cfg.model.num_batches} | Cell types: {cfg.adversary.num_cell_types}")
    if cfg.system.save_dir == "./figures":  # only auto-set when user hasn't overridden it
        cfg.system.save_dir = _root_path("figures", dataset_label)
    return adata


def split_adata_by_donor(adata: AnnData, val_fraction: float = 0.15, seed: int = 42, val_subset_size: int = 5000):
    """Split adata into train/val subsets.

    Strategy (in priority order):
    1. If adata.obs has 'donor_id' with ≥2 unique values → held-out donor split.
    2. Otherwise → random cell-level split (val_fraction of all cells).

    Memory-efficient: copies val (small, subsampled to val_subset_size) first,
    then copies train, avoiding holding 3 full copies simultaneously.

    Returns (adata_train, adata_val).
    """
    import gc
    rng = np.random.default_rng(seed)

    # Determine val vs train indices
    if "donor_id" in adata.obs.columns:
        donors = adata.obs["donor_id"].astype("category").cat.categories.tolist()
        if len(donors) >= 2:
            n_val = max(1, int(len(donors) * val_fraction))
            val_donors = set(rng.choice(donors, size=n_val, replace=False).tolist())
            val_mask = adata.obs["donor_id"].isin(val_donors).values
            val_idx = np.where(val_mask)[0]
            train_idx = np.where(~val_mask)[0]
            print(f"  Donor-held-out split | val donors ({n_val}): {sorted(val_donors)}")
        else:
            print("  WARNING: 'donor_id' has only 1 unique value — falling back to random cell split.")
            donors = None
    else:
        print("  No 'donor_id' column found — using random cell-level split.")
        donors = None

    if donors is None or len(donors) < 2:
        n_val_cells = max(1, int(adata.n_obs * val_fraction))
        val_idx = np.sort(rng.choice(adata.n_obs, n_val_cells, replace=False))
        train_idx = np.setdiff1d(np.arange(adata.n_obs), val_idx)
        print(f"  Random cell split | val cells: {n_val_cells}")

    # Subsample val indices immediately (before any copy) to keep val tiny
    if len(val_idx) > val_subset_size:
        val_idx = np.sort(rng.choice(val_idx, val_subset_size, replace=False))

    # Copy val first (tiny: val_subset_size cells, typically 5K)
    adata_val = adata[val_idx].copy()
    # Copy train (large but only 1 extra copy at a time)
    adata_train = adata[train_idx].copy()
    # Free original — caller should not use it after this
    gc.collect()

    print(f"  Train: {adata_train.n_obs:,} cells | Val: {adata_val.n_obs:,} cells")
    return adata_train, adata_val


def build_dataloader(adata: AnnData, cfg: ExperimentConfig, shuffle: bool = False):
    # 1. Standardize Batch
    if BATCH_KEY not in adata.obs:
        raise ValueError(f"Batch key '{BATCH_KEY}' not found in adata.obs")
    if CELL_TYPE_KEY not in adata.obs.columns:
        raise ValueError("Dataset must have 'cell_type' column in obs")

    if not isinstance(adata.obs[BATCH_KEY].dtype, pd.CategoricalDtype):
        adata.obs[BATCH_KEY] = adata.obs[BATCH_KEY].astype("category")

    # 2. Get the Manager
    # setup_anndata creates the manager. We need to pass THAT to the loader.
    # Check if we need to re-setup (e.g., if labels_key changed)
    needs_setup = "_scvi" not in adata.uns
    use_labels = cfg.adversary.enabled and cfg.adversary.conditional
    needs_cell_types = use_labels

    if not needs_setup and needs_cell_types:
        # Check if labels were registered - if not, we need to re-setup
        manager = scvi.model.SCVI._get_most_recent_anndata_manager(adata)
        if "labels" not in manager.data_registry:
            needs_setup = True

    if needs_setup:
        cond_key = cfg.adversary.condition_key or CELL_TYPE_KEY

        setup_kwargs = dict(batch_key=BATCH_KEY)
        if needs_cell_types:
            if not isinstance(adata.obs[cond_key].dtype, pd.CategoricalDtype):
                adata.obs[cond_key] = adata.obs[cond_key].astype("category")
            setup_kwargs["labels_key"] = cond_key

        scvi.model.SCVI.setup_anndata(adata, **setup_kwargs)
        if needs_cell_types:
            print(f"  scvi setup with labels_key={cond_key} for cell type tracking")

    # Retrieve the manager specifically for this adata
    adata_manager = scvi.model.SCVI._get_most_recent_anndata_manager(adata)

    # 3. Build Loader using the MANAGER, not the adata
    return AnnDataLoader(
        adata_manager,
        batch_size=cfg.train.batch_size,
        shuffle=shuffle,
        num_workers=cfg.dataloader.num_workers,
        pin_memory=cfg.dataloader.pin_memory,
        persistent_workers=(cfg.dataloader.num_workers > 0),
        drop_last=(cfg.dataloader.drop_last and shuffle),
    )

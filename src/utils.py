import json
import os
import random
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from torch.func import vmap, jacrev
from torch.autograd.functional import jacobian
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

from config import (
    BATCH_KEY,
    CELL_TYPE_KEY,
    DEFAULT_TARGET_SUM,
    SCJEPA_EMBED_KEY,
    SCJEPA_PROJ_KEY,
)


# =============================================================================
# Constants
# =============================================================================

LARGE_DATASET_THRESHOLD = 1_000_000
SUBSAMPLE_SIZE = 1_000_000


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_umap(adata, use_rep=None, prefer_gpu=True):
    """Compute UMAP coordinates, preferring GPU when available."""
    if "X_umap" in adata.obsm:
        return

    if prefer_gpu:
        try:
            from cuml.manifold import UMAP

            if use_rep is None:
                X = np.asarray(adata.X)
            else:
                X = np.asarray(adata.obsm[use_rep])
            X = np.ascontiguousarray(X)
            umap_model = UMAP(n_components=2, init="spectral")
            adata.obsm["X_umap"] = umap_model.fit_transform(X)
            return
        except Exception:
            pass

    sc.pp.neighbors(adata, use_rep=use_rep)
    sc.tl.umap(adata)


def generate_embeddings(model, loader, device):
    """Generate embeddings and projections in a single forward pass.

    Returns:
        embeddings: Backbone representations for downstream tasks (UMAP, clustering)
        projections: Low-dim projections for isotropy analysis (where JEPA loss operates)
    """
    model.eval()
    embeddings = []
    projections = []

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                x = batch["X"]
            else:
                x, _ = batch
            x = x.to(device, non_blocking=True)
            if hasattr(model, "module"):
                rep, proj = model.module(x)
            else:
                rep, proj = model(x)
            embeddings.append(rep.cpu().numpy())
            projections.append(proj.cpu().numpy())

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.vstack(embeddings), np.vstack(projections)


def generate_projections_preallocated(model, loader, device, n_obs, latent_dim,
                                      normalize_raw=False, target_sum=DEFAULT_TARGET_SUM):
    """Generate projections only, using pre-allocated array to avoid vstack OOM.

    For large datasets (>1M cells), this avoids the 2× memory overhead of
    list accumulation + np.vstack by writing directly into a pre-allocated array.

    Args:
        normalize_raw: If True, normalize each batch from raw counts before
                       forward pass (avoids mutating adata.X in-place).
    """
    model.eval()
    projections = np.empty((n_obs, latent_dim), dtype=np.float32)
    offset = 0

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                x = batch["X"]
            else:
                x, _ = batch
            x = x.to(device, non_blocking=True)

            if normalize_raw:
                # Normalize per-batch: library-size normalize + log1p
                cell_sums = x.sum(dim=1, keepdim=True).clamp(min=1.0)
                x = torch.log1p(x / cell_sums * target_sum)

            if hasattr(model, "module"):
                _, proj = model.module(x)
            else:
                _, proj = model(x)

            bs = proj.shape[0]
            projections[offset:offset + bs] = proj.cpu().numpy()
            offset += bs

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return projections


def compute_fast_scib_metrics(
    model,
    adata,
    eval_indices: np.ndarray,
    cfg,
    accelerator,
) -> dict:
    """Compute fast scib metrics (silhouette scores) on a fixed subset using projections.
    
    Args:
        model: The model to evaluate
        adata: Full AnnData object (may contain raw counts)
        eval_indices: Fixed indices for the evaluation subset
        cfg: ExperimentConfig
        accelerator: Accelerator instance
        
    Returns:
        Dictionary with metric values
    """
    from scib_metrics.metrics import silhouette_label, silhouette_batch
    from pandas import Categorical
    
    model.eval()
    
    # Get subset data
    if hasattr(adata.X, 'toarray'):
        X_subset = adata.X[eval_indices].toarray()
    else:
        X_subset = adata.X[eval_indices]
    
    # CRITICAL: Normalize data before feeding to model!
    # The model expects log1p normalized data, but during training adata.X contains raw counts
    X_max = X_subset.max()
    if X_max > 50:
        # Data is raw counts - normalize
        X_subset = X_subset.astype(np.float32)
        # Normalize per cell to target_sum
        cell_sums = X_subset.sum(axis=1, keepdims=True)
        cell_sums = np.where(cell_sums > 0, cell_sums, 1.0)  # Avoid division by zero
        X_subset = X_subset / cell_sums * DEFAULT_TARGET_SUM
        # Log1p transform
        X_subset = np.log1p(X_subset)
    
    # Get labels and batch for subset
    labels = adata.obs[CELL_TYPE_KEY].values[eval_indices]
    batches = adata.obs[BATCH_KEY].values[eval_indices]
    
    # Convert to categorical codes for scib_metrics
    label_codes = Categorical(labels).codes
    batch_codes = Categorical(batches).codes
    
    # Generate projections for subset
    X_tensor = torch.from_numpy(X_subset).float().to(accelerator.device)
    
    with torch.no_grad():
        with accelerator.autocast():
            if hasattr(model, 'module'):
                _, projections = model.module(X_tensor)
            else:
                _, projections = model(X_tensor)
    
    projections_np = projections.cpu().numpy()
    
    # Compute fast metrics on projections
    metrics = {}
    
    # Silhouette label (bio conservation) - measures cell type separation
    try:
        sil_label = silhouette_label(projections_np, label_codes)
        metrics['sil_label'] = float(sil_label)
    except Exception as e:
        metrics['sil_label'] = 0.0
    
    # Silhouette batch (batch correction) - measures batch mixing (lower is better for mixing)
    # scib_metrics returns 1 - silhouette, so higher is better
    try:
        sil_batch = silhouette_batch(projections_np, label_codes, batch_codes)
        metrics['sil_batch'] = float(sil_batch)
    except Exception as e:
        metrics['sil_batch'] = 0.0
    
    model.train()
    
    return metrics


def run_benchmark_comparison(adata, cfg, save_dir=None, override_emd_key=None):
    """Run SCIB benchmark for scJEPA and compare with saved baselines."""
    from benchmark import run_scib_benchmark

    save_dir = save_dir or cfg.system.save_dir

    print("\n" + "=" * 50)
    print("Running SCIB benchmark for scJEPA...")
    print("=" * 50)

    # Run benchmark
    scjepa_results, _ = run_scib_benchmark(
        adata,
        embedding_key=[SCJEPA_EMBED_KEY, SCJEPA_PROJ_KEY] if override_emd_key is None else [override_emd_key],
        label_key=CELL_TYPE_KEY,
        batch_key=BATCH_KEY,
    )

    # Save all results
    all_results = {}
    for key in scjepa_results.index:
        row = scjepa_results.loc[key].to_dict()
        all_results[key] = {
            k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in row.items()
        }
    results_path = os.path.join(save_dir, "scib_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"✓ Saved results to {results_path}")

    return all_results


# =============================================================================
# Evaluation
# =============================================================================


def compute_jepa_score(model, inputs, eps=1e-7):
    """
    Compute the JEPA score based on the Jacobian singular values.

    The JEPA score measures the effective dimensionality of the model's
    representation by computing the log-sum of singular values of the
    Jacobian matrix.

    Args:
        model: Neural network model that takes inputs and returns embeddings
               of shape (num_samples, features_dim). If the model returns a
               tuple, the first element is assumed to be the embedding tensor.
        inputs: Input tensor of shape (num_samples, input_dim)
        eps: Small constant for numerical stability when taking log

    Returns:
        jepa_score: Tensor of shape (num_samples,) containing the JEPA score
                    for each sample
    """

    def _embedding_fn(x):
        z, p = model(x)
        return p

    inputs = inputs.requires_grad_(True)
    J = jacobian(lambda x: _embedding_fn(x).sum(0), inputs, vectorize=True)

    with torch.inference_mode():
        J = J.flatten(2).permute(1, 0, 2)
        svdvals = torch.linalg.svdvals(J)
        jepa_score = svdvals.clip(min=eps).log().sum(1)
        sum_sv = svdvals.sum(dim=1)
        sum_sv_sq = (svdvals**2).sum(dim=1)
        effective_rank = (sum_sv**2) / (sum_sv_sq + eps)

    return jepa_score, effective_rank


def compute_jepa_scores_dataset(model, loader, device, eps=1e-7):
    """Compute JEPA scores for an entire dataset efficiently using mini-batches."""
    was_training = model.training
    model.eval()
    scores = []
    all_eff_ranks = []

    for batch in loader:
        if isinstance(batch, dict):
            inputs = batch["X"]
        else:
            inputs, _ = batch
        inputs = inputs.to(device, non_blocking=True).requires_grad_(True)
        with torch.enable_grad():
            batch_scores, batch_eff_ranks = compute_jepa_score(model, inputs, eps=eps)
        scores.append(batch_scores.detach().cpu())
        all_eff_ranks.append(batch_eff_ranks.detach().cpu())
        model.zero_grad(set_to_none=True)
        print(f"Computed JEPA scores for batch of size {inputs.size(0)}")

    if was_training:
        model.train()

    return {
        "jepa_score": torch.cat(scores, dim=0),
        "effective_rank": torch.cat(all_eff_ranks, dim=0)
    }


def compute_jepa_score_vectorized(model, inputs, eps=1e-7):
    """
    Modernized JEPA score calculation using vectorized Jacobians.
    Replaces the slow iterative autograd.functional.jacobian.
    """
    # 1. Get the unwrapped model if using DistributedDataParallel
    m = model.module if hasattr(model, "module") else model

    # 2. Define functional wrapper for a single cell
    def _single_cell_fn(x):
        # x: (genes,) -> model expects (1, genes)
        _, p = m(x.unsqueeze(0)) 
        return p.squeeze(0) # -> (proj_dim,)

    # 3. Vectorized Jacobian (vmap + jacrev)
    # This runs the math for the entire batch in parallel CUDA kernels
    # Significantly faster than autograd.functional.jacobian
    J = vmap(jacrev(_single_cell_fn))(inputs)

    with torch.inference_mode():
        # J shape: (batch, proj_dim, genes)
        # Compute singular values for the isotropy/JEPA metric
        svdvals = torch.linalg.svdvals(J)
        return svdvals.clip(min=eps).log().sum(1)

# todo check Hutchinson

def compute_jepa_scores_dataset_vectorized(model, loader, device, eps=1e-7):
    """Compute JEPA scores for an entire dataset using the vectorized engine."""
    was_training = model.training
    model.eval()
    scores = []

    # Use no_grad for the outer loop, but enable_grad for the Jacobian inside
    for batch in loader:
        X_batch = batch["X"] if isinstance(batch, dict) else batch[0]
        X_batch = X_batch.to(device, non_blocking=True)
        
        # jacrev requires inputs to have gradients enabled
        X_batch.requires_grad_(True)
        
        # The Jacobian calculation itself needs gradients
        batch_scores = compute_jepa_score_vectorized(model, X_batch, eps=eps)
        scores.append(batch_scores.detach().cpu())
        
        # Clean up to prevent memory accumulation
        model.zero_grad(set_to_none=True)

    if was_training:
        model.train()

    return torch.cat(scores, dim=0)




def torch_norm_log1p(X: torch.Tensor, target_sum: float, eps: float = 1e-8):
    lib = X.sum(dim=1, keepdim=True).clamp_min(eps)
    Xn = X * (target_sum / lib)
    return torch.log1p(Xn)


def _detect_raw_counts(adata):
    """Check if adata.X contains raw counts (max > 50)."""
    if hasattr(adata.X, 'data'):
        data = adata.X.data
        if isinstance(data, memoryview):
            data = np.asarray(data)
        return data.max() > 50 if len(data) > 0 else False
    elif hasattr(adata.X, 'toarray'):
        n_sample = min(1000, adata.n_obs)
        sample_idx = np.random.choice(adata.n_obs, n_sample, replace=False)
        return adata.X[sample_idx].toarray().max() > 50
    else:
        return adata.X.max() > 50


@torch.no_grad()
def get_projections(module, adata, cfg, *, device=None, batch_size=None):
    """Run ``module`` over ``adata`` and return the projector-head output.

    Returns an ``(adata.n_obs, cfg.model.latent_dim)`` float32 array — the
    low-dim projection the JEPA loss operates on. If ``adata.X`` looks like raw
    counts (max > 50) each minibatch is library-size-normalized + log1p'd before
    the forward pass, matching what the model saw during training.
    """
    from dataclasses import replace
    from dataset import build_dataloader

    device = device or cfg.system.device
    if batch_size is not None:
        cfg = replace(cfg, train=replace(cfg.train, batch_size=int(batch_size)))

    module = module.to(device)
    was_training = module.training
    module.eval()
    inner = module.module if hasattr(module, "module") else module

    is_raw = _detect_raw_counts(adata)
    loader = build_dataloader(adata, cfg, shuffle=False)  # drop_last only on shuffle → all cells
    out = np.empty((adata.n_obs, cfg.model.latent_dim), dtype=np.float32)
    offset = 0
    for batch in loader:
        x = batch["X"] if isinstance(batch, dict) else batch[0]
        x = x.to(device, non_blocking=True).float()
        if is_raw:
            x = torch_norm_log1p(x, cfg.augmentation.normalize_target_sum)
        _, p = inner(x)
        bs = p.shape[0]
        out[offset:offset + bs] = p.float().cpu().numpy()
        offset += bs

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if was_training:
        module.train()
    return out


def evaluate_and_save(model, adata, cfg, do_plots=True):
    """Generate embeddings and run evaluations.

    For large datasets (>LARGE_DATASET_THRESHOLD cells):
      - Generates projections only (no encoder reps) via pre-allocated array
      - Normalizes per-batch during inference (keeps adata.X as raw counts)
      - Skips UMAP/plots (run separately)

    For small datasets: original behavior (normalize in-place, both reps+projs, UMAP).
    """
    from dataset import build_dataloader
    from visualization import (
        plot_umap,
        plot_isotropy_analysis,
        plot_batch_integration,
    )

    print("\n" + "=" * 50)
    print("Generating embeddings and evaluations...")
    print("=" * 50)

    is_raw = _detect_raw_counts(adata)
    is_large = adata.n_obs > LARGE_DATASET_THRESHOLD

    if is_large:
        # --- Large-dataset path: projections only, no in-place normalization ---
        print(f"Large dataset detected ({adata.n_obs:,} cells > {LARGE_DATASET_THRESHOLD:,})")
        print("  Using memory-efficient path: projections only, per-batch normalization")

        eval_loader = build_dataloader(adata, cfg, shuffle=False)
        latent_dim = cfg.model.latent_dim
        projections = generate_projections_preallocated(
            model, eval_loader, cfg.system.device,
            n_obs=adata.n_obs, latent_dim=latent_dim,
            normalize_raw=is_raw,
        )
        adata.obsm[SCJEPA_PROJ_KEY] = projections
        print(f"  Stored {SCJEPA_PROJ_KEY}: {projections.shape}")
        print("  Skipping UMAP/plots for large dataset (run separately)")
        return adata

    # --- Standard path for smaller datasets ---
    if is_raw:
        print(f"Normalizing data (raw counts detected)...")
        sc.pp.normalize_total(adata, target_sum=DEFAULT_TARGET_SUM)
        sc.pp.log1p(adata)
        if hasattr(adata.X, 'data') and len(adata.X.data) > 0:
            new_max = adata.X.data.max()
        else:
            new_max = adata.X[:100].toarray().max() if hasattr(adata.X, 'toarray') else adata.X[:100].max()
        print(f"  Normalized to log1p (new max={new_max:.2f})")

    eval_loader = build_dataloader(adata, cfg, shuffle=False)
    embeddings, projections = generate_embeddings(model, eval_loader, cfg.system.device)
    adata.obsm[SCJEPA_EMBED_KEY] = embeddings
    adata.obsm[SCJEPA_PROJ_KEY] = projections

    print("Computing neighbors and UMAP...")
    if do_plots:
        try:
            import rapids_singlecell as rsc
            print("  GPU-Accelerating Neighbors/UMAP...")
            rsc.pp.neighbors(adata, use_rep=SCJEPA_PROJ_KEY)
            rsc.tl.umap(adata, min_dist=0.3, spread=1.0)
            print("  GPU Neighbors & UMAP complete.")
        except Exception as e:
            print(f"  [warn] RAPIDS UMAP skipped ({e}); falling back to Scanpy.")
            sc.pp.neighbors(adata, use_rep=SCJEPA_PROJ_KEY)
            sc.tl.umap(adata)

        plot_umap(adata, os.path.join(cfg.system.save_dir, "umap_final.png"))
        print("  UMAP saved")

        plot_isotropy_analysis(adata.obsm[SCJEPA_PROJ_KEY], cfg.system.save_dir)
        print("  Isotropy analysis saved")

        plot_batch_integration(adata, cfg.system.save_dir)
        print("  Batch integration plots saved")
    return adata


# =============================================================================
# JEPA score count-confound audit
# =============================================================================

def _gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative 1-D array."""
    x = np.sort(np.abs(x))
    n = len(x)
    s = x.sum()
    if s == 0:
        return 0.0
    return (2 * np.sum(np.arange(1, n + 1) * x) / (n * s)) - (n + 1) / n


def _count_features(X_raw: np.ndarray, X_log: np.ndarray) -> np.ndarray:
    """
    Build a (n_cells, 9) matrix of count-distribution features.

    All features are purely about the shape/magnitude of the count vector —
    none require knowing which gene is which.  A regressor trained on these
    features alone quantifies how much of the JEPA score can be explained by
    trivial count structure.

    Features:
        lib_size   – total raw counts per cell
        n_genes    – number of expressed genes (raw count > 0)
        log_l2     – L2 norm of the log-normalised expression vector
        log_sum    – sum of log-normalised values
        log_max    – maximum log-normalised value (dominant gene)
        log_mean   – mean log-normalised value
        log_std    – std of log-normalised values  ← key simple baseline
        gini       – Gini coefficient of log-normalised values (concentration)
        entropy    – Shannon entropy of the log-normalised distribution
    """
    lib_size = X_raw.sum(axis=1)
    n_genes  = (X_raw > 0).sum(axis=1)
    log_l2   = np.linalg.norm(X_log, axis=1)
    log_sum  = X_log.sum(axis=1)
    log_max  = X_log.max(axis=1)
    log_mean = X_log.mean(axis=1)
    log_std  = X_log.std(axis=1)
    gini_arr = np.array([_gini(X_log[i]) for i in range(X_log.shape[0])])
    p        = X_log / (X_log.sum(axis=1, keepdims=True) + 1e-8)
    entropy  = -(p * np.log(p + 1e-8)).sum(axis=1)
    return np.column_stack([lib_size, n_genes, log_l2, log_sum,
                            log_max, log_mean, log_std, gini_arr, entropy])


def jepa_count_confound_audit(
    adata: sc.AnnData,
    jepa_score_key: str = "jepa_score",
    cell_type_key: str = "cell_type",
    exclude_cycling: bool = True,
    target_sum: float = 1e4,
    min_cells: int = 40,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    For each cell type, quantify how much of the JEPA score variance is
    explained by simple count-distribution features (the 'count confound'),
    and how much is genuinely biological.

    Parameters
    ----------
    adata : AnnData
        Must contain raw counts in `.X` and JEPA scores in `.obs[jepa_score_key]`.
    jepa_score_key : str
        Column in `adata.obs` with per-cell JEPA scores.
    cell_type_key : str
        Column in `adata.obs` with cell-type labels.
    exclude_cycling : bool
        If True and `S_score` / `G2M_score` are present in `.obs`, exclude
        cycling cells (S_score > 0 or G2M_score > 0) from each cell type
        to avoid confounding by cell-cycle count inflation.
    target_sum : float
        Library-size normalisation target (default 10 000).
    min_cells : int
        Skip cell types with fewer than this many (non-cycling) cells.
    verbose : bool
        Print a formatted summary table.

    Returns
    -------
    pd.DataFrame with columns:
        cell_type, n, r_std, r2_std_only, r2_count_feats,
        std_share, residual_frac, top_residual_gene, top_residual_r
    """
    X_raw = adata.X if not hasattr(adata.X, "toarray") else adata.X.toarray()
    X_raw = np.asarray(X_raw, dtype=np.float32)
    scores     = adata.obs[jepa_score_key].values
    cell_types = adata.obs[cell_type_key].values
    gene_names = list(adata.var_names)

    # log-normalise once for the whole dataset
    total = X_raw.sum(axis=1, keepdims=True)
    total = np.where(total > 0, total, 1.0)
    X_log = np.log1p(X_raw / total * target_sum)

    has_cc = "S_score" in adata.obs.columns and "G2M_score" in adata.obs.columns
    s_sc  = adata.obs["S_score"].values  if has_cc else None
    g2m   = adata.obs["G2M_score"].values if has_cc else None

    cell_type_order = list(dict.fromkeys(cell_types))  # preserve encounter order

    rows = []
    for ct in cell_type_order:
        mask = cell_types == ct
        if exclude_cycling and has_cc:
            mask = mask & (s_sc <= 0) & (g2m <= 0)
        if mask.sum() < min_cells:
            continue

        X_sub  = X_raw[mask]
        X_subl = X_log[mask]
        sc_sub = scores[mask]

        log_std = X_subl.std(axis=1)

        # std alone
        r_std, _ = pearsonr(log_std, sc_sub)
        r2_std   = LinearRegression().fit(
            log_std.reshape(-1, 1), sc_sub
        ).score(log_std.reshape(-1, 1), sc_sub)

        # all 9 count features
        F      = _count_features(X_sub, X_subl)
        r2_all = LinearRegression().fit(F, sc_sub).score(F, sc_sub)
        resid_jepa = sc_sub - LinearRegression().fit(F, sc_sub).predict(F)

        std_share      = r2_std / r2_all if r2_all > 1e-6 else float("nan")
        residual_frac  = resid_jepa.var() / sc_sub.var()

        # top gene correlated with residual JEPA
        top_r, top_gene = 0.0, ""
        for gi, gn in enumerate(gene_names):
            col = X_subl[:, gi]
            if col.std() < 0.01:
                continue
            r, _ = pearsonr(col, resid_jepa)
            if abs(r) > abs(top_r):
                top_r, top_gene = r, gn

        rows.append(dict(
            cell_type=ct, n=int(mask.sum()),
            r_std=round(r_std, 3),
            r2_std_only=round(r2_std, 3),
            r2_count_feats=round(r2_all, 3),
            std_share=round(std_share, 2),
            residual_frac=round(residual_frac, 3),
            top_residual_gene=top_gene,
            top_residual_r=round(top_r, 3),
        ))

    df = pd.DataFrame(rows)

    if verbose and not df.empty:
        header = (f"{'Cell type':<22} {'n':>5}  {'r(std)':>7}  "
                  f"{'R²(std)':>8}  {'R²(all9)':>9}  "
                  f"{'std_share':>10}  {'resid_frac':>11}  top_residual_gene")
        print(header)
        print("-" * len(header))
        for _, row in df.iterrows():
            print(f"{row.cell_type:<22} {row.n:>5}  {row.r_std:>7.3f}  "
                  f"{row.r2_std_only:>8.3f}  {row.r2_count_feats:>9.3f}  "
                  f"{row.std_share:>10.2f}  {row.residual_frac:>11.3f}  "
                  f"{row.top_residual_gene}({row.top_residual_r:.3f})")

    return df


# =============================================================================
# Encoder projection norm tracking
# =============================================================================

def _resolve_gene_names(adata):
    """Return gene symbols, resolving ENSG IDs via var columns or HLCA mapping."""
    names = list(adata.var_names)
    if not names or not names[0].startswith("ENSG"):
        return names
    # Try var columns
    for col in ("gene_symbol", "gene_symbols", "feature_name"):
        if col in adata.var.columns:
            return adata.var[col].tolist()
    # Fallback: HLCA mapping CSV
    mapping_path = os.path.join(os.path.dirname(__file__), "..",
                                "HLCA_reference_model_gene_order_ids_and_symbols.csv")
    if os.path.exists(mapping_path):
        import pandas as _pd
        df = _pd.read_csv(mapping_path)
        id_to_sym = dict(zip(df["gene_id"], df["gene_symbol"]))
        return [id_to_sym.get(g, g) for g in names]
    return names


# Persistent state for cross-epoch gene movement tracking
_prev_norms = None
_prev_epoch = None
_tracked_gene_indices = set()  # gene indices that ever appeared in top/bottom — tracked forever


@torch.no_grad()
def track_projection_norms(model, adata, eval_indices, cfg, accelerator, epoch,
                           adversary=None, wandb_run=None):
    """Compute and log ||W̄ e_i|| — encoder projection magnitude per gene.

    W̄ is the Jacobian of the full encoder evaluated at reference cells.
    ||W̄ e_i|| = ||J[:, i]||_2 measures how strongly the encoder output
    responds to gene i, capturing the combined effect of all layers.

    Logs summary stats, per-gene traces, and biggest movers (rising/falling)
    between consecutive snapshots.
    """
    global _prev_norms, _prev_epoch, _tracked_gene_indices
    import scipy.sparse as sp

    model.eval()

    # Build normalized reference inputs from eval subset
    ref_idx = eval_indices[:min(256, len(eval_indices))]
    X_ref = adata.X[ref_idx]
    if sp.issparse(X_ref):
        X_ref = X_ref.toarray()
    X_ref = torch.tensor(X_ref, dtype=torch.float32, device=accelerator.device)
    X_ref = X_ref / (X_ref.sum(dim=1, keepdim=True) + 1e-6) * 1e4
    X_ref = torch.log1p(X_ref)

    unwrapped = accelerator.unwrap_model(model)
    gene_names = _resolve_gene_names(adata)
    norms, summary = unwrapped.compute_projection_norms(X_ref, gene_names=gene_names)

    if norms is None:
        return

    print(f"  🔬 Epoch {epoch} ||W̄ e_i||: mean={summary['mean']:.4f}, "
          f"std={summary['std']:.4f}, selectivity={summary['selectivity_ratio']:.1f}x, "
          f"eff_rank={summary['effective_rank']:.1f}, "
          f"top_sv={summary['top_sv_share']:.3f}")

    # Report biggest movers since last snapshot
    if _prev_norms is not None:
        delta = norms - _prev_norms  # positive = rising, negative = falling
        n_movers = 10
        rising_idx = delta.topk(n_movers).indices
        falling_idx = delta.topk(n_movers, largest=False).indices

        if wandb_run is not None:
            if gene_names is not None:
                for i in rising_idx:
                    wandb_run.log({f"proj_norms_rising/{gene_names[i]}": delta[i].item()}, step=epoch)
                for i in falling_idx:
                    wandb_run.log({f"proj_norms_falling/{gene_names[i]}": delta[i].item()}, step=epoch)

    _prev_norms = norms.clone()
    _prev_epoch = epoch

    if wandb_run is not None:
        wandb_run.log({
            "proj_norms/mean": summary["mean"],
            "proj_norms/std": summary["std"],
            "proj_norms/max": summary["max"],
            "proj_norms/min": summary["min"],
            "proj_norms/median": summary["median"],
            "proj_norms/selectivity_ratio": summary["selectivity_ratio"],
            "proj_norms/active_frac": summary["active_frac_above_mean"],
            "proj_norms/effective_rank": summary["effective_rank"],
            "proj_norms/top_sv_share": summary["top_sv_share"],
        }, step=epoch)
        if gene_names is not None:
            # Log all gene norms every snapshot
            gene_log = {f"proj_norms_genes/{gene_names[i]}": norms[i].item()
                        for i in range(len(norms))}
            # Tag current top/bottom 20
            topk = min(20, len(norms))
            for i in norms.topk(topk).indices.tolist():
                gene_log[f"proj_norms_top/{gene_names[i]}"] = norms[i].item()
            for i in norms.topk(topk, largest=False).indices.tolist():
                gene_log[f"proj_norms_bottom/{gene_names[i]}"] = norms[i].item()
            wandb_run.log(gene_log, step=epoch)

    model.train()
    if adversary:
        adversary.train()

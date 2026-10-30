#!/usr/bin/env python3
"""
Shared utilities for LeCellModel benchmark scripts.

Provides:
  - Data normalization & PCA
  - JEPA scoring & embedding computation
  - JEPA model training
  - PCA-based baselines (k-NN, Mahalanobis, IForest, LOF)
  - scVI-based baselines (IForest, reconstruction error, Mahalanobis, k-NN)

Score direction convention: higher = more normal/denser (like JEPA score).
Exception: compute_mahalanobis_distance() returns raw distance (higher = anomalous).
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import h5py
import pandas as pd

import numpy as np
import scanpy as sc
import scipy.sparse
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch.func import grad, jacrev, vmap
from tqdm import tqdm

# Project imports (benchmark scripts set up sys.path before importing this module)
from config import (
    BATCH_KEY,
    CELL_TYPE_KEY,
    DEFAULT_TARGET_SUM,
    EncoderType,
    ExperimentConfig,
    RegType,
)
from model import ScJEPA
from augmentations import ViewGenerator
from dataset import build_dataloader
from data_source import BatchSource
from train import (
    create_adversary,
    create_optimizer,
    create_scheduler,
    train_from_source,
)
from utils import set_seed


# =============================================================================
# Data Utilities
# =============================================================================

def normalize_to_log1p(X_raw, already_normalized: bool = False) -> np.ndarray:
    """Convert raw count matrix to log1p(CP10k) numpy array.

    If already_normalized=True, just densify and cast — skips CP10k scaling and log1p.
    """
    if scipy.sparse.issparse(X_raw):
        X = X_raw.toarray().astype(np.float32)
    else:
        X = np.array(X_raw, dtype=np.float32)
    if already_normalized:
        return X
    sums = X.sum(axis=1, keepdims=True)
    sums = np.where(sums > 0, sums, 1.0)
    X = X / sums * DEFAULT_TARGET_SUM
    return np.log1p(X)


def fit_pca(X: np.ndarray, n_components: int = 50) -> Tuple[np.ndarray, PCA]:
    """Fit PCA on unit-variance scaled, clipped expression (matches scanpy max_value=10)."""
    X = StandardScaler().fit_transform(X).clip(-10, 10)
    n_comp = min(n_components, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X)
    return X_pca, pca


# =============================================================================
# PCA-Based Baselines
# =============================================================================

def compute_knn_density(
    X_ref: np.ndarray, X_query: np.ndarray, k: int = 50,
) -> np.ndarray:
    """k-NN density score. Returns -mean_distance: higher = denser region."""
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn.fit(X_ref)
    distances, _ = nn.kneighbors(X_query)
    return -distances.mean(axis=1)


def compute_mahalanobis_distance(
    X_test: np.ndarray, X_train: np.ndarray,
) -> np.ndarray:
    """Mahalanobis distance from training centroid. Higher = more anomalous."""
    centroid = X_train.mean(axis=0)
    cov = np.cov(X_train.T)
    cov += np.eye(cov.shape[0]) * 1e-6
    try:
        cov_inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(cov)
    diffs = X_test - centroid
    return np.sqrt(np.sum(diffs @ cov_inv * diffs, axis=1))


def compute_iforest_scores(
    X_fit: np.ndarray, X_score: np.ndarray = None,
    random_state: int = 42,
) -> np.ndarray:
    """Isolation Forest scores. Returns decision_function: higher = more normal."""
    iso_forest = IsolationForest(
        n_estimators=100, contamination="auto",
        random_state=random_state, n_jobs=-1,
    )
    iso_forest.fit(X_fit)
    X_to_score = X_score if X_score is not None else X_fit
    return iso_forest.decision_function(X_to_score)


def compute_lof_scores(
    X_fit: np.ndarray, X_query: np.ndarray = None,
    n_neighbors: int = 20,
) -> np.ndarray:
    """Local Outlier Factor scores. Higher = more normal.

    When X_query is None: fits and scores X_fit itself.
    When X_query is provided: fits on X_fit, scores X_query (novelty detection).
    """
    from sklearn.neighbors import LocalOutlierFactor

    k = min(n_neighbors, X_fit.shape[0] - 1)

    if X_query is None:
        clf = LocalOutlierFactor(n_neighbors=k, contamination="auto", novelty=False)
        clf.fit(X_fit)
        return clf.negative_outlier_factor_
    else:
        clf = LocalOutlierFactor(n_neighbors=k, contamination="auto", novelty=True)
        clf.fit(X_fit)
        return clf.decision_function(X_query)


# =============================================================================
# JEPA Scoring & Embeddings
# =============================================================================

def _compute_jepa_score_vectorized(model, inputs, eps=1e-7):
    """Vectorized JEPA score via vmap(jacrev)."""
    def _single_cell_fn(x):
        _, p = model(x.unsqueeze(0))
        return p.squeeze(0)

    J = vmap(jacrev(_single_cell_fn))(inputs)
    with torch.inference_mode():
        svdvals = torch.linalg.svdvals(J)
        return svdvals.clip(min=eps).log().sum(1)


def _compute_jepa_score_sparse(model, inputs, eps=1e-7):
    """Sparse-aware JEPA score: only compute Jacobian columns for non-zero genes.

    For log1p-normalized scRNA-seq data, most genes are zero per cell.
    The Jacobian columns for zero-input genes are zero (the first Linear layer
    maps x -> W@x+b, so d(output)/dx_i depends on x_i through the nonlinear
    chain; when x_i=0 the gradient through GELU/LayerNorm still propagates,
    but the column is typically near-zero).

    Exact approach: for each cell, restrict the Jacobian to non-zero columns.
    SVD of the reduced matrix gives the same non-trivial singular values.

    Falls back to dense computation if the batch has >50% non-zero on average.
    """
    # Check sparsity — if data is mostly dense, fall back
    nz_mask = (inputs != 0)  # (B, n_genes)
    nz_counts = nz_mask.sum(dim=1)  # (B,)
    avg_nz = nz_counts.float().mean().item()
    n_genes = inputs.shape[1]

    if avg_nz > n_genes * 0.5:
        # Not sparse enough, use dense path
        return _compute_jepa_score_vectorized(model, inputs, eps=eps)

    # Find the union of all non-zero gene indices in this batch.
    # This lets us use vmap on a reduced input, which is much faster.
    union_nz = nz_mask.any(dim=0)  # (n_genes,)
    nz_idx = torch.where(union_nz)[0]  # indices of genes non-zero in at least one cell
    n_keep = len(nz_idx)

    if n_keep >= n_genes * 0.8:
        # Union covers most genes (diverse batch), fall back to dense
        return _compute_jepa_score_vectorized(model, inputs, eps=eps)

    # Build a sparse-to-dense expansion matrix: (n_keep, n_genes) with ones at nz_idx columns.
    # x_full = x_reduced @ expansion  is out-of-place and fully vmap-compatible.
    expansion = torch.zeros(n_keep, n_genes, device=inputs.device, dtype=inputs.dtype)
    expansion[torch.arange(n_keep, device=inputs.device), nz_idx] = 1.0

    def _single_cell_fn_sparse(x_reduced):
        # x_reduced: (n_keep,) -> x_full: (n_genes,) via linear out-of-place scatter
        x_full = x_reduced @ expansion  # (n_genes,)
        _, p = model(x_full.unsqueeze(0))
        return p.squeeze(0)  # (proj_dim,)

    # Extract reduced inputs: (B, n_keep)
    inputs_reduced = inputs[:, nz_idx]

    # Jacobian w.r.t. reduced input: (B, proj_dim, n_keep) instead of (B, proj_dim, n_genes)
    J_reduced = vmap(jacrev(_single_cell_fn_sparse))(inputs_reduced)

    with torch.inference_mode():
        svdvals = torch.linalg.svdvals(J_reduced)
        return svdvals.clip(min=eps).log().sum(1)


def compute_jepa_scores(
    model: ScJEPA, adata: sc.AnnData, device: str, batch_size: int = 64,
    already_normalized: bool = False, use_sparse: bool = False,
) -> np.ndarray:
    """Compute JEPA scores for all cells. Higher = denser/more normal."""
    X = normalize_to_log1p(adata.X, already_normalized=already_normalized)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False

    _score_fn = _compute_jepa_score_sparse if use_sparse else _compute_jepa_score_vectorized

    all_scores = []
    for start in tqdm(range(0, len(X), batch_size), desc="JEPA scoring"):
        end = min(start + batch_size, len(X))
        X_batch = torch.tensor(X[start:end], dtype=torch.float32, device=device)
        X_batch.requires_grad_(True)
        batch_scores = _score_fn(model, X_batch)
        all_scores.append(batch_scores.detach().cpu().numpy())
        model.zero_grad(set_to_none=True)

    for p in model.parameters():
        p.requires_grad = True

    return np.concatenate(all_scores)


def compute_jepa_embeddings(
    model: ScJEPA, adata: sc.AnnData, device: str, batch_size: int = 512,
    already_normalized: bool = False,
) -> np.ndarray:
    """Compute JEPA latent embeddings for all cells."""
    X = normalize_to_log1p(adata.X, already_normalized=already_normalized)
    model.eval()
    all_embeddings = []

    with torch.no_grad():
        for start in tqdm(range(0, len(X), batch_size), desc="JEPA embeddings"):
            end = min(start + batch_size, len(X))
            X_batch = torch.tensor(X[start:end], dtype=torch.float32, device=device)
            _, projections = model(X_batch)
            all_embeddings.append(projections.cpu().numpy())

    return np.concatenate(all_embeddings)


def compute_jepa_input_gradient(
    model: ScJEPA, adata: sc.AnnData, device: str,
    batch_size: int = 8, already_normalized: bool = False,
) -> np.ndarray:
    """Compute ∂(JEPA_score)/∂x via grad(jacrev(model)).

    Returns G: (n_cells, n_genes) float32 — per-cell, per-gene attribution
    of the raw JEPA score (= Σ log σ_i of the projection Jacobian). Double
    backprop is memory-heavy; keep batch_size small (default 8).

    Pattern mirrors jepa_gradient_attribution.compute_gradient_attribution.
    """
    X = normalize_to_log1p(adata.X, already_normalized=already_normalized)
    m = model.module if hasattr(model, "module") else model
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)

    def _cell_proj(x):
        _, p = m(x.unsqueeze(0))
        return p.squeeze(0)

    def _jepa_score(x):
        J = jacrev(_cell_proj)(x)
        return torch.linalg.svdvals(J).clamp(min=1e-7).log().sum()

    _grad_fn = grad(_jepa_score)

    out = []
    for start in tqdm(range(0, len(X), batch_size), desc="JEPA gradient"):
        end = min(start + batch_size, len(X))
        batch = torch.tensor(X[start:end], dtype=torch.float32, device=device)
        g = vmap(_grad_fn)(batch)
        out.append(g.detach().cpu().numpy())

    for p in m.parameters():
        p.requires_grad_(True)

    return np.concatenate(out, axis=0).astype(np.float32)


# =============================================================================
# JEPA Model Training
# =============================================================================

def build_experiment_config(
    n_genes: int,
    num_batches: int = 1,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 5e-4,
    lambda_reg: float = 0.5,
    reg_type: str = "sigreg",
    vicreg_var_coeff: float = 25.0,
    vicreg_cov_coeff: float = 1.0,
    warmup_epochs: int = 10,
    embedding_dim: int = 256,
    latent_dim: int = 256,
    hidden_dim: int = 512,
    adversary_enabled: bool = False,
    adversary_weight: float = 0.5,
    adversary_lambda_progress_factor: float = 1.0,
    global_mask_ratio: float = 0.5,
    local_mask_ratio: float = 0.7,
    n_global_views: int = 2,
    n_local_views: int = 6,
    seed: int = 42,
    save_dir: str = ".",
    # Displacement
    displacement_enabled: bool = False,
    displacement_weight: float = 1.0,
    displacement_warmup_epochs: int = 10,
    # Pre-normalized input (skip Poisson resampling and/or log normalization)
    skip_poisson_resampling: bool = False,
    skip_normalize_log: bool = False,
) -> ExperimentConfig:
    """Construct ExperimentConfig for benchmarks."""
    cfg = ExperimentConfig()

    cfg.data.input_dim = n_genes
    cfg.data.preprocess = False
    cfg.data.batch_key = BATCH_KEY

    cfg.model.encoder = EncoderType.MLP
    cfg.model.embedding_dim = embedding_dim
    cfg.model.latent_dim = latent_dim
    cfg.model.mlp.hidden_dim = hidden_dim
    cfg.model.num_batches = num_batches

    cfg.train.epochs = epochs
    cfg.train.batch_size = batch_size
    cfg.train.lr = lr
    cfg.train.lambda_reg = lambda_reg
    cfg.train.reg_type = RegType(reg_type)
    cfg.train.vicreg_var_coeff = vicreg_var_coeff
    cfg.train.vicreg_cov_coeff = vicreg_cov_coeff
    cfg.train.warmup_epochs = warmup_epochs
    cfg.train.use_bf16 = True
    cfg.train.log_interval = 20
    cfg.train.eval_interval = 0

    cfg.augmentation.global_mask_ratio = global_mask_ratio
    cfg.augmentation.local_mask_ratio = local_mask_ratio
    cfg.augmentation.n_global_views = n_global_views
    cfg.augmentation.n_local_views = n_local_views
    cfg.augmentation.skip_poisson_resampling = skip_poisson_resampling
    cfg.augmentation.skip_normalize_log = skip_normalize_log

    cfg.adversary.enabled = adversary_enabled and num_batches > 1
    cfg.adversary.weight = adversary_weight
    cfg.adversary.warmup_epochs = 5
    cfg.adversary.lambda_progress_factor = adversary_lambda_progress_factor

    cfg.displacement.enabled = displacement_enabled
    cfg.displacement.weight = displacement_weight
    cfg.displacement.warmup_epochs = displacement_warmup_epochs

    cfg.system.seed = seed
    cfg.system.save_dir = save_dir
    cfg.system.device = "cuda" if torch.cuda.is_available() else "cpu"

    return cfg


def train_jepa(
    adata_train: sc.AnnData,
    exp_cfg: ExperimentConfig,
    save_name: str = "scjepa_model.pt",
    epochs_override: Optional[int] = None,
) -> Tuple[ScJEPA, str]:
    """Train JEPA and return (unwrapped_model, model_save_path)."""
    from accelerate import Accelerator

    set_seed(exp_cfg.system.seed)

    if epochs_override is not None:
        exp_cfg.train.epochs = epochs_override

    accelerator = Accelerator(mixed_precision="bf16" if exp_cfg.train.use_bf16 else "no")
    exp_cfg.system.device = str(accelerator.device)

    model = ScJEPA(exp_cfg)
    exp_cfg.augmentation = exp_cfg.augmentation.with_strategy()
    view_gen = ViewGenerator(exp_cfg.augmentation)
    adversary = create_adversary(exp_cfg)

    # Displacement predictor
    disp_predictor = None
    disp_context = None
    if exp_cfg.displacement.enabled:
        from displacement import DisplacementPredictor
        disp_predictor = DisplacementPredictor(
            exp_cfg.model.latent_dim,
            exp_cfg.displacement.predictor_hidden,
            n_genes=adata_train.n_vars,
        )

    optimizer, adv_optimizer = create_optimizer(
        model, adversary, exp_cfg, disp_predictor=disp_predictor,
    )

    if adversary:
        model, adversary, optimizer, view_gen = accelerator.prepare(
            model, adversary, optimizer, view_gen)
    else:
        model, optimizer, view_gen = accelerator.prepare(model, optimizer, view_gen)

    # Move displacement tensors to device
    if disp_predictor is not None:
        disp_predictor = disp_predictor.to(accelerator.device)
    if exp_cfg.displacement.enabled and disp_predictor is not None:
        disp_context = {
            "predictor": disp_predictor,
            "lambda": 0.0,
        }

    train_source = BatchSource(
        adata=adata_train, cfg=exp_cfg, shuffle=True,
        device=accelerator.device,
    )
    scheduler = create_scheduler(optimizer, exp_cfg, len(train_source))

    print(f"\nTraining scJEPA on {adata_train.n_obs} cells, {exp_cfg.train.epochs} epochs")
    train_from_source(
        model=model, batch_source=train_source, view_gen=view_gen,
        optimizer=optimizer, scheduler=scheduler, cfg=exp_cfg,
        adversary=adversary, wandb_run=None, accelerator=accelerator,
        adata=None, eval_indices=None,
        disp_context=disp_context,
    )

    os.makedirs(exp_cfg.system.save_dir, exist_ok=True)
    model_path = os.path.join(exp_cfg.system.save_dir, save_name)
    unwrapped = accelerator.unwrap_model(model)
    torch.save(unwrapped.state_dict(), model_path)
    print(f"  Saved model to {model_path}")

    return unwrapped, model_path


# =============================================================================
# scVI Utilities
# =============================================================================

class ScVIResult(NamedTuple):
    """Container for all scVI outputs from a single training run."""
    model: Any
    latent_train: np.ndarray
    latent_score: Optional[np.ndarray]
    recon_error_train: np.ndarray
    recon_error_score: Optional[np.ndarray]


def _clean_scvi_registry(adata: sc.AnnData) -> sc.AnnData:
    """Remove stale scvi registry from adata so it can be re-registered."""
    for key in ["_scvi", "_scvi_uuid", "_scvi_manager_uuid"]:
        if key in adata.uns:
            del adata.uns[key]
    return adata


def train_scvi_and_extract(
    adata_train: sc.AnnData,
    adata_score: Optional[sc.AnnData] = None,
    n_latent: int = 30,
    n_hidden: int = 256,
    n_layers: int = 2,
    max_epochs: int = 100,
    batch_size: int = 256,
    gene_likelihood: str = "nb",
    seed: int = 42,
    batch_key=None,
) -> ScVIResult:
    """Train scVI (batch_key is optional) and extract latent embeddings + reconstruction error.

    This is the single entry point for all scVI work. Train once, return everything.

    Args:
        adata_train: Training data (raw counts in .X).
        adata_score: Optional scoring data. If provided, also compute latent
                     and recon error for these cells.

    Returns:
        ScVIResult with model, latent embeddings, and reconstruction errors.
        Reconstruction error is negated: higher = better fit (more normal).
    """
    import scvi as scvi_lib

    set_seed(seed)

    print(f"  Training scVI (n_latent={n_latent}, batch_key={batch_key})...")

    # Prepare training data
    adata_train_copy = _clean_scvi_registry(adata_train.copy())

    # scVI setup — NO batch_key
    scvi_lib.model.SCVI.setup_anndata(adata_train_copy, batch_key=batch_key)

    model = scvi_lib.model.SCVI(
        adata_train_copy,
        n_latent=n_latent,
        n_hidden=n_hidden,
        n_layers=n_layers,
        gene_likelihood=gene_likelihood,
    )
    model.train(
        max_epochs=max_epochs,
        early_stopping=True,
        batch_size=batch_size,
        early_stopping_patience=10,
    )

    # Training data outputs
    latent_train = model.get_latent_representation(adata_train_copy)

    # get_reconstruction_error with return_mean=False returns dict[str, torch.Tensor]
    # where each tensor has shape (n_cells,) and lives on CUDA
    recon_error_train = -model.get_reconstruction_error(
        adata_train_copy, return_mean=False)["reconstruction_loss"].cpu().numpy().astype(np.float32)

    # Scoring data outputs (if different from training)
    latent_score = None
    recon_error_score = None
    if adata_score is not None:
        adata_score_copy = _clean_scvi_registry(adata_score.copy())
        model.adata_manager.transfer_fields(adata_score_copy, extend_categories=True)
        latent_score = model.get_latent_representation(adata_score_copy)
        recon_error_score = -model.get_reconstruction_error(
            adata_score_copy, return_mean=False
        )["reconstruction_loss"].cpu().numpy().astype(np.float32)

    print(f"  scVI trained. Latent shape: {latent_train.shape}")

    return ScVIResult(
        model=model,
        latent_train=latent_train,
        latent_score=latent_score,
        recon_error_train=recon_error_train,
        recon_error_score=recon_error_score,
    )


def compute_scvi_iforest_scores(
    latent_train: np.ndarray, latent_query: np.ndarray = None,
    random_state: int = 42,
) -> np.ndarray:
    """Isolation Forest on scVI latent space. Higher = more normal."""
    return compute_iforest_scores(latent_train, latent_query, random_state)


def compute_scvi_mahalanobis_scores(
    latent_train: np.ndarray, latent_query: np.ndarray,
) -> np.ndarray:
    """Mahalanobis distance in scVI latent space, negated.
    Higher = more normal (closer to training centroid)."""
    return -compute_mahalanobis_distance(latent_query, latent_train)


def compute_scvi_knn_scores(
    latent_train: np.ndarray, latent_query: np.ndarray, k: int = 50,
) -> np.ndarray:
    """k-NN density in scVI latent space. Higher = denser."""
    return compute_knn_density(latent_train, latent_query, k=k)


# =============================================================================
# PBMC Cytokines — data loading, donor splitting, training-set construction
# (used by trainset_contamination_benchmark.py)
# =============================================================================

CTRL_LABEL = "PBS"


@dataclass
class PBMCCytokinesBenchmarkConfig:
    data_path: str = ""
    already_normalized: bool = False
    cell_type_filter: Optional[str] = None
    eval_cell_type: Optional[str] = None
    n_subset_donors: Optional[int] = 5
    target_ctrl_cells: Optional[int] = None
    test_donor_fraction: float = 0.2
    seed: int = 42
    epochs: int = 150
    batch_size: int = 1024
    lr: float = 5e-4
    lambda_reg: float = 0.35
    warmup_epochs: int = 10
    adversary_enabled: bool = False
    adversary_weight: float = 0.4
    adversary_lambda_progress_factor: float = 1.2
    displacement_enabled: bool = False
    displacement_weight: float = 2.0
    displacement_warmup_epochs: int = 10
    global_mask_ratio: float = 0.5
    local_mask_ratio: float = 0.7
    n_global_views: int = 2
    n_local_views: int = 6
    score_batch_size: int = 64
    pca_n_components: int = 50
    knn_k: int = 50
    score_subsample_n: Optional[int] = None
    tail_percentiles: list = field(default_factory=lambda: [1.0, 2.5, 5.0])
    cytokines: list = field(default_factory=lambda: ["IFN-alpha1", "IL-13"])
    contamination_cytokine: str = "IFN-alpha1"
    contamination_fractions: list = field(default_factory=lambda: [0.0, 0.01, 0.03, 0.05, 0.10])
    contamination_epochs: int = 150
    use_pca_baselines: bool = True
    use_scvi: bool = True
    scvi_n_latent: int = 30
    scvi_max_epochs: int = 100
    scvi_use_batch: bool = False
    run_only_trainset_contamination: bool = False
    stratified_contamination: bool = False
    trainset_contamination_fracs: list = field(default_factory=lambda: [0.01, 0.03, 0.05, 0.10])
    output_dir: str = ""  # required; set to $PROJECT_ROOT/figures/pbmc_cytokines


def load_pbmc_cytokines_data(bench_cfg: PBMCCytokinesBenchmarkConfig) -> sc.AnnData:
    path = bench_cfg.data_path
    keep_conditions = [CTRL_LABEL] + bench_cfg.cytokines

    print(f"Loading {path} (obs only) ...")
    adata_ref = sc.read_h5ad(path, backed="r")
    obs_full = adata_ref.obs.copy()
    var_names = np.array(adata_ref.var_names)
    n_total, n_genes = adata_ref.shape
    adata_ref.file.close()

    cond_col = "condition" if "condition" in obs_full.columns else "cytokine"
    obs_full["condition"]   = obs_full[cond_col].astype(str)
    obs_full[BATCH_KEY]     = obs_full["donor"].astype(str)
    obs_full[CELL_TYPE_KEY] = obs_full["cell_type"].astype(str)

    keep_mask = obs_full["condition"].isin(keep_conditions)
    if bench_cfg.cell_type_filter:
        keep_mask &= obs_full[CELL_TYPE_KEY] == bench_cfg.cell_type_filter
        print(f"  Cell type filter: '{bench_cfg.cell_type_filter}'")
    keep_idx = np.where(keep_mask)[0]
    obs_sub  = obs_full.iloc[keep_idx].copy().reset_index(drop=True)
    print(f"  Total cells: {n_total}  →  after filter: {len(keep_idx)}")

    if bench_cfg.cell_type_filter or bench_cfg.eval_cell_type:
        reason = bench_cfg.cell_type_filter or bench_cfg.eval_cell_type
        print(f"  cell-type focus ({reason!r}) → using all {obs_sub[BATCH_KEY].nunique()} donors")
    elif bench_cfg.n_subset_donors is not None:
        obs_sub, donor_keep = _subset_donors_obs(obs_sub, bench_cfg.n_subset_donors, bench_cfg.seed)
        keep_idx = keep_idx[donor_keep]
        print(f"  After donor subset ({bench_cfg.n_subset_donors} donors): {len(keep_idx)}")
    elif bench_cfg.target_ctrl_cells is not None:
        obs_sub, donor_keep = _subset_donors_by_target_obs(obs_sub, bench_cfg.target_ctrl_cells, bench_cfg.seed)
        keep_idx = keep_idx[donor_keep]
        print(f"  After donor subset (target ctrl): {len(keep_idx)}")

    print(f"  Reading X for {len(keep_idx)} rows from h5py ...")
    X_sub = _read_csr_rows(path, keep_idx, n_genes)

    x_max = float(X_sub.data.max()) if X_sub.nnz > 0 else 0.0
    if x_max < 20:
        raise ValueError(f"X.max()={x_max:.1f} looks pre-normalized. Expected raw counts.")
    print(f"  X.max()={x_max:.1f} — raw counts")

    obs_sub.index = obs_sub.index.astype(str)
    adata = sc.AnnData(X=X_sub, obs=obs_sub)
    adata.var_names = var_names
    print(f"  Final shape: {adata.shape}")
    print(f"  Donors: {adata.obs[BATCH_KEY].nunique()}")
    cond_counts = adata.obs["condition"].value_counts()
    print(f"  Condition counts:\n{cond_counts.to_string()}")
    print(f"  Cell types: {adata.obs[CELL_TYPE_KEY].nunique()}")
    return adata


def _read_csr_rows(h5ad_path: str, row_idx: np.ndarray, n_cols: int):
    row_idx = np.sort(row_idx).astype(np.int64)
    with h5py.File(h5ad_path, "r") as f:
        grp = f["X"]
        indptr = grp["indptr"][:]
        data_chunks, idx_chunks = [], []
        new_indptr = [0]
        i = 0
        while i < len(row_idx):
            j = i
            while j + 1 < len(row_idx) and row_idx[j + 1] - row_idx[j] <= 500:
                j += 1
            block_rows  = row_idx[i: j + 1]
            block_start = int(indptr[block_rows[0]])
            block_end   = int(indptr[block_rows[-1] + 1])
            if block_end > block_start:
                chunk_data = grp["data"][block_start:block_end]
                chunk_cols = grp["indices"][block_start:block_end]
                for r in block_rows:
                    rs = int(indptr[r])     - block_start
                    re = int(indptr[r + 1]) - block_start
                    data_chunks.append(chunk_data[rs:re])
                    idx_chunks.append(chunk_cols[rs:re])
                    new_indptr.append(new_indptr[-1] + (re - rs))
            else:
                for _ in block_rows:
                    new_indptr.append(new_indptr[-1])
            i = j + 1
        dtype = grp["data"].dtype if len(grp["data"]) > 0 else np.float32
    data_arr   = np.concatenate(data_chunks).astype(dtype) if data_chunks else np.array([], dtype=np.float32)
    idx_arr    = np.concatenate(idx_chunks).astype(np.int32) if idx_chunks else np.array([], dtype=np.int32)
    indptr_arr = np.array(new_indptr, dtype=np.int64)
    return scipy.sparse.csr_matrix((data_arr, idx_arr, indptr_arr), shape=(len(row_idx), n_cols))


def _subset_donors_obs(obs: pd.DataFrame, n: int, seed: int) -> Tuple[pd.DataFrame, np.ndarray]:
    donors = sorted(obs[BATCH_KEY].unique().tolist())
    rng = np.random.RandomState(seed)
    selected = sorted(rng.choice(donors, size=min(n, len(donors)), replace=False).tolist())
    print(f"  Subsetting to {len(selected)} donors: {selected}")
    local_idx = np.where(obs[BATCH_KEY].isin(selected))[0]
    return obs.iloc[local_idx].copy().reset_index(drop=True), local_idx


def _subset_donors_by_target_obs(obs: pd.DataFrame, target_ctrl: int, seed: int) -> Tuple[pd.DataFrame, np.ndarray]:
    donors = sorted(obs[BATCH_KEY].unique().tolist())
    rng = np.random.RandomState(seed)
    rng.shuffle(donors)
    selected, total = [], 0
    for d in donors:
        n_ctrl = ((obs[BATCH_KEY] == d) & (obs["condition"] == CTRL_LABEL)).sum()
        selected.append(d)
        total += n_ctrl
        if total >= target_ctrl:
            break
    print(f"  Selected {len(selected)} donors ({total:,} PBS cells): {selected}")
    local_idx = np.where(obs[BATCH_KEY].isin(selected))[0]
    return obs.iloc[local_idx].copy().reset_index(drop=True), local_idx


def _clean_scvi(adata: sc.AnnData) -> sc.AnnData:
    for key in ("_scvi", "_scvi_uuid", "_scvi_manager_uuid"):
        adata.uns.pop(key, None)
    return adata


def donor_train_test_split(
    adata: sc.AnnData, test_fraction: float, seed: int
) -> Tuple[List[str], List[str]]:
    donors = sorted(adata.obs[BATCH_KEY].unique().tolist())
    n_test = max(1, round(len(donors) * test_fraction))
    rng = np.random.RandomState(seed)
    shuffled = list(donors)
    rng.shuffle(shuffled)
    test_donors, train_donors = shuffled[:n_test], shuffled[n_test:]
    print(f"Donor split: {len(train_donors)} train {train_donors}, "
          f"{len(test_donors)} test {test_donors}")
    return train_donors, test_donors


def subset_for_training(
    adata: sc.AnnData, train_donors: List[str],
    contamination_frac: float = 0.0,
    contamination_cytokine: str = "IFN-alpha1",
    seed: int = 42,
    stratified: bool = False,
    stim_cell_type: Optional[str] = None,
    match_target_frac: bool = True,
) -> sc.AnnData:
    mask_ctrl = (
        adata.obs[BATCH_KEY].isin(train_donors) &
        (adata.obs["condition"] == CTRL_LABEL)
    )
    if contamination_frac <= 0:
        return _clean_scvi(adata[mask_ctrl].copy())

    mask_stim = (
        adata.obs[BATCH_KEY].isin(train_donors) &
        (adata.obs["condition"] == contamination_cytokine)
    )
    if stim_cell_type and CELL_TYPE_KEY in adata.obs.columns:
        mask_stim = mask_stim & (adata.obs[CELL_TYPE_KEY] == stim_cell_type)

    rng = np.random.RandomState(seed)
    ctrl_idx = np.where(mask_ctrl)[0]

    if stratified and CELL_TYPE_KEY in adata.obs.columns:
        selected_parts, kept_ctrl_parts = [], []
        cell_types = adata.obs[CELL_TYPE_KEY].values
        for ct in np.unique(cell_types[ctrl_idx]):
            ct_ctrl = ctrl_idx[cell_types[ctrl_idx] == ct]
            ct_stim = np.where(mask_stim & (cell_types == ct))[0]
            n_add_ct = int(len(ct_ctrl) * contamination_frac / (1.0 - contamination_frac))
            if n_add_ct > 0 and len(ct_stim) > 0:
                sel = rng.choice(ct_stim, min(n_add_ct, len(ct_stim)), replace=False)
                selected_parts.append(sel)
                if match_target_frac and len(sel) < n_add_ct:
                    n_ctrl_target = int(len(sel) * (1.0 - contamination_frac) / contamination_frac)
                    kept_ctrl_parts.append(rng.choice(ct_ctrl, min(n_ctrl_target, len(ct_ctrl)), replace=False))
                else:
                    kept_ctrl_parts.append(ct_ctrl)
            else:
                kept_ctrl_parts.append(ct_ctrl)
        selected = np.concatenate(selected_parts) if selected_parts else np.array([], dtype=np.int64)
        if match_target_frac:
            ctrl_idx = np.concatenate(kept_ctrl_parts) if kept_ctrl_parts else ctrl_idx
    else:
        stim_idx = np.where(mask_stim)[0]
        n_ctrl_full = int(mask_ctrl.sum())
        n_add = int(n_ctrl_full * contamination_frac / (1.0 - contamination_frac))
        selected = rng.choice(stim_idx, min(n_add, len(stim_idx)), replace=False)
        if match_target_frac and len(selected) < n_add:
            n_ctrl_target = int(len(selected) * (1.0 - contamination_frac) / contamination_frac)
            n_keep = min(n_ctrl_target, len(ctrl_idx))
            print(f"  [match_target_frac] stim capped at {len(selected)} (asked {n_add}); "
                  f"subsampling PBS {len(ctrl_idx)} → {n_keep} to hit {contamination_frac*100:.1f}%")
            ctrl_idx = rng.choice(ctrl_idx, n_keep, replace=False)

    combined = np.concatenate([ctrl_idx, selected])
    adata_train = _clean_scvi(adata[combined].copy())
    pct = len(selected) / len(combined) * 100
    mode = "stratified" if stratified else "uniform"
    stim_src = f" (from {stim_cell_type})" if stim_cell_type else ""
    print(f"  Training ({mode}): {len(ctrl_idx)} PBS + {len(selected)} {contamination_cytokine}{stim_src} ({pct:.1f}%)")
    return adata_train

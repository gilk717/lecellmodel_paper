#!/usr/bin/env python3
"""
Trainset Contamination Benchmark for LeCellModel.

Trains LeCellModel on a single cell type with controlled cytokine contamination,
then scores ALL training cells to evaluate anomaly detection robustness.

The key claim: LeCellModel score (Jacobian effective rank) is stable across
contamination levels, while density-based baselines (PCA-kNN, Mahalanobis,
IForest, scVI) degrade as stim cells become part of the training distribution.

Target experiments (all from Parse Biosciences pbmc_cytokines):

  Monocytes
  ---------
  IL-10 x CD16 Mono   : anti-inflammatory switch via IL-10R1/R2 -> STAT3.
                         CD16 has lower baseline IL-10R1 -> discrete shift.
  IL-10 x CD14 Mono   : same pathway, but CD14 is already partially
                         anti-inflammatory -> weaker, gradient-like shift.
  IL-4  x CD14 Mono   : M2 polarization via IL-4Ra -> STAT6.
                         CD14 starts M1-default -> large shift.
  IL-4  x CD16 Mono   : same STAT6 pathway in CD16 monocytes.

Usage:
    python scripts/trainset_contamination_benchmark.py \\
        --cytokine IL-10 --cell-type "CD16 Mono" \\
        --fracs 0.01 0.03 0.05 0.10

    # Run all target experiments:
    python scripts/trainset_contamination_benchmark.py --run-all
"""

import argparse
import gc
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_script_dir, "..", "src"))
sys.path.insert(0, _script_dir)

from config import BATCH_KEY
from benchmark_utils import (
    normalize_to_log1p,
    fit_pca,
    compute_knn_density,
    compute_mahalanobis_distance,
    compute_iforest_scores,
    compute_jepa_scores,
    compute_jepa_embeddings,
    compute_jepa_input_gradient,
    build_experiment_config,
    train_jepa,
    train_scvi_and_extract,
    compute_scvi_iforest_scores,
    compute_scvi_mahalanobis_scores,
    compute_scvi_knn_scores,
)

import os as _os

def _root_path(*parts):
    root = _os.environ.get("PROJECT_ROOT")
    if root is None:
        raise RuntimeError("Set PROJECT_ROOT env var. See README.md.")
    return _os.path.join(root, *parts)

# Re-use data loading and subset_for_training from the main benchmark
from benchmark_utils import (
    load_pbmc_cytokines_data,
    subset_for_training,
    PBMCCytokinesBenchmarkConfig,
    CTRL_LABEL,
)


# =============================================================================
# Target experiments
# =============================================================================

TARGETS = [
    {"cytokine": "IL-10", "cell_type": "CD16 Mono", "tag": "il10_cd16", "adversary_lambda_progress_factor": 1.0},
    {"cytokine": "IL-10", "cell_type": "CD14 Mono", "tag": "il10_cd14", "adversary_lambda_progress_factor": 1.4},
    {"cytokine": "IL-4",  "cell_type": "CD14 Mono", "tag": "il4_cd14",  "adversary_lambda_progress_factor": 1.4},
    {"cytokine": "IL-4",  "cell_type": "CD16 Mono", "tag": "il4_cd16",  "adversary_lambda_progress_factor": 1.0},
]

FIGURES_ROOT = _root_path("figures/trainset_contamination")


# =============================================================================
# Ground-truth pathway gene panels
# =============================================================================
# Canonical STAT / receptor biology per cytokine. Kept deliberately short; the
# claim is "methods enrich these consistently," not "these are exhaustive."
# Keys are (cytokine, cell_type). At runtime we intersect with adata.var_names
# and log which genes are missing.

# ── Dataset constraint ────────────────────────────────────────────────────────
# pbmc_cytokines.h5ad stores a pre-computed 2000-HVG set. Direct signaling
# intermediates (SOCS3, STAT3, JAK1/2, IL10RA/B, TNF, NLRP3, IL4R, FCER2 etc.)
# are absent. Panels use downstream effectors/surface markers that ARE present
# and have robust literature evidence for that cytokine.
#
# Confirmed present in dataset (from explicit var_names check):
#   IL-10/mono  CD163✓ CD163L1✓ IRAK3✓ MARCO✓ MRC1✓ | IL1B✓ IL6✓ CXCL10✓ CCL3✓ CCL4✓ CXCL8✓
#   IL-4/mono   CCL17✓ CCL22✓ MRC1✓ ALOX15✓ CCL18✓ CHI3L1✓ | IL1B✓ CXCL10✓

_IL10_PANEL = {
    # CD163/CD163L1: validated STAT3 binding sites, classic IL-10 scavenger receptor.
    # IRAK3 (IRAK-M): canonical IL-10→STAT3 target, suppresses TLR signaling.
    # MARCO: M2 scavenger receptor, co-regulated with IL-10 (weaker evidence than above).
    # MRC1 (CD206): anti-inflammatory macrophage marker; IL-10 and IL-4 both induce it.
    # Down-set: well-established IL-10-suppressed pro-inflammatory mediators.
    "stat3_up":    ["CD163", "CD163L1", "IRAK3", "MARCO", "MRC1", "F13A1"],
    "inflam_down": ["IL1B", "IL6", "CXCL10", "CCL3", "CCL4", "CXCL8"],
}
_IL4_MONO_PANEL = {
    # CCL17/CCL22 (MDC/TARC): direct STAT6 targets, most specific IL-4 monocyte response.
    # MRC1: IL-4→STAT6→MRC1 is better established than for IL-10.
    # ALOX15 (15-LOX): IL-4 strongly induces in monocytes/macrophages.
    # CCL18: secreted in IL-4-stimulated macrophages (indirect STAT6 regulation).
    # CHI3L1 (YKL-40): IL-4/IL-13 induced in macrophages.
    # No inflam_down: IL-4's anti-inflammatory effect is weaker/less direct than IL-10.
    "stat6_up": ["CCL17", "CCL22", "MRC1", "ALOX15", "CCL18", "CHI3L1", "F13A1"],
}
PATHWAY_GENES = {
    ("IL-10", "CD16 Mono"):  _IL10_PANEL,
    ("IL-10", "CD14 Mono"):  _IL10_PANEL,
    ("IL-4",  "CD14 Mono"):  _IL4_MONO_PANEL,
    ("IL-4",  "CD16 Mono"):  _IL4_MONO_PANEL,
}


def get_pathway_panel(cytokine: str, cell_type: str, var_names) -> Dict[str, List[str]]:
    """Intersect pathway panel with observed gene names. Warn on misses."""
    panel = PATHWAY_GENES.get((cytokine, cell_type))
    if panel is None:
        print(f"  [warn] No pathway panel for ({cytokine}, {cell_type}); gene-level metrics disabled.")
        return {}
    var_set = set(var_names)
    out = {}
    for direction, genes in panel.items():
        present = [g for g in genes if g in var_set]
        missing = [g for g in genes if g not in var_set]
        if missing:
            print(f"  [pathway] {direction}: missing {missing}")
        out[direction] = present
    return out




# =============================================================================
# Config
# =============================================================================

@dataclass
class ContamConfig:
    cytokine: str = "IL-10"
    cell_type: str = "CD16 Mono"
    fracs: List[float] = field(default_factory=lambda: [0.01, 0.03, 0.05, 0.10])
    output_dir: str = field(default_factory=lambda: _root_path("figures/trainset_contamination"))

    # Training
    epochs: int = 150
    batch_size: int = 1024
    lr: float = 5e-4
    lambda_reg: float = 0.35
    reg_type: str = "sigreg"          # "sigreg" (Epps-Pulley) or "vicreg"
    vicreg_var_coeff: float = 25.0    # VICReg only; lambda_reg scales their sum
    vicreg_cov_coeff: float = 1.0
    warmup_epochs: int = 10
    adversary_weight: float = 0.4
    adversary_lambda_progress_factor: float = 1.0

    # Scoring
    score_batch_size: int = 512
    pca_n_components: int = 50
    knn_k: int = 50

    # What to run
    use_pca_baselines: bool = True
    use_scvi: bool = True
    compute_gradients: bool = False         # per-gene attribution (expensive)
    gradient_max_cells: int = 1000          # subsample for gradient compute
    run_de_sanity: bool = True              # Wilcoxon sanity at frac=first only
    plot_umap: bool = True                  # per-frac diagnostic UMAP (memory-heavy on large pairs)

    # Persist the exact contaminated training AnnData for these fractions, so the
    # downstream analysis works off the identical cells the model was trained on.
    save_adata_fracs: List[float] = field(default_factory=lambda: [0.05])

    seed: int = 42

    data_path: str = _root_path("data/pbmc_cytokines/pbmc_cytokines.h5ad")


# =============================================================================
# Colors / names
# =============================================================================

COLORS = {
    "jepa":        "#1B6CA8",   # strong blue — protagonist
    "pca_knn":     "#D4645C",   # muted red
    "pca_mahal":   "#E09850",   # muted orange
    "iforest":     "#9B5D8C",   # muted purple
    "scvi_iforest":"#B07A8A",   # dusty rose
    "scvi_recon":  "#7A6E8A",   # lavender grey
    "scvi_mahal":  "#CC9E76",   # tan
    "scvi_knn":    "#5B7F95",   # slate
    "jepa_knn":    "#3E8E7E",   # teal — JEPA-projection baselines (green family)
    "jepa_mahal":  "#6BAF92",   # sage green
    "jepa_iforest":"#2E7D5B",   # deep green
    "random":      "#BBBBBB",
}

METHOD_NAMES = {
    "jepa":        "LeCellModel",
    "pca_knn":     "PCA k-NN",
    "pca_mahal":   "PCA Mahal.",
    "iforest":     "IForest",
    "scvi_iforest":"scVI IForest",
    "scvi_recon":  "scVI Recon",
    "scvi_mahal":  "scVI Mahal.",
    "scvi_knn":    "scVI k-NN",
    "jepa_knn":    "JEPA-proj k-NN",
    "jepa_mahal":  "JEPA-proj Mahal.",
    "jepa_iforest":"JEPA-proj IForest",
}

# Draw order: baselines first (background), LeCellModel last (foreground).
METHOD_ORDER = ["scvi_recon", "scvi_knn", "scvi_mahal", "scvi_iforest",
                "iforest", "pca_mahal", "pca_knn",
                "jepa_iforest", "jepa_mahal", "jepa_knn", "jepa"]

METHOD_STYLES = {
    "jepa":        {"marker": "o", "ls": "-",  "lw": 2.5, "ms": 6, "zorder": 10, "alpha": 1.0},
    "pca_knn":     {"marker": "s", "ls": "--", "lw": 1.0, "ms": 3.5, "zorder": 5, "alpha": 0.7},
    "pca_mahal":   {"marker": "D", "ls": "--", "lw": 1.0, "ms": 3.5, "zorder": 5, "alpha": 0.7},
    "iforest":     {"marker": "^", "ls": "--", "lw": 1.0, "ms": 3.5, "zorder": 5, "alpha": 0.7},
    "scvi_iforest":{"marker": "<", "ls": ":",  "lw": 1.0, "ms": 3.5, "zorder": 5, "alpha": 0.7},
    "scvi_recon":  {"marker": ">", "ls": ":",  "lw": 1.0, "ms": 3.5, "zorder": 5, "alpha": 0.7},
    "scvi_mahal":  {"marker": "*", "ls": ":",  "lw": 1.0, "ms": 4.5, "zorder": 5, "alpha": 0.7},
    "scvi_knn":    {"marker": "X", "ls": ":",  "lw": 1.0, "ms": 3.5, "zorder": 5, "alpha": 0.7},
    "jepa_knn":    {"marker": "s", "ls": "-.", "lw": 1.2, "ms": 3.5, "zorder": 6, "alpha": 0.8},
    "jepa_mahal":  {"marker": "D", "ls": "-.", "lw": 1.2, "ms": 3.5, "zorder": 6, "alpha": 0.8},
    "jepa_iforest":{"marker": "^", "ls": "-.", "lw": 1.2, "ms": 3.5, "zorder": 6, "alpha": 0.8},
}


# =============================================================================
# Scoring helpers
# =============================================================================

def compute_auroc(scores, labels):
    valid = ~np.isnan(scores)
    s, l = scores[valid], labels[valid]
    if len(np.unique(l)) < 2:
        return float("nan")
    return float(roc_auc_score(l, s))


def compute_auprc(scores, labels):
    valid = ~np.isnan(scores)
    s, l = scores[valid], labels[valid]
    if len(np.unique(l)) < 2:
        return float("nan")
    return float(average_precision_score(l, s))


# =============================================================================
# Biology enrichment helpers
# =============================================================================

def compute_signature_score(
    adata: sc.AnnData, panel: Dict[str, List[str]],
    ctrl_mask: np.ndarray,
) -> np.ndarray:
    """Signature score per cell: z-scored up-genes minus z-scored down-genes.

    Z-scores are computed against the PBS cells only (ctrl_mask), so stim
    cells are expressed relative to the control distribution. Operates on
    log1p-normalized data (computed internally — independent of adata.X state).
    """
    up_genes = []
    for k, g in panel.items():
        if not k.endswith("_down"):
            up_genes.extend(g)
    down_genes = panel.get("inflam_down", [])

    # log-normalize
    X = normalize_to_log1p(adata.X, already_normalized=False)
    var_idx = {g: i for i, g in enumerate(adata.var_names)}

    def _sig(genes):
        idx = [var_idx[g] for g in genes if g in var_idx]
        if not idx:
            return np.zeros(X.shape[0], dtype=np.float32)
        sub = X[:, idx].astype(np.float32)
        mu = sub[ctrl_mask].mean(axis=0, keepdims=True)
        sd = sub[ctrl_mask].std(axis=0, keepdims=True) + 1e-6
        z = (sub - mu) / sd
        return z.mean(axis=1).astype(np.float32)

    up_score = _sig(up_genes) if up_genes else np.zeros(X.shape[0], dtype=np.float32)
    down_score = _sig(down_genes) if down_genes else np.zeros(X.shape[0], dtype=np.float32)
    return up_score - down_score




# =============================================================================
# Core: single contamination run
# =============================================================================

def run_single_contamination(
    adata: sc.AnnData,
    cfg: ContamConfig,
    frac: float,
) -> Dict:
    """Train LeCellModel on contaminated data, score training cells, return metrics."""
    print(f"\n{'='*60}")
    print(f"  {cfg.cytokine} x {cfg.cell_type}  |  {frac*100:.0f}% contamination")
    print(f"{'='*60}")

    all_donors = sorted(adata.obs[BATCH_KEY].unique().tolist())

    # Build contaminated training set (reuse existing function)
    adata_train = subset_for_training(
        adata, all_donors, frac, cfg.cytokine, cfg.seed,
        stim_cell_type=cfg.cell_type,
    )
    is_stim = (adata_train.obs["condition"] != CTRL_LABEL).values.astype(int)
    n_donors = adata_train.obs[BATCH_KEY].nunique()
    realized_frac = float(is_stim.mean())
    print(f"  Realized: {adata_train.n_obs} cells, {is_stim.sum()} stim "
          f"({realized_frac*100:.2f}%)")

    # --- Persist the exact training set for downstream analysis ---
    # Saved before training so it survives a later failure. X holds raw counts (as
    # fed to the model); `is_stim` marks the spiked-in contaminating cells.
    if any(abs(frac - f) < 1e-9 for f in cfg.save_adata_fracs):
        adata_save = adata_train.copy()
        adata_save.obs["is_stim"] = is_stim
        adata_save.uns["contamination"] = {
            "cytokine": cfg.cytokine,
            "cell_type": cfg.cell_type,
            "requested_frac": float(frac),
            "realized_frac": realized_frac,
            "seed": int(cfg.seed),
            "n_stim": int(is_stim.sum()),
            "n_donors": int(n_donors),
            "ctrl_label": CTRL_LABEL,
        }
        adata_path = os.path.join(
            cfg.output_dir, f"adata_train_{int(round(frac*100))}pct.h5ad"
        )
        adata_save.write_h5ad(adata_path)
        del adata_save
        print(f"  Saved training data: {adata_path}", flush=True)

    # --- Train LeCellModel ---
    exp_cfg = build_experiment_config(
        n_genes=adata.n_vars, num_batches=n_donors,
        epochs=cfg.epochs, batch_size=cfg.batch_size,
        lr=cfg.lr, lambda_reg=cfg.lambda_reg,
        reg_type=cfg.reg_type,
        vicreg_var_coeff=cfg.vicreg_var_coeff,
        vicreg_cov_coeff=cfg.vicreg_cov_coeff,
        warmup_epochs=cfg.warmup_epochs,
        adversary_enabled=True,
        adversary_weight=cfg.adversary_weight,
        adversary_lambda_progress_factor=cfg.adversary_lambda_progress_factor,
        seed=cfg.seed, save_dir=cfg.output_dir,
    )
    model, _ = train_jepa(
        adata_train, exp_cfg,
        save_name=f"lecellmodel_contam_{int(frac*100)}pct.pt",
    )
    device = exp_cfg.system.device

    # --- Score ---
    jepa_raw = compute_jepa_scores(
        model, adata_train, device, cfg.score_batch_size,
        already_normalized=False,
    )
    scores = {"jepa": -jepa_raw}

    # --- Density/anomaly baselines on the JEPA projections themselves ---
    # Same three scorers as the PCA/scVI baselines, but on the LeCellModel projection
    # embedding (compute_jepa_embeddings == projector-head output p == X_scjepa_proj,
    # the canonical downstream embedding). Ablation isolates the JEPA scoring rule
    # (Jacobian log-spectrum) from the JEPA representation: these ask how well the
    # projection *geometry* alone detects contamination. Sign convention matches the
    # rest of the dict (higher = more anomalous), i.e. AUROC = roc_auc_score(is_stim, s).
    print("  [baseline] JEPA projection embeddings...", flush=True)
    Z_jepa = compute_jepa_embeddings(
        model, adata_train, device, batch_size=cfg.score_batch_size,
        already_normalized=False,
    )
    print("  [baseline] JEPA-kNN...", flush=True)
    scores["jepa_knn"]     = -compute_knn_density(Z_jepa, Z_jepa, k=cfg.knn_k)
    print("  [baseline] JEPA-Mahal...", flush=True)
    scores["jepa_mahal"]   = compute_mahalanobis_distance(Z_jepa, Z_jepa)
    print("  [baseline] JEPA-IForest...", flush=True)
    scores["jepa_iforest"] = -compute_iforest_scores(Z_jepa, Z_jepa)

    if cfg.use_pca_baselines:
        print("  [baseline] normalizing + PCA...", flush=True)
        X_all = normalize_to_log1p(adata_train.X, already_normalized=False)
        X_pca, _ = fit_pca(X_all, cfg.pca_n_components)
        print("  [baseline] PCA-kNN...", flush=True)
        scores["pca_knn"]   = -compute_knn_density(X_pca, X_pca, k=cfg.knn_k)
        print("  [baseline] PCA-Mahal...", flush=True)
        scores["pca_mahal"] = compute_mahalanobis_distance(X_pca, X_pca)
        print("  [baseline] IForest...", flush=True)
        scores["iforest"]   = -compute_iforest_scores(X_pca, X_pca)

    sr = None
    if cfg.use_scvi:
        print("  [baseline] training scVI (100 epochs)...", flush=True)
        scvi_bk = BATCH_KEY if n_donors > 1 else None
        sr = train_scvi_and_extract(
            adata_train=adata_train, adata_score=adata_train,
            n_latent=30, max_epochs=100, seed=cfg.seed, batch_key=scvi_bk,
        )
        print("  [baseline] scVI scores...", flush=True)
        scores["scvi_iforest"] = -compute_scvi_iforest_scores(sr.latent_train, sr.latent_score)
        scores["scvi_recon"]   = -sr.recon_error_score
        scores["scvi_mahal"]   = -compute_scvi_mahalanobis_scores(sr.latent_score, sr.latent_train)
        scores["scvi_knn"]     = -compute_scvi_knn_scores(sr.latent_train, sr.latent_score, k=cfg.knn_k)

    # --- UMAP (diagnostic only; the neighbors+UMAP on large cell sets is the
    #     memory high-water mark, so it can be skipped for big pairs) ---
    if cfg.plot_umap:
        print("  [umap] computing embedding UMAP...", flush=True)
        _plot_umap(model, adata_train, scores, is_stim, cfg, frac)
    else:
        print("  [umap] skipped (cfg.plot_umap=False)", flush=True)

    # --- Pathway signature correlation (cell-level) ---
    ctrl_mask = ~is_stim.astype(bool)
    panel = get_pathway_panel(cfg.cytokine, cfg.cell_type, adata_train.var_names)
    signature = None
    if panel:
        signature = compute_signature_score(adata_train, panel, ctrl_mask)

    # --- Optional: save per-stim-cell gradients + input×gradient ---
    frac_pct = int(frac * 100)
    if cfg.compute_gradients:
        stim_idx = np.where(is_stim.astype(bool))[0]
        if cfg.gradient_max_cells and len(stim_idx) > cfg.gradient_max_cells:
            rng = np.random.default_rng(cfg.seed)
            stim_idx = rng.choice(stim_idx, size=cfg.gradient_max_cells, replace=False)
        print(f"  Computing JEPA gradients on {len(stim_idx)} stim cells...")
        adata_stim = adata_train[stim_idx].copy()
        G = compute_jepa_input_gradient(
            model, adata_stim, device, batch_size=8, already_normalized=False,
        )
        X_norm = normalize_to_log1p(adata_stim.X, already_normalized=False)
        np.savez_compressed(
            os.path.join(cfg.output_dir, f"gradients_{frac_pct}pct.npz"),
            gradient=G,
            input_x_gradient=(X_norm * G).astype(np.float32),
            var_names=np.array(adata_train.var_names, dtype=object),
            cell_indices=stim_idx,
        )
        print(f"  Saved gradients: gradients_{frac_pct}pct.npz")

    # --- Persist per-cell scores and signature ---
    np.savez_compressed(
        os.path.join(cfg.output_dir, f"scores_{frac_pct}pct.npz"),
        is_stim=is_stim,
        signature=signature if signature is not None else np.array([]),
        var_names=np.array(adata_train.var_names, dtype=object),
        **{f"score_{k}": v for k, v in scores.items()},
    )

    if sr is not None:
        del sr
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # --- Metrics ---
    metrics = {}
    for name, s in scores.items():
        metrics[f"auroc_{name}"] = compute_auroc(s, is_stim)
        metrics[f"auprc_{name}"] = compute_auprc(s, is_stim)

    # Signature correlation per method (stim cells only)
    if signature is not None and is_stim.sum() > 5:
        stim_mask = is_stim.astype(bool)
        for name, s in scores.items():
            valid = stim_mask & ~np.isnan(s)
            if valid.sum() < 5:
                metrics[f"spearman_{name}"] = float("nan")
                continue
            rho, _ = spearmanr(s[valid], signature[valid])
            metrics[f"spearman_{name}"] = float(rho) if np.isfinite(rho) else float("nan")

    print(f"\n  Cell-level ({frac*100:.0f}% contamination):")
    for name in scores:
        extra = ""
        if f"spearman_{name}" in metrics:
            extra = f"  ρ(sig)={metrics[f'spearman_{name}']:+.3f}"
        print(f"    {METHOD_NAMES.get(name, name):20s}  "
              f"AUROC={metrics[f'auroc_{name}']:.4f}  "
              f"AUPRC={metrics[f'auprc_{name}']:.4f}{extra}")

    return {
        "contamination_frac": realized_frac,
        "requested_frac": frac,
        "n_cells": adata_train.n_obs,
        "n_stim": int(is_stim.sum()),
        **metrics,
    }


# =============================================================================
# Plotting — paper-ready
# =============================================================================

# Global matplotlib settings for publication figures
_FONT_PARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.transparent": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "ps.fonttype": 42,
}


def _apply_paper_style():
    plt.rcParams.update(_FONT_PARAMS)


def _despine(ax, top=True, right=True):
    ax.spines["top"].set_visible(not top)
    ax.spines["right"].set_visible(not right)


def _plot_umap(model, adata_train, scores, is_stim, cfg, frac):
    """UMAP colored by condition and LeCellModel score — paper-quality."""
    _apply_paper_style()
    frac_pct = int(frac * 100)
    print(f"  Computing UMAP ({frac_pct}% contamination)...")
    device = next(model.parameters()).device
    embeddings = compute_jepa_embeddings(
        model, adata_train, str(device), already_normalized=False,
    )
    adata_u = sc.AnnData(X=embeddings)
    adata_u.obs["condition"] = adata_train.obs["condition"].values
    adata_u.obs["jepa_score"] = scores["jepa"].astype(np.float32)

    sc.pp.neighbors(adata_u, use_rep="X", n_neighbors=30)
    sc.tl.umap(adata_u, min_dist=0.3)
    xy = adata_u.obsm["X_umap"]

    # Adaptive point size: smaller for large datasets, bigger for small
    n = len(xy)
    pt_bg = max(0.5, min(4, 8000 / n))       # PBS (background)
    pt_fg = max(2, min(10, 20000 / n))        # stim (foreground, 3-4x larger)
    pt_score = max(0.5, min(4, 8000 / n))     # score panel

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    fig.subplots_adjust(wspace=0.25)

    # --- Panel a: condition ---
    ax = axes[0]
    ctrl_mask = (adata_u.obs["condition"] == CTRL_LABEL).values
    stim_idx = np.where(~ctrl_mask)[0]
    pbs_idx = np.where(ctrl_mask)[0]
    # Draw PBS first, then stim on top (always visible)
    np.random.shuffle(pbs_idx)
    ax.scatter(xy[pbs_idx, 0], xy[pbs_idx, 1], s=pt_bg, alpha=0.45,
               color="#5B9BB5", label="PBS", rasterized=True, linewidths=0)
    ax.scatter(xy[stim_idx, 0], xy[stim_idx, 1], s=pt_fg, alpha=0.85,
               color="#C0392B", label=cfg.cytokine, rasterized=True,
               linewidths=0.3, edgecolors="#8B0000")
    leg = ax.legend(markerscale=3, frameon=True, loc="lower left",
                    handletextpad=0.4, fontsize=8, fancybox=False,
                    edgecolor="#CCCCCC", facecolor="white", framealpha=0.85)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    ax.set_title(f"Condition ({frac_pct}% {cfg.cytokine})", fontsize=10, pad=6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # --- Panel b: LeCellModel score ---
    ax = axes[1]
    s = adata_u.obs["jepa_score"].values
    vmin, vmax = np.percentile(s, [2, 98])
    # Sort: plot bulk first, anomalous cells (low score) drawn last on top
    order = np.argsort(-s)  # high score first (normal), low score last (anomalous on top)
    im = ax.scatter(xy[order, 0], xy[order, 1], c=s[order], s=pt_score, alpha=0.55,
                     cmap="coolwarm_r", vmin=vmin, vmax=vmax,
                     rasterized=True, linewidths=0)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7, aspect=25, pad=0.02)
    cbar.set_label("LeCellModel score (low = anomalous)", fontsize=7.5, labelpad=4)
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.outline.set_linewidth(0.4)
    ax.set_title("LeCellModel score", fontsize=10, pad=6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    path = os.path.join(cfg.output_dir, f"umap_contam_{frac_pct}pct.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved UMAP: {path}")


def plot_contamination_curves(results, cfg):
    """Cell-level + signature-correlation contamination curves."""
    _apply_paper_style()
    fracs = sorted(results.keys())
    if len(fracs) < 2:
        return

    # Map realized fracs to clean requested fracs for display
    requested = [results[f].get("requested_frac", f) for f in fracs]
    x_display = np.array([r * 100 for r in requested])
    x_labels = [f"{v:.0f}" for v in x_display]

    # Decide whether to include a signature-correlation panel.
    has_sig = any(
        any(k.startswith("spearman_") for k in results[f])
        for f in fracs
    )
    n_panels = 3 if has_sig else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(3.6 * n_panels, 3), sharey=False)
    if n_panels == 1:
        axes = [axes]

    panel_specs = [("auroc", "AUROC"), ("auprc", "AUPRC")]
    if has_sig:
        panel_specs.append(("spearman", "Spearman ρ(score, pathway signature)"))

    for panel_idx, (metric, ylabel) in enumerate(panel_specs):
        ax = axes[panel_idx]

        # Plot baselines first (background), LeCellModel last (foreground)
        for name in METHOD_ORDER:
            style = METHOD_STYLES.get(name)
            if style is None:
                continue
            vals = [results[f].get(f"{metric}_{name}", float("nan")) for f in fracs]
            if all(np.isnan(v) for v in vals):
                continue
            ax.plot(x_display, vals,
                    marker=style["marker"], linestyle=style["ls"],
                    color=COLORS.get(name, "#333"),
                    lw=style["lw"], markersize=style["ms"],
                    zorder=style["zorder"], alpha=style.get("alpha", 1.0),
                    label=METHOD_NAMES.get(name, name) if panel_idx == 0 else None)

        if metric == "auroc":
            ax.axhline(0.5, color="#BBBBBB", ls="-", lw=0.6, zorder=0)
        if metric == "spearman":
            ax.axhline(0.0, color="#BBBBBB", ls="-", lw=0.6, zorder=0)

        ax.set_xlabel("Training-set contamination (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_display)
        ax.set_xticklabels(x_labels)
        if metric == "auroc":
            ax.set_ylim(0.4, 1.02)
        elif metric == "auprc":
            ax.set_ylim(0.0, 1.02)
        else:
            # Spearman: symmetric around 0
            ax.set_ylim(-0.2, 1.0)
        _despine(ax)
        ax.grid(axis="y", alpha=0.15, linewidth=0.4)

    # Shared legend below — LeCellModel first, then PCA group, then scVI group
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(4, len(handles)), frameon=False,
               fontsize=7, handlelength=2.2, columnspacing=1.5,
               handletextpad=0.6, bbox_to_anchor=(0.5, -0.12))

    fig.suptitle(f"{cfg.cytokine} x {cfg.cell_type}", fontsize=10, fontweight="bold", y=1.02)
    fig.tight_layout()

    path = os.path.join(cfg.output_dir, "contamination_curves.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved contamination curves: {path}")


def plot_de_sanity(adata, cfg, panel: Dict[str, List[str]]):
    """Top-50 DE between PBS and stim; highlight pathway genes."""
    _apply_paper_style()
    ad = adata.copy()
    ad.obs["_cond"] = np.where(
        ad.obs["condition"].values == CTRL_LABEL, "ctrl", "stim"
    )
    if ad.obs["_cond"].nunique() < 2:
        print("  [de_sanity] need both PBS and stim; skipping.")
        return
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    try:
        sc.tl.rank_genes_groups(ad, "_cond", groups=["stim"], reference="ctrl",
                                method="wilcoxon", use_raw=False)
    except Exception as e:
        print(f"  [de_sanity] failed: {e}")
        return
    names = np.array(ad.uns["rank_genes_groups"]["names"]["stim"]).astype(str)
    scores = np.array(ad.uns["rank_genes_groups"]["scores"]["stim"], dtype=np.float32)
    top_n = 50
    top = names[:top_n]
    top_scores = scores[:top_n]

    # Separate up/down panel genes so we can annotate them differently.
    up_keys   = [k for k in panel if not k.endswith("_down")]
    down_keys = [k for k in panel if k.endswith("_down")]
    up_genes   = {g for k in up_keys   for g in panel[k]}
    down_genes = {g for k in down_keys for g in panel[k]}
    panel_set  = up_genes | down_genes

    colors = ["#C0392B" if g in panel_set else "#7FB3D3" for g in top]

    fig, ax = plt.subplots(figsize=(4.5, 9))
    y = np.arange(len(top))[::-1]
    ax.barh(y, top_scores, color=colors, height=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels(top, fontsize=7)
    ax.set_xlabel("Wilcoxon z-score (stim > ctrl)")
    ax.set_title(f"{cfg.cytokine} × {cfg.cell_type} — top {top_n} DE genes\n"
                 f"(red = in pathway panel; ↓-genes expected in bottom ranks)", fontsize=9)
    _despine(ax)
    panel_hits_up = [g for g in top if g in up_genes]
    # Only flag UP genes missing from top-200; down-genes are expected to be absent here.
    missing_up = [g for g in up_genes if g not in names[:200]]
    ax.text(
        0.98, 0.02,
        f"up-panel genes in top-{top_n}: {len(panel_hits_up)}/{len(up_genes)}\n"
        f"up-genes not in top-200: {missing_up if missing_up else '—'}\n"
        f"down-panel genes ({len(down_genes)}): checked via negative z-scores",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7, color="#444",
    )
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, "de_sanity.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved DE sanity: {path}")




# =============================================================================
# Main
# =============================================================================

def _make_load_cfg(cfg: ContamConfig) -> PBMCCytokinesBenchmarkConfig:
    """Build a PBMCCytokinesBenchmarkConfig just for data loading."""
    load_cfg = PBMCCytokinesBenchmarkConfig()
    load_cfg.data_path = cfg.data_path
    load_cfg.cytokines = [cfg.cytokine]
    load_cfg.contamination_cytokine = cfg.cytokine
    load_cfg.cell_type_filter = cfg.cell_type
    return load_cfg


def run_experiment(cfg: ContamConfig):
    """Run a full contamination sweep for one cytokine x cell type pair."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    print(f"\n{'#'*70}")
    print(f"# {cfg.cytokine} x {cfg.cell_type}")
    print(f"# fracs: {cfg.fracs}")
    reg_desc = cfg.reg_type
    if cfg.reg_type == "vicreg":
        reg_desc += f"(var={cfg.vicreg_var_coeff}, cov={cfg.vicreg_cov_coeff})"
    elif cfg.reg_type == "vicreg_var_only":
        reg_desc += f"(var={cfg.vicreg_var_coeff}, cov dropped)"
    print(f"# reg={reg_desc}  lambda_reg={cfg.lambda_reg}  "
          f"adversary_weight={cfg.adversary_weight}")
    print(f"# output: {cfg.output_dir}")
    print(f"{'#'*70}")

    load_cfg = _make_load_cfg(cfg)
    adata = load_pbmc_cytokines_data(load_cfg)
    print(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes\n")

    # One-time DE sanity: PBS vs stim in the full (uncontaminated) cell-type pool.
    panel = get_pathway_panel(cfg.cytokine, cfg.cell_type, adata.var_names)
    if cfg.run_de_sanity and panel:
        plot_de_sanity(adata, cfg, panel)

    results = {}
    for frac in cfg.fracs:
        res = run_single_contamination(adata, cfg, frac)
        results[res["contamination_frac"]] = res

    plot_contamination_curves(results, cfg)

    # Save results
    out_path = os.path.join(cfg.output_dir, "results.json")
    # Convert for JSON serialization
    serializable = {}
    for k, v in results.items():
        serializable[str(k)] = {
            kk: (float(vv) if isinstance(vv, (np.floating, float)) else vv)
            for kk, vv in v.items()
        }
    with open(out_path, "w") as f:
        json.dump({
            "cytokine": cfg.cytokine,
            "cell_type": cfg.cell_type,
            "lambda_reg": cfg.lambda_reg,
            "reg_type": cfg.reg_type,
            "vicreg_var_coeff": cfg.vicreg_var_coeff,
            "vicreg_cov_coeff": cfg.vicreg_cov_coeff,
            "adversary_weight": cfg.adversary_weight,
            "seed": cfg.seed,
            "epochs": cfg.epochs,
            "results": serializable,
        }, f, indent=2)
    print(f"\nSaved results: {out_path}")

    # Print summary table
    print(f"\n{'='*70}")
    print(f"SUMMARY: {cfg.cytokine} x {cfg.cell_type}")
    print(f"{'='*70}")
    fracs_sorted = sorted(results.keys())
    methods = [n for n in METHOD_STYLES if any(f"auroc_{n}" in results[f] for f in fracs_sorted)]
    header = f"  {'frac%':>6}"
    for m in methods:
        header += f"  {METHOD_NAMES.get(m, m):>16}"
    print(header)
    print("-" * len(header))
    for frac in fracs_sorted:
        line = f"  {frac*100:>5.1f}%"
        for m in methods:
            v = results[frac].get(f"auroc_{m}", float("nan"))
            line += f"  {v:>16.4f}"
        print(line)


def parse_args():
    p = argparse.ArgumentParser(
        description="LeCellModel trainset contamination benchmark")

    p.add_argument("--cytokine",          type=str, default=None)
    p.add_argument("--cell-type",         type=str, default=None)
    p.add_argument("--fracs",             type=float, nargs="+",
                   default=[0.01, 0.03, 0.05, 0.10])
    p.add_argument("--output-dir",        type=str, default=None)

    p.add_argument("--lambda-reg",        type=float, default=0.35)
    p.add_argument("--reg-type",           type=str, default="sigreg",
                   choices=["sigreg", "vicreg", "vicreg_var_only"],
                   help="Isotropy regularizer. NOTE: --lambda-reg does not "
                        "transfer between the two (SIGReg's statistic is scaled "
                        "by batch size, VICReg's terms are O(1)).")
    p.add_argument("--vicreg-var-coeff",   type=float, default=25.0,
                   help="VICReg variance weight (paper default 25).")
    p.add_argument("--vicreg-cov-coeff",   type=float, default=1.0,
                   help="VICReg covariance weight (paper default 1).")
    p.add_argument("--adversary-weight",  type=float, default=0.4)
    p.add_argument("--adversary-lambda-progress-factor", type=float, default=1.0,
                   help="Controls speed of adversary lambda ramp (higher = faster)")
    p.add_argument("--epochs",            type=int,   default=150)
    p.add_argument("--seed",              type=int,   default=42)

    p.add_argument("--no-baselines",      action="store_true",
                   help="Skip PCA and scVI baselines, only compute LeCellModel score")
    p.add_argument("--no-scvi",           action="store_true",
                   help="Skip scVI baselines only")

    p.add_argument("--run-all",           action="store_true",
                   help="Run all target experiments sequentially")

    p.add_argument("--compute-gradients", action="store_true",
                   help="Compute per-gene ∂score/∂x attributions (JEPA + baselines).")
    p.add_argument("--gradient-max-cells", type=int, default=1000,
                   help="Max stim cells for gradient computation.")
    p.add_argument("--skip-de-sanity",    action="store_true",
                   help="Skip the one-time PBS-vs-stim DE sanity plot.")
    p.add_argument("--skip-umap",         action="store_true",
                   help="Skip the per-fraction diagnostic UMAP (its neighbors+UMAP on "
                        "large cell sets is the memory high-water mark).")
    p.add_argument("--save-adata-fracs",  type=float, nargs="*", default=[0.05],
                   help="Save the contaminated training AnnData at these fractions "
                        "(default: 0.05). Pass with no values to disable.")
    return p.parse_args()


def main():
    args = parse_args()
    base_output = args.output_dir or FIGURES_ROOT
    seed_suffix = f"seed_{args.seed}"

    if args.run_all:
        for target in TARGETS:
            cfg = ContamConfig(
                cytokine=target["cytokine"],
                cell_type=target["cell_type"],
                fracs=args.fracs,
                output_dir=os.path.join(base_output, target["tag"], seed_suffix),
                epochs=args.epochs,
                lambda_reg=args.lambda_reg,
                reg_type=args.reg_type,
                vicreg_var_coeff=args.vicreg_var_coeff,
                vicreg_cov_coeff=args.vicreg_cov_coeff,
                adversary_weight=args.adversary_weight,
                adversary_lambda_progress_factor=(
                    args.adversary_lambda_progress_factor
                    if args.adversary_lambda_progress_factor != 1.0
                    else target.get("adversary_lambda_progress_factor", 1.0)
                ),
                use_pca_baselines=not args.no_baselines,
                use_scvi=not args.no_baselines and not args.no_scvi,
                compute_gradients=args.compute_gradients,
                gradient_max_cells=args.gradient_max_cells,
                run_de_sanity=not args.skip_de_sanity,
                save_adata_fracs=args.save_adata_fracs,
                plot_umap=not args.skip_umap,
                seed=args.seed,
            )
            run_experiment(cfg)
        return

    if not args.cytokine or not args.cell_type:
        print("Error: --cytokine and --cell-type required (or use --run-all)")
        sys.exit(1)

    tag = f"{args.cytokine}_{args.cell_type}".lower().replace(" ", "_").replace("-", "")
    cfg = ContamConfig(
        cytokine=args.cytokine,
        cell_type=args.cell_type,
        fracs=args.fracs,
        output_dir=os.path.join(args.output_dir or os.path.join(FIGURES_ROOT, tag), seed_suffix),
        epochs=args.epochs,
        lambda_reg=args.lambda_reg,
        reg_type=args.reg_type,
        vicreg_var_coeff=args.vicreg_var_coeff,
        vicreg_cov_coeff=args.vicreg_cov_coeff,
        adversary_weight=args.adversary_weight,
        adversary_lambda_progress_factor=args.adversary_lambda_progress_factor,
        use_pca_baselines=not args.no_baselines,
        use_scvi=not args.no_baselines and not args.no_scvi,
        compute_gradients=args.compute_gradients,
        gradient_max_cells=args.gradient_max_cells,
        run_de_sanity=not args.skip_de_sanity,
        save_adata_fracs=args.save_adata_fracs,
        plot_umap=not args.skip_umap,
        seed=args.seed,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()

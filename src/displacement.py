"""Displacement prediction auxiliary loss.

A small predictor learns to predict how perturbations in gene expression
space displace cells in the learned projection space.  This regularizes
the encoder+projector to maintain a smooth, predictable mapping — the
predictor has limited capacity, so the encoder must cooperate by keeping
its Jacobian well-behaved.

Architecture mirrors JEPA: the main objective predicts masked views from
unmasked views; the displacement predictor predicts perturbation outcomes
from the unperturbed embedding and perturbation direction.

Perturbation strategy:
    For each cell, sample a random subset of genes and perturb along that
    direction.  Magnitude is either a fixed scale (dynamic_sigma) or
    calibrated per-gene by expression variance in the current batch
    (scale_by_gene_std=True).  This probes the Jacobian in random
    directions, encouraging smoothness without requiring precomputed
    gene programs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalization (matches NormalizeAndLogTransform in augmentations.py)
# ---------------------------------------------------------------------------

def normalize_log(x_raw: torch.Tensor, target_sum: float = 1e4) -> torch.Tensor:
    """Library-size normalize + log1p.  Input: raw counts (B, G)."""
    x = x_raw.clamp(min=0.0)
    cell_sums = x.sum(dim=1, keepdim=True)
    x_norm = torch.where(
        cell_sums > 0, x / cell_sums * target_sum, torch.zeros_like(x)
    )
    return torch.log1p(x_norm)


# ---------------------------------------------------------------------------
# Displacement predictor
# ---------------------------------------------------------------------------

class DisplacementPredictor(nn.Module):
    """Predicts displacement Δp in projection space from (p, v_dir).

    A fixed random projection R (n_genes → dir_dim) encodes the gene-space
    perturbation direction into a compact representation.  The predictor
    then maps (p, v_dir) → predicted Δp.
    """

    def __init__(self, latent_dim: int, hidden: int = 256,
                 n_genes: int = 2000, dir_dim: int = 64):
        super().__init__()
        rng = torch.Generator()
        rng.manual_seed(42)
        R = torch.randn(n_genes, dir_dim, generator=rng) / (dir_dim ** 0.5)
        self.register_buffer("proj", F.normalize(R, p=2, dim=0))
        self.net = nn.Sequential(
            nn.Linear(latent_dim + dir_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )

    def encode_dir(self, gene_vec: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Project gene-space direction vector(s) to dir_dim.
        normalize=True (default) for binary masks where only direction matters.
        normalize=False for continuous vectors (e.g. log_alpha) where scale is informative."""
        out = gene_vec @ self.proj
        return F.normalize(out, dim=-1) if normalize else out

    def forward(self, p: torch.Tensor, v_dir: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([p, v_dir], dim=-1))


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def displacement_loss(
    pred_delta: torch.Tensor,
    actual_delta: torch.Tensor,
    mag_weight: float = 0.1,
    min_norm: float = 1e-4,
) -> tuple[torch.Tensor, float, int]:
    """Cosine direction loss + scalar magnitude MSE.

    Returns (loss, mean_cosine_sim, n_valid).
    """
    actual_norm = actual_delta.norm(dim=-1)
    valid = actual_norm > min_norm
    n_valid = int(valid.sum().item())

    if n_valid == 0:
        return pred_delta.sum() * 0.0, 0.0, 0

    pred_v = pred_delta[valid]
    actual_v = actual_delta[valid]

    cos_sim = F.cosine_similarity(pred_v, actual_v, dim=-1)
    dir_loss = (1.0 - cos_sim).mean()

    mag_loss = F.mse_loss(
        pred_v.norm(dim=-1),
        actual_v.norm(dim=-1).detach(),
    )

    return dir_loss + mag_weight * mag_loss, cos_sim.mean().item(), n_valid


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def compute_displacement_loss(
    encoder: nn.Module,
    projector: nn.Module,
    x_raw: torch.Tensor,
    predictor: DisplacementPredictor,
    cfg,
) -> dict:
    """Compute displacement prediction loss for one batch.

    Steps:
        1. Subsample cells, normalize to log-space.
        2. Compute p_clean WITH grad (encoder gets gradient through here).
        3. Sample random gene mask per cell, optionally scale by per-gene
           variance (scale_by_gene_std) or use fixed dynamic_sigma.
        4. Perturb, compute p_pert WITHOUT grad (prevents collapse).
        5. Predictor predicts Δp from (p_clean, direction_encoding).
        6. Cosine + magnitude loss between predicted and actual Δp.

    Returns dict with "loss" (tensor) and float metrics.
    """
    B, G = x_raw.shape
    subset_size = max(1, int(B * cfg.subset_fraction))
    idx = torch.randperm(B, device=x_raw.device)[:subset_size]

    x_sub = normalize_log(x_raw[idx])  # (S, G)

    # Clean projection — WITH grad (encoder gradient path)
    p_clean = projector(encoder(x_sub))  # (S, latent_dim)

    # --- Sample perturbation ---
    k = min(cfg.genes_per_perturbation, G)

    with torch.no_grad():
        # Sample genes — proportional to expression or uniform
        if cfg.sample_by_expression:
            probs = x_sub.detach().clamp(min=1e-6)
        else:
            probs = torch.ones(subset_size, G, device=x_raw.device)

        gene_idx = torch.multinomial(probs, k, replacement=False)  # (S, k)

        # Build sparse direction mask
        d_m = torch.zeros(subset_size, G, device=x_raw.device)
        d_m.scatter_(1, gene_idx, 1.0)

        # Perturbation scaling
        if cfg.scale_by_gene_std:
            # Data-calibrated: each gene perturbed proportional to its
            # batch std.  dynamic_sigma acts as a multiplier (1.0 = ~1 std).
            gene_std = x_sub.std(dim=0).clamp(min=1e-4)  # (G,)
            d_m_scaled = d_m * gene_std.unsqueeze(0)      # (S, G) — NOT normalized
            alpha = torch.randn(subset_size, device=x_raw.device) * cfg.dynamic_sigma
            x_pert = (x_sub + alpha.unsqueeze(1) * d_m_scaled).clamp(min=0.0)
        else:
            # Fixed scale: unit direction × dynamic_sigma
            d_m_scaled = F.normalize(d_m, p=2, dim=1)     # (S, G)
            alpha = torch.randn(subset_size, device=x_raw.device) * cfg.dynamic_sigma
            x_pert = (x_sub + alpha.unsqueeze(1) * d_m_scaled).clamp(min=0.0)

    # Direction encoding (unscaled binary mask — predictor learns the mapping)
    d_m_dir = F.normalize(d_m, p=2, dim=1)
    v_dir = predictor.encode_dir(d_m_dir)  # (S, dir_dim)

    # Perturbed projection — NO grad (prevents collapse)
    with torch.no_grad():
        p_pert = projector(encoder(x_pert))

    delta_p = p_pert - p_clean.detach()

    # Predict displacement
    pred_delta = predictor(p_clean, v_dir)

    loss, cos, n_valid = displacement_loss(
        pred_delta, delta_p, mag_weight=cfg.mag_weight,
    )

    return {
        "loss": loss,
        "module_cos": cos,
        "module_loss": loss.item(),
    }

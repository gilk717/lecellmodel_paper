"""
GPU-based augmentation pipeline for scJEPA.
Uses a modular Compose pattern for flexible, extensible transformations.
"""

import torch
import torch.nn as nn

from config import DEFAULT_TARGET_SUM

# =============================================================================
# Base Augmentation Classes
# =============================================================================


class Augmentation(nn.Module):
    """Base class for all single-cell augmentations."""

    def forward(self, x, projection=None):
        return x


class RandomMask(Augmentation):
    """Randomly masks genes (sets to zero) with probability mask_ratio."""

    def __init__(self, mask_ratio=0.4):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, x, projection=None):
        if self.mask_ratio <= 0:
            return x
        mask = torch.rand_like(x) > self.mask_ratio
        return x * mask


class GaussianNoise(Augmentation):
    """Adds random Gaussian noise to expression values."""

    def __init__(self, std=0.1):
        super().__init__()
        self.std = std

    def forward(self, x, projection=None):
        if self.std <= 0:
            return x
        noise = torch.randn_like(x) * self.std
        # Clamp to 0 to prevent negative expression values
        return (x + noise).clamp(min=0.0)


class Compose(Augmentation):
    """Chains multiple augmentations sequentially."""

    def __init__(self, transforms):
        super().__init__()
        self.transforms = nn.ModuleList(transforms)

    def forward(self, x, projection=None, batch_ids=None):
        for t in self.transforms:
            if getattr(t, "NEEDS_BATCH_IDS", False):
                x = t(x, projection=projection, batch_ids=batch_ids)
            else:
                x = t(x, projection=projection)
        return x


# =============================================================================
# View Generator
# =============================================================================


class PoissonResampling(Augmentation):
    """
    FAST vectorized approximation of multinomial resampling using Poisson sampling.

    Mathematically: For large counts, Poisson(λ) ≈ component of Multinomial(N, p)
    where λ = N*p. This is the standard approximation used in scRNA-seq simulators.

    Advantages:
    - Fully vectorized (no loops)
    - ~100x faster than exact multinomial
    - Statistically very similar for typical count ranges

    Disadvantages:
    - Total count is not exactly preserved (close but not identical)
    - Less accurate for very low counts (< 10)
    """

    def __init__(self, rate=1.0):
        super().__init__()
        self.rate = (
            rate  # Poisson rate (1.0 = same expected counts, 0.8 = 20% downsampling)
        )

    def forward(self, x, projection=None):
        """
        Args:
            x: (B, G) tensor of raw counts
        Returns:
            resampled: (B, G) tensor where each count is resampled from Poisson(count * rate)
        """
        x = torch.clamp(x, min=0.0)

        # For each count value, sample from Poisson(λ = count * rate)
        # This is vectorized across all cells and genes
        lambda_param = x * self.rate

        # Poisson sampling (fully vectorized!)
        resampled = torch.poisson(lambda_param)

        return resampled


class NormalizeAndLogTransform(Augmentation):
    """Normalizes each cell to a target sum and applies log1p transformation."""

    def __init__(self, target_sum=1e4):
        super().__init__()
        self.target_sum = target_sum
        self._warned = False  # Only warn once

    def forward(self, x, projection=None):
        # Clip negatives (from noise/mixup)
        x = torch.clamp(x, min=0.0)
        
        # Warn if data appears to already be log-transformed
        if not self._warned:
            x_max = x.max().item()
            if x_max < 50:
                import warnings
                warnings.warn(
                    f"⚠️  NormalizeAndLogTransform: X.max()={x_max:.2f} < 15. "
                    f"Data may already be log-normalized! "
                    f"Expected raw counts with max >> 50.",
                    RuntimeWarning
                )
                self._warned = True

        # Calculate sums
        cell_sums = x.sum(dim=1, keepdim=True)

        # Safe division: where cell_sums > 0, normalize; otherwise keep as 0
        # This is equivalent to: x_norm = x / cell_sums * target if cell_sums > 0 else 0
        x_normalized = torch.where(
            cell_sums > 0, x / cell_sums * self.target_sum, torch.zeros_like(x)
        )

        # Log transform
        return torch.log1p(x_normalized)


class ViewGenerator(nn.Module):
    """
    Manages creation of global and local views using distinct pipelines.
    All operations run on GPU for efficiency.
    """

    def __init__(self, cfg):
        super().__init__()
        cfg = cfg.with_strategy()

        self.n_global_views = cfg.n_global_views
        self.n_local_views = cfg.n_local_views
        self.use_local_views = cfg.use_local_views

        self.target_sum = getattr(cfg, "normalize_target_sum", DEFAULT_TARGET_SUM)

        self.skip_poisson = getattr(cfg, "skip_poisson_resampling", False)
        self.skip_normalize = getattr(cfg, "skip_normalize_log", False)

        self.global_transform = self._build_transform(
            mask_ratio=cfg.global_mask_ratio,
            noise_std=getattr(cfg, "noise_std", 0.0),
        )

        self.local_transform = self._build_transform(
            mask_ratio=cfg.local_mask_ratio,
            noise_std=getattr(cfg, "local_noise_std", 0.0),
        )

    def _build_transform(self, mask_ratio, noise_std):
        transforms = []

        if not self.skip_poisson:
            transforms.append(PoissonResampling())
        if not self.skip_normalize:
            transforms.append(NormalizeAndLogTransform(target_sum=self.target_sum))

        transforms += [
            RandomMask(mask_ratio=mask_ratio),
            GaussianNoise(std=noise_std),
        ]

        return Compose(transforms)

    def forward(self, x, batch_ids=None):
        """
        Args:
            x: Input tensor (B, Genes)
            batch_ids: (B,) long tensor of batch labels, or None
        Returns:
            all_views: (B, n_total, Genes)
            n_global: int
            n_total: int
        """
        views = []

        # Global views
        for _ in range(self.n_global_views):
            views.append(self.global_transform(x.clone(), batch_ids=batch_ids))

        # Local views
        if self.use_local_views:
            for _ in range(self.n_local_views):
                views.append(self.local_transform(x.clone(), batch_ids=batch_ids))

        # Stack: list of (B, G) -> (n_views, B, G) -> (B, n_views, G)
        all_views = torch.stack(views, dim=0).permute(1, 0, 2)
        n_total = len(views)

        return all_views, self.n_global_views, n_total


def build_val_view_gens(base_aug_cfg, device):
    """Build fixed weak/med/hard ViewGenerators for validation.
    No noise, no mixup — deterministic given a fixed seed.
    Reuses existing ViewGenerator; no new classes.
    """
    from dataclasses import replace

    def _make(global_mask, local_mask):
        val_cfg = replace(
            base_aug_cfg,
            n_global_views=1,
            n_local_views=1,
            use_local_views=True,
            global_mask_ratio=global_mask,
            local_mask_ratio=local_mask,
            noise_std=0.0,
            local_noise_std=0.0,
        )
        return ViewGenerator(val_cfg).to(device)

    return {
        "weak": _make(0.07, 0.15),
        "med":  _make(0.15, 0.30),
        "hard": _make(0.25, 0.50),
    }

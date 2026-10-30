"""
Visualization functions for LeCellModel embeddings.
"""

import numpy as np
import matplotlib.pyplot as plt
import scanpy as sc
import os
from config import SCJEPA_PROJ_KEY
from utils import compute_umap


def plot_umap(adata, save_path, epoch=None):
    """Save UMAP visualization. Assumes UMAP already computed."""
    PLOT_DPI = 300

    # Determine what to color by
    color_by = None
    for col_name in ["cell_type", "celltype", "louvain", "leiden"]:
        if col_name in adata.obs:
            color_by = col_name
            break
    if color_by is None:
        sc.tl.leiden(adata, key_added="leiden")
        color_by = "leiden"

    title = f"UMAP - Epoch {epoch}" if epoch is not None else "UMAP - Final"
    title += f" (colored by {color_by})"
    sc.pl.umap(
        adata,
        color=[color_by],
        show=False,
        frameon=False,
        title=title,
        legend_loc="on data",
        legend_fontsize=1.5,
    )
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()


def plot_isotropy_analysis(embeddings, save_dir):
    """
    Visualize how close embeddings are to isotropic Gaussian N(0, I).
    SIGReg encourages this property to prevent collapse.
    """
    from scipy import stats

    PLOT_DPI = 300

    # Standardize embeddings ifor analysis
    emb_centered = embeddings - embeddings.mean(axis=0)
    emb_std = emb_centered / (emb_centered.std(axis=0) + 1e-8)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Variance per dimension (should be ~1 for isotropic)
    variances = np.var(embeddings, axis=0)
    axes[0, 0].bar(range(len(variances)), variances, color="steelblue", alpha=0.7)
    axes[0, 0].axhline(y=1.0, color="red", linestyle="--", label="Ideal (σ²=1)")
    axes[0, 0].set_xlabel("Latent Dimension")
    axes[0, 0].set_ylabel("Variance")
    axes[0, 0].set_title("Variance per Dimension")
    axes[0, 0].legend()

    # 2. Correlation matrix (should be ~identity for isotropic)
    corr_matrix = np.corrcoef(embeddings.T)
    im = axes[0, 1].imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0, 1].set_title("Correlation Matrix (Ideal: Identity)")
    axes[0, 1].set_xlabel("Dimension")
    axes[0, 1].set_ylabel("Dimension")
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046)

    # 3. QQ plot - check if marginals are Gaussian
    # Use first principal dimension
    sample_dim = emb_std[:, 0]
    stats.probplot(sample_dim, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot (Dim 0 vs Normal)")

    # 4. Distribution of pairwise correlations (off-diagonal)
    off_diag = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
    axes[1, 1].hist(off_diag, bins=50, color="steelblue", alpha=0.7, edgecolor="black")
    axes[1, 1].axvline(x=0, color="red", linestyle="--", label="Ideal (ρ=0)")
    axes[1, 1].set_xlabel("Pairwise Correlation")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].set_title(f"Off-Diagonal Correlations (mean={off_diag.mean():.3f})")
    axes[1, 1].legend()

    plt.suptitle(
        "Isotropy Analysis: How Close to N(0, I)?", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()

    save_path = os.path.join(save_dir, "isotropy_analysis.png")
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()

    # Print summary statistics
    print("\n--- Isotropy Analysis ---")
    print(f"Mean variance across dims: {variances.mean():.4f} (ideal: 1.0)")
    print(f"Std of variances: {variances.std():.4f} (ideal: 0.0)")
    print(f"Mean off-diagonal correlation: {off_diag.mean():.4f} (ideal: 0.0)")
    print(f"Max |off-diagonal correlation|: {np.abs(off_diag).max():.4f}")

    return save_path


def plot_batch_integration(adata, save_dir):
    """
    Save batch integration UMAPs. Assumes UMAP already computed.
    Creates two figures: cell types and batch.
    """
    PLOT_DPI = 150

    # --- Figure 1: Cell Types ---
    sc.pl.umap(
        adata,
        color="cell_type",
        show=False,
        frameon=False,
        title="scJEPA Embeddings - Cell Types",
        legend_loc="right margin",
        legend_fontsize=1.5,
    )
    plt.tight_layout()
    path1 = os.path.join(save_dir, "umap_cell_types.png")
    plt.savefig(path1, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    # --- Figure 2: Batch ---
    sc.pl.umap(
        adata,
        color="batch",
        show=False,
        frameon=False,
        title="scJEPA Embeddings - Batch",
        legend_loc="right margin",
        legend_fontsize=1.5,
    )
    plt.tight_layout()
    path2 = os.path.join(save_dir, "umap_batch.png")
    plt.savefig(path2, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    # --- Figure 3: Donor/Cell Source (if available) ---
    if "donor" in adata.obs.columns and "cell_source" in adata.obs.columns:
        fig3, axes = plt.subplots(1, 2, figsize=(14, 6))
        sc.pl.umap(
            adata,
            color="donor",
            ax=axes[0],
            show=False,
            frameon=False,
            title="Donor",
        )
        sc.pl.umap(
            adata,
            color="cell_source",
            ax=axes[1],
            show=False,
            frameon=False,
            title="Cell Source",
        )
        plt.tight_layout()
        path3 = os.path.join(save_dir, "umap_donor_source.png")
        plt.savefig(path3, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
        plt.close()


def plot_umap_with_jepa(adata, score_key="jepa_score", save_path=None, cmap="viridis"):
    """Plot UMAP colored by JEPA score for quick inspection."""
    if "X_umap" not in adata.obsm:
        compute_umap(
            adata,
            use_rep=SCJEPA_PROJ_KEY if SCJEPA_PROJ_KEY in adata.obsm else None,
        )

    save_path = save_path or "umap_jepa_score.png"
    plt.figure(figsize=(10, 8))
    sc.pl.umap(
        adata,
        color=score_key,
        cmap=cmap,
        show=False,
        frameon=False,
        title="UMAP colored by JEPA score",
    )
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    return save_path



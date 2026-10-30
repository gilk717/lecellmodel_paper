"""
Compute JEPA scores for all cells in a saved adata + model checkpoint.

Usage:
    python scripts/compute_jepa_scores.py \
        --adata figures/lung/masked_best/adata_with_embeddings_clean.h5ad \
        --model figures/lung/masked_best/scjepa_model_clean.pt \
        [--batch-size 64] [--device cuda]

Saves jepa_score and effective_rank into adata.obs and overwrites the file.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import argparse
import torch
import numpy as np
import scanpy as sc
from scipy import sparse

from config import ExperimentConfig
from model import ScJEPA
from utils import compute_jepa_score_vectorized, torch_norm_log1p, DEFAULT_TARGET_SUM


def infer_config_from_state_dict(sd, n_genes):
    """Infer ExperimentConfig from state_dict weight shapes."""
    cfg = ExperimentConfig()
    cfg.data.input_dim = n_genes

    # encoder: Linear(n_genes -> hidden) ... Linear(hidden -> emb_dim)
    hidden_dim = sd["encoder.net.0.weight"].shape[0]
    emb_dim = sd["encoder.net.4.weight"].shape[0]
    cfg.model.mlp.hidden_dim = hidden_dim
    cfg.model.embedding_dim = emb_dim

    # projector: Linear(emb_dim -> proj_hidden) ... Linear(proj_hidden -> latent_dim)
    latent_dim = sd["projector.net.4.weight"].shape[0]
    cfg.model.latent_dim = latent_dim

    return cfg


def main():
    parser = argparse.ArgumentParser(description="Compute JEPA scores")
    parser.add_argument("--adata", required=True, help="Path to adata h5ad file")
    parser.add_argument("--model", required=True, help="Path to model .pt file")
    parser.add_argument("--batch-size", type=int, default=1024, help="Batch size for Jacobian computation")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--scores-out", default=None,
                        help="Write obs_name,jepa_score to this CSV INSTEAD of rewriting "
                             "the h5ad. Use when scoring a large shared adata with many "
                             "models (held-out splits) so the h5ad is not duplicated.")
    args = parser.parse_args()

    # Load adata
    print(f"Loading adata from {args.adata}...")
    adata = sc.read_h5ad(args.adata)
    print(f"  Shape: {adata.shape}")

    # Load model
    print(f"Loading model from {args.model}...")
    sd = torch.load(args.model, map_location=args.device)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]

    cfg = infer_config_from_state_dict(sd, adata.shape[1])
    print(f"  Inferred: input={cfg.data.input_dim}, emb={cfg.model.embedding_dim}, "
          f"latent={cfg.model.latent_dim}, hidden={cfg.model.mlp.hidden_dim}")

    model = ScJEPA(cfg).to(args.device)
    model.load_state_dict(sd)
    model.eval()

    # Prepare normalized input (model expects log1p normalized)
    print("Preparing normalized data...")
    if "counts" in adata.layers:
        X = adata.layers["counts"]
    else:
        X = adata.X
    if sparse.issparse(X):
        X = np.array(X.todense(), dtype=np.float32)
    else:
        X = np.array(X, dtype=np.float32)

    X_tensor = torch.from_numpy(X).to(args.device)

    # Check if data needs normalization (raw counts vs already normalized)
    x_max = X_tensor.max().item()
    if x_max > 50:
        print(f"  X.max={x_max:.0f} — normalizing (log1p)...")
        X_tensor = torch_norm_log1p(X_tensor, DEFAULT_TARGET_SUM)
    else:
        print(f"  X.max={x_max:.2f} — data appears already normalized")

    # Compute JEPA scores in batches
    print(f"Computing JEPA scores (batch_size={args.batch_size})...")
    all_scores = []
    n = X_tensor.shape[0]
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        batch = X_tensor[start:end].requires_grad_(True)
        with torch.enable_grad():
            scores = compute_jepa_score_vectorized(model, batch)
        all_scores.append(scores.detach().cpu())
        model.zero_grad(set_to_none=True)
        if (start // args.batch_size) % 100 == 0:
            print(f"  {end}/{n} cells...")

    all_scores = torch.cat(all_scores, dim=0).numpy()
    print(f"  Scores computed: min={all_scores.min():.2f}, max={all_scores.max():.2f}, "
          f"mean={all_scores.mean():.2f}")

    # Save back
    adata.obs["jepa_score"] = all_scores
    if args.scores_out:
        import pandas as _pd
        _os = __import__("os")
        _os.makedirs(_os.path.dirname(args.scores_out) or ".", exist_ok=True)
        _pd.DataFrame({"obs_name": adata.obs_names.astype(str),
                       "jepa_score": all_scores}).to_csv(args.scores_out, index=False)
        print(f"Wrote scores to {args.scores_out} (h5ad left untouched).")
    else:
        print(f"Saving to {args.adata}...")
        adata.write_h5ad(args.adata)
    print("Done.")

    # ── Analysis ──────────────────────────────────────────────────────────────
    import pandas as pd
    import matplotlib.pyplot as plt

    ct_key = "cell_type"
    if ct_key not in adata.obs.columns:
        print("No cell_type column found, skipping analysis.")
        return

    # Average JEPA score by cell type
    ct_stats = adata.obs.groupby(ct_key)["jepa_score"].mean().sort_values()
    print("\nMean JEPA score by cell type:")
    for ct, val in ct_stats.items():
        print(f"  {ct:40s}: {val:.2f}")

    # Cell type frequency (log10)
    ct_counts = adata.obs[ct_key].value_counts()
    ct_freq = ct_counts / ct_counts.sum()

    # Align
    common = ct_stats.index.intersection(ct_freq.index)
    scores = ct_stats.loc[common].values
    log_freq = np.log10(ct_freq.loc[common].values)

    # Spearman correlation + p-value
    from scipy.stats import spearmanr, linregress
    rho, pval = spearmanr(log_freq, scores)
    print(f"\nSpearman ρ (log10 frequency vs mean JEPA score): {rho:.3f} (p={pval:.2e})")

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: bar chart of mean JEPA score per cell type
    ax = axes[0]
    ax.barh(ct_stats.index, ct_stats.values, color="steelblue")
    ax.set_xlabel("Mean JEPA score")
    ax.set_title("Mean JEPA Score by Cell Type")
    ax.axvline(ct_stats.mean(), color="red", linestyle="--", alpha=0.7, label="overall mean")
    ax.legend()

    # Right: scatter log10 frequency vs mean score with regression line
    ax = axes[1]
    ax.scatter(log_freq, scores, s=60, color="orange", edgecolors="k", linewidths=0.5)
    for ct, x, y in zip(common, log_freq, scores):
        ax.annotate(ct[:20], (x, y), fontsize=7, ha="left", va="bottom")
    slope, intercept, _, _, _ = linregress(log_freq, scores)
    x_line = np.linspace(log_freq.min(), log_freq.max(), 100)
    ax.plot(x_line, slope * x_line + intercept, color="red", linewidth=1.5)
    ax.set_xlabel("log₁₀(Cell Type Frequency)")
    ax.set_ylabel("Mean JEPA score")
    ax.set_title(f"JEPA Score vs Cell Type Rarity\nρ = {rho:.3f} (p={pval:.2e})")

    plt.tight_layout()
    out_fig = os.path.splitext(args.adata)[0] + "_jepa_celltype.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {out_fig}")


if __name__ == "__main__":
    main()

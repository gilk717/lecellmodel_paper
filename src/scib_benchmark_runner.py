"""
scIB benchmark runner for scJEPA / LeCellModel integrations.

Public entry points:
  * ``run_standalone_scib``   — full scib-metrics benchmark on one embedding.
  * ``run_trajectory_analysis`` — Nature-Methods-style trajectory conservation
                                  on a chosen lineage.
  * ``plot_scib_results``     — grouped bar plot across methods.

CLI (``python scib_benchmark_runner.py --dataset <name>``) benchmarks every
embedding present in ``<figures>/<dataset>/adata_with_baselines_final.h5ad``.
"""

# ── JAX / XLA environment (must be set before jax import) ─────────────────────
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".20"
os.environ["JAX_TRACEBACK_FILTERING"] = "off"

import time
import numpy as np
import pandas as pd
import scipy.sparse
import scanpy as sc
import jax

from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection
from scib_metrics.nearest_neighbors import NeighborsResults

print(f"JAX Device detected: {jax.devices()[0]}")


# ══════════════════════════════════════════════════════════════════════════════
# Neighbor helpers
# ══════════════════════════════════════════════════════════════════════════════
def faiss_brute_force_nn(X: np.ndarray, k: int) -> NeighborsResults:
    """GPU brute-force nearest-neighbor search via faiss."""
    import faiss
    X = np.ascontiguousarray(X, dtype=np.float32)
    res = faiss.StandardGpuResources()
    index = faiss.IndexFlatL2(X.shape[1])
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
    gpu_index.add(X)
    distances, indices = gpu_index.search(X, k)
    del index, gpu_index
    return NeighborsResults(indices=indices, distances=np.sqrt(distances))


# ══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════════
def _stratified_subsample(
    obs: pd.DataFrame,
    batch_key: str,
    label_key: str,
    n: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Subsample n cells stratified by (batch × cell_type) to preserve composition."""
    total = len(obs)
    all_idx = []
    for _, group_df in obs.groupby([batch_key, label_key], observed=True):
        n_group = max(1, int(round(len(group_df) / total * n)))
        n_group = min(n_group, len(group_df))
        pos_idx = np.where(obs.index.isin(group_df.index))[0]
        chosen = rng.choice(pos_idx, n_group, replace=False)
        all_idx.extend(chosen)
    all_idx = np.unique(all_idx)
    if len(all_idx) > n:
        all_idx = rng.choice(all_idx, n, replace=False)
    return np.sort(all_idx)


def _chunked_pca_transform(X, pca, chunk_size: int = 10_000) -> np.ndarray:
    """Transform X through a fitted PCA in chunks to limit memory use."""
    n = X.shape[0]
    out = np.empty((n, pca.n_components), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = X[start:end]
        if scipy.sparse.issparse(chunk):
            chunk = chunk.toarray()
        out[start:end] = pca.transform(chunk).astype(np.float32)
    return out


def run_standalone_scib(
    file_path: str = None,
    adata: sc.AnnData = None,
    embedding_key: str = "X_scjepa_proj",
    batch_key: str = "batch",
    label_key: str = "cell_type",
    pca_key: str = "X_pca",
    skip_bras: bool = False,
    skip_pcr: bool = False,
) -> pd.DataFrame:
    """Run the scib-metrics benchmark on a single integrated embedding.

    Parameters
    ----------
    file_path
        Path to an h5ad file (alternative to ``adata``).
    adata
        Pre-loaded AnnData with the embedding in ``.obsm[embedding_key]``.
    embedding_key
        Key in ``adata.obsm`` for the integrated embedding.
    batch_key, label_key
        Columns in ``adata.obs`` for batch and cell-type labels.
    pca_key
        Key for the unintegrated reference embedding. If absent, PCA is
        computed on ``adata.X`` and stored in-place.
    """
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # avoid JAX/FAISS conflict

    if file_path is not None:
        print(f"Loading AnnData from {file_path}...")
        adata = sc.read_h5ad(file_path)

    if embedding_key not in adata.obsm:
        raise ValueError(f"Embedding {embedding_key} not found in .obsm")

    if pca_key not in adata.obsm:
        print(f"  {pca_key} not found — computing PCA on .X...")
        sc.tl.pca(adata)

    print(f"Distinct batches:     {adata.obs[batch_key].unique().tolist()}")
    print(f"Distinct cell types:  {adata.obs[label_key].unique().tolist()}")
    print(f"Total number of cells: {adata.n_obs}")

    biocons = BioConservation(
        isolated_labels=True,
        nmi_ari_cluster_labels_leiden=True,
        nmi_ari_cluster_labels_kmeans=False,
    )
    # silhouette_batch (reported as BRAS) is the one metric that will not compile
    # on cuda for wide embeddings: it calls silhouette_samples once per cell-type
    # group, and XLA rejects those per-group shapes with "INTERNAL: an
    # unsupported value or parameter", at 584,944 cells and at 50,000 alike,
    # while silhouette_label over the same array succeeds. Dropping it lets the
    # remaining nine metrics run on GPU in minutes rather than hours on CPU.
    # pcr_comparison is the second metric that cannot run on cuda here. It calls
    # a full SVD via cusolverDnXgesvd on the 50-component PCA reference, and
    # cuSolver's gesvd fails on tall matrices irrespective of their size -- a
    # 50,000 x 50 input is enough. Both it and bras compute fine on CPU, so the
    # GPU path drops them and they are recovered separately.
    batch_metrics = BatchCorrection(
        pcr_comparison=not skip_pcr,
        bras=not skip_bras,
    )

    start = time.time()
    bm = Benchmarker(
        adata,
        batch_key=batch_key,
        label_key=label_key,
        embedding_obsm_keys=[embedding_key],
        pre_integrated_embedding_obsm_key=pca_key if pca_key in adata.obsm else None,
        bio_conservation_metrics=biocons,
        batch_correction_metrics=batch_metrics,
        n_jobs=-1,
    )
    bm.prepare()
    bm.benchmark()
    elapsed = time.time() - start
    print(f"Time: {int(elapsed / 60)} min {int(elapsed % 60)} sec")

    results = bm.get_results()
    # Keyed filename: a multi-embedding run would otherwise leave only the last.
    results.to_csv(f"scib_benchmark_results.{embedding_key}.csv", index=False)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Trajectory conservation (Nature-Methods-aligned protocol)
# ══════════════════════════════════════════════════════════════════════════════
def plot_scib_results(
    all_results: dict,
    save_path: str = None,
    title: str = "scIB Benchmark Comparison",
    json_path: str = None,
):
    """Plot scIB results as grouped bar charts (individual metrics, bio/batch, total).

    Parameters
    ----------
    all_results
        Mapping method_name → DataFrame returned by ``run_standalone_scib``.
    save_path
        If given, saves PNG at this path.
    json_path
        If given, saves the summary JSON at this path. If omitted and
        ``save_path`` is set, JSON is written next to the PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Collect per-method summary rows
    rows = []
    for method_name, df in all_results.items():
        if isinstance(df, pd.DataFrame):
            record = df.iloc[0].to_dict() if len(df) > 0 else {}
        elif isinstance(df, dict):
            record = df
        else:
            continue
        record["method"] = method_name
        rows.append(record)

    summary = pd.DataFrame(rows).set_index("method")

    bio_cols   = [c for c in summary.columns if c.startswith("Bio")]
    batch_cols = [c for c in summary.columns if c.startswith("Batch")]
    agg_cols   = [c for c in summary.columns if c.startswith("Total")]
    metric_cols = [c for c in summary.columns if c not in bio_cols + batch_cols + agg_cols]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    methods = summary.index.tolist()
    method_colors = dict(zip(methods, plt.cm.Set2(np.linspace(0, 1, len(methods)))))

    def _add_bar_labels(ax, bars, vals, fontsize=6):
        for bar, val in zip(bars, vals):
            if val is not None and not np.isnan(float(val)):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.2f}",
                    ha="center", va="bottom",
                    fontsize=fontsize, rotation=90, clip_on=True,
                )

    def _grouped_bars(ax, cols, fontsize_labels, title):
        if not cols:
            ax.set_visible(False)
            return
        x = np.arange(len(cols))
        width = 0.8 / len(methods)
        for i, method in enumerate(methods):
            vals = [summary.loc[method, c] for c in cols]
            bars = ax.bar(x + i * width, vals, width, label=method,
                          color=method_colors[method])
            _add_bar_labels(ax, bars, vals, fontsize=fontsize_labels)
        ax.set_xticks(x + width * (len(methods) - 1) / 2)
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=fontsize_labels + 1)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=7, loc="upper right")

    # Panel 1 — individual metrics
    _grouped_bars(axes[0], metric_cols, 6, "Individual Metrics")
    # Panel 2 — bio + batch summary
    _grouped_bars(axes[1], bio_cols + batch_cols, 7, "Bio Conservation & Batch Correction")

    # Panel 3 — total
    if agg_cols:
        x = np.arange(len(methods))
        total_vals = [summary.loc[m, agg_cols[0]] for m in methods]
        bars = axes[2].bar(x, total_vals, color=[method_colors[m] for m in methods])
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(methods, rotation=45, ha="right", fontsize=9)
        axes[2].set_ylabel("Score")
        axes[2].set_title("Total Score")
        axes[2].set_ylim(0, 1.15)
        for bar, val in zip(bars, total_vals):
            axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    else:
        axes[2].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")

    if json_path is None and save_path is not None:
        json_path = os.path.splitext(save_path)[0] + ".json"

    if json_path:
        import json
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        json_data = {
            method: {k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                     for k, v in summary.loc[method].to_dict().items()}
            for method in methods
        }
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)
        print(f"Saved results to {json_path}")

    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════
_project_root = os.environ.get("PROJECT_ROOT")
if _project_root is None:
    raise RuntimeError("Set PROJECT_ROOT env var. See README.md.")
ROOT = os.path.join(_project_root, "figures")
SCIB_RESULTS_DIR = f"{ROOT}/scib_benchmark_results"  # shared folder for all dataset JSONs

DATASET_CONFIGS = {
    "lung": {
        "file_path": f"{ROOT}/lung/adata_with_embeddings_clean.h5ad",
        "title": "scIB Benchmark — Lung (HLCA Core)",
    },
    "heart_global": {
        "file_path": f"{ROOT}/heart_global/adata_with_embeddings_clean.h5ad",
        "title": "scIB Benchmark — Heart Global Atlas",
    },
    "pancreas": {
        "file_path": f"{ROOT}/pancreas/adata_with_embeddings_clean.h5ad",
        "title": "scIB Benchmark — Pancreas",
    },
}

# Default embedding keys to benchmark (only those actually present in the file are used)
DEFAULT_EMBEDDINGS = [
    ("LeCellModel (proj)", "X_scjepa_proj"),
    ("scVI",         "X_scvi"),
    ("Harmony",      "X_harmony"),
    ("Scanorama",    "X_scanorama"),
    ("PCA",          "X_pca"),
]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="pancreas", help="Dataset name")
    parser.add_argument("--file", type=str, default=None, help="Override file path")
    parser.add_argument("--embedding-keys", type=str, default=None,
                        help="Comma-separated obsm keys; default = all known keys present")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--batch-key",  type=str, default="batch")
    parser.add_argument("--label-key",  type=str, default="cell_type")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for benchmarking")
    parser.add_argument("--no-paper-figure", action="store_true",
                        help="Skip the shared figures/scib_benchmark_results/<dataset>.png. "
                             "Use for side runs that benchmark a subset of embeddings, "
                             "which would otherwise overwrite the full comparison.")
    parser.add_argument("--skip-bras", action="store_true",
                        help="Drop the BRAS (silhouette_batch) metric. It is the only "
                             "metric that fails to compile on cuda for wide embeddings, "
                             "so skipping it lets the other nine run on GPU in minutes "
                             "instead of hours on CPU. Aggregates then cover 4 batch "
                             "metrics rather than 5 and are NOT comparable to a full "
                             "run's aggregates -- recompute those from per-metric values.")
    parser.add_argument("--skip-pcr", action="store_true",
                        help="Drop PCR comparison. Like --skip-bras this exists for the "
                             "GPU path: it fails in cusolverDnXgesvd on any tall matrix. "
                             "Recover it by rerunning without this flag on CPU "
                             "(JAX_PLATFORMS=cpu).")
    parser.add_argument("--subsample-idx", type=str, default=None,
                        help="Path to a .npy of positional cell indices to benchmark. "
                             "Required for embeddings wider than ~512 dims on the full "
                             "HLCA Core: scib-metrics' silhouette allocates "
                             "chunk*n_cells*n_dims floats, which is 767 GB at 584,944 "
                             "cells x 1280 dims. Share one index file across every "
                             "method so the scores stay comparable.")
    args = parser.parse_args()

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.dataset not in DATASET_CONFIGS:
        raise SystemExit(f"Unknown dataset '{args.dataset}'. Choices: {list(DATASET_CONFIGS)}")

    dcfg = DATASET_CONFIGS[args.dataset]
    file_path = args.file or dcfg["file_path"]
    out_dir   = args.out_dir or os.path.dirname(file_path)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading {file_path}...")
    adata = sc.read_h5ad(file_path)

    # Subsample before benchmarking. scib-metrics' silhouette family materializes
    # a (chunk, n_cells, n_dims) intermediate, which at the full HLCA Core
    # (584,944 cells) and a 1280-d embedding is 256*584944*1280*4 B = 767 GB and
    # cannot run at any memory setting. Narrower embeddings (e.g. the 128-d
    # LeCellModel projection) complete on the full atlas, so the limit is
    # embedding width, not cell count.
    #
    # The indices come from a FILE rather than being regenerated per run: every
    # method must be scored on identical cells for the numbers to be comparable,
    # and silhouette-family metrics are sensitive to n. Recomputing a "same seed"
    # subsample independently in each job would silently diverge if category
    # ordering differed between files.
    if args.subsample_idx:
        idx = np.load(args.subsample_idx)
        if idx.max() >= adata.n_obs:
            raise SystemExit(
                f"{args.subsample_idx}: index {idx.max()} out of range for "
                f"{adata.n_obs:,} cells -- indices were built for a different file"
            )
        adata = adata[idx].copy()
        print(f"Subsampled to {adata.n_obs:,} cells using {args.subsample_idx}")

    # Select embeddings to benchmark
    if args.embedding_keys:
        embed_pairs = [(k, k) for k in args.embedding_keys.split(",")]
    else:
        embed_pairs = [(name, key) for name, key in DEFAULT_EMBEDDINGS if key in adata.obsm]

    if not embed_pairs:
        raise SystemExit(f"No embeddings to benchmark. .obsm keys: {list(adata.obsm.keys())}")
    print(f"Benchmarking {len(embed_pairs)} embeddings: {[n for n, _ in embed_pairs]}")

    all_res = {}
    for name, key in embed_pairs:
        print(f"\n{'='*60}\n  {name} ({key})\n{'='*60}")
        res = run_standalone_scib(
            adata=adata.copy(),
            embedding_key=key,
            batch_key=args.batch_key,
            label_key=args.label_key,
            skip_bras=args.skip_bras,
            skip_pcr=args.skip_pcr,
        )
        print(f"\nFinal scIB benchmark results:\n{res}")
        all_res[name] = res

    print(f"\nscIB benchmark summary ({args.dataset}):")
    for name, res in all_res.items():
        print(f"  {name:18s}: {res.to_dict()}")

    # Default JSON next to the per-run comparison plot, so each --out-dir is self-contained.
    json_path = os.path.join(out_dir, f"scib_{args.dataset}.json")
    plot_scib_results(
        all_res,
        save_path=os.path.join(out_dir, "scib_benchmark_comparison.png"),
        json_path=json_path,
        title=dcfg["title"],
    )

    # Paper-ready bar figure (Bio / Batch / Total). This lands in the shared
    # results folder, not --out-dir, so a partial run would clobber the full
    # comparison for this dataset.
    if args.no_paper_figure:
        print(f"Skipping shared paper figure {SCIB_RESULTS_DIR}/{args.dataset}.png")
    else:
        from paper_plots import plot_scib_bars
        plot_scib_bars(
            results=json_path,
            out_path=os.path.join(SCIB_RESULTS_DIR, f"{args.dataset}.png"),
            highlight="LeCellModel (proj)",
        )

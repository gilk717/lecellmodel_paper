"""
Benchmark module using official SCIB (Single-Cell Integration Benchmarking) package.
Corrected for score normalization.
"""

from scib_metrics.benchmark import Benchmarker, BioConservation
import os
import gc
import torch


def run_scib_benchmark(
    adata,
    embedding_key,
    label_key="cell_type",
    batch_key="batch",
    n_jobs=-1,  # Modernized: Use all cores for CPU-based metric fallback
    use_leiden_for_clustering=True,  # Use Leiden for clustering-based metrics
):
    # 1. Suppress the noisy JAX/NVLink warnings you're seeing
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    if isinstance(embedding_key, str):
        embedding_key = [embedding_key]

    # 2. Memory Hygiene: Clear PyTorch cache so JAX has room to work
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print(f"Benchmarking embeddings: {embedding_key}...")

    # 3. Initialize Benchmarker
    # Note: scib-metrics automatically uses GPU for metrics like Silhouette and neighbors
    bc = BioConservation(nmi_ari_cluster_labels_leiden=True, nmi_ari_cluster_labels_kmeans=False)
    bm = Benchmarker(
        adata,
        batch_key=batch_key,
        label_key=label_key,
        embedding_obsm_keys=embedding_key,
        n_jobs=n_jobs,
        bio_conservation_metrics=bc if use_leiden_for_clustering else BioConservation(),
    )

    # 4. Run Benchmark
    bm.benchmark()

    # 5. Extract results
    results_df = bm.get_results(min_max_scale=False)

    print("\n" + "=" * 60)
    print("SCIB BENCHMARK RESULTS")
    print("=" * 60)
    from rich import print as rprint

    rprint(results_df.round(3))

    # 6. Final Cleanup: Give memory back to PyTorch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results_df, bm


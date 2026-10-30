"""
Produce the two IPF-cohort subsets used by LeCellModel from the full HLCA atlas.

Usage:
    python scripts/subset_hlca.py \
        --src  /path/to/FullHLCA.h5ad \
        --out-mono  /path/to/FullHLCA_monocyte_normal_ipf.h5ad \
        --out-lymph /path/to/FullHLCA_lymphoid_normal_ipf.h5ad

The full atlas file (FullHLCA.h5ad, ~2.3M cells) is opened in backed mode so
only obs metadata is read upfront.  Each subset is then sliced and written
independently, keeping peak memory well below the full-file size.

Filtering logic (reproduces the exact files used in the paper):
    1. Keep cells whose ann_finest_level is in the target set and whose
       disease is "normal" or "pulmonary fibrosis".
    2. Drop datasets that contribute fewer than MIN_CELLS_MYELOID (5 000)
       cells to the myeloid subset, or fewer than MIN_CELLS_LYMPHOID (1 000)
       cells to the lymphoid subset.  This removes small/low-coverage batches
       that would harm batch-correction training.
    3. Additionally exclude Kaminski_2020 from the myeloid subset (retained
       in the lymphoid file; the data loader removes it at training time via
       `dataset != 'Kaminski_2020'`).

Expected outputs:
    monocyte subset  : 257,893 cells × 55,329 genes  (13 datasets)
    lymphoid subset  : 159,652 cells × 55,329 genes  (21 datasets,
                       Kaminski_2020 excluded)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import scanpy as sc


IPF_DISEASES = {"normal", "pulmonary fibrosis"}

MIN_CELLS_MYELOID  = 5_000   # per-dataset minimum for the myeloid subset
MIN_CELLS_LYMPHOID = 1_000   # per-dataset minimum for the lymphoid subset

# Excluded from both subsets: low-quality batch
EXCLUDE_DATASET = "Kaminski_2020"

# Exact ann_finest_level values in the paper's monocyte–macrophage cohort
MYELOID_CELL_TYPES = {
    "Alveolar macrophages",
    "Monocyte-derived Mph",
    "Classical monocytes",
    "Non-classical monocytes",
    "DC2",
    "Alveolar Mph CCL3+",
    "Interstitial Mph perivascular",
    "Alveolar Mph proliferating",
    "Alveolar Mph MT-positive",
    "Plasmacytoid DCs",
    "Migratory DCs",
    "DC1",
}

# Exact ann_finest_level values in the paper's lymphoid cohort
LYMPHOID_CELL_TYPES = {
    "CD8 T cells",
    "CD4 T cells",
    "NK cells",
    "B cells",
    "Plasma cells",
    "T cells proliferating",
}


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def write_subset(
    src: Path,
    out: Path,
    cell_types: set[str],
    disease_filter: set[str],
    min_cells_per_dataset: int,
    exclude_dataset: str | None = None,
    label: str = "",
) -> None:
    print(f"\n{'='*60}")
    print(f"  Subset: {label or out.name}")
    print(f"{'='*60}")

    # ── 1. open backed to read obs metadata only ──────────────────────────────
    t0 = time.time()
    print("  Opening source in backed mode…", end=" ", flush=True)
    adata_b = sc.read_h5ad(src, backed="r")
    print(f"obs loaded ({adata_b.n_obs:,} cells, {time.time()-t0:.1f}s)")

    # ── 2. build boolean mask ─────────────────────────────────────────────────
    obs = adata_b.obs
    for col in ("ann_finest_level", "disease", "dataset"):
        if col not in obs.columns:
            print(f"  ERROR: '{col}' column not found.")
            sys.exit(1)

    mask = obs["ann_finest_level"].isin(cell_types) & obs["disease"].isin(disease_filter)
    print(f"  cell-type + disease: {mask.sum():,} cells")

    if exclude_dataset is not None:
        before = mask.sum()
        mask &= obs["dataset"] != exclude_dataset
        print(f"  Excluded {exclude_dataset}: -{before - mask.sum():,} cells → {mask.sum():,}")

    # drop datasets below the per-dataset minimum
    ds_counts = obs[mask].groupby("dataset").size()
    keep_ds = set(ds_counts[ds_counts >= min_cells_per_dataset].index)
    dropped_ds = set(ds_counts[ds_counts < min_cells_per_dataset].index)
    if dropped_ds:
        dropped_cells = ds_counts[ds_counts < min_cells_per_dataset].sum()
        print(f"  Dropped {len(dropped_ds)} small dataset(s) (<{min_cells_per_dataset} cells): "
              f"-{dropped_cells:,} cells")
        for ds in sorted(dropped_ds):
            print(f"    {ds}: {ds_counts[ds]:,}")
    mask &= obs["dataset"].isin(keep_ds)
    print(f"  Final: {mask.sum():,} cells from {len(keep_ds)} datasets")

    cell_ids = obs.index[mask]
    adata_b.file.close()

    # ── 3. reopen and slice ───────────────────────────────────────────────────
    print(f"  Slicing {len(cell_ids):,} cells from source…", end=" ", flush=True)
    t1 = time.time()
    adata_full = sc.read_h5ad(src, backed="r")
    subset = adata_full[cell_ids].to_memory()
    adata_full.file.close()
    print(f"done ({time.time()-t1:.1f}s)")
    print(f"  Shape: {subset.shape}")

    # ── 4. write ──────────────────────────────────────────────────────────────
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Writing to {out}…", end=" ", flush=True)
    t2 = time.time()
    subset.write_h5ad(out)
    elapsed = time.time() - t2
    size = out.stat().st_size
    print(f"done ({elapsed:.1f}s, {_fmt_size(size)})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subset FullHLCA into myeloid and lymphoid IPF cohorts"
    )
    parser.add_argument("--src",       required=True, type=Path, help="Path to FullHLCA.h5ad")
    parser.add_argument("--out-mono",  required=True, type=Path, help="Output: monocyte subset")
    parser.add_argument("--out-lymph", required=True, type=Path, help="Output: lymphoid subset")
    args = parser.parse_args()

    if not args.src.exists():
        print(f"ERROR: source file not found: {args.src}")
        sys.exit(1)

    print(f"Source : {args.src}  ({_fmt_size(args.src.stat().st_size)})")
    total_t = time.time()

    write_subset(
        src=args.src,
        out=args.out_mono,
        cell_types=MYELOID_CELL_TYPES,
        disease_filter=IPF_DISEASES,
        min_cells_per_dataset=MIN_CELLS_MYELOID,
        exclude_dataset=EXCLUDE_DATASET,
        label="monocyte–macrophage (myeloid, normal+IPF)",
    )

    write_subset(
        src=args.src,
        out=args.out_lymph,
        cell_types=LYMPHOID_CELL_TYPES,
        disease_filter=IPF_DISEASES,
        min_cells_per_dataset=MIN_CELLS_LYMPHOID,
        exclude_dataset=EXCLUDE_DATASET,
        label="lymphoid (normal+IPF)",
    )

    print(f"\nAll done in {time.time()-total_t:.1f}s")


if __name__ == "__main__":
    main()

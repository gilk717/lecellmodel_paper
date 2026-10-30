#!/usr/bin/env python
"""Where do FOXP3+/CD177+ CD4 T cells sit in the JEPA score distribution?

CD177+ Tregs are the rare activated/suppressive subset the lymphoid figure is
supposed to surface. This asks, restricted to CD4 T cells, what percentile of
the within-CD4 jepa_score distribution the FOXP3 > 2 & CD177 > 2 cells land at
-- if the score is picking up the program, those cells should concentrate in
the rare tail rather than sit uniformly.

Sign convention follows the rest of the repo (see stim_gene_attribution.py):
raw JEPA score = sum log sigma_i, and LOW = more anomalous/rare. Percentiles
here are therefore reported as rarity percentiles: 0 = lowest score = rarest,
so "frac_in_bottom10pct" is the fraction of double-positives inside the rarest
decile of CD4 cells (10% by chance).

Compares two runs of the same 159,652-cell lymphoid HLCA object (identical
cells and var order, different scJEPA fits), e.g. a VICReg run (A) against the
SIGReg reference run (B). Each is the ``adata_with_embeddings_clean.h5ad`` of a
run scored with compute_jepa_scores.py.

Usage:
    python scripts/treg_cd177_jepa_percentile.py \
        --adata-a <vicreg run>/adata_with_embeddings_clean.h5ad \
        --adata-b <sigreg run>/adata_with_embeddings_clean.h5ad

Gene thresholds are applied to X, which is log1p-normalized in both files
(uns/log1p present). Genes are located by Ensembl ID -- file B has no
var/feature_name, so the symbol->ID mapping is taken from file A and asserted
to line up with B's var index. Read-only: no input file is modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


MARKERS = ("FOXP3", "CD177")
CD4_LABEL = "CD4 T cells"
CELLTYPE_KEY = "ann_finest_level"
SCORE_KEY = "jepa_score"


def read_adata(path: Path) -> ad.AnnData:
    """Read an h5ad, tolerating the null-typed uns/log1p/base written by newer anndata."""
    try:
        return ad.read_h5ad(path)
    except Exception:
        import h5py
        from anndata._io.specs import read_elem

        with h5py.File(path, "r") as f:
            return ad.AnnData(
                X=read_elem(f["X"]),
                obs=read_elem(f["obs"]),
                var=read_elem(f["var"]),
            )


def resolve_marker_ids(var_a: pd.DataFrame) -> dict[str, str]:
    """Map marker symbols to Ensembl IDs using file A's feature_name column."""
    names = var_a["feature_name"].astype(str).to_numpy()
    ids = var_a.index.to_numpy()
    out = {}
    for sym in MARKERS:
        hit = np.flatnonzero(names == sym)
        if hit.size != 1:
            raise SystemExit(f"{sym}: expected 1 var entry, found {hit.size}")
        out[sym] = ids[hit[0]]
    return out


def column(adata: ad.AnnData, gene_id: str) -> np.ndarray:
    j = adata.var_names.get_loc(gene_id)
    col = adata.X[:, j]
    return np.asarray(col.todense()).ravel() if sp.issparse(col) else np.asarray(col).ravel()


def analyze(adata: ad.AnnData, marker_ids: dict[str, str], thresh: float, label: str) -> dict:
    cd4 = (adata.obs[CELLTYPE_KEY].astype(str) == CD4_LABEL).to_numpy()
    sub = adata[cd4]

    expr = {sym: column(sub, gid) for sym, gid in marker_ids.items()}
    hit = np.ones(sub.n_obs, dtype=bool)
    for sym in MARKERS:
        hit &= expr[sym] > thresh

    score = sub.obs[SCORE_KEY].to_numpy(dtype=float)
    # Percentile rank within the CD4 jepa_score distribution.
    # 0 = lowest score = rarest, 100 = highest score = most typical.
    pct = pd.Series(score).rank(pct=True).to_numpy() * 100.0

    n_hit = int(hit.sum())
    res = {
        "run": label,
        "n_cd4": int(sub.n_obs),
        f"n_{MARKERS[0]}_pos": int((expr[MARKERS[0]] > thresh).sum()),
        f"n_{MARKERS[1]}_pos": int((expr[MARKERS[1]] > thresh).sum()),
        "n_double_pos": n_hit,
    }
    if n_hit == 0:
        return res

    hp = pct[hit]
    res.update(
        {
            "median_pct": float(np.median(hp)),
            "mean_pct": float(hp.mean()),
            "q25_pct": float(np.percentile(hp, 25)),
            "q75_pct": float(np.percentile(hp, 75)),
            "frac_in_bottom10pct": float((hp <= 10).mean()),
            "frac_in_bottom5pct": float((hp <= 5).mean()),
            "frac_in_bottom1pct": float((hp <= 1).mean()),
            "median_score_hit": float(np.median(score[hit])),
            "median_score_other": float(np.median(score[~hit])),
            "mean_score_hit": float(score[hit].mean()),
            "mean_score_other": float(score[~hit].mean()),
        }
    )
    # Enrichment: how much more likely a double-positive is to be in the rarest
    # decile than a CD4 cell picked at random (which is 10% by construction).
    res["bottom10pct_enrichment"] = res["frac_in_bottom10pct"] / 0.10
    res["bottom1pct_enrichment"] = res["frac_in_bottom1pct"] / 0.01
    return res


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--adata-a", type=Path, required=True, help="first run (e.g. VICReg)")
    ap.add_argument("--adata-b", type=Path, required=True, help="second run (e.g. SIGReg)")
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    a = read_adata(args.adata_a)
    b = read_adata(args.adata_b)

    marker_ids = resolve_marker_ids(a.var)
    missing = [s for s, gid in marker_ids.items() if gid not in set(b.var_names)]
    if missing:
        raise SystemExit(f"markers absent from B's var index: {missing}")

    rows = [
        analyze(a, marker_ids, args.threshold, f"A: {args.adata_a.parent.name}"),
        analyze(b, marker_ids, args.threshold, f"B: {args.adata_b.parent.name}"),
    ]
    df = pd.DataFrame(rows)

    print(f"markers: {marker_ids}, threshold: log1p > {args.threshold}\n")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(df.T.to_string())

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()

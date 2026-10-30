#!/usr/bin/env python
"""Agreement of per-cell JEPA-score rankings across runs of one IPF cohort.

Compares runs that differ in seed or augmentation settings and writes one JSON.
Low jepa_score = rare, so the tail of interest is the lowest-scoring cells. Runs
are aligned by position; the script asserts they contain the same cells in order.

Reported per tail size (0.5, 1, 2, 5, 10%): rare-set overlap and Jaccard between
runs, the rank in the other run of cells that fall in only one run's tail,
leave-one-out consensus recovery, and Spearman correlation inside the tail; plus
the global pairwise Spearman correlation and, optionally, per cell type.

Usage::

    python scripts/ipf_seed_stability_report.py --cohort lymphoid \\
        --extra-run 42:/path/to/seed42/adata_with_embeddings_clean.h5ad \\
        --out stability_lymphoid.json
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import combinations

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE = os.path.join(REPO, "figures", "ipf_multiseed")
SCORE_KEY = "jepa_score"


def _read_obs_column(f, key):
    """Read one obs column (categorical or plain) from an open h5ad."""
    g = f["obs"][key]
    if isinstance(g, h5py.Group):
        return pd.Series(g["categories"][:].astype(str)[g["codes"][:]])
    v = g[:]
    return pd.Series(v.astype(str) if v.dtype.kind in "SO" else v)


def load_runs(base, cohort, seeds, extra=None):
    """seed -> per-cell score array. Asserts identical cell order across runs."""
    paths = {s: os.path.join(base, cohort, f"seed_{s}", "adata_with_embeddings_clean.h5ad")
             for s in seeds}
    paths.update(extra or {})
    scores, ref, obs = {}, None, None
    for s in sorted(paths):
        p = paths[s]
        if not os.path.exists(p):
            print(f"  [skip] seed {s}: missing {p}")
            continue
        # h5py rather than anndata: these h5ads carry uns['log1p']['base'] = null,
        # which anndata 0.11 refuses to decode, and this skips the multi-GB X.
        with h5py.File(p, "r") as f:
            if SCORE_KEY not in f["obs"]:
                print(f"  [skip] seed {s}: no obs['{SCORE_KEY}']")
                continue
            names = _read_obs_column(f, f["obs"].attrs["_index"]).to_numpy().astype(str)
            if ref is None:
                ref = names
                obs = pd.DataFrame({c: _read_obs_column(f, c)
                                    for c in ("cell_type", "disease", "batch") if c in f["obs"]})
            elif not np.array_equal(names, ref):
                raise SystemExit(f"seed {s}: cell order differs — positional alignment invalid")
            scores[s] = np.asarray(f["obs"][SCORE_KEY][:], dtype=np.float64)
        print(f"  loaded seed {s}: {len(names):,} cells")
    return scores, obs


def build_report(scores, obs, cohort, tail_pcts, per_celltype):
    seeds = sorted(scores)
    n = len(next(iter(scores.values())))
    # rank 0 = lowest score = most rare
    rk = {s: np.argsort(np.argsort(scores[s])) for s in seeds}
    pairs = list(combinations(seeds, 2))

    rep = {
        "cohort": cohort,
        "n_cells": int(n),
        "seeds": seeds,
        "n_runs": len(seeds),
        "score_key": SCORE_KEY,
        "convention": "raw jepa_score; LOW = rare/anomalous; tail = lowest-scoring cells",
    }

    # ---------------- 1. global rank correlation ----------------
    rho = {f"s{a}~s{b}": float(spearmanr(scores[a], scores[b]).statistic) for a, b in pairs}
    rv = list(rho.values())
    rep["global"] = {
        "spearman_pairwise": rho,
        "spearman_mean": float(np.mean(rv)),
        "spearman_sd": float(np.std(rv)),
        "spearman_min": float(np.min(rv)),
        "spearman_max": float(np.max(rv)),
    }

    # ---------------- 2-6. tail metrics ----------------
    tails = {}
    for pct in tail_pcts:
        k = max(1, int(round(n * pct / 100)))
        tail = {s: np.argsort(scores[s])[:k] for s in seeds}
        sets = {s: set(tail[s].tolist()) for s in seeds}

        overlap = {f"s{a}~s{b}": len(sets[a] & sets[b]) / k for a, b in pairs}
        jac = {f"s{a}~s{b}": len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for a, b in pairs}
        ov, jv = list(overlap.values()), list(jac.values())
        chance_ov = k / n                      # expected overlap fraction, random k-subsets
        chance_jac = k / (2 * n - k)

        # disputed cells: in A's tail, not B's -> where do they rank in B?
        # BOTH directions of every pair: A\B scored in B, and B\A scored in A.
        dr = []
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                miss = sorted(sets[x] - sets[y])
                if miss:
                    dr.append(100.0 * rk[y][miss] / n)
        dr_all = np.concatenate(dr) if dr else np.array([])
        disputed = {}
        if dr_all.size:
            # A disputed cell at tail size `pct` necessarily ranks beyond `pct` in the
            # other run, so absolute cutoffs at 2/5/10% are trivially 0 or 1 once the
            # tail reaches them. `frac_within_2x_tail` is the cutoff-free version:
            # how many disputed cells sit inside twice the tail depth.
            disputed = {
                "median_pct": float(np.median(dr_all)),
                "p90_pct": float(np.percentile(dr_all, 90)),
                "p99_pct": float(np.percentile(dr_all, 99)),
                "max_pct": float(dr_all.max()),
                "frac_within_2x_tail": float((dr_all < 2 * pct).mean()),
                "frac_within_3x_tail": float((dr_all < 3 * pct).mean()),
                "frac_within_2pct": float((dr_all < 2).mean()),
                "frac_within_5pct": float((dr_all < 5).mean()),
                "frac_beyond_10pct": float((dr_all > 10).mean()),
                "note": "rank percentile IN THE OTHER RUN of cells flagged rare by one "
                        "run but not the other (both directions of each pair); small "
                        "values => threshold artifact. Prefer frac_within_2x_tail: the "
                        "absolute 2/5/10% cutoffs are trivially 0 or 1 for tails >= them.",
            }

        # consensus of all-but-one -> recovery of held-out run's tail
        cons = []
        for held in seeds:
            others = [s for s in seeds if s != held]
            c = np.argsort(np.mean([rk[s] for s in others], axis=0))[:k]
            cons.append(len(set(c.tolist()) & sets[held]) / k)
        # single-run confirmation: for each run's tail, how many other runs agree
        conf = {}
        for s in seeds:
            others = [o for o in seeds if o != s]
            c = np.array([sum(int(cell in sets[o]) for o in others) for cell in tail[s]])
            conf[f"s{s}"] = {f"confirmed_by_at_least_{j}": float((c >= j).mean())
                             for j in range(1, len(others) + 1)}

        inter_all = set.intersection(*sets.values())
        shared_idx = np.argsort(np.mean([rk[s] for s in seeds], axis=0))[:k]
        within = {f"s{a}~s{b}": float(spearmanr(scores[a][shared_idx], scores[b][shared_idx]).statistic)
                  for a, b in pairs}

        tails[f"{pct:g}pct"] = {
            "tail_pct": float(pct), "k": int(k),
            "overlap_frac": overlap,
            "overlap_frac_mean": float(np.mean(ov)), "overlap_frac_sd": float(np.std(ov)),
            "overlap_chance": float(chance_ov),
            "overlap_fold_over_chance": float(np.mean(ov) / chance_ov),
            "jaccard": jac, "jaccard_mean": float(np.mean(jv)), "jaccard_chance": float(chance_jac),
            "all_runs_intersection": int(len(inter_all)),
            "all_runs_intersection_frac": float(len(inter_all) / k),
            "disputed_rank": disputed,
            "consensus_holdout_recovery_mean": float(np.mean(cons)),
            "consensus_holdout_recovery_sd": float(np.std(cons)),
            "single_run_confirmation": conf,
            "within_tail_spearman": within,
            "within_tail_spearman_mean": float(np.mean(list(within.values()))),
        }
    rep["tails"] = tails

    # ---------------- 7. per cell type ----------------
    if per_celltype and obs is not None and "cell_type" in obs.columns:
        ctv = obs["cell_type"].astype(str).values
        rows = []
        for t in pd.unique(ctv):
            m = ctv == t
            if m.sum() < 200:
                continue
            rs = [spearmanr(scores[a][m], scores[b][m]).statistic for a, b in pairs]
            rows.append({"cell_type": t, "n": int(m.sum()), "spearman_mean": float(np.mean(rs))})
        rep["per_celltype"] = sorted(rows, key=lambda r: -r["n"])

    # ---------------- headline (quotable numbers) ----------------
    ref_pct = f"{min(tail_pcts):g}pct" if tail_pcts else None
    t = tails.get("1pct") or (tails.get(ref_pct) if ref_pct else None)
    rep["headline"] = {
        "n_runs": len(seeds),
        "n_cells": int(n),
        "global_spearman": f"{rep['global']['spearman_mean']:.3f} ± {rep['global']['spearman_sd']:.3f}",
        "rare_tail_overlap": (f"{100*t['overlap_frac_mean']:.1f}% of the rare {t['tail_pct']:g}% "
                              f"cells shared across runs "
                              f"({t['overlap_fold_over_chance']:.0f}x chance)") if t else None,
        "disputed_cells": (f"cells flagged by one run but not another still rank within "
                           f"top {t['disputed_rank']['max_pct']:.1f}% of the other run "
                           f"(median {t['disputed_rank']['median_pct']:.2f}%)")
                          if t and t.get("disputed_rank") else None,
        "single_run_trust": (f"consensus of {len(seeds)-1} runs recovers "
                             f"{100*t['consensus_holdout_recovery_mean']:.1f}% ± "
                             f"{100*t['consensus_holdout_recovery_sd']:.1f}% of a held-out run's "
                             f"rare set") if t else None,
    }
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--extra-run", nargs="*", default=[], help="SEED:PATH for runs outside --base")
    ap.add_argument("--restrict-celltype", default=None)
    ap.add_argument("--tail-pcts", type=float, nargs="+", default=[0.5, 1, 2, 5, 10])
    ap.add_argument("--per-celltype", action="store_true")
    ap.add_argument("--out", default=None, help="output JSON path")
    args = ap.parse_args()

    extra = {int(s.partition(":")[0]): s.partition(":")[2] for s in args.extra_run}
    scores, obs = load_runs(args.base, args.cohort, args.seeds, extra)
    if len(scores) < 2:
        raise SystemExit(f"need >=2 scored runs, have {len(scores)}")

    label = args.cohort
    if args.restrict_celltype:
        m = obs["cell_type"].astype(str).values == args.restrict_celltype
        if m.sum() == 0:
            raise SystemExit(f"no cells with cell_type={args.restrict_celltype!r}")
        print(f"  restricted to {args.restrict_celltype!r}: {m.sum():,} cells")
        scores = {k: v[m] for k, v in scores.items()}
        obs = obs.loc[m].copy()
        label = f"{args.cohort}[{args.restrict_celltype}]"

    rep = build_report(scores, obs, label, args.tail_pcts, args.per_celltype)
    if args.restrict_celltype:
        rep["restricted_to_cell_type"] = args.restrict_celltype

    out = args.out or os.path.join(args.base, f"stability_{args.cohort}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)

    print(f"\n{'='*70}\n{label} — headline\n{'='*70}")
    for k, v in rep["headline"].items():
        print(f"  {k:22s}: {v}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

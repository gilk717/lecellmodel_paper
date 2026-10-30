#!/usr/bin/env python
"""Per-gene JEPA-score attribution for the spiked-in (stimulated) cells.

Takes a contamination run's saved 5% training set + its trained LeCellModel checkpoint,
computes d(JEPA score)/dx for the stimulated cells, and writes a ranked per-gene CSV.

Two modes are produced (both by default):

  all      — every stimulated cell.
  bottom10 — the 10% of stimulated cells with the LOWEST RAW JEPA score
             (score = Sum log sigma_i of the projection Jacobian, as returned by
             compute_jepa_scores). Low raw score = sparsest / most anomalous
             region, i.e. the cells LeCellModel flags hardest as rare. Note this is the
             *highest* 10% of the benchmark's stored ``score_jepa`` (= -raw).

For each mode two attributions are reported per gene, averaged over the cells:

  gradient          d(score)/dx        — sensitivity, independent of expression
  input x gradient  x * d(score)/dx    — attribution actually realized at this
                                         cell's expression level

Genes are ranked by |mean input x gradient| (both signed and absolute columns are
emitted, so the file can be re-sorted on any criterion).

Reuses ``compute_jepa_input_gradient`` / ``compute_jepa_scores`` from
benchmark_utils and ``infer_config_from_state_dict`` from compute_jepa_scores, so
the model is rebuilt from the checkpoint alone -- no training config needed.

Usage::

    # point at a run directory (finds adata_train_5pct.h5ad + lecellmodel_contam_5pct.pt)
    python scripts/stim_gene_attribution.py --run-dir figures/.../il10_cd16/seed_1

    # or give the two files explicitly
    python scripts/stim_gene_attribution.py \
        --adata .../adata_train_5pct.h5ad --model .../lecellmodel_contam_5pct.pt
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _SCRIPT_DIR)

from model import ScJEPA  # noqa: E402
from benchmark_utils import (  # noqa: E402
    compute_jepa_input_gradient,
    compute_jepa_scores,
    normalize_to_log1p,
)
from compute_jepa_scores import infer_config_from_state_dict  # noqa: E402

CTRL_LABEL = "PBS"


def load_model(model_path: str, n_genes: int, device: str) -> ScJEPA:
    """Rebuild the trained model from its state_dict (shapes inferred)."""
    sd = torch.load(model_path, map_location=device)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    cfg = infer_config_from_state_dict(sd, n_genes)
    print(f"  inferred: input={cfg.data.input_dim} emb={cfg.model.embedding_dim} "
          f"latent={cfg.model.latent_dim} hidden={cfg.model.mlp.hidden_dim}")
    model = ScJEPA(cfg).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


def stim_mask(adata: sc.AnnData) -> np.ndarray:
    """Boolean mask of spiked-in stimulated cells."""
    if "is_stim" in adata.obs:
        return adata.obs["is_stim"].values.astype(bool)
    if "condition" in adata.obs:
        print("  [warn] no obs['is_stim']; falling back to condition != PBS")
        return (adata.obs["condition"] != CTRL_LABEL).values
    raise ValueError("adata has neither obs['is_stim'] nor obs['condition'].")


def attribute(adata_sub: sc.AnnData, model, device: str, batch_size: int) -> pd.DataFrame:
    """Per-gene mean gradient and input x gradient over the cells in adata_sub."""
    G = compute_jepa_input_gradient(
        model, adata_sub, device, batch_size=batch_size, already_normalized=False,
    )                                                   # (n_cells, n_genes)
    X = normalize_to_log1p(adata_sub.X, already_normalized=False)
    IXG = X * G                                         # input x gradient

    df = pd.DataFrame({
        "gene": np.asarray(adata_sub.var_names),
        "mean_gradient": G.mean(axis=0),
        "mean_abs_gradient": np.abs(G).mean(axis=0),
        "mean_input_x_gradient": IXG.mean(axis=0),
        "mean_abs_input_x_gradient": np.abs(IXG).mean(axis=0),
        "std_input_x_gradient": IXG.std(axis=0),
        "mean_expression_log1p": X.mean(axis=0),
        "pct_cells_expressing": (X > 0).mean(axis=0) * 100.0,
    })
    # rank by realized attribution magnitude
    df["abs_mean_input_x_gradient"] = df["mean_input_x_gradient"].abs()
    df = df.sort_values("abs_mean_input_x_gradient", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    df["n_cells"] = adata_sub.n_obs
    return df


def run_de(stim_adata: sc.AnnData, ctrl_adata: sc.AnnData) -> pd.DataFrame:
    """Wilcoxon DE of stim vs the unperturbed (PBS) cells.

    Matches the benchmark's de_sanity method: normalize_total(1e4) + log1p, then
    scanpy rank_genes_groups(method='wilcoxon', use_raw=False), group 'stim'
    referenced against 'ctrl'. Positive log2fc / z-score = up in stimulated cells.
    """
    import anndata as ad_mod
    ad = ad_mod.concat({"ctrl": ctrl_adata, "stim": stim_adata}, label="_grp",
                       index_unique="-")
    ad.obs["_grp"] = ad.obs["_grp"].astype("category")
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    sc.tl.rank_genes_groups(ad, "_grp", groups=["stim"], reference="ctrl",
                            method="wilcoxon", use_raw=False)
    r = ad.uns["rank_genes_groups"]
    df = pd.DataFrame({
        "gene": np.asarray(r["names"]["stim"]).astype(str),
        "wilcoxon_z": np.asarray(r["scores"]["stim"], dtype=np.float32),
        "log2fc": np.asarray(r["logfoldchanges"]["stim"], dtype=np.float32),
        "pval": np.asarray(r["pvals"]["stim"], dtype=np.float64),
        "pval_adj": np.asarray(r["pvals_adj"]["stim"], dtype=np.float64),
    })
    df.insert(0, "rank", np.arange(1, len(df) + 1))   # already sorted by z desc
    df["n_stim"] = stim_adata.n_obs
    df["n_ctrl"] = ctrl_adata.n_obs
    return df


def resolve_inputs(args) -> tuple[str, str]:
    if args.adata and args.model:
        return args.adata, args.model
    if not args.run_dir:
        raise SystemExit("Give --run-dir, or both --adata and --model.")
    pct = int(round(args.frac * 100))
    a = os.path.join(args.run_dir, f"adata_train_{pct}pct.h5ad")
    m = os.path.join(args.run_dir, f"lecellmodel_contam_{pct}pct.pt")
    for p in (a, m):
        if not os.path.exists(p):
            found = glob.glob(os.path.join(args.run_dir, "*"))
            raise SystemExit(f"Missing {p}\nRun dir contains:\n  " +
                             "\n  ".join(os.path.basename(f) for f in sorted(found)))
    return a, m


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", help="Contamination run dir (…/<tag>/seed_<N>).")
    p.add_argument("--adata", help="Explicit path to the saved training AnnData.")
    p.add_argument("--model", help="Explicit path to the LeCellModel checkpoint (.pt).")
    p.add_argument("--frac", type=float, default=0.05,
                   help="Which saved fraction to use when resolving from --run-dir (default 0.05).")
    p.add_argument("--modes", nargs="+", default=["all", "bottom10"],
                   choices=["all", "bottom10"], help="Which cell sets to attribute.")
    p.add_argument("--bottom-pct", type=float, default=10.0,
                   help="Percentile for the bottom mode (default 10 = lowest 10%% raw score).")
    p.add_argument("--top-n", type=int, default=200,
                   help="Rows per CSV; 0 writes every gene (default 200).")
    p.add_argument("--de", dest="de", action="store_true", default=True,
                   help="Also run Wilcoxon DE of each mode's cells vs the unperturbed "
                        "(PBS) cells, writing stim_de_<mode>.csv (default: on).")
    p.add_argument("--no-de", dest="de", action="store_false",
                   help="Disable the DE pass.")
    p.add_argument("--max-cells", type=int, default=0,
                   help="Randomly subsample to at most this many cells per mode "
                        "(0 = use all). Double backprop is slow on large stim sets.")
    p.add_argument("--seed", type=int, default=42, help="Seed for --max-cells subsampling.")
    p.add_argument("--batch-size", type=int, default=8,
                   help="Gradient batch size; double backprop is memory-heavy (default 8).")
    p.add_argument("--score-batch-size", type=int, default=512,
                   help="Batch size for the JEPA score pass used to rank cells.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", help="Where to write CSVs (default: alongside the adata).")
    return p.parse_args()


def main():
    args = parse_args()
    adata_path, model_path = resolve_inputs(args)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(adata_path))
    os.makedirs(out_dir, exist_ok=True)

    print(f"adata : {adata_path}")
    print(f"model : {model_path}")
    print(f"out   : {out_dir}")

    adata = sc.read_h5ad(adata_path)
    print(f"  loaded {adata.n_obs} cells x {adata.n_vars} genes")
    meta = dict(adata.uns.get("contamination", {}))
    if meta:
        print(f"  contamination: {meta}")

    model = load_model(model_path, adata.n_vars, args.device)

    m = stim_mask(adata)
    adata_stim = adata[m].copy()
    print(f"  stimulated cells: {adata_stim.n_obs} / {adata.n_obs} "
          f"({100.0 * adata_stim.n_obs / adata.n_obs:.2f}%)")
    if adata_stim.n_obs == 0:
        raise SystemExit("No stimulated cells found.")

    # Raw JEPA score per stim cell (higher = denser/more normal) — used to pick the tail.
    raw = None
    if "bottom10" in args.modes:
        print("Scoring stimulated cells (raw JEPA score)...")
        raw = compute_jepa_scores(
            model, adata_stim, args.device, args.score_batch_size, already_normalized=False,
        )

    # Unperturbed (PBS) cells — the DE reference. Same for every mode.
    adata_ctrl = adata[~m].copy() if args.de else None

    written = []
    for mode in args.modes:
        if mode == "all":
            sub_full, note = adata_stim, "all stimulated cells"
        else:
            thr = np.percentile(raw, args.bottom_pct)
            sel = raw <= thr
            if sel.sum() == 0:
                print(f"  [warn] bottom{args.bottom_pct:g} selected 0 cells; skipping")
                continue
            sub_full = adata_stim[sel].copy()
            note = (f"lowest {args.bottom_pct:g}% of stimulated cells by RAW JEPA score "
                    f"(threshold {thr:.4f}; most anomalous)")
        print(f"\n[{mode}] {note} -> {sub_full.n_obs} cells")

        # --- DE vs unperturbed cells (on the FULL mode population) ---
        if args.de:
            de = run_de(sub_full, adata_ctrl)
            de_out = de if args.top_n == 0 else de.head(args.top_n)
            de_path = os.path.join(out_dir, f"stim_de_{mode}.csv")
            de_out.to_csv(de_path, index=False)
            written.append(de_path)
            print(f"  DE vs {adata_ctrl.n_obs} PBS cells -> {de_path} "
                  f"(top up: {', '.join(de_out['gene'].head(5))})")

        # --- Gradient attribution (subsample only this expensive step) ---
        sub = sub_full
        if args.max_cells and sub.n_obs > args.max_cells:
            idx = np.random.default_rng(args.seed).choice(
                sub.n_obs, size=args.max_cells, replace=False)
            sub = sub[np.sort(idx)].copy()
            print(f"  [attribution] subsampled to {args.max_cells} cells")

        df = attribute(sub, model, args.device, args.batch_size)
        out = df if args.top_n == 0 else df.head(args.top_n)
        path = os.path.join(out_dir, f"stim_gene_attribution_{mode}.csv")
        out.to_csv(path, index=False)
        written.append(path)
        print(f"  wrote {len(out)} rows -> {path}")
        print("  top 5 by |mean input x gradient|:")
        for _, r in out.head(5).iterrows():
            print(f"    {r['gene']:<12s} ixg={r['mean_input_x_gradient']:+.4e} "
                  f"grad={r['mean_gradient']:+.4e} expr={r['mean_expression_log1p']:.3f}")

    side = {
        "adata": adata_path, "model": model_path, "modes": args.modes,
        "bottom_pct": args.bottom_pct, "n_stim": int(adata_stim.n_obs),
        "ranked_by": "abs(mean_input_x_gradient)",
        "score_convention": "raw JEPA score = sum log sigma; LOW = more anomalous",
        "contamination": {k: (v.item() if hasattr(v, "item") else v) for k, v in meta.items()},
        "outputs": written,
    }
    with open(os.path.join(out_dir, "stim_gene_attribution_meta.json"), "w") as f:
        json.dump(side, f, indent=2, default=str)
    print(f"\nDone. {len(written)} CSV(s) + meta in {out_dir}")


if __name__ == "__main__":
    main()

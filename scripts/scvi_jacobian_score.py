#!/usr/bin/env python
"""One-off: JEPA-style Jacobian score computed on the scVI latent encoder.

Ablation question: is the LeCellModel score's anomaly-detection power specific to the
JEPA training, or would the SAME formula applied to any encoder's latent map work?

We apply LeCellModel's exact score formula to scVI's encoder:

  LeCellModel : f(x) = projector(encoder(x));  J = df/dx  (latent_dim x n_genes)
          score = sum_i log sigma_i(J)          [sum of log singular values]
  scVI  : f(x_log) = q_m(x_log)  = scVI posterior latent MEAN;
          x_log = log1p(counts) is the scVI encoder's input representation
          (log_variational=True), and encode_covariates=False so q_m is a pure
          function of expression (no batch covariate) -> the Jacobian is well
          defined. J = d q_m / d x_log  (n_latent x n_genes)
          score = sum_i log sigma_i(J)          [identical formula]

Sign convention matches compute_jepa_scores: the raw score is `sum log sigma`
(higher = denser / less anomalous). The contamination benchmark uses
scores["jepa"] = -raw, so we report AUROC(is_stim, -raw) as the anomaly-oriented
metric, alongside AUROC(is_stim, raw) so the orientation is unambiguous.

scVI is retrained here (the contamination benchmark does not persist it); this
reuses train_scvi_and_extract with the SAME settings (n_latent=30, 100 epochs,
per-donor batch_key). Cost for a CD16 pair (~17.6k cells) at 0.05: scVI retrain
~6 min + Jacobian scoring ~1-3 min. CD14 (~117k) ~25 min scoring.

Data read via --data-path (default: $PROJECT_ROOT/data/pbmc_cytokines/pbmc_cytokines.h5ad);
output goes to --output-dir (default: figures/scvi_jacobian_score).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.func import jacrev, vmap
from sklearn.metrics import average_precision_score, roc_auc_score

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _SCRIPT_DIR)

from config import BATCH_KEY  # noqa: E402
from benchmark_utils import (  # noqa: E402
    CTRL_LABEL,
    PBMCCytokinesBenchmarkConfig,
    load_pbmc_cytokines_data,
    normalize_to_log1p,
    subset_for_training,
    train_scvi_and_extract,
)

TARGETS = [
    {"cytokine": "IL-10", "cell_type": "CD16 Mono", "tag": "il10_cd16"},
    {"cytokine": "IL-10", "cell_type": "CD14 Mono", "tag": "il10_cd14"},
    {"cytokine": "IL-4",  "cell_type": "CD14 Mono", "tag": "il4_cd14"},
    {"cytokine": "IL-4",  "cell_type": "CD16 Mono", "tag": "il4_cd16"},
]
DEFAULT_DATA_PATH = os.path.join(
    os.environ.get("PROJECT_ROOT", _REPO_ROOT), "data", "pbmc_cytokines", "pbmc_cytokines.h5ad"
)
DEFAULT_OUTPUT_ROOT = os.path.join(_REPO_ROOT, "figures", "scvi_jacobian_score")
EPS = 1e-7


def _auroc(s, y):
    v = ~np.isnan(s)
    return float(roc_auc_score(y[v], s[v])) if len(np.unique(y[v])) > 1 else float("nan")


def _auprc(s, y):
    v = ~np.isnan(s)
    return float(average_precision_score(y[v], s[v])) if len(np.unique(y[v])) > 1 else float("nan")


def scvi_jacobian_score(module, X_counts, device, batch_size=256):
    """Per-cell sum-log-singular-values of d(scVI latent mean)/d(log1p counts).

    Mirrors benchmark_utils._compute_jepa_score_vectorized, but the mapped function
    is scVI's deterministic latent mean q_m (computed from the encoder sub-modules,
    avoiding the stochastic rsample so vmap is happy).
    """
    ze = module.z_encoder
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)

    def _zmean(x_log):                       # x_log: (n_genes,) -> (n_latent,)
        q = ze.encoder(x_log.unsqueeze(0))   # cat_list empty (encode_covariates=False)
        q_m = ze.mean_encoder(q)
        return q_m.squeeze(0)

    def _score(x_log_batch):
        J = vmap(jacrev(_zmean))(x_log_batch)             # (B, n_latent, n_genes)
        with torch.inference_mode():
            sv = torch.linalg.svdvals(J)
            return sv.clip(min=EPS).log().sum(1)          # (B,)

    X_log = np.log1p(X_counts).astype(np.float32)         # scVI encoder input space
    out = []
    for s in range(0, len(X_log), batch_size):
        xb = torch.tensor(X_log[s:s + batch_size], dtype=torch.float32, device=device)
        out.append(_score(xb).detach().cpu().numpy())
    return np.concatenate(out)


def _dense_counts(X):
    return np.asarray(X.todense() if hasattr(X, "todense") else X, dtype=np.float32)


def run_pair(cytokine, cell_type, tag, frac, seed, data_path, output_root, score_batch):
    out_dir = os.path.join(output_root, tag, f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'#'*70}\n# scVI-Jacobian score | {cytokine} x {cell_type} | frac={frac} | seed={seed}\n{'#'*70}", flush=True)

    lc = PBMCCytokinesBenchmarkConfig()
    lc.data_path = data_path; lc.cytokines = [cytokine]
    lc.contamination_cytokine = cytokine; lc.cell_type_filter = cell_type; lc.seed = seed
    adata = load_pbmc_cytokines_data(lc)

    donors = sorted(adata.obs[BATCH_KEY].unique().tolist())
    adata_train = subset_for_training(adata, donors, frac, cytokine, seed, stim_cell_type=cell_type)
    is_stim = (adata_train.obs["condition"] != CTRL_LABEL).values.astype(int)
    n_donors = adata_train.obs[BATCH_KEY].nunique()
    print(f"  {adata_train.n_obs} cells, {int(is_stim.sum())} stim ({is_stim.mean()*100:.2f}%), {n_donors} donors", flush=True)

    print("  Training scVI (n_latent=30, 100 epochs)...", flush=True)
    scvi_bk = BATCH_KEY if n_donors > 1 else None
    sr = train_scvi_and_extract(adata_train=adata_train, adata_score=adata_train,
                                n_latent=30, max_epochs=100, seed=seed, batch_key=scvi_bk)
    module = sr.model.module.to(device)

    # correctness assertion: our deterministic q_m == scVI's own latent mean
    lat_ref = sr.latent_train
    Xc = _dense_counts(adata_train.X)
    with torch.no_grad():
        ze = module.z_encoder
        xb = torch.log1p(torch.tensor(Xc[:256], dtype=torch.float32, device=device))
        qm = ze.mean_encoder(ze.encoder(xb)).cpu().numpy()
    dev = float(np.abs(qm - lat_ref[:256]).max())
    print(f"  [check] max|q_m - get_latent| on 256 cells = {dev:.2e} "
          f"({'OK' if dev < 1e-3 else 'WARN: latent-mean mismatch'})", flush=True)

    print("  Computing scVI Jacobian scores...", flush=True)
    raw = scvi_jacobian_score(module, Xc, device, batch_size=score_batch)

    scores = {"scvi_jac": -raw, "scvi_jac_raw": raw}   # scvi_jac uses jepa's anomaly orientation
    result = {"cytokine": cytokine, "cell_type": cell_type, "tag": tag,
              "requested_frac": frac, "seed": seed, "n_cells": int(adata_train.n_obs),
              "n_stim": int(is_stim.sum()), "latent_mean_check": dev}
    for name, s in scores.items():
        result[f"auroc_{name}"] = _auroc(s, is_stim)
        result[f"auprc_{name}"] = _auprc(s, is_stim)

    print(f"\n  scvi_jac (=-rawσ, anomaly-oriented like jepa)  AUROC={result['auroc_scvi_jac']:.4f}  AUPRC={result['auprc_scvi_jac']:.4f}")
    print(f"  scvi_jac_raw (Σlogσ)                          AUROC={result['auroc_scvi_jac_raw']:.4f}  (= 1 - above)")

    np.savez_compressed(os.path.join(out_dir, f"scvi_jacobian_scores_{int(round(frac*100))}pct.npz"),
                        is_stim=is_stim, score_scvi_jac=scores["scvi_jac"], score_scvi_jac_raw=raw)
    with open(os.path.join(out_dir, "scvi_jacobian_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_dir}", flush=True)

    import gc
    del sr, module; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-all", action="store_true")
    p.add_argument("--cytokine", default=None)
    p.add_argument("--cell-type", default=None)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--score-batch", type=int, default=256, help="cells per Jacobian batch")
    p.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_ROOT)
    return p.parse_args()


def main():
    args = parse_args()
    if args.run_all or not (args.cytokine and args.cell_type):
        targets = TARGETS
    else:
        tag = f"{args.cytokine}_{args.cell_type}".lower().replace(" ", "_").replace("-", "")
        targets = [{"cytokine": args.cytokine, "cell_type": args.cell_type, "tag": tag}]

    summary = [run_pair(t["cytokine"], t["cell_type"], t["tag"], args.frac, args.seed,
                        args.data_path, args.output_dir, args.score_batch) for t in targets]

    print(f"\n{'='*60}\nSUMMARY — scvi_jac AUROC (frac={args.frac}, seed={args.seed})\n{'='*60}")
    print(f"  {'pair':12s} {'AUROC':>7s} {'AUPRC':>7s}   (base rate = n_stim/n_cells)")
    for r in summary:
        base = r["n_stim"] / r["n_cells"]
        print(f"  {r['tag']:12s} {r['auroc_scvi_jac']:7.4f} {r['auprc_scvi_jac']:7.4f}   "
              f"(base {base:.4f})")
    with open(os.path.join(args.output_dir, f"summary_seed_{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

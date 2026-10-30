"""
LeCellModel vs scVI — Gene Concentration, HLCA Lymphoid Normal+IPF
=============================================================
Compares per-cell best-2-gene cosine similarity for LeCellModel and scVI on two
CD4-lineage populations:

  abundant  — CD4 T cells (bulk, cell_type)
  rare      — FOXP3>1 & CD177>1 Tregs (gene-expression defined)

scVI is trained fresh if no checkpoint is found (L2, h256, d40).
Output: figures/hlca_lymphoid_normal_ipf/lecellmodel_vs_scvi_concentration/
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn.functional as F
import scipy.sparse as sp
import scanpy as sc
import scvi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

from config import ExperimentConfig
from model import ScJEPA


def _root_path(*parts):
    root = os.environ.get("PROJECT_ROOT")
    if root is None:
        raise RuntimeError("Set PROJECT_ROOT env var. See README.md.")
    return os.path.join(root, *parts)


# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_PATH    = _root_path("figures/hlca_lymphoid_normal_ipf/adata_with_embeddings_clean.h5ad")
LECELLMODEL_MODEL  = _root_path("figures/hlca_lymphoid_normal_ipf/scjepa_model_clean.pt")
SCVI_MODEL   = _root_path("figures/hlca_lymphoid_normal_ipf_scvi/scvi_model")
SCVI_DATA    = _root_path("figures/hlca_lymphoid_normal_ipf_scvi/adata_with_scvi_pca.h5ad")
OUT_DIR      = _root_path("figures/hlca_lymphoid_normal_ipf/lecellmodel_vs_scvi_concentration")

os.makedirs(OUT_DIR, exist_ok=True)

# ── Cell type groups ──────────────────────────────────────────────────────────
# (category, obs_column, value_in_adata, display_label)

GROUPS = [
    # Regular CD4 T cells (abundant baseline)
    ("abundant", "cell_type", "CD4 T cells", "CD4 T"),
]

# Gene-expression-defined Treg: FOXP3 > 1 AND CD177 > 1
TREG_GENES = ["FOXP3", "CD177"]

CELLS_PER_TYPE = 500
SEED           = 42

CAT_COLORS = {"rare": "#C0392B", "abundant": "#2980B9"}
CAT_LABELS = {"rare": "Treg (FOXP3>1 & CD177>1)", "abundant": "CD4 T (bulk)"}

rng = np.random.default_rng(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ── Load data ─────────────────────────────────────────────────────────────────

print("Loading data …")
adata      = sc.read_h5ad(DATA_PATH)
adata_scvi = sc.read_h5ad(SCVI_DATA)
assert list(adata.obs_names) == list(adata_scvi.obs_names), "obs order mismatch"
print(f"  {adata.n_obs:,} cells × {adata.n_vars} genes")

# ── Gene-expression Tregs (FOXP3 > 1 AND CD177 > 1) ──────────────────────────

import pandas as pd
_MAPPED = pd.read_csv("mapped_genes.csv")
_SYMBOL_TO_ENSG = dict(zip(_MAPPED["Symbol"], _MAPPED["ENSG_ID"]))

def _gene_expr(adata, symbol):
    """Return dense expression vector for a gene symbol (resolved via mapped_genes.csv)."""
    if "feature_name" in adata.var.columns:
        m = adata.var["feature_name"] == symbol
        if m.any():
            idx = np.where(m)[0][0]
        else:
            idx = None
    else:
        idx = None
    if idx is None:
        ensg = _SYMBOL_TO_ENSG.get(symbol)
        if ensg is None or ensg not in adata.var_names:
            raise ValueError(f"Gene {symbol!r} (→{ensg}) not in adata.var_names")
        idx = list(adata.var_names).index(ensg)
    X = adata.X[:, idx]
    return np.asarray(X.todense()).ravel() if sp.issparse(X) else np.asarray(X).ravel()

foxp3 = _gene_expr(adata, "FOXP3")
cd177 = _gene_expr(adata, "CD177")
treg_mask = (foxp3 > 1) & (cd177 > 1)
treg_idx  = np.where(treg_mask)[0]
print(f"  FOXP3>1 & CD177>1 Tregs: {len(treg_idx):,} cells")

# inject into custom_idx — sampled below alongside GROUPS
CUSTOM_IDX = {"Treg": ("rare", treg_idx)}

# ── Load models ───────────────────────────────────────────────────────────────

print("Loading LeCellModel model …")
cfg = ExperimentConfig()
cfg.data.input_dim   = adata.n_vars
cfg.model.latent_dim = 256
lecellmodel_model = ScJEPA(cfg)
lecellmodel_model.load_state_dict(
    torch.load(LECELLMODEL_MODEL, map_location="cpu", weights_only=True))
lecellmodel_model.to(device).eval()

print("Loading scVI model …")
scvi_model = scvi.model.SCVI.load(SCVI_MODEL, adata=adata_scvi)
scvi_model.to_device(device)
scvi_dev = next(scvi_model.module.parameters()).device

# ── Shared projection helpers ─────────────────────────────────────────────────

def _lecellmodel_proj(X_np):
    with torch.no_grad():
        _, p = lecellmodel_model(torch.tensor(X_np, dtype=torch.float32, device=device))
    return p


def _scvi_proj(X_np, batch_idx_np):
    x = torch.tensor(X_np, dtype=torch.float32, device=scvi_dev)
    b = torch.tensor(batch_idx_np, dtype=torch.long, device=scvi_dev)
    with torch.no_grad():
        out = scvi_model.module.inference(x, batch_index=b)
    return out["qz"].mean


def best2_cos(proj_fn, X_np, **kw):
    """Returns (cos1_values, cos2_values, best1_gene_indices, best2_gene_indices)."""
    N, G = X_np.shape
    p_full   = proj_fn(X_np, **kw)
    best1    = torch.full((N,), -1.0, device=p_full.device)
    best1_gi = torch.zeros(N, dtype=torch.long, device=p_full.device)

    for g in range(G):
        Xs = np.zeros_like(X_np); Xs[:, g] = X_np[:, g]
        cos = F.cosine_similarity(proj_fn(Xs, **kw), p_full, dim=1)
        mask = cos > best1; best1[mask] = cos[mask]; best1_gi[mask] = g

    Xb1 = np.zeros_like(X_np)
    gi1_cpu = best1_gi.cpu().numpy()
    Xb1[np.arange(N), gi1_cpu] = X_np[np.arange(N), gi1_cpu]
    best2    = best1.clone()
    best2_gi = best1_gi.clone()

    for g in range(G):
        Xt = Xb1.copy(); Xt[:, g] = X_np[:, g]
        cos = F.cosine_similarity(proj_fn(Xt, **kw), p_full, dim=1)
        mask = cos > best2; best2[mask] = cos[mask]; best2_gi[mask] = g

    return (best1.cpu().numpy(), best2.cpu().numpy(),
            gi1_cpu, best2_gi.cpu().numpy())


# ── Gene name lookup ─────────────────────────────────────────────────────────

if "feature_name" in adata.var.columns:
    idx_to_sym = {i: adata.var["feature_name"].iloc[i] for i in range(adata.n_vars)}
else:
    _ENSG_TO_SYMBOL = dict(zip(_MAPPED["ENSG_ID"], _MAPPED["Symbol"]))
    idx_to_sym = {i: _ENSG_TO_SYMBOL.get(adata.var_names[i], adata.var_names[i])
                  for i in range(adata.n_vars)}

def top_genes(g1_arr, g2_arr, k=5):
    from collections import Counter
    N = len(g1_arr)
    c1 = Counter(idx_to_sym[i] for i in g1_arr)
    c2 = Counter(idx_to_sym[i] for i in g2_arr)
    all_genes = set(c1) | set(c2)
    ranked = sorted(all_genes, key=lambda s: max(c1[s], c2[s]), reverse=True)[:k]
    return [(s, c1[s] / N, c2[s] / N) for s in ranked]

# ── Collect per-group results ─────────────────────────────────────────────────

print("\nCell counts per group:")
sampled_idx = {}

# Custom gene-expression groups
for label, (cat, idx) in CUSTOM_IDX.items():
    n = len(idx)
    print(f"  {label:<20s}  (gene-expression defined)  n={n}")
    if n == 0:
        print(f"    WARNING: empty, skipping")
        continue
    sampled_idx[label] = (cat, rng.choice(idx, min(CELLS_PER_TYPE, n), replace=False))

for cat, col, val, label in GROUPS:
    idx = np.where(adata.obs[col].values == val)[0]
    n = len(idx)
    print(f"  {label:<20s}  col={col}  val={val}  n={n}")
    if n == 0:
        print(f"    WARNING: not found, skipping")
        continue
    sampled_idx[label] = (cat, rng.choice(idx, min(CELLS_PER_TYPE, n), replace=False))

# cat_of covers both custom and GROUPS entries
cat_of = {label: cat for label, (cat, _) in sampled_idx.items()}

lecellmodel_cos1  = {}
lecellmodel_cos2  = {}
scvi_cos1   = {}
scvi_cos2   = {}
lecellmodel_genes = {}
scvi_genes  = {}

for label, (cat, sidx) in sampled_idx.items():
    X = adata.X[sidx]
    if sp.issparse(X): X = X.toarray()

    X_raw = adata_scvi.layers["counts"][sidx]
    if sp.issparse(X_raw): X_raw = X_raw.toarray()
    X_raw = X_raw.astype(np.float32)
    batch_int = adata_scvi.obs["_scvi_batch"].values[sidx].astype(np.int64)

    print(f"\n[{label}]  n={len(sidx)}")
    print("  LeCellModel …")
    l1, l2, lg1, lg2 = best2_cos(_lecellmodel_proj, X)
    lecellmodel_cos1[label]  = l1
    lecellmodel_cos2[label]  = l2
    lecellmodel_genes[label] = (lg1, lg2)

    print("  scVI  …")
    s1, s2, sg1, sg2 = best2_cos(_scvi_proj, X_raw, batch_idx_np=batch_int)
    scvi_cos1[label]  = s1
    scvi_cos2[label]  = s2
    scvi_genes[label] = (sg1, sg2)

    print(f"  LeCellModel cos1={np.median(l1):.3f} cos2={np.median(l2):.3f}  "
          f"scVI cos1={np.median(s1):.3f} cos2={np.median(s2):.3f}")

# ── Figure ────────────────────────────────────────────────────────────────────

labels_ordered = sorted(
    lecellmodel_cos2.keys(),
    key=lambda l: np.median(lecellmodel_cos2[l]),
    reverse=False,
)
n = len(labels_ordered)
fig_h = max(5.0, 0.45 * n + 1.5)

all_vals = [v for d in [lecellmodel_cos2, scvi_cos2] for v in d.values()]
xmin = min(v.min() for v in all_vals) - 0.03
xmax = max(v.max() for v in all_vals) + 0.03

with plt.rc_context({
    "font.family": "sans-serif", "font.size": 9,
    "axes.linewidth": 1.1,
    "xtick.major.size": 4, "ytick.major.size": 4,
    "xtick.major.width": 1.1, "ytick.major.width": 1.1,
}):
    fig = plt.figure(figsize=(13, fig_h), constrained_layout=False)
    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1, 1],
        left=0.22, right=0.97, bottom=0.10, top=0.93, wspace=0.38,
    )
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]

    for ax, (title, cos2_dict, letter) in zip(
        axes, [("LeCellModel", lecellmodel_cos2, "A"), ("scVI", scvi_cos2, "B")]
    ):
        ax.xaxis.grid(True, color="0.88", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

        for i, label in enumerate(labels_ordered):
            vals = cos2_dict[label]
            col  = CAT_COLORS[cat_of[label]]
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            iqr = q3 - q1
            wlo = vals[vals >= q1 - 1.5 * iqr].min()
            whi = vals[vals <= q3 + 1.5 * iqr].max()

            ax.plot([wlo, q1], [i, i], color=col, lw=1.0, zorder=2)
            ax.plot([q3, whi], [i, i], color=col, lw=1.0, zorder=2)
            ax.plot([wlo, wlo], [i-.12, i+.12], color=col, lw=1.0, zorder=2)
            ax.plot([whi, whi], [i-.12, i+.12], color=col, lw=1.0, zorder=2)
            ax.barh(i, q3 - q1, left=q1, height=0.48,
                    color=col, alpha=0.70, linewidth=0, zorder=3)
            ax.plot([med, med], [i-.24, i+.24],
                    color="white", lw=2.0, zorder=4, solid_capstyle="butt")
            jitter = rng.uniform(-0.20, 0.20, len(vals))
            ax.scatter(vals, i + jitter,
                       color=col, alpha=0.18, s=2.5, linewidths=0, zorder=1)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n))
        ax.set_xlabel("Best 2-gene cosine similarity  $\\cos_2(x)$", fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax.text(-0.20, 1.03, letter, transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top")

    axes[0].set_yticklabels(labels_ordered, fontsize=8.5)
    axes[1].set_yticklabels([""] * n)

    fig.legend(
        handles=[
            Line2D([0], [0], marker="s", color="none",
                   markerfacecolor=CAT_COLORS[c], markersize=8, label=CAT_LABELS[c])
            for c in ["abundant", "rare"]
        ],
        frameon=False, fontsize=9, loc="lower center",
        bbox_to_anchor=(0.59, 0.01), ncol=3,
        handletextpad=0.4, columnspacing=1.0,
    )

    out_png = os.path.join(OUT_DIR, "lecellmodel_vs_scvi_cos2.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

# ── Summary ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 88)
print(f"{'Label':<20} {'cat':>8}  "
      f"{'L cos1':>7} {'L cos2':>7} {'L Δ':>6}  │  "
      f"{'S cos1':>7} {'S cos2':>7} {'S Δ':>6}")
print("-" * 88)
for label in sorted(lecellmodel_cos2, key=lambda l: np.median(lecellmodel_cos2[l]), reverse=True):
    l1 = np.median(lecellmodel_cos1[label]); l2 = np.median(lecellmodel_cos2[label])
    s1 = np.median(scvi_cos1[label]);  s2 = np.median(scvi_cos2[label])
    print(f"{label:<20} {cat_of[label]:>8}  "
          f"{l1:>7.3f} {l2:>7.3f} {l2-l1:>+6.3f}  │  "
          f"{s1:>7.3f} {s2:>7.3f} {s2-s1:>+6.3f}")

for model_name, genes_dict in [("LeCellModel", lecellmodel_genes), ("scVI", scvi_genes)]:
    print(f"\n{'─'*65}")
    print(f"Top genes [{model_name}]")
    print(f"{'─'*65}")
    for label in sorted(lecellmodel_cos2, key=lambda l: np.median(lecellmodel_cos2[l]), reverse=True):
        if label not in genes_dict:
            continue
        g1_arr, g2_arr = genes_dict[label]
        rows = top_genes(g1_arr, g2_arr)
        print(f"\n  {label} [{cat_of[label]}]")
        for sym, f1, f2 in rows:
            print(f"    {sym:<16s}  g1={f1:.0%}  g2={f2:.0%}")


print(f"\nFigure saved: {out_png}")

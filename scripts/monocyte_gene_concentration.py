"""
LeCellModel vs scVI — Gene Concentration, HLCA Monocyte Normal+IPF
=============================================================
Compares per-cell best-2-gene cosine similarity between LeCellModel and scVI on the
HLCA monocyte/MDM dataset.

Groups:
  abundant  — Classical monocytes, Non-classical monocytes
  mdm       — Monocyte-derived Mph (general MDMs)
  profibrotic — top 1% MDMs by PROFIBROTIC_GENES module score
                (SPP1, MMP9, CHI3L1, CHIT1, LPL, FDX1) within Monocyte-derived Mph

Key question: do profibrotic MDMs show higher or lower cos₂ than general MDMs,
and does LeCellModel capture this difference more clearly than scVI?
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

DATA_PATH   = _root_path("figures/hlca_monocyte_normal_ipf/adata_with_embeddings_clean.h5ad")
LECELLMODEL_MODEL = _root_path("figures/hlca_monocyte_normal_ipf/scjepa_model_clean.pt")
SCVI_MODEL  = _root_path("figures/hlca_monocyte_normal_ipf_scvi/scvi_model")
SCVI_DATA   = _root_path("figures/hlca_monocyte_normal_ipf_scvi/adata_with_scvi_pca.h5ad")
OUT_DIR     = _root_path("figures/hlca_monocyte_normal_ipf/lecellmodel_vs_scvi_concentration")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Profibrotic gene module ───────────────────────────────────────────────────

PROFIBROTIC_GENES = ["SPP1", "MMP9", "CHI3L1", "CHIT1", "LPL", "FDX1"]
PROFIB_TOP_PCT    = 97   # top 3%

# ── Style ─────────────────────────────────────────────────────────────────────

# category colours
COL = {
    "monocyte":    "#2980B9",   # blue    — classical / non-classical mono
    "mdm":         "#27AE60",   # green   — general MDM
    "profibrotic": "#C0392B",   # red     — profibrotic MDM subset
}
LABEL = {
    "monocyte":    "Monocyte",
    "mdm":         "MDM (general)",
    "profibrotic": "MDM (profibrotic top 1%)",
}

CELLS_PER_TYPE = 500
SEED = 42
rng  = np.random.default_rng(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ── Load data ─────────────────────────────────────────────────────────────────

print("Loading data …")
adata      = sc.read_h5ad(DATA_PATH)
adata_scvi = sc.read_h5ad(SCVI_DATA)
assert list(adata.obs_names) == list(adata_scvi.obs_names), "obs order mismatch"
print(f"  {adata.n_obs:,} cells × {adata.n_vars} genes")

# ── Score MDMs by profibrotic module ─────────────────────────────────────────

def resolve_ensg(adata, symbol):
    mask = adata.var["feature_name"] == symbol
    return adata.var_names[mask][0] if mask.any() else None

gene_ids = [resolve_ensg(adata, g) for g in PROFIBROTIC_GENES]
gene_ids = [g for g in gene_ids if g is not None]
found    = [adata.var.loc[g, "feature_name"] for g in gene_ids]
missing  = set(PROFIBROTIC_GENES) - set(found)
if missing:
    print(f"  WARNING: genes not found in var: {missing}")
print(f"  Profibrotic genes found: {found}")

# Score only within Monocyte-derived Mph
mdm_mask = adata.obs["cell_type"].values == "Monocyte-derived Mph"
mdm_idx  = np.where(mdm_mask)[0]

adata_mdm = adata[mdm_idx].copy()
sc.tl.score_genes(adata_mdm, gene_list=gene_ids,
                  score_name="profib_score", use_raw=False)
profib_score = adata_mdm.obs["profib_score"].values.astype(np.float32)

threshold     = np.percentile(profib_score, PROFIB_TOP_PCT)
is_profibrotic = profib_score >= threshold
print(f"  Profibrotic threshold (p{PROFIB_TOP_PCT}): {threshold:.4f}")
print(f"  Profibrotic MDMs: {is_profibrotic.sum():,} / {len(mdm_idx):,}")

profibrotic_global_idx = mdm_idx[is_profibrotic]
general_mdm_global_idx = mdm_idx[~is_profibrotic]

# ── Sample cells per group ────────────────────────────────────────────────────

groups = {
    "Classical monocytes":    ("monocyte",    np.where(adata.obs["cell_type"].values == "Classical monocytes")[0]),
    "Non-classical monocytes":("monocyte",    np.where(adata.obs["cell_type"].values == "Non-classical monocytes")[0]),
    "MDM general":            ("mdm",         general_mdm_global_idx),
    "MDM profibrotic":        ("profibrotic", profibrotic_global_idx),
}

sampled = {}
for label, (cat, idx) in groups.items():
    n = min(CELLS_PER_TYPE, len(idx))
    sampled[label] = (cat, rng.choice(idx, n, replace=False))
    print(f"  {label:<28s}  cat={cat}  sampled={n}")

# ── Load models ───────────────────────────────────────────────────────────────

print("\nLoading LeCellModel model …")
cfg = ExperimentConfig()
cfg.data.input_dim  = adata.n_vars
cfg.model.latent_dim = 256   # this checkpoint was trained with latent_dim=256
lecellmodel_model = ScJEPA(cfg)
lecellmodel_model.load_state_dict(
    torch.load(LECELLMODEL_MODEL, map_location="cpu", weights_only=True))
lecellmodel_model.to(device).eval()

print("Loading scVI model …")
scvi_model = scvi.model.SCVI.load(SCVI_MODEL, adata=adata_scvi)
scvi_model.to_device(device)
scvi_dev = next(scvi_model.module.parameters()).device

# ── Projection helpers ────────────────────────────────────────────────────────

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

# ── Gene name lookup ──────────────────────────────────────────────────────────

idx_to_sym = {i: adata.var["feature_name"].iloc[i] for i in range(adata.n_vars)}

def top_genes(g1_arr, g2_arr, k=5):
    """Most frequent genes: gene-1 freq per cell, then gene-2 freq per cell (union, deduped)."""
    from collections import Counter
    N = len(g1_arr)
    c1 = Counter(idx_to_sym[i] for i in g1_arr)
    c2 = Counter(idx_to_sym[i] for i in g2_arr)
    # All genes that appear in either, ranked by max(freq1, freq2)
    all_genes = set(c1) | set(c2)
    ranked = sorted(all_genes, key=lambda s: max(c1[s], c2[s]), reverse=True)[:k]
    return [(s, c1[s] / N, c2[s] / N) for s in ranked]


# ── Compute cos₂ for all groups ───────────────────────────────────────────────

lecellmodel_cos1  = {}
lecellmodel_cos2  = {}
scvi_cos1   = {}
scvi_cos2   = {}
lecellmodel_genes = {}   # label → (top_gene1_list, top_gene2_list)
scvi_genes  = {}

for label, (cat, sidx) in sampled.items():
    X = adata.X[sidx]
    if sp.issparse(X): X = X.toarray()
    X_raw = adata_scvi.layers["counts"][sidx]
    if sp.issparse(X_raw): X_raw = X_raw.toarray()
    X_raw = X_raw.astype(np.float32)
    batch_int = adata_scvi.obs["_scvi_batch"].values[sidx].astype(np.int64)

    print(f"\n[{label}]")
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
cat_of = {label: cat for label, (cat, _) in sampled.items()}
n      = len(labels_ordered)
fig_h  = max(4.0, 0.55 * n + 1.5)

all_vals = [v for d in [lecellmodel_cos2, scvi_cos2] for v in d.values()]
xmin = min(v.min() for v in all_vals) - 0.03
xmax = max(v.max() for v in all_vals) + 0.03

with plt.rc_context({
    "font.family": "sans-serif", "font.size": 9,
    "axes.linewidth": 1.1,
    "xtick.major.size": 4, "ytick.major.size": 4,
    "xtick.major.width": 1.1, "ytick.major.width": 1.1,
}):
    fig = plt.figure(figsize=(12, fig_h), constrained_layout=False)
    gs  = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1, 1],
        left=0.26, right=0.97, bottom=0.14, top=0.92, wspace=0.38,
    )
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]

    for ax, (title, cos2_dict, letter) in zip(
        axes, [("LeCellModel", lecellmodel_cos2, "A"), ("scVI", scvi_cos2, "B")]
    ):
        ax.xaxis.grid(True, color="0.88", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

        for i, label in enumerate(labels_ordered):
            vals = cos2_dict[label]
            col  = COL[cat_of[label]]
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            iqr = q3 - q1
            wlo = vals[vals >= q1 - 1.5 * iqr].min()
            whi = vals[vals <= q3 + 1.5 * iqr].max()

            ax.plot([wlo, q1], [i, i], color=col, lw=1.0, zorder=2)
            ax.plot([q3, whi], [i, i], color=col, lw=1.0, zorder=2)
            ax.plot([wlo, wlo], [i-.14, i+.14], color=col, lw=1.0, zorder=2)
            ax.plot([whi, whi], [i-.14, i+.14], color=col, lw=1.0, zorder=2)
            ax.barh(i, q3 - q1, left=q1, height=0.52,
                    color=col, alpha=0.72, linewidth=0, zorder=3)
            ax.plot([med, med], [i-.26, i+.26],
                    color="white", lw=2.2, zorder=4, solid_capstyle="butt")
            jitter = rng.uniform(-0.22, 0.22, len(vals))
            ax.scatter(vals, i + jitter,
                       color=col, alpha=0.20, s=3, linewidths=0, zorder=1)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.65, n - 0.35)
        ax.set_yticks(range(n))
        ax.set_xlabel("Best 2-gene cosine similarity  $\\cos_2(x)$", fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax.text(-0.24, 1.03, letter, transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top")

    axes[0].set_yticklabels(labels_ordered, fontsize=9)
    axes[1].set_yticklabels([""] * n)

    fig.legend(
        handles=[
            Line2D([0], [0], marker="s", color="none",
                   markerfacecolor=COL[c], markersize=8, label=LABEL[c])
            for c in ["monocyte", "mdm", "profibrotic"]
        ],
        frameon=False, fontsize=9, loc="lower center",
        bbox_to_anchor=(0.59, 0.01), ncol=3,
        handletextpad=0.4, columnspacing=1.0,
    )

    out_png = os.path.join(OUT_DIR, "lecellmodel_vs_scvi_cos2_mdm.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

# ── Summary ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 96)
print(f"{'Label':<28} {'cat':>12}  "
      f"{'L cos1':>7} {'L cos2':>7} {'L Δ':>6}  │  "
      f"{'S cos1':>7} {'S cos2':>7} {'S Δ':>6}")
print("-" * 96)
for label in sorted(lecellmodel_cos2, key=lambda l: np.median(lecellmodel_cos2[l]), reverse=True):
    l1 = np.median(lecellmodel_cos1[label]); l2 = np.median(lecellmodel_cos2[label])
    s1 = np.median(scvi_cos1[label]);  s2 = np.median(scvi_cos2[label])
    print(f"{label:<28} {cat_of[label]:>12}  "
          f"{l1:>7.3f} {l2:>7.3f} {l2-l1:>+6.3f}  │  "
          f"{s1:>7.3f} {s2:>7.3f} {s2-s1:>+6.3f}")

# ── Top genes per group — LeCellModel vs scVI side by side ─────────────────────────

COL_W = 20
for label in sorted(lecellmodel_cos2, key=lambda l: np.median(lecellmodel_cos2[l]), reverse=True):
    lm = np.median(lecellmodel_cos2[label])
    sm = np.median(scvi_cos2[label])
    print(f"\n{'═'*72}")
    print(f"  {label} [{cat_of[label]}]   "
          f"LeCellModel cos₂={lm:.3f}   scVI cos₂={sm:.3f}   diff={lm-sm:+.3f}")
    print(f"{'─'*72}")
    print(f"  {'LeCellModel':<{COL_W}}  g1     g2   │  {'scVI':<{COL_W}}  g1     g2")
    print(f"  {'─'*COL_W}  ─────  ────  │  {'─'*COL_W}  ─────  ────")

    l_rows = top_genes(lecellmodel_genes[label][0], lecellmodel_genes[label][1], k=5)
    s_rows = top_genes(scvi_genes[label][0],  scvi_genes[label][1],  k=5)
    for (ls, lf1, lf2), (ss, sf1, sf2) in zip(l_rows, s_rows):
        print(f"  {ls:<{COL_W}}  {lf1:>4.0%}  {lf2:>4.0%}  │  {ss:<{COL_W}}  {sf1:>4.0%}  {sf2:>4.0%}")


print(f"\nFigure: {out_png}")

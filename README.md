# LeCellModel: Interpretable Density Estimation over the Gene Expression Manifold

## Quickstart

```bash
git clone <repo-url> lecellmodel && cd lecellmodel
export PROJECT_ROOT=$(pwd)   # data under $PROJECT_ROOT/data/, outputs under $PROJECT_ROOT/figures/

# create and activate a virtual environment of your choice, e.g.:
python -m venv .venv && source .venv/bin/activate
# or: conda create -n lecellmodel python=3.11 && conda activate lecellmodel

pip install -r requirements.txt
```

> **JAX / CUDA:** `requirements.txt` pins `jax-cuda12-*` targeting CUDA 12.x. For CUDA 11.x replace those packages with the matching `cuda11` variants from the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html).

Training uses bf16 mixed precision on a single GPU (A40 / A100 / H100). Wall-clock per 150-epoch run: ~1 h for HLCA Core and Heart v2, ~3 min for Pancreas.

## Dataset name mapping

| Paper name | `data.name=` value |
|---|---|
| HLCA Core | `lung` |
| Heart v2 | `heart_global` |
| Pancreas | `pancreas` |
| HLCA monocyte–macrophage (IPF) | `hlca_monocyte_normal_ipf` |
| HLCA lymphoid (IPF) | `hlca_lymphoid_normal_ipf` |

---

## Data access

All datasets are publicly available. Download each and run the preparation commands below.

| Paper name | Source | Path under `$PROJECT_ROOT` |
|---|---|---|
| HLCA Core | [CZ CELLxGENE](https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293) — `b351804c-293e-4aeb-9c4c-043db67f4540.h5ad` | `data/hlca_core_hvg_seurat_v3.h5ad` |
| HLCA extended (IPF subsets) | [CZ CELLxGENE](https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293) — full HLCA, saved as `FullHLCA.h5ad` | `FullHLCA_monocyte_normal_ipf.h5ad`, `FullHLCA_lymphoid_normal_ipf.h5ad` |
| Heart v2 | [heartcellatlas.org](https://www.heartcellatlas.org/) | `data/heart_global_hvg2000.h5ad` |
| Pancreas | [figshare](https://figshare.com/articles/dataset/Benchmarking_atlas-level_data_integration_in_single-cell_genomics_-_integration_task_datasets_Immune_and_pancreas_/12420968) — `human_pancreas_norm_complexBatch.h5ad` | `human_pancreas_norm_complexBatch.h5ad` |
| PBMC cytokine panel | [Parse Biosciences](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/) / [CellFlow](https://cellflow.readthedocs.io/en/stable/user/genapi/cellflow.datasets.pbmc_cytokines.html) | `data/pbmc_cytokines/pbmc_cytokines.h5ad` |

```bash
# HLCA Core
python scripts/prepare_atlas.py \
    --src /path/to/b351804c-293e-4aeb-9c4c-043db67f4540.h5ad \
    --hvg-list hvg_lists/hvg_2000_lung.txt \
    --out $PROJECT_ROOT/data/hlca_core_hvg_seurat_v3.h5ad \
    --batch-key dataset --cell-type-key cell_type

# Heart v2
python scripts/prepare_atlas.py \
    --src /path/to/heart_global_raw.h5ad \
    --hvg-list hvg_lists/hvg_2000_heart_global.txt \
    --out $PROJECT_ROOT/data/heart_global_hvg2000.h5ad \
    --batch-key batch --cell-type-key cell_type

# HLCA IPF subsets
python scripts/subset_hlca.py \
    --src $PROJECT_ROOT/FullHLCA.h5ad \
    --out-mono $PROJECT_ROOT/FullHLCA_monocyte_normal_ipf.h5ad \
    --out-lymph $PROJECT_ROOT/FullHLCA_lymphoid_normal_ipf.h5ad

# Pancreas — place downloaded file directly at:
#   $PROJECT_ROOT/human_pancreas_norm_complexBatch.h5ad

# PBMC panel — place downloaded file at:
#   $PROJECT_ROOT/data/pbmc_cytokines/pbmc_cytokines.h5ad
```

HVG lists and gene-mapping CSVs (`mapped_genes.csv`, `HLCA_reference_model_gene_order_ids_and_symbols.csv`) are bundled in the repo.

---

## Reproducing paper results

Config values are overridden with `-o section.key=value` (all keys in `src/config.py`). `model.embedding_dim` is the encoder output d (default 256) and `model.latent_dim` is the projector output k (default 128, used for the scIB benchmarks; the IPF and cytokine runs set 256).

### Table 1, Tables 8–10 — scIB integration benchmarks (configuration: Table 4)

Train LeCellModel on each dataset × 4 seeds (42, 1, 2, 3). Seed 42 writes to `$PROJECT_ROOT/figures/<dataset>`; for seeds 1–3 add `-o system.seed=<S> -o system.save_dir=$PROJECT_ROOT/figures/<dataset>_seed<S>` and use that directory in the baseline and scIB steps below. Table 1 reports the mean ± std of each score over the four seeds.

```bash
# HLCA Core — seed 42
python src/train.py -o data.name=lung -o system.seed=42 \
  -o train.batch_size=1024 -o train.lambda_reg=0.5 \
  -o augmentation.n_global_views=1 -o augmentation.global_mask_ratio=0.0 \
  -o augmentation.local_mask_ratio=0.6 -o augmentation.n_local_views=6 \
  -o adversary.weight=0.5 -o adversary.lambda_progress_factor=1.8 \
  -o adversary.spectral_norm=True -o adversary.label_smoothing=0.1 \
  -o augmentation.skip_poisson_resampling=True \
  -o displacement.enabled=True -o displacement.weight=2.0 \
  -o displacement.scale_by_gene_std=True -o displacement.dynamic_sigma=1.0

# Heart v2
python src/train.py -o data.name=heart_global -o system.seed=42 \
  -o train.batch_size=1024 -o train.lambda_reg=0.5 \
  -o augmentation.n_global_views=1 -o augmentation.global_mask_ratio=0.0 \
  -o augmentation.local_mask_ratio=0.6 -o augmentation.n_local_views=6 \
  -o adversary.weight=0.5 -o adversary.lambda_progress_factor=1.8 \
  -o adversary.spectral_norm=True -o adversary.label_smoothing=0.1 \
  -o augmentation.skip_poisson_resampling=True \
  -o displacement.enabled=True -o displacement.weight=2.0 \
  -o displacement.scale_by_gene_std=True -o displacement.dynamic_sigma=1.0

# Pancreas (~3 min)
python src/train.py -o data.name=pancreas -o system.seed=42 \
  -o train.batch_size=512 -o train.lambda_reg=0.5 \
  -o augmentation.n_global_views=1 -o augmentation.global_mask_ratio=0.0 \
  -o augmentation.local_mask_ratio=0.6 -o augmentation.n_local_views=6 \
  -o adversary.weight=1.0 -o adversary.lambda_progress_factor=1.5 \
  -o adversary.spectral_norm=True -o adversary.label_smoothing=0.1 \
  -o displacement.enabled=True -o displacement.weight=2.0 \
  -o displacement.scale_by_gene_std=True -o displacement.dynamic_sigma=1.0

# Baselines (PCA, Harmony, Scanorama, scVI), merged with the LeCellModel embedding
python scripts/compute_lung_baselines.py --save-dir $PROJECT_ROOT/figures/lung
python scripts/compute_heart_global_baselines.py --save-dir $PROJECT_ROOT/figures/heart_global
python scripts/compute_pancreas_baselines.py --save-dir $PROJECT_ROOT/figures/pancreas

# scIB on all embeddings of one run (repeat per dataset and seed directory)
python src/scib_benchmark_runner.py --dataset lung \
    --file $PROJECT_ROOT/figures/lung/adata_with_baselines_final.h5ad \
    --out-dir $PROJECT_ROOT/figures/lung
```

---

## Running scIB metrics

`src/scib_benchmark_runner.py` evaluates embeddings for a given dataset. By default it resolves file and output paths from built-in dataset configs; override any of them with explicit flags.

```bash
# default paths
python src/scib_benchmark_runner.py --dataset lung

# supply your own paths
python src/scib_benchmark_runner.py --dataset lung \
    --file /your/path/adata.h5ad \
    --out-dir /your/output/dir \
    --embedding-keys X_scjepa_proj,X_scvi \
    --batch-key batch --label-key cell_type --seed 42
```

---

### Cytokine rare-state detection

The four paper pairs are:

| Cytokine | Cell type | Tag |
|---|---|---|
| IL-10 | CD16 Mono | `il10_cd16` |
| IL-10 | CD14 Mono | `il10_cd14` |
| IL-4 | CD14 Mono | `il4_cd14` |
| IL-4 | CD16 Mono | `il4_cd16` |

```bash
# Run all four pairs at all fractions
python scripts/trainset_contamination_benchmark.py --run-all

# Three seeds, as used for the cross-seed summaries below (writes <root>/<tag>/seed_<N>)
for s in 1 2 3; do
  python scripts/trainset_contamination_benchmark.py --run-all --seed $s \
    --output-dir $PROJECT_ROOT/figures/trainset_contamination_multiseed
done

# Or run a single pair
python scripts/trainset_contamination_benchmark.py \
    --cytokine IL-10 --cell-type "CD16 Mono" \
    --fracs 0.01 0.03 0.05 0.10 \
    --output-dir $PROJECT_ROOT/figures/trainset_contamination/il10_cd16
```

`--run-all` sets the adversary progress factor per pair (1.4 for CD14 pairs). A single CD14 pair needs `--adversary-lambda-progress-factor 1.4` passed explicitly.

Config for all contamination runs (see Appendix J):

| Parameter | Value |
|---|---|
| `train.lambda_reg` | 0.35 |
| `adversary.weight` | 0.4 |
| `adversary.lambda_progress_factor` | 1.0 (CD16 pairs); 1.4 (CD14 pairs)
| `adversary.warmup_epochs` | 5 |
| `augmentation.n_global_views` / `n_local_views` | 2 / 6 |
| `augmentation.global_mask_ratio` / `local_mask_ratio` | 0.5 / 0.7 |
| `model.latent_dim` | 256 |
| `train.batch_size` | 1024 |
| Batch key (adversary) | `donor` |
| Poisson resampling | on |
| Displacement | off |

### Figure 4 — IPF rare-program discovery

```bash
# Step 1: train on each IPF cohort
python src/train.py -o data.name=hlca_monocyte_normal_ipf -o system.seed=42 \
  -o train.batch_size=1024 -o train.lambda_reg=0.5 \
  -o augmentation.n_global_views=2 -o augmentation.global_mask_ratio=0.5 \
  -o augmentation.local_mask_ratio=0.7 -o augmentation.n_local_views=6 \
  -o adversary.weight=0.7 -o adversary.lambda_progress_factor=1.6 \
  -o adversary.spectral_norm=True -o adversary.label_smoothing=0.1 \
  -o model.latent_dim=256 -o data.input_dim=3000

python src/train.py -o data.name=hlca_lymphoid_normal_ipf -o system.seed=42 \
  -o train.batch_size=1024 -o train.lambda_reg=0.5 \
  -o augmentation.n_global_views=2 -o augmentation.global_mask_ratio=0.5 \
  -o augmentation.local_mask_ratio=0.7 -o augmentation.n_local_views=6 \
  -o adversary.weight=0.5 -o adversary.lambda_progress_factor=1.6 \
  -o adversary.spectral_norm=True -o adversary.label_smoothing=0.1 \
  -o model.latent_dim=256 -o data.input_dim=3000

# Step 2: compute JEPA scores
python scripts/compute_jepa_scores.py \
  --adata $PROJECT_ROOT/figures/hlca_monocyte_normal_ipf/adata_with_embeddings_clean.h5ad \
  --model $PROJECT_ROOT/figures/hlca_monocyte_normal_ipf/scjepa_model_clean.pt \
  --batch-size 2048 --device cuda

python scripts/compute_jepa_scores.py \
  --adata $PROJECT_ROOT/figures/hlca_lymphoid_normal_ipf/adata_with_embeddings_clean.h5ad \
  --model $PROJECT_ROOT/figures/hlca_lymphoid_normal_ipf/scjepa_model_clean.pt \
  --batch-size 2048 --device cuda

# Step 3: cluster selection
python scripts/gradient_analysis.py mdm
python scripts/gradient_analysis.py cd4

# Step 4: bivariate Moran's I
python scripts/bivariate_morans.py \
  --adata $PROJECT_ROOT/figures/hlca_monocyte_normal_ipf/adata_with_embeddings_clean.h5ad \
  --cell-type "Monocyte-derived Mph" --cluster-method upgma --module-top-genes 100 \
  --output-dir $PROJECT_ROOT/figures/hlca_monocyte_normal_ipf/ \
  --module-mode jepa_coupling \
  --condition-col disease --condition-val "pulmonary fibrosis" --condition-label IPF \
  --jepa-transform logistic

python scripts/bivariate_morans.py \
  --adata $PROJECT_ROOT/figures/hlca_lymphoid_normal_ipf/adata_with_embeddings_clean.h5ad \
  --cell-type "CD4 T cells" --cluster-method upgma --module-top-genes 100 \
  --output-dir $PROJECT_ROOT/figures/hlca_lymphoid_normal_ipf/ \
  --module-mode jepa_coupling \
  --condition-col disease --condition-val "pulmonary fibrosis" --condition-label IPF \
  --jepa-transform logistic

# Step 5: gradient attribution
python scripts/jepa_gradient_attribution.py mdm
python scripts/jepa_gradient_attribution.py cd4

# Step 6: figure panels
python scripts/make_rare_program_figure.py
```

### Section 4 — Predictive selectivity

```bash
# Train scVI baselines for IPF cohorts
python scripts/run_scvi_scripts/run_scvi_hlca_monocyte.py
python scripts/run_scvi_scripts/run_scvi_hlca_lymphoid.py

# Gene-concentration comparison
python scripts/monocyte_gene_concentration.py
python scripts/lymphoid_gene_concentration.py
```

### App. ? — JEPA-SCORE stability across seeds and augmentations

Retrain each IPF cohort with the Figure 4 command, changing one factor at a time, score each run with `compute_jepa_scores.py`, and compare the per-cell rankings with `ipf_seed_stability_report.py`. It writes one JSON with pairwise Spearman correlations, rare-tail overlap, where the cells that change tail membership land in the other run, and leave-one-out consensus recovery.

- **Seeds:** add `-o system.seed=<s> -o system.save_dir=$PROJECT_ROOT/figures/ipf_multiseed/<cohort>/seed_<s>` for s = 1, 2, 3. Seed 42 is the Figure 4 run.
- **Mask rates:** seed 42 with `-o augmentation.global_mask_ratio=0.2 -o augmentation.local_mask_ratio=0.6`, and with `0.1` / `0.4`.
- **Poisson resampling off:** seed 42 with `-o augmentation.skip_poisson_resampling=True`.

```bash
# seeds (cohort: lymphoid or monocyte)
python scripts/ipf_seed_stability_report.py --cohort lymphoid \
  --base $PROJECT_ROOT/figures/ipf_multiseed \
  --extra-run 42:$PROJECT_ROOT/figures/hlca_lymphoid_normal_ipf/adata_with_embeddings_clean.h5ad \
  --out $PROJECT_ROOT/figures/stability_reports/lymphoid_seeds.json

# augmentation arms: label each run with an integer and pass it via --extra-run
python scripts/ipf_seed_stability_report.py --cohort lymphoid --seeds 507 \
  --extra-run 507:<mask 0.5/0.7 run>/adata_with_embeddings_clean.h5ad \
              206:<mask 0.2/0.6 run>/adata_with_embeddings_clean.h5ad \
              104:<mask 0.1/0.4 run>/adata_with_embeddings_clean.h5ad \
  --out $PROJECT_ROOT/figures/stability_reports/lymphoid_masks.json
```

### Table ?, §3.3 — Same-embedding baselines for rare-state detection

`trainset_contamination_benchmark.py` (above) also scores kNN density, Mahalanobis distance and isolation forest in LeCellModel's own projection space (`jepa_knn`, `jepa_mahal`, `jepa_iforest` in each `results.json`), so these baselines use the same cells and the same embedding as JEPA-SCORE. The reported values are means over the three-seed runs above.

### App. ? — Gradient attribution against known pathway targets and DE

**Cytokine panel.** On a contamination run saved at f = 5%, rank genes by the input × gradient of the JEPA score on the stimulated cells, next to a Wilcoxon DE ranking (stimulated vs control):

```bash
python scripts/stim_gene_attribution.py \
  --run-dir $PROJECT_ROOT/figures/trainset_contamination_multiseed/il10_cd16/seed_1
```

The script takes no pathway list. The pathway check is the `rank` of the known STAT3 (IL-10) and STAT6 (IL-4) targets, e.g. F13A1, ALOX15, MARCO, CD163 and CCL18, in the gradient-ranked CSV, compared with their rank in the DE CSV written next to it.

**Disease programs.** After Figure 4 steps 3 and 5, compare the gradient ranking of each low-score cluster with a Wilcoxon DE of the cluster against the rest of its cell type:

```bash
python scripts/program_gradient_vs_de.py cd4   # CD177+ Treg program
python scripts/program_gradient_vs_de.py mdm   # profibrotic macrophage program
```

### App. ? — SIGReg vs VICReg

Swap the regularizer with `-o train.reg_type=vicreg`.

- **scIB:** HLCA Core command with `-o train.reg_type=vicreg -o train.lambda_reg=2.0`, seeds 42, 1 and 2.
- **Rare-state detection:** `trainset_contamination_benchmark.py --reg-type vicreg --lambda-reg 1.0`.
- **CD177+ Treg percentile:** lymphoid Figure 4 command with `-o train.reg_type=vicreg -o train.lambda_reg=1.0 -o adversary.lambda_progress_factor=1.0 -o system.seed=1`.

Compare the CD177+ Treg percentile with SIGReg at the same seed:

```bash
python scripts/treg_cd177_jepa_percentile.py \
  --adata-a <vicreg lymphoid run>/adata_with_embeddings_clean.h5ad \
  --adata-b $PROJECT_ROOT/figures/ipf_multiseed/lymphoid/seed_1/adata_with_embeddings_clean.h5ad
```

### App. ? — Jacobian score on an scVI encoder

Applies the same Jacobian log-volume score to scVI's encoder, on the same cytokine pairs:

```bash
python scripts/scvi_jacobian_score.py --run-all --frac 0.05
```

### §? — Score vs cell-type abundance

`compute_jepa_scores.py` reports the Spearman correlation between mean JEPA score and log cell-type frequency. Run it on the Heart v2 model.

---

## Reproducing ablations

Add the relevant `-o` overrides to any dataset command above.

**No-displacement**:
```bash
-o displacement.enabled=False -o train.lambda_reg=0.4 \
-o adversary.lambda_progress_factor=1.6   # HLCA Core / Heart v2; use 1.3 for Pancreas
# Pancreas additionally: -o adversary.weight=0.8
```

**No-adversary**:
```bash
-o adversary.enabled=False
```

**Alternative view regime**:
```bash
-o augmentation.n_global_views=2 -o augmentation.global_mask_ratio=0.5 \
-o augmentation.local_mask_ratio=0.7
```

---

## Not included

- scGPT, UCE and GeneJEPA embeddings were produced with their official pipelines; versions, checkpoints and settings are in App. ?.
- The heart negative control is described in App. ?; its code is not included.

---

## License

Code: MIT License (see `LICENSE`). External datasets: HLCA and Heart Cell Atlas v2 are CC BY 4.0; the Pancreas benchmark is distributed via figshare from public GEO data (no formal CC license); the Parse Biosciences PBMC panel is CC BY-NC 4.0 (non-commercial use). Dependencies: see `requirements.txt`.

> **Note:** On some CPU architectures, Scanorama may crash with an illegal-instruction signal. Setting `export OPENBLAS_CORETYPE=NEHALEM` before running baseline scripts can resolve this.

---

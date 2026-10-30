"""
Training pipeline for scJEPA.

Three layers, lowest to highest:
  - ``train_step`` / ``train_from_source``  — the inner loop.
  - ``fit(model, adata, cfg, ...)``         — reusable training core (Accelerator,
                                               optimizer, scheduler, dataloaders).
  - ``run_experiment(cfg)``                 — the CLI workflow: load_dataset → build_model
                                               → fit → save embeddings.
"""

import math
import os

# WANDB_API_KEY should be set in the environment (e.g. via ~/.bashrc or a .env file)

import numpy as np
import torch
import torch.optim as optim
import wandb
from accelerate import Accelerator
from torch.optim.lr_scheduler import OneCycleLR

from config import BATCH_KEY, ExperimentConfig, DoAdversaryAgainst
from data_source import BatchSource
from dataset import load_dataset, split_adata_by_donor
from model import ScJEPA, BatchAdversary, ConditionalBatchAdversary, build_model
from loss import joined_loss, adversary_loss
from augmentations import ViewGenerator
from utils import (
    set_seed,
    evaluate_and_save,
    compute_fast_scib_metrics,
    track_projection_norms,
)

# =============================================================================
# Training Components
# =============================================================================


def create_adversary(cfg):
    """Create batch adversary if enabled."""
    if cfg.adversary.enabled and cfg.model.num_batches > 1:
        if cfg.adversary.conditional and cfg.adversary.num_cell_types > 1:
            print(
                f"Conditional batch adversary enabled: {cfg.model.num_batches} batches, "
                f"{cfg.adversary.num_cell_types} cell types"
            )
            return ConditionalBatchAdversary(
                input_dim=cfg.model.embedding_dim,
                num_batches=cfg.model.num_batches,
                num_cell_types=cfg.adversary.num_cell_types,
                spectral_norm=cfg.adversary.spectral_norm,
            )
        else:
            print(f"Batch adversary enabled: {cfg.model.num_batches} batches")
            return BatchAdversary(
                input_dim=cfg.model.embedding_dim,
                num_batches=cfg.model.num_batches,
                spectral_norm=cfg.adversary.spectral_norm,
            )
    if cfg.adversary.enabled:
        print("Adversary disabled: single batch dataset")
    return None


def create_optimizer(model, adversary, cfg, disp_predictor=None):
    # Model parameters only (adversary excluded when using separate optimizer)
    decay = []
    no_decay = []

    for _, param in model.named_parameters():
        if param.ndim == 1:  # LayerNorm weight/bias, bias terms
            no_decay.append(param)
        else:
            decay.append(param)

    # Displacement predictor params in same optimizer as model
    if disp_predictor is not None:
        for _, param in disp_predictor.named_parameters():
            if param.ndim == 1:
                no_decay.append(param)
            else:
                decay.append(param)

    use_separate = adversary is not None and cfg.adversary.separate_optimizer

    if adversary and not use_separate:
        # Shared optimizer: adversary params included in same AdamW (legacy behavior)
        for _, param in adversary.named_parameters():
            if param.ndim == 1:
                no_decay.append(param)
            else:
                decay.append(param)

    optimizer_kwargs = {}
    if cfg.train.use_fused_adamw and torch.cuda.is_available():
        optimizer_kwargs["fused"] = True

    try:
        optimizer = optim.AdamW(
            [
                {"params": decay, "weight_decay": cfg.train.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=cfg.train.lr,
            **optimizer_kwargs,
        )
    except TypeError:
        optimizer = optim.AdamW(
            [
                {"params": decay, "weight_decay": cfg.train.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=cfg.train.lr,
        )

    # Separate adversary optimizer (prevents Adam state pollution from opposing objectives)
    adv_optimizer = None
    if use_separate:
        adv_lr = cfg.train.lr * cfg.adversary.adv_lr_factor
        try:
            adv_optimizer = optim.AdamW(
                adversary.parameters(), lr=adv_lr,
                weight_decay=cfg.train.weight_decay, **optimizer_kwargs,
            )
        except TypeError:
            adv_optimizer = optim.AdamW(
                adversary.parameters(), lr=adv_lr,
                weight_decay=cfg.train.weight_decay,
            )
        print(f"  Separate adversary optimizer: lr={adv_lr:.2e} ({cfg.adversary.adv_lr_factor}× model lr)")

    return optimizer, adv_optimizer



def create_scheduler(optimizer, cfg, steps_per_epoch):
    """Create OneCycleLR scheduler."""
    total_steps = cfg.train.epochs * steps_per_epoch
    # Clamp warmup so the cosine phase always has at least 1 step.
    # Without this, warmup_epochs >= epochs (e.g. short debug runs) causes
    # pct_start=1.0 → OneCycleLR divides by zero in the cosine phase.
    effective_warmup = min(cfg.train.warmup_epochs, max(0, cfg.train.epochs - 1))
    pct_start = effective_warmup / max(1, cfg.train.epochs)
    return OneCycleLR(
        optimizer,
        max_lr=cfg.train.lr,
        total_steps=total_steps,
        pct_start=pct_start,
    )



def compute_adversary_loss(adversary, centers, batch_ids, cell_type_ids, adv_lambda, cfg):
    """Compute adversary loss if enabled."""
    if adversary is None or adv_lambda <= 0:
        return torch.tensor(0.0, device=cfg.system.device), None
    return adversary_loss(adversary, centers, batch_ids, cell_type_ids, adv_lambda,
                          label_smoothing=cfg.adversary.label_smoothing)


def get_adversary_inputs(a_reps, n_global, batch_ids, cell_type_ids, cfg):
    """Get representations to feed to adversary based on config.

    Args:
        a_reps: (n_total, B, latent) all view representations
        n_global: number of global views
        batch_ids: (B,) batch ids for each sample
        cell_type_ids: (B,) cell type ids for each sample, or None
        cfg: ExperimentConfig
    Returns:
        reps_for_adv: (M, latent) representations to feed to adversary
        batch_ids_for_adv: (M,) batch ids for each representation
        cell_type_ids_for_adv: (M,) cell type ids, or None
    """
    cell_type_ids_for_adv = None

    if cfg.adversary.do_against == DoAdversaryAgainst.ALL_VIEWS:
        reps_for_adv = a_reps.reshape(-1, a_reps.shape[-1])  # (n_total*B, latent)
        batch_ids_for_adv = batch_ids.view(-1).repeat(a_reps.shape[0])  # (n_total*B,)
        if cell_type_ids is not None:
            cell_type_ids_for_adv = cell_type_ids.view(-1).repeat(a_reps.shape[0])
    elif cfg.adversary.do_against == DoAdversaryAgainst.GLOBAL_VIEWS_ONLY:
        reps_for_adv = a_reps[:n_global].reshape(
            -1, a_reps.shape[-1]
        )  # (n_global*B, latent)
        batch_ids_for_adv = batch_ids.view(-1).repeat(n_global)  # (n_global*B,)
        if cell_type_ids is not None:
            cell_type_ids_for_adv = cell_type_ids.view(-1).repeat(n_global)
    elif cfg.adversary.do_against == DoAdversaryAgainst.CENTER_ONLY:
        reps_for_adv = a_reps[:n_global].mean(dim=0)  # (B, latent)
        batch_ids_for_adv = batch_ids  # (B,)
        cell_type_ids_for_adv = cell_type_ids  # (B,) or None
    else:
        raise ValueError(f"Unknown adversary target: {cfg.adversary.do_against}")
    return reps_for_adv, batch_ids_for_adv, cell_type_ids_for_adv


# =============================================================================
# Periodic Evaluation
# =============================================================================


def create_eval_subset_indices(adata, subset_size: int, seed: int = 42) -> np.ndarray:
    """Create fixed random indices for evaluation subset.
    
    Args:
        adata: AnnData object
        subset_size: Number of samples to include in subset
        seed: Random seed for reproducibility
        
    Returns:
        Array of indices for the fixed subset
    """
    np.random.seed(seed)
    n_total = adata.n_obs
    subset_size = min(subset_size, n_total)
    indices = np.random.choice(n_total, size=subset_size, replace=False)
    return np.sort(indices)


# =============================================================================
# Training Loop
# =============================================================================


def train_step(
    model,
    X_batch,
    batch_ids,
    cell_type_ids,
    view_gen,
    optimizer,
    scheduler,
    cfg,
    adversary,
    adv_lambda,
    global_step,
    accelerator,
    adv_optimizer=None,
    do_log_conflict=False,
    disp_context=None,
):
    """Single training step."""
    B, D = X_batch.shape

    # 1. Generate views (no grad needed for augmentation)
    with torch.no_grad():
        with accelerator.autocast():
            all_views, n_global, n_total = view_gen(X_batch, batch_ids=batch_ids)

    optimizer.zero_grad(set_to_none=True)
    if adv_optimizer is not None:
        adv_optimizer.zero_grad(set_to_none=True)

    with accelerator.autocast():
        # 2. Forward pass: (B, n_views, D) -> (B*n_views, D)
        all_reps, all_projs = model(all_views.reshape(-1, D), n_global=n_global, n_total=n_total)

        # Reshape: (B*n_views, hidden) -> (B, n_views, hidden) -> (n_views, B, hidden)
        a_projs = all_projs.view(B, n_total, -1).permute(1, 0, 2)
        a_reps = all_reps.view(B, n_total, -1).permute(1, 0, 2)

        centers_proj = a_projs[:n_global].mean(dim=0)

        # JEPA loss with SIGReg / VICReg regularization
        loss, pred_loss, reg_loss = joined_loss(
            a_projs, centers_proj, global_step, cfg.train.lambda_reg,
            reg_type=cfg.train.reg_type,
            var_coeff=cfg.train.vicreg_var_coeff,
            cov_coeff=cfg.train.vicreg_cov_coeff,
        )
        if cfg.adversary.proj_or_rep == "proj":
            reps_for_adv_source = a_projs
        else:
            reps_for_adv_source = a_reps

        # Adversary loss is done against each global view representation
        reps_for_adv, batch_ids_for_adv, cell_type_ids_for_adv = get_adversary_inputs(
            reps_for_adv_source, n_global, batch_ids, cell_type_ids, cfg
        )

        adv_loss, batch_logits = compute_adversary_loss(
            adversary, reps_for_adv, batch_ids_for_adv, cell_type_ids_for_adv, adv_lambda, cfg
        )

    adv_accuracy = 0.0
    if adversary and adv_lambda > 0 and batch_logits is not None:
        with torch.no_grad():
            preds = batch_logits.argmax(dim=1)
            adv_accuracy = (preds == batch_ids_for_adv).float().mean() * 100.0

    # Gradient conflict diagnostic: cosine similarity between JEPA and adversary gradients
    # w.r.t. encoder representations. Negative = they oppose each other.
    grad_cos_sim = 0.0
    grad_conflict_frac = 0.0
    if do_log_conflict and adversary and adv_lambda > 0:
        g_jepa = torch.autograd.grad(loss, all_reps, retain_graph=True, allow_unused=True)[0]
        g_adv  = torch.autograd.grad(cfg.adversary.weight * adv_loss, all_reps, retain_graph=True, allow_unused=True)[0]
        if g_jepa is not None and g_adv is not None:
            gj = g_jepa.float().flatten()
            ga = g_adv.float().flatten()
            grad_cos_sim = (gj * ga).sum() / (gj.norm() * ga.norm() + 1e-8)
            grad_cos_sim = grad_cos_sim.item()
            # per-sample conflict: fraction of cells where gradients oppose
            gj_s = g_jepa.float().view(g_jepa.shape[0], -1)
            ga_s = g_adv.float().view(g_adv.shape[0], -1)
            grad_conflict_frac = ((gj_s * ga_s).sum(dim=-1) < 0).float().mean().item()

    loss = loss + cfg.adversary.weight * adv_loss

    # Displacement prediction loss
    disp_metrics = {}
    if disp_context is not None and disp_context["lambda"] > 0:
        from displacement import compute_displacement_loss
        unwrapped = accelerator.unwrap_model(model)
        with accelerator.autocast():
            disp_result = compute_displacement_loss(
                encoder=unwrapped.encoder,
                projector=unwrapped.projector,
                x_raw=X_batch,
                predictor=disp_context["predictor"],
                cfg=cfg.displacement,
            )
        loss = loss + disp_context["lambda"] * disp_result["loss"]
        disp_metrics = {k: v for k, v in disp_result.items() if k != "loss"}

    # Backward
    accelerator.backward(loss)
    accelerator.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
    if adversary:
        accelerator.clip_grad_norm_(adversary.parameters(), cfg.train.grad_clip_norm)
    if disp_context is not None and disp_context.get("predictor") is not None:
        accelerator.clip_grad_norm_(disp_context["predictor"].parameters(), cfg.train.grad_clip_norm)
    optimizer.step()
    if adv_optimizer is not None:
        adv_optimizer.step()
    scheduler.step()

    step_result = {
        "loss": loss.item(),
        "pred": pred_loss.item(),
        "reg": reg_loss.item(),
        "adv": adv_loss.item(),
        "adv_acc": float(adv_accuracy),
        "grad_cos_sim": grad_cos_sim,
        "grad_conflict_frac": grad_conflict_frac,
    }
    for k, v in disp_metrics.items():
        step_result[f"disp/{k}"] = v
    return step_result



def _get_adv_lambda(epoch, cfg):
    """Compute adversary lambda with warmup.

    Schedules (cfg.adversary.lambda_schedule):
      "linear"  (default): min(1, progress * lambda_progress_factor)
                           λ=1 reached at epoch total/lambda_progress_factor (~ep107 for factor=1.4)
      "sigmoid":           1 / (1 + exp(-10*(progress-0.5)))
                           ~60 epochs near-zero → rapid ramp ep60-90 → ~60 epochs at full λ
    """
    if epoch < cfg.adversary.warmup_epochs:
        return 0.0
    progress = (epoch - cfg.adversary.warmup_epochs) / max(
        1, cfg.train.epochs - cfg.adversary.warmup_epochs
    )
    if cfg.adversary.lambda_schedule == "sigmoid":
        return 1.0 / (1.0 + math.exp(-10 * (progress - 0.5)))
    return min(1.0, progress * cfg.adversary.lambda_progress_factor)


@torch.no_grad()
def run_val_epoch(model, val_source, val_view_gens, cfg, accelerator, val_seed):
    """Validation pass: fixed augmentation, no grad, model.eval().

    Returns dict of averaged pred losses keyed by aug strength (weak/med/hard).
    Uses a fixed seed each call so curves are stable and comparable across runs.
    """
    model.eval()
    totals = {name: 0.0 for name in val_view_gens}
    counts = {name: 0 for name in val_view_gens}

    # Collect both reps and projs from "med" aug pass for batch mixing metrics
    reps_list  = []
    projs_list = []
    batch_ids_list = []

    torch.manual_seed(val_seed)  # reset each time → identical aug every epoch

    for X_batch, batch_ids, _ in val_source:
        B, D = X_batch.shape
        for name, vg in val_view_gens.items():
            with accelerator.autocast():
                all_views, n_global, n_total = vg(X_batch)
                all_reps, all_projs = model(
                    all_views.reshape(-1, D), n_global=n_global, n_total=n_total
                )
                a_reps  = all_reps.view(B, n_total, -1).permute(1, 0, 2)
                a_projs = all_projs.view(B, n_total, -1).permute(1, 0, 2)
                centers_proj = a_projs[:n_global].mean(dim=0)
                _, pred_loss, _ = joined_loss(
                    a_projs, centers_proj, 0, cfg.train.lambda_reg,
                    reg_type=cfg.train.reg_type,
                    var_coeff=cfg.train.vicreg_var_coeff,
                    cov_coeff=cfg.train.vicreg_cov_coeff,
                )
            totals[name] += pred_loss.item()
            counts[name] += 1

            if name == "med":
                centers_rep = a_reps[:n_global].mean(dim=0)
                reps_list.append(centers_rep.float().cpu())
                projs_list.append(centers_proj.float().cpu())
                batch_ids_list.append(batch_ids.cpu())

    results = {
        f"val_pred_{name}": totals[name] / max(1, counts[name])
        for name in val_view_gens
    }

    # Batch mixing metrics on rep and proj (med aug pass only)
    # val_knn_batch_{rep,proj}: 1.0 = random mixing (ideal), >1.0 = batch-clustered
    # val_sil_batch_{rep,proj}: lower = batches more mixed
    # rep = adversary target; proj = final embedding used downstream
    if reps_list:
        from sklearn.metrics import silhouette_score
        from sklearn.neighbors import NearestNeighbors

        reps  = torch.cat(reps_list,  dim=0).numpy()
        projs = torch.cat(projs_list, dim=0).numpy()
        bids  = torch.cat(batch_ids_list, dim=0).numpy()

        if len(np.unique(bids)) > 1:
            n = min(len(reps), 2000)
            rng = np.random.default_rng(val_seed)
            idx = rng.choice(len(reps), n, replace=False)
            bids_s = bids[idx]
            expected = float(np.sum([(bids_s == b).mean() ** 2 for b in np.unique(bids_s)]))
            k = min(15, n - 1)

            def _knn_batch(emb):
                nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(emb)
                _, neighbors = nn.kneighbors(emb)
                same = (bids_s[neighbors[:, 1:]] == bids_s[:, None]).mean()
                return float(same / expected) if expected > 0 else 1.0

            reps_s  = reps[idx]
            projs_s = projs[idx]
            results["val_sil_batch_rep"]  = float(silhouette_score(reps_s,  bids_s))
            results["val_sil_batch_proj"] = float(silhouette_score(projs_s, bids_s))
            results["val_knn_batch_rep"]  = _knn_batch(reps_s)
            results["val_knn_batch_proj"] = _knn_batch(projs_s)

    return results


def train_from_source(
    model,
    batch_source: BatchSource,
    view_gen,
    optimizer,
    scheduler,
    cfg,
    adversary=None,
    adv_optimizer=None,
    wandb_run=None,
    accelerator=None,
    adata=None,
    eval_indices=None,
    val_source=None,
    val_view_gens=None,
    disp_context=None,
):
    if accelerator is None:
        raise ValueError("Accelerator must be provided.")

    print("Starting training (unified batch source)...")

    global_step = 0
    for epoch in range(cfg.train.epochs):
        model.train()
        if adversary:
            adversary.train()
        if disp_context is not None and disp_context.get("predictor") is not None:
            disp_context["predictor"].train()
        metrics = {"loss": 0, "pred": 0, "reg": 0, "adv": 0, "adv_acc": 0,
                   "grad_cos_sim": 0, "grad_conflict_frac": 0}
        if disp_context is not None:
            for dk in ["disp/module_loss", "disp/module_cos", "disp/module_mag"]:
                metrics[dk] = 0
        adv_lambda = _get_adv_lambda(epoch, cfg)

        # Displacement warmup
        if disp_context is not None:
            if epoch < cfg.displacement.warmup_epochs:
                disp_context["lambda"] = 0.0
            else:
                progress = (epoch - cfg.displacement.warmup_epochs) / max(
                    1, cfg.train.epochs - cfg.displacement.warmup_epochs
                )
                disp_context["lambda"] = min(1.0, progress * 1.4) * cfg.displacement.weight

        is_log_epoch = (epoch % cfg.train.log_interval == 0)

        for X_batch, batch_ids, cell_type_ids in batch_source:
            step_metrics = train_step(
                model,
                X_batch,
                batch_ids,
                cell_type_ids,
                view_gen,
                optimizer,
                scheduler,
                cfg,
                adversary,
                adv_lambda,
                global_step,
                accelerator,
                adv_optimizer=adv_optimizer,
                do_log_conflict=is_log_epoch,
                disp_context=disp_context,
            )
            for k, v in step_metrics.items():
                metrics[k] += v
            global_step += 1

        if wandb_run is not None:
            wandb_run.log(
                {k: v / len(batch_source) for k, v in metrics.items()}, step=epoch
            )

        if epoch % cfg.train.log_interval == 0:
            m = {k: v / len(batch_source) for k, v in metrics.items()}
            log = (
                f"Epoch {epoch}/{cfg.train.epochs}: "
                f"Loss={m['loss']:.4f} | Pred={m['pred']:.4f} | Reg={m['reg']:.4f}"
            )
            if adversary:
                log += (
                    f" | Adv={m['adv']:.4f} (λ={adv_lambda:.2f}), {m['adv_acc']:.2f}%"
                    f" vs Random {100 / cfg.model.num_batches:.2f}%"
                )
                if m['grad_cos_sim'] != 0.0:
                    log += (
                        f" | GradConflict: cos={m['grad_cos_sim']:.3f}"
                        f" frac={m['grad_conflict_frac']:.2%}"
                    )
            if disp_context is not None and disp_context.get("lambda", 0) > 0:
                disp_l = disp_context["lambda"]
                m_cos = m.get("disp/module_cos", 0)
                m_loss = m.get("disp/module_loss", 0)
                log += f" | Disp(λ={disp_l:.2f}): cos={m_cos:.3f} L={m_loss:.3f}"
            print(log)

        # Periodic evaluation with fast scib metrics
        if eval_indices is not None and adata is not None and cfg.train.eval_interval > 0 and (epoch + 1) % cfg.train.eval_interval == 0:
            scib_metrics = compute_fast_scib_metrics(
                model=model,
                adata=adata,
                eval_indices=eval_indices,
                cfg=cfg,
                accelerator=accelerator,
            )
            print(f"  📊 Epoch {epoch} SCIB: sil_label={scib_metrics['sil_label']:.4f}, sil_batch={scib_metrics['sil_batch']:.4f}")
            if wandb_run is not None:
                wandb_run.log({f"eval/{k}": v for k, v in scib_metrics.items()}, step=epoch)

        # Encoder projection norms ||W̄ e_i|| tracking
        if (cfg.train.track_projection_norms
                and adata is not None and eval_indices is not None
                and (epoch + 1) % cfg.train.projection_norms_interval == 0
                and accelerator.is_main_process):
            track_projection_norms(
                model, adata, eval_indices, cfg, accelerator, epoch,
                adversary=adversary, wandb_run=wandb_run,
            )

        # Optional donor-held-out validation
        if (
            val_source is not None
            and val_view_gens is not None
            and cfg.validation.enabled
            and (epoch + 1) % cfg.validation.val_interval == 0
        ):
            val_metrics = run_val_epoch(
                model, val_source, val_view_gens, cfg, accelerator, cfg.validation.val_seed
            )
            model.train()
            if adversary:
                adversary.train()
            if wandb_run is not None:
                wandb_run.log(val_metrics, step=epoch)
            val_str = " | ".join(f"{k}={v:.4f}" for k, v in val_metrics.items())

            print(f"  [Val Epoch {epoch}] {val_str}")


# =============================================================================
# Training core (shared by the CLI workflow and scripts/benchmark_utils.py)
# =============================================================================


def fit(
    model,
    adata,
    cfg: ExperimentConfig,
    *,
    accelerator=None,
    wandb_run=None,
    val_adata=None,
    do_periodic_eval: bool = False,
    do_final_eval: bool = False,
    save_dir=None,
):
    """Train ``model`` on ``adata`` under ``cfg`` and return the trained module.

    This is the training core extracted from :func:`run_experiment`: it owns the
    Accelerator / optimizer / scheduler / dataloader setup and the epoch loop.

    Args:
        model: a ``ScJEPA`` module (e.g. from :func:`model.build_model`).
        adata: training AnnData (must be set up with ``batch``/``cell_type`` obs).
        cfg: experiment config; ``cfg.system.device`` is overwritten with the
            Accelerator device, and ``cfg.augmentation`` is resolved via
            ``with_strategy()``.
        accelerator: existing ``Accelerator``; a fresh one is created if ``None``.
        wandb_run: optional Weights & Biases run for logging (``None`` = no logging).
        val_adata: optional held-out AnnData for periodic validation (only used
            when ``cfg.validation.enabled``).
        do_periodic_eval: enable the periodic fast-SCIB evaluation during training
            (still also gated by ``cfg.train.eval_interval > 0`` inside the loop).
        do_final_eval: after training, run :func:`utils.evaluate_and_save`
            (writes embeddings into ``adata.obsm`` + UMAP + plots).
        save_dir: if given, ``torch.save`` the trained ``state_dict`` to
            ``<save_dir>/scjepa_model_clean.pt``.

    Returns:
        The trained module, unwrapped from the Accelerator and resident on device.
    """
    if accelerator is None:
        accelerator = Accelerator(mixed_precision="bf16" if cfg.train.use_bf16 else "no")
    set_seed(cfg.system.seed)
    cfg.system.device = str(accelerator.device)

    cfg.augmentation = cfg.augmentation.with_strategy()
    view_gen = ViewGenerator(cfg.augmentation)
    adversary = create_adversary(cfg)

    # Displacement predictor (optional auxiliary task)
    disp_predictor = None
    if cfg.displacement.enabled:
        from displacement import DisplacementPredictor
        disp_predictor = DisplacementPredictor(
            cfg.model.latent_dim,
            cfg.displacement.predictor_hidden,
            n_genes=adata.n_vars,
        )

    optimizer, adv_optimizer = create_optimizer(
        model, adversary, cfg, disp_predictor=disp_predictor,
    )

    # Acceleration preparation
    if adversary and adv_optimizer is not None:
        model, adversary, optimizer, adv_optimizer, view_gen = accelerator.prepare(
            model, adversary, optimizer, adv_optimizer, view_gen
        )
    elif adversary:
        model, adversary, optimizer, view_gen = accelerator.prepare(
            model, adversary, optimizer, view_gen
        )
    else:
        model, optimizer, view_gen = accelerator.prepare(model, optimizer, view_gen)

    if disp_predictor is not None:
        disp_predictor = disp_predictor.to(accelerator.device)

    if cfg.train.compile_model:
        model = torch.compile(model)

    # Optional donor-held-out validation source (built after accelerator sets the device)
    val_source = None
    val_view_gens = None
    if cfg.validation.enabled and val_adata is not None:
        from augmentations import build_val_view_gens
        val_source = BatchSource(
            adata=val_adata, cfg=cfg, shuffle=False, device=accelerator.device,
        )
        val_view_gens = build_val_view_gens(cfg.augmentation, accelerator.device)
        # Note: val_view_gens disable data-level stochasticity (no noise, no mixup).
        print(f"📊 Val source ready: {len(val_source)} batches | aug strengths: {list(val_view_gens.keys())}")

    train_source = BatchSource(
        adata=adata, cfg=cfg, shuffle=True, device=accelerator.device,
    )
    scheduler = create_scheduler(optimizer, cfg, steps_per_epoch=len(train_source))

    # Fixed eval subset — needed for periodic SCIB eval and/or projection-norm tracking
    eval_indices = None
    if do_periodic_eval or cfg.train.track_projection_norms:
        eval_indices = create_eval_subset_indices(
            adata=adata, subset_size=cfg.train.eval_subset_size, seed=cfg.system.seed,
        )
        print(f"📊 Created fixed eval subset of {len(eval_indices)} samples")

    disp_context = None
    if cfg.displacement.enabled and disp_predictor is not None:
        disp_context = {"predictor": disp_predictor, "lambda": 0.0}  # lambda updated per epoch

    train_from_source(
        model=model,
        batch_source=train_source,
        view_gen=view_gen,
        optimizer=optimizer,
        scheduler=scheduler,
        cfg=cfg,
        adversary=adversary,
        adv_optimizer=adv_optimizer,
        wandb_run=wandb_run,
        accelerator=accelerator,
        adata=adata,
        eval_indices=eval_indices,
        val_source=val_source,
        val_view_gens=val_view_gens,
        disp_context=disp_context,
    )
    print("✓ Training complete.")

    trained = accelerator.unwrap_model(model)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, "scjepa_model_clean.pt")
        torch.save(trained.state_dict(), model_path)
        print(f"✓ Saved model state_dict to: {model_path}")

    if do_final_eval:
        print("\n⚡ Starting Memory-Hardened Evaluation...")
        evaluate_and_save(model=model, adata=adata, cfg=cfg, do_plots=True)
        print("✓ Evaluation complete.")

    return trained


# =============================================================================
# CLI workflow
# =============================================================================


def run_experiment(cfg: ExperimentConfig) -> None:
    os.makedirs(cfg.system.save_dir, exist_ok=True)
    accelerator = Accelerator(mixed_precision="bf16" if cfg.train.use_bf16 else "no")
    set_seed(cfg.system.seed)
    cfg.system.device = str(accelerator.device)

    # Initialize wandb (disabled if WANDB_API_KEY is not set)
    if os.environ.get("WANDB_API_KEY"):
        wandb_run = wandb.init(
            project="scjepa",
            config={
                "dataset": str(cfg.data.name),
                "batch_size": cfg.train.batch_size,
                "lr": cfg.train.lr,
                "epochs": cfg.train.epochs,
                "encoder": str(cfg.model.encoder),
                "embedding_dim": cfg.model.embedding_dim,
                "latent_dim": cfg.model.latent_dim,
                "lambda_reg": cfg.train.lambda_reg,
                "reg_type": cfg.train.reg_type.value,
                "vicreg_var_coeff": cfg.train.vicreg_var_coeff,
                "vicreg_cov_coeff": cfg.train.vicreg_cov_coeff,
                "adversary_enabled": cfg.adversary.enabled,
                "adversary_weight": cfg.adversary.weight,
                "adversary_lambda_progress_factor": cfg.adversary.lambda_progress_factor,
                "adversary_warmup_epochs": cfg.adversary.warmup_epochs,
                "adversary_conditional": cfg.adversary.conditional,
                "input_dim": cfg.data.input_dim,
                "global_views": cfg.augmentation.n_global_views,
                "local_views": cfg.augmentation.n_local_views,
                "use_local_views": cfg.augmentation.use_local_views,
                "global_mask_ratio": cfg.augmentation.global_mask_ratio,
                "local_mask_ratio": cfg.augmentation.local_mask_ratio,
                "proj_norm": cfg.model.proj_norm,
            },
            name=f"{cfg.data.name}_{cfg.model.encoder.value}",
        )
    else:
        print("WANDB_API_KEY not set — running without wandb logging.")
        wandb_run = None
    print(f"config is: {cfg}")

    # 1. Load data
    adata = load_dataset(cfg, apply_preprocessing=cfg.data.preprocess)

    # Optional validation split — must happen before model creation so
    # cfg.model.num_batches (set by build_model) reflects training-only donors.
    adata_val = None
    if cfg.validation.enabled:
        print("📊 Validation enabled — splitting data...")
        adata, adata_val = split_adata_by_donor(
            adata,
            val_fraction=cfg.validation.val_donor_fraction,
            seed=cfg.validation.val_seed,
            val_subset_size=cfg.validation.val_subset_size,
        )

    # 2. Build model (derives input_dim / num_batches from adata; loads model_path if set)
    model = build_model(adata, cfg)
    if wandb_run is not None:
        wandb_run.config.update({"embedding_dim": cfg.model.embedding_dim}, allow_val_change=True)

    # 3. Train
    fit(
        model,
        adata,
        cfg,
        accelerator=accelerator,
        wandb_run=wandb_run,
        val_adata=adata_val,
        do_periodic_eval=True,
        do_final_eval=True,
        save_dir=cfg.system.save_dir,
    )

    # 4. Persist embeddings (evaluate_and_save already populated adata.obsm in fit())
    if cfg.train.save_adata_with_embeddings:
        # Remove GPU tensors from uns before saving (anndata can't serialize torch tensors)
        gpu_keys = [k for k in adata.uns if k.startswith("gpu_")]
        for k in gpu_keys:
            del adata.uns[k]
        out_path = os.path.join(cfg.system.save_dir, "adata_with_embeddings_clean.h5ad")
        adata.write_h5ad(out_path)
        print(f"✓ Saved AnnData with embeddings to: {out_path}")

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    run_experiment(ExperimentConfig.from_cli())

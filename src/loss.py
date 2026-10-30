import torch
import torch.nn.functional as F


def adversary_loss(adversary, z, batch_ids, cell_type_ids=None, adv_lambda=1.0, label_smoothing=0.0):
    """
    Compute adversarial loss for batch prediction.

    The adversary tries to predict batch from embeddings.
    Gradient reversal in the adversary makes the encoder learn
    to produce batch-invariant representations.

    For ConditionalBatchAdversary, the prediction is conditioned on cell type,
    which preserves biological signal while removing batch effects.

    Args:
        adversary: BatchAdversary or ConditionalBatchAdversary model
        z: Embeddings (B, latent_dim)
        batch_ids: True batch labels (B,)
        cell_type_ids: Cell type labels (B,), required for ConditionalBatchAdversary
        adv_lambda: Gradient reversal strength
        label_smoothing: Label smoothing factor for cross-entropy (0.0 = no smoothing)

    Returns:
        Cross-entropy loss for batch prediction, batch_logits
    """
    batch_logits = adversary(z, lambda_=adv_lambda, cell_type_ids=cell_type_ids)
    return F.cross_entropy(batch_logits, batch_ids, label_smoothing=label_smoothing), batch_logits


def joined_loss(
    z_views,
    z_target,
    global_step=0,
    lambda_reg=0.05,
    reg_type="sigreg",
    var_coeff=25.0,
    cov_coeff=1.0,
):
    """
    LeJEPA loss with a choice of isotropy regularizer.

    Args:
        z_views:   Embeddings per view (n_views, B, K)
        z_target:  Target/center embedding (B, K) - broadcasts over views
        global_step: For deterministic random projections (SIGReg only)
        lambda_reg: Trade-off parameter (Default 0.05)
        reg_type:  "sigreg" (Epps-Pulley), "vicreg" (variance + covariance), or
                   "vicreg_var_only" (variance hinge alone, covariance term dropped;
                   equivalent to "vicreg" with cov_coeff=0, but named so runs are
                   self-describing in wandb and results.json)
        var_coeff: VICReg variance weight (unused for SIGReg)
        cov_coeff: VICReg covariance weight (unused for SIGReg and vicreg_var_only)

    Returns:
        total_loss, pred_loss, reg_loss (all tensors)
    """

    # --- 1. Prediction Loss: (centers - a_emb).square().mean() ---
    pred_loss = (z_target - z_views).square().mean()

    # --- 2. Isotropy Regularization (per view, averaged) ---
    if reg_type in ("vicreg", "vicreg_var_only"):
        cc = 0.0 if reg_type == "vicreg_var_only" else cov_coeff
        reg = torch.stack(
            [vicreg_reg(emb, var_coeff, cc) for emb in z_views]
        ).mean()
    elif reg_type == "sigreg":
        reg = torch.stack([true_sigreg(emb, global_step) for emb in z_views]).mean()
    else:
        raise ValueError(f"Unknown reg_type: {reg_type!r}")

    total_loss = pred_loss + (
        lambda_reg * reg
    )  # could also do (1.0 - lambda_reg) * pred_loss + (lambda_reg * reg)

    # Return tensors to avoid CPU sync - caller will do .item() if needed
    return total_loss, pred_loss, reg


def vicreg_reg(x, var_coeff=25.0, cov_coeff=1.0, eps=1e-4):
    """
    VICReg variance + covariance regularization (Bardes et al. 2022).

    The invariance term is not included here: joined_loss's pred_loss already
    plays that role.

    Autocast is disabled for the whole body: the covariance matmul accumulates
    K^2 products and needs fp32, and matmul is on autocast's bf16 op list, so
    an .float() cast alone would be undone by the surrounding autocast block.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        N, K = x.shape

        x = x - x.mean(dim=0)

        # --- Variance: hinge each dimension's std up to 1 ---
        std = torch.sqrt(x.var(dim=0) + eps)
        var_loss = F.relu(1.0 - std).mean()

        # --- Covariance: push off-diagonal covariances to 0 ---
        cov = (x.T @ x) / (N - 1)
        cov_loss = (cov.pow(2).sum() - cov.pow(2).diagonal().sum()) / K

        return var_coeff * var_loss + cov_coeff * cov_loss


def true_sigreg(
    x, global_step, num_slices=1024
):  # todo will need to adapt for multi gpu traning
    """
    Epps-Pulley test for isotropic Gaussian via random projections.
    Algorithm 1 from LeJEPA paper.
    """
    N, K = x.shape
    device = x.device

    # --- 1. Random Unit Directions ---
    # Deterministic seed per step for reproducibility/gradient stability
    g = torch.Generator(device=device)
    g.manual_seed(int(global_step))

    A = torch.randn((K, num_slices), generator=g, device=device)
    A = F.normalize(A, p=2, dim=0)

    # --- 2. Project to 1D ---
    projections = x @ A  # (N, M)

    # --- 3. Integration Grid ---
    # Standard heuristic: -5 to 5 covers the Gaussian bell >99%
    t = torch.linspace(-5, 5, 17, device=device)  # (T,)

    # Theoretical Characteristic Function for N(0,1)
    exp_f = torch.exp(-0.5 * t**2)  # (T,)

    # --- 4. Empirical CF ---
    # (N, M, 1) * (1, 1, T) -> (N, M, T)
    x_t = projections.unsqueeze(2) * t.view(1, 1, -1)

    # Split Cos/Sin for numerical stability
    ecf_real = torch.cos(x_t).mean(dim=0)  # (M, T)
    ecf_imag = torch.sin(x_t).mean(dim=0)  # (M, T)

    # --- 5. Weighted Distance (Epps-Pulley Statistic) ---
    # |ECF - TCF|^2 * WeightingFunction
    diff_real = ecf_real - exp_f.unsqueeze(0)
    diff_sq = diff_real**2 + ecf_imag**2
    weighted_diff = diff_sq * exp_f.unsqueeze(0)

    # if torch.distributed.is_initialized(): ## for multi-gpu training
    #     torch.distributed.all_reduce(ecf_real, op=torch.distributed.ReduceOp.AVG)
    #     torch.distributed.all_reduce(ecf_imag, op=torch.distributed.ReduceOp.AVG)

    # --- 6. Integrate ---
    if hasattr(torch, "trapezoid"):
        integral = torch.trapezoid(weighted_diff, t, dim=1)
    else:
        integral = torch.trapz(weighted_diff, t, dim=1)

    # Scale by N (Sample size)
    T_stat = integral * N

    return T_stat.mean()




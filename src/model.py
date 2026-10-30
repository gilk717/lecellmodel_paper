import torch
import torch.nn as nn
from torch.autograd import Function

import numpy as np

from config import BATCH_KEY, CELL_TYPE_KEY, ProjectorType, EncoderType


# ==========================================
# 1. Gradient Reversal & Adversary
# ==========================================
class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def set_lambda(self, lambda_):
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


def _maybe_spectral_norm(layer, use_spectral_norm):
    """Apply spectral normalization to a layer if enabled."""
    if use_spectral_norm and isinstance(layer, nn.Linear):
        return nn.utils.spectral_norm(layer)
    return layer


class BatchAdversary(nn.Module):
    """
    Predicts Batch ID from the Representation (hidden_dim).
    We clean the 'hidden_dim' so downstream tasks (UMAP) are batch-free.
    """

    def __init__(self, input_dim, num_batches, spectral_norm=False):
        super().__init__()
        self.grl = GradientReversalLayer()

        lin1 = _maybe_spectral_norm(nn.Linear(input_dim, input_dim), spectral_norm)
        lin2 = _maybe_spectral_norm(nn.Linear(input_dim, num_batches), spectral_norm)

        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            lin1,
            nn.LayerNorm(input_dim),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            lin2,
        )

    def forward(self, x, lambda_=1.0, cell_type_ids=None):
        self.grl.set_lambda(lambda_)
        x = self.grl(x)
        return self.classifier(x)


class ConditionalBatchAdversary(nn.Module):
    """
    Predicts Batch ID conditioned on Cell Type.

    Key insight: By conditioning on cell type, we only remove batch effects
    WITHIN each cell type, preserving biological differences between cell types.

    This prevents the adversary from pushing different cell types together
    just because they happen to be enriched in different batches.
    """

    def __init__(self, input_dim, num_batches, num_cell_types, cell_type_emb_dim=32, spectral_norm=False):
        super().__init__()
        self.grl = GradientReversalLayer()

        # Learnable embedding for cell types
        self.cell_type_emb = nn.Embedding(num_cell_types, cell_type_emb_dim)

        lin1 = _maybe_spectral_norm(nn.Linear(input_dim + cell_type_emb_dim, input_dim), spectral_norm)
        lin2 = _maybe_spectral_norm(nn.Linear(input_dim, num_batches), spectral_norm)

        # Classifier that takes [representation, cell_type_embedding]
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim + cell_type_emb_dim),
            lin1,
            nn.LayerNorm(input_dim),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            lin2,
        )

    def forward(self, x, lambda_=1.0, cell_type_ids=None):
        """
        Args:
            x: Embeddings (B, input_dim)
            lambda_: Gradient reversal strength
            cell_type_ids: Cell type labels (B,) - required for conditional adversary

        Returns:
            Batch logits (B, num_batches)
        """
        if cell_type_ids is None:
            raise ValueError("ConditionalBatchAdversary requires cell_type_ids")

        self.grl.set_lambda(lambda_)
        x = self.grl(x)

        # Get cell type embeddings and concatenate
        ct_emb = self.cell_type_emb(cell_type_ids)  # (B, cell_type_emb_dim)
        x_conditioned = torch.cat([x, ct_emb], dim=-1)  # (B, input_dim + cell_type_emb_dim)

        return self.classifier(x_conditioned)


class TwoLayerMLP(nn.Module):
    def __init__(
        self, in_dim, hidden_dim, out_dim, p_drop=0.1, proj_norm=True
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim) if proj_norm else nn.Identity(),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ==========================================
# 3. Encoders
# ==========================================


class MLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, embedding_dim, p_drop=0.1):
        super().__init__()
        self._output_dim = embedding_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, x):
        return self.net(x)




def build_encoder(cfg):
    encoder_type = cfg.model.encoder
    if encoder_type == EncoderType.MLP:
        return MLPEncoder(
            input_dim=cfg.data.input_dim,
            hidden_dim=cfg.model.mlp.hidden_dim,
            embedding_dim=cfg.model.embedding_dim,
        )
    raise ValueError(
        f"Unknown encoder '{encoder_type}'. "
        f"Available: {[m.value for m in EncoderType]}"
    )


def build_projector(cfg):
    if cfg.model.projector == ProjectorType.TWO_LAYER_MLP:
        # Two-layer MLP projector
        return TwoLayerMLP(
            in_dim=cfg.model.embedding_dim,
            hidden_dim=512,
            out_dim=cfg.model.latent_dim,
            p_drop=0.1,
            proj_norm=cfg.model.proj_norm,
        )
    elif cfg.model.projector == ProjectorType.LINEAR:
        # Single linear layer
        return nn.Linear(cfg.model.embedding_dim, cfg.model.latent_dim)
    else:
        # Batch norm + linear projector
        return nn.Sequential(
            nn.LayerNorm(cfg.model.embedding_dim),
            nn.Linear(
                cfg.model.embedding_dim, cfg.model.latent_dim
            ),  # here we should consider no weight decay
        )




# ==========================================
# 6. ScJEPA Model (With Latent Projector)
# ==========================================
class ScJEPA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = build_encoder(cfg)
        self.encoder_type = cfg.model.encoder
        # Derive embedding_dim from encoder (avoids mutating cfg in build_encoder)
        cfg.model.embedding_dim = self.encoder.output_dim

        # --- C. Projector (Hidden -> Latent) ---
        # We use this low-dim vector for the Loss Function.
        self.projector = build_projector(cfg)

        # Scale initial weights
        init_scale = getattr(cfg.model, "init_scale", 1.0)
        if init_scale != 1.0:
            self._scale_init(init_scale)

    def _scale_init(self, scale: float):
        """Multiply all Linear weight initializations by `scale`."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.mul_(scale)
                if m.bias is not None:
                    m.bias.data.mul_(scale)

    @torch.no_grad()
    def compute_projection_norms(self, reference_inputs, gene_names=None):
        """Compute ||W̄ e_i|| — the encoder's effective projection magnitude per gene.

        W̄ is the Jacobian of the full encoder at reference inputs, capturing the
        combined effect of all weight matrices, LayerNorms, and nonlinearities.
        ||W̄ e_i|| = ||J[:, i]|| = column-norm of the Jacobian, measuring how
        strongly the encoder output responds to gene i.

        Parameters
        ----------
        reference_inputs : torch.Tensor, shape (n_ref, n_genes)
            Reference cells to linearize around. The Jacobian is averaged over
            these inputs to get a stable estimate. ~100-500 cells is sufficient.
        gene_names : list[str], optional
            Gene names for top/bottom reporting.

        Returns
        -------
        norms : torch.Tensor, shape (n_genes,)
            Per-gene projection magnitudes ||W̄ e_i||, averaged over reference inputs.
        summary : dict
            Aggregate statistics and top/bottom genes.
        """
        was_training = self.encoder.training
        self.encoder.eval()

        ref = reference_inputs.detach().requires_grad_(False)
        n_genes = ref.shape[1]

        # Compute Jacobian via vmap+jacrev for speed
        def encoder_fn(x):
            return self.encoder(x.unsqueeze(0)).squeeze(0)

        from torch.func import vmap, jacrev
        # jacrev(encoder_fn) returns (emb_dim, n_genes) per sample
        # vmap over samples → (n_ref, emb_dim, n_genes)
        with torch.enable_grad():
            ref_grad = ref.detach().clone().requires_grad_(True)
            J = vmap(jacrev(encoder_fn))(ref_grad)  # (n_ref, emb_dim, n_genes)

        # ||W̄ e_i|| = ||J[:, :, i]||_2 averaged over reference inputs
        col_norms = J.norm(dim=1)  # (n_ref, n_genes)
        norms = col_norms.mean(dim=0).cpu()  # (n_genes,)

        # Jacobian singular value analysis for rank collapse detection
        # Average Jacobian across reference cells, then SVD
        J_mean = J.mean(dim=0)  # (emb_dim, n_genes)
        sv = torch.linalg.svdvals(J_mean).cpu()  # singular values, descending
        sv_sq = sv ** 2
        sv_sum = sv.sum()
        # Effective rank: (Σσ)² / Σσ² — smooth measure of active dimensions
        effective_rank = (sv_sum ** 2 / sv_sq.sum()).item() if sv_sq.sum() > 0 else 0.0
        # Top singular value share — how much the dominant direction explains
        top_sv_share = (sv[0] / sv_sum).item() if sv_sum > 0 else 1.0

        summary = {
            "mean": norms.mean().item(),
            "std": norms.std().item(),
            "max": norms.max().item(),
            "min": norms.min().item(),
            "median": norms.median().item(),
            "active_frac_above_mean": (norms > norms.mean()).float().mean().item(),
            # Selectivity gap: how aggressively the encoder prunes features (ρ^L effect)
            "selectivity_ratio": norms.max().item() / (norms.min().item() + 1e-9),
            # Rank collapse indicators
            "effective_rank": effective_rank,
            "top_sv_share": top_sv_share,
        }

        if gene_names is not None:
            topk = min(20, len(norms))
            top_idx = norms.topk(topk).indices
            bot_idx = norms.topk(topk, largest=False).indices
            summary["top_genes"] = [(gene_names[i], norms[i].item()) for i in top_idx]
            summary["bottom_genes"] = [(gene_names[i], norms[i].item()) for i in bot_idx]

        if was_training:
            self.encoder.train()

        return norms, summary

    def forward(self, x, n_global: int = 0, n_total: int = 0):
        z = self.encoder(x)
        p = self.projector(z)
        return z, p   # adversary sees the encoder representation z

    def encode(self, x):
        """
        Inference method: Returns the high-quality 'representation' (hidden_dim).
        Use this output for UMAP, Clustering, and Downstream analysis.
        """
        representation, _ = self.forward(x)
        return representation


def build_model(adata, cfg) -> "ScJEPA":
    """Construct a ScJEPA module for ``adata`` under ``cfg``.

    Derives the data-dependent config fields from the AnnData (so the caller
    doesn't have to set them by hand): ``cfg.data.input_dim``,
    ``cfg.model.num_batches`` and ``cfg.adversary.num_cell_types``. Then builds
    the module and — if ``cfg.train.model_path`` is set — loads those weights for
    fine-tuning.

    Note: ``ScJEPA.__init__`` writes ``cfg.model.embedding_dim`` from the
    encoder's output dim, so ``cfg`` is mutated in place.
    """
    cfg.data.input_dim = int(adata.n_vars)
    cfg.model.num_batches = int(adata.obs[BATCH_KEY].nunique())
    cond_key = cfg.adversary.condition_key or CELL_TYPE_KEY
    cfg.adversary.num_cell_types = int(adata.obs[cond_key].nunique()) if cond_key in adata.obs else 1

    model = ScJEPA(cfg)
    if cfg.train.model_path:
        print(f"Loading pretrained weights from {cfg.train.model_path}...")
        state = torch.load(cfg.train.model_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
        print("✓ Pretrained weights loaded.")
    return model


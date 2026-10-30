"""Experiment configuration utilities with nested sections and CLI overrides."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Any, Dict, Iterable, Optional, Type, TypeVar

import torch

# -----------------------------------------------------------------------------
# Shared constants
# -----------------------------------------------------------------------------
BATCH_KEY = "batch"
CELL_TYPE_KEY = "cell_type"
SCJEPA_EMBED_KEY = "X_scjepa"
SCJEPA_PROJ_KEY = "X_scjepa_proj"
SCJEPA_UMAP_KEY = "X_umap"
DEFAULT_TARGET_SUM = 1e4


# -----------------------------------------------------------------------------
# Configuration Sections
# -----------------------------------------------------------------------------


class DatasetName(str, Enum):
    PBMC3K = "pbmc3k"
    PBMC_SCVI = "pbmc_scvi"
    HEART = "heart"
    LUNG = "lung"
    SMALL_LUNG = "small_lung"
    IA = "ia"
    TAHOE = "tahoe"
    TAHOE_COMBINED = "tahoe_combined"
    BRAIN_CENSUS = "brain_census"
    IMMUNE = "immune"
    IMMUNE_HUM_MOU = "immune_hum_mou"
    HLCA_FIBROBLAST = "hlca_fibroblast"
    HLCA_MONOCYTE = "hlca_monocyte"
    HLCA_MONOCYTE_NORMAL_IPF = "hlca_monocyte_normal_ipf"
    HLCA_LYMPHOID = "hlca_lymphoid"
    HLCA_LYMPHOID_NORMAL_IPF = "hlca_lymphoid_normal_ipf"
    ES_D0 = "es_d0"
    GSE236581 = "gse236581"
    GSE236581_BLOOD_CENSUS = "gse236581_blood_census"
    PANCREAS = "pancreas"
    HEART_GLOBAL = "heart_global"
    BLOOD_CENSUS = "blood_census"
    GSE236581_MYE = "gse236581_mye"
    GSE236581_T = "gse236581_t"

class EncoderType(str, Enum):
    MLP = "mlp"


class ProjectorType(str, Enum):
    TWO_LAYER_MLP = "two_layer_mlp"
    B_NORM_LINEAR = "b_norm_linear"
    LINEAR = "linear"


@dataclass
class DataConfig:
    name: DatasetName = DatasetName.LUNG
    path: Optional[str] = None
    batch_key: str = BATCH_KEY
    input_dim: int = 2000
    preprocess: bool = True
    backed: bool = True
    # Held-out-donor experiments: drop these donors from TRAINING only. The file
    # holds one donor id per line; scoring is done separately on the full cohort,
    # so the excluded donors are never seen during training but are still scored.
    exclude_donors_file: Optional[str] = None
    donor_key: str = "donor_id"


@dataclass
class MLPEncoderConfig:
    hidden_dim: int = 512


@dataclass
class DisplacementConfig:
    enabled: bool = False
    weight: float = 1.0
    warmup_epochs: int = 10
    subset_fraction: float = 0.25      # fraction of batch to use
    # Perturbation
    genes_per_perturbation: int = 25   # genes per random mask
    dynamic_sigma: float = 2.0         # perturbation magnitude scale
    sample_by_expression: bool = False # sample genes proportional to expression (vs uniform)
    scale_by_gene_std: bool = False    # scale perturbation per-gene by batch variance
    # Loss
    mag_weight: float = 0.1            # weight of magnitude MSE vs direction cosine
    # Architecture
    predictor_hidden: int = 256


@dataclass
class ModelConfig:
    latent_dim: int = 128
    embedding_dim: int = 256
    encoder: EncoderType = EncoderType.MLP
    projector: ProjectorType = ProjectorType.TWO_LAYER_MLP
    num_blocks: int = 2
    num_batches: int = 1
    mlp: MLPEncoderConfig = field(default_factory=MLPEncoderConfig)
    proj_norm: bool = True
    init_scale: float = 1.0  # multiplier on default weight init (>1 = larger initial weights)


class RegType(str, Enum):
    SIGREG = "sigreg"
    VICREG = "vicreg"
    # Variance hinge only, covariance/decorrelation term dropped. Note this alone
    # does not prevent dimensional collapse: duplicated dimensions each satisfy the
    # unit-variance hinge, so the embedding can lose effective rank for free.
    VICREG_VAR_ONLY = "vicreg_var_only"


@dataclass
class TrainingConfig:
    batch_size: int = 512 * 2
    lr: float = 5e-4
    min_lr: float = 0.0
    weight_decay: float = 1e-2
    warmup_epochs: int = 10
    epochs: int = 150
    lambda_reg: float = 0.4
    reg_type: RegType = RegType.SIGREG
    # VICReg only; canonical paper weights. lambda_reg scales their sum.
    vicreg_var_coeff: float = 25.0
    vicreg_cov_coeff: float = 1.0
    grad_clip_norm: float = 10.0
    log_interval: int = 10
    use_bf16: bool = True  # A100 has great bf16 support
    use_fused_adamw: bool = True
    compile_model: bool = False
    model_path: Optional[str] = None   # path to .pt state_dict to load before training (fine-tuning)
    save_adata_with_embeddings: bool = True
    eval_interval: int = 0  # Evaluate scib metrics every N epochs
    eval_subset_size: int = 5000  # Fixed subset size for periodic evaluation
    track_projection_norms: bool = False  # Track ||W̄ e_i|| encoder projection magnitudes
    projection_norms_interval: int = 5  # How often (epochs) to compute projection norms


class AugmentationStrategy(str, Enum):
    CURRENT = "current"
    LESS_AGGRESSIVE = "less_aggressive"
    MORE_AGGRESSIVE = "more_aggressive"


@dataclass
class AugmentationConfig:
    strategy: AugmentationStrategy = AugmentationStrategy.CURRENT
    use_local_views: bool = True
    n_global_views: int = 2
    n_local_views: int = 6
    global_mask_ratio: float = 0.5
    local_mask_ratio: float = 0.7
    normalize_target_sum: float = DEFAULT_TARGET_SUM
    noise_std: float = 0.0
    local_noise_std: float = 0.0
    # Pre-normalized data (e.g. log1p already applied upstream)
    skip_poisson_resampling: bool = False         # disable PoissonResampling (data not raw counts)
    skip_normalize_log: bool = False              # disable NormalizeAndLogTransform (already log1p)

    def with_strategy(self) -> "AugmentationConfig":
        overrides = _AUGMENTATION_STRATEGY_OVERRIDES.get(self.strategy, {})
        if not overrides:
            return self
        return replace(self, **overrides)


_AUGMENTATION_STRATEGY_OVERRIDES: Dict[AugmentationStrategy, Dict[str, Any]] = {
    AugmentationStrategy.CURRENT: {},
    AugmentationStrategy.LESS_AGGRESSIVE: {
        "global_mask_ratio": 0.25,
        "local_mask_ratio": 0.2,
        "noise_std": 0.0,
        "local_noise_std": 0.0,
        "use_local_views": False,
        "n_local_views": 2,
    },
    AugmentationStrategy.MORE_AGGRESSIVE: {
        "global_mask_ratio": 0.6,
        "local_mask_ratio": 0.5,
        "noise_std": 0.1,
        "local_noise_std": 0.2,
        "use_local_views": True,
        "n_local_views": 4,
    },
}


class DoAdversaryAgainst(str, Enum):
    ALL_VIEWS = "all_views"
    GLOBAL_VIEWS_ONLY = "global_views_only"
    CENTER_ONLY = "center_only"


@dataclass
class AdversaryConfig:
    enabled: bool = True
    conditional: bool = False  # If True, predict batch conditioned on a covariate (preserves biology)
    condition_key: Optional[str] = None  # obs column to condition on (default: cell_type)
    weight: float = 0.5
    warmup_epochs: int = 0
    do_against: DoAdversaryAgainst = DoAdversaryAgainst.ALL_VIEWS
    proj_or_rep: str = "rep"  # "proj" or "rep"
    lambda_progress_factor: float = 1.4
    lambda_schedule: str = "linear"   # "linear" (default) or "sigmoid" (60 free epochs → rapid ramp → 60 at full λ)
    separate_optimizer: bool = False   # True = adversary gets its own AdamW (prevents Adam state pollution)
    adv_lr_factor: float = 3.0         # adversary lr = model lr × this (only used when separate_optimizer=True)
    spectral_norm: bool = False        # Apply spectral normalization to adversary Linear layers (stabilizes training)
    label_smoothing: float = 0.0       # Label smoothing for adversary cross-entropy (e.g., 0.1)
    num_cell_types: int = 1  # Number of categories in condition column (set automatically from data)


@dataclass
class DataLoaderConfig:
    num_workers: int = 1
    pin_memory: bool = True
    drop_last: bool = True
    prefetch_factor: int = 4  # Increased for better GPU utilization


@dataclass
class SystemConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    save_dir: str = "./figures"


@dataclass
class ValidationConfig:
    enabled: bool = False              # off by default — zero behavior change
    val_donor_fraction: float = 0.15   # fraction of donors/cells held out for val
    val_interval: int = 10             # run validation every N epochs
    val_subset_size: int = 5000        # max val cells (subsampled if larger)
    val_seed: int = 42


def _flatten(obj: Any, prefix: str = ""):
    """Yield (dotted_key, value) pairs from a nested dict; passes through non-dict leaves."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_prefix = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                yield from _flatten(v, new_prefix)
            else:
                yield new_prefix, v
    else:
        yield prefix, obj


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    adversary: AdversaryConfig = field(default_factory=AdversaryConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    displacement: DisplacementConfig = field(default_factory=DisplacementConfig)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))

    # ------------------------------------------------------------------
    # CLI utilities
    # ------------------------------------------------------------------
    @classmethod
    def from_cli(cls) -> "ExperimentConfig":
        parser = argparse.ArgumentParser(description="scJEPA Training")
        parser.add_argument(
            "--config",
            "-c",
            type=str,
            default=None,
            help="Path to a YAML config file. Keys are dotted, e.g. data.name: heart_global. CLI -o overrides win over file values.",
        )
        parser.add_argument(
            "--override",
            "-o",
            action="append",
            default=[],
            help=(
                "Override config values using dotted paths, e.g. "
                "-o data.name=pbmc3k -o train.lr=1e-3"
            ),
        )
        args = parser.parse_args()

        cfg = cls()
        if args.config:
            cfg.apply_yaml(args.config)
        cfg.apply_overrides(args.override)
        return cfg

    def apply_yaml(self, path: str) -> None:
        """Apply a YAML config file. Supports nested keys (e.g. ``train: {batch_size: 1024}``)
        and dotted keys (e.g. ``train.batch_size: 1024``).
        """
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        flat = list(_flatten(data))
        self.apply_overrides([f"{k}={v}" for k, v in flat])

    def apply_overrides(self, overrides: Iterable[str]) -> None:
        # Heart is input dim 2000, progress factor 2.0, lambda_reg 0.5, batch size 512, adversery weight 1.0
        # Lung is input dim 1994, progress factor 1.4, lambda_reg 0.4, batch size 1024, adversery weight 0.5
        for override in overrides:
            if "=" not in override:
                raise ValueError(
                    f"Invalid override '{override}'. Use key=value with dotted paths."
                )
            path, raw_value = override.split("=", maxsplit=1)
            value = _parse_value(raw_value)
            self._set_nested_attr(path, value)

    def _set_nested_attr(self, path: str, value: Any) -> None:
        parts = path.split(".")
        target: Any = self
        for part in parts[:-1]:
            if not hasattr(target, part):
                raise AttributeError(f"Unknown config section '{part}' in '{path}'")
            target = getattr(target, part)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise AttributeError(f"Unknown config key '{leaf}' in '{path}'")
        field_type = None
        if hasattr(target, "__dataclass_fields__"):
            field_type = target.__dataclass_fields__[leaf].type  # type: ignore[index]
        current_value = getattr(target, leaf)
        coerced_value = _coerce_value(value, field_type, current_value)
        setattr(target, leaf, coerced_value)

    # ------------------------------------------------------------------
    # Presentation
    # ------------------------------------------------------------------
    def __str__(self) -> str:  # pragma: no cover - formatting helper
        content = []
        for section_name, section_value in self.to_dict().items():
            content.append(f"[{section_name}]")
            for key, value in section_value.items():
                content.append(f"  {key}: {value}")
        return "\n".join(content)


def _parse_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


_EnumT = TypeVar("_EnumT", bound=Enum)


def _coerce_value(value: Any, field_type: Optional[type], current_value: Any) -> Any:
    if isinstance(current_value, Enum):
        return _coerce_enum(type(current_value), value)
    if isinstance(field_type, type) and issubclass(field_type, Enum):
        return _coerce_enum(field_type, value)  # pragma: no cover - defensive
    return value


def _coerce_enum(enum_cls: Type[_EnumT], value: Any) -> _EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        for member in enum_cls:
            if value.lower() in {member.value.lower(), member.name.lower()}:
                return member
    raise ValueError(
        f"Invalid value '{value}' for {enum_cls.__name__}. Options: {[member.value for member in enum_cls]}"
    )


def _serialize(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {key: _serialize(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_serialize(item) for item in obj]
    return obj

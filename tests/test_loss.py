import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loss import joined_loss, true_sigreg, vicreg_reg


def _views(n_views=2, B=256, K=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((n_views, B, K), generator=g)


def test_sigreg_path_matches_manual_composition():
    """Default reg_type must reproduce the pre-existing objective exactly."""
    z_views = _views()
    z_target = z_views.mean(dim=0)
    lambda_reg = 0.4

    total, pred, reg = joined_loss(z_views, z_target, 7, lambda_reg)

    expected_pred = (z_target - z_views).square().mean()
    expected_reg = torch.stack([true_sigreg(e, 7) for e in z_views]).mean()
    assert torch.allclose(pred, expected_pred)
    assert torch.allclose(reg, expected_reg)
    assert torch.allclose(total, expected_pred + lambda_reg * expected_reg)


def test_vicreg_near_zero_for_isotropic_input():
    """Unit-variance, decorrelated input already satisfies both terms."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn((8192, 8), generator=g)

    assert vicreg_reg(x).item() == pytest.approx(0.0, abs=0.5)


def test_vicreg_variance_saturates_on_collapse():
    """Identical rows -> std ~sqrt(eps) -> hinge saturates near var_coeff."""
    eps = 1e-4
    x = torch.ones((64, 16)) * 3.0

    loss = vicreg_reg(x, var_coeff=25.0, cov_coeff=1.0, eps=eps)

    # std floors at sqrt(eps)=0.01, so the hinge tops out at 1-0.01
    assert loss.item() == pytest.approx(25.0 * (1 - eps**0.5), rel=1e-3)


def test_vicreg_covariance_penalizes_correlated_dims():
    """Duplicated columns are perfectly correlated -> off-diagonal penalty."""
    g = torch.Generator().manual_seed(2)
    col = torch.randn((4096, 1), generator=g)
    x = col.repeat(1, 4)  # unit variance per dim, fully correlated

    cov_only = vicreg_reg(x, var_coeff=0.0, cov_coeff=1.0)

    # 4x4 all-ones covariance: 12 off-diagonal entries of 1, divided by K=4
    assert cov_only.item() == pytest.approx(3.0, rel=0.05)


def test_vicreg_survives_bf16_autocast():
    """Regression: the covariance matmul must not be re-cast to bf16.

    matmul is on autocast's bf16 op list, so an .float() cast alone would be
    undone by the surrounding autocast block in the training step.
    """
    g = torch.Generator().manual_seed(3)
    x = torch.randn((512, 16), generator=g)

    plain = vicreg_reg(x)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast = vicreg_reg(x)

    assert autocast.dtype == torch.float32
    assert autocast.item() == pytest.approx(plain.item(), rel=1e-6)


def test_joined_loss_dispatches_on_reg_type():
    z_views = _views()
    z_target = z_views.mean(dim=0)

    _, _, sig = joined_loss(z_views, z_target, 0, 0.4, reg_type="sigreg")
    _, _, vic = joined_loss(z_views, z_target, 0, 0.4, reg_type="vicreg")

    expected = torch.stack([vicreg_reg(e) for e in z_views]).mean()
    assert torch.allclose(vic, expected)
    assert not torch.allclose(vic, sig)


def test_vicreg_var_only_equals_vicreg_with_zero_cov():
    z_views = _views()
    z_target = z_views.mean(dim=0)

    _, _, var_only = joined_loss(z_views, z_target, 0, 0.4, reg_type="vicreg_var_only")
    _, _, zero_cov = joined_loss(
        z_views, z_target, 0, 0.4, reg_type="vicreg", cov_coeff=0.0
    )

    assert torch.allclose(var_only, zero_cov)


def test_vicreg_var_only_ignores_cov_coeff():
    """cov_coeff must have no effect in var-only mode, however large."""
    z_views = _views()
    z_target = z_views.mean(dim=0)

    _, _, a = joined_loss(z_views, z_target, 0, 0.4, reg_type="vicreg_var_only")
    _, _, b = joined_loss(
        z_views, z_target, 0, 0.4, reg_type="vicreg_var_only", cov_coeff=1000.0
    )

    assert torch.allclose(a, b)


def test_vicreg_var_only_is_blind_to_correlation():
    """Unit-variance but fully correlated dims cost nothing without the cov term.

    This is the failure mode the covariance term exists to catch, so it doubles as
    a check that dropping it really does drop that pressure.
    """
    g = torch.Generator().manual_seed(4)
    col = torch.randn((4096, 1), generator=g)
    x = col.repeat(1, 4)  # rank 1, but every dim has variance 1

    var_only = vicreg_reg(x, var_coeff=25.0, cov_coeff=0.0)
    full = vicreg_reg(x, var_coeff=25.0, cov_coeff=1.0)

    assert var_only.item() == pytest.approx(0.0, abs=0.05)
    assert full.item() > 2.0


def test_joined_loss_rejects_unknown_reg_type():
    z_views = _views()
    with pytest.raises(ValueError, match="bogus"):
        joined_loss(z_views, z_views.mean(dim=0), 0, 0.4, reg_type="bogus")


def test_config_reg_type_defaults_and_coerces():
    from config import ExperimentConfig, RegType, TrainingConfig

    assert TrainingConfig().reg_type is RegType.SIGREG
    assert RegType.VICREG_VAR_ONLY == "vicreg_var_only"
    # str-Enum members compare equal to their value, which loss.py relies on
    assert RegType.VICREG == "vicreg"

    cfg = ExperimentConfig()
    cfg.apply_overrides(["train.reg_type=vicreg", "train.vicreg_var_coeff=10"])
    assert cfg.train.reg_type is RegType.VICREG
    assert cfg.train.vicreg_var_coeff == 10
    assert cfg.to_dict()["train"]["reg_type"] == "vicreg"


def test_pre_existing_config_file_still_loads(tmp_path):
    """Configs written before reg_type existed must load and stay on SIGReg."""
    import yaml

    from config import ExperimentConfig, RegType

    old_config = tmp_path / "old.yaml"
    old_config.write_text(
        yaml.safe_dump({"train": {"lambda_reg": 0.4, "batch_size": 1024}})
    )

    cfg = ExperimentConfig()
    cfg.apply_yaml(str(old_config))

    assert cfg.train.reg_type is RegType.SIGREG
    assert cfg.train.lambda_reg == 0.4
    assert cfg.train.vicreg_var_coeff == 25.0

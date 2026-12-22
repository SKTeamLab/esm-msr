"""Tests for the learnable pre-Tobit SigmoidRangeHead (--sigmoid_head)."""
import types
import numpy as np
import pytest
import torch

from esm_msr import config, losses, models, training, val_stats


def test_sigmoid_range_head_bounds_init_and_monotonicity():
    head = models.SigmoidRangeHead(lo=-1.0, hi=5.0)
    assert head.lo == -1.0 and head.hi == 5.0
    # Identity tangent at midpoint (2.0): g(2.0) == 2.0 and g'(2.0) == 1.0
    z_mid = torch.tensor([2.0], requires_grad=True)
    y_mid = head(z_mid)
    assert torch.isclose(y_mid, torch.tensor([2.0]), atol=1e-5)
    y_mid.backward()
    assert torch.isclose(z_mid.grad, torch.tensor([1.0]), atol=1e-4)

    # Strictly inside (-1, 5) even for extreme latent predictions, and strictly monotonic
    z = torch.linspace(-50.0, 50.0, 201)
    y = head(z)
    assert bool((y >= -1.0).all() and (y <= 5.0).all())
    assert float(head(torch.tensor(-10.0))) > -1.0
    assert float(head(torch.tensor(15.0))) < 5.0
    assert bool((y[1:] >= y[:-1]).all())
    # Interior strictly increasing
    z_int = torch.linspace(-5.0, 9.0, 100)
    y_int = head(z_int)
    assert bool((y_int[1:] > y_int[:-1]).all())

    # Numpy helper matches torch forward
    g_np = head.numpy_fn()
    np.testing.assert_allclose(g_np(z.numpy()), y.detach().numpy(), atol=1e-6)


def test_sigmoid_head_reg_loss_gradients_through_tobit():
    """Post-calibration, pre-Tobit routing propagates finite gradients to both SigmoidRangeHead and upstream latent ddG."""
    mod = training.ESM3EpistasisLightningModule.__new__(training.ESM3EpistasisLightningModule)
    mod.reg_nll = 'tobit'
    mod.tobit_params = dict(sigma_y=0.28, mu_f=-0.14, sigma_f=0.5)
    mod.model = types.SimpleNamespace(sigmoid_head=models.SigmoidRangeHead(lo=-1.0, hi=5.0))

    pred = torch.tensor([-6.0, -1.5, 0.2, 2.5, 5.0], dtype=torch.float32, requires_grad=True)
    dgwt = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float32)
    target = torch.tensor([-3.0, -1.8, 0.1, 2.0, 3.0], dtype=torch.float32)
    bound = torch.tensor([-3.0, 0.0, 0.0, 0.0, 3.0], dtype=torch.float32)
    cens = torch.tensor([-1, 0, 0, 0, 1], dtype=torch.long)  # includes <-1, ordinary/floor, and >5
    mask = torch.ones(5, dtype=torch.bool)

    loss_term, val, cnt = mod._reg_loss(pred, target, bound, cens, mask, 5.0, dgwt)
    assert cnt == 5.0
    assert torch.isfinite(loss_term)
    loss_term.backward()

    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert float(pred.grad.abs().sum()) > 0.0
    assert mod.model.sigmoid_head.raw_slope.grad is not None and torch.isfinite(mod.model.sigmoid_head.raw_slope.grad)
    assert mod.model.sigmoid_head.center.grad is not None and torch.isfinite(mod.model.sigmoid_head.center.grad)


def test_obs_link_composes_sigmoid_and_tobit_and_summary():
    mod = training.ESM3EpistasisLightningModule.__new__(training.ESM3EpistasisLightningModule)
    mod.reg_nll = 'tobit'
    mod.tobit_params = dict(sigma_y=0.28, mu_f=-0.14, sigma_f=0.5)
    sig = models.SigmoidRangeHead(lo=-1.0, hi=5.0)
    mod.model = types.SimpleNamespace(sigmoid_head=sig)

    z = np.array([-8.0, -1.0, 2.0, 5.0, 12.0])
    expected = val_stats.tobit_link(0.28, -0.14, 0.5)(sig.numpy_fn()(z))
    np.testing.assert_allclose(mod.obs_link(z), expected, atol=1e-7)

    summary = mod.obs_link_summary()
    assert summary['kind'] == 'sigmoid_tobit'
    assert summary['sigmoid_head']['lo'] == -1.0
    assert summary['sigmoid_head']['hi'] == 5.0

    # Removing the sigmoid head restores plain Tobit link
    mod.model.sigmoid_head = None
    np.testing.assert_allclose(mod.obs_link(z), val_stats.tobit_link(0.28, -0.14, 0.5)(z), atol=1e-7)
    assert mod.obs_link_summary()['kind'] == 'tobit'


def test_sigmoid_head_with_mse_reg_nll_none():
    """--sigmoid_head --reg_nll none keeps '<-1'/'>5' range-tagged cells, targeting their (-1/+5) asymptotes."""
    from esm_msr import censoring
    mod = training.ESM3EpistasisLightningModule.__new__(training.ESM3EpistasisLightningModule)
    mod.reg_nll = 'none'
    mod.reg_exclude_range = False
    sig = models.SigmoidRangeHead(lo=-1.0, hi=5.0)
    mod.model = types.SimpleNamespace(sigmoid_head=sig)

    # _block_ctx keeps SRC_RANGE items when sigmoid_head is active under reg_nll='none'
    lab = {
        'y': torch.tensor([-3.0, 0.1, 3.0]),
        'dG_wt': torch.tensor([2.0, 2.0, 2.0]),
        'bound': torch.tensor([-3.0, 0.0, 3.0]),  # off+bound = [-1.0, 2.0, +5.0]
        'cens': torch.tensor([-1, 0, 1], dtype=torch.long),
        'cens_src': torch.tensor([censoring.SRC_RANGE, censoring.SRC_NONE, censoring.SRC_RANGE], dtype=torch.long),
    }
    ctx = mod._block_ctx(lab, [])
    assert bool(ctx.obs_reg.all())

    pred = torch.tensor([-12.0, 0.0, 12.0], dtype=torch.float32, requires_grad=True)
    loss_term, val, cnt = mod._reg_loss(pred, ctx.y_safe, ctx.bound, ctx.cens_reg, ctx.obs_reg, 3.0, ctx.dG_wt)
    y_abs_expected = torch.tensor([-1.0, 2.1, 5.0])
    expected = ((sig(ctx.dG_wt + pred) - y_abs_expected) ** 2).mean()
    assert torch.isclose(loss_term, expected, atol=1e-6)
    # Deeply negative / positive predictions incur ~0 loss on <-1 / >5 asymptotes
    assert float((sig(torch.tensor(-10.0)) - (-1.0)) ** 2) < 1e-4
    assert float((sig(torch.tensor(14.0)) - 5.0) ** 2) < 1e-4
    loss_term.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert sig.raw_slope.grad is not None and sig.center.grad is not None

    z = np.array([-6.0, 2.0, 8.0])
    np.testing.assert_allclose(mod.obs_link(z), sig.numpy_fn()(z), atol=1e-7)
    assert mod.obs_link_summary()['kind'] == 'sigmoid_range'


def test_config_and_checkpoint_filter_for_sigmoid_head():
    args = config.parse_arguments(['--experiment_name', 'x', '--sigmoid_head', '--sigmoid_range', '-1.0', '5.0'])
    assert args.sigmoid_head is True
    assert args.sigmoid_range == [-1.0, 5.0]
    assert args.sigmoid_lr_mult == pytest.approx(5.0)

    args_default = config.parse_arguments(['--experiment_name', 'x'])
    assert args_default.sigmoid_head is False

    # on_save_checkpoint retains sigmoid_head entries alongside lora/calibration/tobit
    mod = training.ESM3EpistasisLightningModule.__new__(training.ESM3EpistasisLightningModule)
    ckpt = {
        'state_dict': {
            'model.model.base.weight': torch.zeros(2),
            'model.lora_A.weight': torch.ones(2),
            'model.calibration_head_wt.raw_scale': torch.ones(1),
            'model.sigmoid_head.raw_slope': torch.tensor(0.5),
            'model.sigmoid_head.center': torch.tensor(2.0),
        }
    }
    mod.on_save_checkpoint(ckpt)
    kept = set(ckpt['state_dict'].keys())
    assert 'model.sigmoid_head.raw_slope' in kept
    assert 'model.sigmoid_head.center' in kept
    assert 'model.model.base.weight' not in kept

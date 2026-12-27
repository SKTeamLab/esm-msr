"""Unit tests for --zero_shot, per-head LoRA alpha, per-head masking, and manual calibration overrides."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from esm_msr.inference import (
    apply_lora_alpha_overrides,
    build_zeroshot_lora_config,
    parse_hparams_to_lora_config,
    resolve_effective_mask_strategy,
    warn_sigma_zero_settings,
)
from esm_msr.models import CalibrationHead, MSRModel, _ScaleSource


def _make_stub_msr(*, adapter_mode: str = 'dual', disable_calibration: bool = False, tie_mt_scale: bool = False):
    model = MSRModel.__new__(MSRModel)
    torch.nn.Module.__init__(model)
    model.adapter_mode = adapter_mode
    model.lora_mode = 'ensemble'
    model.dtype = torch.float32
    model.log_likelihood = False
    model.plddt_mode = 'one'
    model.sequence_only = False
    model.native_cond_mt_input = False
    model.mask_native_cond_struct = False
    model.fused_antisymmetric = False
    model.epistasis_weight = 0.5
    model.disable_calibration = disable_calibration

    cal_wt = CalibrationHead(init_scale=0.34, init_bias=-0.15, requires_grad=False, per_mutation=True)
    cal_mt = CalibrationHead(init_scale=0.22, init_bias=0.05, requires_grad=False, per_mutation=True)
    if tie_mt_scale:
        cal_mt.scale_ref = _ScaleSource(cal_wt)

    if adapter_mode == 'fused':
        model.calibration_head_fused = cal_wt
    else:
        model.calibration_head_wt = cal_wt
        model.calibration_head_mt = cal_mt
    model.eval()
    return model


def test_calibration_head_set_parameters_and_detach_tie():
    wt = CalibrationHead(init_scale=0.34, init_bias=-0.15, per_mutation=True)
    mt = CalibrationHead(init_scale=0.22, init_bias=0.05, per_mutation=True)
    mt.scale_ref = _ScaleSource(wt)
    assert float(mt.scale) == pytest.approx(0.34, abs=1e-5)

    # Updating WT scale propagates while still tied
    wt.set_parameters(scale=0.80, bias=-0.25)
    assert float(wt.scale) == pytest.approx(0.80, abs=1e-5)
    assert float(wt.bias) == pytest.approx(-0.25, abs=1e-6)
    assert float(mt.scale) == pytest.approx(0.80, abs=1e-5)

    # Explicitly setting MT scale detaches scale_ref so MT takes its own manual slope
    mt.set_parameters(scale=1.25, bias=0.40)
    assert mt.scale_ref is None
    assert float(mt.scale) == pytest.approx(1.25, abs=1e-5)
    assert float(mt.bias) == pytest.approx(0.40, abs=1e-6)
    assert float(wt.scale) == pytest.approx(0.80, abs=1e-5)

    # Reject invalid scale/bias values
    with pytest.raises(ValueError):
        wt.set_parameters(scale=0.0)
    with pytest.raises(ValueError):
        wt.set_parameters(scale=-0.5)
    with pytest.raises(ValueError):
        wt.set_parameters(scale=float('nan'))
    with pytest.raises(ValueError):
        wt.set_parameters(bias=float('inf'))


def test_msr_model_apply_calibration_overrides():
    # Dual mode: independent WT/MT overrides + partial override
    m = _make_stub_msr(adapter_mode='dual', disable_calibration=False, tie_mt_scale=True)
    assert m.apply_calibration_overrides() is False

    assert m.apply_calibration_overrides(scale_wt=0.50, bias_wt=-0.10, scale_mt=0.75, bias_mt=0.20) is True
    assert float(m.calibration_head_wt.scale) == pytest.approx(0.50, abs=1e-5)
    assert float(m.calibration_head_wt.bias) == pytest.approx(-0.10, abs=1e-6)
    assert float(m.calibration_head_mt.scale) == pytest.approx(0.75, abs=1e-5)
    assert float(m.calibration_head_mt.bias) == pytest.approx(0.20, abs=1e-6)
    assert m.calibration_head_mt.scale_ref is None

    # Verify forward calibration uses overridden parameters (per_mutation=True: scale*x + n*bias)
    x = torch.tensor([2.0, -4.0])
    n = torch.tensor([1, 2])
    assert torch.allclose(m.calibration_head_wt(x, n), torch.tensor([0.50 * 2.0 - 0.10, 0.50 * -4.0 - 0.20]), atol=1e-4)
    assert torch.allclose(m.calibration_head_mt(x, n), torch.tensor([0.75 * 2.0 + 0.20, 0.75 * -4.0 + 0.40]), atol=1e-4)

    # Conflict with disable_calibration=True
    m_dis = _make_stub_msr(adapter_mode='dual', disable_calibration=True)
    with pytest.raises(ValueError, match="disable_calibration"):
        m_dis.apply_calibration_overrides(scale_wt=0.5)

    # Fused mode: matching WT/MT succeeds, conflicting WT/MT raises
    m_fused = _make_stub_msr(adapter_mode='fused', disable_calibration=False)
    assert m_fused.apply_calibration_overrides(scale_wt=0.6, bias_wt=0.1, scale_mt=0.6, bias_mt=0.1) is True
    assert float(m_fused.calibration_head_fused.scale) == pytest.approx(0.6, abs=1e-5)
    assert float(m_fused.calibration_head_fused.bias) == pytest.approx(0.1, abs=1e-6)
    with pytest.raises(ValueError, match="Fused adapter mode"):
        m_fused.apply_calibration_overrides(scale_wt=0.6, scale_mt=0.9)


def test_per_head_lora_alpha_overrides_and_hparams_parsing(tmp_path):
    hp = tmp_path / 'hparams.yaml'
    hp.write_text(yaml.safe_dump({
        'lora_rank_wt': 2, 'lora_alpha_wt': 4, 'lora_dropout_wt': 0.1,
        'lora_rank_mt': 16, 'lora_alpha_mt': 16, 'lora_dropout_mt': 0.1,
    }))

    # Tied sigma preserves 1:4 ratio (4*0.5=2.0, 16*0.5=8.0)
    cfg_sigma = parse_hparams_to_lora_config(str(hp), sigma=0.5)
    assert cfg_sigma['wt_config']['lora_alpha'] == pytest.approx(2.0)
    assert cfg_sigma['mt_config']['lora_alpha'] == pytest.approx(8.0)

    # Direct per-head alpha overrides decouple WT and MT independently
    cfg_both = parse_hparams_to_lora_config(str(hp), sigma=0.5, lora_alpha_wt=0.0, lora_alpha_mt=12.5)
    assert cfg_both['wt_config']['lora_alpha'] == pytest.approx(0.0)
    assert cfg_both['mt_config']['lora_alpha'] == pytest.approx(12.5)

    # Partial override: only MT overridden -> WT still uses sigma scaling
    cfg_partial = parse_hparams_to_lora_config(str(hp), sigma=0.5, lora_alpha_mt=3.0)
    assert cfg_partial['wt_config']['lora_alpha'] == pytest.approx(2.0)
    assert cfg_partial['mt_config']['lora_alpha'] == pytest.approx(3.0)

    # Negative alpha rejected
    with pytest.raises(AssertionError):
        apply_lora_alpha_overrides({'lora_alpha': 4}, {'lora_alpha': 16}, lora_alpha_wt=-1.0)
    with pytest.raises(AssertionError):
        apply_lora_alpha_overrides({'lora_alpha': 4}, {'lora_alpha': 16}, lora_alpha_mt=-0.1)


def test_build_zeroshot_lora_config():
    cfg = build_zeroshot_lora_config(seed=7)
    assert cfg['seed'] == 7
    assert cfg['wt_config']['lora_alpha'] == 0.0
    assert cfg['mt_config']['lora_alpha'] == 0.0
    assert cfg['wt_config']['lora_rank'] == 1
    assert cfg['mt_config']['lora_rank'] == 1


def test_resolve_effective_mask_strategy_precedence():
    # Checkpoint default preserved when no overrides passed
    assert resolve_effective_mask_strategy(None) is None
    assert resolve_effective_mask_strategy('independent') == 'independent'
    assert resolve_effective_mask_strategy({'wt': None, 'mt': 'independent'}) == {'wt': None, 'mt': 'independent'}

    # Zero-shot defaults to 'independent', overridable by explicit flags
    assert resolve_effective_mask_strategy(None, zero_shot=True) == 'independent'
    assert resolve_effective_mask_strategy(None, mask_strategy='marginal', zero_shot=True) == 'marginal'
    assert resolve_effective_mask_strategy(None, mask_strategy='none', zero_shot=True) is None
    assert resolve_effective_mask_strategy(None, mask_strategy_wt='none', zero_shot=True) == {'wt': None, 'mt': 'independent'}

    # Symmetric 'none' forces unmasked even when checkpoint defaulted to masked
    assert resolve_effective_mask_strategy('independent', mask_strategy='none') is None

    # Per-head flag preserves the other pass from checkpoint (or symmetric override)
    assert resolve_effective_mask_strategy(
        {'wt': 'marginal', 'mt': 'independent'}, mask_strategy_mt='none'
    ) == {'wt': 'marginal', 'mt': None}
    assert resolve_effective_mask_strategy(
        None, mask_strategy='marginal', mask_strategy_mt='independent'
    ) == {'wt': 'marginal', 'mt': 'independent'}
    assert resolve_effective_mask_strategy(
        None, mask_strategy_wt='independent', mask_strategy_mt='independent'
    ) == 'independent'


def test_warn_sigma_zero_settings_with_per_head_alphas():
    # Both alphas explicitly 0 triggers all 3 warnings when unmasked (calibration + plddt + mask_strategy)
    msgs = warn_sigma_zero_settings(
        sigma=1.0, disable_calibration=False, plddt_mode='zero',
        has_checkpoint=True, lora_alpha_wt=0.0, lora_alpha_mt=0.0,
    )
    assert len(msgs) == 3

    # With independent masking, only calibration + plddt warnings fire
    msgs_indep = warn_sigma_zero_settings(
        sigma=1.0, disable_calibration=False, plddt_mode='zero',
        has_checkpoint=True, lora_alpha_wt=0.0, lora_alpha_mt=0.0, mask_strategy='independent',
    )
    assert len(msgs_indep) == 2

    # Per-head asymmetric masking with one unmasked head still warns
    msgs_asym = warn_sigma_zero_settings(
        sigma=1.0, disable_calibration=True, plddt_mode='one',
        has_checkpoint=True, lora_alpha_wt=0.0, lora_alpha_mt=0.0,
        mask_strategy={'wt': None, 'mt': 'independent'},
    )
    assert len(msgs_asym) == 1
    assert 'mask_strategy' in msgs_asym[0]

    # Only one head 0 -> not a full zero-shot run -> no warning
    msgs_one = warn_sigma_zero_settings(
        sigma=1.0, disable_calibration=False, plddt_mode='zero',
        has_checkpoint=True, lora_alpha_wt=0.0, lora_alpha_mt=16.0,
    )
    assert msgs_one == []

    # sigma=0 overridden by nonzero per-head alphas -> no warning
    msgs_override = warn_sigma_zero_settings(
        sigma=0.0, disable_calibration=False, plddt_mode='zero',
        has_checkpoint=True, lora_alpha_wt=4.0, lora_alpha_mt=16.0,
    )
    assert msgs_override == []


def test_fast_doubles_cli_parser_and_conflict_validation(tmp_path):
    fd_path = Path(__file__).resolve().parents[1] / "ChimeraX-ESM_MSR" / "src" / "fast_doubles.py"
    spec = importlib.util.spec_from_file_location("fast_doubles_mod", str(fd_path))
    assert spec is not None and spec.loader is not None
    fd_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fd_mod)

    parser = fd_mod._build_arg_parser()
    # Zero-shot without --checkpoint_path parses cleanly
    ns = parser.parse_args([
        "--repo_dir", ".", "--pdb_file", "x.pdb", "--output_csv", "out.csv",
        "--zero_shot", "--mask_strategy", "independent", "--plddt_mode", "one", "--disable_calibration",
    ])
    assert ns.zero_shot is True
    assert ns.checkpoint_path is None
    assert ns.plddt_mode == "one"
    assert ns.disable_calibration is True

    # Per-head alpha, per-head masking, and manual calibration flags parse cleanly
    ns_adv = parser.parse_args([
        "--repo_dir", ".", "--pdb_file", "x.pdb", "--output_csv", "out.csv",
        "--checkpoint_path", "ckpt.safetensors",
        "--lora_alpha_wt", "2.5", "--lora_alpha_mt", "12.0",
        "--mask_strategy_wt", "none", "--mask_strategy_mt", "independent",
        "--plddt_mode", "infer",
        "--cal_scale_wt", "0.4", "--cal_bias_wt", "-0.1",
        "--cal_scale_mt", "0.3", "--cal_bias_mt", "0.05",
    ])
    assert ns_adv.lora_alpha_wt == 2.5 and ns_adv.lora_alpha_mt == 12.0
    assert ns_adv.mask_strategy_wt == "none" and ns_adv.mask_strategy_mt == "independent"
    assert ns_adv.cal_scale_wt == 0.4 and ns_adv.cal_bias_mt == 0.05

    # Conflict checks in main() fail fast before filesystem work
    with pytest.raises(SystemExit):
        fd_mod.main([
            "--repo_dir", ".", "--pdb_file", "x.pdb", "--output_csv", "out.csv",
            "--zero_shot", "--checkpoint_path", "ckpt.safetensors",
        ])
    with pytest.raises(SystemExit):
        fd_mod.main([
            "--repo_dir", ".", "--pdb_file", "x.pdb", "--output_csv", "out.csv",
            "--checkpoint_path", "ckpt.safetensors",
            "--disable_calibration", "--cal_scale_wt", "0.5",
        ])

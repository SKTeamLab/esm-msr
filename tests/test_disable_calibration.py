"""Unit tests for --disable_calibration and sigma=0 zero-shot guardrails."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

from esm_msr.inference import warn_sigma_zero_settings
from esm_msr.models import CalibrationHead, MSRModel


def _make_stub_msr(*, adapter_mode: str = 'dual', disable_calibration: bool = False):
    """Lightweight MSRModel stub with deterministic fake logits and non-identity calibration heads."""
    model = MSRModel.__new__(MSRModel)
    torch.nn.Module.__init__(model)
    model.adapter_mode = adapter_mode
    model.lora_mode = 'ensemble'
    model.dtype = torch.float32
    model.log_likelihood = False
    model.plddt_mode = 'one'
    model.use_plddt = False
    model.default_plddt_one = True
    model.sequence_only = False
    model.native_cond_mt_input = False
    model.mask_native_cond_struct = False
    model.fused_antisymmetric = False
    model.epistasis_weight = 0.5
    model.disable_calibration = disable_calibration
    model.sequence_tokenizer = SimpleNamespace(mask_token_id=32)

    # Deterministic logits depending only on sequence tokens (so independent masking matches WT/MT on singles)
    def fake_forward(sequence_tokens, structure_coords=None, structure_tokens=None, per_res_plddt=None, **kw):
        B, L = sequence_tokens.shape
        # Produce reproducible per-(pos, token_id) logits driven by sequence_tokens
        base = torch.arange(33, dtype=torch.float32, device=sequence_tokens.device).view(1, 1, 33)
        pos_w = torch.arange(L, dtype=torch.float32, device=sequence_tokens.device).view(1, L, 1)
        ctx = sequence_tokens.float().sum(dim=1, keepdim=True).unsqueeze(-1) * 0.01
        logits = (pos_w + 1.0) * 0.25 * base + ctx
        return SimpleNamespace(sequence_logits=logits)

    fake_peft = SimpleNamespace(model=fake_forward, training=False)
    model.model = fake_peft
    model.peft_wt = fake_peft
    model.peft_mt = fake_peft
    model.peft_fused = fake_peft

    # Distinct non-identity calibration heads (mimicking trained ESM-MSR checkpoint: scale_wt=0.34, scale_mt=0.22)
    cal_wt = CalibrationHead(init_scale=0.34, init_bias=-0.15, requires_grad=False, per_mutation=True)
    cal_mt = CalibrationHead(init_scale=0.22, init_bias=0.05, requires_grad=False, per_mutation=True)
    if adapter_mode == 'fused':
        model.calibration_head_fused = cal_wt
    else:
        model.calibration_head_wt = cal_wt
        model.calibration_head_mt = cal_mt
    model.eval()
    return model


def test_forward_partitioned_disable_calibration_returns_raw_llr():
    batch = {
        'wt_sequence_tokens': torch.tensor([[0, 5, 6, 7, 2]]),
        'mt_sequence_tokens': torch.tensor([[0, 5, 9, 7, 2]]),
        'mut_pos': torch.tensor([[2]]),
        'wt_id': torch.tensor([[6]]),
        'mt_id': torch.tensor([[9]]),
        'mut_mask': torch.tensor([[True]]),
        'coords': None,
        'structure_tokens': None,
        'plddt': None,
    }
    m_cal = _make_stub_msr(disable_calibration=False)
    m_raw = _make_stub_msr(disable_calibration=True)

    out_cal_wt = m_cal.forward_partitioned(batch, pass_type='wt')
    out_raw_wt = m_raw.forward_partitioned(batch, pass_type='wt')
    out_raw_mt = m_raw.forward_partitioned(batch, pass_type='mt')

    # With calibration active, pred_calibrated != pred_raw
    assert not torch.allclose(out_cal_wt['pred_calibrated'], out_cal_wt['pred_raw'])
    # With calibration disabled, pred_calibrated == pred_raw identically for both WT and MT
    assert torch.equal(out_raw_wt['pred_calibrated'], out_raw_wt['pred_raw'])
    assert torch.equal(out_raw_mt['pred_calibrated'], out_raw_mt['pred_raw'])
    assert torch.equal(out_raw_wt['pred_raw'], out_cal_wt['pred_raw'])


def test_score_screening_batch_disable_calibration_eliminates_single_offset_under_independent():
    wt_seq = torch.tensor([[0, 5, 6, 7, 2]])
    mut_pos = torch.tensor([[2]])
    wt_id = torch.tensor([[6]])
    mt_id = torch.tensor([[9]])
    mut_mask = torch.tensor([[True]])

    m_cal = _make_stub_msr(disable_calibration=False)
    m_raw = _make_stub_msr(disable_calibration=True)

    res_cal = m_cal.score_screening_batch(
        wt_seq, mut_pos, wt_id, mt_id, mut_mask, mask_strategy='independent', quiet=True
    )
    res_raw = m_raw.score_screening_batch(
        wt_seq, mut_pos, wt_id, mt_id, mut_mask, mask_strategy='independent', quiet=True
    )

    # With different WT/MT calibration heads active, WT != MT on a single mutant even under independent masking
    assert not torch.allclose(res_cal['wt_lora_pred'], res_cal['mt_lora_pred'])
    # With disable_calibration=True, WT == MT == combined identically on a single mutant under independent masking
    assert torch.allclose(res_raw['wt_lora_pred'], res_raw['mt_lora_pred'])
    assert torch.allclose(res_raw['wt_lora_pred'], res_raw['combined_pred'])


def test_warn_sigma_zero_settings_cases(caplog):
    with caplog.at_level(logging.WARNING):
        # 1. sigma=1 -> no warnings regardless of flags
        assert warn_sigma_zero_settings(sigma=1.0, disable_calibration=False, plddt_mode='zero') == []

        # 2. Naive sigma=0 on ESM3 with calibration active, plddt_mode='zero', and unmasked -> ALL 3 warnings
        caplog.clear()
        msgs = warn_sigma_zero_settings(sigma=0.0, disable_calibration=False, plddt_mode='zero', has_checkpoint=True)
        assert len(msgs) == 3
        assert any('disable_calibration' in m for m in msgs)
        assert any('plddt_mode' in m for m in msgs)
        assert any('mask_strategy' in m and 'self-copying' in m and '--mask_strategy independent' in m for m in msgs)
        assert len(caplog.records) == 3

        # 2b. sigma=0 with calibration active and plddt_mode='zero', but independent masking -> 2 warnings
        caplog.clear()
        msgs_masked = warn_sigma_zero_settings(
            sigma=0.0, disable_calibration=False, plddt_mode='zero', has_checkpoint=True, mask_strategy='independent'
        )
        assert len(msgs_masked) == 2
        assert any('disable_calibration' in m for m in msgs_masked)
        assert any('plddt_mode' in m for m in msgs_masked)
        assert len(caplog.records) == 2

        # 3. Clean true zero-shot ESM3 (disable_calibration=True, plddt_mode='one', mask_strategy='independent') -> NO warnings
        caplog.clear()
        msgs_clean = warn_sigma_zero_settings(
            sigma=0.0, disable_calibration=True, plddt_mode='one', has_checkpoint=True, mask_strategy='independent'
        )
        assert msgs_clean == []
        assert len(caplog.records) == 0
        assert warn_sigma_zero_settings(
            sigma=0.0, disable_calibration=True, plddt_mode='one', has_checkpoint=True,
            mask_strategy={'wt': 'independent', 'mt': 'independent'},
        ) == []

        # 3b. Unmasked ESM3 even with --disable_calibration --plddt_mode one -> self-copying mask_strategy warning
        for bad_mask in (None, 'none', 'marginal', {'wt': None, 'mt': 'independent'}):
            caplog.clear()
            msgs_unmasked_esm3 = warn_sigma_zero_settings(
                sigma=0.0, disable_calibration=True, plddt_mode='one', has_checkpoint=True, mask_strategy=bad_mask
            )
            assert len(msgs_unmasked_esm3) == 1
            assert 'mask_strategy' in msgs_unmasked_esm3[0]
            assert 'self-copying' in msgs_unmasked_esm3[0]
            assert '--mask_strategy independent' in msgs_unmasked_esm3[0]
            assert len(caplog.records) == 1

        # 4. sigma=0 with no checkpoint, plddt_mode='zero', independent masking -> only plddt warning
        caplog.clear()
        msgs_nockpt = warn_sigma_zero_settings(
            sigma=0.0, disable_calibration=False, plddt_mode='zero', has_checkpoint=False, mask_strategy='independent'
        )
        assert len(msgs_nockpt) == 1
        assert 'plddt_mode' in msgs_nockpt[0]

        # 5. sigma=0 with sequence_only=True, disable_calibration=True, independent masking -> no warnings
        msgs_seq = warn_sigma_zero_settings(
            sigma=0.0, disable_calibration=True, plddt_mode='zero', sequence_only=True, mask_strategy='independent'
        )
        assert msgs_seq == []

        # 6. Unmasked ESMC with sigma=0 -> warns on unmasked self-copying (skips pLDDT); independent -> clean
        caplog.clear()
        msgs_esmc_unmasked = warn_sigma_zero_settings(
            sigma=0.0, disable_calibration=True, plddt_mode='zero', has_checkpoint=False,
            backbone='esmc_600m', mask_strategy=None,
        )
        assert len(msgs_esmc_unmasked) == 1
        assert 'mask_strategy' in msgs_esmc_unmasked[0]
        assert 'self-copying' in msgs_esmc_unmasked[0]
        assert 'plddt_mode' not in msgs_esmc_unmasked[0]
        assert warn_sigma_zero_settings(
            sigma=0.0, disable_calibration=True, plddt_mode='zero', has_checkpoint=False,
            backbone='esmc_600m', mask_strategy='independent',
        ) == []


def test_config_disable_calibration_flag():
    from esm_msr import config

    a_default = config.parse_arguments(['--experiment_name', 'x'])
    assert a_default.disable_calibration is False

    a_on = config.parse_arguments(['--experiment_name', 'x', '--disable_calibration'])
    assert a_on.disable_calibration is True

    a_off = config.parse_arguments(['--experiment_name', 'x', '--no-disable_calibration'])
    assert a_off.disable_calibration is False


def test_training_block_cal_helpers_identity_when_disabled():
    from esm_msr.training import ESM3EpistasisLightningModule

    raw = torch.tensor([[-1.5, 0.0, 2.25]], dtype=torch.float32, requires_grad=True)
    n = torch.tensor([[1, 0, 2]], dtype=torch.long)

    # Case 1: disable_calibration=True and calibration_head_* omitted (training path)
    mod_omitted = ESM3EpistasisLightningModule.__new__(ESM3EpistasisLightningModule)
    torch.nn.Module.__init__(mod_omitted)
    mod_omitted.model = SimpleNamespace(disable_calibration=True)

    for side in ('wt', 'mt'):
        cal_out = mod_omitted._block_cal(side)(raw, n)
        cal_sg_out = mod_omitted._block_cal_sg(side, raw, n)
        assert torch.equal(cal_out, raw)
        assert torch.equal(cal_sg_out, raw)
        assert cal_out.requires_grad
    assert mod_omitted._block_s_wt() == 1.0

    # Case 2: disable_calibration=True even if calibration_head_* attributes exist
    mod_present = ESM3EpistasisLightningModule.__new__(ESM3EpistasisLightningModule)
    torch.nn.Module.__init__(mod_present)
    mod_present.model = _make_stub_msr(disable_calibration=True)
    for side in ('wt', 'mt'):
        assert torch.equal(mod_present._block_cal(side)(raw, n), raw)
        assert torch.equal(mod_present._block_cal_sg(side, raw, n), raw)
    assert mod_present._block_s_wt() == 1.0


def test_parse_hparams_propagates_disable_calibration(tmp_path):
    from esm_msr.inference import parse_hparams_to_lora_config

    hp_on = tmp_path / 'hparams_on.yaml'
    hp_on.write_text('lora_rank_wt: 2\nlora_alpha_wt: 4\nlora_rank_mt: 16\nlora_alpha_mt: 16\ndisable_calibration: true\n')
    parsed_on = parse_hparams_to_lora_config(str(hp_on))
    assert parsed_on['disable_calibration'] is True

    hp_default = tmp_path / 'hparams_default.yaml'
    hp_default.write_text('lora_rank_wt: 2\nlora_alpha_wt: 4\nlora_rank_mt: 16\nlora_alpha_mt: 16\n')
    parsed_default = parse_hparams_to_lora_config(str(hp_default))
    assert parsed_default['disable_calibration'] is False


def test_load_lora_weights_strict_allows_missing_calibration_when_disabled(tmp_path):
    import pytest

    def _attach_dummy_loras(model):
        model.strict_loading = True
        model.peft_wt = torch.nn.Module()
        wt_holder = torch.nn.Module()
        wt_holder.register_parameter('wt_adapter', torch.nn.Parameter(torch.zeros(2, 2)))
        model.peft_wt.lora_A = wt_holder
        model.peft_mt = torch.nn.Module()
        mt_holder = torch.nn.Module()
        mt_holder.register_parameter('mt_adapter', torch.nn.Parameter(torch.zeros(2, 2)))
        model.peft_mt.lora_A = mt_holder

    ckpt_path = tmp_path / 'nocal.ckpt'
    torch.save({
        'state_dict': {
            'model.peft_wt.lora_A.wt_adapter': torch.ones(2, 2),
            'model.peft_mt.lora_A.mt_adapter': torch.full((2, 2), 2.0),
        }
    }, ckpt_path)

    # With disable_calibration=True, missing calibration_head_* keys must NOT raise KeyError
    m_disabled = _make_stub_msr(disable_calibration=True)
    _attach_dummy_loras(m_disabled)
    m_disabled.load_lora_weights(str(ckpt_path))
    assert torch.equal(m_disabled.peft_wt.lora_A.wt_adapter.data, torch.ones(2, 2))
    assert torch.equal(m_disabled.peft_mt.lora_A.mt_adapter.data, torch.full((2, 2), 2.0))

    # With disable_calibration=False, missing calibration_head_* keys MUST still raise KeyError
    m_enabled = _make_stub_msr(disable_calibration=False)
    _attach_dummy_loras(m_enabled)
    with pytest.raises(KeyError):
        m_enabled.load_lora_weights(str(ckpt_path))

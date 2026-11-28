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

        # 2. sigma=0 with calibration active and plddt_mode='zero' -> BOTH warnings
        caplog.clear()
        msgs = warn_sigma_zero_settings(sigma=0.0, disable_calibration=False, plddt_mode='zero', has_checkpoint=True)
        assert len(msgs) == 2
        assert any('disable_calibration' in m for m in msgs)
        assert any('plddt_mode' in m for m in msgs)
        assert len(caplog.records) == 2

        # 3. sigma=0 with disable_calibration=True and plddt_mode='one' -> NO warnings
        caplog.clear()
        msgs_clean = warn_sigma_zero_settings(sigma=0.0, disable_calibration=True, plddt_mode='one', has_checkpoint=True)
        assert msgs_clean == []
        assert len(caplog.records) == 0

        # 4. sigma=0 with no checkpoint and plddt_mode='zero' -> only plddt warning
        caplog.clear()
        msgs_nockpt = warn_sigma_zero_settings(sigma=0.0, disable_calibration=False, plddt_mode='zero', has_checkpoint=False)
        assert len(msgs_nockpt) == 1
        assert 'plddt_mode' in msgs_nockpt[0]

        # 5. sigma=0 with sequence_only=True and disable_calibration=True -> no plddt warning
        msgs_seq = warn_sigma_zero_settings(sigma=0.0, disable_calibration=True, plddt_mode='zero', sequence_only=True)
        assert msgs_seq == []

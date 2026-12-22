"""Unit tests for --residual_mt_lora (W_base + dW_WT + dW_MT), --wt_init_checkpoint, and --freeze_wt."""
from __future__ import annotations

import os
from types import SimpleNamespace
import yaml
import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint

from esm_msr import config
from esm_msr.inference import parse_hparams_to_lora_config
from esm_msr.models import CalibrationHead, MSRModel, _ComposedAdapterView, _set_active_adapters
from esm_msr.training import ESM3EpistasisLightningModule

RECIPE_YAML = os.path.join(os.path.dirname(__file__), '..', 'configs', 'recipe.yaml')


def _parse(*extra):
    return config.parse_arguments(['--experiment_name', 'test_res_mt'] + list(extra))


def test_residual_mt_cli_and_hparams_parse(tmp_path):
    a = _parse(
        '--config', RECIPE_YAML,
        '--residual_mt_lora',
        '--wt_init_checkpoint', '/tmp/fake_wt.ckpt',
        '--freeze_wt',
    )
    assert a.residual_mt_lora is True
    assert a.wt_init_checkpoint == '/tmp/fake_wt.ckpt'
    assert a.freeze_wt is True

    hp = {
        'lora_rank_wt': 2, 'lora_alpha_wt': 4, 'lora_dropout_wt': 0.1,
        'lora_rank_mt': 16, 'lora_alpha_mt': 16, 'lora_dropout_mt': 0.1,
        'residual_mt_lora': True, 'freeze_wt': True,
        'block_mask_wt': 0.0, 'block_mask_mt': 0.0,
    }
    p = tmp_path / 'hparams.yaml'
    p.write_text(yaml.safe_dump(hp))
    parsed = parse_hparams_to_lora_config(str(p))
    assert parsed['adapter_mode'] == 'dual'
    assert parsed['residual_mt_lora'] is True


class _TinySeqModel(nn.Module):
    def __init__(self, d: int = 16, vocab: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.proj1 = nn.Linear(d, d, bias=False)
        self.proj2 = nn.Linear(d, vocab, bias=False)

    def forward(self, sequence_tokens, structure_coords=None, structure_tokens=None, per_res_plddt=None, **kw):
        h = self.proj1(self.emb(sequence_tokens))
        logits = self.proj2(h)
        return SimpleNamespace(sequence_logits=logits, embeddings=h)


def _make_stub_residual_msr(*, residual_mt_lora: bool = True, freeze_wt: bool = False):
    torch.manual_seed(0)
    m = MSRModel.__new__(MSRModel)
    nn.Module.__init__(m)
    m.adapter_mode = 'dual'
    m.lora_mode = 'ensemble'
    m.dtype = torch.float32
    m.log_likelihood = False
    m.plddt_mode = 'zero'
    m.use_plddt = False
    m.default_plddt_one = False
    m.sequence_only = False
    m.native_cond_mt_input = False
    m.mask_native_cond_struct = False
    m.fused_antisymmetric = False
    m.epistasis_weight = 0.5
    m.disable_calibration = False
    m.residual_mt_lora = residual_mt_lora
    m.strict_loading = True
    m.wt_adapter_name = 'wt_adapter'
    m.mt_adapter_name = 'mt_adapter'
    m.sequence_tokenizer = SimpleNamespace(mask_token_id=32)
    m.register_buffer('canonical_idx_tensor', torch.arange(4, 24, dtype=torch.long))
    m.calibration_head_wt = CalibrationHead(init_scale=0.3, init_bias=0.5, requires_grad=True, per_mutation=True)
    m.calibration_head_mt = CalibrationHead(init_scale=0.3, init_bias=-0.5, requires_grad=True, per_mutation=True)

    wt_cfg = LoraConfig(r=2, lora_alpha=4, lora_dropout=0.2, target_modules=['proj1', 'proj2'], use_rslora=True)
    mt_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.1, target_modules=['proj1', 'proj2'], use_rslora=True)

    base = _TinySeqModel()
    for p in base.parameters():
        p.requires_grad = False

    if residual_mt_lora:
        composed = get_peft_model(base, wt_cfg, adapter_name='wt_adapter')
        composed.add_adapter('mt_adapter', mt_cfg)
        _set_active_adapters(composed, ['wt_adapter'])
        m.peft_composed = composed
        m.peft_wt = composed
        m.peft_mt = _ComposedAdapterView(composed, ['wt_adapter', 'mt_adapter'])
        m.model = composed
        for name, p in composed.named_parameters():
            if 'lora' in name:
                p.requires_grad = True
    else:
        import copy
        base_mt = copy.deepcopy(base)
        m.peft_wt = get_peft_model(base, wt_cfg, adapter_name='wt_adapter')
        m.peft_mt = get_peft_model(base_mt, mt_cfg, adapter_name='mt_adapter')
        m.model = m.peft_wt
        for pm in (m.peft_wt, m.peft_mt):
            for name, p in pm.named_parameters():
                if 'lora' in name:
                    p.requires_grad = True

    if freeze_wt:
        m.freeze_wt_adapter()
    return m


def test_residual_mt_exact_composition_zero_init_and_nonzero_delta():
    m = _make_stub_residual_msr(residual_mt_lora=True, freeze_wt=False)
    m.eval()

    # Give wt_adapter non-zero B weights while leaving mt_adapter B at 0
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'lora_B.wt_adapter' in n:
                p.fill_(0.25)

    seq = torch.tensor([[0, 5, 6, 7, 2]])
    # With mt_adapter B == 0, MT pass on identical input must match WT pass raw LLR identically!
    llr_wt = m.forward_site_llr(seq, torch.tensor([2]), torch.tensor([6]), 'wt')
    llr_mt_zero = m.forward_site_llr(seq, torch.tensor([2]), torch.tensor([6]), 'mt')
    assert torch.allclose(llr_wt, llr_mt_zero, atol=1e-5)

    # Now make mt_adapter B non-zero: MT pass must strictly differ from WT pass AND equal W_base + dW_WT + dW_MT
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'lora_B.mt_adapter' in n:
                p.fill_(0.15)
    llr_mt_nz = m.forward_site_llr(seq, torch.tensor([2]), torch.tensor([6]), 'mt')
    assert not torch.allclose(llr_wt, llr_mt_nz, atol=1e-3)

    # Verify single-layer linear additivity on proj1
    x = torch.randn(2, 16)
    p1 = m.peft_composed.base_model.model.proj1
    _set_active_adapters(m.peft_composed, ['wt_adapter'])
    y_wt = p1(x)
    _set_active_adapters(m.peft_composed, ['mt_adapter'])
    y_mt = p1(x)
    _set_active_adapters(m.peft_composed, ['wt_adapter', 'mt_adapter'])
    y_both = p1(x)
    with m.peft_composed.disable_adapter():
        y_base = p1(x)
    assert torch.allclose(y_both, y_wt + y_mt - y_base, atol=1e-5)


def test_residual_mt_grad_isolation_with_checkpointing_and_freeze_wt():
    # 1. Joint mode with _pause_wt_grad() + activation checkpointing: ZERO grad leak into WT!
    m = _make_stub_residual_msr(residual_mt_lora=True, freeze_wt=False)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'lora_B.wt_adapter' in n:
                p.fill_(0.2)
            if 'lora_B.mt_adapter' in n:
                p.fill_(0.1)

    lm = ESM3EpistasisLightningModule.__new__(ESM3EpistasisLightningModule)
    nn.Module.__init__(lm)
    lm.model = m
    lm._hparams = SimpleNamespace(freeze_wt=False)

    m.train()
    seq = torch.tensor([[0, 5, 6, 7, 2], [0, 5, 8, 7, 2]])
    pos = torch.tensor([2, 2])
    wt_at = torch.tensor([6, 6])

    with lm._pause_wt_grad():
        # Run through non-reentrant activation checkpointing just like _block_llr!
        out = checkpoint(m.forward_site_llr, seq, pos, wt_at, 'mt', None, None, None, use_reentrant=False)
        out.sum().backward()

    wt_params = [p for n, p in m.named_parameters() if 'wt_adapter' in n]
    mt_params = [p for n, p in m.named_parameters() if 'mt_adapter' in n]
    assert all(p.requires_grad for p in wt_params)  # restored after context manager
    assert all(p.grad is None for p in wt_params), "WT adapter leaked gradients during checkpointed MT backward!"
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in mt_params)

    # 2. freeze_wt=True: WT params permanently frozen AND deterministic (dropout disabled) in train() mode!
    m_frz = _make_stub_residual_msr(residual_mt_lora=True, freeze_wt=True)
    with torch.no_grad():
        for n, p in m_frz.named_parameters():
            if 'lora_B.wt_adapter' in n:
                p.fill_(0.3)
    m_frz.train()
    wt1 = m_frz.forward_site_llr(seq[:1], pos[:1], wt_at[:1], 'wt')
    wt2 = m_frz.forward_site_llr(seq[:1], pos[:1], wt_at[:1], 'wt')
    assert torch.equal(wt1, wt2), "Frozen WT adapter still had stochastic dropout!"
    assert all(not p.requires_grad for n, p in m_frz.named_parameters() if 'wt_adapter' in n or 'calibration_head_wt' in n)
    assert all(p.requires_grad for n, p in m_frz.named_parameters() if 'mt_adapter' in n or 'calibration_head_mt' in n)


def test_warm_start_from_standard_dual_ckpt_and_self_contained_roundtrip(tmp_path):
    # Create a standard (non-residual) dual-adapter checkpoint (mimicking FINAL_p0/s1/best.ckpt)
    src = _make_stub_residual_msr(residual_mt_lora=False, freeze_wt=False)
    with torch.no_grad():
        for n, p in src.named_parameters():
            if 'lora_B.wt_adapter' in n:
                p.fill_(0.33)
            if 'lora_B.mt_adapter' in n:
                p.fill_(0.77)
        src.calibration_head_wt.raw_scale.fill_(0.42)
        src.calibration_head_wt.bias.fill_(1.23)

    dual_ckpt = tmp_path / 'dual_src.ckpt'
    sd = {f'model.{k}': v.clone() for k, v in src.state_dict().items() if 'lora' in k or 'calibration' in k}
    torch.save({'state_dict': sd}, dual_ckpt)

    # Load ONLY WT from standard dual checkpoint into residual_mt_lora model
    dst = _make_stub_residual_msr(residual_mt_lora=True, freeze_wt=False)
    dst.load_lora_weights(str(dual_ckpt), load_wt_only=True)
    dst.freeze_wt_adapter()

    # WT predictions must match src bit-for-bit!
    src.eval()
    dst.eval()
    batch = {
        'wt_sequence_tokens': torch.tensor([[0, 5, 6, 7, 2]]),
        'mt_sequence_tokens': torch.tensor([[0, 5, 9, 7, 2]]),
        'mut_pos': torch.tensor([[2]]),
        'wt_id': torch.tensor([[6]]),
        'mt_id': torch.tensor([[9]]),
        'mut_mask': torch.tensor([[True]]),
        'coords': None, 'structure_tokens': None, 'plddt': None,
    }
    out_src = src.forward_batch(batch)
    out_dst = dst.forward_batch(batch)
    assert torch.allclose(out_src['wt_lora_pred'], out_dst['wt_lora_pred'], atol=1e-6)
    # MT B weights in dst must still be untouched zeros (MT from src was skipped)
    for n, p in dst.named_parameters():
        if 'lora_B.mt_adapter' in n:
            assert p.abs().sum().item() == 0.0

    # Simulate training MT residual, save self-contained checkpoint, and strictly reload into fresh residual model
    with torch.no_grad():
        for n, p in dst.named_parameters():
            if 'lora_B.mt_adapter' in n:
                p.fill_(0.19)
    out_dst_trained = dst.forward_batch(batch)
    res_ckpt = tmp_path / 'res_mt.ckpt'
    sd_res = {f'model.{k}': v.clone() for k, v in dst.state_dict().items() if 'lora' in k or 'calibration' in k}
    torch.save({'state_dict': sd_res}, res_ckpt)

    reloaded = _make_stub_residual_msr(residual_mt_lora=True, freeze_wt=False)
    reloaded.load_lora_weights(str(res_ckpt), load_wt_only=False)
    reloaded.eval()
    out_re = reloaded.forward_batch(batch)
    assert torch.allclose(out_dst_trained['wt_lora_pred'], out_re['wt_lora_pred'], atol=1e-6)
    assert torch.allclose(out_dst_trained['mt_lora_pred'], out_re['mt_lora_pred'], atol=1e-6)
    assert torch.allclose(out_dst_trained['combined_pred'], out_re['combined_pred'], atol=1e-6)

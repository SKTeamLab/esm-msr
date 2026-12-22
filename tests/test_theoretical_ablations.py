"""Unit tests for theoretical ablations: --shared_adapter, --mlp_head, --train_domain_frac, and --tf_mix 0."""
from __future__ import annotations

from types import SimpleNamespace
import yaml
import pytest
import torch

from esm_msr import config
from esm_msr.inference import parse_hparams_to_lora_config
from esm_msr.models import CalibrationHead, MLPProbeHead, MSRModel
from esm_msr.training import ESM3EpistasisLightningModule


def _parse(*extra):
    return config.parse_arguments(['--experiment_name', 'test_ablation'] + list(extra))


def test_new_ablation_flags_parse_and_validate():
    a = _parse()
    assert a.shared_adapter is False
    assert a.mlp_head is False
    assert a.mlp_hidden_dim == 512
    assert a.train_domain_frac == 1.0

    b = _parse('--shared_adapter', '--mlp_head', '--mlp_hidden_dim', '256', '--train_domain_frac', '0.5')
    assert b.shared_adapter is True
    assert b.mlp_head is True
    assert b.mlp_hidden_dim == 256
    assert b.train_domain_frac == 0.5

    for bad in (['--train_domain_frac', '0.0'], ['--train_domain_frac', '-0.2'], ['--train_domain_frac', '1.5'], ['--mlp_hidden_dim', '8']):
        with pytest.raises(SystemExit):
            _parse(*bad)


def test_parse_hparams_detects_shared_adapter_and_mlp_head(tmp_path):
    hp = {
        'lora_rank_wt': 2, 'lora_alpha_wt': 4, 'lora_dropout_wt': 0.1,
        'lora_rank_mt': 16, 'lora_alpha_mt': 16, 'lora_dropout_mt': 0.1,
        'shared_adapter': True,
        'mlp_head': True,
        'mlp_hidden_dim': 256,
        'block_mask_wt': 0.0, 'block_mask_mt': 0.0,
    }
    p = tmp_path / 'hparams.yaml'
    p.write_text(yaml.safe_dump(hp))
    parsed = parse_hparams_to_lora_config(str(p))
    assert parsed['adapter_mode'] == 'fused'
    assert parsed['mlp_head'] is True
    assert parsed['mlp_hidden_dim'] == 256


def _make_stub_msr(*, adapter_mode: str = 'dual', mlp_head: bool = False, d_model: int = 32, hidden_dim: int = 16):
    model = MSRModel.__new__(MSRModel)
    torch.nn.Module.__init__(model)
    model.adapter_mode = adapter_mode
    model.lora_mode = 'ensemble'
    model.dtype = torch.float32
    model.log_likelihood = False
    model.plddt_mode = 'zero'
    model.use_plddt = False
    model.default_plddt_one = False
    model.sequence_only = False
    model.native_cond_mt_input = False
    model.mask_native_cond_struct = False
    model.fused_antisymmetric = False
    model.epistasis_weight = 0.5
    model.disable_calibration = False
    model.mlp_head = mlp_head
    model.mlp_hidden_dim = hidden_dim
    model.strict_loading = True
    model.sequence_tokenizer = SimpleNamespace(mask_token_id=32)
    model.register_buffer('canonical_idx_tensor', torch.arange(4, 24, dtype=torch.long))

    def fake_forward(sequence_tokens, structure_coords=None, structure_tokens=None, per_res_plddt=None, **kw):
        B, L = sequence_tokens.shape
        # Deliberately set sequence_logits to NaN when mlp_head=True to prove sequence_head is bypassed
        if mlp_head:
            seq_logits = torch.full((B, L, 64), float('nan'), device=sequence_tokens.device)
        else:
            seq_logits = torch.arange(64, dtype=torch.float32, device=sequence_tokens.device).view(1, 1, 64).expand(B, L, 64) * 0.1
        emb = sequence_tokens.float().unsqueeze(-1).expand(B, L, d_model) * 0.05 + torch.arange(d_model, dtype=torch.float32, device=sequence_tokens.device).view(1, 1, d_model) * 0.01
        return SimpleNamespace(sequence_logits=seq_logits, embeddings=emb)

    fake_peft = SimpleNamespace(model=fake_forward, training=False)
    model.model = fake_peft
    if adapter_mode == 'fused':
        model.peft_fused = fake_peft
        model.calibration_head_fused = CalibrationHead(init_scale=0.3, init_bias=0.0, requires_grad=True, per_mutation=True)
        model.wt_adapter_name = model.mt_adapter_name = 'default'
        if mlp_head:
            model.mlp_head_fused = MLPProbeHead(d_model, 64, hidden_dim)
    else:
        model.peft_wt = fake_peft
        model.peft_mt = fake_peft
        model.calibration_head_wt = CalibrationHead(init_scale=0.3, init_bias=0.0, requires_grad=True, per_mutation=True)
        model.calibration_head_mt = CalibrationHead(init_scale=0.3, init_bias=0.0, requires_grad=True, per_mutation=True)
        model.wt_adapter_name = 'wt_adapter'
        model.mt_adapter_name = 'mt_adapter'
        if mlp_head:
            model.mlp_head_wt = MLPProbeHead(d_model, 64, hidden_dim)
            model.mlp_head_mt = MLPProbeHead(d_model, 64, hidden_dim)
    model.eval()
    return model


def test_mlp_head_bypasses_sequence_logits_in_train_and_inference(tmp_path):
    m = _make_stub_msr(adapter_mode='dual', mlp_head=True)
    batch = {
        'wt_sequence_tokens': torch.tensor([[0, 5, 6, 7, 2]]),
        'mt_sequence_tokens': torch.tensor([[0, 5, 9, 7, 2]]),
        'mut_pos': torch.tensor([[2]]),
        'wt_id': torch.tensor([[6]]),
        'mt_id': torch.tensor([[9]]),
        'mut_mask': torch.tensor([[True]]),
        'coords': None, 'structure_tokens': None, 'plddt': None,
    }
    # Forward batch (unmasked & masked) must produce finite predictions despite NaN sequence_logits
    out = m.forward_batch(batch)
    assert torch.isfinite(out['wt_lora_pred']).all()
    assert torch.isfinite(out['mt_lora_pred']).all()
    assert torch.isfinite(out['combined_pred']).all()

    out_ind = m.forward_batch(batch, mask_strategy='independent')
    assert torch.isfinite(out_ind['combined_pred']).all()

    # Block training site LLR must also be finite and exact 0 on WT column
    llr = m.forward_site_llr(batch['wt_sequence_tokens'], torch.tensor([2]), torch.tensor([6]), 'wt')
    assert llr.shape == (1, 20)
    assert torch.isfinite(llr).all()
    assert llr[0, 6 - 4].item() == pytest.approx(0.0, abs=1e-6)

    # Screening batch (masked route)
    sc = m.score_screening_batch(
        batch['wt_sequence_tokens'], batch['mut_pos'], batch['wt_id'], batch['mt_id'], batch['mut_mask'],
        mask_strategy='independent', quiet=True,
    )
    assert torch.isfinite(sc['combined_pred']).all()

    # Checkpoint save & strict reload round-trip (both full and load_wt_only=True)
    ckpt_path = tmp_path / 'mlp.ckpt'
    sd = {f'model.{k}': v.clone() for k, v in m.state_dict().items() if 'mlp_head' in k or 'calibration' in k}
    torch.save({'state_dict': sd}, ckpt_path)

    m2 = _make_stub_msr(adapter_mode='dual', mlp_head=True)
    m2.load_lora_weights(str(ckpt_path), load_wt_only=False)
    for k in m.mlp_head_wt.state_dict():
        assert torch.equal(m.mlp_head_wt.state_dict()[k], m2.mlp_head_wt.state_dict()[k])
    for k in m.mlp_head_mt.state_dict():
        assert torch.equal(m.mlp_head_mt.state_dict()[k], m2.mlp_head_mt.state_dict()[k])

    m3 = _make_stub_msr(adapter_mode='dual', mlp_head=True)
    m3.load_lora_weights(str(ckpt_path), load_wt_only=True)
    for k in m.mlp_head_wt.state_dict():
        assert torch.equal(m.mlp_head_wt.state_dict()[k], m3.mlp_head_wt.state_dict()[k])


def test_shared_adapter_fused_helpers_and_checkpoint_roundtrip(tmp_path):
    m = _make_stub_msr(adapter_mode='fused', mlp_head=False)
    lm = ESM3EpistasisLightningModule.__new__(ESM3EpistasisLightningModule)
    torch.nn.Module.__init__(lm)
    lm.model = m
    lm._hparams = SimpleNamespace(tf_mix=0.0)
    lm._initially_trainable = {n for n, p in m.named_parameters() if p.requires_grad}

    # _block_cal / _block_cal_sg / _block_s_wt route to calibration_head_fused
    assert lm._block_cal('wt') is m.calibration_head_fused
    assert lm._block_cal('mt') is m.calibration_head_fused
    assert lm._block_s_wt().item() == pytest.approx(m.calibration_head_fused.scale.item())

    # _block_forced with tf_mix=0.0 returns detached wt_cal even if label_lat has NaN
    wt_cal = torch.tensor([1.2, -0.4], requires_grad=True)
    bad_lat = torch.tensor([float('nan'), 99.0])
    has = torch.tensor([True, True])
    forced = lm._block_forced(wt_cal, bad_lat, has)
    assert not forced.requires_grad
    assert torch.allclose(forced, wt_cal.detach())

    # Checkpoint round-trip in fused mode
    ckpt_path = tmp_path / 'fused.ckpt'
    sd = {f'model.{k}': v.clone() for k, v in m.state_dict().items() if 'calibration' in k}
    torch.save({'state_dict': sd}, ckpt_path)
    m2 = _make_stub_msr(adapter_mode='fused', mlp_head=False)
    m2.load_lora_weights(str(ckpt_path), load_wt_only=False)
    assert torch.equal(m.calibration_head_fused.raw_scale, m2.calibration_head_fused.raw_scale)

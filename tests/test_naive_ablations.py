"""Unit tests for naive ablations:
1. FINAL_p0_frozen_nn (--freeze_backbone --mlp_head --mlp_raw_output --shared_adapter --disable_calibration --plddt_mode one)
2. FINAL_p1_naive_marg (--shared_adapter --block_mask_wt 1.0 --block_mask_mt 1.0 --block_marginal_mt --tf_mix 0.0 --disable_calibration)
"""
from __future__ import annotations

import os
from types import SimpleNamespace
import yaml
import pytest
import torch

from esm_msr import config
from esm_msr.inference import parse_hparams_to_lora_config
from esm_msr.models import MLPProbeHead, MSRModel
from esm_msr.training import validation_regimes

RECIPE_YAML = os.path.join(os.path.dirname(__file__), '..', 'configs', 'recipe.yaml')


def _parse(*extra):
    return config.parse_arguments(['--experiment_name', 'test_naive'] + list(extra))


def test_naive_ablation_cli_recipes_parse_and_resolve_metrics():
    # 1. FINAL_p0_frozen_nn exact recipe
    a = _parse(
        '--config', RECIPE_YAML,
        '--freeze_backbone', '--mlp_head', '--mlp_hidden_dim', '512', '--mlp_raw_output',
        '--shared_adapter', '--disable_calibration', '--tf_mix', '0.0',
        '--plddt_mode', 'one', '--block_mask_wt', '0.0', '--block_mask_mt', '0.0',
        '--learning_rate', '1e-3', '--wt_plateau_patience', '2', '--mt_plateau_patience', '2',
        '--num_epochs', '25', '--mt_convergence_metric', 'val_unmasked_rho_combined_avg',
    )
    assert a.freeze_backbone is True
    assert a.mlp_head is True
    assert a.mlp_raw_output is True
    assert a.shared_adapter is True
    assert a.disable_calibration is True
    assert a.plddt_mode == 'one'
    assert a.tf_mix == 0.0
    assert a.learning_rate == pytest.approx(1e-3)
    assert config.monitor_metric(a) == 'val_unmasked_rho_combined_avg'
    assert config.convergence_metric(a, 'mt') == 'val_unmasked_rho_combined_avg'
    regimes = validation_regimes(vars(a))
    assert regimes == [('', {'wt': None, 'mt': None}), ('unmasked_', {'wt': None, 'mt': None})]

    # 2. FINAL_p1_naive_marg exact recipe
    b = _parse(
        '--config', RECIPE_YAML,
        '--shared_adapter', '--block_mask_wt', '1.0', '--block_mask_mt', '1.0',
        '--block_marginal_mt', '--lambda_cond_mt', '0.0',
        '--tf_mix', '0.0', '--disable_calibration',
        '--mt_convergence_metric', 'val_rho_combined_avg',
    )
    assert b.freeze_backbone is False
    assert b.shared_adapter is True
    assert b.block_marginal_mt is True
    assert b.block_mask_wt == 1.0 and b.block_mask_mt == 1.0
    assert b.lambda_cond_mt == 0.0
    assert b.tf_mix == 0.0
    assert b.disable_calibration is True
    assert config.monitor_metric(b) == 'val_rho_combined_avg'
    assert config.convergence_metric(b, 'mt') == 'val_rho_combined_avg'
    regimes_b = validation_regimes(vars(b))
    assert regimes_b == [('', {'wt': 'independent', 'mt': 'marginal'})]


def test_parse_hparams_for_both_naive_ablations(tmp_path):
    # Frozen NN
    hp1 = {
        'lora_rank_wt': 2, 'lora_alpha_wt': 4, 'lora_dropout_wt': 0.1,
        'lora_rank_mt': 16, 'lora_alpha_mt': 16, 'lora_dropout_mt': 0.1,
        'freeze_backbone': True, 'shared_adapter': True,
        'mlp_head': True, 'mlp_hidden_dim': 512, 'mlp_raw_output': True,
        'disable_calibration': True, 'plddt_mode': 'one',
        'block_mask_wt': 0.0, 'block_mask_mt': 0.0,
    }
    p1 = tmp_path / 'frozen_nn.yaml'
    p1.write_text(yaml.safe_dump(hp1))
    parsed1 = parse_hparams_to_lora_config(str(p1))
    assert parsed1['adapter_mode'] == 'fused'
    assert parsed1['freeze_backbone'] is True
    assert parsed1['mlp_head'] is True
    assert parsed1['mlp_raw_output'] is True
    assert parsed1['disable_calibration'] is True
    assert parsed1['plddt_mode'] == 'one'
    assert parsed1['mask_strategy'] is None

    # Naive masked marginal
    hp2 = {
        'lora_rank_wt': 2, 'lora_alpha_wt': 4, 'lora_dropout_wt': 0.1,
        'lora_rank_mt': 16, 'lora_alpha_mt': 16, 'lora_dropout_mt': 0.1,
        'shared_adapter': True, 'disable_calibration': True,
        'block_mask_wt': 1.0, 'block_mask_mt': 1.0, 'block_marginal_mt': True,
    }
    p2 = tmp_path / 'naive_marg.yaml'
    p2.write_text(yaml.safe_dump(hp2))
    parsed2 = parse_hparams_to_lora_config(str(p2))
    assert parsed2['adapter_mode'] == 'fused'
    assert parsed2['freeze_backbone'] is False
    assert parsed2['disable_calibration'] is True
    assert parsed2['mask_strategy'] == {'wt': 'independent', 'mt': 'marginal'}


class _CountingFakeBackbone(torch.nn.Module):
    def __init__(self, d_model: int = 32, nan_seq_logits: bool = True):
        super().__init__()
        self.d_model = d_model
        self.nan_seq_logits = nan_seq_logits
        self.dummy_weight = torch.nn.Parameter(torch.ones(d_model), requires_grad=False)
        self.call_count = 0

    def forward(self, sequence_tokens, structure_coords=None, structure_tokens=None, per_res_plddt=None, **kw):
        self.call_count += 1
        B, L = sequence_tokens.shape
        if self.nan_seq_logits:
            seq_logits = torch.full((B, L, 64), float('nan'), device=sequence_tokens.device)
        else:
            seq_logits = (
                sequence_tokens.float().unsqueeze(-1) * 0.03
                + torch.arange(64, dtype=torch.float32, device=sequence_tokens.device).view(1, 1, 64) * 0.1
            )
        emb = (
            sequence_tokens.float().unsqueeze(-1).expand(B, L, self.d_model) * 0.05
            + torch.arange(self.d_model, dtype=torch.float32, device=sequence_tokens.device).view(1, 1, self.d_model) * 0.01
        ) * self.dummy_weight
        return SimpleNamespace(sequence_logits=seq_logits, embeddings=emb)


def _make_stub_msr(*, freeze_backbone: bool = False, mlp_head: bool = False, mlp_raw_output: bool = False,
                   disable_calibration: bool = True, log_likelihood: bool = True, d_model: int = 32, hidden_dim: int = 16):
    model = MSRModel.__new__(MSRModel)
    torch.nn.Module.__init__(model)
    model.adapter_mode = 'fused'
    model.lora_mode = 'ensemble'
    model.dtype = torch.float32
    model.log_likelihood = log_likelihood
    model.plddt_mode = 'one' if freeze_backbone else 'zero'
    model.use_plddt = False
    model.default_plddt_one = freeze_backbone
    model.sequence_only = False
    model.native_cond_mt_input = False
    model.mask_native_cond_struct = False
    model.fused_antisymmetric = False
    model.epistasis_weight = 0.5
    model.disable_calibration = disable_calibration
    model.mlp_head = mlp_head
    model.mlp_hidden_dim = hidden_dim
    model.mlp_raw_output = mlp_raw_output
    model.freeze_backbone = freeze_backbone
    model._frozen_emb_cache = {}
    model.strict_loading = True
    model.sequence_tokenizer = SimpleNamespace(mask_token_id=32)
    model.register_buffer('canonical_idx_tensor', torch.arange(4, 24, dtype=torch.long))

    backbone = _CountingFakeBackbone(d_model=d_model, nan_seq_logits=mlp_head)
    model.model = backbone
    model.peft_fused = backbone
    model.wt_adapter_name = model.mt_adapter_name = 'frozen' if freeze_backbone else 'default'
    if mlp_head:
        model.mlp_head_fused = MLPProbeHead(d_model, 64, hidden_dim)
    return model, backbone


def test_frozen_nn_raw_output_cache_grad_and_checkpoint_roundtrip(tmp_path):
    m, backbone = _make_stub_msr(freeze_backbone=True, mlp_head=True, mlp_raw_output=True, disable_calibration=True, log_likelihood=True)
    m.train()

    # Verify mlp_raw_output bypasses log_softmax (non-canonical indices remain finite, not -inf)
    seq = torch.tensor([[0, 5, 6, 7, 2], [0, 5, 6, 7, 2]])
    out_raw = m._logits_from_esm3_output(backbone(seq[:1]), 'wt')
    assert torch.isfinite(out_raw).all()  # log_softmax would set non-canonical indices to -inf
    backbone.call_count = 0

    # forward_site_llr: identical rows hit frozen embedding cache and only train mlp_head_fused
    # Include realistic 4D [1, L, 37, 3] and 5D [1, 1, L, 37, 3] coords with NaNs to guard cache key extraction
    coords_5d = torch.randn(1, 1, 5, 37, 3)
    coords_5d[0, 0, 0, 0, 0] = float('nan')
    llr1 = m.forward_site_llr(seq, torch.tensor([1, 2]), torch.tensor([5, 6]), 'wt', coords=coords_5d)
    assert backbone.call_count == 1
    assert llr1.shape == (2, 20)
    assert llr1[0, 5 - 4].item() == pytest.approx(0.0, abs=1e-6)
    assert llr1[1, 6 - 4].item() == pytest.approx(0.0, abs=1e-6)

    # Second call with same sequence & coords must hit cache (0 extra backbone calls!) and still backprop to MLP
    llr2 = m.forward_site_llr(seq, torch.tensor([1, 2]), torch.tensor([5, 6]), 'wt', coords=coords_5d)
    assert backbone.call_count == 1
    llr2.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.mlp_head_fused.parameters())
    assert backbone.dummy_weight.grad is None

    # Inference forward_batch skips MT pass: backbone called once, wt == mt == combined, epi == 0
    m.eval()
    backbone.call_count = 0
    batch = {
        'wt_sequence_tokens': torch.tensor([[0, 5, 6, 7, 2]]),
        'mt_sequence_tokens': torch.tensor([[0, 9, 8, 7, 2]]),
        'mut_pos': torch.tensor([[1, 2]]),
        'wt_id': torch.tensor([[5, 6]]),
        'mt_id': torch.tensor([[9, 8]]),
        'mut_mask': torch.tensor([[True, True]]),
        'coords': None, 'structure_tokens': None, 'plddt': None,
    }
    res = m.forward_batch(batch)
    assert backbone.call_count == 1
    assert torch.allclose(res['wt_lora_pred'], res['mt_lora_pred'])
    assert torch.allclose(res['wt_lora_pred'], res['combined_pred'])
    assert res['epi_pred'].item() == pytest.approx(0.0, abs=1e-6)

    # Screening batch with cached_wt_esm3 makes 0 backbone calls even when skip_reverse=False
    cached_wt = {
        'seq': batch['wt_sequence_tokens'],
        'logits': m._logits_from_esm3_output(backbone(batch['wt_sequence_tokens']), 'wt'),
        'embeddings': None,
    }
    backbone.call_count = 0
    sc = m.score_screening_batch(
        batch['wt_sequence_tokens'], batch['mut_pos'], batch['wt_id'], batch['mt_id'], batch['mut_mask'],
        mask_strategy=None, skip_reverse=False, cached_wt_esm3=cached_wt, quiet=True,
    )
    assert backbone.call_count == 0
    assert torch.allclose(sc['combined_pred'], res['combined_pred'])

    # Strict checkpoint save/load round-trip (mlp_head_fused only, 0 missing parameters)
    ckpt_path = tmp_path / 'frozen_nn.ckpt'
    sd = {f'model.{k}': v.clone() for k, v in m.state_dict().items() if 'mlp_head' in k}
    torch.save({'state_dict': sd}, ckpt_path)
    m2, _ = _make_stub_msr(freeze_backbone=True, mlp_head=True, mlp_raw_output=True, disable_calibration=True, log_likelihood=True)
    m2.load_lora_weights(str(ckpt_path), load_wt_only=False)
    for k in m.mlp_head_fused.state_dict():
        assert torch.equal(m.mlp_head_fused.state_dict()[k], m2.mlp_head_fused.state_dict()[k])


def test_fused_masked_marginal_deduplicates_wt_and_mt_states():
    m, backbone = _make_stub_msr(freeze_backbone=False, mlp_head=False, mlp_raw_output=False, disable_calibration=True, log_likelihood=True)
    m.eval()

    # Single mutant only: independent and marginal produce the identical 1 masked state -> 1 backbone call total!
    wt_seq = torch.tensor([[0, 5, 6, 7, 2]])
    mut_pos = torch.tensor([[1], [2]])
    wt_id = torch.tensor([[5], [6]])
    mt_id = torch.tensor([[9], [8]])
    mut_mask = torch.tensor([[True], [True]])
    backbone.call_count = 0
    out_s = m.score_screening_batch(
        wt_seq, mut_pos, wt_id, mt_id, mut_mask,
        mask_strategy={'wt': 'independent', 'mt': 'marginal'},
        batch_size=8, skip_reverse=False, quiet=True,
    )
    assert backbone.call_count == 1  # 2 unique single-masked states batched in 1 forward, 0 duplicate MT calls!
    assert torch.allclose(out_s['wt_lora_pred'], out_s['mt_lora_pred'])

    # Double mutant: WT needs 2 singly-masked states (1 forward), MT needs 1 doubly-masked state (1 forward) -> 2 calls total!
    mut_pos_d = torch.tensor([[1, 2]])
    wt_id_d = torch.tensor([[5, 6]])
    mt_id_d = torch.tensor([[9, 8]])
    mut_mask_d = torch.tensor([[True, True]])
    backbone.call_count = 0
    out_d = m.score_screening_batch(
        wt_seq, mut_pos_d, wt_id_d, mt_id_d, mut_mask_d,
        mask_strategy={'wt': 'independent', 'mt': 'marginal'},
        batch_size=8, skip_reverse=False, quiet=True,
    )
    assert backbone.call_count == 2
    assert torch.isfinite(out_d['combined_pred']).all()

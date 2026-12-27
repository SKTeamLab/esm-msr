"""Unit tests for native ESMC backbone support (--backbone esmc_600m / esmc_300m) across config, models, training, and inference."""
from __future__ import annotations

import re

import pytest
import torch
import yaml

from esm.models.esmc import ESMC
from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

from esm_msr import config, inference
from esm_msr.models import (
    DEFAULT_BACKBONE,
    MSRModel,
    is_esmc_backbone,
    resolve_backbone,
)


def _tiny_esmc(n_layers: int = 2, d_model: int = 64, n_heads: int = 2) -> ESMC:
    torch.manual_seed(0)
    return ESMC(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        tokenizer=EsmSequenceTokenizer(),
        use_flash_attn=False,
    ).eval()


def _dual_lora_cfg(seed: int = 1, incl_seq_head: bool = True, last_n_layers: int = 0) -> dict:
    return {
        'wt_config': {
            'lora_rank': 2,
            'lora_alpha': 4,
            'lora_dropout': 0.0,
            'target_mode': 'expanded',
            'last_n_layers': last_n_layers,
            'incl_structure_encoder': False,
            'incl_sequence_head': incl_seq_head,
        },
        'mt_config': {
            'lora_rank': 4,
            'lora_alpha': 4,
            'lora_dropout': 0.0,
            'target_mode': 'expanded',
            'last_n_layers': last_n_layers,
            'incl_structure_encoder': False,
            'incl_sequence_head': incl_seq_head,
        },
        'seed': seed,
    }


def test_config_backbone_flag_and_resolvers(tmp_path):
    a_def = config.parse_arguments(['--experiment_name', 't'])
    assert a_def.backbone == DEFAULT_BACKBONE

    for bb in ('esm3_sm_open_v0', 'esmc_600m', 'esmc_300m', 'esmc_6b'):
        a = config.parse_arguments(['--experiment_name', 't', '--backbone', bb])
        assert a.backbone == bb

    with pytest.raises(SystemExit):
        config.parse_arguments(['--experiment_name', 't', '--backbone', 'unknown_model'])

    assert resolve_backbone(None) == 'esm3_sm_open_v0'
    assert resolve_backbone('esm3') == 'esm3_sm_open_v0'
    assert resolve_backbone('esmc-600m') == 'esmc_600m'
    assert resolve_backbone('esmc_300m_202412') == 'esmc_300m'
    assert resolve_backbone('esmc-6b') == 'esmc_6b'
    assert resolve_backbone('biohub/esmc-6b-2024-12') == 'esmc_6b'
    assert is_esmc_backbone('esmc_600m') is True
    assert is_esmc_backbone('esmc_300m') is True
    assert is_esmc_backbone('esmc_6b') is True
    assert is_esmc_backbone('esm3_sm_open_v0') is False
    with pytest.raises(ValueError):
        resolve_backbone('not_a_backbone')

    hp_old = tmp_path / 'old.yaml'
    hp_old.write_text(yaml.safe_dump({
        'lora_rank_wt': 2, 'lora_alpha_wt': 4, 'lora_dropout_wt': 0.1,
        'lora_rank_mt': 16, 'lora_alpha_mt': 16, 'lora_dropout_mt': 0.1,
    }))
    assert inference.parse_hparams_to_lora_config(str(hp_old))['backbone'] == 'esm3_sm_open_v0'

    hp_esmc = tmp_path / 'esmc.yaml'
    hp_esmc.write_text(yaml.safe_dump({
        'backbone': 'esmc_600m',
        'lora_rank_wt': 2, 'lora_alpha_wt': 4, 'lora_dropout_wt': 0.1,
        'lora_rank_mt': 16, 'lora_alpha_mt': 16, 'lora_dropout_mt': 0.1,
    }))
    assert inference.parse_hparams_to_lora_config(str(hp_esmc))['backbone'] == 'esmc_600m'


def test_warn_sigma_zero_skips_plddt_warning_for_esmc():
    # Under independent masking, ESM3 warns on plddt_mode='zero' while ESMC emits no warnings
    msgs_esm3 = inference.warn_sigma_zero_settings(
        sigma=0.0, disable_calibration=True, plddt_mode='zero', has_checkpoint=False,
        backbone='esm3_sm_open_v0', mask_strategy='independent',
    )
    msgs_esmc = inference.warn_sigma_zero_settings(
        sigma=0.0, disable_calibration=True, plddt_mode='zero', has_checkpoint=False,
        backbone='esmc_600m', mask_strategy='independent',
    )
    assert len(msgs_esm3) == 1
    assert 'plddt_mode' in msgs_esm3[0]
    assert msgs_esmc == []

    # Unmasked ESMC still warns about self-copying (while still skipping the pLDDT warning)
    msgs_esmc_unmasked = inference.warn_sigma_zero_settings(
        sigma=0.0, disable_calibration=True, plddt_mode='zero', has_checkpoint=False,
        backbone='esmc_600m', mask_strategy=None,
    )
    assert len(msgs_esmc_unmasked) == 1
    assert 'mask_strategy' in msgs_esmc_unmasked[0]
    assert 'plddt_mode' not in msgs_esmc_unmasked[0]


@pytest.mark.parametrize('backbone,n_blocks,last_n,expected', [
    ('esm3_sm_open_v0', 48, 4, range(44, 48)),
    ('esmc_600m', 36, 4, range(32, 36)),
    ('esmc_300m', 30, 4, range(26, 30)),
    ('esmc_6b', 80, 4, range(76, 80)),
])
def test_lora_regex_respects_backbone_block_count_and_seq_head(backbone, n_blocks, last_n, expected):
    m = MSRModel.__new__(MSRModel)
    m.backbone = backbone
    cfg = m._create_lora_config({
        'lora_rank': 2, 'lora_alpha': 4, 'last_n_layers': last_n,
        'target_mode': 'expanded', 'incl_sequence_head': True,
    })
    rx = re.compile(cfg.target_modules)
    for i in range(n_blocks):
        for leaf in ('attn.layernorm_qkv.1', 'ffn.1', 'ffn.3'):
            assert (rx.fullmatch(f'transformer.blocks.{i}.{leaf}') is not None) == (i in expected)
    # Matches both ESMC top-level sequence_head and ESM3 output_heads.sequence_head, and rejects unrelated prefixes
    for good in ('sequence_head.0', 'sequence_head.3', 'output_heads.sequence_head.0', 'output_heads.sequence_head.3'):
        assert rx.fullmatch(good) is not None, good
    assert rx.fullmatch('foo_sequence_head.0') is None
    assert rx.fullmatch('sequence_head.1') is None


def test_esmc_msr_model_end_to_end_forward_screening_and_checkpoint_roundtrip(tmp_path):
    base1 = _tiny_esmc(n_layers=2)
    base2 = _tiny_esmc(n_layers=2)
    cfg = _dual_lora_cfg(seed=7, incl_seq_head=True)

    model = MSRModel(
        lora_config=cfg,
        shared_scale_init=0.3,
        shared_bias_init=0.0,
        model_dtype=torch.float32,
        backbone='esmc_600m',
        base_model=base1,
    )
    assert model.backbone == 'esmc_600m'
    assert model._is_esmc is True
    assert model.structure_encoder is None
    assert model.sequence_only is True
    assert model._num_transformer_blocks() == 2

    # Verify exact trainable LoRA + calibration parameter count:
    # 2 layers * 3 modules * 2 (A,B) + 2 seq_head * 2 (A,B) = 16 per adapter -> 32 LoRA + 4 calib = 36
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 36
    assert sum('wt_adapter' in n for n in trainable) == 16
    assert sum('mt_adapter' in n for n in trainable) == 16
    assert sum('calibration_head_' in n for n in trainable) == 4

    # Verify frozen base weights are shared between WT and MT adapters
    def _clean(n: str) -> str:
        return n.replace('base_model.model.', '').replace('.base_layer.', '.').replace('.original_module.', '.')

    wt_base = {_clean(n): p for n, p in model.peft_wt.named_parameters() if 'lora_' not in n}
    for n, p in model.peft_mt.named_parameters():
        if 'lora_' not in n:
            assert p.data.data_ptr() == wt_base[_clean(n)].data.data_ptr(), n

    # Populate non-zero lora_B weights so WT and MT adapters produce distinct non-trivial predictions
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_B' in n:
                p.normal_(0.0, 0.05)
        model.calibration_head_wt.bias.fill_(0.12)
        model.calibration_head_mt.bias.fill_(-0.07)

    # Check forward_site_llr (both dedup identical rows and distinct rows, with and without dummy coords)
    tok = model.sequence_tokenizer
    wt_seq_str = 'ACDEFGHIKL'
    wt_ids_t = torch.tensor(tok.encode(wt_seq_str), dtype=torch.long).unsqueeze(0)  # [1, 12]
    read_pos = torch.tensor([1, 2, 3], dtype=torch.long)
    wt_at = wt_ids_t[0, read_pos]

    model.eval()
    with torch.no_grad():
        llr_none = model.forward_site_llr(wt_ids_t.expand(3, -1), read_pos, wt_at, pass_type='wt')
        llr_dummy_struct = model.forward_site_llr(
            wt_ids_t.expand(3, -1), read_pos, wt_at, pass_type='wt',
            coords=torch.randn(3, 12, 3, 3), struct_tokens=torch.zeros(3, 12, dtype=torch.long),
            plddt=torch.ones(3, 12),
        )
    assert llr_none.shape == (3, 20)
    assert torch.allclose(llr_none, llr_dummy_struct, atol=0.0, rtol=0.0)
    # Wild-type AA column reads exactly 0
    for r, aa in enumerate(wt_seq_str[:3]):
        aa_i = model.valid_canonical_aas.index(aa)
        assert abs(float(llr_none[r, aa_i])) < 1e-6

    # Check forward_batch, forward_cycle, and score_screening_batch (unmasked, independent, marginal)
    v = model.vocab
    mut_pos = torch.tensor([[1, 0], [2, 5]], dtype=torch.long)
    wt_id = torch.tensor([[v['A'], 1], [v['C'], v['F']]], dtype=torch.long)
    mt_id = torch.tensor([[v['G'], 1], [v['V'], v['W']]], dtype=torch.long)
    mut_mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
    mt_seqs = wt_ids_t.expand(2, -1).clone()
    mt_seqs[0, 1] = v['G']
    mt_seqs[1, 2] = v['V']
    mt_seqs[1, 5] = v['W']
    batch = {
        'wt_sequence_tokens': wt_ids_t.expand(2, -1),
        'mt_sequence_tokens': mt_seqs,
        'mut_pos': mut_pos,
        'wt_id': wt_id,
        'mt_id': mt_id,
        'mut_mask': mut_mask,
        'coords': None,
        'structure_tokens': None,
        'plddt': None,
    }
    with torch.no_grad():
        fb_unmasked = model.forward_batch(batch, mask_strategy=None)
        fb_indep = model.forward_batch(batch, mask_strategy='independent')
        fc = model.forward_cycle(batch, mask_strategy=None)
        sb_unmasked = model.score_screening_batch(
            wt_sequence_tokens=wt_ids_t, mut_pos=mut_pos, wt_id=wt_id, mt_id=mt_id, mut_mask=mut_mask,
            mask_strategy=None, batch_size=2, quiet=True,
        )
        sb_indep = model.score_screening_batch(
            wt_sequence_tokens=wt_ids_t, mut_pos=mut_pos, wt_id=wt_id, mt_id=mt_id, mut_mask=mut_mask,
            mask_strategy='independent', batch_size=2, quiet=True,
        )
    assert torch.allclose(fb_unmasked['combined_pred'], sb_unmasked['combined_pred'], atol=1e-5)
    assert torch.allclose(fb_indep['combined_pred'], sb_indep['combined_pred'], atol=1e-5)
    assert torch.isfinite(fc['wt_rev']).all() and torch.isfinite(fc['mt_fwd']).all()

    # Verify strict checkpoint save/load round-trip via weights_only=True Lightning-style .ckpt
    sd = {f'model.{k}': v.detach().cpu().clone() for k, v in model.state_dict().items()
          if 'lora' in k.lower() or 'calibration' in k.lower()}
    ckpt_path = tmp_path / 'esmc_test.ckpt'
    torch.save({'state_dict': sd}, ckpt_path)

    reloaded = MSRModel(
        lora_config=cfg,
        shared_scale_init=1.0,
        shared_bias_init=0.0,
        inference_mode=True,
        strict_loading=True,
        model_dtype=torch.float32,
        backbone='esmc_600m',
        base_model=base2,
    ).eval()
    reloaded.load_lora_weights(str(ckpt_path), load_wt_only=False)
    with torch.no_grad():
        sb_reloaded = reloaded.score_screening_batch(
            wt_sequence_tokens=wt_ids_t, mut_pos=mut_pos, wt_id=wt_id, mt_id=mt_id, mut_mask=mut_mask,
            mask_strategy=None, batch_size=2, quiet=True,
        )
    assert torch.allclose(sb_unmasked['wt_lora_pred'], sb_reloaded['wt_lora_pred'], atol=1e-6)
    assert torch.allclose(sb_unmasked['mt_lora_pred'], sb_reloaded['mt_lora_pred'], atol=1e-6)
    assert torch.allclose(sb_unmasked['combined_pred'], sb_reloaded['combined_pred'], atol=1e-6)


def test_preprocess_structure_skips_structure_encoder_for_esmc(tmp_path):
    # Minimal 3-residue valid backbone PDB (ALA-GLY-SER)
    pdb_text = "\n".join([
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N",
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C",
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 90.00           C",
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 90.00           O",
        "ATOM      5  N   GLY A   2       3.326   1.540   0.000  1.00 85.00           N",
        "ATOM      6  CA  GLY A   2       3.970   2.845   0.000  1.00 85.00           C",
        "ATOM      7  C   GLY A   2       5.480   2.740   0.000  1.00 85.00           C",
        "ATOM      8  O   GLY A   2       6.100   1.680   0.000  1.00 85.00           O",
        "ATOM      9  N   SER A   3       6.060   3.930   0.000  1.00 80.00           N",
        "ATOM     10  CA  SER A   3       7.500   4.050   0.000  1.00 80.00           C",
        "ATOM     11  C   SER A   3       8.050   5.470   0.000  1.00 80.00           C",
        "ATOM     12  O   SER A   3       7.300   6.440   0.000  1.00 80.00           O",
        "TER",
        "END",
    ])
    pdb_file = tmp_path / "mini.pdb"
    pdb_file.write_text(pdb_text)

    model = MSRModel(
        lora_config=_dual_lora_cfg(),
        shared_scale_init=0.3,
        shared_bias_init=0.0,
        inference_mode=True,
        model_dtype=torch.float32,
        backbone='esmc_600m',
        base_model=_tiny_esmc(n_layers=1),
    ).eval()

    seq_toks, coords, plddt, struct_toks, wt_seq = inference.preprocess_structure(
        model, str(pdb_file), 'A', torch.device('cpu'), backbone_mutation='A1V', assert_wt=True, mask_struct_only=True
    )
    assert wt_seq == 'VGS'
    assert struct_toks is None
    assert seq_toks.shape == (1, 5)  # BOS + 3 residues + EOS
    assert coords.shape[1] == 5
    assert plddt.shape == (1, 5)


def test_esmc_6b_fast_forward_checkpointing_and_param_identity_sharing():
    base = _tiny_esmc(n_layers=6, d_model=64, n_heads=2)
    seq = torch.tensor([[0, 5, 6, 8, 4, 2]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = base(sequence_tokens=seq).sequence_logits
        fast_logits = MSRModel._forward_esmc_fast(base, seq, grad_checkpointing=False).sequence_logits
    assert torch.allclose(fast_logits, ref_logits, atol=1e-6)

    # Dual-adapter MSRModel with esmc_6b shares identical frozen nn.Parameter objects and trains block 0 via checkpointing.
    m = MSRModel(
        lora_config=_dual_lora_cfg(seed=7, incl_seq_head=True),
        shared_scale_init=0.3,
        shared_bias_init=0.0,
        inference_mode=False,
        model_dtype=torch.float32,
        backbone='esmc_6b',
        base_model=_tiny_esmc(n_layers=6, d_model=64, n_heads=2),
    )
    assert m._grad_checkpointing is True

    def _clean(n: str) -> str:
        return n.replace("base_model.model.", "").replace(".base_layer.", ".").replace(".original_module.", ".")

    wt_base = {_clean(n): p for n, p in m.peft_wt.named_parameters() if "lora_" not in n}
    mt_base = {_clean(n): p for n, p in m.peft_mt.named_parameters() if "lora_" not in n}
    assert set(wt_base.keys()) == set(mt_base.keys()) and len(wt_base) > 0
    for k in wt_base:
        assert wt_base[k] is mt_base[k], f"Frozen parameter {k} was duplicated across WT/MT PEFT models"

    # Compare exact gradients with grad_checkpointing=True vs False (including block 0 LoRA params!).
    # Non-zero init for lora_B so block 0 lora_A receives a real gradient on step 1.
    for n, p in m.peft_wt.named_parameters():
        if "lora_B" in n:
            with torch.no_grad():
                p.fill_(0.05)

    m.train()
    m._grad_checkpointing = False
    m.zero_grad()
    out_nockpt = m._get_esm3_outputs(seq, active_model=m.peft_wt).sequence_logits
    out_nockpt.sum().backward()
    grads_ref = {n: p.grad.clone() for n, p in m.peft_wt.named_parameters() if p.requires_grad}

    m._grad_checkpointing = True
    m.zero_grad()
    out_ckpt = m._get_esm3_outputs(seq, active_model=m.peft_wt).sequence_logits
    out_ckpt.sum().backward()
    grads_ckpt = {n: p.grad.clone() for n, p in m.peft_wt.named_parameters() if p.requires_grad}

    assert torch.allclose(out_ckpt, out_nockpt, atol=1e-6)
    blk0_keys = [k for k in grads_ckpt if "blocks.0." in k]
    assert blk0_keys, "Expected LoRA params in block 0"
    for k in grads_ref:
        assert grads_ckpt[k] is not None and grads_ckpt[k].abs().sum().item() > 0, f"Zero/missing grad for {k}"
        assert torch.allclose(grads_ckpt[k], grads_ref[k], atol=1e-5), f"Grad mismatch for {k}"


def test_wt_only_monitor_metric_and_single_item_wt_logit_cache():
    assert config.monitor_metric({'lambda_reg_mt': 0.0, 'lambda_rank_mt': 0.0, 'block_mask_wt': 0.0}) == 'val_unmasked_rho_singles_wt_avg'
    assert config.monitor_metric({'lambda_reg_mt': 0.0, 'lambda_rank_mt': 0.0, 'block_mask_wt': 1.0}) == 'val_rho_singles_wt_avg'
    assert config.monitor_metric({'lambda_reg_mt': 15.0, 'lambda_rank_mt': 0.5, 'block_mask_mt': 0.0}) == 'val_unmasked_rho_combined_avg'

    # Verify B=1 eval batches (external benchmarks) reuse _masked_logit_cache on unmasked WT passes
    m = MSRModel(
        lora_config=_dual_lora_cfg(seed=7, incl_seq_head=True),
        shared_scale_init=0.3,
        shared_bias_init=0.0,
        inference_mode=True,
        model_dtype=torch.float32,
        backbone='esmc_600m',
        base_model=_tiny_esmc(n_layers=2, d_model=64, n_heads=2),
    ).eval()
    tok = m.sequence_tokenizer
    wt_seq = torch.tensor([tok.encode('ACDEFG')], dtype=torch.long)  # [1, 8]
    b1 = {
        'pdb': ['1TEST_A'],
        'wt_sequence_tokens': wt_seq,
        'mt_sequence_tokens': wt_seq,
        'mut_pos': torch.tensor([[1]], dtype=torch.long),
        'wt_id': torch.tensor([[wt_seq[0, 1].item()]], dtype=torch.long),
        'mt_id': torch.tensor([[tok.encode('V')[1]]], dtype=torch.long),
        'mut_mask': torch.tensor([[True]], dtype=torch.bool),
    }
    b2 = {
        **b1,
        'mut_pos': torch.tensor([[2]], dtype=torch.long),
        'wt_id': torch.tensor([[wt_seq[0, 2].item()]], dtype=torch.long),
        'mt_id': torch.tensor([[tok.encode('L')[1]]], dtype=torch.long),
    }
    with torch.no_grad():
        ref1 = m.forward_batch(b1, skip_reverse=True, mask_strategy=None)['wt_lora_pred']
        ref2 = m.forward_batch(b2, skip_reverse=True, mask_strategy=None)['wt_lora_pred']

    calls = 0
    orig_fwd = m._get_esm3_outputs

    def counting_fwd(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_fwd(*args, **kwargs)

    m._get_esm3_outputs = counting_fwd
    m._masked_logit_cache = {}
    with torch.no_grad():
        c1 = m.forward_batch(b1, skip_reverse=True, mask_strategy=None)['wt_lora_pred']
        c2 = m.forward_batch(b2, skip_reverse=True, mask_strategy=None)['wt_lora_pred']
    assert calls == 1, f"Expected 1 cached WT forward for 2 mutations on same PDB, got {calls}"
    assert torch.allclose(c1, ref1, atol=1e-6)
    assert torch.allclose(c2, ref2, atol=1e-6)


def test_init_from_checkpoint_cli_flag():
    args = config.parse_arguments(['--experiment_name', 'warm_s1', '--backbone', 'esmc_6b', '--init_from_checkpoint', '/tmp/best.ckpt'])
    assert args.init_from_checkpoint == '/tmp/best.ckpt'
    assert args.resume_from_checkpoint is None


def test_mt_only_freezes_wt_and_reuses_wt_weights_from_init_ckpt(tmp_path):
    from esm_msr.training import ESM3EpistasisLightningModule

    # Build a synthetic Stage-1 WT-only checkpoint with distinct WT LoRA + calibration weights
    m_src = MSRModel(
        lora_config=_dual_lora_cfg(seed=7, incl_seq_head=True),
        shared_scale_init=0.3,
        shared_bias_init=0.0,
        inference_mode=False,
        model_dtype=torch.float32,
        backbone='esmc_600m',
        base_model=_tiny_esmc(n_layers=2, d_model=64, n_heads=2),
    )
    with torch.no_grad():
        for n, p in m_src.named_parameters():
            if 'wt_adapter' in n and 'lora_B' in n:
                p.fill_(0.123)
            elif 'mt_adapter' in n and 'lora_B' in n:
                p.fill_(0.999)  # should NOT be loaded in Stage-2 mt_only mode
        m_src.calibration_head_wt.bias.fill_(0.45)
        m_src.calibration_head_mt.bias.fill_(-0.88)

    ckpt_path = tmp_path / 'stage1_wt.ckpt'
    sd = {f'model.{k}': v.detach().cpu() for k, v in m_src.state_dict().items() if 'lora' in k.lower() or 'calibration' in k.lower()}
    torch.save({'state_dict': sd}, ckpt_path)

    # Instantiate Lightning module in mt_only mode using a tiny mock base_model via monkeypatch
    hp = vars(config.parse_arguments([
        '--experiment_name', 'stage2_mt',
        '--backbone', 'esmc_600m',
        '--lambda_reg_wt', '0.0',
        '--lambda_rank_wt', '0.0',
        '--lambda_reg_mt', '15.0',
        '--lambda_rank_mt', '0.5',
        '--init_from_checkpoint', str(ckpt_path),
    ]))
    orig_init = MSRModel.__init__

    def _patched_init(self, *a, **kw):
        kw['base_model'] = _tiny_esmc(n_layers=2, d_model=64, n_heads=2)
        return orig_init(self, *a, **kw)

    try:
        MSRModel.__init__ = _patched_init
        lm = ESM3EpistasisLightningModule(val_dataloader_names=['val'], **hp)
    finally:
        MSRModel.__init__ = orig_init

    assert lm.wt_only is False
    assert lm.mt_only is True
    # WT adapter & WT calib frozen and loaded from Stage-1 checkpoint
    wt_lora_b = [p for n, p in lm.model.named_parameters() if 'wt_adapter' in n and 'lora_B' in n]
    assert wt_lora_b and all(not p.requires_grad for p in wt_lora_b)
    assert all(torch.allclose(p, torch.full_like(p, 0.123)) for p in wt_lora_b)
    assert not lm.model.calibration_head_wt.bias.requires_grad
    assert torch.allclose(lm.model.calibration_head_wt.bias, torch.tensor(0.45))

    # MT adapter & MT calib trainable and freshly initialized (NOT overwritten by Stage-1 MT stub!)
    mt_lora_b = [p for n, p in lm.model.named_parameters() if 'mt_adapter' in n and 'lora_B' in n]
    assert mt_lora_b and all(p.requires_grad for p in mt_lora_b)
    assert all(torch.allclose(p, torch.zeros_like(p)) for p in mt_lora_b)
    assert lm.model.calibration_head_mt.bias.requires_grad
    assert torch.allclose(lm.model.calibration_head_mt.bias, torch.tensor(0.0))

    # Saved checkpoint retains BOTH frozen WT and trained MT weights
    import types
    lm._trainer = types.SimpleNamespace(current_epoch=0, global_step=0)
    out_ckpt = {'state_dict': {f'model.{k}': v for k, v in lm.model.state_dict().items()}}
    lm.on_save_checkpoint(out_ckpt)
    saved_keys = set(out_ckpt['state_dict'].keys())
    assert any('wt_adapter' in k for k in saved_keys)
    assert any('mt_adapter' in k for k in saved_keys)
    assert any('calibration_head_wt' in k for k in saved_keys)
    assert any('calibration_head_mt' in k for k in saved_keys)


def test_esmc_forward_site_llr_direct_and_factorized_mt_blocks_match_exact():
    import os
    from esm_msr import blocks as blk_mod
    from esm_msr.training import ESM3EpistasisLightningModule

    base = _tiny_esmc(n_layers=2, d_model=64, n_heads=2)
    cfg = _dual_lora_cfg(seed=11, incl_seq_head=True)
    m = MSRModel(
        lora_config=cfg,
        shared_scale_init=0.3,
        shared_bias_init=0.0,
        inference_mode=False,
        model_dtype=torch.float32,
        backbone='esmc_600m',
        base_model=base,
    ).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'lora_B' in n:
                p.normal_(0.0, 0.05)

    tok = m.sequence_tokenizer
    wt_seq = torch.tensor(tok.encode('ACDEFGHIKL'), dtype=torch.long)
    # 1. Verify forward_site_llr_direct (1-site and 2-site) == forward_site_llr
    s1 = wt_seq.clone(); s1[2] = blk_mod.CANON_IDS[0]
    s2 = wt_seq.clone(); s2[2] = blk_mod.CANON_IDS[3]; s2[6] = blk_mod.CANON_IDS[7]
    seqs = torch.stack([s1, s2], dim=0)
    with torch.no_grad():
        ref1 = m.forward_site_llr(seqs, torch.tensor([2, 6]), torch.tensor([wt_seq[2], wt_seq[6]]), 'mt')
        dir1 = m.forward_site_llr_direct(seqs, torch.tensor([2, 6]), torch.tensor([wt_seq[2], wt_seq[6]]), 'mt')
        assert torch.allclose(dir1, ref1, atol=1e-6)

        rp2 = torch.tensor([[2, 6], [2, 6]])
        wt2 = torch.tensor([[wt_seq[2], wt_seq[6]], [wt_seq[2], wt_seq[6]]])
        dir2 = m.forward_site_llr_direct(seqs, rp2, wt2, 'mt')
        ref_i = m.forward_site_llr(seqs, torch.tensor([2, 2]), torch.tensor([wt_seq[2], wt_seq[2]]), 'mt')
        ref_j = m.forward_site_llr(seqs, torch.tensor([6, 6]), torch.tensor([wt_seq[6], wt_seq[6]]), 'mt')
        assert torch.allclose(dir2[:, 0, :], ref_i, atol=1e-6)
        assert torch.allclose(dir2[:, 1, :], ref_j, atol=1e-6)

    # 2. Verify factorized MT singles & pair blocks give identical losses and gradients to unfactorized path
    hp = vars(config.parse_arguments([
        '--experiment_name', 'fact_eq',
        '--backbone', 'esmc_600m',
        '--block_domain_steps',
        '--block_list_rows', '2',
        '--block_mask_wt', '0.0',
        '--block_mask_mt', '0.0',
        '--block_row_chunk', '10',
        '--block_pair_weight', '0.38',
        '--lora_dropout_wt', '0.0',
        '--lora_dropout_mt', '0.0',
        '--lambda_reg_wt', '15.0',
        '--lambda_rank_wt', '0.5',
        '--lambda_reg_mt', '15.0',
        '--lambda_rank_mt', '0.5',
    ]))
    orig_init = MSRModel.__init__

    def _patched_init(self, *a, **kw):
        kw['base_model'] = _tiny_esmc(n_layers=2, d_model=64, n_heads=2)
        return orig_init(self, *a, **kw)

    try:
        MSRModel.__init__ = _patched_init
        lm = ESM3EpistasisLightningModule(val_dataloader_names=['val'], **hp)
    finally:
        MSRModel.__init__ = orig_init

    with torch.no_grad():
        for n, p in lm.model.named_parameters():
            if 'lora_B' in n:
                p.normal_(0.0, 0.05)
    lm.manual_backward = lambda loss, retain_graph=False: loss.backward(retain_graph=retain_graph)

    # Build a synthetic library with observed & unobserved singles + 1 pair block
    import numpy as np
    items = []
    for p_idx in (1, 2, 4, 6):
        wt_t = int(wt_seq[p_idx])
        for a_i in (0, 2, 5, 9, 14):
            mt_t = blk_mod.CANON_IDS[a_i]
            if mt_t == wt_t:
                continue
            items.append({
                'subset_type': 'single', 'mut_pos': np.array([p_idx]), 'wt_id': np.array([wt_t]),
                'mt_id': np.array([mt_t]), 'ddG': float(-0.3 * a_i + 0.1 * p_idx), 'cens': 0,
                'cens_bound': float('nan'), 'dG_meas': 1.5, 'dG_wt': 2.5, 'cens_src': 0,
                'wt_sequence_tokens': wt_seq.numpy(), 'coords_orig': np.zeros((1, len(wt_seq), 37, 3), dtype=np.float32),
                'structure_tokens_orig': np.zeros(len(wt_seq), dtype=np.int64),
            })
    for a_i in (0, 2, 5):
        for a_j in (1, 4, 8):
            if blk_mod.CANON_IDS[a_i] == int(wt_seq[2]) or blk_mod.CANON_IDS[a_j] == int(wt_seq[6]):
                continue
            items.append({
                'subset_type': 'double', 'mut_pos': np.array([2, 6]),
                'wt_id': np.array([int(wt_seq[2]), int(wt_seq[6])]),
                'mt_id': np.array([blk_mod.CANON_IDS[a_i], blk_mod.CANON_IDS[a_j]]),
                'ddG': float(-0.2 * (a_i + a_j)), 'cens': 0, 'cens_bound': float('nan'),
                'dG_meas': 1.0, 'dG_wt': 2.5, 'cens_src': 0,
                'wt_sequence_tokens': wt_seq.numpy(), 'coords_orig': np.zeros((1, len(wt_seq), 37, 3), dtype=np.float32),
                'structure_tokens_orig': np.zeros(len(wt_seq), dtype=np.int64),
            })
    lib = blk_mod.build_library('SYN', items)
    ds = blk_mod.BlockDataset([lib])

    for desc in [('s', 0, (0, 1, 2, 3), False), ('p', 0, 0, True)]:
        out_pair = {}
        for flag in ('0', '1'):
            os.environ['ESM_MSR_FACTORIZED_MT'] = flag
            lm.model.zero_grad()
            torch.manual_seed(99)
            logs = lm._block_step(ds[desc])
            grads = {n: p.grad.clone() for n, p in lm.model.named_parameters() if p.grad is not None}
            out_pair[flag] = (logs, grads)
        os.environ.pop('ESM_MSR_FACTORIZED_MT', None)
        l0, g0 = out_pair['0']
        l1, g1 = out_pair['1']
        assert set(l0.keys()) == set(l1.keys())
        for k in l0:
            assert l1[k] == pytest.approx(l0[k], rel=1e-5, abs=1e-5), (desc, k, l0[k], l1[k])
        assert set(g0.keys()) == set(g1.keys()) and len(g0) > 0
        for k in g0:
            assert torch.allclose(g1[k], g0[k], rtol=1e-4, atol=1e-5), (desc, k, (g1[k] - g0[k]).abs().max().item())


def test_esmc_compile_fallback_handles_inductor_error_and_missing_compiler(monkeypatch):
    """Regression test for Bug #2: PyTorch 2.11 InductorError and missing gcc must fall back to eager ESMC blocks."""
    from esm_msr import models as models_mod

    class InductorError(Exception):
        pass

    InductorError.__module__ = "torch._inductor.exc"

    assert models_mod._is_esmc_compile_error(InductorError("Failed to find C compiler"))
    assert models_mod._is_esmc_compile_error(RuntimeError("Failed to find C compiler. Please specify via CC"))
    assert models_mod._is_esmc_compile_error(FileNotFoundError("gcc not found"))
    assert not models_mod._is_esmc_compile_error(ValueError("unrelated shape mismatch"))

    # When no C compiler is present on PATH, _get_compiled_esmc_block must skip torch.compile and return eager impl.
    monkeypatch.setattr(models_mod, "_ESMC_COMPILE_FAILED", False)
    monkeypatch.setattr(models_mod, "_COMPILED_ESMC_CACHE", {})
    monkeypatch.delenv("ESM_MSR_ESMC_COMPILE", raising=False)
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.setattr(models_mod.shutil, "which", lambda _cmd: None)
    assert models_mod._has_c_compiler() is False

    compile_called = []
    monkeypatch.setattr(models_mod.torch, "compile", lambda *a, **kw: compile_called.append(1))
    fn = models_mod._get_compiled_esmc_block("expanded", rank=2)
    assert fn is models_mod._esmc_expanded_block_impl
    assert models_mod._ESMC_COMPILE_FAILED is True
    assert compile_called == []



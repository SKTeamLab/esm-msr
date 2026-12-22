"""Unit tests for training-only contiguous structure span masking (--struct_span_mask_frac)."""
import pytest
import torch
from esm.utils.constants import esm3 as C
from esm.utils.structure.affine3d import build_affine3d_from_coordinates

from esm_msr import blocks, config


def _make_block(L_res: int = 61):
    L = L_res + 2
    st = torch.randint(0, 4096, (1, L), dtype=torch.long)
    st[0, 0] = C.STRUCTURE_BOS_TOKEN
    st[0, -1] = C.STRUCTURE_EOS_TOKEN
    coords = torch.randn(1, 1, L, 37, 3, dtype=torch.float32)
    coords[:, :, 0] = float('inf')
    coords[:, :, -1] = float('inf')
    plddt = torch.full((1, L), 0.9, dtype=torch.float32)
    plddt[0, 0] = 0.0
    plddt[0, -1] = 0.0
    return {'pdb': 'TEST', 'structure_tokens': st, 'coords': coords, 'plddt': plddt}


def test_noop_when_frac_zero():
    b = _make_block(61)
    out = blocks.mask_structure_span(b, 0.0)
    assert out is b


@pytest.mark.parametrize('L_res', [39, 61, 72])
def test_span_mask_30pct_contiguous_and_nonmutating(L_res):
    torch.manual_seed(123)
    b = _make_block(L_res)
    st_orig = b['structure_tokens'].clone()
    co_orig = b['coords'].clone()
    pl_orig = b['plddt'].clone()

    out = blocks.mask_structure_span(b, 0.30)
    assert out is not b
    # Input tensors must never be mutated in place
    assert torch.equal(b['structure_tokens'], st_orig)
    assert torch.equal(torch.isnan(b['coords']), torch.isnan(co_orig))
    assert torch.equal(b['plddt'], pl_orig)

    # BOS / EOS must remain untouched
    st = out['structure_tokens'][0]
    assert int(st[0]) == C.STRUCTURE_BOS_TOKEN
    assert int(st[-1]) == C.STRUCTURE_EOS_TOKEN

    # Exact contiguous span of length round(0.30 * L_res)
    masked = (st[1:-1] == C.STRUCTURE_MASK_TOKEN)
    exp_k = round(0.30 * L_res)
    assert int(masked.sum()) == exp_k
    idx = masked.nonzero(as_tuple=False).squeeze(1)
    assert int(idx[-1] - idx[0] + 1) == exp_k, "Masked positions must form a single contiguous span"

    # Coords are NaN on masked residues and untouched elsewhere; pLDDT is 0 on masked residues
    co_masked = torch.isnan(out['coords'][0, 0, 1:-1]).all(dim=(-1, -2))
    assert torch.equal(co_masked, masked)
    assert torch.all(out['plddt'][0, 1:-1][masked] == 0.0)
    assert torch.all(out['plddt'][0, 1:-1][~masked] == 0.9)

    # ESM3 affine builder produces exact valid mask and zero NaNs
    affine, coord_mask = build_affine3d_from_coordinates(out['coords'][0, :, :, :3, :])
    assert int(coord_mask.sum()) == L_res - exp_k
    assert not bool(torch.isnan(affine.trans).any())


def test_span_mask_full_100pct():
    b = _make_block(50)
    out = blocks.mask_structure_span(b, 1.0)
    st = out['structure_tokens'][0]
    assert int(st[0]) == C.STRUCTURE_BOS_TOKEN
    assert int(st[-1]) == C.STRUCTURE_EOS_TOKEN
    assert bool((st[1:-1] == C.STRUCTURE_MASK_TOKEN).all())


def test_config_flag_validation():
    args = config.parse_arguments(['--experiment_name', 'test', '--struct_span_mask_frac', '0.30'])
    assert args.struct_span_mask_frac == pytest.approx(0.30)
    with pytest.raises(SystemExit):
        config.parse_arguments(['--experiment_name', 'test', '--struct_span_mask_frac', '-0.1'])
    with pytest.raises(SystemExit):
        config.parse_arguments(['--experiment_name', 'test', '--struct_span_mask_frac', '1.5'])

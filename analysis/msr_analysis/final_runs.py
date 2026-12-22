"""The ``FINAL_*`` ablation families: hyperparameter definitions, prediction paths, and spine loaders."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import Frame, MSR_HEAD_COLS as HEAD_COLS, _first_site, add_msr_family_preds, build_spine
from .paths import (
    FAMILY_TO_PUBLIC_SLUG,
    FINAL_BENCH,
    FINAL_PGYM_COMB,
    FINAL_PGYM_WT,
    FINAL_PGYM_XMASK,
    MSR_ROOT as ROOT,
    PUBLIC_SLUG_TO_FAMILY,
    public_family_slug,
    resolve_bench_family_dir,
    resolve_family_dir,
    runner_folder,
)

REFERENCE = 'FINAL_p0'
# Families whose architecture inherently requires both WT and MT passes on every variant
# (e.g. antisymmetric difference head f(h_mt - h_wt) - f(h_wt - h_mt)), so combined_pred
# is the sole valid readout for both single and multi-mutant benchmarks.
ALWAYS_COMB_FAMS = frozenset({'FINAL_p0_frozen_antisym'})
FAMILIES = {
    'FINAL_p0':          dict(short='ESM-MSR (reference)', group='reference', change='reference recipe: unmasked WT and MT passes'),
    'FINAL_p1':          dict(short='p1 masked', group='masking', change='block_mask_wt/mt 0 -> 1 (independent single-site masking)'),
    'FINAL_p1_marg':     dict(short='p1 MT marginal', group='masking', change='p1 + MT pass marginal (block_marginal_mt)'),
    'FINAL_p1_naive_marg': dict(short='shared masked marg., no cal./TF', group='masking', change='p1 MT marginal + shared adapter + no calibration + tf_mix=0'),
    'FINAL_p0_pw0':      dict(short='no pair loss', group='loss', change='block_pair_weight 0.38 -> 0'),
    'FINAL_p0_norank':   dict(short='no rank loss', group='loss', change='lambda_rank_wt/mt 0.5 -> 0'),
    'FINAL_p0_noreg':    dict(short='no reg. loss (rank only)', group='loss', change='lambda_reg_wt/mt 15 -> 0 (rank loss only)'),
    'FINAL_p0_rcthr0':   dict(short='rank censor 0', group='loss', change='rank_censor_threshold -1 -> 0'),
    'FINAL_p0_norange':  dict(short='no range-tagged cells', group='loss', change="Tobit regression without the assay's range-tagged (<-1 / >5) cells (--reg_exclude_range)"),
    'FINAL_p0_naive_norank': dict(short='naive MSE (no rank)', group='loss', change='plain MSE + measured teacher-forcing labels + range-tagged excluded + no ListMLE rank loss (--reg_nll none --tf_label measured --reg_exclude_range --lambda_rank_wt 0 --lambda_rank_mt 0)'),
    'FINAL_p0_sigmoid_mse': dict(short='sigmoid head + MSE', group='loss', change='Tobit NLL -> sigmoid range head + MSE (--reg_nll none --sigmoid_head)'),
    'FINAL_p0_noposttf': dict(short='measured TF labels', group='loss', change='tf_label posterior -> measured (Tobit NLL retained)'),
    'FINAL_p0_notf':     dict(short='no teacher forcing', group='loss', change='tf_mix 1.0 -> 0.0 (no teacher-forced doubles)'),
    'FINAL_p0_deepfloor': dict(short='deep floor (-1, 1)', group='loss', change='Tobit floor mu_f/sigma_f -0.14/0.5 -> -1.0/1.0 (also the posterior teacher-forcing label); sigma_y unchanged'),
    'FINAL_p0_floor0':  dict(short='flat floor (0, 0.5)', group='loss', change='Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.0/0.5 (also the posterior teacher-forcing label); sigma_y unchanged'),
    'FINAL_p0_tobit05': dict(short='Tobit floor (0.5, 1), τ=0.5', group='loss', change='Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.5/1.0 and rank_censor_threshold -1 -> 0.5'),
    'FINAL_p0_noseqhwm': dict(short='no seq. head', group='architecture', change='incl_sequence_head_wt/mt True -> False'),
    'FINAL_p0_nocal':    dict(short='no calibration heads', group='architecture', change='disable_calibration=True (raw sequence log-odds without calibration heads)'),
    'FINAL_p0_wtr1':     dict(short='WT LoRA r1', group='architecture', change='lora_rank/alpha_wt 2/4 -> 1/2 (MT adapter unchanged at 16/16)'),
    'FINAL_p0_wtr16':    dict(short='WT LoRA r16', group='architecture', change='lora_rank/alpha_wt 2/4 -> 16/16 (matching MT adapter)'),
    'FINAL_p0_r2a4':     dict(short='MT LoRA r2', group='architecture', change='lora_rank/alpha_mt 16/16 -> 2/4'),
    'FINAL_p0_r1a2':     dict(short='WT+MT LoRA r1/a2', group='architecture', change='lora_rank/alpha_wt & mt -> 1/2'),
    'FINAL_p0_r32a32':   dict(short='WT+MT LoRA r32/a32', group='architecture', change='lora_rank/alpha_wt & mt -> 32/32'),
    'FINAL_p0_shared':   dict(short='shared WT/MT LoRA', group='architecture', change='shared_adapter=True (single LoRA adapter for both WT and MT passes)'),
    'FINAL_p0_res_mt_r2a4': dict(short='residual MT LoRA (r2, frozen WT)', group='architecture', change='residual_mt_lora=True (r2/a4) with frozen WT adapter initialized from ESM-MSR'),
    'FINAL_p0_last4':    dict(short='last 4 layers', group='architecture', change='LoRA applied only to last 4 transformer layers (last_n_layers_wt/mt = 4)'),
    'FINAL_p0_qkv_outproj': dict(short='QKV + out_proj only', group='architecture', change='LoRA targets restricted to attention QKV + out_proj (no MLP)'),
    'FINAL_p0_mlp_probe': dict(short='MLP readout head', group='architecture', change='mlp_head=True (hidden=512) on LoRA-adapted ESM3'),
    'FINAL_p0_frozen_nn': dict(short='frozen ESM3 + MLP', group='architecture', change='freeze_backbone=True + MLP head (hidden=512, pLDDT=1, no cal., tf_mix=0)'),
    'FINAL_p0_frozen_antisym': dict(short='frozen ESM3 + antisym. MLP', group='architecture', change='freeze_backbone=True + antisymmetric difference MLP (pLDDT=1, no cal., dual-pass)'),
    'FINAL_p0_esmc600m': dict(short='ESMC-600M backbone (ESMC-600M-MSR)', group='architecture', change='backbone esm3_sm_open_v0 -> esmc_600m (sequence-only, identical MSR recipe)'),
    'FINAL_p0_esmc6b':   dict(short='ESMC-6B backbone (ESMC-6B-MSR)', group='architecture', change='backbone esm3_sm_open_v0 -> esmc_6b (sequence-only, identical MSR recipe)'),
    'FINAL_p0_seqonly':  dict(short='sequence only', group='input', change='sequence_only=True (structure coordinates/tokens omitted)'),
    'FINAL_p0_struct_span30': dict(short='structure span mask (30%)', group='input', change='struct_span_mask_frac=0.3 (training-only 30% contiguous structure span masking)'),
    'FINAL_p0_plddt1':   dict(short='pLDDT = 1.0', group='input', change='default_plddt_one=True (per_res_plddt = 1.0)'),
    'FINAL_p0_plddt_infer': dict(short='AF2 pLDDT (infer)', group='input', change='plddt_mode=infer (predicted AF2 per-residue pLDDT)'),
    'FINAL_p0_halfdata': dict(short='half training domains (50%)', group='data', change='train_domain_frac 1.0 -> 0.5 (50% of Homology-Restricted training domains)'),
    'FINAL_p0_mega':     dict(short='full MegaScale', group='data', change='train split splits_oct06_capped -> mega_splits (evaluated on its own test split)'),
    'FINAL_p0@independent': dict(short='ESM-MSR, tested masked', group='cross-mask', change='ESM-MSR checkpoint evaluated with independent masking'),
    'FINAL_p1@unmasked':    dict(short='Indep. mask., tested unmasked', group='cross-mask', change='Independent-masking checkpoint evaluated unmasked'),
}
# Demoted / archived families physically moved out of final_* into archived_ablations/
# (excluded from all active ablation tables and figures).
ARCHIVED_FAMILIES = {
    'FINAL_p0_mse':           dict(short='MSE (no range-tagged) [archived]', group='archived', change='Superseded: plain MSE still keeping ListMLE + posterior TF; replaced by FINAL_p0_naive_norank'),
    'FINAL_p0_naive':         dict(short='naive (MSE, measured TF) [archived]', group='archived', change='Superseded: plain MSE + measured TF still keeping ListMLE; replaced by FINAL_p0_naive_norank'),
    'FINAL_p0_bestabl':       dict(short='combined ablations [archived]', group='archived', change='Ad-hoc combined-ablations bundle; excluded from tables and figures'),
    'FINAL_p0_res_mt':        dict(short='residual MT LoRA (1 seed) [archived]', group='archived', change='Exploratory 1-seed residual MT LoRA on frozen WT LoRA'),
    'FINAL_p0_mlp_probe_reg': dict(short='regularized MLP probe (1 seed) [archived]', group='archived', change='Exploratory 1-seed regularized raw-output MLP head'),
}
NATIVE_TAG = {
    'FINAL_p1': 'independent',
    'FINAL_p1_marg': 'wt-independent_mt-marginal',
    'FINAL_p1_naive_marg': 'wt-independent_mt-marginal',
}
SEEDS = (1, 2, 3)
FOLDER = {'tsuboyama_capped_val': 'splits_oct06_capped-val', 'tsuboyama_capped_test': 'splits_oct06_capped-test', 'ptmul': 'PTMUL', 'm1261': 'm1261'}
MEGA_FOLDER = {'tsuboyama_capped_val': 'mega_splits-val', 'tsuboyama_capped_test': 'mega_splits-test'}


def _split_family(family: str) -> tuple[str, str, bool]:
    if '@' in family:
        base, tag = family.split('@', 1)
        return base, tag, True
    return family, NATIVE_TAG.get(family, 'unmasked'), False


def _pred_file(family: str, seed: int, ds: str, sigma: str | float = '1.0') -> Path | None:
    fam, tag, _ = _split_family(family)
    folder = runner_folder(ds, mega_own=(fam == 'FINAL_p0_mega'))
    base = resolve_bench_family_dir(folder, fam, seed)
    if not base.is_dir():
        return None
    sg = f'{float(sigma):.1f}'
    hits = [
        base / f'best.ckpt_sigma{sg}_{tag}_predictions.csv',
        base / f'best.ckpt_sigma{sg}_skip_reverse_{tag}_predictions.csv',
    ]
    hits = [p for p in hits if p.exists()]
    hits.sort(key=lambda p: 'skip_reverse' in p.name)
    return hits[0] if hits else None


def _own_split_spine(path: Path) -> pd.DataFrame:
    t = pd.read_csv(
        path,
        usecols=lambda c: c in ('id', 'mut_type', 'ddG_ML', 'dddG_ML', 'cens', 'mut_structure', 'code_wt'),
        low_memory=False,
    )
    s = pd.DataFrame({'id': t['id'].astype(str), 'row_id': np.arange(len(t))})
    s['y'] = t['ddG_ML'].astype(float)
    s['mut'] = t['mut_type'].astype(str)
    s['n_mut'] = s['mut'].str.count(':') + 1
    s['site1'] = s['mut'].map(_first_site)
    s['group'] = s['cluster'] = s['code'] = t['code_wt'].astype(str)
    for c in ('cens', 'mut_structure', 'code_wt', 'dddG_ML'):
        s[c] = t[c]
    s['use'] = (np.isfinite(s['y']) & (s['cens'] == 0)).to_numpy()
    s['wt_backbone'] = (s['mut_structure'] == '-').to_numpy()
    return s


def load_final_frame(
    ds: str,
    families=None,
    sigma: str | float = '1.0',
    seeds=SEEDS,
    mega_own_split: bool = False,
    heldout: bool = True,
) -> Frame | None:
    """Load ``FINAL_*`` predictions on ``ds`` (filtering Domainome to held-out domains when ``heldout=True``)."""
    fr = _load_final_frame(ds, families, sigma, seeds, mega_own_split)
    if heldout and fr is not None and ds == 'domainome':
        from .heldout import excluded
        keep = ~fr.spine['group'].astype(str).isin(excluded('domainome')).to_numpy()
        fr = Frame(
            fr.name,
            fr.spine.loc[keep].reset_index(drop=True),
            {k: v[..., keep] for k, v in fr.preds.items()},
            notes=dict(fr.notes, heldout=True),
        )
    return fr


def _load_final_frame(ds: str, families=None, sigma='1.0', seeds=SEEDS, mega_own_split: bool = False) -> Frame | None:
    families = list(families or FAMILIES)
    if mega_own_split:
        have = [(s, _pred_file('FINAL_p0_mega', s, ds, sigma)) for s in seeds]
        have = [(s, p) for s, p in have if p is not None]
        if not have:
            return None
        sp = _own_split_spine(have[0][1])
        fr = Frame(name=f'{ds}:mega_own', spine=sp, notes={'seeds': {'FINAL_p0_mega': [s for s, _ in have]}})
        add_msr_family_preds(fr.preds, sp, 'FINAL_p0_mega', [p for _, p in have])
        return fr
    sp = build_spine(ds)
    fr = Frame(name=ds, spine=sp, notes={'seeds': {}})
    for fam in families:
        if fam == 'FINAL_p0_mega' and ds in MEGA_FOLDER:
            continue
        have = [(s, _pred_file(fam, s, ds, sigma)) for s in seeds]
        have = [(s, p) for s, p in have if p is not None]
        if not have:
            continue
        fr.notes['seeds'][fam] = [s for s, _ in have]
        add_msr_family_preds(fr.preds, sp, fam, [p for _, p in have])
    return fr


# ----------------------------------------------------------------------------------------------
# ProteinGym per-DMS helpers (delegated to / compatible with msr_analysis.proteingym)
# ----------------------------------------------------------------------------------------------
MIN_PGYM_ASSAYS = 213


def pgym_per_dms(family: str, seed: int, mode: str = 'wt', dms_ids=None) -> pd.Series | None:
    """Return Series ``DMS_id -> Spearman rho`` for ``family``/``seed`` ('wt', 'comb', or 'deployed')."""
    if mode == 'deployed':
        from .proteingym import load_final_pgym_seeds
        df = load_final_pgym_seeds(family=family, mode='deployed', seeds=(seed,), dms_ids=dms_ids)
        return df[seed] if seed in df.columns and df[seed].notna().any() else None

    fam, _, cross = _split_family(family)
    if cross and mode != 'wt':
        return None
    if fam in ALWAYS_COMB_FAMS and not cross:
        base = resolve_family_dir(FINAL_PGYM_COMB, fam) / f's{seed}'
        if not base.is_dir():
            base = resolve_family_dir(FINAL_PGYM_WT, fam) / f's{seed}'
        col = 'combined_pred'
    else:
        parent = FINAL_PGYM_XMASK if cross else FINAL_PGYM_WT if mode == 'wt' else FINAL_PGYM_COMB
        base = resolve_family_dir(parent, fam) / f's{seed}'
        col = 'wt_lora_pred' if mode == 'wt' else 'combined_pred'
    if not base.is_dir():
        return None
    files = sorted(p for p in base.glob('*.csv') if p.name != 'summary.csv')
    out = {}
    for p in files:
        hdr = pd.read_csv(p, nrows=0).columns
        if col not in hdr or 'DMS_score' not in hdr:
            continue
        d = pd.read_csv(p, usecols=[col, 'DMS_score'])
        out[p.stem] = float(spearmanr(d[col], d['DMS_score'], nan_policy='omit')[0])
    if mode == 'wt' and len(out) < MIN_PGYM_ASSAYS:
        return None
    if not out:
        return None
    s = pd.Series(out, dtype=float)
    return s.reindex(dms_ids) if dms_ids is not None else s


def pgym_per_dms_seeds(family: str, mode: str = 'wt', dms_ids=None, seeds=SEEDS) -> tuple[pd.Series | None, int]:
    """Return ``(seed_mean_series, n_seeds_used)`` across ``seeds``."""
    rs = [r for r in (pgym_per_dms(family, s, mode, dms_ids=dms_ids) for s in seeds) if r is not None]
    if not rs:
        return None, 0
    return pd.concat(rs, axis=1).mean(axis=1), len(rs)

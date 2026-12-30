#!/usr/bin/env python3
"""Compute Canonical MegaScale (mega_splits) counterpart SI tables & Canonical-Split
External Thermostability table at B = 1,000 with mean +/- SD across seeds:

  - _canonical_s2c_overall_doubles.csv   (Overall, Singles, Stab/Destab, Doubles Epi/Add + within-model epi>add p)
  - _canonical_s2e_backbone_origin.csv   (Native/destabilized backbone, natural/synthetic origin)
  - _canonical_s3c_epistasis.csv         (5-level epistasis hierarchy, RMSE, sign MCC)
  - _canonical_s6c_ndcg_gain.csv         (Rectified NDCG@96 & property gain + picks% @ k=96)
  - _canonical_s6c_screening.csv         (Canonical MegaScale singles no-Cys screening ONLY; OOD S47-S49 dropped)
  - _canonical_thermostability_all.csv   (All 13 standard external thermostability sets trained on Canonical split)

Includes Canonical ESMC-600M-MSR (3/3 seeds, sigma=1.0 & 0.5) and Canonical ESMC-6B-MSR
(3/3 seeds, sigma=1.0 & 0.5), plus replicate SDs for ProteinMPNN (3 seeds) & Rosetta (3 reps),
and published ThermoMPNN(-D) (3 ensemble members) & SPURS(-multi) (1 checkpoint) paired directly
with our canonical retrains (SPURS using trained adapter). Excludes ESM-MSR (sigma=0) and non-epistasis context control.

Usage:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:analysis:analysis/scripts:. \
    MSR_ROOT=/path/to/msr_root \
      python analysis/scripts/compute_canonical_megascale_tables.py --B 1000 --only all
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_REPO_ROOT / 'src'),
    str(_REPO_ROOT / 'analysis'),
    str(_REPO_ROOT / 'analysis' / 'scripts'),
    str(_REPO_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import data as D
from msr_analysis import epistasis as EPI_LIB
from msr_analysis import screening as scr_core
from msr_analysis.paths import P0, atomic_to_csv, resolve_bench_family_dir, results_dir, runner_folder
from msr_analysis.stats import model_family_for_seed_pairing, seed_weights_for_family
from pipelines import p04_mgnify_rocklin as p04
from pipelines import p06_epistasis_hierarchy as p06
from pipelines import p09_screening as p09
from pipelines._tsu_common import ndcg96_rectified
from _mega_splits_data import add_mega_sigma05_to_frame, load_mega_ext_frame
from _si_esm3_loaders import _extract_frame_preds_from_csv
from build_mega_splits_fig4 import _compute_mega_asa_k96_bundle
import compute_tobit_linked_si_stats as TL

ZS_ESM_SI = list(TL.ZERO_SHOT_ESM_FAMILY_MODELS)

CANONICAL_ESMC_SPECS = [
    ('ESMC-600M-MSR', 'FINAL_p0_mega_esmc600m', '1.0'),
    ('ESMC-600M-MSR σ=0.5', 'FINAL_p0_mega_esmc600m', '0.5'),
    ('ESMC-6B-MSR', 'FINAL_p0_mega_esmc6b', '1.0'),
    ('ESMC-6B-MSR σ=0.5', 'FINAL_p0_mega_esmc6b', '0.5'),
]

PUBLIC_OPT = [
    ('UniStab', 'unistab', 'unistab+'),
    ('GeoDDG-3D', 'geoddg', 'geoddg+'),
    ('ESM3ΔG', 'esm3dg', 'esm3dg+'),
    ('Rosetta', 'rosetta', 'rosetta+'),
    ('DDGemb', 'ddgemb', 'ddgemb+'),
    ('DDMut', 'ddmut', 'ddmut+'),
    ('ESMtherm', 'esmtherm', 'esmtherm+'),
    ('IFUM (WT backbone)', 'ifum_wt', 'ifum_wt+'),
    ('IFUM (ESMFold)', 'ifum_esmfold', 'ifum_esmfold+'),
]

EXT13_LABEL = {
    'k2369': 'K2369', 'k3822': 'K3822', 'm1261': 'M1261', 'ptmul': 'PTMUL',
    'ptmuld': 'PTMUL-D', 'q3421': 'Q3421', 's461': 'S461', 's571': 'S571',
    's669': 'S669', 's783': 'S783', 's2648': 'S2648', 's8754': 'S8754', 'ssym': 'Ssym',
}

EXT13_THERMO = [
    ('k2369', False),
    ('k3822', False),
    ('m1261', True),
    ('ptmul', True),
    ('ptmuld', True),
    ('q3421', False),
    ('s461', False),
    ('s571', False),
    ('s669', False),
    ('s783', False),
    ('s2648', False),
    ('s8754', False),
    ('ssym', False),
]


def _seed_sd(vals: list[float] | np.ndarray) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return float('nan')
    return float(np.std(a, ddof=1))


def _load_canonical_esmc(fr: D.Frame, ds_key: str, fam: str, sigma: str) -> dict[str, np.ndarray] | None:
    """Load available seeds (1..3) of Canonical MegaScale ESMC-MSR on ``fr``."""
    target_ds = D.PARENT.get(ds_key, ds_key)
    wts, cbs, deps, wt_adds = [], [], [], []
    for s in (1, 2, 3):
        p = None
        for d_try in (ds_key, target_ds):
            base = resolve_bench_family_dir(runner_folder(d_try), fam, s)
            c1 = base / f'best.ckpt_sigma{sigma}_unmasked_predictions.csv'
            c2 = base / f'best.ckpt_sigma{sigma}_skip_reverse_unmasked_predictions.csv'
            if c1.exists():
                p = c1
                break
            if c2.exists():
                p = c2
                break
        if p is None:
            continue
        d = _extract_frame_preds_from_csv(fr.spine, p, ds_key)
        if not d or 'wt' not in d:
            continue
        wt = np.asarray(d['wt'], dtype=float)
        cb = np.asarray(d.get('comb', wt), dtype=float)
        dep = np.asarray(d.get('dep', np.where(fr.spine['n_mut'].to_numpy(int) == 1, wt, cb)), dtype=float)
        wt_add = np.asarray(d.get('wt+', wt), dtype=float)
        wts.append(wt)
        cbs.append(cb)
        deps.append(dep)
        wt_adds.append(wt_add)
    if not wts:
        return None
    return {
        'wt': np.stack(wts, axis=0),
        'comb': np.stack(cbs, axis=0),
        'dep': np.stack(deps, axis=0),
        'wt+': np.stack(wt_adds, axis=0),
    }


def _load_all_canonical_esmc(fr: D.Frame, ds_key: str) -> dict[str, dict[str, np.ndarray] | None]:
    return {mname: _load_canonical_esmc(fr, ds_key, fam, sig) for mname, fam, sig in CANONICAL_ESMC_SPECS}


def _row(
    section: str,
    benchmark: str,
    subset: str,
    model: str,
    val: float = np.nan,
    val_sd: float = np.nan,
    r: float = np.nan,
    r_sd: float = np.nan,
    rmse: float = np.nan,
    rmse_sd: float = np.nan,
    p: float = np.nan,
    ci95_lo: float = np.nan,
    ci95_hi: float = np.nan,
    n_seeds: int = 1,
    n_units: int = 0,
    n_variants: int = 0,
    B: int = 1000,
    is_unlinked: bool = False,
    **extra,
) -> dict:
    d = {
        'section': section,
        'benchmark': benchmark,
        'subset': subset,
        'model': model,
        'value': float(val) if np.isfinite(val) else np.nan,
        'value_sd': float(val_sd) if np.isfinite(val_sd) else np.nan,
        'pearson_r': float(r) if np.isfinite(r) else np.nan,
        'pearson_r_sd': float(r_sd) if np.isfinite(r_sd) else np.nan,
        'rmse': float(rmse) if np.isfinite(rmse) else np.nan,
        'rmse_sd': float(rmse_sd) if np.isfinite(rmse_sd) else np.nan,
        'p_one_sided': float(p) if np.isfinite(p) else np.nan,
        'ci95_lo': float(ci95_lo) if np.isfinite(ci95_lo) else np.nan,
        'ci95_hi': float(ci95_hi) if np.isfinite(ci95_hi) else np.nan,
        'n_seeds': int(n_seeds),
        'n_units': int(n_units),
        'n_variants': int(n_variants),
        'B': int(B),
        'is_unlinked': bool(is_unlinked),
    }
    d.update(extra)
    return d


def _seed_weights_for(model_name: str, n_s: int, B: int, seed: int) -> np.ndarray:
    if n_s <= 1:
        return np.ones((B, 1), dtype=float)
    fam = model_family_for_seed_pairing(model_name)
    return seed_weights_for_family(fam, n_s, B, base_seed=seed)


def _eval_per_group_panel_sd(
    fr: D.Frame,
    msr_linked: np.ndarray,
    msr_unlinked: np.ndarray | None,
    comparators: list[tuple[str, np.ndarray]],
    mask: np.ndarray,
    group_col: str,
    *,
    section: str,
    benchmark: str,
    subset: str,
    B: int,
    seed: int = 42,
    return_reps: bool = False,
) -> list[dict] | tuple[list[dict], dict[str, np.ndarray], list[str]]:
    """Per-group mean Spearman rho, Pearson r, RMSE with exact across-seed SD (ddof=1)
    and joint group x seed paired bootstrap one-sided p vs ESM-MSR (handling n_seeds in {1, 2, 3}).
    """
    sp = fr.spine
    y = sp['y'].to_numpy(float)
    groups = sp[group_col].astype(str).to_numpy()
    uniq_g = sorted(np.unique(groups[mask]))
    n_variants = int(mask.sum())

    def per_grp_stats(P: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int]:
        P2 = np.atleast_2d(np.asarray(P, dtype=float))
        n_s = P2.shape[0]
        rhos, rs, rms = {}, {}, {}
        for g in uniq_g:
            m = mask & (groups == g)
            if m.sum() < 3:
                continue
            r_s = [TL.safe_spearman(P2[s, m], y[m]) for s in range(n_s)]
            p_s = [TL.safe_pearson(P2[s, m], y[m]) for s in range(n_s)]
            e_s = [TL.safe_rmse(P2[s, m], y[m]) for s in range(n_s)]
            if all(np.isfinite(r_s)):
                rhos[g] = np.asarray(r_s, dtype=float)
                rs[g] = np.asarray(p_s, dtype=float)
                rms[g] = np.asarray(e_s, dtype=float)
        return rhos, rs, rms, n_s

    def _agg(mat_dict: dict[str, np.ndarray], gs: list[str]) -> tuple[float, float]:
        M = np.vstack([mat_dict[g] for g in gs])  # (n_g, n_s)
        per_s = np.nanmean(M, axis=0)            # (n_s,)
        return float(np.nanmean(per_s)), _seed_sd(per_s)

    m_rho, m_r, m_rm, msr_ns = per_grp_stats(msr_linked)
    valid_g = sorted(m_rho.keys())
    n_g = len(valid_g)
    g_idx = {g: i for i, g in enumerate(valid_g)}

    rng = np.random.default_rng(seed)
    g_w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(float) / max(n_g, 1)
    sw_msr = _seed_weights_for('ESM-MSR', msr_ns, B, seed=seed)

    pt_rho_m, sd_rho_m = _agg(m_rho, valid_g)
    pt_r_m, sd_r_m = _agg(m_r, valid_g)
    pt_rm_m, sd_rm_m = _agg(m_rm, valid_g)

    Mm_all = np.vstack([m_rho[g] for g in valid_g])
    reps_store: dict[str, np.ndarray] = {'ESM-MSR': np.einsum('bg,gs,bs->b', g_w, Mm_all, sw_msr)}

    out = [
        _row(
            section, benchmark, subset, 'ESM-MSR',
            val=pt_rho_m, val_sd=sd_rho_m, r=pt_r_m, r_sd=sd_r_m, rmse=pt_rm_m, rmse_sd=sd_rm_m,
            p=np.nan, n_seeds=msr_ns, n_units=n_g, n_variants=n_variants, B=B, is_unlinked=False,
        )
    ]

    all_comps: list[tuple[str, np.ndarray, bool]] = []
    if msr_unlinked is not None:
        all_comps.append(('ESM-MSR (unlinked)', msr_unlinked, True))
    for cname, carr in comparators:
        all_comps.append((cname, carr, False))

    for cname, carr, is_un in all_comps:
        c_rho, c_r, c_rm, c_ns = per_grp_stats(carr)
        common = [g for g in valid_g if g in c_rho]
        if not common:
            continue
        ii = [g_idx[g] for g in common]
        gw_c = g_w[:, ii]
        gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
        Mm = np.vstack([m_rho[g] for g in common])
        Mc = np.vstack([c_rho[g] for g in common])
        sw_c = _seed_weights_for(cname, c_ns, B, seed=seed)
        reps_m = np.einsum('bg,gs,bs->b', gw_c, Mm, sw_msr)
        reps_c = np.einsum('bg,gs,bs->b', gw_c, Mc, sw_c) if c_ns > 1 else (gw_c @ Mc[:, 0])
        reps_store[cname] = reps_c

        pt_rho_c, sd_rho_c = _agg(c_rho, common)
        pt_r_c, sd_r_c = _agg(c_r, common)
        pt_rm_c, sd_rm_c = _agg(c_rm, common)
        same_mc = (Mm.shape == Mc.shape and np.allclose(Mm, Mc, atol=1e-12, rtol=0.0))
        d_mc = reps_m - reps_c
        p_c = np.nan if same_mc else TL.one_sided_p(d_mc)
        ci_lo, ci_hi = (np.nan, np.nan) if same_mc else TL.delta_ci95(d_mc)
        out.append(_row(
            section, benchmark, subset, cname,
            val=pt_rho_c, val_sd=sd_rho_c, r=pt_r_c, r_sd=sd_r_c, rmse=pt_rm_c, rmse_sd=sd_rm_c,
            p=p_c, ci95_lo=ci_lo, ci95_hi=ci_hi,
            n_seeds=c_ns, n_units=len(common), n_variants=n_variants, B=B, is_unlinked=is_un,
        ))

    if return_reps:
        return out, reps_store, valid_g
    return out


def _mega_deployed_comparators(
    fr_m: D.Frame,
    dg_m: np.ndarray,
    esm3_mega: dict,
    esmc_mega: dict,
    *,
    include_dual_wt_variants: bool = True,
    singles_only: bool = False,
) -> list[tuple[str, np.ndarray]]:
    comps: list[tuple[str, np.ndarray]] = []
    if include_dual_wt_variants:
        comps.append(('ESM-MSR Dual-View (incl. singles)', TL.apply_link(fr_m.preds['msrp0:comb'], dg_m)))
        if not singles_only:
            comps.append(('ESM-MSR (WT-view only)', TL.apply_link(fr_m.preds['msrp0:wt'], dg_m)))
    msr05 = fr_m.preds['msrp0@0.5:wt'] if singles_only else TL.deployed_arr(fr_m, 'msrp0@0.5:wt', 'msrp0@0.5:comb')
    comps.append(('ESM-MSR σ=0.5', TL.apply_link(msr05, dg_m)))

    # Group 2: Canonical ESMC-MSR (all 4 combinations, Tobit-linked on MegaScale)
    for mname, _, _ in CANONICAL_ESMC_SPECS:
        em = esmc_mega.get(mname)
        if em is not None:
            arr = em['wt'] if singles_only else em['dep']
            comps.append((mname, TL.apply_link(arr, dg_m)))

    # Group 3: Zero-shot ESM models
    for m_zs in ZS_ESM_SI:
        if esm3_mega.get(m_zs):
            arr = esm3_mega[m_zs]['wt'] if singles_only else esm3_mega[m_zs]['dep']
            comps.append((m_zs, arr))

    # Group 4: Other zero-shot models (ProSST always uses canonical WT-view outside isolated epistasis)
    for cname, k in (('ProteinMPNN', 'pmpnn'), ('ProSST', 'prosst')):
        if k in fr_m.preds:
            comps.append((cname, fr_m.preds[k]))

    # Group 5: Other Canonical transfer learning models (retrains paired with published checkpoints)
    for cname, ks, km in (
        ('MutateEverything', 'me1', 'me2'),
        ('ThermoMPNN', 'tmpnn', 'tmpnnd'),
        ('ThermoMPNN (published)', 'tmpnnpub', 'tmpnndpub'),
        ('SPURS', 'spurs', 'spursm'),
        ('SPURS (published)', 'spurspub', 'spurspubm'),
    ):
        if singles_only:
            if ks in fr_m.preds:
                comps.append((cname, fr_m.preds[ks]))
        elif ks in fr_m.preds and km in fr_m.preds:
            comps.append((cname, TL.deployed_arr(fr_m, ks, km)))

    # Group 6: Externally supervised & physics models
    for cname, k, _ in PUBLIC_OPT:
        if k in fr_m.preds:
            comps.append((cname, fr_m.preds[k]))
    return comps


def compute_s2c_overall_doubles(fr_m: D.Frame, esm3_mega: dict, esmc_mega: dict, B: int) -> pd.DataFrame:
    print(f'[S2c] Computing Canonical MegaScale Overall, Singles, Stab/Destab & Doubles (B={B})...', flush=True)
    sp = fr_m.spine
    use = sp['use'].to_numpy(bool)
    n_mut = sp['n_mut'].to_numpy(int)
    y = sp['y'].to_numpy(float)
    dg = sp['dG_wt'].to_numpy(float)

    rows: list[dict] = []

    # 1. Overall, Stabilizing (>0), Destabilizing (<=0) using deployed mixture
    msr_dep_un = TL.deployed_arr(fr_m, 'msrp0:wt', 'msrp0:comb')
    msr_dep_lk = TL.apply_link(msr_dep_un, dg)
    comps_all = _mega_deployed_comparators(fr_m, dg, esm3_mega, esmc_mega, include_dual_wt_variants=True, singles_only=False)

    for sub_lbl, m_sub, sd_seed in [
        ('per_domain_mean_spearman_overall', use, 101),
        ('per_domain_mean_spearman_stabilizing', use & (y > 0.0), 103),
        ('per_domain_mean_spearman_destabilizing', use & (y <= 0.0), 104),
    ]:
        rows.extend(_eval_per_group_panel_sd(
            fr_m, msr_dep_lk, msr_dep_un, comps_all, m_sub, 'group',
            section='megasplits_s2c_overall', benchmark='MegaScale_mega_splits_test', subset=sub_lbl, B=B, seed=sd_seed,
        ))

    # 2. Singles only (WT-view deployed; omit redundant WT-view only)
    msr_wt_un = np.atleast_2d(fr_m.preds['msrp0:wt'])
    msr_wt_lk = TL.apply_link(msr_wt_un, dg)
    comps_sing = _mega_deployed_comparators(fr_m, dg, esm3_mega, esmc_mega, include_dual_wt_variants=True, singles_only=True)
    rows.extend(_eval_per_group_panel_sd(
        fr_m, msr_wt_lk, msr_wt_un, comps_sing, use & (n_mut == 1), 'group',
        section='megasplits_s2c_overall', benchmark='MegaScale_mega_splits_test',
        subset='per_domain_mean_spearman_singles', B=B, seed=102,
    ))

    # 3. Doubles (Epistatic vs Additive) + within-model epi > add paired bootstrap p (Fig 1d counterpart)
    dbl_m = use & (n_mut == 2)
    m_cb_un = np.atleast_2d(fr_m.preds['msrp0:comb'])
    m_cb_lk = TL.apply_link(m_cb_un, dg)
    m_wt_un = np.atleast_2d(fr_m.preds['msrp0:wt'])
    m_wt_lk = TL.apply_link(m_wt_un, dg)

    comps_epi: list[tuple[str, np.ndarray]] = [
        ('ESM-MSR σ=0.5', TL.apply_link(fr_m.preds['msrp0@0.5:comb'], dg)),
    ]
    comps_add: list[tuple[str, np.ndarray]] = [
        ('ESM-MSR σ=0.5', TL.apply_link(fr_m.preds['msrp0@0.5:wt'], dg)),
    ]
    for mname, _, _ in CANONICAL_ESMC_SPECS:
        em = esmc_mega.get(mname)
        if em is not None:
            comps_epi.append((mname, TL.apply_link(em['comb'], dg)))
            comps_add.append((mname, TL.apply_link(em['wt+'], dg)))
    for m_zs in ZS_ESM_SI:
        if esm3_mega.get(m_zs):
            comps_epi.append((m_zs, esm3_mega[m_zs]['comb']))
            comps_add.append((m_zs, esm3_mega[m_zs]['wt+']))
    for cname, ck, ak in (
        ('ProteinMPNN', 'pmpnn', 'pmpnn+'),
        ('ProSST', 'prosst:comb', 'prosst'),
        ('MutateEverything', 'me2', 'me1'),
        ('ThermoMPNN', 'tmpnnd', 'tmpnn'),
        ('ThermoMPNN (published)', 'tmpnndpub', 'tmpnnpub'),
        ('SPURS', 'spursm', 'spurs'),
        ('SPURS (published)', 'spurspubm', 'spurspub'),
    ):
        if ck in fr_m.preds:
            comps_epi.append((cname, fr_m.preds[ck]))
        if ak in fr_m.preds:
            comps_add.append((cname, fr_m.preds[ak]))
    for cname, ck, ak in PUBLIC_OPT:
        if ck in fr_m.preds:
            comps_epi.append((cname, fr_m.preds[ck]))
        if ak in fr_m.preds:
            comps_add.append((cname, fr_m.preds[ak]))

    # Use identical RNG seed=105 on identical doubles mask so domain+seed draws pair exactly between epi and add!
    epi_rows, epi_reps, _ = _eval_per_group_panel_sd(
        fr_m, m_cb_lk, m_cb_un, comps_epi, dbl_m, 'group',
        section='megasplits_s2c_doubles', benchmark='MegaScale_mega_splits_test_doubles',
        subset='per_domain_mean_spearman_epistatic', B=B, seed=105, return_reps=True,
    )
    add_rows, add_reps, _ = _eval_per_group_panel_sd(
        fr_m, m_wt_lk, m_wt_un, comps_add, dbl_m, 'group',
        section='megasplits_s2c_doubles', benchmark='MegaScale_mega_splits_test_doubles',
        subset='per_domain_mean_spearman_additive', B=B, seed=105, return_reps=True,
    )
    for rr in epi_rows:
        m = rr['model']
        if m in epi_reps and m in add_reps:
            rr['p_epi_gt_add'] = TL.one_sided_p(epi_reps[m] - add_reps[m])
        else:
            rr['p_epi_gt_add'] = np.nan
    for rr in add_rows:
        rr['p_epi_gt_add'] = np.nan

    rows.extend(epi_rows)
    rows.extend(add_rows)
    return pd.DataFrame(rows)


def compute_s2e_backbone_origin(fr_m: D.Frame, esm3_mega: dict, esmc_mega: dict, B: int) -> pd.DataFrame:
    print(f'[S2e] Computing Canonical MegaScale backbone & origin strata (B={B})...', flush=True)
    sp = fr_m.spine
    use = sp['use'].to_numpy(bool)
    dg = sp['dG_wt'].to_numpy(float)

    msr_dep_un = TL.deployed_arr(fr_m, 'msrp0:wt', 'msrp0:comb')
    msr_dep_lk = TL.apply_link(msr_dep_un, dg)
    comps_dep = _mega_deployed_comparators(fr_m, dg, esm3_mega, esmc_mega, include_dual_wt_variants=True, singles_only=False)

    is_destab = (sp['code'].astype(str) != sp['group'].astype(str)).to_numpy()
    is_synth = sp['group'].astype(str).str.contains(r'rd\d|TrROS|EEHEE|HEEH|HHH|EHEE|r\d+_', regex=True).to_numpy()

    rows: list[dict] = []
    for idx_s, (bm, sub_lbl, m_sub, grp_col) in enumerate([
        ('MegaScale_mega_splits_test_backbone', 'per_code_mean_spearman_native', use & (~is_destab), 'code'),
        ('MegaScale_mega_splits_test_backbone', 'per_code_mean_spearman_destabilized', use & is_destab, 'code'),
        ('MegaScale_mega_splits_test_origin', 'per_group_mean_spearman_natural', use & (~is_synth), 'group'),
        ('MegaScale_mega_splits_test_origin', 'per_group_mean_spearman_synthetic', use & is_synth, 'group'),
    ]):
        rows.extend(_eval_per_group_panel_sd(
            fr_m, msr_dep_lk, msr_dep_un, comps_dep, m_sub, grp_col,
            section='megasplits_s2e', benchmark=bm, subset=sub_lbl, B=B, seed=201 + idx_s,
        ))
    return pd.DataFrame(rows)


def compute_s3c_epistasis(fr_m: D.Frame, esm3_mega: dict, esmc_mega: dict, B: int) -> pd.DataFrame:
    print(f'[S3c] Computing Canonical MegaScale epistasis hierarchy, RMSE & MCC (B={B})...', flush=True)
    sp = fr_m.spine
    idx = np.flatnonzero(sp['use'].to_numpy(bool))
    code = sp['code'].astype(str).to_numpy()[idx]
    mut = sp['mut'].astype(str).to_numpy()[idx]
    keys = [EPI_LIB.parse_mut_key(m, c) for m, c in zip(mut, code)]
    st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
    base_items = dict(
        code=code,
        mut_key=keys,
        subset_type=st,
        ddG=sp['y'].to_numpy(float)[idx],
        dddG=sp['dddG_ML'].to_numpy(float)[idx],
        dG_wt=sp['dG_wt'].to_numpy(float)[idx],
    )

    dg = sp['dG_wt'].to_numpy(float)[idx]
    wt_un = np.atleast_2d(fr_m.preds['msrp0:wt'])[:, idx]
    cb_un = np.atleast_2d(fr_m.preds['msrp0:comb'])[:, idx]
    wt_lk = TL.apply_link(wt_un, dg)
    cb_lk = TL.apply_link(cb_un, dg)
    wt05_un = np.atleast_2d(fr_m.preds['msrp0@0.5:wt'])[:, idx]
    cb05_un = np.atleast_2d(fr_m.preds['msrp0@0.5:comb'])[:, idx]
    wt05_lk = TL.apply_link(wt05_un, dg)
    cb05_lk = TL.apply_link(cb05_un, dg)
    ctx_full = TL.load_ctx_preds(fr_m, 'mega_splits-test', 'FINAL_p0_mega')

    ext_comp_defs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for m_zs in ZS_ESM_SI:
        if esm3_mega.get(m_zs):
            ext_comp_defs.append((m_zs, esm3_mega[m_zs]['wt'][:, idx], esm3_mega[m_zs]['comb'][:, idx]))
    for cname, wk, ck in (
        ('ProteinMPNN', 'pmpnn+', 'pmpnn'),
        ('ProSST', 'prosst', 'prosst:comb'),
        ('MutateEverything Stage 2', 'me1', 'me2'),
        ('ThermoMPNN-D', 'tmpnn', 'tmpnnd'),
        ('ThermoMPNN-D (published)', 'tmpnnpub', 'tmpnndpub'),
        ('SPURS-multi', 'spurs', 'spursm'),
        ('SPURS-multi (published)', 'spurspub', 'spurspubm'),
    ):
        if wk in fr_m.preds and ck in fr_m.preds:
            ext_comp_defs.append((cname, np.atleast_2d(fr_m.preds[wk])[:, idx], np.atleast_2d(fr_m.preds[ck])[:, idx]))
    for cname, ck, wk in PUBLIC_OPT:
        if ck in fr_m.preds:
            warr = fr_m.preds[wk] if wk in fr_m.preds else fr_m.preds[ck]
            ext_comp_defs.append((cname, np.atleast_2d(warr)[:, idx], np.atleast_2d(fr_m.preds[ck])[:, idx]))

    # Top sub-table (megasplits_s3c_hier): unlinked latent scale primary + Tobit-linked ref + 4 ESMC-MSR (unlinked) + ctx ctrl
    s3c_hier_defs: list[tuple[str, np.ndarray, np.ndarray]] = [
        ('ESM-MSR', wt_un, cb_un),
        ('ESM-MSR (Tobit-linked)', wt_lk, cb_lk),
        ('ESM-MSR σ=0.5', wt05_un, cb05_un),
    ]
    if ctx_full is not None:
        s3c_hier_defs.append(('ESM-MSR ctx ctrl', wt_un, ctx_full[:, idx]))
    for mname, _, _ in CANONICAL_ESMC_SPECS:
        em = esmc_mega.get(mname)
        if em is not None:
            s3c_hier_defs.append((mname, em['wt'][:, idx], em['comb'][:, idx]))
    s3c_hier_defs.extend(ext_comp_defs)

    # Bottom sub-tables (RMSE / MCC): Tobit-linked primary + unlinked ref + 4 ESMC-MSR (Tobit-linked) + ctx ctrl
    s3c_cal_defs: list[tuple[str, np.ndarray, np.ndarray]] = [
        ('ESM-MSR', wt_lk, cb_lk),
        ('ESM-MSR (unlinked)', wt_un, cb_un),
        ('ESM-MSR σ=0.5', wt05_lk, cb05_lk),
    ]
    if ctx_full is not None:
        s3c_cal_defs.append(('ESM-MSR ctx ctrl', wt_lk, TL.apply_link(ctx_full[:, idx], dg)))
    for mname, _, _ in CANONICAL_ESMC_SPECS:
        em = esmc_mega.get(mname)
        if em is not None:
            s3c_cal_defs.append((mname, TL.apply_link(em['wt'][:, idx], dg), TL.apply_link(em['comb'][:, idx], dg)))
    s3c_cal_defs.extend(ext_comp_defs)

    s3a_metric_map = [
        ('naive', 'naive_rho', 'naive_rho (all_doubles)'),
        ('beyond', 'beyond_rho', 'beyond_rho (all_doubles)'),
        ('line', 'line_rho', 'line_rho (all_doubles)'),
        ('cmag_all', 'cell_mag_pooled', 'cell_mag_pooled (all_doubles)'),
        ('cmag_gt0', 'cell_mag_pooled_sub0', 'cell_mag_pooled_sub0 (dG_add_gt0)'),
    ]

    rows: list[dict] = []
    dpred_by_model: dict[str, np.ndarray] = {}
    sat_pred_by_model: dict[str, np.ndarray] = {}
    tbls_by_model: dict[str, list] = {}
    sat_true_ref: np.ndarray | None = None
    tbl_ref = None

    for mname, W, C in s3c_hier_defs:
        n_s = min(W.shape[0], C.shape[0])
        tbl_list = []
        acc = {k: [] for k in ('naive', 'beyond', 'line', 'cmag_all', 'cmag_gt0', 'r_all', 'rm_all')}
        for s in range(n_s):
            items = dict(base_items, wt=W[s], mt=C[s], comb=C[s])
            tbl = E.Table(items, None, heads=('comb', 'add'))
            tbl_list.append(tbl)
            if tbl_ref is None:
                tbl_ref = tbl
            res = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
            dp = tbl.P['comb'] - (tbl.PA['add'] + tbl.PB['add'])
            dt = tbl.dddG
            acc['naive'].append(res['naive_rho'])
            acc['beyond'].append(res['beyond_rho'])
            acc['line'].append(res['line_rho'])
            acc['cmag_all'].append(res['cell_mag_pooled'])
            acc['cmag_gt0'].append(res['cell_mag_pooled_sub0'])
            acc['r_all'].append(TL.safe_pearson(dp, dt))
            acc['rm_all'].append(TL.safe_rmse(dp, dt))

        tbls_by_model[mname] = tbl_list
        n_u = int(tbl_ref.lib.max() + 1) if tbl_ref is not None else 20
        n_v_all = int(len(tbl_ref.dddG)) if tbl_ref is not None else 16923
        n_v_gt0 = int((tbl_ref.x > 0).sum()) if tbl_ref is not None else 0
        for mk, _, sub_lbl in s3a_metric_map:
            rows.append(_row(
                'megasplits_s3c_hier', 'MegaScale_mega_splits_epistasis_5level', sub_lbl, mname,
                val=float(np.mean(acc[mk])), val_sd=_seed_sd(acc[mk]),
                r=float(np.mean(acc['r_all'])), r_sd=_seed_sd(acc['r_all']),
                rmse=float(np.mean(acc['rm_all'])), rmse_sd=_seed_sd(acc['rm_all']),
                n_seeds=n_s, n_units=n_u, n_variants=(n_v_gt0 if mk == 'cmag_gt0' else n_v_all),
                B=B, is_unlinked=False,
            ))

    for mname, W, C in s3c_cal_defs:
        n_s = min(W.shape[0], C.shape[0])
        dps, sat_ps = [], []
        acc = {k: [] for k in ('r_all', 'rm_all', 'r_gt0', 'rm_gt0', 'mcc_raw', 'mcc_sat')}
        for s in range(n_s):
            items = dict(base_items, wt=W[s], mt=C[s], comb=C[s])
            tbl = E.Table(items, None, heads=('comb', 'add'))
            dp = tbl.P['comb'] - (tbl.PA['add'] + tbl.PB['add'])
            dps.append(dp)
            dt = tbl.dddG
            gt0 = tbl.x > 0
            ym_s, yp_s = EPI_LIB.beyond_per_domain(tbl, 'comb')
            if sat_true_ref is None:
                sat_true_ref = ym_s
            sat_ps.append(yp_s)
            acc['r_all'].append(TL.safe_pearson(dp, dt))
            acc['rm_all'].append(TL.safe_rmse(dp, dt))
            acc['r_gt0'].append(TL.safe_pearson(dp[gt0], dt[gt0]))
            acc['rm_gt0'].append(TL.safe_rmse(dp[gt0], dt[gt0]))
            acc['mcc_raw'].append(TL.safe_mcc(dp > 0, dt > 0))
            ok_s = np.isfinite(ym_s) & np.isfinite(yp_s)
            acc['mcc_sat'].append(TL.safe_mcc(yp_s[ok_s] > 0, ym_s[ok_s] > 0))

        dpred_by_model[mname] = np.vstack(dps)
        sat_pred_by_model[mname] = np.vstack(sat_ps)
        is_un = (mname == 'ESM-MSR (unlinked)')
        n_u = int(tbl_ref.lib.max() + 1)
        rows.append(_row(
            'megasplits_s3c_rmse', 'MegaScale_mega_splits_epistasis_RMSE', 'all_doubles', mname,
            val=float(np.mean(acc['rm_all'])), val_sd=_seed_sd(acc['rm_all']),
            r=float(np.mean(acc['r_all'])), r_sd=_seed_sd(acc['r_all']),
            rmse=float(np.mean(acc['rm_all'])), rmse_sd=_seed_sd(acc['rm_all']),
            n_seeds=n_s, n_units=n_u, n_variants=int(len(tbl_ref.dddG)), B=B, is_unlinked=is_un,
        ))
        rows.append(_row(
            'megasplits_s3c_rmse', 'MegaScale_mega_splits_epistasis_RMSE', 'dG_add_gt0', mname,
            val=float(np.mean(acc['rm_gt0'])), val_sd=_seed_sd(acc['rm_gt0']),
            r=float(np.mean(acc['r_gt0'])), r_sd=_seed_sd(acc['r_gt0']),
            rmse=float(np.mean(acc['rm_gt0'])), rmse_sd=_seed_sd(acc['rm_gt0']),
            n_seeds=n_s, n_units=n_u, n_variants=int((tbl_ref.x > 0).sum()), B=B, is_unlinked=is_un,
        ))
        rows.append(_row(
            'megasplits_s3c_mcc', 'MegaScale_mega_splits_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', mname,
            val=float(np.mean(acc['mcc_raw'])), val_sd=_seed_sd(acc['mcc_raw']),
            n_seeds=n_s, n_units=n_u, n_variants=int(len(tbl_ref.dddG)), B=B, is_unlinked=is_un,
        ))
        rows.append(_row(
            'megasplits_s3c_mcc', 'MegaScale_mega_splits_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', mname,
            val=float(np.mean(acc['mcc_sat'])), val_sd=_seed_sd(acc['mcc_sat']),
            n_seeds=n_s, n_units=n_u, n_variants=int(len(tbl_ref.dddG)), B=B, is_unlinked=is_un,
        ))

    # Fast domain-cloning paired bootstrap across all 6 hierarchy levels (handles n_s in {1, 2, 3})
    tbl_by_ms = {(mname, s_i): t for mname, _, _ in s3c_hier_defs for s_i, t in enumerate(tbls_by_model[mname])}
    boot_m_specs = [(mname, mname, 'comb') for mname, _, _ in s3c_hier_defs]
    _, s3_reps_arr, s3_mnames = p06._fast_boot_epistasis_models(tbl_by_ms, boot_m_specs, B=B, seed=77, jobs=6)
    m_to_idx = {mname: i for i, (mname, _, _) in enumerate(s3c_hier_defs)}
    k_to_idx = {k: i for i, k in enumerate(s3_mnames)}
    msr_i = m_to_idx['ESM-MSR']
    for rr in rows:
        if rr['section'] != 'megasplits_s3c_hier' or rr['model'] == 'ESM-MSR':
            continue
        ci = m_to_idx[rr['model']]
        ek = next(ek for _, ek, sl in s3a_metric_map if sl == rr['subset'])
        ki = k_to_idx[ek]
        rr['p_one_sided'] = TL.one_sided_p(s3_reps_arr[:, msr_i, ki] - s3_reps_arr[:, ci, ki])

    # Paired bootstrap for RMSE & sign MCC (exact family-paired seed weights for n_s in {1, 2, 3})
    dt_all = tbl_ref.dddG
    gt0_mask = tbl_ref.x > 0
    dg_id = np.asarray(tbl_ref.lib, dtype=int)
    n_dg = int(dg_id.max()) + 1
    rng = np.random.default_rng(77)
    gw = rng.multinomial(n_dg, np.full(n_dg, 1.0 / n_dg), size=B).astype(float)

    for sub_k, mask_s in (('all_doubles', np.ones(len(dt_all), bool)), ('dG_add_gt0', gt0_mask)):
        dt_s = dt_all[mask_s]
        dg_s = dg_id[mask_s]
        cnt_d = np.bincount(dg_s, minlength=n_dg).astype(float)
        tot_n = gw @ cnt_d

        def boot_rmse(mname: str, dp_arr: np.ndarray) -> np.ndarray:
            dp_s = dp_arr[:, mask_s]
            n_s = dp_s.shape[0]
            sse_ds = np.zeros((n_dg, n_s), dtype=float)
            for s in range(n_s):
                np.add.at(sse_ds[:, s], dg_s, (dp_s[s] - dt_s) ** 2)
            sse_bs = gw @ sse_ds
            rmse_bs = np.sqrt(sse_bs / np.maximum(tot_n[:, None], 1.0))
            if n_s <= 1:
                return rmse_bs[:, 0]
            sw = _seed_weights_for(mname, n_s, B, seed=77)
            return np.sum(rmse_bs * sw, axis=1)

        reps_msr = boot_rmse('ESM-MSR', dpred_by_model['ESM-MSR'])
        for rr in rows:
            if rr['section'] == 'megasplits_s3c_rmse' and rr['subset'] == sub_k and rr['model'] != 'ESM-MSR':
                rr['p_one_sided'] = TL.one_sided_p(boot_rmse(rr['model'], dpred_by_model[rr['model']]) - reps_msr)

    def _boot_mcc_for(pred_dict: dict[str, np.ndarray], tpos: np.ndarray, sub_lbl: str):
        def boot_mcc(mname: str, dp_arr: np.ndarray) -> np.ndarray:
            n_s = dp_arr.shape[0]
            tp_ds = np.zeros((n_dg, n_s)); tn_ds = np.zeros((n_dg, n_s))
            fp_ds = np.zeros((n_dg, n_s)); fn_ds = np.zeros((n_dg, n_s))
            for s in range(n_s):
                ok = np.isfinite(dp_arr[s]) & np.isfinite(tpos)
                ppos = dp_arr[s] > 0
                np.add.at(tp_ds[:, s], dg_id[ok], (ppos[ok] & tpos[ok]).astype(float))
                np.add.at(tn_ds[:, s], dg_id[ok], ((~ppos[ok]) & (~tpos[ok])).astype(float))
                np.add.at(fp_ds[:, s], dg_id[ok], (ppos[ok] & (~tpos[ok])).astype(float))
                np.add.at(fn_ds[:, s], dg_id[ok], ((~ppos[ok]) & tpos[ok]).astype(float))
            tp = gw @ tp_ds; tn = gw @ tn_ds; fp = gw @ fp_ds; fn = gw @ fn_ds
            den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            mcc_bs = np.where(den > 0, (tp * tn - fp * fn) / np.maximum(den, 1e-12), 0.0)
            if n_s <= 1:
                return mcc_bs[:, 0]
            sw = _seed_weights_for(mname, n_s, B, seed=77)
            return np.sum(mcc_bs * sw, axis=1)

        mcc_msr = boot_mcc('ESM-MSR', pred_dict['ESM-MSR'])
        for rr in rows:
            if rr['section'] == 'megasplits_s3c_mcc' and rr['subset'] == sub_lbl and rr['model'] != 'ESM-MSR':
                rr['p_one_sided'] = TL.one_sided_p(mcc_msr - boot_mcc(rr['model'], pred_dict[rr['model']]))

    _boot_mcc_for(dpred_by_model, dt_all > 0, 'epistasis_sign_MCC_raw_dddG_gt0')
    _boot_mcc_for(sat_pred_by_model, sat_true_ref > 0, 'epistasis_sign_MCC_saturation_corrected_r_gt0')
    return pd.DataFrame(rows)


def compute_s6c_ndcg_and_gain(fr_m: D.Frame, esm3_mega: dict, esmc_mega: dict, B: int) -> pd.DataFrame:
    print(f'[S6c-ND/Gain] Computing Canonical MegaScale NDCG@96 and Property Gain @ k=96 (B={B})...', flush=True)
    sp = fr_m.spine
    use = sp['use'].to_numpy(bool)
    n_mut = sp['n_mut'].to_numpy(int)
    dg = sp['dG_wt'].to_numpy(float)
    y = sp['y'].to_numpy(float)
    groups = sp['group'].astype(str).to_numpy()
    rows: list[dict] = []

    # Part 1: Rectified NDCG@96 (Overall, Singles, Doubles) — drop strictly redundant unlinked & sigma=0 & published
    msr_un = TL.deployed_arr(fr_m, 'msrp0:wt', 'msrp0:comb')
    msr_lk = TL.apply_link(msr_un, dg)
    model_arrs: list[tuple[str, np.ndarray]] = [('ESM-MSR', msr_lk)]
    for cname, arr in _mega_deployed_comparators(fr_m, dg, esm3_mega, esmc_mega, include_dual_wt_variants=True, singles_only=False):
        model_arrs.append((cname, np.atleast_2d(arr)))

    for sub_lbl, m_sub in [
        ('ndcg96_rectified_overall', use),
        ('ndcg96_rectified_singles', use & (n_mut == 1)),
        ('ndcg96_rectified_doubles', use & (n_mut == 2)),
    ]:
        doms_m = sorted(np.unique(groups[m_sub]))
        per_dom: dict[str, dict[str, np.ndarray]] = {}
        n_seeds_by_m: dict[str, int] = {}
        for mname, P in model_arrs:
            n_seeds_by_m[mname] = P.shape[0]
            dmap = {}
            for d in doms_m:
                mask = m_sub & (groups == d) & np.isfinite(P).all(axis=0)
                if mask.sum() < 1:
                    continue
                vals = np.array([ndcg96_rectified(P[s, mask], y[mask]) for s in range(P.shape[0])], dtype=float)
                if np.isfinite(vals).all():
                    dmap[d] = vals
            per_dom[mname] = dmap

        msr_doms = sorted(per_dom['ESM-MSR'])
        idx_map = {d: i for i, d in enumerate(msr_doms)}
        rng = np.random.default_rng(520)
        gw = rng.multinomial(len(msr_doms), np.full(len(msr_doms), 1.0 / len(msr_doms)), size=B).astype(float) / len(msr_doms)
        sw_msr = _seed_weights_for('ESM-MSR', n_seeds_by_m['ESM-MSR'], B, seed=520)
        n_vars = int(m_sub.sum())
        for mname, _ in model_arrs:
            common = [d for d in msr_doms if d in per_dom[mname]]
            if not common:
                continue
            ii = [idx_map[d] for d in common]
            gw_c = gw[:, ii]
            gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
            Mm = np.vstack([per_dom['ESM-MSR'][d] for d in common])
            Mc = np.vstack([per_dom[mname][d] for d in common])
            n_s = Mc.shape[1]
            sw_c = _seed_weights_for(mname, n_s, B, seed=520)
            reps_m = np.einsum('bd,ds,bs->b', gw_c, Mm, sw_msr)
            reps_c = np.einsum('bd,ds,bs->b', gw_c, Mc, sw_c) if n_s > 1 else (gw_c @ Mc[:, 0])
            p_v = np.nan if mname == 'ESM-MSR' else TL.one_sided_p(reps_m - reps_c)
            per_s = Mc.mean(axis=0)
            rows.append(_row(
                'megasplits_s6c_ndcg', 'MegaScale_mega_splits_test', sub_lbl, mname,
                val=float(np.mean(per_s)), val_sd=_seed_sd(per_s),
                p=p_v, n_seeds=n_s, n_units=len(common), n_variants=n_vars, B=B, is_unlinked=False,
            ))

    # Part 2: Property Gain @ k=96 across ASA x hydrophobicity quadrants (singles only; + Picks %)
    prop_bundle = _compute_mega_asa_k96_bundle(B=B, k=96)
    counts = prop_bundle['counts']
    cat_labels = prop_bundle['cat_labels']
    n_dom_pg = prop_bundle['n_domains']
    n_mut_pg = prop_bundle['n_muts']

    single = (sp['use'] & (sp['n_mut'] == 1)).to_numpy()
    feat = p09._load_tsu_features(sp['id'].tolist())
    asa = feat['rel_ASA'].to_numpy(float)
    dh = feat['d_hydrophobicity'].to_numpy(float)
    pool = single & np.isfinite(asa) & np.isfinite(dh)
    cat = np.nan_to_num(np.asarray(2 * (dh > 0) + (asa > 0.5), float)).astype(int)
    libs = sorted(np.unique(sp['group'].to_numpy()[single]))
    dom_idx = [d for d in (np.flatnonzero(pool & (groups == lib)) for lib in libs) if len(d)]

    extra_gain_models: list[tuple[str, np.ndarray]] = [
        ('ESM-MSR', TL.apply_link(np.atleast_2d(fr_m.preds['msrp0:wt']), dg)),
    ]
    for cname, arr in _mega_deployed_comparators(fr_m, dg, esm3_mega, esmc_mega, include_dual_wt_variants=True, singles_only=True):
        extra_gain_models.append((cname, np.atleast_2d(arr)))

    gain_by_m: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mname, P in extra_gain_models:
        fr_tmp = D.Frame('tmp', fr_m.spine, {'p': P})
        st = p09._model_cat_stats(fr_tmp, [dict(name=mname, key='p')], y, cat, len(cat_labels), dom_idx, 96, positive_only=False)
        # st[mname] = (gain_arr[n_seeds, n_dom, 4], picks_arr[n_seeds, n_dom, 4])
        gain_by_m[mname] = (st[mname][0], st[mname][1])

    fr_orc = D.Frame('orc', fr_m.spine, {'o': y[None, :]})
    st_orc = p09._model_cat_stats(fr_orc, [dict(name='Oracle', key='o')], y, cat, len(cat_labels), dom_idx, 96, positive_only=False)
    gain_by_m['Top 96 per Domain'] = (st_orc['Oracle'][0], st_orc['Oracle'][1])

    V_msr = gain_by_m['ESM-MSR'][0]

    def _boot_gain_reps(mname: str, V_arr: np.ndarray, q_idx: int | None) -> np.ndarray:
        vals = V_arr.sum(axis=2) if q_idx is None else V_arr[:, :, q_idx]  # (n_seeds, n_dom)
        n_s = vals.shape[0]
        if n_s <= 1:
            return (counts @ vals[0]) / n_dom_pg
        sw = _seed_weights_for(mname, n_s, B, seed=17)
        return np.einsum('bd,sd,bs->b', counts, vals, sw) / n_dom_pg

    q_specs = [(None, 'Total rectified gain @ k=96 (sum over 4 quadrants)')] + [
        (i, lbl) for i, lbl in enumerate(cat_labels)
    ]
    for q_i, q_lbl in q_specs:
        r_msr = _boot_gain_reps('ESM-MSR', V_msr, q_i)
        for mname, (V_arr, P_arr) in gain_by_m.items():
            vals = V_arr.sum(axis=2) if q_i is None else V_arr[:, :, q_i]  # (n_seeds, n_dom)
            per_s = vals.mean(axis=1)
            n_s = vals.shape[0]
            if q_i is None:
                pk_mean, pk_sd = 100.0, 0.0 if n_s > 1 else np.nan
            else:
                tot_picks = np.maximum(P_arr.sum(axis=2), 1.0)
                pk_per_s = (100.0 * P_arr[:, :, q_i] / tot_picks).mean(axis=1)
                pk_mean, pk_sd = float(np.mean(pk_per_s)), _seed_sd(pk_per_s)
            p_v = np.nan if mname in ('ESM-MSR', 'Top 96 per Domain') else TL.one_sided_p(r_msr - _boot_gain_reps(mname, V_arr, q_i))
            rows.append(_row(
                'megasplits_s6c_gain', 'MegaScale_mega_splits_singles_k96', q_lbl, mname,
                val=float(np.mean(per_s)), val_sd=_seed_sd(per_s),
                p=p_v, n_seeds=n_s, n_units=n_dom_pg, n_variants=n_mut_pg, B=B, is_unlinked=False,
                picks_pct=pk_mean, picks_pct_sd=pk_sd,
            ))

    return pd.DataFrame(rows)


def _eval_screening_benchmark(
    bm_key: str,
    fr: D.Frame,
    mask: np.ndarray,
    group_col: str,
    model_specs: list[tuple[str, np.ndarray, bool]],
    ks_and_metrics: list[tuple[int, str, str]],
    tau: float,
    B: int,
    seed_base: int = 7900,
) -> list[dict]:
    sp = fr.spine
    y = sp['y'].to_numpy(float)[mask]
    grp = sp[group_col].astype(str).to_numpy()[mask]
    n_vars = int(mask.sum())

    pool_stats: dict[str, tuple[float, float, float, float]] = {}
    for mname, P_raw, _ in model_specs:
        P = np.atleast_2d(P_raw)[:, mask]
        rs = [TL.safe_pearson(P[s], y) for s in range(P.shape[0])]
        rms = [TL.safe_rmse(P[s], y) for s in range(P.shape[0])]
        pool_stats[mname] = (float(np.nanmean(rs)), _seed_sd(rs), float(np.nanmean(rms)), _seed_sd(rms))

    ks_curve = (1, 3, 5, 10, 20, 50, 100)
    ks_all = sorted({K for K, _, _ in ks_and_metrics} | set(ks_curve))
    tabs_by_K: dict[int, dict[str, list[pd.DataFrame]]] = {}
    for K in ks_all:
        tabs_by_m: dict[str, list[pd.DataFrame]] = {}
        for mname, P_raw, _ in model_specs:
            P = np.atleast_2d(P_raw)[:, mask]
            tlist = []
            for s in range(P.shape[0]):
                ok = np.isfinite(P[s]) & np.isfinite(y)
                tab = scr_core.per_protein_table(grp[ok], P[s, ok], y[ok], K, tau, compute_random=False).set_index('group')
                tlist.append(tab)
            tabs_by_m[mname] = tlist
        tabs_by_K[K] = tabs_by_m

    out_rows: list[dict] = []
    ref_m = 'ESM-MSR'
    for K, col_k, met_lbl in ks_and_metrics:
        tabs_by_m = tabs_by_K[K]
        ref_tabs = tabs_by_m[ref_m]
        ref_units = sorted(set.intersection(*(set(t.index) for t in ref_tabs)))
        if col_k == 'rec':
            hits_ref = ref_tabs[0].reindex(ref_units)['hits'].to_numpy(float)
            ref_units = [u for u, h in zip(ref_units, hits_ref) if h > 0]
        uidx = {u: i for i, u in enumerate(ref_units)}
        n_u = len(ref_units)
        rng = np.random.default_rng(seed_base + K)
        gw = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B).astype(float) / n_u
        sw_ref = _seed_weights_for(ref_m, len(ref_tabs), B, seed=seed_base + K)

        for mname, _, is_un in model_specs:
            tlist = tabs_by_m[mname]
            common = [u for u in ref_units if all(u in t.index for t in tlist)]
            if not common:
                continue
            ii = [uidx[u] for u in common]
            gw_c = gw[:, ii]
            gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
            Am = np.column_stack([t.reindex(common)[col_k].to_numpy(float) for t in ref_tabs])
            Ac = np.column_stack([t.reindex(common)[col_k].to_numpy(float) for t in tlist])
            n_s = Ac.shape[1]
            sw_c = _seed_weights_for(mname, n_s, B, seed=seed_base + K)
            rm = np.einsum('bd,ds,bs->b', gw_c, Am, sw_ref)
            rc = np.einsum('bd,ds,bs->b', gw_c, Ac, sw_c) if n_s > 1 else (gw_c @ Ac[:, 0])
            p_v = np.nan if mname == ref_m else TL.one_sided_p(rm - rc)
            per_s = Ac.mean(axis=0)
            r_v, r_sd, rm_v, rm_sd = pool_stats[mname]
            out_rows.append(_row(
                'megasplits_s6c_screen', bm_key, f'{met_lbl}@K={K}', mname,
                val=float(np.mean(per_s)), val_sd=_seed_sd(per_s),
                r=r_v, r_sd=r_sd, rmse=rm_v, rmse_sd=rm_sd,
                p=p_v, n_seeds=n_s, n_units=len(common), n_variants=n_vars, B=B, is_unlinked=is_un,
            ))

    # Also emit 7-budget curve-average summary rows across ks_curve
    seen_mets: list[tuple[str, str]] = []
    for _, col_k, met_lbl in ks_and_metrics:
        if (col_k, met_lbl) not in seen_mets:
            seen_mets.append((col_k, met_lbl))
    for col_k, met_lbl in seen_mets:
        ref_units_k = [
            set.intersection(*(set(t.index) for t in tabs_by_K[K][ref_m]))
            for K in ks_curve
        ]
        ref_units = sorted(set.intersection(*ref_units_k))
        if col_k == 'rec':
            hits_ref = tabs_by_K[ks_curve[0]][ref_m][0].reindex(ref_units)['hits'].to_numpy(float)
            ref_units = [u for u, h in zip(ref_units, hits_ref) if h > 0]
        uidx = {u: i for i, u in enumerate(ref_units)}
        n_u = len(ref_units)
        seed_c = seed_base + (777 if col_k == 'hit' else 888)
        rng = np.random.default_rng(seed_c)
        gw = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B).astype(float) / n_u
        sw_ref = _seed_weights_for(ref_m, len(tabs_by_K[ks_curve[0]][ref_m]), B, seed=seed_c)
        for mname, _, is_un in model_specs:
            common = [
                u for u in ref_units
                if all(u in t.index for K in ks_curve for t in tabs_by_K[K][mname])
            ]
            if not common:
                continue
            ii = [uidx[u] for u in common]
            gw_c = gw[:, ii]
            gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
            Am_7 = np.mean([
                np.column_stack([t.reindex(common)[col_k].to_numpy(float) for t in tabs_by_K[K][ref_m]])
                for K in ks_curve
            ], axis=0)
            Ac_7 = np.mean([
                np.column_stack([t.reindex(common)[col_k].to_numpy(float) for t in tabs_by_K[K][mname]])
                for K in ks_curve
            ], axis=0)
            n_s = Ac_7.shape[1]
            sw_c = _seed_weights_for(mname, n_s, B, seed=seed_c)
            rm = np.einsum('bd,ds,bs->b', gw_c, Am_7, sw_ref)
            rc = np.einsum('bd,ds,bs->b', gw_c, Ac_7, sw_c) if n_s > 1 else (gw_c @ Ac_7[:, 0])
            p_v = np.nan if mname == ref_m else TL.one_sided_p(rm - rc)
            per_s = Ac_7.mean(axis=0)
            r_v, r_sd, rm_v, rm_sd = pool_stats[mname]
            out_rows.append(_row(
                'megasplits_s6c_screen', bm_key, f'{met_lbl}@mean_7_budgets', mname,
                val=float(np.mean(per_s)), val_sd=_seed_sd(per_s),
                r=r_v, r_sd=r_sd, rmse=rm_v, rmse_sd=rm_sd,
                p=p_v, n_seeds=n_s, n_units=len(common), n_variants=n_vars, B=B, is_unlinked=is_un,
            ))
    return out_rows


def compute_s6c_screening(fr_m: D.Frame, esm3_mega: dict, esmc_mega: dict, B: int) -> pd.DataFrame:
    """Canonical MegaScale Singles no-Cys screening ONLY (per Rule 6c; OOD S47-S49 deleted)."""
    print(f'[S6c-Screen] Computing Canonical MegaScale singles no-Cys screening (B={B})...', flush=True)
    sp_m = fr_m.spine
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp_m['mut']], dtype=bool)
    mask_m = sp_m['use'].to_numpy(bool) & (sp_m['n_mut'].to_numpy(int) == 1) & (~to_cys)
    dg_m = sp_m['dG_wt'].to_numpy(float)

    specs_m: list[tuple[str, np.ndarray, bool]] = [
        ('ESM-MSR', TL.apply_link(fr_m.preds['msrp0:wt'], dg_m), False),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr_m.preds['msrp0:wt']), True),
    ]
    for cname, arr in _mega_deployed_comparators(fr_m, dg_m, esm3_mega, esmc_mega, include_dual_wt_variants=True, singles_only=True):
        specs_m.append((cname, np.atleast_2d(arr), False))

    rows = _eval_screening_benchmark(
        'Canonical_MegaScale_singles_nocys', fr_m, mask_m, 'group', specs_m,
        [(1, 'hit', 'hit_rate_gt_0.5'), (10, 'hit', 'hit_rate_gt_0.5'), (50, 'hit', 'hit_rate_gt_0.5'),
         (10, 'rec', 'P_at_least_one_hit'), (50, 'rec', 'P_at_least_one_hit')],
        tau=0.5, B=B, seed_base=7900,
    )
    return pd.DataFrame(rows)


def _thermo_dataset_worker(args: tuple[str, bool, int]) -> list[dict]:
    ds, is_multi, B = args
    fr = load_mega_ext_frame(ds, holdout_clean=False)
    sp = fr.spine
    use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
    y = sp['y'].to_numpy(float)[use]
    n_total = int(use.sum())
    clusters = sp['cluster'].astype(str).to_numpy()[use]
    n_clusters = int(pd.Series(clusters).nunique())
    bm_label = EXT13_LABEL.get(ds, ds)

    # Load Canonical ESMC-MSR (4 combinations) & Zero-Shot ESM family
    esmc_map = _load_all_canonical_esmc(fr, ds)
    zs_map = {m: TL.load_model_on_frame(fr, ds, m) for m in ZS_ESM_SI}

    hd = 'comb' if is_multi else 'wt'
    msr_arr = np.atleast_2d(fr.preds[f'msrp0:{hd}'])[:, use]
    msr_ns = msr_arr.shape[0]

    # Ordered model dictionary (name -> 2D array (n_seeds, n_total))
    models: list[tuple[str, np.ndarray]] = [('ESM-MSR', msr_arr)]
    if is_multi:
        models.append(('ESM-MSR (WT-view only)', np.atleast_2d(fr.preds['msrp0:wt'])[:, use]))
    else:
        models.append(('ESM-MSR Dual-View (incl. singles)', np.atleast_2d(fr.preds['msrp0:comb'])[:, use]))
    if f'msrp0@0.5:{hd}' in fr.preds:
        models.append(('ESM-MSR σ=0.5', np.atleast_2d(fr.preds[f'msrp0@0.5:{hd}'])[:, use]))

    for mname, _, _ in CANONICAL_ESMC_SPECS:
        em = esmc_map.get(mname)
        if em is not None:
            models.append((mname, np.atleast_2d(em[hd])[:, use]))

    for m_zs in ZS_ESM_SI:
        zm = zs_map.get(m_zs)
        if zm is not None and hd in zm:
            models.append((m_zs, np.atleast_2d(zm[hd])[:, use]))

    if 'pmpnn' in fr.preds:
        models.append(('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn'])[:, use]))
    if 'prosst' in fr.preds:
        models.append(('ProSST', np.atleast_2d(fr.preds['prosst'])[:, use]))

    for cname, ks, km in (
        ('MutateEverything', 'me1', 'me2'),
        ('ThermoMPNN', 'tmpnn', 'tmpnnd'),
        ('ThermoMPNN (published)', 'tmpnnpub', 'tmpnndpub'),
        ('SPURS', 'spurs', 'spursm'),
        ('SPURS (published)', 'spurspub', 'spurspubm'),
    ):
        k_use = km if is_multi else ks
        if k_use in fr.preds:
            models.append((cname, np.atleast_2d(fr.preds[k_use])[:, use]))

    for cname, k, _ in PUBLIC_OPT:
        if k in fr.preds:
            models.append((cname, np.atleast_2d(fr.preds[k])[:, use]))

    # Partition into full-coverage (batch in one O(n) pass) vs partial-coverage (e.g., GeoDDG-3D on S8754/M1261)
    y_fin = np.isfinite(y) & np.isfinite(msr_arr).all(axis=0)
    full_models: list[tuple[str, np.ndarray]] = []
    partial_models: list[tuple[str, np.ndarray]] = []
    for mname, arr in models:
        if not np.isfinite(arr[:, y_fin]).any():
            continue
        if np.isfinite(arr[:, y_fin]).all():
            full_models.append((mname, arr))
        else:
            partial_models.append((mname, arr))

    out_rows: list[dict] = []

    def _summarize(
        mname: str, c_ok: np.ndarray, yv: np.ndarray, p_val: float, n_ok: int,
        ci_lo: float = np.nan, ci_hi: float = np.nan,
    ) -> dict:
        n_s = c_ok.shape[0]
        rhos = [TL.safe_spearman(c_ok[s], yv) for s in range(n_s)]
        rs = [TL.safe_pearson(c_ok[s], yv) for s in range(n_s)]
        rms = [TL.safe_rmse(c_ok[s], yv) for s in range(n_s)]
        return _row(
            'canonical_thermostability', bm_label, 'pooled_spearman_rho', mname,
            val=float(np.nanmean(rhos)), val_sd=_seed_sd(rhos),
            r=float(np.nanmean(rs)), r_sd=_seed_sd(rs),
            rmse=float(np.nanmean(rms)), rmse_sd=_seed_sd(rms),
            p=p_val, ci95_lo=ci_lo, ci95_hi=ci_hi,
            n_seeds=n_s, n_units=n_clusters, n_variants=n_ok, B=B, is_unlinked=False,
            dataset_key=ds, is_multi=bool(is_multi), resampling_unit='mutation_x_seed',
            n_total_variants=n_total,
        )

    if full_models:
        yv = y[y_fin]
        n_ok = int(y_fin.sum())
        mc_ok = np.arange(n_ok, dtype=np.int64)
        xr_dict = {
            mname: [p04._FastPooledRank(arr[s, y_fin]) for s in range(arr.shape[0])]
            for mname, arr in full_models
        }
        yr = p04._FastPooledRank(yv, need_inv=True)
        # unit='mutation', seed_w=None triggers L3-resident mutation resampling + family-paired seed weights for ns in {1, 2, 3}!
        _, rep_m = p04._eval_pooled_fast(
            xr_dict, yr, n_ok, mc_ok, scaf_counts=None, seed_w=None, workers=1, unit='mutation', mut_seed=1001, B_mut=B
        )
        for mname, arr in full_models:
            if mname == 'ESM-MSR':
                p_v, ci_lo, ci_hi = np.nan, np.nan, np.nan
            else:
                d_m = rep_m['ESM-MSR'] - rep_m[mname]
                p_v = TL.one_sided_p(d_m)
                ci_lo, ci_hi = TL.delta_ci95(d_m)
            out_rows.append(_summarize(mname, arr[:, y_fin], yv, p_v, n_ok, ci_lo=ci_lo, ci_hi=ci_hi))

    for idx_m, (mname, arr) in enumerate(partial_models):
        ok = y_fin & np.isfinite(arr).all(axis=0)
        n_ok = int(ok.sum())
        if n_ok < 5:
            continue
        yv = y[ok]
        mc_ok = np.arange(n_ok, dtype=np.int64)
        xr_dict = {
            'ESM-MSR': [p04._FastPooledRank(msr_arr[s, ok]) for s in range(msr_ns)],
            mname: [p04._FastPooledRank(arr[s, ok]) for s in range(arr.shape[0])],
        }
        yr = p04._FastPooledRank(yv, need_inv=True)
        _, rep_p = p04._eval_pooled_fast(
            xr_dict, yr, n_ok, mc_ok, scaf_counts=None, seed_w=None, workers=1, unit='mutation', mut_seed=3000 + idx_m, B_mut=B
        )
        d_p = rep_p['ESM-MSR'] - rep_p[mname]
        p_v = TL.one_sided_p(d_p)
        ci_lo, ci_hi = TL.delta_ci95(d_p)
        out_rows.append(_summarize(mname, arr[:, ok], yv, p_v, n_ok, ci_lo=ci_lo, ci_hi=ci_hi))

    print(f'  [thermo] finished {ds} ({len(out_rows)} models, n={n_total}, B={B})', flush=True)
    return out_rows


def compute_canonical_thermostability_all(B: int, workers: int = 6) -> pd.DataFrame:
    print(f'[Thermo-Can] Computing Comprehensive Canonical-Split External Thermostability (13 sets, B={B})...', flush=True)
    tasks = [(ds, is_m, B) for ds, is_m in EXT13_THERMO]
    all_rows: list[dict] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for part in ex.map(_thermo_dataset_worker, tasks):
                all_rows.extend(part)
    else:
        for tk in tasks:
            all_rows.extend(_thermo_dataset_worker(tk))
    return pd.DataFrame(all_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default 1000)')
    ap.add_argument(
        '--only', type=str, default='all',
        choices=('all', 's2c', 's2e', 's3c', 's6c', 'thermo'),
        help='Compute only one canonical table CSV',
    )
    ap.add_argument('--workers', type=int, default=6, help='Worker processes for external thermostability')
    args = ap.parse_args()
    B = int(args.B)
    TL.B_BOOT = B
    TL.B_EPI_HIER = B

    src_dir = results_dir('supplementary_figs', create=True) / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)

    need_mega = args.only in ('all', 's2c', 's2e', 's3c', 's6c')
    fr_m = esm3_mega = esmc_mega = None
    if need_mega:
        fr_m = D.load_frame('tsuboyama_mega_test', refresh=False, include_overlapped_esm3dg=True)
        fr_m = add_mega_sigma05_to_frame('tsuboyama_mega_test', fr_m)
        esm3_mega = {m: TL.load_model_on_frame(fr_m, 'tsuboyama_mega_test', m) for m in ZS_ESM_SI}
        esmc_mega = _load_all_canonical_esmc(fr_m, 'tsuboyama_mega_test')

    if args.only in ('all', 's2c'):
        df_s2c = compute_s2c_overall_doubles(fr_m, esm3_mega, esmc_mega, B)
        atomic_to_csv(df_s2c, src_dir / '_canonical_s2c_overall_doubles.csv', index=False)

    if args.only in ('all', 's2e'):
        df_s2e = compute_s2e_backbone_origin(fr_m, esm3_mega, esmc_mega, B)
        atomic_to_csv(df_s2e, src_dir / '_canonical_s2e_backbone_origin.csv', index=False)

    if args.only in ('all', 's3c'):
        df_s3c = compute_s3c_epistasis(fr_m, esm3_mega, esmc_mega, B)
        atomic_to_csv(df_s3c, src_dir / '_canonical_s3c_epistasis.csv', index=False)

    if args.only in ('all', 's6c'):
        df_s6c_nd = compute_s6c_ndcg_and_gain(fr_m, esm3_mega, esmc_mega, B)
        atomic_to_csv(df_s6c_nd, src_dir / '_canonical_s6c_ndcg_gain.csv', index=False)

        df_s6c_scr = compute_s6c_screening(fr_m, esm3_mega, esmc_mega, B)
        atomic_to_csv(df_s6c_scr, src_dir / '_canonical_s6c_screening.csv', index=False)

    if args.only in ('all', 'thermo'):
        df_th = compute_canonical_thermostability_all(B, workers=args.workers)
        atomic_to_csv(df_th, src_dir / '_canonical_thermostability_all.csv', index=False)

    print(f'\n[canonical_tables] Finished --only {args.only} at B={B} -> {src_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

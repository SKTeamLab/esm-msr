#!/usr/bin/env python3
"""Comprehensive comparison of all ESM3-small-open zero-shot variants across all benchmarks.

Compares the full 3 x 3 design matrix of ESM3-small-open (sigma = 0) runs:
  Regime:
    1. True ZS (pLDDT=1, nocal)   -- --sigma 0 --disable_calibration --plddt_mode one
    2. Calibrated (pLDDT=1, cal)  -- --sigma 0 --plddt_mode one (FINAL_p0/s1 calibration heads)
    3. Legacy cal. (pLDDT=0, cal) -- --sigma 0 --plddt_mode zero (no_plddt, earlier calibrated runs)
  Masking strategy:
    - unmasked     (WT-view + Dual-view / MT-view)
    - independent  (WT-view + Dual-view / MT-view; single-site masked marginal)
    - marginal     (joint masked marginal over all mutated sites; WT-view / direct multi)

Plus reference anchors:
  - Published ProteinGym ESM3 (on ProteinGym benchmarks)
  - ESM-MSR (FINAL_p0, sigma=1, 3-seed mean; Tobit-linked on MegaScale/MGnify/Rocklin)

Outputs a complete folder of supplementary tables (CSV, Markdown, and LaTeX booktabs) under:
  analysis/results/00_supplementary_figs/esm3_small_open_comparison/
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / 'src'), str(REPO_ROOT / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr.val_stats import tobit_link
from msr_analysis.data import Frame, build_spine, load_frame, sum_singles
from msr_analysis.heldout import excluded
from msr_analysis.mgnify import legacy_cens, load_mgnify
from msr_analysis.paths import (
    BASE,
    FINAL_MGNIFY,
    MGNIFY_TABLE,
    MSR,
    MSR_ROOT,
    PARENT_DATASET,
    PGYM,
    PGYM_REF_CSV,
    TASKS,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
    runner_folder,
)
from msr_analysis.proteingym import PG_CATEGORIES_ALPHA, PG_DROP, assay_has_multi, pgym_reference
from msr_analysis.registry import DMS3, EXT12, LABEL, TSU_CAPPED, TSU_MEGA
from msr_analysis.tables import write_stat_table
from msr_analysis.tobit import TOBIT


def fit_scale_bias(pred, y) -> tuple[float, float]:
    """Fit OLS y ~ a * pred + b on finite pairs."""
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(y)
    a, b = np.polyfit(pred[ok], y[ok], 1)
    return float(a), float(b)


def apply_calib(pred, ab: tuple[float, float]) -> np.ndarray:
    """Apply linear calibration a * pred + b."""
    return float(ab[0]) * np.asarray(pred, dtype=float) + float(ab[1])


def calc_rmse(pred, y) -> float:
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(y)
    return float(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2))) if ok.any() else np.nan


def calc_mae(pred, y) -> float:
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(y)
    return float(np.mean(np.abs(pred[ok] - y[ok]))) if ok.any() else np.nan

OUT_DIR = results_dir('00_supplementary_figs/esm3_small_open_comparison', create=True)

TRUE_ZS_CAT = MSR_ROOT / 'esm3_zeroshot_catalog' / 'esm3-small-open-true-zs'
NOCAL_STAGE = MSR_ROOT / 'esm3_zeroshot_stage' / 'esm3_s0_plddt1_nocal'
CAL_P1_CAT = MSR_ROOT / 'esm3_zeroshot_catalog' / 'esm3-small-open'
CAL_P1_STAGE = MSR_ROOT / 'esm3_zeroshot_stage' / 'esm3_sigma0_plddt1'
CAL_P0_REL = MSR / 'released_capped_w2a4_m16a16' / 'sigma0_no_plddt'
CAL_P0_MASKED = MSR / 'esm3_small_open_sigma0_masked_no_plddt'
CAL_P0_PGYM_WT = MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt' / 'FINAL_p0' / 's1'
CAL_P0_PGYM_COMB = MSR_ROOT / 'pgym_results' / 'unmasked-esm-msr-small' / 'sigma0.0_no_plddt'
CAL_P0_MGNIFY = FINAL_MGNIFY / 'baselines' / 'esm3_zeroshot_no_plddt' / 'mgnify' / 'predictions.csv.gz'

MIN_GROUP_N = 10

VARIANTS = [
    dict(
        id='true_zs_unmasked',
        label='ESM3-small-open (True ZS, pLDDT=1, unmasked)',
        short='True ZS (pLDDT=1, unmasked)',
        regime='True ZS (nocal)',
        plddt='1.0',
        masking='unmasked',
        calibrated=False,
    ),
    dict(
        id='true_zs_independent',
        label='ESM3-small-open (True ZS, pLDDT=1, independent)',
        short='True ZS (pLDDT=1, independent)',
        regime='True ZS (nocal)',
        plddt='1.0',
        masking='independent',
        calibrated=False,
    ),
    dict(
        id='true_zs_marginal',
        label='ESM3-small-open (True ZS, pLDDT=1, marginal)',
        short='True ZS (pLDDT=1, marginal)',
        regime='True ZS (nocal)',
        plddt='1.0',
        masking='marginal',
        calibrated=False,
    ),
    dict(
        id='cal_p1_unmasked',
        label='ESM3-small-open (Cal., pLDDT=1, unmasked)',
        short='Cal. σ=0 (pLDDT=1, unmasked)',
        regime='Calibrated (ESM-MSR seed 1)',
        plddt='1.0',
        masking='unmasked',
        calibrated=True,
    ),
    dict(
        id='cal_p1_independent',
        label='ESM3-small-open (Cal., pLDDT=1, independent)',
        short='Cal. σ=0 (pLDDT=1, independent)',
        regime='Calibrated (ESM-MSR seed 1)',
        plddt='1.0',
        masking='independent',
        calibrated=True,
    ),
    dict(
        id='cal_p1_marginal',
        label='ESM3-small-open (Cal., pLDDT=1, marginal)',
        short='Cal. σ=0 (pLDDT=1, marginal)',
        regime='Calibrated (ESM-MSR seed 1)',
        plddt='1.0',
        masking='marginal',
        calibrated=True,
    ),
    dict(
        id='cal_p0_unmasked',
        label='ESM3-small-open (Cal., no_plddt, unmasked)',
        short='Cal. σ=0 (pLDDT=0, unmasked)',
        regime='Legacy cal. (no_plddt)',
        plddt='0.0',
        masking='unmasked',
        calibrated=True,
    ),
    dict(
        id='cal_p0_independent',
        label='ESM3-small-open (Cal., no_plddt, independent)',
        short='Cal. σ=0 (pLDDT=0, independent)',
        regime='Legacy cal. (no_plddt)',
        plddt='0.0',
        masking='independent',
        calibrated=True,
    ),
    dict(
        id='cal_p0_marginal',
        label='ESM3-small-open (Cal., no_plddt, marginal)',
        short='Cal. σ=0 (pLDDT=0, marginal)',
        regime='Legacy cal. (no_plddt)',
        plddt='0.0',
        masking='marginal',
        calibrated=True,
    ),
]
VARIANT_BY_ID = {v['id']: v for v in VARIANTS}


# ----------------------------------------------------------------------------------------------
# Numeric helpers
# ----------------------------------------------------------------------------------------------
def safe_spearman(pred, y) -> float:
    p = np.asarray(pred, dtype=float)
    t = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(t)
    if ok.sum() < 3:
        return np.nan
    p, t = p[ok], t[ok]
    if np.ptp(p) == 0.0 or np.ptp(t) == 0.0:
        return np.nan
    return float(spearmanr(p, t)[0])


def safe_pearson(pred, y) -> float:
    p = np.asarray(pred, dtype=float)
    t = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(t)
    if ok.sum() < 3:
        return np.nan
    p, t = p[ok], t[ok]
    if np.ptp(p) == 0.0 or np.ptp(t) == 0.0:
        return np.nan
    return float(pearsonr(p, t)[0])


def per_group_spearman(pred, y, groups, mask=None, min_n: int = MIN_GROUP_N) -> tuple[float, float, int, int]:
    """Vectorized per-group Spearman returning (mean_rho, median_rho, n_groups, n_variants_in_valid_groups)."""
    p = np.asarray(pred, dtype=float)
    t = np.asarray(y, dtype=float)
    g = np.asarray(groups, dtype=object)
    ok = np.isfinite(p) & np.isfinite(t)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    p, t, g = p[ok], t[ok], g[ok]
    if len(p) == 0:
        return np.nan, np.nan, 0, 0
    codes, _ = pd.factorize(g, sort=False)
    counts = np.bincount(codes)
    keep_g = counts >= min_n
    if not keep_g.any():
        return np.nan, np.nan, 0, 0
    row_keep = keep_g[codes]
    if not row_keep.all():
        p, t, codes = p[row_keep], t[row_keep], codes[row_keep]
        codes, _ = pd.factorize(codes, sort=False)
    df = pd.DataFrame({'c': codes, 'p': p, 't': t})
    rp = df.groupby('c', sort=False)['p'].rank(method='average').to_numpy(dtype=float)
    rt = df.groupby('c', sort=False)['t'].rank(method='average').to_numpy(dtype=float)
    n_g = int(codes.max()) + 1
    n = np.bincount(codes, minlength=n_g).astype(float)
    sp = np.bincount(codes, weights=rp, minlength=n_g)
    st = np.bincount(codes, weights=rt, minlength=n_g)
    sp2 = np.bincount(codes, weights=rp * rp, minlength=n_g)
    st2 = np.bincount(codes, weights=rt * rt, minlength=n_g)
    spt = np.bincount(codes, weights=rp * rt, minlength=n_g)
    cov = spt - (sp * st) / n
    vp = sp2 - (sp * sp) / n
    vt = st2 - (st * st) / n
    valid = (n >= min_n) & (vp > 1e-12) & (vt > 1e-12)
    if not valid.any():
        return np.nan, np.nan, 0, 0
    rhos = cov[valid] / np.sqrt(vp[valid] * vt[valid])
    fin = np.isfinite(rhos)
    if not fin.any():
        return np.nan, np.nan, 0, 0
    rhos = rhos[fin]
    n_var = int(n[valid][fin].sum())
    return float(rhos.mean()), float(np.median(rhos)), int(len(rhos)), n_var


def align_by_id(spine_ids: np.ndarray, file_ids: np.ndarray, vals: np.ndarray) -> np.ndarray:
    file_ids = np.asarray(file_ids, dtype=object)
    vals = np.asarray(vals, dtype=float)
    if len(file_ids) == len(spine_ids) and (file_ids == spine_ids).all():
        return vals.copy()
    ser = pd.Series(vals, index=file_ids)
    ser = ser[~ser.index.duplicated(keep='first')]
    return ser.reindex(spine_ids).to_numpy(dtype=float)


# ----------------------------------------------------------------------------------------------
# File resolution for benchmark CSVs (EXT12, DMS3, Domainome, MegaScale)
# ----------------------------------------------------------------------------------------------
def _find_single_pred_csv(root: Path, ds: str, pattern: str = '*_predictions.csv') -> Path | None:
    if not root.is_dir():
        return None
    for cand_ds in (ds, runner_folder(ds)):
        d = root / cand_ds
        if d.is_dir():
            hits = sorted(p for p in d.rglob(pattern) if '_smoke' not in p.name)
            if hits:
                return hits[-1]
    return None


def resolve_bench_csv(variant_id: str, ds: str) -> Path | None:
    parent = PARENT_DATASET.get(ds, ds)
    rf = runner_folder(ds)
    rf_parent = runner_folder(parent)

    if variant_id.startswith('true_zs_'):
        strat = variant_id.replace('true_zs_', '')
        base = TRUE_ZS_CAT / strat
        if ds in TSU_CAPPED or ds in TSU_MEGA:
            p = base / 'megascale' / f'{rf}.csv'
        elif ds == 'domainome':
            p = base / 'domainome' / 'domainome.csv'
        elif ds in DMS3:
            p = base / 'dms' / f'{ds}.csv'
        else:
            p = base / 'external' / f'{ds}.csv'
            if not p.exists():
                p = base / 'external' / f'{parent}.csv'
        return p if p.exists() else None

    if variant_id.startswith('cal_p1_'):
        strat = variant_id.replace('cal_p1_', '')
        base = CAL_P1_CAT / strat
        if ds in TSU_CAPPED or ds in TSU_MEGA:
            p = base / 'megascale' / f'{rf}.csv'
        elif ds == 'domainome':
            p = base / 'domainome' / 'domainome.csv'
        elif ds in DMS3:
            p = base / 'dms' / f'{ds}.csv'
        else:
            p = base / 'external' / f'{parent}.csv'
        return p if p.exists() else None

    if variant_id == 'cal_p0_unmasked':
        for cand in (
            CAL_P0_REL / f'{ds}.csv',
            CAL_P0_REL / f'{parent}.csv',
        ):
            if cand.exists():
                return cand
        return None

    if variant_id in ('cal_p0_independent', 'cal_p0_marginal'):
        strat = variant_id.replace('cal_p0_', '')
        root = CAL_P0_MASKED / strat / 'analysis' / 'predictions'
        p = _find_single_pred_csv(root, ds)
        if p is None and parent != ds:
            p = _find_single_pred_csv(root, parent)
        return p

    raise KeyError(variant_id)


def load_variant_preds_on_spine(variant_id: str, ds: str, sp: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load available prediction heads aligned to ``sp``: wt, mt, comb, wt+, epi."""
    p = resolve_bench_csv(variant_id, ds)
    if p is None or not p.exists():
        return {}
    hdr = set(pd.read_csv(p, nrows=0).columns)
    want = ['id'] + [c for c in ('wt_lora_pred', 'mt_lora_pred', 'combined_pred') if c in hdr]
    if len(want) <= 1:
        return {}
    d = pd.read_csv(p, usecols=want, low_memory=False)
    ids = sp['id'].to_numpy(dtype=object)
    fids = d['id'].astype(str).to_numpy(dtype=object)
    out: dict[str, np.ndarray] = {}
    if 'wt_lora_pred' in d:
        out['wt'] = align_by_id(ids, fids, d['wt_lora_pred'].to_numpy(dtype=float))
    if 'mt_lora_pred' in d:
        out['mt'] = align_by_id(ids, fids, d['mt_lora_pred'].to_numpy(dtype=float))
    if 'combined_pred' in d:
        out['comb'] = align_by_id(ids, fids, d['combined_pred'].to_numpy(dtype=float))
    elif 'wt' in out and 'mt' in out:
        out['comb'] = 0.5 * (out['wt'] + out['mt'])

    # Note: for marginal strategy, wt_lora_pred IS the direct multi-site masked marginal score;
    # sum_singles(wt) gives the additive single-mutant sum, and wt - wt+ gives marginal epistasis.
    masking = VARIANT_BY_ID[variant_id]['masking']
    has_multi = bool((sp['n_mut'] > 1).any())
    if has_multi and 'wt' in out:
        wt_add = sum_singles(sp, out['wt'])
        out['wt+'] = wt_add
        if masking == 'marginal':
            out['direct'] = out['wt']
            out['epi'] = out['wt'] - wt_add
        elif 'comb' in out:
            out['direct'] = out['comb']
            out['epi'] = out['comb'] - wt_add
        else:
            out['direct'] = out['wt']
    elif 'wt' in out:
        out['direct'] = out['comb'] if ('comb' in out and masking != 'marginal') else out['wt']
    return out


def load_esm_msr_ref_on_spine(ds: str, sp: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load 3-seed mean ESM-MSR (FINAL_p0, sigma=1) reference predictions aligned to ``sp``."""
    fr = load_frame(ds, heldout=False)
    ids = sp['id'].to_numpy(dtype=object)
    fids = fr.spine['id'].to_numpy(dtype=object)
    out: dict[str, np.ndarray] = {}
    for k_src, k_dst in (('msrp0:wt', 'wt'), ('msrp0:comb', 'comb'), ('msrp0:wt+', 'wt+'), ('msrp0:epi', 'epi')):
        if k_src in fr.preds:
            with np.errstate(invalid='ignore'):
                raw_arr = np.atleast_2d(fr.preds[k_src])
                fin_any = np.isfinite(raw_arr).any(axis=0)
                arr = np.full(raw_arr.shape[1], np.nan, dtype=float)
                if fin_any.any():
                    arr[fin_any] = np.nanmean(raw_arr[:, fin_any], axis=0)
            out[k_dst] = align_by_id(ids, fids, arr)
    if 'comb' in out:
        out['direct'] = out['comb']
    elif 'wt' in out:
        out['direct'] = out['wt']
    return out


# ----------------------------------------------------------------------------------------------
# 1. Benchmark spines & MegaScale calibration donors
# ----------------------------------------------------------------------------------------------
def load_all_spines() -> dict[str, pd.DataFrame]:
    spines: dict[str, pd.DataFrame] = {}
    dom_excl = excluded('domainome')
    for ds in EXT12 + DMS3 + ['domainome'] + TSU_CAPPED + TSU_MEGA:
        sp = build_spine(ds)
        if ds == 'domainome':
            sp['heldout'] = ~sp['group'].astype(str).isin(dom_excl)
        spines[ds] = sp
    return spines


def compute_megascale_ols_donors(spines: dict[str, pd.DataFrame]) -> dict[str, tuple[float, float]]:
    """Fit OLS kcal/mol calibration (a, b) on MegaScale capped val singles for each variant."""
    sp = spines['tsuboyama_capped_val']
    m = sp['use'].to_numpy() & (sp['n_mut'].to_numpy() == 1) & np.isfinite(sp['y'].to_numpy())
    y = sp['y'].to_numpy(float)[m]
    donors: dict[str, tuple[float, float]] = {}
    for v in VARIANTS:
        vid = v['id']
        preds = load_variant_preds_on_spine(vid, 'tsuboyama_capped_val', sp)
        if 'wt' in preds:
            p = preds['wt'][m]
            ok = np.isfinite(p)
            if ok.sum() >= 10:
                donors[vid] = fit_scale_bias(p[ok], y[ok])
    return donors


# ----------------------------------------------------------------------------------------------
# 2. MegaScale detailed evaluation (S2)
# ----------------------------------------------------------------------------------------------
def evaluate_megascale(spines: dict[str, pd.DataFrame], ols_donors: dict[str, tuple[float, float]]) -> pd.DataFrame:
    h_tobit = tobit_link(**TOBIT)
    rows: list[dict[str, Any]] = []
    splits = [
        ('capped_val', 'tsuboyama_capped_val'),
        ('capped_test', 'tsuboyama_capped_test'),
        ('mega_val', 'tsuboyama_mega_val'),
        ('mega_test', 'tsuboyama_mega_test'),
    ]
    for split_tag, ds in splits:
        sp = spines[ds]
        use = sp['use'].to_numpy()
        y = sp['y'].to_numpy(float)
        nm = sp['n_mut'].to_numpy()
        grp = sp['group'].to_numpy(object)
        dg_wt = sp['dG_wt'].to_numpy(float) if 'dG_wt' in sp else None
        dddg = sp['dddG_ML'].to_numpy(float) if 'dddG_ML' in sp else np.full(len(sp), np.nan)

        m_s = use & (nm == 1)
        m_s_stab = m_s & (y > 0)
        m_s_destab = m_s & (y < 0)
        m_d = use & (nm == 2)
        m_e = use & (nm == 2) & np.isfinite(dddg)
        m_e_pos = m_e & (dddg > 0)
        m_e_neg = m_e & (dddg < 0)

        all_entries = [(v['id'], v['short'], False) for v in VARIANTS] + [('esm_msr_ref', 'Ref: ESM-MSR (σ=1.0, 3-seed, Tobit)', True)]
        for vid, vlabel, is_ref in all_entries:
            preds = load_esm_msr_ref_on_spine(ds, sp) if is_ref else load_variant_preds_on_spine(vid, ds, sp)
            if not preds or 'wt' not in preds:
                continue
            p_wt = preds['wt']
            p_wt_add = preds.get('wt+', p_wt)
            p_dir = preds.get('direct', p_wt)
            p_mt = preds.get('mt', np.full_like(p_wt, np.nan))
            p_epi = preds.get('epi', np.full_like(p_wt, np.nan))

            # For ESM-MSR reference, apply mandatory Tobit link when dG_wt is available
            if is_ref and dg_wt is not None:
                p_wt_eval = h_tobit(dg_wt + p_wt) - dg_wt
                p_wt_add_eval = h_tobit(dg_wt + p_wt_add) - dg_wt
                p_dir_eval = h_tobit(dg_wt + p_dir) - dg_wt
                # Epistasis is evaluated on latent comb - wt+ (standard in p06)
            else:
                p_wt_eval, p_wt_add_eval, p_dir_eval = p_wt, p_wt_add, p_dir

            # Metrics: per-protein mean Spearman & pooled Spearman
            s_rho_pp, _, s_nlib, s_nvar = per_group_spearman(p_wt_eval, y, grp, m_s)
            s_rho_pool = safe_spearman(p_wt_eval[m_s], y[m_s])
            s_r_pool = safe_pearson(p_wt_eval[m_s], y[m_s])
            s_stab_pp, _, _, _ = per_group_spearman(p_wt_eval, y, grp, m_s_stab)
            s_destab_pp, _, _, _ = per_group_spearman(p_wt_eval, y, grp, m_s_destab)

            d_add_pp, _, d_nlib, d_nvar = per_group_spearman(p_wt_add_eval, y, grp, m_d)
            d_add_pool = safe_spearman(p_wt_add_eval[m_d], y[m_d])
            d_dir_pp, _, _, _ = per_group_spearman(p_dir_eval, y, grp, m_d)
            d_dir_pool = safe_spearman(p_dir_eval[m_d], y[m_d])
            d_mt_pp, _, _, _ = per_group_spearman(p_mt, y, grp, m_d) if np.isfinite(p_mt[m_d]).any() else (np.nan, np.nan, 0, 0)

            e_pp, _, e_nlib, e_nvar = per_group_spearman(p_epi, dddg, grp, m_e)
            e_pool = safe_spearman(p_epi[m_e], dddg[m_e])
            e_pos_pp, _, _, _ = per_group_spearman(p_epi, dddg, grp, m_e_pos)
            e_neg_pp, _, _, _ = per_group_spearman(p_epi, dddg, grp, m_e_neg)

            # Raw & OLS-calibrated RMSE/MAE on singles and doubles
            rmse_s_raw = calc_rmse(p_wt_eval[m_s], y[m_s])
            mae_s_raw = calc_mae(p_wt_eval[m_s], y[m_s])
            rmse_d_raw = calc_rmse(p_dir_eval[m_d], y[m_d])
            if not is_ref and vid in ols_donors:
                ab = ols_donors[vid]
                p_wt_ols = apply_calib(p_wt, ab)
                p_dir_ols = apply_calib(p_dir, ab)
                rmse_s_ols = calc_rmse(p_wt_ols[m_s], y[m_s])
                rmse_d_ols = calc_rmse(p_dir_ols[m_d], y[m_d])
                if dg_wt is not None:
                    p_wt_tobit = h_tobit(dg_wt + p_wt_ols) - dg_wt
                    rmse_s_ols_tobit = calc_rmse(p_wt_tobit[m_s], y[m_s])
                else:
                    rmse_s_ols_tobit = np.nan
            else:
                rmse_s_ols = np.nan
                rmse_d_ols = np.nan
                rmse_s_ols_tobit = np.nan

            rows.append(dict(
                split=split_tag,
                dataset=ds,
                variant_id=vid,
                variant=vlabel,
                singles_rho_pp=s_rho_pp,
                singles_rho_pool=s_rho_pool,
                singles_r_pool=s_r_pool,
                singles_stab_rho_pp=s_stab_pp,
                singles_destab_rho_pp=s_destab_pp,
                doubles_add_rho_pp=d_add_pp,
                doubles_dir_rho_pp=d_dir_pp,
                doubles_delta_dir_minus_add=d_dir_pp - d_add_pp if np.isfinite(d_dir_pp) and np.isfinite(d_add_pp) else np.nan,
                doubles_add_rho_pool=d_add_pool,
                doubles_dir_rho_pool=d_dir_pool,
                doubles_mt_rho_pp=d_mt_pp,
                epi_rho_pp=e_pp,
                epi_rho_pool=e_pool,
                epi_pos_rho_pp=e_pos_pp,
                epi_neg_rho_pp=e_neg_pp,
                rmse_singles_raw=rmse_s_raw,
                mae_singles_raw=mae_s_raw,
                rmse_singles_ols=rmse_s_ols,
                rmse_singles_ols_tobit=rmse_s_ols_tobit,
                rmse_doubles_raw=rmse_d_raw,
                rmse_doubles_ols=rmse_d_ols,
                n_singles=s_nvar,
                n_singles_libs=s_nlib,
                n_doubles=d_nvar,
                n_doubles_libs=d_nlib,
                n_epi=e_nvar,
            ))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 3. External Thermostability 12 + Ssym Antisymmetry (S3)
# ----------------------------------------------------------------------------------------------
def evaluate_external12(spines: dict[str, pd.DataFrame], ols_donors: dict[str, tuple[float, float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary_wide_rho_df, long_metrics_df) across EXT12."""
    # Prepare Ssym direct/reverse pairing indices
    ssym_raw = pd.read_csv(TASKS / 'ssym.csv.gz')
    d_df = ssym_raw[ssym_raw['index'] < 342].set_index('index').sort_index()
    r_df = ssym_raw[ssym_raw['index'] >= 342].assign(pair_idx=lambda x: x['index'] - 342).set_index('pair_idx').sort_index()
    sp_ssym = spines['ssym']
    id2i = {int(rid): i for i, rid in enumerate(sp_ssym['row_id'].to_numpy())}
    ssym_i_dir = np.array([id2i[int(rid)] for rid in d_df['row_id']], dtype=int)
    ssym_i_rev = np.array([id2i[int(rid)] for rid in r_df['row_id']], dtype=int)

    long_rows: list[dict[str, Any]] = []
    wide_rows: list[dict[str, Any]] = []

    all_entries = [(v['id'], v['short'], False) for v in VARIANTS] + [('esm_msr_ref', 'Ref: ESM-MSR (σ=1.0, 3-seed)', True)]
    ext10_singles = [d for d in EXT12 if d not in ('ptmul', 'ptmuld')]

    for vid, vlabel, is_ref in all_entries:
        wrow: dict[str, Any] = dict(variant_id=vid, variant=vlabel)
        rho_ext12, rho_s10, rmse_raw_list, rmse_ols_list = [], [], [], []
        n_avail = 0
        for ds in EXT12:
            sp = spines[ds]
            use = sp['use'].to_numpy()
            y = sp['y'].to_numpy(float)
            is_multi = ds in ('ptmul', 'ptmuld')
            preds = load_esm_msr_ref_on_spine(ds, sp) if is_ref else load_variant_preds_on_spine(vid, ds, sp)
            if not preds or 'wt' not in preds:
                wrow[LABEL[ds]] = np.nan
                continue
            n_avail += 1
            # Convention per AGENTS.md: WT-view on single-mutant sets, Dual-view / direct on multi-mutant sets
            p_primary = preds['direct'] if is_multi else preds['wt']
            p_wt = preds['wt']
            p_comb = preds.get('comb', np.full_like(p_wt, np.nan))

            rho = safe_spearman(p_primary[use], y[use])
            rho_wt = safe_spearman(p_wt[use], y[use])
            rho_comb = safe_spearman(p_comb[use], y[use]) if np.isfinite(p_comb[use]).any() else np.nan
            r_pear = safe_pearson(p_primary[use], y[use])
            rmse_raw = calc_rmse(p_primary[use], y[use])
            mae_raw = calc_mae(p_primary[use], y[use])
            if not is_ref and vid in ols_donors:
                p_ols = apply_calib(p_primary, ols_donors[vid])
                rmse_ols = calc_rmse(p_ols[use], y[use])
                mae_ols = calc_mae(p_ols[use], y[use])
            else:
                rmse_ols = np.nan
                mae_ols = np.nan

            wrow[LABEL[ds]] = rho
            if np.isfinite(rho):
                rho_ext12.append(rho)
                if ds in ext10_singles:
                    rho_s10.append(rho)
            if np.isfinite(rmse_raw):
                rmse_raw_list.append(rmse_raw)
            if np.isfinite(rmse_ols):
                rmse_ols_list.append(rmse_ols)

            extra = {}
            if ds == 'ssym':
                pd_wt = p_wt[ssym_i_dir]
                pr_wt = p_wt[ssym_i_rev]
                extra['ssym_antisym_r_wt'] = safe_pearson(pd_wt, pr_wt)
                extra['ssym_bias_wt'] = float(np.nanmean(pd_wt + pr_wt))
                if np.isfinite(p_comb[ssym_i_dir]).all() and np.isfinite(p_comb[ssym_i_rev]).all():
                    pd_c = p_comb[ssym_i_dir]
                    pr_c = p_comb[ssym_i_rev]
                    extra['ssym_antisym_r_dual'] = safe_pearson(pd_c, pr_c)
                    extra['ssym_bias_dual'] = float(np.nanmean(pd_c + pr_c))
                    wrow['Ssym r_dir,rev (WT)'] = extra['ssym_antisym_r_wt']
                    wrow['Ssym bias (WT)'] = extra['ssym_bias_wt']
                    wrow['Ssym r_dir,rev (Dual)'] = extra['ssym_antisym_r_dual']
                    wrow['Ssym bias (Dual)'] = extra['ssym_bias_dual']
                else:
                    wrow['Ssym r_dir,rev (WT)'] = extra['ssym_antisym_r_wt']
                    wrow['Ssym bias (WT)'] = extra['ssym_bias_wt']
                    wrow['Ssym r_dir,rev (Dual)'] = np.nan
                    wrow['Ssym bias (Dual)'] = np.nan

            long_rows.append(dict(
                dataset=ds,
                label=LABEL[ds],
                variant_id=vid,
                variant=vlabel,
                head_used=('direct/dual' if is_multi else 'wt'),
                rho=rho,
                rho_wt=rho_wt,
                rho_dual=rho_comb,
                pearson_r=r_pear,
                rmse_raw=rmse_raw,
                mae_raw=mae_raw,
                rmse_ols=rmse_ols,
                mae_ols=mae_ols,
                n=int((use & np.isfinite(p_primary)).sum()),
                **extra,
            ))

        if n_avail == 0:
            continue
        wrow['Mean Singles10'] = float(np.mean(rho_s10)) if len(rho_s10) == len(ext10_singles) else np.nan
        wrow['Mean EXT12'] = float(np.mean(rho_ext12)) if len(rho_ext12) == len(EXT12) else np.nan
        wrow['Mean RMSE (raw)'] = float(np.mean(rmse_raw_list)) if len(rmse_raw_list) == len(EXT12) else np.nan
        wrow['Mean RMSE (OLS)'] = float(np.mean(rmse_ols_list)) if len(rmse_ols_list) == len(EXT12) else np.nan
        wide_rows.append(wrow)

    wide_cols = (
        ['variant_id', 'variant']
        + [LABEL[d] for d in EXT12]
        + ['Mean Singles10', 'Mean EXT12', 'Mean RMSE (raw)', 'Mean RMSE (OLS)',
           'Ssym r_dir,rev (WT)', 'Ssym bias (WT)', 'Ssym r_dir,rev (Dual)', 'Ssym bias (Dual)']
    )
    wide_df = pd.DataFrame(wide_rows)
    for c in wide_cols:
        if c not in wide_df.columns:
            wide_df[c] = np.nan
    return wide_df[wide_cols], pd.DataFrame(long_rows)


# ----------------------------------------------------------------------------------------------
# 4. DMS3 + Domainome (S4)
# ----------------------------------------------------------------------------------------------
def evaluate_dms3_domainome(spines: dict[str, pd.DataFrame], ols_donors: dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    all_entries = [(v['id'], v['short'], False) for v in VARIANTS] + [('esm_msr_ref', 'Ref: ESM-MSR (σ=1.0, 3-seed)', True)]

    for vid, vlabel, is_ref in all_entries:
        row: dict[str, Any] = dict(variant_id=vid, variant=vlabel)
        has_any = False

        dms_vals = []
        for ds in DMS3:
            sp = spines[ds]
            use = sp['use'].to_numpy()
            y = sp['y'].to_numpy(float)
            nm = sp['n_mut'].to_numpy()
            preds = load_esm_msr_ref_on_spine(ds, sp) if is_ref else load_variant_preds_on_spine(vid, ds, sp)
            short_ds = LABEL[ds]
            if not preds or 'wt' not in preds:
                row[f'{short_ds} (all)'] = np.nan
                row[f'{short_ds} (singles)'] = np.nan
                row[f'{short_ds} (doubles)'] = np.nan
                continue
            has_any = True
            p_wt = preds['wt']
            p_dir = preds.get('direct', p_wt)
            # For DMS3 (all have doubles), AGENTS.md uses multi/direct view for overall & doubles, WT for singles
            r_all = safe_spearman(p_dir[use], y[use])
            r_s = safe_spearman(p_wt[use & (nm == 1)], y[use & (nm == 1)])
            r_d = safe_spearman(p_dir[use & (nm >= 2)], y[use & (nm >= 2)])
            row[f'{short_ds} (all)'] = r_all
            row[f'{short_ds} (singles)'] = r_s
            row[f'{short_ds} (doubles)'] = r_d
            if np.isfinite(r_all):
                dms_vals.append(r_all)
        row['DMS3 mean (all)'] = float(np.mean(dms_vals)) if len(dms_vals) == len(DMS3) else np.nan

        # Domainome (held-out 4-part rule + all domains)
        sp_dom = spines['domainome']
        use_all = sp_dom['use'].to_numpy()
        use_ho = use_all & sp_dom['heldout'].to_numpy()
        y_dom = sp_dom['y'].to_numpy(float)
        grp_dom = sp_dom['group'].to_numpy(object)
        preds_dom = load_esm_msr_ref_on_spine('domainome', sp_dom) if is_ref else load_variant_preds_on_spine(vid, 'domainome', sp_dom)
        if preds_dom and 'wt' in preds_dom:
            has_any = True
            p_dom = preds_dom['wt']
            ho_pp, ho_med, ho_ng, ho_nv = per_group_spearman(p_dom, y_dom, grp_dom, use_ho)
            ho_pool = safe_spearman(p_dom[use_ho], y_dom[use_ho])
            all_pp, _, all_ng, _ = per_group_spearman(p_dom, y_dom, grp_dom, use_all)
            all_pool = safe_spearman(p_dom[use_all], y_dom[use_all])
            rmse_raw = calc_rmse(p_dom[use_ho], y_dom[use_ho])
            rmse_ols = calc_rmse(apply_calib(p_dom, ols_donors[vid])[use_ho], y_dom[use_ho]) if (not is_ref and vid in ols_donors) else np.nan
            row['Domainome heldout (pp mean)'] = ho_pp
            row['Domainome heldout (pp med)'] = ho_med
            row['Domainome heldout (pooled)'] = ho_pool
            row['Domainome heldout (n_dom)'] = ho_ng
            row['Domainome all (pp mean)'] = all_pp
            row['Domainome all (pooled)'] = all_pool
            row['Domainome RMSE raw'] = rmse_raw
            row['Domainome RMSE OLS'] = rmse_ols
        else:
            for c in (
                'Domainome heldout (pp mean)', 'Domainome heldout (pp med)', 'Domainome heldout (pooled)',
                'Domainome heldout (n_dom)', 'Domainome all (pp mean)', 'Domainome all (pooled)',
                'Domainome RMSE raw', 'Domainome RMSE OLS',
            ):
                row[c] = np.nan

        if has_any:
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 5. MGnify & Rocklin de novo (S5)
# ----------------------------------------------------------------------------------------------
def evaluate_mgnify_rocklin(ols_donors: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Evaluate all available ESM3-small-open MGnify + Rocklin predictions + ESM-MSR reference."""
    mgn_excl = excluded('mgnify')
    rck_excl = excluded('rocklin_denovo')
    h_tobit = tobit_link(**TOBIT)

    # Load canonical metadata/labels once (fallback to primary repo/data when run from a git worktree)
    mgn_table = MGNIFY_TABLE
    if not mgn_table.exists():
        alt = MSR_ROOT / 'repo' / 'data' / 'mgnify' / 'mgnify_mapped.csv'
        if alt.exists():
            mgn_table = alt
    meta = pd.read_csv(
        mgn_table,
        usecols=['uid', 'source', 'code_wt', 'n_mut', 'dG_wt', 'dG_ML', 'ddG_ML', 'cens'],
        low_memory=False,
    )
    meta['uid'] = meta['uid'].astype(str)
    meta['code_wt'] = meta['code_wt'].astype(str)
    meta['cens'] = legacy_cens(meta['cens'])
    meta = meta.set_index('uid')

    mgnify_sources = [
        ('true_zs_unmasked', VARIANT_BY_ID['true_zs_unmasked']['short'], TRUE_ZS_CAT / 'unmasked' / 'mgnify' / 'predictions.csv.gz'),
        ('true_zs_independent', VARIANT_BY_ID['true_zs_independent']['short'], TRUE_ZS_CAT / 'independent' / 'mgnify' / 'predictions.csv.gz'),
        ('true_zs_marginal', VARIANT_BY_ID['true_zs_marginal']['short'], TRUE_ZS_CAT / 'marginal' / 'mgnify' / 'predictions.csv.gz'),
        ('cal_p1_unmasked', VARIANT_BY_ID['cal_p1_unmasked']['short'], CAL_P1_CAT / 'unmasked' / 'mgnify' / 'predictions.csv.gz'),
        ('cal_p1_independent', VARIANT_BY_ID['cal_p1_independent']['short'], CAL_P1_CAT / 'independent' / 'mgnify' / 'predictions.csv.gz'),
        ('cal_p1_marginal', VARIANT_BY_ID['cal_p1_marginal']['short'], CAL_P1_CAT / 'marginal' / 'mgnify' / 'predictions.csv.gz'),
        ('cal_p0_unmasked', VARIANT_BY_ID['cal_p0_unmasked']['short'], CAL_P0_MGNIFY),
    ]

    rows: list[dict[str, Any]] = []

    def _score_df(vid: str, vlabel: str, pred_series: pd.Series, apply_tobit_ref: bool = False):
        aligned = pred_series.reindex(meta.index).to_numpy(dtype=float)
        y = meta['ddG_ML'].to_numpy(dtype=float)
        dg_wt = meta['dG_wt'].to_numpy(dtype=float)
        dg_ml = meta['dG_ML'].to_numpy(dtype=float)
        nm = meta['n_mut'].to_numpy()
        code = meta['code_wt'].to_numpy(object)
        src = meta['source'].to_numpy(object)
        valid = np.isfinite(y) & (meta['cens'].to_numpy() == 0) & np.isfinite(aligned)

        if apply_tobit_ref:
            pred_eval = h_tobit(dg_wt + aligned) - dg_wt
        else:
            pred_eval = aligned

        code_s = pd.Series(code)
        for bench_name, src_key, excl_set in (
            ('MGnify', 'mgnify', mgn_excl),
            ('Rocklin_denovo', 'rocklin_denovo', rck_excl),
        ):
            m_src = valid & (src == src_key)
            is_excl = code_s.isin(excl_set).to_numpy()
            for filter_tag, m_flt in (
                ('heldout', m_src & ~is_excl),
                ('all', m_src),
            ):
                if not m_flt.any():
                    continue
                ov_pp, ov_med, n_scaf, n_var = per_group_spearman(pred_eval, y, code, m_flt)
                ov_pool = safe_spearman(pred_eval[m_flt], y[m_flt])
                s1_pp, _, _, _ = per_group_spearman(pred_eval, y, code, m_flt & (nm == 1))
                s2_pp, _, _, _ = per_group_spearman(pred_eval, y, code, m_flt & (nm == 2))
                s3_pp, _, _, _ = per_group_spearman(pred_eval, y, code, m_flt & (nm == 3))
                stab_pp, _, _, _ = per_group_spearman(pred_eval, y, code, m_flt & (y > 0))
                dest_pp, _, _, _ = per_group_spearman(pred_eval, y, code, m_flt & (y < 0))
                dgpos_pp, _, _, _ = per_group_spearman(pred_eval, y, code, m_flt & (dg_ml > 0))
                rmse_raw = calc_rmse(pred_eval[m_flt], y[m_flt])
                if not apply_tobit_ref and vid in ols_donors:
                    p_ols = apply_calib(aligned, ols_donors[vid])
                    p_tobit = h_tobit(dg_wt + p_ols) - dg_wt
                    rmse_ols_tobit = calc_rmse(p_tobit[m_flt], y[m_flt])
                else:
                    rmse_ols_tobit = np.nan

                rows.append(dict(
                    benchmark=bench_name,
                    filter=filter_tag,
                    variant_id=vid,
                    variant=vlabel,
                    overall_rho_pp=ov_pp,
                    overall_rho_med=ov_med,
                    overall_rho_pool=ov_pool,
                    singles_rho_pp=s1_pp,
                    doubles_rho_pp=s2_pp,
                    triples_rho_pp=s3_pp,
                    stab_rho_pp=stab_pp,
                    destab_rho_pp=dest_pp,
                    dG_pos_rho_pp=dgpos_pp,
                    rmse_raw=rmse_raw,
                    rmse_ols_tobit=rmse_ols_tobit,
                    n_scaffolds=n_scaf,
                    n_variants=n_var,
                ))

    for vid, vlabel, path in mgnify_sources:
        if not path.exists():
            continue
        d = pd.read_csv(path, usecols=['uid', 'wt_lora_pred'], low_memory=False)
        d['uid'] = d['uid'].astype(str)
        d = d.drop_duplicates(subset=['uid'], keep='first')
        ser = pd.Series(d['wt_lora_pred'].to_numpy(float), index=d['uid'].to_numpy(object))
        _score_df(vid, vlabel, ser, apply_tobit_ref=False)

    # Reference ESM-MSR (FINAL_p0, sigma=1, 3-seed mean, Tobit-linked; combined head on all rows)
    try:
        for run_tag, bench_filter in (('all', 'mgnify'), ('rdenovo', 'rocklin_denovo')):
            fr = load_mgnify(family='FINAL_p0', run=run_tag, heldout=False, sigma=1.0)
            p_comb = np.nanmean(np.atleast_2d(fr.preds['comb~']), axis=0)
            sp = fr.spine
            excl_set = mgn_excl if run_tag == 'all' else rck_excl
            bench_name = 'MGnify' if run_tag == 'all' else 'Rocklin_denovo'
            y = sp['y'].to_numpy(float)
            dg_ml = sp['dG_ML'].to_numpy(float)
            nm = sp['n_mut'].to_numpy()
            code = sp['code_wt'].astype(str).to_numpy(object)
            valid = sp['use'].to_numpy() & np.isfinite(p_comb)
            is_excl_ref = pd.Series(code).isin(excl_set).to_numpy()
            for filter_tag, m_flt in (
                ('heldout', valid & ~is_excl_ref),
                ('all', valid),
            ):
                ov_pp, ov_med, n_scaf, n_var = per_group_spearman(p_comb, y, code, m_flt)
                ov_pool = safe_spearman(p_comb[m_flt], y[m_flt])
                s1_pp, _, _, _ = per_group_spearman(p_comb, y, code, m_flt & (nm == 1))
                s2_pp, _, _, _ = per_group_spearman(p_comb, y, code, m_flt & (nm == 2))
                s3_pp, _, _, _ = per_group_spearman(p_comb, y, code, m_flt & (nm == 3))
                stab_pp, _, _, _ = per_group_spearman(p_comb, y, code, m_flt & (y > 0))
                dest_pp, _, _, _ = per_group_spearman(p_comb, y, code, m_flt & (y < 0))
                dgpos_pp, _, _, _ = per_group_spearman(p_comb, y, code, m_flt & (dg_ml > 0))
                rows.append(dict(
                    benchmark=bench_name,
                    filter=filter_tag,
                    variant_id='esm_msr_ref',
                    variant='Ref: ESM-MSR (σ=1.0, 3-seed, Tobit)',
                    overall_rho_pp=ov_pp,
                    overall_rho_med=ov_med,
                    overall_rho_pool=ov_pool,
                    singles_rho_pp=s1_pp,
                    doubles_rho_pp=s2_pp,
                    triples_rho_pp=s3_pp,
                    stab_rho_pp=stab_pp,
                    destab_rho_pp=dest_pp,
                    dG_pos_rho_pp=dgpos_pp,
                    rmse_raw=calc_rmse(p_comb[m_flt], y[m_flt]),
                    rmse_ols_tobit=np.nan,
                    n_scaffolds=n_scaf,
                    n_variants=n_var,
                ))
    except Exception as exc:
        print(f'[warn] Could not load ESM-MSR reference for MGnify/Rocklin: {exc}', file=sys.stderr)

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 6. ProteinGym detailed evaluation (S6 + S8)
# ----------------------------------------------------------------------------------------------
def _score_pgym_dir(directory: Path, col: str, assays: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not directory.is_dir():
        return out
    for dms in assays:
        p = directory / f'{dms}.csv'
        if not p.exists():
            continue
        hdr = set(pd.read_csv(p, nrows=0).columns)
        if 'DMS_score' not in hdr:
            continue
        if col == 'combined_pred' and 'combined_pred' not in hdr and {'wt_lora_pred', 'mt_lora_pred'}.issubset(hdr):
            df = pd.read_csv(p, usecols=['wt_lora_pred', 'mt_lora_pred', 'DMS_score'])
            pred = 0.5 * (df['wt_lora_pred'].to_numpy(float) + df['mt_lora_pred'].to_numpy(float))
            out[dms] = safe_spearman(pred, df['DMS_score'].to_numpy(float))
        elif col in hdr:
            df = pd.read_csv(p, usecols=[col, 'DMS_score'])
            out[dms] = safe_spearman(df[col].to_numpy(float), df['DMS_score'].to_numpy(float))
    return out


def evaluate_proteingym() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (summary_df, multi_summary_df, per_assay_wide_df)."""
    ref_all = pgym_reference(heldout=False, drop_large=False)
    all_assays = list(ref_all.index)
    ho176 = list(ref_all.index[~ref_all['homologous']])
    ho173 = list(ref_all.index[~ref_all['homologous'] & ~ref_all['dropped_large']])

    # Identify exact 69 multi-mutant assays
    multi69 = [dms for dms in all_assays if assay_has_multi(dms)[0]]
    multi_ho = [dms for dms in multi69 if dms in set(ho176)]

    # Published ProteinGym ESM3 reference
    pub = pd.read_csv(PGYM / 'pgym_public_per_dms.csv').set_index('DMS_id')
    pub_esm3 = {dms: float(pub.loc[dms, 'ESM3 rho_full']) for dms in all_assays if dms in pub.index and pd.notna(pub.loc[dms, 'ESM3 rho_full'])}

    # ESM-MSR (FINAL_p0, sigma=1, 3-seed mean) from pgym_all_models_per_dms.csv if available
    all_m = pd.read_csv(PGYM / 'pgym_all_models_per_dms.csv').set_index('DMS_id')
    esm_msr_ref_pg = {}
    if 'ESM-MSR full' in all_m.columns:
        for dms in all_assays:
            if dms in all_m.index and pd.notna(all_m.loc[dms, 'ESM-MSR full']):
                esm_msr_ref_pg[dms] = float(all_m.loc[dms, 'ESM-MSR full'])

    # Score every ESM3-small-open ProteinGym configuration (using complete esm3_zeroshot_catalog)
    pg_configs = [
        # (config_id, display_label, wt_dir, multi_dir, multi_col)
        ('true_zs_unmasked_wt', 'True ZS (pLDDT=1, unmasked, WT-view)',
         TRUE_ZS_CAT / 'unmasked' / 'proteingym_wt', None, None),
        ('true_zs_unmasked_dual', 'True ZS (pLDDT=1, unmasked, Dual-view on multi)',
         TRUE_ZS_CAT / 'unmasked' / 'proteingym_wt', TRUE_ZS_CAT / 'unmasked' / 'proteingym_multi', 'combined_pred'),
        ('true_zs_independent_wt', 'True ZS (pLDDT=1, independent, WT-view)',
         TRUE_ZS_CAT / 'independent' / 'proteingym_wt', None, None),
        ('true_zs_independent_dual', 'True ZS (pLDDT=1, independent, Dual-view on multi)',
         TRUE_ZS_CAT / 'independent' / 'proteingym_wt', TRUE_ZS_CAT / 'independent' / 'proteingym_full_multi', 'combined_pred'),
        ('true_zs_marginal_multi', 'True ZS (pLDDT=1, marginal, direct)',
         TRUE_ZS_CAT / 'marginal' / 'proteingym', TRUE_ZS_CAT / 'marginal' / 'proteingym_multi', 'wt_lora_pred'),
        ('cal_p1_unmasked_wt', 'Cal. σ=0 (pLDDT=1, unmasked, WT-view)',
         CAL_P1_CAT / 'unmasked' / 'proteingym_wt', None, None),
        ('cal_p1_unmasked_dual', 'Cal. σ=0 (pLDDT=1, unmasked, Dual-view on multi)',
         CAL_P1_CAT / 'unmasked' / 'proteingym_wt', CAL_P1_CAT / 'unmasked' / 'proteingym_multi', 'combined_pred'),
        ('cal_p1_independent_wt', 'Cal. σ=0 (pLDDT=1, independent, WT-view)',
         CAL_P1_CAT / 'independent' / 'proteingym_wt', None, None),
        ('cal_p1_independent_dual', 'Cal. σ=0 (pLDDT=1, independent, Dual-view on multi)',
         CAL_P1_CAT / 'independent' / 'proteingym_wt', CAL_P1_CAT / 'independent' / 'proteingym_full_multi', 'combined_pred'),
        ('cal_p1_marginal_multi', 'Cal. σ=0 (pLDDT=1, marginal, direct)',
         CAL_P1_CAT / 'marginal' / 'proteingym', CAL_P1_CAT / 'marginal' / 'proteingym_multi', 'wt_lora_pred'),
        ('cal_p0_unmasked_wt', 'ESM-MSR σ=0 (pLDDT=0, cal., unmasked, WT-view)',
         CAL_P0_PGYM_WT, None, None),
        ('cal_p0_unmasked_dual', 'ESM-MSR σ=0 (pLDDT=0, cal., unmasked, Dual-view on multi)',
         CAL_P0_PGYM_COMB, CAL_P0_PGYM_COMB, 'combined_pred'),
    ]

    per_assay_scores: dict[str, dict[str, float]] = {}
    multi_only_scores: dict[str, dict[str, float]] = {}

    for cid, _, wt_dir, multi_dir, multi_col in pg_configs:
        wt_map = _score_pgym_dir(wt_dir, 'wt_lora_pred', all_assays)
        if multi_dir is not None and multi_col is not None:
            m_map = _score_pgym_dir(multi_dir, multi_col, multi69)
            multi_only_scores[cid] = m_map
            combined = dict(wt_map)
            combined.update(m_map)
            per_assay_scores[cid] = combined
        else:
            per_assay_scores[cid] = wt_map
            multi_only_scores[cid] = {dms: wt_map[dms] for dms in multi69 if dms in wt_map}

    per_assay_scores['published_pgym_esm3'] = pub_esm3
    multi_only_scores['published_pgym_esm3'] = {dms: pub_esm3[dms] for dms in multi69 if dms in pub_esm3}
    if esm_msr_ref_pg:
        per_assay_scores['esm_msr_ref'] = esm_msr_ref_pg
        multi_only_scores['esm_msr_ref'] = {dms: esm_msr_ref_pg[dms] for dms in multi69 if dms in esm_msr_ref_pg}

    label_map = {cid: lbl for cid, lbl, _, _, _ in pg_configs}
    label_map['published_pgym_esm3'] = 'Ref: Published ProteinGym ESM3'
    label_map['esm_msr_ref'] = 'Ref: ESM-MSR (σ=1.0, full)'

    # Summary table across 3 evaluation scopes: heldout_176, heldout_173, all_217
    sum_rows: list[dict[str, Any]] = []
    for scope_name, assay_list in (('heldout_176', ho176), ('heldout_173', ho173), ('all_217', all_assays)):
        sub_ref = ref_all.loc[assay_list]
        for cid in [x[0] for x in pg_configs] + ['published_pgym_esm3', 'esm_msr_ref']:
            if cid not in per_assay_scores:
                continue
            smap = per_assay_scores[cid]
            vals_all = [smap[d] for d in assay_list if d in smap and np.isfinite(smap[d])]
            cat_means = {}
            for cat in PG_CATEGORIES_ALPHA:
                c_dms = list(sub_ref.index[sub_ref['category'] == cat])
                c_vals = [smap[d] for d in c_dms if d in smap and np.isfinite(smap[d])]
                cat_means[cat] = float(np.mean(c_vals)) if c_vals else np.nan
            pg_avg = float(np.nanmean(list(cat_means.values())))
            dms_mean = float(np.mean(vals_all)) if vals_all else np.nan
            # Agreement with Published ProteinGym ESM3
            common_pub = [d for d in assay_list if d in smap and d in pub_esm3 and np.isfinite(smap[d]) and np.isfinite(pub_esm3[d])]
            r_vs_pub = safe_pearson([smap[d] for d in common_pub], [pub_esm3[d] for d in common_pub]) if len(common_pub) >= 3 else np.nan
            mad_vs_pub = float(np.mean(np.abs(np.array([smap[d] for d in common_pub]) - np.array([pub_esm3[d] for d in common_pub])))) if common_pub else np.nan
            sum_rows.append(dict(
                scope=scope_name,
                config_id=cid,
                variant=label_map[cid],
                n_scored=len(vals_all),
                PG_avg=pg_avg,
                DMS_mean=dms_mean,
                Stability=cat_means['Stability'],
                Expression=cat_means['Expression'],
                Activity=cat_means['Activity'],
                Binding=cat_means['Binding'],
                OrganismalFitness=cat_means['OrganismalFitness'],
                r_vs_pub_ESM3=r_vs_pub,
                MAD_vs_pub_ESM3=mad_vs_pub,
            ))

    # Multi-mutant specific summary (all 69, heldout multi, common 63 intersection for apples-to-apples)
    common63 = sorted(set(multi_only_scores['cal_p1_unmasked_dual'].keys()) & set(multi_only_scores['true_zs_unmasked_dual'].keys()))
    common63_ho = [d for d in common63 if d in set(ho176)]
    multi_rows: list[dict[str, Any]] = []
    for scope_name, assay_list in (
        ('multi_all69', multi69),
        ('multi_heldout', multi_ho),
        ('multi_common63', common63),
        ('multi_common63_heldout', common63_ho),
    ):
        for cid in [x[0] for x in pg_configs] + ['published_pgym_esm3', 'esm_msr_ref']:
            if cid not in multi_only_scores:
                continue
            smap = multi_only_scores[cid]
            vals = [smap[d] for d in assay_list if d in smap and np.isfinite(smap[d])]
            multi_rows.append(dict(
                scope=scope_name,
                config_id=cid,
                variant=label_map[cid],
                n_scored=len(vals),
                n_total=len(assay_list),
                mean_rho=float(np.mean(vals)) if vals else np.nan,
                median_rho=float(np.median(vals)) if vals else np.nan,
            ))

    # Per-assay wide table (all 217)
    pa_df = ref_all[['category', 'uniprot', 'homologous', 'dropped_large']].copy()
    pa_df['has_multi'] = [d in set(multi69) for d in pa_df.index]
    for cid in [x[0] for x in pg_configs] + ['published_pgym_esm3', 'esm_msr_ref']:
        if cid in per_assay_scores:
            pa_df[cid] = [per_assay_scores[cid].get(d, np.nan) for d in pa_df.index]
    pa_df = pa_df.reset_index().rename(columns={'index': 'DMS_id'})

    return pd.DataFrame(sum_rows), pd.DataFrame(multi_rows), pa_df


# ----------------------------------------------------------------------------------------------
# 7. Overview table (S1) & Paired Ablation Deltas (S7) & Variant Inventory (S0)
# ----------------------------------------------------------------------------------------------
def build_overview_table(
    df_mega: pd.DataFrame,
    df_ext_wide: pd.DataFrame,
    df_dms_dom: pd.DataFrame,
    df_mgn: pd.DataFrame,
    df_pg: pd.DataFrame,
    df_pg_multi: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    # Map variant_id -> PGym config_id (WT-view and multi-view)
    pg_wt_map = {
        'true_zs_unmasked': 'true_zs_unmasked_wt',
        'true_zs_independent': 'true_zs_independent_wt',
        'true_zs_marginal': 'true_zs_marginal_multi',
        'cal_p1_unmasked': 'cal_p1_unmasked_wt',
        'cal_p1_independent': 'cal_p1_independent_wt',
        'cal_p1_marginal': 'cal_p1_marginal_multi',
        'cal_p0_unmasked': 'cal_p0_unmasked_wt',
        'esm_msr_ref': 'esm_msr_ref',
    }
    pg_dual_map = {
        'true_zs_unmasked': 'true_zs_unmasked_dual',
        'true_zs_independent': 'true_zs_independent_dual',
        'true_zs_marginal': 'true_zs_marginal_multi',
        'cal_p1_unmasked': 'cal_p1_unmasked_dual',
        'cal_p1_independent': 'cal_p1_independent_dual',
        'cal_p1_marginal': 'cal_p1_marginal_multi',
        'cal_p0_unmasked': 'cal_p0_unmasked_dual',
        'esm_msr_ref': 'esm_msr_ref',
    }

    entries = [(v['id'], v['short']) for v in VARIANTS] + [('esm_msr_ref', 'Ref: ESM-MSR (σ=1.0, 3-seed)')]
    for vid, vlabel in entries:
        r: dict[str, Any] = dict(variant_id=vid, variant=vlabel)

        # MegaScale capped test
        sub = df_mega[(df_mega['split'] == 'capped_test') & (df_mega['variant_id'] == vid)]
        if len(sub):
            s0 = sub.iloc[0]
            r['MegaCap Singles (pp)'] = s0['singles_rho_pp']
            r['MegaCap Doubles add (pp)'] = s0['doubles_add_rho_pp']
            r['MegaCap Doubles dir (pp)'] = s0['doubles_dir_rho_pp']
            r['MegaCap Epi (pp)'] = s0['epi_rho_pp']
            r['MegaCap Singles RMSE raw'] = s0['rmse_singles_raw']
        else:
            for c in ('MegaCap Singles (pp)', 'MegaCap Doubles add (pp)', 'MegaCap Doubles dir (pp)', 'MegaCap Epi (pp)', 'MegaCap Singles RMSE raw'):
                r[c] = np.nan

        # MegaScale mega_splits test
        subm = df_mega[(df_mega['split'] == 'mega_test') & (df_mega['variant_id'] == vid)]
        if len(subm):
            r['MegaSplits Singles (pp)'] = subm.iloc[0]['singles_rho_pp']
            r['MegaSplits Doubles dir (pp)'] = subm.iloc[0]['doubles_dir_rho_pp']
        else:
            r['MegaSplits Singles (pp)'] = np.nan
            r['MegaSplits Doubles dir (pp)'] = np.nan

        # EXT12
        sube = df_ext_wide[df_ext_wide['variant_id'] == vid]
        if len(sube):
            r['EXT10 Singles'] = sube.iloc[0]['Mean Singles10']
            r['EXT12 Mean'] = sube.iloc[0]['Mean EXT12']
            r['PTMUL'] = sube.iloc[0]['PTMUL']
            r['S669'] = sube.iloc[0]['S669']
            r['Ssym'] = sube.iloc[0]['Ssym']
        else:
            for c in ('EXT10 Singles', 'EXT12 Mean', 'PTMUL', 'S669', 'Ssym'):
                r[c] = np.nan

        # DMS3 & Domainome
        subd = df_dms_dom[df_dms_dom['variant_id'] == vid]
        if len(subd):
            r['DMS3 Mean'] = subd.iloc[0]['DMS3 mean (all)']
            r['Domainome HO (pp)'] = subd.iloc[0]['Domainome heldout (pp mean)']
        else:
            r['DMS3 Mean'] = np.nan
            r['Domainome HO (pp)'] = np.nan

        # MGnify & Rocklin heldout
        submg = df_mgn[(df_mgn['benchmark'] == 'MGnify') & (df_mgn['filter'] == 'heldout') & (df_mgn['variant_id'] == vid)]
        r['MGnify HO (pp)'] = submg.iloc[0]['overall_rho_pp'] if len(submg) else np.nan
        subrk = df_mgn[(df_mgn['benchmark'] == 'Rocklin_denovo') & (df_mgn['filter'] == 'heldout') & (df_mgn['variant_id'] == vid)]
        r['Rocklin HO (pp)'] = subrk.iloc[0]['overall_rho_pp'] if len(subrk) else np.nan

        # ProteinGym heldout 176 (WT) & multi common63
        pg_cid = pg_wt_map.get(vid)
        subpg = df_pg[(df_pg['scope'] == 'heldout_176') & (df_pg['config_id'] == pg_cid)] if pg_cid else pd.DataFrame()
        r['PGym176 PG avg (WT)'] = subpg.iloc[0]['PG_avg'] if len(subpg) else np.nan
        r['PGym176 Stab (WT)'] = subpg.iloc[0]['Stability'] if len(subpg) else np.nan
        pg_dcid = pg_dual_map.get(vid)
        subpm = df_pg_multi[(df_pg_multi['scope'] == 'multi_common63') & (df_pg_multi['config_id'] == pg_dcid)] if pg_dcid else pd.DataFrame()
        r['PGym Multi63 (dir)'] = subpm.iloc[0]['mean_rho'] if len(subpm) else np.nan

        rows.append(r)
    return pd.DataFrame(rows)


def build_ablation_deltas(df_ov: pd.DataFrame) -> pd.DataFrame:
    """Compute direct paired deltas along the 3 orthogonal axes: pLDDT, Masking, Calibration."""
    by_id = df_ov.set_index('variant_id')
    metric_cols = [c for c in df_ov.columns if c not in ('variant_id', 'variant')]

    comparisons = [
        # Axis 1: pLDDT=1 vs pLDDT=0 (no_plddt)
        ('Axis 1: pLDDT=1 vs pLDDT=0', 'Cal. pLDDT=1 − pLDDT=0 (unmasked)', 'cal_p1_unmasked', 'cal_p0_unmasked'),
        ('Axis 1: pLDDT=1 vs pLDDT=0', 'Cal. pLDDT=1 − pLDDT=0 (independent)', 'cal_p1_independent', 'cal_p0_independent'),
        ('Axis 1: pLDDT=1 vs pLDDT=0', 'Cal. pLDDT=1 − pLDDT=0 (marginal)', 'cal_p1_marginal', 'cal_p0_marginal'),
        # Axis 2: Calibration (True ZS nocal vs Calibrated sigma=0, both pLDDT=1)
        ('Axis 2: True ZS (nocal) vs Calibrated', 'True ZS − Cal. (pLDDT=1, unmasked)', 'true_zs_unmasked', 'cal_p1_unmasked'),
        ('Axis 2: True ZS (nocal) vs Calibrated', 'True ZS − Cal. (pLDDT=1, independent)', 'true_zs_independent', 'cal_p1_independent'),
        ('Axis 2: True ZS (nocal) vs Calibrated', 'True ZS − Cal. (pLDDT=1, marginal)', 'true_zs_marginal', 'cal_p1_marginal'),
        # Axis 3: Masking strategy comparisons
        ('Axis 3: Masking Strategy', 'Unmasked − Independent (True ZS, pLDDT=1)', 'true_zs_unmasked', 'true_zs_independent'),
        ('Axis 3: Masking Strategy', 'Unmasked − Marginal (True ZS, pLDDT=1)', 'true_zs_unmasked', 'true_zs_marginal'),
        ('Axis 3: Masking Strategy', 'Unmasked − Independent (Cal., pLDDT=1)', 'cal_p1_unmasked', 'cal_p1_independent'),
        ('Axis 3: Masking Strategy', 'Unmasked − Marginal (Cal., pLDDT=1)', 'cal_p1_unmasked', 'cal_p1_marginal'),
        ('Axis 3: Masking Strategy', 'Independent − Marginal (Cal., pLDDT=1)', 'cal_p1_independent', 'cal_p1_marginal'),
        ('Axis 3: Masking Strategy', 'Unmasked − Independent (Cal., pLDDT=0)', 'cal_p0_unmasked', 'cal_p0_independent'),
        ('Axis 3: Masking Strategy', 'Unmasked − Marginal (Cal., pLDDT=0)', 'cal_p0_unmasked', 'cal_p0_marginal'),
    ]

    rows = []
    for axis, desc, a_id, b_id in comparisons:
        if a_id not in by_id.index or b_id not in by_id.index:
            continue
        r: dict[str, Any] = dict(axis=axis, comparison=desc, variant_a=a_id, variant_b=b_id)
        for col in metric_cols:
            va = float(by_id.loc[a_id, col]) if pd.notna(by_id.loc[a_id, col]) else np.nan
            vb = float(by_id.loc[b_id, col]) if pd.notna(by_id.loc[b_id, col]) else np.nan
            r[col] = (va - vb) if (np.isfinite(va) and np.isfinite(vb)) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def build_inventory_table(df_pg: pd.DataFrame, df_pg_multi: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        vid = v['id']
        ext_n = sum(resolve_bench_csv(vid, ds) is not None for ds in EXT12)
        dms_n = sum(resolve_bench_csv(vid, ds) is not None for ds in DMS3)
        dom_n = int(resolve_bench_csv(vid, 'domainome') is not None)
        cap_n = sum(resolve_bench_csv(vid, ds) is not None for ds in TSU_CAPPED)
        meg_n = sum(resolve_bench_csv(vid, ds) is not None for ds in TSU_MEGA)

        pg_wt_cid = {
            'true_zs_unmasked': 'true_zs_unmasked_wt',
            'true_zs_independent': 'true_zs_independent_wt',
            'true_zs_marginal': 'true_zs_marginal_multi',
            'cal_p1_unmasked': 'cal_p1_unmasked_wt',
            'cal_p1_independent': 'cal_p1_independent_wt',
            'cal_p1_marginal': 'cal_p1_marginal_multi',
            'cal_p0_unmasked': 'cal_p0_unmasked_wt',
        }.get(vid)
        pg_m_cid = {
            'true_zs_unmasked': 'true_zs_unmasked_dual',
            'true_zs_independent': 'true_zs_independent_dual',
            'true_zs_marginal': 'true_zs_marginal_multi',
            'cal_p1_unmasked': 'cal_p1_unmasked_dual',
            'cal_p1_independent': 'cal_p1_independent_dual',
            'cal_p1_marginal': 'cal_p1_marginal_multi',
            'cal_p0_unmasked': 'cal_p0_unmasked_dual',
        }.get(vid)
        pg_wt_n = int(df_pg[(df_pg['scope'] == 'all_217') & (df_pg['config_id'] == pg_wt_cid)]['n_scored'].iloc[0]) if pg_wt_cid else 0
        pg_m_n = int(df_pg_multi[(df_pg_multi['scope'] == 'multi_all69') & (df_pg_multi['config_id'] == pg_m_cid)]['n_scored'].iloc[0]) if pg_m_cid else 0

        mgn_ok = vid in ('true_zs_unmasked', 'true_zs_independent', 'true_zs_marginal',
                         'cal_p1_unmasked', 'cal_p1_independent', 'cal_p1_marginal', 'cal_p0_unmasked')
        rows.append(dict(
            variant_id=vid,
            variant=v['short'],
            regime=v['regime'],
            plddt_mode=v['plddt'],
            masking=v['masking'],
            calibrated='Yes' if v['calibrated'] else 'No (raw LLR)',
            EXT12=f'{ext_n}/12',
            DMS3=f'{dms_n}/3',
            Domainome=f'{dom_n}/1',
            MegaScale_capped=f'{cap_n}/2',
            MegaScale_mega=f'{meg_n}/2',
            MGnify_Rocklin='2/2' if mgn_ok else '0/2',
            PGym_WT=f'{pg_wt_n}/217',
            PGym_Multi=f'{pg_m_n}/69',
        ))
    return pd.DataFrame(rows)


def bold_best_per_col(df: pd.DataFrame, higher_is_better: dict[str, bool], exclude_ids: set[str] | None = None) -> pd.DataFrame:
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    excl = exclude_ids or set()
    cand_idx = df.index[~df['variant_id'].isin(excl)] if 'variant_id' in df.columns else df.index
    if 'config_id' in df.columns:
        cand_idx = df.index[~df['config_id'].isin(excl)]
    for col, hib in higher_is_better.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df.loc[cand_idx, col], errors='coerce')
        if vals.notna().any():
            target = vals.max() if hib else vals.min()
            best_i = vals[np.isclose(vals, target, rtol=0, atol=1e-4)].index
            mask.loc[best_i, col] = True
    return mask


def main():
    print(f'[1/7] Loading canonical benchmark spines...', flush=True)
    spines = load_all_spines()
    ols_donors = compute_megascale_ols_donors(spines)
    print(f'      OLS donors fit on MegaScale capped val singles for {len(ols_donors)} variants.', flush=True)

    print(f'[2/7] Evaluating MegaScale (capped & mega_splits, val & test)...', flush=True)
    df_mega = evaluate_megascale(spines, ols_donors)

    print(f'[3/7] Evaluating External Thermostability 12 + Ssym antisymmetry...', flush=True)
    df_ext_wide, df_ext_long = evaluate_external12(spines, ols_donors)

    print(f'[4/7] Evaluating DMS3 & Domainome...', flush=True)
    df_dms_dom = evaluate_dms3_domainome(spines, ols_donors)

    print(f'[5/7] Evaluating MGnify & Rocklin de novo...', flush=True)
    df_mgn = evaluate_mgnify_rocklin(ols_donors)

    print(f'[6/7] Evaluating ProteinGym (217 assays, heldout 176 & 173, multi 69)...', flush=True)
    df_pg, df_pg_multi, df_pg_per_assay = evaluate_proteingym()

    print(f'[7/7] Building master overview, ablation deltas, inventory, and writing tables to {OUT_DIR}...', flush=True)
    df_inv = build_inventory_table(df_pg, df_pg_multi)
    df_ov = build_overview_table(df_mega, df_ext_wide, df_dms_dom, df_mgn, df_pg, df_pg_multi)
    df_deltas = build_ablation_deltas(df_ov)

    # Write S0: Variant Inventory
    write_stat_table(
        df_inv,
        OUT_DIR / 'S0_variant_inventory',
        tex=True,
        caption='Inventory and benchmark coverage of all ESM3-small-open zero-shot configurations.',
        label='tab:esm3_s0_inventory',
    )

    # Write S1: Master Overview across all benchmarks
    ov_hib = {c: ('RMSE' not in c) for c in df_ov.columns if c not in ('variant_id', 'variant')}
    write_stat_table(
        df_ov,
        OUT_DIR / 'S1_overview_all_benchmarks',
        columns={c: c for c in df_ov.columns if c != 'variant_id'},
        bold_mask=bold_best_per_col(df_ov, ov_hib, exclude_ids={'esm_msr_ref'}),
        tex=True,
        caption='Master comparison of ESM3-small-open zero-shot variants across all stability and functional benchmarks.',
        label='tab:esm3_s0_overview',
    )

    # Write S2: MegaScale detailed (full long CSV + compact capped_test & mega_test MD/TeX)
    atomic_to_csv(df_mega, OUT_DIR / 'S2_megascale_all_splits.csv', index=False, float_format='%.4f')
    for split_tag, fname, cap in (
        ('capped_test', 'S2a_megascale_capped_test', 'ESM3-small-open variants on Homology-Restricted MegaScale (capped) test split.'),
        ('mega_test', 'S2b_megascale_mega_splits_test', 'ESM3-small-open variants on MegaScale (mega_splits) test split.'),
    ):
        sub = df_mega[df_mega['split'] == split_tag].reset_index(drop=True)
        cols = {
            'variant': 'Variant',
            'singles_rho_pp': 'Singles ρ (pp)',
            'singles_rho_pool': 'Singles ρ (pool)',
            'singles_stab_rho_pp': 'Stab. ρ (pp)',
            'singles_destab_rho_pp': 'Destab. ρ (pp)',
            'doubles_add_rho_pp': 'Doubles add ρ (pp)',
            'doubles_dir_rho_pp': 'Doubles dir ρ (pp)',
            'doubles_delta_dir_minus_add': 'Δ(dir−add)',
            'epi_rho_pp': 'Epistasis ρ (pp)',
            'epi_rho_pool': 'Epistasis ρ (pool)',
            'rmse_singles_raw': 'RMSE raw',
            'rmse_singles_ols': 'RMSE OLS',
            'rmse_singles_ols_tobit': 'RMSE OLS+Tobit',
        }
        hib = {k: ('rmse' not in k) for k in cols if k != 'variant'}
        write_stat_table(
            sub,
            OUT_DIR / fname,
            columns=cols,
            bold_mask=bold_best_per_col(sub, hib, exclude_ids={'esm_msr_ref'}),
            tex=True,
            caption=cap,
            label=f'tab:{fname}',
        )

    # Write S3: External Thermostability 12
    atomic_to_csv(df_ext_long, OUT_DIR / 'S3_external_thermostability_long.csv', index=False, float_format='%.4f')
    ext_cols = {c: c for c in df_ext_wide.columns if c != 'variant_id'}
    ext_hib = {
        c: (False if ('RMSE' in c or 'r_dir,rev' in c) else True)
        for c in ext_cols if c != 'variant' and 'bias' not in c
    }
    write_stat_table(
        df_ext_wide,
        OUT_DIR / 'S3_external_thermostability_12',
        columns=ext_cols,
        bold_mask=bold_best_per_col(df_ext_wide, ext_hib, exclude_ids={'esm_msr_ref'}),
        tex=True,
        caption='ESM3-small-open variants across all 12 external thermostability datasets and Ssym antisymmetry.',
        label='tab:esm3_s0_ext12',
    )

    # Write S4: DMS3 & Domainome
    dms_cols = {c: c for c in df_dms_dom.columns if c != 'variant_id'}
    dms_hib = {c: ('RMSE' not in c) for c in dms_cols if c != 'variant' and 'n_dom' not in c}
    write_stat_table(
        df_dms_dom,
        OUT_DIR / 'S4_dms3_and_domainome',
        columns=dms_cols,
        bold_mask=bold_best_per_col(df_dms_dom, dms_hib, exclude_ids={'esm_msr_ref'}),
        tex=True,
        caption='ESM3-small-open variants on DMS3 (DLG4, GRB2, MYO) and Domainome (held-out 4-part filter and all domains).',
        label='tab:esm3_s0_dms_dom',
    )

    # Write S5: MGnify & Rocklin de novo (grouped cleanly by benchmark)
    bench_order = {'MGnify': 0, 'Rocklin_denovo': 1}
    var_order = {v['id']: i for i, v in enumerate(VARIANTS)}
    var_order['esm_msr_ref'] = 99
    df_mgn = df_mgn.assign(
        _bo=df_mgn['benchmark'].map(bench_order),
        _vo=df_mgn['variant_id'].map(var_order),
    ).sort_values(['_bo', 'filter', '_vo']).drop(columns=['_bo', '_vo']).reset_index(drop=True)
    atomic_to_csv(df_mgn, OUT_DIR / 'S5_mgnify_rocklin_all.csv', index=False, float_format='%.4f')
    mgn_ho = df_mgn[df_mgn['filter'] == 'heldout'].reset_index(drop=True)
    mgn_cols = {
        'benchmark': 'Benchmark',
        'variant': 'Variant',
        'overall_rho_pp': 'Overall ρ (pp)',
        'overall_rho_pool': 'Overall ρ (pool)',
        'singles_rho_pp': 'Singles ρ (pp)',
        'doubles_rho_pp': 'Doubles ρ (pp)',
        'triples_rho_pp': '3-mut ρ (pp)',
        'stab_rho_pp': 'Stab. ρ (pp)',
        'destab_rho_pp': 'Destab. ρ (pp)',
        'dG_pos_rho_pp': 'dG>0 ρ (pp)',
        'rmse_raw': 'RMSE raw',
        'rmse_ols_tobit': 'RMSE OLS+Tobit',
        'n_scaffolds': 'Scaffolds',
    }
    write_stat_table(
        mgn_ho,
        OUT_DIR / 'S5_mgnify_and_rocklin_heldout',
        columns=mgn_cols,
        tex=True,
        caption='ESM3-small-open variants on held-out MGnify and Rocklin de novo stability benchmarks (4-part homology filter).',
        label='tab:esm3_s0_mgnify_rocklin',
    )

    # Write S6: ProteinGym detailed + multi-mutant + S8 per-assay
    atomic_to_csv(df_pg, OUT_DIR / 'S6_proteingym_all_scopes.csv', index=False, float_format='%.4f')
    for scope_name, fname, cap in (
        ('heldout_176', 'S6a_proteingym_heldout_176', 'ESM3-small-open variants on held-out ProteinGym (176 non-homologous assays, 4-part filter).'),
        ('heldout_173', 'S6b_proteingym_heldout_173', 'ESM3-small-open variants on canonical held-out ProteinGym (173 assays).'),
        ('all_217', 'S6c_proteingym_all_217', 'ESM3-small-open variants on all 217 ProteinGym assays.'),
    ):
        sub = df_pg[df_pg['scope'] == scope_name].reset_index(drop=True)
        cols = {
            'variant': 'Variant',
            'n_scored': 'n',
            'PG_avg': 'PG avg',
            'DMS_mean': 'DMS mean',
            'Stability': 'Stability',
            'Expression': 'Expression',
            'Activity': 'Activity',
            'Binding': 'Binding',
            'OrganismalFitness': 'Org. fitness',
            'r_vs_pub_ESM3': 'r vs pub ESM3',
            'MAD_vs_pub_ESM3': 'MAD vs pub',
        }
        hib = {k: (k != 'MAD_vs_pub_ESM3') for k in cols if k not in ('variant', 'n_scored')}
        write_stat_table(
            sub,
            OUT_DIR / fname,
            columns=cols,
            bold_mask=bold_best_per_col(sub, hib, exclude_ids={'published_pgym_esm3', 'esm_msr_ref'}),
            tex=True,
            caption=cap,
            label=f'tab:{fname}',
        )

    write_stat_table(
        df_pg_multi,
        OUT_DIR / 'S6d_proteingym_multi_mutant',
        columns={
            'scope': 'Scope',
            'variant': 'Variant',
            'n_scored': 'Scored',
            'n_total': 'Total',
            'mean_rho': 'Mean ρ',
            'median_rho': 'Median ρ',
        },
        tex=True,
        caption='ESM3-small-open single-site additive vs multi-mutant direct scoring on ProteinGym multi-mutant assays.',
        label='tab:esm3_s0_pgym_multi',
    )
    atomic_to_csv(df_pg_per_assay, OUT_DIR / 'S8_proteingym_per_assay_217.csv', index=False, float_format='%.5f')

    # Write S7: Paired Ablation Deltas
    delta_cols = {c: c for c in df_deltas.columns if c not in ('variant_a', 'variant_b')}
    write_stat_table(
        df_deltas,
        OUT_DIR / 'S7_ablation_deltas_plddt_cal_masking',
        columns=delta_cols,
        float_fmt='%+.4f',
        tex=True,
        caption='Direct paired performance deltas isolating pLDDT conditioning (1.0 vs 0.0), calibration heads (True ZS vs Calibrated), and masking strategy (unmasked vs independent vs marginal).',
        label='tab:esm3_s0_deltas',
    )

    # Write README.md index
    readme = f"""# ESM3-small-open Zero-Shot Supplementary Comparison Tables

Generated by `analysis/scripts/esm3_small_open_comparison.py`.

This folder provides a comprehensive, publication-ready comparison of all `ESM3-small-open` zero-shot configurations evaluated across the repository, spanning three orthogonal design axes:

1. **pLDDT Conditioning**:
   - `pLDDT = 1.0` (`--plddt_mode one`: `per_res_plddt = 1.0` on finite structure coordinates, `0.0` at BOS/EOS/missing coordinates)
   - `pLDDT = 0.0` (`no_plddt`: legacy ESM3 zero-filled default `per_res_plddt = None`)
2. **Calibration Heads**:
   - **True ZS (`nocal`)**: `--sigma 0 --disable_calibration --plddt_mode one` (raw ESM3 log-odds, identical to official `ESM3_sm_open_v0.logits()`, zero MegaScale-fitted parameters)
   - **Calibrated (`cal`)**: `--sigma 0` with ESM-MSR (seed 1) affine calibration heads active (`cal_wt` scale ≈ 0.315, `cal_mt` scale ≈ 0.199, skewing Dual-view WT/MT weighting from 50/50 to ~61/39 and shifting kcal/mol RMSE)
3. **Masking Strategy**:
   - **Unmasked** (WT-view and Dual-view / MT-view)
   - **Independent** (single-site masked marginal; WT-view and Dual-view / MT-view)
   - **Marginal** (joint masked marginal over all mutated sites simultaneously)

Reference anchor rows are included for **Published ProteinGym ESM3** (on ProteinGym) and **ESM-MSR ($\sigma = 1.0$, 3-seed mean, Tobit-linked on cDNA proteolysis benchmarks)**.

## Table Directory (each table provided in `.csv`, `.md`, and `.tex`)

| File Stem | Contents |
|---|---|
| `S0_variant_inventory` | Exact configuration provenance and dataset coverage across all 7 benchmark families |
| `S1_overview_all_benchmarks` | Master headline comparison across MegaScale (`capped` & `mega_splits`), External 12, DMS3, Domainome, MGnify, Rocklin *de novo*, and ProteinGym |
| `S2a_megascale_capped_test` | Detailed Homology-Restricted MegaScale (`capped`) test split: singles (overall/stab/destab), doubles (additive vs direct), epistasis $\delta\Delta\Delta G$, raw & OLS/Tobit RMSE |
| `S2b_megascale_mega_splits_test` | Detailed MegaScale (`mega_splits`) test split |
| `S2_megascale_all_splits.csv` | Full long-format table across all 4 MegaScale splits (`capped_val`, `capped_test`, `mega_val`, `mega_test`) |
| `S3_external_thermostability_12` | All 12 external $\Delta\Delta G$ datasets (`S571`–`PTMUL-D`), singles-10 & EXT12 means, raw & OLS RMSE, plus `Ssym` direct/reverse antisymmetry ($r_{{\text{{dir,rev}}}}$, bias) |
| `S3_external_thermostability_long.csv` | Full per-dataset long table including WT-view vs Dual-view, Pearson $r$, MAE, and RMSE |
| `S4_dms3_and_domainome` | `DLG4 bind`, `GRB2 bind`, `MYO` (overall/singles/doubles) and `Domainome` (4-part held-out & all domains) |
| `S5_mgnify_and_rocklin_heldout` | Held-out `MGnify` and `Rocklin de novo` (4-part homology filter): per-scaffold & pooled $\rho$ across mutation orders, stability sign, and raw/OLS+Tobit RMSE |
| `S5_mgnify_rocklin_all.csv` | Full MGnify & Rocklin table (both `heldout` and `all` scaffolds) |
| `S6a_proteingym_heldout_176` | Held-out ProteinGym (**176** non-homologous assays, 4-part filter, no `PG_DROP`): 5 categories, `PG avg`, `DMS mean`, and correlation/MAD vs Published ProteinGym `ESM3` |
| `S6b_proteingym_heldout_173` | Canonical held-out ProteinGym (**173** assays, excluding 4 >1800-aa assays) |
| `S6c_proteingym_all_217` | All **217** ProteinGym assays |
| `S6d_proteingym_multi_mutant` | ProteinGym multi-mutant assays (69 all, held-out subset, and common-63 intersection): WT-view vs Dual-view / direct marginal |
| `S7_ablation_deltas_plddt_cal_masking` | Direct paired deltas ($\Delta \rho$, $\Delta \text{{RMSE}}$) isolating pLDDT conditioning, calibration heads, and masking strategy |
| `S8_proteingym_per_assay_217.csv` | Per-assay Spearman's $\rho$ across all 217 ProteinGym assays for every variant + Published ESM3 |
"""
    atomic_write_text(OUT_DIR / 'README.md', readme)
    print(f'[DONE] Wrote all supplementary tables to {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()

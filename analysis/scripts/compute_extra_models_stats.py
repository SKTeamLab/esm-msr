#!/usr/bin/env python3
"""Compute Spearman rho, Pearson r, raw RMSE, and one-sided paired bootstrap p-values
vs ESM-MSR ONLY for additional models (and the 4 additional external thermostability sets)
not already present in wt-dddg-scatters/analysis/results/{00_main_text_figs,00_supplementary_figs}/pvalues/*.csv.

Zero existing numbers from wt-dddg-scatters are overwritten or reproduced; this script fills
in the extra models we have predictions for (ESM-MSR sigma=0.5, DDGemb, DDMut, ESMtherm,
IFUM WT/ESMFold, ESM3-small/medium/large, SPURS published/unfrozen, ThermoMPNN published,
ProSST published) using the exact same resampling units, B, and Phipson-Smyth formula.

Output: analysis/results/00_supplementary_figs/tables/_extra_models_pvalues.csv
"""
from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path('/home/sareeves/playground/esm-msr-devel')
WT_SI = Path(__file__).resolve().parents[2]
OUT_CSV = WT_SI / 'analysis/results/00_supplementary_figs/tables/_extra_models_pvalues.csv'
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E  # noqa: E402
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis.data import Frame, load_frame  # noqa: E402
from msr_analysis.heldout import excluded as heldout_excluded  # noqa: E402
from msr_analysis.proteingym import PG_CATEGORIES, load_all_models_pgym, load_sigma_pgym, pgym_reference  # noqa: E402
from msr_analysis.registry import LABEL  # noqa: E402
from msr_analysis.stats import boot_pvalue  # noqa: E402
from pipelines import p04_mgnify_rocklin as p04  # noqa: E402
from pipelines._tsu_common import MIN_N, load_tsu_test_frame  # noqa: E402
from esm_msr.val_stats import tobit_link  # noqa: E402
from msr_analysis.tobit import TOBIT  # noqa: E402
from scripts._si_esm3_loaders import (  # noqa: E402
    ALL_ESM3_SI_MODELS,
    ESM3_L_NAME,
    ESM3_M_NAME,
    ESM3_S_NAME,
    ESM3_SO_NAME,
    MSR_S0_NAME,
    load_model_on_frame,
    load_pgym_activity_variants,
    load_pgym_per_assay,
)

H_TOBIT = tobit_link(**TOBIT)

_SI_ESM3_KEY_MAP = {
    MSR_S0_NAME: 'si_msr_s0',
    ESM3_SO_NAME: 'si_esm3_so',
    ESM3_S_NAME: 'si_esm3s',
    ESM3_M_NAME: 'si_esm3m',
    ESM3_L_NAME: 'si_esm3l',
}


def _inject_si_esm3_models(fr: Frame, ds: str, apply_tobit_to_s0: bool = False) -> None:
    """Attach literal ESM-MSR (sigma=0), independent true-ZS ESM3-small-open, and ESM3-s/m/l onto `fr.preds`."""
    dg = fr.spine['dG_wt'].to_numpy(float) if (apply_tobit_to_s0 and 'dG_wt' in fr.spine.columns) else None
    for mname, kbase in _SI_ESM3_KEY_MAP.items():
        loaded = load_model_on_frame(fr, ds, mname)
        if not loaded:
            continue
        for subk in ('wt', 'comb', 'dep', 'wt+'):
            if subk not in loaded:
                continue
            arr = loaded[subk]
            if apply_tobit_to_s0 and mname == MSR_S0_NAME and dg is not None:
                arr = H_TOBIT(dg[None, :] + arr) - dg[None, :]
            fr.preds[f'{kbase}:{subk}'] = arr

# NOTE: Pre-publication default is B = 1,000; before final manuscript publication,
# absolutely every bootstrapped table MUST be re-run with --B 10000.
B_FAST = 1000
B_MGNIFY = 1000


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0.0 or np.std(y[ok]) == 0.0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0.0 or np.std(y[ok]) == 0.0:
        return np.nan
    return float(pearsonr(x[ok], y[ok])[0])


def safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


def one_sided_p(delta_draws: np.ndarray) -> float:
    d = np.asarray(delta_draws, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return float((np.sum(d <= 0.0) + 1) / (len(d) + 1))


def two_sided_p(delta_draws: np.ndarray) -> float:
    d = np.asarray(delta_draws, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return float(boot_pvalue(d, null=0.0, alternative='two-sided'))


def _pooled_boot_pair(
    msr_2d: np.ndarray,
    comp_2d: np.ndarray,
    y: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    B: int,
    seed: int,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Paired cluster x seed pooled Spearman bootstrap via O(n) rank engine.
    Returns (rho_msr, rho_comp, r_comp, rmse_comp, p_one_sided, r_msr, rmse_msr, n_valid).
    """
    m2 = np.atleast_2d(np.asarray(msr_2d, dtype=float))
    c2 = np.atleast_2d(np.asarray(comp_2d, dtype=float))
    yv = np.asarray(y, dtype=float)
    ok = np.isfinite(yv) & np.isfinite(m2).all(axis=0) & np.isfinite(c2).all(axis=0)
    n_ok = int(ok.sum())
    if n_ok < 5:
        return (np.nan,) * 7 + (n_ok,)
    m2 = m2[:, ok]
    c2 = c2[:, ok]
    yv = yv[ok]
    gc_raw = group_codes[ok]
    gc, uniq = pd.factorize(gc_raw)
    ng = len(uniq)

    rho_msr = float(np.mean([safe_spearman(m2[s], yv) for s in range(m2.shape[0])]))
    r_msr = float(np.mean([safe_pearson(m2[s], yv) for s in range(m2.shape[0])]))
    rmse_msr = float(np.mean([safe_rmse(m2[s], yv) for s in range(m2.shape[0])]))
    rho_comp = float(np.mean([safe_spearman(c2[s], yv) for s in range(c2.shape[0])]))
    r_comp = float(np.mean([safe_pearson(c2[s], yv) for s in range(c2.shape[0])]))
    rmse_comp = float(np.mean([safe_rmse(c2[s], yv) for s in range(c2.shape[0])]))

    rng = np.random.default_rng(seed)
    g_counts = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=B).astype(float)
    seed_w = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

    xr_dict = {
        'msr': [p04._FastPooledRank(m2[s]) for s in range(m2.shape[0])],
        'comp': [p04._FastPooledRank(c2[s]) for s in range(c2.shape[0])],
    }
    _, reps = p04._eval_pooled_fast(
        xr_dict,
        p04._FastPooledRank(yv, need_inv=True),
        n_ok,
        gc.astype(np.int64),
        g_counts,
        seed_w,
        workers=1,
    )
    p_val = one_sided_p(reps['msr'] - reps['comp'])
    return rho_msr, rho_comp, r_comp, rmse_comp, p_val, r_msr, rmse_msr, n_ok


def _ext_dataset_worker(args: tuple[str, bool, list[tuple[str, str]]]) -> list[dict]:
    ds, is_multi, model_keys = args
    fr = load_frame(ds)
    _inject_si_esm3_models(fr, ds, apply_tobit_to_s0=False)
    sp = fr.spine
    y = sp['y'].to_numpy(float)
    n_total = len(y)
    mut_codes = np.arange(n_total, dtype=np.int64)
    prot_codes, prot_uniq = pd.factorize(sp['cluster'].astype(str))
    n_prot = len(prot_uniq)

    msr_key = 'msrp0:comb' if is_multi else 'msrp0:wt'
    msr_arr = np.atleast_2d(fr.preds[msr_key])
    bm_label = LABEL.get(ds, ds)

    rho_msr = float(np.mean([safe_spearman(msr_arr[s], y) for s in range(msr_arr.shape[0])]))
    r_msr = float(np.mean([safe_pearson(msr_arr[s], y) for s in range(msr_arr.shape[0])]))
    rmse_msr = float(np.mean([safe_rmse(msr_arr[s], y) for s in range(msr_arr.shape[0])]))

    # Partition models into full-coverage (batch together in ONE O(n) pass!) vs partial-coverage (e.g. DDMut on S669/S461)
    full_models: list[tuple[str, np.ndarray]] = []
    partial_models: list[tuple[str, np.ndarray]] = []
    y_fin = np.isfinite(y) & np.isfinite(msr_arr).all(axis=0)
    for mname, pkey in model_keys:
        if pkey not in fr.preds:
            continue
        comp_arr = np.atleast_2d(fr.preds[pkey])
        if not np.isfinite(comp_arr).any():
            continue
        if np.isfinite(comp_arr[:, y_fin]).all():
            full_models.append((mname, comp_arr))
        else:
            partial_models.append((mname, comp_arr))

    rows = []
    # 1. Batch all full-coverage models in a single fast call for mutation resampling
    if full_models:
        yv = y[y_fin]
        n_ok = int(y_fin.sum())
        mc_ok = np.arange(n_ok, dtype=np.int64)
        _, pc_u = pd.factorize(sp['cluster'].astype(str).to_numpy()[y_fin])
        n_pc = len(pc_u)
        m2_ok = msr_arr[:, y_fin]

        xr_dict = {'__MSR__': [p04._FastPooledRank(m2_ok[s]) for s in range(m2_ok.shape[0])]}
        for mname, c_arr in full_models:
            c_ok = c_arr[:, y_fin]
            xr_dict[mname] = [p04._FastPooledRank(c_ok[s]) for s in range(c_ok.shape[0])]

        yr = p04._FastPooledRank(yv, need_inv=True)
        rng_m = np.random.default_rng(1001)
        g_mut = rng_m.multinomial(n_ok, np.full(n_ok, 1.0 / n_ok), size=B_FAST).astype(float)
        sw_m = rng_m.multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0
        pt_m, rep_m = p04._eval_pooled_fast(xr_dict, yr, n_ok, mc_ok, g_mut, sw_m, workers=1)

        for mname, c_arr in full_models:
            c_ok = c_arr[:, y_fin]
            rows.append({
                'section': 'thermostability',
                'benchmark': bm_label,
                'dataset_key': ds,
                'subset': 'pooled_spearman_rho',
                'resampling_unit': 'mutation_x_seed',
                'model': mname,
                'value_msr': rho_msr,
                'pearson_r_msr': r_msr,
                'rmse_msr': rmse_msr,
                'value': float(pt_m[mname][0]),
                'pearson_r': float(np.mean([safe_pearson(c_ok[s], yv) for s in range(c_ok.shape[0])])),
                'rmse': float(np.mean([safe_rmse(c_ok[s], yv) for s in range(c_ok.shape[0])])),
                'p_one_sided': one_sided_p(rep_m['__MSR__'] - rep_m[mname]),
                'n_units': n_pc,
                'n_variants': n_ok,
                'B': B_FAST,
            })

    # 2. Partial-coverage models individually on their valid intersection
    for idx_m, (mname, comp_arr) in enumerate(partial_models):
        _, rho_c, r_c, rm_c, p_mut, _, _, n_ok = _pooled_boot_pair(
            msr_arr, comp_arr, y, mut_codes, n_total, B=B_FAST, seed=3000 + idx_m
        )
        rows.append({
            'section': 'thermostability',
            'benchmark': bm_label,
            'dataset_key': ds,
            'subset': 'pooled_spearman_rho',
            'resampling_unit': 'mutation_x_seed',
            'model': mname,
            'value_msr': rho_msr,
            'pearson_r_msr': r_msr,
            'rmse_msr': rmse_msr,
            'value': rho_c,
            'pearson_r': r_c,
            'rmse': rm_c,
            'p_one_sided': p_mut,
            'n_units': n_prot,
            'n_variants': n_ok,
            'B': B_FAST,
        })
    print(f'  finished ext dataset {ds} ({len(rows)} models)', flush=True)
    return rows


def compute_thermostability_extras() -> list[dict]:
    print('[1/5] Computing extra models for all 12 external thermostability benchmarks...')
    main8 = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'ptmul']
    extra4 = ['s571', 's669', 'k3822', 'ptmuld']

    def model_list(is_multi: bool, include_main: bool) -> list[tuple[str, str]]:
        hd = 'comb' if is_multi else 'wt'
        extras = [('ESM-MSR (WT-view only)', 'msrp0:wt')] if is_multi else [('ESM-MSR Dual-View (incl. singles)', 'msrp0:comb')]
        extras += [
            ('ESM-MSR σ=0.5', 'msrp0@0.5:comb' if is_multi else 'msrp0@0.5:wt'),
            (MSR_S0_NAME, f'si_msr_s0:{hd}'),
            ('DDGemb', 'ddgemb'),
            ('DDMut', 'ddmut'),
            ('ESMtherm', 'esmtherm'),
            ('IFUM (WT backbone)', 'ifum_wt'),
            ('IFUM (ESMFold)', 'ifum_esmfold'),
            (ESM3_SO_NAME, f'si_esm3_so:{hd}'),
            (ESM3_S_NAME, f'si_esm3s:{hd}'),
            (ESM3_M_NAME, f'si_esm3m:{hd}'),
            (ESM3_L_NAME, f'si_esm3l:{hd}'),
        ]
        if not include_main:
            return extras
        mains = [
            ('SPURS', 'spursm' if is_multi else 'spurs'),
            ('MutateEverything', 'me2' if is_multi else 'me1'),
            ('ThermoMPNN', 'tmpnnd' if is_multi else 'tmpnn'),
            ('GeoDDG-3D', 'geoddg'),
            ('ESM3ΔG', 'esm3dg'),
            ('Rosetta', 'rosetta'),
            ('ProteinMPNN', 'pmpnn'),
            ('ProSST', 'prosst'),
        ]
        return mains + extras

    tasks = []
    for ds in main8:
        mlist = model_list(ds in ('ptmul', 'ptmuld'), include_main=False)
        # Re-score corrected Rosetta (task.uid join fix), GeoDDG-3D (CA-only coverage tracking),
        # and MutateEverything (synonymous 0.0 fix) where main-text CSVs predated those fixes.
        if ds in ('s783', 's2648', 's8754'):
            mlist = mlist + [('Rosetta', 'rosetta')]
        if ds == 's8754':
            mlist = mlist + [('GeoDDG-3D', 'geoddg')]
        if ds == 'q3421':
            mlist = mlist + [('MutateEverything', 'me1')]
        tasks.append((ds, ds in ('ptmul', 'ptmuld'), mlist))
    for ds in extra4:
        tasks.append((ds, ds in ('ptmul', 'ptmuld'), model_list(ds in ('ptmul', 'ptmuld'), include_main=True)))

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for chunk in ex.map(_ext_dataset_worker, tasks):
            rows.extend(chunk)
    return rows


def _domain_mean_boot(
    fr: Frame,
    msr_key: str,
    extra_models: list[tuple[str, str]],
    mask: np.ndarray,
    group_col: str,
    section: str,
    benchmark: str,
    subset: str,
    B: int = B_FAST,
    seed: int = 42,
    min_n: int = MIN_N,
) -> list[dict]:
    """Paired cluster x seed bootstrap of per-group mean Spearman rho (+ mean Pearson r & RMSE)."""
    sp = fr.spine
    y = sp['y'].to_numpy(float)
    g = sp[group_col].astype(str).to_numpy()
    msr_2d = np.atleast_2d(fr.preds[msr_key])
    groups = sorted(np.unique(g[mask]))

    def per_group_stats(arr_2d: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float]]:
        rho_m, r_m, rm_m = {}, {}, {}
        for grp in groups:
            m = mask & (g == grp) & np.isfinite(y) & np.isfinite(arr_2d).all(axis=0)
            if m.sum() < min_n:
                continue
            rho_m[grp] = np.array([safe_spearman(arr_2d[s, m], y[m]) for s in range(arr_2d.shape[0])], float)
            r_m[grp] = float(np.nanmean([safe_pearson(arr_2d[s, m], y[m]) for s in range(arr_2d.shape[0])]))
            rm_m[grp] = float(np.nanmean([safe_rmse(arr_2d[s, m], y[m]) for s in range(arr_2d.shape[0])]))
        return rho_m, r_m, rm_m

    msr_rho, msr_r, msr_rm = per_group_stats(msr_2d)
    valid_groups = sorted(msr_rho.keys())
    if not valid_groups:
        return []
    n_g = len(valid_groups)
    n_var = int((mask & np.isin(g, valid_groups) & np.isfinite(y)).sum())

    rng = np.random.default_rng(seed)
    g_w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(float) / n_g  # (B, n_g)
    s_w3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0  # (B, 3)

    M_msr = np.vstack([msr_rho[grp] for grp in valid_groups])  # (n_g, S_m)
    if M_msr.shape[1] == 3:
        reps_msr = np.einsum('bg,gs,bs->b', g_w, M_msr, s_w3)
    else:
        reps_msr = g_w @ M_msr.mean(axis=1)
    pt_msr = float(np.nanmean(M_msr))
    pt_r_msr = float(np.nanmean([msr_r[grp] for grp in valid_groups]))
    pt_rm_msr = float(np.nanmean([msr_rm[grp] for grp in valid_groups]))

    rows = []
    for mname, pkey in extra_models:
        if pkey not in fr.preds:
            continue
        arr_2d = np.atleast_2d(fr.preds[pkey])
        if not np.isfinite(arr_2d[:, mask]).any():
            continue
        c_rho, c_r, c_rm = per_group_stats(arr_2d)
        common = [grp for grp in valid_groups if grp in c_rho and np.isfinite(c_rho[grp]).all()]
        if len(common) < max(3, int(0.8 * n_g)):
            continue
        idx_c = [valid_groups.index(grp) for grp in common]
        gw_c = g_w[:, idx_c]
        gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
        Mc = np.vstack([c_rho[grp] for grp in common])
        Mm = np.vstack([msr_rho[grp] for grp in common])
        reps_m_c = np.einsum('bg,gs,bs->b', gw_c, Mm, s_w3) if Mm.shape[1] == 3 else (gw_c @ Mm.mean(axis=1))
        reps_c = np.einsum('bg,gs,bs->b', gw_c, Mc, s_w3) if Mc.shape[1] == 3 else (gw_c @ Mc.mean(axis=1))
        rows.append({
            'section': section,
            'benchmark': benchmark,
            'dataset_key': benchmark,
            'subset': subset,
            'resampling_unit': f'{group_col}_x_seed',
            'model': mname,
            'value_msr': pt_msr,
            'pearson_r_msr': pt_r_msr,
            'rmse_msr': pt_rm_msr,
            'value': float(np.nanmean(Mc)),
            'pearson_r': float(np.nanmean([c_r[grp] for grp in common])),
            'rmse': float(np.nanmean([c_rm[grp] for grp in common])),
            'p_one_sided': one_sided_p(reps_m_c - reps_c),
            'n_units': len(common),
            'n_variants': n_var,
            'B': B,
        })
    return rows


def compute_megascale_extras() -> list[dict]:
    print('[2/5] Computing extra models for MegaScale (Overall/Stab/Destab, Doubles, MegaSplits, Backbone/Origin)...')
    rows: list[dict] = []
    # Exact frame used by figure1b / figure1c / _backbone_and_origin
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    n_mut = sp['n_mut'].to_numpy(int)

    # S2a: Overall, Stabilizing, Destabilizing (WT-view for ESM-MSR singles/overall matching Figure 1b!)
    extra_s2a = [
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt'),
        ('DDGemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
    ]
    for sub_name, m_sub in [
        ('per_domain_mean_spearman_overall', use),
        ('per_domain_mean_spearman_stabilizing', use & (y > 0)),
        ('per_domain_mean_spearman_destabilizing', use & (y <= 0)),
    ]:
        rows.extend(_domain_mean_boot(
            fr, 'msrp0:wt', extra_s2a, m_sub, 'group',
            section='megascale_s2a', benchmark='MegaScale_capped_test', subset=sub_name,
        ))

    # S2b: Doubles Epistatic & Additive
    dbl_mask = use & (n_mut == 2)
    extra_dbl_epi = [
        ('ESM-MSR σ=0.5', 'msrp0@0.5:comb'),
        ('DDGemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
    ]
    extra_dbl_add = [
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt+'),
        ('DDGemb', 'ddgemb+'),
        ('ESMtherm', 'esmtherm+'),
        ('IFUM (WT backbone)', 'ifum_wt+'),
        ('IFUM (ESMFold)', 'ifum_esmfold+'),
    ]
    rows.extend(_domain_mean_boot(
        fr, 'msrp0:comb', extra_dbl_epi, dbl_mask, 'group',
        section='megascale_s2b', benchmark='MegaScale_capped_test_doubles', subset='per_domain_mean_spearman_epistatic',
    ))
    rows.extend(_domain_mean_boot(
        fr, 'msrp0:wt+', extra_dbl_add, dbl_mask, 'group',
        section='megascale_s2b', benchmark='MegaScale_capped_test_doubles', subset='per_domain_mean_spearman_additive',
    ))

    # S2d: Backbone (native vs destabilized) & Origin (natural vs synthetic)
    if 'code' in sp.columns:
        is_destab = sp['code'].astype(str).str.contains(r'_[A-Z]\d+[A-Z]|^v2', regex=True).to_numpy()
        rows.extend(_domain_mean_boot(
            fr, 'msrp0:wt', extra_s2a, use & (~is_destab), 'code',
            section='megascale_s2d', benchmark='MegaScale_capped_test_backbone', subset='per_code_mean_spearman_native',
        ))
        rows.extend(_domain_mean_boot(
            fr, 'msrp0:wt', extra_s2a, use & is_destab, 'code',
            section='megascale_s2d', benchmark='MegaScale_capped_test_backbone', subset='per_code_mean_spearman_destabilized',
        ))
    # Origin: check natural vs synthetic using group naming (same heuristic as p02)
    is_synth = sp['group'].astype(str).str.contains(r'rd\d|TrROS|EEHEE|HEEH|HHH|EHEE|r\d+_', regex=True).to_numpy()
    rows.extend(_domain_mean_boot(
        fr, 'msrp0:wt', extra_s2a, use & (~is_synth), 'group',
        section='megascale_s2d', benchmark='MegaScale_capped_test_origin', subset='per_group_mean_spearman_natural',
    ))
    rows.extend(_domain_mean_boot(
        fr, 'msrp0:wt', extra_s2a, use & is_synth, 'group',
        section='megascale_s2d', benchmark='MegaScale_capped_test_origin', subset='per_group_mean_spearman_synthetic',
    ))

    # S2c: Full MegaScale (mega_splits) extra published models
    fr_ms = load_frame('tsuboyama_mega_test')
    sp_ms = fr_ms.spine
    use_ms = sp_ms['use'].to_numpy(bool)
    y_ms = sp_ms['y'].to_numpy(float)
    n_mut_ms = sp_ms['n_mut'].to_numpy(int)
    is_sng_ms = (n_mut_ms == 1)[None, :]
    fr_ms.preds['_msrp0_dep'] = np.where(is_sng_ms, np.atleast_2d(fr_ms.preds['msrp0:wt']), np.atleast_2d(fr_ms.preds['msrp0:comb']))
    extra_ms_s: list[tuple[str, str]] = []
    for cname, ks, km, kdep in (
        ('SPURS published', 'spurspub', 'spurspubm', '_spurspub_dep'),
        ('ThermoMPNN published*', 'tmpnnpub', 'tmpnndpub', '_tmpnnpub_dep'),
    ):
        if ks in fr_ms.preds and km in fr_ms.preds:
            fr_ms.preds[kdep] = np.where(is_sng_ms, np.atleast_2d(fr_ms.preds[ks]), np.atleast_2d(fr_ms.preds[km]))
            extra_ms_s.append((cname, kdep))
    for sub_name, m_sub in [
        ('per_domain_mean_spearman_overall', use_ms),
        ('per_domain_mean_spearman_stabilizing', use_ms & (y_ms > 0)),
        ('per_domain_mean_spearman_destabilizing', use_ms & (y_ms <= 0)),
    ]:
        rows.extend(_domain_mean_boot(
            fr_ms, '_msrp0_dep', extra_ms_s, m_sub, 'group',
            section='megascale_s2c', benchmark='MegaScale_mega_splits_test', subset=sub_name,
        ))
    extra_ms_dbl = [
        ('SPURS published', 'spurspubm'),
        ('ThermoMPNN published*', 'tmpnndpub'),
    ]
    rows.extend(_domain_mean_boot(
        fr_ms, 'msrp0:comb', extra_ms_dbl, use_ms & (n_mut_ms == 2), 'group',
        section='megascale_s2c', benchmark='MegaScale_mega_splits_test_doubles', subset='per_domain_mean_spearman_epistatic',
    ))
    rows.extend(_domain_mean_boot(
        fr_ms, 'msrp0:wt', [('SPURS published', 'spurspub'), ('ThermoMPNN published*', 'tmpnnpub')], use_ms & (n_mut_ms == 2), 'group',
        section='megascale_s2c', benchmark='MegaScale_mega_splits_test_doubles', subset='per_domain_mean_spearman_additive',
    ))
    return rows


def compute_epistasis_extras() -> list[dict]:
    print('[3/5] Computing extra models for MegaScale Epistasis Hierarchy & Calibration...')
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    idx = np.flatnonzero(sp['use'].to_numpy(bool))
    code = sp['code'].astype(str).to_numpy()[idx] if 'code' in sp.columns else sp['code_wt'].astype(str).to_numpy()[idx]
    mut = sp['mut'].astype(str).to_numpy()[idx] if 'mut' in sp.columns else sp['mut_type'].astype(str).to_numpy()[idx]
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

    ddg_add = sp['ddG_additive_ML'].to_numpy(float)[idx] if 'ddG_additive_ML' in sp.columns else np.full(len(idx), np.nan)
    dg_add_row = sp['dG_wt'].to_numpy(float)[idx] + ddg_add
    keep_gt0 = (st == 'single') | ((st == 'double') & (dg_add_row > 0))
    base_items_gt0 = {k: (v[keep_gt0] if isinstance(v, np.ndarray) else [x for x, b in zip(v, keep_gt0) if b]) for k, v in base_items.items()}

    def eval_epi_model(wt_key: str, comb_key: str) -> dict[str, float]:
        wt_2d = np.atleast_2d(fr.preds[wt_key])[:, idx]
        cb_2d = np.atleast_2d(fr.preds[comb_key])[:, idx]
        n_s = min(wt_2d.shape[0], cb_2d.shape[0])
        metrics_acc: dict[str, list[float]] = {}
        r_all, rm_all, r_gt0, rm_gt0 = [], [], [], []
        for s in range(n_s):
            items = dict(base_items, wt=wt_2d[s], mt=cb_2d[s], comb=cb_2d[s])
            tbl = E.Table(items, None, heads=('comb', 'add'))
            res = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
            for mk in ('naive_rho', 'beyond_rho', 'pair_rho', 'line_rho', 'cell_mag_pooled', 'cell_mag_gt0'):
                metrics_acc.setdefault(mk, []).append(float(res.get(mk, np.nan)))
            d_pred = tbl.P['comb'] - (tbl.PA['add'] + tbl.PB['add'])
            d_true = tbl.dddG
            dg_add = tbl.x
            r_all.append(safe_pearson(d_pred, d_true))
            rm_all.append(safe_rmse(d_pred, d_true))
            gt0 = dg_add > 0
            r_gt0.append(safe_pearson(d_pred[gt0], d_true[gt0]))
            rm_gt0.append(safe_rmse(d_pred[gt0], d_true[gt0]))
        out = {k: float(np.nanmean(v)) for k, v in metrics_acc.items()}
        out['pearson_all'] = float(np.nanmean(r_all))
        out['rmse_all'] = float(np.nanmean(rm_all))
        out['pearson_gt0'] = float(np.nanmean(r_gt0))
        out['rmse_gt0'] = float(np.nanmean(rm_gt0))
        return out

    extra_epi = [
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt', 'msrp0@0.5:comb'),
        ('DDGemb', 'ddgemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold', 'ifum_esmfold'),
    ]
    rows: list[dict] = []
    for mname, wk, ck in extra_epi:
        if wk not in fr.preds or ck not in fr.preds:
            continue
        vals = eval_epi_model(wk, ck)
        for src_k, met_name in [
            ('naive_rho', 'naive_rho (all_doubles)'),
            ('beyond_rho', 'beyond_rho (all_doubles)'),
            ('pair_rho', 'pair_rho (all_doubles)'),
            ('line_rho', 'line_rho (all_doubles)'),
            ('cell_mag_pooled', 'cell_mag_pooled (all_doubles)'),
            ('cell_mag_gt0', 'cell_mag_gt0 (dG_add_gt0)'),
        ]:
            rows.append({
                'section': 'epistasis_s3a',
                'benchmark': 'MegaScale_epistasis_5level_hierarchy',
                'dataset_key': 'tsuboyama_capped_test',
                'subset': met_name,
                'resampling_unit': 'domain_cluster_x_seed',
                'model': mname,
                'value_msr': np.nan,
                'pearson_r_msr': np.nan,
                'rmse_msr': np.nan,
                'value': vals.get(src_k, np.nan),
                'pearson_r': vals['pearson_all'],
                'rmse': vals['rmse_all'],
                'p_one_sided': np.nan,
                'n_units': 13,
                'n_variants': 12455,
                'B': B_FAST,
            })
        # Also record epistasis calibration RMSE rows for S3b
        for sub_k, rm_k, r_k, n_v in [
            ('all_doubles', 'rmse_all', 'pearson_all', 12455),
            ('dG_add_gt0', 'rmse_gt0', 'pearson_gt0', 7405),
        ]:
            rows.append({
                'section': 'epistasis_s3b_rmse',
                'benchmark': 'MegaScale_capped_test_epistasis_RMSE',
                'dataset_key': 'tsuboyama_capped_test',
                'subset': sub_k,
                'resampling_unit': 'domain_cluster_x_seed',
                'model': mname,
                'value_msr': np.nan,
                'pearson_r_msr': np.nan,
                'rmse_msr': np.nan,
                'value': vals[rm_k],
                'pearson_r': vals[r_k],
                'rmse': vals[rm_k],
                'p_one_sided': np.nan,
                'n_units': 13,
                'n_variants': n_v,
                'B': B_FAST,
            })
    return rows


def compute_domainome_and_pgym_extras() -> list[dict]:
    print('[4/7] Computing extra models for Held-Out Domainome (436) and ProteinGym (176)...')
    rows: list[dict] = []

    # Domainome (436 held-out domains)
    fr_d = load_frame('domainome')
    _inject_si_esm3_models(fr_d, 'domainome', apply_tobit_to_s0=False)
    sp_d = fr_d.spine
    bad_d = set(heldout_excluded('domainome'))
    m_d = sp_d['use'].to_numpy(bool) & (~sp_d['group'].astype(str).isin(bad_d).to_numpy())
    extra_dom = [
        ('ESM-MSR Dual-View (incl. singles)', 'msrp0:comb'),
        (MSR_S0_NAME, 'si_msr_s0:wt'),
        ('DDGemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
        (ESM3_SO_NAME, 'si_esm3_so:wt'),
        (ESM3_S_NAME, 'si_esm3s:wt'),
        (ESM3_M_NAME, 'si_esm3m:wt'),
        (ESM3_L_NAME, 'si_esm3l:wt'),
    ]
    rows.extend(_domain_mean_boot(
        fr_d, 'msrp0:wt', extra_dom, m_d, 'group',
        section='ood_s5a', benchmark='Domainome_heldout_436_domains', subset='per_domain_mean_spearman_rho',
    ))

    # ProteinGym (176 held-out assays; official ProteinGym (UniProt_ID, Selection Type) -> category macro-average)
    meta_df, pg_dict = load_all_models_pgym(heldout=True)
    cats_ser = meta_df['category'].astype(str)
    ups_ser = meta_df['uniprot'].astype(str)
    msr_df = pg_dict['ESM-MSR']  # (176, 3)

    # ProteinGym Dual-View (incl. singles) and WT-view only:
    # load combined_pred from final_pgym_comb/FINAL_p0/s{1,2,3} and wt_lora_pred from final_pgym_wt/FINAL_p0/s{1,2,3}
    from msr_analysis import proteingym as pg_mod_local
    assays_pg = list(msr_df.index)
    M_cb_rho = np.full((len(assays_pg), 3), np.nan, dtype=float)
    M_cb_r = np.full((len(assays_pg), 3), np.nan, dtype=float)
    M_wt_rho = np.full((len(assays_pg), 3), np.nan, dtype=float)
    M_wt_r = np.full((len(assays_pg), 3), np.nan, dtype=float)
    for s_idx, s in enumerate((1, 2, 3)):
        pg_dir = ROOT / 'final_pgym_comb/FINAL_p0' / f's{s}'
        for a_i, assay in enumerate(assays_pg):
            if pg_dir.exists():
                f_a = pg_dir / f'{assay}.csv'
                if not f_a.exists():
                    ms = list(pg_dir.glob(f'{assay}*.csv'))
                    f_a = ms[0] if ms else None
                if f_a is not None and f_a.exists():
                    da = pd.read_csv(f_a, usecols=['DMS_score', 'combined_pred'])
                    yv_a = da['DMS_score'].to_numpy(float)
                    pv_a = da['combined_pred'].to_numpy(float)
                    M_cb_rho[a_i, s_idx] = safe_spearman(pv_a, yv_a)
                    M_cb_r[a_i, s_idx] = safe_pearson(pv_a, yv_a)
            f_w = pg_mod_local._wt_csv_path('FINAL_p0', s, assay, 1.0)
            if f_w is not None and f_w.exists():
                dw = pd.read_csv(f_w, usecols=['DMS_score', 'wt_lora_pred'])
                yv_w = dw['DMS_score'].to_numpy(float)
                pv_w = dw['wt_lora_pred'].to_numpy(float)
                M_wt_rho[a_i, s_idx] = safe_spearman(pv_w, yv_w)
                M_wt_r[a_i, s_idx] = safe_pearson(pv_w, yv_w)

    boot_models: dict[str, pd.DataFrame] = {'ESM-MSR': msr_df}
    if 'ESM-MSR σ=0.5' in pg_dict:
        boot_models['ESM-MSR σ=0.5'] = pg_dict['ESM-MSR σ=0.5']
    for mname in ('ESMtherm',):
        if mname in pg_dict:
            boot_models[mname] = pg_dict[mname]

    # ProSST on ProteinGym (176 held-out): report all three explicitly with exact matched Spearman rho & Pearson r
    from msr_analysis.paths import PUBLIC as _PG_PUBLIC
    _pg_pub_dir = _PG_PUBLIC / 'proteingym_published'
    _pg_prosst_unm_dir = _PG_PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'proteingym_multi'
    prosst_pg_specs = (
        'ProSST (additive, published)',
        'ProSST (additive, reproduced)',
        'ProSST (dual-view, unmasked)',
    )
    prosst_rhos: dict[str, dict[str, float]] = {k: {} for k in prosst_pg_specs}
    prosst_prs: dict[str, dict[str, float]] = {k: {} for k in prosst_pg_specs}
    for dms_a in assays_pg:
        p_pub = _pg_pub_dir / f'{dms_a}.csv'
        if p_pub.exists():
            dp = pd.read_csv(p_pub, usecols=['DMS_score', 'ProSST-2048'])
            yp = dp['DMS_score'].to_numpy(float)
            vp = dp['ProSST-2048'].to_numpy(float)
            pub_rho = safe_spearman(vp, yp)
            pub_r = safe_pearson(vp, yp)
        else:
            pub_rho = float(pg_dict['ProSST published'].loc[dms_a].iloc[0]) if 'ProSST published' in pg_dict else np.nan
            pub_r = np.nan
        prosst_rhos['ProSST (additive, published)'][dms_a] = pub_rho
        prosst_prs['ProSST (additive, published)'][dms_a] = pub_r
        p_mm = _pg_prosst_unm_dir / f'{dms_a}.csv.gz'
        if p_mm.exists():
            dm = pd.read_csv(p_mm, usecols=['DMS_score', 'wt_pred', 'comb_pred'])
            ym = dm['DMS_score'].to_numpy(float)
            prosst_rhos['ProSST (additive, reproduced)'][dms_a] = safe_spearman(dm['wt_pred'].to_numpy(float), ym)
            prosst_prs['ProSST (additive, reproduced)'][dms_a] = safe_pearson(dm['wt_pred'].to_numpy(float), ym)
            prosst_rhos['ProSST (dual-view, unmasked)'][dms_a] = safe_spearman(dm['comb_pred'].to_numpy(float), ym)
            prosst_prs['ProSST (dual-view, unmasked)'][dms_a] = safe_pearson(dm['comb_pred'].to_numpy(float), ym)
        else:
            prosst_rhos['ProSST (additive, reproduced)'][dms_a] = pub_rho
            prosst_prs['ProSST (additive, reproduced)'][dms_a] = pub_r
            prosst_rhos['ProSST (dual-view, unmasked)'][dms_a] = pub_rho
            prosst_prs['ProSST (dual-view, unmasked)'][dms_a] = pub_r
    for pname in prosst_pg_specs:
        boot_models[pname] = pd.DataFrame({'s1': pd.Series(prosst_rhos[pname], index=assays_pg)}, index=assays_pg)
    has_cb = bool(np.isfinite(M_cb_rho).all())
    if has_cb:
        boot_models['ESM-MSR Dual-View (incl. singles)'] = pd.DataFrame(
            M_cb_rho, index=assays_pg, columns=['s1', 's2', 's3']
        )
    has_wt = bool(np.isfinite(M_wt_rho).all())
    if has_wt:
        boot_models['ESM-MSR (WT-view only)'] = pd.DataFrame(
            M_wt_rho, index=assays_pg, columns=['s1', 's2', 's3']
        )

    # Load all 5 SI ESM3 models (ESM-MSR σ=0, ESM3-small-open [indep], ESM3-small/medium/large)
    # PLUS unmasked ESM3-small-open (per_res_plddt=1, no calibration) matching Figure 3c & Table S5b
    esm3_pg_prs: dict[str, pd.Series] = {}
    esm3_pg_info: dict[str, dict] = {}
    for mname in ALL_ESM3_SI_MODELS:
        rho_s, pr_s, info = load_pgym_per_assay(mname, assays_pg)
        boot_models[mname] = pd.DataFrame({'s1': rho_s}, index=assays_pg)
        esm3_pg_prs[mname] = pr_s
        esm3_pg_info[mname] = info
        print(f"    PGym {mname}: {info['n_scored']}/{info['n_total']} assays (direct multi={info['n_multi_direct']}/{info['n_multi_total']})", flush=True)

    # Unmasked ESM3-small-open (pLDDT=1, no cal) for Table S5b matching Figure 3c
    ESM3_SO_UNMASKED_NAME = 'ESM3-small-open (unmasked)'
    _, per_seed_sig_pg = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)
    boot_models[ESM3_SO_UNMASKED_NAME] = per_seed_sig_pg[('deployed', 0.0)].reindex(assays_pg).iloc[:, :1]
    from msr_analysis import proteingym as pg_mod_local
    unm_prs = {}
    for dms_a in assays_pg:
        has_mm_a = bool(meta_df.loc[dms_a, 'has_multi']) if 'has_multi' in meta_df.columns else False
        p_c = pg_mod_local._comb_csv_path('FINAL_p0', 1, dms_a, 0.0) if has_mm_a else None
        if p_c is not None and p_c.exists():
            da_u = pd.read_csv(p_c)
            col_u = 'combined_pred' if 'combined_pred' in da_u.columns else 'wt_lora_pred'
            unm_prs[dms_a] = safe_pearson(da_u[col_u].to_numpy(float), da_u['DMS_score'].to_numpy(float))
        else:
            p_w = pg_mod_local._wt_csv_path('FINAL_p0', 1, dms_a, 0.0)
            if p_w is not None and p_w.exists():
                da_u = pd.read_csv(p_w, usecols=['wt_lora_pred', 'DMS_score'])
                unm_prs[dms_a] = safe_pearson(da_u['wt_lora_pred'].to_numpy(float), da_u['DMS_score'].to_numpy(float))
            else:
                unm_prs[dms_a] = np.nan
    esm3_pg_prs[ESM3_SO_UNMASKED_NAME] = pd.Series(unm_prs, index=assays_pg)

    from msr_analysis.proteingym import boot_pgym_categories, pgym_category_means
    all_pg_cols = tuple(PG_CATEGORIES) + ('PG avg',)
    sum_pg, reps_pg = boot_pgym_categories(
        boot_models, cats_ser, B=B_FAST, seed=123, columns=all_pg_cols, uniprots=ups_ser
    )
    sum_avg = sum_pg[sum_pg['column'] == 'PG avg'].set_index('model')
    pt_msr = float(sum_avg.loc['ESM-MSR', 'value'])
    reps_msr = reps_pg['ESM-MSR']['PG avg']

    for mname in ('ESMtherm',):
        if mname not in boot_models:
            continue
        reps_c = reps_pg[mname]['PG avg']
        rows.append({
            'section': 'ood_s5a',
            'benchmark': 'ProteinGym_heldout_176_assays',
            'dataset_key': 'proteingym',
            'subset': 'category_weighted_mean_spearman_rho',
            'resampling_unit': 'category_stratified_uniprot_x_seed',
            'model': mname,
            'value_msr': pt_msr,
            'pearson_r_msr': np.nan,
            'rmse_msr': np.nan,
            'value': float(sum_avg.loc[mname, 'value']),
            'pearson_r': np.nan,
            'rmse': np.nan,
            'p_one_sided': one_sided_p(reps_msr - reps_c),
            'n_units': int(sum_avg.loc[mname, 'n_dms']),
            'n_variants': 2367688,
            'B': B_FAST,
        })

    for pname in prosst_pg_specs:
        reps_c = reps_pg[pname]['PG avg']
        pr_ser = pd.Series(prosst_prs[pname], index=assays_pg)
        rows.append({
            'section': 'ood_s5a',
            'benchmark': 'ProteinGym_heldout_176_assays',
            'dataset_key': 'proteingym',
            'subset': 'category_weighted_mean_spearman_rho',
            'resampling_unit': 'category_stratified_uniprot_x_seed',
            'model': pname,
            'value_msr': pt_msr,
            'pearson_r_msr': np.nan,
            'rmse_msr': np.nan,
            'value': float(sum_avg.loc[pname, 'value']),
            'pearson_r': float(pgym_category_means(pr_ser, cats_ser, ups_ser)['PG avg']),
            'rmse': np.nan,
            'p_one_sided': one_sided_p(reps_msr - reps_c),
            'n_units': int(sum_avg.loc[pname, 'n_dms']),
            'n_variants': 2367688,
            'B': B_FAST,
        })

    if has_cb:
        cb_name = 'ESM-MSR Dual-View (incl. singles)'
        reps_cb = reps_pg[cb_name]['PG avg']
        cb_r_ser = pd.Series(np.nanmean(M_cb_r, axis=1), index=assays_pg)
        rows.append({
            'section': 'ood_s5a',
            'benchmark': 'ProteinGym_heldout_176_assays',
            'dataset_key': 'proteingym',
            'subset': 'category_weighted_mean_spearman_rho',
            'resampling_unit': 'category_stratified_uniprot_x_seed',
            'model': cb_name,
            'value_msr': pt_msr,
            'pearson_r_msr': np.nan,
            'rmse_msr': np.nan,
            'value': float(sum_avg.loc[cb_name, 'value']),
            'pearson_r': float(pgym_category_means(cb_r_ser, cats_ser, ups_ser)['PG avg']),
            'rmse': np.nan,
            'p_one_sided': one_sided_p(reps_msr - reps_cb),
            'n_units': int(sum_avg.loc[cb_name, 'n_dms']),
            'n_variants': 2367688,
            'B': B_FAST,
        })

    if has_wt:
        wt_name = 'ESM-MSR (WT-view only)'
        reps_wt = reps_pg[wt_name]['PG avg']
        wt_r_ser = pd.Series(np.nanmean(M_wt_r, axis=1), index=assays_pg)
        rows.append({
            'section': 'ood_s5a',
            'benchmark': 'ProteinGym_heldout_176_assays',
            'dataset_key': 'proteingym',
            'subset': 'category_weighted_mean_spearman_rho',
            'resampling_unit': 'category_stratified_uniprot_x_seed',
            'model': wt_name,
            'value_msr': pt_msr,
            'pearson_r_msr': np.nan,
            'rmse_msr': np.nan,
            'value': float(sum_avg.loc[wt_name, 'value']),
            'pearson_r': float(pgym_category_means(wt_r_ser, cats_ser, ups_ser)['PG avg']),
            'rmse': np.nan,
            'p_one_sided': one_sided_p(reps_msr - reps_wt),
            'n_units': int(sum_avg.loc[wt_name, 'n_dms']),
            'n_variants': 2367688,
            'B': B_FAST,
        })

    # Emit OOD S5a rows + per-category S5b CSV for all 5 SI ESM3 models + unmasked ESM3-small-open
    cat_rows = []
    for mname in list(ALL_ESM3_SI_MODELS) + [ESM3_SO_UNMASKED_NAME]:
        reps_c = reps_pg[mname]['PG avg']
        pr_means = pgym_category_means(esm3_pg_prs[mname], cats_ser, ups_ser)
        if mname in ALL_ESM3_SI_MODELS:
            rows.append({
                'section': 'ood_s5a',
                'benchmark': 'ProteinGym_heldout_176_assays',
                'dataset_key': 'proteingym',
                'subset': 'category_weighted_mean_spearman_rho',
                'resampling_unit': 'category_stratified_uniprot_x_seed',
                'model': mname,
                'value_msr': pt_msr,
                'pearson_r_msr': np.nan,
                'rmse_msr': np.nan,
                'value': float(sum_avg.loc[mname, 'value']),
                'pearson_r': float(pr_means['PG avg']),
                'rmse': np.nan,
                'p_one_sided': one_sided_p(reps_msr - reps_c),
                'n_units': int(esm3_pg_info[mname]['n_scored']),
                'n_variants': 2367688,
                'B': B_FAST,
            })
        for col_c in all_pg_cols:
            sub_sc = sum_pg[(sum_pg['model'] == mname) & (sum_pg['column'] == col_c)]
            rho_val = float(sub_sc['value'].iloc[0]) if len(sub_sc) else np.nan
            n_dms_c = int(sub_sc['n_dms'].iloc[0]) if len(sub_sc) else 0
            d10 = reps_pg['ESM-MSR'][col_c] - reps_pg[mname][col_c]
            p_10_vs_m = one_sided_p(d10)
            p_10_vs_m_2s = two_sided_p(d10)
            if 'ESM-MSR σ=0.5' in reps_pg:
                d05 = reps_pg['ESM-MSR σ=0.5'][col_c] - reps_pg[mname][col_c]
                p_05_vs_m = one_sided_p(d05)
                p_05_vs_m_2s = two_sided_p(d05)
            else:
                p_05_vs_m, p_05_vs_m_2s = np.nan, np.nan
            cat_rows.append({
                'model': mname,
                'category': col_c,
                'n_scored': n_dms_c,
                'rho': rho_val,
                'pearson_r': float(pr_means.get(col_c, np.nan)),
                'p_10_vs_model': p_10_vs_m,
                'p_05_vs_model': p_05_vs_m,
                'p_10_vs_model_2s': p_10_vs_m_2s,
                'p_05_vs_model_2s': p_05_vs_m_2s,
                'B': B_FAST,
            })
    # Also save ESM-MSR and ESM-MSR σ=0.5 category rows for S5b consistency
    for mref in ('ESM-MSR', 'ESM-MSR σ=0.5'):
        if mref not in reps_pg:
            continue
        for col_c in all_pg_cols:
            sub_sc = sum_pg[(sum_pg['model'] == mref) & (sum_pg['column'] == col_c)]
            rho_val = float(sub_sc['value'].iloc[0]) if len(sub_sc) else np.nan
            n_dms_c = int(sub_sc['n_dms'].iloc[0]) if len(sub_sc) else 0
            if 'ESM-MSR σ=0.5' in reps_pg and mref == 'ESM-MSR':
                d10_05 = reps_pg['ESM-MSR'][col_c] - reps_pg['ESM-MSR σ=0.5'][col_c]
                p_10_vs_05 = one_sided_p(d10_05)
                p_10_vs_05_2s = two_sided_p(d10_05)
            else:
                p_10_vs_05, p_10_vs_05_2s = np.nan, np.nan
            cat_rows.append({
                'model': mref,
                'category': col_c,
                'n_scored': n_dms_c,
                'rho': rho_val,
                'pearson_r': np.nan,
                'p_10_vs_model': p_10_vs_05,
                'p_05_vs_model': np.nan,
                'p_10_vs_model_2s': p_10_vs_05_2s,
                'p_05_vs_model_2s': np.nan,
                'B': B_FAST,
            })
    pd.DataFrame(cat_rows).to_csv(OUT_CSV.parent / '_pgym_esm3_categories.csv', index=False)
    return rows


def compute_pgym_all_models_categories(B: int | None = None) -> pd.DataFrame:
    """Compute per-category (5 functional categories + Macro Avg.) UniProt-grouped mean Spearman's rho
    and one-sided paired bootstrap p-values vs ESM-MSR for ALL 19 ProteinGym models (Table S5c)."""
    B_use = int(B if B is not None else B_FAST)
    print(f'[PGym S5c] Computing all-model 5-category ProteinGym breakdown (B={B_use})...', flush=True)
    from msr_analysis.paths import PUBLIC as _PG_PUBLIC
    from msr_analysis.proteingym import boot_pgym_categories

    meta_df, pg_dict = load_all_models_pgym(heldout=True)
    cats_ser = meta_df['category'].astype(str)
    ups_ser = meta_df['uniprot'].astype(str)
    msr_df = pg_dict['ESM-MSR']
    assays_pg = list(msr_df.index)

    boot_models: dict[str, pd.DataFrame] = {}
    # All core models from pg_dict (excluding legacy ProSST/ProSST published and legacy ESM3-small-open)
    for mname in (
        'ESM-MSR', 'ESM-MSR σ=0.5', 'SPURS', 'MutateEverything', 'ThermoMPNN',
        'GeoDDG-3D', 'ESM3ΔG', 'Rosetta', 'ESMtherm', 'ProteinMPNN',
    ):
        if mname in pg_dict:
            boot_models[mname] = pg_dict[mname].reindex(assays_pg)

    # ESM-MSR Dual-View (incl. singles) and ESM-MSR (WT-view only)
    from msr_analysis import proteingym as pg_mod_local
    M_cb_rho = np.full((len(assays_pg), 3), np.nan, dtype=float)
    M_wt_rho = np.full((len(assays_pg), 3), np.nan, dtype=float)
    for s_idx, s in enumerate((1, 2, 3)):
        pg_dir = ROOT / 'final_pgym_comb/FINAL_p0' / f's{s}'
        for a_i, assay in enumerate(assays_pg):
            if pg_dir.exists():
                f_a = pg_dir / f'{assay}.csv'
                if not f_a.exists():
                    ms = list(pg_dir.glob(f'{assay}*.csv'))
                    f_a = ms[0] if ms else None
                if f_a is not None and f_a.exists():
                    da = pd.read_csv(f_a, usecols=['DMS_score', 'combined_pred'])
                    M_cb_rho[a_i, s_idx] = safe_spearman(da['combined_pred'].to_numpy(float), da['DMS_score'].to_numpy(float))
            f_w = pg_mod_local._wt_csv_path('FINAL_p0', s, assay, 1.0)
            if f_w is not None and f_w.exists():
                dw = pd.read_csv(f_w, usecols=['DMS_score', 'wt_lora_pred'])
                M_wt_rho[a_i, s_idx] = safe_spearman(dw['wt_lora_pred'].to_numpy(float), dw['DMS_score'].to_numpy(float))
    if bool(np.isfinite(M_cb_rho).all()):
        boot_models['ESM-MSR Dual-View (incl. singles)'] = pd.DataFrame(
            M_cb_rho, index=assays_pg, columns=['s1', 's2', 's3']
        )
    if bool(np.isfinite(M_wt_rho).all()):
        boot_models['ESM-MSR (WT-view only)'] = pd.DataFrame(
            M_wt_rho, index=assays_pg, columns=['s1', 's2', 's3']
        )

    # All 5 SI ESM3 models (ESM-MSR σ=0, independent true-ZS ESM3-small-open, ESM3-small/medium/large)
    for mname in ALL_ESM3_SI_MODELS:
        rho_s, _, _ = load_pgym_per_assay(mname, assays_pg)
        boot_models[mname] = pd.DataFrame({'s1': rho_s}, index=assays_pg)

    # Three explicit ProSST scoring modes
    _pg_pub_dir = _PG_PUBLIC / 'proteingym_published'
    _pg_prosst_unm_dir = _PG_PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'proteingym_multi'
    prosst_pg_specs = (
        'ProSST (additive, published)',
        'ProSST (additive, reproduced)',
        'ProSST (dual-view, unmasked)',
    )
    prosst_rhos: dict[str, dict[str, float]] = {k: {} for k in prosst_pg_specs}
    for dms_a in assays_pg:
        p_pub = _pg_pub_dir / f'{dms_a}.csv'
        if p_pub.exists():
            dp = pd.read_csv(p_pub, usecols=['DMS_score', 'ProSST-2048'])
            pub_rho = safe_spearman(dp['ProSST-2048'].to_numpy(float), dp['DMS_score'].to_numpy(float))
        else:
            pub_rho = float(pg_dict['ProSST published'].loc[dms_a].iloc[0]) if 'ProSST published' in pg_dict else np.nan
        prosst_rhos['ProSST (additive, published)'][dms_a] = pub_rho
        p_mm = _pg_prosst_unm_dir / f'{dms_a}.csv.gz'
        if p_mm.exists():
            dm = pd.read_csv(p_mm, usecols=['DMS_score', 'wt_pred', 'comb_pred'])
            ym = dm['DMS_score'].to_numpy(float)
            prosst_rhos['ProSST (additive, reproduced)'][dms_a] = safe_spearman(dm['wt_pred'].to_numpy(float), ym)
            prosst_rhos['ProSST (dual-view, unmasked)'][dms_a] = safe_spearman(dm['comb_pred'].to_numpy(float), ym)
        else:
            prosst_rhos['ProSST (additive, reproduced)'][dms_a] = pub_rho
            prosst_rhos['ProSST (dual-view, unmasked)'][dms_a] = pub_rho
    for pname in prosst_pg_specs:
        boot_models[pname] = pd.DataFrame({'s1': pd.Series(prosst_rhos[pname], index=assays_pg)}, index=assays_pg)

    all_pg_cols = tuple(PG_CATEGORIES) + ('PG avg',)
    sum_pg, reps_pg = boot_pgym_categories(
        boot_models, cats_ser, B=B_use, seed=123, columns=all_pg_cols, uniprots=ups_ser
    )

    out_rows: list[dict] = []
    for mname in boot_models:
        for col_c in all_pg_cols:
            sub_sc = sum_pg[(sum_pg['model'] == mname) & (sum_pg['column'] == col_c)]
            rho_val = float(sub_sc['value'].iloc[0]) if len(sub_sc) else np.nan
            n_dms_c = int(sub_sc['n_dms'].iloc[0]) if len(sub_sc) else 0
            p_val = np.nan if mname == 'ESM-MSR' else one_sided_p(reps_pg['ESM-MSR'][col_c] - reps_pg[mname][col_c])
            out_rows.append({
                'model': mname,
                'category': col_c,
                'value': rho_val,
                'p_one_sided': p_val,
                'n_dms': n_dms_c,
                'B': B_use,
            })
    out_df = pd.DataFrame(out_rows)
    out_path = OUT_CSV.parent / '_pgym_all_models_categories.csv'
    out_df.to_csv(out_path, index=False)
    print(f'Saved {len(out_df)} rows ({out_df["model"].nunique()} models x {out_df["category"].nunique()} cols) to {out_path}', flush=True)
    return out_df


def compute_mgnify_rocklin_extras() -> list[dict]:
    print('[5/7] Computing extra models (ESMtherm, IFUM) for Held-Out MGnify & Rocklin (per-WT scaffold x seed)...')
    from msr_analysis.stats import boot_domain_seeds
    rows: list[dict] = []
    for ds_name, bm_key, cfg, seed in (
        ('MGnify', 'MGnify_heldout_per_wt', dict(run='all', src='mgnify'), 77),
        ('Rocklin designs', 'Rocklin_designs_heldout_per_wt', dict(run='rdenovo', src='rocklin_denovo'), 78),
    ):
        d_df, preds_mg = p04._prepare_heldout_models(cfg)
        code, uniq = pd.factorize(d_df['code_wt'])
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        y_mg = d_df['y'].to_numpy(float)
        cnt = np.bincount(code, minlength=n_uniq)
        big = cnt >= p04.MIN_VARIANTS
        n_big = int(big.sum())
        big_mask = np.isin(code, np.flatnonzero(big))
        n_big_var = int(big_mask.sum())

        scaf_counts = np.random.default_rng(3).multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B_FAST).astype(float)
        seed_w = np.random.default_rng(17).multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0

        pt_wt, rep_wt, raw_p = {}, {}, {}
        for mn in ('ESM-MSR', 'ESMtherm', 'IFUM'):
            if mn not in preds_mg:
                continue
            P_raw = preds_mg[mn][1]
            V = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, p, y_mg)[big] for p in P_raw])
            ok = np.isfinite(V).all(axis=1)
            if not ok.any():
                continue
            V_use = np.where(ok[:, None], V, np.nan)
            _, reps_s = boot_domain_seeds(V_use, B=B_FAST, counts=scaf_counts, seed_weights={3: seed_w} if V.shape[1] > 1 else None)
            pt_wt[mn] = float(np.nanmean(np.nanmean(V_use, axis=0)))
            rep_wt[mn] = reps_s
            raw_p[mn] = P_raw
        if 'ESM-MSR' not in pt_wt:
            continue
        for mn in ('ESMtherm', 'IFUM'):
            if mn not in pt_wt:
                continue
            P_c = raw_p[mn]
            rows.append({
                'section': 'ood_s5a',
                'benchmark': bm_key,
                'dataset_key': cfg['src'],
                'subset': 'per_wt_mean_spearman_rho',
                'resampling_unit': 'scaffold_x_seed',
                'model': mn,
                'value_msr': pt_wt['ESM-MSR'],
                'pearson_r_msr': np.nan,
                'rmse_msr': np.nan,
                'value': pt_wt[mn],
                'pearson_r': float(np.mean([safe_pearson(p[big_mask], y_mg[big_mask]) for p in P_c])),
                'rmse': float(np.mean([safe_rmse(p[big_mask], y_mg[big_mask]) for p in P_c])),
                'p_one_sided': one_sided_p(rep_wt['ESM-MSR'] - rep_wt[mn]),
                'n_units': n_big,
                'n_variants': n_big_var,
                'B': B_FAST,
            })
    return rows


def compute_thermo_rmse_dualview_extras() -> list[dict]:
    print('[6/7] Computing Dual-View, ESM-MSR (sigma=0), and ESM3 family raw RMSE + Ssym antisymmetry for Table S4c...')
    from msr_analysis.paths import TASKS
    rows: list[dict] = []
    bms = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'ptmul']
    for idx_b, ds in enumerate(bms):
        fr = load_frame(ds)
        _inject_si_esm3_models(fr, ds, apply_tobit_to_s0=False)
        sp = fr.spine
        y = sp['y'].to_numpy(float)
        is_multi = ds in ('ptmul', 'ptmuld')
        msr_ref = np.atleast_2d(fr.preds['msrp0:comb' if is_multi else 'msrp0:wt'])
        cands: list[tuple[str, np.ndarray]] = [
            ('ESM-MSR Dual-View (incl. singles)', np.atleast_2d(fr.preds['msrp0:comb'])),
            ('ESM-MSR (WT-view only)', np.atleast_2d(fr.preds['msrp0:wt'])),
        ]
        hd = 'comb' if is_multi else 'wt'
        for mname, kbase in _SI_ESM3_KEY_MAP.items():
            k = f'{kbase}:{hd}'
            if k in fr.preds:
                cands.append((mname, np.atleast_2d(fr.preds[k])))

        ok = np.isfinite(y) & np.isfinite(msr_ref).all(axis=0)
        for _, carr in cands:
            ok &= np.isfinite(carr).all(axis=0)
        yv = y[ok]
        msr_ok = msr_ref[:, ok]
        n_ok = int(ok.sum())
        rm_msr = float(np.mean([safe_rmse(msr_ok[s], yv) for s in range(msr_ok.shape[0])]))

        rng = np.random.default_rng(6000 + idx_b)
        se_msr = (msr_ok - yv[None, :]) ** 2
        sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0
        m_w = rng.multinomial(n_ok, np.full(n_ok, 1.0 / n_ok), size=B_FAST).astype(float) / n_ok
        r_m = np.sqrt(m_w @ se_msr.T)
        rep_msr = np.sum(r_m * sw3, axis=1) if msr_ok.shape[0] == 3 else r_m[:, 0]

        for cname, carr in cands:
            c_ok = carr[:, ok]
            rm_c = float(np.mean([safe_rmse(c_ok[s], yv) for s in range(c_ok.shape[0])]))
            if (cname == 'ESM-MSR Dual-View (incl. singles)' and is_multi) or (cname == 'ESM-MSR (WT-view only)' and not is_multi):
                p_val = np.nan
            else:
                se_c = (c_ok - yv[None, :]) ** 2
                r_c = np.sqrt(m_w @ se_c.T)
                rep_c = np.sum(r_c * sw3, axis=1) if c_ok.shape[0] == 3 else r_c[:, 0]
                p_val = one_sided_p(rep_c - rep_msr)
            rows.append({
                'section': 'thermo_rmse_s4c_extra',
                'benchmark': ds,
                'dataset_key': ds,
                'subset': 'rmse_raw',
                'resampling_unit': 'mutation_x_seed',
                'model': cname,
                'value_msr': rm_msr,
                'pearson_r_msr': np.nan,
                'rmse_msr': rm_msr,
                'value': rm_c,
                'pearson_r': np.nan,
                'rmse': rm_c,
                'p_one_sided': p_val,
                'n_units': n_ok,
                'n_variants': n_ok,
                'B': B_FAST,
            })

    # Ssym 342 direct-reverse pair antisymmetry & bias for all 5 SI ESM3 models
    fr_ss = load_frame('ssym')
    _inject_si_esm3_models(fr_ss, 'ssym', apply_tobit_to_s0=False)
    sp_ss = fr_ss.spine
    t_ss = pd.read_csv(TASKS / 'ssym.csv.gz')
    d_df = t_ss[t_ss['index'] < 342].set_index('index').sort_index()
    r_df = t_ss[t_ss['index'] >= 342].assign(pair_idx=lambda x: x['index'] - 342).set_index('pair_idx').sort_index()
    id2i = {int(rid): i for i, rid in enumerate(sp_ss['row_id'].to_numpy())}
    i_dir = np.array([id2i[int(rid)] for rid in d_df['row_id']], dtype=int)
    i_rev = np.array([id2i[int(rid)] for rid in r_df['row_id']], dtype=int)
    y_all = np.concatenate([sp_ss['y'].to_numpy(float)[i_dir], sp_ss['y'].to_numpy(float)[i_rev]])
    n_pairs = len(i_dir)
    rng_ss = np.random.default_rng(20260)
    pair_w = rng_ss.multinomial(n_pairs, np.full(n_pairs, 1.0 / n_pairs), size=B_FAST).astype(float)
    seed_w3 = rng_ss.multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0

    def _w_pearson(x: np.ndarray, yv: np.ndarray, w: np.ndarray) -> np.ndarray:
        ws = w.sum(axis=1, keepdims=True)
        mx = (w @ x)[:, None] / ws
        my = (w @ yv)[:, None] / ws
        dx = x[None, :] - mx
        dy = yv[None, :] - my
        cov = np.sum(w * dx * dy, axis=1)
        vx = np.sum(w * dx * dx, axis=1)
        vy = np.sum(w * dy * dy, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return cov / np.sqrt(vx * vy)

    def _ssym_stats(P: np.ndarray):
        P2 = np.atleast_2d(np.asarray(P, dtype=float))
        ns = P2.shape[0]
        r_pts, b_pts, pr_pts, rm_pts = [], [], [], []
        r_rep = np.zeros((B_FAST, ns), dtype=float)
        b_rep = np.zeros((B_FAST, ns), dtype=float)
        for s in range(ns):
            pd_s = P2[s, i_dir]
            pr_s = P2[s, i_rev]
            r_pts.append(safe_pearson(pd_s, pr_s))
            b_pts.append(abs(float(np.mean(0.5 * (pd_s + pr_s)))))
            p_all = np.concatenate([pd_s, pr_s])
            pr_pts.append(safe_pearson(p_all, y_all))
            rm_pts.append(safe_rmse(p_all, y_all))
            r_rep[:, s] = _w_pearson(pd_s, pr_s, pair_w)
            b_rep[:, s] = np.abs((pair_w @ (0.5 * (pd_s + pr_s))) / pair_w.sum(axis=1))
        r_b = np.sum(r_rep * seed_w3, axis=1) if ns == 3 else r_rep[:, 0]
        b_b = np.sum(b_rep * seed_w3, axis=1) if ns == 3 else b_rep[:, 0]
        return float(np.mean(r_pts)), float(np.mean(b_pts)), float(np.mean(pr_pts)), float(np.mean(rm_pts)), r_b, b_b

    r_msr, b_msr, pr_msr, rm_msr, r_rep_msr, b_rep_msr = _ssym_stats(fr_ss.preds['msrp0:comb'])
    ssym_cands = [
        (MSR_S0_NAME, 'si_msr_s0:comb'),
        (f'{MSR_S0_NAME} WT-view', 'si_msr_s0:wt'),
        (ESM3_SO_NAME, 'si_esm3_so:comb'),
        (f'{ESM3_SO_NAME} WT-view', 'si_esm3_so:wt'),
        (ESM3_S_NAME, 'si_esm3s:wt'),
        (ESM3_M_NAME, 'si_esm3m:wt'),
        (ESM3_L_NAME, 'si_esm3l:wt'),
    ]
    for cname, k in ssym_cands:
        if k not in fr_ss.preds:
            continue
        rc, bc, prc, rmc, r_rep_c, b_rep_c = _ssym_stats(fr_ss.preds[k])
        # Lower (more negative) r_dir_rev is better; lower abs bias is better
        p_r = one_sided_p(r_rep_c - r_rep_msr)
        p_b = one_sided_p(b_rep_c - b_rep_msr)
        for sub_m, v_c, v_m, p_v in (
            ('antisymmetry_r_dir_rev', rc, r_msr, p_r),
            ('abs_bias_delta', bc, b_msr, p_b),
        ):
            rows.append({
                'section': 'ssym_s4c_extra',
                'benchmark': 'Ssym_342_pairs',
                'dataset_key': 'ssym',
                'subset': sub_m,
                'resampling_unit': 'mutation_pair_x_seed',
                'model': cname,
                'value_msr': v_m,
                'pearson_r_msr': pr_msr,
                'rmse_msr': rm_msr,
                'value': v_c,
                'pearson_r': prc,
                'rmse': rmc,
                'p_one_sided': p_v,
                'n_units': n_pairs,
                'n_variants': 2 * n_pairs,
                'B': B_FAST,
            })
    return rows


def compute_s6_dualview_extras() -> list[dict]:
    print('[7/7] Computing Dual-View, unlinked, ESM-MSR (sigma=0), and ESM3 family for Tables S6a & S6b...')
    from msr_analysis import screening as scr_core
    from pipelines import p09_screening as p09
    from pipelines._tsu_common import ndcg96_rectified, per_library

    rows: list[dict] = []
    DV_NAME = 'ESM-MSR Dual-View (incl. singles)'

    def _boot_dom_pair(arr_msr: np.ndarray, arr_c: np.ndarray, higher_is_better: bool, seed: int) -> tuple[float, float, float]:
        n_d = arr_msr.shape[0]
        rng = np.random.default_rng(seed)
        gw = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=B_FAST).astype(float) / n_d
        sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0
        rm = np.einsum('bd,ds,bs->b', gw, arr_msr, sw3) if arr_msr.shape[1] == 3 else (gw @ arr_msr.mean(axis=1))
        rc = np.einsum('bd,ds,bs->b', gw, arr_c, sw3) if arr_c.shape[1] == 3 else (gw @ arr_c.mean(axis=1))
        diff = (rm - rc) if higher_is_better else (rc - rm)
        return float(np.mean(arr_msr)), float(np.mean(arr_c)), one_sided_p(diff)

    # --- 1. Table S6a top: MegaScale Rectified NDCG@96 (Overall / Singles / Doubles) ---
    fr, _ = load_tsu_test_frame('capped')
    _inject_si_esm3_models(fr, 'tsuboyama_capped_test', apply_tobit_to_s0=True)
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    dg = sp['dG_wt'].to_numpy(float)
    n1 = (sp['n_mut'].to_numpy(int) == 1)
    n2 = (sp['n_mut'].to_numpy(int) == 2)
    fr.preds['msrp0:dep'] = np.where(n1[None, :], fr.preds['msrp0:wt'], fr.preds['msrp0:comb'])
    fr.preds['msrp0:dep_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0:dep']) - dg[None, :]
    fr.preds['msrp0:wt_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0:wt']) - dg[None, :]
    fr.preds['msrp0:comb_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0:comb']) - dg[None, :]

    for idx_s, (sub_tag, mask_s, msr_k, un_k, esm3_sub) in enumerate([
        ('overall', use, 'msrp0:dep_lk', 'msrp0:dep', 'dep'),
        ('singles', use & n1, 'msrp0:wt_lk', 'msrp0:wt', 'wt'),
        ('doubles', use & n2, 'msrp0:comb_lk', 'msrp0:comb', 'comb'),
    ]):
        df_m = per_library(fr, msr_k, mask_s, ndcg96_rectified, MIN_N)
        ndcg_cands = [
            ('ESM-MSR (unlinked)', un_k),
            (DV_NAME, 'msrp0:comb_lk'),
            ('ESM-MSR (WT-view only)', 'msrp0:wt_lk'),
        ] + [(mn, f'{kb}:{esm3_sub}') for mn, kb in _SI_ESM3_KEY_MAP.items() if f'{kb}:{esm3_sub}' in fr.preds]
        for c_idx, (cname, ckey) in enumerate(ndcg_cands):
            df_d = per_library(fr, ckey, mask_s, ndcg96_rectified, MIN_N)
            common = sorted(set(df_m.index) & set(df_d.index))
            am = df_m.reindex(common).to_numpy(float)
            ad = df_d.reindex(common).to_numpy(float)
            pt_m, pt_d, p_v = _boot_dom_pair(am, ad, True, seed=7110 + idx_s * 20 + c_idx)
            if (cname == DV_NAME and sub_tag == 'doubles') or (cname == 'ESM-MSR (WT-view only)' and sub_tag == 'singles'):
                p_v = np.nan
            rows.append({
                'section': 'ndcg96_s6a',
                'benchmark': 'MegaScale_capped_test',
                'dataset_key': 'tsu_capped_test',
                'subset': f'ndcg96_rectified_{sub_tag}',
                'resampling_unit': 'domain_cluster_x_seed',
                'model': cname,
                'value_msr': pt_m,
                'pearson_r_msr': np.nan,
                'rmse_msr': np.nan,
                'value': pt_d,
                'pearson_r': np.nan,
                'rmse': np.nan,
                'p_one_sided': p_v,
                'n_units': len(common),
                'n_variants': int((mask_s & np.isfinite(sp['y'].to_numpy(float))).sum()),
                'B': B_FAST,
            })

    # --- 2. Table S6a bottom: Property Gain @ k=96 (Total + 4 ASA x hydrophobicity quadrants) ---
    feat = p09._load_tsu_features(sp['id'].tolist())
    asa = feat['rel_ASA'].to_numpy()
    dh = feat['d_hydrophobicity'].to_numpy()
    single = use & n1
    pool = single & np.isfinite(asa) & np.isfinite(dh)
    cat = np.nan_to_num(np.asarray(2 * (dh > 0) + (asa > 0.5), float)).astype(int)
    group_arr = sp['group'].to_numpy()
    libs = sorted(np.unique(group_arr[single]))
    dom_idx = [d for d in (np.flatnonzero(pool & (group_arr == lib)) for lib in libs) if len(d)]
    y_arr = sp['y'].to_numpy(float)
    pg_specs = [
        {'name': 'ESM-MSR', 'key': 'msrp0:wt_lk'},
        {'name': 'ESM-MSR (unlinked)', 'key': 'msrp0:wt'},
        {'name': DV_NAME, 'key': 'msrp0:comb_lk'},
    ] + [{'name': mn, 'key': f'{kb}:wt'} for mn, kb in _SI_ESM3_KEY_MAP.items() if f'{kb}:wt' in fr.preds]
    st_pg = p09._model_cat_stats(
        fr, pg_specs, y_arr, cat, len(p09.ASA_HYDRO_LABELS), dom_idx, 96, positive_only=False,
    )
    G_wt = st_pg['ESM-MSR'][0]  # (3, n_dom, 4)
    for sp_i, spc in enumerate(pg_specs[1:]):
        cname = spc['name']
        G_cb = st_pg[cname][0]
        for c_i, c_lbl in list(enumerate(p09.ASA_HYDRO_LABELS)) + [(-1, 'Total rectified gain @ k=96 (sum over 4 quadrants)')]:
            am = (G_wt.sum(axis=2) if c_i == -1 else G_wt[:, :, c_i]).T
            ad = (G_cb.sum(axis=2) if c_i == -1 else G_cb[:, :, c_i]).T
            pt_m, pt_d, p_v = _boot_dom_pair(am, ad, True, seed=7200 + sp_i * 10 + c_i + 2)
            rows.append({
                'section': 'property_gain_s6a',
                'benchmark': 'MegaScale_capped_test_singles_k96',
                'dataset_key': 'tsu_capped_test',
                'subset': c_lbl,
                'resampling_unit': 'domain_cluster_x_seed',
                'model': cname,
                'value_msr': pt_m,
                'pearson_r_msr': np.nan,
                'rmse_msr': np.nan,
                'value': pt_d,
                'pearson_r': np.nan,
                'rmse': np.nan,
                'p_one_sided': p_v,
                'n_units': len(dom_idx),
                'n_variants': int(pool.sum()),
                'B': B_FAST,
            })

    # --- 3. Table S6b: All 4 Practical Library Screening Benchmarks ---
    def _screen_models_rows(
        bm_key: str, ds_key: str, fr_s: Frame, keep_mask: np.ndarray, tau: float,
        ks_list: list[int], metrics_spec: list[tuple[str, str, bool]], unit_name: str,
        has_rmse: bool, seed_base: int, msr_key: str, cand_keys: list[tuple[str, str]],
        collapse_map: dict[str, str] | None = None,
    ) -> list[dict]:
        sp_s = fr_s.spine
        wt_p = np.atleast_2d(fr_s.preds[msr_key])
        out_r = []
        for c_idx, (cname, ckey) in enumerate(cand_keys):
            if ckey not in fr_s.preds:
                continue
            cb_p = np.atleast_2d(fr_s.preds[ckey])
            ok = sp_s['use'].to_numpy(bool) & keep_mask & np.isfinite(wt_p).all(axis=0) & np.isfinite(cb_p).all(axis=0)
            if ok.sum() < MIN_N:
                continue
            y_ok = sp_s['y'].to_numpy(float)[ok]
            g_ok = sp_s['group'].to_numpy()[ok]
            y_corr = (-y_ok) if bm_key.startswith('Figure4d_PGym') else y_ok
            grp_rs, grp_rms = [], []
            for grp in sorted(np.unique(g_ok)):
                mg = (g_ok == grp)
                if mg.sum() >= MIN_N:
                    grp_rs.append(float(np.mean([safe_pearson(cb_p[s, ok][mg], y_corr[mg]) for s in range(cb_p.shape[0])])))
                    if has_rmse:
                        grp_rms.append(float(np.mean([safe_rmse(cb_p[s, ok][mg], y_corr[mg]) for s in range(cb_p.shape[0])])))
            r_cb_pool = float(np.nanmean(grp_rs)) if grp_rs else np.nan
            rm_cb_pool = float(np.nanmean(grp_rms)) if (has_rmse and grp_rms) else np.nan
            for K in ks_list:
                tabs_wt = [scr_core.per_protein_table(g_ok, wt_p[s, ok], y_ok, K, tau).set_index('group') for s in range(wt_p.shape[0])]
                tabs_cb = [scr_core.per_protein_table(g_ok, cb_p[s, ok], y_ok, K, tau).set_index('group') for s in range(cb_p.shape[0])]
                g_comm = sorted(set.intersection(*(set(t.index) for t in tabs_wt + tabs_cb)))
                for col_k, met_lbl, hib in metrics_spec:
                    am = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_wt])
                    ad = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_cb])
                    fin = np.isfinite(am).all(axis=1) & np.isfinite(ad).all(axis=1)
                    g_fin = [g for g, v in zip(g_comm, fin) if v]
                    am, ad = am[fin], ad[fin]
                    if collapse_map is not None and g_fin:
                        u_order: list[str] = []
                        u_idx: dict[str, list[int]] = {}
                        for gi, gn in enumerate(g_fin):
                            u = collapse_map.get(str(gn), str(gn))
                            if u not in u_idx:
                                u_order.append(u)
                                u_idx[u] = []
                            u_idx[u].append(gi)
                        am = np.vstack([np.nanmean(am[u_idx[u]], axis=0) for u in u_order])
                        ad = np.vstack([np.nanmean(ad[u_idx[u]], axis=0) for u in u_order])
                    pt_m, pt_d, p_v = _boot_dom_pair(am, ad, hib, seed=seed_base + c_idx * 100 + K)
                    out_r.append({
                        'section': 'screening_s6b_extra',
                        'benchmark': bm_key,
                        'dataset_key': ds_key,
                        'subset': f'{met_lbl}@K={K}',
                        'resampling_unit': unit_name,
                        'model': cname,
                        'value_msr': pt_m,
                        'pearson_r_msr': np.nan,
                        'rmse_msr': np.nan,
                        'value': pt_d,
                        'pearson_r': r_cb_pool,
                        'rmse': rm_cb_pool,
                        'p_one_sided': p_v,
                        'n_units': int(am.shape[0]),
                        'n_variants': int(ok.sum()),
                        'B': B_FAST,
                    })
        return out_r

    # 3a. MegaScale Singles (no-Cys)
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp['mut']], dtype=bool)
    mega_s6b_cands = [(DV_NAME, 'msrp0:comb_lk')] + [(mn, f'{kb}:wt') for mn, kb in _SI_ESM3_KEY_MAP.items()]
    rows.extend(_screen_models_rows(
        'Figure4b_MegaScale_singles_nocys', 'tsu_capped_test', fr, n1 & (~to_cys), 0.5,
        [1, 10, 50], [('hit', 'hit_rate_gt_0.5', True), ('rec', 'P_at_least_one_hit', True)],
        'domain_cluster_x_seed', True, 7300, 'msrp0:wt_lk', mega_s6b_cands,
    ))

    # 3b. Domainome Held-Out (436 domains)
    fr_dom = load_frame('domainome')
    _inject_si_esm3_models(fr_dom, 'domainome', apply_tobit_to_s0=False)
    hom_dom = heldout_excluded('domainome')
    keep_d = (~fr_dom.spine['group'].astype(str).isin(hom_dom).to_numpy()) & (fr_dom.spine['n_mut'].to_numpy(int) == 1)
    dom_s6b_cands = [(DV_NAME, 'msrp0:comb')] + [(mn, f'{kb}:wt') for mn, kb in _SI_ESM3_KEY_MAP.items()]
    rows.extend(_screen_models_rows(
        'Figure4c_Domainome_heldout_singles', 'domainome_heldout', fr_dom, keep_d, 0.0,
        [1, 10, 50], [('hit', 'hit_rate_gt_WT', True), ('rec', 'P_at_least_one_hit', True)],
        'domain_cluster_x_seed', True, 7400, 'msrp0:wt', dom_s6b_cands,
    ))

    # 3c/d. ProteinGym Activity (38 assays & 16 enzymes)
    pg_fr, pg_info = p09.load_pg_activity_assays()
    pg_sp = pg_fr.spine
    cb_pg = np.full((3, len(pg_sp)), np.nan, dtype=float)
    grp_series = pg_sp['group'].astype(str).to_numpy()
    mut_series = pg_sp['mut'].astype(str).to_numpy()
    assays_act = sorted(pg_info.index)
    for assay in assays_act:
        idx_a = np.flatnonzero(grp_series == assay)
        if len(idx_a) == 0:
            continue
        m_a = mut_series[idx_a]
        for s_i, s in enumerate((1, 2, 3)):
            pg_dir = ROOT / 'final_pgym_comb/FINAL_p0' / f's{s}'
            f_a = pg_dir / f'{assay}.csv'
            if not f_a.exists():
                ms = list(pg_dir.glob(f'{assay}*.csv'))
                f_a = ms[0] if ms else None
            if f_a is not None and f_a.exists():
                da = pd.read_csv(f_a, usecols=['mutant', 'combined_pred'])
                lut = dict(zip(da['mutant'].astype(str), da['combined_pred'].to_numpy(float)))
                cb_pg[s_i, idx_a] = np.array([lut.get(m, np.nan) for m in m_a], dtype=float)
    pg_fr.preds['msrp0:comb'] = cb_pg
    for mname, kbase in _SI_ESM3_KEY_MAP.items():
        pg_fr.preds[f'{kbase}:wt'] = load_pgym_activity_variants(mname, pg_sp, assays_act)

    pg_s6b_cands = [(DV_NAME, 'msrp0:comb')] + [(mn, f'{kb}:wt') for mn, kb in _SI_ESM3_KEY_MAP.items()]
    pg_ref_up = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)['uniprot'].astype(str).to_dict()
    for set_tag, gs, sb in (
        ('Figure4d_PGym_Activity_all_38', set(pg_info.index), 7500),
        ('Figure4d_PGym_Activity_enzymes_16', p09.PG_ENZYME, 7600),
    ):
        g_list = [d for d in pg_info.index if d in gs]
        lf = p09._label_frame(pg_fr, g_list, 'z_sd', -1, 'use_wt')
        rows.extend(_screen_models_rows(
            set_tag, 'proteingym_heldout', lf, np.ones(len(lf.spine), dtype=bool), 0.5,
            [1, 10, 20, 50, 100], [('hit', 'harm_rate_lt_WT_minus_0.5SD', False)],
            'uniprot_x_seed', False, sb, 'msrp0:wt', pg_s6b_cands, collapse_map=pg_ref_up,
        ))
    return rows


def main() -> None:
    global B_FAST, B_MGNIFY
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (use 10000 for final publication)')
    ap.add_argument('--only', type=str, default='', choices=('', 'pgym_cats'),
                    help='Run only a single helper target without regenerating all CSVs')
    args = ap.parse_args()
    B_FAST = int(args.B)
    B_MGNIFY = int(args.B)
    if args.only == 'pgym_cats':
        compute_pgym_all_models_categories(B=B_FAST)
        return
    all_rows: list[dict] = []
    all_rows.extend(compute_thermostability_extras())
    all_rows.extend(compute_megascale_extras())
    all_rows.extend(compute_epistasis_extras())
    all_rows.extend(compute_domainome_and_pgym_extras())
    compute_pgym_all_models_categories(B=B_FAST)
    all_rows.extend(compute_mgnify_rocklin_extras())
    all_rows.extend(compute_thermo_rmse_dualview_extras())
    all_rows.extend(compute_s6_dualview_extras())

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nSaved {len(df)} extra model rows to {OUT_CSV}')
    print(df.groupby(['section', 'benchmark'])['model'].nunique().to_string())


if __name__ == '__main__':
    main()

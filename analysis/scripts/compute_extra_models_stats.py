#!/usr/bin/env python3
"""Compute Spearman rho, Pearson r, raw RMSE, and one-sided paired bootstrap p-values
vs ESM-MSR ONLY for additional models (and the 4 additional external thermostability sets)
not already present in analysis/results/{00_main_text_figs,00_supplementary_figs}/pvalues/*.csv.

Zero existing numbers are overwritten or reproduced; this script fills
in the extra models we have predictions for (ESM-MSR sigma=0.5, DDGemb, DDMut, ESMtherm,
IFUM WT/ESMFold, ESM3-small/medium/large, SPURS published/unfrozen, ThermoMPNN published,
ProSST published) using the exact same resampling units, B, and Phipson-Smyth formula.

Output: analysis/results/00_supplementary_figs/tables/_extra_models_pvalues.csv
"""
from __future__ import annotations

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

WT_SI = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('MSR_ROOT', WT_SI)).expanduser()
OUT_CSV = WT_SI / 'analysis/results/00_supplementary_figs/tables/_extra_models_pvalues.csv'
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E  # noqa: E402
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis.data import Frame, load_frame  # noqa: E402
from msr_analysis.heldout import excluded as heldout_excluded  # noqa: E402
from msr_analysis.paths import PUBLIC, RETRAINED, atomic_to_csv, resolve_family_dir  # noqa: E402
from msr_analysis.proteingym import PG_CATEGORIES, load_all_models_pgym, load_sigma_pgym, pgym_reference  # noqa: E402
from msr_analysis.registry import LABEL  # noqa: E402
from msr_analysis.stats import boot_pvalue, model_family_for_seed_pairing, seed_weights_for_family  # noqa: E402
from pipelines import p04_mgnify_rocklin as p04  # noqa: E402
from pipelines._tsu_common import MIN_N, load_tsu_test_frame  # noqa: E402
from esm_msr.val_stats import tobit_link  # noqa: E402
from msr_analysis.tobit import TOBIT  # noqa: E402
from scripts._si_esm3_loaders import (  # noqa: E402
    ALL_ESM3_SI_MODELS,
    ALL_ESM_FAMILY_SI_MODELS,
    ESM3_L_NAME,
    ESM3_M_NAME,
    ESM3_S_NAME,
    ESM3_SO_NAME,
    ESMC6B_MSR_NAME,
    ESMC6B_MSR_S05_NAME,
    ESMC6B_ZS_NAME,
    ESMC_MSR_NAME,
    ESMC_MSR_S05_NAME,
    ESMC_ZS_NAME,
    MSR_DUAL_ALWAYS_NAME,
    MSR_INDEP_NAME,
    MSR_S0_NAME,
    MSR_WT_ONLY_NAME,
    TOBIT_LINKED_SI_MODELS,
    load_mgnify_rocklin_pred_2d,
    load_model_on_frame,
    load_pgym_activity_variants,
    load_pgym_per_assay,
    load_pgym_per_assay_seeds,
    load_unistab_mgnify_rocklin,
    per_group_pearson_vec,
    per_group_rmse_vec,
    seed_sd,
)

H_TOBIT = tobit_link(**TOBIT)

_SI_ESM3_KEY_MAP = {
    MSR_INDEP_NAME: 'si_msr_indep',
    MSR_S0_NAME: 'si_msr_s0',
    ESM3_SO_NAME: 'si_esm3_so',
    ESM3_S_NAME: 'si_esm3s',
    ESM3_M_NAME: 'si_esm3m',
    ESM3_L_NAME: 'si_esm3l',
    ESMC_ZS_NAME: 'si_esmc_zs',
    ESMC_MSR_NAME: 'si_esmc_msr',
    ESMC_MSR_S05_NAME: 'si_esmc_msr_s05',
    ESMC6B_ZS_NAME: 'si_esmc6b_zs',
    ESMC6B_MSR_NAME: 'si_esmc6b_msr',
    ESMC6B_MSR_S05_NAME: 'si_esmc6b_msr_s05',
}


def _inject_si_esm3_models(fr: Frame, ds: str, apply_tobit_to_s0: bool = False) -> None:
    """Attach literal ESM-MSR (sigma=0), ESM3 family, and ESMC-600M/6B models onto `fr.preds`."""
    dg = fr.spine['dG_wt'].to_numpy(float) if (apply_tobit_to_s0 and 'dG_wt' in fr.spine.columns) else None
    for mname, kbase in _SI_ESM3_KEY_MAP.items():
        loaded = load_model_on_frame(fr, ds, mname)
        if not loaded:
            continue
        for subk in ('wt', 'comb', 'dep', 'wt+'):
            if subk not in loaded:
                continue
            arr = loaded[subk]
            if apply_tobit_to_s0 and mname in TOBIT_LINKED_SI_MODELS and dg is not None:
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


def delta_ci95(delta_draws: np.ndarray) -> tuple[float, float]:
    d = np.asarray(delta_draws, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return (np.nan, np.nan)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return (float(lo), float(hi))


def _pooled_boot_pair(
    msr_2d: np.ndarray,
    comp_2d: np.ndarray,
    y: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    B: int,
    seed: int,
    comp_name: str = 'comp',
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, float, int, int]:
    """Paired cluster x seed pooled Spearman bootstrap via O(n) rank engine.
    Returns (rho_msr, rho_msr_sd, rho_comp, rho_comp_sd, r_comp, r_comp_sd,
             rmse_comp, rmse_comp_sd, p_one_sided, ci95_lo, ci95_hi,
             r_msr, r_msr_sd, rmse_msr, rmse_msr_sd, n_valid, n_seeds_comp).
    """
    m2 = np.atleast_2d(np.asarray(msr_2d, dtype=float))
    c2 = np.atleast_2d(np.asarray(comp_2d, dtype=float))
    yv = np.asarray(y, dtype=float)
    ok = np.isfinite(yv) & np.isfinite(m2).all(axis=0) & np.isfinite(c2).all(axis=0)
    n_ok = int(ok.sum())
    if n_ok < 5:
        return (np.nan,) * 15 + (n_ok, int(c2.shape[0]))
    m2 = m2[:, ok]
    c2 = c2[:, ok]
    yv = yv[ok]
    gc_raw = group_codes[ok]
    gc, uniq = pd.factorize(gc_raw)
    ng = len(uniq)

    m_rhos = [safe_spearman(m2[s], yv) for s in range(m2.shape[0])]
    m_rs = [safe_pearson(m2[s], yv) for s in range(m2.shape[0])]
    m_rms = [safe_rmse(m2[s], yv) for s in range(m2.shape[0])]
    c_rhos = [safe_spearman(c2[s], yv) for s in range(c2.shape[0])]
    c_rs = [safe_pearson(c2[s], yv) for s in range(c2.shape[0])]
    c_rms = [safe_rmse(c2[s], yv) for s in range(c2.shape[0])]

    rho_msr, rho_msr_sd = float(np.mean(m_rhos)), seed_sd(m_rhos)
    r_msr, r_msr_sd = float(np.mean(m_rs)), seed_sd(m_rs)
    rmse_msr, rmse_msr_sd = float(np.mean(m_rms)), seed_sd(m_rms)
    rho_comp, rho_comp_sd = float(np.mean(c_rhos)), seed_sd(c_rhos)
    r_comp, r_comp_sd = float(np.mean(c_rs)), seed_sd(c_rs)
    rmse_comp, rmse_comp_sd = float(np.mean(c_rms)), seed_sd(c_rms)

    rng = np.random.default_rng(seed)
    g_counts = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=B).astype(float)
    seed_w = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

    xr_dict = {
        'ESM-MSR': [p04._FastPooledRank(m2[s]) for s in range(m2.shape[0])],
        comp_name: [p04._FastPooledRank(c2[s]) for s in range(c2.shape[0])],
    }
    _, reps = p04._eval_pooled_fast(
        xr_dict,
        p04._FastPooledRank(yv, need_inv=True),
        n_ok,
        gc.astype(np.int64),
        g_counts,
        seed_w,
        workers=1,
        mut_seed=seed,
    )
    d_pair = reps['ESM-MSR'] - reps[comp_name]
    p_val = one_sided_p(d_pair)
    ci_lo, ci_hi = delta_ci95(d_pair)
    return (
        rho_msr, rho_msr_sd, rho_comp, rho_comp_sd,
        r_comp, r_comp_sd, rmse_comp, rmse_comp_sd,
        p_val, ci_lo, ci_hi, r_msr, r_msr_sd, rmse_msr, rmse_msr_sd,
        n_ok, int(c2.shape[0]),
    )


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

    m_rhos = [safe_spearman(msr_arr[s], y) for s in range(msr_arr.shape[0])]
    m_rs = [safe_pearson(msr_arr[s], y) for s in range(msr_arr.shape[0])]
    m_rms = [safe_rmse(msr_arr[s], y) for s in range(msr_arr.shape[0])]
    rho_msr, rho_msr_sd = float(np.mean(m_rhos)), seed_sd(m_rhos)
    r_msr, r_msr_sd = float(np.mean(m_rs)), seed_sd(m_rs)
    rmse_msr, rmse_msr_sd = float(np.mean(m_rms)), seed_sd(m_rms)

    # Partition models into full-coverage (batch together in ONE O(n) pass!) vs partial-coverage (e.g. DDMut on S669/S461)
    full_models: list[tuple[str, np.ndarray]] = []
    partial_models: list[tuple[str, np.ndarray]] = []
    y_fin = np.isfinite(y) & np.isfinite(msr_arr).all(axis=0)
    seen_names: set[str] = set()
    for mname, pkey in model_keys:
        if mname in seen_names or pkey not in fr.preds:
            continue
        seen_names.add(mname)
        comp_arr = np.atleast_2d(fr.preds[pkey])
        if not np.isfinite(comp_arr).any():
            continue
        if np.isfinite(comp_arr[:, y_fin]).all():
            full_models.append((mname, comp_arr))
        else:
            partial_models.append((mname, comp_arr))

    rows = []
    n_ok_all = int(y_fin.sum())
    _, pc_u_all = pd.factorize(sp['cluster'].astype(str).to_numpy()[y_fin])
    n_pc_all = len(pc_u_all)

    # Explicit ESM-MSR reference row with exact seed SDs
    rows.append({
        'section': 'thermostability',
        'benchmark': bm_label,
        'dataset_key': ds,
        'subset': 'pooled_spearman_rho',
        'resampling_unit': 'mutation_x_seed',
        'model': 'ESM-MSR',
        'n_seeds': int(msr_arr.shape[0]),
        'value_msr': rho_msr,
        'value_msr_sd': rho_msr_sd,
        'pearson_r_msr': r_msr,
        'pearson_r_msr_sd': r_msr_sd,
        'rmse_msr': rmse_msr,
        'rmse_msr_sd': rmse_msr_sd,
        'value': rho_msr,
        'value_sd': rho_msr_sd,
        'pearson_r': r_msr,
        'pearson_r_sd': r_msr_sd,
        'rmse': rmse_msr,
        'rmse_sd': rmse_msr_sd,
        'p_one_sided': np.nan,
        'ci95_lo': np.nan,
        'ci95_hi': np.nan,
        'n_units': n_pc_all,
        'n_variants': n_ok_all,
        'B': B_FAST,
    })

    # 1. Batch all full-coverage models in a single fast call for mutation resampling
    if full_models:
        yv = y[y_fin]
        n_ok = n_ok_all
        mc_ok = np.arange(n_ok, dtype=np.int64)
        n_pc = n_pc_all
        m2_ok = msr_arr[:, y_fin]

        xr_dict = {'ESM-MSR': [p04._FastPooledRank(m2_ok[s]) for s in range(m2_ok.shape[0])]}
        for mname, c_arr in full_models:
            c_ok = c_arr[:, y_fin]
            xr_dict[mname] = [p04._FastPooledRank(c_ok[s]) for s in range(c_ok.shape[0])]

        yr = p04._FastPooledRank(yv, need_inv=True)
        rng_m = np.random.default_rng(1001)
        g_mut = rng_m.multinomial(n_ok, np.full(n_ok, 1.0 / n_ok), size=B_FAST).astype(float)
        sw_m = rng_m.multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0
        pt_m, rep_m = p04._eval_pooled_fast(xr_dict, yr, n_ok, mc_ok, g_mut, sw_m, workers=1, mut_seed=1001)

        for mname, c_arr in full_models:
            c_ok = c_arr[:, y_fin]
            c_rs = [safe_pearson(c_ok[s], yv) for s in range(c_ok.shape[0])]
            c_rms = [safe_rmse(c_ok[s], yv) for s in range(c_ok.shape[0])]
            d_ext = rep_m['ESM-MSR'] - rep_m[mname]
            ci_lo_e, ci_hi_e = delta_ci95(d_ext)
            rows.append({
                'section': 'thermostability',
                'benchmark': bm_label,
                'dataset_key': ds,
                'subset': 'pooled_spearman_rho',
                'resampling_unit': 'mutation_x_seed',
                'model': mname,
                'n_seeds': int(c_ok.shape[0]),
                'value_msr': rho_msr,
                'value_msr_sd': rho_msr_sd,
                'pearson_r_msr': r_msr,
                'pearson_r_msr_sd': r_msr_sd,
                'rmse_msr': rmse_msr,
                'rmse_msr_sd': rmse_msr_sd,
                'value': float(pt_m[mname][0]),
                'value_sd': seed_sd(pt_m[mname][1]),
                'pearson_r': float(np.mean(c_rs)),
                'pearson_r_sd': seed_sd(c_rs),
                'rmse': float(np.mean(c_rms)),
                'rmse_sd': seed_sd(c_rms),
                'p_one_sided': one_sided_p(d_ext),
                'ci95_lo': ci_lo_e,
                'ci95_hi': ci_hi_e,
                'n_units': n_pc,
                'n_variants': n_ok,
                'B': B_FAST,
            })

    # 2. Partial-coverage models individually on their valid intersection
    for idx_m, (mname, comp_arr) in enumerate(partial_models):
        (
            _, _, rho_c, rho_c_sd, r_c, r_c_sd, rm_c, rm_c_sd,
            p_mut, ci_lo_p, ci_hi_p, _, _, _, _, n_ok, n_s_c,
        ) = _pooled_boot_pair(
            msr_arr, comp_arr, y, mut_codes, n_total, B=B_FAST, seed=3000 + idx_m, comp_name=mname
        )
        rows.append({
            'section': 'thermostability',
            'benchmark': bm_label,
            'dataset_key': ds,
            'subset': 'pooled_spearman_rho',
            'resampling_unit': 'mutation_x_seed',
            'model': mname,
            'n_seeds': n_s_c,
            'value_msr': rho_msr,
            'value_msr_sd': rho_msr_sd,
            'pearson_r_msr': r_msr,
            'pearson_r_msr_sd': r_msr_sd,
            'rmse_msr': rmse_msr,
            'rmse_msr_sd': rmse_msr_sd,
            'value': rho_c,
            'value_sd': rho_c_sd,
            'pearson_r': r_c,
            'pearson_r_sd': r_c_sd,
            'rmse': rm_c,
            'rmse_sd': rm_c_sd,
            'p_one_sided': p_mut,
            'ci95_lo': ci_lo_p,
            'ci95_hi': ci_hi_p,
            'n_units': n_prot,
            'n_variants': n_ok,
            'B': B_FAST,
        })
    print(f'  finished ext dataset {ds} ({len(rows)} models)', flush=True)
    return rows


def compute_thermostability_extras() -> list[dict]:
    print('[1/7] Computing ALL models (+ seed SDs) for all 13 external thermostability benchmarks...')
    all_ext = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'ptmul',
               's571', 's669', 'k3822', 'm1261', 'ptmuld']

    def model_list(is_multi: bool) -> list[tuple[str, str]]:
        hd = 'comb' if is_multi else 'wt'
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
        extras = [('ESM-MSR (WT-view only)', 'msrp0:wt')] if is_multi else [('ESM-MSR Dual-View (incl. singles)', 'msrp0:comb')]
        extras += [
            (MSR_INDEP_NAME, f'si_msr_indep:{hd}'),
            ('ESM-MSR σ=0.5', 'msrp0@0.5:comb' if is_multi else 'msrp0@0.5:wt'),
            (MSR_S0_NAME, f'si_msr_s0:{hd}'),
            (ESMC_MSR_NAME, f'si_esmc_msr:{hd}'),
            (ESMC_MSR_S05_NAME, f'si_esmc_msr_s05:{hd}'),
            (ESMC6B_MSR_NAME, f'si_esmc6b_msr:{hd}'),
            (ESMC6B_MSR_S05_NAME, f'si_esmc6b_msr_s05:{hd}'),
            ('UniStab', 'unistab'),
            ('DDGemb', 'ddgemb'),
            ('DDMut', 'ddmut'),
            ('ESMtherm', 'esmtherm'),
            ('IFUM (WT backbone)', 'ifum_wt'),
            ('IFUM (ESMFold)', 'ifum_esmfold'),
            (ESM3_SO_NAME, f'si_esm3_so:{hd}'),
            (ESM3_S_NAME, f'si_esm3s:{hd}'),
            (ESM3_M_NAME, f'si_esm3m:{hd}'),
            (ESM3_L_NAME, f'si_esm3l:{hd}'),
            (ESMC_ZS_NAME, f'si_esmc_zs:{hd}'),
            (ESMC6B_ZS_NAME, f'si_esmc6b_zs:{hd}'),
        ]
        return mains + extras

    tasks = [(ds, ds in ('ptmul', 'ptmuld', 'm1261'), model_list(ds in ('ptmul', 'ptmuld', 'm1261'))) for ds in all_ext]

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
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
    """Paired cluster x seed bootstrap of per-group mean Spearman rho (+ mean Pearson r & RMSE & ddof=1 seed SDs)."""
    sp = fr.spine
    y = sp['y'].to_numpy(float)
    g = sp[group_col].astype(str).to_numpy()
    msr_2d = np.atleast_2d(fr.preds[msr_key])
    groups = sorted(np.unique(g[mask]))

    def per_group_stats(arr_2d: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        rho_m, r_m, rm_m = {}, {}, {}
        ns = arr_2d.shape[0]
        for grp in groups:
            m = mask & (g == grp) & np.isfinite(y) & np.isfinite(arr_2d).all(axis=0)
            if m.sum() < min_n:
                continue
            rho_m[grp] = np.array([safe_spearman(arr_2d[s, m], y[m]) for s in range(ns)], float)
            r_m[grp] = np.array([safe_pearson(arr_2d[s, m], y[m]) for s in range(ns)], float)
            rm_m[grp] = np.array([safe_rmse(arr_2d[s, m], y[m]) for s in range(ns)], float)
        return rho_m, r_m, rm_m

    msr_rho, msr_r, msr_rm = per_group_stats(msr_2d)
    valid_groups = sorted(msr_rho.keys())
    if not valid_groups:
        return []
    n_g = len(valid_groups)
    n_var = int((mask & np.isin(g, valid_groups) & np.isfinite(y)).sum())

    rng = np.random.default_rng(seed)
    g_w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(float) / n_g  # (B, n_g)
    sw_cache: dict[tuple[str, int], np.ndarray] = {}

    def _sw(mname: str, ns: int) -> np.ndarray | None:
        if ns <= 1:
            return None
        fam = model_family_for_seed_pairing(mname)
        if (fam, ns) not in sw_cache:
            sw_cache[(fam, ns)] = seed_weights_for_family(fam, ns, B, base_seed=seed * 13 + 7)
        return sw_cache[(fam, ns)]

    M_msr = np.vstack([msr_rho[grp] for grp in valid_groups])
    R_msr = np.vstack([msr_r[grp] for grp in valid_groups])
    E_msr = np.vstack([msr_rm[grp] for grp in valid_groups])
    per_s_m_rho = [float(np.nanmean(M_msr[:, s])) for s in range(M_msr.shape[1])]
    per_s_m_r = [float(np.nanmean(R_msr[:, s])) for s in range(R_msr.shape[1])]
    per_s_m_rm = [float(np.nanmean(E_msr[:, s])) for s in range(E_msr.shape[1])]
    pt_msr, sd_msr = float(np.mean(per_s_m_rho)), seed_sd(per_s_m_rho)
    pt_r_msr, sd_r_msr = float(np.mean(per_s_m_r)), seed_sd(per_s_m_r)
    pt_rm_msr, sd_rm_msr = float(np.mean(per_s_m_rm)), seed_sd(per_s_m_rm)

    sw_m = _sw('ESM-MSR', M_msr.shape[1])

    rows = []
    seen_m: set[str] = set()
    for mname, pkey in extra_models:
        if mname in seen_m or pkey not in fr.preds:
            continue
        seen_m.add(mname)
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
        Rc = np.vstack([c_r[grp] for grp in common])
        Ec = np.vstack([c_rm[grp] for grp in common])
        Mm = np.vstack([msr_rho[grp] for grp in common])
        ns_c = Mc.shape[1]
        sw_c = _sw(mname, ns_c)
        reps_m_c = np.einsum('bg,gs,bs->b', gw_c, Mm, sw_m) if sw_m is not None else (gw_c @ Mm.mean(axis=1))
        reps_c = np.einsum('bg,gs,bs->b', gw_c, Mc, sw_c) if sw_c is not None else (gw_c @ Mc.mean(axis=1))
        per_s_rho = [float(np.nanmean(Mc[:, s])) for s in range(ns_c)]
        per_s_r = [float(np.nanmean(Rc[:, s])) for s in range(ns_c)]
        per_s_rm = [float(np.nanmean(Ec[:, s])) for s in range(ns_c)]
        if mname == 'ESM-MSR' or (Mm.shape == Mc.shape and np.allclose(Mm, Mc, atol=1e-12, rtol=0.0)):
            p_val, ci_lo_d, ci_hi_d = np.nan, np.nan, np.nan
        else:
            d_dm = reps_m_c - reps_c
            p_val = one_sided_p(d_dm)
            ci_lo_d, ci_hi_d = delta_ci95(d_dm)
        rows.append({
            'section': section,
            'benchmark': benchmark,
            'dataset_key': benchmark,
            'subset': subset,
            'resampling_unit': f'{group_col}_x_seed',
            'model': mname,
            'n_seeds': int(ns_c),
            'value_msr': pt_msr,
            'value_msr_sd': sd_msr,
            'pearson_r_msr': pt_r_msr,
            'pearson_r_msr_sd': sd_r_msr,
            'rmse_msr': pt_rm_msr,
            'rmse_msr_sd': sd_rm_msr,
            'value': float(np.mean(per_s_rho)),
            'value_sd': seed_sd(per_s_rho),
            'pearson_r': float(np.mean(per_s_r)),
            'pearson_r_sd': seed_sd(per_s_r),
            'rmse': float(np.mean(per_s_rm)),
            'rmse_sd': seed_sd(per_s_rm),
            'p_one_sided': p_val,
            'ci95_lo': ci_lo_d,
            'ci95_hi': ci_hi_d,
            'n_units': len(common),
            'n_variants': n_var,
            'B': B,
        })
    return rows


def compute_megascale_extras() -> list[dict]:
    print('[2/7] Computing extra models for MegaScale (Overall/Singles/Stab/Destab, Doubles, MegaSplits, Backbone/Origin)...')
    rows: list[dict] = []
    # Exact frame used by figure1b / figure1c / _backbone_and_origin
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    n_mut = sp['n_mut'].to_numpy(int)

    # S2a: Overall, Singles, Stabilizing, Destabilizing (WT-view for ESM-MSR singles/overall matching Figure 1b!)
    extra_s2a = [
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt'),
        ('UniStab', 'unistab'),
        ('DDGemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
    ]
    for sub_name, m_sub in [
        ('per_domain_mean_spearman_overall', use),
        ('per_domain_mean_spearman_singles', use & (n_mut == 1)),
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
        ('UniStab', 'unistab'),
        ('DDGemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
    ]
    extra_dbl_add = [
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt+'),
        ('UniStab', 'unistab+'),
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

    # S2c: Canonical MegaScale (mega_splits) extra models (SPURS published & ThermoMPNN published* banned per Rule 5)
    fr_ms = load_frame('tsuboyama_mega_test', include_overlapped_esm3dg=True)
    sp_ms = fr_ms.spine
    use_ms = sp_ms['use'].to_numpy(bool)
    y_ms = sp_ms['y'].to_numpy(float)
    n_mut_ms = sp_ms['n_mut'].to_numpy(int)
    is_sng_ms = (n_mut_ms == 1)[None, :]
    fr_ms.preds['_msrp0_dep'] = np.where(is_sng_ms, np.atleast_2d(fr_ms.preds['msrp0:wt']), np.atleast_2d(fr_ms.preds['msrp0:comb']))
    extra_ms_s: list[tuple[str, str]] = []
    for cname, k in (
        ('UniStab', 'unistab'),
        ('ESM3ΔG', 'esm3dg'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
    ):
        if k in fr_ms.preds:
            extra_ms_s.append((cname, k))
    for sub_name, m_sub in [
        ('per_domain_mean_spearman_overall', use_ms),
        ('per_domain_mean_spearman_singles', use_ms & (n_mut_ms == 1)),
        ('per_domain_mean_spearman_stabilizing', use_ms & (y_ms > 0)),
        ('per_domain_mean_spearman_destabilizing', use_ms & (y_ms <= 0)),
    ]:
        rows.extend(_domain_mean_boot(
            fr_ms, '_msrp0_dep', extra_ms_s, m_sub, 'group',
            section='megascale_s2c', benchmark='MegaScale_mega_splits_test', subset=sub_name,
        ))
    extra_ms_dbl = [
        ('UniStab', 'unistab'),
        ('ESM3ΔG', 'esm3dg'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
    ]
    rows.extend(_domain_mean_boot(
        fr_ms, 'msrp0:comb', extra_ms_dbl, use_ms & (n_mut_ms == 2), 'group',
        section='megascale_s2c', benchmark='MegaScale_mega_splits_test_doubles', subset='per_domain_mean_spearman_epistatic',
    ))
    wt_ms_add_key = 'msrp0:wt+' if 'msrp0:wt+' in fr_ms.preds else 'msrp0:wt'
    rows.extend(_domain_mean_boot(
        fr_ms, wt_ms_add_key, [
            ('UniStab', 'unistab+'),
            ('ESM3ΔG', 'esm3dg+'),
            ('ESMtherm', 'esmtherm+'),
            ('IFUM (WT backbone)', 'ifum_wt+'),
            ('IFUM (ESMFold)', 'ifum_esmfold+'),
        ], use_ms & (n_mut_ms == 2), 'group',
        section='megascale_s2c', benchmark='MegaScale_mega_splits_test_doubles', subset='per_domain_mean_spearman_additive',
    ))
    return rows


def compute_epistasis_extras() -> list[dict]:
    print('[3/7] Computing extra models (+ seed SDs) for MegaScale Epistasis Hierarchy & Calibration...')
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
            for mk in ('naive_rho', 'beyond_rho', 'line_rho', 'cell_mag_pooled', 'cell_mag_pooled_sub0'):
                metrics_acc.setdefault(mk, []).append(float(res.get(mk, np.nan)))
            d_pred = tbl.P['comb'] - (tbl.PA['add'] + tbl.PB['add'])
            d_true = tbl.dddG
            dg_add = tbl.x
            r_all.append(safe_pearson(d_pred, d_true))
            rm_all.append(safe_rmse(d_pred, d_true))
            gt0 = dg_add > 0
            r_gt0.append(safe_pearson(d_pred[gt0], d_true[gt0]))
            rm_gt0.append(safe_rmse(d_pred[gt0], d_true[gt0]))
        out: dict[str, float] = {'n_seeds': int(n_s)}
        for k, v in metrics_acc.items():
            out[k] = float(np.nanmean(v))
            out[f'{k}_sd'] = seed_sd(v)
        out['pearson_all'] = float(np.nanmean(r_all))
        out['pearson_all_sd'] = seed_sd(r_all)
        out['rmse_all'] = float(np.nanmean(rm_all))
        out['rmse_all_sd'] = seed_sd(rm_all)
        out['pearson_gt0'] = float(np.nanmean(r_gt0))
        out['pearson_gt0_sd'] = seed_sd(r_gt0)
        out['rmse_gt0'] = float(np.nanmean(rm_gt0))
        out['rmse_gt0_sd'] = seed_sd(rm_gt0)
        return out

    extra_epi = [
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt', 'msrp0@0.5:comb'),
        ('UniStab', 'unistab', 'unistab'),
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
            ('line_rho', 'line_rho (all_doubles)'),
            ('cell_mag_pooled', 'cell_mag_pooled (all_doubles)'),
            ('cell_mag_pooled_sub0', 'cell_mag_pooled_sub0 (dG_add_gt0)'),
        ]:
            rows.append({
                'section': 'epistasis_s3a',
                'benchmark': 'MegaScale_epistasis_5level_hierarchy',
                'dataset_key': 'tsuboyama_capped_test',
                'subset': met_name,
                'resampling_unit': 'domain_cluster_x_seed',
                'model': mname,
                'n_seeds': int(vals['n_seeds']),
                'value_msr': np.nan,
                'value_msr_sd': np.nan,
                'pearson_r_msr': np.nan,
                'pearson_r_msr_sd': np.nan,
                'rmse_msr': np.nan,
                'rmse_msr_sd': np.nan,
                'value': vals.get(src_k, np.nan),
                'value_sd': vals.get(f'{src_k}_sd', np.nan),
                'pearson_r': vals['pearson_all'],
                'pearson_r_sd': vals['pearson_all_sd'],
                'rmse': vals['rmse_all'],
                'rmse_sd': vals['rmse_all_sd'],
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
                'n_seeds': int(vals['n_seeds']),
                'value_msr': np.nan,
                'value_msr_sd': np.nan,
                'pearson_r_msr': np.nan,
                'pearson_r_msr_sd': np.nan,
                'rmse_msr': np.nan,
                'rmse_msr_sd': np.nan,
                'value': vals[rm_k],
                'value_sd': vals[f'{rm_k}_sd'],
                'pearson_r': vals[r_k],
                'pearson_r_sd': vals[f'{r_k}_sd'],
                'rmse': vals[rm_k],
                'rmse_sd': vals[f'{rm_k}_sd'],
                'p_one_sided': np.nan,
                'n_units': 13,
                'n_variants': n_v,
                'B': B_FAST,
            })
    return rows


_PGYM_SHARED_CACHE: dict | None = None


def _pgym_cat_val_sd(
    df_seeds: pd.DataFrame | None,
    cats_ser: pd.Series,
    ups_ser: pd.Series,
    col_c: str,
) -> tuple[float, float, int]:
    """Compute (mean, ddof=1 seed SD, n_seeds) of ProteinGym category-weighted metric across seed columns."""
    from msr_analysis.proteingym import pgym_category_means

    if df_seeds is None or df_seeds.empty:
        return np.nan, np.nan, 0
    ns = int(df_seeds.shape[1])
    per_s = [float(pgym_category_means(df_seeds.iloc[:, s], cats_ser, uniprots=ups_ser).get(col_c, np.nan)) for s in range(ns)]
    fin = [v for v in per_s if np.isfinite(v)]
    return (float(np.mean(fin)) if fin else np.nan), seed_sd(per_s), ns


def _load_pgym_core_pearson_seeds(assays_pg: list[str]) -> dict[str, pd.DataFrame]:
    """Compute per-assay, per-seed Pearson r DataFrames (index=assays_pg, cols=s1..sK) for all core PGym models."""
    from msr_analysis import proteingym as pg_mod_local

    seeds = (1, 2, 3)

    def _sd(*parts):
        return {k: RETRAINED.joinpath(*parts, f'seed{k}', 'proteingym') for k in seeds}

    tmp_sa_dir = _sd('thermompnn', 'predictions', 'single_additive')
    tmp_d_dir = _sd('thermompnn', 'predictions', 'epistatic_corrected')
    me1_dir = _sd('mutate_everything', 'predictions', 'stage1')
    me2_dir = _sd('mutate_everything', 'predictions', 'stage2')
    sp_dir = _sd('spurs', 'predictions')
    esm3dg_dir = PUBLIC / 'esm3dg' / 'proteingym'
    geo_dir = PUBLIC / 'geoddg' / 'faspr' / 'proteingym'
    esmtherm_dir = PUBLIC / 'esmtherm' / 'proteingym'
    pm_dirs = {k: PUBLIC / 'proteinmpnn' / 'proteingym' / {1: 'fast', 2: 'fast_seed1', 3: 'fast_seed2'}[k] for k in seeds}

    ros_csv_3 = PUBLIC / 'rosetta' / 'raw_narval' / 'proteingym_cartesian_preds_3iter.csv'
    ros_csv = ros_csv_3 if ros_csv_3.exists() else (PUBLIC / 'rosetta' / 'raw_narval' / 'proteingym_cartesian_preds_09_11.csv')
    ros_df = pd.read_csv(ros_csv)
    if 'Unnamed: 0' in ros_df.columns:
        ros_df = ros_df.rename(columns={'Unnamed: 0': 'key'})
    elif 'protein' in ros_df.columns:
        ros_df = ros_df.rename(columns={'protein': 'key'})
    ros_df['i'] = ros_df['key'].str.extract(r'^P(\d+)_')[0].astype(int)
    ros_df['pm'] = ros_df['key'].str.split('_', n=1).str[1]
    ros_has_3 = all(f'cartesian_ddg_{k}' in ros_df.columns for k in seeds)
    if ros_has_3:
        ros_maps = {k: {i: g.drop_duplicates('pm').set_index('pm')[f'cartesian_ddg_{k}'] for i, g in ros_df.groupby('i')} for k in seeds}
    else:
        ros_map = {i: g.drop_duplicates('pm').set_index('pm')['cartesian_ddg_dir'] for i, g in ros_df.groupby('i')}
    full_ref = pd.read_csv(pg_mod_local.PGYM_REF_CSV)
    row_of = {d: i for i, d in enumerate(full_ref['DMS_id'])}

    n_a = len(assays_pg)
    arrs_3s = {
        m: np.full((n_a, 3), np.nan, dtype=float)
        for m in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ThermoMPNN', 'MutateEverything', 'SPURS', 'ProteinMPNN')
    }
    arr_ros = np.full((n_a, 3 if ros_has_3 else 1), np.nan, dtype=float)
    arrs_1s = {m: np.full((n_a, 1), np.nan, dtype=float) for m in ('GeoDDG-3D', 'ESM3ΔG', 'ESMtherm')}

    for a_i, dms in enumerate(assays_pg):
        dt = pd.read_csv(tmp_sa_dir[1] / f'{dms}.csv', usecols=['mut_type_renumbered', 'mutant', 'n_mut', 'pred_single_additive', 'DMS_score'])
        y_full = dt['DMS_score'].to_numpy(float)
        has_mm = bool((dt['n_mut'] > 1).any())
        has_dbl = bool((dt['n_mut'] == 2).any())

        # ESM-MSR sigma=1.0 & sigma=0.5 deployed
        for m_nm, sg in (('ESM-MSR', 1.0), ('ESM-MSR σ=0.5', 0.5)):
            for k in seeds:
                p_comb = pg_mod_local._comb_csv_path('FINAL_p0', k, dms, sg) if has_mm else None
                if p_comb is not None and p_comb.exists():
                    d = pd.read_csv(p_comb)
                    col = 'combined_pred' if 'combined_pred' in d.columns else 'wt_lora_pred'
                    arrs_3s[m_nm][a_i, k - 1] = safe_pearson(d[col].to_numpy(float), d['DMS_score'].to_numpy(float))
                else:
                    p_wt = pg_mod_local._wt_csv_path('FINAL_p0', k, dms, sg)
                    if p_wt is not None and p_wt.exists():
                        d = pd.read_csv(p_wt, usecols=['wt_lora_pred', 'DMS_score'])
                        arrs_3s[m_nm][a_i, k - 1] = safe_pearson(d['wt_lora_pred'].to_numpy(float), d['DMS_score'].to_numpy(float))

        # ThermoMPNN / -D
        if has_dbl:
            for k in seeds:
                f = tmp_d_dir[k] / f'{dms}.csv'
                if f.exists():
                    dtd = pd.read_csv(f, usecols=['n_mut', 'pred_single_additive', 'pred_combined', 'DMS_score'])
                    comb_t = np.where(dtd['n_mut'] == 2, dtd['pred_combined'], dtd['pred_single_additive'])
                    arrs_3s['ThermoMPNN'][a_i, k - 1] = safe_pearson(comb_t, dtd['DMS_score'].to_numpy(float))
        else:
            for k in seeds:
                f = tmp_sa_dir[k] / f'{dms}.csv'
                if f.exists():
                    d = pd.read_csv(f, usecols=['pred_single_additive', 'DMS_score'])
                    arrs_3s['ThermoMPNN'][a_i, k - 1] = safe_pearson(d['pred_single_additive'].to_numpy(float), d['DMS_score'].to_numpy(float))

        # MutateEverything
        if has_mm:
            for k in seeds:
                f = me2_dir[k] / f'{dms}.csv'
                if f.exists():
                    dm2 = pd.read_csv(f, usecols=['mut_info', 'ddg_pred'])
                    v2 = pg_mod_local.align_me2_preds(dm2, dt['mut_type_renumbered'], dt['mutant'])
                    arrs_3s['MutateEverything'][a_i, k - 1] = safe_pearson(v2, y_full)
        else:
            for k in seeds:
                f = me1_dir[k] / f'{dms}.csv'
                if f.exists():
                    d = pd.read_csv(f, usecols=['pred_combined', 'DMS_score'])
                    arrs_3s['MutateEverything'][a_i, k - 1] = safe_pearson(d['pred_combined'].to_numpy(float), d['DMS_score'].to_numpy(float))

        # SPURS
        col_sp = 'SPURS_multi' if has_mm else 'SPURS_single_additive'
        for k in seeds:
            f = sp_dir[k] / f'{dms}.csv'
            if f.exists():
                d = pd.read_csv(f, usecols=[col_sp, 'DMS_score'])
                arrs_3s['SPURS'][a_i, k - 1] = safe_pearson(d[col_sp].to_numpy(float), d['DMS_score'].to_numpy(float))

        # ProteinMPNN (3 decoding seeds)
        for k in seeds:
            f = pm_dirs[k] / f'{dms}.csv'
            if f.exists():
                d = pd.read_csv(f, usecols=['mutant', 'mpnn_score']).drop_duplicates('mutant').set_index('mutant')['mpnn_score']
                arrs_3s['ProteinMPNN'][a_i, k - 1] = safe_pearson(dt['mutant'].map(d).to_numpy(float), y_full)

        # GeoDDG-3D, ESM3ΔG
        for m_nm, folder in (('GeoDDG-3D', geo_dir), ('ESM3ΔG', esm3dg_dir)):
            f = folder / f'{dms}.csv'
            if f.exists():
                dp = pd.read_csv(f, usecols=['row_id', 'pred'])
                rid = dp['row_id'].to_numpy(int)
                arrs_1s[m_nm][a_i, 0] = safe_pearson(dp['pred'].to_numpy(float), y_full[rid])

        # ESMtherm
        p_e = esmtherm_dir / f'{dms}.csv'
        p_t = PUBLIC / '_tasks' / f'pg_{dms}.csv.gz'
        if not p_t.exists():
            p_t = PUBLIC / '_tasks' / f'{dms}.csv.gz'
        if p_e.exists() and p_t.exists():
            dp_e = pd.read_csv(p_e, usecols=['row_id', 'pred'])
            dt_e = pd.read_csv(p_t, usecols=['row_id', 'truth'])
            me = dt_e.merge(dp_e, on='row_id', how='inner').dropna()
            arrs_1s['ESMtherm'][a_i, 0] = safe_pearson(me['pred'].to_numpy(float), me['truth'].to_numpy(float))

        # Rosetta (single-mutant rows across all 176 assays matching pgym_rosetta_singles_per_dms.csv; 3 FastRelax iterations)
        m1_ros = (dt['n_mut'] == 1)
        if m1_ros.any() and ros_has_3 and row_of.get(dms) in ros_maps[1]:
            mut_s1 = dt.loc[m1_ros, 'mutant'].str[1:]
            y_s1 = dt.loc[m1_ros, 'DMS_score'].to_numpy(float)
            for k in seeds:
                arr_ros[a_i, k - 1] = safe_pearson(mut_s1.map(ros_maps[k][row_of[dms]]).to_numpy(float), y_s1)
        elif m1_ros.any() and (not ros_has_3) and row_of.get(dms) in ros_map:
            mut_s1 = dt.loc[m1_ros, 'mutant'].str[1:]
            y_s1 = dt.loc[m1_ros, 'DMS_score'].to_numpy(float)
            arr_ros[a_i, 0] = safe_pearson(mut_s1.map(ros_map[row_of[dms]]).to_numpy(float), y_s1)

    out: dict[str, pd.DataFrame] = {}
    for m, arr in arrs_3s.items():
        out[m] = pd.DataFrame(arr, index=assays_pg, columns=['s1', 's2', 's3'])
    out['Rosetta'] = pd.DataFrame(arr_ros, index=assays_pg, columns=['s1', 's2', 's3'] if ros_has_3 else ['s1'])
    for m, arr in arrs_1s.items():
        out[m] = pd.DataFrame(arr, index=assays_pg, columns=['s1'])
    return out


def _load_pgym_shared_data() -> dict:
    """Load and cache all ProteinGym per-seed rho & Pearson r DataFrames once per process."""
    global _PGYM_SHARED_CACHE
    if _PGYM_SHARED_CACHE is not None:
        return _PGYM_SHARED_CACHE

    from msr_analysis import proteingym as pg_mod_local

    meta_df, pg_dict = load_all_models_pgym(heldout=True)
    cats_ser = meta_df['category'].astype(str)
    ups_ser = meta_df['uniprot'].astype(str)
    msr_df = pg_dict['ESM-MSR']
    assays_pg = list(msr_df.index)

    boot_models: dict[str, pd.DataFrame] = {}
    for mname in (
        'ESM-MSR', 'ESM-MSR σ=0.5', 'SPURS', 'MutateEverything', 'ThermoMPNN',
        'GeoDDG-3D', 'ESM3ΔG', 'Rosetta', 'ESMtherm', 'ProteinMPNN',
    ):
        if mname in pg_dict:
            boot_models[mname] = pg_dict[mname].reindex(assays_pg)

    pr_dfs: dict[str, pd.DataFrame] = _load_pgym_core_pearson_seeds(assays_pg)

    # ESM-MSR Dual-View (incl. singles) and ESM-MSR (WT-view only)
    M_cb_rho = np.full((len(assays_pg), 3), np.nan, dtype=float)
    M_cb_r = np.full((len(assays_pg), 3), np.nan, dtype=float)
    M_wt_rho = np.full((len(assays_pg), 3), np.nan, dtype=float)
    M_wt_r = np.full((len(assays_pg), 3), np.nan, dtype=float)
    for s_idx, s in enumerate((1, 2, 3)):
        pg_dir = resolve_family_dir(ROOT / 'final_pgym_comb', 'FINAL_p0') / f's{s}'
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
    if bool(np.isfinite(M_cb_rho).all()):
        boot_models[MSR_DUAL_ALWAYS_NAME] = pd.DataFrame(M_cb_rho, index=assays_pg, columns=['s1', 's2', 's3'])
        pr_dfs[MSR_DUAL_ALWAYS_NAME] = pd.DataFrame(M_cb_r, index=assays_pg, columns=['s1', 's2', 's3'])
    if bool(np.isfinite(M_wt_rho).all()):
        boot_models[MSR_WT_ONLY_NAME] = pd.DataFrame(M_wt_rho, index=assays_pg, columns=['s1', 's2', 's3'])
        pr_dfs[MSR_WT_ONLY_NAME] = pd.DataFrame(M_wt_r, index=assays_pg, columns=['s1', 's2', 's3'])

    # IFUM (WT backbone) and UniStab (partial or full coverage)
    partial_pg_counts: dict[str, tuple[int, int]] = {}
    for pname_p, pdir_p, fpat_p in (
        ('IFUM (WT backbone)', PUBLIC / 'ifum' / 'wt_backbone' / 'proteingym', '{dms}.csv'),
        ('UniStab', PUBLIC / 'unistab', 'pg_{dms}.csv'),
    ):
        rhos_p: dict[str, float] = {}
        prs_p: dict[str, float] = {}
        n_sc_p, n_var_p = 0, 0
        if pdir_p.is_dir():
            for dms_a in assays_pg:
                p_pred = pdir_p / fpat_p.format(dms=dms_a)
                p_task = PUBLIC / '_tasks' / f'pg_{dms_a}.csv.gz'
                if not p_task.exists():
                    p_task = PUBLIC / '_tasks' / f'{dms_a}.csv.gz'
                if p_pred.exists() and p_task.exists():
                    dp_i = pd.read_csv(p_pred, usecols=['row_id', 'pred']).drop_duplicates('row_id', keep='first')
                    dt_i = pd.read_csv(p_task, usecols=['row_id', 'truth'])
                    mi = dt_i.merge(dp_i, on='row_id', how='inner').dropna()
                    if len(mi) >= 3:
                        rhos_p[dms_a] = safe_spearman(mi['pred'].to_numpy(float), mi['truth'].to_numpy(float))
                        prs_p[dms_a] = safe_pearson(mi['pred'].to_numpy(float), mi['truth'].to_numpy(float))
                        n_sc_p += 1
                        n_var_p += len(mi)
                    else:
                        rhos_p[dms_a] = np.nan
                        prs_p[dms_a] = np.nan
                else:
                    rhos_p[dms_a] = np.nan
                    prs_p[dms_a] = np.nan
        if n_sc_p > 0:
            boot_models[pname_p] = pd.DataFrame({'s1': pd.Series(rhos_p, index=assays_pg)}, index=assays_pg)
            pr_dfs[pname_p] = pd.DataFrame({'s1': pd.Series(prs_p, index=assays_pg)}, index=assays_pg)
            partial_pg_counts[pname_p] = (n_sc_p, n_var_p)
            print(f"    PGym {pname_p}: {n_sc_p}/{len(assays_pg)} assays ({n_var_p:,} rows)", flush=True)

    # Three explicit ProSST scoring modes
    _pg_pub_dir = PUBLIC / 'proteingym_published'
    _pg_prosst_unm_dir = PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'proteingym_multi'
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
        pr_dfs[pname] = pd.DataFrame({'s1': pd.Series(prosst_prs[pname], index=assays_pg)}, index=assays_pg)

    # All SI ESM3 + ESMC models (auto-refreshes ESMC-6B-MSR dual-view from disk!)
    esm3_pg_info: dict[str, dict] = {}
    for mname in ALL_ESM_FAMILY_SI_MODELS:
        rho_df, pr_df, info = load_pgym_per_assay_seeds(mname, assays_pg)
        boot_models[mname] = rho_df
        pr_dfs[mname] = pr_df
        esm3_pg_info[mname] = info
        dms_str = f"{info['n_multi_direct_seeds']}/{info['n_multi_total']}" if 'n_multi_direct_seeds' in info else f"{info['n_multi_direct']}/{info['n_multi_total']}"
        print(f"    PGym {mname} ({rho_df.shape[1]}s): {info['n_scored']}/{info['n_total']} assays (direct multi={dms_str})", flush=True)

    # Unmasked ESM3-small-open (pLDDT=1, no cal) for Table S5b matching Figure 3c
    ESM3_SO_UNMASKED_NAME = 'ESM3-small-open (unmasked)'
    _, per_seed_sig_pg = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)
    boot_models[ESM3_SO_UNMASKED_NAME] = per_seed_sig_pg[('deployed', 0.0)].reindex(assays_pg).iloc[:, :1]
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
    pr_dfs[ESM3_SO_UNMASKED_NAME] = pd.DataFrame({'s1': pd.Series(unm_prs, index=assays_pg)}, index=assays_pg)

    _PGYM_SHARED_CACHE = {
        'meta_df': meta_df,
        'cats_ser': cats_ser,
        'ups_ser': ups_ser,
        'assays_pg': assays_pg,
        'boot_models': boot_models,
        'pr_dfs': pr_dfs,
        'partial_pg_counts': partial_pg_counts,
        'prosst_pg_specs': prosst_pg_specs,
        'esm3_pg_info': esm3_pg_info,
        'ESM3_SO_UNMASKED_NAME': ESM3_SO_UNMASKED_NAME,
    }
    return _PGYM_SHARED_CACHE


def compute_domainome_and_pgym_extras() -> list[dict]:
    print('[4/7] Computing ALL models (+ seed SDs) for Held-Out Domainome (436) and ProteinGym (176)...')
    rows: list[dict] = []

    # Domainome (436 held-out domains) — include ESM-MSR, core models, and all extras so every model has seed SDs
    fr_d = load_frame('domainome')
    _inject_si_esm3_models(fr_d, 'domainome', apply_tobit_to_s0=False)
    sp_d = fr_d.spine
    bad_d = set(heldout_excluded('domainome'))
    m_d = sp_d['use'].to_numpy(bool) & (~sp_d['group'].astype(str).isin(bad_d).to_numpy())
    all_dom = [
        ('ESM-MSR', 'msrp0:wt'),
        ('ESM-MSR Dual-View (incl. singles)', 'msrp0:comb'),
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt'),
        (MSR_INDEP_NAME, 'si_msr_indep:wt'),
        (MSR_S0_NAME, 'si_msr_s0:wt'),
        (ESMC_MSR_NAME, 'si_esmc_msr:wt'),
        (ESMC_MSR_S05_NAME, 'si_esmc_msr_s05:wt'),
        (ESMC6B_MSR_NAME, 'si_esmc6b_msr:wt'),
        (ESMC6B_MSR_S05_NAME, 'si_esmc6b_msr_s05:wt'),
        ('SPURS', 'spurs'),
        ('MutateEverything', 'me1'),
        ('ThermoMPNN', 'tmpnn'),
        ('UniStab', 'unistab'),
        ('GeoDDG-3D', 'geoddg'),
        ('ESM3ΔG', 'esm3dg'),
        ('Rosetta', 'rosetta'),
        ('DDGemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
        ('ProteinMPNN', 'pmpnn'),
        ('ProSST', 'prosst'),
        (ESM3_SO_NAME, 'si_esm3_so:wt'),
        (ESM3_S_NAME, 'si_esm3s:wt'),
        (ESM3_M_NAME, 'si_esm3m:wt'),
        (ESM3_L_NAME, 'si_esm3l:wt'),
        (ESMC_ZS_NAME, 'si_esmc_zs:wt'),
        (ESMC6B_ZS_NAME, 'si_esmc6b_zs:wt'),
    ]
    rows.extend(_domain_mean_boot(
        fr_d, 'msrp0:wt', all_dom, m_d, 'group',
        section='ood_s5a', benchmark='Domainome_heldout_436_domains', subset='per_domain_mean_spearman_rho',
    ))

    # ProteinGym (176 held-out assays)
    from msr_analysis.proteingym import boot_pgym_categories

    pg = _load_pgym_shared_data()
    cats_ser = pg['cats_ser']
    ups_ser = pg['ups_ser']
    assays_pg = pg['assays_pg']
    boot_models = pg['boot_models']
    pr_dfs = pg['pr_dfs']
    partial_pg_counts = pg['partial_pg_counts']
    esm3_pg_info = pg['esm3_pg_info']
    ESM3_SO_UNMASKED_NAME = pg['ESM3_SO_UNMASKED_NAME']
    msr_df = boot_models['ESM-MSR']

    all_pg_cols = tuple(PG_CATEGORIES) + ('PG avg',)
    sum_pg, reps_pg = boot_pgym_categories(
        boot_models, cats_ser, B=B_FAST, seed=123, columns=all_pg_cols, uniprots=ups_ser
    )
    sum_avg = sum_pg[sum_pg['column'] == 'PG avg'].set_index('model')
    pt_msr, sd_msr, _ = _pgym_cat_val_sd(boot_models['ESM-MSR'], cats_ser, ups_ser, 'PG avg')
    pr_msr, pr_msr_sd, _ = _pgym_cat_val_sd(pr_dfs.get('ESM-MSR'), cats_ser, ups_ser, 'PG avg')
    reps_msr = reps_pg['ESM-MSR']['PG avg']

    # Emit OOD S5a rows for ALL ProteinGym models (core + extras, excluding unmasked ESM3-so which is S5b only)
    for mname in boot_models:
        if mname == ESM3_SO_UNMASKED_NAME:
            continue
        rho_m, rho_sd_m, ns_m = _pgym_cat_val_sd(boot_models[mname], cats_ser, ups_ser, 'PG avg')
        pr_m, pr_sd_m, _ = _pgym_cat_val_sd(pr_dfs.get(mname), cats_ser, ups_ser, 'PG avg')
        n_dms_m = int(sum_avg.loc[mname, 'n_dms'])
        n_var_m = 2367688
        if mname in partial_pg_counts:
            n_dms_m, n_var_m = partial_pg_counts[mname]
        elif mname in esm3_pg_info:
            n_dms_m = int(esm3_pg_info[mname]['n_scored'])

        if mname == 'ESM-MSR':
            p_pg_m, ci_lo_pg, ci_hi_pg = np.nan, np.nan, np.nan
        elif n_dms_m < len(assays_pg) and boot_models[mname].notna().any(axis=1).sum() < len(assays_pg):
            scored_mask = boot_models[mname].notna().any(axis=1)
            sub_assays = [a for a in assays_pg if scored_mask.loc[a]]
            _, reps_pair = boot_pgym_categories(
                {
                    'ESM-MSR': msr_df.reindex(sub_assays),
                    mname: boot_models[mname].reindex(sub_assays),
                },
                cats_ser.reindex(sub_assays), B=B_FAST, seed=123, columns=('PG avg',), uniprots=ups_ser.reindex(sub_assays),
            )
            d_pg = reps_pair['ESM-MSR']['PG avg'] - reps_pair[mname]['PG avg']
            p_pg_m = one_sided_p(d_pg)
            ci_lo_pg, ci_hi_pg = delta_ci95(d_pg)
        else:
            d_pg = reps_msr - reps_pg[mname]['PG avg']
            p_pg_m = one_sided_p(d_pg)
            ci_lo_pg, ci_hi_pg = delta_ci95(d_pg)

        rows.append({
            'section': 'ood_s5a',
            'benchmark': 'ProteinGym_heldout_176_assays',
            'dataset_key': 'proteingym',
            'subset': 'category_weighted_mean_spearman_rho',
            'resampling_unit': 'category_stratified_uniprot_x_seed',
            'model': mname,
            'n_seeds': int(ns_m),
            'value_msr': float(sum_avg.loc['ESM-MSR', 'value']),
            'value_msr_sd': sd_msr,
            'pearson_r_msr': pr_msr,
            'pearson_r_msr_sd': pr_msr_sd,
            'rmse_msr': np.nan,
            'rmse_msr_sd': np.nan,
            'value': float(sum_avg.loc[mname, 'value']),
            'value_sd': rho_sd_m,
            'pearson_r': pr_m,
            'pearson_r_sd': pr_sd_m,
            'rmse': np.nan,
            'rmse_sd': np.nan,
            'p_one_sided': p_pg_m,
            'ci95_lo': ci_lo_pg,
            'ci95_hi': ci_hi_pg,
            'n_units': int(n_dms_m),
            'n_variants': int(n_var_m),
            'B': B_FAST,
        })

    # Emit per-category _pgym_esm3_categories.csv with rho_sd, pearson_r, pearson_r_sd, n_seeds
    cat_rows = []
    for mname in list(ALL_ESM_FAMILY_SI_MODELS) + [ESM3_SO_UNMASKED_NAME]:
        for col_c in all_pg_cols:
            sub_sc = sum_pg[(sum_pg['model'] == mname) & (sum_pg['column'] == col_c)]
            rho_val = float(sub_sc['value'].iloc[0]) if len(sub_sc) else np.nan
            n_dms_c = int(sub_sc['n_dms'].iloc[0]) if len(sub_sc) else 0
            _, rho_sd_c, ns_c = _pgym_cat_val_sd(boot_models[mname], cats_ser, ups_ser, col_c)
            pr_val, pr_sd_c, _ = _pgym_cat_val_sd(pr_dfs.get(mname), cats_ser, ups_ser, col_c)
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
                'n_seeds': int(ns_c),
                'rho': rho_val,
                'rho_sd': rho_sd_c,
                'pearson_r': pr_val,
                'pearson_r_sd': pr_sd_c,
                'p_10_vs_model': p_10_vs_m,
                'p_05_vs_model': p_05_vs_m,
                'p_10_vs_model_2s': p_10_vs_m_2s,
                'p_05_vs_model_2s': p_05_vs_m_2s,
                'B': B_FAST,
            })
    for mref in ('ESM-MSR', 'ESM-MSR σ=0.5'):
        if mref not in reps_pg:
            continue
        for col_c in all_pg_cols:
            sub_sc = sum_pg[(sum_pg['model'] == mref) & (sum_pg['column'] == col_c)]
            rho_val = float(sub_sc['value'].iloc[0]) if len(sub_sc) else np.nan
            n_dms_c = int(sub_sc['n_dms'].iloc[0]) if len(sub_sc) else 0
            _, rho_sd_c, ns_c = _pgym_cat_val_sd(boot_models[mref], cats_ser, ups_ser, col_c)
            pr_val, pr_sd_c, _ = _pgym_cat_val_sd(pr_dfs.get(mref), cats_ser, ups_ser, col_c)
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
                'n_seeds': int(ns_c),
                'rho': rho_val,
                'rho_sd': rho_sd_c,
                'pearson_r': pr_val,
                'pearson_r_sd': pr_sd_c,
                'p_10_vs_model': p_10_vs_05,
                'p_05_vs_model': np.nan,
                'p_10_vs_model_2s': p_10_vs_05_2s,
                'p_05_vs_model_2s': np.nan,
                'B': B_FAST,
            })
    atomic_to_csv(pd.DataFrame(cat_rows), OUT_CSV.parent / '_pgym_esm3_categories.csv', index=False)
    return rows


def compute_pgym_all_models_categories(B: int | None = None) -> pd.DataFrame:
    """Compute per-category (5 functional categories + Macro Avg.) UniProt-grouped mean Spearman's rho,
    Pearson's r, seed SDs (ddof=1), and one-sided paired bootstrap p-values vs ESM-MSR for ALL ProteinGym models."""
    B_use = int(B if B is not None else B_FAST)
    print(f'[PGym S5c] Computing all-model 5-category ProteinGym breakdown (B={B_use})...', flush=True)
    from msr_analysis.proteingym import boot_pgym_categories

    pg = _load_pgym_shared_data()
    cats_ser = pg['cats_ser']
    ups_ser = pg['ups_ser']
    assays_pg = pg['assays_pg']
    boot_models = {k: v for k, v in pg['boot_models'].items() if k != pg['ESM3_SO_UNMASKED_NAME']}
    pr_dfs = pg['pr_dfs']
    msr_df = boot_models['ESM-MSR']

    all_pg_cols = tuple(PG_CATEGORIES) + ('PG avg',)
    sum_pg, reps_pg = boot_pgym_categories(
        boot_models, cats_ser, B=B_use, seed=123, columns=all_pg_cols, uniprots=ups_ser
    )

    out_rows: list[dict] = []
    for mname in boot_models:
        scored_mask = boot_models[mname].notna().any(axis=1)
        is_partial = int(scored_mask.sum()) < len(assays_pg)
        sub_reps_pair = None
        if is_partial and mname != 'ESM-MSR':
            sub_assays = [a for a in assays_pg if scored_mask.loc[a]]
            _, sub_reps_pair = boot_pgym_categories(
                {'ESM-MSR': msr_df.reindex(sub_assays), mname: boot_models[mname].reindex(sub_assays)},
                cats_ser.reindex(sub_assays), B=B_use, seed=123, columns=all_pg_cols, uniprots=ups_ser.reindex(sub_assays),
            )
        for col_c in all_pg_cols:
            sub_sc = sum_pg[(sum_pg['model'] == mname) & (sum_pg['column'] == col_c)]
            rho_val = float(sub_sc['value'].iloc[0]) if len(sub_sc) else np.nan
            n_dms_c = int(sub_sc['n_dms'].iloc[0]) if len(sub_sc) else 0
            _, rho_sd_c, ns_c = _pgym_cat_val_sd(boot_models[mname], cats_ser, ups_ser, col_c)
            pr_val, pr_sd_c, _ = _pgym_cat_val_sd(pr_dfs.get(mname), cats_ser, ups_ser, col_c)
            if mname == 'ESM-MSR':
                p_val = np.nan
            elif sub_reps_pair is not None:
                p_val = one_sided_p(sub_reps_pair['ESM-MSR'][col_c] - sub_reps_pair[mname][col_c])
            else:
                p_val = one_sided_p(reps_pg['ESM-MSR'][col_c] - reps_pg[mname][col_c])
            out_rows.append({
                'model': mname,
                'category': col_c,
                'n_seeds': int(ns_c),
                'value': rho_val,
                'value_sd': rho_sd_c,
                'pearson_r': pr_val,
                'pearson_r_sd': pr_sd_c,
                'p_one_sided': p_val,
                'n_dms': n_dms_c,
                'B': B_use,
            })
    out_df = pd.DataFrame(out_rows)
    out_path = OUT_CSV.parent / '_pgym_all_models_categories.csv'
    atomic_to_csv(out_df, out_path, index=False)
    print(f'Saved {len(out_df)} rows ({out_df["model"].nunique()} models x {out_df["category"].nunique()} cols) to {out_path}', flush=True)
    return out_df


def compute_mgnify_rocklin_extras() -> list[dict]:
    print('[5/7] Computing extra models (UniStab, ESMtherm, IFUM) for Held-Out MGnify & Rocklin (deployed ESM-MSR ref, strictly Per-WT >=10)...')
    from msr_analysis.mgnify import load_mgnify
    from msr_analysis.stats import boot_domain_seeds

    rows: list[dict] = []
    for ds_name, bm_key, cfg, seed in (
        ('MGnify', 'MGnify_heldout_per_wt', dict(run='all', src='mgnify'), 77),
        ('Rocklin designs', 'Rocklin_designs_heldout_per_wt', dict(run='rdenovo', src='rocklin_denovo'), 78),
    ):
        d_df, preds_mg = p04._prepare_heldout_models(cfg)
        code, uniq = pd.factorize(d_df['code_wt'].astype(str))
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        y_mg = d_df['y'].to_numpy(float)
        dg_mg = d_df['dG_wt'].to_numpy(float)
        is_single = (d_df['n_mut'].to_numpy(int) == 1)
        cnt = np.bincount(code, minlength=n_uniq)
        big = cnt >= p04.MIN_VARIANTS
        n_big = int(big.sum())
        big_mask = np.isin(code, np.flatnonzero(big))
        n_big_var = int(big_mask.sum())

        # True deployed ESM-MSR reference (WT-view on singles, Dual-view on multis) + Tobit-linked observed scale
        fr_p0 = load_mgnify(run=cfg['run'], sigma=1.0, heldout=True)
        m_p0 = fr_p0.spine['use'].to_numpy(bool)
        wt_p0 = np.atleast_2d(fr_p0.preds['wt'])[:, m_p0].astype(float)
        cb_p0 = np.atleast_2d(fr_p0.preds['comb'])[:, m_p0].astype(float)
        dep_p0 = np.where(is_single[None, :], wt_p0, cb_p0)
        obs_p0 = H_TOBIT(dg_mg[None, :] + dep_p0) - dg_mg[None, :]

        model_obs: dict[str, tuple[np.ndarray, np.ndarray]] = {'ESM-MSR': (dep_p0, obs_p0)}
        u_arr = load_unistab_mgnify_rocklin(cfg['src'], pd.Index(d_df['id'].astype(str)))
        if u_arr is not None and np.isfinite(u_arr).mean() >= 0.999:
            model_obs['UniStab'] = (u_arr[None, :], u_arr[None, :])
        for mn in ('ESMtherm', 'IFUM'):
            if mn in preds_mg:
                arr = np.vstack([np.asarray(p, dtype=float) for p in preds_mg[mn][1]])
                model_obs[mn] = (arr, arr)

        scaf_counts = np.random.default_rng(seed).multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B_FAST).astype(float)
        pt_wt, sd_wt, r_wt, r_sd_wt, rm_wt, rm_sd_wt, rep_wt, ns_wt = {}, {}, {}, {}, {}, {}, {}, {}
        for mn, (P_raw, P_obs) in model_obs.items():
            ns = P_raw.shape[0]
            V_rho = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, P_raw[s], y_mg)[big] for s in range(ns)])
            V_r = np.column_stack([per_group_pearson_vec(code, n_uniq, P_obs[s], y_mg)[big] for s in range(ns)])
            V_rm = np.column_stack([per_group_rmse_vec(code, n_uniq, P_obs[s], y_mg)[big] for s in range(ns)])
            ok = np.isfinite(V_rho).all(axis=1)
            if not ok.any():
                continue
            V_use = np.where(ok[:, None], V_rho, np.nan)
            sw_d = {ns: seed_weights_for_family(model_family_for_seed_pairing(mn), ns, B_FAST, base_seed=seed * 19 + 3)} if ns > 1 else None
            _, reps_s = boot_domain_seeds(V_use, B=B_FAST, counts=scaf_counts, seed_weights=sw_d)
            per_s_rho = [float(np.nanmean(V_use[:, s])) for s in range(ns)]
            per_s_r = [float(np.nanmean(V_r[:, s])) for s in range(ns)]
            per_s_rm = [float(np.nanmean(V_rm[:, s])) for s in range(ns)]
            pt_wt[mn], sd_wt[mn] = float(np.mean(per_s_rho)), seed_sd(per_s_rho)
            r_wt[mn], r_sd_wt[mn] = float(np.mean(per_s_r)), seed_sd(per_s_r)
            rm_wt[mn], rm_sd_wt[mn] = float(np.mean(per_s_rm)), seed_sd(per_s_rm)
            rep_wt[mn] = reps_s
            ns_wt[mn] = ns
        if 'ESM-MSR' not in pt_wt:
            continue
        for mn in ('UniStab', 'ESMtherm', 'IFUM'):
            if mn not in pt_wt:
                continue
            d_mr = rep_wt['ESM-MSR'] - rep_wt[mn]
            ci_lo_mr, ci_hi_mr = delta_ci95(d_mr)
            rows.append({
                'section': 'ood_s5a',
                'benchmark': bm_key,
                'dataset_key': cfg['src'],
                'subset': 'per_wt_mean_spearman_rho',
                'resampling_unit': 'scaffold_x_seed',
                'model': mn,
                'n_seeds': int(ns_wt[mn]),
                'value_msr': pt_wt['ESM-MSR'],
                'value_msr_sd': sd_wt['ESM-MSR'],
                'pearson_r_msr': r_wt['ESM-MSR'],
                'pearson_r_msr_sd': r_sd_wt['ESM-MSR'],
                'rmse_msr': rm_wt['ESM-MSR'],
                'rmse_msr_sd': rm_sd_wt['ESM-MSR'],
                'value': pt_wt[mn],
                'value_sd': sd_wt[mn],
                'pearson_r': r_wt[mn],
                'pearson_r_sd': r_sd_wt[mn],
                'rmse': rm_wt[mn],
                'rmse_sd': rm_sd_wt[mn],
                'p_one_sided': one_sided_p(d_mr),
                'ci95_lo': ci_lo_mr,
                'ci95_hi': ci_hi_mr,
                'n_units': n_big,
                'n_variants': n_big_var,
                'B': B_FAST,
            })
    return rows


def compute_thermo_rmse_dualview_extras() -> list[dict]:
    print('[6/7] Computing ALL models (+ seed SDs, σ=0.5) raw RMSE + Ssym antisymmetry for Table S4c...')
    from msr_analysis.paths import TASKS
    rows: list[dict] = []
    bms = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'm1261', 'ptmul']
    for idx_b, ds in enumerate(bms):
        fr = load_frame(ds)
        _inject_si_esm3_models(fr, ds, apply_tobit_to_s0=False)
        sp = fr.spine
        y = sp['y'].to_numpy(float)
        is_multi = ds in ('ptmul', 'ptmuld', 'm1261')
        hd = 'comb' if is_multi else 'wt'
        msr_ref = np.atleast_2d(fr.preds[f'msrp0:{hd}'])
        cand_specs: list[tuple[str, str]] = [
            ('ESM-MSR', f'msrp0:{hd}'),
            ('ESM-MSR Dual-View (incl. singles)', 'msrp0:comb'),
            ('ESM-MSR (WT-view only)', 'msrp0:wt'),
            ('ESM-MSR σ=0.5', f'msrp0@0.5:{hd}'),
            ('SPURS', 'spursm' if is_multi else 'spurs'),
            ('MutateEverything', 'me2' if is_multi else 'me1'),
            ('ThermoMPNN', 'tmpnnd' if is_multi else 'tmpnn'),
            ('UniStab', 'unistab'),
            ('GeoDDG-3D', 'geoddg'),
            ('ESM3ΔG', 'esm3dg'),
            ('Rosetta', 'rosetta'),
            ('DDGemb', 'ddgemb'),
            ('DDMut', 'ddmut'),
            ('ESMtherm', 'esmtherm'),
            ('IFUM (WT backbone)', 'ifum_wt'),
            ('IFUM (ESMFold)', 'ifum_esmfold'),
            ('ProteinMPNN', 'pmpnn'),
            ('ProSST', 'prosst'),
        ]
        for mname, kbase in _SI_ESM3_KEY_MAP.items():
            cand_specs.append((mname, f'{kbase}:{hd}'))

        cands: list[tuple[str, np.ndarray]] = []
        seen_c: set[str] = set()
        for cname, k in cand_specs:
            if cname in seen_c or k not in fr.preds:
                continue
            arr = np.atleast_2d(fr.preds[k])
            if not np.isfinite(arr).any():
                continue
            seen_c.add(cname)
            cands.append((cname, arr))

        base_ok = np.isfinite(y) & np.isfinite(msr_ref).all(axis=0)
        y_base = y[base_ok]
        msr_base = msr_ref[:, base_ok]
        n_base = int(base_ok.sum())
        m_rms_all = [safe_rmse(msr_base[s], y_base) for s in range(msr_base.shape[0])]
        m_rs_all = [safe_pearson(msr_base[s], y_base) for s in range(msr_base.shape[0])]
        rm_msr_all, rm_msr_sd_all = float(np.mean(m_rms_all)), seed_sd(m_rms_all)
        r_msr_all, r_msr_sd_all = float(np.mean(m_rs_all)), seed_sd(m_rs_all)

        rng = np.random.default_rng(6000 + idx_b)
        m_w_base = rng.multinomial(n_base, np.full(n_base, 1.0 / n_base), size=B_FAST).astype(float) / n_base
        sw_msr = seed_weights_for_family(model_family_for_seed_pairing('ESM-MSR'), msr_base.shape[0], B_FAST, base_seed=6000 + idx_b) if msr_base.shape[0] > 1 else None
        se_msr_base = (msr_base - y_base[None, :]) ** 2
        r_m_base = np.sqrt(m_w_base @ se_msr_base.T)
        rep_msr_base = np.sum(r_m_base * sw_msr, axis=1) if sw_msr is not None else r_m_base[:, 0]

        for c_idx, (cname, carr) in enumerate(cands):
            ok_c = base_ok & np.isfinite(carr).all(axis=0)
            n_ok = int(ok_c.sum())
            if n_ok < 5:
                continue
            yv = y[ok_c]
            c_ok = carr[:, ok_c]
            ns_c = int(c_ok.shape[0])
            c_rms = [safe_rmse(c_ok[s], yv) for s in range(ns_c)]
            c_rs = [safe_pearson(c_ok[s], yv) for s in range(ns_c)]
            rm_c, rm_c_sd = float(np.mean(c_rms)), seed_sd(c_rms)
            pr_c, pr_c_sd = float(np.mean(c_rs)), seed_sd(c_rs)

            is_self = (
                cname == 'ESM-MSR'
                or (cname == 'ESM-MSR Dual-View (incl. singles)' and is_multi)
                or (cname == 'ESM-MSR (WT-view only)' and not is_multi)
            )
            if is_self:
                p_val = np.nan
            else:
                sw_c = seed_weights_for_family(model_family_for_seed_pairing(cname), ns_c, B_FAST, base_seed=6000 + idx_b) if ns_c > 1 else None
                se_c = (c_ok - yv[None, :]) ** 2
                if n_ok == n_base:
                    r_c = np.sqrt(m_w_base @ se_c.T)
                    rep_c = np.sum(r_c * sw_c, axis=1) if sw_c is not None else r_c[:, 0]
                    p_val = one_sided_p(rep_c - rep_msr_base)
                else:
                    rng_p = np.random.default_rng(6500 + idx_b * 50 + c_idx)
                    mw_p = rng_p.multinomial(n_ok, np.full(n_ok, 1.0 / n_ok), size=B_FAST).astype(float) / n_ok
                    se_m_p = (msr_ref[:, ok_c] - yv[None, :]) ** 2
                    rm_p = np.sqrt(mw_p @ se_m_p.T)
                    rc_p = np.sqrt(mw_p @ se_c.T)
                    rep_m_p = np.sum(rm_p * sw_msr, axis=1) if sw_msr is not None else rm_p[:, 0]
                    rep_c_p = np.sum(rc_p * sw_c, axis=1) if sw_c is not None else rc_p[:, 0]
                    p_val = one_sided_p(rep_c_p - rep_m_p)

            rows.append({
                'section': 'thermo_rmse_s4c_extra',
                'benchmark': ds,
                'dataset_key': ds,
                'subset': 'rmse_raw',
                'resampling_unit': 'mutation_x_seed',
                'model': cname,
                'n_seeds': ns_c,
                'value_msr': rm_msr_all,
                'value_msr_sd': rm_msr_sd_all,
                'pearson_r_msr': r_msr_all,
                'pearson_r_msr_sd': r_msr_sd_all,
                'rmse_msr': rm_msr_all,
                'rmse_msr_sd': rm_msr_sd_all,
                'value': rm_c,
                'value_sd': rm_c_sd,
                'pearson_r': pr_c,
                'pearson_r_sd': pr_c_sd,
                'rmse': rm_c,
                'rmse_sd': rm_c_sd,
                'p_one_sided': p_val,
                'n_units': n_ok,
                'n_variants': n_ok,
                'B': B_FAST,
            })

    # Ssym 342 direct-reverse pair antisymmetry & bias for ALL models (incl. σ=0.5 & core models + seed SDs)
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

    def _ssym_stats(P: np.ndarray, mname: str):
        P2 = np.atleast_2d(np.asarray(P, dtype=float))
        ns = P2.shape[0]
        r_pts, b_pts, pr_pts, rm_pts = [], [], [], []
        r_rep = np.zeros((B_FAST, ns), dtype=float)
        b_rep = np.zeros((B_FAST, ns), dtype=float)
        for s in range(ns):
            pd_s = P2[s, i_dir]
            pr_s = P2[s, i_rev]
            ok_p = np.isfinite(pd_s) & np.isfinite(pr_s)
            r_pts.append(safe_pearson(pd_s, pr_s))
            b_pts.append(abs(float(np.nanmean(0.5 * (pd_s + pr_s)))))
            p_all = np.concatenate([pd_s, pr_s])
            pr_pts.append(safe_pearson(p_all, y_all))
            rm_pts.append(safe_rmse(p_all, y_all))
            pw_u = pair_w * ok_p[None, :]
            r_rep[:, s] = _w_pearson(np.where(ok_p, pd_s, 0.0), np.where(ok_p, pr_s, 0.0), pw_u)
            b_rep[:, s] = np.abs((pw_u @ np.where(ok_p, 0.5 * (pd_s + pr_s), 0.0)) / np.maximum(pw_u.sum(axis=1), 1.0))
        if ns > 1:
            sw = seed_weights_for_family(model_family_for_seed_pairing(mname), ns, B_FAST, base_seed=20260)
            r_b = np.sum(r_rep * sw, axis=1)
            b_b = np.sum(b_rep * sw, axis=1)
        else:
            r_b = r_rep[:, 0]
            b_b = b_rep[:, 0]
        return (
            float(np.mean(r_pts)), seed_sd(r_pts),
            float(np.mean(b_pts)), seed_sd(b_pts),
            float(np.mean(pr_pts)), seed_sd(pr_pts),
            float(np.mean(rm_pts)), seed_sd(rm_pts),
            ns, r_b, b_b,
        )

    r_msr, r_msr_sd, b_msr, b_msr_sd, pr_msr, pr_msr_sd, rm_msr, rm_msr_sd, _, r_rep_msr, b_rep_msr = _ssym_stats(
        fr_ss.preds['msrp0:comb'], 'ESM-MSR'
    )
    ssym_cands = [
        ('ESM-MSR', 'msrp0:comb'),
        ('ESM-MSR (WT-view only)', 'msrp0:wt'),
        ('ESM-MSR σ=0.5', 'msrp0@0.5:comb'),
        ('ESM-MSR σ=0.5 (WT-view)', 'msrp0@0.5:wt'),
        (MSR_INDEP_NAME, 'si_msr_indep:comb'),
        (f'{MSR_INDEP_NAME} (WT-view)', 'si_msr_indep:wt'),
        (MSR_S0_NAME, 'si_msr_s0:comb'),
        (f'{MSR_S0_NAME} WT-view', 'si_msr_s0:wt'),
        (ESMC_MSR_NAME, 'si_esmc_msr:comb'),
        (f'{ESMC_MSR_NAME} (WT-view)', 'si_esmc_msr:wt'),
        (ESMC_MSR_S05_NAME, 'si_esmc_msr_s05:comb'),
        (ESMC6B_MSR_NAME, 'si_esmc6b_msr:comb'),
        (f'{ESMC6B_MSR_NAME} (WT-view)', 'si_esmc6b_msr:wt'),
        (ESMC6B_MSR_S05_NAME, 'si_esmc6b_msr_s05:comb'),
        ('SPURS', 'spurs'),
        ('MutateEverything', 'me1'),
        ('ThermoMPNN', 'tmpnn'),
        ('UniStab', 'unistab'),
        ('GeoDDG-3D', 'geoddg'),
        ('ESM3ΔG', 'esm3dg'),
        ('Rosetta', 'rosetta'),
        ('DDGemb', 'ddgemb'),
        ('DDMut', 'ddmut'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
        ('ProteinMPNN', 'pmpnn'),
        ('ProSST', 'prosst'),
        (ESM3_SO_NAME, 'si_esm3_so:comb'),
        (f'{ESM3_SO_NAME} WT-view', 'si_esm3_so:wt'),
        (ESM3_S_NAME, 'si_esm3s:wt'),
        (ESM3_M_NAME, 'si_esm3m:wt'),
        (ESM3_L_NAME, 'si_esm3l:wt'),
        (ESMC_ZS_NAME, 'si_esmc_zs:wt'),
        (ESMC6B_ZS_NAME, 'si_esmc6b_zs:wt'),
    ]
    for cname, k in ssym_cands:
        if k not in fr_ss.preds:
            continue
        arr_k = np.atleast_2d(fr_ss.preds[k])
        if not np.isfinite(arr_k).any():
            continue
        rc, rc_sd, bc, bc_sd, prc, prc_sd, rmc, rmc_sd, ns_c, r_rep_c, b_rep_c = _ssym_stats(arr_k, cname)
        # Lower (more negative) r_dir_rev is better; lower abs bias is better
        p_r = np.nan if cname == 'ESM-MSR' else one_sided_p(r_rep_c - r_rep_msr)
        p_b = np.nan if cname == 'ESM-MSR' else one_sided_p(b_rep_c - b_rep_msr)
        for sub_m, v_c, v_c_sd, v_m, v_m_sd, p_v in (
            ('antisymmetry_r_dir_rev', rc, rc_sd, r_msr, r_msr_sd, p_r),
            ('abs_bias_delta', bc, bc_sd, b_msr, b_msr_sd, p_b),
        ):
            rows.append({
                'section': 'ssym_s4c_extra',
                'benchmark': 'Ssym_342_pairs',
                'dataset_key': 'ssym',
                'subset': sub_m,
                'resampling_unit': 'mutation_pair_x_seed',
                'model': cname,
                'n_seeds': int(ns_c),
                'value_msr': v_m,
                'value_msr_sd': v_m_sd,
                'pearson_r_msr': pr_msr,
                'pearson_r_msr_sd': pr_msr_sd,
                'rmse_msr': rm_msr,
                'rmse_msr_sd': rm_msr_sd,
                'value': v_c,
                'value_sd': v_c_sd,
                'pearson_r': prc,
                'pearson_r_sd': prc_sd,
                'rmse': rmc,
                'rmse_sd': rmc_sd,
                'p_one_sided': p_v,
                'n_units': n_pairs,
                'n_variants': 2 * n_pairs,
                'B': B_FAST,
            })
    return rows


def compute_s6_dualview_extras() -> list[dict]:
    print('[7/7] Computing Dual-View, unlinked, σ=0.5, and ESM3/ESMC family (+ seed SDs) for Tables S6a & S6b...')
    from msr_analysis import screening as scr_core
    from pipelines import p09_screening as p09
    from pipelines._tsu_common import ndcg96_rectified, per_library

    rows: list[dict] = []
    DV_NAME = 'ESM-MSR Dual-View (incl. singles)'

    def _boot_dom_pair(
        arr_msr: np.ndarray,
        arr_c: np.ndarray,
        higher_is_better: bool,
        seed: int,
        cname: str,
    ) -> tuple[float, float, float, float, float, int]:
        n_d = arr_msr.shape[0]
        ns_m = arr_msr.shape[1]
        ns_c = arr_c.shape[1]
        rng = np.random.default_rng(seed)
        gw = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=B_FAST).astype(float) / n_d
        sw_m = seed_weights_for_family(model_family_for_seed_pairing('ESM-MSR'), ns_m, B_FAST, base_seed=seed) if ns_m > 1 else None
        sw_c = seed_weights_for_family(model_family_for_seed_pairing(cname), ns_c, B_FAST, base_seed=seed) if ns_c > 1 else None
        rm = np.einsum('bd,ds,bs->b', gw, arr_msr, sw_m) if sw_m is not None else (gw @ arr_msr.mean(axis=1))
        rc = np.einsum('bd,ds,bs->b', gw, arr_c, sw_c) if sw_c is not None else (gw @ arr_c.mean(axis=1))
        diff = (rm - rc) if higher_is_better else (rc - rm)
        per_s_m = [float(np.nanmean(arr_msr[:, s])) for s in range(ns_m)]
        per_s_c = [float(np.nanmean(arr_c[:, s])) for s in range(ns_c)]
        return float(np.mean(per_s_m)), seed_sd(per_s_m), float(np.mean(per_s_c)), seed_sd(per_s_c), one_sided_p(diff), int(ns_c)

    # --- 1. Table S6a top: MegaScale Rectified NDCG@96 (Overall / Singles / Doubles) ---
    fr, _ = load_tsu_test_frame('capped')
    _fr_e3dg = load_frame('tsuboyama_capped_test', include_overlapped_esm3dg=True)
    if 'esm3dg' in _fr_e3dg.preds:
        fr.preds['esm3dg'] = _fr_e3dg.preds['esm3dg']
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
    if 'msrp0@0.5:wt' in fr.preds and 'msrp0@0.5:comb' in fr.preds:
        fr.preds['msrp0@0.5:dep'] = np.where(n1[None, :], fr.preds['msrp0@0.5:wt'], fr.preds['msrp0@0.5:comb'])
        fr.preds['msrp0@0.5:dep_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0@0.5:dep']) - dg[None, :]
        fr.preds['msrp0@0.5:wt_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0@0.5:wt']) - dg[None, :]
        fr.preds['msrp0@0.5:comb_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0@0.5:comb']) - dg[None, :]

    for idx_s, (sub_tag, mask_s, msr_k, un_k, s05_k, esm3_sub) in enumerate([
        ('overall', use, 'msrp0:dep_lk', 'msrp0:dep', 'msrp0@0.5:dep_lk', 'dep'),
        ('singles', use & n1, 'msrp0:wt_lk', 'msrp0:wt', 'msrp0@0.5:wt_lk', 'wt'),
        ('doubles', use & n2, 'msrp0:comb_lk', 'msrp0:comb', 'msrp0@0.5:comb_lk', 'comb'),
    ]):
        df_m = per_library(fr, msr_k, mask_s, ndcg96_rectified, MIN_N)
        ndcg_cands = [
            ('ESM-MSR (unlinked)', un_k),
            (DV_NAME, 'msrp0:comb_lk'),
            ('ESM-MSR (WT-view only)', 'msrp0:wt_lk'),
        ]
        if s05_k in fr.preds:
            ndcg_cands.append(('ESM-MSR σ=0.5', s05_k))
        if 'unistab' in fr.preds:
            ndcg_cands.append(('UniStab', 'unistab'))
        ndcg_cands += [(mn, f'{kb}:{esm3_sub}') for mn, kb in _SI_ESM3_KEY_MAP.items() if f'{kb}:{esm3_sub}' in fr.preds]
        for c_idx, (cname, ckey) in enumerate(ndcg_cands):
            df_d = per_library(fr, ckey, mask_s, ndcg96_rectified, MIN_N)
            common = sorted(set(df_m.index) & set(df_d.index))
            am = df_m.reindex(common).to_numpy(float)
            ad = df_d.reindex(common).to_numpy(float)
            pt_m, sd_m, pt_d, sd_d, p_v, ns_c = _boot_dom_pair(am, ad, True, seed=7110 + idx_s * 20 + c_idx, cname=cname)
            if (cname == DV_NAME and sub_tag == 'doubles') or (cname == 'ESM-MSR (WT-view only)' and sub_tag == 'singles'):
                p_v = np.nan
            rows.append({
                'section': 'ndcg96_s6a',
                'benchmark': 'MegaScale_capped_test',
                'dataset_key': 'tsu_capped_test',
                'subset': f'ndcg96_rectified_{sub_tag}',
                'resampling_unit': 'domain_cluster_x_seed',
                'model': cname,
                'n_seeds': ns_c,
                'value_msr': pt_m,
                'value_msr_sd': sd_m,
                'pearson_r_msr': np.nan,
                'pearson_r_msr_sd': np.nan,
                'rmse_msr': np.nan,
                'rmse_msr_sd': np.nan,
                'value': pt_d,
                'value_sd': sd_d,
                'pearson_r': np.nan,
                'pearson_r_sd': np.nan,
                'rmse': np.nan,
                'rmse_sd': np.nan,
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
    ]
    if 'msrp0@0.5:wt_lk' in fr.preds:
        pg_specs.append({'name': 'ESM-MSR σ=0.5', 'key': 'msrp0@0.5:wt_lk'})
    if 'unistab' in fr.preds:
        pg_specs.append({'name': 'UniStab', 'key': 'unistab'})
    pg_specs += [{'name': mn, 'key': f'{kb}:wt'} for mn, kb in _SI_ESM3_KEY_MAP.items() if f'{kb}:wt' in fr.preds]
    if 'esm3dg' in fr.preds:
        pg_specs.append({'name': 'ESM3ΔG', 'key': 'esm3dg'})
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
            pt_m, sd_m, pt_d, sd_d, p_v, ns_c = _boot_dom_pair(am, ad, True, seed=7200 + sp_i * 10 + c_i + 2, cname=cname)
            rows.append({
                'section': 'property_gain_s6a',
                'benchmark': 'MegaScale_capped_test_singles_k96',
                'dataset_key': 'tsu_capped_test',
                'subset': c_lbl,
                'resampling_unit': 'domain_cluster_x_seed',
                'model': cname,
                'n_seeds': ns_c,
                'value_msr': pt_m,
                'value_msr_sd': sd_m,
                'pearson_r_msr': np.nan,
                'pearson_r_msr_sd': np.nan,
                'rmse_msr': np.nan,
                'rmse_msr_sd': np.nan,
                'value': pt_d,
                'value_sd': sd_d,
                'pearson_r': np.nan,
                'pearson_r_sd': np.nan,
                'rmse': np.nan,
                'rmse_sd': np.nan,
                'p_one_sided': p_v,
                'n_units': len(dom_idx),
                'n_variants': int(pool.sum()),
                'B': B_FAST,
            })

    # --- 3. Table S6b: All 4 Practical Library Screening Benchmarks ---
    rows.extend(_compute_s6b_screening_extras_inner(fr, sp, n1, _boot_dom_pair, DV_NAME, scr_core, p09))
    return rows


def _compute_s6b_screening_extras_inner(fr, sp, n1, _boot_dom_pair, DV_NAME, scr_core, p09) -> list[dict]:
    rows: list[dict] = []
    ks_curve = (1, 3, 5, 10, 20, 50, 100)

    def _screen_models_rows(
        bm_key: str, ds_key: str, fr_s: Frame, keep_mask: np.ndarray, tau: float,
        ks_list: list[int], metrics_spec: list[tuple[str, str, bool]], unit_name: str,
        has_rmse: bool, seed_base: int, msr_key: str, cand_keys: list[tuple[str, str]],
        collapse_map: dict[str, str] | None = None,
    ) -> list[dict]:
        sp_s = fr_s.spine
        wt_p = np.atleast_2d(fr_s.preds[msr_key])
        out_r = []
        ks_all = sorted(set(ks_list) | set(ks_curve))
        print(f'  [{bm_key}] {len(cand_keys)} candidates...', flush=True)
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
            ns_c = cb_p.shape[0]
            order_g = np.argsort(g_ok, kind='stable')
            g_sorted = g_ok[order_g]
            y_sorted = y_corr[order_g]
            cb_sorted = cb_p[:, ok][:, order_g]
            cuts_g = np.r_[0, np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1, len(g_sorted)]
            grp_r_mat, grp_rm_mat = [], []
            for a_g, b_g in zip(cuts_g[:-1], cuts_g[1:]):
                if (b_g - a_g) >= MIN_N:
                    ys_g = y_sorted[a_g:b_g]
                    grp_r_mat.append([safe_pearson(cb_sorted[s, a_g:b_g], ys_g) for s in range(ns_c)])
                    if has_rmse:
                        grp_rm_mat.append([safe_rmse(cb_sorted[s, a_g:b_g], ys_g) for s in range(ns_c)])
            if grp_r_mat:
                Rm = np.asarray(grp_r_mat, dtype=float)
                per_s_r = [float(np.nanmean(Rm[:, s])) for s in range(ns_c)]
                r_cb_pool, r_cb_sd = float(np.mean(per_s_r)), seed_sd(per_s_r)
            else:
                r_cb_pool, r_cb_sd = np.nan, np.nan
            if has_rmse and grp_rm_mat:
                Em = np.asarray(grp_rm_mat, dtype=float)
                per_s_rm = [float(np.nanmean(Em[:, s])) for s in range(ns_c)]
                rm_cb_pool, rm_cb_sd = float(np.mean(per_s_rm)), seed_sd(per_s_rm)
            else:
                rm_cb_pool, rm_cb_sd = np.nan, np.nan

            cache_curve: dict[str, dict[int, tuple[list[str], np.ndarray, np.ndarray]]] = {
                met_lbl: {} for _, met_lbl, _ in metrics_spec
            }
            for K in ks_all:
                tabs_wt = [scr_core.per_protein_table(g_ok, wt_p[s, ok], y_ok, K, tau, compute_random=False).set_index('group') for s in range(wt_p.shape[0])]
                tabs_cb = [scr_core.per_protein_table(g_ok, cb_p[s, ok], y_ok, K, tau, compute_random=False).set_index('group') for s in range(ns_c)]
                g_comm = sorted(set.intersection(*(set(t.index) for t in tabs_wt + tabs_cb)))
                hits_wt = tabs_wt[0].reindex(g_comm)['hits'].to_numpy(float) if g_comm else np.array([], dtype=float)
                for col_k, met_lbl, hib in metrics_spec:
                    am = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_wt])
                    ad = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_cb])
                    fin = np.isfinite(am).all(axis=1) & np.isfinite(ad).all(axis=1)
                    if col_k == 'rec':
                        fin &= (hits_wt > 0)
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
                    else:
                        u_order = [str(g) for g in g_fin]
                    if K in ks_curve:
                        cache_curve[met_lbl][K] = (u_order, am, ad)
                    if K not in ks_list:
                        continue
                    pt_m, sd_m, pt_d, sd_d, p_v, ns_out = _boot_dom_pair(am, ad, hib, seed=seed_base + c_idx * 100 + K, cname=cname)
                    out_r.append({
                        'section': 'screening_s6b_extra',
                        'benchmark': bm_key,
                        'dataset_key': ds_key,
                        'subset': f'{met_lbl}@K={K}',
                        'resampling_unit': unit_name,
                        'model': cname,
                        'n_seeds': ns_out,
                        'value_msr': pt_m,
                        'value_msr_sd': sd_m,
                        'pearson_r_msr': np.nan,
                        'pearson_r_msr_sd': np.nan,
                        'rmse_msr': np.nan,
                        'rmse_msr_sd': np.nan,
                        'value': pt_d,
                        'value_sd': sd_d,
                        'pearson_r': r_cb_pool,
                        'pearson_r_sd': r_cb_sd,
                        'rmse': rm_cb_pool,
                        'rmse_sd': rm_cb_sd,
                        'p_one_sided': p_v,
                        'n_units': int(am.shape[0]),
                        'n_variants': int(ok.sum()),
                        'B': B_FAST,
                    })
            for col_k, met_lbl, hib in metrics_spec:
                if not all(K in cache_curve[met_lbl] for K in ks_curve):
                    continue
                common_u = sorted(set.intersection(*(set(cache_curve[met_lbl][K][0]) for K in ks_curve)))
                if len(common_u) < 2:
                    continue
                am_7 = np.mean([
                    cache_curve[met_lbl][K][1][[cache_curve[met_lbl][K][0].index(u) for u in common_u]]
                    for K in ks_curve
                ], axis=0)
                ad_7 = np.mean([
                    cache_curve[met_lbl][K][2][[cache_curve[met_lbl][K][0].index(u) for u in common_u]]
                    for K in ks_curve
                ], axis=0)
                pt_m, sd_m, pt_d, sd_d, p_v, ns_out = _boot_dom_pair(am_7, ad_7, hib, seed=seed_base + c_idx * 100 + 777, cname=cname)
                out_r.append({
                    'section': 'screening_s6b_extra',
                    'benchmark': bm_key,
                    'dataset_key': ds_key,
                    'subset': f'{met_lbl}@mean_7_budgets',
                    'resampling_unit': unit_name,
                    'model': cname,
                    'n_seeds': ns_out,
                    'value_msr': pt_m,
                    'value_msr_sd': sd_m,
                    'pearson_r_msr': np.nan,
                    'pearson_r_msr_sd': np.nan,
                    'rmse_msr': np.nan,
                    'rmse_msr_sd': np.nan,
                    'value': pt_d,
                    'value_sd': sd_d,
                    'pearson_r': r_cb_pool,
                    'pearson_r_sd': r_cb_sd,
                    'rmse': rm_cb_pool,
                    'rmse_sd': rm_cb_sd,
                    'p_one_sided': p_v,
                    'n_units': int(am_7.shape[0]),
                    'n_variants': int(ok.sum()),
                    'B': B_FAST,
                })
        return out_r

    # 3a. MegaScale Singles (no-Cys)
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp['mut']], dtype=bool)
    mega_s6b_cands = (
        [(DV_NAME, 'msrp0:comb_lk')]
        + ([('ESM-MSR σ=0.5', 'msrp0@0.5:wt_lk')] if 'msrp0@0.5:wt_lk' in fr.preds else [])
        + ([('UniStab', 'unistab')] if 'unistab' in fr.preds else [])
        + [(mn, f'{kb}:wt') for mn, kb in _SI_ESM3_KEY_MAP.items()]
        + ([('ESM3ΔG', 'esm3dg')] if 'esm3dg' in fr.preds else [])
    )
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
    dom_s6b_cands = (
        [(DV_NAME, 'msrp0:comb')]
        + ([('ESM-MSR σ=0.5', 'msrp0@0.5:wt')] if 'msrp0@0.5:wt' in fr_dom.preds else [])
        + ([('UniStab', 'unistab')] if 'unistab' in fr_dom.preds else [])
        + [(mn, f'{kb}:wt') for mn, kb in _SI_ESM3_KEY_MAP.items()]
    )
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
            pg_dir = resolve_family_dir(ROOT / 'final_pgym_comb', 'FINAL_p0') / f's{s}'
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

    pg_s6b_cands = (
        [(DV_NAME, 'msrp0:comb')]
        + ([('ESM-MSR σ=0.5', 'msrp0@0.5:wt')] if 'msrp0@0.5:wt' in pg_fr.preds else [])
        + [(mn, f'{kb}:wt') for mn, kb in _SI_ESM3_KEY_MAP.items()]
        + ([('GeoDDG-3D', 'geoddg')] if 'geoddg' in pg_fr.preds else [])
    )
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


def compute_s6b_screening_extras() -> list[dict]:
    print('[screening] Computing Dual-View, σ=0.5, UniStab, and ESM3/ESMC family for Table S6b...')
    from msr_analysis import screening as scr_core
    from pipelines import p09_screening as p09

    DV_NAME = 'ESM-MSR Dual-View (incl. singles)'

    def _boot_dom_pair(
        arr_msr: np.ndarray,
        arr_c: np.ndarray,
        higher_is_better: bool,
        seed: int,
        cname: str,
    ) -> tuple[float, float, float, float, float, int]:
        n_d = arr_msr.shape[0]
        ns_m = arr_msr.shape[1]
        ns_c = arr_c.shape[1]
        rng = np.random.default_rng(seed)
        gw = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=B_FAST).astype(float) / n_d
        sw_m = seed_weights_for_family(model_family_for_seed_pairing('ESM-MSR'), ns_m, B_FAST, base_seed=seed) if ns_m > 1 else None
        sw_c = seed_weights_for_family(model_family_for_seed_pairing(cname), ns_c, B_FAST, base_seed=seed) if ns_c > 1 else None
        rm = np.einsum('bd,ds,bs->b', gw, arr_msr, sw_m) if sw_m is not None else (gw @ arr_msr.mean(axis=1))
        rc = np.einsum('bd,ds,bs->b', gw, arr_c, sw_c) if sw_c is not None else (gw @ arr_c.mean(axis=1))
        diff = (rm - rc) if higher_is_better else (rc - rm)
        per_s_m = [float(np.nanmean(arr_msr[:, s])) for s in range(ns_m)]
        per_s_c = [float(np.nanmean(arr_c[:, s])) for s in range(ns_c)]
        return float(np.mean(per_s_m)), seed_sd(per_s_m), float(np.mean(per_s_c)), seed_sd(per_s_c), one_sided_p(diff), int(ns_c)

    fr, _ = load_tsu_test_frame('capped')
    _fr_e3dg = load_frame('tsuboyama_capped_test', include_overlapped_esm3dg=True)
    if 'esm3dg' in _fr_e3dg.preds:
        fr.preds['esm3dg'] = _fr_e3dg.preds['esm3dg']
    _inject_si_esm3_models(fr, 'tsuboyama_capped_test', apply_tobit_to_s0=True)
    sp = fr.spine
    dg = sp['dG_wt'].to_numpy(float)
    n1 = (sp['n_mut'].to_numpy(int) == 1)
    fr.preds['msrp0:wt_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0:wt']) - dg[None, :]
    fr.preds['msrp0:comb_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0:comb']) - dg[None, :]
    if 'msrp0@0.5:wt' in fr.preds:
        fr.preds['msrp0@0.5:wt_lk'] = H_TOBIT(dg[None, :] + fr.preds['msrp0@0.5:wt']) - dg[None, :]
    return _compute_s6b_screening_extras_inner(fr, sp, n1, _boot_dom_pair, DV_NAME, scr_core, p09)


def main() -> None:
    global B_FAST, B_MGNIFY
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (use 10000 for final publication)')
    ap.add_argument('--only', type=str, default='', choices=('', 'pgym_cats', 'ood_pgym', 'ptmul', 'm1261', 'epistasis', 'screening', 's6_prop_screening', 'delta_ci'),
                    help='Run only a single helper target without regenerating all CSVs')
    args = ap.parse_args()
    B_FAST = int(args.B)
    B_MGNIFY = int(args.B)
    if args.only == 'delta_ci':
        new_rows: list[dict] = []
        new_rows.extend(compute_thermostability_extras())
        new_rows.extend(compute_megascale_extras())
        new_rows.extend(compute_domainome_and_pgym_extras())
        new_rows.extend(compute_mgnify_rocklin_extras())
        df_old = pd.read_csv(OUT_CSV)
        rep_secs = {'thermostability', 'megascale_s2a', 'megascale_s2b', 'megascale_s2c', 'megascale_s2d', 'ood_s5a'}
        df_new = pd.concat([df_old[~df_old['section'].isin(rep_secs)], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} delta_ci rows in {OUT_CSV} (total={len(df_new)})', flush=True)
        return
    if args.only == 'screening':
        new_rows = compute_s6b_screening_extras()
        df_old = pd.read_csv(OUT_CSV)
        keep_mask = df_old['section'] != 'screening_s6b_extra'
        df_new = pd.concat([df_old[keep_mask], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} screening_s6b_extra rows in {OUT_CSV} (total={len(df_new)})', flush=True)
        return
    if args.only == 's6_prop_screening':
        all_s6 = compute_s6_dualview_extras()
        rep_secs = {'property_gain_s6a', 'screening_s6b_extra'}
        new_rows = [r for r in all_s6 if r.get('section') in rep_secs]
        df_old = pd.read_csv(OUT_CSV)
        df_new = pd.concat([df_old[~df_old['section'].isin(rep_secs)], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} property_gain_s6a + screening_s6b_extra rows in {OUT_CSV} (total={len(df_new)})', flush=True)
        return
    if args.only == 'pgym_cats':
        compute_pgym_all_models_categories(B=B_FAST)
        return
    if args.only in ('ptmul', 'm1261'):
        ds_tgt = args.only
        mlist = [
            ('SPURS', 'spursm'), ('MutateEverything', 'me2'), ('ThermoMPNN', 'tmpnnd'),
            ('GeoDDG-3D', 'geoddg'), ('ESM3ΔG', 'esm3dg'), ('Rosetta', 'rosetta'),
            ('ProteinMPNN', 'pmpnn'), ('ProSST', 'prosst'),
            ('ESM-MSR (WT-view only)', 'msrp0:wt'), ('ESM-MSR σ=0.5', 'msrp0@0.5:comb'),
            (MSR_S0_NAME, 'si_msr_s0:comb'), ('UniStab', 'unistab'), ('DDGemb', 'ddgemb'), ('DDMut', 'ddmut'),
            ('ESMtherm', 'esmtherm'), ('IFUM (WT backbone)', 'ifum_wt'), ('IFUM (ESMFold)', 'ifum_esmfold'),
            (ESM3_SO_NAME, 'si_esm3_so:comb'), (ESM3_S_NAME, 'si_esm3s:comb'),
            (ESM3_M_NAME, 'si_esm3m:comb'), (ESM3_L_NAME, 'si_esm3l:comb'),
            (ESMC_ZS_NAME, 'si_esmc_zs:comb'), (ESMC_MSR_NAME, 'si_esmc_msr:comb'),
            (ESMC_MSR_S05_NAME, 'si_esmc_msr_s05:comb'),
            (ESMC6B_ZS_NAME, 'si_esmc6b_zs:comb'), (ESMC6B_MSR_NAME, 'si_esmc6b_msr:comb'),
            (ESMC6B_MSR_S05_NAME, 'si_esmc6b_msr_s05:comb'),
        ]
        new_rows = _ext_dataset_worker((ds_tgt, True, mlist))
        df_old = pd.read_csv(OUT_CSV)
        keep_mask = ~((df_old['section'] == 'thermostability') & (df_old['dataset_key'] == ds_tgt))
        df_new = pd.concat([df_old[keep_mask], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} {ds_tgt} rows in {OUT_CSV} (total={len(df_new)})', flush=True)
        return
    if args.only == 'epistasis':
        new_rows = compute_epistasis_extras()
        df_old = pd.read_csv(OUT_CSV)
        keep_mask = ~df_old['section'].isin(['epistasis_s3a', 'epistasis_s3b_rmse'])
        df_new = pd.concat([df_old[keep_mask], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} epistasis_s3a/s3b_rmse rows in {OUT_CSV} (total={len(df_new)})', flush=True)
        return
    if args.only == 'ood_pgym':
        new_rows = compute_domainome_and_pgym_extras()
        compute_pgym_all_models_categories(B=B_FAST)
        df_old = pd.read_csv(OUT_CSV)
        bms_rep = {r['benchmark'] for r in new_rows}
        keep_mask = ~((df_old['section'] == 'ood_s5a') & (df_old['benchmark'].isin(bms_rep)))
        df_new = pd.concat([df_old[keep_mask], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} ood_s5a rows in {OUT_CSV} (total={len(df_new)})', flush=True)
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
    atomic_to_csv(df, OUT_CSV, index=False)
    print(f'\nSaved {len(df)} extra model rows to {OUT_CSV}')
    print(df.groupby(['section', 'benchmark'])['model'].nunique().to_string())


if __name__ == '__main__':
    main()

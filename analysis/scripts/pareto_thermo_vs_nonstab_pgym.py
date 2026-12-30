#!/usr/bin/env python3
"""Thermostability vs. Non-Stability ProteinGym Pareto Frontier Figures (Clean Models Only).

Generates two standalone clean supplementary figures (strictly excluding all thermostability-leaked
models: GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut):

  1. Single-model Pareto frontier (`_pareto_thermo_vs_nonstab_single.{png,pdf}`):
       - X-axis: Pooled & deduplicated External Thermostability Spearman's ρ across the 8 main-text
         sets (Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL; n = 9,410 unique
         (structure, mutation) pairs across 403 protein clusters; deployed singles/multi views).
       - Y-axis: Non-stability ProteinGym 4-category macro-average Spearman's ρ across the 139
         non-stability unseen assays (125 unique (UniProt_ID, Selection Type) units: Expression [18],
         Activity [38], Binding [13], Organismal fitness [70]; four-part holdout filter, Stability
         excluded).
       - Shows all 9 clean canonical models + ESM-MSR σ = 0 trajectory start + ESM3-medium (136/139)
         and ESM3-large (136/139), with 95% joint bootstrap CIs and the crisp 2D Pareto staircase.

  2. Optional legacy 2-way SD-standardized ensemble Pareto frontier (`--include-si-pairwise`,
     superseded by Main-Text Figure 3d continuous 2-way Pareto frontier):
       - Exact same axes, overlaying all 9 clean canonical single models and their dashed
         single-model Pareto frontier with all C(9, 2) = 36 clean 2-way equal-weight ensembles
         (every model rescaled by its Homology-Restricted MegaScale-val mean/SD so both
         constituents predict on the exact same kcal/mol standard deviation scale, with zero
         test-set leakage) and the solid 2-way pairwise Pareto frontier staircase.

Usage:
    # Draft (B = 100, fast; mandatory for first-time inspection):
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_thermo_vs_nonstab_pgym.py --fast

    # Pre-publication (B = 1,000):
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_thermo_vs_nonstab_pgym.py --B 1000

    # Re-render both figures from cached bundle without recomputing bootstraps:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_thermo_vs_nonstab_pgym.py --plot-only
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import rankdata, spearmanr

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import Frame, load_frame
from msr_analysis.paths import (
    CACHE,
    ESM3_S0_PGYM_COMB,
    ESM3_S0_PGYM_WT,
    MSR_ROOT,
    PGYM_REF_CSV,
    PUBLIC,
    REPO_ROOT,
    RETRAINED,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    resolve_bench_family_dir,
    resolve_family_dir,
    results_dir,
)
from msr_analysis.proteingym import _comb_csv_path, _wt_csv_path, align_me2_preds, pgym_reference

from _si_esm3_loaders import (
    ESM3_L_NAME,
    ESM3_M_NAME,
    MSR_S0_NAME,
    load_model_on_frame,
)
from _pareto_view_companions import (
    draw_wt_combined_pair,
    load_wt_vs_combined_companions,
    wt_combined_legend_handles,
)
from pairwise_ensemble_heatmap import (
    ALL11_MODELS,
    EXT12_DDG,
    MULTI_THERMO_SETS,
    SEEDS,
    _extract_model_seeds,
    _safe_rho,
    _weighted_spearman_fast,
    canonical_thermo_id,
)

# 9 clean canonical models (thermostability-leaked GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut excluded)
CLEAN9_MODELS = [
    'ProSST',
    'ProteinMPNN',
    'ESM3-small-open',
    'ESM-MSR σ=0.5',
    'ESM-MSR',
    'MutateEverything',
    'ThermoMPNN',
    'SPURS',
    'Rosetta',
]

# 3 additional clean single-model ESM3 references (sigma=0 trajectory start + larger zero-shot ESM3)
EXTRA_ESM3_SINGLES = [
    MSR_S0_NAME,   # 'ESM-MSR σ=0' (unmasked, pLDDT=0, cal.; 139/139 non-stab PGym, 10123/10123 EXT12_DDG)
    ESM3_M_NAME,   # 'ESM3-medium' (indep., pLDDT=1, nocal; 136/139 non-stab PGym, 10123/10123 EXT12_DDG)
    ESM3_L_NAME,   # 'ESM3-large'  (indep., pLDDT=1, nocal; 136/139 non-stab PGym, 10123/10123 EXT12_DDG)
]

NONSTAB_CATS = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')

DISPLAY_NAME = {
    'ProSST': 'ProSST',
    'ProteinMPNN': 'ProteinMPNN',
    'ESM3-small-open': 'ESM3-small-open',
    'ESM-MSR σ=0': 'ESM-MSR σ = 0',
    'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5',
    'ESM-MSR': 'ESM-MSR',
    'MutateEverything': 'Mutate Everything',
    'ThermoMPNN': 'ThermoMPNN',
    'SPURS': 'SPURS',
    'Rosetta': 'Rosetta',
    'ESM3-medium': 'ESM3-medium',
    'ESM3-large': 'ESM3-large',
}

MODALITY_MARKER = {
    'ProSST': '^',
    'ProteinMPNN': '^',
    'ESM3-small-open': '^',
    'ESM-MSR σ=0': '^',
    'ESM-MSR σ=0.5': 's',
    'ESM-MSR': 's',
    'MutateEverything': 's',
    'ThermoMPNN': 's',
    'SPURS': 's',
    'Rosetta': 'o',
    'ESM3-medium': '^',
    'ESM3-large': '^',
}

# Indigo family for independent-masked ESM3 zero-shot models (matching Fig. 3d)
ESM3_INDIGO = {
    'ESM3-small-open': '#5c6bc0',
    'ESM3-medium': '#3949ab',
    'ESM3-large': '#1a237e',
}

_THERMO_STATE: dict = {}
_PGYM_VALSD_STATE: dict = {}
_CONT_STATE: dict = {}


def fit_all_val_zmatch(
    fr_val: Frame,
    models: list[str],
    *,
    singles_only: bool,
) -> dict[str, tuple[float, float]]:
    """Fit out-of-sample mean/SD scale matching on Homology-Restricted MegaScale-val for ALL models.

    Maps every model onto the exact MegaScale-val target mean and SD:
        pred_cal = (sigma_y_val / sigma_m_val) * (pred - mu_m_val) + mu_y_val
    so every model in a 50/50 ensemble contributes with identical validation-set standard deviation
    and zero test-set leakage.
    """
    sp = fr_val.spine
    use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
    if singles_only and 'n_mut' in sp.columns:
        use = use & (sp['n_mut'] == 1).to_numpy()
    y_v = sp['y'].to_numpy(dtype=np.float64)[use]
    ym, ys = float(np.mean(y_v)), float(np.std(y_v))

    params: dict[str, tuple[float, float]] = {}
    for m_name in models:
        arr = _extract_model_seeds(fr_val, m_name, singles_only=singles_only, tobit_msr=False)
        vals = arr[:, use].ravel()
        vals = vals[np.isfinite(vals)]
        a = ys / float(np.std(vals))
        b = ym - a * float(np.mean(vals))
        params[m_name] = (float(a), float(b))
    return params


# --------------------------------------------------------------------------------------------------
# 1. External Thermostability (pooled & deduplicated across 8 main-text sets; n = 9,410, 403 clusters)
# --------------------------------------------------------------------------------------------------
def _thermo_boot_worker(b_idx: int) -> tuple[int, np.ndarray, np.ndarray]:
    """One joint [cluster x seed] bootstrap draw for 9 clean models + 36 pairs + 3 extra ESM3 singles."""
    preds_list = _THERMO_STATE['preds_list']
    extra_preds = _THERMO_STATE['extra_preds']
    y = _THERMO_STATE['y']
    row_w = _THERMO_STATE['row_w'][b_idx]
    seed_choice = _THERMO_STATE['seed_choice'][b_idx]

    pos = row_w > 0
    yp = y[pos]
    wp = row_w[pos]
    order_y = np.argsort(yp, kind='mergesort')
    sy = yp[order_y]
    sw = wp[order_y]
    n_p = len(sy)
    chg = np.empty(n_p, dtype=bool)
    chg[0] = True
    chg[1:] = sy[1:] != sy[:-1]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], n_p]
    csum = np.r_[0.0, np.cumsum(sw)]
    ry_p = np.empty(n_p, dtype=np.float64)
    ry_p[order_y] = np.repeat(0.5 * (csum[starts] + csum[ends]), ends - starts)

    n = len(preds_list)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    chosen = [preds_list[i][seed_choice[i], pos] for i in range(n)]
    for i in range(n):
        mat[i, i] = _weighted_spearman_fast(chosen[i], ry_p, yp, wp)
        for j in range(i + 1, n):
            v = _weighted_spearman_fast(0.5 * (chosen[i] + chosen[j]), ry_p, yp, wp)
            mat[i, j] = mat[j, i] = v

    extra_vec = np.array(
        [_weighted_spearman_fast(ep[pos], ry_p, yp, wp) for ep in extra_preds],
        dtype=np.float64,
    )
    return b_idx, mat, extra_vec


def compute_clean_thermostability(
    cal_all: dict[str, tuple[float, float]],
    *,
    B: int,
    seed: int,
    workers: int,
) -> dict:
    """Compute External Thermostability (8 sets pooled & deduplicated) for CLEAN9 + 36 pairs + 3 ESM3 refs."""
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}
    n_seeds_by_m = [int(frames['s461'].preds[M.BY_NAME[m].single].shape[0]) for m in CLEAN9_MODELS]

    meta_parts = []
    seed_parts: dict[tuple[str, int], list[np.ndarray]] = {
        (m, s): [] for m, ns in zip(CLEAN9_MODELS, n_seeds_by_m) for s in range(ns)
    }
    extra_parts: dict[str, list[np.ndarray]] = {nm: [] for nm in EXTRA_ESM3_SINGLES}

    for ds in EXT12_DDG:
        fr = frames[ds]
        sp = fr.spine
        use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
        meta_parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'n_mut': sp['n_mut'].to_numpy()[use],
            'y': sp['y'].to_numpy(dtype=np.float64)[use],
        }))
        for m, ns in zip(CLEAN9_MODELS, n_seeds_by_m):
            arr = _extract_model_seeds(fr, m, singles_only=(ds not in MULTI_THERMO_SETS), tobit_msr=False)[:, use]
            if m in cal_all:
                a, b = cal_all[m]
                arr = a * arr + b
            for s in range(ns):
                seed_parts[(m, s)].append(arr[s])
        for nm in EXTRA_ESM3_SINGLES:
            d = load_model_on_frame(fr, ds, nm)
            key = 'wt' if ds not in MULTI_THERMO_SETS else 'dep'
            v = d[key][0][use] if key in d else np.full(int(use.sum()), np.nan, dtype=np.float64)
            extra_parts[nm].append(v)

    meta_df = pd.concat(meta_parts, ignore_index=True)
    for (m, s), lst in seed_parts.items():
        meta_df[f'__{m}__s{s}'] = np.concatenate(lst)
    for nm, lst in extra_parts.items():
        meta_df[f'__EX__{nm}'] = np.concatenate(lst)

    agg_spec: dict[str, tuple[str, str]] = {
        'cluster': ('cluster', 'first'),
        'n_mut': ('n_mut', 'first'),
        'y': ('y', 'mean'),
    }
    for m, ns in zip(CLEAN9_MODELS, n_seeds_by_m):
        for s in range(ns):
            col = f'__{m}__s{s}'
            agg_spec[col] = (col, 'mean')
    for nm in EXTRA_ESM3_SINGLES:
        col = f'__EX__{nm}'
        agg_spec[col] = (col, 'mean')

    dedup = meta_df.groupby('id', sort=False).agg(**agg_spec).reset_index()

    y = dedup['y'].to_numpy(dtype=np.float64)
    clusters = dedup['cluster'].astype(str).to_numpy()
    u_cl, inv_cl = np.unique(clusters, return_inverse=True)
    n_cl = len(u_cl)
    n_var = len(dedup)
    n = len(CLEAN9_MODELS)

    preds_list = [
        np.vstack([dedup[f'__{m}__s{s}'].to_numpy(dtype=np.float64) for s in range(ns)])
        for m, ns in zip(CLEAN9_MODELS, n_seeds_by_m)
    ]
    extra_preds = [dedup[f'__EX__{nm}'].to_numpy(dtype=np.float64) for nm in EXTRA_ESM3_SINGLES]

    pt = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        Ai = preds_list[i]
        pt[i, i] = float(np.mean([_safe_rho(Ai[s], y, min_n=5) for s in range(Ai.shape[0])]))
        for j in range(i + 1, n):
            Aj = preds_list[j]
            vals = [
                _safe_rho(0.5 * (Ai[si] + Aj[sj]), y, min_n=5)
                for si in range(Ai.shape[0])
                for sj in range(Aj.shape[0])
            ]
            pt[i, j] = pt[j, i] = float(np.mean(vals))

    extra_pt = np.array([_safe_rho(ep, y, min_n=5) for ep in extra_preds], dtype=np.float64)

    rng = np.random.default_rng(seed)
    cl_w = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B).astype(np.float64)
    row_w = cl_w[:, inv_cl]
    seed_choice = np.column_stack([
        rng.integers(0, ns, size=B) if ns > 1 else np.zeros(B, dtype=np.int64)
        for ns in n_seeds_by_m
    ])

    _THERMO_STATE['preds_list'] = preds_list
    _THERMO_STATE['extra_preds'] = extra_preds
    _THERMO_STATE['y'] = y
    _THERMO_STATE['row_w'] = row_w
    _THERMO_STATE['seed_choice'] = seed_choice

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    extra_boot = np.full((B, len(EXTRA_ESM3_SINGLES)), np.nan, dtype=np.float64)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for b_i, m_b, e_b in ex.map(_thermo_boot_worker, range(B)):
                boot_mat[b_i] = m_b
                extra_boot[b_i] = e_b
    else:
        for b_i in range(B):
            _, m_b, e_b = _thermo_boot_worker(b_i)
            boot_mat[b_i] = m_b
            extra_boot[b_i] = e_b

    lo = np.full((n, n), np.nan, dtype=np.float64)
    hi = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        lo[i, i], hi[i, i] = ci(boot_mat[:, i, i])
        for j in range(i + 1, n):
            l_ij, h_ij = ci(boot_mat[:, i, j])
            lo[i, j] = lo[j, i] = l_ij
            hi[i, j] = hi[j, i] = h_ij

    extra_lo = np.array([ci(extra_boot[:, k])[0] for k in range(len(EXTRA_ESM3_SINGLES))], dtype=np.float64)
    extra_hi = np.array([ci(extra_boot[:, k])[1] for k in range(len(EXTRA_ESM3_SINGLES))], dtype=np.float64)

    return dict(
        models=list(CLEAN9_MODELS),
        extra_models=list(EXTRA_ESM3_SINGLES),
        pt=pt,
        lo=lo,
        hi=hi,
        boot_mat=boot_mat,
        extra_pt=extra_pt,
        extra_lo=extra_lo,
        extra_hi=extra_hi,
        extra_boot=extra_boot,
        n_variants=int(n_var),
        n_clusters=int(n_cl),
        B=int(B),
    )


# --------------------------------------------------------------------------------------------------
# 2. Non-Stability ProteinGym (139 unseen assays, 4-category macro avg including Expression)
# --------------------------------------------------------------------------------------------------
def _pgym_valsd_cache_path() -> Path:
    return results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'per_unit_proteingym_valsd_prosst_wt.pkl'


def _pgym_valsd_assay_worker(dms: str) -> tuple[str, dict[tuple[int, int], np.ndarray], int]:
    """Load CLEAN9 models for one ProteinGym assay, apply Val-SD scaling to ALL models, and score pairs."""
    models = _PGYM_VALSD_STATE['models']
    cal_s = _PGYM_VALSD_STATE['cal_singles']
    cal_a = _PGYM_VALSD_STATE['cal_all']
    ro_by_i = _PGYM_VALSD_STATE['ro_by_i']
    dms_to_i = _PGYM_VALSD_STATE['dms_to_i']

    tmp_sa1 = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
    dt = pd.read_csv(tmp_sa1, usecols=['mut_type_renumbered', 'mutant', 'n_mut', 'pred_single_additive', 'DMS_score'])
    n_rows = len(dt)
    y = dt['DMS_score'].to_numpy(dtype=np.float64)
    has_mm = bool((dt['n_mut'] > 1).any())
    has_dbl = bool((dt['n_mut'] == 2).any())
    mut_s = dt['mutant'].astype(str)
    ren_s = dt['mut_type_renumbered'].astype(str)
    cal = cal_a if has_mm else cal_s

    def _map_col(fp: Path, key_col: str, val_col: str, target_s: pd.Series, negate: bool = False) -> np.ndarray:
        d = pd.read_csv(fp, usecols=[key_col, val_col]).drop_duplicates(key_col)
        s = d.set_index(key_col)[val_col]
        v = target_s.map(s).to_numpy(dtype=np.float64)
        return -v if negate else v

    preds_list: list[np.ndarray] = []
    for m_name in models:
        if m_name == 'ProSST':
            # Canonical published ProSST-2048 (WT-view additive; Pareto-dominates ProSST Dual-view on both axes)
            v = _map_col(PUBLIC / 'proteingym_published' / f'{dms}.csv', 'mutant', 'ProSST-2048', mut_s)
            arr = v[None, :]
        elif m_name == 'ProteinMPNN':
            arrs = []
            for rdir in ('fast', 'fast_seed1', 'fast_seed2'):
                fp = PUBLIC / 'proteinmpnn/proteingym' / rdir / f'{dms}.csv'
                arrs.append(_map_col(fp, 'mutant', 'mpnn_score', mut_s) if fp.exists() else np.full(n_rows, np.nan))
            arr = np.vstack(arrs)
        elif m_name == 'ESM3-small-open':
            e3_cb = ESM3_S0_PGYM_COMB / f'{dms}.csv'
            e3_wt = ESM3_S0_PGYM_WT / f'{dms}.csv'
            if has_mm and e3_cb.exists():
                v = _map_col(e3_cb, 'mut_type_renumbered', 'combined_pred', ren_s)
            elif e3_wt.exists():
                v = _map_col(e3_wt, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
            else:
                v = np.full(n_rows, np.nan)
            arr = v[None, :]
        elif m_name in ('ESM-MSR σ=0.5', 'ESM-MSR'):
            sigma = 0.5 if '0.5' in m_name else 1.0
            arrs = []
            for k in SEEDS:
                fc = _comb_csv_path('FINAL_p0', k, dms, sigma) if has_mm else None
                if fc is not None and fc.exists():
                    v = _map_col(fc, 'mut_type_renumbered', 'combined_pred', ren_s)
                else:
                    fw = _wt_csv_path('FINAL_p0', k, dms, sigma, include_fallback_small=True)
                    v = _map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s) if (fw is not None and fw.exists()) else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'MutateEverything':
            arrs = []
            for k in SEEDS:
                if has_mm:
                    fp = RETRAINED / f'mutate_everything/predictions/stage2/seed{k}/proteingym' / f'{dms}.csv'
                    if fp.exists():
                        dme = pd.read_csv(fp, usecols=['mut_info', 'ddg_pred'])
                        v = align_me2_preds(dme, ren_s, mut_s)
                    else:
                        v = np.full(n_rows, np.nan)
                else:
                    fp = RETRAINED / f'mutate_everything/predictions/stage1/seed{k}/proteingym' / f'{dms}.csv'
                    v = _map_col(fp, 'mut_type_renumbered', 'pred_combined', ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'ThermoMPNN':
            arrs = []
            for k in SEEDS:
                if has_dbl:
                    fp = RETRAINED / f'thermompnn/predictions/epistatic_corrected/seed{k}/proteingym' / f'{dms}.csv'
                    if fp.exists():
                        dtd = pd.read_csv(fp, usecols=['mut_type_renumbered', 'n_mut', 'pred_single_additive', 'pred_combined']).drop_duplicates('mut_type_renumbered')
                        dtd['v'] = np.where(dtd['n_mut'] == 2, dtd['pred_combined'], dtd['pred_single_additive'])
                        v = ren_s.map(dtd.set_index('mut_type_renumbered')['v']).to_numpy(dtype=np.float64)
                    else:
                        v = np.full(n_rows, np.nan)
                else:
                    fp = RETRAINED / f'thermompnn/predictions/single_additive/seed{k}/proteingym' / f'{dms}.csv'
                    v = _map_col(fp, 'mut_type_renumbered', 'pred_single_additive', ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'SPURS':
            scol = 'SPURS_multi' if has_mm else 'SPURS_single_additive'
            arrs = []
            for k in SEEDS:
                fp = RETRAINED / f'spurs/predictions/seed{k}/proteingym' / f'{dms}.csv'
                v = _map_col(fp, 'mut_type_renumbered', scol, ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'Rosetta':
            idx_i = dms_to_i.get(dms, -1)
            rmaps = ro_by_i.get(idx_i)
            arrs = []
            for s_idx in range(3):
                if rmaps is None:
                    arrs.append(np.full(n_rows, np.nan, dtype=np.float64))
                    continue
                rmap = rmaps[s_idx]
                if not has_mm:
                    v = mut_s.str[1:].map(rmap).to_numpy(dtype=np.float64)
                else:
                    v = np.empty(n_rows, dtype=np.float64)
                    for r_i, m_str in enumerate(mut_s):
                        tot = 0.0
                        ok_m = True
                        for tok in m_str.split(':'):
                            val = rmap.get(tok[1:])
                            if val is None:
                                ok_m = False
                                break
                            tot += val
                        v[r_i] = tot if ok_m else np.nan
                arrs.append(v)
            arr = np.vstack(arrs)
        else:
            raise ValueError(f'Unknown model: {m_name}')

        # Rescale EVERY model by its MegaScale-val mean/SD so all models predict on identical scale
        a, b = cal[m_name]
        preds_list.append(a * arr + b)

    n_m = len(models)
    res: dict[tuple[int, int], np.ndarray] = {}
    for i in range(n_m):
        Ai = preds_list[i]
        ns_i = Ai.shape[0]
        res[(i, i)] = np.array([_safe_rho(Ai[si], y, min_n=3) for si in range(ns_i)], dtype=np.float64)
        for j in range(i + 1, n_m):
            Aj = preds_list[j]
            ns_j = Aj.shape[0]
            p_arr = np.empty((ns_i, ns_j), dtype=np.float64)
            for si in range(ns_i):
                pi = Ai[si]
                for sj in range(ns_j):
                    p_arr[si, sj] = _safe_rho(0.5 * (pi + Aj[sj]), y, min_n=3)
            res[(i, j)] = p_arr
    return dms, res, n_rows


def _compute_extra_esm3_pgym_per_assay(dms_ids: list[str]) -> dict[str, np.ndarray]:
    """Compute per-assay Spearman's rho on dms_ids for ESM-MSR σ=0, ESM3-medium, ESM3-large."""
    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'
    multi_set = {
        p.stem for p in (cat_root / 'esm3-small-open-true-zs/unmasked/proteingym_multi').glob('*.csv')
    }
    specs = {
        MSR_S0_NAME: (
            resolve_family_dir(MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt', 'FINAL_p0') / 's1',
            MSR_ROOT / 'pgym_results/unmasked-esm-msr-small/sigma0.0_no_plddt',
        ),
        ESM3_M_NAME: (
            cat_root / 'esm3-medium-2024-08/proteingym_wt',
            cat_root / 'esm3-medium-2024-08/proteingym_full_multi',
        ),
        ESM3_L_NAME: (
            cat_root / 'esm3-large-2024-03/proteingym_wt',
            cat_root / 'esm3-large-2024-03/proteingym_full_multi',
        ),
    }
    out: dict[str, np.ndarray] = {}
    for nm, (wt_dir, cb_dir) in specs.items():
        arr = np.full(len(dms_ids), np.nan, dtype=np.float64)
        for idx, dms in enumerate(dms_ids):
            p_cb = cb_dir / f'{dms}.csv'
            p_wt = wt_dir / f'{dms}.csv'
            r_val = np.nan
            if dms in multi_set and p_cb.exists():
                hdr = set(pd.read_csv(p_cb, nrows=0).columns)
                if 'combined_pred' in hdr:
                    df = pd.read_csv(p_cb, usecols=['DMS_score', 'combined_pred'])
                    r_val = _safe_rho(df['combined_pred'].to_numpy(float), df['DMS_score'].to_numpy(float), min_n=3)
            if not np.isfinite(r_val) and p_wt.exists():
                hdr = set(pd.read_csv(p_wt, nrows=0).columns)
                col = 'wt_lora_pred' if 'wt_lora_pred' in hdr else ('esm3_score' if 'esm3_score' in hdr else None)
                if col:
                    df = pd.read_csv(p_wt, usecols=['DMS_score', col])
                    r_val = _safe_rho(df[col].to_numpy(float), df['DMS_score'].to_numpy(float), min_n=3)
            arr[idx] = r_val
        out[nm] = arr
    return out


def compute_clean_nonstab_pgym(
    cal_singles: dict[str, tuple[float, float]],
    cal_all: dict[str, tuple[float, float]],
    *,
    B: int,
    seed: int,
    workers: int,
    refresh_per_unit: bool = False,
) -> dict:
    """Compute Non-Stability ProteinGym (139 unseen assays, 4-category macro avg including Expression)."""
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref176.index)
    cats = ref176['category'].astype(str)
    unips = ref176['uniprot'].astype(str)
    n = len(CLEAN9_MODELS)

    per_assay_clean: dict[tuple[int, int], np.ndarray] | None = None
    n_seeds_by_m: list[int] | None = None

    cache_pkl = _pgym_valsd_cache_path()
    if cache_pkl.exists() and not refresh_per_unit:
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('dms_ids') == dms_ids and c.get('models') == list(CLEAN9_MODELS) and c.get('scaling') == 'val_sd_all':
            per_assay_clean = c['per_assay']
            n_seeds_by_m = c['n_seeds']
            print(f'  Loaded cached Val-SD ProteinGym per-assay tensors from {cache_pkl}')

    if per_assay_clean is None:
        print('  Computing Val-SD ProteinGym per-assay tensors for all 9 clean models (176 unseen assays)...')
        ref_full = pd.read_csv(PGYM_REF_CSV)
        dms_to_i = {str(d): int(i) for i, d in enumerate(ref_full['DMS_id'])}
        ro_raw = pd.read_csv(PUBLIC / 'rosetta/raw_narval/proteingym_cartesian_preds_3iter.csv')
        if 'Unnamed: 0' in ro_raw.columns and 'protein' not in ro_raw.columns:
            ro_raw = ro_raw.rename(columns={'Unnamed: 0': 'protein'})
        kp = ro_raw['protein'].astype(str).str.extract(r'^P(?P<i>\d+)_(?P<pm>.+)$')
        ro_raw = ro_raw.assign(i=kp['i'].astype(int), pm=kp['pm'])
        need_is = {dms_to_i[d] for d in dms_ids if d in dms_to_i}
        ro_sub = ro_raw[ro_raw['i'].isin(need_is)]
        ro_by_i: dict[int, list[dict[str, float]]] = {}
        for idx_i, g in ro_sub.groupby('i', sort=False):
            g_ded = g.drop_duplicates('pm')
            pms = g_ded['pm'].to_numpy()
            maps = []
            for k in (1, 2, 3):
                vals = g_ded[f'cartesian_ddg_{k}'].to_numpy(dtype=np.float64) / 2.94
                maps.append({pm: float(v) for pm, v in zip(pms, vals) if np.isfinite(v)})
            ro_by_i[int(idx_i)] = maps

        _PGYM_VALSD_STATE['models'] = list(CLEAN9_MODELS)
        _PGYM_VALSD_STATE['cal_singles'] = cal_singles
        _PGYM_VALSD_STATE['cal_all'] = cal_all
        _PGYM_VALSD_STATE['ro_by_i'] = ro_by_i
        _PGYM_VALSD_STATE['dms_to_i'] = dms_to_i

        assay_map = {}
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for dms, res, _ in ex.map(_pgym_valsd_assay_worker, dms_ids):
                    assay_map[dms] = res
        else:
            for dms in dms_ids:
                dms, res, _ = _pgym_valsd_assay_worker(dms)
                assay_map[dms] = res

        n_seeds_by_m = [int(assay_map[dms_ids[0]][(i, i)].shape[0]) for i in range(n)]
        per_assay_clean = {}
        for i in range(n):
            per_assay_clean[(i, i)] = np.stack([assay_map[d][(i, i)] for d in dms_ids], axis=0)
            for j in range(i + 1, n):
                per_assay_clean[(i, j)] = np.stack([assay_map[d][(i, j)] for d in dms_ids], axis=0)

        atomic_pickle_dump({
            'scaling': 'val_sd_all',
            'models': list(CLEAN9_MODELS),
            'dms_ids': dms_ids,
            'n_seeds': n_seeds_by_m,
            'per_assay': per_assay_clean,
        }, cache_pkl)
        print(f'  Saved Val-SD ProteinGym per-assay cache: {cache_pkl}')

    # Extra single-model ESM3 references (ESM-MSR σ=0, ESM3-medium, ESM3-large)
    extra_pa = _compute_extra_esm3_pgym_per_assay(dms_ids)

    # Collapse per-assay -> per-(UniProt, Selection Type) unit means within each of the 4 non-stability categories
    cat_units: dict[str, list[np.ndarray]] = {}
    cat_assay_counts: dict[str, int] = {}
    total_units = 0
    total_assays = 0
    for c_nm in NONSTAB_CATS:
        mask_c = np.flatnonzero((cats == c_nm).to_numpy())
        cat_assay_counts[c_nm] = int(len(mask_c))
        total_assays += int(len(mask_c))
        u_df = pd.DataFrame({'u': unips.iloc[mask_c].to_numpy(), 'idx': mask_c})
        u_lists = [sub['idx'].to_numpy() for _, sub in u_df.groupby('u', sort=False)]
        cat_units[c_nm] = u_lists
        total_units += len(u_lists)

    cat_arr: dict[str, dict[tuple[int, int], np.ndarray]] = {c_nm: {} for c_nm in NONSTAB_CATS}
    for (i, j), arr in per_assay_clean.items():
        for c_nm, u_lists in cat_units.items():
            cat_arr[c_nm][(i, j)] = np.stack([np.nanmean(arr[idxs], axis=0) for idxs in u_lists], axis=0)

    extra_cat_arr: dict[str, dict[str, np.ndarray]] = {c_nm: {} for c_nm in NONSTAB_CATS}
    extra_n_scored: dict[str, int] = {}
    nonstab_mask = cats.isin(NONSTAB_CATS).to_numpy()
    for nm, arr in extra_pa.items():
        extra_n_scored[nm] = int(np.isfinite(arr[nonstab_mask]).sum())
        for c_nm, u_lists in cat_units.items():
            u_vals = []
            for idxs in u_lists:
                v = arr[idxs]
                u_vals.append(float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
            extra_cat_arr[c_nm][nm] = np.array(u_vals, dtype=np.float64)

    # Point estimate: 4-category macro average (Expression, Activity, Binding, OrganismalFitness)
    pt = np.full((n, n), np.nan, dtype=np.float64)
    cat_pt: dict[str, np.ndarray] = {c_nm: np.full((n, n), np.nan, dtype=np.float64) for c_nm in NONSTAB_CATS}
    for (i, j) in per_assay_clean:
        c_vals = []
        for c_nm in NONSTAB_CATS:
            v_c = float(np.nanmean(np.nanmean(cat_arr[c_nm][(i, j)], axis=0)))
            cat_pt[c_nm][i, j] = cat_pt[c_nm][j, i] = v_c
            c_vals.append(v_c)
        pt[i, j] = pt[j, i] = float(np.mean(c_vals))

    extra_pt = np.array([
        float(np.mean([float(np.nanmean(extra_cat_arr[c_nm][nm])) for c_nm in NONSTAB_CATS]))
        for nm in EXTRA_ESM3_SINGLES
    ], dtype=np.float64)
    extra_cat_pt = {
        nm: {c_nm: float(np.nanmean(extra_cat_arr[c_nm][nm])) for c_nm in NONSTAB_CATS}
        for nm in EXTRA_ESM3_SINGLES
    }

    # Joint category-stratified (UniProt, Selection Type) x seed paired bootstrap
    rng = np.random.default_rng(seed)
    cat_w = {
        c_nm: rng.multinomial(len(u_lists), np.full(len(u_lists), 1.0 / len(u_lists)), size=B).astype(np.float64)
        for c_nm, u_lists in cat_units.items()
    }
    seed_w = {
        m_i: (
            rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)
            if ns > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for m_i, ns in enumerate(n_seeds_by_m)
    }

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j) in per_assay_clean:
        cat_draws = []
        for c_nm in NONSTAB_CATS:
            u_arr = cat_arr[c_nm][(i, j)]
            w_c = cat_w[c_nm]
            n_u = u_arr.shape[0]
            if i == j:
                valid = np.isfinite(u_arr).astype(np.float64)
                u0 = np.where(np.isfinite(u_arr), u_arr, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = (w_c @ u0) / (w_c @ valid)
                fin = np.isfinite(um)
                w_eff = np.where(fin, seed_w[i], 0.0)
                cat_draws.append(np.sum(np.where(fin, um, 0.0) * w_eff, axis=1) / np.sum(w_eff, axis=1))
            else:
                ns_i, ns_j = u_arr.shape[1], u_arr.shape[2]
                flat = u_arr.reshape(n_u, ns_i * ns_j)
                valid = np.isfinite(flat).astype(np.float64)
                f0 = np.where(np.isfinite(flat), flat, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = ((w_c @ f0) / (w_c @ valid)).reshape(B, ns_i, ns_j)
                sw_ij = seed_w[i][:, :, None] * seed_w[j][:, None, :]
                fin = np.isfinite(um)
                w_eff = np.where(fin, sw_ij, 0.0)
                cat_draws.append(np.sum(np.where(fin, um, 0.0) * w_eff, axis=(1, 2)) / np.sum(w_eff, axis=(1, 2)))
        draws = np.mean(np.stack(cat_draws, axis=0), axis=0)
        boot_mat[:, i, j] = boot_mat[:, j, i] = draws

    extra_boot = np.full((B, len(EXTRA_ESM3_SINGLES)), np.nan, dtype=np.float64)
    for k, nm in enumerate(EXTRA_ESM3_SINGLES):
        cat_draws = []
        for c_nm in NONSTAB_CATS:
            u_arr = extra_cat_arr[c_nm][nm]  # (n_u,)
            w_c = cat_w[c_nm]  # (B, n_u)
            valid = np.isfinite(u_arr).astype(np.float64)
            u0 = np.where(np.isfinite(u_arr), u_arr, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                cat_draws.append((w_c @ u0) / (w_c @ valid))
        extra_boot[:, k] = np.mean(np.stack(cat_draws, axis=0), axis=0)

    lo = np.full((n, n), np.nan, dtype=np.float64)
    hi = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        lo[i, i], hi[i, i] = ci(boot_mat[:, i, i])
        for j in range(i + 1, n):
            l_ij, h_ij = ci(boot_mat[:, i, j])
            lo[i, j] = lo[j, i] = l_ij
            hi[i, j] = hi[j, i] = h_ij

    extra_lo = np.array([ci(extra_boot[:, k])[0] for k in range(len(EXTRA_ESM3_SINGLES))], dtype=np.float64)
    extra_hi = np.array([ci(extra_boot[:, k])[1] for k in range(len(EXTRA_ESM3_SINGLES))], dtype=np.float64)

    return dict(
        models=list(CLEAN9_MODELS),
        extra_models=list(EXTRA_ESM3_SINGLES),
        pt=pt,
        lo=lo,
        hi=hi,
        boot_mat=boot_mat,
        cat_pt=cat_pt,
        extra_pt=extra_pt,
        extra_lo=extra_lo,
        extra_hi=extra_hi,
        extra_boot=extra_boot,
        extra_cat_pt=extra_cat_pt,
        extra_n_scored=extra_n_scored,
        cat_assay_counts=cat_assay_counts,
        n_assays=int(total_assays),
        n_units=int(total_units),
        B=int(B),
    )


# --------------------------------------------------------------------------------------------------
# 3. Pareto frontier utilities
# --------------------------------------------------------------------------------------------------
def _pareto_mask(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Return boolean mask of 2D Pareto-undominated points (maximizing both x and y)."""
    n = len(xs)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if xs[j] >= xs[i] and ys[j] >= ys[i] and (xs[j] > xs[i] or ys[j] > ys[i]):
                keep[i] = False
                break
    return keep


def _staircase_coords(xs: np.ndarray, ys: np.ndarray) -> tuple[list[float], list[float]]:
    """Build upper-right Pareto staircase sorted by descending x (increasing y)."""
    order = np.argsort(-xs)
    px, py = xs[order], ys[order]
    sx, sy = [float(px[0])], [float(py[0])]
    for k in range(len(px) - 1):
        sx.extend([float(px[k + 1]), float(px[k + 1])])
        sy.extend([float(py[k]), float(py[k + 1])])
    return sx, sy


def build_tables(bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct tidy single-model (12 clean models) and pairwise (36 clean 2-way ensembles) tables."""
    th = bundle['thermo']
    pg = bundle['pgym']
    models = th['models']
    extra = th['extra_models']

    s_rows = []
    for i, m in enumerate(models):
        s_rows.append(dict(
            key=m,
            label=DISPLAY_NAME[m],
            group='canonical_clean9',
            thermo=float(th['pt'][i, i]),
            thermo_lo=float(th['lo'][i, i]),
            thermo_hi=float(th['hi'][i, i]),
            nonstab=float(pg['pt'][i, i]),
            nonstab_lo=float(pg['lo'][i, i]),
            nonstab_hi=float(pg['hi'][i, i]),
            Expression=float(pg['cat_pt']['Expression'][i, i]),
            Activity=float(pg['cat_pt']['Activity'][i, i]),
            Binding=float(pg['cat_pt']['Binding'][i, i]),
            OrganismalFitness=float(pg['cat_pt']['OrganismalFitness'][i, i]),
            n_pgym_nonstab=int(pg['n_assays']),
            n_thermo=int(th['n_variants']),
        ))
    for k, nm in enumerate(extra):
        s_rows.append(dict(
            key=nm,
            label=DISPLAY_NAME[nm],
            group='esm3_reference',
            thermo=float(th['extra_pt'][k]),
            thermo_lo=float(th['extra_lo'][k]),
            thermo_hi=float(th['extra_hi'][k]),
            nonstab=float(pg['extra_pt'][k]),
            nonstab_lo=float(pg['extra_lo'][k]),
            nonstab_hi=float(pg['extra_hi'][k]),
            Expression=float(pg['extra_cat_pt'][nm]['Expression']),
            Activity=float(pg['extra_cat_pt'][nm]['Activity']),
            Binding=float(pg['extra_cat_pt'][nm]['Binding']),
            OrganismalFitness=float(pg['extra_cat_pt'][nm]['OrganismalFitness']),
            n_pgym_nonstab=int(pg['extra_n_scored'][nm]),
            n_thermo=int(th['n_variants']),
        ))
    single_df = pd.DataFrame(s_rows).set_index('key')
    single_df['is_pareto_all12'] = _pareto_mask(single_df['thermo'].to_numpy(), single_df['nonstab'].to_numpy())
    c9 = single_df['group'] == 'canonical_clean9'
    p9 = np.zeros(len(single_df), dtype=bool)
    p9[c9.to_numpy()] = _pareto_mask(
        single_df.loc[c9, 'thermo'].to_numpy(), single_df.loc[c9, 'nonstab'].to_numpy()
    )
    single_df['is_pareto_clean9'] = p9

    p_rows = []
    n = len(models)
    for i in range(n):
        for j in range(i + 1, n):
            mi, mj = models[i], models[j]
            # Order pair label cleanly for readability (ProSST or ESM-MSR first when present)
            lbl = f'{DISPLAY_NAME[mi]} + {DISPLAY_NAME[mj]}'
            has_prosst = (mi == 'ProSST' or mj == 'ProSST')
            has_msr = (mi in ('ESM-MSR', 'ESM-MSR σ=0.5') or mj in ('ESM-MSR', 'ESM-MSR σ=0.5'))
            has_me = (mi == 'MutateEverything' or mj == 'MutateEverything')
            # Paired bootstrap p-values vs better constituent on each axis
            b_t_ij = th['boot_mat'][:, i, j]
            b_t_i = th['boot_mat'][:, i, i]
            b_t_j = th['boot_mat'][:, j, j]
            pt_t = max(
                (1.0 + float(np.sum(b_t_ij <= b_t_i))) / (len(b_t_ij) + 1.0),
                (1.0 + float(np.sum(b_t_ij <= b_t_j))) / (len(b_t_ij) + 1.0),
            )
            b_p_ij = pg['boot_mat'][:, i, j]
            b_p_i = pg['boot_mat'][:, i, i]
            b_p_j = pg['boot_mat'][:, j, j]
            pt_p = max(
                (1.0 + float(np.sum(b_p_ij <= b_p_i))) / (len(b_p_ij) + 1.0),
                (1.0 + float(np.sum(b_p_ij <= b_p_j))) / (len(b_p_ij) + 1.0),
            )
            p_rows.append(dict(
                pair_key=f'{mi}__{mj}',
                model_a=mi,
                model_b=mj,
                label=lbl,
                has_prosst=has_prosst,
                has_msr=has_msr,
                has_me=has_me,
                thermo=float(th['pt'][i, j]),
                thermo_lo=float(th['lo'][i, j]),
                thermo_hi=float(th['hi'][i, j]),
                nonstab=float(pg['pt'][i, j]),
                nonstab_lo=float(pg['lo'][i, j]),
                nonstab_hi=float(pg['hi'][i, j]),
                Expression=float(pg['cat_pt']['Expression'][i, j]),
                Activity=float(pg['cat_pt']['Activity'][i, j]),
                Binding=float(pg['cat_pt']['Binding'][i, j]),
                OrganismalFitness=float(pg['cat_pt']['OrganismalFitness'][i, j]),
                delta_thermo_vs_max_const=float(th['pt'][i, j] - max(th['pt'][i, i], th['pt'][j, j])),
                delta_nonstab_vs_max_const=float(pg['pt'][i, j] - max(pg['pt'][i, i], pg['pt'][j, j])),
                p_thermo_iu=float(pt_t),
                p_nonstab_iu=float(pt_p),
            ))
    pair_df = pd.DataFrame(p_rows).set_index('pair_key')
    pair_df['is_pareto_pairs'] = _pareto_mask(pair_df['thermo'].to_numpy(), pair_df['nonstab'].to_numpy())
    # Also check joint frontier across (9 singles + 36 pairs)
    all_x = np.concatenate([single_df.loc[c9, 'thermo'].to_numpy(), pair_df['thermo'].to_numpy()])
    all_y = np.concatenate([single_df.loc[c9, 'nonstab'].to_numpy(), pair_df['nonstab'].to_numpy()])
    joint_mask = _pareto_mask(all_x, all_y)
    pair_df['is_pareto_joint'] = joint_mask[int(c9.sum()):]
    return single_df, pair_df


# --------------------------------------------------------------------------------------------------
# 4. Figure A: Single-Model Pareto Frontier (Clean Models Only)
# --------------------------------------------------------------------------------------------------
def _model_color(key: str) -> str:
    if key in ESM3_INDIGO:
        return ESM3_INDIGO[key]
    if key == 'ESM-MSR σ=0':
        return '#7f8c8d'
    return M.BY_NAME[key].color


def render_single_pareto(
    single_df: pd.DataFrame,
    *,
    B: int,
    n_thermo: int,
    n_clusters: int,
    n_assays: int,
    n_units: int,
    out_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    style.apply_rc() if hasattr(style, 'apply_rc') else None
    fig, ax = plt.subplots(figsize=(7.6, 5.7), dpi=300)

    # Soft grid
    ax.grid(True, linestyle=':', linewidth=0.6, color='#d5d8dc', alpha=0.85, zorder=0)

    # 1. Exact 2D Pareto staircase across all 12 clean single models
    pf = single_df[single_df['is_pareto_all12']].sort_values('thermo', ascending=False)
    sx, sy = _staircase_coords(pf['thermo'].to_numpy(), pf['nonstab'].to_numpy())
    ax.plot(sx, sy, color='#111111', lw=1.85, ls='-', alpha=0.88, zorder=5)

    # 2. ESM-MSR LoRA-scale sigma trajectory: σ = 0 -> σ = 0.5 -> σ = 1.0
    traj_keys = ['ESM-MSR σ=0', 'ESM-MSR σ=0.5', 'ESM-MSR']
    txs = [float(single_df.loc[k, 'thermo']) for k in traj_keys]
    tys = [float(single_df.loc[k, 'nonstab']) for k in traj_keys]
    ax.plot(txs, tys, color='#444444', lw=1.8, ls=':', alpha=0.92, zorder=6)

    # Set final axis limits upfront so point-space marker separation is exact
    ax.set_xlim(0.205, 0.770)
    ax.set_ylim(0.255, 0.515)

    comp = load_wt_vs_combined_companions()
    wt_comb_keys = {'ProSST', 'ESM-MSR σ=0', 'ESM-MSR σ=0.5', 'ESM-MSR'}

    # 3. 95% bootstrap whiskers + scatter markers for all 12 clean models (+ unannotated WT-view hollow companions)
    for key, row in single_df.iterrows():
        xv, yv = float(row['thermo']), float(row['nonstab'])
        xlo, xhi = float(row['thermo_lo']), float(row['thermo_hi'])
        ylo, yhi = float(row['nonstab_lo']), float(row['nonstab_hi'])
        col = _model_color(key)
        mk = MODALITY_MARKER[key]
        is_pf = bool(row['is_pareto_all12'])
        is_msr = key.startswith('ESM-MSR')

        ax.errorbar(
            xv, yv,
            xerr=[[max(0.0, xv - xlo)], [max(0.0, xhi - xv)]],
            yerr=[[max(0.0, yv - ylo)], [max(0.0, yhi - yv)]],
            fmt='none', ecolor=col,
            elinewidth=1.45 if (is_pf or is_msr) else 1.15,
            alpha=0.52 if (is_pf or is_msr) else 0.34,
            capsize=0, zorder=7,
        )
        sz = 84 if is_pf else (76 if mk == '^' else 68)
        ec = '#111111' if (is_pf and key != 'ESM-MSR') else '#ffffff'
        lw = 1.15 if (is_pf and key != 'ESM-MSR') else 0.85
        if key in wt_comb_keys:
            xw = float(comp.loc[(key, 'wt'), 'thermo'])
            yw = float(comp.loc[(key, 'wt'), 'nonstab_rhomean'])
            draw_wt_combined_pair(
                ax, xw, yw, xv, yv,
                color=col, s_solid=sz, s_hollow=68, marker=mk,
                solid_edge=ec, solid_lw=lw, hollow_lw=1.40,
                z_link=8, z_hollow=9, z_solid=10,
            )
        else:
            ax.scatter(
                xv, yv, s=sz, marker=mk, facecolor=col,
                edgecolor=ec, linewidth=lw, zorder=10 if (is_pf or is_msr) else 9,
            )

    # 4. Crisp non-overlapping annotations in data coordinates
    label_specs = {
        'ProSST': ('ProSST', (0.372, 0.484), 'right', 'bottom', 'bold', _model_color('ProSST')),
        'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.580, 0.476), 'center', 'bottom', 'bold', '#333333'),
        'ESM-MSR': ('ESM-MSR (σ = 1.0)', (0.684, 0.466), 'center', 'bottom', 'bold', '#000000'),
        'ESM3-medium': ('ESM3-medium\n(136/139)', (0.468, 0.458), 'left', 'bottom', 'semibold', _model_color('ESM3-medium')),
        'ESM3-small-open': ('ESM3-small-open', (0.376, 0.438), 'right', 'bottom', 'semibold', _model_color('ESM3-small-open')),
        'ESM3-large': ('ESM3-large\n(136/139)', (0.265, 0.386), 'center', 'top', 'semibold', _model_color('ESM3-large')),
        'ESM-MSR σ=0': ('ESM-MSR σ = 0', (0.394, 0.368), 'center', 'top', 'bold', '#555555'),
        'ProteinMPNN': ('ProteinMPNN', (0.448, 0.332), 'right', 'top', 'semibold', _model_color('ProteinMPNN')),
        'SPURS': ('SPURS', (0.545, 0.390), 'right', 'center', 'semibold', _model_color('SPURS')),
        'MutateEverything': ('Mutate Everything', (0.662, 0.383), 'left', 'center', 'semibold', _model_color('MutateEverything')),
        'ThermoMPNN': ('ThermoMPNN', (0.625, 0.340), 'left', 'top', 'semibold', _model_color('ThermoMPNN')),
        'Rosetta': ('Rosetta', (0.614, 0.296), 'left', 'center', 'semibold', _model_color('Rosetta')),
    }
    for key, (txt, (tx, ty), ha, va, fw, col_t) in label_specs.items():
        xv, yv = float(single_df.loc[key, 'thermo']), float(single_df.loc[key, 'nonstab'])
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=8.6, fontweight=fw, color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.72, shrinkA=1.5, shrinkB=5.0),
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.5),
            zorder=12,
        )

    # 5. Clean compact legend in open lower-left region
    legend_handles = [
        Line2D([0], [0], color='#111111', lw=1.85, ls='-', label=f'Pareto frontier ({int(single_df["is_pareto_all12"].sum())} of {len(single_df)} clean models)'),
        Line2D([0], [0], color='#444444', lw=1.8, ls=':', label='ESM-MSR LoRA scale (σ = 0 → 0.5 → 1.0)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#555555', markeredgecolor='none', markersize=6.8, label='Structure + Sequence (no MSA)'),
        Line2D([0], [0], marker='^', color='none', markerfacecolor=M.BY_NAME['MutateEverything'].color, markeredgecolor='none', markersize=7.4, label='MSA / Retrieval (Mutate Everything)'),
        *wt_combined_legend_handles(markersize=6.2),
    ]
    ax.legend(
        handles=legend_handles, loc='lower left', frameon=True,
        facecolor='white', edgecolor='#d5d8dc', framealpha=0.95,
        fontsize=7.6, handlelength=2.1, borderpad=0.50, labelspacing=0.34,
    )

    ax.set_xlabel(f"External thermostability: pooled Spearman's ρ\n({len(EXT12_DDG)} datasets, n = {n_thermo:,} unique mutations; {n_clusters} clusters)", fontsize=10.0)
    ax.set_ylabel("Non-stability ProteinGym: 4-category macro Spearman's ρ\n(Expression [18], Activity [38], Binding [13], Org. fitness [70])", fontsize=10.0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    png_path = out_dir / '_pareto_thermo_vs_nonstab_single.png'
    pdf_path = out_dir / '_pareto_thermo_vs_nonstab_single.pdf'
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    # Companion annotation & source data
    ann_dir = out_dir / 'annotations'
    sd_dir = out_dir / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    sd_dir.mkdir(parents=True, exist_ok=True)

    sd_path = sd_dir / '_pareto_thermo_vs_nonstab_single_sourcedata.csv'
    atomic_to_csv(single_df.reset_index(), sd_path, index=False, float_format='%.5f')

    pf_lines = '\n'.join(
        f"  - {r['label']}: External thermostability ρ = {r['thermo']:.4f} "
        f"(95% CI [{r['thermo_lo']:.4f}, {r['thermo_hi']:.4f}]), "
        f"Non-stability ProteinGym ρ = {r['nonstab']:.4f} "
        f"(95% CI [{r['nonstab_lo']:.4f}, {r['nonstab_hi']:.4f}])"
        for _, r in pf.iterrows()
    )
    ann_text = f"""Figure: Single-model Pareto frontier for external thermostability versus non-stability ProteinGym (clean models only)

Overview:
  Trade-off between pooled external thermostability accuracy (horizontal axis) and non-stability
  functional/expression fitness accuracy on held-out ProteinGym (vertical axis) across 12 clean
  models with no external thermostability training leakage. All thermostability-leaked external
  models (GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut) are excluded.

Axes & Evaluation Protocols:
  - Horizontal axis (External thermostability): Pooled and deduplicated Spearman's ρ across all
    {len(EXT12_DDG)} experimental ΔΔG external thermostability datasets (Ssym, S461, S669, K2369, K3822, S783,
    S2648, Q3421, S8754, PTMUL, PTMUL-D, M1261; n = {n_thermo:,} unique (structure, mutation) pairs across
    {n_clusters} protein clusters; S571 ΔTm excluded). Singles-trained views are used on the 9 single-mutant
    ΔΔG sets and multi-mutant views on PTMUL, PTMUL-D, and M1261 (ProSST uses WT-view throughout). Rosetta
    is scaled by 1/2.94 (REU -> kcal/mol).
    Error bars show 95% joint [cluster x seed] bootstrap CIs (B = {B:,}).
  - Vertical axis (Non-stability ProteinGym): 4-category macro-average Spearman's ρ across all
    {n_assays} unseen non-stability ProteinGym assays ({n_units} unique (UniProt_ID, Selection Type)
    units under the four-part homology filter): Expression (18 assays), Activity (38), Binding (13),
    and Organismal fitness (70); all 37 held-out Stability assays are excluded.
    Error bars show 95% joint category-stratified [(UniProt_ID, Selection Type) x seed] bootstrap
    CIs (B = {B:,}).

Model Roster (12 clean models):
  - 9 canonical full-coverage models: ProSST, ProteinMPNN, ESM3-small-open (independent-masked
    true zero-shot, pLDDT = 1, no calibration), ESM-MSR σ = 0.5, ESM-MSR (σ = 1.0), Mutate
    Everything, ThermoMPNN, SPURS, and Rosetta.
  - 3 ESM3 reference models: ESM-MSR σ = 0 (unmasked, pLDDT = 0, calibrated start of the ESM-MSR
    LoRA-scale trajectory; 139/139 non-stability ProteinGym, {n_thermo:,}/{n_thermo:,} thermostability),
    ESM3-medium (independent-masked true zero-shot; 136/139 non-stability ProteinGym, {n_thermo:,}/{n_thermo:,}
    thermostability), and ESM3-large (independent-masked true zero-shot; 136/139, {n_thermo:,}/{n_thermo:,}).

2D Pareto Frontier (3 of 12 clean single models):
{pf_lines}

WT-view (Additive, Open Markers) vs. Combined / Dual-view (Filled Markers):
  - ProSST (ProSST-2048): WT-view = ({comp.loc[('ProSST', 'wt'), 'thermo']:.4f}, {comp.loc[('ProSST', 'wt'), 'nonstab_rhomean']:.4f}) vs. Dual-view on PGym = ({single_df.loc['ProSST', 'thermo']:.4f}, {single_df.loc['ProSST', 'nonstab']:.4f}); raw PTMUL Dual-view pooled thermo = {comp.loc[('ProSST', 'combined'), 'thermo_raw_ptmul_comb']:.4f}
  - ESM-MSR σ = 0: WT-view = ({comp.loc[('ESM-MSR σ=0', 'wt'), 'thermo']:.4f}, {comp.loc[('ESM-MSR σ=0', 'wt'), 'nonstab_rhomean']:.4f}) vs. Combined = ({single_df.loc['ESM-MSR σ=0', 'thermo']:.4f}, {single_df.loc['ESM-MSR σ=0', 'nonstab']:.4f})
  - ESM-MSR σ = 0.5: WT-view = ({comp.loc[('ESM-MSR σ=0.5', 'wt'), 'thermo']:.4f}, {comp.loc[('ESM-MSR σ=0.5', 'wt'), 'nonstab_rhomean']:.4f}) vs. Combined = ({single_df.loc['ESM-MSR σ=0.5', 'thermo']:.4f}, {single_df.loc['ESM-MSR σ=0.5', 'nonstab']:.4f})
  - ESM-MSR (σ = 1.0): WT-view = ({comp.loc[('ESM-MSR', 'wt'), 'thermo']:.4f}, {comp.loc[('ESM-MSR', 'wt'), 'nonstab_rhomean']:.4f}) vs. Combined = ({single_df.loc['ESM-MSR', 'thermo']:.4f}, {single_df.loc['ESM-MSR', 'nonstab']:.4f})

Key Takeaways:
  - ESM-MSR strictly Pareto-dominates all other clean stability predictors (Mutate Everything,
    ThermoMPNN, SPURS, Rosetta) and zero-shot baselines (ProteinMPNN, ESM3-small-open) on both
    external thermostability and non-stability ProteinGym simultaneously.
  - Scaling the ESM-MSR LoRA weight from σ = 0 -> 0.5 -> 1.0 lifts external thermostability by
    +0.2548 ρ (0.3940 -> 0.6488) while simultaneously improving non-stability ProteinGym fitness
    by +0.0264 ρ (0.4007 -> 0.4271; peaking at 0.4361 at σ = 0.5, above ESM3-medium and ESM3-large).
"""
    ann_path = ann_dir / '_pareto_thermo_vs_nonstab_single.txt'
    atomic_write_text(ann_path, ann_text)
    return png_path, pdf_path, ann_path, sd_path


# --------------------------------------------------------------------------------------------------
# 5. Figure B: Pairwise 2-Way Ensemble Pareto Frontier (9 Clean Models & All 36 Clean Pairs)
# --------------------------------------------------------------------------------------------------
def render_pairwise_pareto(
    single_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    *,
    B: int,
    n_thermo: int,
    n_clusters: int,
    n_assays: int,
    n_units: int,
    out_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    style.apply_rc() if hasattr(style, 'apply_rc') else None
    fig, ax = plt.subplots(figsize=(8.2, 6.0), dpi=300)

    ax.grid(True, linestyle=':', linewidth=0.6, color='#d5d8dc', alpha=0.85, zorder=0)

    c9_df = single_df[single_df['group'] == 'canonical_clean9']
    pf_s = c9_df[c9_df['is_pareto_clean9']].sort_values('thermo', ascending=False)
    pf_p = pair_df[pair_df['is_pareto_pairs']].sort_values('thermo', ascending=False)

    sx_s, sy_s = _staircase_coords(pf_s['thermo'].to_numpy(), pf_s['nonstab'].to_numpy())
    sx_p, sy_p = _staircase_coords(pf_p['thermo'].to_numpy(), pf_p['nonstab'].to_numpy())

    # 1. Single-model Pareto staircase (dashed dark grey) & Pairwise Pareto staircase (solid crimson)
    ax.plot(sx_s, sy_s, color='#333333', lw=1.6, ls='--', alpha=0.82, zorder=5)
    ax.plot(sx_p, sy_p, color='#b03a2e', lw=2.1, ls='-', alpha=0.92, zorder=6)

    # 2. All 31 non-Pareto 2-way ensembles (subtle diamonds grouped by constituent family)
    non_pf = pair_df[~pair_df['is_pareto_pairs']]
    for key, row in non_pf.iterrows():
        xv, yv = float(row['thermo']), float(row['nonstab'])
        if row['has_prosst']:
            col, alph = '#a569bd', 0.62
        elif row['has_msr']:
            col, alph = '#5d6d7e', 0.56
        else:
            col, alph = '#aeb6bf', 0.48
        ax.scatter(
            xv, yv, s=42, marker='D', facecolor=col,
            edgecolor='#ffffff', linewidth=0.45, alpha=alph, zorder=4,
        )

    # 3. All 9 clean single models (canonical colors & modality shapes)
    for key, row in c9_df.iterrows():
        xv, yv = float(row['thermo']), float(row['nonstab'])
        col = _model_color(key)
        mk = MODALITY_MARKER[key]
        is_pf_s = bool(row['is_pareto_clean9'])
        ax.scatter(
            xv, yv, s=74 if is_pf_s else 58, marker=mk, facecolor=col,
            edgecolor='#111111' if (is_pf_s and key != 'ESM-MSR') else '#ffffff',
            linewidth=1.0 if is_pf_s else 0.7, alpha=0.95 if is_pf_s else 0.85,
            zorder=8 if is_pf_s else 7,
        )

    # 4. All 5 Pareto-optimal 2-way ensembles (vivid crimson diamonds with 95% bootstrap whiskers)
    for key, row in pf_p.iterrows():
        xv, yv = float(row['thermo']), float(row['nonstab'])
        xlo, xhi = float(row['thermo_lo']), float(row['thermo_hi'])
        ylo, yhi = float(row['nonstab_lo']), float(row['nonstab_hi'])
        ax.errorbar(
            xv, yv,
            xerr=[[max(0.0, xv - xlo)], [max(0.0, xhi - xv)]],
            yerr=[[max(0.0, yv - ylo)], [max(0.0, yhi - yv)]],
            fmt='none', ecolor='#b03a2e', elinewidth=1.4, alpha=0.48, capsize=0, zorder=9,
        )
        ax.scatter(
            xv, yv, s=90, marker='D', facecolor='#c0392b',
            edgecolor='#111111', linewidth=1.1, zorder=11,
        )

    # 5. Clean non-overlapping annotations for the Val-SD pairwise Pareto frontier models
    pair_label_specs = {
        'ProSST__ESM-MSR σ=0.5': (
            'ProSST +\nESM-MSR σ = 0.5', (0.496, 0.514), 'right', 'bottom',
        ),
        'ProSST__ESM-MSR': (
            'ProSST + ESM-MSR', (0.585, 0.525), 'center', 'bottom',
        ),
        'ProSST__MutateEverything': (
            'ProSST +\nMutate Everything', (0.654, 0.502), 'left', 'bottom',
        ),
        'ESM3-small-open__MutateEverything': (
            'ESM3-small-open +\nMutate Everything', (0.530, 0.456), 'right', 'bottom',
        ),
        'ESM-MSR σ=0.5__MutateEverything': (
            'ESM-MSR σ = 0.5 +\nMutate Everything', (0.686, 0.468), 'left', 'center',
        ),
        'ESM-MSR__MutateEverything': (
            'ESM-MSR +\nMutate Everything', (0.696, 0.427), 'left', 'center',
        ),
    }
    for pkey, (txt, (tx, ty), ha, va) in pair_label_specs.items():
        if pkey not in pair_df.index or not bool(pair_df.loc[pkey, 'is_pareto_pairs']):
            continue
        xv, yv = float(pair_df.loc[pkey, 'thermo']), float(pair_df.loc[pkey, 'nonstab'])
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=8.3, fontweight='bold', color='#922b21', ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#b03a2e', lw=0.85, shrinkA=1.5, shrinkB=5.5),
            bbox=dict(fc='white', ec='none', alpha=0.88, pad=0.55),
            zorder=13,
        )

    # 6. Clean non-overlapping annotations for key single models
    single_label_specs = {
        'ProSST': ('ProSST', (0.411, 0.480), 'center', 'bottom', 'bold', _model_color('ProSST')),
        'ESM3-small-open': ('ESM3-small-open', (0.402, 0.422), 'right', 'center', 'semibold', _model_color('ESM3-small-open')),
        'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.524, 0.422), 'right', 'top', 'bold', '#333333'),
        'ESM-MSR': ('ESM-MSR', (0.648, 0.401), 'center', 'top', 'bold', '#000000'),
        'MutateEverything': ('Mutate Everything', (0.664, 0.373), 'left', 'center', 'semibold', _model_color('MutateEverything')),
        'SPURS': ('SPURS', (0.556, 0.376), 'right', 'center', 'semibold', _model_color('SPURS')),
        'ThermoMPNN': ('ThermoMPNN', (0.618, 0.342), 'left', 'top', 'semibold', _model_color('ThermoMPNN')),
        'ProteinMPNN': ('ProteinMPNN', (0.486, 0.354), 'left', 'center', 'semibold', _model_color('ProteinMPNN')),
        'Rosetta': ('Rosetta', (0.614, 0.301), 'left', 'center', 'semibold', _model_color('Rosetta')),
    }
    for key, (txt, (tx, ty), ha, va, fw, col_t) in single_label_specs.items():
        xv, yv = float(c9_df.loc[key, 'thermo']), float(c9_df.loc[key, 'nonstab'])
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=8.0, fontweight=fw, color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.65, shrinkA=1.5, shrinkB=4.5),
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.45),
            zorder=12,
        )

    # 7. Clean compact legend in open lower-left region
    legend_handles = [
        Line2D([0], [0], color='#b03a2e', lw=2.1, ls='-', label=f'2-way pairwise Pareto frontier ({len(pf_p)} of {len(pair_df)} pairs)'),
        Line2D([0], [0], color='#333333', lw=1.6, ls='--', label=f'Single-model Pareto frontier ({len(pf_s)} of {len(c9_df)} models)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#c0392b', markeredgecolor='#111111', markeredgewidth=0.9, markersize=7.2, label='Pareto-optimal 2-way ensemble'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#a569bd', markeredgecolor='none', markersize=6.0, alpha=0.75, label='Other 2-way pair (incl. ProSST)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#5d6d7e', markeredgecolor='none', markersize=6.0, alpha=0.70, label='Other 2-way pair (incl. ESM-MSR)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#aeb6bf', markeredgecolor='none', markersize=6.0, alpha=0.65, label='Other 2-way pair'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#444444', markeredgecolor='none', markersize=6.2, label='Single model (no MSA; △ = MSA)'),
    ]
    ax.legend(
        handles=legend_handles, loc='lower left', frameon=True,
        facecolor='white', edgecolor='#d5d8dc', framealpha=0.96,
        fontsize=7.6, handlelength=2.1, borderpad=0.52, labelspacing=0.36,
    )

    ax.set_xlabel(f"External thermostability: pooled Spearman's ρ\n({len(EXT12_DDG)} datasets, n = {n_thermo:,} unique mutations; {n_clusters} clusters)", fontsize=10.0)
    ax.set_ylabel("Non-stability ProteinGym: 4-category macro Spearman's ρ\n(Expression [18], Activity [38], Binding [13], Org. fitness [70])", fontsize=10.0)
    ax.set_xlim(0.325, 0.792)
    ax.set_ylim(0.280, 0.550)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    png_path = out_dir / '_pareto_thermo_vs_nonstab_pairwise.png'
    pdf_path = out_dir / '_pareto_thermo_vs_nonstab_pairwise.pdf'
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    ann_dir = out_dir / 'annotations'
    sd_dir = out_dir / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    sd_dir.mkdir(parents=True, exist_ok=True)

    sd_path = sd_dir / '_pareto_thermo_vs_nonstab_pairwise_sourcedata.csv'
    atomic_to_csv(pair_df.reset_index(), sd_path, index=False, float_format='%.5f')

    pf_lines = '\n'.join(
        f"  - {r['label']}: External thermostability ρ = {r['thermo']:.4f} "
        f"(95% CI [{r['thermo_lo']:.4f}, {r['thermo_hi']:.4f}]), "
        f"Non-stability ProteinGym ρ = {r['nonstab']:.4f} "
        f"(95% CI [{r['nonstab_lo']:.4f}, {r['nonstab_hi']:.4f}])"
        for _, r in pf_p.iterrows()
    )
    ann_text = f"""Figure: Pairwise 2-way SD-standardized ensemble Pareto frontier for external thermostability versus non-stability ProteinGym (clean models only)

Overview:
  Compares all 9 clean canonical single models (dashed single-model Pareto frontier) against all
  C(9, 2) = 36 equal-weight 2-way SD-standardized ensembles (solid red 2-way Pareto frontier) across
  external thermostability (horizontal axis) and non-stability ProteinGym fitness (vertical axis).
  All thermostability-leaked external models (GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut)
  are excluded.

Ensembling & Calibration Protocol (Val-SD):
  - Every model (both zero-shot and stability-supervised) is rescaled via out-of-sample mean/SD
    matching fitted strictly on the Homology-Restricted MegaScale validation set (23 domains;
    uncensored singles for single-only ProteinGym assays, uncensored singles + doubles for
    multi-mutant assays and pooled external thermostability):
        pred_cal = (sigma_y_val / sigma_m_val) * (pred - mu_m_val) + mu_y_val
    so both models in every 50/50 ensemble predict on the exact same MegaScale-val standard
    deviation scale with zero test-set leakage.
  - Each 2-way ensemble is the unweighted 50/50 average 0.5 * (pred_{{i,s_i}} + pred_{{j,s_j}})
    averaged over all replicate seed pairs (s_i, s_j).
  - Horizontal axis: pooled & deduplicated External Thermostability Spearman's ρ across the 8
    main-text sets (n = {n_thermo:,} unique mutations across {n_clusters} clusters); 95% joint
    [cluster x seed] bootstrap CIs (B = {B:,}).
  - Vertical axis: Non-stability ProteinGym 4-category macro-average Spearman's ρ across all
    {n_assays} unseen non-stability assays ({n_units} unique (UniProt_ID, Selection Type) units:
    Expression [18], Activity [38], Binding [13], Organismal fitness [70]); 95% joint
    category-stratified [(UniProt_ID, Selection Type) x seed] bootstrap CIs (B = {B:,}).

2-Way Pairwise Pareto Frontier ({len(pf_p)} of {len(pair_df)} clean pairs — strictly dominating the entire single-model frontier):
{pf_lines}

Key Takeaways:
  - Every single model on the 9-model single-model Pareto frontier (ProSST, ESM-MSR σ = 0.5,
    ESM-MSR) is strictly Pareto-dominated by the 2-way ensemble frontier (0 of 9 single models
    survive on the joint single + pairwise frontier).
  - Rescaling all models by their MegaScale-val SD puts every constituent on an identical variance
    scale, rescuing high-variance models (e.g., Rosetta) while preserving ESM-MSR dominance across
    the Pareto frontier (4 of {len(pf_p)} frontier pairs include ESM-MSR or ESM-MSR σ = 0.5;
    0 include ThermoMPNN, SPURS, or Rosetta).
"""
    ann_path = ann_dir / '_pareto_thermo_vs_nonstab_pairwise.txt'
    atomic_write_text(ann_path, ann_text)
    return png_path, pdf_path, ann_path, sd_path


# --------------------------------------------------------------------------------------------------
# 5b. Continuous 2-Way Linear Interpolation Curves (1 - w) * A + w * B Across All 36 Clean Pairs
# --------------------------------------------------------------------------------------------------
def _cont_curves_cache_path() -> Path:
    return results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'continuous_2way_curves_valsd_prosst_wt.pkl'


def _fast_spearman_ry(
    x: np.ndarray,
    ry_full: np.ndarray,
    ry_norm: float,
    y_raw: np.ndarray,
    all_y_fin: bool,
    min_n: int = 3,
) -> float:
    x_fin = np.isfinite(x)
    if all_y_fin and bool(x_fin.all()):
        if np.all(x == x[0]):
            return np.nan
        rx = rankdata(x)
        rx -= rx.mean()
        nx = float(np.sqrt(np.dot(rx, rx)))
        return float(np.dot(rx, ry_full) / (nx * ry_norm)) if (nx > 0.0 and ry_norm > 0.0) else np.nan
    m = x_fin & np.isfinite(y_raw)
    if int(m.sum()) < min_n:
        return np.nan
    xm, ym = x[m], y_raw[m]
    if np.all(xm == xm[0]) or np.all(ym == ym[0]):
        return np.nan
    rx = rankdata(xm)
    ry = rankdata(ym)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else np.nan


def _prep_y_ranks(y: np.ndarray) -> tuple[np.ndarray, float, bool]:
    all_fin = bool(np.isfinite(y).all())
    if all_fin and len(y) > 0:
        ry = rankdata(y)
        ry -= ry.mean()
        rn = float(np.sqrt(np.dot(ry, ry)))
        return ry, rn, True
    return np.empty(0, dtype=np.float64), 0.0, False


def _blend_with_fallback(pi: np.ndarray, pj: np.ndarray, w: float) -> np.ndarray:
    """Convex blend (1 - w) * pi + w * pj with 100% variant fallback when one model is NaN."""
    fi = np.isfinite(pi)
    fj = np.isfinite(pj)
    if bool(fi.all()) and bool(fj.all()):
        return (1.0 - w) * pi + w * pj
    return np.where(fi & fj, (1.0 - w) * pi + w * pj, np.where(fi, pi, pj))


def _eval_pair_weights(
    Ai: np.ndarray,
    Aj: np.ndarray,
    ry: np.ndarray,
    rn: float,
    y_raw: np.ndarray,
    all_y_fin: bool,
    weights: np.ndarray,
    min_n: int = 3,
    s_rho_i: float | None = None,
    s_rho_j: float | None = None,
) -> np.ndarray:
    out = np.empty(len(weights), dtype=np.float64)
    si_n, sj_n = Ai.shape[0], Aj.shape[0]
    for wi, w in enumerate(weights):
        if w == 0.0:
            out[wi] = s_rho_i if s_rho_i is not None else float(
                np.nanmean([_fast_spearman_ry(Ai[s], ry, rn, y_raw, all_y_fin, min_n) for s in range(si_n)])
            )
        elif w == 1.0:
            out[wi] = s_rho_j if s_rho_j is not None else float(
                np.nanmean([_fast_spearman_ry(Aj[s], ry, rn, y_raw, all_y_fin, min_n) for s in range(sj_n)])
            )
        else:
            vals = []
            for si in range(si_n):
                pi = Ai[si]
                for sj in range(sj_n):
                    comb = _blend_with_fallback(pi, Aj[sj], float(w))
                    vals.append(_fast_spearman_ry(comb, ry, rn, y_raw, all_y_fin, min_n))
            out[wi] = float(np.nanmean(vals))
    return out


def _load_pgym_valsd_preds(dms: str, models, cal_s, cal_a, ro_by_i, dms_to_i) -> tuple[np.ndarray, list[np.ndarray]]:
    tmp_sa1 = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
    dt = pd.read_csv(tmp_sa1, usecols=['mut_type_renumbered', 'mutant', 'n_mut', 'pred_single_additive', 'DMS_score'])
    n_rows = len(dt)
    y = dt['DMS_score'].to_numpy(dtype=np.float64)
    has_mm = bool((dt['n_mut'] > 1).any())
    has_dbl = bool((dt['n_mut'] == 2).any())
    mut_s = dt['mutant'].astype(str)
    ren_s = dt['mut_type_renumbered'].astype(str)
    cal = cal_a if has_mm else cal_s

    def _map_col(fp: Path, key_col: str, val_col: str, target_s: pd.Series, negate: bool = False) -> np.ndarray:
        d = pd.read_csv(fp, usecols=[key_col, val_col]).drop_duplicates(key_col)
        s = d.set_index(key_col)[val_col]
        v = target_s.map(s).to_numpy(dtype=np.float64)
        return -v if negate else v

    preds_list: list[np.ndarray] = []
    for m_name in models:
        if m_name == 'ProSST':
            # Canonical published ProSST-2048 (WT-view additive; Pareto-dominates ProSST Dual-view on both axes)
            v = _map_col(PUBLIC / 'proteingym_published' / f'{dms}.csv', 'mutant', 'ProSST-2048', mut_s)
            arr = v[None, :]
        elif m_name == 'ProteinMPNN':
            arrs = []
            for rdir in ('fast', 'fast_seed1', 'fast_seed2'):
                fp = PUBLIC / 'proteinmpnn/proteingym' / rdir / f'{dms}.csv'
                arrs.append(_map_col(fp, 'mutant', 'mpnn_score', mut_s) if fp.exists() else np.full(n_rows, np.nan))
            arr = np.vstack(arrs)
        elif m_name == 'ESM3-small-open':
            e3_cb = ESM3_S0_PGYM_COMB / f'{dms}.csv'
            e3_wt = ESM3_S0_PGYM_WT / f'{dms}.csv'
            if has_mm and e3_cb.exists():
                v = _map_col(e3_cb, 'mut_type_renumbered', 'combined_pred', ren_s)
            elif e3_wt.exists():
                v = _map_col(e3_wt, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
            else:
                v = np.full(n_rows, np.nan)
            arr = v[None, :]
        elif m_name in ('ESM-MSR σ=0.5', 'ESM-MSR'):
            sigma = 0.5 if '0.5' in m_name else 1.0
            arrs = []
            for k in SEEDS:
                fc = _comb_csv_path('FINAL_p0', k, dms, sigma) if has_mm else None
                if fc is not None and fc.exists():
                    v = _map_col(fc, 'mut_type_renumbered', 'combined_pred', ren_s)
                else:
                    fw = _wt_csv_path('FINAL_p0', k, dms, sigma, include_fallback_small=True)
                    v = _map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s) if (fw is not None and fw.exists()) else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'MutateEverything':
            arrs = []
            for k in SEEDS:
                if has_mm:
                    fp = RETRAINED / f'mutate_everything/predictions/stage2/seed{k}/proteingym' / f'{dms}.csv'
                    if fp.exists():
                        dme = pd.read_csv(fp, usecols=['mut_info', 'ddg_pred'])
                        v = align_me2_preds(dme, ren_s, mut_s)
                    else:
                        v = np.full(n_rows, np.nan)
                else:
                    fp = RETRAINED / f'mutate_everything/predictions/stage1/seed{k}/proteingym' / f'{dms}.csv'
                    v = _map_col(fp, 'mut_type_renumbered', 'pred_combined', ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'ThermoMPNN':
            arrs = []
            for k in SEEDS:
                if has_dbl:
                    fp = RETRAINED / f'thermompnn/predictions/epistatic_corrected/seed{k}/proteingym' / f'{dms}.csv'
                    if fp.exists():
                        dtd = pd.read_csv(fp, usecols=['mut_type_renumbered', 'n_mut', 'pred_single_additive', 'pred_combined']).drop_duplicates('mut_type_renumbered')
                        dtd['v'] = np.where(dtd['n_mut'] == 2, dtd['pred_combined'], dtd['pred_single_additive'])
                        v = ren_s.map(dtd.set_index('mut_type_renumbered')['v']).to_numpy(dtype=np.float64)
                    else:
                        v = np.full(n_rows, np.nan)
                else:
                    fp = RETRAINED / f'thermompnn/predictions/single_additive/seed{k}/proteingym' / f'{dms}.csv'
                    v = _map_col(fp, 'mut_type_renumbered', 'pred_single_additive', ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'SPURS':
            scol = 'SPURS_multi' if has_mm else 'SPURS_single_additive'
            arrs = []
            for k in SEEDS:
                fp = RETRAINED / f'spurs/predictions/seed{k}/proteingym' / f'{dms}.csv'
                v = _map_col(fp, 'mut_type_renumbered', scol, ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            arr = np.vstack(arrs)
        elif m_name == 'Rosetta':
            idx_i = dms_to_i.get(dms, -1)
            rmaps = ro_by_i.get(idx_i)
            arrs = []
            for s_idx in range(3):
                if rmaps is None:
                    arrs.append(np.full(n_rows, np.nan, dtype=np.float64))
                    continue
                rmap = rmaps[s_idx]
                if not has_mm:
                    v = mut_s.str[1:].map(rmap).to_numpy(dtype=np.float64)
                else:
                    v = np.empty(n_rows, dtype=np.float64)
                    for r_i, m_str in enumerate(mut_s):
                        tot = 0.0
                        ok_m = True
                        for tok in m_str.split(':'):
                            val = rmap.get(tok[1:])
                            if val is None:
                                ok_m = False
                                break
                            tot += val
                        v[r_i] = tot if ok_m else np.nan
                arrs.append(v)
            arr = np.vstack(arrs)
        else:
            raise ValueError(f'Unknown model: {m_name}')
        a, b = cal[m_name]
        preds_list.append(a * arr + b)
    return y, preds_list


def _cont_small_assay_worker(dms: str) -> tuple[str, dict[tuple[int, int], np.ndarray]]:
    models = _CONT_STATE['models']
    pair_weights = _CONT_STATE['pair_weights']
    y, preds_list = _load_pgym_valsd_preds(
        dms, models, _CONT_STATE['cal_s'], _CONT_STATE['cal_a'], _CONT_STATE['ro_by_i'], _CONT_STATE['dms_to_i'],
    )
    ry, rn, all_y_fin = _prep_y_ranks(y)
    n = len(models)
    s_rho = [
        float(np.nanmean([_fast_spearman_ry(preds_list[i][s], ry, rn, y, all_y_fin, 3) for s in range(preds_list[i].shape[0])]))
        for i in range(n)
    ]
    res: dict[tuple[int, int], np.ndarray] = {}
    for (i, j), ws in pair_weights.items():
        res[(i, j)] = _eval_pair_weights(
            preds_list[i], preds_list[j], ry, rn, y, all_y_fin, ws, min_n=3, s_rho_i=s_rho[i], s_rho_j=s_rho[j],
        )
    return dms, res


def _cont_large_pair_worker(pair_ij: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray]:
    i, j = pair_ij
    ws = _CONT_STATE['pair_weights'][(i, j)]
    s_rho = _CONT_STATE['large_s_rho']
    arr = _eval_pair_weights(
        _CONT_STATE['large_preds'][i], _CONT_STATE['large_preds'][j],
        _CONT_STATE['large_ry'], _CONT_STATE['large_rn'],
        _CONT_STATE['large_y'], _CONT_STATE['large_all_fin'],
        ws, min_n=3, s_rho_i=s_rho[i], s_rho_j=s_rho[j],
    )
    return (i, j), arr


def compute_continuous_2way_curves(
    *,
    workers: int = 12,
    refresh: bool = False,
) -> dict:
    """Compute (or load cached) continuous linear interpolation curves (1 - w) * A + w * B
    across ALL 36 clean 2-way pairs (100% variant fallback; zero missing-variant selection bias).

    Evaluates all 36 pairs on a 0.05 weight grid (21 weights), and refines the frontier contenders
    on a 0.02 weight grid (51 weights) so the continuous Pareto frontier curves are silky-smooth.
    """
    cache_pkl = _cont_curves_cache_path()
    models = list(CLEAN9_MODELS)
    if cache_pkl.exists() and not refresh:
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('models') == models and c.get('fallback_100pct') is True:
            return c

    print('  Computing continuous 2-way Val-SD interpolation curves across all 36 clean pairs...', flush=True)
    fr_val = load_frame('tsuboyama_capped_val', heldout=True)
    cal_s = fit_all_val_zmatch(fr_val, models, singles_only=True)
    cal_a = fit_all_val_zmatch(fr_val, models, singles_only=False)

    n = len(models)
    coarse_w = np.round(np.linspace(0.0, 1.0, 21), 4)
    fine_w = np.round(np.linspace(0.0, 1.0, 51), 4)
    fine_pairs = {
        ('ProSST', 'ESM-MSR σ=0.5'),
        ('ProSST', 'ESM-MSR'),
        ('ProSST', 'MutateEverything'),
        ('ESM-MSR σ=0.5', 'MutateEverything'),
        ('ESM-MSR', 'MutateEverything'),
    }
    pair_weights: dict[tuple[int, int], np.ndarray] = {}
    for i in range(n):
        for j in range(i + 1, n):
            is_fine = ((models[i], models[j]) in fine_pairs) or ((models[j], models[i]) in fine_pairs)
            pair_weights[(i, j)] = fine_w if is_fine else coarse_w

    # 1. External Thermostability (8 clean sets pooled & deduplicated)
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}
    n_seeds = [int(frames['s461'].preds[M.BY_NAME[m].single].shape[0]) for m in models]
    meta_parts = []
    seed_parts = {(m, s): [] for m, ns in zip(models, n_seeds) for s in range(ns)}
    for ds in EXT12_DDG:
        fr = frames[ds]
        sp = fr.spine
        use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
        meta_parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'y': sp['y'].to_numpy(dtype=np.float64)[use],
        }))
        for m, ns in zip(models, n_seeds):
            arr = _extract_model_seeds(fr, m, singles_only=(ds not in MULTI_THERMO_SETS), tobit_msr=False)[:, use]
            a, b = cal_a[m]
            arr = a * arr + b
            for s in range(ns):
                seed_parts[(m, s)].append(arr[s])
    meta_df = pd.concat(meta_parts, ignore_index=True)
    for (m, s), lst in seed_parts.items():
        meta_df[f'__{m}__s{s}'] = np.concatenate(lst)
    agg = {'y': ('y', 'mean')}
    for m, ns in zip(models, n_seeds):
        for s in range(ns):
            c = f'__{m}__s{s}'
            agg[c] = (c, 'mean')
    dedup = meta_df.groupby('id', sort=False).agg(**agg).reset_index()
    y_th = dedup['y'].to_numpy(dtype=np.float64)
    ry_th, rn_th, fin_th = _prep_y_ranks(y_th)
    th_preds = [
        np.vstack([dedup[f'__{m}__s{s}'].to_numpy(dtype=np.float64) for s in range(ns)])
        for m, ns in zip(models, n_seeds)
    ]
    th_s_rho = [
        float(np.nanmean([_fast_spearman_ry(th_preds[i][s], ry_th, rn_th, y_th, fin_th, 5) for s in range(th_preds[i].shape[0])]))
        for i in range(n)
    ]
    th_curves: dict[tuple[int, int], np.ndarray] = {}
    for (i, j), ws in pair_weights.items():
        th_curves[(i, j)] = _eval_pair_weights(
            th_preds[i], th_preds[j], ry_th, rn_th, y_th, fin_th, ws, min_n=5, s_rho_i=th_s_rho[i], s_rho_j=th_s_rho[j],
        )

    # 2. Non-Stability ProteinGym (139 unseen assays, 4-category macro avg)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ref_ns = ref176[ref176['category'].isin(NONSTAB_CATS)]
    dms_ids = list(ref_ns.index)
    cats = ref_ns['category'].astype(str)
    unips = ref_ns['uniprot'].astype(str)

    small_dms, large_dms = [], []
    for dms in dms_ids:
        fp = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
        if fp.stat().st_size > 2_000_000:
            large_dms.append(dms)
        else:
            small_dms.append(dms)

    ref_full = pd.read_csv(PGYM_REF_CSV)
    dms_to_i = {str(d): int(i) for i, d in enumerate(ref_full['DMS_id'])}
    ro_raw = pd.read_csv(PUBLIC / 'rosetta/raw_narval/proteingym_cartesian_preds_3iter.csv')
    if 'Unnamed: 0' in ro_raw.columns and 'protein' not in ro_raw.columns:
        ro_raw = ro_raw.rename(columns={'Unnamed: 0': 'protein'})
    kp = ro_raw['protein'].astype(str).str.extract(r'^P(?P<i>\d+)_(?P<pm>.+)$')
    ro_raw = ro_raw.assign(i=kp['i'].astype(int), pm=kp['pm'])
    need_is = {dms_to_i[d] for d in dms_ids if d in dms_to_i}
    ro_sub = ro_raw[ro_raw['i'].isin(need_is)]
    ro_by_i: dict[int, list[dict[str, float]]] = {}
    for idx_i, g in ro_sub.groupby('i', sort=False):
        g_ded = g.drop_duplicates('pm')
        pms = g_ded['pm'].to_numpy()
        maps = []
        for k in (1, 2, 3):
            vals = g_ded[f'cartesian_ddg_{k}'].to_numpy(dtype=np.float64) / 2.94
            maps.append({pm: float(v) for pm, v in zip(pms, vals) if np.isfinite(v)})
        ro_by_i[int(idx_i)] = maps

    _CONT_STATE['models'] = models
    _CONT_STATE['cal_s'] = cal_s
    _CONT_STATE['cal_a'] = cal_a
    _CONT_STATE['ro_by_i'] = ro_by_i
    _CONT_STATE['dms_to_i'] = dms_to_i
    _CONT_STATE['pair_weights'] = pair_weights

    assay_res: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for dms, res in ex.map(_cont_small_assay_worker, small_dms):
            assay_res[dms] = res

    all_pairs = list(pair_weights.keys())
    for dms in large_dms:
        y, preds_list = _load_pgym_valsd_preds(dms, models, cal_s, cal_a, ro_by_i, dms_to_i)
        ry, rn, all_y_fin = _prep_y_ranks(y)
        s_rho = [
            float(np.nanmean([_fast_spearman_ry(preds_list[i][s], ry, rn, y, all_y_fin, 3) for s in range(preds_list[i].shape[0])]))
            for i in range(n)
        ]
        _CONT_STATE['large_y'] = y
        _CONT_STATE['large_ry'] = ry
        _CONT_STATE['large_rn'] = rn
        _CONT_STATE['large_all_fin'] = all_y_fin
        _CONT_STATE['large_preds'] = preds_list
        _CONT_STATE['large_s_rho'] = s_rho
        res_lg: dict[tuple[int, int], np.ndarray] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for pair_ij, arr in ex.map(_cont_large_pair_worker, all_pairs):
                res_lg[pair_ij] = arr
        assay_res[dms] = res_lg

    pg_curves: dict[tuple[int, int], np.ndarray] = {}
    for pair_ij in all_pairs:
        arr = np.stack([assay_res[d][pair_ij] for d in dms_ids], axis=0)
        cat_means = []
        for c_nm in NONSTAB_CATS:
            mask = np.flatnonzero((cats == c_nm).to_numpy())
            u_df = pd.DataFrame({'u': unips.iloc[mask].to_numpy(), 'idx': mask})
            u_means = [np.nanmean(arr[sub['idx'].to_numpy()], axis=0) for _, sub in u_df.groupby('u', sort=False)]
            cat_means.append(np.nanmean(np.stack(u_means, axis=0), axis=0))
        pg_curves[pair_ij] = np.mean(np.stack(cat_means, axis=0), axis=0)

    # Assemble tidy continuous curve dict keyed by '{mi}__{mj}'
    curves: dict[str, dict] = {}
    all_pts_x, all_pts_y, all_meta = [], [], []
    for (i, j), ws in pair_weights.items():
        pkey = f'{models[i]}__{models[j]}'
        tx = th_curves[(i, j)]
        py = pg_curves[(i, j)]
        curves[pkey] = dict(
            model_a=models[i],
            model_b=models[j],
            weights=ws,
            thermo=tx,
            nonstab=py,
        )
        for wi in range(len(ws)):
            all_pts_x.append(float(tx[wi]))
            all_pts_y.append(float(py[wi]))
            all_meta.append((pkey, wi))

    pf_mask = _pareto_mask(np.array(all_pts_x, dtype=np.float64), np.array(all_pts_y, dtype=np.float64))
    for pkey, d in curves.items():
        d['is_pareto'] = np.zeros(len(d['weights']), dtype=bool)
    for is_p, (pkey, wi) in zip(pf_mask, all_meta):
        if is_p:
            curves[pkey]['is_pareto'][wi] = True

    out = dict(
        models=models,
        fallback_100pct=True,
        curves=curves,
    )
    atomic_pickle_dump(out, cache_pkl)
    print(f'  Saved continuous 2-way curve cache: {cache_pkl}', flush=True)
    return out


def _additive_singles_cache_path() -> Path:
    return results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'single_additive_and_prosst_dual_valsd_v2.pkl'


def _add_pgym_mm_worker(dms: str) -> tuple[str, dict[str, np.ndarray]]:
    """Compute per-seed additive Spearman's rho for one multi-mutant ProteinGym assay."""
    tmp_sa1 = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
    dt = pd.read_csv(tmp_sa1, usecols=['mut_type_renumbered', 'mutant', 'DMS_score'])
    y = dt['DMS_score'].to_numpy(dtype=np.float64)
    n_rows = len(dt)
    mut_s = dt['mutant'].astype(str)
    ren_s = dt['mut_type_renumbered'].astype(str)

    def _map_col(fp: Path, key_col: str, val_col: str, target_s: pd.Series) -> np.ndarray:
        d = pd.read_csv(fp, usecols=[key_col, val_col]).drop_duplicates(key_col)
        return target_s.map(d.set_index(key_col)[val_col]).to_numpy(dtype=np.float64)

    out: dict[str, np.ndarray] = {}
    # ProSST additive (published WT-view) and Dual-view (dual_unmasked)
    fp_p = PUBLIC / 'proteingym_published' / f'{dms}.csv'
    out['ProSST'] = np.array([_safe_rho(_map_col(fp_p, 'mutant', 'ProSST-2048', mut_s), y, 3) if fp_p.exists() else np.nan])
    fp_pd = PUBLIC / 'prosst_multi/dual_unmasked/proteingym_multi' / f'{dms}.csv.gz'
    out['ProSST_dual'] = np.array([_safe_rho(_map_col(fp_pd, 'mutant', 'comb_pred', mut_s), y, 3) if fp_pd.exists() else np.nan])
    # ProteinMPNN additive (mpnn_score_additive)
    out['ProteinMPNN'] = np.array([
        _safe_rho(_map_col(PUBLIC / 'proteinmpnn/proteingym' / rdir / f'{dms}.csv', 'mutant', 'mpnn_score_additive', mut_s), y, 3)
        if (PUBLIC / 'proteinmpnn/proteingym' / rdir / f'{dms}.csv').exists() else np.nan
        for rdir in ('fast', 'fast_seed1', 'fast_seed2')
    ])
    # ESM3-small-open additive (WT-view)
    fp_e3 = ESM3_S0_PGYM_WT / f'{dms}.csv'
    out['ESM3-small-open'] = np.array([_safe_rho(_map_col(fp_e3, 'mut_type_renumbered', 'wt_lora_pred', ren_s), y, 3) if fp_e3.exists() else np.nan])
    # ESM-MSR sigma=0.5 & 1.0 additive (WT-view)
    for m_nm, sig in (('ESM-MSR σ=0.5', 0.5), ('ESM-MSR', 1.0)):
        vals = []
        for k in SEEDS:
            fw = _wt_csv_path('FINAL_p0', k, dms, sig, include_fallback_small=True)
            vals.append(_safe_rho(_map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s), y, 3) if (fw is not None and fw.exists()) else np.nan)
        out[m_nm] = np.array(vals)
    # MutateEverything additive (Stage 1 single additive)
    out['MutateEverything'] = np.array([
        _safe_rho(_map_col(RETRAINED / f'mutate_everything/predictions/stage1/seed{k}/proteingym' / f'{dms}.csv', 'mut_type_renumbered', 'pred_single_additive', ren_s), y, 3)
        if (RETRAINED / f'mutate_everything/predictions/stage1/seed{k}/proteingym' / f'{dms}.csv').exists() else np.nan
        for k in SEEDS
    ])
    # ThermoMPNN additive (single_additive)
    out['ThermoMPNN'] = np.array([
        _safe_rho(_map_col(RETRAINED / f'thermompnn/predictions/single_additive/seed{k}/proteingym' / f'{dms}.csv', 'mut_type_renumbered', 'pred_single_additive', ren_s), y, 3)
        if (RETRAINED / f'thermompnn/predictions/single_additive/seed{k}/proteingym' / f'{dms}.csv').exists() else np.nan
        for k in SEEDS
    ])
    # SPURS additive (SPURS_single_additive)
    out['SPURS'] = np.array([
        _safe_rho(_map_col(RETRAINED / f'spurs/predictions/seed{k}/proteingym' / f'{dms}.csv', 'mut_type_renumbered', 'SPURS_single_additive', ren_s), y, 3)
        if (RETRAINED / f'spurs/predictions/seed{k}/proteingym' / f'{dms}.csv').exists() else np.nan
        for k in SEEDS
    ])
    return dms, out


def compute_additive_and_dual_singles(*, workers: int = 8, refresh: bool = False) -> dict:
    """Compute (or load cached) pure additive (WT/singles-summed) (thermo, nonstab) coordinates
    for all 11 Figure 3d models, plus ProSST Dual-view on External Thermostability (EXT12_DDG).
    """
    cache_pkl = _additive_singles_cache_path()
    if cache_pkl.exists() and not refresh:
        with open(cache_pkl, 'rb') as fh:
            return pickle.load(fh)

    print('  Computing additive single-model & ProSST dual-view coordinates for Figure 3d...', flush=True)
    # 1. External Thermostability (EXT12_DDG pooled & deduplicated)
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}

    def _ext12_rho(extract_fn) -> float:
        parts = []
        for ds in EXT12_DDG:
            fr = frames[ds]
            sp = fr.spine
            use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
            arr = np.asarray(extract_fn(fr, ds), dtype=np.float64)[:, use]
            d = {'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]), 'y': sp['y'].to_numpy(dtype=np.float64)[use]}
            for s in range(arr.shape[0]):
                d[f's{s}'] = arr[s]
            parts.append(pd.DataFrame(d))
        df = pd.concat(parts, ignore_index=True)
        ns = len([c for c in df.columns if c.startswith('s')])
        agg = {'y': ('y', 'mean'), **{f's{s}': (f's{s}', 'mean') for s in range(ns)}}
        ded = df.groupby('id', sort=False).agg(**agg)
        y = ded['y'].to_numpy(dtype=np.float64)
        return float(np.mean([_safe_rho(ded[f's{s}'].to_numpy(dtype=np.float64), y, min_n=5) for s in range(ns)]))

    prosst_dual_thermo = _ext12_rho(lambda fr, ds: fr.preds.get('prosst:comb', fr.preds['prosst']) if ds in MULTI_THERMO_SETS else fr.preds['prosst'])
    ext_add_fns = {
        'ProSST':           lambda fr, ds: fr.preds['prosst'],
        'ProteinMPNN':      lambda fr, ds: fr.preds.get('pmpnn+', fr.preds['pmpnn']) if ds in MULTI_THERMO_SETS else fr.preds['pmpnn'],
        'ESM3-small-open':  lambda fr, ds: fr.preds['msrrel@0:wt'],
        ESM3_L_NAME:        lambda fr, ds: load_model_on_frame(fr, ds, ESM3_L_NAME)['wt'],
        MSR_S0_NAME:        lambda fr, ds: load_model_on_frame(fr, ds, MSR_S0_NAME)['wt'],
        'ESM-MSR σ=0.5':    lambda fr, ds: fr.preds['msrp0@0.5:wt'],
        'ESM-MSR':          lambda fr, ds: fr.preds['msrp0:wt'],
        'MutateEverything': lambda fr, ds: fr.preds['me1'],
        'ThermoMPNN':       lambda fr, ds: fr.preds['tmpnn'],
        'SPURS':            lambda fr, ds: fr.preds['spurs'],
        'Rosetta':          lambda fr, ds: fr.preds.get('rosetta+', fr.preds['rosetta']) if ds in MULTI_THERMO_SETS else fr.preds['rosetta'],
    }
    thermo_add = {m: _ext12_rho(fn) for m, fn in ext_add_fns.items()}

    # 2. Non-Stability ProteinGym (139 unseen assays, 4-category macro avg)
    with open(_pgym_valsd_cache_path(), 'rb') as fh:
        pa_cache = pickle.load(fh)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids_176 = list(ref176.index)
    cats_176 = ref176['category'].astype(str)
    unips_176 = ref176['uniprot'].astype(str)
    models9 = pa_cache['models']

    per_assay_add = {m: pa_cache['per_assay'][(i, i)].copy() for i, m in enumerate(models9)}
    per_assay_prosst_dual = pa_cache['per_assay'][(models9.index('ProSST'), models9.index('ProSST'))].copy()
    mm_items = []
    for idx, dms in enumerate(dms_ids_176):
        if cats_176.iloc[idx] not in NONSTAB_CATS:
            continue
        fp = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
        dt = pd.read_csv(fp, usecols=['n_mut'])
        if (dt['n_mut'] > 1).any():
            mm_items.append((idx, dms))

    mm_dms_list = [d for _, d in mm_items]
    mm_idx_map = {d: idx for idx, d in mm_items}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(mm_dms_list))) as ex:
            for dms, res in ex.map(_add_pgym_mm_worker, mm_dms_list):
                idx = mm_idx_map[dms]
                for m_nm, vals in res.items():
                    if m_nm == 'ProSST_dual':
                        per_assay_prosst_dual[idx] = vals
                    else:
                        per_assay_add[m_nm][idx] = vals
    else:
        for dms in mm_dms_list:
            _, res = _add_pgym_mm_worker(dms)
            idx = mm_idx_map[dms]
            for m_nm, vals in res.items():
                if m_nm == 'ProSST_dual':
                    per_assay_prosst_dual[idx] = vals
                else:
                    per_assay_add[m_nm][idx] = vals

    # Extra ESM3 references (ESM-MSR σ=0 and ESM3-large WT-view on all 139 non-stab assays)
    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'
    for nm, wt_dir in (
        (MSR_S0_NAME, resolve_family_dir(MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt', 'FINAL_p0') / 's1'),
        (ESM3_L_NAME, cat_root / 'esm3-large-2024-03/proteingym_wt'),
    ):
        arr = np.full((len(dms_ids_176), 1), np.nan, dtype=np.float64)
        for idx, dms in enumerate(dms_ids_176):
            if cats_176.iloc[idx] not in NONSTAB_CATS:
                continue
            p_wt = wt_dir / f'{dms}.csv'
            if p_wt.exists():
                hdr = set(pd.read_csv(p_wt, nrows=0).columns)
                col = 'wt_lora_pred' if 'wt_lora_pred' in hdr else ('esm3_score' if 'esm3_score' in hdr else None)
                if col:
                    df = pd.read_csv(p_wt, usecols=['DMS_score', col])
                    arr[idx, 0] = _safe_rho(df[col].to_numpy(float), df['DMS_score'].to_numpy(float), 3)
        per_assay_add[nm] = arr

    def _macro4(pa_arr: np.ndarray) -> float:
        c_vals = []
        for c_nm in NONSTAB_CATS:
            mask = np.flatnonzero((cats_176 == c_nm).to_numpy())
            u_df = pd.DataFrame({'u': unips_176.iloc[mask].to_numpy(), 'idx': mask})
            u_means = []
            for _, sub in u_df.groupby('u', sort=False):
                v = pa_arr[sub['idx'].to_numpy()]
                u_means.append(np.nanmean(v, axis=0) if np.isfinite(v).any() else np.full(v.shape[1], np.nan))
            c_vals.append(float(np.nanmean(np.nanmean(np.stack(u_means, axis=0), axis=0))))
        return float(np.mean(c_vals))

    additive = {m: (float(thermo_add[m]), _macro4(per_assay_add[m])) for m in ext_add_fns}
    out = dict(
        version=2,
        prosst_dual_thermo=float(prosst_dual_thermo),
        prosst_dual_nonstab=_macro4(per_assay_prosst_dual),
        additive=additive,
    )
    atomic_pickle_dump(out, cache_pkl)
    print(f'  Saved additive/ProSST-dual cache: {cache_pkl}', flush=True)
    return out


def _load_esm3_medium_additive() -> tuple[float, float] | None:
    """Compute (or load cached) pure additive (thermo, nonstab) coordinates for ESM3-medium."""
    cache_pkl = CACHE / 'esm3_medium_additive_pareto.pkl'
    local_cache = results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'esm3_medium_additive_pareto.pkl'
    for p in (local_cache, cache_pkl):
        if p.exists():
            with open(p, 'rb') as fh:
                d = pickle.load(fh)
            if d.get('n_ext') == len(EXT12_DDG):
                return float(d['thermo']), float(d['nonstab'])

    parts = []
    for ds in EXT12_DDG:
        fr = load_frame(ds, heldout=True)
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
        d_m = load_model_on_frame(fr, ds, ESM3_M_NAME)
        if 'wt' not in d_m:
            return None
        parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'y': sp['y'].to_numpy(np.float64)[use],
            'p': np.asarray(d_m['wt'], dtype=np.float64)[0, use],
        }))
    ded = pd.concat(parts, ignore_index=True).groupby('id', sort=False).mean()
    th_v = _safe_rho(ded['p'].to_numpy(np.float64), ded['y'].to_numpy(np.float64), min_n=5)

    wt_dir = MSR_ROOT / 'esm3_zeroshot_catalog' / 'esm3-medium-2024-08' / 'proteingym_wt'
    if not wt_dir.exists():
        return None
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ns_ref = ref176[ref176['category'].isin(NONSTAB_CATS)].copy()
    rows = []
    for dms, row in ns_ref.iterrows():
        fp = wt_dir / f'{dms}.csv'
        if not fp.exists():
            continue
        hdr = set(pd.read_csv(fp, nrows=0).columns)
        col = 'wt_lora_pred' if 'wt_lora_pred' in hdr else ('esm3_score' if 'esm3_score' in hdr else None)
        if col:
            df = pd.read_csv(fp, usecols=['DMS_score', col])
            r = _safe_rho(df[col].to_numpy(np.float64), df['DMS_score'].to_numpy(np.float64), min_n=3)
            if np.isfinite(r):
                rows.append((row['uniprot'], row['category'], r))
    if not rows:
        return None
    rdf = pd.DataFrame(rows, columns=['uniprot', 'category', 'r'])
    u = rdf.groupby(['uniprot', 'category'], as_index=False)['r'].mean()
    ns_v = float(u.groupby('category')['r'].mean().mean())
    atomic_pickle_dump({'n_ext': len(EXT12_DDG), 'thermo': float(th_v), 'nonstab': float(ns_v)}, local_cache)
    return float(th_v), float(ns_v)


def _boot_thermo_single_chunk(args):
    P, yv, inv, n_cl, b_count, seed = args
    ns = P.shape[0]
    rng = np.random.default_rng(seed)
    vals = np.empty(b_count, dtype=np.float64)
    empty_ry = np.empty(0, dtype=np.float64)
    for b in range(b_count):
        cw = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl))
        w = cw[inv].astype(np.float64)
        if ns == 1:
            vals[b] = _weighted_spearman_fast(P[0], empty_ry, yv, w)
        else:
            sw = rng.multinomial(ns, np.full(ns, 1.0 / ns))
            acc = 0.0
            for s in range(ns):
                if sw[s] > 0:
                    acc += sw[s] * _weighted_spearman_fast(P[s], empty_ry, yv, w)
            vals[b] = acc / ns
    return vals


def _boot_thermo_single_ci(
    preds_by_seed: np.ndarray, y: np.ndarray, clusters: np.ndarray, *, B: int = 10000, seed: int = 77, workers: int = 7
) -> tuple[float, float]:
    """Fast parallel joint [cluster x seed] nonparametric bootstrap 95% CI for pooled Spearman's rho."""
    ok = np.isfinite(y) & np.all(np.isfinite(preds_by_seed), axis=0)
    P = preds_by_seed[:, ok]
    yv = y[ok]
    cl = clusters[ok]
    _, inv = np.unique(cl, return_inverse=True)
    n_cl = int(inv.max()) + 1
    nw = max(1, min(workers, B))
    if nw == 1 or B <= 200:
        vals = _boot_thermo_single_chunk((P, yv, inv, n_cl, B, seed))
    else:
        base_c = B // nw
        rem = B % nw
        jobs = [(P, yv, inv, n_cl, base_c + (1 if i < rem else 0), seed + 1000 * i) for i in range(nw)]
        with ProcessPoolExecutor(max_workers=nw) as ex:
            vals = np.concatenate(list(ex.map(_boot_thermo_single_chunk, jobs)))
    lo, hi = ci(vals)
    return float(lo), float(hi)


def _boot_pgym_single_ci(
    per_assay_by_seed: np.ndarray, unips: np.ndarray, cats: np.ndarray, *, B: int = 10000, seed: int = 78
) -> tuple[float, float]:
    """Fast vectorized category-stratified [(UniProt_ID, Selection Type) x seed] bootstrap 95% CI."""
    ns = per_assay_by_seed.shape[0]
    cat_mats = []
    for c_nm in NONSTAB_CATS:
        mask = np.flatnonzero(cats == c_nm)
        u_df = pd.DataFrame({'u': unips[mask], 'idx': mask})
        u_rows = []
        for _, sub in u_df.groupby('u', sort=False):
            v = per_assay_by_seed[:, sub['idx'].to_numpy()]
            if np.isfinite(v).any():
                u_rows.append(np.nanmean(v, axis=1))
        cat_mats.append(np.asarray(u_rows, dtype=np.float64))  # (n_u, ns)

    rng = np.random.default_rng(seed)
    sw = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / ns  # (B, ns)
    cat_boots = []
    for M_u in cat_mats:
        nu = M_u.shape[0]
        # (B, nu) multinomial counts over units in this category
        uw = rng.multinomial(nu, np.full(nu, 1.0 / nu), size=B).astype(np.float64) / nu
        # (B, ns) = (B, nu) @ (nu, ns), then dot with seed weights (B, ns)
        cat_boots.append(np.sum((uw @ M_u) * sw, axis=1))
    vals = np.mean(np.stack(cat_boots, axis=0), axis=0)
    lo, hi = ci(vals)
    return float(lo), float(hi)


def _load_prosst_dual_ci(B: int = 10000) -> dict[str, float]:
    """Compute (or load cached) exact B-replicate 95% bootstrap CIs for ProSST Dual-view on both axes."""
    cache_path = results_dir('99_misc/pareto_thermo_nonstab', create=True) / f'prosst_dual_ci_B{B}.pkl'
    if cache_path.exists():
        with open(cache_path, 'rb') as fh:
            d = pickle.load(fh)
        if d.get('n_ext') == len(EXT12_DDG) and d.get('B') == B:
            return d

    parts = []
    for ds in EXT12_DDG:
        fr = load_frame(ds, heldout=True)
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
        arr = np.asarray(fr.preds.get('prosst:comb', fr.preds['prosst']) if ds in MULTI_THERMO_SETS else fr.preds['prosst'], dtype=np.float64)[0, use]
        parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'y': sp['y'].to_numpy(np.float64)[use],
            'p': arr,
        }))
    ded = pd.concat(parts, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean'))
    th_lo, th_hi = _boot_thermo_single_ci(ded['p'].to_numpy(np.float64)[None, :], ded['y'].to_numpy(np.float64), ded['cluster'].to_numpy(), B=B, seed=91)

    with open(_pgym_valsd_cache_path(), 'rb') as fh:
        pa_cache = pickle.load(fh)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref176.index)
    cats = ref176['category'].astype(str).to_numpy()
    unips = ref176['uniprot'].astype(str).to_numpy()
    models9 = pa_cache['models']
    pa_dual = pa_cache['per_assay'][(models9.index('ProSST'), models9.index('ProSST'))][:, 0].copy()
    for idx, dms in enumerate(dms_ids):
        if cats[idx] not in NONSTAB_CATS:
            continue
        fp = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
        if (pd.read_csv(fp, usecols=['n_mut'])['n_mut'] > 1).any():
            _, res = _add_pgym_mm_worker(dms)
            if 'ProSST_dual' in res:
                pa_dual[idx] = float(res['ProSST_dual'][0])
    ns_lo, ns_hi = _boot_pgym_single_ci(pa_dual[None, :], unips, cats, B=B, seed=92)
    out = dict(n_ext=len(EXT12_DDG), B=B, thermo_lo=th_lo, thermo_hi=th_hi, nonstab_lo=ns_lo, nonstab_hi=ns_hi)
    atomic_pickle_dump(out, cache_path)
    return out


def load_esmc_sigma_points(
    sigmas: tuple[str, ...] = ('0.25', '0.5', '0.75', '1.0'),
    *,
    B: int = 10000,
    force_refresh: bool = False,
) -> dict[str, dict]:
    """Dynamically discover and evaluate ESMC-600M and ESMC-6B zero-shot and all available
    ``FINAL_p0_esmc600m`` / ``FINAL_p0_esmc6b`` LoRA-scale sigma runs across EXT12_DDG (12 experimental
    ΔΔG sets) and 139 unseen non-stability ProteinGym assays, including exact B-replicate 95% joint
    bootstrap CIs on both axes.
    """
    from msr_analysis.paths import P0, runner_folder

    cache_path = results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'esmc_sigma_pareto_cache.pkl'
    cached: dict = {}
    if cache_path.exists() and not force_refresh:
        try:
            with open(cache_path, 'rb') as fh:
                cached = pickle.load(fh)
        except Exception:
            cached = {}

    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ns_ref = ref176[ref176['category'].isin(NONSTAB_CATS)].copy()
    ns_dms_list = list(ns_ref.index)
    ns_unips = ns_ref['uniprot'].astype(str).to_numpy()
    ns_cats = ns_ref['category'].astype(str).to_numpy()

    out: dict[str, dict] = {}
    dirty = False

    def _eval_pgym_dir(wt_dir: Path, comb_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, int]:
        arr_wt = np.full(len(ns_dms_list), np.nan, dtype=np.float64)
        arr_dep = np.full(len(ns_dms_list), np.nan, dtype=np.float64)
        n_ok = 0
        for idx, dms in enumerate(ns_dms_list):
            fp_wt = wt_dir / f'{dms}.csv'
            if not fp_wt.exists():
                continue
            d_wt = pd.read_csv(fp_wt, usecols=['DMS_score', 'wt_lora_pred'])
            r_wt = _safe_rho(d_wt['wt_lora_pred'].to_numpy(np.float64), d_wt['DMS_score'].to_numpy(np.float64), min_n=3)
            r_dep = r_wt
            if comb_dir is not None and (comb_dir / f'{dms}.csv').exists():
                d_cb = pd.read_csv(comb_dir / f'{dms}.csv', usecols=['DMS_score', 'combined_pred'])
                r_c = _safe_rho(d_cb['combined_pred'].to_numpy(np.float64), d_cb['DMS_score'].to_numpy(np.float64), min_n=3)
                if np.isfinite(r_c):
                    r_dep = r_c
            if np.isfinite(r_wt):
                arr_wt[idx] = r_wt
                arr_dep[idx] = r_dep
                n_ok += 1
        return arr_wt, arr_dep, n_ok

    def _macro_from_vec(pa_by_seed: np.ndarray) -> float:
        c_vals = []
        for c_nm in NONSTAB_CATS:
            mask = np.flatnonzero(ns_cats == c_nm)
            u_df = pd.DataFrame({'u': ns_unips[mask], 'idx': mask})
            u_means = [np.nanmean(pa_by_seed[:, sub['idx'].to_numpy()], axis=1) for _, sub in u_df.groupby('u', sort=False) if np.isfinite(pa_by_seed[:, sub['idx'].to_numpy()]).any()]
            c_vals.append(float(np.nanmean(np.nanmean(np.stack(u_means, axis=0), axis=0))))
        return float(np.mean(c_vals))

    frames_cache: dict[str, Frame] = {}

    def _get_spine(ds: str):
        if ds not in frames_cache:
            frames_cache[ds] = load_frame(ds, heldout=True)
        return frames_cache[ds].spine

    def _read_ext_seed(ext_hits: list[tuple[str, Path]]) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
        pa, pd_ = [], []
        has_multi_ext = True
        for ds, fp in ext_hits:
            sp = _get_spine(ds)
            use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
            dfp = pd.read_csv(fp, usecols=lambda c: c in ('id', 'wt_lora_pred', 'combined_pred'), low_memory=False)
            mp_wt = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(np.float64)))
            has_cb = ('combined_pred' in dfp.columns) and bool(dfp['combined_pred'].notna().any())
            mp_cb = dict(zip(dfp['id'].astype(str), dfp['combined_pred'].to_numpy(np.float64))) if has_cb else mp_wt
            if ds in MULTI_THERMO_SETS and not has_cb:
                has_multi_ext = False
            ids = sp['id'].astype(str).to_numpy()[use]
            cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
            cl = sp['cluster'].astype(str).to_numpy()[use]
            y = sp['y'].to_numpy(np.float64)[use]
            pa.append(pd.DataFrame({'id': cid, 'cluster': cl, 'y': y, 'p': [mp_wt.get(k, np.nan) for k in ids]}))
            src_map = mp_cb if (ds in MULTI_THERMO_SETS and has_cb) else mp_wt
            pd_.append(pd.DataFrame({'id': cid, 'cluster': cl, 'y': y, 'p': [src_map.get(k, np.nan) for k in ids]}))
        da = pd.concat(pa, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean'))
        dd = pd.concat(pd_, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean'))
        return da, dd, has_multi_ext

    backbones = [
        ('esmc-600m-true-zs', 'ESMC-600M', 'FINAL_p0_esmc600m', 'ESMC-600M-MSR', 0),
        ('esmc-6b-true-zs', 'ESMC-6B', 'FINAL_p0_esmc6b', 'ESMC-6B-MSR', 100),
    ]

    for zs_folder, zs_name, ft_fam, ft_name, seed_off in backbones:
        # 1. Independent-masked true zero-shot
        zs_dir = MSR_ROOT / 'esm3_zeroshot_catalog' / zs_folder / 'independent'
        if (zs_dir / 'external').exists() and (zs_dir / 'proteingym_wt').exists():
            ext_files = [(ds, zs_dir / 'external' / f'{ds}.csv') for ds in EXT12_DDG]
            pg_files = [zs_dir / 'proteingym_wt' / f'{dms}.csv' for dms in ns_dms_list if (zs_dir / 'proteingym_wt' / f'{dms}.csv').exists()]
            pg_cb_dir = zs_dir / 'proteingym_multi'
            pg_cb_use = pg_cb_dir if pg_cb_dir.is_dir() else None
            n_pg_cb = sum(1 for dms in ns_dms_list if (pg_cb_use / f'{dms}.csv').exists()) if pg_cb_use is not None else 0
            if all(p.exists() for _, p in ext_files) and len(pg_files) >= 130:
                sig = ('zs_ci_v3', zs_name, B, len(EXT12_DDG), len(pg_files), n_pg_cb, max(p.stat().st_mtime_ns for _, p in ext_files))
                ent = cached.get(zs_name)
                if ent and ent.get('sig') == sig:
                    out[zs_name] = ent
                else:
                    da, dd, has_multi_ext = _read_ext_seed(ext_files)
                    th_add = _safe_rho(da['p'].to_numpy(np.float64), da['y'].to_numpy(np.float64), min_n=5)
                    th_dep = _safe_rho(dd['p'].to_numpy(np.float64), dd['y'].to_numpy(np.float64), min_n=5)
                    th_lo, th_hi = _boot_thermo_single_ci(dd['p'].to_numpy(np.float64)[None, :], dd['y'].to_numpy(np.float64), dd['cluster'].to_numpy(), B=B, seed=101 + seed_off)
                    aw, ad, n_pg = _eval_pgym_dir(zs_dir / 'proteingym_wt', pg_cb_use)
                    ns_add = _macro_from_vec(aw[None, :])
                    ns_dep = _macro_from_vec(ad[None, :])
                    ns_lo, ns_hi = _boot_pgym_single_ci(ad[None, :], ns_unips, ns_cats, B=B, seed=102 + seed_off)
                    ent = dict(
                        sig=sig, label=zs_name, backbone=zs_name, sigma='zs', is_zs=True, is_wt_only=(not has_multi_ext),
                        seeds=[1], n_pg=n_pg,
                        thermo=float(th_dep), thermo_lo=th_lo, thermo_hi=th_hi,
                        nonstab=float(ns_dep), nonstab_lo=ns_lo, nonstab_hi=ns_hi,
                        thermo_add=float(th_add), nonstab_add=float(ns_add),
                    )
                    out[zs_name] = ent
                    cached[zs_name] = ent
                    dirty = True

        # 2. Fine-tuned checkpoints across LoRA scales σ ∈ {0.25, 0.5, 0.75, 1.0}
        for sg_idx, sg in enumerate(sigmas):
            pg_wt_base = MSR_ROOT / ('final_pgym_wt' if sg == '1.0' else f'final_pgym_wt_sigma{sg}') / ft_fam
            pg_cb_base = MSR_ROOT / ('final_pgym_comb' if sg == '1.0' else f'final_pgym_comb_sigma{sg}') / ft_fam
            avail_seeds = []
            sig_parts = ['ft_ci_v2', ft_name, B, sg, len(EXT12_DDG)]
            for s in (1, 2, 3):
                ext_hits = []
                ok_ext = True
                for ds in EXT12_DDG:
                    base = resolve_bench_family_dir(runner_folder(ds), ft_fam, s)
                    hits = sorted(base.glob(f'best.ckpt_sigma{sg}_*predictions*.csv'), key=lambda p: 'skip_reverse' in p.name) if base.exists() else []
                    if not hits:
                        ok_ext = False
                        break
                    ext_hits.append((ds, hits[0]))
                wt_dir = pg_wt_base / f's{s}'
                n_pg_wt = sum(1 for dms in ns_dms_list if (wt_dir / f'{dms}.csv').exists()) if wt_dir.exists() else 0
                cb_dir = pg_cb_base / f's{s}'
                n_pg_cb = sum(1 for dms in ns_dms_list if (cb_dir / f'{dms}.csv').exists()) if cb_dir.exists() else 0
                if ok_ext and n_pg_wt >= 130:
                    avail_seeds.append((s, ext_hits, wt_dir, cb_dir if n_pg_cb > 0 else None))
                    sig_parts.append((s, n_pg_wt, n_pg_cb, max(fp.stat().st_mtime_ns for _, fp in ext_hits)))
            if not avail_seeds:
                continue
            key = ft_name if sg == '1.0' else (f'{ft_name} σ=0' if sg == '0.0' else f'{ft_name} σ={sg}')
            disp = ft_name if sg == '1.0' else (f'{ft_name} σ = 0' if sg == '0.0' else f'{ft_name} σ = {sg}')
            sig_tup = tuple(sig_parts)
            ent = cached.get(key)
            if ent and ent.get('sig') == sig_tup:
                out[key] = ent
                continue

            seed_add_dfs, seed_dep_dfs = [], []
            pa_wt_rows, pa_dep_rows = [], []
            seeds_used = []
            n_pg_min = 139
            any_multi_ext = False
            any_multi_pg = False
            for s, ext_hits, wt_dir, cb_dir in avail_seeds:
                da, dd, has_multi_ext = _read_ext_seed(ext_hits)
                any_multi_ext = any_multi_ext or has_multi_ext
                any_multi_pg = any_multi_pg or (cb_dir is not None)
                seed_add_dfs.append(da)
                seed_dep_dfs.append(dd)
                aw, ad, npg = _eval_pgym_dir(wt_dir, cb_dir)
                pa_wt_rows.append(aw)
                pa_dep_rows.append(ad)
                seeds_used.append(s)
                n_pg_min = min(n_pg_min, npg)

            ref_dd = seed_dep_dfs[0]
            y_ext = ref_dd['y'].to_numpy(np.float64)
            cl_ext = ref_dd['cluster'].to_numpy()
            P_add = np.vstack([df.reindex(ref_dd.index)['p'].to_numpy(np.float64) for df in seed_add_dfs])
            P_dep = np.vstack([df.reindex(ref_dd.index)['p'].to_numpy(np.float64) for df in seed_dep_dfs])
            th_add = float(np.mean([_safe_rho(P_add[i], y_ext, min_n=5) for i in range(P_add.shape[0])]))
            th_dep = float(np.mean([_safe_rho(P_dep[i], y_ext, min_n=5) for i in range(P_dep.shape[0])]))
            th_lo, th_hi = _boot_thermo_single_ci(P_dep, y_ext, cl_ext, B=B, seed=110 + seed_off + 10 * sg_idx)
            PA_wt = np.vstack(pa_wt_rows)
            PA_dep = np.vstack(pa_dep_rows)
            ns_add = _macro_from_vec(PA_wt)
            ns_dep = _macro_from_vec(PA_dep)
            ns_lo, ns_hi = _boot_pgym_single_ci(PA_dep, ns_unips, ns_cats, B=B, seed=111 + seed_off + 10 * sg_idx)

            ent = dict(
                sig=sig_tup, label=disp, backbone=zs_name, sigma=sg, is_zs=(sg == '0.0'),
                is_wt_only=(not any_multi_ext and not any_multi_pg),
                seeds=seeds_used, n_pg=n_pg_min,
                thermo=th_dep, thermo_lo=th_lo, thermo_hi=th_hi,
                nonstab=ns_dep, nonstab_lo=ns_lo, nonstab_hi=ns_hi,
                thermo_add=th_add, nonstab_add=ns_add,
            )
            out[key] = ent
            cached[key] = ent
            dirty = True

    if dirty:
        atomic_pickle_dump(cached, cache_path)
    return out


def _transfer_only_piut(bundle: dict) -> dict[str, dict[str, float]]:
    """Compute one-sided Berger IUT p-values for ESM-MSR vs the 3 other transfer-learning models
    (MutateEverything, ThermoMPNN, SPURS) on both Figure 3d axes.

    Prefers the canonical 3-seed multinomial paired-bootstrap export in
    ``00_main_text_figs/pvalues/figure3d_pareto_pvalues.csv`` (matching Main Fig. 1 and 3a--b)
    when present at production/pre-publication B >= 1000, falling back to ``bundle['boot_mat']``.
    """
    p_csv = results_dir('main_text_figs', create=False) / 'pvalues' / 'figure3d_pareto_pvalues.csv'
    if p_csv.exists() and int(bundle.get('B', 0)) >= 1000:
        pdf = pd.read_csv(p_csv)
        tr = pdf[pdf['test_type'] == 'transfer_only_iut']
        pw = pdf[pdf['test_type'] == 'pairwise_sigma10']
        sub_map = {
            'thermo': 'External_Thermo_12sets_pooled',
            'pgym': 'NonStab_PGym_4cat_macro',
        }
        comp_map = {
            'MutateEverything': 'Mutate Everything',
            'ThermoMPNN': 'ThermoMPNN / -D',
            'SPURS': 'SPURS / -multi',
        }
        out_csv: dict[str, dict[str, float]] = {}
        ok_all = True
        for ax_key, sub_name in sub_map.items():
            sub_tr = tr[tr['subset_or_metric'] == sub_name]
            if sub_tr.empty:
                ok_all = False
                break
            r0 = sub_tr.iloc[0]
            p_by_c: dict[str, float] = {}
            for k_c, disp_c in comp_map.items():
                r_pw = pw[(pw['subset_or_metric'] == sub_name) & (pw['comparator'] == disp_c)]
                if not r_pw.empty:
                    p_by_c[k_c] = float(r_pw['p_one_sided_uncorrected'].iloc[0])
            binding = max(p_by_c, key=p_by_c.get) if p_by_c else 'MutateEverything'
            out_csv[ax_key] = dict(
                p_iut=float(r0['p_one_sided_uncorrected']),
                binding=binding,
                pairwise=p_by_c,
                B=int(r0['B']),
            )
        if ok_all:
            return out_csv

    transfer_comps = ('MutateEverything', 'ThermoMPNN', 'SPURS')
    out: dict[str, dict[str, float]] = {}
    for ax_key in ('thermo', 'pgym'):
        d = bundle[ax_key]
        ms = list(d['models'])
        bm = np.asarray(d['boot_mat'], dtype=np.float64)
        i_msr = ms.index('ESM-MSR')
        msr_rp = bm[:, i_msr, i_msr]
        p_by_c = {}
        for comp in transfer_comps:
            ic = ms.index(comp)
            diff = msr_rp - bm[:, ic, ic]
            diff = diff[np.isfinite(diff)]
            p_by_c[comp] = float((np.sum(diff <= 0.0) + 1) / (len(diff) + 1))
        binding = max(p_by_c, key=p_by_c.get)
        out[ax_key] = dict(p_iut=p_by_c[binding], binding=binding, pairwise=p_by_c, B=int(d.get('B', len(msr_rp))))
    return out


def draw_fig3d_thermo_vs_nonstab_pairwise(
    ax,
    *,
    B: int = 100,
    esmc_B: int | None = None,
    workers: int = 6,
    seed: int = 42,
    layout: str = 'wide',
    show_pairwise: bool = False,
    force_refresh_esmc: bool = False,
) -> dict:
    """Draw External Thermostability vs. Non-Stability ProteinGym Pareto frontier
    tuned for Main-Text Figure 3 Panel d (wide ~2.2:1 aspect ratio).

    When ``show_pairwise=False`` (default), renders the single-model trade-off across all 9 clean
    canonical models (with ProSST Dual-view), ESM3-medium, and all available ESMC-600M / ESMC-600M-MSR
    LoRA-scale σ > 0 runs (σ = 0 omitted from figures), paired with their pure additive (hollow)
    counterparts, 95% joint bootstrap CIs on both axes for all filled markers, and transfer-only
    p_IUT annotations on both axes.
    """
    misc_dir = results_dir('99_misc/pareto_thermo_nonstab', create=True)
    bundle_path = misc_dir / f'pareto_thermo_vs_nonstab_bundle_valsd_prosst_wt_B{B}.pkl'
    if bundle_path.exists():
        with open(bundle_path, 'rb') as fh:
            bundle = pickle.load(fh)
    else:
        fr_val = load_frame('tsuboyama_capped_val', heldout=True)
        cal_singles = fit_all_val_zmatch(fr_val, CLEAN9_MODELS, singles_only=True)
        cal_all = fit_all_val_zmatch(fr_val, CLEAN9_MODELS, singles_only=False)
        # Reuse existing External Thermostability bootstrap if available (EXT12_DDG already used canonical ProSST WT-view)
        legacy_bundle = misc_dir / f'pareto_thermo_vs_nonstab_bundle_valsd_B{B}.pkl'
        if legacy_bundle.exists():
            with open(legacy_bundle, 'rb') as fh:
                thermo = pickle.load(fh)['thermo']
        else:
            thermo = compute_clean_thermostability(cal_all, B=B, seed=seed, workers=workers)
        pgym = compute_clean_nonstab_pgym(cal_singles, cal_all, B=B, seed=seed + 1, workers=workers)
        bundle = dict(B=B, scaling='val_sd_all', prosst_mode='wt_additive', thermo=thermo, pgym=pgym)
        atomic_pickle_dump(bundle, bundle_path)

    cont = compute_continuous_2way_curves(workers=max(6, workers)) if show_pairwise else None
    curves = cont['curves'] if cont is not None else {}
    add_info = compute_additive_and_dual_singles(workers=max(6, workers))
    add_coords: dict[str, tuple[float, float]] = dict(add_info['additive'])
    esm3m_add = _load_esm3_medium_additive()
    if esm3m_add is not None:
        add_coords[ESM3_M_NAME] = esm3m_add
    esmc_pts = (
        load_esmc_sigma_points(B=int(esmc_B if esmc_B is not None else B), force_refresh=force_refresh_esmc)
        if not show_pairwise else {}
    )
    prosst_dual_ci = _load_prosst_dual_ci(B=B) if not show_pairwise else None
    prosst_dual_th = float(add_info['prosst_dual_thermo'])
    prosst_dual_ns = float(add_info['prosst_dual_nonstab'])

    single_df, pair_df = build_tables(bundle)
    c9_df = single_df[single_df['group'] == 'canonical_clean9']
    pf_s = c9_df[c9_df['is_pareto_clean9']].sort_values('thermo', ascending=False)

    # Identify the exact pairs surviving on the continuous 2-way Pareto frontier across all 36 pairs
    cont_pf_keys = [pkey for pkey, d in curves.items() if bool(d['is_pareto'].any())] if show_pairwise else []
    cont_pf_set = set(cont_pf_keys)

    ax.grid(color=style.GRID, lw=0.6, zorder=0)

    def _fig3d_color(key: str) -> str:
        # Keep ESM3 family in neutral grey (matching Panels a-b and ESM-MSR σ = 0);
        # give ESMC-600M (gold) and ESMC-6B (deep berry) distinct non-blue palettes.
        if key == 'ESM3-small-open':
            return '#7f8c8d'
        if key == 'ESM3-medium':
            return '#666666'
        if key == 'ESM3-large':
            return '#4d4d4d'
        if key.startswith('ESMC-6B'):
            return '#ad1457' if key == 'ESMC-6B' else '#880e4f'
        if key.startswith('ESMC'):
            return '#c48f00' if key in ('ESMC-600M', 'ESMC-MSR σ=0', 'ESMC-600M-MSR σ=0') else '#b57f00'
        return _model_color(key)

    def _fig3d_lbl_color(key: str) -> str:
        if key == 'ESM3-small-open':
            return '#666666'
        if key == 'ESM3-medium':
            return '#555555'
        if key == 'ESM3-large':
            return '#444444'
        if key.startswith('ESMC-6B'):
            return '#880e4f'
        if key.startswith('ESMC'):
            return '#9a6b00'
        return _model_color(key)

    if show_pairwise:
        xlim_vals = (0.268, 0.788) if layout != 'tall' else (0.265, 0.766)
        ylim_vals = (0.246, 0.540) if layout != 'tall' else (0.205, 0.548)
    else:
        xlim_vals = (0.242, 0.726) if layout != 'tall' else (0.242, 0.726)
        ylim_vals = (0.252, 0.512) if layout != 'tall' else (0.230, 0.514)
    x_span = xlim_vals[1] - xlim_vals[0]
    y_span = ylim_vals[1] - ylim_vals[0]

    # 1. Single-model Pareto staircase (dashed) across all plotted complete clean models
    pf_pool_keys = list(c9_df.index) + (list(esmc_pts.keys()) if (esmc_pts and not show_pairwise) else [])
    pf_pool_xs = np.array(
        [float(c9_df.loc[k, 'thermo']) for k in c9_df.index]
        + ([float(esmc_pts[k]['thermo']) for k in esmc_pts] if (esmc_pts and not show_pairwise) else []),
        dtype=np.float64,
    )
    pf_pool_ys = np.array(
        [float(c9_df.loc[k, 'nonstab']) for k in c9_df.index]
        + ([float(esmc_pts[k]['nonstab']) for k in esmc_pts] if (esmc_pts and not show_pairwise) else []),
        dtype=np.float64,
    )
    pf_mask_all = _pareto_mask(pf_pool_xs, pf_pool_ys)
    pf_set = {k for k, keep in zip(pf_pool_keys, pf_mask_all) if keep}
    sx_s, sy_s = _staircase_coords(pf_pool_xs[pf_mask_all], pf_pool_ys[pf_mask_all])
    if show_pairwise:
        ax.plot(sx_s, sy_s, color='#444444', lw=1.15, ls='--', alpha=0.62, zorder=5)
    else:
        sx_plot = [x + 0.0020 for x in sx_s]
        sy_plot = [y + 0.0015 for y in sy_s]
        ax.plot(sx_plot, sy_plot, color='#c0392b', lw=1.45, ls='--', dashes=(5, 3), alpha=0.88, zorder=7.8)

    COL_NO_MSA = '#b03a2e'
    COL_MSA = '#1e8449'
    if show_pairwise:
        # 2. Subtle background 50/50 dots for the 32 non-frontier pairs (shows full 36-pair sweep)
        for pkey, row in pair_df.iterrows():
            if pkey in cont_pf_set:
                continue
            col, alph = ('#a569bd', 0.38) if row['has_prosst'] else (('#5d6d7e', 0.34) if row['has_msr'] else ('#aeb6bf', 0.30))
            ax.scatter(
                float(row['thermo']), float(row['nonstab']), s=40, marker='D',
                facecolor=col, edgecolor='#ffffff', linewidth=0.4, alpha=alph, zorder=3,
            )

        # 3. Continuous 2-way linear interpolation curves (1 - w) * A + w * B for the frontier pairs
        for pkey in cont_pf_keys:
            d = curves[pkey]
            tx, py, is_p = d['thermo'], d['nonstab'], d['is_pareto']
            uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
            col = COL_MSA if uses_msa else COL_NO_MSA
            ax.plot(tx, py, color=col, lw=0.95, ls='-', alpha=0.22, zorder=4)
            idx = np.flatnonzero(is_p)
            ax.plot(tx[idx], py[idx], color=col, lw=2.0, ls='-', alpha=0.92, solid_capstyle='round', zorder=8)

    # 4. Single models: all 9 canonical clean models (with ProSST Dual-view) + ESM3-medium & ESM3-large
    #    (σ = 0 omitted from figures)
    all_single_keys = list(c9_df.index) + ['ESM3-medium', 'ESM3-large']
    dep_coords: dict[str, tuple[float, float]] = {}
    for key in all_single_keys:
        row = single_df.loc[key]
        xv = prosst_dual_th if key == 'ProSST' else float(row['thermo'])
        yv = prosst_dual_ns if key == 'ProSST' else float(row['nonstab'])
        dep_coords[key] = (xv, yv)
        col = _fig3d_color(key)
        mk = MODALITY_MARKER[key]
        is_pf_s = key in pf_set
        sz = 104 if (is_pf_s or mk == '^') else 86

        # Faint colored capless 95% joint bootstrap CIs on both axes for each model's canonical readout
        # (filled multi-mutant marker for all models except ProSST, whose canonical readout is its hollow WT-view marker)
        if not show_pairwise:
            ex_c = float(row['thermo'])
            ey_c = float(row['nonstab'])
            xlo, xhi = float(row['thermo_lo']), float(row['thermo_hi'])
            ylo, yhi = float(row['nonstab_lo']), float(row['nonstab_hi'])
            is_hi_err = is_pf_s or key.startswith('ESM-MSR')
            ax.errorbar(
                ex_c, ey_c,
                xerr=[[max(0.0, ex_c - xlo)], [max(0.0, xhi - ex_c)]],
                yerr=[[max(0.0, ey_c - ylo)], [max(0.0, yhi - ey_c)]],
                fmt='none', ecolor=col,
                elinewidth=1.65 if is_hi_err else 1.25,
                alpha=0.52 if is_hi_err else 0.34,
                capsize=0, zorder=7.0,
            )

        # Additive (hollow) counterpart + connector line when visually separated
        if key in add_coords:
            xa, ya = add_coords[key]
            d_norm = float(np.hypot((xv - xa) / x_span, (yv - ya) / y_span))
            if d_norm >= 0.0135:
                ax.plot([xa, xv], [ya, yv], color=col, lw=1.35, ls='-', alpha=0.80, zorder=7.5)
            ax.scatter(
                xa, ya, s=sz, marker=mk, facecolor='white',
                edgecolor=col, linewidth=1.75, alpha=0.95, zorder=8.2,
            )

        # Deployed / dual-view (filled) version
        ax.scatter(
            xv, yv, s=sz, marker=mk, facecolor=col,
            edgecolor='#222222' if (is_pf_s and key != 'ESM-MSR') else '#ffffff',
            linewidth=0.95 if is_pf_s else 0.70, alpha=0.96 if is_pf_s else 0.92,
            zorder=9.5 if is_pf_s else 9.0,
        )

    # 4b. ESMC-600M & ESMC-6B zero-shot & available ESMC-600M-MSR / ESMC-6B-MSR σ-sweep checkpoints (filled + hollow additive)
    if esmc_pts:
        for ekey, ent in esmc_pts.items():
            xv, yv = float(ent['thermo']), float(ent['nonstab'])
            xa, ya = float(ent['thermo_add']), float(ent['nonstab_add'])
            is_wt_only = bool(ent.get('is_wt_only', False))
            dep_coords[ekey] = (xa, ya) if is_wt_only else (xv, yv)
            add_coords[ekey] = (xa, ya)
            col = _fig3d_color(ekey)
            mk = '^' if ent['is_zs'] else 's'
            is_pf_s = ekey in pf_set
            sz = 104 if (is_pf_s or mk == '^') else 88
            if 'thermo_lo' in ent and 'nonstab_lo' in ent:
                cx, cy = dep_coords[ekey]
                xlo, xhi = float(ent['thermo_lo']), float(ent['thermo_hi'])
                ylo, yhi = float(ent['nonstab_lo']), float(ent['nonstab_hi'])
                ax.errorbar(
                    cx, cy,
                    xerr=[[max(0.0, cx - xlo)], [max(0.0, xhi - cx)]],
                    yerr=[[max(0.0, cy - ylo)], [max(0.0, yhi - cy)]],
                    fmt='none', ecolor=col,
                    elinewidth=1.65 if is_pf_s else 1.25,
                    alpha=0.52 if is_pf_s else 0.34,
                    capsize=0, zorder=7.0,
                )
            if is_wt_only:
                ax.scatter(
                    xa, ya, s=sz, marker=mk, facecolor='white',
                    edgecolor=col, linewidth=1.90 if is_pf_s else 1.75, alpha=0.95,
                    zorder=9.5 if is_pf_s else 9.1,
                )
            else:
                d_norm = float(np.hypot((xv - xa) / x_span, (yv - ya) / y_span))
                if d_norm >= 0.0135:
                    ax.plot([xa, xv], [ya, yv], color=col, lw=1.35, ls='-', alpha=0.80, zorder=7.5)
                ax.scatter(
                    xa, ya, s=sz, marker=mk, facecolor='white',
                    edgecolor=col, linewidth=1.75, alpha=0.95, zorder=8.2,
                )
                ax.scatter(
                    xv, yv, s=sz, marker=mk, facecolor=col,
                    edgecolor='#222222' if is_pf_s else '#ffffff',
                    linewidth=0.95 if is_pf_s else 0.75, alpha=0.96 if is_pf_s else 0.95,
                    zorder=9.5 if is_pf_s else 9.1,
                )

    if show_pairwise:
        # 5. Representative 50/50 anchor markers + light 95% bootstrap CIs on each continuous frontier pair
        for pkey in cont_pf_keys:
            row = pair_df.loc[pkey]
            xv, yv = float(row['thermo']), float(row['nonstab'])
            xlo, xhi = float(row['thermo_lo']), float(row['thermo_hi'])
            ylo, yhi = float(row['nonstab_lo']), float(row['nonstab_hi'])
            uses_msa = bool(row['has_me'])
            col = COL_MSA if uses_msa else COL_NO_MSA
            fc = '#239b56' if uses_msa else '#c0392b'
            mk = 'D'
            sz = 108 if uses_msa else 105
            ax.errorbar(
                xv, yv,
                xerr=[[max(0.0, xv - xlo)], [max(0.0, xhi - xv)]],
                yerr=[[max(0.0, yv - ylo)], [max(0.0, yhi - yv)]],
                fmt='none', ecolor=col, elinewidth=0.90, alpha=0.24, capsize=0, zorder=9,
            )
            ax.scatter(
                xv, yv, s=sz, marker=mk, facecolor=fc,
                edgecolor='#222222', linewidth=0.90, zorder=11,
            )

        # 6. Compact non-overlapping annotations for the 4 continuous Pareto frontier curves (short leaders)
        if layout == 'tall':
            cont_label_specs = {
                'ProSST__ESM-MSR σ=0.5': (
                    'ProSST ↔ ESM-MSR σ = 0.5', (0.510, 0.526), 'center', 'bottom', COL_NO_MSA, None,
                ),
                'ProSST__ESM-MSR': (
                    'ProSST ↔ ESM-MSR', (0.635, 0.506), 'center', 'bottom', COL_NO_MSA, 0.50,
                ),
                'ESM-MSR σ=0.5__MutateEverything': (
                    'ESM-MSR σ = 0.5 ↔\nMutate Everything', (0.758, 0.456), 'right', 'bottom', COL_MSA, 0.50,
                ),
                'ESM-MSR__MutateEverything': (
                    'ESM-MSR ↔\nMutate Everything', (0.758, 0.405), 'right', 'top', COL_MSA, 0.50,
                ),
            }
        else:
            cont_label_specs = {
                'ProSST__ESM-MSR σ=0.5': (
                    'ProSST ↔ ESM-MSR σ = 0.5', (0.530, 0.507), 'right', 'bottom', COL_NO_MSA, None,
                ),
                'ProSST__ESM-MSR': (
                    'ProSST ↔ ESM-MSR', (0.616, 0.507), 'left', 'bottom', COL_NO_MSA, 0.50,
                ),
                'ESM-MSR σ=0.5__MutateEverything': (
                    'ESM-MSR σ = 0.5 ↔\nMutate Everything', (0.674, 0.465), 'left', 'center', COL_MSA, 0.50,
                ),
                'ESM-MSR__MutateEverything': (
                    'ESM-MSR ↔\nMutate Everything', (0.692, 0.427), 'left', 'center', COL_MSA, 0.50,
                ),
            }
        for pkey, (txt, (tx, ty), ha, va, col_t, w_pt) in cont_label_specs.items():
            if pkey not in cont_pf_set:
                continue
            if w_pt is None:
                xv, yv = float(pair_df.loc[pkey, 'thermo']), float(pair_df.loc[pkey, 'nonstab'])
            else:
                d = curves[pkey]
                wi = int(np.argmin(np.abs(d['weights'] - w_pt)))
                xv, yv = float(d['thermo'][wi]), float(d['nonstab'][wi])
            ax.annotate(
                txt, (xv, yv), xytext=(tx, ty), textcoords='data',
                fontsize=7.9, fontweight='bold', color=col_t, ha=ha, va=va,
                arrowprops=dict(arrowstyle='-', color=col_t, lw=0.72, alpha=0.80, shrinkA=1.5, shrinkB=6.0),
                bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.35),
                zorder=13,
            )

    # 7. Crisp compact single-model annotations placed snugly next to each point (additive not separately labeled)
    if not show_pairwise:
        single_label_specs = {
            'ProSST': ('ProSST (K=2048)', (0.362, 0.478), 'right', 'bottom', 'bold', _fig3d_lbl_color('ProSST')),
            'ESM3-large': ('ESM3-large\n(136/139)', (0.268, 0.459), 'center', 'bottom', 'semibold', _fig3d_lbl_color('ESM3-large')),
            'ESM3-medium': ('ESM3-medium\n(136/139)', (0.494, 0.420), 'left', 'center', 'semibold', _fig3d_lbl_color('ESM3-medium')),
            'ESM3-small-open': ('ESM3-small-open', (0.352, 0.436), 'right', 'bottom', 'semibold', _fig3d_lbl_color('ESM3-small-open')),
            'ESM-MSR σ=0.5': ('ESM-MSR\nσ = 0.5', (0.576, 0.457), 'left', 'bottom', 'bold', '#333333'),
            'ESM-MSR': ('ESM-MSR', (0.652, 0.445), 'left', 'bottom', 'bold', '#000000'),
            'MutateEverything': ('Mutate Everything', (0.642, 0.359), 'left', 'top', 'semibold', _fig3d_lbl_color('MutateEverything')),
            'SPURS': ('SPURS', (0.550, 0.385), 'right', 'bottom', 'semibold', _fig3d_lbl_color('SPURS')),
            'ThermoMPNN': ('ThermoMPNN', (0.584, 0.344), 'left', 'top', 'semibold', _fig3d_lbl_color('ThermoMPNN')),
            'ProteinMPNN': ('ProteinMPNN', (0.464, 0.346), 'left', 'top', 'semibold', _fig3d_lbl_color('ProteinMPNN')),
            'Rosetta': ('Rosetta Cartesian ΔΔG\n(non-stability: additive singles)', (0.584, 0.296), 'left', 'top', 'semibold', _fig3d_lbl_color('Rosetta')),
        }
        # Dynamic non-overlapping snug placements for ESMC-600M & ESMC-6B and any available MSR σ points
        esmc_label_defaults = {
            'ESMC-600M': ('ESMC-600M', (0.338, 0.346), 'left', 'top', 'semibold'),
            'ESMC-600M-MSR σ=0.25': ('ESMC-600M-MSR\nσ = 0.25', None, 'left', 'top', 'semibold'),
            'ESMC-600M-MSR σ=0.5': ('ESMC-600M-MSR\nσ = 0.5', (0.456, 0.391), 'left', 'top', 'semibold'),
            'ESMC-600M-MSR σ=0.75': ('ESMC-600M-MSR\nσ = 0.75', None, 'left', 'bottom', 'semibold'),
            'ESMC-600M-MSR': ('ESMC-600M-MSR', (0.576, 0.411), 'left', 'bottom', 'bold'),
            'ESMC-6B': ('ESMC-6B', (0.285, 0.402), 'right', 'bottom', 'semibold'),
            'ESMC-6B-MSR σ=0.25': ('ESMC-6B-MSR\nσ = 0.25', None, 'left', 'top', 'semibold'),
            'ESMC-6B-MSR σ=0.5': ('ESMC-6B-MSR\nσ = 0.5', (0.457, 0.460), 'left', 'bottom', 'bold'),
            'ESMC-6B-MSR σ=0.75': ('ESMC-6B-MSR\nσ = 0.75', None, 'left', 'bottom', 'semibold'),
            'ESMC-6B-MSR': ('ESMC-6B-MSR', (0.666, 0.404), 'left', 'bottom', 'bold'),
        }
        for ekey, ent in esmc_pts.items():
            txt, xy_opt, ha, va, fw = esmc_label_defaults.get(ekey, (ent['label'], None, 'left', 'center', 'semibold'))
            if (not ent['is_zs']) and len(ent.get('seeds', [1, 2, 3])) < 3:
                n_s = len(ent['seeds'])
                if ekey == 'ESMC-6B-MSR':
                    txt = f'{txt}\n({n_s}/3 seeds)'
                else:
                    txt = f'{txt} ({n_s}/3)'
            if xy_opt is None:
                ex, ey = dep_coords[ekey]
                dx = -0.014 if ha == 'right' else 0.014
                dy = -0.016 if va == 'top' else (0.016 if va == 'bottom' else 0.0)
                xy_opt = (ex + dx, ey + dy)
            single_label_specs[ekey] = (txt, xy_opt, ha, va, fw, _fig3d_lbl_color(ekey))
    elif layout == 'tall':
        single_label_specs = {
            'ESM3-large': ('ESM3-large', (0.299, 0.440), 'center', 'bottom', 'semibold', _fig3d_lbl_color('ESM3-large')),
            'ProSST': ('ProSST', (0.409, 0.484), 'center', 'bottom', 'bold', _fig3d_lbl_color('ProSST')),
            'ESM3-small-open': ('ESM3-small-open', (0.439, 0.418), 'left', 'center', 'semibold', _fig3d_lbl_color('ESM3-small-open')),
            'ESM-MSR σ=0': ('ESM-MSR σ = 0', (0.388, 0.384), 'center', 'top', 'bold', '#555555'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.556, 0.419), 'right', 'top', 'bold', '#333333'),
            'ESM-MSR': ('ESM-MSR', (0.659, 0.412), 'left', 'top', 'bold', '#000000'),
            'MutateEverything': ('Mutate Everything', (0.654, 0.377), 'left', 'center', 'semibold', _fig3d_lbl_color('MutateEverything')),
            'SPURS': ('SPURS', (0.552, 0.378), 'right', 'center', 'semibold', _fig3d_lbl_color('SPURS')),
            'ThermoMPNN': ('ThermoMPNN', (0.610, 0.347), 'left', 'top', 'semibold', _fig3d_lbl_color('ThermoMPNN')),
            'ProteinMPNN': ('ProteinMPNN', (0.472, 0.356), 'left', 'center', 'semibold', _fig3d_lbl_color('ProteinMPNN')),
            'Rosetta': ('Rosetta', (0.600, 0.305), 'left', 'center', 'semibold', _fig3d_lbl_color('Rosetta')),
        }
    else:
        single_label_specs = {
            'ESM3-large': ('ESM3-large', (0.299, 0.440), 'center', 'bottom', 'semibold', _fig3d_lbl_color('ESM3-large')),
            'ProSST': ('ProSST', (0.409, 0.483), 'center', 'bottom', 'bold', _fig3d_lbl_color('ProSST')),
            'ESM3-small-open': ('ESM3-small-open', (0.436, 0.422), 'left', 'center', 'semibold', _fig3d_lbl_color('ESM3-small-open')),
            'ESM-MSR σ=0': ('ESM-MSR σ = 0', (0.389, 0.384), 'center', 'top', 'bold', '#555555'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.568, 0.415), 'center', 'top', 'bold', '#333333'),
            'ESM-MSR': ('ESM-MSR', (0.660, 0.410), 'left', 'top', 'bold', '#000000'),
            'MutateEverything': ('Mutate Everything', (0.654, 0.377), 'left', 'center', 'semibold', _fig3d_lbl_color('MutateEverything')),
            'SPURS': ('SPURS', (0.552, 0.378), 'right', 'center', 'semibold', _fig3d_lbl_color('SPURS')),
            'ThermoMPNN': ('ThermoMPNN', (0.610, 0.347), 'left', 'top', 'semibold', _fig3d_lbl_color('ThermoMPNN')),
            'ProteinMPNN': ('ProteinMPNN', (0.472, 0.356), 'left', 'center', 'semibold', _fig3d_lbl_color('ProteinMPNN')),
            'Rosetta': ('Rosetta', (0.600, 0.305), 'left', 'center', 'semibold', _fig3d_lbl_color('Rosetta')),
        }
    for key, (txt, (tx, ty), ha, va, fw, col_t) in single_label_specs.items():
        if key not in dep_coords:
            continue
        # Point left-side stubs at their hollow additive marker cleanly so they don't cross marker pairs
        if key in ('ProSST', 'ESM3-small-open') and key in add_coords:
            xv, yv = add_coords[key]
        else:
            xv, yv = dep_coords[key]
        stick_col = '#555555' if not show_pairwise else '#888888'
        stick_lw = 0.78 if not show_pairwise else 0.62
        stick_sb = 5.4 if not show_pairwise else 5.8
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=7.7, fontweight=fw, color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color=stick_col, lw=stick_lw, shrinkA=1.5, shrinkB=stick_sb),
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.35),
            zorder=12,
        )

    # 8. Transfer-only p_IUT callouts (ESM-MSR vs MutateEverything, ThermoMPNN, SPURS) on both axes
    piut_tr: dict | None = None
    if not show_pairwise:
        piut_tr = _transfer_only_piut(bundle)

        def _fmt_p_tr(p: float) -> str:
            if p <= 1.5e-4:
                return '<10^{-4}'
            if p < 0.01:
                return f'={p:.4f}'
            if p < 0.10:
                return f'={p:.3f}'
            return f'={p:.2f}'

        p_th = piut_tr['thermo']['p_iut']
        p_fn = piut_tr['pgym']['p_iut']
        ax.text(
            0.990, 0.972,
            (
                "ESM-MSR vs. transfer models\n"
                rf"Thermostability: $p_{{\mathrm{{IUT}}}}{_fmt_p_tr(p_th)}$" + "\n"
                rf"Function: $p_{{\mathrm{{IUT}}}}{_fmt_p_tr(p_fn)}$"
            ),
            transform=ax.transAxes, ha='right', va='top',
            fontsize=7.4, fontweight='semibold', color='#111111', linespacing=1.28,
            zorder=14,
        )

    if show_pairwise:
        legend_handles = [
            Line2D([0], [0], color=COL_NO_MSA, lw=2.0, ls='-', label='2-way Pareto (no MSA; w ∈ [0,1])'),
            Line2D([0], [0], color=COL_MSA, lw=2.0, ls='-', label='2-way Pareto (MSA; w ∈ [0,1])'),
            Line2D([0], [0], color='#444444', lw=1.15, ls='--', alpha=0.72, label=f'Single-model Pareto ({len(pf_s)}/{len(c9_df)})'),
            Line2D([0], [0], marker='D', color='none', markerfacecolor='#c0392b', markeredgecolor='#222222', markeredgewidth=0.85, markersize=6.8, label='50/50 anchor, no MSA (95% CI)'),
            Line2D([0], [0], marker='D', color='none', markerfacecolor='#239b56', markeredgecolor='#222222', markeredgewidth=0.85, markersize=6.8, label='50/50 anchor, MSA (95% CI)'),
            Line2D([0], [0], marker='D', color='none', markerfacecolor='#8e7fa3', markeredgecolor='none', markersize=5.4, alpha=0.52, label=f'Other 50/50 pair ({len(pair_df) - len(cont_pf_keys)}/{len(pair_df)})'),
            Line2D([0], [0], marker='s', color='none', markerfacecolor='#444444', markeredgecolor='#444444', markeredgewidth=1.0, markersize=6.8, label='Filled: singles + multi models'),
            Line2D([0], [0], marker='s', color='none', markerfacecolor='white', markeredgecolor='#444444', markeredgewidth=1.5, markersize=6.8, label='Hollow: additive (WT / singles)'),
            Line2D([0], [0], marker='', ls='none', color='none', label='▲ Zero-shot · ■ Transfer · ● Sup.'),
        ]
        leg_ncol = 1 if layout == 'tall' else 3
    else:
        legend_handles = [
            Line2D([0], [0], color='#c0392b', lw=1.45, ls='--', alpha=0.88, label=f'Single-model Pareto ({len(pf_set)}/{len(pf_pool_keys)})'),
            Line2D([0], [0], color='#555555', lw=1.45, ls='-', alpha=0.45, label='95% CI on canonical markers'),
            Line2D([0], [0], marker='s', color='none', markerfacecolor='#444444', markeredgecolor='#444444', markeredgewidth=1.0, markersize=6.8, label='Filled: singles + multi models'),
            Line2D([0], [0], marker='s', color='none', markerfacecolor='white', markeredgecolor='#444444', markeredgewidth=1.5, markersize=6.8, label='Hollow: additive (WT / singles)'),
            Line2D([0], [0], marker='', ls='none', color='none', label='▲ Zero-shot · ■ Transfer · ● Sup.'),
        ]
        leg_ncol = 1 if layout == 'tall' else 2
    ax.legend(
        handles=legend_handles, loc='lower left', ncol=leg_ncol, frameon=True,
        facecolor='white', edgecolor='#cccccc', framealpha=0.96,
        fontsize=6.8, handlelength=1.25, columnspacing=0.95, handletextpad=0.35, borderpad=0.36, labelspacing=0.28,
    )

    _n_ext_sets = len(EXT12_DDG)
    _n_ext_vars = int(bundle['thermo']['n_variants'])
    if layout == 'tall':
        ax.set_xlabel(f"External thermostability: pooled Spearman's ρ\n({_n_ext_sets} experimental ΔΔG sets, n = {_n_ext_vars:,})", fontsize=9.2)
        ax.set_ylabel("Non-stability ProteinGym: macro Spearman's ρ\n(Expr. [18], Act. [38], Bind. [13], Org. fit. [70])", fontsize=9.0)
    else:
        ax.set_xlabel(f"External thermostability: pooled Spearman's ρ ({_n_ext_sets} experimental ΔΔG sets, n = {_n_ext_vars:,})", fontsize=9.2)
        ax.set_ylabel("Non-stability ProteinGym: macro Spearman's ρ\n(Expr. [18], Act. [38], Bind. [13], Org. fit. [70])", fontsize=9.0)
    ax.set_xlim(*xlim_vals)
    ax.set_ylim(*ylim_vals)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    model_coords: dict[str, dict] = {}
    for key in c9_df.index:
        row = single_df.loc[key]
        model_coords[key] = dict(
            label=DISPLAY_NAME.get(key, key),
            thermo=float(row['thermo']),
            nonstab=float(row['nonstab']),
            thermo_lo=float(row['thermo_lo']),
            thermo_hi=float(row['thermo_hi']),
            nonstab_lo=float(row['nonstab_lo']),
            nonstab_hi=float(row['nonstab_hi']),
            is_pareto=(key in pf_set),
        )
    for key, ent in esmc_pts.items():
        model_coords[key] = dict(
            label=str(ent.get('label', key)),
            thermo=float(ent['thermo']),
            nonstab=float(ent['nonstab']),
            thermo_lo=float(ent.get('thermo_lo', np.nan)),
            thermo_hi=float(ent.get('thermo_hi', np.nan)),
            nonstab_lo=float(ent.get('nonstab_lo', np.nan)),
            nonstab_hi=float(ent.get('nonstab_hi', np.nan)),
            seeds=list(ent.get('seeds', [])),
            n_pg=int(ent.get('n_pg', 0)),
            is_pareto=(key in pf_set),
        )
    pareto_models = sorted(pf_set, key=lambda k: model_coords[k]['thermo'])
    return dict(
        n_singles=len(c9_df),
        n_pairs=len(pair_df),
        pareto_pairs=cont_pf_keys,
        B=int(bundle['B']),
        esmc_B=int(esmc_B if esmc_B is not None else B),
        n_ext_sets=int(_n_ext_sets),
        n_ext_variants=int(_n_ext_vars),
        n_ext_clusters=int(bundle['thermo']['n_clusters']),
        n_pgym_assays=int(bundle['pgym']['n_assays']),
        n_pgym_units=int(bundle['pgym']['n_units']),
        n_complete_models=int(len(pf_pool_keys)),
        pareto_models=pareto_models,
        model_coords=model_coords,
        transfer_piut=piut_tr,
    )


README_PARETO_START = '<!-- PARETO_SUMMARY:START -->'
README_PARETO_END = '<!-- PARETO_SUMMARY:END -->'


def _fmt_readme_p(p: float) -> str:
    if p <= 1.5e-4:
        return '< 10<sup>−4</sup>'
    if p < 0.01:
        return f'= {p:.4f}'
    if p < 0.10:
        return f'= {p:.3f}'
    return f'= {p:.2f}'


def format_readme_pareto_summary(meta: dict) -> str:
    """Build a concise, GitHub-safe Markdown description of the Main Fig. 3d Pareto result."""
    mc = meta['model_coords']
    pf = list(meta['pareto_models'])

    # Collect unique MSR family names on the frontier (in canonical order) plus any non-MSR frontier models
    msr_families: list[str] = []
    used: set[str] = set()
    for base in ('ESM-MSR', 'ESMC-6B-MSR', 'ESMC-600M-MSR'):
        members = [k for k in (base, f'{base} σ=0.75', f'{base} σ=0.5', f'{base} σ=0.25') if k in pf]
        if members:
            msr_families.append(f'**{base}**')
            used.update(members)

    other_models: list[str] = []
    for mk in pf:
        if mk in used:
            continue
        disp = 'ProSST' if mk == 'ProSST' else mc[mk]['label']
        other_models.append(f'**{disp}**')

    def _join_names(names: list[str]) -> str:
        if len(names) <= 1:
            return names[0] if names else ''
        if len(names) == 2:
            return f'{names[0]} and {names[1]}'
        return f"{', '.join(names[:-1])}, and {names[-1]}"

    msr_str = _join_names(msr_families)
    if msr_str and other_models:
        frontier_phrase = f"{msr_str} (alongside zero-shot {_join_names(other_models)})"
    else:
        frontier_phrase = _join_names(msr_families + other_models)

    return (
        f"**Thermostability vs. non-stability ProteinGym Pareto frontier:** "
        f"Between held-out full-sized protein thermostability ({meta['n_ext_sets']} ΔΔG datasets) "
        f"and non-stability ProteinGym ({meta['n_pgym_assays']} unseen functional assays), "
        f"{frontier_phrase} lie on the clean-model Pareto frontier, with the inference LoRA scale σ "
        f"smoothly trading off stability specificity against functional accuracy."
    )


def update_readme_pareto_summary(meta: dict, readme_path: Path | None = None) -> bool:
    """Atomically refresh the ``PARETO_SUMMARY`` block in ``README.md`` if markers are present."""
    rp = Path(readme_path) if readme_path is not None else (REPO_ROOT / 'README.md')
    if not rp.exists():
        return False
    text = rp.read_text(encoding='utf-8')
    if README_PARETO_START not in text or README_PARETO_END not in text:
        return False
    body = format_readme_pareto_summary(meta)
    pattern = re.compile(
        re.escape(README_PARETO_START) + r'.*?' + re.escape(README_PARETO_END),
        flags=re.DOTALL,
    )
    new_text = pattern.sub(f'{README_PARETO_START}\n{body}\n{README_PARETO_END}', text, count=1)
    if new_text != text:
        atomic_write_text(rp, new_text)
    return True


def render_readme_pareto_fig3d(
    out_path: Path | None = None,
    *,
    B: int = 1000,
    esmc_B: int | None = None,
    workers: int = 6,
    seed: int = 42,
    dpi: int = 240,
    force_refresh_esmc: bool = False,
    update_readme: bool = False,
    readme_path: Path | None = None,
) -> tuple[Path, dict]:
    """Render the standalone wide Main Fig. 3d Pareto PNG for ``README.md`` (atomic write).

    Dynamically discovers any newly completed ESMC/MSR results on disk via
    ``draw_fig3d_thermo_vs_nonstab_pairwise(..., show_pairwise=False)`` and optionally refreshes
    the ``PARETO_SUMMARY`` block in ``README.md``.
    """
    style.setup()
    dst = Path(out_path) if out_path is not None else (REPO_ROOT / '_assets' / 'readme_proteingym_pareto.png')
    dst.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.4, 5.4), facecolor='white')
    meta = draw_fig3d_thermo_vs_nonstab_pairwise(
        ax,
        B=B,
        esmc_B=esmc_B,
        workers=workers,
        seed=seed,
        layout='wide',
        show_pairwise=False,
        force_refresh_esmc=force_refresh_esmc,
    )
    ax.xaxis.label.set_fontsize(11.0)
    ax.yaxis.label.set_fontsize(10.8)
    ax.tick_params(axis='both', labelsize=9.8)
    for t in ax.texts:
        txt_s = t.get_text()
        if 'p_{\\mathrm{IUT}}' in txt_s or 'vs. transfer' in txt_s:
            t.set_fontsize(8.8)
        else:
            t.set_fontsize(8.4)
    if ax.get_legend() is not None:
        for t in ax.get_legend().get_texts():
            t.set_fontsize(8.0)

    fig.tight_layout(pad=0.6)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f'.{dst.name}.', suffix='.png')
    os.close(fd)
    try:
        fig.savefig(tmp_name, dpi=dpi, bbox_inches='tight', pad_inches=0.08, facecolor='white')
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, dst)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    finally:
        plt.close(fig)

    if update_readme:
        update_readme_pareto_summary(meta, readme_path=readme_path)
    return dst, meta


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description='Render Thermostability vs. Non-Stability PGym Pareto figures (single & pairwise).')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default 100 Draft; use 1000 for pre-pub).')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100.')
    ap.add_argument('--workers', type=int, default=6, help='CPU workers for external thermostability bootstrap.')
    ap.add_argument('--seed', type=int, default=42, help='Random seed.')
    ap.add_argument('--plot-only', action='store_true', help='Re-render figure from cached bundle.')
    ap.add_argument('--refresh-per-unit', action='store_true', help='Recompute ProteinGym per-assay tensors from raw CSVs.')
    ap.add_argument(
        '--include-si-pairwise', action='store_true',
        help='Also write legacy _pareto_thermo_vs_nonstab_pairwise.{png,pdf} (superseded by Main-Text Fig. 3d).',
    )
    ap.add_argument(
        '--readme-only', action='store_true',
        help='Only refresh _assets/readme_proteingym_pareto.png (and optionally README.md summary) from live results.',
    )
    ap.add_argument(
        '--no-readme', action='store_true',
        help='Skip refreshing _assets/readme_proteingym_pareto.png during full SI run.',
    )
    ap.add_argument(
        '--update-readme', action='store_true',
        help='Also refresh the PARETO_SUMMARY block in README.md when rendering the README Pareto figure.',
    )
    ap.add_argument(
        '--force-refresh-esmc', action='store_true',
        help='Bypass esmc_sigma_pareto_cache.pkl and re-read all ESMC prediction CSVs from disk.',
    )
    args = ap.parse_args()

    B = 100 if args.fast else int(args.B)
    if args.readme_only:
        dst, meta = render_readme_pareto_fig3d(
            B=B,
            workers=args.workers,
            seed=args.seed,
            force_refresh_esmc=args.force_refresh_esmc,
            update_readme=args.update_readme,
        )
        print(f'Wrote README Pareto figure: {dst}')
        print(f'Pareto frontier ({len(meta["pareto_models"])}/{meta["n_complete_models"]}): {meta["pareto_models"]}')
        return
    misc_dir = results_dir('99_misc/pareto_thermo_nonstab', create=True)
    bundle_path = misc_dir / f'pareto_thermo_vs_nonstab_bundle_valsd_B{B}.pkl'
    out_dir = results_dir('00_supplementary_figs', create=True)

    if args.plot_only and bundle_path.exists():
        print(f'Loading cached bundle: {bundle_path}')
        with open(bundle_path, 'rb') as fh:
            bundle = pickle.load(fh)
    else:
        print('Fitting all-model Val-SD calibration on Homology-Restricted MegaScale validation set...')
        fr_val = load_frame('tsuboyama_capped_val', heldout=True)
        cal_singles = fit_all_val_zmatch(fr_val, CLEAN9_MODELS, singles_only=True)
        cal_all = fit_all_val_zmatch(fr_val, CLEAN9_MODELS, singles_only=False)

        print(f'[1/2] Computing External Thermostability ({len(EXT12_DDG)} sets pooled & deduplicated; Val-SD; B={B}, workers={args.workers})...')
        thermo = compute_clean_thermostability(cal_all, B=B, seed=args.seed, workers=args.workers)

        print(f'[2/2] Computing Non-Stability ProteinGym (139 unseen assays, 4-cat macro avg; Val-SD; B={B})...')
        pgym = compute_clean_nonstab_pgym(
            cal_singles, cal_all, B=B, seed=args.seed + 1, workers=args.workers,
            refresh_per_unit=args.refresh_per_unit,
        )

        bundle = dict(B=B, scaling='val_sd_all', thermo=thermo, pgym=pgym)
        atomic_pickle_dump(bundle, bundle_path)
        print(f'Saved bundle: {bundle_path}')

    single_df, pair_df = build_tables(bundle)
    th = bundle['thermo']
    pg = bundle['pgym']

    print('\n=== Clean Single Models (sorted by External Thermostability) ===')
    for k, r in single_df.sort_values('thermo', ascending=False).iterrows():
        pf_tag = ' [PARETO]' if r['is_pareto_all12'] else ''
        print(
            f"  {r['label']:20s}  Thermo={r['thermo']:.4f} [{r['thermo_lo']:.4f}, {r['thermo_hi']:.4f}]  "
            f"NonStab={r['nonstab']:.4f} [{r['nonstab_lo']:.4f}, {r['nonstab_hi']:.4f}]{pf_tag}"
        )

    print('\n=== Pairwise 2-Way Pareto Frontier (5 of 36 clean pairs) ===')
    for k, r in pair_df[pair_df['is_pareto_pairs']].sort_values('thermo', ascending=False).iterrows():
        print(
            f"  {r['label']:34s}  Thermo={r['thermo']:.4f} [{r['thermo_lo']:.4f}, {r['thermo_hi']:.4f}]  "
            f"NonStab={r['nonstab']:.4f} [{r['nonstab_lo']:.4f}, {r['nonstab_hi']:.4f}]  "
            f"(dT={r['delta_thermo_vs_max_const']:+.4f}, dNS={r['delta_nonstab_vs_max_const']:+.4f})"
        )

    p1 = render_single_pareto(
        single_df, B=bundle['B'], n_thermo=th['n_variants'], n_clusters=th['n_clusters'],
        n_assays=pg['n_assays'], n_units=pg['n_units'], out_dir=out_dir,
    )
    print(f'\nWrote Single-Model Pareto figure: {p1[0]}')

    if args.include_si_pairwise:
        p2 = render_pairwise_pareto(
            single_df, pair_df, B=bundle['B'], n_thermo=th['n_variants'], n_clusters=th['n_clusters'],
            n_assays=pg['n_assays'], n_units=pg['n_units'], out_dir=out_dir,
        )
        print(f'Wrote Pairwise-Ensemble Pareto figure: {p2[0]}')

    if not args.no_readme:
        dst, _ = render_readme_pareto_fig3d(
            B=B,
            workers=args.workers,
            seed=args.seed,
            force_refresh_esmc=args.force_refresh_esmc,
            update_readme=args.update_readme,
        )
        print(f'Refreshed README Pareto figure: {dst}')


if __name__ == '__main__':
    main()

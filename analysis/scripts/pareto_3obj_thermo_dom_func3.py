#!/usr/bin/env python3
"""Three-Objective Pareto Frontier (2D Slices): External Thermostability x Held-out Domainome x ProteinGym Functional-3.

Evaluates all 8 clean canonical models with full 3-benchmark coverage (strictly excluding all
thermostability-leaked models: GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut, and Rosetta which
is not evaluated on Domainome) and all C(8, 2) = 28 clean 2-way linear ensembles (1 - w) * A + w * B:

  1. External Thermostability: pooled & deduplicated Spearman's ρ across the 8 main-text datasets
     (Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL; n = 9,410 unique mutations, 403 clusters).
  2. Held-out Domainome: mean per-domain Spearman's ρ across 436 unseen domains (n = 451,569
     uncensored singles; cellular protein abundance).
  3. ProteinGym Functional-3: 3-category macro-average Spearman's ρ across 121 unseen functional
     assays (107 unique (UniProt_ID, Selection Type) units: Activity [38], Binding [13], Organismal
     fitness [70]; Stability and Expression excluded).

Outputs a clean 3-panel (1 x 3) supplementary figure (`_pareto_3obj_thermo_dom_func3.{png,pdf}`):
  a. External Thermostability vs. ProteinGym Functional-3
  b. External Thermostability vs. Held-out Domainome
  c. Held-out Domainome vs. ProteinGym Functional-3

Usage:
    # Draft (B = 100, fast; ~2 seconds using cached per-unit tensors):
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_3obj_thermo_dom_func3.py --fast

    # Pre-publication (B = 1,000):
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_3obj_thermo_dom_func3.py --B 1000

    # Re-render from cached bundle:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/pareto_3obj_thermo_dom_func3.py --plot-only
"""
from __future__ import annotations

import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import MSR_ROOT, P0, PGYM_REF_CSV, PUBLIC, RETRAINED, atomic_pickle_dump, atomic_to_csv, atomic_write_text, resolve_bench_family_dir, results_dir, runner_folder
from msr_analysis.proteingym import pgym_reference

from _si_esm3_loaders import ESM3_L_NAME, ESM3_M_NAME, load_model_on_frame
from pairwise_ensemble_heatmap import (
    EXT12_DDG,
    MIN_N,
    MULTI_THERMO_SETS,
    _DOM_STATE,
    _dom_pair_worker,
    _extract_model_seeds,
    _safe_rho,
    canonical_thermo_id,
)
from pareto_thermo_vs_nonstab_pgym import (
    CLEAN9_MODELS,
    DISPLAY_NAME,
    ESM3_INDIGO,
    MODALITY_MARKER,
    _eval_pair_weights,
    _fast_spearman_ry,
    _load_pgym_valsd_preds,
    _pareto_mask,
    _prep_y_ranks,
    _staircase_coords,
    compute_additive_and_dual_singles,
    compute_clean_thermostability,
    fit_all_val_zmatch,
)
from _pareto_view_companions import (
    draw_wt_combined_pair,
    load_wt_vs_combined_companions,
    wt_combined_legend_handles,
)

# 8 clean models with full coverage across External Thermostability, Held-out Domainome, and ProteinGym
CLEAN8_MODELS = [
    'ProSST',
    'ProteinMPNN',
    'ESM3-small-open',
    'ESM-MSR σ=0.5',
    'ESM-MSR',
    'MutateEverything',
    'ThermoMPNN',
    'SPURS',
]
FUNC3_CATS = ('Activity', 'Binding', 'OrganismalFitness')


def _model_color(key: str) -> str:
    # Match main Figure 3d color scheme (ESM3: neutral grey, ESMC-600M: gold, ESMC-6B: deep berry)
    if key == 'ESM3-small-open':
        return '#7f8c8d'
    if key == 'ESM3-medium':
        return '#666666'
    if key == 'ESM3-large':
        return '#4d4d4d'
    if key == 'ESMC-6B':
        return '#ad1457'
    if key.startswith('ESMC-6B-MSR'):
        return '#ad1457' if key == 'ESMC-6B-MSR σ=0' else '#880e4f'
    if key.startswith('ESMC'):
        return '#c48f00' if key in ('ESMC-600M', 'ESMC-MSR σ=0', 'ESMC-600M-MSR σ=0') else '#b57f00'
    return M.BY_NAME[key].color


def _label_color(key: str) -> str:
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


def _pareto_nd_mask(pts: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points maximizing all columns of `pts` (N, D)."""
    n = len(pts)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(pts[j] >= pts[i]) and np.any(pts[j] > pts[i]):
                keep[i] = False
                break
    return keep


def _find_cache(rel_candidates: list[Path]) -> Path | None:
    for p in rel_candidates:
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------------------------------
# Fast loaders & joint bootstraps for all 3 objectives
# --------------------------------------------------------------------------------------------------
def compute_thermo_clean8(B: int, seed: int, workers: int) -> dict:
    """Load cached Val-SD thermostability bundle (full 12 experimental ΔΔG sets, n=10,123) if matching B."""
    cand = _find_cache([
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / f'pareto_thermo_vs_nonstab_bundle_valsd_prosst_wt_B{B}.pkl',
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / f'pareto_thermo_vs_nonstab_bundle_valsd_B{B}.pkl',
    ])
    if cand is not None:
        with open(cand, 'rb') as fh:
            b = pickle.load(fh)
        th = b['thermo']
        if all(m in th['models'] for m in CLEAN8_MODELS) and int(th['B']) == int(B) and int(th['n_variants']) >= 10000:
            idx = [th['models'].index(m) for m in CLEAN8_MODELS]
            print(f'  Loaded cached Val-SD External Thermostability (12 sets, n={th["n_variants"]}, B={B}) from {cand}')
            return dict(
                models=list(CLEAN8_MODELS),
                pt=th['pt'][np.ix_(idx, idx)],
                lo=th['lo'][np.ix_(idx, idx)],
                hi=th['hi'][np.ix_(idx, idx)],
                boot_mat=th['boot_mat'][:, idx, :][:, :, idx],
                n_variants=int(th['n_variants']),
                n_clusters=int(th['n_clusters']),
                B=int(B),
            )

    fr_val = load_frame('tsuboyama_capped_val', heldout=True)
    cal_all = fit_all_val_zmatch(fr_val, CLEAN9_MODELS, singles_only=False)
    th = compute_clean_thermostability(cal_all, B=B, seed=seed, workers=workers)
    idx = [th['models'].index(m) for m in CLEAN8_MODELS]
    return dict(
        models=list(CLEAN8_MODELS),
        pt=th['pt'][np.ix_(idx, idx)],
        lo=th['lo'][np.ix_(idx, idx)],
        hi=th['hi'][np.ix_(idx, idx)],
        boot_mat=th['boot_mat'][:, idx, :][:, :, idx],
        n_variants=int(th['n_variants']),
        n_clusters=int(th['n_clusters']),
        B=int(B),
    )


def compute_domainome_clean8(B: int, seed: int, workers: int) -> dict:
    """Compute Held-out Domainome (436 domains; Val-SD all models) + [domain x seed] bootstrap CIs."""
    n = len(CLEAN8_MODELS)
    cache_pkl = results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'per_unit_domainome_valsd.pkl'
    per_unit = None
    n_seeds = None
    nd = None

    if cache_pkl.exists():
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('scaling') == 'val_sd_all' and c.get('models') == list(CLEAN8_MODELS):
            per_unit = c['per_unit']
            n_seeds = c['n_seeds']
            nd = int(c['nd'])
            print(f'  Loaded cached Val-SD Domainome per-domain tensors ({nd} domains) from {cache_pkl}')

    if per_unit is None:
        print(f'  Computing Val-SD Domainome per-domain tensors (436 domains, workers={workers})...')
        fr_val = load_frame('tsuboyama_capped_val', heldout=True)
        cal_s = fit_all_val_zmatch(fr_val, CLEAN8_MODELS, singles_only=True)
        fr_dom = load_frame('domainome', heldout=True)
        sp = fr_dom.spine
        use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
        y_u = sp['y'].to_numpy(dtype=np.float64)[use]
        grps_u = sp['group'].astype(str).to_numpy()[use]
        df_idx = pd.DataFrame({'g': grps_u, 'i': np.arange(len(grps_u))})
        grp_slices = [sub['i'].to_numpy() for _, sub in df_idx.groupby('g', sort=False) if len(sub) >= MIN_N]
        nd = len(grp_slices)

        preds_u = []
        n_seeds = []
        for m in CLEAN8_MODELS:
            arr = _extract_model_seeds(fr_dom, m, singles_only=True, tobit_msr=False)[:, use]
            a, b = cal_s[m]
            preds_u.append(a * arr + b)
            n_seeds.append(int(arr.shape[0]))

        _DOM_STATE['preds_u'] = preds_u
        _DOM_STATE['y_u'] = y_u
        _DOM_STATE['grp_slices'] = grp_slices
        pairs = [(i, j) for i in range(n) for j in range(i, n)]
        per_unit = {}
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for i, j, out in ex.map(_dom_pair_worker, pairs):
                    per_unit[(i, j)] = out
        else:
            for pair in pairs:
                i, j, out = _dom_pair_worker(pair)
                per_unit[(i, j)] = out

        atomic_pickle_dump({
            'scaling': 'val_sd_all',
            'models': list(CLEAN8_MODELS),
            'n_seeds': n_seeds,
            'nd': nd,
            'per_unit': per_unit,
        }, cache_pkl)
        print(f'  Saved Val-SD Domainome per-domain cache: {cache_pkl}')

    pt = np.full((n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        val = float(np.nanmean(np.nanmean(arr, axis=0)))
        pt[i, j] = pt[j, i] = val

    rng = np.random.default_rng(seed)
    dom_w = rng.multinomial(nd, np.full(nd, 1.0 / nd), size=B).astype(np.float64)  # (B, nd)
    seed_w = {
        m_i: (
            rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)
            if ns > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for m_i, ns in enumerate(n_seeds)
    }

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        if i == j:
            valid = np.isfinite(arr).astype(np.float64)
            a0 = np.where(np.isfinite(arr), arr, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                um = (dom_w @ a0) / (dom_w @ valid)  # (B, ns_i)
            fin = np.isfinite(um)
            w_eff = np.where(fin, seed_w[i], 0.0)
            draws = np.sum(np.where(fin, um, 0.0) * w_eff, axis=1) / np.sum(w_eff, axis=1)
        else:
            ns_i, ns_j = arr.shape[1], arr.shape[2]
            flat = arr.reshape(nd, ns_i * ns_j)
            valid = np.isfinite(flat).astype(np.float64)
            f0 = np.where(np.isfinite(flat), flat, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                um = ((dom_w @ f0) / (dom_w @ valid)).reshape(B, ns_i, ns_j)
            sw_ij = seed_w[i][:, :, None] * seed_w[j][:, None, :]
            fin = np.isfinite(um)
            w_eff = np.where(fin, sw_ij, 0.0)
            draws = np.sum(np.where(fin, um, 0.0) * w_eff, axis=(1, 2)) / np.sum(w_eff, axis=(1, 2))
        boot_mat[:, i, j] = boot_mat[:, j, i] = draws

    lo = np.full((n, n), np.nan, dtype=np.float64)
    hi = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        lo[i, i], hi[i, i] = ci(boot_mat[:, i, i])
        for j in range(i + 1, n):
            l_ij, h_ij = ci(boot_mat[:, i, j])
            lo[i, j] = lo[j, i] = l_ij
            hi[i, j] = hi[j, i] = h_ij

    return dict(
        models=list(CLEAN8_MODELS),
        pt=pt, lo=lo, hi=hi, boot_mat=boot_mat,
        n_domains=nd, n_variants=451569, B=int(B),
    )


def compute_func3_clean8(B: int, seed: int) -> dict:
    """Compute ProteinGym Functional-3 (Activity, Binding, OrganismalFitness; 121 assays) + bootstrap."""
    n = len(CLEAN8_MODELS)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref176.index)
    cats = ref176['category'].astype(str)
    unips = ref176['uniprot'].astype(str)

    cand = _find_cache([
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / 'per_unit_proteingym_valsd_prosst_wt.pkl',
        results_dir('99_misc/pareto_thermo_nonstab', create=False) / 'per_unit_proteingym_valsd.pkl',
    ])
    if cand is None:
        raise FileNotFoundError('Could not locate per_unit_proteingym_valsd[_prosst_wt].pkl cache (run pareto_thermo_vs_nonstab_pgym.py first).')

    with open(cand, 'rb') as fh:
        c = pickle.load(fh)
    assert c.get('dms_ids') == dms_ids
    src_m = c['models']
    src_idx = [src_m.index(m) for m in CLEAN8_MODELS]
    n_seeds = [int(c['n_seeds'][k]) for k in src_idx]
    per_assay = {}
    for i in range(n):
        si = src_idx[i]
        per_assay[(i, i)] = c['per_assay'][(si, si)]
        for j in range(i + 1, n):
            sj = src_idx[j]
            if si < sj:
                per_assay[(i, j)] = c['per_assay'][(si, sj)]
            else:
                per_assay[(i, j)] = np.swapaxes(c['per_assay'][(sj, si)], 1, 2)
    print(f'  Loaded cached ProteinGym per-assay tensors from {cand}')

    cat_units: dict[str, list[np.ndarray]] = {}
    total_assays = 0
    total_units = 0
    for c_nm in FUNC3_CATS:
        mask_c = np.flatnonzero((cats == c_nm).to_numpy())
        total_assays += int(len(mask_c))
        u_df = pd.DataFrame({'u': unips.iloc[mask_c].to_numpy(), 'idx': mask_c})
        u_lists = [sub['idx'].to_numpy() for _, sub in u_df.groupby('u', sort=False)]
        cat_units[c_nm] = u_lists
        total_units += len(u_lists)

    cat_arr: dict[str, dict[tuple[int, int], np.ndarray]] = {c_nm: {} for c_nm in FUNC3_CATS}
    for (i, j), arr in per_assay.items():
        for c_nm, u_lists in cat_units.items():
            cat_arr[c_nm][(i, j)] = np.stack([np.nanmean(arr[idxs], axis=0) for idxs in u_lists], axis=0)

    pt = np.full((n, n), np.nan, dtype=np.float64)
    for (i, j) in per_assay:
        val = float(np.mean([float(np.nanmean(np.nanmean(cat_arr[c_nm][(i, j)], axis=0))) for c_nm in FUNC3_CATS]))
        pt[i, j] = pt[j, i] = val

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
        for m_i, ns in enumerate(n_seeds)
    }

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j) in per_assay:
        cat_draws = []
        for c_nm in FUNC3_CATS:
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

    lo = np.full((n, n), np.nan, dtype=np.float64)
    hi = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        lo[i, i], hi[i, i] = ci(boot_mat[:, i, i])
        for j in range(i + 1, n):
            l_ij, h_ij = ci(boot_mat[:, i, j])
            lo[i, j] = lo[j, i] = l_ij
            hi[i, j] = hi[j, i] = h_ij

    return dict(
        models=list(CLEAN8_MODELS),
        pt=pt, lo=lo, hi=hi, boot_mat=boot_mat,
        n_assays=total_assays, n_units=total_units, B=int(B),
    )


# --------------------------------------------------------------------------------------------------
# Continuous 2-Way Linear Interpolation Curves Across All 28 Clean Pairs on All 3 Objectives
# --------------------------------------------------------------------------------------------------
_CONT3_STATE: dict = {}


def _cont3_cache_path() -> Path:
    return results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'continuous_3obj_2way_curves_valsd.pkl'


def _cont3_dom_pair_worker(pair_ij: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray]:
    i, j = pair_ij
    ws = _CONT3_STATE['pair_weights'][(i, j)]
    preds_u = _CONT3_STATE['dom_preds']
    y_u = _CONT3_STATE['dom_y']
    grp_slices = _CONT3_STATE['dom_slices']
    grp_ry = _CONT3_STATE['dom_grp_ry']
    Ai, Aj = preds_u[i], preds_u[j]
    nd = len(grp_slices)
    mat = np.empty((nd, len(ws)), dtype=np.float64)
    for g_idx, sl in enumerate(grp_slices):
        ry, rn, all_fin = grp_ry[g_idx]
        mat[g_idx] = _eval_pair_weights(Ai[:, sl], Aj[:, sl], ry, rn, y_u[sl], all_fin, ws, min_n=MIN_N)
    return (i, j), np.nanmean(mat, axis=0)


def _cont3_pg_small_worker(dms: str) -> tuple[str, dict[tuple[int, int], np.ndarray]]:
    models = _CONT3_STATE['models']
    pair_weights = _CONT3_STATE['pair_weights']
    y, preds_list = _load_pgym_valsd_preds(
        dms, models, _CONT3_STATE['cal_s'], _CONT3_STATE['cal_a'], {}, {},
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


def _cont3_pg_large_worker(pair_ij: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray]:
    i, j = pair_ij
    ws = _CONT3_STATE['pair_weights'][(i, j)]
    s_rho = _CONT3_STATE['large_s_rho']
    arr = _eval_pair_weights(
        _CONT3_STATE['large_preds'][i], _CONT3_STATE['large_preds'][j],
        _CONT3_STATE['large_ry'], _CONT3_STATE['large_rn'],
        _CONT3_STATE['large_y'], _CONT3_STATE['large_all_fin'],
        ws, min_n=3, s_rho_i=s_rho[i], s_rho_j=s_rho[j],
    )
    return (i, j), arr


def compute_continuous_3obj_curves(*, workers: int = 12, refresh: bool = False) -> dict:
    """Compute (or load cached) continuous linear interpolation curves (1 - w) * A + w * B
    across all C(8, 2) = 28 clean pairs on External Thermostability (12 experimental ΔΔG sets),
    Held-out Domainome, and ProteinGym Functional-3.
    """
    cache_pkl = results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'continuous_3obj_2way_curves_valsd_ext12_v2.pkl'
    models = list(CLEAN8_MODELS)
    if cache_pkl.exists() and not refresh:
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('models') == models and c.get('version') == 2 and c.get('n_ext') == len(EXT12_DDG):
            return c

    print('  Computing continuous 2-way 3-objective curves across all 28 clean pairs...', flush=True)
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
        ('ProSST', 'ProteinMPNN'),
        ('ProteinMPNN', 'ESM-MSR σ=0.5'),
        ('ProteinMPNN', 'ESM-MSR'),
        ('ESM3-small-open', 'ESM-MSR'),
        ('ESM3-small-open', 'ESM-MSR σ=0.5'),
        ('ESM3-small-open', 'MutateEverything'),
        ('ESM-MSR σ=0.5', 'MutateEverything'),
        ('ESM-MSR', 'MutateEverything'),
    }
    pair_weights: dict[tuple[int, int], np.ndarray] = {}
    for i in range(n):
        for j in range(i + 1, n):
            is_fine = ((models[i], models[j]) in fine_pairs) or ((models[j], models[i]) in fine_pairs)
            pair_weights[(i, j)] = fine_w if is_fine else coarse_w
    all_pairs = list(pair_weights.keys())

    # 1. External Thermostability (all 12 experimental ΔΔG sets pooled & mean-deduplicated)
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
    th_curves = {
        (i, j): _eval_pair_weights(
            th_preds[i], th_preds[j], ry_th, rn_th, y_th, fin_th, pair_weights[(i, j)], min_n=5, s_rho_i=th_s_rho[i], s_rho_j=th_s_rho[j],
        )
        for (i, j) in all_pairs
    }
    print('    [1/3] External Thermostability curves done.', flush=True)

    # 2. Held-out Domainome (436 domains)
    fr_dom = load_frame('domainome', heldout=True)
    sp = fr_dom.spine
    use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
    y_u = sp['y'].to_numpy(dtype=np.float64)[use]
    grps_u = sp['group'].astype(str).to_numpy()[use]
    df_idx = pd.DataFrame({'g': grps_u, 'i': np.arange(len(grps_u))})
    grp_slices = [sub['i'].to_numpy() for _, sub in df_idx.groupby('g', sort=False) if len(sub) >= MIN_N]
    grp_ry = [_prep_y_ranks(y_u[sl]) for sl in grp_slices]
    dom_preds = []
    for m in models:
        arr = _extract_model_seeds(fr_dom, m, singles_only=True, tobit_msr=False)[:, use]
        a, b = cal_s[m]
        dom_preds.append(a * arr + b)

    _CONT3_STATE['pair_weights'] = pair_weights
    _CONT3_STATE['dom_preds'] = dom_preds
    _CONT3_STATE['dom_y'] = y_u
    _CONT3_STATE['dom_slices'] = grp_slices
    _CONT3_STATE['dom_grp_ry'] = grp_ry
    dom_curves: dict[tuple[int, int], np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for pair_ij, arr in ex.map(_cont3_dom_pair_worker, all_pairs):
            dom_curves[pair_ij] = arr
    print('    [2/3] Held-out Domainome curves done.', flush=True)

    # 3. ProteinGym Functional-3 (121 assays: Activity, Binding, OrganismalFitness)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ref_f3 = ref176[ref176['category'].isin(FUNC3_CATS)]
    dms_ids = list(ref_f3.index)
    cats = ref_f3['category'].astype(str)
    unips = ref_f3['uniprot'].astype(str)

    small_dms, large_dms = [], []
    for dms in dms_ids:
        fp = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
        if fp.stat().st_size > 2_000_000:
            large_dms.append(dms)
        else:
            small_dms.append(dms)

    _CONT3_STATE['models'] = models
    _CONT3_STATE['cal_s'] = cal_s
    _CONT3_STATE['cal_a'] = cal_a

    assay_res: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for dms, res in ex.map(_cont3_pg_small_worker, small_dms):
            assay_res[dms] = res

    for dms in large_dms:
        y, preds_list = _load_pgym_valsd_preds(dms, models, cal_s, cal_a, {}, {})
        ry, rn, all_y_fin = _prep_y_ranks(y)
        s_rho = [
            float(np.nanmean([_fast_spearman_ry(preds_list[i][s], ry, rn, y, all_y_fin, 3) for s in range(preds_list[i].shape[0])]))
            for i in range(n)
        ]
        _CONT3_STATE['large_y'] = y
        _CONT3_STATE['large_ry'] = ry
        _CONT3_STATE['large_rn'] = rn
        _CONT3_STATE['large_all_fin'] = all_y_fin
        _CONT3_STATE['large_preds'] = preds_list
        _CONT3_STATE['large_s_rho'] = s_rho
        res_lg: dict[tuple[int, int], np.ndarray] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for pair_ij, arr in ex.map(_cont3_pg_large_worker, all_pairs):
                res_lg[pair_ij] = arr
        assay_res[dms] = res_lg

    f3_curves: dict[tuple[int, int], np.ndarray] = {}
    for pair_ij in all_pairs:
        arr = np.stack([assay_res[d][pair_ij] for d in dms_ids], axis=0)
        cat_means = []
        for c_nm in FUNC3_CATS:
            mask = np.flatnonzero((cats == c_nm).to_numpy())
            u_df = pd.DataFrame({'u': unips.iloc[mask].to_numpy(), 'idx': mask})
            u_means = [np.nanmean(arr[sub['idx'].to_numpy()], axis=0) for _, sub in u_df.groupby('u', sort=False)]
            cat_means.append(np.nanmean(np.stack(u_means, axis=0), axis=0))
        f3_curves[pair_ij] = np.mean(np.stack(cat_means, axis=0), axis=0)
    print('    [3/3] ProteinGym Functional-3 curves done.', flush=True)

    curves: dict[str, dict] = {}
    pts_t, pts_d, pts_f, meta = [], [], [], []
    for (i, j) in all_pairs:
        pkey = f'{models[i]}__{models[j]}'
        ws = pair_weights[(i, j)]
        tx, dy, fz = th_curves[(i, j)], dom_curves[(i, j)], f3_curves[(i, j)]
        curves[pkey] = dict(
            model_a=models[i], model_b=models[j],
            weights=ws, thermo=tx, dom=dy, func3=fz,
            is_pareto_tf=np.zeros(len(ws), dtype=bool),
            is_pareto_td=np.zeros(len(ws), dtype=bool),
            is_pareto_df=np.zeros(len(ws), dtype=bool),
            is_pareto_3d=np.zeros(len(ws), dtype=bool),
        )
        for wi in range(len(ws)):
            pts_t.append(float(tx[wi]))
            pts_d.append(float(dy[wi]))
            pts_f.append(float(fz[wi]))
            meta.append((pkey, wi))

    T_all = np.array(pts_t, dtype=np.float64)
    D_all = np.array(pts_d, dtype=np.float64)
    F_all = np.array(pts_f, dtype=np.float64)
    m_tf = _pareto_mask(T_all, F_all)
    m_td = _pareto_mask(T_all, D_all)
    m_df = _pareto_mask(D_all, F_all)
    m_3d = _pareto_nd_mask(np.column_stack([T_all, D_all, F_all]))
    for idx_pt, (pkey, wi) in enumerate(meta):
        if m_tf[idx_pt]:
            curves[pkey]['is_pareto_tf'][wi] = True
        if m_td[idx_pt]:
            curves[pkey]['is_pareto_td'][wi] = True
        if m_df[idx_pt]:
            curves[pkey]['is_pareto_df'][wi] = True
        if m_3d[idx_pt]:
            curves[pkey]['is_pareto_3d'][wi] = True

    out = dict(version=2, n_ext=len(EXT12_DDG), models=models, curves=curves)
    atomic_pickle_dump(out, cache_pkl)
    print(f'  Saved continuous 3-objective curve cache: {cache_pkl}', flush=True)
    return out


# --------------------------------------------------------------------------------------------------
# Table assembly & 3D + 2D marginal Pareto masks
# --------------------------------------------------------------------------------------------------
def build_3obj_tables(bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    th, dm, f3 = bundle['thermo'], bundle['domainome'], bundle['func3']
    models = th['models']
    n = len(models)

    s_rows = []
    for i, m in enumerate(models):
        t_v, d_v, f_v = float(th['pt'][i, i]), float(dm['pt'][i, i]), float(f3['pt'][i, i])
        s_rows.append(dict(
            key=m, label=DISPLAY_NAME[m],
            thermo=t_v, thermo_lo=float(th['lo'][i, i]), thermo_hi=float(th['hi'][i, i]),
            dom=d_v, dom_lo=float(dm['lo'][i, i]), dom_hi=float(dm['hi'][i, i]),
            func3=f_v, func3_lo=float(f3['lo'][i, i]), func3_hi=float(f3['hi'][i, i]),
            mean3=(t_v + d_v + f_v) / 3.0,
        ))
    sdf = pd.DataFrame(s_rows).set_index('key')
    sdf['pareto_3d'] = _pareto_nd_mask(sdf[['thermo', 'dom', 'func3']].to_numpy())
    sdf['pareto_tf'] = _pareto_nd_mask(sdf[['thermo', 'func3']].to_numpy())
    sdf['pareto_td'] = _pareto_nd_mask(sdf[['thermo', 'dom']].to_numpy())
    sdf['pareto_df'] = _pareto_nd_mask(sdf[['dom', 'func3']].to_numpy())

    p_rows = []
    for i in range(n):
        for j in range(i + 1, n):
            mi, mj = models[i], models[j]
            t_v, d_v, f_v = float(th['pt'][i, j]), float(dm['pt'][i, j]), float(f3['pt'][i, j])
            p_rows.append(dict(
                pair_key=f'{mi}__{mj}', model_a=mi, model_b=mj,
                label=f'{DISPLAY_NAME[mi]} + {DISPLAY_NAME[mj]}',
                thermo=t_v, thermo_lo=float(th['lo'][i, j]), thermo_hi=float(th['hi'][i, j]),
                dom=d_v, dom_lo=float(dm['lo'][i, j]), dom_hi=float(dm['hi'][i, j]),
                func3=f_v, func3_lo=float(f3['lo'][i, j]), func3_hi=float(f3['hi'][i, j]),
                mean3=(t_v + d_v + f_v) / 3.0,
            ))
    pdf = pd.DataFrame(p_rows).set_index('pair_key')
    pdf['pareto_3d'] = _pareto_nd_mask(pdf[['thermo', 'dom', 'func3']].to_numpy())
    pdf['pareto_tf'] = _pareto_nd_mask(pdf[['thermo', 'func3']].to_numpy())
    pdf['pareto_td'] = _pareto_nd_mask(pdf[['thermo', 'dom']].to_numpy())
    pdf['pareto_df'] = _pareto_nd_mask(pdf[['dom', 'func3']].to_numpy())

    # Joint 3D Pareto across all 8 singles + 28 pairs
    all_pts = np.vstack([sdf[['thermo', 'dom', 'func3']].to_numpy(), pdf[['thermo', 'dom', 'func3']].to_numpy()])
    joint_pf = _pareto_nd_mask(all_pts)
    sdf['pareto_3d_joint'] = joint_pf[:n]
    pdf['pareto_3d_joint'] = joint_pf[n:]
    return sdf, pdf


def load_3obj_extra_models(sigmas: tuple[str, ...] = ('0.25', '0.5', '0.75', '1.0')) -> dict[str, dict]:
    """Load/compute (with mtime cache) 3-objective coordinates (Ext12 Thermo, Held-out Domainome 436,
    ProteinGym Functional-3 121) plus additive counterparts and exact coverage for ESM3-medium,
    ESM3-large, ESMC-600M zero-shot, and all available FINAL_p0_esmc600m LoRA-scale σ runs.
    """
    cache_path = results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'pareto_3obj_extra_models_cache.pkl'
    cached: dict = {}
    if cache_path.exists():
        try:
            with open(cache_path, 'rb') as fh:
                cached = pickle.load(fh)
        except Exception:
            cached = {}

    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    f3_ref = ref176[ref176['category'].isin(FUNC3_CATS)].copy()
    f3_dms_list = list(f3_ref.index)
    f3_unips = f3_ref['uniprot'].astype(str).to_numpy()
    f3_cats = f3_ref['category'].astype(str).to_numpy()

    frames_ext: dict = {}
    fr_dom_holder: list = []

    def _get_ext(ds: str):
        if ds not in frames_ext:
            frames_ext[ds] = load_frame(ds, heldout=True)
        return frames_ext[ds]

    def _get_dom():
        if not fr_dom_holder:
            fr_d = load_frame('domainome', heldout=True)
            sp = fr_d.spine
            use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
            y = sp['y'].to_numpy(np.float64)
            cl = sp['cluster'].astype(str).to_numpy()
            ids = sp['id'].astype(str).to_numpy()
            doms = np.unique(cl[use])
            dom_masks = [use & (cl == d) for d in doms]
            fr_dom_holder.append((fr_d, ids, y, dom_masks))
        return fr_dom_holder[0]

    def _eval_dom_vec(pred_1d: np.ndarray) -> tuple[float, int]:
        _, _, y, dom_masks = _get_dom()
        rs = []
        for m in dom_masks:
            ok = m & np.isfinite(pred_1d)
            if ok.sum() >= MIN_N:
                r = _safe_rho(pred_1d[ok], y[ok], min_n=MIN_N)
                if np.isfinite(r):
                    rs.append(r)
        return (float(np.mean(rs)) if rs else np.nan), len(rs)

    def _eval_f3_dir(wt_dir: Path, comb_dir: Path | None = None) -> tuple[float, float, int]:
        arr_wt = np.full(len(f3_dms_list), np.nan, dtype=np.float64)
        arr_dep = np.full(len(f3_dms_list), np.nan, dtype=np.float64)
        n_ok = 0
        for idx, dms in enumerate(f3_dms_list):
            fp_wt = wt_dir / f'{dms}.csv'
            if not fp_wt.exists():
                continue
            hdr = set(pd.read_csv(fp_wt, nrows=0).columns)
            col = 'wt_lora_pred' if 'wt_lora_pred' in hdr else ('esm3_score' if 'esm3_score' in hdr else None)
            if not col:
                continue
            d_wt = pd.read_csv(fp_wt, usecols=['DMS_score', col])
            r_wt = _safe_rho(d_wt[col].to_numpy(np.float64), d_wt['DMS_score'].to_numpy(np.float64), min_n=3)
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
        if n_ok < 100:
            return np.nan, np.nan, n_ok

        def _macro3(vec):
            c_vals = []
            for c_nm in FUNC3_CATS:
                mask = np.flatnonzero(f3_cats == c_nm)
                u_df = pd.DataFrame({'u': f3_unips[mask], 'idx': mask})
                u_m = [float(np.nanmean(vec[sub['idx'].to_numpy()])) for _, sub in u_df.groupby('u', sort=False) if np.isfinite(vec[sub['idx'].to_numpy()]).any()]
                c_vals.append(float(np.nanmean(u_m)))
            return float(np.mean(c_vals))

        return _macro3(arr_wt), _macro3(arr_dep), n_ok

    out: dict[str, dict] = {}
    dirty = False

    # 1. ESM3-medium (ESM3-large omitted because it is strictly dominated by smaller ESM3 models)
    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'
    for nm, sub_cat in ((ESM3_M_NAME, 'esm3-medium-2024-08'),):
        sig = ('esm3_3obj_v1', nm, len(EXT12_DDG))
        ent = cached.get(nm)
        if ent and ent.get('sig') == sig:
            out[nm] = ent
            continue
        pa, pd_ = [], []
        for ds in EXT12_DDG:
            fr = _get_ext(ds)
            sp = fr.spine
            use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
            dm = load_model_on_frame(fr, ds, nm)
            cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
            y = sp['y'].to_numpy(np.float64)[use]
            v_add = np.asarray(dm['wt'], dtype=np.float64)[0, use]
            v_dep = np.asarray(dm['dep' if ds in MULTI_THERMO_SETS else 'wt'], dtype=np.float64)[0, use]
            pa.append(pd.DataFrame({'id': cid, 'y': y, 'p': v_add}))
            pd_.append(pd.DataFrame({'id': cid, 'y': y, 'p': v_dep}))
        da = pd.concat(pa, ignore_index=True).groupby('id', sort=False).mean()
        dd = pd.concat(pd_, ignore_index=True).groupby('id', sort=False).mean()
        th_add = _safe_rho(da['p'].to_numpy(np.float64), da['y'].to_numpy(np.float64), min_n=5)
        th_dep = _safe_rho(dd['p'].to_numpy(np.float64), dd['y'].to_numpy(np.float64), min_n=5)
        fr_d, _, _, _ = _get_dom()
        d_dom = load_model_on_frame(fr_d, 'domainome', nm)
        dom_v, n_dom = _eval_dom_vec(np.asarray(d_dom['wt'], dtype=np.float64)[0])
        f3_wt, f3_dep, n_f3 = _eval_f3_dir(cat_root / sub_cat / 'proteingym_wt', cat_root / sub_cat / 'proteingym_comb')
        ent = dict(
            sig=sig, label=nm, is_zs=True, seeds=[1], n_f3=n_f3, n_dom=n_dom,
            thermo=float(th_dep), thermo_add=float(th_add),
            dom=float(dom_v), dom_add=float(dom_v),
            func3=float(f3_dep), func3_add=float(f3_wt),
        )
        out[nm] = ent
        cached[nm] = ent
        dirty = True

    # 2. ESMC-600M & ESMC-6B independent-masked zero-shot
    for zslug, zkey in (('esmc-600m-true-zs', 'ESMC-600M'), ('esmc-6b-true-zs', 'ESMC-6B')):
        zs_dir = cat_root / zslug / 'independent'
        if not ((zs_dir / 'external').exists() and (zs_dir / 'domainome' / 'domainome.csv').exists() and (zs_dir / 'proteingym_wt').exists()):
            continue
        ext_files = [zs_dir / 'external' / f'{ds}.csv' for ds in EXT12_DDG]
        dom_fp = zs_dir / 'domainome' / 'domainome.csv'
        pg_cnt = sum(1 for dms in f3_dms_list if (zs_dir / 'proteingym_wt' / f'{dms}.csv').exists())
        pg_cb_dir = zs_dir / 'proteingym_multi'
        pg_cb_use = pg_cb_dir if pg_cb_dir.is_dir() else None
        pg_cb_cnt = sum(1 for dms in f3_dms_list if (pg_cb_use / f'{dms}.csv').exists()) if pg_cb_use is not None else 0
        if all(p.exists() for p in ext_files) and pg_cnt >= 100:
            sig = ('esmc_zs_3obj_v3', zslug, len(EXT12_DDG), pg_cnt, pg_cb_cnt, dom_fp.stat().st_mtime_ns, max(p.stat().st_mtime_ns for p in ext_files))
            ent = cached.get(zkey)
            if ent and ent.get('sig') == sig:
                out[zkey] = ent
            else:
                pa, pd_ = [], []
                for ds, fp in zip(EXT12_DDG, ext_files):
                    sp = _get_ext(ds).spine
                    use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
                    hdr_p = set(pd.read_csv(fp, nrows=0).columns)
                    ucols = ['id', 'wt_lora_pred'] + (['combined_pred'] if 'combined_pred' in hdr_p else [])
                    dfp = pd.read_csv(fp, usecols=ucols, low_memory=False)
                    mp_wt = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(np.float64)))
                    mp_cb = dict(zip(dfp['id'].astype(str), dfp['combined_pred'].to_numpy(np.float64))) if 'combined_pred' in hdr_p else mp_wt
                    ids = sp['id'].astype(str).to_numpy()[use]
                    cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
                    y = sp['y'].to_numpy(np.float64)[use]
                    pa.append(pd.DataFrame({'id': cid, 'y': y, 'p': [mp_wt.get(k, np.nan) for k in ids]}))
                    pd_.append(pd.DataFrame({'id': cid, 'y': y, 'p': [(mp_cb if ds in MULTI_THERMO_SETS else mp_wt).get(k, np.nan) for k in ids]}))
                da = pd.concat(pa, ignore_index=True).groupby('id', sort=False).mean()
                dd = pd.concat(pd_, ignore_index=True).groupby('id', sort=False).mean()
                th_add = _safe_rho(da['p'].to_numpy(np.float64), da['y'].to_numpy(np.float64), min_n=5)
                th_dep = _safe_rho(dd['p'].to_numpy(np.float64), dd['y'].to_numpy(np.float64), min_n=5)
                _, dom_ids, _, _ = _get_dom()
                dfd = pd.read_csv(dom_fp, usecols=['id', 'wt_lora_pred'], low_memory=False)
                mp_d = dict(zip(dfd['id'].astype(str), dfd['wt_lora_pred'].to_numpy(np.float64)))
                dom_v, n_dom = _eval_dom_vec(np.array([mp_d.get(k, np.nan) for k in dom_ids], dtype=np.float64))
                f3_wt, f3_dep, n_f3 = _eval_f3_dir(zs_dir / 'proteingym_wt', pg_cb_use)
                ent = dict(
                    sig=sig, label=zkey, is_zs=True, seeds=[1], n_f3=n_f3, n_dom=n_dom,
                    thermo=float(th_dep), thermo_add=float(th_add),
                    dom=float(dom_v), dom_add=float(dom_v),
                    func3=float(f3_dep), func3_add=float(f3_wt),
                )
                out[zkey] = ent
                cached[zkey] = ent
                dirty = True

    # 3. Fine-tuned ESMC-600M-MSR & ESMC-6B-MSR across LoRA scales σ ∈ {0.0, 0.25, 0.5, 0.75, 1.0}
    for fam, base_name in (('FINAL_p0_esmc600m', 'ESMC-600M-MSR'), ('FINAL_p0_esmc6b', 'ESMC-6B-MSR')):
      for sg in sigmas:
        pg_wt_base = MSR_ROOT / ('final_pgym_wt' if sg == '1.0' else f'final_pgym_wt_sigma{sg}') / fam
        pg_cb_base = MSR_ROOT / ('final_pgym_comb' if sg == '1.0' else f'final_pgym_comb_sigma{sg}') / fam
        avail = []
        sig_parts = ['esmc_ft_3obj_v2', fam, sg, len(EXT12_DDG)]
        for s in (1, 2, 3):
            ext_hits = []
            ok_ext = True
            for ds in EXT12_DDG:
                b = resolve_bench_family_dir(runner_folder(ds), fam, s)
                hits = sorted(
                    b.glob(f'best.ckpt_sigma{sg}_*predictions*.csv'),
                    key=lambda p: ('skip_reverse' in p.name, p.name),
                ) if b.exists() else []
                if not hits:
                    ok_ext = False
                    break
                ext_hits.append((ds, hits[0]))
            dom_b = resolve_bench_family_dir('domainome', fam, s)
            dom_hits = sorted(dom_b.glob(f'best.ckpt_sigma{sg}_*predictions*.csv')) if dom_b.exists() else []
            wt_dir = pg_wt_base / f's{s}'
            n_pg_wt = sum(1 for dms in f3_dms_list if (wt_dir / f'{dms}.csv').exists()) if wt_dir.exists() else 0
            cb_dir = pg_cb_base / f's{s}'
            n_pg_cb = sum(1 for dms in f3_dms_list if (cb_dir / f'{dms}.csv').exists()) if cb_dir.exists() else 0
            if ok_ext and dom_hits and n_pg_wt >= 100:
                avail.append((s, ext_hits, dom_hits[0], wt_dir, cb_dir if n_pg_cb > 0 else None))
                sig_parts.append((s, n_pg_wt, n_pg_cb, dom_hits[0].stat().st_mtime_ns, max(fp.stat().st_mtime_ns for _, fp in ext_hits)))
        if not avail:
            continue
        key = base_name if sg == '1.0' else (f'{base_name} σ=0' if sg == '0.0' else f'{base_name} σ={sg}')
        disp = base_name if sg == '1.0' else (f'{base_name} σ = 0' if sg == '0.0' else f'{base_name} σ = {sg}')
        sig_tup = tuple(sig_parts)
        ent = cached.get(key)
        if ent and ent.get('sig') == sig_tup:
            ent = dict(ent, label=disp)
            out[key] = ent
            continue

        th_adds, th_deps, dom_vs, f3_adds, f3_deps, seeds_u = [], [], [], [], [], []
        n_dom_min, n_f3_min = 436, 121
        _, dom_ids, _, _ = _get_dom()
        for s, ext_hits, dom_fp, wt_dir, cb_dir in avail:
            pa, pd_ = [], []
            for ds, fp in ext_hits:
                sp = _get_ext(ds).spine
                use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
                hdr_p = set(pd.read_csv(fp, nrows=0).columns)
                ucols = ['id', 'wt_lora_pred'] + (['combined_pred'] if 'combined_pred' in hdr_p else [])
                dfp = pd.read_csv(fp, usecols=ucols, low_memory=False)
                mp_wt = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(np.float64)))
                mp_cb = dict(zip(dfp['id'].astype(str), dfp['combined_pred'].to_numpy(np.float64))) if 'combined_pred' in hdr_p else mp_wt
                ids = sp['id'].astype(str).to_numpy()[use]
                cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
                y = sp['y'].to_numpy(np.float64)[use]
                pa.append(pd.DataFrame({'id': cid, 'y': y, 'p': [mp_wt.get(k, np.nan) for k in ids]}))
                pd_.append(pd.DataFrame({'id': cid, 'y': y, 'p': [(mp_cb if ds in MULTI_THERMO_SETS else mp_wt).get(k, np.nan) for k in ids]}))
            da = pd.concat(pa, ignore_index=True).groupby('id', sort=False).mean()
            dd = pd.concat(pd_, ignore_index=True).groupby('id', sort=False).mean()
            th_adds.append(_safe_rho(da['p'].to_numpy(np.float64), da['y'].to_numpy(np.float64), min_n=5))
            th_deps.append(_safe_rho(dd['p'].to_numpy(np.float64), dd['y'].to_numpy(np.float64), min_n=5))
            dfd = pd.read_csv(dom_fp, usecols=['id', 'wt_lora_pred'], low_memory=False)
            mp_d = dict(zip(dfd['id'].astype(str), dfd['wt_lora_pred'].to_numpy(np.float64)))
            dv, nd = _eval_dom_vec(np.array([mp_d.get(k, np.nan) for k in dom_ids], dtype=np.float64))
            dom_vs.append(dv)
            n_dom_min = min(n_dom_min, nd)
            fw, fd, nf = _eval_f3_dir(wt_dir, cb_dir)
            f3_adds.append(fw)
            f3_deps.append(fd)
            n_f3_min = min(n_f3_min, nf)
            seeds_u.append(s)
        ent = dict(
            sig=sig_tup, label=disp, is_zs=(sg == '0.0'), seeds=seeds_u, n_f3=n_f3_min, n_dom=n_dom_min,
            thermo=float(np.mean(th_deps)), thermo_add=float(np.mean(th_adds)),
            dom=float(np.mean(dom_vs)), dom_add=float(np.mean(dom_vs)),
            func3=float(np.mean(f3_deps)), func3_add=float(np.mean(f3_adds)),
        )
        out[key] = ent
        cached[key] = ent
        dirty = True

    if dirty:
        atomic_pickle_dump(cached, cache_path)
    return out


# --------------------------------------------------------------------------------------------------
# Clean 3-Stack (3 x 1) 2D Slices Visualization (a: Thermo x Func-3, b: Thermo x Dom, c: Dom x Func-3)
# --------------------------------------------------------------------------------------------------
COL_NO_MSA = '#b03a2e'
COL_NO_MSA_FILL = '#c0392b'
COL_MSA = '#1e8449'
COL_MSA_FILL = '#239b56'


def _draw_2d_slice(
    ax,
    sdf: pd.DataFrame,
    pdf: pd.DataFrame,
    curves: dict[str, dict],
    extra_models: dict[str, dict],
    *,
    xcol: str,
    ycol: str,
    pf_col: str,
    cont_pf_col: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    pair_labels: dict[str, tuple[str, tuple[float, float], str, str, float | None]],
    single_labels: dict[str, tuple[str, tuple[float, float], str, str]],
    extra_labels: dict[str, tuple[str, tuple[float, float] | None, str, str]],
    panel_letter: str,
) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle=':', linewidth=0.55, color='#d5d8dc', alpha=0.85, zorder=0)

    x_span = xlim[1] - xlim[0]
    y_span = ylim[1] - ylim[0]

    # 1. Single-model 2D marginal Pareto staircase across ALL plotted single models (8 canonical + extra models incl. ESMC)
    all_pts_rows = []
    for key, row in sdf.iterrows():
        all_pts_rows.append((key, float(row[xcol]), float(row[ycol])))
    for ekey, ent in extra_models.items():
        xv, yv = float(ent[xcol]), float(ent[ycol])
        if np.isfinite(xv) and np.isfinite(yv):
            all_pts_rows.append((ekey, xv, yv))
    all_pts_arr = np.asarray([[r[1], r[2]] for r in all_pts_rows], dtype=np.float64)
    all_pf_mask = _pareto_nd_mask(all_pts_arr)
    pf_keys_2d = {all_pts_rows[i][0] for i in np.flatnonzero(all_pf_mask)}
    pf_pts_sorted = sorted(
        [(all_pts_rows[i][1], all_pts_rows[i][2]) for i in np.flatnonzero(all_pf_mask)],
        key=lambda t: t[0], reverse=True,
    )
    sx_s, sy_s = _staircase_coords(
        np.asarray([t[0] for t in pf_pts_sorted], dtype=np.float64),
        np.asarray([t[1] for t in pf_pts_sorted], dtype=np.float64),
    )
    ax.plot(sx_s, sy_s, color='#444444', lw=1.2, ls='--', alpha=0.65, zorder=5)

    # Identify pairs surviving on this 2D continuous Pareto frontier vs. 3D-Pareto interior pairs
    cont_2d_keys = [pkey for pkey, d in curves.items() if bool(d[cont_pf_col].any())]
    cont_2d_set = set(cont_2d_keys)
    cont_3d_set = {pkey for pkey, d in curves.items() if bool(d['is_pareto_3d'].any())}

    # 2. Subtle background 50/50 dots for non-2D-frontier pairs (distinguishing 3D-Pareto interior vs dominated)
    for pkey, row in pdf.iterrows():
        if pkey in cont_2d_set:
            continue
        xv, yv = float(row[xcol]), float(row[ycol])
        if pkey in cont_3d_set:
            ax.scatter(
                xv, yv, s=34, marker='D', facecolor='#e67e22',
                edgecolor='#873600', linewidth=0.55, alpha=0.66, zorder=4,
            )
        else:
            ax.scatter(
                xv, yv, s=24, marker='D', facecolor='#aeb6bf',
                edgecolor='#ffffff', linewidth=0.35, alpha=0.36, zorder=3,
            )

    # 3. Continuous 2-way linear interpolation curves (1 - w) * A + w * B for this 2D slice
    for pkey in cont_2d_keys:
        d = curves[pkey]
        tx, ty, is_p = d[xcol], d[ycol], d[cont_pf_col]
        uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
        col = COL_MSA if uses_msa else COL_NO_MSA
        ax.plot(tx, ty, color=col, lw=0.95, ls='-', alpha=0.22, zorder=4)
        idx = np.flatnonzero(is_p)
        ax.plot(tx[idx], ty[idx], color=col, lw=2.1, ls='-', alpha=0.92, solid_capstyle='round', zorder=8)

    # 4. All 8 clean canonical single models (canonical colors & modality shapes: ▲ 0-shot, ■ transfer)
    for key, row in sdf.iterrows():
        xv, yv = float(row[xcol]), float(row[ycol])
        col = _model_color(key)
        mk = MODALITY_MARKER[key]
        is_p2 = (key in pf_keys_2d)
        sz = 68 if (is_p2 or mk == '^') else 54
        ec = '#222222' if (is_p2 and key != 'ESM-MSR') else '#ffffff'
        lw = 0.85 if is_p2 else 0.65
        # ProSST uses canonical WT-view (hollow) on Thermo/Dom/Func3 in the bundle
        if key == 'ProSST':
            ax.scatter(
                xv, yv, s=sz, marker=mk, facecolor='white',
                edgecolor=col, linewidth=1.65, alpha=0.96, zorder=9,
            )
        else:
            ax.scatter(
                xv, yv, s=sz, marker=mk, facecolor=col,
                edgecolor=ec, linewidth=lw, alpha=0.95 if is_p2 else 0.90,
                zorder=9 if is_p2 else 7,
            )

    # 4b. Extra single models: ESMC models show deployed WT/dual-view hybrid only (matching canonical models)
    for ekey, ent in extra_models.items():
        xv, yv = float(ent[xcol]), float(ent[ycol])
        xa, ya = float(ent[f'{xcol}_add']), float(ent[f'{ycol}_add'])
        if not (np.isfinite(xv) and np.isfinite(yv)):
            continue
        col = _model_color(ekey)
        mk = '^' if ent['is_zs'] else 's'
        is_p2 = (ekey in pf_keys_2d)
        sz = 68 if (is_p2 or mk == '^') else 56
        ec = '#222222' if is_p2 else '#ffffff'
        lw = 0.85 if is_p2 else 0.65
        if (not ekey.startswith('ESMC')) and np.isfinite(xa) and np.isfinite(ya):
            d_norm = float(np.hypot((xv - xa) / x_span, (yv - ya) / y_span))
            if d_norm >= 0.012:
                ax.plot([xa, xv], [ya, yv], color=col, lw=1.2, ls='-', alpha=0.75, zorder=6.8)
            ax.scatter(
                xa, ya, s=sz, marker=mk, facecolor='white',
                edgecolor=col, linewidth=1.55, alpha=0.95, zorder=7.5,
            )
        ax.scatter(
            xv, yv, s=sz, marker=mk, facecolor=col,
            edgecolor=ec, linewidth=lw, alpha=0.95 if is_p2 else 0.94, zorder=9 if is_p2 else 8.4,
        )

    # 5. Representative 50/50 anchor markers + feather-light 95% CIs on continuous 2D frontier pairs
    for pkey in cont_2d_keys:
        d = curves[pkey]
        ws_pf = d['weights'][d[cont_pf_col]]
        if float(np.min(np.abs(ws_pf - 0.50))) > 0.14:
            continue
        row = pdf.loc[pkey]
        xv, yv = float(row[xcol]), float(row[ycol])
        xlo, xhi = float(row[f'{xcol}_lo']), float(row[f'{xcol}_hi'])
        ylo, yhi = float(row[f'{ycol}_lo']), float(row[f'{ycol}_hi'])
        uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
        col = COL_MSA if uses_msa else COL_NO_MSA
        fc = COL_MSA_FILL if uses_msa else COL_NO_MSA_FILL
        mk = 'D'
        sz = 66 if uses_msa else 62
        ax.errorbar(
            xv, yv,
            xerr=[[max(0.0, xv - xlo)], [max(0.0, xhi - xv)]],
            yerr=[[max(0.0, yv - ylo)], [max(0.0, yhi - yv)]],
            fmt='none', ecolor=col, elinewidth=0.95, alpha=0.26, capsize=0, zorder=9,
        )
        ax.scatter(
            xv, yv, s=sz, marker=mk, facecolor=fc,
            edgecolor='#222222', linewidth=0.80, zorder=11,
        )

    # 6. Clean non-overlapping labels for continuous 2D frontier pairs (and optional 3D knee callout)
    for pkey, (txt, (tx, ty), ha, va, w_pt) in pair_labels.items():
        if pkey not in curves:
            continue
        d = curves[pkey]
        is_2d = pkey in cont_2d_set
        uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
        col_t = (COL_MSA if uses_msa else COL_NO_MSA) if is_2d else '#a04000'
        if w_pt is None:
            xv, yv = float(pdf.loc[pkey, xcol]), float(pdf.loc[pkey, ycol])
        else:
            wi = int(np.argmin(np.abs(d['weights'] - w_pt)))
            xv, yv = float(d[xcol][wi]), float(d[ycol][wi])
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=8.6, fontweight='bold' if is_2d else 'semibold',
            color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color=col_t, lw=0.72, alpha=0.80, shrinkA=1.5, shrinkB=4.5),
            bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.35),
            zorder=13,
        )

    # 7. Labels for canonical single models
    for skey, (txt, (tx, ty), ha, va) in single_labels.items():
        if skey not in sdf.index:
            continue
        xv, yv = float(sdf.loc[skey, xcol]), float(sdf.loc[skey, ycol])
        col_t = _label_color(skey)
        is_p2 = (skey in pf_keys_2d)
        ax.annotate(
            txt, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=8.4, fontweight='bold' if is_p2 else 'semibold',
            color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.62, shrinkA=1.5, shrinkB=4.5),
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.30),
            zorder=12,
        )

    # 7b. Labels for extra models (with direct missing-data / partial-seed notes)
    for ekey, ent in extra_models.items():
        xv, yv = float(ent[xcol]), float(ent[ycol])
        if not (np.isfinite(xv) and np.isfinite(yv)):
            continue
        base_lbl = ent['label']
        # Annotate any missing data directly on the model's label
        tags = []
        if ('func3' in (xcol, ycol)) and int(ent.get('n_f3', 121)) < 121:
            tags.append(f"{int(ent['n_f3'])}/121")
        if ('dom' in (xcol, ycol)) and int(ent.get('n_dom', 436)) < 436:
            tags.append(f"{int(ent['n_dom'])}/436")
        if (not ent['is_zs']) and len(ent.get('seeds', [1, 2, 3])) < 3:
            tags.append(f"{len(ent['seeds'])}/3 seeds")
        full_lbl = f"{base_lbl} ({', '.join(tags)})" if tags else base_lbl
        spec = extra_labels.get(ekey)
        if spec is not None:
            txt_override, xy_opt, ha, va = spec
            txt = full_lbl if txt_override is None else txt_override
        else:
            txt, xy_opt, ha, va = full_lbl, None, 'left', 'center'
        if xy_opt is None:
            dx = -0.015 * x_span if ha == 'right' else 0.015 * x_span
            dy = -0.025 * y_span if va == 'top' else (0.025 * y_span if va == 'bottom' else 0.0)
            xy_opt = (xv + dx, yv + dy)
        is_p2 = (ekey in pf_keys_2d)
        ax.annotate(
            txt, (xv, yv), xytext=xy_opt, textcoords='data',
            fontsize=8.2, fontweight='bold' if (is_p2 or ekey.startswith('ESMC-6B-MSR') or ekey == 'ESMC-600M-MSR') else 'semibold',
            color=_label_color(ekey), ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.60, shrinkA=1.5, shrinkB=4.5),
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.30),
            zorder=12,
        )

    ax.set_xlabel(xlabel, fontsize=10.6)
    ax.set_ylabel(ylabel, fontsize=10.4)
    ax.tick_params(axis='both', labelsize=9.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(-0.095, 1.028, panel_letter, transform=ax.transAxes, fontsize=15.0, fontweight='bold', va='bottom', ha='left')


def render_3obj_figure(
    sdf: pd.DataFrame,
    pdf: pd.DataFrame,
    curves: dict[str, dict],
    extra_models: dict[str, dict],
    *,
    bundle: dict,
    out_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    fig = plt.figure(figsize=(10.4, 17.8), dpi=300, facecolor='white')
    gs = fig.add_gridspec(3, 1, left=0.105, right=0.975, top=0.905, bottom=0.044, hspace=0.26)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[2, 0])

    # Panel a: External Thermostability (12 sets) vs. ProteinGym Functional-3
    _draw_2d_slice(
        ax_a, sdf, pdf, curves, extra_models,
        xcol='thermo', ycol='func3', pf_col='pareto_tf', cont_pf_col='is_pareto_tf',
        xlabel=f"External thermostability: pooled Spearman's ρ ({len(EXT12_DDG)} experimental ΔΔG sets, n = {bundle['thermo']['n_variants']:,})",
        ylabel="ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim=(0.268, 0.738), ylim=(0.312, 0.518),
        pair_labels={
            'ProSST__ESM-MSR σ=0.5': ('ProSST ↔ ESM-MSR σ = 0.5', (0.515, 0.493), 'right', 'bottom', 0.50),
            'ProSST__ESM-MSR': ('ProSST ↔ ESM-MSR', (0.606, 0.491), 'left', 'bottom', 0.50),
            'ESM-MSR σ=0.5__MutateEverything': ('ESM-MSR σ = 0.5 ↔\nMutate Everything', (0.674, 0.450), 'left', 'center', 0.50),
            'ESM-MSR__MutateEverything': ('ESM-MSR ↔\nMutate Everything', (0.684, 0.402), 'left', 'center', 0.50),
        },
        single_labels={
            'ProSST': ('ProSST', (0.376, 0.464), 'right', 'bottom'),
            'ESM3-small-open': ('ESM3-small-open', (0.398, 0.404), 'right', 'center'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.538, 0.415), 'right', 'center'),
            'ESM-MSR': ('ESM-MSR', (0.638, 0.376), 'center', 'top'),
            'MutateEverything': ('Mutate Everything', (0.648, 0.348), 'left', 'center'),
            'SPURS': ('SPURS', (0.548, 0.348), 'right', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.594, 0.324), 'left', 'center'),
            'ProteinMPNN': ('ProteinMPNN', (0.470, 0.326), 'left', 'center'),
        },
        extra_labels={
            'ESM3-large': (None, (0.292, 0.425), 'center', 'bottom'),
            'ESM3-medium': (None, (0.444, 0.433), 'left', 'bottom'),
            'ESMC-600M': (None, (0.326, 0.340), 'center', 'top'),
            'ESMC-600M-MSR σ=0.5': (None, (0.436, 0.376), 'center', 'top'),
            'ESMC-600M-MSR': (None, (0.548, 0.375), 'right', 'center'),
            'ESMC-6B': (None, (0.284, 0.382), 'left', 'bottom'),
            'ESMC-6B-MSR σ=0.5': (None, (0.486, 0.442), 'left', 'bottom'),
            'ESMC-6B-MSR': (None, (0.674, 0.366), 'left', 'bottom'),
        },
        panel_letter='a',
    )

    # Panel b: External Thermostability (12 sets) vs. Held-out Domainome
    _draw_2d_slice(
        ax_b, sdf, pdf, curves, extra_models,
        xcol='thermo', ycol='dom', pf_col='pareto_td', cont_pf_col='is_pareto_td',
        xlabel=f"External thermostability: pooled Spearman's ρ ({len(EXT12_DDG)} experimental ΔΔG sets, n = {bundle['thermo']['n_variants']:,})",
        ylabel="Held-out Domainome: mean per-domain Spearman's ρ\n(436 unseen domains, n = 451,569)",
        xlim=(0.268, 0.738), ylim=(0.418, 0.625),
        pair_labels={
            'ProteinMPNN__ESM-MSR σ=0.5': ('ProteinMPNN ↔ ESM-MSR σ = 0.5', (0.542, 0.606), 'right', 'bottom', 0.62),
            'ProteinMPNN__ESM-MSR': ('ProteinMPNN ↔ ESM-MSR', (0.618, 0.606), 'left', 'bottom', 0.54),
            'ProteinMPNN__MutateEverything': ('ProteinMPNN ↔\nMutate Everything', (0.668, 0.576), 'left', 'center', 0.75),
            'ESM-MSR__MutateEverything': ('ESM-MSR ↔\nMutate Everything', (0.676, 0.540), 'left', 'center', 0.50),
            'ProSST__ESM-MSR': ('ProSST ↔ ESM-MSR\n(3D knee)', (0.600, 0.506), 'center', 'top', 0.50),
        },
        single_labels={
            'ProSST': ('ProSST', (0.378, 0.514), 'right', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.456, 0.516), 'left', 'top'),
            'ESM3-small-open': ('ESM3-small-open', (0.402, 0.580), 'right', 'bottom'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.538, 0.562), 'right', 'center'),
            'ESM-MSR': ('ESM-MSR', (0.656, 0.522), 'left', 'top'),
            'MutateEverything': ('Mutate Everything', (0.646, 0.492), 'left', 'top'),
            'SPURS': ('SPURS', (0.548, 0.476), 'right', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.594, 0.435), 'left', 'center'),
        },
        extra_labels={
            'ESM3-large': (None, (0.292, 0.530), 'center', 'bottom'),
            'ESM3-medium': (None, (0.444, 0.568), 'left', 'bottom'),
            'ESMC-600M': (None, (0.328, 0.468), 'center', 'top'),
            'ESMC-600M-MSR σ=0.5': (None, (0.422, 0.545), 'right', 'bottom'),
            'ESMC-600M-MSR': (None, (0.544, 0.508), 'right', 'top'),
            'ESMC-6B': (None, (0.284, 0.448), 'left', 'bottom'),
            'ESMC-6B-MSR σ=0.5': (None, (0.482, 0.542), 'left', 'top'),
            'ESMC-6B-MSR': (None, (0.672, 0.556), 'left', 'bottom'),
        },
        panel_letter='b',
    )

    # Panel c: Held-out Domainome vs. ProteinGym Functional-3
    _draw_2d_slice(
        ax_c, sdf, pdf, curves, extra_models,
        xcol='dom', ycol='func3', pf_col='pareto_df', cont_pf_col='is_pareto_df',
        xlabel="Held-out Domainome: mean per-domain Spearman's ρ (436 domains)",
        ylabel="ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim=(0.422, 0.654), ylim=(0.312, 0.518),
        pair_labels={
            'ProSST__ESM-MSR σ=0.5': ('ProSST ↔ ESM-MSR σ = 0.5', (0.556, 0.494), 'right', 'bottom', 0.50),
            'ProSST__ProteinMPNN': ('ProSST ↔ ProteinMPNN', (0.586, 0.468), 'left', 'bottom', 0.50),
            'ESM3-small-open__MutateEverything': ('ESM3-small-open ↔\nMutate Everything', (0.592, 0.438), 'left', 'center', 0.34),
            'ProteinMPNN__ESM-MSR σ=0.5': ('ProteinMPNN ↔\nESM-MSR σ = 0.5', (0.598, 0.398), 'left', 'center', 0.60),
            'ProSST__ESM-MSR': ('ProSST ↔ ESM-MSR\n(3D knee)', (0.518, 0.468), 'right', 'center', 0.50),
            'ESM-MSR__MutateEverything': ('ESM-MSR ↔\nMutate Everything', (0.504, 0.402), 'right', 'center', 0.50),
        },
        single_labels={
            'ProSST': ('ProSST', (0.508, 0.448), 'right', 'center'),
            'ESM3-small-open': ('ESM3-small-open', (0.576, 0.382), 'left', 'top'),
            'ESM-MSR σ=0.5': ('ESM-MSR σ = 0.5', (0.576, 0.360), 'left', 'top'),
            'ESM-MSR': ('ESM-MSR', (0.546, 0.366), 'left', 'top'),
            'MutateEverything': ('Mutate Everything', (0.518, 0.340), 'left', 'top'),
            'SPURS': ('SPURS', (0.470, 0.336), 'right', 'top'),
            'ProteinMPNN': ('ProteinMPNN', (0.556, 0.326), 'left', 'center'),
            'ThermoMPNN': ('ThermoMPNN', (0.448, 0.326), 'left', 'center'),
        },
        extra_labels={
            'ESM3-large': (None, (0.494, 0.415), 'right', 'center'),
            'ESM3-medium': (None, (0.548, 0.432), 'right', 'bottom'),
            'ESMC-600M': (None, (0.474, 0.368), 'right', 'bottom'),
            'ESMC-600M-MSR σ=0.5': (None, (0.508, 0.385), 'right', 'center'),
            'ESMC-600M-MSR': (None, (0.504, 0.368), 'right', 'top'),
            'ESMC-6B': (None, (0.438, 0.380), 'left', 'bottom'),
            'ESMC-6B-MSR σ=0.5': (None, (0.600, 0.418), 'left', 'center'),
            'ESMC-6B-MSR': (None, (0.562, 0.344), 'left', 'center'),
        },
        panel_letter='c',
    )

    # Shared concise 3-column top legend above Panel a
    n_p3d = sum(1 for d in curves.values() if bool(d['is_pareto_3d'].any()))
    n_dom = len(curves) - n_p3d
    legend_handles = [
        Line2D([0], [0], color=COL_NO_MSA, lw=2.0, ls='-', label='2-way Pareto (no MSA; w ∈ [0,1])'),
        Line2D([0], [0], color=COL_MSA, lw=2.0, ls='-', label='2-way Pareto (MSA; w ∈ [0,1])'),
        Line2D([0], [0], color='#444444', lw=1.2, ls='--', alpha=0.72, label='Single-model 2D Pareto'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor=COL_NO_MSA_FILL, markeredgecolor='#222222', markeredgewidth=0.75, markersize=5.8, label='50/50 anchor, no MSA (95% CI)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor=COL_MSA_FILL, markeredgecolor='#222222', markeredgewidth=0.75, markersize=5.8, label='50/50 anchor, MSA (95% CI)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#e67e22', markeredgecolor='#873600', markeredgewidth=0.55, markersize=5.2, label=f'3D-Pareto interior 50/50 ({n_p3d}/{len(curves)} in 3D)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#444444', markeredgecolor='#444444', markeredgewidth=0.8, markersize=5.8, label='Filled: singles + multi models'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='white', markeredgecolor='#444444', markeredgewidth=1.4, markersize=5.8, label='Hollow: additive (WT / singles)'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#aeb6bf', markeredgecolor='none', markersize=4.8, alpha=0.55, label=f'Dominated 50/50 pair ({n_dom}/{len(curves)}) · ▲ 0-shot · ■ Transfer'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.535, 0.985),
        ncol=3, frameon=True, facecolor='white', edgecolor='#d5d8dc', framealpha=0.96,
        fontsize=8.6, handlelength=1.55, columnspacing=1.15, handletextpad=0.40, borderpad=0.46, labelspacing=0.38,
    )

    png_path = out_dir / '_pareto_3obj_thermo_dom_func3.png'
    pdf_path = out_dir / '_pareto_3obj_thermo_dom_func3.pdf'
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    # Save companion annotation & tidy source data CSV
    ann_dir = out_dir / 'annotations'
    sd_dir = out_dir / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    sd_dir.mkdir(parents=True, exist_ok=True)

    sd_s = sdf.reset_index().assign(kind='single')
    sd_p = pdf.reset_index().rename(columns={'pair_key': 'key'}).assign(kind='pairwise_50_50')
    sd_extra_rows = []
    for ek, ed in extra_models.items():
        if ek == 'ESM3-large':
            continue
        sd_extra_rows.append(dict(
            key=ek,
            label=ed['label'],
            thermo=float(ed['thermo']),
            thermo_lo=np.nan,
            thermo_hi=np.nan,
            dom=float(ed['dom']),
            dom_lo=np.nan,
            dom_hi=np.nan,
            func3=float(ed['func3']),
            func3_lo=np.nan,
            func3_hi=np.nan,
            mean3=float((ed['thermo'] + ed['dom'] + ed['func3']) / 3.0),
            kind='extra_single',
            n_seeds=len(ed.get('seeds', [])),
            n_func3=int(ed.get('n_func3', 121)),
            n_dom=int(ed.get('n_dom', 436)),
        ))
    sd_parts = [sd_s, sd_p] + ([pd.DataFrame(sd_extra_rows)] if sd_extra_rows else [])
    sd_all = pd.concat(sd_parts, ignore_index=True, sort=False)
    sd_path = sd_dir / '_pareto_3obj_thermo_dom_func3_sourcedata.csv'
    atomic_to_csv(sd_all, sd_path, index=False, float_format='%.5f')

    s_pf = sdf[sdf['pareto_3d']].sort_values('thermo', ascending=False)
    s_lines = '\n'.join(
        f"  - {r['label']:20s}: Thermo = {r['thermo']:.4f} [{r['thermo_lo']:.4f}, {r['thermo_hi']:.4f}], "
        f"Domainome = {r['dom']:.4f} [{r['dom_lo']:.4f}, {r['dom_hi']:.4f}], "
        f"Func-3 = {r['func3']:.4f} [{r['func3_lo']:.4f}, {r['func3_hi']:.4f}] (3-obj mean = {r['mean3']:.4f})"
        for _, r in s_pf.iterrows()
    )
    c3_lines = []
    for pkey, d in curves.items():
        if not bool(d['is_pareto_3d'].any()):
            continue
        m = d['is_pareto_3d']
        ws = d['weights'][m]
        tx, dy, fz = d['thermo'][m], d['dom'][m], d['func3'][m]
        msa_tag = 'MSA' if ('MutateEverything' in (d['model_a'], d['model_b'])) else 'no MSA'
        lbl = f"{DISPLAY_NAME[d['model_a']]} <-> {DISPLAY_NAME[d['model_b']]}"
        edges = ', '.join(
            nm for nm, k in (('TF', 'is_pareto_tf'), ('TD', 'is_pareto_td'), ('DF', 'is_pareto_df'))
            if bool(d[k].any())
        ) or '3D interior'
        c3_lines.append(
            f"  - {lbl:38s} [{msa_tag:6s}] w={ws.min():.2f}-{ws.max():.2f}: "
            f"T={tx.min():.4f}-{tx.max():.4f}, D={dy.min():.4f}-{dy.max():.4f}, F3={fz.min():.4f}-{fz.max():.4f} ({edges})"
        )
    c3_block = '\n'.join(c3_lines)
    th, dm, f3 = bundle['thermo'], bundle['domainome'], bundle['func3']
    extra_lines = '\n'.join(
        f"  - {ent['label']:20s}: Thermo = {ent['thermo']:.4f}, Domainome = {ent['dom']:.4f} ({ent['n_dom']}/436), "
        f"Func-3 = {ent['func3']:.4f} ({ent['n_f3']}/121), seeds = {ent['seeds']}"
        for ent in extra_models.values()
    )
    # Unified 3D single-model Pareto frontier across all plotted single models (8 canonical + extra models)
    all_3d_items = [(r['label'], float(r['thermo']), float(r['dom']), float(r['func3'])) for _, r in sdf.iterrows()]
    for ent in extra_models.values():
        if np.isfinite(ent['thermo']) and np.isfinite(ent['dom']) and np.isfinite(ent['func3']):
            all_3d_items.append((ent['label'], float(ent['thermo']), float(ent['dom']), float(ent['func3'])))
    all_3d_mat = np.asarray([[t[1], t[2], t[3]] for t in all_3d_items], dtype=np.float64)
    all_3d_pf = _pareto_nd_mask(all_3d_mat)
    pf3_all_str = ', '.join(all_3d_items[i][0] for i in np.flatnonzero(all_3d_pf))
    ann_text = f"""Figure: Three-stack (a/b/c) pairwise 2D Pareto frontier slices across external thermostability (12 sets), held-out Domainome abundance, and ProteinGym Functional-3 (clean models only)

Overview:
  Three-stack vertical (3 x 1) visualization of all three pairwise 2D orthogonal slices of the
  3-objective trade-off between physical thermostability (all 12 SI experimental ddG datasets,
  n = {th['n_variants']:,} unique variants), cellular protein abundance (held-out Domainome, 436 domains),
  and non-stability functional fitness (ProteinGym Functional-3: Activity, Binding, Organismal
  fitness; 121 unseen assays) across all 8 clean canonical models with full 3-benchmark coverage
  and all C(8, 2) = 28 clean 2-way linear ensembles (1 - w) * A + w * B swept over w in [0, 1]
  (Val-SD standardized on Homology-Restricted MegaScale-val; scale-invariant under Spearman's rho),
  overlaid with ESM3-medium and the sequence-only ESMC-600M and ESMC-6B backbone families
  (independent-masked zero-shot ESMC-600M / ESMC-6B plus fine-tuned ESMC-600M-MSR / ESMC-6B-MSR at σ ∈ {{0.5, 1.0}}).
  All thermostability-leaked models (GeoDDG-3D, ESM3ΔG, ESMtherm, IFUM, DDGemb, DDMut) are excluded,
  as is Rosetta (not evaluated on Domainome) and ESM3-large (dominated by smaller ESM3 models).
  Missing data for any model is annotated directly on its panel label (e.g. 118/121 on Func-3 for ESM3-medium).

Panels (3 x 1 Vertical Stack of Pairwise 2D Slices):
  a. External thermostability (12 sets) vs. ProteinGym Functional-3.
  b. External thermostability (12 sets) vs. Held-out Domainome.
  c. Held-out Domainome vs. ProteinGym Functional-3.

Benchmark & Uncertainty Definitions (B = {bundle['B']:,} bootstrap replicates at 50/50 anchors):
  - External thermostability: pooled & mean-deduplicated Spearman's ρ across all 12 SI experimental
    ΔΔG datasets (9 single-mutant sets: Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754;
    3 multi-mutant sets: PTMUL, PTMUL-D, M1261; n = {th['n_variants']:,} unique mutations across
    {th['n_clusters']} protein clusters); 95% joint [cluster x seed] CIs.
  - Held-out Domainome: mean per-domain Spearman's ρ across {dm['n_domains']} unseen domains
    (n = {dm['n_variants']:,} uncensored singles); 95% joint [domain x seed] CIs.
  - ProteinGym Functional-3: 3-category macro-average Spearman's ρ across {f3['n_assays']} unseen
    functional assays ({f3['n_units']} unique (UniProt_ID, Selection Type) units: Activity [38],
    Binding [13], Organismal fitness [70]; Stability and Expression excluded); 95% joint
    category-stratified [(UniProt_ID, Selection Type) x seed] CIs.

Single-Model 3D Pareto Frontier ({len(s_pf)} of 8 clean canonical models):
{s_lines}

Additional Single Models (ESM3-medium, ESMC-600M, ESMC-6B & ESMC-600M-MSR / ESMC-6B-MSR; deployed WT/dual-view hybrid only for ESMC):
  All-plotted single-model 3D Pareto frontier ({int(all_3d_pf.sum())}/{len(all_3d_items)}): {pf3_all_str}.
  Dashed dark-grey 2D single-model Pareto staircase in each panel is computed dynamically across all {len(all_3d_items)} plotted single models (including ESMC models).
{extra_lines}

Continuous 2-Way 3D Pareto Frontier ({n_p3d} of 28 clean pairs):
{c3_block}
"""
    ann_path = ann_dir / '_pareto_3obj_thermo_dom_func3.txt'
    atomic_write_text(ann_path, ann_text)
    return png_path, pdf_path, ann_path, sd_path


def main() -> None:
    ap = argparse.ArgumentParser(description='Render 3-objective Pareto frontier (Thermo x Domainome x PGym Func-3).')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default 100 Draft; 1000 Pre-pub).')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100.')
    ap.add_argument('--workers', type=int, default=6, help='CPU workers if recomputing thermostability.')
    ap.add_argument('--seed', type=int, default=42, help='Random seed.')
    ap.add_argument('--plot-only', action='store_true', help='Re-render from cached 3-objective bundle.')
    args = ap.parse_args()

    B = 100 if args.fast else int(args.B)
    misc_dir = results_dir('99_misc/pareto_thermo_nonstab', create=True)
    bundle_path = misc_dir / f'pareto_3obj_thermo_dom_func3_bundle_valsd_ext12_B{B}.pkl'
    out_dir = results_dir('00_supplementary_figs', create=True)

    if args.plot_only and bundle_path.exists():
        print(f'Loading cached 3-objective bundle: {bundle_path}')
        with open(bundle_path, 'rb') as fh:
            bundle = pickle.load(fh)
    else:
        print(f'[1/3] Loading/computing External Thermostability (12 sets, B={B})...')
        thermo = compute_thermo_clean8(B=B, seed=args.seed, workers=args.workers)
        print(f'[2/3] Computing Held-out Domainome (436 domains, B={B})...')
        domainome = compute_domainome_clean8(B=B, seed=args.seed + 10, workers=args.workers)
        print(f'[3/3] Computing ProteinGym Functional-3 (121 assays, B={B})...')
        func3 = compute_func3_clean8(B=B, seed=args.seed + 20)
        bundle = dict(B=B, thermo=thermo, domainome=domainome, func3=func3)
        atomic_pickle_dump(bundle, bundle_path)
        print(f'Saved bundle: {bundle_path}')

    sdf, pdf = build_3obj_tables(bundle)
    print(f"\n=== Single-Model 3D Pareto Frontier ({int(sdf['pareto_3d'].sum())} of {len(sdf)}) ===")
    for _, r in sdf.sort_values('mean3', ascending=False).iterrows():
        tag = ' [3D PARETO]' if r['pareto_3d'] else ''
        print(f"  {r['label']:18s}  T={r['thermo']:.4f}  D={r['dom']:.4f}  F3={r['func3']:.4f}  mean3={r['mean3']:.4f}{tag}")

    print(f"\n=== Pairwise 2-Way 3D Pareto Frontier ({int(pdf['pareto_3d'].sum())} of {len(pdf)}; sorted by mean3) ===")
    for _, r in pdf[pdf['pareto_3d']].sort_values('mean3', ascending=False).iterrows():
        edges = ','.join(c for c, col in (('TF', 'pareto_tf'), ('TD', 'pareto_td'), ('DF', 'pareto_df')) if r[col]) or '3D-int'
        print(f"  {r['label']:34s}  T={r['thermo']:.4f}  D={r['dom']:.4f}  F3={r['func3']:.4f}  mean3={r['mean3']:.4f}  [{edges}]")

    extra_models = load_3obj_extra_models()
    print(f"\n=== Extra 3-Objective Models ({len(extra_models)}) ===")
    for ek, ent in extra_models.items():
        print(f"  {ent['label']:18s}  T={ent['thermo']:.4f}  D={ent['dom']:.4f} ({ent['n_dom']}/436)  F3={ent['func3']:.4f} ({ent['n_f3']}/121)  seeds={ent['seeds']}")

    cont = compute_continuous_3obj_curves(workers=max(6, args.workers))
    p_png, p_pdf, p_ann, p_sd = render_3obj_figure(sdf, pdf, cont['curves'], extra_models, bundle=bundle, out_dir=out_dir)
    print(f'\nWrote 3-objective Pareto figure: {p_png}')
    print(f'Wrote companion annotation: {p_ann}')
    print(f'Wrote source data: {p_sd}')


if __name__ == '__main__':
    main()

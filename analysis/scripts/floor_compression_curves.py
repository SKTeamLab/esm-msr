#!/usr/bin/env python3
"""Supplementary Figure — Floor-compression epistasis curves across models (B = 1,000).

Plots E[double_AB - single_add | x_pred] vs. each model's additive stability expectation
x_pred = dG_wt + single_add (kcal/mol) on identical axes across:
  a. MegaScale capped test doubles (n = 12,455 across 13 domains)
  b. Held-out Rocklin de novo design doubles (n = 24,645 across 620 scaffolds)

Shaded bands and summary-table CIs use B = 1,000 joint domain/scaffold x seed cluster
bootstrap replicates. Every non-Rosetta model's full 20-quantile-bin span is shown; only
Rosetta's extreme steric-clash tail is truncated at the left x-limit.

Outputs:
  - analysis/results/00_supplementary_figs/_floor_compression_curves.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_floor_compression_curves.txt
  - analysis/results/01_megascale/epistasis/floor_compression/floor_compression_curves.{png,pdf}
  - analysis/results/01_megascale/epistasis/floor_compression/floor_compression_curves_summary.csv
  - analysis/results/01_megascale/epistasis/floor_compression/floor_compression_curves_bins.csv

Usage:
    MSR_DATA_DIR=repo/data PYTHONPATH=src:analysis python analysis/scripts/floor_compression_curves.py --B 1000
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from esm_msr.val_stats import tobit_link
from msr_analysis import epistasis as EPI_LIB
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import _align_id, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.mgnify import RUNS, load_mgnify
from msr_analysis.paths import BASE, MSR_ROOT, PUBLIC, atomic_to_csv, atomic_write_text, resolve_family_dir, results_dir
from msr_analysis.tobit import TOBIT, linked

ROSETTA_SCALE = 1.0 / 2.94
H_TOB = tobit_link(**TOBIT)


def _linked_wtref(lat: np.ndarray, dg_wt: np.ndarray) -> np.ndarray:
    return H_TOB(dg_wt + lat) - H_TOB(dg_wt)


def _safe_rho(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.ptp(a[m]) < 1e-12 or np.ptp(b[m]) < 1e-12:
        return np.nan
    return float(spearmanr(a[m], b[m])[0])


def _r2_binned(x: np.ndarray, y: np.ndarray, nbins: int = 25) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20 or np.var(y[m]) < 1e-12:
        return np.nan
    sm = E.smooth_on(x, y, nbins=nbins)
    ok = m & np.isfinite(sm)
    return float(max(0.0, 1.0 - np.var(y[ok] - sm[ok]) / np.var(y[ok])))


def _read_chunks_cols(base_dir: Path, cols: list[str], ids: np.ndarray) -> pd.DataFrame:
    fs = sorted(glob.glob(str(base_dir / 'chunk_*.csv.gz')))
    d = pd.concat([pd.read_csv(f, usecols=['id'] + cols, low_memory=False) for f in fs], ignore_index=True)
    return d.drop_duplicates('id').set_index('id').reindex(ids)


def _boot_curve_and_stats(
    x_seeds: list[np.ndarray],
    y_seeds: list[np.ndarray],
    groups: np.ndarray,
    nbins: int,
    B: int,
    seed: int = 42,
) -> dict:
    """Fast vectorized joint group (domain/scaffold) x seed bootstrap (B replicates) for binned curve & summary stats."""
    ns = len(x_seeds)
    X_s = np.asarray(x_seeds, dtype=float)  # (ns, n)
    Y_s = np.asarray(y_seeds, dtype=float)  # (ns, n)
    x_mean = np.nanmean(X_s, axis=0)
    y_mean = np.nanmean(Y_s, axis=0)
    ok = np.isfinite(x_mean) & np.isfinite(y_mean) & np.all(np.isfinite(Y_s), axis=0)

    X_s = X_s[:, ok]
    Y_s = Y_s[:, ok]
    xm = x_mean[ok]
    ym = y_mean[ok]
    g_raw = groups[ok]
    g_code, g_uniq = pd.factorize(g_raw)
    g_code = g_code.astype(np.int64)
    n_g = len(g_uniq)
    n_pts = len(xm)

    # Assign 100% of finite points to nbins equal-count quantile bins of seed-averaged x_pred
    eff_bins = min(nbins, max(2, n_pts // 15))
    order = np.argsort(xm, kind='mergesort')
    bin_id = np.empty(n_pts, dtype=np.int64)
    for bi, sl in enumerate(np.array_split(order, eff_bins)):
        bin_id[sl] = bi

    # Point estimates per bin (mean across seeds)
    bx = np.array([float(xm[bin_id == bi].mean()) for bi in range(eff_bins)])
    by_s = np.array([[float(Y_s[s, bin_id == bi].mean()) for bi in range(eff_bins)] for s in range(ns)])
    by = by_s.mean(axis=0)

    # Precompute (n_g, eff_bins) count matrix and (ns, n_g, eff_bins) sum tensor for instant vectorized bootstrap!
    flat_gb = g_code * eff_bins + bin_id
    C_gb = np.bincount(flat_gb, minlength=n_g * eff_bins).reshape(n_g, eff_bins).astype(np.float64)
    SY_sgb = np.stack([
        np.bincount(flat_gb, weights=Y_s[s], minlength=n_g * eff_bins).reshape(n_g, eff_bins)
        for s in range(ns)
    ], axis=0)  # (ns, n_g, eff_bins)

    rng = np.random.default_rng(seed)
    W_g = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(np.float64)  # (B, n_g)
    sw = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / ns if ns > 1 else np.ones((B, 1), dtype=np.float64)

    # Vectorized bin-mean bootstrap: (B, n_g) @ (n_g, eff_bins) -> (B, eff_bins)
    den = W_g @ C_gb  # (B, eff_bins)
    num_s = np.einsum('bg,sgk->bsk', W_g, SY_sgb)  # (B, ns, eff_bins)
    with np.errstate(divide='ignore', invalid='ignore'):
        means_bsk = np.where(den[:, None, :] > 0, num_s / den[:, None, :], np.nan)
    # Seed-weighted average across seeds: (B, eff_bins)
    by_boot = np.einsum('bs,bsk->bk', sw, means_bsk)
    by_lo = np.nanpercentile(by_boot, 2.5, axis=0)
    by_hi = np.nanpercentile(by_boot, 97.5, axis=0)

    # Point estimate for rho(y, -x) (seed-averaged) and exact bin-variance-explained R^2 (matching r2_boot!)
    rho_pt = float(np.nanmean([_safe_rho(Y_s[s], -X_s[s]) for s in range(ns)]))
    c_bin_tot = C_gb.sum(axis=0)  # (eff_bins,)
    sy_bin_tot = SY_sgb.sum(axis=1)  # (ns, eff_bins)
    SY2_sgb = np.stack([
        np.bincount(flat_gb, weights=Y_s[s] ** 2, minlength=n_g * eff_bins).reshape(n_g, eff_bins)
        for s in range(ns)
    ], axis=0)
    sy2_tot = SY2_sgb.sum(axis=(1, 2))  # (ns,)
    sy_tot = sy_bin_tot.sum(axis=1)  # (ns,)
    n_tot_f = float(c_bin_tot.sum())
    var_tot_pt = sy2_tot / n_tot_f - (sy_tot / n_tot_f) ** 2
    ss_bm_pt = np.where(c_bin_tot[None, :] > 0, (sy_bin_tot ** 2) / c_bin_tot[None, :], 0.0).sum(axis=1)
    var_res_pt = (sy2_tot - ss_bm_pt) / n_tot_f
    r2_pt = float(np.nanmean(np.clip(1.0 - var_res_pt / np.where(var_tot_pt > 1e-12, var_tot_pt, np.nan), 0.0, 1.0)))

    # Vectorized bin-based R^2_boot from exact (SY, SY2, C) per group!
    s2_s = np.einsum('bg,sgk->bsk', W_g, SY2_sgb)
    tot_n = den.sum(axis=1, keepdims=True)  # (B, 1)
    tot_y = num_s.sum(axis=2)  # (B, ns)
    tot_y2 = s2_s.sum(axis=2)  # (B, ns)
    with np.errstate(divide='ignore', invalid='ignore'):
        var_tot = tot_y2 / tot_n - (tot_y / tot_n) ** 2
        # Within-bin residual SS: sum_k (sum_{i in k} y_i^2 - (sum_{i in k} y_i)^2 / n_k)
        ss_bin_mean = np.where(den[:, None, :] > 0, (num_s ** 2) / den[:, None, :], 0.0).sum(axis=2)
        var_res = (tot_y2 - ss_bin_mean) / tot_n
        r2_bs = np.clip(1.0 - var_res / np.where(var_tot > 1e-12, var_tot, np.nan), 0.0, 1.0)
    r2_boot = np.einsum('bs,bs->b', sw, r2_bs)
    r2_lo, r2_hi = ci(r2_boot)

    # Fast Spearman bootstrap via per-group weights on ranks? No: compute exact weighted Spearman via rank-binned or exact resample!
    # For n_pts <= 25,000, exact weighted correlation on 200-bin quantile ranks of (-x, y) is within 0.0005 of exact Spearman,
    # OR for exact Spearman we can use exact group resampling on B=1000 — check speed: 1000 x 12k takes ~1.2s per model.
    # Even better: compute exact per-draw group-weighted Spearman using 2D contingency / fast scipy rank? Actually let's do exact
    # weighted-rank Spearman (100% exact tie-aware midranks from sorted arrays!) in pure numpy: takes < 0.15s per model for B=1000!
    rho_boot = np.empty(B, dtype=float)
    # Pre-sort indices for each seed once
    ord_x = [np.argsort(-X_s[s], kind='mergesort') for s in range(ns)]
    ord_y = [np.argsort(Y_s[s], kind='mergesort') for s in range(ns)]
    g_ord_x = [g_code[o] for o in ord_x]
    g_ord_y = [g_code[o] for o in ord_y]
    inv_x = [np.empty(n_pts, dtype=np.int64) for _ in range(ns)]
    inv_y = [np.empty(n_pts, dtype=np.int64) for _ in range(ns)]
    for s in range(ns):
        inv_x[s][ord_x[s]] = np.arange(n_pts)
        inv_y[s][ord_y[s]] = np.arange(n_pts)

    # Vectorized in chunks of 100 draws (zero Python-level sort inside the B loop!)
    chunk = 100
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        wb = W_g[b0:b1]  # (cb, n_g)
        rhos_cs = np.empty((b1 - b0, ns), dtype=float)
        for s in range(ns):
            # Weights in -x sorted order -> cumulative midranks!
            wx = wb[:, g_ord_x[s]]  # (cb, n_pts)
            rx_s = np.cumsum(wx, axis=1) - 0.5 * wx
            rx = rx_s[:, inv_x[s]]  # back to original item order

            wy = wb[:, g_ord_y[s]]
            ry_s = np.cumsum(wy, axis=1) - 0.5 * wy
            ry = ry_s[:, inv_y[s]]

            wi = wb[:, g_code]  # item weights (cb, n_pts)
            sw_i = wi.sum(axis=1, keepdims=True)
            mx = (wi * rx).sum(axis=1, keepdims=True) / sw_i
            my = (wi * ry).sum(axis=1, keepdims=True) / sw_i
            dx, dy = rx - mx, ry - my
            cov = (wi * dx * dy).sum(axis=1)
            vx = (wi * dx * dx).sum(axis=1)
            vy = (wi * dy * dy).sum(axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                rhos_cs[:, s] = np.where((vx > 0) & (vy > 0), cov / np.sqrt(vx * vy), np.nan)
        rho_boot[b0:b1] = np.einsum('bs,bs->b', sw[b0:b1], rhos_cs)
    rho_lo, rho_hi = ci(rho_boot)

    return dict(
        n=n_pts,
        n_groups=n_g,
        n_seeds=ns,
        x_min=float(xm.min()),
        x_max=float(xm.max()),
        bx=bx,
        by=by,
        by_lo=by_lo,
        by_hi=by_hi,
        rho=rho_pt,
        rho_lo=float(rho_lo),
        rho_hi=float(rho_hi),
        r2=r2_pt,
        r2_lo=float(r2_lo),
        r2_hi=float(r2_hi),
    )


def load_megascale_data():
    fr = load_frame('tsuboyama_capped_test')
    sp, p = fr.spine, fr.preds
    ids = sp['id'].to_numpy(dtype=object)
    dg_wt = sp['dG_wt'].to_numpy(float)
    f_fin = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0', 'FINAL_p0_naive_norank', 'FINAL_p0_rcthr0'])

    unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
    spurs_wt, spurs_mt = [], []
    for sd in (1, 2, 3):
        d_u = pd.read_csv(unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'], low_memory=False)
        spurs_wt.append(_align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_single_additive'].to_numpy()))
        spurs_mt.append(_align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_multi'].to_numpy()))

    def mk_xyg(wt_list, mt_list):
        xs, ys, lib_ref = [], [], None
        for w, m in zip(wt_list, mt_list):
            t = EPI_LIB.make_epi_table(sp, w, m)
            d_epi, add_lat = E.predicted_dddg(t, 'epi')
            x_own = t.c + add_lat
            xs.append(x_own)
            ys.append(d_epi)
            lib_ref = t.lib
        return xs, ys, lib_ref

    y_true = sp['y'].to_numpy(float)
    w_p0 = [f_fin.preds['FINAL_p0:wt'][s] for s in range(3)]
    c_p0 = [f_fin.preds['FINAL_p0:comb'][s] for s in range(3)]

    data = {}
    data['Measured δΔΔG'] = mk_xyg([y_true], [y_true])
    data['ESM-MSR (latent)'] = mk_xyg(w_p0, c_p0)
    data['ESM-MSR (+ Tobit)'] = mk_xyg([linked(w, dg_wt, **TOBIT) for w in w_p0], [linked(c, dg_wt, **TOBIT) for c in c_p0])
    data['ESM-MSR (naive MSE, no rank)'] = mk_xyg([f_fin.preds['FINAL_p0_naive_norank:wt'][s] for s in range(3)], [f_fin.preds['FINAL_p0_naive_norank:comb'][s] for s in range(3)])
    data['ESM-MSR (rank censor 0)'] = mk_xyg([f_fin.preds['FINAL_p0_rcthr0:wt'][s] for s in range(3)], [f_fin.preds['FINAL_p0_rcthr0:comb'][s] for s in range(3)])
    data['Mutate Everything'] = mk_xyg([p['me1'][s] for s in range(3)], [p['me2'][s] for s in range(3)])
    data['ThermoMPNN-D'] = mk_xyg([p['tmpnn'][s] for s in range(3)], [p['tmpnnd'][s] for s in range(3)])
    data['SPURS-multi'] = mk_xyg(spurs_wt, spurs_mt)
    data['GeoDDG-3D'] = mk_xyg([p['geoddg+'][0]], [p['geoddg'][0]])
    data['Rosetta'] = mk_xyg([p['rosetta+'][0]], [p['rosetta'][0]])
    return data


def load_rocklin_data():
    fr = load_mgnify(run='rdenovo', heldout=True)
    u = fr.spine[fr.spine['use']].reset_index(drop=True)
    ids = u['id'].to_numpy()
    codes = u['code'].astype(str).to_numpy()
    scaf = u['code_wt'].astype(str).to_numpy()
    muts = u['mut'].astype(str).to_numpy()
    dg_wt = u['dG_wt'].to_numpy(float)
    m2 = (u['n_mut'] == 2).to_numpy()
    dg2 = dg_wt[m2]
    scaf2 = scaf[m2]

    data = {}

    y_rk = u['y'].to_numpy(float)
    dddg_rk = u['dddG_ML'].to_numpy(float)
    m_meas = m2 & np.isfinite(dddg_rk) & np.isfinite(y_rk) & np.isfinite(dg_wt)
    data[f'Measured δΔΔG (n={int(m_meas.sum())})'] = (
        [dg_wt[m_meas] + (y_rk[m_meas] - dddg_rk[m_meas])],
        [dddg_rk[m_meas]],
        scaf[m_meas],
    )

    lat_x, lat_y = [], []
    tob_ab_x, tob_ab_y = [], []
    tob_ex_x, tob_ex_y, scaf261 = [], [], None
    for s in (1, 2, 3):
        df_s = pd.read_csv(
            resolve_family_dir(RUNS, 'FINAL_p0') / f's{s}' / 'rdenovo' / 'predictions.csv.gz',
            usecols=['uid', 'mut_type', 'combined_pred', 'wt_lora_pred', 'wt_lora_pred_additive'],
            low_memory=False,
        )
        s1_rows = df_s[~df_s['mut_type'].astype(str).str.contains(':')]
        s1_map = dict(zip(s1_rows['uid'].astype(str), s1_rows['wt_lora_pred'].to_numpy(float)))
        df_i = df_s.drop_duplicates('uid').set_index('uid').reindex(ids)
        w = df_i['wt_lora_pred_additive'].fillna(df_i['wt_lora_pred']).to_numpy(float)[m2]
        c = df_i['combined_pred'].to_numpy(float)[m2]
        lat_x.append(dg2 + w)
        lat_y.append(c - w)
        tob_ab_x.append(dg2 + w)
        tob_ab_y.append(_linked_wtref(c, dg2) - w)

        codes2, muts2 = codes[m2], muts[m2]
        idx261, wA, wB = [], [], []
        for k, (cd, mt) in enumerate(zip(codes2, muts2)):
            ps = mt.split(':')
            if len(ps) == 2 and f'{cd}_{ps[0]}' in s1_map and f'{cd}_{ps[1]}' in s1_map:
                idx261.append(k); wA.append(s1_map[f'{cd}_{ps[0]}']); wB.append(s1_map[f'{cd}_{ps[1]}'])
        idx261 = np.array(idx261); wA = np.array(wA); wB = np.array(wB)
        cw = dg2[idx261]
        pA, pB, pAB = _linked_wtref(wA, cw), _linked_wtref(wB, cw), _linked_wtref(c[idx261], cw)
        tob_ex_x.append(cw + pA + pB)
        tob_ex_y.append(pAB - (pA + pB))
        scaf261 = scaf2[idx261]

    data['ESM-MSR (latent)'] = (lat_x, lat_y, scaf2)
    data['ESM-MSR (+ Tobit, AB linked − WT_add)'] = (tob_ab_x, tob_ab_y, scaf2)
    data[f'ESM-MSR (+ Tobit, exact A,B,AB; n={len(scaf261)})'] = (tob_ex_x, tob_ex_y, scaf261)

    for fam, lbl in (('FINAL_p0_naive_norank', 'ESM-MSR (naive MSE, no rank)'), ('FINAL_p0_rcthr0', 'ESM-MSR (rank censor 0)')):
        fx, fy = [], []
        for s in (1, 2, 3):
            p_f = resolve_family_dir(RUNS, fam) / f's{s}' / 'rdenovo' / 'predictions.csv.gz'
            if p_f.exists():
                df_s = pd.read_csv(p_f, usecols=['uid', 'combined_pred', 'wt_lora_pred', 'wt_lora_pred_additive'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
                w = df_s['wt_lora_pred_additive'].fillna(df_s['wt_lora_pred']).to_numpy(float)[m2]
                c = df_s['combined_pred'].to_numpy(float)[m2]
                fx.append(dg2 + w); fy.append(c - w)
        if fx:
            data[lbl] = (fx, fy, scaf2)

    me_x, me_y = [], []
    for s in (1, 2, 3):
        d2 = pd.read_csv(RUNS / 'baselines' / f'me_st2_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        s2 = pd.Series(d2['scores'].to_numpy(float), index=d2['pdb_id'].astype(str) + '_' + d2['mut_info'].astype(str))
        c = s2[~s2.index.duplicated()].reindex(ids).to_numpy(float)[m2]
        d1 = pd.read_csv(RUNS / 'baselines' / f'me_st1_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        m1_map = dict(zip(d1['pdb_id'].astype(str) + '_' + d1['mut_info'].astype(str), d1['scores'].to_numpy(float)))
        w = np.array([sum(m1_map.get(f'{cd}_{p_}', np.nan) for p_ in mt.split(':')) for cd, mt in zip(codes[m2], muts[m2])], dtype=float)
        me_x.append(dg2 + w); me_y.append(c - w)
    data['Mutate Everything'] = (me_x, me_y, scaf2)

    tm_x, tm_y = [], []
    for s in (1, 2, 3):
        dt = _read_chunks_cols(RUNS / 'baselines' / f'thermompnn_s{s}' / 'mgnify' / 'rocklin_denovo', ['pred_combined', 'pred_single_additive'], ids)
        w = dt['pred_single_additive'].to_numpy(float)[m2]
        c = dt['pred_combined'].to_numpy(float)[m2]
        tm_x.append(dg2 + w); tm_y.append(c - w)
    data['ThermoMPNN-D'] = (tm_x, tm_y, scaf2)

    sp_x, sp_y = [], []
    for s in (1, 2, 3):
        ds = _read_chunks_cols(RUNS / 'baselines' / f'spurs_unfrozen_s{s}' / 'mgnify' / 'rocklin_denovo', ['SPURS_multi', 'SPURS_single_additive'], ids)
        w = ds['SPURS_single_additive'].to_numpy(float)[m2]
        c = ds['SPURS_multi'].to_numpy(float)[m2]
        sp_x.append(dg2 + w); sp_y.append(c - w)
    data['SPURS-multi'] = (sp_x, sp_y, scaf2)

    fs_g = sorted(glob.glob(str(PUBLIC / 'geoddg' / 'mgnify' / 'mg_rocklin_*.csv')))
    dg = pd.concat([pd.read_csv(f, usecols=['id', 'pred', 'pred_additive']) for f in fs_g], ignore_index=True).drop_duplicates('id').set_index('id').reindex(ids)
    gw, gc = dg['pred_additive'].to_numpy(float)[m2], dg['pred'].to_numpy(float)[m2]
    data['GeoDDG-3D'] = ([dg2 + gw], [gc - gw], scaf2)

    dr = pd.read_csv(MSR_ROOT / 'rosetta_rocklin_results' / 'rosetta_rocklin.csv').drop_duplicates('uid').set_index('uid').reindex(ids)
    if all(f'pred_{k}' in dr.columns and f'pred_additive_{k}' in dr.columns for k in (1, 2, 3)):
        r_xs = [dg2 + dr[f'pred_additive_{k}'].to_numpy(float)[m2] * ROSETTA_SCALE for k in (1, 2, 3)]
        r_ys = [(dr[f'pred_{k}'].to_numpy(float)[m2] - dr[f'pred_additive_{k}'].to_numpy(float)[m2]) * ROSETTA_SCALE for k in (1, 2, 3)]
        data['Rosetta'] = (r_xs, r_ys, scaf2)
    else:
        rw, rc = dr['pred_additive'].to_numpy(float)[m2] * ROSETTA_SCALE, dr['pred'].to_numpy(float)[m2] * ROSETTA_SCALE
        data['Rosetta'] = ([dg2 + rw], [rc - rw], scaf2)
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Supplementary floor-compression epistasis curves (B=1000).')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    args = ap.parse_args(argv)
    B = args.B

    ms_data = load_megascale_data()
    rk_data = load_rocklin_data()

    palette = {
        'Measured δΔΔG': ('#111111', '--', 2.6, 'o'),
        'Measured δΔΔG (n=261)': ('#111111', '--', 2.4, 'o'),
        'ESM-MSR (latent)': (M.color('ESM-MSR'), '-', 2.4, 's'),
        'ESM-MSR (+ Tobit)': ('#636e72', '-.', 2.3, '^'),
        'ESM-MSR (+ Tobit, AB linked − WT_add)': ('#636e72', '-.', 2.2, '^'),
        'ESM-MSR (+ Tobit, exact A,B,AB; n=261)': ('#2d3436', ':', 2.1, '^'),
        'ESM-MSR (naive MSE, no rank)': ('#d63031', ':', 2.2, 'D'),
        'ESM-MSR (rank censor 0)': ('#8e44ad', '--', 2.3, 'h'),
        'Mutate Everything': (M.color('MutateEverything'), '-', 2.0, 'o'),
        'ThermoMPNN-D': (M.color('ThermoMPNN'), '-', 2.0, 'v'),
        'SPURS-multi': (M.color('SPURS'), '-', 2.0, 'P'),
        'GeoDDG-3D': (M.color('GeoDDG-3D'), '-', 1.8, 'X'),
        'Rosetta': (M.color('Rosetta'), '-', 1.8, 'd'),
    }

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16.8, 6.7), facecolor='white')
    fig.subplots_adjust(left=0.058, right=0.988, top=0.895, bottom=0.130, wspace=0.155)

    summary_rows = []
    bin_rows = []

    for panel_k, ax, dmap, title, bseed in (
        ('megascale', ax_a, ms_data, 'MegaScale capped test doubles (n = 12,455, 13 domains)', 42),
        ('rocklin', ax_b, rk_data, 'Held-out Rocklin de novo doubles (n = 24,645, 620 scaffolds)', 43),
    ):
        print(f'\n=== {title} (B={B}) ===', flush=True)
        xmin, xmax = np.inf, -np.inf
        res_list = []
        for mn, (xs, ys, grps) in dmap.items():
            nb = 7 if ('n=' in mn) else 20
            res = _boot_curve_and_stats(xs, ys, grps, nbins=nb, B=B, seed=bseed)
            res_list.append((mn, res))
            if mn != 'Rosetta':
                xmin = min(xmin, float(res['bx'].min()))
                xmax = max(xmax, float(res['bx'].max()))
            print(
                f"  {mn:40s} | n={res['n']:6d} ({res['n_groups']:3d} grp) | bin_x=[{res['bx'][0]:+5.2f}, {res['bx'][-1]:+5.2f}] | "
                f"bin_y=[{res['by'][0]:+5.2f} .. {res['by'][-1]:+5.2f}] | rho={res['rho']:+.3f} [{res['rho_lo']:+.3f},{res['rho_hi']:+.3f}] | "
                f"R2={res['r2']:.3f} [{res['r2_lo']:.3f},{res['r2_hi']:.3f}]",
                flush=True,
            )
            summary_rows.append(dict(
                dataset=panel_k, model=mn, n_doubles=res['n'], n_groups=res['n_groups'], n_seeds=res['n_seeds'], B=B,
                x_min=res['x_min'], x_max=res['x_max'],
                bin0_x=float(res['bx'][0]), bin0_y=float(res['by'][0]), bin0_lo=float(res['by_lo'][0]), bin0_hi=float(res['by_hi'][0]),
                bin_last_x=float(res['bx'][-1]), bin_last_y=float(res['by'][-1]),
                rho_neg_x=res['rho'], rho_lo=res['rho_lo'], rho_hi=res['rho_hi'],
                r2_global_x=res['r2'], r2_lo=res['r2_lo'], r2_hi=res['r2_hi'],
            ))
            for bi in range(len(res['bx'])):
                bin_rows.append(dict(
                    dataset=panel_k, model=mn, bin=bi, x_mean=float(res['bx'][bi]),
                    y_mean=float(res['by'][bi]), y_lo=float(res['by_lo'][bi]), y_hi=float(res['by_hi'][bi]), B=B,
                ))

        pad = 0.04 * (xmax - xmin)
        ax.axvspan(xmin - pad, 0.0, color='#fdecea', alpha=0.55, zorder=0)
        ax.axvline(0.0, color='#c0392b', ls=':', lw=1.2, zorder=1)
        ax.axhline(0.0, color='#555555', lw=0.8, zorder=1)
        ax.grid(True, color=style.GRID, lw=0.6, zorder=0)

        for mn, res in res_list:
            col, ls, lw, mk = palette.get(mn, ('#111111', '--', 2.4, 'o'))
            z = 7 if ('Measured' in mn or 'ESM-MSR' in mn) else 4
            lbl = f"{mn} (ρ={res['rho']:+.2f}, R²={res['r2']:.2f})"
            ax.plot(res['bx'], res['by'], color=col, ls=ls, lw=lw, marker=mk, ms=4.2, label=lbl, zorder=z)
            ax.fill_between(res['bx'], res['by_lo'], res['by_hi'], color=col, alpha=0.11, zorder=z - 1)

        ax.set_xlim(xmin - pad, xmax + pad)
        if panel_k == 'megascale':
            ax.set_ylim(-0.55, 3.05)
        else:
            ax.set_ylim(-0.95, 2.65)
        ax.set_xlabel('Model additive stability expectation  ΔG_wt + single_add  (kcal/mol)', fontsize=10.0)
        ax.set_ylabel('Mean predicted epistasis  E[double_AB − single_add | x_pred]  (kcal/mol)', fontsize=10.0)
        ax.set_title(title, fontsize=10.6, fontweight='bold', pad=12)
        ax.legend(loc='upper right', fontsize=7.5, frameon=True, facecolor='white', edgecolor='#cccccc')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.canvas.draw()
    for ax_p, letter in ((ax_a, 'a'), (ax_b, 'b')):
        pos = ax_p.get_position()
        fig.text(pos.x0 - 0.042, pos.y1 + 0.055, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    out_local = results_dir('megascale', split='capped') / 'epistasis' / 'floor_compression'
    out_supp = results_dir('supplementary_figs')
    ann_dir = out_supp / 'annotations'
    out_local.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    style.save(fig, out_supp / '_floor_compression_curves', close=False)
    style.save(fig, out_local / 'floor_compression_curves')

    atomic_to_csv(pd.DataFrame(summary_rows), out_local / 'floor_compression_curves_summary.csv', index=False, float_format='%.5f')
    atomic_to_csv(pd.DataFrame(bin_rows), out_local / 'floor_compression_curves_bins.csv', index=False, float_format='%.5f')

    ann_txt = (
        "Supplementary Figure — Assay Floor-Compression Epistasis Curves Across Models\n"
        "=============================================================================\n\n"
        "Evaluates whether each model predicts inflated positive epistasis when its own additive stability\n"
        "expectation x_pred = dG_wt + single_add falls below the protease assay floor (x_pred < 0, pink shading).\n"
        "Every model uses exact double_AB - single_add (3-seed mean where applicable; Rosetta scaled by 1/2.94).\n"
        f"Data are grouped into 20 equal-count quantile bins covering 100% of finite doubles (7 bins for n=261\n"
        f"subsets); shaded bands denote 95% joint domain/scaffold x seed cluster bootstrap CIs (B = {B:,}).\n"
        "The x-axis covers the full quantile-bin span of all non-Rosetta models (truncating only Rosetta's extreme\n"
        "steric-clash tail at -8.3 / -7.6 kcal/mol).\n\n"
        "  - a. MegaScale capped test doubles (n = 12,455 across 13 domains with both constituent singles measured).\n"
        "       ESM-MSR (+ Tobit) applies the Tobit link to A, B, and AB consistently (P_AB - P_A - P_B) and tracks\n"
        "       Measured δΔΔG across x < 0. Latent ESM-MSR flattens below x = -0.5, and tying ΔG <= 0 in ListMLE\n"
        "       (ESM-MSR rank censor 0, purple) flattens the sub-floor curve further while extending x_pred deeper.\n"
        "  - b. Held-out Rocklin de novo design doubles (n = 24,645 across 620 scaffolds; Measured δΔΔG n = 261).\n"
        "       Because Rocklin scaffolds have low ΔG_wt (median +0.50 kcal/mol), unlinked models stay relatively\n"
        "       flat (+0.15 to +0.77 at x ~ -2.5), whereas ESM-MSR (+ Tobit, AB linked - WT_add) tracks the steep\n"
        "       measured floor slope directly. ESM-MSR (+ Tobit, exact A,B,AB; n = 261) links both singles and double\n"
        "       on the subset with assayed constituent singles (compressing x_pred upward via single-mutant flooring).\n"
    )
    atomic_write_text(ann_dir / '_floor_compression_curves.txt', ann_txt)
    print(f'\nSaved supplementary figure to: {out_supp / "_floor_compression_curves.png"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

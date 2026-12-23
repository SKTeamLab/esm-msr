#!/usr/bin/env python3
"""Supplementary Figure — ESM-MSR ablation epistasis-vs-additivity 25-bin smoothers (2 x 4 kcal/mol grid).

Organizes measured ground truth alongside 7 calibrated physical (kcal/mol)
ESM-MSR variants and ablations on Homology-Restricted MegaScale test doubles
(n = 12,455 across 13 domains):

  Row 1 (Ground truth, loss & link):
    a. Measured ground truth (ΔΔG_A + ΔΔG_B vs δΔΔG)
    b. ESM-MSR (default Tobit (-0.14, 0.5) + ListMLE, unlinked latent)
    c. ESM-MSR (Tobit-linked)
    d. Naive MSE (no rank)

  Row 2 (Tobit floor, sharing & pair supervision):
    e. Tobit floor (-1, 1)
    f. Tobit floor (0.5, 1), τ = 0.5
    g. Shared WT/MT LoRA
    h. No pair loss

All 8 panels share identical kcal/mol axes, plot both the 25-quantile-bin
piecewise-linear smoother (with 95% joint domain x seed bootstrap CI) and the
all-doubles OLS linear fit, and overlay the reference ESM-MSR 25-bin smoother
on all comparison panels (a, c–h) with an explicit legend below y = 0 in every panel.

Outputs:
  - analysis/results/00_supplementary_figs/_epistasis_smoother_ablations.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_epistasis_smoother_ablations.txt
  - analysis/results/00_supplementary_figs/source_data/_epistasis_smoother_ablations_{bins,summary}.csv

Usage:
    CUDA_VISIBLE_DEVICES="" MSR_ROOT=/path/to/msr_root \
      PYTHONPATH=src:analysis:. python -u analysis/scripts/build_epistasis_smoother_ablations_si.py --B 1000
"""
from __future__ import annotations

import argparse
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

from esm_msr import epi_metrics as E  # noqa: E402
from msr_analysis import epistasis as EPI_LIB, style, tobit as TOB  # noqa: E402
from msr_analysis.boot import ci  # noqa: E402
from msr_analysis.data import load_frame  # noqa: E402
from msr_analysis.final_runs import load_final_frame  # noqa: E402
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir  # noqa: E402
from pipelines import p06_epistasis_hierarchy as p06  # noqa: E402


# (panel_key, display_title, group_label, unit_label, color)
ABLATION_SPECS: list[tuple[str, str, str, str, str]] = [
    # Row 1: Ground truth, loss & link
    ('measured', 'Measured ground truth', 'Ground truth & loss/link', 'kcal/mol', '#111111'),
    ('esm_msr', 'ESM-MSR', 'Ground truth & loss/link', 'kcal/mol', '#111111'),
    ('esm_msr_linked', 'ESM-MSR (Tobit-linked)', 'Ground truth & loss/link', 'kcal/mol', '#1d4ed8'),
    ('naive_norank', 'Naive MSE (no rank)', 'Ground truth & loss/link', 'kcal/mol', '#dc2626'),
    # Row 2: Tobit floor, sharing & pair supervision
    ('deepfloor', 'Tobit floor (−1, 1)', 'Floor, sharing & pair loss', 'kcal/mol', '#059669'),
    ('tobit05', 'Tobit floor (0.5, 1), τ = 0.5', 'Floor, sharing & pair loss', 'kcal/mol', '#0284c7'),
    ('shared', 'Shared WT/MT LoRA', 'Floor, sharing & pair loss', 'kcal/mol', '#be185d'),
    ('pw0', 'No pair loss', 'Floor, sharing & pair loss', 'kcal/mol', '#d97706'),
]

_KEY_TO_FAM: dict[str, str] = {
    'esm_msr': 'FINAL_p0',
    'naive_norank': 'FINAL_p0_naive_norank',
    'deepfloor': 'FINAL_p0_deepfloor',
    'tobit05': 'FINAL_p0_tobit05',
    'shared': 'FINAL_p0_shared',
    'pw0': 'FINAL_p0_pw0',
}


def _smooth_knots(x: np.ndarray, v: np.ndarray, nbins: int = E.SMOOTH_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (cx, cv) quantile-bin knot coordinates used by ``E.smooth_on``."""
    x, v = np.asarray(x, float), np.asarray(v, float)
    ok = np.isfinite(x) & np.isfinite(v)
    if ok.sum() < 2 * nbins:
        nbins = max(1, int(ok.sum()) // 2)
    qs = np.quantile(x[ok], np.linspace(0.0, 1.0, nbins + 1))
    idx = np.clip(np.searchsorted(qs, x[ok], side='right') - 1, 0, nbins - 1)
    cx = np.array([x[ok][idx == k].mean() for k in range(nbins) if (idx == k).any()])
    cv = np.array([v[ok][idx == k].mean() for k in range(nbins) if (idx == k).any()])
    o = np.argsort(cx)
    return cx[o], cv[o]


def _ols_slope_boot(
    X_s: np.ndarray,
    Y_s: np.ndarray,
    g_code: np.ndarray,
    W_g: np.ndarray,
    sw: np.ndarray,
    sub_mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Joint group x seed bootstrap for dimensionless linear OLS slope of Y on X."""
    n_g = int(g_code.max()) + 1
    ns, n_pts = X_s.shape
    mask = np.ones(n_pts, dtype=bool) if sub_mask is None else np.asarray(sub_mask, dtype=bool)
    Xs, Ys, gc = X_s[:, mask], Y_s[:, mask], g_code[mask]

    point_slopes = np.array([
        float(np.polyfit(Xs[s], Ys[s], 1)[0]) if np.std(Xs[s]) > 1e-12 else 0.0
        for s in range(ns)
    ], dtype=float)
    point = float(np.mean(point_slopes))

    C_g = np.bincount(gc, minlength=n_g).astype(np.float64)
    SX = np.stack([np.bincount(gc, weights=Xs[s], minlength=n_g) for s in range(ns)], axis=0)
    SY = np.stack([np.bincount(gc, weights=Ys[s], minlength=n_g) for s in range(ns)], axis=0)
    SXX = np.stack([np.bincount(gc, weights=Xs[s] ** 2, minlength=n_g) for s in range(ns)], axis=0)
    SXY = np.stack([np.bincount(gc, weights=Xs[s] * Ys[s], minlength=n_g) for s in range(ns)], axis=0)

    n_b = W_g @ C_g
    sx_bs = np.einsum('bg,sg->bs', W_g, SX)
    sy_bs = np.einsum('bg,sg->bs', W_g, SY)
    sxx_bs = np.einsum('bg,sg->bs', W_g, SXX)
    sxy_bs = np.einsum('bg,sg->bs', W_g, SXY)

    with np.errstate(divide='ignore', invalid='ignore'):
        cov_xy = sxy_bs - (sx_bs * sy_bs) / n_b[:, None]
        var_x = sxx_bs - (sx_bs ** 2) / n_b[:, None]
        slp_bs = np.where(var_x > 1e-12, cov_xy / var_x, np.nan)
    slp_boot = np.einsum('bs,bs->b', sw, slp_bs)
    lo, hi = ci(slp_boot)
    return point, float(lo), float(hi)


def _boot_arm(
    x_seeds: list[np.ndarray],
    y_seeds: list[np.ndarray],
    groups: np.ndarray,
    add_meas: np.ndarray,
    *,
    mt_seeds: list[np.ndarray] | None = None,
    nbins: int = E.SMOOTH_BINS,
    B: int = 1000,
    seed: int = 301,
) -> dict:
    """Compute exact 25-bin curve, R^2, global rho, OLS slopes, and dynamic range with B bootstrap draws."""
    ns = len(x_seeds)
    X_s = np.asarray(x_seeds, dtype=float)
    Y_s = np.asarray(y_seeds, dtype=float)
    xm = np.nanmean(X_s, axis=0)
    ym = np.nanmean(Y_s, axis=0)
    ok = np.isfinite(xm) & np.isfinite(ym) & np.all(np.isfinite(X_s), axis=0) & np.all(np.isfinite(Y_s), axis=0)

    X_s, Y_s = X_s[:, ok], Y_s[:, ok]
    xm, ym = xm[ok], ym[ok]
    am = np.asarray(add_meas, dtype=float)[ok]
    g_code, g_uniq = pd.factorize(groups[ok])
    g_code = g_code.astype(np.int64)
    n_g = len(g_uniq)
    n_pts = len(xm)

    qs = np.quantile(xm, np.linspace(0.0, 1.0, nbins + 1))
    bin_id = np.clip(np.searchsorted(qs, xm, side='right') - 1, 0, nbins - 1)
    bx = np.array([float(xm[bin_id == bi].mean()) for bi in range(nbins)])
    by_s = np.array([[float(Y_s[s, bin_id == bi].mean()) for bi in range(nbins)] for s in range(ns)])
    by = by_s.mean(axis=0)
    o = np.argsort(bx)
    bx, by = bx[o], by[o]

    dom_knots: list[tuple[np.ndarray, np.ndarray]] = []
    for gi in range(n_g):
        sel_g = g_code == gi
        n_gi = int(sel_g.sum())
        if n_gi >= 3:
            nb_g = EPI_LIB.per_domain_smooth_nbins(n_gi)
            dom_knots.append(_smooth_knots(xm[sel_g], ym[sel_g], nbins=nb_g))

    seed_knots: list[tuple[np.ndarray, np.ndarray]] = []
    seed_rhos, seed_bin_rhos, seed_r2s, seed_r2_pds, seed_mt_slps = [], [], [], [], []
    C_g_arr = np.bincount(g_code, minlength=n_g).astype(np.float64)
    SY_sg_arr = np.zeros((ns, n_g), dtype=np.float64)
    SY2_sg_arr = np.zeros((ns, n_g), dtype=np.float64)
    SR2_pd_sg_arr = np.zeros((ns, n_g), dtype=np.float64)
    for s in range(ns):
        cx_s, cv_s = _smooth_knots(X_s[s], Y_s[s], nbins=nbins)
        seed_knots.append((cx_s, cv_s))
        sm_s = E.smooth_on(X_s[s], Y_s[s], nbins=nbins)
        r_pd_s = np.empty(n_pts, dtype=float)
        for gi in range(n_g):
            sel_g = g_code == gi
            nb_g = EPI_LIB.per_domain_smooth_nbins(int(sel_g.sum()))
            r_pd_s[sel_g] = Y_s[s, sel_g] - E.smooth_on(X_s[s, sel_g], Y_s[s, sel_g], nbins=nb_g)
            SY_sg_arr[s, gi] = float(Y_s[s, sel_g].sum())
            SY2_sg_arr[s, gi] = float((Y_s[s, sel_g] ** 2).sum())
            SR2_pd_sg_arr[s, gi] = float((r_pd_s[sel_g] ** 2).sum())
        v_tot = float(np.var(Y_s[s]))
        r2_s = max(0.0, 1.0 - float(np.var(Y_s[s] - sm_s)) / v_tot) if v_tot > 1e-12 else 0.0
        r2_pd_s = max(0.0, 1.0 - float(np.var(r_pd_s)) / v_tot) if v_tot > 1e-12 else 0.0
        rho_s = float(spearmanr(X_s[s], Y_s[s])[0]) if np.ptp(Y_s[s]) > 1e-12 else 0.0
        br_s = float(spearmanr(cx_s, cv_s)[0]) if len(cx_s) >= 3 and np.ptp(cv_s) > 1e-12 else 0.0
        seed_r2s.append(r2_s)
        seed_r2_pds.append(r2_pd_s)
        seed_rhos.append(rho_s)
        seed_bin_rhos.append(br_s)
        if mt_seeds is not None:
            mt_v = np.asarray(mt_seeds[s], dtype=float)[ok]
            seed_mt_slps.append(float(np.polyfit(X_s[s], mt_v, 1)[0]))

    flat_gb = g_code * nbins + bin_id
    C_gb = np.bincount(flat_gb, minlength=n_g * nbins).reshape(n_g, nbins).astype(np.float64)
    SY_sgb = np.stack([
        np.bincount(flat_gb, weights=Y_s[s], minlength=n_g * nbins).reshape(n_g, nbins)
        for s in range(ns)
    ], axis=0)
    SY2_sgb = np.stack([
        np.bincount(flat_gb, weights=Y_s[s] ** 2, minlength=n_g * nbins).reshape(n_g, nbins)
        for s in range(ns)
    ], axis=0)

    rng = np.random.default_rng(seed)
    W_g = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(np.float64)
    sw = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / ns if ns > 1 else np.ones((B, 1), dtype=np.float64)

    den = W_g @ C_gb
    num_s = np.einsum('bg,sgk->bsk', W_g, SY_sgb)
    with np.errstate(divide='ignore', invalid='ignore'):
        means_bsk = np.where(den[:, None, :] > 0, num_s / den[:, None, :], np.nan)
    by_boot = np.einsum('bs,bsk->bk', sw, means_bsk)[:, o]
    by_lo = np.nanpercentile(by_boot, 2.5, axis=0)
    by_hi = np.nanpercentile(by_boot, 97.5, axis=0)

    s2_s = np.einsum('bg,sgk->bsk', W_g, SY2_sgb)
    tot_n = den.sum(axis=1, keepdims=True)
    tot_y = num_s.sum(axis=2)
    tot_y2 = s2_s.sum(axis=2)
    with np.errstate(divide='ignore', invalid='ignore'):
        var_tot = tot_y2 / tot_n - (tot_y / tot_n) ** 2
        ss_bm = np.where(den[:, None, :] > 0, (num_s ** 2) / den[:, None, :], 0.0).sum(axis=2)
        var_res = (tot_y2 - ss_bm) / tot_n
        r2_bs = np.clip(1.0 - var_res / np.where(var_tot > 1e-12, var_tot, np.nan), 0.0, 1.0)
    r2_boot = np.einsum('bs,bs->b', sw, r2_bs)
    r2_lo, r2_hi = ci(r2_boot)

    n_pd_b = (W_g @ C_g_arr)[:, None]
    sy_pd_bs = np.einsum('bg,sg->bs', W_g, SY_sg_arr)
    sy2_pd_bs = np.einsum('bg,sg->bs', W_g, SY2_sg_arr)
    sr2_pd_bs = np.einsum('bg,sg->bs', W_g, SR2_pd_sg_arr)
    with np.errstate(divide='ignore', invalid='ignore'):
        vt_pd = sy2_pd_bs / n_pd_b - (sy_pd_bs / n_pd_b) ** 2
        vr_pd = sr2_pd_bs / n_pd_b
        r2_pd_bs = np.clip(1.0 - vr_pd / np.where(vt_pd > 1e-12, vt_pd, np.nan), 0.0, 1.0)
    r2_pd_boot = np.einsum('bs,bs->b', sw, r2_pd_bs)
    r2_pd_lo, r2_pd_hi = ci(r2_pd_boot)

    slp_all, slp_all_lo, slp_all_hi = _ols_slope_boot(X_s, Y_s, g_code, W_g, sw, sub_mask=None)
    slp_gt1, slp_gt1_lo, slp_gt1_hi = _ols_slope_boot(X_s, Y_s, g_code, W_g, sw, sub_mask=(am > 1.0))
    ols_intercepts = [
        float(np.polyfit(X_s[s], Y_s[s], 1)[1]) if np.std(X_s[s]) > 1e-12 else 0.0
        for s in range(ns)
    ]

    return dict(
        n=n_pts,
        n_groups=n_g,
        n_seeds=ns,
        xm=xm,
        ym=ym,
        bx=bx,
        by=by,
        by_lo=by_lo,
        by_hi=by_hi,
        seed_knots=seed_knots,
        dom_knots=dom_knots,
        rho=float(np.mean(seed_rhos)),
        bin_rho=float(np.mean(seed_bin_rhos)),
        r2=float(np.mean(seed_r2s)),
        r2_lo=float(r2_lo),
        r2_hi=float(r2_hi),
        r2_per_dom=float(np.mean(seed_r2_pds)),
        r2_per_dom_lo=float(r2_pd_lo),
        r2_per_dom_hi=float(r2_pd_hi),
        slope_all=slp_all,
        slope_all_lo=slp_all_lo,
        slope_all_hi=slp_all_hi,
        ols_intercept=float(np.mean(ols_intercepts)),
        slope_gt1=slp_gt1,
        slope_gt1_lo=slp_gt1_lo,
        slope_gt1_hi=slp_gt1_hi,
        mt_slope=float(np.mean(seed_mt_slps)) if seed_mt_slps else float('nan'),
        x_q02=float(np.quantile(xm, 0.02)),
        x_q50=float(np.quantile(xm, 0.50)),
        x_q98=float(np.quantile(xm, 0.98)),
        x_sd=float(np.std(xm)),
    )


def _load_ablation_arms(*, add_dg_wt: bool = False) -> tuple[dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]], np.ndarray, np.ndarray]:
    """Load exact MegaScale test double arrays for all 8 panels plus measured groups and ΔG_add."""
    fr = load_frame('tsuboyama_capped_test', heldout=False)
    sp = fr.spine
    epi_sp = p06._prep_epi_spine(sp)
    dg_wt = sp['dG_wt'].to_numpy(dtype=float)

    fams = sorted(set(_KEY_TO_FAM.values()))
    f_fin = load_final_frame('tsuboyama_capped_test', families=fams)

    t_ref = p06._make_epi_table_fast(epi_sp, f_fin.preds['FINAL_p0:wt'][0], f_fin.preds['FINAL_p0:comb'][0], heads=('epi', 'add'))
    meas_x = t_ref.x.copy()
    meas_lib = t_ref.lib.copy()
    c_wt = t_ref.c.copy()

    def _from_wt_comb(wt_arr: np.ndarray, comb_arr: np.ndarray, mt_arr: np.ndarray | None = None) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]:
        xs, ys, mts = [], [], ([] if mt_arr is not None else None)
        for s in range(comb_arr.shape[0]):
            t = p06._make_epi_table_fast(epi_sp, wt_arr[s], comb_arr[s], heads=('epi', 'add'))
            d_lat, add_lat = E.predicted_dddg(t, 'epi')
            xs.append((add_lat + c_wt).copy() if add_dg_wt else add_lat.copy())
            ys.append(d_lat.copy())
            if mts is not None and mt_arr is not None:
                t_mt = p06._make_epi_table_fast(epi_sp, wt_arr[s], mt_arr[s], heads=('epi', 'add'))
                d_mt, add_mt = E.predicted_dddg(t_mt, 'epi')
                mts.append((add_mt + d_mt).copy())
        return xs, ys, mts

    arms: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]] = {}
    for pkey, *_ in ABLATION_SPECS:
        if pkey == 'measured':
            x_meas = t_ref.x.copy() if add_dg_wt else (t_ref.yA + t_ref.yB).copy()
            arms[pkey] = ([x_meas], [t_ref.dddG.copy()], None)
        elif pkey == 'esm_msr_linked':
            wt_lk = np.stack([TOB.linked(f_fin.preds['FINAL_p0:wt'][s], dg_wt) for s in range(3)])
            cb_lk = np.stack([TOB.linked(f_fin.preds['FINAL_p0:comb'][s], dg_wt) for s in range(3)])
            xs_l, ys_l = [], []
            for s in range(3):
                t = p06._make_epi_table_fast(epi_sp, wt_lk[s], cb_lk[s], heads=('epi', 'add'))
                d_obs, add_obs = E.predicted_dddg(t, 'epi')
                xs_l.append((add_obs + c_wt).copy() if add_dg_wt else add_obs.copy())
                ys_l.append(d_obs.copy())
            arms[pkey] = (xs_l, ys_l, None)
        else:
            fam = _KEY_TO_FAM[pkey]
            arms[pkey] = _from_wt_comb(f_fin.preds[f'{fam}:wt'], f_fin.preds[f'{fam}:comb'], mt_arr=f_fin.preds.get(f'{fam}:mt'))

    return arms, meas_lib, meas_x


def build_epistasis_smoother_ablations(B: int = 1000, *, mode: str = 'ddg') -> Path:
    add_dg_wt = (mode == 'dg')
    arms, groups, add_meas = _load_ablation_arms(add_dg_wt=add_dg_wt)

    results: dict[str, dict] = {}
    for idx, (pkey, *_rest) in enumerate(ABLATION_SPECS):
        xs, ys, mts = arms[pkey]
        results[pkey] = _boot_arm(xs, ys, groups, add_meas, mt_seeds=mts, nbins=E.SMOOTH_BINS, B=B, seed=301 + idx)

    ref_bx, ref_by = results['esm_msr']['bx'], results['esm_msr']['by']

    fig, axes = plt.subplots(2, 4, figsize=(17.6, 8.6), facecolor='white')
    fig.subplots_adjust(left=0.050, right=0.990, top=0.935, bottom=0.082, wspace=0.25, hspace=0.35)

    rng_sc = np.random.default_rng(13)
    xlim = (-4.55, 4.35) if add_dg_wt else (-7.8, 0.95)
    ylim = (-1.20, 3.35)
    ols_color = '#7e22ce'

    bin_rows, sum_rows = [], []

    for idx, (ax, (pkey, ptitle, grp_lbl, unit, col)) in enumerate(zip(axes.ravel(), ABLATION_SPECS)):
        res = results[pkey]
        xm, ym = res['xm'], res['ym']
        bx, by, by_lo, by_hi = res['bx'], res['by'], res['by_lo'], res['by_hi']

        in_win = (xm >= xlim[0]) & (xm <= xlim[1]) & (ym >= ylim[0]) & (ym <= ylim[1])
        win_idx = np.flatnonzero(in_win)
        if len(win_idx) > 4500:
            win_idx = rng_sc.choice(win_idx, size=4500, replace=False)
        ax.scatter(xm[win_idx], ym[win_idx], s=3.4, alpha=0.14, color='#94a3b8', lw=0, rasterized=True, zorder=1)

        ax.axhline(0.0, color='#475569', lw=0.85, ls='-', zorder=2)
        if add_dg_wt:
            ax.axvline(0.0, color='#b91c1c', lw=1.1, ls=':', alpha=0.82, zorder=2.2)

        if add_dg_wt:
            if res['n_seeds'] > 1:
                for cx_s, cv_s in res['seed_knots']:
                    ax.plot(cx_s, cv_s, color=col, lw=0.85, alpha=0.30, zorder=3.5)
            ax.fill_between(bx, by_lo, by_hi, color=col, alpha=0.18, zorder=4.2)
            ax.plot(bx, by, color='white', lw=3.6, alpha=0.84, zorder=4.8)
            smoother_lbl = 'ESM-MSR 25-bin smoother (ref.)' if pkey == 'esm_msr' else '25-bin smoother (95% CI)'
            ax.plot(
                bx, by,
                color=col, lw=2.2, marker='o', ms=3.3, mfc=col, mec='white', mew=0.5, zorder=5,
                label=smoother_lbl,
            )
        else:
            for di, (cx_d, cv_d) in enumerate(res['dom_knots']):
                ax.plot(
                    cx_d, cv_d, color=col, lw=1.05, alpha=0.40, zorder=3.6,
                    label='13 per-dom. smoothers (≤15 bins)' if di == 0 else None,
                )
            ax.fill_between(bx, by_lo, by_hi, color=col, alpha=0.15, zorder=4.2)
            ax.plot(bx, by, color='white', lw=3.4, alpha=0.84, zorder=4.8)
            smoother_lbl = 'ESM-MSR pooled trend (ref.)' if pkey == 'esm_msr' else 'Pooled mean trend (95% CI)'
            ax.plot(
                bx, by,
                color=col, lw=2.1, marker='o', ms=3.0, mfc=col, mec='white', mew=0.5, zorder=5,
                label=smoother_lbl,
            )

        # All-doubles OLS linear fit line spanning the bin-center domain
        x_ols = np.array([bx[0], bx[-1]], dtype=float)
        y_ols = res['slope_all'] * x_ols + res['ols_intercept']
        ax.plot(
            x_ols, y_ols,
            color=ols_color, lw=1.75, ls=':', alpha=0.92, zorder=6,
            label='OLS linear fit (all doubles)',
        )

        if pkey != 'esm_msr':
            ref_lbl = 'ESM-MSR smoother (ref.)' if add_dg_wt else 'ESM-MSR pooled trend (ref.)'
            ax.plot(
                ref_bx, ref_by,
                color='#64748b', lw=1.45, ls='--', alpha=0.85, zorder=3.0,
                label=ref_lbl,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, color=style.GRID, lw=0.55, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=9.2)

        ax.set_title(ptitle, fontsize=10.8, fontweight='bold', color='#0f172a', pad=8)
        if add_dg_wt:
            if pkey == 'measured':
                x_sym = r'$\Delta G_{\mathrm{wt}} + \Delta\Delta G_A + \Delta\Delta G_B$'
            elif pkey == 'esm_msr_linked':
                x_sym = r'$\Delta G_{\mathrm{wt}} + \hat{y}_A + \hat{y}_B$'
            else:
                x_sym = r'$\Delta G_{\mathrm{wt}} + \Delta\Delta\hat{G}_A + \Delta\Delta\hat{G}_B$'
        else:
            if pkey == 'measured':
                x_sym = r'$\Delta\Delta G_A + \Delta\Delta G_B$'
            elif pkey == 'esm_msr_linked':
                x_sym = r'$\hat{y}_A + \hat{y}_B$'
            else:
                x_sym = r'$\Delta\Delta\hat{G}_A + \Delta\Delta\hat{G}_B$'
        ax.set_xlabel(f'{x_sym} ({unit})', fontsize=9.4 if add_dg_wt else 9.6, labelpad=4)
        ax.set_ylabel(rf'$\delta\Delta\Delta G$ ({unit})', fontsize=9.2, labelpad=2)

        ax.legend(
            loc='lower left',
            bbox_to_anchor=(0.015, 0.015),
            fontsize=7.6,
            frameon=True,
            facecolor='white',
            edgecolor='#cbd5e1',
            framealpha=0.94,
            handlelength=2.0,
            handletextpad=0.52,
            labelspacing=0.28,
            borderpad=0.34,
        ).set_zorder(7)

        r2_disp_lbl = f"smoother $R^2$ = {res['r2']:.2f}" if add_dg_wt else f"per-dom. $R^2$ = {res['r2_per_dom']:.2f}"
        ax.text(
            0.96, 0.96,
            f"OLS slp = {res['slope_all']:+.2f} ($\\Delta G_{{\\mathrm{{add}}}} > 1$: {res['slope_gt1']:+.2f})\n"
            f"$\\rho$ = {res['rho']:+.2f} · {r2_disp_lbl}",
            transform=ax.transAxes, ha='right', va='top', fontsize=8.2,
            bbox=dict(boxstyle='round,pad=0.24', fc='white', ec='#cccccc', alpha=0.92),
            zorder=7,
        )

        sum_rows.append(dict(
            panel=chr(ord('a') + idx),
            key=pkey,
            display_title=ptitle,
            group=grp_lbl,
            unit=unit,
            shared_kcal_axis=True,
            n_doubles=res['n'],
            n_domains=res['n_groups'],
            n_seeds=res['n_seeds'],
            B=B,
            rho_x_dddg=res['rho'],
            bin_rho_25=res['bin_rho'],
            r2_per_dom=res['r2_per_dom'],
            r2_per_dom_lo=res['r2_per_dom_lo'],
            r2_per_dom_hi=res['r2_per_dom_hi'],
            r2_25=res['r2'],
            r2_lo=res['r2_lo'],
            r2_hi=res['r2_hi'],
            slope_all=res['slope_all'],
            slope_all_lo=res['slope_all_lo'],
            slope_all_hi=res['slope_all_hi'],
            ols_intercept=res['ols_intercept'],
            slope_gt1=res['slope_gt1'],
            slope_gt1_lo=res['slope_gt1_lo'],
            slope_gt1_hi=res['slope_gt1_hi'],
            mt_slope=res['mt_slope'],
            x_q02=res['x_q02'],
            x_q50=res['x_q50'],
            x_q98=res['x_q98'],
            x_sd=res['x_sd'],
        ))
        for bi in range(len(bx)):
            bin_rows.append(dict(
                panel=chr(ord('a') + idx),
                key=pkey,
                unit=unit,
                bin=bi,
                x_mean=float(bx[bi]),
                y_mean=float(by[bi]),
                y_lo=float(by_lo[bi]),
                y_hi=float(by_hi[bi]),
                B=B,
            ))

    fig.canvas.draw()
    for idx, ax in enumerate(axes.ravel()):
        pos = ax.get_position()
        dx = -0.038 if (idx % 4 == 0) else -0.024
        fig.text(pos.x0 + dx, pos.y1 + 0.036, chr(ord('a') + idx), ha='left', va='top', fontsize=15.0, fontweight='bold')

    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    ann_dir = out_supp / 'annotations'
    src_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    stem = '_epistasis_smoother_ablations_dg' if add_dg_wt else '_epistasis_smoother_ablations'
    out_path = out_supp / stem
    style.save(fig, out_path)
    atomic_to_csv(pd.DataFrame(bin_rows), src_dir / f'{stem}_bins.csv', index=False, float_format='%.5f')
    atomic_to_csv(pd.DataFrame(sum_rows), src_dir / f'{stem}_summary.csv', index=False, float_format='%.5f')

    summary_lines = [
        (
            f"  {r['panel']}. {r['display_title']:24s} ({r['unit']}): "
            f"OLS slp={r['slope_all']:+.3f} (dG_add>1: {r['slope_gt1']:+.3f}), rho={r['rho_x_dddg']:+.3f}, "
            f"per-dom. R2={r['r2_per_dom']:.3f} [{r['r2_per_dom_lo']:.3f},{r['r2_per_dom_hi']:.3f}] "
            f"(global 25-bin R2={r['r2_25']:.3f}), "
            f"x=[{r['x_q02']:+.2f}, {r['x_q50']:+.2f}, {r['x_q98']:+.2f}]"
        )
        for r in sum_rows
    ]
    if add_dg_wt:
        ann_txt = (
            "Supplementary Figure — ESM-MSR Ablations: Epistasis Smoothers Conditioned on ΔG_wt + ΔΔG_A + ΔΔG_B (Legacy +ΔG_wt Formulation)\n"
            "================================================================================================================================\n\n"
            f"Exact global 25-quantile-bin piecewise-linear conditional expectation curves (`esm_msr.epi_metrics.smooth_on`) "
            f"and all-doubles OLS linear fits across all n = 12,455 Homology-Restricted MegaScale test doubles (13 domains; "
            f"B = {B:,} joint domain x 3-seed bootstrap) under the legacy formulation that adds experimental wild-type stability "
            f"ΔG_wt to both measured and predicted additive sums (x = ΔG_wt + ΔΔG_A + ΔΔG_B in kcal/mol):\n"
            "  - Row 1 (a–d): Measured ground truth (ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B), ESM-MSR (default Tobit (-0.14, 0.5) + ListMLE, "
            "unlinked latent), ESM-MSR (Tobit-linked), and Naive MSE (no rank).\n"
            "  - Row 2 (e–h): Tobit floor (-1, 1); Tobit floor (0.5, 1), τ = 0.5; Shared WT/MT LoRA; and No pair loss.\n\n"
            "All 8 panels share identical kcal/mol axes (-4.55 to 4.35 kcal/mol horizontally, -1.20 to 3.35 kcal/mol vertically) "
            "with a red vertical dotted line marking the ΔG = 0 protease unfolding floor. Each panel plots the seed-averaged "
            "25-quantile-bin smoother (bold colored curve with circular markers and 95% CI ribbon; thinner matching lines show "
            "individual seeds), the all-doubles OLS linear fit (purple dotted line; slope reported as 'OLS slp', alongside the "
            "subset OLS slope restricted to measured ΔG_add > 1 kcal/mol), and—on panels a and c–h—the reference ESM-MSR 25-bin "
            "smoother (grey dashed line), with a legend placed below y = 0 in every panel. 'smoother R²' is the fraction of "
            "variance in δΔΔG explained by the legacy global 25-bin smoother.\n\n"
            "Exact ablation summary metrics:\n" + "\n".join(summary_lines) + "\n"
        )
    else:
        ann_txt = (
            "Supplementary Figure — ESM-MSR Ablations: Adaptive Per-Domain Epistasis Smoothers (Calibrated kcal/mol)\n"
            "=======================================================================================================\n\n"
            f"Adaptive per-domain piecewise-linear conditional expectation smoothers (`msr_analysis.epistasis.beyond_per_domain`: "
            f"<=15 quantile bins, >=25 doubles/bin fitted separately inside each of the 13 Homology-Restricted MegaScale test domains; "
            f"n = 12,455 doubles; B = {B:,} joint domain x 3-seed bootstrap) for measured ground truth and 7 calibrated physical (kcal/mol) ESM-MSR variants:\n"
            "  - Row 1 (a–d): Measured ground truth (measured δΔΔG vs measured ΔΔG_A + ΔΔG_B, omitting ΔG_wt to match the "
            "exact model coordinate frame; identical per-domain R² = 0.678 because ΔG_wt is constant within each domain), "
            "ESM-MSR (default Tobit (-0.14, 0.5) + ListMLE, unlinked latent), ESM-MSR (Tobit-linked), and Naive MSE (no rank).\n"
            "  - Row 2 (e–h): Tobit floor (-1, 1); Tobit floor (0.5, 1), τ = 0.5; Shared WT/MT LoRA; and No pair loss.\n\n"
            "All 8 panels share identical kcal/mol axes (-7.8 to 0.95 kcal/mol horizontally, -1.20 to 3.35 kcal/mol vertically). "
            "Each panel plots all 13 individual adaptive per-domain smoothers (thin colored lines), the pooled mean trend "
            "(bold colored curve with circular markers and 95% CI ribbon), the all-doubles OLS linear regression fit "
            "(purple dotted line; slope reported as 'OLS slp', alongside the subset OLS slope restricted to measured "
            "ΔG_add > 1 kcal/mol), and—on panels a and c–h—the reference ESM-MSR pooled trend (grey dashed line), with a "
            "legend placed below y = 0 in every panel. 'per-dom. R²' is the exact fraction of total δΔΔG variance explained "
            "by the 13 adaptive per-domain smoothers (matching Main Fig. 2e).\n\n"
            "Exact ablation summary metrics:\n" + "\n".join(summary_lines) + "\n"
        )
    atomic_write_text(ann_dir / f'{stem}.txt', ann_txt)
    print(f'[epistasis_smoother_ablations:{mode}] Saved {out_path}.{{png,pdf}} (B={B})')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description='Plot 25-bin epistasis smoothers across 8 calibrated kcal/mol panels.')
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--mode', choices=('ddg', 'dg'), default='ddg',
                    help="Condition on ΔΔG_A+ΔΔG_B ('ddg', default) or legacy ΔG_wt+ΔΔG_A+ΔΔG_B ('dg').")
    args = ap.parse_args()
    build_epistasis_smoother_ablations(B=args.B, mode=args.mode)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

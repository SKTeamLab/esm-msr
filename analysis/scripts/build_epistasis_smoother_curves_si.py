#!/usr/bin/env python3
"""Supplementary Figure — Exact 25-quantile-bin piecewise-linear epistasis smoothers used in Fig. 2e–g (B = 1,000).

Plots the exact global 25-quantile-bin piecewise-linear conditional mean smoother E[δΔΔG | x]
across all n = 12,455 Homology-Restricted MegaScale test double mutants (13 domains) for:
  - Panel a: Measured ground truth  E[δΔΔG | ΔG_wt + ΔΔG_A + ΔΔG_B]   (x in kcal/mol; dashed line at ΔG_add = 0)
  - Panels b–j: All 9 Figure 2 models in canonical order (ProSST, ProteinMPNN, ESM3-small-open,
                ESM-MSR, Mutate Everything, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta),
                plotting E[δΔΔG' | ΔΔG'_A + ΔΔG'_B] in each model's native prediction units
                WITHOUT experimental ΔG_wt.

For 3-seed / 3-replicate models, thin colored lines show individual seed smoothers, the bold
curve and circular bin markers show the seed-averaged 25-quantile-bin piecewise-linear smoother,
and the shaded ribbon shows the 95% joint domain x seed bootstrap CI (B = 1,000).

Outputs:
  - analysis/results/00_supplementary_figs/_epistasis_smoother_curves.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_epistasis_smoother_curves.txt
  - analysis/results/00_supplementary_figs/source_data/_epistasis_smoother_curves_bins.csv
  - analysis/results/00_supplementary_figs/source_data/_epistasis_smoother_curves_summary.csv

Usage:
    CUDA_VISIBLE_DEVICES="" MSR_ROOT=/path/to/msr_root \
      PYTHONPATH=src:analysis:. python -u analysis/scripts/build_epistasis_smoother_curves_si.py --B 1000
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
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis import models as M  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis.boot import ci  # noqa: E402
from msr_analysis.data import _align_id, load_frame  # noqa: E402
from msr_analysis.final_runs import load_final_frame  # noqa: E402
from msr_analysis.paths import BASE, atomic_to_csv, atomic_write_text, results_dir  # noqa: E402
from pipelines import p06_epistasis_hierarchy as p06  # noqa: E402


# (panel_key, display_title, unit_label, color)
PANEL_SPECS: list[tuple[str, str, str, str]] = [
    ('Measured', 'Measured ground truth', 'kcal/mol', '#111111'),
    ('ProSST', 'ProSST', 'log-lik.', M.color('ProSST')),
    ('ProteinMPNN', 'ProteinMPNN', 'log-odds', M.color('ProteinMPNN')),
    ('ESM3-small-open', 'ESM3-small-open', 'log-odds', M.color('ESM3-small-open')),
    ('ESM-MSR', 'ESM-MSR', 'kcal/mol', M.color('ESM-MSR')),
    ('Mutate Everything', 'Mutate Everything', 'kcal/mol', M.color('MutateEverything')),
    ('ThermoMPNN', 'ThermoMPNN', 'kcal/mol', M.color('ThermoMPNN')),
    ('SPURS', 'SPURS', 'kcal/mol', M.color('SPURS')),
    ('GeoDDG-3D', 'GeoDDG-3D', 'kcal/mol', M.color('GeoDDG-3D')),
    ('Rosetta', 'Rosetta', 'scaled REU', M.color('Rosetta')),
]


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


def _boot_25bin_curve(
    x_seeds: list[np.ndarray],
    y_seeds: list[np.ndarray],
    groups: np.ndarray,
    add_meas: np.ndarray,
    *,
    nbins: int = E.SMOOTH_BINS,
    B: int = 1000,
    seed: int = 101,
) -> dict:
    """Compute per-seed exact smoothers, seed-averaged 25-quantile-bin curve, 95% joint group x seed CI, and summary stats."""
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

    # Exact E.smooth_on quantile bin boundaries on seed-averaged x
    qs = np.quantile(xm, np.linspace(0.0, 1.0, nbins + 1))
    bin_id = np.clip(np.searchsorted(qs, xm, side='right') - 1, 0, nbins - 1)
    bx = np.array([float(xm[bin_id == bi].mean()) for bi in range(nbins)])
    by_s = np.array([[float(Y_s[s, bin_id == bi].mean()) for bi in range(nbins)] for s in range(ns)])
    by = by_s.mean(axis=0)
    o = np.argsort(bx)
    bx, by = bx[o], by[o]

    # Exact per-domain adaptive smoothers (<=15 bins, >=25 doubles/bin) on seed-averaged x, y
    dom_knots: list[tuple[np.ndarray, np.ndarray]] = []
    for gi in range(n_g):
        sel_g = g_code == gi
        n_gi = int(sel_g.sum())
        if n_gi >= 3:
            nb_g = EPI_LIB.per_domain_smooth_nbins(n_gi)
            dom_knots.append(_smooth_knots(xm[sel_g], ym[sel_g], nbins=nb_g))

    # Exact individual seed E.smooth_on curves & exact per-seed R^2 (both global 25-bin and per-domain adaptive <=15-bin)
    seed_knots: list[tuple[np.ndarray, np.ndarray]] = []
    seed_rhos, seed_bin_rhos, seed_r2s, seed_r2_pds = [], [], [], []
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

    # Joint group (domain) x seed multinomial bootstrap for 25-bin curve CI
    flat_gb = g_code * nbins + bin_id
    C_gb = np.bincount(flat_gb, minlength=n_g * nbins).reshape(n_g, nbins).astype(np.float64)
    SY_sgb = np.stack([
        np.bincount(flat_gb, weights=Y_s[s], minlength=n_g * nbins).reshape(n_g, nbins)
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

    # Fast R^2 bootstrap CI
    SY2_sgb = np.stack([
        np.bincount(flat_gb, weights=Y_s[s] ** 2, minlength=n_g * nbins).reshape(n_g, nbins)
        for s in range(ns)
    ], axis=0)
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

    # Exact joint domain x seed bootstrap CI for adaptive per-domain smoother R^2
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
    )


def _load_all_panels(*, add_dg_wt: bool = False) -> tuple[dict[str, tuple[list[np.ndarray], list[np.ndarray], np.ndarray]], np.ndarray]:
    """Load exact Figure 2d–h test doubles (n = 12,455 across 13 domains) for measured & all 9 models."""
    fr = load_frame('tsuboyama_capped_test')
    sp, p = fr.spine, fr.preds
    ids = sp['id'].to_numpy(dtype=object)
    epi_sp = p06._prep_epi_spine(sp)
    f_fin = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0'])

    unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
    have_unf = all((unf_dir / f'seed{sd}' / 'tsuboyama_test.csv').exists() for sd in (1, 2, 3))

    def _extract_xy(wt_vec: np.ndarray, comb_vec: np.ndarray, *, use_meas: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = p06._make_epi_table_fast(epi_sp, wt_vec, comb_vec, heads=('epi', 'add'))
        if use_meas:
            return t.x.copy(), t.dddG.copy(), t.lib.copy()
        d_lat, add_lat = E.predicted_dddg(t, 'epi')
        x_out = (t.c + add_lat).copy() if add_dg_wt else add_lat.copy()
        return x_out, d_lat.copy(), t.lib.copy()

    out: dict[str, tuple[list[np.ndarray], list[np.ndarray], np.ndarray]] = {}

    # Measured ground truth (x = dG_wt + ddG_A + ddG_B, y = measured dddG)
    mx, my, mlib = _extract_xy(f_fin.preds['FINAL_p0:wt'][0], f_fin.preds['FINAL_p0:comb'][0], use_meas=True)
    out['Measured'] = ([mx], [my], mlib)

    def _add_pair_list(pname: str, wt_arr: np.ndarray, comb_arr: np.ndarray) -> None:
        xs, ys, lib_ref = [], [], None
        ns = comb_arr.shape[0]
        for s in range(ns):
            x_s, y_s, l_s = _extract_xy(wt_arr[min(s, wt_arr.shape[0] - 1)], comb_arr[s])
            xs.append(x_s)
            ys.append(y_s)
            lib_ref = l_s
        out[pname] = (xs, ys, lib_ref)

    _add_pair_list('ESM-MSR', f_fin.preds['FINAL_p0:wt'], f_fin.preds['FINAL_p0:comb'])
    if have_unf:
        sw, sm = [], []
        for sd in (1, 2, 3):
            du = pd.read_csv(unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'], low_memory=False)
            sw.append(_align_id(ids, du['uid'].astype(str).to_numpy(), du['SPURS_single_additive'].to_numpy()))
            sm.append(_align_id(ids, du['uid'].astype(str).to_numpy(), du['SPURS_multi'].to_numpy()))
        _add_pair_list('SPURS', np.asarray(sw), np.asarray(sm))
    else:
        _add_pair_list('SPURS', p['spurs'], p['spursm'])

    for pname, wk, ck in (
        ('ProSST', 'prosst', 'prosst:comb'),
        ('ProteinMPNN', 'pmpnn+', 'pmpnn'),
        ('ESM3-small-open', 'msrrel@0:wt', 'msrrel@0:comb'),
        ('Mutate Everything', 'me1', 'me2'),
        ('ThermoMPNN', 'tmpnn', 'tmpnnd'),
        ('GeoDDG-3D', 'geoddg+', 'geoddg'),
        ('Rosetta', 'rosetta+', 'rosetta'),
    ):
        _add_pair_list(pname, p[wk], p[ck])

    return out, mx


def build_epistasis_smoother_curves(B: int = 1000, *, mode: str = 'ddg') -> Path:
    add_dg_wt = (mode == 'dg')
    panel_data, add_meas = _load_all_panels(add_dg_wt=add_dg_wt)

    results: dict[str, dict] = {}
    for idx, (pkey, _ptitle, _unit, _col) in enumerate(PANEL_SPECS):
        xs, ys, grps = panel_data[pkey]
        results[pkey] = _boot_25bin_curve(xs, ys, grps, add_meas, nbins=E.SMOOTH_BINS, B=B, seed=101 + idx)
    ref_bx, ref_by = results['ESM-MSR']['bx'], results['ESM-MSR']['by']

    fig, axes = plt.subplots(2, 5, figsize=(19.8, 8.8), facecolor='white')
    fig.subplots_adjust(left=0.048, right=0.992, top=0.930, bottom=0.095, wspace=0.30, hspace=0.39)
    axes_flat = axes.ravel()

    bin_rows, sum_rows = [], []
    rng_sc = np.random.default_rng(7)
    ols_color = '#be185d'

    # Fixed physical kcal/mol axis scales (identical x-span & identical y-limits across all 6 kcal/mol panels)
    if add_dg_wt:
        kcal_xlim_model = (-3.80, 5.40)
        kcal_xlim_meas = (-3.80, 5.40)
        kcal_ylim = (-1.60, 3.25)
    else:
        # Both x-windows have identical 8.50 kcal/mol span so slopes are visually 1:1 comparable
        kcal_xlim_model = (-7.20, 1.30)
        kcal_xlim_meas = (-3.90, 4.60)
        kcal_ylim = (-1.25, 3.25)

    for idx, (ax, (pkey, ptitle, unit, col)) in enumerate(zip(axes_flat, PANEL_SPECS)):
        res = results[pkey]
        xm, ym = res['xm'], res['ym']
        bx, by = res['bx'], res['by']
        by_lo, by_hi = res['by_lo'], res['by_hi']
        is_kcal = (unit == 'kcal/mol')

        if is_kcal:
            xlim = kcal_xlim_meas if pkey == 'Measured' else kcal_xlim_model
            ylim = kcal_ylim
        else:
            # Native-unit viewport preserving all 25 bin centers & CIs while trimming extreme 0.4% outlier tails
            x_lo = min(float(np.percentile(xm, 0.4)), float(bx.min()))
            x_hi = max(float(np.percentile(xm, 99.6)), float(bx.max()))
            x_pad = 0.05 * max(x_hi - x_lo, 1e-6)
            xlim = (x_lo - x_pad, x_hi + x_pad)

            y_lo = min(float(np.percentile(ym, 0.8)), float(np.nanmin(by_lo)) - 0.15)
            y_hi = max(float(np.percentile(ym, 99.2)), float(np.nanmax(by_hi)) + 0.15)
            y_span = max(y_hi - y_lo, 1e-6)
            ylim = (y_lo - 0.18 * y_span, y_hi + 0.08 * y_span)

        # In-bounds scatter subset (4,500 points rasterized cleanly without washing out the curve)
        in_win = (xm >= xlim[0]) & (xm <= xlim[1]) & (ym >= ylim[0]) & (ym <= ylim[1])
        win_idx = np.flatnonzero(in_win)
        if len(win_idx) > 4500:
            win_idx = rng_sc.choice(win_idx, size=4500, replace=False)
        ax.scatter(
            xm[win_idx], ym[win_idx], s=3.5, alpha=0.14, color='#94a3b8',
            lw=0, rasterized=True, zorder=1,
        )

        # Reference lines
        ax.axhline(0.0, color='#475569', lw=0.85, ls='-', zorder=2)
        if pkey == 'Measured' or (add_dg_wt and is_kcal):
            ax.axvline(0.0, color='#b91c1c', lw=1.10, ls=':', alpha=0.82, zorder=2.2)

        if add_dg_wt:
            # Legacy mode: show individual seed global 25-bin curves
            if res['n_seeds'] > 1:
                for cx_s, cv_s in res['seed_knots']:
                    ax.plot(cx_s, cv_s, color=col, lw=0.90, alpha=0.32, zorder=3.5)
            ax.fill_between(bx, by_lo, by_hi, color=col, alpha=0.18, zorder=4.2)
            ax.plot(bx, by, color='white', lw=3.6, alpha=0.82, zorder=4.8)
            smoother_lbl = 'ESM-MSR 25-bin smoother (ref.)' if pkey == 'ESM-MSR' else '25-bin smoother (95% CI)'
            ax.plot(
                bx, by, color=col, lw=2.2, marker='o', ms=3.3, mfc=col, mec='white', mew=0.5, zorder=5,
                label=smoother_lbl,
            )
        else:
            # Canonical mode: plot all 13 adaptive per-domain smoothers (<=15 bins) + pooled mean trend
            for di, (cx_d, cv_d) in enumerate(res['dom_knots']):
                ax.plot(
                    cx_d, cv_d, color=col, lw=1.05, alpha=0.40, zorder=3.6,
                    label='13 per-dom. smoothers (≤15 bins)' if di == 0 else None,
                )
            ax.fill_between(bx, by_lo, by_hi, color=col, alpha=0.15, zorder=4.2)
            ax.plot(bx, by, color='white', lw=3.4, alpha=0.82, zorder=4.8)
            smoother_lbl = 'ESM-MSR pooled trend (ref.)' if pkey == 'ESM-MSR' else 'Pooled mean trend (95% CI)'
            ax.plot(
                bx, by, color=col, lw=2.1, marker='o', ms=3.0, mfc=col, mec='white', mew=0.5, zorder=5,
                label=smoother_lbl,
            )

        # All-doubles OLS linear fit spanning the 25-bin domain
        x_ols = np.array([bx[0], bx[-1]], dtype=float)
        y_ols = res['slope_all'] * x_ols + res['ols_intercept']
        ax.plot(
            x_ols, y_ols, color=ols_color, lw=1.70, ls=':', alpha=0.92, zorder=6,
            label='OLS linear fit (all doubles)',
        )

        # Overlay grey dashed ESM-MSR smoother reference on kcal/mol panels sharing ESM-MSR's exact x-coordinate
        show_msr_ref = is_kcal and (pkey != 'ESM-MSR') and (add_dg_wt or pkey != 'Measured')
        if show_msr_ref:
            ref_lbl = 'ESM-MSR smoother (ref.)' if add_dg_wt else 'ESM-MSR pooled trend (ref.)'
            ax.plot(
                ref_bx, ref_by, color='#64748b', lw=1.40, ls='--', alpha=0.84, zorder=3.0,
                label=ref_lbl,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, color=style.GRID, lw=0.55, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=9.2)

        ax.set_title(ptitle, fontsize=10.8, fontweight='bold', color='#0f172a', pad=8)
        if pkey == 'Measured':
            x_lbl = r'$\Delta G_{\mathrm{add}}$ (kcal/mol)'
        elif add_dg_wt:
            u_str = 'kcal/mol' if is_kcal else f'kcal/mol + {unit}'
            x_lbl = rf'$\Delta G_{{\mathrm{{wt}}}} + \Delta\Delta\hat{{G}}_A + \Delta\Delta\hat{{G}}_B$ ({u_str})'
        else:
            x_lbl = rf'$\Delta\Delta\hat{{G}}_A + \Delta\Delta\hat{{G}}_B$ ({unit})'
        ax.set_xlabel(x_lbl, fontsize=9.0 if (add_dg_wt and not is_kcal) else 9.4, labelpad=4)
        ax.set_ylabel(rf'$\delta\Delta\Delta G$ ({unit})', fontsize=9.0, labelpad=2)

        # Compact legend in lower-left (clean open area below y = 0 on kcal/mol panels)
        ax.legend(
            loc='lower left',
            bbox_to_anchor=(0.015, 0.015),
            fontsize=7.1 if show_msr_ref else 7.3,
            frameon=True,
            facecolor='white',
            edgecolor='#cbd5e1',
            framealpha=0.93,
            handlelength=1.85,
            handletextpad=0.45,
            labelspacing=0.22,
            borderpad=0.28,
        ).set_zorder(7)

        if not is_kcal:
            ax.text(
                0.97, 0.032, 'native axis',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=7.6,
                color='#475569',
                bbox=dict(boxstyle='round,pad=0.18', fc='#f8fafc', ec='#cbd5e1', alpha=0.92),
                zorder=7,
            )

        # Compact in-panel statistics badge
        r2_disp_lbl = f"smoother $R^2$ = {res['r2']:.2f}" if add_dg_wt else f"per-dom. $R^2$ = {res['r2_per_dom']:.2f}"
        ax.text(
            0.96, 0.96,
            f"OLS slp = {res['slope_all']:+.2f} ($\\Delta G_{{\\mathrm{{add}}}} > 1$: {res['slope_gt1']:+.2f})\n"
            f"$\\rho$ = {res['rho']:+.2f} · {r2_disp_lbl}",
            transform=ax.transAxes, ha='right', va='top', fontsize=8.0,
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#cccccc', alpha=0.92),
            zorder=7,
        )

        sum_rows.append(dict(
            panel=chr(ord('a') + idx),
            model=pkey,
            display_title=ptitle,
            unit=unit,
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
            bin0_x=float(bx[0]),
            bin0_y=float(by[0]),
            bin24_x=float(bx[-1]),
            bin24_y=float(by[-1]),
        ))
        for bi in range(len(bx)):
            bin_rows.append(dict(
                panel=chr(ord('a') + idx),
                model=pkey,
                unit=unit,
                bin=bi,
                x_mean=float(bx[bi]),
                y_mean=float(by[bi]),
                y_lo=float(by_lo[bi]),
                y_hi=float(by_hi[bi]),
                B=B,
            ))

    fig.canvas.draw()
    for idx, ax in enumerate(axes_flat):
        pos = ax.get_position()
        dx = -0.040 if (idx % 5 == 0) else -0.025
        fig.text(pos.x0 + dx, pos.y1 + 0.038, chr(ord('a') + idx), ha='left', va='top', fontsize=14.8, fontweight='bold')

    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    ann_dir = out_supp / 'annotations'
    src_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    stem = '_epistasis_smoother_curves_dg' if add_dg_wt else '_epistasis_smoother_curves'
    out_path = out_supp / stem
    style.save(fig, out_path)
    atomic_to_csv(pd.DataFrame(bin_rows), src_dir / f'{stem}_bins.csv', index=False, float_format='%.5f')
    atomic_to_csv(pd.DataFrame(sum_rows), src_dir / f'{stem}_summary.csv', index=False, float_format='%.5f')

    summary_lines = [
        f"  {r['panel']}. {r['display_title']:22s} ({r['unit']:10s}): OLS slp={r['slope_all']:+.3f} (dG_add>1: {r['slope_gt1']:+.3f}), rho={r['rho_x_dddg']:+.3f}, per-dom. R2={r['r2_per_dom']:.3f} [{r['r2_per_dom_lo']:.3f},{r['r2_per_dom_hi']:.3f}] (global 25-bin R2={r['r2_25']:.3f})"
        for r in sum_rows
    ]
    if add_dg_wt:
        ann_txt = (
            "Supplementary Figure — Legacy (+ΔG_wt) Model-Specific 25-Quantile-Bin Epistasis Smoothers\n"
            "===========================================================================================\n\n"
            f"Exact global 25-quantile-bin piecewise-linear conditional expectation curves (`esm_msr.epi_metrics.smooth_on`) "
            f"and all-doubles OLS linear fits across all n = 12,455 Homology-Restricted MegaScale test doubles (13 domains; "
            f"B = {B:,} joint domain x seed bootstrap; shaded bands: 95% CIs; thin colored lines: individual seeds; rose dotted "
            f"line: all-doubles OLS linear fit; horizontal solid line: y = 0; red vertical dotted line: x = 0 on kcal/mol panels) "
            f"under the legacy predicted-side formulation conditioning on ΔG_wt + ΔΔG'_A + ΔΔG'_B.\n\n"
            "All 6 calibrated kcal/mol panels (a: Measured ground truth; e–i: ESM-MSR, Mutate Everything, ThermoMPNN, SPURS, "
            "GeoDDG-3D) share identical fixed kcal/mol axes (-3.80 to 5.40 kcal/mol horizontally, -1.60 to 3.25 kcal/mol vertically) "
            "and overlay the reference ESM-MSR 25-bin smoother (grey dashed line on a and f–i). The 4 non-kcal/mol models "
            "(b: ProSST log-likelihood; c–d: ProteinMPNN and ESM3-small-open log-odds; j: Rosetta scaled REU) are badged "
            "'native axis' and retain their native output scales; adding experimental ΔG_wt (kcal/mol) mixes physical and "
            "non-kcal/mol scales on those four models, motivating the canonical adaptive per-domain Figure 2e–g smoother. "
            "'smoother R²' denotes the fraction of variance in δΔΔG explained by the legacy global 25-bin smoother.\n\n"
            "Exact summary metrics:\n" + "\n".join(summary_lines) + "\n"
        )
    else:
        ann_txt = (
            "Supplementary Figure — Adaptive Per-Domain Epistasis-vs-Additivity Smoothers Used in Figure 2e–g\n"
            "=================================================================================================\n\n"
            f"Adaptive per-domain piecewise-linear conditional expectation smoothers (`msr_analysis.epistasis.beyond_per_domain`: <=15 quantile bins, >=25 doubles/bin fitted separately inside each of the 13 Homology-Restricted MegaScale test domains; n = 12,455 doubles; thin colored curves show all 13 individual per-domain smoothers) overlaid with the pooled mean trend (bold colored curve with circular markers and 95% joint domain x seed bootstrap CI ribbon, B = {B:,}), all-doubles OLS linear fit (rose dotted line), random 4,500-point in-bounds background scatter, and y = 0 horizontal reference.\n\n"
            "All 6 calibrated kcal/mol panels (a: Measured ground truth; e–i: ESM-MSR, Mutate Everything, ThermoMPNN, SPURS, GeoDDG-3D) share an identical vertical scale (-1.25 to 3.25 kcal/mol) and identical 8.50 kcal/mol horizontal span so visual slopes are directly 1:1 comparable: Panel a plots E_d[δΔΔG | ΔG_add] over [-3.90, 4.60] kcal/mol (red vertical dotted line marks the ΔG_add = 0 protease unfolding floor), while Panels e–i share identical [-7.20, 1.30] kcal/mol axes and overlay the reference ESM-MSR pooled trend (grey dashed line on f–i). Because wild-type stability ΔG_wt varies from +1.01 to +4.51 kcal/mol across the 13 test domains (and is constant within each domain), per-domain adaptive smoothing captures domain-specific floor offsets and curvature without injecting experimental ΔG_wt into model predictions, explaining 67.8% of measured δΔΔG variance (matching the 32.2% non-floor variance in Main Fig. 2e; cf. 53.5% for a single global 25-bin smoother). The 4 non-kcal/mol models (b: ProSST log-likelihood; c–d: ProteinMPNN and ESM3-small-open log-odds; j: Rosetta scaled REU) are badged 'native axis' and retain their native output units. 'per-dom. R²' denotes the exact fraction of total δΔΔG variance explained by the 13 adaptive per-domain smoothers.\n\n"
            "Exact summary metrics:\n" + "\n".join(summary_lines) + "\n"
        )
    atomic_write_text(ann_dir / f'{stem}.txt', ann_txt)
    print(f'[epistasis_smoother_curves:{mode}] Saved {out_path}.{{png,pdf}} (B={B})')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description='Plot exact 25-quantile-bin epistasis smoothers across Measured + 9 Fig. 2 models.')
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--mode', choices=('ddg', 'dg'), default='ddg',
                    help="Condition models on ΔΔG'_A+ΔΔG'_B ('ddg', default) or legacy ΔG_wt+ΔΔG'_A+ΔΔG'_B ('dg').")
    args = ap.parse_args()
    build_epistasis_smoother_curves(B=args.B, mode=args.mode)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

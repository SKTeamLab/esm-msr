#!/usr/bin/env python3
"""Supplementary Figure — Predicted Stability Distributions on Range-Tagged Homology-Restricted MegaScale Variants.

Compares raw latent ESM-MSR (no inference-time Tobit transform) against all main kcal/mol models
at 100% coverage (3,331/3,331 range-tagged test variants with finite WT dG across 31 domains):
  - Panel a: lower-bounded unfolded variants (measured dG < -1 kcal/mol, n = 3,211)
  - Panel b: upper-bounded ultra-stable variants (measured dG > +5 kcal/mol, n = 120)

Outputs:
  - analysis/results/00_supplementary_figs/_range_tagged_distributions.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_range_tagged_distributions.txt
  - analysis/results/01_megascale/epistasis/floor_compression/range_tagged_distributions_summary.csv
"""
from __future__ import annotations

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
from scipy.stats import gaussian_kde

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.data import _align_id, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.paths import BASE, results_dir


def _build_annotation(rows: list[dict]) -> str:
    by_km = {(r['subset'], r['model']): r for r in rows}
    def g(sub: str, m: str) -> dict:
        return by_km[(sub, m)]
    lo_lat = g('lower_dG_lt_-1', 'ESM-MSR (latent)')
    lo_me = g('lower_dG_lt_-1', 'Mutate Everything (retrained)')
    lo_tm = g('lower_dG_lt_-1', 'ThermoMPNN / -D (retrained)')
    lo_sp = g('lower_dG_lt_-1', 'SPURS (retrained)')
    lo_gd = g('lower_dG_lt_-1', 'GeoDDG-3D')
    hi_lat = g('upper_dG_gt_+5', 'ESM-MSR (latent)')
    hi_me = g('upper_dG_gt_+5', 'Mutate Everything (retrained)')
    hi_tm = g('upper_dG_gt_+5', 'ThermoMPNN / -D (retrained)')
    hi_sp = g('upper_dG_gt_+5', 'SPURS (retrained)')
    hi_gd = g('upper_dG_gt_+5', 'GeoDDG-3D')
    return (
        "Supplementary Figure — Predicted Stability on Range-Tagged Homology-Restricted MegaScale Test Variants\n"
        "======================================================================================================\n\n"
        "Evaluates whether models trained with or without censoring collapse range-tagged Homology-Restricted\n"
        "MegaScale test variants (excluded from standard numeric-ddG evaluation) across assay boundaries.\n"
        "All curves show predicted absolute stability dG_pred = dG_wt + ddG_pred (3-seed mean where\n"
        "applicable; raw latent ESM-MSR with no inference-time Tobit link; Rosetta scaled by 1/2.94)\n"
        "at 100% coverage across all 3,331 range-tagged test items with finite dG_wt (31 domains).\n"
        "Solid curves denote models retrained on Homology-Restricted MegaScale; dashed curves\n"
        "denote external non-MegaScale kcal/mol baselines (GeoDDG-3D, Rosetta).\n\n"
        "  - a. Lower-bounded unfolded variants (measured dG < -1 kcal/mol, n = 3,211: 2,223 doubles,\n"
        "       988 singles). Uncensored MegaScale-retrained models pile above the folding threshold\n"
        f"       dG = 0 (SPURS: mean {lo_sp['mean_dG_pred']:+.2f}, {lo_sp['pct_gt_0_folded']:.0f}% > 0; "
        f"ThermoMPNN / -D: {lo_tm['mean_dG_pred']:+.2f}, {lo_tm['pct_gt_0_folded']:.0f}% > 0; "
        f"Mutate Everything: {lo_me['mean_dG_pred']:+.2f}, {lo_me['pct_gt_0_folded']:.0f}% > 0). "
        "In contrast, raw latent\n"
        f"       ESM-MSR stays shifted below zero (mean {lo_lat['mean_dG_pred']:+.2f}, {lo_lat['pct_gt_0_folded']:.0f}% > 0, "
        f"{lo_lat['pct_below_m1']:.0f}% < -1, violation MAE {lo_lat['viol_MAE']:.2f}),\n"
        f"       approaching non-MegaScale GeoDDG-3D ({lo_gd['mean_dG_pred']:+.2f}, {lo_gd['pct_gt_0_folded']:.0f}% > 0).\n"
        "  - b. Upper-bounded ultra-stable variants (measured dG > +5 kcal/mol, n = 120).\n"
        f"       Mutate Everything (mean {hi_me['mean_dG_pred']:+.2f}, {hi_me['pct_ge_5']:.0f}% >= +5) and "
        f"ThermoMPNN / -D ({hi_tm['mean_dG_pred']:+.2f}, {hi_tm['pct_ge_5']:.0f}% >= +5) are\n"
        "       compressed below the +5 kcal/mol ceiling, whereas raw latent ESM-MSR shifts furthest\n"
        "       rightward among MegaScale-retrained models\n"
        f"       (mean {hi_lat['mean_dG_pred']:+.2f}, {hi_lat['pct_ge_5']:.0f}% >= +5, violation MAE {hi_lat['viol_MAE']:.2f}), "
        f"exceeding SPURS ({hi_sp['pct_ge_5']:.0f}%) and GeoDDG-3D ({hi_gd['pct_ge_5']:.0f}%).\n"
    )


def main() -> int:
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    ids = sp['id'].to_numpy(dtype=object)
    cens = sp['cens'].to_numpy(int)
    nmut = sp['n_mut'].to_numpy(int)
    dg_wt = sp['dG_wt'].to_numpy(float)

    ff = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0', 'FINAL_p0_naive_norank'])

    # Load SPURS unfrozen deployed (3 seeds: single on singles, multi on doubles)
    unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
    spurs_u = []
    for sd in (1, 2, 3):
        du = pd.read_csv(
            unf_dir / f'seed{sd}' / 'tsuboyama_test.csv',
            usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'],
            low_memory=False,
        )
        u_id = du['uid'].astype(str).to_numpy()
        s_a = _align_id(ids, u_id, du['SPURS_single_additive'].to_numpy(float))
        m_a = _align_id(ids, u_id, du['SPURS_multi'].to_numpy(float))
        spurs_u.append(np.where(nmut == 1, s_a, m_a))
    spurs_u = np.vstack(spurs_u)

    # Load dedicated range-tagged inference for ThermoMPNN-D & MutateEverything (3 seeds, 3,331/3,331)
    out_local = results_dir('megascale', split='capped') / 'epistasis' / 'floor_compression'
    pdir = out_local / 'range_tagged_preds'
    key_sp = (sp['code'].astype(str) + '__' + sp['mut'].astype(str)).to_numpy(dtype=object)
    tmpnn_s, tmpnn_c, me1, me2 = [], [], [], []
    for sd in (1, 2, 3):
        dt = pd.read_csv(pdir / f'thermompnn/seed{sd}/predictions_test.csv')
        kt = (dt['code'].astype(str) + '__' + dt['mut_type'].astype(str)).to_numpy()
        tmpnn_s.append(_align_id(key_sp, kt, dt['pred_single_additive'].to_numpy(float)))
        tmpnn_c.append(_align_id(key_sp, kt, dt['pred_combined'].to_numpy(float)))
        d1 = pd.read_csv(pdir / f'mutate_everything/stage1/seed{sd}/results_oct06_capped_range_test.csv')
        k1 = (d1['pdb_id'].astype(str) + '__' + d1['mut_info'].astype(str)).to_numpy()
        me1.append(_align_id(key_sp, k1, d1['scores'].to_numpy(float)))
        d2 = pd.read_csv(pdir / f'mutate_everything/stage2/seed{sd}/results_oct06_capped_range_test.csv')
        k2 = (d2['pdb_id'].astype(str) + '__' + d2['mut_info'].astype(str)).to_numpy()
        me2.append(_align_id(key_sp, k2, d2['scores'].to_numpy(float)))
    tmpnn_s, tmpnn_c, me1, me2 = map(np.vstack, (tmpnn_s, tmpnn_c, me1, me2))
    tmpnn_dep = np.where((nmut == 1)[None, :], tmpnn_s, tmpnn_c)
    me_dep = np.where((nmut == 1)[None, :], me1, me2)

    msr_latent = np.where((nmut == 1)[None, :], ff.preds['FINAL_p0:wt'], ff.preds['FINAL_p0:comb'])
    msr_naive = np.where((nmut == 1)[None, :], ff.preds['FINAL_p0_naive_norank:wt'], ff.preds['FINAL_p0_naive_norank:comb'])

    models = [
        # (name, color, ls, lw, pred_array (ns, N))
        ('ESM-MSR (latent)', M.color('ESM-MSR'), '-', 2.6, msr_latent),
        ('Mutate Everything (retrained)', M.color('MutateEverything'), '-', 2.1, me_dep),
        ('ThermoMPNN / -D (retrained)', M.color('ThermoMPNN'), '-', 2.1, tmpnn_dep),
        ('SPURS (retrained)', M.color('SPURS'), '-', 2.1, spurs_u),
        ('GeoDDG-3D', M.color('GeoDDG-3D'), '--', 1.9, fr.preds['geoddg']),
        ('Rosetta', M.color('Rosetta'), '--', 1.9, fr.preds['rosetta']),
    ]

    extra = [
        ('ESM-MSR (naive MSE, no rank)', msr_naive),
        ('Mutate Everything (Stage 1 only)', me1),
        ('ThermoMPNN (single-additive)', tmpnn_s),
        ('DDGemb', fr.preds['ddgemb']),
        ('ESMTherm', fr.preds['esmtherm']),
        ('IFUM (WT bb)', fr.preds['ifum_wt']),
    ]

    mlo = (cens == -1) & np.isfinite(dg_wt)
    mhi = (cens == 1) & np.isfinite(dg_wt)

    rows = []
    print(f'=== LOWER-BOUNDED dG < -1 (n = {mlo.sum():,}) ===')
    for name, _, _, _, pr in models + [(n, None, None, None, a) for n, a in extra]:
        dg_p = dg_wt[mlo] + np.nanmean(pr[:, mlo], axis=0)
        ok = np.isfinite(dg_p)
        d = dg_p[ok]
        print(
            f'  {name:34s} | n={ok.sum():4d} | mean={d.mean():+5.2f} | med={np.median(d):+5.2f} '
            f'| <-1: {100*(d<-1).mean():4.1f}% | >0 (folded): {100*(d>0).mean():4.1f}% '
            f'| viol_MAE={np.maximum(0,d+1).mean():.2f}'
        )
        rows.append(dict(
            subset='lower_dG_lt_-1',
            model=name,
            n=int(ok.sum()),
            mean_dG_pred=float(d.mean()),
            median_dG_pred=float(np.median(d)),
            pct_below_m1=float(100 * (d < -1).mean()),
            pct_gt_0_folded=float(100 * (d > 0).mean()),
            pct_ge_5=np.nan,
            viol_MAE=float(np.maximum(0, d + 1).mean()),
        ))

    print(f'\n=== UPPER-BOUNDED dG > +5 (n = {mhi.sum():,}) ===')
    for name, _, _, _, pr in models + [(n, None, None, None, a) for n, a in extra]:
        dg_p = dg_wt[mhi] + np.nanmean(pr[:, mhi], axis=0)
        ok = np.isfinite(dg_p)
        d = dg_p[ok]
        print(
            f'  {name:34s} | n={ok.sum():4d} | mean={d.mean():+5.2f} | med={np.median(d):+5.2f} '
            f'| >=+5: {100*(d>=5).mean():4.1f}% | viol_MAE={np.maximum(0,5-d).mean():.2f}'
        )
        rows.append(dict(
            subset='upper_dG_gt_+5',
            model=name,
            n=int(ok.sum()),
            mean_dG_pred=float(d.mean()),
            median_dG_pred=float(np.median(d)),
            pct_below_m1=np.nan,
            pct_gt_0_folded=np.nan,
            pct_ge_5=float(100 * (d >= 5).mean()),
            viol_MAE=float(np.maximum(0, 5 - d).mean()),
        ))

    # 1x2 distribution figure (a: dG < -1, b: dG > +5)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(17.2, 6.6), facecolor='white', gridspec_kw={'width_ratios': [1.32, 1.0]}
    )
    fig.subplots_adjust(left=0.052, right=0.988, top=0.895, bottom=0.125, wspace=0.155)

    # Panel a: lower-bounded dG < -1 (n = 3,211)
    gx_lo = np.linspace(-4.8, 3.0, 550)
    ax_a.axvspan(-4.8, -1.0, color='#e8f8f5', alpha=0.55, zorder=0)
    ax_a.axvspan(0.0, 3.0, color='#fdecea', alpha=0.50, zorder=0)
    ax_a.axvline(-1.0, color='#1e8449', ls='--', lw=1.4, zorder=2, label='Assay lower bound (ΔG = −1)')
    ax_a.axvline(0.0, color='#c0392b', ls=':', lw=1.4, zorder=2, label='Folding threshold (ΔG = 0)')
    ax_a.grid(True, color=style.GRID, lw=0.6, zorder=0)
    ymax_a = 0.0
    for name, col, ls, lw, pr in models:
        dg_p = dg_wt[mlo] + np.nanmean(pr[:, mlo], axis=0)
        d = dg_p[np.isfinite(dg_p)]
        d_kde = np.clip(d, -12.0, 4.0) if name == 'Rosetta' else d
        kde = gaussian_kde(d_kde, bw_method=0.22 if name != 'Rosetta' else 0.15)
        yk = kde(gx_lo)
        ymax_a = max(ymax_a, float(yk.max()))
        lbl = f'{name} (μ={d.mean():+.2f}, >0: {100*(d>0).mean():.0f}%)'
        z = 6 if name == 'ESM-MSR (latent)' else (5 if 'ESM-MSR' in name else 4)
        ax_a.plot(gx_lo, yk, color=col, ls=ls, lw=lw, label=lbl, zorder=z)
    ax_a.set_xlim(-4.6, 2.9)
    ylim_a = max(0.58, ymax_a * 1.15)
    ax_a.set_ylim(0.0, ylim_a)
    ax_a.set_xlabel('Predicted absolute stability  ΔG_pred = ΔG_wt + ΔΔG_pred  (kcal/mol)', fontsize=10.0)
    ax_a.set_ylabel('Density on lower-bounded variants (n = 3,211)', fontsize=10.0)
    ax_a.set_title('Lower-bounded unfolded variants (measured ΔG < −1 kcal/mol, n = 3,211)', fontsize=10.4, fontweight='bold', pad=12)
    ax_a.legend(loc='upper left', fontsize=7.2, handlelength=2.6, frameon=True, facecolor='white', framealpha=0.92, edgecolor='#cccccc')
    ax_a.text(-1.12, ylim_a * 0.96, 'below bound\n(ΔG < −1)', ha='right', va='top', fontsize=7.8, color='#1e8449', fontweight='semibold')
    ax_a.text(2.78, ylim_a * 0.96, 'falsely predicted\nfolded (ΔG > 0)', ha='right', va='top', fontsize=7.8, color='#922b21', fontweight='semibold')
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)

    # Panel b: upper-bounded dG > +5 (n = 120)
    gx_hi = np.linspace(2.2, 6.6, 450)
    ax_b.axvspan(5.0, 6.6, color='#e8f8f5', alpha=0.55, zorder=0)
    ax_b.axvline(5.0, color='#1e8449', ls='--', lw=1.4, zorder=2, label='Assay upper bound (ΔG = +5)')
    ax_b.grid(True, color=style.GRID, lw=0.6, zorder=0)
    ymax_b = 0.0
    for name, col, ls, lw, pr in models:
        dg_p = dg_wt[mhi] + np.nanmean(pr[:, mhi], axis=0)
        d = dg_p[np.isfinite(dg_p)]
        kde = gaussian_kde(d, bw_method=0.30)
        yk = kde(gx_hi)
        ymax_b = max(ymax_b, float(yk.max()))
        lbl = f'{name} (μ={d.mean():+.2f}, ≥5: {100*(d>=5).mean():.0f}%)'
        z = 6 if name == 'ESM-MSR (latent)' else (5 if 'ESM-MSR' in name else 4)
        ax_b.plot(gx_hi, yk, color=col, ls=ls, lw=lw, label=lbl, zorder=z)
    ax_b.set_xlim(2.3, 6.5)
    ylim_b = max(1.55, ymax_b * 1.15)
    ax_b.set_ylim(0.0, ylim_b)
    ax_b.set_xlabel('Predicted absolute stability  ΔG_pred = ΔG_wt + ΔΔG_pred  (kcal/mol)', fontsize=10.0)
    ax_b.set_ylabel('Density on upper-bounded variants (n = 120)', fontsize=10.0)
    ax_b.set_title('Upper-bounded ultra-stable variants (measured ΔG > +5 kcal/mol, n = 120)', fontsize=10.4, fontweight='bold', pad=12)
    ax_b.legend(loc='upper left', fontsize=7.0, handlelength=2.6, frameon=True, facecolor='white', framealpha=0.92, edgecolor='#cccccc')
    ax_b.text(6.40, ylim_b * 0.96, 'above bound\n(ΔG ≥ +5)', ha='right', va='top', fontsize=7.8, color='#1e8449', fontweight='semibold')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)

    fig.canvas.draw()
    for ax_p, letter in ((ax_a, 'a'), (ax_b, 'b')):
        pos = ax_p.get_position()
        fig.text(pos.x0 - 0.042, pos.y1 + 0.055, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    out_local.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_local / 'range_tagged_distributions_summary.csv', index=False)

    supp_dir = _ANALYSIS_DIR / 'results' / '00_supplementary_figs'
    supp_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    supp_stem = supp_dir / '_range_tagged_distributions'
    style.save(fig, supp_stem)
    (ann_dir / '_range_tagged_distributions.txt').write_text(_build_annotation(rows))
    print(f'\nSaved supplementary figure to: {supp_stem}.png / .pdf')
    print(f'Saved annotation to: {ann_dir / "_range_tagged_distributions.txt"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

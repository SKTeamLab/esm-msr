#!/usr/bin/env python3
"""Supplementary Figure — Original/MSE vs. Tobit NLL Retrained Transfer Models on
Lower-Bounded Range-Tagged MegaScale Test Variants (measured dG < -1 kcal/mol, n = 3,211).

Stacked 2x1 clean SI figure comparing all four transfer-learning families (ESM-MSR,
Mutate Everything, ThermoMPNN / -D, SPURS) under Original/MSE loss vs. noisy-floor
Tobit NLL retraining (100% coverage across all 3,211 lower-bounded variants in 26 test
domains; 3/3 seeds per model; default B = 10,000 joint [domain x 3-seed] paired bootstrap):

  - Panel a: Predicted absolute stability density (dG_pred = dG_wt + ddG_pred) on
             lower-bounded unfolded variants (measured dG < -1 kcal/mol, n = 3,211)
  - Panel b: Falsely predicted folded fraction (dG_pred > 0 kcal/mol, %; lower is better)

Outputs (analysis/results/00_supplementary_figs/):
  - _tobit_baselines_range_tagged.{png,pdf}
  - annotations/_tobit_baselines_range_tagged.txt
  - source_data/_tobit_baselines_range_tagged_summary.csv
  - pvalues/_tobit_baselines_range_tagged_pvalues.csv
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
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.data import _align_id, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.paths import BASE, SUPPLEMENTARY_FIGS_DIR, atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.stats import boot_pvalue

TDIR = BASE / 'retrained' / 'tobit'


def _load_spurs_ms(base_fn, ids: np.ndarray, nmut: np.ndarray) -> np.ndarray:
    arrs = []
    for sd in (1, 2, 3):
        du = pd.read_csv(base_fn(sd), usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'], low_memory=False)
        u_id = du['uid'].astype(str).to_numpy(dtype=object)
        s_a = _align_id(ids, u_id, du['SPURS_single_additive'].to_numpy(float))
        m_a = _align_id(ids, u_id, du['SPURS_multi'].to_numpy(float))
        arrs.append(np.where(nmut == 1, s_a, m_a))
    return np.vstack(arrs)


def _load_tmpnn_range(base_dir: Path, key_sp: np.ndarray, nmut: np.ndarray) -> np.ndarray:
    arrs = []
    for sd in (1, 2, 3):
        dt = pd.read_csv(base_dir / f'seed{sd}' / 'predictions_test.csv', low_memory=False)
        kt = (dt['code'].astype(str) + '__' + dt['mut_type'].astype(str)).to_numpy(dtype=object)
        s_a = _align_id(key_sp, kt, dt['pred_single_additive'].to_numpy(float))
        c_a = _align_id(key_sp, kt, dt['pred_combined'].to_numpy(float))
        arrs.append(np.where(nmut == 1, s_a, c_a))
    return np.vstack(arrs)


def _load_me_range(base_dir: Path, key_sp: np.ndarray, nmut: np.ndarray) -> np.ndarray:
    arrs = []
    for sd in (1, 2, 3):
        d1 = pd.read_csv(base_dir / 'stage1' / f'seed{sd}' / 'results_oct06_capped_range_test.csv', low_memory=False)
        k1 = (d1['pdb_id'].astype(str) + '__' + d1['mut_info'].astype(str)).to_numpy(dtype=object)
        a1 = _align_id(key_sp, k1, d1['scores'].to_numpy(float))
        d2 = pd.read_csv(base_dir / 'stage2' / f'seed{sd}' / 'results_oct06_capped_range_test.csv', low_memory=False)
        k2 = (d2['pdb_id'].astype(str) + '__' + d2['mut_info'].astype(str)).to_numpy(dtype=object)
        a2 = _align_id(key_sp, k2, d2['scores'].to_numpy(float))
        arrs.append(np.where(nmut == 1, a1, a2))
    return np.vstack(arrs)


def _fmt_p(p: float, B_val: int) -> str:
    floor = 1.0 / (B_val + 1.0)
    if p <= floor + 1e-12:
        if B_val >= 10000:
            return 'p < 1e-4'
        if B_val >= 1000:
            return 'p < 1e-3'
        return f'p < {floor:.4f}'.rstrip('0')
    if p < 1e-3:
        return f'p = {p:.4f}'
    if p < 0.01:
        return f'p = {p:.3f}'
    return f'p = {p:.2f}'


def _boot_domain_mean(
    val_per_seed: np.ndarray, inv_dom: np.ndarray, n_dom: int,
    cnt: np.ndarray, sw: np.ndarray,
) -> np.ndarray:
    """Exact vectorized joint [domain x 3-seed] bootstrap for row-weighted means."""
    n_d = np.bincount(inv_dom, minlength=n_dom).astype(np.float64)
    N_b = cnt @ n_d  # (B,)
    dom_sums = np.column_stack([np.bincount(inv_dom, weights=val_per_seed[s], minlength=n_dom) for s in range(3)])  # (n_dom, 3)
    means_b = (cnt @ dom_sums) / N_b[:, None]  # (B, 3)
    return np.sum(sw * means_b, axis=1)


def _build_annotation(B: int, boot_lo: dict, paired_map: dict, fam_names: list[str]) -> str:
    lines_a = []
    lines_b = []
    for fam in fam_names:
        mo = boot_lo[(fam, 'orig', 'mean_dG')][0]
        mt = boot_lo[(fam, 'tobit', 'mean_dG')][0]
        bm_o = boot_lo[(fam, 'orig', 'pct_below_m1')][0]
        bm_t = boot_lo[(fam, 'tobit', 'pct_below_m1')][0]
        vm_o = boot_lo[(fam, 'orig', 'viol_mae')][0]
        vm_t = boot_lo[(fam, 'tobit', 'viol_mae')][0]
        fo = boot_lo[(fam, 'orig', 'pct_gt_0_folded')][0]
        ft = boot_lo[(fam, 'tobit', 'pct_gt_0_folded')][0]
        pr_f = paired_map[('lower_dG_lt_-1', fam, 'pct_gt_0_folded')]
        pr_v = paired_map[('lower_dG_lt_-1', fam, 'viol_mae')]
        lines_a.append(
            f"    - {fam}: mean ΔG_pred {mo:+.2f} -> {mt:+.2f} kcal/mol "
            f"(below -1: {bm_o:.1f}% -> {bm_t:.1f}%; violation MAE {vm_o:.2f} -> {vm_t:.2f} kcal/mol, "
            f"Δ = {pr_v['delta']:+.2f}, {_fmt_p(pr_v['p_two'], B)})"
        )
        lines_b.append(
            f"    - {fam}: {fo:.1f}% -> {ft:.1f}% "
            f"(Δ = {pr_f['delta']:+.1f} pp, 95% CI [{pr_f['lo']:+.1f}, {pr_f['hi']:+.1f}] pp, {_fmt_p(pr_f['p_two'], B)})"
        )

    return (
        "Supplementary Figure — Lower-Bounded Range-Tagged MegaScale Stability Under Original/MSE vs. Tobit NLL Retraining\n"
        "=================================================================================================================\n\n"
        "Evaluates whether retraining transfer-learning stability models with ESM-MSR's noisy-floor Tobit NLL\n"
        "(sigma_y = 0.28, mu_f = -0.14, sigma_f = 0.50 kcal/mol, including range-tagged training rows) prevents\n"
        "lower-bounded unfolded MegaScale test variants (measured ΔG < -1 kcal/mol, excluded from standard numeric-ΔΔG\n"
        "evaluation; n = 3,211 [2,223 doubles + 988 singles] across 26 held-out domains; 100% coverage, 3/3 seeds per\n"
        "model) from collapsing into the falsely folded regime (ΔG_pred > 0 kcal/mol). All models use deployed readouts\n"
        "(singles-trained on singles, multi-trained on doubles; raw latent ESM-MSR with no inference-time Tobit link).\n"
        "For ESM-MSR, the canonical naive MSE (no rank) ablation (plain MSE without ListMLE rank loss and excluding\n"
        "range-tagged cells) is compared against default Tobit NLL ESM-MSR.\n\n"
        "Panels:\n"
        "  - a. Predicted absolute stability density ΔG_pred = ΔG_wt + ΔΔG_pred (3-seed mean prediction KDEs; dashed =\n"
        "       Original / MSE loss, solid = Tobit NLL). Uncensored models pile above the ΔG = 0 folding threshold,\n"
        "       whereas Tobit NLL shifts every family sharply leftward across ΔG = 0 toward and below ΔG = -1:\n"
        + '\n'.join(lines_a) + '\n\n'
        "  - b. Falsely predicted folded fraction (ΔG_pred > 0 kcal/mol, %; lower is better; 3-seed mean of per-seed\n"
        f"       fractions with individual seed dots and joint [26 domains × independent 3-seed] 95% CIs, B = {B:,};\n"
        "       two-sided paired p-values shown above brackets). Tobit NLL significantly reduces false-folded\n"
        "       predictions across all four families:\n"
        + '\n'.join(lines_b) + '\n'
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=415)
    args = ap.parse_args()
    B = int(args.B)

    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    ids = sp['id'].astype(str).to_numpy(dtype=object)
    key_sp = (sp['code'].astype(str) + '__' + sp['mut'].astype(str)).to_numpy(dtype=object)
    cens = sp['cens'].to_numpy(int)
    nmut = sp['n_mut'].to_numpy(int)
    dg_wt = sp['dG_wt'].to_numpy(float)
    doms = sp['group'].astype(str).to_numpy()

    mlo = (cens == -1) & np.isfinite(dg_wt)
    mhi = (cens == 1) & np.isfinite(dg_wt)
    print(f'[tobit_range] Lower (< -1): n={mlo.sum():,} ({len(np.unique(doms[mlo]))} domains); '
          f'Upper (> +5): n={mhi.sum():,} ({len(np.unique(doms[mhi]))} domains); B={B:,}', flush=True)

    ff = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0', 'FINAL_p0_naive_norank'])
    msr_tobit = np.where((nmut == 1)[None, :], ff.preds['FINAL_p0:wt'], ff.preds['FINAL_p0:comb'])
    msr_mse   = np.where((nmut == 1)[None, :], ff.preds['FINAL_p0_naive_norank:wt'], ff.preds['FINAL_p0_naive_norank:comb'])

    out_local = results_dir('megascale', split='capped') / 'epistasis' / 'floor_compression'
    orig_pdir = out_local / 'range_tagged_preds'
    unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
    tob_pdir = TDIR / 'range_tagged_preds'

    me_orig     = _load_me_range(orig_pdir / 'mutate_everything', key_sp, nmut)
    tmpnn_orig  = _load_tmpnn_range(orig_pdir / 'thermompnn', key_sp, nmut)
    spurs_orig  = _load_spurs_ms(lambda sd: unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', ids, nmut)
    me_tobit    = _load_me_range(tob_pdir / 'mutate_everything', key_sp, nmut)
    tmpnn_tobit = _load_tmpnn_range(tob_pdir / 'thermompnn', key_sp, nmut)
    spurs_tobit = _load_spurs_ms(lambda sd: TDIR / f'spurs_tobit_s{sd}' / 'tsuboyama_test.csv', ids, nmut)

    FAM_SPECS = [
        ('ESM-MSR', 'Naive MSE vs. Tobit', M.color('ESM-MSR'), msr_mse, msr_tobit),
        ('Mutate Everything', 'Huber vs. Tobit', M.color('MutateEverything'), me_orig, me_tobit),
        ('ThermoMPNN / -D', 'MSE vs. Tobit', M.color('ThermoMPNN'), tmpnn_orig, tmpnn_tobit),
        ('SPURS', 'MSE vs. Tobit', M.color('SPURS'), spurs_orig, spurs_tobit),
    ]

    for fam, _, _, ao, at in FAM_SPECS:
        for lbl, A in (('orig', ao), ('tobit', at)):
            for m_nm, m in (('lower', mlo), ('upper', mhi)):
                cov = [int(np.isfinite(A[s, m]).sum()) for s in range(3)]
                assert all(c == int(m.sum()) for c in cov), f'Coverage gap {fam} {lbl} {m_nm}: {cov}/{m.sum()}'

    u_dom_lo, inv_lo = np.unique(doms[mlo], return_inverse=True)
    u_dom_hi, inv_hi = np.unique(doms[mhi], return_inverse=True)
    n_dom_lo, n_dom_hi = len(u_dom_lo), len(u_dom_hi)

    rng = np.random.default_rng(args.seed)
    cnt_lo = rng.multinomial(n_dom_lo, np.full(n_dom_lo, 1.0 / n_dom_lo), size=B)
    cnt_hi = rng.multinomial(n_dom_hi, np.full(n_dom_hi, 1.0 / n_dom_hi), size=B)
    sw = {(fam, k): rng.multinomial(3, [1/3, 1/3, 1/3], size=B) / 3.0
          for fam, _, _, _, _ in FAM_SPECS for k in ('orig', 'tobit')}

    dg_wt_lo = dg_wt[mlo]
    dg_wt_hi = dg_wt[mhi]

    summary_rows = []
    pval_rows = []
    boot_lo = {}
    boot_hi = {}

    for fam, _, _, ao, at in FAM_SPECS:
        for kind, A in (('orig', ao), ('tobit', at)):
            # Lower-bounded dG < -1
            dg_s = dg_wt_lo[None, :] + A[:, mlo]
            dg_m3 = dg_s.mean(axis=0)
            metrics_lo = {
                'mean_dG':         (dg_s, float(dg_m3.mean())),
                'pct_below_m1':    (100.0 * (dg_s < -1.0).astype(float), float(100.0 * (dg_m3 < -1.0).mean())),
                'pct_gt_0_folded': (100.0 * (dg_s > 0.0).astype(float), float(100.0 * (dg_m3 > 0.0).mean())),
                'viol_mae':        (np.maximum(0.0, dg_s + 1.0), float(np.maximum(0.0, dg_m3 + 1.0).mean())),
            }
            for m_nm, (arr_s, m3_val) in metrics_lo.items():
                ps_v = [float(arr_s[s].mean()) for s in range(3)]
                pt = float(np.mean(ps_v))
                reps = _boot_domain_mean(arr_s, inv_lo, n_dom_lo, cnt_lo, sw[(fam, kind)])
                lo_c, hi_c = np.percentile(reps, [2.5, 97.5])
                boot_lo[(fam, kind, m_nm)] = (pt, ps_v, reps)
                summary_rows.append(dict(
                    subset='lower_dG_lt_-1', n=int(mlo.sum()), n_domains=n_dom_lo,
                    model=fam, variant=kind, metric=m_nm, n_seeds=3, B=B,
                    value=pt, ci_lo=float(lo_c), ci_hi=float(hi_c),
                    seed1=ps_v[0], seed2=ps_v[1], seed3=ps_v[2], curve_mean3_val=m3_val,
                ))

            # Upper-bounded dG > +5 (saved in CSV for completeness)
            dg_sh = dg_wt_hi[None, :] + A[:, mhi]
            dg_m3h = dg_sh.mean(axis=0)
            metrics_hi = {
                'mean_dG':  (dg_sh, float(dg_m3h.mean())),
                'pct_ge_5': (100.0 * (dg_sh >= 5.0).astype(float), float(100.0 * (dg_m3h >= 5.0).mean())),
                'viol_mae': (np.maximum(0.0, 5.0 - dg_sh), float(np.maximum(0.0, 5.0 - dg_m3h).mean())),
            }
            for m_nm, (arr_s, m3_val) in metrics_hi.items():
                ps_v = [float(arr_s[s].mean()) for s in range(3)]
                pt = float(np.mean(ps_v))
                reps = _boot_domain_mean(arr_s, inv_hi, n_dom_hi, cnt_hi, sw[(fam, kind)])
                lo_c, hi_c = np.percentile(reps, [2.5, 97.5])
                boot_hi[(fam, kind, m_nm)] = (pt, ps_v, reps)
                summary_rows.append(dict(
                    subset='upper_dG_gt_+5', n=int(mhi.sum()), n_domains=n_dom_hi,
                    model=fam, variant=kind, metric=m_nm, n_seeds=3, B=B,
                    value=pt, ci_lo=float(lo_c), ci_hi=float(hi_c),
                    seed1=ps_v[0], seed2=ps_v[1], seed3=ps_v[2], curve_mean3_val=m3_val,
                ))

    paired_map = {}
    for sub_nm, bmap, metrics, n_sub, n_d in [
        ('lower_dG_lt_-1', boot_lo, ('mean_dG', 'pct_below_m1', 'pct_gt_0_folded', 'viol_mae'), int(mlo.sum()), n_dom_lo),
        ('upper_dG_gt_+5', boot_hi, ('mean_dG', 'pct_ge_5', 'viol_mae'), int(mhi.sum()), n_dom_hi),
    ]:
        for fam, _, _, _, _ in FAM_SPECS:
            for m_nm in metrics:
                po, _, ro = bmap[(fam, 'orig', m_nm)]
                pt, _, rt = bmap[(fam, 'tobit', m_nm)]
                diff = rt - ro
                delta = pt - po
                lo_c, hi_c = np.percentile(diff, [2.5, 97.5])
                p_two = boot_pvalue(diff, alternative='two-sided')
                p_gt = boot_pvalue(diff, alternative='greater')
                p_lt = boot_pvalue(diff, alternative='less')
                paired_map[(sub_nm, fam, m_nm)] = dict(delta=delta, lo=float(lo_c), hi=float(hi_c), p_two=float(p_two))
                pval_rows.append(dict(
                    comparison_type='tobit_minus_orig', subset=sub_nm, n=n_sub, n_domains=n_d,
                    model=fam, metric=m_nm, B=B, orig_val=po, tobit_val=pt, delta=delta,
                    ci_lo=float(lo_c), ci_hi=float(hi_c), p_two=float(p_two), p_gt=float(p_gt), p_lt=float(p_lt),
                ))

    # Plot clean 2x1 stacked SI figure (no embedded title/caption)
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial'],
        'axes.edgecolor': '#222222',
        'axes.linewidth': 0.9,
        'xtick.color': '#222222',
        'ytick.color': '#222222',
    })

    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(8.8, 9.2), facecolor='white',
        gridspec_kw={'height_ratios': [1.08, 1.0]},
    )
    fig.subplots_adjust(left=0.115, right=0.975, top=0.905, bottom=0.085, hspace=0.34)

    # Panel a: Lower-bounded KDE (dG < -1, n = 3,211)
    gx_lo = np.linspace(-5.6, 3.0, 600)
    ax_a.axvspan(-5.6, -1.0, color='#e8f8f5', alpha=0.55, zorder=0)
    ax_a.axvspan(0.0, 3.0, color='#fdecea', alpha=0.50, zorder=0)
    ax_a.axvline(-1.0, color='#1e8449', ls='--', lw=1.35, zorder=2)
    ax_a.axvline(0.0, color='#c0392b', ls=':', lw=1.35, zorder=2)
    ax_a.grid(True, color=style.GRID, lw=0.6, zorder=0)
    ymax_a = 0.0
    for fam, _, col, ao, at in FAM_SPECS:
        for kind, A, ls, lw, alpha in (('orig', ao, '--', 1.75, 0.78), ('tobit', at, '-', 2.5, 0.96)):
            d = dg_wt_lo + A.mean(axis=0)[mlo]
            kde = gaussian_kde(np.clip(d, -10.0, 4.0), bw_method=0.22)
            yk = kde(gx_lo)
            ymax_a = max(ymax_a, float(yk.max()))
            tag = 'Naive MSE' if (kind == 'orig' and fam == 'ESM-MSR') else ('MSE' if (kind == 'orig' and fam != 'Mutate Everything') else ('Huber' if kind == 'orig' else 'Tobit'))
            lbl = f'{fam} ({tag}: μ={d.mean():+.2f}, >0: {100*(d>0).mean():.0f}%)'
            z = 6 if (fam == 'ESM-MSR' and kind == 'tobit') else (5 if kind == 'tobit' else 3)
            ax_a.plot(gx_lo, yk, color=col, ls=ls, lw=lw, alpha=alpha, label=lbl, zorder=z)
    ax_a.set_xlim(-5.6, 2.95)
    ylim_a = max(0.66, ymax_a * 1.20)
    ax_a.set_ylim(0.0, ylim_a)
    ax_a.set_xlabel('Predicted absolute stability  ΔG_pred = ΔG_wt + ΔΔG_pred  (kcal/mol)', fontsize=9.6)
    ax_a.set_ylabel('Density on lower-bounded\nunfolded variants (ΔG < −1, n = 3,211)', fontsize=9.6)
    ax_a.legend(loc='upper left', fontsize=7.0, handlelength=2.1, frameon=True, facecolor='white', framealpha=0.93, edgecolor='#cccccc')
    ax_a.text(-1.08, ylim_a * 0.95, 'below bound\n(ΔG < −1)', ha='right', va='top', fontsize=7.8, color='#1e8449', fontweight='semibold')
    ax_a.text(2.82, ylim_a * 0.95, 'falsely predicted\nfolded (ΔG > 0)', ha='right', va='top', fontsize=7.8, color='#922b21', fontweight='semibold')
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)

    # Panel b: Falsely predicted folded (ΔG_pred > 0) side-by-side bars
    x = np.arange(len(FAM_SPECS))
    w = 0.35
    m_nm = 'pct_gt_0_folded'
    ylim = (0.0, 108.0)
    vfmt, dfmt = '{:.1f}%', '{:+.1f} pp'

    ax_b.grid(axis='y', color='#e4e4e4', lw=0.7, zorder=0)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.set_ylim(*ylim)
    yrange = ylim[1] - ylim[0]

    for i, (fam, sub_lbl, col, _, _) in enumerate(FAM_SPECS):
        xo, xt = x[i] - w / 2.0 - 0.015, x[i] + w / 2.0 + 0.015
        po, pso, ro = boot_lo[(fam, 'orig', m_nm)]
        pt, pst, rt = boot_lo[(fam, 'tobit', m_nm)]
        lo_o, hi_o = np.percentile(ro, [2.5, 97.5])
        lo_t, hi_t = np.percentile(rt, [2.5, 97.5])

        ax_b.bar(xo, po, width=w, color=col, alpha=0.50, edgecolor=col, lw=1.2, hatch='///', zorder=2)
        ax_b.bar(xt, pt, width=w, color=col, alpha=0.94, edgecolor='#1a1a1a', lw=1.0, zorder=2)
        ax_b.errorbar(xo, po, yerr=[[max(0.0, po - lo_o)], [max(0.0, hi_o - po)]],
                      fmt='none', ecolor='#a61c1c', elinewidth=1.4, capsize=3.5, capthick=1.2, zorder=4)
        ax_b.errorbar(xt, pt, yerr=[[max(0.0, pt - lo_t)], [max(0.0, hi_t - pt)]],
                      fmt='none', ecolor='#a61c1c', elinewidth=1.4, capsize=3.5, capthick=1.2, zorder=4)
        for xpos, ps_vals in ((xo, pso), (xt, pst)):
            offs = np.linspace(-0.085, 0.085, len(ps_vals))
            ax_b.scatter(xpos + offs, ps_vals, s=22, facecolor='white', edgecolor='#1a1a1a', lw=0.9, zorder=5)

        top_o = max(hi_o, max(pso))
        top_t = max(hi_t, max(pst))
        ax_b.text(xo, top_o + 0.016 * yrange, vfmt.format(po), ha='center', va='bottom', fontsize=8.6, color='#333333')
        ax_b.text(xt, top_t + 0.016 * yrange, vfmt.format(pt), ha='center', va='bottom', fontsize=8.6, fontweight='bold', color='#111111')

        pr = paired_map[('lower_dG_lt_-1', fam, m_nm)]
        delta, ci_lo, ci_hi, p_two = pr['delta'], pr['lo'], pr['hi'], pr['p_two']
        sig = (ci_lo > 0) or (ci_hi < 0)
        improved = delta < 0
        brk_col = '#146b3a' if (sig and improved) else ('#a93226' if (sig and not improved) else '#444444')
        y_brk = max(top_o, top_t) + 0.085 * yrange
        h_brk = 0.024 * yrange
        ax_b.plot([xo, xo, xt, xt], [y_brk, y_brk + h_brk, y_brk + h_brk, y_brk], color='#222222', lw=0.95, zorder=5)
        ax_b.text(0.5 * (xo + xt), y_brk + h_brk + 0.012 * yrange,
                  f'Δ = {dfmt.format(delta)}\n({_fmt_p(p_two, B)})',
                  ha='center', va='bottom', fontsize=8.4,
                  fontweight='bold' if sig else 'normal', color=brk_col)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f'{fam}\n({sub_lbl})' for fam, sub_lbl, _, _, _ in FAM_SPECS], fontsize=9.0)
    ax_b.set_ylabel('Falsely predicted folded (ΔG_pred > 0)\non ΔG < −1 variants (%; lower is better)', fontsize=9.6)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])

    top_handles = [
        Line2D([0], [0], color='#444444', ls='--', lw=1.9, label='Original / MSE loss (dashed KDE; hatched bar)'),
        Line2D([0], [0], color='#1a1a1a', ls='-', lw=2.5, label='Tobit NLL (solid KDE & bar; default ESM-MSR)'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor='#1a1a1a', markersize=5.5, label='Individual seeds (n = 3)'),
        Line2D([0], [0], color='#a61c1c', lw=1.6, label=f'95% CI (domain × seed, B = {B:,})'),
    ]
    fig.legend(handles=top_handles, loc='upper center', bbox_to_anchor=(0.54, 0.988),
               ncol=2, frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.4)

    for ax_p, letter in ((ax_a, 'a'), (ax_b, 'b')):
        ax_p.text(-0.115, 1.035, letter, transform=ax_p.transAxes, fontsize=14.5, fontweight='bold', va='bottom', ha='left')

    supp_dir = SUPPLEMENTARY_FIGS_DIR
    supp_dir.mkdir(parents=True, exist_ok=True)
    stem = supp_dir / '_tobit_baselines_range_tagged'
    style.save(fig, stem)
    plt.close(fig)

    atomic_to_csv(pd.DataFrame(summary_rows), supp_dir / 'source_data' / '_tobit_baselines_range_tagged_summary.csv', index=False)
    atomic_to_csv(pd.DataFrame(pval_rows), supp_dir / 'pvalues' / '_tobit_baselines_range_tagged_pvalues.csv', index=False)
    atomic_write_text(
        supp_dir / 'annotations' / '_tobit_baselines_range_tagged.txt',
        _build_annotation(B, boot_lo, paired_map, [f[0] for f in FAM_SPECS]),
    )
    print(f'[tobit_range] Saved {stem}.png/.pdf + source_data + pvalues + annotation (B={B:,})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

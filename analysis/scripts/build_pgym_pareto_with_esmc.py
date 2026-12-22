#!/usr/bin/env python3
"""Render full public ProteinGym 2D Pareto frontier (Biophysical vs. Functional, 176 unseen assays)
including ESMC-600M, ESMC-6B, and fine-tuned ESMC-600M-MSR / ESMC-6B-MSR at σ ∈ {0.5, 1.0}.

Reuses the existing B = 10,000 summary CSVs for the 105 public/baseline/ESM-MSR models and
ESM3 zero-shot family, and evaluates all 6 ESMC models from disk under the identical
official ProteinGym (UniProt_ID, Selection Type) -> category -> macro-average hierarchy
with joint category-stratified bootstrap 95% CIs (default draft B = 100 per Rule 8).

Outputs (clean, no embedded title/footnote per Rule 7):
  analysis/results/00_supplementary_figs/_pgym_pareto_biophys_vs_func_esmc.{png,pdf}
  analysis/results/00_supplementary_figs/annotations/_pgym_pareto_biophys_vs_func_esmc.txt
  analysis/results/00_supplementary_figs/source_data/_pgym_pareto_biophys_vs_func_esmc_sourcedata.csv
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

_SCRIPTS = Path(__file__).resolve().parent
_ANALYSIS = _SCRIPTS.parent
_REPO = _ANALYSIS.parent
for _p in (str(_REPO / 'src'), str(_ANALYSIS), str(_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M, style
from msr_analysis.paths import MSR_ROOT, SUPPLEMENTARY_FIGS_DIR, atomic_to_csv, atomic_write_text
from msr_analysis.proteingym import pgym_reference
from _si_esm3_loaders import (
    ESMC6B_MSR_NAME,
    ESMC6B_MSR_S05_NAME,
    ESMC6B_ZS_NAME,
    ESMC_MSR_NAME,
    ESMC_MSR_S05_NAME,
    ESMC_ZS_NAME,
    _esmc_msr_fam_and_sigma,
    _eval_pgym_dir_single_run,
    load_pgym_per_assay_seeds,
)
from _pareto_view_companions import (
    draw_wt_combined_pair,
    load_wt_vs_combined_companions,
    wt_combined_legend_handles,
)

BIOPHYS_CATS = ('Stability', 'Expression')
FUNC_CATS = ('Activity', 'Binding', 'OrganismalFitness')

ESMC_SPECS = [
    # (loader_name, display_name, family, sigma, color, lbl_color, marker, size)
    (ESMC_ZS_NAME, 'ESMC-600M', 'esmc600m', 0.0, '#c48f00', '#9a6b00', 'o', 46),
    (ESMC_MSR_S05_NAME, 'ESMC-600M-MSR (σ=0.5)', 'esmc600m', 0.5, '#b57f00', '#9a6b00', 'o', 58),
    (ESMC_MSR_NAME, 'ESMC-600M-MSR (σ=1.0)', 'esmc600m', 1.0, '#b57f00', '#9a6b00', 'o', 64),
    (ESMC6B_ZS_NAME, 'ESMC-6B', 'esmc6b', 0.0, '#ad1457', '#880e4f', 'o', 48),
    (ESMC6B_MSR_S05_NAME, 'ESMC-6B-MSR (σ=0.5)', 'esmc6b', 0.5, '#880e4f', '#880e4f', 'o', 60),
    (ESMC6B_MSR_NAME, 'ESMC-6B-MSR (σ=1.0)', 'esmc6b', 1.0, '#880e4f', '#880e4f', 'o', 66),
]


def _macro_group_point_and_boot(
    rho_mat: np.ndarray,
    cats: np.ndarray,
    unips: np.ndarray,
    target_cats: tuple[str, ...],
    B: int,
    seed: int,
) -> tuple[float, float, float]:
    """Compute category-weighted (UniProt_ID -> category -> macro) mean and joint unit x seed 95% CI.

    rho_mat has shape (N_assays, N_seeds).
    """
    n_s = rho_mat.shape[1]
    rng = np.random.default_rng(seed)
    sw = (
        rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=B).astype(np.float64) / float(n_s)
        if n_s > 1 else np.ones((B, 1), dtype=np.float64)
    )
    cat_pts = []
    cat_boots = []
    for ci, c_nm in enumerate(target_cats):
        idx_c = np.flatnonzero(cats == c_nm)
        u_df = pd.DataFrame({'u': unips[idx_c], 'idx': idx_c})
        u_rows = []
        for _, sub in u_df.groupby('u', sort=False):
            arr_u = rho_mat[sub['idx'].to_numpy()]
            with np.errstate(invalid='ignore'):
                u_rows.append(np.nanmean(arr_u, axis=0))
        u_mat = np.asarray(u_rows, dtype=np.float64)  # (U, S)
        # Point estimate: average seeds per unit, then units
        with np.errstate(invalid='ignore'):
            cat_pts.append(float(np.nanmean(np.nanmean(u_mat, axis=1))))
        # Bootstrap: resample units within category x seeds
        U = u_mat.shape[0]
        uw = rng.multinomial(U, np.full(U, 1.0 / U), size=B).astype(np.float64)
        valid = np.isfinite(u_mat).astype(np.float64)
        u0 = np.where(np.isfinite(u_mat), u_mat, 0.0)
        with np.errstate(invalid='ignore', divide='ignore'):
            um = (uw @ u0) / (uw @ valid)  # (B, S)
        fin = np.isfinite(um)
        w_eff = np.where(fin, sw, 0.0)
        cat_boots.append(np.sum(np.where(fin, um, 0.0) * w_eff, axis=1) / np.sum(w_eff, axis=1))
    pt = float(np.mean(cat_pts))
    boot = np.mean(np.stack(cat_boots, axis=0), axis=0)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return pt, float(lo), float(hi)


def _find_pgym_pareto_dir() -> Path:
    cands = [
        MSR_ROOT / 'repo/analysis/results/99_misc/pgym_pareto',
        MSR_ROOT / 'external_results/99_misc/pgym_pareto',
        _REPO / 'analysis/results/99_misc/pgym_pareto',
    ]
    for c in cands:
        if (c / 'pgym_176_all105_summary.csv').exists():
            return c
    raise FileNotFoundError(f'Could not find pgym_176_all105_summary.csv in {cands}')


def _find_wt_vs_comb_csv() -> Path:
    cands = [
        MSR_ROOT / 'external_results/99_misc/pareto_thermo_nonstab/wt_vs_combined_companions.csv',
        MSR_ROOT / 'repo/analysis/results/99_misc/pareto_thermo_nonstab/wt_vs_combined_companions.csv',
    ]
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError('Could not find wt_vs_combined_companions.csv')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates for new ESMC models (default: 100 draft per Rule 8)')
    ap.add_argument('--fast', action='store_true', help='Alias for --B 100')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    pg_dir = _find_pgym_pareto_dir()
    tab = pd.read_csv(pg_dir / 'pgym_176_all105_summary.csv', index_col='model')
    # Drop leaked baselines (ESM3ΔG, ESMtherm) and omitted σ=0.0 baseline from plot & denominator
    tab = tab.drop(index=['ESM3ΔG', 'ESMtherm', 'ESM-MSR (σ=0.0)'], errors='ignore')
    cis_df = pd.read_csv(pg_dir / 'pgym_176_bootstrap_cis.csv')
    ci_map = {(r.model, r.metric): (float(r.lo), float(r.hi)) for r in cis_df.itertuples()}
    esm3_cat = pd.read_csv(pg_dir / 'pgym_176_esm3_catalog_pareto.csv', index_col='model')
    comp = pd.read_csv(_find_wt_vs_comb_csv()).set_index(['model', 'view'])

    # Evaluate the 6 ESMC models on all 176 held-out assays (official UniProt hierarchy)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    assays = list(ref176.index)
    cats = ref176['category'].astype(str).to_numpy()
    unips = ref176['uniprot'].astype(str).to_numpy()

    esmc_rows = []
    for idx_e, (loader_name, disp, fam, sg, col, lcol, mk, sz) in enumerate(ESMC_SPECS):
        rho_df, _, info = load_pgym_per_assay_seeds(loader_name, assays)
        rmat = rho_df.to_numpy(dtype=np.float64)
        bx, blo, bhi = _macro_group_point_and_boot(rmat, cats, unips, BIOPHYS_CATS, B=B, seed=args.seed + 10 * idx_e)
        fy, flo, fhi = _macro_group_point_and_boot(rmat, cats, unips, FUNC_CATS, B=B, seed=args.seed + 10 * idx_e + 1)
        if sg > 0:
            mfam, msg = _esmc_msr_fam_and_sigma(loader_name)
            wt_base = MSR_ROOT / ('final_pgym_wt_sigma0.5' if msg == '0.5' else 'final_pgym_wt') / mfam
            wt_cols = {f's{s}': _eval_pgym_dir_single_run(wt_base / f's{s}', None, assays)[0] for s in (1, 2, 3)}
            wt_rmat = pd.DataFrame(wt_cols, index=assays).to_numpy(dtype=np.float64)
            bx_wt, _, _ = _macro_group_point_and_boot(wt_rmat, cats, unips, BIOPHYS_CATS, B=1, seed=args.seed + 100 + idx_e)
            fy_wt, _, _ = _macro_group_point_and_boot(wt_rmat, cats, unips, FUNC_CATS, B=1, seed=args.seed + 200 + idx_e)
        else:
            bx_wt, fy_wt = bx, fy
        dms_str = str(info.get('n_multi_direct_seeds', info.get('n_multi_direct', 0)))
        esmc_rows.append(dict(
            model=disp, loader_name=loader_name, family=fam, sigma=sg,
            modality='Sequence-only (ESMC)', color=col, lbl_color=lcol, marker=mk, size=sz,
            n_scored=int(info['n_scored']), n_seeds=int(rmat.shape[1]), multi_direct=dms_str,
            Biophys2_macro=bx, Biophys2_lo=blo, Biophys2_hi=bhi,
            Func3_macro=fy, Func3_lo=flo, Func3_hi=fhi,
            Biophys2_wt=bx_wt, Func3_wt=fy_wt,
            B=B,
        ))
        print(f"  {disp:24s} Dual=({bx:.4f}, {fy:.4f})  WT=({bx_wt:.4f}, {fy_wt:.4f})  multi={dms_str}/47", flush=True)
    esmc_df = pd.DataFrame(esmc_rows).set_index('model')

    # Global 2D Pareto frontier across all plotted full-coverage (176-assay) models + ESM3-medium/large (173/176)
    e3_indep_key = 'ESM3-small (indep., pLDDT=1, nocal)'
    all_pts = [(nm, float(tab.loc[nm, 'Biophys2_macro']), float(tab.loc[nm, 'Func3_macro'])) for nm in tab.index]
    for nm, r in esmc_df.iterrows():
        all_pts.append((nm, float(r['Biophys2_macro']), float(r['Func3_macro'])))
    for nm in esm3_cat.index:
        all_pts.append((nm, float(esm3_cat.loc[nm, 'Biophys2_macro']), float(esm3_cat.loc[nm, 'Func3_macro'])))
    pts_arr = np.asarray([[t[1], t[2]] for t in all_pts], dtype=np.float64)
    nd_names = []
    for i in range(len(all_pts)):
        if not any(np.all(pts_arr[j] >= pts_arr[i]) and np.any(pts_arr[j] > pts_arr[i]) for j in range(len(all_pts)) if j != i):
            if all_pts[i][0] not in nd_names:
                nd_names.append(all_pts[i][0])
    pt_lookup = {t[0]: (t[1], t[2]) for t in all_pts}
    pf_sorted = sorted([(nm, pt_lookup[nm][0], pt_lookup[nm][1]) for nm in nd_names], key=lambda t: t[1], reverse=True)
    # Count exact plotted full-coverage models (tab + ESMC + independent ESM3-small-open)
    n_total_models = len(tab) + len(esmc_df) + (1 if e3_indep_key in esm3_cat.index else 0)
    print(f"\nGlobal Pareto frontier ({len(pf_sorted)} of {n_total_models} full-coverage models): {[t[0] for t in pf_sorted]}")

    # Render clean Rule-7 figure truncated at (0.40, 0.30); labels only on frontier + top public of each modality; legend cleanly below plot
    xcol, ycol = 'Biophys2_macro', 'Func3_macro'
    fig, ax = plt.subplots(figsize=(8.4, 6.2), facecolor='white')
    ax.set_xlim(0.40, 0.775)
    ax.set_ylim(0.30, 0.506)

    pub_mod_style = {
        'Sequence-only': dict(color='#b8c0c8', marker='o', s=28, alpha=0.58, zorder=2, label='Public: Sequence-only (46)'),
        'Structure + Sequence (no MSA)': dict(color='#4d90bd', marker='s', s=34, alpha=0.75, zorder=3, label='Public: Structure + Seq., no MSA (26)'),
        'MSA / Retrieval': dict(color='#e08c3a', marker='^', s=36, alpha=0.75, zorder=3, label='Public: MSA / Retrieval (23)'),
    }
    col1_handles = []
    for mod, kw in pub_mod_style.items():
        sub = tab[tab['modality'] == mod]
        if len(sub):
            sub_plot = sub.drop(index=['ProSST-2048'], errors='ignore')
            ax.scatter(sub_plot[xcol], sub_plot[ycol], edgecolors='none', **kw)
            col1_handles.append(
                Line2D([0], [0], marker=kw['marker'], color='none', markerfacecolor=kw['color'],
                       markeredgecolor='none', markersize=6.2, alpha=min(1.0, kw['alpha'] + 0.15), label=kw['label'])
            )

    # Global Pareto staircase
    px = np.asarray([t[1] for t in pf_sorted], dtype=np.float64)
    py = np.asarray([t[2] for t in pf_sorted], dtype=np.float64)
    sx, sy = [px[0]], [py[0]]
    for k in range(len(px) - 1):
        sx.extend([px[k + 1], px[k + 1]])
        sy.extend([py[k], py[k + 1]])
    ax.plot(sx, sy, color='#222222', lw=1.6, ls='-', alpha=0.80, zorder=5)
    col1_handles.append(
        Line2D([0], [0], color='#222222', lw=1.6, ls='-', label=f'Global Pareto frontier ({len(pf_sorted)} of {n_total_models})')
    )

    # Highlight notable public models (VenusREM, VespaG, ProSST-2048)
    for nm, ec, s_sz in (('VenusREM', '#111111', 64), ('VespaG', '#333333', 52)):
        if nm in tab.index:
            m_st = pub_mod_style[tab.loc[nm, 'modality']]
            ax.scatter(tab.loc[nm, xcol], tab.loc[nm, ycol], s=s_sz, marker=m_st['marker'],
                       facecolor=m_st['color'], edgecolor=ec, linewidth=1.1, zorder=7)
    if 'ProSST-2048' in tab.index:
        ax.scatter(
            float(tab.loc['ProSST-2048', xcol]), float(tab.loc['ProSST-2048', ycol]),
            s=56, marker='s', facecolor='#ffffff', edgecolor='#1b4f72', linewidth=1.55, zorder=8,
        )

    # Clean stability baselines inside the (0.40, 0.30) crop (ESM3ΔG and ESMtherm removed; GeoDDG-3D/Rosetta lie just below y=0.30)
    stab_models = [
        ('SPURS', 'SPURS', 's'),
        ('MutateEverything', 'MutateEverything', '^'),
        ('ThermoMPNN', 'ThermoMPNN', 's'),
    ]
    for tab_key, roster_name, mod_marker in stab_models:
        if tab_key not in tab.index:
            continue
        xv, yv = float(tab.loc[tab_key, xcol]), float(tab.loc[tab_key, ycol])
        m_obj = M.BY_NAME[roster_name]
        s_sz = 64 if mod_marker == '^' else 54
        ax.scatter(xv, yv, s=s_sz, marker=mod_marker, facecolor=m_obj.color, edgecolor='#ffffff', linewidth=0.55, zorder=8)

    # ESM-MSR greyscale trajectory: ESM3-small-open -> σ=0.5 -> σ=1.0
    e3_indep_row = esm3_cat.loc[e3_indep_key]
    ax.plot(
        [float(e3_indep_row[xcol]), float(tab.loc['ESM-MSR (σ=0.5)', xcol]), float(tab.loc['ESM-MSR (σ=1.0)', xcol])],
        [float(e3_indep_row[ycol]), float(tab.loc['ESM-MSR (σ=0.5)', ycol]), float(tab.loc['ESM-MSR (σ=1.0)', ycol])],
        color='#555555', lw=1.7, ls=':', alpha=0.90, zorder=6,
    )
    for tab_key, roster_name, comp_key, s_sz in (
        ('ESM-MSR (σ=0.5)', 'ESM-MSR σ=0.5', 'ESM-MSR σ=0.5', 58),
        ('ESM-MSR (σ=1.0)', 'ESM-MSR', 'ESM-MSR', 62),
    ):
        xv, yv = float(tab.loc[tab_key, xcol]), float(tab.loc[tab_key, ycol])
        m_obj = M.BY_NAME[roster_name]
        if (tab_key, xcol) in ci_map and (tab_key, ycol) in ci_map:
            xlo, xhi = ci_map[(tab_key, xcol)]
            ylo, yhi = ci_map[(tab_key, ycol)]
            ax.errorbar(xv, yv, xerr=[[xv - xlo], [xhi - xv]], yerr=[[yv - ylo], [yhi - yv]],
                        fmt='none', ecolor=m_obj.color, elinewidth=1.25, alpha=0.40, capsize=0, zorder=6)
        draw_wt_combined_pair(
            ax,
            float(comp.loc[(comp_key, 'wt'), 'biophys2_seedmean']),
            float(comp.loc[(comp_key, 'wt'), 'func3_seedmean']),
            xv, yv, color=m_obj.color, s_solid=s_sz, s_hollow=s_sz - 6, marker='s',
            solid_edge='#ffffff', solid_lw=0.75, hollow_lw=1.35, z_link=8, z_hollow=9, z_solid=10,
        )

    # ESM3 zero-shot family (plotted cleanly without on-plot labels; listed in legend column 2)
    for e_key, e_col, e_sz in (
        ('ESM3-small (indep., pLDDT=1, nocal)', '#5c6bc0', 54),
        ('ESM3-medium (indep.)', '#3949ab', 58),
        ('ESM3-large (indep.)', '#1a237e', 62),
    ):
        if e_key not in esm3_cat.index:
            continue
        er = esm3_cat.loc[e_key]
        ax.scatter(float(er[xcol]), float(er[ycol]), s=e_sz, marker='s', facecolor=e_col, edgecolor='#ffffff', linewidth=0.7, zorder=10)

    # ESMC-600M (gold) and ESMC-6B (deep berry) trajectories: ZS -> σ=0.5 -> σ=1.0 (deployed WT/dual-view hybrid)
    for fam, tcol, keys in (
        ('esmc600m', '#b57f00', ['ESMC-600M', 'ESMC-600M-MSR (σ=0.5)', 'ESMC-600M-MSR (σ=1.0)']),
        ('esmc6b', '#880e4f', ['ESMC-6B', 'ESMC-6B-MSR (σ=0.5)', 'ESMC-6B-MSR (σ=1.0)']),
    ):
        tx = [float(esmc_df.loc[k, xcol]) for k in keys]
        ty = [float(esmc_df.loc[k, ycol]) for k in keys]
        ax.plot(tx, ty, color=tcol, lw=1.75, ls=':', alpha=0.92, zorder=7)
        for k in keys:
            r = esmc_df.loc[k]
            xv, yv = float(r[xcol]), float(r[ycol])
            is_pf = (k in nd_names)
            if r['sigma'] > 0:
                ax.errorbar(
                    xv, yv,
                    xerr=[[max(0.0, xv - float(r['Biophys2_lo']))], [max(0.0, float(r['Biophys2_hi']) - xv)]],
                    yerr=[[max(0.0, yv - float(r['Func3_lo']))], [max(0.0, float(r['Func3_hi']) - yv)]],
                    fmt='none', ecolor=str(r['color']), elinewidth=1.15, alpha=0.32, capsize=0, zorder=7,
                )
                draw_wt_combined_pair(
                    ax,
                    float(r['Biophys2_wt']), float(r['Func3_wt']),
                    xv, yv, color=str(r['color']), s_solid=float(r['size']) + (12 if is_pf else 0),
                    s_hollow=float(r['size']) - 4, marker=str(r['marker']),
                    solid_edge='#111111' if is_pf else '#ffffff', solid_lw=1.15 if is_pf else 0.70,
                    hollow_edge=str(r['color']), hollow_lw=1.35,
                    z_link=8.5, z_hollow=9.5, z_solid=10.5 if is_pf else 10.0,
                )
            else:
                ax.scatter(
                    xv, yv, s=float(r['size']), marker=str(r['marker']),
                    facecolor=str(r['color']), edgecolor='#ffffff',
                    linewidth=0.70, zorder=9.5,
                )

    # On-plot labels ONLY for global Pareto frontier models + top public model of each modality
    for esmc_k, esmc_lbl, esmc_xy in (
        ('ESMC-6B-MSR (σ=0.5)', 'ESMC-6B-MSR σ = 0.5', (0.668, 0.482)),
        ('ESMC-6B-MSR (σ=1.0)', 'ESMC-6B-MSR σ = 1.0', (0.692, 0.324)),
        ('ESMC-600M-MSR (σ=0.5)', 'ESMC-600M-MSR σ = 0.5', (0.650, 0.340)),
        ('ESMC-600M-MSR (σ=1.0)', 'ESMC-600M-MSR σ = 1.0', (0.692, 0.360)),
    ):
        if esmc_k in nd_names and esmc_k in esmc_df.index:
            r_b = esmc_df.loc[esmc_k]
            ax.annotate(
                esmc_lbl,
                (float(r_b[xcol]), float(r_b[ycol])),
                xytext=esmc_xy, textcoords='data',
                fontsize=7.7, fontweight='bold', color=str(r_b['lbl_color']), ha='left', va='center',
                arrowprops=dict(arrowstyle='-', color=str(r_b['lbl_color']), lw=0.70, alpha=0.85, shrinkA=1.5, shrinkB=4.8),
                bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.35),
                zorder=12,
            )

    label_specs = {
        'ESM-MSR (σ=1.0)': ('ESM-MSR σ = 1.0', (0.700, 0.382), 'bold', '#000000', True, 'data'),
        'ESM-MSR (σ=0.5)': ('ESM-MSR σ = 0.5', (0.680, 0.440), 'bold', '#333333', True, 'data'),
        'VenusREM': ('VenusREM\n(top MSA)', (12, 14), 'bold', '#8a4b00', True, 'offset points'),
        'S3F_MSA': ('S3F_MSA', (-14, 14), 'semibold', '#8a4b00', True, 'offset points'),
        'ProSST-2048': ('ProSST-2048\n(top no-MSA)', (0.625, 0.464), 'semibold', '#1b4f72', True, 'data'),
        'VespaG': ('VespaG\n(top seq-only)', (-42, 14), 'bold', '#444444', True, 'offset points'),
    }
    for nm, (txt, (dx, dy), fw, col_t, use_arrow, coord_mode) in label_specs.items():
        if nm not in tab.index:
            continue
        xv, yv = float(tab.loc[nm, xcol]), float(tab.loc[nm, ycol])
        if coord_mode == 'data':
            ha, va = 'left', 'center'
        else:
            ha = 'left' if dx >= 0 else 'right'
            va = 'bottom' if dy > 2 else ('top' if dy < -2 else 'center')
        ax.annotate(
            txt, (xv, yv), xytext=(dx, dy), textcoords=coord_mode,
            fontsize=7.7, fontweight=fw, color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.64, shrinkA=1, shrinkB=4) if use_arrow else None,
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.38),
            zorder=11,
        )

    # Balanced 3-column legend positioned cleanly below the (0.40, 0.30) axes so no point or whisker is covered
    col1_handles.extend([
        Line2D([0], [0], marker='o', color='#b57f00', ls=':', lw=1.6, ms=5.8, mfc='#b57f00', mec='none', label='ESMC-600M → MSR (σ = 0.5, 1.0)'),
        Line2D([0], [0], marker='o', color='#880e4f', ls=':', lw=1.6, ms=5.8, mfc='#880e4f', mec='none', label='ESMC-6B → MSR (σ = 0.5, 1.0)'),
    ])
    col1_handles.extend([
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#ffffff', markeredgecolor='#333333',
               markeredgewidth=1.3, markersize=5.4, label='WT-view / additive (ProSST, all MSR)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#333333', markeredgecolor='#ffffff',
               markeredgewidth=0.6, markersize=5.7, label='Combined / Dual-view (all MSR)'),
    ])

    col2_handles = [
        Line2D([0], [0], marker='s', color='#555555', ls=':', lw=1.5, ms=5.8, mfc='#5c6bc0', mec='none', label='ESM3-small-open (→ MSR)'),
        Line2D([0], [0], marker='s', color='none', ms=6.0, mfc='#3949ab', mec='none', label='ESM3-medium (173/176)'),
        Line2D([0], [0], marker='s', color='none', ms=6.2, mfc='#1a237e', mec='none', label='ESM3-large (173/176)'),
        Line2D([0], [0], marker='s', color='none', ms=6.0, mfc=M.BY_NAME['SPURS'].color, mec='none', label='SPURS'),
        Line2D([0], [0], marker='^', color='none', ms=6.4, mfc=M.BY_NAME['MutateEverything'].color, mec='none', label='Mutate Everything'),
        Line2D([0], [0], marker='s', color='none', ms=6.0, mfc=M.BY_NAME['ThermoMPNN'].color, mec='none', label='ThermoMPNN'),
    ]
    legend_handles = col1_handles + col2_handles

    ax.set_xlabel("Biophysical properties: mean Spearman's ρ\n(Stability [n = 37] & Expression [n = 18])", fontsize=9.8)
    ax.set_ylabel("Functional properties: mean Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])", fontsize=9.8)
    ax.grid(color=style.GRID, lw=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.legend(
        handles=legend_handles, loc='lower center', bbox_to_anchor=(0.52, 0.012), ncol=3, fontsize=7.0,
        frameon=True, facecolor='white', edgecolor='#cccccc',
        borderpad=0.50, labelspacing=0.32, handletextpad=0.45, handlelength=1.9, columnspacing=1.5,
    )
    fig.tight_layout(rect=[0.0, 0.145, 1.0, 1.0])

    out_dir = SUPPLEMENTARY_FIGS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / '_pgym_pareto_biophys_vs_func_esmc'
    style.save(fig, stem)
    plt.close(fig)

    # Source data & companion annotation (Rule 7)
    sd_dir = out_dir / 'source_data'
    ann_dir = out_dir / 'annotations'
    sd_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(esmc_df.reset_index(), sd_dir / '_pgym_pareto_biophys_vs_func_esmc_sourcedata.csv', index=False, float_format='%.5f')

    pf_str = ', '.join(t[0] for t in pf_sorted)
    esmc_lines = '\n'.join(
        f"  - {nm:24s}: Dual = ({r['Biophys2_macro']:.4f} [{r['Biophys2_lo']:.4f}, {r['Biophys2_hi']:.4f}], "
        f"{r['Func3_macro']:.4f} [{r['Func3_lo']:.4f}, {r['Func3_hi']:.4f}]), "
        f"WT-only = ({r['Biophys2_wt']:.4f}, {r['Func3_wt']:.4f}), "
        f"direct multi = {r['multi_direct']}/47 (WT-view fallback elsewhere), seeds = {int(r['n_seeds'])}"
        for nm, r in esmc_df.iterrows()
    )
    tier_tag = f'B={B:,}' if B >= 1000 else f'DRAFT B={B}'
    ann = f"""Supplementary Figure — ProteinGym multi-property Pareto frontier with ESMC family (Biophysical vs. Functional, 176 unseen assays; {tier_tag})
======================================================================================================================================================

Biophysical macro-average Spearman's rho (Stability [37/37] and Expression [18/18]) versus functional macro-average Spearman's rho
(Activity [38], Binding [13], and Organismal fitness [70]) using the official ProteinGym (UniProt_ID, Selection Type) -> category ->
macro-average hierarchy across all {n_total_models} full-coverage models (95 public zero-shot, 5 clean stability baselines, 2 ESM-MSR [σ = 0.5, 1.0],
1 independent-masked ESM3-small-open, and 6 ESMC models). ESM3ΔG and ESMtherm (training overlap with ProteinGym) and ESM-MSR σ = 0.0 (omitted per
analysis conventions) are excluded. ESM3-medium (173/176) and ESM3-large (173/176) are overlaid as independent-masked true zero-shot references.
On-plot labels are shown only for global Pareto frontier models and the top public model of each modality (VenusREM/S3F_MSA, ProSST-2048, VespaG);
non-frontier baseline and ESM3 zero-shot markers are identified in the legend below the plot. ProSST-2048 is shown with its canonical WT-view
additive readout (hollow square), while both WT-view (hollow) and deployed WT/dual-view (solid) markers are shown for all six MSR models
(ESM-MSR, ESMC-600M-MSR, and ESMC-6B-MSR at sigma = 0.5 and 1.0); the Pareto frontier is computed over deployed readouts.
Axes are truncated at (0.40, 0.30); GeoDDG-3D (0.502, 0.296), Rosetta (0.488, 0.293), and lower-scoring public models fall outside the crop.

ESMC-600M (gold, circles; sequence-only) and ESMC-6B (deep berry, circles; sequence-only) trajectories connect independent-masked zero-shot
to fine-tuned MSR models at LoRA scales sigma = 0.5 and 1.0 using deployed WT-view on singles and direct dual-view scoring on
multi-mutant assays (ESMC-600M-MSR and ESMC-6B-MSR: 47/47 across all 3 seeds at both sigma = 0.5 and 1.0; zero-shot ESMC-600M: 47/47).
Colors match Main Figure 3d (gold for ESMC-600M family, deep berry for ESMC-6B family).

Global 2D Pareto frontier ({len(pf_sorted)} of {n_total_models} models): {pf_str}.

ESMC Family Coordinates (95% joint category-stratified [UniProt_ID, Selection Type] x seed bootstrap, {tier_tag}):
{esmc_lines}

Existing 105 public/baseline/ESM-MSR model coordinates and ESM-MSR whiskers are retained from B = 10,000 summary CSVs
(pgym_176_all105_summary.csv, pgym_176_bootstrap_cis.csv, pgym_176_esm3_catalog_pareto.csv).
"""
    atomic_write_text(ann_dir / '_pgym_pareto_biophys_vs_func_esmc.txt', ann)
    print(f'\nWrote {stem}.png, {stem}.pdf, annotation, and source data.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

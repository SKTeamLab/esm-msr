#!/usr/bin/env python3
"""Build Extended Data Fig. 6 (`00_extended_data_figs/extended_data_fig6.{png,pdf}`):
Two-panel ProteinGym public-leaderboard Biophysical vs. Functional Pareto frontier across 176 unseen assays:
  - Panel a: All 106 clean full-coverage single models (95 published ProteinGym v1.3 zero-shot [incl.
    ESM3-small-open and ESMC-600M] + 4 clean stability baselines [Mutate Everything, ThermoMPNN, SPURS,
    Rosetta] + ESM-MSR / ESMC-600M-MSR / ESMC-6B trajectories) plus 2 hosted partial ESM3 models (108 total;
    GeoDDG-3D, ESM3ΔG, and ESMtherm excluded for training overlap).
  - Panel b: All 5,460 unsupervised 2-way within-assay z-score ensembles across 105 clean models, showing
    the 9-vertex global 2-way Pareto frontier (6/9 containing ESM-MSR or ESMC-6B-MSR) and 7-vertex no-MSA frontier.

Reuses the exact precomputed B = 10,000 single-model summary CSVs and B = 1,000 exact 2-way ensemble tables,
and evaluates (or loads from cache) the 6 ESMC single-model coordinates at B = 1,000.

Outputs (clean Rule-7 images; default --out_dir = 00_extended_data_figs):
  analysis/results/00_extended_data_figs/extended_data_fig6.{png,pdf}
  analysis/results/00_extended_data_figs/annotations/extended_data_fig6.txt
  analysis/results/00_extended_data_figs/source_data/extended_data_fig6_esmc_singles.csv
  analysis/results/00_extended_data_figs/source_data/extended_data_fig6_2way_pairs.csv
"""
from __future__ import annotations

import argparse
import os
import pickle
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
from msr_analysis.paths import (
    EXTENDED_DATA_FIGS_DIR,
    MSR_ROOT,
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
)
from msr_analysis.proteingym import pgym_reference
from _pareto_view_companions import draw_wt_combined_pair, load_wt_vs_combined_companions
from build_pgym_pareto_with_esmc import (
    BIOPHYS_CATS,
    ESMC_SPECS,
    FUNC_CATS,
    _find_pgym_pareto_dir,
    _find_wt_vs_comb_csv,
    _macro_group_point_and_boot,
)
from _si_esm3_loaders import _esmc_msr_fam_and_sigma, _eval_pgym_dir_single_run, load_pgym_per_assay_seeds


def _find_2way_dir() -> Path:
    cands = [
        MSR_ROOT / 'external_results/99_misc/pgym_2way_all',
        MSR_ROOT / 'repo/analysis/results/99_misc/pgym_2way_all',
        _REPO / 'analysis/results/99_misc/pgym_2way_all',
    ]
    for c in cands:
        if (c / 'pgym_all107_2way_exact.csv').exists() and (c / 'pgym_all107_singles_exact.csv').exists():
            return c
    raise FileNotFoundError(f'Could not find pgym_all107_{{singles,2way}}_exact.csv in {cands}')


def _load_or_compute_esmc_df(B: int, seed: int, cache_csv: Path, refresh: bool = False) -> pd.DataFrame:
    alt_csvs = [
        cache_csv,
        SUPPLEMENTARY_FIGS_DIR / 'source_data/_pgym_pareto_biophys_vs_func_esmc_sourcedata.csv',
    ]
    if not refresh:
        for p in alt_csvs:
            if p.exists():
                df = pd.read_csv(p).set_index('model')
                if 'B' not in df.columns or int(df['B'].iloc[0]) >= B:
                    print(f'[Panel a] Loaded cached ESMC coordinates from {p}', flush=True)
                    return df

    print(f'[Panel a] Evaluating 6 ESMC models across 176 unseen ProteinGym assays (B={B})...', flush=True)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    assays = list(ref176.index)
    cats = ref176['category'].astype(str).to_numpy()
    unips = ref176['uniprot'].astype(str).to_numpy()

    esmc_rows = []
    for idx_e, (loader_name, disp, fam, sg, col, lcol, mk, sz) in enumerate(ESMC_SPECS):
        rho_df, _, info = load_pgym_per_assay_seeds(loader_name, assays)
        rmat = rho_df.to_numpy(dtype=np.float64)
        bx, blo, bhi = _macro_group_point_and_boot(rmat, cats, unips, BIOPHYS_CATS, B=B, seed=seed + 10 * idx_e)
        fy, flo, fhi = _macro_group_point_and_boot(rmat, cats, unips, FUNC_CATS, B=B, seed=seed + 10 * idx_e + 1)
        if sg > 0:
            mfam, msg = _esmc_msr_fam_and_sigma(loader_name)
            wt_base = MSR_ROOT / ('final_pgym_wt_sigma0.5' if msg == '0.5' else 'final_pgym_wt') / mfam
            wt_cols = {f's{s}': _eval_pgym_dir_single_run(wt_base / f's{s}', None, assays)[0] for s in (1, 2, 3)}
            wt_rmat = pd.DataFrame(wt_cols, index=assays).to_numpy(dtype=np.float64)
            bx_wt, _, _ = _macro_group_point_and_boot(wt_rmat, cats, unips, BIOPHYS_CATS, B=1, seed=seed + 100 + idx_e)
            fy_wt, _, _ = _macro_group_point_and_boot(wt_rmat, cats, unips, FUNC_CATS, B=1, seed=seed + 200 + idx_e)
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
    return pd.DataFrame(esmc_rows).set_index('model')


def _pareto_pts(df_in: pd.DataFrame) -> pd.DataFrame:
    A = df_in[['Biophys2_macro', 'Func3_macro']].to_numpy(float)
    nd = [
        i for i in range(len(A))
        if np.all(np.isfinite(A[i])) and not any(
            np.all(A[j] >= A[i]) and np.any(A[j] > A[i])
            for j in range(len(A)) if j != i and np.all(np.isfinite(A[j]))
        )
    ]
    return df_in.iloc[nd].sort_values('Biophys2_macro', ascending=False)


def _draw_staircase(ax: plt.Axes, df_pf: pd.DataFrame, color: str, ls: str, lw: float, z: int) -> None:
    px = df_pf['Biophys2_macro'].to_numpy(float)
    py = df_pf['Func3_macro'].to_numpy(float)
    sx, sy = [px[0]], [py[0]]
    for k in range(len(px) - 1):
        sx.extend([px[k + 1], px[k + 1]])
        sy.extend([py[k], py[k + 1]])
    ax.plot(sx, sy, color=color, ls=ls, lw=lw, zorder=z)


def build_ed6(B: int = 1000, seed: int = 42, out_dir: Path | None = None, refresh: bool = False) -> Path:
    out_dir = Path(out_dir) if out_dir is not None else EXTENDED_DATA_FIGS_DIR
    sd_dir = out_dir / 'source_data'
    ann_dir = out_dir / 'annotations'
    out_dir.mkdir(parents=True, exist_ok=True)
    sd_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    # Load Panel a data
    pg_dir = _find_pgym_pareto_dir()
    tab = pd.read_csv(pg_dir / 'pgym_176_all105_summary.csv', index_col='model')
    tab = tab.drop(index=['ESM3ΔG', 'ESMtherm', 'GeoDDG-3D', 'ESM-MSR (σ=0.0)'], errors='ignore')
    cis_df = pd.read_csv(pg_dir / 'pgym_176_bootstrap_cis.csv')
    ci_map = {(r.model, r.metric): (float(r.lo), float(r.hi)) for r in cis_df.itertuples()}
    esm3_cat = pd.read_csv(pg_dir / 'pgym_176_esm3_catalog_pareto.csv', index_col='model')
    comp_a = pd.read_csv(_find_wt_vs_comb_csv()).set_index(['model', 'view'])
    esmc_cache = sd_dir / 'extended_data_fig6_esmc_singles.csv'
    esmc_df = _load_or_compute_esmc_df(B=B, seed=seed, cache_csv=esmc_cache, refresh=refresh)
    atomic_to_csv(esmc_df.reset_index(), esmc_cache, index=False, float_format='%.5f')

    # Load Panel b data
    tw_dir = _find_2way_dir()
    bundle_pkl = tw_dir / f'pgym_all107_2way_bundle_B{B}.pkl'
    if bundle_pkl.exists():
        with open(bundle_pkl, 'rb') as fh:
            bundle = pickle.load(fh)
        df_singles = bundle['df_singles']
        df_pairs = bundle['df_pairs']
        B_pairs = int(bundle['B'])
    else:
        df_singles = pd.read_csv(tw_dir / 'pgym_all107_singles_exact.csv')
        df_pairs = pd.read_csv(tw_dir / 'pgym_all107_2way_exact.csv')
        B_pairs = int(df_pairs['B'].iloc[0]) if 'B' in df_pairs.columns and len(df_pairs) else B
    comp_b = load_wt_vs_combined_companions()

    # ------------------------------------------------------------------
    # Build crisp side-by-side 2-panel Extended Data Fig. 6
    # ------------------------------------------------------------------
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(16.6, 7.6), facecolor='white',
        gridspec_kw=dict(width_ratios=[1.0, 1.12], wspace=0.19),
    )

    # ==================================================================
    # Panel a: 106 clean full-coverage single models + 2 hosted ESM3 (108 total)
    # ==================================================================
    xcol, ycol = 'Biophys2_macro', 'Func3_macro'
    e3_indep_key = 'ESM3-small (indep., pLDDT=1, nocal)'
    all_pts = [(nm, float(tab.loc[nm, xcol]), float(tab.loc[nm, ycol])) for nm in tab.index]
    for nm, r in esmc_df.iterrows():
        all_pts.append((nm, float(r[xcol]), float(r[ycol])))
    for nm in esm3_cat.index:
        if nm == 'ESM3-small (unmasked, pLDDT=0, cal.)':
            continue
        all_pts.append((nm, float(esm3_cat.loc[nm, xcol]), float(esm3_cat.loc[nm, ycol])))
    pts_arr = np.asarray([[t[1], t[2]] for t in all_pts], dtype=np.float64)
    nd_names = []
    for i in range(len(all_pts)):
        if not any(np.all(pts_arr[j] >= pts_arr[i]) and np.any(pts_arr[j] > pts_arr[i]) for j in range(len(all_pts)) if j != i):
            if all_pts[i][0] not in nd_names:
                nd_names.append(all_pts[i][0])
    pt_lookup = {t[0]: (t[1], t[2]) for t in all_pts}
    pf_sorted = sorted([(nm, pt_lookup[nm][0], pt_lookup[nm][1]) for nm in nd_names], key=lambda t: t[1], reverse=True)
    # Exact deduplicated clean counts: tab already includes published ESM3 and ESMC-600M
    n_full_clean = len(tab) + sum(1 for k in esmc_df.index if k not in tab.index)
    n_hosted_partial = sum(1 for k in ('ESM3-medium (indep.)', 'ESM3-large (indep.)') if k in esm3_cat.index)
    n_total_models = n_full_clean + n_hosted_partial

    axa.set_xlim(0.40, 0.790)
    axa.set_ylim(0.30, 0.506)

    pub_mod_style = {
        'Sequence-only': dict(color='#b8c0c8', marker='o', s=28, alpha=0.58, zorder=2, label='Public: Sequence-only (46)'),
        'Structure + Sequence (no MSA)': dict(color='#4d90bd', marker='s', s=34, alpha=0.75, zorder=3, label='Public: Structure + Seq., no MSA (26)'),
        'MSA / Retrieval': dict(color='#e08c3a', marker='^', s=36, alpha=0.75, zorder=3, label='Public: MSA / Retrieval (23)'),
    }
    leg_a = []
    for mod, kw in pub_mod_style.items():
        sub = tab[tab['modality'] == mod]
        if len(sub):
            sub_plot = sub.drop(index=['ProSST-2048'], errors='ignore')
            axa.scatter(sub_plot[xcol], sub_plot[ycol], edgecolors='none', **kw)
            leg_a.append(
                Line2D([0], [0], marker=kw['marker'], color='none', markerfacecolor=kw['color'],
                       markeredgecolor='none', markersize=6.2, alpha=min(1.0, kw['alpha'] + 0.15), label=kw['label'])
            )

    px = np.asarray([t[1] for t in pf_sorted], dtype=np.float64)
    py = np.asarray([t[2] for t in pf_sorted], dtype=np.float64)
    sx, sy = [px[0]], [py[0]]
    for k in range(len(px) - 1):
        sx.extend([px[k + 1], px[k + 1]])
        sy.extend([py[k], py[k + 1]])
    axa.plot(sx, sy, color='#222222', lw=1.65, ls='-', alpha=0.82, zorder=5)
    leg_a.append(
        Line2D([0], [0], color='#222222', lw=1.65, ls='-', label=f'Global Pareto frontier ({len(pf_sorted)} of {n_total_models})')
    )

    for nm, ec, s_sz in (('VenusREM', '#111111', 64), ('VespaG', '#333333', 52)):
        if nm in tab.index:
            m_st = pub_mod_style[tab.loc[nm, 'modality']]
            axa.scatter(tab.loc[nm, xcol], tab.loc[nm, ycol], s=s_sz, marker=m_st['marker'],
                        facecolor=m_st['color'], edgecolor=ec, linewidth=1.1, zorder=7)
    if 'ProSST-2048' in tab.index:
        axa.scatter(
            float(tab.loc['ProSST-2048', xcol]), float(tab.loc['ProSST-2048', ycol]),
            s=56, marker='s', facecolor='#ffffff', edgecolor='#1b4f72', linewidth=1.55, zorder=8,
        )

    for tab_key, roster_name, mod_marker in (
        ('SPURS', 'SPURS', 's'),
        ('MutateEverything', 'MutateEverything', '^'),
        ('ThermoMPNN', 'ThermoMPNN', 's'),
    ):
        if tab_key not in tab.index:
            continue
        xv, yv = float(tab.loc[tab_key, xcol]), float(tab.loc[tab_key, ycol])
        m_obj = M.BY_NAME[roster_name]
        s_sz = 64 if mod_marker == '^' else 54
        axa.scatter(xv, yv, s=s_sz, marker=mod_marker, facecolor=m_obj.color, edgecolor='#ffffff', linewidth=0.55, zorder=8)

    e3_indep_row = esm3_cat.loc[e3_indep_key]
    axa.plot(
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
            axa.errorbar(xv, yv, xerr=[[xv - xlo], [xhi - xv]], yerr=[[yv - ylo], [yhi - yv]],
                         fmt='none', ecolor=m_obj.color, elinewidth=1.25, alpha=0.40, capsize=0, zorder=6)
        draw_wt_combined_pair(
            axa,
            float(comp_a.loc[(comp_key, 'wt'), 'biophys2_seedmean']),
            float(comp_a.loc[(comp_key, 'wt'), 'func3_seedmean']),
            xv, yv, color=m_obj.color, s_solid=s_sz, s_hollow=s_sz - 6, marker='s',
            solid_edge='#ffffff', solid_lw=0.75, hollow_lw=1.35, z_link=8, z_hollow=9, z_solid=10,
        )

    for e_key, e_col, e_sz in (
        ('ESM3-small (indep., pLDDT=1, nocal)', '#5c6bc0', 54),
        ('ESM3-medium (indep.)', '#3949ab', 58),
        ('ESM3-large (indep.)', '#1a237e', 62),
    ):
        if e_key in esm3_cat.index:
            er = esm3_cat.loc[e_key]
            axa.scatter(float(er[xcol]), float(er[ycol]), s=e_sz, marker='s', facecolor=e_col, edgecolor='#ffffff', linewidth=0.7, zorder=10)

    for fam, tcol, keys in (
        ('esmc600m', '#b57f00', ['ESMC-600M', 'ESMC-600M-MSR (σ=0.5)', 'ESMC-600M-MSR (σ=1.0)']),
        ('esmc6b', '#880e4f', ['ESMC-6B', 'ESMC-6B-MSR (σ=0.5)', 'ESMC-6B-MSR (σ=1.0)']),
    ):
        tx = [float(esmc_df.loc[k, xcol]) for k in keys]
        ty = [float(esmc_df.loc[k, ycol]) for k in keys]
        axa.plot(tx, ty, color=tcol, lw=1.75, ls=':', alpha=0.92, zorder=7)
        for k in keys:
            r = esmc_df.loc[k]
            xv, yv = float(r[xcol]), float(r[ycol])
            is_pf = (k in nd_names)
            if r['sigma'] > 0:
                axa.errorbar(
                    xv, yv,
                    xerr=[[max(0.0, xv - float(r['Biophys2_lo']))], [max(0.0, float(r['Biophys2_hi']) - xv)]],
                    yerr=[[max(0.0, yv - float(r['Func3_lo']))], [max(0.0, float(r['Func3_hi']) - yv)]],
                    fmt='none', ecolor=str(r['color']), elinewidth=1.15, alpha=0.32, capsize=0, zorder=7,
                )
                draw_wt_combined_pair(
                    axa,
                    float(r['Biophys2_wt']), float(r['Func3_wt']),
                    xv, yv, color=str(r['color']), s_solid=float(r['size']) + (12 if is_pf else 0),
                    s_hollow=float(r['size']) - 4, marker=str(r['marker']),
                    solid_edge='#111111' if is_pf else '#ffffff', solid_lw=1.15 if is_pf else 0.70,
                    hollow_edge=str(r['color']), hollow_lw=1.35,
                    z_link=8.5, z_hollow=9.5, z_solid=10.5 if is_pf else 10.0,
                )
            else:
                axa.scatter(
                    xv, yv, s=float(r['size']), marker=str(r['marker']),
                    facecolor=str(r['color']), edgecolor='#ffffff',
                    linewidth=0.70, zorder=9.5,
                )

    for esmc_k, esmc_lbl, esmc_xy in (
        ('ESMC-6B-MSR (σ=1.0)', 'ESMC-6B-MSR σ = 1.0', (0.692, 0.320)),
    ):
        if esmc_k in nd_names and esmc_k in esmc_df.index:
            r_b = esmc_df.loc[esmc_k]
            axa.annotate(
                esmc_lbl,
                (float(r_b[xcol]), float(r_b[ycol])),
                xytext=esmc_xy, textcoords='data',
                fontsize=8.8, fontweight='bold', color=str(r_b['lbl_color']), ha='left', va='center',
                arrowprops=dict(arrowstyle='-', color=str(r_b['lbl_color']), lw=0.72, alpha=0.85, shrinkA=1.5, shrinkB=4.8),
                bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.35),
                zorder=12,
            )

    label_specs_a = {
        'ESM-MSR (σ=1.0)': ('ESM-MSR σ = 1.0', (0.700, 0.379), 'bold', '#000000', True, 'data'),
        'ESM-MSR (σ=0.5)': ('ESM-MSR σ = 0.5', (0.682, 0.444), 'bold', '#333333', True, 'data'),
        'VenusREM': ('VenusREM\n(top MSA)', (12, 12), 'bold', '#8a4b00', True, 'offset points'),
        'S3F_MSA': ('S3F_MSA', (-14, 14), 'semibold', '#8a4b00', True, 'offset points'),
        'ProSST-2048': ('ProSST-2048\n(top no-MSA)', (0.625, 0.464), 'semibold', '#1b4f72', True, 'data'),
        'VespaG': ('VespaG\n(top seq-only)', (-32, 14), 'bold', '#444444', True, 'offset points'),
    }
    for nm, (txt, (dx, dy), fw, col_t, use_arrow, coord_mode) in label_specs_a.items():
        if nm not in tab.index:
            continue
        xv, yv = float(tab.loc[nm, xcol]), float(tab.loc[nm, ycol])
        if coord_mode == 'data':
            ha, va = 'left', 'center'
        else:
            ha = 'left' if dx >= 0 else 'right'
            va = 'bottom' if dy > 2 else ('top' if dy < -2 else 'center')
        axa.annotate(
            txt, (xv, yv), xytext=(dx, dy), textcoords=coord_mode,
            fontsize=8.8, fontweight=fw, color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.66, shrinkA=1, shrinkB=4) if use_arrow else None,
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.36),
            zorder=11,
        )

    leg_a.extend([
        Line2D([0], [0], marker='o', color='#b57f00', ls=':', lw=1.6, ms=5.8, mfc='#b57f00', mec='none', label='ESMC-600M → MSR (σ = 0.5, 1.0)'),
        Line2D([0], [0], marker='o', color='#880e4f', ls=':', lw=1.6, ms=5.8, mfc='#880e4f', mec='none', label='ESMC-6B → MSR (σ = 0.5, 1.0)'),
        Line2D([0], [0], marker='s', color='none', mfc='#ffffff', mec='#333333', mew=1.3, ms=5.4, label='WT-view / additive (ProSST, all MSR)'),
        Line2D([0], [0], marker='s', color='none', mfc='#333333', mec='#ffffff', mew=0.6, ms=5.7, label='Combined / Dual-view (all MSR)'),
        Line2D([0], [0], marker='s', color='#555555', ls=':', lw=1.5, ms=5.8, mfc='#5c6bc0', mec='none', label='ESM3-small-open (→ MSR)'),
        Line2D([0], [0], marker='s', color='none', ms=6.0, mfc='#3949ab', mec='none', label='ESM3-medium (173/176)'),
        Line2D([0], [0], marker='s', color='none', ms=6.2, mfc='#1a237e', mec='none', label='ESM3-large (173/176)'),
        Line2D([0], [0], marker='s', color='none', ms=6.0, mfc=M.BY_NAME['SPURS'].color, mec='none', label='SPURS'),
        Line2D([0], [0], marker='^', color='none', ms=6.4, mfc=M.BY_NAME['MutateEverything'].color, mec='none', label='Mutate Everything'),
        Line2D([0], [0], marker='s', color='none', ms=6.0, mfc=M.BY_NAME['ThermoMPNN'].color, mec='none', label='ThermoMPNN'),
    ])

    axa.set_xlabel("Biophysical properties: mean Spearman's ρ\n(Stability [n = 37] & Expression [n = 18])", fontsize=11.0)
    axa.set_ylabel("Functional properties: mean Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])", fontsize=11.0)
    axa.tick_params(labelsize=9.8)
    axa.grid(color=style.GRID, lw=0.6, zorder=0)
    axa.spines['top'].set_visible(False)
    axa.spines['right'].set_visible(False)

    # ==================================================================
    # Panel b: All 5,460 unsupervised 2-way ensembles across 105 clean models
    # ==================================================================
    axb.set_xlim(0.32, 0.955)
    axb.set_ylim(0.24, 0.592)

    _overlap_exclude = {'GeoDDG-3D', 'ESM3ΔG', 'ESM3ΔG*', 'ESMtherm', 'ESMtherm*'}
    s_clean = df_singles[(~df_singles['has_overlap']) & (~df_singles['model'].isin(_overlap_exclude))].copy()
    p_clean = df_pairs[
        (~df_pairs['has_overlap'])
        & (~df_pairs['model_a'].isin(_overlap_exclude))
        & (~df_pairs['model_b'].isin(_overlap_exclude))
    ].copy()
    atomic_to_csv(p_clean, sd_dir / 'extended_data_fig6_2way_pairs.csv', index=False, float_format='%.6g')

    mod_specs = [
        ('Sequence-only', '#c5ccd3', 'o', 24, 0.55),
        ('Structure + Sequence (no MSA)', '#85b8d9', 's', 28, 0.65),
        ('MSA / Retrieval', '#f0b27a', '^', 30, 0.68),
        ('Stability baseline (clean)', '#7dcea0', 'D', 30, 0.76),
        ('ESM-MSR', '#222222', 's', 48, 0.95),
        ('ESMC-6B-MSR', '#8e1b61', 'o', 48, 0.95),
    ]
    mod_counts: dict[str, int] = {}
    for mod, col, mk, sz, al in mod_specs:
        sub = s_clean[s_clean['modality'] == mod]
        mod_counts[mod] = len(sub)
        if mod in ('ESM-MSR', 'ESMC-6B-MSR'):
            continue
        sub_plot = sub[sub['model'] != 'ProSST-2048'] if mod == 'Structure + Sequence (no MSA)' else sub
        if len(sub_plot):
            axb.scatter(sub_plot[xcol], sub_plot[ycol], c=col, marker=mk, s=sz, alpha=al, edgecolors='none', zorder=2)

    sub_p2048 = s_clean[s_clean['model'] == 'ProSST-2048']
    if len(sub_p2048):
        rp2 = sub_p2048.iloc[0]
        axb.scatter(
            float(rp2[xcol]), float(rp2[ycol]), s=46, marker='s',
            facecolor='#ffffff', edgecolor='#1b4f72', linewidth=1.4, zorder=7,
        )
    for s_nm, comp_key, m_col, mk_shape in (
        ('ESM-MSR σ = 0.5', 'ESM-MSR σ=0.5', '#4d4d4d', 's'),
        ('ESM-MSR', 'ESM-MSR', '#111111', 's'),
        ('ESMC-6B-MSR σ = 0.5', 'ESMC-6B-MSR σ=0.5', '#b84b8a', 'o'),
        ('ESMC-6B-MSR', 'ESMC-6B-MSR', '#8e1b61', 'o'),
    ):
        sub_m = s_clean[s_clean['model'] == s_nm]
        if len(sub_m):
            rm_s = sub_m.iloc[0]
            draw_wt_combined_pair(
                axb,
                float(comp_b.loc[(comp_key, 'wt'), 'biophys2_seedmean']),
                float(comp_b.loc[(comp_key, 'wt'), 'func3_seedmean']),
                float(rm_s[xcol]), float(rm_s[ycol]),
                color=m_col, s_solid=48, s_hollow=44, marker=mk_shape,
                solid_edge='#ffffff', solid_lw=0.70, hollow_lw=1.30,
                z_link=6, z_hollow=7, z_solid=8,
            )

    pf_s = _pareto_pts(s_clean)
    _draw_staircase(axb, pf_s, '#444444', '--', 1.45, 4)

    p_msa = p_clean[p_clean['uses_msa']]
    p_nomsa = p_clean[~p_clean['uses_msa']]
    axb.scatter(p_msa[xcol], p_msa[ycol], c='#e6b0aa', marker='^', s=15, alpha=0.26, edgecolors='none', zorder=3)
    axb.scatter(p_nomsa[xcol], p_nomsa[ycol], c='#a9cce3', marker='s', s=15, alpha=0.28, edgecolors='none', zorder=3)

    pf_p = _pareto_pts(p_clean)
    pf_p_msa = pf_p[pf_p['uses_msa']]
    pf_p_nomsa = _pareto_pts(p_nomsa)
    _draw_staircase(axb, pf_p, '#b03a2e', '-', 1.85, 6)
    _draw_staircase(axb, pf_p_nomsa, '#1f618d', '-', 1.65, 6)

    axb.scatter(pf_p_msa[xcol], pf_p_msa[ycol], c='#b03a2e', marker='^', s=60, edgecolor='#111111', lw=0.8, zorder=8)
    axb.scatter(pf_p_nomsa[xcol], pf_p_nomsa[ycol], c='#1f618d', marker='s', s=52, edgecolor='#111111', lw=0.8, zorder=8)

    # All 9 2-way Pareto frontier vertices annotated cleanly outside the frontier
    pf_ann_specs = [
        ('ProSST-4096', 'S3F_MSA', 'ProSST-4096 + S3F_MSA\n(top functional)', (0.576, 0.532), 'right', 'bottom', '#7b241c'),
        ('ProSST-4096', 'ESM3-large', 'ProSST-4096 + ESM3-large\n(173/176)', (0.616, 0.553), 'left', 'bottom', '#1f618d'),
        ('ProSST-4096', 'VenusREM', 'ProSST-4096 + VenusREM', (0.668, 0.531), 'left', 'bottom', '#7b241c'),
        ('ProSST-4096', 'ESMC-6B-MSR σ = 0.5', 'ProSST-4096 + ESMC-6B-MSR σ = 0.5\n(#2 overall)', (0.706, 0.502), 'left', 'bottom', '#8e1b61'),
        ('ProSST-4096', 'ESM-MSR σ = 0.5', 'ProSST-4096 + ESM-MSR σ = 0.5', (0.726, 0.484), 'left', 'center', '#154360'),
        ('ProSST-4096', 'ESM-MSR', 'ProSST-4096 + ESM-MSR\n(top overall & no-MSA)', (0.728, 0.457), 'left', 'center', '#154360'),
        ('ProSST-4096', 'ESMC-6B-MSR', 'ProSST-4096 + ESMC-6B-MSR', (0.730, 0.429), 'left', 'center', '#8e1b61'),
        ('ESM-MSR σ = 0.5', 'ESMC-6B-MSR', 'ESM-MSR σ = 0.5 + ESMC-6B-MSR', (0.732, 0.404), 'left', 'center', '#8e1b61'),
        ('ESM-MSR', 'ESMC-6B-MSR', 'ESM-MSR + ESMC-6B-MSR\n(top biophysical)', (0.732, 0.381), 'left', 'top', '#8e1b61'),
    ]
    for ma, mb, lbl, (tx, ty), ha, va, col_t in pf_ann_specs:
        sub_p = p_clean[
            ((p_clean['model_a'] == ma) & (p_clean['model_b'] == mb))
            | ((p_clean['model_a'] == mb) & (p_clean['model_b'] == ma))
        ]
        if len(sub_p):
            rp = sub_p.iloc[0]
            axb.annotate(
                lbl, (rp[xcol], rp[ycol]), xytext=(tx, ty), textcoords='data',
                fontsize=8.2, fontweight='bold', color=col_t, ha=ha, va=va,
                arrowprops=dict(arrowstyle='-', color='#666666', lw=0.65, shrinkA=1.2, shrinkB=4.0),
                bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.28), zorder=10,
            )

    # Reference single-model anchors cleanly separated (zero crowding around ESM-MSR σ=0.5)
    single_ann_b = [
        ('S3F_MSA', 'S3F_MSA', (0.494, 0.492), 'right', 'bottom', '#8a4b00'),
        ('VenusREM', 'VenusREM', (0.562, 0.483), 'right', 'bottom', '#8a4b00'),
        ('ProSST-2048', 'ProSST-2048', (0.542, 0.448), 'right', 'center', '#1b4f72'),
        ('ESM-MSR σ = 0.5', 'ESM-MSR σ = 0.5', (0.616, 0.389), 'right', 'top', '#333333'),
        ('ESMC-6B-MSR σ = 0.5', 'ESMC-6B-MSR σ = 0.5', (0.570, 0.409), 'right', 'center', '#8e1b61'),
        ('ESM-MSR', 'ESM-MSR', (0.656, 0.367), 'right', 'top', '#111111'),
        ('ESMC-6B-MSR', 'ESMC-6B-MSR', (0.718, 0.324), 'left', 'top', '#8e1b61'),
        ('Mutate Everything', 'Mutate Everything', (0.584, 0.362), 'right', 'center', '#1e8449'),
        ('SPURS', 'SPURS', (0.584, 0.342), 'right', 'center', '#1e8449'),
        ('ThermoMPNN', 'ThermoMPNN', (0.570, 0.318), 'right', 'center', '#1e8449'),
    ]
    for s_nm, s_lbl, (tx, ty), ha, va, col_t in single_ann_b:
        sub_s = s_clean[s_clean['model'] == s_nm]
        if len(sub_s):
            rs = sub_s.iloc[0]
            axb.annotate(
                s_lbl, (rs[xcol], rs[ycol]), xytext=(tx, ty), textcoords='data',
                fontsize=8.1, fontweight='semibold', color=col_t, ha=ha, va=va,
                arrowprops=dict(arrowstyle='-', color='#888888', lw=0.60, shrinkA=1.2, shrinkB=4.0),
                bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.25), zorder=9,
            )

    axb.set_xlabel("Biophysical properties: mean Spearman's ρ\n(Stability [n = 37] & Expression [n = 18])", fontsize=11.0)
    axb.set_ylabel("Functional properties: mean Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])", fontsize=11.0)
    axb.tick_params(labelsize=9.8)
    axb.grid(color=style.GRID, lw=0.6, zorder=0)
    axb.spines['top'].set_visible(False)
    axb.spines['right'].set_visible(False)

    leg_b = [
        Line2D([0], [0], color='#b03a2e', ls='-', lw=1.85, marker='^', mfc='#b03a2e', mec='#111111', mew=0.7, ms=6.0,
               label=f'2-way Pareto, all ({len(pf_p)} pts; ▲ MSA)'),
        Line2D([0], [0], color='#1f618d', ls='-', lw=1.65, marker='s', mfc='#1f618d', mec='#111111', mew=0.7, ms=5.6,
               label=f'2-way Pareto, no-MSA ({len(pf_p_nomsa)} pts; ■)'),
        Line2D([0], [0], color='#444444', ls='--', lw=1.45,
               label=f'Single-model Pareto ({len(pf_s)} of {len(s_clean)})'),
        Line2D([0], [0], color='none', marker='s', mfc='#a9cce3', mec='none', ms=5.4,
               label='Candidate 2-way pair (■ no-MSA, ▲ MSA)'),
        Line2D([0], [0], color='none', marker='s', mfc='#222222', mec='none', ms=5.8,
               label=f"Single: ESM-MSR ({mod_counts['ESM-MSR']})"),
        Line2D([0], [0], color='none', marker='o', mfc='#8e1b61', mec='none', ms=5.8,
               label=f"Single: ESMC-6B-MSR ({mod_counts['ESMC-6B-MSR']})"),
        Line2D([0], [0], color='none', marker='D', mfc='#7dcea0', mec='none', ms=5.4,
               label=f"Single: Stability baseline ({mod_counts['Stability baseline (clean)']})"),
        Line2D([0], [0], color='none', marker='s', mfc='#85b8d9', mec='none', ms=5.4,
               label=f"Single: Structure + Seq., no MSA ({mod_counts['Structure + Sequence (no MSA)']})"),
        Line2D([0], [0], color='none', marker='^', mfc='#f0b27a', mec='none', ms=5.8,
               label=f"Single: MSA / Retrieval ({mod_counts['MSA / Retrieval']})"),
        Line2D([0], [0], color='none', marker='o', mfc='#c5ccd3', mec='none', ms=5.4,
               label=f"Single: Sequence-only ({mod_counts['Sequence-only']})"),
        Line2D([0], [0], color='none', marker='s', mfc='#ffffff', mec='#333333', mew=1.25, ms=5.4,
               label='WT-view / additive (open; filled = combined)'),
    ]

    # Layout + dedicated bottom legends cleanly aligned beneath each panel + bold panel letters a, b
    fig.subplots_adjust(left=0.064, right=0.985, top=0.945, bottom=0.295, wspace=0.185)
    pa = axa.get_position()
    pb = axb.get_position()

    axa.legend(
        handles=leg_a, loc='upper center', bbox_to_anchor=(0.48, -0.185), ncol=2, fontsize=8.0,
        frameon=True, facecolor='white', edgecolor='#cccccc',
        borderpad=0.45, labelspacing=0.30, handletextpad=0.45, handlelength=1.8, columnspacing=1.0,
    )
    axb.legend(
        handles=leg_b, loc='upper center', bbox_to_anchor=(0.48, -0.185), ncol=2, fontsize=8.0,
        frameon=True, facecolor='white', edgecolor='#cccccc',
        borderpad=0.45, labelspacing=0.30, handletextpad=0.45, handlelength=1.8, columnspacing=1.0,
    )

    fig.text(pa.x0 - 0.048, pa.y1 + 0.036, 'a', ha='left', va='top', fontsize=16.0, fontweight='bold')
    fig.text(pb.x0 - 0.048, pb.y1 + 0.036, 'b', ha='left', va='top', fontsize=16.0, fontweight='bold')

    stem = out_dir / 'extended_data_fig6'
    style.save(fig, stem)
    plt.close(fig)

    # Write strictly descriptive Nature Methods legend
    n_clean_m = len(s_clean)
    n_clean_p = n_clean_m * (n_clean_m - 1) // 2
    ann = (
        "Extended Data Fig. 6 — Public ProteinGym v1.3 biophysical versus functional Pareto frontiers for single models and unsupervised two-way ensembles.\n\n"
        "Evaluation across 176 held-out ProteinGym v1.3 assays (162 unique UniProt-selection-type units passing the four-part sequence and structure homology filter), "
        "comparing Biophysical macro-average Spearman's ρ (Stability, n = 37; Expression, n = 18) against Functional macro-average Spearman's ρ "
        "(Activity, n = 38; Binding, n = 13; Organismal fitness, n = 70) under the official ProteinGym hierarchy. "
        "Models with documented ProteinGym training overlap (ESM3ΔG, ESMtherm, GeoDDG-3D) are excluded. "
        f"a, Single-model trade-off across {n_full_clean} clean full-coverage models (95 published ProteinGym v1.3 zero-shot models colored by modality "
        "[including ESM3-small-open and ESMC-600M], four clean stability baselines [Mutate Everything, ThermoMPNN, SPURS, and Rosetta], "
        "ESM-MSR at σ = 0.5 and 1.0, ESMC-600M-MSR at σ = 0.5 and 1.0, and ESMC-6B zero-shot and MSR at σ = 0.5 and 1.0), "
        f"together with hosted ESM3-medium and ESM3-large (173/176 assays; {n_total_models} clean single models total). Open and filled markers for ProSST-2048 and MSR models distinguish WT-view additive scoring from "
        "deployed WT/Dual-view scoring on multi-mutant assays; dotted lines trace σ fine-tuning trajectories from each zero-shot backbone; error bars show 95% category-stratified "
        f"[unit × seed] bootstrap confidence intervals (B = 10,000 for ESM-MSR; B = {B:,} for ESMC-MSR); the solid staircase traces the global two-dimensional single-model Pareto frontier ({len(pf_sorted)} of {n_total_models}). "
        "Axes are cropped at (0.40, 0.30), below which Rosetta lies. "
        f"b, Unsupervised equal-weight two-way within-assay z-score ensembles (0.5 * (z_i + z_j); {n_clean_p:,} pairs across {n_clean_m} clean models: "
        "95 published ProteinGym v1.3 models, four clean stability baselines, ESM-MSR and ESMC-6B-MSR at σ = 0.5 and 1.0, and hosted ESM3-medium and ESM3-large [173/176 assays]; "
        "3-seed averaged predictions used for multi-seed MSR models in z-score ensembling). "
        "Light background symbols show candidate two-way pairs (squares, alignment-free; triangles, MSA-dependent) overlaid on individual models from a; "
        f"the dashed staircase reproduces the single-model Pareto frontier ({len(pf_s)} of {n_clean_m}), the crimson solid line traces the global two-way Pareto frontier "
        "(triangles, MSA-dependent; squares, alignment-free), and the blue solid line traces the alignment-free two-way Pareto frontier.\n"
    )
    atomic_write_text(ann_dir / 'extended_data_fig6.txt', ann)
    print(f'[ED Fig. 6] Saved {stem}.{{png,pdf}}, annotation, and source data.', flush=True)
    return stem


def main() -> int:
    ap = argparse.ArgumentParser(description='Build 2-panel Extended Data Fig. 6 (ProteinGym public leaderboard single + 2-way ensemble Pareto).')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', type=Path, default=EXTENDED_DATA_FIGS_DIR)
    ap.add_argument('--refresh', action='store_true')
    args = ap.parse_args()
    build_ed6(B=args.B, seed=args.seed, out_dir=args.out_dir, refresh=args.refresh)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

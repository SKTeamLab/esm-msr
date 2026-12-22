#!/usr/bin/env python3
"""Supplementary Figures — Distinguishing Global Diminishing-Returns Epistasis from Specific Pairwise Interaction.

Evaluates all 43 complete double-mutant site-pair blocks (n = 12,455 doubles, 13 domains) in
the Homology-Restricted MegaScale test set (`tsuboyama_capped_test`) using an identical 3-row
template across transfer-learned models (`esm_msr`, `me`, `tmpnn`, `spurs`):
  a. Diminishing-returns-dominated test pair (2KVS F2-Y63; shared +/-2.2 kcal/mol colorbar across
     all 4 columns), with rows sorted by single-mutant ddG_A and columns sorted by ddG_B so
     additive stability expectation dG_add increases strictly along the diagonal:
     (1) Measured raw delta_ddG, (2) Global diminishing-returns curve f(dG_add),
     (3) Measured double-centered specific residual R_ab, and (4) Model predicted double-centered
     specific residual R_ab.
  b. Specific-interaction-dominated test pair (2KRU D42-K46, WT salt bridge; shared +/-1.0 kcal/mol
     colorbar across all 4 columns) shown across the exact same four panels.
  c. 2D Global vs. Specific variance decomposition across all 43 complete test site-pair blocks,
     colored by the model's per-block scale-normalized epistasis error
     NRMSE = RMSE(delta_ddG) / SD(delta_ddG) (fixed [0.7, 2.5] viridis_r scale; lower = better)
     and sized by block count.

Outputs (for each selected model):
  - analysis/results/00_supplementary_figs/_diminishing_returns_vs_specific_epistasis{suffix}.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_diminishing_returns_vs_specific_epistasis{suffix}.txt
  - analysis/results/01_megascale/epistasis/floor_compression/diminishing_returns_vs_specific_blocks{suffix}.csv
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
from msr_analysis import style
from msr_analysis.data import load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.paths import (
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)


MODEL_SPECS = {
    'esm_msr': dict(
        display='ESM-MSR',
        desc='ESM-MSR (3-seed mean unlinked dual-view minus WT-view additive)',
        suffix='',
        single_key=None,
        double_key=None,
    ),
    'me': dict(
        display='Mutate Everything',
        desc='Mutate Everything (3-seed mean Stage 2 minus Stage 1 additive)',
        suffix='_me',
        single_key='me1',
        double_key='me2',
    ),
    'tmpnn': dict(
        display='ThermoMPNN',
        desc='ThermoMPNN (3-seed mean ThermoMPNN-D minus ThermoMPNN additive)',
        suffix='_tmpnn',
        single_key='tmpnn',
        double_key='tmpnnd',
    ),
    'spurs': dict(
        display='SPURS',
        desc='SPURS (3-seed mean SPURS-multi minus SPURS additive)',
        suffix='_spurs',
        single_key='spurs',
        double_key='spursm',
    ),
}


def _double_center(M: pd.DataFrame) -> pd.DataFrame:
    vals = M.to_numpy(dtype=float)
    grand = float(np.nanmean(vals))
    rm = np.nanmean(vals, axis=1, keepdims=True)
    cm = np.nanmean(vals, axis=0, keepdims=True)
    return pd.DataFrame(vals - rm - cm + grand, index=M.index, columns=M.columns)


def _parse_mut(m: str) -> tuple[str, str, int, int]:
    m1, m2 = m.split(':')
    p1 = int(re.search(r'\d+', m1).group())
    p2 = int(re.search(r'\d+', m2).group())
    return m1, m2, p1, p2


def _build_model_figure(
    model_key: str,
    sp: pd.DataFrame,
    w_pred: np.ndarray,
    c_pred: np.ndarray,
) -> Path:
    spec = MODEL_SPECS[model_key]
    m_disp = spec['display']
    m_desc = spec['desc']
    suffix = spec['suffix']

    s_df = sp[(sp['n_mut'] == 1) & (sp['cens'] == 0) & np.isfinite(sp['y'])].copy()
    s_df['pred_s'] = w_pred[s_df.index]
    s_pred = {(c, m): p for c, m, p in zip(s_df['code'], s_df['mut'], s_df['pred_s'])}
    s_meas = {(c, m): y for c, m, y in zip(s_df['code'], s_df['mut'], s_df['y'])}

    d_df = sp[(sp['n_mut'] == 2) & (sp['cens'] == 0) & np.isfinite(sp['dddG_ML']) & np.isfinite(sp['ddG_additive_ML'])].copy()
    d_df['pred_ab'] = c_pred[d_df.index]

    rows = []
    for _, r in d_df.iterrows():
        m1, m2, p1, p2 = _parse_mut(str(r['mut']))
        code = str(r['code'])
        pa, pb = s_pred.get((code, m1), np.nan), s_pred.get((code, m2), np.nan)
        ya, yb = s_meas.get((code, m1), np.nan), s_meas.get((code, m2), np.nan)
        pab = float(r['pred_ab'])
        if not (np.isfinite(pa) and np.isfinite(pb) and np.isfinite(pab) and np.isfinite(ya) and np.isfinite(yb)):
            continue
        rows.append((
            code, p1, p2, m1[0], m2[0], m1[-1], m2[-1],
            ya, yb,
            float(r['dG_wt']) + float(r['ddG_additive_ML']),
            float(r['dddG_ML']),
            pab - (pa + pb),
        ))
    df = pd.DataFrame(rows, columns=[
        'code', 'p1', 'p2', 'wt1', 'wt2', 'a1', 'a2',
        'ya', 'yb', 'x_exp', 'dddg_exp', 'dddg_pred',
    ])

    df['glob_exp'] = E.smooth_on(df['x_exp'].to_numpy(), df['dddg_exp'].to_numpy(), nbins=25)

    block_stats = []
    block_data = {}
    for (code, p1, p2), g in df.groupby(['code', 'p1', 'p2']):
        if len(g) < 100:
            continue
        ord_a = g.groupby('a1')['ya'].mean().sort_values(ascending=True).index.tolist()
        ord_b = g.groupby('a2')['yb'].mean().sort_values(ascending=True).index.tolist()

        M_raw = g.pivot(index='a1', columns='a2', values='dddg_exp').reindex(index=ord_a, columns=ord_b)
        M_glb = g.pivot(index='a1', columns='a2', values='glob_exp').reindex(index=ord_a, columns=ord_b)
        M_prd = g.pivot(index='a1', columns='a2', values='dddg_pred').reindex(index=ord_a, columns=ord_b)

        M_bey = M_raw - M_glb
        dc_exp = _double_center(M_bey)
        dc_prd = _double_center(M_prd)

        y = g['dddg_exp'].to_numpy()
        p = g['dddg_pred'].to_numpy()
        var_tot = float(np.var(y))
        sd_tot = float(np.sqrt(var_tot))
        var_glob = max(0.0, var_tot - float(np.var(y - g['glob_exp'].to_numpy())))
        ok = np.isfinite(dc_exp.to_numpy()) & np.isfinite(dc_prd.to_numpy())
        var_spec = float(np.var(dc_exp.to_numpy()[ok]))
        rho_cell = float(spearmanr(dc_exp.to_numpy()[ok], dc_prd.to_numpy()[ok])[0]) if np.ptp(dc_prd.to_numpy()[ok]) > 1e-12 else 0.0
        rmse_raw = float(np.sqrt(np.mean((p - y) ** 2)))
        nrmse = float(rmse_raw / sd_tot) if sd_tot > 1e-12 else np.nan

        wt1, wt2 = str(g['wt1'].iloc[0]), str(g['wt2'].iloc[0])
        lbl = f'{code} {wt1}{p1}–{wt2}{p2}'
        key = (code, p1, p2)
        block_stats.append(dict(
            key=key, code=code, pos1=p1, pos2=p2, wt1=wt1, wt2=wt2, label=lbl, n=len(g),
            pct_glob=100.0 * var_glob / var_tot,
            pct_spec=100.0 * var_spec / var_tot,
            sd_tot=sd_tot,
            sd_spec=float(np.sqrt(var_spec)),
            rmse_raw=rmse_raw,
            nrmse=nrmse,
            rho_cell=rho_cell,
            x_med=float(g['x_exp'].median()),
        ))
        block_data[key] = dict(
            label=lbl, n=len(g),
            M_raw=M_raw, M_glb=M_glb, dc_exp=dc_exp, dc_prd=dc_prd,
            pct_glob=100.0 * var_glob / var_tot,
            pct_spec=100.0 * var_spec / var_tot,
            rmse_raw=rmse_raw,
            nrmse=nrmse,
            rho_cell=rho_cell,
        )

    bdf = pd.DataFrame(block_stats)
    r_spec_nrmse = float(spearmanr(bdf['pct_spec'], bdf['nrmse'])[0])
    r_glob_nrmse = float(spearmanr(bdf['pct_glob'], bdf['nrmse'])[0])
    r_spec_rmse = float(spearmanr(bdf['pct_spec'], bdf['rmse_raw'])[0])
    r_glob_rmse = float(spearmanr(bdf['pct_glob'], bdf['rmse_raw'])[0])
    med_nrmse = float(bdf['nrmse'].median())
    mean_rmse = float(bdf['rmse_raw'].mean())
    n_tot_blocks = len(bdf)
    n_tot_doubles = int(len(df))
    print(
        f'[{m_disp}] {n_tot_blocks} blocks (n={n_tot_doubles:,}): '
        f'med(NRMSE)={med_nrmse:.2f}, mean(RMSE)={mean_rmse:.2f}, '
        f'corr(spec, NRMSE)={r_spec_nrmse:+.3f}, corr(glob, NRMSE)={r_glob_nrmse:+.3f}, '
        f'corr(glob, RMSE)={r_glob_rmse:+.3f}'
    )

    fig = plt.figure(figsize=(13.2, 12.2), facecolor='white')
    gs_top = GridSpec(
        2, 5, figure=fig,
        left=0.075, right=0.955, top=0.945, bottom=0.445,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.055],
        wspace=0.14, hspace=0.28,
    )

    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#f2f2f2')

    col_titles = [
        'Measured raw\n' + r'$\delta\Delta\Delta G$',
        'Global diminishing-returns\n' + r'$\hat{f}(\Delta G_{\mathrm{add}})$',
        'Specific residual\n' + r'Measured $R_{ab}$',
        'Specific residual\n' + m_disp + r' $\widehat{R}_{ab}$',
    ]

    showcases = [
        (('2KVS', 2, 63), 'a', 'Diminishing-returns–dominated\n2KVS F2–Y63', 2.2),
        (('2KRU', 42, 46), 'b', 'Specific-interaction–dominated\n2KRU D42–K46 (WT salt bridge)', 1.0),
    ]

    for r_idx, (key, _letter, row_tag, vlim_row) in enumerate(showcases):
        bd = block_data[key]
        mats = [bd['M_raw'], bd['M_glb'], bd['dc_exp'], bd['dc_prd']]
        im_row = None
        for c_idx, mat in enumerate(mats):
            ax = fig.add_subplot(gs_top[r_idx, c_idx])
            arr = mat.to_numpy(dtype=float)
            im = ax.imshow(arr, origin='lower', cmap=cmap, vmin=-vlim_row, vmax=vlim_row, aspect='equal', interpolation='nearest')
            im_row = im

            ax.set_xticks(np.arange(len(mat.columns)))
            ax.set_xticklabels(mat.columns, fontsize=6.4)
            ax.set_yticks(np.arange(len(mat.index)))
            if c_idx == 0:
                ax.set_yticklabels(mat.index, fontsize=6.4)
                ax.set_ylabel(f'{row_tag}\n' + r'Site A (sorted by $\Delta\Delta G_A$ $\rightarrow$)', fontsize=8.4, fontweight='semibold')
            else:
                ax.set_yticklabels([])

            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.4, fontweight='bold', pad=7)
            if r_idx == 1:
                ax.set_xlabel(r'Site B (sorted by $\Delta\Delta G_B$ $\rightarrow$)', fontsize=8.2)

            if c_idx == 0:
                ax.text(0.03, 0.96, f"Global: {bd['pct_glob']:.0f}%\nSpec.: {bd['pct_spec']:.0f}%",
                        transform=ax.transAxes, ha='left', va='top', fontsize=7.6, fontweight='semibold',
                        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#bbbbbb', alpha=0.90))
            elif c_idx == 3:
                ax.text(0.97, 0.03, rf"$\rho_{{\mathrm{{cell}}}} = {bd['rho_cell']:+.2f}$",
                        transform=ax.transAxes, ha='right', va='bottom', fontsize=8.0, fontweight='bold',
                        color='#111111',
                        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#bbbbbb', alpha=0.92))

            if r_idx == 0 and c_idx in (2, 3) and 'C' in mat.index and 'C' in mat.columns:
                yi = list(mat.index).index('C')
                xi = list(mat.columns).index('C')
                ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, ec='#111111', lw=1.4))
                if c_idx == 2:
                    ax.annotate('C:C (+0.91)', xy=(xi, yi), xytext=(xi - 7.5, yi - 4.2),
                                fontsize=7.2, fontweight='bold', color='#111111',
                                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#555555', alpha=0.92),
                                arrowprops=dict(arrowstyle='->', color='#111111', lw=0.9))
            if r_idx == 1 and c_idx in (2, 3) and 'K' in mat.index and 'D' in mat.columns:
                yi = list(mat.index).index('K')
                xi = list(mat.columns).index('D')
                ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, ec='#111111', lw=1.4))
                if c_idx == 2:
                    ax.annotate('K:D swap (+0.72)', xy=(xi, yi), xytext=(xi + 3.2, yi - 4.8),
                                fontsize=7.2, fontweight='bold', color='#111111',
                                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#555555', alpha=0.92),
                                arrowprops=dict(arrowstyle='->', color='#111111', lw=0.9))

        cax = fig.add_subplot(gs_top[r_idx, 4])
        cb = fig.colorbar(im_row, cax=cax)
        cb.set_label('Epistasis / residual\n' + f'(kcal/mol; ±{vlim_row:.1f})', fontsize=8.3)
        cb.ax.tick_params(labelsize=7.8)

    gs_bot = GridSpec(
        1, 2, figure=fig,
        left=0.085, right=0.930, top=0.355, bottom=0.065,
        width_ratios=[1.0, 0.025], wspace=0.03,
    )
    ax_c = fig.add_subplot(gs_bot[0, 0])
    cax_c = fig.add_subplot(gs_bot[0, 1])

    ax_c.axvspan(50, 88, color='#fdecea', alpha=0.32, zorder=0)
    ax_c.axhspan(22, 56, xmin=0, xmax=50 / 88.0, color='#eaf4fc', alpha=0.38, zorder=0)
    ax_c.text(86.2, 1.8, 'Global / diminishing-returns–dominated', ha='right', va='bottom',
              fontsize=8.6, fontweight='semibold', color='#922b21', alpha=0.88)
    ax_c.text(1.8, 54.2, 'Specific-interaction–dominated', ha='left', va='top',
              fontsize=8.6, fontweight='semibold', color='#1f4e78', alpha=0.90)

    sizes = 28.0 + 0.30 * (bdf['n'].to_numpy(float) - 150.0).clip(min=0)
    sc = ax_c.scatter(
        bdf['pct_glob'], bdf['pct_spec'],
        c=bdf['nrmse'], s=sizes, cmap='viridis_r', vmin=0.70, vmax=2.50,
        edgecolor='#222222', linewidth=0.75, alpha=0.92, zorder=4,
    )
    cb_c = fig.colorbar(sc, cax=cax_c, extend='max')
    cb_c.set_label(m_disp + r' epistasis NRMSE  ($\mathrm{RMSE}/\mathrm{SD}$; lower better)', fontsize=8.8)
    cb_c.ax.tick_params(labelsize=8.4)

    for key, col_ring in ((('2KVS', 2, 63), '#c0392b'), (('2KRU', 42, 46), '#1d4ed8')):
        row = bdf[bdf['key'] == key].iloc[0]
        ax_c.scatter([row['pct_glob']], [row['pct_spec']], s=190, facecolors='none',
                     edgecolors=col_ring, linewidths=2.2, zorder=5)

    callouts = {
        ('2KVS', 2, 63): ('2KVS F2–Y63 (a)', (-13.5, 13.5), '#922b21', False),
        ('2KRU', 42, 46): ('2KRU D42–K46 (b)', (10.5, -2.5), '#1d4ed8', False),
        ('2D1U', 61, 71): ('2D1U K61–E71', (5.0, 12.5), '#111111', True),
        ('3ZGK', 42, 45): ('3ZGK T42–Q45', (2.0, 14.5), '#111111', True),
        ('HHH_rd1_0244', 17, 20): ('HHH_rd1_0244 S17–E20', (9.5, 2.0), '#111111', False),
        ('2L09', 5, 7): ('2L09 5–7', (10.0, -0.5), '#333333', False),
        ('3DKM', 15, 36): ('3DKM 15–36', (-6.5, 14.0), '#333333', False),
    }
    for key, (base_txt, (dx, dy), col_t, show_val) in callouts.items():
        sub = bdf[bdf['key'] == key]
        if sub.empty:
            continue
        r = sub.iloc[0]
        txt = f"{base_txt}\n(NRMSE={r['nrmse']:.2f})" if show_val else base_txt
        ax_c.annotate(
            txt,
            xy=(r['pct_glob'], r['pct_spec']),
            xytext=(r['pct_glob'] + dx, r['pct_spec'] + dy),
            fontsize=8.0, fontweight='bold' if col_t != '#333333' else 'normal',
            color=col_t,
            bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='#cccccc', alpha=0.92),
            arrowprops=dict(arrowstyle='->', color=col_t, lw=0.9, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    ax_c.text(
        0.985, 0.96,
        f'{n_tot_blocks} complete test site-pair blocks (n = {n_tot_doubles:,})\n'
        f'Median NRMSE = {med_nrmse:.2f} (Mean RMSE = {mean_rmse:.2f} kcal/mol)\n'
        rf"Spearman's $\rho$($\%$ specific, NRMSE) = {r_spec_nrmse:+.2f}" + '\n'
        rf"Spearman's $\rho$($\%$ global, NRMSE) = {r_glob_nrmse:+.2f}",
        transform=ax_c.transAxes, ha='right', va='top', fontsize=8.1,
        bbox=dict(boxstyle='round,pad=0.30', fc='white', ec='#bbbbbb', alpha=0.94),
        zorder=7,
    )

    ax_c.set_xlim(-2, 88)
    ax_c.set_ylim(0, 56)
    ax_c.set_xlabel(r'Global diminishing-returns variance share  $\mathrm{Var}(\hat{f}(\Delta G_{\mathrm{add}}))\,/\,\mathrm{Var}(\delta\Delta\Delta G)$  (%)', fontsize=9.8)
    ax_c.set_ylabel('Specific pairwise variance share\n' + r'$\mathrm{Var}(R_{ab})\,/\,\mathrm{Var}(\delta\Delta\Delta G)$  (%)', fontsize=9.6)
    ax_c.grid(True, color=style.GRID, lw=0.7, zorder=1)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)

    fig.canvas.draw()
    fig.text(0.012, 0.972, 'a', ha='left', va='top', fontsize=17, fontweight='bold')
    fig.text(0.012, 0.692, 'b', ha='left', va='top', fontsize=17, fontweight='bold')
    fig.text(0.012, 0.378, 'c', ha='left', va='top', fontsize=17, fontweight='bold')

    out_local = results_dir('megascale', split='capped') / 'epistasis' / 'floor_compression'
    out_local.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(
        bdf.drop(columns=['key']).sort_values('nrmse', ascending=True),
        out_local / f'diminishing_returns_vs_specific_blocks{suffix}.csv',
        index=False,
        float_format='%.5f',
    )

    SUPPLEMENTARY_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    ann_dir = SUPPLEMENTARY_FIGS_DIR / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    supp_stem = SUPPLEMENTARY_FIGS_DIR / f'_diminishing_returns_vs_specific_epistasis{suffix}'
    style.save(fig, supp_stem)

    b_kvs = block_data[('2KVS', 2, 63)]
    b_kru = block_data[('2KRU', 42, 46)]
    ann_txt = f"""Supplementary Figure — Global Diminishing-Returns vs. Specific Pairwise Epistasis ({m_disp})
===========================================================================================================

Evaluated identically for {m_desc} across all {n_tot_blocks} complete double-mutant site-pair blocks
(n = {n_tot_doubles:,} doubles across 13 held-out domains) in the Homology-Restricted MegaScale test set,
using identical per-row color scales (±2.2 kcal/mol in a; ±1.0 kcal/mol in b) and an identical Panel c
scale-normalized epistasis error colorbar (NRMSE = RMSE(δΔΔG) / SD(δΔΔG) on [0.7, 2.5], viridis_r,
lower = better) for direct side-by-side comparison across transfer-learned models.

  - a. Diminishing-returns-dominated test pair (2KVS F2–Y63, n = {b_kvs['n']}; {b_kvs['pct_glob']:.1f}% global
       variance, {b_kvs['pct_spec']:.1f}% specific variance; ±2.2 kcal/mol shared scale). Rows sorted by
       ΔΔG_A and columns by ΔΔG_B: (1) measured raw δΔΔG, (2) 1D global diminishing-returns curve f(ΔG_add),
       (3) measured double-centered specific residual R_ab, and (4) {m_disp} double-centered specific
       residual (Spearman's ρ_cell = {b_kvs['rho_cell']:+.2f}; block raw RMSE = {b_kvs['rmse_raw']:.2f} kcal/mol,
       NRMSE = {b_kvs['nrmse']:.2f}).
  - b. Specific-interaction-dominated test pair (2KRU D42–K46, wild-type salt bridge, n = {b_kru['n']};
       {b_kru['pct_glob']:.1f}% global variance, {b_kru['pct_spec']:.1f}% specific variance; ±1.0 kcal/mol
       shared scale). Panels as in (a); {m_disp} achieves Spearman's ρ_cell = {b_kru['rho_cell']:+.2f}
       (block raw RMSE = {b_kru['rmse_raw']:.2f} kcal/mol, NRMSE = {b_kru['nrmse']:.2f}).
  - c. 2D global vs. specific variance decomposition across all {n_tot_blocks} complete test site-pair blocks
       colored by {m_disp} per-block scale-normalized epistasis error NRMSE = RMSE(δΔΔG) / SD(δΔΔG)
       (median NRMSE = {med_nrmse:.2f}; mean raw RMSE = {mean_rmse:.2f} kcal/mol;
       Spearman's ρ(% specific, NRMSE) = {r_spec_nrmse:+.2f}; Spearman's ρ(% global, NRMSE) = {r_glob_nrmse:+.2f};
       Spearman's ρ(% specific, raw RMSE) = {r_spec_rmse:+.2f}; Spearman's ρ(% global, raw RMSE) = {r_glob_rmse:+.2f}).
"""
    atomic_write_text(ann_dir / f'_diminishing_returns_vs_specific_epistasis{suffix}.txt', ann_txt)
    print(f'Saved supplementary figure to: {supp_stem}.png / .pdf')
    return supp_stem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--models', nargs='+', choices=tuple(MODEL_SPECS.keys()) + ('all',),
        default=['all'],
        help='Models to render (default: all).',
    )
    args = ap.parse_args()
    selected = list(MODEL_SPECS.keys()) if 'all' in args.models else list(dict.fromkeys(args.models))

    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    f_fin = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0']) if 'esm_msr' in selected else None

    for mk in selected:
        if mk == 'esm_msr':
            w_p = np.mean([f_fin.preds['FINAL_p0:wt'][s] for s in range(3)], axis=0)
            c_p = np.mean([f_fin.preds['FINAL_p0:comb'][s] for s in range(3)], axis=0)
        else:
            spec = MODEL_SPECS[mk]
            w_p = np.mean(fr.preds[spec['single_key']], axis=0)
            c_p = np.mean(fr.preds[spec['double_key']], axis=0)
        _build_model_figure(mk, sp, w_p, c_p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

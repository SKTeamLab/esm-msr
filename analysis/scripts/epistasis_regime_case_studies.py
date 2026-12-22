#!/usr/bin/env python3
"""Supplementary Figures — Three Fully Characterized Epistasis-Regime Case Studies (Exact Main Fig. 2h).

Selects three exemplars objectively from the fully / near-fully characterized pool (>= 95%
complete, n >= 343 / 361 uncensored doubles — yielding the 12 blocks with n >= 350 / 361,
>= 97.0% complete) within the Homology-Restricted MegaScale test set (n = 12,455 doubles,
43 complete blocks across 13 domains):
  1. Most specific-interaction-dominated (rank 1/12 by % specific; rank 1/43 overall):
     2L09 T5-E7 (n = 359/361, 99.4% complete; 49.7% specific, 5.7% global).
  2. Most global diminishing-returns-dominated (rank 1/12 by % global):
     3DKM D21-K65 (n = 350/361, 97.0% complete; 70.6% global, 7.9% specific).
  3. Representative median block (closest in the >= 95% complete pool to the 43-block 2D median
     of 43.2% global / 18.2% specific):
     3ZGK E11-Y41 (n = 361/361, 100.0% complete; 36.0% global, 18.2% specific).

Mathematically identical to Main Figure 2h (`cell_mag_pooled` in `msr_analysis/epistasis.py`):
  - Exact `EPI.make_epi_table` + `E.cell_inputs(t, 'epi')` (subtracting E[dddG | x] on measured
    dG_add for ground truth with E.SMOOTH_BINS = 25 across all n = 12,455 doubles, while passing
    unsmoothed predicted epistasis d = dddG' directly on the model side), using canonical unfrozen
    SPURS and the exact 9 main-text model specifications from `p06_epistasis_hierarchy.py`.
  - Exact 8-iteration NaN-aware double-centering (`EPI._dc_nan`, pruning rows/cols with < 3 cells).
  - Replicate-seeded models report exact seed-mean Spearman's rho_cell and seed-mean double-centered
    residual heatmaps.
  - Any uncharacterized cells are cleanly crossed out with 'x' markers on a white background.

Outputs:
  - analysis/results/00_supplementary_figs/_epi_case_1_specific_2L09_T5_E7.{png,pdf}
  - analysis/results/00_supplementary_figs/_epi_case_2_global_3DKM_D21_K65.{png,pdf}
  - analysis/results/00_supplementary_figs/_epi_case_3_median_3ZGK_E11_Y41.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_epi_case_*.txt
  - analysis/results/01_megascale/epistasis/floor_compression/epistasis_regime_case_studies_summary.csv
"""
from __future__ import annotations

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

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import epistasis as EPI
from msr_analysis import style
from msr_analysis.data import _align_id, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.paths import (
    BASE,
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)


CASE_SPECS = [
    dict(
        stem='_epi_case_1_specific_2L09_T5_E7',
        code='2L09', pos1=5, pos2=7, wt1='T', wt2='E',
        regime='Most specific-interaction–dominated block among >= 95% complete pairs (rank 1/12; rank 1/43 overall)',
        v_a=1.0,
        v_b=0.75,
    ),
    dict(
        stem='_epi_case_2_global_3DKM_D21_K65',
        code='3DKM', pos1=21, pos2=65, wt1='D', wt2='K',
        regime='Most global diminishing-returns–dominated block among >= 95% complete pairs (rank 1/12)',
        v_a=2.2,
        v_b=0.80,
    ),
    dict(
        stem='_epi_case_3_median_3ZGK_E11_Y41',
        code='3ZGK', pos1=11, pos2=41, wt1='E', wt2='Y',
        regime='Representative median block among >= 95% complete pairs (closest to 43-block 2D median: 43.2% global, 18.2% specific)',
        v_a=2.2,
        v_b=0.95,
    ),
]

# Panel b 2x5 roster: Ground Truth + ESM-MSR immediately adjacent + remaining transfer methods on Row 1;
# Zero-shot (3) + Supervised (2) on Row 2.
PANEL_B_SPECS = [
    # Row 1: Ground Truth + all 4 transfer-learned models
    ('Ground Truth',      'measured',      'Measured',   True,  ''),
    ('ESM-MSR',           'esm_msr',       'Transfer',   True,  ''),
    ('Mutate Everything', 'me',            'Transfer',   True,  ''),
    ('ThermoMPNN',        'tmpnn',         'Transfer',   True,  ''),
    ('SPURS',             'spurs',         'Transfer',   True,  ''),
    # Row 2: Zero-shot (uncalibrated) + Supervised
    ('ESM3-small-open',   'esm3',          'Zero-shot',  False, 'log-odds (±3σ)'),
    ('ProteinMPNN',       'pmpnn',         'Zero-shot',  False, 'log-odds (±3σ)'),
    ('ProSST',            'prosst',        'Zero-shot',  False, 'log-lik. (±3σ)'),
    ('GeoDDG-3D',         'geoddg',        'Supervised', True,  ''),
    ('Rosetta',           'rosetta',       'Supervised', True,  ''),
]


def _draw_x_marks(ax: plt.Axes, arr: np.ndarray, lw: float = 0.85) -> None:
    """Draw crisp 'x' marks inside every uncharacterized (NaN) cell."""
    ny, nx = arr.shape
    ys, xs = np.where(~np.isfinite(arr))
    for yi, xi in zip(ys, xs):
        ax.plot([xi - 0.40, xi + 0.40], [yi - 0.40, yi + 0.40], color='#666666', lw=lw, zorder=4)
        ax.plot([xi - 0.40, xi + 0.40], [yi + 0.40, yi - 0.40], color='#666666', lw=lw, zorder=4)
        ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1.0, 1.0, fill=False, ec='#d0d0d0', lw=0.45, zorder=3))


def _load_main_fig2_model_tables(fr, sp: pd.DataFrame) -> dict[str, list[E.Table]]:
    """Build exact per-seed `E.Table` lists matching Main Figure 2 (`p06_epistasis_hierarchy.py`)."""
    p = fr.preds
    ids = sp['id'].to_numpy(dtype=object)
    f_fin = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0'])

    tables: dict[str, list[E.Table]] = {}
    tables['esm_msr'] = [
        EPI.make_epi_table(sp, f_fin.preds['FINAL_p0:wt'][s], f_fin.preds['FINAL_p0:comb'][s])
        for s in range(3)
    ]

    # Canonical unfrozen SPURS (matching p06 Main Fig 2) with fallback to fr.preds['spurs'/'spursm']
    unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
    if all((unf_dir / f'seed{sd}' / 'tsuboyama_test.csv').exists() for sd in (1, 2, 3)):
        sp_tabs = []
        for sd in (1, 2, 3):
            d_u = pd.read_csv(
                unf_dir / f'seed{sd}' / 'tsuboyama_test.csv',
                usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'],
                low_memory=False,
            )
            s_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_single_additive'].to_numpy())
            m_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_multi'].to_numpy())
            sp_tabs.append(EPI.make_epi_table(sp, s_u, m_u))
        tables['spurs'] = sp_tabs
    else:
        tables['spurs'] = [EPI.make_epi_table(sp, p['spurs'][s], p['spursm'][s]) for s in range(p['spursm'].shape[0])]

    pair_keys = [
        ('me',      'me1',           'me2'),
        ('tmpnn',   'tmpnn',         'tmpnnd'),
        ('esm3',    'msrrel@0:wt',   'msrrel@0:comb'),
        ('pmpnn',   'pmpnn+',        'pmpnn'),
        ('prosst',  'prosst',        'prosst:comb'),
        ('geoddg',  'geoddg+',       'geoddg'),
        ('rosetta', 'rosetta+',      'rosetta'),
    ]
    for mkey, add_k, dir_k in pair_keys:
        ns = p[dir_k].shape[0]
        tables[mkey] = [
            EPI.make_epi_table(sp, p[add_k][min(s, p[add_k].shape[0] - 1)], p[dir_k][s])
            for s in range(ns)
        ]
    return tables


def main() -> int:
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    tables_by_model = _load_main_fig2_model_tables(fr, sp)

    # Canonical uncensored singles + uncensored doubles (exact 1:1 row alignment with E.Table, n = 12,455)
    s_df = sp[(sp['n_mut'] == 1) & (sp['cens'] == 0) & np.isfinite(sp['y'])].copy()
    s_meas = {(str(c), str(m)): float(y) for c, m, y in zip(s_df['code'], s_df['mut'], s_df['y'])}

    d_mask = (sp['n_mut'] == 2) & (sp['cens'] == 0) & np.isfinite(sp['dddG_ML']) & np.isfinite(sp['ddG_additive_ML'])
    idx_d = np.flatnonzero(d_mask)

    keep_idx, p1s, p2s, a1s, a2s, yas, ybs = [], [], [], [], [], [], []
    for i in idx_d:
        c = str(sp['code'].iat[i])
        m1, m2 = str(sp['mut'].iat[i]).split(':')
        ya = s_meas.get((c, m1))
        yb = s_meas.get((c, m2))
        if ya is None or yb is None:
            continue
        keep_idx.append(i)
        p1s.append(int(re.search(r'\d+', m1).group()))
        p2s.append(int(re.search(r'\d+', m2).group()))
        a1s.append(m1[-1])
        a2s.append(m2[-1])
        yas.append(ya)
        ybs.append(yb)

    keep_idx = np.asarray(keep_idx, dtype=int)
    t_ref = tables_by_model['esm_msr'][0]
    assert len(keep_idx) == t_ref.n, f'Row count mismatch: {len(keep_idx)} vs {t_ref.n}'
    assert np.allclose(t_ref.dddG, sp['dddG_ML'].to_numpy(float)[keep_idx]), 'dddG alignment mismatch!'

    # Exact Main Fig. 2h per-domain floor curve & cell inputs (per-domain floor-corrected measured r, unsmoothed predicted d)
    rm_exact, _ = EPI.beyond_per_domain(t_ref, 'epi')
    glob_exact = t_ref.dddG - rm_exact

    rp_seeds_by_model: dict[str, list[np.ndarray]] = {}
    for _disp, mkey, _grp, _cal, _tag in PANEL_B_SPECS:
        if mkey == 'measured':
            continue
        rp_seeds_by_model[mkey] = [E.predicted_dddg(t, 'epi')[0] for t in tables_by_model[mkey]]

    sub = sp.iloc[keep_idx][['code', 'dG_wt', 'ddG_additive_ML', 'dddG_ML']].copy().reset_index(drop=True)
    sub['p1'] = p1s
    sub['p2'] = p2s
    sub['a1'] = a1s
    sub['a2'] = a2s
    sub['ya'] = yas
    sub['yb'] = ybs
    sub['glob_exp'] = glob_exact
    sub['rm_exact'] = rm_exact

    n_tot_all = len(sub)
    print(f'Verified exact Main Fig. 2h alignment: n = {n_tot_all:,} (per-domain <= {EPI.PER_DOMAIN_MAX_BINS} quantile bins)')

    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('white')

    SUPPLEMENTARY_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    ann_dir = SUPPLEMENTARY_FIGS_DIR / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for spec in CASE_SPECS:
        code, p1, p2 = spec['code'], spec['pos1'], spec['pos2']
        pair_lbl = f'{code} {spec["wt1"]}{p1}–{spec["wt2"]}{p2}'
        m_blk = (sub['code'] == code) & (sub['p1'] == p1) & (sub['p2'] == p2)
        g = sub[m_blk].copy()
        blk_rows = np.flatnonzero(m_blk.to_numpy())
        n_b = len(g)

        # Sort rows by single-mutant ddG_A and columns by ddG_B (all 19 non-WT AAs present for >=95% complete blocks)
        ord_a = g.groupby('a1')['ya'].mean().sort_values(ascending=True).index.tolist()
        ord_b = g.groupby('a2')['yb'].mean().sort_values(ascending=True).index.tolist()

        M_raw = g.pivot(index='a1', columns='a2', values='dddG_ML').reindex(index=ord_a, columns=ord_b)
        M_glb = g.pivot(index='a1', columns='a2', values='glob_exp').reindex(index=ord_a, columns=ord_b)
        M_rm = g.pivot(index='a1', columns='a2', values='rm_exact').reindex(index=ord_a, columns=ord_b)

        # Exact Main Fig. 2h 8-iteration NaN-aware double-centering (EPI._dc_nan)
        dc_exp_arr = EPI._dc_nan(M_rm.to_numpy(float))
        dc_exp = pd.DataFrame(dc_exp_arr, index=ord_a, columns=ord_b)

        y_vec = g['dddG_ML'].to_numpy(float)
        var_tot = float(np.var(y_vec))
        var_glob = max(0.0, var_tot - float(np.var(g['rm_exact'].to_numpy(float))))
        var_spec = float(np.nanvar(dc_exp_arr))
        pct_glob = 100.0 * var_glob / var_tot
        pct_spec = 100.0 * var_spec / var_tot
        n_missing = int(np.sum(~np.isfinite(M_raw.to_numpy(float))))

        fig = plt.figure(figsize=(14.4, 10.6), facecolor='white')

        # Panel a (top row): 3-step measured decomposition on one shared colorbar
        gs_a = GridSpec(
            1, 4, figure=fig,
            left=0.145, right=0.875, top=0.942, bottom=0.615,
            width_ratios=[1.0, 1.0, 1.0, 0.055],
            wspace=0.15,
        )
        a_titles = [
            f'{pair_lbl}: Measured raw\n' + r'$\delta\Delta\Delta G$',
            'Per-domain floor trend\n' + r'$\hat{f}_d(\Delta G_{\mathrm{add}})$',
            'Measured specific residual\n' + r'$R_{ab}$ (Main Fig. 2h)',
        ]
        v_a = spec['v_a']
        im_a = None
        for ci, (mat, ttl) in enumerate(zip((M_raw, M_glb, dc_exp), a_titles)):
            ax = fig.add_subplot(gs_a[0, ci])
            arr = mat.to_numpy(float)
            im_a = ax.imshow(
                arr, origin='lower', cmap=cmap,
                vmin=-v_a, vmax=v_a, aspect='equal', interpolation='nearest',
            )
            _draw_x_marks(ax, arr, lw=0.9)
            ax.set_xticks(np.arange(len(mat.columns)))
            ax.set_xticklabels(mat.columns, fontsize=6.6)
            ax.set_yticks(np.arange(len(mat.index)))
            if ci == 0:
                ax.set_yticklabels(mat.index, fontsize=6.6)
                ax.set_ylabel(r'Site A (sorted by $\Delta\Delta G_A$ $\rightarrow$)', fontsize=8.8)
                ax.text(
                    0.03, 0.96,
                    f'n = {n_b}/361\nFloor: {pct_glob:.1f}%\nSpec.: {pct_spec:.1f}%',
                    transform=ax.transAxes, ha='left', va='top', fontsize=7.5, fontweight='semibold',
                    bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#bbbbbb', alpha=0.92),
                )
            else:
                ax.set_yticklabels([])
            ax.set_xlabel(r'Site B (sorted by $\Delta\Delta G_B$ $\rightarrow$)', fontsize=8.2)
            ax.set_title(ttl, fontsize=9.5, fontweight='bold', pad=7)

        cax_a = fig.add_subplot(gs_a[0, 3])
        cb_a = fig.colorbar(im_a, cax=cax_a)
        cb_a.set_label(f'Epistasis / residual\n(kcal/mol; ±{v_a:.1f})', fontsize=8.4)
        cb_a.ax.tick_params(labelsize=8.0)

        # Panel b (bottom 2x5 grid): Ground Truth + all 9 main-text models (exact Main Fig. 2h EPI._dc_nan)
        gs_b = GridSpec(
            2, 6, figure=fig,
            left=0.055, right=0.955, top=0.515, bottom=0.052,
            width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 0.065],
            wspace=0.13, hspace=0.24,
        )
        v_b = spec['v_b']
        im_b_cal = None
        m_rm_arr = M_rm.to_numpy(float)

        model_notes = []
        for idx, (disp, mkey, grp, is_kcal, scale_tag) in enumerate(PANEL_B_SPECS):
            ri, ci = divmod(idx, 5)
            ax = fig.add_subplot(gs_b[ri, ci])
            if mkey == 'measured':
                arr_b = dc_exp_arr
                rho_c = np.nan
            else:
                seed_dcs = []
                seed_rhos = []
                for rp_s in rp_seeds_by_model[mkey]:
                    g_tmp = g[['a1', 'a2']].copy()
                    g_tmp['rp'] = rp_s[blk_rows]
                    M_rp = g_tmp.pivot(index='a1', columns='a2', values='rp').reindex(index=ord_a, columns=ord_b).to_numpy(float)
                    ok = np.isfinite(m_rm_arr) & np.isfinite(M_rp)
                    cm = EPI._dc_nan(np.where(ok, m_rm_arr, np.nan))
                    cp = EPI._dc_nan(np.where(ok, M_rp, np.nan))
                    fin = np.isfinite(cm) & np.isfinite(cp)
                    seed_dcs.append(cp)
                    seed_rhos.append(float(E._rho(cp[fin], cm[fin])) if fin.sum() >= 9 else np.nan)
                arr_b = np.nanmean(np.stack(seed_dcs, axis=0), axis=0)
                # Ensure cells uncharacterized in Ground Truth remain NaN (x-marked consistently)
                arr_b = np.where(np.isfinite(dc_exp_arr), arr_b, np.nan)
                rho_c = float(np.nanmean(seed_rhos))
                fin_m = np.isfinite(arr_b) & np.isfinite(dc_exp_arr)
                sd_p = float(np.std(arr_b[fin_m]))
                summary_rows.append(dict(
                    case=spec['stem'], pair=pair_lbl, n=n_b, n_missing=n_missing,
                    pct_glob=pct_glob, pct_spec=pct_spec,
                    model=disp, group=grp, n_seeds=len(seed_rhos),
                    rho_cell_seed_mean=rho_c,
                    rho_cell_sd=float(np.nanstd(seed_rhos, ddof=1)) if len(seed_rhos) > 1 else np.nan,
                    sd_pred_spec=sd_p,
                    sd_meas_spec=float(np.sqrt(var_spec)),
                ))
                model_notes.append(f'{disp} ({rho_c:+.2f})')

            if is_kcal:
                vl = v_b
            else:
                sd_nz = float(np.nanstd(arr_b))
                vl = max(3.0 * sd_nz, 1e-3)

            im = ax.imshow(
                arr_b, origin='lower', cmap=cmap,
                vmin=-vl, vmax=vl, aspect='equal', interpolation='nearest',
            )
            _draw_x_marks(ax, arr_b, lw=0.7)
            if is_kcal:
                im_b_cal = im

            ax.set_xticks(np.arange(len(ord_b)))
            ax.set_xticklabels(ord_b, fontsize=5.8)
            ax.set_yticks(np.arange(len(ord_a)))
            if ci == 0:
                ax.set_yticklabels(ord_a, fontsize=5.8)
                ax.set_ylabel(r'Site A ($\Delta\Delta G_A$ $\rightarrow$)', fontsize=8.0)
            else:
                ax.set_yticklabels([])
            if ri == 1:
                ax.set_xlabel(r'Site B ($\Delta\Delta G_B$ $\rightarrow$)', fontsize=7.8)

            if mkey == 'measured':
                for spn in ax.spines.values():
                    spn.set_edgecolor('#111111')
                    spn.set_linewidth(1.8)
            elif mkey == 'esm_msr':
                for spn in ax.spines.values():
                    spn.set_edgecolor('#1d4ed8')
                    spn.set_linewidth(1.8)

            ax.set_title(disp, fontsize=9.3, fontweight='bold', pad=5.5,
                         color='#1d4ed8' if mkey == 'esm_msr' else '#111111')

            ax.text(
                0.03, 0.97, grp,
                transform=ax.transAxes, ha='left', va='top', fontsize=6.6, color='#444444',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.84),
            )
            if mkey != 'measured':
                ax.text(
                    0.97, 0.03, rf'$\rho_{{\mathrm{{cell}}}} = {rho_c:+.2f}$',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=7.2,
                    fontweight='bold' if mkey == 'esm_msr' else 'semibold',
                    color='#1d4ed8' if mkey == 'esm_msr' else '#111111',
                    bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#cccccc', alpha=0.90),
                )
            if scale_tag:
                ax.text(
                    0.03, 0.03, scale_tag,
                    transform=ax.transAxes, ha='left', va='bottom', fontsize=6.3, color='#555555',
                    bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.82),
                )

        cax_b = fig.add_subplot(gs_b[:, 5])
        cb_b = fig.colorbar(im_b_cal, cax=cax_b)
        cb_b.set_label(f'Specific residual $R_{{ab}}$\n(kcal/mol; ±{v_b:.2f}, calibrated models)', fontsize=8.6)
        cb_b.ax.tick_params(labelsize=8.0)

        fig.canvas.draw()
        fig.text(0.012, 0.968, 'a', ha='left', va='top', fontsize=18, fontweight='bold')
        fig.text(0.012, 0.545, 'b', ha='left', va='top', fontsize=18, fontweight='bold')

        supp_stem = SUPPLEMENTARY_FIGS_DIR / spec['stem']
        style.save(fig, supp_stem)

        ann_txt = f"""Supplementary Figure — Epistasis Decomposition & All-Model Specific Residual Comparison ({pair_lbl})
====================================================================================================

Case study: {spec['regime']} (pool: all 12 blocks with >= 95% completeness, n >= 350/361, out of 43
complete test site-pair blocks across 13 domains; n = {n_tot_all:,} uncensored test doubles).
Block statistics for {pair_lbl}: n = {n_b}/361 ({100.0 * n_b / 361.0:.1f}% complete; {n_missing}
uncharacterized cells marked with 'x'); global diminishing-returns variance share = {pct_glob:.1f}%;
exact Main Figure 2h double-centered specific residual variance share = {pct_spec:.1f}%.

Exact Main Figure 2h equivalence:
  Both ground-truth and model specific residuals are computed identically to Main Figure 2h
  (`cell_mag_pooled` in `msr_analysis/epistasis.py`): measured ground truth uses per-domain floor-corrected
  residuals from `EPI.beyond_per_domain` (`r = δΔΔG - E_d[δΔΔG | ΔG_add]` via the adaptive <=15-quantile-bin
  per-domain smoother), while model predictions enter UNSMOOTHED (`d = δΔΔG'`) before
  8-iteration NaN-aware double-centering (`EPI._dc_nan`, pruning rows/columns with < 3 cells),
  since double-centering removes linear floor trends without leaking smoother curvature. Seeded models
  show seed-mean double-centered interactions and exact seed-mean Spearman's ρ_cell.

  - a. Measured 3-step decomposition on a single shared color scale (±{v_a:.1f} kcal/mol), with rows
       sorted by single-mutant ΔΔG_A and columns by ΔΔG_B so ΔG_add increases along the diagonal:
       (1) measured raw δΔΔG, (2) per-domain floor-trend curve E_d[δΔΔG | ΔG_add], and (3) exact
       Main Figure 2h measured double-centered specific residual R_ab. Uncharacterized cells are
       marked with 'x'.
  - b. Exact Main Figure 2h double-centered specific residual R_ab across Ground Truth and all 9
       main-text epistasis models in a 2x5 layout placing ESM-MSR immediately adjacent to Ground Truth
       and grouping all four transfer-learned models on Row 1 (Ground Truth, ESM-MSR, Mutate Everything,
       ThermoMPNN, SPURS), followed by zero-shot and supervised models on Row 2 (ESM3-small-open,
       ProteinMPNN, ProSST, GeoDDG-3D, Rosetta). Calibrated kcal/mol models (Ground Truth, all 4
       transfer models, GeoDDG-3D, Rosetta [scaled by 1/2.94]) share a common ±{v_b:.2f} kcal/mol
       colorbar; uncalibrated zero-shot models use symmetric own ±3 SD scaling.
       Per-model seed-mean Spearman's ρ_cell on {pair_lbl}: {', '.join(model_notes)}.
"""
        atomic_write_text(ann_dir / f'{spec["stem"]}.txt', ann_txt)
        print(f'Saved {supp_stem}.{{png,pdf}} ({pair_lbl}: n={n_b}/361, glob={pct_glob:.1f}%, spec={pct_spec:.1f}%)')
        print('  ' + ' | '.join(model_notes))

    out_local = results_dir('megascale', split='capped') / 'epistasis' / 'floor_compression'
    out_local.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(
        pd.DataFrame(summary_rows),
        out_local / 'epistasis_regime_case_studies_summary.csv',
        index=False,
        float_format='%.5f',
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

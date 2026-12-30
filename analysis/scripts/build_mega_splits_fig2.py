#!/usr/bin/env python3
"""Build Supplementary Figure _mega_splits_fig2: Canonical MegaScale (mega_splits)
non-diagrammatic recreation of Main-Text Figure 2 (panels b, c, d–h -> SI panels a, b, c–g).

Omits the thermodynamic-cycle diagram (Main Fig. 2a) and the right-hand schematic
illustrations of panels d–h; retains all data panels:
  a. Label ΔG_add vs measured δΔΔG density scatter on canonical mega_splits test doubles.
  b. Share of measured epistasis types across ΔG_add bins + log-scale count histogram.
  c–g. Five-level pooled epistasis residual hierarchy horizontal bar benchmarks (10 models,
       including ESM-MSR (Dual-WT) context-only control, plus -ΔG_add floor ceiling and
       unsaturated ΔG_add > 0 ticks) paired with exact canonical mega_splits 2-way OLS
       variance-explained summary strips.

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_mega_splits_fig2.py --B 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import epistasis as EPI
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.data import load_frame
from msr_analysis.paths import FINAL_CTX, REFERENCE, atomic_to_csv, atomic_write_text, resolve_family_dir, results_dir
from pipelines import p06_epistasis_hierarchy as p06
from analysis.main_figures.figure2 import _draw_panel_b_scatter, _draw_panel_c_types


def _ctx_rev_mega_for_seed(sp: pd.DataFrame, seed: int) -> np.ndarray | None:
    """Load WT-adapter reverse-direction scores on mega_splits-test for FINAL_p0_mega."""
    candidates = [
        resolve_family_dir(FINAL_CTX / 'predictions' / 'mega_splits-test' / ckpt_sub, 'FINAL_p0_mega')
        / f's{seed}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv'
        for ckpt_sub in ('checkpoints', 'final_checkpoints')
    ]
    f = next((p for p in candidates if p.exists()), None)
    if f is None:
        return None
    c = pd.read_csv(f, usecols=['code', 'mut_type', 'mt_lora_pred'], low_memory=False)
    c['code'], c['mut_type'] = c['code'].astype(str), c['mut_type'].astype(str)
    c = c.drop_duplicates(['code', 'mut_type'])
    arr = pd.DataFrame({'code': sp['code'].astype(str), 'mut_type': sp['mut']}).merge(
        c, on=['code', 'mut_type'], how='left'
    )['mt_lora_pred'].to_numpy(float)
    return arr if np.isfinite(arr).any() else None


def _compute_variance_partition(table: E.Table) -> dict[str, float]:
    """Compute nested 2-way OLS total epistasis variance partition on ``table`` using per-domain floor smoothing."""
    y = np.asarray(table.dddG, dtype=float)
    x = np.asarray(table.x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    yv = y[ok]
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    # 1. Per-domain floor trend E_d[dddG | dG_add] (adaptive <=15 quantile bins per domain)
    r_floor_all = np.full_like(y, np.nan)
    for lb in np.unique(table.lib):
        sel = ok & (table.lib == lb)
        n_d = int(sel.sum())
        if n_d >= 3:
            nb = EPI.per_domain_smooth_nbins(n_d)
            r_floor_all[sel] = y[sel] - E.smooth_on(x[sel], y[sel], nbins=nb)
    ok_r = np.isfinite(r_floor_all)
    ss_beyond = float(np.sum(r_floor_all[ok_r] ** 2))
    ss_floor = max(ss_tot - ss_beyond, 0.0)

    # 2. Within matrices >= MIN_PAIR_CELLS, partition beyond-floor into pair + partner (2-way OLS) + interaction
    ss_pair = 0.0
    ss_partner = 0.0
    ss_inter = 0.0
    ss_beyond_in_mat = 0.0
    for mat in table.matrices():
        R = E._lay(mat, r_floor_all)
        m_ok = np.isfinite(R)
        if int(m_ok.sum()) < E.MIN_PAIR_CELLS:
            continue
        vals = R[m_ok]
        ss_beyond_in_mat += float(np.sum(vals ** 2))
        pair_mean = float(np.mean(vals))
        R_pc = R - pair_mean
        ss_pair += float(m_ok.sum()) * (pair_mean ** 2)
        # Exact 2-way OLS (row + col main effects) via least squares on observed cells
        rr, cc = np.where(m_ok)
        u_r = np.unique(rr)
        u_c = np.unique(cc)
        r_idx = np.searchsorted(u_r, rr)
        c_idx = np.searchsorted(u_c, cc)
        nr, nc = len(u_r), len(u_c)
        X = np.zeros((len(rr), nr + nc - 1), dtype=float)
        X[np.arange(len(rr)), r_idx] = 1.0
        if nc > 1:
            mask_c = c_idx < (nc - 1)
            X[np.arange(len(rr))[mask_c], nr + c_idx[mask_c]] = 1.0
        y_pc = R_pc[m_ok]
        beta, *_ = np.linalg.lstsq(X, y_pc, rcond=None)
        fit = X @ beta
        resid = y_pc - fit
        ss_partner += float(np.sum(fit ** 2))
        ss_inter += float(np.sum(resid ** 2))

    # Scale matrix sub-components to the full beyond-floor slice (matching Main Fig 2)
    pct_floor = 100.0 * ss_floor / ss_tot
    pct_beyond = 100.0 * ss_beyond / ss_tot
    if ss_beyond_in_mat > 0:
        f_pair = ss_pair / ss_beyond_in_mat
        f_partner = ss_partner / ss_beyond_in_mat
        f_inter = ss_inter / ss_beyond_in_mat
    else:
        f_pair = f_partner = f_inter = 0.0
    return dict(
        pct_floor=pct_floor,
        pct_beyond=pct_beyond,
        pct_pair=pct_beyond * f_pair,
        pct_partner=pct_beyond * f_partner,
        pct_inter=pct_beyond * f_inter,
        n_doubles=int(ok.sum()),
    )


def _compute_iut_pvalues(
    reps: np.ndarray,
    specs: list[tuple[str, str, str]],
    metric_names: list[str],
    T_a: pd.DataFrame,
    B: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute exact paired bootstrap Berger (1982) IUT p-values for ESM-MSR vs all 8 clean external models."""
    model_names = [sp[0] for sp in specs]
    msr_name = p06.P0_EPI_NAME
    if msr_name not in model_names:
        return pd.DataFrame(), {}
    msr_i = model_names.index(msr_name)
    excluded = {msr_name, p06.P0_CTX_NAME, '−dG_add'}
    clean_indices = [(i, name) for i, name in enumerate(model_names) if name not in excluded]
    pt_lookup = {
        (r['model'], r['metric']): float(r['value'])
        for _, r in T_a.iterrows()
    }
    target_metrics = [
        ('naive_rho', 'naive_rho (all_doubles)'),
        ('naive_rho_sub0', 'naive_rho_sub0 (dG_add_gt0)'),
        ('beyond_rho', 'beyond_rho (all_doubles)'),
        ('beyond_rho_sub0', 'beyond_rho_sub0 (dG_add_gt0)'),
        ('line_rho', 'line_rho (all_doubles)'),
        ('line_rho_sub0', 'line_rho_sub0 (dG_add_gt0)'),
        ('cell_mag_pooled', 'cell_mag_pooled (all_doubles)'),
        ('cell_mag_pooled_sub0', 'cell_mag_pooled_sub0 (dG_add_gt0)'),
    ]
    rows = []
    iut_by_metric: dict[str, float] = {}
    for mkey, label in target_metrics:
        if mkey not in metric_names:
            continue
        ji = metric_names.index(mkey)
        msr_draws = reps[:, msr_i, ji]
        msr_pt = pt_lookup.get((msr_name, mkey), np.nan)
        worst_p = -1.0
        worst_rec = None
        for ci_idx, cname in clean_indices:
            c_draws = reps[:, ci_idx, ji]
            c_pt = pt_lookup.get((cname, mkey), np.nan)
            diff = msr_draws - c_draws
            ok = np.isfinite(diff)
            n_ok = int(ok.sum())
            if n_ok == 0:
                continue
            n_fail = int(np.sum(diff[ok] <= 0.0))
            p_one = (n_fail + 1.0) / (n_ok + 1.0)
            rec = dict(
                subset_or_metric=label,
                metric_key=mkey,
                test_type='pairwise',
                msr_model='ESM-MSR',
                comparator=cname,
                value_msr=msr_pt,
                value_comparator=c_pt,
                delta_favoring_msr=msr_pt - c_pt,
                ci95_lo=float(np.nanpercentile(diff[ok], 2.5)),
                ci95_hi=float(np.nanpercentile(diff[ok], 97.5)),
                B=B,
                n_boot_valid=n_ok,
                n_boot_fail=n_fail,
                p_one_sided_uncorrected=p_one,
            )
            rows.append(rec)
            if p_one > worst_p:
                worst_p = p_one
                worst_rec = rec
        if worst_rec is not None:
            iut_by_metric[mkey] = worst_p
            iut_rec = dict(worst_rec)
            iut_rec['test_type'] = 'iut_beats_all_clean'
            iut_rec['comparator'] = f'ALL {len(clean_indices)} clean comparators (worst-case: {worst_rec["comparator"]})'
            rows.append(iut_rec)
    return pd.DataFrame(rows), iut_by_metric


def compute_mega_hierarchy(B: int = 100, procs: int = 4) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame, dict[str, float]]:
    """Run exact 10-model 4-level domain-grouped epistasis hierarchy bootstrap on canonical mega_splits test."""
    fr = load_frame('tsuboyama_mega_test', refresh=False)
    sp, p = fr.spine, fr.preds
    epi_sp = p06._prep_epi_spine(sp)
    dg_json = json.loads((REFERENCE / 'dG_wt.json').read_text())

    revs = [_ctx_rev_mega_for_seed(sp, s) for s in (1, 2, 3)]
    have_ctx = all(rv is not None for rv in revs)
    if not have_ctx:
        print('[mega_fig2] WARNING: FINAL_p0_mega ctx reverse predictions missing!')

    tables_a: dict[tuple[str, int], E.Table] = {}
    specs_a: list[tuple[str, str, str]] = []

    for s in (1, 2, 3):
        heads = ('epi', 'ctx', 'add') if have_ctx else ('epi', 'add')
        tables_a[('p0_a', s)] = p06._make_epi_table_fast(
            epi_sp,
            p['msrp0:wt'][s - 1],
            p['msrp0:comb'][s - 1],
            heads=heads,
            wt_rev=revs[s - 1] if have_ctx else None,
        )
    specs_a.append((p06.P0_EPI_NAME, 'p0_a', 'epi'))
    if have_ctx:
        specs_a.append((p06.P0_CTX_NAME, 'p0_a', 'ctx'))

    for name, direct, add in [
        ('ProSST', 'prosst:comb', 'prosst'),
        ('ProteinMPNN', 'pmpnn', 'pmpnn+'),
        ('ESM3-small-open', 'msrrel@0:comb', 'msrrel@0:wt'),
        ('ME stage 2', 'me2', 'me1'),
        ('ThermoMPNN-D', 'tmpnnd', 'tmpnn'),
        ('SPURS multi', 'spursm', 'spurs'),
        ('GeoDDG-3D', 'geoddg', 'geoddg+'),
        ('Rosetta', 'rosetta', 'rosetta+'),
    ]:
        if direct not in p or add not in p:
            print(f'[mega_fig2] Missing {name} ({direct} / {add}) on tsuboyama_mega_test')
            continue
        ns = p[direct].shape[0]
        for s in range(ns):
            tables_a[(name, s + 1)] = p06._make_epi_table_fast(
                epi_sp,
                p[add][min(s, p[add].shape[0] - 1)],
                p[direct][s],
                heads=('epi', 'add'),
            )
        specs_a.append((name, name, 'epi'))

    c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp['code'].astype(str)])
    lib_c = sp.groupby(sp['code'].astype(str))['dG_wt'].median()
    c_exact = np.where(np.isfinite(c_exact), c_exact, sp['code'].astype(str).map(lib_c).to_numpy(float))
    wt_true = np.where((sp['n_mut'] == 1).to_numpy(), sp['y'].to_numpy(float), sp['ddG_additive_ML'].to_numpy(float))
    tables_a[('neg_dg_add', 1)] = p06._make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
    specs_a.append(('−dG_add', 'neg_dg_add', 'epi'))

    var_part = _compute_variance_partition(tables_a[('p0_a', 1)])
    T_a, reps, metric_names = p06._fast_boot_epistasis_models(tables_a, specs_a, B=B, seed=11, jobs=procs)
    T_a = T_a.assign(split='mega_test')
    df_pvals, iut_by_metric = _compute_iut_pvalues(reps, specs_a, metric_names, T_a, B=B)
    return T_a, var_part, df_pvals, iut_by_metric


def _fmt_p_iut(p: float, B: int) -> str:
    min_p = 1.0 / (B + 1.0)
    if p <= 1.5 * min_p and B >= 10000:
        return '<10^{-4}'
    if p <= 1.5 * min_p and B >= 1000:
        return '<10^{-3}'
    if p < 0.01:
        return f'={p:.4f}'
    if p < 0.10:
        return f'={p:.3f}'
    return f'={p:.2f}'


def build_mega_splits_fig2(B: int = 100, procs: int = 4) -> Path:
    T_p0, vp, df_pvals, iut_by_metric = compute_mega_hierarchy(B=B, procs=procs)
    supp_dir = results_dir('supplementary_figs')
    src_dir = supp_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(T_p0, src_dir / '_mega_splits_fig2_epistasis_levels_bootstrap.csv', index=False, float_format='%.5f')
    pval_dir = supp_dir / 'pvalues'
    pval_dir.mkdir(parents=True, exist_ok=True)
    if not df_pvals.empty:
        atomic_to_csv(df_pvals, pval_dir / '_mega_splits_fig2_epistasis_hierarchy_pvalues.csv', index=False, float_format='%.6g')

    p0_entries = p06.hier_entries_deployed_compact()

    # Clean 2-column non-diagrammatic layout matching refined Main Figure 2b-h template:
    #   Left column: a (top: ΔG_add vs δΔΔG density scatter, stats upper-right, legend lower-left),
    #                b (bottom: epistasis types by ΔG_add bin, no hatching, both legends outside plot areas)
    #   Right column: c-g (5 stacked horizontal epistasis hierarchy bar panels with variance-explained
    #                      headers and ΔG_add > 0 p_IUT for ESM-MSR)
    fig = plt.figure(figsize=(15.6, 15.8), facecolor='white')

    # Left column — Panel a (top)
    gs_a = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.055,
                            left=0.075, right=0.415, top=0.946, bottom=0.618)
    ax_a = fig.add_subplot(gs_a[0, 0])
    cax_a = fig.add_subplot(gs_a[0, 1])
    n_epi = _draw_panel_b_scatter(ax_a, cax_a, split='mega')

    # Normalize Panel a font sizes for the 15.6 in canvas
    ax_a.xaxis.label.set_fontsize(12.0)
    ax_a.yaxis.label.set_fontsize(12.4)
    ax_a.tick_params(labelsize=10.8)
    cax_a.yaxis.label.set_fontsize(11.6)
    cax_a.tick_params(labelsize=10.4)
    for t in ax_a.texts:
        t.set_fontsize(10.8)
    if ax_a.get_legend() is not None:
        for t in ax_a.get_legend().get_texts():
            t.set_fontsize(9.6)

    # Left column — Panel b (bottom; generous room above ax_b_top for external 1-col legend,
    # and between ax_b_top/ax_b_bot for external sign legend, matching Main Fig. 2c)
    gs_b = fig.add_gridspec(2, 1, height_ratios=[2.25, 0.95], hspace=0.28,
                            left=0.075, right=0.415, top=0.390, bottom=0.076)
    ax_b_top = fig.add_subplot(gs_b[0, 0])
    ax_b_bot = fig.add_subplot(gs_b[1, 0], sharex=ax_b_top)
    floor_share = _draw_panel_c_types(ax_b_top, ax_b_bot, split='mega')

    ax_b_top.yaxis.label.set_fontsize(12.4)
    ax_b_top.tick_params(axis='y', labelsize=10.8)
    if ax_b_top.get_legend() is not None:
        leg_bt = ax_b_top.get_legend()
        for t in leg_bt.get_texts():
            t.set_fontsize(10.0)
    ax_b_bot.yaxis.label.set_fontsize(12.4)
    ax_b_bot.xaxis.label.set_fontsize(12.0)
    ax_b_bot.tick_params(axis='both', labelsize=10.4)
    if ax_b_bot.get_legend() is not None:
        for t in ax_b_bot.get_legend().get_texts():
            t.set_fontsize(9.8)

    # Right column (c-f: 4 stacked horizontal bar panels)
    rx0, rx1 = 0.625, 0.955
    row_h = 0.178
    row_gap = 0.052
    top_y = 0.944
    axes_cf = np.empty(4, dtype=object)
    for i in range(4):
        y1 = top_y - i * (row_h + row_gap)
        y0 = y1 - row_h
        axes_cf[i] = fig.add_axes([rx0, y0, rx1 - rx0, row_h])
    for i in range(1, 4):
        axes_cf[i].sharex(axes_cf[0])

    p06._draw_hierarchy_axes_horizontal(
        axes_cf, T_p0, p0_entries, p06.LEVELS_CELL_MAG,
        overlay_sub0=True, yt_fontsize=10.8, annotate_values=False,
        show_titles=False, transparent_bg=False, legend_in_header=False,
    )

    level_specs = [
        (f"Raw non-additivity ({vp['pct_floor']:.1f}% per-dom. floor)", 'naive_rho_sub0', '#0f172a'),
        (f"Floor-corrected epistasis ({vp['pct_beyond']:.1f}% var.)", 'beyond_rho_sub0', '#1d4ed8'),
        (f"Partner level ({vp['pct_partner']:.1f}% var.)", 'line_rho_sub0', '#047857'),
        (f"Mutant interaction level ({vp['pct_inter']:.1f}% var. + noise)", 'cell_mag_pooled_sub0', '#6d28d9'),
    ]
    for idx, (ax, (hdr, mkey_gt0, col)) in enumerate(zip(axes_cf, level_specs)):
        p_gt0 = iut_by_metric.get(mkey_gt0, np.nan)
        if np.isfinite(p_gt0):
            title_str = hdr + '  ' + rf'($\Delta G_{{\mathrm{{add}}}}>0$: $p_{{\mathrm{{IUT}}}}{_fmt_p_iut(p_gt0, B)}$)'
        else:
            title_str = hdr
        ax.set_title(title_str, loc='left', fontsize=10.6, fontweight='bold', color=col, pad=5.5, x=-0.38)
        if idx == 0 and ax.get_legend() is not None:
            leg = ax.get_legend()
            ax.legend(
                handles=list(leg.legend_handles), labels=[t.get_text() for t in leg.get_texts()],
                loc='lower right', bbox_to_anchor=(0.995, 0.02), ncol=1,
                fontsize=9.6, frameon=True, facecolor='white', framealpha=0.94,
                edgecolor='#cccccc', handlelength=1.1, handletextpad=0.35, borderpad=0.24, labelspacing=0.2,
            )

    fig.canvas.draw()
    fig.text(0.010, 0.968, 'a', ha='left', va='top', fontsize=18.5, fontweight='bold')
    fig.text(0.010, 0.548, 'b', ha='left', va='top', fontsize=18.5, fontweight='bold')
    for letter, ax in zip(('c', 'd', 'e', 'f'), axes_cf):
        pos = ax.get_position()
        fig.text(0.456, pos.y1 + 0.026, letter, ha='left', va='top', fontsize=18.5, fontweight='bold')

    out_path = supp_dir / '_mega_splits_fig2'
    style.save(fig, out_path)

    nd = int(T_p0['n_domains'].iloc[0])
    nn = int(T_p0['n_doubles'].iloc[0])
    iut_notes = ', '.join(
        f"{lbl}: p_IUT={iut_by_metric[mk]:.4g}"
        for lbl, mk in [
            ('raw', 'naive_rho_sub0'),
            ('floor-corrected', 'beyond_rho_sub0'),
            ('partner', 'line_rho_sub0'),
            ('mutant-interaction', 'cell_mag_pooled_sub0'),
        ]
        if mk in iut_by_metric
    )
    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / '_mega_splits_fig2.txt',
        f"""Supplementary Figure — Canonical MegaScale Split (mega_splits) Recreation of Main Figure 2b–h
===============================================================================================

Non-diagrammatic panels of Main Figure 2 reproduced on the canonical MegaScale split (`mega_splits` test: n = {n_epi:,} doubles with both singles measured across {nd} domains; B = {B:,} joint domain x replicate bootstrap).

a. Label additive expectation ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B vs. measured δΔΔG (floor y = -x and cutoff y = -x - 1 in red; unsaturated ΔG_add > 1 OLS fit in blue dashed; matching Main Fig. 2b).
b. Measured epistasis category shares across ΔG_add bins (bottom: log-scale counts split by sign of singles' summed ΔΔG; floor-influenced share ΔG_add < 0 is {100.0 * floor_share:.0f}%; matching Main Fig. 2c).
c. Raw non-additivity (mean per-domain Spearman's rho across {nd} domains; {vp['pct_floor']:.1f}% per-domain floor variance; black ticks: ΔG_add > 0; red dotted line: -ΔG_add ceiling; ΔG_add > 0 p_IUT: {iut_notes}).
d. Floor-corrected epistasis ({vp['pct_beyond']:.1f}% non-floor variance; per-domain adaptive <=15-bin smoothers on measured ΔG_add and predicted ΣΔΔG', collapsing -ΔG_add to 0.000).
e. Partner level across site-pair-centered row/column main effects (>=3 doubles/line; removing {vp['pct_pair']:.1f}% site-pair offset; {vp['pct_partner']:.1f}% of total variance).
f. Mutant interaction level across NaN-aware double-centered cells per domain (per-domain floor-corrected measured r vs. unsmoothed predicted δΔΔG'; {vp['pct_inter']:.1f}% total variance including assay noise).
""",
    )
    print(f'[mega_fig2] Variance partition (n={vp["n_doubles"]}): floor={vp["pct_floor"]:.1f}%, beyond={vp["pct_beyond"]:.1f}%, pair={vp["pct_pair"]:.1f}%, partner={vp["pct_partner"]:.1f}%, inter={vp["pct_inter"]:.1f}%')
    print(f'[mega_fig2] IUT p-values (dG_add > 0): {iut_notes}')
    print(f'[mega_fig2] Saved {out_path}.{{png,pdf}}')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100)
    ap.add_argument('--procs', type=int, default=4)
    args = ap.parse_args()
    build_mega_splits_fig2(B=args.B, procs=args.procs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

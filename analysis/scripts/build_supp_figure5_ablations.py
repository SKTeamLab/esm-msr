#!/usr/bin/env python3
"""Build Supplementary Figure 5: General ESM-MSR ablations across the four domain-grouped epistasis levels.

Replaces the 4-bar masking-only supp_figure5 with a comprehensive 10-ablation comparison spanning:
  - Reference & data/context controls: ESM-MSR (unmasked), Dual-WT (context ctrl), Singles only (no doubles)
  - Masking ablations: One-at-a-time masking (p1), Masked marginal (p1_marg)
  - Loss/training ablations: Plain MSE (no Tobit), No teacher forcing (tf_mix=0)
  - Architecture/input ablations: Shared LoRA (single fused adapter), MLP readout head, Sequence only

No embedded figure title or panel title banners (clean Nature SI style: panel letters a-d + per-panel y-axis labels).

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:analysis:. \\
        python -u analysis/scripts/build_supp_figure5_ablations.py --B 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import style
from msr_analysis.data import load_frame
from msr_analysis.paths import REFERENCE, atomic_to_csv, atomic_write_text, results_dir
from pipelines import p06_epistasis_hierarchy as p06


# (display_label, key, family_id_or_ctx, color)
ABLATION_SPECS: list[tuple[str, str, str, str]] = [
    ('ESM-MSR', 'p0', 'FINAL_p0', '#111111'),
    ('Dual-WT (ctx ctrl)', 'ctx', 'CTX', '#94a3b8'),
    ('Singles only', 'pw0', 'FINAL_p0_pw0', '#475569'),
    ('One-at-a-time mask', 'p1', 'FINAL_p1', '#2563eb'),
    ('Masked marginal', 'p1m', 'FINAL_p1_marg', '#60a5fa'),
    ('Naive MSE (no rank)', 'naive_norank', 'FINAL_p0_naive_norank', '#d97706'),
    ('No teacher forcing', 'notf', 'FINAL_p0_notf', '#ea580c'),
    ('Shared LoRA', 'shared', 'FINAL_p0_shared', '#0d9488'),
    ('MLP readout head', 'mlp', 'FINAL_p0_mlp_probe', '#16a34a'),
    ('Sequence only', 'seq', 'FINAL_p0_seqonly', '#7c3aed'),
]

LEVEL_SPECS: list[tuple[str, str, str, str]] = [
    ('a', 'naive_rho', 'naive_rho_sub0', 'Raw non-additivity ρ'),
    ('b', 'beyond_rho', 'beyond_rho_sub0', 'Floor-corrected ρ'),
    ('c', 'line_rho', 'line_rho_sub0', 'Partner ρ'),
    ('d', 'cell_mag_pooled', 'cell_mag_pooled_sub0', 'Mutant interaction ρ'),
]


def build_supp_figure5_ablations(*, B: int = 100, jobs: int = 6, seed: int = 11, plot_only: bool = False) -> Path:
    supp_dir = results_dir('supplementary_figs')
    boot_csv = supp_dir / 'fig5_epistasis_levels_ablations_bootstrap_test.csv'
    if plot_only and boot_csv.exists():
        T = pd.read_csv(boot_csv)
        B = int(T['B'].iloc[0]) if 'B' in T.columns and len(T) else B
    else:
        fr = load_frame('tsuboyama_capped_test')
        sp = fr.spine
        epi_sp = p06._prep_epi_spine(sp)

        fams = [fam for _, _, fam, _ in ABLATION_SPECS if fam != 'CTX']
        f_fin = p06.load_final_frame('tsuboyama_capped_test', families=fams)
        revs = [p06._ctx_rev_for_seed(sp, 'test', s) for s in (1, 2, 3)]
        have_ctx = all(rv is not None for rv in revs)

        tables_map = {}
        models_spec: list[tuple[str, str, str]] = []

        for disp, key, fam, _col in ABLATION_SPECS:
            if fam == 'CTX':
                if not have_ctx:
                    continue
                for s in (1, 2, 3):
                    tables_map[(key, s)] = p06._make_epi_table_fast(
                        epi_sp,
                        f_fin.preds['FINAL_p0:wt'][s - 1],
                        f_fin.preds['FINAL_p0:comb'][s - 1],
                        heads=('epi', 'ctx', 'add'),
                        wt_rev=revs[s - 1],
                    )
                models_spec.append((disp, key, 'ctx'))
            else:
                k_wt, k_cb = f'{fam}:wt', f'{fam}:comb'
                if k_wt not in f_fin.preds or k_cb not in f_fin.preds:
                    continue
                ns = f_fin.preds[k_cb].shape[0]
                for s in range(ns):
                    tables_map[(key, s + 1)] = p06._make_epi_table_fast(
                        epi_sp,
                        f_fin.preds[k_wt][s],
                        f_fin.preds[k_cb][s],
                        heads=('epi', 'add'),
                    )
                models_spec.append((disp, key, 'epi'))

        # −dG_add floor-saturation ceiling control
        dg_json = json.loads((REFERENCE / 'dG_wt.json').read_text()) if (REFERENCE / 'dG_wt.json').exists() else {}
        c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp['code'].astype(str)])
        wt_true = np.where((sp['n_mut'] == 1).to_numpy(), sp['y'].to_numpy(float), sp['ddG_additive_ML'].to_numpy(float))
        tables_map[('floor', 1)] = p06._make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
        models_spec.append(('−dG_add', 'floor', 'epi'))

        T, reps, metric_names = p06._fast_boot_epistasis_models(tables_map, models_spec, B=B, seed=seed, jobs=jobs)

        atomic_to_csv(T, boot_csv, index=False, float_format='%.5f')
        model_order = [m for m, _, _ in models_spec]
        atomic_to_csv(
            p06._slice_paired_tests(T, reps, model_order, metric_names, 'ESM-MSR'),
            supp_dir / 'fig5_epistasis_levels_ablations_paired_test.csv',
            index=False,
            float_format='%.5f',
        )

    # Draw clean 1x4 bar chart (no figure title, no panel title banners, no redundant "Retrained" bar)
    drawn = [(disp, col) for disp, _, _, col in ABLATION_SPECS if (T['model'] == disp).any()]
    n_m = len(drawn)
    xs = np.arange(n_m, dtype=float)
    bar_w = 0.72
    dash_hw = 0.41

    all_mets = [m for _, m, _, _ in LEVEL_SPECS] + [ms for _, _, ms, _ in LEVEL_SPECS]
    sub_all = T[T['metric'].isin(all_mets) & T['model'].isin([d for d, _ in drawn])]
    ylo = min(-0.08, float(np.nanmin(sub_all[['lo', 'value']].to_numpy())) - 0.04)
    yhi = max(0.85, float(np.nanmax(sub_all[['hi', 'value']].to_numpy())) + 0.08)

    fig, axes = plt.subplots(1, len(LEVEL_SPECS), figsize=(16.4, 5.8), sharey=True, facecolor='white')
    fig.subplots_adjust(left=0.055, right=0.992, top=0.925, bottom=0.285, wspace=0.19)

    for idx, (ax, (letter, m_all, m_gt0, ylab)) in enumerate(zip(axes, LEVEL_SPECS)):
        row_all = T[T['metric'] == m_all].set_index('model')
        row_gt0 = T[T['metric'] == m_gt0].set_index('model')

        for i, (disp, col) in enumerate(drawn):
            if disp not in row_all.index:
                continue
            r = row_all.loc[disp]
            v, lo, hi = float(r['value']), float(r['lo']), float(r['hi'])
            ax.bar(
                xs[i], v, width=bar_w, color=col, edgecolor='#222222', lw=0.65, zorder=3,
            )
            if np.isfinite(lo) and np.isfinite(hi):
                ax.errorbar(
                    xs[i], v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                    fmt='none', ecolor=style.RING, elinewidth=1.05, capsize=2.4, capthick=0.95, zorder=4,
                )
            if disp in row_gt0.index:
                v0 = float(row_gt0.loc[disp, 'value'])
                if np.isfinite(v0):
                    ax.plot(
                        [xs[i] - dash_hw, xs[i] + dash_hw], [v0, v0],
                        color='#000000', lw=2.2, solid_capstyle='butt', zorder=5,
                    )

        # Red dotted −dG_add floor ceiling in Panel a
        if idx == 0 and '−dG_add' in row_all.index:
            fv = float(row_all.loc['−dG_add', 'value'])
            if np.isfinite(fv):
                ax.axhline(fv, color='#b91c1c', ls=':', lw=1.7, zorder=4.5)
            leg_h = [
                Line2D([0], [0], color='#000000', lw=2.2, label=r'$\Delta G_{\mathrm{add}} > 0$'),
                Line2D([0], [0], color='#b91c1c', ls=':', lw=1.7, label=r'$-\Delta G_{\mathrm{add}}$'),
            ]
            ax.legend(handles=leg_h, loc='upper right', fontsize=9.8, frameon=True, framealpha=0.92, edgecolor='#cccccc', handlelength=1.4, borderpad=0.30)

        ax.axhline(0.0, color='#111111', lw=0.8, zorder=2.5)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax.set_xlim(-0.65, n_m - 0.35)
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel(ylab, fontsize=11.6, fontweight='semibold', color='#111111', labelpad=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([d for d, _ in drawn], rotation=42, ha='right', rotation_mode='anchor', fontsize=9.8)
        ax.tick_params(axis='y', labelsize=10.2, labelleft=(idx == 0))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.canvas.draw()
    for idx, (ax, (letter, _, _, _)) in enumerate(zip(axes, LEVEL_SPECS)):
        pos = ax.get_position()
        dx = -0.036 if idx == 0 else -0.022
        fig.text(pos.x0 + dx, pos.y1 + 0.052, letter, ha='left', va='top', fontsize=15.5, fontweight='bold')

    out_path = supp_dir / 'supp_figure5'
    style.save(fig, out_path)

    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    note = (
        'Supplementary Figure — ESM-MSR ablations across the four domain-grouped epistasis levels\n'
        '=========================================================================================\n\n'
        f'Homology-Restricted MegaScale test doubles with both constituent singles measured (n = 12,455 doubles across 13 domains; '
        f'mean per-domain Spearman\'s rho across 13 domains; 3 seeds averaged per ablation; red whiskers: 95% joint domain x seed bootstrap, B = {B:,}; '
        'black horizontal dashes: unsaturated subset ΔG_add > 0 kcal/mol; red dotted line in Panel a: −ΔG_add floor-saturation ceiling).\n\n'
        'Models compared across Panels a–d: ESM-MSR (reference unmasked dual-view), Dual-WT (context-only control running the WT LoRA in the MT seat), '
        'Singles only (block_pair_weight = 0, skipping all double-mutant training blocks), One-at-a-time masking (independent site masking during training and inference), '
        'Masked marginal (additive masked-marginal MT pass, which collapses mutant-interaction epistasis to zero), Naive MSE (no rank) (plain MSE without Tobit NLL or ListMLE rank loss, excluding range-tagged cells), '
        'No teacher forcing (tf_mix = 0), Shared LoRA (single fused LoRA adapter shared by WT and MT passes), MLP readout head (hidden = 512), and Sequence only (omitting 3D backbone coordinates and structure tokens).\n\n'
        'a. Raw non-additivity ρ (mean per-domain Spearman on raw δΔΔG).\n'
        '  b. Floor-corrected ρ (mean per-domain Spearman after per-domain quantile-bin floor subtraction: r = δΔΔG − E_d[δΔΔG | ΔG_add], r\' = δΔΔG\' − E_d[δΔΔG\' | ΣΔΔG\']; collapses −ΔG_add identically to 0.000).\n'
        '  c. Partner ρ (mean per-domain Spearman over site-pair-centered row/column partner-identity offsets with >= 3 doubles).\n'
        '  d. Mutant interaction ρ (mean per-domain Spearman over NaN-aware double-centered mutant-pair cells: per-domain floor-corrected measured r vs. unsmoothed predicted δΔΔG\').\n'
    )
    atomic_write_text(ann_dir / 'supp_figure5.txt', note)
    print(f'[build_supp_figure5_ablations] Saved {out_path}.{{png,pdf}} (B={B})')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()
    build_supp_figure5_ablations(B=args.B, jobs=args.jobs, seed=args.seed, plot_only=args.plot_only)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

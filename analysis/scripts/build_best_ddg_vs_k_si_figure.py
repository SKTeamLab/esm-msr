#!/usr/bin/env python3
"""Build Rule-7-compliant SI figure: best measured ddG recovered among top K per protein.

Recreates the Homology-Restricted MegaScale single-mutant (Cys excluded) ``best_ddg_vs_k``
two-panel screening figure (``p09_screening.py``) in publication-clean SI style matching
Main Figure 4b--c and Figure S7 (no embedded suptitle/footnotes, lowercase bold panel
letters ``a`` / ``b``, canonical model palette/order including ``ESM-MSR σ=0.5`` and true
independent-masked zero-shot ``ESM3-small-open``).

Outputs inside ``analysis/results/00_supplementary_figs/``:
  - ``_best_ddg_vs_k.{png,pdf}``
  - ``annotations/_best_ddg_vs_k.txt``
  - ``_best_ddg_vs_k_data.csv``
  - ``_best_ddg_vs_k_pvalues.csv``
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.paths import atomic_to_csv, atomic_write_text
from pipelines._tsu_common import (
    add_bonferroni_by_group,
    best_other,
    compare_grouped,
    load_tsu_test_frame,
    make_domain_counts,
)
from pipelines.p09_screening import KS_TICKS, _compute_best_ddg_curve, _single_columns

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'analysis' / 'results' / '00_supplementary_figs'
ANN_DIR = OUT_DIR / 'annotations'


def _draw_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    models_to_draw: list[dict],
    ks_ticks: list[int],
    panel_letter: str,
    panel_header: str,
) -> None:
    ks = sorted(df['K'].unique())
    orc = df[df['column'] == 'Oracle (best in domain)'].sort_values('K')
    rnd = df[df['column'] == 'Random picks'].sort_values('K')

    ax.plot(orc['K'], orc['value'], color='#2c3e50', ls=':', lw=1.6,
            label='Oracle (best in domain)', zorder=2)
    ax.plot(rnd['K'], rnd['value'], color='#c0392b', ls='--', lw=1.4,
            label='Random picks (exact expectation)', zorder=2)
    ax.axhline(0.0, color='#888888', lw=0.7, ls=':', zorder=1)
    for b_k in (6, 24, 96):
        if b_k in ks:
            ax.axvline(b_k, color='#cccccc', lw=0.8, ls='--', zorder=1)

    for c in models_to_draw:
        sub = df[df['column'] == c['name']].sort_values('K')
        if sub.empty:
            continue
        is_main = c['name'] == 'ESM-MSR'
        is_s05 = c['name'] == 'ESM-MSR σ=0.5'
        color = '#4d4d4d' if is_s05 else c['color']
        ls = '--' if is_s05 else c.get('ls', '-')
        lw = 2.3 if is_main else (1.9 if is_s05 else 1.6)
        z = 7 if is_main else (6 if is_s05 else 4)
        disp = 'ESM-MSR ($\\sigma = 0.5$)' if is_s05 else M.BY_NAME[c['name']].label
        ax.plot(sub['K'], sub['value'], color=color, ls=ls, lw=lw, label=disp, zorder=z)
        if is_main:
            ax.fill_between(sub['K'], sub['lo'], sub['hi'],
                            color=color, alpha=0.16, lw=0, zorder=z - 1)

    ax.set_xscale('log')
    ax.set_xticks(ks_ticks)
    ax.set_xticklabels([str(k) for k in ks_ticks])
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(0.92, max(ks_ticks) * 1.08)
    ax.set_xlabel(r'Variants screened per protein ($K$)', fontsize=10)
    ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(panel_header, loc='left', fontsize=9.8, fontweight='bold', pad=8)
    ax.text(
        -0.06, 1.045, panel_letter,
        transform=ax.transAxes, fontsize=12.5, fontweight='bold',
        ha='right', va='bottom',
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=100,
                    help='Joint domain x seed bootstrap replicates (default: 100 draft)')
    args = ap.parse_args()

    if hasattr(style, 'apply'):
        style.apply()
    fr, _ = load_tsu_test_frame('capped')
    sp = fr.spine
    single = (sp['use'] & (sp['n_mut'] == 1)).to_numpy()
    to_cys = (sp['mut'].astype(str).str[-1] == 'C').to_numpy()
    pool_mask = single & ~to_cys
    libs = sorted(np.unique(sp['group'].to_numpy()[pool_mask]))
    counts = make_domain_counts(libs, B=args.B, seed=5)
    best, _ = best_other(fr)
    cols = _single_columns(fr, best, include_sigma05=True)

    # Enforce canonical Rule 5 order: zero-shot ending with ESM3, transfer starting with ESM-MSR, then supervised
    canonical_order = [
        'ProSST', 'ProteinMPNN', 'ESM3-small-open',
        'ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS',
        'GeoDDG-3D', 'Rosetta',
    ]
    order_idx = {name: i for i, name in enumerate(canonical_order)}
    cols = sorted(cols, key=lambda c: order_idx.get(c['name'], 999))

    ks_all = list(range(1, max(KS_TICKS) + 1))
    d_all, best_vals = _compute_best_ddg_curve(fr, cols, pool_mask, libs, counts, ks=ks_all)
    pvals = add_bonferroni_by_group(
        pd.DataFrame(compare_grouped(fr, best_vals, [f'K = {k}' for k in KS_TICKS], counts, libs, B_mut=args.B))
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(d_all, OUT_DIR / '_best_ddg_vs_k_data.csv', index=False, float_format='%.4f')
    atomic_to_csv(pvals, OUT_DIR / '_best_ddg_vs_k_pvalues.csv', index=False, float_format='%.4g')

    # Panel a: MegaScale-retrained transfer models (ESM-MSR first)
    retrained = [c for c in cols if c['cat'] == 'transfer']
    # Panel b: ESM-MSR + zero-shot & externally supervised models
    others = [c for c in cols if c['name'] == 'ESM-MSR' or c['cat'] in ('zeroshot', 'supervised')]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    _draw_panel(ax1, d_all, retrained, KS_TICKS, 'a', 'Retrained on Homology-Restricted MegaScale')
    _draw_panel(ax2, d_all, others, KS_TICKS, 'b', 'Zero-shot and externally supervised (vs. ESM-MSR)')
    ax1.set_ylabel(r'Best measured $\Delta\Delta G$ in top $K$ (kcal/mol)', fontsize=10)
    ax1.legend(loc='lower right', ncol=2, fontsize=7.6, framealpha=0.92, edgecolor='#cccccc')
    ax2.legend(loc='lower right', ncol=2, fontsize=7.6, framealpha=0.92, edgecolor='#cccccc')

    fig.tight_layout(w_pad=2.2)
    style.save(fig, OUT_DIR / '_best_ddg_vs_k')

    # Extract key summary values for the companion annotation
    def _val(col: str, k: int) -> float:
        sub = d_all[(d_all['column'] == col) & (d_all['K'] == k)]
        return float(sub['value'].iloc[0]) if not sub.empty else float('nan')

    n_var = int(pool_mask.sum())
    n_dom = len(libs)
    orc_v = _val('Oracle (best in domain)', 1)
    ann_lines = [
        f'Homology-Restricted MegaScale test set ({n_dom} domains, n = {n_var:,} single mutants excluding mutations to cysteine; single-mutant heads; 3-seed means for retrained models; screening budgets K = 1 to 96).',
        '',
        f'a. Comparison against MegaScale-retrained transfer baselines (ESM-MSR, ESM-MSR σ = 0.5, Mutate Everything, ThermoMPNN, and SPURS). Curves show the mean across {n_dom} test domains of the highest measured ΔΔG among each model\'s top-K ranked single mutants (K = 1, ..., 96); dotted dark blue line: oracle maximum per domain ({orc_v:+.2f} kcal/mol); dashed red line: exact random-pick expectation ({_val("Random picks", 1):+.2f} at K = 1 to {_val("Random picks", 96):+.2f} kcal/mol at K = 96); shaded grey band: 95% joint domain × seed bootstrap CI for ESM-MSR (B = {args.B:,}); vertical dashed lines mark screening budgets K = 6, 24, and 96. ESM-MSR recovers +{_val("ESM-MSR", 1):.2f}, +{_val("ESM-MSR", 6):.2f}, +{_val("ESM-MSR", 24):.2f}, and +{_val("ESM-MSR", 96):.2f} kcal/mol at K = 1, 6, 24, and 96 (vs. ESM-MSR σ = 0.5 +{_val("ESM-MSR σ=0.5", 1):.2f}, +{_val("ESM-MSR σ=0.5", 6):.2f}, +{_val("ESM-MSR σ=0.5", 24):.2f}, +{_val("ESM-MSR σ=0.5", 96):.2f}; SPURS +{_val("SPURS", 1):.2f}, +{_val("SPURS", 6):.2f}, +{_val("SPURS", 24):.2f}, +{_val("SPURS", 96):.2f}; ThermoMPNN +{_val("ThermoMPNN", 1):.2f}, +{_val("ThermoMPNN", 6):.2f}, +{_val("ThermoMPNN", 24):.2f}, +{_val("ThermoMPNN", 96):.2f}; Mutate Everything +{_val("MutateEverything", 1):.2f}, +{_val("MutateEverything", 6):.2f}, +{_val("MutateEverything", 24):.2f}, +{_val("MutateEverything", 96):.2f} kcal/mol).',
        '',
        f'b. Comparison of ESM-MSR against zero-shot models (ProSST, ProteinMPNN, and ESM3-small-open) and externally supervised baselines not trained on MegaScale (GeoDDG-3D and Rosetta). ESM-MSR outperforms all zero-shot and externally supervised baselines across small and moderate screening budgets (at K = 1 / 24: ESM-MSR +{_val("ESM-MSR", 1):.2f} / +{_val("ESM-MSR", 24):.2f} vs. ESM3-small-open +{_val("ESM3-small-open", 1):.2f} / +{_val("ESM3-small-open", 24):.2f}, ProteinMPNN +{_val("ProteinMPNN", 1):.2f} / +{_val("ProteinMPNN", 24):.2f}, GeoDDG-3D +{_val("GeoDDG-3D", 1):.2f} / +{_val("GeoDDG-3D", 24):.2f}, and Rosetta +{_val("Rosetta", 1):.2f} / +{_val("Rosetta", 24):.2f} kcal/mol).',
    ]
    atomic_write_text(ANN_DIR / '_best_ddg_vs_k.txt', '\n'.join(ann_lines) + '\n')
    print(f'Wrote {OUT_DIR / "_best_ddg_vs_k.{png,pdf}"} (B={args.B}, n_dom={n_dom}, n_var={n_var})')
    for k in (1, 6, 24, 96):
        print(
            f'  K={k:2d}: ESM-MSR={_val("ESM-MSR", k):+.3f}  '
            f's0.5={_val("ESM-MSR σ=0.5", k):+.3f}  '
            f'SPURS={_val("SPURS", k):+.3f}  '
            f'TMPNN={_val("ThermoMPNN", k):+.3f}  '
            f'ME={_val("MutateEverything", k):+.3f}  '
            f'ESM3={_val("ESM3-small-open", k):+.3f}  '
            f'GeoDDG={_val("GeoDDG-3D", k):+.3f}'
        )


if __name__ == '__main__':
    main()

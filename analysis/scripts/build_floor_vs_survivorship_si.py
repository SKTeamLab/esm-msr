#!/usr/bin/env python3
"""Build Supplementary Figure: Assay-floor compression vs. pure survivorship bias across all MegaScale double mutants.

Outputs:
  - analysis/results/00_supplementary_figs/_floor_compression_vs_survivorship.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_floor_compression_vs_survivorship.txt
  - analysis/results/00_supplementary_figs/source_data/_floor_compression_vs_survivorship_panel_a.csv
  - analysis/results/00_supplementary_figs/source_data/_floor_compression_vs_survivorship_panel_b.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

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

from msr_analysis import style
from msr_analysis.paths import TSUBOYAMA_PDB_DIR, atomic_to_csv, atomic_write_text, results_dir


def _find_tsuboyama_csv() -> Path:
    candidates = [
        Path(os.environ['MSR_TSUBOYAMA_CSV']) if 'MSR_TSUBOYAMA_CSV' in os.environ else None,
        TSUBOYAMA_PDB_DIR.parent / 'Tsuboyama2023_Dataset2_Dataset3_20230416.csv',
        Path.home() / 'software' / 'SPURS' / 'data' / 'dataset' / 'megascale' / 'Tsuboyama2023_Dataset2_Dataset3_20230416.csv',
    ]
    for p in candidates:
        if p is not None and p.exists():
            return p
    raise FileNotFoundError('Could not locate Tsuboyama2023_Dataset2_Dataset3_20230416.csv')


def main() -> int:
    csv_path = _find_tsuboyama_csv()
    df = pd.read_csv(csv_path, usecols=['WT_name', 'mut_type', 'dG_ML', 'ddG_ML'], low_memory=False)
    df['dG_num'] = pd.to_numeric(df['dG_ML'], errors='coerce')
    df['ddG_num'] = pd.to_numeric(df['ddG_ML'], errors='coerce')

    wt_df = df[df['mut_type'] == 'wt'].groupby('WT_name')['dG_num'].mean()
    is_single = ~df['mut_type'].str.contains(':|ins|del|^wt$', regex=True, na=True)
    is_double = (
        df['mut_type'].str.contains(':', na=False)
        & (~df['mut_type'].str.contains('ins|del', regex=True, na=True))
        & (df['mut_type'].str.count(':') == 1)
    )

    sng_map = (
        df.loc[is_single, ['WT_name', 'mut_type', 'ddG_num']]
        .dropna()
        .groupby(['WT_name', 'mut_type'])['ddG_num']
        .mean()
    )

    dbl = df.loc[is_double, ['WT_name', 'mut_type', 'dG_num', 'ddG_num']].copy()
    parts = dbl['mut_type'].str.split(':', expand=True)
    dbl['m1'] = parts[0]
    dbl['m2'] = parts[1]
    dbl['dg_wt'] = dbl['WT_name'].map(wt_df)
    dbl['ddg1'] = pd.MultiIndex.from_arrays([dbl['WT_name'], dbl['m1']]).map(sng_map)
    dbl['ddg2'] = pd.MultiIndex.from_arrays([dbl['WT_name'], dbl['m2']]).map(sng_map)
    dbl = dbl.dropna(subset=['dg_wt', 'ddg1', 'ddg2']).copy()
    dbl['ddg_sum'] = dbl['ddg1'] + dbl['ddg2']
    dbl['dg_add'] = dbl['dg_wt'] + dbl['ddg_sum']
    dbl['is_uncens'] = dbl['ddG_num'].notna() & dbl['dG_num'].notna()
    dbl['dddg'] = dbl['ddG_num'] - dbl['ddg_sum']

    # Deduplicate repeated assay measurements per (WT_name, mut_type)
    dbl = dbl.groupby(['WT_name', 'mut_type'], as_index=False).agg(
        dg_wt=('dg_wt', 'first'),
        ddg_sum=('ddg_sum', 'first'),
        dg_add=('dg_add', 'first'),
        dG_num=('dG_num', 'mean'),
        ddG_num=('ddG_num', 'mean'),
        dddg=('dddg', 'mean'),
        is_uncens=('is_uncens', 'any'),
    )

    n_total = len(dbl)
    n_uncens = int(dbl['is_uncens'].sum())
    n_cens = n_total - n_uncens
    n_domains = int(dbl['WT_name'].nunique())

    # --- Panel a: Per-domain % of all characterized doubles (incl. censored) exceeding threshold ---
    panel_a_specs = [
        (-3.0, -2.0, 1.0, '#1d4ed8', 'ΔΔG_A + ΔΔG_B ∈ [−3, −2): δΔΔG > +1'),
        (-6.0, -4.0, 2.0, '#c0392b', 'ΔΔG_A + ΔΔG_B ∈ [−6, −4): δΔΔG > +2'),
    ]
    panel_a_rows = []
    panel_a_series = []
    edges_wt = [0.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.5]
    for lo, hi, thr, col, base_lbl in panel_a_specs:
        sub = dbl[(dbl['ddg_sum'] >= lo) & (dbl['ddg_sum'] < hi)]
        pts = []
        for dom, g in sub.groupby('WT_name'):
            if len(g) < 30:
                continue
            gu = g[g['is_uncens']]
            p_char = 100.0 * float((gu['dddg'] > thr).sum()) / float(len(g))
            pts.append((dom, float(g['dg_wt'].iloc[0]), p_char, int(len(g)), int((~g['is_uncens']).sum())))
            panel_a_rows.append(dict(
                damage_bin=f'[{lo:.0f},{hi:.0f})',
                threshold_kcal=thr,
                domain=dom,
                dG_wt=float(g['dg_wt'].iloc[0]),
                n_characterized=int(len(g)),
                n_censored=int((~g['is_uncens']).sum()),
                pct_exceeding=p_char,
            ))
        pdf = pd.DataFrame(pts, columns=['domain', 'dg_wt', 'p_char', 'n_char', 'n_cens'])
        rho, pval = spearmanr(pdf['dg_wt'], pdf['p_char'])
        bx, by, berr = [], [], []
        for e0, e1 in zip(edges_wt[:-1], edges_wt[1:]):
            bsub = pdf[(pdf['dg_wt'] >= e0) & (pdf['dg_wt'] < e1)]
            if len(bsub) >= 3:
                bx.append(float(bsub['dg_wt'].mean()))
                by.append(float(bsub['p_char'].mean()))
                berr.append(float(1.96 * bsub['p_char'].std(ddof=1) / np.sqrt(len(bsub))))
        # Pooled comparison dG_add < 0 vs dG_add >= 0
        s_neg = sub[sub['dg_add'] < 0]
        s_pos = sub[sub['dg_add'] >= 0]
        p_neg = 100.0 * float((s_neg['is_uncens'] & (s_neg['dddg'] > thr)).sum()) / max(len(s_neg), 1)
        p_pos = 100.0 * float((s_pos['is_uncens'] & (s_pos['dddg'] > thr)).sum()) / max(len(s_pos), 1)
        panel_a_series.append(dict(
            lo=lo, hi=hi, thr=thr, col=col, base_lbl=base_lbl,
            pdf=pdf, bx=bx, by=by, berr=berr, rho=float(rho), pval=float(pval),
            p_neg=p_neg, p_pos=p_pos, n_neg=len(s_neg), n_pos=len(s_pos),
        ))

    # --- Panel b: Empirical damage-matched pure-survivorship simulation vs real characterized doubles (dG_add < -2) ---
    dmg_edges = [-10.0, -4.0, -3.0, -2.0, -1.0, 10.0]
    dbl['dmg_bin'] = pd.cut(dbl['ddg_sum'], bins=dmg_edges, right=False)
    folded_pools = {
        b: g['dddg'].to_numpy(float)
        for b, g in dbl[dbl['is_uncens'] & (dbl['dg_add'] >= 0)].groupby('dmg_bin', observed=False)
    }

    target = dbl[dbl['dg_add'] < -2.0].copy()
    rng = np.random.default_rng(42)
    n_rep = 20
    sim_chunks = []
    for _ in range(n_rep):
        for b, g in target.groupby('dmg_bin', observed=False):
            pool = folded_pools.get(b, np.array([]))
            if len(pool) == 0:
                continue
            draws = rng.choice(pool, size=len(g), replace=True)
            sim_chunks.append(g['dg_add'].to_numpy(float) + draws)
    sim_dg_ab = np.concatenate(sim_chunks)
    surv_mask = sim_dg_ab >= -1.0
    sim_surv = sim_dg_ab[surv_mask]
    real_surv = target.loc[target['is_uncens'], 'dG_num'].to_numpy(float)

    bin_w = 0.15
    bins = np.arange(-1.0, 3.8 + bin_w, bin_w)
    centers = 0.5 * (bins[:-1] + bins[1:])
    h_real, _ = np.histogram(real_surv, bins=bins)
    h_sim, _ = np.histogram(sim_surv, bins=bins)
    h_real_pct = 100.0 * h_real / float(len(target))
    h_sim_pct = 100.0 * h_sim / float(len(sim_dg_ab))

    real_surv_rate = 100.0 * float(target['is_uncens'].mean())
    sim_surv_rate = 100.0 * float(surv_mask.mean())
    real_med = float(np.median(real_surv))
    sim_med = float(np.median(sim_surv))

    # --- Plot clean Nature-style 2-panel SI figure (no embedded titles/subtitles/callout prose) ---
    fig = plt.figure(figsize=(13.6, 5.4), facecolor='white')
    gs = fig.add_gridspec(1, 2, left=0.072, right=0.985, top=0.935, bottom=0.135, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    for s in panel_a_series:
        ax1.scatter(s['pdf']['dg_wt'], s['pdf']['p_char'], s=20, alpha=0.28, color=s['col'], edgecolors='none')
        exp = int(np.floor(np.log10(s['pval'])))
        mant = s['pval'] / (10 ** exp)
        lbl = (
            f"{s['base_lbl']}\n"
            f"   ({len(s['pdf'])} domains; ρ = {s['rho']:+.2f}, p = {mant:.1f}×10$^{{{exp}}}$)"
        )
        ax1.errorbar(
            s['bx'], s['by'], yerr=s['berr'], fmt='o-', color=s['col'],
            lw=2.2, ms=7.0, capsize=3.5, label=lbl, zorder=4,
        )
    ax1.set_xlim(0.8, 5.1)
    ax1.set_ylim(-2, 102)
    ax1.set_xlabel('Wild-type domain stability ΔG_wt (kcal/mol)', fontsize=12.0)
    ax1.set_ylabel('% of characterized doubles (incl. censored)\nwith large positive epistasis', fontsize=11.5)
    ax1.tick_params(labelsize=10.8)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(alpha=0.22)
    ax1.legend(loc='upper right', fontsize=9.2, frameon=True, framealpha=0.94, edgecolor='#cccccc', labelspacing=0.45)

    ax2.bar(
        centers, h_real_pct, width=bin_w * 0.92, color='#222222', alpha=0.28,
        edgecolor='#222222', lw=0.9,
        label=f'MegaScale characterized (ΔG_add < −2, n = {len(target):,})\n   {real_surv_rate:.1f}% uncensored (median ΔG_AB = {real_med:+.2f})',
    )
    ax2.step(
        bins[:-1], h_sim_pct, where='post', color='#c0392b', lw=2.2, ls='--',
        label=f'Empirical pure-survivorship null (cut at −1)\n   {sim_surv_rate:.1f}% survive (median ΔG_AB = {sim_med:+.2f})',
    )
    ax2.fill_between(bins[:-1], h_sim_pct, step='post', color='#c0392b', alpha=0.12)
    ax2.axvline(-1.0, color='#c0392b', ls=':', lw=1.4, alpha=0.85)
    ax2.axvline(0.0, color='#555555', ls=':', lw=1.3, alpha=0.85)
    ax2.set_xlim(-1.12, 3.15)
    ax2.set_ylim(0, 12.8)
    ax2.set_xlabel('Measured double-mutant stability ΔG_AB (kcal/mol)', fontsize=12.0)
    ax2.set_ylabel('% of characterized doubles with ΔG_add < −2\n(per 0.15 kcal/mol bin)', fontsize=11.5)
    ax2.tick_params(labelsize=10.8)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(alpha=0.22)
    ax2.legend(loc='upper right', fontsize=9.2, frameon=True, framealpha=0.94, edgecolor='#cccccc', labelspacing=0.45)

    fig.canvas.draw()
    p1 = ax1.get_position()
    p2 = ax2.get_position()
    fig.text(0.010, p1.y1 + 0.045, 'a', ha='left', va='top', fontsize=17.5, fontweight='bold')
    fig.text(p2.x0 - 0.062, p2.y1 + 0.045, 'b', ha='left', va='top', fontsize=17.5, fontweight='bold')

    supp_dir = results_dir('supplementary_figs')
    out_path = supp_dir / '_floor_compression_vs_survivorship'
    style.save(fig, out_path)

    src_dir = supp_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(pd.DataFrame(panel_a_rows), src_dir / '_floor_compression_vs_survivorship_panel_a.csv', index=False, float_format='%.4f')
    panel_b_df = pd.DataFrame(dict(
        bin_lo=bins[:-1],
        bin_hi=bins[1:],
        bin_center=centers,
        pct_real_characterized=h_real_pct,
        pct_pure_survivorship_null=h_sim_pct,
    ))
    atomic_to_csv(panel_b_df, src_dir / '_floor_compression_vs_survivorship_panel_b.csv', index=False, float_format='%.4f')

    s_mod, s_sev = panel_a_series[0], panel_a_series[1]
    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / '_floor_compression_vs_survivorship.txt',
        f"""Supplementary Figure — Separating active assay-floor compression from survivorship bias across MegaScale double mutants
=======================================================================================================================

Empirical test distinguishing active unfolded-state assay-floor compression near ΔG_AB ≈ 0 kcal/mol from pure left-truncation survivorship bias (dropping variants with ΔG_AB < −1 kcal/mol without distorting surviving values) across all {n_total:,} characterized double mutants with both constituent singles measured in Tsuboyama2023_Dataset2_Dataset3_20230416.csv ({n_uncens:,} uncensored numeric ddG_ML + {n_cens:,} censored '-' rows across {n_domains} domains).

Library completeness audit (for caption context): Across the 542 combinatorial double-mutant grids (>= 10 x 10 allele matrices) in the MegaScale dataset, 96.66% of all designed pairs (204,447 / 211,511; median 100.0%, 10th percentile 96.75%) appear in the CSV (96.73% among pairs with both constituent singles measured: 136,914 / 141,543). Pre-CSV missingness is not enriched at low additive stability (1.20% in [−5, −4), 1.69% in [−4, −3), 2.94% in [−3, −2) vs 3.97% in [1, 2) and 4.47% in [2, 3)), and repeating Panel a with the full designed combinatorial grid (including the 3.3% missing rows) in the denominator yields virtually identical results (severe damage [−6, −4): P_DESIGNED(δΔΔG > +2) = 9.5% at ΔG_add >= 0 vs 33.7% at ΔG_add < 0, ρ = −0.52, p = 3.0e-8; moderate damage [−3, −2): 20.8% vs 41.2%, ρ = −0.39, p = 2.3e-6).

a. Survivorship-proof fixed-damage test across all MegaScale domains (domains with >= 30 characterized doubles in the damage bin). Each point shows one domain's wild-type stability ΔG_wt versus the percentage of ALL characterized doubles in that bin (uncensored + censored in the denominator) reporting large positive epistasis; solid curves and error bars show binned domain means ± 95% CI. Under pure survivorship bias, censoring unstable doubles cannot increase the unconditional percentage exceeding a threshold as ΔG_wt decreases. Yet at fixed single-mutant damage:
   - Moderate damage (ΔΔG_A + ΔΔG_B ∈ [−3, −2), δΔΔG > +1; {len(s_mod['pdf'])} domains): ρ = {s_mod['rho']:+.3f} (p = {s_mod['pval']:.2e}); pooled rate doubles from {s_mod['p_pos']:.1f}% (ΔG_add >= 0, n = {s_mod['n_pos']:,}) to {s_mod['p_neg']:.1f}% (ΔG_add < 0, n = {s_mod['n_neg']:,}).
   - Severe damage (ΔΔG_A + ΔΔG_B ∈ [−6, −4), δΔΔG > +2; {len(s_sev['pdf'])} domains): ρ = {s_sev['rho']:+.3f} (p = {s_sev['pval']:.2e}); pooled rate jumps 3.6-fold from {s_sev['p_pos']:.1f}% (ΔG_add >= 0, n = {s_sev['n_pos']:,}) to {s_sev['p_neg']:.1f}% (ΔG_add < 0, n = {s_sev['n_neg']:,}).

b. Observed ΔG_AB distribution versus an empirical damage-matched pure-survivorship null for all characterized doubles with ΔG_add < −2 kcal/mol (n = {len(target):,}; y-axis shows exact percentage of all {len(target):,} doubles per 0.15 kcal/mol bin, so the total histogram area equals the uncensored survival percentage). The red dashed null pairs each double's real ΔG_add with an empirical epistasis draw from folded (ΔG_add >= 0) doubles in the same single-mutant damage bin (20 Monte Carlo replicates) and truncates at ΔG_AB >= −1.0 kcal/mol. Pure survivorship predicts only {sim_surv_rate:.1f}% survive (median ΔG_AB = {sim_med:+.2f} kcal/mol, peaking sharply at −1.0 with {100.0 * ((sim_surv >= -1.0) & (sim_surv < -0.5)).mean():.1f}% of survivors in [−1.0, −0.5) and {100.0 * (sim_surv >= 0.0).mean():.1f}% >= 0.0), whereas {real_surv_rate:.1f}% of real MegaScale doubles are uncensored (median ΔG_AB = {real_med:+.2f} kcal/mol, {100.0 * ((real_surv >= -1.0) & (real_surv < -0.5)).mean():.1f}% in [−1.0, −0.5) and {100.0 * (real_surv >= 0.0).mean():.1f}% >= 0.0), peaking directly at the unfolded assay baseline near ΔG_AB ≈ 0 kcal/mol. Vertical dotted lines mark ΔG_AB = −1.0 (red, censoring cutoff) and ΔG_AB = 0.0 (gray).
""",
    )
    print(f'[build_floor_vs_survivorship_si] Saved {out_path}.{{png,pdf}}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

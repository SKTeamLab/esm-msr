#!/usr/bin/env python3
"""Render Supplementary Figure `_fig3a_thermostability_protein_clusters.{png,pdf}`
comparing protein-cluster (`cluster_x_seed`) 95% CIs across all 13 supplementary external
thermostability benchmarks (clean models only; non-clean `GeoDDG-3D` and `ESM3ΔG` excluded)
alongside per-dataset mutation sparsity diagnostics.

Covers all 10 single-mutant sets (Ssym, S461, K2369, K3822, S783, S2648, Q3421, S8754, S669,
S571) and all 3 multi-mutant sets (curated M1261C, curated PTMULC, and uncorrected PTMUL-D
using native ThermoMPNN-D).
Strictly adheres to the clean-figure policy (no embedded titles or captions inside image files;
full metadata written to `00_supplementary_figs/annotations/_fig3a_thermostability_protein_clusters.txt`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import bootstrap_rho, ci
from msr_analysis.data import load_frame
from msr_analysis.external import EXT_ORDER, seed_frame
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.registry import EXT13_SI, LABEL, MODELS
from msr_analysis.stats import seed_sd

CLEAN8_MODELS = [m for m in EXT_ORDER if m not in ('GeoDDG-3D', 'ESM3ΔG')]
MULTI_SI_SETS = ('m1261c', 'ptmulc', 'ptmuld')


def compute_cluster_vs_mut_table(B: int = 1000) -> pd.DataFrame:
    """Compute paired mutation-level and protein-cluster 95% CIs across EXT13_SI for clean models."""
    rows: list[dict] = []
    for order_idx, ds in enumerate(EXT13_SI, start=1):
        fr = load_frame(ds, refresh=False)
        sf, keys_used = seed_frame(ds, fr, models=CLEAN8_MODELS)
        sp_u = sf.spine[sf.spine['use'].to_numpy() & np.isfinite(sf.spine['y'].to_numpy(float))]
        vc = sp_u['cluster'].astype(str).value_counts()
        n_cl = int(len(vc))
        n_var = int(len(sp_u))
        med_mut = float(vc.median()) if len(vc) else np.nan
        pct_le3 = float(100.0 * (vc <= 3).mean()) if len(vc) else np.nan

        pt_m, rp_m = bootstrap_rho(
            {ds: sf}, list(sf.preds), kind='mutation', B=B, seed=31000 + 50 * order_idx, per_protein=False,
        )
        pt_c, rp_c = bootstrap_rho(
            {ds: sf}, list(sf.preds), kind='protein', B=B, seed=41000 + 50 * order_idx, per_protein=False,
        )
        for m in CLEAN8_MODELS:
            if m not in pt_m[ds]:
                continue
            rho_pt, seed_vals, _, _ = pt_m[ds][m]
            lo_m, hi_m = ci(rp_m[ds][m])
            lo_c, hi_c = ci(rp_c[ds][m])
            spec = M.BY_NAME[m]
            k_used = keys_used.get(m, '')
            is_hollow = bool(spec.two_versions and k_used == spec.single)
            ver = 'singles' if is_hollow else ('doubles' if spec.two_versions else 'single-checkpoint')
            rows.append(dict(
                dataset=ds,
                label=LABEL.get(ds, ds),
                order=order_idx,
                model=m,
                key_used=k_used,
                version=ver,
                hollow=is_hollow,
                rho=float(rho_pt),
                seed_sd=float(seed_sd(seed_vals)),
                lo_mut=float(lo_m),
                hi_mut=float(hi_m),
                lo_cluster=float(lo_c),
                hi_cluster=float(hi_c),
                se_mut=float(np.nanstd(rp_m[ds][m], ddof=1)),
                se_cluster=float(np.nanstd(rp_c[ds][m], ddof=1)),
                n_variants=n_var,
                n_clusters=n_cl,
                median_muts_per_cluster=med_mut,
                pct_clusters_le3_muts=pct_le3,
                leak_flag=False,
            ))
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default 1000)')
    ap.add_argument('--from-cache', action='store_true', help='Reuse existing source_data CSV without recomputing')
    args = ap.parse_args(argv)

    style.setup()
    supp_dir = results_dir('supplementary_figs', create=True)
    src_dir = supp_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    src_csv = src_dir / '_fig3a_thermostability_protein_clusters_sourcedata.csv'

    if args.from_cache and src_csv.exists():
        df = pd.read_csv(src_csv)
    else:
        print(f'[s37:protein_clusters] Computing mutation vs protein-cluster CIs across {len(EXT13_SI)} sets (B={args.B})...', flush=True)
        df = compute_cluster_vs_mut_table(B=args.B)
        atomic_to_csv(df, src_csv, index=False, float_format='%.6f')

    sets = list(df.sort_values('order').drop_duplicates('dataset')['dataset'])
    models = [m for m in CLEAN8_MODELS if (df['model'] == m).any()]

    hollow: set[tuple[str, str]] = {
        (r.dataset, r.model) for r in df.itertuples() if bool(r.hollow)
    }

    table = {(r.dataset, r.model): float(r.rho) for r in df.itertuples()}
    cis_cl = {(r.dataset, r.model): (float(r.lo_cluster), float(r.hi_cluster)) for r in df.itertuples()}
    ymin = min(0.0, float(np.floor((np.nanmin(df['lo_cluster']) - 0.04) * 20) / 20))
    ymax = min(1.04, max(0.98, float(np.ceil((np.nanmax(df['hi_cluster']) + 0.04) * 20) / 20)))

    ds_meta = df.drop_duplicates('dataset').set_index('dataset').loc[sets]

    def _short_ds(d: str) -> str:
        lbl = LABEL.get(d, d)
        return f'{lbl} (ΔTm)' if d == 's571' else lbl

    xlabels_a = [
        f"{_short_ds(d)}\n({int(ds_meta.loc[d, 'n_clusters'])} cl.,\n{int(ds_meta.loc[d, 'n_variants']):,})"
        for d in sets
    ]

    fig = plt.figure(figsize=(14.6, 7.8), facecolor='white')
    gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.10], hspace=0.50, left=0.062, right=0.938, top=0.955, bottom=0.175)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    # Panel a: Pooled Spearman's rho with protein-cluster (cluster x seed) 95% CIs
    spread = 0.76
    style.dot_panel(
        ax_a, sets, models, table, cis_cl,
        highlight=['ESM-MSR'], highlight_scale=1.08, hollow=hollow,
        ylabel=r"Spearman's $\rho$ (pooled, cluster CI)",
        xlabels=xlabels_a,
        rot=0, ylim=(ymin, ymax), spread=spread, size=5.1,
    )
    ax_a.tick_params(axis='x', labelsize=8.0)
    ax_a.tick_params(axis='y', labelsize=9.0)

    # Vertical dashed separator between the 10 single-mutant sets and 3 multi-mutant sets
    n_sing = sum(1 for d in sets if d not in MULTI_SI_SETS)
    if 0 < n_sing < len(sets):
        ax_a.axvline(n_sing - 0.5, color='#888888', lw=1.0, ls='--', zorder=2)

    # Panel b: Per-dataset sparsity (% clusters with <= 3 mutations) & SE_cluster / SE_mutation inflation ratio
    xs = np.arange(len(sets), dtype=float)
    pct_le3 = [float(ds_meta.loc[d, 'pct_clusters_le3_muts']) for d in sets]
    med_muts = [float(ds_meta.loc[d, 'median_muts_per_cluster']) for d in sets]
    se_ratio = [
        float((df[df['dataset'] == d]['se_cluster'] / df[df['dataset'] == d]['se_mut']).median())
        for d in sets
    ]

    w_bar = 0.36
    ax_b.bar(xs - w_bar / 2, pct_le3, width=w_bar, color='#5B8DB8', alpha=0.88, edgecolor='#2c4c6b', lw=0.7, label='% clusters with ≤ 3 mutations')
    ax_b.set_ylabel('Sparse clusters (%)', fontsize=9.2, color='#2c4c6b')
    ax_b.set_ylim(0, 108)
    ax_b.tick_params(axis='y', labelcolor='#2c4c6b', labelsize=8.6)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([f'{_short_ds(d)}\n(med. {med_muts[i]:.0f}/cl)' for i, d in enumerate(sets)], fontsize=8.0)
    ax_b.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    ax_b.spines['top'].set_visible(False)
    if 0 < n_sing < len(sets):
        ax_b.axvline(n_sing - 0.5, color='#888888', lw=1.0, ls='--', zorder=2)

    ax_b2 = ax_b.twinx()
    ax_b2.bar(xs + w_bar / 2, se_ratio, width=w_bar, color='#D98245', alpha=0.88, edgecolor='#804015', lw=0.7, label=r'Median $\mathrm{SE}_{\mathrm{cluster}} / \mathrm{SE}_{\mathrm{mut}}$')
    ax_b2.axhline(1.0, color='#804015', ls='--', lw=0.8, alpha=0.6)
    ax_b2.set_ylabel(r'CI width ratio ($\mathrm{SE}_{\mathrm{cluster}} / \mathrm{SE}_{\mathrm{mut}}$)', fontsize=9.2, color='#804015')
    ax_b2.set_ylim(0, max(se_ratio) * 1.24)
    ax_b2.tick_params(axis='y', labelcolor='#804015', labelsize=8.6)
    ax_b2.spines['top'].set_visible(False)

    for i in range(len(sets)):
        ax_b.text(xs[i] - w_bar / 2, pct_le3[i] + 2.0, f'{pct_le3[i]:.0f}%', ha='center', va='bottom', fontsize=7.2, color='#2c4c6b', fontweight='semibold')
        ax_b2.text(xs[i] + w_bar / 2, se_ratio[i] + max(se_ratio) * 0.025, f'{se_ratio[i]:.1f}×', ha='center', va='bottom', fontsize=7.2, color='#804015', fontweight='semibold')

    h_b1, l_b1 = ax_b.get_legend_handles_labels()
    h_b2, l_b2 = ax_b2.get_legend_handles_labels()
    ax_b2.legend(h_b1 + h_b2, l_b1 + l_b2, loc='lower center', bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8.6, ncol=2, columnspacing=1.6)

    # Panel letters (a, b) — clean figure policy: no embedded suptitle or caption
    ax_a.text(-0.052, 1.03, 'a', transform=ax_a.transAxes, fontsize=13, fontweight='bold', va='bottom', ha='left')
    ax_b.text(-0.052, 1.05, 'b', transform=ax_b.transAxes, fontsize=13, fontweight='bold', va='bottom', ha='left')

    # Shared clean-model legend at bottom (no training-overlap ring needed)
    label_ov = {'Rosetta': 'Rosetta', 'ESM3-small-open': 'ESM3-small-open'}
    hs = [Line2D([0], [0], label=label_ov.get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.6)) for m in models]
    hs.extend(style.version_handles())
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.015), ncol=5, fontsize=8.4, frameon=False, columnspacing=1.2, handletextpad=0.45)

    out_stem = supp_dir / '_fig3a_thermostability_protein_clusters'
    style.save(fig, out_stem)
    plt.close(fig)

    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    sparsity_md = '\n'.join(
        f"  - {LABEL.get(d, d):7s}: {int(ds_meta.loc[d, 'n_clusters']):3d} clusters, {int(ds_meta.loc[d, 'n_variants']):5,d} variants, "
        f"median {ds_meta.loc[d, 'median_muts_per_cluster']:.1f} muts/cluster, {ds_meta.loc[d, 'pct_clusters_le3_muts']:.1f}% clusters <= 3 muts, "
        f"median SE_cluster/SE_mut = {se_ratio[i]:.2f}x"
        for i, d in enumerate(sets)
    )
    atomic_write_text(
        ann_dir / '_fig3a_thermostability_protein_clusters.txt',
        f"""Supplementary Figure: _fig3a_thermostability_protein_clusters
=============================================================
Title: Protein-cluster resampling sensitivity analysis across all 13 supplementary external thermostability benchmarks (clean models only).

Panel Descriptions:
  - Panel a: Pooled Spearman's rank correlation (rho) across all 13 supplementary external thermostability benchmarks
    (10 single-mutant sets: Ssym, S461, K2369, K3822, S783, S2648, Q3421, S8754, S669, and S571 [ΔTm in °C];
    3 multi-mutant sets separated by the vertical dashed line: curated M1261C, curated PTMULC, and uncorrected
    doubles-only PTMUL-D), with 95% confidence intervals computed via paired nonparametric protein-cluster x
    independent training-seed bootstrap (`cluster_x_seed`, B = {args.B:,}) rather than mutation-level resampling
    (`mutation_x_seed`, Main-Text Figure 3a). Only the 8 clean models with zero external training-set overlap
    (ProSST, ProteinMPNN, ESM3-small-open, ESM-MSR, Mutate Everything, ThermoMPNN/-D, SPURS/-multi, Rosetta)
    are shown; non-clean models with documented training overlap (GeoDDG-3D and ESM3ΔG; see leakage audit table)
    are excluded. Hollow markers indicate singles-trained / additive versions (including additive ThermoMPNN on
    higher-order M1261C and PTMULC); filled markers indicate multi-mutant versions (including native ThermoMPNN-D
    on doubles-only PTMUL-D). X-axis labels indicate the number of unique wild-type protein clusters (`cl.`) and
    total assayed variants per dataset.
  - Panel b: Per-dataset cluster sparsity (left axis, blue: percentage of protein clusters containing <= 3 assayed
    mutations; median mutations per cluster annotated below x-ticks) contrasted with the median bootstrap standard-error
    inflation ratio `SE_cluster / SE_mutation` across the 8 clean models (right axis, orange).

Dataset Sparsity & Uncertainty Summary:
{sparsity_md}

Methodological Note:
  Because curated literature thermostability datasets are highly sparse per protein (median 2–9 mutations per cluster,
  with 26%–67% of clusters containing <= 3 mutations in the single-mutant sets and heavily imbalanced cluster sizes in
  small sets such as Ssym with only 15 clusters), mutation-level resampling (`mutation_x_seed`) is retained as primary
  for Main-Text Figure 3a, while this figure provides the conservative cluster-level sensitivity check across the full
  13-benchmark supplementary suite.
""",
    )
    print(f'Saved {out_stem}.{{png,pdf}} and companion annotation.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

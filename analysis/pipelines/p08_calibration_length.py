#!/usr/bin/env python3
"""Pipeline p08: Sequence-length performance analysis, Ssym antisymmetry, and raw thermostability RMSE.

Consolidates:
  - 09_sequence_length.py  -> results/08_sequence_length/{length_summary.csv, sequence_length_distribution,
                              per_protein_metrics.csv, length_vs_performance, length_vs_performance_stats.csv,
                              length_correlation_summary}
                           + results/99_misc/dms3/{length_summary.csv, length_per_protein_metrics.csv}
  - Supplementary Figure 6 (`supp_figure6`), `_ssym_antisymmetry_bias`, and `_thermostability_rmse`.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.common import primary_key
from msr_analysis.data import CURATED_MULTI_BASE, Frame, load_frame
from msr_analysis.external import model_key_for_dataset
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.registry import DMS3, EXT12_SI_DDG, EXT13, EXT13_SI, LABEL, MAIN_BENCHMARK_DATASETS, MODELS, TSU_CAPPED

from . import base_parser, resolve_b

STAGE = 'calibration_length'
DESCRIPTION = 'Sequence-length performance analysis, Ssym antisymmetry, and raw thermostability RMSE'

LEN_MODELS = ['msr', 'me1', 'tmpnn', 'spursm']
LEN_SETS = [d for d in EXT13 if d not in ('ptmul', 'ptmuld', 'm1261')]
LEN_LABEL = {'msr': 'ESM-MSR WT-view', 'me1': 'Mutate Everything Stage 1', 'tmpnn': 'ThermoMPNN', 'spursm': 'SPURS-multi'}
MIN_PROT_N = 5


def _valid(fr: Frame, k: str) -> np.ndarray:
    return fr.spine['use'].to_numpy() & np.isfinite(fr.spine['y'].to_numpy()) & np.isfinite(fr.preds[k]).all(axis=0)


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(pred, dtype=float)
    t = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2))) if ok.any() else np.nan


# ----------------------------------------------------------------------------------------------
# 1. Sequence-length distributions & length vs performance (09_sequence_length.py)
# ----------------------------------------------------------------------------------------------
def _boot_len_corr(
    df: pd.DataFrame,
    col: str,
    B: int = 1000,
    seed: int = 0,
    seed_vals: np.ndarray | None = None,
) -> tuple[float, float, float, int]:
    """Joint ``[protein-cluster × multinomial seed]`` bootstrap for ``Spearman(length, metric)``."""
    if seed_vals is not None:
        arr = np.asarray(seed_vals, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        ok = np.isfinite(arr).all(axis=1) & np.isfinite(df['length'].to_numpy(dtype=float))
        d = df.loc[ok]
        V_s = arr[ok]
        ns = V_s.shape[1]
        L = d['length'].to_numpy(dtype=float)
        r0 = float(np.mean([spearmanr(L, V_s[:, s])[0] for s in range(ns)]))
    else:
        d = df.dropna(subset=[col])
        L = d['length'].to_numpy(dtype=float)
        V_s = d[col].to_numpy(dtype=float)[:, None]
        ns = 1
        r0 = float(spearmanr(L, V_s[:, 0])[0])
    cl = d['cluster'].astype(str).to_numpy()
    u, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(seed)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(u))]
    sw = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(float) / ns if ns > 1 else np.ones((B, 1), dtype=float)
    reps = np.empty(B, dtype=float)
    for bi in range(B):
        pick = rng.integers(0, len(u), len(u))
        ii = np.concatenate([rows_of[p] for p in pick])
        rs = np.array([spearmanr(L[ii], V_s[ii, s])[0] for s in range(ns)], dtype=float)
        reps[bi] = float(np.dot(sw[bi], rs))
    lo, hi = np.nanquantile(reps, [0.025, 0.975])
    return r0, float(lo), float(hi), len(d)


def run_sequence_length(B: int) -> None:
    out = results_dir('sequence_length')
    out_dms = results_dir('dms3')

    def _summarize_lengths(datasets: list[str]) -> tuple[list[dict], dict[str, pd.Series]]:
        rows_out, prot_map = [], {}
        for ds in datasets:
            fr = load_frame(ds)
            sp = fr.spine[fr.spine['use']]
            L = sp.groupby('cluster')['seq_len'].mean()
            prot_map[ds] = L
            rows_out.append(dict(
                dataset=ds, label=LABEL[ds], n_proteins=len(L), n_variants=int(len(sp)),
                median_len=float(L.median()), min_len=float(L.min()), max_len=float(L.max()),
                q25=float(L.quantile(0.25)), q75=float(L.quantile(0.75)),
                variant_weighted_median_len=float(sp['seq_len'].median()),
                n_multi=int((sp['n_mut'] > 1).sum()),
            ))
        return rows_out, prot_map

    rows_main, per_prot = _summarize_lengths(MAIN_BENCHMARK_DATASETS)
    atomic_to_csv(pd.DataFrame(rows_main), out / 'length_summary.csv', index=False, float_format='%.1f')
    rows_dms, _ = _summarize_lengths(DMS3)
    atomic_to_csv(pd.DataFrame(rows_dms), out_dms / 'length_summary.csv', index=False, float_format='%.1f')

    # Sequence-length distribution figure (main non-DMS3 benchmarks only)
    order = EXT13 + ['domainome', TSU_CAPPED[1]]
    fig_d, ax_d = plt.subplots(figsize=(10, 4.1))
    style.band_axis(ax_d, len(order))
    rng = np.random.default_rng(0)
    for i, ds in enumerate(order):
        L = per_prot[ds].to_numpy()
        col = '#2c7fb8' if ds in EXT13 else '#7f7f7f'
        ax_d.scatter(i + rng.uniform(-0.28, 0.28, len(L)), L, s=7, color=col, alpha=0.55, lw=0, zorder=3, rasterized=True)
        q = np.percentile(L, [25, 50, 75])
        ax_d.plot([i - 0.36, i + 0.36], [q[1]] * 2, color='k', lw=1.8, zorder=4)
        ax_d.plot([i, i], [q[0], q[2]], color='k', lw=0.8, zorder=4)
        ax_d.text(i, 900, f'{int(np.median(L))}\n({int(L.min())}–{int(L.max())})', ha='center', va='top', fontsize=7)
    ax_d.set_yscale('log')
    ax_d.set_ylim(15, 1000)
    ax_d.set_xticks(range(len(order)))
    ax_d.set_xticklabels([LABEL[o] for o in order], rotation=30, ha='right')
    ax_d.set_ylabel('wild-type sequence length (residues)')
    ax_d.set_title('Protein sizes in the test sets (median and range above each column; black bar = median, line = IQR)', fontsize=10)
    fig_d.text(0.01, -0.02, 'Blue: external thermostability sets; grey: small-domain benchmarks (Domainome, MegaScale test).', fontsize=8, color='#444444')
    style.save(fig_d, out / 'sequence_length_distribution')

    # Per-protein Spearman & raw RMSE vs sequence length (per-seed metrics)
    allrows = []
    per_seed_rho: list[list[float]] = []
    per_seed_rmse: list[list[float]] = []
    for fam in LEN_MODELS:
        for ds in LEN_SETS:
            fr = load_frame(ds)
            k = 'msrp0:wt' if fam == 'msr' else fam
            if k not in fr.preds:
                continue
            sp = fr.spine
            ok = _valid(fr, k)
            y = sp['y'].to_numpy()
            p_raw_all = np.atleast_2d(fr.preds[k])
            idx = np.flatnonzero(ok)
            cl = sp['cluster'].to_numpy()[idx]
            for c_nm in pd.unique(cl):
                m_idx = idx[cl == c_nm]
                if len(m_idx) < MIN_PROT_N:
                    continue
                rhos = [float(spearmanr(p[m_idx], y[m_idx])[0]) for p in p_raw_all]
                rrs = [_rmse(p[m_idx], y[m_idx]) for p in p_raw_all]
                per_seed_rho.append(rhos)
                per_seed_rmse.append(rrs)
                allrows.append(dict(
                    dataset=ds, cluster=c_nm, length=float(sp['seq_len'].to_numpy()[m_idx].mean()),
                    n=len(m_idx), rho=float(np.mean(rhos)), rmse_raw=float(np.mean(rrs)), rmse=float(np.mean(rrs)),
                    model=fam,
                ))
    D = pd.DataFrame(allrows)
    atomic_to_csv(D, out / 'per_protein_metrics.csv', index=False, float_format='%.4f')

    # 3-DMS sequence-length metrics saved separately under 99_misc/dms3/
    dms_metric_rows = []
    dms_models = [('msr', 'ESM-MSR'), ('me2', 'MutateEverything'), ('tmpnnd', 'ThermoMPNN'), ('spursm', 'SPURS')]
    for fam_tag, roster_name in dms_models:
        for ds in DMS3:
            fr = load_frame(ds)
            k = primary_key(fr, 'msrp0') if roster_name == 'ESM-MSR' else model_key_for_dataset(roster_name, fr)
            if k is None or k not in fr.preds:
                continue
            sp = fr.spine
            ok = _valid(fr, k)
            y = sp['y'].to_numpy()
            idx = np.flatnonzero(ok)
            cl = sp['cluster'].to_numpy()[idx]
            for c_nm in pd.unique(cl):
                m_idx = idx[cl == c_nm]
                if len(m_idx) < MIN_PROT_N:
                    continue
                rhos = [spearmanr(p[m_idx], y[m_idx])[0] for p in fr.preds[k]]
                dms_metric_rows.append(dict(
                    dataset=ds, cluster=c_nm, length=float(sp['seq_len'].to_numpy()[m_idx].mean()),
                    n=len(m_idx), rho=float(np.mean(rhos)), rmse_raw=np.nan, rmse=np.nan,
                    model=fam_tag,
                ))
    atomic_to_csv(pd.DataFrame(dms_metric_rows), out_dms / 'length_per_protein_metrics.csv', index=False, float_format='%.4f')

    fig_p, axes_p = plt.subplots(len(LEN_MODELS), 2, figsize=(9.2, 2.3 * len(LEN_MODELS)), sharex=True)
    stats = []
    for r_i, fam in enumerate(LEN_MODELS):
        m_fam_mask = (D['model'] == fam).to_numpy()
        d_m = D.loc[m_fam_mask]
        col = MODELS['msrp0:wt']['color'] if fam == 'msr' else MODELS[fam]['color']
        for c_i, (metric, yl, seed_src) in enumerate((
            ('rho', "per-protein Spearman's ρ", per_seed_rho),
            ('rmse', 'per-protein RMSE (kcal/mol)', per_seed_rmse),
        )):
            ax = axes_p[r_i, c_i]
            sub_mask = m_fam_mask if metric == 'rho' else (m_fam_mask & ~D['dataset'].isin(['s461', 's669', 's571']).to_numpy())
            dd = D.loc[sub_mask]
            s_mat = np.asarray([seed_src[idx_r] for idx_r in np.flatnonzero(sub_mask)], dtype=float)
            ax.scatter(dd['length'], dd[metric], s=11, color=col, alpha=0.5, lw=0, rasterized=True)
            ax.set_xscale('log')
            r0, lo, hi, n_p = _boot_len_corr(dd, metric, B=B, seed_vals=s_mat)
            stats.append(dict(model=fam, metric=metric, spearman_length=r0, lo=lo, hi=hi, n_pairs=n_p))
            clip = ''
            if metric == 'rmse':
                clip = f'; {int((dd[metric] > 8).sum())} above 8 not shown'
                ax.set_ylim(0, 8)
            ax.text(0.99, 1.01, f'ρ(length, {metric}) = {r0:+.2f} [{lo:+.2f}, {hi:+.2f}], n = {n_p}{clip}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5)
            if c_i == 0:
                ax.set_ylabel(LEN_LABEL[fam], fontsize=9)
            if r_i == 0:
                ax.set_title(yl, pad=16)
    for ax in axes_p[-1]:
        ax.set_xlabel('wild-type sequence length (residues)')
    fig_p.tight_layout()
    style.save(fig_p, out / 'length_vs_performance')
    S_len = pd.DataFrame(stats)
    atomic_to_csv(S_len, out / 'length_vs_performance_stats.csv', index=False, float_format='%.4f')

    fig_cs, axes_cs = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for c_i, metric in enumerate(('rho', 'rmse')):
        ax = axes_cs[c_i]
        s_m = S_len[S_len['metric'] == metric].reset_index(drop=True)
        for i, row in s_m.iterrows():
            col = MODELS['msrp0:wt']['color'] if row.model == 'msr' else MODELS[row.model]['color']
            ax.errorbar(row.spearman_length, i, xerr=[[row.spearman_length - row.lo], [row.hi - row.spearman_length]], fmt='o', color=col, capsize=2)
        ax.axvline(0, color='#888', lw=0.8, ls=':')
        ax.set_xlabel(f'Spearman(length, per-protein {metric})')
        ax.set_yticks(range(len(s_m)))
        ax.set_yticklabels([LEN_LABEL[m] for m in s_m['model']])
    fig_cs.tight_layout()
    style.save(fig_cs, out / 'length_correlation_summary')
    build_supp_figure6()


def build_supp_figure6() -> Path:
    """Build Supplementary Figure 6 (`00_supplementary_figs/supp_figure6.{png,pdf}`).

    Actual structure C-alpha sequence-length distributions across all 16 datasets from
    Supplementary Figure 1:
      a. Thermostability assays (10 sets: Ssym, PTMUL, M1261, S461, K2369, Q3421, S571, S783, S2648, S8754).
      b. MegaScale splits (Train, Validation, Test) and held-out benchmarks
         (ProteinGym*, Domainome*, MGnify*, Rocklin designs*).
    """
    from audits.homology_and_splits.active_builders import set_overlap_matrix as som

    out_supp = results_dir('supplementary_figs')
    out_len = results_dir('sequence_length')
    sets, seqs, _pdbs = som.members()

    thermo_order = [
        ('ssym', 'Ssym'),
        ('ptmul', 'PTMUL'),
        ('m1261', 'M1261'),
        ('s461', 'S461'),
        ('k2369', 'K2369'),
        ('q3421', 'Q3421'),
        ('s571', 'S571'),
        ('s783', 'S783'),
        ('s2648', 'S2648'),
        ('s8754', 'S8754'),
    ]
    other_order = [
        ('train', 'Train'),
        ('val', 'Validation'),
        ('test', 'Test'),
        ('ProteinGym', 'ProteinGym*'),
        ('Domainome', 'Domainome*'),
        ('MGnify', 'MGnify*'),
        ('Rocklin designs', 'Rocklin\ndesigns*'),
    ]

    lengths_by_key: dict[str, np.ndarray] = {}
    summary_rows = []
    for panel_tag, group_list in (('a_thermostability', thermo_order), ('b_splits_and_benchmarks', other_order)):
        for ds_key, disp in group_list:
            arr = np.array([len(seqs[k]) for k in sets[ds_key]], dtype=float)
            lengths_by_key[ds_key] = arr
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            summary_rows.append(dict(
                panel=panel_tag, dataset=ds_key, label=disp.replace('\n', ' '),
                n_structures=int(len(arr)), median=float(med), q25=float(q25), q75=float(q75),
                min=int(arr.min()), max=int(arr.max()),
            ))
    atomic_to_csv(pd.DataFrame(summary_rows), out_len / 'structure_length_summary.csv', index=False, float_format='%.1f')

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(15.4, 6.2), sharey=True,
        gridspec_kw=dict(width_ratios=[len(thermo_order), len(other_order)], wspace=0.06),
        facecolor='white',
    )
    rng = np.random.default_rng(7)
    y_min_all = min(float(v.min()) for v in lengths_by_key.values())
    y_max_all = max(float(v.max()) for v in lengths_by_key.values())
    ylo = 10 ** (np.log10(y_min_all) - 0.10)
    yhi = 10 ** (np.log10(y_max_all) + 0.34)

    def _plot_group(ax, items: list[tuple[str, str]], color_fn, title_txt: str) -> None:
        style.band_axis(ax, len(items))
        for i, (ds_key, _disp) in enumerate(items):
            arr = lengths_by_key[ds_key]
            col = color_fn(ds_key)
            # Subsample only huge sets (e.g. MGnify 152k) for crisp rendering; exact stats use all points
            pts = rng.choice(arr, 1800, replace=False) if len(arr) > 2500 else arr
            jit = rng.uniform(-0.28, 0.28, size=len(pts))
            ax.scatter(i + jit, pts, s=6.5 if len(pts) < 600 else 3.5, color=col,
                       alpha=0.52 if len(pts) < 600 else 0.22, lw=0, zorder=3, rasterized=True)
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            ax.plot([i, i], [q25, q75], color='#111111', lw=1.6, zorder=5)
            ax.plot([i - 0.32, i + 0.32], [med, med], color='#111111', lw=2.3, zorder=6)
            n_str = f'{len(arr):,}' if len(arr) < 10000 else f'{len(arr) / 1000:.1f}k'
            ax.text(
                i, 0.982, f'{med:.0f}\n({int(arr.min())}–{int(arr.max())})\nn={n_str}',
                transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=7.3, color='#222222', linespacing=1.18, zorder=7,
            )
        ax.set_yscale('log')
        ax.set_xlim(-0.55, len(items) - 0.45)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([disp for _, disp in items], rotation=28, ha='right', fontsize=9.0)
        ax.set_title(title_txt, fontsize=10.6, fontweight='bold', loc='left', pad=8)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    _plot_group(ax_a, thermo_order, lambda _k: '#4c86b8', 'Thermostability benchmarks')
    _plot_group(
        ax_b, other_order,
        lambda k: '#555555' if k in ('train', 'val', 'test') else '#1b8a6b',
        'MegaScale splits & held-out benchmarks',
    )
    ax_a.set_ylabel('Structure sequence length (residues, log scale)', fontsize=10.4)
    ax_b.tick_params(axis='y', labelleft=False)

    fig.subplots_adjust(left=0.060, right=0.988, top=0.900, bottom=0.145)
    fig.canvas.draw()
    pb = ax_b.get_position()
    fig.text(0.010, 0.975, 'a', ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(pb.x0 - 0.022, 0.975, 'b', ha='left', va='top', fontsize=14, fontweight='bold')

    note = (
        'Actual PDB / AlphaFold structure Cα sequence lengths across all 16 datasets from Supplementary Fig. S1 (fig:si_split_construction).\n'
        'Each column shows individual structures (MGnify* displays a 1,800-structure random subsample for legibility; summary statistics use all 152,680 scaffolds), '
        'horizontal black bar = median, vertical black line = interquartile range (IQR), and top annotations = median, (min–max), and structure count n.\n'
        'a. External thermostability benchmarks (Ssym includes both wild-type and reverse-mutation structures).\n'
        'b. Homology-Restricted MegaScale splits (grey: Train, Validation, Test) and reduced, held-out external benchmarks (teal): '
        'ProteinGym* (176/217 assays), Domainome* (436/522 domains), MGnify* (152,680/180,367 scaffolds), and Rocklin designs* (742/1,000 designs).\n'
    )
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(ann_dir / 'supp_figure6.txt', note)

    out_path = out_supp / 'supp_figure6'
    style.save(fig, out_path)
    return out_path


COMBINED_LEN_MODELS = [
    ('msrp0:comb', 'ESM-MSR', '#000000', 'Retrained'),
    ('me2', 'Mutate Everything', '#1b8a4b', 'Retrained'),
    ('tmpnnd', 'ThermoMPNN', '#1f5f8b', 'Retrained'),
    ('spursm', 'SPURS', '#d35400', 'Retrained'),
    ('pmpnn', 'ProteinMPNN', '#34495e', 'Zero-shot'),
    ('msrrel@0:comb', 'ESM3-small-open', '#7f8c8d', 'Zero-shot'),
    ('geoddg', 'GeoDDG-3D', '#117a65', 'Supervised'),
    ('rosetta', 'Rosetta', '#8c564b', 'Supervised'),
]

# Clean deployed paradigm (8 clean main models; excludes GeoDDG-3D & ESM3ΔG for external training overlap)
# Row 1: 4 MegaScale-retrained transfer models; Row 2: 3 zero-shot models + clean Rosetta
DEPLOYED_LEN_MODELS = [
    ('msrp0:wt', 'msrp0:comb', 'ESM-MSR', '#000000', 'Retrained'),
    ('me1', 'me2', 'Mutate Everything', '#1b8a4b', 'Retrained'),
    ('tmpnn', 'tmpnnd', 'ThermoMPNN', '#1f5f8b', 'Retrained'),
    ('spurs', 'spursm', 'SPURS', '#d35400', 'Retrained'),
    ('prosst', 'prosst', 'ProSST', '#8e44ad', 'Zero-shot'),
    ('pmpnn', 'pmpnn', 'ProteinMPNN', '#34495e', 'Zero-shot'),
    ('msrrel@0:wt', 'msrrel@0:comb', 'ESM3-small-open', '#7f8c8d', 'Zero-shot'),
    ('rosetta', 'rosetta', 'Rosetta', '#8c564b', 'Supervised'),
]

# Clean 8-model roster (2x4 grid) shared across sequence-length and MSA-depth Spearman figures
DEPLOYED_LEN_MODELS_9 = list(DEPLOYED_LEN_MODELS)

# Clean kcal/mol RMSE roster (7 panels: excludes non-clean GeoDDG-3D/ESM3ΔG and all uncalibrated zero-shot models)
RMSE_LEN_MODELS = [
    ('msrp0:wt', 'msrp0:comb', 'ESM-MSR', '#000000', 'Retrained'),
    ('me1', 'me2', 'Mutate Everything', '#1b8a4b', 'Retrained'),
    ('tmpnn', 'tmpnnd', 'ThermoMPNN', '#1f5f8b', 'Retrained'),
    ('spurs', 'spursm', 'SPURS', '#d35400', 'Retrained'),
    ('__esmc_msr__', '__esmc_msr__', 'ESMC-600M-MSR', '#1f78b4', 'Retrained (seq-only)'),
    ('rosetta', 'rosetta', 'Rosetta', '#8c564b', 'Supervised'),
    ('__zero__', '__zero__', 'Zero predictor (ΔΔG = 0)', '#666666', 'Null baseline'),
]


def _deployed_preds_for_frame(fr: Frame, single_key: str, multi_key: str) -> np.ndarray | None:
    """Return 2D (n_seeds, n_rows) predictions under the deployed singles-for-singles / doubles-for-doubles paradigm.

    For ThermoMPNN (`tmpnn` / `tmpnnd`), uses native `ThermoMPNN-D` (`tmpnnd`) on pure double-mutant datasets
    (`PTMUL-D`) and additive `ThermoMPNN` (`tmpnn`) on datasets containing higher-order (`n_mut > 2`) multi-mutants.
    """
    if single_key == multi_key:
        return np.atleast_2d(fr.preds[single_key]) if single_key in fr.preds else None
    n_mut = fr.spine['n_mut'].to_numpy(int)
    has_s = bool((n_mut == 1).any())
    has_m = bool((n_mut > 1).any())
    has_higher = bool((n_mut > 2).any())
    if single_key == 'tmpnn' and multi_key == 'tmpnnd' and has_higher:
        return np.atleast_2d(fr.preds['tmpnn']) if 'tmpnn' in fr.preds else None
    if has_s and not has_m:
        return np.atleast_2d(fr.preds[single_key]) if single_key in fr.preds else None
    if has_m and not has_s:
        return np.atleast_2d(fr.preds[multi_key]) if multi_key in fr.preds else None
    if single_key not in fr.preds or multi_key not in fr.preds:
        return None
    ps = np.atleast_2d(fr.preds[single_key])
    pm = np.atleast_2d(fr.preds[multi_key])
    n_s = min(ps.shape[0], pm.shape[0])
    return np.where((n_mut == 1)[None, :], ps[:n_s], pm[:n_s])


def _collect_per_protein_length_metrics(
    datasets: list[str],
    models: list[tuple[str, str, str, str, str]],
    metric: str,
) -> tuple[pd.DataFrame, list[list[float]], list[tuple[float, float]]]:
    """Compute per-protein per-seed ``rho`` or ``rmse`` across ``datasets`` and ``models``."""
    from scripts._si_esm3_loaders import ESMC_MSR_NAME, load_model_on_frame

    frames_ext = {ds: load_frame(ds) for ds in datasets}
    rows: list[dict] = []
    seed_vecs: list[list[float]] = []
    gt_sd_rows: list[tuple[float, float]] = []
    seen_gt: set[tuple[str, str]] = set()

    for s_key, m_key, label, _col, _grp in models:
        for ds in datasets:
            fr = frames_ext[ds]
            if s_key == '__esmc_msr__':
                ds_base = CURATED_MULTI_BASE[ds][0] if ds in CURATED_MULTI_BASE else ds
                esmc_d = load_model_on_frame(fr, ds_base, ESMC_MSR_NAME)
                preds = np.atleast_2d(esmc_d['dep']) if 'dep' in esmc_d else None
            elif s_key == '__zero__':
                preds = np.zeros((1, len(fr.spine)), dtype=float)
            else:
                preds = _deployed_preds_for_frame(fr, s_key, m_key)
            if preds is None:
                continue
            sp = fr.spine
            y = sp['y'].to_numpy(float)
            ok = sp['use'].to_numpy(bool) & np.isfinite(y) & np.isfinite(preds).all(axis=0)
            n_mut = sp['n_mut'].to_numpy(int)
            seq_len = sp['seq_len'].to_numpy(float)
            idx = np.flatnonzero(ok)
            cl = sp['cluster'].to_numpy()[idx]
            for c_nm in pd.unique(cl):
                m_idx = idx[cl == c_nm]
                if len(m_idx) < MIN_PROT_N:
                    continue
                if metric == 'rho':
                    vals = [float(spearmanr(p[m_idx], y[m_idx])[0]) for p in preds]
                else:
                    vals = [float(np.sqrt(np.mean((p[m_idx] - y[m_idx]) ** 2))) for p in preds]
                mean_val = float(np.nanmean(vals))
                if not np.isfinite(mean_val):
                    continue
                L = float(seq_len[m_idx].mean())
                if (ds, str(c_nm)) not in seen_gt:
                    seen_gt.add((ds, str(c_nm)))
                    gt_sd_rows.append((L, float(np.std(y[m_idx]))))
                rows.append(dict(
                    model=label, dataset=ds, cluster=str(c_nm),
                    length=L, n=len(m_idx), value=mean_val,
                    has_multi=bool((n_mut[m_idx] > 1).any()),
                ))
                seed_vecs.append(vals)

    return pd.DataFrame(rows), seed_vecs, gt_sd_rows


def build_supp_sequence_length_combined(B: int = 1000) -> tuple[Path, Path]:
    """Build the two standalone SI sequence-length figures (split from combined `_sequence_length`):
    1. `_sequence_length_distributions.{png,pdf}` (panels a–b):
       - a. Actual structure sequence lengths across all 13 supplementary thermostability benchmarks.
       - b. Actual structure C-alpha sequence lengths across MegaScale splits & held-out benchmarks (all 176 PGym).
    2. `_sequence_length_thermostability.{png,pdf}` (2x4 clean-model grid):
       - Per-protein Spearman's rho vs wild-type sequence length across all 13 supplementary external
         thermostability sets (`EXT13_SI`, clean models only).
    """
    from audits.homology_and_splits.active_builders import set_overlap_matrix as som

    out_supp = results_dir('supplementary_figs')
    out_len = results_dir('sequence_length')
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)

    # --- Data for panels a & b (all 13 SI thermostability sets + MegaScale splits & 4 held-out benchmarks) ---
    sets, seqs, _pdbs = som.members()

    thermo_order = [(ds, LABEL.get(ds, ds)) for ds in EXT13_SI]
    other_order = [
        ('train', 'Train'),
        ('val', 'Validation'),
        ('test', 'Test'),
        ('ProteinGym', 'ProteinGym*'),
        ('Domainome', 'Domainome*'),
        ('MGnify', 'MGnify*'),
        ('Rocklin designs', 'Rocklin\ndesigns*'),
    ]

    lengths_by_key: dict[str, np.ndarray] = {}
    summary_rows = []
    for ds_key, disp in thermo_order:
        fr = load_frame(ds_key)
        sp = fr.spine[fr.spine['use'].to_numpy(bool) & np.isfinite(fr.spine['y'].to_numpy(float))]
        arr = sp[['group', 'seq_len']].drop_duplicates('group')['seq_len'].to_numpy(float)
        arr = arr[np.isfinite(arr)]
        lengths_by_key[ds_key] = arr
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        summary_rows.append(dict(
            panel='a_thermostability', dataset=ds_key, label=disp.replace('\n', ' '),
            n_structures=int(len(arr)), median=float(med), q25=float(q25), q75=float(q75),
            min=int(arr.min()), max=int(arr.max()),
        ))
    for ds_key, disp in other_order:
        arr = np.array([len(seqs[k]) for k in sets[ds_key]], dtype=float)
        lengths_by_key[ds_key] = arr
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        summary_rows.append(dict(
            panel='b_splits_and_benchmarks', dataset=ds_key, label=disp.replace('\n', ' '),
            n_structures=int(len(arr)), median=float(med), q25=float(q25), q75=float(q75),
            min=int(arr.min()), max=int(arr.max()),
        ))
    atomic_to_csv(pd.DataFrame(summary_rows), out_len / 'structure_length_summary.csv', index=False, float_format='%.1f')

    # =========================================================================
    # FIGURE 1: Benchmark structure sequence-length distributions (Panels a–b)
    # =========================================================================
    fig1 = plt.figure(figsize=(16.8, 5.2), facecolor='white')
    gs_top = fig1.add_gridspec(1, 2, width_ratios=[len(thermo_order), len(other_order)], wspace=0.050)
    ax_a = fig1.add_subplot(gs_top[0, 0])
    ax_b = fig1.add_subplot(gs_top[0, 1], sharey=ax_a)

    rng = np.random.default_rng(7)
    y_min_all = min(float(v.min()) for v in lengths_by_key.values())
    y_max_all = max(float(v.max()) for v in lengths_by_key.values())
    ylo = 10 ** (np.log10(y_min_all) - 0.10)
    yhi = 10 ** (np.log10(y_max_all) + 0.42)

    def _plot_group(ax, items: list[tuple[str, str]], color_fn, title_txt: str, multi_sep: int | None = None) -> None:
        style.band_axis(ax, len(items))
        if multi_sep is not None:
            ax.axvline(multi_sep - 0.5, color='#888888', lw=0.95, ls='--', zorder=2)
        for i, (ds_key, _disp) in enumerate(items):
            arr = lengths_by_key[ds_key]
            col = color_fn(ds_key)
            pts = rng.choice(arr, 1800, replace=False) if len(arr) > 2500 else arr
            jit = rng.uniform(-0.28, 0.28, size=len(pts))
            ax.scatter(
                i + jit, pts, s=6.2 if len(pts) < 600 else 3.5, color=col,
                alpha=0.52 if len(pts) < 600 else 0.22, lw=0, zorder=3, rasterized=True,
            )
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            ax.plot([i, i], [q25, q75], color='#111111', lw=1.6, zorder=5)
            ax.plot([i - 0.32, i + 0.32], [med, med], color='#111111', lw=2.3, zorder=6)
            n_str = f'{len(arr):,}' if len(arr) < 10000 else f'{len(arr) / 1000:.1f}k'
            ax.text(
                i, 0.985, f'{med:.0f}\n({int(arr.min())}–{int(arr.max())})\nn={n_str}',
                transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=6.9, color='#222222', linespacing=1.15, zorder=7,
            )
        ax.set_yscale('log')
        ax.set_xlim(-0.55, len(items) - 0.45)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([disp for _, disp in items], rotation=28, ha='right', fontsize=8.8)
        ax.set_title(title_txt, fontsize=10.8, fontweight='bold', loc='left', pad=8)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    n_sing_th = sum(1 for k, _ in thermo_order if k not in ('m1261c', 'ptmulc', 'ptmuld'))
    _plot_group(ax_a, thermo_order, lambda _k: '#4c86b8', 'Thermostability benchmarks', multi_sep=n_sing_th)
    _plot_group(
        ax_b, other_order,
        lambda k: '#555555' if k in ('train', 'val', 'test') else '#1b8a6b',
        'MegaScale splits & held-out benchmarks',
    )
    ax_a.set_ylabel('Structure sequence length\n(residues, log scale)', fontsize=10.2)
    ax_a.tick_params(axis='y', labelsize=9.2)
    ax_b.tick_params(axis='y', labelleft=False)

    fig1.subplots_adjust(left=0.058, right=0.990, top=0.885, bottom=0.195)
    fig1.canvas.draw()
    pa = ax_a.get_position()
    pb = ax_b.get_position()
    fig1.text(0.010, pa.y1 + 0.065, 'a', ha='left', va='top', fontsize=14, fontweight='bold')
    fig1.text(pb.x0 - 0.020, pb.y1 + 0.065, 'b', ha='left', va='top', fontsize=14, fontweight='bold')

    out_dist = out_supp / '_sequence_length_distributions'
    style.save(fig1, out_dist)
    plt.close(fig1)

    n_pg = len(lengths_by_key['ProteinGym'])
    n_dom = len(lengths_by_key['Domainome'])
    n_mgn = len(lengths_by_key['MGnify'])
    n_rk = len(lengths_by_key['Rocklin designs'])
    note_dist = (
        'Supplementary Figure — Benchmark structure sequence length distributions across all 20 datasets\n'
        '==============================================================================================\n\n'
        'Actual PDB / AlphaFold structure Cα sequence lengths (horizontal bar = median, vertical line = IQR, '
        'top annotations = median, min–max, and structure count n).\n\n'
        'a. All 13 supplementary external thermostability benchmarks (10 single-mutant sets: Ssym [including both '
        'wild-type and reverse-mutation structures], S461, K2369, K3822, S783, S2648, Q3421, S8754, S669, and S571; '
        'separated by the vertical dashed line from the 3 multi-mutant sets: curated M1261C, curated PTMULC, and '
        'uncorrected doubles-only PTMUL-D).\n'
        'b. Homology-Restricted MegaScale splits (grey: Train, Validation, Test) and reduced, held-out external benchmarks (teal): '
        f'ProteinGym* ({n_pg}/217 assays), Domainome* ({n_dom}/522 domains), MGnify* ({n_mgn:,}/180,367 scaffolds; 1,800-point subsample plotted), '
        f'and Rocklin designs* ({n_rk}/1,000 designs).\n'
    )
    atomic_write_text(ann_dir / '_sequence_length_distributions.txt', note_dist)

    out_thermo = build_supp_sequence_length_thermostability_rho(B=B)
    return out_dist, out_thermo


def _collect_dedup_single_length_metrics(
    models: list[tuple[str, str, str, str, str]],
    metric: str,
) -> tuple[pd.DataFrame, list[list[float]], list[tuple[float, float]], int, int]:
    """Compute per-cluster per-seed ``rho`` or ``rmse`` on the deduplicated single-mutant subset of EXT12_DDG.

    Restricts to the exact single-mutant subset of Main Fig. 3d's 12-ΔΔG deduplicated pool (``N = 8,652``
    unique single mutants across ``429`` clusters; excluding constant-``y`` clusters such as ``2CK2``),
    eliminating duplicate protein counting and multi-mutant RMSE scaling confounds.
    """
    from msr_analysis.external import load_dedup_ext12_ddg

    dedup, preds_by_lbl = load_dedup_ext12_ddg(models, singles_only=True)
    n_unique_singles = int(len(dedup))
    n_unique_clusters = int(dedup['cluster'].nunique())

    # Precompute cluster index slices with >= MIN_PROT_N unique singles and non-constant y
    y_all = dedup['y'].to_numpy(float)
    seq_len = dedup['seq_len'].to_numpy(float)
    cl_all = dedup['cluster'].astype(str).to_numpy()
    valid_clusters: list[tuple[str, np.ndarray, float, float]] = []
    for cl_nm in pd.unique(cl_all):
        m_idx = np.flatnonzero(cl_all == cl_nm)
        if len(m_idx) < MIN_PROT_N:
            continue
        yi = y_all[m_idx]
        if not np.isfinite(yi).all() or np.ptp(yi) == 0.0:
            continue
        valid_clusters.append((str(cl_nm), m_idx, float(seq_len[m_idx].mean()), float(np.std(yi))))

    rows: list[dict] = []
    seed_vecs: list[list[float]] = []
    gt_sd_rows: list[tuple[float, float]] = [(L, sd) for _cl, _mi, L, sd in valid_clusters]

    for _sk, _mk, label, _col, _grp in models:
        preds = preds_by_lbl[label]
        for cl_nm, m_idx, L, _sd in valid_clusters:
            yi = y_all[m_idx]
            if metric == 'rho':
                vals = [float(spearmanr(p[m_idx], yi)[0]) for p in preds]
            else:
                vals = [float(np.sqrt(np.mean((p[m_idx] - yi) ** 2))) for p in preds]
            mean_val = float(np.nanmean(vals))
            if not np.isfinite(mean_val):
                continue
            rows.append(dict(
                model=label, dataset='ext12_ddg_singles_dedup', cluster=cl_nm,
                length=L, n=len(m_idx), value=mean_val,
                has_multi=False,
            ))
            seed_vecs.append(vals)

    return pd.DataFrame(rows), seed_vecs, gt_sd_rows, n_unique_singles, n_unique_clusters


def build_supp_sequence_length_thermostability_rho(B: int = 1000) -> Path:
    """Build 2x4 SI figure of per-protein Spearman's rho vs sequence length on deduplicated EXT12_DDG singles."""
    out_supp = results_dir('supplementary_figs')
    ann_dir = out_supp / 'annotations'
    src_dir = out_supp / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    D_rho, seed_vecs, _, n_singles_pool, n_cl_pool = _collect_dedup_single_length_metrics(DEPLOYED_LEN_MODELS, 'rho')

    fig = plt.figure(figsize=(14.6, 6.6), facecolor='white')
    gs = fig.add_gridspec(2, 4, hspace=0.30, wspace=0.14)
    axes = np.empty((2, 4), dtype=object)
    summary_rows: list[dict] = []
    bin_defs = [(0, 72, '<=72'), (72, 150, '73-150'), (150, 300, '151-300'), (300, 99999, '>300')]

    for idx, (_sk, _mk, label, col, grp) in enumerate(DEPLOYED_LEN_MODELS):
        r_i, c_i = divmod(idx, 4)
        ax = fig.add_subplot(
            gs[r_i, c_i],
            sharex=axes[0, 0] if idx > 0 else None,
            sharey=axes[0, 0] if idx > 0 else None,
        )
        axes[r_i, c_i] = ax
        m_mask = (D_rho['model'] == label).to_numpy()
        dm = D_rho.loc[m_mask].copy()
        s_mat = np.asarray([seed_vecs[i] for i in np.flatnonzero(m_mask)], dtype=float)

        r0, lo, hi, n_p = _boot_len_corr(dm, 'value', B=B, seed=142 + idx, seed_vals=s_mat)
        med_all = float(dm['value'].median())
        bin_stats = {}
        for blo, bhi, bname in bin_defs:
            sub_b = dm[(dm['length'] > blo) & (dm['length'] <= bhi)]
            bin_stats[f'n_{bname}'] = int(len(sub_b))
            bin_stats[f'mean_{bname}'] = float(sub_b['value'].mean()) if len(sub_b) else np.nan
            bin_stats[f'med_{bname}'] = float(sub_b['value'].median()) if len(sub_b) else np.nan

        summary_rows.append(dict(
            model=label, group=grp, n_proteins=n_p,
            n_pool_variants=n_singles_pool, n_pool_clusters=n_cl_pool,
            median_rho=med_all,
            spearman_len_rho=r0, ci95_lo=lo, ci95_hi=hi,
            **bin_stats, B=B,
        ))

        ax.axhline(0.0, color='#cccccc', lw=0.8, ls=':', zorder=1)
        ax.scatter(dm['length'], dm['value'], s=22, color=col, alpha=0.62, edgecolors='none', zorder=3, rasterized=True)
        ax.set_xscale('log')
        ax.set_ylim(-1.05, 1.08)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax.text(
            0.04, 0.05, f'ρ = {r0:+.2f}\nmed = {med_all:.2f}',
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=10.6, fontweight='bold', color='#111111', linespacing=1.18, zorder=10,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#cccccc', alpha=0.92),
        )
        ax.text(
            0.96, 0.05, grp,
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8.4, color='#555555', zorder=10,
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.75),
        )
        ax.set_title(label, fontsize=10.6, fontweight='bold', pad=5)
        if c_i == 0:
            ax.set_ylabel("per-protein Spearman's ρ", fontsize=10.0)
        else:
            ax.tick_params(axis='y', labelleft=False)
        if r_i == 1:
            ax.set_xlabel('wild-type sequence length (residues)', fontsize=9.8)
        else:
            ax.tick_params(axis='x', labelbottom=False)
        ax.tick_params(axis='both', labelsize=8.8)

    d_ref = D_rho[D_rho['model'] == DEPLOYED_LEN_MODELS[0][2]]
    fig.subplots_adjust(left=0.062, right=0.988, top=0.935, bottom=0.095)

    out_thermo = out_supp / '_sequence_length_thermostability'
    style.save(fig, out_thermo)
    plt.close(fig)

    df_sum = pd.DataFrame(summary_rows)
    atomic_to_csv(df_sum, src_dir / '_sequence_length_thermostability_summary.csv', index=False, float_format='%.4f')

    stats_lines = '\n'.join(
        f"  - {r['model']}: rho = {r['spearman_len_rho']:+.3f} (95% CI [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}]), "
        f"median per-protein rho = {r['median_rho']:.2f} "
        f"[mean/med by length: <=72 ({int(r['n_<=72'])}): {r['mean_<=72']:.3f}/{r['med_<=72']:.3f}; "
        f"73-150 ({int(r['n_73-150'])}): {r['mean_73-150']:.3f}/{r['med_73-150']:.3f}; "
        f"151-300 ({int(r['n_151-300'])}): {r['mean_151-300']:.3f}/{r['med_151-300']:.3f}; "
        f">300 ({int(r['n_>300'])}): {r['mean_>300']:.3f}/{r['med_>300']:.3f}]"
        for _, r in df_sum.iterrows()
    )
    note_thermo = (
        "Supplementary Figure — External thermostability per-protein Spearman's ρ versus sequence length (deduplicated single mutants)\n"
        '=============================================================================================================================\n\n'
        f"Per-protein Spearman's ρ versus wild-type sequence length across the deduplicated single-mutant subset of the canonical "
        f"Main Fig. 3d 12-ΔΔG external thermostability pool (N = {n_singles_pool:,} unique single mutants across {n_cl_pool} protein clusters; "
        f"mean-deduplicated per seed across ssym, s461, k2369, k3822, s783, s2648, q3421, s8754, and s669; excluding S571 ΔTm and all "
        f"multi-mutants to avoid duplicate protein counting and multi-mutant scaling confounds). Evaluates all unique protein clusters with "
        f"≥ {MIN_PROT_N} unique single mutants and non-constant ΔΔG (n = {len(d_ref)}; constant-ΔΔG cluster 2CK2 excluded) across all 8 clean "
        "main-text models under canonical single-mutant readouts (3-seed mean ρ for retrained models and ProteinMPNN; independent-masked true "
        "zero-shot for ESM3-small-open). Non-clean models with documented training-set overlap (GeoDDG-3D and ESM3ΔG) are excluded. Inset "
        "reports the Spearman correlation between wild-type sequence length and per-protein Spearman's ρ alongside median per-protein ρ.\n\n"
        f'Per-model Spearman(length, per-protein ρ) with joint [protein-cluster × seed] bootstrap 95% CIs (B = {B:,}):\n'
        f'{stats_lines}\n'
    )
    atomic_write_text(ann_dir / '_sequence_length_thermostability.txt', note_thermo)
    return out_thermo


def build_supp_sequence_length_thermostability_rmse(B: int = 1000) -> Path:
    """Build centered 7-panel (4 top + 3 bottom) RMSE counterpart on deduplicated EXT12_DDG single mutants."""
    out_supp = results_dir('supplementary_figs')
    ann_dir = out_supp / 'annotations'
    src_dir = out_supp / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    D_r, seed_vecs, gt_sd_rows, n_singles_pool, n_cl_pool = _collect_dedup_single_length_metrics(RMSE_LEN_MODELS, 'rmse')

    Y_CLIP = 6.0
    Y_TRI = 6.18
    bin_defs = [(0, 72, '<=72'), (72, 150, '73-150'), (150, 300, '151-300'), (300, 99999, '>300')]

    # 4 panels on top row (cols 0..8, 2 cols each) + 3 centered panels on bottom row (cols 1..7, 2 cols each)
    fig = plt.figure(figsize=(14.6, 6.8), facecolor='white')
    gs = fig.add_gridspec(2, 8, hspace=0.32, wspace=0.26)
    axes_list: list = []
    summary_rows: list[dict] = []

    for idx, (_sk, _mk, label, col, grp) in enumerate(RMSE_LEN_MODELS):
        if idx < 4:
            r_i, c_start = 0, idx * 2
            is_left = (idx == 0)
            is_bottom = False
        else:
            r_i, c_start = 1, (idx - 4) * 2 + 1
            is_left = (idx == 4)
            is_bottom = True
        ax = fig.add_subplot(
            gs[r_i, c_start:c_start + 2],
            sharex=axes_list[0] if idx > 0 else None,
            sharey=axes_list[0] if idx > 0 else None,
        )
        axes_list.append(ax)
        m_mask = (D_r['model'] == label).to_numpy()
        dm = D_r.loc[m_mask].copy()
        s_mat = np.asarray([seed_vecs[i] for i in np.flatnonzero(m_mask)], dtype=float)

        r0, lo, hi, n_p = _boot_len_corr(dm, 'value', B=B, seed=42 + idx, seed_vals=s_mat)
        med_all = float(dm['value'].median())
        q95_all = float(dm['value'].quantile(0.95))
        n_clip = int((dm['value'] > Y_CLIP).sum())
        bin_stats = {}
        for blo, bhi, bname in bin_defs:
            sub_b = dm[(dm['length'] > blo) & (dm['length'] <= bhi)]
            bin_stats[f'n_{bname}'] = int(len(sub_b))
            bin_stats[f'mean_{bname}'] = float(sub_b['value'].mean()) if len(sub_b) else np.nan
            bin_stats[f'med_{bname}'] = float(sub_b['value'].median()) if len(sub_b) else np.nan

        summary_rows.append(dict(
            model=label, group=grp, n_proteins=n_p,
            n_pool_variants=n_singles_pool, n_pool_clusters=n_cl_pool,
            median_rmse=med_all, q95_rmse=q95_all, n_gt_6=n_clip,
            spearman_len_rmse=r0, ci95_lo=lo, ci95_hi=hi,
            **bin_stats, B=B,
        ))

        ax.axhline(1.0, color='#cccccc', lw=0.8, ls=':', zorder=1)
        ax.axhline(Y_CLIP, color='#dddddd', lw=0.7, ls='--', zorder=1)
        in_b = dm[dm['value'] <= Y_CLIP]
        over = dm[dm['value'] > Y_CLIP]
        if len(in_b):
            ax.scatter(
                in_b['length'], in_b['value'],
                s=22, color=col, alpha=0.62, edgecolors='none', zorder=3, rasterized=True,
            )
        if len(over):
            ax.scatter(
                over['length'], np.full(len(over), Y_TRI),
                marker='^', s=30, color=col, alpha=0.84,
                edgecolors='#222222', linewidths=0.55, zorder=5, rasterized=True,
            )

        ax.set_xscale('log')
        ax.set_ylim(0.0, 6.40)
        ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax.text(
            0.04, 0.89, f'ρ = {r0:+.2f}\nmed = {med_all:.2f}',
            transform=ax.transAxes, ha='left', va='top',
            fontsize=10.6, fontweight='bold', color='#111111', linespacing=1.18, zorder=10,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#cccccc', alpha=0.92),
        )
        ax.text(
            0.96, 0.89, grp,
            transform=ax.transAxes, ha='right', va='top',
            fontsize=8.4, color='#555555', zorder=10,
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.75),
        )
        ax.set_title(label, fontsize=10.6, fontweight='bold', pad=5)
        if is_left:
            ax.set_ylabel('per-protein RMSE (kcal/mol)', fontsize=10.0)
        else:
            ax.tick_params(axis='y', labelleft=False)
        if is_bottom:
            ax.set_xlabel('wild-type sequence length (residues)', fontsize=9.8)
        else:
            ax.tick_params(axis='x', labelbottom=False)
        ax.tick_params(axis='both', labelsize=8.8)

    d_ref = D_r[D_r['model'] == RMSE_LEN_MODELS[0][2]]
    handles = [
        Line2D([0], [0], marker='o', ls='', color='#444444', ms=5.4, alpha=0.65, label=f'Unique single-mutant protein cluster (n = {len(d_ref)})'),
        Line2D([0], [0], marker='^', ls='', color='#444444', markeredgecolor='#222222', markeredgewidth=0.6, ms=5.8, alpha=0.85, label='RMSE > 6 kcal/mol (clipped; included in ρ & median)'),
    ]
    fig.subplots_adjust(left=0.062, right=0.988, top=0.875, bottom=0.095)
    fig.legend(
        handles=handles, loc='upper center',
        bbox_to_anchor=(0.525, 0.985),
        ncol=2, fontsize=9.0, frameon=True, framealpha=0.94, edgecolor='#dddddd',
    )

    out_path = out_supp / '_sequence_length_thermostability_rmse'
    style.save(fig, out_path)
    plt.close(fig)

    df_sum = pd.DataFrame(summary_rows)
    atomic_to_csv(df_sum, src_dir / '_sequence_length_thermostability_rmse_summary.csv', index=False, float_format='%.4f')

    gt_df = pd.DataFrame(gt_sd_rows, columns=['length', 'sd_y'])
    r_gt_sd = float(spearmanr(gt_df['length'], gt_df['sd_y'])[0])
    stats_lines = '\n'.join(
        f"  - {r['model']}: rho = {r['spearman_len_rmse']:+.3f} (95% CI [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}]), "
        f"median RMSE = {r['median_rmse']:.2f} kcal/mol (q95 = {r['q95_rmse']:.2f}, n>6 = {int(r['n_gt_6'])}; "
        f"med by length: <=72: {r['med_<=72']:.2f}, 73-150: {r['med_73-150']:.2f}, 151-300: {r['med_151-300']:.2f}, >300: {r['med_>300']:.2f})"
        for _, r in df_sum.iterrows()
    )
    note = (
        "Supplementary Figure — External thermostability per-protein RMSE versus sequence length (deduplicated single mutants)\n"
        "======================================================================================================================\n\n"
        f"Per-protein raw RMSE (kcal/mol) versus wild-type sequence length across the deduplicated single-mutant subset of the canonical "
        f"Main Fig. 3d 12-ΔΔG external thermostability pool (N = {n_singles_pool:,} unique single mutants across {n_cl_pool} protein clusters; "
        f"mean-deduplicated per seed across ssym, s461, k2369, k3822, s783, s2648, q3421, s8754, and s669; excluding S571 ΔTm and all "
        f"multi-mutants to eliminate duplicate protein counting and multi-mutant RMSE scaling confounds). Evaluates all unique protein clusters "
        f"with ≥ {MIN_PROT_N} unique single mutants and non-constant ΔΔG (n = {len(d_ref)}; constant-ΔΔG cluster 2CK2 excluded). "
        "Shows the 6 clean calibrated kcal/mol models (3-seed mean RMSE for retrained models; ESMC-600M-MSR uses sequence-only ESMC-600M) "
        "alongside a trivial zero predictor (ΔΔG = 0, whose RMSE equals RMS(ΔΔG) = sqrt(mean(ΔΔG^2))). "
        "Non-clean models with documented external training-set overlap (GeoDDG-3D and ESM3ΔG) and uncalibrated log-odds zero-shot models "
        "(ProSST, ProteinMPNN, ESM3-small-open) are excluded. Upward triangles mark proteins with RMSE > 6 kcal/mol (included unclipped in ρ and median). "
        f"Ground-truth ΔΔG dispersion correlates weakly with length across the same clusters (Spearman(length, SD(ΔΔG)) = {r_gt_sd:+.3f}).\n\n"
        f"Per-model Spearman(length, per-protein RMSE) with joint [protein-cluster × seed] bootstrap 95% CIs (B = {B:,}):\n"
        f"{stats_lines}\n"
    )
    atomic_write_text(ann_dir / '_sequence_length_thermostability_rmse.txt', note)
    return out_path


def build_supp_ssym_antisymmetry_bias(B: int = 10_000) -> Path:
    """Build 2-panel supplementary Ssym antisymmetry (a) and bias (b) figure across all 10 main methods.

    Uses all 342 exact direct-reverse pairs in Ssym (index_rev = index_dir + 342; 684 variants across 15 WT proteins).
    - Panel a: Antisymmetry Pearson r(y_dir, y_rev) (ideal = -1.0).
    - Panel b: Bias <delta> = mean(y_dir + y_rev) / 2 (ideal = 0.0; Pucci et al. 2018 convention).
    Shows WT-view (hatched) alongside Dual-view (solid) for ESM-MSR, and canonical single-mutant
    readout (solid) for the other 9 methods (including ESM3-small-open). No overall figure title.
    """
    from matplotlib.patches import Patch
    from scipy.stats import pearsonr
    from msr_analysis import models as M
    from msr_analysis.boot import ci as boot_ci
    from msr_analysis.common import leak_table
    from msr_analysis.paths import TASKS, atomic_write_text

    fr = load_frame('ssym')
    sp = fr.spine
    t = pd.read_csv(TASKS / 'ssym.csv.gz')
    d_df = t[t['index'] < 342].set_index('index').sort_index()
    r_df = t[t['index'] >= 342].assign(pair_idx=lambda x: x['index'] - 342).set_index('pair_idx').sort_index()
    assert len(d_df) == 342 and len(r_df) == 342
    assert bool((d_df['wt_code'] == r_df['wt_code']).all())
    assert bool(((d_df['wild_type'] == r_df['mutation']) & (d_df['mutation'] == r_df['wild_type'])).all())

    id2i = {int(rid): i for i, rid in enumerate(sp['row_id'].to_numpy())}
    i_dir = np.array([id2i[int(rid)] for rid in d_df['row_id']], dtype=int)
    i_rev = np.array([id2i[int(rid)] for rid in r_df['row_id']], dtype=int)
    y_dir = sp['y'].to_numpy(float)[i_dir]
    y_rev = sp['y'].to_numpy(float)[i_rev]
    y_all = np.concatenate([y_dir, y_rev])
    n_pairs = len(i_dir)
    n_prots = int(d_df['wt_code'].nunique())
    lk = leak_table()

    # All 10 canonical main methods evaluated for source CSV / Table S30; non-clean models omitted from figure
    specs = []
    for name in M.UNIFIED:
        m = M.BY_NAME[name]
        is_leak = bool(lk.get((m.single, 'ssym'), False))
        disp_nm = MODELS[name]['label'] if name in MODELS else name
        lbl = f'{disp_nm}*' if is_leak else disp_nm
        if name == 'ESM-MSR':
            views = [('wt', m.single), ('dual', m.multi)]
            lbl = f'{disp_nm}\n(WT / Dual-view)'
        else:
            views = [('dual', m.single)]
        specs.append(dict(name=name, cat=m.group, color=m.color, label=lbl, views=views, leak=is_leak))

    # Shared paired bootstrap draws: B x n_pairs multinomial weights + B x 3 seed weights
    rng = np.random.default_rng(20260)
    pair_w = rng.multinomial(n_pairs, np.full(n_pairs, 1.0 / n_pairs), size=B).astype(float)  # (B, 342)
    seed_w3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

    def _w_pearson(x: np.ndarray, yv: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Vectorized weighted Pearson r for 1D arrays x, yv and (B, N) weight matrix w."""
        ws = w.sum(axis=1, keepdims=True)
        mx = (w @ x)[:, None] / ws
        my = (w @ yv)[:, None] / ws
        dx = x[None, :] - mx
        dy = yv[None, :] - my
        cov = np.sum(w * dx * dy, axis=1)
        vx = np.sum(w * dx * dx, axis=1)
        vy = np.sum(w * dy * dy, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return cov / np.sqrt(vx * vy)

    def _one_sided_p(diffs: np.ndarray) -> tuple[float, int, int]:
        fin = diffs[np.isfinite(diffs)]
        nf = int(np.sum(fin <= 0.0))
        return float((nf + 1) / (len(fin) + 1)), nf, int(len(fin))

    sum_rows = []
    pair_rows = []
    r_reps_map: dict[tuple[str, str], np.ndarray] = {}
    b_reps_map: dict[tuple[str, str], np.ndarray] = {}
    pt_map: dict[tuple[str, str], dict] = {}

    for spc in specs:
        name = spc['name']
        for vtag, key in spc['views']:
            arr = fr.preds[key]
            ns = arr.shape[0]
            seed_r_draws = np.empty((B, ns), dtype=float)
            seed_b_draws = np.empty((B, ns), dtype=float)
            s_r, s_rho_dr, s_bias, s_std_b = [], [], [], []
            s_rho_d, s_rho_r, s_rho_all, s_pr_all, s_rmse_all = [], [], [], [], []

            for s in range(ns):
                pd_ = arr[s, i_dir].astype(float)
                pr_ = arr[s, i_rev].astype(float)
                ok = np.isfinite(pd_) & np.isfinite(pr_)
                w_eff = pair_w[:, ok] if not ok.all() else pair_w
                seed_r_draws[:, s] = _w_pearson(pd_[ok], pr_[ok], w_eff)
                delta = 0.5 * (pd_[ok] + pr_[ok])
                seed_b_draws[:, s] = (w_eff @ delta) / w_eff.sum(axis=1)

                s_r.append(float(pearsonr(pd_[ok], pr_[ok])[0]))
                s_rho_dr.append(float(spearmanr(pd_[ok], pr_[ok])[0]))
                s_bias.append(float(np.mean(delta)))
                p_all = np.concatenate([pd_[ok], pr_[ok]])
                y_ok = np.concatenate([y_dir[ok], y_rev[ok]])
                s_std_b.append(float(np.mean(delta) / max(np.std(p_all), 1e-12)))
                s_rho_d.append(float(spearmanr(pd_[ok], y_dir[ok])[0]))
                s_rho_r.append(float(spearmanr(pr_[ok], y_rev[ok])[0]))
                s_rho_all.append(float(spearmanr(p_all, y_ok)[0]))
                s_pr_all.append(float(pearsonr(p_all, y_ok)[0]))
                s_rmse_all.append(float(np.sqrt(np.mean((p_all - y_ok) ** 2))))

            r_reps = np.sum(seed_r_draws * seed_w3, axis=1) if ns == 3 else seed_r_draws.mean(axis=1)
            b_reps = np.sum(seed_b_draws * seed_w3, axis=1) if ns == 3 else seed_b_draws.mean(axis=1)
            r_pt = float(np.mean(s_r))
            b_pt = float(np.mean(s_bias))
            r_lo, r_hi = boot_ci(r_reps)
            b_lo, b_hi = boot_ci(b_reps)

            r_reps_map[(name, vtag)] = r_reps
            b_reps_map[(name, vtag)] = b_reps
            pt_map[(name, vtag)] = dict(
                r=r_pt, bias=b_pt, pearson_r=float(np.mean(s_pr_all)), rmse=float(np.mean(s_rmse_all)),
                leak=spc['leak'],
            )
            sum_rows.append(dict(
                model=name, view=vtag, key=key, group=spc['cat'], leak_flag=spc['leak'],
                r_dir_rev=r_pt, r_lo=r_lo, r_hi=r_hi,
                rho_dir_rev=float(np.mean(s_rho_dr)),
                bias_delta=b_pt, bias_lo=b_lo, bias_hi=b_hi,
                abs_bias=abs(b_pt),
                std_bias=float(np.mean(s_std_b)),
                spearman_dir=float(np.mean(s_rho_d)),
                spearman_rev=float(np.mean(s_rho_r)),
                spearman_all=float(np.mean(s_rho_all)),
                pearson_r=float(np.mean(s_pr_all)),
                rmse=float(np.mean(s_rmse_all)),
                n_pairs=n_pairs, n_variants=2 * n_pairs, n_proteins=n_prots, n_seeds=ns,
            ))

            # Per-pair seed-mean predictions for full reproducibility
            pd_mean = arr[:, i_dir].mean(axis=0)
            pr_mean = arr[:, i_rev].mean(axis=0)
            for pidx in range(n_pairs):
                pair_rows.append(dict(
                    pair_idx=pidx, wt_code=str(d_df['wt_code'].iloc[pidx]),
                    id_dir=str(d_df['id'].iloc[pidx]), id_rev=str(r_df['id'].iloc[pidx]),
                    y_dir=float(y_dir[pidx]), y_rev=float(y_rev[pidx]),
                    model=name, view=vtag, key=key,
                    pred_dir=float(pd_mean[pidx]), pred_rev=float(pr_mean[pidx]),
                    delta_half=0.5 * float(pd_mean[pidx] + pr_mean[pidx]),
                ))

    df_sum = pd.DataFrame(sum_rows)

    # Render 2-panel stacked figure across the 8 clean models (excluding non-clean GeoDDG-3D & ESM3ΔG)
    plot_specs = [s for s in specs if s['name'] not in ('GeoDDG-3D', 'ESM3ΔG')]
    xs, spans = style.layout_grouped_columns(plot_specs, gap=0.7)
    w_fig = max(11.4, (12.5 / 11.85) * (xs[-1] - xs[0] + 1.45))
    fig = plt.figure(figsize=(w_fig, 10.2), facecolor='white')
    gs = fig.add_gridspec(2, 1, left=0.075, right=0.985, top=0.945, bottom=0.125, hspace=0.46)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    def _style_grouped_ax(ax, ylabel: str, ylim: tuple[float, float], show_legend: bool = False):
        ax.set_xticks(xs)
        ax.set_xticklabels([s['label'] for s in plot_specs], fontsize=8.8, rotation=30, ha='right', rotation_mode='anchor')
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.75)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax.axhline(0.0, color='black', lw=0.85, zorder=2.5)
        for i_s, (cat, (x0, x1)) in enumerate(spans.items()):
            if i_s % 2:
                ax.axvspan(x0 - 0.5 - (0.35 if i_s else 0), x1 + 0.5 + 0.35, color='#000000', alpha=0.045, lw=0, zorder=0)
            if cat in M.GROUP_TITLE:
                tr = ax.get_xaxis_transform()
                ax.plot([x0 - 0.45, x1 + 0.45], [1.012, 1.012], transform=tr, clip_on=False, color='#444444', lw=1.1)
                ax.text((x0 + x1) / 2, 1.02, M.GROUP_TITLE[cat], transform=tr, ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#333333')
        if show_legend:
            handles = [
                Patch(fc='#999999', ec='#999999', alpha=0.55, hatch='////', label='WT-view (single pass)'),
                Patch(fc='#999999', ec='black', label='Dual-view / standard readout'),
                Line2D([0], [0], color='#555555', ls='--', lw=1.2, label='ideal antisymmetry (r = −1.0)'),
            ]
            ax.legend(handles=handles, ncol=3, loc='lower left', fontsize=8.2, framealpha=0.92, borderpad=0.35, columnspacing=1.1)

    # Panel a: Antisymmetry r_dir_rev (bars hang downward from 0 toward -1.0)
    ylim_a = (-1.20, 0.08)
    _style_grouped_ax(ax_a, 'Antisymmetry, Pearson r(ΔΔG_dir, ΔΔG_rev)', ylim_a, show_legend=True)
    ax_a.axhline(-1.0, color='#555555', ls='--', lw=1.15, zorder=2.2)

    for s, x in zip(plot_specs, xs):
        sub_df = df_sum[df_sum['model'] == s['name']]
        two = len(sub_df) == 2
        bar_w = 0.32 if two else 0.50
        offs = (-0.17, 0.17) if two else (0.0,)
        for j, (_, row) in enumerate(sub_df.iterrows()):
            xx = x + offs[j]
            hatched = two and (row['view'] == 'wt')
            v, lo, hi = float(row['r_dir_rev']), float(row['r_lo']), float(row['r_hi'])
            ax_a.bar(
                xx, v, bar_w, color=s['color'],
                alpha=0.55 if hatched else 0.95,
                edgecolor=s['color'] if hatched else 'black',
                hatch='////' if hatched else None, lw=0.8, zorder=3,
            )
            ax_a.errorbar(
                xx, v, yerr=[[max(v - lo, 0.0)], [max(hi - v, 0.0)]],
                fmt='none', ecolor=style.RING, elinewidth=1.3, capsize=2.5, zorder=5,
            )
            ax_a.text(
                xx, min(lo, v) - 0.018, f'{v:.2f}',
                ha='center', va='top', fontsize=8.0, rotation=90, zorder=8,
                bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.5),
            )

    # Panel b: Bias <delta> = mean(y_dir + y_rev) / 2 (ideal = 0.0)
    ylim_b = (-0.98, 0.09)
    _style_grouped_ax(ax_b, 'Bias ⟨δ⟩ = mean(ΔΔG_dir + ΔΔG_rev) / 2 (kcal/mol)', ylim_b, show_legend=False)
    handles_b = [
        Patch(fc='#999999', ec='#999999', alpha=0.55, hatch='////', label='WT-view (single pass)'),
        Patch(fc='#999999', ec='black', label='Dual-view / standard readout'),
    ]
    ax_b.legend(handles=handles_b, ncol=2, loc='lower right', fontsize=8.2, framealpha=0.92, borderpad=0.35, columnspacing=1.1)

    trunc_y = -0.84
    for s, x in zip(plot_specs, xs):
        sub_df = df_sum[df_sum['model'] == s['name']]
        two = len(sub_df) == 2
        bar_w = 0.32 if two else 0.50
        offs = (-0.17, 0.17) if two else (0.0,)
        for j, (_, row) in enumerate(sub_df.iterrows()):
            xx = x + offs[j]
            hatched = two and (row['view'] == 'wt')
            v, lo, hi = float(row['bias_delta']), float(row['bias_lo']), float(row['bias_hi'])
            if v < trunc_y:
                # Off-scale uncalibrated log-odds bar (ProSST = -3.12): truncate cleanly with // break mark
                ax_b.bar(xx, trunc_y, bar_w, color=s['color'], alpha=0.95, edgecolor='black', lw=0.8, zorder=3)
                # Draw white diagonal break slashes across the bar near bottom
                by = trunc_y * 0.80
                for dy_s in (-0.016, 0.016):
                    ax_b.plot([xx - bar_w * 0.54, xx + bar_w * 0.54], [by + dy_s - 0.018, by + dy_s + 0.018], color='white', lw=3.2, zorder=6)
                    ax_b.plot([xx - bar_w * 0.54, xx + bar_w * 0.54], [by + dy_s - 0.018, by + dy_s + 0.018], color='#333333', lw=0.9, zorder=7)
                ax_b.text(
                    xx, trunc_y - 0.016, f'{v:.2f}\n(log-odds)',
                    ha='center', va='top', fontsize=7.6, color='#222222', zorder=8,
                    bbox=dict(fc='white', ec='none', alpha=0.80, pad=0.4),
                )
            else:
                ax_b.bar(
                    xx, v, bar_w, color=s['color'],
                    alpha=0.55 if hatched else 0.95,
                    edgecolor=s['color'] if hatched else 'black',
                    hatch='////' if hatched else None, lw=0.8, zorder=3,
                )
                ax_b.errorbar(
                    xx, v, yerr=[[max(v - lo, 0.0)], [max(hi - v, 0.0)]],
                    fmt='none', ecolor=style.RING, elinewidth=1.3, capsize=2.5, zorder=5,
                )
                lbl_val = f'{v:+.2f}' if abs(v) >= 0.005 else '0.00'
                ax_b.text(
                    xx, min(lo, v) - 0.018, lbl_val,
                    ha='center', va='top', fontsize=8.0, rotation=90, zorder=8,
                    bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.5),
                )

    fig.canvas.draw()
    pa, pb = ax_a.get_position(), ax_b.get_position()
    fig.text(0.012, pa.y1 + 0.030, 'a', ha='left', va='top', fontsize=16, fontweight='bold')
    fig.text(0.012, pb.y1 + 0.030, 'b', ha='left', va='top', fontsize=16, fontweight='bold')

    supp_dir = results_dir('supplementary_figs')
    out_path = supp_dir / '_ssym_antisymmetry_bias'
    style.save(fig, out_path)

    # Export source data + paired one-sided bootstrap p-value table & annotation
    src_dir = supp_dir / 'source_data'
    pval_dir = supp_dir / 'pvalues'
    src_dir.mkdir(parents=True, exist_ok=True)
    pval_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(df_sum, src_dir / '_ssym_antisymmetry_bias_summary_sourcedata.csv', index=False, float_format='%.4f')
    atomic_to_csv(pd.DataFrame(pair_rows), src_dir / '_ssym_antisymmetry_bias_per_pair_sourcedata.csv', index=False, float_format='%.5f')

    # Paired one-sided bootstrap p-values comparing ESM-MSR Dual-view against every other method
    msr_key = ('ESM-MSR', 'dual')
    msr_info = pt_map[msr_key]
    comp_keys = [(s['name'], 'dual') for s in specs if s['name'] != 'ESM-MSR'] + [('ESM-MSR', 'wt')]
    p_rows = []
    for metric_name, is_bias in (('antisymmetry_r_dir_rev', False), ('abs_bias_delta', True)):
        # Clean family = all external models without Ssym direct training overlap (excludes GeoDDG-3D and internal ESM-MSR WT-view)
        clean_comps = [(n, vt) for (n, vt) in comp_keys if n != 'ESM-MSR' and not pt_map[(n, vt)]['leak']]
        m_clean = len(clean_comps)
        clean_ps, clean_deltas = {}, []
        for cname, vtag in comp_keys:
            is_internal = (cname == 'ESM-MSR')
            is_leak = bool(pt_map[(cname, vtag)]['leak'])
            is_clean = (not is_internal) and (not is_leak)
            disp_c = f'{cname} (WT-view)' if is_internal else cname
            if not is_bias:
                # Better antisymmetry = more negative r_dir_rev -> (-r_msr) > (-r_comp) => r_comp - r_msr > 0
                d_arr = r_reps_map[(cname, vtag)] - r_reps_map[msr_key]
                v_msr = msr_info['r']
                v_cmp = pt_map[(cname, vtag)]['r']
                delta_pt = v_cmp - v_msr
                direction = 'ESM-MSR more negative r_dir_rev'
            else:
                # Smaller |bias| -> |b_comp| - |b_msr| > 0
                d_arr = np.abs(b_reps_map[(cname, vtag)]) - np.abs(b_reps_map[msr_key])
                v_msr = abs(msr_info['bias'])
                v_cmp = abs(pt_map[(cname, vtag)]['bias'])
                delta_pt = v_cmp - v_msr
                direction = 'ESM-MSR smaller |bias|'
            p_one, nf, b_eff = _one_sided_p(d_arr)
            lo_d, hi_d = boot_ci(d_arr)
            if is_clean:
                clean_ps[disp_c] = p_one
                clean_deltas.append(d_arr)
            p_rows.append(dict(
                benchmark='Ssym_342_pairs',
                subset_or_metric=metric_name,
                resampling_unit='mutation_pair_x_seed',
                test_type='pairwise',
                msr_model='ESM-MSR (Dual-view)',
                comparator=disp_c,
                excluded_training_overlap=is_leak,
                internal_control_or_variant=is_internal,
                direction=direction,
                value_msr=v_msr,
                value_comparator=v_cmp,
                pearson_r_msr=msr_info['pearson_r'],
                pearson_r_comparator=pt_map[(cname, vtag)]['pearson_r'],
                rmse_msr=msr_info['rmse'],
                rmse_comparator=pt_map[(cname, vtag)]['rmse'],
                delta_favoring_msr=delta_pt,
                ci95_lo=lo_d, ci95_hi=hi_d,
                n_units=n_pairs, n_variants=2 * n_pairs, B=b_eff, n_boot_fail=nf,
                p_one_sided_uncorrected=p_one,
                bonferroni_m=m_clean if is_clean else np.nan,
                p_one_sided_bonferroni=min(1.0, m_clean * p_one) if is_clean else np.nan,
            ))
        # Summary rows over clean comparators
        if clean_comps:
            if not is_bias:
                best_k = min(clean_comps, key=lambda k: pt_map[k]['r'])
                d_nb = r_reps_map[best_k] - r_reps_map[msr_key]
                v_msr, v_cmp = msr_info['r'], pt_map[best_k]['r']
                delta_nb = v_cmp - v_msr
                direction = 'ESM-MSR more negative r_dir_rev'
            else:
                best_k = min(clean_comps, key=lambda k: abs(pt_map[k]['bias']))
                d_nb = np.abs(b_reps_map[best_k]) - np.abs(b_reps_map[msr_key])
                v_msr, v_cmp = abs(msr_info['bias']), abs(pt_map[best_k]['bias'])
                delta_nb = v_cmp - v_msr
                direction = 'ESM-MSR smaller |bias|'
            p_nb, nf_nb, b_nb = _one_sided_p(d_nb)
            lo_nb, hi_nb = boot_ci(d_nb)
            p_rows.append(dict(
                benchmark='Ssym_342_pairs', subset_or_metric=metric_name, resampling_unit='mutation_pair_x_seed',
                test_type='next_best_clean', msr_model='ESM-MSR (Dual-view)', comparator=best_k[0],
                excluded_training_overlap=False, internal_control_or_variant=False, direction=direction,
                value_msr=v_msr, value_comparator=v_cmp,
                pearson_r_msr=msr_info['pearson_r'], pearson_r_comparator=pt_map[best_k]['pearson_r'],
                rmse_msr=msr_info['rmse'], rmse_comparator=pt_map[best_k]['rmse'],
                delta_favoring_msr=delta_nb, ci95_lo=lo_nb, ci95_hi=hi_nb,
                n_units=n_pairs, n_variants=2 * n_pairs, B=b_nb, n_boot_fail=nf_nb,
                p_one_sided_uncorrected=p_nb, bonferroni_m=m_clean,
                p_one_sided_bonferroni=min(1.0, m_clean * p_nb),
            ))
            worst_name = max(clean_ps, key=lambda k: clean_ps[k])
            worst_k = next(k for k in clean_comps if k[0] == worst_name)
            d_w = (r_reps_map[worst_k] - r_reps_map[msr_key]) if not is_bias else (np.abs(b_reps_map[worst_k]) - np.abs(b_reps_map[msr_key]))
            p_iut, nf_w, b_w = _one_sided_p(d_w)
            lo_w, hi_w = boot_ci(d_w)
            p_rows.append(dict(
                benchmark='Ssym_342_pairs', subset_or_metric=metric_name, resampling_unit='mutation_pair_x_seed',
                test_type='all_clean_IUT', msr_model='ESM-MSR (Dual-view)', comparator=f'ALL_CLEAN_IUT (limiting: {worst_name})',
                excluded_training_overlap=False, internal_control_or_variant=False, direction=direction,
                value_msr=v_msr, value_comparator=pt_map[worst_k]['r'] if not is_bias else abs(pt_map[worst_k]['bias']),
                pearson_r_msr=msr_info['pearson_r'], pearson_r_comparator=pt_map[worst_k]['pearson_r'],
                rmse_msr=msr_info['rmse'], rmse_comparator=pt_map[worst_k]['rmse'],
                delta_favoring_msr=(pt_map[worst_k]['r'] - v_msr) if not is_bias else (abs(pt_map[worst_k]['bias']) - v_msr),
                ci95_lo=lo_w, ci95_hi=hi_w,
                n_units=n_pairs, n_variants=2 * n_pairs, B=b_w, n_boot_fail=nf_w,
                p_one_sided_uncorrected=p_iut, bonferroni_m=1, p_one_sided_bonferroni=p_iut,
            ))

    atomic_to_csv(pd.DataFrame(p_rows), pval_dir / '_ssym_antisymmetry_bias_pvalues.csv', index=False, float_format='%.6g')
    atomic_write_text(
        pval_dir / '_ssym_antisymmetry_bias_pvalues_annotation.txt',
        f"""Statistical Annotation: _ssym_antisymmetry_bias_pvalues.csv
===========================================================
Figure / Panel: Supplementary Figure (_ssym_antisymmetry_bias) on Ssym (342 exact direct-reverse mutation pairs; 684 variants across 15 WT protein structures).
  - Panel a: Antisymmetry Pearson r(ddG_dir, ddG_rev) (ideal = -1.0; more negative is better).
  - Panel b: Bias <delta> = mean(ddG_dir + ddG_rev) / 2 (Pucci et al., 2018; ideal = 0.0; smaller |<delta>| is better). Note: ProSST (-3.12) and ProteinMPNN (-0.66) output uncalibrated log-odds rather than kcal/mol; scale-free standardized bias (<delta> / SD) is also provided in the summary source data table.

Statistical Test & Resampling Procedure:
  Paired nonparametric mutation-pair x seed bootstrap (B = {B:,}, deterministic seed).
  In each replicate, the 342 direct-reverse pairs are resampled with replacement via one shared Multinomial(342, 1/342) weight vector across all models, and 3-seed retrained models are resampled jointly over training seeds.
  One-sided Phipson & Smyth (2010) p-value: p = (1 + #{{b : delta^(b) <= 0}}) / (B + 1).
  GeoDDG-3D (trained on S2648 with 50% direct mutation overlap with Ssym, and antisymmetric by construction) is flagged `excluded_training_overlap=True` and excluded from the m = 8 clean comparator family. ESM3ΔG predicts absolute dG(mut) - dG(wt) (structurally antisymmetric up to crystal structure differences) and is retained in the clean family (no direct mutation leak).
""",
    )
    return out_path


def build_supp_thermostability_rmse(B: int = 1000) -> Path:
    """Build single-panel supplementary raw RMSE figure across MegaScale test and all 12 ΔΔG supplementary
    external thermostability benchmarks (`Ssym`, `S461`, `K2369`, `K3822`, `S783`, `S2648`, `Q3421`, `S8754`,
    `S669`, curated `M1261C`, curated `PTMULC`, and uncorrected `PTMUL-D`; excluding `S571` ΔTm) for the 5 clean
    kcal/mol-calibrated main models (`ESM-MSR`, `Mutate Everything`, `ThermoMPNN`/`ThermoMPNN-D`, `SPURS`/`SPURS-multi`,
    `Rosetta`). Excludes non-clean models (`GeoDDG-3D`, `ESM3ΔG`) and uncalibrated zero-shot models (`ProSST`,
    `ProteinMPNN`, `ESM3-small-open`).
    """
    from scipy.stats import pearsonr
    from msr_analysis import models as M
    from msr_analysis.boot import ci as boot_ci
    from msr_analysis.common import leak_table
    from msr_analysis.paths import atomic_write_text
    from msr_analysis.registry import LABEL, MODELS
    from .p05_summary_main import _overlap_short_labels

    datasets = ['tsuboyama_capped_test'] + list(EXT12_SI_DDG)
    ds_labels_a = {'tsuboyama_capped_test': 'MegaScale\ntest', **{d: LABEL[d] for d in EXT12_SI_DDG}}

    all_models = list(M.UNIFIED)  # 10 canonical main methods (kept in recalibrated CSV for audit)
    # Clean kcal/mol-calibrated models only (excludes non-clean GeoDDG-3D & ESM3ΔG and all uncalibrated zero-shot models)
    raw_models = ['ESM-MSR', 'MutateEverything', 'ThermoMPNN', 'SPURS', 'Rosetta']
    lk = leak_table()
    ov_labels = _overlap_short_labels()

    def _key_spec(m_name: str, ds: str, fr):
        m = M.BY_NAME[m_name]
        if ds == 'tsuboyama_capped_test':
            if m.single != m.multi and m.single in fr.preds and m.multi in fr.preds:
                return ('composite', m.single, m.multi, 'doubles')
            return ('single', m.single, None, '') if m.single in fr.preds else None
        k = model_key_for_dataset(m_name, fr)
        if k is None:
            return None
        ver = ('singles' if (m.two_versions and k == m.single) else ('doubles' if m.two_versions else ''))
        return ('single', k, None, ver)

    def _get_preds(fr, spec):
        if spec[0] == 'composite':
            n1 = (fr.spine['n_mut'] == 1).to_numpy()
            return np.where(n1[None, :], fr.preds[spec[1]], fr.preds[spec[2]])
        return fr.preds[spec[1]]

    # Fit linear recalibration on S461 (per seed)
    fr_donor = load_frame('s461')
    ok_d = fr_donor.spine['use'].to_numpy()
    yd = fr_donor.spine['y'].to_numpy(float)[ok_d]
    cal_map: dict[str, list[tuple[float, float]]] = {}
    for m_name in all_models:
        sp_d = _key_spec(m_name, 's461', fr_donor)
        arr_d = _get_preds(fr_donor, sp_d)
        ab_list = []
        for p in arr_d:
            x = p[ok_d]
            m_ok = np.isfinite(x) & np.isfinite(yd)
            a, b = np.polyfit(x[m_ok], yd[m_ok], 1)
            ab_list.append((float(a), float(b)))
        cal_map[m_name] = ab_list

    def _one_sided_p(diffs: np.ndarray) -> tuple[float, int, int]:
        fin = diffs[np.isfinite(diffs)]
        nf = int(np.sum(fin <= 0.0))
        return float((nf + 1) / (len(fin) + 1)), nf, int(len(fin))

    rows = []
    p_rows = []
    rng_base = 20270

    for d_i, ds in enumerate(datasets):
        fr = load_frame(ds)
        sp = fr.spine
        use = sp['use'].to_numpy()
        y = sp['y'].to_numpy(float)
        is_mega = (ds == 'tsuboyama_capped_test')
        unit_col = 'group' if is_mega else None
        n_prots = int(sp.loc[use, 'cluster'].astype(str).nunique()) if 'cluster' in sp else int(sp.loc[use, 'group'].astype(str).nunique())

        # Shared bootstrap weights for this dataset
        rng = np.random.default_rng(rng_base + d_i)
        idx_use = np.flatnonzero(use & np.isfinite(y))
        y_u = y[idx_use]
        n_var = len(idx_use)
        seed_w3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

        if is_mega:
            grp_u = sp['group'].astype(str).to_numpy()[idx_use]
            u_doms, inv_dom = np.unique(grp_u, return_inverse=True)
            n_units = len(u_doms)
            dom_w = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=B).astype(float)  # (B, 33)
            resamp_unit = 'domain_cluster_x_seed'
        else:
            n_units = n_var
            # Vectorized chunked multinomial or index bootstrap for MSE: draw (B, n_var) counts via multinomial if n_var <= 10000
            mut_w = rng.multinomial(n_var, np.full(n_var, 1.0 / n_var), size=B).astype(float)  # (B, n_var)
            resamp_unit = 'mutation_x_seed'

        def _boot_rmse_from_sq(sq_err: np.ndarray) -> np.ndarray:
            """sq_err: shape (ns, n_var) with NaN allowed -> (B,) bootstrap RMSE draws."""
            ns_ = sq_err.shape[0]
            draws_s = np.empty((B, ns_), dtype=float)
            for s_ in range(ns_):
                e2 = sq_err[s_]
                fin = np.isfinite(e2)
                e2_z = np.where(fin, e2, 0.0)
                if is_mega:
                    # Per-domain sums of e2 and count
                    dom_sum = np.bincount(inv_dom, weights=e2_z, minlength=n_units)
                    dom_cnt = np.bincount(inv_dom, weights=fin.astype(float), minlength=n_units)
                    num = dom_w @ dom_sum
                    den = dom_w @ dom_cnt
                else:
                    num = mut_w @ e2_z
                    den = mut_w @ fin.astype(float)
                with np.errstate(divide='ignore', invalid='ignore'):
                    draws_s[:, s_] = np.sqrt(num / den)
            return np.sum(draws_s * seed_w3, axis=1) if ns_ == 3 else draws_s.mean(axis=1)

        reps_mode: dict[tuple[str, str], np.ndarray] = {}
        pt_mode: dict[tuple[str, str], dict] = {}

        for m_name in all_models:
            spec = _key_spec(m_name, ds, fr)
            if spec is None:
                continue
            arr = _get_preds(fr, spec)[:, idx_use]
            ns = arr.shape[0]
            k_lbl = f'{spec[1]}|{spec[2]}' if spec[0] == 'composite' else spec[1]
            ver = spec[3]
            raw_key_lk = spec[1] if spec[0] != 'composite' else spec[2]
            is_leak = bool(lk.get((raw_key_lk, ds), False) or lk.get((M.BY_NAME[m_name].single, ds), False))
            ov_lbl = ov_labels.get((ds, m_name), '')

            # Compute raw and S461-recalibrated squared errors
            sq_raw = (arr - y_u[None, :]) ** 2
            arr_cal = np.empty_like(arr)
            slopes, intercepts = [], []
            for s_i in range(ns):
                a, b = cal_map[m_name][min(s_i, len(cal_map[m_name]) - 1)]
                arr_cal[s_i] = a * arr[s_i] + b
                slopes.append(a)
                intercepts.append(b)
            sq_cal = (arr_cal - y_u[None, :]) ** 2

            # Spearman & Pearson (scale invariant)
            s_rhos = [float(spearmanr(arr[s_i][np.isfinite(arr[s_i])], y_u[np.isfinite(arr[s_i])])[0]) for s_i in range(ns)]
            s_rs = [float(pearsonr(arr[s_i][np.isfinite(arr[s_i])], y_u[np.isfinite(arr[s_i])])[0]) for s_i in range(ns)]
            mean_rho, mean_r = float(np.mean(s_rhos)), float(np.mean(s_rs))
            n_ok = int(np.isfinite(arr).all(axis=0).sum())

            for mode, sq_m in (('raw', sq_raw), ('recalibrated', sq_cal)):
                pt = float(np.mean([np.sqrt(np.nanmean(sq_m[s_i])) for s_i in range(ns)]))
                rp = _boot_rmse_from_sq(sq_m)
                lo, hi = boot_ci(rp)
                reps_mode[(mode, m_name)] = rp
                pt_mode[(mode, m_name)] = dict(
                    rmse=pt, pearson_r=mean_r, spearman_rho=mean_rho, leak=is_leak,
                )
                rows.append(dict(
                    mode=mode, dataset=ds, model=m_name, key=k_lbl, version=ver,
                    rmse=pt, lo=lo, hi=hi,
                    spearman_rho=mean_rho, pearson_r=mean_r,
                    cal_slope=float(np.mean(slopes)) if mode == 'recalibrated' else 1.0,
                    cal_intercept=float(np.mean(intercepts)) if mode == 'recalibrated' else 0.0,
                    n_variants=n_ok, n_proteins=n_prots, n_units=n_units, n_seeds=ns,
                    resampling_unit=resamp_unit, leak_flag=is_leak, overlap_label=ov_lbl,
                ))

        # Paired one-sided bootstrap p-values: H1 = RMSE_ESM-MSR < RMSE_comparator (i.e. RMSE_comp - RMSE_MSR > 0)
        for mode, mod_list in (('raw', raw_models), ('recalibrated', all_models)):
            present = [m for m in mod_list if (mode, m) in pt_mode]
            if 'ESM-MSR' not in present:
                continue
            msr_i = pt_mode[(mode, 'ESM-MSR')]
            msr_rp = reps_mode[(mode, 'ESM-MSR')]
            comps = [m for m in present if m != 'ESM-MSR']
            clean_comps = [m for m in comps if not pt_mode[(mode, m)]['leak']]
            m_clean = len(clean_comps)
            clean_ps, clean_deltas = {}, []
            for comp in comps:
                ci_info = pt_mode[(mode, comp)]
                is_clean = not ci_info['leak']
                d_arr = reps_mode[(mode, comp)] - msr_rp  # positive favors ESM-MSR (lower RMSE)
                p_one, nf, b_eff = _one_sided_p(d_arr)
                lo_d, hi_d = boot_ci(d_arr)
                if is_clean:
                    clean_ps[comp] = p_one
                    clean_deltas.append(d_arr)
                p_rows.append(dict(
                    benchmark=ds, subset_or_metric=f'rmse_{mode}', resampling_unit=resamp_unit,
                    test_type='pairwise', msr_model='ESM-MSR', comparator=comp,
                    excluded_training_overlap=ci_info['leak'], direction='ESM-MSR < comparator (lower RMSE)',
                    value_msr=msr_i['rmse'], value_comparator=ci_info['rmse'],
                    pearson_r_msr=msr_i['pearson_r'], pearson_r_comparator=ci_info['pearson_r'],
                    spearman_rho_msr=msr_i['spearman_rho'], spearman_rho_comparator=ci_info['spearman_rho'],
                    delta_favoring_msr=ci_info['rmse'] - msr_i['rmse'],
                    ci95_lo=lo_d, ci95_hi=hi_d,
                    n_units=n_units, n_variants=n_var, B=b_eff, n_boot_fail=nf,
                    p_one_sided_uncorrected=p_one,
                    bonferroni_m=m_clean if is_clean else np.nan,
                    p_one_sided_bonferroni=min(1.0, m_clean * p_one) if is_clean else np.nan,
                ))
            if clean_comps:
                best_c = min(clean_comps, key=lambda m: pt_mode[(mode, m)]['rmse'])
                d_nb = reps_mode[(mode, best_c)] - msr_rp
                p_nb, nf_nb, b_nb = _one_sided_p(d_nb)
                lo_nb, hi_nb = boot_ci(d_nb)
                p_rows.append(dict(
                    benchmark=ds, subset_or_metric=f'rmse_{mode}', resampling_unit=resamp_unit,
                    test_type='next_best_clean', msr_model='ESM-MSR', comparator=best_c,
                    excluded_training_overlap=False, direction='ESM-MSR < comparator (lower RMSE)',
                    value_msr=msr_i['rmse'], value_comparator=pt_mode[(mode, best_c)]['rmse'],
                    pearson_r_msr=msr_i['pearson_r'], pearson_r_comparator=pt_mode[(mode, best_c)]['pearson_r'],
                    spearman_rho_msr=msr_i['spearman_rho'], spearman_rho_comparator=pt_mode[(mode, best_c)]['spearman_rho'],
                    delta_favoring_msr=pt_mode[(mode, best_c)]['rmse'] - msr_i['rmse'],
                    ci95_lo=lo_nb, ci95_hi=hi_nb,
                    n_units=n_units, n_variants=n_var, B=b_nb, n_boot_fail=nf_nb,
                    p_one_sided_uncorrected=p_nb, bonferroni_m=m_clean,
                    p_one_sided_bonferroni=min(1.0, m_clean * p_nb),
                ))
                worst_c = max(clean_comps, key=lambda m: (clean_ps[m], -pt_mode[(mode, m)]['rmse']))
                d_w = reps_mode[(mode, worst_c)] - msr_rp
                p_iut, nf_w, b_w = _one_sided_p(d_w)
                lo_w, hi_w = boot_ci(d_w)
                p_rows.append(dict(
                    benchmark=ds, subset_or_metric=f'rmse_{mode}', resampling_unit=resamp_unit,
                    test_type='all_clean_IUT', msr_model='ESM-MSR', comparator=f'ALL_CLEAN_IUT (limiting: {worst_c})',
                    excluded_training_overlap=False, direction='ESM-MSR < comparator (lower RMSE)',
                    value_msr=msr_i['rmse'], value_comparator=pt_mode[(mode, worst_c)]['rmse'],
                    pearson_r_msr=msr_i['pearson_r'], pearson_r_comparator=pt_mode[(mode, worst_c)]['pearson_r'],
                    spearman_rho_msr=msr_i['spearman_rho'], spearman_rho_comparator=pt_mode[(mode, worst_c)]['spearman_rho'],
                    delta_favoring_msr=pt_mode[(mode, worst_c)]['rmse'] - msr_i['rmse'],
                    ci95_lo=lo_w, ci95_hi=hi_w,
                    n_units=n_units, n_variants=n_var, B=b_w, n_boot_fail=nf_w,
                    p_one_sided_uncorrected=p_iut, bonferroni_m=1, p_one_sided_bonferroni=p_iut,
                ))

    df = pd.DataFrame(rows)
    df_raw = df[(df['mode'] == 'raw') & df['model'].isin(raw_models)].drop(columns=['mode', 'cal_slope', 'cal_intercept']).reset_index(drop=True)
    df_p_raw = pd.DataFrame(p_rows)
    df_p_raw = df_p_raw[df_p_raw['subset_or_metric'] == 'rmse_raw'].reset_index(drop=True)

    # Single-panel Figure 3a-style dot plot (clean kcal/mol models only; no zero-shot or non-clean models)
    fig = plt.figure(figsize=(14.6, 5.7), facecolor='white')
    ax = fig.add_axes([0.062, 0.135, 0.924, 0.720])

    table = {(r.dataset, r.model): r.rmse for r in df_raw.itertuples()}
    cis = {(r.dataset, r.model): (r.lo, r.hi) for r in df_raw.itertuples()}
    hollow = {(r.dataset, r.model) for r in df_raw.itertuples() if r.version == 'singles'}
    spread = 0.72
    ymax = float(np.ceil((df_raw['hi'].max() + 0.14) * 5) / 5)
    ymin = max(0.4, float(np.floor((df_raw['lo'].min() - 0.12) * 5) / 5))
    style.dot_panel(
        ax, datasets, raw_models, table, cis,
        highlight=['ESM-MSR'], hollow=hollow,
        ylabel='RMSE (kcal/mol; lower is better)',
        xlabels=[ds_labels_a[d] for d in datasets],
        rot=20, ylim=(ymin, ymax), spread=spread, size=6.6,
    )
    ax.tick_params(axis='x', labelsize=9.2)
    ax.tick_params(axis='y', labelsize=9.4)
    # Subtle vertical dividers separating MegaScale ref | 9 singles | 3 multi-mutant sets
    ax.axvline(0.5, color='#888888', ls='--', lw=0.9, zorder=2)
    ax.axvline(9.5, color='#888888', ls='--', lw=0.9, zorder=2)

    hs = [Line2D([0], [0], label=MODELS[m]['label'], **style.marker_kwargs(m, size=6.8)) for m in raw_models]
    hs += style.version_handles()
    fig.legend(
        handles=hs, loc='upper center', bbox_to_anchor=(0.524, 0.982), ncol=7, fontsize=8.6,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=1.1, handletextpad=0.35, borderpad=0.45,
    )

    supp_dir = results_dir('supplementary_figs')
    out_path = supp_dir / '_thermostability_rmse'
    style.save(fig, out_path)

    src_dir = supp_dir / 'source_data'
    pval_dir = supp_dir / 'pvalues'
    ann_dir = supp_dir / 'annotations'
    src_dir.mkdir(parents=True, exist_ok=True)
    pval_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(df_raw, src_dir / '_thermostability_rmse_sourcedata.csv', index=False, float_format='%.4f')
    atomic_to_csv(df_p_raw, pval_dir / '_thermostability_rmse_pvalues.csv', index=False, float_format='%.6g')
    atomic_write_text(
        ann_dir / '_thermostability_rmse.txt',
        f"""Supplementary Figure: _thermostability_rmse
===========================================
Title: Raw prediction RMSE across Homology-Restricted MegaScale test and all 12 ΔΔG supplementary external thermostability benchmarks (clean kcal/mol models).

Description:
  Raw (unrecalibrated) prediction RMSE (kcal/mol; lower is better) across the Homology-Restricted MegaScale test set
  and all 12 ΔΔG supplementary external thermostability benchmarks: 9 single-mutant sets (Ssym, S461, K2369, K3822,
  S783, S2648, Q3421, S8754, S669) and 3 multi-mutant sets (primary-literature-curated M1261C and PTMULC, plus
  uncorrected doubles-only PTMUL-D). S571 is omitted because it reports melting-temperature shifts (ΔTm in °C) rather
  than folding free energies (ΔΔG in kcal/mol).

  Clean kcal/mol models shown (5): ESM-MSR, Mutate Everything, ThermoMPNN (and ThermoMPNN-D), SPURS (and SPURS-multi),
  and Rosetta (scaled 1/2.94 REU -> kcal/mol). Non-clean models with documented training-set overlap on external
  thermostability benchmarks (GeoDDG-3D and ESM3ΔG) are excluded for clean comparison (full results appear in SI Tables
  S28–S29). Zero-shot models (ProSST, ProteinMPNN, ESM3-small-open) are excluded because they output uncalibrated
  log-odds / log-likelihood ratios rather than calibrated ΔΔG predictions in kcal/mol, making raw kcal/mol RMSE
  non-comparable without post-hoc linear rescaling.

  Hollow markers denote singles-trained / additive versions (including additive ThermoMPNN on higher-order M1261C and
  PTMULC); filled markers denote doubles-/multi-mutant-trained versions (ESM-MSR Dual-view, Mutate Everything Stage 2,
  SPURS-multi across MegaScale test, M1261C, PTMULC, and PTMUL-D; and native ThermoMPNN-D on PTMUL-D doubles).
  Whiskers denote 95% joint [domain × seed] (MegaScale test) or [mutation × seed] (external sets) bootstrap CIs (B = {B:,}).
""",
    )
    atomic_write_text(
        pval_dir / '_thermostability_rmse_pvalues_annotation.txt',
        f"""Statistical Annotation: _thermostability_rmse_pvalues.csv
=========================================================
Figure: Supplementary Figure (_thermostability_rmse) — raw RMSE (kcal/mol; no recalibration) across MegaScale test and all 12 ΔΔG supplementary external thermostability benchmarks (`Ssym`, `S461`, `K2369`, `K3822`, `S783`, `S2648`, `Q3421`, `S8754`, `S669`, `M1261C`, `PTMULC`, `PTMUL-D`; excluding `S571` ΔTm) for the 5 clean kcal/mol-scale main models (omitting non-clean GeoDDG-3D/ESM3ΔG and uncalibrated log-odds zero-shot models ProSST, ProteinMPNN, ESM3-small-open).

Metric Tested:
  Pooled raw RMSE (kcal/mol; lower is better), averaged over 3 training seeds for retrained transfer models; Spearman's rho and Pearson r are included alongside.

Statistical Test & Resampling Procedure:
  Paired nonparametric bootstrap (B = {B:,}, deterministic seed): domain-cluster x seed bootstrap on MegaScale test (33 domains) and mutation x seed bootstrap on each of the 12 external thermostability benchmarks.
  One-sided Phipson & Smyth (2010) p-value for H1: RMSE_ESM-MSR < RMSE_X:
    p = (1 + #{{b : RMSE_X^(b) - RMSE_ESM-MSR^(b) <= 0}}) / (B + 1).
""",
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(STAGE, DESCRIPTION)
    ap.add_argument('--only', choices=('all', 'supp_figure6', 'sequence_length', 'sequence_length_rmse', 'sequence_length_thermo', 'msa_depth', 'ssym_antisym', 'thermo_rmse'), default='all', help='Optional substage selector')
    args = ap.parse_args(argv)
    B = resolve_b(args)

    if args.only == 'thermo_rmse':
        out = build_supp_thermostability_rmse(B=B)
        print(f'[p08:calibration_length] Saved {out}.{{png,pdf}}')
        return 0

    if args.only == 'ssym_antisym':
        out = build_supp_ssym_antisymmetry_bias(B=B)
        print(f'[p08:calibration_length] Saved {out}.{{png,pdf}}')
        return 0

    if args.only == 'sequence_length':
        outs = build_supp_sequence_length_combined(B=B)
        for out in outs:
            print(f'[p08:calibration_length] Saved {out}.{{png,pdf}}')
        return 0

    if args.only == 'sequence_length_rmse':
        out = build_supp_sequence_length_thermostability_rmse(B=B)
        print(f'[p08:calibration_length] Saved {out}.{{png,pdf}}')
        return 0

    if args.only == 'sequence_length_thermo':
        outs = (
            build_supp_sequence_length_thermostability_rho(B=B),
            build_supp_sequence_length_thermostability_rmse(B=B),
        )
        for out in outs:
            print(f'[p08:calibration_length] Saved {out}.{{png,pdf}}')
        return 0

    if args.only == 'msa_depth':
        from pipelines.build_msa_depth_figure import build_supp_msa_depth
        outs = build_supp_msa_depth(B=B)
        for out in outs:
            print(f'[p08:calibration_length] Saved {out}.{{png,pdf}}')
        return 0

    if args.only == 'supp_figure6':
        out = build_supp_figure6()
        print(f'[p08:calibration_length] Saved {out}.{{png,pdf}}')
        return 0

    from pipelines.build_msa_depth_figure import build_supp_msa_depth
    run_sequence_length(B=B)
    build_supp_sequence_length_combined(B=B)
    build_supp_sequence_length_thermostability_rmse(B=B)
    build_supp_msa_depth(B=B)
    build_supp_ssym_antisymmetry_bias(B=B)
    build_supp_thermostability_rmse(B=B)
    return 0


if __name__ == '__main__':
    sys.exit(main())

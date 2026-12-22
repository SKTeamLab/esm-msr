#!/usr/bin/env python3
"""Build draft SI figure for held-out ProteinGym Expression length-dependence & model gains.

Outputs:
  - analysis/results/00_supplementary_figs/_proteingym_expression_length.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_proteingym_expression_length.txt
  - analysis/results/00_supplementary_figs/source_data/_proteingym_expression_length_per_assay.csv
  - analysis/results/00_supplementary_figs/source_data/_proteingym_expression_length_summary.csv

Layout (Rule 7 clean SI figure: NO suptitle, NO embedded captions/footnotes):
  - Panel a: 2x4 scatter grid matching `_sequence_length_thermostability` clean main-model layout
    (Row 1: ESM-MSR, Mutate Everything, ThermoMPNN, SPURS; Row 2: ProSST, ProteinMPNN,
    ESM3-small-open, Rosetta) plotting per-assay Spearman's rho versus wild-type sequence length
    across all 18 held-out ProteinGym Expression assays (129-1,273 aa; 7 full-length human
    VAMP-seq abundance assays outlined in red).
  - Panel b: Mean Spearman's rho across all 18 held-out Expression assays in canonical Rule 5 order
    with 95% joint [assay x seed] bootstrap CIs and paired one-sided p-values (H1: ESM-MSR > model).
  - Panel c: Same comparison on the 7 full-length human VAMP-seq abundance assays (163-553 aa).

Usage:
    PYTHONPATH=src:analysis:analysis/scripts MSR_ROOT=/path/to/msr_root \\
      python analysis/scripts/build_proteingym_expression_length.py --B 100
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
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M  # noqa: E402
from msr_analysis import proteingym as pg  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis.paths import MSR_ROOT, PGYM_REF_CSV, atomic_to_csv, atomic_write_text, results_dir  # noqa: E402

# 7 confirmed full-length human FACS-GFP VAMP-seq cellular abundance assays (163-553 aa, median 403 aa).
# Note: HXK4_HUMAN_Gersing_2023_abundance (465 aa) is yeast DHFR-PCA abundance rather than FACS VAMP-seq
# and is retained in the other-Expression group.
VAMP_SEQ_IDS = (
    'VKOR1_HUMAN_Chiasson_2020_abundance',
    'NUD15_HUMAN_Suiter_2020',
    'TPMT_HUMAN_Matreyek_2018',
    'PTEN_HUMAN_Matreyek_2021',
    'PRKN_HUMAN_Clausen_2023',
    'CP2C9_HUMAN_Amorosi_2021_abundance',
    'S22A1_HUMAN_Yee_2023_abundance',
)

# Panel a: exact 2x4 clean main-model layout matching `_sequence_length_thermostability`
SCATTER_MODELS = [
    ('ESM-MSR', 'ESM-MSR', M.color('ESM-MSR'), 'Retrained'),
    ('MutateEverything', 'Mutate Everything', M.color('MutateEverything'), 'Retrained'),
    ('ThermoMPNN', 'ThermoMPNN', M.color('ThermoMPNN'), 'Retrained'),
    ('SPURS', 'SPURS', M.color('SPURS'), 'Retrained'),
    ('ProSST', 'ProSST', M.color('ProSST'), 'Zero-shot'),
    ('ProteinMPNN', 'ProteinMPNN', M.color('ProteinMPNN'), 'Zero-shot'),
    ('ESM3-small-open', 'ESM3-small-open', M.color('ESM3-small-open'), 'Zero-shot'),
    ('Rosetta', 'Rosetta', M.color('Rosetta'), 'Supervised'),
]

# Panels b & c: canonical Rule 5 order (zero-shot ending with ESM3 -> transfer starting with ESM-MSR -> Rosetta)
BAR_MODELS = [
    ('ProSST', 'ProSST', M.color('ProSST'), 'zeroshot'),
    ('ProteinMPNN', 'ProteinMPNN', M.color('ProteinMPNN'), 'zeroshot'),
    ('ESM3-small-open', 'ESM3-small-open', M.color('ESM3-small-open'), 'zeroshot'),
    ('ESM-MSR', 'ESM-MSR', M.color('ESM-MSR'), 'transfer'),
    ('MutateEverything', 'Mutate Everything', M.color('MutateEverything'), 'transfer'),
    ('ThermoMPNN', 'ThermoMPNN', M.color('ThermoMPNN'), 'transfer'),
    ('SPURS', 'SPURS', M.color('SPURS'), 'transfer'),
    ('Rosetta', 'Rosetta', M.color('Rosetta'), 'supervised'),
]

BAR_SHORT = {
    'ProSST': 'ProSST',
    'ProteinMPNN': 'Protein\nMPNN',
    'ESM3-small-open': 'ESM3-\nsmall-open',
    'ESM-MSR': 'ESM-MSR',
    'MutateEverything': 'Mutate\nEverything',
    'ThermoMPNN': 'Thermo\nMPNN',
    'SPURS': 'SPURS',
    'Rosetta': 'Rosetta',
}


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return ''
    if p < 1e-3:
        return '<0.001'
    if p < 0.01:
        return f'{p:.3f}'
    if p < 0.1:
        return f'{p:.3f}'
    return f'{p:.2f}'


def _parse_pdb_len(row: pd.Series) -> int:
    rng = str(row.get('pdb_range', ''))
    if '-' in rng:
        parts = rng.split('-')
        try:
            return int(parts[1]) - int(parts[0]) + 1
        except Exception:
            pass
    return int(len(str(row['target_seq'])))


def _seed_weights(rng: np.random.Generator, n_seeds: int, B: int) -> np.ndarray:
    if n_seeds <= 1:
        return np.ones((B, 1), dtype=float)
    return rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=B).astype(float) / float(n_seeds)


def _boot_len_corr_assays(L: np.ndarray, S_mat: np.ndarray, B: int, seed: int) -> tuple[float, float, float]:
    """Joint [assay x multinomial seed] bootstrap for Spearman(length, per-assay rho)."""
    n, ns = S_mat.shape
    pt = float(np.mean([spearmanr(L, S_mat[:, s])[0] for s in range(ns)]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    sw = _seed_weights(rng, ns, B)
    reps = np.empty(B, dtype=float)
    for b in range(B):
        ii = idx[b]
        rs = np.array([spearmanr(L[ii], S_mat[ii, s])[0] for s in range(ns)], dtype=float)
        reps[b] = float(np.dot(sw[b], rs))
    lo, hi = np.nanquantile(reps, [0.025, 0.975])
    return pt, float(lo), float(hi)


def _boot_subset_bars(
    ids: list[str],
    per_seed: dict[str, pd.DataFrame],
    B: int,
    seed: int,
) -> pd.DataFrame:
    """Compute mean Spearman's rho, joint [assay x seed] 95% CIs, and paired one-sided p (H1: ESM-MSR > model)."""
    n = len(ids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))

    # Draw independent seed weights per model family (shared only within architecture)
    reps_by_m: dict[str, np.ndarray] = {}
    pt_by_m: dict[str, float] = {}
    sd_by_m: dict[str, float] = {}
    ns_by_m: dict[str, int] = {}

    for mi, (mk, _lbl, _col, _grp) in enumerate(BAR_MODELS):
        mat = per_seed[mk].loc[ids].to_numpy(dtype=float)
        ns = mat.shape[1]
        ns_by_m[mk] = ns
        per_s_means = mat.mean(axis=0)
        pt_by_m[mk] = float(per_s_means.mean())
        sd_by_m[mk] = float(np.std(per_s_means, ddof=1)) if ns > 1 else 0.0
        rng_s = np.random.default_rng(seed + 100 + mi)
        sw = _seed_weights(rng_s, ns, B)
        # mat[idx] has shape (B, n, ns)
        b_means = mat[idx].mean(axis=1)
        reps_by_m[mk] = (b_means * sw).sum(axis=1)

    msr_reps = reps_by_m['ESM-MSR']
    msr_pt = pt_by_m['ESM-MSR']
    rows = []
    for mk, lbl, _col, grp in BAR_MODELS:
        lo, hi = np.nanquantile(reps_by_m[mk], [0.025, 0.975])
        if mk == 'ESM-MSR':
            p_one = np.nan
            delta = 0.0
        else:
            diff = msr_reps - reps_by_m[mk]
            p_one = float((1 + np.sum(diff <= 0.0)) / (B + 1))
            delta = float(msr_pt - pt_by_m[mk])
        rows.append(dict(
            model_key=mk,
            model=lbl,
            group=grp,
            n_assays=n,
            n_seeds=ns_by_m[mk],
            mean_rho=pt_by_m[mk],
            seed_sd=sd_by_m[mk],
            ci95_lo=float(lo),
            ci95_hi=float(hi),
            delta_msr_minus_model=delta,
            p_one_sided_msr_gt=p_one,
            B=B,
        ))
    return pd.DataFrame(rows)


def build_figure(B: int = 100) -> Path:
    cache_pkl = MSR_ROOT / 'repo' / 'analysis' / 'cache' / 'pgym_all_models_seeds_v2.pkl'
    with open(cache_pkl, 'rb') as fh:
        cache = pickle.load(fh)
    per_seed: dict[str, pd.DataFrame] = cache['per_seed']
    raw = pd.read_csv(PGYM_REF_CSV).set_index('DMS_id')
    held = set(pg.heldout_assay_ids())

    exp_ref = raw.loc[raw.index.isin(held) & (raw['coarse_selection_type'] == 'Expression')].copy()
    exp_ref['length'] = [_parse_pdb_len(r) for _, r in exp_ref.iterrows()]
    exp_ref['is_vamp'] = exp_ref.index.isin(VAMP_SEQ_IDS)
    exp_ref = exp_ref.sort_values('length')
    exp_ids = list(exp_ref.index)
    vamp_ids = [i for i in exp_ids if i in VAMP_SEQ_IDS]
    assert len(exp_ids) == 18, f'Expected 18 held-out Expression assays, got {len(exp_ids)}'
    assert len(vamp_ids) == 7, f'Expected 7 VAMP-seq assays, got {len(vamp_ids)}'
    assert exp_ref['UniProt_ID'].nunique() == 18, 'Expected 18 unique UniProt IDs'

    # Save per-assay table
    per_assay_rows = []
    for dms_id, r in exp_ref.iterrows():
        row = dict(
            DMS_id=dms_id,
            UniProt_ID=str(r['UniProt_ID']),
            length=int(r['length']),
            is_vamp_seq=bool(r['is_vamp']),
            selection_assay=str(r.get('selection_assay', '')),
            n_mutants=int(r.get('DMS_total_number_mutants', 0)),
        )
        for mk, lbl, _col, _grp in SCATTER_MODELS:
            row[lbl] = float(per_seed[mk].loc[dms_id].mean())
        row['Delta_MSR_minus_ESM3'] = row['ESM-MSR'] - row['ESM3-small-open']
        per_assay_rows.append(row)
    df_per_assay = pd.DataFrame(per_assay_rows)

    # Compute summary stats
    df_bars_all = _boot_subset_bars(exp_ids, per_seed, B=B, seed=301)
    df_bars_vamp = _boot_subset_bars(vamp_ids, per_seed, B=B, seed=401)
    df_bars_all['subset'] = 'all_expression_18'
    df_bars_vamp['subset'] = 'vamp_seq_7'

    L_all = exp_ref['length'].to_numpy(float)
    is_vamp = exp_ref['is_vamp'].to_numpy(bool)
    len_stats = []
    for idx, (mk, lbl, _col, grp) in enumerate(SCATTER_MODELS):
        S_mat = per_seed[mk].loc[exp_ids].to_numpy(dtype=float)
        r_pt, r_lo, r_hi = _boot_len_corr_assays(L_all, S_mat, B=B, seed=501 + idx)
        mean_all = float(S_mat.mean())
        mean_vamp = float(S_mat[is_vamp].mean())
        len_stats.append(dict(
            model_key=mk, model=lbl, group=grp,
            n_assays=len(exp_ids), n_vamp=int(is_vamp.sum()),
            mean_rho_all=mean_all, mean_rho_vamp=mean_vamp,
            spearman_len_rho=r_pt, ci95_lo=r_lo, ci95_hi=r_hi, B=B,
        ))
    df_len = pd.DataFrame(len_stats)

    # =========================================================================
    # Plot (Rule 7 clean SI figure: NO suptitle, NO embedded caption/footnote)
    # =========================================================================
    fig = plt.figure(figsize=(14.6, 9.7), facecolor='white')
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.52, 1.0], hspace=0.33)
    gs_a = gs_outer[0].subgridspec(2, 4, hspace=0.31, wspace=0.14)
    gs_bc = gs_outer[1].subgridspec(1, 2, wspace=0.16)

    # Panel a: 2x4 scatter grid matching `_sequence_length_thermostability`
    axes_a = np.empty((2, 4), dtype=object)
    for idx, (mk, lbl, col, grp) in enumerate(SCATTER_MODELS):
        r_i, c_i = divmod(idx, 4)
        ax = fig.add_subplot(
            gs_a[r_i, c_i],
            sharex=axes_a[0, 0] if idx > 0 else None,
            sharey=axes_a[0, 0] if idx > 0 else None,
        )
        axes_a[r_i, c_i] = ax
        yv = per_seed[mk].loc[exp_ids].to_numpy(dtype=float).mean(axis=1)
        row_s = df_len.iloc[idx]

        ax.axhline(0.0, color='#cccccc', lw=0.8, ls=':', zorder=1)
        ax.scatter(
            L_all[~is_vamp], yv[~is_vamp], s=32, color=col, alpha=0.68,
            edgecolors='none', zorder=3,
        )
        ax.scatter(
            L_all[is_vamp], yv[is_vamp], s=50, color=col, alpha=0.92,
            edgecolors='#e31a1c', linewidths=1.15, zorder=4,
        )
        ax.set_xscale('log')
        ax.set_xlim(105, 1650)
        ax.set_xticks([150, 300, 600, 1200])
        ax.set_xticklabels(['150', '300', '600', '1,200'])
        ax.set_ylim(-0.12, 0.85)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax.text(
            0.04, 0.05, f"ρ = {row_s['spearman_len_rho']:+.2f}\nmean = {row_s['mean_rho_all']:.2f}",
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=9.6, fontweight='bold', color='#111111', linespacing=1.18, zorder=10,
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#cccccc', alpha=0.92),
        )
        ax.text(
            0.96, 0.05, grp,
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8.2, color='#555555', zorder=10,
            bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.75),
        )
        ax.set_title(lbl, fontsize=10.5, fontweight='bold', pad=5)
        if c_i == 0:
            ax.set_ylabel("per-assay Spearman's ρ", fontsize=10.0)
        else:
            ax.tick_params(axis='y', labelleft=False)
        if r_i == 1:
            ax.set_xlabel('wild-type sequence length (residues)', fontsize=9.8)
        else:
            ax.tick_params(axis='x', labelbottom=False)
        ax.tick_params(axis='both', labelsize=8.8)

    # Panels b & c: canonical Rule 5 bar charts (All Expression n=18; Human VAMP-seq n=7)
    ax_b = fig.add_subplot(gs_bc[0, 0])
    ax_c = fig.add_subplot(gs_bc[0, 1], sharey=ax_b)
    xs = np.arange(len(BAR_MODELS), dtype=float)

    for ax, df_b, sub_title, show_y in (
        (ax_b, df_bars_all, 'All held-out Expression (n = 18; 129–1,273 aa)', True),
        (ax_c, df_bars_vamp, 'Human VAMP-seq abundance (n = 7; 163–553 aa)', False),
    ):
        msr_val = float(df_b.loc[df_b['model_key'] == 'ESM-MSR', 'mean_rho'].iloc[0])
        ax.axhline(msr_val, color='#000000', lw=0.9, ls='--', alpha=0.45, zorder=1)
        ax.grid(axis='y', color=style.GRID, lw=0.65, zorder=0)
        # Subtle separator ticks between zero-shot (0..2), transfer (3..6), Rosetta (7)
        ax.axvline(2.5, color='#dddddd', lw=0.8, ls=':', zorder=1)
        ax.axvline(6.5, color='#dddddd', lw=0.8, ls=':', zorder=1)

        for i, (mk, _lbl, col, _grp) in enumerate(BAR_MODELS):
            row = df_b.iloc[i]
            val = float(row['mean_rho'])
            lo_e = max(0.0, val - float(row['ci95_lo']))
            hi_e = max(0.0, float(row['ci95_hi']) - val)
            ax.bar(
                i, val, width=0.68, color=col, alpha=0.92 if mk == 'ESM-MSR' else 0.84,
                edgecolor='#111111' if mk == 'ESM-MSR' else 'white',
                linewidth=1.2 if mk == 'ESM-MSR' else 0.6, zorder=3,
            )
            ax.errorbar(
                i, val, yerr=[[lo_e], [hi_e]], fmt='none',
                ecolor='#222222', elinewidth=1.1, capsize=2.8, capthick=1.0, zorder=5,
            )
            # Numeric mean cleanly near base of bar
            ax.text(
                i, 0.04, f'{val:.3f}', ha='center', va='bottom',
                fontsize=7.6, fontweight='bold', color='white', zorder=6,
            )
            # Paired one-sided p-value (H1: ESM-MSR > model) cleanly above error bar
            if mk != 'ESM-MSR':
                p_txt = _fmt_p(float(row['p_one_sided_msr_gt']))
                p_str = f'p{p_txt}' if p_txt.startswith('<') else f'p={p_txt}'
                ax.text(
                    i, val + hi_e + 0.015, p_str, ha='center', va='bottom',
                    fontsize=7.6, color='#222222', fontweight='bold' if float(row['p_one_sided_msr_gt']) < 0.05 else 'normal',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.82),
                    zorder=6,
                )
            else:
                ax.text(
                    i, val + hi_e + 0.015, 'ref.', ha='center', va='bottom',
                    fontsize=7.6, color='#222222', fontstyle='italic',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.82),
                    zorder=6,
                )

        ax.set_xticks(xs)
        ax.set_xticklabels([BAR_SHORT[mk] for mk, _, _, _ in BAR_MODELS], fontsize=8.4)
        ax.set_xlim(-0.58, len(BAR_MODELS) - 0.42)
        ax.set_ylim(0.0, 0.78)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax.set_title(sub_title, fontsize=10.6, fontweight='bold', loc='left', pad=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='y', labelsize=8.8)
        if show_y:
            ax.set_ylabel("Mean Spearman's ρ", fontsize=10.0)
        else:
            ax.tick_params(axis='y', labelleft=False)

    # Top legend for Panel a
    c_handles = [
        Line2D([0], [0], marker='o', ls='', color='#444444', ms=5.8, alpha=0.70, label='Other held-out Expression assays (n = 11)'),
        Line2D([0], [0], marker='o', ls='', color='#444444', markeredgecolor='#e31a1c', markeredgewidth=1.15, ms=6.8, alpha=0.92, label='Full-length human VAMP-seq abundance (n = 7; 163–553 aa)'),
    ]
    fig.subplots_adjust(left=0.058, right=0.988, top=0.905, bottom=0.075)
    fig.legend(
        handles=c_handles, loc='upper center', bbox_to_anchor=(0.525, 0.985),
        ncol=2, fontsize=9.2, frameon=True, framealpha=0.94, edgecolor='#dddddd',
    )

    fig.canvas.draw()
    pa0 = axes_a[0, 0].get_position()
    pb = ax_b.get_position()
    pc = ax_c.get_position()
    fig.text(0.012, pa0.y1 + 0.036, 'a', ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(0.012, pb.y1 + 0.032, 'b', ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(pc.x0 - 0.025, pc.y1 + 0.032, 'c', ha='left', va='top', fontsize=14, fontweight='bold')

    out_supp = results_dir('supplementary_figs')
    ann_dir = out_supp / 'annotations'
    src_dir = out_supp / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    out_stem = out_supp / '_proteingym_expression_length'
    style.save(fig, out_stem)
    plt.close(fig)

    atomic_to_csv(df_per_assay, src_dir / '_proteingym_expression_length_per_assay.csv', index=False, float_format='%.5f')
    df_summary = pd.concat([df_bars_all, df_bars_vamp], ignore_index=True)
    atomic_to_csv(df_summary, src_dir / '_proteingym_expression_length_summary.csv', index=False, float_format='%.5f')

    # Companion annotation
    a_lines = '\n'.join(
        f"  - {r['model']:18s}: Spearman(L, rho) = {r['spearman_len_rho']:+.3f} "
        f"(95% CI [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}]), "
        f"mean(18) = {r['mean_rho_all']:.3f}, mean(7 VAMP-seq) = {r['mean_rho_vamp']:.3f}"
        for _, r in df_len.iterrows()
    )
    b_lines = '\n'.join(
        f"  - {r['model']:18s}: {r['mean_rho']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]"
        + ('' if r['model_key'] == 'ESM-MSR' else f"  (Delta={r['delta_msr_minus_model']:+.3f}, p_1s={r['p_one_sided_msr_gt']:.4f})")
        for _, r in df_bars_all.iterrows()
    )
    c_lines = '\n'.join(
        f"  - {r['model']:18s}: {r['mean_rho']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]"
        + ('' if r['model_key'] == 'ESM-MSR' else f"  (Delta={r['delta_msr_minus_model']:+.3f}, p_1s={r['p_one_sided_msr_gt']:.4f})")
        for _, r in df_bars_vamp.iterrows()
    )
    n_beat_esm3_vamp = int((df_per_assay.loc[df_per_assay['is_vamp_seq'], 'Delta_MSR_minus_ESM3'] > 0).sum())
    note = (
        "Supplementary Figure — Held-out ProteinGym Expression length-dependence and human VAMP-seq abundance gains\n"
        "=========================================================================================================\n\n"
        "Evaluates all 8 clean main-text models across all 18 four-part homology-held-out ProteinGym Expression assays "
        "(18 distinct UniProt IDs; sequence length 129–1,273 aa, median 368.5 aa; 3-seed mean Spearman's ρ for retrained "
        "models, ProteinMPNN, and Rosetta; independent-masked true zero-shot for ESM3-small-open; canonical additive ProSST). "
        "Red outlines in panel a highlight the 7 full-length human FACS-GFP VAMP-seq cellular abundance assays: "
        "VKOR1 (163 aa), NUDT15 (164 aa), TPMT (245 aa), PTEN (403 aa), PRKN (465 aa), CYP2C9 (490 aa), and "
        "OCT1/SLC22A1 (553 aa; median 403 aa). HXK4_HUMAN_Gersing_2023_abundance (465 aa) is a yeast DHFR-PCA abundance "
        "assay rather than FACS VAMP-seq and is grouped with the other 11 Expression assays.\n\n"
        f"a. Per-assay Spearman's ρ versus wild-type sequence length (2x4 layout matching `_sequence_length_thermostability`). "
        f"Inset reports joint [assay × seed] bootstrap Spearman(length, per-assay ρ) and 18-assay mean ρ (B = {B:,}):\n"
        f"{a_lines}\n\n"
        f"b. Mean Spearman's ρ across all 18 held-out Expression assays in canonical Rule 5 order. Error bars show 95% joint "
        f"[assay × seed] bootstrap CIs (B = {B:,}); labels above bars give paired one-sided p-values testing H1: ESM-MSR > model:\n"
        f"{b_lines}\n\n"
        f"c. Mean Spearman's ρ across the 7 full-length human VAMP-seq abundance assays (163–553 aa; ESM-MSR exceeds "
        f"ESM3-small-open on {n_beat_esm3_vamp}/7 assays). Error bars and p-values follow b:\n"
        f"{c_lines}\n"
    )
    atomic_write_text(ann_dir / '_proteingym_expression_length.txt', note)
    print(f'Saved: {out_stem}.png, {out_stem}.pdf')
    print('\n--- Panel a (Length correlations) ---')
    print(df_len[['model', 'spearman_len_rho', 'ci95_lo', 'ci95_hi', 'mean_rho_all', 'mean_rho_vamp']].to_string(index=False))
    print('\n--- Panel b (All 18 Expression) ---')
    print(df_bars_all[['model', 'mean_rho', 'ci95_lo', 'ci95_hi', 'delta_msr_minus_model', 'p_one_sided_msr_gt']].to_string(index=False))
    print('\n--- Panel c (7 Human VAMP-seq) ---')
    print(df_bars_vamp[['model', 'mean_rho', 'ci95_lo', 'ci95_hi', 'delta_msr_minus_model', 'p_one_sided_msr_gt']].to_string(index=False))
    return out_stem


def main() -> None:
    ap = argparse.ArgumentParser(description='Build ProteinGym Expression length & VAMP-seq gains SI figure')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default 100 for draft tier)')
    args = ap.parse_args()
    build_figure(B=args.B)


if __name__ == '__main__':
    main()

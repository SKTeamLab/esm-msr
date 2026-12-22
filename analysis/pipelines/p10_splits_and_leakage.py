"""Stage 10 — Split construction, homology holdout filters, reviewer reference tables, and mega_splits provenance.

Consolidates:
  - ``10_leakage_and_reference.py`` (reference items): published-paper hyperopt
    reference (table 1.5), and third-party ``nobb`` baseline ablation reference (table 2.5)
    -> ``00_for_reviewers/reference/published_reference.*`` & ``00_for_reviewers/baseline_nobb_ablation.*``
  - ``20_split_best_partner.py``: best cross-set sequence & structural partner scatter for ``capped`` and ``hyperopt`` splits
    -> ``00_supplementary_figs/split_construction/split_best_partner_capped.*`` & ``00_for_reviewers/split_best_partner_hyperopt.*``
  - ``20b_split_overlap_heatmaps.py``: lower-triangular max identity & max TM-score heatmaps across all 16 benchmark sets
  - ``21b_holdout_filter_figure.py``: 4-criterion homology filter breakdown across ProteinGym, Domainome, MGnify, Rocklin
  - ``tsuboyama/mega_splits/02_split_provenance.py``: ``mega_splits`` provenance & homology audit against ``splits_oct06_capped``
    -> ``01_megascale/mega_splits/provenance/*`` & ``00_supplementary_figs/split_construction/mega_clean_vs_homologous_test.*``
"""
from __future__ import annotations

import hashlib
import pickle
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from msr_analysis import style
from msr_analysis.common import load_rho_df, primary_ci
from msr_analysis.data import Frame, load_frame
from msr_analysis.heldout import flags
from msr_analysis.paths import (
    DATA_DIR,
    REFERENCE,
    SALVAGED_HOMOLOGY_CSV,
    TASKS,
    atomic_to_csv,
    results_dir,
)
from msr_analysis.registry import EXT13, LABEL, MODELS
from msr_analysis.stats import boot_domain_seeds, boot_pvalue, make_domain_seed_draws
from msr_analysis.tables import numeric, num, read_table
from . import base_parser, resolve_b

STAGE = 'splits_and_leakage'
DESCRIPTION = 'Split construction, 4-part homology holdout filter, reviewer reference comparisons, and mega_splits clean-vs-homologous audit.'

INTERNAL = ('train', 'val', 'test')
FUNCTIONAL = {'GRB2', 'DLG4', 'EstA', 'Myo', 'GB1'}
E_CUT, ID_CUT, TM_CUT = 1e-3, 0.40, 0.70
NO_HIT = -1.0


def resolve_homology_pairs_csv() -> Path | None:
    if SALVAGED_HOMOLOGY_CSV.exists():
        return SALVAGED_HOMOLOGY_CSV
    alt = SALVAGED_HOMOLOGY_CSV.parent.parent / 'homology' / 'homology_pairs.csv'
    if alt.exists():
        return alt
    return None


def _strip_pdb(x: str) -> str:
    s = str(x)
    return s[:-4] if s.endswith('.pdb') else s


def _panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.04, ha: str = 'left') -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=14, fontweight='bold', va='bottom', ha=ha)


def membership_from_split(split_path: Path, pair_ids: set[str]) -> dict[str, str]:
    with open(split_path, 'rb') as fh:
        splits = pickle.load(fh)
    mem: dict[str, str] = {}
    for s in INTERNAL:
        for c in splits.get(s, []):
            mem[_strip_pdb(c)] = s
    for pid in pair_ids:
        if pid.startswith('test_'):
            mem[pid] = 'external'
        elif pid in FUNCTIONAL:
            mem[pid] = 'functional'
    return mem


# ----------------------------------------------------------------------------------------------
# Part 1: Reviewer reference comparisons (00_for_reviewers/reference & 00_for_reviewers; zero MODELS mutation!)
# ----------------------------------------------------------------------------------------------
def run_reviewer_reference(B: int) -> None:
    out = results_dir('reviewer_reference')
    rev_out = results_dir('for_reviewers')

    # 1. Published-paper reference (table 1.5.1) -> 00_for_reviewers/reference/published_reference.{pdf,png}
    d_pr = read_table('1.5.1')
    ref_models = list(d_pr.columns[1:])
    groups = [r for r in d_pr.iloc[:, 0]]
    table_pr = {}
    for _, r in d_pr.iterrows():
        for m in ref_models:
            v, _s = num(r[m])
            if np.isfinite(v):
                table_pr[(r.iloc[0], m)] = v
    pal = ['#000000', '#34495e', '#1abc9c', '#999999', '#f1948a', '#e74c3c', '#922b21', '#2ecc71', '#abebc6', '#3498db', '#1f5f8b']
    mk = ['D', 'd', '+', '^', 'o', 'o', 'o', 'h', 'h', 'p', 'P']
    fig, ax = plt.subplots(figsize=(14, 4.6))
    style.band_axis(ax, len(groups))
    ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    offs_pr = np.linspace(-0.36, 0.36, len(ref_models))
    leg_hs = []
    for j, (m, c, k) in enumerate(zip(ref_models, pal, mk)):
        hl = (m == 'ESM-MSR (published)')
        hollow_m = (m == 'ME additive (hyperopt)')
        sz = 6.0 * (1.35 if hl else 1.0)
        xs_m = [i + offs_pr[j] for i, g in enumerate(groups) if np.isfinite(table_pr.get((g, m), np.nan))]
        ys_m = [table_pr[(g, m)] for g in groups if np.isfinite(table_pr.get((g, m), np.nan))]
        kw_m = dict(
            marker=k, ms=sz * (style.HOLLOW_SIZE if hollow_m else 1.0), color=c, mec=c,
            mfc='none' if hollow_m else c, mew=style.HOLLOW_MEW if hollow_m else 1.2, ls='none',
        )
        if xs_m:
            ax.plot(xs_m, ys_m, zorder=5 if hl else 3, **kw_m)
        kw_leg = dict(kw_m, ms=7.0 * (style.HOLLOW_SIZE if hollow_m else 1.0))
        leg_hs.append(plt.Line2D([0], [0], label=m, **kw_leg))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace(' (per-domain avg.)', '') for g in groups], rotation=30, ha='right')
    ax.set_ylabel("Spearman's ρ (published-paper evaluation)")
    ax.set_ylim(0.0, 1.03)
    ax.legend(handles=leg_hs, loc='upper right', ncol=4, fontsize=7.3, frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.94)
    ax.set_title('Table 1.5: published-paper evaluation (hyperopt split, earlier models; compare within this table only)', loc='left', fontsize=9.5)
    fig.tight_layout()
    style.save(fig, out / 'published_reference')

    # 3. Third-party mutant-background ablation reference (table 2.5.1) -> 00_for_reviewers/baseline_nobb_ablation.{pdf,png}
    d_nb = read_table('2.5.1')
    V_nb, _ = numeric(d_nb)
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x_nb = np.arange(V_nb.shape[1])
    w_nb = 0.8 / max(len(V_nb), 1)
    nb_cols = {
        'MutateEverything stage 2': MODELS['me2']['color'],
        'MutateEverything stage 1': MODELS['me1']['color'],
        'ThermoMPNN': MODELS['tmpnn']['color'],
    }
    for i, (name, row) in enumerate(V_nb.iterrows()):
        ax.bar(x_nb + (i - 1) * w_nb, row.values, w_nb, color=nb_cols.get(name, '#999999'), edgecolor='black', lw=0.6, label=name)
    ax.axhline(0, color='black', lw=0.7)
    ax.set_xticks(x_nb)
    ax.set_xticklabels(V_nb.columns, rotation=20, ha='right')
    ax.set_ylabel('Δ (without − with\nmutant-background libraries)', fontsize=9)
    ax.legend(fontsize=8)
    ax.set_title('Table 2.5: third-party baseline mutant-background ablation (document reference)', loc='left', fontsize=9)
    fig.tight_layout()
    style.save(fig, rev_out / 'baseline_nobb_ablation')


# ----------------------------------------------------------------------------------------------
# Part 2: 20_split_best_partner & 20b_split_overlap_heatmaps & 21b_holdout_filter_figure
# ----------------------------------------------------------------------------------------------
def _groups_of_split(pairs: pd.DataFrame, mem: dict[str, str]) -> dict[str, pd.DataFrame]:
    p = pairs.copy()
    p['set_a'], p['set_b'] = p['a'].map(mem), p['b'].map(mem)
    p = p.dropna(subset=['set_a', 'set_b'])
    both = pd.concat([
        p.rename(columns={'a': 'lib', 'set_a': 'lib_set', 'b': 'partner', 'set_b': 'ref_set'}),
        p.rename(columns={'b': 'lib', 'set_b': 'lib_set', 'a': 'partner', 'set_a': 'ref_set'}),
    ])
    both = both[both['lib_set'].isin(INTERNAL) & (both['lib_set'] != both['ref_set'])]
    out = {}
    for label, ls, rs in (
        ('val → train', ['val'], ['train']),
        ('test → train', ['test'], ['train']),
        ('train / val → external', ['train', 'val'], ['external', 'functional']),
    ):
        g = both[both['lib_set'].isin(ls) & both['ref_set'].isin(rs)]
        agg = g.groupby('lib').agg(
            seq_evalue=('seq_evalue', 'min'),
            identity=('identity', 'max'),
            struct_evalue=('struct_evalue', 'min'),
            tm=('struct_tm_max', 'max'),
        )
        libs = sorted(k for k, v in mem.items() if v in ls and not k.startswith('test_'))
        out[label] = agg.reindex(libs)
    return out


def _draw_best_partner(groups: dict[str, pd.DataFrame]) -> plt.Figure:
    colors = {'val → train': '#2a78d6', 'test → train': '#eb6834', 'train / val → external': '#1baf7a'}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for label, g in groups.items():
        c = colors[label]
        ys = (-np.log10(g['seq_evalue'].clip(lower=1e-12))).fillna(NO_HIT)
        a.scatter(g['identity'], ys, s=22, c=c, alpha=0.75, edgecolors='white', linewidths=0.6, label=f'{label} (n = {len(g)})')
        h = g.dropna(subset=['struct_evalue'])
        b.scatter(h['tm'], -np.log10(h['struct_evalue'].clip(lower=1e-12)), s=22, c=c, alpha=0.75, edgecolors='white', linewidths=0.6)
    for ax in (a, b):
        ax.axhline(-np.log10(E_CUT), color='#52514e', lw=1, ls='--')
        ax.grid(alpha=0.2)
        ax.axhline(NO_HIT, color='#bbbbbb', lw=0.6, zorder=0)
    a.axvline(ID_CUT, color='#52514e', lw=1, ls='--')
    b.axvline(TM_CUT, color='#52514e', lw=1, ls='--')
    a.text(0.01, -np.log10(E_CUT) + 0.12, 'E-value ≤ 10⁻³', fontsize=8, color='#52514e', ha='left', transform=a.get_yaxis_transform())
    b.text(0.01, -np.log10(E_CUT) + 0.12, 'E-value ≤ 10⁻³', fontsize=8, color='#52514e', ha='left', transform=b.get_yaxis_transform())
    a.text(ID_CUT + 0.003, 0.99, 'identity > 0.40', fontsize=8, color='#52514e', rotation=90, va='top', transform=a.get_xaxis_transform())
    b.text(TM_CUT + 0.003, 0.99, 'TM-score > 0.70', fontsize=8, color='#52514e', rotation=90, va='top', transform=b.get_xaxis_transform())
    a.set_xlabel('Sequence identity of best partner (BLOSUM62 local, shorter chain)')
    b.set_xlabel('TM-score of best partner (shorter-chain normalized)')
    a.set_ylabel('−log10 E-value of best partner')
    a.text(0.0, 1.03, 'MMseqs2 E-value and identity (criteria 1 and 2)', transform=a.transAxes, fontsize=9.5, fontweight='bold', color='#444444')
    b.text(0.0, 1.03, 'Foldseek E-value and TM-score (criteria 3 and 4)', transform=b.transAxes, fontsize=9.5, fontweight='bold', color='#444444')
    _panel_label(a, 'a', x=-0.10, y=1.07)
    _panel_label(b, 'b', x=-0.04, y=1.07)
    top = int(np.ceil(max(a.get_ylim()[1], b.get_ylim()[1], 4.4) - 0.3))
    a.set_ylim(NO_HIT - 0.3, top + 0.3)
    ticks = list(range(0, top + 1))
    a.set_yticks([-1] + ticks)
    a.set_yticklabels(['no hit'] + [str(t) for t in ticks])
    a.set_xlim(a.get_xlim()[0], max(a.get_xlim()[1], ID_CUT + 0.02))
    b.set_xlim(b.get_xlim()[0], max(b.get_xlim()[1], TM_CUT + 0.02))
    a.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    return fig


def run_20_split_construction() -> None:
    out_sc = results_dir('split_construction')
    out_rev = results_dir('for_reviewers')

    # 20b: Set-overlap heatmaps
    set_lbl = {
        'train': 'Train', 'val': 'Validation', 'test': 'Test', 'ssym': 'Ssym', 'ptmul': 'PTMUL', 'm1261': 'M1261*', 's461': 'S461',
        'k2369': 'K2369', 'q3421': 'Q3421', 's571': 'S571', 's783': 'S783', 's2648': 'S2648', 's8754': 'S8754',
        'ProteinGym': 'ProteinGym*', 'Domainome': 'Domainome*', 'MGnify': 'MGnify*', 'Rocklin designs': 'Rocklin designs*',
    }
    cuts = {'identity': 0.40, 'tm': 0.70}
    stems = {'identity': 'split_max_identity_heatmap', 'tm': 'split_max_tm_heatmap'}
    titles = {
        'identity': 'Max sequence identity (MMseqs2, normalized by the shorter sequence)',
        'tm': 'Max TM-score (Foldseek, shorter-chain normalized)',
    }
    for kind in ('identity', 'tm'):
        m = pd.read_csv(REFERENCE / f'split_set_overlap_{kind}.csv', index_col=0)
        sets = list(m.index)
        n = len(sets)
        fig, ax = plt.subplots(figsize=(10.4, 9.0))
        v = m.to_numpy(float).copy()
        v[np.triu_indices(n)] = np.nan
        v_mask = np.ma.masked_invalid(v)
        cmap = plt.get_cmap('Reds').copy()
        im = ax.imshow(v_mask, cmap=cmap, vmin=0, vmax=1, aspect='equal')
        for i in range(n):
            for j in range(i):
                x = m.iloc[i, j]
                if np.isfinite(x):
                    ax.text(j, i, f'{x:.2f}', ha='center', va='center', fontsize=7.6, color='white' if x > 0.55 else '#222222')
                else:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc='#e4e4e4', ec='none'))
                    ax.text(j, i, '–', ha='center', va='center', fontsize=7.4, color='#777777')
        for e in np.cumsum([3, 10, 4])[:-1] - 0.5:
            ax.plot([-0.5, e], [e, e], color='black', lw=1.1)
            ax.plot([e, e], [e, n - 0.5], color='black', lw=1.1)
        if kind == 'identity':
            ax.legend(
                handles=[Patch(facecolor='#e4e4e4', edgecolor='#bbbbbb', label='– : no MMseqs2 hit (E > 10)')],
                loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.5,
            )
        ax.set_xlim(-0.5, n - 1.5)
        ax.set_ylim(n - 0.5, 0.5)
        ax.set_xticks(range(n - 1))
        ax.set_yticks(range(1, n))
        ax.set_xticklabels([set_lbl[s] for s in sets[:-1]], rotation=45, ha='right', rotation_mode='anchor', fontsize=9)
        ax.set_yticklabels([set_lbl[s] for s in sets[1:]], fontsize=9)
        for sp_v in ax.spines.values():
            sp_v.set_visible(False)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(titles[kind], fontsize=9.5)
        cb.ax.axhline(cuts[kind], color='black', lw=1.2)
        tks = sorted(set(np.round(np.arange(0, 1.01, 0.2), 2)) | {cuts[kind]})
        cb.set_ticks(tks)
        cb.set_ticklabels([f'{t:.2f}'.rstrip('0').rstrip('.') if t != cuts[kind] else f'{t:.2f} (rule)' for t in tks])
        fig.tight_layout()
        style.save(fig, out_sc / stems[kind])

    # 21b: Holdout filter figure
    out_supp = results_dir('supplementary_figs')
    f_flags = flags()
    sets_hf = [
        ('proteingym', 'ProteinGym\nassays'),
        ('domainome', 'Domainome\ndomains'),
        ('mgnify', 'MGnify\nscaffolds'),
        ('rocklin_denovo', 'Rocklin\ndesigns'),
    ]
    crit = [
        ('f_seq_e', 'MMseqs2 E-value ≤ 1e-3', '#2a78d6'),
        ('f_identity', 'Identity > 0.40', '#7fb3e8'),
        ('f_struct_e', 'Foldseek E-value ≤ 1e-3', '#d35400'),
        ('f_tm', 'Foldseek TM-score > 0.70', '#f0a36b'),
    ]
    hf_rows = []
    for ds_n, _ in sets_hf:
        g = f_flags[f_flags.dataset == ds_n]
        n_tot = len(g)
        r = dict(dataset=ds_n, n=n_tot, flagged=int(g.homologous.sum()), kept=n_tot - int(g.homologous.sum()))
        for c, _, _ in crit:
            r[c] = int(g[c].sum())
            r[c + '_only'] = int((g[c] & (g[[k for k, _, _ in crit]].sum(axis=1) == 1)).sum())
        hf_rows.append(r)
    T_hf = pd.DataFrame(hf_rows)
    extra_supp = out_supp / 'extra_si_figures'
    extra_supp.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(T_hf, extra_supp / 'holdout_filter_counts.csv', index=False)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    x_hf = np.arange(len(sets_hf))
    w_hf = 0.15
    cols_hf = [('homologous', 'Removed (any criterion)', '#333333')] + crit
    for j, (c, lab, col) in enumerate(cols_hf):
        v = [100 * (T_hf.loc[i, 'flagged'] if c == 'homologous' else T_hf.loc[i, c]) / T_hf.loc[i, 'n'] for i in range(len(sets_hf))]
        ax_a.bar(x_hf + (j - 2) * w_hf, v, w_hf, color=col, edgecolor='black', lw=0.6, label=lab, zorder=3)
        for xi, vi in zip(x_hf + (j - 2) * w_hf, v):
            ax_a.text(xi, vi + 0.4, f'{vi:.0f}' if vi >= 1 else f'{vi:.1f}', ha='center', va='bottom', fontsize=7.6, zorder=4)
    ax_a.set_xticks(x_hf)
    ax_a.set_xticklabels([f'{lab}\n(n = {int(T_hf.loc[i, "n"]):,})' for i, (_, lab) in enumerate(sets_hf)], fontsize=9.5)
    ax_a.set_ylabel('% of the benchmark homologous to the training set')
    ax_a.grid(axis='y', color='#dddddd', lw=0.6, zorder=0)
    ax_a.set_ylim(0, 1.3 * ax_a.get_ylim()[1])
    ax_a.legend(fontsize=8.2, frameon=True, facecolor='white', edgecolor='#cccccc', loc='upper left')

    bottom = np.zeros(len(sets_hf))
    for c, lab, col in crit:
        v = np.array([T_hf.loc[i, c + '_only'] for i in range(len(sets_hf))], float)
        share = v / T_hf['flagged'].to_numpy() * 100
        ax_b.bar(x_hf, share, 0.6, bottom=bottom, color=col, edgecolor='black', lw=0.6, label=lab, zorder=3)
        for xi, bi, si in zip(x_hf, bottom, share):
            if si >= 6:
                ax_b.text(xi, bi + si / 2, f'{si:.0f}%', ha='center', va='center', fontsize=8, zorder=4)
        bottom += share
    ax_b.bar(x_hf, 100 - bottom, 0.6, bottom=bottom, color='#bbbbbb', edgecolor='black', lw=0.6, label='two or more criteria', zorder=3)
    for xi, bi, si in zip(x_hf, bottom, 100 - bottom):
        if si >= 6:
            ax_b.text(xi, bi + si / 2, f'{si:.0f}%', ha='center', va='center', fontsize=8, zorder=4)
    ax_b.set_xticks(x_hf)
    ax_b.set_xticklabels([lab for _, lab in sets_hf], fontsize=9.5)
    ax_b.set_ylabel('% of the removed proteins')
    ax_b.set_ylim(0, 100)
    ax_b.legend(fontsize=8.2, frameon=True, facecolor='white', edgecolor='#cccccc', loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3)
    _panel_label(ax_a, 'a', x=-0.10, y=1.04)
    _panel_label(ax_b, 'b', x=-0.12, y=1.04)
    ax_a.set_title('Caught by each criterion', fontsize=10.5, loc='left')
    ax_b.set_title('Caught by one criterion only', fontsize=10.5, loc='left')
    fig.tight_layout()
    style.save(fig, extra_supp / 'holdout_filter')

    # 20: Best cross-set partner scatter (requires homology_pairs.csv)
    pairs_csv = resolve_homology_pairs_csv()
    if pairs_csv is None:
        print('[p10] Skipping split_best_partner: homology_pairs.csv not found')
        return
    pairs = pd.read_csv(pairs_csv)
    pair_ids = set(pairs['a']) | set(pairs['b'])
    for sp_name, pkl_name, out_dir, stem in (
        ('capped', 'splits_oct06_capped.pkl', out_sc, 'split_best_partner_capped'),
        ('hyperopt', 'hyperopt_splits.pkl', out_rev, 'split_best_partner_hyperopt'),
    ):
        pkl_path = DATA_DIR / pkl_name
        if not pkl_path.exists():
            continue
        mem = membership_from_split(pkl_path, pair_ids)
        groups = _groups_of_split(pairs, mem)
        fig = _draw_best_partner(groups)
        style.save(fig, out_dir / stem)
        rows = pd.concat({k: v.reset_index() for k, v in groups.items()}, names=['comparison']).reset_index(level=0)
        atomic_to_csv(rows, out_dir / f'{stem}.csv', index=False, float_format='%.5g')
        if sp_name == 'capped':
            build_supp_figure1(groups=groups)


def build_supp_figure1(groups: dict[str, pd.DataFrame] | None = None) -> Path:
    """Build Supplementary Figure 1 (`00_supplementary_figs/supp_figure1.{png,pdf}`).

    a: Max sequence identity heatmap across datasets (MMseqs2, rule 0.40).
    b: Max structural homology heatmap across datasets (Foldseek TM-score, rule 0.70).
    c: MMseqs2 E-value vs sequence identity for best cross-set partners (criteria 1 & 2).
    d: Foldseek E-value vs TM-score for best cross-set partners (criteria 3 & 4).
    """
    out_supp = results_dir('supplementary_figs')
    out_sc = results_dir('split_construction', create=False)

    if groups is None:
        csv_bp = out_sc / 'split_best_partner_capped.csv'
        if csv_bp.exists():
            df_bp = pd.read_csv(csv_bp)
            groups = {
                lbl: g.set_index('lib') if 'lib' in g.columns else g
                for lbl, g in df_bp.groupby('comparison', sort=False)
            }
        else:
            pairs_csv = resolve_homology_pairs_csv()
            if pairs_csv is None:
                raise FileNotFoundError('Neither split_best_partner_capped.csv nor homology_pairs.csv found')
            pairs = pd.read_csv(pairs_csv)
            pair_ids = set(pairs['a']) | set(pairs['b'])
            mem = membership_from_split(DATA_DIR / 'splits_oct06_capped.pkl', pair_ids)
            groups = _groups_of_split(pairs, mem)

    set_lbl = {
        'train': 'Train', 'val': 'Validation', 'test': 'Test', 'ssym': 'Ssym', 'ptmul': 'PTMUL', 'm1261': 'M1261*', 's461': 'S461',
        'k2369': 'K2369', 'q3421': 'Q3421', 's571': 'S571', 's783': 'S783', 's2648': 'S2648', 's8754': 'S8754',
        'ProteinGym': 'ProteinGym*', 'Domainome': 'Domainome*', 'MGnify': 'MGnify*', 'Rocklin designs': 'Rocklin designs*',
    }
    cuts = {'identity': 0.40, 'tm': 0.70}
    cb_labels = {
        'identity': 'Max sequence identity (MMseqs2, shorter chain)',
        'tm': 'Max TM-score (Foldseek, shorter-chain normalized)',
    }
    hm_titles = {
        'identity': 'Pairwise maximum sequence identity',
        'tm': 'Pairwise maximum structural homology (TM-score)',
    }

    fig = plt.figure(figsize=(16.0, 11.8), facecolor='white')

    # --- Top row: Heatmaps a (sequence identity) & b (TM-score) ---
    gs_top = fig.add_gridspec(1, 2, left=0.075, right=0.955, top=0.945, bottom=0.495, wspace=0.30)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])

    for ax_hm, kind in ((ax_a, 'identity'), (ax_b, 'tm')):
        m = pd.read_csv(REFERENCE / f'split_set_overlap_{kind}.csv', index_col=0)
        sets = list(m.index)
        n = len(sets)
        v = m.to_numpy(float).copy()
        v[np.triu_indices(n)] = np.nan
        v_mask = np.ma.masked_invalid(v)
        cmap = plt.get_cmap('Reds').copy()
        im = ax_hm.imshow(v_mask, cmap=cmap, vmin=0, vmax=1, aspect='equal')
        for i in range(n):
            for j in range(i):
                x_val = m.iloc[i, j]
                if np.isfinite(x_val):
                    ax_hm.text(j, i, f'{x_val:.2f}', ha='center', va='center', fontsize=6.5,
                               color='white' if x_val > 0.55 else '#222222')
                else:
                    ax_hm.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc='#e4e4e4', ec='none'))
                    ax_hm.text(j, i, '–', ha='center', va='center', fontsize=6.4, color='#777777')
        for e in np.cumsum([3, 10, 4])[:-1] - 0.5:
            ax_hm.plot([-0.5, e], [e, e], color='black', lw=1.0)
            ax_hm.plot([e, e], [e, n - 0.5], color='black', lw=1.0)
        if kind == 'identity':
            ax_hm.legend(
                handles=[Patch(facecolor='#e4e4e4', edgecolor='#bbbbbb', label='– : no MMseqs2 hit (E > 10)')],
                loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=7.8,
            )
        ax_hm.set_xlim(-0.5, n - 1.5)
        ax_hm.set_ylim(n - 0.5, 0.5)
        ax_hm.set_xticks(range(n - 1))
        ax_hm.set_yticks(range(1, n))
        ax_hm.set_xticklabels([set_lbl[s] for s in sets[:-1]], rotation=45, ha='right', rotation_mode='anchor', fontsize=8.0)
        ax_hm.set_yticklabels([set_lbl[s] for s in sets[1:]], fontsize=8.0)
        for sp_v in ax_hm.spines.values():
            sp_v.set_visible(False)
        ax_hm.tick_params(length=0)
        ax_hm.set_title(hm_titles[kind], fontsize=10.2, fontweight='bold', loc='left', pad=8)
        cb = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.02)
        cb.set_label(cb_labels[kind], fontsize=8.6)
        cb.ax.tick_params(labelsize=8.0)
        cb.ax.axhline(cuts[kind], color='black', lw=1.2)
        tks = sorted(set(np.round(np.arange(0, 1.01, 0.2), 2)) | {cuts[kind]})
        cb.set_ticks(tks)
        cb.set_ticklabels([f'{t:.2f}'.rstrip('0').rstrip('.') if t != cuts[kind] else f'{t:.2f} (rule)' for t in tks])

    # --- Bottom row: Best cross-set partner scatters c (MMseqs2) & d (Foldseek) ---
    gs_bot = fig.add_gridspec(1, 2, left=0.075, right=0.980, top=0.382, bottom=0.065, wspace=0.14)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1], sharey=ax_c)
    ax_d.tick_params(axis='y', labelleft=False)

    colors = {'val → train': '#2a78d6', 'test → train': '#eb6834', 'train / val → external': '#1baf7a'}
    for label in ('val → train', 'test → train', 'train / val → external'):
        if label not in groups:
            continue
        g = groups[label]
        c = colors[label]
        ys = (-np.log10(g['seq_evalue'].clip(lower=1e-12))).fillna(NO_HIT)
        ax_c.scatter(g['identity'], ys, s=26, c=c, alpha=0.78, edgecolors='white', linewidths=0.6, label=f'{label} (n = {len(g)})')
        h = g.dropna(subset=['struct_evalue'])
        ax_d.scatter(h['tm'], -np.log10(h['struct_evalue'].clip(lower=1e-12)), s=26, c=c, alpha=0.78, edgecolors='white', linewidths=0.6)

    for ax_s in (ax_c, ax_d):
        ax_s.axhline(-np.log10(E_CUT), color='#52514e', lw=1.1, ls='--')
        ax_s.grid(alpha=0.22)
        ax_s.axhline(NO_HIT, color='#bbbbbb', lw=0.6, zorder=0)
        ax_s.spines['top'].set_visible(False)
        ax_s.spines['right'].set_visible(False)
    ax_c.axvline(ID_CUT, color='#52514e', lw=1.1, ls='--')
    ax_d.axvline(TM_CUT, color='#52514e', lw=1.1, ls='--')
    ax_c.text(0.015, -np.log10(E_CUT) + 0.14, 'E-value ≤ 10⁻³', fontsize=8.4, color='#52514e', ha='left', transform=ax_c.get_yaxis_transform())
    ax_d.text(0.015, -np.log10(E_CUT) + 0.14, 'E-value ≤ 10⁻³', fontsize=8.4, color='#52514e', ha='left', transform=ax_d.get_yaxis_transform())
    ax_c.text(ID_CUT + 0.003, 0.98, 'identity > 0.40', fontsize=8.4, color='#52514e', rotation=90, va='top', transform=ax_c.get_xaxis_transform())
    ax_d.text(TM_CUT + 0.003, 0.98, 'TM-score > 0.70', fontsize=8.4, color='#52514e', rotation=90, va='top', transform=ax_d.get_xaxis_transform())
    ax_c.set_xlabel('Sequence identity of best partner (BLOSUM62 local, shorter chain)', fontsize=9.8)
    ax_d.set_xlabel('TM-score of best partner (shorter-chain normalized)', fontsize=9.8)
    ax_c.set_ylabel('−log10 E-value of best partner', fontsize=9.8)
    ax_c.set_title('MMseqs2 E-value and identity (criteria 1 and 2)', fontsize=10.2, fontweight='bold', loc='left', pad=6)
    ax_d.set_title('Foldseek E-value and TM-score (criteria 3 and 4)', fontsize=10.2, fontweight='bold', loc='left', pad=6)

    top = int(np.ceil(max(ax_c.get_ylim()[1], ax_d.get_ylim()[1], 4.4) - 0.3))
    ax_c.set_ylim(NO_HIT - 0.3, top + 0.3)
    ticks = list(range(0, top + 1))
    ax_c.set_yticks([-1] + ticks)
    ax_c.set_yticklabels(['no hit'] + [str(t) for t in ticks], fontsize=8.8)
    ax_c.set_xlim(ax_c.get_xlim()[0], max(ax_c.get_xlim()[1], ID_CUT + 0.02))
    ax_d.set_xlim(ax_d.get_xlim()[0], max(ax_d.get_xlim()[1], TM_CUT + 0.02))
    ax_c.legend(frameon=False, fontsize=8.8, loc='upper left')

    # --- Nature-style sub-figure annotations: a, b, c, d ---
    fig.canvas.draw()
    pa, pb = ax_a.get_position(), ax_b.get_position()
    pc, pd_pos = ax_c.get_position(), ax_d.get_position()
    fig.text(0.012, 0.982, 'a', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(pb.x0 - 0.068, 0.982, 'b', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(0.012, pc.y1 + 0.036, 'c', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(pd_pos.x0 - 0.032, pc.y1 + 0.036, 'd', ha='left', va='top', fontsize=15, fontweight='bold')

    from msr_analysis.paths import atomic_write_text

    note = (
        'Supplementary Figure — Homology-Restricted MegaScale split construction and four-criterion global homology bounds\n'
        '=================================================================================================================\n\n'
        'a, b. Pairwise maximum sequence identity (MMseqs2, -s 7.5 -e 10.0, shorter-chain normalized; rule ≤ 0.40) and structural similarity (Foldseek TM-score, shorter-chain normalized; rule ≤ 0.70) across the Train/Validation/Test splits, 10 external thermostability sets, and 4 held-out benchmarks. Exact shared PDB structure keys across distinct datasets are assigned identity = 1.00 and TM-score = 1.00. Grey cells marked "–" in panel a denote dataset pairs with zero MMseqs2 alignments passing E ≤ 10.0 (all five pairs share zero structures or identical sequences).\n'
        '* Reduced, held-out benchmark sets after removing homologs to Train under the four-part rule: '
        'M1261* (132/133 proteins; 1,260/1,261 mutations — excludes the single homologous protein 1SAN_A, 1 quadruple-mutant row), '
        'ProteinGym* (176/217 assays; 2,367,688/2,465,767 variants), '
        'Domainome* (436/522 domains; 451,569/540,265 variants), '
        'MGnify* (152,680/180,367 scaffolds; 612,406/705,864 scored variants), and '
        'Rocklin designs* (742/1,000 designs; 109,581/149,119 scored variants).\n'
        'c, d. Best cross-set partner for every domain in the Homology-Restricted split (val → train, test → train, and train/val → external); every domain lies strictly inside all four global homology thresholds (MMseqs2 E-value > 10⁻³, identity ≤ 0.40, Foldseek E-value > 10⁻³, and TM-score ≤ 0.70).\n'
    )
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(ann_dir / 'supp_figure1.txt', note)

    out_path = out_supp / 'supp_figure1'
    style.save(fig, out_path)
    return out_path


def build_supp_mega_splits_best_partner() -> Path:
    """Build Supplementary Figure (`00_supplementary_figs/_mega_splits_best_partner.{png,pdf}`).

    Style-matched 2-panel (a, b) counterpart to Supplementary Figure 1 panels c & d, evaluated on
    the published `mega_splits` split to show extensive sequence and/or structure similarity
    threshold violations across val->train, test->train, and train/val->external pairs.
    """
    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)

    pairs_csv = resolve_homology_pairs_csv()
    if pairs_csv is None:
        raise FileNotFoundError('homology_pairs.csv not found')
    mega_pkl = DATA_DIR / 'mega_splits.pkl'
    if not mega_pkl.exists():
        raise FileNotFoundError(f'mega_splits.pkl not found at {mega_pkl}')

    pairs = pd.read_csv(pairs_csv)
    pair_ids = set(pairs['a']) | set(pairs['b'])
    mem = membership_from_split(mega_pkl, pair_ids)
    groups = _groups_of_split(pairs, mem)

    # Export per-domain source data (gitignored)
    rows = pd.concat({k: v.reset_index() for k, v in groups.items()}, names=['comparison']).reset_index(level=0)
    rows['violates_seq_e'] = rows['seq_evalue'] <= E_CUT
    rows['violates_id'] = rows['identity'] > ID_CUT
    rows['violates_struct_e'] = rows['struct_evalue'] <= E_CUT
    rows['violates_tm'] = rows['tm'] > TM_CUT
    rows['violates_seq_any'] = rows['violates_seq_e'] | rows['violates_id']
    rows['violates_struct_any'] = rows['violates_struct_e'] | rows['violates_tm']
    rows['violates_any_4'] = rows['violates_seq_any'] | rows['violates_struct_any']
    atomic_to_csv(rows, src_dir / '_mega_splits_best_partner_sourcedata.csv', index=False, float_format='%.5g')

    fig = plt.figure(figsize=(15.4, 4.9), facecolor='white')
    gs = fig.add_gridspec(1, 2, left=0.068, right=0.985, top=0.89, bottom=0.12, wspace=0.11)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ax_b.tick_params(axis='y', labelleft=False)

    colors = {'val → train': '#2a78d6', 'test → train': '#eb6834', 'train / val → external': '#1baf7a'}
    # Draw larger external cohort first so val->train and test->train points remain clearly visible on top
    draw_order = ('train / val → external', 'val → train', 'test → train')
    legend_order = ('val → train', 'test → train', 'train / val → external')
    z_map = {'train / val → external': 3, 'val → train': 4, 'test → train': 5}

    e_cap = 1e-12
    y_cap = int(round(-np.log10(e_cap)))  # 12
    e_cut_y = -np.log10(E_CUT)            # 3.0

    handles_a: dict[str, object] = {}
    handles_b: dict[str, object] = {}
    any_counts: dict[str, tuple[int, int]] = {}
    for label in draw_order:
        if label not in groups:
            continue
        g = groups[label]
        c = colors[label]
        n_tot = len(g)
        n_seq_ex = int(((g['seq_evalue'] <= E_CUT) | (g['identity'] > ID_CUT)).sum())
        n_str_ex = int(((g['struct_evalue'] <= E_CUT) | (g['tm'] > TM_CUT)).sum())
        n_any_ex = int((
            (g['seq_evalue'] <= E_CUT) | (g['identity'] > ID_CUT)
            | (g['struct_evalue'] <= E_CUT) | (g['tm'] > TM_CUT)
        ).sum())
        any_counts[label] = (n_any_ex, n_tot)

        ys = (-np.log10(g['seq_evalue'].clip(lower=e_cap))).fillna(NO_HIT)
        sc_a = ax_a.scatter(
            g['identity'], ys, s=28, c=c, alpha=0.80,
            edgecolors='white', linewidths=0.6, zorder=z_map[label],
            label=f'{label} (n = {n_tot}; {n_seq_ex} exceed)',
        )
        handles_a[label] = sc_a

        h = g.dropna(subset=['struct_evalue'])
        yt = -np.log10(h['struct_evalue'].clip(lower=e_cap))
        sc_b = ax_b.scatter(
            h['tm'], yt, s=28, c=c, alpha=0.80,
            edgecolors='white', linewidths=0.6, zorder=z_map[label],
            label=f'{label} (n = {len(h)}; {n_str_ex} exceed)',
        )
        handles_b[label] = sc_b

    # Axis ranges
    all_id = pd.concat([g['identity'] for g in groups.values()]).dropna()
    all_tm = pd.concat([g['tm'] for g in groups.values()]).dropna()
    xlim_a = (max(0.15, float(all_id.min()) - 0.03), 1.03)
    xlim_b = (max(0.28, float(all_tm.min()) - 0.03), 1.02)
    ylim = (NO_HIT - 0.45, y_cap + 0.65)
    ax_a.set_xlim(*xlim_a)
    ax_b.set_xlim(*xlim_b)
    ax_a.set_ylim(*ylim)

    # Subtle pink shading on threshold-violating L-shaped regions (E <= 1e-3 OR identity > 0.40 / TM > 0.70)
    for ax_s, xcut, xlim_s in ((ax_a, ID_CUT, xlim_a), (ax_b, TM_CUT, xlim_b)):
        ax_s.axhspan(e_cut_y, ylim[1], color='#c0392b', alpha=0.055, lw=0, zorder=0)
        ax_s.add_patch(plt.Rectangle(
            (xcut, ylim[0]), xlim_s[1] - xcut, e_cut_y - ylim[0],
            fc='#c0392b', alpha=0.055, ec='none', zorder=0,
        ))
        ax_s.axhline(e_cut_y, color='#52514e', lw=1.1, ls='--', zorder=2)
        ax_s.axvline(xcut, color='#52514e', lw=1.1, ls='--', zorder=2)
        ax_s.axhline(NO_HIT, color='#bbbbbb', lw=0.6, zorder=1)
        ax_s.grid(alpha=0.22, zorder=0)
        ax_s.spines['top'].set_visible(False)
        ax_s.spines['right'].set_visible(False)

    ax_a.text(0.015, e_cut_y + 0.18, 'E-value ≤ 10⁻³', fontsize=8.6, color='#52514e', ha='left', transform=ax_a.get_yaxis_transform(), zorder=6)
    ax_b.text(0.015, e_cut_y + 0.18, 'E-value ≤ 10⁻³', fontsize=8.6, color='#52514e', ha='left', transform=ax_b.get_yaxis_transform(), zorder=6)
    ax_a.text(ID_CUT + 0.009, 0.985, 'identity > 0.40', fontsize=8.6, color='#52514e', rotation=90, va='top', ha='left', transform=ax_a.get_xaxis_transform(), zorder=6)
    ax_b.text(TM_CUT + 0.007, 0.985, 'TM-score > 0.70', fontsize=8.6, color='#52514e', rotation=90, va='top', ha='left', transform=ax_b.get_xaxis_transform(), zorder=6)

    ax_a.set_xlabel('Sequence identity of best partner (BLOSUM62 local, shorter chain)', fontsize=10.0)
    ax_b.set_xlabel('TM-score of best partner (shorter-chain normalised)', fontsize=10.0)
    ax_a.set_ylabel('−log10 E-value of best partner', fontsize=10.0)
    ax_a.set_title('MMseqs2 E-value and identity (criteria 1 and 2)', fontsize=10.4, fontweight='bold', loc='left', pad=7)
    ax_b.set_title('Foldseek E-value and TM-score (criteria 3 and 4)', fontsize=10.4, fontweight='bold', loc='left', pad=7)

    ticks = [0, 2, 4, 6, 8, 10, 12]
    ax_a.set_yticks([NO_HIT] + ticks)
    ax_a.set_yticklabels(['no hit', '0', '2', '4', '6', '8', '10', '≥12'], fontsize=9.0)
    ax_a.tick_params(axis='x', labelsize=9.0)
    ax_b.tick_params(axis='x', labelsize=9.0)

    ax_a.legend(
        handles=[handles_a[k] for k in legend_order if k in handles_a],
        frameon=True, facecolor='white', framealpha=0.92, edgecolor='#cccccc',
        fontsize=8.6, loc='center right', bbox_to_anchor=(0.985, 0.56),
    )
    ax_b.legend(
        handles=[handles_b[k] for k in legend_order if k in handles_b],
        frameon=True, facecolor='white', framealpha=0.92, edgecolor='#cccccc',
        fontsize=8.6, loc='upper left',
    )

    fig.canvas.draw()
    pa, pb = ax_a.get_position(), ax_b.get_position()
    fig.text(0.012, pa.y1 + 0.072, 'a', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(pb.x0 - 0.032, pa.y1 + 0.072, 'b', ha='left', va='top', fontsize=15, fontweight='bold')

    from msr_analysis.paths import atomic_write_text

    v_cnt, v_tot = any_counts['val → train']
    t_cnt, t_tot = any_counts['test → train']
    e_cnt, e_tot = any_counts['train / val → external']
    note = (
        'Supplementary Figure — Published mega_splits cross-set sequence and structural similarity\n'
        '=========================================================================================\n\n'
        'Published mega_splits cross-set similarity evaluated under the four Homology-Restricted split criteria (compare Supplementary Fig. S1c, d [fig:si_split_construction]).\n'
        'a, b. Best cross-set partner for every mega_splits domain (val → train, test → train, and train/val → external); shaded region marks pairs exceeding the sequence or structural holdout thresholds '
        '(MMseqs2 E-value ≤ 10⁻³, BLOSUM62 local identity > 0.40, Foldseek E-value ≤ 10⁻³, or TM-score > 0.70; E-values ≤ 10⁻¹² are capped at ≥12 for display).\n'
        f'Across all four criteria combined, {v_cnt}/{v_tot} ({100 * v_cnt / v_tot:.0f}%) val → train, {t_cnt}/{t_tot} ({100 * t_cnt / t_tot:.0f}%) test → train, '
        f'and {e_cnt}/{e_tot} ({100 * e_cnt / e_tot:.0f}%) train/val → external domains violate at least one similarity threshold.\n'
    )
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(ann_dir / '_mega_splits_best_partner.txt', note)

    out_path = out_supp / '_mega_splits_best_partner'
    style.save(fig, out_path)
    return out_path


# ----------------------------------------------------------------------------------------------
# Part 3: mega_splits provenance + New High-Impact Composite Figure #4 (mega_clean_vs_homologous_test)
# ----------------------------------------------------------------------------------------------
def _domain_kind(c: str) -> str:
    if re.match(r'^[0-9][A-Za-z0-9]{3}$', c):
        return 'natural'
    if 'TrROS_Hall' in c:
        return 'de novo (trRosetta hallucination)'
    if re.match(r'^(v2_)?(HHH|HEEH|EHEE|EEHEE|EHE|HEE)', c):
        return 'de novo (Rocklin design)'
    return 'other (redesign of a natural domain)' if c.startswith('v2_') else 'other'


def run_mega_clean_vs_homologous(B: int) -> None:
    out_sc = results_dir('split_construction')
    out_prov = results_dir('mega_provenance')

    mega_pkl = DATA_DIR / 'mega_splits.pkl'
    cap_pkl = DATA_DIR / 'splits_oct06_capped.pkl'
    if not mega_pkl.exists() or not cap_pkl.exists():
        print('[p10] Skipping mega_clean_vs_homologous: split pickle missing')
        return

    with open(mega_pkl, 'rb') as fh:
        sp_mega = pickle.load(fh)
    with open(cap_pkl, 'rb') as fh:
        sp_cap = pickle.load(fh)
    parts_mega = {k: {_strip_pdb(x) for x in sp_mega[k]} for k in INTERNAL}
    parts_cap = {k: {_strip_pdb(x) for x in sp_cap[k]} for k in INTERNAL}

    # Provenance CSVs: md5 & test composition
    atomic_to_csv(
        pd.DataFrame([
            dict(file='repo/data/mega_splits.pkl', md5=hashlib.md5(mega_pkl.read_bytes()).hexdigest()),
            dict(file='repo/data/splits_oct06_capped.pkl', md5=hashlib.md5(cap_pkl.read_bytes()).hexdigest()),
        ]),
        out_prov / 'split_file_md5.csv', index=False,
    )
    comp_rows = []
    for nm, ps, ds_tag in (('mega_splits', parts_mega, 'mega'), ('capped', parts_cap, 'capped')):
        task_f = TASKS / f'tsuboyama_{ds_tag}_test.csv.gz'
        if not task_f.exists():
            continue
        t = pd.read_csv(task_f, low_memory=False)
        t['n'] = t.mut_type.astype(str).str.count(':') + 1
        k_cnt = pd.Series([_domain_kind(c) for c in t.code_wt.unique()]).value_counts()
        comp_rows.append(dict(
            split=nm, train_libs=len(ps['train']), val_libs=len(ps['val']),
            test_libs=t.code_wt.nunique(), test_backbones=t.code.nunique(),
            rows=len(t), measured=int((t.cens == 0).sum()),
            singles=int((t.n == 1).sum()), doubles=int((t.n == 2).sum()),
            **{f'test_{a}': int(b) for a, b in k_cnt.items()},
        ))
    if comp_rows:
        atomic_to_csv(pd.DataFrame(comp_rows), out_prov / 'test_composition.csv', index=False)

    pairs_csv = resolve_homology_pairs_csv()
    if pairs_csv is None:
        print('[p10] Skipping mega_clean_vs_homologous figure: homology_pairs.csv not found')
        return
    P_hom = pd.read_csv(pairs_csv)
    fr_raw = load_frame('tsuboyama_mega_test')
    fr = Frame(fr_raw.name, fr_raw.spine, dict(fr_raw.preds), dict(fr_raw.notes))
    sp = fr.spine
    test_libs = sorted(sp.loc[sp['use'], 'group'].astype(str).unique())

    # Identify best train partner in mega_splits['train'] for each of the 28 mega_splits test domains
    train_set = parts_mega['train']
    both = pd.concat([
        P_hom[P_hom['a'].isin(test_libs) & P_hom['b'].isin(train_set)].rename(columns={'a': 'lib', 'b': 'partner'}),
        P_hom[P_hom['b'].isin(test_libs) & P_hom['a'].isin(train_set)].rename(columns={'b': 'lib', 'a': 'partner'}),
    ], ignore_index=True)

    dom_meta = []
    for lib in test_libs:
        sub = both[both['lib'] == lib]
        seq_e = float(sub['seq_evalue'].min()) if len(sub) and sub['seq_evalue'].notna().any() else np.nan
        ident = float(sub['identity'].max()) if len(sub) and sub['identity'].notna().any() else 0.0
        str_e = float(sub['struct_evalue'].min()) if len(sub) and sub['struct_evalue'].notna().any() else np.nan
        tm = float(sub['struct_tm_max'].max()) if len(sub) and sub['struct_tm_max'].notna().any() else 0.0
        is_hom = bool(
            (np.isfinite(seq_e) and seq_e <= E_CUT)
            or (np.isfinite(str_e) and str_e <= E_CUT)
            or (ident > ID_CUT)
            or (tm > TM_CUT)
        )
        dom_meta.append(dict(
            library=lib, stratum='homologous' if is_hom else 'clean',
            kind=_domain_kind(lib), in_capped_train=(lib in parts_cap['train']),
            best_train_identity=ident, best_train_tm=tm,
            min_seq_evalue=seq_e, min_struct_evalue=str_e,
        ))
    meta_df = pd.DataFrame(dom_meta)
    atomic_to_csv(meta_df, out_prov / 'mega_test_domain_homology.csv', index=False, float_format='%.5g')

    clean_libs = sorted(meta_df.loc[meta_df.stratum == 'clean', 'library'])
    hom_libs = sorted(meta_df.loc[meta_df.stratum == 'homologous', 'library'])

    # Build composite keys on mega_splits test frame
    n1 = (sp['n_mut'] == 1).to_numpy()
    model_specs = [
        ('ESM-MSR', 'msrp0:wt', 'msrp0:comb', 'msrp0:epi', MODELS['msrp0:comb']['color'], False),
        ('Mutate Everything', 'me1', 'me2', 'me2:epi', MODELS['me2']['color'], False),
        ('ThermoMPNN (retrain)', 'tmpnn', 'tmpnnd', 'tmpnnd:epi', MODELS['tmpnnd']['color'], False),
        ('ThermoMPNN (published)', 'tmpnnpub', 'tmpnndpub', 'tmpnndpub:epi', MODELS['tmpnnpub']['color'], True),
        ('SPURS (retrain)', 'spursu', 'spursum', 'spursum:epi', MODELS['spurs']['color'], False),
        ('SPURS (published, n=1)', 'spurspub', 'spurspubm', 'spurspubm:epi', MODELS['spurspub']['color'], True),
    ]
    active_models = []
    for label, ks, kd, ke, col, hatched in model_specs:
        if ks in fr.preds and kd in fr.preds:
            ck = f'{ks}|{kd}'
            fr.preds[ck] = np.where(n1[None, :], fr.preds[ks], fr.preds[kd])
            active_models.append((label, ck, ke if ke in fr.preds else None, col, hatched))

    # Per-domain Spearman on all variants & epistasis dddG on doubles
    y_all = sp['y'].to_numpy()
    y_epi = sp['dddG_ML'].to_numpy()
    use_all = sp['use'].to_numpy() & np.isfinite(y_all)
    use_epi = sp['use'].to_numpy() & (sp['n_mut'].to_numpy() == 2) & np.isfinite(y_epi)
    grp = sp['group'].astype(str).to_numpy()

    def eval_stratum(libs_sub: list[str], key: str, mask: np.ndarray, y_vec: np.ndarray, seed_rng: int) -> tuple[float, float, float, np.ndarray, int]:
        arr = np.atleast_2d(fr.preds[key])
        n_s = arr.shape[0]
        V = np.full((len(libs_sub), n_s), np.nan, dtype=float)
        for idx_l, lib in enumerate(libs_sub):
            m = mask & (grp == lib) & np.isfinite(arr).all(axis=0)
            if m.sum() >= 10:
                rhos = [float(spearmanr(arr[s, m], y_vec[m])[0]) for s in range(n_s)]
                if all(np.isfinite(rhos)):
                    V[idx_l, :] = rhos
        n_d = int(np.isfinite(V).any(axis=1).sum())
        counts, seed_w = make_domain_seed_draws(len(libs_sub), B=B, seed=seed_rng, seed_counts=(2, 3))
        pt, reps = boot_domain_seeds(V, B=B, counts=counts, seed_weights=seed_w)
        lo, hi = np.nanquantile(reps, [0.025, 0.975])
        return pt, float(lo), float(hi), reps, n_d

    stat_rows = []
    reps_cache = {}
    for task_name, mask, y_vec, key_idx in (
        ('all_variants', use_all, y_all, 1),
        ('doubles_epistasis', use_epi, y_epi, 2),
    ):
        for strat_name, libs_s in (('all_28', test_libs), ('homologous_16', hom_libs), ('clean_12', clean_libs)):
            for m_info in active_models:
                m_label, ck, ke, _col, _ht = m_info
                key = ck if key_idx == 1 else ke
                if key is None:
                    continue
                pt, lo, hi, reps, n_d = eval_stratum(libs_s, key, mask, y_vec, seed_rng=19)
                reps_cache[(task_name, strat_name, m_label)] = reps
                stat_rows.append(dict(task=task_name, stratum=strat_name, model=m_label, key=key,
                                      rho=pt, lo=lo, hi=hi, n_domains=n_d))

    # Paired inflation delta (homologous - clean) & paired gap vs ESM-MSR on clean_12
    stat_df = pd.DataFrame(stat_rows)
    for idx_r, r in stat_df.iterrows():
        ref_r = reps_cache.get((r['task'], r['stratum'], 'ESM-MSR'))
        cur_r = reps_cache.get((r['task'], r['stratum'], r['model']))
        if ref_r is not None and cur_r is not None and r['model'] != 'ESM-MSR':
            stat_df.loc[idx_r, 'p_vs_esm_msr'] = boot_pvalue(ref_r - cur_r, null=0.0)
        else:
            stat_df.loc[idx_r, 'p_vs_esm_msr'] = np.nan

    atomic_to_csv(stat_df, out_sc / 'mega_clean_vs_homologous_test.csv', index=False, float_format='%.4f')

    # Build 3-panel composite figure: mega_clean_vs_homologous_test.{png,pdf}
    fig = plt.figure(figsize=(16.4, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.35, 1.25])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a: 28 mega_splits test domains best train partner (Identity vs TM-score)
    for strat, col, mk, lbl in (
        ('clean', '#1baf7a', 'o', f'Homology-clean test domains (n = {len(clean_libs)})'),
        ('homologous', '#d62728', 's', f'Train-homologous test domains (n = {len(hom_libs)})'),
    ):
        sub = meta_df[meta_df.stratum == strat]
        ax_a.scatter(sub['best_train_identity'], sub['best_train_tm'], s=44, c=col, marker=mk,
                     alpha=0.88, edgecolors='black', linewidths=0.6, label=lbl, zorder=4)
    ax_a.axvline(ID_CUT, color='#52514e', ls='--', lw=1.1, zorder=2)
    ax_a.axhline(TM_CUT, color='#52514e', ls='--', lw=1.1, zorder=2)
    ax_a.axvspan(ID_CUT, 1.02, color='#fdecea', alpha=0.45, zorder=0)
    ax_a.axhspan(TM_CUT, 1.02, color='#fdecea', alpha=0.45, zorder=0)
    ax_a.text(ID_CUT + 0.015, 0.35, 'id > 0.40', fontsize=7.8, color='#52514e', rotation=90, va='center')
    ax_a.text(0.03, TM_CUT + 0.02, 'TM > 0.70', fontsize=7.8, color='#52514e')
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(0.0, 1.02)
    ax_a.set_xlabel('Max sequence identity to mega_splits train')
    ax_a.set_ylabel('Max Foldseek TM-score to mega_splits train')
    ax_a.legend(loc='lower right', fontsize=7.6, frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95)
    ax_a.grid(color=style.GRID, lw=0.6, zorder=0)
    _panel_label(ax_a, 'a', x=-0.12, y=1.04)

    # Panel b: Per-domain Spearman on all variants (Homologous 16 vs Clean 12)
    models_b = [m[0] for m in active_models]
    cols_b = {m[0]: m[3] for m in active_models}
    yb = np.arange(len(models_b))
    h_bar = 0.34
    sub_all = stat_df[stat_df.task == 'all_variants']
    for j, (st_key, st_lbl, alpha_v, hatch_v) in enumerate((
        ('homologous_16', f'Train-homologous ({len(hom_libs)} domains)', 0.48, '////'),
        ('clean_12', f'Homology-clean ({len(clean_libs)} domains)', 0.94, None),
    )):
        s_df = sub_all[sub_all.stratum == st_key].set_index('model').reindex(models_b)
        offs = yb + (j - 0.5) * h_bar
        vals = s_df['rho'].to_numpy(float)
        los = s_df['lo'].to_numpy(float)
        his = s_df['hi'].to_numpy(float)
        for i_m, m_lbl in enumerate(models_b):
            c_m = cols_b[m_lbl]
            ax_b.barh(offs[i_m], vals[i_m], h_bar, color=c_m, alpha=alpha_v,
                      edgecolor=c_m if hatch_v else 'black', hatch=hatch_v, lw=0.7, zorder=3)
            ax_b.errorbar(vals[i_m], offs[i_m], xerr=[[max(vals[i_m] - los[i_m], 0)], [max(his[i_m] - vals[i_m], 0)]],
                          fmt='none', ecolor='#222222', elinewidth=1.0, capsize=2.0, zorder=5)
            ax_b.text(max(his[i_m], vals[i_m]) + 0.008, offs[i_m], f'{vals[i_m]:.3f}', va='center', fontsize=7.1,
                      fontweight='bold' if (st_key == 'clean_12' and m_lbl == 'ESM-MSR') else 'normal')
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(models_b, fontsize=8.2)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.45, 0.96)
    ax_b.set_xlabel("Mean per-domain Spearman's ρ (all variants)")
    ax_b.grid(axis='x', color=style.GRID, lw=0.6, zorder=0)
    _panel_label(ax_b, 'b', x=-0.06, y=1.04)

    # Panel c: Epistasis dddG Spearman on doubles (Homologous vs Clean)
    sub_epi = stat_df[stat_df.task == 'doubles_epistasis']
    models_c = [m[0] for m in active_models if m[2] is not None]
    yc = np.arange(len(models_c))
    for j, (st_key, alpha_v, hatch_v) in enumerate((
        ('homologous_16', 0.48, '////'),
        ('clean_12', 0.94, None),
    )):
        s_df = sub_epi[sub_epi.stratum == st_key].set_index('model').reindex(models_c)
        offs = yc + (j - 0.5) * h_bar
        vals = s_df['rho'].to_numpy(float)
        los = s_df['lo'].to_numpy(float)
        his = s_df['hi'].to_numpy(float)
        for i_m, m_lbl in enumerate(models_c):
            c_m = cols_b[m_lbl]
            ax_c.barh(offs[i_m], vals[i_m], h_bar, color=c_m, alpha=alpha_v,
                      edgecolor=c_m if hatch_v else 'black', hatch=hatch_v, lw=0.7, zorder=3)
            ax_c.errorbar(vals[i_m], offs[i_m], xerr=[[max(vals[i_m] - los[i_m], 0)], [max(his[i_m] - vals[i_m], 0)]],
                          fmt='none', ecolor='#222222', elinewidth=1.0, capsize=2.0, zorder=5)
            ax_c.text(max(his[i_m], vals[i_m], 0.0) + 0.010, offs[i_m], f'{vals[i_m]:.3f}', va='center', fontsize=7.1,
                      fontweight='bold' if (st_key == 'clean_12' and m_lbl == 'ESM-MSR') else 'normal')
    ax_c.axvline(0.0, color='#666666', lw=0.8, ls=':')
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([] if models_c == models_b else models_c, fontsize=8.2)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.10, 0.72)
    ax_c.set_xlabel("Mean per-domain Spearman's ρ (double-mutant δΔΔG)")
    ax_c.grid(axis='x', color=style.GRID, lw=0.6, zorder=0)
    n_hom_epi = int(sub_epi[sub_epi.stratum == 'homologous_16']['n_domains'].max())
    n_cln_epi = int(sub_epi[sub_epi.stratum == 'clean_12']['n_domains'].max())
    _panel_label(ax_c, 'c', x=-0.04, y=1.04)

    fig.legend(
        handles=[
            Patch(fc='#888888', ec='#666666', alpha=0.48, hatch='////', label=f'Train-homologous test domains ({len(hom_libs)} all-variant / {n_hom_epi} epistasis)'),
            Patch(fc='#888888', ec='black', alpha=0.94, label=f'Homology-clean test domains ({len(clean_libs)} all-variant / {n_cln_epi} epistasis)'),
        ],
        loc='upper center', bbox_to_anchor=(0.66, 0.995), ncol=2, fontsize=8.2,
        frameon=True, facecolor='white', edgecolor='#cccccc',
    )
    from msr_analysis.paths import atomic_write_text

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    style.save(fig, out_sc / 'mega_clean_vs_homologous_test')
    ann_dir = results_dir('supplementary_figs') / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / 'mega_clean_vs_homologous_test.txt',
        'Supplementary Figure — Canonical MegaScale (mega_splits) Test Domains: Homologous vs. Homology-Clean Strata\n'
        '======================================================================================================\n\n'
        f'Panel a: Closest Canonical MegaScale training partner for each of the {len(test_libs)} test domains '
        f'(max BLOSUM62 local sequence identity vs. max Foldseek shorter-chain TM-score), separating {len(clean_libs)} '
        f'homology-clean (green circles) from {len(hom_libs)} train-homologous (red squares) domains under the four-part '
        f'holdout rule (MMseqs2 E <= 1e-3, identity > 0.40, Foldseek E <= 1e-3, or TM-score > 0.70).\n'
        f'Panel b: Mean per-domain Spearman\'s rho across all test variants stratified into {len(hom_libs)} train-homologous '
        f'(hatched) vs. {len(clean_libs)} homology-clean (solid) domains.\n'
        f'Panel c: Mean per-domain raw epistasis (dddG) Spearman\'s rho on double mutants across the {n_hom_epi} '
        f'train-homologous (hatched) vs. {n_cln_epi} homology-clean (solid) double-mutant domains.\n\n'
        'Plotted models: 3-seed Canonical MegaScale (mega_splits) retrains (ESM-MSR, Mutate Everything, ThermoMPNN, '
        'and SPURS using its paper-specified trained structural adapter), alongside the published ThermoMPNN '
        '(n = 3 ensemble members) and published SPURS (n = 1 released checkpoint) shown in lighter tint for reference. '
        f'Whiskers: 95% joint domain × seed bootstrap CIs (B = {B:,}).\n',
    )


def build_supp_table2() -> tuple[Path, Path, Path]:
    """Build Supplementary Table 2 (`00_supplementary_figs/supp_table2.md`,
    `supp_table2a_inventories.{png,pdf}`, and `supp_table2b_overlap_matrix.{png,pdf}`).
    """
    import textwrap
    from msr_analysis.paths import atomic_write_text

    out_supp = results_dir('supplementary_figs')
    inv_df = pd.read_csv(REFERENCE / 'leak_audit_inventories.csv').fillna('')
    mat_df = pd.read_csv(REFERENCE / 'leak_audit_matrix.csv').fillna('')

    # --- Table 2a: Training-set provenance & audit inventories ---
    inv_keep = [
        'esm_msr_capped', 'corpus', 'rosetta_beta_nov16', 'geoddg_s8754',
        'geofitness_dms', 'esm3dg_mgnify', 'esmtherm', 'ifum', 'ddgemb_s2450', 'ddmut',
    ]
    inv_sub = inv_df[inv_df['inventory'].isin(inv_keep)].copy()
    inv_sub['_ord'] = inv_sub['inventory'].map({k: i for i, k in enumerate(inv_keep)})
    inv_sub = inv_sub.sort_values('_ord').drop(columns=['_ord'])

    # --- Table 2b: Model x Benchmark leakage audit matrix (one canonical row per training inventory) ---
    model_rows = [
        ('ESM-MSR & capped retrains*', 'ESM-MSR (devel)'),
        ('Zero-shot (ESM3 / ProteinMPNN / ProSST)', 'ProteinMPNN'),
        ('Rosetta (beta_nov16_cart)', 'Rosetta'),
        ('GeoDDG-3D', 'GeoDDG-3D'),
        ('ESM3ΔG', 'ESM3dG'),
        ('ESMtherm', 'ESMtherm'),
        ('IFUM', 'IFUM (WT backbone)'),
        ('DDGemb', 'DDGemb'),
        ('DDMut', 'DDMut'),
    ]
    ds_cols = [
        ('ssym', 'Ssym'),
        ('s461', 'S461'),
        ('s669', 'S669'),
        ('k2369', 'K2369'),
        ('s783', 'S783'),
        ('s2648', 'S2648'),
        ('q3421', 'Q3421'),
        ('s8754', 'S8754'),
        ('s571', 'S571'),
        ('ptmul', 'PTMUL'),
        ('m1261', 'M1261'),
        ('tsu_capped_val', 'Mega\nVal'),
        ('tsu_capped_test', 'Mega\nTest'),
        ('domainome', 'Domainome\n(unfilt.)'),
        ('PG avg', 'ProteinGym\n(unfilt.)'),
    ]

    # Build lookup (model, dataset) -> (code, sup)
    lu: dict[tuple[str, str], tuple[str, str]] = {}
    for r in mat_df.itertuples():
        key = (str(r.model), str(r.dataset))
        if key not in lu:
            lu[key] = (str(r.code).strip() or '–', str(r.sup).strip())
        # Also handle DDMut [partial] fallback for s461 / s669
        if str(r.model) == 'DDMut [partial]':
            lu.setdefault(('DDMut', str(r.dataset)), (str(r.code).strip() or '–', str(r.sup).strip()))

    mat_cells = []
    mat_sups = []
    for disp_m, raw_m in model_rows:
        row_c = [disp_m]
        row_s = ['']
        for ds_k, _ds_lbl in ds_cols:
            c_txt, s_txt = lu.get((raw_m, ds_k), ('–', ''))
            row_c.append(c_txt)
            row_s.append(s_txt)
        mat_cells.append(row_c)
        mat_sups.append(row_s)

    # --- Write Markdown (supp_table2.md) ---
    md_lines = [
        '# Supplementary Table 2 — Training-Set Provenance and Leakage Audit',
        '',
        '## Supplementary Table 2a: Model Training-Set Inventories and Provenance',
        '',
        '| Inventory | Description | Provenance | Evidence |',
        '|---|---|---|---|',
    ]
    for r in inv_sub.itertuples():
        desc = str(r.description).replace('|', '\\|')
        prov = str(r.provenance).replace('|', '\\|')
        ev = str(r.evidence).replace('|', '\\|')
        md_lines.append(f'| `{r.inventory}` | {desc} | {prov} | {ev} |')

    md_lines += [
        '',
        '## Supplementary Table 2b: Model × Benchmark Training-Overlap Matrix',
        '',
        '| Model / Training Inventory | ' + ' | '.join(lbl.replace('\n', ' ') for _, lbl in ds_cols) + ' |',
        '|---|' + '|'.join(['---'] * len(ds_cols)) + '|',
    ]
    for row_c in mat_cells:
        md_lines.append('| ' + ' | '.join(row_c) + ' |')

    legend_text = (
        '* `ESM-MSR & capped retrains` covers ESM-MSR, Mutate Everything, ThermoMPNN, and SPURS retrained on the Homology-Restricted MegaScale split (`splits_oct06_capped.pkl`). '
        'Note that all held-out evaluations of Domainome (436/522 domains) and ProteinGym (176/217 assays) in the main text remove homologs to Train under the four-part rule; '
        'this table audits the full unfiltered benchmarks for completeness.\n'
        '**Overlap tier codes** (fraction of benchmark rows affected, e.g. `M.91` = 91%, `M1` = 100%): '
        '`M` = exact mutation in training set (`#` = test set equals training set); '
        '`m` = constituent single mutation of a multi-mutant in training set; '
        '`P` = same protein (≥95% identity over ≥90% coverage); '
        '`H` = close homolog (MMseqs2 E ≤ 1e-3 or Foldseek qTM > 0.70 over ≥50% coverage); '
        '`h` = distant homolog (E ≤ 1e-2 or identity ≥ 30% over ≥30% coverage); '
        '`V` = validation/calibration overlap; `–` = no detected overlap.'
    )
    md_lines += ['', legend_text, '']
    md_path = out_supp / 'supp_table2.md'
    atomic_write_text(md_path, '\n'.join(md_lines))

    # --- Render Image 2a: Inventories table ---
    headers_a = ['Inventory', 'Description', 'Provenance', 'Evidence']
    col_w_a = [0.16, 0.44, 0.27, 0.13]
    wrap_a = [20, 62, 36, 18]
    rows_a_wrapped = []
    row_lines_a = []
    for r in inv_sub.itertuples():
        vals = [str(r.inventory), str(r.description), str(r.provenance), str(r.evidence)]
        wvals = ['\n'.join(textwrap.wrap(v, width=w)) if v else '' for v, w in zip(vals, wrap_a)]
        rows_a_wrapped.append(wvals)
        row_lines_a.append(max(v.count('\n') + 1 for v in wvals))

    total_h_a = 1.1 + 0.28 * sum(max(1.3, n_l * 0.90) for n_l in row_lines_a)
    fig_a, ax_a = plt.subplots(figsize=(15.6, total_h_a), facecolor='white')
    ax_a.axis('off')
    tbl_a = ax_a.table(
        cellText=rows_a_wrapped, colLabels=headers_a, colWidths=col_w_a,
        loc='center', cellLoc='left', bbox=[0.0, 0.02, 1.0, 0.92],
    )
    tbl_a.auto_set_font_size(False)
    tbl_a.set_fontsize(8.0)
    h_weights = [1.2] + [max(1.3, n_l * 0.90) for n_l in row_lines_a]
    h_sum = sum(h_weights)
    for (ri, cj), cell in tbl_a.get_celld().items():
        cell.set_edgecolor('#cccccc')
        cell.set_linewidth(0.6)
        cell.set_height(0.92 * h_weights[ri] / h_sum)
        cell.PAD = 0.025
        if ri == 0:
            cell.set_facecolor('#1e293b')
            cell.set_text_props(color='white', fontweight='bold', ha='left')
        else:
            cell.set_facecolor('#f8f9fa' if ri % 2 == 0 else '#ffffff')
            if cj == 0:
                cell.set_text_props(fontfamily='monospace', fontweight='bold', fontsize=7.6)
    fig_a.suptitle('Supplementary Table 2a — Model Training-Set Provenance and Audit Inventories',
                   x=0.012, y=0.985, ha='left', fontsize=11.4, fontweight='bold')
    fig_a.subplots_adjust(left=0.012, right=0.988, top=0.94, bottom=0.02)
    path_2a = out_supp / 'supp_table2a_inventories'
    style.save(fig_a, path_2a)

    # --- Render Image 2b: Color-coded Model x Benchmark overlap matrix ---
    headers_b = ['Model / Training Inventory'] + [lbl for _, lbl in ds_cols]
    col_w_b = [0.175] + [(1.0 - 0.175) / len(ds_cols)] * len(ds_cols)
    # Wrap multi-token cell codes cleanly (2 tokens per line max) so no cell ever clips
    cells_b_wrapped = []
    for row_c in mat_cells:
        wrow = [row_c[0]]
        for c_txt in row_c[1:]:
            toks = c_txt.split()
            if len(toks) >= 5:
                wrow.append(' '.join(toks[:2]) + '\n' + ' '.join(toks[2:4]) + '\n' + ' '.join(toks[4:]))
            elif len(toks) >= 3:
                wrow.append(' '.join(toks[:2]) + '\n' + ' '.join(toks[2:]))
            else:
                wrow.append(c_txt)
        cells_b_wrapped.append(wrow)

    tier_bg = {
        '#': '#f4a9a8',   # test == train (deepest red tint)
        'ᴹ': '#f8c6c5',   # exact mutation M
        'ᵐ': '#f8d2c6',   # constituent single m
        'ᴾ': '#fde0b6',   # same protein P
        'ᴴ': '#fef0c3',   # close homolog H
        'ʰ': '#f7f7d4',   # distant homolog h
        'ⱽ': '#e3ecfa',   # calibration / val V
    }
    fig_b, ax_b = plt.subplots(figsize=(17.2, 6.6), facecolor='white')
    ax_b.axis('off')
    tbl_b = ax_b.table(
        cellText=cells_b_wrapped, colLabels=headers_b, colWidths=col_w_b,
        loc='center', cellLoc='center', bbox=[0.0, 0.19, 1.0, 0.74],
    )
    tbl_b.auto_set_font_size(False)
    tbl_b.set_fontsize(7.1)
    for (ri, cj), cell in tbl_b.get_celld().items():
        cell.set_edgecolor('#cccccc')
        cell.set_linewidth(0.6)
        cell.PAD = 0.02
        if ri == 0:
            cell.set_facecolor('#1e293b')
            cell.set_text_props(color='white', fontweight='bold', fontsize=8.0, ha='left' if cj == 0 else 'center')
        else:
            if cj == 0:
                cell.set_facecolor('#f8f9fa' if ri % 2 == 0 else '#ffffff')
                cell.set_text_props(ha='left', fontweight='bold', fontsize=7.9)
            else:
                sup = mat_sups[ri - 1][cj]
                c_txt = mat_cells[ri - 1][cj]
                if sup in tier_bg:
                    cell.set_facecolor(tier_bg[sup])
                    if sup in ('#', 'ᴹ', 'ᵐ'):
                        cell.set_text_props(fontweight='bold', color='#5c0a0a')
                elif c_txt == '–':
                    cell.set_facecolor('#eef7f0')
                    cell.set_text_props(color='#2d6a4f')
                else:
                    cell.set_facecolor('#ffffff')

    fig_b.suptitle('Supplementary Table 2b — Model × Benchmark Training-Overlap Audit Matrix',
                   x=0.012, y=0.975, ha='left', fontsize=11.6, fontweight='bold')
    foot_b = (
        '* ESM-MSR & capped retrains covers ESM-MSR, Mutate Everything, ThermoMPNN, and SPURS retrained on splits_oct06_capped.pkl.  '
        'Domainome and ProteinGym columns audit the full unfiltered sets (main-text evaluations filter out Train homologs under the four-part rule).  '
        'Cell codes report fraction of benchmark rows affected (e.g. M.91 = 91%, M1 = 100%): '
        'M = exact mutation in train (# = test equals train; red); m = constituent single in train (coral); '
        'P = same protein ≥95% id / ≥90% cov (orange); H = close homolog E ≤ 1e-3 or qTM > 0.70 (amber); '
        'h = distant homolog (pale yellow); V = calibration/validation overlap (blue); – = no detected overlap (green).'
    )
    kw_fb = dict(fontsize=7.7, color='#333333', linespacing=1.25)
    fig_b.subplots_adjust(left=0.012, right=0.988, top=0.93, bottom=0.02)
    fig_b.text(0.012, 0.016, style.wrap_to_px(fig_b, foot_b, 0.975 * fig_b.bbox.width, **kw_fb), ha='left', va='bottom', **kw_fb)

    path_2b = out_supp / 'supp_table2b_overlap_matrix'
    style.save(fig_b, path_2b)
    return md_path, path_2a, path_2b


# ----------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------
def run(args=None) -> int:
    if args is None:
        ap = base_parser(STAGE, DESCRIPTION)
        ap.add_argument('--only', choices=('all', 'supp_figure1', 'mega_best_partner', 'supp_table2'), default='all')
        args = ap.parse_args()
    B = resolve_b(args)
    only = getattr(args, 'only', 'all')
    print(f'[p10:{STAGE}] Running B={B}, only={only} ...', flush=True)
    if only == 'mega_best_partner':
        out = build_supp_mega_splits_best_partner()
        print(f'[p10:{STAGE}] Saved {out}.{{png,pdf}}', flush=True)
        return 0
    if only == 'supp_figure1':
        out = build_supp_figure1()
        print(f'[p10:{STAGE}] Saved {out}.{{png,pdf}}', flush=True)
        return 0
    if only == 'supp_table2':
        md_p, p2a, p2b = build_supp_table2()
        print(f'[p10:{STAGE}] Saved {md_p}, {p2a}.{{png,pdf}}, {p2b}.{{png,pdf}}', flush=True)
        return 0
    run_reviewer_reference(B=B)
    run_20_split_construction()
    if resolve_homology_pairs_csv() is not None and (DATA_DIR / 'mega_splits.pkl').exists():
        build_supp_mega_splits_best_partner()
    run_mega_clean_vs_homologous(B=B)
    build_supp_table2()
    print(f'[p10:{STAGE}] Completed.', flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(STAGE, DESCRIPTION)
    ap.add_argument('--only', choices=('all', 'supp_figure1', 'mega_best_partner', 'supp_table2'), default='all')
    return run(ap.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())

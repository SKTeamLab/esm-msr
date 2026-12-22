#!/usr/bin/env python3
"""Build Supplementary Figure: ESM-MSR per-domain performance on the 33 Homology-Restricted
MegaScale test domains versus closest sequence (a) and structural (b) similarity to the
172 Homology-Restricted training domains.

Outputs (under analysis/results/00_supplementary_figs/):
  - _hr_test_homology_vs_perf.{png,pdf}
  - source_data/_hr_test_homology_vs_perf.csv
  - annotations/_hr_test_homology_vs_perf.txt
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from msr_analysis import style
from msr_analysis.data import load_frame
from msr_analysis.paths import (
    DATA_DIR,
    MSR_ROOT,
    REPO_ROOT,
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
)
from pipelines.p10_splits_and_leakage import (
    ID_CUT,
    TM_CUT,
    membership_from_split,
    resolve_homology_pairs_csv,
)


def _find_homology_pairs_csv() -> Path:
    env_p = os.environ.get('HOMOLOGY_PAIRS_CSV')
    if env_p and Path(env_p).expanduser().exists():
        return Path(env_p).expanduser()
    p = resolve_homology_pairs_csv()
    if p is not None and p.exists():
        return p
    cands = [
        DATA_DIR / 'tsuboyama/homology/homology_pairs.csv',
        MSR_ROOT / 'data/tsuboyama/homology/homology_pairs.csv',
        MSR_ROOT / 'analysis/audits/homology_and_splits/data/homology_pairs.csv',
    ]
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(f'Could not locate homology_pairs.csv; set HOMOLOGY_PAIRS_CSV or MSR_ROOT (checked {cands})')


def _best_train_partners(pairs: pd.DataFrame, split_pkl: Path) -> pd.DataFrame:
    pair_ids = set(pairs['a']).union(set(pairs['b']))
    mem = membership_from_split(split_pkl, pair_ids)
    p = pairs.copy()
    p['set_a'], p['set_b'] = p['a'].map(mem), p['b'].map(mem)
    p = p.dropna(subset=['set_a', 'set_b'])
    both = pd.concat([
        p.rename(columns={'a': 'lib', 'set_a': 'lib_set', 'b': 'partner', 'set_b': 'ref_set'}),
        p.rename(columns={'b': 'lib', 'set_b': 'lib_set', 'a': 'partner', 'set_a': 'ref_set'}),
    ], ignore_index=True)
    g = both[(both['lib_set'] == 'test') & (both['ref_set'] == 'train')]

    rows = []
    test_libs = sorted(k for k, v in mem.items() if v == 'test' and not k.startswith('test_'))
    for lib in test_libs:
        sub = g[g['lib'] == lib]
        idx_id = sub['identity'].idxmax()
        idx_tm = sub['struct_tm_max'].idxmax()
        rows.append({
            'domain': lib,
            'max_identity': float(sub.loc[idx_id, 'identity']),
            'best_seq_partner': str(sub.loc[idx_id, 'partner']),
            'min_seq_evalue': float(sub['seq_evalue'].min()) if sub['seq_evalue'].notna().any() else np.nan,
            'max_tm': float(sub.loc[idx_tm, 'struct_tm_max']),
            'best_struct_partner': str(sub.loc[idx_tm, 'partner']),
            'min_struct_evalue': float(sub['struct_evalue'].min()) if sub['struct_evalue'].notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def _compute_domain_metrics() -> pd.DataFrame:
    pairs = pd.read_csv(_find_homology_pairs_csv())
    split_pkl = REPO_ROOT / 'data/splits_oct06_capped.pkl'
    if not split_pkl.exists():
        split_pkl = DATA_DIR / 'splits_oct06_capped.pkl'
    hom = _best_train_partners(pairs, split_pkl)

    la_path = REPO_ROOT / 'data/splits_oct06_capped_library_assignment.csv'
    if not la_path.exists():
        la_path = DATA_DIR / 'splits_oct06_capped_library_assignment.csv'
    la = pd.read_csv(la_path)
    nat_map = dict(zip(la['code_wt'], la['natural'].astype(bool)))

    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    n_mut = sp['n_mut'].to_numpy(int)
    grp = sp['group'].astype(str).to_numpy()

    wt_seeds = fr.preds['msrp0:wt']       # (3, N)
    comb_seeds = fr.preds['msrp0:comb']   # (3, N)
    dep_seeds = np.where(n_mut[None, :] == 1, wt_seeds, comb_seeds)

    records = []
    for _, r in hom.iterrows():
        dom = r['domain']
        m = use & (grp == dom)
        assert m.sum() > 0, f'No rows for HR test domain {dom}'
        m_s = m & (n_mut == 1)
        m_d = m & (n_mut > 1)
        rhos = [float(spearmanr(y[m], dep_seeds[s, m]).statistic) for s in range(dep_seeds.shape[0])]
        rhos_s = [float(spearmanr(y[m_s], dep_seeds[s, m_s]).statistic) for s in range(dep_seeds.shape[0])] if m_s.sum() >= 3 else [np.nan] * 3
        rhos_d = [float(spearmanr(y[m_d], dep_seeds[s, m_d]).statistic) for s in range(dep_seeds.shape[0])] if m_d.sum() >= 3 else [np.nan] * 3
        records.append({
            **r.to_dict(),
            'natural': bool(nat_map[dom]),
            'origin': 'Natural' if nat_map[dom] else 'De novo',
            'n_mut': int(m.sum()),
            'n_singles': int(m_s.sum()),
            'n_doubles': int(m_d.sum()),
            'rho_mean': float(np.mean(rhos)),
            'rho_sd': float(np.std(rhos, ddof=1)),
            'rho_s1': rhos[0],
            'rho_s2': rhos[1],
            'rho_s3': rhos[2],
            'rho_singles_mean': float(np.nanmean(rhos_s)),
            'rho_doubles_mean': float(np.nanmean(rhos_d)) if np.any(np.isfinite(rhos_d)) else np.nan,
        })
    df = pd.DataFrame(records).sort_values('domain').reset_index(drop=True)
    assert len(df) == 33, f'Expected 33 HR test domains, got {len(df)}'
    return df


def _joint_boot_trend(x: np.ndarray, rho_seeds: np.ndarray, x_grid: np.ndarray, B: int, seed: int = 42) -> dict:
    """Joint domain x seed bootstrap for OLS trend band, slope CI, and Spearman/Pearson CIs."""
    rng = np.random.default_rng(seed)
    n, n_s = rho_seeds.shape
    y_pt = rho_seeds.mean(axis=1)
    slope_pt, intercept_pt = np.polyfit(x, y_pt, 1)
    sp_pt = spearmanr(x, y_pt)
    pe_pt = pearsonr(x, y_pt)

    y_grid_boot = np.empty((B, len(x_grid)), dtype=float)
    slopes = np.empty(B, dtype=float)
    sp_boot = np.empty(B, dtype=float)
    pe_boot = np.empty(B, dtype=float)

    for b in range(B):
        idx_d = rng.integers(0, n, size=n)
        idx_s = rng.integers(0, n_s, size=n_s)
        xb = x[idx_d]
        yb = rho_seeds[idx_d][:, idx_s].mean(axis=1)
        if np.std(xb) < 1e-12:
            slopes[b] = np.nan
            y_grid_boot[b] = np.nan
            sp_boot[b] = np.nan
            pe_boot[b] = np.nan
            continue
        sl, ic = np.polyfit(xb, yb, 1)
        slopes[b] = sl
        y_grid_boot[b] = sl * x_grid + ic
        sp_boot[b] = float(spearmanr(xb, yb).statistic)
        pe_boot[b] = float(pearsonr(xb, yb).statistic)

    return {
        'slope': float(slope_pt),
        'intercept': float(intercept_pt),
        'slope_lo': float(np.nanpercentile(slopes, 2.5)),
        'slope_hi': float(np.nanpercentile(slopes, 97.5)),
        'y_fit': slope_pt * x_grid + intercept_pt,
        'y_lo': np.nanpercentile(y_grid_boot, 2.5, axis=0),
        'y_hi': np.nanpercentile(y_grid_boot, 97.5, axis=0),
        'spearman_r': float(sp_pt.statistic),
        'spearman_p': float(sp_pt.pvalue),
        'spearman_lo': float(np.nanpercentile(sp_boot, 2.5)),
        'spearman_hi': float(np.nanpercentile(sp_boot, 97.5)),
        'pearson_r': float(pe_pt.statistic),
        'pearson_p': float(pe_pt.pvalue),
        'pearson_lo': float(np.nanpercentile(pe_boot, 2.5)),
        'pearson_hi': float(np.nanpercentile(pe_boot, 97.5)),
    }


def build_figure(B: int = 100) -> Path:
    df = _compute_domain_metrics()
    rho_seeds = df[['rho_s1', 'rho_s2', 'rho_s3']].to_numpy(float)
    mean_rho = float(df['rho_mean'].mean())

    out_dir = SUPPLEMENTARY_FIGS_DIR
    src_dir = out_dir / 'source_data'
    ann_dir = out_dir / 'annotations'
    src_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    atomic_to_csv(df, src_dir / '_hr_test_homology_vs_perf.csv', index=False)

    # Panel configs: (col, cutoff, xlabel, x_lim, panel_letter, callouts, stat_pos)
    # callouts: {domain: (dx_pts, dy_pts, ha, va)}
    panel_specs = [
        (
            'max_identity',
            ID_CUT,
            'Max sequence identity to training set (BLOSUM62 local, shorter chain)',
            (0.20, 0.418),
            'a',
            {
                '3DKM': (8, 0, 'left', 'center'),
                'HEEH_KT_rd6_3546': (8, 0, 'left', 'center'),
                '2D1U': (0, 9, 'center', 'bottom'),
                'HHH_rd1_0244': (-8, 2, 'right', 'center'),
                '2MKX': (7, 4, 'left', 'bottom'),
                'HEEH_KT_rd6_0790': (-8, -5, 'right', 'top'),
            },
            (0.03, 0.25),
        ),
        (
            'max_tm',
            TM_CUT,
            'Max structural TM-score to training set (Foldseek, shorter-chain norm.)',
            (0.385, 0.728),
            'b',
            {
                '3DKM': (-9, 0, 'right', 'center'),
                'HEEH_KT_rd6_3546': (8, 0, 'left', 'center'),
                '2D1U': (5, -8, 'left', 'top'),
                'HHH_rd1_0244': (8, 0, 'left', 'center'),
                'HEEH_KT_rd6_0790': (7, -6, 'left', 'top'),
                'r6_831_TrROS_Hall': (-18, 12, 'left', 'bottom'),
            },
            (0.03, 0.04),
        ),
    ]

    col_nat = '#1f5f8b'
    col_dn = '#d95f02'
    col_fit = '#333333'

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), sharey=True)
    stats_out: dict[str, dict] = {}

    for ax, (xcol, cutoff, xlabel, xlim, letter, callouts, stat_pos) in zip(axes, panel_specs):
        x = df[xcol].to_numpy(float)
        x_grid = np.linspace(float(x.min()), float(x.max()), 120)
        st = _joint_boot_trend(x, rho_seeds, x_grid, B=B, seed=42 if letter == 'a' else 43)
        stats_out[xcol] = st

        # Background grid & reference lines
        ax.grid(True, color=style.GRID, lw=0.6, alpha=0.85, zorder=0)
        ax.axhline(mean_rho, color='#666666', lw=1.0, ls=':', zorder=1, label=f'Mean ρ = {mean_rho:.3f}')
        ax.axvline(cutoff, color='#52514e', lw=1.1, ls='--', zorder=1)

        # OLS trend & 95% bootstrap CI band
        ax.fill_between(x_grid, st['y_lo'], st['y_hi'], color=col_fit, alpha=0.13, lw=0, zorder=2)
        ax.plot(x_grid, st['y_fit'], color=col_fit, lw=1.6, ls='-', zorder=3, label='OLS fit (95% CI)')

        # Points with ±1 SD error bars across 3 seeds
        for is_nat, lbl, col, mk, sz in (
            (True, 'Natural (n = 20)', col_nat, 'o', 54),
            (False, 'De novo (n = 13)', col_dn, 'D', 48),
        ):
            sub = df[df['natural'] == is_nat]
            ax.errorbar(
                sub[xcol],
                sub['rho_mean'],
                yerr=sub['rho_sd'],
                fmt='none',
                ecolor=col,
                elinewidth=0.9,
                capsize=2.0,
                alpha=0.65,
                zorder=4,
            )
            ax.scatter(
                sub[xcol],
                sub['rho_mean'],
                s=sz,
                c=col,
                marker=mk,
                edgecolors='white',
                linewidths=0.8,
                alpha=0.92,
                zorder=5,
                label=lbl,
            )

        # Notable domain callouts
        for dom, (dx, dy, ha, va) in callouts.items():
            row = df[df['domain'] == dom].iloc[0]
            use_arrow = (dom == 'r6_831_TrROS_Hall' and letter == 'b')
            ax.annotate(
                dom,
                xy=(float(row[xcol]), float(row['rho_mean'])),
                xytext=(dx, dy),
                textcoords='offset points',
                fontsize=7.6,
                color='#333333',
                ha=ha,
                va=va,
                arrowprops=dict(arrowstyle='-', color='#888888', lw=0.6) if use_arrow else None,
                zorder=6,
            )

        # Cutoff line label placed cleanly in the open margin to the right of the threshold
        cut_lbl = f'split cutoff ({cutoff:.2f})'
        ax.text(
            cutoff + (0.0028 if letter == 'a' else 0.0045),
            0.985,
            cut_lbl,
            fontsize=8.0,
            color='#52514e',
            rotation=90,
            ha='left',
            va='top',
        )

        # Compact in-panel statistics box
        stat_txt = (
            f"Spearman r = {st['spearman_r']:+.3f} (p = {st['spearman_p']:.2f})\n"
            f"Pearson r = {st['pearson_r']:+.3f} (p = {st['pearson_p']:.2f})\n"
            f"Slope = {st['slope']:+.2f} [{st['slope_lo']:+.2f}, {st['slope_hi']:+.2f}]"
        )
        ax.text(
            stat_pos[0],
            stat_pos[1],
            stat_txt,
            transform=ax.transAxes,
            fontsize=8.2,
            ha='left',
            va='bottom',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#cccccc', alpha=0.94),
            zorder=7,
        )

        ax.set_xlim(*xlim)
        ax.set_ylim(0.32, 1.01)
        ax.set_xlabel(xlabel, fontsize=9.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.text(-0.08 if letter == 'a' else -0.04, 1.04, letter, transform=ax.transAxes, fontsize=14, fontweight='bold', va='bottom', ha='left')

    axes[0].set_ylabel("ESM-MSR Spearman's ρ (mean ± SD, 3 seeds)", fontsize=10.2)
    axes[0].legend(
        loc='lower right',
        bbox_to_anchor=(0.90, 0.03),
        frameon=True,
        facecolor='white',
        edgecolor='#cccccc',
        framealpha=0.94,
        fontsize=8.2,
    )

    fig.tight_layout(w_pad=1.6)
    stem = out_dir / '_hr_test_homology_vs_perf'
    style.save(fig, stem)

    st_id = stats_out['max_identity']
    st_tm = stats_out['max_tm']
    ann_txt = (
        f'ESM-MSR Per-Domain Performance vs. Closest Training-Set Similarity on Homology-Restricted MegaScale Test (n = 33 domains; B = {B:,})\n'
        f'=====================================================================================================================================\n\n'
        f'Evaluates deployed ESM-MSR (WT-view on single mutants, Dual-view on double mutants; mean ± SD across 3 independent training seeds) '
        f'on each of the 33 Homology-Restricted MegaScale test domains (20 natural PDB domains, 13 de novo designs; 48,740 uncensored variants total; '
        f'mean Spearman\'s ρ = {mean_rho:.3f}) plotted against the domain\'s closest similarity to any of the 172 Homology-Restricted training domains.\n\n'
        f'a. Closest sequence similarity: maximum BLOSUM62 local sequence identity (normalized by the shorter sequence) across all 172 training domains '
        f'(range {df["max_identity"].min():.3f}–{df["max_identity"].max():.3f}, strictly below the 0.40 Homology-Restricted split cutoff). '
        f'No monotonic or linear dependence on training proximity is observed: Spearman r = {st_id["spearman_r"]:+.3f} (p = {st_id["spearman_p"]:.3f}; '
        f'95% bootstrap CI [{st_id["spearman_lo"]:+.3f}, {st_id["spearman_hi"]:+.3f}]), Pearson r = {st_id["pearson_r"]:+.3f} (p = {st_id["pearson_p"]:.3f}), '
        f'OLS slope = {st_id["slope"]:+.3f} [{st_id["slope_lo"]:+.3f}, {st_id["slope_hi"]:+.3f}].\n\n'
        f'b. Closest structural similarity: maximum Foldseek shorter-chain TM-score across all 172 training domains '
        f'(range {df["max_tm"].min():.3f}–{df["max_tm"].max():.3f}, strictly below the 0.70 Homology-Restricted split cutoff). '
        f'Performance is likewise flat across structural distance: Spearman r = {st_tm["spearman_r"]:+.3f} (p = {st_tm["spearman_p"]:.3f}; '
        f'95% bootstrap CI [{st_tm["spearman_lo"]:+.3f}, {st_tm["spearman_hi"]:+.3f}]), Pearson r = {st_tm["pearson_r"]:+.3f} (p = {st_tm["pearson_p"]:.3f}), '
        f'OLS slope = {st_tm["slope"]:+.3f} [{st_tm["slope_lo"]:+.3f}, {st_tm["slope_hi"]:+.3f}].\n\n'
        f'Visual elements: blue circles = natural domains (n = 20), orange diamonds = de novo designs (n = 13), vertical error bars = ±1 SD across 3 seeds, '
        f'solid line and shaded band = OLS regression fit and 95% joint domain × seed bootstrap confidence interval (B = {B:,}), '
        f'horizontal dotted line = 33-domain mean ρ ({mean_rho:.3f}), vertical dashed lines = Homology-Restricted split thresholds (identity = 0.40, TM-score = 0.70). '
        f'The single low-ρ domain (3DKM, ρ = 0.390, n = 5,576 variants of which 4,342 [77.9%] are double mutants) has the highest structural TM-score (0.696), '
        f'whereas the most sequence-divergent (2D1U, identity = 0.217, ρ = 0.843) and structurally divergent (HEEH_KT_rd6_0790, TM = 0.403, ρ = 0.768; '
        f'r6_831_TrROS_Hall, TM = 0.442, ρ = 0.894; 2KRU, TM = 0.442, ρ = 0.843) domains retain strong predictive accuracy.\n'
    )
    atomic_write_text(ann_dir / '_hr_test_homology_vs_perf.txt', ann_txt)
    print(f'Saved {stem}.png and {stem}.pdf (B={B})')
    print(f'  Panel a (seq id): Spearman r={st_id["spearman_r"]:+.3f} (p={st_id["spearman_p"]:.3f}), slope={st_id["slope"]:+.3f} [{st_id["slope_lo"]:+.3f}, {st_id["slope_hi"]:+.3f}]')
    print(f'  Panel b (TM)    : Spearman r={st_tm["spearman_r"]:+.3f} (p={st_tm["spearman_p"]:.3f}), slope={st_tm["slope"]:+.3f} [{st_tm["slope_lo"]:+.3f}, {st_tm["slope_hi"]:+.3f}]')
    return stem.with_suffix('.png')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (100 for initial draft per Rule 8; 1000 after approval)')
    args = ap.parse_args()
    build_figure(B=args.B)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

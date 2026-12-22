#!/usr/bin/env python3
"""Build Supplementary Figure: ESM-MSR (Canonical MegaScale) per-domain performance on the
28 Canonical MegaScale (mega_splits) test domains versus closest sequence (a) and structural (b)
similarity to the 239 Canonical MegaScale training domains.

Outputs (under analysis/results/00_supplementary_figs/):
  - _canonical_test_homology_vs_perf.{png,pdf}
  - source_data/_canonical_test_homology_vs_perf.csv
  - annotations/_canonical_test_homology_vs_perf.txt
"""
from __future__ import annotations

import argparse
import os
import pickle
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
    resolve_homology_pairs_csv,
)


def _clean_code(s: str) -> str:
    return str(s).split('.pdb')[0].replace('|', '_')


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


def _best_canonical_train_partners(pairs: pd.DataFrame, mega_pkl: Path) -> pd.DataFrame:
    with open(mega_pkl, 'rb') as fh:
        ms = pickle.load(fh)
    tr_set = {_clean_code(x) for x in ms['train']}
    te_list = sorted({_clean_code(x) for x in ms['test']})

    p = pairs.copy()
    p['a_c'] = p['a'].map(_clean_code)
    p['b_c'] = p['b'].map(_clean_code)
    both = pd.concat([
        p.rename(columns={'a_c': 'lib', 'b_c': 'partner'})[['lib', 'partner', 'identity', 'seq_evalue', 'struct_tm_max', 'struct_evalue']],
        p.rename(columns={'b_c': 'lib', 'a_c': 'partner'})[['lib', 'partner', 'identity', 'seq_evalue', 'struct_tm_max', 'struct_evalue']],
    ], ignore_index=True)
    g = both[both['lib'].isin(te_list) & both['partner'].isin(tr_set)]

    rows = []
    for lib in te_list:
        sub = g[g['lib'] == lib]
        assert len(sub) > 0, f'No train pairs for Canonical MegaScale test domain {lib}'
        idx_id = sub['identity'].idxmax()
        idx_tm = sub['struct_tm_max'].idxmax()
        min_se = float(sub['seq_evalue'].min()) if sub['seq_evalue'].notna().any() else np.nan
        min_ste = float(sub['struct_evalue'].min()) if sub['struct_evalue'].notna().any() else np.nan
        max_id = float(sub.loc[idx_id, 'identity'])
        max_tm = float(sub.loc[idx_tm, 'struct_tm_max'])
        hom_any = (
            (max_id > ID_CUT)
            or (max_tm > TM_CUT)
            or (np.isfinite(min_se) and min_se <= 1e-3)
            or (np.isfinite(min_ste) and min_ste <= 1e-3)
        )
        rows.append({
            'domain': lib,
            'max_identity': max_id,
            'best_seq_partner': str(sub.loc[idx_id, 'partner']),
            'min_seq_evalue': min_se,
            'max_tm': max_tm,
            'best_struct_partner': str(sub.loc[idx_tm, 'partner']),
            'min_struct_evalue': min_ste,
            'homologous_4part': bool(hom_any),
        })
    return pd.DataFrame(rows)


def _compute_domain_metrics() -> pd.DataFrame:
    pairs = pd.read_csv(_find_homology_pairs_csv())
    mega_pkl = REPO_ROOT / 'data/mega_splits.pkl'
    if not mega_pkl.exists():
        mega_pkl = DATA_DIR / 'mega_splits.pkl'
    hom = _best_canonical_train_partners(pairs, mega_pkl)

    la_path = REPO_ROOT / 'data/splits_oct06_capped_library_assignment.csv'
    if not la_path.exists():
        la_path = DATA_DIR / 'splits_oct06_capped_library_assignment.csv'
    la = pd.read_csv(la_path)
    nat_map = dict(zip(la['code_wt'], la['natural'].astype(bool)))

    fr = load_frame('tsuboyama_mega_test')
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    n_mut = sp['n_mut'].to_numpy(int)
    grp = sp['group'].astype(str).to_numpy()

    wt_seeds = fr.preds['msrp0:wt']       # (3, N), Canonical MegaScale ESM-MSR
    comb_seeds = fr.preds['msrp0:comb']   # (3, N)
    dep_seeds = np.where(n_mut[None, :] == 1, wt_seeds, comb_seeds)

    records = []
    for _, r in hom.iterrows():
        dom = r['domain']
        m = use & (grp == dom)
        assert m.sum() > 0, f'No rows for Canonical MegaScale test domain {dom}'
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
    assert len(df) == 28, f'Expected 28 Canonical MegaScale test domains, got {len(df)}'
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
    n_id_over = int((df['max_identity'] > ID_CUT).sum())
    n_tm_over = int((df['max_tm'] > TM_CUT).sum())

    out_dir = SUPPLEMENTARY_FIGS_DIR
    src_dir = out_dir / 'source_data'
    ann_dir = out_dir / 'annotations'
    src_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    atomic_to_csv(df, src_dir / '_canonical_test_homology_vs_perf.csv', index=False)

    panel_specs = [
        (
            'max_identity',
            ID_CUT,
            'Max sequence identity to Canonical training set (BLOSUM62 local, shorter chain)',
            (0.18, 0.80),
            'a',
            {
                '3DKM': (8, 0, 'left', 'center'),
                '1QP2': (-8, 0, 'right', 'center'),
                '1TUC': (-7, 6, 'right', 'bottom'),
                '2KXD': (-8, -2, 'right', 'center'),
                'r11_1081_TrROS_Hall': (7, -3, 'left', 'center'),
                'r18_3_TrROS_Hall': (7, -3, 'left', 'center'),
                'HHH_rd1_0244': (-8, 1, 'right', 'center'),
                '1PSE': (0, -11, 'center', 'top'),
            },
            (0.55, 0.04),
            n_id_over,
        ),
        (
            'max_tm',
            TM_CUT,
            'Max structural TM-score to Canonical training set (Foldseek, shorter-chain norm.)',
            (0.38, 0.94),
            'b',
            {
                '3DKM': (-8, 0, 'right', 'center'),
                '1QP2': (8, -2, 'left', 'center'),
                '2K1B': (0, 7, 'center', 'bottom'),
                '2K5H': (0, -10, 'center', 'top'),
                'r11_1081_TrROS_Hall': (7, -3, 'left', 'center'),
                'HHH_rd1_0244': (8, 0, 'left', 'center'),
                '1QKH': (7, -4, 'left', 'top'),
                '1TUC': (-7, 6, 'right', 'bottom'),
            },
            (0.03, 0.04),
            n_tm_over,
        ),
    ]

    col_nat = '#1f5f8b'
    col_dn = '#d95f02'
    col_fit = '#333333'

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    stats_out: dict[str, dict] = {}

    for ax, (xcol, cutoff, xlabel, xlim, letter, callouts, stat_pos, n_over) in zip(axes, panel_specs):
        x = df[xcol].to_numpy(float)
        x_grid = np.linspace(float(x.min()), float(x.max()), 120)
        st = _joint_boot_trend(x, rho_seeds, x_grid, B=B, seed=44 if letter == 'a' else 45)
        stats_out[xcol] = st

        # Subtle shading of the homology-violation zone (> HR cutoff)
        ax.axvspan(cutoff, xlim[1], color='#d62728', alpha=0.055, zorder=0)

        # Background grid & reference lines
        ax.grid(True, color=style.GRID, lw=0.6, alpha=0.85, zorder=0)
        ax.axhline(mean_rho, color='#666666', lw=1.0, ls=':', zorder=1, label=f'Mean ρ = {mean_rho:.3f}')
        ax.axvline(cutoff, color='#b03a2e', lw=1.1, ls='--', zorder=1)

        # OLS trend & 95% bootstrap CI band
        ax.fill_between(x_grid, st['y_lo'], st['y_hi'], color=col_fit, alpha=0.13, lw=0, zorder=2)
        ax.plot(x_grid, st['y_fit'], color=col_fit, lw=1.6, ls='-', zorder=3, label='OLS fit (95% CI)')

        # Points with ±1 SD error bars across 3 seeds
        for is_nat, lbl, col, mk, sz in (
            (True, 'Natural (n = 21)', col_nat, 'o', 54),
            (False, 'De novo (n = 7)', col_dn, 'D', 48),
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
            ax.annotate(
                dom,
                xy=(float(row[xcol]), float(row['rho_mean'])),
                xytext=(dx, dy),
                textcoords='offset points',
                fontsize=7.4,
                color='#333333',
                ha=ha,
                va=va,
                zorder=6,
            )

        # Cutoff annotation inside shaded zone at top
        ax.text(
            cutoff + (0.008 if letter == 'a' else 0.008),
            0.99,
            f'HR cutoff ({cutoff:.2f}): {n_over}/28 above',
            fontsize=8.0,
            color='#922b21',
            ha='left',
            va='top',
            zorder=6,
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
        ax.set_ylim(0.32, 1.02)
        ax.set_xlabel(xlabel, fontsize=9.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.text(-0.08 if letter == 'a' else -0.04, 1.04, letter, transform=ax.transAxes, fontsize=14, fontweight='bold', va='bottom', ha='left')

    axes[0].set_ylabel("ESM-MSR (Canonical) Spearman's ρ (mean ± SD, 3 seeds)", fontsize=9.8)
    axes[0].legend(
        loc='lower right',
        bbox_to_anchor=(0.98, 0.27),
        frameon=True,
        facecolor='white',
        edgecolor='#cccccc',
        framealpha=0.94,
        fontsize=8.1,
    )

    fig.tight_layout(w_pad=1.6)
    stem = out_dir / '_canonical_test_homology_vs_perf'
    style.save(fig, stem)

    st_id = stats_out['max_identity']
    st_tm = stats_out['max_tm']
    ann_txt = (
        f'ESM-MSR (Canonical MegaScale) Per-Domain Performance vs. Closest Training-Set Similarity (n = 28 domains; B = {B:,})\n'
        f'====================================================================================================================\n\n'
        f'Evaluates deployed ESM-MSR trained on the Canonical MegaScale split (mega_splits; WT-view on single mutants, Dual-view on double mutants; '
        f'mean ± SD across 3 independent training seeds) on each of the 28 Canonical MegaScale test domains (21 natural PDB domains, 7 de novo designs; '
        f'49,048 uncensored variants total; mean Spearman\'s ρ = {mean_rho:.3f}) plotted against the domain\'s closest similarity to any of the '
        f'239 Canonical MegaScale training domains.\n\n'
        f'a. Closest sequence similarity: maximum BLOSUM62 local sequence identity (normalized by the shorter sequence) across all 239 Canonical training domains '
        f'(range {df["max_identity"].min():.3f}–{df["max_identity"].max():.3f}). Unlike the Homology-Restricted split (all <= 0.40), {n_id_over}/28 Canonical test '
        f'domains exceed the 0.40 sequence-identity threshold (shaded region; up to 1TUC at 0.750 [ρ = 0.921] and 2KXD at 0.732 [ρ = 0.914]). '
        f'Overall correlation across all 28 domains: Spearman r = {st_id["spearman_r"]:+.3f} (p = {st_id["spearman_p"]:.3f}; '
        f'95% bootstrap CI [{st_id["spearman_lo"]:+.3f}, {st_id["spearman_hi"]:+.3f}]), Pearson r = {st_id["pearson_r"]:+.3f} (p = {st_id["pearson_p"]:.3f}), '
        f'OLS slope = {st_id["slope"]:+.3f} [{st_id["slope_lo"]:+.3f}, {st_id["slope_hi"]:+.3f}].\n\n'
        f'b. Closest structural similarity: maximum Foldseek shorter-chain TM-score across all 239 Canonical training domains '
        f'(range {df["max_tm"].min():.3f}–{df["max_tm"].max():.3f}). {n_tm_over}/28 (53.6%) Canonical test domains exceed the 0.70 TM-score threshold '
        f'(shaded region; up to 2K1B at TM = 0.906 [ρ = 0.900] and 2K5H at TM = 0.889 [ρ = 0.844]). '
        f'Overall correlation across all 28 domains: Spearman r = {st_tm["spearman_r"]:+.3f} (p = {st_tm["spearman_p"]:.3f}; '
        f'95% bootstrap CI [{st_tm["spearman_lo"]:+.3f}, {st_tm["spearman_hi"]:+.3f}]), Pearson r = {st_tm["pearson_r"]:+.3f} (p = {st_tm["pearson_p"]:.3f}), '
        f'OLS slope = {st_tm["slope"]:+.3f} [{st_tm["slope_lo"]:+.3f}, {st_tm["slope_hi"]:+.3f}].\n\n'
        f'Visual elements: blue circles = natural domains (n = 21), orange diamonds = de novo designs (n = 7), vertical error bars = ±1 SD across 3 seeds, '
        f'solid line and shaded band = OLS regression fit and 95% joint domain × seed bootstrap confidence interval (B = {B:,}), '
        f'horizontal dotted line = 28-domain mean ρ ({mean_rho:.3f}), vertical dashed red line and pale red shading = Homology-Restricted split cutoffs '
        f'(identity > 0.40, TM-score > 0.70).\n'
    )
    atomic_write_text(ann_dir / '_canonical_test_homology_vs_perf.txt', ann_txt)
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

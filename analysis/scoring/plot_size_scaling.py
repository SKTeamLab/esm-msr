"""Plot controlled protein-size scaling benchmark results (RTX A4500 20 GB + 95%-card step/half-step + 40 GB quadratic fit).

Reads <in_dir>/<model>/results.csv produced by benchmark_size_scaling.py (RTX A4500 20 GB fixed slot + CPU-only WT-view)
plus <vram_ext_dir>/<model>/results.csv (95%-allowance single next-step / half-step B=1 VRAM point on RTX 5090 32 GB)
and generates:
  - analysis/results/10_inference_resources/03_size_scaling_vram_and_screening_a4500.{png,pdf}
  - analysis/results/00_main_text_figs/resource_scaling.{png,pdf}
  - analysis/results/10_inference_resources/size_scaling_a4500_all.csv
  - analysis/results/10_inference_resources/size_scaling_a4500_summary.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import nnls

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_REPO_ROOT / 'src'))
sys.path.insert(0, str(_REPO_ROOT / 'analysis'))

from msr_analysis.paths import INFERENCE_RESOURCES_DIR, MAIN_TEXT_FIGS_DIR, MSR_ROOT, atomic_write_text  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis.models import BY_NAME  # noqa: E402

style.setup()

# All ESM-MSR variants use black / neutral greys (no blue)
C_ESM_BLACK = '#111111'
C_ESM_DARK = '#4d4d4d'
C_ESM_MID = '#6e6e6e'
C_ESM_LIGHT = '#8c8c8c'
C_ESMC600M = '#b57f00'
C_ESMC6B = '#880e4f'
# Visually distinct crimson-magenta for the secondary-axis per-variant double-mutant cost curve
C_PER_VAR = '#c2185b'

SPECS = [
    dict(key='esm_msr_wt', label='ESM-MSR (WT-view)', color=C_ESM_BLACK, marker='s', hollow=True, ls='--', lw=2.2),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, 6-core CPU)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1),
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. masking)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1),
    dict(key='esm_msr_marg', label='ESM-MSR (Masked marginal)', color=C_ESM_LIGHT, marker='s', hollow=False, ls='-', lw=2.1),
    dict(key='esmc600m_msr_wt', label='ESMC-600M-MSR (WT-view)', color=C_ESMC600M, marker='H', hollow=True, ls='--', lw=2.0),
    dict(key='esmc600m_msr_dual', label='ESMC-600M-MSR (Dual-view)', color=C_ESMC600M, marker='H', hollow=False, ls='-', lw=2.1),
    dict(key='esmc6b_msr_wt', label='ESMC-6B-MSR (WT-view)', color=C_ESMC6B, marker='p', hollow=True, ls='--', lw=2.0),
    dict(key='esmc6b_msr_dual', label='ESMC-6B-MSR (Dual-view)', color=C_ESMC6B, marker='p', hollow=False, ls='-', lw=2.1),
    dict(key='spurs_single', label='SPURS (single)', color=BY_NAME['SPURS'].color, marker='s', hollow=True, ls='--', lw=1.9),
    dict(key='spurs_multi', label='SPURS-multi', color=BY_NAME['SPURS'].color, marker='s', hollow=False, ls='-', lw=2.0),
    dict(key='thermompnn_single', label='ThermoMPNN (SSM single)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=True, ls='--', lw=1.9),
    dict(key='thermompnn_d', label='ThermoMPNN-D (SSM double)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=False, ls='-', lw=2.0),
    dict(key='proteinmpnn', label='ProteinMPNN (zero-shot)', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.0),
    dict(key='me_st1', label='Mutate Everything (Stage 1)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=True, ls='--', lw=1.9),
    dict(key='me_st2', label='Mutate Everything (Stage 2)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.0),
    dict(key='prosst', label='ProSST-2048 (zero-shot)', color=BY_NAME['ProSST'].color, marker='^', hollow=False, ls=':', lw=2.0),
    dict(key='geoddg', label='GeoDDG-3D (FASPR)', color=BY_NAME['GeoDDG-3D'].color, marker='o', hollow=False, ls='--', lw=2.1),
]

# Deduplicated model families for Main Figure 5 Panel c (ESM-MSR + baselines; no ESMC-MSR)
VRAM_FAMILIES = [
    dict(key='esm_msr_wt', label='ESM-MSR (all GPU variants)', short='ESM-MSR (GPU)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.4, z=6, mem_col='vram_min_alloc_gb'),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, CPU RAM)', short='ESM-MSR (CPU RAM)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1, z=6, mem_col='ram_rss_peak_gb'),
    dict(key='me_st2', label='Mutate Everything (St1 / St2)', short='Mutate Everything', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.1, z=5, mem_col='vram_min_alloc_gb'),
    dict(key='prosst', label='ProSST-2048', short='ProSST-2048', color=BY_NAME['ProSST'].color, marker='^', hollow=False, ls=':', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
    dict(key='spurs_single', label='SPURS (single / multi)', short='SPURS', color=BY_NAME['SPURS'].color, marker='s', hollow=False, ls='-', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
    dict(key='proteinmpnn', label='ProteinMPNN', short='ProteinMPNN', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
    dict(key='thermompnn_d', label='ThermoMPNN / -D', short='ThermoMPNN / -D', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=False, ls='-', lw=2.1, z=4, mem_col='vram_min_alloc_gb'),
]

# Deduplicated single-mutant specs for Main Figure 5 Panel d
SINGLE_SPECS = [
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5, z=6),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. / Marginal)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, 6-CPU)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1, z=6),
    dict(key='esm_msr_wt', label='ESM-MSR (WT-view, GPU)', color=C_ESM_BLACK, marker='s', hollow=True, ls='--', lw=2.2, z=6),
    dict(key='me_st2', label='Mutate Everything (St1 / St2)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
    dict(key='prosst', label='ProSST-2048', color=BY_NAME['ProSST'].color, marker='^', hollow=False, ls=':', lw=2.0, z=4),
    dict(key='proteinmpnn', label='ProteinMPNN', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.0, z=4),
    dict(key='spurs_single', label='SPURS (single)', color=BY_NAME['SPURS'].color, marker='s', hollow=True, ls='--', lw=2.0, z=4),
    dict(key='thermompnn_single', label='ThermoMPNN (SSM single)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=True, ls='--', lw=1.9, z=4),
    dict(key='geoddg', label='GeoDDG-3D (FASPR)', color=BY_NAME['GeoDDG-3D'].color, marker='o', hollow=False, ls='--', lw=2.1, z=5),
]

# Double-mutant specs for Main Figure 5 Panel e
DOUBLE_SPECS = [
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5, z=6),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. masking)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='esm_msr_marg', label='ESM-MSR (Masked marginal)', color=C_ESM_LIGHT, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='geoddg', label='GeoDDG-3D (FASPR)', color=BY_NAME['GeoDDG-3D'].color, marker='o', hollow=False, ls='--', lw=2.1, z=5),
    dict(key='proteinmpnn', label='ProteinMPNN', color=BY_NAME['ProteinMPNN'].color, marker='^', hollow=False, ls='-.', lw=2.0, z=4),
    dict(key='spurs_multi', label='SPURS-multi', color=BY_NAME['SPURS'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
    dict(key='me_st2', label='Mutate Everything (St2)', color=BY_NAME['MutateEverything'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
    dict(key='thermompnn_d', label='ThermoMPNN-D (SSM double)', color=BY_NAME['ThermoMPNN'].color, marker='s', hollow=False, ls='-', lw=2.0, z=4),
]

# MSR-only supplementary comparison (ESM-MSR vs ESMC-600M-MSR vs ESMC-6B-MSR)
MSR_VRAM_FAMILIES = [
    dict(key='esm_msr_wt', label='ESM-MSR (all GPU variants)', short='ESM-MSR (GPU)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.4, z=6, mem_col='vram_min_alloc_gb'),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, CPU RAM)', short='ESM-MSR (CPU RAM)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1, z=6, mem_col='ram_rss_peak_gb'),
    dict(key='esmc600m_msr_wt', label='ESMC-600M-MSR (WT / Dual)', short='ESMC-600M-MSR', color=C_ESMC600M, marker='H', hollow=False, ls='-', lw=2.2, z=5, mem_col='vram_min_alloc_gb'),
    dict(key='esmc6b_msr_wt', label='ESMC-6B-MSR (WT / Dual)', short='ESMC-6B-MSR', color=C_ESMC6B, marker='p', hollow=False, ls='-', lw=2.2, z=5, mem_col='vram_min_alloc_gb'),
]

MSR_SINGLE_SPECS = [
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5, z=6),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. / Marginal)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='esm_msr_wt_cpu', label='ESM-MSR (WT-view, 6-CPU)', color=C_ESM_MID, marker='s', hollow=True, ls=':', lw=2.1, z=6),
    dict(key='esm_msr_wt', label='ESM-MSR (WT-view, GPU)', color=C_ESM_BLACK, marker='s', hollow=True, ls='--', lw=2.2, z=6),
    dict(key='esmc600m_msr_dual', label='ESMC-600M-MSR (Dual-view)', color=C_ESMC600M, marker='H', hollow=False, ls='-', lw=2.1, z=5),
    dict(key='esmc600m_msr_wt', label='ESMC-600M-MSR (WT-view, GPU)', color=C_ESMC600M, marker='H', hollow=True, ls='--', lw=2.0, z=5),
    dict(key='esmc6b_msr_dual', label='ESMC-6B-MSR (Dual-view)', color=C_ESMC6B, marker='p', hollow=False, ls='-', lw=2.1, z=5),
    dict(key='esmc6b_msr_wt', label='ESMC-6B-MSR (WT-view, GPU)', color=C_ESMC6B, marker='p', hollow=True, ls='--', lw=2.0, z=5),
]

MSR_DOUBLE_SPECS = [
    dict(key='esm_msr_dual', label='ESM-MSR (Dual-view)', color=C_ESM_BLACK, marker='s', hollow=False, ls='-', lw=2.5, z=6),
    dict(key='esm_msr_indep', label='ESM-MSR (Indep. masking)', color=C_ESM_DARK, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='esm_msr_marg', label='ESM-MSR (Masked marginal)', color=C_ESM_LIGHT, marker='s', hollow=False, ls='-', lw=2.1, z=6),
    dict(key='esmc600m_msr_dual', label='ESMC-600M-MSR (Dual-view)', color=C_ESMC600M, marker='H', hollow=False, ls='-', lw=2.1, z=5),
    dict(key='esmc6b_msr_dual', label='ESMC-6B-MSR (Dual-view)', color=C_ESMC6B, marker='p', hollow=False, ls='-', lw=2.1, z=5),
]

MSR_PER_VAR_SPECS = [
    dict(key='esm_msr_dual', short='ESM-MSR', color=C_ESM_BLACK, marker='o', ls='-.', lw=2.3),
    dict(key='esmc600m_msr_dual', short='ESMC-600M-MSR', color=C_ESMC600M, marker='o', ls='-.', lw=2.3),
    dict(key='esmc6b_msr_dual', short='ESMC-6B-MSR', color=C_ESMC6B, marker='o', ls='-.', lw=2.3),
]

VRAM_TIERS = [16.0, 24.0, 32.0, 40.0]


def _plot_curve(ax, x, y, s, zorder=4, alpha=0.95, label=None, measured_mask=None):
    hollow = s.get('hollow', False)
    ms = 5.7 if 'esm_msr' in s['key'] else 5.2
    mfc = 'white' if hollow else s['color']
    mew = 1.5 if hollow else 0.7
    lbl = s['label'] if label is None else label
    if measured_mask is None:
        ax.plot(
            x, y,
            color=s['color'], ls=s['ls'], lw=s['lw'], alpha=alpha,
            marker=s['marker'], ms=ms, mfc=mfc, mec=s['color'], mew=mew,
            label=lbl, zorder=zorder,
        )
        return
    ax.plot(
        x, y,
        color=s['color'], ls=s['ls'], lw=s['lw'], alpha=alpha,
        marker='None', label=lbl, zorder=zorder,
    )
    mask_arr = np.asarray(measured_mask, dtype=bool)
    if np.any(mask_arr):
        ax.plot(
            np.asarray(x)[mask_arr], np.asarray(y)[mask_arr],
            color=s['color'], ls='none', alpha=alpha,
            marker=s['marker'], ms=ms, mfc=mfc, mec=s['color'], mew=mew,
            zorder=zorder + 0.1,
        )


def _fmt_dur(sec: float) -> str:
    if not np.isfinite(sec):
        return '—'
    if sec < 1:
        return f'{sec * 1e3:.0f} ms'
    if sec < 60:
        return f'{sec:.1f} s'
    if sec < 3600:
        return f'{sec / 60:.1f} m'
    if sec < 86400:
        return f'{sec / 3600:.1f} h'
    if sec < 86400 * 365:
        return f'{sec / 86400:.1f} d'
    return f'{sec / (86400 * 365):.1f} yr'


def _fmt_L(val: float) -> str:
    if not np.isfinite(val):
        return '—'
    if val >= 10000:
        return f'{val / 1000:.1f}k'
    if val >= 1000:
        return f'{val / 1000:.2f}k'
    return f'{int(round(val))}'


def load_all(in_dir: Path) -> pd.DataFrame:
    dfs = []
    for s in SPECS:
        p = in_dir / s['key'] / 'results.csv'
        if p.exists():
            dfs.append(pd.read_csv(p))
        else:
            jl = in_dir / s['key'] / 'results.jsonl'
            if jl.exists() and jl.stat().st_size > 0:
                dfs.append(pd.read_json(jl, lines=True))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_vram_ext(ext_dir: Path | None) -> pd.DataFrame:
    if ext_dir is None or not ext_dir.exists():
        return pd.DataFrame()
    dfs = []
    for p in sorted(ext_dir.glob('*/results.csv')):
        d = pd.read_csv(p)
        if not d.empty:
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_rosetta_empirical(csv_path: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load empirical Rosetta Cartesian ddG (3-iter) single-mutant runtimes across 317 PDBs and compute 6-CPU single/double estimates."""
    if csv_path is None or not csv_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    rdf = pd.read_csv(csv_path).dropna(subset=['L', 'runtime_s'])
    per_pdb = rdf.groupby('pdb', as_index=False).agg(L=('L', 'first'), n=('runtime_s', 'size'), med_s=('runtime_s', 'median'))
    # Standalone FireProt/S669 runs include 3 WT + 3 MUT iterations -> amortized per-mutant 1-CPU time = med_s / 2
    per_pdb['per_mut_1cpu_s'] = per_pdb['med_s'] / 2.0
    per_pdb['single_6cpu_s'] = 19.0 * per_pdb['L'] * per_pdb['per_mut_1cpu_s'] / 6.0
    per_pdb['double_6cpu_s'] = 361.0 * (per_pdb['L'] * (per_pdb['L'] - 1.0) / 2.0) * per_pdb['per_mut_1cpu_s'] / 6.0
    bins = np.array([20, 48, 96, 160, 256, 384, 512, 768], dtype=float)
    per_pdb['L_bin'] = pd.cut(per_pdb['L'], bins=bins)
    binned = per_pdb.groupby('L_bin', observed=True).agg(
        L=('L', 'median'),
        single_6cpu_s=('single_6cpu_s', 'median'),
        double_6cpu_s=('double_6cpu_s', 'median'),
        n_pdbs=('pdb', 'size'),
    ).dropna().reset_index(drop=True)
    return per_pdb, binned


def fit_final3_quadratic(L_obs: np.ndarray, V_obs: np.ndarray) -> tuple[float, float, float]:
    """Fit non-negative quadratic V(L) = a + b*L + c*L^2 to the final 3 empirical B=1 measurements."""
    L3 = L_obs[-3:]
    V3 = V_obs[-3:]
    X = np.column_stack([np.ones_like(L3), L3, L3 ** 2])
    coef, _ = nnls(X, V3)
    return float(coef[0]), float(coef[1]), float(coef[2])


def solve_L_for_vram(a: float, b: float, c: float, target_gb: float) -> float:
    if target_gb <= a:
        return np.nan
    if c > 1e-14:
        return float((-b + np.sqrt(b * b + 4.0 * c * (target_gb - a))) / (2.0 * c))
    if b > 1e-14:
        return float((target_gb - a) / b)
    return np.nan


def compute_vram_fits(df: pd.DataFrame, df_ext: pd.DataFrame, families: list[dict] | None = None) -> list[dict]:
    """Combine A4500 power-of-two points with the single 95%-cap next/half-step point and fit the final 3 points."""
    out = []
    for fam in (families if families is not None else VRAM_FAMILIES):
        key = fam['key']
        mem_col = fam.get('mem_col', 'vram_min_alloc_gb')
        sub = df[df['model'] == key].sort_values('seq_len')
        if sub.empty or mem_col not in sub.columns:
            continue
        ok = sub[(sub['status'] == 'ok') & sub[mem_col].notna()].copy()
        if ok.empty:
            continue

        L_a4500 = ok['seq_len'].to_numpy(dtype=float)
        V_a4500 = ok[mem_col].to_numpy(dtype=float)

        L_ext, V_ext = np.array([]), np.array([])
        if mem_col == 'vram_min_alloc_gb' and not df_ext.empty:
            esub = df_ext[(df_ext['model'] == key) & (df_ext['status'] == 'ok')].sort_values('seq_len')
            esub = esub[esub['seq_len'] > (L_a4500.max() if len(L_a4500) else 0)].head(1)
            if len(esub):
                L_ext = esub['seq_len'].to_numpy(dtype=float)
                V_ext = esub['vram_min_alloc_gb'].to_numpy(dtype=float)

        L_all = np.concatenate([L_a4500, L_ext])
        V_all = np.concatenate([V_a4500, V_ext])
        a, b, c = fit_final3_quadratic(L_all, V_all)
        tier_L = {int(t): solve_L_for_vram(a, b, c, t) for t in VRAM_TIERS}

        out.append(dict(
            fam=fam,
            L_all=L_all, V_all=V_all,
            a=a, b=b, c=c,
            tier_L=tier_L,
        ))
    return out


def compute_dual_per_variant_ms(df: pd.DataFrame, model_key: str = 'esm_msr_dual') -> pd.DataFrame:
    """Compute per-variant double-mutant inference cost (ms / variant = s / 1,000 variants)
    for a Dual-view MSR model across protein lengths L on RTX A4500 20 GB.

    At short lengths where double mutants are timed, `double_rate_vps` gives the exact rate.
    When exhaustive double-mutant screening exceeded the 24 h cap without a direct double probe,
    `single_rate_vps` (identical single-forward-pass-per-variant MT throughput, matching `double_rate_vps`
    within <=0.4%) gives the per-variant cost.
    """
    sub = df[(df['model'] == model_key) & (df['status'] == 'ok')].sort_values('seq_len').copy()
    rows = []
    for _, r in sub.iterrows():
        L = float(r['seq_len'])
        dr = r.get('double_rate_vps', np.nan)
        sr = r.get('single_rate_vps', np.nan)
        if pd.notna(dr) and float(dr) > 0:
            rate = float(dr)
            source = 'double_rate_vps'
        elif pd.notna(sr) and float(sr) > 0:
            rate = float(sr)
            source = 'single_rate_vps'
        else:
            continue
        rows.append(dict(
            seq_len=L,
            rate_vps=rate,
            ms_per_var=1000.0 / rate,
            s_per_1k=1000.0 / rate,
            source=source,
        ))
    return pd.DataFrame(rows)


def _draw_vram_panel(ax_vram, fits: list[dict], *, nature_spec: bool = False, tile_y: float | None = None, narrow: bool = False) -> None:
    """Draw Minimum VRAM (B=1) vs Protein Length L panel."""
    fs_ann = 12.6 if nature_spec else 7.5
    fs_tile = 12.4 if nature_spec else 7.2
    fs_tick = 12.8 if nature_spec else 7.8
    fs_lbl = 14.2 if nature_spec else None
    max_L_vram = 65536.0
    xt_vram = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    for f in fits:
        fam = f['fam']
        z = fam['z']
        hollow = fam.get('hollow', False)
        ax_vram.plot(
            f['L_all'], f['V_all'],
            color=fam['color'], ls=fam['ls'], lw=fam['lw'], alpha=0.95,
            marker=fam['marker'], ms=5.6 if 'esm_msr' in fam['key'] else 5.0,
            mfc='white' if hollow else fam['color'],
            mec=fam['color'], mew=1.5 if hollow else 0.7,
            label=fam['label'], zorder=z,
        )
        L_start = float(f['L_all'][-1])
        V_start = float(f['V_all'][-1])
        L_end = solve_L_for_vram(f['a'], f['b'], f['c'], 44.0)
        if np.isfinite(L_end) and L_end > L_start:
            L_grid = np.geomspace(L_start, min(L_end, max_L_vram * 1.15), 80)
            V_grid = f['a'] + f['b'] * L_grid + f['c'] * (L_grid ** 2)
            V_grid = V_grid + (V_start - V_grid[0]) * np.exp(-3.0 * (L_grid - L_start) / max(1.0, L_end - L_start))
            ax_vram.plot(L_grid, V_grid, color=fam['color'], ls='--', lw=1.4, alpha=0.62, zorder=z - 1)

    lbl_bg = dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.8)
    tier_specs = (
        [
            (16.0, '#777777', ':',  28, 'left'),
            (24.0, '#666666', '--', 28, 'left'),
            (32.0, '#444444', '--', 28, 'left'),
            (40.0, '#222222', '-',  28, 'left'),
        ]
        if nature_spec else
        [
            (16.0, '#777777', ':',  28,           'left'),
            (24.0, '#666666', '--', 28,           'left'),
            (32.0, '#444444', '--', 65536 * 1.18, 'right'),
            (40.0, '#222222', '-',  65536 * 1.18, 'right'),
        ]
    )
    for tv, col, lstyle, x_pos, ha_s in tier_specs:
        ax_vram.axhline(tv, color=col, ls=lstyle, lw=1.0, alpha=0.82, zorder=2)
        ax_vram.text(
            x_pos, tv + 0.45, f'{int(tv)} GB', fontsize=fs_ann, color=col,
            fontweight='bold', ha=ha_s, va='bottom', bbox=lbl_bg, zorder=9,
        )

    ax_vram.axvspan(2048, max_L_vram * 1.30, color='#f2f2f2', zorder=0)
    ax_vram.axvline(2048, color='#aaaaaa', ls=':', lw=0.9, zorder=1)
    if nature_spec:
        ax_vram.text(
            65536 * (1.24 if narrow else 1.12), 0.7 if narrow else 5.2, 'tiled\nextensions',
            fontsize=fs_tile, color='#666666', va='bottom' if narrow else 'center', ha='right', linespacing=0.92, zorder=8,
        )
    else:
        ax_vram.text(2048 * 1.12, 11.2 if tile_y is None else tile_y, 'tiled\nextensions', fontsize=fs_tile, color='#777777', va='center', ha='left')

    ax_vram.set_xscale('log')
    ax_vram.set_xlim(24, max_L_vram * 1.30)
    ax_vram.set_ylim(0, 44.5)
    ax_vram.set_xticks(xt_vram)
    if nature_spec:
        ax_vram.set_xticklabels(
            [f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_vram],
            fontsize=fs_tick, rotation=45, ha='right', rotation_mode='anchor',
        )
        ax_vram.tick_params(axis='y', labelsize=fs_tick)
    else:
        ax_vram.set_xticklabels([f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_vram], fontsize=fs_tick, rotation=30, ha='right')
    ax_vram.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_vram.set_xlabel('Protein length $L$ (residues, log scale)', fontsize=fs_lbl)
    ax_vram.set_ylabel('Minimum peak VRAM / CPU RAM at $B=1$ (GB)', fontsize=fs_lbl)
    ax_vram.grid(True, color=style.GRID, lw=0.6, zorder=0)


def _draw_singles_panel(
    ax_1m,
    df: pd.DataFrame,
    rosetta_pdb: pd.DataFrame | None = None,
    rosetta_bin: pd.DataFrame | None = None,
    *,
    nature_spec: bool = False,
    specs: list[dict] | None = None,
    max_L_scr: float = 32768.0,
    markers_only_measured: bool = False,
) -> None:
    """Draw full single-mutant screen time (19L variants) vs Protein Length L."""
    fs_ann = 12.5 if nature_spec else 7.3
    fs_tick = 12.8 if nature_spec else 7.8
    fs_lbl = 14.2 if nature_spec else None
    xt_scr = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    if max_L_scr >= 65536.0:
        xt_scr.append(65536)
    for s in (specs if specs is not None else SINGLE_SPECS):
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['single_screen_s'].notna() & (sub['single_screen_s'] > 0)]
        if ok.empty:
            continue
        mm = (
            ok['single_screen_method'].astype(str).isin(('measured_full', 'measured_full_cpu')).to_numpy()
            if (markers_only_measured and 'single_screen_method' in ok.columns) else None
        )
        _plot_curve(ax_1m, ok['seq_len'], ok['single_screen_s'], s, zorder=s['z'], measured_mask=mm)
    c_ros = BY_NAME['Rosetta'].color
    if rosetta_pdb is not None and not rosetta_pdb.empty:
        ax_1m.scatter(
            rosetta_pdb['L'], rosetta_pdb['single_6cpu_s'],
            s=11, marker='o', color=c_ros, alpha=0.20, edgecolors='none', zorder=2,
        )
    if rosetta_bin is not None and not rosetta_bin.empty:
        ax_1m.plot(
            rosetta_bin['L'], rosetta_bin['single_6cpu_s'],
            color=c_ros, ls='--', lw=2.1, alpha=0.95,
            marker='o', ms=5.4, mfc=c_ros, mec=c_ros, mew=0.7,
            label='Rosetta (Cartesian ddG, 6-CPU est.)', zorder=5,
        )
    ax_1m.axvspan(2048, max_L_scr * 1.30, color='#f2f2f2', zorder=0)
    ax_1m.axvline(2048, color='#aaaaaa', ls=':', lw=0.9, zorder=1)
    for yref, txt in [(0.1, '0.1 s'), (1.0, '1 s'), (60.0, '1 min'), (3600.0, '1 h'), (86400.0, '1 d'), (86400.0 * 30, '1 mo')]:
        ax_1m.axhline(yref, color='#888888', ls=':', lw=0.75, zorder=1)
        ax_1m.text(max_L_scr * 1.15, yref * 1.18, txt, fontsize=fs_ann, color='#666666', ha='right')
    ax_1m.set_xscale('log')
    ax_1m.set_yscale('log')
    ax_1m.set_xlim(24, max_L_scr * 1.30)
    ax_1m.set_ylim(5e-3, 8e6)
    ax_1m.set_xticks(xt_scr)
    if nature_spec:
        ax_1m.set_xticklabels(
            [f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr],
            fontsize=fs_tick, rotation=45, ha='right', rotation_mode='anchor',
        )
        ax_1m.tick_params(axis='y', labelsize=fs_tick)
    else:
        ax_1m.set_xticklabels([f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr], fontsize=fs_tick, rotation=30, ha='right')
    ax_1m.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_1m.set_xlabel('Protein length $L$ (residues, log scale)', fontsize=fs_lbl)
    ax_1m.set_ylabel('Single-mutant screen ($19L$) time (s)', fontsize=fs_lbl)
    ax_1m.grid(True, color=style.GRID, lw=0.6, zorder=0)


def _draw_doubles_panel(
    ax_2m,
    df: pd.DataFrame,
    rosetta_bin: pd.DataFrame | None = None,
    show_per_var: bool = True,
    *,
    nature_spec: bool = False,
    specs: list[dict] | None = None,
    wt_specs: list[dict] | None = None,
    per_var_specs: list[dict] | None = None,
    max_L_scr: float = 32768.0,
    markers_only_measured: bool = False,
):
    """Draw full double-mutant screen time (left y-axis) plus Dual-view per-variant cost (right y-axis)."""
    fs_cap = 12.4 if nature_spec else 7.5
    fs_ann = 12.5 if nature_spec else 7.1
    fs_call = 12.8 if nature_spec else 7.4
    fs_tick = 12.8 if nature_spec else 7.8
    fs_rtick = 12.8 if nature_spec else 8.0
    fs_lbl = 14.2 if nature_spec else None
    fs_rlbl = 14.0 if nature_spec else 8.8
    xt_scr = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    if max_L_scr >= 65536.0:
        xt_scr.append(65536)
    CAP_24H = 86400.0
    c_ros = BY_NAME['Rosetta'].color

    for s in (specs if specs is not None else DOUBLE_SPECS):
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['double_screen_s'].notna() & (sub['double_screen_s'] > 0)]
        if ok.empty:
            continue
        above = ok[ok['double_screen_s'] >= CAP_24H]
        if len(above):
            cutoff_L = float(above['seq_len'].iloc[0])
            ok_plot = ok[ok['seq_len'] <= cutoff_L]
        else:
            ok_plot = ok
        mm = (
            ok_plot['double_screen_method'].astype(str).isin(('measured_full', 'measured_full_cpu')).to_numpy()
            if (markers_only_measured and 'double_screen_method' in ok_plot.columns) else None
        )
        _plot_curve(ax_2m, ok_plot['seq_len'], ok_plot['double_screen_s'], s, zorder=s['z'], measured_mask=mm)
    if rosetta_bin is not None and not rosetta_bin.empty:
        r0 = rosetta_bin.iloc[0]
        ax_2m.plot(
            [float(r0['L'])], [float(r0['double_6cpu_s'])],
            color=c_ros, ls='none', marker='o', ms=6.0, mfc=c_ros, mec=c_ros, mew=0.8, zorder=5,
        )
    if wt_specs is None:
        wt_ok = df[(df['model'] == 'esm_msr_wt') & (df['status'] == 'ok')].sort_values('seq_len')
        if len(wt_ok):
            wt_spec = next(s for s in SINGLE_SPECS if s['key'] == 'esm_msr_wt')
            _plot_curve(ax_2m, wt_ok['seq_len'], wt_ok['single_screen_s'], wt_spec, zorder=5, alpha=0.90, label='ESM-MSR WT-view (additive only)')
    else:
        for ws in wt_specs:
            wt_ok = df[(df['model'] == ws['key']) & (df['status'] == 'ok')].sort_values('seq_len')
            if len(wt_ok):
                mm_wt = (
                    wt_ok['single_screen_method'].astype(str).isin(('measured_full', 'measured_full_cpu')).to_numpy()
                    if (markers_only_measured and 'single_screen_method' in wt_ok.columns) else None
                )
                _plot_curve(ax_2m, wt_ok['seq_len'], wt_ok['single_screen_s'], ws, zorder=ws['z'], alpha=0.90, measured_mask=mm_wt)

    ax_2m.axvspan(2048, max_L_scr * 1.30, color='#f2f2f2', zorder=0)
    ax_2m.axvline(2048, color='#aaaaaa', ls=':', lw=0.9, zorder=1)
    ax_2m.axhline(CAP_24H, color=style.RING, ls='--', lw=1.3, zorder=7)
    ax_2m.axhspan(CAP_24H, 2e7, color=style.RING, alpha=0.07, zorder=0)
    ax_2m.text(
        0.41 if nature_spec else 0.84, 0.962,
        '24 h cap\n(exhaustive impractical)' if nature_spec else '24 h cap (exhaustive impractical)',
        transform=ax_2m.transAxes, fontsize=fs_cap, color=style.RING, fontweight='bold',
        va='top', ha='center' if nature_spec else 'right',
        bbox=dict(boxstyle='round,pad=0.22', facecolor='#fdf2f2', edgecolor=style.RING, alpha=0.92, lw=0.6),
        zorder=10,
    )
    x_dur_lbl = (max_L_scr * 0.68) if (per_var_specs is not None and max_L_scr >= 65536.0) else (max_L_scr * 1.12)
    for yref, txt in [(1.0, '1 s'), (60.0, '1 min'), (3600.0, '1 h'), (86400.0, '24 h'), (86400.0 * 30, '1 mo')]:
        if yref != CAP_24H:
            ax_2m.axhline(yref, color='#888888', ls=':', lw=0.75, zorder=1)
        ax_2m.text(x_dur_lbl, yref * 1.18, txt, fontsize=fs_ann, color=style.RING if yref == CAP_24H else '#666666', ha='right')
    ax_2m.set_xscale('log')
    ax_2m.set_yscale('log')
    ax_2m.set_xlim(24, max_L_scr * 1.30)
    ax_2m.set_ylim(2e-2, 2e7)
    ax_2m.set_xticks(xt_scr)
    if nature_spec:
        ax_2m.set_xticklabels(
            [f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr],
            fontsize=fs_tick, rotation=45, ha='right', rotation_mode='anchor',
        )
        ax_2m.tick_params(axis='y', labelsize=fs_tick)
    else:
        ax_2m.set_xticklabels([f'{v // 1024}k' if v >= 8192 else str(v) for v in xt_scr], fontsize=fs_tick, rotation=30, ha='right')
    ax_2m.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_2m.set_xlabel('Protein length $L$ (residues, log scale)', fontsize=fs_lbl)
    ax_2m.set_ylabel('Double-mutant screen ($361\\binom{L}{2}$) time (s)', fontsize=fs_lbl)
    ax_2m.grid(True, color=style.GRID, lw=0.6, zorder=0)

    ax_r = None
    if show_per_var and per_var_specs is not None:
        c_axis = '#2b2b2b'
        ax_r = ax_2m.twinx()
        ax_r.set_yscale('log')
        ax_r.set_ylim(0.25, 2.5e5)
        ax_r.set_yticks([1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
        ax_r.set_yticklabels(['1 ms', '10 ms', '100 ms', '1 s', '10 s', '100 s'], fontsize=fs_rtick, color=c_axis)
        ax_r.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax_r.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax_r.spines['right'].set_visible(True)
        ax_r.spines['right'].set_color(c_axis)
        ax_r.spines['right'].set_linewidth(1.1)
        ax_r.spines['top'].set_visible(False)
        ax_r.spines['left'].set_visible(False)
        ax_r.spines['bottom'].set_visible(False)
        ax_r.tick_params(axis='y', colors=c_axis, which='both', labelsize=fs_rtick)
        ax_r.set_ylabel(
            'Dual-view per-variant cost (dash-dot ●)',
            color=c_axis, fontsize=fs_rlbl, fontweight='semibold', labelpad=5,
        )

        halo = [pe.Stroke(linewidth=4.2, foreground='white', alpha=0.92), pe.Normal()]
        # Offset annotation placements in open whitespace, color-matched to parent model
        callouts = {
            ('esmc600m_msr_dual', 256.0): ((5500.0, 0.62), 'center', -0.06, lambda v: f'{v:.1f} ms'),
            ('esm_msr_dual', 256.0): ((22000.0, 1.35), 'center', -0.08, lambda v: f'{v:.1f} ms'),
            ('esmc6b_msr_dual', 256.0): ((560.0, 340.0), 'center', 0.10, lambda v: f'{v:.1f} ms'),
            ('esm_msr_dual', 1024.0): ((640.0, 1250.0), 'center', -0.10, lambda v: f'{v:.0f} ms'),
            ('esmc600m_msr_dual', 65536.0): ((24000.0, 2200.0), 'center', 0.10, lambda v: f'{v / 1000.0:.1f} s'),
            ('esmc6b_msr_dual', 65536.0): ((15000.0, 42000.0), 'center', -0.08, lambda v: f'{v / 1000.0:.1f} s'),
        }
        for pvs in per_var_specs:
            pv = compute_dual_per_variant_ms(df, model_key=pvs['key'])
            if pv.empty:
                continue
            col = pvs['color']
            ax_r.plot(
                pv['seq_len'], pv['ms_per_var'],
                color=col, ls=pvs['ls'], lw=pvs['lw'], alpha=0.96,
                marker=pvs['marker'], ms=5.5, mfc=col, mec='white', mew=0.95,
                path_effects=halo, zorder=12,
                label=f"{pvs['short']} per-variant cost (right axis)",
            )
            call_bg = dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor=col, alpha=0.95, lw=0.75)
            for _, rr in pv.iterrows():
                ck = (pvs['key'], float(rr['seq_len']))
                if ck not in callouts:
                    continue
                xytext, ha_s, rad, fmt_fn = callouts[ck]
                ax_r.annotate(
                    fmt_fn(float(rr['ms_per_var'])),
                    xy=(float(rr['seq_len']), float(rr['ms_per_var'])),
                    xytext=xytext,
                    fontsize=fs_call, fontweight='bold', color=col,
                    ha=ha_s, va='center', bbox=call_bg,
                    arrowprops=dict(
                        arrowstyle='->', color=col, lw=0.95,
                        connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=4,
                    ),
                    zorder=13,
                )
    elif show_per_var:
        pv = compute_dual_per_variant_ms(df)
        if not pv.empty:
            ax_r = ax_2m.twinx()
            ax_r.set_yscale('log')
            ax_r.set_ylim(0.3, 3.0e3)
            ax_r.set_yticks([1.0, 10.0, 100.0, 1000.0])
            ax_r.set_yticklabels(['1', '10', '100', '1,000'], fontsize=fs_rtick, color=C_PER_VAR)
            ax_r.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
            ax_r.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax_r.spines['right'].set_visible(True)
            ax_r.spines['right'].set_color(C_PER_VAR)
            ax_r.spines['right'].set_linewidth(1.1)
            ax_r.spines['top'].set_visible(False)
            ax_r.spines['left'].set_visible(False)
            ax_r.spines['bottom'].set_visible(False)
            ax_r.tick_params(axis='y', colors=C_PER_VAR, which='both', labelsize=fs_rtick)
            ax_r.set_ylabel(
                'ESM-MSR Dual-view per-variant cost (ms)',
                color=C_PER_VAR, fontsize=fs_rlbl, fontweight='semibold', labelpad=5,
            )

            # Distinct crimson-magenta curve with white halo casing + clean circle markers
            halo = [pe.Stroke(linewidth=4.8, foreground='white', alpha=0.92), pe.Normal()]
            ax_r.plot(
                pv['seq_len'], pv['ms_per_var'],
                color=C_PER_VAR, ls='-', lw=2.6, alpha=0.98,
                marker='o', ms=6.2, mfc=C_PER_VAR, mec='white', mew=1.1,
                path_effects=halo, zorder=12,
                label='ESM-MSR Dual-view per-variant cost (right axis)',
            )
            # Clean ms-only annotations in open space (zero data blocked):
            #   1) L = 256 (typical protein length): long connecting line into open lower-right white space
            #   2) L = 1,024: placed cleanly inside the red impractical zone above the 24 h cap
            call_bg = dict(boxstyle='round,pad=0.20', facecolor='white', edgecolor=C_PER_VAR, alpha=0.95, lw=0.75)
            r_mid = pv[pv['seq_len'] == 256.0]
            if not r_mid.empty:
                rm = r_mid.iloc[0]
                ax_r.annotate(
                    f"{rm['ms_per_var']:.1f} ms",
                    xy=(float(rm['seq_len']), float(rm['ms_per_var'])),
                    xytext=(3400.0, 2.2),
                    fontsize=fs_call, fontweight='bold', color=C_PER_VAR,
                    ha='center', va='center', bbox=call_bg,
                    arrowprops=dict(
                        arrowstyle='->', color=C_PER_VAR, lw=1.05,
                        connectionstyle='arc3,rad=-0.10', shrinkA=2, shrinkB=5,
                    ),
                    zorder=13,
                )
            r_hi = pv.iloc[-1]
            ax_r.annotate(
                f"{r_hi['ms_per_var']:.0f} ms",
                xy=(float(r_hi['seq_len']), float(r_hi['ms_per_var'])),
                xytext=(3600.0, 520.0) if nature_spec else (1550.0, 680.0),
                fontsize=fs_call, fontweight='bold', color=C_PER_VAR,
                ha='center' if nature_spec else 'left', va='center', bbox=call_bg,
                arrowprops=dict(
                    arrowstyle='->', color=C_PER_VAR, lw=1.05,
                    connectionstyle='arc3,rad=0.10' if nature_spec else 'arc3,rad=0.0',
                    shrinkA=2, shrinkB=5,
                ),
                zorder=13,
            )
    return ax_r


def _build_legend_handles(panel_mode: str = 'fig5') -> list[Line2D]:
    """Return unified legend handles with panel cross-references for either fig5 (c-e) or 3-panel (a-c)."""
    p_vram, p_1m, p_2m = ('c', 'd', 'e') if panel_mode == 'fig5' else ('a', 'b', 'c')
    return [
        Line2D([0], [0], color=C_ESM_BLACK, marker='s', ms=5.6, mfc=C_ESM_BLACK, mec=C_ESM_BLACK, ls='-', lw=2.4, label=f'ESM-MSR (Dual-view; {p_vram}: all GPU)'),
        Line2D([0], [0], color=C_ESM_DARK, marker='s', ms=5.5, mfc=C_ESM_DARK, mec=C_ESM_DARK, ls='-', lw=2.1, label=f'ESM-MSR (Indep. masking; {p_1m}: +Marginal)'),
        Line2D([0], [0], color=C_ESM_LIGHT, marker='s', ms=5.5, mfc=C_ESM_LIGHT, mec=C_ESM_LIGHT, ls='-', lw=2.1, label=f'ESM-MSR (Masked marginal, {p_2m})'),
        Line2D([0], [0], color=C_ESM_BLACK, marker='s', ms=5.5, mfc='white', mec=C_ESM_BLACK, mew=1.5, ls='--', lw=2.2, label=f'ESM-MSR (WT-view, GPU; {p_2m}: additive only)'),
        Line2D([0], [0], color=C_ESM_MID, marker='s', ms=5.5, mfc='white', mec=C_ESM_MID, mew=1.5, ls=':', lw=2.1, label=f'ESM-MSR (WT-view, 6-core CPU, {p_vram}–{p_1m})'),
        Line2D([0], [0], color=C_PER_VAR, marker='o', ms=6.0, mfc=C_PER_VAR, mec='white', mew=1.0, ls='-', lw=2.5, label=f'ESM-MSR Dual-view per-variant ({p_2m}, right axis)'),
        Line2D([0], [0], color=BY_NAME['SPURS'].color, marker='s', ms=5.2, mfc=BY_NAME['SPURS'].color, mec=BY_NAME['SPURS'].color, ls='-', lw=2.0, label=f'SPURS-multi (hollow: single, {p_1m})'),
        Line2D([0], [0], color=BY_NAME['ThermoMPNN'].color, marker='s', ms=5.4, mfc=BY_NAME['ThermoMPNN'].color, mec=BY_NAME['ThermoMPNN'].color, ls='-', lw=2.0, label='ThermoMPNN-D (hollow: single SSM)'),
        Line2D([0], [0], color=BY_NAME['ProteinMPNN'].color, marker='^', ms=5.4, mfc=BY_NAME['ProteinMPNN'].color, mec=BY_NAME['ProteinMPNN'].color, ls='-.', lw=2.0, label='ProteinMPNN (zero-shot)'),
        Line2D([0], [0], color=BY_NAME['MutateEverything'].color, marker='s', ms=5.4, mfc=BY_NAME['MutateEverything'].color, mec=BY_NAME['MutateEverything'].color, ls='-', lw=2.0, label=f'Mutate Everything (St2; {p_vram}–{p_1m}: St1/St2)'),
        Line2D([0], [0], color=BY_NAME['ProSST'].color, marker='^', ms=5.4, mfc=BY_NAME['ProSST'].color, mec=BY_NAME['ProSST'].color, ls=':', lw=2.0, label=f'ProSST-2048 (zero-shot, {p_vram}–{p_1m})'),
        Line2D([0], [0], color=BY_NAME['GeoDDG-3D'].color, marker='o', ms=5.4, mfc=BY_NAME['GeoDDG-3D'].color, mec=BY_NAME['GeoDDG-3D'].color, ls='--', lw=2.1, label=f'GeoDDG-3D (FASPR, {p_1m}–{p_2m})'),
        Line2D([0], [0], color=BY_NAME['Rosetta'].color, marker='o', ms=5.4, mfc=BY_NAME['Rosetta'].color, mec=BY_NAME['Rosetta'].color, ls='--', lw=2.1, label=f'Rosetta (6-CPU est., {p_1m}–{p_2m})'),
        Line2D([0], [0], color='#555555', ls='--', lw=1.4, label=f'Panel {p_vram}: final-3-point quadratic fit to 40 GB'),
    ]


def plot_scaling(
    df: pd.DataFrame,
    df_ext: pd.DataFrame,
    out_dir: Path,
    rosetta_pdb: pd.DataFrame | None = None,
    rosetta_bin: pd.DataFrame | None = None,
) -> tuple[Path, list[dict]]:
    """Generate the standalone 1x3 resource-scaling figure under 10_inference_resources/."""
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.8))
    ax_vram, ax_1m, ax_2m = axes
    fits = compute_vram_fits(df, df_ext)

    _draw_vram_panel(ax_vram, fits)
    _draw_singles_panel(ax_1m, df, rosetta_pdb=rosetta_pdb, rosetta_bin=rosetta_bin)
    _draw_doubles_panel(ax_2m, df, rosetta_bin=rosetta_bin, show_per_var=True)

    fig.tight_layout(rect=(0.005, 0.155, 0.992, 0.945), w_pad=2.8)
    fig.canvas.draw()
    y_lbl = max(ax.get_position().y1 for ax in axes) + 0.042
    for ax_p, letter in zip(axes, ('a', 'b', 'c')):
        pos = ax_p.get_position()
        x_lbl = max(0.005, pos.x0 - 0.042)
        fig.text(x_lbl, y_lbl, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    fig.legend(
        handles=_build_legend_handles(panel_mode='3panel'),
        loc='upper center', bbox_to_anchor=(0.5, 0.148),
        ncol=5, fontsize=7.4, frameon=False, columnspacing=1.0,
    )

    stem = out_dir / '03_size_scaling_vram_and_screening_a4500'
    style.save(fig, stem, close=True)
    return stem, fits


def _draw_panel_a_3d(ax_a, img_3d: np.ndarray, *, callout_fs: float = 13.6) -> None:
    """Render Panel a: zoomed 3D ChimeraX structure of FecA domain (2D1U, 72 aa) with vector callouts."""
    H3, W3 = img_3d.shape[:2]
    ax_a.imshow(img_3d, interpolation='lanczos')
    ax_a.set_xlim(0, W3)
    ax_a.set_ylim(H3, 0)
    ax_a.set_aspect('equal', adjustable='box')
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.set_facecolor('white')

    # Vector mutation callout labels placed strictly OUTSIDE the protein silhouette (zero residues blocked)
    # Coordinates are fractions of the cropped (W3, H3) 3D image
    mut_lbl_bg = dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='#1b7837', alpha=0.94, lw=0.75)
    mut_callouts = [
        # (label, (tip_x_frac, tip_y_frac), (txt_x_frac, txt_y_frac), ha, rad)
        ('S20F (+1.26)', (0.408, 0.195), (0.015, 0.145), 'left', 0.0),
        ('E46W (+1.19)', (0.438, 0.495), (0.015, 0.710), 'left', 0.12),
        ('S25I (+1.00)', (0.788, 0.285), (0.988, 0.165), 'right', 0.0),
        ('P62Y (+0.79)', (0.728, 0.352), (0.988, 0.445), 'right', 0.0),
        ('D10W (+1.01)', (0.618, 0.440), (0.988, 0.755), 'right', -0.18),
    ]
    for txt, (tx, ty), (lx, ly), ha_s, rad in mut_callouts:
        ap_kw = dict(arrowstyle='->', color='#1b7837', lw=1.1, shrinkA=1, shrinkB=3)
        if rad != 0.0:
            ap_kw['connectionstyle'] = f'arc3,rad={rad}'
        ax_a.annotate(
            txt,
            xy=(tx * W3, ty * H3),
            xytext=(lx * W3, ly * H3),
            fontsize=callout_fs, fontweight='bold', color='#14532d',
            ha=ha_s, va='center', bbox=mut_lbl_bg,
            arrowprops=ap_kw,
            zorder=10,
        )


def _draw_panel_b_gui(ax_gui, img_gui: np.ndarray) -> None:
    """Render Panel b: crisp HiDPI ChimeraX-ESM-MSR Visualization GUI capture."""
    ax_gui.imshow(img_gui, interpolation='lanczos')
    ax_gui.set_xticks([])
    ax_gui.set_yticks([])
    for sp in ax_gui.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor('#b8c0cc')
        sp.set_linewidth(0.85)
    ax_gui.set_facecolor('white')


def plot_figure5(
    df: pd.DataFrame,
    df_ext: pd.DataFrame,
    main_text_dir: Path,
    panel_a_img: Path,
    panel_b_gui_img: Path | None = None,
    rosetta_pdb: pd.DataFrame | None = None,
    rosetta_bin: pd.DataFrame | None = None,
    *,
    layout: str = 'balanced',
    out_stem: Path | None = None,
) -> tuple[Path, list[dict]]:
    """Generate Main Figure 5 in a 3-row Nature Methods full-page layout (180 x <=247 mm):
      a: ChimeraX-ESM-MSR post-screening 3D visualization of E. coli FecA signaling domain
         (2D1U, 72 aa; AlphaFold structure from the Homology-Restricted MegaScale test set;
         WT-only screen, PRGn backbone coloring by per-position best additive ddG, top 5
         stabilizing non-Cys/Pro single mutants >= +0.75 kcal/mol + 3.5 A nearby contacting
         WT residues)
      b: ChimeraX-ESM-MSR Visualization GUI tab (3x HiDPI capture), spanning Rows 1 and 2 on
         the right so embedded GUI text exceeds Nature Methods' 5 pt print floor (~5.3 pt)
      c: Minimum peak allocated GPU VRAM / CPU RAM at B=1 vs protein length L
      d: Full single-mutant screen (19L variants) time vs protein length L
      e: Full double-mutant screen time (left axis) + ESM-MSR Dual-view per-variant cost in ms (right axis)

    Supported ``layout`` variants:
      - ``'balanced'`` (default): Row 1 = a | b(top); Row 2 = c | b(bot); Row 3 = d | e; bottom legend.
      - ``'literal'``: Row 1 = a | b(top); Row 2 = c, d | b(bot); Row 3 = e | right-side legend.
    """
    if layout not in ('balanced', 'literal'):
        raise ValueError(f"Unknown Figure 5 layout {layout!r}; choose 'balanced' or 'literal'")
    if not panel_a_img.exists():
        raise FileNotFoundError(f'Missing Panel a screenshot: {panel_a_img}')
    if panel_b_gui_img is None or not panel_b_gui_img.exists():
        raise FileNotFoundError(f'Missing Panel b GUI screenshot: {panel_b_gui_img}')

    img_raw = mpimg.imread(str(panel_a_img))
    # Trim unused white strip at top of 2000x2200 render so 2D1U fills the vertical canvas generously
    crop_top = int(round(img_raw.shape[0] * 0.145))
    img_3d = img_raw[crop_top:, :, :]
    H3, W3 = img_3d.shape[:2]

    img_gui = mpimg.imread(str(panel_b_gui_img))
    Hg, Wg = img_gui.shape[:2]

    fig_w_in, fig_h_in = 17.0, 23.2
    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    fits = compute_vram_fits(df, df_ext)

    # Panel b (GUI) spans Rows 1 and 2 on the right side at exact image aspect ratio
    gui_y1 = 0.976
    gui_y0 = 0.304 if layout == 'balanced' else 0.308
    gui_h = gui_y1 - gui_y0
    gui_w = gui_h * (fig_h_in / fig_w_in) * (Wg / Hg)
    gui_x1 = 0.986
    gui_x0 = gui_x1 - gui_w

    # Panel a (3D structure) occupies Row 1 left at exact aspect ratio
    a_slot_x0 = 0.012
    a_slot_x1 = gui_x0 - 0.022
    a_slot_y0 = 0.620
    a_slot_y1 = gui_y1
    a_slot_h = a_slot_y1 - a_slot_y0
    a_slot_w = a_slot_x1 - a_slot_x0
    w_3d_at_h = a_slot_h * (fig_h_in / fig_w_in) * (W3 / H3)
    if w_3d_at_h <= a_slot_w:
        actual_a_h = a_slot_h
        actual_a_w = w_3d_at_h
    else:
        actual_a_w = a_slot_w
        actual_a_h = actual_a_w / ((fig_h_in / fig_w_in) * (W3 / H3))
    a_x0 = a_slot_x0 + 0.5 * (a_slot_w - actual_a_w)
    a_y0 = a_slot_y0 + 0.5 * (a_slot_h - actual_a_h)

    ax_a = fig.add_axes([a_x0, a_y0, actual_a_w, actual_a_h])
    ax_gui = fig.add_axes([gui_x0, gui_y0, gui_w, gui_h])
    _draw_panel_a_3d(ax_a, img_3d, callout_fs=13.4)
    _draw_panel_b_gui(ax_gui, img_gui)

    if layout == 'balanced':
        # Row 2 left: Panel c (VRAM / CPU RAM), x-label aligns flush with bottom of Panel b (GUI)
        ax_vram = fig.add_axes([0.068, 0.358, gui_x0 - 0.036 - 0.068, 0.228])
        # Row 3 full width: Panels d (Singles) and e (Doubles + right y-axis) side by side
        gs_r3 = fig.add_gridspec(
            1, 2,
            left=0.068, right=0.922, bottom=0.106, top=0.280,
            wspace=0.24,
        )
        ax_1m = fig.add_subplot(gs_r3[0, 0])
        ax_2m = fig.add_subplot(gs_r3[0, 1])

        _draw_vram_panel(ax_vram, fits, nature_spec=True)
        _draw_singles_panel(ax_1m, df, rosetta_pdb=rosetta_pdb, rosetta_bin=rosetta_bin, nature_spec=True)
        _draw_doubles_panel(ax_2m, df, rosetta_bin=rosetta_bin, show_per_var=True, nature_spec=True)
        fig.canvas.draw()

        pos_c = ax_vram.get_position()
        pos_d = ax_1m.get_position()
        pos_e = ax_2m.get_position()
        y_row0 = gui_y1 + 0.015
        y_row1 = pos_c.y1 + 0.024
        y_row2 = max(pos_d.y1, pos_e.y1) + 0.020
        letters = [
            (0.008, y_row0, 'a'),
            (gui_x0 - 0.002, y_row0, 'b'),
            (0.008, y_row1, 'c'),
            (0.008, y_row2, 'd'),
            (max(0.010, pos_e.x0 - 0.056), y_row2, 'e'),
        ]
        for x_l, y_l, letter in letters:
            fig.text(x_l, y_l, letter, ha='left', va='top', fontsize=19.2, fontweight='bold')

        fig.legend(
            handles=_build_legend_handles(panel_mode='fig5'),
            loc='upper center', bbox_to_anchor=(0.50, 0.056),
            ncol=4, fontsize=12.1, frameon=False,
            columnspacing=0.92, handlelength=1.45, handletextpad=0.34, labelspacing=0.32,
        )
    else:
        # 'literal': Row 2 left = Panels c (VRAM) & d (Singles) side-by-side; Row 3 = Panel e (left) + Legend (right)
        gs_r2 = fig.add_gridspec(
            1, 2,
            left=0.064, right=gui_x0 - 0.018, bottom=0.360, top=0.588,
            wspace=0.40,
        )
        ax_vram = fig.add_subplot(gs_r2[0, 0])
        ax_1m = fig.add_subplot(gs_r2[0, 1])
        ax_2m = fig.add_axes([0.064, 0.056, 0.422, 0.218])

        _draw_vram_panel(ax_vram, fits, nature_spec=True, narrow=True)
        _draw_singles_panel(ax_1m, df, rosetta_pdb=rosetta_pdb, rosetta_bin=rosetta_bin, nature_spec=True)
        _draw_doubles_panel(ax_2m, df, rosetta_bin=rosetta_bin, show_per_var=True, nature_spec=True)
        fig.canvas.draw()

        pos_c = ax_vram.get_position()
        pos_d = ax_1m.get_position()
        pos_e = ax_2m.get_position()
        y_row0 = gui_y1 + 0.015
        y_row1 = max(pos_c.y1, pos_d.y1) + 0.024
        y_row2 = pos_e.y1 + 0.024
        letters = [
            (0.008, y_row0, 'a'),
            (gui_x0 - 0.002, y_row0, 'b'),
            (0.008, y_row1, 'c'),
            (max(0.010, pos_d.x0 - 0.054), y_row1, 'd'),
            (0.008, y_row2, 'e'),
        ]
        for x_l, y_l, letter in letters:
            fig.text(x_l, y_l, letter, ha='left', va='top', fontsize=19.2, fontweight='bold')

        fig.legend(
            handles=_build_legend_handles(panel_mode='fig5'),
            loc='upper left', bbox_to_anchor=(gui_x0 + 0.016, pos_e.y1 + 0.008),
            ncol=1, fontsize=12.4, frameon=False,
            handlelength=1.65, handletextpad=0.44, labelspacing=0.42,
        )

    main_stem = out_stem if out_stem is not None else (main_text_dir / 'figure5')
    style.save(fig, main_stem, close=True, enforce_main_text=True)
    return main_stem, fits


def build_readme_chimerax_demo(
    panel_a_img: Path,
    panel_b_gui_img: Path,
    heatmap_img: Path | None,
    out_path: Path,
    *,
    dpi: int = 160,
) -> Path:
    """Compose the GitHub README ChimeraX showcase (`_assets/readme_chimerax_demo.png`).

    Stacks Panel a (3D 2D1U render with vector callouts) above the 2D single-mutant landscape
    heatmap on the left so the full-height Visualization GUI on the right spans ~37.4% of the
    total image width (up from 28.5% in a 1x2 side-by-side layout), keeping GUI text legible
    at GitHub's README width.
    """
    from PIL import Image

    img_raw = mpimg.imread(str(panel_a_img))
    crop_top = int(round(img_raw.shape[0] * 0.145))
    img_3d = img_raw[crop_top:, :, :]
    H3, W3 = img_3d.shape[:2]

    img_gui = mpimg.imread(str(panel_b_gui_img))
    Hg, Wg = img_gui.shape[:2]

    img_hm = None
    if heatmap_img is not None and heatmap_img.exists():
        arr = np.asarray(Image.open(heatmap_img).convert('RGB'))
        nonwhite = np.any(arr < 252, axis=2)
        ys, xs = np.where(nonwhite)
        pad = 24
        img_hm = arr[
            max(0, int(ys.min()) - pad):min(arr.shape[0], int(ys.max()) + pad),
            max(0, int(xs.min()) - pad):min(arr.shape[1], int(xs.max()) + pad),
        ]

    w_left = 10.0
    h_3d = w_left * (H3 / W3)
    v_gap = 0.28
    if img_hm is not None:
        Hh, Wh = img_hm.shape[:2]
        h_hm = w_left * (Hh / Wh)
        h_content = h_3d + v_gap + h_hm
    else:
        h_hm = 0.0
        h_content = h_3d

    w_gui = h_content * (Wg / Hg)
    h_gap = 0.34
    pad_x = 0.22
    pad_y = 0.22

    fig_w = pad_x + w_left + h_gap + w_gui + pad_x
    fig_h = pad_y + h_content + pad_y
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor='white')

    y_3d = (pad_y + h_hm + v_gap) / fig_h if img_hm is not None else pad_y / fig_h
    ax_3d = fig.add_axes([pad_x / fig_w, y_3d, w_left / fig_w, h_3d / fig_h])
    _draw_panel_a_3d(ax_3d, img_3d, callout_fs=12.6)

    if img_hm is not None:
        ax_hm = fig.add_axes([pad_x / fig_w, pad_y / fig_h, w_left / fig_w, h_hm / fig_h])
        ax_hm.imshow(img_hm, interpolation='lanczos')
        ax_hm.set_xticks([])
        ax_hm.set_yticks([])
        for sp in ax_hm.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor('#d0d7de')
            sp.set_linewidth(0.8)

    ax_gui = fig.add_axes([(pad_x + w_left + h_gap) / fig_w, pad_y / fig_h, w_gui / fig_w, h_content / fig_h])
    _draw_panel_b_gui(ax_gui, img_gui)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix('.tmp.png')
    fig.savefig(tmp_path, dpi=dpi, facecolor='white')
    plt.close(fig)
    # Re-save with PNG optimizer to keep git-tracked README asset compact without losing sharpness
    with Image.open(tmp_path) as im_opt:
        im_opt.save(tmp_path, format='PNG', optimize=True)
    tmp_path.replace(out_path)
    return out_path


def write_figure5_annotations(main_text_dir: Path, df: pd.DataFrame, fits: list[dict]) -> None:
    """Write companion plain-text annotations for Main Figure 5 and panels a-e."""
    ann_dir = main_text_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    pv = compute_dual_per_variant_ms(df)
    pv_str = ', '.join(
        f'L={int(r.seq_len)}: {r.ms_per_var:.2f} ms/var ({r.ms_per_var:.1f} s / 1,000 doubles)'
        for r in pv.itertuples()
    )
    pv_map = {int(r.seq_len): float(r.ms_per_var) for r in pv.itertuples()}
    ms_256 = pv_map.get(256, float('nan'))
    ms_1024 = pv_map.get(1024, float('nan'))
    all_double_timed = (not pv.empty) and bool((pv['source'] == 'double_rate_vps').all())
    rate_note = (
        '  Across all lengths L = 32..1,024, per-variant rates are directly timed on batched double mutants (`double_rate_vps`).'
        if all_double_timed else
        '  At L = 32..256, rates are directly timed on batched double mutants (`double_rate_vps`); at L = 512 and L = 1,024,\n'
        '  exhaustive screening exceeds 24 h and per-variant cost uses the identical single-MT-pass throughput (`single_rate_vps`,\n'
        '  which matches `double_rate_vps` within <=0.4% across L = 32..256).'
    )

    atomic_write_text(
        ann_dir / 'figure5_panel_a.txt',
        'Figure 5, Panel a: ChimeraX-ESM-MSR interactive post-screening 3D visualization\n'
        '\n'
        'Description:\n'
        '  UCSF ChimeraX 1.11.1 rendering of the AlphaFold structure of E. coli FecA N-terminal signaling domain\n'
        '  (2D1U, 72 aa; Homology-Restricted MegaScale test set, single-mutant Spearman\'s rho = 0.868 across 1,212\n'
        '  uncensored singles; 3-seed mean 0.869) produced via the ChimeraX-ESM-MSR plugin GUI (v0.5.1) after\n'
        '  running a WT-view single-mutant site-saturation screen (1,368 variants; 1,227 non-Cys/Pro;\n'
        '  LoRA_models/esm-msr/lora_seed1.safetensors, --skip_reverse, float32 on CPU). Enabling "Color\n'
        '  Backbone by Highest Additive ddG" maps each residue\'s best non-Cys/Pro single-mutant prediction onto\n'
        '  the colorblind-safe Purple-White-Green (PRGn) palette (range [-1.20, +1.20] kcal/mol),\n'
        '  revealing mutation-sensitive purple regions and stabilizable green sites. At the +0.75 kcal/mol stabilizing\n'
        '  threshold (and -10.00 kcal/mol destabilizing threshold, hiding destabilizing sticks), the top 5 stabilizing\n'
        '  non-Cys/Pro positions are displayed as green score-colored sidechains (heteroatoms by element): S20F (+1.26,\n'
        '  exp +2.00), E46W (+1.19, exp +0.70), D10W (+1.01, exp +0.86), S25I (+1.00, exp +1.42), and P62Y (+0.79, exp\n'
        '  +1.59 kcal/mol)—all 5/5 experimentally confirmed stabilizing in MegaScale.\n'
        '  Enabling "Nearby atoms within: 3.50 A (Exclude backbone)" highlights contacting wild-type sidechains as\n'
        '  translucent grey sticks (50% transparency) with orange contacting-atom spheres.\n',
    )

    atomic_write_text(
        ann_dir / 'figure5_panel_b.txt',
        'Figure 5, Panel b: ChimeraX-ESM-MSR Visualization GUI tab\n'
        '\n'
        'Description:\n'
        '  Live 3x HiDPI capture of the ChimeraX-ESM-MSR plugin (v0.5.1) Visualization tab configured for the\n'
        '  Panel a FecA domain (2D1U, 72 aa) WT-view single-mutant screen, showing the loaded CSV summary\n'
        '  (1,227 non-Cys/Pro singles across 72 positions; range [-4.83, +1.26] kcal/mol), Target Configuration\n'
        '  synced with screening, Display Mode and Priority selectors, colorblind-safe PRGn Color Scale and\n'
        '  2D heatmap/pair-card export controls, interactive Ranked Results table (top hits S20F, S20Y, E46W),\n'
        '  Global Filters (excluding mutant Cys/Pro), auto-detected WT LoRA score mode, Global Thresholds\n'
        '  (+0.75 / -10.00 kcal/mol), backbone coloring and 3.50 A nearby-contact toggles, Rendering and Styling\n'
        '  controls, and live status readout.\n',
    )

    fit_by_key = {f['fam']['key']: f for f in fits}
    def _fmt_tiers_k(fkey: str) -> str:
        fobj = fit_by_key.get(fkey)
        if not fobj:
            return '—'
        tl = fobj['tier_L']
        return ' / '.join(_fmt_L(tl[t]) for t in (16, 24, 32, 40))

    gpu_lmax_str = _fmt_tiers_k('esm_msr_wt')
    cpu_lmax_str = _fmt_tiers_k('esm_msr_wt_cpu')

    atomic_write_text(
        ann_dir / 'figure5_panel_c.txt',
        'Figure 5, Panel c: Minimum peak allocated GPU VRAM and CPU RAM at batch size B = 1 versus protein length L\n'
        '\n'
        'Description:\n'
        '  GPU VRAM measured on a fixed-slot NVIDIA RTX A4500 (20 GB) across shared ProteinGym / truncated structures\n'
        '  (L = 32..16,384) plus single half-step / next-step B = 1 probes on an NVIDIA GeForce RTX 5090 (32 GB;\n'
        '  L = 2,048 at 20.90 GB allocated for ESM-MSR GPU; 95% card allowance for GPU baselines).\n'
        '  CPU RAM (dotted grey curve with hollow squares) reports peak process RSS (`ram_rss_peak_gb`) for\n'
        '  ESM-MSR (WT-view, 6-core CPU, float32) from L = 32 (7.73 GB) through L = 2,048 (27.76 GB; OOM at L = 4,096\n'
        '  on 60 GB RAM). Dashed continuations show non-negative quadratic fits V(L) = a + b*L + c*L^2 to the final\n'
        '  three empirical points up to 40 GB. Horizontal reference lines mark common memory tiers (16, 24, 32, 40 GB);\n'
        '  shaded region (L > 2,048) indicates tiled extensions. Estimated maximum protein lengths L_max at 16/24/32/40\n'
        f'  GB are archived in source_data/figure5_panel_c_vram_ram_sourcedata.csv (e.g., ESM-MSR GPU: {gpu_lmax_str};\n'
        f'  ESM-MSR CPU RAM: {cpu_lmax_str}).\n',
    )

    atomic_write_text(
        ann_dir / 'figure5_panel_d.txt',
        'Figure 5, Panel d: Full single-mutant site-saturation screen (19L variants) wall-clock time versus protein length L\n'
        '\n'
        'Description:\n'
        '  Total wall-clock time (log scale, seconds) to score all 19L single mutants on an NVIDIA RTX A4500 (20 GB)\n'
        '  at each model\'s optimal VRAM-safe batch size, plus ESM-MSR (WT-view) on 6 CPU cores and empirical Rosetta\n'
        '  Cartesian ddG (3-iteration) estimates scaled to 6 CPU cores across 317 PDB structures (individual PDBs shown\n'
        '  as faint dots, length-binned medians as dashed curve). Single-pass models (WT-view / SSM) and short screens (< 10 s)\n'
        '  are timed end-to-end (`measured_full`), whereas multi-pass models above 10 s are projected via exact\n'
        '  optimal-batch GPU throughput (`wt_pass_s + 19L / rate_vps`, `timed_rate_opt_batch`).\n'
        '  Horizontal dotted lines mark 0.1 s, 1 s, 1 min, 1 h, 1 d, and 1 mo.\n',
    )

    atomic_write_text(
        ann_dir / 'figure5_panel_e.txt',
        'Figure 5, Panel e: Full double-mutant screen time (left axis) and ESM-MSR Dual-view per-variant cost (right axis)\n'
        '\n'
        'Description:\n'
        '  Left y-axis (log scale, seconds): total wall-clock time to exhaustively score all 361 * L*(L-1)/2 double mutants\n'
        '  on an NVIDIA RTX A4500 (20 GB), timed end-to-end when < 10 s (`measured_full`) or projected from timed optimal-batch\n'
        '  GPU throughput (`wt_pass_s + 361*L*(L-1)/(2*rate_vps)`, `timed_rate_opt_batch`) and truncated at the first length\n'
        '  exceeding the 24 h practicality cap (shaded red).\n'
        '  ESM-MSR (WT-view, hollow black squares) shows the sub-second additive-only baseline.\n'
        '  Right y-axis (crimson-magenta, log scale, ms): per-variant double-mutant inference cost of ESM-MSR (Dual-view)\n'
        f'  across L = 32..1,024, with ms-only callouts at typical length L = 256 ({ms_256:.1f} ms) and L = 1,024 ({ms_1024:.0f} ms):\n'
        f'    {pv_str}.\n'
        f'{rate_note} Because 1 ms/variant equals 1 s per 1,000\n'
        f'  targeted doubles, two-stage rescoring of top-1,000 additive candidates takes {ms_256:.1f} s at L = 256 and {ms_1024 / 60.0:.1f} min at L = 1,024.\n',
    )

    atomic_write_text(
        ann_dir / 'figure5.txt',
        'Main Figure 5: Interactive screening visualization and computational resource scaling of ESM-MSR\n'
        '\n'
        'Panels:\n'
        '  a: Post-screening 3D visualization of the E. coli FecA signaling domain (AlphaFold structure 2D1U, 72 aa;\n'
        '     Homology-Restricted MegaScale test set) with PRGn backbone coloring, top 5 stabilizing non-Cys/Pro hits\n'
        '     (>= +0.75 kcal/mol), and 3.5 A nearby contacting wild-type residues.\n'
        '  b: ChimeraX-ESM-MSR (v0.5.1) Visualization GUI tab showing the exact live settings, Ranked Results table,\n'
        '     global Cys/Pro filters, thresholds, backbone coloring, nearby-contact toggles, and rendering controls.\n'
        '  c: Minimum peak allocated GPU VRAM and CPU RAM (WT-view) at B = 1 vs protein length L with final-3-point quadratic fits to 40 GB.\n'
        '  d: Full single-mutant screen (19L variants) wall-clock time vs protein length L (RTX A4500 20 GB + 6-CPU baselines).\n'
        '  e: Full double-mutant screen (361*L*(L-1)/2 variants) time vs L (left axis, 24 h cap) overlaid with\n'
        f'     ESM-MSR Dual-view per-variant double-mutant cost (ms) on the right y-axis ({ms_256:.1f} ms at L = 256; {ms_1024:.0f} ms at L = 1,024).\n'
        '\n'
        'Generated by: analysis/scoring/plot_size_scaling.py & analysis/scoring/render_fig5a_chimerax.py\n',
    )


def write_figure5_sourcedata(
    main_text_dir: Path,
    df: pd.DataFrame,
    fits: list[dict],
    rosetta_pdb: pd.DataFrame | None,
    rosetta_bin: pd.DataFrame | None,
    ubq_csv: Path | None,
) -> None:
    """Write Nature-standard Source Data CSVs for Main Figure 5 panels a, c-e (reproduces every plotted curve/table)."""
    src_dir = main_text_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)

    # Panel a (and Panel b GUI table): per-position best non-Cys/Pro single-mutant ddG for FecA domain (2D1U, 72 aa)
    if ubq_csv is not None and ubq_csv.exists():
        u = pd.read_csv(ubq_csv)
        u['wt_aa'] = u['mut_type_pdb'].str[0]
        u['pos'] = u['mut_type_pdb'].str[1:-1].astype(int)
        u['mut_aa'] = u['mut_type_pdb'].str[-1]
        u_clean = u[~u['mut_aa'].isin(['C', 'P'])].copy()
        best = (
            u_clean.sort_values('wt_lora_pred', ascending=False)
            .drop_duplicates('pos')
            .sort_values('pos')
            [['pos', 'wt_aa', 'mut_aa', 'mut_type_pdb', 'wt_lora_pred']]
            .rename(columns={'wt_lora_pred': 'pred_ddg_wt_lora'})
        )
        best['displayed_in_fig5a'] = best['pred_ddg_wt_lora'] >= 0.75
        best.to_csv(src_dir / 'figure5_panel_a_2d1u_top_mutants_sourcedata.csv', index=False, float_format='%.6f')

    # Panel c: empirical B=1 VRAM / CPU RAM points + quadratic fit L_max table
    c_vram_rows = []
    for f in fits:
        fam = f['fam']
        mem_type = 'CPU_RAM_RSS_GB' if fam.get('mem_col') == 'ram_rss_peak_gb' else 'GPU_VRAM_alloc_GB'
        tl = f['tier_L']
        for L_v, V_v in zip(f['L_all'], f['V_all']):
            c_vram_rows.append(dict(
                model_family=fam['label'],
                short_name=fam['short'],
                memory_metric=mem_type,
                seq_len=int(L_v),
                peak_memory_gb=float(V_v),
                fit_a=f['a'], fit_b=f['b'], fit_c=f['c'],
                est_Lmax_16GB=float(tl[16]),
                est_Lmax_24GB=float(tl[24]),
                est_Lmax_32GB=float(tl[32]),
                est_Lmax_40GB=float(tl[40]),
            ))
    pd.DataFrame(c_vram_rows).to_csv(src_dir / 'figure5_panel_c_vram_ram_sourcedata.csv', index=False, float_format='%.6f')

    # Panel d: full single-mutant screen time (19L variants) + Rosetta binned & per-PDB medians
    d_rows = []
    for s in SINGLE_SPECS:
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['single_screen_s'].notna() & (sub['single_screen_s'] > 0)]
        for r in ok.itertuples():
            d_rows.append(dict(
                model=s['label'], model_key=s['key'], series_type='curve',
                seq_len=int(r.seq_len), n_variants=int(19 * r.seq_len),
                single_screen_s=float(r.single_screen_s),
            ))
    if rosetta_bin is not None and not rosetta_bin.empty:
        for r in rosetta_bin.itertuples():
            d_rows.append(dict(
                model='Rosetta (Cartesian ddG, 6-CPU est.)', model_key='rosetta_binned', series_type='binned_median',
                seq_len=int(round(r.L)), n_variants=int(round(19 * r.L)),
                single_screen_s=float(r.single_6cpu_s),
            ))
    if rosetta_pdb is not None and not rosetta_pdb.empty:
        for r in rosetta_pdb.itertuples():
            d_rows.append(dict(
                model='Rosetta (Cartesian ddG, 6-CPU est.)', model_key='rosetta_per_pdb', series_type='per_pdb_scatter',
                seq_len=int(r.L), n_variants=int(19 * r.L),
                single_screen_s=float(r.single_6cpu_s),
            ))
    pd.DataFrame(d_rows).to_csv(src_dir / 'figure5_panel_d_singles_scaling_sourcedata.csv', index=False, float_format='%.6f')

    # Panel e: full double-mutant screen time (left axis) + ESM-MSR Dual-view per-variant cost in ms (right axis)
    CAP_24H = 86400.0
    e_rows = []
    for s in DOUBLE_SPECS:
        sub = df[(df['model'] == s['key']) & (df['status'] == 'ok')].sort_values('seq_len')
        ok = sub[sub['double_screen_s'].notna() & (sub['double_screen_s'] > 0)]
        if ok.empty:
            continue
        above = ok[ok['double_screen_s'] >= CAP_24H]
        ok_plot = ok[ok['seq_len'] <= float(above['seq_len'].iloc[0])] if len(above) else ok
        for r in ok_plot.itertuples():
            L_i = int(r.seq_len)
            e_rows.append(dict(
                model=s['label'], model_key=s['key'], axis='left_full_double_screen_s',
                seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
                value=float(r.double_screen_s), unit='s',
                capped_gt_24h=bool(float(r.double_screen_s) >= CAP_24H),
            ))
    wt_ok = df[(df['model'] == 'esm_msr_wt') & (df['status'] == 'ok')].sort_values('seq_len')
    for r in wt_ok.itertuples():
        L_i = int(r.seq_len)
        e_rows.append(dict(
            model='ESM-MSR (WT-view, GPU; additive only)', model_key='esm_msr_wt', axis='left_full_double_screen_s',
            seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
            value=float(r.single_screen_s), unit='s', capped_gt_24h=False,
        ))
    if rosetta_bin is not None and not rosetta_bin.empty:
        r0 = rosetta_bin.iloc[0]
        L_i = int(round(r0['L']))
        e_rows.append(dict(
            model='Rosetta (6-CPU est.)', model_key='rosetta_binned', axis='left_full_double_screen_s',
            seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
            value=float(r0['double_6cpu_s']), unit='s', capped_gt_24h=True,
        ))
    pv = compute_dual_per_variant_ms(df)
    for r in pv.itertuples():
        e_rows.append(dict(
            model='ESM-MSR Dual-view per-variant cost', model_key='esm_msr_dual_per_var',
            axis='right_per_variant_ms', seq_len=int(r.seq_len), n_variants=1,
            value=float(r.ms_per_var), unit='ms', capped_gt_24h=False,
        ))
    pd.DataFrame(e_rows).to_csv(src_dir / 'figure5_panel_e_doubles_scaling_sourcedata.csv', index=False, float_format='%.6f')


def write_summary_md(df: pd.DataFrame, fits: list[dict], out_dir: Path) -> None:
    lines = [
        '# Controlled Size-Scaling Benchmark Summary (RTX A4500 20 GB + 95%-Cap Half-Step Probes & 40 GB Quadratic Fit)',
        '',
        '## Estimated Maximum Protein Length ($B = 1$ PyTorch-Allocated VRAM, Final-3-Point Quadratic Fit)',
        '',
        '| Model Family | Final 3 Empirical Points `(L, GB)` | Est. `L_max` @ 16 GB | Est. `L_max` @ 24 GB | Est. `L_max` @ 32 GB | Est. `L_max` @ 40 GB |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for f in sorted(fits, key=lambda x: x['tier_L'][32] if np.isfinite(x['tier_L'][32]) else float('inf')):
        tl = f['tier_L']
        pts = ', '.join(f'({int(l):,}, {v:.2f})' for l, v in zip(f['L_all'][-3:], f['V_all'][-3:]))
        fmt_tl = {t: (f'{int(round(tl[t])):,}' if np.isfinite(tl[t]) else '—') for t in (16, 24, 32, 40)}
        lines.append(
            f"| {f['fam']['label']} | {pts} | "
            f"{fmt_tl[16]} | {fmt_tl[24]} | {fmt_tl[32]} | {fmt_tl[40]} |"
        )
    lines += [
        '',
        '## Full Mutational Screening Cost (RTX A4500 20 GB Fixed Slot + 6-Core CPU ESM-MSR WT)',
        '',
        '| Model | Max `L` ok | First OOM `L` | Weights GB | VRAM/RAM @ `L=128` | VRAM/RAM @ `L=512` | VRAM/RAM @ `L=1024` | 1-mut @ `L=256` | 1-mut @ `L=1024` | 2-mut @ `L=256` | 2-mut @ `L=1024` |',
        '|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for s in SPECS:
        sub = df[df['model'] == s['key']].sort_values('seq_len')
        if sub.empty:
            continue
        ok = sub[sub['status'] == 'ok']
        oom = sub[sub['status'] == 'oom']
        max_ok = int(ok['seq_len'].max()) if len(ok) else 0
        oom_l = str(int(oom['seq_len'].iloc[0])) if len(oom) else ('4096 (60G RAM)' if s['key'] == 'esm_msr_wt_cpu' else f'>{max_ok}')
        w_gb = f'{ok["vram_weights_gb"].median():.2f}' if ('vram_weights_gb' in ok.columns and ok['vram_weights_gb'].notna().any()) else '—'
        mem_col = 'ram_rss_peak_gb' if s['key'] == 'esm_msr_wt_cpu' else 'vram_min_alloc_gb'

        def _at(target_bin, col, is_time=False):
            m = ok[ok['bin'] == target_bin]
            if m.empty or col not in m.columns:
                return '—'
            if col == 'double_screen_s' and 'double_screen_method' in m.columns and str(m['double_screen_method'].iloc[0]) == 'impractical_gt_24h':
                return 'impractical (>24 h)'
            if pd.isna(m[col].iloc[0]):
                return '—'
            v = float(m[col].iloc[0])
            if is_time:
                tag = _fmt_dur(v)
                if col == 'double_screen_s' and v >= 86400.0:
                    tag += ' (cap)'
                return tag
            return f'{v:.2f} GB'

        lines.append(
            f"| {s['label']} | {max_ok:,} | {oom_l} | {w_gb} | "
            f"{_at(128, mem_col)} | {_at(512, mem_col)} | {_at(1024, mem_col)} | "
            f"{_at(256, 'single_screen_s', True)} | {_at(1024, 'single_screen_s', True)} | "
            f"{_at(256, 'double_screen_s', True)} | {_at(1024, 'double_screen_s', True)} |"
        )
    (out_dir / 'size_scaling_a4500_summary.md').write_text('\n'.join(lines) + '\n')


def _build_msr_legend_handles() -> list[Line2D]:
    """Return legend handles for the MSR-only supplementary resource scaling comparison."""
    return [
        Line2D([0], [0], color=C_ESM_BLACK, marker='s', ms=5.6, mfc=C_ESM_BLACK, mec=C_ESM_BLACK, ls='-', lw=2.4, label='ESM-MSR (Dual-view; a: all GPU)'),
        Line2D([0], [0], color=C_ESM_DARK, marker='s', ms=5.5, mfc=C_ESM_DARK, mec=C_ESM_DARK, ls='-', lw=2.1, label='ESM-MSR (Indep. masking; b: +Marginal)'),
        Line2D([0], [0], color=C_ESM_LIGHT, marker='s', ms=5.5, mfc=C_ESM_LIGHT, mec=C_ESM_LIGHT, ls='-', lw=2.1, label='ESM-MSR (Masked marginal, c)'),
        Line2D([0], [0], color=C_ESM_BLACK, marker='s', ms=5.5, mfc='white', mec=C_ESM_BLACK, mew=1.5, ls='--', lw=2.2, label='ESM-MSR (WT-view, GPU; c: additive only)'),
        Line2D([0], [0], color=C_ESM_MID, marker='s', ms=5.5, mfc='white', mec=C_ESM_MID, mew=1.5, ls=':', lw=2.1, label='ESM-MSR (WT-view, 6-core CPU, a–b)'),
        Line2D([0], [0], color=C_ESMC600M, marker='H', ms=5.5, mfc=C_ESMC600M, mec=C_ESMC600M, ls='-', lw=2.1, label='ESMC-600M-MSR (Dual; hollow: WT, b–c)'),
        Line2D([0], [0], color=C_ESMC6B, marker='p', ms=5.5, mfc=C_ESMC6B, mec=C_ESMC6B, ls='-', lw=2.1, label='ESMC-6B-MSR (Dual; hollow: WT, b–c)'),
        Line2D([0], [0], color='#2b2b2b', marker='o', ms=5.5, mfc='#2b2b2b', mec='white', mew=0.95, ls='-.', lw=2.3, label='Dual-view per-variant cost (c, right axis; model color)'),
        Line2D([0], [0], color='#555555', ls='--', lw=1.4, label='Panel a: final-3-point quadratic fit to 40 GB'),
        Line2D([0], [0], color='#555555', ls='-', lw=1.8, label='No marker (b–c): projected from timed GPU throughput'),
    ]


def plot_msr_scaling_si(
    df: pd.DataFrame,
    df_ext: pd.DataFrame,
    out_dir: Path,
) -> tuple[Path, list[dict]]:
    """Generate clean 1x3 supplementary comparison of MSR models only (ESM-MSR vs ESMC-600M-MSR vs ESMC-6B-MSR)."""
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.8))
    ax_vram, ax_1m, ax_2m = axes
    fits = compute_vram_fits(df, df_ext, families=MSR_VRAM_FAMILIES)

    _draw_vram_panel(ax_vram, fits, tile_y=7.6)
    _draw_singles_panel(ax_1m, df, specs=MSR_SINGLE_SPECS, max_L_scr=65536.0, markers_only_measured=True)
    wt_msr_specs = [s for s in MSR_SINGLE_SPECS if s['key'].endswith('_wt')]
    _draw_doubles_panel(
        ax_2m, df, show_per_var=True, specs=MSR_DOUBLE_SPECS, wt_specs=wt_msr_specs,
        per_var_specs=MSR_PER_VAR_SPECS, max_L_scr=65536.0, markers_only_measured=True,
    )

    fig.tight_layout(rect=(0.005, 0.165, 0.992, 0.945), w_pad=2.8)
    fig.canvas.draw()
    y_lbl = max(ax.get_position().y1 for ax in axes) + 0.042
    for ax_p, letter in zip(axes, ('a', 'b', 'c')):
        pos = ax_p.get_position()
        x_lbl = max(0.005, pos.x0 - 0.042)
        fig.text(x_lbl, y_lbl, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    fig.legend(
        handles=_build_msr_legend_handles(),
        loc='upper center', bbox_to_anchor=(0.5, 0.155),
        ncol=3, fontsize=8.0, frameon=False, columnspacing=1.2,
    )

    stem = out_dir / 'supp_msr_resource_scaling'
    style.save(fig, stem, close=True)

    ann_dir = out_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    pv_lines = []
    for pvs in MSR_PER_VAR_SPECS:
        pv_m = compute_dual_per_variant_ms(df, model_key=pvs['key'])
        if not pv_m.empty:
            pts = ', '.join(
                f'L={int(r.seq_len)}: {r.ms_per_var:.2f} ms' if r.ms_per_var < 1000.0
                else f'L={int(r.seq_len)}: {r.ms_per_var / 1000.0:.2f} s'
                for r in pv_m.itertuples()
            )
            pv_lines.append(f"    {pvs['short']}: {pts}")
    pv_block = '\n'.join(pv_lines)
    (ann_dir / 'supp_msr_resource_scaling.txt').write_text(
        'Supplementary Figure: Computational resource scaling across MSR architectures (ESM-MSR vs. ESMC-600M-MSR vs. ESMC-6B-MSR)\n'
        '\n'
        'Panels:\n'
        '  a: Minimum peak allocated GPU VRAM / CPU RAM (B = 1) vs. protein length L (32..65,536) on a 20 GB RTX A4500.\n'
        '     ESM-MSR (structure + sequence ESM3-small-open) exhibits O(L^2) geometric-attention VRAM growth (OOM at L = 2,048 on 20 GB; 20.90 GB allocated at L = 2,048 on RTX 5090 32 GB),\n'
        '     whereas sequence-only ESMC-600M-MSR and ESMC-6B-MSR use FlashAttention-2 (n_layers_geom = 0) and scale O(L)\n'
        '     through L = 65,536 with zero OOMs (1.10 -> 3.42 GB and 11.94 -> 17.12 GB). Dashed curves show final-3-point\n'
        '     quadratic fits to 40 GB without point markers.\n'
        '  b: Full single-mutant site-saturation screen (19L variants) time vs. L (32..65,536) on RTX A4500 (20 GB) + 6-core CPU.\n'
        '     Markers are drawn strictly at end-to-end measured lengths (`measured_full` / `measured_full_cpu`); longer\n'
        '     multi-pass points are projected from measured optimal-batch GPU throughput (`timed_rate_opt_batch`) and\n'
        '     rendered as continuous lines without point markers.\n'
        '  c: Full double-mutant screen (361*L*(L-1)/2 variants) time vs. L (left axis, 24 h cap; markers strictly where\n'
        '     end-to-end `measured_full`, smooth markerless lines where `timed_rate_opt_batch`; hollow additive WT-view\n'
        '     baselines end-to-end measured) overlaid with model-color-matched Dual-view per-variant cost (dash-dot circles,\n'
        '     right y-axis) across all three Dual-view MSR architectures:\n'
        f'{pv_block}\n'
        '\n'
        'Generated by: analysis/scoring/plot_size_scaling.py (--msr_si_dir)\n'
    )
    return stem, fits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--in_dir', default=str(MSR_ROOT / 'size_scaling_a4500'))
    ap.add_argument('--vram_ext_dir', default=str(MSR_ROOT / 'size_scaling_halfstep_95'))
    ap.add_argument('--rosetta_csv', default=str(MSR_ROOT / 'rosetta_empirical_runtimes.csv'))
    ap.add_argument('--out_dir', default=str(INFERENCE_RESOURCES_DIR))
    ap.add_argument('--main_text_dir', default=str(MAIN_TEXT_FIGS_DIR))
    ap.add_argument('--msr_si_dir', default='', help='Optional directory to write supp_msr_resource_scaling.{png,pdf}')
    ap.add_argument(
        '--panel_a_img',
        default=str(INFERENCE_RESOURCES_DIR / 'fig5a_2d1u_wt_screen.png'),
        help='Post-screening 3D screenshot for Main Figure 5 Panel a',
    )
    ap.add_argument(
        '--panel_b_gui_img', '--panel_a_gui_img',
        dest='panel_b_gui_img',
        default=str(INFERENCE_RESOURCES_DIR / 'fig5b_gui_panel.png'),
        help='HiDPI ChimeraX-ESM-MSR Visualization GUI panel screenshot for Main Figure 5 Panel b',
    )
    ap.add_argument(
        '--fig5_layout',
        choices=('balanced', 'literal'),
        default='balanced',
        help="Layout for Main Figure 5: 'balanced' (Row 2=c, Row 3=d+e) or 'literal' (Row 2=c+d, Row 3=e+legend)",
    )
    ap.add_argument(
        '--fig5_out_stem',
        default='',
        help='Optional explicit output stem (without extension) for Main Figure 5 instead of <main_text_dir>/figure5',
    )
    ap.add_argument(
        '--fig5_only',
        action='store_true',
        help='Only generate Main Figure 5 (plus annotations/source data unless --fig5_out_stem is set), skipping auxiliary 10_inference_resources rewrites',
    )
    ap.add_argument(
        '--refresh_readme',
        action='store_true',
        help='Also refresh _assets/readme_resource_scaling.png and _assets/readme_chimerax_demo.png.',
    )
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    ext_dir = Path(args.vram_ext_dir) if args.vram_ext_dir else None
    ros_csv = Path(args.rosetta_csv) if args.rosetta_csv else None
    out_dir = Path(args.out_dir)
    main_text_dir = Path(args.main_text_dir) if args.main_text_dir else None
    msr_si_dir = Path(args.msr_si_dir) if args.msr_si_dir else None
    panel_a_img = Path(args.panel_a_img) if args.panel_a_img else None
    panel_b_gui_img = Path(args.panel_b_gui_img) if args.panel_b_gui_img else None
    if panel_b_gui_img is not None and not panel_b_gui_img.exists():
        legacy_gui = INFERENCE_RESOURCES_DIR / 'fig5a_gui_panel.png'
        if legacy_gui.exists():
            panel_b_gui_img = legacy_gui
    fig5_out_stem = Path(args.fig5_out_stem) if args.fig5_out_stem else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if main_text_dir is not None:
        main_text_dir.mkdir(parents=True, exist_ok=True)
    if msr_si_dir is not None:
        msr_si_dir.mkdir(parents=True, exist_ok=True)

    df = load_all(in_dir)
    if df.empty:
        raise SystemExit(f'No size-scaling results found in {in_dir}')
    df_ext = load_vram_ext(ext_dir)
    ros_pdb, ros_bin = load_rosetta_empirical(ros_csv)
    if args.fig5_only:
        fits = compute_vram_fits(df, df_ext)
    else:
        df.to_csv(out_dir / 'size_scaling_a4500_all.csv', index=False)
        stem, fits = plot_scaling(
            df, df_ext, out_dir,
            rosetta_pdb=ros_pdb, rosetta_bin=ros_bin,
        )
        print(f'Wrote: {stem}.png')
        if args.refresh_readme:
            import shutil
            readme_dst = _REPO_ROOT / '_assets' / 'readme_resource_scaling.png'
            readme_dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = readme_dst.with_suffix('.tmp.png')
            shutil.copy2(f'{stem}.png', tmp_dst)
            tmp_dst.replace(readme_dst)
            print(f'Refreshed README resource scaling figure: {readme_dst}')
    if main_text_dir is not None and panel_a_img is not None and panel_a_img.exists():
        fig5_stem, _ = plot_figure5(
            df, df_ext, main_text_dir, panel_a_img=panel_a_img,
            panel_b_gui_img=panel_b_gui_img,
            rosetta_pdb=ros_pdb, rosetta_bin=ros_bin,
            layout=args.fig5_layout,
            out_stem=fig5_out_stem,
        )
        if fig5_out_stem is None:
            write_figure5_annotations(main_text_dir, df, fits)
            write_figure5_sourcedata(
                main_text_dir, df, fits,
                rosetta_pdb=ros_pdb, rosetta_bin=ros_bin,
                ubq_csv=out_dir / 'fig5a_2d1u_wt_singles.csv',
            )
        print(f'Wrote: {fig5_stem}.png')
        if args.refresh_readme and panel_b_gui_img is not None and panel_b_gui_img.exists():
            ed7_hm = _REPO_ROOT / 'analysis' / 'results' / '00_extended_data_figs' / 'extended_data_fig7.png'
            demo_dst = _REPO_ROOT / '_assets' / 'readme_chimerax_demo.png'
            build_readme_chimerax_demo(panel_a_img, panel_b_gui_img, ed7_hm if ed7_hm.exists() else None, demo_dst)
            print(f'Refreshed README ChimeraX demo figure: {demo_dst}')
    if msr_si_dir is not None:
        si_stem, si_fits = plot_msr_scaling_si(df, df_ext, msr_si_dir)
        print(f'Wrote: {si_stem}.png')
    if not args.fig5_only:
        write_summary_md(df, fits + [f for f in compute_vram_fits(df, df_ext, families=MSR_VRAM_FAMILIES) if f['fam']['key'].startswith('esmc')], out_dir)


if __name__ == '__main__':
    main()

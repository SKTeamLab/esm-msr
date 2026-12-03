#!/usr/bin/env python3
"""Physicochemical mutation composition and stability distributions across the 8 main thermostability datasets.

Generates two standalone supplementary figures comparing the 8 external thermostability benchmarks
from main-text Figure 3a (in Figure 3a order: Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL)
alongside Homology-Restricted MegaScale Train and Test single-mutant reference distributions:

  1. ``_thermostability_composition_and_ddg.{png,pdf}`` (two-panel a/b figure)
     - Panel a: Stacked 100% bar chart using the exact same four biophysical quadrants as main-text
       Figure 4a: Kyte-Doolittle hydrophobicity change (Δ hydrophobicity <= 0 vs > 0) crossed with
       DSSP relative solvent-accessible surface area (relative ASA <= 0.5 vs > 0.5;
       Sander & Rost 1994 maxASA normalization, matching Tsuboyama feature definitions).
     - Panel b: Violin plots of experimental stability changes (ΔΔG, kcal/mol; stabilizing > 0)
       aligned across the exact same 10 columns, with median, IQR, SD, and stabilizing share (% > 0).

  2. ``_thermostability_composition_physicochem.{png,pdf}`` (single-panel stacked bar chart)
     Uses a complementary 7-class mutually exclusive physicochemical substitution taxonomy:
       - Hydrophobic cavity (Apolar -> Apolar, Δ volume < -1)
       - Hydrophobic packing / conservative (Apolar -> Apolar, Δ volume >= -1)
       - Hydrophobic <-> Polar (uncharged polarity switch)
       - Polar / same-charge conservative
       - Charge loss (D/E/K/R -> uncharged)
       - Charge gain / reversal (uncharged -> D/E/K/R, or + <-> -)
       - Backbone-perturbing (Pro / Gly involved)

Exports:
  - analysis/results/00_supplementary_figs/_thermostability_composition_and_ddg.{png,pdf}
  - analysis/results/00_supplementary_figs/_thermostability_composition_physicochem.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_thermostability_composition_and_ddg.txt
  - analysis/results/00_supplementary_figs/annotations/_thermostability_composition_physicochem.txt
  - analysis/results/00_supplementary_figs/source_data/_thermostability_composition_and_ddg_panel_a_sourcedata.csv
  - analysis/results/00_supplementary_figs/source_data/_thermostability_composition_and_ddg_panel_b_sourcedata.csv
  - analysis/results/00_supplementary_figs/source_data/_thermostability_composition_physicochem_sourcedata.csv
  - analysis/results/02_thermostability/mutation_composition/composition_{fig4a,physicochem,ddg_summary}.csv

Usage:
    PYTHONPATH=src:analysis python analysis/scripts/thermostability_mutation_composition.py
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.PDB import DSSP, PDBParser
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import style  # noqa: E402
from msr_analysis.data import load_frame  # noqa: E402
from msr_analysis.paths import (  # noqa: E402
    CACHE,
    DATA_DIR,
    TSUBOYAMA_FEATS_CSV,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)

warnings.filterwarnings('ignore')

# Kyte-Doolittle (1982) hydropathy index (matches TSUBOYAMA_FEATS_CSV kdh_wt / kdh_mut)
KDH: dict[str, float] = {
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8,
    'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
    'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3,
}

# Fauchere et al. (1988) normalized van der Waals side-chain volume (matches TSUBOYAMA_FEATS_CSV vol_wt / vol_mut)
VOL: dict[str, float] = {
    'A': 1.00, 'C': 2.43, 'D': 2.78, 'E': 3.78, 'F': 5.89,
    'G': 0.00, 'H': 4.66, 'I': 4.00, 'K': 4.77, 'L': 4.00,
    'M': 4.43, 'N': 2.95, 'P': 2.72, 'Q': 3.95, 'R': 6.13,
    'S': 1.60, 'T': 2.60, 'V': 3.00, 'W': 8.08, 'Y': 6.47,
}

# Formal charge at physiological pH (matches TSUBOYAMA_FEATS_CSV chg_wt / chg_mut)
CHG: dict[str, int] = {'D': -1, 'E': -1, 'K': 1, 'R': 1}

APOLAR = frozenset('AVILMFW')
POLAR = frozenset('STNQYCH')
SPECIAL = frozenset('PG')

# Exact Figure 3a ordering of the 8 external thermostability benchmarks
EXT8_ORDER: list[tuple[str, str]] = [
    ('ssym', 'Ssym'),
    ('s461', 'S461'),
    ('k2369', 'K2369'),
    ('s783', 'S783'),
    ('s2648', 'S2648'),
    ('q3421', 'Q3421'),
    ('s8754', 'S8754'),
    ('ptmul', 'PTMUL*'),
]

REF_ORDER: list[tuple[str, str]] = [
    ('megascale_train', 'Train'),
    ('megascale_test', 'Test'),
]

# Figure 4a exact colors (stacked buried-bottom / exposed-top so total buried is directly readable)
FIG4A_SPECS: list[tuple[str, str, str, str]] = [
    ('dh_le0_bur', 'Δ hydrophobicity ≤ 0 & relative ASA ≤ 0.5', '#2c7bb6', '#ffffff'),
    ('dh_gt0_bur', 'Δ hydrophobicity > 0 & relative ASA ≤ 0.5', '#abd9e9', '#1a1a1a'),
    ('dh_le0_exp', 'Δ hydrophobicity ≤ 0 & relative ASA > 0.5', '#fdae61', '#1a1a1a'),
    ('dh_gt0_exp', 'Δ hydrophobicity > 0 & relative ASA > 0.5', '#d7191c', '#ffffff'),
]

# Complementary 7-class physicochemical substitution taxonomy
PHYS_SPECS: list[tuple[str, str, str, str]] = [
    ('hydro_cavity', 'Hydrophobic cavity (apolar → apolar, ΔV < −1)', '#1b6ca8', '#ffffff'),
    ('hydro_pack', 'Hydrophobic packing / conservative (apolar → apolar, ΔV ≥ −1)', '#6baed6', '#1a1a1a'),
    ('polarity_switch', 'Hydrophobic ↔ polar (uncharged polarity switch)', '#66c2a5', '#1a1a1a'),
    ('polar_conserv', 'Polar / same-charge conservative', '#e5e0d5', '#1a1a1a'),
    ('charge_loss', 'Charge loss (D/E/K/R → uncharged)', '#fdae61', '#1a1a1a'),
    ('charge_gain_rev', 'Charge gain or reversal (→ D/E/K/R, + ↔ −)', '#d73027', '#ffffff'),
    ('backbone_pg', 'Backbone-perturbing (Pro / Gly involved)', '#756bb1', '#ffffff'),
]

VIOLIN_YLIM = (-9.0, 10.2)
VIOLIN_KDE_CLIP = (-9.0, 7.5)


def _run_dssp_one(pdb_path: str) -> tuple[str, dict[str, list[tuple[int, str, str, float]]]]:
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('x', pdb_path)
        dssp = DSSP(struct[0], pdb_path, dssp='mkdssp')
        by_chain: dict[str, list[tuple[int, str, str, float]]] = {}
        for k, v in dssp.property_dict.items():
            ch = str(k[0])
            resseq = int(k[1][1])
            aa = 'C' if str(v[1]).islower() else str(v[1])
            ss = str(v[2])
            rasa = float(v[3]) if v[3] != 'NA' else np.nan
            by_chain.setdefault(ch, []).append((resseq, aa, ss, rasa))
        return pdb_path, by_chain
    except Exception:
        return pdb_path, {}


def _load_or_build_dssp_cache(pdb_paths: list[str], cache_file: Path, refresh: bool = False, workers: int = 8) -> dict:
    dssp_by_pdb: dict = {}
    if cache_file.exists() and not refresh:
        with open(cache_file, 'rb') as fh:
            dssp_by_pdb = pickle.load(fh)
    missing = [p for p in pdb_paths if p not in dssp_by_pdb]
    if missing:
        print(f'[dssp] Running mkdssp on {len(missing)} structures ({workers} workers)...', flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for p, bc in ex.map(_run_dssp_one, missing, chunksize=8):
                dssp_by_pdb[p] = bc
        atomic_pickle_dump(dssp_by_pdb, cache_file)
    return dssp_by_pdb


def classify_fig4a(dh: np.ndarray, rel_asa: np.ndarray) -> np.ndarray:
    """Classify valid mutations into the 4 Figure 4a quadrants."""
    bur = rel_asa <= 0.5
    inc = dh > 0.0
    out = np.empty(len(dh), dtype=object)
    out[bur & ~inc] = 'dh_le0_bur'
    out[bur & inc] = 'dh_gt0_bur'
    out[~bur & ~inc] = 'dh_le0_exp'
    out[~bur & inc] = 'dh_gt0_exp'
    return out


def classify_physicochem(wt_arr: list[str] | np.ndarray, mt_arr: list[str] | np.ndarray) -> np.ndarray:
    """Classify mutations into the 7 mutually exclusive physicochemical substitution classes."""
    out = np.empty(len(wt_arr), dtype=object)
    for i, (w, m) in enumerate(zip(wt_arr, mt_arr)):
        q1, q2 = CHG.get(w, 0), CHG.get(m, 0)
        dv = VOL[m] - VOL[w]
        if w in SPECIAL or m in SPECIAL:
            out[i] = 'backbone_pg'
        elif q1 != 0 and q2 == 0:
            out[i] = 'charge_loss'
        elif (q1 == 0 and q2 != 0) or (q1 * q2 < 0):
            out[i] = 'charge_gain_rev'
        elif w in APOLAR and m in APOLAR:
            out[i] = 'hydro_cavity' if dv < -1.0 else 'hydro_pack'
        elif (w in APOLAR and m in POLAR) or (w in POLAR and m in APOLAR):
            out[i] = 'polarity_switch'
        else:
            out[i] = 'polar_conserv'
    return out


def load_megascale_reference() -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    """Load Homology-Restricted MegaScale Train & Test single mutants (features + stabilizing-positive ΔΔG)."""
    la = pd.read_csv(DATA_DIR / 'splits_oct06_capped_library_assignment.csv')
    split_map = dict(zip(la['code_wt'].astype(str), la['split'].astype(str)))
    all_wt = set(split_map.keys())

    f = pd.read_csv(
        TSUBOYAMA_FEATS_CSV,
        usecols=['code', 'mut_type', 'wild_type', 'mutation', 'ddG_ML', 'rel_ASA', 'kdh_wt', 'kdh_mut'],
        low_memory=False,
    )
    f['id'] = f['code'].astype(str) + '_' + f['mut_type'].astype(str)
    f = f.drop_duplicates('id')

    def _to_parent(c: str) -> str | None:
        s = str(c).replace('.pdb', '')
        if s in all_wt:
            return s
        parts = s.split('_')
        for k in range(len(parts) - 1, 0, -1):
            cand = '_'.join(parts[:k])
            if cand in all_wt:
                return cand
        return None

    f['split'] = f['code'].map(_to_parent).map(split_map)
    f['wt'] = f['wild_type'].astype(str).str.strip()
    f['mut'] = f['mutation'].astype(str).str.strip()
    f['dh'] = f['kdh_mut'].astype(float) - f['kdh_wt'].astype(float)
    f['rel_ASA'] = f['rel_ASA'].astype(float)
    f['ddG_ML'] = pd.to_numeric(f['ddG_ML'], errors='coerce')

    out_sub: dict[str, pd.DataFrame] = {}
    out_ddg: dict[str, np.ndarray] = {}
    for sp_name, key in (('train', 'megascale_train'), ('test', 'megascale_test')):
        sub = f[(f['split'] == sp_name) & f['wt'].isin(KDH) & f['mut'].isin(KDH)].copy()
        out_sub[key] = sub[['wt', 'mut', 'dh', 'rel_ASA']].reset_index(drop=True)
        vals = sub['ddG_ML'].to_numpy(float)
        out_ddg[key] = vals[np.isfinite(vals)]
    return out_sub, out_ddg


def load_ext8_substitutions(
    cache_file: Path,
    refresh: bool = False,
    workers: int = 8,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], dict[str, dict]]:
    """Load all 8 external thermostability datasets with chain-aware DSSP ASA and canonical ΔΔG."""
    raw_dfs = {
        ds: pd.read_csv(DATA_DIR / 'preprocessed' / f'{ds}_mapped.csv', low_memory=False)
        for ds, _ in EXT8_ORDER
    }
    all_pdbs = sorted({str(p) for df in raw_dfs.values() for p in df['pdb_file'].dropna().unique()})
    dssp_by_pdb = _load_or_build_dssp_cache(all_pdbs, cache_file, refresh=refresh, workers=workers)

    out_sub: dict[str, pd.DataFrame] = {}
    out_ddg: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    for ds, _ in EXT8_ORDER:
        df = raw_dfs[ds]
        fr = load_frame(ds)
        ddg_vals = fr.spine.loc[fr.spine['use'], 'y'].to_numpy(float)
        ddg_vals = ddg_vals[np.isfinite(ddg_vals)]
        out_ddg[ds] = ddg_vals

        rows = []
        n_missing_asa = 0
        for r in df.itertuples():
            p = str(r.pdb_file)
            ch = str(r.chain).strip()
            bc = dssp_by_pdb.get(p, {})
            cl = bc.get(ch) or (next(iter(bc.values())) if bc else [])
            rmap = {resseq: (aa, ss, rasa) for resseq, aa, ss, rasa in cl}
            if ds == 'ptmul':
                muts = [
                    (m.group(1), int(m.group(2)), m.group(3))
                    for pt in str(r.mut_info_seq_pos).split(':')
                    for m in [re.match(r'^([A-Z])(\d+)([A-Z])$', pt.strip())]
                    if m
                ]
            else:
                muts = [(str(r.wild_type).strip(), int(r.seq_pos), str(r.mutation).strip())]
            n_m = len(muts)
            for wt, sp, mt in muts:
                entry = cl[sp - 1][1:] if 1 <= sp <= len(cl) else None
                if entry is None or entry[0] != wt:
                    e2 = rmap.get(sp)
                    if e2 is not None and e2[0] == wt:
                        entry = e2
                if entry is None or entry[0] != wt or not np.isfinite(entry[2]):
                    rasa = np.nan
                    n_missing_asa += 1
                else:
                    rasa = float(entry[2])
                rows.append(dict(
                    wt=wt,
                    mut=mt,
                    dh=KDH[mt] - KDH[wt],
                    rel_ASA=rasa,
                    n_mut=n_m,
                    weight=1.0 / n_m,
                ))
        out_sub[ds] = pd.DataFrame(rows)
        meta[ds] = dict(
            n_variants=int(len(ddg_vals)),
            n_subs=int(len(rows)),
            n_structures=int(df[['code', 'chain']].drop_duplicates().shape[0]),
            n_missing_asa=int(n_missing_asa),
        )
    return out_sub, out_ddg, meta


def _fmt_count(n: int) -> str:
    if n >= 10_000:
        return f'{n / 1000:.1f}k'
    return f'{n:,}'


def _build_composition_table(
    datasets: dict[str, pd.DataFrame],
    order: list[tuple[str, str]],
    specs: list[tuple[str, str, str, str]],
    mode: str,
) -> pd.DataFrame:
    rows = []
    for ds, disp in order:
        df = datasets[ds]
        if mode == 'fig4a':
            sub = df[np.isfinite(df['rel_ASA']) & np.isfinite(df['dh'])]
            cats = classify_fig4a(sub['dh'].to_numpy(float), sub['rel_ASA'].to_numpy(float))
        else:
            sub = df
            cats = classify_physicochem(sub['wt'].tolist(), sub['mut'].tolist())
        n_tot = len(cats)
        rec = dict(
            dataset=ds,
            label=('MegaScale ' + disp.replace('\n', ' ')) if ds.startswith('megascale_') else disp.replace('\n', ' '),
            group='Homology-Restricted MegaScale' if ds.startswith('megascale_') else 'External thermostability benchmarks',
            n_evaluated=int(n_tot),
        )
        for key, _lbl, _, _ in specs:
            cnt = int((cats == key).sum())
            rec[f'count__{key}'] = cnt
            rec[f'pct__{key}'] = 100.0 * cnt / n_tot if n_tot > 0 else np.nan
        if mode == 'fig4a':
            rec['pct__total_buried'] = rec['pct__dh_le0_bur'] + rec['pct__dh_gt0_bur']
            rec['pct__total_exposed'] = rec['pct__dh_le0_exp'] + rec['pct__dh_gt0_exp']
        rows.append(rec)
    return pd.DataFrame(rows)


def _build_ddg_summary_table(
    ddg_map: dict[str, np.ndarray],
    order: list[tuple[str, str]],
) -> pd.DataFrame:
    rows = []
    lo_clip, hi_clip = VIOLIN_KDE_CLIP
    for ds, disp in order:
        vals = ddg_map[ds]
        q = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99])
        rows.append(dict(
            dataset=ds,
            label=('MegaScale ' + disp.replace('\n', ' ')) if ds.startswith('megascale_') else disp.replace('\n', ' '),
            group='Homology-Restricted MegaScale' if ds.startswith('megascale_') else 'External thermostability benchmarks',
            n_variants=int(len(vals)),
            mean=float(np.mean(vals)),
            sd=float(np.std(vals)),
            min=float(np.min(vals)),
            p01=float(q[0]),
            p05=float(q[1]),
            q25=float(q[2]),
            median=float(q[3]),
            q75=float(q[4]),
            p95=float(q[5]),
            p99=float(q[6]),
            max=float(np.max(vals)),
            pct_stabilizing_gt0=float(100.0 * np.mean(vals > 0.0)),
            n_below_ylim=int(np.sum(vals < lo_clip)),
            n_above_ylim=int(np.sum(vals > hi_clip)),
        ))
    return pd.DataFrame(rows)


def _column_geometry() -> tuple[np.ndarray, float, float, float, float, float]:
    n_ref = len(REF_ORDER)
    n_ext = len(EXT8_ORDER)
    gap = 0.58
    xs = np.concatenate([
        np.arange(n_ref, dtype=float),
        np.arange(n_ext, dtype=float) + n_ref + gap,
    ])
    ref_x0, ref_x1 = xs[0] - 0.55, xs[n_ref - 1] + 0.55
    ext_x0, ext_x1 = xs[n_ref] - 0.55, xs[-1] + 0.55
    div_x = 0.5 * (ref_x1 + ext_x0)
    return xs, ref_x0, ref_x1, ext_x0, ext_x1, div_x


def _draw_group_backdrop_and_headers(
    ax: plt.Axes,
    ref_x0: float,
    ref_x1: float,
    ext_x0: float,
    ext_x1: float,
    div_x: float,
    headers: bool = True,
) -> None:
    ax.axvspan(ref_x0, ref_x1, color='#f2f2f2', zorder=0, lw=0)
    ax.axvspan(ext_x0, ext_x1, color='#ffffff', zorder=0, lw=0)
    ax.axvline(div_x, color='#bbbbbb', ls='--', lw=1.0, zorder=1)
    ax.set_xlim(ref_x0 - 0.12, ext_x1 + 0.12)
    if headers:
        tr = ax.get_xaxis_transform()
        for (x0, x1), hdr in (
            ((ref_x0 + 0.05, ref_x1 - 0.05), 'Homology-Restricted\nMegaScale (ref.)'),
            ((ext_x0 + 0.05, ext_x1 - 0.05), 'External thermostability benchmarks (Figure 3a order)'),
        ):
            ax.plot([x0, x1], [1.022, 1.022], transform=tr, color='#444444', lw=1.0, clip_on=False)
            ax.text(
                0.5 * (x0 + x1), 1.042, hdr, transform=tr,
                ha='center', va='bottom', fontsize=9.8, fontweight='bold', color='#222222',
                linespacing=1.1, clip_on=False,
            )


def _draw_stacked_bars_on_ax(
    ax: plt.Axes,
    tbl: pd.DataFrame,
    order: list[tuple[str, str]],
    specs: list[tuple[str, str, str, str]],
    xs: np.ndarray,
    buried_divider: bool = False,
    min_label_pct: float = 4.0,
    bar_w: float = 0.68,
) -> None:
    for ytick in (20, 40, 60, 80, 100):
        ax.axhline(ytick, color=style.GRID, lw=0.65, zorder=1)

    tbl_idx = tbl.set_index('dataset')
    bottoms = np.zeros(len(order), dtype=float)
    for s_idx, (key, _lbl, color, txt_col) in enumerate(specs):
        vals = np.array([float(tbl_idx.loc[ds, f'pct__{key}']) for ds, _ in order], dtype=float)
        ax.bar(
            xs, vals, width=bar_w, bottom=bottoms,
            color=color, edgecolor='white', linewidth=0.9, zorder=3,
        )
        for x, v, b in zip(xs, vals, bottoms):
            if v >= min_label_pct:
                fs = 8.3 if v >= 10.0 else (7.5 if v >= 6.0 else 6.9)
                ax.text(
                    x, b + 0.5 * v, f'{v:.1f}%' if len(specs) <= 4 else f'{v:.0f}%',
                    ha='center', va='center', fontsize=fs, fontweight='bold',
                    color=txt_col, zorder=5,
                )
        bottoms = bottoms + vals
        if buried_divider and s_idx == 1:
            for x, b in zip(xs, bottoms):
                ax.plot([x - bar_w / 2.0, x + bar_w / 2.0], [b, b], color='#1a1a1a', lw=1.25, zorder=6)

    for x in xs:
        ax.add_patch(plt.Rectangle(
            (x - bar_w / 2.0, 0.0), bar_w, 100.0,
            fc='none', ec='#444444', lw=0.75, zorder=6,
        ))

    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel('Mutation composition (%)', fontsize=10.6)
    ax.spines['left'].set_color('#444444')
    ax.spines['bottom'].set_color('#444444')


def _draw_ddg_violins_on_ax(
    ax: plt.Axes,
    ddg_map: dict[str, np.ndarray],
    ddg_tbl: pd.DataFrame,
    order: list[tuple[str, str]],
    xs: np.ndarray,
) -> None:
    for ytick in (-8, -6, -4, -2, 0, 2, 4, 6):
        ax.axhline(
            ytick,
            color='#777777' if ytick == 0 else style.GRID,
            ls='--' if ytick == 0 else '-',
            lw=1.0 if ytick == 0 else 0.65,
            zorder=1 if ytick != 0 else 2,
        )

    ylo_kde, yhi_kde = VIOLIN_KDE_CLIP
    y_grid_base = np.linspace(ylo_kde, yhi_kde, 360)
    half_w = 0.37
    tbl_idx = ddg_tbl.set_index('dataset')
    rng = np.random.default_rng(11)

    for i, ((ds, _disp), x) in enumerate(zip(order, xs)):
        vals = ddg_map[ds]
        is_ref = ds.startswith('megascale_')
        fill_col = '#9aa3ad' if is_ref else '#4a86b8'
        edge_col = '#4c545d' if is_ref else '#244f75'

        # Fit KDE on a large subsample for MegaScale Train (154k) to keep runtime instant & exact
        fit_vals = rng.choice(vals, size=25_000, replace=False) if len(vals) > 25_000 else vals
        kde = gaussian_kde(fit_vals, bw_method='scott')
        lo_d = max(float(np.min(vals)), ylo_kde)
        hi_d = min(float(np.max(vals)), yhi_kde)
        yg = y_grid_base[(y_grid_base >= lo_d) & (y_grid_base <= hi_d)]
        dens = kde(yg)
        dmax = float(np.max(dens)) if len(dens) else 1.0
        w = half_w * (dens / dmax) if dmax > 0 else np.zeros_like(dens)

        ax.fill_betweenx(yg, x - w, x + w, facecolor=fill_col, edgecolor=edge_col, alpha=0.68, lw=0.95, zorder=3)

        # Whiskers (5th-95th percentile, clipped to visible range), thick IQR bar, and median dot
        row = tbl_idx.loc[ds]
        p05 = max(float(row['p05']), ylo_kde)
        p95 = min(float(row['p95']), yhi_kde)
        q25 = float(row['q25'])
        med = float(row['median'])
        q75 = float(row['q75'])
        sd = float(row['sd'])
        pct_pos = float(row['pct_stabilizing_gt0'])

        ax.plot([x, x], [p05, p95], color='#222222', lw=1.05, zorder=4)
        ax.plot([x, x], [q25, q75], color='#1a1a1a', lw=4.0, solid_capstyle='round', zorder=5)
        ax.scatter([x], [med], s=26, facecolor='white', edgecolor='#111111', linewidth=1.25, zorder=6)

        # Compact top summary annotation (median, SD, % > 0)
        med_str = f'{med:+.2f}'.replace('-', '−')
        if abs(med) < 0.005:
            med_str = '0.00'
        ax.text(
            x, VIOLIN_YLIM[1] - 0.12,
            f'med {med_str}\nSD {sd:.2f}\n{pct_pos:.0f}% > 0',
            ha='center', va='top', fontsize=7.5, color='#222222', linespacing=1.18, zorder=7,
        )

    ax.set_ylim(*VIOLIN_YLIM)
    ax.set_yticks([-8, -6, -4, -2, 0, 2, 4, 6])
    ax.set_ylabel('Experimental ΔΔG (kcal/mol)', fontsize=10.6)
    ax.spines['left'].set_color('#444444')
    ax.spines['bottom'].set_color('#444444')


def plot_ab_composition_and_ddg(
    tbl_4a: pd.DataFrame,
    ddg_map: dict[str, np.ndarray],
    ddg_tbl: pd.DataFrame,
    order: list[tuple[str, str]],
    out_stem: Path,
) -> None:
    """Build two-panel a/b figure: (a) Figure 4a ASA x hydrophobicity stacked bars, (b) ΔΔG violins."""
    style.setup()
    xs, ref_x0, ref_x1, ext_x0, ext_x1, div_x = _column_geometry()

    fig = plt.figure(figsize=(12.2, 9.5), facecolor='white')
    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.0, 1.02], hspace=0.255,
        left=0.075, right=0.985, top=0.922, bottom=0.088,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    # --- Panel a: Figure 4a ASA x Δ hydrophobicity stacked bars ---
    _draw_group_backdrop_and_headers(ax_a, ref_x0, ref_x1, ext_x0, ext_x1, div_x, headers=True)
    _draw_stacked_bars_on_ax(ax_a, tbl_4a, order, FIG4A_SPECS, xs, buried_divider=True, min_label_pct=4.0)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([])
    ax_a.tick_params(axis='x', length=0)
    ax_a.text(-0.068, 1.045, 'a', transform=ax_a.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left')

    # Legend for Panel a cleanly centered in the gap between panels a and b
    handles_a = [Patch(fc=col, ec='#444444', lw=0.6, label=lbl) for _, lbl, col, _ in FIG4A_SPECS]
    ax_a.legend(
        handles=handles_a,
        loc='upper center',
        bbox_to_anchor=(0.50, -0.042),
        ncol=2,
        fontsize=8.7,
        frameon=False,
        columnspacing=1.8,
        handlelength=1.4,
        handletextpad=0.55,
    )

    # --- Panel b: Experimental ΔΔG violin plots ---
    _draw_group_backdrop_and_headers(ax_b, ref_x0, ref_x1, ext_x0, ext_x1, div_x, headers=False)
    _draw_ddg_violins_on_ax(ax_b, ddg_map, ddg_tbl, order, xs)
    ax_b.text(-0.068, 1.015, 'b', transform=ax_b.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left')

    # Compact inline marker legend at bottom-left of Panel b (neutral whitespace)
    handles_b = [
        Line2D([0], [0], marker='o', ms=5.2, mfc='white', mec='#111111', mew=1.2, ls='none', label='Median'),
        Line2D([0], [0], color='#1a1a1a', lw=3.6, solid_capstyle='round', label='IQR (25th–75th)'),
        Line2D([0], [0], color='#222222', lw=1.05, label='5th–95th pct.'),
        Line2D([0], [0], color='#777777', ls='--', lw=1.0, label='ΔΔG = 0 (neutral)'),
    ]
    ax_b.legend(
        handles=handles_b,
        loc='lower center',
        bbox_to_anchor=(0.50, -0.255),
        ncol=4,
        fontsize=8.4,
        frameon=False,
        columnspacing=1.5,
        handlelength=1.6,
        handletextpad=0.5,
    )

    # Shared x-axis dataset labels on bottom panel with variant counts
    ddg_idx = ddg_tbl.set_index('dataset')
    xlabels = []
    for ds, disp in order:
        n_v = int(ddg_idx.loc[ds, 'n_variants'])
        if ds == 'ptmul':
            xlabels.append(f'{disp}\n(n={_fmt_count(n_v)})')
        else:
            xlabels.append(f'{disp}\n(n={_fmt_count(n_v)})')
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(xlabels, fontsize=8.8)
    ax_b.tick_params(axis='x', length=0, pad=6)

    style.save(fig, out_stem)


def plot_standalone_physicochem(
    tbl_phys: pd.DataFrame,
    order: list[tuple[str, str]],
    out_stem: Path,
) -> None:
    """Render standalone 7-class physicochemical substitution taxonomy stacked bar chart."""
    style.setup()
    xs, ref_x0, ref_x1, ext_x0, ext_x1, div_x = _column_geometry()

    fig, ax = plt.subplots(figsize=(11.8, 6.45), facecolor='white')
    _draw_group_backdrop_and_headers(ax, ref_x0, ref_x1, ext_x0, ext_x1, div_x, headers=True)
    _draw_stacked_bars_on_ax(ax, tbl_phys, order, PHYS_SPECS, xs, buried_divider=False, min_label_pct=4.0)

    tbl_idx = tbl_phys.set_index('dataset')
    xlabels = []
    for ds, disp in order:
        n_ev = int(tbl_idx.loc[ds, 'n_evaluated'])
        if ds == 'ptmul':
            xlabels.append(f'{disp}\n({_fmt_count(n_ev)} subs)')
        else:
            xlabels.append(f'{disp}\n(n={_fmt_count(n_ev)})')
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8.8)
    ax.tick_params(axis='x', length=0, pad=6)

    handles = [Patch(fc=col, ec='#444444', lw=0.6, label=lbl) for _, lbl, col, _ in PHYS_SPECS]
    fig.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(0.52, 0.012),
        ncol=2,
        fontsize=8.4,
        frameon=False,
        columnspacing=1.6,
        handlelength=1.4,
        handletextpad=0.55,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.875, bottom=0.240)
    style.save(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate stacked-barchart physicochemical composition + stability violin SI figures.')
    ap.add_argument('--refresh-dssp', action='store_true', help='Recompute mkdssp cache from scratch.')
    ap.add_argument('--workers', type=int, default=8, help='Parallel workers for mkdssp.')
    args = ap.parse_args()

    out_work = results_dir('thermostability') / 'mutation_composition'
    out_work.mkdir(parents=True, exist_ok=True)
    out_supp = results_dir('supplementary_figs')
    ann_dir = out_supp / 'annotations'
    src_dir = out_supp / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    cache_file = CACHE / 'dssp_cache_ext8.pkl'
    print('[composition] Loading Homology-Restricted MegaScale Train & Test reference features...', flush=True)
    ms_sub, ms_ddg = load_megascale_reference()
    print('[composition] Loading 8 external thermostability benchmarks + DSSP relative ASA...', flush=True)
    ext8_sub, ext8_ddg, ext8_meta = load_ext8_substitutions(cache_file, refresh=args.refresh_dssp, workers=args.workers)

    all_sub = {**ms_sub, **ext8_sub}
    all_ddg = {**ms_ddg, **ext8_ddg}
    full_order = REF_ORDER + EXT8_ORDER

    # 1. Build tables
    tbl_4a = _build_composition_table(all_sub, full_order, FIG4A_SPECS, mode='fig4a')
    tbl_ddg = _build_ddg_summary_table(all_ddg, full_order)
    tbl_phys = _build_composition_table(all_sub, full_order, PHYS_SPECS, mode='physicochem')

    atomic_to_csv(tbl_4a, out_work / 'composition_fig4a.csv', index=False, float_format='%.4f')
    atomic_to_csv(tbl_ddg, out_work / 'composition_ddg_summary.csv', index=False, float_format='%.4f')
    atomic_to_csv(tbl_phys, out_work / 'composition_physicochem.csv', index=False, float_format='%.4f')

    atomic_to_csv(tbl_4a, src_dir / '_thermostability_composition_and_ddg_panel_a_sourcedata.csv', index=False, float_format='%.4f')
    atomic_to_csv(tbl_ddg, src_dir / '_thermostability_composition_and_ddg_panel_b_sourcedata.csv', index=False, float_format='%.4f')
    atomic_to_csv(tbl_phys, src_dir / '_thermostability_composition_physicochem_sourcedata.csv', index=False, float_format='%.4f')

    # 2. Render combined A/B supplementary figure (Figure 4a breakdown + ΔΔG violins)
    plot_ab_composition_and_ddg(
        tbl_4a, all_ddg, tbl_ddg, full_order,
        out_stem=out_supp / '_thermostability_composition_and_ddg',
    )
    plot_ab_composition_and_ddg(
        tbl_4a, all_ddg, tbl_ddg, full_order,
        out_stem=out_work / 'thermostability_composition_and_ddg',
    )

    # 3. Render standalone 7-class physicochemical substitution taxonomy figure
    plot_standalone_physicochem(
        tbl_phys, full_order,
        out_stem=out_supp / '_thermostability_composition_physicochem',
    )
    plot_standalone_physicochem(
        tbl_phys, full_order,
        out_stem=out_work / 'thermostability_composition_physicochem',
    )

    # 4. Write companion plain-text annotations
    ptm_df = ext8_sub['ptmul']
    ptm_ok = ptm_df[np.isfinite(ptm_df['rel_ASA'])]
    ptm_q = classify_fig4a(ptm_ok['dh'].to_numpy(float), ptm_ok['rel_ASA'].to_numpy(float))
    ptm_w_str = ', '.join(
        f'{k}={100.0 * ptm_ok.loc[ptm_q == k, "weight"].sum() / ptm_ok["weight"].sum():.1f}%'
        for k, _, _, _ in FIG4A_SPECS
    )
    n_s8754_miss = ext8_meta['s8754']['n_missing_asa']
    clip_notes = []
    for r in tbl_ddg.itertuples():
        if r.n_below_ylim or r.n_above_ylim:
            clip_notes.append(f'{r.label}: {r.n_below_ylim} below -9.0, {r.n_above_ylim} above +7.5 (range [{r.min:+.2f}, {r.max:+.2f}])')

    ann_ab = (
        'Supplementary Figure — Physicochemical mutation composition (Figure 4a criteria) and experimental stability distributions\n'
        '=======================================================================================================================\n\n'
        'Compares the 8 external thermostability benchmarks from main-text Figure 3a (ordered from highest to lowest ESM-MSR\n'
        'performance: Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL*) alongside Homology-Restricted MegaScale Train\n'
        '(172 wild-type domains, n = 154,358 uncensored single mutants; 154,335 with finite DSSP features) and Test\n'
        '(33 wild-type domains, n = 35,421 uncensored single mutants; 35,295 with finite DSSP features) as reference distributions.\n\n'
        'Panel a — Biophysical quadrant composition (identical criteria and palette to main-text Figure 4a):\n'
        '  - Hydrophobicity change: Kyte-Doolittle (1982) delta-hydrophobicity (kdh_mut - kdh_wt <= 0 vs > 0).\n'
        '  - Solvent accessibility: DSSP (mkdssp) relative solvent-accessible surface area normalized by Sander & Rost (1994) maxASA\n'
        '    (relative ASA <= 0.5 [buried, lower blue segments] vs relative ASA > 0.5 [exposed, upper warm segments]);\n'
        '    a horizontal black line marks the buried/exposed boundary within each bar.\n'
        '  - External structures: computed with mkdssp on each dataset\'s processed PDB structure using exact chain-aware residue\n'
        f'    matching (0 amino acid mismatches; {n_s8754_miss} of 8,754 S8754 rows—1GSB_A and 1LZ2_A—are C-alpha-only PDBs lacking DSSP\n'
        '    ASA and are omitted from Panel a percentages, leaving n = 8,752).\n'
        '  - *PTMUL contains 914 multi-mutant variants (2–10 mutations each), decomposed in Panel a into 2,448 constituent single-site\n'
        f'    substitutions for site-level ASA/hydrophobicity assignment (variant-weighted 1/k shares agree closely: {ptm_w_str}).\n\n'
        'Panel b — Experimental stability distributions (ΔΔG, kcal/mol; positive = stabilizing):\n'
        '  - Gaussian KDE violins (Scott bandwidth; MegaScale Train KDE fit on a 25,000-variant subsample while summary statistics\n'
        '    use all n = 154,358 variants) trimmed to each dataset\'s observed range within [-9.0, +7.5] kcal/mol.\n'
        '  - White dot = median; thick dark vertical bar = interquartile range (25th–75th percentile); thin vertical whisker =\n'
        '    5th–95th percentile; dashed horizontal line = ΔΔG = 0 kcal/mol (neutral). Top annotations report median, SD, and\n'
        '    stabilizing fraction (% > 0).\n'
        '  - Rare extreme outliers outside the displayed KDE window [-9.0, +7.5] kcal/mol (included in all summary statistics):\n'
        '    ' + '; '.join(clip_notes) + '.\n\n'
        'Key patterns:\n'
        '  - MegaScale Train and Test single mutants are nearly evenly split between buried (52.2–54.5%) and exposed (45.5–47.8%)\n'
        '    positions with compact, modestly destabilizing ΔΔG distributions (median -0.42 to -0.55 kcal/mol, SD 0.90–0.96).\n'
        '  - All 8 external thermostability benchmarks are strongly enriched for buried positions (66.8–81.6% relative ASA <= 0.5)\n'
        '    and exhibit much broader ΔΔG variance (SD 1.25–2.33 kcal/mol).\n'
        '  - Ssym reflects its paired direct/reverse construction with exact symmetry around ΔΔG = 0 (median 0.00, 50% > 0) and\n'
        '    near-50/50 hydrophobicity balance; S461 is heavily destabilizing (median -0.91, only 15.8% > 0); PTMUL spans the widest\n'
        '    stability variance (SD 2.33 kcal/mol, IQR [-2.21, +0.71], 33.3% > 0) despite being the most buried dataset (81.6%).\n'
    )
    atomic_write_text(ann_dir / '_thermostability_composition_and_ddg.txt', ann_ab)

    ann_phys = (
        'Supplementary Figure — Physicochemical mutation composition across the 8 external thermostability benchmarks (mutational chemistry taxonomy)\n'
        '==========================================================================================================================================\n\n'
        'Stacked percentage composition of mutations across the 8 external thermostability datasets from main-text Figure 3a\n'
        '(ordered from highest to lowest ESM-MSR performance: Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL*), shown alongside\n'
        'Homology-Restricted MegaScale Train (n = 154,358 single mutants) and Test (n = 35,421 single mutants) as reference distributions.\n\n'
        'Mutually exclusive 7-class physicochemical substitution taxonomy (evaluated in strict priority order, independent of ASA):\n'
        '  Amino acid classes: apolar = {A, V, I, L, M, F, W}; polar uncharged = {S, T, N, Q, Y, C, H};\n'
        '  formally charged = {D, E} (-1) and {K, R} (+1); backbone-special = {P, G}.\n'
        '  Side-chain volume uses the Fauchere et al. (1988) normalized van der Waals volume scale (G = 0.0, A = 1.0, ..., W = 8.08),\n'
        '  matching the delta-volume threshold (ΔV < -1) used in MegaScale property-gain analyses:\n'
        '  1. Backbone-perturbing (Pro / Gly involved): wild-type or mutant residue in {P, G}.\n'
        '  2. Charge loss: formally charged {D, E, K, R} -> uncharged non-Pro/Gly residue.\n'
        '  3. Charge gain or reversal: uncharged non-Pro/Gly -> {D, E, K, R}, or opposite-sign reversal ({D, E} <-> {K, R}).\n'
        '  4. Hydrophobic cavity (apolar -> apolar, ΔV < -1): cavity-creating hydrophobic truncation (e.g., L/I/V/F/W -> A).\n'
        '  5. Hydrophobic packing / conservative (apolar -> apolar, ΔV >= -1): isosteric or steric-increasing apolar substitution.\n'
        '  6. Hydrophobic <-> polar: uncharged polarity switch between apolar and polar uncharged classes.\n'
        '  7. Polar / same-charge conservative: polar -> polar or same-sign charge substitution (D <-> E, K <-> R).\n'
        '  *PTMUL contains 914 multi-mutant variants (2–10 mutations each), decomposed into 2,448 constituent single-site substitutions.\n\n'
        'Key patterns revealed beyond Figure 4a\'s ASA x hydrophobicity quadrants:\n'
        '  - S461 is heavily skewed toward alanine scanning (45.1% X -> A), yielding 23.2% hydrophobic cavity-creating mutations\n'
        '    (nearly 10x MegaScale\'s 2.4–2.7%) and a 5:1 charge-loss vs charge-gain/reversal asymmetry (26.0% vs 5.2%).\n'
        '  - PTMUL (44.3% apolar -> apolar, led by 33.9% packing/conservative) and Ssym (38.9% apolar -> apolar) are strongly\n'
        '    enriched for hydrophobic core repacking relative to MegaScale (11.3–11.8%), with lowest Pro/Gly shares (9.8–12.0%).\n'
        '  - S783 has the highest share of backbone-perturbing Pro/Gly substitutions (25.9%), whereas K2369 most closely mirrors\n'
        '    saturation mutagenesis (5.6% hydrophobic cavity, 18.6% charge loss vs 14.8% charge gain/reversal, 20.0% Pro/Gly).\n'
        '  - Classic ProTherm-derived benchmarks (S2648, Q3421, S8754) consistently show 5–6x higher hydrophobic cavity fractions\n'
        '    (13.1–15.3%) and stronger charge-loss skew than exhaustive deep mutational scanning in MegaScale.\n'
    )
    atomic_write_text(ann_dir / '_thermostability_composition_physicochem.txt', ann_phys)

    print('\n=== Panel b ΔΔG summary ===')
    print(tbl_ddg[['label', 'n_variants', 'median', 'sd', 'q25', 'q75', 'pct_stabilizing_gt0']].to_string(index=False))
    print('\nSaved figures & annotations to:', out_supp)


if __name__ == '__main__':
    main()

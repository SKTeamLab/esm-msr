#!/usr/bin/env python3
"""Build performance-only ESM3 / ESMC family versions of Main-Text Figures 1–4.

Compares strictly the 9 ESM3 / ESMC models:
  Zero-shot (independent masking, pLDDT=1 where applicable, no calibration):
    1. ESM3-small-open
    2. ESM3-medium
    3. ESM3-large
    4. ESMC-600M
    5. ESMC-6B
  Retrained on Homology-Restricted MegaScale (MSR, 3-seed means):
    6. ESM-MSR          (FINAL_p0; WT r2/a4, MT r16/a16 on ESM3-small-open)
    7. ESM-MSR-small    (FINAL_p0_r2a4; WT r2/a4, MT r2/a4 on ESM3-small-open)
    8. ESMC-600M-MSR    (FINAL_p0_esmc600m)
    9. ESMC-6B-MSR      (FINAL_p0_esmc6b)

Outputs (performance panels only; no architecture/cycle schematics or GUI screenshots;
no embedded titles/captions per analysis convention Rule 7) are written to:
  analysis/results/esm_family_main_figs/
    - figure1_esm_family.png  (Main Fig. 1b–d: MegaScale stab/destab, NDCG@96, additive vs epistatic doubles)
    - figure2_esm_family.png  (Main Fig. 2d, e, g, h: 4-level domain-grouped epistasis residual hierarchy)
    - figure3_esm_family.png  (Main Fig. 3a–d: External thermo, 5 OOD sets, PGym 5 categories, Pareto)
    - figure4_esm_family.png  (Main Fig. 4a–g: Property gain @ k=96 + MegaScale/Domainome/PGym screening)
    - annotations/*.txt       (Companion plain-text titles, panel descriptions, and methodological notes)
    - source_data/*.csv       (Machine-readable tables behind every panel)

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    PYTHONPATH=src:analysis:analysis/scripts:. \\
    MSR_ROOT=/path/to/msr_root \\
    MSR_DATA_DIR=/path/to/esm-msr/data \\
    MSR_TSUBOYAMA_FEATS_CSV=/path/to/tsuboyama_all_subs_corrected_feats.csv \\
    python analysis/scripts/build_esm_family_main_figures.py --B 100 --only fig1,fig2,fig3,fig4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPTS_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import screening as scr_core
from msr_analysis import style
from msr_analysis.boot import SpearmanEngine, ci
from msr_analysis.data import Frame, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.mgnify import load_mgnify
from msr_analysis.paths import (
    MSR_ROOT,
    PARENT_DATASET,
    REFERENCE,
    TSUBOYAMA_FEATS_CSV,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
    runner_folder,
)
from msr_analysis.proteingym import assay_has_multi, pgym_reference
from msr_analysis.stats import boot_domain_seeds, holm, make_domain_seed_draws
from pairwise_ensemble_heatmap import canonical_thermo_id
from pipelines._tsu_common import (
    K_NDCG,
    ndcg96_rectified,
    per_library,
    rho_fn,
)
from pipelines import p06_epistasis_hierarchy as p06
from pipelines import p09_screening as p09
from _si_esm3_loaders import _eval_pgym_dir_single_run, _extract_frame_preds_from_csv, _read_mgnify_csv


# ----------------------------------------------------------------------------------------------
# 1. Canonical 9-model roster & palette
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    name: str          # Display name
    key: str           # Short internal prediction key prefix
    cat: str           # 'zeroshot' | 'transfer'
    color: str         # Primary hex color
    marker: str        # '^' for zero-shot, 's' for MSR
    ls: str            # Line style for Fig 4 curves
    lw: float          # Line width for Fig 4 curves
    kind: str          # 'zs' | 'ft'
    src: str           # Subpath in esm3_zeroshot_catalog (zs) or FINAL_* family name (ft)
    pair_label: str    # Bottom x-tick label on Fig 1c
    fig4a_label: str   # X-tick label on Fig 4a
    has_pgym_multi: bool = False


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name='ESM3-small-open', key='esm3_so', cat='zeroshot', color='#7f8c8d',
        marker='^', ls=':', lw=2.0, kind='zs', src='esm3-small-open-true-zs/independent',
        pair_label='ESM3-small-open\n(Masked → Indep.)', fig4a_label='ESM3-\nsmall-open',
        has_pgym_multi=True,
    ),
    ModelSpec(
        name='ESM3-medium', key='esm3_m', cat='zeroshot', color='#4a7fb5',
        marker='^', ls='--', lw=1.9, kind='zs', src='esm3-medium-2024-08',
        pair_label='ESM3-medium\n(Masked → Indep.)', fig4a_label='ESM3-\nmedium',
        has_pgym_multi=True,
    ),
    ModelSpec(
        name='ESM3-large', key='esm3_l', cat='zeroshot', color='#1d3f72',
        marker='^', ls='-.', lw=1.9, kind='zs', src='esm3-large-2024-03',
        pair_label='ESM3-large\n(Masked → Indep.)', fig4a_label='ESM3-\nlarge',
        has_pgym_multi=True,
    ),
    ModelSpec(
        name='ESMC-600M', key='esmc_600m', cat='zeroshot', color='#d4a017',
        marker='^', ls='--', lw=1.9, kind='zs', src='esmc-600m-true-zs/independent',
        pair_label='ESMC-600M\n(Masked → Indep.)', fig4a_label='ESMC-\n600M',
        has_pgym_multi=False,
    ),
    ModelSpec(
        name='ESMC-6B', key='esmc_6b', cat='zeroshot', color='#c2185b',
        marker='^', ls='-.', lw=1.9, kind='zs', src='esmc-6b-true-zs/independent',
        pair_label='ESMC-6B\n(Masked → Indep.)', fig4a_label='ESMC-\n6B',
        has_pgym_multi=False,
    ),
    ModelSpec(
        name='ESM-MSR', key='esm_msr', cat='transfer', color='#000000',
        marker='s', ls='-', lw=2.7, kind='ft', src='FINAL_p0',
        pair_label='ESM-MSR\n(WT- → Dual-view)', fig4a_label='ESM-MSR\nWT-view',
        has_pgym_multi=True,
    ),
    ModelSpec(
        name='ESM-MSR-small', key='esm_msr_small', cat='transfer', color='#00897b',
        marker='s', ls='-', lw=2.1, kind='ft', src='FINAL_p0_r2a4',
        pair_label='ESM-MSR-small\n(WT- → Dual-view)', fig4a_label='ESM-MSR-\nsmall',
        has_pgym_multi=False,
    ),
    ModelSpec(
        name='ESMC-600M-MSR', key='esmc_600m_msr', cat='transfer', color='#b57f00',
        marker='s', ls='-', lw=2.1, kind='ft', src='FINAL_p0_esmc600m',
        pair_label='ESMC-600M-MSR\n(WT- → Dual-view)', fig4a_label='ESMC-600M-\nMSR',
        has_pgym_multi=False,
    ),
    ModelSpec(
        name='ESMC-6B-MSR', key='esmc_6b_msr', cat='transfer', color='#880e4f',
        marker='s', ls='-', lw=2.1, kind='ft', src='FINAL_p0_esmc6b',
        pair_label='ESMC-6B-MSR\n(WT- → Dual-view)', fig4a_label='ESMC-6B-\nMSR',
        has_pgym_multi=False,
    ),
)
MODEL_BY_NAME: dict[str, ModelSpec] = {m.name: m for m in MODELS}
MODEL_NAMES: list[str] = [m.name for m in MODELS]
CAT_TITLES = {
    'zeroshot': 'Zero-shot',
    'transfer': 'Retrained on Homology-Restricted MegaScale',
}
CAT_TITLES_2LINE = {
    'zeroshot': 'Zero-shot',
    'transfer': 'Retrained on Homology-\nRestricted MegaScale',
}

FIG3A_SETS = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'ptmul']
FIG3A_LABELS = {
    'ssym': 'Ssym', 's461': 'S461', 'k2369': 'K2369', 's783': 'S783',
    's2648': 'S2648', 'q3421': 'Q3421', 's8754': 'S8754', 'ptmul': 'PTMUL',
}
EXT12_SETS = ['ssym', 's461', 's669', 'k2369', 'k3822', 's783', 's2648', 'q3421', 's8754', 'ptmul', 'ptmuld', 'm1261']
MULTI_THERMO_SETS = frozenset({'ptmul', 'ptmuld', 'm1261'})
PGYM_CATS = ['Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness']
PGYM_CAT_LABELS = {
    'Stability': 'Stability',
    'Expression': 'Expression',
    'Activity': 'Activity',
    'Binding': 'Binding',
    'OrganismalFitness': 'Org. fitness',
}
NONSTAB_CATS = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')


def _out_root() -> Path:
    d = _ANALYSIS_DIR / 'results' / 'esm_family_main_figs'
    (d / 'annotations').mkdir(parents=True, exist_ok=True)
    (d / 'source_data').mkdir(parents=True, exist_ok=True)
    return d


def _fmt_piut(p: float, B: int) -> str:
    if not np.isfinite(p):
        return ''
    min_p = 1.0 / max(B + 1, 1)
    if B >= 10000 and p <= 1.5 * min_p:
        return '<10^{-4}'
    if B >= 1000 and p <= 1.5 * min_p:
        return '<10^{-3}'
    if B >= 100 and p <= 1.5 * min_p:
        return '<0.01'
    if p < 0.01:
        return f'={p:.4f}'
    if p < 0.10:
        return f'={p:.3f}'
    return f'={p:.2f}'


def _p_to_stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ''
    if p < 1e-4:
        return '****'
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


# ----------------------------------------------------------------------------------------------
# 2. Unified prediction loaders across all 9 models
# ----------------------------------------------------------------------------------------------
_FRAME_CACHE: dict[str, Frame] = {}


def _zs_bench_file(spec: ModelSpec, ds: str) -> Path | None:
    base = MSR_ROOT / 'esm3_zeroshot_catalog' / spec.src
    rf = runner_folder(ds)
    parent = PARENT_DATASET.get(ds, ds)
    if ds in ('tsuboyama_capped_test', 'tsuboyama_capped_val', 'tsuboyama_mega_test', 'tsuboyama_mega_val'):
        p = base / 'megascale' / f'{rf}.csv'
    elif ds == 'domainome':
        p = base / 'domainome' / 'domainome.csv'
    else:
        p = base / 'external' / f'{ds}.csv'
        if not p.exists():
            p = base / 'external' / f'{parent}.csv'
    return p if p.exists() else None


def load_esm_family_frame(ds: str) -> Frame:
    """Return a Frame for ``ds`` containing ``{key}:{wt,comb,dep,epi}`` for all 9 models."""
    if ds in _FRAME_CACHE:
        return _FRAME_CACHE[ds]
    base_fr = load_frame(ds, heldout=True)
    sp = base_fr.spine.copy()
    preds: dict[str, np.ndarray] = {}

    # 4 fine-tuned MSR families (3 seeds each)
    ft_specs = [m for m in MODELS if m.kind == 'ft']
    fr_ft = load_final_frame(ds, families=[m.src for m in ft_specs], heldout=True)
    assert fr_ft is not None, f'Failed to load FINAL_* frame for {ds}'
    # Align ft spine to base_fr spine if lengths differ (should match identically)
    same_order = (len(fr_ft.spine) == len(sp)) and bool((fr_ft.spine['id'].astype(str).to_numpy() == sp['id'].astype(str).to_numpy()).all())
    if not same_order:
        ft_idx = pd.Series(np.arange(len(fr_ft.spine)), index=fr_ft.spine['id'].astype(str).to_numpy())
        ft_idx = ft_idx[~ft_idx.index.duplicated(keep='first')]
        take = ft_idx.reindex(sp['id'].astype(str).to_numpy()).to_numpy()

        def _remap(arr: np.ndarray) -> np.ndarray:
            out = np.full((arr.shape[0], len(sp)), np.nan, dtype=float)
            ok = np.isfinite(take)
            out[:, ok] = arr[:, take[ok].astype(int)]
            return out
    else:
        def _remap(arr: np.ndarray) -> np.ndarray:
            return arr

    n1 = (sp['n_mut'].to_numpy(int) == 1)
    for m in ft_specs:
        wt = _remap(fr_ft.preds[f'{m.src}:wt'])
        cb_raw = fr_ft.preds.get(f'{m.src}:comb')
        cb = _remap(cb_raw) if cb_raw is not None else wt.copy()
        cb_eff = np.where(np.isfinite(cb), cb, wt)
        dep = np.where(n1[None, :], wt, cb_eff)
        preds[f'{m.key}:wt'] = wt
        preds[f'{m.key}:comb'] = cb_eff
        preds[f'{m.key}:dep'] = dep
        preds[f'{m.key}:epi'] = cb_eff - wt

    # 5 zero-shot models (1 run each)
    for m in MODELS:
        if m.kind != 'zs':
            continue
        p = _zs_bench_file(m, ds)
        if p is None:
            raise FileNotFoundError(f'Missing {m.name} predictions on {ds}')
        d = _extract_frame_preds_from_csv(sp, p, ds)
        if not d:
            raise RuntimeError(f'Empty predictions for {m.name} on {ds} ({p})')
        wt = d['wt'][None, :]
        cb = d['comb'][None, :]
        dep = d['dep'][None, :]
        preds[f'{m.key}:wt'] = wt
        preds[f'{m.key}:comb'] = cb
        preds[f'{m.key}:dep'] = dep
        preds[f'{m.key}:epi'] = cb - wt

    fr = Frame(name=ds, spine=sp, preds=preds, notes={'models': MODEL_NAMES})
    _FRAME_CACHE[ds] = fr
    return fr


def load_pgym_per_assay_all9(assays: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    """Return ``(dep_by_model, wt_by_model, info_by_model)`` where arrays have shape ``(S, n_assays)``."""
    dep_map: dict[str, np.ndarray] = {}
    wt_map: dict[str, np.ndarray] = {}
    info_map: dict[str, dict] = {}
    cat = MSR_ROOT / 'esm3_zeroshot_catalog'

    for m in MODELS:
        if m.kind == 'zs':
            base = cat / m.src
            wt_dir = base / 'proteingym_wt'
            multi_dir = (base / 'proteingym_full_multi') if m.has_pgym_multi else None
            r_wt, _, inf_wt = _eval_pgym_dir_single_run(wt_dir, None, assays)
            if multi_dir is not None and multi_dir.is_dir():
                r_dep, _, inf_dep = _eval_pgym_dir_single_run(wt_dir, multi_dir, assays)
            else:
                r_dep, inf_dep = r_wt, inf_wt
            wt_map[m.name] = r_wt.to_numpy(float)[None, :]
            dep_map[m.name] = r_dep.to_numpy(float)[None, :]
            info_map[m.name] = inf_dep
        else:
            wt_rows, dep_rows = [], []
            inf_first = None
            for s in (1, 2, 3):
                wdir = MSR_ROOT / 'final_pgym_wt' / m.src / f's{s}'
                mdir = (MSR_ROOT / 'final_pgym_comb' / m.src / f's{s}') if m.has_pgym_multi else None
                r_wt, _, inf_w = _eval_pgym_dir_single_run(wdir, None, assays)
                if mdir is not None and mdir.is_dir():
                    r_dep, _, inf_d = _eval_pgym_dir_single_run(wdir, mdir, assays)
                else:
                    r_dep, inf_d = r_wt, inf_w
                wt_rows.append(r_wt.to_numpy(float))
                dep_rows.append(r_dep.to_numpy(float))
                if inf_first is None:
                    inf_first = inf_d
            wt_map[m.name] = np.vstack(wt_rows)
            dep_map[m.name] = np.vstack(dep_rows)
            info_map[m.name] = inf_first or {}
    return dep_map, wt_map, info_map


def load_mgnify_rocklin_all9(src: str) -> tuple[pd.DataFrame, dict[str, np.ndarray | None]]:
    """Return ``(spine, {model_name: (S, N) array or None})`` on held-out MGnify ('mgnify') or Rocklin ('rocklin_denovo')."""
    run = 'all' if src == 'mgnify' else 'rdenovo'
    fr0 = load_mgnify('FINAL_p0', run=run, heldout=True)
    sp = fr0.spine.copy()
    uids = pd.Index(sp['id'].astype(str))
    cat = MSR_ROOT / 'esm3_zeroshot_catalog'

    preds: dict[str, np.ndarray | None] = {}
    for m in MODELS:
        if m.kind == 'ft':
            arrs = []
            ok = True
            for s in (1, 2, 3):
                p = MSR_ROOT / 'final_mgnify' / m.src / f's{s}' / run / 'predictions.csv.gz'
                if not p.exists():
                    ok = False
                    break
                # Use deployed readout: combined_pred for multi-mutants, wt_lora_pred for singles (or combined_pred which handles both)
                hdr = set(pd.read_csv(p, nrows=0).columns)
                id_col = 'uid' if 'uid' in hdr else 'id'
                cols = [id_col] + [c for c in ('wt_lora_pred', 'combined_pred', 'n_mut') if c in hdr]
                df = pd.read_csv(p, usecols=cols, low_memory=False)
                df[id_col] = df[id_col].astype(str)
                df = df.drop_duplicates(id_col, keep='first').set_index(id_col)
                wt_v = df['wt_lora_pred'].reindex(uids).to_numpy(float) if 'wt_lora_pred' in df.columns else None
                cb_v = df['combined_pred'].reindex(uids).to_numpy(float) if 'combined_pred' in df.columns else None
                if wt_v is not None and cb_v is not None:
                    n1 = (sp['n_mut'].to_numpy(int) == 1)
                    v = np.where(n1, wt_v, np.where(np.isfinite(cb_v), cb_v, wt_v))
                else:
                    v = cb_v if cb_v is not None else wt_v
                arrs.append(v)
            preds[m.name] = np.vstack(arrs) if ok and arrs else None
        else:
            if m.name == 'ESM3-small-open':
                p = cat / m.src / 'mgnify' / 'predictions.csv.gz'
            elif m.name in ('ESM3-medium', 'ESM3-large'):
                fname = 'mgnify_predictions.csv.gz' if src == 'mgnify' else 'rocklin_denovo_predictions.csv.gz'
                p = cat / m.src / 'mgnify' / fname
            elif m.name == 'ESMC-600M':
                p = cat / m.src / 'mgnify' / 'predictions.csv.gz'
            elif m.name == 'ESMC-6B':
                # Only use full `all/predictions.csv.gz` on MGnify (do NOT substitute 30-WT `heldout` subset!)
                p = cat / m.src / 'mgnify' / ('all' if src == 'mgnify' else 'rdenovo') / 'predictions.csv.gz'
            else:
                p = None
            if p is None or not p.exists():
                preds[m.name] = None
                continue
            hdr = set(pd.read_csv(p, nrows=0).columns)
            id_col = 'uid' if 'uid' in hdr else 'id'
            c_use = 'combined_pred' if 'combined_pred' in hdr else ('wt_lora_pred' if 'wt_lora_pred' in hdr else 'esm3_score')
            cols = [id_col, c_use] + (['wt_lora_pred'] if ('wt_lora_pred' in hdr and c_use != 'wt_lora_pred') else [])
            df = pd.read_csv(p, usecols=cols, low_memory=False)
            df[id_col] = df[id_col].astype(str)
            df = df.drop_duplicates(id_col, keep='first').set_index(id_col)
            v = df[c_use].reindex(uids).to_numpy(float)
            if 'wt_lora_pred' in df.columns and c_use != 'wt_lora_pred':
                wt_v = df['wt_lora_pred'].reindex(uids).to_numpy(float)
                n1 = (sp['n_mut'].to_numpy(int) == 1)
                v = np.where(n1, wt_v, np.where(np.isfinite(v), v, wt_v))
            preds[m.name] = v[None, :]
    return sp, preds


# ----------------------------------------------------------------------------------------------
# 3. FIGURE 1 (Performance data only: Main Fig. 1b–d)
# ----------------------------------------------------------------------------------------------
def _boot_ds(M_arr: np.ndarray, dom_counts: np.ndarray, seed_w: dict[int, np.ndarray]) -> tuple[float, tuple[float, float], np.ndarray]:
    pt, reps = boot_domain_seeds(M_arr, B=len(dom_counts), counts=dom_counts, seed_weights=seed_w)
    return pt, ci(reps), reps


def _compute_fig1_grouped(
    fr: Frame,
    cols: list[dict],
    subsets: dict[str, tuple[np.ndarray, str, int]],
    metric_fn,
    B: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Compute per-domain metric + joint [domain x seed] bootstrap CIs and paired ESM-MSR > comp p-values."""
    groups = fr.spine['group'].astype(str).to_numpy()
    rows = []
    reps_by_sub: dict[str, dict[str, np.ndarray]] = {s: {} for s in subsets}

    for sub_name, (mask, which_key, min_n) in subsets.items():
        vmap: dict[str, pd.DataFrame] = {}
        n_var = int(mask.sum())
        for c in cols:
            k = c[which_key]
            V = per_library(fr, k, mask, metric_fn, min_n=min_n)
            vmap[c['name']] = V
        common_libs = sorted(set.intersection(*(set(v.index) for v in vmap.values())))
        n_var = int((mask & np.isin(groups, common_libs)).sum())
        dom_counts, seed_w = make_domain_seed_draws(len(common_libs), B=B, seed=seed)
        for c in cols:
            M_arr = vmap[c['name']].loc[common_libs].to_numpy(float)
            pt, (lo, hi), reps = _boot_ds(M_arr, dom_counts, seed_w)
            reps_by_sub[sub_name][c['name']] = reps
            rows.append(dict(
                column=c['name'], subset=sub_name, value=pt, lo=lo, hi=hi,
                n_domains=len(common_libs), n_variants=n_var, B=B,
            ))

    # One-sided paired bootstrap p-values: ESM-MSR > comparator on each subset
    p_holm_by_sub: dict[str, dict[str, float]] = {}
    p_raw_by_sub: dict[str, dict[str, float]] = {}
    p_iut_by_sub: dict[str, float] = {}
    for sub_name, rdict in reps_by_sub.items():
        r_ref = rdict['ESM-MSR']
        comps = [m.name for m in MODELS if m.name != 'ESM-MSR']
        raw_ps = []
        for comp in comps:
            diff = r_ref - rdict[comp]
            p_one = float((np.sum(diff <= 0.0) + 1.0) / (len(diff) + 1.0))
            raw_ps.append(p_one)
        adj = holm(np.asarray(raw_ps, dtype=float))
        p_raw_by_sub[sub_name] = dict(zip(comps, raw_ps))
        p_holm_by_sub[sub_name] = dict(zip(comps, adj))
        p_iut_by_sub[sub_name] = float(np.max(raw_ps))
    return pd.DataFrame(rows), p_iut_by_sub, p_holm_by_sub, p_raw_by_sub


def build_figure1_esm_family(B: int = 100) -> Path:
    print(f'\n[Fig 1] Building ESM/ESMC-family Figure 1 (B={B})...')
    fr = load_esm_family_frame('tsuboyama_capped_test')
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    n1 = (sp['n_mut'].to_numpy(int) == 1)
    n2 = (sp['n_mut'].to_numpy(int) == 2)

    cols_all = [
        dict(name=m.name, cat=m.cat, color=m.color, label=m.name,
             single=f'{m.key}:wt', double=f'{m.key}:comb', dep=f'{m.key}:dep')
        for m in MODELS
    ]
    cols_pair = [
        dict(name=m.name, cat=m.cat, color=m.color, label=m.pair_label,
             single=f'{m.key}:wt', double=f'{m.key}:comb')
        for m in MODELS
    ]

    # Panel a: Stabilizing / Destabilizing / Overall Spearman's rho
    t_rho, piut_rho, pholm_rho, praw_rho = _compute_fig1_grouped(
        fr, cols_all,
        subsets={
            'stabilizing': (use & (y > 0), 'dep', 3),
            'destabilizing': (use & (y < 0), 'dep', 3),
            'overall': (use, 'dep', 3),
        },
        metric_fn=rho_fn, B=B, seed=301,
    )

    # Panel b: Rectified NDCG@96 (singles / doubles / overall)
    t_ndcg, piut_ndcg, pholm_ndcg, praw_ndcg = _compute_fig1_grouped(
        fr, cols_all,
        subsets={
            'singles': (use & n1, 'single', 1),
            'doubles': (use & n2, 'double', 1),
            'overall': (use, 'dep', 1),
        },
        metric_fn=ndcg96_rectified, B=B, seed=520,
    )

    # Panel c: Additive vs Epistatic doubles Spearman's rho + within-model paired test
    dbl_mask = use & n2
    v_add = {m.name: per_library(fr, f'{m.key}:wt', dbl_mask, rho_fn, min_n=3) for m in MODELS}
    v_epi = {m.name: per_library(fr, f'{m.key}:comb', dbl_mask, rho_fn, min_n=3) for m in MODELS}
    common_dbl_libs = sorted(set.intersection(*(set(v.index) for v in v_add.values()), *(set(v.index) for v in v_epi.values())))
    dom_c_d, seed_w_d = make_domain_seed_draws(len(common_dbl_libs), B=B, seed=701)

    t3_rows = []
    epi_reps: dict[str, np.ndarray] = {}
    within_raw_p: dict[str, float] = {}
    n_dbl = int(dbl_mask.sum())
    for m in MODELS:
        Ma = v_add[m.name].loc[common_dbl_libs].to_numpy(float)
        Me = v_epi[m.name].loc[common_dbl_libs].to_numpy(float)
        pa, (loa, hia), ra = _boot_ds(Ma, dom_c_d, seed_w_d)
        pe, (loe, hie), re = _boot_ds(Me, dom_c_d, seed_w_d)
        epi_reps[m.name] = re
        within_raw_p[m.name] = float((np.sum((re - ra) <= 0.0) + 1.0) / (len(re) + 1.0))
        t3_rows.append(dict(column=m.name, subset='additive', value=pa, lo=loa, hi=hia, n_domains=len(common_dbl_libs), n_variants=n_dbl, B=B))
        t3_rows.append(dict(column=m.name, subset='epistatic', value=pe, lo=loe, hi=hie, n_domains=len(common_dbl_libs), n_variants=n_dbl, B=B))
    t_dbl = pd.DataFrame(t3_rows)
    within_holm = pd.Series(holm(np.array([within_raw_p[m.name] for m in MODELS])), index=MODEL_NAMES)
    comps_d = [m.name for m in MODELS if m.name != 'ESM-MSR']
    piut_dbl = float(np.max([
        (np.sum((epi_reps['ESM-MSR'] - epi_reps[c]) <= 0.0) + 1.0) / (len(epi_reps['ESM-MSR']) + 1.0)
        for c in comps_d
    ]))

    # Save source data
    out = _out_root()
    atomic_to_csv(t_rho, out / 'source_data' / 'fig1a_megascale_stab_destab.csv', index=False, float_format='%.5f')
    atomic_to_csv(t_ndcg, out / 'source_data' / 'fig1b_megascale_ndcg96.csv', index=False, float_format='%.5f')
    atomic_to_csv(t_dbl, out / 'source_data' / 'fig1c_megascale_doubles_add_vs_epi.csv', index=False, float_format='%.5f')

    # Render standalone 3-panel performance figure (matching Main Fig. 1b–d visual grammar)
    fig = plt.figure(figsize=(13.8, 14.8), facecolor='white')
    rx0, rx1 = 0.135, 0.985
    ax_a = fig.add_axes([rx0, 0.720, rx1 - rx0, 0.215])
    ax_b = fig.add_axes([rx0, 0.438, rx1 - rx0, 0.215])
    ax_c = fig.add_axes([rx0, 0.156, rx1 - rx0, 0.215])

    T_rho_sub = t_rho[t_rho['subset'] != 'overall']
    ov_rho = t_rho[t_rho['subset'] == 'overall']
    T_nd_sub = t_ndcg[t_ndcg['subset'] != 'overall']
    ov_nd = t_ndcg[t_ndcg['subset'] == 'overall']

    n_stab = int(T_rho_sub[T_rho_sub['subset'] == 'stabilizing']['n_variants'].max())
    n_dest = int(T_rho_sub[T_rho_sub['subset'] == 'destabilizing']['n_variants'].max())
    n_ov = int(ov_rho['n_variants'].max())
    n_sng = int(T_nd_sub[T_nd_sub['subset'] == 'singles']['n_variants'].max())
    n_db2 = int(T_nd_sub[T_nd_sub['subset'] == 'doubles']['n_variants'].max())

    def _fmt_tick_p(p_holm: float, p_raw: float) -> str:
        if B >= 500:
            return _p_to_stars(p_holm)
        if not np.isfinite(p_raw):
            return ''
        if p_raw <= 1.5 / (B + 1):
            return 'p<.01'
        if p_raw < 0.05:
            return f'p={p_raw:.2f}'
        return 'ns'

    def _star_ticks(p_holm_map: dict[str, float], p_raw_map: dict[str, float]) -> list[str]:
        return [
            '-' if m.name == 'ESM-MSR' else _fmt_tick_p(p_holm_map.get(m.name, np.nan), p_raw_map.get(m.name, np.nan))
            for m in MODELS
        ]

    xs_a, _ = style.bar_panel(
        ax_a, cols_all, T_rho_sub, ('stabilizing', 'destabilizing'),
        (f'stab., ΔΔG>0 (n={n_stab:,})', f'destab., ΔΔG<0 (n={n_dest:,})'),
        "Spearman's ρ\n(mean over test domains)", (-0.10, 1.26),
        overall_df=ov_rho, overall_label=f'overall (n={n_ov:,})',
        headers=True, annotate=False, zero_line=True, tick_fs=16.5, cats=CAT_TITLES_2LINE,
    )
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.set_xticks([x - 0.11 for x in xs_a])
    ax_a.set_xticklabels(_star_ticks(pholm_rho['overall'], praw_rho['overall']), rotation=0, ha='center', fontsize=15.0 if B < 500 else 16.5)
    leg_a = ax_a.get_legend()
    if leg_a is not None:
        ax_a.legend(handles=list(leg_a.legend_handles), labels=[t.get_text() for t in leg_a.get_texts()],
                    ncol=2, loc='upper left', fontsize=14.0, framealpha=0.92, borderpad=0.22, columnspacing=0.55, handlelength=1.15)
    ax_a.text(0.992, 0.96, rf'overall $p_{{\mathrm{{IUT}}}}{_fmt_piut(piut_rho["overall"], B)}$',
              transform=ax_a.transAxes, ha='right', va='top', fontsize=14.8, fontweight='semibold', color='#222222', zorder=10)

    xs_b, _ = style.bar_panel(
        ax_b, cols_all, T_nd_sub, ('singles', 'doubles'),
        (f'singles (n={n_sng:,})', f'doubles (n={n_db2:,})'),
        f'Rectified NDCG@{K_NDCG}\n(mean over test domains)', (0.0, 1.18),
        overall_df=ov_nd, overall_label=f'overall (n={n_ov:,})',
        headers=False, annotate=False, tick_fs=16.5,
    )
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_xticks([x - 0.11 for x in xs_b])
    ax_b.set_xticklabels(_star_ticks(pholm_ndcg['overall'], praw_ndcg['overall']), rotation=0, ha='center', fontsize=15.0 if B < 500 else 16.5)
    leg_b = ax_b.get_legend()
    if leg_b is not None:
        ax_b.legend(handles=list(leg_b.legend_handles), labels=[t.get_text() for t in leg_b.get_texts()],
                    ncol=2, loc='upper left', fontsize=14.4, framealpha=0.92, borderpad=0.24, columnspacing=0.65, handlelength=1.15)
    ax_b.text(0.992, 0.96, rf'overall $p_{{\mathrm{{IUT}}}}{_fmt_piut(piut_ndcg["overall"], B)}$',
              transform=ax_b.transAxes, ha='right', va='top', fontsize=14.8, fontweight='semibold', color='#222222', zorder=10)

    xs_c, _ = style.bar_panel(
        ax_c, cols_pair, t_dbl, ('additive', 'epistatic'),
        (f'additive (n={n_dbl:,})', f'epistatic (n={n_dbl:,})'),
        "Spearman's ρ,\ndouble mutants", (0.0, 1.28),
        headers=False, annotate=False, tick_fs=15.5,
    )
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    # Draw within-model paired brackets (epistatic > additive)
    top_y = 1.0
    for c_col, x_pos in zip(cols_pair, xs_c):
        r_a = t_dbl[(t_dbl['column'] == c_col['name']) & (t_dbl['subset'] == 'additive')].iloc[0]
        r_e = t_dbl[(t_dbl['column'] == c_col['name']) & (t_dbl['subset'] == 'epistatic')].iloc[0]
        y_hi = max(float(r_a['hi']), float(r_e['hi'])) + 0.035
        h_tk = 0.022
        ax_c.plot([x_pos - 0.17, x_pos - 0.17, x_pos + 0.17, x_pos + 0.17],
                  [y_hi, y_hi + h_tk, y_hi + h_tk, y_hi], color='#222222', lw=1.15, zorder=6)
        ax_c.text(x_pos, y_hi + h_tk + 0.012,
                  _fmt_tick_p(float(within_holm[c_col['name']]), float(within_raw_p[c_col['name']])),
                  ha='center', va='bottom', fontsize=13.2 if B < 500 else 14.5, color='#111111', zorder=7)
        top_y = max(top_y, y_hi + h_tk + 0.12)
    if top_y > 1.28:
        ax_c.set_ylim(0.0, top_y + 0.04)
    leg_c = ax_c.get_legend()
    if leg_c is not None:
        ax_c.legend(handles=list(leg_c.legend_handles), labels=[t.get_text() for t in leg_c.get_texts()],
                    ncol=2, loc='upper left', fontsize=14.4, framealpha=0.92, borderpad=0.24, columnspacing=0.65, handlelength=1.15)
    ax_c.text(0.992, 0.96, rf'epistatic $p_{{\mathrm{{IUT}}}}{_fmt_piut(piut_dbl, B)}$',
              transform=ax_c.transAxes, ha='right', va='top', fontsize=14.8, fontweight='semibold', color='#222222', zorder=10)

    for ax_s in (ax_a, ax_b, ax_c):
        ax_s.yaxis.label.set_fontsize(18.0)
        ax_s.tick_params(axis='y', labelsize=15.5)
    for txt in ax_a.texts:
        if 'IUT' not in txt.get_text():
            txt.set_fontsize(16.0)
    for lbl in ax_c.get_xticklabels():
        lbl.set_rotation(40)
        lbl.set_ha('right')
        lbl.set_rotation_mode('anchor')
        lbl.set_linespacing(0.88)

    fig.canvas.draw()
    for ax_x, lt, dy in ((ax_a, 'a', 0.045), (ax_b, 'b', 0.018), (ax_c, 'c', 0.018)):
        pos = ax_x.get_position()
        fig.text(0.016, pos.y1 + dy, lt, ha='left', va='top', fontsize=23.0, fontweight='bold')

    stem = out / 'figure1_esm_family'
    style.save(fig, stem)

    # Companion annotation
    ov_str = ', '.join(f"{r.column}={r.value:.3f}" for r in ov_rho.itertuples())
    dbl_str = ', '.join(
        f"{m.name}={float(t_dbl[(t_dbl.column==m.name)&(t_dbl.subset=='additive')].value.iloc[0]):.3f}->{float(t_dbl[(t_dbl.column==m.name)&(t_dbl.subset=='epistatic')].value.iloc[0]):.3f}"
        for m in MODELS
    )
    atomic_write_text(
        out / 'annotations' / 'figure1_esm_family.txt',
        f'ESM/ESMC-Family Version of Main Figure 1 (Performance Panels b–d Only; B = {B:,})\n'
        f'================================================================================\n\n'
        f'Models (9): ESM3-small-open, ESM3-medium, ESM3-large, ESMC-600M, ESMC-6B (zero-shot, independent masking), '
        f'ESM-MSR, ESM-MSR-small (MT LoRA r2/a4), ESMC-600M-MSR, ESMC-6B-MSR (3-seed means, retrained on Homology-Restricted MegaScale).\n\n'
        f'a (Main Fig. 1b). Per-domain mean Spearman\'s rho on Homology-Restricted MegaScale test (33 domains; stabilizing n={n_stab:,}, destabilizing n={n_dest:,}, overall n={n_ov:,}). Overall means: {ov_str}. Overall IUT (ESM-MSR > all 8 comparators): p_IUT = {piut_rho["overall"]:.4g}.\n'
        f'b (Main Fig. 1c). Per-domain mean Rectified NDCG@{K_NDCG} (singles n={n_sng:,}, doubles n={n_db2:,}, overall n={n_ov:,}). Overall IUT: p_IUT = {piut_ndcg["overall"]:.4g}.\n'
        f'c (Main Fig. 1d). Double-mutant per-domain mean Spearman\'s rho (n={n_dbl:,}; additive WT/singles sum vs epistatic Dual-view/independent-masked doubles). Additive -> Epistatic: {dbl_str}. Epistatic IUT: p_IUT = {piut_dbl:.4g}.\n'
        f'Error bars: 95% joint [domain x seed] bootstrap CIs (B = {B:,}). X-tick stars in a–b: one-sided Holm-adjusted paired bootstrap tests (ESM-MSR > comparator). Brackets in c: one-sided Holm-adjusted within-model paired tests (epistatic > additive).\n',
    )
    print(f'[Fig 1] Saved {stem}.png  (overall rho ESM-MSR={ov_rho[ov_rho.column=="ESM-MSR"].value.iloc[0]:.3f}, p_IUT={piut_rho["overall"]:.4g})')
    return stem.with_suffix('.png')


# ----------------------------------------------------------------------------------------------
# 4. FIGURE 2 (Performance data only: Main Fig. 2d, e, g, h — 4-level domain-grouped hierarchy)
# ----------------------------------------------------------------------------------------------
def build_figure2_esm_family(B: int = 100, workers: int = 6) -> Path:
    print(f'\n[Fig 2] Building ESM/ESMC-family Figure 2 (4-level domain-grouped epistasis hierarchy, B={B})...')
    fr = load_esm_family_frame('tsuboyama_capped_test')
    sp = fr.spine
    epi_sp = p06._prep_epi_spine(sp)

    tables_map: dict[tuple[str, int], object] = {}
    models_spec: list[tuple[str, str, str]] = []
    for m in MODELS:
        wt_arr = fr.preds[f'{m.key}:wt']
        cb_arr = fr.preds[f'{m.key}:comb']
        for s_idx in range(wt_arr.shape[0]):
            tables_map[(m.key, s_idx + 1)] = p06._make_epi_table_fast(epi_sp, wt_arr[s_idx], cb_arr[s_idx], heads=('epi', 'add'))
        models_spec.append((m.name, m.key, 'epi'))

    # −dG_add floor control
    dg_json = json.loads((REFERENCE / 'dG_wt.json').read_text())
    c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp['code'].astype(str)])
    wt_true = np.where((sp['n_mut'] == 1).to_numpy(), sp['y'].to_numpy(float), sp['ddG_additive_ML'].to_numpy(float))
    tables_map[('neg_dg_add', 1)] = p06._make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
    models_spec.append(('−dG_add', 'neg_dg_add', 'epi'))

    T_all, reps_all, metric_names_epi = p06._fast_boot_epistasis_models(tables_map, models_spec, B=B, seed=11, jobs=workers)

    out = _out_root()
    atomic_to_csv(T_all, out / 'source_data' / 'fig2_epistasis_hierarchy.csv', index=False, float_format='%.5f')

    levels = [
        ('naive_rho', 'Raw non-additivity', '#0f172a', '#f1f5f9'),
        ('beyond_rho', 'Floor-corrected epistasis', '#1d4ed8', '#eff6ff'),
        ('line_rho', 'Partner level', '#047857', '#ecfdf5'),
        ('cell_mag_pooled', 'Mutant interaction level (finest; noisy)', '#6d28d9', '#f5f3ff'),
    ]

    # Paired one-sided IUT p-values on ΔG_add > 0 for ESM-MSR > all 8 comparators
    model_to_mi = {disp: mi for mi, (disp, _k, _h) in enumerate(models_spec)}
    met_to_ji = {mn: ji for ji, mn in enumerate(metric_names_epi)}
    comps = [m.name for m in MODELS if m.name != 'ESM-MSR']
    piut_gt0: dict[str, float] = {}
    for met, _, _, _ in levels:
        sub_k = f'{met}_sub0'
        ji = met_to_ji[sub_k]
        r_ref = reps_all[:, model_to_mi['ESM-MSR'], ji]
        p_max = max(
            float((np.sum((r_ref - reps_all[:, model_to_mi[c], ji]) <= 0.0) + 1.0) / (len(r_ref) + 1.0))
            for c in comps
        )
        piut_gt0[met] = p_max

    model_entries = [(m.name, m.cat, m.color, m.name) for m in MODELS]
    cols = [dict(name=n, cat=c, color=col, label=lab) for n, c, col, lab in model_entries]
    ys, spans = style.layout_grouped_columns(cols, gap=1.18)

    metric_names = [m for m, _, _, _ in levels] + [f'{m}_sub0' for m, _, _, _ in levels]
    sub_T = T_all[T_all['metric'].isin(metric_names) & T_all['model'].isin(MODEL_NAMES)]
    lo_ = float(np.nanmin(sub_T[['lo', 'value']].to_numpy()))
    hi_ = float(np.nanmax(sub_T[['hi', 'value']].to_numpy()))
    xlim = (min(-0.22, lo_ - 0.04), max(0.82, hi_ + 0.05))
    dash_hw = 0.44
    horiz_cats = {'zeroshot': '0-shot', 'transfer': 'MSR'}

    fig, axes = plt.subplots(len(levels), 1, figsize=(9.6, 13.0), sharex=True, facecolor='white')
    fig.subplots_adjust(left=0.24, right=0.935, top=0.960, bottom=0.058, hspace=0.26)

    for idx, (ax, (metric, level_title, hdr_col, hdr_bg)) in enumerate(zip(axes, levels)):
        if metric == 'naive_rho':
            r_ctrl = T_all[(T_all['model'] == '−dG_add') & (T_all['metric'] == 'naive_rho')]
            if len(r_ctrl) and np.isfinite(r_ctrl.iloc[0]['value']):
                ax.axvline(float(r_ctrl.iloc[0]['value']), color='#c0392b', ls=':', lw=2.0, zorder=2.6)
        for c, y_pos in zip(cols, ys):
            r = T_all[(T_all['model'] == c['name']) & (T_all['metric'] == metric)].iloc[0]
            r_sub0 = T_all[(T_all['model'] == c['name']) & (T_all['metric'] == f'{metric}_sub0')]
            if len(r_sub0) and np.isfinite(r_sub0.iloc[0]['value']):
                val_sub0 = float(r_sub0.iloc[0]['value'])
                ax.plot([val_sub0, val_sub0], [y_pos - dash_hw, y_pos + dash_hw], color='#111111', lw=2.3, zorder=4.2, solid_capstyle='butt')
            ax.barh(y_pos, r.value, height=0.68, color=c['color'], alpha=0.88, edgecolor='black', lw=0.75, zorder=3)
            ax.errorbar(r.value, y_pos, xerr=[[max(r.value - r.lo, 0)], [max(r.hi - r.value, 0)]],
                        fmt='none', ecolor=style.RING, elinewidth=1.25, capsize=2.4, zorder=5)

        if metric == 'naive_rho':
            handles = [
                Line2D([0], [0], color='#111111', marker='|', markersize=10, markeredgewidth=2.3, ls='None', label=r'$\Delta G_{\mathrm{add}} > 0$'),
                Line2D([0], [0], color='#c0392b', ls=':', lw=2.0, label=r'$-\Delta G_{\mathrm{add}}$'),
            ]
            ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.01, 0.02), ncol=1, fontsize=11.5,
                      frameon=True, facecolor='white', framealpha=0.94, edgecolor='#cbd5e1', handlelength=1.2, borderpad=0.30)

        ax.set_yticks(ys)
        ax.set_yticklabels([c['label'] for c in cols], fontsize=12.4, ha='right', va='center')
        ax.set_ylim(ys[-1] + 0.68, ys[0] - 0.68)
        ax.set_xlim(*xlim)
        ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xticklabels(['−0.2', '0', '0.2', '0.4', '0.6', '0.8'])
        ax.tick_params(axis='x', labelsize=13.0, labelbottom=(idx == len(levels) - 1))
        if idx == len(levels) - 1:
            ax.set_xlabel("Mean per-domain Spearman's ρ", fontsize=15.0, labelpad=6)
        ax.axvline(0, color='black', lw=0.9, zorder=2.5)
        ax.grid(axis='x', color=style.GRID, lw=0.6, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        for i_s, (cat, (y0, y1)) in enumerate(spans.items()):
            if i_s % 2:
                ax.axhspan(y0 - 0.72, y1 + 0.72, color='#000000', alpha=0.045, lw=0, zorder=0)
            tr = ax.get_yaxis_transform()
            ax.plot([1.015, 1.015], [y0 - 0.34, y1 + 0.34], transform=tr, clip_on=False, color='#444444', lw=1.25)
            ax.text(1.032, (y0 + y1) / 2, horiz_cats[cat], transform=tr, ha='left', va='center',
                    rotation=-90, fontsize=12.2, fontweight='bold', color='#333333')

        ax.set_title(
            rf'{level_title}   ($\Delta G_{{\mathrm{{add}}}}>0$: $p_{{\mathrm{{IUT}}}}{_fmt_piut(piut_gt0[metric], B)}$)',
            loc='left', fontsize=13.0, fontweight='bold', color=hdr_col, pad=7,
            bbox=dict(fc=hdr_bg, ec='none', pad=2.5),
        )

    fig.canvas.draw()
    for ax_x, lt in zip(axes, ('a', 'b', 'c', 'd')):
        pos = ax_x.get_position()
        fig.text(0.016, pos.y1 + 0.020, lt, ha='left', va='top', fontsize=19.0, fontweight='bold')

    stem = out / 'figure2_esm_family'
    style.save(fig, stem)

    nd = int(T_all['n_domains'].iloc[0])
    nn = int(T_all['n_doubles'].iloc[0])
    lines_summary = []
    for met, ttl, _, _ in levels:
        sub = T_all[(T_all['metric'] == met) & (T_all['model'].isin(MODEL_NAMES))].set_index('model')
        vals = ', '.join(f'{nm}={float(sub.loc[nm, "value"]):.3f}' for nm in MODEL_NAMES)
        lines_summary.append(f'  - {ttl} ({met}; dG_add>0 p_IUT={piut_gt0[met]:.4g}): {vals}')
    atomic_write_text(
        out / 'annotations' / 'figure2_esm_family.txt',
        f'ESM/ESMC-Family Version of Main Figure 2 (Performance Panels d, e, g, h Only; B = {B:,})\n'
        f'=======================================================================================\n\n'
        f'Four-level domain-grouped epistasis residual hierarchy on Homology-Restricted MegaScale test doubles with both singles measured (n = {nn:,}, {nd} domains; unlinked latent scale; mean per-domain Spearman\'s rho across {nd} domains; B = {B:,} joint domain x seed bootstrap; vertical black ticks: unsaturated subset dG_add > 0; red dotted line in a: -dG_add floor ceiling).\n'
        f'Uses canonical per-domain epistasis definitions: floor-corrected residuals subtract adaptive <=15-bin per-domain smoothers on measured dG_add and predicted singles sum L_A + L_B (collapsing -dG_add identically to 0.000); level c evaluates site-pair-centered partner offsets per domain; level d double-centers unsmoothed predicted d\' directly against per-domain floor-corrected r_meas.\n\n'
        + '\n'.join(lines_summary) + '\n',
    )
    print(f'[Fig 2] Saved {stem}.png')
    return stem.with_suffix('.png')


# ----------------------------------------------------------------------------------------------
# 5. FIGURE 3 (Performance data only: Main Fig. 3a–d)
# ----------------------------------------------------------------------------------------------
def _boot_pooled_mut_seed(
    preds_by_model: dict[str, np.ndarray],
    y: np.ndarray,
    B: int,
    seed: int,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, np.ndarray]]:
    """Mutation-level + seed joint bootstrap for pooled Spearman's rho (matching Fig 3a)."""
    ok = np.isfinite(y)
    for arr in preds_by_model.values():
        ok &= np.isfinite(arr).all(axis=0)
    yv = y[ok]
    n = len(yv)
    eng = SpearmanEngine(yv, np.zeros(n, dtype=np.int64), 1)
    ranks = {nm: [eng.prepare(arr[s, ok]) for s in range(arr.shape[0])] for nm, arr in preds_by_model.items()}
    w1 = np.ones(n, dtype=float)
    pts = {nm: float(np.mean([eng.rho(r, w1)[0] for r in rlist])) for nm, rlist in ranks.items()}

    rng = np.random.default_rng(seed)
    reps = {nm: np.empty(B, dtype=float) for nm in preds_by_model}
    for b in range(B):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)
        ry = eng.ry.ranks(w)
        sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0)).astype(float) / 3.0
        for nm, rlist in ranks.items():
            ns = len(rlist)
            sw = sw3 if ns == 3 else np.ones(ns) / ns
            vals = [eng.rho(r, w, ry)[0] for r in rlist]
            reps[nm][b] = float(np.dot(sw, vals))
    stats = {nm: (pts[nm], *ci(reps[nm])) for nm in preds_by_model}
    return stats, reps


def _boot_pooled_cluster_seed(
    preds_by_model: dict[str, np.ndarray],
    y: np.ndarray,
    clusters: np.ndarray,
    B: int,
    seed: int,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, np.ndarray]]:
    """Cluster-level + seed joint bootstrap for pooled Spearman's rho (matching Fig 3d x-axis)."""
    ok = np.isfinite(y)
    for arr in preds_by_model.values():
        ok &= np.isfinite(arr).all(axis=0)
    yv = y[ok]
    cl_u, cl_inv = np.unique(clusters[ok].astype(str), return_inverse=True)
    n = len(yv)
    nc = len(cl_u)
    eng = SpearmanEngine(yv, np.zeros(n, dtype=np.int64), 1)
    ranks = {nm: [eng.prepare(arr[s, ok]) for s in range(arr.shape[0])] for nm, arr in preds_by_model.items()}
    w1 = np.ones(n, dtype=float)
    pts = {nm: float(np.mean([eng.rho(r, w1)[0] for r in rlist])) for nm, rlist in ranks.items()}

    rng = np.random.default_rng(seed)
    reps = {nm: np.empty(B, dtype=float) for nm in preds_by_model}
    for b in range(B):
        cw = rng.multinomial(nc, np.full(nc, 1.0 / nc)).astype(float)
        w = cw[cl_inv]
        ry = eng.ry.ranks(w)
        sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0)).astype(float) / 3.0
        for nm, rlist in ranks.items():
            ns = len(rlist)
            sw = sw3 if ns == 3 else np.ones(ns) / ns
            vals = [eng.rho(r, w, ry)[0] for r in rlist]
            reps[nm][b] = float(np.dot(sw, vals))
    stats = {nm: (pts[nm], *ci(reps[nm])) for nm in preds_by_model}
    return stats, reps


def _per_wt_rho_matrix(
    sp: pd.DataFrame,
    preds_by_model: dict[str, np.ndarray | None],
    min_n: int = 10,
) -> tuple[dict[str, np.ndarray], int]:
    """Compute per-WT Spearman's rho matrix ``(n_wts, S)`` on held-out WTs with >= ``min_n`` in-range variants."""
    use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
    y = sp['y'].to_numpy(float)
    wt_codes = sp['code_wt'].astype(str).to_numpy()
    idx_use = np.flatnonzero(use)
    df_idx = pd.DataFrame({'wt': wt_codes[idx_use], 'pos': idx_use})
    groups_map = {wt: grp['pos'].to_numpy(int) for wt, grp in df_idx.groupby('wt', sort=True) if len(grp) >= min_n}
    wts = sorted(groups_map.keys())
    out: dict[str, np.ndarray] = {}
    for nm, arr in preds_by_model.items():
        if arr is None:
            continue
        ns = arr.shape[0]
        M_mat = np.full((len(wts), ns), np.nan, dtype=float)
        for wi, wt in enumerate(wts):
            pos = groups_map[wt]
            yv = y[pos]
            for s in range(ns):
                pv = arr[s, pos]
                ok = np.isfinite(pv)
                if ok.sum() >= min_n and np.std(pv[ok]) > 0 and np.std(yv[ok]) > 0:
                    M_mat[wi, s] = float(spearmanr(pv[ok], yv[ok]).statistic)
        out[nm] = M_mat
    return out, len(wts)


def _dot_panel_custom(
    ax: plt.Axes,
    groups: list[str],
    models: list[ModelSpec],
    table: dict[tuple[str, str], float],
    cis: dict[tuple[str, str], tuple[float, float]],
    hollow: set[tuple[str, str]],
    *,
    ylabel: str,
    xlabels: list[str],
    ylim: tuple[float, float],
    spread: float = 0.78,
    size: float = 6.2,
    tick_fs: float = 13.5,
) -> None:
    """Clean dot-and-whisker grouped benchmark panel matching Main Fig. 3a/3b."""
    n_g = len(groups)
    offs = np.linspace(-spread / 2, spread / 2, len(models))
    for i in range(n_g):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color='#000000', alpha=0.045, lw=0, zorder=0)
    for i, g in enumerate(groups):
        for j, m in enumerate(models):
            val = table.get((g, m.name), np.nan)
            if not np.isfinite(val):
                continue
            lo, hi = cis.get((g, m.name), (val, val))
            x = i + offs[j]
            is_h = (g, m.name) in hollow
            ms = (size * 1.12 if m.name == 'ESM-MSR' else size) * (style.HOLLOW_SIZE if is_h else 1.0)
            ax.errorbar(
                x, val, yerr=[[max(val - lo, 0.0)], [max(hi - val, 0.0)]],
                fmt='none', ecolor=m.color, elinewidth=1.25, capsize=2.0, alpha=0.72, zorder=3,
            )
            ax.plot(
                x, val, marker=m.marker, ms=ms,
                mfc='white' if is_h else m.color, mec=m.color,
                mew=style.HOLLOW_MEW if is_h else 0.9, ls='none',
                zorder=5 if m.name == 'ESM-MSR' else 4,
            )
    ax.set_xlim(-0.52, n_g - 0.48)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(n_g))
    ax.set_xticklabels(xlabels, fontsize=tick_fs)
    ax.set_ylabel(ylabel, fontsize=15.0)
    ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _pareto_mask(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    n = len(xs)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and xs[j] >= xs[i] and ys[j] >= ys[i] and (xs[j] > xs[i] or ys[j] > ys[i]):
                keep[i] = False
                break
    return keep


def _staircase(xs: np.ndarray, ys: np.ndarray) -> tuple[list[float], list[float]]:
    order = np.argsort(xs)
    px, py = xs[order], ys[order]
    sx, sy = [float(px[0])], [float(py[0])]
    for i in range(1, len(px)):
        sx.extend([float(px[i]), float(px[i])])
        sy.extend([float(py[i - 1]), float(py[i])])
    return sx, sy


def build_figure3_esm_family(B: int = 100, reuse_csv: bool = False) -> Path:
    print(f'\n[Fig 3] Building ESM/ESMC-family Figure 3 (B={B}, reuse_csv={reuse_csv})...')
    out = _out_root()
    sd_dir = out / 'source_data'
    f3a_p = sd_dir / 'fig3a_external_thermostability.csv'
    f3b_p = sd_dir / 'fig3b_heldout_benchmarks.csv'
    f3c_p = sd_dir / 'fig3c_pgym_categories.csv'
    f3d_p = sd_dir / 'fig3d_pareto_thermo_vs_nonstab.csv'
    meta_p = sd_dir / 'fig3_meta.json'

    if reuse_csv and all(p.exists() for p in (f3a_p, f3b_p, f3c_p, f3d_p)):
        df3a = pd.read_csv(f3a_p)
        df3b = pd.read_csv(f3b_p)
        df3c = pd.read_csv(f3c_p)
        d_df = pd.read_csv(f3d_p)
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}

        th_table = {(r.dataset, r.model): float(r.rho) for r in df3a.itertuples()}
        th_cis = {(r.dataset, r.model): (float(r.lo), float(r.hi)) for r in df3a.itertuples()}
        th_hollow = {(r.dataset, r.model) for r in df3a.itertuples() if r.readout == 'wt'}
        th_piut = meta.get('th_piut', {})

        b_groups = ['MegaScale', 'MGnify', 'Rocklin', 'ProteinGym', 'Domainome']
        b_table = {(r.benchmark, r.model): float(r.rho) for r in df3b.itertuples()}
        b_cis = {(r.benchmark, r.model): (float(r.lo), float(r.hi)) for r in df3b.itertuples()}
        b_hollow = {('Domainome', m.name) for m in MODELS} | {('ProteinGym', m.name) for m in MODELS if not m.has_pgym_multi}
        b_piut = meta.get('b_piut', {'MGnify': 0.0099})
        libs_ms = list(range(int(df3b[df3b['benchmark'] == 'MegaScale']['n_units'].iloc[0])))
        n_wts_map = {
            'MGnify': int(df3b[df3b['benchmark'] == 'MGnify']['n_units'].iloc[0]),
            'Rocklin': int(df3b[df3b['benchmark'] == 'Rocklin']['n_units'].iloc[0]),
        }
        assays176 = list(range(int(df3b[(df3b['benchmark'] == 'ProteinGym') & (df3b['model'] == 'ESM-MSR')]['n_units'].iloc[0])))
        libs_dom = list(range(int(df3b[df3b['benchmark'] == 'Domainome']['n_units'].iloc[0])))
        esmc6b_mgnify_missing = not ((df3b['benchmark'] == 'MGnify') & (df3b['model'] == 'ESMC-6B')).any()

        c_table = {(r.category, r.model): float(r.rho) for r in df3c.itertuples()}
        c_cis = {(r.category, r.model): (float(r.lo), float(r.hi)) for r in df3c.itertuples()}
        c_hollow = {(c_nm, m.name) for c_nm in PGYM_CATS for m in MODELS if not m.has_pgym_multi}
        c_counts = {c_nm: int(df3c[df3c['category'] == c_nm]['n_assays'].iloc[0]) for c_nm in PGYM_CATS}

        n_var12 = int(meta.get('n_var12', 10123))
        n_cl12 = int(meta.get('n_cl12', 403))
        piut_d_th = float(meta.get('piut_d_th', 0.9109))
        piut_d_ns = float(meta.get('piut_d_ns', 0.9901))
    else:
        # --- Panel a: 8 External thermostability sets ---
        th_table: dict[tuple[str, str], float] = {}
        th_cis: dict[tuple[str, str], tuple[float, float]] = {}
        th_hollow: set[tuple[str, str]] = set()
        th_piut: dict[str, float] = {}
        th_rows = []
        for ds_i, ds in enumerate(FIG3A_SETS):
            fr = load_esm_family_frame(ds)
            sp = fr.spine
            use = sp['use'].to_numpy(bool)
            y = sp['y'].to_numpy(float)[use]
            is_multi = ds in MULTI_THERMO_SETS
            preds_m = {m.name: fr.preds[f'{m.key}:{"comb" if is_multi else "wt"}'][:, use] for m in MODELS}
            st, reps = _boot_pooled_mut_seed(preds_m, y, B=B, seed=200 + ds_i)
            r_ref = reps['ESM-MSR']
            th_piut[ds] = float(max(
                (np.sum((r_ref - reps[m.name]) <= 0.0) + 1.0) / (len(r_ref) + 1.0)
                for m in MODELS if m.name != 'ESM-MSR'
            ))
            for m in MODELS:
                v, lo, hi = st[m.name]
                th_table[(ds, m.name)] = v
                th_cis[(ds, m.name)] = (lo, hi)
                if not is_multi:
                    th_hollow.add((ds, m.name))
                th_rows.append(dict(dataset=ds, model=m.name, readout='comb' if is_multi else 'wt', rho=v, lo=lo, hi=hi, n=int(use.sum()), B=B))
        atomic_to_csv(pd.DataFrame(th_rows), f3a_p, index=False, float_format='%.5f')

        # --- Panel b: 5 Broad Held-Out Benchmarks ---
        b_groups = ['MegaScale', 'MGnify', 'Rocklin', 'ProteinGym', 'Domainome']
        b_table: dict[tuple[str, str], float] = {}
        b_cis: dict[tuple[str, str], tuple[float, float]] = {}
        b_hollow: set[tuple[str, str]] = set()
        b_piut: dict[str, float] = {}
        b_rows = []

        # b1. MegaScale test (33 domains)
        fr_ms = load_esm_family_frame('tsuboyama_capped_test')
        use_ms = fr_ms.spine['use'].to_numpy(bool)
        v_ms = {m.name: per_library(fr_ms, f'{m.key}:dep', use_ms, rho_fn, min_n=3) for m in MODELS}
        libs_ms = sorted(set.intersection(*(set(v.index) for v in v_ms.values())))
        dc_ms, sw_ms = make_domain_seed_draws(len(libs_ms), B=B, seed=310)
        reps_ms = {}
        for m in MODELS:
            M_arr = v_ms[m.name].loc[libs_ms].to_numpy(float)
            pt, (lo, hi), rep = _boot_ds(M_arr, dc_ms, sw_ms)
            b_table[('MegaScale', m.name)] = pt
            b_cis[('MegaScale', m.name)] = (lo, hi)
            reps_ms[m.name] = rep
            b_rows.append(dict(benchmark='MegaScale', model=m.name, rho=pt, lo=lo, hi=hi, n_units=len(libs_ms), B=B))
        b_piut['MegaScale'] = float(max((np.sum((reps_ms['ESM-MSR'] - reps_ms[m.name]) <= 0.0) + 1.0) / (B + 1.0) for m in MODELS if m.name != 'ESM-MSR'))

        # b2 & b3. MGnify & Rocklin
        n_wts_map = {}
        esmc6b_mgnify_missing = False
        for b_key, src_nm, sd_b in (('MGnify', 'mgnify', 311), ('Rocklin', 'rocklin_denovo', 312)):
            sp_m, preds_m = load_mgnify_rocklin_all9(src_nm)
            if b_key == 'MGnify' and preds_m.get('ESMC-6B') is None:
                esmc6b_mgnify_missing = True
            mat_map, n_wts = _per_wt_rho_matrix(sp_m, preds_m, min_n=10)
            n_wts_map[b_key] = n_wts
            dc_m, sw_m = make_domain_seed_draws(n_wts, B=B, seed=sd_b)
            reps_m = {}
            for m in MODELS:
                if m.name not in mat_map:
                    continue
                M_arr = mat_map[m.name]
                pt, (lo, hi), rep = _boot_ds(M_arr, dc_m, sw_m)
                b_table[(b_key, m.name)] = pt
                b_cis[(b_key, m.name)] = (lo, hi)
                reps_m[m.name] = rep
                b_rows.append(dict(benchmark=b_key, model=m.name, rho=pt, lo=lo, hi=hi, n_units=n_wts, B=B))
            b_piut[b_key] = float(max(
                (np.sum((reps_m['ESM-MSR'] - reps_m[nm]) <= 0.0) + 1.0) / (B + 1.0)
                for nm in reps_m if nm != 'ESM-MSR'
            ))

        # b4. ProteinGym (176 held-out assays) + Panel c (5 ProteinGym categories)
        ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
        assays176 = list(ref176.index)
        pg_dep, pg_wt, pg_info = load_pgym_per_assay_all9(assays176)
        dc_pg, sw_pg = make_domain_seed_draws(len(assays176), B=B, seed=313)
        reps_pg = {}
        for m in MODELS:
            M_arr = pg_dep[m.name].T  # (n_assays, S)
            pt, (lo, hi), rep = _boot_ds(M_arr, dc_pg, sw_pg)
            b_table[('ProteinGym', m.name)] = pt
            b_cis[('ProteinGym', m.name)] = (lo, hi)
            if not m.has_pgym_multi:
                b_hollow.add(('ProteinGym', m.name))
            reps_pg[m.name] = rep
            b_rows.append(dict(benchmark='ProteinGym', model=m.name, rho=pt, lo=lo, hi=hi, n_units=int(pg_info[m.name].get('n_scored', len(assays176))), B=B))
        b_piut['ProteinGym'] = float(max((np.sum((reps_pg['ESM-MSR'] - reps_pg[m.name]) <= 0.0) + 1.0) / (B + 1.0) for m in MODELS if m.name != 'ESM-MSR'))

        # b5. Domainome (436 held-out domains)
        fr_dom = load_esm_family_frame('domainome')
        use_dom = fr_dom.spine['use'].to_numpy(bool)
        v_dom = {m.name: per_library(fr_dom, f'{m.key}:wt', use_dom, rho_fn, min_n=3) for m in MODELS}
        libs_dom = sorted(set.intersection(*(set(v.index) for v in v_dom.values())))
        dc_dom, sw_dom = make_domain_seed_draws(len(libs_dom), B=B, seed=314)
        reps_dom = {}
        for m in MODELS:
            M_arr = v_dom[m.name].loc[libs_dom].to_numpy(float)
            pt, (lo, hi), rep = _boot_ds(M_arr, dc_dom, sw_dom)
            b_table[('Domainome', m.name)] = pt
            b_cis[('Domainome', m.name)] = (lo, hi)
            b_hollow.add(('Domainome', m.name))
            reps_dom[m.name] = rep
            b_rows.append(dict(benchmark='Domainome', model=m.name, rho=pt, lo=lo, hi=hi, n_units=len(libs_dom), B=B))
        b_piut['Domainome'] = float(max((np.sum((reps_dom['ESM-MSR'] - reps_dom[m.name]) <= 0.0) + 1.0) / (B + 1.0) for m in MODELS if m.name != 'ESM-MSR'))
        atomic_to_csv(pd.DataFrame(b_rows), f3b_p, index=False, float_format='%.5f')

        # --- Panel c: ProteinGym 5-category breakdown across all 9 models ---
        c_table: dict[tuple[str, str], float] = {}
        c_cis: dict[tuple[str, str], tuple[float, float]] = {}
        c_hollow: set[tuple[str, str]] = set()
        c_counts: dict[str, int] = {}
        c_rows = []
        cats_arr = ref176['category'].astype(str).to_numpy()
        for ci_i, cat_nm in enumerate(PGYM_CATS):
            idx_c = np.flatnonzero(cats_arr == cat_nm)
            c_counts[cat_nm] = len(idx_c)
            dc_c, sw_c = make_domain_seed_draws(len(idx_c), B=B, seed=330 + ci_i)
            for m in MODELS:
                M_arr = pg_dep[m.name][:, idx_c].T  # (n_cat_assays, S)
                pt, (lo, hi), _ = _boot_ds(M_arr, dc_c, sw_c)
                c_table[(cat_nm, m.name)] = pt
                c_cis[(cat_nm, m.name)] = (lo, hi)
                if not m.has_pgym_multi:
                    c_hollow.add((cat_nm, m.name))
                c_rows.append(dict(category=cat_nm, model=m.name, rho=pt, lo=lo, hi=hi, n_assays=len(idx_c), B=B))
        atomic_to_csv(pd.DataFrame(c_rows), f3c_p, index=False, float_format='%.5f')

        # --- Panel d: External Thermostability (12 sets pooled) vs Non-stability ProteinGym (4-cat macro) ---
        th12_dep_rows: dict[str, list[pd.DataFrame]] = {m.name: [] for m in MODELS}
        th12_add_rows: dict[str, list[pd.DataFrame]] = {m.name: [] for m in MODELS}
        for ds in EXT12_SETS:
            fr = load_esm_family_frame(ds)
            sp = fr.spine
            use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
            cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
            cl = sp['cluster'].astype(str).to_numpy()[use]
            y = sp['y'].to_numpy(float)[use]
            is_multi = ds in MULTI_THERMO_SETS
            for m in MODELS:
                wt = fr.preds[f'{m.key}:wt'][:, use]
                cb = fr.preds[f'{m.key}:comb'][:, use] if is_multi else wt
                df_a = pd.DataFrame({'id': cid, 'cluster': cl, 'y': y, **{f's{s}': wt[s] for s in range(wt.shape[0])}})
                df_d = pd.DataFrame({'id': cid, 'cluster': cl, 'y': y, **{f's{s}': cb[s] for s in range(cb.shape[0])}})
                th12_add_rows[m.name].append(df_a)
                th12_dep_rows[m.name].append(df_d)

        def _agg12(dfs: list[pd.DataFrame], ns: int) -> pd.DataFrame:
            agg = {'cluster': ('cluster', 'first'), 'y': ('y', 'mean'), **{f's{s}': (f's{s}', 'mean') for s in range(ns)}}
            return pd.concat(dfs, ignore_index=True).groupby('id', sort=False).agg(**agg)

        base_agg = _agg12(th12_dep_rows['ESM-MSR'], 3)
        ids12 = base_agg.index
        y12 = base_agg['y'].to_numpy(float)
        cl12 = base_agg['cluster'].to_numpy(str)
        n_var12 = len(ids12)
        n_cl12 = len(np.unique(cl12))

        preds12_dep: dict[str, np.ndarray] = {}
        preds12_add: dict[str, np.ndarray] = {}
        for m in MODELS:
            ns = 3 if m.kind == 'ft' else 1
            ad = _agg12(th12_dep_rows[m.name], ns).reindex(ids12)
            aa = _agg12(th12_add_rows[m.name], ns).reindex(ids12)
            preds12_dep[m.name] = np.vstack([ad[f's{s}'].to_numpy(float) for s in range(ns)])
            preds12_add[m.name] = np.vstack([aa[f's{s}'].to_numpy(float) for s in range(ns)])

        th12_st_dep, th12_reps_dep = _boot_pooled_cluster_seed(preds12_dep, y12, cl12, B=B, seed=401)
        th12_st_add, _ = _boot_pooled_cluster_seed(preds12_add, y12, cl12, B=B, seed=401)

        ns_mask = np.isin(cats_arr, NONSTAB_CATS)
        ns_idx = np.flatnonzero(ns_mask)
        ns_unips = ref176['uniprot'].astype(str).to_numpy()[ns_idx]
        ns_cats = cats_arr[ns_idx]

        cat_units: dict[str, list[np.ndarray]] = {}
        for c_nm in NONSTAB_CATS:
            cm = np.flatnonzero(ns_cats == c_nm)
            u_df = pd.DataFrame({'u': ns_unips[cm], 'pos': ns_idx[cm]})
            cat_units[c_nm] = [sub['pos'].to_numpy(int) for _, sub in u_df.groupby('u', sort=True)]

        rng_ns = np.random.default_rng(402)
        cat_draws = {c_nm: rng_ns.multinomial(len(u_list), np.full(len(u_list), 1.0 / len(u_list)), size=B).astype(float)
                     for c_nm, u_list in cat_units.items()}
        sw3_ns = rng_ns.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

        def _eval_nonstab_macro(arr_by_m: dict[str, np.ndarray]) -> tuple[dict[str, tuple[float, float, float]], dict[str, np.ndarray]]:
            st_out, rep_out = {}, {}
            for m in MODELS:
                arr = arr_by_m[m.name]
                ns = arr.shape[0]
                sw = sw3_ns if ns == 3 else np.ones((B, 1))
                cat_pts, cat_reps = [], []
                for c_nm in NONSTAB_CATS:
                    u_list = cat_units[c_nm]
                    U = np.array([np.nanmean(arr[:, pos], axis=1) for pos in u_list], dtype=float)
                    valid_u = np.isfinite(U).all(axis=1)
                    cat_pts.append(float(np.mean(U[valid_u])))
                    dc = cat_draws[c_nm]
                    w_eff = dc[:, valid_u]
                    denom = np.maximum(w_eff.sum(axis=1, keepdims=True), 1.0)
                    seed_means = (w_eff @ U[valid_u]) / denom
                    cat_reps.append(np.sum(seed_means * sw, axis=1))
                pt = float(np.mean(cat_pts))
                rep = np.mean(np.vstack(cat_reps), axis=0)
                st_out[m.name] = (pt, *ci(rep))
                rep_out[m.name] = rep
            return st_out, rep_out

        ns_st_dep, ns_reps_dep = _eval_nonstab_macro(pg_dep)
        ns_st_add, _ = _eval_nonstab_macro(pg_wt)

        msr_comps = [m.name for m in MODELS if m.cat == 'transfer' and m.name != 'ESM-MSR']
        piut_d_th = float(max((np.sum((th12_reps_dep['ESM-MSR'] - th12_reps_dep[c]) <= 0.0) + 1.0) / (B + 1.0) for c in msr_comps))
        piut_d_ns = float(max((np.sum((ns_reps_dep['ESM-MSR'] - ns_reps_dep[c]) <= 0.0) + 1.0) / (B + 1.0) for c in msr_comps))

        d_rows = []
        for m in MODELS:
            tx, tlo, thi = th12_st_dep[m.name]
            ty, ylo, yhi = ns_st_dep[m.name]
            txa, _, _ = th12_st_add[m.name]
            tya, _, _ = ns_st_add[m.name]
            d_rows.append(dict(
                model=m.name, cat=m.cat, thermo=tx, thermo_lo=tlo, thermo_hi=thi,
                nonstab=ty, nonstab_lo=ylo, nonstab_hi=yhi,
                thermo_add=txa, nonstab_add=tya, B=B,
            ))
        d_df = pd.DataFrame(d_rows)
        atomic_to_csv(d_df, f3d_p, index=False, float_format='%.5f')
        atomic_write_text(meta_p, json.dumps(dict(
            B=B, th_piut=th_piut, b_piut=b_piut, n_var12=n_var12, n_cl12=n_cl12,
            piut_d_th=piut_d_th, piut_d_ns=piut_d_ns,
        ), indent=2))

    # --- Assemble 4-panel Figure 3 (same 3-row portrait architecture as Main Fig. 3) ---
    fig3 = plt.figure(figsize=(16.8, 19.6), facecolor='white')
    axa = fig3.add_axes([0.068, 0.768, 0.916, 0.212])
    axb = fig3.add_axes([0.068, 0.474, 0.445, 0.222])
    axc = fig3.add_axes([0.576, 0.474, 0.408, 0.222])
    axd = fig3.add_axes([0.078, 0.050, 0.906, 0.352])

    # Panel a
    ymin_a = min(0.0, float(np.floor((min(v[0] for v in th_cis.values()) - 0.03) * 20) / 20))
    _dot_panel_custom(
        axa, FIG3A_SETS, list(MODELS), th_table, th_cis, th_hollow,
        ylabel=r"Spearman's $\rho$ (pooled)",
        xlabels=[FIG3A_LABELS[d] for d in FIG3A_SETS],
        ylim=(ymin_a, 1.18), spread=0.76, size=6.6, tick_fs=14.0,
    )
    axa.set_yticks([t for t in np.arange(0.0, 1.01, 0.2)])
    hs_models = [
        Line2D([0], [0], color=m.color, marker=m.marker, ms=7.2, mfc=m.color, mec=m.color, ls='none', label=m.name)
        for m in MODELS
    ]
    hs_ver = [
        Line2D([0], [0], marker='s', ms=6.8, mfc='#555555', mec='#555555', ls='none', label='filled: multi-mutant / dual-view'),
        Line2D([0], [0], marker='s', ms=6.8 * style.HOLLOW_SIZE, mfc='white', mec='#555555', mew=style.HOLLOW_MEW, ls='none', label='hollow: singles / additive WT-view'),
    ]
    axa.legend(
        handles=hs_models + hs_ver, loc='upper center', bbox_to_anchor=(0.5, 0.992),
        ncol=6, fontsize=11.8, frameon=True, facecolor='white', edgecolor='#cccccc',
        columnspacing=0.80, handletextpad=0.25, borderpad=0.30, labelspacing=0.26,
    )
    for i_ds, ds in enumerate(FIG3A_SETS):
        pv = th_piut.get(ds, np.nan)
        if np.isfinite(pv) and pv < 0.05:
            y_p = 0.88 if ds == 'ptmul' else (ymin_a + 0.028)
            va_p = 'top' if ds == 'ptmul' else 'bottom'
            axa.text(i_ds, y_p, rf'$p_{{\mathrm{{IUT}}}}{_fmt_piut(pv, B)}$',
                     ha='center', va=va_p, fontsize=11.6, fontweight='semibold', color='#111111',
                     bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#cccccc', alpha=0.90), zorder=9)

    # Panel b
    b_xlabels = [
        f'MegaScale test\n({len(libs_ms)} held-out\ndomains)',
        f'MGnify avg.\n({n_wts_map["MGnify"]:,} held-out\nWTs)',
        f'Rocklin avg.\n({n_wts_map["Rocklin"]:,} held-out\nWTs)',
        f'ProteinGym avg.\n({len(assays176)} held-out\nassays)',
        f'Domainome avg.\n({len(libs_dom)} held-out\ndomains)',
    ]
    _dot_panel_custom(
        axb, b_groups, list(MODELS), b_table, b_cis, b_hollow,
        ylabel="Spearman's ρ\n(mean over WTs / assays / domains)",
        xlabels=b_xlabels, ylim=(0.04, 1.02), spread=0.80, size=6.2, tick_fs=12.0,
    )
    axb.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    for i_g, gk in enumerate(b_groups):
        pv = b_piut.get(gk, np.nan)
        if np.isfinite(pv) and pv < 0.05:
            y_pb = 0.48 if gk == 'Rocklin' else 0.065
            axb.text(i_g, y_pb, rf'$p_{{\mathrm{{IUT}}}}{_fmt_piut(pv, B)}$',
                     ha='center', va='bottom', fontsize=11.4, fontweight='semibold', color='#111111',
                     bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#cccccc', alpha=0.90), zorder=9)

    # Panel c: ProteinGym 5-category breakdown across all 9 models
    c_xlabels = [f'{PGYM_CAT_LABELS[c]}\n({c_counts[c]})' for c in PGYM_CATS]
    c_ymin = min(0.22, float(np.floor((min(v[0] for v in c_cis.values()) - 0.03) * 20) / 20))
    c_ymax = max(0.88, float(np.ceil((max(v[1] for v in c_cis.values()) + 0.03) * 20) / 20))
    _dot_panel_custom(
        axc, PGYM_CATS, list(MODELS), c_table, c_cis, c_hollow,
        ylabel="ProteinGym Spearman's ρ\n(mean over held-out assays)",
        xlabels=c_xlabels, ylim=(c_ymin, c_ymax), spread=0.80, size=6.2, tick_fs=12.2,
    )
    axc.set_yticks([t for t in np.arange(0.3, 0.91, 0.1)])

    # Panel d: External thermostability vs Non-stability ProteinGym Pareto
    axd.grid(color=style.GRID, lw=0.6, zorder=0)
    xs_pf = d_df['thermo'].to_numpy(float)
    ys_pf = d_df['nonstab'].to_numpy(float)
    pf_mask = _pareto_mask(xs_pf, ys_pf)
    sx_s, sy_s = _staircase(xs_pf[pf_mask], ys_pf[pf_mask])
    axd.plot([x + 0.0020 for x in sx_s], [y + 0.0015 for y in sy_s],
             color='#c0392b', lw=1.6, ls='--', dashes=(5, 3), alpha=0.88, zorder=7.5)

    for r in d_df.itertuples(index=False):
        m = MODEL_BY_NAME[r.model]
        ms_fill = 9.8 if m.name == 'ESM-MSR' else 8.4
        # 95% CIs on deployed marker
        axd.errorbar(
            r.thermo, r.nonstab,
            xerr=[[max(r.thermo - r.thermo_lo, 0.0)], [max(r.thermo_hi - r.thermo, 0.0)]],
            yerr=[[max(r.nonstab - r.nonstab_lo, 0.0)], [max(r.nonstab_hi - r.nonstab, 0.0)]],
            fmt='none', ecolor=m.color, elinewidth=1.25, alpha=0.45, zorder=3,
        )
        # Connector + hollow additive marker if visibly distinct
        if np.hypot(r.thermo - r.thermo_add, r.nonstab - r.nonstab_add) > 0.003:
            axd.plot([r.thermo_add, r.thermo], [r.nonstab_add, r.nonstab],
                     color=m.color, lw=1.0, ls='-', alpha=0.55, zorder=4)
            axd.plot(r.thermo_add, r.nonstab_add, marker=m.marker, ms=ms_fill * 0.85,
                     mfc='white', mec=m.color, mew=1.5, ls='none', zorder=5.5)
        axd.plot(r.thermo, r.nonstab, marker=m.marker, ms=ms_fill,
                 mfc=m.color, mec='white' if m.name == 'ESM-MSR' else m.color,
                 mew=0.9 if m.name == 'ESM-MSR' else 0.8, ls='none', zorder=7 if m.name == 'ESM-MSR' else 6)

    # Smart non-overlapping data-coordinate label placement
    xmin_d = min(float(d_df['thermo_lo'].min()), float(d_df['thermo_add'].min())) - 0.025
    xmax_d = max(float(d_df['thermo_hi'].max()), float(d_df['thermo'].max())) + 0.030
    ymin_d = min(float(d_df['nonstab_lo'].min()), float(d_df['nonstab_add'].min())) - 0.018
    ymax_d = max(float(d_df['nonstab_hi'].max()), float(d_df['nonstab'].max())) + 0.025
    axd.set_xlim(xmin_d, xmax_d)
    axd.set_ylim(ymin_d, ymax_d)
    xsp = xmax_d - xmin_d
    ysp = ymax_d - ymin_d

    # Per-model clean offsets (dx_frac, dy_frac, ha, va)
    offsets_d = {
        'ESM3-large':      (-0.015,  0.075, 'center', 'bottom'),
        'ESM3-medium':     ( 0.035,  0.055, 'left',   'bottom'),
        'ESM3-small-open': (-0.030, -0.080, 'right',  'top'),
        'ESMC-6B':         (-0.035,  0.045, 'right',  'bottom'),
        'ESMC-600M':       ( 0.025, -0.065, 'left',   'top'),
        'ESMC-600M-MSR':   (-0.030, -0.075, 'right',  'top'),
        'ESMC-6B-MSR':     ( 0.032, -0.055, 'left',   'top'),
        'ESM-MSR-small':   (-0.045,  0.065, 'right',  'bottom'),
        'ESM-MSR':         ( 0.030,  0.065, 'left',   'bottom'),
    }
    for r in d_df.itertuples(index=False):
        m = MODEL_BY_NAME[r.model]
        dx_f, dy_f, ha, va = offsets_d[m.name]
        lbl = f'{m.name}\n(136/139)' if m.name in ('ESM3-medium', 'ESM3-large') else m.name
        axd.annotate(
            lbl, (r.thermo, r.nonstab),
            xytext=(r.thermo + dx_f * xsp, r.nonstab + dy_f * ysp),
            textcoords='data', ha=ha, va=va,
            fontsize=12.4, fontweight='bold' if m.cat == 'transfer' else 'semibold',
            color=m.color,
            arrowprops=dict(arrowstyle='-', color=m.color, lw=0.95, alpha=0.65, shrinkA=2.0, shrinkB=6.5),
            bbox=dict(fc='white', ec='none', alpha=0.78, pad=0.45),
            zorder=9,
        )

    axd.set_xlabel(f"External thermostability: pooled Spearman's ρ ({len(EXT12_SETS)} experimental ΔΔG sets, n = {n_var12:,})", fontsize=15.4)
    axd.set_ylabel("Non-stability ProteinGym: macro Spearman's ρ\n(Expr. [18], Act. [38], Bind. [13], Org. fit. [70])", fontsize=14.8)
    axd.tick_params(axis='both', labelsize=13.8)
    axd.spines['top'].set_visible(False)
    axd.spines['right'].set_visible(False)

    axd.text(
        0.990, 0.975,
        'ESM-MSR vs. other MSR models\n'
        + rf'Thermostability: $p_{{\mathrm{{IUT}}}}{_fmt_piut(piut_d_th, B)}$' + '\n'
        + rf'Function: $p_{{\mathrm{{IUT}}}}{_fmt_piut(piut_d_ns, B)}$',
        transform=axd.transAxes, ha='right', va='top', fontsize=12.2, fontweight='semibold', color='#111111',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#cccccc', alpha=0.92), zorder=10,
    )
    leg_d_handles = [
        Line2D([0], [0], color='#c0392b', lw=1.6, ls='--', dashes=(5, 3), label=f'Single-model Pareto ({int(pf_mask.sum())}/{len(MODELS)})'),
        Line2D([0], [0], color='#555555', lw=1.25, alpha=0.65, label='95% CI on deployed markers'),
        Line2D([0], [0], marker='s', ms=7.2, mfc='#333333', mec='#333333', ls='none', label='Filled: singles + multi models'),
        Line2D([0], [0], marker='s', ms=6.8, mfc='white', mec='#333333', mew=1.5, ls='none', label='Hollow: additive (WT / singles)'),
        Line2D([0], [0], marker='^', ms=7.2, mfc='#555555', mec='#555555', ls='none', label='Zero-shot (ESM3 / ESMC)'),
        Line2D([0], [0], marker='s', ms=7.2, mfc='#555555', mec='#555555', ls='none', label='MSR fine-tuned'),
    ]
    axd.legend(handles=leg_d_handles, loc='lower left', bbox_to_anchor=(0.008, 0.012),
               ncol=2, fontsize=11.4, frameon=True, facecolor='white', edgecolor='#cccccc',
               columnspacing=1.0, handletextpad=0.35, borderpad=0.32)

    fig3.canvas.draw()
    for ax_x, lt, dx, dy in (
        (axa, 'a', -0.056, 0.016),
        (axb, 'b', -0.056, 0.022),
        (axc, 'c', -0.054, 0.022),
        (axd, 'd', -0.066, 0.020),
    ):
        pos = ax_x.get_position()
        fig3.text(pos.x0 + dx, pos.y1 + dy, lt, ha='left', va='top', fontsize=19.2, fontweight='bold')

    stem = out / 'figure3_esm_family'
    style.save(fig3, stem)

    mg_caveat = (
        ' NOTE: ESMC-6B zero-shot full MGnify (all held-out) predictions were not present locally, so ESMC-6B is omitted from the MGnify column of Panel b (present on Rocklin and all other benchmarks).'
        if esmc6b_mgnify_missing else ''
    )
    atomic_write_text(
        out / 'annotations' / 'figure3_esm_family.txt',
        f'ESM/ESMC-Family Version of Main Figure 3 (Performance Panels a–d Only; B = {B:,})\n'
        f'================================================================================\n\n'
        f'a (Main Fig. 3a). External experimental thermostability benchmarks (8 sets: Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL), pooled Spearman\'s rho with 95% joint mutation x seed bootstrap CIs. Zero training overlap for all 9 models.\n'
        f'b (Main Fig. 3b). Broad held-out benchmarks: MegaScale test ({len(libs_ms)} domains), MGnify ({n_wts_map["MGnify"]:,} held-out WTs >= 10 variants), Rocklin de novo ({n_wts_map["Rocklin"]:,} held-out WTs >= 10 variants), ProteinGym ({len(assays176)} held-out assays; ESM3-medium & ESM3-large scored on 173/176 due to >2,000 aa Forge API length cap), and Domainome ({len(libs_dom)} held-out domains).{mg_caveat}\n'
        f'c (adapted from Main Fig. 3c). ProteinGym 5-category breakdown (Stability [{c_counts["Stability"]}], Expression [{c_counts["Expression"]}], Activity [{c_counts["Activity"]}], Binding [{c_counts["Binding"]}], Organismal fitness [{c_counts["OrganismalFitness"]}]) comparing all 9 ESM3/ESMC models directly (mean per-assay Spearman\'s rho, 95% joint assay x seed bootstrap CIs).\n'
        f'd (Main Fig. 3d). External thermostability ({len(EXT12_SETS)} experimental ddG sets, n={n_var12:,} unique variants across {n_cl12} protein clusters) vs. Non-stability ProteinGym 4-category macro-average Spearman\'s rho (139 assays; 136/139 for ESM3-medium/large). Dashed red line: single-model Pareto frontier ({int(pf_mask.sum())}/{len(MODELS)} models). Transfer-only IUT (ESM-MSR vs. ESM-MSR-small, ESMC-600M-MSR, ESMC-6B-MSR): thermostability p_IUT={piut_d_th:.4g}, function p_IUT={piut_d_ns:.4g}.\n',
    )
    print(f'[Fig 3] Saved {stem}.png  (ESMC-6B MGnify missing={esmc6b_mgnify_missing})')
    return stem.with_suffix('.png')


# ----------------------------------------------------------------------------------------------
# 6. FIGURE 4 (Performance data only: Main Fig. 4a–g)
# ----------------------------------------------------------------------------------------------
def _load_pgym_activity_all9(pg_sp: pd.DataFrame, assays: list[str]) -> dict[str, np.ndarray]:
    """Load (S, N) singles prediction arrays aligned to ``pg_sp`` for all 9 models."""
    grp_arr = pg_sp['group'].astype(str).to_numpy()
    mut_arr = pg_sp['mut'].astype(str).to_numpy()
    cat = MSR_ROOT / 'esm3_zeroshot_catalog'

    def _fill_dir(wt_dir: Path) -> np.ndarray:
        row = np.full(len(pg_sp), np.nan, dtype=float)
        for assay in assays:
            idx_a = np.flatnonzero(grp_arr == assay)
            if len(idx_a) == 0:
                continue
            p = wt_dir / f'{assay}.csv'
            if not p.exists():
                continue
            hdr = set(pd.read_csv(p, nrows=0).columns)
            col = next((c for c in ('wt_lora_pred', 'esm3_score', 'combined_pred') if c in hdr), None)
            if col is None or 'mutant' not in hdr:
                continue
            da = pd.read_csv(p, usecols=['mutant', col])
            lut = dict(zip(da['mutant'].astype(str), da[col].to_numpy(dtype=float)))
            row[idx_a] = np.array([lut.get(mut, np.nan) for mut in mut_arr[idx_a]], dtype=float)
        return row

    out: dict[str, np.ndarray] = {}
    for m in MODELS:
        if m.kind == 'zs':
            out[m.name] = _fill_dir(cat / m.src / 'proteingym_wt')[None, :]
        else:
            out[m.name] = np.vstack([_fill_dir(MSR_ROOT / 'final_pgym_wt' / m.src / f's{s}') for s in (1, 2, 3)])
    return out


def _screening_curves_df(
    sp: pd.DataFrame,
    preds_by_model: dict[str, np.ndarray],
    y: np.ndarray,
    use: np.ndarray,
    ks: list[int],
    tau: float,
    B: int,
    seed: int,
    dataset_name: str,
) -> pd.DataFrame:
    """Compute per-protein screening curves (hit_rate, p_recover, rand, oracle) across all 9 models."""
    groups = sp['group'].astype(str).to_numpy()
    rows = []
    for m in MODELS:
        P = preds_by_model[m.name]
        ok_m = use & np.isfinite(y) & np.isfinite(P).all(axis=0)
        df_m = scr_core.per_protein_curve(
            groups[ok_m], P[:, ok_m], y[ok_m], ks, tau=tau, B=B, seed=seed,
        )
        df_m = df_m.assign(family=m.name, dataset=dataset_name)
        rows.append(df_m)
    return pd.concat(rows, ignore_index=True)


def build_figure4_esm_family(B: int = 100) -> Path:
    print(f'\n[Fig 4] Building ESM/ESMC-family Figure 4 (B={B})...')
    out = _out_root()
    k_gain = 96

    # --- Panel a: Rectified gain @ k=96 across ASA x hydrophobicity quadrants ---
    fr_ms = load_esm_family_frame('tsuboyama_capped_test')
    sp_ms = fr_ms.spine
    single_ms = (sp_ms['use'] & (sp_ms['n_mut'] == 1)).to_numpy(bool)
    y_ms = sp_ms['y'].to_numpy(float)
    feat = p09._load_tsu_features(sp_ms['id'].tolist())
    asa = feat['rel_ASA'].to_numpy(float)
    dh = feat['d_hydrophobicity'].to_numpy(float)
    pool = single_ms & np.isfinite(asa) & np.isfinite(dh)
    cat_q = np.nan_to_num(np.asarray(2 * (dh > 0) + (asa > 0.5), float)).astype(int)
    libs_ms = sorted(np.unique(sp_ms['group'].astype(str).to_numpy()[single_ms]))
    grp_ms = sp_ms['group'].astype(str).to_numpy()
    dom_idx = [d for d in (np.flatnonzero(pool & (grp_ms == lib)) for lib in libs_ms) if len(d)]
    counts_a = np.random.default_rng(5).multinomial(len(dom_idx), np.full(len(dom_idx), 1.0 / len(dom_idx)), size=B).astype(float)

    dcols = [
        dict(name=m.name, cat=m.cat, color=m.color, label=m.fig4a_label, key=f'{m.key}:wt')
        for m in MODELS
    ]
    stats_k = p09._model_cat_stats(fr_ms, dcols, y_ms, cat_q, len(p09.ASA_HYDRO_LABELS), dom_idx, k_gain, positive_only=False)
    mcols = p09._with_oracle_col(dcols, k_gain)

    # Total gain p_IUT (ESM-MSR > all 8 comparators)
    dc_g, sw_g = make_domain_seed_draws(len(dom_idx), B=B, seed=505)
    tot_reps = {}
    gain_rows = []
    for mc in mcols:
        nm = mc['name']
        V_g, V_p = stats_k[nm]  # (S, n_dom, 4)
        mean_g, lo_g, hi_g = p09._boot_mean_ci(V_g, counts_a)
        mean_p, _, _ = p09._boot_mean_ci(V_p, counts_a)
        p_sum = float(mean_p.sum())
        for c_i, clab in enumerate(p09.ASA_HYDRO_LABELS):
            gain_rows.append(dict(
                model=nm, category=clab, gain_mean=float(mean_g[c_i]), gain_lo=float(lo_g[c_i]), gain_hi=float(hi_g[c_i]),
                pick_pct=float(100.0 * mean_p[c_i] / p_sum) if p_sum > 0 else 0.0, B=B,
            ))
        if nm in MODEL_BY_NAME:
            tot_mat = V_g.sum(axis=2).T  # (n_dom, S)
            _, _, rep = _boot_ds(tot_mat, dc_g, sw_g)
            tot_reps[nm] = rep
    piut_4a = float(max(
        (np.sum((tot_reps['ESM-MSR'] - tot_reps[m.name]) <= 0.0) + 1.0) / (B + 1.0)
        for m in MODELS if m.name != 'ESM-MSR'
    ))
    atomic_to_csv(pd.DataFrame(gain_rows), out / 'source_data' / 'fig4a_property_gain_k96.csv', index=False, float_format='%.5f')

    # --- Panels b–g: Single-mutant screening curves ---
    ks = list(p09.KS_CURVE)
    # 1. MegaScale [no Cys] singles (tau = 0.5 kcal/mol; exclude mutations TO Cys matching p09)
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp_ms['mut']], dtype=bool)
    no_cys = single_ms & (~to_cys)
    ms_preds_wt = {m.name: fr_ms.preds[f'{m.key}:wt'] for m in MODELS}
    D_ms = _screening_curves_df(sp_ms, ms_preds_wt, y_ms, no_cys, ks, tau=0.5, B=B, seed=601, dataset_name='megascale_nocys')

    # 2. Domainome held-out singles (tau = 0.0, abundance > WT)
    fr_dom = load_esm_family_frame('domainome')
    sp_dom = fr_dom.spine
    use_dom = (sp_dom['use'] & (sp_dom['n_mut'] == 1)).to_numpy(bool)
    dom_preds_wt = {m.name: fr_dom.preds[f'{m.key}:wt'] for m in MODELS}
    D_dom = _screening_curves_df(sp_dom, dom_preds_wt, sp_dom['y'].to_numpy(float), use_dom, ks, tau=0.0, B=B, seed=602, dataset_name='domainome')

    # 3. ProteinGym Activity all held-out (n=38) & enzymes (n=16)
    fr_pg, info_pg = p09.load_pg_activity_assays()
    all_act_assays = list(info_pg.index)
    enz_act_assays = [a for a in all_act_assays if a in p09.PG_ENZYME]
    pg_preds_all9 = _load_pgym_activity_all9(fr_pg.spine, all_act_assays)
    fr_pg_9 = Frame(fr_pg.name, fr_pg.spine, dict(pg_preds_all9), dict(fr_pg.notes))

    lf_all = p09._label_frame(fr_pg_9, all_act_assays, 'z_sd', -1, 'use_wt')
    lf_enz = p09._label_frame(fr_pg_9, enz_act_assays, 'z_sd', -1, 'use_wt')
    D_pg_all = _screening_curves_df(
        lf_all.spine, lf_all.preds,
        lf_all.spine['y'].to_numpy(float), lf_all.spine['use'].to_numpy(bool),
        ks, tau=0.5, B=B, seed=603, dataset_name='pgym_activity_all',
    )
    D_pg_enz = _screening_curves_df(
        lf_enz.spine, lf_enz.preds,
        lf_enz.spine['y'].to_numpy(float), lf_enz.spine['use'].to_numpy(bool),
        ks, tau=0.5, B=B, seed=604, dataset_name='pgym_activity_enzymes',
    )

    D_all_curves = pd.concat([D_ms, D_dom, D_pg_all, D_pg_enz], ignore_index=True)
    atomic_to_csv(D_all_curves, out / 'source_data' / 'fig4bg_screening_curves.csv', index=False, float_format='%.5f')

    # --- Render Figure 4 (matching Main Fig. 4a–g layout) ---
    cat_labels = list(p09.ASA_HYDRO_LABELS)
    ncat = len(cat_labels)
    cat_gap = 0.24
    xpad_dist = (0.54, 0.54)
    xs, spans = style.layout_grouped_columns(mcols, gap=cat_gap)
    rng_r = np.random.default_rng(3)
    colors_q = p09.PALETTE_CAT[:ncat]
    slot = 0.90
    cw = slot / ncat
    cats_hdr = {'oracle': 'Oracle', **CAT_TITLES}

    fig = plt.figure(figsize=(16.8, 16.0), facecolor='white')
    gs_a = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.145], hspace=0.025,
                            left=0.066, right=0.990, top=0.944, bottom=0.704)
    ax_gain = fig.add_subplot(gs_a[0, 0])
    ax_pref = fig.add_subplot(gs_a[1, 0])

    V_orc = stats_k[mcols[0]['name']][0]
    top_val = 0.0
    for mc, x_col in zip(mcols, xs):
        m_nm = mc['name']
        V_m = stats_k[m_nm][0]
        mean, lo, hi = p09._boot_mean_ci(V_m, counts_a)
        for c_idx in range(ncat):
            x0 = x_col + (c_idx - (ncat - 1) / 2) * cw
            style.raincloud(
                ax_gain, x0, V_m[:, :, c_idx], colors_q[c_idx],
                mean=float(mean[c_idx]), lo=float(lo[c_idx]), hi=float(hi[c_idx]),
                width=cw * 0.96, rng=rng_r, transform=p09._symlog_tr, annotate=True, fs=12.6,
                label_rotation=90.0,
            )
            top_val = max(top_val, float(p09._symlog_tr(hi[c_idx])), float(p09._symlog_tr(V_m[:, :, c_idx]).max()))
    p09._draw_cat_spans(ax_gain, xs, spans, headers=True, cats=cats_hdr, xpad=xpad_dist, gap=cat_gap, header_fs=15.4)

    tk, tl = p09._symlog_ticks(10 ** (top_val - 1) if top_val > 1 else 1)
    ax_gain.set_yticks(tk)
    ax_gain.set_yticklabels(tl, fontsize=14.0)
    ax_gain.set_ylim(-0.18, top_val + 0.38)
    ax_gain.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    y_orc = [float(np.mean(np.nanquantile(p09._symlog_tr(V_orc[:, :, c_idx]), 0.5, axis=1))) for c_idx in range(ncat)]
    for c_idx in range(ncat):
        near_prev = any(abs(y_orc[c_idx] - y_orc[j]) < 0.025 for j in range(c_idx))
        ls_o = (4.0, (4.0, 4.0)) if near_prev else (0.0, (4.0, 4.0))
        ax_gain.axhline(y_orc[c_idx], color=colors_q[c_idx], ls=ls_o, lw=1.15, alpha=0.92, zorder=2)
    ax_gain.set_ylabel(f'Rectified gain @ k={k_gain} (kcal/mol)', fontsize=15.8)
    ax_gain.set_xticks([])
    if np.isfinite(piut_4a):
        ax_gain.text(
            0.992, 0.965, rf'Total gain $p_{{\mathrm{{IUT}}}}{_fmt_piut(piut_4a, B)}$',
            transform=ax_gain.transAxes, ha='right', va='top', fontsize=13.4, fontweight='semibold',
            color='#111111', bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='#cccccc', alpha=0.92), zorder=10,
        )

    p09._draw_cat_spans(ax_pref, xs, spans, headers=False, cats=cats_hdr, xpad=xpad_dist, gap=cat_gap)
    ax_pref.set_ylim(0, 1)
    ax_pref.set_yticks([0.5])
    ax_pref.set_yticklabels(['Picks (%)'], fontsize=13.8, fontweight='semibold')
    ax_pref.tick_params(axis='y', length=0, pad=6)
    for sp_nm in ('top', 'right', 'left', 'bottom'):
        ax_pref.spines[sp_nm].set_visible(False)
    for mc, x_col in zip(mcols, xs):
        p_mean, _, _ = p09._boot_mean_ci(stats_k[mc['name']][1], counts_a)
        p_sum = float(p_mean.sum())
        pcts = (100.0 * p_mean / p_sum) if p_sum > 0 else np.zeros(ncat)
        x_cur = x_col - slot / 2.0
        prev_narrow = False
        for c_idx in range(ncat):
            w_seg = slot * (pcts[c_idx] / 100.0)
            if w_seg <= 0:
                continue
            ax_pref.add_patch(plt.Rectangle((x_cur, 0.06), w_seg, 0.88, fc=colors_q[c_idx], alpha=0.55, ec='white', lw=1.0, zorder=3))
            if pcts[c_idx] >= 5.0:
                is_narrow = pcts[c_idx] < 21.5
                y_pct = (0.72 if (is_narrow and prev_narrow) else (0.28 if is_narrow and c_idx + 1 < ncat and pcts[c_idx + 1] < 21.5 else 0.50))
                ax_pref.text(x_cur + w_seg / 2.0, y_pct, f'{pcts[c_idx]:.0f}', ha='center', va='center',
                             fontsize=12.4, fontweight='bold', color='#1a1a1a', zorder=5)
                prev_narrow = is_narrow
            else:
                prev_narrow = False
            x_cur += w_seg
        ax_pref.add_patch(plt.Rectangle((x_col - slot / 2.0, 0.06), slot, 0.88, fc='none', ec='#555555', lw=0.8, zorder=4))
    ax_pref.set_xticks(xs)
    ax_pref.set_xticklabels([mc['label'] for mc in mcols], fontsize=12.4, linespacing=0.95)

    leg_a = fig.legend(
        handles=[Patch(fc=colors_q[c_i], alpha=0.8, label=cat_labels[c_i]) for c_i in range(ncat)],
        loc='upper center', ncol=2, bbox_to_anchor=(0.528, 0.638),
        fontsize=14.2, frameon=False, columnspacing=2.2,
    )
    fig.add_artist(leg_a)

    # Shared model legend for panels b–g
    handles_bc = [
        Line2D([0], [0], color=m.color, ls=m.ls, lw=m.lw + 0.4, label=m.name)
        for m in MODELS
    ] + [
        Line2D([0], [0], color='#2c3e50', ls=':', lw=2.0, label='oracle'),
        Line2D([0], [0], color='#c0392b', ls=(0, (3, 2)), lw=1.8, label='random picks'),
    ]
    fig.legend(
        handles=handles_bc, loc='upper center', bbox_to_anchor=(0.528, 0.576),
        ncol=6, fontsize=13.0, handlelength=2.3,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=1.15,
    )

    gs_bc = fig.add_gridspec(2, 3, left=0.066, right=0.988, top=0.452, bottom=0.060, hspace=0.42, wspace=0.35)
    axes_bc = np.array([[fig.add_subplot(gs_bc[r, c]) for c in range(3)] for r in range(2)])

    def _draw_curve(ax_p, df_sub, metric, ref_col, orc_col, ylabel):
        for m in MODELS:
            sub = df_sub[(df_sub['family'] == m.name) & (df_sub['metric'] == metric)].sort_values('K')
            if sub.empty:
                continue
            zo = 6 if m.name == 'ESM-MSR' else (4.5 if m.cat == 'transfer' else 3.2)
            ax_p.plot(sub['K'], sub['value'], color=m.color, ls=m.ls, lw=m.lw, label=m.name, zorder=zo)
            if m.name == 'ESM-MSR':
                ax_p.fill_between(sub['K'], sub['lo'], sub['hi'], color=m.color, alpha=0.14, lw=0, zorder=1)
        rr = df_sub[(df_sub['family'] == 'ESM-MSR') & (df_sub['metric'] == ref_col)].sort_values('K')
        ax_p.plot(rr['K'], rr['value'], color='#c0392b', ls=(0, (3, 2)), lw=1.5, zorder=3)
        if orc_col is not None:
            oo = df_sub[(df_sub['family'] == 'ESM-MSR') & (df_sub['metric'] == orc_col)].sort_values('K')
            ax_p.plot(oo['K'], oo['value'], color='#2c3e50', ls=':', lw=1.8, zorder=7)
        ax_p.set_xscale('log')
        ax_p.set_xticks(ks)
        ax_p.set_xticklabels(ks)
        ax_p.set_ylabel(ylabel, fontsize=14.8)
        ax_p.tick_params(axis='both', labelsize=13.2)
        ax_p.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax_p.spines['top'].set_visible(False)
        ax_p.spines['right'].set_visible(False)

    n_ms_p = int(D_ms[D_ms['family'] == 'ESM-MSR']['n_proteins'].iloc[0])
    n_dom_p = int(D_dom[D_dom['family'] == 'ESM-MSR']['n_proteins'].iloc[0])
    n_pg_all = int(D_pg_all[D_pg_all['family'] == 'ESM-MSR']['n_proteins'].iloc[0])
    n_pg_enz = int(D_pg_enz[D_pg_enz['family'] == 'ESM-MSR']['n_proteins'].iloc[0])

    _draw_curve(axes_bc[0, 0], D_ms, 'hit_rate', 'rand_hit', 'oracle_hit', 'hit rate (> 0.5 kcal/mol)')
    _draw_curve(axes_bc[1, 0], D_ms, 'p_recover', 'rand_rec', 'oracle_rec', 'P(at least one hit in top K)')
    _draw_curve(axes_bc[0, 1], D_dom, 'hit_rate', 'rand_hit', 'oracle_hit', 'hit rate (abundance > wild type)')
    _draw_curve(axes_bc[1, 1], D_dom, 'p_recover', 'rand_rec', 'oracle_rec', 'P(at least one hit in top K)')
    _draw_curve(axes_bc[0, 2], D_pg_all, 'hit_rate', 'rand_hit', None, 'fraction of the K picks\nthat hurt (lower is better)')
    _draw_curve(axes_bc[1, 2], D_pg_enz, 'hit_rate', 'rand_hit', None, 'fraction of the K picks\nthat hurt (lower is better)')
    axes_bc[0, 2].set_ylim(0, None)
    axes_bc[1, 2].set_ylim(0, None)

    axes_bc[0, 0].set_title(f'MegaScale [no Cys]: hit rate (n={n_ms_p})', loc='left', fontsize=14.8, fontweight='bold', pad=7)
    axes_bc[1, 0].set_title(f'MegaScale [no Cys]: hit recovery (n={n_ms_p})', loc='left', fontsize=14.8, fontweight='bold', pad=7)
    axes_bc[0, 1].set_title(f'Domainome: hit rate (n={n_dom_p})', loc='left', fontsize=14.8, fontweight='bold', pad=7)
    axes_bc[1, 1].set_title(f'Domainome: hit recovery (n={n_dom_p})', loc='left', fontsize=14.8, fontweight='bold', pad=7)
    axes_bc[0, 2].set_title(f'PGym Activity: all held-out (n={n_pg_all})', loc='left', fontsize=14.8, fontweight='bold', pad=7)
    axes_bc[1, 2].set_title(f'PGym Activity: enzymes (n={n_pg_enz})', loc='left', fontsize=14.8, fontweight='bold', pad=7)

    axes_bc[1, 0].set_xlabel('variants screened per protein (K)', fontsize=14.8)
    axes_bc[1, 1].set_xlabel('variants screened per protein (K)', fontsize=14.8)
    axes_bc[1, 2].set_xlabel('variants screened per assay (K)', fontsize=14.8)

    fig.canvas.draw()
    p_a = ax_gain.get_position()
    fig.text(0.012, p_a.y1 + 0.036, 'a', ha='left', va='top', fontsize=19.4, fontweight='bold')
    for (r_i, c_i, lt) in ((0, 0, 'b'), (1, 0, 'c'), (0, 1, 'd'), (1, 1, 'e'), (0, 2, 'f'), (1, 2, 'g')):
        p_sub = axes_bc[r_i, c_i].get_position()
        fig.text(p_sub.x0 - 0.048, p_sub.y1 + 0.036, lt, ha='left', va='top', fontsize=19.4, fontweight='bold')

    stem = out / 'figure4_esm_family'
    style.save(fig, stem)

    atomic_write_text(
        out / 'annotations' / 'figure4_esm_family.txt',
        f'ESM/ESMC-Family Version of Main Figure 4 (Performance Panels a–g; B = {B:,})\n'
        f'===========================================================================\n\n'
        f'a (Main Fig. 4a). Per-property rectified gain @ k={k_gain} across the four ASA x hydrophobicity quadrants on Homology-Restricted MegaScale test singles ({len(dom_idx)} domains), plus Picks (%) breakdown strip. Total gain IUT (ESM-MSR > all 8 comparators): p_IUT = {piut_4a:.4g}.\n'
        f'b, c (Main Fig. 4b, c). Single-mutant screening hit rate (> 0.5 kcal/mol) and P(at least one hit in top K) on Homology-Restricted MegaScale [no Cys] (n={n_ms_p} domains).\n'
        f'd, e (Main Fig. 4d, e). Single-mutant screening hit rate (abundance > WT) and hit recovery on Domainome held-out (n={n_dom_p} domains).\n'
        f'f, g (Main Fig. 4f, g). Single-mutant functional harm rate (fraction of top-K picks with activity > 0.5 SD below WT; lower is better) on ProteinGym Activity all held-out (n={n_pg_all}) and held-out enzymes (n={n_pg_enz}).\n'
        f'Shaded band in b–g: 95% joint bootstrap CI (B = {B:,}) of ESM-MSR. Dotted line: oracle; red dashed line: random picks.\n',
    )
    print(f'[Fig 4] Saved {stem}.png  (Total gain p_IUT={piut_4a:.4g})')
    return stem.with_suffix('.png')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (100 for draft per Rule 8; 1000 after approval)')
    ap.add_argument('--workers', type=int, default=6, help='Parallel workers for Figure 2 epistasis bootstrap')
    ap.add_argument('--only', default='fig1,fig2,fig3,fig4', help='Comma-separated subset of {fig1,fig2,fig3,fig4}')
    ap.add_argument('--reuse-fig3-csv', action='store_true', help='Re-render Fig 3 directly from saved source_data CSVs')
    args = ap.parse_args(argv)

    want = {x.strip().lower() for x in args.only.split(',') if x.strip()}
    if 'fig1' in want:
        build_figure1_esm_family(B=args.B)
    if 'fig2' in want:
        build_figure2_esm_family(B=args.B, workers=args.workers)
    if 'fig3' in want:
        build_figure3_esm_family(B=args.B, reuse_csv=args.reuse_fig3_csv)
    if 'fig4' in want:
        build_figure4_esm_family(B=args.B)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

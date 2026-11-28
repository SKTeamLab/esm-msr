#!/usr/bin/env python3
"""Compute Rocklin de novo design epistasis metrics for all main models (including Rosetta).

Analogous to Main-Text Figure 2e (2-level measured epistasis hierarchy on the n = 230 held-out
Rocklin doubles with both constituent singles experimentally assayed & uncensored) paired with
Main-Text Figure 1c (within-scaffold Additive vs. Direct multi-mutant ranking across all
24,645 held-out doubles and 79,010 held-out triples, leveraging complete constituent-single
predictions across all models including the newly completed Rosetta Rocklin runs).

Also exports:
  - analysis/results/05_mgnify/rocklin_epistasis/rocklin_epistasis_levels_230.csv
      (deployed Dual_AB - WT_add AND self-consistent Dual_AB - Dual_add / SPURS -multi epi head)
  - analysis/results/05_mgnify/rocklin_epistasis/rocklin_multi_additive_vs_direct.csv
      (within-scaffold, pooled raw, and pooled Tobit-linked Spearman rho + paired bootstrap p-values)
  - analysis/results/05_mgnify/rocklin_epistasis/rocklin_model_referenced_epistasis.csv
      (epi_pred = direct - add vs residual ddG_obs - add across 24,645 doubles & 79,010 triples)
  - analysis/results/00_supplementary_figs/_rocklin_epistasis_all_models.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_rocklin_epistasis_all_models.txt
  - analysis/results/00_supplementary_figs/source_data/_rocklin_epistasis_all_models_sourcedata.csv

Usage:
    MSR_DATA_DIR=repo/data PYTHONPATH=src:analysis python analysis/scripts/rocklin_epistasis_all_models.py --B 1000
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import re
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
from matplotlib.patches import Patch
from scipy.stats import pearsonr, spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import SpearmanEngine, ci
from msr_analysis.mgnify import RUNS, load_mgnify
from msr_analysis.paths import ESM3_ZS_CATALOG, MSR_ROOT, PUBLIC, atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.stats import boot_domain_seeds, fmt_p, seed_sd
from msr_analysis.tobit import TOBIT, linked

_MUT_RE = re.compile(r'^([A-Za-z])(-?\d+)([A-Za-z])$')
MIN_SCAFFOLD_VARIANTS = 10
KCAL_MODELS = frozenset({'ESM-MSR', 'MutateEverything', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG'})
OVERLAP_MODELS = frozenset({'ESM3ΔG'})
ROSETTA_SCALE = 1.0 / 2.94


def _parse_mut_key(m_str: str, code: str):
    out = []
    for part in str(m_str).split(':'):
        g = _MUT_RE.match(part.strip())
        if not g:
            return None
        out.append((code, int(g.group(2)), g.group(3)))
    return tuple(out)


def _sub_table(t, idx: np.ndarray):
    r = copy.copy(t)
    n0 = t.n
    for name, v in vars(t).items():
        if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n0:
            setattr(r, name, v[idx])
        elif isinstance(v, dict):
            setattr(r, name, {k: (a[idx] if isinstance(a, np.ndarray) and a.ndim == 1 and len(a) == n0 else a) for k, a in v.items()})
    r.n = len(idx)
    r._mats = None
    return r


def _safe_rho(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(spearmanr(x[m], y[m])[0])


def _safe_r(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(pearsonr(x[m], y[m])[0])


def _scaffold_rho_vec(code: np.ndarray, n_groups: int, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    from pipelines.p04_mgnify_rocklin import _scaffold_rho_per_seed
    return _scaffold_rho_per_seed(code, n_groups, pred, y)


def _read_chunks_cols(base_dir: Path, cols: list[str], ids: np.ndarray) -> pd.DataFrame:
    fs = sorted(glob.glob(str(base_dir / 'chunk_*.csv.gz')))
    if not fs:
        raise FileNotFoundError(f'No chunk_*.csv.gz under {base_dir}')
    d = pd.concat([pd.read_csv(f, usecols=['id'] + cols, low_memory=False) for f in fs], ignore_index=True)
    return d.drop_duplicates('id').set_index('id').reindex(ids)


def _load_all_rocklin_models(u: pd.DataFrame) -> dict[str, dict]:
    """Load all main models on held-out Rocklin designs (aligned to u['id']).

    Each entry maps model name -> dict with:
      - 'group': roster group ('zeroshot', 'transfer', 'supervised')
      - 'color': canonical color
      - 'label_dep': Figure 2e deployed epistasis label
      - 'label_sc': self-consistent epistasis label
      - 'label_pair': Figure 1c-style pair label
      - 'dir': list[np.ndarray] (1 or 3 seeds) direct multi-mutant prediction
      - 'add': list[np.ndarray] (1 or 3 seeds) deployed additive single sum
      - 'dir_s1_for_sc': list[np.ndarray] | None (self-consistent singles array for Dual_AB - Dual_add)
      - 'epi_sc_override': list[np.ndarray] | None (explicit self-consistent epistasis, e.g. SPURS_multi_epi)
    """
    ids = u['id'].to_numpy()
    codes = u['code'].astype(str).to_numpy()
    muts = u['mut'].astype(str).to_numpy()
    models: dict[str, dict] = {}

    # 1. ProSST (unmasked Dual-view)
    dp = _read_chunks_cols(PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'mgnify' / 'rocklin_denovo', ['wt_pred', 'comb_pred'], ids)
    models['ProSST'] = dict(
        group='zeroshot', color=M.color('ProSST'),
        label_dep=r'ProSST ($\mathsf{Dual_{AB} - WT_{add}}$)',
        label_sc=r'ProSST ($\mathsf{Dual_{AB} - Dual_{add}}$)',
        label_pair='ProSST\nWT → Dual',
        dir=[dp['comb_pred'].to_numpy(float)],
        add=[dp['wt_pred'].to_numpy(float)],
        dir_s1_for_sc=[dp['comb_pred'].to_numpy(float)],
    )

    # 2. ProteinMPNN (Dual-path)
    dm = _read_chunks_cols(RUNS / 'baselines' / 'proteinmpnn' / 'mgnify' / 'rocklin_denovo', ['mpnn_score', 'mpnn_score_additive'], ids)
    models['ProteinMPNN'] = dict(
        group='zeroshot', color=M.color('ProteinMPNN'),
        label_dep=r'ProteinMPNN ($\mathsf{Dual_{AB} - WT_{add}}$)',
        label_sc=r'ProteinMPNN ($\mathsf{Dual_{AB} - Dual_{add}}$)',
        label_pair='ProteinMPNN\nOne-shot → Dual',
        dir=[dm['mpnn_score'].to_numpy(float)],
        add=[dm['mpnn_score_additive'].to_numpy(float)],
        dir_s1_for_sc=[dm['mpnn_score'].to_numpy(float)],
    )

    # 3. ESM3-small-open true-ZS (included automatically if unmasked mgnify_multis_dual exists!)
    e3_wt_f = ESM3_ZS_CATALOG / 'unmasked' / 'mgnify' / 'predictions.csv.gz'
    e3_du_f = ESM3_ZS_CATALOG / 'unmasked' / 'mgnify_multis_dual' / 'predictions.csv.gz'
    if e3_wt_f.exists() and e3_du_f.exists():
        d_wt = pd.read_csv(e3_wt_f, usecols=['uid', 'wt_lora_pred'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
        d_du = pd.read_csv(e3_du_f, usecols=['uid', 'combined_pred'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
        e3_dir = d_du['combined_pred'].fillna(d_wt['wt_lora_pred']).to_numpy(float)
        e3_add = d_wt['wt_lora_pred'].to_numpy(float)
        models['ESM3-small-open'] = dict(
            group='zeroshot', color=M.color('ESM3-small-open'),
            label_dep=r'ESM3-small-open ($\mathsf{Dual_{AB} - WT_{add}}$)',
            label_sc=r'ESM3-small-open ($\mathsf{Dual_{AB} - Dual_{add}}$)',
            label_pair='ESM3-small-open\nWT → Dual',
            dir=[e3_dir], add=[e3_add], dir_s1_for_sc=[e3_dir],
        )

    # 4. ESM-MSR (FINAL_p0, 3 seeds)
    msr_dir, msr_add, msr_comb_all = [], [], []
    for s in (1, 2, 3):
        df_s = pd.read_csv(
            RUNS / 'FINAL_p0' / f's{s}' / 'rdenovo' / 'predictions.csv.gz',
            usecols=['uid', 'combined_pred', 'wt_lora_pred', 'wt_lora_pred_additive'],
            low_memory=False,
        ).drop_duplicates('uid').set_index('uid').reindex(ids)
        msr_dir.append(df_s['combined_pred'].to_numpy(float))
        msr_add.append(df_s['wt_lora_pred_additive'].fillna(df_s['wt_lora_pred']).to_numpy(float))
        msr_comb_all.append(df_s['combined_pred'].to_numpy(float))
    models['ESM-MSR'] = dict(
        group='transfer', color=M.color('ESM-MSR'),
        label_dep=r'ESM-MSR ($\mathsf{Dual_{AB} - WT_{add}}$)',
        label_sc=r'ESM-MSR ($\mathsf{Dual_{AB} - Dual_{add}}$)',
        label_pair='ESM-MSR\nWT → Dual',
        dir=msr_dir, add=msr_add, dir_s1_for_sc=msr_comb_all,
    )

    # 5. MutateEverything (Stage 2 direct vs Stage 1 summed singles, 3 seeds)
    me_dir, me_add, me_sc_s1 = [], [], []
    for s in (1, 2, 3):
        d2 = pd.read_csv(RUNS / 'baselines' / f'me_st2_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        k2 = d2['pdb_id'].astype(str) + '_' + d2['mut_info'].astype(str)
        s2 = pd.Series(d2['scores'].to_numpy(float), index=k2)
        s2 = s2[~s2.index.duplicated()]
        me_dir.append(s2.reindex(ids).to_numpy(float))
        me_sc_s1.append(s2.reindex(ids).to_numpy(float))

        d1 = pd.read_csv(RUNS / 'baselines' / f'me_st1_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        m1_map = dict(zip(d1['pdb_id'].astype(str) + '_' + d1['mut_info'].astype(str), d1['scores'].to_numpy(float)))
        add_arr = np.array([sum(m1_map.get(f'{c}_{p}', np.nan) for p in mut.split(':')) for c, mut in zip(codes, muts)], dtype=float)
        me_add.append(add_arr)
    models['MutateEverything'] = dict(
        group='transfer', color=M.color('MutateEverything'),
        label_dep=r'MutateEverything ($\mathsf{2_{AB} - 1_{add}}$)',
        label_sc=r'MutateEverything ($\mathsf{2_{AB} - 2_{add}}$)',
        label_pair='MutateEverything\nSt1 → St2',
        dir=me_dir, add=me_add, dir_s1_for_sc=me_sc_s1,
    )

    # 6. ThermoMPNN (-D vs single additive, 3 seeds)
    tm_dir, tm_add = [], []
    for s in (1, 2, 3):
        dt = _read_chunks_cols(RUNS / 'baselines' / f'thermompnn_s{s}' / 'mgnify' / 'rocklin_denovo', ['pred_combined', 'pred_single_additive'], ids)
        tm_dir.append(dt['pred_combined'].to_numpy(float))
        tm_add.append(dt['pred_single_additive'].to_numpy(float))
    models['ThermoMPNN'] = dict(
        group='transfer', color=M.color('ThermoMPNN'),
        label_dep=r'ThermoMPNN ($\mathsf{-D_{AB} - 1_{add}}$)',
        label_sc=r'ThermoMPNN ($\mathsf{-D_{AB} - 1_{add}}$)',
        label_pair='ThermoMPNN\n1 → -D*',
        dir=tm_dir, add=tm_add, dir_s1_for_sc=tm_add,
    )

    # 7. SPURS (-multi vs single additive + SPURS_multi_epi, 3 seeds)
    sp_dir, sp_add, sp_m_add, sp_m_epi = [], [], [], []
    for s in (1, 2, 3):
        ds = _read_chunks_cols(
            RUNS / 'baselines' / f'spurs_unfrozen_s{s}' / 'mgnify' / 'rocklin_denovo',
            ['SPURS_multi', 'SPURS_single_additive', 'SPURS_multi_additive', 'SPURS_multi_epi'],
            ids,
        )
        sp_dir.append(ds['SPURS_multi'].to_numpy(float))
        sp_add.append(ds['SPURS_single_additive'].to_numpy(float))
        sp_m_add.append(ds['SPURS_multi_additive'].to_numpy(float))
        sp_m_epi.append(ds['SPURS_multi_epi'].to_numpy(float))
    models['SPURS'] = dict(
        group='transfer', color=M.color('SPURS'),
        label_dep=r'SPURS ($\mathsf{-multi_{AB} - 1_{add}}$)',
        label_sc='SPURS (-multi epi head)',
        label_pair='SPURS\nsingle → -multi',
        dir=sp_dir, add=sp_add, dir_s1_for_sc=sp_m_add, epi_sc_override=sp_m_epi,
    )

    # 8. GeoDDG-3D
    fs_g = sorted(glob.glob(str(PUBLIC / 'geoddg' / 'mgnify' / 'mg_rocklin_*.csv')))
    dg = pd.concat([pd.read_csv(f, usecols=['id', 'pred', 'pred_additive']) for f in fs_g], ignore_index=True).drop_duplicates('id').set_index('id').reindex(ids)
    models['GeoDDG-3D'] = dict(
        group='supervised', color=M.color('GeoDDG-3D'),
        label_dep=r'GeoDDG-3D ($\mathsf{AB - add}$)',
        label_sc=r'GeoDDG-3D ($\mathsf{AB - add}$)',
        label_pair='GeoDDG-3D\nadd → direct',
        dir=[dg['pred'].to_numpy(float)],
        add=[dg['pred_additive'].to_numpy(float)],
        dir_s1_for_sc=[dg['pred_additive'].to_numpy(float)],
    )

    # 9. Rosetta (newly completed Rocklin direct + constituent singles, scaled by 1/2.94)
    dr = pd.read_csv(MSR_ROOT / 'rosetta_rocklin_results' / 'rosetta_rocklin.csv', usecols=['uid', 'pred', 'pred_additive'])
    dr = dr.drop_duplicates('uid').set_index('uid').reindex(ids)
    models['Rosetta'] = dict(
        group='supervised', color=M.color('Rosetta'),
        label_dep=r'Rosetta ($\mathsf{AB - add}$)',
        label_sc=r'Rosetta ($\mathsf{AB - add}$)',
        label_pair='Rosetta\nadd → sim.',
        dir=[dr['pred'].to_numpy(float) * ROSETTA_SCALE],
        add=[dr['pred_additive'].to_numpy(float) * ROSETTA_SCALE],
        dir_s1_for_sc=[dr['pred_additive'].to_numpy(float) * ROSETTA_SCALE],
    )

    # 10. ESM3ΔG (training overlap: fine-tuned on MGnify/Rocklin stability data)
    fs_e = sorted(glob.glob(str(PUBLIC / 'esm3dg' / 'mgnify' / 'mg_rocklin_*.csv')))
    de = pd.concat([pd.read_csv(f, usecols=['id', 'pred', 'pred_additive']) for f in fs_e], ignore_index=True).drop_duplicates('id').set_index('id').reindex(ids)
    models['ESM3ΔG'] = dict(
        group='supervised', color=M.color('ESM3ΔG'),
        label_dep=r'ESM3ΔG† ($\mathsf{AB - add}$)',
        label_sc=r'ESM3ΔG† ($\mathsf{AB - add}$)',
        label_pair='ESM3ΔG†\nadd → direct',
        dir=[de['pred'].to_numpy(float)],
        add=[de['pred_additive'].to_numpy(float)],
        dir_s1_for_sc=[de['pred_additive'].to_numpy(float)],
    )

    return models


def eval_measured_epistasis_230(u: pd.DataFrame, models: dict[str, dict], B: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate exact Figure 2e 2-level hierarchy (naive_rho & beyond_rho, overall & dG_add > 0) on n=230 held-out Rocklin doubles."""
    n12 = u['n_mut'].isin([1, 2]).to_numpy()
    idx12 = np.flatnonzero(n12)
    keys = [_parse_mut_key(m, c) for m, c in zip(u['mut'].to_numpy()[idx12], u['code_wt'].astype(str).to_numpy()[idx12])]
    st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
    base = dict(
        mut_key=keys,
        subset_type=st,
        ddG=u['y'].to_numpy(float)[idx12],
        dddG=u['dddG_ML'].to_numpy(float)[idx12],
        dG_wt=u['dG_wt'].to_numpy(float)[idx12],
    )

    # Build E.Table for each model x definition ('deployed', 'self_consistent') x seed
    tables: dict[tuple[str, str], list] = {}
    for mn, cfg in models.items():
        # Deployed: wt=add, comb=dir -> epi = dir_AB - (add_A + add_B)
        tabs_dep = []
        for p_dir, p_add in zip(cfg['dir'], cfg['add']):
            tabs_dep.append(E.Table(dict(base, wt=p_add[idx12], mt=p_dir[idx12], comb=p_dir[idx12]), None, heads=('epi', 'add')))
        tables[(mn, 'deployed')] = tabs_dep

        # Self-consistent: wt=dir_s1_for_sc, comb=dir
        tabs_sc = []
        for s_i, p_dir in enumerate(cfg['dir']):
            p_s1 = cfg['dir_s1_for_sc'][s_i]
            t_sc = E.Table(dict(base, wt=p_s1[idx12], mt=p_dir[idx12], comb=p_dir[idx12]), None, heads=('epi', 'add'))
            tabs_sc.append(t_sc)
        tables[(mn, 'self_consistent')] = tabs_sc

    # Reference table for scaffold resampling & -dG_add floor ceiling
    t0 = tables[('ESM-MSR', 'deployed')][0]
    n_dbl = int(t0.n)
    libs = np.unique(t0.lib)
    n_scaf = len(libs)
    order = np.argsort(t0.lib, kind='stable')
    bounds = np.searchsorted(t0.lib[order], np.r_[libs, libs.max() + 1])

    # Shared scaffold x seed bootstrap draws across ALL models
    rng = np.random.default_rng(42)
    boot_indices = [
        np.concatenate([order[bounds[k]:bounds[k + 1]] for k in rng.integers(0, n_scaf, n_scaf)])
        for _ in range(B)
    ]
    seed_w3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

    # Floor ceiling (-dG_add)
    neg_dg = -t0.x
    sub0 = t0.x > 0.0
    floor_ceil = {
        'naive_rho': _safe_rho(neg_dg, t0.dddG),
        'naive_rho_sub0': _safe_rho(neg_dg[sub0], t0.dddG[sub0]),
        'n_doubles': n_dbl,
        'n_doubles_sub0': int(sub0.sum()),
        'n_scaffolds': n_scaf,
    }
    print(f'[rocklin_epi] Measured epistasis doubles: n={n_dbl} ({int(sub0.sum())} with dG_add>0), {n_scaf} scaffolds | -dG_add floor ceiling naive_rho={floor_ceil["naive_rho"]:.3f}', flush=True)

    rows = []
    for mn in models:
        for defn in ('deployed', 'self_consistent'):
            tabs = tables[(mn, defn)]
            ns = len(tabs)

            def _eval_tab(t):
                p_epi, _ = E.predicted_dddg(t, 'epi')
                nv = E.naive_rho(t, 'epi')
                rm, rp = E.beyond_global(t, 'epi')
                bg = E._rho(rp, rm)
                s0 = t.x > 0.0
                nv0 = _safe_rho(p_epi[s0], t.dddG[s0])
                bg0 = _safe_rho(rp[s0], rm[s0])
                pr = _safe_r(p_epi, t.dddG)
                rmse = float(np.sqrt(np.nanmean((p_epi - t.dddG) ** 2)))
                sign_ag = float(np.nanmean(np.sign(p_epi) == np.sign(t.dddG)))
                return nv, bg, nv0, bg0, pr, rmse, sign_ag

            pt_seeds = np.array([_eval_tab(t) for t in tabs], dtype=float)  # (ns, 7)
            boot_mat = np.empty((B, 4), dtype=float)
            for b_i, b_idx in enumerate(boot_indices):
                vals_s = np.empty((ns, 4), dtype=float)
                for s_i, t in enumerate(tabs):
                    tb = _sub_table(t, b_idx)
                    p_epi_b, _ = E.predicted_dddg(tb, 'epi')
                    rm_b, rp_b = E.beyond_global(tb, 'epi')
                    s0_b = tb.x > 0.0
                    vals_s[s_i, 0] = E.naive_rho(tb, 'epi')
                    vals_s[s_i, 1] = E._rho(rp_b, rm_b)
                    vals_s[s_i, 2] = _safe_rho(p_epi_b[s0_b], tb.dddG[s0_b])
                    vals_s[s_i, 3] = _safe_rho(rp_b[s0_b], rm_b[s0_b])
                boot_mat[b_i] = (seed_w3[b_i] @ vals_s) if ns == 3 else vals_s.mean(axis=0)

            for m_idx, m_name in enumerate(('naive_rho', 'beyond_rho', 'naive_rho_sub0', 'beyond_rho_sub0')):
                lo, hi = ci(boot_mat[:, m_idx])
                rows.append(dict(
                    definition=defn, model=mn, metric=m_name,
                    value=float(np.nanmean(pt_seeds[:, m_idx])),
                    lo=float(lo), hi=float(hi),
                    sd_seeds=seed_sd(pt_seeds[:, m_idx]),
                    pearson_r=float(np.nanmean(pt_seeds[:, 4])) if m_idx == 0 else np.nan,
                    rmse=float(np.nanmean(pt_seeds[:, 5])) if m_idx == 0 else np.nan,
                    sign_agreement=float(np.nanmean(pt_seeds[:, 6])) if m_idx == 0 else np.nan,
                    n_doubles=n_dbl if not m_name.endswith('sub0') else int(sub0.sum()),
                    n_scaffolds=n_scaf, n_seeds=ns, B=B,
                    overlap=(mn in OVERLAP_MODELS),
                ))
    return pd.DataFrame(rows), floor_ceil


def eval_multi_additive_vs_direct(u: pd.DataFrame, models: dict[str, dict], B: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Additive vs. Direct multi-mutant ranking and model-referenced epistasis across all 103,655 held-out variants."""
    y_all = u['y'].to_numpy(float)
    dg_wt_all = u['dG_wt'].to_numpy(float)
    dg_ml_all = u['dG_ML'].to_numpy(float)
    nm_all = u['n_mut'].to_numpy()
    scaf_all = u['code_wt'].astype(str).to_numpy()

    subsets = [
        ('doubles', nm_all == 2),
        ('triples', nm_all == 3),
        ('all_multi', nm_all >= 2),
    ]

    add_dir_rows = []
    modref_rows = []

    for sub_name, mask in subsets:
        idx = np.flatnonzero(mask)
        y = y_all[idx]
        dg_wt = dg_wt_all[idx]
        dg_ml = dg_ml_all[idx]
        code, uniq = pd.factorize(scaf_all[idx])
        code = code.astype(np.int64)
        n_scaf = len(uniq)
        cnt = np.bincount(code, minlength=n_scaf)
        big = cnt >= MIN_SCAFFOLD_VARIANTS
        n_big = int(big.sum())

        rng = np.random.default_rng(101 + len(sub_name))
        counts_w = rng.multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B).astype(float)
        seed_w3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

        print(f'[rocklin_epi] Full-library {sub_name}: n={len(idx):,} ({n_scaf} scaffolds; {n_big} with >=10 variants)', flush=True)

        for mn, cfg in models.items():
            P_dir = [p[idx] for p in cfg['dir']]
            P_add = [p[idx] for p in cfg['add']]
            ns = len(P_dir)
            sw = seed_w3 if ns == 3 else np.ones((B, 1), dtype=float)

            # 1. Within-scaffold Spearman rho (additive vs direct + paired delta & one-sided p)
            V_add = np.column_stack([_scaffold_rho_vec(code, n_scaf, p, y)[big] for p in P_add])
            V_dir = np.column_stack([_scaffold_rho_vec(code, n_scaf, p, y)[big] for p in P_dir])
            pt_add, reps_add = boot_domain_seeds(V_add, B=B, counts=counts_w, seed_weights=sw)
            pt_dir, reps_dir = boot_domain_seeds(V_dir, B=B, counts=counts_w, seed_weights=sw)
            d_reps = reps_dir - reps_add
            d_pt = float(pt_dir - pt_add)
            p_one = float((1 + np.sum(d_reps <= 0.0)) / (len(d_reps) + 1))

            # Pooled raw & Tobit-linked point estimates
            pool_add_raw = float(np.mean([_safe_rho(p, y) for p in P_add]))
            pool_dir_raw = float(np.mean([_safe_rho(p, y) for p in P_dir]))
            if mn in KCAL_MODELS:
                pool_add_lnk = float(np.mean([_safe_rho(linked(p, dg_wt, **TOBIT), y) for p in P_add]))
                pool_dir_lnk = float(np.mean([_safe_rho(linked(p, dg_wt, **TOBIT), y) for p in P_dir]))
            else:
                pool_add_lnk = np.nan
                pool_dir_lnk = np.nan

            for form, val, rps, pr_raw, pr_lnk in (
                ('additive', pt_add, reps_add, pool_add_raw, pool_add_lnk),
                ('epistatic', pt_dir, reps_dir, pool_dir_raw, pool_dir_lnk),
            ):
                lo, hi = ci(rps)
                add_dir_rows.append(dict(
                    subset=sub_name, model=mn, form=form,
                    within_scaf_rho=float(val), lo=float(lo), hi=float(hi),
                    delta_dir_minus_add=d_pt,
                    delta_lo=float(ci(d_reps)[0]), delta_hi=float(ci(d_reps)[1]),
                    p_one_dir_gt_add=p_one,
                    pooled_rho_raw=pr_raw, pooled_rho_tobit=pr_lnk,
                    n_variants=len(idx), n_scaffolds=n_scaf, n_scaffolds_ge10=n_big,
                    n_seeds=ns, B=B, overlap=(mn in OVERLAP_MODELS),
                ))

            # 2. Model-referenced non-additivity: epi_pred = (dir - add) vs (ddG_obs - add)
            # Only meaningful on calibrated kcal/mol models (where ddG_obs - add has consistent units)
            if mn in KCAL_MODELS:
                for reg_name, reg_mask in (('all', np.ones(len(idx), bool)), ('dG_gt0', dg_ml > 0.0)):
                    r_idx = np.flatnonzero(reg_mask)
                    code_r, uniq_r = pd.factorize(scaf_all[idx[r_idx]])
                    code_r = code_r.astype(np.int64)
                    n_sr = len(uniq_r)
                    big_r = np.bincount(code_r, minlength=n_sr) >= MIN_SCAFFOLD_VARIANTS
                    n_br = int(big_r.sum())
                    epi_list = [P_dir[s][r_idx] - P_add[s][r_idx] for s in range(ns)]
                    res_list = [y[r_idx] - P_add[s][r_idx] for s in range(ns)]
                    pool_mr = float(np.mean([_safe_rho(epi_list[s], res_list[s]) for s in range(ns)]))
                    if n_br >= 2 and float(np.nanmax(np.abs(epi_list[0]))) > 1e-12:
                        V_mr = np.column_stack([_scaffold_rho_vec(code_r, n_sr, epi_list[s], res_list[s])[big_r] for s in range(ns)])
                        cnt_mr = np.random.default_rng(77).multinomial(n_br, np.full(n_br, 1.0 / n_br), size=B).astype(float)
                        sw_mr = np.random.default_rng(78).multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0 if ns == 3 else np.ones((B, 1))
                        ws_mr, reps_mr = boot_domain_seeds(V_mr, B=B, counts=cnt_mr, seed_weights=sw_mr)
                        lo_mr, hi_mr = ci(reps_mr)
                    else:
                        ws_mr, lo_mr, hi_mr = np.nan, np.nan, np.nan
                    modref_rows.append(dict(
                        subset=sub_name, regime=reg_name, model=mn,
                        pooled_rho=pool_mr, within_scaf_rho=float(ws_mr), lo=float(lo_mr), hi=float(hi_mr),
                        n_variants=len(r_idx), n_scaffolds_ge10=n_br, n_seeds=ns, B=B,
                        overlap=(mn in OVERLAP_MODELS),
                    ))

    return pd.DataFrame(add_dir_rows), pd.DataFrame(modref_rows)


def make_figure(
    df_230: pd.DataFrame,
    floor_ceil: dict,
    df_multi: pd.DataFrame,
    models: dict[str, dict],
    out_supp: Path,
    out_local: Path,
    B: int,
) -> None:
    """Clean 2x2 publication figure:
      a, b: Figure 2e-style 2-level measured epistasis hierarchy on n = 230 held-out Rocklin doubles
            (naive / raw rho and saturation-subtracted beyond rho; dG_add > 0 dashes; -dG_add ceiling).
      c, d: Figure 1c-style within-scaffold Additive vs. Direct multi-mutant Spearman rho on
            all 24,645 held-out doubles (c) and 79,010 held-out triples (d), with paired p-value brackets.
    """
    model_names = list(models.keys())
    cols_top = [dict(name=mn, cat=models[mn]['group'], color=models[mn]['color'], label=models[mn]['label_dep']) for mn in model_names]
    xs_top, spans_top = style.layout_grouped_columns(cols_top, gap=1.05)

    fig = plt.figure(figsize=(16.8, 12.2), facecolor='white')
    gs_top = fig.add_gridspec(1, 2, left=0.060, right=0.988, top=0.908, bottom=0.575, wspace=0.14)
    gs_bot = fig.add_gridspec(1, 2, left=0.060, right=0.988, top=0.390, bottom=0.105, wspace=0.14)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    # --- Top row (a, b): Figure 2e-style 2-level measured epistasis on n=230 doubles ---
    sub_dep = df_230[df_230['definition'] == 'deployed']
    y_lo = min(-0.22, float(sub_dep['lo'].min()) - 0.06)
    y_hi = max(0.56, float(floor_ceil['naive_rho']) + 0.08, float(sub_dep['hi'].max()) + 0.14)
    short_cats = {'zeroshot': 'Zero-shot', 'transfer': 'Retrained', 'supervised': 'Supervised'}

    for ax_i, (met, ttl) in enumerate((
        ('naive_rho', f'naive / raw ρ (n = {floor_ceil["n_doubles"]} doubles, {floor_ceil["n_scaffolds"]} scaffolds)'),
        ('beyond_rho', f'saturation-subtracted ρ (n = {floor_ceil["n_doubles"]} doubles, {floor_ceil["n_scaffolds"]} scaffolds)'),
    )):
        ax = ax_a if ax_i == 0 else ax_b
        if 'transfer' in spans_top:
            tx0, tx1 = spans_top['transfer']
            ax.axvspan(tx0 - 0.55, tx1 + 0.55, color='#f3f3f3', zorder=0)
        ax.axhline(0.0, color='#444444', lw=0.8, zorder=1)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)

        for x_p, c in zip(xs_top, cols_top):
            r = sub_dep[(sub_dep['model'] == c['name']) & (sub_dep['metric'] == met)].iloc[0]
            r0 = sub_dep[(sub_dep['model'] == c['name']) & (sub_dep['metric'] == f'{met}_sub0')].iloc[0]
            val, lo, hi = float(r['value']), float(r['lo']), float(r['hi'])
            ax.bar(x_p, val, width=0.66, color=c['color'], edgecolor='#222222', lw=0.7, alpha=0.88, zorder=3)
            ax.errorbar(
                x_p, val, yerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                fmt='none', ecolor='#b03a2e', elinewidth=1.15, capsize=2.6, zorder=5,
            )
            # Unsaturated dG_add > 0 horizontal black dash (matching Figure 2e!)
            v0 = float(r0['value'])
            if np.isfinite(v0):
                ax.plot([x_p - 0.36, x_p + 0.36], [v0, v0], color='#111111', lw=2.0, zorder=6)
            y_txt = max(hi, val, 0.0) + 0.018 if val >= 0 else min(lo, val) - 0.018
            va_txt = 'bottom' if val >= 0 else 'top'
            ax.text(x_p, y_txt, f'{val:.2f}', ha='center', va=va_txt, fontsize=8.0, fontweight='semibold', color='#111111', zorder=7)
            if c['name'] in OVERLAP_MODELS:
                ax.plot(x_p, val, marker='o', ms=11.0, mfc='none', mec=style.RING, mew=1.2, ls='none', zorder=8)

        if met == 'naive_rho' and np.isfinite(floor_ceil['naive_rho']):
            ax.axhline(floor_ceil['naive_rho'], color='#c0392b', ls=':', lw=1.4, zorder=4)

        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(xs_top[0] - 0.85, xs_top[-1] + 0.85)
        ax.set_xticks(xs_top)
        ax.set_xticklabels([c['label'] for c in cols_top], rotation=38, ha='right', fontsize=8.0)
        ax.set_title(ttl, fontsize=10.4, fontweight='bold', pad=28)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for cat, (x0, x1) in spans_top.items():
            ax.plot([x0 - 0.4, x1 + 0.4], [1.015, 1.015], transform=ax.get_xaxis_transform(), color='#333333', lw=0.9, clip_on=False)
            ax.text(0.5 * (x0 + x1), 1.028, short_cats[cat], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8.8, fontweight='bold')

    ax_a.set_ylabel("Spearman's ρ (measured δΔΔG)", fontsize=10.5)
    leg_top = [
        Line2D([0], [0], color='#111111', lw=2.0, label=f'ΔG_add > 0 (n = {floor_ceil["n_doubles_sub0"]})'),
        Line2D([0], [0], color='#c0392b', ls=':', lw=1.4, label=f'−ΔG_add floor ({floor_ceil["naive_rho"]:.2f})'),
        Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.2, ls='none', label='training overlap (ESM3ΔG†)'),
    ]
    ax_a.legend(handles=leg_top, loc='upper left', fontsize=8.0, frameon=True, facecolor='white', edgecolor='#cccccc')

    # --- Bottom row (c, d): Figure 1c-style Additive vs Direct on all 24,645 doubles & 79,010 triples ---
    cols_bot = [dict(name=mn, cat=models[mn]['group'], color=models[mn]['color'], label=models[mn]['label_pair']) for mn in model_names]
    xs_bot, spans_bot = style.layout_grouped_columns(cols_bot, gap=1.05)
    w = 0.36

    ymax_bot = float(df_multi[df_multi['subset'].isin(['doubles', 'triples'])]['hi'].max()) + 0.14
    for ax_i, (sub_k, ttl_b) in enumerate((
        ('doubles', 'Held-out Rocklin doubles (n = 24,645; within-scaffold ρ)'),
        ('triples', 'Held-out Rocklin triples (n = 79,010; within-scaffold ρ)'),
    )):
        ax = ax_c if ax_i == 0 else ax_d
        if 'transfer' in spans_bot:
            tx0, tx1 = spans_bot['transfer']
            ax.axvspan(tx0 - 0.55, tx1 + 0.55, color='#f3f3f3', zorder=0)
        ax.axhline(0.0, color='#444444', lw=0.8, zorder=1)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        sub_m = df_multi[df_multi['subset'] == sub_k]

        for x_p, c in zip(xs_bot, cols_bot):
            ra = sub_m[(sub_m['model'] == c['name']) & (sub_m['form'] == 'additive')].iloc[0]
            rd = sub_m[(sub_m['model'] == c['name']) & (sub_m['form'] == 'epistatic')].iloc[0]
            va, loa, hia = float(ra['within_scaf_rho']), float(ra['lo']), float(ra['hi'])
            vd, lod, hid = float(rd['within_scaf_rho']), float(rd['lo']), float(rd['hi'])
            p_one = float(rd['p_one_dir_gt_add'])

            ax.bar(x_p - w / 2, va, width=w, color=c['color'], alpha=0.40, edgecolor=c['color'], lw=1.0, hatch='///', zorder=3)
            ax.errorbar(x_p - w / 2, va, yerr=[[max(0.0, va - loa)], [max(0.0, hia - va)]], fmt='none', ecolor='#b03a2e', elinewidth=1.05, capsize=2.2, zorder=5)
            ax.bar(x_p + w / 2, vd, width=w, color=c['color'], alpha=0.92, edgecolor='#222222', lw=0.8, zorder=3)
            ax.errorbar(x_p + w / 2, vd, yerr=[[max(0.0, vd - lod)], [max(0.0, hid - vd)]], fmt='none', ecolor='#b03a2e', elinewidth=1.05, capsize=2.2, zorder=5)

            ax.text(x_p - w / 2, hia + 0.008, f'{va:.2f}', ha='center', va='bottom', fontsize=7.4, color='#444444', rotation=90)
            ax.text(x_p + w / 2, hid + 0.008, f'{vd:.2f}', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#111111', rotation=90)

            # Bracket with paired one-sided bootstrap p-value (skip ThermoMPNN on triples where direct == additive identically)
            if not (sub_k == 'triples' and c['name'] == 'ThermoMPNN'):
                yb = max(hia, hid) + 0.068
                ax.plot([x_p - w / 2, x_p - w / 2, x_p + w / 2, x_p + w / 2], [yb - 0.008, yb, yb, yb - 0.008], color='#333333', lw=0.9, zorder=6)
                ax.text(x_p, yb + 0.005, fmt_p(p_one, B=B, prefix='p='), ha='center', va='bottom', fontsize=7.2, color='#222222', zorder=7)
            else:
                ax.text(x_p, max(hia, hid) + 0.068, 'add. only', ha='center', va='bottom', fontsize=6.8, color='#666666', style='italic')

        ax.set_ylim(0.0, ymax_bot)
        ax.set_xlim(xs_bot[0] - 0.85, xs_bot[-1] + 0.85)
        ax.set_xticks(xs_bot)
        ax.set_xticklabels([c['label'] for c in cols_bot], rotation=32, ha='right', fontsize=8.0)
        ax.set_title(ttl_b, fontsize=10.4, fontweight='bold', pad=28)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for cat, (x0, x1) in spans_bot.items():
            ax.plot([x0 - 0.4, x1 + 0.4], [1.015, 1.015], transform=ax.get_xaxis_transform(), color='#333333', lw=0.9, clip_on=False)
            ax.text(0.5 * (x0 + x1), 1.028, short_cats[cat], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8.8, fontweight='bold')

    ax_c.set_ylabel("Mean within-scaffold Spearman's ρ", fontsize=10.5)
    leg_bot = [
        Patch(fc='#888888', alpha=0.40, ec='#555555', hatch='///', lw=1.0, label='additive: constituent singles summed'),
        Patch(fc='#444444', alpha=0.92, ec='#222222', lw=0.8, label='epistatic: model scores multi-mutant directly'),
    ]
    ax_c.legend(handles=leg_bot, loc='upper left', fontsize=8.0, frameon=True, facecolor='white', edgecolor='#cccccc')

    fig.canvas.draw()
    for ax_p, letter in ((ax_a, 'a'), (ax_b, 'b'), (ax_c, 'c'), (ax_d, 'd')):
        pos = ax_p.get_position()
        fig.text(pos.x0 - 0.045, pos.y1 + 0.042, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    style.save(fig, out_supp / '_rocklin_epistasis_all_models', close=False)
    style.save(fig, out_local / 'rocklin_epistasis_all_models')

    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_txt = (
        "Supplementary Figure — All-Model Epistasis Evaluation on Held-Out Rocklin de novo Designs\n"
        "=========================================================================================\n\n"
        f"Evaluates all {len(models)} main models with complete multi-mutant and constituent-single predictions on\n"
        "4-part held-out Rocklin de novo designs (including newly completed Rosetta Cartesian ddG direct + constituent singles,\n"
        "scaled by 1/2.94; ESM3dG† flagged with a red ring due to direct training overlap with MGnify/Rocklin stability data).\n\n"
        f"Panels a, b (Figure 2e-style measured epistasis hierarchy, n = {floor_ceil['n_doubles']} doubles across {floor_ceil['n_scaffolds']} scaffolds where\n"
        "both constituent singles were experimentally assayed & uncensored; 3 seeds averaged; B = " + f"{B:,}" + " joint scaffold x seed bootstrap):\n"
        "  - a. Naive / raw pooled Spearman rho between predicted epistasis (deployed multi - single_add) and measured dddG_ML.\n"
        "  - b. Saturation-subtracted pooled Spearman rho (beyond_rho; removing global E[dddG | dG_add] floor trend).\n"
        f"  - Black horizontal dashes: unsaturated subset dG_add > 0 (n = {floor_ceil['n_doubles_sub0']}). Red dotted line: -dG_add floor ceiling ({floor_ceil['naive_rho']:.2f}).\n"
        "  - Note: Pair, line, and cell ANOVA levels from Figure 2e require dense position-pair matrices (>= 20 doubles/pair and\n"
        "    >= 3x3 blocks), which do not exist in Rocklin de novo designs (sparse random combinations: max = 1 double/pair across\n"
        "    the 230 assayed doubles and max = 3 doubles/pair across all 24,645 held-out doubles).\n\n"
        "Panels c, d (Figure 1c-style full-library multi-mutant additive vs direct epistatic scoring across 620 held-out scaffolds;\n"
        "mean within-scaffold Spearman rho on scaffolds with >= 10 variants; paired one-sided scaffold x seed bootstrap p-values\n"
        f"testing H1: rho_direct > rho_additive, B = {B:,}):\n"
        "  - c. Held-out Rocklin doubles (n = 24,645).\n"
        "  - d. Held-out Rocklin triples (n = 79,010). *ThermoMPNN-D predicts pairwise epistasis for doubles only and reduces to\n"
        "    exact additive singles on triples.\n"
    )
    atomic_write_text(ann_dir / '_rocklin_epistasis_all_models.txt', ann_txt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='All-model Rocklin de novo design epistasis analysis (including Rosetta).')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    args = ap.parse_args(argv)

    out_local = results_dir('mgnify') / 'rocklin_epistasis'
    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    out_local.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    print('[rocklin_epi] Loading 4-part held-out Rocklin de novo designs...', flush=True)
    fr = load_mgnify(run='rdenovo', heldout=True)
    u = fr.spine[fr.spine['use']].reset_index(drop=True)
    models = _load_all_rocklin_models(u)
    print(f'[rocklin_epi] Loaded {len(models)} models: {", ".join(models.keys())}', flush=True)

    df_230, floor_ceil = eval_measured_epistasis_230(u, models, B=args.B)
    df_multi, df_modref = eval_multi_additive_vs_direct(u, models, B=args.B)

    atomic_to_csv(df_230, out_local / 'rocklin_epistasis_levels_230.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_multi, out_local / 'rocklin_multi_additive_vs_direct.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_modref, out_local / 'rocklin_model_referenced_epistasis.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_230, src_dir / '_rocklin_epistasis_all_models_sourcedata.csv', index=False, float_format='%.5f')

    make_figure(df_230, floor_ceil, df_multi, models, out_supp, out_local, B=args.B)

    print('\n=== 1. Measured Epistasis on Held-Out Rocklin Doubles (n=230, 178 scaffolds) — Deployed ===')
    piv = df_230[df_230['definition'] == 'deployed'].pivot(index='model', columns='metric', values='value').reindex(list(models.keys()))
    print(piv[['naive_rho', 'beyond_rho', 'naive_rho_sub0', 'beyond_rho_sub0']].to_string(float_format=lambda x: f'{x:.4f}'))

    print('\n=== 2. Measured Epistasis (n=230) — Self-Consistent (Dual_AB - Dual_add / SPURS epi head) ===')
    piv_sc = df_230[df_230['definition'] == 'self_consistent'].pivot(index='model', columns='metric', values='value').reindex(list(models.keys()))
    print(piv_sc[['naive_rho', 'beyond_rho', 'naive_rho_sub0', 'beyond_rho_sub0']].to_string(float_format=lambda x: f'{x:.4f}'))

    print('\n=== 3. Full-Library Multi-Mutant Additive vs. Direct (Within-Scaffold & Pooled) ===')
    for sub_k in ('doubles', 'triples', 'all_multi'):
        print(f'\n--- {sub_k} ---')
        s = df_multi[df_multi['subset'] == sub_k]
        rows_p = []
        for mn in models:
            ra = s[(s['model'] == mn) & (s['form'] == 'additive')].iloc[0]
            rd = s[(s['model'] == mn) & (s['form'] == 'epistatic')].iloc[0]
            rows_p.append(dict(
                model=mn,
                ws_add=ra['within_scaf_rho'], ws_dir=rd['within_scaf_rho'], delta_ws=rd['delta_dir_minus_add'], p_one=rd['p_one_dir_gt_add'],
                pool_add_raw=ra['pooled_rho_raw'], pool_dir_raw=rd['pooled_rho_raw'],
                pool_add_tobit=ra['pooled_rho_tobit'], pool_dir_tobit=rd['pooled_rho_tobit'],
            ))
        print(pd.DataFrame(rows_p).to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print('\n=== 4. Model-Referenced Epistasis: rho(direct - add, ddG_obs - add) (dG_ML > 0) ===')
    print(df_modref[df_modref['regime'] == 'dG_gt0'][['subset', 'model', 'pooled_rho', 'within_scaf_rho', 'lo', 'hi']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    # Also print Rosetta overall held-out Rocklin pooled (raw + Tobit-linked) and per-scaffold rho for reference
    dr_y = u['y'].to_numpy(float)
    dr_dg = u['dG_wt'].to_numpy(float)
    ros_dir = models['Rosetta']['dir'][0]
    code_all, uniq_all = pd.factorize(u['code_wt'].astype(str))
    big_all = np.bincount(code_all, minlength=len(uniq_all)) >= MIN_SCAFFOLD_VARIANTS
    ros_ps = float(np.nanmean(_scaffold_rho_vec(code_all.astype(np.int64), len(uniq_all), ros_dir, dr_y)[big_all]))
    print(f'\n[Rosetta Rocklin Overall (n={len(dr_y):,}, {len(uniq_all)} scaffolds)] pooled raw rho={_safe_rho(ros_dir, dr_y):.4f} | pooled Tobit-linked rho={_safe_rho(linked(ros_dir, dr_dg, **TOBIT), dr_y):.4f} | per-scaffold rho={ros_ps:.4f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

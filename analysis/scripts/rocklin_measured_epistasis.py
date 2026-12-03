#!/usr/bin/env python3
"""Directly measured epistasis on held-out Rocklin de novo double mutants (all 9 clean models).

Companion third epistasis figure matching Figure 2e (left panel) and MGnify Panel b:
evaluates predicted epistasis against directly measured δΔΔG_ML = ΔΔG_AB - ΔΔG_A - ΔΔG_B
on all 4-part held-out Rocklin de novo double mutants whose constituent singles are
experimentally measured (n = 261 across 202 scaffolds), with:
  - Solid bars: pooled Spearman's ρ across all measured epistasis doubles (Tobit-linked
    observed scale h(ΔG_wt + ΔΔG_AB) - h(ΔG_wt + ΔΔG_A) - h(ΔG_wt + ΔΔG_B) for calibrated
    kcal/mol models; raw log-odds difference for uncalibrated zero-shot models).
  - Black horizontal dashes: unsaturated subset ΔG_add > 0 (n = 177).
  - Red dotted horizontal line: -ΔG_add global floor-saturation ceiling baseline.
  - Red whiskers: 95% joint [scaffold x seed] bootstrap CIs; p-values test paired
    one-sided H1: ρ(ESM-MSR) > ρ(model).

Exports:
  - analysis/results/05_mgnify/rocklin_epistasis/rocklin_measured_epistasis.csv
  - analysis/results/05_mgnify/rocklin_epistasis/rocklin_measured_epistasis.{png,pdf}
  - analysis/results/00_supplementary_figs/_rocklin_measured_epistasis.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_rocklin_measured_epistasis.txt
  - analysis/results/00_supplementary_figs/source_data/_rocklin_measured_epistasis_sourcedata.csv

Usage:
    PYTHONPATH=src:analysis python analysis/scripts/rocklin_measured_epistasis.py --fast
"""
from __future__ import annotations

import argparse
import glob
import os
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
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis.boot import ci  # noqa: E402
from msr_analysis.mgnify import RUNS, load_mgnify  # noqa: E402
from msr_analysis.paths import ESM3_ZS_CATALOG, MSR_ROOT, PUBLIC, atomic_to_csv, atomic_write_text, results_dir  # noqa: E402
from msr_analysis.stats import fmt_p  # noqa: E402
from msr_analysis.tobit import TOBIT, linked  # noqa: E402

KCAL_MODELS = frozenset({'ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG'})
OVERLAP_MODELS = frozenset({'ESM3ΔG'})
ROSETTA_SCALE = 1.0 / 2.94


def _safe_rho(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(spearmanr(x[m], y[m])[0])


def _fmt_p_floor(p: float, B: int) -> str:
    if np.isfinite(p) and p <= (1.0 / (B + 1)) + 5e-6:
        return fmt_p(1.0 / (B + 1), B=B, prefix='p=')
    return fmt_p(p, B=B, prefix='p=')


def _read_chunks_filtered(base_dir: Path, cols: list[str], keep_ids: set[str]) -> pd.DataFrame:
    fs = sorted(glob.glob(str(base_dir / 'chunk_*.csv.gz')))
    if not fs:
        raise FileNotFoundError(f'No chunk_*.csv.gz under {base_dir}')
    parts = []
    for f in fs:
        d = pd.read_csv(f, usecols=['id'] + cols, low_memory=False)
        d = d[d['id'].isin(keep_ids)]
        if len(d):
            parts.append(d)
    return pd.concat(parts, ignore_index=True).drop_duplicates('id').set_index('id')


def _load_rocklin_epi_models(ue: pd.DataFrame) -> dict[str, dict]:
    """Load all 9 clean models (+ ESM3ΔG for CSV) on held-out Rocklin measured-epistasis doubles."""
    epi_ids = ue['id'].to_numpy()
    epi_dg_wt = ue['dG_wt'].to_numpy(float)
    codes = ue['code_wt'].astype(str).tolist()
    muts = ue['mut'].astype(str).tolist()
    k0 = [f'{c}_{m.split(":")[0]}' for c, m in zip(codes, muts)]
    k1 = [f'{c}_{m.split(":")[1]}' for c, m in zip(codes, muts)]
    keep_dbl = set(epi_ids)
    keep_all = keep_dbl | set(k0) | set(k1)
    models: dict[str, dict] = {}

    def _tobit_epi_from_map(df_idx: pd.DataFrame, col_dir: str, col_single: str) -> np.ndarray:
        comb = df_idx.reindex(epi_ids)[col_dir].to_numpy(float)
        s_map = df_idx[col_single].to_dict()
        sa = np.array([s_map.get(k, np.nan) for k in k0], dtype=float)
        sb = np.array([s_map.get(k, np.nan) for k in k1], dtype=float)
        return linked(comb, epi_dg_wt, **TOBIT) - linked(sa, epi_dg_wt, **TOBIT) - linked(sb, epi_dg_wt, **TOBIT)

    # 1. ProSST (WT-view additive -> Dual-view)
    dp = _read_chunks_filtered(PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'mgnify' / 'rocklin_denovo', ['wt_pred', 'comb_pred'], keep_dbl).reindex(epi_ids)
    p_epi = dp['comb_pred'].to_numpy(float) - dp['wt_pred'].to_numpy(float)
    models['ProSST'] = dict(
        group='zeroshot', color=M.color('ProSST'),
        label_pair='ProSST\nWT → Dual',
        epi_raw=[p_epi], epi_eval=[p_epi],
    )

    # 2. ProteinMPNN (3 replicate seeds: One-shot -> Two-shot)
    pm_epi = []
    for dn in ('proteinmpnn', 'proteinmpnn_s1', 'proteinmpnn_s2'):
        pdir = RUNS / 'baselines' / dn / 'mgnify' / 'rocklin_denovo'
        if pdir.is_dir():
            dm = _read_chunks_filtered(pdir, ['mpnn_score', 'mpnn_score_additive'], keep_dbl).reindex(epi_ids)
            pm_epi.append(dm['mpnn_score'].to_numpy(float) - dm['mpnn_score_additive'].to_numpy(float))
    models['ProteinMPNN'] = dict(
        group='zeroshot', color=M.color('ProteinMPNN'),
        label_pair='ProteinMPNN\nOne-shot → Two-shot',
        epi_raw=pm_epi, epi_eval=pm_epi,
    )

    # 3. ESM3-small-open (independent -> marginal)
    d_ind = pd.read_csv(ESM3_ZS_CATALOG / 'independent' / 'mgnify' / 'predictions.csv.gz', usecols=['uid', 'wt_lora_pred'], low_memory=False)
    d_ind = d_ind[d_ind['uid'].isin(keep_dbl)].drop_duplicates('uid').set_index('uid').reindex(epi_ids)
    d_mar = pd.read_csv(ESM3_ZS_CATALOG / 'marginal' / 'mgnify' / 'predictions.csv.gz', usecols=['uid', 'wt_lora_pred'], low_memory=False)
    d_mar = d_mar[d_mar['uid'].isin(keep_dbl)].drop_duplicates('uid').set_index('uid').reindex(epi_ids)
    e_epi = d_mar['wt_lora_pred'].to_numpy(float) - d_ind['wt_lora_pred'].to_numpy(float)
    models['ESM3-small-open'] = dict(
        group='zeroshot', color=M.color('ESM3-small-open'),
        label_pair='ESM3-small-open\nIndep. → Marginal',
        epi_raw=[e_epi], epi_eval=[e_epi],
    )

    # 4. ESM-MSR (3 seeds: WT-view -> Dual-view; Tobit-linked observed epistasis)
    msr_raw, msr_tob = [], []
    for s in (1, 2, 3):
        df_s = pd.read_csv(
            RUNS / 'FINAL_p0' / f's{s}' / 'rdenovo' / 'predictions.csv.gz',
            usecols=['uid', 'combined_pred', 'wt_lora_pred', 'wt_lora_pred_additive'],
            low_memory=False,
        )
        df_s = df_s[df_s['uid'].isin(keep_all)].drop_duplicates('uid').set_index('uid')
        sub = df_s.reindex(epi_ids)
        pa_ = sub['wt_lora_pred_additive'].fillna(sub['wt_lora_pred']).to_numpy(float)
        msr_raw.append(sub['combined_pred'].to_numpy(float) - pa_)
        msr_tob.append(_tobit_epi_from_map(df_s, 'combined_pred', 'wt_lora_pred'))
    models['ESM-MSR'] = dict(
        group='transfer', color=M.color('ESM-MSR'),
        label_pair='ESM-MSR\nWT → Dual',
        epi_raw=msr_raw, epi_eval=msr_tob,
    )

    # 5. Mutate Everything (3 seeds: Stage 1 summed singles -> Stage 2 direct)
    me_raw, me_tob = [], []
    for s in (1, 2, 3):
        d2 = pd.read_csv(RUNS / 'baselines' / f'me_st2_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        s2 = pd.Series(d2['scores'].to_numpy(float), index=(d2['pdb_id'].astype(str) + '_' + d2['mut_info'].astype(str)))
        s2 = s2[~s2.index.duplicated()]
        comb = s2.reindex(epi_ids).to_numpy(float)

        d1 = pd.read_csv(RUNS / 'baselines' / f'me_st1_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        m1_map = dict(zip(d1['pdb_id'].astype(str) + '_' + d1['mut_info'].astype(str), d1['scores'].to_numpy(float)))
        sa = np.array([m1_map.get(k, np.nan) for k in k0], dtype=float)
        sb = np.array([m1_map.get(k, np.nan) for k in k1], dtype=float)
        me_raw.append(comb - (sa + sb))
        me_tob.append(linked(comb, epi_dg_wt, **TOBIT) - linked(sa, epi_dg_wt, **TOBIT) - linked(sb, epi_dg_wt, **TOBIT))
    models['Mutate Everything'] = dict(
        group='transfer', color=M.color('MutateEverything'),
        label_pair='Mutate Everything\nSt1 → St2',
        epi_raw=me_raw, epi_eval=me_tob,
    )

    # 6. ThermoMPNN (3 seeds)
    tm_raw, tm_tob = [], []
    for s in (1, 2, 3):
        dt = _read_chunks_filtered(RUNS / 'baselines' / f'thermompnn_s{s}' / 'mgnify' / 'rocklin_denovo', ['pred_combined', 'pred_single_additive'], keep_all)
        sub = dt.reindex(epi_ids)
        tm_raw.append(sub['pred_combined'].to_numpy(float) - sub['pred_single_additive'].to_numpy(float))
        tm_tob.append(_tobit_epi_from_map(dt, 'pred_combined', 'pred_single_additive'))
    models['ThermoMPNN'] = dict(
        group='transfer', color=M.color('ThermoMPNN'),
        label_pair='ThermoMPNN\n1 → -D',
        epi_raw=tm_raw, epi_eval=tm_tob,
    )

    # 7. SPURS (3 seeds)
    sp_raw, sp_tob = [], []
    for s in (1, 2, 3):
        ds = _read_chunks_filtered(RUNS / 'baselines' / f'spurs_unfrozen_s{s}' / 'mgnify' / 'rocklin_denovo', ['SPURS_multi', 'SPURS_single_additive'], keep_all)
        sub = ds.reindex(epi_ids)
        sp_raw.append(sub['SPURS_multi'].to_numpy(float) - sub['SPURS_single_additive'].to_numpy(float))
        sp_tob.append(_tobit_epi_from_map(ds, 'SPURS_multi', 'SPURS_single_additive'))
    models['SPURS'] = dict(
        group='transfer', color=M.color('SPURS'),
        label_pair='SPURS\nsingle → -multi',
        epi_raw=sp_raw, epi_eval=sp_tob,
    )

    # 8. GeoDDG-3D
    fs_g = sorted(glob.glob(str(PUBLIC / 'geoddg' / 'mgnify' / 'mg_rocklin_*.csv')))
    dg = pd.concat([pd.read_csv(f, usecols=['id', 'pred', 'pred_additive']) for f in fs_g], ignore_index=True)
    dg = dg[dg['id'].isin(keep_all)].drop_duplicates('id').set_index('id')
    sub_g = dg.reindex(epi_ids)
    models['GeoDDG-3D'] = dict(
        group='supervised', color=M.color('GeoDDG-3D'),
        label_pair='GeoDDG-3D\nadd → direct',
        epi_raw=[sub_g['pred'].to_numpy(float) - sub_g['pred_additive'].to_numpy(float)],
        epi_eval=[_tobit_epi_from_map(dg, 'pred', 'pred')],
    )

    # 9. Rosetta (3 iterations, scaled by 1/2.94)
    ros_f = MSR_ROOT / 'rosetta_rocklin_results' / 'rosetta_rocklin.csv'
    hdr = pd.read_csv(ros_f, nrows=0).columns
    dir_cols = [c for c in ('pred_1', 'pred_2', 'pred_3') if c in hdr]
    add_cols = [c for c in ('pred_additive_1', 'pred_additive_2', 'pred_additive_3') if c in hdr]
    if len(dir_cols) == 3 and len(add_cols) == 3:
        dr = pd.read_csv(ros_f, usecols=['uid'] + dir_cols + add_cols, low_memory=False)
        dr = dr[dr['uid'].isin(keep_all)].drop_duplicates('uid').set_index('uid')
        ros_raw, ros_tob = [], []
        for cd, ca in zip(dir_cols, add_cols):
            sub_r = dr.reindex(epi_ids)
            comb = sub_r[cd].to_numpy(float) * ROSETTA_SCALE
            add_s = sub_r[ca].to_numpy(float) * ROSETTA_SCALE
            s_map = (dr[cd] * ROSETTA_SCALE).to_dict()
            sa = np.array([s_map.get(k, np.nan) for k in k0], dtype=float)
            sb = np.array([s_map.get(k, np.nan) for k in k1], dtype=float)
            ros_raw.append(comb - add_s)
            ros_tob.append(linked(comb, epi_dg_wt, **TOBIT) - linked(sa, epi_dg_wt, **TOBIT) - linked(sb, epi_dg_wt, **TOBIT))
    else:
        dr = pd.read_csv(ros_f, usecols=['uid', 'pred', 'pred_additive'], low_memory=False)
        dr = dr[dr['uid'].isin(keep_all)].drop_duplicates('uid').set_index('uid')
        sub_r = dr.reindex(epi_ids)
        comb = sub_r['pred'].to_numpy(float) * ROSETTA_SCALE
        add_s = sub_r['pred_additive'].to_numpy(float) * ROSETTA_SCALE
        s_map = (dr['pred'] * ROSETTA_SCALE).to_dict()
        sa = np.array([s_map.get(k, np.nan) for k in k0], dtype=float)
        sb = np.array([s_map.get(k, np.nan) for k in k1], dtype=float)
        ros_raw = [comb - add_s]
        ros_tob = [linked(comb, epi_dg_wt, **TOBIT) - linked(sa, epi_dg_wt, **TOBIT) - linked(sb, epi_dg_wt, **TOBIT)]
    models['Rosetta'] = dict(
        group='supervised', color=M.color('Rosetta'),
        label_pair='Rosetta\nadd → sim.',
        epi_raw=ros_raw, epi_eval=ros_tob,
    )

    # 10. ESM3ΔG (CSV only; training overlap)
    fs_e = sorted(glob.glob(str(PUBLIC / 'esm3dg' / 'mgnify' / 'mg_rocklin_*.csv')))
    de = pd.concat([pd.read_csv(f, usecols=['id', 'pred', 'pred_additive']) for f in fs_e], ignore_index=True)
    de = de[de['id'].isin(keep_all)].drop_duplicates('id').set_index('id')
    sub_e = de.reindex(epi_ids)
    models['ESM3ΔG'] = dict(
        group='supervised', color=M.color('ESM3ΔG'),
        label_pair='ESM3ΔG*\nadd → direct',
        epi_raw=[sub_e['pred'].to_numpy(float) - sub_e['pred_additive'].to_numpy(float)],
        epi_eval=[_tobit_epi_from_map(de, 'pred', 'pred')],
    )
    return models


def eval_rocklin_measured_epistasis(ue: pd.DataFrame, models: dict[str, dict], B: int) -> pd.DataFrame:
    ye = ue['dddG_ML'].to_numpy(float)
    dg_add = ue['dG_ML'].to_numpy(float) - ye
    gt0 = dg_add > 0.0
    scaf, uniq = pd.factorize(ue['code_wt'].astype(str).to_numpy())
    n_scaf = len(uniq)
    rows_of = [np.flatnonzero(scaf == g) for g in range(n_scaf)]

    rng = np.random.default_rng(404)
    boot_rows = [np.concatenate([rows_of[p] for p in rng.integers(0, n_scaf, size=n_scaf)]) for _ in range(B)]
    sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

    neg_dg_add_rho = float(_safe_rho(-dg_add, ye))
    neg_dg_add_rho_gt0 = float(_safe_rho(-dg_add[gt0], ye[gt0]))

    reps_by_model: dict[str, np.ndarray] = {}
    pts_by_model: dict[str, float] = {}
    raw_by_model: dict[str, float] = {}
    gt0_by_model: dict[str, float] = {}
    cov_by_model: dict[str, int] = {}

    for mn, cfg in models.items():
        P_eval = cfg['epi_eval']
        P_raw = cfg['epi_raw']
        ns = len(P_eval)
        # Fallback to raw if constituent single predictions were missing from a model's file
        n_fin = int(np.isfinite(P_eval[0]).sum())
        use_P = P_eval if n_fin >= 0.9 * len(ye) else P_raw
        cov_by_model[mn] = int(np.isfinite(use_P[0]).sum())
        pts_by_model[mn] = float(np.mean([_safe_rho(p, ye) for p in use_P]))
        raw_by_model[mn] = float(np.mean([_safe_rho(p, ye) for p in P_raw]))
        gt0_by_model[mn] = float(np.mean([_safe_rho(p[gt0], ye[gt0]) for p in use_P]))

        r_b = np.empty((B, ns), dtype=float)
        for s_i, p in enumerate(use_P):
            for b, bi in enumerate(boot_rows):
                r_b[b, s_i] = _safe_rho(p[bi], ye[bi])
        reps_by_model[mn] = (r_b * sw3).sum(axis=1) if ns == 3 else r_b[:, 0]

    msr_reps = reps_by_model['ESM-MSR']
    rows = []
    for mn, cfg in models.items():
        reps = reps_by_model[mn]
        lo, hi = ci(reps)
        p_gt0 = float((1 + np.sum(reps <= 0.0)) / (B + 1))
        if mn == 'ESM-MSR':
            p_vs = np.nan
            d_vs = 0.0
        else:
            diff = msr_reps - reps
            p_vs = float((1 + np.sum(diff <= 0.0)) / (B + 1))
            d_vs = float(pts_by_model['ESM-MSR'] - pts_by_model[mn])
        rows.append(dict(
            subset='measured_epistasis', model=mn,
            scale='tobit_linked' if mn in KCAL_MODELS else 'raw_logodds',
            epi_rho=pts_by_model[mn], lo=float(lo), hi=float(hi),
            p_one_gt0=p_gt0,
            delta_msr_minus_model=d_vs,
            p_one_msr_gt_model=p_vs,
            epi_rho_raw_latent=raw_by_model[mn],
            epi_rho_dg_add_gt0=gt0_by_model[mn],
            neg_dg_add_rho=neg_dg_add_rho,
            neg_dg_add_rho_gt0=neg_dg_add_rho_gt0,
            n_doubles=len(ye), n_scaffolds=n_scaf, n_doubles_dg_add_gt0=int(gt0.sum()),
            n_scored=cov_by_model[mn],
            n_seeds=len(cfg['epi_eval']), B=B, overlap=(mn in OVERLAP_MODELS),
        ))
    return pd.DataFrame(rows)


def make_figure(
    df_epi: pd.DataFrame,
    models: dict[str, dict],
    out_supp: Path,
    out_local: Path,
    B: int,
) -> None:
    """Clean standalone publication figure (no embedded title/caption):
    Held-out Rocklin de novo measured epistasis (n = 261) with ΔG_add > 0 dashes and -ΔG_add ceiling.
    """
    plot_models = [mn for mn in models if mn not in OVERLAP_MODELS]
    cols = [dict(name=mn, cat=models[mn]['group'], color=models[mn]['color'], label=models[mn]['label_pair']) for mn in plot_models]
    xs, spans = style.layout_grouped_columns(cols, gap=1.05)
    w_single = 0.58
    dash_hw = 0.40
    short_cats = {'zeroshot': 'Zero-shot', 'transfer': 'Retrained', 'supervised': 'Supervised'}

    fig, ax = plt.subplots(figsize=(9.6, 5.1), facecolor='white')
    df_b = df_epi[df_epi['model'].isin(plot_models)]
    neg_dg_val = float(df_b['neg_dg_add_rho'].iloc[0])
    sub0_vals = df_b['epi_rho_dg_add_gt0'].to_numpy(float)

    ylo = min(-0.18, float(df_b['lo'].min()) - 0.04, float(np.nanmin(sub0_vals)) - 0.04)
    yhi = max(float(df_b['hi'].max()) + 0.12, neg_dg_val + 0.14)

    if 'transfer' in spans:
        tx0, tx1 = spans['transfer']
        ax.axvspan(tx0 - 0.55, tx1 + 0.55, color='#f3f3f3', zorder=0)
    ax.axhline(0.0, color='#444444', lw=0.9, zorder=2)
    ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    ax.axhline(neg_dg_val, color='#c0392b', ls=':', lw=1.8, zorder=2.6)

    for x_p, c in zip(xs, cols):
        rb = df_b[df_b['model'] == c['name']].iloc[0]
        v, lo, hi = float(rb['epi_rho']), float(rb['lo']), float(rb['hi'])
        v_gt0 = float(rb['epi_rho_dg_add_gt0'])
        p_vs = float(rb['p_one_msr_gt_model']) if np.isfinite(rb['p_one_msr_gt_model']) else np.nan
        if np.isfinite(v_gt0):
            ax.plot([x_p - dash_hw, x_p + dash_hw], [v_gt0, v_gt0], color='#111111', lw=2.2, zorder=2.2, solid_capstyle='butt')
        ax.bar(x_p, v, width=w_single, color=c['color'], alpha=0.88, edgecolor='#222222', lw=0.85, zorder=3)
        ax.errorbar(x_p, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], fmt='none', ecolor='#b03a2e', elinewidth=1.1, capsize=2.5, zorder=5)

        lbl_y = max(hi, v, v_gt0 if np.isfinite(v_gt0) else 0.0, 0.0) + 0.018
        ax.text(x_p, lbl_y, f'{v:+.2f}', ha='center', va='bottom', fontsize=8.1, fontweight='bold', color='#111111', zorder=6)
        if c['name'] != 'ESM-MSR' and np.isfinite(p_vs):
            ax.text(x_p, lbl_y + 0.048, _fmt_p_floor(p_vs, B=B), ha='center', va='bottom', fontsize=7.1, color='#444444', zorder=6)
        elif c['name'] == 'ESM-MSR':
            ax.text(x_p, lbl_y + 0.048, 'ref.', ha='center', va='bottom', fontsize=7.1, color='#444444', style='italic', zorder=6)

    for cat, (x0, x1) in spans.items():
        ax.plot([x0 - 0.4, x1 + 0.4], [1.03, 1.03], transform=ax.get_xaxis_transform(), color='#333333', lw=0.9, clip_on=False)
        ax.text(0.5 * (x0 + x1), 1.052, short_cats[cat], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=9.2, fontweight='bold')

    ax.set_ylim(ylo, yhi)
    ax.set_xlim(xs[0] - 0.85, xs[-1] + 0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels([c['label'] for c in cols], rotation=32, ha='right', fontsize=8.4)
    ax.set_ylabel("Epistasis Spearman's ρ (vs. δΔΔG)", fontsize=10.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    n_epi = int(df_b['n_doubles'].iloc[0])
    n_epi_sc = int(df_b['n_scaffolds'].iloc[0])
    n_epi_gt0 = int(df_b['n_doubles_dg_add_gt0'].iloc[0])
    ax.text(
        0.985, 0.955, f'Measured epistasis (n = {n_epi:,})',
        transform=ax.transAxes, ha='right', va='top',
        fontsize=8.8, fontweight='semibold', color='#222222',
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#cccccc', lw=0.8, alpha=0.92),
        zorder=8,
    )
    leg_handles = [
        Line2D([0], [0], color='#111111', lw=2.2, label=rf'$\Delta G_{{\mathrm{{add}}}} > 0$ (n = {n_epi_gt0:,})'),
        Line2D([0], [0], color='#c0392b', ls=':', lw=1.8, label=rf'$-\Delta G_{{\mathrm{{add}}}}$ ({neg_dg_val:.2f})'),
    ]
    ax.legend(handles=leg_handles, loc='upper left', fontsize=8.3, frameon=True, facecolor='white', edgecolor='#cccccc')

    fig.subplots_adjust(left=0.095, right=0.980, top=0.885, bottom=0.245)
    style.save(fig, out_supp / '_rocklin_measured_epistasis', close=False)
    style.save(fig, out_local / 'rocklin_measured_epistasis')

    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_txt = (
        "Supplementary Figure — Directly Measured Epistasis on Held-Out Rocklin de novo Double Mutants\n"
        "=============================================================================================\n\n"
        f"Evaluates all {len(plot_models)} clean main models in canonical roster order on all 4-part held-out Rocklin de novo\n"
        f"double mutants with both constituent single mutants experimentally measured (n = {n_epi:,} doubles across {n_epi_sc:,}\n"
        "scaffolds; ESM3ΔG is omitted from the figure due to direct training overlap with MGnify/Rocklin stability data\n"
        "and retained in CSV outputs).\n\n"
        "Metric & overlays (matching Main-Text Figure 2e left panel and _mgnify_epistasis_all_models Panel b):\n"
        "  - Solid bars: pooled Spearman's ρ of predicted epistasis against measured δΔΔG_ML = ΔΔG_AB - ΔΔG_A - ΔΔG_B,\n"
        "    evaluated on the Tobit-linked observed scale h(ΔG_wt + ΔΔG_AB) - h(ΔG_wt + ΔΔG_A) - h(ΔG_wt + ΔΔG_B) for\n"
        "    calibrated kcal/mol models (ESM-MSR, Mutate Everything, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta) and raw\n"
        "    log-odds difference for uncalibrated zero-shot models (ProSST, ProteinMPNN, ESM3-small-open).\n"
        f"  - Black horizontal dashes: unsaturated subset ΔG_add > 0 (n = {n_epi_gt0:,} doubles).\n"
        f"  - Red dotted horizontal line: -ΔG_add global assay-floor baseline (ρ = {neg_dg_val:.3f}).\n"
        f"  - Error bars: 95% joint scaffold x seed bootstrap CIs (B = {B:,}); p-values above non-reference bars test\n"
        "    paired one-sided H1: ρ(ESM-MSR) > ρ(model).\n"
    )
    atomic_write_text(ann_dir / '_rocklin_measured_epistasis.txt', ann_txt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='All-model Rocklin de novo directly measured epistasis figure.')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default: 100 draft).')
    ap.add_argument('--fast', action='store_true', help='Draft mode (B = 100).')
    args = ap.parse_args(argv)
    B = 100 if args.fast else int(args.B)

    out_local = results_dir('mgnify') / 'rocklin_epistasis'
    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    out_local.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    print('[rocklin_epi_meas] Loading 4-part held-out Rocklin measured-epistasis doubles (both singles uncensored)...', flush=True)
    fr = load_mgnify(run='rdenovo', heldout=True)
    sp = fr.spine
    s1_unc = set(sp.loc[(sp['n_mut'] == 1) & sp['use'], 'id'].astype(str))
    u0 = sp[sp['use'] & (sp['n_mut'] == 2) & np.isfinite(sp['dddG_ML'])].copy()
    k0 = [f'{c}_{str(m).split(":")[0]}' for c, m in zip(u0['code_wt'], u0['mut'])]
    k1 = [f'{c}_{str(m).split(":")[1]}' for c, m in zip(u0['code_wt'], u0['mut'])]
    both_unc = np.array([(a in s1_unc) and (b in s1_unc) for a, b in zip(k0, k1)], dtype=bool)
    ue = u0[both_unc].reset_index(drop=True)
    print(f'[rocklin_epi_meas] n={len(ue)} doubles across {ue["code_wt"].nunique()} scaffolds (B={B})', flush=True)

    models = _load_rocklin_epi_models(ue)
    df_epi = eval_rocklin_measured_epistasis(ue, models, B=B)

    atomic_to_csv(df_epi, out_local / 'rocklin_measured_epistasis.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_epi[~df_epi['overlap']], src_dir / '_rocklin_measured_epistasis_sourcedata.csv', index=False, float_format='%.5f')
    make_figure(df_epi, models, out_supp, out_local, B=B)

    print('\n=== Rocklin Directly Measured Epistasis (n = %d) ===' % len(ue))
    print(df_epi[['model', 'scale', 'epi_rho', 'lo', 'hi', 'epi_rho_dg_add_gt0', 'epi_rho_raw_latent', 'p_one_gt0', 'p_one_msr_gt_model']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

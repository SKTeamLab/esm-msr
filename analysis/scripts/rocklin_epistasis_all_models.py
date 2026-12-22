#!/usr/bin/env python3
"""Evaluate additive vs. direct multi-mutant ranking on held-out Rocklin de novo designs.

Compares additive scoring (sum of constituent single-mutant predictions) against direct
multi-mutant scoring across all 9 clean main models (plus ESM3ΔG in CSVs, flagged for training
overlap and omitted from the figure) on 4-part held-out Rocklin de novo designs:
  - Panel a: Held-out Rocklin doubles (n = 24,645 across 620 scaffolds)
  - Panel b: Held-out Rocklin triples (n = 79,010 across 619 scaffolds)

Exports:
  - analysis/results/05_mgnify/rocklin_epistasis/rocklin_multi_additive_vs_direct.csv
  - analysis/results/05_mgnify/rocklin_epistasis/rocklin_epistasis_all_models.{png,pdf}
  - analysis/results/00_supplementary_figs/_rocklin_epistasis_all_models.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_rocklin_epistasis_all_models.txt
  - analysis/results/00_supplementary_figs/source_data/_rocklin_epistasis_all_models_sourcedata.csv

Usage:
    MSR_DATA_DIR=repo/data PYTHONPATH=src:analysis python analysis/scripts/rocklin_epistasis_all_models.py --B 1000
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
from matplotlib.patches import Patch
from scipy.stats import spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.mgnify import RUNS, load_mgnify
from msr_analysis.paths import ESM3_ZS_CATALOG, MSR_ROOT, PUBLIC, atomic_to_csv, atomic_write_text, resolve_family_dir, results_dir
from msr_analysis.stats import boot_domain_seeds, fmt_p
from msr_analysis.tobit import TOBIT, linked

MIN_SCAFFOLD_VARIANTS = 10
KCAL_MODELS = frozenset({'ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG'})
OVERLAP_MODELS = frozenset({'ESM3ΔG'})
ROSETTA_SCALE = 1.0 / 2.94


def _safe_rho(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(spearmanr(x[m], y[m])[0])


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
    """Load all main models on held-out Rocklin designs (aligned to u['id']) in canonical order."""
    ids = u['id'].to_numpy()
    codes = u['code'].astype(str).to_numpy()
    muts = u['mut'].astype(str).to_numpy()
    models: dict[str, dict] = {}

    # 1. ProSST (WT-view additive -> Dual-view multi)
    dp = _read_chunks_cols(
        PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'mgnify' / 'rocklin_denovo',
        ['wt_pred', 'comb_pred'],
        ids,
    )
    models['ProSST'] = dict(
        group='zeroshot', color=M.color('ProSST'),
        label_pair='ProSST\nWT → Dual',
        dir=[dp['comb_pred'].to_numpy(float)],
        add=[dp['wt_pred'].to_numpy(float)],
    )

    # 2. ProteinMPNN (3 stochastic decoding-order replicate seeds: One-shot -> Dual-path)
    pm_dir, pm_add = [], []
    for d_nm in ('proteinmpnn', 'proteinmpnn_s1', 'proteinmpnn_s2'):
        pdir = RUNS / 'baselines' / d_nm / 'mgnify' / 'rocklin_denovo'
        if pdir.is_dir():
            dm = _read_chunks_cols(pdir, ['mpnn_score', 'mpnn_score_additive'], ids)
            pm_dir.append(dm['mpnn_score'].to_numpy(float))
            pm_add.append(dm['mpnn_score_additive'].to_numpy(float))
    models['ProteinMPNN'] = dict(
        group='zeroshot', color=M.color('ProteinMPNN'),
        label_pair='ProteinMPNN\nOne-shot → N-shot',
        dir=pm_dir,
        add=pm_add,
    )

    # 3. ESM3-small-open (true zero-shot, pLDDT=1.0, calibration disabled:
    #    independent single-site masked additive -> joint multi-site masked marginal)
    e3_ind_f = ESM3_ZS_CATALOG / 'independent' / 'mgnify' / 'predictions.csv.gz'
    e3_mar_f = ESM3_ZS_CATALOG / 'marginal' / 'mgnify' / 'predictions.csv.gz'
    if not e3_ind_f.exists():
        raise FileNotFoundError(f'Missing ESM3-small-open independent Rocklin predictions: {e3_ind_f}')
    if not e3_mar_f.exists():
        raise FileNotFoundError(f'Missing ESM3-small-open marginal Rocklin predictions: {e3_mar_f}')
    d_ind = (
        pd.read_csv(e3_ind_f, usecols=['uid', 'wt_lora_pred'], low_memory=False)
        .drop_duplicates('uid').set_index('uid').reindex(ids)
    )
    d_mar = (
        pd.read_csv(e3_mar_f, usecols=['uid', 'wt_lora_pred'], low_memory=False)
        .drop_duplicates('uid').set_index('uid').reindex(ids)
    )
    models['ESM3-small-open'] = dict(
        group='zeroshot', color=M.color('ESM3-small-open'),
        label_pair='ESM3-small-open\nIndep. → Marginal',
        dir=[d_mar['wt_lora_pred'].to_numpy(float)],
        add=[d_ind['wt_lora_pred'].to_numpy(float)],
    )

    # 4. ESM-MSR (3 seeds: WT-view additive -> Dual-view additive -> Dual-view direct)
    msr_dir, msr_add, msr_dual_add = [], [], []
    for s in (1, 2, 3):
        df_s = pd.read_csv(
            resolve_family_dir(RUNS, 'FINAL_p0') / f's{s}' / 'rdenovo' / 'predictions.csv.gz',
            usecols=['uid', 'combined_pred', 'combined_pred_additive', 'wt_lora_pred', 'wt_lora_pred_additive'],
            low_memory=False,
        ).drop_duplicates('uid').set_index('uid').reindex(ids)
        msr_dir.append(df_s['combined_pred'].to_numpy(float))
        msr_add.append(df_s['wt_lora_pred_additive'].fillna(df_s['wt_lora_pred']).to_numpy(float))
        msr_dual_add.append(df_s['combined_pred_additive'].fillna(df_s['combined_pred']).to_numpy(float))
    models['ESM-MSR'] = dict(
        group='transfer', color=M.color('ESM-MSR'),
        label_pair='ESM-MSR\nWT / Dual add → Dual',
        dir=msr_dir, add=msr_add, dual_add=msr_dual_add,
    )

    # 5. Mutate Everything (3 seeds: Stage 1 summed singles -> Stage 2 direct)
    me_dir, me_add = [], []
    for s in (1, 2, 3):
        d2 = pd.read_csv(RUNS / 'baselines' / f'me_st2_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        k2 = d2['pdb_id'].astype(str) + '_' + d2['mut_info'].astype(str)
        s2 = pd.Series(d2['scores'].to_numpy(float), index=k2)
        s2 = s2[~s2.index.duplicated()]
        me_dir.append(s2.reindex(ids).to_numpy(float))

        d1 = pd.read_csv(RUNS / 'baselines' / f'me_st1_s{s}' / 'results_rocklin_denovo.csv', usecols=['pdb_id', 'mut_info', 'scores'])
        m1_map = dict(zip(d1['pdb_id'].astype(str) + '_' + d1['mut_info'].astype(str), d1['scores'].to_numpy(float)))
        add_arr = np.array([sum(m1_map.get(f'{c}_{p}', np.nan) for p in mut.split(':')) for c, mut in zip(codes, muts)], dtype=float)
        me_add.append(add_arr)
    models['Mutate Everything'] = dict(
        group='transfer', color=M.color('MutateEverything'),
        label_pair='Mutate Everything\nSt1 → St2',
        dir=me_dir, add=me_add,
    )

    # 6. ThermoMPNN (3 seeds: single additive -> ThermoMPNN-D)
    tm_dir, tm_add = [], []
    for s in (1, 2, 3):
        dt = _read_chunks_cols(
            RUNS / 'baselines' / f'thermompnn_s{s}' / 'mgnify' / 'rocklin_denovo',
            ['pred_combined', 'pred_single_additive'],
            ids,
        )
        tm_dir.append(dt['pred_combined'].to_numpy(float))
        tm_add.append(dt['pred_single_additive'].to_numpy(float))
    models['ThermoMPNN'] = dict(
        group='transfer', color=M.color('ThermoMPNN'),
        label_pair='ThermoMPNN\n1 → -D*',
        dir=tm_dir, add=tm_add,
    )

    # 7. SPURS (3 seeds: single additive -> SPURS-multi)
    sp_dir, sp_add = [], []
    for s in (1, 2, 3):
        ds = _read_chunks_cols(
            RUNS / 'baselines' / f'spurs_unfrozen_s{s}' / 'mgnify' / 'rocklin_denovo',
            ['SPURS_multi', 'SPURS_single_additive'],
            ids,
        )
        sp_dir.append(ds['SPURS_multi'].to_numpy(float))
        sp_add.append(ds['SPURS_single_additive'].to_numpy(float))
    models['SPURS'] = dict(
        group='transfer', color=M.color('SPURS'),
        label_pair='SPURS\nsingle → -multi',
        dir=sp_dir, add=sp_add,
    )

    # 8. GeoDDG-3D
    fs_g = sorted(glob.glob(str(PUBLIC / 'geoddg' / 'mgnify' / 'mg_rocklin_*.csv')))
    dg = pd.concat([pd.read_csv(f, usecols=['id', 'pred', 'pred_additive']) for f in fs_g], ignore_index=True).drop_duplicates('id').set_index('id').reindex(ids)
    models['GeoDDG-3D'] = dict(
        group='supervised', color=M.color('GeoDDG-3D'),
        label_pair='GeoDDG-3D\nadd → direct',
        dir=[dg['pred'].to_numpy(float)],
        add=[dg['pred_additive'].to_numpy(float)],
    )

    # 9. Rosetta (3-iteration Cartesian ddG direct + constituent singles, scaled by 1/2.94)
    ros_f = MSR_ROOT / 'rosetta_rocklin_results' / 'rosetta_rocklin.csv'
    hdr = pd.read_csv(ros_f, nrows=0).columns
    dir_cols = [c for c in ('pred_1', 'pred_2', 'pred_3') if c in hdr]
    add_cols = [c for c in ('pred_additive_1', 'pred_additive_2', 'pred_additive_3') if c in hdr]
    if len(dir_cols) == 3 and len(add_cols) == 3:
        dr = pd.read_csv(ros_f, usecols=['uid'] + dir_cols + add_cols, low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
        ros_dir = [dr[c].to_numpy(float) * ROSETTA_SCALE for c in dir_cols]
        ros_add = [dr[c].to_numpy(float) * ROSETTA_SCALE for c in add_cols]
    else:
        dr = pd.read_csv(ros_f, usecols=['uid', 'pred', 'pred_additive'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
        ros_dir = [dr['pred'].to_numpy(float) * ROSETTA_SCALE]
        ros_add = [dr['pred_additive'].to_numpy(float) * ROSETTA_SCALE]
    models['Rosetta'] = dict(
        group='supervised', color=M.color('Rosetta'),
        label_pair='Rosetta\nadd → sim.',
        dir=ros_dir,
        add=ros_add,
    )

    # 10. ESM3ΔG (training overlap: fine-tuned on MGnify/Rocklin stability data; CSV only, omitted from figure)
    fs_e = sorted(glob.glob(str(PUBLIC / 'esm3dg' / 'mgnify' / 'mg_rocklin_*.csv')))
    de = pd.concat([pd.read_csv(f, usecols=['id', 'pred', 'pred_additive']) for f in fs_e], ignore_index=True).drop_duplicates('id').set_index('id').reindex(ids)
    models['ESM3ΔG'] = dict(
        group='supervised', color=M.color('ESM3ΔG'),
        label_pair='ESM3ΔG†\nadd → direct',
        dir=[de['pred'].to_numpy(float)],
        add=[de['pred_additive'].to_numpy(float)],
    )

    return models


def eval_multi_additive_vs_direct(u: pd.DataFrame, models: dict[str, dict], B: int) -> pd.DataFrame:
    """Evaluate Additive vs. Direct multi-mutant ranking across all 103,655 held-out Rocklin variants."""
    y_all = u['y'].to_numpy(float)
    dg_wt_all = u['dG_wt'].to_numpy(float)
    nm_all = u['n_mut'].to_numpy()
    scaf_all = u['code_wt'].astype(str).to_numpy()

    subsets = [
        ('doubles', nm_all == 2),
        ('triples', nm_all == 3),
        ('all_multi', nm_all >= 2),
    ]

    add_dir_rows = []
    for sub_name, mask in subsets:
        idx = np.flatnonzero(mask)
        y = y_all[idx]
        dg_wt = dg_wt_all[idx]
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

            V_add = np.column_stack([_scaffold_rho_vec(code, n_scaf, p, y)[big] for p in P_add])
            V_dir = np.column_stack([_scaffold_rho_vec(code, n_scaf, p, y)[big] for p in P_dir])
            pt_add, reps_add = boot_domain_seeds(V_add, B=B, counts=counts_w, seed_weights=sw)
            pt_dir, reps_dir = boot_domain_seeds(V_dir, B=B, counts=counts_w, seed_weights=sw)
            d_reps = reps_dir - reps_add
            d_pt = float(pt_dir - pt_add)
            p_one = float((1 + np.sum(d_reps <= 0.0)) / (len(d_reps) + 1))

            pool_add_raw = float(np.mean([_safe_rho(p, y) for p in P_add]))
            pool_dir_raw = float(np.mean([_safe_rho(p, y) for p in P_dir]))
            if mn in KCAL_MODELS:
                pool_add_lnk = float(np.mean([_safe_rho(linked(p, dg_wt, **TOBIT), y) for p in P_add]))
                pool_dir_lnk = float(np.mean([_safe_rho(linked(p, dg_wt, **TOBIT), y) for p in P_dir]))
            else:
                pool_add_lnk = np.nan
                pool_dir_lnk = np.nan

            p_one_vs_dual_add = np.nan
            d_pt_vs_dual_add = np.nan
            form_specs = [
                ('additive', pt_add, reps_add, pool_add_raw, pool_add_lnk),
            ]
            if 'dual_add' in cfg:
                P_dadd = [p[idx] for p in cfg['dual_add']]
                V_dadd = np.column_stack([_scaffold_rho_vec(code, n_scaf, p, y)[big] for p in P_dadd])
                pt_dadd, reps_dadd = boot_domain_seeds(V_dadd, B=B, counts=counts_w, seed_weights=sw)
                pool_dadd_raw = float(np.mean([_safe_rho(p, y) for p in P_dadd]))
                pool_dadd_lnk = float(np.mean([_safe_rho(linked(p, dg_wt, **TOBIT), y) for p in P_dadd]))
                d_reps_da = reps_dir - reps_dadd
                d_pt_vs_dual_add = float(pt_dir - pt_dadd)
                p_one_vs_dual_add = float((1 + np.sum(d_reps_da <= 0.0)) / (len(d_reps_da) + 1))
                form_specs.append(('dual_additive', pt_dadd, reps_dadd, pool_dadd_raw, pool_dadd_lnk))
            form_specs.append(('epistatic', pt_dir, reps_dir, pool_dir_raw, pool_dir_lnk))

            for form, val, rps, pr_raw, pr_lnk in form_specs:
                lo, hi = ci(rps)
                add_dir_rows.append(dict(
                    subset=sub_name, model=mn, form=form,
                    within_scaf_rho=float(val), lo=float(lo), hi=float(hi),
                    delta_dir_minus_add=d_pt,
                    delta_lo=float(ci(d_reps)[0]), delta_hi=float(ci(d_reps)[1]),
                    p_one_dir_gt_add=p_one,
                    delta_dir_minus_dual_add=d_pt_vs_dual_add,
                    p_one_dir_gt_dual_add=p_one_vs_dual_add,
                    pooled_rho_raw=pr_raw, pooled_rho_tobit=pr_lnk,
                    n_variants=len(idx), n_scaffolds=n_scaf, n_scaffolds_ge10=n_big,
                    n_seeds=ns, B=B, overlap=(mn in OVERLAP_MODELS),
                ))

    return pd.DataFrame(add_dir_rows)


def make_figure(
    df_multi: pd.DataFrame,
    models: dict[str, dict],
    out_supp: Path,
    out_local: Path,
    B: int,
) -> None:
    """Clean 2x1 vertically stacked publication figure (no embedded title/caption):
      a: Held-out Rocklin doubles (n = 24,645), additive vs. direct multi-mutant within-scaffold rho.
      b: Held-out Rocklin triples (n = 79,010), additive vs. direct multi-mutant within-scaffold rho.
    """
    plot_models = [mn for mn in models if mn not in OVERLAP_MODELS]
    cols = [dict(name=mn, cat=models[mn]['group'], color=models[mn]['color'], label=models[mn]['label_pair']) for mn in plot_models]
    xs_raw, spans_raw = style.layout_grouped_columns(cols, gap=1.05)
    xs = []
    for k_i, c in enumerate(cols):
        if k_i < plot_models.index('ESM-MSR'):
            xs.append(float(xs_raw[k_i]))
        elif c['name'] == 'ESM-MSR':
            xs.append(float(xs_raw[k_i]) + 0.18)
        else:
            xs.append(float(xs_raw[k_i]) + 0.36)
    spans = {}
    for cat in spans_raw:
        cat_xs = [x for x, c in zip(xs, cols) if c['cat'] == cat]
        spans[cat] = (min(cat_xs), max(cat_xs))
    w = 0.35
    w_tri = 0.30
    short_cats = {'zeroshot': 'Zero-shot', 'transfer': 'Retrained', 'supervised': 'Supervised'}

    fig = plt.figure(figsize=(10.0, 8.4), facecolor='white')
    gs = fig.add_gridspec(2, 1, left=0.100, right=0.978, top=0.918, bottom=0.155, hspace=0.14)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a, sharey=ax_a)
    ax_a.tick_params(axis='x', labelbottom=False)

    df_plot = df_multi[df_multi['model'].isin(plot_models)]
    ymax = float(df_plot[df_plot['subset'].isin(['doubles', 'triples'])]['hi'].max()) + 0.215

    panel_specs = (
        (ax_a, 'a', 'doubles', 'Doubles (n = 24,645)'),
        (ax_b, 'b', 'triples', 'Triples (n = 79,010)'),
    )

    for ax, letter, sub_k, tag_txt in panel_specs:
        if 'transfer' in spans:
            tx0, tx1 = spans['transfer']
            ax.axvspan(tx0 - 0.62, tx1 + 0.55, color='#f3f3f3', zorder=0)
        ax.axhline(0.0, color='#444444', lw=0.8, zorder=1)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        sub_m = df_plot[df_plot['subset'] == sub_k]

        for x_p, c in zip(xs, cols):
            ra = sub_m[(sub_m['model'] == c['name']) & (sub_m['form'] == 'additive')].iloc[0]
            rd = sub_m[(sub_m['model'] == c['name']) & (sub_m['form'] == 'epistatic')].iloc[0]
            va, loa, hia = float(ra['within_scaf_rho']), float(ra['lo']), float(ra['hi'])
            vd, lod, hid = float(rd['within_scaf_rho']), float(rd['lo']), float(rd['hi'])
            p_one = float(rd['p_one_dir_gt_add'])
            sub_da = sub_m[(sub_m['model'] == c['name']) & (sub_m['form'] == 'dual_additive')]

            if len(sub_da):
                rda = sub_da.iloc[0]
                vda, loda, hida = float(rda['within_scaf_rho']), float(rda['lo']), float(rda['hi'])
                p_da = float(rd['p_one_dir_gt_dual_add'])

                ax.bar(x_p - w_tri, va, width=w_tri, color=c['color'], alpha=0.35, edgecolor=c['color'], lw=1.0, hatch='///', zorder=3)
                ax.errorbar(x_p - w_tri, va, yerr=[[max(0.0, va - loa)], [max(0.0, hia - va)]], fmt='none', ecolor='#b03a2e', elinewidth=1.0, capsize=2.0, zorder=5)

                ax.bar(x_p, vda, width=w_tri, color='#555555', alpha=0.62, edgecolor='#222222', lw=0.9, hatch='xxx', zorder=3)
                ax.errorbar(x_p, vda, yerr=[[max(0.0, vda - loda)], [max(0.0, hida - vda)]], fmt='none', ecolor='#b03a2e', elinewidth=1.0, capsize=2.0, zorder=5)

                ax.bar(x_p + w_tri, vd, width=w_tri, color=c['color'], alpha=0.92, edgecolor='#222222', lw=0.8, zorder=3)
                ax.errorbar(x_p + w_tri, vd, yerr=[[max(0.0, vd - lod)], [max(0.0, hid - vd)]], fmt='none', ecolor='#b03a2e', elinewidth=1.0, capsize=2.0, zorder=5)

                ax.text(x_p - w_tri, hia + 0.008, f'{va:.3f}', ha='center', va='bottom', fontsize=7.2, color='#444444', rotation=90)
                ax.text(x_p, hida + 0.008, f'{vda:.3f}', ha='center', va='bottom', fontsize=7.2, color='#222222', rotation=90)
                ax.text(x_p + w_tri, hid + 0.008, f'{vd:.3f}', ha='center', va='bottom', fontsize=7.4, fontweight='bold', color='#111111', rotation=90)

                top_bars = max(hia, hida, hid)
                # Lower bracket: Dual-view singles -> Epistatic (Dual-view direct)
                yb1 = top_bars + 0.082
                ax.plot([x_p, x_p, x_p + w_tri, x_p + w_tri], [yb1 - 0.007, yb1, yb1, yb1 - 0.007], color='#1f618d', lw=1.05, zorder=6)
                ax.text(x_p + 0.5 * w_tri, yb1 + 0.004, fmt_p(p_da, B=B, prefix='p='), ha='center', va='bottom', fontsize=7.0, fontweight='semibold', color='#154360', zorder=7)
                # Upper bracket: WT-view singles -> Epistatic (Dual-view direct)
                yb2 = top_bars + 0.128
                ax.plot([x_p - w_tri, x_p - w_tri, x_p + w_tri, x_p + w_tri], [yb2 - 0.007, yb2, yb2, yb2 - 0.007], color='#333333', lw=0.9, zorder=6)
                ax.text(x_p, yb2 + 0.004, fmt_p(p_one, B=B, prefix='p='), ha='center', va='bottom', fontsize=7.1, color='#222222', zorder=7)
            else:
                ax.bar(x_p - w / 2, va, width=w, color=c['color'], alpha=0.40, edgecolor=c['color'], lw=1.0, hatch='///', zorder=3)
                ax.errorbar(x_p - w / 2, va, yerr=[[max(0.0, va - loa)], [max(0.0, hia - va)]], fmt='none', ecolor='#b03a2e', elinewidth=1.05, capsize=2.2, zorder=5)
                ax.bar(x_p + w / 2, vd, width=w, color=c['color'], alpha=0.92, edgecolor='#222222', lw=0.8, zorder=3)
                ax.errorbar(x_p + w / 2, vd, yerr=[[max(0.0, vd - lod)], [max(0.0, hid - vd)]], fmt='none', ecolor='#b03a2e', elinewidth=1.05, capsize=2.2, zorder=5)

                ax.text(x_p - w / 2, hia + 0.008, f'{va:.3f}', ha='center', va='bottom', fontsize=7.3, color='#444444', rotation=90)
                ax.text(x_p + w / 2, hid + 0.008, f'{vd:.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#111111', rotation=90)

                if not (sub_k == 'triples' and c['name'] == 'ThermoMPNN'):
                    yb = max(hia, hid) + 0.082
                    ax.plot([x_p - w / 2, x_p - w / 2, x_p + w / 2, x_p + w / 2], [yb - 0.008, yb, yb, yb - 0.008], color='#333333', lw=0.9, zorder=6)
                    ax.text(x_p, yb + 0.005, fmt_p(p_one, B=B, prefix='p='), ha='center', va='bottom', fontsize=7.3, color='#222222', zorder=7)
                else:
                    ax.text(x_p, max(hia, hid) + 0.082, 'add. only', ha='center', va='bottom', fontsize=7.0, color='#666666', style='italic')

        ax.set_ylim(0.0, ymax)
        ax.set_xlim(xs[0] - 0.85, xs[-1] + 0.85)
        ax.set_xticks(xs)
        ax.set_ylabel("Mean within-scaffold Spearman's ρ", fontsize=10.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if letter == 'a':
            for cat, (x0, x1) in spans.items():
                ax.plot([x0 - 0.4, x1 + 0.4], [1.03, 1.03], transform=ax.get_xaxis_transform(), color='#333333', lw=0.9, clip_on=False)
                ax.text(0.5 * (x0 + x1), 1.052, short_cats[cat], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=9.2, fontweight='bold')
        ax.text(
            0.985, 0.960, tag_txt,
            transform=ax.transAxes, ha='right', va='top',
            fontsize=8.8, fontweight='semibold', color='#222222',
            bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#cccccc', lw=0.8, alpha=0.92),
            zorder=8,
        )

    ax_b.set_xticklabels([c['label'] for c in cols], rotation=32, ha='right', fontsize=8.4)
    leg_handles = [
        Patch(fc='#888888', alpha=0.35, ec='#555555', hatch='///', lw=1.0, label='additive: constituent singles summed'),
        Patch(fc='#555555', alpha=0.62, ec='#222222', hatch='xxx', lw=0.9, label='Dual-view singles: ESM-MSR Dual-view summed'),
        Patch(fc='#444444', alpha=0.92, ec='#222222', lw=0.8, label='epistatic: model scores multi-mutant directly'),
    ]
    ax_a.legend(handles=leg_handles, loc='upper left', fontsize=7.8, frameon=True, facecolor='white', edgecolor='#cccccc')

    fig.canvas.draw()
    for ax_p, letter, dy in ((ax_a, 'a', 0.052), (ax_b, 'b', 0.022)):
        pos = ax_p.get_position()
        fig.text(0.018, pos.y1 + dy, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    style.save(fig, out_supp / '_rocklin_epistasis_all_models', close=False)
    style.save(fig, out_local / 'rocklin_epistasis_all_models')

    n_dbl = int(df_multi[df_multi['subset'] == 'doubles']['n_variants'].iloc[0])
    n_dbl_sc = int(df_multi[df_multi['subset'] == 'doubles']['n_scaffolds'].iloc[0])
    n_dbl_big = int(df_multi[df_multi['subset'] == 'doubles']['n_scaffolds_ge10'].iloc[0])
    n_trp = int(df_multi[df_multi['subset'] == 'triples']['n_variants'].iloc[0])
    n_trp_sc = int(df_multi[df_multi['subset'] == 'triples']['n_scaffolds'].iloc[0])
    n_trp_big = int(df_multi[df_multi['subset'] == 'triples']['n_scaffolds_ge10'].iloc[0])

    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_txt = (
        "Supplementary Figure — Additive vs. Direct Multi-Mutant Ranking on Held-Out Rocklin de novo Designs\n"
        "====================================================================================================\n\n"
        f"Evaluates all {len(plot_models)} clean main models in canonical roster order on 4-part held-out Rocklin de novo\n"
        "designs (MMseqs2 E <= 1e-3, identity > 0.40, Foldseek E <= 1e-3, TM > 0.70 against the 172 training libraries;\n"
        "ESM3ΔG is omitted from the figure due to direct training overlap with MGnify/Rocklin stability data).\n\n"
        "Model readouts compared (additive sum of constituent singles [hatched] vs. direct multi-mutant prediction [solid]):\n"
        "  - ProSST: WT-view additive -> Dual-view.\n"
        "  - ProteinMPNN: One-shot additive -> N-shot (N decoding orders for N mutations; 3 stochastic decoding-order replicate seeds averaged).\n"
        "  - ESM3-small-open: true zero-shot (pLDDT = 1.0, calibration disabled); independent single-site masked additive\n"
        "    (independent/mgnify) -> joint multi-site masked marginal (marginal/mgnify).\n"
        "  - ESM-MSR: WT-view additive [///] -> Dual-view singles summed [xxx] -> Dual-view direct [solid] (3 training seeds averaged;\n"
        "    lower blue bracket tests epistatic improvement over Dual-view singles summed; upper bracket tests improvement over WT-view additive).\n"
        "  - Mutate Everything: Stage 1 summed singles -> Stage 2 direct (3 training seeds averaged).\n"
        "  - ThermoMPNN: single additive -> ThermoMPNN-D (3 training seeds averaged; *ThermoMPNN-D models pairwise epistasis\n"
        "    for doubles only and reduces identically to additive singles on triples).\n"
        "  - SPURS: single additive -> SPURS-multi (3 training seeds averaged).\n"
        "  - GeoDDG-3D: summed singles -> direct multi-mutant.\n"
        "  - Rosetta: 3-iteration Cartesian ddG summed singles -> direct multi-mutant simulation (scaled by 1/2.94; 3 replicates).\n\n"
        f"Metric & statistics (B = {B:,} joint scaffold x seed/replicate bootstrap):\n"
        "  Mean within-scaffold Spearman's ρ on scaffolds with >= 10 variants; error bars show 95% bootstrap CIs;\n"
        "  brackets show paired one-sided bootstrap p-values testing H1: ρ_epistatic > ρ_additive (and H1: ρ_epistatic > ρ_dual_additive for ESM-MSR).\n"
        f"  - Panel a: Held-out Rocklin doubles (n = {n_dbl:,} variants across {n_dbl_sc} scaffolds; {n_dbl_big} scaffolds with >= 10 variants).\n"
        f"  - Panel b: Held-out Rocklin triples (n = {n_trp:,} variants across {n_trp_sc} scaffolds; {n_trp_big} scaffolds with >= 10 variants).\n"
    )
    atomic_write_text(ann_dir / '_rocklin_epistasis_all_models.txt', ann_txt)


def _rocklin_style_meta() -> dict[str, dict]:
    return {
        'ProSST': dict(group='zeroshot', color=M.color('ProSST'), label_pair='ProSST\nWT → Dual'),
        'ProteinMPNN': dict(group='zeroshot', color=M.color('ProteinMPNN'), label_pair='ProteinMPNN\nOne-shot → N-shot'),
        'ESM3-small-open': dict(group='zeroshot', color=M.color('ESM3-small-open'), label_pair='ESM3-small-open\nIndep. → Marginal'),
        'ESM-MSR': dict(group='transfer', color=M.color('ESM-MSR'), label_pair='ESM-MSR\nWT / Dual add → Dual'),
        'Mutate Everything': dict(group='transfer', color=M.color('MutateEverything'), label_pair='Mutate Everything\nSt1 → St2'),
        'ThermoMPNN': dict(group='transfer', color=M.color('ThermoMPNN'), label_pair='ThermoMPNN\n1 → -D*'),
        'SPURS': dict(group='transfer', color=M.color('SPURS'), label_pair='SPURS\nsingle → -multi'),
        'GeoDDG-3D': dict(group='supervised', color=M.color('GeoDDG-3D'), label_pair='GeoDDG-3D\nadd → direct'),
        'Rosetta': dict(group='supervised', color=M.color('Rosetta'), label_pair='Rosetta\nadd → sim.'),
        'ESM3ΔG': dict(group='supervised', color=M.color('ESM3ΔG'), label_pair='ESM3ΔG*\nadd → direct'),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='All-model Rocklin de novo additive vs. direct multi-mutant analysis.')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    ap.add_argument('--fast', action='store_true', help='Draft mode (B = 100).')
    ap.add_argument('--plot-only', action='store_true', help='Re-render figure from saved CSV.')
    args = ap.parse_args(argv)
    B = 100 if args.fast else int(args.B)

    out_local = results_dir('mgnify') / 'rocklin_epistasis'
    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    out_local.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        df_multi = pd.read_csv(out_local / 'rocklin_multi_additive_vs_direct.csv')
        B_csv = int(df_multi['B'].iloc[0])
        make_figure(df_multi, _rocklin_style_meta(), out_supp, out_local, B=B_csv)
        print(f'[rocklin_epi] Re-rendered figure from CSV (B={B_csv}).')
        return 0

    print('[rocklin_epi] Loading 4-part held-out Rocklin de novo designs...', flush=True)
    fr = load_mgnify(run='rdenovo', heldout=True)
    u = fr.spine[fr.spine['use']].reset_index(drop=True)
    models = _load_all_rocklin_models(u)
    print(f'[rocklin_epi] Loaded {len(models)} models: {", ".join(models.keys())}', flush=True)

    df_multi = eval_multi_additive_vs_direct(u, models, B=B)

    atomic_to_csv(df_multi, out_local / 'rocklin_multi_additive_vs_direct.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_multi[~df_multi['overlap']], src_dir / '_rocklin_epistasis_all_models_sourcedata.csv', index=False, float_format='%.5f')

    make_figure(df_multi, models, out_supp, out_local, B=B)

    print('\n=== Full-Library Multi-Mutant Additive vs. Direct (Within-Scaffold & Pooled) ===')
    for sub_k in ('doubles', 'triples', 'all_multi'):
        print(f'\n--- {sub_k} ---')
        s = df_multi[df_multi['subset'] == sub_k]
        rows_p = []
        for mn in models:
            ra = s[(s['model'] == mn) & (s['form'] == 'additive')].iloc[0]
            rd = s[(s['model'] == mn) & (s['form'] == 'epistatic')].iloc[0]
            sub_da = s[(s['model'] == mn) & (s['form'] == 'dual_additive')]
            rows_p.append(dict(
                model=mn,
                ws_add=ra['within_scaf_rho'],
                ws_dual_add=(float(sub_da['within_scaf_rho'].iloc[0]) if len(sub_da) else np.nan),
                ws_dir=rd['within_scaf_rho'],
                delta_ws=rd['delta_dir_minus_add'], p_one=rd['p_one_dir_gt_add'],
                delta_vs_dual_add=rd['delta_dir_minus_dual_add'], p_vs_dual_add=rd['p_one_dir_gt_dual_add'],
                pool_add_raw=ra['pooled_rho_raw'], pool_dir_raw=rd['pooled_rho_raw'],
                pool_add_tobit=ra['pooled_rho_tobit'], pool_dir_tobit=rd['pooled_rho_tobit'],
            ))
        print(pd.DataFrame(rows_p).to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    return 0


if __name__ == '__main__':
    raise SystemExit(main())

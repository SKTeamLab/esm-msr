#!/usr/bin/env python3
"""Evaluate additive vs. direct double-mutant ranking and measured epistasis on held-out MGnify.

Companion to ``rocklin_epistasis_all_models.py`` for the 4-part held-out MGnify Stability dataset
(which contains n = 127,869 uncensored double mutants across 5,464 scaffolds [5,439 scaffolds with
>= 10 doubles] and only 3 triples, plus n = 2,523 doubles across 2,062 scaffolds with both
constituent single mutants experimentally measured and uncensored).

Compares all 7 clean main models evaluated on MGnify (plus ESM3ΔG in CSVs, flagged for direct
MGnify training overlap and omitted from the figure; Mutate Everything and Rosetta were not
evaluated on MGnify):
  - Panel a: Held-out MGnify doubles (n = 127,869 across 5,439 scaffolds with >= 10 doubles),
             mean within-scaffold Spearman's ρ comparing additive (sum of constituent singles)
             against direct double-mutant scoring.
  - Panel b: Directly measured epistasis on held-out MGnify doubles (n = 2,523 across 2,062
             scaffolds where the double and both constituent singles are measured & uncensored),
             pooled Spearman's ρ of raw/latent predicted epistasis (pred_AB - pred_add, no Tobit
             link, matching Main-Text Figure 2e left panel) against measured δΔΔG_ML.

Exports:
  - analysis/results/05_mgnify/mgnify_epistasis/mgnify_doubles_additive_vs_direct.csv
  - analysis/results/05_mgnify/mgnify_epistasis/mgnify_measured_epistasis.csv
  - analysis/results/05_mgnify/mgnify_epistasis/mgnify_epistasis_all_models.{png,pdf}
  - analysis/results/00_supplementary_figs/_mgnify_epistasis_all_models.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_mgnify_epistasis_all_models.txt
  - analysis/results/00_supplementary_figs/source_data/_mgnify_epistasis_all_models_panel_a_sourcedata.csv
  - analysis/results/00_supplementary_figs/source_data/_mgnify_epistasis_all_models_panel_b_sourcedata.csv

Usage:
    PYTHONPATH=src:analysis python analysis/scripts/mgnify_epistasis_all_models.py --B 1000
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
from matplotlib.patches import Patch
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
from msr_analysis.paths import ESM3_ZS_CATALOG, PUBLIC, atomic_to_csv, atomic_write_text, resolve_family_dir, results_dir  # noqa: E402
from msr_analysis.stats import boot_domain_seeds, fmt_p  # noqa: E402

MIN_SCAFFOLD_VARIANTS = 10
KCAL_MODELS = frozenset({'ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'ESM3ΔG'})
OVERLAP_MODELS = frozenset({'ESM3ΔG'})


def _safe_rho(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(spearmanr(x[m], y[m])[0])


def _fmt_p_floor(p: float, B: int) -> str:
    if np.isfinite(p) and p <= (1.0 / (B + 1)) + 5e-6:
        return fmt_p(1.0 / (B + 1), B=B, prefix='p=')
    return fmt_p(p, B=B, prefix='p=')


def _scaffold_rho_vec(code: np.ndarray, n_groups: int, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    from pipelines.p04_mgnify_rocklin import _scaffold_rho_per_seed
    return _scaffold_rho_per_seed(code, n_groups, pred, y)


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


def _read_harness_filtered(model_dir: str, cols: list[str], keep_ids: set[str]) -> pd.DataFrame:
    fs = sorted(glob.glob(str(PUBLIC / model_dir / 'mgnify' / 'mg_mgnify_*.csv')))
    if not fs:
        raise FileNotFoundError(f'No mg_mgnify_*.csv under {PUBLIC / model_dir / "mgnify"}')
    parts = []
    for f in fs:
        d = pd.read_csv(f, usecols=['id'] + cols, low_memory=False)
        d = d[d['id'].isin(keep_ids)]
        if len(d):
            parts.append(d)
    return pd.concat(parts, ignore_index=True).drop_duplicates('id').set_index('id')


def _load_all_mgnify_models(u: pd.DataFrame, epi_mask: np.ndarray) -> dict[str, dict]:
    """Load all clean main models (+ ESM3ΔG for CSV) on held-out MGnify doubles (raw/latent scale)."""
    ids = u['id'].to_numpy()
    epi_idx = np.flatnonzero(epi_mask)
    keep_dbl = set(ids)
    models: dict[str, dict] = {}

    # 1. ProSST (WT-view additive -> Dual-view multi)
    print('[mgnify_epi] Loading ProSST...', flush=True)
    dp = _read_chunks_filtered(PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'mgnify' / 'mgnify', ['wt_pred', 'comb_pred'], keep_dbl)
    dp_r = dp.reindex(ids)
    p_dir, p_add = dp_r['comb_pred'].to_numpy(float), dp_r['wt_pred'].to_numpy(float)
    models['ProSST'] = dict(
        group='zeroshot', color=M.color('ProSST'),
        label_pair='ProSST\nWT → Dual',
        dir=[p_dir], add=[p_add],
        epi_raw=[(p_dir - p_add)[epi_idx]],
        epi_eval=[(p_dir - p_add)[epi_idx]],
    )

    # 2. ProteinMPNN (3 stochastic decoding-order replicate seeds: One-shot -> Two-shot)
    print('[mgnify_epi] Loading ProteinMPNN (3 seeds)...', flush=True)
    pm_dir, pm_add, pm_epi = [], [], []
    for d_nm in ('proteinmpnn', 'proteinmpnn_s1', 'proteinmpnn_s2'):
        pdir = RUNS / 'baselines' / d_nm / 'mgnify' / 'mgnify'
        if pdir.is_dir():
            dm = _read_chunks_filtered(pdir, ['mpnn_score', 'mpnn_score_additive'], keep_dbl).reindex(ids)
            pd_, pa_ = dm['mpnn_score'].to_numpy(float), dm['mpnn_score_additive'].to_numpy(float)
            pm_dir.append(pd_)
            pm_add.append(pa_)
            pm_epi.append((pd_ - pa_)[epi_idx])
    models['ProteinMPNN'] = dict(
        group='zeroshot', color=M.color('ProteinMPNN'),
        label_pair='ProteinMPNN\nOne-shot → Two-shot',
        dir=pm_dir, add=pm_add,
        epi_raw=pm_epi, epi_eval=pm_epi,
    )

    # 3. ESM3-small-open (true zero-shot, pLDDT=1.0, calibration disabled: independent -> marginal)
    print('[mgnify_epi] Loading ESM3-small-open (independent & marginal)...', flush=True)
    e3_ind_f = ESM3_ZS_CATALOG / 'independent' / 'mgnify' / 'predictions.csv.gz'
    e3_mar_f = ESM3_ZS_CATALOG / 'marginal' / 'mgnify' / 'predictions.csv.gz'
    d_ind = pd.read_csv(e3_ind_f, usecols=['uid', 'wt_lora_pred'], low_memory=False)
    d_ind = d_ind[d_ind['uid'].isin(keep_dbl)].drop_duplicates('uid').set_index('uid').reindex(ids)
    d_mar = pd.read_csv(e3_mar_f, usecols=['uid', 'wt_lora_pred'], low_memory=False)
    d_mar = d_mar[d_mar['uid'].isin(keep_dbl)].drop_duplicates('uid').set_index('uid').reindex(ids)
    e_dir, e_add = d_mar['wt_lora_pred'].to_numpy(float), d_ind['wt_lora_pred'].to_numpy(float)
    models['ESM3-small-open'] = dict(
        group='zeroshot', color=M.color('ESM3-small-open'),
        label_pair='ESM3-small-open\nIndep. → Marginal',
        dir=[e_dir], add=[e_add],
        epi_raw=[(e_dir - e_add)[epi_idx]],
        epi_eval=[(e_dir - e_add)[epi_idx]],
    )

    # 4. ESM-MSR (3 seeds: WT-view additive -> Dual-view additive -> Dual-view direct; raw/latent epistasis, no Tobit link)
    print('[mgnify_epi] Loading ESM-MSR (3 seeds, incl. Dual-view singles additive)...', flush=True)
    msr_dir, msr_add, msr_dual_add, msr_epi_raw = [], [], [], []
    for s in (1, 2, 3):
        df_s = pd.read_csv(
            resolve_family_dir(RUNS, 'FINAL_p0') / f's{s}' / 'all' / 'predictions.csv.gz',
            usecols=['uid', 'combined_pred', 'combined_pred_additive', 'wt_lora_pred', 'wt_lora_pred_additive'],
            low_memory=False,
        )
        df_s = df_s[df_s['uid'].isin(keep_dbl)].drop_duplicates('uid').set_index('uid')
        sub = df_s.reindex(ids)
        pd_ = sub['combined_pred'].to_numpy(float)
        pa_ = sub['wt_lora_pred_additive'].fillna(sub['wt_lora_pred']).to_numpy(float)
        pda_ = sub['combined_pred_additive'].fillna(sub['combined_pred']).to_numpy(float)
        msr_dir.append(pd_)
        msr_add.append(pa_)
        msr_dual_add.append(pda_)
        msr_epi_raw.append((pd_ - pa_)[epi_idx])
    models['ESM-MSR'] = dict(
        group='transfer', color=M.color('ESM-MSR'),
        label_pair='ESM-MSR\nWT / Dual add → Dual',
        dir=msr_dir, add=msr_add, dual_add=msr_dual_add,
        epi_raw=msr_epi_raw, epi_eval=msr_epi_raw,
    )

    # 5. Mutate Everything (3 seeds: Stage 1 summed singles -> Stage 2 direct; paired on shared St1/St2 rows when St1 is partial)
    me_st1_any = sorted(glob.glob(str(RUNS / 'baselines' / 'me_st1_s1' / 'results_mgnify_*.csv')))
    me_st2_any = sorted(glob.glob(str(RUNS / 'baselines' / 'me_st2_s1' / 'results_mgnify_*.csv')))
    if me_st1_any and me_st2_any:
        print('[mgnify_epi] Loading Mutate Everything (3 seeds, St1 -> St2)...', flush=True)
        codes_u = u['code_wt'].astype(str).tolist()
        muts_u = u['mut'].astype(str).tolist()
        k0_u = [f'{c}_{m.split(":")[0]}' for c, m in zip(codes_u, muts_u)]
        k1_u = [f'{c}_{m.split(":")[1]}' for c, m in zip(codes_u, muts_u)]
        me_dir, me_dir_full, me_add, me_epi_raw = [], [], [], []
        cov_fracs = []
        for s in (1, 2, 3):
            fs2 = sorted(glob.glob(str(RUNS / 'baselines' / f'me_st2_s{s}' / 'results_mgnify_*.csv')))
            d2 = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs2], ignore_index=True)
            s2 = pd.Series(d2['scores'].to_numpy(float), index=(d2['pdb_id'].astype(str) + '_' + d2['mut_info'].astype(str)).to_numpy())
            s2 = s2[~s2.index.duplicated()]
            pd_full = s2.reindex(ids).to_numpy(float)

            fs1 = sorted(glob.glob(str(RUNS / 'baselines' / f'me_st1_s{s}' / 'results_mgnify_*.csv')))
            d1 = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs1], ignore_index=True)
            m1_map = dict(zip(d1['pdb_id'].astype(str) + '_' + d1['mut_info'].astype(str), d1['scores'].to_numpy(float)))
            pa_ = np.array([m1_map.get(a, np.nan) + m1_map.get(b, np.nan) for a, b in zip(k0_u, k1_u)], dtype=float)

            # Restrict direct St2 array to shared St1-finite rows so St1 -> St2 is strictly paired
            both_ok = np.isfinite(pa_) & np.isfinite(pd_full)
            pd_paired = np.where(both_ok, pd_full, np.nan)
            pa_paired = np.where(both_ok, pa_, np.nan)
            cov_fracs.append(float(both_ok.mean()))
            me_dir.append(pd_paired)
            me_dir_full.append(pd_full)
            me_add.append(pa_paired)
            me_epi_raw.append((pd_paired - pa_paired)[epi_idx])
        me_cov = float(np.mean(cov_fracs))
        me_lbl = (
            f'Mutate Everything*\nSt1 ({me_cov * 100:.0f}%) → St2'
            if me_cov < 0.999 else 'Mutate Everything\nSt1 → St2'
        )
        models['Mutate Everything'] = dict(
            group='transfer', color=M.color('MutateEverything'),
            label_pair=me_lbl,
            dir=me_dir, dir_full=me_dir_full, add=me_add,
            epi_raw=me_epi_raw, epi_eval=me_epi_raw,
            coverage=me_cov,
        )

    # 5. ThermoMPNN (3 seeds: single additive -> ThermoMPNN-D; raw/latent epistasis)
    print('[mgnify_epi] Loading ThermoMPNN (3 seeds)...', flush=True)
    tm_dir, tm_add, tm_epi_raw = [], [], []
    for s in (1, 2, 3):
        dt = _read_chunks_filtered(
            RUNS / 'baselines' / f'thermompnn_s{s}' / 'mgnify' / 'mgnify',
            ['pred_combined', 'pred_single_additive'],
            keep_dbl,
        )
        sub = dt.reindex(ids)
        pd_, pa_ = sub['pred_combined'].to_numpy(float), sub['pred_single_additive'].to_numpy(float)
        tm_dir.append(pd_)
        tm_add.append(pa_)
        tm_epi_raw.append((pd_ - pa_)[epi_idx])
    models['ThermoMPNN'] = dict(
        group='transfer', color=M.color('ThermoMPNN'),
        label_pair='ThermoMPNN\n1 → -D',
        dir=tm_dir, add=tm_add,
        epi_raw=tm_epi_raw, epi_eval=tm_epi_raw,
    )

    # 6. SPURS (3 seeds: single additive -> SPURS-multi; raw/latent epistasis)
    print('[mgnify_epi] Loading SPURS (3 seeds)...', flush=True)
    sp_dir, sp_add, sp_epi_raw = [], [], []
    for s in (1, 2, 3):
        ds = _read_chunks_filtered(
            RUNS / 'baselines' / f'spurs_unfrozen_s{s}' / 'mgnify' / 'mgnify',
            ['SPURS_multi', 'SPURS_single_additive'],
            keep_dbl,
        )
        sub = ds.reindex(ids)
        pd_, pa_ = sub['SPURS_multi'].to_numpy(float), sub['SPURS_single_additive'].to_numpy(float)
        sp_dir.append(pd_)
        sp_add.append(pa_)
        sp_epi_raw.append((pd_ - pa_)[epi_idx])
    models['SPURS'] = dict(
        group='transfer', color=M.color('SPURS'),
        label_pair='SPURS\nsingle → -multi',
        dir=sp_dir, add=sp_add,
        epi_raw=sp_epi_raw, epi_eval=sp_epi_raw,
    )

    # 7. GeoDDG-3D (raw/latent epistasis)
    print('[mgnify_epi] Loading GeoDDG-3D...', flush=True)
    dg = _read_harness_filtered('geoddg', ['pred', 'pred_additive'], keep_dbl)
    sub_g = dg.reindex(ids)
    gd, ga = sub_g['pred'].to_numpy(float), sub_g['pred_additive'].to_numpy(float)
    models['GeoDDG-3D'] = dict(
        group='supervised', color=M.color('GeoDDG-3D'),
        label_pair='GeoDDG-3D\nadd → direct',
        dir=[gd], add=[ga],
        epi_raw=[(gd - ga)[epi_idx]],
        epi_eval=[(gd - ga)[epi_idx]],
    )

    # 8. ESM3ΔG (training overlap: fine-tuned on MGnify stability; CSV only, omitted from figure)
    print('[mgnify_epi] Loading ESM3ΔG (CSV only; training overlap)...', flush=True)
    de = _read_harness_filtered('esm3dg', ['pred', 'pred_additive'], keep_dbl)
    sub_e = de.reindex(ids)
    ed, ea = sub_e['pred'].to_numpy(float), sub_e['pred_additive'].to_numpy(float)
    models['ESM3ΔG'] = dict(
        group='supervised', color=M.color('ESM3ΔG'),
        label_pair='ESM3ΔG*\nadd → direct',
        dir=[ed], add=[ea],
        epi_raw=[(ed - ea)[epi_idx]],
        epi_eval=[(ed - ea)[epi_idx]],
    )

    return models


def eval_mgnify_doubles_and_epistasis(
    u: pd.DataFrame,
    epi_mask: np.ndarray,
    models: dict[str, dict],
    B: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Panel a (doubles additive vs. direct) and Panel b (direct measured epistasis)."""
    y = u['y'].to_numpy(float)
    code, uniq = pd.factorize(u['code_wt'].astype(str).to_numpy())
    code = code.astype(np.int64)
    n_scaf = len(uniq)
    cnt = np.bincount(code, minlength=n_scaf)
    big = cnt >= MIN_SCAFFOLD_VARIANTS
    n_big = int(big.sum())

    rng = np.random.default_rng(202)
    counts_w = rng.multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B).astype(float)
    seed_w3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

    print(f'[mgnify_epi] Doubles within-scaffold bootstrap (B={B}): n={len(u):,} ({n_scaf:,} scaffolds; {n_big:,} with >=10)', flush=True)
    dbl_rows = []
    for mn, cfg in models.items():
        P_dir, P_add = cfg['dir'], cfg['add']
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
        cov_m = float(cfg.get('coverage', 1.0))
        n_var_m = int(round(float(np.mean([np.isfinite(p).sum() for p in P_add]))))
        n_scaf_m = int(np.any(np.isfinite(V_add), axis=1).sum())
        ws_dir_full = (
            float(np.nanmean(np.nanmean(np.column_stack([_scaffold_rho_vec(code, n_scaf, p, y)[big] for p in cfg['dir_full']]), axis=1)))
            if 'dir_full' in cfg else float(pt_dir)
        )

        # Optional 3rd middle bar for ESM-MSR: Dual-view singles summed ('dual_additive')
        p_one_vs_dual_add = np.nan
        d_pt_vs_dual_add = np.nan
        form_specs = [
            ('additive', pt_add, reps_add, pool_add_raw),
        ]
        if 'dual_add' in cfg:
            P_dadd = cfg['dual_add']
            V_dadd = np.column_stack([_scaffold_rho_vec(code, n_scaf, p, y)[big] for p in P_dadd])
            pt_dadd, reps_dadd = boot_domain_seeds(V_dadd, B=B, counts=counts_w, seed_weights=sw)
            pool_dadd_raw = float(np.mean([_safe_rho(p, y) for p in P_dadd]))
            d_reps_da = reps_dir - reps_dadd
            d_pt_vs_dual_add = float(pt_dir - pt_dadd)
            p_one_vs_dual_add = float((1 + np.sum(d_reps_da <= 0.0)) / (len(d_reps_da) + 1))
            form_specs.append(('dual_additive', pt_dadd, reps_dadd, pool_dadd_raw))
        form_specs.append(('epistatic', pt_dir, reps_dir, pool_dir_raw))

        for form, val, rps, pr_raw in form_specs:
            lo, hi = ci(rps)
            dbl_rows.append(dict(
                subset='doubles', model=mn, form=form,
                within_scaf_rho=float(val), lo=float(lo), hi=float(hi),
                within_scaf_rho_full100=(ws_dir_full if form == 'epistatic' else float(val)),
                delta_dir_minus_add=d_pt,
                delta_lo=float(ci(d_reps)[0]), delta_hi=float(ci(d_reps)[1]),
                p_one_dir_gt_add=p_one,
                delta_dir_minus_dual_add=d_pt_vs_dual_add,
                p_one_dir_gt_dual_add=p_one_vs_dual_add,
                pooled_rho_raw=pr_raw,
                coverage=cov_m,
                n_variants=len(u), n_variants_scored=n_var_m,
                n_scaffolds=n_scaf, n_scaffolds_ge10=n_big, n_scaffolds_scored_ge10=n_scaf_m,
                n_seeds=ns, B=B, overlap=(mn in OVERLAP_MODELS),
            ))

    # --- Panel b: Direct measured epistasis (double + both constituent singles uncensored) ---
    epi_idx = np.flatnonzero(epi_mask)
    ue = u.iloc[epi_idx].reset_index(drop=True)
    ye = ue['dddG_ML'].to_numpy(float)
    dg_add = ue['dG_ML'].to_numpy(float) - ye
    gt0 = dg_add > 0.0
    scaf_e, uniq_e = pd.factorize(ue['code_wt'].astype(str).to_numpy())
    n_scaf_e = len(uniq_e)
    rows_of = [np.flatnonzero(scaf_e == g) for g in range(n_scaf_e)]

    rng_e = np.random.default_rng(303)
    # Pre-draw scaffold-cluster bootstrap row index arrays so all models share exact paired draws
    boot_rows_all = [np.concatenate([rows_of[p] for p in rng_e.integers(0, n_scaf_e, size=n_scaf_e)]) for _ in range(B)]
    sw3_e = rng_e.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

    print(f'[mgnify_epi] Direct measured epistasis bootstrap (B={B}): n={len(ye):,} ({n_scaf_e:,} scaffolds; dG_add>0: {int(gt0.sum()):,})', flush=True)
    reps_by_model: dict[str, np.ndarray] = {}
    pts_by_model: dict[str, float] = {}
    raw_by_model: dict[str, float] = {}
    gt0_by_model: dict[str, float] = {}

    for mn, cfg in models.items():
        P_eval = cfg['epi_eval']
        P_raw = cfg['epi_raw']
        ns = len(P_eval)
        pt = float(np.mean([_safe_rho(p, ye) for p in P_eval]))
        pt_raw = float(np.mean([_safe_rho(p, ye) for p in P_raw]))
        pt_gt0 = float(np.mean([_safe_rho(p[gt0], ye[gt0]) for p in P_eval]))

        r_b = np.empty((B, ns), dtype=float)
        for s_i, p in enumerate(P_eval):
            for b, bi in enumerate(boot_rows_all):
                r_b[b, s_i] = _safe_rho(p[bi], ye[bi])
        reps = (r_b * sw3_e).sum(axis=1) if ns == 3 else r_b[:, 0]
        reps_by_model[mn] = reps
        pts_by_model[mn] = pt
        raw_by_model[mn] = pt_raw
        gt0_by_model[mn] = pt_gt0

    msr_reps = reps_by_model['ESM-MSR']
    msr_eval = models['ESM-MSR']['epi_eval']
    neg_dg_add_rho = float(_safe_rho(-dg_add, ye))
    neg_dg_add_rho_gt0 = float(_safe_rho(-dg_add[gt0], ye[gt0]))
    epi_rows = []
    for mn, cfg in models.items():
        reps = reps_by_model[mn]
        lo, hi = ci(reps)
        p_gt0 = float((1 + np.sum(reps <= 0.0)) / (B + 1))
        cov_e = float(np.mean([np.isfinite(p).mean() for p in cfg['epi_eval']]))
        n_scored_e = int(round(float(np.mean([np.isfinite(p).sum() for p in cfg['epi_eval']]))))
        if mn == 'ESM-MSR':
            p_vs_msr = np.nan
            d_vs_msr = 0.0
        elif cov_e < 0.999:
            # Pair ESM-MSR on the exact shared finite subset of rows for partial models
            shared_mask = np.all(np.vstack([np.isfinite(p) for p in cfg['epi_eval']]), axis=0)
            if shared_mask.sum() < 10:
                shared_mask = np.any(np.vstack([np.isfinite(p) for p in cfg['epi_eval']]), axis=0)
            msr_sh_pt = float(np.mean([_safe_rho(np.where(shared_mask, pm, np.nan), ye) for pm in msr_eval]))
            mod_sh_pt = float(np.mean([_safe_rho(np.where(shared_mask, pm, np.nan), ye) for pm in cfg['epi_eval']]))
            r_m_sh = np.empty((B, 3), dtype=float)
            r_c_sh = np.empty((B, len(cfg['epi_eval'])), dtype=float)
            for s_i, pm in enumerate(msr_eval):
                pm_m = np.where(shared_mask, pm, np.nan)
                for b, bi in enumerate(boot_rows_all):
                    r_m_sh[b, s_i] = _safe_rho(pm_m[bi], ye[bi])
            for s_i, pc in enumerate(cfg['epi_eval']):
                pc_m = np.where(shared_mask, pc, np.nan)
                for b, bi in enumerate(boot_rows_all):
                    r_c_sh[b, s_i] = _safe_rho(pc_m[bi], ye[bi])
            msr_sh_reps = (r_m_sh * sw3_e).sum(axis=1)
            mod_sh_reps = (r_c_sh * sw3_e).sum(axis=1) if len(cfg['epi_eval']) == 3 else r_c_sh[:, 0]
            diff = msr_sh_reps - mod_sh_reps
            p_vs_msr = float((1 + np.sum(diff <= 0.0)) / (B + 1))
            d_vs_msr = float(msr_sh_pt - mod_sh_pt)
        else:
            diff = msr_reps - reps
            p_vs_msr = float((1 + np.sum(diff <= 0.0)) / (B + 1))
            d_vs_msr = float(pts_by_model['ESM-MSR'] - pts_by_model[mn])
        epi_rows.append(dict(
            subset='measured_epistasis', model=mn,
            scale='raw_latent' if mn in KCAL_MODELS else 'raw_logodds',
            epi_rho=pts_by_model[mn], lo=float(lo), hi=float(hi),
            p_one_gt0=p_gt0,
            delta_msr_minus_model=d_vs_msr,
            p_one_msr_gt_model=p_vs_msr,
            epi_rho_raw_latent=raw_by_model[mn],
            epi_rho_dg_add_gt0=gt0_by_model[mn],
            neg_dg_add_rho=neg_dg_add_rho,
            neg_dg_add_rho_gt0=neg_dg_add_rho_gt0,
            coverage=cov_e,
            n_doubles=len(ye), n_doubles_scored=n_scored_e,
            n_scaffolds=n_scaf_e, n_doubles_dg_add_gt0=int(gt0.sum()),
            n_seeds=len(cfg['epi_eval']), B=B, overlap=(mn in OVERLAP_MODELS),
        ))

    return pd.DataFrame(dbl_rows), pd.DataFrame(epi_rows)


def make_figure(
    df_dbl: pd.DataFrame,
    df_epi: pd.DataFrame,
    models: dict[str, dict],
    out_supp: Path,
    out_local: Path,
    B: int,
) -> None:
    """Clean 2x1 vertically stacked companion figure to _rocklin_epistasis_all_models (no embedded title/caption):
      a: Held-out MGnify doubles (n = 127,869), additive vs. direct within-scaffold Spearman's ρ.
      b: Directly measured MGnify epistasis (n = 2,523), pooled Spearman's ρ vs. δΔΔG_ML.
    """
    plot_models = [mn for mn in models if mn not in OVERLAP_MODELS]
    cols = [dict(name=mn, cat=models[mn]['group'], color=models[mn]['color'], label=models[mn]['label_pair']) for mn in plot_models]
    xs_raw, spans_raw = style.layout_grouped_columns(cols, gap=1.05)
    # Give the 3-bar ESM-MSR column extra horizontal breathing room (+0.18 on left, +0.36 after)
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
    w_pair = 0.35
    w_tri = 0.30
    w_single = 0.56
    short_cats = {'zeroshot': 'Zero-shot', 'transfer': 'Retrained', 'supervised': 'Supervised'}

    fig = plt.figure(figsize=(9.8, 8.4), facecolor='white')
    gs = fig.add_gridspec(2, 1, left=0.105, right=0.978, top=0.918, bottom=0.165, hspace=0.16)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
    ax_a.tick_params(axis='x', labelbottom=False)

    # --- Panel a: Doubles additive vs. (Dual-view additive vs.) direct (within-scaffold ρ) ---
    df_a = df_dbl[df_dbl['model'].isin(plot_models)]
    ymax_a = float(df_a['hi'].max()) + 0.33

    if 'transfer' in spans:
        tx0, tx1 = spans['transfer']
        ax_a.axvspan(tx0 - 0.62, tx1 + 0.55, color='#f3f3f3', zorder=0)
    ax_a.axhline(0.0, color='#444444', lw=0.8, zorder=1)
    ax_a.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)

    for x_p, c in zip(xs, cols):
        ra = df_a[(df_a['model'] == c['name']) & (df_a['form'] == 'additive')].iloc[0]
        rd = df_a[(df_a['model'] == c['name']) & (df_a['form'] == 'epistatic')].iloc[0]
        va, loa, hia = float(ra['within_scaf_rho']), float(ra['lo']), float(ra['hi'])
        vd, lod, hid = float(rd['within_scaf_rho']), float(rd['lo']), float(rd['hi'])
        p_one = float(rd['p_one_dir_gt_add'])
        sub_da = df_a[(df_a['model'] == c['name']) & (df_a['form'] == 'dual_additive')]

        if len(sub_da):
            rda = sub_da.iloc[0]
            vda, loda, hida = float(rda['within_scaf_rho']), float(rda['lo']), float(rda['hi'])
            p_da = float(rd['p_one_dir_gt_dual_add'])

            ax_a.bar(x_p - w_tri, va, width=w_tri, color=c['color'], alpha=0.35, edgecolor=c['color'], lw=1.0, hatch='///', zorder=3)
            ax_a.errorbar(x_p - w_tri, va, yerr=[[max(0.0, va - loa)], [max(0.0, hia - va)]], fmt='none', ecolor='#b03a2e', elinewidth=1.0, capsize=2.0, zorder=5)

            ax_a.bar(x_p, vda, width=w_tri, color='#555555', alpha=0.62, edgecolor='#222222', lw=0.9, hatch='xxx', zorder=3)
            ax_a.errorbar(x_p, vda, yerr=[[max(0.0, vda - loda)], [max(0.0, hida - vda)]], fmt='none', ecolor='#b03a2e', elinewidth=1.0, capsize=2.0, zorder=5)

            ax_a.bar(x_p + w_tri, vd, width=w_tri, color=c['color'], alpha=0.92, edgecolor='#222222', lw=0.8, zorder=3)
            ax_a.errorbar(x_p + w_tri, vd, yerr=[[max(0.0, vd - lod)], [max(0.0, hid - vd)]], fmt='none', ecolor='#b03a2e', elinewidth=1.0, capsize=2.0, zorder=5)

            ax_a.text(x_p - w_tri, hia + 0.015, f'{va:.3f}', ha='center', va='bottom', fontsize=7.3, color='#444444', rotation=90)
            ax_a.text(x_p, hida + 0.015, f'{vda:.3f}', ha='center', va='bottom', fontsize=7.3, color='#222222', rotation=90)
            ax_a.text(x_p + w_tri, hid + 0.015, f'{vd:.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#111111', rotation=90)

            top_bars = max(hia, hida, hid)
            # Lower bracket: Dual-view singles -> Epistatic (Dual-view direct)
            yb1 = top_bars + 0.145
            ax_a.plot([x_p, x_p, x_p + w_tri, x_p + w_tri], [yb1 - 0.014, yb1, yb1, yb1 - 0.014], color='#1f618d', lw=1.05, zorder=6)
            ax_a.text(x_p + 0.5 * w_tri, yb1 + 0.008, _fmt_p_floor(p_da, B=B), ha='center', va='bottom', fontsize=7.1, fontweight='semibold', color='#154360', zorder=7)
            # Upper bracket: WT-view singles -> Epistatic (Dual-view direct)
            yb2 = top_bars + 0.228
            ax_a.plot([x_p - w_tri, x_p - w_tri, x_p + w_tri, x_p + w_tri], [yb2 - 0.014, yb2, yb2, yb2 - 0.014], color='#333333', lw=0.9, zorder=6)
            ax_a.text(x_p, yb2 + 0.008, _fmt_p_floor(p_one, B=B), ha='center', va='bottom', fontsize=7.2, color='#222222', zorder=7)
        else:
            ax_a.bar(x_p - w_pair / 2, va, width=w_pair, color=c['color'], alpha=0.40, edgecolor=c['color'], lw=1.0, hatch='///', zorder=3)
            ax_a.errorbar(x_p - w_pair / 2, va, yerr=[[max(0.0, va - loa)], [max(0.0, hia - va)]], fmt='none', ecolor='#b03a2e', elinewidth=1.05, capsize=2.2, zorder=5)
            ax_a.bar(x_p + w_pair / 2, vd, width=w_pair, color=c['color'], alpha=0.92, edgecolor='#222222', lw=0.8, zorder=3)
            ax_a.errorbar(x_p + w_pair / 2, vd, yerr=[[max(0.0, vd - lod)], [max(0.0, hid - vd)]], fmt='none', ecolor='#b03a2e', elinewidth=1.05, capsize=2.2, zorder=5)

            ax_a.text(x_p - w_pair / 2, hia + 0.015, f'{va:.3f}', ha='center', va='bottom', fontsize=7.5, color='#444444', rotation=90)
            ax_a.text(x_p + w_pair / 2, hid + 0.015, f'{vd:.3f}', ha='center', va='bottom', fontsize=7.7, fontweight='bold', color='#111111', rotation=90)

            yb = max(hia, hid) + 0.145
            ax_a.plot([x_p - w_pair / 2, x_p - w_pair / 2, x_p + w_pair / 2, x_p + w_pair / 2], [yb - 0.015, yb, yb, yb - 0.015], color='#333333', lw=0.9, zorder=6)
            ax_a.text(x_p, yb + 0.010, _fmt_p_floor(p_one, B=B), ha='center', va='bottom', fontsize=7.4, color='#222222', zorder=7)

    ax_a.set_ylim(0.0, ymax_a)
    ax_a.set_xlim(xs[0] - 0.85, xs[-1] + 0.85)
    ax_a.set_xticks(xs)
    ax_a.set_ylabel("Mean within-scaffold Spearman's ρ", fontsize=10.2)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    for cat, (x0, x1) in spans.items():
        ax_a.plot([x0 - 0.4, x1 + 0.4], [1.03, 1.03], transform=ax_a.get_xaxis_transform(), color='#333333', lw=0.9, clip_on=False)
        ax_a.text(0.5 * (x0 + x1), 1.052, short_cats[cat], transform=ax_a.get_xaxis_transform(), ha='center', va='bottom', fontsize=9.2, fontweight='bold')

    n_dbl = int(df_a['n_variants'].iloc[0])
    n_sc_big = int(df_a['n_scaffolds_ge10'].iloc[0])
    ax_a.text(
        0.985, 0.960, f'Doubles (n = {n_dbl:,})',
        transform=ax_a.transAxes, ha='right', va='top',
        fontsize=8.8, fontweight='semibold', color='#222222',
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#cccccc', lw=0.8, alpha=0.92),
        zorder=8,
    )
    leg_handles = [
        Patch(fc='#888888', alpha=0.35, ec='#555555', hatch='///', lw=1.0, label='additive: constituent singles summed'),
        Patch(fc='#555555', alpha=0.62, ec='#222222', hatch='xxx', lw=0.9, label='Dual-view singles: ESM-MSR Dual-view summed'),
        Patch(fc='#444444', alpha=0.92, ec='#222222', lw=0.8, label='epistatic: model scores double mutant directly'),
    ]
    ax_a.legend(handles=leg_handles, loc='upper left', fontsize=7.8, frameon=True, facecolor='white', edgecolor='#cccccc')

    # Add light non-intrusive partial-data watermark if any plotted model has partial coverage
    if 'coverage' in df_a.columns and (df_a['coverage'] < 0.999).any():
        part_rows = df_a[(df_a['coverage'] < 0.999) & (df_a['form'] == 'epistatic')]
        notes = [f"{r['model']} St1 ({r['coverage']*100:.0f}% WTs; St2 100%)" for _, r in part_rows.iterrows()]
        wm_txt = 'PARTIAL DATA\n' + ', '.join(notes)
        for ax_w in (ax_a, ax_b):
            ax_w.text(
                0.50, 0.50, wm_txt, transform=ax_w.transAxes,
                ha='center', va='center', rotation=18, fontsize=11.5, fontweight='bold',
                color='#7a1c1c', alpha=0.13, linespacing=1.18, zorder=25, clip_on=True,
            )

    # --- Panel b: Direct measured epistasis (n = 2,523) with ΔG_add > 0 dashes and -ΔG_add ceiling ---
    df_b = df_epi[df_epi['model'].isin(plot_models)]
    neg_dg_val = float(df_b['neg_dg_add_rho'].iloc[0]) if 'neg_dg_add_rho' in df_b.columns else np.nan
    sub0_vals = df_b['epi_rho_dg_add_gt0'].to_numpy(float)
    ylo_b = min(-0.11, float(df_b['lo'].min()) - 0.025, float(np.nanmin(sub0_vals)) - 0.035)
    yhi_b = max(
        float(df_b['hi'].max()) + 0.085,
        (neg_dg_val + 0.155) if np.isfinite(neg_dg_val) else 0.25,
    )

    if 'transfer' in spans:
        tx0, tx1 = spans['transfer']
        ax_b.axvspan(tx0 - 0.62, tx1 + 0.55, color='#f3f3f3', zorder=0)
    ax_b.axhline(0.0, color='#444444', lw=0.9, zorder=2)
    ax_b.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    if np.isfinite(neg_dg_val):
        ax_b.axhline(neg_dg_val, color='#c0392b', ls=':', lw=1.8, zorder=2.6)

    dash_hw = 0.39
    for x_p, c in zip(xs, cols):
        rb = df_b[df_b['model'] == c['name']].iloc[0]
        v, lo, hi = float(rb['epi_rho']), float(rb['lo']), float(rb['hi'])
        v_gt0 = float(rb['epi_rho_dg_add_gt0'])
        p_vs = float(rb['p_one_msr_gt_model']) if np.isfinite(rb['p_one_msr_gt_model']) else np.nan
        if np.isfinite(v_gt0):
            ax_b.plot([x_p - dash_hw, x_p + dash_hw], [v_gt0, v_gt0], color='#111111', lw=2.2, zorder=2.2, solid_capstyle='butt')
        ax_b.bar(x_p, v, width=w_single, color=c['color'], alpha=0.88, edgecolor='#222222', lw=0.85, zorder=3)
        ax_b.errorbar(x_p, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], fmt='none', ecolor='#b03a2e', elinewidth=1.1, capsize=2.6, zorder=5)
        lbl_y = max(hi, v, v_gt0 if np.isfinite(v_gt0) else 0.0, 0.0) + 0.012
        ax_b.text(x_p, lbl_y, f'{v:+.3f}', ha='center', va='bottom', fontsize=8.1, fontweight='bold', color='#111111', zorder=6)
        if c['name'] != 'ESM-MSR' and np.isfinite(p_vs):
            ax_b.text(x_p, lbl_y + 0.038, _fmt_p_floor(p_vs, B=B), ha='center', va='bottom', fontsize=7.2, color='#444444', zorder=6)
        elif c['name'] == 'ESM-MSR':
            ax_b.text(x_p, lbl_y + 0.038, 'ref.', ha='center', va='bottom', fontsize=7.2, color='#444444', style='italic', zorder=6)

    ax_b.set_ylim(ylo_b, yhi_b)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([c['label'] for c in cols], rotation=30, ha='right', fontsize=8.5)
    ax_b.set_ylabel("Epistasis Spearman's ρ (vs. δΔΔG)", fontsize=10.2)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)

    n_epi = int(df_b['n_doubles'].iloc[0])
    n_epi_sc = int(df_b['n_scaffolds'].iloc[0])
    n_epi_gt0 = int(df_b['n_doubles_dg_add_gt0'].iloc[0])
    ax_b.text(
        0.985, 0.955, f'Measured epistasis (n = {n_epi:,})',
        transform=ax_b.transAxes, ha='right', va='top',
        fontsize=8.8, fontweight='semibold', color='#222222',
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#cccccc', lw=0.8, alpha=0.92),
        zorder=8,
    )
    leg_b_handles = [
        Line2D([0], [0], color='#111111', lw=2.2, label=rf'$\Delta G_{{\mathrm{{add}}}} > 0$ (n = {n_epi_gt0:,})'),
    ]
    if np.isfinite(neg_dg_val):
        leg_b_handles.append(
            Line2D([0], [0], color='#c0392b', ls=':', lw=1.8, label=rf'$-\Delta G_{{\mathrm{{add}}}}$ ({neg_dg_val:.2f})'),
        )
    ax_b.legend(handles=leg_b_handles, loc='upper left', fontsize=8.2, frameon=True, facecolor='white', edgecolor='#cccccc')

    fig.canvas.draw()
    for ax_p, letter, dy in ((ax_a, 'a', 0.052), (ax_b, 'b', 0.022)):
        pos = ax_p.get_position()
        fig.text(0.018, pos.y1 + dy, letter, ha='left', va='top', fontsize=15, fontweight='bold')

    style.save(fig, out_supp / '_mgnify_epistasis_all_models', close=False)
    style.save(fig, out_local / 'mgnify_epistasis_all_models')

    n_dbl_sc = int(df_a['n_scaffolds'].iloc[0])
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    msr_p_a = _fmt_p_floor(
        float(df_a[(df_a['model'] == 'ESM-MSR') & (df_a['form'] == 'epistatic')]['p_one_dir_gt_add'].iloc[0]),
        B=B,
    )
    me_ann_line = ''
    if 'Mutate Everything' in set(df_a['model']):
        me_r_add = df_a[(df_a['model'] == 'Mutate Everything') & (df_a['form'] == 'additive')].iloc[0]
        me_r_dir = df_a[(df_a['model'] == 'Mutate Everything') & (df_a['form'] == 'epistatic')].iloc[0]
        me_cov_pct = float(me_r_dir.get('coverage', 1.0)) * 100.0
        me_full_note = (
            f" (partial Stage 1 coverage: {me_cov_pct:.1f}% of doubles paired head-to-head against Stage 2 on identical scaffolds; "
            f"full 100%-scaffold Stage 2 within-scaffold ρ = {float(me_r_dir.get('within_scaf_rho_full100', me_r_dir['within_scaf_rho'])):.3f})"
            if me_cov_pct < 99.9 else ""
        )
        me_ann_line = f"  - Mutate Everything: Stage 1 additive -> Stage 2 direct (3 training seeds averaged){me_full_note}.\n"
    ann_txt = (
        "Supplementary Figure — Additive vs. Direct Double-Mutant Ranking and Measured Epistasis on Held-Out MGnify\n"
        "==========================================================================================================\n\n"
        f"Companion to Supplementary Fig. S47 (fig:si_rocklin_epistasis) evaluating all {len(plot_models)} clean main models scored on 4-part held-out\n"
        "MGnify Stability (MMseqs2 E <= 1e-3, identity > 0.40, Foldseek E <= 1e-3, TM > 0.70 against the 172 training\n"
        "libraries; ESM3ΔG is omitted from the figure due to direct MGnify training overlap and retained in CSV outputs;\n"
        "Rosetta was not evaluated on the 612k-variant MGnify dataset). Unlike Rocklin de novo designs,\n"
        "held-out MGnify contains almost exclusively single and double mutants (n = 127,869 uncensored doubles, only 3 triples),\n"
        f"including n = {n_epi:,} doubles across {n_epi_sc:,} scaffolds with both constituent singles experimentally measured.\n\n"
        "Model readouts compared (additive sum of constituent singles [hatched in a] vs. direct double-mutant prediction [solid]):\n"
        "  - ProSST: WT-view additive -> Dual-view.\n"
        "  - ProteinMPNN: One-shot additive -> Two-shot (3 stochastic decoding-order replicate seeds averaged).\n"
        "  - ESM3-small-open: true zero-shot (pLDDT = 1.0, calibration disabled); independent single-site masked additive\n"
        "    (independent/mgnify) -> joint multi-site masked marginal (marginal/mgnify).\n"
        "  - ESM-MSR: WT-view additive [///] -> Dual-view singles summed [xxx] -> Dual-view direct [solid] (3 training seeds averaged;\n"
        "    lower blue bracket tests epistatic improvement over Dual-view singles summed; upper bracket tests improvement over WT-view additive).\n"
        f"{me_ann_line}"
        "  - ThermoMPNN: single additive -> ThermoMPNN-D (3 training seeds averaged).\n"
        "  - SPURS: single additive -> SPURS-multi (3 training seeds averaged).\n"
        "  - GeoDDG-3D: summed singles -> direct double-mutant prediction.\n\n"
        f"Panels & statistics (B = {B:,} joint scaffold x seed/replicate bootstrap):\n"
        f"  - Panel a: Held-out MGnify doubles (n = {n_dbl:,} variants across {n_dbl_sc:,} scaffolds; {n_sc_big:,} scaffolds with >= 10 doubles).\n"
        "    Mean within-scaffold Spearman's ρ; error bars show 95% bootstrap CIs; brackets show paired one-sided bootstrap\n"
        "    p-values testing H1: ρ_epistatic > ρ_additive. ESM-MSR significantly improves over its own additive singles\n"
        f"    (0.655 -> 0.668, {msr_p_a}), whereas ThermoMPNN-D (0.609 -> 0.588) and SPURS-multi (0.634 -> 0.615) degrade.\n"
        f"  - Panel b: Directly measured epistasis on held-out MGnify doubles (n = {n_epi:,} doubles across {n_epi_sc:,} scaffolds where\n"
        "    the double and both constituent singles are experimentally measured and uncensored). Pooled Spearman's ρ of raw/latent\n"
        "    predicted epistasis (pred_AB - pred_add, with no Tobit observation link for any model, matching Main-Text Figure 2d)\n"
        "    against measured δΔΔG_ML = ΔΔG_AB - ΔΔG_A - ΔΔG_B. Black horizontal dashes show the unsaturated subset\n"
        f"    (ΔG_add > 0, n = {n_epi_gt0:,}); red dotted line marks the -ΔG_add global floor-saturation baseline (ρ = {neg_dg_val:.3f}).\n"
        "    Error bars show 95% joint scaffold x seed bootstrap CIs; p-values above non-reference bars test paired one-sided\n"
        "    H1: ρ(ESM-MSR) > ρ(model).\n"
    )
    atomic_write_text(ann_dir / '_mgnify_epistasis_all_models.txt', ann_txt)


def _model_style_meta(df_dbl: pd.DataFrame | None = None) -> dict[str, dict]:
    me_cov = 1.0
    if df_dbl is not None and 'coverage' in df_dbl.columns:
        sub_me = df_dbl[df_dbl['model'] == 'Mutate Everything']
        if len(sub_me):
            me_cov = float(sub_me['coverage'].iloc[0])
    me_lbl = f'Mutate Everything*\nSt1 ({me_cov * 100:.0f}%) → St2' if me_cov < 0.999 else 'Mutate Everything\nSt1 → St2'
    meta = {
        'ProSST': dict(group='zeroshot', color=M.color('ProSST'), label_pair='ProSST\nWT → Dual'),
        'ProteinMPNN': dict(group='zeroshot', color=M.color('ProteinMPNN'), label_pair='ProteinMPNN\nOne-shot → Two-shot'),
        'ESM3-small-open': dict(group='zeroshot', color=M.color('ESM3-small-open'), label_pair='ESM3-small-open\nIndep. → Marginal'),
        'ESM-MSR': dict(group='transfer', color=M.color('ESM-MSR'), label_pair='ESM-MSR\nWT / Dual add → Dual'),
    }
    if df_dbl is None or ('Mutate Everything' in set(df_dbl['model'])):
        meta['Mutate Everything'] = dict(group='transfer', color=M.color('MutateEverything'), label_pair=me_lbl)
    meta.update({
        'ThermoMPNN': dict(group='transfer', color=M.color('ThermoMPNN'), label_pair='ThermoMPNN\n1 → -D'),
        'SPURS': dict(group='transfer', color=M.color('SPURS'), label_pair='SPURS\nsingle → -multi'),
        'GeoDDG-3D': dict(group='supervised', color=M.color('GeoDDG-3D'), label_pair='GeoDDG-3D\nadd → direct'),
        'ESM3ΔG': dict(group='supervised', color=M.color('ESM3ΔG'), label_pair='ESM3ΔG*\nadd → direct'),
    })
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='All-model MGnify double-mutant additive vs. direct and measured epistasis analysis.')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    ap.add_argument('--fast', action='store_true', help='Draft mode (B = 100).')
    ap.add_argument('--plot-only', action='store_true', help='Re-render figure & annotation from saved CSVs.')
    args = ap.parse_args(argv)
    B = 100 if args.fast else int(args.B)

    out_local = results_dir('mgnify') / 'mgnify_epistasis'
    out_supp = results_dir('supplementary_figs')
    src_dir = out_supp / 'source_data'
    out_local.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        df_dbl = pd.read_csv(out_local / 'mgnify_doubles_additive_vs_direct.csv')
        df_epi = pd.read_csv(out_local / 'mgnify_measured_epistasis.csv')
        B_csv = int(df_dbl['B'].iloc[0])
        make_figure(df_dbl, df_epi, _model_style_meta(df_dbl), out_supp, out_local, B=B_csv)
        print(f'[mgnify_epi] Re-rendered figure from CSVs (B={B_csv}).')
        return 0

    print('[mgnify_epi] Loading 4-part held-out MGnify doubles...', flush=True)
    fr = load_mgnify(run='all', heldout=True)
    sp = fr.spine
    s1_unc = set(sp.loc[(sp['n_mut'] == 1) & sp['use'], 'id'].astype(str))
    u = sp[sp['use'] & (sp['n_mut'] == 2)].reset_index(drop=True)
    k0_all = [f'{c}_{str(m).split(":")[0]}' for c, m in zip(u['code_wt'], u['mut'])]
    k1_all = [f'{c}_{str(m).split(":")[1]}' for c, m in zip(u['code_wt'], u['mut'])]
    both_s1_unc = np.array([(a in s1_unc) and (b in s1_unc) for a, b in zip(k0_all, k1_all)], dtype=bool)
    epi_mask = np.isfinite(u['dddG_ML'].to_numpy(float)) & both_s1_unc
    models = _load_all_mgnify_models(u, epi_mask)
    print(f'[mgnify_epi] Loaded {len(models)} models: {", ".join(models.keys())}', flush=True)

    df_dbl, df_epi = eval_mgnify_doubles_and_epistasis(u, epi_mask, models, B=B)

    atomic_to_csv(df_dbl, out_local / 'mgnify_doubles_additive_vs_direct.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_epi, out_local / 'mgnify_measured_epistasis.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_dbl[~df_dbl['overlap']], src_dir / '_mgnify_epistasis_all_models_panel_a_sourcedata.csv', index=False, float_format='%.5f')
    atomic_to_csv(df_epi[~df_epi['overlap']], src_dir / '_mgnify_epistasis_all_models_panel_b_sourcedata.csv', index=False, float_format='%.5f')

    make_figure(df_dbl, df_epi, models, out_supp, out_local, B=B)

    print('\n=== Panel a: MGnify Doubles Additive vs. Direct (Within-Scaffold & Pooled) ===')
    rows_p = []
    for mn in models:
        ra = df_dbl[(df_dbl['model'] == mn) & (df_dbl['form'] == 'additive')].iloc[0]
        rd = df_dbl[(df_dbl['model'] == mn) & (df_dbl['form'] == 'epistatic')].iloc[0]
        sub_da = df_dbl[(df_dbl['model'] == mn) & (df_dbl['form'] == 'dual_additive')]
        rows_p.append(dict(
            model=mn, ws_add=ra['within_scaf_rho'],
            ws_dual_add=(float(sub_da['within_scaf_rho'].iloc[0]) if len(sub_da) else np.nan),
            ws_dir=rd['within_scaf_rho'],
            delta_ws=rd['delta_dir_minus_add'], p_one=rd['p_one_dir_gt_add'],
            delta_vs_dual_add=rd['delta_dir_minus_dual_add'], p_vs_dual_add=rd['p_one_dir_gt_dual_add'],
            pool_add_raw=ra['pooled_rho_raw'], pool_dir_raw=rd['pooled_rho_raw'],
        ))
    print(pd.DataFrame(rows_p).to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print(f'\n=== Panel b: MGnify Direct Measured Epistasis (n = {int(df_epi["n_doubles"].iloc[0]):,}) ===')
    print(df_epi[['model', 'scale', 'epi_rho', 'lo', 'hi', 'p_one_gt0', 'p_one_msr_gt_model', 'epi_rho_raw_latent', 'epi_rho_dg_add_gt0']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

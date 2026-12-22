#!/usr/bin/env python3
"""Build four-panel SI figures of rho(k) and RMSE(k) versus mutation count k.

Produces two clean draft-tier (default B = 100) four-panel (a / b / c / d) SI figures:
  1. `_mutation_count_scaling_hr.{png,pdf}` — 8 clean main-text models on
     Homology-Restricted (HR) splits (5 calibrated kcal/mol models in panels c–d):
       - Panel a: Pooled Spearman's rho(k) across EXT12_DDG (12 experimental
         ddG benchmarks mean-deduplicated to N = 10,123 unique variants across
         444 protein clusters; s571 excluded because it measures dTm in C),
         binned into k = 1, 2, 3, >=4.
       - Panel b: Mean per-WT Spearman's rho(k) on 4-part homology-held-out
         Rocklin de novo designs (scaffolds with >=10 variants at each k)
         across k = 1, 2, 3.
       - Panel c: Pooled raw RMSE(k) (kcal/mol) across EXT12_DDG for
         calibrated kcal/mol models.
       - Panel d: Mean per-WT Tobit-linked RMSE(k) (kcal/mol; uniform Clark
         observation link) across held-out Rocklin de novo designs for
         calibrated kcal/mol models.
  2. `_mutation_count_scaling_canonical.{png,pdf}` — Same 8 models using
     Canonical MegaScale (`mega_splits`) retrains for the 4 transfer models,
     plus IFUM (ESMFold)* (Panels a & c only) and UniStab*:
       - Panels a & c: EXT12_DDG filtered against `mega_splits` train+val
         (`mega_ext_clean_mask`, N = 7,989 unique variants, 377 clusters).
       - Panels b & d: Rocklin de novo filtered against `mega_splits` train+val
         (`mega_heldout_ids('rocklin_denovo')`, 499 scaffolds, N = 85,771).

Usage:
    PYTHONPATH=src:analysis:analysis/scripts MSR_ROOT=/path/to/msr_root \\
      python analysis/scripts/build_mutation_count_scaling.py --B 100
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
from scipy.stats import spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis.data import load_frame  # noqa: E402
from msr_analysis.heldout import excluded  # noqa: E402
from msr_analysis.mgnify import RUNS, load_mgnify  # noqa: E402
from msr_analysis.paths import (  # noqa: E402
    ESM3_ZS_CATALOG,
    MSR_ROOT,
    PUBLIC,
    atomic_to_csv,
    atomic_write_text,
    resolve_family_dir,
    results_dir,
)
from msr_analysis.stats import boot_domain_seeds  # noqa: E402
from msr_analysis.tobit import TOBIT, linked  # noqa: E402

from pipelines import p04_mgnify_rocklin as p04  # noqa: E402
from _mega_splits_data import load_mega_ext_frame, mega_heldout_ids  # noqa: E402
from pairwise_ensemble_heatmap import canonical_thermo_id  # noqa: E402

# Canonical 12 experimental ddG external thermostability sets (strictly excludes s571 dTm)
EXT12_DDG = [
    'ssym', 's461', 'k2369', 'k3822', 's783', 's2648',
    'q3421', 's8754', 's669', 'ptmul', 'ptmuld', 'm1261',
]
ROSETTA_SCALE = 1.0 / 2.94
MIN_WT_VARIANTS = 10

THERMO_BINS: list[tuple[str, str, int, int]] = [
    ('k=1', r'$k = 1$', 1, 1),
    ('k=2', r'$k = 2$', 2, 2),
    ('k=3', r'$k = 3$', 3, 3),
    ('k>=4', r'$k \geq 4$', 4, 999),
]
ROCKLIN_BINS: list[tuple[str, str, int]] = [
    ('k=1', r'$k = 1$', 1),
    ('k=2', r'$k = 2$', 2),
    ('k=3', r'$k = 3$', 3),
]

# Style specifications (canonical Rule 5 order; no #c0392b overlap-ring collision)
MODEL_STYLES: dict[str, dict] = {
    'ProSST': dict(color=M.color('ProSST'), marker='^', ls='-', lw=1.7, ms=6.2, zorder=4, family='prosst'),
    'ProteinMPNN': dict(color=M.color('ProteinMPNN'), marker='^', ls='-.', lw=1.7, ms=6.2, zorder=4, family='pmpnn'),
    'ESM3-small-open': dict(color=M.color('ESM3-small-open'), marker='^', ls='-', lw=1.7, ms=6.2, zorder=4, family='esm3'),
    'ESM-MSR': dict(color=M.color('ESM-MSR'), marker='s', ls='-', lw=2.6, ms=6.8, zorder=10, family='msr'),
    'Mutate Everything': dict(color=M.color('MutateEverything'), marker='s', ls='-', lw=1.8, ms=6.0, zorder=6, family='me'),
    'ThermoMPNN': dict(color=M.color('ThermoMPNN'), marker='s', ls='-', lw=1.8, ms=6.0, zorder=5, family='tmpnn'),
    'SPURS': dict(color=M.color('SPURS'), marker='s', ls='-', lw=1.8, ms=6.0, zorder=5, family='spurs'),
    'Rosetta': dict(color=M.color('Rosetta'), marker='o', ls='--', lw=1.7, ms=6.0, zorder=5, family='rosetta'),
    'IFUM (ESMFold)*': dict(color='#d81b60', marker='P', ls='-.', lw=1.8, ms=6.6, zorder=7, family='ifum_ef'),
    'UniStab*': dict(color='#00897b', marker='v', ls='--', lw=1.9, ms=6.2, zorder=8, family='unistab'),
}

HR_MODELS = [
    'ProSST',
    'ProteinMPNN',
    'ESM3-small-open',
    'ESM-MSR',
    'Mutate Everything',
    'ThermoMPNN',
    'SPURS',
    'Rosetta',
]

CANONICAL_MODELS = HR_MODELS + [
    'IFUM (ESMFold)*',
    'UniStab*',
]

KCAL_MODELS = frozenset({
    'ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS', 'Rosetta',
    'IFUM (ESMFold)*', 'UniStab*',
})


def _safe_rho(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok])[0])


def _safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return np.nan
    return float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


def _scaffold_rmse_per_seed(code: np.ndarray, n_scaf: int, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute per-scaffold RMSE using bincount; NaN where scaffold has 0 finite pairs."""
    ok = np.isfinite(pred) & np.isfinite(y)
    c_ok = code[ok]
    err2 = (pred[ok] - y[ok]) ** 2
    cnt = np.bincount(c_ok, minlength=n_scaf).astype(float)
    sse = np.bincount(c_ok, weights=err2, minlength=n_scaf)
    out = np.full(n_scaf, np.nan, dtype=float)
    has = cnt > 0
    out[has] = np.sqrt(sse[has] / cnt[has])
    return out


def _read_chunks_cols(base_dir: Path, cols: list[str], ids: np.ndarray) -> pd.DataFrame:
    fs = sorted(glob.glob(str(base_dir / 'chunk_*.csv.gz')))
    if not fs:
        raise FileNotFoundError(f'No chunk_*.csv.gz under {base_dir}')
    d = pd.concat([pd.read_csv(f, usecols=['id'] + cols, low_memory=False) for f in fs], ignore_index=True)
    return d.drop_duplicates('id').set_index('id').reindex(ids)


def _read_public_shards(pat: str, ids: np.ndarray) -> np.ndarray:
    fs = sorted(p for p in glob.glob(pat) if not p.endswith('.mutcache.csv') and not p.endswith('.partial.csv'))
    if not fs:
        raise FileNotFoundError(f'No shards matched {pat}')
    d = pd.concat([pd.read_csv(f, usecols=['id', 'pred'], low_memory=False) for f in fs], ignore_index=True)
    d['id'] = d['id'].astype(str)
    s = d.drop_duplicates('id', keep='first').set_index('id')['pred']
    return s.reindex(ids).to_numpy(dtype=float)


def _seed_weights(rng: np.random.Generator, n_seeds: int, B: int) -> np.ndarray:
    if n_seeds <= 1:
        return np.ones((B, 1), dtype=float)
    return rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=B).astype(float) / float(n_seeds)


# ----------------------------------------------------------------------------------------------
# Panel a: Deduplicated EXT12_DDG stratified by mutation count k
# ----------------------------------------------------------------------------------------------
def _extract_thermo_deployed_2d(fr, label: str, ds: str, use_mask: np.ndarray) -> np.ndarray | None:
    """Return 2D (n_seeds, n_used) deployed predictions under Rule 1 singles/doubles/higher-order routing."""
    sp = fr.spine
    nm = sp['n_mut'].to_numpy(int)

    if label == 'UniStab*':
        up = PUBLIC / 'unistab' / f'{ds}.csv'
        if not up.exists():
            return None
        du = pd.read_csv(up, usecols=['id', 'pred'], low_memory=False)
        du['id'] = du['id'].astype(str)
        s = du.drop_duplicates('id', keep='first').set_index('id')['pred']
        arr = s.reindex(sp['id'].astype(str).to_numpy()[use_mask]).to_numpy(dtype=float)
        return arr[None, :]

    if label == 'ThermoMPNN':
        if 'tmpnn' not in fr.preds:
            return None
        ps = np.atleast_2d(fr.preds['tmpnn'])
        pm = np.atleast_2d(fr.preds['tmpnnd']) if 'tmpnnd' in fr.preds else None
        if pm is None:
            return ps[:, use_mask]
        ns = min(ps.shape[0], pm.shape[0])
        # ThermoMPNN-D models doubles (k == 2) only; singles (k == 1) & higher-order (k >= 3) use additive ThermoMPNN
        dep = np.where((nm == 2)[None, :], pm[:ns], ps[:ns])
        return dep[:, use_mask]

    key_map = {
        'ProSST': ('prosst', 'prosst'),
        'ProteinMPNN': ('pmpnn', 'pmpnn'),
        'ESM3-small-open': ('msrrel@0:wt', 'msrrel@0:comb'),
        'ESM-MSR': ('msrp0:wt', 'msrp0:comb'),
        'Mutate Everything': ('me1', 'me2'),
        'SPURS': ('spurs', 'spursm'),
        'Rosetta': ('rosetta', 'rosetta'),
        'IFUM (ESMFold)*': ('ifum_esmfold', 'ifum_esmfold'),
    }
    sk, mk = key_map[label]
    if sk == mk:
        if sk not in fr.preds:
            return None
        return np.atleast_2d(fr.preds[sk])[:, use_mask]
    ps = np.atleast_2d(fr.preds[sk]) if sk in fr.preds else None
    pm = np.atleast_2d(fr.preds[mk]) if mk in fr.preds else None
    if ps is None and pm is None:
        return None
    if pm is None:
        return ps[:, use_mask]
    if ps is None:
        return pm[:, use_mask]
    ns = min(ps.shape[0], pm.shape[0])
    dep = np.where((nm == 1)[None, :], ps[:ns], pm[:ns])
    return dep[:, use_mask]


def load_dedup_thermo(model_list: list[str], *, canonical: bool) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build mean-deduplicated EXT12_DDG table preserving per-seed arrays (Rule 6)."""
    meta_parts: list[pd.DataFrame] = []
    pred_parts: dict[str, list[np.ndarray]] = {m: [] for m in model_list}
    n_seeds_map: dict[str, int] = {}

    for ds in EXT12_DDG:
        fr = load_mega_ext_frame(ds, holdout_clean=True) if canonical else load_frame(ds)
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
        if not use.any():
            continue
        cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
        meta_parts.append(pd.DataFrame({
            'cid': cid,
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'n_mut': sp['n_mut'].to_numpy(int)[use],
            'y': sp['y'].to_numpy(float)[use],
        }))
        for m in model_list:
            arr = _extract_thermo_deployed_2d(fr, m, ds, use)
            if arr is None:
                raise KeyError(f'Missing predictions for {m} on dataset {ds} (canonical={canonical})')
            if m in n_seeds_map:
                ns = min(n_seeds_map[m], arr.shape[0])
                n_seeds_map[m] = ns
                pred_parts[m] = [p[:ns] for p in pred_parts[m]] + [arr[:ns]]
            else:
                n_seeds_map[m] = arr.shape[0]
                pred_parts[m].append(arr)

    meta = pd.concat(meta_parts, ignore_index=True)
    col_dict: dict[str, np.ndarray] = {}
    agg_spec: dict[str, tuple[str, str]] = {
        'cluster': ('cluster', 'first'),
        'n_mut': ('n_mut', 'first'),
        'y': ('y', 'mean'),
    }
    for m in model_list:
        cat_m = np.concatenate(pred_parts[m], axis=1)
        for s in range(cat_m.shape[0]):
            cn = f'__m__{m}__s{s}'
            col_dict[cn] = cat_m[s]
            agg_spec[cn] = (cn, 'mean')

    full = pd.concat([meta, pd.DataFrame(col_dict)], axis=1)
    dedup = full.groupby('cid', sort=False).agg(**agg_spec).reset_index()
    preds_2d = {
        m: np.vstack([dedup[f'__m__{m}__s{s}'].to_numpy(float) for s in range(n_seeds_map[m])])
        for m in model_list
    }
    return dedup[['cid', 'cluster', 'n_mut', 'y']], preds_2d


def eval_thermo_by_k(
    dedup: pd.DataFrame,
    preds_2d: dict[str, np.ndarray],
    model_list: list[str],
    *,
    B: int,
    seed: int,
) -> tuple[pd.DataFrame, list[dict]]:
    nm = dedup['n_mut'].to_numpy(int)
    y_all = dedup['y'].to_numpy(float)
    cl_all = dedup['cluster'].astype(str).to_numpy()
    rows: list[dict] = []
    bin_meta: list[dict] = []

    for bi, (bkey, blabel, lo, hi) in enumerate(THERMO_BINS):
        mask = (nm >= lo) & (nm <= hi) & np.isfinite(y_all)
        idx = np.flatnonzero(mask)
        y = y_all[idx]
        gc, uniq_cl = pd.factorize(cl_all[idx])
        gc = gc.astype(np.int64)
        n_cl = len(uniq_cl)
        n_var = len(idx)

        # Shared protein-cluster weights; independent seed weights per model family
        rng_cl = np.random.default_rng(seed + 100 * bi)
        g_counts = rng_cl.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B).astype(float)

        # Check complete-case across all models for strict apples-to-apples pooled bootstrap
        ok_all = np.ones(n_var, dtype=bool)
        for m in model_list:
            ok_all &= np.isfinite(preds_2d[m][:, idx]).all(axis=0)
        if int(ok_all.sum()) < n_var:
            n_drop = n_var - int(ok_all.sum())
            print(f'[thermo {bkey}] note: {n_drop}/{n_var} rows have NaN in >=1 model; computing per-model on finite rows + noting')

        # Build fast pooled rank engine on shared finite rows when complete; otherwise per-model
        gc_map: dict[str, tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]] = {}
        if ok_all.all():
            xr_dict = {
                m: [p04._FastPooledRank(preds_2d[m][s, idx]) for s in range(preds_2d[m].shape[0])]
                for m in model_list
            }
            yr = p04._FastPooledRank(y, need_inv=True)
            seed_w_map = {}
            for mi, m in enumerate(model_list):
                rng_s = np.random.default_rng(seed + 100 * bi + 1000 + mi)
                seed_w_map[m] = _seed_weights(rng_s, preds_2d[m].shape[0], B)
                gc_map[m] = (gc, n_cl, g_counts, seed_w_map[m], np.ones(n_var, dtype=bool))
            # _eval_pooled_fast accepts one seed_w array when all multi-seed models share n_seeds;
            # call per model to enforce strictly independent seed weights across architectures.
            boot_reps = {}
            for m in model_list:
                _, rr = p04._eval_pooled_fast(
                    {m: xr_dict[m]}, yr, n_var, gc, g_counts, seed_w_map[m], workers=1, mut_seed=seed + bi,
                )
                boot_reps[m] = rr[m]
        else:
            boot_reps = {}
            for mi, m in enumerate(model_list):
                pm = preds_2d[m][:, idx]
                ok_m = np.isfinite(pm).all(axis=0)
                ym = y[ok_m]
                gc_m, u_m = pd.factorize(cl_all[idx[ok_m]])
                gc_m = gc_m.astype(np.int64)
                rng_cm = np.random.default_rng(seed + 100 * bi + 500 + mi)
                gc_counts_m = rng_cm.multinomial(len(u_m), np.full(len(u_m), 1.0 / len(u_m)), size=B).astype(float)
                rng_s = np.random.default_rng(seed + 100 * bi + 1000 + mi)
                sw_m = _seed_weights(rng_s, pm.shape[0], B)
                gc_map[m] = (gc_m, len(u_m), gc_counts_m, sw_m, ok_m)
                xr = {m: [p04._FastPooledRank(pm[s, ok_m]) for s in range(pm.shape[0])]}
                _, rr = p04._eval_pooled_fast(
                    xr, p04._FastPooledRank(ym, need_inv=True), int(ok_m.sum()), gc_m, gc_counts_m, sw_m,
                    workers=1, mut_seed=seed + bi,
                )
                boot_reps[m] = rr[m]

        bin_meta.append(dict(bin=bkey, label=blabel, n_variants=n_var, n_clusters=n_cl))
        for m in model_list:
            pm = preds_2d[m][:, idx]
            ns = pm.shape[0]
            rhos = [_safe_rho(pm[s], y) for s in range(ns)]
            rmses = [_safe_rmse(pm[s], y) for s in range(ns)]
            pt = float(np.mean(rhos))
            reps = np.asarray(boot_reps[m], dtype=float)
            lo_ci, hi_ci = np.nanquantile(reps, [0.025, 0.975])

            if m in KCAL_MODELS:
                gc_m, n_cl_m, gc_counts_m, sw_m, ok_m = gc_map[m]
                ym = y[ok_m]
                cl_n = np.bincount(gc_m, minlength=n_cl_m).astype(float)
                cl_sse = np.vstack([
                    np.bincount(gc_m, weights=(pm[s, ok_m] - ym) ** 2, minlength=n_cl_m)
                    for s in range(ns)
                ])
                boot_n = gc_counts_m @ cl_n
                boot_sse = gc_counts_m @ cl_sse.T
                boot_rmse_s = np.sqrt(boot_sse / np.maximum(boot_n[:, None], 1.0))
                boot_rmse = (boot_rmse_s * sw_m).sum(axis=1)
                rmse_lo, rmse_hi = np.nanquantile(boot_rmse, [0.025, 0.975])
                rmse_sd = float(np.std(rmses, ddof=1)) if ns > 1 else 0.0
                rmse_val = float(np.mean(rmses))
            else:
                rmse_val = np.nan
                rmse_sd = np.nan
                rmse_lo = np.nan
                rmse_hi = np.nan

            rows.append(dict(
                panel='a_thermo_ext12_ddg',
                split='canonical' if seed >= 500 else 'hr',
                bin=bkey,
                model=m,
                metric='pooled_spearman_rho',
                n_variants=int(np.isfinite(pm).all(axis=0).sum()),
                n_units=n_cl,
                n_seeds=ns,
                rho=pt,
                rho_seed_sd=float(np.std(rhos, ddof=1)) if ns > 1 else 0.0,
                ci95_lo=float(lo_ci),
                ci95_hi=float(hi_ci),
                rmse_raw=rmse_val,
                rmse_raw_seed_sd=rmse_sd,
                rmse_raw_ci95_lo=float(rmse_lo) if np.isfinite(rmse_lo) else np.nan,
                rmse_raw_ci95_hi=float(rmse_hi) if np.isfinite(rmse_hi) else np.nan,
                B=B,
            ))

    return pd.DataFrame(rows), bin_meta


# ----------------------------------------------------------------------------------------------
# Panel b: Held-out Rocklin de novo designs across k = 1, 2, 3
# ----------------------------------------------------------------------------------------------
def load_rocklin_models(u: pd.DataFrame, model_list: list[str], *, canonical: bool) -> dict[str, np.ndarray]:
    """Load all Rocklin predictions aligned to u['id'] with Rule 1 singles/doubles/triples routing."""
    ids = u['id'].astype(str).to_numpy()
    codes = u['code_wt'].astype(str).to_numpy()
    muts = u['mut'].astype(str).to_numpy()
    nm = u['n_mut'].to_numpy(int)
    is_k1 = (nm == 1)
    is_k2 = (nm == 2)
    out: dict[str, np.ndarray] = {}

    for m in model_list:
        if m == 'IFUM (ESMFold)*':
            # ESMFold mutant folding was not run on the 109k-variant Rocklin dataset.
            continue

        if m == 'ProSST':
            dp = _read_chunks_cols(
                PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'mgnify' / 'rocklin_denovo',
                ['wt_pred'],
                ids,
            )
            out[m] = dp['wt_pred'].to_numpy(float)[None, :]

        elif m == 'ProteinMPNN':
            arrs = []
            for d_nm in ('proteinmpnn', 'proteinmpnn_s1', 'proteinmpnn_s2'):
                dm = _read_chunks_cols(
                    RUNS / 'baselines' / d_nm / 'mgnify' / 'rocklin_denovo',
                    ['mpnn_score', 'mpnn_score_additive'],
                    ids,
                )
                arrs.append(np.where(is_k1, dm['mpnn_score_additive'].to_numpy(float), dm['mpnn_score'].to_numpy(float)))
            out[m] = np.vstack(arrs)

        elif m == 'ESM3-small-open':
            e3_f = ESM3_ZS_CATALOG / 'independent' / 'mgnify' / 'predictions.csv.gz'
            de = pd.read_csv(e3_f, usecols=['uid', 'wt_lora_pred'], low_memory=False)
            de = de.drop_duplicates('uid', keep='first').set_index('uid').reindex(ids)
            out[m] = de['wt_lora_pred'].to_numpy(float)[None, :]

        elif m == 'ESM-MSR':
            fam_dir = 'FINAL_p0_mega' if canonical else 'FINAL_p0'
            arrs = []
            for s in (1, 2, 3):
                df_s = pd.read_csv(
                    resolve_family_dir(RUNS, fam_dir) / f's{s}' / 'rdenovo' / 'predictions.csv.gz',
                    usecols=['uid', 'wt_lora_pred', 'combined_pred'],
                    low_memory=False,
                ).drop_duplicates('uid', keep='first').set_index('uid').reindex(ids)
                arrs.append(np.where(is_k1, df_s['wt_lora_pred'].to_numpy(float), df_s['combined_pred'].to_numpy(float)))
            out[m] = np.vstack(arrs)

        elif m == 'Mutate Everything':
            pref = 'me_mega_' if canonical else 'me_'
            arrs = []
            for s in (1, 2, 3):
                d1 = pd.read_csv(
                    RUNS / 'baselines' / f'{pref}st1_s{s}' / 'results_rocklin_denovo.csv',
                    usecols=['pdb_id', 'mut_info', 'scores'],
                )
                k1 = d1['pdb_id'].astype(str) + '_' + d1['mut_info'].astype(str)
                s1 = pd.Series(d1['scores'].to_numpy(float), index=k1)
                s1 = s1[~s1.index.duplicated(keep='first')].reindex(ids).to_numpy(float)

                d2 = pd.read_csv(
                    RUNS / 'baselines' / f'{pref}st2_s{s}' / 'results_rocklin_denovo.csv',
                    usecols=['pdb_id', 'mut_info', 'scores'],
                )
                k2 = d2['pdb_id'].astype(str) + '_' + d2['mut_info'].astype(str)
                s2 = pd.Series(d2['scores'].to_numpy(float), index=k2)
                s2 = s2[~s2.index.duplicated(keep='first')].reindex(ids).to_numpy(float)

                arrs.append(np.where(is_k1, s1, s2))
            out[m] = np.vstack(arrs)

        elif m == 'ThermoMPNN':
            pref = 'thermompnn_mega_' if canonical else 'thermompnn_'
            arrs = []
            for s in (1, 2, 3):
                dt = _read_chunks_cols(
                    RUNS / 'baselines' / f'{pref}s{s}' / 'mgnify' / 'rocklin_denovo',
                    ['pred_single_additive', 'pred_combined'],
                    ids,
                )
                p_add = dt['pred_single_additive'].to_numpy(float)
                p_cb = dt['pred_combined'].to_numpy(float)
                # ThermoMPNN-D handles doubles (k == 2) only; singles and triples use additive ThermoMPNN
                arrs.append(np.where(is_k2, p_cb, p_add))
            out[m] = np.vstack(arrs)

        elif m == 'SPURS':
            pref = 'spurs_mega_ta_' if canonical else 'spurs_unfrozen_'
            arrs = []
            for s in (1, 2, 3):
                ds = _read_chunks_cols(
                    RUNS / 'baselines' / f'{pref}s{s}' / 'mgnify' / 'rocklin_denovo',
                    ['SPURS_single_additive', 'SPURS_multi'],
                    ids,
                )
                arrs.append(np.where(is_k1, ds['SPURS_single_additive'].to_numpy(float), ds['SPURS_multi'].to_numpy(float)))
            out[m] = np.vstack(arrs)

        elif m == 'Rosetta':
            ros_f = MSR_ROOT / 'rosetta_rocklin_results' / 'rosetta_rocklin.csv'
            dr = pd.read_csv(
                ros_f,
                usecols=['uid', 'pred_1', 'pred_2', 'pred_3', 'pred_additive_1', 'pred_additive_2', 'pred_additive_3'],
                low_memory=False,
            ).drop_duplicates('uid', keep='first').set_index('uid').reindex(ids)
            arrs = [
                np.where(is_k1, dr[f'pred_additive_{s}'].to_numpy(float), dr[f'pred_{s}'].to_numpy(float)) * ROSETTA_SCALE
                for s in (1, 2, 3)
            ]
            out[m] = np.vstack(arrs)

        elif m == 'UniStab*':
            out[m] = _read_public_shards(str(PUBLIC / 'unistab' / 'mg_rocklin_*.csv'), ids)[None, :]

        else:
            raise KeyError(f'Unknown model: {m}')

        nan_frac = float(np.mean(~np.isfinite(out[m])))
        if nan_frac > 0.01:
            print(f'[rocklin {"canonical" if canonical else "hr"}] WARNING: {m} has {nan_frac:.2%} non-finite predictions!')
        else:
            print(f'[rocklin {"canonical" if canonical else "hr"}] loaded {m:20s}: shape={out[m].shape}, nan={nan_frac:.4%}')

    return out


def eval_rocklin_by_k(
    u: pd.DataFrame,
    preds_map: dict[str, np.ndarray],
    model_list: list[str],
    *,
    canonical: bool,
    B: int,
    seed: int,
) -> tuple[pd.DataFrame, list[dict]]:
    y_all = u['y'].to_numpy(float)
    dg_all = u['dG_wt'].to_numpy(float)
    nm_all = u['n_mut'].to_numpy(int)
    sc_all = u['code_wt'].astype(str).to_numpy()
    active_models = [m for m in model_list if m in preds_map]

    # Identify matched scaffolds carrying >=10 variants at EVERY k in {1, 2, 3}
    matched_wts: set[str] | None = None
    for _, _, kv in ROCKLIN_BINS:
        vc = pd.Series(sc_all[(nm_all == kv) & np.isfinite(y_all)]).value_counts()
        ks = set(vc[vc >= MIN_WT_VARIANTS].index.astype(str))
        matched_wts = ks if matched_wts is None else (matched_wts & ks)
    matched_wts = matched_wts or set()
    print(f'[rocklin {"canonical" if canonical else "hr"}] matched scaffolds (>=10 at all k=1,2,3): {len(matched_wts)}')

    rows: list[dict] = []
    bin_meta: list[dict] = []

    for bi, (bkey, blabel, kv) in enumerate(ROCKLIN_BINS):
        idx = np.flatnonzero((nm_all == kv) & np.isfinite(y_all))
        y = y_all[idx]
        dg = dg_all[idx]
        sc = sc_all[idx]
        code, uniq = pd.factorize(sc)
        code = code.astype(np.int64)
        n_scaf = len(uniq)
        cnt = np.bincount(code, minlength=n_scaf)
        big = cnt >= MIN_WT_VARIANTS
        big5 = cnt >= 5
        matched_mask = np.array([str(w) in matched_wts for w in uniq], dtype=bool)
        n_big = int(big.sum())

        rng_sc = np.random.default_rng(seed + 100 * bi)
        counts_w = rng_sc.multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B).astype(float)

        bin_meta.append(dict(bin=bkey, label=blabel, n_variants=len(idx), n_wts_ge10=n_big, n_wts_total=n_scaf))
        for mi, m in enumerate(active_models):
            pm = preds_map[m][:, idx]
            ns = pm.shape[0]
            V_full = np.column_stack([p04._scaffold_rho_per_seed(code, n_scaf, pm[s], y) for s in range(ns)])
            V_big = V_full[big]
            rng_s = np.random.default_rng(seed + 100 * bi + 1000 + mi)
            sw = _seed_weights(rng_s, ns, B)
            pt, reps = boot_domain_seeds(V_big, B=B, counts=counts_w, seed_weights=sw)
            lo_ci, hi_ci = np.nanquantile(reps, [0.025, 0.975])
            per_seed_means = [float(np.nanmean(V_big[:, s])) for s in range(ns)]

            per_wt5 = float(np.nanmean(V_full[big5]))
            per_wt_matched = float(np.nanmean(V_full[matched_mask])) if matched_mask.any() else np.nan
            pool_raw = float(np.mean([_safe_rho(pm[s], y) for s in range(ns)]))
            rmse_raw = float(np.mean([_safe_rmse(pm[s], y) for s in range(ns)]))
            if m in KCAL_MODELS:
                linked_seeds = [linked(pm[s], dg, **TOBIT) for s in range(ns)]
                pool_lnk = float(np.mean([_safe_rho(ls, y) for ls in linked_seeds]))
                rmse_lnk = float(np.mean([_safe_rmse(ls, y) for ls in linked_seeds]))
                R_full = np.column_stack([_scaffold_rmse_per_seed(code, n_scaf, linked_seeds[s], y) for s in range(ns)])
                R_big = R_full[big]
                pt_r, reps_r = boot_domain_seeds(R_big, B=B, counts=counts_w, seed_weights=sw)
                r_lo_ci, r_hi_ci = np.nanquantile(reps_r, [0.025, 0.975])
                per_seed_r_means = [float(np.nanmean(R_big[:, s])) for s in range(ns)]
                r_sd = float(np.std(per_seed_r_means, ddof=1)) if ns > 1 else 0.0
            else:
                pool_lnk = np.nan
                rmse_lnk = np.nan
                pt_r = np.nan
                r_sd = np.nan
                r_lo_ci = np.nan
                r_hi_ci = np.nan

            rows.append(dict(
                panel='b_rocklin_denovo',
                split='canonical' if canonical else 'hr',
                bin=bkey,
                model=m,
                metric='mean_per_wt_spearman_rho_ge10',
                n_variants=int(np.isfinite(pm).all(axis=0).sum()),
                n_units=n_big,
                n_seeds=ns,
                rho=float(pt),
                rho_seed_sd=float(np.std(per_seed_means, ddof=1)) if ns > 1 else 0.0,
                ci95_lo=float(lo_ci),
                ci95_hi=float(hi_ci),
                rmse_raw=rmse_raw,
                rmse_tobit_linked=rmse_lnk,
                rmse_tobit_per_wt=float(pt_r) if np.isfinite(pt_r) else np.nan,
                rmse_tobit_per_wt_seed_sd=r_sd,
                rmse_tobit_per_wt_ci95_lo=float(r_lo_ci) if np.isfinite(r_lo_ci) else np.nan,
                rmse_tobit_per_wt_ci95_hi=float(r_hi_ci) if np.isfinite(r_hi_ci) else np.nan,
                per_wt_ge5=per_wt5,
                per_wt_matched_ge10=per_wt_matched,
                n_wts_matched=len(matched_wts),
                pooled_rho_raw=pool_raw,
                pooled_rho_tobit_linked=pool_lnk,
                B=B,
            ))

    return pd.DataFrame(rows), bin_meta


# ----------------------------------------------------------------------------------------------
# Plotting (Rule 7 clean SI figure: NO suptitle, NO embedded captions/footnotes)
# ----------------------------------------------------------------------------------------------
def plot_figure(
    df_a: pd.DataFrame,
    meta_a: list[dict],
    df_b: pd.DataFrame,
    meta_b: list[dict],
    model_list: list[str],
    out_stem: Path,
    *,
    canonical: bool,
) -> None:
    n_m = len(model_list)
    fig_w, fig_h = (12.8, 8.8) if canonical else (12.4, 8.5)
    fig, axes = plt.subplots(
        2, 2, figsize=(fig_w, fig_h),
        gridspec_kw=dict(width_ratios=[1.18, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.24),
        facecolor='white',
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    handles_map: dict[str, object] = {}

    # Panel a: EXT12_DDG pooled rho(k)
    xs_a = np.arange(len(meta_a), dtype=float)
    dodge_a = np.linspace(-0.20, 0.20, n_m)
    for mi, m in enumerate(model_list):
        st = MODEL_STYLES[m]
        sub = df_a[df_a['model'] == m].set_index('bin').reindex([bm['bin'] for bm in meta_a])
        yv = sub['rho'].to_numpy(float)
        lo = yv - sub['ci95_lo'].to_numpy(float)
        hi = sub['ci95_hi'].to_numpy(float) - yv
        xv = xs_a + dodge_a[mi]
        eb = ax_a.errorbar(
            xv, yv, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
            fmt=st['marker'], color=st['color'], linestyle=st['ls'],
            linewidth=st['lw'], markersize=st['ms'],
            markerfacecolor=st['color'], markeredgecolor='white', markeredgewidth=0.55,
            elinewidth=1.0, capsize=2.0, capthick=0.9,
            alpha=0.96 if m == 'ESM-MSR' else 0.88,
            zorder=st['zorder'],
        )
        disp_lbl = f'{m} (a, c only)' if m == 'IFUM (ESMFold)*' else m
        handles_map[m] = (eb, disp_lbl)

    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels([bm['label'] for bm in meta_a], fontsize=9.2)
    ax_a.set_xlim(-0.42, len(meta_a) - 0.58)
    y_min_a = min(float(df_a['ci95_lo'].min()), 0.0)
    y_max_a = float(df_a['ci95_hi'].max())
    if y_min_a < 0.0:
        ax_a.axhline(0.0, color='#999999', lw=0.8, ls=':', zorder=1)
    ax_a.set_ylim(min(-0.08, y_min_a - 0.04) if y_min_a < 0.05 else max(0.0, y_min_a - 0.05), min(0.95, y_max_a + 0.06))
    ax_a.set_ylabel("Pooled Spearman's ρ (external ΔΔG)", fontsize=10.2)
    ax_a.grid(axis='y', color=style.GRID, lw=0.65, zorder=0)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.tick_params(axis='y', labelsize=9.2)

    # Panel b: Rocklin de novo per-WT rho(k)
    active_b = [m for m in model_list if m in set(df_b['model'])]
    xs_b = np.arange(len(meta_b), dtype=float)
    dodge_b = np.linspace(-0.18, 0.18, len(active_b))
    for mi, m in enumerate(active_b):
        st = MODEL_STYLES[m]
        sub = df_b[df_b['model'] == m].set_index('bin').reindex([bm['bin'] for bm in meta_b])
        yv = sub['rho'].to_numpy(float)
        lo = yv - sub['ci95_lo'].to_numpy(float)
        hi = sub['ci95_hi'].to_numpy(float) - yv
        xv = xs_b + dodge_b[mi]
        ax_b.errorbar(
            xv, yv, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
            fmt=st['marker'], color=st['color'], linestyle=st['ls'],
            linewidth=st['lw'], markersize=st['ms'],
            markerfacecolor=st['color'], markeredgecolor='white', markeredgewidth=0.55,
            elinewidth=1.0, capsize=2.0, capthick=0.9,
            alpha=0.96 if m == 'ESM-MSR' else 0.88,
            zorder=st['zorder'],
        )

    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels([bm['label'] for bm in meta_b], fontsize=9.2)
    ax_b.set_xlim(-0.42, len(meta_b) - 0.58)
    y_min_b = float(df_b['ci95_lo'].min())
    y_max_b = float(df_b['ci95_hi'].max())
    ax_b.set_ylim(max(0.0, y_min_b - 0.03), y_max_b + 0.035)
    ax_b.set_ylabel("Mean per-WT Spearman's ρ (Rocklin de novo)", fontsize=10.2)
    ax_b.grid(axis='y', color=style.GRID, lw=0.65, zorder=0)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.tick_params(axis='y', labelsize=9.2)

    # Panel c: EXT12_DDG pooled raw RMSE(k) (calibrated kcal/mol models only)
    kcal_c = [m for m in model_list if m in KCAL_MODELS]
    dodge_c = np.linspace(-0.18, 0.18, len(kcal_c))
    df_c = df_a[df_a['model'].isin(kcal_c)]
    for mi, m in enumerate(kcal_c):
        st = MODEL_STYLES[m]
        sub = df_c[df_c['model'] == m].set_index('bin').reindex([bm['bin'] for bm in meta_a])
        yv = sub['rmse_raw'].to_numpy(float)
        lo = yv - sub['rmse_raw_ci95_lo'].to_numpy(float)
        hi = sub['rmse_raw_ci95_hi'].to_numpy(float) - yv
        xv = xs_a + dodge_c[mi]
        ax_c.errorbar(
            xv, yv, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
            fmt=st['marker'], color=st['color'], linestyle=st['ls'],
            linewidth=st['lw'], markersize=st['ms'],
            markerfacecolor=st['color'], markeredgecolor='white', markeredgewidth=0.55,
            elinewidth=1.0, capsize=2.0, capthick=0.9,
            alpha=0.96 if m == 'ESM-MSR' else 0.88,
            zorder=st['zorder'],
        )

    ax_c.set_xticks(xs_a)
    ax_c.set_xticklabels(
        [f"{bm['label']}\n(n={bm['n_variants']:,}; {bm['n_clusters']} cl.)" for bm in meta_a],
        fontsize=8.6,
    )
    ax_c.set_xlim(-0.42, len(meta_a) - 0.58)
    y_min_c = float(df_c['rmse_raw_ci95_lo'].min())
    y_max_c = float(df_c['rmse_raw_ci95_hi'].max())
    ax_c.set_ylim(max(0.0, y_min_c - 0.12), y_max_c + 0.16)
    ax_c.set_ylabel('Pooled raw RMSE (kcal/mol)', fontsize=10.2)
    ax_c.grid(axis='y', color=style.GRID, lw=0.65, zorder=0)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.tick_params(axis='y', labelsize=9.2)

    # Panel d: Rocklin de novo mean per-WT Tobit-linked RMSE(k) (calibrated kcal/mol models only)
    kcal_d = [m for m in active_b if m in KCAL_MODELS]
    dodge_d = np.linspace(-0.16, 0.16, len(kcal_d))
    df_d = df_b[df_b['model'].isin(kcal_d)]
    for mi, m in enumerate(kcal_d):
        st = MODEL_STYLES[m]
        sub = df_d[df_d['model'] == m].set_index('bin').reindex([bm['bin'] for bm in meta_b])
        yv = sub['rmse_tobit_per_wt'].to_numpy(float)
        lo = yv - sub['rmse_tobit_per_wt_ci95_lo'].to_numpy(float)
        hi = sub['rmse_tobit_per_wt_ci95_hi'].to_numpy(float) - yv
        xv = xs_b + dodge_d[mi]
        ax_d.errorbar(
            xv, yv, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
            fmt=st['marker'], color=st['color'], linestyle=st['ls'],
            linewidth=st['lw'], markersize=st['ms'],
            markerfacecolor=st['color'], markeredgecolor='white', markeredgewidth=0.55,
            elinewidth=1.0, capsize=2.0, capthick=0.9,
            alpha=0.96 if m == 'ESM-MSR' else 0.88,
            zorder=st['zorder'],
        )

    ax_d.set_xticks(xs_b)
    ax_d.set_xticklabels(
        [f"{bm['label']}\n(n={bm['n_variants']:,}; {bm['n_wts_ge10']} WTs)" for bm in meta_b],
        fontsize=8.6,
    )
    ax_d.set_xlim(-0.42, len(meta_b) - 0.58)
    y_min_d = float(df_d['rmse_tobit_per_wt_ci95_lo'].min())
    y_max_d = float(df_d['rmse_tobit_per_wt_ci95_hi'].max())
    ax_d.set_ylim(max(0.0, y_min_d - 0.04), y_max_d + 0.05)
    ax_d.set_ylabel('Mean per-WT Tobit-linked RMSE (kcal/mol)', fontsize=10.2)
    ax_d.grid(axis='y', color=style.GRID, lw=0.65, zorder=0)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.tick_params(axis='y', labelsize=9.2)

    # Legend above subplots (clean, zero overlap with panel letters)
    legend_handles = [handles_map[m][0] for m in model_list]
    legend_labels = [handles_map[m][1] for m in model_list]
    top_margin = 0.865
    fig.subplots_adjust(left=0.068, right=0.985, top=top_margin, bottom=0.090)
    ncol = 5 if canonical else 4
    fig.legend(
        legend_handles, legend_labels,
        loc='upper center', bbox_to_anchor=(0.525, 0.985),
        ncol=ncol, frameon=False, fontsize=8.8 if canonical else 9.0,
        handlelength=2.3, columnspacing=1.35, handletextpad=0.55,
    )

    fig.canvas.draw()
    pa = ax_a.get_position()
    pb = ax_b.get_position()
    pc = ax_c.get_position()
    pd_pos = ax_d.get_position()
    fig.text(pa.x0 - 0.048, pa.y1 + 0.032, 'a', ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(pb.x0 - 0.048, pb.y1 + 0.032, 'b', ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(pc.x0 - 0.048, pc.y1 + 0.032, 'c', ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(pd_pos.x0 - 0.048, pd_pos.y1 + 0.032, 'd', ha='left', va='top', fontsize=14, fontweight='bold')

    style.save(fig, out_stem)
    plt.close(fig)


def write_annotation(
    path: Path,
    df_a: pd.DataFrame,
    meta_a: list[dict],
    df_b: pd.DataFrame,
    meta_b: list[dict],
    *,
    canonical: bool,
    B: int,
) -> None:
    title = (
        'Supplementary Figure — Ranking accuracy and RMSE versus mutation count k (Canonical MegaScale retrains, IFUM-ESMFold, and UniStab)'
        if canonical
        else 'Supplementary Figure — Ranking accuracy and RMSE versus mutation count k (Homology-Restricted main-text models)'
    )
    split_desc = (
        'Canonical MegaScale split (`mega_splits`), with both external datasets filtered strictly by the four-part '
        'sequence + structural homology rule against `mega_splits` train + val (270 parent domains). Includes '
        'UniStab* (trained on Canonical `mega_splits`; m.03 P.07 H.05 h.02 on PTMUL, M<.001 m.06 on M1261, '
        'H.20 h.04 on held-out Rocklin) and IFUM (ESMFold)* (trained on MegaScale Dataset2 MMseqs2-30% split, '
        '322 train + 86 merged val/test domains; evaluated on per-variant ESMFold mutant structures in panels a and c '
        'only because ESMFold mutant folding was not run on the 109k-variant Rocklin dataset).'
        if canonical
        else 'Homology-Restricted MegaScale split (`splits_oct06_capped`), showing the 8 clean main-text models '
        'in canonical roster order (zero-shot triangles, transfer-learned squares, physics-based Rosetta circle).'
    )
    a_counts = ', '.join(f"{bm['bin']}: n={bm['n_variants']:,} ({bm['n_clusters']} clusters)" for bm in meta_a)
    b_counts = ', '.join(f"{bm['bin']}: n={bm['n_variants']:,} ({bm['n_wts_ge10']} WTs >= 10 variants)" for bm in meta_b)
    lines = [
        title,
        '=' * len(title),
        '',
        split_desc,
        '',
        'Readout conventions (Rule 1 deployed singles-vs-multi routing; 3 seeds/replicates averaged per model where available):',
        '  - Singles (k = 1): WT-view / singles-trained head (ProSST WT-view, ProteinMPNN one-shot, ESM3-small-open '
        'independent-masked true zero-shot [pLDDT=1.0, calibration disabled], ESM-MSR WT-view, Mutate Everything Stage 1, '
        'ThermoMPNN, SPURS, Rosetta additive singles).',
        '  - Doubles (k = 2): Dual-view / doubles-trained head (ThermoMPNN-D used on k = 2; ProSST uses canonical WT-view additive throughout).',
        '  - Higher-order (k >= 3): Dual-view / multi-mutant head (ProSST uses canonical WT-view additive throughout); ThermoMPNN falls back to additive singles because '
        'ThermoMPNN-D models doubles only.',
        '  - Rosetta Cartesian ddG predictions are scaled by 1/2.94 (REU -> kcal/mol).',
        '  - Uncalibrated log-odds / log-likelihood zero-shot models (ProSST, ProteinMPNN, ESM3-small-open) are omitted '
        'from RMSE panels c and d because their scores are not on a physical kcal/mol scale without post-hoc linear rescaling.',
        '',
        f"a. Pooled Spearman's rho across EXT12_DDG (12 experimental ddG benchmarks: ssym, s461, k2369, k3822, s783, "
        f"s2648, q3421, s8754, s669, ptmul, ptmuld, m1261; s571 excluded [dTm in C]), mean-deduplicated per seed by "
        f"(code, mutation). Counts: {a_counts}. Error bars show 95% joint [protein-cluster x seed] bootstrap CIs (B = {B:,}).",
        '',
        f"b. Mean per-WT Spearman's rho across held-out Rocklin de novo designs (scaffolds with >= {MIN_WT_VARIANTS} "
        f"uncensored variants at each k). Counts: {b_counts}. Error bars show 95% joint [scaffold x seed] bootstrap CIs (B = {B:,}). "
        f"Matched-scaffold sensitivity (scaffolds with >=10 variants at all k=1,2,3) and pooled raw/Tobit-linked rho are "
        f"saved in the companion source-data CSV.",
        '',
        f"c. Pooled raw RMSE (kcal/mol) across the same EXT12_DDG bins as panel a, restricted to calibrated kcal/mol models. "
        f"Error bars show 95% joint [protein-cluster x seed] bootstrap CIs (B = {B:,}).",
        '',
        f"d. Mean per-WT Tobit-linked RMSE (kcal/mol; uniform parameter-free Clark observation link mapping latent ddG "
        f"through each scaffold's dG_wt and training-calibrated assay floor to the observed proteolysis scale, per Rule 6) "
        f"across the same held-out Rocklin de novo scaffolds (>= {MIN_WT_VARIANTS} uncensored variants at each k) as panel b, "
        f"restricted to calibrated kcal/mol models. Both raw and Tobit-linked pooled RMSE are saved in the companion source-data CSV.",
        '',
        'Summary — Panel a (external ddG, pooled rho):',
    ]
    for m in df_a['model'].unique():
        sub = df_a[df_a['model'] == m].set_index('bin')
        vals = ', '.join(f"{bk}={sub.loc[bk, 'rho']:.3f} [{sub.loc[bk, 'ci95_lo']:.3f},{sub.loc[bk, 'ci95_hi']:.3f}]" for bk, _, _, _ in THERMO_BINS)
        lines.append(f'  - {m:21s}: {vals}')
    lines.append('')
    lines.append('Summary — Panel b (Rocklin de novo, mean per-WT rho, >=10 variants):')
    for m in df_b['model'].unique():
        sub = df_b[df_b['model'] == m].set_index('bin')
        vals = ', '.join(
            f"{bk}={sub.loc[bk, 'rho']:.3f} [{sub.loc[bk, 'ci95_lo']:.3f},{sub.loc[bk, 'ci95_hi']:.3f}] (matched={sub.loc[bk, 'per_wt_matched_ge10']:.3f})"
            for bk, _, _ in ROCKLIN_BINS
        )
        lines.append(f'  - {m:21s}: {vals}')
    lines.append('')
    lines.append('Summary — Panel c (external ddG, pooled raw RMSE, kcal/mol):')
    for m in df_a[df_a['model'].isin(KCAL_MODELS)]['model'].unique():
        sub = df_a[df_a['model'] == m].set_index('bin')
        vals = ', '.join(f"{bk}={sub.loc[bk, 'rmse_raw']:.3f} [{sub.loc[bk, 'rmse_raw_ci95_lo']:.3f},{sub.loc[bk, 'rmse_raw_ci95_hi']:.3f}]" for bk, _, _, _ in THERMO_BINS)
        lines.append(f'  - {m:21s}: {vals}')
    lines.append('')
    lines.append('Summary — Panel d (Rocklin de novo, mean per-WT Tobit-linked RMSE, kcal/mol, >=10 variants):')
    for m in df_b[df_b['model'].isin(KCAL_MODELS)]['model'].unique():
        sub = df_b[df_b['model'] == m].set_index('bin')
        vals = ', '.join(f"{bk}={sub.loc[bk, 'rmse_tobit_per_wt']:.3f} [{sub.loc[bk, 'rmse_tobit_per_wt_ci95_lo']:.3f},{sub.loc[bk, 'rmse_tobit_per_wt_ci95_hi']:.3f}]" for bk, _, _ in ROCKLIN_BINS)
        lines.append(f'  - {m:21s}: {vals}')
    atomic_write_text(path, '\n'.join(lines) + '\n')


def run_variant(*, canonical: bool, B: int) -> None:
    tag = 'canonical' if canonical else 'hr'
    model_list = CANONICAL_MODELS if canonical else HR_MODELS
    out_supp = results_dir('supplementary_figs')
    ann_dir = out_supp / 'annotations'
    src_dir = out_supp / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n================ BUILDING MUTATION-COUNT SCALING ({tag.upper()}, B={B}) ================', flush=True)
    dedup, preds_2d = load_dedup_thermo(model_list, canonical=canonical)
    print(f'[thermo {tag}] deduplicated N={len(dedup):,}, clusters={dedup["cluster"].nunique()}', flush=True)
    df_a, meta_a = eval_thermo_by_k(dedup, preds_2d, model_list, B=B, seed=500 if canonical else 100)

    # Panel b: Rocklin de novo
    fr_rk = load_mgnify('FINAL_p0', 'rdenovo')
    sp = fr_rk.spine
    if canonical:
        clean_wts = mega_heldout_ids('rocklin_denovo')
        keep = sp['use'].to_numpy(bool) & sp['code_wt'].astype(str).isin(clean_wts).to_numpy(bool)
    else:
        ex_hr = excluded('rocklin_denovo')
        keep = sp['use'].to_numpy(bool) & ~sp['code_wt'].astype(str).isin(ex_hr).to_numpy(bool)
    u_rk = sp.loc[keep].reset_index(drop=True)
    print(f'[rocklin {tag}] held-out N={len(u_rk):,}, WTs={u_rk["code_wt"].nunique()}', flush=True)
    rk_preds = load_rocklin_models(u_rk, model_list, canonical=canonical)
    df_b, meta_b = eval_rocklin_by_k(u_rk, rk_preds, model_list, canonical=canonical, B=B, seed=600 if canonical else 200)

    stem = out_supp / f'_mutation_count_scaling_{tag}'
    plot_figure(df_a, meta_a, df_b, meta_b, model_list, stem, canonical=canonical)

    src_df = pd.concat([df_a, df_b], ignore_index=True)
    atomic_to_csv(src_df, src_dir / f'_mutation_count_scaling_{tag}.csv', index=False, float_format='%.5f')
    write_annotation(ann_dir / f'_mutation_count_scaling_{tag}.txt', df_a, meta_a, df_b, meta_b, canonical=canonical, B=B)

    print(f'Saved: {stem}.png, {stem}.pdf', flush=True)
    print(df_a[['bin', 'model', 'n_variants', 'n_units', 'rho', 'ci95_lo', 'ci95_hi', 'rmse_raw', 'rmse_raw_ci95_lo', 'rmse_raw_ci95_hi']].to_string(index=False))
    print(df_b[['bin', 'model', 'n_variants', 'n_units', 'rho', 'ci95_lo', 'ci95_hi', 'rmse_tobit_per_wt', 'rmse_tobit_per_wt_ci95_lo', 'rmse_tobit_per_wt_ci95_hi', 'per_wt_matched_ge10']].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description='Build mutation-count scaling figures (HR and Canonical)')
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default 100 for draft tier)')
    ap.add_argument('--only', choices=('all', 'hr', 'canonical'), default='all')
    args = ap.parse_args()
    if args.only in ('all', 'hr'):
        run_variant(canonical=False, B=args.B)
    if args.only in ('all', 'canonical'):
        run_variant(canonical=True, B=args.B)


if __name__ == '__main__':
    main()

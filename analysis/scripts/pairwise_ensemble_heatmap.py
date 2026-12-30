#!/usr/bin/env python3
"""Pairwise calibrated-ensemble heatmaps with paired bootstrap p-values across 4 benchmarks:
  a. Homology-Restricted MegaScale test set (33 domains, n = 48,740 uncensored variants)
  b. Held-out Domainome (436 domains, n = 451,569 uncensored singles)
  c. Held-out ProteinGym (176 unseen assays, 162 (UniProt, Selection Type) units, 5-category macro avg)
  d. External Thermostability assays pooled & deduplicated (all 12 experimental ΔΔG sets: Ssym, S461, S669,
     K2369, K3822, S783, S2648, Q3421, S8754, PTMUL, PTMUL-D, M1261; n = 10,123 unique pairs across 444 clusters)

Calibration:
  - Uncalibrated zero-shot models (ProSST, ProteinMPNN, ESM3-small-open) are mapped onto the
    kcal/mol stability scale via out-of-sample mean/SD scale-range matching fitted strictly on
    the Homology-Restricted MegaScale validation set (23 libraries):
        pred_cal = (sigma_y_val / sigma_x_val) * (pred - mu_x_val) + mu_y_val
    fitted on uncensored validation singles + doubles (n = 34,957) for mixed singles/multi
    benchmarks and uncensored validation singles (n = 26,535) for singles-only benchmarks.
  - All supervised kcal/mol models retain their calibrated kcal/mol predictions (Rosetta scaled
    by 1/2.94 REU -> kcal/mol; ESM-MSR & ESM-MSR sigma = 0.5 Tobit-linked on MegaScale test).

Cell contents:
  - Diagonal (i, i): single-model metric averaged across replicate seeds (matching Figs. 1b, 3a, 3b).
  - Off-diagonal (i, j): equal-weight 50/50 ensemble metric 0.5 * (pred_{i,s_i} + pred_{j,s_j})
    averaged over all replicate seed pairs (s_i, s_j), with the one-sided paired bootstrap
    intersection-union p-value for improvement over the better constituent model
        p_ij = max( p(rho_ij > rho_i), p(rho_ij > rho_j) )
    printed underneath (bold / highlighted when p < 0.05).

Usage:
    # Draft (B = 100, fast; mandatory for first-time inspection):
    PYTHONPATH=src:analysis:. python analysis/scripts/pairwise_ensemble_heatmap.py --fast

    # Pre-publication (B = 1,000):
    PYTHONPATH=src:analysis:. python analysis/scripts/pairwise_ensemble_heatmap.py --B 1000

    # Re-render from cached matrices/p-values:
    PYTHONPATH=src:analysis:. python analysis/scripts/pairwise_ensemble_heatmap.py --plot-only
"""
from __future__ import annotations

import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import SpearmanEngine
from msr_analysis.data import Frame, load_frame
from msr_analysis.external import EXT12_DDG as _EXT12_DDG_TUPLE
from msr_analysis.paths import (
    ESM3_S0_PGYM_COMB,
    ESM3_S0_PGYM_WT,
    PGYM_REF_CSV,
    PUBLIC,
    RETRAINED,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
)
from msr_analysis.proteingym import PG_CATEGORIES, _comb_csv_path, _wt_csv_path, pgym_reference
from msr_analysis.tobit import linked

SEEDS = (1, 2, 3)

MIN_N = 10
EXT12_DDG = list(_EXT12_DDG_TUPLE)
MULTI_THERMO_SETS = frozenset({'ptmul', 'ptmuld', 'm1261'})


def canonical_thermo_id(codes: np.ndarray, muts: np.ndarray) -> np.ndarray:
    """Canonical (PDB, sorted-mutation) chain-agnostic deduplication key across experimental ΔΔG datasets (10,123-variant pool)."""
    out = []
    for c, m in zip(codes, muts):
        ms = str(m)
        cm = ':'.join(sorted(ms.split(':'))) if ':' in ms else ms
        out.append(f'{str(c).upper()}_{cm}')
    return np.asarray(out, dtype=object)

DISPLAY_SHORT = {
    'ProSST': 'ProSST',
    'ProteinMPNN': 'ProteinMPNN',
    'ESM3-small-open': 'ESM3-small-open',
    'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5',
    'ESM-MSR': 'ESM-MSR',
    'MutateEverything': 'Mutate Everything',
    'ThermoMPNN': 'ThermoMPNN',
    'SPURS': 'SPURS',
    'GeoDDG-3D': 'GeoDDG-3D',
    'Rosetta': 'Rosetta',
    'ESM3ΔG': 'ESM3ΔG',
}

MEGA_MODELS = [
    'ProSST', 'ProteinMPNN', 'ESM3-small-open',
    'ESM-MSR σ=0.5', 'ESM-MSR', 'MutateEverything', 'ThermoMPNN', 'SPURS',
    'GeoDDG-3D', 'Rosetta',
]
DOM_MODELS = [
    'ProSST', 'ProteinMPNN', 'ESM3-small-open',
    'ESM-MSR σ=0.5', 'ESM-MSR', 'MutateEverything', 'ThermoMPNN', 'SPURS',
    'GeoDDG-3D', 'ESM3ΔG',
]
ALL11_MODELS = [
    'ProSST', 'ProteinMPNN', 'ESM3-small-open',
    'ESM-MSR σ=0.5', 'ESM-MSR', 'MutateEverything', 'ThermoMPNN', 'SPURS',
    'GeoDDG-3D', 'Rosetta', 'ESM3ΔG',
]
MGNIFY_MODELS = [
    'ProSST', 'ProteinMPNN', 'ESM3-small-open',
    'ESM-MSR σ=0.5', 'ESM-MSR', 'ThermoMPNN', 'SPURS',
    'GeoDDG-3D', 'ESM3ΔG',
]
ROCKLIN_MODELS = list(ALL11_MODELS)

# Shared worker states for ProcessPoolExecutor (fork-friendly on Linux)
_DOM_STATE: dict = {}
_PGYM_STATE: dict = {}
_THERMO_STATE: dict = {}
_MG_STATE: dict = {}


# --------------------------------------------------------------------------------------------------
# Helpers: extraction, zero-shot calibration, formatting
# --------------------------------------------------------------------------------------------------
def _extract_model_seeds(fr: Frame, m_name: str, *, singles_only: bool, tobit_msr: bool) -> np.ndarray:
    m = M.BY_NAME[m_name]
    sp = fr.spine
    if (
        singles_only
        or 'n_mut' not in sp.columns
        or m.single == m.multi
        or m.multi not in fr.preds
        or m_name == 'ProSST'
    ):
        arr = np.asarray(fr.preds[m.single], dtype=np.float64)
    else:
        n1 = (sp['n_mut'] == 1).to_numpy()
        arr = np.where(n1[None, :], fr.preds[m.single], fr.preds[m.multi]).astype(np.float64)
    if tobit_msr and m_name.startswith('ESM-MSR') and 'dG_wt' in sp.columns:
        arr = linked(arr, sp['dG_wt'].to_numpy(dtype=np.float64))
    return arr


def _fit_zeroshot_zmatch(fr_val: Frame, *, singles_only: bool) -> dict[str, tuple[float, float]]:
    sp = fr_val.spine
    use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
    if singles_only and 'n_mut' in sp.columns:
        use = use & (sp['n_mut'] == 1).to_numpy()
    y_v = sp['y'].to_numpy(dtype=np.float64)[use]
    ym, ys = float(np.mean(y_v)), float(np.std(y_v))

    params: dict[str, tuple[float, float]] = {}
    for m_name in M.ZEROSHOT:
        arr = _extract_model_seeds(fr_val, m_name, singles_only=singles_only, tobit_msr=False)
        vals = arr[:, use].ravel()
        vals = vals[np.isfinite(vals)]
        a = ys / float(np.std(vals))
        b = ym - a * float(np.mean(vals))
        params[m_name] = (float(a), float(b))
    return params


def _safe_rho(p: np.ndarray, y: np.ndarray, min_n: int = 3) -> float:
    ok = np.isfinite(p) & np.isfinite(y)
    if ok.sum() < min_n:
        return np.nan
    pv, yv = p[ok], y[ok]
    if np.ptp(pv) == 0.0 or np.ptp(yv) == 0.0:
        return np.nan
    r = float(spearmanr(pv, yv)[0])
    return r if np.isfinite(r) else np.nan


def _fmt_p_cell(p: float, B: int) -> str:
    """Compact cell-friendly p-value string respecting bootstrap resolution 1/(B+1)."""
    if not np.isfinite(p):
        return '—'
    floor_p = 1.0 / (B + 1)
    if p <= floor_p + 1e-12:
        if B >= 1000:
            return 'p<.001'
        return 'p<.01'
    if p < 0.001:
        return 'p<.001'
    if p < 0.01:
        return f'p={p:.3f}'.replace('0.', '.')
    if p < 0.995:
        return f'p={p:.2f}'.replace('0.', '.')
    return 'p=1.0'


def _fmt_p_text(p: float, B: int) -> str:
    if not np.isfinite(p):
        return 'n.a.'
    floor_p = 1.0 / (B + 1)
    if p <= floor_p + 1e-12:
        return f'<{1.0 / B:.0e}' if B >= 1000 else '<0.01'
    if p < 0.001:
        return f'{p:.1e}'
    return f'{p:.4f}'


def _paired_pvalues_from_boot(
    pt: np.ndarray,
    boot_mat: np.ndarray,
    models: list[str],
    exclude_overall: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute one-sided paired bootstrap p-values from boot_mat of shape (B, n, n).

    Returns:
      - p_pair: (n, n) intersection-union p-value max(p(rho_ij > rho_i), p(rho_ij > rho_j))
      - p_overall: (n, n) one-sided p-value p(rho_ij > rho_{best_clean_single})
      - best_single_name: name of highest-scoring clean single model
    """
    B, n, _ = boot_mat.shape
    excl = exclude_overall or set()
    diag = np.diag(pt)
    clean_idx = [i for i, m in enumerate(models) if m not in excl]
    best_idx = max(clean_idx, key=lambda i: diag[i])

    p_pair = np.full((n, n), np.nan, dtype=np.float64)
    p_overall = np.full((n, n), np.nan, dtype=np.float64)
    b_best = boot_mat[:, best_idx, best_idx]

    for i in range(n):
        for j in range(i + 1, n):
            b_ij = boot_mat[:, i, j]
            b_ii = boot_mat[:, i, i]
            b_jj = boot_mat[:, j, j]
            ok_i = np.isfinite(b_ij) & np.isfinite(b_ii)
            ok_j = np.isfinite(b_ij) & np.isfinite(b_jj)
            pi = (1.0 + float(np.sum(b_ij[ok_i] <= b_ii[ok_i]))) / (float(ok_i.sum()) + 1.0) if ok_i.any() else np.nan
            pj = (1.0 + float(np.sum(b_ij[ok_j] <= b_jj[ok_j]))) / (float(ok_j.sum()) + 1.0) if ok_j.any() else np.nan
            p_iu = max(pi, pj) if (np.isfinite(pi) and np.isfinite(pj)) else np.nan
            p_pair[i, j] = p_pair[j, i] = p_iu

            ok_o = np.isfinite(b_ij) & np.isfinite(b_best)
            po = (1.0 + float(np.sum(b_ij[ok_o] <= b_best[ok_o]))) / (float(ok_o.sum()) + 1.0) if ok_o.any() else np.nan
            p_overall[i, j] = p_overall[j, i] = po
    return p_pair, p_overall, models[best_idx]


# --------------------------------------------------------------------------------------------------
# 1 & 2. Per-domain benchmarks (MegaScale test & Held-out Domainome)
# --------------------------------------------------------------------------------------------------
def _dom_pair_worker(pair: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    """Return per-domain Spearman tensor of shape (n_domains, ns_i, ns_j) for pair (i, j)."""
    i, j = pair
    preds_u = _DOM_STATE['preds_u']
    y_u = _DOM_STATE['y_u']
    grp_slices = _DOM_STATE['grp_slices']
    nd = len(grp_slices)
    Ai = preds_u[i]
    ns_i = Ai.shape[0]
    if i == j:
        out = np.full((nd, ns_i), np.nan, dtype=np.float64)
        for d_i, idx in enumerate(grp_slices):
            yi = y_u[idx]
            for si in range(ns_i):
                out[d_i, si] = _safe_rho(Ai[si, idx], yi, min_n=MIN_N)
        return i, j, out
    Aj = preds_u[j]
    ns_j = Aj.shape[0]
    out = np.full((nd, ns_i, ns_j), np.nan, dtype=np.float64)
    for d_i, idx in enumerate(grp_slices):
        yi = y_u[idx]
        for si in range(ns_i):
            pi = Ai[si, idx]
            for sj in range(ns_j):
                out[d_i, si, sj] = _safe_rho(0.5 * (pi + Aj[sj, idx]), yi, min_n=MIN_N)
    return i, j, out


def compute_domain_benchmark(
    fr: Frame,
    models: list[str],
    cal_params: dict[str, tuple[float, float]],
    *,
    singles_only: bool,
    tobit_msr: bool,
    B: int,
    seed: int,
    workers: int,
    cache_pkl: Path | None = None,
    refresh_per_unit: bool = False,
) -> dict:
    """Compute exact per-domain pairwise rhos and joint [domain x seed] paired bootstrap."""
    sp = fr.spine
    use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
    y_u = sp['y'].to_numpy(dtype=np.float64)[use]
    grps_u = sp['group'].astype(str).to_numpy()[use]
    df_idx = pd.DataFrame({'g': grps_u, 'i': np.arange(len(grps_u))})
    grp_slices = [sub['i'].to_numpy() for _, sub in df_idx.groupby('g', sort=False) if len(sub) >= MIN_N]
    nd = len(grp_slices)
    n = len(models)

    per_unit = None
    n_seeds_by_m = None
    if cache_pkl is not None and cache_pkl.exists() and not refresh_per_unit:
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('models') == models and c.get('nd') == nd:
            per_unit = c['per_unit']
            n_seeds_by_m = c['n_seeds']

    if per_unit is None:
        preds_u = []
        n_seeds_by_m = []
        for m_name in models:
            arr = _extract_model_seeds(fr, m_name, singles_only=singles_only, tobit_msr=tobit_msr)
            if m_name in cal_params:
                a, b = cal_params[m_name]
                arr = a * arr + b
            arr_u = np.ascontiguousarray(arr[:, use], dtype=np.float64)
            preds_u.append(arr_u)
            n_seeds_by_m.append(int(arr_u.shape[0]))

        pairs = [(i, j) for i in range(n) for j in range(i, n)]
        _DOM_STATE['preds_u'] = preds_u
        _DOM_STATE['y_u'] = y_u
        _DOM_STATE['grp_slices'] = grp_slices

        per_unit = {}
        if workers > 1 and nd > 50:
            with ProcessPoolExecutor(max_workers=min(workers, len(pairs))) as ex:
                for i, j, arr in ex.map(_dom_pair_worker, pairs):
                    per_unit[(i, j)] = arr
        else:
            for pair in pairs:
                i, j, arr = _dom_pair_worker(pair)
                per_unit[(i, j)] = arr

        if cache_pkl is not None:
            atomic_pickle_dump({'models': models, 'nd': nd, 'n_seeds': n_seeds_by_m, 'per_unit': per_unit}, cache_pkl)

    # Point estimate matrix
    pt = np.full((n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        # Average over domains, then over seeds/seed-pairs
        val = float(np.nanmean(np.nanmean(arr, axis=0)))
        pt[i, j] = pt[j, i] = val

    # Joint [domain x seed] paired bootstrap
    rng = np.random.default_rng(seed)
    dom_w = rng.multinomial(nd, np.full(nd, 1.0 / nd), size=B).astype(np.float64)  # (B, nd)
    seed_w = {}
    for m_i, ns in enumerate(n_seeds_by_m):
        if ns > 1:
            seed_w[m_i] = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)  # (B, ns)
        else:
            seed_w[m_i] = np.ones((B, 1), dtype=np.float64)

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        if i == j:
            # arr: (nd, ns_i)
            valid = np.isfinite(arr).astype(np.float64)
            arr0 = np.where(np.isfinite(arr), arr, 0.0)
            num = dom_w @ arr0          # (B, ns_i)
            den = dom_w @ valid         # (B, ns_i)
            with np.errstate(invalid='ignore', divide='ignore'):
                dom_means = num / den   # (B, ns_i)
            draws = np.nansum(dom_means * seed_w[i], axis=1) / np.sum(np.isfinite(dom_means) * seed_w[i], axis=1)
            boot_mat[:, i, i] = draws
        else:
            # arr: (nd, ns_i, ns_j) -> reshape to (nd, ns_i * ns_j)
            ns_i, ns_j = arr.shape[1], arr.shape[2]
            flat = arr.reshape(nd, ns_i * ns_j)
            valid = np.isfinite(flat).astype(np.float64)
            flat0 = np.where(np.isfinite(flat), flat, 0.0)
            num = dom_w @ flat0         # (B, ns_i * ns_j)
            den = dom_w @ valid
            with np.errstate(invalid='ignore', divide='ignore'):
                dom_means = (num / den).reshape(B, ns_i, ns_j)
            sw_ij = seed_w[i][:, :, None] * seed_w[j][:, None, :]  # (B, ns_i, ns_j)
            fin = np.isfinite(dom_means)
            w_eff = np.where(fin, sw_ij, 0.0)
            draws = np.sum(np.where(fin, dom_means, 0.0) * w_eff, axis=(1, 2)) / np.sum(w_eff, axis=(1, 2))
            boot_mat[:, i, j] = boot_mat[:, j, i] = draws

    p_pair, p_overall, best_single = _paired_pvalues_from_boot(pt, boot_mat, models)
    return dict(
        models=models, pt=pt, p_pair=p_pair, p_overall=p_overall,
        best_single=best_single, n_units=nd, n_variants=int(use.sum()), B=B,
    )


# --------------------------------------------------------------------------------------------------
# 3. ProteinGym (176 held-out assays, 162 (UniProt, Selection Type) units, 5-category macro avg)
# --------------------------------------------------------------------------------------------------
def _pgym_assay_worker(dms: str) -> tuple[str, dict[tuple[int, int], np.ndarray], int]:
    """Load all 11 models for one ProteinGym assay and return pairwise rhos across seed pairs."""
    models = _PGYM_STATE['models']
    cal_s = _PGYM_STATE['cal_singles']
    cal_a = _PGYM_STATE['cal_all']
    ro_by_i = _PGYM_STATE['ro_by_i']
    dms_to_i = _PGYM_STATE['dms_to_i']

    tmp_sa1 = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
    dt = pd.read_csv(tmp_sa1, usecols=['mut_type_renumbered', 'mutant', 'n_mut', 'pred_single_additive', 'DMS_score'])
    n_rows = len(dt)
    y = dt['DMS_score'].to_numpy(dtype=np.float64)
    has_mm = bool((dt['n_mut'] > 1).any())
    has_dbl = bool((dt['n_mut'] == 2).any())
    mut_s = dt['mutant'].astype(str)
    ren_s = dt['mut_type_renumbered'].astype(str)
    cal = cal_a if has_mm else cal_s

    def _map_col(fp: Path, key_col: str, val_col: str, target_s: pd.Series, negate: bool = False) -> np.ndarray:
        d = pd.read_csv(fp, usecols=[key_col, val_col]).drop_duplicates(key_col)
        s = d.set_index(key_col)[val_col]
        v = target_s.map(s).to_numpy(dtype=np.float64)
        return -v if negate else v

    def _load_rowid(fp: Path) -> np.ndarray:
        arr = np.full(n_rows, np.nan, dtype=np.float64)
        if not fp.exists():
            return arr
        dg = pd.read_csv(fp, usecols=['row_id', 'pred'])
        rid = dg['row_id'].to_numpy(dtype=int)
        ok = (rid >= 0) & (rid < n_rows)
        arr[rid[ok]] = dg['pred'].to_numpy(dtype=np.float64)[ok]
        return arr

    # Load (n_seeds, n_rows) array per model in canonical order
    preds_list: list[np.ndarray] = []
    for m_name in models:
        if m_name == 'ProSST':
            v = _map_col(PUBLIC / 'proteingym_published' / f'{dms}.csv', 'mutant', 'ProSST-2048', mut_s)
            a, b = cal['ProSST']
            preds_list.append((a * v + b)[None, :])

        elif m_name == 'ProteinMPNN':
            runs = ('fast', 'fast_seed1', 'fast_seed2')
            arrs = []
            for rdir in runs:
                fp = PUBLIC / 'proteinmpnn/proteingym' / rdir / f'{dms}.csv'
                v = _map_col(fp, 'mutant', 'mpnn_score', mut_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            a, b = cal['ProteinMPNN']
            preds_list.append(a * np.vstack(arrs) + b)

        elif m_name == 'ESM3-small-open':
            e3_cb = ESM3_S0_PGYM_COMB / f'{dms}.csv'
            e3_wt = ESM3_S0_PGYM_WT / f'{dms}.csv'
            if has_mm and e3_cb.exists():
                v = _map_col(e3_cb, 'mut_type_renumbered', 'combined_pred', ren_s)
            elif e3_wt.exists():
                v = _map_col(e3_wt, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
            else:
                v = np.full(n_rows, np.nan)
            a, b = cal['ESM3-small-open']
            preds_list.append((a * v + b)[None, :])

        elif m_name in ('ESM-MSR σ=0.5', 'ESM-MSR'):
            sigma = 0.5 if '0.5' in m_name else 1.0
            arrs = []
            for k in SEEDS:
                fc = _comb_csv_path('FINAL_p0', k, dms, sigma) if has_mm else None
                if fc is not None and fc.exists():
                    v = _map_col(fc, 'mut_type_renumbered', 'combined_pred', ren_s)
                else:
                    fw = _wt_csv_path('FINAL_p0', k, dms, sigma, include_fallback_small=True)
                    v = _map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s) if (fw is not None and fw.exists()) else np.full(n_rows, np.nan)
                arrs.append(v)
            preds_list.append(np.vstack(arrs))

        elif m_name == 'MutateEverything':
            arrs = []
            for k in SEEDS:
                if has_mm:
                    fp = RETRAINED / f'mutate_everything/predictions/stage2/seed{k}/proteingym' / f'{dms}.csv'
                    if fp.exists():
                        dme = pd.read_csv(fp, usecols=['mut_info', 'ddg_pred'])
                        t_s = ren_s if dme['mut_info'].isin(set(ren_s)).mean() >= dme['mut_info'].isin(set(mut_s)).mean() else mut_s
                        s_map = dme.drop_duplicates('mut_info').set_index('mut_info')['ddg_pred']
                        v = -t_s.map(s_map).to_numpy(dtype=np.float64)
                    else:
                        v = np.full(n_rows, np.nan)
                else:
                    fp = RETRAINED / f'mutate_everything/predictions/stage1/seed{k}/proteingym' / f'{dms}.csv'
                    v = _map_col(fp, 'mut_type_renumbered', 'pred_combined', ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            preds_list.append(np.vstack(arrs))

        elif m_name == 'ThermoMPNN':
            arrs = []
            for k in SEEDS:
                if has_dbl:
                    fp = RETRAINED / f'thermompnn/predictions/epistatic_corrected/seed{k}/proteingym' / f'{dms}.csv'
                    if fp.exists():
                        dtd = pd.read_csv(fp, usecols=['mut_type_renumbered', 'n_mut', 'pred_single_additive', 'pred_combined']).drop_duplicates('mut_type_renumbered')
                        dtd['v'] = np.where(dtd['n_mut'] == 2, dtd['pred_combined'], dtd['pred_single_additive'])
                        v = ren_s.map(dtd.set_index('mut_type_renumbered')['v']).to_numpy(dtype=np.float64)
                    else:
                        v = np.full(n_rows, np.nan)
                else:
                    fp = RETRAINED / f'thermompnn/predictions/single_additive/seed{k}/proteingym' / f'{dms}.csv'
                    v = _map_col(fp, 'mut_type_renumbered', 'pred_single_additive', ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            preds_list.append(np.vstack(arrs))

        elif m_name == 'SPURS':
            scol = 'SPURS_multi' if has_mm else 'SPURS_single_additive'
            arrs = []
            for k in SEEDS:
                fp = RETRAINED / f'spurs/predictions/seed{k}/proteingym' / f'{dms}.csv'
                v = _map_col(fp, 'mut_type_renumbered', scol, ren_s) if fp.exists() else np.full(n_rows, np.nan)
                arrs.append(v)
            preds_list.append(np.vstack(arrs))

        elif m_name == 'GeoDDG-3D':
            preds_list.append(_load_rowid(PUBLIC / 'geoddg/faspr/proteingym' / f'{dms}.csv')[None, :])

        elif m_name == 'ESM3ΔG':
            preds_list.append(_load_rowid(PUBLIC / 'esm3dg/proteingym' / f'{dms}.csv')[None, :])

        elif m_name == 'Rosetta':
            # Rosetta scaled by 1/2.94; summed additively across constituent singles on multi-mutants
            idx_i = dms_to_i.get(dms, -1)
            rmaps = ro_by_i.get(idx_i)
            arrs = []
            for s_idx in range(3):
                if rmaps is None:
                    arrs.append(np.full(n_rows, np.nan, dtype=np.float64))
                    continue
                rmap = rmaps[s_idx]
                if not has_mm:
                    v = mut_s.str[1:].map(rmap).to_numpy(dtype=np.float64)
                else:
                    v = np.empty(n_rows, dtype=np.float64)
                    for r_i, m_str in enumerate(mut_s):
                        tot = 0.0
                        ok_m = True
                        for tok in m_str.split(':'):
                            val = rmap.get(tok[1:])
                            if val is None:
                                ok_m = False
                                break
                            tot += val
                        v[r_i] = tot if ok_m else np.nan
                arrs.append(v)
            preds_list.append(np.vstack(arrs))

    n_m = len(models)
    res: dict[tuple[int, int], np.ndarray] = {}
    for i in range(n_m):
        Ai = preds_list[i]
        ns_i = Ai.shape[0]
        # Diagonal
        d_arr = np.empty(ns_i, dtype=np.float64)
        for si in range(ns_i):
            d_arr[si] = _safe_rho(Ai[si], y, min_n=3)
        res[(i, i)] = d_arr
        for j in range(i + 1, n_m):
            Aj = preds_list[j]
            ns_j = Aj.shape[0]
            p_arr = np.empty((ns_i, ns_j), dtype=np.float64)
            for si in range(ns_i):
                pi = Ai[si]
                for sj in range(ns_j):
                    p_arr[si, sj] = _safe_rho(0.5 * (pi + Aj[sj]), y, min_n=3)
            res[(i, j)] = p_arr
    return dms, res, n_rows


def compute_proteingym_benchmark(
    models: list[str],
    cal_singles: dict[str, tuple[float, float]],
    cal_all: dict[str, tuple[float, float]],
    *,
    B: int,
    seed: int,
    workers: int,
    cache_pkl: Path | None = None,
    refresh_per_unit: bool = False,
) -> dict:
    """Compute exact 176-assay ProteinGym pairwise rhos and category-stratified (UniProt, Cat) x seed bootstrap."""
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref176.index)
    cats = ref176['category'].astype(str)
    unips = ref176['uniprot'].astype(str)
    n_assays = len(dms_ids)
    n = len(models)

    per_assay = None
    n_seeds_by_m = None
    total_variants = None
    if cache_pkl is not None and cache_pkl.exists() and not refresh_per_unit:
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('models') == models and c.get('dms_ids') == dms_ids:
            per_assay = c['per_assay']
            n_seeds_by_m = c['n_seeds']
            total_variants = c['total_variants']

    if per_assay is None:
        # Pre-index Rosetta per-protein maps (scaled 1/2.94)
        ref_full = pd.read_csv(PGYM_REF_CSV)
        dms_to_i = {str(d): int(i) for i, d in enumerate(ref_full['DMS_id'])}
        ro_raw = pd.read_csv(PUBLIC / 'rosetta/raw_narval/proteingym_cartesian_preds_3iter.csv')
        if 'Unnamed: 0' in ro_raw.columns and 'protein' not in ro_raw.columns:
            ro_raw = ro_raw.rename(columns={'Unnamed: 0': 'protein'})
        kp = ro_raw['protein'].astype(str).str.extract(r'^P(?P<i>\d+)_(?P<pm>.+)$')
        ro_raw = ro_raw.assign(i=kp['i'].astype(int), pm=kp['pm'])
        need_is = {dms_to_i[d] for d in dms_ids if d in dms_to_i}
        ro_sub = ro_raw[ro_raw['i'].isin(need_is)]
        ro_by_i: dict[int, list[dict[str, float]]] = {}
        for idx_i, g in ro_sub.groupby('i', sort=False):
            g_ded = g.drop_duplicates('pm')
            pms = g_ded['pm'].to_numpy()
            maps = []
            for k in (1, 2, 3):
                vals = g_ded[f'cartesian_ddg_{k}'].to_numpy(dtype=np.float64) / 2.94
                maps.append({pm: float(v) for pm, v in zip(pms, vals) if np.isfinite(v)})
            ro_by_i[int(idx_i)] = maps

        _PGYM_STATE['models'] = models
        _PGYM_STATE['cal_singles'] = cal_singles
        _PGYM_STATE['cal_all'] = cal_all
        _PGYM_STATE['ro_by_i'] = ro_by_i
        _PGYM_STATE['dms_to_i'] = dms_to_i

        assay_map: dict[str, dict[tuple[int, int], np.ndarray]] = {}
        total_variants = 0
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for dms, res, nr in ex.map(_pgym_assay_worker, dms_ids):
                    assay_map[dms] = res
                    total_variants += nr
        else:
            for dms in dms_ids:
                dms, res, nr = _pgym_assay_worker(dms)
                assay_map[dms] = res
                total_variants += nr

        n_seeds_by_m = [int(assay_map[dms_ids[0]][(i, i)].shape[0]) for i in range(n)]
        per_assay = {}
        for i in range(n):
            per_assay[(i, i)] = np.stack([assay_map[d][(i, i)] for d in dms_ids], axis=0)  # (176, ns_i)
            for j in range(i + 1, n):
                per_assay[(i, j)] = np.stack([assay_map[d][(i, j)] for d in dms_ids], axis=0)  # (176, ns_i, ns_j)

        if cache_pkl is not None:
            atomic_pickle_dump({
                'models': models, 'dms_ids': dms_ids, 'n_seeds': n_seeds_by_m,
                'per_assay': per_assay, 'total_variants': total_variants,
            }, cache_pkl)

    # Collapse per-assay -> per-(UniProt, Selection Type) unit means within each category
    cat_units: dict[str, list[np.ndarray]] = {}
    total_units = 0
    for c_nm in PG_CATEGORIES:
        mask_c = np.flatnonzero((cats == c_nm).to_numpy())
        u_df = pd.DataFrame({'u': unips.iloc[mask_c].to_numpy(), 'idx': mask_c})
        u_lists = [sub['idx'].to_numpy() for _, sub in u_df.groupby('u', sort=False)]
        cat_units[c_nm] = u_lists
        total_units += len(u_lists)

    # Collapse each pair's array into per-category unit arrays: cat_arr[c_nm][(i,j)] -> (n_units_c, ...)
    cat_arr: dict[str, dict[tuple[int, int], np.ndarray]] = {c_nm: {} for c_nm in PG_CATEGORIES}
    for (i, j), arr in per_assay.items():
        for c_nm, u_lists in cat_units.items():
            u_means = np.stack([np.nanmean(arr[idxs], axis=0) for idxs in u_lists], axis=0)
            cat_arr[c_nm][(i, j)] = u_means

    # Point estimate: 5-category macro average over unit means, averaged across seeds
    pt = np.full((n, n), np.nan, dtype=np.float64)
    for (i, j) in per_assay:
        c_vals = [float(np.nanmean(np.nanmean(cat_arr[c_nm][(i, j)], axis=0))) for c_nm in PG_CATEGORIES]
        val = float(np.mean(c_vals))
        pt[i, j] = pt[j, i] = val

    # Joint category-stratified (UniProt, Selection Type) x seed paired bootstrap
    rng = np.random.default_rng(seed)
    cat_w = {
        c_nm: rng.multinomial(len(u_lists), np.full(len(u_lists), 1.0 / len(u_lists)), size=B).astype(np.float64)
        for c_nm, u_lists in cat_units.items()
    }
    seed_w = {
        m_i: (
            rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)
            if ns > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for m_i, ns in enumerate(n_seeds_by_m)
    }

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j) in per_assay:
        cat_draws = []
        for c_nm in PG_CATEGORIES:
            u_arr = cat_arr[c_nm][(i, j)]
            w_c = cat_w[c_nm]  # (B, n_u)
            n_u = u_arr.shape[0]
            if i == j:
                valid = np.isfinite(u_arr).astype(np.float64)
                u0 = np.where(np.isfinite(u_arr), u_arr, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = (w_c @ u0) / (w_c @ valid)  # (B, ns_i)
                fin = np.isfinite(um)
                w_eff = np.where(fin, seed_w[i], 0.0)
                cat_draws.append(np.sum(np.where(fin, um, 0.0) * w_eff, axis=1) / np.sum(w_eff, axis=1))
            else:
                ns_i, ns_j = u_arr.shape[1], u_arr.shape[2]
                flat = u_arr.reshape(n_u, ns_i * ns_j)
                valid = np.isfinite(flat).astype(np.float64)
                f0 = np.where(np.isfinite(flat), flat, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = ((w_c @ f0) / (w_c @ valid)).reshape(B, ns_i, ns_j)
                sw_ij = seed_w[i][:, :, None] * seed_w[j][:, None, :]
                fin = np.isfinite(um)
                w_eff = np.where(fin, sw_ij, 0.0)
                cat_draws.append(np.sum(np.where(fin, um, 0.0) * w_eff, axis=(1, 2)) / np.sum(w_eff, axis=(1, 2)))
        draws = np.mean(np.stack(cat_draws, axis=0), axis=0)
        boot_mat[:, i, j] = boot_mat[:, j, i] = draws

    p_pair, p_overall, best_single = _paired_pvalues_from_boot(pt, boot_mat, models, exclude_overall={'ESM3ΔG'})
    return dict(
        models=models, pt=pt, p_pair=p_pair, p_overall=p_overall,
        best_single=best_single, n_units=total_units, n_assays=n_assays, n_variants=int(total_variants), B=B,
    )


# --------------------------------------------------------------------------------------------------
# 4. External Thermostability (8 main-text sets, pooled & deduplicated by unique id)
# --------------------------------------------------------------------------------------------------
def _weighted_spearman_fast(x: np.ndarray, ry_w: np.ndarray, y_raw: np.ndarray, w: np.ndarray) -> float:
    """Exact weighted Spearman rank correlation with vectorized tie-group midranks."""
    ok = np.isfinite(x) & (w > 0)
    if ok.sum() < 5:
        return np.nan
    xv = x[ok]
    wv = w[ok]
    if np.ptp(xv) == 0.0:
        return np.nan

    def _wranks(a: np.ndarray, wt: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind='mergesort')
        sa = a[order]
        sw = wt[order]
        n_a = len(sa)
        chg = np.empty(n_a, dtype=bool)
        chg[0] = True
        if n_a > 1:
            chg[1:] = sa[1:] != sa[:-1]
        starts = np.flatnonzero(chg)
        ends = np.r_[starts[1:], n_a]
        csum = np.r_[0.0, np.cumsum(sw)]
        r = np.repeat(0.5 * (csum[starts] + csum[ends]), ends - starts)
        out = np.empty(n_a, dtype=np.float64)
        out[order] = r
        return out

    rx = _wranks(xv, wv)
    ry = ry_w if len(xv) == len(ry_w) else _wranks(y_raw[ok], wv)
    wt_sum = float(np.sum(wv))
    mx = float(np.sum(wv * rx)) / wt_sum
    my = float(np.sum(wv * ry)) / wt_sum
    dx = rx - mx
    dy = ry - my
    vx = float(np.sum(wv * dx * dx))
    vy = float(np.sum(wv * dy * dy))
    if vx <= 0.0 or vy <= 0.0:
        return np.nan
    return float(np.sum(wv * dx * dy) / np.sqrt(vx * vy))


def _thermo_boot_worker(b_idx: int) -> tuple[int, np.ndarray]:
    """Compute one joint [cluster x seed] paired bootstrap draw across all (i, j) pairs."""
    preds_list = _THERMO_STATE['preds_list']
    y = _THERMO_STATE['y']
    row_w = _THERMO_STATE['row_w'][b_idx]
    seed_choice = _THERMO_STATE['seed_choice'][b_idx]

    pos = row_w > 0
    yp = y[pos]
    wp = row_w[pos]
    order_y = np.argsort(yp, kind='mergesort')
    sy = yp[order_y]
    sw = wp[order_y]
    n_p = len(sy)
    chg = np.empty(n_p, dtype=bool)
    chg[0] = True
    chg[1:] = sy[1:] != sy[:-1]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], n_p]
    csum = np.r_[0.0, np.cumsum(sw)]
    ry_p = np.empty(n_p, dtype=np.float64)
    ry_p[order_y] = np.repeat(0.5 * (csum[starts] + csum[ends]), ends - starts)

    n = len(preds_list)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    chosen = [preds_list[i][seed_choice[i], pos] for i in range(n)]
    for i in range(n):
        mat[i, i] = _weighted_spearman_fast(chosen[i], ry_p, yp, wp)
        for j in range(i + 1, n):
            v = _weighted_spearman_fast(0.5 * (chosen[i] + chosen[j]), ry_p, yp, wp)
            mat[i, j] = mat[j, i] = v
    return b_idx, mat


def compute_thermostability_benchmark(
    models: list[str],
    cal_all: dict[str, tuple[float, float]],
    *,
    B: int,
    seed: int,
    workers: int,
) -> dict:
    """Pool and deduplicate the 8 main-text external thermostability sets by unique (structure, mutation) id."""
    # Load each dataset and keep per-seed arrays aligned by unique id
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}
    # Determine max seeds per model
    n_seeds_by_m = [int(frames['s461'].preds[M.BY_NAME[m].single].shape[0]) for m in models]

    # Collect rows across EXT12_DDG with all per-seed predictions
    meta_parts = []
    seed_parts: dict[tuple[str, int], list[np.ndarray]] = {
        (m, s): [] for m, ns in zip(models, n_seeds_by_m) for s in range(ns)
    }
    for ds in EXT12_DDG:
        fr = frames[ds]
        sp = fr.spine
        use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
        meta_parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'n_mut': sp['n_mut'].to_numpy()[use],
            'y': sp['y'].to_numpy(dtype=np.float64)[use],
        }))
        for m, ns in zip(models, n_seeds_by_m):
            arr = _extract_model_seeds(fr, m, singles_only=(ds not in MULTI_THERMO_SETS), tobit_msr=False)[:, use]
            if m in cal_all:
                a, b = cal_all[m]
                arr = a * arr + b
            for s in range(ns):
                seed_parts[(m, s)].append(arr[s])

    meta_df = pd.concat(meta_parts, ignore_index=True)
    for (m, s), lst in seed_parts.items():
        meta_df[f'__{m}__s{s}'] = np.concatenate(lst)

    # Deduplicate by unique id (averaging replicate experimental y and predictions across datasets)
    agg_spec: dict[str, tuple[str, str]] = {
        'cluster': ('cluster', 'first'),
        'n_mut': ('n_mut', 'first'),
        'y': ('y', 'mean'),
    }
    for m, ns in zip(models, n_seeds_by_m):
        for s in range(ns):
            col = f'__{m}__s{s}'
            agg_spec[col] = (col, 'mean')
    dedup = meta_df.groupby('id', sort=False).agg(**agg_spec).reset_index()

    y = dedup['y'].to_numpy(dtype=np.float64)
    clusters = dedup['cluster'].astype(str).to_numpy()
    u_cl, inv_cl = np.unique(clusters, return_inverse=True)
    n_cl = len(u_cl)
    n_var = len(dedup)
    n = len(models)

    preds_list = [
        np.vstack([dedup[f'__{m}__s{s}'].to_numpy(dtype=np.float64) for s in range(ns)])
        for m, ns in zip(models, n_seeds_by_m)
    ]

    # Point estimate matrix (averaged across replicate seeds / seed pairs)
    pt = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        Ai = preds_list[i]
        pt[i, i] = float(np.mean([_safe_rho(Ai[s], y, min_n=5) for s in range(Ai.shape[0])]))
        for j in range(i + 1, n):
            Aj = preds_list[j]
            vals = [
                _safe_rho(0.5 * (Ai[si] + Aj[sj]), y, min_n=5)
                for si in range(Ai.shape[0])
                for sj in range(Aj.shape[0])
            ]
            pt[i, j] = pt[j, i] = float(np.mean(vals))

    # Joint [cluster x seed] paired bootstrap
    rng = np.random.default_rng(seed)
    cl_w = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B).astype(np.float64)  # (B, n_cl)
    row_w = cl_w[:, inv_cl]  # (B, n_var)
    seed_choice = np.column_stack([
        rng.integers(0, ns, size=B) if ns > 1 else np.zeros(B, dtype=np.int64)
        for ns in n_seeds_by_m
    ])  # (B, n)

    _THERMO_STATE['preds_list'] = preds_list
    _THERMO_STATE['y'] = y
    _THERMO_STATE['row_w'] = row_w
    _THERMO_STATE['seed_choice'] = seed_choice

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for b_i, m_b in ex.map(_thermo_boot_worker, range(B)):
                boot_mat[b_i] = m_b
    else:
        for b_i in range(B):
            _, m_b = _thermo_boot_worker(b_i)
            boot_mat[b_i] = m_b

    p_pair, p_overall, best_single = _paired_pvalues_from_boot(
        pt, boot_mat, models, exclude_overall={'GeoDDG-3D', 'ESM3ΔG'},
    )
    return dict(
        models=models, pt=pt, p_pair=p_pair, p_overall=p_overall,
        best_single=best_single, n_units=n_cl, n_variants=n_var, n_raw=len(meta_df), B=B,
    )


# --------------------------------------------------------------------------------------------------
# 5 & 6. Held-out MGnify (5,505 scaffolds) & Held-out Rocklin de novo designs (618 scaffolds)
# --------------------------------------------------------------------------------------------------
def _mg_pair_worker(pair: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    """Fast vectorized per-scaffold Spearman via SpearmanEngine on scaffolds with >= MIN_N variants."""
    i, j = pair
    preds_b = _MG_STATE['preds_b']
    y_b = _MG_STATE['y_b']
    code_b = _MG_STATE['code_b']
    n_big = _MG_STATE['n_big']
    eng = SpearmanEngine(y_b, code_b, n_big)
    ones = np.ones(len(y_b), dtype=np.float64)

    def _scaf_rho(p: np.ndarray) -> np.ndarray:
        bad = np.bincount(code_b, (~np.isfinite(p)).astype(int), minlength=n_big) > 0
        pc = np.where(np.isfinite(p), p, 0.0)
        xr = eng.prepare(pc)
        r = eng.rho(xr, ones)
        r[bad] = np.nan
        return r

    Ai = preds_b[i]
    ns_i = Ai.shape[0]
    if i == j:
        out = np.empty((n_big, ns_i), dtype=np.float64)
        for si in range(ns_i):
            out[:, si] = _scaf_rho(Ai[si])
        return i, j, out
    Aj = preds_b[j]
    ns_j = Aj.shape[0]
    out = np.empty((n_big, ns_i, ns_j), dtype=np.float64)
    for si in range(ns_i):
        pi = Ai[si]
        for sj in range(ns_j):
            out[:, si, sj] = _scaf_rho(0.5 * (pi + Aj[sj]))
    return i, j, out


def compute_mgnify_benchmark(
    cfg: dict,
    models: list[str],
    cal_all: dict[str, tuple[float, float]],
    *,
    B: int,
    seed: int,
    workers: int,
    cache_pkl: Path | None = None,
    refresh_per_unit: bool = False,
) -> dict:
    """Compute exact per-scaffold pairwise rhos and joint [scaffold x seed] bootstrap on MGnify / Rocklin."""
    from pipelines.p04_mgnify_rocklin import MIN_VARIANTS, _prepare_heldout_models

    n = len(models)
    per_unit = None
    n_seeds_by_m = None
    n_big = None
    n_var_big = None
    n_var_all = None

    if cache_pkl is not None and cache_pkl.exists() and not refresh_per_unit:
        with open(cache_pkl, 'rb') as fh:
            c = pickle.load(fh)
        if c.get('models') == models:
            per_unit = c['per_unit']
            n_seeds_by_m = c['n_seeds']
            n_big = c['n_big']
            n_var_big = c['n_var_big']
            n_var_all = c['n_var_all']

    if per_unit is None:
        d, preds = _prepare_heldout_models(cfg)
        if 'ESM3dG' in preds:
            preds['ESM3ΔG'] = preds.pop('ESM3dG')
        y_all = d['y'].to_numpy(dtype=np.float64)
        code_all, uniq_all = pd.factorize(d['code_wt'])
        code_all = code_all.astype(np.int64)
        cnt = np.bincount(code_all, minlength=len(uniq_all))
        big_mask_g = cnt >= MIN_VARIANTS
        row_mask = big_mask_g[code_all]

        y_b = np.ascontiguousarray(y_all[row_mask], dtype=np.float64)
        code_b, uniq_b = pd.factorize(d['code_wt'].to_numpy()[row_mask])
        code_b = code_b.astype(np.int64)
        n_big = len(uniq_b)
        n_var_big = int(row_mask.sum())
        n_var_all = int(len(d))

        preds_b = []
        n_seeds_by_m = []
        for m_name in models:
            _, P_lat, P_tob = preds[m_name]
            # Tobit-linked for ESM-MSR / ESM-MSR sigma=0.5 (Rule #6); native kcal/mol for other supervised;
            # MegaScale-val mean/SD scale-range matching for zero-shot models.
            arr = np.vstack(P_tob if m_name.startswith('ESM-MSR') else P_lat)[:, row_mask].astype(np.float64)
            if m_name in cal_all:
                a, b = cal_all[m_name]
                arr = a * arr + b
            preds_b.append(np.ascontiguousarray(arr, dtype=np.float64))
            n_seeds_by_m.append(int(arr.shape[0]))

        pairs = [(i, j) for i in range(n) for j in range(i, n)]
        _MG_STATE['preds_b'] = preds_b
        _MG_STATE['y_b'] = y_b
        _MG_STATE['code_b'] = code_b
        _MG_STATE['n_big'] = n_big

        per_unit = {}
        if workers > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(pairs))) as ex:
                for i, j, arr in ex.map(_mg_pair_worker, pairs):
                    per_unit[(i, j)] = arr
        else:
            for pair in pairs:
                i, j, arr = _mg_pair_worker(pair)
                per_unit[(i, j)] = arr

        if cache_pkl is not None:
            atomic_pickle_dump({
                'models': models, 'n_big': n_big, 'n_seeds': n_seeds_by_m,
                'n_var_big': n_var_big, 'n_var_all': n_var_all, 'per_unit': per_unit,
            }, cache_pkl)

    # Point estimate matrix (mean over scaffolds with >= 10 variants, then over seeds/seed-pairs)
    pt = np.full((n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        val = float(np.nanmean(np.nanmean(arr, axis=0)))
        pt[i, j] = pt[j, i] = val

    # Joint [scaffold x seed] paired bootstrap
    rng = np.random.default_rng(seed)
    scaf_w = rng.multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B).astype(np.float64)
    seed_w = {
        m_i: (
            rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)
            if ns > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for m_i, ns in enumerate(n_seeds_by_m)
    }

    boot_mat = np.full((B, n, n), np.nan, dtype=np.float64)
    for (i, j), arr in per_unit.items():
        if i == j:
            valid = np.isfinite(arr).astype(np.float64)
            arr0 = np.where(np.isfinite(arr), arr, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                sc_means = (scaf_w @ arr0) / (scaf_w @ valid)
            fin = np.isfinite(sc_means)
            w_eff = np.where(fin, seed_w[i], 0.0)
            boot_mat[:, i, i] = np.sum(np.where(fin, sc_means, 0.0) * w_eff, axis=1) / np.sum(w_eff, axis=1)
        else:
            ns_i, ns_j = arr.shape[1], arr.shape[2]
            flat = arr.reshape(n_big, ns_i * ns_j)
            valid = np.isfinite(flat).astype(np.float64)
            flat0 = np.where(np.isfinite(flat), flat, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                sc_means = ((scaf_w @ flat0) / (scaf_w @ valid)).reshape(B, ns_i, ns_j)
            sw_ij = seed_w[i][:, :, None] * seed_w[j][:, None, :]
            fin = np.isfinite(sc_means)
            w_eff = np.where(fin, sw_ij, 0.0)
            draws = np.sum(np.where(fin, sc_means, 0.0) * w_eff, axis=(1, 2)) / np.sum(w_eff, axis=(1, 2))
            boot_mat[:, i, j] = boot_mat[:, j, i] = draws

    p_pair, p_overall, best_single = _paired_pvalues_from_boot(pt, boot_mat, models, exclude_overall={'ESM3ΔG'})
    return dict(
        models=models, pt=pt, p_pair=p_pair, p_overall=p_overall,
        best_single=best_single, n_units=n_big, n_variants=n_var_big, n_variants_all=n_var_all, B=B,
    )


# --------------------------------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------------------------------
def _group_boundaries(models: list[str]) -> list[float]:
    groups = [M.BY_NAME[m].group for m in models]
    return [i - 0.5 for i in range(1, len(groups)) if groups[i] != groups[i - 1]]


def draw_panel(
    ax,
    res: dict,
    *,
    panel_label: str,
    title: str = '',
    cbar_label: str,
    vmin: float,
    vmax: float,
    overlap_models: set[str] | None = None,
    cmap_name: str = 'YlGnBu',
) -> tuple[str, str, float, float, float]:
    models = res['models']
    overlap = overlap_models or set()
    labels = [DISPLAY_SHORT[m] + ('*' if m in overlap else '') for m in models]
    n = len(models)
    R = res['pt']
    P = res['p_pair']
    Po = res['p_overall']
    B = int(res['B'])

    cmap = plt.get_cmap(cmap_name)
    im = ax.imshow(R, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest')

    # Highest-scoring clean cell (single or off-diagonal pair; excludes training-overlap models from gold frame)
    R_clean = R.copy()
    for idx_m, m_nm in enumerate(models):
        if m_nm in overlap:
            R_clean[idx_m, :] = -np.inf
            R_clean[:, idx_m] = -np.inf
    # Also track best clean off-diagonal pair for return summary
    R_clean_off = R_clean.copy()
    np.fill_diagonal(R_clean_off, -np.inf)
    bi_off, bj_off = divmod(int(np.argmax(R_clean_off)), n)
    gi, gj = divmod(int(np.argmax(R_clean)), n)

    diag = np.diag(R)
    for i in range(n):
        for j in range(n):
            val = R[i, j]
            norm_v = (val - vmin) / max(vmax - vmin, 1e-9)
            is_dark = norm_v >= 0.64
            txt_col = '#ffffff' if is_dark else '#111111'
            sub_col = '#dcebf2' if is_dark else '#333333'

            if i == j:
                is_gold = (i == gi and j == gj)
                ax.add_patch(mpatches.Rectangle(
                    (j - 0.48, i - 0.48), 0.96, 0.96,
                    fill=False, edgecolor='#f39c12' if is_gold else '#111111',
                    linewidth=2.1 if is_gold else 1.35, zorder=6 if is_gold else 5,
                ))
                ax.text(
                    j, i, f'{val:.3f}',
                    ha='center', va='center', fontsize=8.0 if n == 11 else 8.4,
                    fontweight='bold', color=txt_col, zorder=6,
                )
            else:
                pval = P[i, j]
                is_sig = bool(np.isfinite(pval) and pval < 0.05 and val > max(diag[i], diag[j]))
                is_gold = (i == gi and j == gj) or (i == gj and j == gi)
                if is_gold:
                    ax.add_patch(mpatches.Rectangle(
                        (j - 0.47, i - 0.47), 0.94, 0.94,
                        fill=False, edgecolor='#f39c12', linewidth=2.1, zorder=6,
                    ))
                ax.text(
                    j, i - 0.14, f'{val:.3f}',
                    ha='center', va='center', fontsize=7.6 if n == 11 else 8.0,
                    fontweight='bold' if (is_sig or is_gold) else 'normal',
                    color=txt_col, zorder=6,
                )
                p_str = _fmt_p_cell(pval, B)
                ax.text(
                    j, i + 0.21, p_str,
                    ha='center', va='center', fontsize=5.8 if n == 11 else 6.2,
                    fontweight='semibold' if is_sig else 'normal',
                    color=('#ffe082' if (is_sig and is_dark) else ('#064e1a' if is_sig else sub_col)),
                    alpha=0.98 if is_sig else 0.72,
                    zorder=6,
                )

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=40, ha='right', fontsize=8.4)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.7, zorder=3)
    ax.tick_params(which='minor', bottom=False, left=False)

    for b in _group_boundaries(models):
        ax.axhline(b, color='#222222', lw=1.4, zorder=7)
        ax.axvline(b, color='#222222', lw=1.4, zorder=7)

    for tick_lbl, m_name in zip(ax.get_xticklabels(), models):
        if m_name == 'ESM-MSR':
            tick_lbl.set_fontweight('bold')
        if m_name in overlap:
            tick_lbl.set_color('#a93226')
    for tick_lbl, m_name in zip(ax.get_yticklabels(), models):
        if m_name == 'ESM-MSR':
            tick_lbl.set_fontweight('bold')
        if m_name in overlap:
            tick_lbl.set_color('#a93226')

    for sp_nm in ('top', 'right', 'bottom', 'left'):
        ax.spines[sp_nm].set_color('#444444')
        ax.spines[sp_nm].set_linewidth(0.8)

    cbar = plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025, shrink=0.86)
    cbar.set_label(cbar_label, fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.0)

    if title:
        ax.set_title(title, fontsize=11.2, fontweight='bold', pad=10, color='#111111')
    ax.text(-0.24, 1.024, panel_label, transform=ax.transAxes, fontsize=14, fontweight='bold', va='bottom', ha='left')
    return DISPLAY_SHORT[models[bi_off]], DISPLAY_SHORT[models[bj_off]], float(R[bi_off, bj_off]), float(P[bi_off, bj_off]), float(Po[bi_off, bj_off])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Generate 6-panel pairwise calibrated-ensemble heatmaps with paired p-values.')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    ap.add_argument('--fast', action='store_true', help='Draft mode: set B = 100.')
    ap.add_argument('--workers', type=int, default=8, help='Worker processes.')
    ap.add_argument('--refresh', action='store_true', help='Recompute per-domain / per-assay caches.')
    ap.add_argument('--plot-only', action='store_true', help='Re-render from cached result bundle.')
    ap.add_argument('--bundle', type=Path, default=None, help='Explicit cached bundle .pkl path for --plot-only.')
    args = ap.parse_args(argv)

    B = 100 if args.fast else int(args.B)
    work_dir = results_dir('99_misc/pairwise_ensemble', create=True)
    supp_dir = results_dir('00_supplementary_figs', create=True)
    ann_dir = supp_dir / 'annotations'
    src_dir = supp_dir / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    bundle_pkl = Path(args.bundle) if args.bundle is not None else (work_dir / f'pairwise_ensemble_bundle_6panel_B{B}.pkl')
    prev_4panel_pkl = work_dir / f'pairwise_ensemble_bundle_B{B}.pkl'
    if args.plot_only:
        if args.bundle is None:
            cands = sorted(work_dir.glob('pairwise_ensemble_bundle_6panel_B*.pkl'))
            if not bundle_pkl.exists() and cands:
                bundle_pkl = cands[-1]
        with open(bundle_pkl, 'rb') as fh:
            bundle = pickle.load(fh)
        B = int(bundle['B'])
    else:
        if prev_4panel_pkl.exists() and not args.refresh:
            print(f'[1-4/6] Loading cached Panels a-d from {prev_4panel_pkl.name} (B={B})...', flush=True)
            with open(prev_4panel_pkl, 'rb') as fh:
                prev_b = pickle.load(fh)
            cal_all = prev_b['cal_all']
            cal_singles = prev_b['cal_singles']
            res_mega = prev_b['mega']
            res_dom = prev_b['dom']
            res_pgym = prev_b['pgym']
            res_thermo = prev_b['thermo']
        else:
            fr_val = load_frame('tsuboyama_capped_val', heldout=True)
            fr_tst = load_frame('tsuboyama_capped_test', heldout=True)
            fr_dom = load_frame('domainome', heldout=True)

            cal_all = _fit_zeroshot_zmatch(fr_val, singles_only=False)
            cal_singles = _fit_zeroshot_zmatch(fr_val, singles_only=True)

            print(f'[1/6] MegaScale test (B={B})...', flush=True)
            res_mega = compute_domain_benchmark(
                fr_tst, MEGA_MODELS, cal_all, singles_only=False, tobit_msr=True,
                B=B, seed=101, workers=args.workers,
                cache_pkl=work_dir / 'per_unit_megascale.pkl', refresh_per_unit=args.refresh,
            )
            print(f'[2/6] Held-out Domainome (B={B})...', flush=True)
            res_dom = compute_domain_benchmark(
                fr_dom, DOM_MODELS, cal_singles, singles_only=True, tobit_msr=False,
                B=B, seed=202, workers=args.workers,
                cache_pkl=work_dir / 'per_unit_domainome.pkl', refresh_per_unit=args.refresh,
            )
            print(f'[3/6] Held-out ProteinGym 176 assays (B={B})...', flush=True)
            res_pgym = compute_proteingym_benchmark(
                ALL11_MODELS, cal_singles, cal_all,
                B=B, seed=303, workers=args.workers,
                cache_pkl=work_dir / 'per_unit_proteingym.pkl', refresh_per_unit=args.refresh,
            )
            print(f'[4/6] External Thermostability pooled & deduped (B={B})...', flush=True)
            res_thermo = compute_thermostability_benchmark(
                ALL11_MODELS, cal_all, B=B, seed=404, workers=args.workers,
            )

        print(f'[5/6] Held-out MGnify (B={B})...', flush=True)
        res_mgnify = compute_mgnify_benchmark(
            dict(run='all', src='mgnify'), MGNIFY_MODELS, cal_all,
            B=B, seed=505, workers=args.workers,
            cache_pkl=work_dir / 'per_unit_mgnify.pkl', refresh_per_unit=args.refresh,
        )
        print(f'[6/6] Held-out Rocklin de novo designs (B={B})...', flush=True)
        res_rocklin = compute_mgnify_benchmark(
            dict(run='rdenovo', src='rocklin_denovo'), ROCKLIN_MODELS, cal_all,
            B=B, seed=606, workers=args.workers,
            cache_pkl=work_dir / 'per_unit_rocklin.pkl', refresh_per_unit=args.refresh,
        )

        bundle = dict(
            B=B, cal_all=cal_all, cal_singles=cal_singles,
            mega=res_mega, dom=res_dom, pgym=res_pgym, thermo=res_thermo,
            mgnify=res_mgnify, rocklin=res_rocklin,
        )
        atomic_pickle_dump(bundle, bundle_pkl)

    res_mega = bundle['mega']
    res_dom = bundle['dom']
    res_pgym = bundle['pgym']
    res_thermo = bundle['thermo']
    res_mgnify = bundle['mgnify']
    res_rocklin = bundle['rocklin']

    # Export complete tidy source-data CSV across all 6 panels
    n_thermo_sets = len(EXT12_DDG)
    src_rows = []
    panel_meta = [
        ('a', f"Homology-Restricted MegaScale test ({res_mega['n_units']} domains)", res_mega, set()),
        ('b', f"Held-out Domainome ({res_dom['n_units']} domains)", res_dom, {'GeoDDG-3D', 'ESM3ΔG'}),
        ('c', f"Held-out ProteinGym ({res_pgym.get('n_assays', 176)} unseen assays)", res_pgym, {'GeoDDG-3D', 'ESM3ΔG'}),
        ('d', f"External Thermostability pooled & deduped ({n_thermo_sets} sets, n={res_thermo['n_variants']:,})", res_thermo, {'GeoDDG-3D', 'ESM3ΔG'}),
        ('e', f"Held-out MGnify ({res_mgnify['n_units']:,} scaffolds)", res_mgnify, {'GeoDDG-3D', 'ESM3ΔG'}),
        ('f', f"Held-out Rocklin de novo designs ({res_rocklin['n_units']:,} scaffolds)", res_rocklin, {'GeoDDG-3D', 'ESM3ΔG'}),
    ]
    for p_ltr, b_lbl, res, ov in panel_meta:
        ms = res['models']
        R, P, Po = res['pt'], res['p_pair'], res['p_overall']
        diag = np.diag(R)
        n_clean = sum(1 for m in ms if m not in ov)
        m_clean_pairs = n_clean * (n_clean - 1) // 2
        for i, mi in enumerate(ms):
            for j in range(i, len(ms)):
                mj = ms[j]
                is_ov = (mi in ov or mj in ov)
                p_c = np.nan if i == j else float(P[i, j])
                p_o = np.nan if i == j else float(Po[i, j])
                src_rows.append(dict(
                    panel=p_ltr,
                    benchmark=b_lbl,
                    model_a=DISPLAY_SHORT[mi],
                    model_b=DISPLAY_SHORT[mj],
                    is_single=(i == j),
                    has_overlap=is_ov,
                    spearman_rho=float(R[i, j]),
                    delta_vs_best_constituent=0.0 if i == j else float(R[i, j] - max(diag[i], diag[j])),
                    p_vs_best_constituent=p_c,
                    p_bonf_vs_best_constituent=(np.nan if (i == j or is_ov) else min(1.0, p_c * m_clean_pairs)),
                    p_vs_best_clean_single=p_o,
                    p_bonf_vs_best_clean_single=(np.nan if (i == j or is_ov) else min(1.0, p_o * m_clean_pairs)),
                    bonf_m_clean_pairs=m_clean_pairs,
                    B=B,
                ))
    atomic_to_csv(
        pd.DataFrame(src_rows),
        src_dir / '_pairwise_ensemble_heatmaps_sourcedata.csv',
        index=False,
        float_format='%.5f',
    )

    # Render 3x2 figure with concise per-panel dataset titles above each matrix
    def _build_fig():
        fig, axes = plt.subplots(3, 2, figsize=(17.6, 23.0), facecolor='white')
        s_a = draw_panel(
            axes[0, 0], res_mega, panel_label='a',
            title=f"Homology-Restricted MegaScale test ({res_mega['n_units']} domains)",
            cbar_label="Mean per-domain Spearman's ρ",
            vmin=0.54, vmax=0.85,
        )
        s_b = draw_panel(
            axes[0, 1], res_dom, panel_label='b',
            title=f"Held-out Domainome ({res_dom['n_units']} domains)",
            cbar_label="Mean per-domain Spearman's ρ",
            vmin=0.41, vmax=0.595,
            overlap_models={'GeoDDG-3D', 'ESM3ΔG'},
        )
        s_c = draw_panel(
            axes[1, 0], res_pgym, panel_label='c',
            title=f"Held-out ProteinGym ({res_pgym.get('n_assays', 176)} unseen assays)",
            cbar_label="5-category macro Spearman's ρ",
            vmin=0.35, vmax=0.56,
            overlap_models={'GeoDDG-3D', 'ESM3ΔG'},
        )
        s_d = draw_panel(
            axes[1, 1], res_thermo, panel_label='d',
            title=f"External thermostability (pooled & deduped, n = {res_thermo['n_variants']:,})",
            cbar_label="Pooled & deduped Spearman's ρ",
            vmin=0.41, vmax=0.84,
            overlap_models={'GeoDDG-3D', 'ESM3ΔG'},
        )
        s_e = draw_panel(
            axes[2, 0], res_mgnify, panel_label='e',
            title=f"Held-out MGnify ({res_mgnify['n_units']:,} scaffolds)",
            cbar_label="Mean per-scaffold Spearman's ρ",
            vmin=0.39, vmax=0.74,
            overlap_models={'GeoDDG-3D', 'ESM3ΔG'},
        )
        s_f = draw_panel(
            axes[2, 1], res_rocklin, panel_label='f',
            title=f"Held-out Rocklin de novo ({res_rocklin['n_units']:,} scaffolds)",
            cbar_label="Mean per-scaffold Spearman's ρ",
            vmin=0.08, vmax=0.37,
            overlap_models={'GeoDDG-3D', 'ESM3ΔG'},
        )
        fig.subplots_adjust(left=0.085, right=0.965, top=0.962, bottom=0.068, wspace=0.34, hspace=0.36)
        return fig, (s_a, s_b, s_c, s_d, s_e, s_f)

    fig_si, top_summaries = _build_fig()
    style.save(fig_si, supp_dir / '_pairwise_ensemble_heatmaps')
    if args.bundle is None:
        fig_w, _ = _build_fig()
        style.save(fig_w, work_dir / 'pairwise_ensemble_heatmaps')

    # Write companion plain-text annotation
    def _top_clean_pairs(res: dict, ov: set[str], k: int = 5):
        ms = res['models']
        R, P, Po = res['pt'], res['p_pair'], res['p_overall']
        diag = np.diag(R)
        out = []
        for i in range(len(ms)):
            if ms[i] in ov:
                continue
            for j in range(i + 1, len(ms)):
                if ms[j] in ov:
                    continue
                out.append((
                    DISPLAY_SHORT[ms[i]], DISPLAY_SHORT[ms[j]],
                    float(R[i, j]), float(R[i, j] - max(diag[i], diag[j])),
                    float(P[i, j]), float(Po[i, j]),
                ))
        out.sort(key=lambda t: -t[2])
        return out[:k]

    ann_lines = [
        f'Supplementary Figure — Pairwise calibrated-ensemble heatmaps across 6 benchmarks (B = {B:,})',
        '============================================================================================',
        '',
        'Symmetric pairwise matrices of equal-weight (50/50) prediction averages across canonical main-text models.',
        'Each diagonal cell (thick black frame) shows the single-model performance averaged across replicate seeds',
        '(matching Main-Text Figures 1b, 3a, and 3b). Each off-diagonal cell shows the 50/50 pairwise ensemble',
        "Spearman's rho averaged across all replicate seed pairs (s_i, s_j) on top, and the one-sided paired",
        'bootstrap intersection-union p-value p_ij = max(p(rho_ij > rho_i), p(rho_ij > rho_j)) for improvement over',
        'the stronger constituent model underneath (bold / highlighted when p < 0.05). Gold frames mark the',
        'highest-scoring clean cell (single or pair, excluding training-overlap models flagged with red asterisks)',
        'in each panel (landing on ESM-MSR alone on Panel f where no clean pair improves over ESM-MSR).',
        'Solid dark divider lines separate canonical groups (Zero-shot, Retrained on Homology-Restricted',
        'MegaScale, and Externally supervised).',
        '',
        'Zero-shot scale calibration:',
        '  ProSST, ProteinMPNN, and ESM3-small-open are mapped onto the kcal/mol stability scale via out-of-sample',
        '  mean/SD scale-range matching fitted strictly on the Homology-Restricted MegaScale validation set (23',
        '  libraries): pred_cal = (sigma_y_val / sigma_x_val) * (pred - mu_x_val) + mu_y_val (fitted on uncensored',
        '  validation singles + doubles [n = 34,957] for mixed singles/multi benchmarks and uncensored validation',
        '  singles [n = 26,535] for singles-only benchmarks). All supervised kcal/mol models retain their calibrated',
        '  kcal/mol predictions (Rosetta scaled by 1/2.94 REU -> kcal/mol; ESM-MSR and ESM-MSR sigma = 0.5',
        '  Tobit-linked on MegaScale test).',
        '',
    ]

    for (p_ltr, b_lbl, res, ov), top_s in zip(panel_meta, top_summaries):
        ms = res['models']
        R = res['pt']
        bs_nm = DISPLAY_SHORT[res['best_single']]
        bs_idx = ms.index(res['best_single'])
        bs_val = float(R[bs_idx, bs_idx])
        extra = ''
        if p_ltr == 'a':
            extra = f"{res['n_units']} domains, n = {res['n_variants']:,} uncensored variants; joint [domain x seed] bootstrap (B = {B:,}); ESM3ΔG omitted for MegaScale training overlap"
        elif p_ltr == 'b':
            extra = f"{res['n_units']} held-out domains (four-part filter), n = {res['n_variants']:,} uncensored singles; joint [domain x seed] bootstrap (B = {B:,}); Rosetta not evaluated; GeoDDG-3D* (P 6%, H 31%) and ESM3ΔG* (P 0.6%, H 14%) flagged for overlap"
        elif p_ltr == 'c':
            extra = f"{res['n_assays']} unseen assays ({res['n_units']} unique (UniProt_ID, Selection Type) units, 5-category macro avg); joint category-stratified [unit x seed] bootstrap (B = {B:,}); Rosetta singles summed additively on multi-mutants; GeoDDG-3D* (GeoFitness pretrained on 74 DMS assays) and ESM3ΔG* (H 2%) flagged for training overlap"
        elif p_ltr == 'd':
            set_desc = f"{n_thermo_sets} sets ({', '.join(s.upper() for s in EXT12_DDG)})"
            extra = f"{set_desc} pooled ({res['n_raw']:,} rows) and deduplicated by unique (structure, mutation) id to n = {res['n_variants']:,} unique mutations across {res['n_units']} protein clusters (averaging replicate y and predictions; deployed singles/multi views); joint [cluster x seed] bootstrap (B = {B:,}); GeoDDG-3D* (50-100% mutation overlap) and ESM3ΔG* (0.7-11% overlap) flagged with asterisks"
        elif p_ltr == 'e':
            extra = f"{res['n_units']:,} held-out MGnify scaffolds with >= 10 uncensored variants (n = {res['n_variants']:,} variants; four-part homology filter; ESM-MSR & ESM-MSR sigma = 0.5 Tobit-linked); joint [scaffold x seed] bootstrap (B = {B:,}); Mutate Everything and Rosetta not evaluated on MGnify; GeoDDG-3D* (H 25% on >=10 WTs; H 14% all held-out) and ESM3ΔG* (direct training-source overlap) flagged"
        elif p_ltr == 'f':
            extra = f"{res['n_units']:,} held-out Rocklin de novo scaffolds with >= 10 uncensored variants (n = {res['n_variants']:,} variants; four-part homology filter; ESM-MSR & ESM-MSR sigma = 0.5 Tobit-linked); joint [scaffold x seed] bootstrap (B = {B:,}); GeoDDG-3D* (H 6%) and ESM3ΔG* (H 1%, co-assayed batch) flagged"
        n_clean = sum(1 for m in ms if m not in ov)
        m_cp = n_clean * (n_clean - 1) // 2
        ann_lines.append(f'Panel {p_ltr} — {b_lbl} ({extra}; Bonferroni clean-pair family m = {m_cp}):')
        ann_lines.append(f'  Best clean single model: {bs_nm} ({bs_val:.4f})')
        ann_lines.append('  Top 5 clean pairwise ensembles:')
        for a, b, v, d, pp, po in _top_clean_pairs(res, ov, 5):
            pb_p = min(1.0, pp * m_cp)
            pb_o = min(1.0, po * m_cp)
            ann_lines.append(
                f'    - {a} + {b}: {v:.4f} (delta vs best constituent: {d:+.4f}, '
                f'p_pair = {_fmt_p_text(pp, B)} [bonf={pb_p:.4f}], '
                f'p_vs_best_single = {_fmt_p_text(po, B)} [bonf={pb_o:.4f}])'
            )
        ann_lines.append('')

    atomic_write_text(ann_dir / '_pairwise_ensemble_heatmaps.txt', '\n'.join(ann_lines))

    print(f'\nSaved {supp_dir / "_pairwise_ensemble_heatmaps.png"} / .pdf (B={B})')
    for (p_ltr, b_lbl, res, ov) in panel_meta:
        top1 = _top_clean_pairs(res, ov, 1)[0]
        n_clean = sum(1 for m in res['models'] if m not in ov)
        m_cp = n_clean * (n_clean - 1) // 2
        bs_nm = DISPLAY_SHORT[res['best_single']]
        bs_v = float(res['pt'][res['models'].index(res['best_single']), res['models'].index(res['best_single'])])
        print(
            f'  Panel {p_ltr} (m={m_cp}) | best single: {bs_nm} ({bs_v:.4f}) | '
            f'best clean pair: {top1[0]} + {top1[1]} = {top1[2]:.4f} ({top1[3]:+.4f}, '
            f'p_pair={_fmt_p_text(top1[4], B)} [bonf={min(1.0, top1[4]*m_cp):.4f}], '
            f'p_overall={_fmt_p_text(top1[5], B)} [bonf={min(1.0, top1[5]*m_cp):.4f}])'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

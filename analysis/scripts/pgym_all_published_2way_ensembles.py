#!/usr/bin/env python3
"""Exhaustive 2-way ensemble search across all 95 published ProteinGym v1.3 models + 12 evaluated
models (107 total, incl. ESMC-6B-MSR at sigma=1.0 & 0.5; 5,671 pairs) on the 176 held-out ProteinGym assays (four-part homology filter).

Efficient 2-stage CPU-only algorithm (never touches GPU):
  - Stage 1 (all 5,460 pairs in ~15 s): Streams all 176 assays once across worker processes,
    aligning all 105 models by ``mutant``, standardizing within-assay z-scores Z and rank-normal
    (Van der Waerden) scores U, and computing exact closed-form pairwise correlations
        S[i, j] = (c[i] + c[j]) / sqrt(2 * (1 + R[i, j]))
    via BLAS (Z @ Z.T and U @ U.T) for ALL 5,460 pairs. Selects a comprehensive candidate pool
    (~500-700 pairs: union of Top 150 overall, Top 100 no-MSA, Top 60 seq-only, Top 60 involving
    ESM-MSR, Top 25 per category, plus all pairs among Top 25 single models).
  - Stage 2 (exact Spearman on all candidate pairs in ~15 s): Re-reads the OS-cached assay files
    once and computes 100% exact Spearman's rho (scipy.stats.rankdata) for 0.5 * (z_i + z_j)
    across all candidate pairs and all 105 single models, aggregated under the official ProteinGym
    (UniProt_ID, Selection Type) -> 5 categories -> macro-average hierarchy (162 unique units).

Usage:
    # Draft (B = 100, fast; mandatory for first-time inspection):
    PYTHONPATH=src:analysis:. python analysis/scripts/pgym_all_published_2way_ensembles.py --fast --workers 6

    # Pre-publication (B = 1,000):
    PYTHONPATH=src:analysis:. python analysis/scripts/pgym_all_published_2way_ensembles.py --B 1000 --workers 6

    # Re-render from cached Stage-2 exact per-assay results:
    PYTHONPATH=src:analysis:. python analysis/scripts/pgym_all_published_2way_ensembles.py --plot-only
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.special import erfc, ndtri
from scipy.stats import rankdata

from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.paths import (
    MSR_ROOT,
    PGYM_REF_CSV,
    PUBLIC,
    RETRAINED,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    resolve_family_dir,
    results_dir,
)
from msr_analysis.proteingym import PG_CATEGORIES, _comb_csv_path, _wt_csv_path, pgym_reference

import sys as _sys
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in _sys.path:
    _sys.path.insert(0, _SCRIPTS_DIR)
from _pareto_view_companions import (
    draw_wt_combined_pair,
    load_wt_vs_combined_companions,
    wt_combined_legend_handles,
)

SEEDS = (1, 2, 3)

# Official ProteinGym v1.3 modality taxonomy (matching studies/pgym_pareto/run.py)
MSA_OR_RETRIEVAL = frozenset({
    'Site_Independent', 'EVmutation', 'DeepSequence_single', 'DeepSequence_ensemble',
    'EVE_single', 'EVE_ensemble', 'Unirep_evotune',
    'MSA_Transformer_single', 'MSA_Transformer_ensemble',
    'GEMME', 'ESCOTT', 'RSALOR', 'S2F_MSA', 'S3F_MSA', 'SiteRM',
    'Tranception_S', 'Tranception_M', 'Tranception_L',
    'TranceptEVE_S', 'TranceptEVE_M', 'TranceptEVE_L',
    'PoET', 'VenusREM', 'Mutate Everything',
})
STRUCT_NO_MSA = frozenset({
    'MIF', 'MIFST', 'ESM-IF1', 'ProteinMPNN',
    'ProtSSN_k10_h512', 'ProtSSN_k10_h768', 'ProtSSN_k10_h1280',
    'ProtSSN_k20_h512', 'ProtSSN_k20_h768', 'ProtSSN_k20_h1280',
    'ProtSSN_k30_h512', 'ProtSSN_k30_h768', 'ProtSSN_k30_h1280', 'ProtSSN_ensemble',
    'SaProt_650M_AF2', 'SaProt_35M_AF2', 'MULAN_small',
    'ProSST-20', 'ProSST-128', 'ProSST-512', 'ProSST-1024', 'ProSST-2048', 'ProSST-4096',
    'S2F', 'S3F', 'ESM3',
    'ESM-MSR', 'ESM-MSR σ = 0.5', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG*',
    'ESM3-medium', 'ESM3-large',
})
STABILITY_SUPERVISED = frozenset({
    'ESM-MSR', 'ESM-MSR σ = 0.5', 'ESMC-6B-MSR', 'ESMC-6B-MSR σ = 0.5',
    'Mutate Everything', 'ThermoMPNN', 'SPURS',
    'GeoDDG-3D', 'Rosetta', 'ESM3ΔG*',
})
EXTRA_MODELS = [
    'ESM-MSR',
    'ESM-MSR σ = 0.5',
    'ESMC-6B-MSR',
    'ESMC-6B-MSR σ = 0.5',
    'Mutate Everything',
    'ThermoMPNN',
    'SPURS',
    'GeoDDG-3D',
    'Rosetta',
    'ESM3ΔG*',
    'ESM3-medium',
    'ESM3-large',
]

_STATE: dict = {}


def modality_of(m: str) -> str:
    if m.startswith('ESM-MSR'):
        return 'ESM-MSR'
    if m.startswith('ESMC-6B-MSR'):
        return 'ESMC-6B-MSR'
    if m in ('Mutate Everything', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'Rosetta'):
        return 'Stability baseline (clean)'
    if m == 'ESM3ΔG*':
        return 'Stability baseline (overlap*)'
    if m in MSA_OR_RETRIEVAL:
        return 'MSA / Retrieval'
    if m in STRUCT_NO_MSA:
        return 'Structure + Sequence (no MSA)'
    return 'Sequence-only'


def uses_msa(m: str) -> bool:
    return m in MSA_OR_RETRIEVAL


def is_seq_only(m: str) -> bool:
    return (m not in MSA_OR_RETRIEVAL) and (m not in STRUCT_NO_MSA)


def pair_modality_label(m1: str, m2: str) -> str:
    if uses_msa(m1) or uses_msa(m2):
        if m1 in STABILITY_SUPERVISED or m2 in STABILITY_SUPERVISED:
            return 'MSA + Stability-supervised'
        return 'MSA / Retrieval'
    if m1 in STABILITY_SUPERVISED or m2 in STABILITY_SUPERVISED:
        return 'No-MSA + Stability-supervised'
    if is_seq_only(m1) and is_seq_only(m2):
        return 'Sequence-only'
    return 'Structure + Seq. (no MSA)'


def _prerank_unit(y: np.ndarray) -> np.ndarray:
    ry = rankdata(y)
    ry -= ry.mean()
    ny = float(np.linalg.norm(ry))
    return (ry / ny) if ny > 0.0 else np.zeros_like(ry)


def _exact_spearman_preranked(p: np.ndarray, ry_norm: np.ndarray, y_raw: np.ndarray) -> float:
    ok = np.isfinite(p)
    n_ok = int(ok.sum())
    if n_ok < 3:
        return np.nan
    if n_ok == len(p):
        if np.ptp(p) == 0.0:
            return np.nan
        rx = rankdata(p)
        rx -= rx.mean()
        nx = float(np.linalg.norm(rx))
        return float(np.dot(rx, ry_norm) / nx) if nx > 0.0 else np.nan
    pv = p[ok]
    yv = y_raw[ok]
    if np.ptp(pv) == 0.0 or np.ptp(yv) == 0.0:
        return np.nan
    rx = rankdata(pv)
    ry = rankdata(yv)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else np.nan


def _load_assay_z_matrix(dms: str) -> tuple[np.ndarray, np.ndarray]:
    """Load all 105 models for one assay aligned to zero_shot/{dms}.csv and return (y, Z[105, N] float32)."""
    pub_cols = _STATE['pub_cols']
    ro_by_i = _STATE['ro_by_i']
    dms_to_i = _STATE['dms_to_i']
    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'

    zdir = MSR_ROOT / 'zero_shot'
    df_z = pd.read_csv(zdir / f'{dms}.csv', usecols=['mutant', 'DMS_score'] + pub_cols)
    n_rows = len(df_z)
    y = df_z['DMS_score'].to_numpy(dtype=np.float64)
    mut_s = df_z['mutant'].astype(str)

    # Spine for mut_type_renumbered / n_mut / row_id alignment
    tmp_sa1_fp = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
    dt = pd.read_csv(tmp_sa1_fp, usecols=['mut_type_renumbered', 'mutant', 'n_mut', 'pred_single_additive'])
    # Align dt onto df_z['mutant'] if order ever differs
    if len(dt) == n_rows and (dt['mutant'].astype(str).to_numpy() == mut_s.to_numpy()).all():
        ren_s = dt['mut_type_renumbered'].astype(str)
        n_mut = dt['n_mut'].to_numpy(dtype=np.int32)
        dt_to_z_idx = None
    else:
        dt_u = dt.drop_duplicates('mutant').set_index('mutant')
        ren_s = mut_s.map(dt_u['mut_type_renumbered']).astype(str)
        n_mut = mut_s.map(dt_u['n_mut']).fillna(1).to_numpy(dtype=np.int32)
        dt_idx_map = pd.Series(np.arange(len(dt)), index=dt['mutant'].astype(str)).groupby(level=0).first()
        dt_to_z_idx = mut_s.map(dt_idx_map).to_numpy()

    has_mm = bool((n_mut > 1).any())
    has_dbl = bool((n_mut == 2).any())

    def _map_col(fp: Path | None, key_col: str, val_col: str, target_s: pd.Series) -> np.ndarray:
        if fp is None or not fp.exists():
            return np.full(n_rows, np.nan, dtype=np.float64)
        d = pd.read_csv(fp, usecols=[key_col, val_col]).drop_duplicates(key_col)
        return target_s.map(d.set_index(key_col)[val_col]).to_numpy(dtype=np.float64)

    def _load_rowid(fp: Path) -> np.ndarray:
        arr_dt = np.full(len(dt), np.nan, dtype=np.float64)
        if not fp.exists():
            return np.full(n_rows, np.nan, dtype=np.float64)
        dg = pd.read_csv(fp, usecols=['row_id', 'pred'])
        rid = dg['row_id'].to_numpy(dtype=int)
        ok = (rid >= 0) & (rid < len(dt))
        arr_dt[rid[ok]] = dg['pred'].to_numpy(dtype=np.float64)[ok]
        if dt_to_z_idx is None:
            return arr_dt
        out = np.full(n_rows, np.nan, dtype=np.float64)
        ok_m = np.isfinite(dt_to_z_idx)
        out[ok_m] = arr_dt[dt_to_z_idx[ok_m].astype(int)]
        return out

    def _mean_seeds(arrs: list[np.ndarray]) -> np.ndarray:
        mat = np.vstack(arrs)
        with np.errstate(invalid='ignore'):
            return np.nanmean(mat, axis=0)

    # Extra models (10)
    extra_vecs: list[np.ndarray] = []

    # 1 & 2. ESM-MSR (sigma=1.0) and ESM-MSR (sigma=0.5)
    for sigma in (1.0, 0.5):
        arrs = []
        for k in SEEDS:
            fc = _comb_csv_path('FINAL_p0', k, dms, sigma) if has_mm else None
            if fc is not None and fc.exists():
                v = _map_col(fc, 'mut_type_renumbered', 'combined_pred', ren_s)
            else:
                fw = _wt_csv_path('FINAL_p0', k, dms, sigma, include_fallback_small=True)
                v = _map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
            arrs.append(v)
        extra_vecs.append(_mean_seeds(arrs))

    # 3 & 4. ESMC-6B-MSR (sigma=1.0) and ESMC-6B-MSR (sigma=0.5) — sequence-only, 3 seeds
    for sigma in (1.0, 0.5):
        wt_root = resolve_family_dir(MSR_ROOT / ('final_pgym_wt' if sigma == 1.0 else 'final_pgym_wt_sigma0.5'), 'FINAL_p0_esmc6b')
        cb_root = resolve_family_dir(MSR_ROOT / ('final_pgym_comb' if sigma == 1.0 else 'final_pgym_comb_sigma0.5'), 'FINAL_p0_esmc6b')
        arrs = []
        for k in SEEDS:
            fc = (cb_root / f's{k}' / f'{dms}.csv') if has_mm else None
            if fc is not None and fc.exists():
                v = _map_col(fc, 'mut_type_renumbered', 'combined_pred', ren_s)
            else:
                fw = wt_root / f's{k}' / f'{dms}.csv'
                v = _map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
            arrs.append(v)
        extra_vecs.append(_mean_seeds(arrs))

    # 3. Mutate Everything
    me_arrs = []
    for k in SEEDS:
        if has_mm:
            fp = RETRAINED / f'mutate_everything/predictions/stage2/seed{k}/proteingym' / f'{dms}.csv'
            if fp.exists():
                dme = pd.read_csv(fp, usecols=['mut_info', 'ddg_pred'])
                t_s = ren_s if dme['mut_info'].isin(set(ren_s)).mean() >= dme['mut_info'].isin(set(mut_s)).mean() else mut_s
                s_map = dme.drop_duplicates('mut_info').set_index('mut_info')['ddg_pred']
                me_arrs.append(-t_s.map(s_map).to_numpy(dtype=np.float64))
            else:
                me_arrs.append(np.full(n_rows, np.nan))
        else:
            fp = RETRAINED / f'mutate_everything/predictions/stage1/seed{k}/proteingym' / f'{dms}.csv'
            me_arrs.append(_map_col(fp, 'mut_type_renumbered', 'pred_combined', ren_s))
    extra_vecs.append(_mean_seeds(me_arrs))

    # 4. ThermoMPNN
    tmp_arrs = []
    for k in SEEDS:
        if has_dbl:
            fp = RETRAINED / f'thermompnn/predictions/epistatic_corrected/seed{k}/proteingym' / f'{dms}.csv'
            if fp.exists():
                dtd = pd.read_csv(fp, usecols=['mut_type_renumbered', 'n_mut', 'pred_single_additive', 'pred_combined']).drop_duplicates('mut_type_renumbered')
                dtd['v'] = np.where(dtd['n_mut'] == 2, dtd['pred_combined'], dtd['pred_single_additive'])
                tmp_arrs.append(ren_s.map(dtd.set_index('mut_type_renumbered')['v']).to_numpy(dtype=np.float64))
            else:
                tmp_arrs.append(np.full(n_rows, np.nan))
        else:
            fp = RETRAINED / f'thermompnn/predictions/single_additive/seed{k}/proteingym' / f'{dms}.csv'
            tmp_arrs.append(_map_col(fp, 'mut_type_renumbered', 'pred_single_additive', ren_s))
    extra_vecs.append(_mean_seeds(tmp_arrs))

    # 5. SPURS
    scol = 'SPURS_multi' if has_mm else 'SPURS_single_additive'
    sp_arrs = [
        _map_col(RETRAINED / f'spurs/predictions/seed{k}/proteingym' / f'{dms}.csv', 'mut_type_renumbered', scol, ren_s)
        for k in SEEDS
    ]
    extra_vecs.append(_mean_seeds(sp_arrs))

    # 6. GeoDDG-3D
    extra_vecs.append(_load_rowid(PUBLIC / 'geoddg/faspr/proteingym' / f'{dms}.csv'))

    # 7. Rosetta (singles summed additively on multi-mutants, scaled 1/2.94)
    idx_i = dms_to_i.get(dms, -1)
    rmap = ro_by_i.get(idx_i)
    if rmap is None:
        extra_vecs.append(np.full(n_rows, np.nan, dtype=np.float64))
    elif not has_mm:
        extra_vecs.append(mut_s.str[1:].map(rmap).to_numpy(dtype=np.float64))
    else:
        rv = np.empty(n_rows, dtype=np.float64)
        for r_i, m_str in enumerate(mut_s):
            tot = 0.0
            ok_m = True
            for tok in m_str.split(':'):
                val = rmap.get(tok[1:])
                if val is None:
                    ok_m = False
                    break
                tot += val
            rv[r_i] = tot if ok_m else np.nan
        extra_vecs.append(rv)

    # 8. ESM3ΔG*
    extra_vecs.append(_load_rowid(PUBLIC / 'esm3dg/proteingym' / f'{dms}.csv'))

    # 9 & 10. ESM3-medium & ESM3-large (independent-masked true zero-shot; 173/176)
    for sub in ('esm3-medium-2024-08', 'esm3-large-2024-03'):
        cb_f = cat_root / sub / 'proteingym_full_multi' / f'{dms}.csv'
        wt_f = cat_root / sub / 'proteingym_wt' / f'{dms}.csv'
        v = np.full(n_rows, np.nan, dtype=np.float64)
        if has_mm and cb_f.exists():
            hdr = set(pd.read_csv(cb_f, nrows=0).columns)
            if 'combined_pred' in hdr:
                kcol = 'mut_type_renumbered' if 'mut_type_renumbered' in hdr else 'mutant'
                v = _map_col(cb_f, kcol, 'combined_pred', ren_s if kcol == 'mut_type_renumbered' else mut_s)
        if not np.isfinite(v).any() and wt_f.exists():
            hdr = set(pd.read_csv(wt_f, nrows=0).columns)
            col = 'wt_lora_pred' if 'wt_lora_pred' in hdr else ('esm3_score' if 'esm3_score' in hdr else None)
            if col is not None:
                kcol = 'mut_type_renumbered' if 'mut_type_renumbered' in hdr else 'mutant'
                v = _map_col(wt_f, kcol, col, ren_s if kcol == 'mut_type_renumbered' else mut_s)
        extra_vecs.append(v)

    # Stack (105, N) and standardize each row to zero mean, unit SD (leaving NaNs intact)
    X_pub = df_z[pub_cols].to_numpy(dtype=np.float64).T  # (95, N)
    X = np.vstack([X_pub, np.vstack(extra_vecs)])  # (105, N)
    M_tot = X.shape[0]
    Z = np.full((M_tot, n_rows), np.nan, dtype=np.float32)
    for m_i in range(M_tot):
        x = X[m_i]
        ok = np.isfinite(x)
        if ok.sum() < 3:
            continue
        xv = x[ok]
        sd = float(np.std(xv))
        if sd <= 0.0:
            continue
        mu = float(np.mean(xv))
        Z[m_i, ok] = ((xv - mu) / sd).astype(np.float32)
    return y, Z


# --------------------------------------------------------------------------------------------------
# Stage 1: Closed-form BLAS screen across ALL 5,460 pairs
# --------------------------------------------------------------------------------------------------
def _stage1_worker(dms: str) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Compute closed-form z-score screen Sz, rank-normal screen Su, and exact single rhos."""
    y, Z = _load_assay_z_matrix(dms)
    M_tot, N = Z.shape
    ry = rankdata(y)
    ry = (ry - ry.mean()) / max(float(ry.std()), 1e-12)
    ry32 = ry.astype(np.float32)
    ry_unit = _prerank_unit(y)

    # Exact single-model Spearman + Van der Waerden rank-normal matrix U
    singles = np.full(M_tot, np.nan, dtype=np.float64)
    U = np.zeros((M_tot, N), dtype=np.float32)
    Z0 = np.zeros((M_tot, N), dtype=np.float32)
    valid_m = np.zeros(M_tot, dtype=bool)
    for m_i in range(M_tot):
        z = Z[m_i]
        ok = np.isfinite(z)
        n_ok = int(ok.sum())
        if n_ok < 3:
            continue
        valid_m[m_i] = True
        singles[m_i] = _exact_spearman_preranked(z.astype(np.float64), ry_unit, y)
        # Fill missing with 0 (neutral mean) for closed-form screen only
        Z0[m_i, ok] = z[ok]
        if n_ok < N:
            sd = float(np.std(Z0[m_i]))
            if sd > 0:
                Z0[m_i] /= sd
        rk = rankdata(z[ok])
        u_ok = ndtri((rk - 0.5) / float(n_ok)).astype(np.float32)
        u_ok -= u_ok.mean()
        usd = float(u_ok.std())
        if usd > 0:
            u_ok /= usd
        U[m_i, ok] = u_ok
        if n_ok < N:
            usd2 = float(np.std(U[m_i]))
            if usd2 > 0:
                U[m_i] /= usd2

    # BLAS matrix multiply for ALL M*(M-1)/2 pairs simultaneously!
    cz = (Z0 @ ry32) / float(N)
    Rz = (Z0 @ Z0.T) / float(N)
    Sz = (cz[:, None] + cz[None, :]) / np.sqrt(np.maximum(2.0 * (1.0 + Rz), 1e-6))

    cu = (U @ ry32) / float(N)
    Ru = (U @ U.T) / float(N)
    Su = (cu[:, None] + cu[None, :]) / np.sqrt(np.maximum(2.0 * (1.0 + Ru), 1e-6))

    # Mask invalid models as NaN
    bad = ~valid_m
    Sz[bad, :] = np.nan
    Sz[:, bad] = np.nan
    Su[bad, :] = np.nan
    Su[:, bad] = np.nan

    iu = np.triu_indices(M_tot, k=1)
    return dms, singles, Sz[iu].astype(np.float32), Su[iu].astype(np.float32)


# --------------------------------------------------------------------------------------------------
# Stage 2: Exact Spearman's rho on all selected candidate pairs
# --------------------------------------------------------------------------------------------------
def _stage2_worker(dms: str) -> tuple[str, np.ndarray]:
    """Compute 100% exact Spearman's rho for 0.5 * (z_i + z_j) on all candidate pairs."""
    cand_pairs = _STATE['cand_pairs']
    y, Z = _load_assay_z_matrix(dms)
    ry_unit = _prerank_unit(y)
    out = np.full(len(cand_pairs), np.nan, dtype=np.float64)
    for idx_p, (i, j) in enumerate(cand_pairs):
        out[idx_p] = _exact_spearman_preranked(0.5 * (Z[i].astype(np.float64) + Z[j].astype(np.float64)), ry_unit, y)
    return dms, out


# --------------------------------------------------------------------------------------------------
# Official ProteinGym hierarchy aggregation & category-stratified unit bootstrap
# --------------------------------------------------------------------------------------------------
def _collapse_pgym(mat_assay: np.ndarray, cats: pd.Series, unips: pd.Series) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Collapse (176, K) per-assay scores -> per-category unit arrays (n_u, K) and 5-cat macro avg (K,)."""
    cat_u: dict[str, np.ndarray] = {}
    cat_means = []
    for c_nm in PG_CATEGORIES:
        mask_c = np.flatnonzero((cats == c_nm).to_numpy())
        u_df = pd.DataFrame({'u': unips.iloc[mask_c].to_numpy(), 'idx': mask_c})
        u_lists = [sub['idx'].to_numpy() for _, sub in u_df.groupby('u', sort=False)]
        with np.errstate(invalid='ignore'):
            u_arr = np.stack([np.nanmean(mat_assay[idxs], axis=0) for idxs in u_lists], axis=0)
            cat_u[c_nm] = u_arr
            cat_means.append(np.nanmean(u_arr, axis=0))
    pg_avg = np.mean(np.stack(cat_means, axis=0), axis=0)
    return cat_u, pg_avg


def _boot_pgym(cat_u: dict[str, np.ndarray], B: int, seed: int = 777) -> np.ndarray:
    """Category-stratified (UniProt_ID, Selection Type) unit bootstrap -> (B, K) PG avg draws."""
    rng = np.random.default_rng(seed)
    c_draws = []
    for c_nm in PG_CATEGORIES:
        u_arr = cat_u[c_nm]  # (n_u, K)
        n_u = u_arr.shape[0]
        w_c = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B).astype(np.float64)  # (B, n_u)
        valid = np.isfinite(u_arr).astype(np.float64)
        u0 = np.where(np.isfinite(u_arr), u_arr, 0.0)
        with np.errstate(invalid='ignore', divide='ignore'):
            c_draws.append((w_c @ u0) / (w_c @ valid))
    return np.mean(np.stack(c_draws, axis=0), axis=0)


# --------------------------------------------------------------------------------------------------
# Plotting (Standalone single-panel figure: Biophysical-2 vs Functional-3 2-way Pareto frontier)
# --------------------------------------------------------------------------------------------------
def _render_figure(df_singles: pd.DataFrame, df_pairs: pd.DataFrame, B: int, out_si: Path, out_work: Path) -> None:
    def _build():
        fig, axb = plt.subplots(figsize=(10.4, 6.7), facecolor='white')
        axb.set_xlim(0.32, 0.875)
        axb.set_ylim(0.24, 0.578)

        comp = load_wt_vs_combined_companions()

        s_clean = df_singles[~df_singles['has_overlap']].copy()
        p_clean = df_pairs[~df_pairs['has_overlap']].copy()

        # Single models muted background
        mod_specs = [
            ('Sequence-only', '#c5ccd3', 'o', 24, 0.55, 'Single: Sequence-only'),
            ('Structure + Sequence (no MSA)', '#85b8d9', 's', 28, 0.65, 'Single: Structure + Seq., no MSA'),
            ('MSA / Retrieval', '#f0b27a', '^', 30, 0.68, 'Single: MSA / Retrieval'),
            ('Stability baseline (clean)', '#7dcea0', 'D', 30, 0.76, 'Single: Stability baseline'),
            ('ESM-MSR', '#222222', 's', 48, 0.95, 'Single: ESM-MSR (σ = 0.5, 1.0)'),
            ('ESMC-6B-MSR', '#8e1b61', 'o', 48, 0.95, 'Single: ESMC-6B-MSR (σ = 0.5, 1.0)'),
        ]
        mod_counts: dict[str, int] = {}
        for mod, col, mk, sz, al, _ in mod_specs:
            sub = s_clean[s_clean['modality'] == mod]
            mod_counts[mod] = len(sub)
            if mod in ('ESM-MSR', 'ESMC-6B-MSR'):
                continue
            sub_plot = sub[sub['model'] != 'ProSST-2048'] if mod == 'Structure + Sequence (no MSA)' else sub
            if len(sub_plot):
                axb.scatter(
                    sub_plot['Biophys2_macro'], sub_plot['Func3_macro'],
                    c=col, marker=mk, s=sz, alpha=al, edgecolors='none', zorder=2,
                )

        # Render canonical WT-view (hollow) for ProSST-2048, and WT-view (hollow) + Combined/Dual-view (solid) pairs for MSR models
        sub_p2048 = s_clean[s_clean['model'] == 'ProSST-2048']
        if len(sub_p2048):
            rp2 = sub_p2048.iloc[0]
            axb.scatter(
                float(rp2['Biophys2_macro']),
                float(rp2['Func3_macro']),
                s=44,
                marker='s',
                facecolor='#ffffff',
                edgecolor='#1b4f72',
                linewidth=1.35,
                zorder=7,
            )
        for s_nm, comp_key, m_col, mk_shape in (
            ('ESM-MSR σ = 0.5', 'ESM-MSR σ=0.5', '#4d4d4d', 's'),
            ('ESM-MSR', 'ESM-MSR', '#111111', 's'),
            ('ESMC-6B-MSR σ = 0.5', 'ESMC-6B-MSR σ=0.5', '#b84b8a', 'o'),
            ('ESMC-6B-MSR', 'ESMC-6B-MSR', '#8e1b61', 'o'),
        ):
            sub_m = s_clean[s_clean['model'] == s_nm]
            if len(sub_m):
                rm_s = sub_m.iloc[0]
                draw_wt_combined_pair(
                    axb,
                    float(comp.loc[(comp_key, 'wt'), 'biophys2_seedmean']),
                    float(comp.loc[(comp_key, 'wt'), 'func3_seedmean']),
                    float(rm_s['Biophys2_macro']),
                    float(rm_s['Func3_macro']),
                    color=m_col,
                    s_solid=48,
                    s_hollow=44,
                    marker=mk_shape,
                    solid_edge='#ffffff',
                    solid_lw=0.70,
                    hollow_lw=1.30,
                    z_link=6,
                    z_hollow=7,
                    z_solid=8,
                )

        def _pareto_pts(df_in: pd.DataFrame) -> pd.DataFrame:
            A = df_in[['Biophys2_macro', 'Func3_macro']].to_numpy(float)
            nd = [
                i for i in range(len(A))
                if np.all(np.isfinite(A[i])) and not any(
                    np.all(A[j] >= A[i]) and np.any(A[j] > A[i])
                    for j in range(len(A)) if j != i and np.all(np.isfinite(A[j]))
                )
            ]
            return df_in.iloc[nd].sort_values('Biophys2_macro', ascending=False)

        def _draw_staircase(df_pf: pd.DataFrame, color: str, ls: str, lw: float, z: int):
            px = df_pf['Biophys2_macro'].to_numpy(float)
            py = df_pf['Func3_macro'].to_numpy(float)
            sx, sy = [px[0]], [py[0]]
            for k in range(len(px) - 1):
                sx.extend([px[k + 1], px[k + 1]])
                sy.extend([py[k], py[k + 1]])
            axb.plot(sx, sy, color=color, ls=ls, lw=lw, zorder=z)

        pf_s = _pareto_pts(s_clean)
        _draw_staircase(pf_s, '#444444', '--', 1.45, 4)

        # Candidate 2-way ensembles (disjoint MSA vs no-MSA scatter) + 2-way Pareto frontiers
        p_msa = p_clean[p_clean['uses_msa']]
        p_nomsa = p_clean[~p_clean['uses_msa']]
        axb.scatter(
            p_msa['Biophys2_macro'], p_msa['Func3_macro'],
            c='#e6b0aa', marker='^', s=15, alpha=0.26, edgecolors='none', zorder=3,
        )
        axb.scatter(
            p_nomsa['Biophys2_macro'], p_nomsa['Func3_macro'],
            c='#a9cce3', marker='s', s=15, alpha=0.28, edgecolors='none', zorder=3,
        )

        pf_p = _pareto_pts(p_clean)
        pf_p_msa = pf_p[pf_p['uses_msa']]
        pf_p_nomsa = _pareto_pts(p_nomsa)
        _draw_staircase(pf_p, '#b03a2e', '-', 1.85, 6)
        _draw_staircase(pf_p_nomsa, '#1f618d', '-', 1.65, 6)

        # Highlight Pareto frontier vertices by modality (▲ MSA, ■ no-MSA) without overlapping shapes
        axb.scatter(
            pf_p_msa['Biophys2_macro'], pf_p_msa['Func3_macro'],
            c='#b03a2e', marker='^', s=58, edgecolor='#111111', lw=0.8, zorder=8,
        )
        axb.scatter(
            pf_p_nomsa['Biophys2_macro'], pf_p_nomsa['Func3_macro'],
            c='#1f618d', marker='s', s=50, edgecolor='#111111', lw=0.8, zorder=8,
        )

        # Annotate ALL 9 2-way Pareto frontier ensembles cleanly outside the frontier with zero collisions
        pf_ann_specs = [
            # (model_a, model_b, label, (tx, ty), ha, va, color)
            ('ProSST-4096', 'S3F_MSA', 'ProSST-4096 + S3F_MSA\n(top functional)', (0.580, 0.528), 'right', 'bottom', '#7b241c'),
            ('ProSST-4096', 'ESM3-large', 'ProSST-4096 + ESM3-large\n(173/176)', (0.618, 0.544), 'left', 'bottom', '#1f618d'),
            ('ProSST-4096', 'VenusREM', 'ProSST-4096 + VenusREM', (0.654, 0.525), 'left', 'bottom', '#7b241c'),
            ('ProSST-4096', 'ESMC-6B-MSR σ = 0.5', 'ProSST-4096 + ESMC-6B-MSR σ = 0.5\n(#2 overall)', (0.688, 0.499), 'left', 'bottom', '#8e1b61'),
            ('ProSST-4096', 'ESM-MSR σ = 0.5', 'ProSST-4096 + ESM-MSR σ = 0.5', (0.708, 0.484), 'left', 'center', '#154360'),
            ('ProSST-4096', 'ESM-MSR', 'ProSST-4096 + ESM-MSR\n(top overall & no-MSA)', (0.712, 0.464), 'left', 'center', '#154360'),
            ('ProSST-4096', 'ESMC-6B-MSR', 'ProSST-4096 + ESMC-6B-MSR', (0.714, 0.440), 'left', 'center', '#8e1b61'),
            ('ESM-MSR σ = 0.5', 'ESMC-6B-MSR', 'ESM-MSR σ = 0.5 + ESMC-6B-MSR', (0.716, 0.416), 'left', 'center', '#8e1b61'),
            ('ESM-MSR', 'ESMC-6B-MSR', 'ESM-MSR + ESMC-6B-MSR\n(top biophysical)', (0.716, 0.395), 'left', 'top', '#8e1b61'),
        ]
        for ma, mb, lbl, (tx, ty), ha, va, col_t in pf_ann_specs:
            sub_p = p_clean[
                ((p_clean['model_a'] == ma) & (p_clean['model_b'] == mb))
                | ((p_clean['model_a'] == mb) & (p_clean['model_b'] == ma))
            ]
            if len(sub_p):
                rp = sub_p.iloc[0]
                axb.annotate(
                    lbl, (rp['Biophys2_macro'], rp['Func3_macro']), xytext=(tx, ty), textcoords='data',
                    fontsize=6.8, fontweight='bold', color=col_t,
                    ha=ha, va=va,
                    arrowprops=dict(arrowstyle='-', color='#666666', lw=0.65, shrinkA=1.2, shrinkB=4.0),
                    bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.30), zorder=10,
                )
        for s_nm, s_lbl, dx, dy, col_t in (
            ('S3F_MSA', 'S3F_MSA', -14, 10, '#8a4b00'),
            ('VenusREM', 'VenusREM', -18, 8, '#8a4b00'),
            ('ProSST-2048', 'ProSST-2048', -22, -4, '#1b4f72'),
            ('ESM-MSR', 'ESM-MSR', -16, -15, '#111111'),
            ('ESM-MSR σ = 0.5', 'ESM-MSR\nσ = 0.5', 8, 8, '#444444'),
            ('ESMC-6B-MSR', 'ESMC-6B-MSR', 14, -14, '#8e1b61'),
            ('ESMC-6B-MSR σ = 0.5', 'ESMC-6B-MSR σ = 0.5', -16, -24, '#8e1b61'),
            ('Mutate Everything', 'Mutate Everything', -18, 6, '#1e8449'),
            ('SPURS', 'SPURS', -24, -4, '#1e8449'),
            ('ThermoMPNN', 'ThermoMPNN', -16, -8, '#1e8449'),
        ):
            sub_s = s_clean[s_clean['model'] == s_nm]
            if len(sub_s):
                rs = sub_s.iloc[0]
                axb.annotate(
                    s_lbl, (rs['Biophys2_macro'], rs['Func3_macro']), xytext=(dx, dy), textcoords='offset points',
                    fontsize=6.7, fontweight='semibold', color=col_t,
                    ha='left' if dx >= 0 else 'right', va='bottom' if dy >= 0 else 'top',
                    arrowprops=dict(arrowstyle='-', color='#888888', lw=0.58, shrinkA=1, shrinkB=4),
                    bbox=dict(fc='white', ec='none', alpha=0.80, pad=0.28), zorder=9,
                )

        axb.set_xlabel("Biophysical properties: mean Spearman's ρ\n(Stability [n = 37] & Expression [n = 18])", fontsize=9.8)
        axb.set_ylabel("Functional properties: mean Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])", fontsize=9.8)
        axb.grid(color=style.GRID, lw=0.6, zorder=0)
        axb.spines['top'].set_visible(False)
        axb.spines['right'].set_visible(False)

        leg_handles = [
            Line2D([0], [0], color='#b03a2e', ls='-', lw=1.85, marker='^', mfc='#b03a2e', mec='#111111', mew=0.7, ms=6.0,
                   label=f'2-way Pareto, all ({len(pf_p)} pts; ▲ MSA)'),
            Line2D([0], [0], color='#1f618d', ls='-', lw=1.65, marker='s', mfc='#1f618d', mec='#111111', mew=0.7, ms=5.6,
                   label=f'2-way Pareto, no-MSA ({len(pf_p_nomsa)} pts; ■)'),
            Line2D([0], [0], color='#444444', ls='--', lw=1.45,
                   label=f'Single-model Pareto ({len(pf_s)} of {len(s_clean)})'),
            Line2D([0], [0], color='none', marker='s', mfc='#a9cce3', mec='none', ms=5.0,
                   label='Candidate 2-way pair (■ no-MSA, ▲ MSA)'),
            Line2D([0], [0], color='none', marker='s', mfc='#222222', mec='none', ms=5.8,
                   label=f"Single: ESM-MSR ({mod_counts['ESM-MSR']})"),
            Line2D([0], [0], color='none', marker='o', mfc='#8e1b61', mec='none', ms=5.8,
                   label=f"Single: ESMC-6B-MSR ({mod_counts['ESMC-6B-MSR']})"),
            Line2D([0], [0], color='none', marker='D', mfc='#7dcea0', mec='none', ms=5.2,
                   label=f"Single: Stability baseline ({mod_counts['Stability baseline (clean)']})"),
            Line2D([0], [0], color='none', marker='s', mfc='#85b8d9', mec='none', ms=5.2,
                   label=f"Single: Structure + Seq., no MSA ({mod_counts['Structure + Sequence (no MSA)']})"),
            Line2D([0], [0], color='none', marker='^', mfc='#f0b27a', mec='none', ms=5.6,
                   label=f"Single: MSA / Retrieval ({mod_counts['MSA / Retrieval']})"),
            Line2D([0], [0], color='none', marker='o', mfc='#c5ccd3', mec='none', ms=5.2,
                   label=f"Single: Sequence-only ({mod_counts['Sequence-only']})"),
            Line2D([0], [0], color='none', marker='s', mfc='#ffffff', mec='#333333', mew=1.25, ms=5.2,
                   label='WT-view / additive (open; filled = combined)'),
        ]
        axb.legend(
            handles=leg_handles, loc='lower right', ncol=2, fontsize=6.8,
            frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95,
            columnspacing=0.85, handletextpad=0.38, borderpad=0.38, labelspacing=0.25,
        )
        fig.tight_layout()
        return fig

    style.save(_build(), out_si)
    style.save(_build(), out_work)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Find best 2-way ensembles across all 105 ProteinGym models (176 held-out assays).')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    ap.add_argument('--fast', action='store_true', help='Draft mode: set B = 100.')
    ap.add_argument('--workers', type=int, default=6, help='CPU worker processes (default: 6).')
    ap.add_argument('--refresh', action='store_true', help='Recompute Stage 1 & Stage 2 from CSVs.')
    ap.add_argument('--plot-only', action='store_true', help='Re-render from cached exact bundle.')
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    B = 100 if args.fast else int(args.B)
    work_dir = results_dir('99_misc/pgym_2way_all', create=True)
    supp_dir = results_dir('00_supplementary_figs', create=True)
    ann_dir = supp_dir / 'annotations'
    src_dir = supp_dir / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    bundle_pkl = work_dir / f'pgym_all107_2way_bundle_B{B}.pkl'
    stage2_pkl = work_dir / 'pgym_all107_2way_stage2_exact.pkl'
    singles_csv = work_dir / 'pgym_all107_singles_exact.csv'
    pairs_csv = work_dir / 'pgym_all107_2way_exact.csv'

    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref176.index)
    cats = ref176['category'].astype(str)
    unips = ref176['uniprot'].astype(str)

    if args.plot_only and bundle_pkl.exists():
        with open(bundle_pkl, 'rb') as fh:
            bundle = pickle.load(fh)
        df_singles = bundle['df_singles']
        df_pairs = bundle['df_pairs']
        B = int(bundle['B'])
    elif args.plot_only and singles_csv.exists() and pairs_csv.exists():
        df_singles = pd.read_csv(singles_csv)
        df_pairs = pd.read_csv(pairs_csv)
        B = int(df_pairs['B'].iloc[0]) if 'B' in df_pairs.columns and len(df_pairs) else B
    else:
        if stage2_pkl.exists() and not args.refresh:
            print(f'[Cache] Loading exact Stage-2 per-assay results from {stage2_pkl.name}...', flush=True)
            with open(stage2_pkl, 'rb') as fh:
                s2 = pickle.load(fh)
            all_models = s2['models']
            cand_pairs = s2['cand_pairs']
            singles_assay = s2['singles_assay']
            pairs_assay = s2['pairs_assay']
        else:
            zdir = MSR_ROOT / 'zero_shot'
            base = {'mutant', 'mutated_sequence', 'DMS_score', 'DMS_score_bin'}
            pub_cols = [c for c in pd.read_csv(zdir / f'{dms_ids[0]}.csv', nrows=0).columns if c not in base]
            all_models = pub_cols + EXTRA_MODELS
            M_tot = len(all_models)
            iu_i, iu_j = np.triu_indices(M_tot, k=1)
            n_all_pairs = len(iu_i)
            print(f'Roster: {len(pub_cols)} published + {len(EXTRA_MODELS)} evaluated = {M_tot} models ({n_all_pairs:,} 2-way pairs across {len(dms_ids)} held-out assays)', flush=True)

            # Pre-index Rosetta singles (3-iter mean, scaled 1/2.94)
            ref_full = pd.read_csv(PGYM_REF_CSV)
            dms_to_i = {str(d): int(i) for i, d in enumerate(ref_full['DMS_id'])}
            ro_raw = pd.read_csv(PUBLIC / 'rosetta/raw_narval/proteingym_cartesian_preds_3iter.csv')
            if 'Unnamed: 0' in ro_raw.columns and 'protein' not in ro_raw.columns:
                ro_raw = ro_raw.rename(columns={'Unnamed: 0': 'protein'})
            kp = ro_raw['protein'].astype(str).str.extract(r'^P(?P<i>\d+)_(?P<pm>.+)$')
            ro_raw = ro_raw.assign(i=kp['i'].astype(int), pm=kp['pm'])
            need_is = {dms_to_i[d] for d in dms_ids if d in dms_to_i}
            ro_sub = ro_raw[ro_raw['i'].isin(need_is)]
            ro_by_i: dict[int, dict[str, float]] = {}
            for idx_i, g in ro_sub.groupby('i', sort=False):
                g_ded = g.drop_duplicates('pm')
                vals = g_ded['cartesian_ddg_dir'].to_numpy(dtype=np.float64) / 2.94
                ro_by_i[int(idx_i)] = {pm: float(v) for pm, v in zip(g_ded['pm'].to_numpy(), vals) if np.isfinite(v)}

            _STATE['pub_cols'] = pub_cols
            _STATE['ro_by_i'] = ro_by_i
            _STATE['dms_to_i'] = dms_to_i

            # ---- Stage 1: Closed-form BLAS screen across ALL 5,460 pairs ----
            t1 = time.perf_counter()
            print(f'[Stage 1] Screening all {n_all_pairs:,} pairs across {len(dms_ids)} assays ({args.workers} CPU workers)...', flush=True)
            singles_map, sz_map, su_map = {}, {}, {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for dms, sg, sz, su in ex.map(_stage1_worker, dms_ids):
                    singles_map[dms] = sg
                    sz_map[dms] = sz
                    su_map[dms] = su
            singles_assay = np.stack([singles_map[d] for d in dms_ids], axis=0)  # (176, 105)
            sz_assay = np.stack([sz_map[d] for d in dms_ids], axis=0)            # (176, 5460)
            su_assay = np.stack([su_map[d] for d in dms_ids], axis=0)            # (176, 5460)
            print(f'[Stage 1] Done in {time.perf_counter() - t1:.1f}s.', flush=True)

            # Aggregate Stage 1 screens under official ProteinGym hierarchy
            cat_s, pg_singles = _collapse_pgym(singles_assay, cats, unips)
            cat_sz, pg_sz = _collapse_pgym(sz_assay, cats, unips)
            cat_su, pg_su = _collapse_pgym(su_assay, cats, unips)

            # Build comprehensive candidate set of pairs guaranteed to cover global, no-MSA, seq-only,
            # ESM-MSR, per-category, and Pareto winners
            cand_set: set[tuple[int, int]] = set()
            is_msa_pair = np.array([uses_msa(all_models[i]) or uses_msa(all_models[j]) for i, j in zip(iu_i, iu_j)])
            is_seq_pair = np.array([is_seq_only(all_models[i]) and is_seq_only(all_models[j]) for i, j in zip(iu_i, iu_j)])
            is_msr_pair = np.array([all_models[i].startswith('ESM-MSR') or all_models[j].startswith('ESM-MSR') for i, j in zip(iu_i, iu_j)])
            is_esmc_pair = np.array([all_models[i].startswith('ESMC-6B-MSR') or all_models[j].startswith('ESMC-6B-MSR') for i, j in zip(iu_i, iu_j)])

            def _add_top(scores: np.ndarray, mask: np.ndarray | None, k: int):
                sc = np.where(mask, scores, -np.inf) if mask is not None else scores
                sc = np.where(np.isfinite(sc), sc, -np.inf)
                top_idx = np.argsort(sc)[::-1][:k]
                for p_i in top_idx:
                    if np.isfinite(sc[p_i]):
                        cand_set.add((int(iu_i[p_i]), int(iu_j[p_i])))

            for sc in (pg_sz, pg_su):
                _add_top(sc, None, 150)
                _add_top(sc, ~is_msa_pair, 100)
                _add_top(sc, is_seq_pair, 60)
                _add_top(sc, is_msr_pair, 60)
                _add_top(sc, is_esmc_pair, 60)
            # Top 25 per category + Top 30 Biophys-2 + Top 30 Func-3
            for cat_dict in (cat_sz, cat_su):
                for c_nm in PG_CATEGORIES:
                    _add_top(np.nanmean(cat_dict[c_nm], axis=0), None, 25)
                b2 = 0.5 * (np.nanmean(cat_dict['Stability'], axis=0) + np.nanmean(cat_dict['Expression'], axis=0))
                f3 = (np.nanmean(cat_dict['Activity'], axis=0) + np.nanmean(cat_dict['Binding'], axis=0) + np.nanmean(cat_dict['OrganismalFitness'], axis=0)) / 3.0
                _add_top(b2, None, 35)
                _add_top(f3, None, 35)
                _add_top(b2, ~is_msa_pair, 25)
                _add_top(f3, ~is_msa_pair, 25)
            # Plus ALL pairs among Top 25 individual models (300 pairs)
            top25_m = np.argsort(np.where(np.isfinite(pg_singles), pg_singles, -np.inf))[::-1][:25]
            for a_i in range(len(top25_m)):
                for b_i in range(a_i + 1, len(top25_m)):
                    u, v = int(top25_m[a_i]), int(top25_m[b_i])
                    cand_set.add((min(u, v), max(u, v)))

            cand_pairs = sorted(cand_set)
            _STATE['cand_pairs'] = cand_pairs

            # ---- Stage 2: Exact Spearman's rho on all candidate pairs ----
            t2 = time.perf_counter()
            print(f'[Stage 2] Computing 100% exact Spearman on {len(cand_pairs):,} candidate pairs across {len(dms_ids)} assays...', flush=True)
            p2_map = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for dms, vec in ex.map(_stage2_worker, dms_ids):
                    p2_map[dms] = vec
            pairs_assay = np.stack([p2_map[d] for d in dms_ids], axis=0)  # (176, n_cand)
            print(f'[Stage 2] Done in {time.perf_counter() - t2:.1f}s.', flush=True)

            atomic_pickle_dump(dict(
                models=all_models, cand_pairs=cand_pairs, dms_ids=dms_ids,
                singles_assay=singles_assay, pairs_assay=pairs_assay,
            ), stage2_pkl)

        # ---- Official ProteinGym hierarchy + paired category-stratified bootstrap ----
        cat_s, pg_s = _collapse_pgym(singles_assay, cats, unips)
        cat_p, pg_p = _collapse_pgym(pairs_assay, cats, unips)

        # Combined (162 units, M + n_cand) bootstrap so singles and pairs share exact bootstrap draws!
        cat_both = {c_nm: np.hstack([cat_s[c_nm], cat_p[c_nm]]) for c_nm in PG_CATEGORIES}
        boot_both = _boot_pgym(cat_both, B=B, seed=777)
        M_tot = len(all_models)
        boot_s = boot_both[:, :M_tot]
        boot_p = boot_both[:, M_tot:]

        # Build singles summary table
        s_rows = []
        for i, m in enumerate(all_models):
            lo, hi = ci(boot_s[:, i])
            c_m = {c_nm: float(np.nanmean(cat_s[c_nm][:, i])) for c_nm in PG_CATEGORIES}
            s_rows.append(dict(
                model=m, modality=modality_of(m), uses_msa=uses_msa(m), is_seq_only=is_seq_only(m),
                has_overlap=(m == 'ESM3ΔG*'),
                n_scored=int(np.isfinite(singles_assay[:, i]).sum()),
                **c_m,
                Biophys2_macro=0.5 * (c_m['Stability'] + c_m['Expression']),
                Func3_macro=(c_m['Activity'] + c_m['Binding'] + c_m['OrganismalFitness']) / 3.0,
                PG_avg=float(pg_s[i]), lo=float(lo), hi=float(hi),
            ))
        df_singles = pd.DataFrame(s_rows).sort_values('PG_avg', ascending=False).reset_index(drop=True)

        # Reference best clean singles (overall & no-MSA)
        best_s_all_i = max([i for i, m in enumerate(all_models) if m != 'ESM3ΔG*'], key=lambda i: pg_s[i])
        best_s_nomsa_i = max([i for i, m in enumerate(all_models) if m != 'ESM3ΔG*' and not uses_msa(m)], key=lambda i: pg_s[i])
        b_s_all = boot_s[:, best_s_all_i]
        b_s_nomsa = boot_s[:, best_s_nomsa_i]

        def _one_sided_p(ba: np.ndarray, bb: np.ndarray) -> float:
            ok = np.isfinite(ba) & np.isfinite(bb)
            return float((1.0 + np.sum(ba[ok] <= bb[ok])) / (ok.sum() + 1.0)) if ok.any() else np.nan

        def _z_p(diff: float, ba: np.ndarray, bb: np.ndarray) -> float:
            ok = np.isfinite(ba) & np.isfinite(bb)
            if ok.sum() < 5:
                return np.nan
            se = float(np.std(ba[ok] - bb[ok], ddof=1))
            if se <= 0:
                return 0.0 if diff > 0 else 1.0
            return float(0.5 * erfc((diff / se) / np.sqrt(2.0)))

        n_all_pairs = M_tot * (M_tot - 1) // 2
        p_rows = []
        for idx_p, (i, j) in enumerate(cand_pairs):
            ma, mb = all_models[i], all_models[j]
            lo, hi = ci(boot_p[:, idx_p])
            c_m = {c_nm: float(np.nanmean(cat_p[c_nm][:, idx_p])) for c_nm in PG_CATEGORIES}
            val = float(pg_p[idx_p])
            best_c = max(float(pg_s[i]), float(pg_s[j]))
            d_c = val - best_c
            d_all = val - float(pg_s[best_s_all_i])
            d_nm = val - float(pg_s[best_s_nomsa_i])
            bp = boot_p[:, idx_p]
            p_const = max(_one_sided_p(bp, boot_s[:, i]), _one_sided_p(bp, boot_s[:, j]))
            p_all = _one_sided_p(bp, b_s_all)
            p_nm = _one_sided_p(bp, b_s_nomsa)
            pz_all = _z_p(d_all, bp, b_s_all)
            pz_nm = _z_p(d_nm, bp, b_s_nomsa)
            p_rows.append(dict(
                model_a=ma, model_b=mb,
                mod_a=modality_of(ma), mod_b=modality_of(mb),
                pair_modality=pair_modality_label(ma, mb),
                uses_msa=(uses_msa(ma) or uses_msa(mb)),
                is_seq_only=(is_seq_only(ma) and is_seq_only(mb)),
                has_esm_msr=(ma.startswith('ESM-MSR') or mb.startswith('ESM-MSR')),
                has_esmc_6b_msr=(ma.startswith('ESMC-6B-MSR') or mb.startswith('ESMC-6B-MSR')),
                has_overlap=(ma == 'ESM3ΔG*' or mb == 'ESM3ΔG*'),
                n_scored=int(np.isfinite(pairs_assay[:, idx_p]).sum()),
                **c_m,
                Biophys2_macro=0.5 * (c_m['Stability'] + c_m['Expression']),
                Func3_macro=(c_m['Activity'] + c_m['Binding'] + c_m['OrganismalFitness']) / 3.0,
                PG_avg=val, lo=float(lo), hi=float(hi),
                rho_a=float(pg_s[i]), rho_b=float(pg_s[j]),
                delta_vs_best_const=d_c, p_vs_best_const=p_const,
                delta_vs_best_single_all=d_all, p_vs_best_single_all=p_all,
                pz_bonf_all=min(1.0, pz_all * n_all_pairs),
                delta_vs_best_single_nomsa=d_nm, p_vs_best_single_nomsa=p_nm,
                pz_bonf_nomsa=min(1.0, pz_nm * n_all_pairs),
                B=B,
            ))
        df_pairs = pd.DataFrame(p_rows).sort_values('PG_avg', ascending=False).reset_index(drop=True)
        atomic_pickle_dump(dict(B=B, df_singles=df_singles, df_pairs=df_pairs), bundle_pkl)

    # Save CSVs (preserve full precision for Bonferroni p-values)
    atomic_to_csv(df_singles, singles_csv, index=False, float_format='%.6g')
    atomic_to_csv(df_pairs, pairs_csv, index=False, float_format='%.6g')
    atomic_to_csv(df_pairs, src_dir / '_pgym_all_published_2way_ensembles_sourcedata.csv', index=False, float_format='%.6g')

    # Render clean figure
    _render_figure(
        df_singles, df_pairs, B,
        supp_dir / '_pgym_all_published_2way_ensembles',
        work_dir / 'pgym_all_published_2way_ensembles',
    )

    # Write companion plain-text annotation
    s_clean = df_singles[~df_singles['has_overlap']]
    p_clean = df_pairs[~df_pairs['has_overlap']]
    p_nomsa = p_clean[~p_clean['uses_msa']]
    p_seq = p_clean[p_clean['is_seq_only']]
    p_msr = p_clean[p_clean['has_esm_msr']]
    p_esmc = p_clean[p_clean['has_esmc_6b_msr']] if 'has_esmc_6b_msr' in p_clean.columns else p_clean.iloc[0:0]
    n_clean_models = len(s_clean)
    n_tot_models = len(df_singles)
    n_clean_pairs = n_clean_models * (n_clean_models - 1) // 2
    n_tot_pairs = n_tot_models * (n_tot_models - 1) // 2
    comp_ann = load_wt_vs_combined_companions()

    def _pf_table(df_in: pd.DataFrame) -> pd.DataFrame:
        A = df_in[['Biophys2_macro', 'Func3_macro']].to_numpy(float)
        nd = [
            i for i in range(len(A))
            if np.all(np.isfinite(A[i])) and not any(
                np.all(A[j] >= A[i]) and np.any(A[j] > A[i])
                for j in range(len(A)) if j != i and np.all(np.isfinite(A[j]))
            )
        ]
        return df_in.iloc[nd].sort_values('Biophys2_macro', ascending=False)

    pf_p_all = _pf_table(p_clean)
    pf_p_nm = _pf_table(p_nomsa)

    def _cxy(mk: str, vw: str) -> str:
        return f"({comp_ann.loc[(mk, vw), 'biophys2_seedmean']:.4f}, {comp_ann.loc[(mk, vw), 'func3_seedmean']:.4f})"

    ann = [
        f'Supplementary Figure — Biophysical vs. Functional 2-way ensemble Pareto frontier across all {n_clean_models} clean ProteinGym models (176 unseen assays; B = {B:,})',
        '=====================================================================================================================================================',
        '',
        'Standalone 2D Pareto frontier of Biophysical properties (mean Spearman\'s rho across Stability [n = 37] and',
        'Expression [n = 18]) versus Functional properties (mean Spearman\'s rho across Activity [n = 38], Binding',
        f'[n = 13], and Organismal fitness [n = 70]) across all {n_clean_models} clean single models (95 published ProteinGym v1.3',
        f'zero-shot models plus {n_clean_models - 95} clean evaluated models: ESM-MSR, ESM-MSR sigma = 0.5, ESMC-6B-MSR, ESMC-6B-MSR',
        'sigma = 0.5, Mutate Everything, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta [1/2.94], ESM3-medium [173/176],',
        f'ESM3-large [173/176]; training-leaked ESM3ΔG* excluded) and their unsupervised 2-way within-assay z-score',
        f'ensembles (0.5 * (z_i + z_j); {n_clean_pairs:,} clean pairs) on the 176 unseen ProteinGym assays (four-part sequence +',
        'structure homology filter; 162 unique (UniProt_ID, Selection Type) units). Stage 1 screens all pairs via exact',
        'closed-form BLAS correlation; Stage 2 computes 100% exact Spearman\'s rho (scipy.stats.rankdata) across all 176 assays.',
        f'Bootstrap: category-stratified (UniProt_ID, Selection Type) unit bootstrap (B = {B:,}); Bonferroni',
        f'normal-tail p-values adjust over all {n_tot_pairs:,} pairs.',
        'ProSST-2048 is plotted with its canonical WT-view (additive) readout (open square); for ESM-MSR (sigma = 0.5, 1.0) and ESMC-6B-MSR (sigma = 0.5, 1.0),',
        'open markers indicate WT-view (additive) scoring throughout and filled markers indicate combined Dual-view scoring on',
        f"multi-mutant assays (ProSST-2048 WT = {_cxy('ProSST', 'wt')}; "
        f"ESM-MSR sigma = 0.5 WT = {_cxy('ESM-MSR σ=0.5', 'wt')} vs. Combined = {_cxy('ESM-MSR σ=0.5', 'combined')}; "
        f"ESM-MSR WT = {_cxy('ESM-MSR', 'wt')} vs. Combined = {_cxy('ESM-MSR', 'combined')}; "
        f"ESMC-6B-MSR sigma = 0.5 WT = {_cxy('ESMC-6B-MSR σ=0.5', 'wt')} vs. Combined = {_cxy('ESMC-6B-MSR σ=0.5', 'combined')}; "
        f"ESMC-6B-MSR WT = {_cxy('ESMC-6B-MSR', 'wt')} vs. Combined = {_cxy('ESMC-6B-MSR', 'combined')}).",
        '',
        f'2-way Ensemble Pareto Frontier — All Clean Models ({len(pf_p_all)} vertices):',
    ]
    for _, r in pf_p_all.iterrows():
        msa_tag = 'MSA' if r['uses_msa'] else 'no-MSA'
        ann.append(
            f"  - {r['model_a']} + {r['model_b']} [{msa_tag}; {r['pair_modality']}]: "
            f"Biophys2={r['Biophys2_macro']:.4f}, Func3={r['Func3_macro']:.4f}, PG_avg={r['PG_avg']:.4f}"
        )
    ann += ['', f'2-way Ensemble Pareto Frontier — Alignment-Free no-MSA ({len(pf_p_nm)} vertices):']
    for _, r in pf_p_nm.iterrows():
        ann.append(
            f"  - {r['model_a']} + {r['model_b']} [{r['pair_modality']}]: "
            f"Biophys2={r['Biophys2_macro']:.4f}, Func3={r['Func3_macro']:.4f}, PG_avg={r['PG_avg']:.4f}"
        )
    ann += ['', 'Top 10 Overall 2-way ensembles by 5-category macro Spearman\'s rho (clean):']
    for _, r in p_clean.head(10).iterrows():
        ann.append(
            f"  - {r['model_a']} + {r['model_b']} [{r['pair_modality']}]: PG_avg={r['PG_avg']:.4f} "
            f"(Stab={r['Stability']:.3f}, Expr={r['Expression']:.3f}, Act={r['Activity']:.3f}, Bind={r['Binding']:.3f}, Org={r['OrganismalFitness']:.3f}; "
            f"delta vs best single={r['delta_vs_best_single_all']:+.4f}, pz_bonf={r['pz_bonf_all']:.2e})"
        )
    ann += ['', 'Top 10 Alignment-Free (no-MSA) 2-way ensembles (clean):']
    for _, r in p_nomsa.head(10).iterrows():
        ann.append(
            f"  - {r['model_a']} + {r['model_b']} [{r['pair_modality']}]: PG_avg={r['PG_avg']:.4f} "
            f"(Stab={r['Stability']:.3f}, Expr={r['Expression']:.3f}, Act={r['Activity']:.3f}, Bind={r['Binding']:.3f}, Org={r['OrganismalFitness']:.3f}; "
            f"delta vs best no-MSA single={r['delta_vs_best_single_nomsa']:+.4f}, pz_bonf={r['pz_bonf_nomsa']:.2e})"
        )
    ann += ['', 'Top 5 Sequence-Only 2-way ensembles:']
    for _, r in p_seq.head(5).iterrows():
        ann.append(f"  - {r['model_a']} + {r['model_b']}: PG_avg={r['PG_avg']:.4f} (delta vs const={r['delta_vs_best_const']:+.4f})")
    ann += ['', 'Top 10 ESM-MSR 2-way ensembles (clean):']
    for _, r in p_msr.head(10).iterrows():
        ann.append(
            f"  - {r['model_a']} + {r['model_b']} [{r['pair_modality']}]: PG_avg={r['PG_avg']:.4f} "
            f"(Biophys2={r['Biophys2_macro']:.3f}, Func3={r['Func3_macro']:.3f}; delta vs best single={r['delta_vs_best_single_all']:+.4f})"
        )
    ann += ['', 'Top 10 ESMC-6B-MSR 2-way ensembles (clean):']
    for _, r in p_esmc.head(10).iterrows():
        ann.append(
            f"  - {r['model_a']} + {r['model_b']} [{r['pair_modality']}]: PG_avg={r['PG_avg']:.4f} "
            f"(Biophys2={r['Biophys2_macro']:.3f}, Func3={r['Func3_macro']:.3f}; delta vs best single={r['delta_vs_best_single_all']:+.4f})"
        )
    ann.append('')
    atomic_write_text(ann_dir / '_pgym_all_published_2way_ensembles.txt', '\n'.join(ann))

    print(f'\nTotal elapsed: {time.perf_counter() - t_start:.1f}s (B={B})')
    print('\n=== TOP 10 OVERALL 2-WAY ENSEMBLES (176 unseen PGym assays) ===')
    cols_show = ['model_a', 'model_b', 'pair_modality', 'PG_avg', 'Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness', 'delta_vs_best_single_all']
    print(p_clean[cols_show].head(10).to_string(index=False))
    print('\n=== TOP 10 ALIGNMENT-FREE (NO-MSA) 2-WAY ENSEMBLES ===')
    print(p_nomsa[cols_show].head(10).to_string(index=False))
    print('\n=== TOP 5 SEQUENCE-ONLY 2-WAY ENSEMBLES ===')
    print(p_seq[cols_show].head(5).to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

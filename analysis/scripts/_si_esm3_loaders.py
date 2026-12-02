#!/usr/bin/env python3
"""Shared loaders for SI supplementary tables:
  - ESM-MSR (σ=0): literal ESM-MSR at sigma=0 (pLDDT=0, learned calibration heads active, unmasked)
  - ESM3-small-open: true zero-shot (pLDDT=1, no calibration, independent masking)
  - ESM3-small, ESM3-medium, ESM3-large: Biohub/Forge API zero-shot (independent masking)

Provides aligned 2D (1, N) arrays on any benchmark Frame, MGnify/Rocklin arrays,
ProteinGym per-assay (rho, pearson_r, n_scored) tables, and ProteinGym Activity screening arrays.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from msr_analysis.data import Frame, _align_id, sum_singles
from msr_analysis.paths import MSR_ROOT, PARENT_DATASET, runner_folder
from msr_analysis.proteingym import assay_has_multi

ROOT = MSR_ROOT
CAT = ROOT / 'esm3_zeroshot_catalog'

# Canonical SI display names for the 5 ESM3 / sigma=0 models
MSR_S0_NAME = 'ESM-MSR σ=0'
ESM3_SO_NAME = 'ESM3-small-open'
ESM3_S_NAME = 'ESM3-small'
ESM3_M_NAME = 'ESM3-medium'
ESM3_L_NAME = 'ESM3-large'

API_MODEL_DIRS = {
    ESM3_S_NAME: CAT / 'esm3-small-2024-08',
    ESM3_M_NAME: CAT / 'esm3-medium-2024-08',
    ESM3_L_NAME: CAT / 'esm3-large-2024-03',
}
TRUE_ZS_INDEP_DIR = CAT / 'esm3-small-open-true-zs' / 'independent'

# Literal ESM-MSR (sigma=0, pLDDT=0, calibrated, unmasked) paths
CAL_P0_BENCH = ROOT / 'msr_predictions' / 'released_capped_w2a4_m16a16' / 'sigma0_no_plddt'
CAL_P0_MGNIFY = ROOT / 'final_mgnify' / 'baselines' / 'esm3_zeroshot_no_plddt' / 'mgnify' / 'predictions.csv.gz'
CAL_P0_PGYM_WT = ROOT / 'final_pgym_wt_sigma0_no_plddt' / 'FINAL_p0' / 's1'
CAL_P0_PGYM_COMB = ROOT / 'pgym_results' / 'unmasked-esm-msr-small' / 'sigma0.0_no_plddt'

ALL_ESM3_SI_MODELS = (MSR_S0_NAME, ESM3_SO_NAME, ESM3_S_NAME, ESM3_M_NAME, ESM3_L_NAME)
ZERO_SHOT_ESM3_MODELS = (ESM3_SO_NAME, ESM3_S_NAME, ESM3_M_NAME, ESM3_L_NAME)


def _align_df_to_spine(sp: pd.DataFrame, d: pd.DataFrame, col: str, ds: str) -> np.ndarray:
    """Align column `col` of DataFrame `d` to `sp` by id, falling back to PDB4|mut_type."""
    ids = sp['id'].astype(str).to_numpy(dtype=object)
    if 'id' in d.columns:
        direct = _align_id(ids, d['id'].astype(str).to_numpy(dtype=object), d[col].to_numpy(dtype=float))
        if np.isfinite(direct).mean() > 0.95:
            return direct
    mcol = 'mut_type' if 'mut_type' in d.columns else ('mutations' if 'mutations' in d.columns else ('mutant' if 'mutant' in d.columns else None))
    if mcol is not None and ('id' in d.columns or 'code' in d.columns):
        ccol = 'code' if 'code' in d.columns else 'id'
        fk = d[ccol].astype(str).str[:4].str.upper() + '|' + d[mcol].astype(str)
        sk = sp['id'].astype(str).str[:4].str.upper() + '|' + sp['mut'].astype(str)
        ser = pd.Series(d[col].to_numpy(dtype=float), index=fk.to_numpy())
        ser = ser[~ser.index.duplicated(keep='first')]
        v = ser.reindex(sk.to_numpy()).to_numpy(dtype=float)
        if np.isfinite(v).mean() > (np.isfinite(direct).mean() if 'id' in d.columns else 0.0):
            return v
    if 'id' in d.columns:
        return direct
    return np.full(len(sp), np.nan, dtype=float)


def _resolve_bench_file(model_name: str, ds: str) -> Path | None:
    parent = PARENT_DATASET.get(ds, ds)
    rf = runner_folder(ds)
    if model_name == MSR_S0_NAME:
        for cand in (CAL_P0_BENCH / f'{ds}.csv', CAL_P0_BENCH / f'{parent}.csv'):
            if cand.exists():
                return cand
        return None
    base = TRUE_ZS_INDEP_DIR if model_name == ESM3_SO_NAME else API_MODEL_DIRS.get(model_name)
    if base is None:
        return None
    if ds in ('tsuboyama_capped_test', 'tsuboyama_capped_val', 'tsuboyama_mega_test', 'tsuboyama_mega_val'):
        p = base / 'megascale' / f'{rf}.csv'
    elif ds == 'domainome':
        p = base / 'domainome' / 'domainome.csv'
    elif ds.startswith(('DLG4_', 'GRB2_', 'MYO_')):
        p = base / 'dms' / f'{ds}.csv'
    else:
        p = base / 'external' / f'{parent}.csv'
    return p if p.exists() else None


def load_model_on_frame(fr: Frame, ds: str, model_name: str) -> dict[str, np.ndarray]:
    """Return {'wt': (1, N), 'comb': (1, N), 'wt+': (1, N), 'dep': (1, N)} aligned to fr.spine."""
    p = _resolve_bench_file(model_name, ds)
    if p is None or not p.exists():
        return {}
    hdr = set(pd.read_csv(p, nrows=0).columns)
    keep_cols = [c for c in ('id', 'code', 'mut_type', 'mutations', 'mutant',
                             'wt_lora_pred', 'mt_lora_pred', 'combined_pred', 'esm3_score', 'pred_additive') if c in hdr]
    d = pd.read_csv(p, usecols=keep_cols, low_memory=False)
    sp = fr.spine
    out: dict[str, np.ndarray] = {}

    if 'wt_lora_pred' in d.columns:
        wt = _align_df_to_spine(sp, d, 'wt_lora_pred', ds)
    elif 'esm3_score' in d.columns:
        wt = _align_df_to_spine(sp, d, 'esm3_score', ds)
    else:
        return {}

    if 'combined_pred' in d.columns:
        comb = _align_df_to_spine(sp, d, 'combined_pred', ds)
    elif 'esm3_score' in d.columns:
        comb = _align_df_to_spine(sp, d, 'esm3_score', ds)
    elif 'mt_lora_pred' in d.columns:
        mt = _align_df_to_spine(sp, d, 'mt_lora_pred', ds)
        comb = 0.5 * (wt + mt)
    else:
        comb = wt.copy()

    # Fill any NaN in comb with wt for single-mutant rows
    n1 = (sp['n_mut'].to_numpy(int) == 1)
    comb_eff = np.where(np.isfinite(comb), comb, wt)
    dep = np.where(n1, wt, comb_eff)

    out['wt'] = wt[None, :]
    out['comb'] = comb_eff[None, :]
    out['dep'] = dep[None, :]

    if (sp['n_mut'] > 1).any():
        wt_add = sum_singles(sp, wt)
        if 'pred_additive' in d.columns:
            pa = _align_df_to_spine(sp, d, 'pred_additive', ds)
            wt_add = np.where(np.isfinite(wt_add), wt_add, pa)
        out['wt+'] = wt_add[None, :]
    else:
        out['wt+'] = wt[None, :]
    return out


def load_mgnify_rocklin_pred(model_name: str, src: str, uids: pd.Index) -> np.ndarray | None:
    """Load predictions aligned to `uids` for src in ('mgnify', 'rocklin_denovo')."""
    if model_name == MSR_S0_NAME:
        p = CAL_P0_MGNIFY
    elif model_name == ESM3_SO_NAME:
        p = TRUE_ZS_INDEP_DIR / 'mgnify' / 'predictions.csv.gz'
    elif model_name in API_MODEL_DIRS:
        fname = 'mgnify_predictions.csv.gz' if src == 'mgnify' else 'rocklin_denovo_predictions.csv.gz'
        p = API_MODEL_DIRS[model_name] / 'mgnify' / fname
    else:
        return None
    if not p.exists():
        return None
    hdr = set(pd.read_csv(p, nrows=0).columns)
    col = 'combined_pred' if 'combined_pred' in hdr else ('wt_lora_pred' if 'wt_lora_pred' in hdr else 'esm3_score')
    id_col = 'uid' if 'uid' in hdr else 'id'
    d = pd.read_csv(p, usecols=[id_col, col], low_memory=False)
    d[id_col] = d[id_col].astype(str)
    d = d.drop_duplicates(id_col, keep='first')
    ser = pd.Series(d[col].to_numpy(dtype=float), index=d[id_col].to_numpy(dtype=object))
    return ser.reindex(uids.astype(str)).to_numpy(dtype=float)


def _pgym_dirs(model_name: str) -> tuple[Path | None, Path | None]:
    if model_name == MSR_S0_NAME:
        return CAL_P0_PGYM_WT, CAL_P0_PGYM_COMB
    if model_name == ESM3_SO_NAME:
        return TRUE_ZS_INDEP_DIR / 'proteingym_wt', TRUE_ZS_INDEP_DIR / 'proteingym_full_multi'
    if model_name in API_MODEL_DIRS:
        b = API_MODEL_DIRS[model_name]
        return b / 'proteingym_wt', b / 'proteingym_full_multi'
    return None, None


def load_pgym_per_assay(model_name: str, assays: list[str]) -> tuple[pd.Series, pd.Series, dict[str, int]]:
    """Return (rho_series, pearson_r_series, coverage_info) across `assays` using deployed readout.

    Deployed readout uses `combined_pred` from multi_dir on multi-mutant assays when available,
    falling back to `wt_lora_pred`/`esm3_score` from wt_dir otherwise.
    """
    wt_dir, multi_dir = _pgym_dirs(model_name)
    rhos: dict[str, float] = {}
    prs: dict[str, float] = {}
    n_wt_scored = 0
    n_multi_total = 0
    n_multi_direct = 0
    missing_assays: list[str] = []

    for dms in assays:
        is_multi = bool(assay_has_multi(dms)[0])
        if is_multi:
            n_multi_total += 1
        p_use = None
        col_use = None
        used_direct = False
        if is_multi and multi_dir is not None:
            pm = multi_dir / f'{dms}.csv'
            if pm.exists():
                hdr = set(pd.read_csv(pm, nrows=0).columns)
                for c in ('combined_pred', 'esm3_score', 'wt_lora_pred'):
                    if c in hdr:
                        df_m = pd.read_csv(pm, usecols=[c, 'DMS_score'])
                        ok = np.isfinite(df_m[c]) & np.isfinite(df_m['DMS_score'])
                        if ok.sum() >= 3:
                            p_use, col_use, used_direct = pm, c, True
                            break
        if p_use is None and wt_dir is not None:
            pw = wt_dir / f'{dms}.csv'
            if pw.exists():
                hdr = set(pd.read_csv(pw, nrows=0).columns)
                for c in ('wt_lora_pred', 'esm3_score', 'combined_pred'):
                    if c in hdr:
                        df_w = pd.read_csv(pw, usecols=[c, 'DMS_score'])
                        ok = np.isfinite(df_w[c]) & np.isfinite(df_w['DMS_score'])
                        if ok.sum() >= 3:
                            p_use, col_use = pw, c
                            break
        if p_use is None:
            rhos[dms] = np.nan
            prs[dms] = np.nan
            missing_assays.append(dms)
            continue
        df = pd.read_csv(p_use, usecols=[col_use, 'DMS_score'])
        x = df[col_use].to_numpy(dtype=float)
        y = df['DMS_score'].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
            rhos[dms] = np.nan
            prs[dms] = np.nan
            missing_assays.append(dms)
            continue
        rhos[dms] = float(spearmanr(x[ok], y[ok]).statistic)
        prs[dms] = float(pearsonr(x[ok], y[ok]).statistic)
        n_wt_scored += 1
        if used_direct:
            n_multi_direct += 1

    info = {
        'n_scored': n_wt_scored,
        'n_total': len(assays),
        'n_multi_direct': n_multi_direct,
        'n_multi_total': n_multi_total,
        'missing': missing_assays,
    }
    return pd.Series(rhos, index=assays, dtype=float), pd.Series(prs, index=assays, dtype=float), info


def load_pgym_activity_variants(model_name: str, pg_sp: pd.DataFrame, assays: list[str]) -> np.ndarray:
    """Return (1, N) prediction array aligned to `pg_sp` (columns `group`, `mut`) for PGym Activity screening."""
    wt_dir, _ = _pgym_dirs(model_name)
    arr = np.full((1, len(pg_sp)), np.nan, dtype=float)
    if wt_dir is None or not wt_dir.is_dir():
        return arr
    grp_arr = pg_sp['group'].astype(str).to_numpy()
    mut_arr = pg_sp['mut'].astype(str).to_numpy()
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
        arr[0, idx_a] = np.array([lut.get(m, np.nan) for m in mut_arr[idx_a]], dtype=float)
    return arr

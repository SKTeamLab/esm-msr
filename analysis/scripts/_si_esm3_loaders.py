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
from msr_analysis.paths import MSR_ROOT, PARENT_DATASET, resolve_bench_family_dir, resolve_family_dir, runner_folder
from msr_analysis.proteingym import assay_has_multi

ROOT = MSR_ROOT
CAT = ROOT / 'esm3_zeroshot_catalog'

# Canonical SI display names for ESM-MSR, ESM3 / sigma=0, and ESMC-600M & ESMC-6B family models
MSR_NAME = 'ESM-MSR'
MSR_S05_NAME = 'ESM-MSR σ=0.5'
MSR_DUAL_ALWAYS_NAME = 'ESM-MSR Dual-View (incl. singles)'
MSR_WT_ONLY_NAME = 'ESM-MSR (WT-view only)'
MSR_S0_NAME = 'ESM-MSR σ=0'
MSR_INDEP_NAME = 'ESM-MSR (indep. mask.)'
ESM3_SO_NAME = 'ESM3-small-open'
ESM3_S_NAME = 'ESM3-small'
ESM3_M_NAME = 'ESM3-medium'
ESM3_L_NAME = 'ESM3-large'
ESMC_ZS_NAME = 'ESMC-600M'
ESMC_MSR_NAME = 'ESMC-600M-MSR'
ESMC_MSR_S05_NAME = 'ESMC-600M-MSR σ=0.5'
ESMC6B_ZS_NAME = 'ESMC-6B'
ESMC6B_MSR_NAME = 'ESMC-6B-MSR'
ESMC6B_MSR_S05_NAME = 'ESMC-6B-MSR σ=0.5'

API_MODEL_DIRS = {
    ESM3_S_NAME: CAT / 'esm3-small-2024-08',
    ESM3_M_NAME: CAT / 'esm3-medium-2024-08',
    ESM3_L_NAME: CAT / 'esm3-large-2024-03',
}
TRUE_ZS_INDEP_DIR = CAT / 'esm3-small-open-true-zs' / 'independent'
ESMC_ZS_INDEP_DIR = CAT / 'esmc-600m-true-zs' / 'independent'
ESMC6B_ZS_INDEP_DIR = CAT / 'esmc-6b-true-zs' / 'independent'

# Literal ESM-MSR (sigma=0, pLDDT=0, calibrated, unmasked) paths
CAL_P0_BENCH = ROOT / 'msr_predictions' / 'released_capped_w2a4_m16a16' / 'sigma0_no_plddt'
CAL_P0_MGNIFY = ROOT / 'final_mgnify' / 'baselines' / 'esm3_zeroshot_no_plddt' / 'mgnify' / 'predictions.csv.gz'
CAL_P0_PGYM_WT = resolve_family_dir(ROOT / 'final_pgym_wt_sigma0_no_plddt', 'FINAL_p0') / 's1'
CAL_P0_PGYM_COMB = ROOT / 'pgym_results' / 'unmasked-esm-msr-small' / 'sigma0.0_no_plddt'

ALL_ESM3_SI_MODELS = (MSR_INDEP_NAME, MSR_S0_NAME, ESM3_SO_NAME, ESM3_S_NAME, ESM3_M_NAME, ESM3_L_NAME)
ZERO_SHOT_ESM3_MODELS = (ESM3_SO_NAME, ESM3_S_NAME, ESM3_M_NAME, ESM3_L_NAME)
ESMC_MSR_MODELS = (MSR_INDEP_NAME, ESMC_MSR_NAME, ESMC_MSR_S05_NAME, ESMC6B_MSR_NAME, ESMC6B_MSR_S05_NAME)
ALL_ESMC_SI_MODELS = (ESMC_ZS_NAME, ESMC_MSR_NAME, ESMC_MSR_S05_NAME, ESMC6B_ZS_NAME, ESMC6B_MSR_NAME, ESMC6B_MSR_S05_NAME)
ALL_ESM_FAMILY_SI_MODELS = ALL_ESM3_SI_MODELS + ALL_ESMC_SI_MODELS
ZERO_SHOT_ESM_FAMILY_MODELS = ZERO_SHOT_ESM3_MODELS + (ESMC_ZS_NAME, ESMC6B_ZS_NAME)
TOBIT_LINKED_SI_MODELS = frozenset({MSR_INDEP_NAME, MSR_S0_NAME, ESMC_MSR_NAME, ESMC_MSR_S05_NAME, ESMC6B_MSR_NAME, ESMC6B_MSR_S05_NAME})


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
    if model_name == ESM3_SO_NAME:
        base = TRUE_ZS_INDEP_DIR
    elif model_name == ESMC_ZS_NAME:
        base = ESMC_ZS_INDEP_DIR
    elif model_name == ESMC6B_ZS_NAME:
        base = ESMC6B_ZS_INDEP_DIR
    else:
        base = API_MODEL_DIRS.get(model_name)
    if base is None:
        return None
    if ds in ('tsuboyama_capped_test', 'tsuboyama_capped_val', 'tsuboyama_mega_test', 'tsuboyama_mega_val'):
        p = base / 'megascale' / f'{rf}.csv'
    elif ds == 'domainome':
        p = base / 'domainome' / 'domainome.csv'
    elif ds.startswith(('DLG4_', 'GRB2_', 'MYO_')):
        p = base / 'dms' / f'{ds}.csv'
    else:
        p = base / 'external' / f'{ds}.csv'
        if not p.exists():
            p = base / 'external' / f'{parent}.csv'
    return p if p.exists() else None


def _esmc_msr_fam_and_sigma(model_name: str) -> tuple[str, str]:
    if model_name == MSR_INDEP_NAME:
        return 'FINAL_p1', '1.0'
    if model_name == ESMC6B_MSR_S05_NAME:
        return 'FINAL_p0_esmc6b', '0.5'
    if model_name == ESMC6B_MSR_NAME:
        return 'FINAL_p0_esmc6b', '1.0'
    if model_name == ESMC_MSR_S05_NAME:
        return 'FINAL_p0_esmc600m', '0.5'
    return 'FINAL_p0_esmc600m', '1.0'


def _resolve_esmc_msr_bench_files(model_name: str, ds: str, *, canonical: bool = False) -> list[Path]:
    """Return list of per-seed prediction CSVs (seeds 1..3) for 3-seed HR or Canonical SI models."""
    if not canonical and ds in ('tsuboyama_mega_test', 'tsuboyama_mega_val'):
        return []
    if canonical:
        canon_map = {
            ESMC_MSR_NAME: ('FINAL_p0_mega_esmc600m', '1.0'),
            ESMC_MSR_S05_NAME: ('FINAL_p0_mega_esmc600m', '0.5'),
            ESMC6B_MSR_NAME: ('FINAL_p0_mega_esmc6b', '1.0'),
            ESMC6B_MSR_S05_NAME: ('FINAL_p0_mega_esmc6b', '0.5'),
        }
        if model_name not in canon_map:
            return []
        fam, sg = canon_map[model_name]
        mask_tag = 'unmasked'
    else:
        fam, sg = _esmc_msr_fam_and_sigma(model_name)
        mask_tag = 'independent' if model_name == MSR_INDEP_NAME else 'unmasked'
    rf = runner_folder(ds)
    out: list[Path] = []
    for s in (1, 2, 3):
        sd = resolve_bench_family_dir(rf, fam, s)
        if not sd.is_dir():
            continue
        for fname in (
            f'best.ckpt_sigma{sg}_{mask_tag}_predictions.csv',
            f'best.ckpt_sigma{sg}_skip_reverse_{mask_tag}_predictions.csv',
        ):
            p = sd / fname
            if p.exists():
                out.append(p)
                break
    return out


def load_canonical_esmc_on_frame(fr: Frame, ds: str, model_name: str) -> dict[str, np.ndarray]:
    """Return {'wt': (S, N), 'comb': (S, N), 'wt+': (S, N), 'dep': (S, N)} for Canonical ESMC-MSR (600M: 3s; 6B: 2s)."""
    paths = _resolve_esmc_msr_bench_files(model_name, ds, canonical=True)
    if not paths:
        return {}
    per_s = [_extract_frame_preds_from_csv(fr.spine, p, ds) for p in paths]
    per_s = [x for x in per_s if x]
    if not per_s:
        return {}
    return {k: np.vstack([x[k] for x in per_s]) for k in ('wt', 'comb', 'dep', 'wt+')}


def _extract_frame_preds_from_csv(sp: pd.DataFrame, p: Path, ds: str) -> dict[str, np.ndarray]:
    hdr = set(pd.read_csv(p, nrows=0).columns)
    keep_cols = [c for c in ('id', 'code', 'mut_type', 'mutations', 'mutant',
                             'wt_lora_pred', 'mt_lora_pred', 'combined_pred', 'esm3_score', 'pred_additive') if c in hdr]
    d = pd.read_csv(p, usecols=keep_cols, low_memory=False)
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

    n1 = (sp['n_mut'].to_numpy(int) == 1)
    comb_eff = np.where(np.isfinite(comb), comb, wt)
    dep = np.where(n1, wt, comb_eff)

    if (sp['n_mut'] > 1).any():
        wt_add = sum_singles(sp, wt)
        if 'pred_additive' in d.columns:
            pa = _align_df_to_spine(sp, d, 'pred_additive', ds)
            wt_add = np.where(np.isfinite(wt_add), wt_add, pa)
    else:
        wt_add = wt.copy()
    return {'wt': wt, 'comb': comb_eff, 'dep': dep, 'wt+': wt_add}


def load_model_on_frame(fr: Frame, ds: str, model_name: str) -> dict[str, np.ndarray]:
    """Return {'wt': (S, N), 'comb': (S, N), 'wt+': (S, N), 'dep': (S, N)} aligned to fr.spine."""
    if model_name in ESMC_MSR_MODELS:
        paths = _resolve_esmc_msr_bench_files(model_name, ds)
        if not paths:
            return {}
        per_s = [_extract_frame_preds_from_csv(fr.spine, p, ds) for p in paths]
        per_s = [x for x in per_s if x]
        if not per_s:
            return {}
        return {k: np.vstack([x[k] for x in per_s]) for k in ('wt', 'comb', 'dep', 'wt+')}

    p = _resolve_bench_file(model_name, ds)
    if p is None or not p.exists():
        return {}
    single = _extract_frame_preds_from_csv(fr.spine, p, ds)
    if not single:
        return {}
    return {k: v[None, :] for k, v in single.items()}


def _read_mgnify_csv(
    p: Path,
    uids: pd.Index,
    *,
    mode: str = 'deployed',
    is_single: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Read a MGnify/Rocklin prediction CSV aligned to `uids` under `mode` ('deployed', 'comb', or 'wt').

    Under `mode='deployed'`, uses `wt_lora_pred` on single mutants (`is_single=True`) and
    `combined_pred` on multi-mutants (`is_single=False`). If `combined_pred` is absent or all-NaN
    on disk (e.g. ESMC-6B-MSR σ=0.5 on MGnify), falls back explicitly to `wt_lora_pred` and returns
    `wt_fallback=True`.
    """
    hdr = set(pd.read_csv(p, nrows=0).columns)
    id_col = 'uid' if 'uid' in hdr else 'id'
    want_cols = [id_col]
    for c in ('wt_lora_pred', 'combined_pred', 'esm3_score'):
        if c in hdr:
            want_cols.append(c)
    need_mut = (mode == 'deployed' and is_single is None)
    if need_mut:
        if 'n_mut' in hdr:
            want_cols.append('n_mut')
        elif 'mut_type' in hdr:
            want_cols.append('mut_type')

    d = pd.read_csv(p, usecols=want_cols, low_memory=False)
    d[id_col] = d[id_col].astype(str)
    d = d.drop_duplicates(id_col, keep='first').set_index(id_col)
    uid_idx = pd.Index(uids.astype(str))
    d_al = d.reindex(uid_idx)

    wt = d_al['wt_lora_pred'].to_numpy(dtype=float) if 'wt_lora_pred' in d_al.columns else None
    cb = d_al['combined_pred'].to_numpy(dtype=float) if 'combined_pred' in d_al.columns else None
    es = d_al['esm3_score'].to_numpy(dtype=float) if 'esm3_score' in d_al.columns else None

    has_wt = wt is not None and bool(np.isfinite(wt).any())
    has_cb = cb is not None and bool(np.isfinite(cb).any())
    has_es = es is not None and bool(np.isfinite(es).any())

    if mode == 'wt':
        if has_wt:
            return wt, False
        if has_es:
            return es, False
        return (cb if has_cb else np.full(len(uid_idx), np.nan, dtype=float)), False

    if mode == 'comb':
        if has_cb:
            arr = np.where(np.isfinite(cb), cb, wt) if has_wt else cb
            return arr, False
        if has_es:
            return es, False
        if has_wt:
            return wt, True
        return np.full(len(uid_idx), np.nan, dtype=float), True

    # mode == 'deployed': WT-view on singles, Dual-view on multis
    if has_wt and has_cb:
        if is_single is not None:
            s_mask = np.asarray(is_single, dtype=bool)
        elif 'n_mut' in d_al.columns:
            s_mask = (pd.to_numeric(d_al['n_mut'], errors='coerce').fillna(1).to_numpy(dtype=float) == 1)
        elif 'mut_type' in d_al.columns:
            s_mask = ~d_al['mut_type'].astype(str).str.contains(':', regex=False).to_numpy()
        else:
            s_mask = np.zeros(len(uid_idx), dtype=bool)
        cb_eff = np.where(np.isfinite(cb), cb, wt)
        return np.where(s_mask, wt, cb_eff), False
    if has_cb:
        return cb, False
    if has_es:
        return es, False
    if has_wt:
        has_multi_rows = (is_single is None) or bool((~np.asarray(is_single, dtype=bool)).any())
        return wt, has_multi_rows
    return np.full(len(uid_idx), np.nan, dtype=float), True


def load_mgnify_rocklin_pred(
    model_name: str,
    src: str,
    uids: pd.Index,
    *,
    mode: str = 'deployed',
    is_single: np.ndarray | None = None,
) -> np.ndarray | None:
    """Load 1D predictions aligned to `uids` for src in ('mgnify', 'rocklin_denovo') (single-run models)."""
    if model_name == MSR_S0_NAME:
        p = CAL_P0_MGNIFY
    elif model_name == ESM3_SO_NAME:
        p = TRUE_ZS_INDEP_DIR / 'mgnify' / 'predictions.csv.gz'
    elif model_name == ESMC_ZS_NAME:
        p = ESMC_ZS_INDEP_DIR / 'mgnify' / 'predictions.csv.gz'
    elif model_name == ESMC6B_ZS_NAME:
        sub = 'all' if src == 'mgnify' else 'rdenovo'
        p = ESMC6B_ZS_INDEP_DIR / 'mgnify' / sub / 'predictions.csv.gz'
    elif model_name in API_MODEL_DIRS:
        fname = 'mgnify_predictions.csv.gz' if src == 'mgnify' else 'rocklin_denovo_predictions.csv.gz'
        p = API_MODEL_DIRS[model_name] / 'mgnify' / fname
    else:
        return None
    if not p.exists():
        return None
    arr, _ = _read_mgnify_csv(p, uids, mode=mode, is_single=is_single)
    return arr


def _mgnify_3seed_spec(model_name: str, default_mode: str) -> tuple[str, str, str] | None:
    """Return `(family_dir, sigma_str, effective_mode)` for 3-seed MGnify/Rocklin MSR models."""
    if model_name == MSR_NAME:
        return 'FINAL_p0', '1.0', default_mode
    if model_name == MSR_S05_NAME:
        return 'FINAL_p0', '0.5', default_mode
    if model_name == MSR_DUAL_ALWAYS_NAME:
        return 'FINAL_p0', '1.0', 'comb'
    if model_name == MSR_WT_ONLY_NAME:
        return 'FINAL_p0', '1.0', 'wt'
    if model_name in ESMC_MSR_MODELS:
        fam, sg = _esmc_msr_fam_and_sigma(model_name)
        return fam, sg, default_mode
    return None


def load_mgnify_rocklin_pred_2d(
    model_name: str,
    src: str,
    uids: pd.Index,
    *,
    mode: str = 'deployed',
    is_single: np.ndarray | None = None,
    return_meta: bool = False,
):
    """Load (S, N) predictions aligned to `uids` (S=3 for ESM-MSR / ESMC-MSR models, S=1 for single-run models).

    By default uses `mode='deployed'` (WT-view on singles, Dual-view on multis). Pass
    `return_meta=True` to receive `(arr_2d, {'wt_fallback': bool, 'n_seeds': int, 'mode': str})`.
    """
    spec = _mgnify_3seed_spec(model_name, mode)
    if spec is not None:
        fam, sg, eff_mode = spec
        run = 'all' if src == 'mgnify' else 'rdenovo'
        base = resolve_family_dir(ROOT / ('final_mgnify_sigma0.5' if sg == '0.5' else 'final_mgnify'), fam)
        arrs = []
        any_fb = False
        for s in (1, 2, 3):
            p = base / f's{s}' / run / 'predictions.csv.gz'
            if not p.exists():
                return (None, {'wt_fallback': False, 'n_seeds': 0, 'mode': eff_mode}) if return_meta else None
            arr_s, fb_s = _read_mgnify_csv(p, uids, mode=eff_mode, is_single=is_single)
            arrs.append(arr_s)
            any_fb = any_fb or fb_s
        out = np.vstack(arrs)
        meta = {'wt_fallback': bool(any_fb), 'n_seeds': int(out.shape[0]), 'mode': eff_mode}
        return (out, meta) if return_meta else out
    arr = load_mgnify_rocklin_pred(model_name, src, uids, mode=mode, is_single=is_single)
    if arr is None:
        return (None, {'wt_fallback': False, 'n_seeds': 0, 'mode': mode}) if return_meta else None
    out = arr[None, :]
    meta = {'wt_fallback': False, 'n_seeds': 1, 'mode': mode}
    return (out, meta) if return_meta else out


def load_unistab_mgnify_rocklin(src: str, uids: pd.Index) -> np.ndarray | None:
    """Load 1D UniStab predictions aligned to `uids` from sharded mg_mgnify_*.csv / mg_rocklin_*.csv."""
    u_dir = ROOT / 'baselines' / 'public' / 'unistab'
    pat = 'mg_mgnify_*.csv' if src == 'mgnify' else 'mg_rocklin_*.csv'
    shards = sorted(p for p in u_dir.glob(pat) if not p.name.endswith('.mutcache.csv') and not p.name.endswith('.partial.csv'))
    if not shards:
        return None
    dfs = [pd.read_csv(p, usecols=['id', 'pred'], low_memory=False) for p in shards]
    cat_df = pd.concat(dfs, ignore_index=True)
    cat_df['id'] = cat_df['id'].astype(str)
    cat_df = cat_df.drop_duplicates('id', keep='first')
    ser = pd.Series(cat_df['pred'].to_numpy(dtype=float), index=cat_df['id'].to_numpy(dtype=object))
    return ser.reindex(uids.astype(str)).to_numpy(dtype=float)


def _pgym_dirs(model_name: str) -> tuple[Path | None, Path | None]:
    if model_name == MSR_S0_NAME:
        return CAL_P0_PGYM_WT, CAL_P0_PGYM_COMB
    if model_name == ESM3_SO_NAME:
        return TRUE_ZS_INDEP_DIR / 'proteingym_wt', TRUE_ZS_INDEP_DIR / 'proteingym_full_multi'
    if model_name == ESMC_ZS_NAME:
        m_dir = ESMC_ZS_INDEP_DIR / 'proteingym_multi'
        return ESMC_ZS_INDEP_DIR / 'proteingym_wt', (m_dir if m_dir.is_dir() else None)
    if model_name == ESMC6B_ZS_NAME:
        m_dir = ESMC6B_ZS_INDEP_DIR / 'proteingym_multi'
        return ESMC6B_ZS_INDEP_DIR / 'proteingym_wt', (m_dir if m_dir.is_dir() else None)
    if model_name in API_MODEL_DIRS:
        b = API_MODEL_DIRS[model_name]
        return b / 'proteingym_wt', b / 'proteingym_full_multi'
    return None, None


def _eval_pgym_dir_single_run(wt_dir: Path | None, multi_dir: Path | None, assays: list[str]) -> tuple[pd.Series, pd.Series, dict[str, int]]:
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


def load_pgym_per_assay_seeds(model_name: str, assays: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Return (rho_df, pearson_r_df, coverage_info) with columns ['s1'] or ['s1','s2','s3']."""
    if model_name in ESMC_MSR_MODELS:
        fam, sg = _esmc_msr_fam_and_sigma(model_name)
        base = resolve_family_dir(ROOT / ('final_pgym_wt_sigma0.5' if sg == '0.5' else 'final_pgym_wt'), fam)
        comb_base = resolve_family_dir(ROOT / ('final_pgym_comb_sigma0.5' if sg == '0.5' else 'final_pgym_comb'), fam)
        rho_cols, pr_cols, infos = {}, {}, []
        for s in (1, 2, 3):
            mdir = (comb_base / f's{s}') if (comb_base / f's{s}').is_dir() else None
            rs, ps, inf = _eval_pgym_dir_single_run(base / f's{s}', mdir, assays)
            rho_cols[f's{s}'] = rs
            pr_cols[f's{s}'] = ps
            infos.append(inf)
        merged_info = dict(infos[0])
        merged_info['n_multi_direct_seeds'] = [inf['n_multi_direct'] for inf in infos]
        return pd.DataFrame(rho_cols, index=assays), pd.DataFrame(pr_cols, index=assays), merged_info
    wt_dir, multi_dir = _pgym_dirs(model_name)
    rs, ps, inf = _eval_pgym_dir_single_run(wt_dir, multi_dir, assays)
    return pd.DataFrame({'s1': rs}, index=assays), pd.DataFrame({'s1': ps}, index=assays), inf


def load_pgym_per_assay(model_name: str, assays: list[str]) -> tuple[pd.Series, pd.Series, dict[str, int]]:
    """Return (rho_series, pearson_r_series, coverage_info) across `assays` using deployed readout."""
    rho_df, pr_df, info = load_pgym_per_assay_seeds(model_name, assays)
    return rho_df.mean(axis=1), pr_df.mean(axis=1), info


def load_pgym_activity_variants(model_name: str, pg_sp: pd.DataFrame, assays: list[str]) -> np.ndarray:
    """Return (S, N) prediction array aligned to `pg_sp` (columns `group`, `mut`) for PGym Activity screening."""
    grp_arr = pg_sp['group'].astype(str).to_numpy()
    mut_arr = pg_sp['mut'].astype(str).to_numpy()

    def _fill_one(wt_dir: Path | None) -> np.ndarray:
        row = np.full(len(pg_sp), np.nan, dtype=float)
        if wt_dir is None or not wt_dir.is_dir():
            return row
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
            row[idx_a] = np.array([lut.get(m, np.nan) for m in mut_arr[idx_a]], dtype=float)
        return row

    if model_name in ESMC_MSR_MODELS:
        fam, sg = _esmc_msr_fam_and_sigma(model_name)
        base = resolve_family_dir(ROOT / ('final_pgym_wt_sigma0.5' if sg == '0.5' else 'final_pgym_wt'), fam)
        return np.vstack([_fill_one(base / f's{s}') for s in (1, 2, 3)])
    wt_dir, _ = _pgym_dirs(model_name)
    return _fill_one(wt_dir)[None, :]


def seed_sd(vals) -> float:
    """Sample standard deviation (ddof=1) across seeds/replicates; NaN when fewer than 2 finite values."""
    arr = np.asarray(list(vals), dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1)) if len(arr) >= 2 else float('nan')


def per_group_pearson_vec(code: np.ndarray, n_groups: int, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast vectorized per-group Pearson r (NaN if any row in group is non-finite, cnt < 3, or zero variance)."""
    ok_row = np.isfinite(pred) & np.isfinite(y)
    bad_g = np.bincount(code, (~ok_row).astype(int), minlength=n_groups) > 0
    cnt = np.bincount(code, minlength=n_groups).astype(float)
    x = np.where(ok_row, pred, 0.0)
    yv = np.where(ok_row, y, 0.0)
    mx = np.bincount(code, weights=x, minlength=n_groups) / np.maximum(cnt, 1.0)
    my = np.bincount(code, weights=yv, minlength=n_groups) / np.maximum(cnt, 1.0)
    dx = x - mx[code]
    dy = yv - my[code]
    cov = np.bincount(code, weights=dx * dy, minlength=n_groups)
    vx = np.bincount(code, weights=dx * dx, minlength=n_groups)
    vy = np.bincount(code, weights=dy * dy, minlength=n_groups)
    den = np.sqrt(np.maximum(vx * vy, 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where((~bad_g) & (cnt >= 3.0) & (den > 1e-12), cov / np.maximum(den, 1e-12), np.nan)
    return r


def per_group_rmse_vec(code: np.ndarray, n_groups: int, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast vectorized per-group RMSE (NaN if any row in group is non-finite or cnt == 0)."""
    ok_row = np.isfinite(pred) & np.isfinite(y)
    bad_g = np.bincount(code, (~ok_row).astype(int), minlength=n_groups) > 0
    cnt = np.bincount(code, minlength=n_groups).astype(float)
    diff = np.where(ok_row, pred - y, 0.0)
    sse = np.bincount(code, weights=diff * diff, minlength=n_groups)
    return np.where((~bad_g) & (cnt >= 1.0), np.sqrt(sse / np.maximum(cnt, 1.0)), np.nan)

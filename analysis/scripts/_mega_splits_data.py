"""Shared canonical MegaScale (`mega_splits`) model prediction loaders for SI reproductions
of Main Figures 3 and 4.

Loads canonical `mega_splits`-trained transfer models (`FINAL_p0_mega` at σ = 1.0 and σ = 0.5,
`me_mega_st1`/`st2`, `thermompnn_mega`, `spurs_mega_ta`, 3 seeds each) while keeping split-invariant
zero-shot (`ProSST`, `ProteinMPNN`, `ESM3-small-open`) and externally supervised (`GeoDDG-3D`,
`Rosetta`, `ESM3ΔG`) baselines identical to the main text.

Explicitly replaces `msrp0@0.5:*` with canonical `FINAL_p0_mega` σ = 0.5 predictions so
Homology-Restricted σ = 0.5 predictions can never leak into canonical MegaScale split figures.
"""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

from msr_analysis import data as D
from msr_analysis import proteingym as PG
from msr_analysis.paths import (
    FINAL_MGNIFY,
    FINAL_PGYM_WT,
    MEGA_RAW,
    MSR_ROOT,
    P0,
    TASKS,
    resolve_bench_family_dir,
    resolve_family_dir,
    results_dir,
    runner_folder,
)

FINAL_PGYM_COMB = MSR_ROOT / 'final_pgym_comb'
FINAL_PGYM_WT_S05 = MSR_ROOT / 'final_pgym_wt_sigma0.5'
FINAL_PGYM_COMB_S05 = MSR_ROOT / 'final_pgym_comb_sigma0.5'
FINAL_MGNIFY_S05 = MSR_ROOT / 'final_mgnify_sigma0.5'

PARENT = D.PARENT
SEEDS = (1, 2, 3)

_EXT_NODE_FLAGS_CACHE: dict[str, set[str]] = {}
_BENCH_FLAGS_CACHE: dict[str, pd.DataFrame] = {}


def mega_ext_bad_nodes() -> set[str]:
    """Return set of `test_<PDB>_<CHAIN>` nodes violating 4-part homology vs mega_splits train+val."""
    if 'bad' not in _EXT_NODE_FLAGS_CACHE:
        p = results_dir('supplementary_figs', create=False) / 'source_data' / '_mega_splits_ext_node_flags.csv'
        df = pd.read_csv(p)
        _EXT_NODE_FLAGS_CACHE['bad'] = set(df.loc[df['homologous'].astype(bool), 'node'].astype(str))
        _EXT_NODE_FLAGS_CACHE['all'] = set(df['node'].astype(str))
    return _EXT_NODE_FLAGS_CACHE['bad']


def mega_ext_clean_mask(ds: str, sp: pd.DataFrame) -> np.ndarray:
    """Return boolean mask of rows in external thermostability dataset ``ds`` NOT homologous to mega_splits train+val."""
    bad = mega_ext_bad_nodes()
    all_nodes = _EXT_NODE_FLAGS_CACHE['all']
    ds_low = 'ptmul' if ds.lower() == 'ptmul' else ds
    t = pd.read_csv(TASKS / f'{ds_low}.csv.gz', usecols=lambda c: c in ('id', 'code', 'chain'), low_memory=False)
    code = t['code'].astype(str)
    chain = t['chain'].astype(str) if 'chain' in t.columns else pd.Series(['A'] * len(t))
    nk1 = 'test_' + code + '_' + chain
    nk2 = 'test_' + code.str[:4] + '_' + code.str[4:]
    nk = nk1 if nk1.isin(all_nodes).mean() >= nk2.isin(all_nodes).mean() else nk2
    id_to_bad = pd.Series(nk.isin(bad).to_numpy(dtype=bool), index=t['id'].astype(str))
    id_to_bad = id_to_bad[~id_to_bad.index.duplicated(keep='first')]
    is_bad = id_to_bad.reindex(sp['id'].astype(str)).fillna(False).to_numpy(dtype=bool)
    return ~is_bad


def mega_heldout_flags(dataset: str | None = None) -> pd.DataFrame:
    """Return `_mega_splits_ext_holdout_flags.csv` (optionally filtered to ``dataset``)."""
    if 'df' not in _BENCH_FLAGS_CACHE:
        p = results_dir('supplementary_figs', create=False) / 'source_data' / '_mega_splits_ext_holdout_flags.csv'
        _BENCH_FLAGS_CACHE['df'] = pd.read_csv(p, dtype={'item_id': str})
    df = _BENCH_FLAGS_CACHE['df']
    return df[df['dataset'] == dataset].copy() if dataset is not None else df.copy()


def mega_heldout_ids(dataset: str) -> set[str]:
    """Return set of clean (non-homologous to mega_splits train+val) item IDs for ``dataset``."""
    df = mega_heldout_flags(dataset)
    return set(df.loc[~df['homologous'].astype(bool), 'item_id'].astype(str))


def mega_excluded_ids(dataset: str) -> set[str]:
    """Return set of excluded (homologous to mega_splits train+val) item IDs for ``dataset``."""
    df = mega_heldout_flags(dataset)
    return set(df.loc[df['homologous'].astype(bool), 'item_id'].astype(str))


def _align_id(target_ids: np.ndarray, src_ids: np.ndarray, vals: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(vals, dtype=float), index=pd.Index(src_ids, dtype=object))
    s = s[~s.index.duplicated(keep='first')]
    return s.reindex(pd.Index(target_ids, dtype=object)).to_numpy(dtype=float)


def _mega_msr_file(ds: str, seed: int, sigma: float = 1.0) -> Path:
    base = resolve_bench_family_dir(runner_folder(ds), 'FINAL_p0_mega', seed)
    s_tag = '1.0' if abs(sigma - 1.0) < 1e-6 else f'{sigma:g}'
    p = base / f'best.ckpt_sigma{s_tag}_unmasked_predictions.csv'
    if not p.exists():
        p = base / f'best.ckpt_sigma{s_tag}_skip_reverse_unmasked_predictions.csv'
    return p


def add_mega_sigma05_to_frame(ds: str, fr: D.Frame) -> D.Frame:
    """Return a copy of Frame ``fr`` with canonical `FINAL_p0_mega` σ = 0.5 added under `msrp0@0.5:*`."""
    preds = {k: v for k, v in fr.preds.items() if not k.startswith('msrp0@0.5')}
    target_ds = PARENT.get(ds, ds)
    msr05_files = [_mega_msr_file(ds, sd, sigma=0.5) for sd in SEEDS]
    if not all(p.exists() for p in msr05_files) and target_ds != ds:
        msr05_files = [_mega_msr_file(target_ds, sd, sigma=0.5) for sd in SEEDS]
    if all(p.exists() for p in msr05_files):
        D.add_msr_family_preds(preds, fr.spine, 'msrp0@0.5', msr05_files, compute_epi=True)
    return D.Frame(name=fr.name, spine=fr.spine, preds=preds, notes=dict(fr.notes))


def _load_mega_me_on_frame(ds: str, sp: pd.DataFrame) -> dict[str, np.ndarray]:
    ids = sp['id'].to_numpy(dtype=object)
    idset = set(ids)
    # K2369 is a subset of K3822 (me_mega only has results_k3822.csv)
    target_ds = PARENT.get(ds, ds)
    fname = f'results_{target_ds.lower()}.csv'
    res: dict[str, np.ndarray] = {}

    if target_ds != ds:
        t = pd.read_csv(TASKS / f'{target_ds}.csv.gz', usecols=['id', 'mut_type'], low_memory=False)
        parent_ids = t['id'].astype(str).to_numpy(dtype=object)
        parent_set = set(parent_ids)
    else:
        parent_ids = ids
        parent_set = idset

    _syn_mask = np.array(
        [bool(re.fullmatch(r'([A-Z])\d+\1', str(m).strip())) for m in sp['mut'].to_numpy()],
        dtype=bool,
    ) if 'mut' in sp.columns else np.zeros(len(sp), dtype=bool)

    stages = (('st1', 'me1'),) if ds == 'domainome' else (('st1', 'me1'), ('st2', 'me2'))
    for stage, key in stages:
        paths = [MEGA_RAW / f'me_mega_{stage}_s{sd}' / fname for sd in SEEDS]
        if not all(p.exists() for p in paths):
            continue
        arrs = []
        for p in paths:
            d = pd.read_csv(p, usecols=['pdb_id', 'mut_info', 'ddg_pred'], low_memory=False)
            d_s = d.iloc[:min(500, len(d))]
            k1_s = d_s['pdb_id'].astype(str) + '_' + d_s['mut_info'].astype(str)
            k2_s = d_s['pdb_id'].astype(str).str[:-1] + '_' + d_s['mut_info'].astype(str)
            k3_s = d_s['pdb_id'].astype(str).str.rstrip('A') + '_' + d_s['mut_info'].astype(str)
            m1, m2, m3 = k1_s.isin(parent_set).mean(), k2_s.isin(parent_set).mean(), k3_s.isin(parent_set).mean()
            if m1 >= m2 and m1 >= m3:
                best_k = d['pdb_id'].astype(str) + '_' + d['mut_info'].astype(str)
            elif m2 >= m3:
                best_k = d['pdb_id'].astype(str).str[:-1] + '_' + d['mut_info'].astype(str)
            else:
                best_k = d['pdb_id'].astype(str).str.rstrip('A') + '_' + d['mut_info'].astype(str)
            v = -d['ddg_pred'].to_numpy(dtype=float)
            arr_p = _align_id(parent_ids, best_k.to_numpy(dtype=object), v)
            if target_ds != ds:
                arr = _align_id(ids, parent_ids, arr_p)
            else:
                arr = arr_p
            if _syn_mask.any():
                arr = np.where(_syn_mask & ~np.isfinite(arr), 0.0, arr)
            arrs.append(arr)
        res[key] = np.vstack(arrs)
    return res


def load_mega_ext_frame(ds: str, *, holdout_clean: bool = False) -> D.Frame:
    """Load an external thermostability or Domainome Frame with canonical `mega_splits` transfer models.

    Supports curated ``'ptmulc'`` and ``'m1261c'`` by applying the primary-literature changelog to
    the canonical-MegaScale ``ptmul`` / ``m1261`` frame before optional holdout filtering.
    When ``holdout_clean=True``, filters rows to items NOT homologous to `mega_splits` train+val
    under the canonical four-part sequence + structure rule.
    """
    ds_key = ds.lower()
    if ds_key in D.CURATED_MULTI_BASE:
        base_ds, _ = D.CURATED_MULTI_BASE[ds_key]
        fr_base = load_mega_ext_frame(base_ds, holdout_clean=False)
        fr_cur = D.apply_curated_multi_changelog(ds_key, fr_base)
        sp, preds = fr_cur.spine, fr_cur.preds
        if holdout_clean:
            keep = mega_ext_clean_mask(base_ds, sp)
            sp = sp.loc[keep].reset_index(drop=True)
            preds = {k: v[:, keep] for k, v in preds.items()}
        return D.Frame(name=f'{ds_key}:mega', spine=sp, preds=preds, notes=dict(fr_cur.notes))
    ds_load = 'ptmul' if ds_key == 'ptmul' else ds
    fr = D.load_frame(ds_load, refresh=False)
    sp = fr.spine
    ids = sp['id'].to_numpy(dtype=object)
    preds = {k: v for k, v in fr.preds.items() if not k.startswith('msrp0@0.5')}

    # 1. ESM-MSR (FINAL_p0_mega, σ = 1.0 and σ = 0.5)
    for k in list(preds):
        if k.startswith('msrp0:') or k == 'msrp0' or k.startswith('msrp0@0.5'):
            preds.pop(k, None)
    target_ds = PARENT.get(ds_load, ds_load)
    msr_files = [_mega_msr_file(ds_load, sd, sigma=1.0) for sd in SEEDS]
    if not all(p.exists() for p in msr_files) and target_ds != ds_load:
        msr_files = [_mega_msr_file(target_ds, sd, sigma=1.0) for sd in SEEDS]
    if all(p.exists() for p in msr_files):
        D.add_msr_family_preds(preds, sp, 'msrp0', msr_files, compute_epi=True)
    msr05_files = [_mega_msr_file(ds_load, sd, sigma=0.5) for sd in SEEDS]
    if not all(p.exists() for p in msr05_files) and target_ds != ds_load:
        msr05_files = [_mega_msr_file(target_ds, sd, sigma=0.5) for sd in SEEDS]
    if all(p.exists() for p in msr05_files):
        D.add_msr_family_preds(preds, sp, 'msrp0@0.5', msr05_files, compute_epi=True)

    # 2. Mutate Everything (me_mega_st1 / st2)
    for k in ('me1', 'me2', 'me1+', 'me2+', 'me2:epi'):
        preds.pop(k, None)
    me_res = _load_mega_me_on_frame(ds_load, sp)
    preds.update(me_res)

    # 3. ThermoMPNN (thermompnn_mega) & published ThermoMPNN(-D) ensemble (ens1..3)
    for k in ('tmpnn', 'tmpnnd', 'tmpnnd:epi', 'tmpnnpub', 'tmpnndpub', 'tmpnndpub:epi'):
        preds.pop(k, None)
    tm_fname = 'domainome.csv' if ds_load == 'domainome' else f'external_{ds_load.lower()}.csv'
    tm_paths = [MEGA_RAW / f'thermompnn_mega_s{sd}' / tm_fname for sd in SEEDS]
    if all(p.exists() for p in tm_paths):
        a, b = [], []
        for p in tm_paths:
            d = pd.read_csv(p, low_memory=False)
            k = (d['id'] if 'id' in d else (d['code'].astype(str) + '_' + d['mut_type'].astype(str))).astype(str).to_numpy(dtype=object)
            a.append(_align_id(ids, k, d['pred_single_additive'].to_numpy(dtype=float)))
            b.append(_align_id(ids, k, d['pred_combined'].to_numpy(dtype=float)))
        preds['tmpnn'] = np.vstack(a)
        preds['tmpnnd'] = np.vstack(b)
        preds['tmpnnd:epi'] = preds['tmpnnd'] - preds['tmpnn']

    tmpub_paths = [MEGA_RAW / f'thermompnn_mega_public_ens{sd}' / tm_fname for sd in SEEDS]
    if all(p.exists() for p in tmpub_paths):
        a, b = [], []
        for p in tmpub_paths:
            d = pd.read_csv(p, low_memory=False)
            k = (d['id'] if 'id' in d else (d['code'].astype(str) + '_' + d['mut_type'].astype(str))).astype(str).to_numpy(dtype=object)
            a.append(_align_id(ids, k, d['pred_single_additive'].to_numpy(dtype=float)))
            b.append(_align_id(ids, k, d['pred_combined'].to_numpy(dtype=float)))
        preds['tmpnnpub'] = np.vstack(a)
        preds['tmpnndpub'] = np.vstack(b)
        preds['tmpnndpub:epi'] = preds['tmpnndpub'] - preds['tmpnnpub']

    # 4. SPURS (spurs_mega_ta: trained adapter) & published SPURS(-multi)
    for k in ('spurs', 'spursm', 'spursm:epi', 'spurspub', 'spurspubm', 'spurspubm:epi'):
        preds.pop(k, None)
    sp_fname = 'domainome.csv' if ds_load == 'domainome' else f'external_{ds_load.lower()}.csv'
    sp_paths = [MEGA_RAW / f'spurs_mega_ta_s{sd}' / sp_fname for sd in SEEDS]
    if all(p.exists() for p in sp_paths):
        s_arr, m_arr = [], []
        for p in sp_paths:
            d = pd.read_csv(p, low_memory=False)
            k = (d['id'] if 'id' in d else d['uid']).astype(str).to_numpy(dtype=object)
            s_arr.append(_align_id(ids, k, d['SPURS_single_additive'].to_numpy(dtype=float)))
            m_arr.append(_align_id(ids, k, d['SPURS_multi'].to_numpy(dtype=float)))
        preds['spurs'] = np.vstack(s_arr)
        preds['spursm'] = np.vstack(m_arr)
        preds['spursm:epi'] = preds['spursm'] - preds['spurs']

    sppub_path = MEGA_RAW / 'spurs_mega_public' / sp_fname
    if sppub_path.exists():
        d = pd.read_csv(sppub_path, low_memory=False)
        k = (d['id'] if 'id' in d else d['uid']).astype(str).to_numpy(dtype=object)
        preds['spurspub'] = _align_id(ids, k, d['SPURS_single_additive'].to_numpy(dtype=float))[None, :]
        preds['spurspubm'] = _align_id(ids, k, d['SPURS_multi'].to_numpy(dtype=float))[None, :]
        preds['spurspubm:epi'] = preds['spurspubm'] - preds['spurspub']

    if holdout_clean:
        if ds_load == 'domainome':
            clean_doms = mega_heldout_ids('domainome')
            keep = sp['group'].astype(str).isin(clean_doms).to_numpy(dtype=bool)
        else:
            keep = mega_ext_clean_mask(ds_load, sp)
        sp = sp.loc[keep].reset_index(drop=True)
        preds = {k: v[:, keep] for k, v in preds.items()}

    return D.Frame(name=f'{ds_load}:mega', spine=sp, preds=preds, notes=dict(fr.notes))


def _pgym_msr_per_dms(dms_ids: list[str], has_multi_map: dict[str, bool], *, sigma: float = 1.0, force_wt: bool = False) -> pd.DataFrame:
    """Compute per-assay (n_assays x 3 seeds) Spearman's ρ for canonical `FINAL_p0_mega` at σ ∈ {1.0, 0.5}.

    When ``force_wt=False``, uses Dual-view ``combined_pred`` on multi-mutant assays (falling back to WT-view
    only if a multi-mutant file does not exist) and ``wt_lora_pred`` on singles-only assays.
    """
    wt_root = resolve_family_dir(FINAL_PGYM_WT if abs(sigma - 1.0) < 1e-6 else FINAL_PGYM_WT_S05, 'FINAL_p0_mega')
    cb_root = resolve_family_dir(FINAL_PGYM_COMB if abs(sigma - 1.0) < 1e-6 else FINAL_PGYM_COMB_S05, 'FINAL_p0_mega')
    mat = np.full((len(dms_ids), len(SEEDS)), np.nan, dtype=float)
    for i, dms in enumerate(dms_ids):
        use_comb = (not force_wt) and has_multi_map[dms]
        for j, sd in enumerate(SEEDS):
            p = (cb_root / f's{sd}' / f'{dms}.csv') if use_comb else (wt_root / f's{sd}' / f'{dms}.csv')
            col = 'combined_pred' if use_comb else 'wt_lora_pred'
            if not p.exists():
                continue
            d = pd.read_csv(p, usecols=['DMS_score', col])
            mat[i, j] = PG._safe_rho(d[col].to_numpy(float), d['DMS_score'].to_numpy(float))
    return pd.DataFrame(mat, index=dms_ids, columns=[f's{s}' for s in SEEDS])


def load_mega_pgym_per_dms(dms_ids: list[str]) -> dict[str, pd.DataFrame]:
    """Compute per-assay (n_assays x 3 seeds) Spearman's ρ tables for canonical mega_splits transfer models.

    Singles assays use singles-trained versions; multi-mutant assays use doubles-trained / Dual-view versions
    for all transfer models (including ESM-MSR at σ = 1.0 and σ = 0.5). Also returns WT-view variants
    `'ESM-MSR (WT)'` and `'ESM-MSR σ=0.5 (WT)'` for the Panel c LoRA-scale sweep.
    """
    out: dict[str, pd.DataFrame] = {}
    has_multi_map = {d: PG.assay_has_multi(d)[0] for d in dms_ids}

    # 1. ESM-MSR (FINAL_p0_mega, σ = 1.0 and σ = 0.5, Dual-view on multi + WT-view for Panel c)
    out['ESM-MSR'] = _pgym_msr_per_dms(dms_ids, has_multi_map, sigma=1.0, force_wt=False)
    out['ESM-MSR σ=0.5'] = _pgym_msr_per_dms(dms_ids, has_multi_map, sigma=0.5, force_wt=False)
    out['ESM-MSR (WT)'] = _pgym_msr_per_dms(dms_ids, has_multi_map, sigma=1.0, force_wt=True)
    out['ESM-MSR σ=0.5 (WT)'] = _pgym_msr_per_dms(dms_ids, has_multi_map, sigma=0.5, force_wt=True)

    # 2. Mutate Everything (me_mega_st1 on singles, me_mega_st2 on multi)
    #    IMPORTANT: `scores` in ME output is `-ddg_pred` (predicted score), NOT ground-truth DMS_score!
    #    Always join onto ground-truth DMS_score from the assay reference file.
    me_mat = np.full((len(dms_ids), len(SEEDS)), np.nan, dtype=float)
    for i, dms in enumerate(dms_ids):
        st = 'st2' if has_multi_map[dms] else 'st1'
        ref_p = resolve_family_dir(FINAL_PGYM_WT, 'FINAL_p0_mega') / 's1' / f'{dms}.csv'
        if not ref_p.exists():
            continue
        d_ref = pd.read_csv(ref_p, usecols=['mutant', 'mut_type_renumbered', 'DMS_score'])
        mut_s = d_ref['mutant'].astype(str)
        ren_s = d_ref['mut_type_renumbered'].astype(str)
        y_true = d_ref['DMS_score'].to_numpy(float)
        mut_set = set(mut_s)
        ren_set = set(ren_s)
        for j, sd in enumerate(SEEDS):
            p = MEGA_RAW / f'me_mega_{st}_s{sd}' / f'results_{dms}.csv'
            if not p.exists():
                continue
            d = pd.read_csv(p, usecols=['mut_info', 'ddg_pred'])
            mi = d['mut_info'].astype(str)
            mi_s = mi.iloc[:min(300, len(mi))]
            t_s = mut_s if mi_s.isin(mut_set).mean() >= mi_s.isin(ren_set).mean() else ren_s
            s_map = pd.Series(-d['ddg_pred'].to_numpy(float), index=mi)
            s_map = s_map[~s_map.index.duplicated(keep='first')]
            pred = t_s.map(s_map).to_numpy(float)
            me_mat[i, j] = PG._safe_rho(pred, y_true)
    out['MutateEverything'] = pd.DataFrame(me_mat, index=dms_ids, columns=[f's{s}' for s in SEEDS])

    # 3. ThermoMPNN (pred_single_additive on singles, pred_combined on multi)
    tm_mat = np.full((len(dms_ids), len(SEEDS)), np.nan, dtype=float)
    for i, dms in enumerate(dms_ids):
        col = 'pred_combined' if has_multi_map[dms] else 'pred_single_additive'
        for j, sd in enumerate(SEEDS):
            p = MEGA_RAW / f'thermompnn_mega_s{sd}' / f'{dms}.csv'
            if not p.exists():
                continue
            d = pd.read_csv(p, usecols=['DMS_score', col])
            tm_mat[i, j] = PG._safe_rho(d[col].to_numpy(float), d['DMS_score'].to_numpy(float))
    out['ThermoMPNN'] = pd.DataFrame(tm_mat, index=dms_ids, columns=[f's{s}' for s in SEEDS])

    # 4. SPURS (SPURS_single_additive on singles, SPURS_multi on multi)
    sp_mat = np.full((len(dms_ids), len(SEEDS)), np.nan, dtype=float)
    for i, dms in enumerate(dms_ids):
        col = 'SPURS_multi' if has_multi_map[dms] else 'SPURS_single_additive'
        for j, sd in enumerate(SEEDS):
            p = MEGA_RAW / f'spurs_mega_ta_s{sd}' / 'proteingym' / f'{dms}.csv'
            if not p.exists():
                continue
            d = pd.read_csv(p, usecols=['DMS_score', col])
            sp_mat[i, j] = PG._safe_rho(d[col].to_numpy(float), d['DMS_score'].to_numpy(float))
    out['SPURS'] = pd.DataFrame(sp_mat, index=dms_ids, columns=[f's{s}' for s in SEEDS])

    return out


def load_mega_pgym_assay_preds(dms_id: str, model: str, *, force_singles: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(mutants, y, preds[3, n])`` for canonical mega_splits transfer model on a single PGym assay."""
    is_multi = (not force_singles) and PG.assay_has_multi(dms_id)[0]
    if model in ('ESM-MSR', 'ESM-MSR σ=0.5'):
        is_s05 = (model == 'ESM-MSR σ=0.5')
        root = resolve_family_dir(
            (FINAL_PGYM_COMB_S05 if is_s05 else FINAL_PGYM_COMB)
            if is_multi
            else (FINAL_PGYM_WT_S05 if is_s05 else FINAL_PGYM_WT),
            'FINAL_p0_mega',
        )
        col = 'combined_pred' if is_multi else 'wt_lora_pred'
        paths = [root / f's{sd}' / f'{dms_id}.csv' for sd in SEEDS]
        existing = [p for p in paths if p.exists()]
        if not existing:
            return None
        d0 = pd.read_csv(existing[0], usecols=['mutant', 'DMS_score', col])
        muts = d0['mutant'].astype(str).to_numpy(dtype=object)
        y = d0['DMS_score'].to_numpy(dtype=float)
        arrs = []
        for p in paths:
            if not p.exists():
                arrs.append(np.full(len(muts), np.nan, dtype=float))
            elif p == existing[0]:
                arrs.append(d0[col].to_numpy(dtype=float))
            else:
                d = pd.read_csv(p, usecols=['mutant', col])
                arrs.append(_align_id(muts, d['mutant'].astype(str).to_numpy(dtype=object), d[col].to_numpy(dtype=float)))
        return muts, y, np.vstack(arrs)

    if model == 'MutateEverything':
        st = 'st2' if is_multi else 'st1'
        paths = [MEGA_RAW / f'me_mega_{st}_s{sd}' / f'results_{dms_id}.csv' for sd in SEEDS]
        if not all(p.exists() for p in paths):
            return None
        d0 = pd.read_csv(paths[0], usecols=['mut_info', 'scores', 'ddg_pred'])
        muts = d0['mut_info'].astype(str).to_numpy(dtype=object)
        # Caller discards y (ME CSV 'scores' is -ddg_pred, not DMS_score).
        y = np.full(len(d0), np.nan, dtype=float)
        arrs = [-d0['ddg_pred'].to_numpy(dtype=float)]
        for p in paths[1:]:
            d = pd.read_csv(p, usecols=['mut_info', 'ddg_pred'])
            arrs.append(_align_id(muts, d['mut_info'].astype(str).to_numpy(dtype=object), -d['ddg_pred'].to_numpy(dtype=float)))
        return muts, y, np.vstack(arrs)

    if model == 'ThermoMPNN':
        col = 'pred_combined' if is_multi else 'pred_single_additive'
        paths = [MEGA_RAW / f'thermompnn_mega_s{sd}' / f'{dms_id}.csv' for sd in SEEDS]
        if not all(p.exists() for p in paths):
            return None
        d0 = pd.read_csv(paths[0], usecols=['mutant', 'DMS_score', col])
        muts = d0['mutant'].astype(str).to_numpy(dtype=object)
        y = d0['DMS_score'].to_numpy(dtype=float)
        arrs = [d0[col].to_numpy(dtype=float)]
        for p in paths[1:]:
            d = pd.read_csv(p, usecols=['mutant', col])
            arrs.append(_align_id(muts, d['mutant'].astype(str).to_numpy(dtype=object), d[col].to_numpy(dtype=float)))
        return muts, y, np.vstack(arrs)

    if model == 'SPURS':
        col = 'SPURS_multi' if is_multi else 'SPURS_single_additive'
        paths = [MEGA_RAW / f'spurs_mega_ta_s{sd}' / 'proteingym' / f'{dms_id}.csv' for sd in SEEDS]
        if not all(p.exists() for p in paths):
            return None
        d0 = pd.read_csv(paths[0], usecols=['mutant', 'DMS_score', col])
        muts = d0['mutant'].astype(str).to_numpy(dtype=object)
        y = d0['DMS_score'].to_numpy(dtype=float)
        arrs = [d0[col].to_numpy(dtype=float)]
        for p in paths[1:]:
            d = pd.read_csv(p, usecols=['mutant', col])
            arrs.append(_align_id(muts, d['mutant'].astype(str).to_numpy(dtype=object), d[col].to_numpy(dtype=float)))
        return muts, y, np.vstack(arrs)

    raise KeyError(model)


def load_mega_mgnify_rocklin_msr(subset: str) -> pd.DataFrame:
    """Return per-WT (held-out vs mega_splits train+val, >=10 in-range variants) Spearman's ρ DataFrame (3 seeds)
    for FINAL_p0_mega on MGnify (`subset='all'`) or Rocklin (`subset='rdenovo'`), using deployed WT-view on singles
    and Dual-view combined on multi-mutants."""
    from scipy.stats import spearmanr

    hold_key = 'mgnify' if subset == 'all' else 'rocklin_denovo'
    clean_wts = mega_heldout_ids(hold_key)
    per_seed: dict[str, pd.Series] = {}
    for sd in SEEDS:
        p = resolve_family_dir(FINAL_MGNIFY, 'FINAL_p0_mega') / f's{sd}' / subset / 'predictions.csv.gz'
        d = pd.read_csv(
            p,
            usecols=['code_wt', 'n_mut', 'ddG_ML', 'in_range_1_5', 'wt_lora_pred', 'combined_pred'],
            low_memory=False,
        )
        d = d[d['in_range_1_5'].astype(bool) & d['code_wt'].astype(str).isin(clean_wts)].copy()
        d['pred'] = np.where(d['n_mut'].to_numpy() == 1, d['wt_lora_pred'].to_numpy(float), d['combined_pred'].to_numpy(float))
        rhos = {}
        for wt, grp in d.groupby('code_wt', sort=False):
            y = grp['ddG_ML'].to_numpy(float)
            pr = grp['pred'].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(pr)
            if int(ok.sum()) >= 10 and np.ptp(y[ok]) > 0 and np.ptp(pr[ok]) > 0:
                rhos[str(wt)] = float(spearmanr(pr[ok], y[ok])[0])
        per_seed[f's{sd}'] = pd.Series(rhos)
    return pd.DataFrame(per_seed).dropna(how='all')

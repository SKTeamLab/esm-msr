#!/usr/bin/env python3
"""Build Supplementary Table S5d: Unified Paired Comparison of Homology-Restricted (HR) vs.
Canonical MegaScale (`mega_splits`) Training Splits on Mutually Held-Out Benchmarks.

Merges former S36 + S37 into ONE clean 7-column two-panel table:
  - Panel A: Cross-architecture split sensitivity across ALL transfer-learned models
    (Groups 1, 2, 5 with n=3 headers: ESM-MSR, ESM-MSR sigma=0.5, ESMC-600M-MSR [1.0 & 0.5],
    ESMC-6B-MSR [1.0 & 0.5], Mutate Everything, ThermoMPNN, SPURS).
  - Panel B: Detailed ESM-MSR benchmark breakdown across all mutually held-out subsets
    (External Thermostability 12-set ΔΔG deduplicated pool matching Main Fig. 3d, ProteinGym Macro 5-cat,
    All units, Non-Stability, 5 categories, Domainome, MGnify, Rocklin) with HR +/- SD,
    Canonical +/- SD, Delta, 95% CI, and joint [unit/cluster x independent-seed] bootstrap p_boot.

All p-values use B = 1,000 joint [unit/cluster x seed] bootstrap (zero Wilcoxon tests,
zero '*' significance clash with benchmark-leakage markers).

Outputs (strictly inside worktree analysis/results/00_supplementary_figs/):
  - tables/table_S5d_split_comparison_hr_vs_canonical.tex
  - source_data/_table_S5d_esm_msr_paired.csv
  - source_data/_table_S5d_all_models_paired.csv
  - analysis/cache/split_paired_mutually_heldout_v2.pkl
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_REPO_ROOT / 'src'),
    str(_REPO_ROOT / 'analysis'),
    str(_REPO_ROOT / 'analysis' / 'scripts'),
    str(_REPO_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import data as D
from msr_analysis import proteingym as PG
from msr_analysis.paths import (
    CACHE,
    DATA_DIR,
    FINAL_MGNIFY,
    FINAL_PGYM_COMB,
    FINAL_PGYM_COMB_S05,
    FINAL_PGYM_WT,
    FINAL_PGYM_WT_S05,
    P0,
    REFERENCE,
    TASKS,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    resolve_bench_family_dir,
    resolve_family_dir,
    results_dir,
    runner_folder,
)
from pipelines import p04_mgnify_rocklin as p04
from pipelines.p10_splits_and_leakage import resolve_homology_pairs_csv
import _si_table_conventions as C
from _mega_splits_data import (
    FINAL_MGNIFY_S05,
    load_mega_ext_frame,
    load_mega_pgym_per_dms,
    mega_heldout_ids,
)
from _si_esm3_loaders import _extract_frame_preds_from_csv, load_model_on_frame
from pairwise_ensemble_heatmap import EXT12_DDG, MULTI_THERMO_SETS, canonical_thermo_id

SEEDS = (1, 2, 3)

MODELS_ORDER = [
    'ESM-MSR',
    'ESM-MSR σ=0.5',
    'ESMC-600M-MSR',
    'ESMC-600M-MSR σ=0.5',
    'ESMC-6B-MSR',
    'ESMC-6B-MSR σ=0.5',
    'Mutate Everything',
    'ThermoMPNN',
    'SPURS',
]

ESMC_META = {
    'ESMC-600M-MSR': ('FINAL_p0_esmc600m', 'FINAL_p0_mega_esmc600m', '1.0'),
    'ESMC-600M-MSR σ=0.5': ('FINAL_p0_esmc600m', 'FINAL_p0_mega_esmc600m', '0.5'),
    'ESMC-6B-MSR': ('FINAL_p0_esmc6b', 'FINAL_p0_mega_esmc6b', '1.0'),
    'ESMC-6B-MSR σ=0.5': ('FINAL_p0_esmc6b', 'FINAL_p0_mega_esmc6b', '0.5'),
}

PG_CATS_DISPLAY = [
    ('Stability', 'Stability'),
    ('Expression', 'Expression'),
    ('Activity', 'Activity'),
    ('Binding', 'Binding'),
    ('OrganismalFitness', 'Organismal Fitness'),
]
NONSTAB_CATS = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')
EXTRA_BAD_NODES_MUTUAL = frozenset({'test_1SAN_A', 'test_1WY3_A', 'test_2TMA_A'})
CACHE_PATH = CACHE / 'split_paired_mutually_heldout_v3.pkl'


def _seed_sd(vals: list[float] | np.ndarray) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1)) if len(a) >= 2 else float('nan')


def _safe_rho(a: np.ndarray, b: np.ndarray, min_n: int = 5) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < min_n:
        return np.nan
    av, bv = a[ok], b[ok]
    if np.ptp(av) == 0 or np.ptp(bv) == 0:
        return np.nan
    return float(spearmanr(av, bv)[0])


def _two_sided_boot_p(reps_d: np.ndarray) -> float:
    d = np.asarray(reps_d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float('nan')
    n_le = int(np.sum(d <= 0.0))
    n_ge = int(np.sum(d >= 0.0))
    return float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (len(d) + 1.0)))


class _PreSortedRanks:
    def __init__(self, arr: np.ndarray) -> None:
        a = np.asarray(arr, dtype=np.float64)
        self.order = np.argsort(a, kind='mergesort')
        a_s = a[self.order]
        n = len(a_s)
        diff = np.empty(n + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        if n > 1:
            diff[1:-1] = a_s[1:] != a_s[:-1]
        self.starts = np.flatnonzero(diff[:-1])
        self.ends = np.flatnonzero(diff[1:])
        self.counts = self.ends - self.starts + 1
        self.has_ties = bool(len(self.starts) < n)
        self.n = n

    def ranks(self, w: np.ndarray) -> np.ndarray:
        w_s = w[self.order]
        cs = np.cumsum(w_s)
        if not self.has_ties:
            r_s = cs - 0.5 * w_s
        else:
            lo = np.where(self.starts > 0, cs[np.maximum(self.starts - 1, 0)], 0.0)
            hi = cs[self.ends]
            r_s = np.repeat(0.5 * (lo + hi), self.counts)
        out = np.empty(self.n, dtype=np.float64)
        out[self.order] = r_s
        return out


def _weighted_spearman_presorted(px: _PreSortedRanks, py: _PreSortedRanks, w: np.ndarray) -> float:
    sw = float(w.sum())
    if sw < 5.0:
        return np.nan
    rx = px.ranks(w)
    ry = py.ranks(w)
    mx = float(np.dot(w, rx)) / sw
    my = float(np.dot(w, ry)) / sw
    dx = rx - mx
    dy = ry - my
    vx = float(np.dot(w, dx * dx))
    vy = float(np.dot(w, dy * dy))
    if vx <= 0.0 or vy <= 0.0:
        return np.nan
    return float(np.dot(w, dx * dy) / np.sqrt(vx * vy))


def _mutual_ext_bad_nodes() -> tuple[set[str], set[str]]:
    nf_p = C.SUPP_SRC / '_mega_splits_ext_node_flags.csv'
    nf = pd.read_csv(nf_p)
    all_nodes = set(nf['node'].astype(str))
    bad = set(nf.loc[nf['homologous'].astype(bool), 'node'].astype(str)) | set(EXTRA_BAD_NODES_MUTUAL)

    with open(DATA_DIR / 'splits_oct06_capped.pkl', 'rb') as fh:
        hr_sp = pickle.load(fh)
    hr_tv = {str(x).replace('.pdb', '') for x in list(hr_sp['train']) + list(hr_sp['val'])}
    from build_hr_test_homology_perf_figure import _find_homology_pairs_csv
    hp = pd.read_csv(_find_homology_pairs_csv())
    m1 = hp['a'].astype(str).isin(hr_tv) & hp['b'].astype(str).str.startswith('test_')
    m2 = hp['b'].astype(str).isin(hr_tv) & hp['a'].astype(str).str.startswith('test_')
    sub = pd.concat([
        hp.loc[m1, ['b', 'seq_evalue', 'identity', 'struct_evalue', 'struct_tm_max']].rename(columns={'b': 'node'}),
        hp.loc[m2, ['a', 'seq_evalue', 'identity', 'struct_evalue', 'struct_tm_max']].rename(columns={'a': 'node'}),
    ], ignore_index=True)
    if len(sub):
        is_bad = (
            (sub['seq_evalue'].fillna(np.inf) <= 1e-3)
            | (sub['identity'].fillna(0.0) > 0.40)
            | (sub['struct_evalue'].fillna(np.inf) <= 1e-3)
            | (sub['struct_tm_max'].fillna(0.0) > 0.70)
        )
        bad |= set(sub.loc[is_bad, 'node'].astype(str))
    return bad, all_nodes


def _mutual_ext_clean_mask(ds: str, sp: pd.DataFrame, bad_nodes: set[str], all_nodes: set[str]) -> np.ndarray:
    t = pd.read_csv(TASKS / f'{ds}.csv.gz', usecols=lambda c: c in ('id', 'code', 'chain'), low_memory=False)
    code = t['code'].astype(str)
    chain = t['chain'].astype(str) if 'chain' in t.columns else pd.Series(['A'] * len(t))
    nk1 = 'test_' + code + '_' + chain
    nk2 = 'test_' + code.str[:4] + '_' + code.str[4:]
    nk = nk1 if nk1.isin(all_nodes).mean() >= nk2.isin(all_nodes).mean() else nk2
    id_to_bad = pd.Series(nk.isin(bad_nodes).to_numpy(dtype=bool), index=t['id'].astype(str))
    id_to_bad = id_to_bad[~id_to_bad.index.duplicated(keep='first')]
    is_bad = id_to_bad.reindex(sp['id'].astype(str)).fillna(False).to_numpy(dtype=bool)
    return ~is_bad


def _hr_heldout_ids(ds: str) -> set[str]:
    df = pd.read_csv(REFERENCE / 'tsuboyama_rule_flags.csv', dtype={'item_id': str})
    sub = df[df['dataset'] == ds]
    return set(sub.loc[~sub['homologous'].astype(bool), 'item_id'].astype(str))


def _load_esmc_on_ext(fr: D.Frame, ds: str, fam: str, sigma: str, is_multi: bool) -> np.ndarray | None:
    target_ds = D.PARENT.get(ds, ds)
    hd = 'comb' if is_multi else 'wt'
    arrs = []
    for s in SEEDS:
        p = None
        for d_try in (ds, target_ds):
            base = resolve_bench_family_dir(runner_folder(d_try), fam, s)
            c1 = base / f'best.ckpt_sigma{sigma}_unmasked_predictions.csv'
            c2 = base / f'best.ckpt_sigma{sigma}_skip_reverse_unmasked_predictions.csv'
            if c1.exists():
                p = c1; break
            if c2.exists():
                p = c2; break
        if p is None:
            continue
        d = _extract_frame_preds_from_csv(fr.spine, p, ds)
        if d and (hd in d or 'wt' in d):
            arrs.append(np.asarray(d.get(hd, d['wt']), dtype=float))
    return np.stack(arrs, axis=0) if arrs else None


def _load_esmc_pgym_per_dms(dms_ids: list[str], fam: str, sigma: str) -> tuple[np.ndarray, int]:
    """Return (n_assays, n_valid_seeds) matrix using deployed Dual-view on multi with WT fallback."""
    is_s05 = (sigma == '0.5')
    wt_root = (FINAL_PGYM_WT_S05 if is_s05 else FINAL_PGYM_WT) / fam
    cb_root = (FINAL_PGYM_COMB_S05 if is_s05 else FINAL_PGYM_COMB) / fam
    has_multi = {d: PG.assay_has_multi(d)[0] for d in dms_ids}

    valid_seeds = [s for s in SEEDS if (wt_root / f's{s}').is_dir() and len(list((wt_root / f's{s}').glob('*.csv'))) > 0]
    if not valid_seeds:
        return np.full((len(dms_ids), 1), np.nan), 0

    mat = np.full((len(dms_ids), len(valid_seeds)), np.nan, dtype=float)
    for i, dms in enumerate(dms_ids):
        for j, sd in enumerate(valid_seeds):
            p_cb = cb_root / f's{sd}' / f'{dms}.csv'
            p_wt = wt_root / f's{sd}' / f'{dms}.csv'
            if has_multi[dms] and p_cb.exists():
                d = pd.read_csv(p_cb, usecols=['DMS_score', 'combined_pred'])
                mat[i, j] = PG._safe_rho(d['combined_pred'].to_numpy(float), d['DMS_score'].to_numpy(float))
            elif p_wt.exists():
                d = pd.read_csv(p_wt, usecols=['DMS_score', 'wt_lora_pred'])
                mat[i, j] = PG._safe_rho(d['wt_lora_pred'].to_numpy(float), d['DMS_score'].to_numpy(float))
    return mat, len(valid_seeds)


def _extract_ext_seeds(fr: D.Frame, ds: str, model: str, is_multi: bool, *, is_mega: bool) -> np.ndarray | None:
    if model in ESMC_META:
        hr_fam, mg_fam, sig = ESMC_META[model]
        return _load_esmc_on_ext(fr, ds, mg_fam if is_mega else hr_fam, sig, is_multi)
    if model == 'ESM-MSR':
        k = 'msrp0:comb' if is_multi else 'msrp0:wt'
    elif model == 'ESM-MSR σ=0.5':
        k = 'msrp0@0.5:comb' if is_multi else 'msrp0@0.5:wt'
    elif model == 'Mutate Everything':
        k = 'me2' if is_multi else 'me1'
    elif model == 'ThermoMPNN':
        if is_multi and 'tmpnnd' in fr.preds and np.isfinite(fr.preds['tmpnnd']).mean() > 0.8:
            k = 'tmpnnd'
        else:
            k = 'tmpnn'
    elif model == 'SPURS':
        k = 'spursm' if is_multi else 'spurs'
    else:
        raise KeyError(model)
    if k not in fr.preds:
        return None
    arr = np.atleast_2d(np.asarray(fr.preds[k], dtype=float))
    return arr


def _extract_all_data() -> dict:
    print('[1/5] Loading mutually held-out External Thermostability (all 12 ΔΔG sets deduplicated pool, incl. ESMC-MSR)...', flush=True)
    bad_nodes, all_nodes = _mutual_ext_bad_nodes()

    ext_per_ds: dict[str, dict] = {}
    pool12_rows: list[pd.DataFrame] = []
    pool12_preds: dict[tuple[str, str, int], list[np.ndarray]] = {}
    for split_k in ('hr', 'mg'):
        for m in MODELS_ORDER:
            for s in range(3):
                pool12_preds[(split_k, m, s)] = []

    for ds in EXT12_DDG:
        is_multi = ds in MULTI_THERMO_SETS
        fr_hr = D.load_frame(ds, refresh=False)
        fr_mg = load_mega_ext_frame(ds, holdout_clean=False)
        sp = fr_hr.spine
        keep_mut = _mutual_ext_clean_mask(ds, sp, bad_nodes, all_nodes)
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float)) & keep_mut
        n_kept = int(use.sum())

        y = sp['y'].to_numpy(float)[use]
        clusters = sp['cluster'].astype(str).to_numpy()[use]
        cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])

        ds_entry = {
            'n_kept': n_kept,
            'n_clusters': int(pd.Series(clusters).nunique()),
            'y': y,
            'clusters': clusters,
            'hr': {},
            'mg': {},
        }
        pool12_rows.append(pd.DataFrame({
            'id': cid, 'cluster': clusters, 'n_mut': sp['n_mut'].to_numpy()[use], 'y': y, 'ds': ds,
        }))

        for m in MODELS_ORDER:
            a_hr = _extract_ext_seeds(fr_hr, ds, m, is_multi, is_mega=False)
            a_mg = _extract_ext_seeds(fr_mg, ds, m, is_multi, is_mega=True)
            if a_hr is not None and a_hr.shape[0] >= 1:
                ah = a_hr[:, use]
                ds_entry['hr'][m] = ah
                for s in range(3):
                    pool12_preds[('hr', m, s)].append(ah[s] if s < ah.shape[0] else np.full(n_kept, np.nan))
            else:
                for s in range(3):
                    pool12_preds[('hr', m, s)].append(np.full(n_kept, np.nan))
            if a_mg is not None and a_mg.shape[0] >= 1:
                am = a_mg[:, use]
                ds_entry['mg'][m] = am
                for s in range(3):
                    pool12_preds[('mg', m, s)].append(am[s] if s < am.shape[0] else np.full(n_kept, np.nan))
            else:
                for s in range(3):
                    pool12_preds[('mg', m, s)].append(np.full(n_kept, np.nan))

        ext_per_ds[ds] = ds_entry

    meta12 = pd.concat(pool12_rows, ignore_index=True)
    agg_spec: dict[str, tuple[str, str]] = {
        'cluster': ('cluster', 'first'), 'n_mut': ('n_mut', 'first'), 'y': ('y', 'mean'),
    }
    for key, parts in pool12_preds.items():
        col = f'__{key[0]}__{key[1]}__s{key[2]}'
        meta12[col] = np.concatenate(parts)
        agg_spec[col] = (col, 'mean')
    dedup12 = meta12.groupby('id', sort=False).agg(**agg_spec).reset_index()

    pool12 = {
        'n_variants': len(dedup12),
        'n_singles': int((dedup12['n_mut'] == 1).sum()),
        'n_multi': int((dedup12['n_mut'] > 1).sum()),
        'n_clusters': int(dedup12['cluster'].nunique()),
        'y': dedup12['y'].to_numpy(float),
        'clusters': dedup12['cluster'].astype(str).to_numpy(),
        'hr': {},
        'mg': {},
    }
    for m in MODELS_ORDER:
        hr_s = [dedup12[f'__hr__{m}__s{s}'].to_numpy(float) for s in range(3)]
        mg_s = [dedup12[f'__mg__{m}__s{s}'].to_numpy(float) for s in range(3)]
        pool12['hr'][m] = np.vstack([a for a in hr_s if np.isfinite(a).any()])
        pool12['mg'][m] = np.vstack([a for a in mg_s if np.isfinite(a).any()])

    # 2. ProteinGym mutually held-out
    print('[2/5] Loading mutually held-out ProteinGym (incl. ESMC-MSR)...', flush=True)
    ref_all = PG.pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
    all_dms = list(ref_all.index)
    both_pg = [d for d in all_dms if (d in _hr_heldout_ids('proteingym')) and (d in mega_heldout_ids('proteingym'))]
    cats_pg = ref_all.loc[both_pg, 'category'].astype(str)
    ups_pg = PG.resolve_uniprots(cats_pg.index)

    _, hr_pg_seeds = PG.load_all_models_pgym(heldout=False, drop_large=False)
    mg_pg_seeds = load_mega_pgym_per_dms(both_pg)

    pg_hr_map: dict[str, np.ndarray] = {}
    pg_mg_map: dict[str, np.ndarray] = {}
    pg_ns_mg: dict[str, int] = {}
    for m in MODELS_ORDER:
        if m in ESMC_META:
            hr_fam, mg_fam, sig = ESMC_META[m]
            pg_hr_map[m], _ = _load_esmc_pgym_per_dms(both_pg, hr_fam, sig)
            pg_mg_map[m], pg_ns_mg[m] = _load_esmc_pgym_per_dms(both_pg, mg_fam, sig)
        else:
            raw_k = 'MutateEverything' if m == 'Mutate Everything' else m
            pg_hr_map[m] = hr_pg_seeds[raw_k].reindex(both_pg).to_numpy(float)
            pg_mg_map[m] = mg_pg_seeds[raw_k].reindex(both_pg).to_numpy(float)
            pg_ns_mg[m] = pg_mg_map[m].shape[1]

    pg_data = {
        'dms_ids': both_pg, 'categories': cats_pg, 'uniprots': ups_pg,
        'hr': pg_hr_map, 'mg': pg_mg_map, 'mg_n_seeds': pg_ns_mg,
    }

    # 3. Domainome mutually held-out
    print('[3/5] Loading mutually held-out Domainome (incl. ESMC-MSR)...', flush=True)
    both_dom = _hr_heldout_ids('domainome') & mega_heldout_ids('domainome')
    fr_dom_hr = D.load_frame('domainome', refresh=False)
    fr_dom_mg = load_mega_ext_frame('domainome', holdout_clean=False)
    sp_d = fr_dom_hr.spine
    keep_d = sp_d['group'].astype(str).isin(both_dom).to_numpy(bool)
    sp_dk = sp_d.loc[keep_d].reset_index(drop=True)
    dom_list = sorted(sp_dk['group'].astype(str).unique())
    y_d = sp_dk['y'].to_numpy(float)
    g_d = sp_dk['group'].astype(str).to_numpy()
    dom_idx_map = [np.flatnonzero(g_d == dm) for dm in dom_list]

    def _dom_mat(fr: D.Frame, m: str, is_mega: bool) -> np.ndarray | None:
        arr = _extract_ext_seeds(fr, 'domainome', m, is_multi=False, is_mega=is_mega)
        if arr is None or arr.shape[0] == 0:
            return None
        ak = arr[:, keep_d]
        ns = ak.shape[0]
        out = np.full((len(dom_list), ns), np.nan)
        for i, idx in enumerate(dom_idx_map):
            if len(idx) < 5:
                continue
            for s in range(ns):
                out[i, s] = _safe_rho(ak[s, idx], y_d[idx], min_n=5)
        return out

    dom_data = {
        'domains': dom_list,
        'n_variants': int(len(sp_dk)),
        'hr': {m: _dom_mat(fr_dom_hr, m, False) for m in MODELS_ORDER},
        'mg': {m: _dom_mat(fr_dom_mg, m, True) for m in MODELS_ORDER},
    }

    # 4 & 5. MGnify & Rocklin mutually held-out (deployed WT-for-singles, Dual-for-multis; WT fallback if comb absent)
    mg_rk_data = {}
    for label, run_key, hold_key, src_dir in (
        ('mgnify', 'all', 'mgnify', 'mgnify'),
        ('rocklin', 'rdenovo', 'rocklin_denovo', 'rocklin_denovo'),
    ):
        print(f'[4/5] Loading mutually held-out {label} (incl. ESMC-MSR)...', flush=True)
        both_wt = _hr_heldout_ids(hold_key) & mega_heldout_ids(hold_key)
        p1 = resolve_family_dir(FINAL_MGNIFY, 'FINAL_p0') / 's1' / run_key / 'predictions.csv.gz'
        use_c = ['uid', 'code_wt', 'n_mut', 'ddG_ML', 'in_range_1_5', 'wt_lora_pred', 'combined_pred']
        d0 = pd.read_csv(p1, usecols=use_c, low_memory=False)
        m_ok = d0['in_range_1_5'].astype(bool) & np.isfinite(d0['ddG_ML'].to_numpy(float)) & d0['code_wt'].astype(str).isin(both_wt)
        d = d0.loc[m_ok].copy()
        vc = d['code_wt'].astype(str).value_counts()
        ge10 = set(vc[vc >= 10].index)
        d = d[d['code_wt'].astype(str).isin(ge10)].reset_index(drop=True)
        ids = d['uid'].astype(str).to_numpy(dtype=object)
        y = d['ddG_ML'].to_numpy(float)
        n_mut = d['n_mut'].to_numpy()
        uniq_wts, code_idx = np.unique(d['code_wt'].astype(str).to_numpy(), return_inverse=True)
        n_wts = len(uniq_wts)

        def _load_msr_wt(base_dir: Path) -> np.ndarray | None:
            cols = []
            for sd in SEEDS:
                ps = base_dir / f's{sd}' / run_key / 'predictions.csv.gz'
                if not ps.exists():
                    continue
                if ps == p1:
                    a = np.where(n_mut == 1, d['wt_lora_pred'].to_numpy(float), d['combined_pred'].to_numpy(float))
                else:
                    hdr = set(pd.read_csv(ps, nrows=0).columns)
                    use_cols = ['uid', 'wt_lora_pred'] + (['combined_pred'] if 'combined_pred' in hdr else [])
                    ds_df = pd.read_csv(ps, usecols=use_cols, low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
                    wt_v = ds_df['wt_lora_pred'].to_numpy(float)
                    if 'combined_pred' in ds_df.columns and np.isfinite(ds_df['combined_pred'].to_numpy(float)).any():
                        cb_v = ds_df['combined_pred'].to_numpy(float)
                        a = np.where(n_mut == 1, wt_v, cb_v)
                    else:
                        a = wt_v
                cols.append(p04._scaffold_rho_per_seed(code_idx, n_wts, a, y))
            return np.column_stack(cols) if cols else None

        hr_mats: dict[str, np.ndarray | None] = {}
        mg_mats: dict[str, np.ndarray | None] = {}
        hr_mats['ESM-MSR'] = _load_msr_wt(resolve_family_dir(FINAL_MGNIFY, 'FINAL_p0'))
        mg_mats['ESM-MSR'] = _load_msr_wt(resolve_family_dir(FINAL_MGNIFY, 'FINAL_p0_mega'))
        hr_mats['ESM-MSR σ=0.5'] = _load_msr_wt(resolve_family_dir(FINAL_MGNIFY_S05, 'FINAL_p0'))
        mg_mats['ESM-MSR σ=0.5'] = _load_msr_wt(resolve_family_dir(FINAL_MGNIFY_S05, 'FINAL_p0_mega'))
        for mname, (hr_fam, mg_fam, sig) in ESMC_META.items():
            root_d = FINAL_MGNIFY_S05 if sig == '0.5' else FINAL_MGNIFY
            hr_mats[mname] = _load_msr_wt(resolve_family_dir(root_d, hr_fam))
            mg_mats[mname] = _load_msr_wt(resolve_family_dir(root_d, mg_fam))

        is_sing_mr = (n_mut == 1)
        for disp_m, hr_tpl, mg_tpl, col_spec in (
            ('ThermoMPNN', 'thermompnn_s{}', 'thermompnn_mega_s{}', ('pred_single_additive', 'pred_combined')),
            ('SPURS', 'spurs_unfrozen_s{}', 'spurs_mega_ta_s{}', ('SPURS_single', 'SPURS_multi')),
        ):
            ha, ma = [], []
            for sd in SEEDS:
                ah = p04._read_chunks_deployed(hr_tpl, sd, src_dir, col_spec, ids, is_sing_mr)
                am = p04._read_chunks_deployed(mg_tpl, sd, src_dir, col_spec, ids, is_sing_mr)
                if ah is not None and np.isfinite(ah).any():
                    ha.append(p04._scaffold_rho_per_seed(code_idx, n_wts, ah, y))
                if am is not None and np.isfinite(am).any():
                    ma.append(p04._scaffold_rho_per_seed(code_idx, n_wts, am, y))
            hr_mats[disp_m] = np.column_stack(ha) if len(ha) == 3 else None
            mg_mats[disp_m] = np.column_stack(ma) if len(ma) == 3 else None

        ha_me, ma_me = [], []
        for sd in SEEDS:
            for lst, pref_st1, pref_st2 in (
                (ha_me, f'me_st1_s{sd}', f'me_st2_s{sd}'),
                (ma_me, f'me_mega_st1_s{sd}', f'me_mega_st2_s{sd}'),
            ):
                d1 = FINAL_MGNIFY / 'baselines' / pref_st1
                d2 = FINAL_MGNIFY / 'baselines' / pref_st2
                if run_key == 'rdenovo':
                    f2 = d2 / 'results_rocklin_denovo.csv'
                    f1 = d1 / 'results_rocklin_denovo.csv'
                    if f2.exists():
                        dm2 = pd.read_csv(f2, usecols=['pdb_id', 'mut_info', 'scores'])
                        sm2 = pd.Series(dm2['scores'].to_numpy(float), index=(dm2['pdb_id'].astype(str) + '_' + dm2['mut_info'].astype(str)).to_numpy())
                        a2 = sm2[~sm2.index.duplicated()].reindex(ids).to_numpy(float)
                        if f1.exists():
                            dm1 = pd.read_csv(f1, usecols=['pdb_id', 'mut_info', 'scores'])
                            sm1 = pd.Series(dm1['scores'].to_numpy(float), index=(dm1['pdb_id'].astype(str) + '_' + dm1['mut_info'].astype(str)).to_numpy())
                            a1 = sm1[~sm1.index.duplicated()].reindex(ids).to_numpy(float)
                            if np.isfinite(a1[is_sing_mr]).all():
                                a2 = np.where(is_sing_mr, a1, a2)
                        lst.append(p04._scaffold_rho_per_seed(code_idx, n_wts, a2, y))
                else:
                    fs2 = sorted(d2.glob('results_mgnify_*.csv'))
                    fs1 = sorted(d1.glob('results_mgnify_*.csv'))
                    if len(fs2) >= 80:
                        dm2 = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs2], ignore_index=True)
                        sm2 = pd.Series(dm2['scores'].to_numpy(float), index=(dm2['pdb_id'].astype(str) + '_' + dm2['mut_info'].astype(str)).to_numpy())
                        a2 = sm2[~sm2.index.duplicated()].reindex(ids).to_numpy(float)
                        if len(fs1) >= 80:
                            dm1 = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs1], ignore_index=True)
                            sm1 = pd.Series(dm1['scores'].to_numpy(float), index=(dm1['pdb_id'].astype(str) + '_' + dm1['mut_info'].astype(str)).to_numpy())
                            a1 = sm1[~sm1.index.duplicated()].reindex(ids).to_numpy(float)
                            if np.isfinite(a1[is_sing_mr]).all():
                                a2 = np.where(is_sing_mr, a1, a2)
                        lst.append(p04._scaffold_rho_per_seed(code_idx, n_wts, a2, y))
        hr_mats['Mutate Everything'] = np.column_stack(ha_me) if len(ha_me) == 3 else None
        mg_mats['Mutate Everything'] = np.column_stack(ma_me) if len(ma_me) == 3 else None

        mg_rk_data[label] = {
            'n_wts': n_wts, 'n_variants': int(len(d)), 'hr': hr_mats, 'mg': mg_mats,
        }

    bundle = {
        'ext_per_ds': ext_per_ds, 'pool12': pool12, 'pgym': pg_data,
        'domainome': dom_data, 'mgnify': mg_rk_data['mgnify'], 'rocklin': mg_rk_data['rocklin'],
    }
    atomic_pickle_dump(bundle, CACHE_PATH)
    print(f'[cache] Saved aligned mutually held-out arrays to {CACHE_PATH}', flush=True)
    return bundle


def _paired_unit_seed_stats(mat_hr: np.ndarray | None, mat_mg: np.ndarray | None, *, B: int, seed: int) -> dict:
    """Paired comparison on (n_units, ns_hr) vs (n_units, ns_mg) using joint [unit x independent-seed] bootstrap."""
    if mat_hr is None or mat_mg is None:
        return dict(n=0, ns_hr=0, ns_mg=0, hr=np.nan, hr_sd=np.nan, mg=np.nan, mg_sd=np.nan, delta=np.nan, lo=np.nan, hi=np.nan, win=np.nan, p_boot=np.nan)
    mat_hr = np.atleast_2d(mat_hr)
    mat_mg = np.atleast_2d(mat_mg)
    mh = np.nanmean(mat_hr, axis=1)
    mm = np.nanmean(mat_mg, axis=1)
    ok = np.isfinite(mh) & np.isfinite(mm)
    ah, am = mat_hr[ok], mat_mg[ok]
    xh, xm = mh[ok], mm[ok]
    n = len(xh)
    ns_h, ns_m = ah.shape[1], am.shape[1]
    if n < 3:
        return dict(n=n, ns_hr=ns_h, ns_mg=ns_m, hr=np.nan, hr_sd=np.nan, mg=np.nan, mg_sd=np.nan, delta=np.nan, lo=np.nan, hi=np.nan, win=np.nan, p_boot=np.nan)

    hr_per_s = np.nanmean(ah, axis=0)
    mg_per_s = np.nanmean(am, axis=0)
    pt_hr, sd_hr = float(np.nanmean(hr_per_s)), _seed_sd(hr_per_s)
    pt_mg, sd_mg = float(np.nanmean(mg_per_s)), _seed_sd(mg_per_s)
    pt_d = pt_mg - pt_hr
    win = 100.0 * float(np.mean((xm - xh) > 0))

    rng = np.random.default_rng(seed)
    wh = (rng.multinomial(ns_h, [1.0 / ns_h] * ns_h, size=B) / float(ns_h)) if ns_h > 1 else np.ones((B, 1))
    wm = (rng.multinomial(ns_m, [1.0 / ns_m] * ns_m, size=B) / float(ns_m)) if ns_m > 1 else np.ones((B, 1))

    ah_f, am_f = np.where(np.isfinite(ah), ah, 0.0), np.where(np.isfinite(am), am, 0.0)
    ah_m, am_m = np.isfinite(ah).astype(np.float64), np.isfinite(am).astype(np.float64)
    reps_d = np.empty(B, dtype=float)
    for b0 in range(0, B, 1000):
        b1 = min(B, b0 + 1000)
        cnts = rng.multinomial(n, [1.0 / n] * n, size=b1 - b0).astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            mh_c = (cnts @ ah_f) / (cnts @ ah_m)
            mm_c = (cnts @ am_f) / (cnts @ am_m)
        reps_d[b0:b1] = np.sum(wm[b0:b1] * mm_c, axis=1) - np.sum(wh[b0:b1] * mh_c, axis=1)

    lo, hi = np.percentile(reps_d, [2.5, 97.5])
    p_boot = _two_sided_boot_p(reps_d)
    return dict(n=n, ns_hr=ns_h, ns_mg=ns_m, hr=pt_hr, hr_sd=sd_hr, mg=pt_mg, mg_sd=sd_mg, delta=pt_d, lo=float(lo), hi=float(hi), win=win, p_boot=p_boot)


def _paired_pgym_stats(pg: dict, model: str, B: int, seed: int) -> dict[str, dict]:
    cats = pg['categories']
    ups = pg['uniprots']
    hr_raw = pg['hr'][model]
    mg_raw = pg['mg'][model]
    ns_h, ns_m = hr_raw.shape[1], mg_raw.shape[1]
    hr_df = pd.DataFrame(hr_raw, index=pg['dms_ids'], columns=[f's{i+1}' for i in range(ns_h)])
    mg_df = pd.DataFrame(mg_raw, index=pg['dms_ids'], columns=[f's{i+1}' for i in range(ns_m)])

    u_hr, uidx_by_cat, _ = PG.collapse_by_uniprot_category(hr_df, cats, ups)
    u_mg, _, _ = PG.collapse_by_uniprot_category(mg_df, cats, ups)

    out: dict[str, dict] = {}
    for ci_i, (cat_k, _) in enumerate(PG_CATS_DISPLAY):
        idx = uidx_by_cat[cat_k]
        st = _paired_unit_seed_stats(u_hr[idx], u_mg[idx], B=B, seed=seed + 10 + ci_i)
        st['n_assays'] = int((cats == cat_k).sum())
        st['n_units'] = int(len(idx))
        out[cat_k] = st

    ns_idx = np.concatenate([uidx_by_cat[c] for c in NONSTAB_CATS])
    st_ns = _paired_unit_seed_stats(u_hr[ns_idx], u_mg[ns_idx], B=B, seed=seed + 20)
    st_ns['n_assays'] = int(cats.isin(NONSTAB_CATS).sum())
    st_ns['n_units'] = int(len(ns_idx))
    out['Non-Stability'] = st_ns

    all_idx = np.concatenate([uidx_by_cat[c] for c, _ in PG_CATS_DISPLAY])
    st_all = _paired_unit_seed_stats(u_hr[all_idx], u_mg[all_idx], B=B, seed=seed + 21)
    st_all['n_assays'] = int(len(cats))
    st_all['n_units'] = int(len(all_idx))
    out['All_units'] = st_all

    # Category-stratified Macro 5-category paired [unit x independent-seed] bootstrap
    rng = np.random.default_rng(seed + 30)
    wh = (rng.multinomial(ns_h, [1.0 / ns_h] * ns_h, size=B) / float(ns_h)) if ns_h > 1 else np.ones((B, 1))
    wm = (rng.multinomial(ns_m, [1.0 / ns_m] * ns_m, size=B) / float(ns_m)) if ns_m > 1 else np.ones((B, 1))
    cat_s_hr = np.zeros((len(PG_CATS_DISPLAY), ns_h))
    cat_s_mg = np.zeros((len(PG_CATS_DISPLAY), ns_m))
    cat_reps_hr = np.zeros((B, len(PG_CATS_DISPLAY)), dtype=float)
    cat_reps_mg = np.zeros((B, len(PG_CATS_DISPLAY)), dtype=float)
    for ci_i, (cat_k, _) in enumerate(PG_CATS_DISPLAY):
        idx = uidx_by_cat[cat_k]
        ah, am = u_hr[idx], u_mg[idx]
        ok = np.isfinite(np.nanmean(ah, axis=1)) & np.isfinite(np.nanmean(am, axis=1))
        ah, am = ah[ok], am[ok]
        cat_s_hr[ci_i] = np.nanmean(ah, axis=0)
        cat_s_mg[ci_i] = np.nanmean(am, axis=0)
        picks = rng.integers(0, len(ah), size=(B, len(ah)))
        for b in range(B):
            p = picks[b]
            cat_reps_hr[b, ci_i] = float(np.dot(wh[b], np.nanmean(ah[p], axis=0)))
            cat_reps_mg[b, ci_i] = float(np.dot(wm[b], np.nanmean(am[p], axis=0)))

    hr_macro_per_s = cat_s_hr.mean(axis=0)
    mg_macro_per_s = cat_s_mg.mean(axis=0)
    reps_macro_d = cat_reps_mg.mean(axis=1) - cat_reps_hr.mean(axis=1)
    lo_m, hi_m = np.percentile(reps_macro_d, [2.5, 97.5])
    out['Macro_5cat'] = dict(
        n=int(st_all['n']), n_assays=int(len(cats)), n_units=int(len(all_idx)),
        ns_hr=ns_h, ns_mg=ns_m,
        hr=float(np.mean(hr_macro_per_s)), hr_sd=_seed_sd(hr_macro_per_s),
        mg=float(np.mean(mg_macro_per_s)), mg_sd=_seed_sd(mg_macro_per_s),
        delta=float(np.mean(mg_macro_per_s) - np.mean(hr_macro_per_s)),
        lo=float(lo_m), hi=float(hi_m),
        win=st_all['win'],
        p_boot=_two_sided_boot_p(reps_macro_d),
    )
    return out


def _paired_pool12_stats(pool12: dict, model: str, B: int, seed: int) -> dict:
    ah, am = pool12['hr'][model], pool12['mg'][model]
    y, cl = pool12['y'], pool12['clusters']
    ok = np.all(np.isfinite(ah), axis=0) & np.all(np.isfinite(am), axis=0) & np.isfinite(y)
    ah, am, y, cl = ah[:, ok], am[:, ok], y[ok], cl[ok]
    ns_h, ns_m = ah.shape[0], am.shape[0]
    uniq_cl, inv_cl = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)

    hr_per_s = np.array([_safe_rho(ah[s], y) for s in range(ns_h)])
    mg_per_s = np.array([_safe_rho(am[s], y) for s in range(ns_m)])

    py = _PreSortedRanks(y)
    pah = [_PreSortedRanks(ah[s]) for s in range(ns_h)]
    pam = [_PreSortedRanks(am[s]) for s in range(ns_m)]

    rng = np.random.default_rng(seed)
    cl_counts = rng.multinomial(n_cl, [1.0 / n_cl] * n_cl, size=B)
    wh = (rng.multinomial(ns_h, [1.0 / ns_h] * ns_h, size=B) / float(ns_h)) if ns_h > 1 else np.ones((B, 1))
    wm = (rng.multinomial(ns_m, [1.0 / ns_m] * ns_m, size=B) / float(ns_m)) if ns_m > 1 else np.ones((B, 1))

    reps_d = np.empty(B, dtype=float)
    for b in range(B):
        w = cl_counts[b, inv_cl].astype(np.float64)
        wh_b, wm_b = wh[b], wm[b]
        rh_b = sum(wh_b[s] * _weighted_spearman_presorted(pah[s], py, w) for s in range(ns_h) if wh_b[s] > 0.0)
        rm_b = sum(wm_b[s] * _weighted_spearman_presorted(pam[s], py, w) for s in range(ns_m) if wm_b[s] > 0.0)
        reps_d[b] = rm_b - rh_b

    lo, hi = np.percentile(reps_d, [2.5, 97.5])
    return dict(
        n=int(ok.sum()), ns_hr=ns_h, ns_mg=ns_m, n_clusters=n_cl,
        hr=float(np.mean(hr_per_s)), hr_sd=_seed_sd(hr_per_s),
        mg=float(np.mean(mg_per_s)), mg_sd=_seed_sd(mg_per_s),
        delta=float(np.mean(mg_per_s) - np.mean(hr_per_s)),
        lo=float(lo), hi=float(hi),
        p_boot=_two_sided_boot_p(reps_d),
    )


def _fmt_boot_p2(p: float, B: int) -> str:
    if not np.isfinite(p):
        return C.MISSING_NA
    floor = 2.0 / float(B + 1)
    if p <= floor * 1.05:
        return r'$<2\times 10^{-3}$' if B >= 999 else rf'$<{floor:.2f}$'
    return f'{p:.3f}'


def _sig_daggers(p: float) -> str:
    """Significance markers strictly using daggers (NEVER '*' which is reserved for leakage)."""
    if not np.isfinite(p):
        return ''
    if p < 0.002:
        return r'$^{\dagger\dagger\dagger}$'
    if p < 0.01:
        return r'$^{\dagger\dagger}$'
    if p < 0.05:
        return r'$^{\dagger}$'
    return ''


def build_tables(B: int = 1000, refresh: bool = False) -> Path:
    if CACHE_PATH.exists() and not refresh:
        print(f'[cache] Loading cached mutually held-out arrays from {CACHE_PATH}', flush=True)
        with open(CACHE_PATH, 'rb') as fh:
            bundle = pickle.load(fh)
    else:
        bundle = _extract_all_data()

    print(f'[5/5] Computing paired HR vs. Canonical joint-bootstrap statistics (B = {B:,})...', flush=True)

    all_stats: dict[str, dict[str, dict]] = {}
    for mi, m in enumerate(MODELS_ORDER):
        s_base = 1000 + mi * 100
        pool12_st = _paired_pool12_stats(bundle['pool12'], m, B=B, seed=s_base + 2)
        pg_st = _paired_pgym_stats(bundle['pgym'], m, B=B, seed=s_base + 3)
        dom_st = _paired_unit_seed_stats(bundle['domainome']['hr'].get(m), bundle['domainome']['mg'].get(m), B=B, seed=s_base + 40)
        dom_st['n_variants'] = bundle['domainome']['n_variants']

        mgn_st = _paired_unit_seed_stats(bundle['mgnify']['hr'].get(m), bundle['mgnify']['mg'].get(m), B=B, seed=s_base + 50)
        mgn_st['n_variants'] = bundle['mgnify']['n_variants']

        rk_st = _paired_unit_seed_stats(bundle['rocklin']['hr'].get(m), bundle['rocklin']['mg'].get(m), B=B, seed=s_base + 60)
        rk_st['n_variants'] = bundle['rocklin']['n_variants']

        all_stats[m] = {
            'pool12': pool12_st, 'pgym': pg_st,
            'domainome': dom_st, 'mgnify': mgn_st, 'rocklin': rk_st,
        }

    # Export CSVs
    C.SUPP_SRC.mkdir(parents=True, exist_ok=True)
    msr = all_stats['ESM-MSR']
    rows_a = [
        ('External Thermostability', 'External thermostability (12-set ΔΔG pooled)', f"{msr['pool12']['n']:,} vars ({msr['pool12']['n_clusters']} cl.)", msr['pool12']),
        ('Held-Out OOD', 'ProteinGym (Macro 5-cat. avg.)', f"{msr['pgym']['Macro_5cat']['n_assays']} assays ({msr['pgym']['Macro_5cat']['n_units']} units)", msr['pgym']['Macro_5cat']),
        ('Held-Out OOD', 'ProteinGym (All UniProt-cat. units)', f"{msr['pgym']['All_units']['n_assays']} assays ({msr['pgym']['All_units']['n_units']} units)", msr['pgym']['All_units']),
        ('Held-Out OOD', '  -- Non-Stability (4 categories)', f"{msr['pgym']['Non-Stability']['n_assays']} assays ({msr['pgym']['Non-Stability']['n_units']} units)", msr['pgym']['Non-Stability']),
        ('Held-Out OOD', '  -- Stability', f"{msr['pgym']['Stability']['n_assays']} assays ({msr['pgym']['Stability']['n_units']} units)", msr['pgym']['Stability']),
        ('Held-Out OOD', '  -- Expression', f"{msr['pgym']['Expression']['n_assays']} assays ({msr['pgym']['Expression']['n_units']} units)", msr['pgym']['Expression']),
        ('Held-Out OOD', '  -- Activity', f"{msr['pgym']['Activity']['n_assays']} assays ({msr['pgym']['Activity']['n_units']} units)", msr['pgym']['Activity']),
        ('Held-Out OOD', '  -- Binding', f"{msr['pgym']['Binding']['n_assays']} assays ({msr['pgym']['Binding']['n_units']} units)", msr['pgym']['Binding']),
        ('Held-Out OOD', '  -- Organismal Fitness', f"{msr['pgym']['OrganismalFitness']['n_assays']} assays ({msr['pgym']['OrganismalFitness']['n_units']} units)", msr['pgym']['OrganismalFitness']),
        ('Held-Out OOD', 'Domainome (per-domain)', f"{msr['domainome']['n']:,} domains ({msr['domainome']['n_variants']:,} vars)", msr['domainome']),
        ('Held-Out OOD', 'MGnify Stability (per-WT)', f"{msr['mgnify']['n']:,} WTs ({msr['mgnify']['n_variants']:,} vars)", msr['mgnify']),
        ('Held-Out OOD', 'Rocklin de novo (per-WT)', f"{msr['rocklin']['n']:,} WTs ({msr['rocklin']['n_variants']:,} vars)", msr['rocklin']),
    ]
    df_a = pd.DataFrame([
        dict(
            section=sec, benchmark=bname, units=ustr,
            hr_rho=st['hr'], hr_rho_sd=st.get('hr_sd', np.nan),
            canonical_rho=st['mg'], canonical_rho_sd=st.get('mg_sd', np.nan),
            delta=st['delta'], ci_lo=st['lo'], ci_hi=st['hi'],
            p_boot=st['p_boot'], p_type='paired_joint_bootstrap', B=B,
        )
        for sec, bname, ustr, st in rows_a
    ])
    atomic_to_csv(df_a, C.SUPP_SRC / '_table_S5d_esm_msr_paired.csv', index=False)

    n_pg_tot_a = len(bundle['pgym']['dms_ids'])
    ns_mask_a = bundle['pgym']['categories'].isin(NONSTAB_CATS).to_numpy()
    n_pg_ns_tot_a = int(ns_mask_a.sum())
    rows_b = []
    for m in MODELS_ORDER:
        stm = all_stats[m]
        fin_m = np.isfinite(np.nanmean(bundle['pgym']['mg'][m], axis=1))
        n_a_m = int(fin_m.sum())
        n_a_m_ns = int((fin_m & ns_mask_a).sum())
        for bkey, bdisp, st in [
            ('pool12', 'Thermo 12-set pooled', stm['pool12']),
            ('pg_macro', 'ProteinGym (Macro 5-cat)', stm['pgym']['Macro_5cat']),
            ('pg_nonstab', 'ProteinGym (Non-Stab)', stm['pgym']['Non-Stability']),
            ('domainome', 'Domainome', stm['domainome']),
            ('mgnify', 'MGnify', stm['mgnify']),
            ('rocklin', 'Rocklin de novo', stm['rocklin']),
        ]:
            cov_a = (n_a_m if bkey == 'pg_macro' else (n_a_m_ns if bkey == 'pg_nonstab' else np.nan))
            tot_a = (n_pg_tot_a if bkey == 'pg_macro' else (n_pg_ns_tot_a if bkey == 'pg_nonstab' else np.nan))
            rows_b.append(dict(
                model=m, benchmark=bkey, label=bdisp,
                n=int(st['n']), ns_hr=int(st.get('ns_hr', 0)), ns_mg=int(st.get('ns_mg', 0)),
                pg_assays_covered=cov_a,
                pg_assays_total=tot_a,
                hr_rho=st['hr'], hr_rho_sd=st.get('hr_sd', np.nan),
                canonical_rho=st['mg'], canonical_rho_sd=st.get('mg_sd', np.nan),
                delta=st['delta'], ci_lo=st['lo'], ci_hi=st['hi'],
                p_boot=st['p_boot'], B=B,
            ))
    df_b = pd.DataFrame(rows_b)
    atomic_to_csv(df_b, C.SUPP_SRC / '_table_S5d_all_models_paired.csv', index=False)

    # ------------------------------------------------------------------------------------------
    # Render ONE unified 7-column two-panel table (merging S36 + S37, zero '*' p-value clash)
    # ------------------------------------------------------------------------------------------
    n_cols = 7
    body_rows: list[str] = [
        rf'\multicolumn{{{n_cols}}}{{@{{}}l}}{{\textbf{{Panel A: Cross-Architecture Split Sensitivity ($\Delta\rho = \rho_{{\text{{Can}}}} - \rho_{{\text{{HR}}}}$; HR $\to$ Canonical in parentheses)}}}} \\',
        r'\midrule',
    ]

    has_6b_partial = any(
        m.startswith('ESMC-6B-MSR') and any(
            (st is not None and 0 < int(st.get('ns_mg', 3)) < 3)
            for st in (
                all_stats[m]['pool12'],
                all_stats[m]['pgym']['Macro_5cat'],
                all_stats[m]['pgym']['Non-Stability'],
                all_stats[m]['domainome'],
                all_stats[m]['mgnify'],
                all_stats[m]['rocklin'],
            )
        )
        for m in MODELS_ORDER
    )

    prev_grp = None
    for m in MODELS_ORDER:
        stm = all_stats[m]
        fin_m = np.isfinite(np.nanmean(bundle['pgym']['mg'][m], axis=1))
        n_a_m = int(fin_m.sum())
        n_a_m_ns = int((fin_m & ns_mask_a).sum())
        disp = C.standardize_model_name(m, leaked=False, cov_badge=None)

        cells = [disp]
        for bkey, st in [
            ('pool12', stm['pool12']),
            ('pg_macro', stm['pgym']['Macro_5cat']),
            ('pg_nonstab', stm['pgym']['Non-Stability']),
            ('domainome', stm['domainome']),
            ('mgnify', stm['mgnify']),
            ('rocklin', stm['rocklin']),
        ]:
            if st is None or not np.isfinite(st['delta']):
                cells.append(C.MISSING_NE)
                continue
            dag = _sig_daggers(st['p_boot'])
            d_s = C.fmt_val_sd(st['delta'], None, digits=3, bold=bool(dag), signed=True, suffix=dag)
            badge = ''
            if bkey == 'pg_macro' and 0 < n_a_m < n_pg_tot_a:
                badge = C.fmt_cov_badge(n_a_m, n_pg_tot_a)
            elif bkey == 'pg_nonstab' and 0 < n_a_m_ns < n_pg_ns_tot_a:
                badge = C.fmt_cov_badge(n_a_m_ns, n_pg_ns_tot_a)
            elif 0 < int(st.get('ns_mg', 3)) < 3:
                badge = C.fmt_cov_badge(int(st['ns_mg']), 3)
            cells.append(rf"{d_s}{badge} {{\scriptsize ({st['hr']:.3f}$\to${st['mg']:.3f})}}")

        prev_grp = C.append_grouped_row(
            body_rows, prev_grp, m, ' & '.join(cells) + r' \\',
            n_cols=n_cols, canonical=False, has_6b_2of3=has_6b_partial,
        )

    # Panel B: ESM-MSR detailed breakdown (same 7 columns!)
    body_rows.extend([
        r'\midrule',
        rf'\multicolumn{{{n_cols}}}{{@{{}}l}}{{\textbf{{Panel B: ESM-MSR Detailed Breakdown Across All Mutually Held-Out Subsets}}}} \\',
        r'\midrule',
        r'Benchmark & Mutually held-out units & HR ($\rho$) & Canonical ($\rho$) & $\Delta$ (Can $-$ HR) & 95\% CI & $p_{\text{boot}}$ \\',
        r'\midrule',
    ])

    for sec, bname, ustr, st in rows_a:
        sig = np.isfinite(st['p_boot']) and (st['p_boot'] < 0.05)
        hr_b = sig and (st['delta'] < 0)
        mg_b = sig and (st['delta'] > 0)
        lo_s = C.fmt_val_sd(st['lo'], None, digits=3, signed=True)
        hi_s = C.fmt_val_sd(st['hi'], None, digits=3, signed=True)
        b_tex_lbl = (
            bname.replace('  -- ', r'\quad --- ')
            .replace('de novo', r'\textit{de novo}')
            .replace('ΔΔG', r'$\Delta\Delta G$')
        )
        row_b = ' & '.join([
            b_tex_lbl,
            rf'\multicolumn{{1}}{{l}}{{{ustr}}}',
            C.fmt_val_sd(st['hr'], st.get('hr_sd'), digits=3, bold=hr_b),
            C.fmt_val_sd(st['mg'], st.get('mg_sd'), digits=3, bold=mg_b),
            C.fmt_val_sd(st['delta'], None, digits=3, bold=sig, signed=True),
            rf'[{lo_s}, {hi_s}]',
            _fmt_boot_p2(st['p_boot'], B=B),
        ]) + r' \\'
        body_rows.append(row_b)

    b_tex = f'{B:,}'.replace(',', '{,}')
    caption_body = C.build_standard_caption(
        (
            r'Paired comparison of Homology-Restricted (HR; 195 train+val domains) vs.\ Canonical MegaScale (\texttt{mega\_splits}; 270 train+val domains) '
            r'training splits on the exact intersection of units passing the four-part sequence + structure holdout filter against \emph{both} splits '
            r'(identical architecture, loss, and hyperparameters; deployed WT-singles / Dual-view-multis readout, with full 3-seed dual-view coverage across all mutually held-out ProteinGym multi-mutant assays and WT fallback only where Canonical ESMC-600M-MSR $\sigma=0.5$ MGnify dual-view is unavailable). '
            r'Thermo (12-set) reports pooled, mean-deduplicated Spearman\textquotesingle{}s $\rho$ across all 12 experimental $\Delta\Delta G$ thermostability benchmarks '
            r'(Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754, PTMUL, PTMUL-D, and M1261; $n=7{,}987$ mutually held-out unique variants across 376 clusters; '
            r'S571 $\Delta T_m$ excluded from kcal/mol pooling, matching Main Fig.~3d).'
        ),
        metrics_note=(
            r'Values report mean $\pm$ SD across $n=3$ independent training seeds for all models across both splits.'
        ),
        bootstrap_note=(
            rf'All two-sided $p$-values and 95\% CIs use paired joint [unit/cluster $\times$ independent-seed] bootstrap ($B={b_tex}$; uncorrected). '
            r'In Panel A, bold $\Delta\rho$ with daggers mark $p_{\text{boot}}$: $^\dagger p<0.05$, $^{\dagger\dagger}p<0.01$, $^{\dagger\dagger\dagger}p<0.002$. '
            r'In Panel B, bold marks the winning split at $p_{\text{boot}}<0.05$.'
        ),
        leak_note=None,
        missing_note=(
            r'Orange badges denote partial assay coverage (e.g., 125/128 PGym assays for Mutate Everything omitting $>2{,}000$-aa proteins).'
        ),
    )
    tex = C.render_table(
        caption_title='Paired Comparison of Homology-Restricted vs.\\ Canonical MegaScale Splits on Mutually Held-Out Benchmarks',
        caption_body=caption_body,
        label='tab:si_split_paired_all_models',
        col_spec='lcccccc',
        header_lines=[
            r'Model & Thermo (12-set) & PGym (Macro) & PGym (Non-Stab.) & Domainome (275) & MGnify (3,602) & Rocklin (494) \\',
        ],
        body_rows=body_rows,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3pt',
    )

    out_path = C.TABLES_DIR / 'table_S5d_split_comparison_hr_vs_canonical.tex'
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_path, tex)
    print(f'\nWrote unified split-comparison table: {out_path} ({len(MODELS_ORDER)} models, B={B})', flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicate count (default 1000)')
    ap.add_argument('--refresh', action='store_true', help='Re-extract aligned arrays ignoring cache')
    args = ap.parse_args()
    build_tables(B=args.B, refresh=args.refresh)


if __name__ == '__main__':
    main()

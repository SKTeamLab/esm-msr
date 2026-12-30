#!/usr/bin/env python3
"""Export saved B=10,000 paired bootstrap p-value tables for:
  1. 3-objective Pareto frontier single-model & 50/50 ensemble comparisons
     (`00_supplementary_figs/pvalues/_pareto_3obj_thermo_dom_func3_pvalues.csv`).
  2. Sequence-only ESMC-600M & fine-tuned ESMC-600M-MSR (sigma = 0.5, 1.0; seeds 1-3)
     paired bootstrap comparisons against zero-shot ESMC-600M, transfer baselines
     (Mutate Everything, ThermoMPNN, SPURS), and ESM-MSR across External 12-set
     Thermostability, Non-Stability ProteinGym (139 assays), ProteinGym Functional-3
     (121 assays), and Held-out Domainome (436 domains)
     (`00_supplementary_figs/pvalues/_esmc_pareto_pvalues.csv`).
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / 'src', REPO_ROOT / 'analysis', REPO_ROOT / 'analysis' / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from msr_analysis.data import load_frame
from msr_analysis.paths import MSR_ROOT, P0, atomic_to_csv, atomic_write_text, resolve_bench_family_dir, resolve_family_dir, results_dir, runner_folder
from msr_analysis.proteingym import pgym_reference
from msr_analysis.stats import bonferroni, holm
from pareto_thermo_vs_nonstab_pgym import (
    EXT12_DDG,
    MULTI_THERMO_SETS,
    NONSTAB_CATS,
    _safe_rho,
    _weighted_spearman_fast,
    canonical_thermo_id,
)

FUNC3_CATS = ('Activity', 'Binding', 'OrganismalFitness')
SUPP_PVAL_DIR = results_dir('supplementary_figs', create=True) / 'pvalues'
CACHE_DIR = results_dir('misc', create=False) / 'pareto_thermo_nonstab'


def _paired_stats(a_boot: np.ndarray, b_boot: np.ndarray, pt_a: float, pt_b: float) -> dict:
    diff = np.asarray(a_boot, dtype=np.float64) - np.asarray(b_boot, dtype=np.float64)
    B = len(diff)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    se = float(np.std(diff, ddof=1))
    n_fail = int(np.sum(diff <= 0.0))
    p1 = float((1 + n_fail) / (B + 1))
    n_pos = int(np.sum(diff >= 0.0))
    p2 = float(min(1.0, 2.0 * min((1 + n_fail) / (B + 1), (1 + n_pos) / (B + 1))))
    return dict(
        value_a=float(pt_a),
        value_b=float(pt_b),
        delta=float(pt_a - pt_b),
        ci95_lo=float(lo),
        ci95_hi=float(hi),
        se_boot=se,
        B=B,
        n_boot_fail=n_fail,
        p_one_sided_uncorrected=p1,
        p_two_sided_uncorrected=p2,
    )


def export_3obj_pvalues() -> Path:
    bpath = CACHE_DIR / 'pareto_3obj_thermo_dom_func3_bundle_valsd_ext12_B10000.pkl'
    with open(bpath, 'rb') as f:
        b3 = pickle.load(f)

    t, dm, f3 = b3['thermo'], b3['domainome'], b3['func3']
    models = list(t['models'])
    idx = {m: i for i, m in enumerate(models)}

    def _rec(axis_key: str, axd: dict, unit_lbl: str, n_u: int, n_v: int,
             name_a: str, ia: int, ja: int, name_b: str, ib: int, jb: int,
             test_type: str, notes: str = '') -> dict:
        st = _paired_stats(
            axd['boot_mat'][:, ia, ja],
            axd['boot_mat'][:, ib, jb],
            axd['pt'][ia, ja],
            axd['pt'][ib, jb],
        )
        return dict(
            benchmark='Pareto_3obj_Thermo_Domainome_Func3',
            axis=axis_key,
            resampling_unit=unit_lbl,
            test_type=test_type,
            model_a=name_a,
            model_b=name_b,
            hypothesis=f'H1 (one-sided): {name_a} > {name_b}; H1 (two-sided): {name_a} != {name_b}',
            n_units=n_u,
            n_variants_or_assays=n_v,
            **st,
            notes=notes,
        )

    P, E, E5, M, S, T, MP, E3 = [
        idx[k] for k in ('ProSST', 'ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'SPURS', 'ThermoMPNN', 'ProteinMPNN', 'ESM3-small-open')
    ]
    n_cl, n_th = int(t['n_clusters']), int(t['n_variants'])
    n_dm, n_dv = int(dm['n_domains']), int(dm['n_variants'])
    n_fu, n_fa = int(f3['n_units']), int(f3['n_assays'])

    rows = [
        # ProteinMPNN + ESM-MSR on Domainome & Thermostability
        _rec('Domainome', dm, 'domain_x_seed', n_dm, n_dv, 'ProteinMPNN + ESM-MSR', MP, E, 'ESM-MSR σ=0.5', E5, E5, 'ensemble_vs_single', 'Best single model on Domainome.'),
        _rec('Domainome', dm, 'domain_x_seed', n_dm, n_dv, 'ProteinMPNN + ESM-MSR', MP, E, 'ESM3-small-open', E3, E3, 'ensemble_vs_single', 'Best zero-shot model on Domainome.'),
        _rec('Domainome', dm, 'domain_x_seed', n_dm, n_dv, 'ProteinMPNN + ESM-MSR', MP, E, 'ProteinMPNN', MP, MP, 'ensemble_vs_constituent'),
        _rec('Domainome', dm, 'domain_x_seed', n_dm, n_dv, 'ProteinMPNN + ESM-MSR', MP, E, 'ESM-MSR', E, E, 'ensemble_vs_constituent'),
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ProteinMPNN + ESM-MSR', MP, E, 'ThermoMPNN', T, T, 'ensemble_vs_single'),
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ProteinMPNN + ESM-MSR', MP, E, 'SPURS', S, S, 'ensemble_vs_single'),
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ProteinMPNN + ESM-MSR', MP, E, 'Mutate Everything', M, M, 'ensemble_vs_single'),
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ProteinMPNN + ESM-MSR', MP, E, 'ESM-MSR', E, E, 'ensemble_vs_constituent'),
        _rec('Domainome', dm, 'domain_x_seed', n_dm, n_dv, 'ProteinMPNN + ESM-MSR σ=0.5', MP, E5, 'ESM-MSR σ=0.5', E5, E5, 'ensemble_vs_constituent'),
        _rec('Domainome', dm, 'domain_x_seed', n_dm, n_dv, 'ProteinMPNN + ESM-MSR σ=0.5', MP, E5, 'ESM3-small-open', E3, E3, 'ensemble_vs_single'),
        # ProSST + ESM-MSR / sigma=0.5 on Func-3 & Thermostability
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ProSST + ESM-MSR', P, E, 'ProSST', P, P, 'ensemble_vs_constituent'),
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ProSST + ESM-MSR', P, E, 'ESM-MSR', E, E, 'ensemble_vs_constituent'),
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ProSST + ESM-MSR σ=0.5', P, E5, 'ProSST', P, P, 'ensemble_vs_constituent'),
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ProSST + ESM-MSR σ=0.5', P, E5, 'ESM-MSR σ=0.5', E5, E5, 'ensemble_vs_constituent'),
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ProSST + ESM-MSR', P, E, 'ProSST', P, P, 'ensemble_vs_constituent'),
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ProSST + ESM-MSR', P, E, 'ESM-MSR', E, E, 'ensemble_vs_constituent'),
        # ProSST + ProteinMPNN
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ProSST + ProteinMPNN', P, MP, 'ProSST', P, P, 'ensemble_vs_constituent'),
        _rec('Domainome', dm, 'domain_x_seed', n_dm, n_dv, 'ProSST + ProteinMPNN', P, MP, 'ESM-MSR σ=0.5', E5, E5, 'ensemble_vs_single'),
        # ESM-MSR + Mutate Everything (MSA frontier)
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ESM-MSR + Mutate Everything', E, M, 'ESM-MSR', E, E, 'ensemble_vs_constituent'),
        _rec('External_Thermo_12sets', t, 'cluster_x_seed', n_cl, n_th, 'ESM-MSR + Mutate Everything', E, M, 'Mutate Everything', M, M, 'ensemble_vs_constituent'),
        # Single-model Func-3 checks
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ESM-MSR', E, E, 'ProSST', P, P, 'single_vs_single'),
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ESM-MSR σ=0.5', E5, E5, 'ProSST', P, P, 'single_vs_single'),
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ESM-MSR', E, E, 'ESM3-small-open', E3, E3, 'single_vs_single'),
        _rec('PGym_Func3', f3, 'category_stratified_uniprot_x_seed', n_fu, n_fa, 'ESM-MSR σ=0.5', E5, E5, 'ESM3-small-open', E3, E3, 'single_vs_single'),
    ]
    df = pd.DataFrame(rows)
    out_csv = SUPP_PVAL_DIR / '_pareto_3obj_thermo_dom_func3_pvalues.csv'
    SUPP_PVAL_DIR.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(df, out_csv, index=False)

    ann = (
        'Statistical Annotation: _pareto_3obj_thermo_dom_func3_pvalues.csv\n'
        '=================================================================\n'
        'Paired bootstrap comparisons (B = 10,000) directly from the 3-objective Pareto bundle\n'
        '(pareto_3obj_thermo_dom_func3_bundle_valsd_ext12_B10000.pkl) covering:\n'
        '  - External_Thermo_12sets: 12 experimental ddG datasets (n = 10,123 unique variants, 444 clusters; cluster x seed).\n'
        '  - Domainome: 436 unseen domains (n = 451,569 uncensored singles; domain x seed).\n'
        '  - PGym_Func3: 121 unseen functional ProteinGym assays (107 (UniProt_ID, Selection Type) units: Activity [38], Binding [13], Org. fitness [70]; category-stratified unit x seed).\n'
        'All 50/50 pairwise ensembles use Val-SD standardization calibrated on Homology-Restricted MegaScale-val.\n'
    )
    atomic_write_text(SUPP_PVAL_DIR / '_pareto_3obj_thermo_dom_func3_pvalues_annotation.txt', ann)
    return out_csv


def _thermo_paired_chunk(args):
    P_dict, yv, inv, n_cl, b_count, seed = args
    rng = np.random.default_rng(seed)
    keys = list(P_dict.keys())
    out = {k: np.empty(b_count, dtype=np.float64) for k in keys}
    empty_ry = np.empty(0, dtype=np.float64)
    for b in range(b_count):
        cw = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl))
        w = cw[inv].astype(np.float64)
        for k in keys:
            P = P_dict[k]
            ns = P.shape[0]
            if ns == 1:
                out[k][b] = _weighted_spearman_fast(P[0], empty_ry, yv, w)
            else:
                sw = rng.multinomial(ns, np.full(ns, 1.0 / ns))
                acc = 0.0
                for s in range(ns):
                    if sw[s] > 0:
                        acc += sw[s] * _weighted_spearman_fast(P[s], empty_ry, yv, w)
                out[k][b] = acc / ns
    return out


def export_esmc_pvalues(B: int = 10000, workers: int = 7) -> Path:
    """Paired B=10,000 bootstrap comparison of ESMC-600M & ESMC-600M-MSR (sigma=0.5, 1.0) vs transfer baselines & ESM-MSR."""
    # --- 1. External 12-set Thermostability ---
    from pareto_thermo_vs_nonstab_pgym import _extract_model_seeds
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}

    # Build canonical variant index matching pareto_thermo_vs_nonstab_pgym
    comp_map = {
        'ESM-MSR': 'ESM-MSR',
        'ESM-MSR σ=0.5': 'ESM-MSR σ=0.5',
        'Mutate Everything': 'MutateEverything',
        'ThermoMPNN': 'ThermoMPNN',
        'SPURS': 'SPURS',
        'ESM3-small-open': 'ESM3-small-open',
        'ProSST': 'ProSST',
    }
    ext_dfs: dict[str, list[pd.DataFrame]] = {}

    # Load comparators via canonical _extract_model_seeds
    for disp, mkey in comp_map.items():
        per_ds_arrs = {}
        n_seeds = 1
        for ds in EXT12_DDG:
            fr = frames[ds]
            so = True if mkey == 'ProSST' else (ds not in MULTI_THERMO_SETS)
            arr = _extract_model_seeds(fr, mkey, singles_only=so, tobit_msr=False)
            per_ds_arrs[ds] = arr
            n_seeds = max(n_seeds, arr.shape[0])
        s_dfs = []
        for si in range(n_seeds):
            parts = []
            for ds in EXT12_DDG:
                fr = frames[ds]
                sp = fr.spine
                use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
                arr = per_ds_arrs[ds]
                p_arr = arr[min(si, arr.shape[0] - 1), use]
                cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
                parts.append(pd.DataFrame({
                    'id': cid,
                    'cluster': sp['cluster'].astype(str).to_numpy()[use],
                    'y': sp['y'].to_numpy(np.float64)[use],
                    'p': np.asarray(p_arr, dtype=np.float64),
                }))
            s_dfs.append(pd.concat(parts, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean')))
        ext_dfs[disp] = s_dfs

    # Load ESMC-600M zero-shot
    zs_dir = MSR_ROOT / 'esm3_zeroshot_catalog' / 'esmc-600m-true-zs' / 'independent'
    parts_zs = []
    for ds in EXT12_DDG:
        sp = frames[ds].spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
        dfp = pd.read_csv(zs_dir / 'external' / f'{ds}.csv', usecols=['id', 'wt_lora_pred', 'combined_pred'], low_memory=False)
        mp_wt = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(np.float64)))
        mp_cb = dict(zip(dfp['id'].astype(str), dfp['combined_pred'].to_numpy(np.float64)))
        ids = sp['id'].astype(str).to_numpy()[use]
        cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
        parts_zs.append(pd.DataFrame({
            'id': cid,
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'y': sp['y'].to_numpy(np.float64)[use],
            'p': [(mp_cb if ds in MULTI_THERMO_SETS else mp_wt).get(k, np.nan) for k in ids],
        }))
    ext_dfs['ESMC-600M'] = [pd.concat(parts_zs, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean'))]

    # Load ESMC-MSR sigma = 0.5 and 1.0 (seeds 1-3)
    for sg, label in (('0.5', 'ESMC-600M-MSR σ=0.5'), ('1.0', 'ESMC-600M-MSR')):
        s_dfs = []
        for s in (1, 2, 3):
            parts = []
            for ds in EXT12_DDG:
                sp = frames[ds].spine
                use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
                base = resolve_bench_family_dir(runner_folder(ds), 'FINAL_p0_esmc600m', s)
                fp = sorted(base.glob(f'best.ckpt_sigma{sg}_*predictions*.csv'))[0]
                dfp = pd.read_csv(fp, usecols=['id', 'wt_lora_pred', 'combined_pred'], low_memory=False)
                mp_wt = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(np.float64)))
                mp_cb = dict(zip(dfp['id'].astype(str), dfp['combined_pred'].to_numpy(np.float64)))
                ids = sp['id'].astype(str).to_numpy()[use]
                cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
                parts.append(pd.DataFrame({
                    'id': cid,
                    'cluster': sp['cluster'].astype(str).to_numpy()[use],
                    'y': sp['y'].to_numpy(np.float64)[use],
                    'p': [(mp_cb if ds in MULTI_THERMO_SETS else mp_wt).get(k, np.nan) for k in ids],
                }))
            s_dfs.append(pd.concat(parts, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean')))
        ext_dfs[label] = s_dfs

    ref_idx = ext_dfs['ESM-MSR'][0].index
    y_ext = ext_dfs['ESM-MSR'][0]['y'].to_numpy(np.float64)
    cl_ext = ext_dfs['ESM-MSR'][0]['cluster'].to_numpy()
    P_ext = {k: np.vstack([d.reindex(ref_idx)['p'].to_numpy(np.float64) for d in lst]) for k, lst in ext_dfs.items()}
    ok = np.isfinite(y_ext)
    for P in P_ext.values():
        ok &= np.all(np.isfinite(P), axis=0)
    yv = y_ext[ok]
    _, inv = np.unique(cl_ext[ok], return_inverse=True)
    n_cl = int(inv.max()) + 1
    P_ok = {k: P[:, ok] for k, P in P_ext.items()}

    pt_ext = {k: float(np.mean([_safe_rho(P_ok[k][s], yv, min_n=5) for s in range(P_ok[k].shape[0])])) for k in P_ok}
    sd_ext = {k: (float(np.std([_safe_rho(P_ok[k][s], yv, min_n=5) for s in range(P_ok[k].shape[0])], ddof=1)) if P_ok[k].shape[0] > 1 else np.nan) for k in P_ok}

    chunks = [B // workers + (1 if i < B % workers else 0) for i in range(workers)]
    tasks = [(P_ok, yv, inv, n_cl, c, 9001 + i) for i, c in enumerate(chunks) if c > 0]
    with mp.Pool(processes=len(tasks)) as pool:
        res_chunks = pool.map(_thermo_paired_chunk, tasks)
    boot_ext = {k: np.concatenate([rc[k] for rc in res_chunks]) for k in P_ok}

    # --- 2. ProteinGym Non-Stability (139) & Func-3 (121) ---
    with open(CACHE_DIR / 'per_unit_proteingym_valsd_prosst_wt.pkl', 'rb') as f:
        pg_pu = pickle.load(f)

    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ns_ref = ref176[ref176['category'].isin(NONSTAB_CATS)].copy()
    ns_dms_list = list(ns_ref.index)
    ns_unips = ns_ref['uniprot'].astype(str).to_numpy()
    ns_cats = ns_ref['category'].astype(str).to_numpy()

    # Build exact assay-level (S, 176) matrices in pg_pu['dms_ids'] order, then collapse to (cat, uniprot) units
    dms_ids_176 = list(pg_pu['dms_ids'])
    pu_models = list(pg_pu['models'])

    def _eval_pg_dir_176(wt_dir: Path, comb_dir: Path | None = None) -> np.ndarray:
        arr = np.full(len(dms_ids_176), np.nan, dtype=np.float64)
        for i, dms in enumerate(dms_ids_176):
            fp = wt_dir / f'{dms}.csv'
            if not fp.exists():
                continue
            d_wt = pd.read_csv(fp, usecols=['DMS_score', 'wt_lora_pred'])
            r = _safe_rho(d_wt['wt_lora_pred'].to_numpy(np.float64), d_wt['DMS_score'].to_numpy(np.float64), min_n=3)
            if comb_dir is not None and (comb_dir / f'{dms}.csv').exists():
                d_cb = pd.read_csv(comb_dir / f'{dms}.csv', usecols=['DMS_score', 'combined_pred'])
                rc = _safe_rho(d_cb['combined_pred'].to_numpy(np.float64), d_cb['DMS_score'].to_numpy(np.float64), min_n=3)
                if np.isfinite(rc):
                    r = rc
            arr[i] = r
        return arr

    pg_assay_raw: dict[str, np.ndarray] = {}
    for disp, mkey in comp_map.items():
        if mkey in pu_models:
            mi = pu_models.index(mkey)
            # per_assay[(mi, mi)] has shape (176, S) -> transpose to (S, 176)
            pg_assay_raw[disp] = np.asarray(pg_pu['per_assay'][(mi, mi)], dtype=np.float64).T

    pg_assay_raw['ESMC-600M'] = _eval_pg_dir_176(zs_dir / 'proteingym_wt', None)[None, :]
    for sg, label in (('0.5', 'ESMC-600M-MSR σ=0.5'), ('1.0', 'ESMC-600M-MSR')):
        wt_base = resolve_family_dir(MSR_ROOT / ('final_pgym_wt' if sg == '1.0' else f'final_pgym_wt_sigma{sg}'), 'FINAL_p0_esmc600m')
        cb_base = resolve_family_dir(MSR_ROOT / ('final_pgym_comb' if sg == '1.0' else f'final_pgym_comb_sigma{sg}'), 'FINAL_p0_esmc600m')
        rows_s = []
        for s in (1, 2, 3):
            cb_d = cb_base / f's{s}'
            rows_s.append(_eval_pg_dir_176(wt_base / f's{s}', cb_d if cb_d.exists() else None))
        pg_assay_raw[label] = np.vstack(rows_s)

    ref_aligned = ref176.reindex(dms_ids_176)
    cats_176 = ref_aligned['category'].astype(str).to_numpy()
    unips_176 = ref_aligned['uniprot'].astype(str).to_numpy()

    # Collapse (S, 176) to unique (cat, uniprot) units across NONSTAB_CATS
    pu_units: list[tuple[str, str]] = []
    unit_assay_indices: list[np.ndarray] = []
    for c_nm in NONSTAB_CATS:
        mask = np.flatnonzero(cats_176 == c_nm)
        u_df = pd.DataFrame({'u': unips_176[mask], 'idx': mask})
        for u_id, sub in u_df.groupby('u', sort=False):
            pu_units.append((c_nm, str(u_id)))
            unit_assay_indices.append(sub['idx'].to_numpy())

    U_tot = len(pu_units)
    pg_mat: dict[str, np.ndarray] = {}
    for label, arr_s in pg_assay_raw.items():
        S = arr_s.shape[0]
        um = np.full((S, U_tot), np.nan, dtype=np.float64)
        for ui, idxs in enumerate(unit_assay_indices):
            um[:, ui] = np.nanmean(arr_s[:, idxs], axis=1)
        pg_mat[label] = um

    # If pg_mat comparators came from 1D (U,), verify shape (S, U)
    for k in list(pg_mat.keys()):
        if pg_mat[k].ndim == 1:
            pg_mat[k] = pg_mat[k][None, :]

    def _boot_pg_paired(cats_sub: tuple[str, ...], seed: int) -> tuple[dict[str, float], dict[str, float], dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        cat_idx = {c: np.array([i for i, (cc, _) in enumerate(pu_units) if cc == c], dtype=int) for c in cats_sub}
        pts, sds, boots = {}, {}, {k: np.zeros(B, dtype=np.float64) for k in pg_mat}
        for k, mat in pg_mat.items():
            # Per-seed macro average
            per_s = np.mean([np.nanmean(mat[:, cat_idx[c]], axis=1) for c in cats_sub], axis=0)
            pts[k] = float(np.mean(per_s))
            sds[k] = float(np.std(per_s, ddof=1)) if len(per_s) > 1 else np.nan
        # Draw category-stratified unit weights identically for all models
        u_weights = {c: rng.multinomial(len(cat_idx[c]), np.full(len(cat_idx[c]), 1.0 / len(cat_idx[c])), size=B).astype(np.float64) for c in cats_sub}
        # Draw per-model seed weights independently per architecture
        for k, mat in pg_mat.items():
            ns = mat.shape[0]
            sw = (rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / ns) if ns > 1 else np.ones((B, 1))
            acc = np.zeros(B, dtype=np.float64)
            for c in cats_sub:
                sub_m = mat[:, cat_idx[c]]  # (S, U_c)
                # (B, U_c) seed-weighted unit values
                u_s = sw @ sub_m
                uw = u_weights[c]
                acc += np.sum(uw * u_s, axis=1) / uw.sum(axis=1)
            boots[k] = acc / len(cats_sub)
        return pts, sds, boots

    pt_ns, sd_ns, boot_ns = _boot_pg_paired(NONSTAB_CATS, seed=9101)
    pt_f3, sd_f3, boot_f3 = _boot_pg_paired(FUNC3_CATS, seed=9201)

    # --- 3. Domainome (436 held-out domains) ---
    with open(CACHE_DIR / 'per_unit_domainome_valsd.pkl', 'rb') as f:
        dm_pu = pickle.load(f)
    dm_models = list(dm_pu['models'])
    dom_mat: dict[str, np.ndarray] = {}
    for disp, mkey in comp_map.items():
        if mkey in dm_models:
            mi = dm_models.index(mkey)
            # per_unit[(mi, mi)] has shape (436, S) -> transpose to (S, 436)
            dom_mat[disp] = np.asarray(dm_pu['per_unit'][(mi, mi)], dtype=np.float64).T

    # Load ESMC Domainome per-domain Spearman rho in EXACT same group order as compute_domainome_clean8
    fr_dom = load_frame('domainome', heldout=True)
    sp_d = fr_dom.spine
    use_d = sp_d['use'].to_numpy(bool) & np.isfinite(sp_d['y'].to_numpy(np.float64))
    y_dom_all = sp_d['y'].to_numpy(np.float64)[use_d]
    id_dom_all = sp_d['id'].astype(str).to_numpy()[use_d]
    grps_u = sp_d['group'].astype(str).to_numpy()[use_d]
    df_g = pd.DataFrame({'g': grps_u, 'i': np.arange(len(grps_u))})
    grp_slices = [sub['i'].to_numpy() for _, sub in df_g.groupby('g', sort=False) if len(sub) >= 3]
    assert len(grp_slices) == int(dm_pu['nd']), f'Domainome slice count mismatch: {len(grp_slices)} vs {dm_pu["nd"]}'
    n_dm = len(grp_slices)

    def _dom_vec_from_csv(fp: Path) -> np.ndarray:
        dfp = pd.read_csv(fp, usecols=['id', 'wt_lora_pred'], low_memory=False)
        mp_p = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(np.float64)))
        p_all = np.array([mp_p.get(k, np.nan) for k in id_dom_all], dtype=np.float64)
        out_v = np.full(n_dm, np.nan, dtype=np.float64)
        for i, ix in enumerate(grp_slices):
            out_v[i] = _safe_rho(p_all[ix], y_dom_all[ix], min_n=3)
        return out_v

    dom_mat['ESMC-600M'] = _dom_vec_from_csv(zs_dir / 'domainome' / 'domainome.csv')[None, :]
    for sg, label in (('0.5', 'ESMC-600M-MSR σ=0.5'), ('1.0', 'ESMC-600M-MSR')):
        s_rows = []
        for s in (1, 2, 3):
            base = resolve_bench_family_dir('domainome', 'FINAL_p0_esmc600m', s)
            fp = sorted(base.glob(f'best.ckpt_sigma{sg}_*predictions*.csv'))[0]
            s_rows.append(_dom_vec_from_csv(fp))
        dom_mat[label] = np.vstack(s_rows)

    for k in list(dom_mat.keys()):
        if dom_mat[k].ndim == 1:
            dom_mat[k] = dom_mat[k][None, :]

    rng_d = np.random.default_rng(9301)
    dw = rng_d.multinomial(n_dm, np.full(n_dm, 1.0 / n_dm), size=B).astype(np.float64)
    pt_dm, sd_dm, boot_dm = {}, {}, {}
    for k, mat in dom_mat.items():
        per_s = np.nanmean(mat, axis=1)
        pt_dm[k] = float(np.mean(per_s))
        sd_dm[k] = float(np.std(per_s, ddof=1)) if len(per_s) > 1 else np.nan
        ns = mat.shape[0]
        sw = (rng_d.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / ns) if ns > 1 else np.ones((B, 1))
        u_s = sw @ mat
        boot_dm[k] = np.sum(dw * u_s, axis=1) / n_dm

    # Assemble tidy CSV table
    axes_spec = [
        ('External_Thermo_12sets', 'cluster_x_seed', n_cl, int(ok.sum()), pt_ext, sd_ext, boot_ext),
        ('NonStab_PGym_4cat_macro', 'category_stratified_uniprot_x_seed', len(pu_units), len(ns_dms_list), pt_ns, sd_ns, boot_ns),
        ('PGym_Func3_3cat_macro', 'category_stratified_uniprot_x_seed', sum(1 for c, _ in pu_units if c in FUNC3_CATS), int(np.isin(ns_cats, FUNC3_CATS).sum()), pt_f3, sd_f3, boot_f3),
        ('Domainome_436_domains', 'domain_x_seed', n_dm, int(use_d.sum()), pt_dm, sd_dm, boot_dm),
    ]
    rows = []
    transfer_comps = ('Mutate Everything', 'ThermoMPNN', 'SPURS')
    all_comps = ('ESMC-600M', 'Mutate Everything', 'ThermoMPNN', 'SPURS', 'ESM-MSR', 'ESM-MSR σ=0.5')

    for ax_name, unit_lbl, n_u, n_v, pts, sds, boots in axes_spec:
        # Single-model summary rows (with 95% CI)
        for m in ('ESMC-600M', 'ESMC-600M-MSR σ=0.5', 'ESMC-600M-MSR'):
            lo, hi = np.percentile(boots[m], [2.5, 97.5])
            rows.append(dict(
                benchmark='ESMC_Pareto_Generalization',
                axis=ax_name,
                resampling_unit=unit_lbl,
                test_type='single_model_ci',
                model_a=m,
                model_b='',
                hypothesis=f'Point estimate and 95% bootstrap CI for {m} on {ax_name}',
                n_units=n_u,
                n_variants_or_assays=n_v,
                value_a=pts[m],
                value_b=np.nan,
                seed_sd_a=sds[m],
                seed_sd_b=np.nan,
                delta=np.nan,
                ci95_lo=float(lo),
                ci95_hi=float(hi),
                se_boot=float(np.std(boots[m], ddof=1)),
                B=B,
                n_boot_fail=0,
                p_one_sided_uncorrected=np.nan,
                p_two_sided_uncorrected=np.nan,
                notes='Seeds 1-3 averaged for ESMC-600M-MSR; single run for ESMC-600M independent-masked true zero-shot.',
            ))
        # Pairwise rows for ESMC-600M-MSR (sigma=1.0) and ESMC-600M-MSR (sigma=0.5)
        for m in ('ESMC-600M-MSR', 'ESMC-600M-MSR σ=0.5'):
            tr_p1s = []
            for comp in all_comps:
                st = _paired_stats(boots[m], boots[comp], pts[m], pts[comp])
                rows.append(dict(
                    benchmark='ESMC_Pareto_Generalization',
                    axis=ax_name,
                    resampling_unit=unit_lbl,
                    test_type='pairwise',
                    model_a=m,
                    model_b=comp,
                    hypothesis=f'H1 (one-sided): {m} > {comp}; H1 (two-sided): {m} != {comp}',
                    n_units=n_u,
                    n_variants_or_assays=n_v,
                    seed_sd_a=sds[m],
                    seed_sd_b=sds[comp],
                    **st,
                    notes='',
                ))
                if comp in transfer_comps:
                    tr_p1s.append((comp, st))
            # Transfer-only IUT (vs Mutate Everything, ThermoMPNN, SPURS)
            worst_comp, worst_st = max(tr_p1s, key=lambda kv: kv[1]['p_one_sided_uncorrected'])
            rows.append(dict(
                benchmark='ESMC_Pareto_Generalization',
                axis=ax_name,
                resampling_unit=unit_lbl,
                test_type='iut_vs_transfer_baselines',
                model_a=m,
                model_b=f'ALL 3 transfer baselines (worst-case: {worst_comp})',
                hypothesis=f'H1 (IUT, one-sided): {m} beats Mutate Everything, ThermoMPNN, and SPURS simultaneously',
                n_units=n_u,
                n_variants_or_assays=n_v,
                seed_sd_a=sds[m],
                seed_sd_b=sds[worst_comp],
                **worst_st,
                notes=f'Berger (1982) IUT over 3 transfer baselines (binding: {worst_comp}).',
            ))

    df = pd.DataFrame(rows)
    out_csv = SUPP_PVAL_DIR / '_esmc_pareto_pvalues.csv'
    atomic_to_csv(df, out_csv, index=False)

    ann = (
        'Statistical Annotation: _esmc_pareto_pvalues.csv\n'
        '=================================================\n'
        'Exact paired nonparametric bootstrap tests (B = 10,000) for sequence-only ESMC-600M\n'
        '(independent-masked true zero-shot) and ESMC-600M-MSR (sigma = 0.5 and sigma = 1.0, seeds 1-3)\n'
        'compared against ESMC-600M, MegaScale transfer baselines (Mutate Everything, ThermoMPNN, SPURS),\n'
        'and ESM-MSR across four benchmarks:\n'
        '  - External_Thermo_12sets (n = 10,123 unique variants, 444 clusters; cluster x seed).\n'
        '  - NonStab_PGym_4cat_macro (139 non-stability ProteinGym assays, 125 units; category-stratified unit x seed).\n'
        '  - PGym_Func3_3cat_macro (121 functional ProteinGym assays, 107 units; category-stratified unit x seed).\n'
        '  - Domainome_436_domains (436 unseen domains, n = 451,569 uncensored singles; domain x seed).\n'
    )
    atomic_write_text(SUPP_PVAL_DIR / '_esmc_pareto_pvalues_annotation.txt', ann)
    return out_csv


def main() -> None:
    p1 = export_3obj_pvalues()
    print('Wrote:', p1)
    p2 = export_esmc_pvalues(B=10000, workers=7)
    print('Wrote:', p2)


if __name__ == '__main__':
    main()

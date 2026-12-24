#!/usr/bin/env python3
"""Build Extended Data Fig. 3 (`00_extended_data_figs/extended_data_fig3.{png,pdf}`):
Overlay of all completed active 3-seed Homology-Restricted ESM-MSR ablations onto the Main Figure 3d
External Thermostability vs. Non-Stability ProteinGym Pareto frontier.

  - X-axis: External thermostability pooled & deduplicated Spearman's ρ across all 12 experimental
    ΔΔG sets (n = 10,123 unique mutations across 444 protein clusters; deployed singles-on-singles,
    doubles-on-multi readout matching Main Fig. 3d).
  - Y-axis: Non-stability ProteinGym 4-category macro-average Spearman's ρ across 139 unseen assays
    (125 unique (UniProt, category) units: Expression [18], Activity [38], Binding [13], Organismal
    fitness [70]; WT-view across all ablations and reference ESM-MSR for apples-to-apples comparison).
  - Panel a: Full Main Figure 3d Pareto frontier context showing the large architectural collapses
    (frozen ESM3 + antisym. MLP, frozen ESM3 + MLP, MLP readout head) alongside clean baselines.
  - Panel b: Zoomed ESM-MSR neighborhood with shaded upper-right dominance quadrant and paired
    [cluster/unit x seed] bootstrap significance badges (*x, *y, *xy for two-sided p < 0.05 weaker).

Usage:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/build_ablation_pareto_fig3d.py --B 1000
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/build_ablation_pareto_fig3d.py --B 1000 --from-cache
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT / 'analysis' / 'scripts'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import final_runs as FR
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import (
    CACHE,
    EXTENDED_DATA_FIGS_DIR,
    FINAL_PGYM_WT,
    MSR_ROOT,
    P0,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    results_dir,
    runner_folder,
)
from msr_analysis.proteingym import pgym_reference
from pairwise_ensemble_heatmap import (
    EXT12_DDG,
    MULTI_THERMO_SETS,
    SEEDS,
    _safe_rho,
    _weighted_spearman_fast,
    canonical_thermo_id,
)

NONSTAB_CATS = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')

GROUP_COLOR = {
    'architecture': '#8e44ad',  # purple
    'masking': '#d35400',       # burnt orange
    'input': '#16a085',         # teal
    'loss': '#2980b9',          # steel blue
    'data': '#7f8c8d',          # slate
}

GROUP_MARKER = {
    'architecture': 'o',
    'masking': '^',
    'input': 'D',
    'loss': 'P',
    'data': 'v',
}

_BOOT_STATE: dict = {}


ESMC_ZS_DIR = MSR_ROOT / 'esm3_zeroshot_catalog' / 'esmc-600m-true-zs' / 'independent'


def _load_esmc_zeroshot_point() -> tuple[float, float] | None:
    """Compute (or load cached) independent-masked true zero-shot ESMC-600M on EXT12 and Non-Stab PGym."""
    if not ESMC_ZS_DIR.exists():
        return None
    pt_cache = CACHE / 'esmc_zeroshot_pareto_pt.pkl'
    if pt_cache.exists():
        with open(pt_cache, 'rb') as fh:
            pt = pickle.load(fh)
        return float(pt['x']), float(pt['y'])

    parts = []
    for ds in EXT12_DDG:
        sp = load_frame(ds, heldout=True).spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
        ids_use = sp['id'].astype(str).to_numpy(dtype=object)[use]
        fp = ESMC_ZS_DIR / 'external' / f'{ds}.csv'
        dfp = pd.read_csv(fp, usecols=['id', 'wt_lora_pred', 'combined_pred'], low_memory=False)
        col = 'combined_pred' if ds in MULTI_THERMO_SETS else 'wt_lora_pred'
        v = _align_series(ids_use, dfp['id'].astype(str).to_numpy(dtype=object), dfp[col].to_numpy(np.float64))
        parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'y': sp['y'].to_numpy(np.float64)[use],
            'pred': v,
        }))
    dedup = pd.concat(parts, ignore_index=True).groupby('id', sort=False).mean().reset_index()
    x_zs = _safe_rho(dedup['pred'].to_numpy(np.float64), dedup['y'].to_numpy(np.float64), min_n=5)

    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ns_ref = ref176[ref176['category'].isin(NONSTAB_CATS)].copy()
    rows = []
    for dms, row in ns_ref.iterrows():
        fp = ESMC_ZS_DIR / 'proteingym_wt' / f'{dms}.csv'
        if not fp.exists():
            continue
        d = pd.read_csv(fp, usecols=['DMS_score', 'wt_lora_pred'])
        r = _safe_rho(d['wt_lora_pred'].to_numpy(np.float64), d['DMS_score'].to_numpy(np.float64), min_n=3)
        if np.isfinite(r):
            rows.append((row['uniprot'], row['category'], r))
    rdf = pd.DataFrame(rows, columns=['uniprot', 'category', 'r'])
    u = rdf.groupby(['uniprot', 'category'], as_index=False)['r'].mean()
    y_zs = float(u.groupby('category')['r'].mean().mean())
    atomic_pickle_dump({'x': float(x_zs), 'y': float(y_zs)}, pt_cache)
    return float(x_zs), float(y_zs)


def _load_esmc_sigma_points() -> dict[str, tuple[float, float]]:
    """Compute (or load cached) ESMC-600M zero-shot (indep.), sigma=0 (unmasked), and sigma=0.5 (3-seed) points."""
    out: dict[str, tuple[float, float]] = {}
    zs = _load_esmc_zeroshot_point()
    if zs is not None:
        out['zs'] = zs

    pt_cache = CACHE / 'esmc_sigma_traj_pts.pkl'
    cached: dict[str, tuple[float, float]] = {}
    if pt_cache.exists():
        with open(pt_cache, 'rb') as fh:
            cached = dict(pickle.load(fh))

    specs = [('s05', '0.5', (1, 2, 3)), ('s0', '0.0', (1,))]
    need = [(k, sg, sds) for k, sg, sds in specs if k not in cached]
    if need:
        frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}
        ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
        ns_ref = ref176[ref176['category'].isin(NONSTAB_CATS)].copy()
        for k, sg, sds in need:
            pg_base = MSR_ROOT / f'final_pgym_wt_sigma{sg}' / 'FINAL_p0_esmc600m'
            # Verify all EXT12 and PGym files exist before caching
            ext_ok = all(
                (P0 / runner_folder(ds) / 'final_checkpoints' / 'FINAL_p0_esmc600m' / f's{s}' / f'best.ckpt_sigma{sg}_unmasked_predictions.csv').exists()
                for ds in EXT12_DDG for s in sds
            )
            pg_ok = all((pg_base / f's{s}').exists() and len(list((pg_base / f's{s}').glob('*.csv'))) >= 217 for s in sds)
            if not (ext_ok and pg_ok):
                continue
            parts = []
            for ds in EXT12_DDG:
                sp = frames[ds].spine
                use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
                ids_use = sp['id'].astype(str).to_numpy(dtype=object)[use]
                row_d: dict[str, object] = {
                    'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
                    'y': sp['y'].to_numpy(np.float64)[use],
                }
                col = 'combined_pred' if ds in MULTI_THERMO_SETS else 'wt_lora_pred'
                for s in sds:
                    fp = P0 / runner_folder(ds) / 'final_checkpoints' / 'FINAL_p0_esmc600m' / f's{s}' / f'best.ckpt_sigma{sg}_unmasked_predictions.csv'
                    dfp = pd.read_csv(fp, usecols=['id', 'wt_lora_pred', 'combined_pred'], low_memory=False)
                    row_d[f's{s}'] = _align_series(ids_use, dfp['id'].astype(str).to_numpy(dtype=object), dfp[col].to_numpy(np.float64))
                parts.append(pd.DataFrame(row_d))
            dedup = pd.concat(parts, ignore_index=True).groupby('id', sort=False).mean().reset_index()
            x_v = float(np.mean([_safe_rho(dedup[f's{s}'].to_numpy(np.float64), dedup['y'].to_numpy(np.float64), min_n=5) for s in sds]))

            ys = []
            for s in sds:
                rows = []
                for dms, row in ns_ref.iterrows():
                    fp = pg_base / f's{s}' / f'{dms}.csv'
                    if not fp.exists():
                        continue
                    d = pd.read_csv(fp, usecols=['DMS_score', 'wt_lora_pred'])
                    r = _safe_rho(d['wt_lora_pred'].to_numpy(np.float64), d['DMS_score'].to_numpy(np.float64), min_n=3)
                    if np.isfinite(r):
                        rows.append((row['uniprot'], row['category'], r))
                rdf = pd.DataFrame(rows, columns=['uniprot', 'category', 'r'])
                u = rdf.groupby(['uniprot', 'category'], as_index=False)['r'].mean()
                ys.append(float(u.groupby('category')['r'].mean().mean()))
            y_v = float(np.mean(ys))
            cached[k] = (x_v, y_v)
        if cached:
            atomic_pickle_dump(cached, pt_cache)

    out.update(cached)
    return out


def _load_esmc_pareto_trajectories(p_dir: Path | None = None) -> dict[str, dict[str, tuple[float, float]]]:
    """Load exact WT-view Non-Stab PGym vs. deployed EXT12 trajectories for ESMC-600M and ESMC-6B.

    Prefers ``esmc_sigma_pareto_cache.pkl`` (matching Main Fig. 3d; ``thermo`` and ``nonstab_add``
    match ``x_dep`` and ``y_pg`` to 5 decimals), falling back to the legacy ESMC-600M loaders.
    """
    trajs: dict[str, dict[str, tuple[float, float]]] = {}
    cand_dirs = [d for d in (
        p_dir,
        results_dir('99_misc/pareto_thermo_nonstab', create=False),
        _REPO_ROOT / 'analysis/results/99_misc/pareto_thermo_nonstab',
        MSR_ROOT / 'analysis/results/99_misc/pareto_thermo_nonstab',
        MSR_ROOT / 'external_results/99_misc/pareto_thermo_nonstab',
    ) if d is not None]
    cache_p = next((d / 'esmc_sigma_pareto_cache.pkl' for d in cand_dirs if (d / 'esmc_sigma_pareto_cache.pkl').exists()), None)
    if cache_p is not None:
        with open(cache_p, 'rb') as fh:
            ec = pickle.load(fh)
        for fam_key, zs_k, s05_k in (
            ('esmc600m', 'ESMC-600M', 'ESMC-600M-MSR σ=0.5'),
            ('esmc6b', 'ESMC-6B', 'ESMC-6B-MSR σ=0.5'),
        ):
            sub: dict[str, tuple[float, float]] = {}
            if zs_k in ec:
                sub['zs'] = (float(ec[zs_k]['thermo']), float(ec[zs_k]['nonstab_add']))
            if s05_k in ec:
                sub['s05'] = (float(ec[s05_k]['thermo']), float(ec[s05_k]['nonstab_add']))
            if sub:
                trajs[fam_key] = sub
    if 'esmc600m' not in trajs:
        legacy = _load_esmc_sigma_points()
        if legacy:
            trajs['esmc600m'] = legacy
    return trajs


def _find_bench_csv(ds: str, fam: str, seed: int) -> Path:
    base = P0 / runner_folder(ds) / 'final_checkpoints' / fam / f's{seed}'
    for pat in (
        'best.ckpt_sigma1.0_unmasked_predictions.csv',
        'best.ckpt_sigma1.0_skip_reverse_unmasked_predictions.csv',
        'best.ckpt_sigma1.0_independent_predictions.csv',
        'best.ckpt_sigma1.0_skip_reverse_independent_predictions.csv',
        'best.ckpt_sigma1.0_marginal_predictions.csv',
        'best.ckpt_sigma1.0_skip_reverse_marginal_predictions.csv',
        '*predictions*.csv',
    ):
        hits = sorted(base.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f'No prediction CSV for {fam} s{seed} on {ds} in {base}')


EXTRA_FAMILIES: dict[str, dict[str, str]] = {
    'FINAL_p0_esmc600m': {
        'short': 'ESM-C 600M backbone',
        'group': 'architecture',
        'change': 'backbone esm3_sm_open_v0 -> esmc_600m (sequence-only)',
    },
}


def _family_meta(fam: str) -> dict[str, str]:
    if fam in FR.FAMILIES:
        return FR.FAMILIES[fam]
    return EXTRA_FAMILIES[fam]


def _available_seeds(fam: str) -> tuple[int, ...]:
    ok = []
    for sd in SEEDS:
        ext_ok = all(
            (P0 / runner_folder(ds) / 'final_checkpoints' / fam / f's{sd}').exists()
            and bool(list((P0 / runner_folder(ds) / 'final_checkpoints' / fam / f's{sd}').glob('*predictions*.csv')))
            for ds in EXT12_DDG
        )
        d_pg = FINAL_PGYM_WT / fam / f's{sd}'
        pg_ok = d_pg.exists() and len(list(d_pg.glob('*.csv'))) >= 210
        if ext_ok and pg_ok:
            ok.append(sd)
    return tuple(ok)


def _align_series(target_ids: np.ndarray, src_ids: np.ndarray, vals: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(vals, dtype=np.float64), index=pd.Index(src_ids, dtype=object))
    s = s[~s.index.duplicated(keep='first')]
    return s.reindex(pd.Index(target_ids, dtype=object)).to_numpy(dtype=np.float64)


def _load_ablation_ext12_preds(
    families: list[str],
    seeds_by_fam: dict[str, tuple[int, ...]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}
    meta_parts = []
    wt_parts: dict[tuple[str, int], list[np.ndarray]] = {
        (f, s): [] for f in families for s in seeds_by_fam[f]
    }
    dep_parts: dict[tuple[str, int], list[np.ndarray]] = {
        (f, s): [] for f in families for s in seeds_by_fam[f]
    }

    for ds in EXT12_DDG:
        fr = frames[ds]
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
        ids_use = sp['id'].astype(str).to_numpy(dtype=object)[use]
        is_multi = ds in MULTI_THERMO_SETS
        meta_parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'y': sp['y'].to_numpy(np.float64)[use],
        }))
        for fam in families:
            for sd in seeds_by_fam[fam]:
                fp = _find_bench_csv(ds, fam, sd)
                hdr = set(pd.read_csv(fp, nrows=0).columns)
                use_c = [c for c in ('id', 'wt_lora_pred', 'combined_pred', 'pred_ddG', 'pred') if c in hdr]
                dfp = pd.read_csv(fp, usecols=use_c, low_memory=False)
                src_ids = dfp['id'].astype(str).to_numpy(dtype=object)
                wt_col = 'wt_lora_pred' if 'wt_lora_pred' in dfp else ('pred_ddG' if 'pred_ddG' in dfp else 'pred')
                cb_col = 'combined_pred' if 'combined_pred' in dfp else wt_col
                use_comb = is_multi or (fam in FR.ALWAYS_COMB_FAMS)
                v_wt = _align_series(ids_use, src_ids, dfp[cb_col if fam in FR.ALWAYS_COMB_FAMS else wt_col].to_numpy(np.float64))
                v_dep = _align_series(ids_use, src_ids, dfp[cb_col].to_numpy(np.float64)) if use_comb else v_wt
                v_dep = np.where(np.isfinite(v_dep), v_dep, v_wt)
                wt_parts[(fam, sd)].append(v_wt)
                dep_parts[(fam, sd)].append(v_dep)

    meta_df = pd.concat(meta_parts, ignore_index=True)
    col_dict: dict[str, np.ndarray] = {}
    agg_spec: dict[str, tuple[str, str]] = {'cluster': ('cluster', 'first'), 'y': ('y', 'mean')}
    for fam in families:
        for sd in seeds_by_fam[fam]:
            cw = f'__wt__{fam}__s{sd}'
            cd = f'__dep__{fam}__s{sd}'
            col_dict[cw] = np.concatenate(wt_parts[(fam, sd)])
            col_dict[cd] = np.concatenate(dep_parts[(fam, sd)])
            agg_spec[cw] = (cw, 'mean')
            agg_spec[cd] = (cd, 'mean')

    full_df = pd.concat([meta_df, pd.DataFrame(col_dict)], axis=1)
    dedup = full_df.groupby('id', sort=False).agg(**agg_spec).reset_index()
    wt_mats = {
        fam: np.vstack([dedup[f'__wt__{fam}__s{sd}'].to_numpy(np.float64) for sd in seeds_by_fam[fam]])
        for fam in families
    }
    dep_mats = {
        fam: np.vstack([dedup[f'__dep__{fam}__s{sd}'].to_numpy(np.float64) for sd in seeds_by_fam[fam]])
        for fam in families
    }
    return dedup[['id', 'cluster', 'y']], wt_mats, dep_mats


def _pgym_fam_worker(args: tuple[str, tuple[int, ...], list[str]]) -> tuple[str, np.ndarray]:
    fam, seeds_f, dms_ids = args
    pred_col = 'combined_pred' if fam in FR.ALWAYS_COMB_FAMS else 'wt_lora_pred'
    mat = np.full((len(dms_ids), len(seeds_f)), np.nan, dtype=np.float64)
    for i, dms in enumerate(dms_ids):
        for j, sd in enumerate(seeds_f):
            fp = FINAL_PGYM_WT / fam / f's{sd}' / f'{dms}.csv'
            if not fp.exists():
                continue
            d = pd.read_csv(fp, usecols=['DMS_score', pred_col])
            mat[i, j] = _safe_rho(
                d[pred_col].to_numpy(np.float64),
                d['DMS_score'].to_numpy(np.float64),
                min_n=3,
            )
    return fam, mat


def _ext_boot_worker(b_idx: int) -> tuple[int, np.ndarray, np.ndarray]:
    y_ext = _BOOT_STATE['y_ext']
    w_b = _BOOT_STATE['row_w'][b_idx]
    families = _BOOT_STATE['families']
    wt_ext = _BOOT_STATE['wt_ext']
    dep_ext = _BOOT_STATE['dep_ext']
    seed_w_ext = _BOOT_STATE['seed_w_ext']

    pos = w_b > 0
    yp = y_ext[pos]
    wp = w_b[pos]
    ord_y = np.argsort(yp, kind='mergesort')
    sy = yp[ord_y]
    sw = wp[ord_y]
    n_p = len(sy)
    chg = np.empty(n_p, dtype=bool)
    chg[0] = True
    chg[1:] = sy[1:] != sy[:-1]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], n_p]
    csum = np.r_[0.0, np.cumsum(sw)]
    ry_p = np.empty(n_p, dtype=np.float64)
    ry_p[ord_y] = np.repeat(0.5 * (csum[starts] + csum[ends]), ends - starts)

    out_w = np.empty(len(families), dtype=np.float64)
    out_d = np.empty(len(families), dtype=np.float64)
    for fi, fam in enumerate(families):
        sw_f = seed_w_ext[fam][b_idx]
        ns = wt_ext[fam].shape[0]
        r_w = np.array([_weighted_spearman_fast(wt_ext[fam][s, pos], ry_p, yp, wp) for s in range(ns)])
        r_d = np.array([_weighted_spearman_fast(dep_ext[fam][s, pos], ry_p, yp, wp) for s in range(ns)])
        out_w[fi] = float(np.dot(sw_f, r_w))
        out_d[fi] = float(np.dot(sw_f, r_d))
    return b_idx, out_w, out_d


def compute_ablation_pareto_stats(B: int = 1000, workers: int = 12, refresh_raw: bool = False) -> pd.DataFrame:
    candidates = [k for k in FR.FAMILIES if '@' not in k and k != 'FINAL_p0_mega'] + [
        k for k in EXTRA_FAMILIES if k not in FR.FAMILIES
    ]
    seeds_by_fam: dict[str, tuple[int, ...]] = {}
    for k in candidates:
        sds = _available_seeds(k)
        if len(sds) == 3:
            seeds_by_fam[k] = sds
    families = list(seeds_by_fam.keys())

    raw_cache = CACHE / 'ablation_pareto_fig3d_raw.pkl'
    dedup_meta = wt_ext = dep_ext = ns_ref = pg_mats = None
    if raw_cache.exists() and not refresh_raw:
        with open(raw_cache, 'rb') as fh:
            raw = pickle.load(fh)
        cached_fams = set(raw.get('families', []))
        missing_fams = [
            f for f in families
            if (f not in cached_fams) or (raw['wt_ext'][f].shape[0] != len(seeds_by_fam[f]))
        ]
        if not missing_fams:
            print(f'[ablation_pareto] Loaded cached raw EXT12 + PGym arrays for {len(families)} families.')
            dedup_meta, wt_ext, dep_ext = raw['dedup_meta'], raw['wt_ext'], raw['dep_ext']
            ns_ref, pg_mats = raw['ns_ref'], raw['pg_mats']
        elif cached_fams:
            # Incremental append of new families (e.g. FINAL_p0_esmc600m) without re-reading existing 28!
            print(f'[ablation_pareto] Incrementally loading {len(missing_fams)} new families: {missing_fams}')
            dedup_meta, wt_ext, dep_ext = raw['dedup_meta'], dict(raw['wt_ext']), dict(raw['dep_ext'])
            ns_ref, pg_mats = raw['ns_ref'], dict(raw['pg_mats'])
            new_meta, new_wt, new_dep = _load_ablation_ext12_preds(missing_fams, seeds_by_fam)
            assert np.array_equal(dedup_meta['id'].to_numpy(), new_meta['id'].to_numpy())
            wt_ext.update(new_wt)
            dep_ext.update(new_dep)
            dms_ids = list(ns_ref.index)
            with ProcessPoolExecutor(max_workers=min(workers, len(missing_fams))) as ex:
                pg_mats.update(dict(ex.map(_pgym_fam_worker, [(f, seeds_by_fam[f], dms_ids) for f in missing_fams])))
            atomic_pickle_dump(
                dict(families=families, dedup_meta=dedup_meta, wt_ext=wt_ext, dep_ext=dep_ext, ns_ref=ns_ref, pg_mats=pg_mats),
                raw_cache,
            )

    if dedup_meta is None:
        print(f'[ablation_pareto] Loading EXT12 (12 sets, n=10,123) for {len(families)} active families...')
        dedup_meta, wt_ext, dep_ext = _load_ablation_ext12_preds(families, seeds_by_fam)
        ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
        ns_ref = ref176[ref176['category'].isin(NONSTAB_CATS)].copy()
        dms_ids = list(ns_ref.index)
        print(f'[ablation_pareto] Loading Non-Stability ProteinGym ({len(dms_ids)} assays) across {workers} workers...')
        with ProcessPoolExecutor(max_workers=min(workers, len(families))) as ex:
            pg_mats = dict(ex.map(_pgym_fam_worker, [(f, seeds_by_fam[f], dms_ids) for f in families]))
        atomic_pickle_dump(
            dict(families=families, dedup_meta=dedup_meta, wt_ext=wt_ext, dep_ext=dep_ext, ns_ref=ns_ref, pg_mats=pg_mats),
            raw_cache,
        )

    y_ext = dedup_meta['y'].to_numpy(np.float64)
    clusters = dedup_meta['cluster'].astype(str).to_numpy()
    u_cl, inv_cl = np.unique(clusters, return_inverse=True)
    n_cl = len(u_cl)
    n_var = len(y_ext)
    print(f'[ablation_pareto] Running paired [cluster/unit x seed] bootstrap (B={B}, EXT12 n={n_var:,}, {n_cl} clusters)...')

    # EXT12 joint [cluster x seed] bootstrap (parallelized)
    rng_ext = np.random.default_rng(42)
    cl_w = rng_ext.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B).astype(np.float64)
    row_w = cl_w[:, inv_cl]
    seed_w_ext = {
        fam: (
            rng_ext.multinomial(wt_ext[fam].shape[0], [1.0 / wt_ext[fam].shape[0]] * wt_ext[fam].shape[0], size=B).astype(np.float64)
            / wt_ext[fam].shape[0]
            if wt_ext[fam].shape[0] > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for fam in families
    }
    ext_wt_pt = {fam: float(np.mean([_safe_rho(wt_ext[fam][s], y_ext, min_n=5) for s in range(wt_ext[fam].shape[0])])) for fam in families}
    ext_dep_pt = {fam: float(np.mean([_safe_rho(dep_ext[fam][s], y_ext, min_n=5) for s in range(dep_ext[fam].shape[0])])) for fam in families}

    _BOOT_STATE.clear()
    _BOOT_STATE.update(y_ext=y_ext, row_w=row_w, families=families, wt_ext=wt_ext, dep_ext=dep_ext, seed_w_ext=seed_w_ext)
    ext_wt_mat = np.empty((B, len(families)), dtype=np.float64)
    ext_dep_mat = np.empty((B, len(families)), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for b_i, rw_v, rd_v in ex.map(_ext_boot_worker, range(B), chunksize=max(1, B // (workers * 4))):
            ext_wt_mat[b_i] = rw_v
            ext_dep_mat[b_i] = rd_v
    ext_wt_reps = {fam: ext_wt_mat[:, i] for i, fam in enumerate(families)}
    ext_dep_reps = {fam: ext_dep_mat[:, i] for i, fam in enumerate(families)}

    # Non-Stability ProteinGym joint [(UniProt, category) x seed] bootstrap
    cats = ns_ref['category'].astype(str).to_numpy()
    unips = ns_ref['uniprot'].astype(str).to_numpy()
    rng_pg = np.random.default_rng(142)
    cat_unit_slices: dict[str, list[np.ndarray]] = {}
    cat_draws: dict[str, np.ndarray] = {}
    for c_nm in NONSTAB_CATS:
        idx_c = np.flatnonzero(cats == c_nm)
        df_u = pd.DataFrame({'u': unips[idx_c], 'i': idx_c})
        u_slices = [g['i'].to_numpy() for _, g in df_u.groupby('u', sort=False)]
        cat_unit_slices[c_nm] = u_slices
        cat_draws[c_nm] = rng_pg.integers(0, len(u_slices), size=(B, len(u_slices)))
    seed_w_pg = {
        fam: (
            rng_pg.multinomial(pg_mats[fam].shape[1], [1.0 / pg_mats[fam].shape[1]] * pg_mats[fam].shape[1], size=B).astype(np.float64)
            / pg_mats[fam].shape[1]
            if pg_mats[fam].shape[1] > 1 else np.ones((B, 1), dtype=np.float64)
        )
        for fam in families
    }
    pg_pt, pg_reps = {}, {}
    for fam in families:
        mat = pg_mats[fam]
        cat_means = []
        yb = np.zeros(B, dtype=np.float64)
        sw_f = seed_w_pg[fam]
        for c_nm in NONSTAB_CATS:
            u_slices = cat_unit_slices[c_nm]
            u_arr = np.vstack([np.nanmean(mat[sl], axis=0) for sl in u_slices])
            cat_means.append(float(np.nanmean(np.nanmean(u_arr, axis=1))))
            picks = cat_draws[c_nm]
            cm = np.nanmean(u_arr[picks], axis=1)
            yb += np.sum(cm * sw_f, axis=1) / len(NONSTAB_CATS)
        pg_pt[fam] = float(np.mean(cat_means))
        pg_reps[fam] = yb

    def _p_two(diff_reps: np.ndarray) -> float:
        fin = diff_reps[np.isfinite(diff_reps)]
        if len(fin) == 0:
            return np.nan
        p_lo = (int(np.sum(fin <= 0.0)) + 1) / (len(fin) + 1)
        p_hi = (int(np.sum(fin >= 0.0)) + 1) / (len(fin) + 1)
        return float(min(1.0, 2.0 * min(p_lo, p_hi)))

    ref = 'FINAL_p0'
    rows = []
    for fam in families:
        xw, xw_lo, xw_hi = ext_wt_pt[fam], *ci(ext_wt_reps[fam])
        xd, xd_lo, xd_hi = ext_dep_pt[fam], *ci(ext_dep_reps[fam])
        y, y_lo, y_hi = pg_pt[fam], *ci(pg_reps[fam])

        dx_dep = xd - ext_dep_pt[ref]
        dx_dep_reps = ext_dep_reps[fam] - ext_dep_reps[ref]
        dx_dep_lo, dx_dep_hi = ci(dx_dep_reps)
        px_dep = _p_two(dx_dep_reps) if fam != ref else np.nan

        dx_wt = xw - ext_wt_pt[ref]
        dx_wt_reps = ext_wt_reps[fam] - ext_wt_reps[ref]
        px_wt = _p_two(dx_wt_reps) if fam != ref else np.nan

        dy = y - pg_pt[ref]
        dy_reps = pg_reps[fam] - pg_reps[ref]
        dy_lo, dy_hi = ci(dy_reps)
        py = _p_two(dy_reps) if fam != ref else np.nan

        p_dom = float(np.mean((dx_dep_reps > 0.0) & (dy_reps > 0.0))) if fam != ref else np.nan
        meta = _family_meta(fam)
        rows.append(dict(
            family=fam,
            short=meta['short'],
            group=meta['group'],
            n_seeds=int(wt_ext[fam].shape[0]),
            B=B,
            x_dep=xd, x_dep_lo=xd_lo, x_dep_hi=xd_hi,
            dx_dep=dx_dep, dx_dep_lo=dx_dep_lo, dx_dep_hi=dx_dep_hi, px_dep=px_dep,
            x_wt=xw, dx_wt=dx_wt, px_wt=px_wt,
            y_pg=y, y_pg_lo=y_lo, y_pg_hi=y_hi,
            dy_pg=dy, dy_pg_lo=dy_lo, dy_pg_hi=dy_hi, py_pg=py,
            p_joint_dom_dep=p_dom,
        ))
    return pd.DataFrame(rows).sort_values('x_dep', ascending=False).reset_index(drop=True)


def build_ablation_pareto_fig3d(
    B: int = 1000,
    workers: int = 12,
    from_cache: bool = False,
    out_dir: Path | None = None,
) -> Path:
    out_dir = Path(out_dir) if out_dir is not None else EXTENDED_DATA_FIGS_DIR
    src_dir = out_dir / 'source_data'
    ann_dir = out_dir / 'annotations'
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = src_dir / 'extended_data_fig3_summary.csv'
    legacy_csv = results_dir('supplementary_figs', create=False) / 'source_data' / '_ablation_pareto_fig3d_summary.csv'

    if from_cache and (summary_csv.exists() or legacy_csv.exists()):
        src_p = summary_csv if summary_csv.exists() else legacy_csv
        print(f'[ablation_pareto] Loading cached summary CSV from {src_p}...')
        df = pd.read_csv(src_p)
        B = int(df['B'].iloc[0]) if 'B' in df.columns else B
        if src_p != summary_csv:
            atomic_to_csv(df, summary_csv, index=False, float_format='%.5f')
    else:
        df = compute_ablation_pareto_stats(B=B, workers=workers)
        atomic_to_csv(df, summary_csv, index=False, float_format='%.5f')

    ref_row = df[df['family'] == 'FINAL_p0'].iloc[0]
    x_ref = float(ref_row['x_dep'])
    y_ref = float(ref_row['y_pg'])

    # Load exact Main Figure 3d bundle for background Pareto context (prefer canonical ProSST WT-view)
    p_dir = results_dir('99_misc/pareto_thermo_nonstab', create=False)
    bundle_cands = (
        'pareto_thermo_vs_nonstab_bundle_valsd_prosst_wt_B10000.pkl',
        'pareto_thermo_vs_nonstab_bundle_valsd_prosst_wt_B1000.pkl',
        'pareto_thermo_vs_nonstab_bundle_valsd_B1000.pkl',
    )
    bundle_p = next((p_dir / fn for fn in bundle_cands if (p_dir / fn).exists()), None)
    if bundle_p is None:
        for alt_dir in (
            _REPO_ROOT / 'analysis/results/99_misc/pareto_thermo_nonstab',
            MSR_ROOT / 'analysis/results/99_misc/pareto_thermo_nonstab',
            MSR_ROOT / 'external_results/99_misc/pareto_thermo_nonstab',
        ):
            bundle_p = next((alt_dir / fn for fn in bundle_cands if (alt_dir / fn).exists()), None)
            if bundle_p is not None:
                p_dir = alt_dir
                break
    with open(bundle_p, 'rb') as fh:
        b3d = pickle.load(fh)

    th_b, pg_b = b3d['thermo'], b3d['pgym']
    models_b = th_b['models']
    pt_x = {m: float(th_b['pt'][i, i]) for i, m in enumerate(models_b)}
    pt_y = {m: float(pg_b['pt'][i, i]) for i, m in enumerate(models_b)}
    for k, nm in enumerate(th_b['extra_models']):
        pt_x[nm] = float(th_b['extra_pt'][k])
        pt_y[nm] = float(pg_b['extra_pt'][k])

    def _sig_tag(r) -> str:
        if r['family'] == 'FINAL_p0':
            return 'ref'
        sx_w = np.isfinite(r['px_dep']) and (r['px_dep'] < 0.05) and (r['dx_dep'] < 0)
        sy_w = np.isfinite(r['py_pg']) and (r['py_pg'] < 0.05) and (r['dy_pg'] < 0)
        sx_b = np.isfinite(r['px_dep']) and (r['px_dep'] < 0.05) and (r['dx_dep'] > 0)
        sy_b = np.isfinite(r['py_pg']) and (r['py_pg'] < 0.05) and (r['dy_pg'] > 0)
        if sx_w and sy_w:
            return 'both_weaker'
        if sx_w and sy_b:
            return 'tradeoff_x_weaker_y_better'
        if sx_b and sy_w:
            return 'tradeoff_x_better_y_weaker'
        if sx_w:
            return 'x_weaker'
        if sy_w:
            return 'y_weaker'
        if sx_b and sy_b:
            return 'dominates'
        if sx_b:
            return 'x_better'
        if sy_b:
            return 'y_better'
        return 'ns'

    df['sig'] = df.apply(_sig_tag, axis=1)
    n_abl = int((df['family'] != 'FINAL_p0').sum())
    n_dom = int((df['sig'] == 'dominates').sum())

    def _badge(fam: str) -> str:
        s = str(df.loc[df['family'] == fam, 'sig'].iloc[0])
        return {
            'both_weaker': ' (*xy)',
            'x_weaker': ' (*x)',
            'y_weaker': ' (*y)',
            'tradeoff_x_weaker_y_better': ' (*x, +y)',
            'tradeoff_x_better_y_weaker': ' (+x, *y)',
            'x_better': ' (+x)',
            'y_better': ' (+y)',
        }.get(s, '')

    panel_a_labels = {
        'FINAL_p0_esmc6b': ('ESMC-6B-MSR', (10, 4), 'left', 'bottom'),
        'FINAL_p0_esmc600m': ('ESMC-600M-MSR', (-14, -4), 'right', 'top'),
        'FINAL_p0_mlp_probe': ('MLP readout head', (24, -14), 'left', 'top'),
        'FINAL_p0_frozen_antisym': ('frozen ESM3 +\nantisym. MLP', (4, -48), 'left', 'top'),
        'FINAL_p0_frozen_nn': ('frozen ESM3\n+ MLP', (-10, -14), 'right', 'top'),
    }

    zx0, zx1 = 0.600, 0.658
    zy0, zy1 = 0.405, 0.440

    panel_b_specs = {
        'FINAL_p0_struct_span30': ('structure span mask (30%)', (-10, 0), 'right', 'center'),
        'FINAL_p0_qkv_outproj': ('QKV + out_proj only', (-10, 12), 'right', 'bottom'),
        'FINAL_p0_naive_norank': ('naive MSE (no rank)', (-14, 8), 'right', 'bottom'),
        'FINAL_p0_plddt_infer': ('AF2 pLDDT (infer)', (10, -18), 'center', 'top'),
        'FINAL_p1_marg': ('p1 MT marginal\n', (-12, 8), 'center', 'bottom'),
        'FINAL_p1': ('p1 masked', (-8, -18), 'center', 'top'),
        'FINAL_p1_naive_marg': ('shared masked\nmarg., no cal./TF', (-2, -16), 'left', 'top'),
        'FINAL_p0_seqonly': ('sequence only', (12, -6), 'left', 'top'),
        'FINAL_p0_shared': ('shared WT/MT LoRA', (-4, -10), 'right', 'top'),
        'FINAL_p0_nocal': ('no calibration\nheads', (10, -8), 'left', 'top'),
        'FINAL_p0_last4': ('last 4 layers', (-10, -16), 'right', 'top'),
        'FINAL_p0_r1a2': ('WT+MT LoRA r1/a2', (8, -46), 'left', 'top'),
        'FINAL_p0_wtr16': ('WT LoRA r16', (-4, 12), 'right', 'bottom'),
        'FINAL_p0_norank': ('no rank loss', (6, 10), 'left', 'bottom'),
        'FINAL_p0_plddt1': ('pLDDT = 1.0', (14, -4), 'left', 'center'),
        'FINAL_p0_rcthr0': ('rank censor 0', (16, 4), 'left', 'bottom'),
        'FINAL_p0_noseqhwm': ('no seq. head', (12, 16), 'left', 'bottom'),
    }

    # Sized for Nature Methods 180 mm double-column width (scale = 7.087 / 14.0 = 0.506 -> 10.0 pt raw >= 5.06 pt printed)
    fig = plt.figure(figsize=(14.0, 6.5), facecolor='white')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22, left=0.068, right=0.985, top=0.925, bottom=0.125)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])

    # --- Panel a: Full Main Figure 3d trade-off context ---
    axa.grid(color=style.GRID, lw=0.6, zorder=0)
    axa.spines['top'].set_visible(False)
    axa.spines['right'].set_visible(False)

    axa.plot(
        [pt_x['ESM3-small-open'], pt_x['ESM-MSR σ=0.5'], x_ref],
        [pt_y['ESM3-small-open'], pt_y['ESM-MSR σ=0.5'], y_ref],
        color='#555555', ls=':', lw=1.35, alpha=0.68, zorder=3,
    )

    esmc_trajs = _load_esmc_pareto_trajectories(p_dir)
    esmc_pts = esmc_trajs.get('esmc600m', {})
    esmc6b_pts = esmc_trajs.get('esmc6b', {})
    esmc_ft_rows = df[df['family'] == 'FINAL_p0_esmc600m']
    esmc_ft_pt = (float(esmc_ft_rows['x_dep'].iloc[0]), float(esmc_ft_rows['y_pg'].iloc[0])) if len(esmc_ft_rows) else None
    esmc6b_ft_rows = df[df['family'] == 'FINAL_p0_esmc6b']
    esmc6b_ft_pt = (float(esmc6b_ft_rows['x_dep'].iloc[0]), float(esmc6b_ft_rows['y_pg'].iloc[0])) if len(esmc6b_ft_rows) else None

    # Dotted ESMC-600M trajectory: zero-shot -> sigma=0.5 -> sigma=1.0
    traj_esmc = [esmc_pts[k] for k in ('zs', 's05') if k in esmc_pts]
    if esmc_ft_pt is not None:
        traj_esmc.append(esmc_ft_pt)
    if len(traj_esmc) >= 2:
        axa.plot(
            [p[0] for p in traj_esmc],
            [p[1] for p in traj_esmc],
            color=GROUP_COLOR['architecture'], ls=':', lw=1.35, alpha=0.62, zorder=3,
        )

    if 'zs' in esmc_pts:
        xz_e, yz_e = esmc_pts['zs']
        axa.scatter(xz_e, yz_e, s=56, marker='^', facecolor=GROUP_COLOR['architecture'], edgecolor='white', lw=0.7, alpha=0.65, zorder=4)
        axa.annotate(
            'ESMC-600M', (xz_e, yz_e), xytext=(6, -12), textcoords='offset points',
            fontsize=10.0, color='#555555', ha='left', va='top',
            arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=0.55, shrinkA=1, shrinkB=3),
            zorder=5,
        )
    if 's05' in esmc_pts:
        x5_e, y5_e = esmc_pts['s05']
        axa.scatter(x5_e, y5_e, s=56, marker='s', facecolor=GROUP_COLOR['architecture'], edgecolor='white', lw=0.7, alpha=0.70, zorder=4)
        axa.annotate(
            'ESMC-600M-MSR\nσ = 0.5', (x5_e, y5_e), xytext=(-14, -22), textcoords='offset points',
            fontsize=10.0, color='#555555', ha='right', va='top',
            arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=0.55, shrinkA=1, shrinkB=3),
            zorder=5,
        )

    # Dotted ESMC-6B trajectory: zero-shot -> sigma=0.5 -> sigma=1.0 (mirroring Main Fig. 3d)
    esmc6b_traj_col = '#9b2c6b'
    traj_esmc6b = [esmc6b_pts[k] for k in ('zs', 's05') if k in esmc6b_pts]
    if esmc6b_ft_pt is not None:
        traj_esmc6b.append(esmc6b_ft_pt)
    if len(traj_esmc6b) >= 2:
        axa.plot(
            [p[0] for p in traj_esmc6b],
            [p[1] for p in traj_esmc6b],
            color=esmc6b_traj_col, ls=':', lw=1.35, alpha=0.62, zorder=3,
        )

    if 'zs' in esmc6b_pts:
        xz_6b, yz_6b = esmc6b_pts['zs']
        axa.scatter(xz_6b, yz_6b, s=56, marker='^', facecolor=esmc6b_traj_col, edgecolor='white', lw=0.7, alpha=0.68, zorder=4)
        axa.annotate(
            'ESMC-6B', (xz_6b, yz_6b), xytext=(-4, 12), textcoords='offset points',
            fontsize=10.0, color='#555555', ha='left', va='bottom',
            arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=0.55, shrinkA=1, shrinkB=3),
            zorder=5,
        )
    if 's05' in esmc6b_pts:
        x5_6b, y5_6b = esmc6b_pts['s05']
        axa.scatter(x5_6b, y5_6b, s=56, marker='s', facecolor=esmc6b_traj_col, edgecolor='white', lw=0.7, alpha=0.72, zorder=4)
        axa.annotate(
            'ESMC-6B-MSR\nσ = 0.5', (x5_6b, y5_6b), xytext=(-14, 14), textcoords='offset points',
            fontsize=10.0, color='#555555', ha='center', va='bottom',
            arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=0.55, shrinkA=1, shrinkB=3),
            zorder=5,
        )

    base_offsets = {
        'ProSST': ('ProSST', (-6, 10), 'right', 'bottom'),
        'ESM3-small-open': ('ESM3-small-open', (-8, 10), 'right', 'bottom'),
        'ESM-MSR σ=0.5': ('ESM-MSR\nσ = 0.5', (-6, 12), 'right', 'bottom'),
        'ProteinMPNN': ('ProteinMPNN', (-6, -12), 'center', 'top'),
        'SPURS': ('SPURS', (-14, -2), 'right', 'center'),
        'ThermoMPNN': ('ThermoMPNN', (-10, -14), 'right', 'top'),
        'MutateEverything': ('Mutate Everything', (8, -4), 'left', 'top'),
        'Rosetta': ('Rosetta', (8, -6), 'left', 'top'),
    }
    for m, (lbl, offs, ha_v, va_v) in base_offsets.items():
        if m not in pt_x:
            continue
        col_m = '#7f8c8d' if m == 'ESM-MSR σ=0' else M.BY_NAME[m].color
        mk_m = '^' if m in ('ProSST', 'ProteinMPNN', 'ESM3-small-open', 'ESM-MSR σ=0') else ('o' if m == 'Rosetta' else 's')
        axa.scatter(pt_x[m], pt_y[m], s=54, marker=mk_m, facecolor=col_m, edgecolor='white', lw=0.7, alpha=0.58, zorder=4)
        axa.annotate(
            lbl, (pt_x[m], pt_y[m]), xytext=offs, textcoords='offset points',
            fontsize=10.0, color='#555555', ha=ha_v, va=va_v,
            arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=0.55, shrinkA=1, shrinkB=3),
            zorder=5,
        )

    axa.add_patch(Rectangle(
        (zx0, zy0), zx1 - zx0, zy1 - zy0,
        facecolor='#f8f9fa', edgecolor='#222222', lw=1.1, ls='--', alpha=0.45, zorder=3,
    ))
    axa.text(zx0, zy1 + 0.004, 'Zoom in panel b', ha='left', va='bottom', fontsize=10.0, fontweight='semibold', color='#222222', zorder=6)

    weaker_sigs = ('both_weaker', 'x_weaker', 'y_weaker', 'tradeoff_x_weaker_y_better', 'tradeoff_x_better_y_weaker')
    for r in df.itertuples():
        if r.family == 'FINAL_p0':
            continue
        col = GROUP_COLOR[r.group]
        mk = GROUP_MARKER[r.group]
        is_weaker = r.sig in weaker_sigs
        is_out = not (zx0 <= r.x_dep <= zx1 and zy0 <= r.y_pg <= zy1)
        sz = 72 if is_out else (36 if is_weaker else 24)
        ec = '#111111' if is_weaker else 'white'
        lw = 1.15 if is_weaker else 0.5
        alp = 0.94 if (is_out or is_weaker) else 0.52
        axa.scatter(r.x_dep, r.y_pg, s=sz, marker=mk, facecolor=col, edgecolor=ec, lw=lw, alpha=alp, zorder=8 if is_out else 6)

    axa.scatter(x_ref, y_ref, s=120, marker='s', facecolor='#000000', edgecolor='white', lw=1.1, zorder=10)
    axa.annotate(
        'ESM-MSR', (x_ref, y_ref), xytext=(32, 6), textcoords='offset points',
        fontsize=11.0, fontweight='bold', color='#000000', ha='left', va='bottom',
        arrowprops=dict(arrowstyle='-', color='#000000', lw=0.85, shrinkA=1, shrinkB=5),
        bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.4), zorder=11,
    )

    for fam, (lbl, offs, ha_v, va_v) in panel_a_labels.items():
        if fam not in set(df['family']):
            continue
        r = df[df['family'] == fam].iloc[0]
        col = GROUP_COLOR[r['group']]
        axa.errorbar(
            r['x_dep'], r['y_pg'],
            xerr=[[max(r['x_dep'] - r['x_dep_lo'], 0)], [max(r['x_dep_hi'] - r['x_dep'], 0)]],
            yerr=[[max(r['y_pg'] - r['y_pg_lo'], 0)], [max(r['y_pg_hi'] - r['y_pg'], 0)]],
            fmt='none', ecolor=col, elinewidth=1.0, alpha=0.68, capsize=0, zorder=7,
        )
        axa.annotate(
            f"{lbl}\n{_badge(fam).strip()}", (r['x_dep'], r['y_pg']), xytext=offs, textcoords='offset points',
            fontsize=10.2, fontweight='bold', color=col, ha=ha_v, va=va_v,
            arrowprops=dict(arrowstyle='-', color=col, lw=0.85, shrinkA=1, shrinkB=5),
            bbox=dict(fc='white', ec='none', alpha=0.88, pad=0.4), zorder=11,
        )

    axa.set_xlim(0.270, 0.768)
    axa.set_ylim(0.255, 0.492)
    axa.tick_params(labelsize=10.2)
    axa.set_xlabel("External thermostability: pooled Spearman's ρ (12 sets, n = 10,123)", fontsize=11.4)
    axa.set_ylabel("Non-stability ProteinGym: macro Spearman's ρ\n(Expr. [18], Act. [38], Bind. [13], Org. fit. [70])", fontsize=11.2)

    leg_a = [
        Line2D([0], [0], marker='s', ms=7.2, mfc='#000000', mec='white', ls='none', label='ESM-MSR (reference)'),
        Line2D([0], [0], marker='o', ms=6.5, mfc=GROUP_COLOR['architecture'], mec='#111111', mew=0.9, ls='none', label='Architecture ablation'),
        Line2D([0], [0], marker='^', ms=6.8, mfc=GROUP_COLOR['masking'], mec='#111111', mew=0.9, ls='none', label='Masking ablation'),
        Line2D([0], [0], marker='D', ms=6.0, mfc=GROUP_COLOR['input'], mec='#111111', mew=0.9, ls='none', label='Input ablation'),
        Line2D([0], [0], marker='P', ms=6.8, mfc=GROUP_COLOR['loss'], mec='#111111', mew=0.9, ls='none', label='Loss / Tobit ablation'),
        Line2D([0], [0], marker='v', ms=6.5, mfc=GROUP_COLOR['data'], mec='white', mew=0.6, ls='none', label='Data ablation (50% train)'),
        Line2D([0], [0], marker='o', ms=6.2, mfc='#dddddd', mec='#111111', mew=1.2, ls='none', label='Black border: p < 0.05 weaker'),
        Line2D([0], [0], color='#555555', ls=':', lw=1.35, alpha=0.80, label='LoRA scale (ZS → σ = 0.5 → 1)'),
    ]
    axa.legend(
        handles=leg_a, loc='lower left', ncol=1, fontsize=10.0,
        frameon=True, facecolor='white', edgecolor='#cccccc', borderpad=0.35, labelspacing=0.32, handletextpad=0.5,
    )

    # --- Panel b: Zoomed ESM-MSR neighborhood ---
    axb.grid(color=style.GRID, lw=0.6, zorder=0)
    axb.spines['top'].set_visible(False)
    axb.spines['right'].set_visible(False)

    axb.add_patch(Rectangle(
        (x_ref, y_ref), zx1 - x_ref, zy1 - y_ref,
        facecolor='#eafaf1', edgecolor='none', alpha=0.95, zorder=1,
    ))
    axb.axvline(x_ref, color='#222222', lw=0.95, ls='--', alpha=0.60, zorder=2)
    axb.axhline(y_ref, color='#222222', lw=0.95, ls='--', alpha=0.60, zorder=2)
    axb.text(
        zx1 - 0.001, zy1 - 0.0010,
        f'Dominates ESM-MSR\n({n_dom} / {n_abl} significant)',
        ha='right', va='top', fontsize=10.2, fontweight='semibold', color='#196f3d', zorder=4,
    )

    sub_b = df[(df['family'] != 'FINAL_p0') & (df['x_dep'] >= zx0) & (df['x_dep'] <= zx1) & (df['y_pg'] >= zy0) & (df['y_pg'] <= zy1)]
    for r in sub_b.itertuples():
        col = GROUP_COLOR[r.group]
        mk = GROUP_MARKER[r.group]
        is_weaker = r.sig in weaker_sigs
        is_lbl = (r.family in panel_b_specs)
        sz = 78 if is_weaker else (56 if is_lbl else 38)
        ec = '#111111' if is_weaker else 'white'
        lw = 1.25 if is_weaker else 0.7
        alp = 0.95 if (is_weaker or is_lbl) else 0.50
        axb.scatter(r.x_dep, r.y_pg, s=sz, marker=mk, facecolor=col, edgecolor=ec, lw=lw, alpha=alp, zorder=8 if is_weaker else 6)

    axb.scatter(x_ref, y_ref, s=140, marker='s', facecolor='#000000', edgecolor='white', lw=1.2, zorder=10)
    axb.annotate(
        f'ESM-MSR\n({x_ref:.3f}, {y_ref:.3f})', (x_ref, y_ref), xytext=(-30, 62), textcoords='offset points',
        fontsize=10.2, fontweight='bold', color='#000000', ha='center', va='bottom',
        arrowprops=dict(arrowstyle='-', color='#000000', lw=0.9, shrinkA=1, shrinkB=5),
        bbox=dict(fc='white', ec='#dddddd', alpha=0.92, pad=1.2), zorder=12,
    )

    for fam, (base_lbl, offs, ha_v, va_v) in panel_b_specs.items():
        if fam not in set(sub_b['family']):
            continue
        r = df[df['family'] == fam].iloc[0]
        col = GROUP_COLOR[r['group']]
        is_weaker = r['sig'] in weaker_sigs
        lbl = f'{base_lbl}{_badge(fam).lstrip() if base_lbl.endswith(chr(10)) else _badge(fam)}'
        axb.annotate(
            lbl, (r['x_dep'], r['y_pg']), xytext=offs, textcoords='offset points',
            fontsize=10.0, fontweight='bold' if is_weaker else 'medium', color=col if is_weaker else '#333333',
            ha=ha_v, va=va_v,
            arrowprops=dict(arrowstyle='-', color=col if is_weaker else '#999999', lw=0.75, shrinkA=1, shrinkB=4),
            bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.30), zorder=11,
        )

    unlab_sub = sub_b[~sub_b['family'].isin(panel_b_specs)]
    unlab_sig = unlab_sub[unlab_sub['sig'] != 'ns']
    if len(unlab_sig):
        raise RuntimeError(f'Unlabelled significant points in Panel b: {list(unlab_sig["family"])}')
    n_unlab = int(len(unlab_sub))
    leg_b = [
        Line2D([0], [0], marker='o', ms=5.8, mfc='#99a3a4', mec='white', alpha=0.65, ls='none',
               label=f'Unlabelled faded points ({n_unlab}): n.s. vs. ESM-MSR'),
        Line2D([0], [0], marker='o', ms=6.5, mfc='#dddddd', mec='#111111', mew=1.2, ls='none',
               label=f'*x, *y, *xy: weaker; +y: higher (p < 0.05, B = {B:,})'),
    ]
    axb.legend(
        handles=leg_b, loc='lower left', fontsize=10.0,
        frameon=True, facecolor='white', edgecolor='#cccccc', borderpad=0.35, labelspacing=0.32, handletextpad=0.5,
    )

    axb.set_xlim(zx0, zx1)
    axb.set_ylim(zy0, zy1)
    axb.tick_params(labelsize=10.2)
    axb.set_xlabel("External thermostability: pooled Spearman's ρ (zoom)", fontsize=11.4)
    axb.set_ylabel("Non-stability ProteinGym: macro Spearman's ρ (WT-view)", fontsize=11.2)

    fig.canvas.draw()
    pa, pb = axa.get_position(), axb.get_position()
    fig.text(0.012, pa.y1 + 0.052, 'a', ha='left', va='top', fontsize=16.0, fontweight='bold')
    fig.text(pb.x0 - 0.054, pb.y1 + 0.052, 'b', ha='left', va='top', fontsize=16.0, fontweight='bold')

    out_stem = out_dir / 'extended_data_fig3'
    style.save(fig, out_stem, enforce_main_text=True)

    # Companion plain-text annotation
    both_list = df[df['sig'] == 'both_weaker']
    x_list = df[df['sig'].isin(('x_weaker', 'tradeoff_x_weaker_y_better'))]
    y_list = df[df['sig'].isin(('y_weaker', 'tradeoff_x_better_y_weaker'))]
    tradeoff_list = df[df['sig'].isin(('tradeoff_x_weaker_y_better', 'tradeoff_x_better_y_weaker'))]
    n_out = int(sum(f in set(df['family']) for f in panel_a_labels))

    def _fmt_p(p: float) -> str:
        if not np.isfinite(p):
            return 'n/a'
        return '<0.001' if p < 0.001 else f'={p:.3f}'

    def _fmt_list(sub_d: pd.DataFrame) -> str:
        return '; '.join(
            f"{r.short} (thermo {r.x_dep:.3f}, Δx={r.dx_dep:+.3f}, p{_fmt_p(r.px_dep)}; PGym {r.y_pg:.3f}, Δy={r.dy_pg:+.3f}, p{_fmt_p(r.py_pg)})"
            for r in sub_d.itertuples()
        ) or 'none'

    traj_parts = [
        f"ESM3-small-open ({pt_x['ESM3-small-open']:.4f}, {pt_y['ESM3-small-open']:.4f}) -> "
        f"ESM-MSR σ = 0.5 ({pt_x['ESM-MSR σ=0.5']:.4f}, {pt_y['ESM-MSR σ=0.5']:.4f}) -> "
        f"ESM-MSR ({x_ref:.4f}, {y_ref:.4f})"
    ]
    if 'zs' in esmc_pts and 's05' in esmc_pts and esmc_ft_pt is not None:
        traj_parts.append(
            f"ESMC-600M ({esmc_pts['zs'][0]:.4f}, {esmc_pts['zs'][1]:.4f}) -> "
            f"ESMC-600M-MSR σ = 0.5 ({esmc_pts['s05'][0]:.4f}, {esmc_pts['s05'][1]:.4f}) -> "
            f"ESMC-600M-MSR ({esmc_ft_pt[0]:.4f}, {esmc_ft_pt[1]:.4f})"
        )
    if 'zs' in esmc6b_pts and 's05' in esmc6b_pts and esmc6b_ft_pt is not None:
        traj_parts.append(
            f"ESMC-6B ({esmc6b_pts['zs'][0]:.4f}, {esmc6b_pts['zs'][1]:.4f}) -> "
            f"ESMC-6B-MSR σ = 0.5 ({esmc6b_pts['s05'][0]:.4f}, {esmc6b_pts['s05'][1]:.4f}) -> "
            f"ESMC-6B-MSR ({esmc6b_ft_pt[0]:.4f}, {esmc6b_ft_pt[1]:.4f})"
        )
    esmc_traj_note = (
        'plus dotted LoRA-scaling trajectories connecting each independent-masked true zero-shot backbone '
        'to its σ = 0.5 and σ = 1.0 fine-tuned models: ' + '; '.join(traj_parts) + '. '
    )

    if len(tradeoff_list):
        td_txt = '; '.join(
            f"{r.short} (thermo Δx={r.dx_dep:+.3f}, p{_fmt_p(r.px_dep)}; PGym Δy={r.dy_pg:+.3f}, p{_fmt_p(r.py_pg)})"
            for r in tradeoff_list.itertuples()
        )
        dom_clause = (
            f'{n_dom} of {n_abl} ablations significantly dominate ESM-MSR on both axes '
            f'(single-axis trade-off without dominance: {td_txt}). '
        )
    else:
        dom_clause = (
            f'{n_dom} of {n_abl} ablations significantly dominate ESM-MSR on both axes '
            '(and none significantly exceed ESM-MSR on either axis alone). '
        )

    note = (
        'Extended Data Figure — ESM-MSR ablations on the External Thermostability versus Non-Stability ProteinGym Pareto frontier\n'
        '=========================================================================================================================\n\n'
        f'All {n_abl} completed active 3-seed Homology-Restricted ESM-MSR ablations overlaid onto the Main Figure 3d axes:\n'
        '  - X-axis: External thermostability pooled & deduplicated Spearman\'s ρ across all 12 experimental ΔΔG datasets '
        '(Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754, PTMUL, PTMUL-D, M1261; n = 10,123 unique mutations across 444 protein clusters; '
        'deployed WT-view on singles sets and Dual-view on multi-mutant sets).\n'
        '  - Y-axis: Non-stability ProteinGym 4-category macro-average Spearman\'s ρ across 139 unseen assays '
        '(125 unique (UniProt, category) units: Expression [18], Activity [38], Binding [13], Organismal fitness [70]; '
        'WT-view evaluated across ablations and reference ESM-MSR, except frozen ESM3 + antisym. MLP which inherently requires its dual-pass combined_pred readout on both axes).\n'
        f'  - Paired significance (*x, *y, *xy weaker; +y higher): two-sided paired [cluster/unit x seed] bootstrap (B = {B:,}, p < 0.05) against '
        f'reference ESM-MSR ({x_ref:.4f}, {y_ref:.4f}).\n\n'
        'a. Full Main Figure 3d trade-off context showing clean Main-Text baselines (muted) alongside all '
        f'{n_abl} active ablations colored/shaped by ablation category (Architecture, Masking, Input, Loss/Tobit, Data) '
        f'{esmc_traj_note}'
        f'95% bootstrap CIs are shown on all {n_out} architectural ablations falling outside the zoom box.\n'
        f'b. Zoomed ESM-MSR neighborhood (x ∈ [{zx0:.3f}, {zx1:.3f}], y ∈ [{zy0:.3f}, {zy1:.3f}]) with shaded upper-right dominance quadrant. '
        f'{dom_clause}'
        f'All {n_unlab} unlabelled faded points cluster tightly around ESM-MSR and are statistically indistinguishable from it on both axes.\n\n'
        'Statistically weaker ablations (paired bootstrap p < 0.05):\n'
        f'  - Weaker on BOTH axes (*xy): {_fmt_list(both_list)}.\n'
        f'  - Weaker on External Thermostability (*x): {_fmt_list(x_list)}.\n'
        f'  - Weaker on Non-Stability ProteinGym (*y): {_fmt_list(y_list)}.\n'
    )
    atomic_write_text(ann_dir / 'extended_data_fig3.txt', note)
    print(f'[ablation_pareto] Saved {out_stem}.{{png,pdf}} and {ann_dir / "extended_data_fig3.txt"}')
    print('\n=== B={:,} Significance Summary ==='.format(B))
    print(df[['family', 'group', 'short', 'x_dep', 'dx_dep', 'px_dep', 'y_pg', 'dy_pg', 'py_pg', 'sig']].to_string(index=False))
    return out_stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default 1000 pre-publication)')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out_dir', type=Path, default=EXTENDED_DATA_FIGS_DIR, help='Output directory (default: 00_extended_data_figs)')
    ap.add_argument('--from-cache', action='store_true')
    args = ap.parse_args()
    build_ablation_pareto_fig3d(B=args.B, workers=args.workers, from_cache=args.from_cache, out_dir=args.out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

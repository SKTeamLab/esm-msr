#!/usr/bin/env python3
"""Compute all-held-out pooled (Raw & Tobit-linked) stats + paired scaffold x seed bootstrap p-values
for ALL evaluated models on MGnify Stability (140,694 WTs, n=612,406) and Rocklin de novo designs
(623 WTs, n=109,581).

Outputs:
  analysis/results/00_supplementary_figs/tables/_ood_all_heldout_mgnify_rocklin.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis.mgnify import load_mgnify
from msr_analysis.paths import SUPPLEMENTARY_FIGS_DIR, atomic_to_csv
from msr_analysis.stats import boot_domain_seeds, model_family_for_seed_pairing, seed_weights_for_family
from msr_analysis.tobit import TOBIT, linked
from pipelines import p04_mgnify_rocklin as p04
from scripts._si_esm3_loaders import (
    ALL_ESM_FAMILY_SI_MODELS,
    MSR_DUAL_ALWAYS_NAME,
    MSR_WT_ONLY_NAME,
    TOBIT_LINKED_SI_MODELS,
    load_mgnify_rocklin_pred_2d,
    load_unistab_mgnify_rocklin,
    per_group_pearson_vec,
    per_group_rmse_vec,
    seed_sd,
)

# Models with kcal/mol ddG scale for which Tobit observation linking h(dG_wt + ddG_hat) - dG_wt is unit-consistent
KCAL_LINKABLE = {
    'ESM-MSR', MSR_DUAL_ALWAYS_NAME, MSR_WT_ONLY_NAME, 'ESM-MSR (indep. mask.)', 'ESM-MSR σ=0.5', 'ESM-MSR σ=0',
    'ESMC-600M-MSR', 'ESMC-600M-MSR σ=0.5', 'ESMC-6B-MSR', 'ESMC-6B-MSR σ=0.5',
    'SPURS', 'MutateEverything', 'ThermoMPNN', 'UniStab',
    'GeoDDG-3D', 'ESM3ΔG', 'Rosetta', 'ESMtherm', 'IFUM',
}
# Tobit-trained models whose latent predictions need the Tobit observation link for observed-scale per-WT r & RMSE
TOBIT_TRAINED_MODELS = {
    'ESM-MSR', MSR_DUAL_ALWAYS_NAME, MSR_WT_ONLY_NAME, 'ESM-MSR σ=0.5',
} | set(TOBIT_LINKED_SI_MODELS)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float('nan')
    return float(pearsonr(x[ok], y[ok]).statistic)


def _safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return float('nan')
    return float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


def _one_sided_p(diffs: np.ndarray) -> float:
    d = diffs[np.isfinite(diffs)]
    if len(d) == 0:
        return float('nan')
    return float((np.sum(d <= 0.0) + 1.0) / (len(d) + 1.0))


def main() -> int:
    ap = argparse.ArgumentParser(description='Compute all-held-out pooled & per-WT MGnify & Rocklin stats for SI tables.')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000).')
    ap.add_argument('--workers', type=int, default=8, help='Parallel workers for pooled Spearman bootstrap.')
    ap.add_argument('--seed', type=int, default=31, help='RNG seed for scaffold x seed bootstrap.')
    args = ap.parse_args()
    B = int(args.B)

    rows: list[dict] = []
    sets_cfg = [
        ('MGnify_heldout_all', 'mgnify', dict(run='all', src='mgnify')),
        ('Rocklin_designs_heldout_all', 'rocklin_denovo', dict(run='rdenovo', src='rocklin_denovo')),
    ]

    for bm, ds_key, cfg in sets_cfg:
        print(f'[{bm}] Loading all held-out models (B={B:,})...', flush=True)
        d, preds = p04._prepare_heldout_models(cfg)
        if 'ESM3dG' in preds:
            preds['ESM3ΔG'] = preds.pop('ESM3dG')

        uids = d['id'].astype(str)
        y = d['y'].to_numpy(float)
        dg_wt = d['dG_wt'].to_numpy(float)
        is_single = (d['n_mut'].to_numpy(int) == 1)
        code, uniq = pd.factorize(d['code_wt'].astype(str))
        code = code.astype(np.int32)
        n_rows = len(y)
        n_scaf = len(uniq)
        cnt = np.bincount(code, minlength=n_scaf)
        ge3_mask = cnt >= 3
        ge10_mask = cnt >= p04.MIN_VARIANTS
        n_scaf_ge10 = int(ge10_mask.sum())

        # ProSST: canonical 100%-coverage WT-view additive readout on both MGnify and Rocklin de novo
        # (Dual-view is reserved strictly for isolated epistasis assessments).
        prosst_wt = p04._read_chunks('prosst', None, cfg['src'], 'prosst')
        if prosst_wt is not None:
            pw_arr = prosst_wt.reindex(uids.to_numpy()).to_numpy(float)
            preds['ProSST'] = ('WT-view (additive)', [pw_arr], [pw_arr])

        # Build unified dict: model -> list[np.ndarray] of raw 1D seed arrays
        raw_models: dict[str, list[np.ndarray]] = {}
        wt_fallback_map: dict[str, bool] = {}
        for mn, (_ro, P_raw, _P_pool) in preds.items():
            if mn.startswith('_'):
                continue
            raw_models[mn] = [np.asarray(p, dtype=np.float64) for p in P_raw]
            wt_fallback_map[mn] = False

        # Replace ESM-MSR & ESM-MSR σ=0.5 with true deployed mixture (WT-view on singles, Dual-view on multis),
        # and also emit explicit Dual-view always and WT-view only rows from cached frames.
        fr_p0 = load_mgnify(run=cfg['run'], sigma=1.0, heldout=True)
        m_p0 = fr_p0.spine['use'].to_numpy(bool)
        wt_p0 = np.atleast_2d(fr_p0.preds['wt'])[:, m_p0].astype(np.float64)
        cb_p0 = np.atleast_2d(fr_p0.preds['comb'])[:, m_p0].astype(np.float64)
        dep_p0 = np.where(is_single[None, :], wt_p0, cb_p0)
        raw_models['ESM-MSR'] = [dep_p0[s] for s in range(dep_p0.shape[0])]
        raw_models[MSR_DUAL_ALWAYS_NAME] = [cb_p0[s] for s in range(cb_p0.shape[0])]
        raw_models[MSR_WT_ONLY_NAME] = [wt_p0[s] for s in range(wt_p0.shape[0])]
        wt_fallback_map['ESM-MSR'] = False
        wt_fallback_map[MSR_DUAL_ALWAYS_NAME] = False
        wt_fallback_map[MSR_WT_ONLY_NAME] = False

        fr_p05 = load_mgnify(run=cfg['run'], sigma=0.5, heldout=True)
        m_p05 = fr_p05.spine['use'].to_numpy(bool)
        wt_p05 = np.atleast_2d(fr_p05.preds['wt'])[:, m_p05].astype(np.float64)
        cb_p05 = np.atleast_2d(fr_p05.preds['comb'])[:, m_p05].astype(np.float64)
        dep_p05 = np.where(is_single[None, :], wt_p05, cb_p05)
        raw_models['ESM-MSR σ=0.5'] = [dep_p05[s] for s in range(dep_p05.shape[0])]
        wt_fallback_map['ESM-MSR σ=0.5'] = False

        # Add ESM3/ESMC family + ESM-MSR (indep. mask.) + ESM-MSR sigma=0 + 4 ESMC-MSR variants + UniStab
        for mname in ALL_ESM_FAMILY_SI_MODELS:
            arr2d, meta = load_mgnify_rocklin_pred_2d(
                mname, cfg['src'], uids, mode='deployed', is_single=is_single, return_meta=True
            )
            if arr2d is None or not np.isfinite(arr2d).all():
                continue
            raw_models[mname] = [arr2d[s].astype(np.float64) for s in range(arr2d.shape[0])]
            wt_fallback_map[mname] = bool(meta.get('wt_fallback', False))
            if wt_fallback_map[mname]:
                print(f'  NOTE: {mname} on {ds_key} uses explicit WT-only fallback (combined_pred absent on disk).', flush=True)
        u_arr = load_unistab_mgnify_rocklin(cfg['src'], uids)
        if u_arr is not None and np.isfinite(u_arr).all():
            raw_models['UniStab'] = [u_arr.astype(np.float64)]
            wt_fallback_map['UniStab'] = False

        # Verify 100% finite coverage on all loaded models
        for mn, plist in list(raw_models.items()):
            cov = float(np.mean([np.isfinite(p).mean() for p in plist]))
            if cov < 0.999:
                print(f'  WARNING: dropping incomplete {mn} (cov={cov:.4f})', flush=True)
                raw_models.pop(mn)

        print(f'  Loaded {len(raw_models)} complete models on n={n_rows:,} variants across {n_scaf:,} WTs ({n_scaf_ge10:,} >=10).', flush=True)

        # Build pre-sorted rank structures for BOTH raw and (where kcal-linkable) Tobit-linked predictions
        ry_prep = p04._FastPooledRank(y, need_inv=True)
        xr_dict: dict[str, list[p04._FastPooledRank]] = {}
        linked_models: dict[str, list[np.ndarray]] = {}
        for mn, plist in raw_models.items():
            xr_dict[f'{mn}||raw'] = [p04._FastPooledRank(p) for p in plist]
            if mn in KCAL_LINKABLE:
                plk = [linked(p, dg_wt, **TOBIT) for p in plist]
                linked_models[mn] = plk
                xr_dict[f'{mn}||linked'] = [p04._FastPooledRank(p) for p in plk]

        # Also evaluate dG_wt-only floor null baseline (constant ddG = mean(y) through Tobit link)
        const_lat = np.full_like(y, float(np.nanmean(y)))
        null_lk = linked(const_lat, dg_wt, **TOBIT)
        xr_dict['__floor_null__||linked'] = [p04._FastPooledRank(null_lk)]

        # Joint [WT scaffold x independent per-family seed] bootstrap draws
        rng_sc = np.random.default_rng(args.seed + (0 if ds_key == 'mgnify' else 100))
        scaf_counts = rng_sc.multinomial(n_scaf, np.full(n_scaf, 1.0 / n_scaf), size=B).astype(np.int32)

        # Build per-key seed weights (pairing same-family raw & linked; independent across model families)
        fam_sw_cache: dict[tuple[str, int], np.ndarray] = {}
        sw_map: dict[str, np.ndarray] = {}
        for key, xrs in xr_dict.items():
            mn = key.split('||')[0]
            ns = len(xrs)
            if ns <= 1:
                sw_map[key] = np.ones((B, 1), dtype=np.float64)
            else:
                fam = model_family_for_seed_pairing(mn)
                if (fam, ns) not in fam_sw_cache:
                    fam_sw_cache[(fam, ns)] = seed_weights_for_family(
                        fam, ns, B, base_seed=args.seed * 97 + (0 if ds_key == 'mgnify' else 17)
                    )
                sw_map[key] = fam_sw_cache[(fam, ns)]

        print(f'  Running paired scaffold x seed bootstrap (B={B:,}, {len(xr_dict)} series, {args.workers} workers)...', flush=True)
        pt_map, reps_map = p04._eval_pooled_fast(
            xr_dict, ry_prep, n_rows, code, scaf_counts, sw_map,
            chunk=max(4, B // max(args.workers * 3, 1)),
            workers=args.workers,
            unit='scaffold',
        )

        # Also compute paired scaffold x seed bootstrap on >=10-variant scaffolds for per-WT rho
        rng_ge10 = np.random.default_rng(args.seed + (50 if ds_key == 'mgnify' else 150))
        scaf_counts_ge10 = rng_ge10.multinomial(n_scaf_ge10, np.full(n_scaf_ge10, 1.0 / n_scaf_ge10), size=B).astype(float)
        code_i64 = code.astype(np.int64)
        ge10_reps: dict[str, np.ndarray] = {}
        ge10_stats: dict[str, dict[str, float]] = {}
        for mn, plist in raw_models.items():
            # For per-WT r and RMSE: use Tobit-linked predictions for Tobit-trained models (observed scale),
            # raw predictions for observed-scale baselines/zero-shot models. Within any scaffold dG_wt is constant,
            # so Spearman rho is invariant to the monotonic Tobit link.
            p_obs = linked_models[mn] if (mn in TOBIT_TRAINED_MODELS and mn in linked_models) else plist
            V_rho = np.column_stack([p04._scaffold_rho_per_seed(code_i64, n_scaf, p, y)[ge10_mask] for p in plist])
            V_r = np.column_stack([per_group_pearson_vec(code_i64, n_scaf, p, y)[ge10_mask] for p in p_obs])
            V_rm = np.column_stack([per_group_rmse_vec(code_i64, n_scaf, p, y)[ge10_mask] for p in p_obs])
            per_s_rho = [float(np.nanmean(V_rho[:, s])) for s in range(V_rho.shape[1])]
            per_s_r = [float(np.nanmean(V_r[:, s])) for s in range(V_r.shape[1])]
            per_s_rm = [float(np.nanmean(V_rm[:, s])) for s in range(V_rm.shape[1])]
            sw_k = {V_rho.shape[1]: sw_map[f'{mn}||raw']} if V_rho.shape[1] > 1 else None
            _, reps_g10 = boot_domain_seeds(V_rho, B=B, counts=scaf_counts_ge10, seed_weights=sw_k)
            ge10_reps[mn] = reps_g10
            ge10_stats[mn] = {
                'rho': float(np.mean(per_s_rho)), 'rho_sd': seed_sd(per_s_rho),
                'r': float(np.mean(per_s_r)), 'r_sd': seed_sd(per_s_r),
                'rmse': float(np.mean(per_s_rm)), 'rmse_sd': seed_sd(per_s_rm),
            }

        msr_raw_reps = reps_map['ESM-MSR||raw']
        msr_lnk_reps = reps_map['ESM-MSR||linked']
        msr_ge10_reps = ge10_reps['ESM-MSR']

        # Emit floor null row for reference in caption
        null_rho = float(pt_map['__floor_null__||linked'][0])
        null_r = _safe_pearson(null_lk, y)
        null_rmse = _safe_rmse(null_lk, y)
        print(f'  Floor null (dG_wt only): pooled_rho={null_rho:.4f}, r={null_r:.4f}, rmse={null_rmse:.4f}', flush=True)
        rows.append({
            'benchmark': bm, 'dataset_key': ds_key, 'model': '__floor_null__',
            'n_variants': n_rows, 'n_scaffolds': n_scaf, 'n_scaffolds_ge3': int(ge3_mask.sum()),
            'n_scaffolds_ge10': n_scaf_ge10,
            'n_seeds': 1, 'B': B, 'kcal_linkable': True, 'wt_fallback': False,
            'raw_rho': np.nan, 'raw_rho_sd': np.nan, 'raw_r': np.nan, 'raw_r_sd': np.nan,
            'raw_rmse': np.nan, 'raw_rmse_sd': np.nan, 'raw_p': np.nan,
            'linked_rho': null_rho, 'linked_rho_sd': np.nan, 'linked_r': null_r, 'linked_r_sd': np.nan,
            'linked_rmse': null_rmse, 'linked_rmse_sd': np.nan, 'linked_p': np.nan,
            'per_wt_ge3_rho': np.nan, 'per_wt_ge3_rho_sd': np.nan,
            'per_wt_ge10_rho': np.nan, 'per_wt_ge10_rho_sd': np.nan,
            'per_wt_ge10_r': np.nan, 'per_wt_ge10_r_sd': np.nan,
            'per_wt_ge10_rmse': np.nan, 'per_wt_ge10_rmse_sd': np.nan, 'per_wt_ge10_p': np.nan,
        })

        for mn, plist in raw_models.items():
            raw_rho, raw_rho_seeds = pt_map[f'{mn}||raw']
            raw_rho = float(raw_rho)
            raw_rho_sd = seed_sd(raw_rho_seeds)
            raw_r_seeds = [_safe_pearson(p, y) for p in plist]
            raw_rmse_seeds = [_safe_rmse(p, y) for p in plist]
            raw_r = float(np.mean(raw_r_seeds))
            raw_r_sd = seed_sd(raw_r_seeds)
            raw_rmse = float(np.mean(raw_rmse_seeds))
            raw_rmse_sd = seed_sd(raw_rmse_seeds)
            raw_p = np.nan if mn == 'ESM-MSR' else _one_sided_p(msr_raw_reps - reps_map[f'{mn}||raw'])

            if mn in linked_models:
                plk = linked_models[mn]
                lnk_rho, lnk_rho_seeds = pt_map[f'{mn}||linked']
                lnk_rho = float(lnk_rho)
                lnk_rho_sd = seed_sd(lnk_rho_seeds)
                lnk_r_seeds = [_safe_pearson(p, y) for p in plk]
                lnk_rmse_seeds = [_safe_rmse(p, y) for p in plk]
                lnk_r = float(np.mean(lnk_r_seeds))
                lnk_r_sd = seed_sd(lnk_r_seeds)
                lnk_rmse = float(np.mean(lnk_rmse_seeds))
                lnk_rmse_sd = seed_sd(lnk_rmse_seeds)
                lnk_p = np.nan if mn == 'ESM-MSR' else _one_sided_p(msr_lnk_reps - reps_map[f'{mn}||linked'])
            else:
                lnk_rho = lnk_rho_sd = lnk_r = lnk_r_sd = lnk_rmse = lnk_rmse_sd = lnk_p = np.nan

            # Also record per-WT mean rho on N >= 3 scaffolds
            ps_ge3_seeds = [
                float(np.nanmean(p04._scaffold_rho_per_seed(code_i64, n_scaf, p, y)[ge3_mask]))
                for p in plist
            ]
            ps_ge3 = float(np.mean(ps_ge3_seeds))
            ps_ge3_sd = seed_sd(ps_ge3_seeds)

            g10 = ge10_stats[mn]
            g10_p = np.nan if mn == 'ESM-MSR' else _one_sided_p(msr_ge10_reps - ge10_reps[mn])

            rows.append({
                'benchmark': bm, 'dataset_key': ds_key, 'model': mn,
                'n_variants': n_rows, 'n_scaffolds': n_scaf, 'n_scaffolds_ge3': int(ge3_mask.sum()),
                'n_scaffolds_ge10': n_scaf_ge10,
                'n_seeds': len(plist), 'B': B, 'kcal_linkable': (mn in KCAL_LINKABLE),
                'wt_fallback': wt_fallback_map.get(mn, False),
                'raw_rho': raw_rho, 'raw_rho_sd': raw_rho_sd,
                'raw_r': raw_r, 'raw_r_sd': raw_r_sd,
                'raw_rmse': raw_rmse, 'raw_rmse_sd': raw_rmse_sd, 'raw_p': raw_p,
                'linked_rho': lnk_rho, 'linked_rho_sd': lnk_rho_sd,
                'linked_r': lnk_r, 'linked_r_sd': lnk_r_sd,
                'linked_rmse': lnk_rmse, 'linked_rmse_sd': lnk_rmse_sd, 'linked_p': lnk_p,
                'per_wt_ge3_rho': ps_ge3, 'per_wt_ge3_rho_sd': ps_ge3_sd,
                'per_wt_ge10_rho': g10['rho'], 'per_wt_ge10_rho_sd': g10['rho_sd'],
                'per_wt_ge10_r': g10['r'], 'per_wt_ge10_r_sd': g10['r_sd'],
                'per_wt_ge10_rmse': g10['rmse'], 'per_wt_ge10_rmse_sd': g10['rmse_sd'],
                'per_wt_ge10_p': g10_p,
            })
            print(
                f"    {mn:26s} (s={len(plist)}{',wt_fb' if wt_fallback_map.get(mn) else ''}) | "
                f"raw: rho={raw_rho:.3f}±{raw_rho_sd if np.isfinite(raw_rho_sd) else 0:.3f} r={raw_r:.3f} rmse={raw_rmse:.3f} p={raw_p:.4f} | "
                f"lnk: rho={lnk_rho:.3f} r={lnk_r:.3f} rmse={lnk_rmse:.3f} | wt>=10: rho={g10['rho']:.3f} r={g10['r']:.3f} rmse={g10['rmse']:.3f}",
                flush=True,
            )

    out_csv = SUPPLEMENTARY_FIGS_DIR / 'tables' / '_ood_all_heldout_mgnify_rocklin.csv'
    atomic_to_csv(pd.DataFrame(rows), out_csv, index=False, float_format='%.6f')
    print(f'\nWrote {len(rows)} rows to {out_csv}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

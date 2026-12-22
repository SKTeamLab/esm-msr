#!/usr/bin/env python3
"""Supplementary Figure — Original/MSE vs. Tobit NLL Retrained Transfer Models on
Pooled & Deduplicated External Thermostability (n = 10,123 unique variants, 444 clusters).

Compares all four canonical transfer-learning families (ESM-MSR, Mutate Everything,
ThermoMPNN / -D, SPURS) under their non-Tobit baseline loss (MSE for ESM-MSR, ThermoMPNN,
and SPURS; Huber for Mutate Everything) versus retraining with ESM-MSR's noisy-floor Tobit
NLL (sigma_y = 0.28, mu_f = -0.14, sigma_f = 0.50 kcal/mol, including range-tagged training
variants) using joint [444 protein clusters x 3-seed] paired bootstraps (default B = 10,000):

  - Panel a: Overall RMSE on all 10,123 pooled & deduplicated variants (kcal/mol; lower is better)
  - Panel b: Strongly destabilizing RMSE (experimental ddG < -2 kcal/mol, n = 2,436; lower is better)
  - Panel c: Overall Spearman's rho on all 10,123 pooled & deduplicated variants
  - Panel d: Strongly destabilizing Spearman's rho (experimental ddG < -2 kcal/mol, n = 2,436)

Outputs (analysis/results/00_supplementary_figs/):
  - _tobit_baselines_thermostability.{png,pdf}
  - annotations/_tobit_baselines_thermostability.txt
  - source_data/_tobit_baselines_thermostability_summary.csv
  - pvalues/_tobit_baselines_thermostability_pvalues.csv
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.data import _align_id, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.paths import BASE, SUPPLEMENTARY_FIGS_DIR, TASKS, atomic_to_csv, atomic_write_text
from msr_analysis.stats import boot_pvalue
from pairwise_ensemble_heatmap import EXT12_DDG, MULTI_THERMO_SETS, _extract_model_seeds, canonical_thermo_id
from build_si_split_comparison_table import _PreSortedRanks, _weighted_spearman_presorted

TDIR = BASE / 'retrained' / 'tobit'
PARENT = {'s461': 's669', 'k2369': 'k3822', 'ptmuld': 'ptmul'}

_SPEARMAN_STATE: dict = {}


def _canon_mut(m: str) -> str:
    return ':'.join(sorted(str(m).strip().split(':')))


def _align_me_file(sp_ids: np.ndarray, sp_muts: np.ndarray, csv_path: Path) -> np.ndarray:
    """Align a Mutate Everything CSV to a spine (id like '1FVKA_C30S', mut like 'C30S')."""
    if not csv_path.exists():
        return np.full(len(sp_ids), np.nan, dtype=np.float64)
    df = pd.read_csv(csv_path, low_memory=False)
    pid = df['pdb_id'].astype(str).to_numpy()
    mi = df['mut_info'].astype(str).to_numpy()
    cmi = np.array([_canon_mut(m) for m in mi])
    sc = df['scores'].to_numpy(dtype=np.float64)  # stabilizing-positive (-ddg_pred)

    sp_pref = np.array([str(i).split('_')[0] for i in sp_ids])
    sp_cmut = np.array([_canon_mut(m) for m in sp_muts])
    k_raw = np.array([f'{p}__{m}' for p, m in zip(sp_pref, sp_muts)], dtype=object)
    k_can = np.array([f'{p}__{m}' for p, m in zip(sp_pref, sp_cmut)], dtype=object)
    f_raw = np.array([f'{a}__{b}' for a, b in zip(pid, mi)], dtype=object)
    f_can = np.array([f'{a}__{b}' for a, b in zip(pid, cmi)], dtype=object)
    al1 = _align_id(k_raw, f_raw, sc)
    al2 = _align_id(k_can, f_can, sc)
    return np.where(np.isfinite(al1), al1, al2)


def _load_me_tobit(ds: str, sp: pd.DataFrame, is_multi: bool) -> np.ndarray:
    """Load Mutate Everything Tobit (Stage 1 on singles, Stage 2 on multis) matching _load_me."""
    ids = sp['id'].astype(str).to_numpy(dtype=object)
    muts = sp['mut'].astype(str).to_numpy()
    stage = 'st2' if is_multi else 'st1'
    arrs = []
    for sd in (1, 2, 3):
        if ds in PARENT:
            par_ds = PARENT[ds]
            t = pd.read_csv(TASKS / f'{par_ds}.csv.gz', usecols=['id', 'mut_type'], low_memory=False)
            p_ids = t['id'].astype(str).to_numpy(dtype=object)
            p_muts = t['mut_type'].astype(str).to_numpy()
            p_val = _align_me_file(p_ids, p_muts, TDIR / f'me_tobit_{stage}_s{sd}' / f'results_{par_ds}.csv')
            al = _align_id(ids, p_ids, p_val)
        else:
            al = _align_me_file(ids, muts, TDIR / f'me_tobit_{stage}_s{sd}' / f'results_{ds}.csv')
        syn = np.array([bool(re.fullmatch(r'([A-Z])\d+\1', str(m).strip())) for m in muts], dtype=bool)
        if syn.any():
            al = np.where(syn & ~np.isfinite(al), 0.0, al)
        arrs.append(al)
    return np.vstack(arrs)


def _load_tmpnn_tobit(ds: str, sp: pd.DataFrame, is_multi: bool) -> np.ndarray:
    ids = sp['id'].astype(str).to_numpy(dtype=object)
    n1 = (sp['n_mut'] == 1).to_numpy()
    arrs = []
    for sd in (1, 2, 3):
        df = pd.read_csv(TDIR / f'thermompnn_tobit_s{sd}' / f'external_{ds}.csv', low_memory=False)
        fid = df['id'].astype(str).to_numpy(dtype=object)
        sa = _align_id(ids, fid, df['pred_single_additive'].to_numpy(dtype=np.float64))
        cb = _align_id(ids, fid, df['pred_combined'].to_numpy(dtype=np.float64))
        arrs.append(sa if not is_multi else np.where(n1, sa, cb))
    return np.vstack(arrs)


def _load_spurs_tobit(ds: str, sp: pd.DataFrame, is_multi: bool) -> np.ndarray:
    ids = sp['id'].astype(str).to_numpy(dtype=object)
    n1 = (sp['n_mut'] == 1).to_numpy()
    arrs = []
    for sd in (1, 2, 3):
        df = pd.read_csv(TDIR / f'spurs_tobit_s{sd}' / f'external_{ds}.csv', low_memory=False)
        fid = df['id'].astype(str).to_numpy(dtype=object)
        sa = _align_id(ids, fid, df['SPURS_single_additive'].to_numpy(dtype=np.float64))
        mu = _align_id(ids, fid, df['SPURS_multi'].to_numpy(dtype=np.float64))
        arrs.append(sa if not is_multi else np.where(n1, sa, mu))
    return np.vstack(arrs)


def _load_msr(ds: str, sp: pd.DataFrame, fam: str, is_multi: bool) -> np.ndarray:
    ff = load_final_frame(ds, families=[fam])
    n1 = (sp['n_mut'] == 1).to_numpy()
    wt = ff.preds[f'{fam}:wt']
    if not is_multi or f'{fam}:comb' not in ff.preds:
        return wt.astype(np.float64)
    return np.where(n1[None, :], wt, ff.preds[f'{fam}:comb']).astype(np.float64)


def _fmt_p(p: float, B_val: int) -> str:
    floor = 1.0 / (B_val + 1.0)
    if p <= floor + 1e-12:
        if B_val >= 10000:
            return 'p < 1e-4'
        if B_val >= 1000:
            return 'p < 1e-3'
        return f'p < {floor:.4f}'.rstrip('0')
    if p < 1e-3:
        return f'p = {p:.4f}'
    if p < 0.01:
        return f'p = {p:.3f}'
    return f'p = {p:.2f}'


def _cluster_sufficient_stats(
    A: np.ndarray, y: np.ndarray, inv_sub: np.ndarray, n_cl: int,
    cl_counts: np.ndarray, sw_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized cluster x 3-seed bootstrap for Pearson r, RMSE, and slope(pred ~ exp)."""
    B = cl_counts.shape[0]
    ns = A.shape[0]
    # Per-cluster sufficient stats across global n_cl clusters
    n_c = np.bincount(inv_sub, minlength=n_cl).astype(np.float64)
    sy_c = np.bincount(inv_sub, weights=y, minlength=n_cl)
    sy2_c = np.bincount(inv_sub, weights=y * y, minlength=n_cl)

    N_b = cl_counts @ n_c  # (B,)
    Sy_b = cl_counts @ sy_c
    Sy2_b = cl_counts @ sy2_c
    my_b = Sy_b / N_b
    vy_b = np.maximum(Sy2_b - N_b * my_b * my_b, 0.0)

    rep_r = np.zeros(B, dtype=np.float64)
    rep_rmse = np.zeros(B, dtype=np.float64)
    rep_slope = np.zeros(B, dtype=np.float64)

    for s in range(ns):
        x = A[s]
        sx_c = np.bincount(inv_sub, weights=x, minlength=n_cl)
        sx2_c = np.bincount(inv_sub, weights=x * x, minlength=n_cl)
        sxy_c = np.bincount(inv_sub, weights=x * y, minlength=n_cl)
        e = x - y
        se2_c = np.bincount(inv_sub, weights=e * e, minlength=n_cl)

        Sx_b = cl_counts @ sx_c
        Sx2_b = cl_counts @ sx2_c
        Sxy_b = cl_counts @ sxy_c
        Se2_b = cl_counts @ se2_c

        mx_b = Sx_b / N_b
        vx_b = np.maximum(Sx2_b - N_b * mx_b * mx_b, 0.0)
        cov_b = Sxy_b - N_b * mx_b * my_b

        ws = sw_mat[:, s]
        with np.errstate(divide='ignore', invalid='ignore'):
            r_s = np.where((vx_b > 0) & (vy_b > 0), cov_b / np.sqrt(vx_b * vy_b), np.nan)
            sl_s = np.where(vy_b > 0, cov_b / vy_b, np.nan)
            rmse_s = np.sqrt(np.maximum(Se2_b / N_b, 0.0))
        rep_r += ws * r_s
        rep_slope += ws * sl_s
        rep_rmse += ws * rmse_s
    return rep_r, rep_rmse, rep_slope


def _spearman_chunk_worker(b_range: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    b0, b1 = b_range
    st = _SPEARMAN_STATE
    cl_counts = st['cl_counts']
    inv_sub = st['inv_sub']
    pre_y = st['pre_y']
    pre_x_list = st['pre_x_list']  # list over arms of [3 pre_x]
    sw_list = st['sw_list']        # list over arms of (B, 3)
    n_arms = len(pre_x_list)
    out = np.empty((b1 - b0, n_arms), dtype=np.float64)
    for idx_b, b in enumerate(range(b0, b1)):
        w = cl_counts[b, inv_sub].astype(np.float64)
        for ai in range(n_arms):
            wb = sw_list[ai][b]
            px = pre_x_list[ai]
            val = 0.0
            for s in range(3):
                if wb[s] > 0.0:
                    val += wb[s] * _weighted_spearman_presorted(px[s], pre_y, w)
            out[idx_b, ai] = val
    return b0, b1, out


def _boot_spearman_parallel(
    arrays: list[np.ndarray], y: np.ndarray, inv_sub: np.ndarray,
    cl_counts: np.ndarray, sw_list: list[np.ndarray], procs: int,
) -> np.ndarray:
    """Compute (B, n_arms) weighted Spearman's rho using fork-pool workers."""
    B = cl_counts.shape[0]
    n_arms = len(arrays)
    pre_y = _PreSortedRanks(y)
    pre_x_list = [[_PreSortedRanks(A[s]) for s in range(3)] for A in arrays]

    _SPEARMAN_STATE.clear()
    _SPEARMAN_STATE.update(
        cl_counts=cl_counts, inv_sub=inv_sub, pre_y=pre_y,
        pre_x_list=pre_x_list, sw_list=sw_list,
    )
    chunk = max(50, B // max(procs * 4, 1))
    ranges = [(i, min(i + chunk, B)) for i in range(0, B, chunk)]
    res = np.empty((B, n_arms), dtype=np.float64)
    try:
        if procs > 1 and len(ranges) > 1:
            with get_context('fork').Pool(procs) as pool:
                for b0, b1, block in pool.map(_spearman_chunk_worker, ranges):
                    res[b0:b1] = block
        else:
            for r in ranges:
                b0, b1, block = _spearman_chunk_worker(r)
                res[b0:b1] = block
    finally:
        _SPEARMAN_STATE.clear()
    return res


def _build_annotation(B: int, summary_map: dict, paired_map: dict) -> str:
    def _line(sub_key: str, m_nm: str, fam: str, fmt: str = '{:.3f}', dfmt: str = '{:+.3f}') -> str:
        po = summary_map[(sub_key, m_nm, fam, 'orig')]
        pt = summary_map[(sub_key, m_nm, fam, 'tobit')]
        pr = paired_map[(sub_key, m_nm, fam)]
        return (
            f"    - {fam}: {fmt.format(po)} -> {fmt.format(pt)} "
            f"(Δ = {dfmt.format(pr['delta'])}, 95% CI [{dfmt.format(pr['lo'])}, {dfmt.format(pr['hi'])}], {_fmt_p(pr['p_two'], B)})"
        )

    s_rmse_parts = ', '.join(
        f"{f} {summary_map[('singles', 'rmse', f, 'orig')]:.3f} -> {summary_map[('singles', 'rmse', f, 'tobit')]:.3f}"
        for f in ('ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS')
    )

    return (
        "Supplementary Figure — Original/MSE vs. Tobit NLL Retrained Transfer Models on Pooled External Thermostability (n = 10,123)\n"
        "===========================================================================================================================\n\n"
        "Evaluates whether retraining transfer-learning stability models with ESM-MSR's noisy-floor Tobit NLL\n"
        "(sigma_y = 0.28, mu_f = -0.14, sigma_f = 0.50 kcal/mol, including the 13,573 lower-bounded [< -1] and\n"
        "259 upper-bounded [> +5] range-tagged MegaScale training rows) improves physical calibration and tail accuracy\n"
        "on the Figure 3d pooled and mean-deduplicated 12-set experimental ΔΔG benchmark (9 single-mutant sets:\n"
        "Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754; 3 multi-mutant sets: PTMUL, PTMUL-D, M1261;\n"
        "n = 10,123 unique (PDB_chain, sorted-mutation) variants [8,652 singles + 1,471 multi-mutants] across 444\n"
        "protein clusters; 3/3 complete seeds for every model and loss condition). Singles-trained views are applied\n"
        "to single-mutant sets and multi-mutant views to PTMUL, PTMUL-D, and M1261. For ESM-MSR, the canonical naive\n"
        "MSE (no rank) ablation (plain MSE without ListMLE rank loss and excluding range-tagged cells) is compared\n"
        "against default Tobit NLL ESM-MSR. Error bars and paired comparisons use joint [444 protein clusters ×\n"
        f"independent 3-seed] bootstraps (B = {B:,}; two-sided paired p-values shown above brackets; green bold =\n"
        "significant improvement with 95% CI excluding 0).\n\n"
        "Panels:\n"
        "  - a. Full pooled RMSE on all 10,123 variants (kcal/mol; lower is better). Overall RMSE is flat or modestly\n"
        "       improved across families because large bias reductions in the strongly destabilizing tail (panel b) and\n"
        f"       on single mutants ({s_rmse_parts} kcal/mol) trade off against wider prediction dispersion (lower shrinkage\n"
        "       toward the mean) on moderately destabilizing (-2 <= ΔΔG <= 0), stabilizing (ΔΔG > 0), and multi-mutant sets:\n"
        + '\n'.join(_line('all_10123', 'rmse', f, '{:.3f}', '{:+.3f}') for f in ('ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS')) + '\n\n'
        "  - b. Strongly destabilizing RMSE (experimental ΔΔG < -2 kcal/mol, n = 2,436; lower is better). In the\n"
        "       regime below MegaScale's ~0 kcal/mol unfolding floor, Tobit NLL significantly lowers RMSE across all\n"
        "       four families while ESM-MSR retains the lowest error:\n"
        + '\n'.join(_line('destab_lt_m2', 'rmse', f, '{:.2f}', '{:+.2f}') for f in ('ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS')) + '\n\n'
        "  - c. Full pooled Spearman's ρ on all 10,123 variants (higher is better). Overall rank correlation is\n"
        "       preserved or improved under Tobit NLL across all four transfer-learning families, with ESM-MSR\n"
        "       achieving the highest overall ranking:\n"
        + '\n'.join(_line('all_10123', 'spearman_rho', f) for f in ('ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS')) + '\n\n'
        "  - d. Strongly destabilizing Spearman's ρ (experimental ΔΔG < -2 kcal/mol, n = 2,436; higher is better).\n"
        "       Ranking within strongly destabilizing variants improves across models under Tobit NLL while\n"
        "       ESM-MSR remains highest overall:\n"
        + '\n'.join(_line('destab_lt_m2', 'spearman_rho', f) for f in ('ESM-MSR', 'Mutate Everything', 'ThermoMPNN', 'SPURS')) + '\n'
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=415)
    ap.add_argument('--procs', type=int, default=8)
    args = ap.parse_args()

    B = int(args.B)
    FAM_SPECS = [
        ('ESM-MSR', 'Naive MSE vs. Tobit', M.color('ESM-MSR')),
        ('Mutate Everything', 'Huber vs. Tobit', M.color('MutateEverything')),
        ('ThermoMPNN', 'MSE vs. Tobit', M.color('ThermoMPNN')),
        ('SPURS', 'MSE vs. Tobit', M.color('SPURS')),
    ]
    ARMS = [(fam, k) for fam, _, _ in FAM_SPECS for k in ('orig', 'tobit')]

    meta_parts = []
    pred_parts = {(fam, kind, s): [] for fam, kind in ARMS for s in range(3)}

    print(f'[tobit_thermo] Loading EXT12 datasets identically to Figure 3d (B={B:,})...', flush=True)
    for ds in EXT12_DDG:
        is_multi = ds in MULTI_THERMO_SETS
        fr = load_frame(ds, heldout=True)
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
        meta_parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'n_mut': sp['n_mut'].to_numpy()[use],
            'y': sp['y'].to_numpy(np.float64)[use],
        }))
        arr_map = {
            ('ESM-MSR', 'orig'):            _load_msr(ds, sp, 'FINAL_p0_naive_norank', is_multi)[:, use],
            ('ESM-MSR', 'tobit'):           _extract_model_seeds(fr, 'ESM-MSR', singles_only=not is_multi, tobit_msr=False)[:, use],
            ('Mutate Everything', 'orig'):  _extract_model_seeds(fr, 'MutateEverything', singles_only=not is_multi, tobit_msr=False)[:, use],
            ('Mutate Everything', 'tobit'): _load_me_tobit(ds, sp, is_multi)[:, use],
            ('ThermoMPNN', 'orig'):         _extract_model_seeds(fr, 'ThermoMPNN', singles_only=not is_multi, tobit_msr=False)[:, use],
            ('ThermoMPNN', 'tobit'):        _load_tmpnn_tobit(ds, sp, is_multi)[:, use],
            ('SPURS', 'orig'):              _extract_model_seeds(fr, 'SPURS', singles_only=not is_multi, tobit_msr=False)[:, use],
            ('SPURS', 'tobit'):             _load_spurs_tobit(ds, sp, is_multi)[:, use],
        }
        n_use = int(use.sum())
        for (fam, kind), A in arr_map.items():
            covs = [int(np.isfinite(A[s]).sum()) for s in range(3)]
            assert all(c == n_use for c in covs), f'Incomplete coverage {ds} {fam} {kind}: {covs}/{n_use}'
            for s in range(3):
                pred_parts[(fam, kind, s)].append(A[s])

    meta = pd.concat(meta_parts, ignore_index=True)
    agg_spec = {'cluster': ('cluster', 'first'), 'n_mut': ('n_mut', 'first'), 'y': ('y', 'mean')}
    for (fam, kind, s), lst in pred_parts.items():
        col = f'__{fam}__{kind}__s{s}'
        meta[col] = np.concatenate(lst)
        agg_spec[col] = (col, 'mean')
    dedup = meta.groupby('id', sort=False).agg(**agg_spec).reset_index()

    y_all = dedup['y'].to_numpy(np.float64)
    nm_all = dedup['n_mut'].to_numpy(int)
    cl_all = dedup['cluster'].astype(str).to_numpy()
    u_cl, inv_cl = np.unique(cl_all, return_inverse=True)
    n_cl = len(u_cl)
    assert len(dedup) == 10123 and n_cl == 444, f'Unexpected pool size: {len(dedup)}, {n_cl}'
    print(f'[tobit_thermo] Pool verified: n={len(dedup):,} (singles={(nm_all==1).sum():,}, multis={(nm_all>1).sum():,}), {n_cl} clusters; 3/3 seeds 100% complete.', flush=True)

    rng = np.random.default_rng(args.seed)
    cl_counts = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B)
    seed_w = {arm: rng.multinomial(3, [1/3, 1/3, 1/3], size=B) / 3.0 for arm in ARMS}

    SUBSETS = [
        ('all_10123', 'All pooled (n = 10,123)', np.ones(len(dedup), dtype=bool)),
        ('singles', 'Singles (n = 8,652)', nm_all == 1),
        ('multis', 'Multi-mutants (n = 1,471)', nm_all > 1),
        ('destab_lt_m2', 'Strongly destab. (ΔΔG < −2, n = 2,436)', y_all < -2.0),
        ('mid_m2_to_0', 'Moderately destab. (−2 ≤ ΔΔG ≤ 0, n = 4,982)', (y_all >= -2.0) & (y_all <= 0.0)),
        ('stab_gt_0', 'Stabilizing (ΔΔG > 0, n = 2,705)', y_all > 0.0),
    ]

    summary_rows = []
    pval_rows = []
    boot_store = {}
    summary_map = {}
    paired_map = {}

    for sub_key, sub_lbl, mask in SUBSETS:
        y = y_all[mask]
        inv_sub = inv_cl[mask]
        n_sub = int(mask.sum())
        n_cl_sub = int(len(np.unique(inv_sub)))
        arrays = [
            np.vstack([dedup[f'__{fam}__{kind}__s{s}'].to_numpy(np.float64)[mask] for s in range(3)])
            for fam, kind in ARMS
        ]
        sw_list = [seed_w[arm] for arm in ARMS]

        # Vectorized Pearson r, RMSE, slope(pred ~ y) via exact per-cluster sufficient stats
        suf_reps = {}
        for (fam, kind), A, sw_m in zip(ARMS, arrays, sw_list):
            rep_r, rep_rmse, rep_slope = _cluster_sufficient_stats(A, y, inv_sub, n_cl, cl_counts, sw_m)
            suf_reps[(fam, kind)] = {'pearson_r': rep_r, 'rmse': rep_rmse, 'slope_p_on_y': rep_slope}

        # Exact parallel weighted Spearman's rho
        print(f'  [boot] {sub_key:12s} (n={n_sub:5d}, {n_cl_sub:3d} clusters): running Spearman B={B:,} on {args.procs} procs...', flush=True)
        rep_rho_mat = _boot_spearman_parallel(arrays, y, inv_sub, cl_counts, sw_list, procs=args.procs)

        for ai, ((fam, kind), A) in enumerate(zip(ARMS, arrays)):
            ps_map = {
                'spearman_rho': [float(spearmanr(A[s], y)[0]) for s in range(3)],
                'pearson_r':    [float(pearsonr(A[s], y)[0]) for s in range(3)],
                'rmse':         [float(np.sqrt(np.mean((A[s] - y) ** 2))) for s in range(3)],
                'slope_p_on_y': [float(np.polyfit(y, A[s], 1)[0]) for s in range(3)],
            }
            ps_bias = [float(np.mean(A[s] - y)) for s in range(3)]
            ps_sd = [float(np.std(A[s])) for s in range(3)]

            reps_map = {
                'spearman_rho': rep_rho_mat[:, ai],
                'pearson_r':    suf_reps[(fam, kind)]['pearson_r'],
                'rmse':         suf_reps[(fam, kind)]['rmse'],
                'slope_p_on_y': suf_reps[(fam, kind)]['slope_p_on_y'],
            }

            for m_nm in ('spearman_rho', 'pearson_r', 'rmse', 'slope_p_on_y'):
                ps_v = ps_map[m_nm]
                pt = float(np.mean(ps_v))
                reps = reps_map[m_nm]
                lo, hi = np.percentile(reps, [2.5, 97.5])
                boot_store[(sub_key, m_nm, fam, kind)] = (pt, ps_v, reps)
                summary_map[(sub_key, m_nm, fam, kind)] = pt
                summary_rows.append(dict(
                    subset=sub_key, subset_label=sub_lbl, n_variants=n_sub, n_clusters=n_cl_sub,
                    metric=m_nm, model=fam, variant=kind, n_seeds=3, B=B,
                    value=pt, ci_lo=float(lo), ci_hi=float(hi),
                    seed1=ps_v[0], seed2=ps_v[1], seed3=ps_v[2],
                    mean_bias=float(np.mean(ps_bias)) if m_nm == 'rmse' else np.nan,
                    pred_sd=float(np.mean(ps_sd)) if m_nm == 'slope_p_on_y' else np.nan,
                ))

        # Paired Tobit - Orig comparisons
        for fam, _, _ in FAM_SPECS:
            for m_nm in ('spearman_rho', 'pearson_r', 'rmse', 'slope_p_on_y'):
                pt_o, _, rep_o = boot_store[(sub_key, m_nm, fam, 'orig')]
                pt_t, _, rep_t = boot_store[(sub_key, m_nm, fam, 'tobit')]
                diff = rep_t - rep_o
                delta = pt_t - pt_o
                lo, hi = np.percentile(diff, [2.5, 97.5])
                p_two = boot_pvalue(diff, alternative='two-sided')
                p_gt = boot_pvalue(diff, alternative='greater')
                p_lt = boot_pvalue(diff, alternative='less')
                paired_map[(sub_key, m_nm, fam)] = dict(delta=delta, lo=float(lo), hi=float(hi), p_two=float(p_two))
                pval_rows.append(dict(
                    comparison_type='tobit_minus_orig', subset=sub_key, subset_label=sub_lbl,
                    n_variants=n_sub, n_clusters=n_cl_sub, metric=m_nm, model=fam, B=B,
                    orig_val=pt_o, tobit_val=pt_t, delta=delta,
                    ci_lo=float(lo), ci_hi=float(hi), p_two=float(p_two), p_gt=float(p_gt), p_lt=float(p_lt),
                ))

        # Paired ESM-MSR (Tobit) vs Tobit baselines
        for fam, _, _ in FAM_SPECS[1:]:
            for m_nm in ('spearman_rho', 'pearson_r', 'rmse', 'slope_p_on_y'):
                pt_m, _, rep_m = boot_store[(sub_key, m_nm, 'ESM-MSR', 'tobit')]
                pt_b, _, rep_b = boot_store[(sub_key, m_nm, fam, 'tobit')]
                diff = rep_m - rep_b
                delta = pt_m - pt_b
                lo, hi = np.percentile(diff, [2.5, 97.5])
                p_two = boot_pvalue(diff, alternative='two-sided')
                p_gt = boot_pvalue(diff, alternative='greater')
                p_lt = boot_pvalue(diff, alternative='less')
                pval_rows.append(dict(
                    comparison_type='esm_msr_tobit_minus_baseline_tobit', subset=sub_key, subset_label=sub_lbl,
                    n_variants=n_sub, n_clusters=n_cl_sub, metric=m_nm, model=f'ESM-MSR vs {fam}', B=B,
                    orig_val=pt_b, tobit_val=pt_m, delta=delta,
                    ci_lo=float(lo), ci_hi=float(hi), p_two=float(p_two), p_gt=float(p_gt), p_lt=float(p_lt),
                ))

    # Plot 2x2 clean SI figure (no embedded title/caption)
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial'],
        'axes.edgecolor': '#222222',
        'axes.linewidth': 0.9,
        'xtick.color': '#222222',
        'ytick.color': '#222222',
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), facecolor='white')
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.095, wspace=0.22, hspace=0.34)

    panel_specs = [
        (axes[0, 0], 'a', 'all_10123', 'rmse',
         'Full pooled external thermostability\nRMSE (kcal/mol, n = 10,123; lower is better)',
         (1.25, 2.30), False, True),
        (axes[0, 1], 'b', 'destab_lt_m2', 'rmse',
         'Strongly destabilizing variants (ΔΔG < −2)\nRMSE (kcal/mol, n = 2,436; lower is better)',
         (1.60, 3.45), False, True),
        (axes[1, 0], 'c', 'all_10123', 'spearman_rho',
         "Full pooled external thermostability\nSpearman's ρ (n = 10,123)",
         (0.45, 0.80), True, False),
        (axes[1, 1], 'd', 'destab_lt_m2', 'spearman_rho',
         "Strongly destabilizing variants (ΔΔG < −2)\nSpearman's ρ (n = 2,436)",
         (0.15, 0.56), True, False),
    ]

    x = np.arange(len(FAM_SPECS))
    w = 0.35

    for ax, letter, sub_key, m_nm, ylabel, ylim, higher_better, is_rmse in panel_specs:
        ax.grid(axis='y', color='#e4e4e4', lw=0.7, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(*ylim)
        yrange = ylim[1] - ylim[0]

        for i, (fam, sub_lbl, col) in enumerate(FAM_SPECS):
            xo, xt = x[i] - w / 2.0 - 0.015, x[i] + w / 2.0 + 0.015
            po, pso, repo = boot_store[(sub_key, m_nm, fam, 'orig')]
            pt, pst, rept = boot_store[(sub_key, m_nm, fam, 'tobit')]
            lo_o, hi_o = np.percentile(repo, [2.5, 97.5])
            lo_t, hi_t = np.percentile(rept, [2.5, 97.5])

            ax.bar(xo, po, width=w, color=col, alpha=0.52, edgecolor=col, lw=1.2, hatch='///', zorder=2)
            ax.bar(xt, pt, width=w, color=col, alpha=0.94, edgecolor='#1a1a1a', lw=1.0, zorder=2)

            ax.errorbar(xo, po, yerr=[[max(0.0, po - lo_o)], [max(0.0, hi_o - po)]],
                        fmt='none', ecolor='#a61c1c', elinewidth=1.4, capsize=3.5, capthick=1.2, zorder=4)
            ax.errorbar(xt, pt, yerr=[[max(0.0, pt - lo_t)], [max(0.0, hi_t - pt)]],
                        fmt='none', ecolor='#a61c1c', elinewidth=1.4, capsize=3.5, capthick=1.2, zorder=4)

            for xpos, ps_vals in ((xo, pso), (xt, pst)):
                offs = np.linspace(-0.085, 0.085, len(ps_vals))
                ax.scatter(xpos + offs, ps_vals, s=22, facecolor='white', edgecolor='#1a1a1a', lw=0.9, zorder=5)

            val_fmt = '{:.2f}' if is_rmse else '{:.3f}'
            top_o = max(hi_o, max(pso))
            top_t = max(hi_t, max(pst))
            ax.text(xo, top_o + 0.015 * yrange, val_fmt.format(po), ha='center', va='bottom', fontsize=8.4, color='#333333')
            ax.text(xt, top_t + 0.015 * yrange, val_fmt.format(pt), ha='center', va='bottom', fontsize=8.4, fontweight='bold', color='#111111')

            pr = paired_map[(sub_key, m_nm, fam)]
            delta, ci_lo, ci_hi, p_two = pr['delta'], pr['lo'], pr['hi'], pr['p_two']
            sig = (ci_lo > 0) or (ci_hi < 0)
            improved = (delta > 0) if higher_better else (delta < 0)
            brk_col = '#146b3a' if (sig and improved) else ('#a93226' if (sig and not improved) else '#444444')

            y_brk = max(top_o, top_t) + 0.088 * yrange
            h_brk = 0.024 * yrange
            ax.plot([xo, xo, xt, xt], [y_brk, y_brk + h_brk, y_brk + h_brk, y_brk], color='#222222', lw=0.95, zorder=5)
            if is_rmse:
                d_str = 'Δ = 0.00' if abs(delta) < 0.005 else f'Δ = {delta:+.2f}'
            else:
                d_str = f'Δ = {delta:+.3f}'
            ax.text(0.5 * (xo + xt), y_brk + h_brk + 0.012 * yrange, f'{d_str}\n({_fmt_p(p_two, B)})',
                    ha='center', va='bottom', fontsize=8.2,
                    fontweight='bold' if sig else 'normal', color=brk_col)

        ax.set_xticks(x)
        ax.set_xticklabels([f'{fam}\n({sub_lbl})' for fam, sub_lbl, _ in FAM_SPECS], fontsize=8.9)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.text(-0.12, 1.05, letter, transform=ax.transAxes, fontsize=14.5, fontweight='bold', va='bottom', ha='left')

    leg_handles = [
        Patch(facecolor='#777777', alpha=0.52, edgecolor='#444444', hatch='///', lw=1.1, label='Original / MSE loss'),
        Patch(facecolor='#444444', alpha=0.94, edgecolor='#1a1a1a', lw=1.0, label='Tobit NLL (default for ESM-MSR)'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor='#1a1a1a', markersize=5.5, label='Individual seeds (n = 3)'),
        Line2D([0], [0], color='#a61c1c', lw=1.6, label=f'95% CI (444 clusters × seed, B = {B:,})'),
    ]
    fig.legend(handles=leg_handles, loc='upper center', bbox_to_anchor=(0.52, 0.985),
               ncol=4, frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8.6)

    supp_dir = SUPPLEMENTARY_FIGS_DIR
    supp_dir.mkdir(parents=True, exist_ok=True)
    stem = supp_dir / '_tobit_baselines_thermostability'
    style.save(fig, stem)
    plt.close(fig)

    atomic_to_csv(pd.DataFrame(summary_rows), supp_dir / 'source_data' / '_tobit_baselines_thermostability_summary.csv', index=False)
    atomic_to_csv(pd.DataFrame(pval_rows), supp_dir / 'pvalues' / '_tobit_baselines_thermostability_pvalues.csv', index=False)
    atomic_write_text(supp_dir / 'annotations' / '_tobit_baselines_thermostability.txt', _build_annotation(B, summary_map, paired_map))
    print(f'[tobit_thermo] Saved {stem}.png/.pdf + source_data + pvalues + annotation (B={B:,})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build Extended Data Figs. 4 & 5 (3-Objective Pareto: External Thermo 12 x Held-out Domainome 436 x ProteinGym Func-3 121)
with ESMC-MSR models (ESMC-600M-MSR, ESMC-600M-MSR σ=0.5, ESMC-6B-MSR, ESMC-6B-MSR σ=0.5) participating
directly in all pairwise linear ensembles (12 ensemble models -> C(12, 2) = 66 pairs; Val-SD standardized),
PLUS a clean no-ensemble single-model counterpart (all 15 single models with 95% CIs).

Matches main Figure 3d color scheme (ESMC-600M*: gold #c48f00/#b57f00; ESMC-6B*: deep berry #ad1457/#880e4f),
shows deployed WT/dual-view hybrid filled markers only for all ESMC models, unclips ESMC-6B (xlim[0]=0.268),
and computes the dashed single-model 2D Pareto staircase dynamically over all 15 plotted single models.

Outputs (clean Rule-7 images; default --out_dir = 00_extended_data_figs):
  analysis/results/00_extended_data_figs/extended_data_fig4.{png,pdf}  (15 single models, no ensembles)
  analysis/results/00_extended_data_figs/extended_data_fig5.{png,pdf}  (66 pairwise ensembles + frontier/source singles)
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_SCRIPTS = Path(__file__).resolve().parent
_ANALYSIS = _SCRIPTS.parent
_REPO = _ANALYSIS.parent
for _p in (str(_REPO / 'src'), str(_ANALYSIS), str(_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M, style
from msr_analysis.data import load_frame
from msr_analysis.paths import (
    EXTENDED_DATA_FIGS_DIR,
    MSR_ROOT,
    P0,
    RETRAINED,
    atomic_pickle_dump,
    atomic_to_csv,
    atomic_write_text,
    resolve_bench_family_dir,
    results_dir,
    runner_folder,
)
from msr_analysis.proteingym import pgym_reference
from _si_esm3_loaders import (
    ESMC6B_MSR_NAME,
    ESMC6B_MSR_S05_NAME,
    ESMC6B_ZS_NAME,
    ESMC_MSR_NAME,
    ESMC_MSR_S05_NAME,
    ESMC_ZS_NAME,
    ESM3_M_NAME,
    load_model_on_frame,
)
from pareto_3obj_thermo_dom_func3 import (
    CLEAN8_MODELS,
    DISPLAY_NAME,
    EXT12_DDG,
    FUNC3_CATS,
    MIN_N,
    MODALITY_MARKER,
    MULTI_THERMO_SETS,
    _label_color,
    _model_color,
    _pareto_nd_mask,
    _staircase_coords,
    canonical_thermo_id,
)
from pairwise_ensemble_heatmap import _weighted_spearman_fast
from pareto_thermo_vs_nonstab_pgym import (
    _eval_pair_weights,
    _extract_model_seeds,
    _fast_spearman_ry,
    _load_pgym_valsd_preds,
    _prep_y_ranks,
    fit_all_val_zmatch,
)

ESMC_ENS_MODELS = [ESMC_MSR_NAME, ESMC_MSR_S05_NAME, ESMC6B_MSR_NAME, ESMC6B_MSR_S05_NAME]
ALL12_MODELS = list(CLEAN8_MODELS) + ESMC_ENS_MODELS
ZS_OVERLAY_MODELS = [ESM3_M_NAME, ESMC_ZS_NAME, ESMC6B_ZS_NAME]

DISPLAY_12 = dict(DISPLAY_NAME)
DISPLAY_12.update({
    ESMC_MSR_NAME: 'ESMC-600M-MSR',
    ESMC_MSR_S05_NAME: 'ESMC-600M-MSR σ = 0.5',
    ESMC6B_MSR_NAME: 'ESMC-6B-MSR',
    ESMC6B_MSR_S05_NAME: 'ESMC-6B-MSR σ = 0.5',
    ESM3_M_NAME: 'ESM3-medium',
    ESMC_ZS_NAME: 'ESMC-600M',
    ESMC6B_ZS_NAME: 'ESMC-6B',
})

SHORT_LBL = {
    'ESM-MSR': 'ESM-MSR',
    'ESM-MSR σ=0.5': 'ESM-MSR σ=0.5',
    'MutateEverything': 'ME',
    'SPURS': 'SPURS',
    'ThermoMPNN': 'ThermoMPNN',
    'ESM3-small-open': 'ESM3-small-open',
    'ProteinMPNN': 'ProteinMPNN',
    'ProSST': 'ProSST',
    ESMC_MSR_NAME: 'ESMC-600M-MSR',
    ESMC_MSR_S05_NAME: 'ESMC-600M-MSR σ=0.5',
    ESMC6B_MSR_NAME: 'ESMC-6B-MSR',
    ESMC6B_MSR_S05_NAME: 'ESMC-6B-MSR σ=0.5',
}

MARKER_12 = dict(MODALITY_MARKER)
MARKER_12.update({
    ESMC_MSR_NAME: 's',
    ESMC_MSR_S05_NAME: 's',
    ESMC6B_MSR_NAME: 's',
    ESMC6B_MSR_S05_NAME: 's',
    ESM3_M_NAME: '^',
    ESMC_ZS_NAME: '^',
    ESMC6B_ZS_NAME: '^',
})

# Prefer unmasked prediction CSV over skip_reverse CSV when both exist
def _pick_esmc_bench_csv(fam: str, sg: str, ds: str, s: int) -> Path:
    b = resolve_bench_family_dir(runner_folder(ds), fam, s)
    hits = sorted(
        b.glob(f'best.ckpt_sigma{sg}_*predictions*.csv'),
        key=lambda p: ('skip_reverse' in p.name, p.name),
    )
    if not hits:
        raise FileNotFoundError(f'Missing {fam} s{s} sigma={sg} on {ds} under {b}')
    return hits[0]


def _esmc_fam_sg(m: str) -> tuple[str, str]:
    if m == ESMC_MSR_NAME:
        return 'FINAL_p0_esmc600m', '1.0'
    if m == ESMC_MSR_S05_NAME:
        return 'FINAL_p0_esmc600m', '0.5'
    if m == ESMC6B_MSR_NAME:
        return 'FINAL_p0_esmc6b', '1.0'
    if m == ESMC6B_MSR_S05_NAME:
        return 'FINAL_p0_esmc6b', '0.5'
    raise ValueError(f'Not an ESMC ensemble model: {m}')


def _read_esmc_frame_seeds(fr, m: str, ds: str, *, singles_only: bool) -> np.ndarray:
    """Return (3, N) aligned raw latent predictions (wt or dep) on frame `fr`."""
    fam, sg = _esmc_fam_sg(m)
    sp = fr.spine
    ids = sp['id'].astype(str).to_numpy()
    out = []
    for s in (1, 2, 3):
        fp = _pick_esmc_bench_csv(fam, sg, ds, s)
        hdr = set(pd.read_csv(fp, nrows=0).columns)
        col = 'wt_lora_pred' if (singles_only or 'combined_pred' not in hdr) else 'combined_pred'
        d = pd.read_csv(fp, usecols=['id', col], low_memory=False)
        lut = dict(zip(d['id'].astype(str), d[col].to_numpy(dtype=np.float64)))
        out.append(np.array([lut.get(k, np.nan) for k in ids], dtype=np.float64))
    return np.vstack(out)


def _fit_val_sd_esmc(fr_val, models: list[str]) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    """Fit Val-SD linear standardization (a, b) = (1/sd, -mean/sd) on MegaScale-val for all 12 models."""
    cal_s = fit_all_val_zmatch(fr_val, list(CLEAN8_MODELS), singles_only=True)
    cal_a = fit_all_val_zmatch(fr_val, list(CLEAN8_MODELS), singles_only=False)
    sp = fr_val.spine
    use_a = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
    use_s = use_a & (sp['n_mut'].to_numpy(int) == 1)
    for m in ESMC_ENS_MODELS:
        arr_w = _read_esmc_frame_seeds(fr_val, m, 'tsuboyama_capped_val', singles_only=True)
        arr_c = _read_esmc_frame_seeds(fr_val, m, 'tsuboyama_capped_val', singles_only=False)
        vs = arr_w[:, use_s]
        va = arr_c[:, use_a]
        ms_v = vs[np.isfinite(vs)]
        ma_v = va[np.isfinite(va)]
        sd_s = float(np.std(ms_v)) if len(ms_v) > 1 and np.std(ms_v) > 0 else 1.0
        sd_a = float(np.std(ma_v)) if len(ma_v) > 1 and np.std(ma_v) > 0 else 1.0
        cal_s[m] = (1.0 / sd_s, -float(np.mean(ms_v)) / sd_s)
        cal_a[m] = (1.0 / sd_a, -float(np.mean(ma_v)) / sd_a)
    return cal_s, cal_a


def _load_esmc_pgym_aligned(dms: str, ref_df: pd.DataFrame, m: str, a_s: float, b_s: float, a_a: float, b_a: float) -> np.ndarray:
    """Return (3, N) Val-SD-standardized ESMC predictions aligned to `ref_df['mutant']` (dual-view where present)."""
    fam, sg = _esmc_fam_sg(m)
    wt_base = MSR_ROOT / ('final_pgym_wt' if sg == '1.0' else f'final_pgym_wt_sigma{sg}') / fam
    cb_base = MSR_ROOT / ('final_pgym_comb' if sg == '1.0' else f'final_pgym_comb_sigma{sg}') / fam
    muts = ref_df['mutant'].astype(str).to_numpy()
    rows = []
    for s in (1, 2, 3):
        fp_c = cb_base / f's{s}' / f'{dms}.csv'
        fp_w = wt_base / f's{s}' / f'{dms}.csv'
        used = False
        if fp_c.exists():
            hdr = set(pd.read_csv(fp_c, nrows=0).columns)
            if 'combined_pred' in hdr and 'mutant' in hdr:
                dc = pd.read_csv(fp_c, usecols=['mutant', 'combined_pred'])
                lut = dict(zip(dc['mutant'].astype(str), dc['combined_pred'].to_numpy(dtype=np.float64)))
                v = np.array([lut.get(mu, np.nan) for mu in muts], dtype=np.float64)
                if np.isfinite(v).sum() >= 3:
                    rows.append(a_a * v + b_a)
                    used = True
        if not used and fp_w.exists():
            hdr = set(pd.read_csv(fp_w, nrows=0).columns)
            if 'wt_lora_pred' in hdr and 'mutant' in hdr:
                dw = pd.read_csv(fp_w, usecols=['mutant', 'wt_lora_pred'])
                lut = dict(zip(dw['mutant'].astype(str), dw['wt_lora_pred'].to_numpy(dtype=np.float64)))
                v = np.array([lut.get(mu, np.nan) for mu in muts], dtype=np.float64)
                rows.append(a_s * v + b_s)
                used = True
        if not used:
            rows.append(np.full(len(muts), np.nan, dtype=np.float64))
    return np.vstack(rows)


def _load_all12_pgym(dms: str, cal_s: dict, cal_a: dict) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load (y, [12 arrays of shape (S_m, N)]) aligned to ThermoMPNN spine."""
    y, p8 = _load_pgym_valsd_preds(dms, list(CLEAN8_MODELS), cal_s, cal_a, {}, {})
    ref_p = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
    ref_df = pd.read_csv(ref_p, usecols=['mutant'])
    p_all = list(p8)
    for m in ESMC_ENS_MODELS:
        a_s, b_s = cal_s[m]
        a_a, b_a = cal_a[m]
        p_all.append(_load_esmc_pgym_aligned(dms, ref_df, m, a_s, b_s, a_a, b_a))
    return y, p_all


def _blend_seed_mean_rhos(pi: np.ndarray, pj: np.ndarray, ry, rn, y, all_fin, min_n: int, ws: np.ndarray) -> np.ndarray:
    """Fast exact Spearman( (1-w)*pi_s + w*pj_t, y ) averaged across all seed pairs (s, t)."""
    return _eval_pair_weights(pi, pj, ry, rn, y, all_fin, ws, min_n=min_n)


def _ci95(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))


# Worker globals
_ST: dict = {}


def _th_boot_worker(b_idx: int) -> tuple[int, np.ndarray]:
    """One joint [444-cluster x multinomial-seed] bootstrap draw for singles and 50/50 pairs."""
    y_th = _ST['th_y']
    cl_codes = _ST['th_cl_codes']
    cl_mult_b = _ST['th_cl_mult'][b_idx]
    th_preds = _ST['th_preds']
    sw_th = _ST['th_sw']
    ij_pairs = _ST['th_ij_pairs']
    n = len(th_preds)

    row_w = cl_mult_b[cl_codes].astype(np.float64)
    pos = row_w > 0
    yp = y_th[pos]
    wp = row_w[pos]
    ord_y = np.argsort(yp, kind='mergesort')
    sy = yp[ord_y]
    sw = wp[ord_y]
    n_p = len(sy)
    chg = np.empty(n_p, dtype=bool)
    chg[0] = True
    if n_p > 1:
        chg[1:] = sy[1:] != sy[:-1]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], n_p]
    csum = np.r_[0.0, np.cumsum(sw)]
    ry_p = np.empty(n_p, dtype=np.float64)
    ry_p[ord_y] = np.repeat(0.5 * (csum[starts] + csum[ends]), ends - starts)

    draw = np.full((n, n), np.nan, dtype=np.float64)
    active_seeds = []
    active_preds = []
    for i in range(n):
        wi = sw_th[i][b_idx]
        nz = np.flatnonzero(wi > 0)
        active_seeds.append((nz, wi))
        pi_pos = {int(s): th_preds[i][s, pos] for s in nz}
        active_preds.append(pi_pos)
        num = 0.0
        den = 0.0
        for s in nz:
            r = _weighted_spearman_fast(pi_pos[int(s)], ry_p, yp, wp)
            if np.isfinite(r):
                num += wi[s] * r
                den += wi[s]
        draw[i, i] = (num / den) if den > 0.0 else np.nan

    for (i, j) in ij_pairs:
        nz_i, wi = active_seeds[i]
        nz_j, wj = active_seeds[j]
        pi_pos = active_preds[i]
        pj_pos = active_preds[j]
        num = 0.0
        den = 0.0
        for si in nz_i:
            p_is = pi_pos[int(si)]
            w_is = wi[si]
            for sj in nz_j:
                r = _weighted_spearman_fast(0.5 * (p_is + pj_pos[int(sj)]), ry_p, yp, wp)
                if np.isfinite(r):
                    w_ij = w_is * wj[sj]
                    num += w_ij * r
                    den += w_ij
        val = (num / den) if den > 0.0 else np.nan
        draw[i, j] = draw[j, i] = val

    return b_idx, draw


def _dom_pair_worker(pair_ij: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
    """Return (pair_ij, curve_vals, per_domain_50_50_mat)."""
    i, j = pair_ij
    pi, pj = _ST['dom_preds'][i], _ST['dom_preds'][j]
    slices = _ST['dom_slices']
    grp_ry = _ST['dom_grp_ry']
    y_u = _ST['dom_y']
    ws = _ST['pair_weights'][(i, j)]
    w50_idx = int(np.argmin(np.abs(ws - 0.5)))
    ns_i, ns_j = pi.shape[0], pj.shape[0]
    nd = len(slices)
    sum_w = np.zeros(len(ws), dtype=np.float64)
    cnt_w = np.zeros(len(ws), dtype=np.float64)
    per_d50 = np.full((nd, ns_i, ns_j), np.nan, dtype=np.float64)
    if i == j:
        per_d50 = np.full((nd, ns_i), np.nan, dtype=np.float64)
        for d_i, sl in enumerate(slices):
            ry, rn, af = grp_ry[d_i]
            ys = y_u[sl]
            for s in range(ns_i):
                r = _fast_spearman_ry(pi[s, sl], ry, rn, ys, af, MIN_N)
                per_d50[d_i, s] = r
        curve = np.array([float(np.nanmean(np.nanmean(per_d50, axis=1)))], dtype=np.float64)
        return (i, j), curve, per_d50
    for d_i, sl in enumerate(slices):
        ry, rn, af = grp_ry[d_i]
        ys = y_u[sl]
        vals = _eval_pair_weights(pi[:, sl], pj[:, sl], ry, rn, ys, af, ws, min_n=MIN_N)
        ok = np.isfinite(vals)
        sum_w[ok] += vals[ok]
        cnt_w[ok] += 1.0
        for s in range(ns_i):
            for t in range(ns_j):
                per_d50[d_i, s, t] = _fast_spearman_ry(0.5 * pi[s, sl] + 0.5 * pj[t, sl], ry, rn, ys, af, MIN_N)
    with np.errstate(invalid='ignore', divide='ignore'):
        curve = np.where(cnt_w > 0, sum_w / cnt_w, np.nan)
    return (i, j), curve, per_d50


def _pg_assay_worker(dms: str) -> tuple[str, dict]:
    y, plist = _load_all12_pgym(dms, _ST['cal_s'], _ST['cal_a'])
    ry, rn, af = _prep_y_ranks(y)
    n = len(ALL12_MODELS)
    s_rho = [
        float(np.nanmean([_fast_spearman_ry(plist[i][s], ry, rn, y, af, 3) for s in range(plist[i].shape[0])]))
        for i in range(n)
    ]
    curves_d = {}
    p50_d = {}
    for (i, j), ws in _ST['pair_weights'].items():
        if i == j:
            arr_s = np.array([_fast_spearman_ry(plist[i][s], ry, rn, y, af, 3) for s in range(plist[i].shape[0])], dtype=np.float64)
            p50_d[(i, i)] = arr_s
            curves_d[(i, i)] = np.array([s_rho[i]], dtype=np.float64)
        else:
            curves_d[(i, j)] = _eval_pair_weights(plist[i], plist[j], ry, rn, y, af, ws, min_n=3, s_rho_i=s_rho[i], s_rho_j=s_rho[j])
            ns_i, ns_j = plist[i].shape[0], plist[j].shape[0]
            mat = np.full((ns_i, ns_j), np.nan, dtype=np.float64)
            for s in range(ns_i):
                for t in range(ns_j):
                    mat[s, t] = _fast_spearman_ry(0.5 * plist[i][s] + 0.5 * plist[j][t], ry, rn, y, af, 3)
            p50_d[(i, j)] = mat
    return dms, (curves_d, p50_d)


def compute_bundle(B: int, seed: int, workers: int, cache_path: Path, refresh: bool = False) -> dict:
    if cache_path.exists() and not refresh:
        with open(cache_path, 'rb') as fh:
            b = pickle.load(fh)
        if b.get('models') == ALL12_MODELS and int(b.get('B', -1)) == int(B) and b.get('boot_schema') == '444cl_per_seed_v2':
            print(f'Loaded cached 12-model 3-obj bundle (B={B}) from {cache_path}')
            return b

    print(f'[1/4] Fitting Val-SD calibration on MegaScale-val for {len(ALL12_MODELS)} models...', flush=True)
    fr_val = load_frame('tsuboyama_capped_val', heldout=True)
    cal_s, cal_a = _fit_val_sd_esmc(fr_val, ALL12_MODELS)
    n = len(ALL12_MODELS)
    w_grid = np.round(np.linspace(0.0, 1.0, 21), 4)  # 5% increments across all 66 pairs
    pair_weights = {(i, j): (np.array([0.0]) if i == j else w_grid) for i in range(n) for j in range(i, n)}
    ij_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    diag_and_pairs = list(pair_weights.keys())

    # 1. External Thermostability (12 sets, deduplicated, cluster x seed bootstrap)
    print(f'[2/4] External Thermostability (12 sets; {len(ij_pairs)} pairs; B={B})...', flush=True)
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}
    n_seeds = [
        (3 if m in ESMC_ENS_MODELS else int(frames['s461'].preds[M.BY_NAME[m].single].shape[0]))
        for m in ALL12_MODELS
    ]
    meta_parts = []
    seed_parts = {(m, s): [] for m, ns in zip(ALL12_MODELS, n_seeds) for s in range(ns)}
    for ds in EXT12_DDG:
        fr = frames[ds]
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
        cl_ds = sp['cluster'].astype(str).to_numpy()[use]
        meta_parts.append(pd.DataFrame({
            'id': canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]),
            'y': sp['y'].to_numpy(np.float64)[use],
            'cl': cl_ds,
        }))
        for m, ns in zip(ALL12_MODELS, n_seeds):
            if m in ESMC_ENS_MODELS:
                arr = _read_esmc_frame_seeds(fr, m, ds, singles_only=(ds not in MULTI_THERMO_SETS))[:, use]
            else:
                arr = _extract_model_seeds(fr, m, singles_only=(ds not in MULTI_THERMO_SETS), tobit_msr=False)[:, use]
            a, b = cal_a[m]
            arr = a * arr + b
            for s in range(ns):
                seed_parts[(m, s)].append(arr[s])
    meta_df = pd.concat(meta_parts, ignore_index=True)
    for (m, s), lst in seed_parts.items():
        meta_df[f'__{m}__s{s}'] = np.concatenate(lst)
    agg = {'y': ('y', 'mean'), 'cl': ('cl', 'first')}
    for m, ns in zip(ALL12_MODELS, n_seeds):
        for s in range(ns):
            c = f'__{m}__s{s}'
            agg[c] = (c, 'mean')
    dedup = meta_df.groupby('id', sort=False).agg(**agg).reset_index()
    y_th = dedup['y'].to_numpy(np.float64)
    ry_th, rn_th, fin_th = _prep_y_ranks(y_th)
    cl_codes, cl_uniq = pd.factorize(dedup['cl'].astype(str))
    n_cl = len(cl_uniq)
    th_preds = [
        np.vstack([dedup[f'__{m}__s{s}'].to_numpy(np.float64) for s in range(ns)])
        for m, ns in zip(ALL12_MODELS, n_seeds)
    ]
    th_s_rho = [
        float(np.nanmean([_fast_spearman_ry(th_preds[i][s], ry_th, rn_th, y_th, fin_th, 5) for s in range(th_preds[i].shape[0])]))
        for i in range(n)
    ]
    th_curves = {
        (i, j): _eval_pair_weights(th_preds[i], th_preds[j], ry_th, rn_th, y_th, fin_th, w_grid, min_n=5, s_rho_i=th_s_rho[i], s_rho_j=th_s_rho[j])
        for (i, j) in ij_pairs
    }
    # Canonical [444-cluster x multinomial-seed] bootstrap on single models & 50/50 anchors
    # (computes per-seed and per-seed-pair Spearman averaged across resampled seeds, matching point estimates)
    rng_th = np.random.default_rng(seed)
    cl_mult = rng_th.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B).astype(np.int32)
    sw_th = {i: (rng_th.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns) if ns > 1 else np.ones((B, 1))) for i, ns in enumerate(n_seeds)}
    th_pt = np.full((n, n), np.nan)
    th_lo = np.full((n, n), np.nan)
    th_hi = np.full((n, n), np.nan)
    for i in range(n):
        th_pt[i, i] = th_s_rho[i]
    for (i, j) in ij_pairs:
        v = float(th_curves[(i, j)][int(np.argmin(np.abs(w_grid - 0.5)))])
        th_pt[i, j] = th_pt[j, i] = v
    _ST.update(
        th_y=y_th, th_cl_codes=cl_codes, th_cl_mult=cl_mult,
        th_preds=th_preds, th_sw=sw_th, th_ij_pairs=ij_pairs,
    )
    th_draws = np.full((B, n, n), np.nan, dtype=np.float64)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for b_i, draw_b in ex.map(_th_boot_worker, range(B), chunksize=max(1, B // (workers * 4))):
                th_draws[b_i] = draw_b
    else:
        for b_i in range(B):
            _, draw_b = _th_boot_worker(b_i)
            th_draws[b_i] = draw_b
    for i in range(n):
        th_lo[i, i], th_hi[i, i] = _ci95(th_draws[:, i, i])
        for j in range(i + 1, n):
            l_, h_ = _ci95(th_draws[:, i, j])
            th_lo[i, j] = th_lo[j, i] = l_
            th_hi[i, j] = th_hi[j, i] = h_
    print(f'    Thermo done (n={len(y_th):,}, clusters={n_cl}).', flush=True)

    # 2. Held-out Domainome (436 domains)
    print(f'[3/4] Held-out Domainome (436 domains; {len(ij_pairs)} pairs; B={B})...', flush=True)
    fr_dom = load_frame('domainome', heldout=True)
    sp = fr_dom.spine
    use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
    y_u = sp['y'].to_numpy(np.float64)[use]
    grps_u = sp['group'].astype(str).to_numpy()[use]
    df_idx = pd.DataFrame({'g': grps_u, 'i': np.arange(len(grps_u))})
    grp_slices = [sub['i'].to_numpy() for _, sub in df_idx.groupby('g', sort=False) if len(sub) >= MIN_N]
    grp_ry = [_prep_y_ranks(y_u[sl]) for sl in grp_slices]
    dom_preds = []
    for m in ALL12_MODELS:
        arr = _read_esmc_frame_seeds(fr_dom, m, 'domainome', singles_only=True)[:, use] if m in ESMC_ENS_MODELS else _extract_model_seeds(fr_dom, m, singles_only=True, tobit_msr=False)[:, use]
        a, b = cal_s[m]
        dom_preds.append(a * arr + b)
    _ST.update(pair_weights=pair_weights, dom_preds=dom_preds, dom_y=y_u, dom_slices=grp_slices, dom_grp_ry=grp_ry)
    dom_curves = {}
    dom_p50 = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for pair_ij, crv, pmat in ex.map(_dom_pair_worker, diag_and_pairs):
            if pair_ij[0] != pair_ij[1]:
                dom_curves[pair_ij] = crv
            dom_p50[pair_ij] = pmat
    nd = len(grp_slices)
    rng_d = np.random.default_rng(seed + 1)
    dw = rng_d.multinomial(nd, np.full(nd, 1.0 / nd), size=B).astype(np.float64)
    sw_d = {i: (rng_d.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns) if ns > 1 else np.ones((B, 1))) for i, ns in enumerate(n_seeds)}
    dom_pt = np.full((n, n), np.nan)
    dom_lo = np.full((n, n), np.nan)
    dom_hi = np.full((n, n), np.nan)
    for (i, j), arr in dom_p50.items():
        if i == j:
            dom_pt[i, i] = float(np.nanmean(np.nanmean(arr, axis=1)))
            valid = np.isfinite(arr).astype(np.float64)
            a0 = np.where(np.isfinite(arr), arr, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                um = (dw @ a0) / (dw @ valid)
            fin = np.isfinite(um)
            we = np.where(fin, sw_d[i], 0.0)
            draws = np.sum(np.where(fin, um, 0.0) * we, axis=1) / np.sum(we, axis=1)
            dom_lo[i, i], dom_hi[i, i] = _ci95(draws)
        else:
            dom_pt[i, j] = dom_pt[j, i] = float(dom_curves[(i, j)][int(np.argmin(np.abs(w_grid - 0.5)))])
            ns_i, ns_j = arr.shape[1], arr.shape[2]
            flat = arr.reshape(nd, ns_i * ns_j)
            valid = np.isfinite(flat).astype(np.float64)
            f0 = np.where(np.isfinite(flat), flat, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                um = ((dw @ f0) / (dw @ valid)).reshape(B, ns_i, ns_j)
            sw_ij = sw_d[i][:, :, None] * sw_d[j][:, None, :]
            fin = np.isfinite(um)
            we = np.where(fin, sw_ij, 0.0)
            draws = np.sum(np.where(fin, um, 0.0) * we, axis=(1, 2)) / np.sum(we, axis=(1, 2))
            l_, h_ = _ci95(draws)
            dom_lo[i, j] = dom_lo[j, i] = l_
            dom_hi[i, j] = dom_hi[j, i] = h_
    print(f'    Domainome done (nd={nd}).', flush=True)

    # 3. ProteinGym Functional-3 (121 assays)
    print(f'[4/4] ProteinGym Functional-3 (121 assays; {len(ij_pairs)} pairs; B={B})...', flush=True)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ref_f3 = ref176[ref176['category'].isin(FUNC3_CATS)]
    dms_ids = list(ref_f3.index)
    cats = ref_f3['category'].astype(str).to_numpy()
    unips = ref_f3['uniprot'].astype(str).to_numpy()
    _ST.update(cal_s=cal_s, cal_a=cal_a, pair_weights=pair_weights)
    assay_curves: dict[str, dict] = {}
    assay_p50: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for dms, (cd, pd_) in ex.map(_pg_assay_worker, dms_ids):
            assay_curves[dms] = cd
            assay_p50[dms] = pd_

    def _macro_f3(arr_by_dms):
        cat_vals = []
        for c_nm in FUNC3_CATS:
            mask = np.flatnonzero(cats == c_nm)
            u_df = pd.DataFrame({'u': unips[mask], 'idx': mask})
            u_m = [np.nanmean(arr_by_dms[sub['idx'].to_numpy()], axis=0) for _, sub in u_df.groupby('u', sort=False)]
            cat_vals.append(np.nanmean(np.stack(u_m, axis=0), axis=0))
        return np.mean(np.stack(cat_vals, axis=0), axis=0)

    f3_curves = {pair_ij: _macro_f3(np.stack([assay_curves[d][pair_ij] for d in dms_ids], axis=0)) for pair_ij in ij_pairs}
    rng_f = np.random.default_rng(seed + 2)
    sw_f = {i: (rng_f.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns) if ns > 1 else np.ones((B, 1))) for i, ns in enumerate(n_seeds)}
    cat_u_mats_draw = {}
    for c_nm in FUNC3_CATS:
        mask = np.flatnonzero(cats == c_nm)
        u_names = pd.unique(unips[mask])
        U = len(u_names)
        cat_u_mats_draw[c_nm] = (u_names, rng_f.multinomial(U, np.full(U, 1.0 / U), size=B).astype(np.float64))

    f3_pt = np.full((n, n), np.nan)
    f3_lo = np.full((n, n), np.nan)
    f3_hi = np.full((n, n), np.nan)
    for pair_ij in diag_and_pairs:
        i, j = pair_ij
        arr = np.stack([assay_p50[d][pair_ij] for d in dms_ids], axis=0)  # (121, S) or (121, Si, Sj)
        if i == j:
            f3_pt[i, i] = float(np.mean(_macro_f3(arr)))
            c_draws = []
            for c_nm in FUNC3_CATS:
                mask = np.flatnonzero(cats == c_nm)
                u_names, uw = cat_u_mats_draw[c_nm]
                u_mat = np.stack([np.nanmean(arr[mask[unips[mask] == u]], axis=0) for u in u_names], axis=0)
                valid = np.isfinite(u_mat).astype(np.float64)
                u0 = np.where(np.isfinite(u_mat), u_mat, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = (uw @ u0) / (uw @ valid)
                fin = np.isfinite(um)
                we = np.where(fin, sw_f[i], 0.0)
                c_draws.append(np.sum(np.where(fin, um, 0.0) * we, axis=1) / np.sum(we, axis=1))
            f3_lo[i, i], f3_hi[i, i] = _ci95(np.mean(np.stack(c_draws, axis=0), axis=0))
        else:
            f3_pt[i, j] = f3_pt[j, i] = float(f3_curves[pair_ij][int(np.argmin(np.abs(w_grid - 0.5)))])
            ns_i, ns_j = arr.shape[1], arr.shape[2]
            c_draws = []
            for c_nm in FUNC3_CATS:
                mask = np.flatnonzero(cats == c_nm)
                u_names, uw = cat_u_mats_draw[c_nm]
                u_mat = np.stack([np.nanmean(arr[mask[unips[mask] == u]], axis=0) for u in u_names], axis=0)
                flat = u_mat.reshape(len(u_names), ns_i * ns_j)
                valid = np.isfinite(flat).astype(np.float64)
                f0 = np.where(np.isfinite(flat), flat, 0.0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    um = ((uw @ f0) / (uw @ valid)).reshape(B, ns_i, ns_j)
                sw_ij = sw_f[i][:, :, None] * sw_f[j][:, None, :]
                fin = np.isfinite(um)
                we = np.where(fin, sw_ij, 0.0)
                c_draws.append(np.sum(np.where(fin, um, 0.0) * we, axis=(1, 2)) / np.sum(we, axis=(1, 2)))
            l_, h_ = _ci95(np.mean(np.stack(c_draws, axis=0), axis=0))
            f3_lo[i, j] = f3_lo[j, i] = l_
            f3_hi[i, j] = f3_hi[j, i] = h_
    print('    Func-3 done.', flush=True)

    # Zero-shot overlay point estimates (ESM3-medium, ESMC-600M, ESMC-6B)
    zs_extras: dict[str, dict] = {}
    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'
    for nm, zslug in ((ESM3_M_NAME, 'esm3-medium-2024-08'), (ESMC_ZS_NAME, 'esmc-600m-true-zs'), (ESMC6B_ZS_NAME, 'esmc-6b-true-zs')):
        zd = cat_root / zslug / ('independent' if 'esmc' in zslug else '')
        pa = []
        for ds in EXT12_DDG:
            fr = frames[ds]
            sp = fr.spine
            use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
            cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
            yv = sp['y'].to_numpy(np.float64)[use]
            if nm == ESM3_M_NAME:
                dm = load_model_on_frame(fr, ds, nm)
                pv = np.asarray(dm['dep' if ds in MULTI_THERMO_SETS else 'wt'], dtype=np.float64)[0, use]
            else:
                fp = zd / 'external' / f'{ds}.csv'
                hdr = set(pd.read_csv(fp, nrows=0).columns)
                col = 'combined_pred' if (ds in MULTI_THERMO_SETS and 'combined_pred' in hdr) else 'wt_lora_pred'
                dfp = pd.read_csv(fp, usecols=['id', col], low_memory=False)
                lut = dict(zip(dfp['id'].astype(str), dfp[col].to_numpy(dtype=np.float64)))
                pv = np.array([lut.get(k, np.nan) for k in sp['id'].astype(str).to_numpy()[use]], dtype=np.float64)
            pa.append(pd.DataFrame({'id': cid, 'y': yv, 'p': pv}))
        da = pd.concat(pa, ignore_index=True).groupby('id', sort=False).mean()
        th_v = float(spearmanr(da['p'], da['y'], nan_policy='omit').statistic)
        # Domainome
        dom_sp = fr_dom.spine
        dom_use = dom_sp['use'].to_numpy(bool) & np.isfinite(dom_sp['y'].to_numpy(np.float64))
        dom_ids_u = dom_sp['id'].astype(str).to_numpy()[dom_use]
        if nm == ESM3_M_NAME:
            d_dom = load_model_on_frame(fr_dom, 'domainome', nm)
            pv_d = np.asarray(d_dom['wt'], dtype=np.float64)[0, dom_use]
        else:
            dfd = pd.read_csv(zd / 'domainome/domainome.csv', usecols=['id', 'wt_lora_pred'], low_memory=False)
            lut_d = dict(zip(dfd['id'].astype(str), dfd['wt_lora_pred'].to_numpy(dtype=np.float64)))
            pv_d = np.array([lut_d.get(k, np.nan) for k in dom_ids_u], dtype=np.float64)
        rs_d = [float(spearmanr(pv_d[sl], y_u[sl], nan_policy='omit').statistic) for sl in grp_slices if np.isfinite(pv_d[sl]).sum() >= MIN_N]
        dom_v = float(np.mean(rs_d))
        # Func-3
        wt_d = zd / 'proteingym_wt'
        cb_d = (zd / 'proteingym_full_multi') if nm == ESM3_M_NAME else (zd / 'proteingym_multi' if (zd / 'proteingym_multi').is_dir() else None)
        arr_f = np.full(len(dms_ids), np.nan)
        for ix, dms in enumerate(dms_ids):
            fp = (cb_d / f'{dms}.csv') if (cb_d is not None and (cb_d / f'{dms}.csv').exists()) else (wt_d / f'{dms}.csv')
            if not fp.exists():
                continue
            hdr = set(pd.read_csv(fp, nrows=0).columns)
            col = next((c for c in ('combined_pred', 'wt_lora_pred', 'esm3_score') if c in hdr), None)
            if not col:
                continue
            da_f = pd.read_csv(fp, usecols=['DMS_score', col])
            ok = np.isfinite(da_f['DMS_score']) & np.isfinite(da_f[col])
            if ok.sum() >= 3:
                arr_f[ix] = float(spearmanr(da_f.loc[ok, col], da_f.loc[ok, 'DMS_score']).statistic)
        f3_v = float(np.mean([
            float(np.nanmean([float(np.nanmean(arr_f[(cats == c_nm) & (unips == u)])) for u in pd.unique(unips[cats == c_nm]) if np.isfinite(arr_f[(cats == c_nm) & (unips == u)]).any()]))
            for c_nm in FUNC3_CATS
        ]))
        zs_extras[nm] = dict(label=DISPLAY_12[nm], thermo=th_v, dom=dom_v, func3=f3_v, n_f3=int(np.isfinite(arr_f).sum()))

    # Build clean DataFrames & curve masks
    s_rows = []
    for i, m in enumerate(ALL12_MODELS):
        s_rows.append(dict(
            key=m, label=DISPLAY_12[m], is_zs=(m in ('ESM3-small-open', 'ProteinMPNN', 'ProSST')),
            thermo=th_pt[i, i], thermo_lo=th_lo[i, i], thermo_hi=th_hi[i, i],
            dom=dom_pt[i, i], dom_lo=dom_lo[i, i], dom_hi=dom_hi[i, i],
            func3=f3_pt[i, i], func3_lo=f3_lo[i, i], func3_hi=f3_hi[i, i],
            mean3=float(np.mean([th_pt[i, i], dom_pt[i, i], f3_pt[i, i]])),
            in_ens=True,
        ))
    for nm, z in zs_extras.items():
        s_rows.append(dict(
            key=nm, label=z['label'], is_zs=True,
            thermo=z['thermo'], thermo_lo=np.nan, thermo_hi=np.nan,
            dom=z['dom'], dom_lo=np.nan, dom_hi=np.nan,
            func3=z['func3'], func3_lo=np.nan, func3_hi=np.nan,
            mean3=float(np.mean([z['thermo'], z['dom'], z['func3']])),
            in_ens=False, n_f3=z['n_f3'],
        ))
    sdf = pd.DataFrame(s_rows).set_index('key')

    p_rows = []
    curves = {}
    for (i, j) in ij_pairs:
        ma, mb = ALL12_MODELS[i], ALL12_MODELS[j]
        pkey = f'{ma}+{mb}'
        p_rows.append(dict(
            pair=pkey, model_a=ma, model_b=mb,
            thermo=th_pt[i, j], thermo_lo=th_lo[i, j], thermo_hi=th_hi[i, j],
            dom=dom_pt[i, j], dom_lo=dom_lo[i, j], dom_hi=dom_hi[i, j],
            func3=f3_pt[i, j], func3_lo=f3_lo[i, j], func3_hi=f3_hi[i, j],
            mean3=float(np.mean([th_pt[i, j], dom_pt[i, j], f3_pt[i, j]])),
        ))
        curves[pkey] = dict(
            model_a=ma, model_b=mb, weights=w_grid,
            thermo=th_curves[(i, j)], dom=dom_curves[(i, j)], func3=f3_curves[(i, j)],
        )
    pdf = pd.DataFrame(p_rows).set_index('pair')

    # Compute Pareto masks across ALL 66 continuous curves + ALL 15 single models
    def _mark_curves(cols: tuple[str, ...], out_key: str):
        all_pts = []
        refs = []
        for pkey, d in curves.items():
            for wi in range(len(d['weights'])):
                all_pts.append([float(d[c][wi]) for c in cols])
                refs.append((pkey, wi))
        mask = _pareto_nd_mask(np.asarray(all_pts, dtype=np.float64))
        for pkey, d in curves.items():
            d[out_key] = np.zeros(len(d['weights']), dtype=bool)
        for idx_k, keep in enumerate(mask):
            if keep:
                pk, wi = refs[idx_k]
                curves[pk][out_key][wi] = True

    _mark_curves(('thermo', 'func3'), 'is_pareto_tf')
    _mark_curves(('thermo', 'dom'), 'is_pareto_td')
    _mark_curves(('dom', 'func3'), 'is_pareto_df')
    _mark_curves(('thermo', 'dom', 'func3'), 'is_pareto_3d')

    # Single-model 2D & 3D Pareto masks over ALL 15 single models
    for cols, colname in (
        (('thermo', 'func3'), 'pf_tf'),
        (('thermo', 'dom'), 'pf_td'),
        (('dom', 'func3'), 'pf_df'),
        (('thermo', 'dom', 'func3'), 'pf_3d'),
    ):
        sdf[colname] = _pareto_nd_mask(sdf[list(cols)].to_numpy(dtype=np.float64))

    bundle = dict(
        models=ALL12_MODELS, sdf=sdf, pdf=pdf, curves=curves, B=int(B),
        n_variants_th=int(len(y_th)), n_clusters_th=int(n_cl), n_domains=int(nd),
        boot_schema='444cl_per_seed_v2',
    )
    atomic_pickle_dump(bundle, cache_path)
    print(f'Saved 12-model 3-obj bundle to {cache_path}')
    return bundle


COL_NO_MSA = '#b03a2e'
COL_NO_MSA_FILL = '#c0392b'
COL_MSA = '#1e8449'
COL_MSA_FILL = '#239b56'


def _above_single_frontier(xv: float, yv: float, pf_pts: np.ndarray) -> bool:
    """True if (xv, yv) is NOT strictly dominated by any single model on the panel's 2D frontier."""
    return not bool(np.any((pf_pts[:, 0] >= xv) & (pf_pts[:, 1] >= yv) & ((pf_pts[:, 0] > xv) | (pf_pts[:, 1] > yv))))


def _draw_slice(ax, sdf, pdf, curves, xcol, ycol, pf_col, cont_pf_col, xlabel, ylabel, xlim, ylim, panel_letter, *, show_ensembles: bool):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle=':', linewidth=0.55, color='#d5d8dc', alpha=0.85, zorder=0)

    # 1. Unified single-model 2D Pareto staircase over ALL 15 single models (incl. ESMC)
    pf_s = sdf[sdf[pf_col]].sort_values(xcol, ascending=False)
    pf_pts = pf_s[[xcol, ycol]].to_numpy(dtype=np.float64)
    sx, sy = _staircase_coords(pf_s[xcol].to_numpy(), pf_s[ycol].to_numpy())
    ax.plot(sx, sy, color='#444444', lw=1.25, ls='--', alpha=0.70, zorder=5)

    cont_2d_keys = []
    if show_ensembles:
        cont_2d_keys = [pk for pk, d in curves.items() if bool(d[cont_pf_col].any())]
        cont_2d_set = set(cont_2d_keys)
        cont_3d_set = {pk for pk, d in curves.items() if bool(d['is_pareto_3d'].any())}
        for pk, row in pdf.iterrows():
            if pk in cont_2d_set:
                continue
            xv, yv = float(row[xcol]), float(row[ycol])
            # Exclude ensembles strictly below the single-model 2D Pareto frontier
            if not _above_single_frontier(xv, yv, pf_pts):
                continue
            if pk in cont_3d_set:
                ax.scatter(xv, yv, s=30, marker='D', facecolor='#e67e22', edgecolor='#873600', linewidth=0.50, alpha=0.58, zorder=4)
            else:
                ax.scatter(xv, yv, s=18, marker='D', facecolor='#aeb6bf', edgecolor='#ffffff', linewidth=0.30, alpha=0.28, zorder=3)
        for pk in cont_2d_keys:
            d = curves[pk]
            uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
            col = COL_MSA if uses_msa else COL_NO_MSA
            ax.plot(d[xcol], d[ycol], color=col, lw=0.9, ls='-', alpha=0.22, zorder=4)
            idx = np.flatnonzero(d[cont_pf_col])
            ax.plot(d[xcol][idx], d[ycol][idx], color=col, lw=2.2, ls='-', alpha=0.93, solid_capstyle='round', zorder=8)

    # 2. Single models (on ensembles view: this panel's 2D Pareto frontier UNION source models of plotted 2D-Pareto curves; on singles view: all 15 w/ 95% CIs)
    if show_ensembles:
        src_keys = {m for pk in cont_2d_keys for m in (curves[pk]['model_a'], curves[pk]['model_b'])}
        sdf_draw = sdf[sdf[pf_col] | sdf.index.isin(src_keys)]
    else:
        sdf_draw = sdf
    for key, row in sdf_draw.iterrows():
        xv, yv = float(row[xcol]), float(row[ycol])
        col = _model_color(key)
        mk = MARKER_12[key]
        is_p2 = bool(row[pf_col])
        if (not show_ensembles) and np.isfinite(row[f'{xcol}_lo']) and np.isfinite(row[f'{ycol}_lo']):
            ax.errorbar(
                xv, yv,
                xerr=[[max(0.0, xv - float(row[f'{xcol}_lo']))], [max(0.0, float(row[f'{xcol}_hi']) - xv)]],
                yerr=[[max(0.0, yv - float(row[f'{ycol}_lo']))], [max(0.0, float(row[f'{ycol}_hi']) - yv)]],
                fmt='none', ecolor=col, elinewidth=1.0, alpha=0.28, capsize=0, zorder=6,
            )
        sz = 72 if (is_p2 or mk == '^') else 58
        if (xcol, ycol) == ('dom', 'func3') and key == ESMC6B_MSR_S05_NAME:
            sz = 92
        elif (xcol, ycol) == ('dom', 'func3') and key == ESM3_M_NAME:
            sz = 54
        if key == 'ProSST':
            ax.scatter(xv, yv, s=sz, marker=mk, facecolor='white', edgecolor=col, linewidth=1.65, alpha=0.96, zorder=9)
        else:
            zo_pt = 10.2 if ((xcol, ycol) == ('dom', 'func3') and key == ESM3_M_NAME) else (9.5 if is_p2 else 8)
            ax.scatter(xv, yv, s=sz, marker=mk, facecolor=col,
                       edgecolor='#222222' if (is_p2 and key != 'ESM-MSR') else '#ffffff',
                       linewidth=0.9 if is_p2 else 0.65, alpha=0.95 if is_p2 else 0.92, zorder=zo_pt)

    # 3. 50/50 anchor markers for 2D frontier pairs
    if show_ensembles:
        for pk in cont_2d_keys:
            d = curves[pk]
            ws_pf = d['weights'][d[cont_pf_col]]
            if float(np.min(np.abs(ws_pf - 0.50))) > 0.16:
                continue
            row = pdf.loc[pk]
            xv, yv = float(row[xcol]), float(row[ycol])
            uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
            col = COL_MSA if uses_msa else COL_NO_MSA
            fc = COL_MSA_FILL if uses_msa else COL_NO_MSA_FILL
            ax.errorbar(
                xv, yv,
                xerr=[[max(0.0, xv - float(row[f'{xcol}_lo']))], [max(0.0, float(row[f'{xcol}_hi']) - xv)]],
                yerr=[[max(0.0, yv - float(row[f'{ycol}_lo']))], [max(0.0, float(row[f'{ycol}_hi']) - yv)]],
                fmt='none', ecolor=col, elinewidth=0.95, alpha=0.25, capsize=0, zorder=9,
            )
            ax.scatter(xv, yv, s=64, marker='D', facecolor=fc, edgecolor='#222222', linewidth=0.80, zorder=11)

    # 4. Smart greedy collision-avoiding annotation placement (seed per panel for clean deterministic output)
    _auto_label_points(ax, sdf_draw, pdf, curves, xcol, ycol, pf_col, cont_2d_keys, xlim, ylim, show_ensembles=show_ensembles)

    ax.set_xlabel(xlabel, fontsize=10.2, labelpad=5.5)
    ax.set_ylabel(ylabel, fontsize=10.2, labelpad=4.5)
    ax.tick_params(axis='both', labelsize=9.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(-0.175, 1.045, panel_letter, transform=ax.transAxes, fontsize=15.0, fontweight='bold', va='bottom', ha='left')


# Compact 2-line display wraps for long model names in 1x3 square panels
_SINGLE_WRAP_ED4: dict[str, str] = {
    'ESM3-small-open': 'ESM3-\nsmall-open',
    ESMC_MSR_NAME: 'ESMC-600M-\nMSR',
    ESMC_MSR_S05_NAME: 'ESMC-600M-MSR\nσ = 0.5',
    ESMC6B_MSR_S05_NAME: 'ESMC-6B-MSR\nσ = 0.5',
    'MutateEverything': 'Mutate\nEverything',
}

_SINGLE_WRAP_ED5: dict[str, str] = {
    'ESM-MSR σ=0.5': 'ESM-MSR\nσ = 0.5',
    ESMC6B_MSR_S05_NAME: 'ESMC-6B-MSR\nσ = 0.5',
    'MutateEverything': 'Mutate\nEverything',
}

_PAIR_WRAP_ED5: dict[str, str] = {
    'ProSST+ESMC-6B-MSR σ=0.5': 'ProSST ↔\nESMC-6B-MSR σ=0.5',
    'ProSST+ESM-MSR σ=0.5': 'ProSST ↔\nESM-MSR σ=0.5',
    'ProSST+ESM-MSR': 'ProSST ↔\nESM-MSR',
    'ProSST+ESMC-6B-MSR': 'ProSST ↔\nESMC-6B-MSR',
    'ESM-MSR σ=0.5+ESMC-6B-MSR': 'ESM-MSR σ=0.5 ↔\nESMC-6B-MSR',
    'ESM-MSR+MutateEverything': 'ESM-MSR ↔ ME',
    'ESM-MSR+ESMC-6B-MSR': 'ESM-MSR ↔\nESMC-6B-MSR',
    'MutateEverything+ESMC-6B-MSR': 'ME ↔\nESMC-6B-MSR',
    'ProteinMPNN+ESMC-6B-MSR σ=0.5': 'ProteinMPNN ↔\nESMC-6B-MSR σ=0.5',
    'ProteinMPNN+ESMC-6B-MSR': 'ProteinMPNN ↔\nESMC-6B-MSR',
    'ESM3-small-open+ESMC-6B-MSR σ=0.5': 'ESM3-small-open ↔\nESMC-6B-MSR σ=0.5',
}

# Explicit hand-tuned label specs (data coords (tx, ty), ha, va) for 1x3 near-square panels
_SINGLES_LABELS: dict[tuple[str, str], dict[str, tuple[float, float, str, str]]] = {
    ('thermo', 'func3'): {
        ESMC6B_ZS_NAME: (0.282, 0.432, 'left', 'bottom'),
        ESMC_ZS_NAME: (0.285, 0.326, 'left', 'top'),
        'ProSST': (0.376, 0.480, 'right', 'bottom'),
        'ESM3-small-open': (0.390, 0.382, 'right', 'top'),
        ESMC_MSR_S05_NAME: (0.408, 0.352, 'center', 'top'),
        ESM3_M_NAME: (0.428, 0.478, 'left', 'bottom'),
        ESMC6B_MSR_S05_NAME: (0.484, 0.452, 'left', 'bottom'),
        'ProteinMPNN': (0.432, 0.303, 'right', 'top'),
        'ESM-MSR σ=0.5': (0.608, 0.452, 'left', 'bottom'),
        ESMC_MSR_NAME: (0.550, 0.388, 'right', 'bottom'),
        'SPURS': (0.542, 0.312, 'right', 'top'),
        'ThermoMPNN': (0.598, 0.298, 'left', 'top'),
        'MutateEverything': (0.654, 0.316, 'left', 'top'),
        'ESM-MSR': (0.656, 0.422, 'left', 'bottom'),
        ESMC6B_MSR_NAME: (0.662, 0.378, 'left', 'bottom'),
    },
    ('thermo', 'dom'): {
        ESMC6B_ZS_NAME: (0.315, 0.415, 'left', 'top'),
        ESMC_ZS_NAME: (0.312, 0.464, 'left', 'top'),
        'ProSST': (0.354, 0.538, 'right', 'bottom'),
        'ESM3-small-open': (0.392, 0.578, 'right', 'bottom'),
        ESM3_M_NAME: (0.456, 0.585, 'center', 'bottom'),
        ESMC6B_MSR_S05_NAME: (0.506, 0.539, 'left', 'top'),
        'ProteinMPNN': (0.468, 0.506, 'left', 'top'),
        ESMC_MSR_S05_NAME: (0.364, 0.504, 'center', 'top'),
        'ESM-MSR σ=0.5': (0.576, 0.585, 'left', 'bottom'),
        ESMC_MSR_NAME: (0.552, 0.495, 'right', 'top'),
        'SPURS': (0.592, 0.460, 'left', 'top'),
        'ThermoMPNN': (0.600, 0.416, 'left', 'top'),
        'MutateEverything': (0.654, 0.488, 'left', 'top'),
        'ESM-MSR': (0.662, 0.520, 'left', 'top'),
        ESMC6B_MSR_NAME: (0.660, 0.568, 'left', 'bottom'),
    },
    ('dom', 'func3'): {
        'ThermoMPNN': (0.436, 0.300, 'center', 'top'),
        ESMC6B_ZS_NAME: (0.406, 0.396, 'left', 'bottom'),
        'SPURS': (0.482, 0.318, 'center', 'top'),
        ESMC_ZS_NAME: (0.480, 0.378, 'right', 'bottom'),
        'MutateEverything': (0.518, 0.315, 'center', 'top'),
        ESMC_MSR_NAME: (0.508, 0.402, 'right', 'bottom'),
        'ProSST': (0.506, 0.480, 'right', 'bottom'),
        ESMC_MSR_S05_NAME: (0.520, 0.428, 'right', 'bottom'),
        'ESM-MSR': (0.554, 0.372, 'left', 'top'),
        ESMC6B_MSR_S05_NAME: (0.556, 0.478, 'center', 'bottom'),
        ESM3_M_NAME: (0.580, 0.456, 'left', 'bottom'),
        'ESM-MSR σ=0.5': (0.584, 0.425, 'left', 'bottom'),
        'ESM3-small-open': (0.584, 0.392, 'left', 'top'),
        ESMC6B_MSR_NAME: (0.576, 0.336, 'left', 'top'),
        'ProteinMPNN': (0.564, 0.302, 'left', 'top'),
    },
}

# On the ensembles view: ALL ensemble labels sit OUTSIDE (above/right of) the Pareto frontier pointing inward;
# ALL frontier/source single-model labels sit BELOW/LEFT pointing inward diagonally.
_ENS_SINGLE_LABELS: dict[tuple[str, str], dict[str, tuple[float, float, str, str]]] = {
    ('thermo', 'func3'): {
        'ProSST': (0.312, 0.466, 'left', 'bottom'),
        ESM3_M_NAME: (0.418, 0.390, 'right', 'top'),
        ESMC6B_MSR_S05_NAME: (0.462, 0.358, 'center', 'top'),
        'ESM-MSR σ=0.5': (0.556, 0.396, 'right', 'top'),
        'ESM-MSR': (0.622, 0.368, 'right', 'top'),
        'MutateEverything': (0.608, 0.330, 'right', 'top'),
        ESMC6B_MSR_NAME: (0.672, 0.326, 'left', 'top'),
    },
    ('thermo', 'dom'): {
        'ProteinMPNN': (0.384, 0.518, 'left', 'top'),
        ESMC6B_MSR_S05_NAME: (0.384, 0.580, 'left', 'bottom'),
        'ESM-MSR σ=0.5': (0.542, 0.546, 'right', 'top'),
        'ESM-MSR': (0.615, 0.522, 'right', 'top'),
        'MutateEverything': (0.652, 0.495, 'left', 'top'),
        ESMC6B_MSR_NAME: (0.674, 0.526, 'left', 'top'),
    },
    ('dom', 'func3'): {
        'ProSST': (0.517, 0.470, 'right', 'bottom'),
        ESMC6B_MSR_S05_NAME: (0.490, 0.408, 'left', 'top'),
        ESM3_M_NAME: (0.492, 0.372, 'left', 'top'),
        'ESM-MSR σ=0.5': (0.604, 0.402, 'left', 'top'),
        'ESM3-small-open': (0.578, 0.364, 'left', 'top'),
        'ProteinMPNN': (0.560, 0.314, 'left', 'top'),
    },
}

_ENS_PAIR_LABELS: dict[tuple[str, str], dict[str, tuple[float, float, str, str]]] = {
    ('thermo', 'func3'): {
        'ProSST+ESMC-6B-MSR σ=0.5': (0.490, 0.516, 'right', 'bottom'),
        'ProSST+ESM-MSR σ=0.5': (0.580, 0.516, 'center', 'bottom'),
        'ProSST+ESM-MSR': (0.642, 0.494, 'left', 'bottom'),
        'ProSST+ESMC-6B-MSR': (0.688, 0.466, 'left', 'bottom'),
        'ESM-MSR σ=0.5+ESMC-6B-MSR': (0.706, 0.436, 'left', 'bottom'),
        'ESM-MSR+MutateEverything': (0.710, 0.415, 'left', 'center'),
        'ESM-MSR+ESMC-6B-MSR': (0.712, 0.394, 'left', 'top'),
        'MutateEverything+ESMC-6B-MSR': (0.712, 0.356, 'left', 'top'),
    },
    ('thermo', 'dom'): {
        'ProteinMPNN+ESMC-6B-MSR σ=0.5': (0.524, 0.618, 'center', 'bottom'),
        'ProteinMPNN+ESMC-6B-MSR': (0.658, 0.614, 'left', 'bottom'),
        'ESM-MSR+ESMC-6B-MSR': (0.704, 0.578, 'left', 'bottom'),
        'MutateEverything+ESMC-6B-MSR': (0.706, 0.545, 'left', 'center'),
    },
    ('dom', 'func3'): {
        'ProSST+ESMC-6B-MSR σ=0.5': (0.572, 0.512, 'right', 'bottom'),
        'ProSST+ESM-MSR σ=0.5': (0.598, 0.508, 'left', 'bottom'),
        'ESM3-small-open+ESMC-6B-MSR σ=0.5': (0.608, 0.468, 'left', 'bottom'),
        'ProteinMPNN+ESMC-6B-MSR σ=0.5': (0.612, 0.436, 'left', 'center'),
    },
}


def _place_labels_explicit(ax, sdf_draw, pdf, curves, xcol, ycol, pf_col, cont_2d_keys, *, show_ensembles: bool):
    """Draw explicit diagonal-leader annotations with zero collisions."""
    pair_key = (xcol, ycol)
    s_map = (_ENS_SINGLE_LABELS if show_ensembles else _SINGLES_LABELS)[pair_key]
    wrap_s = _SINGLE_WRAP_ED5 if show_ensembles else _SINGLE_WRAP_ED4
    for key, row in sdf_draw.iterrows():
        xv, yv = float(row[xcol]), float(row[ycol])
        lbl = wrap_s.get(key, row['label'])
        if key == ESM3_M_NAME and ycol == 'func3':
            lbl = 'ESM3-medium\n(118/121)'
        fw = 'bold' if (bool(row[pf_col]) or key in ('ESM-MSR', ESMC6B_MSR_NAME)) else 'semibold'
        if key in s_map:
            tx, ty, ha, va = s_map[key]
        else:
            tx, ty, ha, va = xv - 0.01, yv - 0.01, 'right', 'top'
        ax.annotate(
            lbl, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=8.2 if not show_ensembles else 8.0, fontweight=fw, color=_label_color(key),
            ha=ha, va=va, linespacing=0.95,
            arrowprops=dict(arrowstyle='-', color='#777777', lw=0.65, alpha=0.82, shrinkA=1.5, shrinkB=4.5),
            bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.18),
            zorder=12,
        )
    if show_ensembles:
        p_map = _ENS_PAIR_LABELS[pair_key]
        cpf_col = f'is_pareto_{"tf" if (xcol, ycol)==("thermo","func3") else ("td" if (xcol, ycol)==("thermo","dom") else "df")}'
        for pk in cont_2d_keys:
            d = curves[pk]
            idx = np.flatnonzero(d[cpf_col])
            wi = idx[len(idx) // 2]
            xv, yv = float(d[xcol][wi]), float(d[ycol][wi])
            uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
            col = COL_MSA if uses_msa else COL_NO_MSA
            lbl = _PAIR_WRAP_ED5.get(pk, f"{SHORT_LBL[d['model_a']]} ↔ {SHORT_LBL[d['model_b']]}")
            if pk in p_map:
                tx, ty, ha, va = p_map[pk]
            else:
                tx, ty, ha, va = xv + 0.01, yv + 0.01, 'left', 'bottom'
            ax.annotate(
                lbl, (xv, yv), xytext=(tx, ty), textcoords='data',
                fontsize=7.9, fontweight='bold', color=col, ha=ha, va=va, linespacing=0.95,
                arrowprops=dict(arrowstyle='-', color=col, lw=0.70, alpha=0.82, shrinkA=1.5, shrinkB=4.2),
                bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.18),
                zorder=13,
            )


def _auto_label_points(ax, sdf, pdf, curves, xcol, ycol, pf_col, cont_2d_keys, xlim, ylim, *, show_ensembles: bool):
    _place_labels_explicit(ax, sdf, pdf, curves, xcol, ycol, pf_col, cont_2d_keys, show_ensembles=show_ensembles)
    return
    xs, ys = xlim[1] - xlim[0], ylim[1] - ylim[0]
    items = []
    for key, row in sdf.iterrows():
        lbl = row['label']
        if key == ESM3_M_NAME and ycol == 'func3':
            lbl = 'ESM3-medium (118/121)'
        items.append((
            'single', key, lbl, float(row[xcol]), float(row[ycol]),
            _label_color(key), 'bold' if (bool(row[pf_col]) or key in ('ESM-MSR', ESMC6B_MSR_NAME)) else 'semibold', 8.0,
        ))
    if show_ensembles:
        for pk in cont_2d_keys:
            d = curves[pk]
            idx = np.flatnonzero(d[f'is_pareto_{"tf" if (xcol, ycol)==("thermo","func3") else ("td" if (xcol, ycol)==("thermo","dom") else "df")}'])
            wi = idx[len(idx) // 2]
            xv, yv = float(d[xcol][wi]), float(d[ycol][wi])
            uses_msa = ('MutateEverything' in (d['model_a'], d['model_b']))
            col = COL_MSA if uses_msa else COL_NO_MSA
            lbl = f"{SHORT_LBL[d['model_a']]} ↔ {SHORT_LBL[d['model_b']]}"
            if pk == 'ESM3-small-open+ESMC-6B-MSR σ=0.5':
                lbl = 'ESM3-small-open ↔\nESMC-6B-MSR σ=0.5'
            items.append(('pair', pk, lbl, xv, yv, col, 'bold', 7.8))

    # Fixed data points as obstacles (normalized coords)
    pts_norm = [( (x - xlim[0]) / xs, (y - ylim[0]) / ys ) for _, _, _, x, y, _, _, _ in items]
    placed_boxes = []  # (x0, y0, x1, y1) in normalized axes coords
    placed_segs = []   # ((xn, yn), (cx, cy)) leader lines in normalized coords

    def _seg_cross(a, b, c, d):
        def _ccw(p, q, r):
            return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
        return (_ccw(a, c, d) != _ccw(b, c, d)) and (_ccw(a, b, c) != _ccw(a, b, d))

    # Priority: frontier pairs first, then frontier singles, then remaining singles
    items.sort(key=lambda t: (0 if t[0] == 'pair' else (1 if t[6] == 'bold' else 2), -t[4]))

    cand_offsets = [
        (0.025, 0.045, 'left', 'bottom'), (-0.025, 0.045, 'right', 'bottom'),
        (0.025, -0.045, 'left', 'top'), (-0.025, -0.045, 'right', 'top'),
        (0.045, 0.0, 'left', 'center'), (-0.045, 0.0, 'right', 'center'),
        (0.0, 0.075, 'center', 'bottom'), (0.0, -0.075, 'center', 'top'),
        (0.065, 0.085, 'left', 'bottom'), (-0.065, 0.085, 'right', 'bottom'),
        (0.065, -0.085, 'left', 'top'), (-0.065, -0.085, 'right', 'top'),
        (0.0, 0.13, 'center', 'bottom'), (0.0, -0.13, 'center', 'top'),
        (0.10, 0.05, 'left', 'bottom'), (-0.10, 0.05, 'right', 'bottom'),
        (0.10, -0.05, 'left', 'top'), (-0.10, -0.05, 'right', 'top'),
        (0.0, 0.18, 'center', 'bottom'), (0.0, -0.18, 'center', 'top'),
        (0.14, 0.11, 'left', 'bottom'), (-0.14, 0.11, 'right', 'bottom'),
        (0.14, -0.11, 'left', 'top'), (-0.14, -0.11, 'right', 'top'),
    ]

    # Surgical overrides for tight clusters on the zoomed ensembles view (norm offsets: dx, dy, ha, va)
    ens_overrides = {}
    pair_overrides = {}
    if show_ensembles and (xcol, ycol) == ('dom', 'func3'):
        ens_overrides = {
            ESMC6B_MSR_S05_NAME: (-0.065, 0.015, 'right', 'center'),
            'ESM-MSR σ=0.5': (0.045, -0.025, 'left', 'top'),
            ESM3_M_NAME: (-0.030, -0.045, 'right', 'top'),
            'ESM3-small-open': (0.035, -0.045, 'left', 'top'),
        }
    elif show_ensembles and (xcol, ycol) == ('thermo', 'dom'):
        pair_overrides = {
            'ProteinMPNN+ESMC-6B-MSR σ=0.5': (-0.025, -0.065, 'right', 'top'),
            'ProteinMPNN+ESMC-6B-MSR': (-0.025, -0.055, 'right', 'top'),
        }
    elif show_ensembles and (xcol, ycol) == ('thermo', 'func3'):
        ens_overrides = {
            'ESM-MSR σ=0.5': (-0.025, -0.055, 'right', 'top'),
            'ESM-MSR': (-0.035, 0.020, 'right', 'bottom'),
            'MutateEverything': (-0.035, -0.020, 'right', 'top'),
        }

    for kind, key, lbl, xv, yv, col, fw, fs in items:
        xn, yn = (xv - xlim[0]) / xs, (yv - ylim[0]) / ys
        bw = max(0.065, (0.0118 if fw == 'bold' else 0.0102) * len(lbl))
        bh = 0.052
        ov = ens_overrides.get(key) if kind == 'single' else pair_overrides.get(key)
        if ov is not None:
            dx, dy, ha, va = ov
            cx, cy = xn + dx, yn + dy
            x0 = cx if ha == 'left' else (cx - bw if ha == 'right' else cx - bw / 2)
            y0 = cy if va == 'bottom' else (cy - bh if va == 'top' else cy - bh / 2)
            placed_boxes.append((x0, y0, x0 + bw, y0 + bh))
            placed_segs.append(((xn, yn), (cx, cy)))
            tx, ty = xlim[0] + cx * xs, ylim[0] + cy * ys
            ax.annotate(
                lbl, (xv, yv), xytext=(tx, ty), textcoords='data',
                fontsize=fs, fontweight=fw, color=col, ha=ha, va=va,
                arrowprops=dict(arrowstyle='-', color=col if kind == 'pair' else '#888888', lw=0.65, alpha=0.78, shrinkA=1.5, shrinkB=4.5),
                bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.30),
                zorder=13 if kind == 'pair' else 12,
            )
            continue
        best = None
        best_cost = 1e18
        for dx, dy, ha, va in cand_offsets:
            cx, cy = xn + dx, yn + dy
            x0 = cx if ha == 'left' else (cx - bw if ha == 'right' else cx - bw / 2)
            x1 = x0 + bw
            y0 = cy if va == 'bottom' else (cy - bh if va == 'top' else cy - bh / 2)
            y1 = y0 + bh
            cost = 6.0 * (dx * dx + dy * dy)
            if x0 < 0.015: cost += 80 * (0.015 - x0)
            if x1 > 0.980: cost += 80 * (x1 - 0.980)
            if y0 < 0.02: cost += 80 * (0.02 - y0)
            if y1 > 0.97: cost += 80 * (y1 - 0.97)
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = max(0.0, min(x1, bx1) - max(x0, bx0) + 0.008)
                oy = max(0.0, min(y1, by1) - max(y0, by0) + 0.008)
                if ox > 0 and oy > 0:
                    cost += 200.0 * ox * oy
            for px_n, py_n in pts_norm:
                if (x0 - 0.012) <= px_n <= (x1 + 0.012) and (y0 - 0.012) <= py_n <= (y1 + 0.012):
                    cost += 1.8
            for sa, sb in placed_segs:
                if _seg_cross((xn, yn), (cx, cy), sa, sb):
                    cost += 1.5
            if cost < best_cost:
                best_cost = cost
                best = (cx, cy, ha, va, (x0, y0, x1, y1))
        cx, cy, ha, va, box = best
        placed_boxes.append(box)
        placed_segs.append(((xn, yn), (cx, cy)))
        tx, ty = xlim[0] + cx * xs, ylim[0] + cy * ys
        ax.annotate(
            lbl, (xv, yv), xytext=(tx, ty), textcoords='data',
            fontsize=fs, fontweight=fw, color=col, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color=col if kind == 'pair' else '#888888', lw=0.65, alpha=0.78, shrinkA=1.5, shrinkB=4.5),
            bbox=dict(fc='white', ec='none', alpha=0.86, pad=0.30),
            zorder=13 if kind == 'pair' else 12,
        )


def _tight_axis_lims(vals_list: list[float], pad_lo_frac: float = 0.035, pad_hi_frac: float = 0.030) -> tuple[float, float]:
    arr = np.asarray(vals_list, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    lo, hi = float(arr.min()), float(arr.max())
    span = max(hi - lo, 1e-3)
    return (lo - pad_lo_frac * span, hi + pad_hi_frac * span)


def _ens_slice_vals(sdf, pdf, curves, xcol: str, ycol: str, pf_col: str, cpf_col: str) -> tuple[list[float], list[float]]:
    pf_s = sdf[sdf[pf_col]]
    pf_pts = pf_s[[xcol, ycol]].to_numpy(dtype=np.float64)
    cont_keys = [pk for pk, d in curves.items() if bool(d[cpf_col].any())]
    src_keys = {m for pk in cont_keys for m in (curves[pk]['model_a'], curves[pk]['model_b'])}
    s_draw = sdf[sdf[pf_col] | sdf.index.isin(src_keys)]
    xs = list(s_draw[xcol].to_numpy(dtype=np.float64))
    ys = list(s_draw[ycol].to_numpy(dtype=np.float64))
    for pk, r in pdf.iterrows():
        xv, yv = float(r[xcol]), float(r[ycol])
        if _above_single_frontier(xv, yv, pf_pts):
            xs.append(xv)
            ys.append(yv)
    for pk in cont_keys:
        d = curves[pk]
        xs.extend([float(np.nanmin(d[xcol])), float(np.nanmax(d[xcol]))])
        ys.extend([float(np.nanmin(d[ycol])), float(np.nanmax(d[ycol]))])
        ws_pf = d['weights'][d[cpf_col]]
        if float(np.min(np.abs(ws_pf - 0.50))) <= 0.16:
            r = pdf.loc[pk]
            xs.extend([float(r[f'{xcol}_lo']), float(r[f'{xcol}_hi'])])
            ys.extend([float(r[f'{ycol}_lo']), float(r[f'{ycol}_hi'])])
    return xs, ys


def render_variant(bundle: dict, stem_name: str, *, show_ensembles: bool, out_dir: Path | None = None) -> None:
    sdf, pdf, curves, B = bundle['sdf'], bundle['pdf'], bundle['curves'], bundle['B']
    if show_ensembles:
        # Generous outer whitespace outside the truncated frontier so ensemble labels sit cleanly outside
        xlim_t_a, ylim_f_a = (0.296, 0.870), (0.305, 0.562)
        xlim_t_b, ylim_d_b = (0.375, 0.840), (0.480, 0.650)
        xlim_d_c, ylim_f_c = (0.480, 0.712), (0.298, 0.556)
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.85), facecolor='white')
        fig.subplots_adjust(left=0.062, right=0.990, top=0.800, bottom=0.145, wspace=0.295)
    else:
        # Unclipped full-CI axes with balanced whitespace for 1x3 near-square panels
        xlim_t_a, ylim_f_a = (0.274, 0.788), (0.282, 0.514)
        xlim_t_b, ylim_d_b = (0.274, 0.788), (0.398, 0.610)
        xlim_d_c, ylim_f_c = (0.396, 0.674), (0.282, 0.516)
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.50), facecolor='white')
        fig.subplots_adjust(left=0.062, right=0.990, top=0.860, bottom=0.155, wspace=0.295)

    _draw_slice(
        axes[0], sdf, pdf, curves, 'thermo', 'func3', 'pf_tf', 'is_pareto_tf',
        f"External thermostability: pooled Spearman's ρ\n(12 experimental ΔΔG sets, n = {bundle['n_variants_th']:,})",
        "ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim_t_a, ylim_f_a, 'a', show_ensembles=show_ensembles,
    )
    _draw_slice(
        axes[1], sdf, pdf, curves, 'thermo', 'dom', 'pf_td', 'is_pareto_td',
        f"External thermostability: pooled Spearman's ρ\n(12 experimental ΔΔG sets, n = {bundle['n_variants_th']:,})",
        f"Held-out Domainome: mean per-domain\nSpearman's ρ ({bundle['n_domains']} domains, n = 451,569)",
        xlim_t_b, ylim_d_b, 'b', show_ensembles=show_ensembles,
    )
    _draw_slice(
        axes[2], sdf, pdf, curves, 'dom', 'func3', 'pf_df', 'is_pareto_df',
        f"Held-out Domainome: mean per-domain\nSpearman's ρ ({bundle['n_domains']} unseen domains)",
        "ProteinGym Functional-3: macro Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])",
        xlim_d_c, ylim_f_c, 'c', show_ensembles=show_ensembles,
    )

    if show_ensembles:
        handles = [
            Line2D([0], [0], color=COL_NO_MSA, lw=2.1, label='2-way Pareto (no MSA; w ∈ [0,1])'),
            Line2D([0], [0], color=COL_MSA, lw=2.1, label='2-way Pareto (MSA; w ∈ [0,1])'),
            Line2D([0], [0], color='#444444', lw=1.25, ls='--', label='Single-model 2D Pareto frontier'),
            Line2D([0], [0], marker='D', ls='', color=COL_NO_MSA_FILL, mec='#222222', mew=0.8, ms=6.2, label='50/50 anchor, no MSA (95% CI)'),
            Line2D([0], [0], marker='D', ls='', color=COL_MSA_FILL, mec='#222222', mew=0.8, ms=6.2, label='50/50 anchor, MSA (95% CI)'),
            Line2D([0], [0], marker='D', ls='', color='#e67e22', mec='#873600', mew=0.5, ms=5.4, label='3D-Pareto interior 50/50'),
            Line2D([0], [0], marker='^', ls='', color='#555555', ms=6.2, label='Zero-shot (ProSST hollow WT-view)'),
            Line2D([0], [0], marker='s', ls='', color='#555555', ms=6.0, label='Transfer (deployed WT/dual-view)'),
            Line2D([0], [0], marker='D', ls='', color='#aeb6bf', ms=4.8, alpha=0.6, label='Other 50/50 pair (≥ single frontier)'),
        ]
        fig.legend(
            handles=handles, loc='upper center', bbox_to_anchor=(0.525, 0.992),
            ncol=3, fontsize=8.6, frameon=True, framealpha=0.95, edgecolor='#dddddd', columnspacing=1.8,
        )
    else:
        handles = [
            Line2D([0], [0], color='#444444', lw=1.25, ls='--', label='Single-model 2D Pareto (all 15)'),
            Line2D([0], [0], marker='^', ls='', color='#555555', ms=6.2, label='Zero-shot (ProSST hollow WT-view)'),
            Line2D([0], [0], marker='s', ls='', color='#555555', ms=6.0, label='Transfer (deployed WT/dual-view)'),
            Line2D([0], [0], marker='s', ls='', color='#b57f00', ms=6.0, label='ESMC-600M family (gold)'),
            Line2D([0], [0], marker='s', ls='', color='#880e4f', ms=6.0, label='ESMC-6B family (berry)'),
        ]
        fig.legend(
            handles=handles, loc='upper center', bbox_to_anchor=(0.525, 0.992),
            ncol=5, fontsize=8.5, frameon=True, framealpha=0.95, edgecolor='#dddddd', columnspacing=1.2,
        )

    out_dir = Path(out_dir) if out_dir is not None else EXTENDED_DATA_FIGS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'annotations').mkdir(parents=True, exist_ok=True)
    (out_dir / 'source_data').mkdir(parents=True, exist_ok=True)
    stem = out_dir / stem_name
    style.save(fig, stem)
    plt.close(fig)

    # Companion strictly descriptive Nature Methods legend
    n_var = int(bundle['n_variants_th'])
    n_cl = int(bundle['n_clusters_th'])
    n_dom = int(bundle['n_domains'])
    if show_ensembles:
        ann = (
            'Extended Data Fig. 5 — Three-objective pairwise ensemble Pareto projections across external thermostability, held-out Domainome, and ProteinGym Functional-3.\n\n'
            f'Pairwise linear ensembles across all {len(pdf)} pairs among the 12 core and ESMC-MSR models evaluated on the same three two-dimensional projections as Extended Data Fig. 4: '
            'a, external thermostability versus ProteinGym Functional-3; '
            'b, external thermostability versus held-out Human Domainome 1; '
            'c, held-out Domainome versus ProteinGym Functional-3. '
            'Individual model predictions are standardized by out-of-sample MegaScale-validation standard deviation before linear mixing across weights w ∈ [0, 1] in 5% increments. '
            'Solid curves trace two-dimensional Pareto-optimal ensemble segments (crimson, alignment-free pairs; green, MSA-dependent pairs incorporating Mutate Everything, abbreviated ME; ↔ links paired models), '
            'faded curves show full mixing trajectories of frontier pairs, and bold diamonds with error bars mark equal-weight (w = 0.5) anchors with 95% joint [cluster/domain/unit × seed] bootstrap confidence intervals '
            f'(B = {B:,}). '
            'Orange diamonds indicate additional equal-weight pairs belonging to the three-dimensional Pareto frontier, muted grey diamonds indicate remaining equal-weight pairs not strictly dominated by the single-model frontier, '
            'and dashed staircases reproduce the 15-model single-model two-dimensional Pareto frontier from Extended Data Fig. 4. '
            'Axes zoom onto the frontier region, displaying only each projection\'s two-dimensional frontier single models and constituent models of plotted Pareto curves '
            '(triangles, zero-shot; squares, transfer-learned; hollow triangle, ProSST WT-view additive).\n'
        )
    else:
        ann = (
            'Extended Data Fig. 4 — Three-objective single-model Pareto projections across external thermostability, held-out Domainome, and ProteinGym Functional-3.\n\n'
            'Pairwise two-dimensional projections across three out-of-distribution benchmarks for 15 clean single models (Rosetta excluded as it is not evaluated on Domainome). '
            f'a, External thermostability (pooled deduplicated Spearman\'s ρ across 12 experimental ΔΔG datasets, n = {n_var:,} unique mutations across {n_cl} protein clusters) '
            'versus ProteinGym Functional-3 macro-average Spearman\'s ρ (121 held-out assays: Activity, n = 38; Binding, n = 13; Organismal fitness, n = 70). '
            f'b, External thermostability versus held-out Human Domainome 1 mean per-domain Spearman\'s ρ (n = {n_dom} domains, 451,569 single mutants). '
            'c, Held-out Domainome versus ProteinGym Functional-3. '
            'Triangles denote zero-shot models (hollow triangle, ProSST WT-view additive readout; ESM3-medium evaluated on 118/121 Functional-3 assays omitting three >2,000-residue proteins) '
            'and squares denote transfer-learned models using deployed WT/Dual-view scoring (gold, ESMC-600M family; berry, ESMC-6B family). '
            f'Error bars show 95% joint [cluster/domain/unit × seed] bootstrap confidence intervals (B = {B:,}) for the 12 core and ESMC-MSR models. '
            'Dashed staircases trace the two-dimensional single-model Pareto frontier across all 15 plotted models in each projection.\n'
        )
    atomic_write_text(out_dir / 'annotations' / f'{stem_name}.txt', ann)
    atomic_to_csv(sdf.reset_index(), out_dir / 'source_data' / f'{stem_name}_singles.csv', index=False, float_format='%.5f')
    if show_ensembles:
        atomic_to_csv(pdf.reset_index(), out_dir / 'source_data' / f'{stem_name}_pairs.csv', index=False, float_format='%.5f')
    print(f'Wrote {stem}.png, {stem}.pdf, annotation, and source CSV(s).')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100, help='Bootstrap replicates (default: 100 draft per Rule 8)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', type=Path, default=EXTENDED_DATA_FIGS_DIR, help='Output directory (default: 00_extended_data_figs)')
    ap.add_argument('--refresh', action='store_true')
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()

    cache_path = results_dir('99_misc/pareto_thermo_nonstab', create=True) / f'pareto_3obj_12model_66pairs_B{args.B}.pkl'
    bundle = compute_bundle(args.B, args.seed, args.workers, cache_path, refresh=(args.refresh and not args.plot_only))

    print('\n=== 15 Single-Model 3D Pareto Frontier ===')
    print(bundle['sdf'][['label', 'thermo', 'dom', 'func3', 'mean3', 'pf_3d', 'pf_tf', 'pf_td', 'pf_df']].sort_values('mean3', ascending=False).to_string())
    print('\n=== Top 15 Pairwise 50/50 Ensembles (66 total) ===')
    print(bundle['pdf'][['model_a', 'model_b', 'thermo', 'dom', 'func3', 'mean3']].sort_values('mean3', ascending=False).head(15).to_string(index=False))

    render_variant(bundle, 'extended_data_fig4', show_ensembles=False, out_dir=args.out_dir)
    render_variant(bundle, 'extended_data_fig5', show_ensembles=True, out_dir=args.out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

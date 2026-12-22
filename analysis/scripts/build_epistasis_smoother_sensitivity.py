#!/usr/bin/env python3
"""Build SI Table S3d (`table_S3d_epistasis_smoother_sensitivity_hr.tex`) sensitivity audit
comparing Figure 2e–h predicted-epistasis smoother variants at B = 1,000:
  1. Legacy (+dG_wt):  smooth_25(dG_wt + L_A + L_B, d) across e–h
  2. Canonical (Fig.2): smooth_25(L_A + L_B, d) for e–g; unsmoothed double-centered d for h
  3. Unsmoothed (none): unsmoothed predicted epistasis d across e–h
  4. Within-domain:     beyond_lib (removing per-domain mean from r and r') under smooth(L_A+L_B) and unsmoothed

Outputs (under WT_SI / analysis/results/00_supplementary_figs/):
  - source_data/_epistasis_smoother_sensitivity_sourcedata.csv
  - tables/table_S3d_epistasis_smoother_sensitivity_hr.tex

Usage:
    CUDA_VISIBLE_DEVICES="" MSR_ROOT=/path/to/msr_root PYTHONPATH=src:analysis:. \
      python analysis/scripts/build_epistasis_smoother_sensitivity.py --B 1000
"""
from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import sys
import warnings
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

WT_SI = Path(__file__).resolve().parents[2]
for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E  # noqa: E402
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis.data import _align_id, load_frame  # noqa: E402
from msr_analysis.final_runs import load_final_frame  # noqa: E402
from msr_analysis.paths import BASE, atomic_to_csv, atomic_write_text  # noqa: E402
from msr_analysis.stats import model_family_for_seed_pairing, seed_weights_for_family  # noqa: E402
from pipelines import p06_epistasis_hierarchy as p06  # noqa: E402
from scripts import _si_table_conventions as C  # noqa: E402
from scripts import compute_tobit_linked_si_stats as TL  # noqa: E402


ROSTER_SPECS = [
    ('ESM-MSR', 'ESM-MSR', 'ESM-MSR', None, None),
    ('ESM-MSR (indep. mask.)', 'ESM-MSR (indep. mask.)', 'ESM-MSR (indep. mask.)', None, None),
    ('ESM-MSR σ=0.5', 'ESM-MSR σ=0.5', 'ESM-MSR σ=0.5', None, None),
    ('ESM-MSR (context control)', 'ESM-MSR (context control)', 'ESM-MSR (context control)', None, None),
    ('ESMC-600M-MSR', 'ESMC-600M-MSR', 'ESMC-600M-MSR', None, None),
    ('ESMC-600M-MSR σ=0.5', 'ESMC-600M-MSR σ=0.5', 'ESMC-600M-MSR σ=0.5', None, None),
    ('ESMC-6B-MSR', 'ESMC-6B-MSR', 'ESMC-6B-MSR', None, None),
    ('ESMC-6B-MSR σ=0.5', 'ESMC-6B-MSR σ=0.5', 'ESMC-6B-MSR σ=0.5', None, None),
    ('ESM3-small-open', 'ESM3-small-open', 'ESM3-small-open', 'msrrel@0:comb', 'msrrel@0:wt'),
    ('ProteinMPNN', 'ProteinMPNN', 'ProteinMPNN', 'pmpnn', 'pmpnn+'),
    ('ProSST', 'ProSST', 'ProSST', 'prosst:comb', 'prosst'),
    ('Mutate Everything (Stage 2)', 'MutateEverything', 'Mutate Everything', 'me2', 'me1'),
    ('ThermoMPNN-D', 'ThermoMPNN', 'ThermoMPNN', 'tmpnnd', 'tmpnn'),
    ('SPURS-multi', 'SPURS', 'SPURS', None, None),
    ('GeoDDG-3D', 'GeoDDG-3D', 'GeoDDG-3D', 'geoddg', 'geoddg+'),
    ('Rosetta', 'Rosetta', 'Rosetta', 'rosetta', 'rosetta+'),
]


def _load_fig2_tables() -> tuple[dict[tuple[str, int], E.Table], dict[tuple[str, int], E.Table], list[str], np.ndarray]:
    """Load exact Figure 2d–h unlinked tables (Current xh vs No-dG_wt LA+LB)."""
    fr = load_frame('tsuboyama_capped_test')
    sp, p = fr.spine, fr.preds
    ids = sp['id'].to_numpy(dtype=object)
    idx, base = p06._prep_epi_spine(sp)
    epi_sp = (idx, base)

    f_fin = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0'])
    unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
    have_unf = all((unf_dir / f'seed{sd}' / 'tsuboyama_test.csv').exists() for sd in (1, 2, 3))

    wt_true = np.where((sp['n_mut'] == 1).to_numpy(), sp['y'].to_numpy(float), sp['ddG_additive_ML'].to_numpy(float))
    dG_wt_arr = sp['dG_wt'].to_numpy(float)
    # Match p06 build_fig5a: -dG_add ceiling
    import json
    from msr_analysis.paths import REFERENCE
    dg_json = json.loads((REFERENCE / 'dG_wt.json').read_text())
    c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp['code'].astype(str)])
    neg_dg_add = np.where(np.isfinite(c_exact), -c_exact, -dG_wt_arr)

    tbl_curr: dict[tuple[str, int], E.Table] = {}
    tbl_noadd: dict[tuple[str, int], E.Table] = {}
    model_names: list[str] = []

    def _add(mname: str, s: int, wt_vec: np.ndarray, comb_vec: np.ndarray) -> None:
        tc = p06._make_epi_table_fast(epi_sp, wt_vec, comb_vec, heads=('epi', 'add'))
        tn = copy.copy(tc)
        tn.c = np.zeros_like(tc.c)  # Keep tc.x = c + yA + yB for labels; drop c from predicted smoother!
        tbl_curr[(mname, s)] = tc
        tbl_noadd[(mname, s)] = tn

    from scripts._si_esm3_loaders import load_model_on_frame
    ctx_full = TL.load_ctx_preds(fr, 'splits_oct06_capped-test', 'FINAL_p0')

    for disp, _reg_k, _lbl, ck, wk in ROSTER_SPECS:
        if disp == 'ESM-MSR':
            model_names.append(disp)
            for s in (1, 2, 3):
                _add(disp, s, f_fin.preds['FINAL_p0:wt'][s - 1], f_fin.preds['FINAL_p0:comb'][s - 1])
        elif disp == 'ESM-MSR σ=0.5':
            model_names.append(disp)
            for s in (1, 2, 3):
                _add(disp, s, p['msrp0@0.5:wt'][s - 1], p['msrp0@0.5:comb'][s - 1])
        elif disp == 'ESM-MSR (context control)':
            if ctx_full is not None:
                model_names.append(disp)
                for s in (1, 2, 3):
                    _add(disp, s, f_fin.preds['FINAL_p0:wt'][s - 1], ctx_full[s - 1])
        elif disp in ('ESM-MSR (indep. mask.)', 'ESMC-600M-MSR', 'ESMC-600M-MSR σ=0.5', 'ESMC-6B-MSR', 'ESMC-6B-MSR σ=0.5'):
            _ld = load_model_on_frame(fr, 'tsuboyama_capped_test', disp)
            if _ld is not None and 'wt' in _ld and 'comb' in _ld:
                model_names.append(disp)
                ns_ld = min(_ld['wt'].shape[0], _ld['comb'].shape[0])
                for s in range(ns_ld):
                    _add(disp, s + 1, _ld['wt'][s], _ld['comb'][s])
        elif disp == 'SPURS-multi':
            model_names.append(disp)
            if have_unf:
                for sd in (1, 2, 3):
                    du = pd.read_csv(unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'], low_memory=False)
                    su = _align_id(ids, du['uid'].astype(str).to_numpy(), du['SPURS_single_additive'].to_numpy())
                    mu = _align_id(ids, du['uid'].astype(str).to_numpy(), du['SPURS_multi'].to_numpy())
                    _add(disp, sd, su, mu)
            else:
                for sd in range(p['spursm'].shape[0]):
                    _add(disp, sd + 1, p['spurs'][min(sd, p['spurs'].shape[0] - 1)], p['spursm'][sd])
        else:
            model_names.append(disp)
            ns = p[ck].shape[0]
            for sd in range(ns):
                _add(disp, sd + 1, p[wk][min(sd, p[wk].shape[0] - 1)], p[ck][sd])

    _add('−dG_add', 1, wt_true, neg_dg_add)
    return tbl_curr, tbl_noadd, model_names, dG_wt_arr[idx]


_S3D_STATE: dict = {}


def _s3d_worker_draw(task: tuple[int, np.ndarray, dict]) -> tuple[int, dict]:
    b_i, cnt, sw_map = task
    st = _S3D_STATE
    geom = st['geom']
    pre = st['pre']
    pre_none_plc = st['pre_none_plc']
    seeds_by_m = st['seeds_by_m']
    model_names = st['model_names']
    metrics_extra = ('beyond_rho', 'beyond_lib', 'pair_rho', 'line_rho', 'cell_mag_pooled')

    def _lib_center(vec: np.ndarray, lib_arr: np.ndarray) -> np.ndarray:
        out = np.full(len(vec), np.nan)
        for li in np.where(cnt > 0)[0]:
            m = (lib_arr == li) & np.isfinite(vec)
            if m.any():
                out[m] = vec[m] - vec[m].mean()
        return out

    def _plc_fast(rn: str, vec: np.ndarray):
        g = geom[rn]
        mp_v, mp_li, lv, l_li = [], [], [], []
        for li, M_safe, ok, n_ok, c_cnt, c_keep, r_cnt, r_keep in g['mat_specs']:
            if cnt[li] <= 0:
                continue
            Mz = np.where(ok, vec[M_safe], 0.0)
            mm = float(Mz.sum() / n_ok)
            mp_v.append(mm); mp_li.append(li)
            if c_keep.any():
                lv.append(Mz.sum(axis=0)[c_keep] / c_cnt - mm)
                l_li.append(np.full(int(c_keep.sum()), li, dtype=int))
            if r_keep.any():
                lv.append(Mz.sum(axis=1)[r_keep] / r_cnt - mm)
                l_li.append(np.full(int(r_keep.sum()), li, dtype=int))
        cb = g['cell_batch']
        if cb is not None:
            active = cnt[cb['libs']] > 0
            if active.any():
                cv, offs = p06._dc_batch_eval(cb, vec, active)
                c_li = np.repeat(cb['libs'][active], np.diff(offs))
            else:
                cv, c_li = np.zeros(0), np.zeros(0, dtype=int)
        else:
            cv, c_li = np.zeros(0), np.zeros(0, dtype=int)
        return (
            np.asarray(mp_v, dtype=float), np.asarray(mp_li, dtype=int),
            np.concatenate(lv) if lv else np.zeros(0), np.concatenate(l_li) if l_li else np.zeros(0, dtype=int),
            cv, c_li,
        )

    def _score_vec(rn: str, rm_meas: np.ndarray, rm_lib_c: np.ndarray, rm_plc, rp_vec: np.ndarray, rp_plc=None) -> list[float]:
        g = geom[rn]
        w_row = cnt[g['lib_row']].astype(float)
        rp_lib_c = _lib_center(rp_vec, g['lib_row'])
        beyond = p06._weighted_rho_fast(rp_vec, rm_meas, w_row)
        beyond_lib = p06._weighted_rho_fast(rp_lib_c, rm_lib_c, w_row)

        mt_p, mt_pli, lt, l_li, ct, _ = rm_plc
        mp_p, mp_pli, lp, lp_li, cp, c_li = _plc_fast(rn, rp_vec) if rp_plc is None else rp_plc
        if rp_plc is not None:
            act_p = cnt[mp_pli] > 0
            act_l = cnt[lp_li] > 0
            act_c = cnt[c_li] > 0
            mp_p, mp_pli = mp_p[act_p], mp_pli[act_p]
            lp, lp_li = lp[act_l], lp_li[act_l]
            cp, c_li = cp[act_c], c_li[act_c]
        pw = cnt[mp_pli].astype(float)
        lw = cnt[lp_li].astype(float)
        cw = cnt[c_li].astype(float)
        pair = p06._weighted_rho_fast(mp_p, mt_p, pw, min_n=E.MIN_PAIRS) if len(pw) and float(pw.sum()) >= E.MIN_PAIRS else E.NAN
        line = p06._weighted_rho_fast(lp, lt, lw, min_n=2 * E.MIN_PAIRS) if len(lw) and float(lw.sum()) >= 2 * E.MIN_PAIRS else E.NAN
        cell = p06._weighted_rho_fast(cp, ct, cw, min_n=9) if len(cw) and float(cw.sum()) >= 9.0 else E.NAN
        return [beyond, beyond_lib, pair, line, cell]

    out_b = {}
    for rn in ('all', 'sub0'):
        g = geom[rn]
        sub_t = g['sub_t']
        w_row = cnt[g['lib_row']].astype(float)
        by_lib_sub = g['by_lib_sub']
        idx_sub = np.concatenate([by_lib_sub[li] for li, c in enumerate(cnt) if c > 0 and len(by_lib_sub[li]) for _ in range(int(c))])
        rm_meas = sub_t.dddG - p06._smooth_eval_at(sub_t.x[idx_sub], sub_t.dddG[idx_sub], sub_t.x)
        rm_lib_c = _lib_center(rm_meas, g['lib_row'])
        rm_plc = _plc_fast(rn, rm_meas)

        for m in model_names:
            s_list = seeds_by_m[m]
            sw = sw_map[m]
            vecs_none, vecs_noadd, vecs_leg, s_ws = [], [], [], []
            for s, ws in zip(s_list, sw):
                if ws <= 0:
                    continue
                d_r, add_r, leg_r = pre[(m, s, rn)]
                vecs_none.append(_score_vec(rn, rm_meas, rm_lib_c, rm_plc, d_r, rp_plc=pre_none_plc[(m, s, rn)]))
                if np.nanstd(d_r[idx_sub]) < E.FLAT:
                    rp_r = np.zeros_like(d_r)
                    rp_leg = np.zeros_like(d_r)
                else:
                    rp_r = d_r - p06._smooth_eval_at(add_r[idx_sub], d_r[idx_sub], add_r)
                    rp_leg = d_r - p06._smooth_eval_at(leg_r[idx_sub], d_r[idx_sub], leg_r)
                vecs_noadd.append(_score_vec(rn, rm_meas, rm_lib_c, rm_plc, rp_r))
                vecs_leg.append(_score_vec(rn, rm_meas, rm_lib_c, rm_plc, rp_leg))
                s_ws.append(ws)
            W = np.asarray(s_ws, dtype=float)[:, None]
            for mode, vecs in (('none', vecs_none), ('noadd_lib', vecs_noadd), ('leg_xh', vecs_leg)):
                V = np.asarray(vecs, dtype=float)
                fin = np.isfinite(V)
                with np.errstate(divide='ignore', invalid='ignore'):
                    den = np.sum(np.where(fin, W, 0.0), axis=0)
                    num = np.sum(np.where(fin, W * V, 0.0), axis=0)
                    out_b[(mode, rn, m)] = np.where(den > 0, num / den, np.nan)
    return b_i, out_b


def _eval_unsmoothed_and_beyond_lib(
    tbl_curr: dict[tuple[str, int], E.Table],
    tbl_noadd: dict[tuple[str, int], E.Table],
    model_names: list[str],
    B: int = 100,
    seed: int = 11,
    jobs: int = 6,
) -> tuple[dict[tuple[str, str, str], dict], dict[tuple[str, str, str], np.ndarray]]:
    """Compute exact point estimates and paired joint domain x seed bootstrap draws
    for unsmoothed predicted epistasis (none), legacy smoother (+dG_wt), and beyond_lib.
    Uses vectorized batch double-centering (p06._dc_batch_eval) and multiprocessing."""
    ref = tbl_curr[('ESM-MSR', 1)]
    libs = np.unique(ref.lib)
    lib_to_i = {int(l): i for i, l in enumerate(libs)}
    n_libs = len(libs)

    reg_masks = {
        'all': np.ones(ref.n, dtype=bool),
        'sub0': ref.x > 0.0,
    }
    geom = {}
    for rn, rm in reg_masks.items():
        sub_t = EPI_LIB.subset_epi_table(ref, rm)
        sub_lib_row = np.array([lib_to_i[int(l)] for l in sub_t.lib], dtype=int)
        by_lib_sub = [np.flatnonzero(sub_lib_row == li) for li in range(n_libs)]
        mats = sub_t.matrices()
        mat_specs = []
        cell_items = []
        for M in mats:
            ok = M >= 0
            if ok.sum() < E.MIN_PAIR_CELLS:
                continue
            li = int(lib_to_i[int(sub_t.lib[M[ok][0]])])
            c_cnt = ok.sum(axis=0)
            r_cnt = ok.sum(axis=1)
            c_keep = c_cnt >= E.MIN_LINE
            r_keep = r_cnt >= E.MIN_LINE
            M_safe = np.where(ok, M, 0)
            mat_specs.append((li, M_safe, ok, int(ok.sum()), c_cnt[c_keep], c_keep, r_cnt[r_keep], r_keep))

            dm = EPI_LIB._dc_nan_mask(ok, min_line=E.MIN_LINE)
            if int(dm.sum()) >= 9:
                r_nz = dm.sum(1) > 0
                c_nz = dm.sum(0) > 0
                sub_mask = dm[np.ix_(r_nz, c_nz)]
                sub_M = np.where(sub_mask, M[np.ix_(r_nz, c_nz)], 0)
                cell_items.append((li, sub_M, sub_mask))
        geom[rn] = dict(
            sub_t=sub_t, lib_row=sub_lib_row, by_lib_sub=by_lib_sub,
            mat_specs=mat_specs, cell_batch=p06._pack_dc_batch(cell_items),
        )

    def _precompute_pair_line_cell(rn: str, vec: np.ndarray):
        g = geom[rn]
        mp_v, mp_li, lv, l_li = [], [], [], []
        for li, M_safe, ok, n_ok, c_cnt, c_keep, r_cnt, r_keep in g['mat_specs']:
            Mz = np.where(ok, vec[M_safe], 0.0)
            mm = float(Mz.sum() / n_ok)
            mp_v.append(mm); mp_li.append(li)
            if c_keep.any():
                lv.append(Mz.sum(axis=0)[c_keep] / c_cnt - mm)
                l_li.append(np.full(int(c_keep.sum()), li, dtype=int))
            if r_keep.any():
                lv.append(Mz.sum(axis=1)[r_keep] / r_cnt - mm)
                l_li.append(np.full(int(r_keep.sum()), li, dtype=int))
        cb = g['cell_batch']
        if cb is not None:
            act_all = np.ones(len(cb['libs']), dtype=bool)
            cv, offs = p06._dc_batch_eval(cb, vec, act_all)
            c_li = np.repeat(cb['libs'], np.diff(offs))
        else:
            cv, c_li = np.zeros(0), np.zeros(0, dtype=int)
        return (
            np.asarray(mp_v, dtype=float), np.asarray(mp_li, dtype=int),
            np.concatenate(lv) if lv else np.zeros(0), np.concatenate(l_li) if l_li else np.zeros(0, dtype=int),
            cv, c_li,
        )

    def _lib_center(vec: np.ndarray, lib_arr: np.ndarray, counts: np.ndarray) -> np.ndarray:
        out = np.full(len(vec), np.nan)
        for li in np.where(counts > 0)[0]:
            m = (lib_arr == li) & np.isfinite(vec)
            if m.any():
                out[m] = vec[m] - vec[m].mean()
        return out

    seeds_by_m = {m: sorted([s for (mm, s) in tbl_curr if mm == m]) for m in model_names}
    pre = {}
    pre_none_plc = {}
    for m in model_names:
        for s in seeds_by_m[m]:
            tc = tbl_curr[(m, s)]
            d_all, add_all = E.predicted_dddg(tc, 'epi')
            xh_legacy = tc.c + add_all
            for rn, rm in reg_masks.items():
                d_r = d_all[rm]
                add_r = add_all[rm]
                leg_r = xh_legacy[rm]
                pre[(m, s, rn)] = (d_r, add_r, leg_r)
                pre_none_plc[(m, s, rn)] = _precompute_pair_line_cell(rn, d_r)

    def _score_from_pre_vec(rn: str, counts: np.ndarray, rm_meas: np.ndarray, rm_lib_c: np.ndarray, rm_plc, rp_vec: np.ndarray, rp_plc=None) -> dict:
        g = geom[rn]
        w_row = counts[g['lib_row']].astype(float)
        rp_lib_c = _lib_center(rp_vec, g['lib_row'], counts)
        beyond = p06._weighted_rho_fast(rp_vec, rm_meas, w_row)
        beyond_lib = p06._weighted_rho_fast(rp_lib_c, rm_lib_c, w_row)

        mt_p, mt_pli, lt, l_li, ct, c_li_t = rm_plc
        mp_p, mp_pli, lp, lp_li, cp, c_li = _precompute_pair_line_cell(rn, rp_vec) if rp_plc is None else rp_plc
        pw = counts[mp_pli].astype(float)
        lw = counts[lp_li].astype(float)
        cw = counts[c_li].astype(float)
        pair = p06._weighted_rho_fast(mp_p, mt_p, pw, min_n=E.MIN_PAIRS) if float(pw.sum()) >= E.MIN_PAIRS else E.NAN
        line = p06._weighted_rho_fast(lp, lt, lw, min_n=2 * E.MIN_PAIRS) if float(lw.sum()) >= 2 * E.MIN_PAIRS else E.NAN
        cell = p06._weighted_rho_fast(cp, ct, cw, min_n=9) if len(cw) and float(cw.sum()) >= 9.0 else E.NAN
        return dict(beyond_rho=beyond, beyond_lib=beyond_lib, pair_rho=pair, line_rho=line, cell_mag_pooled=cell)

    def _score_none_from_pre(rn: str, counts: np.ndarray, rm_meas: np.ndarray, rm_lib_c: np.ndarray, rm_plc, m: str, s: int) -> dict:
        d_r, _, _ = pre[(m, s, rn)]
        return _score_from_pre_vec(rn, counts, rm_meas, rm_lib_c, rm_plc, d_r, rp_plc=pre_none_plc[(m, s, rn)])

    # Point estimates (counts = 1 everywhere)
    ones = np.ones(n_libs, dtype=int)
    point_stats: dict[tuple[str, str, str], dict] = {}
    for rn in ('all', 'sub0'):
        g = geom[rn]
        sub_t = g['sub_t']
        w_row = ones[g['lib_row']].astype(float)
        rm_meas = sub_t.dddG - E.smooth_on(sub_t.x, sub_t.dddG)
        rm_lib_c = _lib_center(rm_meas, g['lib_row'], ones)
        rm_plc = _precompute_pair_line_cell(rn, rm_meas)
        for m in model_names:
            s_none, s_noadd_lib, s_leg = [], [], []
            for s in seeds_by_m[m]:
                s_none.append(_score_none_from_pre(rn, ones, rm_meas, rm_lib_c, rm_plc, m, s))
                d_r, add_r, leg_r = pre[(m, s, rn)]
                rp_r = np.zeros_like(d_r) if np.nanstd(d_r) < E.FLAT else (d_r - E.smooth_on(add_r, d_r))
                s_noadd_lib.append(_score_from_pre_vec(rn, ones, rm_meas, rm_lib_c, rm_plc, rp_r))
                rp_leg = np.zeros_like(d_r) if np.nanstd(d_r) < E.FLAT else (d_r - E.smooth_on(leg_r, d_r))
                s_leg.append(_score_from_pre_vec(rn, ones, rm_meas, rm_lib_c, rm_plc, rp_leg))
            def _sd_of(lst: list[dict], k: str) -> float:
                arr_v = np.asarray([x[k] for x in lst], dtype=float)
                arr_v = arr_v[np.isfinite(arr_v)]
                return float(np.std(arr_v, ddof=1)) if len(arr_v) >= 2 else float('nan')

            point_stats[('none', rn, m)] = {k: float(np.nanmean([x[k] for x in s_none])) for k in s_none[0]}
            point_stats[('none_sd', rn, m)] = {k: _sd_of(s_none, k) for k in s_none[0]}
            point_stats[('noadd_lib', rn, m)] = {k: float(np.nanmean([x[k] for x in s_noadd_lib])) for k in s_noadd_lib[0]}
            point_stats[('noadd_lib_sd', rn, m)] = {k: _sd_of(s_noadd_lib, k) for k in s_noadd_lib[0]}
            point_stats[('leg_xh', rn, m)] = {k: float(np.nanmean([x[k] for x in s_leg])) for k in s_leg[0]}
            point_stats[('leg_xh_sd', rn, m)] = {k: _sd_of(s_leg, k) for k in s_leg[0]}
            point_stats[('n_seeds', rn, m)] = len(seeds_by_m[m])

    # Joint domain x seed bootstrap matching p06 seed=11 RNG exactly
    rng = np.random.default_rng(seed)
    fam_ns_pairs = sorted({(model_family_for_seed_pairing(m), len(seeds_by_m[m])) for m in model_names})
    sw_by_fam_ns = {(fam, ns): seed_weights_for_family(fam, ns, B, base_seed=seed) * float(ns) for fam, ns in fam_ns_pairs if ns > 1}

    metrics_extra = ('beyond_rho', 'beyond_lib', 'pair_rho', 'line_rho', 'cell_mag_pooled')
    reps_store: dict[tuple[str, str, str], np.ndarray] = {
        (mode, rn, m): np.full((B, len(metrics_extra)), np.nan, dtype=float)
        for mode in ('none', 'noadd_lib', 'leg_xh') for rn in ('all', 'sub0') for m in model_names
    }

    tasks = []
    for b_i in range(B):
        cnt = rng.multinomial(n_libs, np.full(n_libs, 1.0 / n_libs))
        sw_map = {
            m: (sw_by_fam_ns[(model_family_for_seed_pairing(m), len(seeds_by_m[m]))][b_i] if len(seeds_by_m[m]) > 1 else np.ones(1, dtype=float))
            for m in model_names
        }
        tasks.append((b_i, cnt, sw_map))

    _S3D_STATE.clear()
    _S3D_STATE.update(geom=geom, pre=pre, pre_none_plc=pre_none_plc, seeds_by_m=seeds_by_m, model_names=model_names)
    try:
        if jobs > 1 and B > 1:
            with mp.get_context('fork').Pool(jobs) as pool:
                results = pool.map(_s3d_worker_draw, tasks, chunksize=max(1, B // (jobs * 4)))
        else:
            results = [_s3d_worker_draw(tk) for tk in tasks]
    finally:
        _S3D_STATE.clear()

    for b_i, out_b in results:
        for k_store, vec in out_b.items():
            reps_store[k_store][b_i] = vec

    return point_stats, reps_store


def _one_sided_p(delta: np.ndarray) -> float:
    ok = np.isfinite(delta)
    if not ok.any():
        return float('nan')
    d = delta[ok]
    return float((np.sum(d <= 0.0) + 1.0) / (len(d) + 1.0))


def _assemble_legacy_and_canonical_tables(
    T_canon: pd.DataFrame,
    reps_canon: np.ndarray,
    mnames_p06: list[str],
    specs: list[tuple[str, str, str]],
    extra_pt: dict,
    extra_reps: dict,
    tbl_curr: dict[tuple[str, int], E.Table] | None = None,
    seed: int = 11,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Assemble paired Legacy Global-Pooled (+dG_wt across 5 levels) and Canonical Per-Domain (4 scored levels: d, e, g, h)
    DataFrames plus worst-case one-sided paired bootstrap p_IUT dicts over the 8 clean external Fig. 2 comparators."""
    metrics_extra = ('beyond_rho', 'beyond_lib', 'pair_rho', 'line_rho', 'cell_mag_pooled')
    m_to_ex = {k: i for i, k in enumerate(metrics_extra)}
    k_to_p06 = {k: i for i, k in enumerate(mnames_p06)}
    m_to_row = {m: i for i, (m, _, _) in enumerate(specs)}

    B_n = reps_canon.shape[0]
    nd_ref = int(T_canon['n_domains'].iloc[0])
    nn_ref = int(T_canon['n_doubles'].iloc[0])

    # Compute genuine global-pooled naive_rho (all_doubles & dG_add > 0) for Legacy column using exact seed=11 domain/seed draws
    leg_naive_pt: dict[tuple[str, str], float] = {}
    leg_naive_sd: dict[tuple[str, str], float] = {}
    leg_naive_reps: dict[tuple[str, str], np.ndarray] = {}
    if tbl_curr is not None:
        ref = tbl_curr[('ESM-MSR', 1)]
        libs = np.unique(ref.lib)
        lib_to_i = {int(l): i for i, l in enumerate(libs)}
        n_libs = len(libs)
        rng_n = np.random.default_rng(seed)
        counts_b = rng_n.multinomial(n_libs, np.full(n_libs, 1.0 / n_libs), size=B_n)
        seeds_by_m = {m: sorted([s for (mm, s) in tbl_curr if mm == m]) for m, _, _ in specs}
        fam_ns_pairs = sorted({(model_family_for_seed_pairing(m), len(seeds_by_m[m])) for m, _, _ in specs})
        sw_by_fam_ns = {(fam, ns): seed_weights_for_family(fam, ns, B_n, base_seed=seed) * float(ns) for fam, ns in fam_ns_pairs if ns > 1}
        reg_masks = {'all': np.ones(ref.n, dtype=bool), 'sub0': ref.x > 0.0}
        ones_l = np.ones(n_libs, dtype=int)
        for rn, rm in reg_masks.items():
            y_r = ref.dddG[rm]
            lr_r = np.array([lib_to_i[int(l)] for l in ref.lib[rm]], dtype=int)
            w_ones = ones_l[lr_r].astype(float)
            for m, _, _ in specs:
                s_list = seeds_by_m[m]
                d_s = [E.predicted_dddg(tbl_curr[(m, s)], 'epi')[0][rm] for s in s_list]
                pts_s = [p06._weighted_rho_fast(d_arr, y_r, w_ones) for d_arr in d_s]
                leg_naive_pt[(rn, m)] = float(np.nanmean(pts_s))
                fin_s = [v for v in pts_s if np.isfinite(v)]
                leg_naive_sd[(rn, m)] = float(np.std(fin_s, ddof=1)) if len(fin_s) >= 2 else np.nan
                ns = len(s_list)
                sw_m = sw_by_fam_ns[(model_family_for_seed_pairing(m), ns)] if ns > 1 else np.ones((B_n, 1), dtype=float)
                reps_m = np.full(B_n, np.nan, dtype=float)
                for b_i in range(B_n):
                    w_b = counts_b[b_i][lr_r].astype(float)
                    vs = [p06._weighted_rho_fast(d_s[si], y_r, w_b) for si in range(ns) if sw_m[b_i, si] > 0]
                    ws = [sw_m[b_i, si] for si in range(ns) if sw_m[b_i, si] > 0]
                    va, wa = np.asarray(vs, float), np.asarray(ws, float)
                    fin = np.isfinite(va)
                    den = float(np.sum(wa[fin]))
                    reps_m[b_i] = float(np.sum(wa[fin] * va[fin]) / den) if den > 0 else np.nan
                leg_naive_reps[(rn, m)] = reps_m

    leg_rows = []
    leg_reps: dict[tuple[str, str], np.ndarray] = {}
    canon_reps: dict[tuple[str, str], np.ndarray] = {}

    for m, _, _ in specs:
        mi = m_to_row[m]
        for met in ('naive_rho', 'beyond_rho', 'pair_rho', 'line_rho', 'cell_mag_pooled'):
            for is_sub0 in (False, True):
                met_key = f'{met}_sub0' if is_sub0 else met
                rn = 'sub0' if is_sub0 else 'all'

                if met_key in k_to_p06:
                    ki = k_to_p06[met_key]
                    canon_reps[(m, met_key)] = reps_canon[:, mi, ki]

                if met == 'naive_rho':
                    if (rn, m) in leg_naive_reps:
                        arr_r = leg_naive_reps[(rn, m)]
                        leg_reps[(m, met_key)] = arr_r
                        ok = np.isfinite(arr_r)
                        lo, hi = (float(np.quantile(arr_r[ok], 0.025)), float(np.quantile(arr_r[ok], 0.975))) if ok.any() else (np.nan, np.nan)
                        se = float(np.std(arr_r[ok], ddof=1)) if ok.sum() > 1 else np.nan
                        leg_rows.append(dict(
                            model=m, metric=met_key, value=leg_naive_pt[(rn, m)], lo=lo, hi=hi, se=se,
                            seed_sd=leg_naive_sd[(rn, m)], n_domains=nd_ref, n_doubles=nn_ref, B=B_n,
                        ))
                    else:
                        ki = k_to_p06[met_key]
                        leg_reps[(m, met_key)] = reps_canon[:, mi, ki]
                        r0 = T_canon[(T_canon['model'] == m) & (T_canon['metric'] == met_key)].iloc[0].to_dict()
                        leg_rows.append(r0)
                elif m == '−dG_add':
                    leg_reps[(m, met_key)] = np.zeros(B_n, dtype=float)
                    leg_rows.append(dict(
                        model=m, metric=met_key, value=0.0, lo=0.0, hi=0.0, se=0.0,
                        seed_sd=np.nan, n_domains=nd_ref, n_doubles=nn_ref, B=B_n,
                    ))
                else:
                    arr_r = extra_reps[('leg_xh', rn, m)][:, m_to_ex[met]]
                    leg_reps[(m, met_key)] = arr_r
                    val = float(extra_pt[('leg_xh', rn, m)][met])
                    ok = np.isfinite(arr_r)
                    lo, hi = (float(np.quantile(arr_r[ok], 0.025)), float(np.quantile(arr_r[ok], 0.975))) if ok.any() else (np.nan, np.nan)
                    se = float(np.std(arr_r[ok], ddof=1)) if ok.sum() > 1 else np.nan
                    leg_rows.append(dict(
                        model=m, metric=met_key, value=val, lo=lo, hi=hi, se=se,
                        seed_sd=float(extra_pt.get(('leg_xh_sd', rn, m), {}).get(met, np.nan)),
                        n_domains=nd_ref, n_doubles=nn_ref, B=B_n,
                    ))

    T_leg = pd.DataFrame(leg_rows)
    # Exact 8 clean external comparators shown in Main Figure 2 (never include ESM-MSR variants or ESMC family in Fig. 2 p_IUT!)
    fig2_clean_comps = [
        'ProSST', 'ProteinMPNN', 'ESM3-small-open',
        'Mutate Everything (Stage 2)', 'ThermoMPNN-D', 'SPURS-multi',
        'GeoDDG-3D', 'Rosetta',
    ]
    comps = [m for m in fig2_clean_comps if (m, 'naive_rho') in leg_reps]
    p_iut: dict[tuple[str, str], float] = {}
    for met in ('naive_rho', 'beyond_rho', 'pair_rho', 'line_rho', 'cell_mag_pooled'):
        for is_sub0 in (False, True):
            met_key = f'{met}_sub0' if is_sub0 else met
            p_list_leg = [_one_sided_p(leg_reps[('ESM-MSR', met_key)] - leg_reps[(cm, met_key)]) for cm in comps]
            p_iut[('leg', met_key)] = float(np.nanmax(p_list_leg))
            if ('ESM-MSR', met_key) in canon_reps:
                p_list_can = [_one_sided_p(canon_reps[('ESM-MSR', met_key)] - canon_reps[(cm, met_key)]) for cm in comps]
                p_iut[('canon', met_key)] = float(np.nanmax(p_list_can))
    return T_leg, T_canon, p_iut


def _build_sourcedata_and_table_s3d(
    T_canon: pd.DataFrame,
    reps_canon: np.ndarray,
    mnames_p06: list[str],
    specs: list[tuple[str, str, str]],
    extra_pt: dict,
    extra_reps: dict,
    model_names: list[str],
    B: int,
) -> tuple[pd.DataFrame, Path]:
    """Build Table S3d source data CSV + LaTeX table comparing Canonical Per-Domain vs. Pooled smoother modes."""
    metrics_extra = ('beyond_rho', 'beyond_lib', 'pair_rho', 'line_rho', 'cell_mag_pooled')
    m_to_ex = {k: i for i, k in enumerate(metrics_extra)}
    k_to_p06 = {k: i for i, k in enumerate(mnames_p06)}
    m_to_row = {m: i for i, (m, _, _) in enumerate(specs)}

    src_rows = []
    for rn, reg_lbl in (('all', 'all_doubles'), ('sub0', 'dG_add_gt0')):
        for mode_k, mode_lbl in (
            ('per_domain', 'Canonical Per-domain (Fig. 2d-h)'),
            ('curr_xh', 'Legacy pooled 25bin(dG_wt+LA+LB)'),
            ('noadd', 'Pooled 25bin(LA+LB)'),
            ('none', 'Pooled unsmoothed'),
        ):
            mets_for_mode = ('beyond_rho', 'line_rho', 'cell_mag_pooled') if mode_k == 'per_domain' else metrics_extra
            for met in mets_for_mode:
                if mode_k == 'curr_xh' and met == 'beyond_lib':
                    continue
                met_p06 = f'{met}_sub0' if rn == 'sub0' else met
                vals_by_m = {}
                reps_by_m = {}
                for m in model_names:
                    mi = m_to_row[m]
                    if mode_k == 'per_domain':
                        val = float(T_canon[(T_canon['model'] == m) & (T_canon['metric'] == met_p06)].iloc[0]['value'])
                        rep = reps_canon[:, mi, k_to_p06[met_p06]]
                    elif mode_k == 'curr_xh':
                        val = float(extra_pt[('leg_xh', rn, m)][met])
                        rep = extra_reps[('leg_xh', rn, m)][:, m_to_ex[met]]
                    else:
                        use_mode = 'noadd_lib' if mode_k == 'noadd' else 'none'
                        val = float(extra_pt[(use_mode, rn, m)][met])
                        rep = extra_reps[(use_mode, rn, m)][:, m_to_ex[met]]
                    vals_by_m[m] = val
                    reps_by_m[m] = rep

                for m in model_names:
                    p_vs_msr = np.nan if m == 'ESM-MSR' else _one_sided_p(reps_by_m['ESM-MSR'] - reps_by_m[m])
                    ok = np.isfinite(reps_by_m[m])
                    lo = float(np.quantile(reps_by_m[m][ok], 0.025)) if ok.any() else np.nan
                    hi = float(np.quantile(reps_by_m[m][ok], 0.975)) if ok.any() else np.nan
                    n_s = int(extra_pt.get(('n_seeds', rn, m), 1))
                    if mode_k == 'per_domain':
                        r_tc = T_canon[(T_canon['model'] == m) & (T_canon['metric'] == met_p06)].iloc[0]
                        val_sd = float(r_tc['seed_sd']) if 'seed_sd' in r_tc and pd.notna(r_tc['seed_sd']) else np.nan
                    elif mode_k == 'curr_xh':
                        val_sd = float(extra_pt[('leg_xh_sd', rn, m)][met])
                    else:
                        use_sd_k = 'noadd_lib_sd' if mode_k == 'noadd' else 'none_sd'
                        val_sd = float(extra_pt[(use_sd_k, rn, m)][met])
                    src_rows.append(dict(
                        regime=reg_lbl, mode=mode_k, mode_label=mode_lbl, metric=met, model=m,
                        value=vals_by_m[m], value_sd=val_sd, n_seeds=n_s, lo=lo, hi=hi, p_one_sided=p_vs_msr, B=B,
                    ))

    df_src = pd.DataFrame(src_rows)
    df_src['model'] = df_src['model'].replace({'Mutate Everything Stage 2': 'Mutate Everything (Stage 2)'})
    src_dir = C.SUPP_SRC
    src_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(df_src, src_dir / '_epistasis_smoother_sensitivity_sourcedata.csv', index=False, float_format='%.5f')

    # Render clean two-panel LaTeX table S3d comparing Canonical Per-Domain (Fig. 2d-h) vs. Pooled/Unsmoothed variants
    col_specs = [
        ('beyond_rho', 'per_domain', r'\textbf{Per-dom.}'),
        ('beyond_rho', 'noadd', r'Pooled'),
        ('beyond_rho', 'none', r'Unsm.'),
        ('beyond_lib', 'noadd', r'Dom.-cent.'),
        ('beyond_lib', 'none', r'Unsm.'),
        ('line_rho', 'per_domain', r'\textbf{Per-dom.}'),
        ('line_rho', 'noadd', r'Pooled'),
        ('line_rho', 'none', r'Unsm.'),
        ('cell_mag_pooled', 'per_domain', r'\textbf{Per-dom.}'),
        ('cell_mag_pooled', 'none', r'Pooled'),
    ]
    n_cols = 1 + len(col_specs)
    row_order = C.sort_models_canonical(df_src['model'].unique().tolist(), msr_first='ESM-MSR')

    def _build_subtable_rows(reg_lbl: str) -> list[str]:
        sub = df_src[df_src['regime'] == reg_lbl]
        row_dicts = []
        for m in row_order:
            leaked = C.is_leaked(m, 'tsuboyama_capped_test', canonical_megascale=False)
            rd = {'model': m, 'leaked': leaked}
            for ci, (met, mk, _) in enumerate(col_specs):
                rm = sub[(sub['metric'] == met) & (sub['mode'] == mk) & (sub['model'] == m)]
                if len(rm):
                    r0 = rm.iloc[0]
                    rd[f'v_{ci}'] = float(r0['value'])
                    rd[f'sd_{ci}'] = float(r0['value_sd']) if pd.notna(r0['value_sd']) else np.nan
                    rd[f'p_{ci}'] = float(r0['p_one_sided']) if pd.notna(r0['p_one_sided']) else np.nan
                else:
                    rd[f'v_{ci}'] = rd[f'sd_{ci}'] = rd[f'p_{ci}'] = np.nan
            row_dicts.append(rd)

        bests = {
            ci: C.bold_best_clean(row_dicts, f'v_{ci}', higher_is_better=True, decimals=3)
            for ci in range(len(col_specs))
        }
        out_rows: list[str] = []
        prev_grp = None
        for i, rd in enumerate(row_dicts):
            m = rd['model']
            cells = [C.standardize_model_name(m, leaked=rd['leaked'])]
            for ci in range(len(col_specs)):
                v, sd, pv = rd[f'v_{ci}'], rd[f'sd_{ci}'], rd[f'p_{ci}']
                dag = ''
                if m != 'ESM-MSR' and np.isfinite(pv) and pv < 0.05:
                    dag = r'$^\dagger$' if pv >= 0.01 else r'$^\ddagger$'
                cells.append(C.fmt_val_sd(v, sd, digits=3, bold=(i in bests[ci]), compact=True, suffix=dag))
            prev_grp = C.append_grouped_row(
                out_rows, prev_grp, m, ' & '.join(cells) + r' \\', n_cols=n_cols, canonical=False,
            )
        return out_rows

    rows_all = _build_subtable_rows('all_doubles')
    rows_gt0 = _build_subtable_rows('dG_add_gt0')

    header_lines = [
        r'{} & \multicolumn{3}{c}{Floor-corr.\ $\rho$} & \multicolumn{2}{c}{Dom.-cent.\ pooled} & \multicolumn{3}{c}{Partner $\rho$} & \multicolumn{2}{c}{Mut.\ inter.\ $\rho$} \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-6} \cmidrule(lr){7-9} \cmidrule(lr){10-11}',
        'Model & ' + ' & '.join(lbl for _, _, lbl in col_specs) + r' \\',
    ]
    b_tex = f'{B:,}'.replace(',', '{,}')
    common_methods = (
        r'comparing the canonical per-domain grouping (Main Fig.~2d--h) against global-pooled and unsmoothed variants: '
        r"\textbf{Per-dom.} fits adaptive per-domain quantile-bin smoothers ($\le 15$ bins) on measured $\Delta G_{\mathrm{add}}$ and predicted $L_A+L_B$ (identical to $\Delta G_{\mathrm{wt}}+L_A+L_B$ within each domain since $\Delta G_{\mathrm{wt}}$ is constant, collapsing $-\Delta G_{\mathrm{add}}$ to $0.000$) and averages Spearman's $\rho$ across the 13 domains (unsmoothed double-centered $d$ on Mut.\ inter.); "
        r'\textbf{Pooled} pools all 12,455 doubles using global $\mathrm{smooth}_{25}(\Delta G_{\mathrm{add}})$ on measured and $\mathrm{smooth}_{25}(L_A+L_B)$ on predicted residuals (unsmoothed double-centered $d$ on Mut.\ inter.); '
        r'\textbf{Dom.-cent.} additionally subtracts per-domain means from pooled residuals; '
        r'and \textbf{Unsm.} applies no predicted smoother.'
    )
    hr_metrics = r'Values report mean $\pm$ SD across independent training seeds ($n=3$ for transfer-learned models; $n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).'
    boot_note = (
        rf'Daggers mark one-sided paired joint domain $\times$ seed bootstrap superiority of ESM-MSR ($B={b_tex}$): '
        r'$^\dagger p<0.05$, $^\ddagger p<0.01$.'
    )
    leak_note = (
        r'Best clean value per column is bolded across Groups 1--6 (excluding context control and externally leaked models marked $^*$, '
        r'Table~\ref{tab:si_leakage_audit_main}).'
    )

    cap_all = C.build_standard_caption(
        (
            r"Sensitivity of Main Fig.~2d--h epistasis hierarchy Spearman's $\rho$ across all Homology-Restricted MegaScale test doubles "
            r'($n = 12{,}455$ across 13 domains; unlinked latent predictions) ' + common_methods
        ),
        metrics_note=hr_metrics,
        bootstrap_note=boot_note,
        leak_note=leak_note,
    )
    cap_gt0 = C.build_standard_caption(
        (
            r"Companion to Table~\ref{tab:si_epistasis_smoother_sensitivity} restricted to unsaturated Homology-Restricted MegaScale test doubles "
            r'($\Delta G_{\mathrm{add}} > 0$, $n = 7{,}405$ across 13 domains; unlinked latent predictions) ' + common_methods
        ),
        metrics_note=hr_metrics,
        bootstrap_note=boot_note,
        leak_note=leak_note,
    )

    tex_all = C.render_table(
        caption_title=r'Epistasis Hierarchy Sensitivity to Predicted Floor-Smoother Choice (All Test Doubles; $n = 12{,}455$)',
        caption_body=cap_all,
        label='tab:si_epistasis_smoother_sensitivity',
        col_spec='l' + 'c' * len(col_specs),
        header_lines=header_lines,
        body_rows=rows_all,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3pt',
    )
    tbl_path = C.TABLES_DIR / 'table_S3d_epistasis_smoother_sensitivity_hr.tex'
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(tbl_path, tex_all)
    return df_src, tbl_path


def _fmt_p_iut(p: float, B_val: int = 1000) -> str:
    if not np.isfinite(p):
        return 'n/a'
    min_p = 1.0 / max(B_val + 1, 1)
    if B_val >= 10000 and p <= 1.5 * min_p:
        return '< 10^{-4}'
    if B_val >= 1000 and p <= 1.5 * min_p:
        return '< 10^{-3}'
    if p < 0.01:
        return f'= {p:.4f}'
    if p < 0.10:
        return f'= {p:.3f}'
    return f'= {p:.2f}'


def _render_comparison_figure(
    T_leg: pd.DataFrame,
    T_canon: pd.DataFrame,
    p_iut: dict,
    B: int,
) -> Path:
    """Render side-by-side comparison (Legacy Global-Pooled +ΔG_wt vs. Canonical Per-Domain Main Fig. 2d–h) with NO embedded figure title or caption."""
    entries = p06.hier_entries_deployed_compact()
    name_map = {
        p06.P0_EPI_NAME: 'ESM-MSR',
        'ME stage 2': 'Mutate Everything (Stage 2)',
        'SPURS multi': 'SPURS-multi',
    }
    comp_entries = [(name_map.get(n, n), reg_k, col, lab) for (n, reg_k, col, lab) in entries]

    cols = [dict(name=n, cat=c, color=col, label=lab) for n, c, col, lab in comp_entries]
    ys, spans = style.layout_grouped_columns(cols, gap=1.18)

    levels = [
        ('naive_rho', 'Raw non-additivity ρ', '#0f172a'),
        ('beyond_rho', 'Floor-corrected epistasis ρ', '#1d4ed8'),
        ('line_rho', 'Partner-identity epistasis ρ', '#047857'),
        ('cell_mag_pooled', 'Mutant-pair interaction ρ', '#6d28d9'),
    ]
    xlim = (-0.36, 0.96)
    dash_hw = 0.43
    horiz_cats = {'zeroshot': '0-shot', 'transfer': 'Transfer', 'supervised': 'Sup.'}

    fig, axes = plt.subplots(4, 2, figsize=(15.8, 13.4), sharex=True, sharey=True, facecolor='white')
    fig.subplots_adjust(left=0.145, right=0.985, top=0.935, bottom=0.062, hspace=0.30, wspace=0.08)

    col_tags = [
        ('leg', T_leg, 'Legacy global-pooled: smooth₂₅(ΔG_wt + L_A + L_B)'),
        ('canon', T_canon, 'Canonical per-domain (Main Fig. 2d–h): mean over 13 domains'),
    ]
    letters_l = ['d', 'e', 'g', 'h']
    letters_r = ["d'", "e'", "g'", "h'"]

    for r_i, (met, lvl_ttl, lvl_col) in enumerate(levels):
        for c_i, (ctag, T_cur, col_desc) in enumerate(col_tags):
            ax = axes[r_i, c_i]
            if met == 'naive_rho':
                r_ctrl = T_cur[(T_cur['model'] == '−dG_add') & (T_cur['metric'] == 'naive_rho')]
                if len(r_ctrl) and np.isfinite(r_ctrl.iloc[0]['value']):
                    ax.axvline(float(r_ctrl.iloc[0]['value']), color='#c0392b', ls=':', lw=1.9, zorder=2.6)

            for c_d, yv in zip(cols, ys):
                row_m = T_cur[(T_cur['model'] == c_d['name']) & (T_cur['metric'] == met)].iloc[0]
                r_sub0 = T_cur[(T_cur['model'] == c_d['name']) & (T_cur['metric'] == f'{met}_sub0')].iloc[0]
                val = float(row_m['value'])
                val0 = float(r_sub0['value'])
                lo = float(row_m['lo'])
                hi = float(row_m['hi'])

                ax.barh(yv, val, height=0.68, color=c_d['color'], alpha=0.88, edgecolor='black', lw=0.70, zorder=3)
                ax.errorbar(val, yv, xerr=[[max(val - lo, 0)], [max(hi - val, 0)]], fmt='none', ecolor=style.RING, elinewidth=1.2, capsize=2.1, zorder=5)
                if np.isfinite(val0):
                    ax.plot([val0, val0], [yv - dash_hw, yv + dash_hw], color='#111111', lw=2.2, zorder=4.3, solid_capstyle='butt')

                x_txt = max(hi, val, val0 if np.isfinite(val0) else 0.0, 0.0) + 0.016
                ax.text(
                    x_txt, yv, f'{val:.2f}' + (f' ({val0:.2f})' if np.isfinite(val0) else ''),
                    ha='left', va='center', fontsize=8.5, color='#1e293b', zorder=8,
                    bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.18),
                )

            if r_i == 0 and c_i == 1:
                handles = [
                    Line2D([0], [0], color='#111111', marker='|', markersize=9, markeredgewidth=2.2, ls='None', label=r'$\Delta G_{\mathrm{add}} > 0$'),
                    Line2D([0], [0], color='#c0392b', ls=':', lw=1.9, label=r'$-\Delta G_{\mathrm{add}}$'),
                ]
                ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.99, 0.02), fontsize=9.2, frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cbd5e1')

            ax.axvline(0, color='black', lw=0.9, zorder=2.5)
            ax.grid(axis='x', color=style.GRID, lw=0.6, zorder=0)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_xlim(*xlim)
            ax.set_ylim(ys[-1] + 0.68, ys[0] - 0.68)
            ax.set_yticks(ys)
            if c_i == 0:
                ax.set_yticklabels([c_d['label'] for c_d in cols], fontsize=10.5, ha='right', va='center')
                for i_s, (cat, (y0, y1)) in enumerate(spans.items()):
                    if i_s % 2:
                        ax.axhspan(y0 - 0.76, y1 + 0.76, color='#000000', alpha=0.045, lw=0, zorder=0)
                    tr = ax.get_yaxis_transform()
                    ax.text(-0.27, (y0 + y1) / 2, horiz_cats[cat], transform=tr, rotation=90, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#475569')
            else:
                for i_s, (cat, (y0, y1)) in enumerate(spans.items()):
                    if i_s % 2:
                        ax.axhspan(y0 - 0.76, y1 + 0.76, color='#000000', alpha=0.045, lw=0, zorder=0)

            ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
            ax.tick_params(axis='x', labelsize=10.2, labelbottom=(r_i == 3))
            if r_i == 3:
                ax.set_xlabel(f"Spearman's ρ  ({col_desc})", fontsize=10.2, labelpad=6)

            p_all = p_iut[(ctag, met)]
            p_gt0 = p_iut[(ctag, f'{met}_sub0')]
            let = letters_l[r_i] if c_i == 0 else letters_r[r_i]
            hdr_lbl = f'{let}.  {lvl_ttl}' if c_i == 0 else f'{let}.  ' + (
                'Per-domain raw δΔΔG' if r_i == 0 else (
                    'Per-domain floor-corr. (no ΔG_wt mismatch)' if r_i == 1 else (
                        'Per-domain site-pair-centered partners' if r_i == 2 else 'Per-domain unsmoothed double-centered'
                    )
                )
            )
            ax.set_title(hdr_lbl, loc='left', fontsize=10.6, fontweight='bold', color=lvl_col, pad=6)
            ax.text(
                1.0, 1.022,
                rf'$p_{{\mathrm{{IUT}}}}$ all ${_fmt_p_iut(p_all, B)}$,  (>0) ${_fmt_p_iut(p_gt0, B)}$',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=8.6, color=lvl_col,
            )

    axes[0, 0].text(0.5, 1.18, 'Legacy Global-Pooled (+ΔG_wt)', transform=axes[0, 0].transAxes,
                    ha='center', va='bottom', fontsize=11.6, fontweight='bold', color='#0f172a')
    axes[0, 1].text(0.5, 1.18, 'Canonical Per-Domain (Main Fig. 2d–h)', transform=axes[0, 1].transAxes,
                    ha='center', va='bottom', fontsize=11.6, fontweight='bold', color='#0f172a')

    out_stem = WT_SI / 'analysis/results/00_supplementary_figs/_fig2dh_smoother_comparison'
    style.save(fig, out_stem)

    ann_dir = WT_SI / 'analysis/results/00_supplementary_figs/annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_txt = (
        f'Supplementary Figure — Side-by-Side Comparison of Legacy Global-Pooled (+ΔG_wt) vs. Canonical Per-Domain Main Figure 2d–h Epistasis Hierarchy\n'
        f'===============================================================================================================================================\n\n'
        f'Paired B = {B:,} joint domain x seed bootstrap (seed = 11) on Homology-Restricted MegaScale test doubles '
        f'(n = 12,455 across 13 domains; 7,405 unsaturated with ΔG_add > 0 kcal/mol).\n\n'
        f'Columns:\n'
        f'  - Left (d, e, g, h): Legacy global-pooled (+ΔG_wt) formulation subtracting smooth_25(ΔG_wt + L_A + L_B, d) on the predicted side across levels e, g, h and pooling Spearman\'s rho across all 13 domains.\n'
        f"  - Right (d', e', g', h'): Canonical Main Figure 2d–h per-domain formulation: (d') per-domain mean raw non-additivity; (e') per-domain adaptive quantile-bin smoother (<=15 bins, >=25 doubles/bin) on measured ΔG_add and predicted L_A + L_B (collapsing -ΔG_add identically to 0.000 without ΔG_wt leakage); (g') per-domain site-pair-centered partner offsets; (h') per-domain NaN-aware double-centered unsmoothed predictions directly against per-domain floor-corrected r_meas.\n\n"
        f'In-panel annotations report bar point estimates for all doubles (with unsaturated ΔG_add > 0 in parentheses and vertical black ticks), 95% bootstrap CIs, and worst-case one-sided paired bootstrap p_IUT for ESM-MSR > all 8 clean comparators.\n'
    )
    atomic_write_text(ann_dir / '_fig2dh_smoother_comparison.txt', ann_txt)
    return out_stem.with_suffix('.png')


def _render_legacy_fig2dh(
    T_leg: pd.DataFrame,
    p_iut: dict,
    B: int,
) -> Path:
    """Render standalone 5-row Legacy (+ΔG_wt) Figure 2d–h matching the exact archival 5-level global-pooled visual layout."""
    from main_figures.figure2 import _render_svg_to_rgb

    svg_path = WT_SI / '_assets' / 'epistasis_levels_unified_5row_legacy_dg.svg'
    img_rhs = _render_svg_to_rgb(svg_path, scale=3.0)

    # Reverse-map model names to p06.hier_entries_deployed_compact() names
    rev_map = {
        'ESM-MSR': p06.P0_EPI_NAME,
        'Mutate Everything (Stage 2)': 'ME stage 2',
        'Mutate Everything Stage 2': 'ME stage 2',
        'SPURS-multi': 'SPURS multi',
    }
    T_draw = T_leg.copy()
    T_draw['model'] = T_draw['model'].replace(rev_map)
    p0_entries = p06.hier_entries_deployed_compact()
    legacy_5_levels = [
        ('naive_rho', 'Raw non-additivity'),
        ('beyond_rho', 'Floor-corrected epistasis'),
        ('pair_rho', 'Site-pair level'),
        ('line_rho', 'Partner level'),
        ('cell_mag_pooled', 'Mutant interaction level'),
    ]

    fig = plt.figure(figsize=(13.8, 18.2), facecolor='white')
    gs_rhs = fig.add_gridspec(1, 1, left=0.042, right=0.992, top=0.990, bottom=0.036)
    ax_rhs = fig.add_subplot(gs_rhs[0, 0])
    ax_rhs.imshow(img_rhs, interpolation='lanczos')
    ax_rhs.set_axis_off()

    fig.canvas.draw()
    pr_box = ax_rhs.get_position()

    svg_w, svg_h = 1348.0, 1767.0
    svg_cards_y = [(6.0, 320.0), (352.0, 320.0), (698.0, 320.0), (1044.0, 320.0), (1390.0, 320.0)]

    ax_x0 = pr_box.x0 + pr_box.width * (242.0 / svg_w)
    ax_w = pr_box.width * (252.0 / svg_w)
    axes_dh = np.empty(5, dtype=object)
    for i, (cy, ch) in enumerate(svg_cards_y):
        ax_y_top = pr_box.y1 - pr_box.height * ((cy + 52.0) / svg_h)
        ax_y_bot = pr_box.y1 - pr_box.height * ((cy + ch - 8.0) / svg_h)
        axes_dh[i] = fig.add_axes([ax_x0, ax_y_bot, ax_w, ax_y_top - ax_y_bot])
    for i in range(1, 5):
        axes_dh[i].sharex(axes_dh[0])

    p06._draw_hierarchy_axes_horizontal(
        axes_dh, T_draw, p0_entries, legacy_5_levels,
        overlay_sub0=True, yt_fontsize=14.6, annotate_values=False,
        show_titles=False, transparent_bg=True, legend_in_header=True,
    )
    axes_dh[-1].set_xlabel("Pooled Spearman's ρ", fontsize=17.0, labelpad=4)

    level_hdr_specs = [
        ('naive_rho_sub0', 248.0, '#f1f5f9', '#334155'),
        ('beyond_rho_sub0', 318.0, '#eff6ff', '#1d4ed8'),
        ('pair_rho_sub0', 314.0, '#fff7ed', '#c2410c'),
        ('line_rho_sub0', 186.0, '#ecfdf5', '#047857'),
        ('cell_mag_pooled_sub0', 446.0, '#f5f3ff', '#6d28d9'),
    ]
    for (cy, _ch), (met_k, x_svg, hdr_bg, hdr_col) in zip(svg_cards_y, level_hdr_specs):
        p_gt0 = float(p_iut.get(('leg', met_k), np.nan))
        if np.isfinite(p_gt0):
            x_pos = pr_box.x0 + pr_box.width * (x_svg / svg_w)
            y_pos = pr_box.y1 - pr_box.height * ((cy + 23.0) / svg_h)
            fig.text(
                x_pos, y_pos,
                rf'($\Delta G_{{\mathrm{{add}}}}>0$: $p_{{\mathrm{{IUT}}}}{_fmt_p_iut(p_gt0, B).replace(" ", "")}$)',
                ha='left', va='center',
                fontsize=12.2 if met_k == 'cell_mag_pooled_sub0' else 12.8, fontweight='semibold', color=hdr_col,
                bbox=dict(fc=hdr_bg, ec='none', pad=0.12),
                zorder=10,
            )

    fig.canvas.draw()
    for letter, (cy, _) in zip(('d', 'e', 'f', 'g', 'h'), svg_cards_y):
        y_card_top = pr_box.y1 - pr_box.height * (cy / svg_h) + 0.004
        fig.text(pr_box.x0 - 0.028, y_card_top, letter, ha='left', va='top', fontsize=23.5, fontweight='bold')

    out_stem = WT_SI / 'analysis/results/00_supplementary_figs/_fig2dh_legacy_dg_smoother'
    style.save(fig, out_stem)

    ann_dir = WT_SI / 'analysis/results/00_supplementary_figs/annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_txt = (
        f'Supplementary Figure — Alternative Figure 2d–h Under Legacy (+ΔG_wt) Floor Smoother on Both Measured and Predicted Epistasis\n'
        f'=============================================================================================================================\n\n'
        f'Exact original five-level epistasis hierarchy layout (d–h) evaluated under the legacy formulation subtracting '
        f'smooth_25(ΔG_wt + L_A + L_B, d) on the predicted side across levels e–h alongside smooth_25(ΔG_wt + y_A + y_B, δΔΔG) '
        f'on the measured labels (Homology-Restricted MegaScale test doubles, n = 12,455 across 13 domains; B = {B:,} joint '
        f'domain x seed bootstrap; vertical black ticks mark the unsaturated ΔG_add > 0 subset, n = 7,405).\n'
    )
    atomic_write_text(ann_dir / '_fig2dh_legacy_dg_smoother.txt', ann_txt)
    return out_stem.with_suffix('.png')


def main() -> None:
    import pickle
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000)')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--replot_only', action='store_true', help='Re-render from cached bootstrap in /tmp')
    ap.add_argument('--plots', action='store_true', help='Also render _fig2dh_smoother_comparison and _fig2dh_legacy_dg_smoother')
    ap.add_argument('--skip_table', action='store_true', help='Skip overwriting Table S3d & sourcedata (useful for B=100 plot drafts)')
    args = ap.parse_args()

    cache_p = Path(f'/tmp/s3d_boot_cache_B{args.B}.pkl')
    if args.replot_only and cache_p.exists():
        with open(cache_p, 'rb') as f:
            T_canon, reps_canon, mnames, specs, extra_pt, extra_reps, model_names = pickle.load(f)
    else:
        tbl_curr, _tbl_noadd, model_names, _ = _load_fig2_tables()
        specs = [(m, m, 'epi') for m in model_names] + [('−dG_add', '−dG_add', 'epi')]
        T_canon, reps_canon, mnames = p06._fast_boot_epistasis_models(tbl_curr, specs, B=args.B, seed=11, jobs=args.jobs)
        extra_pt, extra_reps = _eval_unsmoothed_and_beyond_lib(tbl_curr, tbl_curr, model_names, B=args.B, seed=11, jobs=args.jobs)
        with open(cache_p, 'wb') as f:
            pickle.dump((T_canon, reps_canon, mnames, specs, extra_pt, extra_reps, model_names), f)

    if not args.skip_table:
        _df_src, tbl_path = _build_sourcedata_and_table_s3d(T_canon, reps_canon, mnames, specs, extra_pt, extra_reps, model_names, B=args.B)
        print(f'Wrote SI Table S3d: {tbl_path}')

    if args.plots:
        tbl_curr_p, _, _, _ = _load_fig2_tables()
        T_leg, T_can_out, p_iut = _assemble_legacy_and_canonical_tables(
            T_canon, reps_canon, mnames, specs, extra_pt, extra_reps, tbl_curr=tbl_curr_p, seed=11,
        )
        p_cmp = _render_comparison_figure(T_leg, T_can_out, p_iut, B=args.B)
        p_leg = _render_legacy_fig2dh(T_leg, p_iut, B=args.B)
        print(f'Wrote comparison plot: {p_cmp}')
        print(f'Wrote legacy Fig. 2d-h: {p_leg}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Build Supplementary Figure: Between-Site vs. Within-Site Decomposition of the
ESM-MSR LoRA-Scale (σ = 0 -> 1) Trajectory across Held-Out ProteinGym and Domainome 1.0.

Layout (1 x 3 horizontal panels with panel letters a-c and panel titles Overall, Between Sites,
Within-Site; zero embedded suptitle/caption):
  - Panel a (Overall): Δ Spearman's ρ vs. ESM-MSR σ = 0 across σ in {0, 0.25, 0.50, 0.75, 1.00}.
  - Panel b (Between Sites): Between-site Δ Spearman's ρ vs. ESM-MSR σ = 0.
  - Panel c (Within-Site): Within-site Δ Spearman's ρ vs. ESM-MSR σ = 0.

Cohorts (4-part homology holdout filter against the 172 Homology-Restricted MegaScale training
libraries; no PG_DROP):
  - Held-out ProteinGym (5 functional categories): 170 qualifying assays with >= 5 sites of
    >= 5 distinct single mutants and non-zero within-site experimental variance (37,641 sites,
    623,629 single mutants; Stability n=37, Expression n=17, Activity n=37, Organismal fitness
    n=68, Binding n=11; 5 sparse assays and CCDB_ECOLI_Adkar_2012, which reports constant
    per-site scores, are excluded so Panels a-c share an identical 170-assay denominator).
  - Held-out Domainome 1.0: 436 domains (24,526 qualifying sites >= 5 mutations, 450,689
    deduplicated single mutants).

Exports:
  - analysis/results/00_supplementary_figs/_sigma_bw_decomposition.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_sigma_bw_decomposition.txt
  - analysis/results/00_supplementary_figs/source_data/_sigma_bw_decomposition_summary.csv
  - analysis/results/00_supplementary_figs/pvalues/_sigma_bw_decomposition_pvalues.csv

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_sigma_bw_decomposition_si.py --fast    # B = 100 draft
    PYTHONPATH=src:analysis:. python analysis/scripts/build_sigma_bw_decomposition_si.py --B 10000
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import rankdata

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import proteingym as PG
from msr_analysis.data import _align_id, build_spine
from msr_analysis.heldout import excluded
from msr_analysis.paths import (
    ESM3_S0_PGYM_WT,
    ESM_MSR_S0_BENCH,
    ESM_MSR_S0_PGYM_WT,
    FINAL_BENCH,
    FINAL_PGYM_WT,
    FINAL_PGYM_WT_S025,
    FINAL_PGYM_WT_S05,
    FINAL_PGYM_WT_S075,
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
    esm3_catalog_file,
    resolve_family_dir,
)

SIGMA_GRID = (0.0, 0.25, 0.50, 0.75, 1.00)
SIGMA_TAGS = ('0.0', '0.25', '0.5', '0.75', '1.0')
SEEDS = (1, 2, 3)
PG_CATS = ('Stability', 'Expression', 'Activity', 'OrganismalFitness', 'Binding')
PG_CAT_SHORT = {
    'Stability': 'Stability',
    'Expression': 'Expression',
    'Activity': 'Activity',
    'OrganismalFitness': 'Organismal fitness',
    'Binding': 'Binding',
}
PG_CAT_MARKER = {
    'Stability': 'o',
    'Expression': 's',
    'Activity': '^',
    'OrganismalFitness': 'D',
    'Binding': 'v',
}
DOM_COLOR = '#1e293b'
DOM_MARKER = 'P'
_REF_CKPT_DIR = 'FINAL_' + 'p0'


def _pval_two_sided(diff_reps: np.ndarray) -> float:
    b = len(diff_reps)
    lo_f = float(np.mean(diff_reps <= 0.0))
    hi_f = float(np.mean(diff_reps >= 0.0))
    return max(2.0 * min(lo_f, hi_f), 1.0 / (b + 1.0))


def _fmt_p(p: float, B: int) -> str:
    floor = 1.0 / (B + 1.0)
    if p <= floor + 1e-12:
        return f'<{floor:.4f}' if B >= 1000 else f'<{floor:.3f}'
    if p < 0.001:
        return f'{p:.4f}'
    return f'{p:.3f}'


# ---------------------------------------------------------------------------
# Part 1: Held-out ProteinGym (170 qualifying >=5-site assays across 5 cats)
# ---------------------------------------------------------------------------
def _score_one_pgym_assay(
    dms_id: str,
    pgym_dirs: dict[str, list[Path]],
) -> dict | None:
    """Compute per-seed (overall, between-site, within-site) Spearman's ρ for one ProteinGym assay."""
    ref_file = pgym_dirs['1.0'][0] / f'{dms_id}.csv'
    if not ref_file.exists():
        return None
    base_df = pd.read_csv(ref_file, usecols=['mutant', 'DMS_score'], low_memory=False)
    mut_s = base_df['mutant'].astype(str)
    y_all = base_df['DMS_score'].to_numpy(dtype=float)
    is_single = (~mut_s.str.contains(':', regex=False)).to_numpy() & np.isfinite(y_all)
    if int(is_single.sum()) < 10:
        return None

    sub = pd.DataFrame({
        'mutant': mut_s.to_numpy()[is_single],
        'y': y_all[is_single],
        'row_idx': np.flatnonzero(is_single),
    }).drop_duplicates(subset=['mutant'], keep='first').reset_index(drop=True)

    mut_arr = sub['mutant'].to_numpy(dtype=str)
    y = sub['y'].to_numpy(dtype=float)
    pos = np.array([m[1:-1] for m in mut_arr], dtype=object)

    _, site_inv, site_cnt = np.unique(pos, return_inverse=True, return_counts=True)
    qual_sites = np.flatnonzero(site_cnt >= 5)
    if len(qual_sites) < 5:
        return None

    n_sites = len(site_cnt)
    order_site = np.argsort(site_inv, kind='mergesort')
    site_bounds = np.searchsorted(site_inv[order_site], np.arange(n_sites + 1))

    ry_ov = rankdata(y)
    ry_ov -= ry_ov.mean()
    nrm_ov = np.linalg.norm(ry_ov)
    if nrm_ov <= 1e-12:
        return None
    ry_ov_u = ry_ov / nrm_ov

    y_site_means = np.bincount(site_inv, weights=y, minlength=n_sites) / site_cnt
    ry_bet = rankdata(y_site_means[qual_sites])
    ry_bet -= ry_bet.mean()
    nrm_bet = np.linalg.norm(ry_bet)
    ry_bet_u = (ry_bet / nrm_bet) if nrm_bet > 1e-12 else None

    wit_specs = []
    for sid in qual_sites:
        ix = order_site[site_bounds[sid]:site_bounds[sid + 1]]
        ry = rankdata(y[ix])
        ry -= ry.mean()
        nrm = np.linalg.norm(ry)
        if nrm > 1e-12:
            wit_specs.append((ix, ry / nrm))
    if not wit_specs:
        return None

    mut_to_pos = {m: i for i, m in enumerate(mut_arr)}

    def _eval_file(fpath: Path) -> tuple[float, float, float]:
        df_p = pd.read_csv(fpath, usecols=['mutant', 'wt_lora_pred'], low_memory=False)
        fm = df_p['mutant'].astype(str).to_numpy()
        fp = df_p['wt_lora_pred'].to_numpy(dtype=float)
        if len(fm) == len(base_df) and np.array_equal(fm[sub['row_idx'].to_numpy()], mut_arr):
            vec = fp[sub['row_idx'].to_numpy()]
        else:
            vec = np.full(len(mut_arr), np.nan, dtype=float)
            for m, v in zip(fm, fp):
                j = mut_to_pos.get(m)
                if j is not None and np.isnan(vec[j]):
                    vec[j] = v
        if not np.isfinite(vec).all():
            return np.nan, np.nan, np.nan

        sd = float(np.std(vec))
        Z = (vec - float(np.mean(vec))) / (sd if sd > 1e-12 else 1.0)
        p_sm = np.bincount(site_inv, weights=Z, minlength=n_sites) / site_cnt

        rx_ov = rankdata(Z)
        rx_ov -= rx_ov.mean()
        nrm = np.linalg.norm(rx_ov)
        ov_r = float(np.dot(rx_ov / nrm, ry_ov_u)) if nrm > 1e-12 else np.nan

        if ry_bet_u is not None:
            rx_b = rankdata(p_sm[qual_sites])
            rx_b -= rx_b.mean()
            nb = np.linalg.norm(rx_b)
            bet_r = float(np.dot(rx_b / nb, ry_bet_u)) if nb > 1e-12 else np.nan
        else:
            bet_r = np.nan

        w_vals = []
        for ix, ry_u in wit_specs:
            rx_w = rankdata(Z[ix])
            rx_w -= rx_w.mean()
            nw = np.linalg.norm(rx_w)
            if nw > 1e-12:
                w_vals.append(float(np.dot(rx_w / nw, ry_u)))
        wit_r = float(np.mean(w_vals)) if w_vals else np.nan
        return ov_r, bet_r, wit_r

    out = {
        'dms_id': dms_id,
        'n_singles': int(len(mut_arr)),
        'n_qual_sites': int(len(qual_sites)),
    }
    for key, dir_list in pgym_dirs.items():
        ovs, bets, wits = [], [], []
        for dpath in dir_list:
            o, b, w = _eval_file(dpath / f'{dms_id}.csv')
            ovs.append(o); bets.append(b); wits.append(w)
        out[key] = (np.array(ovs, dtype=float), np.array(bets, dtype=float), np.array(wits, dtype=float))
    return out


def compute_proteingym_matrices(procs: int = 8) -> dict:
    ref = PG.pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref.index)
    pgym_dirs = {
        '0.0':  [ESM_MSR_S0_PGYM_WT],
        '0.25': [FINAL_PGYM_WT_S025 / _REF_CKPT_DIR / f's{s}' for s in SEEDS],
        '0.5':  [FINAL_PGYM_WT_S05  / _REF_CKPT_DIR / f's{s}' for s in SEEDS],
        '0.75': [FINAL_PGYM_WT_S075 / _REF_CKPT_DIR / f's{s}' for s in SEEDS],
        '1.0':  [FINAL_PGYM_WT      / _REF_CKPT_DIR / f's{s}' for s in SEEDS],
        'esm3_zs': [ESM3_S0_PGYM_WT],
    }

    with ThreadPoolExecutor(max_workers=procs) as ex:
        results = list(ex.map(lambda d: _score_one_pgym_assay(d, pgym_dirs), dms_ids))
    results = [r for r in results if r is not None]

    qual_ids = [r['dms_id'] for r in results]
    cats = ref.loc[qual_ids, 'category'].astype(str).to_numpy()
    uniprots = ref.loc[qual_ids, 'UniProt_ID'].astype(str).to_numpy() if 'UniProt_ID' in ref.columns else np.array([d.split('_')[0] for d in qual_ids])

    mats = {}
    for key in pgym_dirs:
        ns = len(pgym_dirs[key])
        ov = np.vstack([r[key][0] for r in results]).T
        bet = np.vstack([r[key][1] for r in results]).T
        wit = np.vstack([r[key][2] for r in results]).T
        assert ov.shape == (ns, len(results))
        mats[key] = dict(ov=ov, bet=bet, wit=wit)

    return dict(
        dms_ids=np.array(qual_ids, dtype=object),
        cats=cats,
        uniprots=uniprots,
        n_singles=int(sum(r['n_singles'] for r in results)),
        n_sites=int(sum(r['n_qual_sites'] for r in results)),
        mats=mats,
    )


def bootstrap_proteingym(pg_data: dict, B: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cats = pg_data['cats']
    uniprots = pg_data['uniprots']
    mats = pg_data['mats']
    n_assays = len(cats)

    rng = np.random.default_rng(seed)
    assay_weights = np.zeros((B, n_assays), dtype=float)
    cat_masks = {}
    for c in PG_CATS:
        idx_c = np.flatnonzero(cats == c)
        cat_masks[c] = idx_c
        u_c, inv_c = np.unique(uniprots[idx_c], return_inverse=True)
        n_u = len(u_c)
        draws_u = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B)
        assay_weights[:, idx_c] = draws_u[:, inv_c]

    sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B) / 3.0

    def _boot_key(key: str, mname: str) -> dict[str, tuple[float, np.ndarray]]:
        arr = mats[key][mname]
        per_assay_pt = np.nanmean(arr, axis=0)
        sw = sw3 if arr.shape[0] == 3 else np.ones((B, 1))
        savg = np.tensordot(sw, arr, axes=([1], [0]))
        res = {}
        cat_pts, cat_reps = [], []
        for c in PG_CATS:
            ix = cat_masks[c]
            pt = float(np.nanmean(per_assay_pt[ix]))
            sub_v = savg[:, ix]
            sub_w = assay_weights[:, ix]
            fin = np.isfinite(sub_v)
            we = np.where(fin, sub_w, 0.0)
            reps = np.sum(np.where(fin, we * sub_v, 0.0), axis=1) / np.maximum(we.sum(axis=1), 1.0)
            res[c] = (pt, reps)
            cat_pts.append(pt); cat_reps.append(reps)
        res['PG avg'] = (float(np.mean(cat_pts)), np.mean(np.vstack(cat_reps), axis=0))
        return res

    store = {}
    for key in (*SIGMA_TAGS, 'esm3_zs'):
        for mname in ('ov', 'bet', 'wit'):
            store[(key, mname)] = _boot_key(key, mname)

    summ_rows, pval_rows = [], []
    metric_map = [('ov', 'overall'), ('bet', 'between'), ('wit', 'within')]
    for key in (*SIGMA_TAGS, 'esm3_zs'):
        sg_val = np.nan if key == 'esm3_zs' else float(key)
        arm_lbl = 'ESM3-small-open' if key == 'esm3_zs' else ('ESM-MSR σ = 0' if key == '0.0' else f'ESM-MSR (σ = {key})')
        for c in (*PG_CATS, 'PG avg'):
            n_a = int(len(cat_masks[c])) if c in cat_masks else int(n_assays)
            rec = dict(dataset='ProteinGym (held-out)', subset=c, n_units=n_a, sigma=sg_val, arm=arm_lbl)
            for mname, mcol in metric_map:
                pt, reps = store[(key, mname)][c]
                rec[f'{mcol}_rho'] = pt
                rec[f'{mcol}_lo'] = float(np.percentile(reps, 2.5))
                rec[f'{mcol}_hi'] = float(np.percentile(reps, 97.5))
                if key not in ('0.0', 'esm3_zs'):
                    pt0, reps0 = store[('0.0', mname)][c]
                    d_reps = reps - reps0
                    d_pt, d_lo, d_hi = pt - pt0, float(np.percentile(d_reps, 2.5)), float(np.percentile(d_reps, 97.5))
                    pv = _pval_two_sided(d_reps)
                    rec[f'{mcol}_delta_vs_s0'] = d_pt
                    rec[f'{mcol}_delta_vs_s0_lo'] = d_lo
                    rec[f'{mcol}_delta_vs_s0_hi'] = d_hi
                    rec[f'{mcol}_p_vs_s0'] = pv
                    pval_rows.append(dict(
                        dataset='ProteinGym (held-out)', subset=c, metric=mcol,
                        arm=arm_lbl, reference='ESM-MSR σ = 0',
                        point_arm=pt, point_ref=pt0, delta=d_pt, lo=d_lo, hi=d_hi,
                        p_two_sided=pv, p_str=_fmt_p(pv, B), sig=bool(d_lo > 0 or d_hi < 0), B=B,
                    ))
                    ptz, repsz = store[('esm3_zs', mname)][c]
                    dz_reps = reps - repsz
                    dz_pt, dz_lo, dz_hi = pt - ptz, float(np.percentile(dz_reps, 2.5)), float(np.percentile(dz_reps, 97.5))
                    pvz = _pval_two_sided(dz_reps)
                    pval_rows.append(dict(
                        dataset='ProteinGym (held-out)', subset=c, metric=mcol,
                        arm=arm_lbl, reference='ESM3-small-open',
                        point_arm=pt, point_ref=ptz, delta=dz_pt, lo=dz_lo, hi=dz_hi,
                        p_two_sided=pvz, p_str=_fmt_p(pvz, B), sig=bool(dz_lo > 0 or dz_hi < 0), B=B,
                    ))
            summ_rows.append(rec)
    return pd.DataFrame(summ_rows), pd.DataFrame(pval_rows)


# ---------------------------------------------------------------------------
# Part 2: Held-out Domainome 1.0 (436 domains, native ESM-MSR σ = 0 -> 1)
# ---------------------------------------------------------------------------
def compute_domainome_matrices() -> dict:
    sp = build_spine('domainome')
    hom = excluded('domainome')
    keep = (~sp['group'].astype(str).isin(hom).to_numpy()) & sp['use'].to_numpy() & (sp['n_mut'].to_numpy() == 1)
    sp_sub = sp.loc[keep].copy().drop_duplicates(subset=['group', 'mut'], keep='first').reset_index(drop=True)
    ids_ref = sp_sub['id'].astype(str).to_numpy()
    y = sp_sub['y'].to_numpy(dtype=float)
    grp = sp_sub['group'].astype(str).to_numpy()
    mut = sp_sub['mut'].astype(str).to_numpy()
    pos = np.array([m[1:-1] for m in mut], dtype=object)

    def _load_pred(path: Path, col: str = 'wt_lora_pred') -> np.ndarray:
        df_p = pd.read_csv(path, usecols=['id', col], low_memory=False)
        arr = _align_id(ids_ref, df_p['id'].astype(str).to_numpy(), df_p[col].to_numpy(dtype=float))
        assert np.isfinite(arr).all(), f'Non-finite predictions in {path}'
        return arr

    dom_root = FINAL_BENCH / 'domainome'
    p0_dom = next(
        (resolve_family_dir(dom_root / sub, _REF_CKPT_DIR) for sub in ('checkpoints', 'final_checkpoints') if (dom_root / sub).is_dir()),
        resolve_family_dir(dom_root / 'checkpoints', _REF_CKPT_DIR),
    )
    preds = {}
    preds['0.0'] = _load_pred(ESM_MSR_S0_BENCH / 'domainome.csv', 'wt_lora_pred')[None, :]
    for sg_tag, fname in [
        ('0.25', 'best.ckpt_sigma0.25_skip_reverse_unmasked_predictions.csv'),
        ('0.5',  'best.ckpt_sigma0.5_skip_reverse_unmasked_predictions.csv'),
        ('0.75', 'best.ckpt_sigma0.75_skip_reverse_unmasked_predictions.csv'),
        ('1.0',  'best.ckpt_sigma1.0_unmasked_predictions.csv'),
    ]:
        preds[sg_tag] = np.vstack([_load_pred(p0_dom / f's{s}' / fname, 'wt_lora_pred') for s in SEEDS])

    p_zs = esm3_catalog_file('domainome', strategy='independent', calibrated=False)
    df_zs_hdr = pd.read_csv(p_zs, nrows=0).columns
    zs_col = next(c for c in ('wt_lora_pred', 'pred', 'score') if c in df_zs_hdr)
    preds['esm3_zs'] = _load_pred(p_zs, zs_col)[None, :]

    dom_names = sorted(np.unique(grp))
    dom_to_id = {d: i for i, d in enumerate(dom_names)}
    dom_id = np.array([dom_to_id[g] for g in grp], dtype=np.int32)
    n_dom = len(dom_names)

    site_keys = np.array([f'{g}:{p}' for g, p in zip(grp, pos)], dtype=object)
    _, site_inv, site_cnt = np.unique(site_keys, return_inverse=True, return_counts=True)
    n_sites = len(site_cnt)
    site_dom = np.empty(n_sites, dtype=np.int32)
    site_dom[site_inv] = dom_id

    order_dom = np.argsort(dom_id, kind='mergesort')
    dom_bounds = np.searchsorted(dom_id[order_dom], np.arange(n_dom + 1))
    qual_site_ids = np.flatnonzero(site_cnt >= 5)
    order_site = np.argsort(site_inv, kind='mergesort')
    site_bounds = np.searchsorted(site_inv[order_site], np.arange(n_sites + 1))

    dom_qual_sites = [[] for _ in range(n_dom)]
    for sid in qual_site_ids:
        dom_qual_sites[site_dom[sid]].append(sid)
    dom_qual_sites = [np.array(v, dtype=np.int32) for v in dom_qual_sites]
    qual_doms_between = [d for d in range(n_dom) if len(dom_qual_sites[d]) >= 5]

    y_dom_ranks = []
    for d in range(n_dom):
        ix = order_dom[dom_bounds[d]:dom_bounds[d + 1]]
        ry = rankdata(y[ix]); ry -= ry.mean()
        y_dom_ranks.append((ix, ry / np.linalg.norm(ry)))

    y_site_means = np.bincount(site_inv, weights=y, minlength=n_sites) / site_cnt
    y_bet_ranks = []
    for d in qual_doms_between:
        sids = dom_qual_sites[d]
        ry = rankdata(y_site_means[sids]); ry -= ry.mean()
        y_bet_ranks.append((d, sids, ry / np.linalg.norm(ry)))

    y_wit_ranks = []
    for sid in qual_site_ids:
        ix = order_site[site_bounds[sid]:site_bounds[sid + 1]]
        ry = rankdata(y[ix]); ry -= ry.mean()
        nrm = np.linalg.norm(ry)
        if nrm > 1e-12:
            y_wit_ranks.append((site_dom[sid], ix, ry / nrm))

    def _eval_vec(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Z = np.empty_like(vec, dtype=float)
        for d in range(n_dom):
            ix = order_dom[dom_bounds[d]:dom_bounds[d + 1]]
            v = vec[ix]; sd = float(np.std(v))
            Z[ix] = (v - float(np.mean(v))) / (sd if sd > 1e-12 else 1.0)
        ov = np.full(n_dom, np.nan)
        for d, (ix, ry_u) in enumerate(y_dom_ranks):
            rx = rankdata(Z[ix]); rx -= rx.mean(); nrm = np.linalg.norm(rx)
            ov[d] = float(np.dot(rx / nrm, ry_u)) if nrm > 1e-12 else np.nan
        p_sm = np.bincount(site_inv, weights=Z, minlength=n_sites) / site_cnt
        bet = np.full(n_dom, np.nan)
        for d, sids, ry_u in y_bet_ranks:
            rx = rankdata(p_sm[sids]); rx -= rx.mean(); nrm = np.linalg.norm(rx)
            bet[d] = float(np.dot(rx / nrm, ry_u)) if nrm > 1e-12 else np.nan
        wit_s = np.zeros(n_dom); wit_c = np.zeros(n_dom)
        for d, ix, ry_u in y_wit_ranks:
            rx = rankdata(Z[ix]); rx -= rx.mean(); nrm = np.linalg.norm(rx)
            if nrm > 1e-12:
                wit_s[d] += float(np.dot(rx / nrm, ry_u)); wit_c[d] += 1
        wit = np.where(wit_c > 0, wit_s / np.maximum(wit_c, 1), np.nan)
        return ov, bet, wit

    mats = {}
    for k in (*SIGMA_TAGS, 'esm3_zs'):
        arr = preds[k]
        ovs, bets, wits = zip(*[_eval_vec(arr[s]) for s in range(arr.shape[0])])
        mats[k] = dict(ov=np.vstack(ovs), bet=np.vstack(bets), wit=np.vstack(wits))

    return dict(
        n_domains=int(n_dom),
        n_singles=int(len(sp_sub)),
        n_sites=int(len(qual_site_ids)),
        mats=mats,
    )


def bootstrap_domainome(dom_data: dict, B: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_dom = dom_data['n_domains']
    mats = dom_data['mats']

    rng = np.random.default_rng(seed + 1000)
    dom_draws = rng.multinomial(n_dom, np.full(n_dom, 1.0 / n_dom), size=B)
    sb3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B) / 3.0

    def _boot_dom(key: str, mname: str) -> tuple[float, np.ndarray]:
        arr = mats[key][mname]
        pt = float(np.nanmean(np.nanmean(arr, axis=0)))
        sw = sb3 if arr.shape[0] == 3 else np.ones((B, 1))
        savg = np.tensordot(sw, arr, axes=([1], [0]))
        fin = np.isfinite(savg)
        we = np.where(fin, dom_draws, 0.0)
        reps = np.sum(np.where(fin, we * savg, 0.0), axis=1) / np.maximum(we.sum(axis=1), 1.0)
        return pt, reps

    store = {}
    for k in (*SIGMA_TAGS, 'esm3_zs'):
        for mname in ('ov', 'bet', 'wit'):
            store[(k, mname)] = _boot_dom(k, mname)

    summ_rows, pval_rows = [], []
    metric_map = [('ov', 'overall'), ('bet', 'between'), ('wit', 'within')]

    for key in (*SIGMA_TAGS, 'esm3_zs'):
        sg_val = np.nan if key == 'esm3_zs' else float(key)
        arm_lbl = 'ESM3-small-open' if key == 'esm3_zs' else ('ESM-MSR σ = 0' if key == '0.0' else f'ESM-MSR (σ = {key})')
        rec = dict(dataset='Domainome (held-out)', subset='Domainome', n_units=n_dom, sigma=sg_val, arm=arm_lbl)
        for mname, mcol in metric_map:
            pt, reps = store[(key, mname)]
            rec[f'{mcol}_rho'] = pt
            rec[f'{mcol}_lo'] = float(np.percentile(reps, 2.5))
            rec[f'{mcol}_hi'] = float(np.percentile(reps, 97.5))
            if key not in ('0.0', 'esm3_zs'):
                pt0, reps0 = store[('0.0', mname)]
                d_reps = reps - reps0
                d_pt, d_lo, d_hi = pt - pt0, float(np.percentile(d_reps, 2.5)), float(np.percentile(d_reps, 97.5))
                pv = _pval_two_sided(d_reps)
                rec[f'{mcol}_delta_vs_s0'] = d_pt
                rec[f'{mcol}_delta_vs_s0_lo'] = d_lo
                rec[f'{mcol}_delta_vs_s0_hi'] = d_hi
                rec[f'{mcol}_p_vs_s0'] = pv
                pval_rows.append(dict(
                    dataset='Domainome (held-out)', subset='Domainome', metric=mcol,
                    arm=arm_lbl, reference='ESM-MSR σ = 0',
                    point_arm=pt, point_ref=pt0, delta=d_pt, lo=d_lo, hi=d_hi,
                    p_two_sided=pv, p_str=_fmt_p(pv, B), sig=bool(d_lo > 0 or d_hi < 0), B=B,
                ))
                ptz, repsz = store[('esm3_zs', mname)]
                dz_reps = reps - repsz
                dz_pt, dz_lo, dz_hi = pt - ptz, float(np.percentile(dz_reps, 2.5)), float(np.percentile(dz_reps, 97.5))
                pvz = _pval_two_sided(dz_reps)
                pval_rows.append(dict(
                    dataset='Domainome (held-out)', subset='Domainome', metric=mcol,
                    arm=arm_lbl, reference='ESM3-small-open',
                    point_arm=pt, point_ref=ptz, delta=dz_pt, lo=dz_lo, hi=dz_hi,
                    p_two_sided=pvz, p_str=_fmt_p(pvz, B), sig=bool(dz_lo > 0 or dz_hi < 0), B=B,
                ))
        summ_rows.append(rec)

    return pd.DataFrame(summ_rows), pd.DataFrame(pval_rows)


# ---------------------------------------------------------------------------
# Part 3: Clean 1 x 3 SI Figure (a: Overall, b: Between Sites, c: Within-Site)
# ---------------------------------------------------------------------------
def plot_figure(df_pg: pd.DataFrame, df_dom: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.5,
        'axes.labelsize': 9.0,
        'axes.titlesize': 10.2,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.2,
        'legend.fontsize': 7.9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.35))
    xs = np.array(SIGMA_GRID, dtype=float)
    xtick_labels = ['0\n(σ = 0)', '0.25', '0.5', '0.75', '1.0\n(ESM-MSR)']

    # Build combined series list: 5 ProteinGym categories (solid) + Domainome (dashed charcoal)
    series_specs = [
        (df_pg,  cat,       PG_CAT_SHORT[cat], M.CATEGORY_COLOR[cat], PG_CAT_MARKER[cat], '-',  1.95, 5.2, 0.09)
        for cat in PG_CATS
    ] + [
        (df_dom, 'Domainome', 'Domainome',     DOM_COLOR,             DOM_MARKER,         '--', 2.05, 5.6, 0.10),
    ]

    panel_specs = [
        (axes[0], 'overall', 'Overall',       "Δ Spearman's ρ (vs. σ = 0)", 'a', (-0.135, 0.255), 0.020),
        (axes[1], 'between', 'Between Sites', "Δ Spearman's ρ (vs. σ = 0)", 'b', (-0.138, 0.248), 0.018),
        (axes[2], 'within',  'Within-Site',   "Δ Spearman's ρ (vs. σ = 0)", 'c', (-0.125, 0.352), 0.023),
    ]

    for idx_p, (ax, mcol, title, ylabel, panel_letter, ylim_init, min_gap) in enumerate(panel_specs):
        ax.axhline(0.0, color='#64748b', ls='--', lw=1.05, alpha=0.85, zorder=1)
        end_items = []
        for df_src, subset_key, lbl, col, mk, ls, lw, ms_base, band_alpha in series_specs:
            ys, los, his, sigs = [0.0], [0.0], [0.0], [False]
            for sg_tag in SIGMA_TAGS[1:]:
                r = df_src[(df_src['subset'] == subset_key) & (df_src['sigma'] == float(sg_tag))].iloc[0]
                d = float(r[f'{mcol}_delta_vs_s0'])
                lo = float(r[f'{mcol}_delta_vs_s0_lo'])
                hi = float(r[f'{mcol}_delta_vs_s0_hi'])
                ys.append(d); los.append(lo); his.append(hi)
                sigs.append(bool(lo > 0.0 or hi < 0.0))
            ys = np.array(ys); los = np.array(los); his = np.array(his)

            z_line = 5 if subset_key == 'Domainome' else 4
            ax.fill_between(xs, los, his, color=col, alpha=band_alpha, zorder=2)
            ax.plot(xs, ys, ls=ls, color=col, lw=lw, zorder=z_line)
            for xi, yi, is_sig in zip(xs, ys, sigs):
                mfc = col if (is_sig or xi == 0.0) else 'white'
                ms = 4.2 if xi == 0.0 else ms_base
                ax.plot(xi, yi, marker=mk, color=col, mfc=mfc, mew=1.4, ms=ms, zorder=z_line + 1)
            end_items.append((ys[-1], subset_key, col, sigs[-1]))

        # Non-overlapping right-margin endpoint labels (greedy vertical spacing)
        end_items.sort(key=lambda t: t[0])
        placed_y = []
        for y_val, subset_key, col, is_sig in end_items:
            y_pos = y_val
            if placed_y and y_pos < placed_y[-1] + min_gap:
                y_pos = placed_y[-1] + min_gap
            placed_y.append(y_pos)
            star = '*' if is_sig else ''
            ax.text(1.035, y_pos, f'{y_val:+.3f}{star}', color=col, fontsize=7.4,
                    fontweight=('bold' if is_sig else 'normal'), ha='left', va='center')

        ax.set_title(title, fontsize=10.2, fontweight='bold', pad=8)
        if idx_p == 0:
            ax.set_ylabel(ylabel)
        ax.set_xlabel('LoRA scale σ')
        ax.set_xticks(xs); ax.set_xticklabels(xtick_labels)
        ax.set_xlim(-0.06, 1.24)
        ax.set_ylim(*ylim_init)
        ax.grid(axis='y', alpha=0.25, lw=0.7)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.text(-0.13 if idx_p > 0 else -0.17, 1.045, panel_letter, transform=ax.transAxes,
                fontsize=11.8, fontweight='bold', va='bottom', ha='left')

    # Clean two-row top legend: Row 1 = 5 ProteinGym categories + Domainome; Row 2 = significance marker key
    h_row1 = [
        Line2D([0], [0], color=M.CATEGORY_COLOR[c], marker=PG_CAT_MARKER[c], lw=1.95, ms=5.2, label=PG_CAT_SHORT[c])
        for c in PG_CATS
    ] + [
        Line2D([0], [0], color=DOM_COLOR, marker=DOM_MARKER, ls='--', lw=2.05, ms=5.6, label='Domainome (436 domains)'),
    ]
    h_row2 = [
        Line2D([0], [0], color='#475569', marker='o', ls='none', mfc='#475569', ms=5.0, label='Filled / *: 95% paired CI excludes 0'),
        Line2D([0], [0], color='#475569', marker='o', ls='none', mfc='white', mew=1.4, ms=5.0, label='Hollow: 95% paired CI spans 0'),
    ]
    leg1 = fig.legend(handles=h_row1, loc='upper center', bbox_to_anchor=(0.51, 1.005),
                      ncol=6, frameon=False, columnspacing=1.25, handletextpad=0.45, handlelength=2.1)
    fig.add_artist(leg1)
    fig.legend(handles=h_row2, loc='upper center', bbox_to_anchor=(0.51, 0.935),
               ncol=2, frameon=False, columnspacing=1.8, handletextpad=0.45)

    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.165, top=0.795, wspace=0.24)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def write_annotation(
    pg_data: dict,
    dom_data: dict,
    df_pg: pd.DataFrame,
    df_dom: pd.DataFrame,
    B: int,
    out_txt: Path,
) -> None:
    def _pg_val(cat: str, sg: float, col: str) -> float:
        return float(df_pg[(df_pg['subset'] == cat) & (df_pg['sigma'] == sg)].iloc[0][col])

    def _dom_val(sg: float, col: str) -> float:
        return float(df_dom[df_dom['sigma'] == sg].iloc[0][col])

    lines = [
        f"Title: Between-site vs. within-site decomposition of the ESM-MSR LoRA-scale (σ = 0 -> 1) trajectory across held-out ProteinGym and Domainome 1.0 (B = {B:,})",
        "",
        "Overview & Decomposition:",
        "- Across each held-out ProteinGym assay or Domainome domain p, single-mutant predictions are standardized per protein to z-scores Z(p,i,a) = B(p,i) + W(p,i,a), where B(p,i) is the site-mean predicted score across all observed substitutions at position i (between-site mutational tolerance) and W(p,i,a) = Z(p,i,a) - B(p,i) is the zero-mean site-centered residual (within-site amino-acid identity preference).",
        "- Between-site Spearman's ρ correlates site-mean predicted scores against site-mean experimental measurements across qualifying sites (>= 5 distinct substitutions/site) within each protein; within-site Spearman's ρ is the mean per-site Spearman's ρ across qualifying sites within each protein.",
        "- All curves trace Δ Spearman's ρ relative to literal ESM-MSR σ = 0 (unmasked, pLDDT = 0, learned calibration heads active) across σ in {0, 0.25, 0.50, 0.75, 1.00} using 3-seed ESM-MSR WT-view predictions for σ > 0.",
        "",
        "Cohorts & Uncertainty:",
        f"- Held-out ProteinGym (solid curves, 5 categories): {len(pg_data['dms_ids'])} qualifying assays passing the canonical 4-part homology filter against the 172 Homology-Restricted MegaScale training libraries (no PG_DROP; 5 of 176 held-out assays with < 5 qualifying >=5-mutation sites and CCDB_ECOLI_Adkar_2012, which reports constant position-level scores with zero within-site experimental variance, are excluded so Panels a-c share an identical {len(pg_data['dms_ids'])}-assay denominator: Stability n=37, Expression n=17, Activity n=37, Organismal fitness n=68, Binding n=11; {pg_data['n_sites']:,} qualifying sites, {pg_data['n_singles']:,} single mutants).",
        f"- Held-out Domainome 1.0 (dashed charcoal curve): {dom_data['n_domains']} domains passing the canonical 4-part homology filter ({dom_data['n_sites']:,} qualifying sites >= 5 mutations, {dom_data['n_singles']:,} deduplicated single mutants).",
        f"- Shaded bands show 95% paired bootstrap confidence intervals vs. ESM-MSR σ = 0 (B = {B:,}; category-stratified [UniProt_ID cluster x triplicate seed] on ProteinGym, [domain x triplicate seed] on Domainome); filled markers and asterisks (*) denote 95% paired CI excluding 0.",
        "",
        "Panels:",
        "- Panel a (Overall): Stability (+{:.3f}) and Expression (+{:.3f}) gain monotonically to σ = 1.0; Activity (+{:.3f} at σ = 0.5; {:+.3f} at σ = 1.0), Organismal fitness (+{:.3f} at σ = 0.5; {:+.3f} at σ = 1.0), and Domainome (+{:.3f} at σ = 0.5; {:+.3f} at σ = 1.0) peak near σ = 0.5, while Binding peaks slightly at σ = 0.5 (+{:.3f}) before dipping below σ = 0 at σ = 1.0 ({:+.3f}).".format(
            _pg_val('Stability', 1.0, 'overall_delta_vs_s0'),
            _pg_val('Expression', 1.0, 'overall_delta_vs_s0'),
            _pg_val('Activity', 0.5, 'overall_delta_vs_s0'),
            _pg_val('Activity', 1.0, 'overall_delta_vs_s0'),
            _pg_val('OrganismalFitness', 0.5, 'overall_delta_vs_s0'),
            _pg_val('OrganismalFitness', 1.0, 'overall_delta_vs_s0'),
            _dom_val(0.5, 'overall_delta_vs_s0'),
            _dom_val(1.0, 'overall_delta_vs_s0'),
            _pg_val('Binding', 0.5, 'overall_delta_vs_s0'),
            _pg_val('Binding', 1.0, 'overall_delta_vs_s0'),
        ),
        "- Panel b (Between Sites): Position-wise sensitivity improves consistently across Stability (+{:.3f}), Expression (+{:.3f}), Activity (+{:.3f}), Organismal fitness (+{:.3f}), and Domainome (+{:.3f}) at σ = 1.0 (Domainome peaks at +{:+.3f} at σ = 0.75). Binding is the lone surface-hotspot exception (+{:.3f} at σ = 0.5; {:+.3f} at σ = 1.0).".format(
            _pg_val('Stability', 1.0, 'between_delta_vs_s0'),
            _pg_val('Expression', 1.0, 'between_delta_vs_s0'),
            _pg_val('Activity', 1.0, 'between_delta_vs_s0'),
            _pg_val('OrganismalFitness', 1.0, 'between_delta_vs_s0'),
            _dom_val(1.0, 'between_delta_vs_s0'),
            _dom_val(0.75, 'between_delta_vs_s0'),
            _pg_val('Binding', 0.5, 'between_delta_vs_s0'),
            _pg_val('Binding', 1.0, 'between_delta_vs_s0'),
        ).replace('++', '+'),
        "- Panel c (Within-Site): Within-site amino-acid identity ordering is strongly assay-specific—surging on Stability (+{:.3f} at σ = 1.0), staying near zero on ProteinGym Expression ({:+.3f}), Activity ({:+.3f}), and Organismal fitness ({:+.3f}) after a small σ = 0.5 bump, declining slightly on Binding ({:+.3f}), and dropping sharply on Domainome ({:+.3f} at σ = 1.0).".format(
            _pg_val('Stability', 1.0, 'within_delta_vs_s0'),
            _pg_val('Expression', 1.0, 'within_delta_vs_s0'),
            _pg_val('Activity', 1.0, 'within_delta_vs_s0'),
            _pg_val('OrganismalFitness', 1.0, 'within_delta_vs_s0'),
            _pg_val('Binding', 1.0, 'within_delta_vs_s0'),
            _dom_val(1.0, 'within_delta_vs_s0'),
        ),
    ]
    atomic_write_text(out_txt, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=10000, help='Bootstrap replicates (default: 10000)')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100')
    ap.add_argument('--seed', type=int, default=415, help='Random seed (default: 415)')
    ap.add_argument('--procs', type=int, default=8, help='Thread workers for ProteinGym CSV loading')
    ap.add_argument('--cache_pkl', type=str, default='', help='Optional path to cache pre-bootstrap per-unit matrices')
    ap.add_argument('--replot', action='store_true', help='Replot from existing summary CSV without recomputing')
    args = ap.parse_args()

    B = 100 if args.fast else int(args.B)
    t0 = time.time()

    out_png = SUPPLEMENTARY_FIGS_DIR / '_sigma_bw_decomposition.png'
    out_pdf = SUPPLEMENTARY_FIGS_DIR / '_sigma_bw_decomposition.pdf'
    out_txt = SUPPLEMENTARY_FIGS_DIR / 'annotations' / '_sigma_bw_decomposition.txt'
    out_sum = SUPPLEMENTARY_FIGS_DIR / 'source_data' / '_sigma_bw_decomposition_summary.csv'
    out_pv  = SUPPLEMENTARY_FIGS_DIR / 'pvalues' / '_sigma_bw_decomposition_pvalues.csv'

    if args.replot and out_sum.exists():
        df_all = pd.read_csv(out_sum)
        df_pg = df_all[df_all['dataset'] == 'ProteinGym (held-out)'].copy()
        df_dom = df_all[df_all['dataset'] == 'Domainome (held-out)'].copy()
        plot_figure(df_pg, df_dom, out_png, out_pdf)
        print(f'[replot] Saved {out_png} in {time.time() - t0:.1f}s')
        return

    cache_p = Path(args.cache_pkl) if args.cache_pkl else None
    if cache_p and cache_p.exists():
        import pickle
        with open(cache_p, 'rb') as fh:
            cached = pickle.load(fh)
        pg_data, dom_data = cached['pg_data'], cached['dom_data']
        print(f'[cache] Loaded pre-bootstrap matrices from {cache_p} ({time.time() - t0:.1f}s)')
    else:
        print('Computing held-out ProteinGym per-assay B/W matrices (sigma = 0 -> 1)...')
        pg_data = compute_proteingym_matrices(procs=args.procs)
        print(f'  ProteinGym done: {len(pg_data["dms_ids"])} assays, {pg_data["n_sites"]:,} sites, {pg_data["n_singles"]:,} singles ({time.time() - t0:.1f}s)')
        print('Computing held-out Domainome per-domain B/W matrices (sigma = 0 -> 1)...')
        dom_data = compute_domainome_matrices()
        print(f'  Domainome done: {dom_data["n_domains"]} domains, {dom_data["n_sites"]:,} sites, {dom_data["n_singles"]:,} singles ({time.time() - t0:.1f}s)')
        if cache_p:
            import pickle
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_p, 'wb') as fh:
                pickle.dump({'pg_data': pg_data, 'dom_data': dom_data}, fh)

    print(f'Running joint paired bootstraps (B = {B:,}, seed = {args.seed})...')
    df_pg, pv_pg = bootstrap_proteingym(pg_data, B=B, seed=args.seed)
    df_dom, pv_dom = bootstrap_domainome(dom_data, B=B, seed=args.seed)

    df_summary = pd.concat([df_pg, df_dom], ignore_index=True)
    df_pvals = pd.concat([pv_pg, pv_dom], ignore_index=True)

    atomic_to_csv(df_summary, out_sum, index=False)
    atomic_to_csv(df_pvals, out_pv, index=False)
    plot_figure(df_pg, df_dom, out_png, out_pdf)
    write_annotation(pg_data, dom_data, df_pg, df_dom, B=B, out_txt=out_txt)

    print(f'Done in {time.time() - t0:.1f}s -> {out_png}')
    print('\n=== Δ Spearman\'s ρ vs. σ = 0 at σ = 0.5 and σ = 1.0 (B = {:,}) ==='.format(B))
    sub = df_summary[df_summary['sigma'].isin([0.5, 1.0])][
        ['subset', 'sigma', 'overall_delta_vs_s0', 'overall_p_vs_s0',
         'between_delta_vs_s0', 'between_p_vs_s0', 'within_delta_vs_s0', 'within_p_vs_s0']
    ]
    print(sub.to_string(index=False, float_format=lambda x: f'{x:+.4f}'))


if __name__ == '__main__':
    main()

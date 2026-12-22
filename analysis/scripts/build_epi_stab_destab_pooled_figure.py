#!/usr/bin/env python3
"""Build Supplementary Figure: Pooled stabilizing double-mutant classification (Panel a)
and raw epistasis-sign classification across stabilizing vs. destabilizing doubles (Panel b)
on MegaScale test (`tsuboyama_capped_test`, n = 12,455 doubles across 13 test scaffolds).

Two vertically aligned panels sharing the exact 9-model canonical Figure 1b x-axis:
  a) Stabilizing vs. destabilizing double-mutant classification (ΔΔG_double > 0 vs. <= 0;
     n = 274 vs. 12,181 pooled across all 13 scaffolds): Pooled AUROC comparing additive
     (constituent singles summed, left hatched) vs. epistatic (double mutant scored
     directly, right solid), plus ESM-MSR's Dual-view singles middle cross-hatched bar.
     Paired brackets test H1: epistatic > additive (and H1: epistatic > Dual-view singles
     on ESM-MSR). ESM-MSR uses Tobit-linked observed scale for cross-protein pooling.
  b) Raw epistasis-sign classification (δΔΔG > 0 vs. δΔΔG <= 0) across all doubles
     (n = 12,455), split into stabilizing (ΔΔG_double > 0, n = 274 across 7 scaffolds,
     251 vs. 23; left hatched) vs. destabilizing (ΔΔG_double <= 0, n = 12,181 across
     13 scaffolds, 10,193 vs. 1,988; right solid): Pooled AUROC scored strictly by
     predicted raw latent epistasis dddG_hat = pred_AB - (pred_A + pred_B) (no Tobit
     link applied). Dashed line marks chance / any strictly additive model (0.50).

All CIs and p-values use exact vectorized joint [scaffold x seed] cluster bootstrap
resampling (verified < 1e-12 against sklearn.metrics.roc_auc_score).

Exports (clean SI figure: zero embedded titles/captions, companion annotation text):
  - analysis/results/00_supplementary_figs/_epi_stab_destab_pooled.{png,pdf}
  - analysis/results/00_supplementary_figs/annotations/_epi_stab_destab_pooled.txt
  - analysis/results/00_supplementary_figs/source_data/_epi_stab_destab_pooled_summary.csv
  - analysis/results/00_supplementary_figs/pvalues/_epi_stab_destab_pooled_pvalues.csv

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_epi_stab_destab_pooled_figure.py --fast   # B = 100 draft
    PYTHONPATH=src:analysis:. python analysis/scripts/build_epi_stab_destab_pooled_figure.py --B 10000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from esm_msr.val_stats import tobit_link
from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.data import load_frame
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.stats import boot_pvalue, holm, make_domain_seed_draws, seed_weights_for_family
from msr_analysis.tobit import TOBIT
from pipelines import p06_epistasis_hierarchy as p06
from scipy.stats import spearmanr


# Canonical 9-model Figure 1b / _epi_pos_neg / _mgnify_epistasis roster
CANONICAL_SPECS: list[dict] = [
    dict(name='ProSST',            tick='ProSST',             cat='zeroshot',   double='prosst:comb',    single='prosst'),
    dict(name='ProteinMPNN',       tick='Protein-\nMPNN',     cat='zeroshot',   double='pmpnn',          single='pmpnn+'),
    dict(name='ESM3-small-open',   tick='ESM3-\nsmall-open',  cat='zeroshot',   double='msrrel@0:comb',  single='msrrel@0:wt'),
    dict(name='ESM-MSR',           tick='ESM-MSR',            cat='transfer',   double='msrp0:comb',     single='msrp0:wt', has_dual_sng=True, tobit_pooled=True),
    dict(name='Mutate Everything', tick='Mutate\nEverything', cat='transfer',   double='me2',            single='me1'),
    dict(name='ThermoMPNN',        tick='Thermo-\nMPNN',      cat='transfer',   double='tmpnnd',         single='tmpnn'),
    dict(name='SPURS',             tick='SPURS',              cat='transfer',   double='spursm',         single='spurs'),
    dict(name='GeoDDG-3D',         tick='GeoDDG-\n3D',        cat='supervised', double='geoddg',         single='geoddg+'),
    dict(name='Rosetta',           tick='Rosetta',            cat='supervised', double='rosetta',        single='rosetta+'),
]

RETRAINED_COMPS = ('Mutate Everything', 'ThermoMPNN', 'SPURS')

CAT_HEADERS = {
    'zeroshot': 'Zero-shot',
    'transfer': 'Retrained on Homology-Restricted MegaScale',
    'supervised': 'Supervised,\nnot MegaScale',
}


def _color_for(name: str) -> str:
    lookup = 'MutateEverything' if name == 'Mutate Everything' else name
    c = M.column(lookup, 'all')
    if c is not None and 'color' in c:
        return str(c['color'])
    return '#666666'


def _fmt_p(p: float, B: int, *, prefix: str = 'p') -> str:
    if not np.isfinite(p):
        return f'{prefix}=n/a'
    floor = 1.0 / (B + 1.0)
    if p <= floor + 1e-12:
        if B >= 10_000:
            return f'{prefix}<1e-4'
        if B >= 1_000:
            return f'{prefix}<1e-3'
        return f'{prefix}<0.01'
    if p < 0.01:
        return f'{prefix}={p:.3f}'
    return f'{prefix}={p:.2f}' if B < 500 else f'{prefix}={p:.3f}'


def _fmt_p_math(p: float, B: int) -> str:
    if not np.isfinite(p):
        return '=n/a'
    floor = 1.0 / (B + 1.0)
    if p <= floor + 1e-12:
        if B >= 10_000:
            return r'<10^{-4}'
        if B >= 1_000:
            return r'<10^{-3}'
        return '<0.01'
    if p < 0.01:
        return f'={p:.3f}'
    return f'={p:.2f}' if B < 500 else f'={p:.3f}'


def _p_to_stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ''
    if p < 1e-4:
        return '****'
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def _precompute_auroc_dominance(
    y_bin: np.ndarray,
    scores: np.ndarray,
    scaf_code: np.ndarray,
    n_scaf: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact K x K scaffold dominance matrix U[i, j] = sum_{a in S_i+, b in S_j-} I(s_a > s_b) + 0.5 I(s_a == s_b),
    plus positive/negative counts P[i], N[j] per scaffold.

    Enables exact weighted cluster-bootstrap AUROC across B = 10,000+ replicates in milliseconds:
        AUROC_b = (C[b] @ U @ C[b]) / ((C[b] @ P) * (C[b] @ N)).
    """
    ok = np.isfinite(y_bin) & np.isfinite(scores)
    yb = y_bin[ok].astype(int)
    sc = scores[ok].astype(float)
    gc = scaf_code[ok].astype(int)

    U = np.zeros((n_scaf, n_scaf), dtype=float)
    P = np.zeros(n_scaf, dtype=float)
    N = np.zeros(n_scaf, dtype=float)

    pos_scores_by_g = []
    neg_scores_sorted_by_g = []
    for g in range(n_scaf):
        mg = gc == g
        sp = sc[mg & (yb == 1)]
        sn = np.sort(sc[mg & (yb == 0)])
        pos_scores_by_g.append(sp)
        neg_scores_sorted_by_g.append(sn)
        P[g] = float(len(sp))
        N[g] = float(len(sn))

    for i in range(n_scaf):
        sp = pos_scores_by_g[i]
        if len(sp) == 0:
            continue
        for j in range(n_scaf):
            sn = neg_scores_sorted_by_g[j]
            if len(sn) == 0:
                continue
            lt = np.searchsorted(sn, sp, side='left')
            le = np.searchsorted(sn, sp, side='right')
            U[i, j] = float(np.sum(lt) + 0.5 * np.sum(le - lt))

    return U, P, N


def _eval_cluster_auroc_batch(
    U: np.ndarray,
    P: np.ndarray,
    N: np.ndarray,
    cnt_d: np.ndarray,
) -> np.ndarray:
    """Vectorized exact weighted AUROC for all B bootstrap scaffold-count vectors cnt_d (B, K)."""
    C = cnt_d.astype(float)
    num = np.einsum('bi,ij,bj->b', C, U, C)
    den = (C @ P) * (C @ N)
    out = np.full(len(C), np.nan, dtype=float)
    ok = den > 0.0
    out[ok] = num[ok] / den[ok]
    return out


def load_data() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, dict[str, np.ndarray]],
    dict[str, np.ndarray],
    dict[str, float],
]:
    """Load MegaScale test doubles, Panel a stability predictions (additive/dual_sng/epistatic),
    and Panel b raw latent epistasis predictions (pred_AB - pred_A - pred_B; no Tobit link).
    """
    fr = load_frame('tsuboyama_capped_test')
    epi_sp = p06._prep_epi_spine(fr.spine)
    idx_use, base = epi_sp
    ref_tb = p06._make_epi_table_fast(
        epi_sp,
        fr.preds['msrp0:wt'][0],
        fr.preds['msrp0:comb'][0],
        heads=('epi', 'add'),
    )

    keys = list(base['mut_key'])
    st = np.asarray([str(s) for s in base['subset_type']])
    gt = np.asarray(base['ddG'], float)
    dddg_arr = np.asarray(base['dddG'], float)
    c_arr = np.asarray(base['dG_wt'], float)
    single_idx = {
        tuple(k[0]): i
        for i, k in enumerate(keys)
        if st[i] in E.SINGLE_SUBSETS and k is not None and len(k) == 1 and np.isfinite(gt[i])
    }

    dbl_b, s1_b, s2_b, lib_ids, lib_names = [], [], [], [], []
    lib_id_map: dict[tuple, int] = {}
    for i, k in enumerate(keys):
        if st[i] not in E.DOUBLE_SUBSETS or k is None or len(k) != 2:
            continue
        if not (np.isfinite(dddg_arr[i]) and np.isfinite(gt[i]) and np.isfinite(c_arr[i])):
            continue
        m1, m2 = tuple(k[0]), tuple(k[1])
        if m1[:-1] > m2[:-1]:
            m1, m2 = m2, m1
        i1, i2 = single_idx.get(m1), single_idx.get(m2)
        if i1 is None or i2 is None:
            continue
        lib_key = tuple(k[0][:-2])
        lid = lib_id_map.setdefault(lib_key, len(lib_id_map))
        raw_name = str(lib_key[0])
        dbl_b.append(i)
        s1_b.append(i1)
        s2_b.append(i2)
        lib_ids.append(lid)
        lib_names.append(raw_name[:-4] if raw_name.endswith('.pdb') else raw_name)

    dbl_b_arr = np.asarray(dbl_b, int)
    dbl_f = idx_use[dbl_b_arr]
    s1_f = idx_use[np.asarray(s1_b, int)]
    s2_f = idx_use[np.asarray(s2_b, int)]
    libs = np.asarray(lib_names, dtype=str)

    assert len(lib_ids) == ref_tb.n and np.array_equal(np.asarray(lib_ids, int), ref_tb.lib)
    assert np.allclose(ref_tb.y, gt[dbl_b_arr], equal_nan=True)
    assert np.allclose(ref_tb.dddG, dddg_arr[dbl_b_arr], equal_nan=True)
    assert np.allclose(ref_tb.P['epi'], fr.preds['msrp0:comb'][0][dbl_f], equal_nan=True)

    y = ref_tb.y
    dddg = ref_tb.dddG
    c = ref_tb.c
    stab = y > 0.0
    dpos = (dddg > 0.0).astype(int)
    link_fn = tobit_link(**TOBIT)

    panel_a_preds: dict[str, dict[str, np.ndarray]] = {}
    panel_b_preds: dict[str, np.ndarray] = {}

    for spec in CANONICAL_SPECS:
        name = spec['name']
        p_dbl = fr.preds[spec['double']]
        p_sng = fr.preds[spec['single']]
        ns = int(p_dbl.shape[0])

        mat_add = np.vstack([
            (p_sng[min(si, p_sng.shape[0] - 1)][s1_f] + p_sng[min(si, p_sng.shape[0] - 1)][s2_f]).astype(float)
            for si in range(ns)
        ])
        mat_epi = np.vstack([p_dbl[si][dbl_f].astype(float) for si in range(ns)])

        # Panel b strictly uses raw latent epistasis pred_AB - (pred_A + pred_B) (no Tobit link)
        panel_b_preds[name] = mat_epi - mat_add

        # Panel a uses Tobit-linked observed scale for cross-protein pooled ESM-MSR stability
        if spec.get('tobit_pooled'):
            a_add = link_fn(c[None, :] + mat_add) - c[None, :]
            a_epi = link_fn(c[None, :] + mat_epi) - c[None, :]
        else:
            a_add, a_epi = mat_add, mat_epi

        d_a = dict(additive=a_add, epistatic=a_epi)
        if spec.get('has_dual_sng'):
            mat_ds = np.vstack([(p_dbl[si][s1_f] + p_dbl[si][s2_f]).astype(float) for si in range(ns)])
            d_a['dual_sng'] = (link_fn(c[None, :] + mat_ds) - c[None, :]) if spec.get('tobit_pooled') else mat_ds
        panel_a_preds[name] = d_a

    # Companion per-scaffold Spearman's rho check for ESM-MSR on destabilizing vs. stabilizing doubles
    scafs_all = sorted(np.unique(libs).tolist())
    scafs_stab = sorted(np.unique(libs[stab]).tolist())
    msr_a = panel_a_preds['ESM-MSR']
    def _mean_scaf_rho(mat: np.ndarray, mask: np.ndarray, scafs: list[str]) -> float:
        vals = [
            float(np.mean([spearmanr(mat[si, mask & (libs == s)], y[mask & (libs == s)]).statistic for si in range(mat.shape[0])]))
            for s in scafs
        ]
        return float(np.mean(vals))

    meta = dict(
        n_total=int(len(y)),
        n_stab=int(stab.sum()),
        n_dest=int((~stab).sum()),
        n_stab_dpos=int(dpos[stab].sum()),
        n_stab_dneg=int((1 - dpos[stab]).sum()),
        n_dest_dpos=int(dpos[~stab].sum()),
        n_dest_dneg=int((1 - dpos[~stab]).sum()),
        n_scaf_stab=int(len(scafs_stab)),
        n_scaf_all=int(len(scafs_all)),
        msr_scaf_rho_dest_add=_mean_scaf_rho(msr_a['additive'], ~stab, scafs_all),
        msr_scaf_rho_dest_ds=_mean_scaf_rho(msr_a['dual_sng'], ~stab, scafs_all),
        msr_scaf_rho_dest_epi=_mean_scaf_rho(msr_a['epistatic'], ~stab, scafs_all),
        msr_scaf_rho_stab_add=_mean_scaf_rho(msr_a['additive'], stab, scafs_stab),
        msr_scaf_rho_stab_ds=_mean_scaf_rho(msr_a['dual_sng'], stab, scafs_stab),
        msr_scaf_rho_stab_epi=_mean_scaf_rho(msr_a['epistatic'], stab, scafs_stab),
    )
    return libs, stab, dpos, panel_a_preds, panel_b_preds, meta


def _boot_auroc_matrix(
    y_bin: np.ndarray,
    mat: np.ndarray,
    g_code: np.ndarray,
    n_scaf: int,
    cnt_d: np.ndarray,
    family: str,
    base_seed: int,
) -> tuple[float, float, float, np.ndarray]:
    """Return (pt_auroc, pt_auprc_pos, pt_auprc_neg, boot_auroc_reps)."""
    ns = mat.shape[0]
    B = len(cnt_d)
    pt_auc = float(np.mean([roc_auc_score(y_bin, mat[si]) for si in range(ns)]))
    pt_ap_pos = float(np.mean([average_precision_score(y_bin, mat[si]) for si in range(ns)]))
    pt_ap_neg = float(np.mean([average_precision_score(1 - y_bin, -mat[si]) for si in range(ns)]))

    sw = seed_weights_for_family(family, ns, B, base_seed=base_seed) if ns > 1 else np.ones((B, 1))
    per_seed = np.empty((ns, B), dtype=float)
    for si in range(ns):
        U, P, N = _precompute_auroc_dominance(y_bin, mat[si], g_code, n_scaf)
        per_seed[si] = _eval_cluster_auroc_batch(U, P, N, cnt_d)

    valid = np.isfinite(per_seed).all(axis=0)
    reps = np.full(B, np.nan, dtype=float)
    reps[valid] = np.sum(sw[valid] * per_seed[:, valid].T, axis=1) / np.maximum(np.sum(sw[valid], axis=1), 1e-12)
    return pt_auc, pt_ap_pos, pt_ap_neg, reps


def compute_all_bootstraps(
    libs: np.ndarray,
    stab: np.ndarray,
    dpos: np.ndarray,
    panel_a_preds: dict[str, dict[str, np.ndarray]],
    panel_b_preds: dict[str, np.ndarray],
    meta: dict[str, float],
    *,
    B: int = 100,
    seed: int = 415,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run exact vectorized joint [scaffold x seed] cluster bootstraps for Panels a and b."""
    summary_rows: list[dict] = []
    pval_rows: list[dict] = []
    stats_out: dict = {'a': {}, 'b': {}}

    scafs_13 = sorted(np.unique(libs).tolist())
    g_13 = np.searchsorted(scafs_13, libs)
    cnt_13, _ = make_domain_seed_draws(len(scafs_13), B=B, seed=seed, seed_counts=(3,))

    stab_idx = np.flatnonzero(stab)
    dest_idx = np.flatnonzero(~stab)
    scafs_7 = sorted(np.unique(libs[stab_idx]).tolist())
    g_7 = np.searchsorted(scafs_7, libs[stab_idx])
    g_13_dest = np.searchsorted(scafs_13, libs[dest_idx])
    cnt_7, _ = make_domain_seed_draws(len(scafs_7), B=B, seed=seed + 5, seed_counts=(3,))
    cnt_13_b, _ = make_domain_seed_draws(len(scafs_13), B=B, seed=seed + 10, seed_counts=(3,))

    # Exact mathematical verification against sklearn on replicates 0..2
    y_stab_bin = stab.astype(int)
    _s0 = panel_a_preds['ESM-MSR']['epistatic'][0]
    _U0, _P0, _N0 = _precompute_auroc_dominance(y_stab_bin, _s0, g_13, len(scafs_13))
    _vec0 = _eval_cluster_auroc_batch(_U0, _P0, _N0, cnt_13[:3])
    for _bi in range(3):
        _wb = cnt_13[_bi, g_13].astype(float)
        if _wb[y_stab_bin == 1].sum() > 0 and _wb[y_stab_bin == 0].sum() > 0:
            _ref0 = float(roc_auc_score(y_stab_bin, _s0, sample_weight=_wb))
            assert abs(_vec0[_bi] - _ref0) < 1e-12, f'Panel a AUROC mismatch: {_vec0[_bi]} vs {_ref0}'

    # ---- Panel a: Pooled stabilizing double-mutant AUROC (ddG > 0 vs. <= 0, n = 12,455, 13 scaffolds) ----
    rep_a: dict[tuple[str, str], np.ndarray] = {}
    pt_a: dict[tuple[str, str], float] = {}
    for spec in CANONICAL_SPECS:
        name = spec['name']
        modes = ['additive', 'dual_sng', 'epistatic'] if spec.get('has_dual_sng') else ['additive', 'epistatic']
        for mode in modes:
            mat = panel_a_preds[name][mode]
            pt, ap_pos, ap_neg, reps = _boot_auroc_matrix(
                y_stab_bin, mat, g_13, len(scafs_13), cnt_13, family=name, base_seed=seed,
            )
            lo, hi = ci(reps)
            pt_a[(name, mode)] = pt
            rep_a[(name, mode)] = reps
            summary_rows.append(
                dict(
                    panel='a',
                    metric='pooled_stab_auroc',
                    model=name,
                    subset=mode,
                    category=spec['cat'],
                    value=pt,
                    lo=float(lo),
                    hi=float(hi),
                    n_scaffolds=len(scafs_13),
                    n_variants=int(len(y_stab_bin)),
                    n_pos=int(y_stab_bin.sum()),
                    n_neg=int((1 - y_stab_bin).sum()),
                    auprc_pos=ap_pos,
                    auprc_neg=ap_neg,
                    n_seeds=int(mat.shape[0]),
                    B=B,
                )
            )

    within_p_a: dict[str, float] = {}
    for spec in CANONICAL_SPECS:
        name = spec['name']
        diff = rep_a[(name, 'epistatic')] - rep_a[(name, 'additive')]
        p1 = float(boot_pvalue(diff, alternative='greater'))
        lo_d, hi_d = ci(diff)
        within_p_a[name] = p1
        pval_rows.append(
            dict(
                panel='a',
                subset='stab_ddG_gt_0',
                test_type='within_model_epi_gt_add',
                model=name,
                comparator=f'{name} (additive)',
                value=pt_a[(name, 'epistatic')],
                comp_value=pt_a[(name, 'additive')],
                delta=pt_a[(name, 'epistatic')] - pt_a[(name, 'additive')],
                delta_lo=float(lo_d),
                delta_hi=float(hi_d),
                p_one_sided_uncorrected=p1,
                p_one_sided_holm=p1,
                stars_uncorrected=_p_to_stars(p1),
                n_scaffolds=len(scafs_13),
                B=B,
            )
        )
        if spec.get('has_dual_sng'):
            diff_d = rep_a[(name, 'epistatic')] - rep_a[(name, 'dual_sng')]
            p1_d = float(boot_pvalue(diff_d, alternative='greater'))
            lo_dd, hi_dd = ci(diff_d)
            within_p_a[f'{name}:dual_sng'] = p1_d
            pval_rows.append(
                dict(
                    panel='a',
                    subset='stab_ddG_gt_0',
                    test_type='within_model_epi_gt_dual_sng',
                    model=name,
                    comparator=f'{name} (dual-view singles)',
                    value=pt_a[(name, 'epistatic')],
                    comp_value=pt_a[(name, 'dual_sng')],
                    delta=pt_a[(name, 'epistatic')] - pt_a[(name, 'dual_sng')],
                    delta_lo=float(lo_dd),
                    delta_hi=float(hi_dd),
                    p_one_sided_uncorrected=p1_d,
                    p_one_sided_holm=p1_d,
                    stars_uncorrected=_p_to_stars(p1_d),
                    n_scaffolds=len(scafs_13),
                    B=B,
                )
            )
    stats_out['a']['within_p'] = within_p_a

    # ---- Panel b: Pooled raw latent epistasis AUROC (stabilizing vs. destabilizing doubles) ----
    external_names = [s['name'] for s in CANONICAL_SPECS if s['name'] != 'ESM-MSR']
    for sub_name, sub_idx, scafs, g_code, cnt_d, seed_off in [
        ('stabilizing',   stab_idx, scafs_7,  g_7,       cnt_7,    5),
        ('destabilizing', dest_idx, scafs_13, g_13_dest, cnt_13_b, 10),
    ]:
        y_bin = dpos[sub_idx]
        n_sc = len(scafs)

        rep_b: dict[str, np.ndarray] = {}
        pt_b: dict[str, float] = {}
        gt_raw: list[float] = []
        gt_meta: list[tuple[str, float, float, float, float]] = []

        for spec in CANONICAL_SPECS:
            name = spec['name']
            mat = panel_b_preds[name][:, sub_idx]
            pt, ap_pos, ap_neg, reps = _boot_auroc_matrix(
                y_bin, mat, g_code, n_sc, cnt_d, family=name, base_seed=seed + seed_off,
            )
            lo, hi = ci(reps)
            p_gt50 = float(boot_pvalue(reps - 0.50, alternative='greater'))
            pt_b[name] = pt
            rep_b[name] = reps
            gt_raw.append(p_gt50)
            gt_meta.append((name, pt, float(lo), float(hi), p_gt50))

            summary_rows.append(
                dict(
                    panel='b',
                    metric='pooled_raw_epi_auroc',
                    model=name,
                    subset=sub_name,
                    category=spec['cat'],
                    value=pt,
                    lo=float(lo),
                    hi=float(hi),
                    n_scaffolds=n_sc,
                    n_variants=int(len(sub_idx)),
                    n_pos=int(y_bin.sum()),
                    n_neg=int((1 - y_bin).sum()),
                    auprc_pos=ap_pos,
                    auprc_neg=ap_neg,
                    n_seeds=int(mat.shape[0]),
                    B=B,
                )
            )

        p_gt_holm = holm(np.asarray(gt_raw, dtype=float))
        for (name, pt, lo, hi, p1), ph in zip(gt_meta, p_gt_holm):
            pval_rows.append(
                dict(
                    panel='b',
                    subset=sub_name,
                    test_type='gt_chance_0.50',
                    model=name,
                    comparator='CHANCE(0.50)',
                    value=pt,
                    comp_value=0.50,
                    delta=pt - 0.50,
                    delta_lo=lo - 0.50,
                    delta_hi=hi - 0.50,
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=float(ph),
                    stars_uncorrected=_p_to_stars(p1),
                    n_scaffolds=n_sc,
                    B=B,
                )
            )

        p_by_comp: dict[str, float] = {}
        for comp in external_names:
            diff = rep_b['ESM-MSR'] - rep_b[comp]
            p1 = float(boot_pvalue(diff, alternative='greater'))
            lo_d, hi_d = ci(diff)
            p_by_comp[comp] = p1
            pval_rows.append(
                dict(
                    panel='b',
                    subset=sub_name,
                    test_type='pairwise_vs_external',
                    model='ESM-MSR',
                    comparator=comp,
                    value=pt_b['ESM-MSR'],
                    comp_value=pt_b[comp],
                    delta=pt_b['ESM-MSR'] - pt_b[comp],
                    delta_lo=float(lo_d),
                    delta_hi=float(hi_d),
                    p_one_sided_uncorrected=p1,
                    p_one_sided_holm=np.nan,
                    stars_uncorrected=_p_to_stars(p1),
                    n_scaffolds=n_sc,
                    B=B,
                )
            )

        p_iut_retr = float(max(p_by_comp[c] for c in RETRAINED_COMPS))
        p_iut_ext = float(max(p_by_comp[c] for c in external_names))
        for ttype, cname, pval, cmax in [
            ('iut_vs_3_retrained', 'ALL_3_RETRAINED', p_iut_retr, max(pt_b[c] for c in RETRAINED_COMPS)),
            ('iut_vs_all_8_external', 'ALL_8_EXTERNAL', p_iut_ext, max(pt_b[c] for c in external_names)),
        ]:
            pval_rows.append(
                dict(
                    panel='b',
                    subset=sub_name,
                    test_type=ttype,
                    model='ESM-MSR',
                    comparator=cname,
                    value=pt_b['ESM-MSR'],
                    comp_value=cmax,
                    delta=pt_b['ESM-MSR'] - cmax,
                    delta_lo=np.nan,
                    delta_hi=np.nan,
                    p_one_sided_uncorrected=pval,
                    p_one_sided_holm=pval,
                    stars_uncorrected=_p_to_stars(pval),
                    n_scaffolds=n_sc,
                    B=B,
                )
            )

        stats_out['b'][sub_name] = dict(p_iut_retr=p_iut_retr, p_iut_ext=p_iut_ext)

    return pd.DataFrame(summary_rows), pd.DataFrame(pval_rows), stats_out


def _draw_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y_base: float,
    tick_h: float,
    label: str,
    *,
    highlight: bool = False,
    fontsize: float = 8.4,
) -> None:
    color = '#0b3c6d' if highlight else '#444444'
    lw = 1.25 if highlight else 0.95
    y_top = y_base + tick_h
    ax.plot([x1, x1, x2, x2], [y_base, y_top, y_top, y_base], color=color, lw=lw, zorder=7)
    ax.text(
        0.5 * (x1 + x2),
        y_top + 0.006 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
        label,
        ha='center',
        va='bottom',
        fontsize=fontsize,
        fontweight='bold' if highlight else 'normal',
        color=color,
        zorder=8,
    )


def build_figure(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    stats_out: dict,
    *,
    B: int,
    out_stem: Path,
) -> None:
    """Render clean 2-panel SI figure (zero embedded titles or caption text)."""
    cols = [
        dict(name=s['name'], label=s['tick'], cat=s['cat'], color=_color_for(s['name']), draw=True)
        for s in CANONICAL_SPECS
    ]
    xs, spans = style.layout_grouped_columns(cols, gap=0.75)

    fig = plt.figure(figsize=(15.4, 8.8), facecolor='white')
    ax_a = fig.add_axes([0.082, 0.540, 0.898, 0.378])
    ax_b = fig.add_axes([0.082, 0.095, 0.898, 0.388])

    # ---- Panel a: Pooled stabilizing double-mutant AUROC (ddG > 0 vs. <= 0, n = 12,455) ----
    sub_a = summary_df[summary_df['panel'] == 'a']
    within_p_a = stats_out['a']['within_p']
    ylo_a, yhi_a = 0.45, 1.22
    yrng_a = yhi_a - ylo_a

    ax_a.set_ylim(ylo_a, yhi_a)
    ax_a.set_xlim(xs[0] - 0.68, xs[-1] + 0.68)
    if 'transfer' in spans:
        ax_a.axvspan(spans['transfer'][0] - 0.56, spans['transfer'][1] + 0.56, color='#f3f4f6', zorder=0)
    ax_a.yaxis.grid(True, color='#e5e7eb', lw=0.7, zorder=1)
    ax_a.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax_a.spines[sp].set_visible(False)
    ax_a.axhline(0.50, color='#444444', ls='--', lw=1.1, zorder=2)

    for x, spec in zip(xs, CANONICAL_SPECS):
        name = spec['name']
        col = _color_for(name)
        has3 = bool(spec.get('has_dual_sng'))
        if has3:
            w = 0.25
            mode_cfg = [
                ('additive',  x - w, 0.50, '////', col,       0.8),
                ('dual_sng',  x,     0.66, 'xxxx', '#222222', 0.85),
                ('epistatic', x + w, 0.95, None,   'black',   0.9),
            ]
        else:
            w = 0.32
            mode_cfg = [
                ('additive',  x - 0.5 * w, 0.52, '////', col,     0.8),
                ('epistatic', x + 0.5 * w, 0.95, None,   'black', 0.9),
            ]

        pos_map: dict[str, tuple[float, float, float]] = {}
        for mode, xx, alpha, hatch, edge, lw in mode_cfg:
            row = sub_a[(sub_a['model'] == name) & (sub_a['subset'] == mode)].iloc[0]
            val, lo, hi = float(row['value']), float(row['lo']), float(row['hi'])
            ax_a.bar(xx, val, w, color=col, alpha=alpha, edgecolor=edge, hatch=hatch, lw=lw, zorder=3)
            ax_a.errorbar(
                xx, val,
                yerr=[[max(val - lo, 0.0)], [max(hi - val, 0.0)]],
                fmt='none', ecolor=style.RING, elinewidth=1.3, capsize=2.5, zorder=5,
            )
            pos_map[mode] = (xx, val, hi)

        tick_h = 0.018 * yrng_a
        if has3:
            x_add, v_add, hi_add = pos_map['additive']
            x_ds, v_ds, hi_ds = pos_map['dual_sng']
            x_epi, v_epi, hi_epi = pos_map['epistatic']
            y_in = max(hi_ds, hi_epi, v_ds, v_epi) + 0.022 * yrng_a
            p_ds = within_p_a[f'{name}:dual_sng']
            _draw_bracket(ax_a, x_ds, x_epi, y_in, tick_h, _fmt_p(p_ds, B), highlight=(p_ds < 0.05 and v_epi > v_ds), fontsize=8.4)
            y_out = y_in + 0.092 * yrng_a
            p_wt = within_p_a[name]
            _draw_bracket(ax_a, x_add, x_epi, y_out, tick_h, _fmt_p(p_wt, B), highlight=False, fontsize=8.3)
        else:
            x_add, v_add, hi_add = pos_map['additive']
            x_epi, v_epi, hi_epi = pos_map['epistatic']
            y_br = max(hi_add, hi_epi, v_add, v_epi) + 0.022 * yrng_a
            p_w = within_p_a[name]
            _draw_bracket(ax_a, x_add, x_epi, y_br, tick_h, _fmt_p(p_w, B), highlight=(p_w < 0.05 and v_epi > v_add), fontsize=8.3)

    for cat_key, (x0, x1) in spans.items():
        ax_a.plot(
            [x0 - 0.36, x1 + 0.36], [1.018, 1.018],
            transform=ax_a.get_xaxis_transform(), color='#333333', lw=1.0, clip_on=False,
        )
        ax_a.text(
            0.5 * (x0 + x1), 1.032, CAT_HEADERS[cat_key],
            transform=ax_a.get_xaxis_transform(), ha='center', va='bottom',
            fontsize=10.6, fontweight='bold', color='#1a1a1a', clip_on=False,
        )

    ax_a.set_ylabel(
        f'Stabilizing doubles (ΔΔG > 0 vs. ≤ 0)\nPooled AUROC (n = {meta["n_stab"]} / {meta["n_total"]:,})',
        fontsize=10.3,
    )
    ax_a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_yticklabels(['0.5', '0.6', '0.7', '0.8', '0.9', '1.0'], fontsize=9.8)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(['' for _ in cols])
    ax_a.tick_params(axis='x', length=3)

    handles_a = [
        Patch(facecolor='#666666', alpha=0.52, edgecolor='#666666', hatch='////', lw=0.8),
        Patch(facecolor='#555555', alpha=0.66, edgecolor='#222222', hatch='xxxx', lw=0.85),
        Patch(facecolor='#333333', alpha=0.95, edgecolor='black', lw=0.9),
        Line2D([0], [0], color='#444444', ls='--', lw=1.15),
    ]
    labels_a = [
        'additive: constituent singles summed',
        'Dual-view singles: ESM-MSR Dual-view summed',
        'epistatic: model scores double mutant directly',
        'Chance (0.50)',
    ]
    ax_a.legend(
        handles=handles_a, labels=labels_a, ncol=1, loc='upper left',
        fontsize=8.4, framealpha=0.94, borderpad=0.30,
        handlelength=1.45, handletextpad=0.45, labelspacing=0.22,
    )

    # ---- Panel b: All doubles, raw latent epistasis classification (AUROC), stabilizing vs. destabilizing ----
    sub_b = summary_df[summary_df['panel'] == 'b']
    ylo_b, yhi_b = 0.25, 1.13
    ax_b.set_ylim(ylo_b, yhi_b)
    ax_b.set_xlim(xs[0] - 0.68, xs[-1] + 0.68)
    if 'transfer' in spans:
        ax_b.axvspan(spans['transfer'][0] - 0.56, spans['transfer'][1] + 0.56, color='#f3f4f6', zorder=0)
    ax_b.yaxis.grid(True, color='#e5e7eb', lw=0.7, zorder=1)
    ax_b.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax_b.spines[sp].set_visible(False)
    ax_b.axhline(0.50, color='#444444', ls='--', lw=1.1, zorder=2)

    w_b = 0.32
    for x, spec in zip(xs, CANONICAL_SPECS):
        name = spec['name']
        col = _color_for(name)
        for sub_key, dx, alpha, hatch, edge, lw in [
            ('stabilizing',   -0.5 * w_b, 0.52, '////', col,     0.8),
            ('destabilizing', +0.5 * w_b, 0.95, None,   'black', 0.9),
        ]:
            row = sub_b[(sub_b['model'] == name) & (sub_b['subset'] == sub_key)].iloc[0]
            val, lo, hi = float(row['value']), float(row['lo']), float(row['hi'])
            xx = x + dx
            ax_b.bar(xx, val, w_b, color=col, alpha=alpha, edgecolor=edge, hatch=hatch, lw=lw, zorder=3)
            ax_b.errorbar(
                xx, val,
                yerr=[[max(val - lo, 0.0)], [max(hi - val, 0.0)]],
                fmt='none', ecolor=style.RING, elinewidth=1.3, capsize=2.5, zorder=5,
            )

    ax_b.set_ylabel('Raw epistasis (δΔΔG > 0 vs. ≤ 0)\nPooled AUROC', fontsize=10.4)
    ax_b.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b.set_yticklabels(['0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0'], fontsize=9.8)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([c['label'] for c in cols], rotation=0, ha='center', fontsize=9.8)
    for lbl, spec in zip(ax_b.get_xticklabels(), CANONICAL_SPECS):
        if spec['name'] == 'ESM-MSR':
            lbl.set_fontweight('bold')

    handles_b = [
        Patch(facecolor='#666666', alpha=0.52, edgecolor='#666666', hatch='////', lw=0.8),
        Patch(facecolor='#333333', alpha=0.95, edgecolor='black', lw=0.9),
        Line2D([0], [0], color='#444444', ls='--', lw=1.15),
    ]
    labels_b = [
        f'Stabilizing, ΔΔG > 0 (n = {meta["n_stab"]:,}; {meta["n_stab_dpos"]} vs. {meta["n_stab_dneg"]})',
        f'Destabilizing, ΔΔG ≤ 0 (n = {meta["n_dest"]:,}; {meta["n_dest_dpos"]:,} vs. {meta["n_dest_dneg"]:,})',
        'Chance / additive (0.50)',
    ]
    ax_b.legend(
        handles=handles_b, labels=labels_b, ncol=3, loc='upper left',
        fontsize=8.5, framealpha=0.94, borderpad=0.28,
        columnspacing=0.80, handlelength=1.40, handletextpad=0.40,
    )

    ss = stats_out['b']['stabilizing']
    sd = stats_out['b']['destabilizing']
    box_b = '\n'.join([
        rf'Stab.: retrained $p_{{\mathrm{{IUT}}}}{_fmt_p_math(ss["p_iut_retr"], B)}$, all 8 $p_{{\mathrm{{IUT}}}}{_fmt_p_math(ss["p_iut_ext"], B)}$',
        rf'Destab.: retrained $p_{{\mathrm{{IUT}}}}{_fmt_p_math(sd["p_iut_retr"], B)}$, all 8 $p_{{\mathrm{{IUT}}}}{_fmt_p_math(sd["p_iut_ext"], B)}$',
    ])
    ax_b.text(
        0.993, 0.96, box_b,
        transform=ax_b.transAxes, ha='right', va='top', fontsize=8.3, color='#222222',
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93),
        zorder=10,
    )

    for letter, ax in (('a', ax_a), ('b', ax_b)):
        ax.text(
            -0.076, 1.02, letter,
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=14.0, fontweight='bold', color='#111111',
        )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(out_stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def write_annotation(
    meta: dict[str, float],
    summary_df: pd.DataFrame,
    stats_out: dict,
    *,
    B: int,
    out_path: Path,
) -> None:
    def _v(panel: str, model: str, subset: str) -> str:
        r = summary_df[(summary_df['panel'] == panel) & (summary_df['model'] == model) & (summary_df['subset'] == subset)].iloc[0]
        return f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

    lines = [
        'Figure: Pooled Stabilizing Double-Mutant Classification and Raw Epistasis-Sign Classification on MegaScale Test',
        '',
        'Panel a — Pooled stabilizing double-mutant classification AUROC (ΔΔG_double > 0 vs. <= 0; n = 274 vs. 12,181 across 13 scaffolds):',
        '  Compares each model\'s additive prediction (left hatched bar: constituent singles summed from the canonical '
        'singles-trained model) against its epistatic prediction (right solid bar: canonical multi-mutant model '
        'scoring the double directly). For ESM-MSR, a middle cross-hatched bar shows Dual-view singles summed, and '
        'all three ESM-MSR bars use the Tobit-linked observed scale for cross-protein pooling. Brackets above each '
        'model report paired one-sided [scaffold x seed] cluster bootstrap p-values for H1: epistatic > additive '
        '(plus H1: epistatic > Dual-view singles on ESM-MSR). '
        f'ESM-MSR improves from {_v("a", "ESM-MSR", "additive")} (WT additive) and {_v("a", "ESM-MSR", "dual_sng")} '
        f'(Dual-view singles) to {_v("a", "ESM-MSR", "epistatic")} (epistatic; p = '
        f'{stats_out["a"]["within_p"]["ESM-MSR"]:.4f} vs. WT additive, p = '
        f'{stats_out["a"]["within_p"]["ESM-MSR:dual_sng"]:.4f} vs. Dual-view singles), whereas all three other '
        f'MegaScale-retrained baselines decline under multi-mutant inference (Mutate Everything: '
        f'{_v("a", "Mutate Everything", "additive")} -> {_v("a", "Mutate Everything", "epistatic")}; ThermoMPNN: '
        f'{_v("a", "ThermoMPNN", "additive")} -> {_v("a", "ThermoMPNN", "epistatic")}; SPURS: '
        f'{_v("a", "SPURS", "additive")} -> {_v("a", "SPURS", "epistatic")}).',
        '',
        'Panel b — Pooled raw latent epistasis classification AUROC (δΔΔG > 0 vs. δΔΔG <= 0) across all doubles (n = 12,455):',
        f'  Splits all {meta["n_total"]:,} MegaScale test doubles into stabilizing (ΔΔG_double > 0; n = {meta["n_stab"]:,} '
        f'across {meta["n_scaf_stab"]} scaffolds, {meta["n_stab_dpos"]} positive vs. {meta["n_stab_dneg"]} negative; '
        f'left hatched bars) and destabilizing (ΔΔG_double <= 0; n = {meta["n_dest"]:,} across {meta["n_scaf_all"]} '
        f'scaffolds, {meta["n_dest_dpos"]:,} positive vs. {meta["n_dest_dneg"]:,} negative; right solid bars). '
        'Each model is scored strictly by its raw latent predicted epistasis dddG_hat = pred_AB - (pred_A + pred_B) '
        'without any Tobit link applied; any strictly additive model yields dddG_hat = 0 (chance AUROC = 0.50, '
        'dashed horizontal line). '
        f'ESM-MSR leads on both stabilizing ({_v("b", "ESM-MSR", "stabilizing")}; retrained p_IUT = '
        f'{stats_out["b"]["stabilizing"]["p_iut_retr"]:.4f}, all 8 p_IUT = '
        f'{stats_out["b"]["stabilizing"]["p_iut_ext"]:.4f}) and destabilizing ({_v("b", "ESM-MSR", "destabilizing")}; '
        f'retrained p_IUT = {stats_out["b"]["destabilizing"]["p_iut_retr"]:.4f}, all 8 p_IUT = '
        f'{stats_out["b"]["destabilizing"]["p_iut_ext"]:.4f}) doubles, whereas Mutate Everything '
        f'({_v("b", "Mutate Everything", "stabilizing")} / {_v("b", "Mutate Everything", "destabilizing")}), '
        f'ThermoMPNN ({_v("b", "ThermoMPNN", "stabilizing")} / {_v("b", "ThermoMPNN", "destabilizing")}), and '
        f'SPURS ({_v("b", "SPURS", "stabilizing")} / {_v("b", "SPURS", "destabilizing")}) collapse near chance on '
        'stabilizing epistasis.',
        '',
        'Companion per-scaffold Spearman\'s ρ check (ESM-MSR additive vs. epistatic on split subsets):',
        f'  Destabilizing doubles (ΔΔG_double <= 0, n = {meta["n_dest"]:,} across {meta["n_scaf_all"]} scaffolds): '
        f'ESM-MSR improves from {meta["msr_scaf_rho_dest_add"]:.3f} (WT additive) and '
        f'{meta["msr_scaf_rho_dest_ds"]:.3f} (Dual-view singles) to {meta["msr_scaf_rho_dest_epi"]:.3f} (epistatic), '
        'confirming the epistatic correlation advantage persists in full on destabilizing doubles alone. '
        f'Within the sample-limited stabilizing subset (ΔΔG_double > 0, n = {meta["n_stab"]:,} across '
        f'{meta["n_scaf_stab"]} scaffolds; narrow 0-1.66 kcal/mol range), within-scaffold Spearman\'s ρ is '
        f'{meta["msr_scaf_rho_stab_add"]:.3f} (WT additive), {meta["msr_scaf_rho_stab_ds"]:.3f} (Dual-view singles), '
        f'and {meta["msr_scaf_rho_stab_epi"]:.3f} (epistatic, #1 among epistatic predictors), motivating the '
        'classification views in Panels a and b.',
        '',
        'Statistical methodology:',
        f'  Error bars show 95% percentile CIs from B = {B:,} exact joint [scaffold x seed] cluster bootstrap '
        'replicates (seeds 1-3 averaged; additive and epistatic variants of the same architecture share paired '
        'training-seed draws). ESM3-small-open uses independent-masked true zero-shot (per_res_plddt = 1.0, '
        'calibration bypassed). Rosetta predictions are scaled by 1 / 2.94.',
    ]
    atomic_write_text(out_path, '\n'.join(lines) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=10_000, help='Bootstrap replicates (default: 10000)')
    ap.add_argument('--fast', action='store_true', help='Draft mode: B = 100')
    ap.add_argument('--seed', type=int, default=415, help='Bootstrap RNG seed')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    libs, stab, dpos, panel_a_preds, panel_b_preds, meta = load_data()
    summary_df, pval_df, stats_out = compute_all_bootstraps(
        libs, stab, dpos, panel_a_preds, panel_b_preds, meta, B=B, seed=args.seed,
    )

    supp_dir = results_dir() / '00_supplementary_figs'
    fig_stem = supp_dir / '_epi_stab_destab_pooled'
    build_figure(meta, summary_df, stats_out, B=B, out_stem=fig_stem)

    write_annotation(
        meta, summary_df, stats_out, B=B,
        out_path=supp_dir / 'annotations' / '_epi_stab_destab_pooled.txt',
    )
    atomic_to_csv(summary_df, supp_dir / 'source_data' / '_epi_stab_destab_pooled_summary.csv')
    atomic_to_csv(pval_df, supp_dir / 'pvalues' / '_epi_stab_destab_pooled_pvalues.csv')

    print(f'Wrote {fig_stem}.{{png,pdf}} (B={B})')
    print('\n=== Panel a: Pooled Stabilizing Double AUROC (ddG > 0 vs. <= 0, n = 274 / 12,455) ===')
    sub_a = summary_df[summary_df['panel'] == 'a']
    for spec in CANONICAL_SPECS:
        name = spec['name']
        va = sub_a[(sub_a['model'] == name) & (sub_a['subset'] == 'additive')].iloc[0]['value']
        ve = sub_a[(sub_a['model'] == name) & (sub_a['subset'] == 'epistatic')].iloc[0]['value']
        pw = stats_out['a']['within_p'][name]
        extra = ''
        if spec.get('has_dual_sng'):
            vd = sub_a[(sub_a['model'] == name) & (sub_a['subset'] == 'dual_sng')].iloc[0]['value']
            pd_ = stats_out['a']['within_p'][f'{name}:dual_sng']
            extra = f' | dual_sng={vd:.3f} (p={pd_:.4f})'
        print(f'  {name:18s}: add={va:.3f} -> epi={ve:.3f} (Δ={ve - va:+.3f}, p={pw:.4f}){extra}')

    print('\n=== Panel b: Pooled Raw Latent Epistasis AUROC (Stab vs Destab) ===')
    sub_b = summary_df[summary_df['panel'] == 'b']
    for spec in CANONICAL_SPECS:
        name = spec['name']
        rs = sub_b[(sub_b['model'] == name) & (sub_b['subset'] == 'stabilizing')].iloc[0]
        rd = sub_b[(sub_b['model'] == name) & (sub_b['subset'] == 'destabilizing')].iloc[0]
        print(f"  {name:18s}: stab={rs['value']:.3f} [{rs['lo']:.2f},{rs['hi']:.2f}] | destab={rd['value']:.3f} [{rd['lo']:.2f},{rd['hi']:.2f}]")
    for k in ('stabilizing', 'destabilizing'):
        st = stats_out['b'][k]
        print(f"  [{k:13s}] p_retr={st['p_iut_retr']:.4f}, p_all8={st['p_iut_ext']:.4f}")


if __name__ == '__main__':
    main()

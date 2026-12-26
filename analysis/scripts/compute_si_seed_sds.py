#!/usr/bin/env python3
"""Compute unified core-model training/replicate seed SDs (ddof=1), Pearson r +/- SD,
RMSE +/- SD, B=1,000 paired joint [unit x seed] bootstrap p-values, and figure-specific
SI rows (Fig 1d within-model epi>add Holm p-values, Fig 3c PGym sigma-sweep r+/-SD & Holm
p-values vs independent-masked ESM3-small-open, Fig 4a Oracle + Picks (%) +/- SD, and
Fig 4b-d core screening metrics) without touching 00_main_text_figs/.

Output: analysis/results/00_supplementary_figs/tables/_core_models_seed_sds.csv
Schema:
  section, benchmark, dataset_key, subset, model, n_seeds,
  value, value_sd, pearson_r, pearson_r_sd, rmse, rmse_sd,
  p_one_sided, p_extra, B, n_units, n_variants, extra_json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

WT_SI = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('MSR_ROOT', WT_SI)).expanduser()
OUT_CSV = WT_SI / 'analysis/results/00_supplementary_figs/tables/_core_models_seed_sds.csv'
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr.val_stats import tobit_link  # noqa: E402
from msr_analysis import screening as scr_core  # noqa: E402
from msr_analysis.data import Frame, load_frame  # noqa: E402
from msr_analysis.heldout import excluded as heldout_excluded  # noqa: E402
from msr_analysis.paths import atomic_to_csv  # noqa: E402
from msr_analysis.proteingym import (  # noqa: E402
    PG_CATEGORIES,
    load_sigma_pgym,
    pgym_category_means,
    pgym_reference,
    resolve_uniprots,
)
from msr_analysis.stats import boot_pvalue, holm, model_family_for_seed_pairing, seed_weights_for_family  # noqa: E402
from msr_analysis.tobit import TOBIT  # noqa: E402
from pipelines import p09_screening as p09  # noqa: E402
from pipelines._tsu_common import MIN_N, load_tsu_test_frame, ndcg96_rectified, per_library  # noqa: E402
from scripts._si_esm3_loaders import (  # noqa: E402
    ALL_ESM_FAMILY_SI_MODELS,
    ESM3_SO_NAME,
    MSR_DUAL_ALWAYS_NAME,
    TOBIT_LINKED_SI_MODELS,
    load_model_on_frame,
    load_pgym_per_assay_seeds,
    seed_sd,
)

H_TOBIT = tobit_link(**TOBIT)
B_DEFAULT = 1000


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0.0 or np.std(y[ok]) == 0.0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0.0 or np.std(y[ok]) == 0.0:
        return np.nan
    return float(pearsonr(x[ok], y[ok])[0])


def safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


def one_sided_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return float((np.sum(d <= 0.0) + 1.0) / (len(d) + 1.0))


def two_sided_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return float(boot_pvalue(d, null=0.0, alternative='two-sided'))


def apply_link(P: np.ndarray, dg_wt: np.ndarray) -> np.ndarray:
    P2 = np.atleast_2d(np.asarray(P, dtype=float))
    return H_TOBIT(dg_wt[None, :] + P2) - dg_wt[None, :]


def deployed_arr(fr: Frame, single_key: str, multi_key: str) -> np.ndarray:
    n1 = (fr.spine['n_mut'].to_numpy(int) == 1)
    ps = np.atleast_2d(np.asarray(fr.preds[single_key], dtype=float))
    pm = np.atleast_2d(np.asarray(fr.preds[multi_key], dtype=float))
    ns = min(ps.shape[0], pm.shape[0])
    return np.where(n1[None, :], ps[:ns], pm[:ns])


def _row(
    section: str,
    benchmark: str,
    dataset_key: str,
    subset: str,
    model: str,
    *,
    n_seeds: int = 1,
    value: float = np.nan,
    value_sd: float = np.nan,
    pearson_r: float = np.nan,
    pearson_r_sd: float = np.nan,
    rmse: float = np.nan,
    rmse_sd: float = np.nan,
    p_one_sided: float = np.nan,
    p_extra: float = np.nan,
    B: int = B_DEFAULT,
    n_units: int = 0,
    n_variants: int = 0,
    extra: dict | None = None,
) -> dict:
    return {
        'section': section,
        'benchmark': benchmark,
        'dataset_key': dataset_key,
        'subset': subset,
        'model': model,
        'n_seeds': int(n_seeds),
        'value': float(value) if value is not None else np.nan,
        'value_sd': float(value_sd) if value_sd is not None else np.nan,
        'pearson_r': float(pearson_r) if pearson_r is not None else np.nan,
        'pearson_r_sd': float(pearson_r_sd) if pearson_r_sd is not None else np.nan,
        'rmse': float(rmse) if rmse is not None else np.nan,
        'rmse_sd': float(rmse_sd) if rmse_sd is not None else np.nan,
        'p_one_sided': float(p_one_sided) if p_one_sided is not None else np.nan,
        'p_extra': float(p_extra) if p_extra is not None else np.nan,
        'B': int(B),
        'n_units': int(n_units),
        'n_variants': int(n_variants),
        'extra_json': json.dumps(extra, sort_keys=True) if extra else '',
    }


def _eval_per_group_models(
    fr: Frame,
    msr_arr: np.ndarray,
    models: list[tuple[str, np.ndarray]],
    mask: np.ndarray,
    group_col: str,
    section: str,
    benchmark: str,
    dataset_key: str,
    subset: str,
    B: int,
    seed: int,
    min_n: int = MIN_N,
) -> list[dict]:
    sp = fr.spine
    y = sp['y'].to_numpy(float)
    groups = sp[group_col].astype(str).to_numpy()
    uniq_g = sorted(np.unique(groups[mask]))

    def per_grp(P: np.ndarray):
        P2 = np.atleast_2d(np.asarray(P, dtype=float))
        ns = P2.shape[0]
        rhos, rs, rms = {}, {}, {}
        for g in uniq_g:
            m = mask & (groups == g) & np.isfinite(y) & np.isfinite(P2).all(axis=0)
            if m.sum() < min_n:
                continue
            rv = [safe_spearman(P2[s, m], y[m]) for s in range(ns)]
            pv = [safe_pearson(P2[s, m], y[m]) for s in range(ns)]
            ev = [safe_rmse(P2[s, m], y[m]) for s in range(ns)]
            if all(np.isfinite(rv)):
                rhos[g] = np.array(rv, dtype=float)
                rs[g] = np.array(pv, dtype=float)
                rms[g] = np.array(ev, dtype=float)
        return rhos, rs, rms, ns

    m_rho, m_r, m_rm, ns_m = per_grp(msr_arr)
    valid_g = sorted(m_rho.keys())
    if not valid_g:
        return []
    n_g = len(valid_g)
    n_var = int((mask & np.isin(groups, valid_g) & np.isfinite(y)).sum())

    rng = np.random.default_rng(seed)
    g_w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B).astype(float) / n_g
    sw_cache: dict[tuple[str, int], np.ndarray] = {}

    def _sw(mname: str, ns: int) -> np.ndarray | None:
        if ns <= 1:
            return None
        fam = model_family_for_seed_pairing(mname)
        if (fam, ns) not in sw_cache:
            sw_cache[(fam, ns)] = seed_weights_for_family(fam, ns, B, base_seed=seed * 29 + 7)
        return sw_cache[(fam, ns)]

    sw_m = _sw('ESM-MSR', ns_m)

    out: list[dict] = []
    for mname, arr in models:
        c_rho, c_r, c_rm, ns_c = per_grp(arr)
        common = [g for g in valid_g if g in c_rho]
        if len(common) < max(3, int(0.8 * n_g)):
            continue
        idx_c = [valid_g.index(g) for g in common]
        gw_c = g_w[:, idx_c]
        gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
        Mc = np.vstack([c_rho[g] for g in common])
        Rc = np.vstack([c_r[g] for g in common])
        Ec = np.vstack([c_rm[g] for g in common])
        Mm = np.vstack([m_rho[g] for g in common])
        per_s_rho = [float(np.nanmean(Mc[:, s])) for s in range(ns_c)]
        per_s_r = [float(np.nanmean(Rc[:, s])) for s in range(ns_c)]
        per_s_rm = [float(np.nanmean(Ec[:, s])) for s in range(ns_c)]
        if mname == 'ESM-MSR':
            p_v = np.nan
        else:
            sw_c = _sw(mname, ns_c)
            rm = np.einsum('bg,gs,bs->b', gw_c, Mm, sw_m) if sw_m is not None else (gw_c @ Mm.mean(axis=1))
            rc = np.einsum('bg,gs,bs->b', gw_c, Mc, sw_c) if sw_c is not None else (gw_c @ Mc.mean(axis=1))
            p_v = one_sided_p(rm - rc)
        out.append(_row(
            section, benchmark, dataset_key, subset, mname,
            n_seeds=ns_c,
            value=float(np.mean(per_s_rho)), value_sd=seed_sd(per_s_rho),
            pearson_r=float(np.mean(per_s_r)), pearson_r_sd=seed_sd(per_s_r),
            rmse=float(np.mean(per_s_rm)), rmse_sd=seed_sd(per_s_rm),
            p_one_sided=p_v, B=B, n_units=len(common), n_variants=n_var,
        ))
    return out


# --------------------------------------------------------------------------------------
# 1. HR MegaScale (S2a, S2b, Fig 1d within-model epi>add, S2d) & Canonical MegaScale (S2c)
# --------------------------------------------------------------------------------------
def compute_megascale_core(B: int) -> list[dict]:
    print(f'[1/4] Computing MegaScale HR & Canonical core seed SDs + Fig 1d within-model epi>add (B={B})...', flush=True)
    rows: list[dict] = []

    # --- HR MegaScale (`tsuboyama_capped_test`) ---
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    dg = sp['dG_wt'].to_numpy(float)
    n_mut = sp['n_mut'].to_numpy(int)

    e3_so = load_model_on_frame(fr, 'tsuboyama_capped_test', ESM3_SO_NAME)
    msr_dep_un = deployed_arr(fr, 'msrp0:wt', 'msrp0:comb')
    msr_dep_lk = apply_link(msr_dep_un, dg)
    msr05_dep_lk = apply_link(deployed_arr(fr, 'msrp0@0.5:wt', 'msrp0@0.5:comb'), dg)
    msr_wt_lk = apply_link(fr.preds['msrp0:wt'], dg)
    msr_cb_lk = apply_link(fr.preds['msrp0:comb'], dg)
    msr05_wt_lk = apply_link(fr.preds['msrp0@0.5:wt'], dg)
    msr05_cb_lk = apply_link(fr.preds['msrp0@0.5:comb'], dg)

    prosst_dep = np.atleast_2d(fr.preds['prosst'])
    core_dep = [
        ('ESM-MSR', msr_dep_lk),
        ('ESM-MSR (unlinked)', msr_dep_un),
        ('ESM-MSR σ=0.5', msr05_dep_lk),
        ('SPURS', deployed_arr(fr, 'spurs', 'spursm')),
        ('MutateEverything', deployed_arr(fr, 'me1', 'me2')),
        ('ThermoMPNN', deployed_arr(fr, 'tmpnn', 'tmpnnd')),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg'])),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta'])),
        ('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn'])),
        ('ProSST', prosst_dep),
        (ESM3_SO_NAME, e3_so['dep']),
    ]
    if 'unistab' in fr.preds:
        core_dep.append(('UniStab', np.atleast_2d(fr.preds['unistab'])))

    core_sng = [
        ('ESM-MSR', msr_wt_lk),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr.preds['msrp0:wt'])),
        ('ESM-MSR σ=0.5', msr05_wt_lk),
        ('SPURS', np.atleast_2d(fr.preds['spurs'])),
        ('MutateEverything', np.atleast_2d(fr.preds['me1'])),
        ('ThermoMPNN', np.atleast_2d(fr.preds['tmpnn'])),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg'])),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta'])),
        ('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn'])),
        ('ProSST', np.atleast_2d(fr.preds['prosst'])),
        (ESM3_SO_NAME, e3_so['wt']),
    ]
    if 'unistab' in fr.preds:
        core_sng.append(('UniStab', np.atleast_2d(fr.preds['unistab'])))

    for idx_s, (sub_lbl, mask_s, ref_a, mlist) in enumerate([
        ('per_domain_mean_spearman_overall', use, msr_dep_lk, core_dep),
        ('per_domain_mean_spearman_singles', use & (n_mut == 1), msr_wt_lk, core_sng),
        ('per_domain_mean_spearman_stabilizing', use & (y > 0), msr_dep_lk, core_dep),
        ('per_domain_mean_spearman_destabilizing', use & (y <= 0), msr_dep_lk, core_dep),
    ]):
        rows.extend(_eval_per_group_models(
            fr, ref_a, mlist, mask_s, 'group',
            section='megascale_hr_s2a', benchmark='MegaScale_capped_test',
            dataset_key='tsuboyama_capped_test', subset=sub_lbl,
            B=B, seed=100 + idx_s,
        ))

    # Doubles Epistatic & Additive (S2b)
    dbl_mask = use & (n_mut == 2)
    core_dbl_epi = [
        ('ESM-MSR', msr_cb_lk),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr.preds['msrp0:comb'])),
        ('ESM-MSR σ=0.5', msr05_cb_lk),
        ('SPURS', np.atleast_2d(fr.preds['spursm'])),
        ('MutateEverything', np.atleast_2d(fr.preds['me2'])),
        ('ThermoMPNN', np.atleast_2d(fr.preds['tmpnnd'])),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg'])),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta'])),
        ('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn'])),
        ('ProSST', np.atleast_2d(fr.preds['prosst:comb'] if 'prosst:comb' in fr.preds else fr.preds['prosst'])),
        (ESM3_SO_NAME, e3_so['comb']),
    ]
    core_dbl_add = [
        ('ESM-MSR', apply_link(fr.preds['msrp0:wt+'], dg)),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr.preds['msrp0:wt+'])),
        ('ESM-MSR σ=0.5', apply_link(fr.preds['msrp0@0.5:wt+'], dg)),
        ('SPURS', np.atleast_2d(fr.preds['spurs'])),
        ('MutateEverything', np.atleast_2d(fr.preds['me1'])),
        ('ThermoMPNN', np.atleast_2d(fr.preds['tmpnn'])),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg+'])),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta+'])),
        ('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn+'])),
        ('ProSST', np.atleast_2d(fr.preds['prosst+'])),
        (ESM3_SO_NAME, e3_so['wt+']),
    ]
    if 'unistab' in fr.preds and 'unistab+' in fr.preds:
        core_dbl_epi.append(('UniStab', np.atleast_2d(fr.preds['unistab'])))
        core_dbl_add.append(('UniStab', np.atleast_2d(fr.preds['unistab+'])))

    rows.extend(_eval_per_group_models(
        fr, msr_cb_lk, core_dbl_epi, dbl_mask, 'group',
        section='megascale_hr_s2b', benchmark='MegaScale_capped_test_doubles',
        dataset_key='tsuboyama_capped_test', subset='per_domain_mean_spearman_epistatic',
        B=B, seed=110,
    ))
    rows.extend(_eval_per_group_models(
        fr, apply_link(fr.preds['msrp0:wt+'], dg), core_dbl_add, dbl_mask, 'group',
        section='megascale_hr_s2b', benchmark='MegaScale_capped_test_doubles',
        dataset_key='tsuboyama_capped_test', subset='per_domain_mean_spearman_additive',
        B=B, seed=111,
    ))

    # --- Fig 1d: Within-model epistatic > additive paired domain x seed bootstrap (raw + Holm) ---
    esm_fam_cap = {m: load_model_on_frame(fr, 'tsuboyama_capped_test', m) for m in ALL_ESM_FAMILY_SI_MODELS}
    epi_vs_add_pairs: list[tuple[str, np.ndarray, np.ndarray]] = [
        ('ESM-MSR', msr_cb_lk, apply_link(fr.preds['msrp0:wt+'], dg)),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr.preds['msrp0:comb']), np.atleast_2d(fr.preds['msrp0:wt+'])),
        ('ESM-MSR σ=0.5', msr05_cb_lk, apply_link(fr.preds['msrp0@0.5:wt+'], dg)),
        ('SPURS', np.atleast_2d(fr.preds['spursm']), np.atleast_2d(fr.preds['spurs'])),
        ('MutateEverything', np.atleast_2d(fr.preds['me2']), np.atleast_2d(fr.preds['me1'])),
        ('ThermoMPNN', np.atleast_2d(fr.preds['tmpnnd']), np.atleast_2d(fr.preds['tmpnn'])),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg']), np.atleast_2d(fr.preds['geoddg+'])),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta']), np.atleast_2d(fr.preds['rosetta+'])),
        ('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn']), np.atleast_2d(fr.preds['pmpnn+'])),
        ('ProSST', np.atleast_2d(fr.preds['prosst:comb'] if 'prosst:comb' in fr.preds else fr.preds['prosst']), np.atleast_2d(fr.preds['prosst+'])),
    ]
    for cname, ke, ka in (
        ('UniStab', 'unistab', 'unistab+'),
        ('DDGemb', 'ddgemb', 'ddgemb+'),
        ('ESMtherm', 'esmtherm', 'esmtherm+'),
        ('IFUM (WT backbone)', 'ifum_wt', 'ifum_wt+'),
        ('IFUM (ESMFold)', 'ifum_esmfold', 'ifum_esmfold+'),
    ):
        if ke in fr.preds and ka in fr.preds:
            epi_vs_add_pairs.append((cname, np.atleast_2d(fr.preds[ke]), np.atleast_2d(fr.preds[ka])))
    for mname, loaded in esm_fam_cap.items():
        if 'comb' in loaded and 'wt+' in loaded:
            pe = apply_link(loaded['comb'], dg) if mname in TOBIT_LINKED_SI_MODELS else loaded['comb']
            pa = apply_link(loaded['wt+'], dg) if mname in TOBIT_LINKED_SI_MODELS else loaded['wt+']
            epi_vs_add_pairs.append((mname, pe, pa))

    grps = sp['group'].astype(str).to_numpy()
    dbl_grps = sorted(np.unique(grps[dbl_mask]))
    valid_dbl_grps = [g for g in dbl_grps if (dbl_mask & (grps == g) & np.isfinite(y)).sum() >= MIN_N]
    n_dg = len(valid_dbl_grps)
    n_dbl_var = int((dbl_mask & np.isin(grps, valid_dbl_grps) & np.isfinite(y)).sum())
    rng_1d = np.random.default_rng(114)
    gw_1d = rng_1d.multinomial(n_dg, np.full(n_dg, 1.0 / n_dg), size=B).astype(float) / n_dg

    main9_set = {
        'ProSST', 'ProteinMPNN', ESM3_SO_NAME, 'ESM-MSR',
        'MutateEverything', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'Rosetta',
    }
    tmp_1d: list[dict] = []
    for mname, Pe, Pa in epi_vs_add_pairs:
        Pe2 = np.atleast_2d(Pe)
        Pa2 = np.atleast_2d(Pa)
        ns = min(Pe2.shape[0], Pa2.shape[0])
        me_list, ma_list = [], []
        re_list, ra_list, ee_list, ea_list = [], [], [], []
        ok_g = []
        for g in valid_dbl_grps:
            m_e = dbl_mask & (grps == g) & np.isfinite(y) & np.isfinite(Pe2[:ns]).all(axis=0)
            m_a = dbl_mask & (grps == g) & np.isfinite(y) & np.isfinite(Pa2[:ns]).all(axis=0)
            if m_e.sum() < MIN_N or m_a.sum() < MIN_N:
                continue
            r_e = [safe_spearman(Pe2[s, m_e], y[m_e]) for s in range(ns)]
            r_a = [safe_spearman(Pa2[s, m_a], y[m_a]) for s in range(ns)]
            if all(np.isfinite(r_e)) and all(np.isfinite(r_a)):
                ok_g.append(g)
                me_list.append(r_e)
                ma_list.append(r_a)
                re_list.append([safe_pearson(Pe2[s, m_e], y[m_e]) for s in range(ns)])
                ra_list.append([safe_pearson(Pa2[s, m_a], y[m_a]) for s in range(ns)])
                ee_list.append([safe_rmse(Pe2[s, m_e], y[m_e]) for s in range(ns)])
                ea_list.append([safe_rmse(Pa2[s, m_a], y[m_a]) for s in range(ns)])
        if len(ok_g) < max(3, int(0.8 * n_dg)):
            continue
        idx_g = [valid_dbl_grps.index(g) for g in ok_g]
        gw_u = gw_1d[:, idx_g]
        gw_u = gw_u / np.maximum(gw_u.sum(axis=1, keepdims=True), 1e-12)
        Me = np.asarray(me_list, dtype=float)
        Ma = np.asarray(ma_list, dtype=float)
        Md = Me - Ma
        if ns > 1:
            sw = seed_weights_for_family(model_family_for_seed_pairing(mname), ns, B, base_seed=1140)
            rep_d = np.einsum('bg,gs,bs->b', gw_u, Md, sw)
        else:
            rep_d = gw_u @ Md[:, 0]
        per_s_e = [float(np.nanmean(Me[:, s])) for s in range(ns)]
        per_s_a = [float(np.nanmean(Ma[:, s])) for s in range(ns)]
        per_s_d = [e - a for e, a in zip(per_s_e, per_s_a)]
        per_s_pe = [float(np.nanmean(np.asarray(re_list)[:, s])) for s in range(ns)]
        per_s_ee = [float(np.nanmean(np.asarray(ee_list)[:, s])) for s in range(ns)]
        p_1s = one_sided_p(rep_d)
        p_2s = two_sided_p(rep_d)
        tmp_1d.append({
            'model': mname, 'n_seeds': ns,
            'delta': float(np.mean(per_s_d)), 'delta_sd': seed_sd(per_s_d),
            'r_epi': float(np.mean(per_s_pe)), 'r_epi_sd': seed_sd(per_s_pe),
            'rmse_epi': float(np.mean(per_s_ee)), 'rmse_epi_sd': seed_sd(per_s_ee),
            'p_1s': p_1s, 'p_2s': p_2s,
            'n_units': len(ok_g), 'n_variants': n_dbl_var,
            'extra': {
                'rho_epi': float(np.mean(per_s_e)), 'rho_epi_sd': seed_sd(per_s_e),
                'rho_add': float(np.mean(per_s_a)), 'rho_add_sd': seed_sd(per_s_a),
                'p_two_sided': p_2s,
                'ci95_lo': float(np.quantile(rep_d, 0.025)),
                'ci95_hi': float(np.quantile(rep_d, 0.975)),
            },
        })

    # Holm-Bonferroni across the 9 main-text Fig 1d models (p_extra) AND across all models (extra_json)
    all_holm = holm([r['p_1s'] for r in tmp_1d])
    idx_m9 = [i for i, r in enumerate(tmp_1d) if r['model'] in main9_set]
    m9_holm_map = {}
    if idx_m9:
        m9_vals = holm([tmp_1d[i]['p_1s'] for i in idx_m9])
        for i_row, hv in zip(idx_m9, m9_vals):
            m9_holm_map[i_row] = float(hv)
    for i_row, r in enumerate(tmp_1d):
        r['extra']['p_one_sided_holm_all'] = float(all_holm[i_row])
        p_h = m9_holm_map.get(i_row, float(all_holm[i_row]))
        r['extra']['p_one_sided_holm_main9'] = m9_holm_map.get(i_row, np.nan)
        rows.append(_row(
            'megascale_doubles_epi_vs_add', 'MegaScale_capped_test_doubles',
            'tsuboyama_capped_test', 'within_model_epistatic_minus_additive', r['model'],
            n_seeds=r['n_seeds'],
            value=r['delta'], value_sd=r['delta_sd'],
            pearson_r=r['r_epi'], pearson_r_sd=r['r_epi_sd'],
            rmse=r['rmse_epi'], rmse_sd=r['rmse_epi_sd'],
            p_one_sided=r['p_1s'], p_extra=p_h, B=B,
            n_units=r['n_units'], n_variants=r['n_variants'], extra=r['extra'],
        ))

    # --- S2d: Backbone (native vs destabilized) & Origin (natural vs synthetic) ---
    is_destab = sp['code'].astype(str).str.contains(r'_[A-Z]\d+[A-Z]|^v2', regex=True).to_numpy()
    is_synth = sp['group'].astype(str).str.contains(r'rd\d|TrROS|EEHEE|HEEH|HHH|EHEE|r\d+_', regex=True).to_numpy()
    for idx_d, (bm_d, sub_d, mask_d, gcol_d) in enumerate([
        ('MegaScale_capped_test_backbone', 'per_code_mean_spearman_native', use & (~is_destab), 'code'),
        ('MegaScale_capped_test_backbone', 'per_code_mean_spearman_destabilized', use & is_destab, 'code'),
        ('MegaScale_capped_test_origin', 'per_group_mean_spearman_natural', use & (~is_synth), 'group'),
        ('MegaScale_capped_test_origin', 'per_group_mean_spearman_synthetic', use & is_synth, 'group'),
    ]):
        rows.extend(_eval_per_group_models(
            fr, msr_dep_lk, core_dep, mask_d, gcol_d,
            section='megascale_hr_s2d', benchmark=bm_d,
            dataset_key='tsuboyama_capped_test', subset=sub_d,
            B=B, seed=120 + idx_d,
        ))

    # --- Canonical MegaScale (`tsuboyama_mega_test`) core models ---
    fr_m = load_frame('tsuboyama_mega_test', include_overlapped_esm3dg=True)
    sp_m = fr_m.spine
    use_m = sp_m['use'].to_numpy(bool)
    y_m = sp_m['y'].to_numpy(float)
    dg_m = sp_m['dG_wt'].to_numpy(float)
    n_mut_m = sp_m['n_mut'].to_numpy(int)

    e3_so_m = load_model_on_frame(fr_m, 'tsuboyama_mega_test', ESM3_SO_NAME)
    msr_m_dep_un = deployed_arr(fr_m, 'msrp0:wt', 'msrp0:comb')
    msr_m_dep_lk = apply_link(msr_m_dep_un, dg_m)
    msr_m_wt_lk = apply_link(fr_m.preds['msrp0:wt'], dg_m)
    msr_m_cb_lk = apply_link(fr_m.preds['msrp0:comb'], dg_m)
    prosst_m_dep = np.atleast_2d(fr_m.preds['prosst'])

    m_dep = [
        ('ESM-MSR', msr_m_dep_lk),
        ('ESM-MSR (unlinked)', msr_m_dep_un),
        ('SPURS', deployed_arr(fr_m, 'spurs', 'spursm')),
        ('MutateEverything', deployed_arr(fr_m, 'me1', 'me2')),
        ('ThermoMPNN', deployed_arr(fr_m, 'tmpnn', 'tmpnnd')),
        ('GeoDDG-3D', np.atleast_2d(fr_m.preds['geoddg'])),
        ('ESM3ΔG', np.atleast_2d(fr_m.preds['esm3dg'])),
        ('Rosetta', np.atleast_2d(fr_m.preds['rosetta'])),
        ('ProteinMPNN', np.atleast_2d(fr_m.preds['pmpnn'])),
        ('ProSST', prosst_m_dep),
        (ESM3_SO_NAME, e3_so_m['dep']),
    ]
    if 'msrp0@0.5:wt' in fr_m.preds and 'msrp0@0.5:comb' in fr_m.preds:
        m_dep.insert(2, ('ESM-MSR σ=0.5', apply_link(deployed_arr(fr_m, 'msrp0@0.5:wt', 'msrp0@0.5:comb'), dg_m)))
    if 'unistab' in fr_m.preds:
        m_dep.append(('UniStab', np.atleast_2d(fr_m.preds['unistab'])))

    m_sng = [
        ('ESM-MSR', msr_m_wt_lk),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr_m.preds['msrp0:wt'])),
        ('SPURS', np.atleast_2d(fr_m.preds['spurs'])),
        ('MutateEverything', np.atleast_2d(fr_m.preds['me1'])),
        ('ThermoMPNN', np.atleast_2d(fr_m.preds['tmpnn'])),
        ('GeoDDG-3D', np.atleast_2d(fr_m.preds['geoddg'])),
        ('ESM3ΔG', np.atleast_2d(fr_m.preds['esm3dg'])),
        ('Rosetta', np.atleast_2d(fr_m.preds['rosetta'])),
        ('ProteinMPNN', np.atleast_2d(fr_m.preds['pmpnn'])),
        ('ProSST', np.atleast_2d(fr_m.preds['prosst'])),
        (ESM3_SO_NAME, e3_so_m['wt']),
    ]
    if 'msrp0@0.5:wt' in fr_m.preds:
        m_sng.insert(2, ('ESM-MSR σ=0.5', apply_link(fr_m.preds['msrp0@0.5:wt'], dg_m)))
    if 'unistab' in fr_m.preds:
        m_sng.append(('UniStab', np.atleast_2d(fr_m.preds['unistab'])))

    for idx_m, (sub_lbl, mask_m, ref_m, mlist_m) in enumerate([
        ('per_domain_mean_spearman_overall', use_m, msr_m_dep_lk, m_dep),
        ('per_domain_mean_spearman_singles', use_m & (n_mut_m == 1), msr_m_wt_lk, m_sng),
        ('per_domain_mean_spearman_stabilizing', use_m & (y_m > 0), msr_m_dep_lk, m_dep),
        ('per_domain_mean_spearman_destabilizing', use_m & (y_m <= 0), msr_m_dep_lk, m_dep),
    ]):
        rows.extend(_eval_per_group_models(
            fr_m, ref_m, mlist_m, mask_m, 'group',
            section='megascale_canonical_s2c', benchmark='MegaScale_mega_splits_test',
            dataset_key='tsuboyama_mega_test', subset=sub_lbl,
            B=B, seed=130 + idx_m,
        ))

    m_dbl_epi = [
        ('ESM-MSR', msr_m_cb_lk),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr_m.preds['msrp0:comb'])),
        ('SPURS', np.atleast_2d(fr_m.preds['spursm'])),
        ('MutateEverything', np.atleast_2d(fr_m.preds['me2'])),
        ('ThermoMPNN', np.atleast_2d(fr_m.preds['tmpnnd'])),
        ('GeoDDG-3D', np.atleast_2d(fr_m.preds['geoddg'])),
        ('ESM3ΔG', np.atleast_2d(fr_m.preds['esm3dg'])),
        ('Rosetta', np.atleast_2d(fr_m.preds['rosetta'])),
        ('ProteinMPNN', np.atleast_2d(fr_m.preds['pmpnn'])),
        ('ProSST', np.atleast_2d(fr_m.preds['prosst:comb'] if 'prosst:comb' in fr_m.preds else fr_m.preds['prosst'])),
        (ESM3_SO_NAME, e3_so_m['comb']),
    ]
    wt_add_k = 'msrp0:wt+' if 'msrp0:wt+' in fr_m.preds else 'msrp0:wt'
    m_dbl_add = [
        ('ESM-MSR', apply_link(fr_m.preds[wt_add_k], dg_m)),
        ('ESM-MSR (unlinked)', np.atleast_2d(fr_m.preds[wt_add_k])),
        ('SPURS', np.atleast_2d(fr_m.preds['spurs'])),
        ('MutateEverything', np.atleast_2d(fr_m.preds['me1'])),
        ('ThermoMPNN', np.atleast_2d(fr_m.preds['tmpnn'])),
        ('GeoDDG-3D', np.atleast_2d(fr_m.preds['geoddg+'])),
        ('ESM3ΔG', np.atleast_2d(fr_m.preds['esm3dg+'])),
        ('Rosetta', np.atleast_2d(fr_m.preds['rosetta+'])),
        ('ProteinMPNN', np.atleast_2d(fr_m.preds['pmpnn+'])),
        ('ProSST', np.atleast_2d(fr_m.preds['prosst+'])),
        (ESM3_SO_NAME, e3_so_m['wt+']),
    ]
    if 'msrp0@0.5:comb' in fr_m.preds:
        m_dbl_epi.insert(2, ('ESM-MSR σ=0.5', apply_link(fr_m.preds['msrp0@0.5:comb'], dg_m)))
    if 'msrp0@0.5:wt+' in fr_m.preds or 'msrp0@0.5:wt' in fr_m.preds:
        k05a = 'msrp0@0.5:wt+' if 'msrp0@0.5:wt+' in fr_m.preds else 'msrp0@0.5:wt'
        m_dbl_add.insert(2, ('ESM-MSR σ=0.5', apply_link(fr_m.preds[k05a], dg_m)))
    if 'unistab' in fr_m.preds:
        m_dbl_epi.append(('UniStab', np.atleast_2d(fr_m.preds['unistab'])))
    if 'unistab+' in fr_m.preds:
        m_dbl_add.append(('UniStab', np.atleast_2d(fr_m.preds['unistab+'])))

    rows.extend(_eval_per_group_models(
        fr_m, msr_m_cb_lk, m_dbl_epi, use_m & (n_mut_m == 2), 'group',
        section='megascale_canonical_s2c', benchmark='MegaScale_mega_splits_test_doubles',
        dataset_key='tsuboyama_mega_test', subset='per_domain_mean_spearman_epistatic',
        B=B, seed=136,
    ))
    rows.extend(_eval_per_group_models(
        fr_m, apply_link(fr_m.preds[wt_add_k], dg_m), m_dbl_add, use_m & (n_mut_m == 2), 'group',
        section='megascale_canonical_s2c', benchmark='MegaScale_mega_splits_test_doubles',
        dataset_key='tsuboyama_mega_test', subset='per_domain_mean_spearman_additive',
        B=B, seed=137,
    ))
    return rows


# --------------------------------------------------------------------------------------
# 2. Fig 1c & Fig 4a: NDCG@96, Property Gain (+ Oracle), and Picks (%) +/- SD (ALL models)
# --------------------------------------------------------------------------------------
def compute_ndcg_and_property_gain(B: int) -> list[dict]:
    print(f'[2/4] Computing Fig 1c NDCG@96 + Fig 4a Property Gain (incl. Oracle) + Picks (%) +/- SD (B={B})...', flush=True)
    rows: list[dict] = []
    fr, _ = load_tsu_test_frame('capped')
    _fr_e3dg = load_frame('tsuboyama_capped_test', include_overlapped_esm3dg=True)
    if 'esm3dg' in _fr_e3dg.preds:
        fr.preds['esm3dg'] = _fr_e3dg.preds['esm3dg']
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    dg = sp['dG_wt'].to_numpy(float)
    n1 = (sp['n_mut'].to_numpy(int) == 1)
    n2 = (sp['n_mut'].to_numpy(int) == 2)
    grps = sp['group'].astype(str).to_numpy()

    # Prepare deployed & Tobit-linked arrays
    fr.preds['msrp0:dep'] = deployed_arr(fr, 'msrp0:wt', 'msrp0:comb')
    fr.preds['msrp0:dep_lk'] = apply_link(fr.preds['msrp0:dep'], dg)
    fr.preds['msrp0:wt_lk'] = apply_link(fr.preds['msrp0:wt'], dg)
    fr.preds['msrp0:comb_lk'] = apply_link(fr.preds['msrp0:comb'], dg)
    fr.preds['msrp0@0.5:dep'] = deployed_arr(fr, 'msrp0@0.5:wt', 'msrp0@0.5:comb')
    fr.preds['msrp0@0.5:dep_lk'] = apply_link(fr.preds['msrp0@0.5:dep'], dg)
    fr.preds['msrp0@0.5:wt_lk'] = apply_link(fr.preds['msrp0@0.5:wt'], dg)
    fr.preds['msrp0@0.5:comb_lk'] = apply_link(fr.preds['msrp0@0.5:comb'], dg)
    fr.preds['spurs:dep'] = deployed_arr(fr, 'spurs', 'spursm')
    fr.preds['me:dep'] = deployed_arr(fr, 'me1', 'me2')
    fr.preds['tmpnn:dep'] = deployed_arr(fr, 'tmpnn', 'tmpnnd')
    fr.preds['prosst:dep'] = np.atleast_2d(fr.preds['prosst'])

    for mname in ALL_ESM_FAMILY_SI_MODELS:
        loaded = load_model_on_frame(fr, 'tsuboyama_capped_test', mname)
        for sk in ('wt', 'comb', 'dep'):
            if sk in loaded:
                arr = apply_link(loaded[sk], dg) if mname in TOBIT_LINKED_SI_MODELS else loaded[sk]
                fr.preds[f'__si__{mname}:{sk}'] = arr

    def _boot_dom_pair(am: np.ndarray, ad: np.ndarray, seed: int, cname: str, hib: bool = True) -> tuple[float, float, float, int]:
        n_d, ns_m = am.shape
        ns_c = ad.shape[1]
        rng = np.random.default_rng(seed)
        gw = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=B).astype(float) / n_d
        sw_m = seed_weights_for_family(model_family_for_seed_pairing('ESM-MSR'), ns_m, B, base_seed=seed) if ns_m > 1 else None
        sw_c = seed_weights_for_family(model_family_for_seed_pairing(cname), ns_c, B, base_seed=seed) if ns_c > 1 else None
        rm = np.einsum('bd,ds,bs->b', gw, am, sw_m) if sw_m is not None else (gw @ am.mean(axis=1))
        rc = np.einsum('bd,ds,bs->b', gw, ad, sw_c) if sw_c is not None else (gw @ ad.mean(axis=1))
        diff = (rm - rc) if hib else (rc - rm)
        per_s_c = [float(np.nanmean(ad[:, s])) for s in range(ns_c)]
        return float(np.mean(per_s_c)), seed_sd(per_s_c), one_sided_p(diff), int(ns_c)

    def _per_dom_r_rmse(P: np.ndarray, mask_s: np.ndarray) -> tuple[float, float, float, float]:
        P2 = np.atleast_2d(P)
        ns = P2.shape[0]
        r_mat, e_mat = [], []
        for grp in sorted(np.unique(grps[mask_s])):
            mg = mask_s & (grps == grp) & np.isfinite(y) & np.isfinite(P2).all(axis=0)
            if mg.sum() >= MIN_N:
                r_mat.append([safe_pearson(P2[s, mg], y[mg]) for s in range(ns)])
                e_mat.append([safe_rmse(P2[s, mg], y[mg]) for s in range(ns)])
        if not r_mat:
            return np.nan, np.nan, np.nan, np.nan
        Rm = np.asarray(r_mat, dtype=float)
        Em = np.asarray(e_mat, dtype=float)
        ps_r = [float(np.nanmean(Rm[:, s])) for s in range(ns)]
        ps_e = [float(np.nanmean(Em[:, s])) for s in range(ns)]
        return float(np.mean(ps_r)), seed_sd(ps_r), float(np.mean(ps_e)), seed_sd(ps_e)

    # 1. NDCG@96 (Overall, Singles, Doubles) for core models
    ndcg_subsets = [
        ('overall', use, 'msrp0:dep_lk', [
            ('ESM-MSR', 'msrp0:dep_lk'),
            ('ESM-MSR (unlinked)', 'msrp0:dep'),
            ('ESM-MSR σ=0.5', 'msrp0@0.5:dep_lk'),
            ('SPURS', 'spurs:dep'),
            ('MutateEverything', 'me:dep'),
            ('ThermoMPNN', 'tmpnn:dep'),
            ('GeoDDG-3D', 'geoddg'),
            ('Rosetta', 'rosetta'),
            ('ProteinMPNN', 'pmpnn'),
            ('ProSST', 'prosst:dep'),
            (ESM3_SO_NAME, f'__si__{ESM3_SO_NAME}:dep'),
        ]),
        ('singles', use & n1, 'msrp0:wt_lk', [
            ('ESM-MSR', 'msrp0:wt_lk'),
            ('ESM-MSR (unlinked)', 'msrp0:wt'),
            ('ESM-MSR σ=0.5', 'msrp0@0.5:wt_lk'),
            ('SPURS', 'spurs'),
            ('MutateEverything', 'me1'),
            ('ThermoMPNN', 'tmpnn'),
            ('GeoDDG-3D', 'geoddg'),
            ('Rosetta', 'rosetta'),
            ('ProteinMPNN', 'pmpnn'),
            ('ProSST', 'prosst'),
            (ESM3_SO_NAME, f'__si__{ESM3_SO_NAME}:wt'),
        ]),
        ('doubles', use & n2, 'msrp0:comb_lk', [
            ('ESM-MSR', 'msrp0:comb_lk'),
            ('ESM-MSR (unlinked)', 'msrp0:comb'),
            ('ESM-MSR σ=0.5', 'msrp0@0.5:comb_lk'),
            ('SPURS', 'spursm'),
            ('MutateEverything', 'me2'),
            ('ThermoMPNN', 'tmpnnd'),
            ('GeoDDG-3D', 'geoddg'),
            ('Rosetta', 'rosetta'),
            ('ProteinMPNN', 'pmpnn'),
            ('ProSST', 'prosst'),
            (ESM3_SO_NAME, f'__si__{ESM3_SO_NAME}:comb'),
        ]),
    ]
    for idx_s, (sub_tag, mask_s, msr_k, cands) in enumerate(ndcg_subsets):
        if 'unistab' in fr.preds:
            cands = cands + [('UniStab', 'unistab')]
        df_m = per_library(fr, msr_k, mask_s, ndcg96_rectified, MIN_N)
        n_var_s = int((mask_s & np.isfinite(y)).sum())
        for c_idx, (cname, ckey) in enumerate(cands):
            if ckey not in fr.preds:
                continue
            df_d = per_library(fr, ckey, mask_s, ndcg96_rectified, MIN_N)
            common = sorted(set(df_m.index) & set(df_d.index))
            am = df_m.reindex(common).to_numpy(float)
            ad = df_d.reindex(common).to_numpy(float)
            val_c, sd_c, p_v, ns_c = _boot_dom_pair(am, ad, seed=2100 + idx_s * 30 + c_idx, cname=cname)
            if cname == 'ESM-MSR':
                p_v = np.nan
            pr_m, pr_sd, rm_m, rm_sd = _per_dom_r_rmse(fr.preds[ckey], mask_s)
            rows.append(_row(
                'ndcg96_s6a', 'MegaScale_capped_test', 'tsu_capped_test', f'ndcg96_rectified_{sub_tag}', cname,
                n_seeds=ns_c, value=val_c, value_sd=sd_c,
                pearson_r=pr_m, pearson_r_sd=pr_sd, rmse=rm_m, rmse_sd=rm_sd,
                p_one_sided=p_v, B=B, n_units=len(common), n_variants=n_var_s,
            ))

    # 2. Fig 4a Property Gain @ k=96 (incl. Oracle) AND Picks (%) +/- SD for ALL models
    feat = p09._load_tsu_features(sp['id'].tolist())
    asa = feat['rel_ASA'].to_numpy()
    dh = feat['d_hydrophobicity'].to_numpy()
    single = use & n1
    pool = single & np.isfinite(asa) & np.isfinite(dh)
    cat = np.nan_to_num(np.asarray(2 * (dh > 0) + (asa > 0.5), float)).astype(int)
    libs = sorted(np.unique(grps[single]))
    dom_idx = [d for d in (np.flatnonzero(pool & (grps == lib)) for lib in libs) if len(d)]
    n_dom = len(dom_idx)
    n_pool = int(pool.sum())

    pg_specs: list[dict] = [
        {'name': 'ESM-MSR', 'key': 'msrp0:wt_lk'},
        {'name': 'ESM-MSR (unlinked)', 'key': 'msrp0:wt'},
        {'name': MSR_DUAL_ALWAYS_NAME, 'key': 'msrp0:comb_lk'},
        {'name': 'ESM-MSR σ=0.5', 'key': 'msrp0@0.5:wt_lk'},
        {'name': 'SPURS', 'key': 'spurs'},
        {'name': 'MutateEverything', 'key': 'me1'},
        {'name': 'ThermoMPNN', 'key': 'tmpnn'},
        {'name': 'GeoDDG-3D', 'key': 'geoddg'},
        {'name': 'Rosetta', 'key': 'rosetta'},
        {'name': 'ProteinMPNN', 'key': 'pmpnn'},
        {'name': 'ProSST', 'key': 'prosst'},
    ]
    for cname, k in (
        ('UniStab', 'unistab'),
        ('DDGemb', 'ddgemb'),
        ('ESMtherm', 'esmtherm'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
    ):
        if k in fr.preds:
            pg_specs.append({'name': cname, 'key': k})
    for mname in ALL_ESM_FAMILY_SI_MODELS:
        k = f'__si__{mname}:wt'
        if k in fr.preds:
            pg_specs.append({'name': mname, 'key': k})
    if 'esm3dg' in fr.preds:
        pg_specs.append({'name': 'ESM3ΔG', 'key': 'esm3dg'})

    st_pg = p09._model_cat_stats(fr, pg_specs, y, cat, len(p09.ASA_HYDRO_LABELS), dom_idx, 96, positive_only=False)
    G_wt = st_pg['ESM-MSR'][0]  # (3, n_dom, 4)

    all_pg_models = [('Oracle (top 96 per domain)', 'Top 96 per Domain')] + [(spc['name'], spc['name']) for spc in pg_specs]
    for sp_i, (disp_name, src_key) in enumerate(all_pg_models):
        G_c, N_c = st_pg[src_key]  # (ns, n_dom, 4)
        ns_c = int(G_c.shape[0])
        # Picks (%) per seed matching p09_screening.py lines 1006-1008
        mean_n_per_s = N_c.mean(axis=1)  # (ns, 4)
        pct_per_s = 100.0 * mean_n_per_s / np.maximum(mean_n_per_s.sum(axis=1, keepdims=True), 1e-12)  # (ns, 4)

        for c_i, c_lbl in list(enumerate(p09.ASA_HYDRO_LABELS)) + [(-1, 'Total rectified gain @ k=96 (sum over 4 quadrants)')]:
            am = (G_wt.sum(axis=2) if c_i == -1 else G_wt[:, :, c_i]).T
            ad = (G_c.sum(axis=2) if c_i == -1 else G_c[:, :, c_i]).T
            val_c, sd_c, p_v, _ = _boot_dom_pair(am, ad, seed=2200 + sp_i * 10 + c_i + 2, cname=disp_name)
            if disp_name in ('ESM-MSR', 'Oracle (top 96 per domain)'):
                p_v = np.nan
            ex_d = {}
            if c_i >= 0:
                pk_m = float(np.mean(pct_per_s[:, c_i]))
                pk_sd = seed_sd(pct_per_s[:, c_i])
                ex_d = {'picks_pct': pk_m, 'picks_pct_sd': pk_sd}
                rows.append(_row(
                    'property_picks_s6a', 'MegaScale_capped_test_singles_k96', 'tsu_capped_test',
                    c_lbl, disp_name,
                    n_seeds=ns_c, value=pk_m, value_sd=pk_sd,
                    p_one_sided=np.nan, B=B, n_units=n_dom, n_variants=n_pool,
                ))
            rows.append(_row(
                'property_gain_s6a', 'MegaScale_capped_test_singles_k96', 'tsu_capped_test',
                c_lbl, disp_name,
                n_seeds=ns_c, value=val_c, value_sd=sd_c,
                p_one_sided=p_v, B=B, n_units=n_dom, n_variants=n_pool, extra=ex_d or None,
            ))
    return rows


# --------------------------------------------------------------------------------------
# 3. Fig 4b, 4c, 4d Practical Library Screening (Core Models + Random + Oracle)
# --------------------------------------------------------------------------------------
def compute_screening_core(B: int) -> list[dict]:
    print(f'[3/4] Computing Fig 4b/c/d core screening seed SDs (+ Random/Oracle & r/RMSE SDs, B={B})...', flush=True)
    rows: list[dict] = []

    def _run_screen_bench(
        bm_key: str,
        ds_key: str,
        fr_s: Frame,
        keep_mask: np.ndarray,
        tau: float,
        ks_list: list[int],
        metrics_spec: list[tuple[str, str, bool]],
        unit_name: str,
        has_rmse: bool,
        seed_base: int,
        msr_key: str,
        cand_keys: list[tuple[str, str]],
        collapse_map: dict[str, str] | None = None,
        include_oracle: bool = True,
    ) -> list[dict]:
        sp_s = fr_s.spine
        wt_p = np.atleast_2d(fr_s.preds[msr_key])
        out_r: list[dict] = []

        # Collect Random & Oracle baselines once from wt_p valid mask
        base_ok = sp_s['use'].to_numpy(bool) & keep_mask & np.isfinite(wt_p).all(axis=0)
        y_base = sp_s['y'].to_numpy(float)[base_ok]
        g_base = sp_s['group'].to_numpy()[base_ok]

        def _collapse_mat(mat: np.ndarray, g_list: list[str]) -> np.ndarray:
            if collapse_map is None or not g_list:
                return mat
            u_order: list[str] = []
            u_idx: dict[str, list[int]] = {}
            for gi, gn in enumerate(g_list):
                u = collapse_map.get(str(gn), str(gn))
                if u not in u_idx:
                    u_order.append(u)
                    u_idx[u] = []
                u_idx[u].append(gi)
            return np.vstack([np.nanmean(mat[u_idx[u]], axis=0) for u in u_order])

        ks_curve = (1, 3, 5, 10, 20, 50, 100)
        ks_all = sorted(set(ks_list) | set(ks_curve))
        print(f'  [{bm_key}] {len(cand_keys)} candidates...', flush=True)
        for c_idx, (cname, ckey) in enumerate(cand_keys):
            if ckey not in fr_s.preds:
                continue
            cb_p = np.atleast_2d(fr_s.preds[ckey])
            ok = sp_s['use'].to_numpy(bool) & keep_mask & np.isfinite(wt_p).all(axis=0) & np.isfinite(cb_p).all(axis=0)
            if ok.sum() < MIN_N:
                continue
            y_ok = sp_s['y'].to_numpy(float)[ok]
            g_ok = sp_s['group'].to_numpy()[ok]
            y_corr = (-y_ok) if bm_key.startswith('Figure4d_PGym') else y_ok
            ns_c = cb_p.shape[0]
            order_g = np.argsort(g_ok, kind='stable')
            g_sorted = g_ok[order_g]
            y_sorted = y_corr[order_g]
            cb_sorted = cb_p[:, ok][:, order_g]
            cuts_g = np.r_[0, np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1, len(g_sorted)]
            r_mat, rm_mat = [], []
            for a_g, b_g in zip(cuts_g[:-1], cuts_g[1:]):
                if (b_g - a_g) >= MIN_N:
                    ys_g = y_sorted[a_g:b_g]
                    r_mat.append([safe_pearson(cb_sorted[s, a_g:b_g], ys_g) for s in range(ns_c)])
                    if has_rmse:
                        rm_mat.append([safe_rmse(cb_sorted[s, a_g:b_g], ys_g) for s in range(ns_c)])
            if r_mat:
                Rm = np.asarray(r_mat, dtype=float)
                ps_r = [float(np.nanmean(Rm[:, s])) for s in range(ns_c)]
                pr_m, pr_sd = float(np.mean(ps_r)), seed_sd(ps_r)
            else:
                pr_m, pr_sd = np.nan, np.nan
            if has_rmse and rm_mat:
                Em = np.asarray(rm_mat, dtype=float)
                ps_e = [float(np.nanmean(Em[:, s])) for s in range(ns_c)]
                rm_m, rm_sd = float(np.mean(ps_e)), seed_sd(ps_e)
            else:
                rm_m, rm_sd = np.nan, np.nan

            cache_curve: dict[str, dict[int, tuple[list[str], np.ndarray, np.ndarray, np.ndarray | None]]] = {
                met_lbl: {} for _, met_lbl, _ in metrics_spec
            }
            for K in ks_all:
                tabs_wt = [scr_core.per_protein_table(g_ok, wt_p[s, ok], y_ok, K, tau, compute_random=False).set_index('group') for s in range(wt_p.shape[0])]
                tabs_cb = [scr_core.per_protein_table(g_ok, cb_p[s, ok], y_ok, K, tau, compute_random=(s == 0)).set_index('group') for s in range(ns_c)]
                g_comm = sorted(set.intersection(*(set(t.index) for t in tabs_wt + tabs_cb)))
                hits_wt = tabs_wt[0].reindex(g_comm)['hits'].to_numpy(float) if g_comm else np.array([], dtype=float)
                for col_k, met_lbl, hib in metrics_spec:
                    rand_col = f'rand_{col_k}'
                    am = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_wt])
                    ad = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_cb])
                    ar = tabs_cb[0].reindex(g_comm)[rand_col].to_numpy(float)[:, None] if rand_col in tabs_cb[0].columns else None
                    fin = np.isfinite(am).all(axis=1) & np.isfinite(ad).all(axis=1)
                    if ar is not None:
                        fin &= np.isfinite(ar[:, 0])
                    if col_k == 'rec':
                        fin &= (hits_wt > 0)
                    g_fin = [g for g, v in zip(g_comm, fin) if v]
                    am_u = _collapse_mat(am[fin], g_fin)
                    ad_u = _collapse_mat(ad[fin], g_fin)
                    ar_u = _collapse_mat(ar[fin], g_fin) if ar is not None else None
                    if collapse_map is not None and g_fin:
                        u_ids: list[str] = []
                        seen_u: set[str] = set()
                        for gn in g_fin:
                            u = collapse_map.get(str(gn), str(gn))
                            if u not in seen_u:
                                seen_u.add(u)
                                u_ids.append(u)
                    else:
                        u_ids = [str(g) for g in g_fin]
                    if K in ks_curve:
                        cache_curve[met_lbl][K] = (u_ids, am_u, ad_u, ar_u)
                    if K not in ks_list or (col_k == 'rec' and K == 1):
                        continue

                    n_u = am_u.shape[0]
                    rng = np.random.default_rng(seed_base + c_idx * 100 + K)
                    gw = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B).astype(float) / n_u
                    sw_m = seed_weights_for_family(model_family_for_seed_pairing('ESM-MSR'), am_u.shape[1], B, base_seed=seed_base + K) if am_u.shape[1] > 1 else None
                    sw_c = seed_weights_for_family(model_family_for_seed_pairing(cname), ad_u.shape[1], B, base_seed=seed_base + K) if ad_u.shape[1] > 1 else None
                    rm_rep = np.einsum('bd,ds,bs->b', gw, am_u, sw_m) if sw_m is not None else (gw @ am_u.mean(axis=1))
                    rc_rep = np.einsum('bd,ds,bs->b', gw, ad_u, sw_c) if sw_c is not None else (gw @ ad_u.mean(axis=1))
                    diff_msr = (rm_rep - rc_rep) if hib else (rc_rep - rm_rep)
                    p_vs_msr = np.nan if cname == 'ESM-MSR' else one_sided_p(diff_msr)
                    if ar_u is not None:
                        rr_rep = gw @ ar_u[:, 0]
                        diff_rand = (rc_rep - rr_rep) if hib else (rr_rep - rc_rep)
                        p_vs_rand = one_sided_p(diff_rand)
                    else:
                        p_vs_rand = np.nan
                    ps_v = [float(np.nanmean(ad_u[:, s])) for s in range(ad_u.shape[1])]
                    out_r.append(_row(
                        'screening_s6b', bm_key, ds_key, f'{met_lbl}@K={K}', cname,
                        n_seeds=ad_u.shape[1],
                        value=float(np.mean(ps_v)), value_sd=seed_sd(ps_v),
                        pearson_r=pr_m, pearson_r_sd=pr_sd, rmse=rm_m, rmse_sd=rm_sd,
                        p_one_sided=p_vs_msr, p_extra=p_vs_rand, B=B,
                        n_units=n_u, n_variants=int(ok.sum()),
                        extra={'unit': unit_name},
                    ))
            for col_k, met_lbl, hib in metrics_spec:
                if not all(K in cache_curve[met_lbl] for K in ks_curve):
                    continue
                common_u = sorted(set.intersection(*(set(cache_curve[met_lbl][K][0]) for K in ks_curve)))
                if len(common_u) < 2:
                    continue
                am_7 = np.mean([
                    cache_curve[met_lbl][K][1][[cache_curve[met_lbl][K][0].index(u) for u in common_u]]
                    for K in ks_curve
                ], axis=0)
                ad_7 = np.mean([
                    cache_curve[met_lbl][K][2][[cache_curve[met_lbl][K][0].index(u) for u in common_u]]
                    for K in ks_curve
                ], axis=0)
                has_ar = all(cache_curve[met_lbl][K][3] is not None for K in ks_curve)
                ar_7 = np.mean([
                    cache_curve[met_lbl][K][3][[cache_curve[met_lbl][K][0].index(u) for u in common_u]]
                    for K in ks_curve
                ], axis=0) if has_ar else None
                n_u = am_7.shape[0]
                rng = np.random.default_rng(seed_base + c_idx * 100 + 777)
                gw = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B).astype(float) / n_u
                sw_m = seed_weights_for_family(model_family_for_seed_pairing('ESM-MSR'), am_7.shape[1], B, base_seed=seed_base + 777) if am_7.shape[1] > 1 else None
                sw_c = seed_weights_for_family(model_family_for_seed_pairing(cname), ad_7.shape[1], B, base_seed=seed_base + 777) if ad_7.shape[1] > 1 else None
                rm_rep = np.einsum('bd,ds,bs->b', gw, am_7, sw_m) if sw_m is not None else (gw @ am_7.mean(axis=1))
                rc_rep = np.einsum('bd,ds,bs->b', gw, ad_7, sw_c) if sw_c is not None else (gw @ ad_7.mean(axis=1))
                diff_msr = (rm_rep - rc_rep) if hib else (rc_rep - rm_rep)
                p_vs_msr = np.nan if cname == 'ESM-MSR' else one_sided_p(diff_msr)
                if ar_7 is not None:
                    rr_rep = gw @ ar_7[:, 0]
                    diff_rand = (rc_rep - rr_rep) if hib else (rr_rep - rc_rep)
                    p_vs_rand = one_sided_p(diff_rand)
                else:
                    p_vs_rand = np.nan
                ps_v = [float(np.nanmean(ad_7[:, s])) for s in range(ad_7.shape[1])]
                out_r.append(_row(
                    'screening_s6b', bm_key, ds_key, f'{met_lbl}@mean_7_budgets', cname,
                    n_seeds=ad_7.shape[1],
                    value=float(np.mean(ps_v)), value_sd=seed_sd(ps_v),
                    pearson_r=pr_m, pearson_r_sd=pr_sd, rmse=rm_m, rmse_sd=rm_sd,
                    p_one_sided=p_vs_msr, p_extra=p_vs_rand, B=B,
                    n_units=n_u, n_variants=int(ok.sum()),
                    extra={'unit': unit_name},
                ))

        # Emit Random (analytical) and Oracle (best in domain) reference rows once per K/metric + 7-budget mean
        ref_cache: dict[tuple[str, str], dict[int, tuple[list[str], np.ndarray]]] = {}
        for K in ks_all:
            tab_ref = scr_core.per_protein_table(g_base, wt_p[0, base_ok], y_base, K, tau).set_index('group')
            g_all = sorted(tab_ref.index)
            hits_ref = tab_ref.reindex(g_all)['hits'].to_numpy(float) if g_all else np.array([], dtype=float)
            for col_k, met_lbl, _hib in metrics_spec:
                for ref_lbl, ref_col in (('Random selection', f'rand_{col_k}'), ('Oracle (best in domain)', f'oracle_{col_k}')):
                    if ref_lbl.startswith('Oracle') and not include_oracle:
                        continue
                    if ref_col not in tab_ref.columns:
                        continue
                    vals = tab_ref.reindex(g_all)[ref_col].to_numpy(float)[:, None]
                    fin = np.isfinite(vals[:, 0])
                    if col_k == 'rec':
                        fin &= (hits_ref > 0)
                    g_fin = [g for g, v in zip(g_all, fin) if v]
                    vu = _collapse_mat(vals[fin], g_fin)
                    if collapse_map is not None and g_fin:
                        u_ids_r: list[str] = []
                        seen_ur: set[str] = set()
                        for gn in g_fin:
                            u = collapse_map.get(str(gn), str(gn))
                            if u not in seen_ur:
                                seen_ur.add(u)
                                u_ids_r.append(u)
                    else:
                        u_ids_r = [str(g) for g in g_fin]
                    if K in ks_curve:
                        ref_cache.setdefault((met_lbl, ref_lbl), {})[K] = (u_ids_r, vu)
                    if K not in ks_list or (col_k == 'rec' and K == 1):
                        continue
                    out_r.append(_row(
                        'screening_s6b', bm_key, ds_key, f'{met_lbl}@K={K}', ref_lbl,
                        n_seeds=1, value=float(np.nanmean(vu[:, 0])), value_sd=np.nan,
                        p_one_sided=np.nan, p_extra=np.nan, B=B,
                        n_units=vu.shape[0], n_variants=int(base_ok.sum()),
                    ))
        for (met_lbl, ref_lbl), kmap in ref_cache.items():
            if not all(K in kmap for K in ks_curve):
                continue
            common_u = sorted(set.intersection(*(set(kmap[K][0]) for K in ks_curve)))
            if len(common_u) < 2:
                continue
            vu_7 = np.mean([
                kmap[K][1][[kmap[K][0].index(u) for u in common_u]]
                for K in ks_curve
            ], axis=0)
            out_r.append(_row(
                'screening_s6b', bm_key, ds_key, f'{met_lbl}@mean_7_budgets', ref_lbl,
                n_seeds=1, value=float(np.nanmean(vu_7[:, 0])), value_sd=np.nan,
                p_one_sided=np.nan, p_extra=np.nan, B=B,
                n_units=vu_7.shape[0], n_variants=int(base_ok.sum()),
            ))
        return out_r

    # 3a. MegaScale Singles (no-Cys)
    fr_ts, _ = load_tsu_test_frame('capped')
    _fr_ts_e3dg = load_frame('tsuboyama_capped_test', include_overlapped_esm3dg=True)
    if 'esm3dg' in _fr_ts_e3dg.preds:
        fr_ts.preds['esm3dg'] = _fr_ts_e3dg.preds['esm3dg']
    sp_ts = fr_ts.spine
    dg_ts = sp_ts['dG_wt'].to_numpy(float)
    n1_ts = (sp_ts['n_mut'].to_numpy(int) == 1)
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp_ts['mut']], dtype=bool)
    fr_ts.preds['msrp0:wt_lk'] = apply_link(fr_ts.preds['msrp0:wt'], dg_ts)
    fr_ts.preds['msrp0@0.5:wt_lk'] = apply_link(fr_ts.preds['msrp0@0.5:wt'], dg_ts)
    e3_ts = load_model_on_frame(fr_ts, 'tsuboyama_capped_test', ESM3_SO_NAME)
    fr_ts.preds['__e3_so__'] = e3_ts['wt']
    mega_core = [
        ('ESM-MSR', 'msrp0:wt_lk'),
        ('ESM-MSR (unlinked)', 'msrp0:wt'),
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt_lk'),
        ('SPURS', 'spurs'),
        ('MutateEverything', 'me1'),
        ('ThermoMPNN', 'tmpnn'),
        ('GeoDDG-3D', 'geoddg'),
        ('Rosetta', 'rosetta'),
        ('ProteinMPNN', 'pmpnn'),
        ('ProSST', 'prosst'),
        (ESM3_SO_NAME, '__e3_so__'),
    ]
    if 'unistab' in fr_ts.preds:
        mega_core.append(('UniStab', 'unistab'))
    if 'esm3dg' in fr_ts.preds:
        mega_core.append(('ESM3ΔG', 'esm3dg'))
    rows.extend(_run_screen_bench(
        'Figure4b_MegaScale_singles_nocys', 'tsu_capped_test', fr_ts, n1_ts & (~to_cys), 0.5,
        [1, 10, 50], [('hit', 'hit_rate_gt_0.5', True), ('rec', 'P_at_least_one_hit', True)],
        'domain_cluster_x_seed', True, 3100, 'msrp0:wt_lk', mega_core,
    ))

    # 3b. Domainome Held-Out (436 domains)
    fr_dom = load_frame('domainome')
    e3_dom = load_model_on_frame(fr_dom, 'domainome', ESM3_SO_NAME)
    fr_dom.preds['__e3_so__'] = e3_dom['wt']
    hom_dom = heldout_excluded('domainome')
    keep_d = (~fr_dom.spine['group'].astype(str).isin(hom_dom).to_numpy()) & (fr_dom.spine['n_mut'].to_numpy(int) == 1)
    dom_core = [
        ('ESM-MSR', 'msrp0:wt'),
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt'),
        ('SPURS', 'spurs'),
        ('MutateEverything', 'me1'),
        ('ThermoMPNN', 'tmpnn'),
        ('GeoDDG-3D', 'geoddg'),
        ('ESM3ΔG', 'esm3dg'),
        ('Rosetta', 'rosetta'),
        ('ProteinMPNN', 'pmpnn'),
        ('ProSST', 'prosst'),
        (ESM3_SO_NAME, '__e3_so__'),
    ]
    if 'unistab' in fr_dom.preds:
        dom_core.append(('UniStab', 'unistab'))
    rows.extend(_run_screen_bench(
        'Figure4c_Domainome_heldout_singles', 'domainome_heldout', fr_dom, keep_d, 0.0,
        [1, 10, 50], [('hit', 'hit_rate_gt_WT', True), ('rec', 'P_at_least_one_hit', True)],
        'domain_cluster_x_seed', True, 3200, 'msrp0:wt', dom_core,
    ))

    # 3c/d. ProteinGym Activity (38 assays & 16 enzymes)
    pg_fr, pg_info = p09.load_pg_activity_assays()
    pg_ref_up = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)['uniprot'].astype(str).to_dict()
    pg_core = [
        ('ESM-MSR', 'msrp0:wt'),
        ('ESM-MSR σ=0.5', 'msrp0@0.5:wt'),
        ('SPURS', 'spurs'),
        ('MutateEverything', 'me1'),
        ('ThermoMPNN', 'tmpnn'),
        ('ESM3ΔG', 'esm3dg'),
        ('Rosetta', 'rosetta'),
        ('ProteinMPNN', 'pmpnn'),
        ('ProSST', 'prosst'),
        (ESM3_SO_NAME, 'msrrel@0:wt'),
    ]
    if 'geoddg' in pg_fr.preds:
        pg_core.append(('GeoDDG-3D', 'geoddg'))
    for set_tag, gs, sb in (
        ('Figure4d_PGym_Activity_all_38', set(pg_info.index), 3300),
        ('Figure4d_PGym_Activity_enzymes_16', p09.PG_ENZYME, 3400),
    ):
        g_list = [d for d in pg_info.index if d in gs]
        lf = p09._label_frame(pg_fr, g_list, 'z_sd', -1, 'use_wt')
        rows.extend(_run_screen_bench(
            set_tag, 'proteingym_heldout', lf, np.ones(len(lf.spine), dtype=bool), 0.5,
            [1, 10, 20, 50, 100], [('hit', 'harm_rate_lt_WT_minus_0.5SD', False)],
            'uniprot_x_seed', False, sb, 'msrp0:wt', pg_core, collapse_map=pg_ref_up,
            include_oracle=False,
        ))
    return rows


# --------------------------------------------------------------------------------------
# 4. Fig 3c: ProteinGym Sigma-Sweep (0.25, 0.5, 0.75, 1.0 vs ESM3-small-open indep. ZS)
# --------------------------------------------------------------------------------------
def compute_pgym_sigma_sweep(B: int) -> list[dict]:
    print(f'[4/4] Computing Fig 3c ProteinGym sigma-sweep (r +/- SD, rho +/- SD, Holm p vs ESM3-small-open, B={B})...', flush=True)
    from msr_analysis import proteingym as pg_mod

    sig_df, per_seed_sig = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)
    assays = list(sig_df['assay'])
    cats_ser = pd.Series(sig_df['category'].to_numpy(str), index=assays)
    ups_ser = pd.Series(sig_df['uniprot'].to_numpy(str), index=assays)
    has_mm_map = dict(zip(sig_df['assay'], sig_df['has_multi'].astype(bool)))
    n_var_by_cat = {c: int(sig_df.loc[sig_df['category'] == c, 'n'].sum()) for c in PG_CATEGORIES}
    n_var_total = int(sig_df['n'].sum())

    # Baseline: independent-masked true ZS ESM3-small-open (Rule 2!)
    zs_rho_df, zs_pr_df, _ = load_pgym_per_assay_seeds(ESM3_SO_NAME, assays)
    zs_rho_s = zs_rho_df.iloc[:, 0]
    zs_pr_s = zs_pr_df.iloc[:, 0]

    sigmas = (0.25, 0.5, 0.75, 1.0)
    # Compute exact per-seed Pearson r (176, 3) for each sigma using deployed readout
    pr_by_sigma: dict[float, pd.DataFrame] = {}
    rho_by_sigma: dict[float, pd.DataFrame] = {}
    for sg in sigmas:
        rho_by_sigma[sg] = per_seed_sig[('deployed', sg)].reindex(assays)
        M_r = np.full((len(assays), 3), np.nan, dtype=float)
        for a_i, dms in enumerate(assays):
            is_mm = has_mm_map.get(dms, False)
            for s_i, sd in enumerate((1, 2, 3)):
                p_c = pg_mod._comb_csv_path('FINAL_p0', sd, dms, sigma=sg) if is_mm else None
                if p_c is not None and p_c.exists():
                    hdr = set(pd.read_csv(p_c, nrows=0).columns)
                    col = 'combined_pred' if 'combined_pred' in hdr else 'wt_lora_pred'
                    d = pd.read_csv(p_c, usecols=[col, 'DMS_score'])
                    M_r[a_i, s_i] = safe_pearson(d[col].to_numpy(float), d['DMS_score'].to_numpy(float))
                else:
                    p_w = pg_mod._wt_csv_path('FINAL_p0', sd, dms, sigma=sg, include_fallback_small=True)
                    if p_w is not None and p_w.exists():
                        d = pd.read_csv(p_w, usecols=['wt_lora_pred', 'DMS_score'])
                        M_r[a_i, s_i] = safe_pearson(d['wt_lora_pred'].to_numpy(float), d['DMS_score'].to_numpy(float))
        pr_by_sigma[sg] = pd.DataFrame(M_r, index=assays, columns=['s1', 's2', 's3'])

    # Build UniProt-grouped units per category for paired (UniProt x seed) bootstrap
    rng = np.random.default_rng(303)
    cat_units: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
    for c in PG_CATEGORIES:
        idx_c = np.flatnonzero((cats_ser == c).to_numpy())
        u_vals = ups_ser.to_numpy()[idx_c]
        uniq_u = sorted(set(u_vals))
        u_groups = [idx_c[u_vals == u] for u in uniq_u]
        picks = rng.integers(0, len(uniq_u), size=(B, len(uniq_u)))
        cat_units[c] = (u_groups, picks)

    sw3 = seed_weights_for_family(model_family_for_seed_pairing('ESM-MSR'), 3, B, base_seed=3030)

    def _unit_draws_cat(arr_2d: np.ndarray, c: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (per_seed_cat_mean (ns,), boot_draws (B,)) for category c."""
        u_groups, picks = cat_units[c]
        ns = arr_2d.shape[1]
        u_mat = np.vstack([np.nanmean(arr_2d[ug], axis=0) for ug in u_groups])  # (n_u, ns)
        per_s = np.nanmean(u_mat, axis=0)
        if ns > 1:
            fin = np.isfinite(u_mat)
            num = np.einsum('bs,us->bu', sw3[:, :ns], np.where(fin, u_mat, 0.0))
            den = np.einsum('bs,us->bu', sw3[:, :ns], fin.astype(float))
            u_draw = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        else:
            u_draw = np.broadcast_to(u_mat[:, 0][None, :], (B, len(u_groups)))
        boot_m = np.nanmean(np.take_along_axis(u_draw, picks, axis=1), axis=1)
        return per_s, boot_m

    zs_arr = zs_rho_s.to_numpy(float)[:, None]
    zs_boot_cat: dict[str, np.ndarray] = {}
    zs_pt_cat: dict[str, float] = {}
    zs_pr_means = pgym_category_means(zs_pr_s, cats_ser, uniprots=ups_ser)
    rows: list[dict] = []

    for c in PG_CATEGORIES:
        ps_z, bm_z = _unit_draws_cat(zs_arr, c)
        zs_pt_cat[c] = float(ps_z[0])
        zs_boot_cat[c] = bm_z
        rows.append(_row(
            'pgym_sigma_sweep', 'ProteinGym_heldout_by_category', 'proteingym', c, ESM3_SO_NAME,
            n_seeds=1, value=zs_pt_cat[c], value_sd=np.nan,
            pearson_r=float(zs_pr_means[c]), pearson_r_sd=np.nan,
            p_one_sided=np.nan, p_extra=np.nan, B=B,
            n_units=len(cat_units[c][0]), n_variants=n_var_by_cat[c],
            extra={'delta_rho': 0.0, 'baseline': ESM3_SO_NAME},
        ))
    zs_boot_avg = np.mean([zs_boot_cat[c] for c in PG_CATEGORIES], axis=0)
    zs_pt_avg = float(np.mean([zs_pt_cat[c] for c in PG_CATEGORIES]))
    n_u_total = sum(len(cat_units[c][0]) for c in PG_CATEGORIES)
    rows.append(_row(
        'pgym_sigma_sweep', 'ProteinGym_heldout_by_category', 'proteingym', 'PG avg', ESM3_SO_NAME,
        n_seeds=1, value=zs_pt_avg, value_sd=np.nan,
        pearson_r=float(zs_pr_means['PG avg']), pearson_r_sd=np.nan,
        p_one_sided=np.nan, p_extra=np.nan, B=B,
        n_units=n_u_total, n_variants=n_var_total,
        extra={'delta_rho': 0.0, 'baseline': ESM3_SO_NAME},
    ))

    # Each sigma vs ESM3-small-open (indep. ZS)
    sig_boot_cat: dict[tuple[float, str], np.ndarray] = {}
    sig_ps_cat: dict[tuple[float, str], np.ndarray] = {}
    for sg in sigmas:
        lbl = f'ESM-MSR (σ={sg})'
        rho_arr = rho_by_sigma[sg].to_numpy(float)
        pr_df = pr_by_sigma[sg]
        per_s_pr_by_c = {
            c: [float(pgym_category_means(pr_df.iloc[:, s], cats_ser, uniprots=ups_ser)[c]) for s in range(pr_df.shape[1])]
            for c in list(PG_CATEGORIES) + ['PG avg']
        }

        cat_recs = []
        for c in PG_CATEGORIES:
            ps_s, bm_s = _unit_draws_cat(rho_arr, c)
            sig_ps_cat[(sg, c)] = ps_s
            sig_boot_cat[(sg, c)] = bm_s
            delta_reps = bm_s - zs_boot_cat[c]
            delta_per_s = ps_s - zs_pt_cat[c]
            p_1s = one_sided_p(delta_reps)
            p_2s = two_sided_p(delta_reps)
            cat_recs.append({
                'cat': c, 'ps_s': ps_s, 'delta_per_s': delta_per_s, 'delta_reps': delta_reps,
                'p_1s': p_1s, 'p_2s': p_2s,
                'pr_m': float(np.mean(per_s_pr_by_c[c])), 'pr_sd': seed_sd(per_s_pr_by_c[c]),
                'n_units': len(cat_units[c][0]), 'n_variants': n_var_by_cat[c],
            })

        p2s_holm = holm([r['p_2s'] for r in cat_recs])
        p1s_holm = holm([r['p_1s'] for r in cat_recs])
        for rec, h2, h1 in zip(cat_recs, p2s_holm, p1s_holm):
            c = rec['cat']
            dr = rec['delta_reps']
            rows.append(_row(
                'pgym_sigma_sweep', 'ProteinGym_heldout_by_category', 'proteingym', c, lbl,
                n_seeds=len(rec['ps_s']),
                value=float(np.mean(rec['ps_s'])), value_sd=seed_sd(rec['ps_s']),
                pearson_r=rec['pr_m'], pearson_r_sd=rec['pr_sd'],
                p_one_sided=rec['p_2s'], p_extra=float(h2), B=B,
                n_units=rec['n_units'], n_variants=rec['n_variants'],
                extra={
                    'sigma': sg, 'baseline': ESM3_SO_NAME,
                    'rho_baseline': zs_pt_cat[c], 'r_baseline': float(zs_pr_means[c]),
                    'delta_rho': float(np.mean(rec['delta_per_s'])),
                    'delta_rho_sd': seed_sd(rec['delta_per_s']),
                    'ci95_lo': float(np.quantile(dr, 0.025)),
                    'ci95_hi': float(np.quantile(dr, 0.975)),
                    'p_one_sided_vs_zs': rec['p_1s'],
                    'p_one_sided_holm_vs_zs': float(h1),
                    'p_two_sided_vs_zs': rec['p_2s'],
                    'p_two_sided_holm_vs_zs': float(h2),
                },
            ))

        # Macro average (PG avg, m=1)
        ps_avg = np.mean([sig_ps_cat[(sg, c)] for c in PG_CATEGORIES], axis=0)
        bm_avg = np.mean([sig_boot_cat[(sg, c)] for c in PG_CATEGORIES], axis=0)
        dr_avg = bm_avg - zs_boot_avg
        d_ps_avg = ps_avg - zs_pt_avg
        p_1s_a = one_sided_p(dr_avg)
        p_2s_a = two_sided_p(dr_avg)
        rows.append(_row(
            'pgym_sigma_sweep', 'ProteinGym_heldout_by_category', 'proteingym', 'PG avg', lbl,
            n_seeds=len(ps_avg),
            value=float(np.mean(ps_avg)), value_sd=seed_sd(ps_avg),
            pearson_r=float(np.mean(per_s_pr_by_c['PG avg'])), pearson_r_sd=seed_sd(per_s_pr_by_c['PG avg']),
            p_one_sided=p_2s_a, p_extra=p_2s_a, B=B,
            n_units=n_u_total, n_variants=n_var_total,
            extra={
                'sigma': sg, 'baseline': ESM3_SO_NAME,
                'rho_baseline': zs_pt_avg, 'r_baseline': float(zs_pr_means['PG avg']),
                'delta_rho': float(np.mean(d_ps_avg)),
                'delta_rho_sd': seed_sd(d_ps_avg),
                'ci95_lo': float(np.quantile(dr_avg, 0.025)),
                'ci95_hi': float(np.quantile(dr_avg, 0.975)),
                'p_one_sided_vs_zs': p_1s_a,
                'p_two_sided_vs_zs': p_2s_a,
            },
        ))

    # Also record sigma=1.0 vs sigma=0.5 paired contrast per category + PG avg
    s10_05_recs = []
    for c in PG_CATEGORIES:
        dr = sig_boot_cat[(1.0, c)] - sig_boot_cat[(0.5, c)]
        dps = sig_ps_cat[(1.0, c)] - sig_ps_cat[(0.5, c)]
        s10_05_recs.append((c, dps, dr, one_sided_p(dr), two_sided_p(dr)))
    h2_10_05 = holm([r[4] for r in s10_05_recs])
    for (c, dps, dr, p1, p2), h2 in zip(s10_05_recs, h2_10_05):
        rows.append(_row(
            'pgym_sigma_sweep_contrast', 'ProteinGym_heldout_by_category', 'proteingym', c,
            'ESM-MSR (σ=1.0) vs ESM-MSR (σ=0.5)',
            n_seeds=len(dps), value=float(np.mean(dps)), value_sd=seed_sd(dps),
            p_one_sided=p2, p_extra=float(h2), B=B,
            n_units=len(cat_units[c][0]), n_variants=n_var_by_cat[c],
            extra={'p_one_sided': p1, 'p_two_sided': p2, 'p_two_sided_holm': float(h2),
                   'ci95_lo': float(np.quantile(dr, 0.025)), 'ci95_hi': float(np.quantile(dr, 0.975))},
        ))
    dr_avg_10_05 = np.mean([sig_boot_cat[(1.0, c)] - sig_boot_cat[(0.5, c)] for c in PG_CATEGORIES], axis=0)
    dps_avg_10_05 = np.mean([sig_ps_cat[(1.0, c)] - sig_ps_cat[(0.5, c)] for c in PG_CATEGORIES], axis=0)
    p1_a = one_sided_p(dr_avg_10_05)
    p2_a = two_sided_p(dr_avg_10_05)
    rows.append(_row(
        'pgym_sigma_sweep_contrast', 'ProteinGym_heldout_by_category', 'proteingym', 'PG avg',
        'ESM-MSR (σ=1.0) vs ESM-MSR (σ=0.5)',
        n_seeds=len(dps_avg_10_05), value=float(np.mean(dps_avg_10_05)), value_sd=seed_sd(dps_avg_10_05),
        p_one_sided=p2_a, p_extra=p2_a, B=B,
        n_units=n_u_total, n_variants=n_var_total,
        extra={'p_one_sided': p1_a, 'p_two_sided': p2_a,
               'ci95_lo': float(np.quantile(dr_avg_10_05, 0.025)), 'ci95_hi': float(np.quantile(dr_avg_10_05, 0.975))},
    ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=B_DEFAULT, help='Bootstrap replicates (default 1000)')
    ap.add_argument(
        '--only', type=str, default='',
        choices=('', 'megascale', 'ndcg_pg', 'screening', 'sigma'),
        help='Optional single section to run and patch into _core_models_seed_sds.csv',
    )
    args = ap.parse_args()
    B = int(args.B)

    sec_map = {
        'megascale': (compute_megascale_core, {'megascale_hr_s2a', 'megascale_hr_s2b', 'megascale_doubles_epi_vs_add', 'megascale_hr_s2d', 'megascale_canonical_s2c'}),
        'ndcg_pg': (compute_ndcg_and_property_gain, {'ndcg96_s6a', 'property_gain_s6a', 'property_picks_s6a'}),
        'screening': (compute_screening_core, {'screening_s6b'}),
        'sigma': (compute_pgym_sigma_sweep, {'pgym_sigma_sweep', 'pgym_sigma_sweep_contrast'}),
    }

    if args.only:
        fn, secs = sec_map[args.only]
        new_rows = fn(B)
        if OUT_CSV.exists():
            df_old = pd.read_csv(OUT_CSV)
            df_out = pd.concat([df_old[~df_old['section'].isin(secs)], pd.DataFrame(new_rows)], ignore_index=True)
        else:
            df_out = pd.DataFrame(new_rows)
        atomic_to_csv(df_out, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} rows ({args.only}) in {OUT_CSV} (total={len(df_out)})', flush=True)
        return

    all_rows: list[dict] = []
    all_rows.extend(compute_megascale_core(B))
    all_rows.extend(compute_ndcg_and_property_gain(B))
    all_rows.extend(compute_screening_core(B))
    all_rows.extend(compute_pgym_sigma_sweep(B))
    df = pd.DataFrame(all_rows)
    atomic_to_csv(df, OUT_CSV, index=False)
    print(f'\nSaved {len(df)} core-model seed SD rows to {OUT_CSV}', flush=True)
    print(df.groupby(['section', 'benchmark'])['model'].nunique().to_string(), flush=True)


if __name__ == '__main__':
    main()

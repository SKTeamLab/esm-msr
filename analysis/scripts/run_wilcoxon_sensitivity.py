#!/usr/bin/env python3
"""Paired Wilcoxon signed-rank sensitivity check across all per-unit main-text benchmarks
(MegaScale Figs. 1b/1c/1d, Held-out external benchmarks Fig. 3b: ProteinGym, Domainome,
MGnify per-WT, Rocklin per-WT, and Screening Figs. 4a/4bcd), compared side-by-side against
the primary hierarchical unit x independent-seed bootstrap p-values.

Outputs:
  - analysis/results/00_supplementary_figs/pvalues/wilcoxon_sensitivity_check.csv
  - analysis/results/00_supplementary_figs/pvalues/wilcoxon_sensitivity_check_annotation.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import screening as scr_core
from msr_analysis.boot import DatasetBoot
from msr_analysis.data import Frame, load_frame
from msr_analysis.external import seed_frame
from msr_analysis.heldout import excluded as heldout_excluded
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.proteingym import PG_CATEGORIES_ALPHA, load_all_models_pgym, pgym_reference
from msr_analysis.stats import bonferroni, holm
from pipelines import p04_mgnify_rocklin as p04
from pipelines import p05_summary_main as p05
from pipelines import p09_screening as p09
from pipelines._tsu_common import (
    BEST_LABEL,
    MIN_N,
    best_other,
    key_for,
    load_tsu_test_frame,
    main_columns,
    ndcg96_rectified,
    pair_columns,
    per_library,
    rho_fn,
)

MAIN_PVAL = results_dir('main_text_figs', create=False) / 'pvalues'
SUPP_PVAL = results_dir('supplementary_figs', create=True) / 'pvalues'
SUPP_PVAL.mkdir(parents=True, exist_ok=True)


def _wilcoxon_pair(v_msr: np.ndarray, v_comp: np.ndarray, higher_is_better: bool = True) -> dict:
    a = np.asarray(v_msr, dtype=float)
    b = np.asarray(v_comp, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a[ok] - b[ok]) * (1.0 if higher_is_better else -1.0)
    n = int(len(d))
    if n < 2:
        return dict(n_units=n, mean_delta=np.nan, median_delta=np.nan, pct_msr_wins=np.nan,
                    w_stat=np.nan, p_one=np.nan, p_two=np.nan)
    nz = d[d != 0.0]
    pct_win = float(100.0 * np.mean(d > 0.0))
    if len(nz) == 0:
        return dict(n_units=n, mean_delta=0.0, median_delta=0.0, pct_msr_wins=pct_win,
                    w_stat=0.0, p_one=1.0, p_two=1.0)
    # Use exact distribution for small n <= 25 (e.g., doubles n=8 or n=13), asymptotic otherwise
    method = 'exact' if len(nz) <= 25 else 'approx'
    res_one = wilcoxon(nz, alternative='greater', method=method)
    res_two = wilcoxon(nz, alternative='two-sided', method=method)
    return dict(
        n_units=n,
        mean_delta=float(np.mean(d)),
        median_delta=float(np.median(d)),
        pct_msr_wins=pct_win,
        w_stat=float(res_two.statistic),
        p_one=float(res_one.pvalue),
        p_two=float(res_two.pvalue),
    )


def _apply_fwer(rows: list[dict], family_name: str, indices: list[int]) -> None:
    valid = [i for i in indices if np.isfinite(rows[i]['wilcoxon_p_one_sided'])]
    if not valid:
        return
    p1 = [rows[i]['wilcoxon_p_one_sided'] for i in valid]
    p2 = [rows[i]['wilcoxon_p_two_sided'] for i in valid]
    h1, h2 = holm(p1), holm(p2)
    b1, b2 = bonferroni(p1), bonferroni(p2)
    for k, i in enumerate(valid):
        rows[i]['fwer_m'] = len(valid)
        rows[i]['fwer_family'] = family_name
        rows[i]['wilcoxon_p_one_sided_holm'] = float(h1[k])
        rows[i]['wilcoxon_p_two_sided_holm'] = float(h2[k])
        rows[i]['wilcoxon_p_one_sided_bonf'] = float(b1[k])
        rows[i]['wilcoxon_p_two_sided_bonf'] = float(b2[k])


def _load_boot_lookup() -> dict[tuple[str, str, str, str], dict]:
    """Index primary bootstrap p-values by (csv_name, benchmark, subset_or_metric, msr_model, comparator)."""
    lk: dict[tuple[str, str, str, str, str], dict] = {}
    for p in MAIN_PVAL.glob('*_pvalues.csv'):
        df = pd.read_csv(p)
        for r in df.itertuples(index=False):
            key = (p.name, str(r.benchmark), str(r.subset_or_metric), str(r.msr_model), str(r.comparator))
            lk[key] = dict(
                boot_p_one=float(r.p_one_sided_uncorrected) if pd.notna(r.p_one_sided_uncorrected) else np.nan,
                boot_p_two=float(r.p_two_sided_uncorrected) if pd.notna(r.p_two_sided_uncorrected) else np.nan,
                boot_p_one_holm=float(r.p_one_sided_holm) if pd.notna(r.p_one_sided_holm) else np.nan,
                boot_p_two_holm=float(r.p_two_sided_holm) if pd.notna(r.p_two_sided_holm) else np.nan,
                boot_p_one_bonf=float(getattr(r, 'p_one_sided_bonf', np.nan)) if pd.notna(getattr(r, 'p_one_sided_bonf', np.nan)) else np.nan,
                boot_p_two_bonf=float(getattr(r, 'p_two_sided_bonf', np.nan)) if pd.notna(getattr(r, 'p_two_sided_bonf', np.nan)) else np.nan,
            )
    return lk


def _make_row(
    *,
    source_table: str,
    benchmark: str,
    subset_or_metric: str,
    unit: str,
    msr_model: str,
    comparator: str,
    w_res: dict,
    boot_lk: dict,
    excluded_overlap: bool = False,
    internal_variant: bool = False,
) -> dict:
    b = boot_lk.get((source_table, benchmark, subset_or_metric, msr_model, comparator), {})
    return dict(
        source_table=source_table,
        benchmark=benchmark,
        subset_or_metric=subset_or_metric,
        unit=unit,
        n_units=w_res['n_units'],
        msr_model=msr_model,
        comparator=comparator,
        excluded_training_overlap=excluded_overlap,
        internal_control_or_variant=internal_variant,
        mean_delta=w_res['mean_delta'],
        median_delta=w_res['median_delta'],
        pct_units_msr_wins=w_res['pct_msr_wins'],
        wilcoxon_stat=w_res['w_stat'],
        wilcoxon_p_one_sided=w_res['p_one'],
        wilcoxon_p_two_sided=w_res['p_two'],
        fwer_m=np.nan,
        wilcoxon_p_one_sided_holm=np.nan,
        wilcoxon_p_two_sided_holm=np.nan,
        wilcoxon_p_one_sided_bonf=np.nan,
        wilcoxon_p_two_sided_bonf=np.nan,
        fwer_family='excluded_from_clean_family',
        boot_p_one_sided=b.get('boot_p_one', np.nan),
        boot_p_two_sided=b.get('boot_p_two', np.nan),
        boot_p_one_sided_holm=b.get('boot_p_one_holm', np.nan),
        boot_p_two_sided_holm=b.get('boot_p_two_holm', np.nan),
        boot_p_one_sided_bonf=b.get('boot_p_one_bonf', np.nan),
        boot_p_two_sided_bonf=b.get('boot_p_two_bonf', np.nan),
    )


def main() -> int:
    boot_lk = _load_boot_lookup()
    all_rows: list[dict] = []

    # 1. MegaScale Figure 1b, 1c, 1d
    fr, _ = load_tsu_test_frame('capped')
    sp = fr.spine
    best, _ = best_other(fr)
    name_map = {'best other ddG': BEST_LABEL[best]} if best else {}
    cols_b = [c for c in main_columns(fr, best) if c.get('draw', True)]
    cols_c = [c for c in pair_columns(fr, best) if c.get('draw', True)]
    use = sp['use'].to_numpy()
    y = sp['y'].to_numpy(float)
    single = use & (sp['n_mut'] == 1).to_numpy()
    double = use & (sp['n_mut'] == 2).to_numpy()

    # 1b: overall / stabilizing / destabilizing per-domain rho
    for sub_name, (m_sub, which, mn) in (
        ('overall', (use, 'all', 3)),
        ('stabilizing', (use & (y > 0), 'all', MIN_N)),
        ('destabilizing', (use & (y < 0), 'all', MIN_N)),
    ):
        vmap = {}
        for c in cols_b:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            vmap[disp] = per_library(fr, k, m_sub, rho_fn, mn).mean(axis=1)
        models_here = [name_map.get(c['name'], c['name']) for c in cols_b if name_map.get(c['name'], c['name']) in vmap]
        common_d = sorted(set.intersection(*(set(vmap[m].index) for m in models_here)))
        sub_rows = []
        for m in models_here:
            if m == 'ESM-MSR':
                continue
            wr = _wilcoxon_pair(vmap['ESM-MSR'].reindex(common_d).to_numpy(), vmap[m].reindex(common_d).to_numpy(), True)
            sub_rows.append(_make_row(
                source_table='figure1b_megascale_stab_destab_pvalues.csv',
                benchmark='MegaScale_capped_test',
                subset_or_metric=f'per_domain_mean_spearman_{sub_name}',
                unit='domain',
                msr_model='ESM-MSR',
                comparator=m,
                w_res=wr,
                boot_lk=boot_lk,
            ))
        _apply_fwer(sub_rows, f'Figure1b_{sub_name}_{len(sub_rows)}_comparators', list(range(len(sub_rows))))
        all_rows.extend(sub_rows)

    # 1c: Rectified NDCG@96 singles / doubles / overall
    for sub_name, m_sub, which in (('singles', single, 'singles'), ('doubles', double, 'doubles'), ('overall', use, 'all')):
        vmap = {}
        for c in cols_b:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            vmap[disp] = per_library(fr, k, m_sub, ndcg96_rectified, 1).mean(axis=1)
        models_here = [name_map.get(c['name'], c['name']) for c in cols_b if name_map.get(c['name'], c['name']) in vmap]
        common_d = sorted(set.intersection(*(set(vmap[m].index) for m in models_here)))
        sub_rows = []
        for m in models_here:
            if m == 'ESM-MSR':
                continue
            wr = _wilcoxon_pair(vmap['ESM-MSR'].reindex(common_d).to_numpy(), vmap[m].reindex(common_d).to_numpy(), True)
            sub_rows.append(_make_row(
                source_table='figure1c_ndcg96_singles_doubles_pvalues.csv',
                benchmark='MegaScale_capped_test',
                subset_or_metric=f'rectified_NDCG96_{sub_name}',
                unit='domain',
                msr_model='ESM-MSR',
                comparator=m,
                w_res=wr,
                boot_lk=boot_lk,
            ))
        _apply_fwer(sub_rows, f'Figure1c_NDCG96_{sub_name}_{len(sub_rows)}_comparators', list(range(len(sub_rows))))
        all_rows.extend(sub_rows)

    # 1d: Doubles additive vs epistatic (between-model & within-model)
    vals_1d = {}
    for mode_nm, which in (('epistatic', 'doubles'), ('additive', 'singles')):
        for c in cols_c:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            vals_1d[(mode_nm, disp)] = per_library(fr, k, double, rho_fn, MIN_N).mean(axis=1)
    models_1d = [name_map.get(c['name'], c['name']) for c in cols_c if ('epistatic', name_map.get(c['name'], c['name'])) in vals_1d]
    common_1d = sorted(set.intersection(*(set(vals_1d[('epistatic', m)].index) for m in models_1d)))
    for mode_nm in ('epistatic', 'additive'):
        sub_rows = []
        for m in models_1d:
            if m == 'ESM-MSR' or (mode_nm, m) not in vals_1d:
                continue
            wr = _wilcoxon_pair(vals_1d[(mode_nm, 'ESM-MSR')].reindex(common_1d).to_numpy(), vals_1d[(mode_nm, m)].reindex(common_1d).to_numpy(), True)
            sub_rows.append(_make_row(
                source_table='figure1d_doubles_add_vs_epi_pvalues.csv',
                benchmark='MegaScale_capped_test_doubles',
                subset_or_metric=f'per_domain_mean_spearman_{mode_nm}',
                unit='domain',
                msr_model='ESM-MSR',
                comparator=m,
                w_res=wr,
                boot_lk=boot_lk,
            ))
        _apply_fwer(sub_rows, f'Figure1d_{mode_nm}_{len(sub_rows)}_comparators', list(range(len(sub_rows))))
        all_rows.extend(sub_rows)
    w_rows_1d = []
    for m in models_1d:
        if ('epistatic', m) not in vals_1d or ('additive', m) not in vals_1d:
            continue
        wr = _wilcoxon_pair(vals_1d[('epistatic', m)].reindex(common_1d).to_numpy(), vals_1d[('additive', m)].reindex(common_1d).to_numpy(), True)
        w_rows_1d.append(_make_row(
            source_table='figure1d_doubles_add_vs_epi_pvalues.csv',
            benchmark='MegaScale_capped_test_doubles',
            subset_or_metric='within_model_epistatic_minus_additive',
            unit='domain',
            msr_model=f'{m} (epistatic)',
            comparator=f'{m} (additive)',
            w_res=wr,
            boot_lk=boot_lk,
        ))
    _apply_fwer(w_rows_1d, f'Figure1d_within_model_{len(w_rows_1d)}_models', list(range(len(w_rows_1d))))
    all_rows.extend(w_rows_1d)

    # 2. Figure 3b: ProteinGym (162 (UniProt, category) units), Domainome (436 domains), MGnify (5,505 WTs), Rocklin (618 WTs)
    # 2a. ProteinGym (collapsed to unique (UniProt_ID, category) units)
    mean_pg, seeds_pg = load_all_models_pgym(heldout=True)
    unit_key = mean_pg['uniprot'].astype(str) + '|' + mean_pg['category'].astype(str)
    pg_unit_means = {m: seeds_pg[m].reindex(mean_pg.index).mean(axis=1).groupby(unit_key).mean() for m in seeds_pg}
    for msr_k, msr_lbl, fam_tag in (('ESM-MSR', 'ESM-MSR (σ=1)', 'Figure3b_ProteinGym'), ('ESM-MSR σ=0.5', 'ESM-MSR (σ=0.5)', 'Figure3b_ProteinGym_sigma05')):
        if msr_k not in pg_unit_means:
            continue
        sub_rows, clean_i = [], []
        for m in p05.MODEL_ORDER:
            if m == msr_k or m not in pg_unit_means:
                continue
            is_ov = (m == 'ESM3ΔG')
            is_int = (m in ('ESM-MSR', 'ESM-MSR σ=0.5'))
            idx_c = len(sub_rows)
            if not is_ov and not is_int:
                clean_i.append(idx_c)
            wr = _wilcoxon_pair(pg_unit_means[msr_k].to_numpy(), pg_unit_means[m].reindex(pg_unit_means[msr_k].index).to_numpy(), True)
            sub_rows.append(_make_row(
                source_table='figure3b_heldout_benchmarks_pvalues.csv',
                benchmark='ProteinGym_heldout_176_assays',
                subset_or_metric='category_weighted_mean_spearman_rho',
                unit='uniprot_x_category',
                msr_model=msr_lbl,
                comparator=m,
                w_res=wr,
                boot_lk=boot_lk,
                excluded_overlap=is_ov,
                internal_variant=is_int,
            ))
        _apply_fwer(sub_rows, f'{fam_tag}_wilcoxon', clean_i)
        all_rows.extend(sub_rows)

    # 2b. Domainome (436 held-out domains)
    dom_fr = load_frame('domainome')
    dom_s, _ = seed_frame('domainome', dom_fr, models=p05.MODEL_ORDER)
    hom_dom = heldout_excluded('domainome')
    sp_d = dom_s.spine.copy()
    sp_d['use'] = sp_d['use'].to_numpy() & ~sp_d['group'].astype(str).isin(hom_dom).to_numpy()
    dom_held = Frame('domainome', sp_d, dom_s.preds)
    db_dom = DatasetBoot(dom_held, list(dom_held.preds), per_protein=True)
    dom_per_u = {}
    for m in dom_held.preds:
        names_m, vals_m = db_dom.per_protein_rho(m)
        dom_per_u[m] = pd.Series(vals_m, index=names_m)
    sub_rows, clean_i = [], []
    for m in p05.MODEL_ORDER:
        if m == 'ESM-MSR' or m not in dom_per_u:
            continue
        is_int = (m == 'ESM-MSR σ=0.5')
        idx_c = len(sub_rows)
        if not is_int:
            clean_i.append(idx_c)
        shared_u = dom_per_u['ESM-MSR'].index.intersection(dom_per_u[m].index)
        wr = _wilcoxon_pair(dom_per_u['ESM-MSR'].reindex(shared_u).to_numpy(), dom_per_u[m].reindex(shared_u).to_numpy(), True)
        sub_rows.append(_make_row(
            source_table='figure3b_heldout_benchmarks_pvalues.csv',
            benchmark='Domainome_heldout_436_domains',
            subset_or_metric='per_domain_mean_spearman_rho',
            unit='domain',
            msr_model='ESM-MSR',
            comparator=m,
            w_res=wr,
            boot_lk=boot_lk,
            internal_variant=is_int,
        ))
    _apply_fwer(sub_rows, 'Figure3b_Domainome_wilcoxon', clean_i)
    all_rows.extend(sub_rows)

    # 2c. MGnify & Rocklin per-WT
    for ds_name, cfg in (('MGnify', dict(run='all', src='mgnify')), ('Rocklin designs', dict(run='rdenovo', src='rocklin_denovo'))):
        d_df, preds_mg = p04._prepare_heldout_models(cfg)
        code, uniq = pd.factorize(d_df['code_wt'])
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        y_mg = d_df['y'].to_numpy(float)
        big = np.bincount(code, minlength=n_uniq) >= p04.MIN_VARIANTS
        wt_map = {}
        for mn, (_ro, P_raw, _) in preds_mg.items():
            if mn not in p05.INFERRED_MODEL:
                continue
            V = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, p, y_mg)[big] for p in P_raw])
            ok = np.isfinite(V).all(axis=1)
            wt_map[p05.INFERRED_MODEL[mn]] = np.where(ok, np.nanmean(V, axis=1), np.nan)
        ds_slug = ds_name.replace(' ', '_')
        sub_rows, clean_i = [], []
        for m in p05.MODEL_ORDER:
            if m == 'ESM-MSR' or m not in wt_map:
                continue
            is_ov = (m == 'ESM3ΔG')
            is_int = (m == 'ESM-MSR σ=0.5')
            idx_c = len(sub_rows)
            if not is_ov and not is_int:
                clean_i.append(idx_c)
            wr = _wilcoxon_pair(wt_map['ESM-MSR'], wt_map[m], True)
            sub_rows.append(_make_row(
                source_table='figure3b_heldout_benchmarks_pvalues.csv',
                benchmark=f'{ds_slug}_heldout_per_wt',
                subset_or_metric='per_wt_mean_spearman_rho',
                unit='scaffold',
                msr_model='ESM-MSR',
                comparator=m,
                w_res=wr,
                boot_lk=boot_lk,
                excluded_overlap=is_ov,
                internal_variant=is_int,
            ))
        _apply_fwer(sub_rows, f'Figure3b_{ds_slug}_per_wt_wilcoxon', clean_i)
        all_rows.extend(sub_rows)

    # 3. Figure 4a Total rectified gain @ k=96 (33 domains)
    prop_bundle = p09._compute_asa_k96_allpicks_bundle(split='capped', B=100)
    assert prop_bundle is not None
    stats_k = prop_bundle['stats_k']
    model_names_4a = [m for m in stats_k if m.lower() != 'oracle' and not m.startswith('Top ')]
    tot_4a = {m: stats_k[m][0].sum(axis=2).mean(axis=0) for m in model_names_4a}
    sub_rows, clean_i = [], []
    for m in model_names_4a:
        if m == 'ESM-MSR':
            continue
        is_int = ('σ=0.5' in m or 'σ = 0.5' in m)
        idx_c = len(sub_rows)
        if not is_int:
            clean_i.append(idx_c)
        wr = _wilcoxon_pair(tot_4a['ESM-MSR'], tot_4a[m], True)
        sub_rows.append(_make_row(
            source_table='figure4a_property_gain_pvalues.csv',
            benchmark='MegaScale_capped_test_singles_k96',
            subset_or_metric='Total rectified gain @ k=96 (sum over 4 quadrants)',
            unit='domain',
            msr_model='ESM-MSR WT-view',
            comparator=m,
            w_res=wr,
            boot_lk=boot_lk,
            internal_variant=is_int,
        ))
    _apply_fwer(sub_rows, 'Figure4a_total_k96_wilcoxon', clean_i)
    all_rows.extend(sub_rows)

    # 4. Figure 4bcd 7-budget curve-average hit/harm rates
    specs = p09.build_family_specs('capped')
    fams_all = list(specs['fam_all'])
    flab = specs['fam_label_singles']
    ks_curve = list(p09.KS_CURVE)

    def _run_4bcd_wilcoxon(bench_name, fr_s, keep_mask, tau, col_key, met_label, higher_better, unit_name, fams_use, overlap_fams=None, collapse_map=None):
        overlap_fams = overlap_fams or set()
        sp_s = fr_s.spine
        per_k_u: dict[int, tuple[list[str], dict[str, np.ndarray]]] = {}
        avail_last = []
        for K in ks_curve:
            per_fam = {}
            for fam in fams_use:
                k = p09.fam_key(fam, fr_s, specs, mode='singles')
                if k is None or k not in fr_s.preds:
                    continue
                ok = sp_s['use'].to_numpy() & keep_mask & np.isfinite(fr_s.preds[k]).all(axis=0)
                if not ok.any():
                    continue
                tabs = [scr_core.per_protein_table(sp_s['group'].to_numpy()[ok], pr[ok], sp_s['y'].to_numpy()[ok], K, tau).set_index('group') for pr in fr_s.preds[k]]
                gc = sorted(set.intersection(*(set(t.index) for t in tabs)))
                per_fam[fam] = (gc, np.column_stack([t.reindex(gc)[col_key].to_numpy(float) for t in tabs]).mean(axis=1))
            if 'msr' not in per_fam:
                continue
            avail = [f for f in fams_use if f in per_fam]
            avail_last = avail
            common_g = sorted(set.intersection(*(set(per_fam[f][0]) for f in avail)))
            idx_m = [per_fam['msr'][0].index(g) for g in common_g]
            use_g = [g for g, v in zip(common_g, np.isfinite(per_fam['msr'][1][idx_m])) if v]
            if collapse_map is None:
                u_ids = use_g
                f_vecs = {f: per_fam[f][1][[per_fam[f][0].index(g) for g in use_g]] for f in avail}
            else:
                u_order, u_idx = [], {}
                for i, g in enumerate(use_g):
                    u = collapse_map.get(str(g), str(g))
                    if u not in u_idx:
                        u_order.append(u)
                        u_idx[u] = []
                    u_idx[u].append(i)
                u_ids = u_order
                f_vecs = {}
                for f in avail:
                    raw_v = per_fam[f][1][[per_fam[f][0].index(g) for g in use_g]]
                    f_vecs[f] = np.array([float(np.nanmean(raw_v[u_idx[u]])) for u in u_order])
            per_k_u[K] = (u_ids, f_vecs)
        k_av = [K for K in ks_curve if K in per_k_u]
        common_u = sorted(set.intersection(*(set(per_k_u[K][0]) for K in k_av)))
        avg_vecs = {
            f: np.mean(np.vstack([per_k_u[K][1][f][[per_k_u[K][0].index(u) for u in common_u]] for K in k_av]), axis=0)
            for f in avail_last
        }
        sub_rows, clean_i = [], []
        for f in avail_last:
            if f == 'msr':
                continue
            is_ov = f in overlap_fams
            is_int = (f == 'msr05')
            idx_c = len(sub_rows)
            if not is_ov and not is_int:
                clean_i.append(idx_c)
            wr = _wilcoxon_pair(avg_vecs['msr'], avg_vecs[f], higher_better)
            sub_rows.append(_make_row(
                source_table='figure4bcd_screening_pvalues.csv',
                benchmark=bench_name,
                subset_or_metric=f'{met_label}@mean_7_budgets',
                unit=unit_name,
                msr_model=flab.get('msr', 'ESM-MSR WT-view'),
                comparator=flab.get(f, f),
                w_res=wr,
                boot_lk=boot_lk,
                excluded_overlap=is_ov,
                internal_variant=is_int,
            ))
        _apply_fwer(sub_rows, f'Figure4_{bench_name}_{met_label}_wilcoxon', clean_i)
        all_rows.extend(sub_rows)

    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp['mut']], dtype=bool)
    keep_m = (sp['n_mut'].to_numpy() == 1) & ~to_cys
    _run_4bcd_wilcoxon('Figure4b_MegaScale_singles_nocys', fr, keep_m, 0.5, 'hit', 'hit_rate_gt_0.5', True, 'domain', fams_all)
    keep_d = ~dom_fr.spine['group'].astype(str).isin(hom_dom).to_numpy() & (dom_fr.spine['n_mut'].to_numpy() == 1)
    _run_4bcd_wilcoxon('Figure4c_Domainome_heldout_singles', dom_fr, keep_d, 0.0, 'hit', 'hit_rate_gt_WT', True, 'domain', fams_all)
    pg_fr, pg_info = p09.load_pg_activity_assays()
    pg_ref_up = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)['uniprot'].astype(str).to_dict()
    pg_fams = [f for f in fams_all if f not in ('geoddg',)]
    lf_all = p09._label_frame(pg_fr, list(pg_info.index), 'z_sd', -1, 'use_wt')
    _run_4bcd_wilcoxon(
        'Figure4d_PGym_Activity_all_38', lf_all, np.ones(len(lf_all.spine), dtype=bool), 0.5,
        'hit', 'harm_rate_lt_WT_minus_0.5SD', False, 'uniprot', pg_fams, overlap_fams={'esm3dg'}, collapse_map=pg_ref_up,
    )

    df = pd.DataFrame(all_rows)
    # Agreement flags at alpha = 0.05
    for col_a, w_col, b_col in (
        ('agree_alpha05_one_raw', 'wilcoxon_p_one_sided', 'boot_p_one_sided'),
        ('agree_alpha05_two_raw', 'wilcoxon_p_two_sided', 'boot_p_two_sided'),
        ('agree_alpha05_one_holm', 'wilcoxon_p_one_sided_holm', 'boot_p_one_sided_holm'),
        ('agree_alpha05_two_holm', 'wilcoxon_p_two_sided_holm', 'boot_p_two_sided_holm'),
    ):
        ok = np.isfinite(df[w_col]) & np.isfinite(df[b_col])
        df[col_a] = np.where(ok, (df[w_col] < 0.05) == (df[b_col] < 0.05), np.nan)

    out_csv = SUPP_PVAL / 'wilcoxon_sensitivity_check.csv'
    atomic_to_csv(df, out_csv, index=False, float_format='%.6g')

    # Clean summary stats for annotation
    clean = df[(~df['excluded_training_overlap']) & (~df['internal_control_or_variant']) & np.isfinite(df['boot_p_one_sided'])]
    n_c = len(clean)
    ag1_raw = int(np.nansum(clean['agree_alpha05_one_raw'] == 1.0))
    ag2_raw = int(np.nansum(clean['agree_alpha05_two_raw'] == 1.0))
    clean_h = clean[np.isfinite(clean['wilcoxon_p_one_sided_holm']) & np.isfinite(clean['boot_p_one_sided_holm'])]
    ag1_h = int(np.nansum(clean_h['agree_alpha05_one_holm'] == 1.0))
    ag2_h = int(np.nansum(clean_h['agree_alpha05_two_holm'] == 1.0))

    disagree = clean_h[clean_h['agree_alpha05_one_holm'] == 0.0]
    dis_lines = '\n'.join(
        f"  - {r.benchmark} | {r.subset_or_metric} | {r.msr_model} vs {r.comparator} (n={int(r.n_units)}): "
        f"Wilcoxon p1_holm={r.wilcoxon_p_one_sided_holm:.4g} vs Boot p1_holm={r.boot_p_one_sided_holm:.4g} "
        f"(mean_delta={r.mean_delta:+.4f}, median_delta={r.median_delta:+.4f}, wins={r.pct_units_msr_wins:.1f}%)"
        for r in disagree.itertuples(index=False)
    ) or '  None — 100% agreement!'

    atomic_write_text(
        out_csv.with_name(out_csv.stem + '_annotation.txt'),
        f"""Statistical Annotation: wilcoxon_sensitivity_check.csv
====================================================
Purpose:
  Paired Wilcoxon signed-rank sensitivity check across all per-unit main-text benchmarks (seed-averaged
  per-domain / per-UniProt / per-WT scores), directly compared side-by-side against our primary hierarchical
  paired unit x independent-architecture seed bootstrap (B = 10,000).

Agreement Summary (Clean External Comparisons at alpha = 0.05):
  - One-sided uncorrected:     {ag1_raw}/{n_c} ({100.0 * ag1_raw / max(n_c, 1):.1f}%)
  - Two-sided uncorrected:     {ag2_raw}/{n_c} ({100.0 * ag2_raw / max(n_c, 1):.1f}%)
  - One-sided Holm-Bonferroni: {ag1_h}/{len(clean_h)} ({100.0 * ag1_h / max(len(clean_h), 1):.1f}%)
  - Two-sided Holm-Bonferroni: {ag2_h}/{len(clean_h)} ({100.0 * ag2_h / max(len(clean_h), 1):.1f}%)

Discordant Cases (One-Sided Holm-Bonferroni at alpha = 0.05):
{dis_lines}

Methodological Comparison (Wilcoxon Signed-Rank vs. Hierarchical Bootstrap):
  - The Wilcoxon signed-rank test operates on seed-averaged per-unit differences and tests whether the
    distribution of paired unit differences is shifted (rank-based pseudo-median), ignoring training-seed
    uncertainty and equal-weighting rank magnitudes rather than mean performance gain.
  - The hierarchical bootstrap directly targets the exact reported benchmark statistic (mean per-domain rho,
    official 5-category macro-averaged ProteinGym rho, pooled metrics), jointly propagates both biological-unit
    sampling variance and independent cross-architecture training-seed variance, and yields direct effect-size
    95% confidence intervals alongside p-values.
""",
    )
    print(f'Saved {out_csv} ({len(df)} rows). Agreement (1-sided Holm): {ag1_h}/{len(clean_h)} ({100.0*ag1_h/max(len(clean_h),1):.1f}%).')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

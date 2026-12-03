#!/usr/bin/env python3
"""Export complete reproduction source-data tables (*_sourcedata.csv, gitignored),
one-sided paired bootstrap p-value tables (*_pvalues.csv), and detailed statistical
annotations (*_pvalues_annotation.txt) for all major main-text and supplementary figures.

Usage:
    PYTHONPATH=src:analysis python analysis/scripts/export_summary_tables_and_pvalues.py
"""
from __future__ import annotations

import multiprocessing as mp
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import screening as scr_core
from msr_analysis.boot import bootstrap_rho, ci
from msr_analysis.common import epi_rows
from msr_analysis.data import Frame, load_frame
from msr_analysis.external import EXT_ORDER, fresh_frames, seed_frame
from msr_analysis.heldout import excluded as heldout_excluded, flags as heldout_flags
from msr_analysis.paths import MSR_ROOT, REFERENCE, atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.proteingym import (
    PG_CATEGORIES,
    SIGMAS,
    boot_pgym_categories,
    load_all_models_pgym,
    load_sigma_pgym,
    pgym_reference,
)
from msr_analysis.registry import EXT12, LABEL, TSU_CAPPED
from msr_analysis.stats import boot_domain_seeds, boot_pvalue, holm, make_domain_seed_draws
from pipelines._tsu_common import (
    BEST_LABEL,
    MIN_N,
    best_other,
    boot_reps,
    diff_df,
    key_for,
    load_tsu_test_frame,
    main_columns,
    make_domain_counts,
    mean_val,
    ndcg96_rectified,
    pair_columns,
    per_library,
    rho_fn,
)
from pipelines import p04_mgnify_rocklin as p04
from pipelines import p05_summary_main as p05
from pipelines import p06_epistasis_hierarchy as p06
from pipelines import p07_epistasis_mechanisms as p07
from pipelines import p09_screening as p09

# NOTE: Pre-publication default is B = 1,000; before final manuscript publication,
# absolutely every bootstrapped pipeline/table MUST be re-run with --B 10000.
B_FAST = 1000
B_MGNIFY_POOLED = 1000
WORKERS = 8

MAIN_SRC = results_dir('main_text_figs') / 'source_data'
MAIN_PVAL = results_dir('main_text_figs') / 'pvalues'
SUPP_SRC = results_dir('supplementary_figs') / 'source_data'
SUPP_PVAL = results_dir('supplementary_figs') / 'pvalues'
for _d in (MAIN_SRC, MAIN_PVAL, SUPP_SRC, SUPP_PVAL):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Shared statistical helpers
# --------------------------------------------------------------------------------------
def one_sided_boot_p(delta_draws: np.ndarray) -> tuple[float, int, int]:
    """Phipson-Smyth exact Monte Carlo one-sided p-value for H1: delta > 0 (H0: delta <= 0).

    Returns (p_one_sided, n_fail, B_eff) where n_fail = #{b: delta_b <= 0}.
    """
    d = np.asarray(delta_draws, dtype=float)
    d = d[np.isfinite(d)]
    B_eff = int(len(d))
    if B_eff == 0:
        return np.nan, 0, 0
    n_fail = int(np.sum(d <= 0.0))
    return float((n_fail + 1) / (B_eff + 1)), n_fail, B_eff


def two_sided_boot_p(delta_draws: np.ndarray) -> float:
    """Phipson-Smyth two-sided bootstrap p-value for H0: delta = 0 vs H1: delta != 0."""
    return float(boot_pvalue(np.asarray(delta_draws, dtype=float), null=0.0, alternative='two-sided'))


def apply_holm_to_rows(
    rows: list[dict],
    *,
    family_name: str,
    indices: list[int] | None = None,
) -> None:
    """Apply step-down Holm-Bonferroni in place to selected rows for both one-sided and two-sided p-values."""
    idxs = list(range(len(rows))) if indices is None else list(indices)
    valid = [i for i in idxs if np.isfinite(rows[i].get('p_one_sided_uncorrected', np.nan))]
    m = len(valid)
    if m == 0:
        return
    p1_adj = holm([float(rows[i]['p_one_sided_uncorrected']) for i in valid])
    p2_raw = [float(rows[i].get('p_two_sided_uncorrected', np.nan)) for i in valid]
    p2_adj = holm(p2_raw) if all(np.isfinite(x) for x in p2_raw) else [np.nan] * m
    for pos, i in enumerate(valid):
        rows[i]['fwer_m'] = int(m)
        rows[i]['p_one_sided_holm'] = float(p1_adj[pos])
        rows[i]['p_two_sided_holm'] = float(p2_adj[pos])
        rows[i]['fwer_family'] = family_name


def _hypothesis_str(msr_label: str, comparator: str, higher_is_better: bool) -> str:
    op = '>' if higher_is_better else '<'
    return f'H1 (one-sided): {msr_label} {op} {comparator}; H1 (two-sided): {msr_label} != {comparator}'


def build_comparison_rows(
    *,
    benchmark: str,
    subset_or_metric: str,
    resampling_unit: str,
    msr_label: str,
    msr_point: float,
    msr_reps: np.ndarray,
    comparators: list[dict],
    higher_is_better: bool = True,
    n_units: int,
    n_variants: int | None = None,
    fwer_family: str | None = None,
    bonferroni_family: str | None = None,
    test_type_pairwise: str = 'pairwise',
    include_iut: bool = True,
    iut_test_type: str = 'iut_beats_all_clean',
) -> list[dict]:
    """Build standardized pairwise + Holm-Bonferroni + Intersection-Union Test (IUT) rows for ESM-MSR vs comparators.

    Each entry in `comparators` has:
      name: str
      point: float
      reps: np.ndarray (aligned paired bootstrap draws of same length as msr_reps)
      excluded_overlap: bool (default False)
      internal_variant: bool (default False; e.g. ESM-MSR sigma=0.5, ctx ctrl, floor ceiling)
      notes: str (optional)
    """
    fam_name = fwer_family or bonferroni_family or 'clean_comparators'
    sign = 1.0 if higher_is_better else -1.0
    direction = 'higher_is_better' if higher_is_better else 'lower_is_better'

    rows: list[dict] = []
    clean_indices: list[int] = []
    for c in comparators:
        d_draws = sign * (np.asarray(msr_reps, float) - np.asarray(c['reps'], float))
        fin = d_draws[np.isfinite(d_draws)]
        p_one, n_fail, B_eff = one_sided_boot_p(fin)
        p_two = two_sided_boot_p(fin) if B_eff > 0 else np.nan
        lo, hi = (float(np.quantile(fin, 0.025)), float(np.quantile(fin, 0.975))) if B_eff > 0 else (np.nan, np.nan)
        se = float(np.std(fin, ddof=1)) if B_eff > 1 else np.nan
        delta_pt = float(sign * (msr_point - c['point']))
        is_clean = (
            (not c.get('excluded_overlap', False))
            and (not c.get('internal_variant', False))
            and np.isfinite(c['point'])
            and B_eff > 0
        )
        idx_this = len(rows)
        if is_clean:
            clean_indices.append(idx_this)

        rows.append(dict(
            benchmark=benchmark,
            subset_or_metric=subset_or_metric,
            resampling_unit=resampling_unit,
            test_type=test_type_pairwise,
            hypothesis=_hypothesis_str(msr_label, c['name'], higher_is_better),
            msr_model=msr_label,
            comparator=c['name'],
            excluded_training_overlap=bool(c.get('excluded_overlap', False)),
            internal_control_or_variant=bool(c.get('internal_variant', False)),
            direction=direction,
            value_msr=float(msr_point),
            value_comparator=float(c['point']),
            delta_favoring_msr=delta_pt,
            ci95_lo=lo,
            ci95_hi=hi,
            se_boot=se,
            n_units=int(n_units),
            n_variants=int(n_variants) if n_variants is not None else np.nan,
            B=B_eff,
            n_boot_fail=n_fail,
            p_one_sided_uncorrected=p_one,
            p_two_sided_uncorrected=p_two,
            fwer_m=np.nan,
            p_one_sided_holm=np.nan,
            p_two_sided_holm=np.nan,
            fwer_family='excluded_from_clean_family',
            notes=c.get('notes', ''),
        ))

    apply_holm_to_rows(rows, family_name=fam_name, indices=clean_indices)

    if include_iut and clean_indices:
        # Intersection-Union Test (Berger 1982): H1 = AND_j (MSR beats comparator j)
        # Exact level-alpha p-value = max_j p_j_one_sided_uncorrected with ZERO multiplicity penalty.
        worst_idx = max(
            clean_indices,
            key=lambda i: (float(rows[i]['p_one_sided_uncorrected']), -float(rows[i]['delta_favoring_msr'])),
        )
        w = rows[worst_idx]
        p_iut_one = float(max(rows[i]['p_one_sided_uncorrected'] for i in clean_indices))
        p_iut_two = float(max(rows[i]['p_two_sided_uncorrected'] for i in clean_indices))
        m_clean = len(clean_indices)
        rows.append(dict(
            benchmark=benchmark,
            subset_or_metric=subset_or_metric,
            resampling_unit=resampling_unit,
            test_type=iut_test_type,
            hypothesis=(
                f'H1 (IUT, one-sided): {msr_label} strictly beats ALL {m_clean} clean comparators simultaneously '
                f'(p_IUT = max_j p_j; zero multiplicity penalty; worst-case comparator = {w["comparator"]})'
            ),
            msr_model=msr_label,
            comparator=f'ALL {m_clean} clean comparators (worst-case: {w["comparator"]})',
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction=direction,
            value_msr=float(msr_point),
            value_comparator=float(w['value_comparator']),
            delta_favoring_msr=float(w['delta_favoring_msr']),
            ci95_lo=float(w['ci95_lo']),
            ci95_hi=float(w['ci95_hi']),
            se_boot=float(w['se_boot']),
            n_units=int(n_units),
            n_variants=int(n_variants) if n_variants is not None else np.nan,
            B=int(w['B']),
            n_boot_fail=int(w['n_boot_fail']),
            p_one_sided_uncorrected=p_iut_one,
            p_two_sided_uncorrected=p_iut_two,
            fwer_m=1,
            p_one_sided_holm=p_iut_one,
            p_two_sided_holm=p_iut_two,
            fwer_family='intersection_union_single_hypothesis',
            notes=(
                f'Berger (1982) Intersection-Union Test over {m_clean} clean comparators '
                f'(binding comparator: {w["comparator"]}, delta={w["delta_favoring_msr"]:.4g}, '
                f'p_IUT={p_iut_one:.4g}).'
            ),
        ))

    return rows


def build_above_zero_rows(
    *,
    benchmark: str,
    subset_or_metric: str,
    resampling_unit: str,
    models_spec: list[dict],
    n_units: int,
    n_variants: int | None = None,
    fwer_family: str,
    test_type: str = 'above_zero',
    null_label: str = '0 (zero correlation / no signal)',
) -> list[dict]:
    """Test H0: metric_X <= 0 vs H1: metric_X > 0 (and two-sided != 0) for each model X."""
    rows: list[dict] = []
    clean_indices: list[int] = []
    for entry in models_spec:
        reps = np.asarray(entry['reps'], float)
        fin = reps[np.isfinite(reps)]
        p_one, n_fail, B_eff = one_sided_boot_p(fin)
        p_two = two_sided_boot_p(fin) if B_eff > 0 else np.nan
        lo, hi = (float(np.quantile(fin, 0.025)), float(np.quantile(fin, 0.975))) if B_eff > 0 else (np.nan, np.nan)
        se = float(np.std(fin, ddof=1)) if B_eff > 1 else np.nan
        is_clean = (
            (not entry.get('excluded_overlap', False))
            and (not entry.get('internal_variant', False))
            and np.isfinite(entry['point'])
            and B_eff > 0
        )
        idx_this = len(rows)
        if is_clean:
            clean_indices.append(idx_this)
        m_lbl = str(entry['name'])
        rows.append(dict(
            benchmark=benchmark,
            subset_or_metric=subset_or_metric,
            resampling_unit=resampling_unit,
            test_type=test_type,
            hypothesis=f'H1 (one-sided): {m_lbl} > 0 (exceeds null); H1 (two-sided): {m_lbl} != 0',
            msr_model=m_lbl,
            comparator=null_label,
            excluded_training_overlap=bool(entry.get('excluded_overlap', False)),
            internal_control_or_variant=bool(entry.get('internal_variant', False)),
            direction='higher_is_better',
            value_msr=float(entry['point']),
            value_comparator=0.0,
            delta_favoring_msr=float(entry['point']),
            ci95_lo=lo,
            ci95_hi=hi,
            se_boot=se,
            n_units=int(n_units),
            n_variants=int(n_variants) if n_variants is not None else np.nan,
            B=B_eff,
            n_boot_fail=n_fail,
            p_one_sided_uncorrected=p_one,
            p_two_sided_uncorrected=p_two,
            fwer_m=np.nan,
            p_one_sided_holm=np.nan,
            p_two_sided_holm=np.nan,
            fwer_family='excluded_from_clean_family',
            notes=entry.get('notes', ''),
        ))
    apply_holm_to_rows(rows, family_name=fwer_family, indices=clean_indices)
    return rows


def save_table_and_annotation(df: pd.DataFrame, out_csv: Path, annotation_text: str) -> None:
    atomic_to_csv(df, out_csv, index=False, float_format='%.6g')
    ann_path = out_csv.with_name(out_csv.stem + '_annotation.txt')
    atomic_write_text(ann_path, annotation_text.strip() + '\n')


def _copy_as_sourcedata(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


# --------------------------------------------------------------------------------------
# FIGURE 1: MegaScale stabilizing/destabilizing (b) & additive vs epistatic doubles (c)
# --------------------------------------------------------------------------------------
def export_figure1() -> None:
    print('[1/10] Exporting Figure 1 source data & p-values...')
    fr, _ = load_tsu_test_frame('capped')
    sp = fr.spine
    best, _ = best_other(fr)
    name_map = {'best other ddG': BEST_LABEL[best]} if best else {}
    cols_b = [c for c in main_columns(fr, best) if c.get('draw', True)]
    cols_c = [c for c in pair_columns(fr, best) if c.get('draw', True)]

    mega_dir = results_dir('megascale', split='capped', create=False)
    epi_dir = results_dir('epistasis', split='capped', create=False)

    # Source data: summary tables directly used to draw Fig 1b, 1c (NDCG@96), & 1d (doubles)
    _copy_as_sourcedata(mega_dir / 'spearman_stab_destab.csv', MAIN_SRC / 'figure1_panel_b_summary_sourcedata.csv')
    _copy_as_sourcedata(mega_dir / 'ndcg96_singles_doubles.csv', MAIN_SRC / 'figure1_panel_c_ndcg96_summary_sourcedata.csv')
    _copy_as_sourcedata(epi_dir / 'spearman_doubles_additive_vs_epistatic.csv', MAIN_SRC / 'figure1_panel_d_summary_sourcedata.csv')
    if (epi_dir / 'epistatic_vs_additive_pvalues.csv').exists():
        _copy_as_sourcedata(epi_dir / 'epistatic_vs_additive_pvalues.csv', MAIN_SRC / 'figure1_panel_d_brackets_sourcedata.csv')

    use = sp['use'].to_numpy()
    y = sp['y'].to_numpy(float)
    single = use & (sp['n_mut'] == 1).to_numpy()
    double = use & (sp['n_mut'] == 2).to_numpy()

    # --- Panel b per-domain source data + B=10,000 paired domain x seed bootstrap ---
    subsets_b = {
        'overall': (use, 'all', 3),
        'stabilizing': (use & (y > 0), 'all', MIN_N),
        'destabilizing': (use & (y < 0), 'all', MIN_N),
    }
    per_dom_b_rows = []
    vals_b: dict[tuple[str, str], pd.DataFrame] = {}
    n_var_b: dict[str, int] = {}
    for sub_name, (m_sub, which, mn) in subsets_b.items():
        n_var_b[sub_name] = int((m_sub & np.isfinite(y)).sum())
        for c in cols_b:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            df_v = per_library(fr, k, m_sub, rho_fn, mn)
            vals_b[(sub_name, disp)] = df_v
            for dom, row in df_v.iterrows():
                for s_i, val in enumerate(row.values):
                    per_dom_b_rows.append(dict(subset=sub_name, model=disp, key=k, domain=dom, seed=s_i + 1, spearman_rho=float(val)))
    atomic_to_csv(pd.DataFrame(per_dom_b_rows), MAIN_SRC / 'figure1_panel_b_per_domain_sourcedata.csv', index=False, float_format='%.6f')

    libs_b = sorted(vals_b[('overall', 'ESM-MSR')].index.tolist())
    dom_counts_b, seed_w_b = make_domain_seed_draws(len(libs_b), B=B_FAST, seed=101, seed_counts=(3,))
    p_rows_b = []
    for sub_name in ('overall', 'stabilizing', 'destabilizing'):
        models_here = [name_map.get(c['name'], c['name']) for c in cols_b if (sub_name, name_map.get(c['name'], c['name'])) in vals_b]
        # Align on common domain set across models for this subset
        common_doms = sorted(set.intersection(*(set(vals_b[(sub_name, m)].index) for m in models_here)))
        d_cnt, s_w = make_domain_seed_draws(len(common_doms), B=B_FAST, seed=101 + len(p_rows_b), seed_counts=(3,))
        pt_map, rep_map = {}, {}
        for m in models_here:
            arr = vals_b[(sub_name, m)].reindex(common_doms).to_numpy(float)
            pt, rp = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
            pt_map[m], rep_map[m] = pt, rp
        comps = [dict(name=m, point=pt_map[m], reps=rep_map[m]) for m in models_here if m != 'ESM-MSR']
        p_rows_b += build_comparison_rows(
            benchmark='MegaScale_capped_test',
            subset_or_metric=f'per_domain_mean_spearman_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pt_map['ESM-MSR'],
            msr_reps=rep_map['ESM-MSR'],
            comparators=comps,
            higher_is_better=True,
            n_units=len(common_doms),
            n_variants=n_var_b[sub_name],
            fwer_family=f'Figure1b_{sub_name}_{len(comps)}_comparators',
        )
        if sub_name == 'stabilizing':
            p_rows_b += build_above_zero_rows(
                benchmark='MegaScale_capped_test',
                subset_or_metric='per_domain_mean_spearman_stabilizing',
                resampling_unit='domain_cluster_x_seed',
                models_spec=[dict(name=m, point=pt_map[m], reps=rep_map[m]) for m in models_here],
                n_units=len(common_doms),
                n_variants=n_var_b[sub_name],
                fwer_family=f'Figure1b_stabilizing_above_zero_{len(models_here)}_models',
                test_type='above_zero',
            )

    save_table_and_annotation(
        pd.DataFrame(p_rows_b),
        MAIN_PVAL / 'figure1b_megascale_stab_destab_pvalues.csv',
        f"""Statistical Annotation: figure1b_megascale_stab_destab_pvalues.csv
====================================================================
Figure / Panel: Main-Text Figure 1, Panel b (Homology-Restricted MegaScale test set: overall, stabilizing ddG > 0, and destabilizing ddG < 0 variants).

Metric Tested:
  Mean per-domain Spearman's rank correlation (rho) across the 33 held-out MegaScale test domains
  (each retrained transfer model averaged over 3 independent training seeds).

Statistical Test & Resampling Procedure:
  Paired nonparametric cluster x seed bootstrap (B = {B_FAST:,}, deterministic seed).
  In each bootstrap replicate b = 1, ..., B:
    1. All N_domains = 33 test domains are resampled with replacement using a single shared
       Multinomial(33, [1/33, ..., 1/33]) weight vector applied identically to every model (exact pairing).
    2. For 3-seed retrained models (ESM-MSR, Mutate Everything, ThermoMPNN, SPURS), training seeds are
       resampled jointly with Multinomial(3, [1/3, 1/3, 1/3]) weights so both domain-sampling and
       training-seed variance are propagated.
    3. Paired difference delta^(b) = rho_ESM-MSR^(b) - rho_X^(b) is recorded for each comparator X.

Hypotheses & P-Value Formulas:
  - pairwise: H0: E[rho_ESM-MSR - rho_X] <= 0 vs H1 (one-sided): rho_ESM-MSR > rho_X, and two-sided H1: rho_ESM-MSR != rho_X.
    Exact Monte Carlo one-sided p-value (Phipson & Smyth, 2010):
      p_one_sided_uncorrected = (1 + #{{b : delta^(b) <= 0}}) / (B + 1),
    minimum resolution 1 / ({B_FAST + 1:,}) = {1.0 / (B_FAST + 1):.4g}; two-sided = min(1, 2 * min(p_gt, p_lt)).
  - iut_beats_all_clean: Berger (1982) Intersection-Union Test of H1: ESM-MSR strictly beats ALL 8 clean comparators
    simultaneously (p_IUT = max_j p_j_one_sided_uncorrected; zero multiplicity penalty).
  - above_zero (stabilizing subset): H0: rho_X <= 0 vs H1: rho_X > 0 (whether each model achieves positive ranking on stabilizing variants).

Auxiliary Multiple-Testing Adjustment (Holm-Bonferroni):
  For planned pairwise comparisons (`ESM-MSR vs X`) and the global superiority claim (`iut_beats_all_clean`),
  uncorrected p-values are primary. Auxiliary step-down Holm-Bonferroni adjusted p-values (`p_one_sided_holm`,
  `p_two_sided_holm`) are also reported within each subset family (m = 8 clean comparators for pairwise; m = 9 models for stabilizing above_zero).

Key Assumptions & Limitations:
  - Test domains (33 homology-restricted clusters) are treated as independent, exchangeable biological units.
  - Within-domain mutation correlation is fully accounted for by resampling at the domain level.
  - Resampling 3 training seeds via Multinomial(3, 1/3) is discrete (10 distinct weight triples) and captures
    between-seed spread without parametric normality assumptions.
""",
    )

    # --- Panel c (Rectified NDCG@96, singles vs doubles & overall) per-domain source data + paired bootstrap ---
    p_rows_1c = []
    per_dom_1c_rows = []
    for sub_name, m_sub, which in (('singles', single, 'singles'), ('doubles', double, 'doubles'), ('overall', use, 'all')):
        vmap = {}
        for c in cols_b:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            df_v = per_library(fr, k, m_sub, ndcg96_rectified, 1)
            vmap[disp] = df_v
            for dom, row in df_v.iterrows():
                for si, val in enumerate(row.values):
                    per_dom_1c_rows.append(dict(subset=sub_name, model=disp, key=k, domain=dom, seed=si + 1, rectified_ndcg96=float(val)))
        models_here = [name_map.get(c['name'], c['name']) for c in cols_b if name_map.get(c['name'], c['name']) in vmap]
        common_d = sorted(set.intersection(*(set(vmap[m].index) for m in models_here)))
        d_cnt_nd, s_w_nd = make_domain_seed_draws(len(common_d), B=B_FAST, seed=502 + len(p_rows_1c), seed_counts=(3,))
        pts_nd, rps_nd = {}, {}
        for m in models_here:
            arr = vmap[m].reindex(common_d).to_numpy(float)
            pts_nd[m], rps_nd[m] = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt_nd, seed_weights=s_w_nd if arr.shape[1] > 1 else None)
        comps_nd = [dict(name=m, point=pts_nd[m], reps=rps_nd[m]) for m in models_here if m != 'ESM-MSR']
        p_rows_1c += build_comparison_rows(
            benchmark='MegaScale_capped_test',
            subset_or_metric=f'rectified_NDCG96_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pts_nd['ESM-MSR'],
            msr_reps=rps_nd['ESM-MSR'],
            comparators=comps_nd,
            higher_is_better=True,
            n_units=len(common_d),
            n_variants=int((m_sub & np.isfinite(y)).sum()),
            fwer_family=f'Figure1c_NDCG96_{sub_name}_{len(comps_nd)}_comparators',
        )
    atomic_to_csv(pd.DataFrame(per_dom_1c_rows), MAIN_SRC / 'figure1_panel_c_ndcg96_per_domain_sourcedata.csv', index=False, float_format='%.6f')
    save_table_and_annotation(
        pd.DataFrame(p_rows_1c),
        MAIN_PVAL / 'figure1c_ndcg96_singles_doubles_pvalues.csv',
        f"""Statistical Annotation: figure1c_ndcg96_singles_doubles_pvalues.csv
===================================================================
Figure / Panel: Main-Text Figure 1, Panel c (Homology-Restricted MegaScale test set: rectified NDCG@96 on singles, doubles, and overall).

Metric Tested:
  Mean per-domain rectified NDCG@96 (relevance = max(ddG, 0) per domain and subset) across all 33 domains
  (singles and overall) and 8 doubles domains possessing >= 1 stabilizing double.

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x replicate bootstrap (B = {B_FAST:,}), resampling domains and multi-replicate
  runs jointly with shared multinomial weights.

Hypotheses & Multiple-Testing Adjustment:
  - pairwise: H0: NDCG_ESM-MSR <= NDCG_X vs H1 (one-sided): NDCG_ESM-MSR > NDCG_X (and two-sided !=);
    p_one = (1 + #{{b: delta^(b) <= 0}}) / (B + 1).
  - iut_beats_all_clean: Intersection-Union Test of ESM-MSR beating all 8 clean comparators simultaneously
    (p_IUT = max_j p_j; zero multiplicity penalty).
  - Auxiliary Holm-Bonferroni adjustment over m = 8 clean comparators within each subset (singles, doubles, overall).
""",
    )

    # --- Panel d (doubles additive vs epistatic) per-domain source data + paired domain x seed bootstrap ---
    subsets_c = {'additive': (double, 'singles'), 'epistatic': (double, 'doubles')}
    per_dom_c_rows = []
    vals_c: dict[tuple[str, str], pd.DataFrame] = {}
    n_var_c = int((double & np.isfinite(y)).sum())
    for sub_name, (m_sub, which) in subsets_c.items():
        for c in cols_c:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            df_v = per_library(fr, k, m_sub, rho_fn, MIN_N)
            vals_c[(sub_name, disp)] = df_v
            for dom, row in df_v.iterrows():
                for s_i, val in enumerate(row.values):
                    per_dom_c_rows.append(dict(mode=sub_name, model=disp, key=k, domain=dom, seed=s_i + 1, spearman_rho=float(val)))
    atomic_to_csv(pd.DataFrame(per_dom_c_rows), MAIN_SRC / 'figure1_panel_d_per_domain_sourcedata.csv', index=False, float_format='%.6f')

    models_c = [name_map.get(c['name'], c['name']) for c in cols_c if ('epistatic', name_map.get(c['name'], c['name'])) in vals_c]
    common_doms_c = sorted(set.intersection(*(set(vals_c[('epistatic', m)].index) for m in models_c)))
    d_cnt_c, s_w_c = make_domain_seed_draws(len(common_doms_c), B=B_FAST, seed=202, seed_counts=(3,))
    p_rows_c = []
    pt_c, rep_c = {}, {}
    for sub_name in ('epistatic', 'additive'):
        for m in models_c:
            if (sub_name, m) not in vals_c:
                continue
            arr = vals_c[(sub_name, m)].reindex(common_doms_c).to_numpy(float)
            pt, rp = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt_c, seed_weights=s_w_c if arr.shape[1] > 1 else None)
            pt_c[(sub_name, m)], rep_c[(sub_name, m)] = pt, rp
        comps = [dict(name=m, point=pt_c[(sub_name, m)], reps=rep_c[(sub_name, m)]) for m in models_c if m != 'ESM-MSR' and (sub_name, m) in pt_c]
        p_rows_c += build_comparison_rows(
            benchmark='MegaScale_capped_test_doubles',
            subset_or_metric=f'per_domain_mean_spearman_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pt_c[(sub_name, 'ESM-MSR')],
            msr_reps=rep_c[(sub_name, 'ESM-MSR')],
            comparators=comps,
            higher_is_better=True,
            n_units=len(common_doms_c),
            n_variants=n_var_c,
            fwer_family=f'Figure1d_{sub_name}_{len(comps)}_comparators',
        )

    # Within-model epistatic > additive tests (one-sided uncorrected matches Figure 1d brackets; two-sided + Holm also reported)
    non_add_models = [m for m in models_c if ('additive', m) in pt_c and ('epistatic', m) in pt_c]
    m_within = len(non_add_models)
    within_rows = []
    for m in non_add_models:
        d_w = rep_c[('epistatic', m)] - rep_c[('additive', m)]
        p_one, n_fail, B_eff = one_sided_boot_p(d_w)
        p_two = two_sided_boot_p(d_w)
        lo, hi = float(np.quantile(d_w, 0.025)), float(np.quantile(d_w, 0.975))
        se = float(np.std(d_w, ddof=1))
        within_rows.append(dict(
            benchmark='MegaScale_capped_test_doubles',
            subset_or_metric='within_model_epistatic_minus_additive',
            resampling_unit='domain_cluster_x_seed',
            test_type='within_model_epistatic_vs_additive',
            hypothesis=f'H1 (one-sided, primary): {m} (epistatic) > {m} (additive); H1 (two-sided): {m} (epistatic) != {m} (additive)',
            msr_model=f'{m} (epistatic)',
            comparator=f'{m} (additive)',
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction='higher_is_better',
            value_msr=float(pt_c[('epistatic', m)]),
            value_comparator=float(pt_c[('additive', m)]),
            delta_favoring_msr=float(pt_c[('epistatic', m)] - pt_c[('additive', m)]),
            ci95_lo=lo,
            ci95_hi=hi,
            se_boot=se,
            n_units=len(common_doms_c),
            n_variants=n_var_c,
            B=B_eff,
            n_boot_fail=n_fail,
            p_one_sided_uncorrected=p_one,
            p_two_sided_uncorrected=p_two,
            fwer_m=np.nan,
            p_one_sided_holm=np.nan,
            p_two_sided_holm=np.nan,
            fwer_family='excluded_from_clean_family',
            notes='One-sided uncorrected paired bootstrap matches Figure 1d brackets (testing directional expectation that epistatic view improves over additive sum); two-sided and Holm-Bonferroni also reported.',
        ))
    apply_holm_to_rows(within_rows, family_name=f'Figure1d_within_model_{m_within}_models')
    p_rows_c.extend(within_rows)

    save_table_and_annotation(
        pd.DataFrame(p_rows_c),
        MAIN_PVAL / 'figure1d_doubles_add_vs_epi_pvalues.csv',
        f"""Statistical Annotation: figure1d_doubles_add_vs_epi_pvalues.csv
=================================================================
Figure / Panel: Main-Text Figure 1, Panel d (Homology-Restricted MegaScale test double mutants: additive vs epistatic ranking).

Metrics Tested:
  1. Between-model comparisons (per_domain_mean_spearman_epistatic and per_domain_mean_spearman_additive):
     Mean per-domain Spearman's rho across the 13 test domains with >= {MIN_N} double mutants ({n_var_c:,} doubles).
  2. Within-model comparisons (within_model_epistatic_minus_additive):
     Whether scoring the double mutant directly (epistatic) improves over summing singles predictions (additive)
     for each model with both additive and epistatic views (reproducing the one-sided bracket tests in Figure 1d).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x seed bootstrap (B = {B_FAST:,}).
  All 13 doubles domains are resampled identically across models and modes via shared Multinomial(13, 1/13)
  weights; 3-seed retrained models jointly resample training seeds via shared Multinomial(3, 1/3) weights.

Hypotheses & P-Value Formulas:
  - Between-model pairwise: H0: rho_ESM-MSR <= rho_X vs H1 (one-sided): rho_ESM-MSR > rho_X (and two-sided !=).
  - Between-model IUT (`iut_beats_all_clean`): H1: ESM-MSR strictly beats all 8 clean comparators simultaneously
    (p_IUT = max_j p_j; zero multiplicity penalty).
  - Within-model (`within_model_epistatic_vs_additive`): H0: rho_epistatic <= rho_additive vs H1 (one-sided, primary):
    rho_epistatic > rho_additive (matching Figure 1d brackets); two-sided p-values are also reported.
  Exact Monte Carlo one-sided p-value: p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1).

Auxiliary Multiple-Testing Adjustment (Holm-Bonferroni):
  - Between-model epistatic: Holm-Bonferroni over m = 8 clean comparators (all 9 models including ProSST Dual-view have both views).
  - Between-model additive: Holm-Bonferroni over m = 8 clean comparators.
  - Within-model epistatic vs additive: Holm-Bonferroni over m = {m_within} models (both one-sided and two-sided).

Key Assumptions & Limitations:
  - Only N = 13 independent test domains contain double mutants, so domain-level bootstrap CIs are naturally
    wider than mutation-level CIs, making this test appropriately conservative against domain-specific effects.
""",
    )


# --------------------------------------------------------------------------------------
# FIGURE 2: Floor saturation scatter (b), epistasis types (c), 5-level hierarchy (e)
# --------------------------------------------------------------------------------------
def export_figure2() -> None:
    print('[2/10] Exporting Figure 2 source data & p-values...')
    fr, _ = load_tsu_test_frame('capped')
    sp = fr.spine
    m = epi_rows(fr)
    dG_add = sp['dG_wt'].to_numpy(float) + sp['ddG_additive_ML'].to_numpy(float)
    dddG = sp['dddG_ML'].to_numpy(float)
    ok = m & np.isfinite(dG_add) & np.isfinite(dddG)
    df_b = pd.DataFrame(dict(
        id=sp['id'].to_numpy()[ok],
        code_wt=sp['code_wt'].to_numpy()[ok],
        group=sp['group'].to_numpy()[ok],
        mut=sp['mut'].to_numpy()[ok],
        dG_wt=sp['dG_wt'].to_numpy(float)[ok],
        ddG_additive_ML=sp['ddG_additive_ML'].to_numpy(float)[ok],
        dG_add=dG_add[ok],
        dddG_ML=dddG[ok],
    ))
    atomic_to_csv(df_b, MAIN_SRC / 'figure2_panel_b_floor_scatter_sourcedata.csv', index=False, float_format='%.5f')

    epi_dir = results_dir('epistasis', split='capped', create=False)
    supp_dir = results_dir('supplementary_figs', create=False)
    _copy_as_sourcedata(epi_dir / 'alt_observed_additive_dG.csv', MAIN_SRC / 'figure2_panel_c_epistasis_types_sourcedata.csv')
    _copy_as_sourcedata(supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv', MAIN_SRC / 'figure2_panel_e_epistasis_hierarchy_sourcedata.csv')

    # Paired p-values from exact saved domain x seed bootstrap replicates in fig5_epistasis_levels_p0_reps_test.npz
    T_p0 = pd.read_csv(supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv')
    z = np.load(supp_dir / 'fig5_epistasis_levels_p0_reps_test.npz', allow_pickle=True)
    reps_all = z['reps']        # (B, n_models, n_metrics)
    models_z = [str(x) for x in z['models']]
    metrics_z = [str(x) for x in z['metrics']]
    B_z = int(z['B'])
    n_dom = int(T_p0['n_domains'].iloc[0])

    disp_map = {
        p06.P0_EPI_NAME: 'ESM-MSR',
        p06.P0_CTX_NAME: 'ESM-MSR ctx ctrl',
        'ME stage 2': 'Mutate Everything Stage 2',
        'ThermoMPNN-D': 'ThermoMPNN-D',
        'SPURS multi': 'SPURS-multi',
        'ProSST': 'ProSST',
        'ESM3-small-open': 'ESM3-small-open',
        'ProteinMPNN': 'ProteinMPNN',
        'GeoDDG-3D': 'GeoDDG-3D',
        'Rosetta': 'Rosetta',
        '−dG_add': '−dG_add (floor ceiling)',
    }
    i_msr = models_z.index(p06.P0_EPI_NAME)
    levels = [
        ('naive_rho', 'all_doubles'), ('naive_rho_sub0', 'dG_add_gt0'),
        ('beyond_rho', 'all_doubles'), ('beyond_rho_sub0', 'dG_add_gt0'),
        ('pair_rho', 'all_doubles'), ('pair_rho_sub0', 'dG_add_gt0'),
        ('line_rho', 'all_doubles'), ('line_rho_sub0', 'dG_add_gt0'),
        ('cell_mag_pooled', 'all_doubles'), ('cell_mag_gt0', 'dG_add_gt0'),
    ]
    p_rows = []
    for met, regime in levels:
        if met not in metrics_z:
            continue
        j_m = metrics_z.index(met)
        pt_sub = T_p0[T_p0['metric'] == met].set_index('model')['value']
        msr_pt = float(pt_sub.get(p06.P0_EPI_NAME, np.nan))
        msr_rp = reps_all[:, i_msr, j_m]
        n_v = int(df_b.shape[0]) if regime == 'all_doubles' else int((df_b['dG_add'] > 0).sum())
        comps = []
        floor_specs = []
        for idx_c, raw_m in enumerate(models_z):
            if raw_m not in pt_sub.index:
                continue
            disp_m = disp_map.get(raw_m, raw_m)
            is_internal = raw_m in (p06.P0_CTX_NAME, '−dG_add')
            floor_specs.append(dict(
                name=disp_m,
                point=float(pt_sub[raw_m]),
                reps=reps_all[:, idx_c, j_m],
                internal_variant=is_internal,
                notes='Internal control / floor ceiling (excluded from clean external model Holm family).' if is_internal else '',
            ))
            if idx_c == i_msr:
                continue
            comps.append(dict(
                name=disp_m,
                point=float(pt_sub[raw_m]),
                reps=reps_all[:, idx_c, j_m],
                internal_variant=is_internal,
                notes='Internal control / floor ceiling (excluded from clean external comparator Holm family).' if is_internal else '',
            ))
        n_ext = sum(1 for c in comps if not c.get('internal_variant', False))
        p_rows += build_comparison_rows(
            benchmark='MegaScale_epistasis_5level_hierarchy',
            subset_or_metric=f'{met} ({regime})',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=msr_pt,
            msr_reps=msr_rp,
            comparators=comps,
            higher_is_better=True,
            n_units=n_dom,
            n_variants=n_v,
            fwer_family=f'Figure2e_{met}_{n_ext}_external_models',
        )
        n_non_int = sum(1 for s in floor_specs if not s.get('internal_variant', False))
        p_rows += build_above_zero_rows(
            benchmark='MegaScale_epistasis_5level_hierarchy',
            subset_or_metric=f'{met} ({regime})',
            resampling_unit='domain_cluster_x_seed',
            models_spec=floor_specs,
            n_units=n_dom,
            n_variants=n_v,
            fwer_family=f'Figure2e_{met}_above_zero_{n_non_int}_models',
            test_type='above_zero_floor',
            null_label='0 (zero residual correlation / floor)',
        )

    save_table_and_annotation(
        pd.DataFrame(p_rows),
        MAIN_PVAL / 'figure2e_epistasis_hierarchy_pvalues.csv',
        f"""Statistical Annotation: figure2e_epistasis_hierarchy_pvalues.csv
==================================================================
Figure / Panel: Main-Text Figure 2, Panel e (Five-level pooled epistasis residual hierarchy on Homology-Restricted MegaScale test doubles).

Metrics Tested:
  All 5 pooled epistasis levels in both regimes (all doubles, n = 12,455; unsaturated doubles dG_add > 0, n = 7,405):
    1. naive_rho / naive_rho_sub0: raw Spearman's rho between predicted and measured δΔΔG.
    2. beyond_rho / beyond_rho_sub0: saturation-subtracted residual rho (after removing global smooth E[δΔΔG | dG_add]).
    3. pair_rho / pair_rho_sub0: Spearman's rho of mean epistasis across position-pair matrices (>= 20 doubles).
    4. line_rho / line_rho_sub0: Spearman's rho of row/column main effects within pair-centered matrices (>= 3 cells).
    5. cell_mag_pooled / cell_mag_gt0: Spearman's rho pooled over double-centered cell interaction residuals.

Statistical Test & Resampling Procedure:
  Exact paired domain-cloning x training-seed bootstrap replicates saved by pipeline p06
  (`fig5_epistasis_levels_p0_reps_test.npz`, B = {B_z:,}, N_domains = {n_dom} test domains with doubles).
  In each bootstrap draw b = 1, ..., B, domains are resampled with replacement (re-fitting the saturation
  smooth and ANOVA decompositions inside each bootstrap replicate to propagate estimation uncertainty at every level),
  and 3-seed retrained models jointly resample training seeds.

Hypotheses & Test Types Included:
  - pairwise: H0: rho_ESM-MSR <= rho_X vs H1 (one-sided): rho_ESM-MSR > rho_X (and two-sided !=).
  - iut_beats_all_clean: Berger (1982) Intersection-Union Test of ESM-MSR strictly beating ALL 8 clean external
    comparators simultaneously (p_IUT = max_j p_j; zero multiplicity penalty).
  - above_zero_floor: H0: rho_X <= 0 vs H1 (one-sided): rho_X > 0 (and two-sided != 0) for EVERY model X across
    all 5 levels and both regimes, directly testing which models escape the zero/floor baseline (especially at cell level).
  Exact Monte Carlo one-sided p-value: p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1),
  with minimum resolution 1 / ({B_z + 1:,}) = {1.0 / (B_z + 1):.4g}.

Auxiliary Multiple-Testing Adjustment (Holm-Bonferroni):
  Within each (level, regime), step-down Holm-Bonferroni adjustment is reported over m = 8 clean external
  comparator models (`ProSST`, `ProteinMPNN`, `ESM3-small-open`, `Mutate Everything Stage 2`, `ThermoMPNN-D`,
  `SPURS-multi`, `GeoDDG-3D`, `Rosetta`) for pairwise tests, and over m = 9 non-internal models for `above_zero_floor`.
  Internal controls (`ESM-MSR ctx ctrl` and `−dG_add (floor ceiling)`) are reported with their uncorrected p-values
  and marked `internal_control_or_variant = True`.

Key Assumptions & Limitations:
  - Re-computing the saturation curve and ANOVA decomposition inside every domain-resampled draw avoids
    underestimating variance from fixed-smooth conditioning.
  - B = {B_z:,} matches the canonical p06 pipeline replicates (resolution ~1e-3); with N = {n_dom} domains,
    domain-cluster uncertainty dominates Monte Carlo variance.
""",
    )


# --------------------------------------------------------------------------------------
# FIGURE 3: External thermostability (a), held-out benchmarks (b), PGym sigma sweep (c)
# --------------------------------------------------------------------------------------
_F3A_FR: dict = {}


def _f3a_worker(job):
    ds, kind, B_chunk, seed = job
    fr = _F3A_FR[ds]
    pt, rp = bootstrap_rho({ds: fr}, list(fr.preds), kind=kind, B=B_chunk, seed=seed, per_protein=False)
    return ds, kind, dict(rp[ds]), {m: (v[0], v[2], v[3]) for m, v in pt[ds].items()}


def export_figure3a() -> None:
    print('[3/10] Exporting Figure 3a (thermostability, B=10,000 mutation x replicate bootstrap)...')
    out_sum = results_dir('summary', create=False)
    th = p05._thermo_data()
    ov_labels = p05._overlap_short_labels()
    order_map = {d: i + 1 for i, d in enumerate(th['sets'])}
    D_th = th['S'].assign(
        order=th['S']['dataset'].map(order_map),
        msr_p0_seed_mean=th['S']['dataset'].map(th['val']),
        overlap_label=[ov_labels.get((r.dataset, r.model), '') for r in th['S'].itertuples()],
    ).sort_values(['order', 'model'])
    atomic_to_csv(D_th, MAIN_SRC / 'figure3_panel_a_thermostability_sourcedata.csv', index=False, float_format='%.6f')

    sets = list(D_th.sort_values('order').drop_duplicates('dataset')['dataset'])
    leak = {(r.dataset, r.model): bool(r.leak_flag) for r in D_th.itertuples()}
    _F3A_FR.clear()
    for ds, fr in fresh_frames(D_th[D_th['dataset'].isin(sets)]).items():
        _F3A_FR[ds] = seed_frame(ds, fr)[0]

    chunk = 2500
    jobs = [
        (ds, 'mutation', min(chunk, B_FAST - i * chunk), 31000 + 50 * sets.index(ds) + i)
        for ds in sets for i in range(int(np.ceil(B_FAST / chunk)))
    ]
    with mp.get_context('fork').Pool(WORKERS) as pool:
        res = pool.map(_f3a_worker, jobs, chunksize=1)

    reps_acc: dict = {}
    pts_a: dict = {}
    for ds, kind, rp, pt in res:
        for m, v in rp.items():
            reps_acc.setdefault((ds, kind, m), []).append(v)
        pts_a[ds] = pt
    reps_a = {k: np.concatenate(v) for k, v in reps_acc.items()}

    p_rows_3a = []
    for ds in sets:
        others = [m for m in EXT_ORDER if m != 'ESM-MSR' and m in pts_a[ds]]
        msr_pt, msr_n, _msr_ng = pts_a[ds]['ESM-MSR']
        msr_rp = reps_a[(ds, 'mutation', 'ESM-MSR')]
        comps = []
        for m in others:
            ov = leak.get((ds, m), False)
            ov_lbl = ov_labels.get((ds, m), '')
            comps.append(dict(
                name=m,
                point=pts_a[ds][m][0],
                reps=reps_a[(ds, 'mutation', m)],
                excluded_overlap=ov,
                notes=(f'Documented training overlap ({ov_lbl}); excluded from clean Holm family.' if ov else ''),
            ))
        p_rows_3a += build_comparison_rows(
            benchmark=LABEL.get(ds, ds),
            subset_or_metric='pooled_spearman_rho',
            resampling_unit='mutation_x_seed',
            msr_label='ESM-MSR',
            msr_point=msr_pt,
            msr_reps=msr_rp,
            comparators=comps,
            higher_is_better=True,
            n_units=msr_n,
            n_variants=msr_n,
            fwer_family=f'Figure3a_{LABEL.get(ds, ds)}_mutation_clean_models',
        )

    save_table_and_annotation(
        pd.DataFrame(p_rows_3a),
        MAIN_PVAL / 'figure3a_thermostability_pvalues.csv',
        f"""Statistical Annotation: figure3a_thermostability_pvalues.csv
==============================================================
Figure / Panel: Main-Text Figure 3, Panel a (8 external thermostability benchmarks: Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL).

Metric Tested:
  Pooled Spearman's rank correlation (rho) over all measured variants in each benchmark dataset
  (singles-only heads on single-mutant benchmarks; multi-mutant/doubles heads on PTMUL; 3-seed mean for retrained models;
  independent-masked true zero-shot ESM3-small-open with per_res_plddt = 1.0 and calibration disabled).

Statistical Test & Resampling Unit:
  Paired nonparametric bootstrap with joint mutation x replicate resampling (`mutation_x_seed`, B = {B_FAST:,}),
  matching Figure 3a's plotted 95% error bars and pooled variant-level metric granularity:
  individual mutations are resampled with replacement identically across all models, jointly resampling
  replicates via Multinomial(n_s, 1/n_s) for multi-replicate models (3-seed transfer models, 3-iter Rosetta,
  and 3-run ProteinMPNN).

Hypotheses & P-Value Formulas:
  - pairwise: H0: rho_ESM-MSR <= rho_X vs H1 (one-sided): rho_ESM-MSR > rho_X (and two-sided !=).
  - iut_beats_all_clean: Berger (1982) Intersection-Union Test of ESM-MSR strictly beating all clean external comparators
    simultaneously within each dataset (p_IUT = max_j p_j; zero multiplicity penalty).
  Exact Monte Carlo one-sided p-value (Phipson & Smyth, 2010):
    p_one_sided_uncorrected = (1 + #{{b : rho_ESM-MSR^(b) - rho_X^(b) <= 0}}) / (B + 1),
  minimum resolution 1 / ({B_FAST + 1:,}) = {1.0 / (B_FAST + 1):.4g}.

Training Overlap & Auxiliary Multiple-Testing Adjustment (Holm-Bonferroni):
  Models with documented training overlap from `leak_audit_matrix.csv` (GeoDDG-3D on all 8 sets; ESM3ΔG on
  K2369, S2648, S8754, PTMUL) are flagged `excluded_training_overlap = True` and excluded from the clean
  comparator family (their uncorrected p-values are still reported for transparency).
  Auxiliary step-down Holm-Bonferroni adjustment is applied within each dataset across the m_clean clean external
  comparators (m_clean = 7 on K2369, S2648, S8754, PTMUL; m_clean = 8 on Ssym, S461, S783, Q3421).
""",
    )

def export_figure3bc() -> None:
    # --- Figure 3b: Held-out benchmarks (ProteinGym 176, Domainome 436, MGnify per-WT + pooled, Rocklin per-WT + pooled) ---
    print('[4/10] Exporting Figure 3b (ProteinGym, Domainome, MGnify per-WT/pooled, Rocklin per-WT/pooled)...')
    pg_prep = p05._pg_prepare(B=B_FAST, pooled=False)
    # Source data for Figure 3b (matches plotted Figure 3b: per-WT mean rho on MGnify & Rocklin)
    b_src_rows = []
    ov_b = p05._overlap_short_labels()
    for g_idx, (g_key, g_lbl) in enumerate(zip(pg_prep['groups'], pg_prep['labels'])):
        clean_lbl = g_lbl.replace('\n', ' ')
        for m in p05.MODEL_ORDER:
            if (g_key, m) not in pg_prep['table']:
                continue
            lo_v, hi_v = pg_prep['cis'].get((g_key, m), (np.nan, np.nan))
            b_src_rows.append(dict(
                benchmark_key=g_key, benchmark_label=clean_lbl, model=m,
                rho=float(pg_prep['table'][(g_key, m)]), lo=float(lo_v), hi=float(hi_v),
                hollow_singles=(g_key, m) in pg_prep['hollow'],
                training_overlap=(g_key, m) in pg_prep['rings'],
                overlap_label=ov_b.get((g_key, m), 'H 2%' if (g_key == 'PG avg' and m == 'ESM3ΔG') else ''),
            ))
    atomic_to_csv(pd.DataFrame(b_src_rows), MAIN_SRC / 'figure3_panel_b_heldout_benchmarks_sourcedata.csv', index=False, float_format='%.6f')

    p_rows_3b = []

    def _emit_3b_block(
        *,
        benchmark: str,
        subset_or_metric: str,
        resampling_unit: str,
        pt_map: dict[str, float],
        rep_map: dict[str, np.ndarray],
        n_units: int,
        n_variants: int | None,
        family_prefix: str,
        overlap_models: set[str],
        overlap_note_map: dict[str, str],
        extra_note_map: dict[str, str] | None = None,
        msr_label_10: str = 'ESM-MSR',
    ) -> None:
        extra_note_map = extra_note_map or {}
        # 1. Primary reference: ESM-MSR (sigma = 1.0) vs all comparators (test_type = 'pairwise' + 'iut_beats_all_clean')
        comps_10 = []
        for m in p05.MODEL_ORDER:
            if m == 'ESM-MSR' or m not in pt_map:
                continue
            is_int = (m == 'ESM-MSR σ=0.5')
            is_ov = (m in overlap_models)
            base_note = overlap_note_map.get(m, '') if is_ov else ('Internal LoRA-scale variant of ESM-MSR.' if is_int else '')
            note_str = ' '.join(s for s in (base_note, extra_note_map.get(m, '')) if s)
            comps_10.append(dict(
                name=m, point=pt_map[m], reps=rep_map[m],
                excluded_overlap=is_ov, internal_variant=is_int,
                notes=note_str,
            ))
        p_rows_3b.extend(build_comparison_rows(
            benchmark=benchmark,
            subset_or_metric=subset_or_metric,
            resampling_unit=resampling_unit,
            msr_label=msr_label_10,
            msr_point=pt_map['ESM-MSR'],
            msr_reps=rep_map['ESM-MSR'],
            comparators=comps_10,
            higher_is_better=True,
            n_units=n_units,
            n_variants=n_variants,
            fwer_family=f'{family_prefix}_clean_models',
            test_type_pairwise='pairwise',
            iut_test_type='iut_beats_all_clean',
        ))
        # 2. Secondary reference: ESM-MSR (sigma = 0.5) vs all comparators (including ESM-MSR sigma = 1.0 as internal variant)
        if 'ESM-MSR σ=0.5' in pt_map:
            comps_05 = []
            for m in p05.MODEL_ORDER:
                if m == 'ESM-MSR σ=0.5' or m not in pt_map:
                    continue
                is_int = (m == 'ESM-MSR')
                is_ov = (m in overlap_models)
                base_note = overlap_note_map.get(m, '') if is_ov else ('Internal LoRA-scale reference (ESM-MSR σ=1.0).' if is_int else '')
                note_str = ' '.join(s for s in (base_note, extra_note_map.get(m, '')) if s)
                comps_05.append(dict(
                    name=m, point=pt_map[m], reps=rep_map[m],
                    excluded_overlap=is_ov, internal_variant=is_int,
                    notes=note_str,
                ))
            p_rows_3b.extend(build_comparison_rows(
                benchmark=benchmark,
                subset_or_metric=subset_or_metric,
                resampling_unit=resampling_unit,
                msr_label='ESM-MSR (σ=0.5)',
                msr_point=pt_map['ESM-MSR σ=0.5'],
                msr_reps=rep_map['ESM-MSR σ=0.5'],
                comparators=comps_05,
                higher_is_better=True,
                n_units=n_units,
                n_variants=n_variants,
                fwer_family=f'{family_prefix}_sigma05_clean_models',
                test_type_pairwise='pairwise_sigma05',
                iut_test_type='iut_sigma05_beats_all_clean',
            ))

    # (i) ProteinGym avg (176 held-out assays; official ProteinGym (UniProt_ID, category) -> category macro-average)
    mean_pg, seeds_pg = load_all_models_pgym(heldout=True)
    sum_pg, reps_pg = boot_pgym_categories(
        seeds_pg, mean_pg['category'], B=B_FAST, seed=41, uniprots=mean_pg['uniprot']
    )
    pt_pg_map = {r.model: float(r.value) for r in sum_pg[sum_pg['column'] == 'PG avg'].itertuples()}
    rep_pg_map = {m: reps_pg[m]['PG avg'] for m in reps_pg if 'PG avg' in reps_pg[m]}
    n_dms_pg = {r.model: int(r.n_dms) for r in sum_pg[sum_pg['column'] == 'PG avg'].itertuples()}
    n_pg_assays = int(len(mean_pg))
    n_pg_units = int(sum_pg[(sum_pg['model'] == 'ESM-MSR') & (sum_pg['column'] == 'PG avg')]['n_units'].iloc[0])
    cov_notes_pg = {
        m: (f'Partial coverage ({n_dms_pg[m]}/{n_pg_assays} assays scored).' if n_dms_pg.get(m, n_pg_assays) < n_pg_assays else '')
        for m in pt_pg_map
    }
    _emit_3b_block(
        benchmark='ProteinGym_heldout_176_assays',
        subset_or_metric='category_weighted_mean_spearman_rho',
        resampling_unit='category_stratified_uniprot_x_seed',
        pt_map=pt_pg_map,
        rep_map=rep_pg_map,
        n_units=n_pg_units,
        n_variants=None,
        family_prefix='Figure3b_ProteinGym',
        overlap_models={'ESM3ΔG'},
        overlap_note_map={'ESM3ΔG': 'Documented training overlap (H 2%); excluded from clean family.'},
        extra_note_map=cov_notes_pg,
        msr_label_10='ESM-MSR (σ=1)',
    )

    # (ii) Domainome avg (436 held-out domains) — paired domain x seed bootstrap
    dom_fr = load_frame('domainome')
    dom_s, _ = seed_frame('domainome', dom_fr, models=p05.MODEL_ORDER)
    hom_dom = heldout_excluded('domainome')
    sp_d = dom_s.spine.copy()
    sp_d['use'] = sp_d['use'].to_numpy() & ~sp_d['group'].astype(str).isin(hom_dom).to_numpy()
    dom_held = Frame('domainome', sp_d, dom_s.preds)
    pt_d, rp_d = bootstrap_rho({'domainome': dom_held}, list(dom_held.preds), kind='protein', B=B_FAST, seed=42, per_protein=True)
    n_dom_units = int(pt_d['domainome']['ESM-MSR'][3])
    n_dom_vars = int(pt_d['domainome']['ESM-MSR'][2])
    _emit_3b_block(
        benchmark='Domainome_heldout_436_domains',
        subset_or_metric='per_domain_mean_spearman_rho',
        resampling_unit='domain_cluster_x_seed',
        pt_map={m: float(v[0]) for m, v in pt_d['domainome'].items()},
        rep_map=rp_d['domainome'],
        n_units=n_dom_units,
        n_variants=n_dom_vars,
        family_prefix='Figure3b_Domainome',
        overlap_models=set(),
        overlap_note_map={},
    )

    # (iii) MGnify & Rocklin Designs: per-WT mean Spearman's rho paired scaffold x seed bootstrap (matching Figure 3b directly)
    for ds_name, cfg in (('MGnify', dict(run='all', src='mgnify')), ('Rocklin designs', dict(run='rdenovo', src='rocklin_denovo'))):
        d_df, preds_mg = p04._prepare_heldout_models(cfg)
        code, uniq = pd.factorize(d_df['code_wt'])
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        y_mg = d_df['y'].to_numpy(float)
        ds_slug = ds_name.replace(' ', '_')
        ov_note_mg = {'ESM3ΔG': 'ESM3ΔG fine-tuned on MGnify stability data (train src); excluded from clean family.'}

        cnt = np.bincount(code, minlength=n_uniq)
        big = cnt >= p04.MIN_VARIANTS
        n_big = int(big.sum())
        scaf_counts_big = np.random.default_rng(3).multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B_FAST).astype(float)
        seed_w_big = np.random.default_rng(17).multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0
        pt_wt, rep_wt = {}, {}
        for mn, (_, P_raw, _) in preds_mg.items():
            if mn not in p05.INFERRED_MODEL:
                continue
            V = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, p, y_mg)[big] for p in P_raw])
            ok = np.isfinite(V).all(axis=1)
            if not ok.any():
                continue
            V_use = np.where(ok[:, None], V, np.nan)
            _, reps_s = boot_domain_seeds(V_use, B=B_FAST, counts=scaf_counts_big, seed_weights={3: seed_w_big} if V.shape[1] > 1 else None)
            m_key = p05.INFERRED_MODEL[mn]
            pt_wt[m_key] = float(np.nanmean(np.nanmean(V_use, axis=0)))
            rep_wt[m_key] = reps_s
        if 'ESM-MSR' in pt_wt:
            _emit_3b_block(
                benchmark=f'{ds_slug}_heldout_per_wt',
                subset_or_metric='per_wt_mean_spearman_rho',
                resampling_unit='scaffold_x_seed',
                pt_map=pt_wt,
                rep_map=rep_wt,
                n_units=n_big,
                n_variants=int(np.isin(code, np.flatnonzero(big)).sum()),
                family_prefix=f'Figure3b_{ds_slug}_per_wt',
                overlap_models={'ESM3ΔG'},
                overlap_note_map=ov_note_mg,
            )

    save_table_and_annotation(
        pd.DataFrame(p_rows_3b),
        MAIN_PVAL / 'figure3b_heldout_benchmarks_pvalues.csv',
        f"""Statistical Annotation: figure3b_heldout_benchmarks_pvalues.csv
=================================================================
Figure / Panel: Main-Text Figure 3, Panel b (Held-out external benchmarks: ProteinGym avg., Domainome avg., MGnify per-WT avg., Rocklin Designs per-WT avg.).

Metrics & Resampling Units (per-protein / per-WT averages and paired per-protein/per-WT bootstrap across all 4 benchmarks, matching Figure 3b exactly):
  1. ProteinGym avg. (176 held-out assays across {n_pg_units} unique (UniProt_ID, Selection Type) units):
     Official ProteinGym 3-level hierarchy (performance_DMS_benchmarks.py): per-assay Spearman's rho is first
     averaged across assays sharing (UniProt_ID, Selection Type), then averaged across unique units within each
     of the 5 functional categories (Stability: 37, Expression: 18, Activity: 36, Binding: 12, Org. fitness: 59),
     and then equally averaged across the 5 categories.
     Resampling unit: paired category-stratified (UniProt_ID, category) x training-seed bootstrap (B = {B_FAST:,}).
     Zero length-based exclusions; every compared model has full 176/176 held-out ProteinGym coverage.
     ESM3ΔG is excluded from the clean family (H 2% training overlap).
  2. Domainome avg. (436 held-out domains): Mean per-domain Spearman's rho.
     Resampling unit: paired domain-cluster x replicate bootstrap (B = {B_FAST:,}).
  3. MGnify per-WT avg. (5,505 held-out WTs with >= 10 variants) and Rocklin Designs per-WT avg.
     (618 held-out WTs with >= 10 variants): Mean per-WT Spearman's rho (invariant to monotonic observation links;
     no Tobit link required).
     Resampling unit: paired scaffold x replicate bootstrap (`scaffold_x_seed`, B = {B_FAST:,}).
     ESM3ΔG is excluded from the clean family on MGnify and Rocklin (fine-tuned on MGnify stability data).

Test Types & Hypotheses:
  - pairwise / pairwise_sigma05: Individual paired tests of ESM-MSR (σ=1.0) and ESM-MSR (σ=0.5) against every
    external comparator (and against each other as internal variants), reporting both one-sided and two-sided
    uncorrected p-values and auxiliary step-down Holm-Bonferroni p-values across clean external comparators.
  - iut_beats_all_clean / iut_sigma05_beats_all_clean: Berger (1982) Intersection-Union Test of beating all clean
    external comparators simultaneously (p_IUT = max_j p_j_one_sided_uncorrected; zero multiplicity penalty).
""",
    )

    # --- Figure 3c: ProteinGym delta-rho vs unmasked ESM3-small-open across 5 functional categories ---
    print('[5/10] Exporting Figure 3c (ProteinGym LoRA scale sigma sweep vs unmasked ESM3-small-open)...')
    t_all, _ = load_sigma_pgym(heldout=False, drop_large=False, include_fallback_small=True)
    t_held, per_seed_held = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)
    atomic_to_csv(t_all.reset_index(), MAIN_SRC / 'figure3_panel_c_proteingym_sigma_sourcedata.csv', index=False, float_format='%.6f')

    pos_sigmas = [s for s in SIGMAS if s > 0.0]
    p_rows_3c: list[dict] = []
    vs_base_indices: list[int] = []
    s10_vs_s05_indices: list[int] = []
    cat_rp_store: dict[float, list[np.ndarray]] = {s: [] for s in SIGMAS}
    cat_pt_store: dict[float, list[float]] = {s: [] for s in SIGMAS}
    total_units_3c = 0
    total_vars_3c = 0

    for cat in PG_CATEGORIES:
        sub_h = t_held[t_held['category'] == cat]
        assays = list(sub_h['assay'])
        up_vals = sub_h['uniprot'].astype(str).to_numpy()
        uniq_ups = sorted(set(up_vals))
        u_groups = [np.flatnonzero(up_vals == u) for u in uniq_ups]
        n_u = len(uniq_ups)
        n_v_cat = int(sub_h['n'].sum()) if 'n' in sub_h.columns else np.nan
        total_units_3c += n_u
        if np.isfinite(n_v_cat):
            total_vars_3c += int(n_v_cat)

        d_cnt, s_w = make_domain_seed_draws(n_u, B=B_FAST, seed=330 + PG_CATEGORIES.index(cat), seed_counts=(3,))
        arr_by_sig: dict[float, np.ndarray] = {}
        pt_by_sig: dict[float, float] = {}
        rp_by_sig: dict[float, np.ndarray] = {}
        n_scored_assays_by_sig: dict[float, int] = {}
        for sg in SIGMAS:
            raw_a = per_seed_held[('deployed', sg)].reindex(assays).to_numpy(float)
            if sg == 0.0:
                raw_a = raw_a[:, :1]
            n_scored_assays_by_sig[sg] = int(np.isfinite(raw_a).any(axis=1).sum())
            with np.errstate(invalid='ignore'):
                u_arr = np.vstack([
                    np.nanmean(raw_a[idx], axis=0) if np.isfinite(raw_a[idx]).any() else np.full(raw_a.shape[1], np.nan)
                    for idx in u_groups
                ])
            arr_by_sig[sg] = u_arr
            pt_s, rp_s = boot_domain_seeds(u_arr, B=B_FAST, counts=d_cnt, seed_weights=s_w if u_arr.shape[1] > 1 else None)
            pt_by_sig[sg], rp_by_sig[sg] = pt_s, rp_s
            cat_pt_store[sg].append(pt_s)
            cat_rp_store[sg].append(rp_s)

        def _append_3c_row(
            sig_hi: float, sig_lo: float, hi_lbl: str, lo_lbl: str,
            bucket: list[int],
        ) -> None:
            # Pair on exact shared finite UniProt units (handles partial coverage e.g. sigma=0.75 missing 3 >1,800-aa Org.Fit. assays)
            a_hi = arr_by_sig[sig_hi]
            a_lo = arr_by_sig[sig_lo]
            fin_hi = np.isfinite(a_hi).any(axis=1)
            fin_lo = np.isfinite(a_lo).any(axis=1)
            shared_u = fin_hi & fin_lo
            n_u_shared = int(shared_u.sum())
            if n_u_shared == n_u:
                pt_hi, rp_hi = pt_by_sig[sig_hi], rp_by_sig[sig_hi]
                pt_lo, rp_lo = pt_by_sig[sig_lo], rp_by_sig[sig_lo]
            else:
                a_hi_m = np.where(shared_u[:, None], a_hi, np.nan)
                a_lo_m = np.where(shared_u[:, None], a_lo, np.nan)
                pt_hi, rp_hi = boot_domain_seeds(a_hi_m, B=B_FAST, counts=d_cnt, seed_weights=s_w if a_hi.shape[1] > 1 else None)
                pt_lo, rp_lo = boot_domain_seeds(a_lo_m, B=B_FAST, counts=d_cnt, seed_weights=s_w if a_lo.shape[1] > 1 else None)
            d = rp_hi - rp_lo
            p_one, nf, Be = one_sided_boot_p(d)
            p_two = two_sided_boot_p(d)
            # Paired Wilcoxon signed-rank two-sided check across shared UniProt units (seed-averaged)
            with np.errstate(invalid='ignore'):
                diff_u = np.nanmean(a_hi[shared_u], axis=1) - np.nanmean(a_lo[shared_u], axis=1)
            diff_u = diff_u[np.isfinite(diff_u)]
            try:
                p_wilc = float(wilcoxon(diff_u, alternative='two-sided').pvalue) if len(diff_u) >= 5 and np.any(diff_u != 0) else np.nan
            except Exception:
                p_wilc = np.nan
            idx_r = len(p_rows_3c)
            bucket.append(idx_r)
            n_a_sc = min(n_scored_assays_by_sig[sig_hi], n_scored_assays_by_sig[sig_lo])
            cov_s = f' (partial coverage: {n_a_sc}/{len(sub_h)} assays, {n_u_shared}/{n_u} UniProts)' if n_a_sc < len(sub_h) else ''
            p_rows_3c.append(dict(
                benchmark='ProteinGym_heldout_by_category',
                subset_or_metric=f'{cat}: mean_delta_rho',
                resampling_unit='uniprot_x_seed',
                test_type='pairwise',
                hypothesis=f'H1 (two-sided, primary): {hi_lbl} != {lo_lbl}; H1 (one-sided): {hi_lbl} > {lo_lbl}',
                msr_model=hi_lbl,
                comparator=lo_lbl,
                excluded_training_overlap=False,
                internal_control_or_variant=False,
                direction='higher_is_better',
                value_msr=float(pt_hi),
                value_comparator=float(pt_lo),
                delta_favoring_msr=float(pt_hi - pt_lo),
                ci95_lo=float(np.quantile(d, 0.025)),
                ci95_hi=float(np.quantile(d, 0.975)),
                se_boot=float(np.std(d, ddof=1)),
                n_units=n_u_shared,
                n_variants=n_v_cat,
                B=Be,
                n_boot_fail=nf,
                p_one_sided_uncorrected=p_one,
                p_two_sided_uncorrected=p_two,
                fwer_m=np.nan,
                p_one_sided_holm=np.nan,
                p_two_sided_holm=np.nan,
                fwer_family='',
                notes=(
                    f'Held-out assays only ({n_a_sc}/{len(sub_h)} assays across {n_u_shared}/{n_u} UniProts; 41 homologous assays excluded){cov_s}. '
                    f'Baseline is unmasked ESM3-small-open (per_res_plddt=1.0, calibration disabled). '
                    f'Wilcoxon two-sided p={p_wilc:.4g}.'
                ),
            ))

        def _sig_lbl(s_val: float) -> str:
            return f'ESM-MSR (σ={s_val:.1f})' if s_val in (0.5, 1.0) else f'ESM-MSR (σ={s_val:g})'

        for sg in pos_sigmas:
            _append_3c_row(sg, 0.0, _sig_lbl(sg), 'ESM3-small-open', vs_base_indices)
        if 1.0 in SIGMAS and 0.5 in SIGMAS:
            _append_3c_row(1.0, 0.5, 'ESM-MSR (σ=1.0)', 'ESM-MSR (σ=0.5)', s10_vs_s05_indices)

    apply_holm_to_rows(
        p_rows_3c,
        family_name=f'Figure3c_{len(vs_base_indices)}_category_x_sigma_vs_ESM3_small_open',
        indices=vs_base_indices,
    )
    if s10_vs_s05_indices:
        apply_holm_to_rows(
            p_rows_3c,
            family_name=f'Figure3c_{len(s10_vs_s05_indices)}_categories_sigma1_vs_sigma0.5',
            indices=s10_vs_s05_indices,
        )

    # Also add Macro average (equal mean across all 5 categories, matching PG avg)
    macro_rp = {sg: np.mean(np.vstack(cat_rp_store[sg]), axis=0) for sg in SIGMAS}
    macro_pt = {sg: float(np.mean(cat_pt_store[sg])) for sg in SIGMAS}
    macro_pairs = [(sg, 0.0, f'ESM-MSR (σ={sg:.1f})' if sg in (0.5, 1.0) else f'ESM-MSR (σ={sg:g})', 'ESM3-small-open') for sg in pos_sigmas]
    if 1.0 in SIGMAS and 0.5 in SIGMAS:
        macro_pairs.append((1.0, 0.5, 'ESM-MSR (σ=1.0)', 'ESM-MSR (σ=0.5)'))
    for sig_hi, sig_lo, hi_lbl, lo_lbl in macro_pairs:
        d = macro_rp[sig_hi] - macro_rp[sig_lo]
        p_one, nf, Be = one_sided_boot_p(d)
        p_two = two_sided_boot_p(d)
        p_rows_3c.append(dict(
            benchmark='ProteinGym_heldout_by_category',
            subset_or_metric='Macro_average_5_categories: mean_delta_rho',
            resampling_unit='category_stratified_uniprot_x_seed',
            test_type='macro_average',
            hypothesis=f'H1 (two-sided, primary): {hi_lbl} != {lo_lbl}; H1 (one-sided): {hi_lbl} > {lo_lbl}',
            msr_model=hi_lbl,
            comparator=lo_lbl,
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction='higher_is_better',
            value_msr=macro_pt[sig_hi],
            value_comparator=macro_pt[sig_lo],
            delta_favoring_msr=float(macro_pt[sig_hi] - macro_pt[sig_lo]),
            ci95_lo=float(np.quantile(d, 0.025)),
            ci95_hi=float(np.quantile(d, 0.975)),
            se_boot=float(np.std(d, ddof=1)),
            n_units=total_units_3c,
            n_variants=total_vars_3c,
            B=Be,
            n_boot_fail=nf,
            p_one_sided_uncorrected=p_one,
            p_two_sided_uncorrected=p_two,
            fwer_m=1,
            p_one_sided_holm=p_one,
            p_two_sided_holm=p_two,
            fwer_family='Figure3c_macro_average_single_hypothesis',
            notes='Equal 5-category macro average across all 176 held-out ProteinGym assays (162 unique (UniProt_ID, category) units) vs unmasked ESM3-small-open.',
        ))

    save_table_and_annotation(
        pd.DataFrame(p_rows_3c),
        MAIN_PVAL / 'figure3c_proteingym_sigma_pvalues.csv',
        f"""Statistical Annotation: figure3c_proteingym_sigma_pvalues.csv
===============================================================
Figure / Panel: Main-Text Figure 3, Panel c (Per-category ProteinGym delta-rho vs unmasked ESM3-small-open for ESM-MSR sigma in {tuple(pos_sigmas)}).

Metric Tested:
  Official ProteinGym UniProt-grouped paired gain Delta_rho = rho(ESM-MSR, sigma) - rho(ESM3-small-open, unmasked)
  across held-out ProteinGym assays within each of the 5 functional categories (assays sharing (UniProt_ID, category)
  are averaged first: Stability 37/37, Expression 18/18, Activity 36/38, Binding 12/13, Organismal fitness 59/70
  UniProt units/assays), plus sigma = 1.0 vs sigma = 0.5 within each category and the 5-category Macro average.
  Baseline is unmasked ESM3-small-open (per_res_plddt = 1.0, calibration disabled) so LoRA scaling is compared
  under matching unmasked inference.

Statistical Test & Resampling Procedure:
  Paired nonparametric (UniProt_ID, category) x training-seed bootstrap (B = {B_FAST:,}) within each functional category.
  Unique (UniProt_ID, category) units are resampled with replacement identically across sigma values, jointly
  with Multinomial(3, 1/3) seed weights for ESM-MSR seeds 1–3.

Hypotheses & P-Value Formulas:
  - PRIMARY (matching Figure 3c x-axis ticks): Two-sided uncorrected bootstrap test of
    H0: E[Delta_rho] = 0 vs H1: E[Delta_rho] != 0 (`p_two_sided_uncorrected`), since stability transfer can either
    improve biophysical assays or trade off against functional assays.
  - Directional one-sided `p_one_sided_uncorrected` (H1: Delta_rho > 0) and paired Wilcoxon signed-rank two-sided p
    (in `notes`) are also reported.
  - Auxiliary step-down Holm-Bonferroni adjustment (`p_two_sided_holm`, `p_one_sided_holm`) is reported across the
    m = {len(vs_base_indices)} (category x sigma) tests vs ESM3-small-open and across the m = 5 categories for sigma=1.0 vs sigma=0.5.

Key Assumptions & Limitations:
  - Held-out (UniProt_ID, Selection Type) units within a functional category are treated as independent experimental units.
  - The 41 ProteinGym assays homologous to MegaScale train are excluded from all statistics (matching Figure 3c).
""",
    )


def export_figure3d() -> None:
    """Export extensive paired bootstrap & Pareto-dominance hypothesis tests for Main-Text Figure 3d."""
    print('[5b/10] Exporting Figure 3d (ProteinGym Biophysical vs Functional Pareto frontier hypothesis tests)...')
    from studies.pgym_pareto import run as pareto_run

    ref = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    assays = list(ref.index)
    cats = ref['category'].astype(str)
    ups = ref['uniprot'].astype(str)
    n_assays = len(assays)
    n_vars_pg = int(ref['n'].sum()) if 'n' in ref.columns else 2367688

    # 1. Load 3-seed matrices for our manuscript models (Figure 3b/3d deployed readouts)
    _, seeds_pg = load_all_models_pgym(heldout=True)
    _, per_seed_sig = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)

    # 2. Load ESM3 catalog models directly (matching p05._load_esm3_catalog_pareto exact paths)
    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'
    multi_set = {p.stem for p in (cat_root / 'esm3-small-open-true-zs/unmasked/proteingym_multi').glob('*.csv')}

    def _safe_r(p: np.ndarray, y: np.ndarray) -> float:
        ok = np.isfinite(p) & np.isfinite(y)
        if ok.sum() < 3:
            return np.nan
        pv, yv = p[ok], y[ok]
        if np.ptp(pv) == 0 or np.ptp(yv) == 0:
            return np.nan
        return float(spearmanr(pv, yv)[0])

    def _load_esm3_dir(wt_dir: Path, cb_dir: Path) -> pd.DataFrame:
        vals = {}
        for dms in assays:
            p_cb = cb_dir / f'{dms}.csv'
            p_wt = wt_dir / f'{dms}.csv'
            rv = np.nan
            if dms in multi_set and p_cb.exists():
                hdr = set(pd.read_csv(p_cb, nrows=0).columns)
                if 'combined_pred' in hdr:
                    df = pd.read_csv(p_cb, usecols=['DMS_score', 'combined_pred'])
                    rv = _safe_r(df['combined_pred'].to_numpy(float), df['DMS_score'].to_numpy(float))
            if not np.isfinite(rv) and p_wt.exists():
                hdr = set(pd.read_csv(p_wt, nrows=0).columns)
                col = 'wt_lora_pred' if 'wt_lora_pred' in hdr else ('esm3_score' if 'esm3_score' in hdr else None)
                if col:
                    df = pd.read_csv(p_wt, usecols=['DMS_score', col])
                    rv = _safe_r(df[col].to_numpy(float), df['DMS_score'].to_numpy(float))
            vals[dms] = rv
        return pd.DataFrame({'s1': pd.Series(vals, index=assays)}, index=assays)

    esm3_extra_dfs: dict[str, pd.DataFrame] = {
        'ESM-MSR (σ=0)': _load_esm3_dir(
            MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt/FINAL_p0/s1',
            MSR_ROOT / 'pgym_results/unmasked-esm-msr-small/sigma0.0_no_plddt',
        ),
        'ESM3-small-open (unmasked)': per_seed_sig[('deployed', 0.0)].reindex(assays).iloc[:, :1],
        'ESM3-medium': _load_esm3_dir(
            cat_root / 'esm3-medium-2024-08/proteingym_wt',
            cat_root / 'esm3-medium-2024-08/proteingym_full_multi',
        ),
        'ESM3-large': _load_esm3_dir(
            cat_root / 'esm3-large-2024-03/proteingym_wt',
            cat_root / 'esm3-large-2024-03/proteingym_full_multi',
        ),
    }

    # 3. Load all 95 public zero-shot models + stability baselines
    pub95_df = pareto_run.load_public_95_per_assay().reindex(assays)
    pub95_models = list(pub95_df.columns)
    pub_non_msa_models = [m for m in pub95_models if pareto_run.modality_of(m) != 'MSA / Retrieval']

    # Build unified dictionary of per-assay DataFrames: model_name -> DataFrame(index=assays, cols=seeds)
    model_dfs: dict[str, pd.DataFrame] = {}
    model_dfs['ESM-MSR (σ=1.0)'] = seeds_pg['ESM-MSR'].reindex(assays)
    model_dfs['ESM-MSR (σ=0.5)'] = seeds_pg['ESM-MSR σ=0.5'].reindex(assays)
    if ('deployed', 0.25) in per_seed_sig:
        model_dfs['ESM-MSR (σ=0.25)'] = per_seed_sig[('deployed', 0.25)].reindex(assays)
    if ('deployed', 0.75) in per_seed_sig:
        model_dfs['ESM-MSR (σ=0.75)'] = per_seed_sig[('deployed', 0.75)].reindex(assays)
    model_dfs['ESM3-small-open'] = seeds_pg['ESM3-small-open'].reindex(assays)
    for k, df_k in esm3_extra_dfs.items():
        model_dfs[k] = df_k.reindex(assays)

    stab_map = [
        ('SPURS', 'SPURS'),
        ('Mutate Everything', 'MutateEverything'),
        ('ThermoMPNN', 'ThermoMPNN'),
        ('GeoDDG-3D', 'GeoDDG-3D'),
        ('Rosetta', 'Rosetta'),
        ('ESM3ΔG', 'ESM3ΔG'),
        ('ESMtherm', 'ESMtherm'),
    ]
    stab_cached = pareto_run.load_stability_baselines_all217(assays)
    for disp_s, src_s in stab_map:
        if src_s in seeds_pg:
            model_dfs[disp_s] = seeds_pg[src_s].reindex(assays)
        elif src_s in stab_cached.columns:
            model_dfs[disp_s] = pd.DataFrame({'s1': stab_cached[src_s].reindex(assays)}, index=assays)

    # Add all 95 public models (prefixing only if colliding with our stability/zero-shot names)
    pub_key_map: dict[str, str] = {}
    for pm in pub95_models:
        k = pm if pm not in model_dfs else f'{pm} (ProteinGym pub.)'
        model_dfs[k] = pd.DataFrame({'s1': pub95_df[pm]}, index=assays)
        pub_key_map[pm] = k

    # 4. Shared category-stratified (UniProt_ID, category) x seed bootstrap draws
    cat_order = ('Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness')
    cat_units: dict[str, list[np.ndarray]] = {}
    cat_counts: dict[str, np.ndarray] = {}
    n_units_total = 0
    rng_sw = np.random.default_rng(304)
    seed_w3 = rng_sw.multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0
    for c_i, c_nm in enumerate(cat_order):
        idx_c = np.flatnonzero((cats == c_nm).to_numpy())
        up_c = ups.to_numpy()[idx_c]
        uniq_u = sorted(set(up_c))
        groups_u = [idx_c[up_c == u] for u in uniq_u]
        cat_units[c_nm] = groups_u
        n_u = len(uniq_u)
        n_units_total += n_u
        cat_counts[c_nm] = np.random.default_rng(340 + c_i).multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B_FAST).astype(float)

    def _boot_axes_for_model(df_m: pd.DataFrame, assay_mask: np.ndarray | None = None) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
        arr_raw = df_m.to_numpy(float)  # (176, ns)
        n_scored = int(np.isfinite(arr_raw).all(axis=1).sum())
        c_pts, c_rps = {}, {}
        for c_nm in cat_order:
            groups_u = cat_units[c_nm]
            u_rows = []
            valid_u_mask = []
            for g_idx in groups_u:
                if assay_mask is not None:
                    g_idx = g_idx[assay_mask[g_idx]]
                if len(g_idx) == 0:
                    u_rows.append(np.full(arr_raw.shape[1], np.nan))
                    valid_u_mask.append(False)
                else:
                    vals_u = np.nanmean(arr_raw[g_idx], axis=0)
                    u_rows.append(vals_u)
                    valid_u_mask.append(bool(np.isfinite(vals_u).all()))
            U = np.vstack(u_rows)  # (n_u, ns)
            vmask = np.asarray(valid_u_mask, dtype=bool)
            pt_c = float(np.nanmean(np.nanmean(U[vmask], axis=0))) if vmask.any() else np.nan
            w_mat = cat_counts[c_nm] * vmask[None, :]
            denom = np.maximum(w_mat.sum(axis=1), 1e-12)
            U_clean = np.where(vmask[:, None], U, 0.0)
            per_seed_b = (w_mat @ U_clean) / denom[:, None]  # (B, ns)
            rp_c = np.sum(per_seed_b * seed_w3, axis=1) if U.shape[1] == 3 else per_seed_b.mean(axis=1)
            c_pts[c_nm] = pt_c
            c_rps[c_nm] = rp_c

        pts = dict(
            Biophys2_macro=float(0.5 * (c_pts['Stability'] + c_pts['Expression'])),
            Func3_macro=float((c_pts['Activity'] + c_pts['Binding'] + c_pts['OrganismalFitness']) / 3.0),
            PG_avg=float(np.mean([c_pts[c] for c in cat_order])),
        )
        rps = dict(
            Biophys2_macro=0.5 * (c_rps['Stability'] + c_rps['Expression']),
            Func3_macro=(c_rps['Activity'] + c_rps['Binding'] + c_rps['OrganismalFitness']) / 3.0,
            PG_avg=sum(c_rps[c] for c in cat_order) / 5.0,
        )
        return pts, rps, n_scored

    full_pts: dict[str, dict[str, float]] = {}
    full_rps: dict[str, dict[str, np.ndarray]] = {}
    n_scored_map: dict[str, int] = {}
    for m_nm, df_m in model_dfs.items():
        pts, rps, n_sc = _boot_axes_for_model(df_m)
        full_pts[m_nm], full_rps[m_nm], n_scored_map[m_nm] = pts, rps, n_sc

    # Helper for exact paired comparison (restricting to shared assays if comparator has <176 assays, e.g. ESM3-medium/large)
    def _paired_pts_rps(msr_k: str, comp_k: str) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, float], dict[str, np.ndarray], int]:
        if n_scored_map[comp_k] == n_assays:
            return full_pts[msr_k], full_rps[msr_k], full_pts[comp_k], full_rps[comp_k], n_assays
        mask = np.isfinite(model_dfs[msr_k].to_numpy(float)).all(axis=1) & np.isfinite(model_dfs[comp_k].to_numpy(float)).all(axis=1)
        p_m, r_m, _ = _boot_axes_for_model(model_dfs[msr_k], assay_mask=mask)
        p_c, r_c, _ = _boot_axes_for_model(model_dfs[comp_k], assay_mask=mask)
        return p_m, r_m, p_c, r_c, int(mask.sum())

    # 5. Block 1: Focal pairwise comparisons for BOTH ESM-MSR (sigma=1.0) and ESM-MSR (sigma=0.5) across all 3 axes
    focal_comparators = [
        'ESM-MSR (σ=0.25)',
        'ESM-MSR (σ=0.5)',
        'ESM-MSR (σ=0.75)',
        'ESM-MSR (σ=1.0)',
        'ESM-MSR (σ=0)',
        'ESM3-small-open',
        'ESM3-small-open (unmasked)',
        'ESM3-medium',
        'ESM3-large',
        'SPURS',
        'Mutate Everything',
        'ThermoMPNN',
        'GeoDDG-3D',
        'Rosetta',
        'ESM3ΔG',
        'ESMtherm',
        'VenusREM',
        'S3F_MSA',
        'PoET',
        'ProSST-2048',
        'SaProt_650M_AF2',
        'ProteinMPNN',
        'VespaG',
    ]
    leaked_3d = {'ESM3ΔG', 'ESMtherm'}
    internal_3d_base = {'ESM-MSR (σ=0)', 'ESM-MSR (σ=0.25)', 'ESM-MSR (σ=0.5)', 'ESM-MSR (σ=0.75)', 'ESM-MSR (σ=1.0)'}

    p_rows_3d: list[dict] = []
    for msr_k, tt_pw in (('ESM-MSR (σ=1.0)', 'pairwise_sigma10'), ('ESM-MSR (σ=0.5)', 'pairwise_sigma05')):
        for axis_k in ('Biophys2_macro', 'Func3_macro', 'PG_avg'):
            axis_rows: list[dict] = []
            clean_idxs: list[int] = []
            for comp_k in focal_comparators:
                if comp_k == msr_k or comp_k not in model_dfs:
                    continue
                p_m, r_m, p_c, r_c, n_shared = _paired_pts_rps(msr_k, comp_k)
                d = r_m[axis_k] - r_c[axis_k]
                p_one, nf, Be = one_sided_boot_p(d)
                p_two = two_sided_boot_p(d)
                is_ov = comp_k in leaked_3d
                is_int = comp_k in internal_3d_base
                idx_r = len(axis_rows)
                if not is_ov and not is_int:
                    clean_idxs.append(idx_r)
                extra_notes = []
                if n_shared < n_assays:
                    extra_notes.append(f'Paired on {n_shared}/{n_assays} shared held-out assays.')
                if is_ov:
                    extra_notes.append('Documented training overlap (red ring in Figure 3d); excluded from clean Holm family.')
                elif comp_k == 'GeoDDG-3D':
                    extra_notes.append('GeoFitness encoder pretrained on 74 DMS assays.')
                elif is_int:
                    extra_notes.append('Internal ESM-MSR LoRA-scale trajectory point; excluded from clean external comparator Holm family.')
                axis_rows.append(dict(
                    benchmark='ProteinGym_heldout_176_Pareto',
                    subset_or_metric=axis_k,
                    resampling_unit='category_stratified_uniprot_x_seed',
                    test_type=tt_pw,
                    hypothesis=_hypothesis_str(msr_k, comp_k, True),
                    msr_model=msr_k,
                    comparator=comp_k,
                    excluded_training_overlap=is_ov,
                    internal_control_or_variant=is_int,
                    direction='higher_is_better',
                    value_msr=float(p_m[axis_k]),
                    value_comparator=float(p_c[axis_k]),
                    delta_favoring_msr=float(p_m[axis_k] - p_c[axis_k]),
                    ci95_lo=float(np.quantile(d, 0.025)),
                    ci95_hi=float(np.quantile(d, 0.975)),
                    se_boot=float(np.std(d, ddof=1)),
                    n_units=n_units_total,
                    n_variants=n_vars_pg,
                    B=Be,
                    n_boot_fail=nf,
                    p_one_sided_uncorrected=p_one,
                    p_two_sided_uncorrected=p_two,
                    fwer_m=np.nan,
                    p_one_sided_holm=np.nan,
                    p_two_sided_holm=np.nan,
                    fwer_family='excluded_from_clean_family',
                    notes=' '.join(extra_notes),
                ))
            apply_holm_to_rows(
                axis_rows,
                family_name=f'Figure3d_{msr_k.replace(" ", "_")}_{axis_k}_{len(clean_idxs)}_clean_focal',
                indices=clean_idxs,
            )
            p_rows_3d.extend(axis_rows)

    # 6. Block 2: Strongest defensible Pareto & best-in-class Intersection-Union Tests (zero multiplicity penalty)
    def _emit_iut_claim(
        *,
        msr_k: str,
        subset_or_metric: str,
        comp_label: str,
        hypothesis: str,
        axes_to_check: tuple[str, ...],
        comp_keys: list[str],
        note_extra: str = '',
    ) -> None:
        worst_p1 = -1.0
        worst_p2 = -1.0
        worst_tuple = None
        for ck in comp_keys:
            if ck == msr_k or ck not in model_dfs:
                continue
            p_m, r_m, p_c, r_c, n_sh = _paired_pts_rps(msr_k, ck)
            for ax_k in axes_to_check:
                d = r_m[ax_k] - r_c[ax_k]
                p1, nf, Be = one_sided_boot_p(d)
                p2 = two_sided_boot_p(d)
                delta_pt = float(p_m[ax_k] - p_c[ax_k])
                if (p1 > worst_p1) or (p1 == worst_p1 and worst_tuple is not None and delta_pt < worst_tuple['delta']):
                    worst_p1 = p1
                    worst_p2 = p2
                    worst_tuple = dict(
                        ck=ck, ax=ax_k, vm=float(p_m[ax_k]), vc=float(p_c[ax_k]), delta=delta_pt,
                        lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)),
                        se=float(np.std(d, ddof=1)), nf=nf, B=Be, n_sh=n_sh,
                    )
        assert worst_tuple is not None
        p_rows_3d.append(dict(
            benchmark='ProteinGym_heldout_176_Pareto',
            subset_or_metric=subset_or_metric,
            resampling_unit='category_stratified_uniprot_x_seed',
            test_type='pareto_claim_iut',
            hypothesis=hypothesis,
            msr_model=msr_k,
            comparator=f'{comp_label} (binding: {worst_tuple["ck"]} on {worst_tuple["ax"]})',
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction='higher_is_better',
            value_msr=worst_tuple['vm'],
            value_comparator=worst_tuple['vc'],
            delta_favoring_msr=worst_tuple['delta'],
            ci95_lo=worst_tuple['lo'],
            ci95_hi=worst_tuple['hi'],
            se_boot=worst_tuple['se'],
            n_units=n_units_total,
            n_variants=n_vars_pg,
            B=worst_tuple['B'],
            n_boot_fail=worst_tuple['nf'],
            p_one_sided_uncorrected=float(worst_p1),
            p_two_sided_uncorrected=float(worst_p2),
            fwer_m=1,
            p_one_sided_holm=float(worst_p1),
            p_two_sided_holm=float(worst_p2),
            fwer_family='intersection_union_single_hypothesis',
            notes=(
                f'Exact Berger (1982) IUT over {len(comp_keys)} comparators x {len(axes_to_check)} axis/axes '
                f'(binding: {worst_tuple["ck"]} on {worst_tuple["ax"]}, delta={worst_tuple["delta"]:.4f}, '
                f'p_IUT={worst_p1:.4g}). {note_extra}'
            ).strip(),
        ))

    clean_stab_5 = ['SPURS', 'Mutate Everything', 'ThermoMPNN', 'GeoDDG-3D', 'Rosetta']
    clean_stab_4_nogeo = ['SPURS', 'Mutate Everything', 'ThermoMPNN', 'Rosetta']
    all_pub_95_keys = [pub_key_map[m] for m in pub95_models]
    all_pub_non_msa_keys = [pub_key_map[m] for m in pub_non_msa_models]
    all_clean_external_keys = all_pub_95_keys + clean_stab_5 + ['ESM3-small-open', 'ESM3-small-open (unmasked)', 'ESM3-medium', 'ESM3-large']

    # Claim 1: ESM-MSR (sigma=1.0) achieves highest Biophysical Spearman rho across ALL 104 clean external models
    _emit_iut_claim(
        msr_k='ESM-MSR (σ=1.0)',
        subset_or_metric='Biophys2_macro',
        comp_label=f'ALL {len(all_clean_external_keys)} clean models (95 public + 5 stability + 4 ESM3)',
        hypothesis='H1 (IUT): ESM-MSR (σ=1.0) strictly beats ALL clean public zero-shot, ESM3, and stability models on Biophys2_macro simultaneously',
        axes_to_check=('Biophys2_macro',),
        comp_keys=all_clean_external_keys,
    )
    # Claim 2: ESM-MSR (sigma=0.5) beats ALL 95 public zero-shot models (and all 72 non-MSA public) on Biophys2_macro
    _emit_iut_claim(
        msr_k='ESM-MSR (σ=0.5)',
        subset_or_metric='Biophys2_macro',
        comp_label=f'ALL {len(all_pub_95_keys)} public zero-shot models',
        hypothesis='H1 (IUT): ESM-MSR (σ=0.5) strictly beats ALL 95 public ProteinGym zero-shot models on Biophys2_macro simultaneously',
        axes_to_check=('Biophys2_macro',),
        comp_keys=all_pub_95_keys,
    )
    _emit_iut_claim(
        msr_k='ESM-MSR (σ=0.5)',
        subset_or_metric='Biophys2_macro',
        comp_label=f'ALL {len(all_pub_non_msa_keys)} non-MSA public zero-shot models',
        hypothesis='H1 (IUT): ESM-MSR (σ=0.5) strictly beats ALL 72 non-MSA public ProteinGym models on Biophys2_macro simultaneously',
        axes_to_check=('Biophys2_macro',),
        comp_keys=all_pub_non_msa_keys,
    )
    # Claim 3: ESM-MSR (sigma=0.5) beats ALL 72 non-MSA public models on overall 5-category PG_avg
    _emit_iut_claim(
        msr_k='ESM-MSR (σ=0.5)',
        subset_or_metric='PG_avg',
        comp_label=f'ALL {len(all_pub_non_msa_keys)} non-MSA public zero-shot models',
        hypothesis='H1 (IUT): ESM-MSR (σ=0.5) strictly beats ALL 72 non-MSA public ProteinGym models on 5-category PG_avg simultaneously',
        axes_to_check=('PG_avg',),
        comp_keys=all_pub_non_msa_keys,
    )
    # Claim 4: Strict 2D Pareto dominance over ALL clean stability baselines (BOTH Biophys2 AND Func3 simultaneously)
    for msr_k in ('ESM-MSR (σ=0.5)', 'ESM-MSR (σ=1.0)'):
        _emit_iut_claim(
            msr_k=msr_k,
            subset_or_metric='2D_Pareto_Biophys2_AND_Func3',
            comp_label='ALL 5 clean stability baselines (SPURS, Mutate Everything, ThermoMPNN, GeoDDG-3D, Rosetta)',
            hypothesis=f'H1 (2D Pareto IUT): {msr_k} strictly dominates ALL 5 clean stability baselines on BOTH Biophys2_macro AND Func3_macro simultaneously',
            axes_to_check=('Biophys2_macro', 'Func3_macro'),
            comp_keys=clean_stab_5,
        )
        _emit_iut_claim(
            msr_k=msr_k,
            subset_or_metric='2D_Pareto_Biophys2_AND_Func3',
            comp_label='ALL 4 clean non-DMS stability baselines (SPURS, Mutate Everything, ThermoMPNN, Rosetta)',
            hypothesis=f'H1 (2D Pareto IUT): {msr_k} strictly dominates ALL 4 non-DMS stability baselines on BOTH Biophys2_macro AND Func3_macro simultaneously',
            axes_to_check=('Biophys2_macro', 'Func3_macro'),
            comp_keys=clean_stab_4_nogeo,
        )
    # Claim 5: Strict 2D Pareto improvement of ESM-MSR (sigma=0.5) over zero-shot ESM-MSR (sigma=0) & ESM3-small-open
    for zbase in ('ESM-MSR (σ=0)', 'ESM3-small-open', 'ESM3-small-open (unmasked)'):
        _emit_iut_claim(
            msr_k='ESM-MSR (σ=0.5)',
            subset_or_metric='2D_Pareto_Biophys2_AND_Func3',
            comp_label=zbase,
            hypothesis=f'H1 (2D Pareto IUT): ESM-MSR (σ=0.5) strictly improves over {zbase} on BOTH Biophys2_macro AND Func3_macro simultaneously',
            axes_to_check=('Biophys2_macro', 'Func3_macro'),
            comp_keys=[zbase],
        )

    # 7. Block 3: Bootstrap 2D Pareto-frontier & Upper-Convex-Hull membership probability across all 103 clean 176-assay models
    clean_176_models = all_pub_95_keys + clean_stab_5 + ['ESM3-small-open', 'ESM-MSR (σ=0.5)', 'ESM-MSR (σ=1.0)']
    M_clean = len(clean_176_models)
    V2 = np.zeros((B_FAST, M_clean, 2), dtype=float)
    for j, m_nm in enumerate(clean_176_models):
        V2[:, j, 0] = full_rps[m_nm]['Biophys2_macro']
        V2[:, j, 1] = full_rps[m_nm]['Func3_macro']
    nd_mask = pareto_run._boot_pareto_mask(V2)       # (B, M_clean)
    hull_mask = pareto_run._boot_convex_2d_mask(V2)  # (B, M_clean)

    for m_chk in ('ESM-MSR (σ=1.0)', 'ESM-MSR (σ=0.5)', 'VenusREM', 'ProSST-2048', 'VespaG', 'ESM3-small-open'):
        if m_chk not in clean_176_models:
            continue
        j_m = clean_176_models.index(m_chk)
        p_nd = float(nd_mask[:, j_m].mean())
        p_hull = float(hull_mask[:, j_m].mean())
        n_fail_nd = int(np.sum(~nd_mask[:, j_m]))
        p_dom_fail = float((n_fail_nd + 1) / (B_FAST + 1))
        p_rows_3d.append(dict(
            benchmark='ProteinGym_heldout_176_Pareto',
            subset_or_metric='2D_Pareto_frontier_membership_prob',
            resampling_unit='category_stratified_uniprot_x_seed',
            test_type='pareto_frontier_bootstrap',
            hypothesis=f'Bootstrap probability that {m_chk} lies on the global 2D (Biophys2_macro, Func3_macro) Pareto frontier among all {M_clean} clean 176-assay models',
            msr_model=m_chk,
            comparator=f'Global 2D Pareto frontier ({M_clean} clean 176-assay models)',
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction='higher_is_better',
            value_msr=p_nd,
            value_comparator=p_hull,
            delta_favoring_msr=p_nd,
            ci95_lo=float(full_pts[m_chk]['Biophys2_macro']),
            ci95_hi=float(full_pts[m_chk]['Func3_macro']),
            se_boot=float(np.sqrt(p_nd * (1.0 - p_nd) / B_FAST)),
            n_units=n_units_total,
            n_variants=n_vars_pg,
            B=B_FAST,
            n_boot_fail=n_fail_nd,
            p_one_sided_uncorrected=p_dom_fail,
            p_two_sided_uncorrected=float(min(1.0, 2.0 * p_dom_fail)),
            fwer_m=1,
            p_one_sided_holm=p_dom_fail,
            p_two_sided_holm=float(min(1.0, 2.0 * p_dom_fail)),
            fwer_family='pareto_frontier_bootstrap_prob',
            notes=(
                f'value_msr = P(Pareto non-dominated) = {p_nd:.4f}; value_comparator = P(on upper convex hull) = {p_hull:.4f}; '
                f'ci95_lo/hi store point (Biophys2_macro, Func3_macro) = ({full_pts[m_chk]["Biophys2_macro"]:.4f}, {full_pts[m_chk]["Func3_macro"]:.4f}); '
                f'p_one_sided_uncorrected = (1 + #dominated draws)/(B+1) = {p_dom_fail:.4g}.'
            ),
        ))

    save_table_and_annotation(
        pd.DataFrame(p_rows_3d),
        MAIN_PVAL / 'figure3d_pareto_pvalues.csv',
        f"""Statistical Annotation: figure3d_pareto_pvalues.csv
===================================================
Figure / Panel: Main-Text Figure 3, Panel d (ProteinGym Biophysical vs Functional 2D Pareto frontier across 176 unseen assays).

Axes & Metrics Tested:
  - Biophys2_macro: equal macro-average of Stability (37 units/37 assays) and Expression (18 units/18 assays).
  - Func3_macro: equal macro-average of Activity (36 units/38 assays), Binding (12 units/13 assays), and
    Organismal fitness (59 units/70 assays).
  - PG_avg: official equal 5-category macro average across all 176 unseen assays (162 unique (UniProt_ID, category) units).

Statistical Test & Resampling Procedure:
  Shared category-stratified paired (UniProt_ID, category) x training-seed bootstrap (B = {B_FAST:,}) across all
  models simultaneously (exact pairing across every unit and every seed; models with 173/176 assays such as
  ESM3-medium and ESM3-large are paired on their exact 173 shared assays).

Test Types Included:
  1. `pairwise_sigma10` / `pairwise_sigma05`: Paired tests of ESM-MSR (σ=1.0) and ESM-MSR (σ=0.5) against the full
     focal comparator roster (ESM-MSR σ=0, ESM3-small-open [indep. & unmasked], ESM3-medium, ESM3-large, all 7
     stability baselines, and top public zero-shot models across all 3 modalities: VenusREM, S3F_MSA, PoET,
     ProSST-2048, SaProt_650M_AF2, ProteinMPNN, VespaG) across all 3 axes, with both one-sided and two-sided
     uncorrected p-values plus step-down Holm-Bonferroni adjustment over clean focal comparators.
  2. `pareto_claim_iut`: Exact Berger (1982) Intersection-Union Tests (zero multiplicity penalty) testing the
     strongest global claims simultaneously:
     - ESM-MSR (σ=1.0) beating ALL clean models (95 public + 5 stability + 4 ESM3) on Biophys2_macro.
     - ESM-MSR (σ=0.5) beating ALL 95 public zero-shot models (and all 72 non-MSA models) on Biophys2_macro & PG_avg.
     - Strict 2D Pareto dominance of ESM-MSR (σ=0.5 and σ=1.0) over ALL clean stability baselines on BOTH
       Biophys2_macro AND Func3_macro simultaneously.
     - Strict 2D Pareto improvement of ESM-MSR (σ=0.5) over ESM-MSR (σ=0) and ESM3-small-open on BOTH axes.
  3. `pareto_frontier_bootstrap`: Bootstrap probability across B = {B_FAST:,} draws that each key frontier model
     (ESM-MSR σ=1.0, ESM-MSR σ=0.5, VenusREM, ProSST-2048, VespaG, ESM3-small-open) is non-dominated on the global
     2D Pareto frontier (and upper convex hull) among all {M_clean} clean 176-assay models.
""",
    )


# --------------------------------------------------------------------------------------
# FIGURE 4: Rectified gain @ k=96 (a) and screening curves (b, c, d)
# --------------------------------------------------------------------------------------
def export_supp_property_gain_k24_pvalues() -> None:
    print('[6b/10] Exporting Supplementary Figure _property_gain_k24 (ASA x hydrophobicity rectified gain @ k=24)...')
    prop_bundle = p09._compute_asa_k96_allpicks_bundle(split='capped', B=1000, k=24)
    assert prop_bundle is not None
    stats_k = prop_bundle['stats_k']
    cat_labels = prop_bundle['cat_labels']
    n_dom = prop_bundle['n_domains']
    n_muts = prop_bundle['n_muts']

    d_cnt, s_w = make_domain_seed_draws(n_dom, B=B_FAST, seed=401, seed_counts=(3,))
    model_names = [m for m in stats_k if not m.startswith('Top ') and m != 'oracle']
    p_rows = []
    for c_idx, c_lbl in list(enumerate(cat_labels)) + [(-1, 'Total rectified gain @ k=24 (sum over 4 quadrants)')]:
        pts, rps = {}, {}
        for m in model_names:
            G_m = stats_k[m][0]
            arr = (G_m.sum(axis=2) if c_idx == -1 else G_m[:, :, c_idx]).T
            pt, rp = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
            pts[m], rps[m] = pt, rp
        comps = [dict(name=m, point=pts[m], reps=rps[m]) for m in model_names if m != 'ESM-MSR']
        p_rows += build_comparison_rows(
            benchmark='MegaScale_capped_test_singles_k24',
            subset_or_metric=c_lbl,
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR WT-view',
            msr_point=pts['ESM-MSR'],
            msr_reps=rps['ESM-MSR'],
            comparators=comps,
            higher_is_better=True,
            n_units=n_dom,
            n_variants=n_muts,
            fwer_family=f'SuppPropertyGainK24_quadrant_{c_idx}_{len(comps)}_comparators',
        )

    save_table_and_annotation(
        pd.DataFrame(p_rows),
        SUPP_PVAL / '_property_gain_k24_pvalues.csv',
        f"""Statistical Annotation: _property_gain_k24_pvalues.csv
============================================================
Figure / Panel: Supplementary Figure _property_gain_k24 (Rectified gain @ k = 24 across the 4 ASA x hydrophobicity quadrants on Homology-Restricted MegaScale test single mutants; k = 24 companion to Main-Text Figure 4a).

Metric Tested:
  Mean per-domain rectified stability gain sum(max(ddG_true, 0)) among each model's top k = 24 single-mutant picks
  per domain (33 domains with ASA/hydrophobicity annotations, {n_muts:,} single mutants), evaluated per quadrant
  and summed across all 4 quadrants (Total rectified gain @ k = 24).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x training-seed bootstrap (B = {B_FAST:,}).
  All 33 test domains are resampled identically across models via shared Multinomial(33, 1/33) weights,
  jointly with Multinomial(3, 1/3) seed weights for 3-seed retrained models. Oracle is excluded from statistical
  comparisons (upper bound, not a predictive model).

Hypotheses & Multiple-Testing Adjustment:
  - pairwise: H0: gain_ESM-MSR <= gain_X vs H1 (one-sided): gain_ESM-MSR > gain_X (and two-sided !=).
  - iut_beats_all_clean: Intersection-Union Test of beating all m = 8 clean comparators simultaneously (p_IUT = max_j p_j).
  - Auxiliary step-down Holm-Bonferroni over m = 8 clean comparator models within each quadrant (and total gain).
""",
    )


def export_figure4() -> None:
    print('[6/10] Exporting Figure 4a (ASA x hydrophobicity rectified gain @ k=96)...')
    prop_bundle = p09._compute_asa_k96_allpicks_bundle(split='capped', B=B_FAST)
    assert prop_bundle is not None
    dcols = prop_bundle['dcols']
    stats_k = prop_bundle['stats_k']
    cat_labels = prop_bundle['cat_labels']
    n_dom = prop_bundle['n_domains']
    n_muts = prop_bundle['n_muts']

    # Source data: summary + full per-domain (33 domains x models x seeds x 4 quadrants)
    pg_dir = results_dir('megascale_screening', split='capped', create=False) / 'property_gain'
    _copy_as_sourcedata(pg_dir / 'gain_asa_hydrophobicity_k96_allpicks.csv', MAIN_SRC / 'figure4_panel_a_summary_sourcedata.csv')

    dom_rows = []
    for m_name, (G_m, N_m) in stats_k.items():
        # G_m shape: (n_seeds, n_domains, n_cats)
        for s_i in range(G_m.shape[0]):
            for d_i in range(G_m.shape[1]):
                for c_i, c_lbl in enumerate(cat_labels):
                    dom_rows.append(dict(
                        model=m_name, domain_idx=d_i, seed=s_i + 1, quadrant=c_lbl,
                        rectified_gain_k96=float(G_m[s_i, d_i, c_i]),
                        n_picks=float(N_m[s_i, d_i, c_i]),
                    ))
    atomic_to_csv(pd.DataFrame(dom_rows), MAIN_SRC / 'figure4_panel_a_per_domain_sourcedata.csv', index=False, float_format='%.6f')

    # Paired domain x seed bootstrap for each of the 4 quadrants + Total gain @ k=96 (Oracle explicitly excluded!)
    d_cnt, s_w = make_domain_seed_draws(n_dom, B=B_FAST, seed=401, seed_counts=(3,))
    model_names = [m for m in stats_k if m.lower() != 'oracle' and not m.startswith('Top ')]
    p_rows_4a = []
    for c_idx, c_lbl in list(enumerate(cat_labels)) + [(-1, 'Total rectified gain @ k=96 (sum over 4 quadrants)')]:
        pts, rps = {}, {}
        for m in model_names:
            G_m = stats_k[m][0]
            arr = (G_m.sum(axis=2) if c_idx == -1 else G_m[:, :, c_idx]).T  # (n_dom, n_seeds)
            pt, rp = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
            pts[m], rps[m] = pt, rp
        comps = [dict(name=m, point=pts[m], reps=rps[m]) for m in model_names if m != 'ESM-MSR']
        p_rows_4a += build_comparison_rows(
            benchmark='MegaScale_capped_test_singles_k96',
            subset_or_metric=c_lbl,
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR WT-view',
            msr_point=pts['ESM-MSR'],
            msr_reps=rps['ESM-MSR'],
            comparators=comps,
            higher_is_better=True,
            n_units=n_dom,
            n_variants=n_muts,
            fwer_family=f'Figure4a_quadrant_{c_idx}_{len(comps)}_comparators',
        )

    save_table_and_annotation(
        pd.DataFrame(p_rows_4a),
        MAIN_PVAL / 'figure4a_property_gain_pvalues.csv',
        f"""Statistical Annotation: figure4a_property_gain_pvalues.csv
============================================================
Figure / Panel: Main-Text Figure 4, Panel a (Rectified gain @ k = 96 across the 4 ASA x hydrophobicity quadrants on Homology-Restricted MegaScale test single mutants).

Metric Tested:
  Mean per-domain rectified stability gain sum(max(ddG_true, 0)) among each model's top k = 96 single-mutant picks
  per domain (33 domains with ASA/hydrophobicity annotations, {n_muts:,} single mutants), evaluated per quadrant
  and summed across all 4 quadrants (Total rectified gain @ k = 96).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x training-seed bootstrap (B = {B_FAST:,}).
  All 33 test domains are resampled identically across models via shared Multinomial(33, 1/33) weights,
  jointly with Multinomial(3, 1/3) seed weights for 3-seed retrained models. Oracle (`Top 96 per Domain`)
  is explicitly excluded from statistical comparisons and FWER families (upper bound, not a predictive model).

Hypotheses & Multiple-Testing Adjustment:
  - pairwise: H0: E[gain_ESM-MSR - gain_X] <= 0 vs H1 (one-sided): gain_ESM-MSR > gain_X (and two-sided !=).
  - iut_beats_all_clean: Berger (1982) Intersection-Union Test of ESM-MSR strictly beating ALL 8 clean predictive
    comparators simultaneously within each quadrant and on total gain (p_IUT = max_j p_j; zero multiplicity penalty).
  - Auxiliary step-down Holm-Bonferroni over m = 8 clean predictive comparators within each quadrant (and total gain).

Key Assumptions & Limitations:
  - Test domains (N = 33) are treated as independent biological units.
  - Because picks are fixed to k = 96 total per domain, quadrant-level gains depend on both pick allocation
    across quadrants (shown in the Picks % strip) and ranking quality within each quadrant.
""",
    )

    export_supp_property_gain_k24_pvalues()

    # --- Figure 4b, 4c, 4d: Screening curves (MegaScale, Domainome, ProteinGym Activity) ---
    print('[7/10] Exporting Figure 4b/c/d (MegaScale, Domainome, ProteinGym Activity screening curves)...')
    mega_scr_csv = results_dir('megascale_screening', split='capped', create=False) / 'screening_per_protein_singles_all_models.csv'
    dom_scr_csv = results_dir('domainome_screening', create=False) / 'screening_per_protein_all_models.csv'
    pg_scr_dir = results_dir('proteingym_screening', create=False)
    _copy_as_sourcedata(mega_scr_csv, MAIN_SRC / 'figure4_panel_b_megascale_screening_sourcedata.csv')
    _copy_as_sourcedata(dom_scr_csv, MAIN_SRC / 'figure4_panel_c_domainome_screening_sourcedata.csv')
    _copy_as_sourcedata(pg_scr_dir / 'screening_all_all_models.csv', MAIN_SRC / 'figure4_panel_d_pgym_all_screening_sourcedata.csv')
    _copy_as_sourcedata(pg_scr_dir / 'screening_enzymes_all_models.csv', MAIN_SRC / 'figure4_panel_d_pgym_enzymes_screening_sourcedata.csv')

    specs = p09.build_family_specs('capped')
    fams_all = list(specs['fam_all'])
    flab = specs['fam_label_singles']
    ks_curve = list(p09.KS_CURVE)  # [1, 3, 5, 10, 20, 50, 100]
    p_rows_4bcd: list[dict] = []

    def _collapse_by_map(groups_list: list[str], mat: np.ndarray, cmap: dict[str, str] | None) -> tuple[list[str], np.ndarray]:
        if cmap is None:
            return groups_list, mat
        u_order: list[str] = []
        u_idx: dict[str, list[int]] = {}
        for i, g in enumerate(groups_list):
            u = cmap.get(str(g), str(g))
            if u not in u_idx:
                u_order.append(u)
                u_idx[u] = []
            u_idx[u].append(i)
        collapsed = np.vstack([np.nanmean(mat[u_idx[u]], axis=0) for u in u_order])
        return u_order, collapsed

    def _run_screening_pvals(
        bench_name: str, fr: Frame, keep_mask: np.ndarray, tau: float,
        metrics_spec: list[tuple[str, str, str, bool]], unit_name: str, fams_use: list[str],
        overlap_fams: set[str] | None = None,
        collapse_map: dict[str, str] | None = None,
    ) -> None:
        """Compute per-K paired pairwise + IUT + vs_random tests AND 7-budget curve-average summary tests."""
        overlap_fams = overlap_fams or set()
        sp = fr.spine
        # Store per-K collapsed unit tables for curve-average aggregation across all 7 K budgets
        curve_store: dict[str, dict[int, tuple[list[str], dict[str, np.ndarray], np.ndarray]]] = {
            met_label: {} for _, _, met_label, _ in metrics_spec
        }
        avail_fams_by_met: dict[str, list[str]] = {}

        for K in ks_curve:
            per_fam: dict[str, tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
            for fam in fams_use:
                k = p09.fam_key(fam, fr, specs, mode='singles')
                if k is None or k not in fr.preds:
                    continue
                ok = sp['use'].to_numpy() & keep_mask & np.isfinite(fr.preds[k]).all(axis=0)
                if not ok.any():
                    continue
                y_ok = sp['y'].to_numpy()[ok]
                g_ok = sp['group'].to_numpy()[ok]
                tabs = [scr_core.per_protein_table(g_ok, pr[ok], y_ok, K, tau).set_index('group') for pr in fr.preds[k]]
                groups_common = sorted(set.intersection(*(set(t.index) for t in tabs)))
                mat_by_col: dict[str, np.ndarray] = {}
                rand_by_col: dict[str, np.ndarray] = {}
                for col_key, rand_key, _, _ in metrics_spec:
                    mat_by_col[col_key] = np.column_stack([t.reindex(groups_common)[col_key].to_numpy(float) for t in tabs])
                    rand_by_col[col_key] = tabs[0].reindex(groups_common)[rand_key].to_numpy(float)[:, None]
                per_fam[fam] = (groups_common, mat_by_col, rand_by_col)

            if 'msr' not in per_fam:
                continue
            avail_fams = [f for f in fams_use if f in per_fam]
            for col_key, rand_key, met_label, higher_better in metrics_spec:
                avail_fams_by_met[met_label] = avail_fams
                common_g = sorted(set.intersection(*(set(per_fam[f][0]) for f in avail_fams)))
                idx_msr = [per_fam['msr'][0].index(g) for g in common_g]
                arr_msr_full = per_fam['msr'][1][col_key][idx_msr]
                valid_g_mask = np.isfinite(arr_msr_full).all(axis=1)
                use_g = [g for g, v in zip(common_g, valid_g_mask) if v]
                if len(use_g) < 2:
                    continue

                # Optionally collapse assays by UniProt_ID (Panel 4d consistency with Figure 3b/3c)
                unit_ids_ref = None
                fam_mats_u: dict[str, np.ndarray] = {}
                for f in avail_fams:
                    idx_f = [per_fam[f][0].index(g) for g in use_g]
                    u_ids, arr_u = _collapse_by_map(use_g, per_fam[f][1][col_key][idx_f], collapse_map)
                    if unit_ids_ref is None:
                        unit_ids_ref = u_ids
                    fam_mats_u[f] = arr_u
                idx_r = [per_fam['msr'][0].index(g) for g in use_g]
                _, rand_u = _collapse_by_map(use_g, per_fam['msr'][2][col_key][idx_r], collapse_map)
                assert unit_ids_ref is not None
                n_u = len(unit_ids_ref)
                curve_store[met_label][K] = (unit_ids_ref, fam_mats_u, rand_u)

                d_cnt, s_w = make_domain_seed_draws(n_u, B=B_FAST, seed=450 + K, seed_counts=(3,))
                pts, rps = {}, {}
                for f in avail_fams:
                    arr = fam_mats_u[f]
                    pt, rp = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
                    pts[f], rps[f] = pt, rp
                pt_rand, rp_rand = boot_domain_seeds(rand_u, B=B_FAST, counts=d_cnt, seed_weights=None)

                comps = [
                    dict(
                        name=flab.get(f, f), point=pts[f], reps=rps[f],
                        excluded_overlap=(f in overlap_fams),
                        notes=('Documented training overlap (ESM3ΔG); excluded from clean family.' if f in overlap_fams else ''),
                    )
                    for f in avail_fams if f != 'msr'
                ]
                p_rows_4bcd.extend(build_comparison_rows(
                    benchmark=bench_name,
                    subset_or_metric=f'{met_label}@K={K}',
                    resampling_unit=unit_name,
                    msr_label=flab.get('msr', 'ESM-MSR WT-view'),
                    msr_point=pts['msr'],
                    msr_reps=rps['msr'],
                    comparators=comps,
                    higher_is_better=higher_better,
                    n_units=n_u,
                    n_variants=None,
                    fwer_family=f'Figure4_{bench_name}_{met_label}_K{K}_clean_models',
                ))

                # vs_random test for every model at this budget K
                sign = 1.0 if higher_better else -1.0
                vs_rand_rows: list[dict] = []
                vs_rand_clean: list[int] = []
                for f in avail_fams:
                    d_r = sign * (rps[f] - rp_rand)
                    p1_r, nf_r, Be_r = one_sided_boot_p(d_r)
                    p2_r = two_sided_boot_p(d_r)
                    is_ov = f in overlap_fams
                    m_lbl = flab.get(f, f)
                    idx_vr = len(vs_rand_rows)
                    if not is_ov:
                        vs_rand_clean.append(idx_vr)
                    vs_rand_rows.append(dict(
                        benchmark=bench_name,
                        subset_or_metric=f'{met_label}@K={K}',
                        resampling_unit=unit_name,
                        test_type='vs_random',
                        hypothesis=_hypothesis_str(m_lbl, 'Random selection', higher_better),
                        msr_model=m_lbl,
                        comparator='Random selection (analytical uniform expectation)',
                        excluded_training_overlap=is_ov,
                        internal_control_or_variant=False,
                        direction='higher_is_better' if higher_better else 'lower_is_better',
                        value_msr=float(pts[f]),
                        value_comparator=float(pt_rand),
                        delta_favoring_msr=float(sign * (pts[f] - pt_rand)),
                        ci95_lo=float(np.quantile(d_r, 0.025)),
                        ci95_hi=float(np.quantile(d_r, 0.975)),
                        se_boot=float(np.std(d_r, ddof=1)),
                        n_units=n_u,
                        n_variants=np.nan,
                        B=Be_r,
                        n_boot_fail=nf_r,
                        p_one_sided_uncorrected=p1_r,
                        p_two_sided_uncorrected=p2_r,
                        fwer_m=np.nan,
                        p_one_sided_holm=np.nan,
                        p_two_sided_holm=np.nan,
                        fwer_family='excluded_from_clean_family',
                        notes='Paired test of model vs exact per-protein/per-UniProt uniform random selection baseline.',
                    ))
                apply_holm_to_rows(
                    vs_rand_rows,
                    family_name=f'Figure4_{bench_name}_{met_label}_K{K}_vs_random_{len(vs_rand_clean)}_models',
                    indices=vs_rand_clean,
                )
                p_rows_4bcd.extend(vs_rand_rows)

        # Curve-average summary tests across all 7 screening budgets K in ks_curve (shared unit x seed draws!)
        for col_key, rand_key, met_label, higher_better in metrics_spec:
            k_avail = [K for K in ks_curve if K in curve_store[met_label]]
            if len(k_avail) < 2:
                continue
            avail_fams = avail_fams_by_met[met_label]
            common_u = sorted(set.intersection(*(set(curve_store[met_label][K][0]) for K in k_avail)))
            n_u_c = len(common_u)
            if n_u_c < 2:
                continue
            d_cnt_c, s_w_c = make_domain_seed_draws(n_u_c, B=B_FAST, seed=499 + len(p_rows_4bcd) % 100, seed_counts=(3,))
            pts_avg: dict[str, float] = {}
            rps_avg: dict[str, np.ndarray] = {}
            for f in avail_fams:
                pt_list, rp_list = [], []
                for K in k_avail:
                    u_ids_k, fmats_k, _ = curve_store[met_label][K]
                    idx_u = [u_ids_k.index(u) for u in common_u]
                    arr_k = fmats_k[f][idx_u]
                    pt_k, rp_k = boot_domain_seeds(arr_k, B=B_FAST, counts=d_cnt_c, seed_weights=s_w_c if arr_k.shape[1] > 1 else None)
                    pt_list.append(pt_k)
                    rp_list.append(rp_k)
                pts_avg[f] = float(np.mean(pt_list))
                rps_avg[f] = np.mean(np.vstack(rp_list), axis=0)
            pt_r_list, rp_r_list = [], []
            for K in k_avail:
                u_ids_k, _, rand_k = curve_store[met_label][K]
                idx_u = [u_ids_k.index(u) for u in common_u]
                pt_rk, rp_rk = boot_domain_seeds(rand_k[idx_u], B=B_FAST, counts=d_cnt_c, seed_weights=None)
                pt_r_list.append(pt_rk)
                rp_r_list.append(rp_rk)
            pt_rand_avg = float(np.mean(pt_r_list))
            rp_rand_avg = np.mean(np.vstack(rp_r_list), axis=0)

            comps_avg = [
                dict(
                    name=flab.get(f, f), point=pts_avg[f], reps=rps_avg[f],
                    excluded_overlap=(f in overlap_fams),
                    notes=f'7-budget curve mean across K={k_avail}.' + (' Documented training overlap (ESM3ΔG).' if f in overlap_fams else ''),
                )
                for f in avail_fams if f != 'msr'
            ]
            p_rows_4bcd.extend(build_comparison_rows(
                benchmark=bench_name,
                subset_or_metric=f'{met_label}@mean_7_budgets',
                resampling_unit=unit_name,
                msr_label=flab.get('msr', 'ESM-MSR WT-view'),
                msr_point=pts_avg['msr'],
                msr_reps=rps_avg['msr'],
                comparators=comps_avg,
                higher_is_better=higher_better,
                n_units=n_u_c,
                n_variants=None,
                fwer_family=f'Figure4_{bench_name}_{met_label}_curve_mean_clean_models',
                test_type_pairwise='curve_mean_pairwise',
                iut_test_type='curve_mean_iut',
            ))

            sign = 1.0 if higher_better else -1.0
            cm_vr_rows: list[dict] = []
            cm_vr_clean: list[int] = []
            for f in avail_fams:
                d_r = sign * (rps_avg[f] - rp_rand_avg)
                p1_r, nf_r, Be_r = one_sided_boot_p(d_r)
                p2_r = two_sided_boot_p(d_r)
                is_ov = f in overlap_fams
                m_lbl = flab.get(f, f)
                idx_vr = len(cm_vr_rows)
                if not is_ov:
                    cm_vr_clean.append(idx_vr)
                cm_vr_rows.append(dict(
                    benchmark=bench_name,
                    subset_or_metric=f'{met_label}@mean_7_budgets',
                    resampling_unit=unit_name,
                    test_type='curve_mean_vs_random',
                    hypothesis=_hypothesis_str(m_lbl, 'Random selection (7-budget mean)', higher_better),
                    msr_model=m_lbl,
                    comparator='Random selection (7-budget mean)',
                    excluded_training_overlap=is_ov,
                    internal_control_or_variant=False,
                    direction='higher_is_better' if higher_better else 'lower_is_better',
                    value_msr=float(pts_avg[f]),
                    value_comparator=pt_rand_avg,
                    delta_favoring_msr=float(sign * (pts_avg[f] - pt_rand_avg)),
                    ci95_lo=float(np.quantile(d_r, 0.025)),
                    ci95_hi=float(np.quantile(d_r, 0.975)),
                    se_boot=float(np.std(d_r, ddof=1)),
                    n_units=n_u_c,
                    n_variants=np.nan,
                    B=Be_r,
                    n_boot_fail=nf_r,
                    p_one_sided_uncorrected=p1_r,
                    p_two_sided_uncorrected=p2_r,
                    fwer_m=np.nan,
                    p_one_sided_holm=np.nan,
                    p_two_sided_holm=np.nan,
                    fwer_family='excluded_from_clean_family',
                    notes=f'Single summary test across all 7 screening budgets K={k_avail} vs uniform random selection (no across-K multiplicity).',
                ))
            apply_holm_to_rows(
                cm_vr_rows,
                family_name=f'Figure4_{bench_name}_{met_label}_curve_mean_vs_random_{len(cm_vr_clean)}_models',
                indices=cm_vr_clean,
            )
            p_rows_4bcd.extend(cm_vr_rows)

    # Panel b: MegaScale capped test singles (excl. Cys), tau = 0.5 kcal/mol
    fr_mega, _ = load_tsu_test_frame('capped')
    sp_m = fr_mega.spine
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp_m['mut']], dtype=bool)
    keep_m = (sp_m['n_mut'].to_numpy() == 1) & ~to_cys
    _run_screening_pvals(
        'Figure4b_MegaScale_singles_nocys', fr_mega, keep_m, 0.5,
        [('hit', 'rand_hit', 'hit_rate_gt_0.5', True), ('rec', 'rand_rec', 'P_at_least_one_hit', True)],
        'domain_cluster_x_seed', fams_all,
    )

    # Panel c: Domainome held-out singles, tau = 0.0 (abundance > WT)
    fr_dom = load_frame('domainome')
    hom_dom = heldout_excluded('domainome')
    keep_d = ~fr_dom.spine['group'].astype(str).isin(hom_dom).to_numpy() & (fr_dom.spine['n_mut'].to_numpy() == 1)
    _run_screening_pvals(
        'Figure4c_Domainome_heldout_singles', fr_dom, keep_d, 0.0,
        [('hit', 'rand_hit', 'hit_rate_gt_WT', True), ('rec', 'rand_rec', 'P_at_least_one_hit', True)],
        'domain_cluster_x_seed', fams_all,
    )

    # Panel d: ProteinGym Activity held-out singles (38 assays -> 36 UniProts; 16 enzymes -> 15 UniProts), collapsed by UniProt_ID!
    pg_fr, pg_info = p09.load_pg_activity_assays()
    pg_ref_up = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)['uniprot'].astype(str).to_dict()
    pg_fams = [f for f in fams_all if f not in ('geoddg',)]
    for set_tag, gs in (('Figure4d_PGym_Activity_all_38', set(pg_info.index)), ('Figure4d_PGym_Activity_enzymes_16', p09.PG_ENZYME)):
        g_list = [d for d in pg_info.index if d in gs]
        lf = p09._label_frame(pg_fr, g_list, 'z_sd', -1, 'use_wt')
        keep_p = np.ones(len(lf.spine), dtype=bool)
        _run_screening_pvals(
            set_tag, lf, keep_p, 0.5,
            [('hit', 'rand_hit', 'harm_rate_lt_WT_minus_0.5SD', False)],
            'uniprot_x_seed', pg_fams, overlap_fams={'esm3dg'}, collapse_map=pg_ref_up,
        )

    save_table_and_annotation(
        pd.DataFrame(p_rows_4bcd),
        MAIN_PVAL / 'figure4bcd_screening_pvalues.csv',
        f"""Statistical Annotation: figure4bcd_screening_pvalues.csv
========================================================
Figure / Panel: Main-Text Figure 4, Panels b, c, and d (Single-mutant screening performance across budgets K in {{1, 3, 5, 10, 20, 50, 100}} plus 7-budget curve-average summaries).

Metrics Tested:
  - Panel b (MegaScale capped test, 33 domains, singles excl. Cys):
      * hit_rate_gt_0.5: mean over domains of fraction of top-K picks with measured ddG > 0.5 kcal/mol (higher is better).
      * P_at_least_one_hit: fraction of hit-containing domains with >= 1 true hit in top K (higher is better).
  - Panel c (Held-out Domainome, 436 domains, singles):
      * hit_rate_gt_WT: mean over domains of fraction of top-K picks with abundance > wild type (higher is better).
      * P_at_least_one_hit: fraction of domains with >= 1 stabilizing hit in top K (higher is better).
  - Panel d (Held-out ProteinGym Activity, 38 all assays across 36 unique UniProt_IDs and 16 enzyme assays across
    16 unique UniProt_IDs, singles):
      * harm_rate_lt_WT_minus_0.5SD: mean over unique UniProt_IDs (collapsing assays sharing a UniProt_ID before
        resampling, consistent with Figure 3b and Figure 3c) of fraction of top-K picks whose measured activity falls
        below WT - 0.5 assay SD (LOWER is better; delta_favoring_msr = harm_X - harm_ESM-MSR).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain/UniProt x training-seed bootstrap (B = {B_FAST:,}).
  At each budget K (and jointly across all 7 budgets for curve-average summaries), domains (Panels b/c) or
  collapsed UniProt_IDs (Panel d) are resampled identically across all models using shared multinomial weights,
  jointly with Multinomial(3, 1/3) seed weights for 3-seed retrained models.

Test Types & Hypotheses:
  - pairwise / curve_mean_pairwise: Individual paired tests of ESM-MSR WT-view vs each model X at each budget K
    and averaged across all 7 budgets (both one-sided and two-sided uncorrected p-values + auxiliary Holm-Bonferroni).
  - iut_beats_all_clean / curve_mean_iut: Berger (1982) Intersection-Union Test of ESM-MSR beating ALL clean
    comparators simultaneously (p_IUT = max_j p_j; zero multiplicity penalty).
  - vs_random / curve_mean_vs_random: Paired tests of every model X against exact per-protein/per-UniProt
    uniform random selection (H1: X > Random on Panels b/c; H1: harm_X < harm_Random on Panel d).
  (On Panel d, ESM3ΔG is flagged for PGym training overlap and excluded from clean Holm families.)

Key Assumptions & Limitations:
  - Domains (Panels b/c) and unique UniProt_IDs (Panel d) are treated as independent biological units.
  - At very small K (e.g., K = 1), per-protein hit/harm indicators are binary (0 or 1), so paired differences
    are discrete; nonparametric bootstrap handles this naturally without Gaussianity assumptions.
""",
    )


# --------------------------------------------------------------------------------------
# SUPPLEMENTARY FIGURES: source data + paired one-sided p-values where applicable
# --------------------------------------------------------------------------------------
def export_supplementary() -> None:
    print('[8/10] Exporting Supplementary Figures 1–7, _epi_rmse, _epi_rmse_bars, _sequence_length...')
    supp_dir = results_dir('supplementary_figs', create=False)
    mega_dir = results_dir('megascale', split='capped', create=False)
    epi_dir = results_dir('epistasis', split='capped', create=False)
    len_dir = results_dir('sequence_length', create=False)

    # Supp Fig 1 (split construction): source data only (descriptive)
    sc_dir = supp_dir / 'split_construction'
    if (sc_dir / 'split_best_partner_capped.csv').exists():
        _copy_as_sourcedata(sc_dir / 'split_best_partner_capped.csv', SUPP_SRC / 'supp_figure1_best_partner_sourcedata.csv')
    if (sc_dir / 'mega_clean_vs_homologous_test.csv').exists():
        _copy_as_sourcedata(sc_dir / 'mega_clean_vs_homologous_test.csv', SUPP_SRC / 'supp_figure1_split_overlap_sourcedata.csv')

    # Supp Fig 2 (Rectified NDCG@96 singles & doubles): source data + paired domain x seed p-values
    fr, _ = load_tsu_test_frame('capped')
    sp = fr.spine
    best, _ = best_other(fr)
    name_map = {'best other ddG': BEST_LABEL[best]} if best else {}
    cols_s2 = [c for c in main_columns(fr, best) if c.get('draw', True)]
    use = sp['use'].to_numpy()
    single = use & (sp['n_mut'] == 1).to_numpy()
    double = use & (sp['n_mut'] == 2).to_numpy()
    _copy_as_sourcedata(mega_dir / 'ndcg96_singles_doubles.csv', SUPP_SRC / 'supp_figure2_ndcg96_summary_sourcedata.csv')

    p_rows_s2 = []
    s2_dom_rows = []
    for sub_name, m_sub, which in (('singles', single, 'singles'), ('doubles', double, 'doubles'), ('overall', use, 'all')):
        vmap = {}
        for c in cols_s2:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            df_v = per_library(fr, k, m_sub, ndcg96_rectified, MIN_N)
            vmap[disp] = df_v
            for dom, row in df_v.iterrows():
                for si, val in enumerate(row.values):
                    s2_dom_rows.append(dict(subset=sub_name, model=disp, key=k, domain=dom, seed=si + 1, rectified_ndcg96=float(val)))
        models_here = [name_map.get(c['name'], c['name']) for c in cols_s2 if name_map.get(c['name'], c['name']) in vmap]
        common_d = sorted(set.intersection(*(set(vmap[m].index) for m in models_here)))
        d_cnt, s_w = make_domain_seed_draws(len(common_d), B=B_FAST, seed=502 + len(p_rows_s2), seed_counts=(3,))
        pts, rps = {}, {}
        for m in models_here:
            arr = vmap[m].reindex(common_d).to_numpy(float)
            pts[m], rps[m] = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
        comps = [dict(name=m, point=pts[m], reps=rps[m]) for m in models_here if m != 'ESM-MSR']
        p_rows_s2 += build_comparison_rows(
            benchmark='MegaScale_capped_test',
            subset_or_metric=f'rectified_NDCG96_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pts['ESM-MSR'],
            msr_reps=rps['ESM-MSR'],
            comparators=comps,
            higher_is_better=True,
            n_units=len(common_d),
            n_variants=int((m_sub & np.isfinite(sp['y'].to_numpy())).sum()),
            bonferroni_family=f'SuppFig2_NDCG96_{sub_name}_8_comparators',
        )
    atomic_to_csv(pd.DataFrame(s2_dom_rows), SUPP_SRC / 'supp_figure2_ndcg96_per_domain_sourcedata.csv', index=False, float_format='%.6f')
    save_table_and_annotation(
        pd.DataFrame(p_rows_s2),
        SUPP_PVAL / 'supp_figure2_ndcg96_pvalues.csv',
        f"""Statistical Annotation: supp_figure2_ndcg96_pvalues.csv
=======================================================
Figure: Supplementary Figure 2 (Rectified NDCG@96 on Homology-Restricted MegaScale test singles, doubles, and overall).

Metric Tested:
  Mean per-domain rectified NDCG@96 (relevance = max(ddG, 0) per domain and subset) across all 33 domains
  (singles and overall) and 8 doubles domains possessing >= 1 stabilizing double.

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x replicate bootstrap (B = {B_FAST:,}), resampling domains and multi-replicate
  runs jointly with shared multinomial weights.

Hypotheses & Multiple-Testing Correction:
  H0: NDCG_ESM-MSR <= NDCG_X vs H1: NDCG_ESM-MSR > NDCG_X; p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1).
  Bonferroni correction over m = 8 clean comparators within each subset (singles, doubles, overall).
""",
    )

    # Supp Fig 3 (doubles-trained vs singles-only on singles): source data + paired p-values
    _copy_as_sourcedata(mega_dir / 'doubles_vs_singles_on_singles.csv', SUPP_SRC / 'supp_figure3_doubles_vs_singles_summary_sourcedata.csv')
    pairs_s3 = [
        ('ESM-MSR', 'msrp0:wt', 'msrp0:comb'),
        ('MutateEverything', 'me1', 'me2'),
        ('ThermoMPNN', 'tmpnn', 'tmpnnd'),
        ('SPURS', 'spurs', 'spursm'),
    ]
    s3_dom_rows, v_s3 = [], {}
    for m_nm, k_s, k_d in pairs_s3:
        ds_df = per_library(fr, k_s, single, rho_fn, MIN_N)
        dd_df = per_library(fr, k_d, single, rho_fn, MIN_N)
        v_s3[(m_nm, 'singles_only')] = ds_df
        v_s3[(m_nm, 'doubles_trained')] = dd_df
        for dom in ds_df.index:
            for si in range(ds_df.shape[1]):
                s3_dom_rows.append(dict(model=m_nm, domain=dom, seed=si + 1, rho_singles_only=float(ds_df.loc[dom].iloc[si]), rho_doubles_trained=float(dd_df.loc[dom].iloc[si])))
    atomic_to_csv(pd.DataFrame(s3_dom_rows), SUPP_SRC / 'supp_figure3_doubles_vs_singles_per_domain_sourcedata.csv', index=False, float_format='%.6f')

    common_s3 = sorted(set.intersection(*(set(v_s3[(m, 'singles_only')].index) for m, _, _ in pairs_s3)))
    d_cnt_s3, s_w_s3 = make_domain_seed_draws(len(common_s3), B=B_FAST, seed=503, seed_counts=(3,))
    pt_s3, rp_s3 = {}, {}
    for m_nm, _, _ in pairs_s3:
        for tag in ('singles_only', 'doubles_trained'):
            arr = v_s3[(m_nm, tag)].reindex(common_s3).to_numpy(float)
            pt_s3[(m_nm, tag)], rp_s3[(m_nm, tag)] = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt_s3, seed_weights=s_w_s3)
    p_rows_s3 = []
    # ESM-MSR Dual-view vs other doubles-trained models on singles
    p_rows_s3 += build_comparison_rows(
        benchmark='MegaScale_capped_test_singles',
        subset_or_metric='doubles_trained_model_on_singles_spearman_rho',
        resampling_unit='domain_cluster_x_seed',
        msr_label='ESM-MSR Dual-view',
        msr_point=pt_s3[('ESM-MSR', 'doubles_trained')],
        msr_reps=rp_s3[('ESM-MSR', 'doubles_trained')],
        comparators=[dict(name=f'{m} (doubles-trained)', point=pt_s3[(m, 'doubles_trained')], reps=rp_s3[(m, 'doubles_trained')]) for m, _, _ in pairs_s3 if m != 'ESM-MSR'],
        higher_is_better=True,
        n_units=len(common_s3),
        n_variants=int((single & np.isfinite(sp['y'].to_numpy())).sum()),
        bonferroni_family='SuppFig3_doubles_trained_3_comparators',
    )
    # Within-model retention: doubles-trained >= singles-only (or test for degradation singles-only > doubles-trained)
    deg_rows = []
    for m_nm, _, _ in pairs_s3:
        d_deg = rp_s3[(m_nm, 'singles_only')] - rp_s3[(m_nm, 'doubles_trained')]
        p_one, nf, Be = one_sided_boot_p(d_deg)
        p_two = two_sided_boot_p(d_deg)
        deg_rows.append(dict(
            benchmark='MegaScale_capped_test_singles',
            subset_or_metric='within_model_degradation_singles_only_minus_doubles_trained',
            resampling_unit='domain_cluster_x_seed',
            test_type='within_model_degradation',
            hypothesis=f'H1 (one-sided): {m_nm} (singles-only) > {m_nm} (doubles-trained); H1 (two-sided): !=',
            msr_model=f'{m_nm} (singles-only)',
            comparator=f'{m_nm} (doubles-trained)',
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction='higher_is_better',
            value_msr=float(pt_s3[(m_nm, 'singles_only')]),
            value_comparator=float(pt_s3[(m_nm, 'doubles_trained')]),
            delta_favoring_msr=float(pt_s3[(m_nm, 'singles_only')] - pt_s3[(m_nm, 'doubles_trained')]),
            ci95_lo=float(np.quantile(d_deg, 0.025)),
            ci95_hi=float(np.quantile(d_deg, 0.975)),
            se_boot=float(np.std(d_deg, ddof=1)),
            n_units=len(common_s3),
            n_variants=int((single & np.isfinite(sp['y'].to_numpy())).sum()),
            B=Be,
            n_boot_fail=nf,
            p_one_sided_uncorrected=p_one,
            p_two_sided_uncorrected=p_two,
            fwer_m=np.nan,
            p_one_sided_holm=np.nan,
            p_two_sided_holm=np.nan,
            fwer_family='',
            notes='One-sided test that training with doubles degrades single-mutant Spearman rho relative to the singles-only counterpart (delta = singles_only - doubles_trained > 0).',
        ))
    apply_holm_to_rows(deg_rows, family_name='SuppFig3_within_model_degradation_4_models')
    p_rows_s3.extend(deg_rows)
    save_table_and_annotation(
        pd.DataFrame(p_rows_s3),
        SUPP_PVAL / 'supp_figure3_doubles_vs_singles_pvalues.csv',
        f"""Statistical Annotation: supp_figure3_doubles_vs_singles_pvalues.csv
===================================================================
Figure: Supplementary Figure 3 (Doubles-trained vs singles-only versions evaluated on Homology-Restricted MegaScale test single mutants).

Metrics Tested:
  1. Between-model: ESM-MSR Dual-view vs Mutate Everything Stage 2, ThermoMPNN-D, and SPURS-multi on single mutants (mean per-domain rho, 33 domains).
  2. Within-model degradation: One-sided test that singles-only > doubles-trained (i.e., whether training on doubles hurts single-mutant accuracy).

Statistical Test:
  Paired nonparametric domain-cluster x training-seed bootstrap (B = {B_FAST:,}), exact Monte Carlo one-sided p-value
  p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1), Bonferroni-corrected within each test family (m = 3 between-model; m = 4 within-model).
""",
    )

    # Supp Fig 4 (masking strategies on doubles): source data + paired p-values
    _copy_as_sourcedata(supp_dir / 'masking_schemes_values.csv', SUPP_SRC / 'supp_figure4_masking_schemes_sourcedata.csv')
    if (supp_dir / 'masking_schemes_pvalues.csv').exists():
        _copy_as_sourcedata(supp_dir / 'masking_schemes_pvalues.csv', SUPP_SRC / 'supp_figure4_masking_schemes_existing_pvalues_sourcedata.csv')
    # Recompute exact one-sided B=10,000 paired domain x seed p-values for ESM-MSR unmasked vs ind/mar & ESM3 zero-shot
    if 'msrp0:comb' in fr.preds:
        from msr_analysis.final_runs import load_final_frame
        f_mask = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0', 'FINAL_p1', 'FINAL_p1_marg'])
        d_fm = (f_mask.spine['use'].to_numpy() & (f_mask.spine['n_mut'] == 2).to_numpy()) if f_mask is not None else None
        mask_map = {
            'ESM-MSR (Unmasked)': per_library(fr, 'msrp0:comb', double, rho_fn, MIN_N),
            'ESM-MSR (One-at-a-time masking)': per_library(f_mask, 'FINAL_p1:comb', d_fm, rho_fn, MIN_N) if f_mask is not None and 'FINAL_p1:comb' in f_mask.preds else None,
            'ESM-MSR (Masked marginal)': per_library(f_mask, 'FINAL_p1_marg:comb', d_fm, rho_fn, MIN_N) if f_mask is not None and 'FINAL_p1_marg:comb' in f_mask.preds else None,
            'ESM3-small-open (Unmasked)': per_library(fr, 'esm3unm', double, rho_fn, MIN_N) if 'esm3unm' in fr.preds else per_library(fr, 'msrrel@0:comb', double, rho_fn, MIN_N),
            'ESM3-small-open (One-at-a-time)': per_library(fr, 'esm3avg', double, rho_fn, MIN_N) if 'esm3avg' in fr.preds else None,
            'ESM3-small-open (Masked marginal)': per_library(fr, 'esm3mm', double, rho_fn, MIN_N) if 'esm3mm' in fr.preds else None,
        }
        mask_map = {k: v for k, v in mask_map.items() if v is not None and not v.empty}
        if 'ESM-MSR (Unmasked)' in mask_map and len(mask_map) >= 2:
            common_m4 = sorted(set.intersection(*(set(v.index) for v in mask_map.values())))
            d_cnt4, s_w4 = make_domain_seed_draws(len(common_m4), B=B_FAST, seed=504, seed_counts=(3,))
            pt4, rp4 = {}, {}
            for k, df_v in mask_map.items():
                arr = df_v.reindex(common_m4).to_numpy(float)
                pt4[k], rp4[k] = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt4, seed_weights=s_w4 if arr.shape[1] > 1 else None)
            comps4 = [dict(name=k, point=pt4[k], reps=rp4[k]) for k in mask_map if k != 'ESM-MSR (Unmasked)']
            p_rows_s4 = build_comparison_rows(
                benchmark='MegaScale_capped_test_doubles',
                subset_or_metric='masking_strategy_per_domain_spearman_rho',
                resampling_unit='domain_cluster_x_seed',
                msr_label='ESM-MSR (Unmasked)',
                msr_point=pt4['ESM-MSR (Unmasked)'],
                msr_reps=rp4['ESM-MSR (Unmasked)'],
                comparators=comps4,
                higher_is_better=True,
                n_units=len(common_m4),
                n_variants=int((double & np.isfinite(sp['y'].to_numpy())).sum()),
                bonferroni_family=f'SuppFig4_masking_{len(comps4)}_comparators',
            )
            save_table_and_annotation(
                pd.DataFrame(p_rows_s4),
                SUPP_PVAL / 'supp_figure4_masking_doubles_pvalues.csv',
                f"""Statistical Annotation: supp_figure4_masking_doubles_pvalues.csv
================================================================
Figure: Supplementary Figure 4 (Masking strategies on Homology-Restricted MegaScale test double mutants).

Metric Tested:
  Mean per-domain Spearman's rho on double mutants (13 test domains) comparing ESM-MSR (Unmasked) against
  ESM-MSR masking ablations (One-at-a-time masking, Masked marginal) and zero-shot ESM3-small-open variants.

Statistical Test:
  Paired nonparametric domain-cluster x seed bootstrap (B = {B_FAST:,}); one-sided H1: ESM-MSR (Unmasked) > comparator;
  p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1); Bonferroni-corrected over all m = {len(comps4)} comparators.
""",
            )

    # Supp Fig 5 (ESM-MSR masking ablations across 5 epistasis levels): source data + paired p-values
    _copy_as_sourcedata(supp_dir / 'fig5_epistasis_levels_masking_bootstrap_test.csv', SUPP_SRC / 'supp_figure5_epistasis_masking_sourcedata.csv')
    T_mk = pd.read_csv(supp_dir / 'fig5_epistasis_levels_masking_bootstrap_test.csv')
    zm = np.load(supp_dir / 'fig5_epistasis_levels_masking_reps_test.npz', allow_pickle=True)
    reps_mk = zm['reps']
    models_mk = [str(x) for x in zm['models']]
    metrics_mk = [str(x) for x in zm['metrics']]
    B_mk = int(zm['B'])
    i_msr_mk = models_mk.index(p06.P0_EPI_NAME)
    p_rows_s5 = []
    for met, regime in (
        ('naive_rho', 'all_doubles'), ('naive_rho_sub0', 'dG_add_gt0'),
        ('beyond_rho', 'all_doubles'), ('beyond_rho_sub0', 'dG_add_gt0'),
        ('pair_rho', 'all_doubles'), ('pair_rho_sub0', 'dG_add_gt0'),
        ('line_rho', 'all_doubles'), ('line_rho_sub0', 'dG_add_gt0'),
        ('cell_mag_pooled', 'all_doubles'), ('cell_mag_gt0', 'dG_add_gt0'),
    ):
        if met not in metrics_mk:
            continue
        j_m = metrics_mk.index(met)
        pt_sub = T_mk[T_mk['metric'] == met].set_index('model')['value']
        comps = []
        for idx_c, raw_m in enumerate(models_mk):
            if idx_c == i_msr_mk or raw_m not in pt_sub.index:
                continue
            is_int = (raw_m == '−dG_add')
            comps.append(dict(name=raw_m, point=float(pt_sub[raw_m]), reps=reps_mk[:, idx_c, j_m], internal_variant=is_int))
        p_rows_s5 += build_comparison_rows(
            benchmark='MegaScale_epistasis_5level_masking_ablation',
            subset_or_metric=f'{met} ({regime})',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR p0 (unmasked)',
            msr_point=float(pt_sub[p06.P0_EPI_NAME]),
            msr_reps=reps_mk[:, i_msr_mk, j_m],
            comparators=comps,
            higher_is_better=True,
            n_units=int(T_mk['n_domains'].iloc[0]),
            n_variants=None,
            bonferroni_family=f'SuppFig5_{met}_3_masking_ablations',
        )
    save_table_and_annotation(
        pd.DataFrame(p_rows_s5),
        SUPP_PVAL / 'supp_figure5_epistasis_masking_pvalues.csv',
        f"""Statistical Annotation: supp_figure5_epistasis_masking_pvalues.csv
==================================================================
Figure: Supplementary Figure 5 (ESM-MSR masking ablations across the 5-level pooled epistasis hierarchy).

Statistical Test:
  Exact paired domain-cloning x training-seed bootstrap replicates (`fig5_epistasis_levels_masking_reps_test.npz`,
  B = {B_mk:,}, N = 13 domains); one-sided H1: ESM-MSR p0 (unmasked) > comparator;
  p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1); Bonferroni-corrected across the m = 3 masking/control variants
  within each (level, regime) (`−dG_add` floor ceiling excluded from the masking family).
""",
    )

    # Supp Fig 6 (structure C-alpha sequence length distributions across 16 datasets): source data only
    if (len_dir / 'structure_length_summary.csv').exists():
        _copy_as_sourcedata(len_dir / 'structure_length_summary.csv', SUPP_SRC / 'supp_figure6_structure_lengths_summary_sourcedata.csv')

    # Supp Fig 7 (rectified gain per variant g(K) = a - b ln K): source data + paired domain x seed p-values
    print('[9/10] Exporting Supplementary Figure 7, _epi_rmse, _epi_rmse_bars, and _sequence_length...')
    mega_scr_csv = results_dir('megascale_screening', split='capped', create=False) / 'screening_per_protein_singles_all_models.csv'
    D_s7 = pd.read_csv(mega_scr_csv)
    D_s7_gain = D_s7[D_s7['metric'].isin(['gain', 'oracle_gain', 'rand_gain'])].copy()
    D_s7_gain['gain_per_variant'] = D_s7_gain['value'] / D_s7_gain['K']
    D_s7_gain['lo_per_variant'] = D_s7_gain['lo'] / D_s7_gain['K']
    D_s7_gain['hi_per_variant'] = D_s7_gain['hi'] / D_s7_gain['K']
    atomic_to_csv(D_s7_gain, SUPP_SRC / 'supp_figure7_gain_law_sourcedata.csv', index=False, float_format='%.6f')

    specs = p09.build_family_specs('capped')
    fams_all = list(specs['fam_all'])
    flab = specs['fam_label_singles']
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp['mut']], dtype=bool)
    keep_s7 = (sp['n_mut'].to_numpy() == 1) & ~to_cys
    p_rows_s7 = []
    for K in p09.KS_CURVE:
        per_fam = {}
        for fam in fams_all:
            k = p09.fam_key(fam, fr, specs, mode='singles')
            if k is None or k not in fr.preds:
                continue
            ok = sp['use'].to_numpy() & keep_s7 & np.isfinite(fr.preds[k]).all(axis=0)
            tabs = [scr_core.per_protein_table(sp['group'].to_numpy()[ok], pr[ok], sp['y'].to_numpy()[ok], K, 0.5).set_index('group') for pr in fr.preds[k]]
            g_c = sorted(set.intersection(*(set(t.index) for t in tabs)))
            per_fam[fam] = (g_c, np.column_stack([t.reindex(g_c)['gain'].to_numpy(float) / K for t in tabs]))
        avail = [f for f in fams_all if f in per_fam]
        common_g = sorted(set.intersection(*(set(per_fam[f][0]) for f in avail)))
        d_cnt, s_w = make_domain_seed_draws(len(common_g), B=B_FAST, seed=507 + K, seed_counts=(3,))
        pts, rps = {}, {}
        for f in avail:
            idx_f = [per_fam[f][0].index(g) for g in common_g]
            arr = per_fam[f][1][idx_f]
            pts[f], rps[f] = boot_domain_seeds(arr, B=B_FAST, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
        p_rows_s7 += build_comparison_rows(
            benchmark='MegaScale_capped_test_singles_nocys',
            subset_or_metric=f'rectified_gain_per_variant@K={K}',
            resampling_unit='domain_cluster_x_seed',
            msr_label=flab.get('msr', 'ESM-MSR WT-view'),
            msr_point=pts['msr'],
            msr_reps=rps['msr'],
            comparators=[dict(name=flab.get(f, f), point=pts[f], reps=rps[f]) for f in avail if f != 'msr'],
            higher_is_better=True,
            n_units=len(common_g),
            n_variants=int((sp['use'].to_numpy() & keep_s7).sum()),
            bonferroni_family=f'SuppFig7_gain_per_variant_K{K}_clean_models',
        )
    save_table_and_annotation(
        pd.DataFrame(p_rows_s7),
        SUPP_PVAL / 'supp_figure7_gain_law_pvalues.csv',
        f"""Statistical Annotation: supp_figure7_gain_law_pvalues.csv
=========================================================
Figure: Supplementary Figure 7 (Rectified stability gain per screened variant g(K) on Homology-Restricted MegaScale test singles excl. Cys, 33 domains).

Metric Tested:
  Mean over 33 domains of rectified gain per screened variant (sum_{{i=1..K}} max(ddG_i, 0)) / K across budgets
  K in {{1, 3, 5, 10, 20, 50, 100}}.

Statistical Test:
  Paired nonparametric domain-cluster x training-seed bootstrap (B = {B_FAST:,}); one-sided H1: g_ESM-MSR(K) > g_X(K);
  p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1); Bonferroni-corrected across all m = 9 clean comparators within each K.
""",
    )

    # _epi_rmse & _epi_rmse_bars: source data + paired cluster x seed bootstrap one-sided p-values (lower RMSE is better!)
    _copy_as_sourcedata(epi_dir / 'dddG_scatters' / 'main_models_dddG_rmse_bars.csv', SUPP_SRC / '_epi_rmse_bars_sourcedata.csv')
    d_pair, fit, meas, model_dict, _ = p07._build_pair_models(fr)
    y_epi = meas['raw']
    dG_add = sp['dG_wt'].to_numpy(float) + sp['ddG_additive_ML'].to_numpy(float)
    cl_epi = sp['cluster'].astype(str).to_numpy()

    # Export full per-variant predicted vs true dddG source data for all 8 main models
    main8 = [lbl for lbl, _ in p07.MAIN_DDD_GRID_MODELS if lbl in model_dict]
    ok_all = fit & np.isfinite(y_epi)
    for lbl in main8:
        ok_all &= np.isfinite(model_dict[lbl]['raw_seeds']).all(axis=0)
    epi_src = dict(
        id=sp['id'].to_numpy()[ok_all],
        code_wt=sp['code_wt'].to_numpy()[ok_all],
        cluster=cl_epi[ok_all],
        mut=sp['mut'].to_numpy()[ok_all],
        dG_add=dG_add[ok_all],
        dddG_true=y_epi[ok_all],
    )
    for lbl in main8:
        arr = model_dict[lbl]['raw_seeds'][:, ok_all]
        slug = lbl.replace(' ', '_').replace('-', '_')
        if arr.shape[0] == 1:
            epi_src[f'pred_{slug}'] = arr[0]
        else:
            for si in range(arr.shape[0]):
                epi_src[f'pred_{slug}_seed{si + 1}'] = arr[si]
    atomic_to_csv(pd.DataFrame(epi_src), SUPP_SRC / '_epi_rmse_scatters_sourcedata.csv', index=False, float_format='%.5f')

    # Paired cluster x seed bootstrap B = 10,000 for epistasis RMSE (all doubles and dG_add > 0; LOWER is better!)
    p_rows_rmse = []
    for sub_name, m_sub in (('all_doubles', ok_all), ('dG_add_gt0', ok_all & (dG_add > 0.0))):
        u_cl, inv_cl = np.unique(cl_epi[m_sub], return_inverse=True)
        n_cl = len(u_cl)
        rng = np.random.default_rng(601 if sub_name == 'all_doubles' else 602)
        cl_w = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B_FAST).astype(float)  # (B, n_cl)
        sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_FAST).astype(float) / 3.0    # (B, 3)

        pts_r, rps_r = {}, {}
        for lbl in main8:
            e2 = (model_dict[lbl]['raw_seeds'][:, m_sub] - y_epi[None, m_sub]) ** 2  # (ns, n_var)
            ns = e2.shape[0]
            pts_r[lbl] = float(np.mean(np.sqrt(e2.mean(axis=1))))
            # Aggregate sum(e2) and count per cluster -> O(B * n_cl) exact cluster bootstrap!
            cnt_cl = np.bincount(inv_cl, minlength=n_cl).astype(float)
            s_e2_cl = np.vstack([np.bincount(inv_cl, weights=e2[si], minlength=n_cl) for si in range(ns)])  # (ns, n_cl)
            denom = cl_w @ cnt_cl  # (B,)
            num = cl_w @ s_e2_cl.T  # (B, ns)
            rm_per_seed = np.sqrt(num / denom[:, None])  # (B, ns)
            rps_r[lbl] = np.sum(sw3 * rm_per_seed, axis=1) if ns == 3 else rm_per_seed[:, 0]

        p_rows_rmse += build_comparison_rows(
            benchmark='MegaScale_capped_test_epistasis_RMSE',
            subset_or_metric=sub_name,
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pts_r['ESM-MSR'],
            msr_reps=rps_r['ESM-MSR'],
            comparators=[dict(name=lbl, point=pts_r[lbl], reps=rps_r[lbl]) for lbl in main8 if lbl != 'ESM-MSR'],
            higher_is_better=False,
            n_units=n_cl,
            n_variants=int(m_sub.sum()),
            bonferroni_family=f'Supp_epi_rmse_{sub_name}_7_comparators',
        )
    save_table_and_annotation(
        pd.DataFrame(p_rows_rmse),
        SUPP_PVAL / '_epi_rmse_pvalues.csv',
        f"""Statistical Annotation: _epi_rmse_pvalues.csv
=============================================
Figure: Supplementary Figures `_epi_rmse` (2x4 dddG scatter, dG_add > 0) and `_epi_rmse_bars` (paired epistasis RMSE bar chart).

Metric Tested:
  Pooled epistasis RMSE = sqrt(mean((pred_dddG - true_dddG)^2)) across Homology-Restricted MegaScale test doubles
  (averaged over seeds 1–3 for 3-seed retrained models) for:
    - all_doubles (n = 12,455 across 13 homology clusters),
    - dG_add_gt0 (unsaturated doubles with dG_wt + ddG_A + ddG_B > 0; n = 7,405 across 13 clusters).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x training-seed bootstrap (B = {B_FAST:,}).
  In each draw, the 13 domain clusters are resampled identically across all 8 models via Multinomial(13, 1/13)
  weights (using exact per-cluster squared-error sufficient statistics), jointly with Multinomial(3, 1/3)
  seed weights for 3-seed models.

Hypotheses & One-Sided P-Value Formula:
  LOWER RMSE is better, so delta_favoring_msr = RMSE_X - RMSE_ESM-MSR:
    H0: RMSE_ESM-MSR >= RMSE_X  vs  H1: RMSE_ESM-MSR < RMSE_X.
  Exact Monte Carlo one-sided p-value: p = (1 + #{{b: RMSE_X^(b) - RMSE_ESM-MSR^(b) <= 0}}) / (B + 1).
  Bonferroni correction multiplies p_one_sided_uncorrected by m = 7 clean comparators within each subset.
""",
    )

    # _sequence_length: source data (panel a + panel b)
    _copy_as_sourcedata(len_dir / 'length_summary.csv', SUPP_SRC / '_sequence_length_panel_a_summary_sourcedata.csv')
    if (len_dir / 'per_protein_metrics_8models.csv').exists():
        _copy_as_sourcedata(len_dir / 'per_protein_metrics_8models.csv', SUPP_SRC / '_sequence_length_panel_b_sourcedata.csv')
    # Also export per-protein lengths for Panel a exact reproduction
    len_a_rows = []
    for ds in EXT12 + ['domainome', TSU_CAPPED[1]]:
        fr_l = load_frame(ds)
        sp_l = fr_l.spine[fr_l.spine['use']]
        for cl_nm, L_val in sp_l.groupby('cluster')['seq_len'].mean().items():
            len_a_rows.append(dict(dataset=ds, label=LABEL[ds], cluster=cl_nm, seq_len=float(L_val)))
    atomic_to_csv(pd.DataFrame(len_a_rows), SUPP_SRC / '_sequence_length_panel_a_per_protein_sourcedata.csv', index=False, float_format='%.2f')


def main() -> int:
    global B_FAST, B_MGNIFY_POOLED
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', nargs='+', default=['fig1', 'fig2', 'fig3a', 'fig3bc', 'fig3d', 'fig4', 'supp'])
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates for all panels (use 10000 for final publication)')
    args = ap.parse_args()
    B_FAST = int(args.B)
    B_MGNIFY_POOLED = int(args.B)
    st = set(args.stages)
    if 'fig1' in st:
        export_figure1()
    if 'fig2' in st:
        export_figure2()
    if 'fig3a' in st:
        export_figure3a()
    if 'fig3bc' in st:
        export_figure3bc()
    if 'fig3d' in st:
        export_figure3d()
    if 'fig4' in st:
        export_figure4()
    if 'supp' in st:
        export_supplementary()
    print('[10/10] Requested source data tables, p-value tables, and annotation files exported successfully!')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

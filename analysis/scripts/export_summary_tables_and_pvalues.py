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
from scipy.stats import pearsonr, spearmanr, wilcoxon

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import screening as scr_core
from msr_analysis.boot import PooledRanks, bootstrap_rho, ci
from msr_analysis.common import epi_rows
from msr_analysis.data import Frame, load_frame
from msr_analysis.external import EXT_ORDER, fresh_frames, seed_frame
from msr_analysis.heldout import excluded as heldout_excluded, flags as heldout_flags
from msr_analysis.paths import (
    MSR_ROOT,
    P0,
    PUBLIC,
    REFERENCE,
    atomic_to_csv,
    atomic_write_text,
    resolve_bench_family_dir,
    resolve_family_dir,
    results_dir,
    runner_folder,
)
from msr_analysis.proteingym import (
    PG_CATEGORIES,
    SIGMAS,
    boot_pgym_categories,
    load_all_models_pgym,
    load_sigma_pgym,
    pgym_reference,
)
from msr_analysis.registry import EXT13, LABEL, TSU_CAPPED
from msr_analysis.stats import (
    bonferroni,
    boot_domain_seeds,
    boot_pvalue,
    holm,
    make_domain_seed_draws,
    model_family_for_seed_pairing,
    seed_sd,
    seed_weights_for_family,
)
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
MAIN_ONLY = False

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
    """Two-sided empirical bootstrap p-value with 1/(B+1) finite-sample floor for H0: delta = 0 vs H1: delta != 0."""
    return float(boot_pvalue(np.asarray(delta_draws, dtype=float), null=0.0, alternative='two-sided'))


def _seed_sd_from_matrix(arr: np.ndarray) -> float:
    """Compute cross-seed sample SD (ddof=1) of per-seed unit means for a ``(n_units, n_seeds)`` matrix."""
    a = np.asarray(arr, dtype=float)
    if a.ndim < 2 or a.shape[1] <= 1:
        return np.nan
    with np.errstate(invalid='ignore'):
        per_seed = np.nanmean(a, axis=0)
    return float(seed_sd(per_seed))


def apply_holm_to_rows(
    rows: list[dict],
    *,
    family_name: str,
    indices: list[int] | None = None,
) -> None:
    """Apply step-down Holm-Bonferroni AND standard Bonferroni in place to selected rows."""
    idxs = list(range(len(rows))) if indices is None else list(indices)
    valid = [i for i in idxs if np.isfinite(rows[i].get('p_one_sided_uncorrected', np.nan))]
    m = len(valid)
    if m == 0:
        return
    p1_raw = [float(rows[i]['p_one_sided_uncorrected']) for i in valid]
    p2_raw = [float(rows[i].get('p_two_sided_uncorrected', np.nan)) for i in valid]
    p1_holm = holm(p1_raw)
    p2_holm = holm(p2_raw) if all(np.isfinite(x) for x in p2_raw) else [np.nan] * m
    p1_bonf = bonferroni(p1_raw)
    p2_bonf = bonferroni(p2_raw) if all(np.isfinite(x) for x in p2_raw) else [np.nan] * m
    for pos, i in enumerate(valid):
        rows[i]['fwer_m'] = int(m)
        rows[i]['p_one_sided_holm'] = float(p1_holm[pos])
        rows[i]['p_two_sided_holm'] = float(p2_holm[pos])
        rows[i]['p_one_sided_bonf'] = float(p1_bonf[pos])
        rows[i]['p_two_sided_bonf'] = float(p2_bonf[pos])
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
    msr_seed_sd: float = np.nan,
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
            seed_sd_msr=float(msr_seed_sd) if np.isfinite(msr_seed_sd) else np.nan,
            seed_sd_comparator=float(c['seed_sd']) if np.isfinite(c.get('seed_sd', np.nan)) else np.nan,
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
            p_one_sided_bonf=np.nan,
            p_two_sided_bonf=np.nan,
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
            seed_sd_msr=float(msr_seed_sd) if np.isfinite(msr_seed_sd) else np.nan,
            seed_sd_comparator=float(w['seed_sd_comparator']) if np.isfinite(w.get('seed_sd_comparator', np.nan)) else np.nan,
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
            p_one_sided_bonf=p_iut_one,
            p_two_sided_bonf=p_iut_two,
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
            seed_sd_msr=float(entry['seed_sd']) if np.isfinite(entry.get('seed_sd', np.nan)) else np.nan,
            seed_sd_comparator=np.nan,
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
            p_one_sided_bonf=np.nan,
            p_two_sided_bonf=np.nan,
            fwer_family='excluded_from_clean_family',
            notes=entry.get('notes', ''),
        ))
    apply_holm_to_rows(rows, family_name=fwer_family, indices=clean_indices)
    return rows


def _preserve_companion_metrics(df: pd.DataFrame, out_csv: Path, annotation_text: str) -> tuple[pd.DataFrame, str]:
    """Carry forward deterministic companion columns (pearson_r_*, rmse_*, n_variants) and note if present on disk."""
    comp_cols = ('pearson_r_msr', 'pearson_r_comparator', 'rmse_msr', 'rmse_comparator')
    ann_out = annotation_text.strip()
    if out_csv.exists() and not any(c in df.columns for c in comp_cols):
        try:
            old = pd.read_csv(out_csv)
        except Exception:
            old = None
        if old is not None and any(c in old.columns for c in comp_cols):
            join_cols = [c for c in ('benchmark', 'subset_or_metric', 'test_type', 'msr_model', 'comparator') if c in df.columns and c in old.columns]
            if len(join_cols) == 5:
                keep = join_cols + [c for c in comp_cols if c in old.columns]
                old_sub = old[keep].drop_duplicates(subset=join_cols, keep='first')
                merged = df.merge(old_sub, on=join_cols, how='left')
                if 'n_variants' in old.columns and 'n_variants' in merged.columns:
                    old_nv = old[join_cols + ['n_variants']].drop_duplicates(subset=join_cols, keep='first').rename(columns={'n_variants': '_old_nv'})
                    merged = merged.merge(old_nv, on=join_cols, how='left')
                    merged['n_variants'] = merged['n_variants'].where(merged['n_variants'].notna(), merged['_old_nv'])
                    merged = merged.drop(columns=['_old_nv'])
                df = merged
                ann_path = out_csv.with_name(out_csv.stem + '_annotation.txt')
                marker = 'Companion Point Metrics (No Additional Significance Testing):'
                if ann_path.exists() and marker not in ann_out:
                    old_txt = ann_path.read_text(encoding='utf-8')
                    if marker in old_txt:
                        ann_out = ann_out + '\n\n' + old_txt[old_txt.index(marker):].strip()
    return df, ann_out


def save_table_and_annotation(df: pd.DataFrame, out_csv: Path, annotation_text: str) -> None:
    df_out, ann_out = _preserve_companion_metrics(df, out_csv, annotation_text)
    atomic_to_csv(df_out, out_csv, index=False, float_format='%.6g')
    ann_path = out_csv.with_name(out_csv.stem + '_annotation.txt')
    atomic_write_text(ann_path, ann_out + '\n')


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
    p_rows_b = []
    sd_b_lookup: dict[tuple[str, str], float] = {}
    ci_b_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    for sub_name in ('overall', 'stabilizing', 'destabilizing'):
        models_here = [name_map.get(c['name'], c['name']) for c in cols_b if (sub_name, name_map.get(c['name'], c['name'])) in vals_b]
        # Align on common domain set across models for this subset
        common_doms = sorted(set.intersection(*(set(vals_b[(sub_name, m)].index) for m in models_here)))
        seed_b = 101 + len(p_rows_b)
        d_cnt, _ = make_domain_seed_draws(len(common_doms), B=B_FAST, seed=seed_b, seed_counts=(3,))
        pt_map, rep_map, sd_map = {}, {}, {}
        for m in models_here:
            arr = vals_b[(sub_name, m)].reindex(common_doms).to_numpy(float)
            pt, rp = boot_domain_seeds(arr, B=B_FAST, seed=seed_b, counts=d_cnt, family=m)
            pt_map[m], rep_map[m] = pt, rp
            sd_map[m] = _seed_sd_from_matrix(arr)
            sd_b_lookup[(sub_name, m)] = sd_map[m]
            lo_b, hi_b = ci(rp)
            ci_b_lookup[(sub_name, m)] = (float(lo_b), float(hi_b))
        comps = [dict(name=m, point=pt_map[m], reps=rep_map[m], seed_sd=sd_map[m]) for m in models_here if m != 'ESM-MSR']
        p_rows_b += build_comparison_rows(
            benchmark='MegaScale_capped_test',
            subset_or_metric=f'per_domain_mean_spearman_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pt_map['ESM-MSR'],
            msr_reps=rep_map['ESM-MSR'],
            msr_seed_sd=sd_map['ESM-MSR'],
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
                models_spec=[dict(name=m, point=pt_map[m], reps=rep_map[m], seed_sd=sd_map[m]) for m in models_here],
                n_units=len(common_doms),
                n_variants=n_var_b[sub_name],
                fwer_family=f'Figure1b_stabilizing_above_zero_{len(models_here)}_models',
                test_type='above_zero',
            )
    # Attach seed_sd (and fresh B_FAST CIs on MAIN_SRC) to spearman_stab_destab.csv and its source_data copy
    targets_1b = (MAIN_SRC / 'figure1_panel_b_summary_sourcedata.csv',) if MAIN_ONLY else (
        mega_dir / 'spearman_stab_destab.csv',
        MAIN_SRC / 'figure1_panel_b_summary_sourcedata.csv',
    )
    for p_ss in targets_1b:
        if p_ss.exists():
            df_ss = pd.read_csv(p_ss)
            df_ss['seed_sd'] = [sd_b_lookup.get((str(r.subset), name_map.get(str(r.column), str(r.column))), np.nan) for r in df_ss.itertuples()]
            if p_ss == MAIN_SRC / 'figure1_panel_b_summary_sourcedata.csv':
                lo_new, hi_new = [], []
                for r in df_ss.itertuples():
                    k_ci = (str(r.subset), name_map.get(str(r.column), str(r.column)))
                    if k_ci in ci_b_lookup:
                        lo_new.append(ci_b_lookup[k_ci][0])
                        hi_new.append(ci_b_lookup[k_ci][1])
                    else:
                        lo_new.append(float(r.lo))
                        hi_new.append(float(r.hi))
                df_ss['lo'] = lo_new
                df_ss['hi'] = hi_new
                df_ss['B'] = B_FAST
            atomic_to_csv(df_ss, p_ss, index=False, float_format='%.6g')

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
    sd_1c_lookup: dict[tuple[str, str], float] = {}
    ci_1c_lookup: dict[tuple[str, str], tuple[float, float]] = {}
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
        seed_nd = 502 + len(p_rows_1c)
        d_cnt_nd, _ = make_domain_seed_draws(len(common_d), B=B_FAST, seed=seed_nd, seed_counts=(3,))
        pts_nd, rps_nd, sds_nd = {}, {}, {}
        for m in models_here:
            arr = vmap[m].reindex(common_d).to_numpy(float)
            pts_nd[m], rps_nd[m] = boot_domain_seeds(arr, B=B_FAST, seed=seed_nd, counts=d_cnt_nd, family=m)
            sds_nd[m] = _seed_sd_from_matrix(arr)
            sd_1c_lookup[(sub_name, m)] = sds_nd[m]
            lo_nd, hi_nd = ci(rps_nd[m])
            ci_1c_lookup[(sub_name, m)] = (float(lo_nd), float(hi_nd))
        comps_nd = [dict(name=m, point=pts_nd[m], reps=rps_nd[m], seed_sd=sds_nd[m]) for m in models_here if m != 'ESM-MSR']
        p_rows_1c += build_comparison_rows(
            benchmark='MegaScale_capped_test',
            subset_or_metric=f'rectified_NDCG96_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pts_nd['ESM-MSR'],
            msr_reps=rps_nd['ESM-MSR'],
            msr_seed_sd=sds_nd['ESM-MSR'],
            comparators=comps_nd,
            higher_is_better=True,
            n_units=len(common_d),
            n_variants=int((m_sub & np.isfinite(y) & fr.spine['domain'].isin(common_d)).sum()),
            fwer_family=f'Figure1c_NDCG96_{sub_name}_{len(comps_nd)}_comparators',
        )
    targets_1c = (MAIN_SRC / 'figure1_panel_c_ndcg96_summary_sourcedata.csv',) if MAIN_ONLY else (
        mega_dir / 'ndcg96_singles_doubles.csv',
        MAIN_SRC / 'figure1_panel_c_ndcg96_summary_sourcedata.csv',
    )
    for p_nd in targets_1c:
        if p_nd.exists():
            df_nd = pd.read_csv(p_nd)
            df_nd['seed_sd'] = [sd_1c_lookup.get((str(r.subset), name_map.get(str(r.column), str(r.column))), np.nan) for r in df_nd.itertuples()]
            if p_nd == MAIN_SRC / 'figure1_panel_c_ndcg96_summary_sourcedata.csv':
                lo_new, hi_new = [], []
                for r in df_nd.itertuples():
                    k_ci = (str(r.subset), name_map.get(str(r.column), str(r.column)))
                    if k_ci in ci_1c_lookup:
                        lo_new.append(ci_1c_lookup[k_ci][0])
                        hi_new.append(ci_1c_lookup[k_ci][1])
                    else:
                        lo_new.append(float(r.lo))
                        hi_new.append(float(r.hi))
                df_nd['lo'] = lo_new
                df_nd['hi'] = hi_new
                df_nd['B'] = B_FAST
            atomic_to_csv(df_nd, p_nd, index=False, float_format='%.6g')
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
    d_cnt_c, _ = make_domain_seed_draws(len(common_doms_c), B=B_FAST, seed=202, seed_counts=(3,))
    p_rows_c = []
    pt_c, rep_c, sd_c = {}, {}, {}
    for sub_name in ('epistatic', 'additive'):
        for m in models_c:
            if (sub_name, m) not in vals_c:
                continue
            arr = vals_c[(sub_name, m)].reindex(common_doms_c).to_numpy(float)
            pt, rp = boot_domain_seeds(arr, B=B_FAST, seed=202, counts=d_cnt_c, family=m)
            pt_c[(sub_name, m)], rep_c[(sub_name, m)], sd_c[(sub_name, m)] = pt, rp, _seed_sd_from_matrix(arr)
        comps = [
            dict(name=m, point=pt_c[(sub_name, m)], reps=rep_c[(sub_name, m)], seed_sd=sd_c[(sub_name, m)])
            for m in models_c if m != 'ESM-MSR' and (sub_name, m) in pt_c
        ]
        p_rows_c += build_comparison_rows(
            benchmark='MegaScale_capped_test_doubles',
            subset_or_metric=f'per_domain_mean_spearman_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pt_c[(sub_name, 'ESM-MSR')],
            msr_reps=rep_c[(sub_name, 'ESM-MSR')],
            msr_seed_sd=sd_c[(sub_name, 'ESM-MSR')],
            comparators=comps,
            higher_is_better=True,
            n_units=len(common_doms_c),
            n_variants=n_var_c,
            fwer_family=f'Figure1d_{sub_name}_{len(comps)}_comparators',
        )

    # Within-model epistatic > additive tests (one-sided Holm-adjusted matches Figure 1d brackets; uncorrected, two-sided, and Bonf also reported)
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
            seed_sd_msr=float(sd_c[('epistatic', m)]) if np.isfinite(sd_c[('epistatic', m)]) else np.nan,
            seed_sd_comparator=float(sd_c[('additive', m)]) if np.isfinite(sd_c[('additive', m)]) else np.nan,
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
            p_one_sided_bonf=np.nan,
            p_two_sided_bonf=np.nan,
            fwer_family='excluded_from_clean_family',
            notes=f'One-sided Holm-adjusted (m={m_within}) paired bootstrap matches Figure 1d brackets (testing directional expectation that epistatic view improves over additive sum); uncorrected, two-sided, and Bonferroni also reported.',
        ))
    apply_holm_to_rows(within_rows, family_name=f'Figure1d_within_model_{m_within}_models')
    p_rows_c.extend(within_rows)

    # Refresh B_FAST CIs and seed_sd in figure1_panel_d_summary_sourcedata.csv
    p_1d_sum = MAIN_SRC / 'figure1_panel_d_summary_sourcedata.csv'
    if p_1d_sum.exists():
        df_1d = pd.read_csv(p_1d_sum)
        lo_1d, hi_1d, sd_1d = [], [], []
        for r in df_1d.itertuples():
            m_disp = name_map.get(str(r.column), str(r.column))
            k_c = (str(r.subset), m_disp)
            if k_c in rep_c:
                lv, hv = ci(rep_c[k_c])
                lo_1d.append(float(lv))
                hi_1d.append(float(hv))
                sd_1d.append(float(sd_c[k_c]))
            else:
                lo_1d.append(float(r.lo))
                hi_1d.append(float(r.hi))
                sd_1d.append(np.nan)
        df_1d['lo'] = lo_1d
        df_1d['hi'] = hi_1d
        df_1d['seed_sd'] = sd_1d
        df_1d['B'] = B_FAST
        atomic_to_csv(df_1d, p_1d_sum, index=False, float_format='%.6g')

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

    # Paired p-values from exact domain x seed bootstrap replicates at B = B_FAST
    # Rebuild replicates in-memory via p06's exact EPI_LIB.boot_epistasis_models whenever the
    # gitignored .npz is absent or does not match B_FAST (guarantees uniform B without dirtying SI files).
    npz_path = supp_dir / 'fig5_epistasis_levels_p0_reps_test.npz'
    T_p0: pd.DataFrame | None = None
    reps_all: np.ndarray | None = None
    models_z: list[str] = []
    metrics_z: list[str] = []
    B_z = 0
    if npz_path.exists() and (supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv').exists():
        z = np.load(npz_path, allow_pickle=True)
        if int(z['B']) == B_FAST:
            T_p0 = pd.read_csv(supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv')
            reps_all = z['reps']
            models_z = [str(x) for x in z['models']]
            metrics_z = [str(x) for x in z['metrics']]
            B_z = int(z['B'])

    if T_p0 is None or reps_all is None:
        import json as _json
        from msr_analysis import epistasis as EPI_LIB
        from msr_analysis.data import _align_id
        from msr_analysis.final_runs import load_final_frame
        from msr_analysis.paths import BASE

        print(f'  [fig2] Computing exact per-domain epistasis hierarchy bootstrap at B={B_FAST:,}...')
        fr_epi = load_frame('tsuboyama_capped_test')
        sp_e, p_e = fr_epi.spine, fr_epi.preds
        ids_e = sp_e['id'].to_numpy(dtype=object)
        epi_sp = p06._prep_epi_spine(sp_e)
        tables_map: dict[tuple[str, int], object] = {}
        models_spec: list[tuple[str, str, str]] = []

        f_fin = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0'])
        revs = [p06._ctx_rev_for_seed(sp_e, 'test', s) for s in (1, 2, 3)]
        have_ctx = all(rv is not None for rv in revs)
        p0_wt = f_fin.preds['FINAL_p0:wt'] if (f_fin is not None and 'FINAL_p0:wt' in f_fin.preds) else p_e['msrp0:wt']
        p0_comb = f_fin.preds['FINAL_p0:comb'] if (f_fin is not None and 'FINAL_p0:comb' in f_fin.preds) else p_e['msrp0:comb']
        for s in (1, 2, 3):
            heads = ('epi', 'ctx', 'add') if have_ctx else ('epi', 'add')
            tables_map[('p0', s)] = p06._make_epi_table_fast(epi_sp, p0_wt[s - 1], p0_comb[s - 1], heads=heads, wt_rev=revs[s - 1] if have_ctx else None)
        models_spec.append((p06.P0_EPI_NAME, 'p0', 'epi'))
        if have_ctx:
            models_spec.append((p06.P0_CTX_NAME, 'p0', 'ctx'))

        plain = [
            ('ME stage 2', 'me2', 'me1'), ('ThermoMPNN-D', 'tmpnnd', 'tmpnn'), ('SPURS multi', 'spursm', 'spurs'),
            ('ProSST', 'prosst:comb', 'prosst'),
            ('ESM3-small-open', 'msrrel@0:comb', 'msrrel@0:wt'), ('ProteinMPNN', 'pmpnn', 'pmpnn+'),
            ('GeoDDG-3D', 'geoddg', 'geoddg+'), ('Rosetta', 'rosetta', 'rosetta+'), ('ESM3ΔG', 'esm3dg', 'esm3dg+'),
        ]
        for name, direct, add in plain:
            if direct not in p_e or add not in p_e:
                continue
            ns = p_e[direct].shape[0]
            for s in range(ns):
                tables_map[(name, s + 1)] = p06._make_epi_table_fast(
                    epi_sp, p_e[add][min(s, p_e[add].shape[0] - 1)], p_e[direct][s], heads=('epi', 'add')
                )
            models_spec.append((name, name, 'epi'))

        unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
        have_unf = all((unf_dir / f'seed{sd}' / 'tsuboyama_test.csv').exists() for sd in (1, 2, 3))
        if have_unf:
            for sd in (1, 2, 3):
                d_u = pd.read_csv(unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'], low_memory=False)
                s_u = _align_id(ids_e, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_single_additive'].to_numpy())
                m_u = _align_id(ids_e, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_multi'].to_numpy())
                tables_map[('spurs_unf', sd)] = p06._make_epi_table_fast(epi_sp, s_u, m_u, heads=('epi', 'add'))
            models_spec.append(('SPURS multi (unfrozen)', 'spurs_unf', 'epi'))

        dg_json = _json.loads((REFERENCE / 'dG_wt.json').read_text())
        c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp_e['code'].astype(str)])
        wt_true = np.where((sp_e['n_mut'] == 1).to_numpy(), sp_e['y'].to_numpy(float), sp_e['ddG_additive_ML'].to_numpy(float))
        tables_map[('neg_dg_add', 1)] = p06._make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
        models_spec.append(('−dG_add', 'neg_dg_add', 'epi'))

        T_all, reps_raw, metrics_z = EPI_LIB.boot_epistasis_models(
            tables_map, models_spec, B=B_FAST, seed=11, jobs=WORKERS, extended=True,
        )
        T_all = T_all.assign(split='test')
        all_names = [ms[0] for ms in models_spec]
        spurs_src = 'SPURS multi (unfrozen)' if have_unf else 'SPURS multi'
        p0_src_names = (
            [p06.P0_EPI_NAME]
            + ([p06.P0_CTX_NAME] if have_ctx else [])
            + ['ME stage 2', 'ThermoMPNN-D', spurs_src, 'ProSST', 'ESM3-small-open', 'ProteinMPNN', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG', '−dG_add']
        )
        p0_src_names = [n for n in p0_src_names if n in all_names]
        p0_rename = {'SPURS multi (unfrozen)': 'SPURS multi'}
        p0_idx = [all_names.index(n) for n in p0_src_names]
        models_z = [p0_rename.get(n, n) for n in p0_src_names]
        T_p0 = T_all[T_all['model'].isin(p0_src_names)].copy()
        T_p0['model'] = T_p0['model'].map(lambda x: p0_rename.get(x, x))
        reps_all = reps_raw[:, p0_idx, :]
        B_z = B_FAST
        np.savez(npz_path, reps=reps_all, models=np.array(models_z), metrics=np.array(metrics_z), B=B_z)
        if not MAIN_ONLY:
            atomic_to_csv(T_p0, supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv', index=False, float_format='%.5f')
            atomic_to_csv(T_p0, supp_dir / 'fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv', index=False, float_format='%.5f')

    atomic_to_csv(T_p0, MAIN_SRC / 'figure2_panel_e_epistasis_hierarchy_sourcedata.csv', index=False, float_format='%.5f')
    atomic_to_csv(T_p0, MAIN_SRC / 'figure2_panels_d_to_h_epistasis_hierarchy_sourcedata.csv', index=False, float_format='%.5f')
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
        ('line_rho', 'all_doubles'), ('line_rho_sub0', 'dG_add_gt0'),
        ('cell_mag_pooled', 'all_doubles'), ('cell_mag_pooled_sub0', 'dG_add_gt0'),
    ]
    p_rows = []
    for met, regime in levels:
        if met not in metrics_z:
            continue
        j_m = metrics_z.index(met)
        pt_sub = T_p0[T_p0['metric'] == met].set_index('model')['value']
        sd_sub = T_p0[T_p0['metric'] == met].set_index('model')['seed_sd'] if 'seed_sd' in T_p0.columns else pd.Series(dtype=float)
        msr_pt = float(pt_sub.get(p06.P0_EPI_NAME, np.nan))
        msr_sd_2e = float(sd_sub.get(p06.P0_EPI_NAME, np.nan))
        msr_rp = reps_all[:, i_msr, j_m]
        n_v = int(df_b.shape[0]) if regime == 'all_doubles' else int((df_b['dG_add'] > 0).sum())
        comps = []
        floor_specs = []
        for idx_c, raw_m in enumerate(models_z):
            if raw_m not in pt_sub.index:
                continue
            disp_m = disp_map.get(raw_m, raw_m)
            is_internal = raw_m in (p06.P0_CTX_NAME, '−dG_add')
            sd_m = float(sd_sub.get(raw_m, np.nan))
            floor_specs.append(dict(
                name=disp_m,
                point=float(pt_sub[raw_m]),
                reps=reps_all[:, idx_c, j_m],
                seed_sd=sd_m,
                internal_variant=is_internal,
                notes='Internal control / floor ceiling (excluded from clean external model Holm family).' if is_internal else '',
            ))
            if idx_c == i_msr:
                continue
            comps.append(dict(
                name=disp_m,
                point=float(pt_sub[raw_m]),
                reps=reps_all[:, idx_c, j_m],
                seed_sd=sd_m,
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
            msr_seed_sd=msr_sd_2e,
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
Figure / Panel: Main-Text Figure 2, Panels d–h (Four-level domain-grouped epistasis residual hierarchy on Homology-Restricted MegaScale test doubles).

Metrics Tested:
  All 4 per-domain epistasis levels (mean Spearman's rho across the 13 test domains) on unlinked latent predictions in both regimes (all doubles, n = 12,455; unsaturated doubles dG_add > 0, n = 7,405):
    1. naive_rho / naive_rho_sub0: per-domain raw Spearman's rho between predicted and measured δΔΔG.
    2. beyond_rho / beyond_rho_sub0: per-domain floor-corrected residual rho subtracting adaptive quantile-bin smoothers (<=15 bins, >=25 doubles/bin) fitted separately inside each domain on measured dG_add = dG_wt + ddG_A + ddG_B and predicted ddG'_A + ddG'_B (dG_wt is constant within each domain, collapsing -dG_add to 0.000).
    3. line_rho / line_rho_sub0: per-domain Spearman's rho of site-pair-centered row/column partner-identity main effects (>= 3 cells per row/col inside matrices >= 20 cells).
    4. cell_mag_pooled / cell_mag_pooled_sub0: per-domain Spearman's rho across NaN-aware double-centered mutant-pair cells (per-domain floor-corrected measured r vs. unsmoothed predicted δΔΔG').

Statistical Test & Resampling Procedure:
  Exact vectorized paired domain x training-seed bootstrap replicates saved by pipeline p06
  (`fig5_epistasis_levels_p0_reps_test.npz`, B = {B_z:,}, N_domains = {n_dom} test domains with doubles).
  Because every metric is evaluated strictly within each domain d, joint [domain x seed] resampling averages per-domain scores across resampled domains and training seeds.

Hypotheses & Test Types Included:
  - pairwise: H0: rho_ESM-MSR <= rho_X vs H1 (one-sided): rho_ESM-MSR > rho_X (and two-sided !=).
  - iut_beats_all_clean: Berger (1982) Intersection-Union Test of ESM-MSR strictly beating ALL 8 clean external
    comparators simultaneously (p_IUT = max_j p_j; zero multiplicity penalty).
  - above_zero_floor: H0: rho_X <= 0 vs H1 (one-sided): rho_X > 0 (and two-sided != 0) for EVERY model X across
    all 4 levels and both regimes, directly testing which models escape the zero/floor baseline (especially at cell level).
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
  - B = {B_z:,} matches the canonical p06 pipeline replicates (minimum resolution 1 / ({B_z + 1:,}) = {1.0 / (B_z + 1):.4g}); with N = {n_dom} domains,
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
    return ds, kind, dict(rp[ds]), {m: (v[0], v[2], v[3], float(seed_sd(v[1]))) for m, v in pt[ds].items()}


def export_figure3a() -> None:
    print('[3/10] Exporting Figure 3a (thermostability, mutation x seed + protein-cluster SI sensitivity)...')
    th = p05._thermo_data(B=B_FAST)
    ov_labels = p05._overlap_short_labels()
    order_map = {d: i + 1 for i, d in enumerate(th['sets'])}
    D_th = th['S'].assign(
        order=th['S']['dataset'].map(order_map),
        msr_p0_seed_mean=th['S']['dataset'].map(th['val']),
        overlap_label=[ov_labels.get((r.dataset, r.model), '') for r in th['S'].itertuples()],
    ).sort_values(['order', 'model'])

    sets = list(D_th.sort_values('order').drop_duplicates('dataset')['dataset'])
    leak = {(r.dataset, r.model): bool(r.leak_flag) for r in D_th.itertuples()}
    _F3A_FR.clear()
    cluster_stats: dict[str, dict] = {}
    pr_rmse_3a: dict[tuple[str, str], tuple[float, float]] = {}
    for ds, fr in fresh_frames(D_th[D_th['dataset'].isin(sets)]).items():
        sf = seed_frame(ds, fr, models=p05.MODEL_ORDER)[0]
        _F3A_FR[ds] = sf
        sp_u = sf.spine[sf.spine['use'].to_numpy() & np.isfinite(sf.spine['y'].to_numpy(float))]
        vc = sp_u['cluster'].astype(str).value_counts()
        cluster_stats[ds] = dict(
            n_clusters=int(len(vc)),
            n_variants=int(len(sp_u)),
            median_muts_per_cluster=float(vc.median()) if len(vc) else np.nan,
            pct_clusters_le3_muts=float(100.0 * (vc <= 3).mean()) if len(vc) else np.nan,
            pct_clusters_eq1_mut=float(100.0 * (vc == 1).mean()) if len(vc) else np.nan,
        )
        y_ds = sf.spine['y'].to_numpy(float)
        use_ds = sf.spine['use'].to_numpy(bool) & np.isfinite(y_ds)
        for m_k, p_mat in sf.preds.items():
            pm = np.atleast_2d(np.asarray(p_mat, dtype=float))
            ok_m = use_ds & np.isfinite(pm).all(axis=0)
            if ok_m.sum() >= 3:
                rs = [float(pearsonr(pm[si, ok_m], y_ds[ok_m])[0]) if np.std(pm[si, ok_m]) > 0 else np.nan for si in range(pm.shape[0])]
                rmses = [float(np.sqrt(np.mean((pm[si, ok_m] - y_ds[ok_m]) ** 2))) for si in range(pm.shape[0])]
                pr_rmse_3a[(ds, m_k)] = (float(np.nanmean(rs)), float(np.nanmean(rmses)))
            else:
                pr_rmse_3a[(ds, m_k)] = (np.nan, np.nan)

    chunk = 2500
    jobs = [
        (ds, kind, min(chunk, B_FAST - i * chunk), (31000 if kind == 'mutation' else 41000) + 50 * sets.index(ds) + i)
        for kind in ('mutation', 'protein')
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

    # Enrich source_data with seed_sd and fresh B_FAST CIs
    sd_3a = {(ds, m): pts_a[ds][m][3] for ds in sets for m in pts_a[ds]}
    ci_3a = {(ds, m): ci(reps_a[(ds, 'mutation', m)]) for ds in sets for m in pts_a[ds]}
    D_th['seed_sd'] = [sd_3a.get((r.dataset, r.model), np.nan) for r in D_th.itertuples()]
    D_th['lo'] = [float(ci_3a[(r.dataset, r.model)][0]) if (r.dataset, r.model) in ci_3a else float(r.lo) for r in D_th.itertuples()]
    D_th['hi'] = [float(ci_3a[(r.dataset, r.model)][1]) if (r.dataset, r.model) in ci_3a else float(r.hi) for r in D_th.itertuples()]
    D_th['B'] = B_FAST
    atomic_to_csv(D_th, MAIN_SRC / 'figure3_panel_a_thermostability_sourcedata.csv', index=False, float_format='%.6f')
    th_rho_csv = results_dir('thermostability', create=False) / 'thermostability_rho.csv'
    if (not MAIN_ONLY) and th_rho_csv.exists():
        df_tr = pd.read_csv(th_rho_csv)
        df_tr['seed_sd'] = [sd_3a.get((str(r.dataset), str(r.model)), np.nan) for r in df_tr.itertuples()]
        atomic_to_csv(df_tr, th_rho_csv, index=False, float_format='%.6g')

    # Emit paired cluster-vs-mutation summary source data for SI Figure _fig3a_thermostability_protein_clusters
    cl_src_rows = []
    for ds in sets:
        cs = cluster_stats[ds]
        for m in p05.MODEL_ORDER:
            if m not in pts_a[ds]:
                continue
            pt_m, n_v_m, n_cl_m, sd_m = pts_a[ds][m]
            lo_mut, hi_mut = ci(reps_a[(ds, 'mutation', m)])
            lo_cl, hi_cl = ci(reps_a[(ds, 'protein', m)])
            cl_src_rows.append(dict(
                dataset=ds, label=LABEL.get(ds, ds), order=order_map[ds], model=m,
                rho=float(pt_m), seed_sd=float(sd_m),
                lo_mut=float(lo_mut), hi_mut=float(hi_mut),
                lo_cluster=float(lo_cl), hi_cluster=float(hi_cl),
                se_mut=float(np.nanstd(reps_a[(ds, 'mutation', m)], ddof=1)),
                se_cluster=float(np.nanstd(reps_a[(ds, 'protein', m)], ddof=1)),
                n_variants=int(n_v_m), n_clusters=int(n_cl_m),
                median_muts_per_cluster=cs['median_muts_per_cluster'],
                pct_clusters_le3_muts=cs['pct_clusters_le3_muts'],
                leak_flag=bool(leak.get((ds, m), False)),
                overlap_label=ov_labels.get((ds, m), ''),
            ))
    if not MAIN_ONLY:
        atomic_to_csv(pd.DataFrame(cl_src_rows), SUPP_SRC / '_fig3a_thermostability_protein_clusters_sourcedata.csv', index=False, float_format='%.6f')

    p_rows_3a_mut = []
    p_rows_3a_cl = []
    for ds in sets:
        others = [m for m in p05.MODEL_ORDER if m != 'ESM-MSR' and m in pts_a[ds]]
        msr_pt, msr_n, msr_ng, msr_sd = pts_a[ds]['ESM-MSR']
        r_msr, rmse_msr = pr_rmse_3a.get((ds, 'ESM-MSR'), (np.nan, np.nan))
        for kind, unit_lbl, n_u_val, fam_tag, out_list in (
            ('mutation', 'mutation_x_seed', msr_n, 'mutation', p_rows_3a_mut),
            ('protein', 'cluster_x_seed', msr_ng, 'protein_cluster', p_rows_3a_cl),
        ):
            msr_rp = reps_a[(ds, kind, 'ESM-MSR')]
            comps = []
            for m in others:
                ov = leak.get((ds, m), False)
                is_int = (m == 'ESM-MSR σ=0.5')
                ov_lbl = ov_labels.get((ds, m), '')
                note_m = (
                    f'Documented training overlap ({ov_lbl}); excluded from clean Holm/Bonferroni family.' if ov
                    else ('Internal LoRA-scale variant of ESM-MSR; excluded from clean external comparator family.' if is_int else '')
                )
                comps.append(dict(
                    name=m,
                    point=pts_a[ds][m][0],
                    reps=reps_a[(ds, kind, m)],
                    seed_sd=pts_a[ds][m][3],
                    excluded_overlap=ov,
                    internal_variant=is_int,
                    notes=note_m,
                ))
            new_rows = build_comparison_rows(
                benchmark=LABEL.get(ds, ds),
                subset_or_metric='pooled_spearman_rho',
                resampling_unit=unit_lbl,
                msr_label='ESM-MSR',
                msr_point=msr_pt,
                msr_reps=msr_rp,
                msr_seed_sd=msr_sd,
                comparators=comps,
                higher_is_better=True,
                n_units=n_u_val,
                n_variants=msr_n,
                fwer_family=f'Figure3a_{LABEL.get(ds, ds)}_{fam_tag}_clean_models',
            )
            for row in new_rows:
                row['pearson_r_msr'] = r_msr
                row['rmse_msr'] = rmse_msr
                if row['test_type'] == 'pairwise':
                    rc, rmsec = pr_rmse_3a.get((ds, str(row['comparator'])), (np.nan, np.nan))
                    row['pearson_r_comparator'] = rc
                    row['rmse_comparator'] = rmsec
                else:
                    row['pearson_r_comparator'] = np.nan
                    row['rmse_comparator'] = np.nan
            out_list.extend(new_rows)

    # Apply cross-dataset Holm-Bonferroni and Bonferroni adjustment across the 8 displayed IUT rows
    for fam_tag, out_list in (('mutation', p_rows_3a_mut), ('protein_cluster', p_rows_3a_cl)):
        iut_idx = [i for i, r in enumerate(out_list) if r.get('test_type') == 'iut_beats_all_clean']
        if iut_idx:
            p1_raw = np.array([float(out_list[i]['p_one_sided_uncorrected']) for i in iut_idx], dtype=float)
            p1_h = holm(p1_raw)
            p1_b = bonferroni(p1_raw)
            m_ds = len(iut_idx)
            for pos, i in enumerate(iut_idx):
                out_list[i]['fwer_m'] = m_ds
                out_list[i]['p_one_sided_holm'] = float(p1_h[pos])
                out_list[i]['p_one_sided_bonf'] = float(p1_b[pos])
                out_list[i]['fwer_family'] = f'Figure3a_{m_ds}_datasets_IUT_{fam_tag}'

    save_table_and_annotation(
        pd.DataFrame(p_rows_3a_mut),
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
  individual mutations are resampled with replacement identically across all models, while multi-replicate models
  (3-seed transfer models, 3-iter Rosetta, 3-run ProteinMPNN) draw independent per-architecture Multinomial(n_s, 1/n_s)
  seed weights. Because curated literature thermostability sets are extremely sparse per protein (many proteins have
  only 1–3 assayed mutations), mutation-level resampling is primary here; a conservative protein-cluster resampling
  sensitivity analysis (`cluster_x_seed`) is reported alongside in `00_supplementary_figs/pvalues/figure3a_thermostability_protein_clusters_pvalues.csv`
  and Supplementary Figure `_fig3a_thermostability_protein_clusters`.

Hypotheses, Multiple-Testing Adjustment & Seed Variance:
  - pairwise: H0: rho_ESM-MSR <= rho_X vs H1 (one-sided): rho_ESM-MSR > rho_X (and two-sided !=).
    Internal LoRA-scale variant `ESM-MSR σ=0.5` is reported with `internal_control_or_variant = True` and excluded
    from clean external Holm/Bonferroni and IUT families.
  - iut_beats_all_clean: Berger (1982) Intersection-Union Test of ESM-MSR strictly beating all clean external comparators
    simultaneously within each dataset (p_IUT = max_j p_j; zero multiplicity penalty within dataset). Across the 8
    Figure 3a datasets simultaneously, `p_one_sided_holm` and `p_one_sided_bonf` report step-down Holm-Bonferroni and
    standard Bonferroni adjustments (`fwer_m = 8`, `fwer_family = Figure3a_8_datasets_IUT_mutation`) alongside per-dataset
    `p_one_sided_uncorrected`.
  - Both step-down Holm-Bonferroni (`p_*_holm`) and standard Bonferroni (`p_*_bonf`) adjusted p-values are reported
    within each dataset across the m_clean clean external comparators (m_clean = 7 on K2369, S2648, S8754, PTMUL;
    m_clean = 8 on Ssym, S461, S783, Q3421).
  - Cross-seed reproducibility SD (`seed_sd_msr`, `seed_sd_comparator`, ddof=1 across training seeds / runs) is
    reported separately from bootstrap uncertainty (`se_boot`).

Companion Point Metrics (No Additional Significance Testing):
Columns `pearson_r_msr`, `pearson_r_comparator`, `rmse_msr`, and `rmse_comparator` report the
  raw (unrecalibrated) pooled Pearson r and RMSE (kcal/mol, seed-averaged) on each benchmark set;
  `n_variants` = total variants, `n_units` = mutations (for mutation_x_seed).
""",
    )

    sparsity_lines = '\n'.join(
        f"  - {LABEL.get(ds, ds):6s}: {cluster_stats[ds]['n_clusters']:3d} protein clusters, "
        f"{cluster_stats[ds]['n_variants']:5,d} variants, median {cluster_stats[ds]['median_muts_per_cluster']:.1f} muts/cluster "
        f"({cluster_stats[ds]['pct_clusters_le3_muts']:.1f}% clusters have <= 3 muts)"
        for ds in sets
    )
    if not MAIN_ONLY:
        save_table_and_annotation(
            pd.DataFrame(p_rows_3a_cl),
            SUPP_PVAL / 'figure3a_thermostability_protein_clusters_pvalues.csv',
            f"""Statistical Annotation: figure3a_thermostability_protein_clusters_pvalues.csv
=============================================================================
Figure / Panel: Supplementary Figure `_fig3a_thermostability_protein_clusters` (Protein-cluster resampling sensitivity check for Main-Text Figure 3a across all 8 external thermostability benchmarks).

Metric & Resampling Unit:
  Identical pooled Spearman's rank correlation (rho) and model roster as Main-Text Figure 3a, but resampling whole
  protein homology clusters (`cluster_x_seed`, B = {B_FAST:,}) identically across all models, jointly with independent
  per-architecture Multinomial(n_s, 1/n_s) seed weights for multi-replicate models.

Dataset Cluster Sparsity (Motivation for Mutation-Level Primary + Cluster-Level Sensitivity):
{sparsity_lines}

Interpretation:
  Protein-cluster resampling eliminates all within-protein correlation among mutations and is substantially more
  conservative on small-cluster sets (especially Ssym with only 15 clusters, S461 with 48, S783 with 55).
  Both step-down Holm-Bonferroni (`p_*_holm`) and standard Bonferroni (`p_*_bonf`) adjusted p-values, as well as
  separate cross-seed SD (`seed_sd_msr`, `seed_sd_comparator`), are reported for every comparison. Across the 8
  Figure 3a datasets simultaneously, `iut_beats_all_clean` rows report 8-dataset Holm-Bonferroni and Bonferroni
  adjustments (`fwer_m = 8`, `fwer_family = Figure3a_8_datasets_IUT_protein_cluster`) alongside per-dataset
  `p_one_sided_uncorrected`.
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
    b_src_df = pd.DataFrame(b_src_rows)
    atomic_to_csv(b_src_df, MAIN_SRC / 'figure3_panel_b_heldout_benchmarks_sourcedata.csv', index=False, float_format='%.6f')
    # Also emit panel-aligned Nature Source Data splits matching Figure 3's 5-panel layout (3b = MGnify/Rocklin, 3e = ProteinGym/Domainome)
    atomic_to_csv(b_src_df[b_src_df['benchmark_key'].isin(['x0', 'x1'])], MAIN_SRC / 'figure3_panel_b_mgnify_rocklin_sourcedata.csv', index=False, float_format='%.6f')
    atomic_to_csv(b_src_df[b_src_df['benchmark_key'].isin(['PG avg', 'Domainome'])], MAIN_SRC / 'figure3_panel_e_proteingym_domainome_sourcedata.csv', index=False, float_format='%.6f')

    p_rows_3b = []

    def _emit_3b_block(
        *,
        benchmark: str,
        subset_or_metric: str,
        resampling_unit: str,
        pt_map: dict[str, float],
        rep_map: dict[str, np.ndarray],
        sd_map: dict[str, float],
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
                name=m, point=pt_map[m], reps=rep_map[m], seed_sd=sd_map.get(m, np.nan),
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
            msr_seed_sd=sd_map.get('ESM-MSR', np.nan),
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
                    name=m, point=pt_map[m], reps=rep_map[m], seed_sd=sd_map.get(m, np.nan),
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
                msr_seed_sd=sd_map.get('ESM-MSR σ=0.5', np.nan),
                comparators=comps_05,
                higher_is_better=True,
                n_units=n_units,
                n_variants=n_variants,
                fwer_family=f'{family_prefix}_sigma05_clean_models',
                test_type_pairwise='pairwise_sigma05',
                iut_test_type='iut_sigma05_beats_all_clean',
            ))

    # (0) Homology-Restricted MegaScale test (33 held-out domains; 48,740 variants) — includes ESM3ΔG (H 41% overlap)
    import pickle as _pkl
    from msr_analysis.paths import CACHE as _CACHE
    from pipelines._tsu_common import load_tsu_test_frame as _load_tsu_test_frame, per_library as _per_library, rho_fn as _rho_fn

    fr_ms_clean, _ = _load_tsu_test_frame(split='capped')
    with open(_CACHE / 'frame_tsuboyama_capped_test.pkl', 'rb') as _f:
        fr_ms_raw = _pkl.load(_f)
    use_ms = fr_ms_clean.spine['use'].to_numpy()
    is_dbl_ms = fr_ms_clean.spine['n_mut'].to_numpy() >= 2

    def _ms_comp(fr_src, k_s: str, k_d: str) -> np.ndarray:
        out = fr_src.preds[k_s].copy()
        out[:, is_dbl_ms] = fr_src.preds[k_d][:, is_dbl_ms]
        return out

    ms_preds_3b = {
        'ProSST': fr_ms_clean.preds['prosst'],
        'ProteinMPNN': fr_ms_clean.preds['pmpnn'],
        'ESM3-small-open': _ms_comp(fr_ms_clean, 'msrrel@0:wt', 'msrrel@0:comb'),
        'ESM-MSR σ=0.5': _ms_comp(fr_ms_raw, 'msrp0@0.5:wt', 'msrp0@0.5:comb'),
        'ESM-MSR': _ms_comp(fr_ms_clean, 'msrp0:wt', 'msrp0:comb'),
        'MutateEverything': _ms_comp(fr_ms_clean, 'me1', 'me2'),
        'ThermoMPNN': _ms_comp(fr_ms_clean, 'tmpnn', 'tmpnnd'),
        'SPURS': _ms_comp(fr_ms_clean, 'spurs', 'spursm'),
        'GeoDDG-3D': fr_ms_clean.preds['geoddg'],
        'Rosetta': fr_ms_clean.preds['rosetta'],
        'ESM3ΔG': fr_ms_raw.preds['esm3dg'],
    }
    fr_ms_3b = Frame('tsu_capped_test', fr_ms_clean.spine, ms_preds_3b)
    vmap_ms = {m: _per_library(fr_ms_3b, m, use_ms, _rho_fn, 3) for m in ms_preds_3b}
    common_ms_d = sorted(set.intersection(*(set(v.index) for v in vmap_ms.values())))
    d_cnt_ms, _ = make_domain_seed_draws(len(common_ms_d), B=B_FAST, seed=101, seed_counts=(3,))
    pt_ms_map, rep_ms_map, sd_ms_map = {}, {}, {}
    for m, df_v in vmap_ms.items():
        arr_ms = df_v.reindex(common_ms_d).to_numpy(float)
        pt_v, rep_v = boot_domain_seeds(arr_ms, B=B_FAST, seed=101, counts=d_cnt_ms, family=m)
        pt_ms_map[m] = float(pt_v)
        rep_ms_map[m] = rep_v
        sd_ms_map[m] = _seed_sd_from_matrix(arr_ms)
    _emit_3b_block(
        benchmark='MegaScale_capped_test',
        subset_or_metric='per_domain_mean_spearman_rho',
        resampling_unit='domain_cluster_x_seed',
        pt_map=pt_ms_map,
        rep_map=rep_ms_map,
        sd_map=sd_ms_map,
        n_units=len(common_ms_d),
        n_variants=int(use_ms.sum()),
        family_prefix='Figure3b_MegaScale',
        overlap_models={'ESM3ΔG'},
        overlap_note_map={'ESM3ΔG': 'Documented training overlap (H 41% strong homologs in MGnify training set); excluded from clean family.'},
    )

    # (i) ProteinGym avg (176 held-out assays; official ProteinGym (UniProt_ID, category) -> category macro-average)
    mean_pg, seeds_pg = load_all_models_pgym(heldout=True)
    sum_pg, reps_pg = boot_pgym_categories(
        seeds_pg, mean_pg['category'], B=B_FAST, seed=41, uniprots=mean_pg['uniprot']
    )
    pg_sub_df = sum_pg[sum_pg['column'] == 'PG avg']
    pt_pg_map = {r.model: float(r.value) for r in pg_sub_df.itertuples()}
    sd_pg_map = {r.model: float(getattr(r, 'seed_sd', np.nan)) for r in pg_sub_df.itertuples()}
    rep_pg_map = {m: reps_pg[m]['PG avg'] for m in reps_pg if 'PG avg' in reps_pg[m]}
    n_dms_pg = {r.model: int(r.n_dms) for r in pg_sub_df.itertuples()}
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
        sd_map=sd_pg_map,
        n_units=n_pg_units,
        n_variants=None,
        family_prefix='Figure3b_ProteinGym',
        overlap_models={'ESM3ΔG', 'GeoDDG-3D'},
        overlap_note_map={
            'ESM3ΔG': 'Documented training overlap (H 2% overall; P 0.3%, H 0.8% on 176 held-out; SI Table S5); excluded from clean family.',
            'GeoDDG-3D': 'Documented training overlap (P via GeoFitness encoder pretrained on 74 DMS assays overlapping ProteinGym; SI Table S5); excluded from clean family.',
        },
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
        sd_map={m: float(seed_sd(v[1])) for m, v in pt_d['domainome'].items()},
        n_units=n_dom_units,
        n_variants=n_dom_vars,
        family_prefix='Figure3b_Domainome',
        overlap_models={'ESM3ΔG', 'GeoDDG-3D'},
        overlap_note_map={
            'ESM3ΔG': 'Documented training overlap (P 0.6%, H 14% on 436 held-out Domainome domains; SI Table S5); excluded from clean family.',
            'GeoDDG-3D': 'Documented training overlap (P 6%, H 31% on 436 held-out Domainome domains; SI Table S5); excluded from clean family.',
        },
    )

    # (iii) MGnify & Rocklin Designs: per-WT mean Spearman's rho paired scaffold x seed bootstrap (matching Figure 3b directly)
    for ds_name, cfg in (('MGnify', dict(run='all', src='mgnify')), ('Rocklin designs', dict(run='rdenovo', src='rocklin_denovo'))):
        d_df, preds_mg = p04._prepare_heldout_models(cfg)
        code, uniq = pd.factorize(d_df['code_wt'])
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        y_mg = d_df['y'].to_numpy(float)
        ds_slug = ds_name.replace(' ', '_')
        ov_note_mg = (
            {
                'ESM3ΔG': 'ESM3ΔG fine-tuned on MGnify stability data (M 3%, P 100% on 5,505 >=10-variant WTs; M 54%, P 46% across all 140,694 held-out WTs; SI Table S5); excluded from clean family.',
                'GeoDDG-3D': 'Documented training overlap (H 25% strong homologs on 5,505 >=10-variant WTs; H 14% across all 140,694 held-out WTs; SI Table S5); excluded from clean family.',
            }
            if ds_name == 'MGnify' else
            {
                'ESM3ΔG': 'ESM3ΔG fine-tuned on MGnify stability data (H 1% strong homologs, co-assayed batch; SI Table S5); excluded from clean family.',
                'GeoDDG-3D': 'Documented training overlap (H 6% strong homologs on held-out Rocklin Designs; SI Table S5); excluded from clean family.',
            }
        )

        cnt = np.bincount(code, minlength=n_uniq)
        big = cnt >= p04.MIN_VARIANTS
        n_big = int(big.sum())
        scaf_counts_big = np.random.default_rng(3).multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B_FAST).astype(float)
        pt_wt, rep_wt, sd_wt, note_wt = {}, {}, {}, {}
        for mn, (ro_mg, P_raw, _) in preds_mg.items():
            if mn not in p05.INFERRED_MODEL:
                continue
            V = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, p, y_mg)[big] for p in P_raw])
            ok = np.isfinite(V).all(axis=1)
            if not ok.any():
                continue
            V_use = np.where(ok[:, None], V, np.nan)
            m_key = p05.INFERRED_MODEL[mn]
            _, reps_s = boot_domain_seeds(V_use, B=B_FAST, seed=17, counts=scaf_counts_big, family=m_key)
            pt_wt[m_key] = float(np.nanmean(np.nanmean(V_use, axis=0)))
            rep_wt[m_key] = reps_s
            sd_wt[m_key] = _seed_sd_from_matrix(V_use)
            if ok.mean() < 0.999 or 'partial' in str(ro_mg).lower():
                note_wt[m_key] = f'Partial coverage ({int(ok.sum()):,}/{n_big:,} WTs, {ok.mean()*100:.1f}%; {ro_mg}).'
        if 'ESM-MSR' in pt_wt:
            _emit_3b_block(
                benchmark=f'{ds_slug}_heldout_per_wt',
                subset_or_metric='per_wt_mean_spearman_rho',
                resampling_unit='scaffold_x_seed',
                pt_map=pt_wt,
                rep_map=rep_wt,
                sd_map=sd_wt,
                n_units=n_big,
                n_variants=int(np.isin(code, np.flatnonzero(big)).sum()),
                family_prefix=f'Figure3b_{ds_slug}_per_wt',
                overlap_models={'ESM3ΔG', 'GeoDDG-3D'},
                overlap_note_map=ov_note_mg,
                extra_note_map=note_wt,
            )

    save_table_and_annotation(
        pd.DataFrame(p_rows_3b),
        MAIN_PVAL / 'figure3b_heldout_benchmarks_pvalues.csv',
        f"""Statistical Annotation: figure3b_heldout_benchmarks_pvalues.csv
=================================================================
Figure / Panel: Main-Text Figure 3, Panel b (MegaScale test and held-out external benchmarks: Homology-Restricted MegaScale test, MGnify per-WT avg., Rocklin Designs per-WT avg., ProteinGym avg., Domainome avg.).

Metrics & Resampling Units (per-domain / per-WT averages and paired per-domain/per-WT bootstrap across all 5 benchmarks, matching Figure 3b exactly):
  0. Homology-Restricted MegaScale test (33 held-out domains; 48,740 variants: 35,421 singles + 13,319 doubles):
     Mean per-domain Spearman's rho using deployed single/double readouts (ProSST canonical WT-view additive).
     Resampling unit: paired domain-cluster x replicate bootstrap (B = {B_FAST:,}).
     ESM3ΔG is shown here (omitted from Figure 1) and excluded from the clean family due to 41% strong-homolog
     overlap (H 41%) between MegaScale test domains and its MGnify Stability training set.
  1. ProteinGym avg. (176 held-out assays across {n_pg_units} unique (UniProt_ID, Selection Type) units):
     Official ProteinGym 3-level hierarchy (performance_DMS_benchmarks.py): per-assay Spearman's rho is first
     averaged across assays sharing (UniProt_ID, Selection Type), then averaged across unique units within each
     of the 5 functional categories (Stability: 37, Expression: 18, Activity: 36, Binding: 12, Org. fitness: 59),
     and then equally averaged across the 5 categories.
     Resampling unit: paired category-stratified (UniProt_ID, category) x training-seed bootstrap (B = {B_FAST:,}).
     Zero length-based exclusions; every compared model has full 176/176 held-out ProteinGym coverage.
     ESM3ΔG (H 2% overall; P 0.3%, H 0.8% on 176 held-out) and GeoDDG-3D (GeoFitness encoder pretrained on 74 DMS assays overlapping ProteinGym; SI Table S5) are excluded from the clean family.
  2. Domainome avg. (436 held-out domains): Mean per-domain Spearman's rho.
     Resampling unit: paired domain-cluster x replicate bootstrap (B = {B_FAST:,}).
     GeoDDG-3D (P 6%, H 31%) and ESM3ΔG (P 0.6%, H 14%) are excluded from the clean family (SI Table S5).
  3. MGnify per-WT avg. (5,505 held-out WTs with >= 10 variants) and Rocklin Designs per-WT avg.
     (618 held-out WTs with >= 10 variants): Mean per-WT Spearman's rho using deployed single/multi-mutant readouts
     (ESM-MSR WT-view on singles + Dual-view on multi-mutants at σ=0.5 and σ=1.0; SPURS single on singles + SPURS-multi
     on multi-mutants; ThermoMPNN on singles + ThermoMPNN-D on multi-mutants; Mutate Everything Stage 1 on singles
     + Stage 2 on multi-mutants; ProSST canonical WT-view additive; matching MegaScale test and SI Tables S5a3-S5a5).
     Invariant to monotonic observation links (no Tobit link required).
     Resampling unit: paired scaffold x replicate bootstrap (`scaffold_x_seed`, B = {B_FAST:,}).
     ESM3ΔG (MGnify M 3%, P 100% on >=10 WTs [M 54%, P 46% all held-out]; Rocklin H 1%) and GeoDDG-3D
     (MGnify H 25% on >=10 WTs [H 14% all held-out]; Rocklin H 6%) are excluded from the clean family (SI Table S5).

Test Types & Hypotheses:
  - pairwise / pairwise_sigma05: Individual paired tests of ESM-MSR (σ=1.0) and ESM-MSR (σ=0.5) against every
    external comparator (and against each other as internal variants), reporting both one-sided and two-sided
    uncorrected p-values and auxiliary step-down Holm-Bonferroni p-values across clean external comparators.
  - iut_beats_all_clean / iut_sigma05_beats_all_clean: Berger (1982) Intersection-Union Test of beating all clean
    external comparators simultaneously (p_IUT = max_j p_j_one_sided_uncorrected; zero multiplicity penalty).
""",
    )

    # --- Figure 3c: ProteinGym delta-rho vs canonical independent-masked ESM3-small-open across 5 functional categories ---
    print('[5/10] Exporting Figure 3c (ProteinGym LoRA scale sigma sweep vs independent-masked ESM3-small-open)...')
    t_all, _ = load_sigma_pgym(heldout=False, drop_large=False, include_fallback_small=True)
    t_held, per_seed_held = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)
    atomic_to_csv(t_all.reset_index(), MAIN_SRC / 'figure3_panel_c_proteingym_sigma_sourcedata.csv', index=False, float_format='%.6f')

    pos_sigmas = [s for s in SIGMAS if s > 0.0]
    p_rows_3c: list[dict] = []
    vs_base_by_sig: dict[float, list[int]] = {s: [] for s in pos_sigmas}
    s10_vs_s05_indices: list[int] = []
    cat_rp_store: dict[float, list[np.ndarray]] = {s: [] for s in SIGMAS}
    cat_pt_store: dict[float, list[float]] = {s: [] for s in SIGMAS}
    cat_seed_store: dict[float, list[np.ndarray]] = {s: [] for s in SIGMAS}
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

        seed_3c = 330 + PG_CATEGORIES.index(cat)
        d_cnt, _ = make_domain_seed_draws(n_u, B=B_FAST, seed=seed_3c, seed_counts=(3,))
        arr_by_sig: dict[float, np.ndarray] = {}
        pt_by_sig: dict[float, float] = {}
        rp_by_sig: dict[float, np.ndarray] = {}
        sd_by_sig: dict[float, float] = {}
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
            fam_sg = 'ESM-MSR' if sg > 0.0 else 'ESM3-small-open'
            pt_s, rp_s = boot_domain_seeds(u_arr, B=B_FAST, seed=seed_3c, counts=d_cnt, family=fam_sg)
            pt_by_sig[sg], rp_by_sig[sg], sd_by_sig[sg] = pt_s, rp_s, _seed_sd_from_matrix(u_arr)
            cat_pt_store[sg].append(pt_s)
            cat_rp_store[sg].append(rp_s)
            with np.errstate(invalid='ignore'):
                cat_seed_store[sg].append(np.nanmean(u_arr, axis=0))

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
                pt_hi, rp_hi, sd_hi = pt_by_sig[sig_hi], rp_by_sig[sig_hi], sd_by_sig[sig_hi]
                pt_lo, rp_lo, sd_lo = pt_by_sig[sig_lo], rp_by_sig[sig_lo], sd_by_sig[sig_lo]
            else:
                a_hi_m = np.where(shared_u[:, None], a_hi, np.nan)
                a_lo_m = np.where(shared_u[:, None], a_lo, np.nan)
                pt_hi, rp_hi = boot_domain_seeds(a_hi_m, B=B_FAST, seed=seed_3c, counts=d_cnt, family='ESM-MSR' if sig_hi > 0 else 'ESM3-small-open')
                pt_lo, rp_lo = boot_domain_seeds(a_lo_m, B=B_FAST, seed=seed_3c, counts=d_cnt, family='ESM-MSR' if sig_lo > 0 else 'ESM3-small-open')
                sd_hi, sd_lo = _seed_sd_from_matrix(a_hi_m), _seed_sd_from_matrix(a_lo_m)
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
                seed_sd_msr=float(sd_hi) if np.isfinite(sd_hi) else np.nan,
                seed_sd_comparator=float(sd_lo) if np.isfinite(sd_lo) else np.nan,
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
                p_one_sided_bonf=np.nan,
                p_two_sided_bonf=np.nan,
                fwer_family='',
                notes=(
                    f'Held-out assays only ({n_a_sc}/{len(sub_h)} assays across {n_u_shared}/{n_u} UniProts; 41 homologous assays excluded){cov_s}. '
                    f'Baseline is independent-masked ESM3-small-open (per_res_plddt=1.0, calibration disabled). '
                    f'Wilcoxon two-sided p={p_wilc:.4g}.'
                ),
            ))

        def _sig_lbl(s_val: float) -> str:
            return f'ESM-MSR (σ={s_val:.1f})' if s_val in (0.5, 1.0) else f'ESM-MSR (σ={s_val:g})'

        for sg in pos_sigmas:
            _append_3c_row(sg, 0.0, _sig_lbl(sg), 'ESM3-small-open', vs_base_by_sig[sg])
        if 1.0 in SIGMAS and 0.5 in SIGMAS:
            _append_3c_row(1.0, 0.5, 'ESM-MSR (σ=1.0)', 'ESM-MSR (σ=0.5)', s10_vs_s05_indices)

    for sg in pos_sigmas:
        if vs_base_by_sig[sg]:
            sg_tag = f'{sg:.1f}' if sg in (0.5, 1.0) else f'{sg:g}'
            apply_holm_to_rows(
                p_rows_3c,
                family_name=f'Figure3c_{len(vs_base_by_sig[sg])}_categories_sigma{sg_tag}_vs_ESM3_small_open',
                indices=vs_base_by_sig[sg],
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
    macro_sd = {sg: (float(seed_sd(np.mean(np.vstack(cat_seed_store[sg]), axis=0))) if len(cat_seed_store[sg][0]) > 1 else np.nan) for sg in SIGMAS}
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
            seed_sd_msr=macro_sd[sig_hi],
            seed_sd_comparator=macro_sd[sig_lo],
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
            p_one_sided_bonf=p_one,
            p_two_sided_bonf=p_two,
            fwer_family='Figure3c_macro_average_single_hypothesis',
            notes='Equal 5-category macro average across all 176 held-out ProteinGym assays (162 unique (UniProt_ID, category) units) vs independent-masked ESM3-small-open.',
        ))

    save_table_and_annotation(
        pd.DataFrame(p_rows_3c),
        MAIN_PVAL / 'figure3c_proteingym_sigma_pvalues.csv',
        f"""Statistical Annotation: figure3c_proteingym_sigma_pvalues.csv
===============================================================
Figure / Panel: Main-Text Figure 3, Panel c (Per-category ProteinGym delta-rho vs canonical independent-masked ESM3-small-open for ESM-MSR sigma in {tuple(pos_sigmas)}).

Metric Tested:
  Official ProteinGym UniProt-grouped paired gain Delta_rho = rho(ESM-MSR, sigma) - rho(ESM3-small-open)
  across held-out ProteinGym assays within each of the 5 functional categories (assays sharing (UniProt_ID, category)
  are averaged first: Stability 37/37, Expression 18/18, Activity 36/38, Binding 12/13, Organismal fitness 59/70
  UniProt units/assays), plus sigma = 1.0 vs sigma = 0.5 within each category and the 5-category Macro average.
  Baseline is canonical independent-masked zero-shot ESM3-small-open (per_res_plddt = 1.0, calibration disabled),
  consistent with Figures 1–4.

Statistical Test & Resampling Procedure:
  Paired nonparametric (UniProt_ID, category) x training-seed bootstrap (B = {B_FAST:,}) within each functional category.
  Unique (UniProt_ID, category) units are resampled with replacement identically across sigma values, jointly
  with Multinomial(3, 1/3) seed weights for ESM-MSR seeds 1–3.

Hypotheses & P-Value Formulas:
  - PRIMARY (matching Figure 3c x-axis ticks): Two-sided step-down Holm-Bonferroni adjusted bootstrap test of
    H0: E[Delta_rho] = 0 vs H1: E[Delta_rho] != 0 (`p_two_sided_holm`), adjusted across the m = 5 functional
    categories per fixed sigma value vs ESM3-small-open (and across the m = 5 categories for sigma=1.0 vs sigma=0.5),
    since stability transfer can either improve biophysical assays or trade off against functional assays.
  - Uncorrected two-sided (`p_two_sided_uncorrected`), directional one-sided (`p_one_sided_uncorrected`,
    `p_one_sided_holm`, H1: Delta_rho > 0), Bonferroni-adjusted (`p_two_sided_bonf`, `p_one_sided_bonf`),
    and paired Wilcoxon signed-rank two-sided p (in `notes`) are also reported.

Key Assumptions & Limitations:
  - Held-out (UniProt_ID, Selection Type) units within a functional category are treated as independent experimental units.
  - The 41 ProteinGym assays homologous to MegaScale train are excluded from all statistics (matching Figure 3c).
""",
    )


def export_legacy_pgym_pareto() -> None:
    """Export paired bootstrap & Pareto-dominance tests for Supplementary ProteinGym 105-model Biophysical vs Functional Pareto."""
    print('[5c/10] Exporting Supplementary ProteinGym 105-model Biophysical vs Functional Pareto p-values...')
    from studies.pgym_pareto import run as pareto_run
    pareto_dir = results_dir('99_misc/pgym_pareto', create=False)
    for src_fn, dst_fn in (
        ('pgym_176_all105_summary.csv', '_pgym_pareto_biophys_vs_func_all105_sourcedata.csv'),
        ('pgym_176_esm3_catalog_pareto.csv', '_pgym_pareto_esm3_catalog_sourcedata.csv'),
        ('pgym_176_bootstrap_cis.csv', '_pgym_pareto_bootstrap_cis_sourcedata.csv'),
    ):
        if (pareto_dir / src_fn).exists():
            _copy_as_sourcedata(pareto_dir / src_fn, SUPP_SRC / dst_fn)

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
            resolve_family_dir(MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt', 'FINAL_p0') / 's1',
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
    for c_i, c_nm in enumerate(cat_order):
        idx_c = np.flatnonzero((cats == c_nm).to_numpy())
        up_c = ups.to_numpy()[idx_c]
        uniq_u = sorted(set(up_c))
        groups_u = [idx_c[up_c == u] for u in uniq_u]
        cat_units[c_nm] = groups_u
        n_u = len(uniq_u)
        n_units_total += n_u
        cat_counts[c_nm] = np.random.default_rng(340 + c_i).multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B_FAST).astype(float)

    def _boot_axes_for_model(df_m: pd.DataFrame, model_name: str, assay_mask: np.ndarray | None = None) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, float], int]:
        arr_raw = df_m.to_numpy(float)  # (176, ns)
        ns_m = arr_raw.shape[1]
        sw_m = seed_weights_for_family(model_name, ns_m, B_FAST, base_seed=304) if ns_m > 1 else None
        n_scored = int(np.isfinite(arr_raw).all(axis=1).sum())
        c_pts, c_rps, c_per_seed = {}, {}, {}
        for c_nm in cat_order:
            groups_u = cat_units[c_nm]
            u_rows = []
            valid_u_mask = []
            for g_idx in groups_u:
                if assay_mask is not None:
                    g_idx = g_idx[assay_mask[g_idx]]
                if len(g_idx) == 0:
                    u_rows.append(np.full(ns_m, np.nan))
                    valid_u_mask.append(False)
                else:
                    vals_u = np.nanmean(arr_raw[g_idx], axis=0)
                    u_rows.append(vals_u)
                    valid_u_mask.append(bool(np.isfinite(vals_u).all()))
            U = np.vstack(u_rows)  # (n_u, ns)
            vmask = np.asarray(valid_u_mask, dtype=bool)
            per_seed_c = np.nanmean(U[vmask], axis=0) if vmask.any() else np.full(ns_m, np.nan)
            pt_c = float(np.nanmean(per_seed_c)) if vmask.any() else np.nan
            w_mat = cat_counts[c_nm] * vmask[None, :]
            denom = np.maximum(w_mat.sum(axis=1), 1e-12)
            U_clean = np.where(vmask[:, None], U, 0.0)
            per_seed_b = (w_mat @ U_clean) / denom[:, None]  # (B, ns)
            rp_c = np.sum(per_seed_b * sw_m, axis=1) if sw_m is not None else per_seed_b.mean(axis=1)
            c_pts[c_nm] = pt_c
            c_rps[c_nm] = rp_c
            c_per_seed[c_nm] = per_seed_c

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
        sds = dict(
            Biophys2_macro=float(seed_sd(0.5 * (c_per_seed['Stability'] + c_per_seed['Expression']))) if ns_m > 1 else np.nan,
            Func3_macro=float(seed_sd((c_per_seed['Activity'] + c_per_seed['Binding'] + c_per_seed['OrganismalFitness']) / 3.0)) if ns_m > 1 else np.nan,
            PG_avg=float(seed_sd(sum(c_per_seed[c] for c in cat_order) / 5.0)) if ns_m > 1 else np.nan,
        )
        return pts, rps, sds, n_scored

    full_pts: dict[str, dict[str, float]] = {}
    full_rps: dict[str, dict[str, np.ndarray]] = {}
    full_sds: dict[str, dict[str, float]] = {}
    n_scored_map: dict[str, int] = {}
    for m_nm, df_m in model_dfs.items():
        pts, rps, sds, n_sc = _boot_axes_for_model(df_m, m_nm)
        full_pts[m_nm], full_rps[m_nm], full_sds[m_nm], n_scored_map[m_nm] = pts, rps, sds, n_sc

    # Helper for exact paired comparison (restricting to shared assays if comparator has <176 assays, e.g. ESM3-medium/large)
    def _paired_pts_rps(msr_k: str, comp_k: str) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, float], dict[str, float], dict[str, np.ndarray], dict[str, float], int]:
        if n_scored_map[comp_k] == n_assays:
            return full_pts[msr_k], full_rps[msr_k], full_sds[msr_k], full_pts[comp_k], full_rps[comp_k], full_sds[comp_k], n_assays
        mask = np.isfinite(model_dfs[msr_k].to_numpy(float)).all(axis=1) & np.isfinite(model_dfs[comp_k].to_numpy(float)).all(axis=1)
        p_m, r_m, s_m, _ = _boot_axes_for_model(model_dfs[msr_k], msr_k, assay_mask=mask)
        p_c, r_c, s_c, _ = _boot_axes_for_model(model_dfs[comp_k], comp_k, assay_mask=mask)
        return p_m, r_m, s_m, p_c, r_c, s_c, int(mask.sum())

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
                p_m, r_m, s_m, p_c, r_c, s_c, n_shared = _paired_pts_rps(msr_k, comp_k)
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
                    extra_notes.append('Documented training overlap; excluded from clean Holm/Bonferroni family.')
                elif comp_k == 'GeoDDG-3D':
                    extra_notes.append('GeoFitness encoder pretrained on 74 DMS assays.')
                elif is_int:
                    extra_notes.append('Internal ESM-MSR LoRA-scale trajectory point; excluded from clean external comparator family.')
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
                    seed_sd_msr=float(s_m[axis_k]) if np.isfinite(s_m[axis_k]) else np.nan,
                    seed_sd_comparator=float(s_c[axis_k]) if np.isfinite(s_c[axis_k]) else np.nan,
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
                    p_one_sided_bonf=np.nan,
                    p_two_sided_bonf=np.nan,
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
            p_m, r_m, s_m, p_c, r_c, s_c, n_sh = _paired_pts_rps(msr_k, ck)
            for ax_k in axes_to_check:
                d = r_m[ax_k] - r_c[ax_k]
                p1, nf, Be = one_sided_boot_p(d)
                p2 = two_sided_boot_p(d)
                delta_pt = float(p_m[ax_k] - p_c[ax_k])
                if (p1 > worst_p1) or (p1 == worst_p1 and worst_tuple is not None and delta_pt < worst_tuple['delta']):
                    worst_p1 = p1
                    worst_p2 = p2
                    worst_tuple = dict(
                        ck=ck, ax=ax_k, vm=float(p_m[ax_k]), vc=float(p_c[ax_k]),
                        sdm=float(s_m[ax_k]) if np.isfinite(s_m[ax_k]) else np.nan,
                        sdc=float(s_c[ax_k]) if np.isfinite(s_c[ax_k]) else np.nan,
                        delta=delta_pt,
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
            seed_sd_msr=worst_tuple['sdm'],
            seed_sd_comparator=worst_tuple['sdc'],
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
            p_one_sided_bonf=float(worst_p1),
            p_two_sided_bonf=float(worst_p2),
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
            seed_sd_msr=np.nan,
            seed_sd_comparator=np.nan,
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
            p_one_sided_bonf=p_dom_fail,
            p_two_sided_bonf=float(min(1.0, 2.0 * p_dom_fail)),
            fwer_family='pareto_frontier_bootstrap_prob',
            notes=(
                f'value_msr = P(Pareto non-dominated) = {p_nd:.4f}; value_comparator = P(on upper convex hull) = {p_hull:.4f}; '
                f'ci95_lo/hi store point (Biophys2_macro, Func3_macro) = ({full_pts[m_chk]["Biophys2_macro"]:.4f}, {full_pts[m_chk]["Func3_macro"]:.4f}); '
                f'p_one_sided_uncorrected = (1 + #dominated draws)/(B+1) = {p_dom_fail:.4g}.'
            ),
        ))

    save_table_and_annotation(
        pd.DataFrame(p_rows_3d),
        SUPP_PVAL / '_pgym_pareto_biophys_vs_func_pvalues.csv',
        f"""Statistical Annotation: _pgym_pareto_biophys_vs_func_pvalues.csv
===================================================================
Figure / Panel: Supplementary ProteinGym 105-model Biophysical vs Functional 2D Pareto frontier across 176 unseen assays
(archived from legacy Figure 3d; Main-Text Figure 3d now plots External Thermostability EXT12_DDG vs Non-Stability ProteinGym
in `00_main_text_figs/pvalues/figure3d_pareto_pvalues.csv`).

Axes & Metrics Tested:
  - Biophys2_macro: equal macro-average of Stability (37 units/37 assays) and Expression (18 units/18 assays).
  - Func3_macro: equal macro-average of Activity (36 units/38 assays), Binding (12 units/13 assays), and
    Organismal fitness (59 units/70 assays).
  - PG_avg: official equal 5-category macro average across all 176 unseen assays (162 unique (UniProt_ID, category) units).

Statistical Test & Resampling Procedure:
  Shared category-stratified paired (UniProt_ID, category) x independent-architecture training-seed bootstrap
  (B = {B_FAST:,}) across all models simultaneously. Both Holm-Bonferroni (`p_*_holm`) and standard Bonferroni
  (`p_*_bonf`) adjusted p-values plus separate cross-seed SD (`seed_sd_msr`, `seed_sd_comparator`) are reported.
""",
    )


def _fig3d_seed_family(model_name: str) -> str:
    """Map Fig 3d model names to shared training-seed families (ESMC-600M/6B-MSR paired across sigma)."""
    if model_name.startswith('ESMC-600M-MSR'):
        return 'ESMC-600M-MSR'
    if model_name.startswith('ESMC-6B-MSR'):
        return 'ESMC-6B-MSR'
    if model_name.startswith('ESM-MSR'):
        return 'ESM-MSR'
    return model_family_for_seed_pairing(model_name)


def _fig3d_seed_weights(model_name: str, ns: int, B: int, base_seed: int) -> np.ndarray:
    """Return deterministic ``(B, ns)`` Multinomial(ns, 1/ns) / ns weights unique to Fig 3d seed family."""
    import hashlib
    if ns <= 1:
        return np.ones((B, 1), dtype=np.float64)
    fam = _fig3d_seed_family(model_name)
    digest = hashlib.blake2b(f'{base_seed}|{fam}|{ns}'.encode('utf-8'), digest_size=8).digest()
    fam_seed = int.from_bytes(digest, 'little') & 0x7FFFFFFF
    rng_f = np.random.default_rng(fam_seed)
    return rng_f.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64) / float(ns)


def _pooled_spearman_batch(
    x: np.ndarray,
    y: np.ndarray,
    cl_inv: np.ndarray,
    cw_mat: np.ndarray,
    chunk: int = 256,
) -> np.ndarray:
    """Exact O(n) vectorized count-weighted pooled Spearman's rho for all B cluster-weight rows ``cw_mat``."""
    B = cw_mat.shape[0]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return np.full(B, np.nan, dtype=np.float64)
    xv = x[ok]
    yv = y[ok]
    cv = cl_inv[ok]
    pr_x = PooledRanks(xv, need_inv=False)
    pr_y = PooledRanks(yv, need_inv=True)
    cv_x = cv[pr_x.order]
    cv_y = cv[pr_y.order]
    y_inv_at_x = pr_y.inv[pr_x.order]

    out = np.empty(B, dtype=np.float64)
    for s0 in range(0, B, chunk):
        s1 = min(B, s0 + chunk)
        C = cw_mat[s0:s1]  # (c, n_cl)
        Wy = C[:, cv_y].T.astype(np.float64, copy=False)  # (n_ok, c)
        ry_s = pr_y.ranks_sorted_2d(Wy)
        wry_orig = (Wy * ry_s)[y_inv_at_x, :]
        sw = Wy.sum(axis=0)
        my = (Wy * ry_s).sum(axis=0) / np.maximum(sw, 1e-12)
        vy = (Wy * ry_s * ry_s).sum(axis=0) / np.maximum(sw, 1e-12) - my * my

        Wx = C[:, cv_x].T.astype(np.float64, copy=False)
        rx_s = pr_x.ranks_sorted_2d(Wx)
        wrx = Wx * rx_s
        mx = wrx.sum(axis=0) / np.maximum(sw, 1e-12)
        vx = (wrx * rx_s).sum(axis=0) / np.maximum(sw, 1e-12) - mx * mx
        cxy = (rx_s * wry_orig).sum(axis=0) / np.maximum(sw, 1e-12) - mx * my
        denom = np.sqrt(np.maximum(vx * vy, 0.0))
        valid = (sw >= 5.0) & (vx > 1e-12) & (vy > 1e-12) & np.isfinite(denom)
        res = np.full(s1 - s0, np.nan, dtype=np.float64)
        res[valid] = cxy[valid] / denom[valid]
        out[s0:s1] = res
    return out


def compute_fig3d_single_model_pareto(B: int) -> dict:
    """Compute exact 12-set External Thermostability (n=10,123, 444 clusters) vs. 139-assay
    Non-Stability ProteinGym (125 units) clean single-model Pareto frontier & paired bootstrap at arbitrary B.

    Matches ``build_table_fig3d_pareto.py`` and Main Figure 3d exactly (18 clean single models:
    9 canonical clean + ESM-MSR WT-view only + ESM3-medium/large + 6 ESMC family models;
    zero ESM-MSR sigma=0, zero 2-way ensembles), reading live HR ESMC-6B-MSR predictions from disk.
    """
    import pickle
    from analysis.scripts._si_esm3_loaders import ESM3_L_NAME, ESM3_M_NAME, load_model_on_frame
    from analysis.scripts.pairwise_ensemble_heatmap import (
        EXT12_DDG,
        MULTI_THERMO_SETS,
        _extract_model_seeds,
        _safe_rho,
        canonical_thermo_id,
    )
    from analysis.scripts.pareto_thermo_vs_nonstab_pgym import _compute_extra_esm3_pgym_per_assay

    nonstab_cats = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')
    non_kcal_models = {
        'ESM3-small-open', 'ESM3-medium', 'ESM3-large',
        'ESMC-600M', 'ESMC-6B', 'ProteinMPNN', 'ProSST',
    }
    seeded_models = {
        'ESM-MSR', 'ESM-MSR (WT-view only)', 'ESM-MSR σ=0.5',
        'ESMC-600M-MSR', 'ESMC-600M-MSR σ=0.5',
        'ESMC-6B-MSR', 'ESMC-6B-MSR σ=0.5',
        'ProteinMPNN', 'Mutate Everything', 'ThermoMPNN / -D', 'SPURS / -multi', 'Rosetta',
    }
    model_order = [
        'ESM-MSR', 'ESM-MSR (WT-view only)', 'ESM-MSR σ=0.5',
        'ESMC-600M-MSR', 'ESMC-600M-MSR σ=0.5', 'ESMC-6B-MSR', 'ESMC-6B-MSR σ=0.5',
        'ESM3-small-open', 'ESM3-medium', 'ESM3-large', 'ESMC-600M', 'ESMC-6B',
        'ProteinMPNN', 'ProSST',
        'Mutate Everything', 'ThermoMPNN / -D', 'SPURS / -multi',
        'Rosetta',
    ]
    model_group = {
        'ESM-MSR': 'ESM-MSR', 'ESM-MSR (WT-view only)': 'ESM-MSR', 'ESM-MSR σ=0.5': 'ESM-MSR',
        'ESMC-600M-MSR': 'ESMC-MSR', 'ESMC-600M-MSR σ=0.5': 'ESMC-MSR',
        'ESMC-6B-MSR': 'ESMC-MSR', 'ESMC-6B-MSR σ=0.5': 'ESMC-MSR',
        'ESM3-small-open': 'ESM3/ESMC Zero-shot', 'ESM3-medium': 'ESM3/ESMC Zero-shot',
        'ESM3-large': 'ESM3/ESMC Zero-shot', 'ESMC-600M': 'ESM3/ESMC Zero-shot', 'ESMC-6B': 'ESM3/ESMC Zero-shot',
        'ProteinMPNN': 'Other Zero-shot', 'ProSST': 'Other Zero-shot',
        'Mutate Everything': 'Transfer (MegaScale-retrained)',
        'ThermoMPNN / -D': 'Transfer (MegaScale-retrained)',
        'SPURS / -multi': 'Transfer (MegaScale-retrained)',
        'Rosetta': 'Supervised (physics)',
    }
    canonical9 = [
        'ESM-MSR', 'ESM-MSR σ=0.5', 'ESM3-small-open', 'ProteinMPNN', 'ProSST',
        'Mutate Everything', 'ThermoMPNN / -D', 'SPURS / -multi', 'Rosetta',
    ]
    complete15 = canonical9 + [
        'ESMC-600M', 'ESMC-6B', 'ESMC-600M-MSR', 'ESMC-600M-MSR σ=0.5',
        'ESMC-6B-MSR', 'ESMC-6B-MSR σ=0.5',
    ]

    def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
            return np.nan
        return float(pearsonr(x[m], y[m])[0])

    def _safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5:
            return np.nan
        return float(np.sqrt(np.mean((x[m] - y[m]) ** 2)))

    def _macro_from_vec(pa_by_seed: np.ndarray, ns_unips: np.ndarray, ns_cats: np.ndarray) -> tuple[float, float]:
        n_seeds = pa_by_seed.shape[0]
        seed_macros = np.empty(n_seeds, dtype=np.float64)
        for si in range(n_seeds):
            c_vals = []
            for c_nm in nonstab_cats:
                mask = np.flatnonzero(ns_cats == c_nm)
                u_df = pd.DataFrame({'u': ns_unips[mask], 'idx': mask})
                u_means = []
                for _, sub in u_df.groupby('u', sort=False):
                    vals = pa_by_seed[si, sub['idx'].to_numpy()]
                    if np.isfinite(vals).any():
                        u_means.append(float(np.nanmean(vals)))
                c_vals.append(float(np.mean(u_means)) if u_means else np.nan)
            seed_macros[si] = float(np.nanmean(c_vals))
        return float(np.nanmean(seed_macros)), (float(np.nanstd(seed_macros, ddof=1)) if n_seeds > 1 else np.nan)

    def _extract_canonical_ext12(frames: dict, mkey: str, *, force_singles_only: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
        per_ds_arrs = {}
        n_seeds = 1
        for ds in EXT12_DDG:
            fr = frames[ds]
            so = True if force_singles_only else (ds not in MULTI_THERMO_SETS)
            if mkey in (ESM3_M_NAME, ESM3_L_NAME):
                d = load_model_on_frame(fr, ds, mkey)
                arr = np.asarray(d['wt' if so else 'dep'], dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr[None, :]
            else:
                arr = _extract_model_seeds(fr, mkey, singles_only=so, tobit_msr=False)
            per_ds_arrs[ds] = arr
            n_seeds = max(n_seeds, arr.shape[0])
        s_dfs = []
        for si in range(n_seeds):
            parts = []
            for ds in EXT12_DDG:
                fr = frames[ds]
                sp = fr.spine
                use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
                arr = per_ds_arrs[ds]
                p_arr = arr[min(si, arr.shape[0] - 1), use]
                cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
                parts.append(pd.DataFrame({
                    'id': cid,
                    'cluster': sp['cluster'].astype(str).to_numpy()[use],
                    'y': sp['y'].to_numpy(np.float64)[use],
                    'p': np.asarray(p_arr, dtype=np.float64),
                }))
            s_dfs.append(
                pd.concat(parts, ignore_index=True)
                .groupby('id', sort=False)
                .agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean'))
            )
        ref = s_dfs[0][['cluster', 'y']].copy()
        P = np.vstack([d.reindex(ref.index)['p'].to_numpy(np.float64) for d in s_dfs])
        return ref, P

    def _read_esmc_ext_seed(frames: dict, ext_hits: list[tuple[str, Path]]) -> tuple[pd.DataFrame, pd.DataFrame]:
        parts_dep, parts_wt = [], []
        for ds, fp in ext_hits:
            sp = frames[ds].spine
            use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(np.float64))
            dfp = pd.read_csv(fp, usecols=lambda c: c in ('id', 'wt_lora_pred', 'combined_pred'), low_memory=False)
            mp_wt = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(np.float64)))
            has_cb = ('combined_pred' in dfp.columns) and bool(dfp['combined_pred'].notna().any())
            mp_cb = dict(zip(dfp['id'].astype(str), dfp['combined_pred'].to_numpy(np.float64))) if has_cb else mp_wt
            src_dep = mp_wt if (ds not in MULTI_THERMO_SETS or not has_cb) else mp_cb
            ids = sp['id'].astype(str).to_numpy()[use]
            cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
            cl = sp['cluster'].astype(str).to_numpy()[use]
            yv = sp['y'].to_numpy(np.float64)[use]
            parts_wt.append(pd.DataFrame({'id': cid, 'cluster': cl, 'y': yv, 'p': [mp_wt.get(k, np.nan) for k in ids]}))
            parts_dep.append(pd.DataFrame({'id': cid, 'cluster': cl, 'y': yv, 'p': [src_dep.get(k, np.nan) for k in ids]}))
        d_wt = pd.concat(parts_wt, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean'))
        d_dep = pd.concat(parts_dep, ignore_index=True).groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'), p=('p', 'mean'))
        return d_wt, d_dep

    def _load_summary_map(d: Path | None) -> dict[str, float]:
        if d is None:
            return {}
        sp = d / 'summary.csv'
        if not sp.exists():
            return {}
        df = pd.read_csv(sp)
        col = next((c for c in ('spearman_combined', 'spearman', 'rho') if c in df.columns), None)
        if col is None or 'DMS_id' not in df.columns:
            return {}
        return {
            str(k): float(v)
            for k, v in zip(df['DMS_id'], df[col])
            if pd.notna(v) and np.isfinite(float(v))
        }

    def _eval_pgym_dir(ns_dms_list: list[str], wt_dir: Path, comb_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
        wt_map = _load_summary_map(wt_dir)
        cb_map = _load_summary_map(comb_dir)
        arr_wt = np.full(len(ns_dms_list), np.nan, dtype=np.float64)
        arr_dep = np.full(len(ns_dms_list), np.nan, dtype=np.float64)
        for idx, dms in enumerate(ns_dms_list):
            r_wt = wt_map.get(dms, np.nan)
            if not np.isfinite(r_wt):
                fp_wt = wt_dir / f'{dms}.csv'
                if fp_wt.exists():
                    d_wt = pd.read_csv(fp_wt, usecols=['DMS_score', 'wt_lora_pred'])
                    r_wt = _safe_rho(d_wt['wt_lora_pred'].to_numpy(np.float64), d_wt['DMS_score'].to_numpy(np.float64), min_n=3)
            r_dep = r_wt
            if comb_dir is not None:
                r_c = cb_map.get(dms, np.nan)
                if not np.isfinite(r_c) and (comb_dir / f'{dms}.csv').exists():
                    d_cb = pd.read_csv(comb_dir / f'{dms}.csv', usecols=['DMS_score', 'combined_pred'])
                    r_c = _safe_rho(d_cb['combined_pred'].to_numpy(np.float64), d_cb['DMS_score'].to_numpy(np.float64), min_n=3)
                if np.isfinite(r_c):
                    r_dep = r_c
            if np.isfinite(r_wt):
                arr_wt[idx] = r_wt
                arr_dep[idx] = r_dep
        return arr_wt, arr_dep

    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ns_ref = ref176[ref176['category'].isin(nonstab_cats)].copy()
    ns_dms_list = list(ns_ref.index)
    ns_unips = ns_ref['uniprot'].astype(str).to_numpy()
    ns_cats = ns_ref['category'].astype(str).to_numpy()
    n_ns_assays = len(ns_dms_list)
    n_ns_units = int(len(set(zip(ns_unips, ns_cats))))

    misc_dir = results_dir('99_misc/pareto_thermo_nonstab', create=False)
    with open(misc_dir / 'per_unit_proteingym_valsd_prosst_wt.pkl', 'rb') as fh:
        pu_cache = pickle.load(fh)
    with open(misc_dir / 'single_additive_and_prosst_dual_valsd_v2.pkl', 'rb') as fh:
        sa_cache = pickle.load(fh)
    with open(misc_dir / 'esm3_medium_additive_pareto.pkl', 'rb') as fh:
        esm3m_add_cache = pickle.load(fh)

    P_ext: dict[str, np.ndarray] = {}
    ref_df, P_ext['ESM-MSR'] = _extract_canonical_ext12(frames, 'ESM-MSR', force_singles_only=False)
    _, P_ext['ESM-MSR (WT-view only)'] = _extract_canonical_ext12(frames, 'ESM-MSR', force_singles_only=True)
    _, P_ext['ESM-MSR σ=0.5'] = _extract_canonical_ext12(frames, 'ESM-MSR σ=0.5', force_singles_only=False)

    canon_map = [
        ('ESM3-small-open', 'ESM3-small-open', False),
        ('ESM3-medium', ESM3_M_NAME, False),
        ('ESM3-large', ESM3_L_NAME, False),
        ('ProteinMPNN', 'ProteinMPNN', False),
        ('ProSST', 'ProSST', True),
        ('Mutate Everything', 'MutateEverything', False),
        ('ThermoMPNN / -D', 'ThermoMPNN', False),
        ('SPURS / -multi', 'SPURS', False),
        ('Rosetta', 'Rosetta', False),
    ]
    for disp, mkey, f_so in canon_map:
        d_ref, P_m = _extract_canonical_ext12(frames, mkey, force_singles_only=f_so)
        order = d_ref.index.get_indexer(ref_df.index)
        P_ext[disp] = P_m[:, order]

    esmc_add_th: dict[str, float] = {}
    for zs_folder, zs_name, ft_fam, ft_name in (
        ('esmc-600m-true-zs', 'ESMC-600M', 'FINAL_p0_esmc600m', 'ESMC-600M-MSR'),
        ('esmc-6b-true-zs', 'ESMC-6B', 'FINAL_p0_esmc6b', 'ESMC-6B-MSR'),
    ):
        zs_dir = MSR_ROOT / 'esm3_zeroshot_catalog' / zs_folder / 'independent'
        ext_files = [(ds, zs_dir / 'external' / f'{ds}.csv') for ds in EXT12_DDG]
        d_wt, d_dep = _read_esmc_ext_seed(frames, ext_files)
        d_wt = d_wt.reindex(ref_df.index)
        d_dep = d_dep.reindex(ref_df.index)
        P_ext[zs_name] = d_dep['p'].to_numpy(np.float64)[None, :]
        esmc_add_th[zs_name] = float(_safe_rho(d_wt['p'].to_numpy(np.float64), ref_df['y'].to_numpy(np.float64), min_n=5))

        for sg, disp in (('1.0', ft_name), ('0.5', f'{ft_name} σ=0.5')):
            seed_dep, seed_wt = [], []
            for s in (1, 2, 3):
                ext_hits = []
                for ds in EXT12_DDG:
                    base = resolve_bench_family_dir(runner_folder(ds), ft_fam, s)
                    hits = sorted(base.glob(f'best.ckpt_sigma{sg}_*predictions*.csv'), key=lambda p: 'skip_reverse' in p.name)
                    ext_hits.append((ds, hits[0]))
                dw_s, dd_s = _read_esmc_ext_seed(frames, ext_hits)
                seed_wt.append(dw_s.reindex(ref_df.index)['p'].to_numpy(np.float64))
                seed_dep.append(dd_s.reindex(ref_df.index)['p'].to_numpy(np.float64))
            P_ext[disp] = np.vstack(seed_dep)
            esmc_add_th[disp] = float(np.mean([_safe_rho(arr_w, ref_df['y'].to_numpy(np.float64), min_n=5) for arr_w in seed_wt]))

    y_ext = ref_df['y'].to_numpy(np.float64)
    cl_ext = ref_df['cluster'].to_numpy()
    _, cl_inv = np.unique(cl_ext, return_inverse=True)
    n_cl = int(cl_inv.max() + 1)
    n_var = len(y_ext)

    PA_pg: dict[str, np.ndarray] = {}
    pu_models = list(pu_cache['models'])
    pu_dms = list(pu_cache['dms_ids'])
    dms_to_pu_idx = {d: i for i, d in enumerate(pu_dms)}
    ns_pu_idxs = np.array([dms_to_pu_idx[d] for d in ns_dms_list], dtype=int)
    pu_key_map = {
        'ESM-MSR': 'ESM-MSR', 'ESM-MSR σ=0.5': 'ESM-MSR σ=0.5',
        'ESM3-small-open': 'ESM3-small-open', 'ProteinMPNN': 'ProteinMPNN', 'ProSST': 'ProSST',
        'Mutate Everything': 'MutateEverything', 'ThermoMPNN / -D': 'ThermoMPNN',
        'SPURS / -multi': 'SPURS', 'Rosetta': 'Rosetta',
    }
    for disp, ck in pu_key_map.items():
        mi = pu_models.index(ck)
        arr = np.asarray(pu_cache['per_assay'][(mi, mi)], dtype=np.float64)
        PA_pg[disp] = arr[ns_pu_idxs, :].T.copy()

    extra_esm3_pg = _compute_extra_esm3_pgym_per_assay(ns_dms_list)
    PA_pg['ESM3-medium'] = extra_esm3_pg[ESM3_M_NAME][None, :]
    PA_pg['ESM3-large'] = extra_esm3_pg[ESM3_L_NAME][None, :]

    wt_msr_rows = []
    msr_pg_wt_fam = resolve_family_dir(MSR_ROOT / 'final_pgym_wt', 'FINAL_p0')
    for s in (1, 2, 3):
        aw, _ = _eval_pgym_dir(ns_dms_list, msr_pg_wt_fam / f's{s}', None)
        wt_msr_rows.append(aw)
    PA_pg['ESM-MSR (WT-view only)'] = np.vstack(wt_msr_rows)

    esmc_add_pg: dict[str, float] = {}
    for zs_folder, zs_name, ft_fam, ft_name in (
        ('esmc-600m-true-zs', 'ESMC-600M', 'FINAL_p0_esmc600m', 'ESMC-600M-MSR'),
        ('esmc-6b-true-zs', 'ESMC-6B', 'FINAL_p0_esmc6b', 'ESMC-6B-MSR'),
    ):
        zs_wt_dir = MSR_ROOT / 'esm3_zeroshot_catalog' / zs_folder / 'independent' / 'proteingym_wt'
        zs_cb_dir = MSR_ROOT / 'esm3_zeroshot_catalog' / zs_folder / 'independent' / 'proteingym_multi'
        aw, ad = _eval_pgym_dir(ns_dms_list, zs_wt_dir, zs_cb_dir if zs_cb_dir.is_dir() else None)
        PA_pg[zs_name] = ad[None, :]
        esmc_add_pg[zs_name] = float(_macro_from_vec(aw[None, :], ns_unips, ns_cats)[0])

        for sg, disp in (('1.0', ft_name), ('0.5', f'{ft_name} σ=0.5')):
            pg_wt_base = resolve_family_dir(MSR_ROOT / ('final_pgym_wt' if sg == '1.0' else f'final_pgym_wt_sigma{sg}'), ft_fam)
            pg_cb_base = resolve_family_dir(MSR_ROOT / ('final_pgym_comb' if sg == '1.0' else f'final_pgym_comb_sigma{sg}'), ft_fam)
            s_wt, s_dep = [], []
            for s in (1, 2, 3):
                cb_dir = pg_cb_base / f's{s}'
                aw_s, ad_s = _eval_pgym_dir(ns_dms_list, pg_wt_base / f's{s}', cb_dir if cb_dir.exists() else None)
                s_wt.append(aw_s)
                s_dep.append(ad_s)
            PA_pg[disp] = np.vstack(s_dep)
            esmc_add_pg[disp] = float(_macro_from_vec(np.vstack(s_wt), ns_unips, ns_cats)[0])

    # Paired joint cluster x independent-architecture seed bootstrap on External 12-set (vectorized O(n) PooledRanks)
    rng_th = np.random.default_rng(20261219)
    cw_mat = rng_th.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B)
    boot_th: dict[str, np.ndarray] = {}
    for m in model_order:
        P = P_ext[m]
        ns = P.shape[0]
        seed_boots = np.vstack([_pooled_spearman_batch(P[si], y_ext, cl_inv, cw_mat) for si in range(ns)])  # (ns, B)
        if ns == 1:
            boot_th[m] = seed_boots[0]
        else:
            sw = _fig3d_seed_weights(m, ns, B, base_seed=20261219)  # (B, ns)
            boot_th[m] = np.sum(seed_boots.T * sw, axis=1)

    # Paired category-stratified (UniProt_ID, Selection Type) x independent-architecture seed bootstrap on Non-Stab PGym
    cat_units: dict[str, list[np.ndarray]] = {}
    for c_nm in nonstab_cats:
        mask = np.flatnonzero(ns_cats == c_nm)
        u_df = pd.DataFrame({'u': ns_unips[mask], 'idx': mask})
        cat_units[c_nm] = [sub['idx'].to_numpy() for _, sub in u_df.groupby('u', sort=False)]

    rng_pg = np.random.default_rng(20261220)
    cat_w = {
        c_nm: rng_pg.multinomial(len(cat_units[c_nm]), np.full(len(cat_units[c_nm]), 1.0 / len(cat_units[c_nm])), size=B).astype(np.float64)
        for c_nm in nonstab_cats
    }
    boot_pg: dict[str, np.ndarray] = {}
    for m in model_order:
        PA = PA_pg[m]
        ns = PA.shape[0]
        cat_seed_b = []
        for c_nm in nonstab_cats:
            u_list = cat_units[c_nm]
            U = len(u_list)
            um = np.full((U, ns), np.nan, dtype=np.float64)
            for ui, idxs in enumerate(u_list):
                vals = PA[:, idxs]
                for si in range(ns):
                    if np.isfinite(vals[si]).any():
                        um[ui, si] = float(np.nanmean(vals[si]))
            fin = np.isfinite(um)
            w_c = cat_w[c_nm]  # (B, U)
            num = w_c @ np.where(fin, um, 0.0)       # (B, ns)
            den = w_c @ fin.astype(np.float64)       # (B, ns)
            with np.errstate(invalid='ignore', divide='ignore'):
                cat_seed_b.append(np.where(den > 0.0, num / den, np.nan))
        with np.errstate(invalid='ignore'):
            macro_seed_b = np.nanmean(np.stack(cat_seed_b, axis=0), axis=0)  # (B, ns)
        if ns == 1:
            boot_pg[m] = macro_seed_b[:, 0]
        else:
            sw = _fig3d_seed_weights(m, ns, B, base_seed=20261220)  # (B, ns)
            boot_pg[m] = np.sum(macro_seed_b * sw, axis=1)

    add_lookup: dict[str, tuple[float, float]] = {}
    sa_add = sa_cache.get('additive', {})
    sa_name_map = {
        'ESM-MSR': 'ESM-MSR', 'ESM-MSR σ=0.5': 'ESM-MSR σ=0.5',
        'ESM3-small-open': 'ESM3-small-open', 'ESM3-large': 'ESM3-large',
        'ProteinMPNN': 'ProteinMPNN', 'ProSST': 'ProSST',
        'Mutate Everything': 'MutateEverything', 'ThermoMPNN / -D': 'ThermoMPNN',
        'SPURS / -multi': 'SPURS', 'Rosetta': 'Rosetta',
    }
    for disp, sk in sa_name_map.items():
        if sk in sa_add:
            add_lookup[disp] = (float(sa_add[sk][0]), float(sa_add[sk][1]))
    add_lookup['ESM3-medium'] = (float(esm3m_add_cache['thermo']), float(esm3m_add_cache['nonstab']))
    for ek in esmc_add_th:
        add_lookup[ek] = (float(esmc_add_th[ek]), float(esmc_add_pg[ek]))

    def _pareto_set(sub_recs: list[dict]) -> set[str]:
        nd = set()
        for a in sub_recs:
            dominated = any(
                (b['th_rho'] >= a['th_rho'] and b['ns_rho'] >= a['ns_rho'])
                and (b['th_rho'] > a['th_rho'] or b['ns_rho'] > a['ns_rho'])
                for b in sub_recs if b['model'] != a['model']
            )
            if not dominated:
                nd.add(a['model'])
        return nd

    records: list[dict] = []
    for m in model_order:
        P = P_ext[m]
        ns = P.shape[0]
        rhos = np.array([_safe_rho(P[si], y_ext, min_n=5) for si in range(ns)], dtype=np.float64)
        pears = np.array([_safe_pearson(P[si], y_ext) for si in range(ns)], dtype=np.float64)
        rmses = np.array([_safe_rmse(P[si], y_ext) for si in range(ns)], dtype=np.float64)

        th_rho = float(np.nanmean(rhos))
        th_rho_sd = float(np.nanstd(rhos, ddof=1)) if (ns > 1 and m in seeded_models) else np.nan
        th_r = float(np.nanmean(pears))
        th_r_sd = float(np.nanstd(pears, ddof=1)) if (ns > 1 and m in seeded_models) else np.nan
        is_kcal = m not in non_kcal_models
        th_rmse = float(np.nanmean(rmses)) if is_kcal else np.nan
        th_rmse_sd = float(np.nanstd(rmses, ddof=1)) if (is_kcal and ns > 1 and m in seeded_models) else np.nan
        th_lo, th_hi = np.percentile(boot_th[m], [2.5, 97.5])

        ns_rho, ns_sd = _macro_from_vec(PA_pg[m], ns_unips, ns_cats)
        if m not in seeded_models:
            ns_sd = np.nan
        ns_lo, ns_hi = np.percentile(boot_pg[m], [2.5, 97.5])
        n_pg_scored = int(np.isfinite(PA_pg[m]).any(axis=0).sum())

        add_pair = add_lookup.get(m)
        th_add = float(add_pair[0]) if add_pair is not None else np.nan
        ns_add = float(add_pair[1]) if add_pair is not None else np.nan
        if add_pair is not None and (abs(th_add - th_rho) >= 0.0005 or abs(ns_add - ns_rho) >= 0.0005):
            add_str = f'({th_add:.3f}, {ns_add:.3f})'
        else:
            add_str = '---'

        records.append(dict(
            model=m,
            group=model_group[m],
            leaked=False,
            th_rho=th_rho,
            th_rho_sd=th_rho_sd,
            th_lo=float(th_lo),
            th_hi=float(th_hi),
            th_r=th_r,
            th_r_sd=th_r_sd,
            th_rmse=th_rmse,
            th_rmse_sd=th_rmse_sd,
            ns_rho=ns_rho,
            ns_sd=ns_sd,
            ns_lo=float(ns_lo),
            ns_hi=float(ns_hi),
            n_pg_scored=n_pg_scored,
            th_add=th_add,
            ns_add=ns_add,
            add_str=add_str,
            B=B,
        ))

    pf_canon9 = _pareto_set([r for r in records if r['model'] in set(canonical9)])
    pf_complete15 = _pareto_set([r for r in records if r['model'] in set(complete15)])
    for r in records:
        m = r['model']
        r['is_pareto_canon9'] = (m in pf_canon9)
        r['is_pareto_complete15'] = (m in pf_complete15)
        r['frontier'] = 'Yes' if m in pf_canon9 else ('Yes (ESMC-inclusive)' if m in pf_complete15 else 'No')

    return dict(
        B=B,
        records=records,
        boot_th=boot_th,
        boot_pg=boot_pg,
        model_order=model_order,
        canonical9=canonical9,
        complete15=complete15,
        n_cl_th=n_cl,
        n_var_th=n_var,
        n_u_pg=n_ns_units,
        n_ass_pg=n_ns_assays,
        pf_canon9=sorted(pf_canon9),
        pf_complete15=sorted(pf_complete15),
    )


def export_figure3d() -> None:
    """Export clean 12-set single-model paired bootstrap, transfer-only Berger IUT, and 2D Pareto-frontier
    probabilities for Main-Text Figure 3d (External Thermostability 12 sets vs Non-Stability ProteinGym 139 assays;
    18 clean single models, zero ESM-MSR sigma=0, zero 2-way ensembles)."""
    from studies.pgym_pareto import run as pareto_run

    print(f'[5b/10] Exporting Figure 3d (clean 12-set single-model Pareto & transfer-only IUT, B={B_FAST:,})...')
    res = compute_fig3d_single_model_pareto(B=B_FAST)
    B_3d = int(res['B'])
    records = res['records']
    rec_by_m = {r['model']: r for r in records}
    boot_th = res['boot_th']
    boot_pg = res['boot_pg']
    model_order = res['model_order']
    canonical9 = res['canonical9']
    complete15 = res['complete15']
    n_cl_th = int(res['n_cl_th'])
    n_var_th = int(res['n_var_th'])
    n_u_pg = int(res['n_u_pg'])
    n_ass_pg = int(res['n_ass_pg'])

    # Emit clean single-model Source Data CSV for Main Figure 3d
    single_df = pd.DataFrame(records)
    atomic_to_csv(single_df, MAIN_SRC / 'figure3_panel_d_thermo_vs_nonstab_singles_sourcedata.csv', index=False, float_format='%.6f')

    axis_specs = (
        ('External_Thermo_12sets_pooled', 'cluster_x_seed', n_cl_th, n_var_th, 'th'),
        ('NonStab_PGym_4cat_macro', 'category_stratified_uniprot_x_seed', n_u_pg, n_ass_pg, 'pg'),
    )

    def _get_ax(m_key: str, ax_tag: str) -> tuple[float, np.ndarray, float]:
        r = rec_by_m[m_key]
        if ax_tag == 'th':
            return float(r['th_rho']), boot_th[m_key], float(r['th_rho_sd'])
        return float(r['ns_rho']), boot_pg[m_key], float(r['ns_sd'])

    def _attach_3d_companion(rows: list[dict], ax_tag: str) -> None:
        for row in rows:
            msr_r = rec_by_m.get(str(row['msr_model']))
            cmp_r = rec_by_m.get(str(row['comparator']))
            if ax_tag == 'th' and msr_r is not None:
                row['pearson_r_msr'] = float(msr_r['th_r'])
                row['rmse_msr'] = float(msr_r['th_rmse']) if np.isfinite(msr_r['th_rmse']) else np.nan
            else:
                row['pearson_r_msr'] = np.nan
                row['rmse_msr'] = np.nan
            if ax_tag == 'th' and cmp_r is not None and row['test_type'] in ('pairwise_sigma10', 'pairwise_sigma05'):
                row['pearson_r_comparator'] = float(cmp_r['th_r'])
                row['rmse_comparator'] = float(cmp_r['th_rmse']) if np.isfinite(cmp_r['th_rmse']) else np.nan
            else:
                row['pearson_r_comparator'] = np.nan
                row['rmse_comparator'] = np.nan

    p_rows_3d: list[dict] = []
    internal_variants = {'ESM-MSR', 'ESM-MSR (WT-view only)', 'ESM-MSR σ=0.5'}

    # 1. Clean single-model pairwise + IUT comparisons for ESM-MSR (sigma=1.0) and ESM-MSR (sigma=0.5)
    for msr_k, tt_pw, tt_iut in (
        ('ESM-MSR', 'pairwise_sigma10', 'iut_sigma10_beats_all_clean'),
        ('ESM-MSR σ=0.5', 'pairwise_sigma05', 'iut_sigma05_beats_all_clean'),
    ):
        for ax_name, unit_lbl, n_u_ax, n_v_ax, ax_tag in axis_specs:
            pt_m, rp_m, sd_m = _get_ax(msr_k, ax_tag)
            comps = []
            for comp_k in model_order:
                if comp_k == msr_k:
                    continue
                pt_c, rp_c, sd_c = _get_ax(comp_k, ax_tag)
                is_int = comp_k in internal_variants
                note_c = 'Internal ESM-MSR readout/LoRA-scale variant; excluded from clean external comparator family.' if is_int else ''
                n_sc_c = int(rec_by_m[comp_k]['n_pg_scored'])
                if ax_tag == 'pg' and n_sc_c < n_ass_pg:
                    note_c = f'Partial coverage ({n_sc_c}/{n_ass_pg} non-stability assays scored).'
                comps.append(dict(
                    name=comp_k, point=pt_c, reps=rp_c, seed_sd=sd_c,
                    internal_variant=is_int, notes=note_c,
                ))
            new_rows = build_comparison_rows(
                benchmark='Figure3d_Thermo_12sets_vs_NonStab_PGym',
                subset_or_metric=ax_name,
                resampling_unit=unit_lbl,
                msr_label=msr_k,
                msr_point=pt_m,
                msr_reps=rp_m,
                msr_seed_sd=sd_m,
                comparators=comps,
                higher_is_better=True,
                n_units=n_u_ax,
                n_variants=n_v_ax,
                fwer_family=f'Figure3d_{msr_k.replace(" ", "_")}_{ax_name}_clean_singles',
                test_type_pairwise=tt_pw,
                iut_test_type=tt_iut,
            )
            _attach_3d_companion(new_rows, ax_tag)
            p_rows_3d.extend(new_rows)

    # 2. Transfer-only Berger (1982) Intersection-Union Tests (matching Main Fig. 3d callout & Table S5e)
    transfer_comps = ('Mutate Everything', 'ThermoMPNN / -D', 'SPURS / -multi')
    for ax_name, unit_lbl, n_u_ax, n_v_ax, ax_tag in axis_specs:
        pt_m, rp_m, sd_m = _get_ax('ESM-MSR', ax_tag)
        worst = None
        for ck in transfer_comps:
            pt_c, rp_c, sd_c = _get_ax(ck, ax_tag)
            d = rp_m - rp_c
            p1, nf, Be = one_sided_boot_p(d)
            p2 = two_sided_boot_p(d)
            delta = float(pt_m - pt_c)
            if worst is None or p1 > worst['p1'] or (p1 == worst['p1'] and delta < worst['delta']):
                worst = dict(
                    ck=ck, vm=pt_m, vc=pt_c, sdm=sd_m, sdc=sd_c, delta=delta,
                    lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)),
                    se=float(np.std(d, ddof=1)), nf=nf, B=Be, p1=p1, p2=p2,
                )
        assert worst is not None
        p_rows_3d.append(dict(
            benchmark='Figure3d_Thermo_12sets_vs_NonStab_PGym',
            subset_or_metric=ax_name,
            resampling_unit=unit_lbl,
            test_type='transfer_only_iut',
            hypothesis=(
                f'H1 (Transfer-only IUT, one-sided): ESM-MSR strictly beats ALL 3 other MegaScale transfer models '
                f'(Mutate Everything, ThermoMPNN / -D, SPURS / -multi) on {ax_name} simultaneously '
                f'(p_IUT = max_j p_j; zero multiplicity penalty)'
            ),
            msr_model='ESM-MSR',
            comparator=f'ALL 3 transfer baselines (binding: {worst["ck"]})',
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction='higher_is_better',
            value_msr=float(worst['vm']),
            value_comparator=float(worst['vc']),
            seed_sd_msr=float(worst['sdm']) if np.isfinite(worst['sdm']) else np.nan,
            seed_sd_comparator=float(worst['sdc']) if np.isfinite(worst['sdc']) else np.nan,
            delta_favoring_msr=float(worst['delta']),
            ci95_lo=float(worst['lo']),
            ci95_hi=float(worst['hi']),
            se_boot=float(worst['se']),
            n_units=int(n_u_ax),
            n_variants=int(n_v_ax),
            B=int(worst['B']),
            n_boot_fail=int(worst['nf']),
            p_one_sided_uncorrected=float(worst['p1']),
            p_two_sided_uncorrected=float(worst['p2']),
            fwer_m=1,
            p_one_sided_holm=float(worst['p1']),
            p_two_sided_holm=float(worst['p2']),
            p_one_sided_bonf=float(worst['p1']),
            p_two_sided_bonf=float(worst['p2']),
            fwer_family='intersection_union_single_hypothesis',
            notes=(
                f'Matches Main Fig. 3d top-right callout & Table S5e: Berger (1982) transfer-only IUT over '
                f'Mutate Everything, ThermoMPNN / -D, and SPURS / -multi (binding: {worst["ck"]}, '
                f'delta={worst["delta"]:.4f}, p_IUT={worst["p1"]:.4g}).'
            ),
            pearson_r_msr=float(rec_by_m['ESM-MSR']['th_r']) if ax_tag == 'th' else np.nan,
            pearson_r_comparator=float(rec_by_m[worst['ck']]['th_r']) if ax_tag == 'th' else np.nan,
            rmse_msr=float(rec_by_m['ESM-MSR']['th_rmse']) if ax_tag == 'th' else np.nan,
            rmse_comparator=float(rec_by_m[worst['ck']]['th_rmse']) if ax_tag == 'th' else np.nan,
        ))

    # 3. 2D Pareto dominance Intersection-Union Tests (zero multiplicity penalty)
    def _emit_2d_iut(msr_k: str, comp_keys: tuple[str, ...] | list[str], comp_label: str, hypothesis: str, test_type: str = 'pareto_claim_iut') -> None:
        worst = None
        for ck in comp_keys:
            if ck == msr_k or ck not in rec_by_m:
                continue
            for ax_name, _unit_lbl, n_u_ax, n_v_ax, ax_tag in axis_specs:
                pt_m, rp_m, sd_m = _get_ax(msr_k, ax_tag)
                pt_c, rp_c, sd_c = _get_ax(ck, ax_tag)
                d = rp_m - rp_c
                p1, nf, Be = one_sided_boot_p(d)
                p2 = two_sided_boot_p(d)
                delta = float(pt_m - pt_c)
                if worst is None or p1 > worst['p1'] or (p1 == worst['p1'] and delta < worst['delta']):
                    worst = dict(
                        ck=ck, ax=ax_name, ax_tag=ax_tag, vm=pt_m, vc=pt_c, sdm=sd_m, sdc=sd_c, delta=delta,
                        lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)),
                        se=float(np.std(d, ddof=1)), nf=nf, B=Be, n_u=n_u_ax, n_v=n_v_ax, p1=p1, p2=p2,
                    )
        assert worst is not None
        p_rows_3d.append(dict(
            benchmark='Figure3d_Thermo_12sets_vs_NonStab_PGym',
            subset_or_metric='2D_Pareto_Thermo_AND_NonStab',
            resampling_unit='cluster_x_seed (Thermo) & uniprot_x_seed (PGym)',
            test_type=test_type,
            hypothesis=hypothesis,
            msr_model=msr_k,
            comparator=f'{comp_label} (binding: {worst["ck"]} on {worst["ax"]})',
            excluded_training_overlap=False,
            internal_control_or_variant=False,
            direction='higher_is_better',
            value_msr=float(worst['vm']),
            value_comparator=float(worst['vc']),
            seed_sd_msr=float(worst['sdm']) if np.isfinite(worst['sdm']) else np.nan,
            seed_sd_comparator=float(worst['sdc']) if np.isfinite(worst['sdc']) else np.nan,
            delta_favoring_msr=float(worst['delta']),
            ci95_lo=float(worst['lo']),
            ci95_hi=float(worst['hi']),
            se_boot=float(worst['se']),
            n_units=int(worst['n_u']),
            n_variants=int(worst['n_v']),
            B=int(worst['B']),
            n_boot_fail=int(worst['nf']),
            p_one_sided_uncorrected=float(worst['p1']),
            p_two_sided_uncorrected=float(worst['p2']),
            fwer_m=1,
            p_one_sided_holm=float(worst['p1']),
            p_two_sided_holm=float(worst['p2']),
            p_one_sided_bonf=float(worst['p1']),
            p_two_sided_bonf=float(worst['p2']),
            fwer_family='intersection_union_single_hypothesis',
            notes=(
                f'Exact Berger (1982) 2D Pareto IUT over {len(comp_keys)} comparator(s) x 2 axes '
                f'(binding: {worst["ck"]} on {worst["ax"]}, delta={worst["delta"]:.4f}, p_IUT={worst["p1"]:.4g}).'
            ),
            pearson_r_msr=float(rec_by_m[msr_k]['th_r']) if worst['ax_tag'] == 'th' else np.nan,
            pearson_r_comparator=float(rec_by_m[worst['ck']]['th_r']) if worst['ax_tag'] == 'th' else np.nan,
            rmse_msr=float(rec_by_m[msr_k]['th_rmse']) if worst['ax_tag'] == 'th' else np.nan,
            rmse_comparator=float(rec_by_m[worst['ck']]['th_rmse']) if worst['ax_tag'] == 'th' else np.nan,
        ))

    _emit_2d_iut(
        'ESM-MSR', transfer_comps,
        'ALL 3 MegaScale transfer baselines (Mutate Everything, ThermoMPNN / -D, SPURS / -multi)',
        'H1 (2D Transfer-only IUT): ESM-MSR strictly dominates all 3 other transfer baselines on BOTH External_Thermo_12sets_pooled AND NonStab_PGym_4cat_macro',
        test_type='transfer_only_iut',
    )
    _emit_2d_iut(
        'ESM-MSR', ('ThermoMPNN / -D', 'SPURS / -multi', 'Rosetta'),
        'ALL 3 MSA-free stability baselines (ThermoMPNN / -D, SPURS / -multi, Rosetta)',
        'H1 (2D Pareto IUT): ESM-MSR strictly dominates all 3 MSA-free stability baselines on BOTH External_Thermo_12sets_pooled AND NonStab_PGym_4cat_macro',
    )
    _emit_2d_iut(
        'ESM-MSR σ=0.5', ('ESM3-small-open',), 'ESM3-small-open',
        'H1 (2D Pareto IUT): ESM-MSR σ=0.5 strictly improves over independent-masked ESM3-small-open on BOTH External_Thermo_12sets_pooled AND NonStab_PGym_4cat_macro',
    )

    # 4. Bootstrap 2D Pareto-frontier & Upper-Convex-Hull membership probability across:
    #    (a) 9 canonical clean single models and (b) 15 complete clean single models (incl. ESMC family)
    for pool_label, pool_keys in (
        ('9 canonical clean single models', canonical9),
        ('15 complete clean single models', complete15),
    ):
        M_p = len(pool_keys)
        V2 = np.zeros((B_3d, M_p, 2), dtype=np.float64)
        for j, k in enumerate(pool_keys):
            V2[:, j, 0] = boot_th[k]
            V2[:, j, 1] = boot_pg[k]
        nd_m = pareto_run._boot_pareto_mask(V2)
        hull_m = pareto_run._boot_convex_2d_mask(V2)
        for jm, m_chk in enumerate(pool_keys):
            p_nd = float(nd_m[:, jm].mean())
            p_hull = float(hull_m[:, jm].mean())
            n_fail_nd = int(np.sum(~nd_m[:, jm]))
            p_dom_fail = float((n_fail_nd + 1) / (B_3d + 1))
            r_chk = rec_by_m[m_chk]
            p_rows_3d.append(dict(
                benchmark='Figure3d_Thermo_12sets_vs_NonStab_PGym',
                subset_or_metric=f'2D_Pareto_frontier_prob ({pool_label})',
                resampling_unit='cluster_x_seed (Thermo) & uniprot_x_seed (PGym)',
                test_type='pareto_frontier_bootstrap',
                hypothesis=f'Bootstrap probability that {m_chk} lies on the 2D Pareto frontier among {pool_label}',
                msr_model=m_chk,
                comparator=f'2D Pareto frontier ({pool_label})',
                excluded_training_overlap=False,
                internal_control_or_variant=False,
                direction='higher_is_better',
                value_msr=p_nd,
                value_comparator=p_hull,
                seed_sd_msr=np.nan,
                seed_sd_comparator=np.nan,
                delta_favoring_msr=p_nd,
                ci95_lo=float(r_chk['th_rho']),
                ci95_hi=float(r_chk['ns_rho']),
                se_boot=float(np.sqrt(p_nd * (1.0 - p_nd) / B_3d)),
                n_units=n_cl_th,
                n_variants=n_var_th,
                B=B_3d,
                n_boot_fail=n_fail_nd,
                p_one_sided_uncorrected=p_dom_fail,
                p_two_sided_uncorrected=float(min(1.0, 2.0 * p_dom_fail)),
                fwer_m=1,
                p_one_sided_holm=p_dom_fail,
                p_two_sided_holm=float(min(1.0, 2.0 * p_dom_fail)),
                p_one_sided_bonf=p_dom_fail,
                p_two_sided_bonf=float(min(1.0, 2.0 * p_dom_fail)),
                fwer_family='pareto_frontier_bootstrap_prob',
                notes=(
                    f'value_msr = P(Pareto non-dominated) = {p_nd:.4f}; value_comparator = P(on upper convex hull) = {p_hull:.4f}; '
                    f'ci95_lo/hi store point (External_Thermo_12sets_pooled, NonStab_PGym_4cat_macro) = '
                    f'({r_chk["th_rho"]:.4f}, {r_chk["ns_rho"]:.4f}); '
                    f'p_one_sided_uncorrected = (1 + #dominated draws)/(B+1) = {p_dom_fail:.4g}.'
                ),
                pearson_r_msr=float(r_chk['th_r']),
                pearson_r_comparator=np.nan,
                rmse_msr=float(r_chk['th_rmse']) if np.isfinite(r_chk['th_rmse']) else np.nan,
                rmse_comparator=np.nan,
            ))

    save_table_and_annotation(
        pd.DataFrame(p_rows_3d),
        MAIN_PVAL / 'figure3d_pareto_pvalues.csv',
        f"""Statistical Annotation: figure3d_pareto_pvalues.csv
===================================================
Figure / Panel: Main-Text Figure 3, Panel d (External Thermostability 12 experimental ΔΔG sets vs Non-Stability ProteinGym 4-category macro single-model 2D Pareto frontier; clean single models only, zero 2-way ensembles, zero ESM-MSR σ=0).

Axes & Metrics Tested:
  - External_Thermo_12sets_pooled: pooled, mean-deduplicated Spearman's rho across all 12 experimental ΔΔG (kcal/mol)
    benchmarks (9 single-mutant sets: Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754; 3 multi-mutant sets:
    PTMUL, PTMUL-D, M1261; n = {n_var_th:,} unique variants across {n_cl_th} homology clusters; ΔTm set S571 excluded;
    Rosetta scaled by 1/2.94 REU -> kcal/mol).
  - NonStab_PGym_4cat_macro: equal 4-category macro-average of held-out non-stability ProteinGym categories
    (Expression [18], Activity [38], Binding [13], Organismal fitness [70]; {n_ass_pg} assays across {n_u_pg} unique
    (UniProt_ID, Selection Type) units; 37 held-out Stability assays excluded).

Model Roster (18 clean single models matching Main Fig. 3d & Supplementary Table S5e):
  - 9 canonical clean single models: ESM-MSR, ESM-MSR σ=0.5, ESM3-small-open, ProteinMPNN, ProSST (WT-view),
    Mutate Everything, ThermoMPNN / -D, SPURS / -multi, Rosetta.
  - 6 sequence-only ESMC family models: ESMC-600M, ESMC-6B (17/18 multi-mutant non-stability assays + WT-view
    fallback on CAPSD_AAV2S_Sinai_2021; 139/139 total), ESMC-600M-MSR (σ=1.0 & σ=0.5), ESMC-6B-MSR (σ=1.0 & σ=0.5;
    full 18/18 multi-mutant non-stability ProteinGym assays across all 3 seeds).
  - 2 larger ESM3 zero-shot models (136/139 non-stability ProteinGym coverage): ESM3-medium, ESM3-large.
  - 1 internal readout companion: ESM-MSR (WT-view only) (marked internal_control_or_variant = True).
  - Canonical-9 Pareto frontier: {', '.join(res['pf_canon9'])}.
  - Complete-15 Pareto frontier (ESMC-inclusive): {', '.join(res['pf_complete15'])}.

Statistical Test & Resampling Procedure:
  Exact paired nonparametric cluster/unit x independent-architecture training-seed bootstrap (B = {B_3d:,}):
    - On External_Thermo_12sets_pooled: {n_cl_th} protein clusters resampled identically across all 18 models.
    - On NonStab_PGym_4cat_macro: {n_u_pg} category-stratified (UniProt_ID, Selection Type) units resampled identically
      across all 18 models.
    - Same-backbone LoRA scales share training-seed resampling weights while distinct architectures draw independent
      seed weights. Both Holm-Bonferroni (`p_*_holm`) and standard Bonferroni (`p_*_bonf`) adjusted p-values plus
      separate cross-seed SD (`seed_sd_msr`, `seed_sd_comparator`) are reported.

Test Types Included:
  1. `pairwise_sigma10` / `pairwise_sigma05` + `iut_*_beats_all_clean`: Paired tests of ESM-MSR (σ=1.0) and
     ESM-MSR (σ=0.5) against all clean single models on both axes.
  2. `transfer_only_iut`: Exact Berger (1982) Intersection-Union Tests matching Main Fig. 3d's top-right callout &
     Table S5e (ESM-MSR vs. Mutate Everything, ThermoMPNN / -D, SPURS / -multi on Thermostability, Function, and 2D).
  3. `pareto_claim_iut`: Exact 2D Pareto dominance IUTs (ESM-MSR vs. MSA-free stability baselines; ESM-MSR σ=0.5 vs.
     ESM3-small-open).
  4. `pareto_frontier_bootstrap`: Bootstrap probability across B = {B_3d:,} draws that each complete single model
     lies on the 2D Pareto frontier (and upper convex hull) among the 9 canonical and 15 complete clean single models.

Companion Point Metrics (No Additional Significance Testing):
Columns `pearson_r_msr`, `pearson_r_comparator`, `rmse_msr`, and `rmse_comparator` report the
  pooled External 12-set Pearson r and kcal/mol RMSE (NaN for non-kcal/mol zero-shot log-odds models and on
  Non-Stability ProteinGym).
""",
    )

    # Also archive the legacy ProteinGym 105-model Biophysical vs Functional Pareto tests under 00_supplementary_figs/pvalues/
    if not MAIN_ONLY:
        export_legacy_pgym_pareto()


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

    d_cnt, _ = make_domain_seed_draws(n_dom, B=B_FAST, seed=401, seed_counts=(3,))
    model_names = [m for m in stats_k if not m.startswith('Top ') and m != 'oracle']
    p_rows = []
    for c_idx, c_lbl in list(enumerate(cat_labels)) + [(-1, 'Total rectified gain @ k=24 (sum over 4 quadrants)')]:
        pts, rps, sds = {}, {}, {}
        for m in model_names:
            G_m = stats_k[m][0]
            arr = (G_m.sum(axis=2) if c_idx == -1 else G_m[:, :, c_idx]).T
            pt, rp = boot_domain_seeds(arr, B=B_FAST, seed=401, counts=d_cnt, family=m)
            pts[m], rps[m], sds[m] = pt, rp, _seed_sd_from_matrix(arr)
        comps = [
            dict(
                name=m, point=pts[m], reps=rps[m], seed_sd=sds[m],
                internal_variant=('σ=0.5' in m or 'σ = 0.5' in m),
                notes=('Internal LoRA-scale variant of ESM-MSR.' if ('σ=0.5' in m or 'σ = 0.5' in m) else ''),
            )
            for m in model_names if m != 'ESM-MSR'
        ]
        n_clean_comps = sum(
            1 for c in comps
            if not c.get('internal_variant', False) and not c.get('excluded_overlap', False)
        )
        p_rows += build_comparison_rows(
            benchmark='MegaScale_capped_test_singles_k24',
            subset_or_metric=c_lbl,
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR WT-view',
            msr_point=pts['ESM-MSR'],
            msr_reps=rps['ESM-MSR'],
            msr_seed_sd=sds['ESM-MSR'],
            comparators=comps,
            higher_is_better=True,
            n_units=n_dom,
            n_variants=n_muts,
            fwer_family=f'SuppPropertyGainK24_quadrant_{c_idx}_{n_clean_comps}_comparators',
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
    d_cnt, _ = make_domain_seed_draws(n_dom, B=B_FAST, seed=401, seed_counts=(3,))
    model_names = [m for m in stats_k if m.lower() != 'oracle' and not m.startswith('Top ')]
    p_rows_4a = []
    ci_4a_lookup: dict[tuple[str, str], tuple[float, float, float]] = {}
    for c_idx, c_lbl in list(enumerate(cat_labels)) + [(-1, 'Total rectified gain @ k=96 (sum over 4 quadrants)')]:
        pts, rps, sds = {}, {}, {}
        for m in model_names:
            G_m = stats_k[m][0]
            arr = (G_m.sum(axis=2) if c_idx == -1 else G_m[:, :, c_idx]).T  # (n_dom, n_seeds)
            pt, rp = boot_domain_seeds(arr, B=B_FAST, seed=401, counts=d_cnt, family=m)
            pts[m], rps[m], sds[m] = pt, rp, _seed_sd_from_matrix(arr)
            if c_idx >= 0:
                lo_v, hi_v = ci(rp)
                ci_4a_lookup[(m, c_lbl)] = (float(lo_v), float(hi_v), float(sds[m]))
        comps = [
            dict(
                name=m, point=pts[m], reps=rps[m], seed_sd=sds[m],
                internal_variant=('σ=0.5' in m or 'σ = 0.5' in m),
                notes=('Internal LoRA-scale variant of ESM-MSR.' if ('σ=0.5' in m or 'σ = 0.5' in m) else ''),
            )
            for m in model_names if m != 'ESM-MSR'
        ]
        n_clean_comps = sum(
            1 for c in comps
            if not c.get('internal_variant', False) and not c.get('excluded_overlap', False)
        )
        p_rows_4a += build_comparison_rows(
            benchmark='MegaScale_capped_test_singles_k96',
            subset_or_metric=c_lbl,
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR WT-view',
            msr_point=pts['ESM-MSR'],
            msr_reps=rps['ESM-MSR'],
            msr_seed_sd=sds['ESM-MSR'],
            comparators=comps,
            higher_is_better=True,
            n_units=n_dom,
            n_variants=n_muts,
            fwer_family=f'Figure4a_quadrant_{c_idx}_{n_clean_comps}_comparators',
        )

    p_4a_sum = MAIN_SRC / 'figure4_panel_a_summary_sourcedata.csv'
    if p_4a_sum.exists():
        df_4a = pd.read_csv(p_4a_sum)
        lo_4a, hi_4a, sd_4a = [], [], []
        for r in df_4a.itertuples():
            k4 = (str(r.model), str(r.category))
            if str(r.statistic) == 'gain' and k4 in ci_4a_lookup:
                lv, hv, sv = ci_4a_lookup[k4]
                lo_4a.append(lv)
                hi_4a.append(hv)
                sd_4a.append(sv)
            else:
                lo_4a.append(float(r.lo))
                hi_4a.append(float(r.hi))
                sd_4a.append(np.nan)
        df_4a['lo'] = lo_4a
        df_4a['hi'] = hi_4a
        df_4a['seed_sd'] = sd_4a
        df_4a['B'] = B_FAST
        atomic_to_csv(df_4a, p_4a_sum, index=False, float_format='%.6g')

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

    if not MAIN_ONLY:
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
    # Panel-aligned aliases matching Figure 4's distinct a-g subplot lettering (b/c MegaScale, d/e Domainome, f/g PGym Activity)
    _copy_as_sourcedata(mega_scr_csv, MAIN_SRC / 'figure4_panel_bc_megascale_screening_sourcedata.csv')
    _copy_as_sourcedata(dom_scr_csv, MAIN_SRC / 'figure4_panel_de_domainome_screening_sourcedata.csv')
    _copy_as_sourcedata(pg_scr_dir / 'screening_all_all_models.csv', MAIN_SRC / 'figure4_panel_f_pgym_all_screening_sourcedata.csv')
    _copy_as_sourcedata(pg_scr_dir / 'screening_enzymes_all_models.csv', MAIN_SRC / 'figure4_panel_g_pgym_enzymes_screening_sourcedata.csv')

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
                hits_arr = tabs[0].reindex(groups_common)['hits'].to_numpy(float)
                per_fam[fam] = (groups_common, mat_by_col, rand_by_col, hits_arr)

            if 'msr' not in per_fam:
                continue
            avail_fams = [f for f in fams_use if f in per_fam]
            for col_key, rand_key, met_label, higher_better in metrics_spec:
                avail_fams_by_met[met_label] = avail_fams
                common_g = sorted(set.intersection(*(set(per_fam[f][0]) for f in avail_fams)))
                idx_msr = [per_fam['msr'][0].index(g) for g in common_g]
                arr_msr_full = per_fam['msr'][1][col_key][idx_msr]
                valid_g_mask = np.isfinite(arr_msr_full).all(axis=1)
                if col_key == 'rec':
                    hits_msr = per_fam['msr'][3][idx_msr]
                    valid_g_mask &= (hits_msr > 0)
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

                seed_k = 450 + K
                d_cnt, _ = make_domain_seed_draws(n_u, B=B_FAST, seed=seed_k, seed_counts=(3,))
                pts, rps, sds = {}, {}, {}
                for f in avail_fams:
                    arr = fam_mats_u[f]
                    pt, rp = boot_domain_seeds(arr, B=B_FAST, seed=seed_k, counts=d_cnt, family=flab.get(f, f))
                    pts[f], rps[f], sds[f] = pt, rp, _seed_sd_from_matrix(arr)
                pt_rand, rp_rand = boot_domain_seeds(rand_u, B=B_FAST, counts=d_cnt, seed_weights=None)

                comps = [
                    dict(
                        name=flab.get(f, f), point=pts[f], reps=rps[f], seed_sd=sds[f],
                        excluded_overlap=(f in overlap_fams),
                        internal_variant=(f == 'msr05'),
                        notes=(
                            f'Documented training overlap ({flab.get(f, f)}); excluded from clean family.' if f in overlap_fams
                            else ('Internal LoRA-scale variant of ESM-MSR.' if f == 'msr05' else '')
                        ),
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
                    msr_seed_sd=sds['msr'],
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
                        seed_sd_msr=float(sds[f]) if np.isfinite(sds[f]) else np.nan,
                        seed_sd_comparator=np.nan,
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
                        p_one_sided_bonf=np.nan,
                        p_two_sided_bonf=np.nan,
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
            seed_c = 499 + len(p_rows_4bcd) % 100
            d_cnt_c, _ = make_domain_seed_draws(n_u_c, B=B_FAST, seed=seed_c, seed_counts=(3,))
            pts_avg: dict[str, float] = {}
            rps_avg: dict[str, np.ndarray] = {}
            sds_avg: dict[str, float] = {}
            for f in avail_fams:
                pt_list, rp_list, ps_list = [], [], []
                for K in k_avail:
                    u_ids_k, fmats_k, _ = curve_store[met_label][K]
                    idx_u = [u_ids_k.index(u) for u in common_u]
                    arr_k = fmats_k[f][idx_u]
                    pt_k, rp_k = boot_domain_seeds(arr_k, B=B_FAST, seed=seed_c, counts=d_cnt_c, family=flab.get(f, f))
                    pt_list.append(pt_k)
                    rp_list.append(rp_k)
                    with np.errstate(invalid='ignore'):
                        ps_list.append(np.nanmean(arr_k, axis=0))
                pts_avg[f] = float(np.mean(pt_list))
                rps_avg[f] = np.mean(np.vstack(rp_list), axis=0)
                sds_avg[f] = float(seed_sd(np.mean(np.vstack(ps_list), axis=0))) if len(ps_list[0]) > 1 else np.nan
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
                    name=flab.get(f, f), point=pts_avg[f], reps=rps_avg[f], seed_sd=sds_avg[f],
                    excluded_overlap=(f in overlap_fams),
                    internal_variant=(f == 'msr05'),
                    notes=f'7-budget curve mean across K={k_avail}.' + (
                        f' Documented training overlap ({flab.get(f, f)}).' if f in overlap_fams
                        else (' Internal LoRA-scale variant of ESM-MSR.' if f == 'msr05' else '')
                    ),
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
                msr_seed_sd=sds_avg['msr'],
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
                    seed_sd_msr=float(sds_avg[f]) if np.isfinite(sds_avg[f]) else np.nan,
                    seed_sd_comparator=np.nan,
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
                    p_one_sided_bonf=np.nan,
                    p_two_sided_bonf=np.nan,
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
        'domain_cluster_x_seed', fams_all, overlap_fams={'geoddg', 'esm3dg'},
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
Figure / Panel: Main-Text Figure 4, Panels b--g (Single-mutant screening performance across budgets K in {{1, 3, 5, 10, 20, 50, 100}} plus 7-budget curve-average summaries).

Metrics Tested:
  - Panels b--c (MegaScale capped test, 33 domains, singles excl. Cys):
      * hit_rate_gt_0.5: mean over all 33 domains of fraction of top-K picks with measured ddG > 0.5 kcal/mol (higher is better).
      * P_at_least_one_hit: fraction of the 32 hit-containing domains (excluding 2KVS) with >= 1 true hit in top K (higher is better).
  - Panels d--e (Held-out Domainome, 436 domains, singles):
      * hit_rate_gt_WT: mean over domains of fraction of top-K picks with abundance > wild type (higher is better).
      * P_at_least_one_hit: fraction of hit-containing domains (all 436) with >= 1 stabilizing hit in top K (higher is better).
  - Panels f--g (Held-out ProteinGym Activity, 38 all assays across 36 unique UniProt_IDs [Panel f] and 16 enzyme assays across
    16 unique UniProt_IDs [Panel g], singles):
      * harm_rate_lt_WT_minus_0.5SD: mean over unique UniProt_IDs (collapsing assays sharing a UniProt_ID before
        resampling, consistent with Figure 3b and Figure 3c) of fraction of top-K picks whose measured activity falls
        below WT - 0.5 assay SD (LOWER is better; delta_favoring_msr = harm_X - harm_ESM-MSR).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain/UniProt x training-seed bootstrap (B = {B_FAST:,}).
  At each budget K (and jointly across all 7 budgets for curve-average summaries), domains (Panels b--e) or
  collapsed UniProt_IDs (Panels f--g) are resampled identically across all models using shared multinomial weights,
  jointly with Multinomial(3, 1/3) seed weights for 3-seed retrained models.

Test Types & Hypotheses:
  - pairwise / curve_mean_pairwise: Individual paired tests of ESM-MSR WT-view vs each model X at each budget K
    and averaged across all 7 budgets (both one-sided and two-sided uncorrected p-values + auxiliary Holm-Bonferroni).
  - iut_beats_all_clean / curve_mean_iut: Berger (1982) Intersection-Union Test of ESM-MSR beating ALL clean
    comparators simultaneously (p_IUT = max_j p_j; zero multiplicity penalty).
  - vs_random / curve_mean_vs_random: Paired tests of every model X against exact per-protein/per-UniProt
    uniform random selection (H1: X > Random on Panels b--e; H1: harm_X < harm_Random on Panels f--g).
  (On Panels d--e [Domainome], GeoDDG-3D and ESM3ΔG are flagged for training overlap and excluded from clean Holm families; on Panels f--g [ProteinGym Activity], GeoDDG-3D is omitted due to GeoFitness DMS pretraining overlap and ESM3ΔG is flagged for PGym training overlap and excluded from clean Holm families.)

Key Assumptions & Limitations:
  - Domains (Panels b--e) and unique UniProt_IDs (Panels f--g) are treated as independent biological units.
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
        seed_s2 = 502 + len(p_rows_s2)
        d_cnt, _ = make_domain_seed_draws(len(common_d), B=B_FAST, seed=seed_s2, seed_counts=(3,))
        pts, rps, sds = {}, {}, {}
        for m in models_here:
            arr = vmap[m].reindex(common_d).to_numpy(float)
            pts[m], rps[m] = boot_domain_seeds(arr, B=B_FAST, seed=seed_s2, counts=d_cnt, family=m)
            sds[m] = _seed_sd_from_matrix(arr)
        comps = [dict(name=m, point=pts[m], reps=rps[m], seed_sd=sds[m]) for m in models_here if m != 'ESM-MSR']
        p_rows_s2 += build_comparison_rows(
            benchmark='MegaScale_capped_test',
            subset_or_metric=f'rectified_NDCG96_{sub_name}',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pts['ESM-MSR'],
            msr_reps=rps['ESM-MSR'],
            msr_seed_sd=sds['ESM-MSR'],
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
    d_cnt_s3, _ = make_domain_seed_draws(len(common_s3), B=B_FAST, seed=503, seed_counts=(3,))
    pt_s3, rp_s3, sd_s3 = {}, {}, {}
    for m_nm, _, _ in pairs_s3:
        for tag in ('singles_only', 'doubles_trained'):
            arr = v_s3[(m_nm, tag)].reindex(common_s3).to_numpy(float)
            pt_s3[(m_nm, tag)], rp_s3[(m_nm, tag)] = boot_domain_seeds(arr, B=B_FAST, seed=503, counts=d_cnt_s3, family=m_nm)
            sd_s3[(m_nm, tag)] = _seed_sd_from_matrix(arr)
    p_rows_s3 = []
    # ESM-MSR Dual-view vs other doubles-trained models on singles
    p_rows_s3 += build_comparison_rows(
        benchmark='MegaScale_capped_test_singles',
        subset_or_metric='doubles_trained_model_on_singles_spearman_rho',
        resampling_unit='domain_cluster_x_seed',
        msr_label='ESM-MSR Dual-view',
        msr_point=pt_s3[('ESM-MSR', 'doubles_trained')],
        msr_reps=rp_s3[('ESM-MSR', 'doubles_trained')],
        msr_seed_sd=sd_s3[('ESM-MSR', 'doubles_trained')],
        comparators=[
            dict(name=f'{m} (doubles-trained)', point=pt_s3[(m, 'doubles_trained')], reps=rp_s3[(m, 'doubles_trained')], seed_sd=sd_s3[(m, 'doubles_trained')])
            for m, _, _ in pairs_s3 if m != 'ESM-MSR'
        ],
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
            seed_sd_msr=float(sd_s3[(m_nm, 'singles_only')]) if np.isfinite(sd_s3[(m_nm, 'singles_only')]) else np.nan,
            seed_sd_comparator=float(sd_s3[(m_nm, 'doubles_trained')]) if np.isfinite(sd_s3[(m_nm, 'doubles_trained')]) else np.nan,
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
            p_one_sided_bonf=np.nan,
            p_two_sided_bonf=np.nan,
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
            d_cnt4, _ = make_domain_seed_draws(len(common_m4), B=B_FAST, seed=504, seed_counts=(3,))
            pt4, rp4, sd4 = {}, {}, {}
            for k, df_v in mask_map.items():
                arr = df_v.reindex(common_m4).to_numpy(float)
                pt4[k], rp4[k] = boot_domain_seeds(arr, B=B_FAST, seed=504, counts=d_cnt4, family=k)
                sd4[k] = _seed_sd_from_matrix(arr)
            comps4 = [dict(name=k, point=pt4[k], reps=rp4[k], seed_sd=sd4[k]) for k in mask_map if k != 'ESM-MSR (Unmasked)']
            p_rows_s4 = build_comparison_rows(
                benchmark='MegaScale_capped_test_doubles',
                subset_or_metric='masking_strategy_per_domain_spearman_rho',
                resampling_unit='domain_cluster_x_seed',
                msr_label='ESM-MSR (Unmasked)',
                msr_point=pt4['ESM-MSR (Unmasked)'],
                msr_reps=rp4['ESM-MSR (Unmasked)'],
                msr_seed_sd=sd4['ESM-MSR (Unmasked)'],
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

    export_supp_fig5()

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
        d_cnt, _ = make_domain_seed_draws(len(common_g), B=B_FAST, seed=507 + K, seed_counts=(3,))
        pts, rps, sds = {}, {}, {}
        for f in avail:
            idx_f = [per_fam[f][0].index(g) for g in common_g]
            arr = per_fam[f][1][idx_f]
            pts[f], rps[f] = boot_domain_seeds(arr, B=B_FAST, seed=507 + K, counts=d_cnt, family=flab.get(f, f))
            sds[f] = _seed_sd_from_matrix(arr)
        p_rows_s7 += build_comparison_rows(
            benchmark='MegaScale_capped_test_singles_nocys',
            subset_or_metric=f'rectified_gain_per_variant@K={K}',
            resampling_unit='domain_cluster_x_seed',
            msr_label=flab.get('msr', 'ESM-MSR WT-view'),
            msr_point=pts['msr'],
            msr_reps=rps['msr'],
            msr_seed_sd=sds['msr'],
            comparators=[dict(name=flab.get(f, f), point=pts[f], reps=rps[f], seed_sd=sds[f]) for f in avail if f != 'msr'],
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
        seed_rm = 601 if sub_name == 'all_doubles' else 602
        rng = np.random.default_rng(seed_rm)
        cl_w = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B_FAST).astype(float)  # (B, n_cl)

        pts_r, rps_r, sds_r = {}, {}, {}
        for lbl in main8:
            e2 = (model_dict[lbl]['raw_seeds'][:, m_sub] - y_epi[None, m_sub]) ** 2  # (ns, n_var)
            ns = e2.shape[0]
            per_seed_rm = np.sqrt(e2.mean(axis=1))
            pts_r[lbl] = float(np.mean(per_seed_rm))
            sds_r[lbl] = float(seed_sd(per_seed_rm)) if ns > 1 else np.nan
            # Aggregate sum(e2) and count per cluster -> O(B * n_cl) exact cluster bootstrap!
            cnt_cl = np.bincount(inv_cl, minlength=n_cl).astype(float)
            s_e2_cl = np.vstack([np.bincount(inv_cl, weights=e2[si], minlength=n_cl) for si in range(ns)])  # (ns, n_cl)
            denom = cl_w @ cnt_cl  # (B,)
            num = cl_w @ s_e2_cl.T  # (B, ns)
            rm_per_seed = np.sqrt(num / denom[:, None])  # (B, ns)
            if ns > 1:
                sw_lbl = seed_weights_for_family(lbl, ns, B_FAST, base_seed=seed_rm)
                rps_r[lbl] = np.sum(sw_lbl * rm_per_seed, axis=1)
            else:
                rps_r[lbl] = rm_per_seed[:, 0]

        p_rows_rmse += build_comparison_rows(
            benchmark='MegaScale_capped_test_epistasis_RMSE',
            subset_or_metric=sub_name,
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR',
            msr_point=pts_r['ESM-MSR'],
            msr_reps=rps_r['ESM-MSR'],
            msr_seed_sd=sds_r['ESM-MSR'],
            comparators=[dict(name=lbl, point=pts_r[lbl], reps=rps_r[lbl], seed_sd=sds_r[lbl]) for lbl in main8 if lbl != 'ESM-MSR'],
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
    for ds in EXT13 + ['domainome', TSU_CAPPED[1]]:
        fr_l = load_frame(ds)
        sp_l = fr_l.spine[fr_l.spine['use']]
        for cl_nm, L_val in sp_l.groupby('cluster')['seq_len'].mean().items():
            len_a_rows.append(dict(dataset=ds, label=LABEL[ds], cluster=cl_nm, seq_len=float(L_val)))
    atomic_to_csv(pd.DataFrame(len_a_rows), SUPP_SRC / '_sequence_length_panel_a_per_protein_sourcedata.csv', index=False, float_format='%.2f')


def export_seed_reproducibility_summary() -> None:
    """Summarize cross-seed SD vs. bootstrap sampling SE across all main-text benchmarks."""
    print('[9b/10] Exporting consolidated seed reproducibility summary (seed_sd vs. se_boot)...')
    rows: list[dict] = []
    # Collect per-(file, benchmark, subset, model) rows from all 10 main-text p-value CSVs
    main_csvs = sorted(MAIN_PVAL.glob('*_pvalues.csv'))
    seen: set[tuple[str, str, str, str]] = set()
    for p in main_csvs:
        df = pd.read_csv(p)
        if 'seed_sd_msr' not in df.columns or 'seed_sd_comparator' not in df.columns:
            continue
        pw = df[df['test_type'].isin(['pairwise', 'pairwise_sigma10', 'pairwise_sigma05', 'curve_mean_pairwise'])]
        for r in pw.itertuples(index=False):
            bench = str(r.benchmark)
            sub = str(r.subset_or_metric)
            unit = str(r.resampling_unit)
            n_u = int(r.n_units) if pd.notna(r.n_units) else np.nan
            se_diff = float(r.se_boot) if pd.notna(r.se_boot) else np.nan
            # Record ESM-MSR (or reference model)
            k_m = (p.name, bench, sub, str(r.msr_model))
            if k_m not in seen and pd.notna(r.seed_sd_msr):
                seen.add(k_m)
                sd_v = float(r.seed_sd_msr)
                rows.append(dict(
                    source_table=p.name,
                    benchmark=bench,
                    subset_or_metric=sub,
                    resampling_unit=unit,
                    n_units=n_u,
                    model=str(r.msr_model),
                    value=float(r.value_msr),
                    seed_sd=sd_v,
                    median_pairwise_se_boot=se_diff,
                    ratio_seed_sd_to_se_boot=(sd_v / se_diff) if (np.isfinite(se_diff) and se_diff > 0) else np.nan,
                ))
            # Record multi-seed comparators
            k_c = (p.name, bench, sub, str(r.comparator))
            if k_c not in seen and pd.notna(r.seed_sd_comparator):
                seen.add(k_c)
                sd_v = float(r.seed_sd_comparator)
                rows.append(dict(
                    source_table=p.name,
                    benchmark=bench,
                    subset_or_metric=sub,
                    resampling_unit=unit,
                    n_units=n_u,
                    model=str(r.comparator),
                    value=float(r.value_comparator),
                    seed_sd=sd_v,
                    median_pairwise_se_boot=se_diff,
                    ratio_seed_sd_to_se_boot=(sd_v / se_diff) if (np.isfinite(se_diff) and se_diff > 0) else np.nan,
                ))
    df_sr = pd.DataFrame(rows)
    if len(df_sr):
        # Compute median ratio per model for annotation summary
        med_lines = '\n'.join(
            f"  - {m:28s}: median seed_sd = {g['seed_sd'].median():.5f}, median pairwise se_boot = {g['median_pairwise_se_boot'].median():.5f}, "
            f"median ratio (seed_sd / se_boot) = {g['ratio_seed_sd_to_se_boot'].median():.3f} (n = {len(g)} benchmark-metric cells)"
            for m, g in df_sr.groupby('model')
        )
    else:
        med_lines = '  (no multi-seed entries found)'
    save_table_and_annotation(
        df_sr,
        SUPP_PVAL / 'seed_reproducibility_summary.csv',
        f"""Statistical Annotation: seed_reproducibility_summary.csv
======================================================
Purpose:
  Consolidated reproducibility audit contrasting cross-seed standard deviation (`seed_sd`, sample SD with ddof=1
  across independent training seeds / stochastic runs) against paired bootstrap uncertainty (`se_boot`, which
  incorporates both domain/protein/mutation sampling and independent per-architecture seed resampling) across all
  main-text benchmarks.

Summary Across Benchmarks:
{med_lines}

Interpretation:
  Across benchmarks, training-seed variance (`seed_sd`) is consistently much smaller than biological unit-sampling
  uncertainty (`se_boot`), demonstrating both high training reproducibility and why inference is anchored on
  protein/domain/cluster-level resampling rather than seed-only tests.
""",
    )


def export_supp_fig5() -> None:
    """Export Supplementary Figure 5 masking epistasis source data and paired p-values."""
    supp_dir = results_dir('supplementary_figs', create=False)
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
        ('line_rho', 'all_doubles'), ('line_rho_sub0', 'dG_add_gt0'),
        ('cell_mag_pooled', 'all_doubles'), ('cell_mag_pooled_sub0', 'dG_add_gt0'),
    ):
        if met not in metrics_mk:
            continue
        j_m = metrics_mk.index(met)
        pt_sub = T_mk[T_mk['metric'] == met].set_index('model')['value']
        sd_sub_mk = T_mk[T_mk['metric'] == met].set_index('model')['seed_sd'] if 'seed_sd' in T_mk.columns else pd.Series(dtype=float)
        comps = []
        for idx_c, raw_m in enumerate(models_mk):
            if idx_c == i_msr_mk or raw_m not in pt_sub.index:
                continue
            is_int = (raw_m == '−dG_add')
            comps.append(dict(name=raw_m, point=float(pt_sub[raw_m]), reps=reps_mk[:, idx_c, j_m], seed_sd=float(sd_sub_mk.get(raw_m, np.nan)), internal_variant=is_int))
        p_rows_s5 += build_comparison_rows(
            benchmark='MegaScale_epistasis_5level_masking_ablation',
            subset_or_metric=f'{met} ({regime})',
            resampling_unit='domain_cluster_x_seed',
            msr_label='ESM-MSR p0 (unmasked)',
            msr_point=float(pt_sub[p06.P0_EPI_NAME]),
            msr_reps=reps_mk[:, i_msr_mk, j_m],
            msr_seed_sd=float(sd_sub_mk.get(p06.P0_EPI_NAME, np.nan)),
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
Figure: Supplementary Figure 5 (ESM-MSR masking ablations across the 4-level domain-grouped epistasis hierarchy).

Statistical Test:
  Exact paired domain-cloning x training-seed bootstrap replicates (`fig5_epistasis_levels_masking_reps_test.npz`,
  B = {B_mk:,}, N = 13 domains); one-sided H1: ESM-MSR p0 (unmasked) > comparator;
  p = (1 + #{{b: delta^(b) <= 0}}) / (B + 1); Bonferroni-corrected across the m = 3 masking/control variants
  within each (level, regime) (`−dG_add` floor ceiling excluded from the masking family).
""",
    )


def main() -> int:
    global B_FAST, B_MGNIFY_POOLED, MAIN_ONLY
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', nargs='+', default=['fig1', 'fig2', 'fig3a', 'fig3bc', 'fig3d', 'fig4', 'supp', 'seed_summary'])
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates for all panels (use 10000 for final publication)')
    ap.add_argument('--main-only', action='store_true', help='Only write outputs under 00_main_text_figs/{source_data,pvalues} without modifying SI or megascale CSVs')
    args = ap.parse_args()
    B_FAST = int(args.B)
    B_MGNIFY_POOLED = int(args.B)
    MAIN_ONLY = bool(args.main_only)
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
    if 'supp_fig5' in st:
        export_supp_fig5()
    if 'supp' in st:
        export_supplementary()
    if 'seed_summary' in st or 'supp' in st:
        export_seed_reproducibility_summary()
    print('[10/10] Requested source data tables, p-value tables, and annotation files exported successfully!')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

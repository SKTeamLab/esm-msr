#!/usr/bin/env python3
"""Generate all canonical Supplementary Information LaTeX tables (Parts A--F).

Single-source conventions imported from ``analysis/scripts/_si_table_conventions.py``:
  - 6-group model hierarchy with italic sub-table headers and n=3 seeds
  - Standardized ESM-MSR & 4-row ESMC-MSR variant rules (no banned/published baselines)
  - Compact mean +/- SD typography (ddof=1), uniform B=1,000 paired bootstrap p-values
  - Strict missing-value taxonomy (---, n.e., n.d.) & uniform orange coverage badges
  - Centralized Part A Leakage Audit (incl. UniStab); zero Overlap columns downstream
  - Paired HR -> Canonical MegaScale tables; HR-only external tables + 1 comprehensive
    Canonical-split External Thermostability longtable covering all 15 sets.

Usage:
    CUDA_VISIBLE_DEVICES="" MSR_ROOT=/path/to/msr_root \\
        python analysis/scripts/build_si_latex_tables.py --B 1000
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

WT_SI = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('MSR_ROOT', WT_SI)).expanduser()

MAIN_PVAL = WT_SI / 'analysis/results/00_main_text_figs/pvalues'
MAIN_SRC = WT_SI / 'analysis/results/00_main_text_figs/source_data'
if not (MAIN_SRC / 'figure3_panel_c_proteingym_sigma_sourcedata.csv').exists():
    _fallback_src = ROOT / 'analysis/results/00_main_text_figs/source_data'
    if _fallback_src.is_dir():
        MAIN_SRC = _fallback_src
SUPP_PVAL = WT_SI / 'analysis/results/00_supplementary_figs/pvalues'
SUPP_SRC = WT_SI / 'analysis/results/00_supplementary_figs/source_data'
REF_DIR = WT_SI / 'analysis/reference'

OUT_DIR = WT_SI / 'analysis/results/00_supplementary_figs/tables'
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXTRA_CSV = OUT_DIR / '_extra_models_pvalues.csv'
TOBIT_CSV = OUT_DIR / '_tobit_linked_si_overrides.csv'
CORE_SD_CSV = OUT_DIR / '_core_models_seed_sds.csv'
PROVENANCE_JSON_PATH = REF_DIR / 'spec_provenance_table.json'

for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E  # noqa: E402
from esm_msr.preprocess_megascale import (  # noqa: E402
    MegaScaleDatasetPreprocessor,
    _drop_all_bounded_libraries,
    _fill_range_values,
    _tag_range_rows,
    is_fake_mutation,
    is_improper_mutation,
)
from esm_msr.val_stats import tobit_link  # noqa: E402
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis.data import load_frame  # noqa: E402
from msr_analysis.final_runs import ALWAYS_COMB_FAMS  # noqa: E402
from msr_analysis.heldout import excluded as heldout_excluded  # noqa: E402
from msr_analysis.paths import (  # noqa: E402
    ABLATION_RESULTS_DIR as ABL_DIR,
    PGYM_INPUTS_DIR,
    PGYM_REF_CSV,
    TASKS as TASKS_DIR,
    resolve_family_dir,
)
from msr_analysis.tobit import TOBIT  # noqa: E402
from scripts import _si_table_conventions as C  # noqa: E402
from scripts._si_esm3_loaders import (  # noqa: E402
    ESM3_SO_NAME,
    MSR_S0_NAME,
    load_mgnify_rocklin_pred,
    load_model_on_frame,
    load_pgym_per_assay,
)

B_REPORTED = 1000
CANONICAL_METRICS_NOTE = (
    r'Values report mean $\pm$ SD across independent training seeds '
    r'($n=3$ for transfer-learned models and published ThermoMPNN/-D ensemble; '
    r'published SPURS/-multi $n=1$; '
    r'$n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).'
)


def _b_tex(B: int) -> str:
    return f'{int(B):,}'.replace(',', '{,}')


def _fmt_p_cap(p: float | None, B: int = B_REPORTED, *, missing: str = C.MISSING_NA) -> str:
    eff_B = min(int(B), int(B_REPORTED)) if B else int(B_REPORTED)
    return C.fmt_p(p, eff_B, missing=missing)


def write_tex(filename: str, content: str) -> Path:
    p = OUT_DIR / filename
    p.write_text(content, encoding='utf-8')
    return p


def _fval(x: Any) -> float:
    if x is None:
        return np.nan
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _first_finite(row: dict[str, Any] | pd.Series, keys: tuple[str, ...]) -> float:
    for k in keys:
        if k in row:
            v = _fval(row[k])
            if math.isfinite(v):
                return v
    return np.nan


def _first_int(row: dict[str, Any] | pd.Series, keys: tuple[str, ...], default: int = 0) -> int:
    for k in keys:
        if k in row:
            v = _fval(row[k])
            if math.isfinite(v):
                return int(round(v))
    return default


def _is_multi_run_model(canon_key: str) -> bool:
    """True for transfer-learned models (Groups 1, 2, 5) or 3-rep baselines (ProteinMPNN, Rosetta)."""
    grp = C.model_group(canon_key)
    if grp in (1, 2, 5):
        return True
    return canon_key in ('ProteinMPNN', 'Rosetta')


def _is_transfer_model(canon_key: str) -> bool:
    return C.model_group(canon_key) in (1, 2, 5)


# --------------------------------------------------------------------------------------
# Unified Core Seed-SD & Extra Metrics Lookup (_core_models_seed_sds.csv)
# --------------------------------------------------------------------------------------
class CoreSDLookup:
    """Lookup helper over _core_models_seed_sds.csv for seed SDs, HR singles, Oracle & Picks%."""

    def __init__(self, csv_path: Path = CORE_SD_CSV) -> None:
        self.df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
        self._by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._picks_by_key: dict[tuple[str, str], float] = {}
        if len(self.df) == 0:
            return
        for _, r in self.df.iterrows():
            sec = str(r.get('section', '')).strip()
            bm = str(r.get('benchmark', '')).strip()
            sub = str(r.get('subset', r.get('subset_or_metric', r.get('metric', '')))).strip()
            mk = C.normalize_model_key(str(r.get('model', '')))
            if sec == 'property_picks_s6a':
                v = _fval(r.get('value'))
                if math.isfinite(v):
                    self._picks_by_key[(sub.lower(), mk)] = v
                continue
            rec = r.to_dict()
            self._by_key[(bm, sub, mk)] = rec
            self._by_key[(bm.lower(), sub.lower(), mk)] = rec
            # Also store multi-mutant aliases so Stage 2 / -D / -multi match cleanly
            for multi_flag in (False, True):
                mk_c = _canon_model(str(r.get('model', '')), multi=multi_flag)
                self._by_key.setdefault((bm, sub, mk_c), rec)
                self._by_key.setdefault((bm.lower(), sub.lower(), mk_c), rec)

    def get(self, benchmark: str, subset: str, model: str) -> dict[str, Any] | None:
        for mk in (model, C.normalize_model_key(model)):
            for k in ((benchmark, subset, mk), (benchmark.lower(), subset.lower(), mk)):
                if k in self._by_key:
                    return self._by_key[k]
        return None

    def get_picks_pct(self, subset: str, model: str) -> float:
        for mk in (model, C.normalize_model_key(model)):
            v = self._picks_by_key.get((subset.lower(), mk))
            if v is not None and math.isfinite(v):
                return v
        return np.nan

    def enrich_record(self, d: dict[str, Any], benchmark: str, subset: str, model: str) -> None:
        rec = self.get(benchmark, subset, model)
        if rec:
            if not math.isfinite(_fval(d.get('val_sd'))):
                d['val_sd'] = _first_finite(rec, ('value_sd', 'rho_sd', 'val_sd', 'seed_sd', 'sd'))
            if not math.isfinite(_fval(d.get('pearson_sd'))):
                d['pearson_sd'] = _first_finite(rec, ('pearson_r_sd', 'r_sd', 'pearson_sd'))
            if not math.isfinite(_fval(d.get('rmse_sd'))):
                d['rmse_sd'] = _first_finite(rec, ('rmse_sd',))
            if not d.get('n_seeds'):
                ns = _first_int(rec, ('n_seeds', 'n_reps'), 0)
                if ns > 0:
                    d['n_seeds'] = ns
            if not math.isfinite(_fval(d.get('p_epi_gt_add'))):
                d['p_epi_gt_add'] = _first_finite(rec, ('p_epi_gt_add_holm', 'p_epi_gt_add', 'p_one_sided_holm'))
        if not math.isfinite(_fval(d.get('picks_pct'))):
            pk = self.get_picks_pct(subset, model)
            if math.isfinite(pk):
                d['picks_pct'] = pk

    def subset_rows(self, benchmark: str, subset: str, section: str | None = None) -> pd.DataFrame:
        if len(self.df) == 0:
            return pd.DataFrame()
        sub_col = 'subset' if 'subset' in self.df.columns else ('subset_or_metric' if 'subset_or_metric' in self.df.columns else None)
        if sub_col is None or 'benchmark' not in self.df.columns:
            return pd.DataFrame()
        m = (
            (self.df['benchmark'].astype(str).str.lower() == benchmark.lower())
            & (self.df[sub_col].astype(str).str.lower() == subset.lower())
        )
        if section is not None and 'section' in self.df.columns:
            m = m & (self.df['section'].astype(str) == section)
        return self.df[m]


def _load_extra_df() -> pd.DataFrame:
    return pd.read_csv(EXTRA_CSV) if EXTRA_CSV.exists() else pd.DataFrame()


def _load_tobit_df() -> pd.DataFrame:
    return pd.read_csv(TOBIT_CSV) if TOBIT_CSV.exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------
# Unified Panel Extraction, Variant Normalization, Leak Flagging & Formatting
# --------------------------------------------------------------------------------------
_COMP_NORMALIZE_SPECIAL = {
    'Mutate Everything Stage 2': 'Mutate Everything',
    'Mutate Everything Stage 1': 'Mutate Everything',
    'MutateEverything Stage 2': 'Mutate Everything',
    'MutateEverything Stage 1': 'Mutate Everything',
    'ProteinMPNN One-shot': 'ProteinMPNN',
    'ProteinMPNN Two-shot': 'ProteinMPNN',
    'ESM3-small-open Masked singles': 'ESM3-small-open',
    'ESM3-small-open (Indep. masking)': 'ESM3-small-open',
    'ProSST WT-view': 'ProSST',
    'ProSST Dual-view': 'ProSST',
    'ESM-MSR σ = 0.5 WT-view': 'ESM-MSR σ=0.5',
    'ESM-MSR (WT-view)': 'ESM-MSR',
    'ESM-MSR WT-view': 'ESM-MSR',
    'ESM-MSR (σ=1)': 'ESM-MSR',
    'ESM-MSR (σ=1.0)': 'ESM-MSR',
    'ESM-MSR (Dual-view default)': 'ESM-MSR',
    'ESM-MSR (WT-only default)': 'ESM-MSR',
    'ESMC-MSR': 'ESMC-600M-MSR',
    'ESMC-MSR σ=0.5': 'ESMC-600M-MSR σ=0.5',
    'ESMC-MSR (WT-view)': 'ESMC-600M-MSR',
    'ESMC-600M-MSR (WT-view)': 'ESMC-600M-MSR',
    'ESMC-6B-MSR (WT-view)': 'ESMC-6B-MSR',
}


def _canon_model(raw: str, *, multi: bool = False, preserve_ssym_views: bool = False) -> str:
    s = str(raw).strip()
    if preserve_ssym_views:
        if s in ('ESM-MSR (Dual-view)', 'ESM-MSR'):
            return 'ESM-MSR'
        if s in ('ESM-MSR (WT-view)', 'ESM-MSR WT-view', 'ESM-MSR (WT-view only)'):
            return 'ESM-MSR (WT-view only)'
    if s in _COMP_NORMALIZE_SPECIAL:
        s = _COMP_NORMALIZE_SPECIAL[s]
    key = C.normalize_model_key(s)
    # Harmonize Stage 1/2, ThermoMPNN/-D, SPURS/-multi (incl. published) for singles vs multis
    if multi:
        if key in ('Mutate Everything', 'Mutate Everything (Stage 1)', 'Mutate Everything (Stage 2)'):
            return 'Mutate Everything (Stage 2)'
        if key in ('ThermoMPNN', 'ThermoMPNN-D'):
            return 'ThermoMPNN-D'
        if key in ('ThermoMPNN (published)', 'ThermoMPNN-D (published)'):
            return 'ThermoMPNN-D (published)'
        if key in ('SPURS', 'SPURS-multi'):
            return 'SPURS-multi'
        if key in ('SPURS (published)', 'SPURS-multi (published)'):
            return 'SPURS-multi (published)'
    else:
        if key in ('Mutate Everything (Stage 1)', 'Mutate Everything (Stage 2)'):
            return 'Mutate Everything'
        if key == 'ThermoMPNN-D':
            return 'ThermoMPNN'
        if key == 'ThermoMPNN-D (published)':
            return 'ThermoMPNN (published)'
        if key == 'SPURS-multi':
            return 'SPURS'
        if key == 'SPURS-multi (published)':
            return 'SPURS (published)'
    return key


def _make_panel_entry(
    model_key: str,
    *,
    val: float = np.nan,
    val_sd: float = np.nan,
    pearson: float = np.nan,
    pearson_sd: float = np.nan,
    rmse: float = np.nan,
    rmse_sd: float = np.nan,
    p: float = np.nan,
    ci95_lo: float = np.nan,
    ci95_hi: float = np.nan,
    B: int = B_REPORTED,
    n_seeds: int = 0,
    n_units: int = 0,
    n_variants: int = 0,
    ds_key: str = '',
    canonical_megascale: bool = False,
    wt_fallback: bool = False,
    p_epi_gt_add: float = np.nan,
    picks_pct: float = np.nan,
) -> dict[str, Any]:
    return {
        'model': model_key,
        'val': _fval(val),
        'val_sd': _fval(val_sd),
        'pearson': _fval(pearson),
        'pearson_sd': _fval(pearson_sd),
        'rmse': _fval(rmse),
        'rmse_sd': _fval(rmse_sd),
        'p': _fval(p),
        'ci95_lo': _fval(ci95_lo),
        'ci95_hi': _fval(ci95_hi),
        'B': int(B) if B else B_REPORTED,
        'n_seeds': int(n_seeds) if n_seeds else 0,
        'n_units': int(n_units) if n_units else 0,
        'n_variants': int(n_variants) if n_variants else 0,
        'leaked': C.is_leaked(model_key, ds_key, canonical_megascale=canonical_megascale) if ds_key else False,
        'wt_fallback': bool(wt_fallback),
        'p_epi_gt_add': _fval(p_epi_gt_add),
        'picks_pct': _fval(picks_pct),
    }


def _apply_tobit_overrides(
    panel: dict[str, dict[str, Any]],
    msr_name: str,
    tobit_df: pd.DataFrame | None,
    section: str,
    benchmark: str,
    subset: str,
    *,
    primary_val_is_rmse: bool = False,
    dataset_key: str = '',
    multi: bool = False,
    canonical_megascale: bool = False,
) -> None:
    if tobit_df is None or len(tobit_df) == 0:
        return
    sub = tobit_df[
        (tobit_df['section'] == section)
        & (tobit_df['benchmark'] == benchmark)
        & (tobit_df['subset'] == subset)
    ]
    if len(sub) == 0:
        return
    for _, r in sub.iterrows():
        raw_m = str(r['model'])
        if C.is_excluded_model(raw_m, allow_published_canonical=canonical_megascale):
            continue
        is_un = bool(r.get('is_unlinked', False))
        mk = 'ESM-MSR (unlinked)' if (is_un or raw_m == 'ESM-MSR (unlinked)') else _canon_model(raw_m, multi=multi)
        if mk == 'ESM-MSR':
            mk = msr_name
        v_val = _fval(r.get('value'))
        v_sd = _first_finite(r, ('value_sd', 'rho_sd', 'val_sd', 'seed_sd'))
        v_r = _fval(r.get('pearson_r'))
        v_rsd = _first_finite(r, ('pearson_r_sd', 'r_sd'))
        v_rm = v_val if primary_val_is_rmse else _fval(r.get('rmse'))
        v_rmsd = v_sd if primary_val_is_rmse else _first_finite(r, ('rmse_sd',))
        v_p = _fval(r.get('p_one_sided'))
        v_ci_lo = _fval(r.get('ci95_lo'))
        v_ci_hi = _fval(r.get('ci95_hi'))
        v_B = _first_int(r, ('B',), B_REPORTED)
        v_ns = _first_int(r, ('n_seeds',), 0)
        v_nu = _first_int(r, ('n_units',), 0)
        v_nv = _first_int(r, ('n_variants',), 0)
        v_fb = bool(r.get('wt_fallback', False)) if 'wt_fallback' in r and pd.notna(r.get('wt_fallback')) else False

        if mk not in panel:
            panel[mk] = _make_panel_entry(
                mk,
                val=v_val, val_sd=v_sd,
                pearson=v_r, pearson_sd=v_rsd,
                rmse=v_rm, rmse_sd=v_rmsd,
                p=np.nan if mk == msr_name else v_p,
                ci95_lo=np.nan if mk == msr_name else v_ci_lo,
                ci95_hi=np.nan if mk == msr_name else v_ci_hi,
                B=v_B, n_seeds=v_ns, n_units=v_nu, n_variants=v_nv,
                ds_key=dataset_key, canonical_megascale=canonical_megascale,
                wt_fallback=v_fb,
            )
            continue

        d = panel[mk]
        is_override_fam = (
            mk == msr_name
            or mk == 'ESM-MSR (unlinked)'
            or C.model_group(mk) in (1, 2, 3)
            or mk in ('UniStab', 'ESM-MSR (Tobit-linked)')
            or section in ('epistasis_s3b_mcc', 'ood_s5a_per_wt')
        )
        if is_override_fam:
            if math.isfinite(v_val):
                d['val'] = v_val
            if math.isfinite(v_sd):
                d['val_sd'] = v_sd
            if math.isfinite(v_r):
                d['pearson'] = v_r
            if math.isfinite(v_rsd):
                d['pearson_sd'] = v_rsd
            if math.isfinite(v_rm):
                d['rmse'] = v_rm
            if math.isfinite(v_rmsd):
                d['rmse_sd'] = v_rmsd
            if mk != msr_name and math.isfinite(v_p):
                d['p'] = v_p
                d['B'] = v_B
            if mk != msr_name and math.isfinite(v_ci_lo) and math.isfinite(v_ci_hi):
                d['ci95_lo'] = v_ci_lo
                d['ci95_hi'] = v_ci_hi
            if v_ns > 0:
                d['n_seeds'] = v_ns
            if v_fb:
                d['wt_fallback'] = True
        else:
            if math.isfinite(v_p):
                d['p'] = v_p
                d['B'] = v_B
            if math.isfinite(v_ci_lo) and math.isfinite(v_ci_hi):
                d['ci95_lo'] = v_ci_lo
                d['ci95_hi'] = v_ci_hi
            if math.isfinite(v_sd) and not math.isfinite(_fval(d.get('val_sd'))):
                d['val_sd'] = v_sd
            if math.isfinite(v_rsd) and not math.isfinite(_fval(d.get('pearson_sd'))):
                d['pearson_sd'] = v_rsd
            if math.isfinite(v_rmsd) and not math.isfinite(_fval(d.get('rmse_sd'))):
                d['rmse_sd'] = v_rmsd
            if v_ns > 0 and not d.get('n_seeds'):
                d['n_seeds'] = v_ns


def _extract_model_panel(
    df: pd.DataFrame,
    benchmark: str,
    metric: str,
    *,
    resampling_unit: str | None = None,
    primary_val_is_rmse: bool = False,
    dataset_key: str = '',
    multi: bool = False,
    canonical_megascale: bool = False,
    preserve_ssym_views: bool = False,
    extra_df: pd.DataFrame | None = None,
    extra_section: str | None = None,
    sd_lk: CoreSDLookup | None = None,
) -> tuple[dict[str, dict[str, Any]], str, int, int, int]:
    tt_want = 'curve_mean_pairwise' if metric.endswith('@mean_7_budgets') else 'pairwise'
    sub = df[(df['test_type'] == tt_want) & (df['benchmark'] == benchmark) & (df['subset_or_metric'] == metric)]
    if resampling_unit is not None and 'resampling_unit' in sub.columns:
        sub = sub[sub['resampling_unit'] == resampling_unit]
    if len(sub) == 0:
        raise ValueError(f'No pairwise rows for {benchmark} / {metric} / {resampling_unit}')
    r0 = sub.iloc[0]
    msr_name = _canon_model(str(r0['msr_model']), multi=multi, preserve_ssym_views=preserve_ssym_views)
    B = _first_int(r0, ('B',), B_REPORTED)
    n_units = _first_int(r0, ('n_units',), 0)
    n_var = _first_int(r0, ('n_variants',), 0)
    ds_key = dataset_key or benchmark

    out: dict[str, dict[str, Any]] = {}
    out[msr_name] = _make_panel_entry(
        msr_name,
        val=_fval(r0.get('value_msr')),
        val_sd=_first_finite(r0, ('seed_sd_msr', 'value_sd_msr')),
        pearson=_fval(r0.get('pearson_r_msr')),
        pearson_sd=_first_finite(r0, ('pearson_r_sd_msr',)),
        rmse=_fval(r0.get('value_msr')) if primary_val_is_rmse else _fval(r0.get('rmse_msr')),
        rmse_sd=_first_finite(r0, ('seed_sd_msr',)) if primary_val_is_rmse else _first_finite(r0, ('rmse_sd_msr',)),
        p=np.nan, B=B, n_seeds=3 if _is_transfer_model(msr_name) else 0,
        n_units=n_units, n_variants=n_var, ds_key=ds_key, canonical_megascale=canonical_megascale,
    )

    for _, row in sub.iterrows():
        raw_c = str(row['comparator'])
        if C.is_excluded_model(raw_c, allow_published_canonical=canonical_megascale):
            continue
        comp = _canon_model(raw_c, multi=multi, preserve_ssym_views=preserve_ssym_views)
        if comp == msr_name:
            continue
        out[comp] = _make_panel_entry(
            comp,
            val=_fval(row.get('value_comparator')),
            val_sd=_first_finite(row, ('seed_sd_comparator', 'value_sd_comparator')),
            pearson=_fval(row.get('pearson_r_comparator')),
            pearson_sd=_first_finite(row, ('pearson_r_sd_comparator',)),
            rmse=_fval(row.get('value_comparator')) if primary_val_is_rmse else _fval(row.get('rmse_comparator')),
            rmse_sd=_first_finite(row, ('seed_sd_comparator',)) if primary_val_is_rmse else _first_finite(row, ('rmse_sd_comparator',)),
            p=_fval(row.get('p_one_sided_uncorrected')),
            ci95_lo=_fval(row.get('ci95_lo')),
            ci95_hi=_fval(row.get('ci95_hi')),
            B=_first_int(row, ('B',), B),
            n_units=_first_int(row, ('n_units',), n_units),
            n_variants=_first_int(row, ('n_variants',), n_var),
            ds_key=ds_key, canonical_megascale=canonical_megascale,
        )

    # Merge additional models & corrected rows from _extra_models_pvalues.csv
    if extra_df is not None and len(extra_df) > 0 and extra_section is not None:
        esub = extra_df[
            (extra_df['section'] == extra_section)
            & (extra_df['benchmark'] == benchmark)
            & (extra_df['subset'] == metric)
        ]
        if extra_section == 'screening_s6b_extra' and 'ESM3-small-open' in set(esub['model'].astype(str)):
            out.pop('ESM3-small-open WT-view', None)
        for _, er in esub.iterrows():
            raw_m = str(er['model'])
            if C.is_excluded_model(raw_m, allow_published_canonical=canonical_megascale):
                continue
            m = _canon_model(raw_m, multi=multi, preserve_ssym_views=preserve_ssym_views)
            overwrite = (
                C.model_group(m) in (1, 2, 3)
                or m == 'UniStab'
                or (extra_section == 'thermostability' and m in ('Rosetta', 'GeoDDG-3D', 'Mutate Everything', 'Mutate Everything (Stage 2)'))
            )
            if m in out and not overwrite:
                # Still enrich SDs / n_seeds if present
                d = out[m]
                if not math.isfinite(_fval(d.get('val_sd'))):
                    d['val_sd'] = _first_finite(er, ('value_sd', 'rho_sd', 'seed_sd'))
                if not math.isfinite(_fval(d.get('pearson_sd'))):
                    d['pearson_sd'] = _first_finite(er, ('pearson_r_sd', 'r_sd'))
                if not math.isfinite(_fval(d.get('rmse_sd'))):
                    d['rmse_sd'] = _first_finite(er, ('rmse_sd',))
                if not d.get('n_seeds'):
                    d['n_seeds'] = _first_int(er, ('n_seeds',), 0)
                if not math.isfinite(_fval(d.get('ci95_lo'))) and math.isfinite(_fval(er.get('ci95_lo'))):
                    d['ci95_lo'] = _fval(er.get('ci95_lo'))
                    d['ci95_hi'] = _fval(er.get('ci95_hi'))
                continue
            v_val = _fval(er.get('value'))
            v_sd = _first_finite(er, ('value_sd', 'rho_sd', 'seed_sd'))
            out[m] = _make_panel_entry(
                m,
                val=v_val,
                val_sd=v_sd,
                pearson=_fval(er.get('pearson_r')),
                pearson_sd=_first_finite(er, ('pearson_r_sd', 'r_sd')),
                rmse=v_val if primary_val_is_rmse else _fval(er.get('rmse')),
                rmse_sd=v_sd if primary_val_is_rmse else _first_finite(er, ('rmse_sd',)),
                p=np.nan if m == msr_name else _fval(er.get('p_one_sided')),
                ci95_lo=np.nan if m == msr_name else _fval(er.get('ci95_lo')),
                ci95_hi=np.nan if m == msr_name else _fval(er.get('ci95_hi')),
                B=_first_int(er, ('B',), B),
                n_seeds=_first_int(er, ('n_seeds',), 0),
                n_units=_first_int(er, ('n_units',), n_units),
                n_variants=_first_int(er, ('n_variants',), n_var),
                ds_key=ds_key, canonical_megascale=canonical_megascale,
                wt_fallback=bool(er.get('wt_fallback', False)) if 'wt_fallback' in er and pd.notna(er.get('wt_fallback')) else False,
            )

    if sd_lk is not None:
        for m, d in out.items():
            sd_lk.enrich_record(d, benchmark, metric, m)
    return out, msr_name, n_units, n_var, B


def _load_extra_only_panel(
    extra_df: pd.DataFrame,
    section: str,
    benchmark: str,
    subset: str,
    *,
    dataset_key: str = '',
    multi: bool = False,
    canonical_megascale: bool = False,
    primary_val_is_rmse: bool = False,
    msr_ref: str = 'ESM-MSR',
    sd_lk: CoreSDLookup | None = None,
) -> tuple[dict[str, dict[str, Any]], str, int, int, int]:
    """Load a full panel when all models come from _extra_models_pvalues.csv / _canonical_*.csv."""
    sub = extra_df[
        (extra_df['section'] == section)
        & (extra_df['benchmark'] == benchmark)
        & (extra_df['subset'] == subset)
    ]
    if len(sub) == 0:
        return {}, msr_ref, 0, 0, B_REPORTED
    r0 = sub.iloc[0]
    B = _first_int(r0, ('B',), B_REPORTED)
    n_units = _first_int(r0, ('n_units',), 0)
    n_var = _first_int(r0, ('n_total_variants', 'n_variants'), 0)
    ds_key = dataset_key or benchmark
    out: dict[str, dict[str, Any]] = {}

    # Seed reference row if embedded via *_msr columns and not listed as its own row
    if 'value_msr' in sub.columns and pd.notna(r0.get('value_msr')):
        out[msr_ref] = _make_panel_entry(
            msr_ref,
            val=_fval(r0.get('value_msr')),
            val_sd=_first_finite(r0, ('value_sd_msr', 'seed_sd_msr')),
            pearson=_fval(r0.get('pearson_r_msr')),
            pearson_sd=_first_finite(r0, ('pearson_r_sd_msr',)),
            rmse=_fval(r0.get('value_msr')) if primary_val_is_rmse else _fval(r0.get('rmse_msr')),
            rmse_sd=_first_finite(r0, ('rmse_sd_msr',)),
            p=np.nan, B=B, n_seeds=3, n_units=n_units, n_variants=n_var,
            ds_key=ds_key, canonical_megascale=canonical_megascale,
        )

    for _, r in sub.iterrows():
        raw_m = str(r['model'])
        if C.is_excluded_model(raw_m, allow_published_canonical=canonical_megascale):
            continue
        is_un = bool(r.get('is_unlinked', False)) if 'is_unlinked' in r and pd.notna(r.get('is_unlinked')) else False
        mk = 'ESM-MSR (unlinked)' if (is_un or raw_m == 'ESM-MSR (unlinked)') else _canon_model(raw_m, multi=multi)
        v_val = _fval(r.get('value'))
        v_sd = _first_finite(r, ('value_sd', 'rho_sd', 'val_sd', 'seed_sd'))
        out[mk] = _make_panel_entry(
            mk,
            val=v_val,
            val_sd=v_sd,
            pearson=_fval(r.get('pearson_r')),
            pearson_sd=_first_finite(r, ('pearson_r_sd', 'r_sd')),
            rmse=v_val if primary_val_is_rmse else _fval(r.get('rmse')),
            rmse_sd=v_sd if primary_val_is_rmse else _first_finite(r, ('rmse_sd',)),
            p=np.nan if mk == msr_ref else _fval(r.get('p_one_sided')),
            ci95_lo=np.nan if mk == msr_ref else _fval(r.get('ci95_lo')),
            ci95_hi=np.nan if mk == msr_ref else _fval(r.get('ci95_hi')),
            B=_first_int(r, ('B',), B),
            n_seeds=_first_int(r, ('n_seeds',), 0),
            n_units=_first_int(r, ('n_units',), n_units),
            n_variants=_first_int(r, ('n_variants',), n_var),
            ds_key=ds_key, canonical_megascale=canonical_megascale,
            wt_fallback=bool(r.get('wt_fallback', False)) if 'wt_fallback' in r and pd.notna(r.get('wt_fallback')) else False,
            p_epi_gt_add=_first_finite(r, ('p_epi_gt_add_holm', 'p_epi_gt_add')),
            picks_pct=_first_finite(r, ('picks_pct', 'pct_picks')),
        )
    if sd_lk is not None:
        for m, d in out.items():
            sd_lk.enrich_record(d, benchmark, subset, m)
    return out, msr_ref, n_units, n_var, B


def _filter_sort_models(
    keys: set[str] | list[str],
    *,
    has_singles: bool = True,
    has_multis: bool = True,
    allow_unlinked: bool = False,
    is_epistasis: bool = False,
    allow_sigma0: bool = False,
    allow_published_canonical: bool = False,
    msr_first: str = 'ESM-MSR',
) -> list[str]:
    filt = C.filter_esm_msr_variants(
        keys,
        has_singles=has_singles,
        has_multis=has_multis,
        allow_unlinked=allow_unlinked,
        is_epistasis=is_epistasis,
        allow_sigma0=allow_sigma0,
        allow_published_canonical=allow_published_canonical,
    )
    return C.sort_models_canonical(filt, msr_first=msr_first)


def _best_clean(
    panel: dict[str, dict[str, Any]],
    models: list[str],
    field: str,
    *,
    higher_is_better: bool = True,
    decimals: int = 3,
    exclude_models: set[str] | tuple[str, ...] = (),
) -> set[str]:
    rows = [panel[m] for m in models if m in panel]
    excl_mask = [r['model'] in exclude_models for r in rows]
    idxs = C.bold_best_clean(
        rows, field, higher_is_better=higher_is_better, decimals=decimals,
        leaked_key='leaked', model_key='model', exclude_mask=excl_mask,
    )
    return {rows[i]['model'] for i in idxs}


def _model_cell(
    m: str,
    d: dict[str, Any] | None,
    *,
    ds_key: str = '',
    canonical_megascale: bool = False,
    force_badge: tuple[int, int] | None = None,
) -> str:
    leaked = d['leaked'] if d is not None else (C.is_leaked(m, ds_key, canonical_megascale=canonical_megascale) if ds_key else False)
    ns = int(d.get('n_seeds', 0) or 0) if d is not None else 0
    badge = force_badge
    if badge is None and _is_transfer_model(m) and not C.is_published_canonical_comparator(m) and 0 < ns < 3:
        badge = (ns, 3)
    wt_fb = bool(d.get('wt_fallback', False)) if d is not None else False
    return C.standardize_model_name(m, leaked=leaked, cov_badge=badge, wt_fallback_note=wt_fb)


def _fmt_metric_cell(
    val: float | None,
    sd: float | None = None,
    *,
    digits: int = 3,
    bold: bool = False,
    cov_k: int = 0,
    cov_n: int = 0,
    missing: str = C.MISSING_NA,
    signed: bool = False,
    extra_suffix: str = '',
) -> str:
    s = C.fmt_val_sd(val, sd, digits=digits, bold=bold, compact=True, signed=signed, suffix=extra_suffix, missing=missing)
    if s != missing and cov_k > 0 and cov_n > 0 and cov_k < cov_n:
        s += C.fmt_cov_badge(cov_k, cov_n)
    return s


def _has_6b_partial(models: list[str], panels: list[dict[str, dict[str, Any]]], canonical: bool = False) -> bool:
    for m in models:
        if m.startswith('ESMC-6B-MSR'):
            for pan in panels:
                d = pan.get(m)
                if d and 0 < int(d.get('n_seeds', 0) or 0) < 3:
                    return True
    return False


# ======================================================================================
# PART A: DATASET SUMMARIES, COMPARATOR PROVENANCE & LEAKAGE AUDIT
# ======================================================================================
def _resolve_existing_path(env_var: str, candidates: tuple[Path, ...], desc: str) -> Path:
    env_v = os.environ.get(env_var)
    if env_v:
        p = Path(env_v).expanduser()
        if p.exists():
            return p
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f'Missing {desc}; set {env_var} or place file in one of: {[str(c) for c in candidates]}'
    )


def _fmt_seq_len_stats(lengths: Any) -> str:
    arr = np.asarray([int(x) for x in lengths if x is not None and math.isfinite(float(x))], dtype=float)
    if len(arr) == 0:
        return C.MISSING_NA
    med = float(np.median(arr))
    lo, hi = int(np.min(arr)), int(np.max(arr))
    med_s = f'{med:,.1f}' if (med % 1.0) != 0.0 else f'{int(round(med)):,}'
    return f'{med_s} ({lo:,}--{hi:,})'


def _strip_pdb_code(name: Any) -> str:
    return re.sub(r'\.pdb$', '', str(name).strip()).replace('|', '_')


def _is_natural_megascale_domain(code_wt: str) -> bool:
    """Natural PDB or stabilized v2 PDB construct vs. de novo design/hallucination."""
    s = _strip_pdb_code(code_wt)
    return bool(re.match(r'^[0-9][A-Za-z0-9]{3}$', s)) or s.startswith('v2')


def build_table_s0_dataset_summary() -> Path:
    """Tables T1 (tab:si_dataset_summary) & T2 (tab:si_megascale_origin_composition),
    computed live directly from the raw/preprocessed datasets and split files on disk."""
    # --- 1. Live MegaScale (HR & Canonical) counts from Tsuboyama Dataset2+3 + split pickles ---
    tsu_csv = _resolve_existing_path(
        'MSR_TSUBOYAMA_CSV',
        (
            WT_SI / 'data/tsuboyama/Tsuboyama2023_Dataset2_Dataset3_20230416.csv',
            Path(os.environ.get('MSR_DATA_DIR', WT_SI / 'data')).expanduser() / 'tsuboyama/Tsuboyama2023_Dataset2_Dataset3_20230416.csv',
            ROOT / 'data/tsuboyama/Tsuboyama2023_Dataset2_Dataset3_20230416.csv',
        ),
        'Tsuboyama MegaScale Dataset2+3 CSV',
    )
    with open(WT_SI / 'data/splits_oct06_capped.pkl', 'rb') as fh:
        hr_splits = pickle.load(fh)
    with open(WT_SI / 'data/mega_splits.pkl', 'rb') as fh:
        mega_splits = pickle.load(fh)

    raw_tsu = pd.read_csv(
        tsu_csv,
        usecols=['aa_seq', 'mut_type', 'WT_name', 'dG_ML', 'ddG_ML'],
        low_memory=False,
    )
    dG_wt = MegaScaleDatasetPreprocessor._wt_dG_by_code(raw_tsu)
    wt_seqs = MegaScaleDatasetPreprocessor._wt_seq_by_code_wt(raw_tsu)

    df_ms = _tag_range_rows(raw_tsu, admit=True)
    df_ms['dG_ML'] = pd.to_numeric(df_ms['dG_ML'], errors='coerce')
    df_ms['ddG_ML'] = pd.to_numeric(df_ms['ddG_ML'], errors='coerce')
    df_ms = _fill_range_values(df_ms, dG_wt)
    df_ms = df_ms.loc[df_ms['ddG_ML'].notna()].copy()
    mt_s = df_ms['mut_type'].astype(str)
    df_ms = df_ms.loc[~mt_s.str.contains('wt') & ~mt_s.str.contains('ins') & ~mt_s.str.contains('del')].copy()
    df_ms = df_ms.loc[df_ms['WT_name'] != '1UBQ.pdb_L43A'].copy()
    df_ms['mut_structure'] = df_ms['WT_name'].apply(lambda x: x.split('.pdb_')[1] if '.pdb_' in x else None)
    df_ms['code_wt'] = df_ms['WT_name'].apply(lambda x: x.split('.pdb')[0]).str.replace('|', '_', regex=False)
    df_ms['code'] = df_ms.apply(
        lambda r: f"{r['code_wt']}_{r['mut_structure']}" if pd.notnull(r['mut_structure']) else r['code_wt'],
        axis=1,
    ).str.replace('|', '_', regex=False)
    df_ms['uid'] = df_ms['code'].astype(str) + '_' + df_ms['mut_type'].astype(str)
    df_ms = _drop_all_bounded_libraries(df_ms)
    df_ms = df_ms.loc[~df_ms['mut_structure'].fillna('').str.startswith('pross')]
    df_ms = df_ms.loc[~df_ms['mut_type'].apply(is_fake_mutation)]
    df_ms = df_ms.loc[~df_ms['uid'].apply(is_improper_mutation)].copy()

    # Pre-collapse measurements vs. deduplicated unique (code, mut_type) mutations (uncensored preferred)
    df_ms_pre = df_ms
    df_ms_u = (
        df_ms_pre.assign(_abs_cens=df_ms_pre['cens'].abs())
        .sort_values('_abs_cens', kind='stable')
        .drop_duplicates(['code', 'mut_type'], keep='first')
        .drop(columns=['_abs_cens'])
        .copy()
    )
    df_ms_u['n_mut'] = df_ms_u['mut_type'].astype(str).str.count(':') + 1
    df_ms_u['is_nat'] = df_ms_u['code_wt'].map(_is_natural_megascale_domain)

    all_mega_codes = set(df_ms_u['code_wt'].unique())
    hr_tr = {_strip_pdb_code(x) for x in hr_splits['train']} & all_mega_codes
    hr_va = {_strip_pdb_code(x) for x in hr_splits['val']} & all_mega_codes
    hr_te = {_strip_pdb_code(x) for x in hr_splits['test']} & all_mega_codes
    hr_ex_codes = all_mega_codes - (hr_tr | hr_va | hr_te)

    can_tr = {_strip_pdb_code(x) for x in mega_splits['train']} & all_mega_codes
    can_va = {_strip_pdb_code(x) for x in mega_splits['val']} & all_mega_codes
    can_te = {_strip_pdb_code(x) for x in mega_splits['test']} & all_mega_codes
    can_un_codes = all_mega_codes - (can_tr | can_va | can_te)

    def _mega_split_stats(
        label: str,
        codes: set[str],
        *,
        keep_cens: bool,
        is_excluded: bool = False,
        name_mark: str = '',
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        sub_pre = df_ms_pre[df_ms_pre['code_wt'].isin(codes)]
        sub_u = df_ms_u[df_ms_u['code_wt'].isin(codes)]
        u_str = len(codes)
        ex_str = u_str if is_excluded else 0
        n_tot = int(len(sub_pre))
        u_mut = int(len(sub_u))
        n_cens = int((sub_u['cens'] != 0).sum())
        unc = sub_u[sub_u['cens'] == 0]
        if is_excluded:
            ex_mut, r_s, r_d, r_ho = u_mut, 0, 0, 0
            origin_u = sub_u
        elif keep_cens:
            ex_mut = 0
            r_s = int((sub_u['n_mut'] == 1).sum())
            r_d = int((sub_u['n_mut'] == 2).sum())
            r_ho = int((sub_u['n_mut'] >= 3).sum())
            origin_u = sub_u
        else:
            ex_mut = n_cens
            r_s = int((unc['n_mut'] == 1).sum())
            r_d = int((unc['n_mut'] == 2).sum())
            r_ho = int((unc['n_mut'] >= 3).sum())
            origin_u = unc

        lens = [len(wt_seqs[c]) for c in codes if c in wt_seqs]
        seq_len_str = _fmt_seq_len_stats(lens)
        d_nat = sum(1 for c in codes if _is_natural_megascale_domain(c))
        d_dn = u_str - d_nat
        m_nat = int(origin_u['is_nat'].sum())
        m_dn = int(len(origin_u) - m_nat)
        unc_nat_pct = 100.0 * float(unc['is_nat'].mean()) if len(unc) else 0.0
        dbl_nat = int((origin_u['is_nat'] & (origin_u['n_mut'] == 2)).sum())
        dbl_dn = int(((~origin_u['is_nat']) & (origin_u['n_mut'] == 2)).sum())

        t1_row = (label, u_str, ex_str, n_tot, u_mut, ex_mut, r_s, r_d, r_ho, '', name_mark, seq_len_str)
        meta = dict(
            d_nat=d_nat, d_dn=d_dn, m_nat=m_nat, m_dn=m_dn,
            n_cens=n_cens, n_unc=int(len(unc)), unc_nat_pct=unc_nat_pct,
            dbl_nat=dbl_nat, dbl_dn=dbl_dn,
        )
        return t1_row, meta

    r_hr_tr, m_hr_tr = _mega_split_stats('MegaScale (HR) -- Train', hr_tr, keep_cens=True, name_mark=r'$^\dagger$')
    r_hr_va, m_hr_va = _mega_split_stats('MegaScale (HR) -- Validation', hr_va, keep_cens=False)
    r_hr_te, m_hr_te = _mega_split_stats('MegaScale (HR) -- Test', hr_te, keep_cens=False)
    r_hr_ex, m_hr_ex = _mega_split_stats('MegaScale (HR) -- Excluded', hr_ex_codes, keep_cens=True, is_excluded=True)

    r_can_tr, m_can_tr = _mega_split_stats('MegaScale (Canonical) -- Train', can_tr, keep_cens=True, name_mark=r'$^\dagger$')
    r_can_va, m_can_va = _mega_split_stats('MegaScale (Canonical) -- Validation', can_va, keep_cens=False)
    r_can_te, m_can_te = _mega_split_stats('MegaScale (Canonical) -- Test', can_te, keep_cens=False)
    _, m_can_un = _mega_split_stats('MegaScale (Canonical) -- Unassigned', can_un_codes, keep_cens=True, is_excluded=True)

    # --- 2. Live External 15 thermostability counts from data/preprocessed/*_mapped.csv ---
    ext_specs = [
        ('K2369', 'k2369_mapped.csv', ''),
        ('K3822', 'k3822_mapped.csv', ''),
        ('M1261', 'm1261_mapped.csv', ''),
        ('M1261C (curated)', 'm1261c_mapped.csv', ''),
        ('PTMUL', 'ptmul_mapped.csv', ''),
        ('PTMULC (curated)', 'ptmulc_mapped.csv', ''),
        ('PTMUL-D', 'ptmuld_mapped.csv', ''),
        ('Q3421', 'q3421_mapped.csv', ''),
        ('S461', 's461_mapped.csv', ''),
        ('S571', 's571_mapped.csv', ''),
        ('S669', 's669_mapped.csv', ''),
        ('S783', 's783_mapped.csv', ''),
        ('S2648', 's2648_mapped.csv', ''),
        ('S8754', 's8754_mapped.csv', ''),
        ('Ssym', 'ssym_mapped.csv', r'$^\P$'),
    ]
    ext_block: list[tuple[Any, ...]] = []
    ssym_n_str, ssym_n_wt, ssym_mpp_wt = 0, 0, 0.0
    for disp_lbl, fn, mpp_sfx in ext_specs:
        df_e = pd.read_csv(WT_SI / 'data/preprocessed' / fn, low_memory=False)
        df_e['_skey'] = df_e['code'].astype(str) + '_' + df_e['chain'].astype(str)
        u_str = int(df_e['_skey'].nunique())
        n_tot = int(len(df_e))
        u_df = df_e.drop_duplicates(['code', 'chain', 'mut_type'])
        u_mut = int(len(u_df))
        nm = u_df['mut_type'].astype(str).str.count(':') + 1
        r_s, r_d, r_ho = int((nm == 1).sum()), int((nm == 2).sum()), int((nm >= 3).sum())
        lens_e = df_e.groupby('_skey')['wt_seq'].first().astype(str).str.len()
        ext_block.append((disp_lbl, u_str, 0, n_tot, u_mut, 0, r_s, r_d, r_ho, mpp_sfx, '', _fmt_seq_len_stats(lens_e)))
        if disp_lbl == 'Ssym':
            ssym_n_str = u_str
            ssym_n_wt = int(df_e['wt_code'].nunique())
            ssym_mpp_wt = float(u_mut) / float(ssym_n_wt)

    # --- 3. Live Held-Out OOD counts (Domainome, ProteinGym, MGnify, Rocklin) ---
    # 3a. Domainome
    dom_path = _resolve_existing_path(
        'MSR_DOMAINOME_CSV',
        (
            TASKS_DIR / 'domainome.csv.gz',
            ROOT / 'baselines/public/_tasks/domainome.csv.gz',
            WT_SI / 'data/domainome1/domainome.csv.gz',
        ),
        'Domainome task CSV',
    )
    dom_raw = pd.read_csv(dom_path, usecols=['group', 'mut_type', 'ref_seq', 'truth'], low_memory=False)
    dom_f = dom_raw[np.isfinite(pd.to_numeric(dom_raw['truth'], errors='coerce'))].copy()
    bad_dom = heldout_excluded('domainome')
    dom_f['_excl'] = dom_f['group'].astype(str).isin(bad_dom)
    dom_u = dom_f.drop_duplicates(['group', 'mut_type'])
    dom_ret_u = dom_u[~dom_u['_excl']]
    dom_u_str = int(dom_f['group'].nunique())
    dom_ex_str = int(dom_f.loc[dom_f['_excl'], 'group'].nunique())
    dom_ret_str = dom_u_str - dom_ex_str
    dom_ret_rows = int((~dom_f['_excl']).sum())
    dom_nm = dom_ret_u['mut_type'].astype(str).str.count(':') + 1
    dom_lens = dom_f[~dom_f['_excl']].groupby('group')['ref_seq'].first().astype(str).str.len()
    row_dom = (
        'Domainome (held-out)',
        dom_u_str, dom_ex_str, int(len(dom_f)), int(len(dom_u)), int(dom_u['_excl'].sum()),
        int((dom_nm == 1).sum()), int((dom_nm == 2).sum()), int((dom_nm >= 3).sum()),
        '', '', _fmt_seq_len_stats(dom_lens),
    )

    # 3b. ProteinGym
    pg_ref = pd.read_csv(PGYM_REF_CSV)
    bad_pg = heldout_excluded('proteingym')
    pg_ref['_excl'] = pg_ref['DMS_id'].astype(str).isin(bad_pg)
    pg_chunks: list[pd.DataFrame] = []
    pg_ret_lens: list[int] = []
    for _, r_pg in pg_ref.iterrows():
        dms_id = str(r_pg['DMS_id'])
        is_ex = bool(r_pg['_excl'])
        p_task = TASKS_DIR / f'pg_{dms_id}.csv.gz'
        if p_task.exists():
            d_pg = pd.read_csv(p_task, usecols=['mut_type', 'ref_seq'], low_memory=False)
            mt_col = d_pg['mut_type'].astype(str)
            seq_len_i = len(str(d_pg['ref_seq'].iloc[0]))
        else:
            d_pg = pd.read_csv(PGYM_INPUTS_DIR / f'{dms_id}.csv', usecols=['mutant'], low_memory=False)
            mt_col = d_pg['mutant'].astype(str)
            seq_len_i = len(str(r_pg['target_seq']))
        if not is_ex:
            pg_ret_lens.append(seq_len_i)
        pg_chunks.append(pd.DataFrame({
            'pdb_file': str(r_pg['pdb_file']),
            'mut_type': mt_col,
            'excl': is_ex,
        }))
    pg_all = pd.concat(pg_chunks, ignore_index=True)
    pg_u_str = int(pg_ref['pdb_file'].nunique())
    pg_ret_str = int(pg_ref.loc[~pg_ref['_excl'], 'pdb_file'].nunique())
    pg_ex_str = pg_u_str - pg_ret_str
    pg_tot_assays = int(len(pg_ref))
    pg_ret_assays = int((~pg_ref['_excl']).sum())
    pg_n_tot = int(len(pg_all))
    pg_u_mut = int(len(pg_all.drop_duplicates(['pdb_file', 'mut_type'])))
    pg_ret_rows_df = pg_all[~pg_all['excl']]
    pg_ret_rows = int(len(pg_ret_rows_df))
    pg_ret_u = pg_ret_rows_df.drop_duplicates(['pdb_file', 'mut_type'])
    pg_ex_mut = pg_u_mut - int(len(pg_ret_u))
    pg_nm = pg_ret_u['mut_type'].astype(str).str.count(':') + 1
    row_pg = (
        'ProteinGym (held-out)',
        pg_u_str, pg_ex_str, pg_n_tot, pg_u_mut, pg_ex_mut,
        int((pg_nm == 1).sum()), int((pg_nm == 2).sum()), int((pg_nm >= 3).sum()),
        '', r'$^\ddagger$', _fmt_seq_len_stats(pg_ret_lens),
    )

    # 3c. MGnify & Rocklin de novo
    mgn_path = _resolve_existing_path(
        'MSR_MGNIFY_TABLE',
        (
            WT_SI / 'data/mgnify/mgnify_mapped.csv',
            ROOT / 'repo/data/mgnify/mgnify_mapped.csv',
            ROOT / 'data/mgnify/mgnify_mapped.csv',
        ),
        'MGnify/Rocklin mapped CSV',
    )
    mgn_df = pd.read_csv(
        mgn_path,
        usecols=['source', 'code_wt', 'n_mut', 'wt_seq', 'ddG', 'cens', 'n_replicates'],
        low_memory=False,
    )

    def _mgn_source_rows(src_key: str, bad_ids: set[str], all_lbl: str, ge10_lbl: str) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        s = mgn_df[mgn_df['source'] == src_key]
        u_str = int(s['code_wt'].nunique())
        n_tot = int(s['n_replicates'].sum())
        u_mut = int(len(s))
        is_ret = (
            (~s['code_wt'].astype(str).isin(bad_ids))
            & (s['cens'].astype(str) == 'default')
            & np.isfinite(pd.to_numeric(s['ddG'], errors='coerce'))
        )
        ret = s[is_ret]
        ret_str = int(ret['code_wt'].nunique())
        ex_str = u_str - ret_str
        ret_mut = int(len(ret))
        ex_mut = u_mut - ret_mut
        nm = ret['n_mut'].astype(int)
        lens_all = ret.groupby('code_wt')['wt_seq'].first().astype(str).str.len()
        row_all = (
            all_lbl, u_str, ex_str, n_tot, u_mut, ex_mut,
            int((nm == 1).sum()), int((nm == 2).sum()), int((nm >= 3).sum()),
            '', '', _fmt_seq_len_stats(lens_all),
        )
        cnt = ret.groupby('code_wt').size()
        ge10_wts = set(cnt[cnt >= 10].index)
        ret10 = ret[ret['code_wt'].isin(ge10_wts)]
        ret10_str = int(len(ge10_wts))
        ret10_mut = int(len(ret10))
        nm10 = ret10['n_mut'].astype(int)
        lens10 = ret10.groupby('code_wt')['wt_seq'].first().astype(str).str.len()
        row_ge10 = (
            ge10_lbl, ret_str, ret_str - ret10_str, ret_mut, ret_mut, ret_mut - ret10_mut,
            int((nm10 == 1).sum()), int((nm10 == 2).sum()), int((nm10 >= 3).sum()),
            '', r'$^\S$', _fmt_seq_len_stats(lens10),
        )
        return row_all, row_ge10

    row_mg_all, row_mg_ge10 = _mgn_source_rows(
        'mgnify', heldout_excluded('mgnify'),
        'MGnify (all held-out)', r'MGnify ($\ge 10$ per WT)',
    )
    row_rk_all, row_rk_ge10 = _mgn_source_rows(
        'rocklin_denovo', heldout_excluded('rocklin_denovo'),
        r'Rocklin \textit{de novo} (all held-out)', r'Rocklin \textit{de novo} ($\ge 10$ per WT)',
    )

    blocks = [
        [r_hr_tr, r_hr_va, r_hr_te, r_hr_ex],
        [r_can_tr, r_can_va, r_can_te],
        ext_block,
        [row_dom, row_pg, row_mg_all, row_mg_ge10, row_rk_all, row_rk_ge10],
    ]

    assert sum(r[1] for r in blocks[0]) == len(all_mega_codes)
    assert sum(r[3] for r in blocks[0]) == len(df_ms_pre)
    assert sum(r[4] for r in blocks[0]) == len(df_ms_u)

    body_lines: list[str] = []
    for b_idx, block in enumerate(blocks):
        if b_idx > 0:
            body_lines.append(r'\midrule')
        for name, u_str, ex_str, n_tot, u_mut, ex_mut, r_s, r_d, r_ho, mpp_sfx, name_mark, seq_len in block:
            ret_str = u_str - ex_str
            ret_mut = u_mut - ex_mut
            assert ret_str >= 0 and ret_mut >= 0
            assert n_tot >= u_mut
            assert r_s + r_d + r_ho == ret_mut, f'{name}: {r_s}+{r_d}+{r_ho} != {ret_mut}'
            if ret_str == 0:
                s_str, dbl_str, mpp = '---', '---', '---'
            else:
                s_str = f'{r_s:,}'
                dbl_str = f'{r_d:,} ({r_ho:,})' if r_ho > 0 else f'{r_d:,}'
                mpp = f'{ret_mut / ret_str:,.2f}{mpp_sfx}'
            body_lines.append(
                f'{name}{name_mark} & {u_str:,} & {ex_str:,} & {n_tot:,} & {u_mut:,} & {ex_mut:,} & {s_str} & {dbl_str} & {mpp} & {seq_len} \\\\'
            )

    cap_t1 = (
        r"Pre-exclusion counts (Unique Structures, Excluded Structures, Total Measurements, deduplicated Unique Mutations, Excluded Mutations) and Retained (Held-Out) counts "
        r"partitioned into Singles and Doubles (parenthesized order $\ge 3$), alongside Mutations per Protein and wild-type sequence length median (min--max, residues). "
        rf"HR MegaScale partitions all {len(all_mega_codes):,} Tsuboyama parent structures ({len(hr_tr)}/{len(hr_va)}/{len(hr_te)} train/val/test; {len(hr_ex_codes)} external homologs/bridges excluded); "
        rf"Canonical MegaScale (\texttt{{mega\_splits}}) uses {len(can_tr)}/{len(can_va)}/{len(can_te)} ({len(can_un_codes)} unassigned). "
        rf"$^\dagger$MegaScale Train retains range-censored variants for Tobit training ({m_hr_tr['n_cens']:,} HR; {m_can_tr['n_cens']:,} Canonical), whereas Val/Test evaluate uncensored rows ({m_hr_te['n_unc']:,} HR; {m_can_te['n_unc']:,} Canonical). "
        r"External thermostability sets count distinct PDB chains (all replicate rows scored); M1261C and PTMULC remove erroneous/sign-inverted entries (Table~\ref{tab:si_ptmulc_m1261c_curation}). "
        rf"$^\P$Ssym has {ssym_n_str:,} mutant/WT structures across {ssym_n_wt:,} wild-type proteins ({ssym_mpp_wt:.2f} muts/WT). "
        rf"Held-out OOD sets apply the 4-part sequence+structure filter against HR Train (Table~\ref{{tab:si_leakage_audit_main}}): Domainome retains {dom_ret_str:,} domains ({dom_ret_rows:,} rows); "
        rf"$^\ddagger$ProteinGym retains {pg_ret_str:,} structures ({pg_ret_assays:,}/{pg_tot_assays:,} assays; {pg_ret_rows:,} assay-variant rows); "
        r"$^\S$MGnify ($\ge 10$) and Rocklin ($\ge 10$) subset the all-held-out rows to wild-type scaffolds with $\ge 10$ uncensored variants for per-WT scoring."
    )
    tex_t1 = C.render_table(
        caption_title='Summary of Training, Validation, and Test Datasets',
        caption_body=cap_t1,
        label='tab:si_dataset_summary',
        col_spec='@{}lrrrrrrrrr@{}',
        header_lines=[
            r'{} & \multicolumn{5}{c}{Full Dataset \& Exclusions} & \multicolumn{4}{c}{Retained (Held-Out) Data} \\',
            r'\cmidrule(lr){2-6} \cmidrule(lr){7-10}',
            r'Dataset & Uniq.\ Struct. & Excl.\ Struct. & Total Meas. & Uniq.\ Mut. & Excl.\ Mut. & Singles & Doubles ($\ge 3$) & Mut./Prot. & Seq.\ Len.\ Med.\ (Range) \\',
        ],
        body_rows=body_lines,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3.5pt',
    )

    # T2: Natural vs. de novo composition (100% derived live from df_ms_u / splits)
    def _origin_row(label: str, d_nat: int, d_dn: int, m_nat: int, m_dn: int, bold: bool = False, italic: bool = False) -> str:
        d_tot, m_tot = d_nat + d_dn, m_nat + m_dn
        cells = [
            label, f'{d_tot:,}',
            f'{d_nat:,} ({100.0 * d_nat / d_tot:.1f}\\%)',
            f'{d_dn:,} ({100.0 * d_dn / d_tot:.1f}\\%)',
            f'{m_tot:,}',
            f'{m_nat:,} ({100.0 * m_nat / m_tot:.1f}\\%)',
            f'{m_dn:,} ({100.0 * m_dn / m_tot:.1f}\\%)',
        ]
        if bold:
            cells = [f'\\textbf{{{c}}}' for c in cells]
        elif italic:
            cells = [f'\\textit{{{c}}}' for c in cells]
        return ' & '.join(cells) + r' \\'

    hr_rows = [
        (r'Homology-Restricted -- Train$^\dagger$', m_hr_tr['d_nat'], m_hr_tr['d_dn'], m_hr_tr['m_nat'], m_hr_tr['m_dn']),
        ('Homology-Restricted -- Validation', m_hr_va['d_nat'], m_hr_va['d_dn'], m_hr_va['m_nat'], m_hr_va['m_dn']),
        ('Homology-Restricted -- Test', m_hr_te['d_nat'], m_hr_te['d_dn'], m_hr_te['m_nat'], m_hr_te['m_dn']),
    ]
    hr_ex = (r'Homology-Restricted -- Excluded$^\ddagger$', m_hr_ex['d_nat'], m_hr_ex['d_dn'], m_hr_ex['m_nat'], m_hr_ex['m_dn'])
    fs_rows = [
        (r'Canonical MegaScale -- Train$^\dagger$', m_can_tr['d_nat'], m_can_tr['d_dn'], m_can_tr['m_nat'], m_can_tr['m_dn']),
        ('Canonical MegaScale -- Validation', m_can_va['d_nat'], m_can_va['d_dn'], m_can_va['m_nat'], m_can_va['m_dn']),
        ('Canonical MegaScale -- Test', m_can_te['d_nat'], m_can_te['d_dn'], m_can_te['m_nat'], m_can_te['m_dn']),
    ]
    fs_un = (r'Canonical MegaScale -- Unassigned$^\ddagger$', m_can_un['d_nat'], m_can_un['d_dn'], m_can_un['m_nat'], m_can_un['m_dn'])

    origin_body: list[str] = []
    for row in hr_rows:
        origin_body.append(_origin_row(*row))
    origin_body.append(_origin_row(
        'Homology-Restricted -- Total (Train+Val+Test)',
        sum(r[1] for r in hr_rows), sum(r[2] for r in hr_rows),
        sum(r[3] for r in hr_rows), sum(r[4] for r in hr_rows), bold=True,
    ))
    origin_body.append(_origin_row(*hr_ex, italic=True))
    origin_body.append(r'\midrule')
    for row in fs_rows:
        origin_body.append(_origin_row(*row))
    origin_body.append(_origin_row(
        'Canonical MegaScale -- Total (Train+Val+Test)',
        sum(r[1] for r in fs_rows), sum(r[2] for r in fs_rows),
        sum(r[3] for r in fs_rows), sum(r[4] for r in fs_rows), bold=True,
    ))
    origin_body.append(_origin_row(*fs_un, italic=True))

    n_all_nat = sum(1 for c in all_mega_codes if _is_natural_megascale_domain(c))
    n_all_dn = len(all_mega_codes) - n_all_nat
    hr_tr_dn_dom_pct = 100.0 * m_hr_tr['d_dn'] / (m_hr_tr['d_nat'] + m_hr_tr['d_dn'])
    hr_tr_nat_mut_pct = 100.0 * m_hr_tr['m_nat'] / (m_hr_tr['m_nat'] + m_hr_tr['m_dn'])
    hr_tr_dbl_tot = m_hr_tr['dbl_nat'] + m_hr_tr['dbl_dn']
    hr_tr_dbl_nat_pct = 100.0 * m_hr_tr['dbl_nat'] / hr_tr_dbl_tot if hr_tr_dbl_tot else 0.0

    cap_t2 = (
        rf"Partition of all {len(all_mega_codes):,} MegaScale parent wild-type domains ({n_all_nat:,} natural PDB/v2 constructs, {n_all_dn:,} \textit{{de novo}} designs/hallucinations) and retained unique mutations across Homology-Restricted and Canonical (\texttt{{mega\_splits}}) splits. "
        rf"External homology quarantine removes predominantly natural domains ({m_hr_ex['d_nat']:,} natural vs.\ {m_hr_ex['d_dn']:,} \textit{{de novo}}), leaving HR Train {hr_tr_dn_dom_pct:.1f}\% \textit{{de novo}} by domain count but {hr_tr_nat_mut_pct:.1f}\% natural by mutation count "
        rf"(natural domains carry {hr_tr_dbl_nat_pct:.1f}\% of training doubles: {m_hr_tr['dbl_nat']:,} vs.\ {m_hr_tr['dbl_dn']:,}). "
        rf"$^\dagger$Train retains range-censored variants for Tobit likelihood training (uncensored HR Train: {m_hr_tr['unc_nat_pct']:.1f}\% natural; Canonical Train: {m_can_tr['unc_nat_pct']:.1f}\% natural), whereas Validation and Test count uncensored evaluation rows (Table~\ref{{tab:si_dataset_summary}}). "
        r"$^\ddagger$Excluded and Unassigned report all unique mutations prior to censoring."
    )
    tex_t2 = C.render_table(
        caption_title=r'Natural vs.\ \textit{De Novo} Composition of MegaScale Splits',
        caption_body=cap_t2,
        label='tab:si_megascale_origin_composition',
        col_spec='@{}lrrrrrr@{}',
        header_lines=[r'Split & Domains & Natural Domains & \textit{De Novo} Domains & Retained Mutations & Natural Mutations & \textit{De Novo} Mutations \\'],
        body_rows=origin_body,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='4.5pt',
    )
    return write_tex('table_S0_dataset_summary.tex', tex_t1 + '\n' + tex_t2)


def build_table_s0b_model_parameter_counts() -> Path:
    """Table T3 (tab:si_model_parameter_counts): Unified Comparator Provenance, Training Data,
    Checkpoint Status, and Audited Parameter Counts across all 6 model groups (6 columns, no Evidence col,
    split by singles-only vs. multi-mutant heads/stages where applicable)."""
    if not PROVENANCE_JSON_PATH.exists():
        raise FileNotFoundError(f'Missing provenance JSON: {PROVENANCE_JSON_PATH}')
    spec = json.loads(PROVENANCE_JSON_PATH.read_text(encoding='utf-8'))

    def _fmt_param(val: Any, disp_override: Any = None, pct: str | None = None) -> str:
        if disp_override:
            return C.tex_escape(str(disp_override))
        if val is None:
            return C.MISSING_ND
        iv = int(val)
        if iv == 0:
            return '0'
        s = f'{iv:,}'
        if pct and pct not in ('0.00%', '---', 'n.d.'):
            pct_clean = pct.replace(' (', '; ').replace(')', '') if '(' in pct else pct
            return f'{s} ({C.tex_escape(pct_clean)})'
        return s

    def _fmt_prov_text(raw_s: str, *, allow_break_id: bool = False) -> str:
        # Preserve inline math spans ($...$) verbatim while escaping prose spans outside math
        parts = re.split(r'(\$[^$]+\$)', raw_s)
        out: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                out.append(part)
                continue
            t = C.tex_escape(part)
            t = t.replace(' — ', ' --- ')
            t = re.sub(r'(?<![_\\])\bddG\b', r'$\\Delta\\Delta G$', t)
            if allow_break_id:
                t = re.sub(r'(\\_)', r'\1\\allowbreak{}', t)
                t = re.sub(r'(epoch=|pcc=)', r'\1\\allowbreak{}', t)
            out.append(t)
        return ''.join(out)

    n_cols = 6
    body_rows: list[str] = []
    prev_grp: int | None = None
    for entry in spec['models']:
        grp = int(entry['group_id'])
        if grp != prev_grp:
            if prev_grp is not None:
                body_rows.append(r'\midrule')
            body_rows.append(C.format_group_header(grp, n_cols, longtable_nobreak=True))
            prev_grp = grp

        mod_tex = entry['model'] if ('$' in entry['model'] or '\\' in entry['model']) else C.tex_escape(entry['model'])
        bb_tex = _fmt_prov_text(entry['backbone'], allow_break_id=True)
        ad_raw = entry.get('adaptation_mechanism', '')
        bb_ad_tex = f'{bb_tex}; {_fmt_prov_text(ad_raw, allow_break_id=True)}' if ad_raw else bb_tex
        st_tex = _fmt_prov_text(entry['checkpoint_status'], allow_break_id=True)
        td_tex = _fmt_prov_text(entry['training_data'], allow_break_id=False)

        tr_p = entry.get('trainable_params')
        tr_pct = entry.get('trainable_pct')
        if entry.get('model') == 'Rosetta (cartesian_ddg)':
            tr_tex = '21 (cal.)'
        elif tr_p is None:
            tr_tex = C.MISSING_ND
        elif int(tr_p) == 0:
            tr_tex = '0 (0\\%)'
        else:
            tr_tex = _fmt_param(tr_p, pct=tr_pct)
        tot_tex = _fmt_param(entry.get('total_params'), disp_override=entry.get('total_params_display'))

        cells = [
            rf'\raggedright {mod_tex}',
            rf'\raggedright {bb_ad_tex}',
            rf'\raggedright {st_tex}',
            rf'\raggedright {td_tex}',
            tr_tex,
            tot_tex,
        ]
        body_rows.append(' & '.join(cells) + r' \tabularnewline')

    cap_t3 = (
        r"Comparator provenance, backbone and adaptation architecture, checkpoint status (trained/retrained by us vs.\ released checkpoint or closed web server), "
        r"training/calibration data inventory, and checkpoint-verified trainable and total parameter counts across all six model groups "
        r"(split into singles-only vs.\ multi-mutant heads or stages where applicable; excludes non-parameter buffers except ESM3\textquotesingle{}s 1,052,672 frozen VQ-VAE codebook buffers included in the 1,432,904,644 ESM3-small-open base [1,401,735,748 core $+$ 30,116,224 VQ-VAE params $+$ 1,052,672 codebook buffers; Supplementary Note~2]; \texttt{n.d.} = undisclosed closed weights). "
        r"MegaScale-retrained models train three independent seeds evaluated individually. "
        r"$^\dagger$ESM-MSR and ESMC-MSR deploy the WT head on singles and Dual-view ($0.5\,\mathrm{WT}+0.5\,\mathrm{MT}$ over the shared frozen backbone) on multi-mutants; "
        r"combined Dual-view trainable / total params: ESM-MSR 18,663,556 (1.29\%) / 1,451,568,200; ESM-MSR-small 4,147,460 (0.29\%) / 1,437,052,104; "
        r"ESMC-600M-MSR 10,514,308 (1.80\%) / 585,551,300; ESMC-6B-MSR 52,117,636 (0.81\%) / 6,404,122,820. "
        r"$^\ddagger$Mutate Everything fine-tunes AF2 \texttt{finetuning\_ptm\_2} end-to-end (92.64M trunk + 1.71M heads); Stage~1 leaves \texttt{multi\_decoder} (66,945) unsupervised (94.28M active) and Stage~2 supervises all 94.35M. "
        r"$^\S$ThermoMPNN-D multi-mutant composite combines single (323,093) and epistatic (116,225) heads over frozen ProteinMPNN (439,318 trainable, 20.92\% / 2,099,803 total); Canonical SI tables additionally show the released 3-member ThermoMPNN(-D) ensemble alongside our retrains. "
        r"$^\P$Retrained SPURS trains the ESM-2 L30 adapter (5.58M) + MPNN encoder + MLP (\texttt{legacy\_esm\_forward=false}); SPURS-multi adds 1.58M multi-head params. Canonical SI tables additionally show the released $n=1$ SPURS(-multi) checkpoint (frozen ESM-2 L30 adapter, \texttt{legacy\_esm\_forward=true}). "
        r"$^\diamond$UniStab instantiates 35.62M trainable params (1.00\%) over 3.53B frozen ESMFold~v1, but only 27.51M (0.77\%) carry AdamW states and all 432 \texttt{lora\_B} tensors are 0. "
        r"$^\parallel$ESM3$\Delta G$ is a 3-checkpoint LoRA ensemble (4.14M trainable/ckpt). "
        r"$^\#$IFUM trains a 453,412-param head over frozen ProtT5-XL + ESM-IF1 (ESMFold mode adds 3.53B per variant)."
    )

    tex_t3 = C.render_longtable(
        caption_title='Comparator Provenance, Training Data, Checkpoint Status, and Audited Parameter Counts',
        caption_body=cap_t3,
        label='tab:si_model_parameter_counts',
        col_spec=r'@{}p{3.9cm}p{5.4cm}p{2.9cm}p{7.0cm}rr@{}',
        header_lines=[
            r'Model & Backbone \& Adaptation & Status & Training / Calibration Data & Trainable (\%) & Total Params \tabularnewline',
        ],
        body_rows=body_rows,
        ncols=n_cols,
        fontsize=r'\footnotesize',
        tabcolsep='4pt',
    )
    tex_t3 = tex_t3.replace(r'\footnotesize', r'\footnotesize' + '\n' + r'\setlength{\LTcapwidth}{\textwidth}' + '\n' + r'\renewcommand{\arraystretch}{1.04}', 1)
    return write_tex('table_S0b_model_parameter_counts.tex', tex_t3)


def build_table_s7_leakage_audit_summary() -> Path:
    """Tables T4 (tab:si_leakage_code_definitions), T5 (tab:si_leakage_audit_main, w/ UniStab),
    and T6 (tab:si_leakage_audit_supp), placed immediately after Dataset Summaries & Provenance."""
    lam = pd.read_csv(REF_DIR / 'leak_audit_matrix.csv')
    ros_p = REF_DIR / 'leak_audit_rosetta.csv'
    ros = pd.read_csv(ros_p) if ros_p.exists() else pd.DataFrame()

    inv_ds_code: dict[tuple[str, str], str] = {}
    for _, r in lam.iterrows():
        inv = str(r['inventory']).strip()
        ds = str(r['dataset']).strip()
        code = '' if pd.isna(r['code']) else str(r['code']).strip()
        if code in ('–', '-', 'nan', ''):
            code = '---'
        inv_ds_code[(inv, ds)] = code

    canon_p = SUPP_SRC / '_canonical_megascale_leak_audit.csv'
    if canon_p.exists():
        cam = pd.read_csv(canon_p)
        for _, r in cam.iterrows():
            inv = str(r['inventory']).strip()
            ds = str(r['dataset']).strip()
            code = '' if pd.isna(r['code']) else str(r['code']).strip()
            if code in ('–', '-', 'nan', ''):
                code = '---'
            inv_ds_code.setdefault((inv, ds), code)

    # Ensure Rosetta V fractions are populated even if leak_audit_matrix was not yet merged
    for _, r in ros.iterrows():
        ds = 'PG avg' if str(r['dataset']) == 'proteingym' else str(r['dataset'])
        if ('rosetta_beta_nov16', ds) not in inv_ds_code or inv_ds_code[('rosetta_beta_nov16', ds)] in ('---', 'n.a.'):
            f = float(r['frac_tuned'])
            if f >= 0.01:
                rc = f'V.{round(f * 100):02d}'
            elif f >= 0.001:
                rc = f'V.{round(f * 1000):03d}'
            elif f > 0.0:
                rc = 'V<.001'
            else:
                rc = '---'
            inv_ds_code[('rosetta_beta_nov16', ds)] = rc

    def _get_code(inv: str, ds_keys: tuple[str, ...], fallback: str = 'n.a.') -> str:
        for k in ds_keys:
            if (inv, k) in inv_ds_code:
                return inv_ds_code[(inv, k)]
        return fallback

    # T4: Code definitions FIRST
    code_rows = [
        (r'\textbf{M}\newline Identical variant in training',
         r'Same protein family and identical mutation set (construct-aligned and reverse structures); verified row-by-row.',
         r'Rank~2\newline Excludes bold ($\ge 0.5\%$)'),
        (r'\textbf{M?}\newline Mutation-level ceiling',
         r'Test row matches a public Dataset2 variant of a training domain (IFUM), where per-row filters are undisclosed.',
         r'Rank~2\newline Excludes bold ($\ge 0.5\%$)'),
        (r'\textbf{m}\newline Constituent single mutation',
         r'Every constituent single mutation of a multi-mutant row appears in training for the same protein, not the pair.',
         r'Rank~3\newline Excludes bold ($\ge 0.5\%$)'),
        (r'\textbf{P}\newline Same protein in training',
         r'$\ge 95\%$ identity over $\ge 90\%$ shorter-sequence coverage ($\text{len\_ratio}\ge 0.80$) or MMseqs2 $\ge 90\%$ identity over $\ge 50\%$ of test protein.',
         r'Rank~4\newline Excludes bold ($\ge 0.5\%$)'),
        (r'\textbf{H}\newline Strong homolog in training',
         r'MMseqs2 $E \le 10^{-3}$ over $\ge 50\%$ of test protein; on Domainome, ProteinGym, MGnify, and Rocklin, also BLOSUM62 local identity $> 0.40$, Foldseek $E \le 10^{-3}$, or $\mathrm{TM}_{\max} > 0.70$.',
         r'Rank~5\newline Excludes bold ($\ge 0.5\%$)'),
        (r'\textbf{h}\newline Weak / twilight homolog',
         r'MMseqs2 $E \le 10^{-2}$ or $\ge 30\%$ identity over $\ge 30\%$ of test protein; or Foldseek $E \le 10^{-2}$ over $\ge 30\%$.',
         r'Rank~6\newline Retains bold'),
        (r'\textbf{D}\newline Documented derivation',
         r'Training set is documented in the original publication as derived from the benchmark (e.g.\ S2450/S9028 from S2648).',
         r'Fallback flag\newline Excludes bold'),
        (r'\textbf{V}\newline Validation / calibration set',
         r'Rows used for checkpoint selection (validation) or global parameter calibration (Rosetta \texttt{beta\_nov16}: Kellogg-2011 / Rocklin-2017).',
         r'Rank~7\newline Retains bold'),
        (r'\textbf{V?}\newline Val / test block ceiling',
         r"Rows belonging to IFUM's merged 86-domain validation/test block (exact validation vs.\ test split unpublished).",
         r'Rank~7\newline Retains bold'),
        (r'\textbf{\#}\newline Test equals training set',
         r"Benchmark is identical to or sourced from the model's training set (e.g.\ GeoDDG-3D on S8754; ESM3$\Delta G$ on MGnify).",
         r'Rank~1 (always wins)\newline Not a test result'),
        (r'\textbf{---}\newline No supervised overlap',
         r'Zero benchmark rows trigger any overlap class (M/m/P/H/h/V/D/\#) under the row-level and homology audit.',
         r'Clean\newline Retains bold'),
        (r'\textbf{n.a.}\newline Not audited / evaluated',
         r'Model was not evaluated on this benchmark or no separate row-level leakage audit was run on this subset.',
         r'---'),
    ]
    cap_codes = (
        r"Exact criteria, precedence, and clean-bolding rules for every overlap code in Tables~\ref{tab:si_leakage_audit_main}--\ref{tab:si_leakage_audit_supp}. "
        r"Fraction suffixes denote the proportion of audited benchmark rows in each mutually exclusive highest-precedence class (e.g.\ M.50 = 50\%, M1 = 100\%, $<$.001 = $<0.1\%$ with $\ge 1$ row). "
        r"Across all downstream comparison tables, any model--dataset pair with summed M/M?/m/P/H overlap $\ge 0.5\%$, documented derivation (D), or test=train (\#) is marked $^*$ and excluded from clean bolding, "
        r"whereas weak homology (h) and validation/calibration flags (V, V?) remain eligible. See Table~\ref{tab:si_model_parameter_counts} for training inventories and model provenance."
    )
    code_body = [rf'\raggedright {cm} & \raggedright {crit} & \raggedright {prec} \tabularnewline' for cm, crit, prec in code_rows]
    tex_codes = C.render_table(
        caption_title='Leakage Audit Code Definitions and Clean-Bolding Rules',
        caption_body=cap_codes,
        label='tab:si_leakage_code_definitions',
        col_spec=r'@{}p{4.6cm}p{9.0cm}p{4.0cm}@{}',
        header_lines=[r'Code / Meaning & Audit Criterion & Precedence / Bolding \tabularnewline'],
        body_rows=code_body,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='4pt',
    )

    invs_main = [
        ('esm_msr_capped', 'HR Retrains'),
        ('esm_msr_mega', 'Canonical Retrains'),
        ('unistab', 'UniStab'),
        ('rosetta_beta_nov16', 'Rosetta'),
        ('geoddg_s8754', 'GeoDDG-3D'),
        ('esm3dg_mgnify', r'ESM3$\Delta G$'),
    ]
    invs_supp = [
        ('esmtherm', 'ESMtherm'),
        ('ifum', 'IFUM'),
        ('ddgemb_s2450', 'DDGemb'),
        ('ddmut', 'DDMut'),
    ]

    # Rows reconciled with Table S0 (note: MegaScale val/test show uncensored scored n matching T1,
    # while audit spans full split CSV including range-censored rows)
    row_blocks = [
        [
            ('MegaScale (HR) -- Val ($n$=34,957 scored)', ('tsu_capped_val',), {}),
            ('MegaScale (HR) -- Test ($n$=48,740 scored)', ('tsu_capped_test',), {}),
            ('MegaScale (Canonical) -- Val ($n$=37,610 scored)', ('tsuboyama_mega_val',), {}),
            ('MegaScale (Canonical) -- Test ($n$=49,048 scored)', ('tsuboyama_mega_test',), {}),
        ],
        [
            ('K2369 ($n$=2,369)', ('k2369',), {}),
            ('K3822 ($n$=3,822)', ('k3822',), {}),
            ('M1261 ($n$=1,261)', ('m1261',), {}),
            ('M1261C ($n$=982)', ('m1261c', 'm1261'), {}),
            ('PTMUL ($n$=914)', ('ptmul',), {}),
            ('PTMULC ($n$=904)', ('ptmulc', 'ptmul'), {}),
            ('PTMUL-D ($n$=536)', ('ptmuld',), {}),
            ('Q3421 ($n$=3,421)', ('q3421',), {}),
            ('S461 ($n$=461)', ('s461',), {}),
            ('S571 ($n$=571)', ('s571',), {}),
            ('S669 ($n$=669)', ('s669',), {}),
            ('S783 ($n$=783)', ('s783',), {}),
            ('S2648 ($n$=2,648)', ('s2648',), {}),
            ('S8754 ($n$=8,754)', ('s8754',), {}),
            ('Ssym ($n$=684)', ('ssym',), {}),
        ],
        [
            ('Domainome (all 522; $n$=536,145)', ('domainome',), {}),
            (r'Domainome (held-out 436; $n$=451,569)$^\dagger$', ('domainome_hr_heldout', 'domainome_low_id'), {}),
            ('ProteinGym (all 217; $n$=2,465,767)', ('PG avg', 'proteingym'), {
                'geoddg_s8754': r'P (74 DMS)$^\ddagger$',
            }),
            (r'ProteinGym (held-out 176; $n$=2,367,688)$^\dagger$', ('proteingym_hr_heldout',), {
                'esm_msr_capped': _get_code('esm_msr_capped', ('proteingym_hr_heldout',), '---'),
                'rosetta_beta_nov16': r'V$\le$.002',
                'geoddg_s8754': r'P (GeoFit.)$^\ddagger$',
            }),
            ('MGnify (all 180,367; $n$=766,790)', ('mgnify_all', 'mgnify'), {}),
            (r'MGnify (held-out 140,694; $n$=612,406)$^\dagger$', ('mgnify_hr_heldout', 'mgnify'), {}),
            (r'Rocklin \textit{de novo} (all 1,000; $n$=209,818)', ('rocklin_all', 'rocklin_denovo'), {}),
            (r'Rocklin \textit{de novo} (held-out 623; $n$=109,581)$^\dagger$', ('rocklin_hr_heldout', 'rocklin_denovo'), {}),
        ],
    ]

    def _fmt_cell(raw: str) -> str:
        if raw in ('---', 'n.a.') or raw.startswith(('P (', r'\#', r'n.a.$', r'V$\le$', r'H.01 \#')):
            return raw
        return C.tex_escape(raw)

    def _render_matrix(invs_sub: list[tuple[str, str]], title: str, cap: str, lbl: str) -> str:
        body: list[str] = []
        for b_idx, blk in enumerate(row_blocks):
            if b_idx > 0:
                body.append(r'\midrule')
            for row_lbl, ds_keys, ovr in blk:
                cells = [row_lbl]
                for inv_key, _ in invs_sub:
                    if inv_key in ovr:
                        val = ovr[inv_key]
                    else:
                        val = _get_code(inv_key, ds_keys, 'n.a.')
                        # Fallback for UniStab if not yet in leak_audit_matrix.csv
                        if val == 'n.a.' and inv_key == 'unistab':
                            val = _get_code('esm_msr_mega', ds_keys, 'n.a.')
                    cells.append(_fmt_cell(val))
                body.append(' & '.join(cells) + r' \\')
        return C.render_table(
            caption_title=title,
            caption_body=cap,
            label=lbl,
            col_spec='@{}l' + 'l' * len(invs_sub) + '@{}',
            header_lines=['Dataset & ' + ' & '.join(h for _, h in invs_sub) + r' \\'],
            body_rows=body,
            use_resizebox=True,
            fontsize=r'\footnotesize',
            tabcolsep='4pt',
        )

    cap_main = (
        r"Detected overlap classes and fractions of audited benchmark rows for main-text supervised and physics comparators "
        r"(see Table~\ref{tab:si_leakage_code_definitions} for code definitions and Table~\ref{tab:si_model_parameter_counts} for training inventories). "
        r"Zero-shot models (ESM3, ESMC, ProteinMPNN, ProSST) have no supervised $\Delta\Delta G$ overlap (--- across all rows; omitted). "
        r"HR Retrains (ESM-MSR, ESMC-MSR, Mutate Everything, ThermoMPNN/-D, SPURS/-multi on 172 HR MegaScale domains) have zero M/m/P/H overlap on HR Val/Test and all 13 quarantined primary/curated external thermostability sets, and only 1 strong-homolog row (\texttt{1SAN\_A}, \texttt{H$<$.001}) on post-quarantine M1261/M1261C (below the 0.5\% clean-bolding threshold). "
        r"Canonical Retrains (239 \texttt{mega\_splits} domains; shared by published ThermoMPNN/-D and SPURS/-multi) and UniStab (239 \texttt{all.csv} domains, 373,325 rows incl.\ indels) retain internal MegaScale homology (\texttt{P.06 H.22 h.09}) and partial external overlap. "
        r"Rosetta flags (\texttt{V}) reflect global calibration on Kellogg-2011/Rocklin-2017 (retains clean bolding). "
        r"ESM3$\Delta G$ MGnify/Rocklin fractions are mutually exclusive highest-precedence classes (zero double-counting). "
        r"$^\dagger$Four-part sequence+structure holdout rows against HR Train yield zero M/m/P/H overlap for HR Retrains (only weak twilight homology \texttt{h} or ---; retains clean bolding). "
        r"$^\ddagger$GeoDDG-3D\textquotesingle{}s GeoFitness encoder was pretrained on 74 DMS assays overlapping ProteinGym."
    )
    cap_supp = (
        r"Same notation and benchmark rows as Table~\ref{tab:si_leakage_audit_main} for supplementary-only supervised comparators "
        r"(ESMtherm, IFUM, DDGemb, and DDMut; see Tables~\ref{tab:si_model_parameter_counts} and~\ref{tab:si_leakage_code_definitions}). "
        r"$^\dagger$Held-out rows report direct 4-part sequence+structure audits on the HR-held-out subsets (all four supplementary models trigger $\ge 0.5\%$ strong-homolog overlap \texttt{H} on both MGnify held-out and Rocklin held-out and are marked $^*$); \texttt{n.a.}\ marks pairs not evaluated."
    )

    tex_main = _render_matrix(invs_main, 'Summary of Data-Leakage Audit: Main-Text Models', cap_main, 'tab:si_leakage_audit_main')
    tex_supp = _render_matrix(invs_supp, 'Summary of Data-Leakage Audit: Supplementary-Only Models', cap_supp, 'tab:si_leakage_audit_supp')
    return write_tex('table_S7_leakage_audit_summary.tex', tex_codes + '\n' + tex_main + '\n' + tex_supp)


# ======================================================================================
# PART B: PAIRED HR -> CANONICAL MEGASCALE BENCHMARKS
# ======================================================================================
def _is_identical_view_self_comparison(
    m: str,
    ptitle: str,
    d: dict[str, Any],
    pan: dict[str, dict[str, Any]],
    msr_name: str,
) -> bool:
    """True when comparing deployed ESM-MSR against itself or an identical view on a pure-singles/pure-doubles panel."""
    if m == msr_name:
        return True
    if m not in ('ESM-MSR (WT-view only)', 'ESM-MSR (Dual-view always)'):
        return False
    if m == 'ESM-MSR (WT-view only)' and ('Singles' in ptitle or 'Destabilized Backbone' in ptitle):
        return True
    if m == 'ESM-MSR (Dual-view always)' and 'Doubles' in ptitle:
        return True
    if msr_name in pan:
        ref = pan[msr_name]
        v1, v2 = _fval(d.get('val')), _fval(ref.get('val'))
        if math.isfinite(v1) and math.isfinite(v2) and abs(v1 - v2) < 1e-6:
            p_raw = _fval(d.get('p'))
            if not math.isfinite(p_raw) or p_raw >= 0.9995:
                r1, r2 = _fval(d.get('pearson')), _fval(ref.get('pearson'))
                rm1, rm2 = _fval(d.get('rmse')), _fval(ref.get('rmse'))
                r_ok = (not math.isfinite(r1) and not math.isfinite(r2)) or (math.isfinite(r1) and math.isfinite(r2) and abs(r1 - r2) < 1e-6)
                rm_ok = (not math.isfinite(rm1) and not math.isfinite(rm2)) or (math.isfinite(rm1) and math.isfinite(rm2) and abs(rm1 - rm2) < 1e-6)
                if r_ok and rm_ok:
                    return True
    return False


def _render_two_panel_4col_table(
    *,
    panels: list[tuple[str, dict[str, dict[str, Any]], int]],
    models: list[str],
    msr_name: str,
    ds_key: str,
    canonical: bool,
    caption_title: str,
    caption_body: str,
    label: str,
    extra_col_header: str | None = None,
    extra_col_fn=None,
    use_delta_ci: bool = False,
) -> str:
    """Shared 9-col (or 10-col) renderer for 2 panels x (rho, r, RMSE, p or 95% CI(Δρ)) with 6-group headers."""
    has_6b_p = _has_6b_partial(models, [p for _, p, _ in panels], canonical=canonical)
    n_cols = 1 + 4 * len(panels) + (1 if extra_col_header else 0)
    bests = [
        (
            _best_clean(p, models, 'val', higher_is_better=True),
            _best_clean(p, models, 'pearson', higher_is_better=True),
            _best_clean(p, models, 'rmse', higher_is_better=False),
        )
        for _, p, _ in panels
    ]
    body_rows: list[str] = []
    prev_grp: int | None = None
    for m in models:
        d_ref = next((p[m] for _, p, _ in panels if m in p), None)
        cells = [_model_cell(m, d_ref, ds_key=ds_key, canonical_megascale=canonical)]
        for idx_p, ((ptitle, pan, B), (b_rho, b_r, b_rm)) in enumerate(zip(panels, bests)):
            d = pan.get(m)
            if not d:
                miss_tok = C.MISSING_NA if (m == 'ESM-MSR (WT-view only)' and 'Singles' in ptitle) else C.MISSING_NE
                cells += [miss_tok] * 4
            else:
                cells.append(_fmt_metric_cell(d['val'], d.get('val_sd'), digits=3, bold=(m in b_rho), missing=C.MISSING_NE))
                cells.append(_fmt_metric_cell(d['pearson'], d.get('pearson_sd'), digits=3, bold=(m in b_r), missing=C.MISSING_NE))
                cells.append(_fmt_metric_cell(d['rmse'], d.get('rmse_sd'), digits=3, bold=(m in b_rm), missing=C.MISSING_NE))
                if _is_identical_view_self_comparison(m, ptitle, d, pan, msr_name):
                    stat_str = C.MISSING_NA
                elif use_delta_ci:
                    stat_str = C.fmt_delta_ci(d.get('ci95_lo'), d.get('ci95_hi'), missing=C.MISSING_NE)
                else:
                    stat_str = _fmt_p_cap(d['p'], d.get('B', B), missing=C.MISSING_NE)
                cells.append(stat_str)
        if extra_col_header and extra_col_fn is not None:
            cells.append(extra_col_fn(m))
        prev_grp = C.append_grouped_row(
            body_rows, prev_grp, m, ' & '.join(cells) + r' \\',
            n_cols=n_cols, canonical=canonical, has_6b_2of3=has_6b_p,
        )

    cmids = ' '.join(f'\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}' for i in range(len(panels)))
    top_hdr = '{} & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{t}}}' for t, _, _ in panels) + (f' & {{}}' if extra_col_header else '') + r' \\'
    stat_hdr = r'95\% CI ($\Delta\rho$)' if use_delta_ci else r'$p$'
    sub_hdr = 'Model & ' + ' & '.join([rf'$\rho$ & $r$ & RMSE & {stat_hdr}'] * len(panels)) + (f' & {extra_col_header}' if extra_col_header else '') + r' \\'
    return C.render_table(
        caption_title=caption_title,
        caption_body=caption_body,
        label=label,
        col_spec='@{}l' + 'c' * (n_cols - 1) + '@{}',
        header_lines=[top_hdr, cmids, sub_hdr],
        body_rows=body_rows,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3pt' if use_delta_ci else '3.5pt',
    )


def build_table_s2a_hr_and_canonical(
    extra_df: pd.DataFrame, tobit_df: pd.DataFrame, sd_lk: CoreSDLookup,
) -> list[Path]:
    """Split MegaScale Overall/Singles & Stab/Destab into 4 clean 9-col paired HR -> Canonical tables."""
    out_paths: list[Path] = []
    # --- 1. HR MegaScale ---
    df_hr = pd.read_csv(MAIN_PVAL / 'figure1b_megascale_stab_destab_pvalues.csv')
    pan_ov, msr_hr, _, _, B_hr = _extract_model_panel(
        df_hr, 'MegaScale_capped_test', 'per_domain_mean_spearman_overall',
        dataset_key='tsu_capped_test', extra_df=extra_df, extra_section='megascale_s2a', sd_lk=sd_lk,
    )
    _apply_tobit_overrides(pan_ov, msr_hr, tobit_df, 'megascale_s2a', 'MegaScale_capped_test', 'per_domain_mean_spearman_overall', dataset_key='tsu_capped_test')

    # HR Singles: loaded from _extra_models_pvalues.csv / _tobit_linked_si_overrides.csv / _core_models_seed_sds.csv
    pan_sng, _, _, _, B_sng = _load_extra_only_panel(
        extra_df, 'megascale_s2a', 'MegaScale_capped_test', 'per_domain_mean_spearman_singles',
        dataset_key='tsu_capped_test', msr_ref=msr_hr, sd_lk=sd_lk,
    )
    _apply_tobit_overrides(pan_sng, msr_hr, tobit_df, 'megascale_s2a', 'MegaScale_capped_test', 'per_domain_mean_spearman_singles', dataset_key='tsu_capped_test')
    # Also hydrate any core models present in _core_models_seed_sds.csv for HR singles
    for _, cr in sd_lk.subset_rows('MegaScale_capped_test', 'per_domain_mean_spearman_singles').iterrows():
        mk = _canon_model(str(cr['model']), multi=False)
        if C.is_excluded_model(mk) or mk in pan_sng:
            continue
        pan_sng[mk] = _make_panel_entry(
            mk,
            val=_first_finite(cr, ('value', 'rho', 'mean')),
            val_sd=_first_finite(cr, ('value_sd', 'rho_sd', 'seed_sd', 'sd')),
            pearson=_first_finite(cr, ('pearson_r', 'r')),
            pearson_sd=_first_finite(cr, ('pearson_r_sd', 'r_sd')),
            rmse=_first_finite(cr, ('rmse',)),
            rmse_sd=_first_finite(cr, ('rmse_sd',)),
            p=np.nan if mk == msr_hr else _first_finite(cr, ('p_one_sided', 'p')),
            B=_first_int(cr, ('B',), B_REPORTED),
            n_seeds=_first_int(cr, ('n_seeds',), 0),
            ds_key='tsu_capped_test',
        )

    pan_st, _, _, _, _ = _extract_model_panel(
        df_hr, 'MegaScale_capped_test', 'per_domain_mean_spearman_stabilizing',
        dataset_key='tsu_capped_test', extra_df=extra_df, extra_section='megascale_s2a', sd_lk=sd_lk,
    )
    _apply_tobit_overrides(pan_st, msr_hr, tobit_df, 'megascale_s2a', 'MegaScale_capped_test', 'per_domain_mean_spearman_stabilizing', dataset_key='tsu_capped_test')
    pan_de, _, _, _, _ = _extract_model_panel(
        df_hr, 'MegaScale_capped_test', 'per_domain_mean_spearman_destabilizing',
        dataset_key='tsu_capped_test', extra_df=extra_df, extra_section='megascale_s2a', sd_lk=sd_lk,
    )
    _apply_tobit_overrides(pan_de, msr_hr, tobit_df, 'megascale_s2a', 'MegaScale_capped_test', 'per_domain_mean_spearman_destabilizing', dataset_key='tsu_capped_test')

    models_hr_ov = _filter_sort_models(set(pan_ov) | set(pan_sng), has_singles=True, has_multis=True, allow_unlinked=True, msr_first=msr_hr)
    models_hr_sd = _filter_sort_models(set(pan_st) | set(pan_de), has_singles=True, has_multis=True, allow_unlinked=True, msr_first=msr_hr)

    cap_hr_ov = C.build_standard_caption(
        r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 33 held-out Homology-Restricted MegaScale test domains for Overall ($n=48{,}740$) and Single-Mutant ($n=35{,}421$) variants.",
        readout_note=r"Tobit-trained models apply the observation link $h(\Delta G_{\mathrm{wt}} + \widehat{\Delta\Delta G}) - \Delta G_{\mathrm{wt}}$; ESM-MSR (unlinked) reports raw latent predictions.",
        bootstrap_note=rf"Columns 95\% CI ($\Delta\rho$) report two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference or identical-view self-comparisons).",
    )
    out_paths.append(write_tex('table_S2a_megascale_overall_singles_hr.tex', _render_two_panel_4col_table(
        panels=[(r'Overall ($n=48{,}740$)', pan_ov, B_hr), (r'Singles ($n=35{,}421$)', pan_sng, B_sng)],
        models=models_hr_ov, msr_name=msr_hr, ds_key='tsu_capped_test', canonical=False,
        caption_title='All-Model Comparison on Homology-Restricted MegaScale Test Set: Overall and Single Mutants',
        caption_body=cap_hr_ov, label='tab:si_megascale_overall',
        use_delta_ci=True,
    )))

    cap_hr_sd = C.build_standard_caption(
        r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 33 Homology-Restricted MegaScale test domains stratified into Stabilizing ($\Delta\Delta G>0$, $n=7{,}417$) and Destabilizing ($\Delta\Delta G\le 0$, $n=41{,}323$) variants.",
        readout_note=r"Tobit-trained models apply the observation link; ESM-MSR (unlinked) reports raw latent predictions.",
        bootstrap_note=rf"Columns 95\% CI ($\Delta\rho$) report two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference or identical-view self-comparisons).",
    )
    out_paths.append(write_tex('table_S2a2_megascale_stab_destab_hr.tex', _render_two_panel_4col_table(
        panels=[(r'Stabilizing ($\Delta\Delta G>0$, $n=7{,}417$)', pan_st, B_hr), (r'Destabilizing ($\Delta\Delta G\le 0$, $n=41{,}323$)', pan_de, B_hr)],
        models=models_hr_sd, msr_name=msr_hr, ds_key='tsu_capped_test', canonical=False,
        caption_title='All-Model Comparison on Homology-Restricted MegaScale Test Set: Stabilizing and Destabilizing Variants',
        caption_body=cap_hr_sd, label='tab:si_megascale_stab_destab',
        use_delta_ci=True,
    )))

    # --- 2. Canonical MegaScale (paired immediately after HR!) ---
    can_s2c_p = SUPP_SRC / '_canonical_s2c_overall_doubles.csv'
    if can_s2c_p.exists():
        df_c = pd.read_csv(can_s2c_p)
        pan_c_ov, msr_c, _, _, B_c = _load_extra_only_panel(df_c, 'megasplits_s2c_overall', 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_overall', dataset_key='tsuboyama_mega_test', canonical_megascale=True, sd_lk=sd_lk)
        pan_c_sng, _, _, _, _ = _load_extra_only_panel(df_c, 'megasplits_s2c_overall', 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_singles', dataset_key='tsuboyama_mega_test', canonical_megascale=True, sd_lk=sd_lk)
        pan_c_st, _, _, _, _ = _load_extra_only_panel(df_c, 'megasplits_s2c_overall', 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_stabilizing', dataset_key='tsuboyama_mega_test', canonical_megascale=True, sd_lk=sd_lk)
        pan_c_de, _, _, _, _ = _load_extra_only_panel(df_c, 'megasplits_s2c_overall', 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_destabilizing', dataset_key='tsuboyama_mega_test', canonical_megascale=True, sd_lk=sd_lk)
    else:
        df_ca = pd.read_csv(SUPP_PVAL / '_mega_splits_fig1a_stab_destab_pvalues.csv')
        pan_c_ov, msr_c, _, _, B_c = _extract_model_panel(df_ca, 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_overall', dataset_key='tsuboyama_mega_test', canonical_megascale=True, extra_df=extra_df, extra_section='megascale_s2c', sd_lk=sd_lk)
        _apply_tobit_overrides(pan_c_ov, msr_c, tobit_df, 'megascale_s2c', 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_overall', dataset_key='tsuboyama_mega_test', canonical_megascale=True)
        pan_c_sng = {}
        pan_c_st, _, _, _, _ = _extract_model_panel(df_ca, 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_stabilizing', dataset_key='tsuboyama_mega_test', canonical_megascale=True, extra_df=extra_df, extra_section='megascale_s2c', sd_lk=sd_lk)
        _apply_tobit_overrides(pan_c_st, msr_c, tobit_df, 'megascale_s2c', 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_stabilizing', dataset_key='tsuboyama_mega_test', canonical_megascale=True)
        pan_c_de, _, _, _, _ = _extract_model_panel(df_ca, 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_destabilizing', dataset_key='tsuboyama_mega_test', canonical_megascale=True, extra_df=extra_df, extra_section='megascale_s2c', sd_lk=sd_lk)
        _apply_tobit_overrides(pan_c_de, msr_c, tobit_df, 'megascale_s2c', 'MegaScale_mega_splits_test', 'per_domain_mean_spearman_destabilizing', dataset_key='tsuboyama_mega_test', canonical_megascale=True)

    models_c_ov = _filter_sort_models(set(pan_c_ov) | set(pan_c_sng), has_singles=True, has_multis=True, allow_unlinked=True, allow_published_canonical=True, msr_first=msr_c)
    models_c_sd = _filter_sort_models(set(pan_c_st) | set(pan_c_de), has_singles=True, has_multis=True, allow_unlinked=True, allow_published_canonical=True, msr_first=msr_c)

    cap_c_ov = C.build_standard_caption(
        r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 28 test domains of the Canonical MegaScale split (\texttt{mega\_splits}) for Overall ($n=49{,}048$) and Single-Mutant ($n=30{,}474$) variants.",
        readout_note=r"Canonical-split transfer models (incl.\ UniStab and published ThermoMPNN [3-member ensemble] / SPURS [$n=1$, frozen adapter] paired beneath our retrains) share \texttt{mega\_splits} internal train--test homology (\texttt{P.06 H.22 h.09}) and remain eligible for clean bolding; Tobit-trained models apply the observation link (ESM-MSR [unlinked] reports raw latent predictions).",
        metrics_note=CANONICAL_METRICS_NOTE,
        bootstrap_note=rf"Columns 95\% CI ($\Delta\rho$) report two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_c)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference or identical-view self-comparisons).",
    )
    out_paths.append(write_tex('table_S2a_megascale_overall_singles_canonical.tex', _render_two_panel_4col_table(
        panels=[(r'Overall ($n=49{,}048$)', pan_c_ov, B_c), (r'Singles ($n=30{,}474$)', pan_c_sng, B_c)],
        models=models_c_ov, msr_name=msr_c, ds_key='tsuboyama_mega_test', canonical=True,
        caption_title='All-Model Comparison on Canonical MegaScale Test Set: Overall and Single Mutants',
        caption_body=cap_c_ov, label='tab:si_megasplits_overall',
        use_delta_ci=True,
    )))

    cap_c_sd = C.build_standard_caption(
        r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 28 Canonical MegaScale (\texttt{mega\_splits}) test domains stratified into Stabilizing ($\Delta\Delta G>0$, $n=8{,}791$) and Destabilizing ($\Delta\Delta G\le 0$, $n=40{,}257$) variants.",
        readout_note=r"Canonical-split transfer models (incl.\ published ThermoMPNN [3-member ensemble] and SPURS [$n=1$, frozen adapter] paired beneath our retrains) share internal train--test homology (\texttt{P.06 H.22 h.09}) and remain eligible for clean bolding; Tobit-trained models apply the observation link.",
        metrics_note=CANONICAL_METRICS_NOTE,
        bootstrap_note=rf"Columns 95\% CI ($\Delta\rho$) report two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_c)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference or identical-view self-comparisons).",
    )
    out_paths.append(write_tex('table_S2a2_megascale_stab_destab_canonical.tex', _render_two_panel_4col_table(
        panels=[(r'Stabilizing ($\Delta\Delta G>0$, $n=8{,}791$)', pan_c_st, B_c), (r'Destabilizing ($\Delta\Delta G\le 0$, $n=40{,}257$)', pan_c_de, B_c)],
        models=models_c_sd, msr_name=msr_c, ds_key='tsuboyama_mega_test', canonical=True,
        caption_title='All-Model Comparison on Canonical MegaScale Test Set: Stabilizing and Destabilizing Variants',
        caption_body=cap_c_sd, label='tab:si_megasplits_stab_destab',
        use_delta_ci=True,
    )))
    return out_paths


def build_table_s2b_hr_and_canonical(
    extra_df: pd.DataFrame, tobit_df: pd.DataFrame, sd_lk: CoreSDLookup,
) -> list[Path]:
    """Paired HR & Canonical MegaScale Double Mutants (Epistatic vs. Additive + within-model p_{epi>add})."""
    out_paths: list[Path] = []
    # --- 1. HR Doubles ---
    p_dbl = MAIN_PVAL / 'figure1d_doubles_add_vs_epi_pvalues.csv'
    df_hr = pd.read_csv(p_dbl if p_dbl.exists() else MAIN_PVAL / 'figure1c_doubles_add_vs_epi_pvalues.csv')
    pan_epi, msr_hr, _, _, B_hr = _extract_model_panel(
        df_hr, 'MegaScale_capped_test_doubles', 'per_domain_mean_spearman_epistatic',
        dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='megascale_s2b', sd_lk=sd_lk,
    )
    _apply_tobit_overrides(pan_epi, msr_hr, tobit_df, 'megascale_s2b', 'MegaScale_capped_test_doubles', 'per_domain_mean_spearman_epistatic', dataset_key='tsu_capped_test', multi=True)
    pan_add, _, _, _, _ = _extract_model_panel(
        df_hr, 'MegaScale_capped_test_doubles', 'per_domain_mean_spearman_additive',
        dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='megascale_s2b', sd_lk=sd_lk,
    )
    _apply_tobit_overrides(pan_add, msr_hr, tobit_df, 'megascale_s2b', 'MegaScale_capped_test_doubles', 'per_domain_mean_spearman_additive', dataset_key='tsu_capped_test', multi=True)

    models_hr = _filter_sort_models(set(pan_epi) | set(pan_add), has_singles=False, has_multis=True, allow_unlinked=True, msr_first=msr_hr)

    def _holm_stepdown(pvals: list[float]) -> list[float]:
        m = len(pvals)
        if m == 0:
            return []
        order = sorted(range(m), key=lambda i: pvals[i])
        adj = [1.0] * m
        running = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (m - rank) * float(pvals[idx]))
            running = max(running, val)
            adj[idx] = running
        return adj

    # Extract within-model epi > add Holm-corrected p-values:
    # 1) Prioritize figure1d_doubles_add_vs_epi_pvalues.csv (9 main-text models, B=10,000, Holm m=9)
    #    so Table S8 matches Main Fig. 1d verbatim (e.g., ESM-MSR 0.0009, Rosetta 0.430, Mutate Everything 0.455).
    p_within_hr: dict[str, tuple[float, int]] = {}
    wm = df_hr[df_hr['test_type'] == 'within_model_epistatic_vs_additive']
    n_main_holm = 0
    B_main_within = B_hr
    for _, r in wm.iterrows():
        raw_m = re.sub(r'\s*\(epistatic\)\s*$', '', str(r['msr_model'])).strip()
        mk = _canon_model(raw_m, multi=True)
        pv = _first_finite(r, ('p_one_sided_holm', 'p_one_sided_uncorrected'))
        if math.isfinite(pv):
            b_val = _first_int(r, ('B',), B_hr)
            p_within_hr[mk] = (pv, b_val)
            B_main_within = b_val
            n_main_holm += 1
    # Within-domain Spearman's rho is invariant to the monotonic Tobit link, and figure1d row 23
    # directly tests unlinked ESM-MSR ranks; share ESM-MSR's exact B=10,000 test on ESM-MSR (unlinked).
    if msr_hr in p_within_hr and 'ESM-MSR (unlinked)' in models_hr:
        p_within_hr['ESM-MSR (unlinked)'] = p_within_hr[msr_hr]

    # 2) For the additional supplementary models displayed in Table S8, load raw one-sided p-values
    #    from _core_models_seed_sds.csv (B=1,000) and apply step-down Holm across that exact displayed
    #    supplementary family (m=16) so main-text and supplementary Holm families are disjoint & documented.
    supp_raw_map: dict[str, tuple[float, int]] = {}
    if len(sd_lk.df) and 'section' in sd_lk.df.columns:
        for _, r in sd_lk.df[sd_lk.df['section'] == 'megascale_doubles_epi_vs_add'].iterrows():
            mk = _canon_model(str(r['model']), multi=True)
            if mk in models_hr and mk not in p_within_hr:
                pv_raw = _first_finite(r, ('p_one_sided',))
                if math.isfinite(pv_raw):
                    supp_raw_map[mk] = (pv_raw, _first_int(r, ('B',), B_REPORTED))
    supp_keys = [m for m in models_hr if m in supp_raw_map]
    if supp_keys:
        supp_holm = _holm_stepdown([supp_raw_map[m][0] for m in supp_keys])
        for mk, ph in zip(supp_keys, supp_holm):
            p_within_hr[mk] = (ph, supp_raw_map[mk][1])
    n_supp_holm = len(supp_keys)
    for m, d in pan_epi.items():
        if m not in p_within_hr and math.isfinite(_fval(d.get('p_epi_gt_add'))):
            p_within_hr[m] = (float(d['p_epi_gt_add']), B_REPORTED)

    # Extract Berger's one-sided p_IUT over the 8 clean Main Fig. 1d comparators
    iut_epi_rows = df_hr[
        (df_hr['test_type'] == 'iut_beats_all_clean')
        & (df_hr['subset_or_metric'] == 'per_domain_mean_spearman_epistatic')
    ]
    iut_add_rows = df_hr[
        (df_hr['test_type'] == 'iut_beats_all_clean')
        & (df_hr['subset_or_metric'] == 'per_domain_mean_spearman_additive')
    ]
    iut_note = ''
    if len(iut_epi_rows):
        re_iut = iut_epi_rows.iloc[0]
        p_iut_e = float(re_iut['p_one_sided_uncorrected'])
        d_iut_e = float(re_iut['delta_favoring_msr'])
        p_iut_e_str = f'{p_iut_e:.4f}' if p_iut_e < 0.01 else f'{p_iut_e:.3f}'
        add_clause = ''
        if len(iut_add_rows):
            ra_iut = iut_add_rows.iloc[0]
            p_iut_a = float(ra_iut['p_one_sided_uncorrected'])
            add_clause = rf'; Additive Readout $p_{{\mathrm{{IUT}}}} = {p_iut_a:.3f}$ vs.\ ThermoMPNN-D'
        iut_note = (
            rf" Across the 8 clean Main Fig.~1d comparators under Epistatic Readout, Berger's one-sided intersection--union test yields "
            rf"$p_{{\mathrm{{IUT}}}} = {p_iut_e_str}$ ($B={_b_tex(B_main_within)}$; binding comparator SPURS-multi, "
            rf"$\Delta\rho = +{d_iut_e:.3f}${add_clause})."
        )

    def _fmt_within(p_map: dict[str, tuple[float, int]], pan_e: dict, pan_a: dict, *, uncapped_B: bool = False):
        def _fn(m: str) -> str:
            if m in p_map and math.isfinite(p_map[m][0]):
                if uncapped_B:
                    return C.fmt_p(p_map[m][0], p_map[m][1])
                return _fmt_p_cap(p_map[m][0], p_map[m][1])
            de, da = pan_e.get(m), pan_a.get(m)
            if de and da and math.isfinite(de['val']) and math.isfinite(da['val']):
                if abs(de['val'] - da['val']) < 1e-6:
                    return C.MISSING_NA
                return C.MISSING_NE
            return C.MISSING_NA
        return _fn

    cap_hr = C.build_standard_caption(
        r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 13 Homology-Restricted MegaScale double-mutant test domains ($n=13{,}319$ doubles) under Epistatic vs.\ Additive readouts.",
        readout_note=(
            r"Tobit-trained models apply the observation link; ESM-MSR (unlinked) reports raw latent predictions. "
            rf"Rightmost column ($p_{{\mathrm{{epi>add}}}}$) reports Holm--Bonferroni-adjusted within-model one-sided tests of Epistatic $>$ Additive: "
            rf"the {n_main_holm} Main Fig.~1d models use paired domain-cluster $\times$ seed bootstraps at $B={_b_tex(B_main_within)}$ "
            rf"($m={n_main_holm}$; ESM-MSR $p_{{\mathrm{{Holm}}}} = 0.0009$, shared by rank-identical ESM-MSR [unlinked] because within-domain Spearman's $\rho$ is invariant to the monotonic Tobit link), "
            rf"while the {n_supp_holm} additional supplementary models are Holm-adjusted within the supplementary family ($m={n_supp_holm}$, $B={_b_tex(B_REPORTED)}$)."
            + iut_note
        ),
        bootstrap_note=rf"Between-model 95\% CI ($\Delta\rho$) columns report two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ within each readout block via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference or identical-view self-comparisons).",
    )
    out_paths.append(write_tex('table_S2b_megascale_doubles_hr.tex', _render_two_panel_4col_table(
        panels=[(r'Epistatic Readout ($n=13{,}319$)', pan_epi, B_hr), (r'Additive Readout ($n=13{,}319$)', pan_add, B_hr)],
        models=models_hr, msr_name=msr_hr, ds_key='tsu_capped_test', canonical=False,
        caption_title='All-Model Comparison on Homology-Restricted MegaScale Test Double Mutants',
        caption_body=cap_hr, label='tab:si_megascale_doubles',
        extra_col_header=r'$p_{\mathrm{epi>add}}$',
        extra_col_fn=_fmt_within(p_within_hr, pan_epi, pan_add, uncapped_B=True),
        use_delta_ci=True,
    )))

    # --- 2. Canonical Doubles ---
    can_s2c_p = SUPP_SRC / '_canonical_s2c_overall_doubles.csv'
    p_within_c: dict[str, tuple[float, int]] = {}
    if can_s2c_p.exists():
        df_c = pd.read_csv(can_s2c_p)
        pan_c_epi, msr_c, _, _, B_c = _load_extra_only_panel(df_c, 'megasplits_s2c_doubles', 'MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_epistatic', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, sd_lk=sd_lk)
        pan_c_add, _, _, _, _ = _load_extra_only_panel(df_c, 'megasplits_s2c_doubles', 'MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_additive', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, sd_lk=sd_lk)
        for m, d in pan_c_epi.items():
            if math.isfinite(_fval(d.get('p_epi_gt_add'))):
                p_within_c[m] = (float(d['p_epi_gt_add']), B_c)
    else:
        df_cb = pd.read_csv(SUPP_PVAL / '_mega_splits_fig1b_doubles_pvalues.csv')
        pan_c_epi, msr_c, _, _, B_c = _extract_model_panel(df_cb, 'MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_epistatic', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, extra_df=extra_df, extra_section='megascale_s2c', sd_lk=sd_lk)
        _apply_tobit_overrides(pan_c_epi, msr_c, tobit_df, 'megascale_s2c', 'MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_epistatic', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True)
        pan_c_add, _, _, _, _ = _extract_model_panel(df_cb, 'MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_additive', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, extra_df=extra_df, extra_section='megascale_s2c', sd_lk=sd_lk)
        _apply_tobit_overrides(pan_c_add, msr_c, tobit_df, 'megascale_s2c', 'MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_additive', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True)

    models_c = _filter_sort_models(set(pan_c_epi) | set(pan_c_add), has_singles=False, has_multis=True, allow_unlinked=True, allow_published_canonical=True, msr_first=msr_c)
    cap_c = C.build_standard_caption(
        r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 20 Canonical MegaScale (\texttt{mega\_splits}) double-mutant test domains ($n=18{,}574$ doubles) under Epistatic vs.\ Additive readouts.",
        readout_note=r"Canonical-split transfer models (incl.\ published ThermoMPNN-D [3-member ensemble] and SPURS-multi [$n=1$] paired beneath our retrains) share internal train--test homology (\texttt{P.06 H.22 h.09}) and remain eligible for clean bolding; Tobit-trained models apply the observation link. Rightmost column ($p_{\mathrm{epi>add}}$) tests within-model Epistatic $>$ Additive.",
        metrics_note=CANONICAL_METRICS_NOTE,
        bootstrap_note=rf"Between-model 95\% CI ($\Delta\rho$) columns report two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ within each readout block via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_c)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference or identical-view self-comparisons).",
    )
    out_paths.append(write_tex('table_S2b_megascale_doubles_canonical.tex', _render_two_panel_4col_table(
        panels=[(r'Epistatic Readout ($n=18{,}574$)', pan_c_epi, B_c), (r'Additive Readout ($n=18{,}574$)', pan_c_add, B_c)],
        models=models_c, msr_name=msr_c, ds_key='tsuboyama_mega_test', canonical=True,
        caption_title='All-Model Comparison on Canonical MegaScale Test Double Mutants',
        caption_body=cap_c, label='tab:si_megasplits_doubles',
        extra_col_header=r'$p_{\mathrm{epi>add}}$',
        extra_col_fn=_fmt_within(p_within_c, pan_c_epi, pan_c_add),
        use_delta_ci=True,
    )))
    return out_paths


def build_table_s2de_backbone_origin_hr_and_canonical(
    extra_df: pd.DataFrame, tobit_df: pd.DataFrame, sd_lk: CoreSDLookup,
) -> list[Path]:
    """Split Backbone Stability and Domain Origin into 4 clean 9-col paired HR -> Canonical tables."""
    out_paths: list[Path] = []
    df_hr = pd.read_csv(SUPP_PVAL / '_backbone_and_origin_pvalues.csv')
    df_can = pd.read_csv(SUPP_SRC / '_canonical_s2e_backbone_origin.csv')

    def _load_hr_pair(specs):
        pans, all_m, msr_n = [], set(), 'ESM-MSR'
        for bm, met, title in specs:
            p, msr, _, n_v, B = _extract_model_panel(
                df_hr, bm, met, dataset_key='tsu_capped_test', extra_df=extra_df, extra_section='megascale_s2d', sd_lk=sd_lk,
            )
            _apply_tobit_overrides(p, msr, tobit_df, 'megascale_s2d', bm, met, dataset_key='tsu_capped_test')
            msr_n = msr
            pans.append((f'{title} ($n={n_v:,}$)', p, B))
            all_m.update(p.keys())
        return pans, _filter_sort_models(all_m, has_singles=True, has_multis=True, allow_unlinked=True, msr_first=msr_n), msr_n

    def _load_can_pair(specs):
        pans, all_m, msr_n, B_c = [], set(), 'ESM-MSR', B_REPORTED
        for bm, met, title in specs:
            p, msr, _, n_v, B = _load_extra_only_panel(
                df_can, 'megasplits_s2e', bm, met, dataset_key='tsuboyama_mega_test', canonical_megascale=True, sd_lk=sd_lk,
            )
            msr_n, B_c = msr, B
            pans.append((f'{title} ($n={n_v:,}$)', p, B))
            all_m.update(p.keys())
        return pans, _filter_sort_models(all_m, has_singles=True, has_multis=True, allow_unlinked=True, allow_published_canonical=True, msr_first=msr_n), msr_n, B_c

    # 1. Backbone (HR -> Canonical)
    bb_hr_specs = [
        ('MegaScale_capped_test_backbone', 'per_code_mean_spearman_native', 'Native Backbone'),
        ('MegaScale_capped_test_backbone', 'per_code_mean_spearman_destabilized', 'Destabilized Backbone'),
    ]
    bb_can_specs = [
        ('MegaScale_mega_splits_test_backbone', 'per_code_mean_spearman_native', 'Native Backbone'),
        ('MegaScale_mega_splits_test_backbone', 'per_code_mean_spearman_destabilized', 'Destabilized Backbone'),
    ]
    p_bb_hr, m_bb_hr, msr_bb_hr = _load_hr_pair(bb_hr_specs)
    p_bb_c, m_bb_c, msr_bb_c, B_bb_c = _load_can_pair(bb_can_specs)

    out_paths.append(write_tex('table_S2d1_megascale_backbone_hr.tex', _render_two_panel_4col_table(
        panels=p_bb_hr, models=m_bb_hr, msr_name=msr_bb_hr, ds_key='tsu_capped_test', canonical=False,
        caption_title='Homology-Restricted MegaScale Test Performance Stratified by Backbone Stability',
        caption_body=C.build_standard_caption(
            r"Mean per-library Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across Homology-Restricted MegaScale test libraries stratified into native vs.\ pre-destabilized wild-type backbones.",
            readout_note=r"Tobit-trained models apply the observation link; ESM-MSR (unlinked) reports raw latent predictions.",
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; uncorrected).",
        ),
        label='tab:si_megascale_backbone',
    )))
    out_paths.append(write_tex('table_S2e1_megascale_backbone_canonical.tex', _render_two_panel_4col_table(
        panels=p_bb_c, models=m_bb_c, msr_name=msr_bb_c, ds_key='tsuboyama_mega_test', canonical=True,
        caption_title='Canonical MegaScale Test Performance Stratified by Backbone Stability',
        caption_body=C.build_standard_caption(
            r"Mean per-library Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across Canonical MegaScale (\texttt{mega\_splits}) test libraries stratified into native ($n=28$ libraries) vs.\ pre-destabilized ($n=2$ construct libraries \texttt{2K5H\_G11S}, \texttt{2K5H\_G23A}) backbones.",
            readout_note=r"Canonical-split transfer models (incl.\ published ThermoMPNN [3-member ensemble] and SPURS [$n=1$] paired beneath our retrains) share internal train--test homology (\texttt{P.06 H.22 h.09}) and remain eligible for clean bolding; Tobit-trained models apply the observation link.",
            metrics_note=CANONICAL_METRICS_NOTE,
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired cluster $\times$ seed bootstrap ($B={_b_tex(B_bb_c)}$; uncorrected).",
        ),
        label='tab:si_megasplits_backbone',
    )))

    # 2. Domain Origin (HR -> Canonical)
    or_hr_specs = [
        ('MegaScale_capped_test_origin', 'per_group_mean_spearman_natural', 'Natural Domains'),
        ('MegaScale_capped_test_origin', 'per_group_mean_spearman_synthetic', r'\textit{De Novo} Domains'),
    ]
    or_can_specs = [
        ('MegaScale_mega_splits_test_origin', 'per_group_mean_spearman_natural', 'Natural Domains'),
        ('MegaScale_mega_splits_test_origin', 'per_group_mean_spearman_synthetic', r'\textit{De Novo} Domains'),
    ]
    p_or_hr, m_or_hr, msr_or_hr = _load_hr_pair(or_hr_specs)
    p_or_c, m_or_c, msr_or_c, B_or_c = _load_can_pair(or_can_specs)

    out_paths.append(write_tex('table_S2d2_megascale_origin_hr.tex', _render_two_panel_4col_table(
        panels=p_or_hr, models=m_or_hr, msr_name=msr_or_hr, ds_key='tsu_capped_test', canonical=False,
        caption_title=r'Homology-Restricted MegaScale Test Performance Stratified by Domain Origin (Natural vs.\ \textit{De Novo})',
        caption_body=C.build_standard_caption(
            r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 33 Homology-Restricted MegaScale test domains stratified into natural PDB domains ($n=20$) vs.\ \textit{de novo} designed domains ($n=13$).",
            readout_note=r"Tobit-trained models apply the observation link; ESM-MSR (unlinked) reports raw latent predictions.",
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; uncorrected).",
        ),
        label='tab:si_megascale_origin',
    )))
    out_paths.append(write_tex('table_S2e2_megascale_origin_canonical.tex', _render_two_panel_4col_table(
        panels=p_or_c, models=m_or_c, msr_name=msr_or_c, ds_key='tsuboyama_mega_test', canonical=True,
        caption_title=r'Canonical MegaScale Test Performance Stratified by Domain Origin (Natural vs.\ \textit{De Novo})',
        caption_body=C.build_standard_caption(
            r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 28 Canonical MegaScale (\texttt{mega\_splits}) test domains stratified into natural PDB domains ($n=21$) vs.\ \textit{de novo} designed domains ($n=7$).",
            readout_note=r"Canonical-split transfer models (incl.\ published ThermoMPNN [3-member ensemble] and SPURS [$n=1$] paired beneath our retrains) share internal train--test homology (\texttt{P.06 H.22 h.09}) and remain eligible for clean bolding; Tobit-trained models apply the observation link.",
            metrics_note=CANONICAL_METRICS_NOTE,
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired cluster $\times$ seed bootstrap ($B={_b_tex(B_or_c)}$; uncorrected).",
        ),
        label='tab:si_megasplits_origin',
    )))
    return out_paths


def build_table_s3_epistasis_hr_and_canonical(
    extra_df: pd.DataFrame, tobit_df: pd.DataFrame, sd_lk: CoreSDLookup,
) -> list[Path]:
    """Paired HR -> Canonical 5-Level Epistasis Hierarchy (13 cols) & Calibration/MCC (11 cols)."""
    out_paths: list[Path] = []
    hier_specs = [
        ('naive_rho (all_doubles)', r'Raw non-add.\ $\rho$'),
        ('beyond_rho (all_doubles)', r'Floor-corr.\ $\rho$'),
        ('line_rho (all_doubles)', r'Partner $\rho$'),
        ('cell_mag_pooled (all_doubles)', r'Mut.\ inter.\ (all)'),
        ('cell_mag_pooled_sub0 (dG_add_gt0)', r'Mut.\ inter.\ ($\Delta G_{\mathrm{add}}>0$)'),
    ]

    def _render_hier(panels, models, msr_name, ds_key, canonical, title, cap, lbl):
        has_6b_p = _has_6b_partial(models, [p for _, p, _ in panels], canonical=canonical)
        n_cols = 1 + 2 * len(panels)
        # Secondary-scale reference row ESM-MSR (Tobit-linked) excluded from unlinked hierarchy bolding
        bests = [_best_clean(p, models, 'val', higher_is_better=True, exclude_models={'ESM-MSR (Tobit-linked)'}) for _, p, _ in panels]
        body: list[str] = []
        prev_grp: int | None = None
        for m in models:
            d_ref = next((p[m] for _, p, _ in panels if m in p), None)
            cells = [_model_cell(m, d_ref, ds_key=ds_key, canonical_megascale=canonical)]
            for (ptitle, pan, B), b_set in zip(panels, bests):
                d = pan.get(m)
                if not d:
                    cells += [C.MISSING_NE, C.MISSING_NE]
                else:
                    cells.append(_fmt_metric_cell(d['val'], d.get('val_sd'), digits=3, bold=(m in b_set), missing=C.MISSING_NE))
                    p_str = C.MISSING_NA if _is_identical_view_self_comparison(
                        m, ptitle, d, pan, msr_name
                    ) else _fmt_p_cap(d['p'], d.get('B', B), missing=C.MISSING_NE)
                    cells.append(p_str)
            prev_grp = C.append_grouped_row(body, prev_grp, m, ' & '.join(cells) + r' \\', n_cols=n_cols, canonical=canonical, has_6b_2of3=has_6b_p)
        cmids = ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(panels)))
        return C.render_table(
            caption_title=title, caption_body=cap, label=lbl,
            col_spec='@{}l' + 'cc' * len(panels) + '@{}',
            header_lines=[
                '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t, _, _ in panels) + r' \\',
                cmids,
                'Model & ' + ' & '.join([r'$\rho$ & $p$'] * len(panels)) + r' \\',
            ],
            body_rows=body, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='3pt',
        )

    def _render_cal_mcc(p_rm_all, p_rm_gt0, p_mc_raw, p_mc_sat, models, msr_rm, msr_mc, B_rm, B_mc, ds_key, canonical, n_all, n_gt0, title, cap, lbl):
        has_6b_p = _has_6b_partial(models, [p_rm_all, p_rm_gt0, p_mc_raw, p_mc_sat], canonical=canonical)
        n_cols = 11
        b_rm1, b_r1 = _best_clean(p_rm_all, models, 'rmse', higher_is_better=False), _best_clean(p_rm_all, models, 'pearson', higher_is_better=True)
        b_rm2, b_r2 = _best_clean(p_rm_gt0, models, 'rmse', higher_is_better=False), _best_clean(p_rm_gt0, models, 'pearson', higher_is_better=True)
        b_m1, b_m2 = _best_clean(p_mc_raw, models, 'val', higher_is_better=True), _best_clean(p_mc_sat, models, 'val', higher_is_better=True)
        body: list[str] = []
        prev_grp: int | None = None
        for m in models:
            d_ref = p_rm_all.get(m) or p_mc_raw.get(m)
            cells = [_model_cell(m, d_ref, ds_key=ds_key, canonical_megascale=canonical)]
            for pan, b_r, b_rm in ((p_rm_all, b_r1, b_rm1), (p_rm_gt0, b_r2, b_rm2)):
                d = pan.get(m)
                if not d:
                    cells += [C.MISSING_NE] * 3
                else:
                    cells.append(_fmt_metric_cell(d['rmse'], d.get('rmse_sd') if math.isfinite(_fval(d.get('rmse_sd'))) else d.get('val_sd'), digits=3, bold=(m in b_rm), missing=C.MISSING_NE))
                    cells.append(_fmt_metric_cell(d['pearson'], d.get('pearson_sd'), digits=3, bold=(m in b_r), missing=C.MISSING_NE))
                    cells.append(C.MISSING_NA if m == msr_rm else _fmt_p_cap(d['p'], d.get('B', B_rm), missing=C.MISSING_NE))
            for pan, b_mc in ((p_mc_raw, b_m1), (p_mc_sat, b_m2)):
                d = pan.get(m)
                if not d:
                    cells += [C.MISSING_NE, C.MISSING_NE]
                else:
                    cells.append(_fmt_metric_cell(d['val'], d.get('val_sd'), digits=3, bold=(m in b_mc), missing=C.MISSING_NE))
                    cells.append(C.MISSING_NA if m == msr_mc else _fmt_p_cap(d['p'], d.get('B', B_mc), missing=C.MISSING_NE))
            prev_grp = C.append_grouped_row(body, prev_grp, m, ' & '.join(cells) + r' \\', n_cols=n_cols, canonical=canonical, has_6b_2of3=has_6b_p)
        return C.render_table(
            caption_title=title, caption_body=cap, label=lbl,
            col_spec='@{}l' + 'c' * 10 + '@{}',
            header_lines=[
                rf'{{}} & \multicolumn{{3}}{{c}}{{All Doubles ($n={n_all:,}$)}} & \multicolumn{{3}}{{c}}{{$\Delta G_{{\mathrm{{add}}}}>0$ ($n={n_gt0:,}$)}} & \multicolumn{{2}}{{c}}{{Sign MCC (Raw)}} & \multicolumn{{2}}{{c}}{{Sign MCC (Floor-Corr.)}} \\',
                r'\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}',
                r'Model & RMSE & $r$ & $p_{\mathrm{RMSE}}$ & RMSE & $r$ & $p_{\mathrm{RMSE}}$ & MCC & $p_{\mathrm{MCC}}$ & MCC & $p_{\mathrm{MCC}}$ \\',
            ],
            body_rows=body, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='3.5pt',
        )

    # --- 1. HR Hierarchy ---
    df_h_hr = pd.read_csv(MAIN_PVAL / 'figure2e_epistasis_hierarchy_pvalues.csv')
    pans_h_hr, m_h_hr_set, msr_h_hr = [], set(), 'ESM-MSR'
    for met, title in hier_specs:
        p, msr, _, _, B = _extract_model_panel(
            df_h_hr, 'MegaScale_epistasis_5level_hierarchy', met,
            dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='epistasis_s3a', sd_lk=sd_lk,
        )
        _apply_tobit_overrides(p, msr, tobit_df, 'epistasis_s3a', 'MegaScale_epistasis_5level_hierarchy', met, dataset_key='tsu_capped_test', multi=True)
        msr_h_hr = msr
        pans_h_hr.append((title, p, B))
        m_h_hr_set.update(p.keys())
    m_h_hr = _filter_sort_models(m_h_hr_set, has_singles=False, has_multis=True, allow_unlinked=True, is_epistasis=True, msr_first=msr_h_hr)
    out_paths.append(write_tex('table_S3a_epistasis_hierarchy_hr.tex', _render_hier(
        pans_h_hr, m_h_hr, msr_h_hr, 'tsu_capped_test', False,
        '4-Level Domain-Grouped Epistasis Hierarchy on Homology-Restricted MegaScale Test Doubles',
        C.build_standard_caption(
            r"Predicted epistasis ($\widehat{\delta\Delta\Delta G}=\hat{y}_{AB}-\hat{y}_A-\hat{y}_B$) across 12,455 HR MegaScale test doubles with both constituent singles measured across 13 domains (7,405 with $\Delta G_{\mathrm{add}}>0$), evaluated strictly per domain (13-domain mean Spearman's $\rho$) across raw non-additivity, per-domain floor-corrected residuals, partner, and double-centered mutant interactions (Main Fig.~2d--h).",
            readout_note=r"All models are evaluated on unlinked latent predictions. Floor-corr.\ subtracts adaptive per-domain quantile-bin smoothers ($\le 15$ bins, $\ge 25$ doubles/bin) on measured $\Delta G_{\mathrm{add}}$ and predicted $L_A+L_B$ (within each domain $\Delta G_{\mathrm{wt}}$ is constant, collapsing the trivial $-\Delta G_{\mathrm{add}}$ floor control identically to $0.000$); Partner centers each site-pair matrix; Mut.\ inter.\ double-centers unsmoothed $\widehat{\delta\Delta\Delta G}$ against per-domain floor-corrected measured residuals. ESM-MSR (Tobit-linked) is a secondary-scale reference (excluded from bolding); ESM-MSR (context control) replaces the MT adapter with the WT adapter.",
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; uncorrected).",
        ),
        'tab:si_epistasis_hierarchy',
    )))

    # --- 2. Canonical Hierarchy ---
    df_c_epi = pd.read_csv(SUPP_SRC / '_canonical_s3c_epistasis.csv')
    pans_h_c, m_h_c_set, msr_h_c, B_h_c, n_all_c = [], set(), 'ESM-MSR', B_REPORTED, 18574
    for met, title in hier_specs:
        p, msr, _, n_v, B = _load_extra_only_panel(
            df_c_epi, 'megasplits_s3c_hier', 'MegaScale_mega_splits_epistasis_5level', met,
            dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, sd_lk=sd_lk,
        )
        msr_h_c, B_h_c = msr, B
        if met == 'naive_rho (all_doubles)' and n_v:
            n_all_c = n_v
        pans_h_c.append((title, p, B))
        m_h_c_set.update(p.keys())
    m_h_c = _filter_sort_models(m_h_c_set, has_singles=False, has_multis=True, allow_unlinked=True, is_epistasis=True, allow_published_canonical=True, msr_first=msr_h_c)
    p_rm_c_all, msr_rm_c, _, n_rm_c_all, B_rm_c = _load_extra_only_panel(df_c_epi, 'megasplits_s3c_rmse', 'MegaScale_mega_splits_epistasis_RMSE', 'all_doubles', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, primary_val_is_rmse=True, sd_lk=sd_lk)
    p_rm_c_gt0, _, _, n_gt0_c, _ = _load_extra_only_panel(df_c_epi, 'megasplits_s3c_rmse', 'MegaScale_mega_splits_epistasis_RMSE', 'dG_add_gt0', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, primary_val_is_rmse=True, sd_lk=sd_lk)

    out_paths.append(write_tex('table_S3a_epistasis_hierarchy_canonical.tex', _render_hier(
        pans_h_c, m_h_c, msr_h_c, 'tsuboyama_mega_test', True,
        '4-Level Domain-Grouped Epistasis Hierarchy on Canonical MegaScale Test Doubles',
        C.build_standard_caption(
            rf"Predicted epistasis ($\widehat{{\delta\Delta\Delta G}}$) across {n_all_c:,} Canonical MegaScale (\texttt{{mega\_splits}}) test doubles with both constituent singles measured across 20 domains ({n_gt0_c:,} with $\Delta G_{{\mathrm{{add}}}}>0$), evaluated strictly per domain (20-domain mean Spearman's $\rho$) mirroring Table~\ref{{tab:si_epistasis_hierarchy}}.",
            readout_note=r"All models are evaluated on unlinked latent predictions using adaptive per-domain quantile-bin floor smoothing ($\le 15$ bins) and unsmoothed double-centered Mut.\ inter.; ESM-MSR (Tobit-linked) is a secondary-scale reference (excluded from bolding). Canonical-split transfer models (incl.\ published ThermoMPNN-D [3-member ensemble] and SPURS-multi [$n=1$] paired beneath our retrains) remain eligible for clean bolding.",
            metrics_note=CANONICAL_METRICS_NOTE,
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_h_c)}$; uncorrected).",
        ),
        'tab:si_megasplits_epistasis_hierarchy',
    )))

    # --- 3. HR Calibration & Sign MCC ---
    df_rm_hr = pd.read_csv(SUPP_PVAL / '_epi_rmse_pvalues.csv')
    df_mc_hr = pd.read_csv(SUPP_PVAL / '_epi_mcc_pvalues.csv')
    p_rm1, msr_rm_hr, _, _, B_rm_hr = _extract_model_panel(df_rm_hr, 'MegaScale_capped_test_epistasis_RMSE', 'all_doubles', primary_val_is_rmse=True, dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='epistasis_s3b_rmse', sd_lk=sd_lk)
    _apply_tobit_overrides(p_rm1, msr_rm_hr, tobit_df, 'epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'all_doubles', primary_val_is_rmse=True, dataset_key='tsu_capped_test', multi=True)
    p_rm2, _, _, _, _ = _extract_model_panel(df_rm_hr, 'MegaScale_capped_test_epistasis_RMSE', 'dG_add_gt0', primary_val_is_rmse=True, dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='epistasis_s3b_rmse', sd_lk=sd_lk)
    _apply_tobit_overrides(p_rm2, msr_rm_hr, tobit_df, 'epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'dG_add_gt0', primary_val_is_rmse=True, dataset_key='tsu_capped_test', multi=True)
    p_mc1, msr_mc_hr, _, _, B_mc_hr = _extract_model_panel(df_mc_hr, 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', dataset_key='tsu_capped_test', multi=True, sd_lk=sd_lk)
    p_mc2, _, _, _, _ = _extract_model_panel(df_mc_hr, 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', dataset_key='tsu_capped_test', multi=True, sd_lk=sd_lk)
    _apply_tobit_overrides(p_mc1, msr_mc_hr, tobit_df, 'epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', dataset_key='tsu_capped_test', multi=True)
    _apply_tobit_overrides(p_mc2, msr_mc_hr, tobit_df, 'epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', dataset_key='tsu_capped_test', multi=True)
    m_3b_hr = _filter_sort_models(set(p_rm1) | set(p_rm2) | set(p_mc1) | set(p_mc2), has_singles=False, has_multis=True, allow_unlinked=True, is_epistasis=True, msr_first=msr_rm_hr)

    out_paths.append(write_tex('table_S3b_epistasis_calibration_mcc_hr.tex', _render_cal_mcc(
        p_rm1, p_rm2, p_mc1, p_mc2, m_3b_hr, msr_rm_hr, msr_mc_hr, B_rm_hr, B_mc_hr, 'tsu_capped_test', False, 12455, 7405,
        r'Epistasis $\delta\Delta\Delta G$ Calibration (RMSE, Pearson $r$) and Sign Classification (MCC) on Homology-Restricted MegaScale Doubles',
        C.build_standard_caption(
            r"Epistasis calibration RMSE (kcal/mol, lower is better) and Pearson's $r$ on all 12,455 HR MegaScale test doubles and 7,405 unsaturated doubles ($\Delta G_{\mathrm{add}}>0$), alongside Matthews Correlation Coefficient (MCC) for classifying raw ($\delta\Delta\Delta G>0$) and per-domain floor-corrected ($r>0$; adaptive per-domain quantile-bin smoothers, $\le 15$ bins, $\ge 25$ doubles/bin, matching Table~\ref{tab:si_epistasis_hierarchy}) epistasis sign.",
            readout_note=r"In contrast to the unlinked rank hierarchy (Table~\ref{tab:si_epistasis_hierarchy}), observed-scale RMSE and sign MCC apply the Tobit observation link for Tobit-trained models (ESM-MSR, ESMC-MSR), while ESM-MSR (unlinked) reports raw latent predictions.",
            bootstrap_note=rf"One-sided $p$-values test ESM-MSR superiority (lower RMSE / higher MCC) via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; uncorrected).",
        ),
        'tab:si_epistasis_calibration_mcc',
    )))

    # --- 4. Canonical Calibration & Sign MCC ---
    p_mc_c1, msr_mc_c, _, _, B_mc_c = _load_extra_only_panel(df_c_epi, 'megasplits_s3c_mcc', 'MegaScale_mega_splits_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, sd_lk=sd_lk)
    p_mc_c2, _, _, _, _ = _load_extra_only_panel(df_c_epi, 'megasplits_s3c_mcc', 'MegaScale_mega_splits_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', dataset_key='tsuboyama_mega_test', multi=True, canonical_megascale=True, sd_lk=sd_lk)
    m_3b_c = _filter_sort_models(set(p_rm_c_all) | set(p_rm_c_gt0) | set(p_mc_c1) | set(p_mc_c2), has_singles=False, has_multis=True, allow_unlinked=True, is_epistasis=True, allow_published_canonical=True, msr_first=msr_rm_c)

    out_paths.append(write_tex('table_S3b_epistasis_calibration_mcc_canonical.tex', _render_cal_mcc(
        p_rm_c_all, p_rm_c_gt0, p_mc_c1, p_mc_c2, m_3b_c, msr_rm_c, msr_mc_c, B_rm_c, B_mc_c, 'tsuboyama_mega_test', True, n_rm_c_all, n_gt0_c,
        r'Epistasis $\delta\Delta\Delta G$ Calibration (RMSE, Pearson $r$) and Sign Classification (MCC) on Canonical MegaScale Doubles',
        C.build_standard_caption(
            rf"Epistasis calibration RMSE (kcal/mol, lower is better) and Pearson's $r$ on all {n_rm_c_all:,} Canonical MegaScale (\texttt{{mega\_splits}}) test doubles and {n_gt0_c:,} unsaturated doubles ($\Delta G_{{\mathrm{{add}}}}>0$), alongside sign-classification MCC on raw ($\delta\Delta\Delta G>0$) and per-domain floor-corrected ($r>0$; adaptive per-domain quantile-bin smoothers, $\le 15$ bins, $\ge 25$ doubles/bin, matching Table~\ref{{tab:si_megasplits_epistasis_hierarchy}}) epistasis.",
            readout_note=r"Observed-scale RMSE and sign MCC apply the Tobit observation link for Tobit-trained models (ESM-MSR, ESMC-MSR), while ESM-MSR (unlinked) reports raw latent predictions. Canonical-split transfer models (incl.\ published ThermoMPNN-D [3-member ensemble] and SPURS-multi [$n=1$] paired beneath our retrains) remain eligible for clean bolding.",
            metrics_note=CANONICAL_METRICS_NOTE,
            bootstrap_note=rf"One-sided $p$-values test ESM-MSR superiority via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_rm_c)}$; uncorrected).",
        ),
        'tab:si_megasplits_epistasis_calibration_mcc',
    )))
    return out_paths


# ======================================================================================
# PART C: EXTERNAL THERMOSTABILITY (HR SINGLES, HR MULTIS, COMPREHENSIVE CANONICAL, SSYM)
# ======================================================================================
def _load_curated_thermo_panel(
    csv_path: Path, dataset_key: str, *, canonical_megascale: bool, sd_lk: CoreSDLookup,
) -> tuple[dict[str, dict[str, Any]], int, int, int]:
    """Load PTMULC or M1261C panel from @roster-audit's _ptmulc_m1261c_{hr,canonical}_stats.csv."""
    if not csv_path.exists():
        return {}, 0, 0, B_REPORTED
    df = pd.read_csv(csv_path)
    ds_col = next((c for c in ('dataset', 'dataset_key', 'benchmark') if c in df.columns), None)
    if ds_col is None:
        return {}, 0, 0, B_REPORTED
    sub = df[df[ds_col].astype(str).str.lower() == dataset_key.lower()]
    if len(sub) == 0:
        return {}, 0, 0, B_REPORTED
    r0 = sub.iloc[0]
    B = _first_int(r0, ('B',), B_REPORTED)
    n_prot = _first_int(r0, ('n_units', 'n_proteins', 'n_clusters'), 130 if dataset_key == 'm1261c' else 89)
    n_var = _first_int(r0, ('n_total_variants', 'n_variants', 'n'), 982 if dataset_key == 'm1261c' else 904)
    out: dict[str, dict[str, Any]] = {}
    for _, r in sub.iterrows():
        raw_m = str(r['model'])
        if C.is_excluded_model(raw_m, allow_published_canonical=canonical_megascale):
            continue
        mk = _canon_model(raw_m, multi=True)
        out[mk] = _make_panel_entry(
            mk,
            val=_first_finite(r, ('rho', 'value', 'spearman_rho')),
            val_sd=_first_finite(r, ('rho_sd', 'value_sd', 'seed_sd')),
            pearson=_first_finite(r, ('pearson_r', 'r')),
            pearson_sd=_first_finite(r, ('pearson_r_sd', 'r_sd')),
            rmse=_first_finite(r, ('rmse',)),
            rmse_sd=_first_finite(r, ('rmse_sd',)),
            p=np.nan if mk == 'ESM-MSR' else _first_finite(r, ('p_one_sided', 'p')),
            ci95_lo=np.nan if mk == 'ESM-MSR' else _first_finite(r, ('ci95_lo',)),
            ci95_hi=np.nan if mk == 'ESM-MSR' else _first_finite(r, ('ci95_hi',)),
            B=_first_int(r, ('B',), B),
            n_seeds=_first_int(r, ('n_seeds',), 0),
            n_units=_first_int(r, ('n_units',), n_prot),
            n_variants=_first_int(r, ('n_variants', 'n'), n_var),
            ds_key=dataset_key, canonical_megascale=canonical_megascale,
        )
        sd_lk.enrich_record(out[mk], dataset_key.upper(), 'pooled_spearman_rho', mk)
    return out, n_prot, n_var, B


def _thermo_leak_cell(model: str, ds_key: str, *, canonical: bool) -> str:
    """Return formatted per-(model, dataset) homology / training-overlap code for thermostability longtables."""
    code = C.LEAK_INDEX.lookup_code(model, ds_key, canonical_megascale=canonical)
    return C.tex_escape(code) if code else C.MISSING_NA


def _append_thermo_dataset_block(
    body_rows: list[str],
    *,
    idx_ds: int,
    bm_label: str,
    ds_key: str,
    is_multi: bool,
    tag_desc: str,
    n_var: int,
    n_prot: int,
    pm: dict[str, dict[str, Any]],
    msr_name: str,
    B: int,
    canonical: bool,
    use_delta_ci: bool = True,
) -> None:
    models = _filter_sort_models(
        set(pm.keys()),
        has_singles=not is_multi,
        has_multis=is_multi,
        allow_unlinked=False,
        is_epistasis=False,
        allow_published_canonical=canonical,
        msr_first=msr_name,
    )
    skip_rmse = (ds_key.lower() == 's571')
    b_rho = _best_clean(pm, models, 'val', higher_is_better=True)
    b_r = _best_clean(pm, models, 'pearson', higher_is_better=True)
    b_rm = set() if skip_rmse else _best_clean(pm, models, 'rmse', higher_is_better=False)
    has_6b_p = _has_6b_partial(models, [pm], canonical=canonical)

    if idx_ds > 0:
        body_rows.append(r'\midrule')
    body_rows.append(
        f'\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{bm_label}}} ({tag_desc}; $n={n_var:,}$ variants, {n_prot} clusters)}} \\\\*'
    )
    body_rows.append(r'\midrule')
    prev_grp: int | None = None
    for m in models:
        d = pm[m]
        mv = int(d.get('n_variants', n_var) or n_var)
        if m == msr_name:
            stat_cell = C.MISSING_NA
        elif use_delta_ci:
            stat_cell = C.fmt_delta_ci(d.get('ci95_lo'), d.get('ci95_hi'), missing=C.MISSING_NE)
        else:
            stat_cell = _fmt_p_cap(d['p'], d.get('B', B), missing=C.MISSING_NE)
        cells = [
            _model_cell(m, d, ds_key=ds_key, canonical_megascale=canonical),
            _fmt_metric_cell(d['val'], d.get('val_sd'), digits=3, bold=(m in b_rho), cov_k=mv, cov_n=n_var, missing=C.MISSING_NE),
            _fmt_metric_cell(d['pearson'], d.get('pearson_sd'), digits=3, bold=(m in b_r), missing=C.MISSING_NE),
            C.MISSING_NA if skip_rmse else _fmt_metric_cell(d['rmse'], d.get('rmse_sd'), digits=3, bold=(m in b_rm), missing=C.MISSING_NE),
            stat_cell,
            _thermo_leak_cell(m, ds_key, canonical=canonical),
        ]
        prev_grp = C.append_grouped_row(
            body_rows, prev_grp, m, ' & '.join(cells) + r' \\',
            n_cols=6, canonical=canonical, has_6b_2of3=has_6b_p, longtable_nobreak=True,
        )


def build_table_s4_thermostability(
    extra_df: pd.DataFrame, tobit_df: pd.DataFrame, sd_lk: CoreSDLookup,
) -> list[Path]:
    """Part C: Two consolidated 15-dataset external thermostability mega-tables (HR and Canonical,
    each covering all 10 single-mutant and 5 multi-mutant datasets incl. curated M1261C/PTMULC,
    with per-(model, dataset) Homology / Overlap column and RMSE omitted on S571 ΔTm),
    plus Ssym Antisymmetry (7 cols)."""
    out_paths: list[Path] = []
    df_3a = pd.read_csv(MAIN_PVAL / 'figure3a_thermostability_pvalues.csv')

    # Unified 15-dataset ordering shared identically across HR (S4a) and Canonical (S4b):
    # 10 single-mutant benchmarks (alphabetical) followed by 5 multi-mutant benchmarks (raw paired with curated).
    # Tuple: (bm_label, ds_key, is_multi, in_3a, is_curated, tag_desc)
    thermo_15_specs = [
        # Single-mutant benchmarks (10)
        ('K2369', 'k2369', False, True, False, r'Main Fig.~3a, single-mutant; $\subset$ K3822, 91\% in S8754'),
        ('K3822', 'k3822', False, False, False, r'Additional, single-mutant; $\supset$ K2369, 89\% in S8754'),
        ('Q3421', 'q3421', False, True, False, r'Main Fig.~3a, single-mutant; 98\% in S8754'),
        ('S461', 's461', False, True, False, r'Main Fig.~3a, single-mutant; $\subset$ S669'),
        ('S571', 's571', False, False, False, r'Additional, single-mutant $\Delta T_m$ ($^\circ$C; RMSE inapplicable)'),
        ('S669', 's669', False, False, False, r'Additional, single-mutant; $\supset$ S461'),
        ('S783', 's783', False, True, False, r'Main Fig.~3a, single-mutant; 88\% in S8754'),
        ('S2648', 's2648', False, True, False, r'Main Fig.~3a, single-mutant; $\subset$ S8754'),
        ('S8754', 's8754', False, True, False, r'Main Fig.~3a, single-mutant; $\supset$ S2648, Ssym direct'),
        ('Ssym', 'ssym', False, True, False, r'Main Fig.~3a, single-mutant; 342 direct/rev.\ pairs'),
        # Multi-mutant benchmarks (5, standard and curated)
        ('M1261', 'm1261', True, False, False, r'Additional, multi-mutant; 950/1,261 shared w/\ PTMUL'),
        ('M1261C', 'm1261c', True, False, True, r'Curated multi-mutant; removes erroneous/sign-inverted rows'),
        ('PTMUL', 'ptmul', True, True, False, r'Main Fig.~3a, multi-mutant; $\supset$ PTMUL-D'),
        ('PTMULC', 'ptmulc', True, False, True, r'Curated multi-mutant; removes erroneous/sign-inverted rows'),
        ('PTMUL-D', 'ptmuld', True, False, False, r'Additional, double-mutant $\subset$ PTMUL'),
    ]

    def _load_hr_thermo(bm_label: str, ds_key: str, is_multi: bool, in_3a: bool):
        esub = extra_df[(extra_df['section'] == 'thermostability') & (extra_df['dataset_key'] == ds_key)]
        if in_3a:
            pm, msr_name, _, n_var, B = _extract_model_panel(
                df_3a, bm_label, 'pooled_spearman_rho', resampling_unit='mutation_x_seed',
                dataset_key=ds_key, multi=is_multi, extra_df=extra_df, extra_section='thermostability', sd_lk=sd_lk,
            )
            n_prot = int(esub.iloc[0]['n_units']) if (len(esub) > 0 and pd.notna(esub.iloc[0].get('n_units'))) else int(load_frame(ds_key).spine['cluster'].nunique())
        else:
            pm, msr_name, n_prot, n_var, B = _load_extra_only_panel(
                extra_df, 'thermostability', bm_label, 'pooled_spearman_rho',
                dataset_key=ds_key, multi=is_multi, msr_ref='ESM-MSR', sd_lk=sd_lk,
            )
        return pm, msr_name, n_prot, n_var, B

    # 1. Consolidated Homology-Restricted External Thermostability Mega-Table (all 15 sets)
    rows_s4_hr: list[str] = []
    curated_hr_csv = SUPP_SRC / '_ptmulc_m1261c_hr_stats.csv'
    idx_hr = 0
    for bm_lbl, ds_k, is_m, in_3a, is_cur, desc in thermo_15_specs:
        if is_cur:
            pm, n_prot, n_var, B = _load_curated_thermo_panel(curated_hr_csv, ds_k, canonical_megascale=False, sd_lk=sd_lk)
            msr_n = 'ESM-MSR'
        else:
            pm, msr_n, n_prot, n_var, B = _load_hr_thermo(bm_lbl, ds_k, is_m, in_3a)
        if not pm:
            continue
        if ds_k == 'ptmul' and 'ThermoMPNN-D' in pm:
            pm = {('ThermoMPNN' if k == 'ThermoMPNN-D' else k): v for k, v in pm.items()}
            if 'ThermoMPNN' in pm:
                pm['ThermoMPNN'] = {**pm['ThermoMPNN'], 'model': 'ThermoMPNN'}
        _append_thermo_dataset_block(
            rows_s4_hr, idx_ds=idx_hr, bm_label=bm_lbl, ds_key=ds_k, is_multi=is_m,
            tag_desc=desc, n_var=n_var, n_prot=n_prot, pm=pm, msr_name=msr_n, B=B, canonical=False,
        )
        idx_hr += 1

    out_paths.append(write_tex('table_S4a_thermostability_all_hr.tex', C.render_longtable(
        caption_title='Comprehensive External Thermostability Benchmarks Trained on the Homology-Restricted MegaScale Split (15 Datasets)',
        caption_body=C.build_standard_caption(
            r"Pooled Spearman's $\rho$, Pearson's $r$, raw RMSE (kcal/mol; omitted as \texttt{---} on S571, which measures $\Delta T_m$ in $^\circ$C rather than $\Delta\Delta G$), paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{\text{ESM-MSR}} - \rho_{\text{model}}$, and per-(model, dataset) homology / training-overlap codes across all 10 single-mutant and 5 multi-mutant (including curated M1261C and PTMULC from Table~\ref{tab:si_ptmulc_m1261c_curation}) external thermostability benchmarks evaluated with Homology-Restricted MegaScale retrains alongside split-invariant comparators.",
            readout_note=r"Single-mutant heads are evaluated on singles (ESM-MSR WT-view default vs.\ Dual-view always; Mutate Everything Stage 1, ThermoMPNN, SPURS) and multi-mutant heads on multi-mutants (ESM-MSR Dual-view default vs.\ WT-view only; Mutate Everything Stage 2, ThermoMPNN-D, SPURS-multi). ThermoMPNN-D evaluates $k=2$ doubles via its pairwise head and falls back to additive ThermoMPNN on $k \ge 3$ variants (M1261, M1261C, PTMULC), while PTMUL reports pure additive ThermoMPNN matching Main Fig.~3a. Orange superscripts flag partial variant coverage (GeoDDG-3D$^*$ omits C$\alpha$-only structures on S8754 and M1261/M1261C).",
            metrics_note=r'Values report mean $\pm$ SD across independent training seeds ($n=3$ for all transfer-learned models; $n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).',
            bootstrap_note=rf"Column 95\% CI ($\Delta\rho$) reports two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired mutation $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference).",
            leak_note=r"Homology / Overlap codes follow Table~\ref{tab:si_leakage_code_definitions} (M = exact mutation, m = constituent single, P = same protein, H = close homolog, h = distant homolog, V = validation/calibration, D = documented derivation, \# = test equals train; --- = no detected overlap). Best clean value per column is bolded; pairs with summed M/M?/m/P/H $\ge 0.5\%$, D, or \# are marked $^*$ and excluded from bolding.",
        ),
        label='tab:si_thermostability_all_hr',
        col_spec='@{}lccccl@{}',
        header_lines=[r'Model & $\rho$ & $r$ & RMSE & 95\% CI ($\Delta\rho$) & Homology / Overlap \\'],
        body_rows=rows_s4_hr, ncols=6, fontsize=r'\footnotesize', tabcolsep='3.5pt',
    )))

    # 2. Consolidated Canonical-Split External Thermostability Mega-Table (all 15 sets, identical order)
    can_th_csv = SUPP_SRC / '_canonical_thermostability_all.csv'
    curated_can_csv = SUPP_SRC / '_ptmulc_m1261c_canonical_stats.csv'
    if can_th_csv.exists():
        df_ct = pd.read_csv(can_th_csv)
        rows_s4_can: list[str] = []
        B_ct = B_REPORTED
        idx_real = 0
        for bm_lbl, ds_k, is_m, _, is_cur, desc in thermo_15_specs:
            if is_cur:
                pm, n_prot, n_var, B = _load_curated_thermo_panel(curated_can_csv, ds_k, canonical_megascale=True, sd_lk=sd_lk)
                msr_n = 'ESM-MSR'
            else:
                pm, msr_n, n_prot, n_var, B = _load_extra_only_panel(
                    df_ct, 'canonical_thermostability', bm_lbl, 'pooled_spearman_rho',
                    dataset_key=ds_k, multi=is_m, canonical_megascale=True, msr_ref='ESM-MSR', sd_lk=sd_lk,
                )
            if not pm:
                continue
            B_ct = B
            _append_thermo_dataset_block(
                rows_s4_can, idx_ds=idx_real, bm_label=bm_lbl, ds_key=ds_k, is_multi=is_m,
                tag_desc=desc, n_var=n_var, n_prot=n_prot, pm=pm, msr_name=msr_n, B=B, canonical=True,
            )
            idx_real += 1

        if rows_s4_can:
            out_paths.append(write_tex('table_S4b_thermostability_all_canonical.tex', C.render_longtable(
                caption_title='Comprehensive External Thermostability Benchmarks Trained on the Canonical MegaScale Split (15 Datasets)',
                caption_body=C.build_standard_caption(
                    r"Pooled Spearman's $\rho$, Pearson's $r$, raw RMSE (kcal/mol; omitted as \texttt{---} on S571, which measures $\Delta T_m$ in $^\circ$C rather than $\Delta\Delta G$), paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{\text{ESM-MSR}} - \rho_{\text{model}}$, and per-(model, dataset) homology / training-overlap codes across all 10 single-mutant and 5 multi-mutant (including curated M1261C and PTMULC from Table~\ref{tab:si_ptmulc_m1261c_curation}) external thermostability benchmarks for transfer-learned models retrained on the Canonical MegaScale split (\texttt{mega\_splits}) alongside published ThermoMPNN(-D) ($n=3$ ensemble members) and published SPURS(-multi) ($n=1$, frozen adapter) paired directly beneath our retrains across all 15 datasets, plus split-invariant zero-shot and externally supervised comparators.",
                    readout_note=r"Single-mutant heads are evaluated on singles and multi-mutant heads on multi-mutants (matching Table~\ref{tab:si_thermostability_all_hr}). Canonical-split models (including UniStab and published ThermoMPNN[-D] / SPURS[-multi]) carry documented homology overlap with several external thermostability sets (reported per dataset in the Homology / Overlap column).",
                    metrics_note=CANONICAL_METRICS_NOTE,
                    bootstrap_note=rf"Column 95\% CI ($\Delta\rho$) reports two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired mutation $\times$ seed bootstrap ($B={_b_tex(B_ct)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference).",
                    leak_note=r"Homology / Overlap codes follow Table~\ref{tab:si_leakage_code_definitions} (M = exact mutation, m = constituent single, P = same protein, H = close homolog, h = distant homolog, V = validation/calibration, D = documented derivation, \# = test equals train; --- = no detected overlap). Best clean value per column is bolded; pairs with summed M/M?/m/P/H $\ge 0.5\%$, D, or \# are marked $^*$ and excluded from bolding.",
                ),
                label='tab:si_thermostability_all_canonical',
                col_spec='@{}lccccl@{}',
                header_lines=[r'Model & $\rho$ & $r$ & RMSE & 95\% CI ($\Delta\rho$) & Homology / Overlap \\'],
                body_rows=rows_s4_can, ncols=6, fontsize=r'\footnotesize', tabcolsep='3.5pt',
            )))

    # 4. Ssym Direct-Reverse Antisymmetry (7 cols, no Overlap, no sigma=0)
    df_as = pd.read_csv(SUPP_PVAL / '_ssym_antisymmetry_bias_pvalues.csv')
    pan_rdr, msr_as, _, _, B_as = _extract_model_panel(
        df_as, 'Ssym_342_pairs', 'antisymmetry_r_dir_rev', dataset_key='ssym',
        preserve_ssym_views=True, extra_df=extra_df, extra_section='ssym_s4c_extra', sd_lk=sd_lk,
    )
    pan_bias, _, _, _, _ = _extract_model_panel(
        df_as, 'Ssym_342_pairs', 'abs_bias_delta', dataset_key='ssym',
        preserve_ssym_views=True, extra_df=extra_df, extra_section='ssym_s4c_extra', sd_lk=sd_lk,
    )
    models_as = _filter_sort_models(
        set(pan_rdr) | set(pan_bias), has_singles=False, has_multis=True,
        allow_unlinked=False, is_epistasis=False, allow_sigma0=False, msr_first=msr_as,
    )
    b_rdr = _best_clean(pan_rdr, models_as, 'val', higher_is_better=False)
    b_bias = _best_clean(pan_bias, models_as, 'val', higher_is_better=False)
    b_pr = _best_clean(pan_rdr, models_as, 'pearson', higher_is_better=True)
    b_rm = _best_clean(pan_rdr, models_as, 'rmse', higher_is_better=False)

    rows_as: list[str] = []
    prev_grp_as: int | None = None
    for m in models_as:
        d1, d2 = pan_rdr.get(m, {}), pan_bias.get(m, {})
        disp = 'ESM-MSR (Dual-view)' if m == msr_as else _model_cell(m, d1 or d2, ds_key='ssym')
        cells = [
            disp,
            _fmt_metric_cell(d1.get('val'), d1.get('val_sd'), digits=3, bold=(m in b_rdr), missing=C.MISSING_NE),
            C.MISSING_NA if m == msr_as else _fmt_p_cap(d1.get('p'), d1.get('B', B_as), missing=C.MISSING_NE),
            _fmt_metric_cell(d2.get('val'), d2.get('val_sd'), digits=3, bold=(m in b_bias), missing=C.MISSING_NE),
            C.MISSING_NA if m == msr_as else _fmt_p_cap(d2.get('p'), d2.get('B', B_as), missing=C.MISSING_NE),
            _fmt_metric_cell(d1.get('pearson'), d1.get('pearson_sd'), digits=3, bold=(m in b_pr), missing=C.MISSING_NE),
            _fmt_metric_cell(d1.get('rmse'), d1.get('rmse_sd'), digits=3, bold=(m in b_rm), missing=C.MISSING_NE),
        ]
        prev_grp_as = C.append_grouped_row(rows_as, prev_grp_as, m, ' & '.join(cells) + r' \\', n_cols=7)

    out_paths.append(write_tex('table_S4c_ssym_antisymmetry_hr.tex', C.render_table(
        caption_title='Ssym Direct--Reverse Antisymmetry and Bias Across Models (342 Mutation Pairs)',
        caption_body=C.build_standard_caption(
            r"Direct--reverse Pearson correlation $r_{\mathrm{dir,rev}}$ (ideal $-1.000$), absolute mean antisymmetry bias $|\langle\delta\rangle|$ (kcal/mol, ideal $0.000$), pooled Ssym Pearson's $r$, and raw RMSE (kcal/mol) across all 342 direct/reverse mutation pairs ($n=684$).",
            readout_note=r"ESM-MSR (Dual-view) symmetrizes direct and reverse crystal passes (WT-view only shown for comparison); sequence-only zero-shot ESMC-600M and ESMC-6B are exactly antisymmetric by construction under independent masking.",
            bootstrap_note=rf"One-sided $p$-values test ESM-MSR (Dual-view) superiority via paired mutation-pair $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; uncorrected).",
        ),
        label='tab:si_ssym_antisymmetry',
        col_spec='@{}lcccccc@{}',
        header_lines=[
            r'{} & \multicolumn{2}{c}{Antisymmetry ($r_{\mathrm{dir,rev}}$)} & \multicolumn{2}{c}{Abs.\ Bias ($|\langle\delta\rangle|$)} & \multicolumn{2}{c}{Pooled Ssym} \\',
            r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}',
            r'Model & $r_{\mathrm{dir,rev}}$ & $p$ & $|\langle\delta\rangle|$ & $p$ & $r$ & RMSE \\',
        ],
        body_rows=rows_as, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='4pt',
    )))
    return out_paths


# ======================================================================================
# PART D: HELD-OUT OUT-OF-DISTRIBUTION GENERALIZATION (HR-ONLY)
# ======================================================================================
def build_table_s5_heldout_ood(
    extra_df: pd.DataFrame, tobit_df: pd.DataFrame, sd_lk: CoreSDLookup,
) -> list[Path]:
    """Part D: ProteinGym Overall (S5a1), ProteinGym 5 Categories (S5c; deletes S34),
    ProteinGym Sigma Sweep (S5b), Domainome (S5a2), MGnify All (S5a3), MGnify >=10 (S5a4),
    and Merged Rocklin All + Per-WT >=10 (S5a5)."""
    out_paths: list[Path] = []
    df_3b = pd.read_csv(MAIN_PVAL / 'figure3b_heldout_benchmarks_pvalues.csv')
    all_ood_csv = OUT_DIR / '_ood_all_heldout_mgnify_rocklin.csv'
    all_ood_df = pd.read_csv(all_ood_csv) if all_ood_csv.exists() else pd.DataFrame()

    pg_all_csv = OUT_DIR / '_pgym_all_models_categories.csv'
    pg_ndms: dict[str, int] = {}
    if pg_all_csv.exists():
        _df_pg_cov = pd.read_csv(pg_all_csv)
        for _, _rc in _df_pg_cov[_df_pg_cov['category'] == 'PG avg'].iterrows():
            _rm = str(_rc['model'])
            if C.is_excluded_model(_rm):
                continue
            _mk = _canon_model(_rm, multi=False)
            _nd = _first_int(_rc, ('n_dms',), 0)
            if _nd > 0:
                pg_ndms[_mk] = _nd

    def _build_single_ood(
        bm: str, met: str, ds_key: str, *, has_rmse: bool, full_units: int,
        has_singles: bool, has_multis: bool, allow_unlinked: bool = False,
        apply_per_wt_tobit: bool = False, cov_override: dict[str, int] | None = None,
        use_delta_ci: bool = False,
    ) -> tuple[list[str], int, dict[str, dict[str, Any]]]:
        pan, msr, _, _, B = _extract_model_panel(
            df_3b, bm, met, dataset_key=ds_key, multi=False,
            extra_df=extra_df, extra_section='ood_s5a', sd_lk=sd_lk,
        )
        if apply_per_wt_tobit:
            _apply_tobit_overrides(pan, msr, tobit_df, 'ood_s5a_per_wt', bm, met, dataset_key=ds_key)
        if bm == 'ProteinGym_heldout_176_assays':
            pan.pop('ProSST (dual-view, unmasked)', None)
            pan.pop('ProSST (additive, reproduced)', None)
            pub_ps = pan.pop('ProSST (additive, published)', None)
            if pub_ps is not None:
                pan['ProSST'] = dict(pub_ps, model='ProSST')
        models = _filter_sort_models(
            set(pan.keys()), has_singles=has_singles, has_multis=has_multis,
            allow_unlinked=allow_unlinked, is_epistasis=False, allow_sigma0=False, msr_first=msr,
        )
        b_rho = _best_clean(pan, models, 'val', higher_is_better=True)
        b_r = _best_clean(pan, models, 'pearson', higher_is_better=True)
        b_rm = _best_clean(pan, models, 'rmse', higher_is_better=False) if has_rmse else set()
        n_cols = 5 if has_rmse else 4

        rows_out: list[str] = []
        prev_grp: int | None = None
        for m in models:
            d = pan[m]
            nu = cov_override[m] if (cov_override is not None and m in cov_override) else int(d.get('n_units', 0) or 0)
            cells = [
                _model_cell(m, d, ds_key=ds_key),
                _fmt_metric_cell(d['val'], d.get('val_sd'), digits=3, bold=(m in b_rho), cov_k=nu, cov_n=full_units, missing=C.MISSING_NE),
                _fmt_metric_cell(d['pearson'], d.get('pearson_sd'), digits=3, bold=(m in b_r), missing=C.MISSING_NE),
            ]
            if has_rmse:
                cells.append(_fmt_metric_cell(d['rmse'], d.get('rmse_sd'), digits=3, bold=(m in b_rm), missing=C.MISSING_NE))
            if m == msr:
                stat_cell = C.MISSING_NA
            elif use_delta_ci:
                stat_cell = C.fmt_delta_ci(d.get('ci95_lo'), d.get('ci95_hi'), missing=C.MISSING_NE)
            else:
                stat_cell = _fmt_p_cap(d['p'], d.get('B', B), missing=C.MISSING_NE)
            cells.append(stat_cell)
            prev_grp = C.append_grouped_row(rows_out, prev_grp, m, ' & '.join(cells) + r' \\', n_cols=n_cols)
        return rows_out, B, pan

    # 1. ProteinGym Overall (S5a1; 4 cols)
    rows_pg, _, _ = _build_single_ood(
        'ProteinGym_heldout_176_assays', 'category_weighted_mean_spearman_rho', 'proteingym_heldout',
        has_rmse=False, full_units=176, has_singles=True, has_multis=True,
        cov_override=pg_ndms, use_delta_ci=True,
    )
    out_paths.append(write_tex('table_S5a1_ood_proteingym_hr.tex', C.render_table(
        caption_title='All-Model Comparison on Held-Out ProteinGym (176 DMS Assays)',
        caption_body=C.build_standard_caption(
            r"Category-weighted UniProt-grouped macro-average Spearman's $\rho$ and Pearson's $r$ across all 176 4-part homology-held-out ProteinGym DMS assays ($n=2{,}367{,}688$ measurements; RMSE omitted due to heterogeneous fitness scales).",
            readout_note=r"Deployed ESM-MSR and ESMC-MSR use WT-view on 129 single-mutant assays and direct dual-view across all 47/47 held-out multi-mutant assays (per-seed counts of 47: ESM-MSR [47/47/47], $\sigma=0.5$ [47/47/47], ESMC-600M-MSR [47/47/47], $\sigma=0.5$ [47/47/47], ESMC-6B-MSR [47/47/47], $\sigma=0.5$ [47/47/47]; zero-shot ESMC-600M and ESMC-6B both use independent multi on 47/47; ProSST uses canonical WT-view additive throughout). Orange superscripts flag partial assay coverage (ESM3-small/medium/large 173/176 omit 3 $>1{,}800$-aa OrganismalFitness assays; IFUM 162/176; UniStab 84/176).",
            bootstrap_note=rf"Column 95\% CI ($\Delta\rho$) reports two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired category-stratified (\texttt{{UniProt\_ID}}, Selection Type) $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference).",
        ),
        label='tab:si_ood_proteingym',
        col_spec='@{}lccc@{}',
        header_lines=[r'Model & $\rho$ & $r$ & 95\% CI ($\Delta\rho$) \\'],
        body_rows=rows_pg, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='5pt',
    )))

    # 2. ProteinGym 5 Functional Categories (S5c; 11 cols, drops Macro Avg & Overlap; S34 DELETED)
    if pg_all_csv.exists():
        df_c = pd.read_csv(pg_all_csv)
        cat_specs = [
            ('Stability', r'Stability ($n=37$)', 37),
            ('Expression', r'Expression ($n=18$)', 18),
            ('Activity', r'Activity ($n=38$)', 38),
            ('Binding', r'Binding ($n=13$)', 13),
            ('OrganismalFitness', r'Org.\ Fitness ($n=70$)', 70),
        ]
        panels_c: list[tuple[str, str, int, dict[str, dict[str, Any]]]] = []
        all_mc: set[str] = set()
        B_5c = B_REPORTED
        for cat_k, cat_t, n_tot in cat_specs:
            sub = df_c[df_c['category'] == cat_k]
            pan: dict[str, dict[str, Any]] = {}
            for _, r in sub.iterrows():
                raw_m = str(r['model'])
                if C.is_excluded_model(raw_m):
                    continue
                mk = _canon_model(raw_m, multi=False)
                b_i = _first_int(r, ('B',), B_REPORTED)
                B_5c = b_i
                pan[mk] = _make_panel_entry(
                    mk,
                    val=_first_finite(r, ('value', 'rho')),
                    val_sd=_first_finite(r, ('value_sd', 'rho_sd', 'seed_sd')),
                    p=np.nan if mk == 'ESM-MSR' else _fval(r.get('p_one_sided')),
                    B=b_i,
                    n_seeds=_first_int(r, ('n_seeds',), 0),
                    n_units=_first_int(r, ('n_dms', 'n_units'), n_tot),
                    ds_key='proteingym_heldout',
                )
                sd_lk.enrich_record(pan[mk], 'ProteinGym_categories', cat_k, mk)
            pan.pop('ProSST (dual-view, unmasked)', None)
            pan.pop('ProSST (additive, reproduced)', None)
            pub_ps = pan.pop('ProSST (additive, published)', None)
            if pub_ps is not None:
                pan['ProSST'] = dict(pub_ps, model='ProSST')
            panels_c.append((cat_k, cat_t, n_tot, pan))
            all_mc.update(pan.keys())

        models_5c = _filter_sort_models(all_mc, has_singles=True, has_multis=True, allow_unlinked=False, allow_sigma0=False, msr_first='ESM-MSR')
        bests_5c = [_best_clean(pan, models_5c, 'val', higher_is_better=True) for _, _, _, pan in panels_c]
        rows_5c: list[str] = []
        prev_grp_5c: int | None = None
        for m in models_5c:
            d_ref = next((pan[m] for _, _, _, pan in panels_c if m in pan), None)
            cells = [_model_cell(m, d_ref, ds_key='proteingym_heldout')]
            for (_, _, n_tot, pan), b_set in zip(panels_c, bests_5c):
                d = pan.get(m)
                if not d:
                    cells += [C.MISSING_NE, C.MISSING_NE]
                else:
                    n_sc = int(d.get('n_units', n_tot) or n_tot)
                    cells.append(_fmt_metric_cell(d['val'], d.get('val_sd'), digits=3, bold=(m in b_set), cov_k=n_sc, cov_n=n_tot, missing=C.MISSING_NE))
                    cells.append(C.MISSING_NA if m == 'ESM-MSR' else _fmt_p_cap(d['p'], d.get('B', B_5c), missing=C.MISSING_NE))
            prev_grp_5c = C.append_grouped_row(rows_5c, prev_grp_5c, m, ' & '.join(cells) + r' \\', n_cols=11)

        cmids_5c = ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(5))
        out_paths.append(write_tex('table_S5c_proteingym_all_models_categories_hr.tex', C.render_table(
            caption_title='All-Model Performance Across the 5 Held-Out ProteinGym Functional Categories',
            caption_body=C.build_standard_caption(
                r"Per-category UniProt-grouped mean Spearman's $\rho$ across the 5 ProteinGym functional categories (176 held-out assays total; see Table~\ref{tab:si_ood_proteingym} for overall macro-average $\rho$ and Pearson's $r$, including all zero-shot ESM3/ESMC models).",
                readout_note=r"Assays sharing a \texttt{UniProt\_ID} are averaged within each category prior to the category mean; all ESM-MSR and ESMC-MSR models use direct dual-view across all 47/47 held-out multi-mutant assays (zero-shot ESMC-600M and ESMC-6B both 47/47; see Table~\ref{tab:si_ood_proteingym}). Orange superscripts mark partial category coverage (e.g.\ 67/70 Organismal Fitness for ESM3-small/medium/large due to 3 $>1{,}800$-aa proteins).",
                bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired (\texttt{{UniProt\_ID}}, Selection Type) $\times$ seed bootstrap ($B={_b_tex(B_5c)}$; uncorrected).",
            ),
            label='tab:si_proteingym_all_models_categories',
            col_spec='@{}l' + 'cc' * 5 + '@{}',
            header_lines=[
                '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for _, t, _, _ in panels_c) + r' \\',
                cmids_5c,
                'Model & ' + ' & '.join([r'$\rho$ & $p$'] * 5) + r' \\',
            ],
            body_rows=rows_5c, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='3.5pt',
        )))

    # 3. ProteinGym LoRA Scale (sigma) Sweep (S5b; standalone single table backing Main Fig. 3c, uniform B=1,000)
    src_3c = pd.read_csv(MAIN_SRC / 'figure3_panel_c_proteingym_sigma_sourcedata.csv')
    held_3c = src_3c[~src_3c['leaked']]
    df_3c_pv = pd.read_csv(MAIN_PVAL / 'figure3c_proteingym_sigma_pvalues.csv')
    has_csd_3c = len(sd_lk.df) > 0 and 'section' in sd_lk.df.columns and (sd_lk.df['section'] == 'pgym_sigma_sweep').any()
    csd_3c = sd_lk.df[sd_lk.df['section'] == 'pgym_sigma_sweep'] if has_csd_3c else pd.DataFrame()
    csd_3c_con = sd_lk.df[sd_lk.df['section'] == 'pgym_sigma_sweep_contrast'] if has_csd_3c else pd.DataFrame()
    cats_5b = [
        ('Stability', 'Stability', 'Stability', 37),
        ('Expression', 'Expression', 'Expression', 18),
        ('Activity', 'Activity', 'Activity', 38),
        ('Binding', 'Binding', 'Binding', 13),
        ('OrganismalFitness', 'OrganismalFitness', r'Org.\ Fitness', 70),
    ]

    def _pv3c_row(cat_prefix: str, msr_lbls: tuple[str, ...], comp_lbl: str) -> dict[str, Any] | None:
        sub = df_3c_pv[
            (df_3c_pv['subset_or_metric'] == f'{cat_prefix}: mean_delta_rho')
            & (df_3c_pv['msr_model'].isin(msr_lbls))
            & (df_3c_pv['comparator'] == comp_lbl)
        ]
        return sub.iloc[0].to_dict() if len(sub) else None

    def _csd3c_row(df_s: pd.DataFrame, sub_key: str, lbls: tuple[str, ...] | None = None) -> dict[str, Any] | None:
        if len(df_s) == 0:
            return None
        s = df_s[df_s['subset'] == sub_key]
        if lbls is not None:
            s = s[s['model'].isin(lbls)]
        return s.iloc[0].to_dict() if len(s) else None

    sig_specs = [
        (0.25, '0.25', ('ESM-MSR (σ=0.25)',)),
        (0.5, '0.5', ('ESM-MSR (σ=0.5)',)),
        (0.75, '0.75', ('ESM-MSR (σ=0.75)',)),
        (1.0, '1.0', ('ESM-MSR (σ=1.0)', 'ESM-MSR (σ=1)')),
    ]
    rows_5b: list[str] = []
    for cat_key, csd_key, cat_disp, n_tot in cats_5b + [('Macro_average_5_categories', 'PG avg', 'Macro average', 176)]:
        if cat_key == 'Macro_average_5_categories':
            rows_5b.append(r'\midrule')
        r_ref10 = _pv3c_row(cat_key, ('ESM-MSR (σ=1.0)', 'ESM-MSR (σ=1)'), 'ESM3-small-open')
        r_zs_c = _csd3c_row(csd_3c, csd_key, ('ESM3-small-open',))
        r0 = _fval(r_zs_c.get('value')) if r_zs_c else (_fval(r_ref10.get('value_comparator')) if r_ref10 else np.nan)
        pr0 = _fval(r_zs_c.get('pearson_r')) if (r_zs_c and pd.notna(r_zs_c.get('pearson_r'))) else (_fval(r_ref10.get('pearson_r_comparator')) if r_ref10 else np.nan)
        sig_recs = []
        for sg_f, sg_s, lbls in sig_specs:
            rc = _csd3c_row(csd_3c, csd_key, lbls)
            if rc is not None:
                rv = _fval(rc.get('value'))
                rsd = _fval(rc.get('value_sd'))
                exj = json.loads(rc['extra_json']) if pd.notna(rc.get('extra_json')) else {}
                drv = _fval(exj.get('delta_rho')) if 'delta_rho' in exj else (rv - r0 if math.isfinite(rv) and math.isfinite(r0) else np.nan)
                p_h = _first_finite(exj, ('p_two_sided_holm_vs_zs', 'p_two_sided_vs_zs'))
                if not math.isfinite(p_h):
                    p_h = _first_finite(rc, ('p_extra', 'p_one_sided'))
                bv = _first_int(rc, ('B',), B_REPORTED)
                if not math.isfinite(pr0) and 'r_baseline' in exj:
                    pr0 = _fval(exj['r_baseline'])
            else:
                rec_sg = _pv3c_row(cat_key, lbls, 'ESM3-small-open')
                rv = _fval(rec_sg.get('value_msr')) if rec_sg else np.nan
                rsd = _first_finite(rec_sg, ('seed_sd_msr', 'value_sd_msr')) if rec_sg else np.nan
                drv = _fval(rec_sg.get('delta_favoring_msr')) if rec_sg else (rv - r0 if math.isfinite(rv) and math.isfinite(r0) else np.nan)
                p_h = _first_finite(rec_sg, ('p_two_sided_holm', 'p_two_sided_uncorrected')) if rec_sg else np.nan
                bv = _first_int(rec_sg, ('B',), B_REPORTED) if rec_sg else B_REPORTED
            if cat_key == 'Macro_average_5_categories':
                n_sc = int(held_3c[f'rho_dep_{sg_f:g}'].notna().sum()) if f'rho_dep_{sg_f:g}' in held_3c.columns else n_tot
            else:
                g_c = held_3c[held_3c['category'] == cat_key]
                n_sc = int(g_c[f'rho_dep_{sg_f:g}'].notna().sum()) if f'rho_dep_{sg_f:g}' in g_c.columns else n_tot
            sig_recs.append((sg_s, rv, rsd, drv, p_h, bv, n_sc))

        r_con = _csd3c_row(csd_3c_con, csd_key)
        if r_con is not None:
            ex_con = json.loads(r_con['extra_json']) if pd.notna(r_con.get('extra_json')) else {}
            p_10_05 = _first_finite(ex_con, ('p_two_sided_holm', 'p_two_sided'))
            if not math.isfinite(p_10_05):
                p_10_05 = _first_finite(r_con, ('p_extra', 'p_one_sided'))
            b_10_05 = _first_int(r_con, ('B',), B_REPORTED)
        else:
            r_10_05 = _pv3c_row(cat_key, ('ESM-MSR (σ=1.0)', 'ESM-MSR (σ=1)'), 'ESM-MSR (σ=0.5)')
            p_10_05 = _first_finite(r_10_05, ('p_two_sided_holm', 'p_two_sided_uncorrected')) if r_10_05 else np.nan
            b_10_05 = _first_int(r_10_05, ('B',), B_REPORTED) if r_10_05 else B_REPORTED

        all_rhos = [r0] + [x[1] for x in sig_recs]
        best_r = max((v for v in all_rhos if math.isfinite(v)), default=np.nan)
        row_lbl = f'{cat_disp} (176)' if cat_key == 'Macro_average_5_categories' else f'{cat_disp} ($n={n_tot}$)'
        cells = [
            row_lbl,
            _fmt_metric_cell(r0, None, digits=3, bold=(math.isfinite(r0) and math.isfinite(best_r) and round(r0, 3) == round(best_r, 3))),
            _fmt_metric_cell(pr0, None, digits=3),
        ]
        for sg_s, rv, rsd, drv, p_h, bv, n_sc in sig_recs:
            cells.append(_fmt_metric_cell(rv, rsd, digits=3, bold=(math.isfinite(rv) and math.isfinite(best_r) and round(rv, 3) == round(best_r, 3)), cov_k=n_sc, cov_n=n_tot))
            cells.append(_fmt_metric_cell(drv, None, digits=3, signed=True))
            cells.append(_fmt_p_cap(p_h, bv))
        cells.append(_fmt_p_cap(p_10_05, b_10_05))
        rows_5b.append(' & '.join(cells) + r' \\')

    cmids_5b = r'\cmidrule(lr){2-3} ' + ' '.join(f'\\cmidrule(lr){{{4 + 3 * i}-{6 + 3 * i}}}' for i in range(4))
    out_paths.append(write_tex('table_S5b_proteingym_sigma_categories_hr.tex', C.render_table(
        caption_title=r'ESM-MSR LoRA Scale ($\sigma$) Sweep Across the 5 Held-Out ProteinGym Functional Categories (Main Fig.~3c)',
        caption_body=(
            r"Per-category UniProt-grouped mean Spearman's $\rho$ (mean $\pm$ SD across $n=3$ seeds), difference $\Delta\rho = \rho_{\sigma} - \rho_{\text{ESM3-small-open}}$, "
            r"and two-sided Holm--Bonferroni-adjusted $p$-values ($m=5$ functional categories per fixed $\sigma$, matching Main Fig.~3c; paired (\texttt{UniProt\_ID}, Selection Type) $\times$ seed bootstrap, $B=1{,}000$) "
            r"comparing ESM-MSR at $\sigma \in \{0.25, 0.5, 0.75, 1.0\}$ against independent-masked zero-shot ESM3-small-open (pLDDT$=1$, no calibration). "
            r"Rightmost column reports Holm-adjusted $p_{\mathrm{Holm}}$ comparing $\sigma=1.0$ vs.\ $\sigma=0.5$. "
            r"All $\sigma$ values cover 176/176 held-out assays with full 3-seed Dual-view coverage across all 47/47 held-out multi-mutant assays. "
            r"Best $\rho$ per row is bolded; see Table~\ref{tab:si_proteingym_all_models_categories} for all comparators and the full zero-shot ESM3/ESMC family."
        ),
        label='tab:si_proteingym_sigma',
        col_spec='@{}l' + 'cc' + 'ccc' * 4 + 'c@{}',
        header_lines=[
            r'{} & \multicolumn{2}{c}{ESM3-small-open} & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{ESM-MSR ($\\sigma={s}$)}}' for _, s, _ in sig_specs) + r' & {} \\',
            cmids_5b,
            r'Category & $\rho$ & $r$ & ' + ' & '.join([r'$\rho$ & $\Delta\rho$ & $p_{\mathrm{Holm}}$'] * 4) + r' & $p_{1.0\text{ vs }0.5}$ \\',
        ],
        body_rows=rows_5b, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='3pt',
    )))

    # 4. Domainome (S5a2; 5 cols)
    rows_dom, _, _ = _build_single_ood(
        'Domainome_heldout_436_domains', 'per_domain_mean_spearman_rho', 'domainome_heldout',
        has_rmse=True, full_units=436, has_singles=True, has_multis=False,
        use_delta_ci=True,
    )
    out_paths.append(write_tex('table_S5a2_ood_domainome_hr.tex', C.render_table(
        caption_title='All-Model Comparison on Held-Out Domainome (436 Domains)',
        caption_body=C.build_standard_caption(
            r"Per-domain mean Spearman's $\rho$, Pearson's $r$, and raw RMSE across all 436 4-part homology-held-out Domainome abundance domains ($n=451{,}569$ single mutants).",
            readout_note=r"Deployed ESM-MSR uses WT-view on singles (Dual-view always shown for comparison).",
            bootstrap_note=rf"Column 95\% CI ($\Delta\rho$) reports two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired domain $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference).",
        ),
        label='tab:si_ood_domainome',
        col_spec='@{}lcccc@{}',
        header_lines=[r'Model & $\rho$ & $r$ & RMSE & 95\% CI ($\Delta\rho$) \\'],
        body_rows=rows_dom, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='5pt',
    )))

    # Helper to load Raw + Tobit-Linked pooled panels from _ood_all_heldout_mgnify_rocklin.csv
    def _load_ood_pooled(bm: str, ds_key: str):
        sub = all_ood_df[all_ood_df['benchmark'] == bm].copy() if len(all_ood_df) else pd.DataFrame()
        if sub.empty:
            return {}, {}, '', B_REPORTED, 0, 0
        null_rows = sub[sub['model'] == '__floor_null__']
        null_str = ''
        if len(null_rows):
            nr = null_rows.iloc[0]
            null_str = (
                f"The $\\Delta G_{{\\mathrm{{WT}}}}$-only Tobit floor null (constant $\\widehat{{\\Delta\\Delta G}}$ passed through the Tobit link) "
                f"achieves pooled $\\rho={nr['linked_rho']:.3f}$, $r={nr['linked_r']:.3f}$, RMSE $={nr['linked_rmse']:.3f}$ kcal/mol. "
            )
        sub = sub[sub['model'] != '__floor_null__']
        B_v = _first_int(sub.iloc[0], ('B',), B_REPORTED)
        n_v = _first_int(sub.iloc[0], ('n_variants',), 0)
        n_s = _first_int(sub.iloc[0], ('n_scaffolds',), 0)
        pan_raw, pan_lnk = {}, {}
        for _, r in sub.iterrows():
            raw_m = str(r['model'])
            if C.is_excluded_model(raw_m):
                continue
            mk = _canon_model(raw_m, multi=False)
            fb = bool(r.get('wt_fallback', False)) if 'wt_fallback' in r and pd.notna(r.get('wt_fallback')) else False
            ns = _first_int(r, ('n_seeds',), 0)
            pan_raw[mk] = _make_panel_entry(
                mk,
                val=_fval(r.get('raw_rho')), val_sd=_first_finite(r, ('raw_rho_sd', 'rho_sd')),
                pearson=_fval(r.get('raw_r')), pearson_sd=_first_finite(r, ('raw_r_sd', 'r_sd')),
                rmse=_fval(r.get('raw_rmse')), rmse_sd=_first_finite(r, ('raw_rmse_sd', 'rmse_sd')),
                p=np.nan if mk == 'ESM-MSR' else _fval(r.get('raw_p')),
                B=B_v, n_seeds=ns, ds_key=ds_key, wt_fallback=fb,
            )
            if bool(r.get('kcal_linkable', False)) and pd.notna(r.get('linked_rho')):
                pan_lnk[mk] = _make_panel_entry(
                    mk,
                    val=_fval(r.get('linked_rho')), val_sd=_first_finite(r, ('linked_rho_sd',)),
                    pearson=_fval(r.get('linked_r')), pearson_sd=_first_finite(r, ('linked_r_sd',)),
                    rmse=_fval(r.get('linked_rmse')), rmse_sd=_first_finite(r, ('linked_rmse_sd',)),
                    p=np.nan if mk == 'ESM-MSR' else _fval(r.get('linked_p')),
                    B=B_v, n_seeds=ns, ds_key=ds_key, wt_fallback=fb,
                )
        return pan_raw, pan_lnk, null_str, B_v, n_v, n_s

    # 5. MGnify All Held-Out (S5a3; 9 cols, deployed mixture + Dual-view always + WT-view only)
    pan_mg_raw, pan_mg_lnk, mg_null, B_mg, n_mg_v, n_mg_s = _load_ood_pooled('MGnify_heldout_all', 'mgnify')
    if pan_mg_raw:
        m_mg = _filter_sort_models(set(pan_mg_raw), has_singles=True, has_multis=True, allow_unlinked=False, allow_sigma0=False, msr_first='ESM-MSR')
        b_rr, b_r1, b_rm1 = _best_clean(pan_mg_raw, m_mg, 'val'), _best_clean(pan_mg_raw, m_mg, 'pearson'), _best_clean(pan_mg_raw, m_mg, 'rmse', higher_is_better=False)
        b_lr, b_r2, b_rm2 = _best_clean(pan_mg_lnk, m_mg, 'val'), _best_clean(pan_mg_lnk, m_mg, 'pearson'), _best_clean(pan_mg_lnk, m_mg, 'rmse', higher_is_better=False)
        rows_mg: list[str] = []
        prev_g: int | None = None
        for m in m_mg:
            dr, dl = pan_mg_raw[m], pan_mg_lnk.get(m)
            cells = [
                _model_cell(m, dr, ds_key='mgnify'),
                _fmt_metric_cell(dr['val'], dr.get('val_sd'), bold=(m in b_rr)),
                _fmt_metric_cell(dr['pearson'], dr.get('pearson_sd'), bold=(m in b_r1)),
                _fmt_metric_cell(dr['rmse'], dr.get('rmse_sd'), bold=(m in b_rm1)),
                C.MISSING_NA if m == 'ESM-MSR' else _fmt_p_cap(dr['p'], B_mg),
            ]
            if dl is not None:
                cells += [
                    _fmt_metric_cell(dl['val'], dl.get('val_sd'), bold=(m in b_lr)),
                    _fmt_metric_cell(dl['pearson'], dl.get('pearson_sd'), bold=(m in b_r2)),
                    _fmt_metric_cell(dl['rmse'], dl.get('rmse_sd'), bold=(m in b_rm2)),
                    C.MISSING_NA if m == 'ESM-MSR' else _fmt_p_cap(dl['p'], B_mg),
                ]
            else:
                cells += [C.MISSING_NA] * 4
            prev_g = C.append_grouped_row(rows_mg, prev_g, m, ' & '.join(cells) + r' \\', n_cols=9)
        mg_fb_models = [m for m in m_mg if pan_mg_raw[m].get('wt_fallback')]
        mg_fb_note = (
            rf" ($^\dagger${', '.join(C.tex_escape(m) for m in mg_fb_models)} fall back to WT-view where multi-mutant dual-view outputs are absent on disk)"
            if mg_fb_models else ''
        )
        out_paths.append(write_tex('table_S5a3_ood_mgnify_all_hr.tex', C.render_table(
            caption_title=rf'All-Model Comparison on MGnify Stability: All Held-Out Variants ({n_mg_s:,} WTs; $n={n_mg_v:,}$)',
            caption_body=C.build_standard_caption(
                rf"Pooled evaluation across 100\% of 4-part homology-held-out MGnify variants ($n={n_mg_v:,}$ across {n_mg_s:,} wild-type scaffolds: 484,534 singles, 127,872 multis), contrasting Raw (unlinked) vs.\ uniformly Tobit-linked ($h(\Delta G_{{\mathrm{{WT}}}}+\widehat{{\Delta\Delta G}})-\Delta G_{{\mathrm{{WT}}}}$) predictions for calibrated kcal/mol models (--- for unitless log-odds models).",
                readout_note=rf"Deployed transfer models use singles-trained versions on singles and multi-mutant versions on multis (ESM-MSR WT/Dual, ESMC-MSR WT/Dual{mg_fb_note}, Mutate Everything Stage 1/2, ThermoMPNN/-D, SPURS/-multi); ProSST uses canonical WT-view additive throughout. " + mg_null.strip(),
                bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ within each block via paired WT-scaffold $\times$ seed bootstrap ($B={_b_tex(B_mg)}$; uncorrected).",
            ),
            label='tab:si_ood_mgnify_all',
            col_spec='@{}lcccccccc@{}',
            header_lines=[
                r'{} & \multicolumn{4}{c}{Raw (Unlinked) Pooled} & \multicolumn{4}{c}{Tobit-Linked Pooled} \\',
                r'\cmidrule(lr){2-5} \cmidrule(lr){6-9}',
                r'Model & $\rho$ & $r$ & RMSE & $p$ & $\rho$ & $r$ & RMSE & $p$ \\',
            ],
            body_rows=rows_mg, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='3.5pt',
        )))

    # 6. MGnify Per-WT >=10 (S5a4; 5 cols — STRICTLY Per-WT rho, r, RMSE, 95% CI(Δρ)!)
    rows_mg10, _, pan_mg10 = _build_single_ood(
        'MGnify_heldout_per_wt', 'per_wt_mean_spearman_rho', 'mgnify',
        has_rmse=True, full_units=0, has_singles=True, has_multis=True,
        allow_unlinked=False, apply_per_wt_tobit=True, use_delta_ci=True,
    )
    mg10_fb_models = [m for m, d in pan_mg10.items() if d.get('wt_fallback')]
    mg10_fb_note = (
        rf" ($^\dagger${', '.join(C.tex_escape(m) for m in mg10_fb_models)} use WT-view fallback)"
        if mg10_fb_models else ''
    )
    out_paths.append(write_tex('table_S5a4_ood_mgnify_ge10_hr.tex', C.render_table(
        caption_title=r'All-Model Comparison on MGnify Stability: Per-WT Subset (5,505 WTs with $\ge 10$ Variants; $n=268{,}161$)',
        caption_body=C.build_standard_caption(
            r"Strictly per-WT mean Spearman's $\rho$, Pearson's $r$, and raw RMSE across the 5,505 4-part homology-held-out MGnify wild-type scaffolds with $\ge 10$ uncensored variants ($n=268{,}161$; 140,307 singles, 127,854 doubles; matching Main Fig.~3b).",
            readout_note=rf"Deployed transfer models use singles-trained versions on singles and multi-mutant versions on multis (ESM-MSR WT/Dual, ESMC-MSR WT/Dual{mg10_fb_note}, Mutate Everything Stage 1/2, ThermoMPNN/-D, SPURS/-multi); ProSST uses canonical WT-view additive throughout. See Table~\ref{{tab:si_ood_mgnify_all}} for cross-scaffold Raw vs.\ Tobit-Linked pooled comparisons across all 140,694 held-out scaffolds.",
            bootstrap_note=rf"Column 95\% CI ($\Delta\rho$) reports two-sided paired 95\% bootstrap confidence intervals on $\Delta\rho = \rho_{{\text{{ESM-MSR}}}} - \rho_{{\text{{model}}}}$ via paired WT-scaffold $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; positive values favor ESM-MSR, intervals excluding zero indicate two-sided nominal separation at $\alpha=0.05$, and --- marks the ESM-MSR reference).",
        ),
        label='tab:si_ood_mgnify_ge10',
        col_spec='@{}lcccc@{}',
        header_lines=[r'Model & Per-WT $\rho$ & Per-WT $r$ & Per-WT RMSE & 95\% CI ($\Delta\rho$) \\'],
        body_rows=rows_mg10, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='5pt',
    )))

    # 7. MERGED Rocklin De Novo Designs: All Held-Out Pooled + Per-WT >=10 (S5a5; 11 cols!)
    pan_rk_raw, pan_rk_lnk, rk_null, B_rk, n_rk_v, n_rk_s = _load_ood_pooled('Rocklin_designs_heldout_all', 'rocklin_denovo')
    _, B_rk10, pan_rk10 = _build_single_ood(
        'Rocklin_designs_heldout_per_wt', 'per_wt_mean_spearman_rho', 'rocklin_denovo',
        has_rmse=True, full_units=0, has_singles=True, has_multis=True,
        allow_unlinked=False, apply_per_wt_tobit=True,
    )
    if pan_rk_raw or pan_rk10:
        m_rk = _filter_sort_models(set(pan_rk_raw) | set(pan_rk10), has_singles=True, has_multis=True, allow_unlinked=False, allow_sigma0=False, msr_first='ESM-MSR')
        b_rr, b_r1, b_rm1 = _best_clean(pan_rk_raw, m_rk, 'val'), _best_clean(pan_rk_raw, m_rk, 'pearson'), _best_clean(pan_rk_raw, m_rk, 'rmse', higher_is_better=False)
        b_lr, b_r2, b_rm2 = _best_clean(pan_rk_lnk, m_rk, 'val'), _best_clean(pan_rk_lnk, m_rk, 'pearson'), _best_clean(pan_rk_lnk, m_rk, 'rmse', higher_is_better=False)
        b_pw = _best_clean(pan_rk10, m_rk, 'val')
        rows_rk: list[str] = []
        prev_g_rk: int | None = None
        for m in m_rk:
            dr, dl, dp = pan_rk_raw.get(m), pan_rk_lnk.get(m), pan_rk10.get(m)
            d_ref = dr or dp
            cells = [_model_cell(m, d_ref, ds_key='rocklin_denovo')]
            if dr is not None:
                cells += [
                    _fmt_metric_cell(dr['val'], dr.get('val_sd'), bold=(m in b_rr)),
                    _fmt_metric_cell(dr['pearson'], dr.get('pearson_sd'), bold=(m in b_r1)),
                    _fmt_metric_cell(dr['rmse'], dr.get('rmse_sd'), bold=(m in b_rm1)),
                    C.MISSING_NA if m == 'ESM-MSR' else _fmt_p_cap(dr['p'], B_rk),
                ]
            else:
                cells += [C.MISSING_NE] * 4
            if dl is not None:
                cells += [
                    _fmt_metric_cell(dl['val'], dl.get('val_sd'), bold=(m in b_lr)),
                    _fmt_metric_cell(dl['pearson'], dl.get('pearson_sd'), bold=(m in b_r2)),
                    _fmt_metric_cell(dl['rmse'], dl.get('rmse_sd'), bold=(m in b_rm2)),
                    C.MISSING_NA if m == 'ESM-MSR' else _fmt_p_cap(dl['p'], B_rk),
                ]
            else:
                cells += [C.MISSING_NA] * 4
            if dp is not None:
                cells += [
                    _fmt_metric_cell(dp['val'], dp.get('val_sd'), bold=(m in b_pw)),
                    C.MISSING_NA if m == 'ESM-MSR' else _fmt_p_cap(dp['p'], dp.get('B', B_rk10)),
                ]
            else:
                cells += [C.MISSING_NE] * 2
            prev_g_rk = C.append_grouped_row(rows_rk, prev_g_rk, m, ' & '.join(cells) + r' \\', n_cols=11)

        out_paths.append(write_tex('table_S5a5_ood_rocklin_all_and_ge10_hr.tex', C.render_table(
            caption_title=rf'All-Model Comparison on Rocklin \textit{{De Novo}} Designs: All Held-Out Pooled ({n_rk_s:,} WTs) and Per-WT $\ge 10$ (618 WTs)',
            caption_body=C.build_standard_caption(
                rf"Combined evaluation on 4-part homology-held-out Rocklin \textit{{de novo}} designs: Raw (unlinked) and uniformly Tobit-linked pooled metrics across all {n_rk_s:,} scaffolds ($n={n_rk_v:,}$; 5,926 singles, 103,655 multis), alongside Per-WT mean $\rho$ on the 618 scaffolds with $\ge 10$ variants ($n=109{{,}}552$; 99.97\% of variants; matching Main Fig.~3b).",
                readout_note=r"Deployed transfer models use singles-trained versions on singles and multi-mutant versions on multis (ESM-MSR WT/Dual, ESMC-MSR WT/Dual, Mutate Everything Stage 1/2, ThermoMPNN/-D, SPURS/-multi; 94.6\% of Rocklin variants are multi-mutants); Rosetta Cartesian $\Delta\Delta G$ is scaled by $1/2.94$. " + rk_null.strip(),
                bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ within each block via paired scaffold $\times$ seed bootstrap ($B={_b_tex(B_rk)}$; uncorrected).",
            ),
            label='tab:si_ood_rocklin_all',
            col_spec='@{}lcccccccccc@{}',
            header_lines=[
                r'{} & \multicolumn{4}{c}{Raw Pooled (623 WTs)} & \multicolumn{4}{c}{Tobit-Linked Pooled (623 WTs)} & \multicolumn{2}{c}{Per-WT $\ge 10$ (618 WTs)} \\',
                r'\cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-11}',
                r'Model & $\rho$ & $r$ & RMSE & $p$ & $\rho$ & $r$ & RMSE & $p$ & $\rho$ & $p$ \\',
            ],
            body_rows=rows_rk, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='3pt',
        )))

    return out_paths


# ======================================================================================
# PART E: PRACTICAL VIRTUAL SCREENING & BIOPHYSICAL PROPERTY GAIN
# ======================================================================================
def build_table_s6_screening_and_ndcg(
    extra_df: pd.DataFrame, tobit_df: pd.DataFrame, sd_lk: CoreSDLookup,
) -> list[Path]:
    """Part E: Paired HR -> Canonical MegaScale (NDCG@96, Property Gain, Screening no-Cys)
    + HR-only External Screening (Domainome, PGym Activity 38, PGym Enzymes 16).
    Deletes Canonical External Screening S47-S49."""
    out_paths: list[Path] = []
    df_nd_can = pd.read_csv(SUPP_SRC / '_canonical_s6c_ndcg_gain.csv')
    df_sc_can = pd.read_csv(SUPP_SRC / '_canonical_s6c_screening.csv')

    def _render_val_p_grid(
        *,
        panels: list[tuple[str, dict[str, dict[str, Any]], int, bool]],
        models: list[str],
        msr_name: str,
        ds_key: str,
        canonical: bool,
        digits: int,
        sub_label: str,
        caption_title: str,
        caption_body: str,
        label: str,
        show_picks_pct: bool = False,
    ) -> str:
        has_6b_p = _has_6b_partial(models, [p for _, p, _, _ in panels], canonical=canonical)
        n_cols = 1 + 2 * len(panels)
        bests = [_best_clean(p, models, 'val', higher_is_better=hib, decimals=digits) for _, p, _, hib in panels]
        body: list[str] = []
        prev_grp: int | None = None
        for m in models:
            d_ref = next((p[m] for _, p, _, _ in panels if m in p), None)
            cells = [_model_cell(m, d_ref, ds_key=ds_key, canonical_megascale=canonical)]
            for idx_p, ((ptitle, pan, B, _), b_set) in enumerate(zip(panels, bests)):
                d = pan.get(m)
                if not d:
                    cells += [C.MISSING_NE, C.MISSING_NE]
                else:
                    pk_sfx = ''
                    if show_picks_pct and idx_p > 0 and math.isfinite(_fval(d.get('picks_pct'))):
                        pk_sfx = f" ({d['picks_pct']:.0f}\\%)"
                    cells.append(_fmt_metric_cell(d['val'], d.get('val_sd'), digits=digits, bold=(m in b_set), extra_suffix=pk_sfx, missing=C.MISSING_NE))
                    is_ref = (
                        C.is_bold_ineligible_reference(m)
                        or _is_identical_view_self_comparison(m, ptitle, d, pan, msr_name)
                    )
                    cells.append(C.MISSING_NA if is_ref else _fmt_p_cap(d['p'], d.get('B', B), missing=C.MISSING_NE))
            prev_grp = C.append_grouped_row(body, prev_grp, m, ' & '.join(cells) + r' \\', n_cols=n_cols, canonical=canonical, has_6b_2of3=has_6b_p)
        cmids = ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(panels)))
        return C.render_table(
            caption_title=caption_title, caption_body=caption_body, label=label,
            col_spec='@{}l' + 'cc' * len(panels) + '@{}',
            header_lines=[
                '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t, _, _, _ in panels) + r' \\',
                cmids,
                'Model & ' + ' & '.join([f'{sub_label} & $p$'] * len(panels)) + r' \\',
            ],
            body_rows=body, use_resizebox=True, fontsize=r'\footnotesize', tabcolsep='3.5pt',
        )

    # --- 1. Rectified NDCG@96: HR -> Canonical (7 cols; drop redundant unlinked) ---
    df_n_hr = pd.read_csv(SUPP_PVAL / '_ndcg96_singles_doubles_pvalues.csv')
    nd_specs = [('ndcg96_rectified_overall', 'Overall'), ('ndcg96_rectified_singles', 'Singles'), ('ndcg96_rectified_doubles', 'Doubles')]
    pans_n_hr, all_mn_hr, msr_n_hr = [], set(), 'ESM-MSR'
    for met, t in nd_specs:
        p, msr, _, _, B = _extract_model_panel(df_n_hr, 'MegaScale_capped_test', met, dataset_key='tsu_capped_test', multi=False, extra_df=extra_df, extra_section='ndcg96_s6a', sd_lk=sd_lk)
        msr_n_hr = msr
        pans_n_hr.append((t, p, B, True))
        all_mn_hr.update(p.keys())
    m_n_hr = _filter_sort_models(all_mn_hr, has_singles=True, has_multis=True, allow_unlinked=False, allow_sigma0=False, msr_first=msr_n_hr)
    out_paths.append(write_tex('table_S6a1_megascale_ndcg96_hr.tex', _render_val_p_grid(
        panels=pans_n_hr, models=m_n_hr, msr_name=msr_n_hr, ds_key='tsu_capped_test', canonical=False, digits=3, sub_label='NDCG',
        caption_title='Homology-Restricted MegaScale Test Rectified NDCG@96',
        caption_body=C.build_standard_caption(
            r"Mean per-domain rectified NDCG@96 (relevance $\max(\Delta\Delta G, 0)$) across the 33 HR MegaScale test domains (8 domains with $\ge 1$ stabilizing double for Doubles).",
            readout_note=r"Within-domain top-96 ranking is invariant to the monotonic Tobit observation link (ESM-MSR [unlinked] is identical and omitted).",
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \text{{NDCG@96}}_{{\text{{ESM-MSR}}}} > \text{{NDCG@96}}_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; uncorrected).",
            leak_note=C.LEAK_NOTE_MAIN_ONLY,
        ),
        label='tab:si_megascale_ndcg96',
    )))

    pans_n_c, all_mn_c, msr_n_c, B_nc, nu_ov_c, nu_db_c = [], set(), 'ESM-MSR', B_REPORTED, 28, 12
    for met, t in nd_specs:
        p, msr, nu, _, B = _load_extra_only_panel(df_nd_can, 'megasplits_s6c_ndcg', 'MegaScale_mega_splits_test', met, dataset_key='tsuboyama_mega_test', multi=False, canonical_megascale=True, sd_lk=sd_lk)
        msr_n_c, B_nc = msr, B
        if met == 'ndcg96_rectified_overall' and nu:
            nu_ov_c = nu
        elif met == 'ndcg96_rectified_doubles' and nu:
            nu_db_c = nu
        pans_n_c.append((t, p, B, True))
        all_mn_c.update(p.keys())
    m_n_c = _filter_sort_models(all_mn_c, has_singles=True, has_multis=True, allow_unlinked=False, allow_sigma0=False, allow_published_canonical=True, msr_first=msr_n_c)
    out_paths.append(write_tex('table_S6a1_megascale_ndcg96_canonical.tex', _render_val_p_grid(
        panels=pans_n_c, models=m_n_c, msr_name=msr_n_c, ds_key='tsuboyama_mega_test', canonical=True, digits=3, sub_label='NDCG',
        caption_title='Canonical MegaScale Test Rectified NDCG@96',
        caption_body=C.build_standard_caption(
            rf"Mean per-domain rectified NDCG@96 across the {nu_ov_c} Canonical MegaScale (\texttt{{mega\_splits}}) test domains ({nu_db_c} domains with $\ge 1$ stabilizing double).",
            readout_note=r"Canonical-split transfer models (incl.\ published ThermoMPNN[-D] [3-member ensemble] and SPURS[-multi] [$n=1$] paired beneath our retrains) share internal train--test homology (\texttt{P.06 H.22 h.09}) and remain eligible for clean bolding; within-domain ranking is invariant to the monotonic Tobit link.",
            metrics_note=CANONICAL_METRICS_NOTE,
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \text{{NDCG@96}}_{{\text{{ESM-MSR}}}} > \text{{NDCG@96}}_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_nc)}$; uncorrected).",
        ),
        label='tab:si_megasplits_ndcg96',
    )))

    # --- 2. Property Gain @ k=96: HR -> Canonical (11 cols; add missing HR Oracle!) ---
    df_4a_hr = pd.read_csv(MAIN_PVAL / 'figure4a_property_gain_pvalues.csv')
    pg4_specs = [
        ('Total rectified gain @ k=96 (sum over 4 quadrants)', r'Total Gain ($k=96$)'),
        ('Δ hydrophobicity ≤ 0 & relative ASA ≤ 0.5', r'$\Delta H\le 0$, Buried'),
        ('Δ hydrophobicity ≤ 0 & relative ASA > 0.5', r'$\Delta H\le 0$, Surface'),
        ('Δ hydrophobicity > 0 & relative ASA ≤ 0.5', r'$\Delta H>0$, Buried'),
        ('Δ hydrophobicity > 0 & relative ASA > 0.5', r'$\Delta H>0$, Surface'),
    ]
    pans_g_hr, all_mg_hr, msr_g_hr = [], set(), 'ESM-MSR'
    for met, t in pg4_specs:
        p, msr, _, _, B = _extract_model_panel(df_4a_hr, 'MegaScale_capped_test_singles_k96', met, dataset_key='tsu_capped_test', extra_df=extra_df, extra_section='property_gain_s6a', sd_lk=sd_lk)
        # Hydrate HR Oracle (top 96 per domain) + Picks% from _core_models_seed_sds.csv
        if 'Oracle (top 96 per domain)' not in p:
            rec_or = sd_lk.get('MegaScale_capped_test_singles_k96', met, 'Oracle (top 96 per domain)') or sd_lk.get('MegaScale_capped_test_singles_k96', met, 'Top 96 per Domain')
            if rec_or:
                p['Oracle (top 96 per domain)'] = _make_panel_entry(
                    'Oracle (top 96 per domain)',
                    val=_first_finite(rec_or, ('value', 'mean', 'gain')),
                    picks_pct=sd_lk.get_picks_pct(met, 'Oracle (top 96 per domain)'),
                )
        msr_g_hr = msr
        pans_g_hr.append((t, p, B, True))
        all_mg_hr.update(p.keys())
    m_g_hr = _filter_sort_models(all_mg_hr, has_singles=True, has_multis=False, allow_unlinked=False, allow_sigma0=False, msr_first=msr_g_hr)
    has_picks_hr = any(math.isfinite(_fval(pan.get(m, {}).get('picks_pct'))) for _, pan, _, _ in pans_g_hr[1:] for m in m_g_hr)
    out_paths.append(write_tex('table_S6a2_property_gain_hr.tex', _render_val_p_grid(
        panels=pans_g_hr, models=m_g_hr, msr_name=msr_g_hr, ds_key='tsu_capped_test', canonical=False, digits=2, sub_label='Gain',
        caption_title=r'Rectified Stabilizing Gain Across Hydrophobicity $\times$ Solvent-Accessibility Quadrants on Homology-Restricted MegaScale ($k=96$)',
        caption_body=C.build_standard_caption(
            r"Mean per-domain rectified stabilizing gain ($\sum\max(0,\Delta\Delta G)$, kcal/mol) among the top $k=96$ predicted single mutants across 33 HR MegaScale test domains, partitioned by hydrophobicity change ($\Delta H$) and relative solvent accessibility (ASA; Main Fig.~4a).",
            readout_note=(r"Parenthesized percentages report the fraction of top-96 picks falling in each quadrant. " if has_picks_hr else "")
            + r"Top-96 ranking is invariant to the monotonic Tobit link; Oracle (top 96 per domain) is an upper-bound reference excluded from bolding.",
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \text{{Gain}}_{{\text{{ESM-MSR}}}} > \text{{Gain}}_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_REPORTED)}$; uncorrected).",
            leak_note=C.LEAK_NOTE_MAIN_ONLY,
        ),
        label='tab:si_property_gain', show_picks_pct=has_picks_hr,
    )))

    pans_g_c, all_mg_c, msr_g_c, B_gc, nu_gc = [], set(), 'ESM-MSR', B_REPORTED, 28
    for met, t in pg4_specs:
        p, msr, nu, _, B = _load_extra_only_panel(df_nd_can, 'megasplits_s6c_gain', 'MegaScale_mega_splits_singles_k96', met, dataset_key='tsuboyama_mega_test', canonical_megascale=True, sd_lk=sd_lk)
        msr_g_c, B_gc = msr, B
        if nu:
            nu_gc = nu
        pans_g_c.append((t, p, B, True))
        all_mg_c.update(p.keys())
    m_g_c = _filter_sort_models(all_mg_c, has_singles=True, has_multis=False, allow_unlinked=False, allow_sigma0=False, allow_published_canonical=True, msr_first=msr_g_c)
    has_picks_c = any(math.isfinite(_fval(pan.get(m, {}).get('picks_pct'))) for _, pan, _, _ in pans_g_c[1:] for m in m_g_c)
    out_paths.append(write_tex('table_S6a2_property_gain_canonical.tex', _render_val_p_grid(
        panels=pans_g_c, models=m_g_c, msr_name=msr_g_c, ds_key='tsuboyama_mega_test', canonical=True, digits=2, sub_label='Gain',
        caption_title=r'Rectified Stabilizing Gain Across Hydrophobicity $\times$ Solvent-Accessibility Quadrants on Canonical MegaScale ($k=96$)',
        caption_body=C.build_standard_caption(
            rf"Mean per-domain rectified stabilizing gain ($\sum\max(0,\Delta\Delta G)$, kcal/mol) among the top $k=96$ predicted single mutants across {nu_gc} Canonical MegaScale (\texttt{{mega\_splits}}) test domains.",
            readout_note=(r"Parenthesized percentages report the fraction of top-96 picks falling in each quadrant. " if has_picks_c else "")
            + r"Canonical-split transfer models (incl.\ published ThermoMPNN [3-member ensemble] and SPURS [$n=1$] paired beneath our retrains) remain eligible for clean bolding; Oracle (top 96 per domain) is an upper-bound reference excluded from bolding.",
            metrics_note=CANONICAL_METRICS_NOTE,
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \text{{Gain}}_{{\text{{ESM-MSR}}}} > \text{{Gain}}_{{\text{{model}}}}$ via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_gc)}$; uncorrected).",
        ),
        label='tab:si_megasplits_property_gain', show_picks_pct=has_picks_c,
    )))

    # --- 3. Practical Screening: MegaScale no-Cys (Paired HR -> Canonical) + HR External ONLY ---
    df_4b_hr = pd.read_csv(MAIN_PVAL / 'figure4bcd_screening_pvalues.csv')
    ms_mets = [
        ('hit_rate_gt_0.5@K=1', r'Hit$>0.5$ @$K$=1', True),
        ('hit_rate_gt_0.5@K=10', r'Hit$>0.5$ @$K$=10', True),
        ('hit_rate_gt_0.5@K=50', r'Hit$>0.5$ @$K$=50', True),
        ('hit_rate_gt_0.5@mean_7_budgets', r'Hit$>0.5$ 7-$K$ avg.', True),
        ('P_at_least_one_hit@K=10', r'$P(\ge 1)$ @$K$=10', True),
        ('P_at_least_one_hit@K=50', r'$P(\ge 1)$ @$K$=50', True),
        ('P_at_least_one_hit@mean_7_budgets', r'$P(\ge 1)$ 7-$K$ avg.', True),
    ]
    dom_mets = [
        ('hit_rate_gt_WT@K=1', r'Hit$>$WT @$K$=1', True),
        ('hit_rate_gt_WT@K=10', r'Hit$>$WT @$K$=10', True),
        ('hit_rate_gt_WT@K=50', r'Hit$>$WT @$K$=50', True),
        ('hit_rate_gt_WT@mean_7_budgets', r'Hit$>$WT 7-$K$ avg.', True),
        ('P_at_least_one_hit@K=10', r'$P(\ge 1)$ @$K$=10', True),
        ('P_at_least_one_hit@K=50', r'$P(\ge 1)$ @$K$=50', True),
        ('P_at_least_one_hit@mean_7_budgets', r'$P(\ge 1)$ 7-$K$ avg.', True),
    ]
    pg_mets = [
        ('harm_rate_lt_WT_minus_0.5SD@K=1', r'Harm @$K$=1', False),
        ('harm_rate_lt_WT_minus_0.5SD@K=10', r'Harm @$K$=10', False),
        ('harm_rate_lt_WT_minus_0.5SD@K=20', r'Harm @$K$=20', False),
        ('harm_rate_lt_WT_minus_0.5SD@K=50', r'Harm @$K$=50', False),
        ('harm_rate_lt_WT_minus_0.5SD@K=100', r'Harm @$K$=100', False),
        ('harm_rate_lt_WT_minus_0.5SD@mean_7_budgets', r'Harm 7-$K$ avg.', False),
    ]

    hr_screen_cfgs = [
        ('table_S6b1_screening_megascale_nocys_hr.tex', 'tab:si_screening_megascale_nocys',
         'Figure4b_MegaScale_singles_nocys', 'tsu_capped_test',
         'Practical Library Screening on Homology-Restricted MegaScale Singles (33 Domains, no-Cys)',
         ms_mets, r'Top-$K$ stabilizing hit rate ($\Delta\Delta G>0.5$ kcal/mol) across 33 HR MegaScale test domains and probability of at least one hit $P(\ge 1)$ across the 32 hit-containing domains (cysteine substitutions excluded; 7-$K$ avg.\ averages equally over $K\in\{1,3,5,10,20,50,100\}$; Main Fig.~4b--c).',
         r'paired domain-cluster $\times$ seed bootstrap'),
        ('table_S6b2_screening_domainome_hr.tex', 'tab:si_screening_domainome',
         'Figure4c_Domainome_heldout_singles', 'domainome_heldout',
         'Practical Library Screening on Held-Out Domainome (436 Domains)',
         dom_mets, r'Top-$K$ abundance hit rate ($\text{abundance}>\text{WT}$) and probability of at least one hit $P(\ge 1)$ across 436 4-part homology-held-out Domainome domains (all 436 hit-containing; 7-$K$ avg.\ averages equally over $K\in\{1,3,5,10,20,50,100\}$; Main Fig.~4d--e).',
         r'paired domain $\times$ seed bootstrap'),
        ('table_S6b3_screening_pgym_activity_hr.tex', 'tab:si_screening_pgym_activity',
         'Figure4d_PGym_Activity_all_38', 'proteingym_heldout',
         'Practical Library Screening Harm Rates on Held-Out ProteinGym Activity (38 Assays)',
         pg_mets, r'Top-$K$ deleterious harm rate ($\text{activity}<\text{WT}-0.5\text{ SD}$, lower is better) across all 38 4-part homology-held-out ProteinGym Activity assays (7-$K$ avg.\ averages equally over $K\in\{1,3,5,10,20,50,100\}$; Main Fig.~4f).',
         r'paired \texttt{UniProt\_ID} $\times$ seed bootstrap'),
        ('table_S6b4_screening_pgym_enzymes_hr.tex', 'tab:si_screening_pgym_enzymes',
         'Figure4d_PGym_Activity_enzymes_16', 'proteingym_heldout',
         'Practical Library Screening Harm Rates on Held-Out ProteinGym Enzymes (16 Assays)',
         pg_mets, r'Top-$K$ deleterious harm rate ($\text{activity}<\text{WT}-0.5\text{ SD}$, lower is better) across the 16 4-part homology-held-out ProteinGym Enzyme Activity assays (7-$K$ avg.\ averages equally over $K\in\{1,3,5,10,20,50,100\}$; Main Fig.~4g).',
         r'paired \texttt{UniProt\_ID} $\times$ seed bootstrap'),
    ]

    for fname, lbl, bm_key, ds_k, title, met_list, desc, boot_unit in hr_screen_cfgs:
        pans_s, all_ms, msr_s = [], set(), 'ESM-MSR'
        for met, label_m, hib in met_list:
            p, msr, _, _, B = _extract_model_panel(df_4b_hr, bm_key, met, dataset_key=ds_k, extra_df=extra_df, extra_section='screening_s6b_extra', sd_lk=sd_lk)
            if bm_key == 'Figure4b_MegaScale_singles_nocys':
                _apply_tobit_overrides(p, msr, tobit_df, 'screening_s6b_rates', bm_key, met, dataset_key=ds_k)
            msr_s = msr
            pans_s.append((label_m, p, B, hib))
            all_ms.update(p.keys())
        m_s = _filter_sort_models(all_ms, has_singles=True, has_multis=False, allow_unlinked=False, allow_sigma0=False, msr_first=msr_s)
        out_paths.append(write_tex(fname, _render_val_p_grid(
            panels=pans_s, models=m_s, msr_name=msr_s, ds_key=ds_k, canonical=False, digits=3, sub_label='Rate',
            caption_title=title,
            caption_body=C.build_standard_caption(
                desc,
                readout_note=r"Top-$K$ screening rates evaluate single-mutant WT-view predictions (top-$K$ ranking is invariant to the monotonic Tobit link).",
                bootstrap_note=rf"One-sided $p$-values test ESM-MSR superiority via {boot_unit} ($B={_b_tex(B_REPORTED)}$; uncorrected).",
                leak_note=C.LEAK_NOTE_MAIN_ONLY,
            ),
            label=lbl,
        )))

        # Immediately emit Canonical MegaScale no-Cys counterpart right after HR MegaScale no-Cys!
        if bm_key == 'Figure4b_MegaScale_singles_nocys':
            pans_sc, all_msc, msr_sc, B_sc = [], set(), 'ESM-MSR', B_REPORTED
            for met, label_m, hib in ms_mets:
                p, msr, _, _, B = _load_extra_only_panel(
                    df_sc_can, 'megasplits_s6c_screen', 'Canonical_MegaScale_singles_nocys', met,
                    dataset_key='tsuboyama_mega_test', canonical_megascale=True, msr_ref='ESM-MSR', sd_lk=sd_lk,
                )
                msr_sc, B_sc = msr, B
                pans_sc.append((label_m, p, B, hib))
                all_msc.update(p.keys())
            m_sc = _filter_sort_models(all_msc, has_singles=True, has_multis=False, allow_unlinked=False, allow_sigma0=False, allow_published_canonical=True, msr_first=msr_sc)
            out_paths.append(write_tex('table_S6b1_screening_megascale_nocys_canonical.tex', _render_val_p_grid(
                panels=pans_sc, models=m_sc, msr_name=msr_sc, ds_key='tsuboyama_mega_test', canonical=True, digits=3, sub_label='Rate',
                caption_title='Practical Library Screening on Canonical MegaScale Singles (28 Domains, no-Cys)',
                caption_body=C.build_standard_caption(
                    r"Top-$K$ stabilizing hit rate ($\Delta\Delta G>0.5$ kcal/mol) across the 28 Canonical MegaScale (\texttt{mega\_splits}) test domains and probability of at least one hit $P(\ge 1)$ across the 26 hit-containing domains (cysteine substitutions excluded; 7-$K$ avg.\ averages equally over $K\in\{1,3,5,10,20,50,100\}$).",
                    readout_note=r"Canonical-split transfer models (incl.\ published ThermoMPNN [3-member ensemble] and SPURS [$n=1$] paired beneath our retrains) remain eligible for clean bolding; top-$K$ ranking is invariant to the monotonic Tobit link.",
                    metrics_note=CANONICAL_METRICS_NOTE,
                    bootstrap_note=rf"One-sided $p$-values test ESM-MSR superiority via paired domain-cluster $\times$ seed bootstrap ($B={_b_tex(B_sc)}$; uncorrected).",
                ),
                label='tab:si_megasplits_screening_megascale_nocys',
            )))

    return out_paths


# ======================================================================================
# PART F: TABLES S1a & S1b — ABLATIONS (PRUNED, FIXED DEPLOYED READOUT, LONGTABLE)
# ======================================================================================
FIG3A_SINGLES_7 = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754']
UNLINKED_ABLATION_ARMS = {'FINAL_p0_naive_norank', 'FINAL_p0_mse', 'FINAL_p0_naive', 'FINAL_p0_unlinked'}
ARM_TOBIT_FLOORS: dict[str, tuple[float, float]] = {
    'FINAL_p0_deepfloor': (-1.0, 1.0),
    'FINAL_p0_floor0': (0.0, 0.5),
    'FINAL_p0_tobit05': (0.5, 1.0),
}
_SIGMOID_HEAD_CACHE: dict[tuple[str, int], tuple[float, float, float, float]] = {}


def _load_sigmoid_head_params(fam: str, seed: int) -> tuple[float, float, float, float] | None:
    key = (fam, int(seed))
    if key in _SIGMOID_HEAD_CACHE:
        return _SIGMOID_HEAD_CACHE[key]
    ckpt_p = next(
        (
            cand
            for ckpt_sub in ('checkpoints', 'final_checkpoints')
            for cand in (resolve_family_dir(ROOT / ckpt_sub, fam) / f's{seed}' / 'best.ckpt',)
            if cand.exists()
        ),
        resolve_family_dir(ROOT / 'checkpoints', fam) / f's{seed}' / 'best.ckpt',
    )
    if not ckpt_p.exists():
        return None
    import torch
    ckpt = torch.load(ckpt_p, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    if 'range_head.log_slope' not in sd or 'range_head.center' not in sd:
        return None
    hp = ckpt.get('hyper_parameters', {})
    lo = float(hp.get('sigmoid_range_lo', -1.0))
    hi = float(hp.get('sigmoid_range_hi', 5.0))
    slope = float(math.exp(float(sd['range_head.log_slope'].detach().cpu().item())))
    center = float(sd['range_head.center'].detach().cpu().item())
    _SIGMOID_HEAD_CACHE[key] = (lo, hi, slope, center)
    return _SIGMOID_HEAD_CACHE[key]


def _obs_link_for_arm(fam: str, seed: int, tobit_params: dict[str, float] | None = None):
    if fam in UNLINKED_ABLATION_ARMS:
        return None
    if fam == 'FINAL_p0_sigmoid_mse':
        params = _load_sigmoid_head_params(fam, seed)
        if params is None:
            return None
        lo, hi, slope, center = params
        return lambda z, _lo=lo, _hi=hi, _s=slope, _c=center: _lo + (_hi - _lo) / (1.0 + np.exp(-np.clip(_s * (z - _c), -60.0, 60.0)))
    tp = tobit_params if tobit_params is not None else _tobit_params_for_arm(fam)
    return tobit_link(**tp)


def _tobit_params_for_arm(fam: str) -> dict[str, float]:
    if fam in ARM_TOBIT_FLOORS:
        mu_f, sigma_f = ARM_TOBIT_FLOORS[fam]
        return {**TOBIT, 'mu_f': mu_f, 'sigma_f': sigma_f}
    return dict(TOBIT)


_MGNIFY_SPINE_CACHE: dict[tuple[str, str], pd.DataFrame] = {}


def _load_heldout_mgnify_spine(run: str, src_name: str) -> pd.DataFrame:
    key = (run, src_name)
    if key in _MGNIFY_SPINE_CACHE:
        return _MGNIFY_SPINE_CACHE[key]
    excl = set(heldout_excluded(src_name))
    pkl_path = WT_SI / 'analysis/cache' / f'frame_mgnify_FINAL_p0_{run}_s123.pkl'
    if not pkl_path.exists():
        pkl_path = ROOT / 'repo/analysis/cache' / f'frame_mgnify_FINAL_p0_{run}_s123.pkl'
    with open(pkl_path, 'rb') as fh:
        fr = pickle.load(fh)
    sp = fr.spine
    m = sp['use'].to_numpy() & (~sp['code_wt'].astype(str).isin(excl).to_numpy())
    n_mut = sp.loc[m, 'n_mut'].to_numpy(int) if 'n_mut' in sp.columns else (sp.loc[m, 'mut'].astype(str).str.count(':').to_numpy(int) + 1)
    df_out = pd.DataFrame({
        'uid': sp.loc[m, 'id'].astype(str).to_numpy(),
        'dG_wt': sp.loc[m, 'dG_wt'].to_numpy(float),
        'y': sp.loc[m, 'y'].to_numpy(float),
        'n_mut': n_mut,
    }).set_index('uid')
    _MGNIFY_SPINE_CACHE[key] = df_out
    return df_out


def _score_mgnify_task(args: tuple[str, str, str, str, tuple[str, ...], str, bool]) -> tuple[str, str, dict[str, tuple[float, float, int]]]:
    """Score MGnify/Rocklin ablations with TRUE deployed WT-on-singles + Dual-view-on-multis readout."""
    base_dir_s, fam, run, colkey, heads, src_name, want_unlinked = args
    base_dir = Path(base_dir_s)
    spine = _load_heldout_mgnify_spine(run, src_name)
    dg_ok = spine['dG_wt'].to_numpy(float)
    y_ok = spine['y'].to_numpy(float)
    n1_mask = (spine['n_mut'].to_numpy(int) == 1)
    target_uids = spine.index

    by_head: dict[str, list[float]] = {h: [] for h in heads}
    by_head['deployed'] = []
    by_head_un: dict[str, list[float]] = {'deployed': []} if want_unlinked else {}

    for s in (1, 2, 3):
        p = resolve_family_dir(base_dir, fam) / f's{s}' / run / 'predictions.csv.gz'
        if not p.exists():
            continue
        h_link = _obs_link_for_arm(fam, s)
        hdr = set(pd.read_csv(p, nrows=0).columns)
        avail_heads = [h for h in heads if h in hdr]
        if not avail_heads:
            continue
        df = pd.read_csv(p, usecols=['uid'] + avail_heads, low_memory=False)
        df['uid'] = df['uid'].astype(str)
        df = df.set_index('uid').reindex(target_uids)

        arrs = {h: df[h].to_numpy(float) for h in avail_heads}
        # True deployed mixture: WT-view on singles, Dual-view (combined_pred) on multis
        if fam in ALWAYS_COMB_FAMS and 'combined_pred' in arrs:
            dep = arrs['combined_pred']
        elif 'wt_lora_pred' in arrs and 'combined_pred' in arrs:
            cb = arrs['combined_pred']
            wt = arrs['wt_lora_pred']
            dep = np.where(n1_mask, wt, np.where(np.isfinite(cb), cb, wt))
        elif 'wt_lora_pred' in arrs:
            dep = arrs['wt_lora_pred']
        else:
            dep = arrs['combined_pred']

        ok_d = np.isfinite(dep) & np.isfinite(y_ok) & np.isfinite(dg_ok)
        if ok_d.sum() >= 3:
            sc_d = (h_link(dg_ok[ok_d] + dep[ok_d]) - dg_ok[ok_d]) if h_link is not None else dep[ok_d]
            by_head['deployed'].append(float(spearmanr(sc_d, y_ok[ok_d]).statistic))
            if want_unlinked:
                by_head_un['deployed'].append(float(spearmanr(dep[ok_d], y_ok[ok_d]).statistic))

        for h in avail_heads:
            pred = arrs[h]
            ok = np.isfinite(pred) & np.isfinite(y_ok) & np.isfinite(dg_ok)
            if ok.sum() >= 3:
                scored = (h_link(dg_ok[ok] + pred[ok]) - dg_ok[ok]) if h_link is not None else pred[ok]
                by_head[h].append(float(spearmanr(scored, y_ok[ok]).statistic))

    out: dict[str, tuple[float, float, int]] = {}
    for h, vals in by_head.items():
        if vals:
            out[h] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, len(vals))
    for h, vals in by_head_un.items():
        if vals:
            out[f'{h}_unlinked'] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, len(vals))

    if 'sigma0.5' in base_dir_s:
        tag = 'FINAL_p0_s05' if fam == 'FINAL_p0' else f'{fam}_s05'
    elif fam == 'FINAL_p1_unmasked':
        tag = 'FINAL_p1@unmasked'
    elif fam == 'FINAL_p0_independent':
        tag = 'FINAL_p0@independent'
    else:
        tag = fam
    return tag, colkey, out


def _load_mgnify_rocklin_ablations() -> dict[str, dict[str, tuple[float, float, int]]]:
    fams = [
        'FINAL_p0', 'FINAL_p0_independent', 'FINAL_p1', 'FINAL_p1_unmasked', 'FINAL_p1_marg', 'FINAL_p1_naive_marg',
        'FINAL_p0_pw0', 'FINAL_p0_norank', 'FINAL_p0_noreg', 'FINAL_p0_rcthr0',
        'FINAL_p0_norange', 'FINAL_p0_naive_norank', 'FINAL_p0_sigmoid_mse', 'FINAL_p0_noposttf', 'FINAL_p0_notf',
        'FINAL_p0_deepfloor', 'FINAL_p0_floor0', 'FINAL_p0_tobit05',
        'FINAL_p0_noseqhwm', 'FINAL_p0_nocal', 'FINAL_p0_wtr1', 'FINAL_p0_wtr16', 'FINAL_p0_r2a4', 'FINAL_p0_r1a2', 'FINAL_p0_r32a32',
        'FINAL_p0_shared', 'FINAL_p0_res_mt_r2a4', 'FINAL_p0_last4', 'FINAL_p0_qkv_outproj', 'FINAL_p0_mlp_probe',
        'FINAL_p0_frozen_nn', 'FINAL_p0_frozen_antisym',
        'FINAL_p0_seqonly', 'FINAL_p0_struct_span30', 'FINAL_p0_plddt1', 'FINAL_p0_plddt_infer', 'FINAL_p0_halfdata', 'FINAL_p0_mega',
    ]
    tasks = []
    for run, src_name, colkey in (('all', 'mgnify', 'mgnify'), ('rdenovo', 'rocklin_denovo', 'rocklin')):
        for fam in fams:
            heads = ('wt_lora_pred', 'combined_pred', 'mt_lora_pred') if fam == 'FINAL_p0' else ('wt_lora_pred', 'combined_pred')
            tasks.append((str(ROOT / 'final_mgnify'), fam, run, colkey, heads, src_name, fam == 'FINAL_p0'))
        sig05_dir = ROOT / 'final_mgnify_sigma0.5'
        if resolve_family_dir(sig05_dir, 'FINAL_p0').is_dir():
            tasks.append((str(sig05_dir), 'FINAL_p0', run, colkey, ('wt_lora_pred', 'combined_pred'), src_name, False))

    res: dict[str, dict[str, tuple[float, float, int]]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for tag, colkey, sc in ex.map(_score_mgnify_task, tasks):
            if 'deployed' in sc:
                res.setdefault(tag, {})[colkey] = sc['deployed']
            if tag == 'FINAL_p0':
                if 'combined_pred' in sc:
                    res.setdefault('FINAL_p0_comb', {})[colkey] = sc['combined_pred']
                if 'wt_lora_pred' in sc:
                    res.setdefault('FINAL_p0_WT', {})[colkey] = sc['wt_lora_pred']
                if 'mt_lora_pred' in sc:
                    res.setdefault('FINAL_p0_MT', {})[colkey] = sc['mt_lora_pred']
                if 'deployed_unlinked' in sc:
                    res.setdefault('FINAL_p0_unlinked', {})[colkey] = sc['deployed_unlinked']

    h_link = tobit_link(**TOBIT)
    for run, src_name, colkey in (('all', 'mgnify', 'mgnify'), ('rdenovo', 'rocklin_denovo', 'rocklin')):
        spine = _load_heldout_mgnify_spine(run, src_name)
        dg_ok, y_ok, uids = spine['dG_wt'].to_numpy(float), spine['y'].to_numpy(float), spine.index
        for tag, mname, use_t in (('FINAL_p0_s0', MSR_S0_NAME, True), ('ESM3_small_open', ESM3_SO_NAME, False)):
            arr = load_mgnify_rocklin_pred(mname, src_name, uids)
            if isinstance(arr, tuple):
                arr = arr[0]
            if arr is not None:
                ok = np.isfinite(arr) & np.isfinite(y_ok) & np.isfinite(dg_ok)
                if ok.sum() >= 3:
                    scored = (h_link(dg_ok[ok] + arr[ok]) - dg_ok[ok]) if use_t else arr[ok]
                    res.setdefault(tag, {})[colkey] = (float(spearmanr(scored, y_ok[ok]).statistic), np.nan, 0)
    return res


def _pred_path_for_s1(split_dir: str, fam: str, tag: str, seed: int, root_base: Path | None = None) -> Path | None:
    base_root = root_base if root_base is not None else (ROOT / 'final_bench/predictions')
    for ckpt_sub in ('checkpoints', 'final_checkpoints'):
        sub = base_root / split_dir / ckpt_sub
        if sub.is_dir():
            d = resolve_family_dir(sub, fam) / f's{seed}'
            for name in (f'best.ckpt_{tag}_predictions.csv', f'best.ckpt_{tag.replace("unmasked", "skip_reverse_unmasked")}_predictions.csv'):
                p = d / name
                if p.exists():
                    return p
    return None


def _compute_megascale_deployed_overall(
    split_dir: str, fam: str, tag: str, seeds: tuple[int, ...] = (1, 2, 3),
    use_tobit: bool = True, ctx_for_doubles: bool = False, tobit_params: dict[str, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    ov_vals, sng_vals, dbl_vals = [], [], []
    for seed in seeds:
        h_link = _obs_link_for_arm(fam, seed, tobit_params=tobit_params) if use_tobit else None
        p = _pred_path_for_s1(split_dir, fam, tag, seed)
        if p is None:
            continue
        df = pd.read_csv(p, low_memory=False)
        use = np.isfinite(df['ddG_ML'].to_numpy(float)) & (df['cens'].to_numpy(float) == 0)
        df = df.loc[use].reset_index(drop=True)
        y = df['ddG_ML'].to_numpy(float)
        dg = df['dG_ML'].to_numpy(float) - y
        n_mut = df['mut_type'].astype(str).str.count(':').to_numpy(int) + 1
        wt = df['combined_pred'].to_numpy(float) if fam in ALWAYS_COMB_FAMS else df['wt_lora_pred'].to_numpy(float)
        cb = df['combined_pred'].to_numpy(float)
        if ctx_for_doubles:
            p_ctx = _pred_path_for_s1(split_dir, fam, tag, seed, root_base=ROOT / 'final_ctx/predictions')
            if p_ctx is None:
                continue
            dc = pd.read_csv(p_ctx, usecols=['id', 'combined_pred'], low_memory=False).drop_duplicates('id')
            cb = df[['id']].merge(dc, on='id', how='left')['combined_pred'].to_numpy(float)
        dep = np.where(n_mut == 1, wt, cb)
        if h_link is not None:
            dep = h_link(dg + dep) - dg
            wt_s = h_link(dg + wt) - dg
            cb_s = h_link(dg + cb) - dg
        else:
            wt_s, cb_s = wt, cb
        grp = df['code_wt'].astype(str).to_numpy()

        def _mean_dom(arr: np.ndarray, mask: np.ndarray) -> float:
            rs = []
            for g in np.unique(grp[mask]):
                mg = mask & (grp == g) & np.isfinite(arr)
                if mg.sum() >= 3 and np.std(arr[mg]) > 0 and np.std(y[mg]) > 0:
                    rs.append(float(spearmanr(arr[mg], y[mg]).statistic))
            return float(np.mean(rs)) if rs else np.nan

        ov_vals.append(_mean_dom(dep, np.ones(len(df), bool)))
        sng_vals.append(_mean_dom(wt_s, n_mut == 1))
        dbl_vals.append(_mean_dom(cb_s, n_mut > 1))

    def _agg(lst):
        lst = [x for x in lst if math.isfinite(x)]
        return (float(np.mean(lst)), float(np.std(lst, ddof=1)) if len(lst) > 1 else np.nan) if lst else (np.nan, np.nan)

    return _agg(ov_vals), _agg(sng_vals), _agg(dbl_vals)


def _compute_epi_beyond_cellmag(
    split_dir: str, fam: str, tag: str, seeds: tuple[int, ...] = (1, 2, 3),
    use_tobit: bool = False, root_base: Path | None = None, tobit_params: dict[str, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    base_root = (root_base if root_base is not None else (ROOT / 'final_bench/predictions')) / split_dir
    fpred = next(
        (resolve_family_dir(base_root / sub, fam) for sub in ('checkpoints', 'final_checkpoints') if (base_root / sub).is_dir()),
        resolve_family_dir(base_root / 'checkpoints', fam),
    )
    beys, cmags = [], []
    for seed in seeds:
        h_link = _obs_link_for_arm(fam, seed, tobit_params=tobit_params) if use_tobit else None
        p_pred = fpred / f's{seed}' / f'best.ckpt_{tag}_predictions.csv'
        if not p_pred.exists():
            continue
        df = pd.read_csv(p_pred, low_memory=False)
        use = np.isfinite(df['ddG_ML'].to_numpy(float)) & (df['cens'].to_numpy(float) == 0)
        df = df.loc[use].reset_index(drop=True)
        code = df['code_wt'].astype(str).to_numpy()
        mut = df['mut_type'].astype(str).to_numpy()
        keys = [EPI_LIB.parse_mut_key(m, c) for m, c in zip(mut, code)]
        st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
        ddg = df['ddG_ML'].to_numpy(float)
        dg_wt = df['dG_ML'].to_numpy(float) - ddg
        wt = df['combined_pred'].to_numpy(float) if fam in ALWAYS_COMB_FAMS else df['wt_lora_pred'].to_numpy(float)
        cb = df['combined_pred'].to_numpy(float)
        if h_link is not None:
            wt = h_link(dg_wt + wt) - dg_wt
            cb = h_link(dg_wt + cb) - dg_wt
        items = dict(code=code, mut_key=keys, subset_type=st, ddG=ddg, dddG=df['dddG_ML'].to_numpy(float), dG_wt=dg_wt, wt=wt, mt=cb, comb=cb)
        tbl = E.Table(items, None, heads=('comb', 'add'))
        res_e = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
        b_v, c_v = float(res_e.get('beyond_rho', np.nan)), float(res_e.get('cell_mag_pooled', np.nan))
        if math.isfinite(b_v):
            beys.append(b_v)
        if math.isfinite(c_v):
            cmags.append(c_v)

    def _agg(lst):
        return (float(np.mean(lst)), float(np.std(lst, ddof=1)) if len(lst) > 1 else np.nan) if lst else (np.nan, np.nan)

    return _agg(beys), _agg(cmags)


def _compute_extra_ablation_row_stats(sigma_str: str, fam: str = 'FINAL_p0') -> dict[str, tuple[float, float]]:
    """Compute S1a/S1b stats for ESM-MSR (sigma=0.5) using official UniProt-grouped ProteinGym scoring."""
    from msr_analysis.proteingym import pgym_category_means, pgym_reference
    fb = ROOT / 'final_bench/stats'
    dom_excl = heldout_excluded('domainome')
    ref_pg = pgym_reference(heldout=True)

    tag, seeds = f'sigma{sigma_str}_unmasked', (1, 2, 3)
    if _pred_path_for_s1('splits_oct06_capped-test', fam, tag, 1) is None:
        return {}
    ov_agg, sng_agg, dbl_agg = _compute_megascale_deployed_overall('splits_oct06_capped-test', fam, tag, seeds, use_tobit=True)
    bey_agg, cmag_agg = _compute_epi_beyond_cellmag('splits_oct06_capped-test', fam, tag, seeds, use_tobit=False)
    ext_s, ext_m, ext_m1261, dom_l, pg_m = [], [], [], [], []
    for s in seeds:
        ext_root = fb / 'external'
        ext_fam = next(
            (resolve_family_dir(ext_root / sub, fam) for sub in ('checkpoints', 'final_checkpoints') if (ext_root / sub).is_dir()),
            resolve_family_dir(ext_root / 'checkpoints', fam),
        )
        p_ew = ext_fam / f's{s}' / f'best.ckpt_{tag}_WT_LoRA.csv'
        p_ec = ext_fam / f's{s}' / f'best.ckpt_{tag}_Combined.csv'
        if p_ew.exists():
            d = pd.read_csv(p_ew).set_index('Unnamed: 0')['spearman_all']
            ext_s.append(float(d.loc[FIG3A_SINGLES_7].mean()))
        if p_ec.exists():
            d = pd.read_csv(p_ec).set_index('Unnamed: 0')['spearman_all']
            ext_m.append(float(d.loc['ptmul']))
        p_m1261 = _pred_path_for_s1('m1261', fam, tag, s)
        if p_m1261 is not None and p_m1261.exists():
            dd = pd.read_csv(p_m1261, low_memory=False)
            yc = 'ddG' if 'ddG' in dd.columns else ('DDG' if 'DDG' in dd.columns else 'ddG_ML')
            if yc in dd.columns and 'combined_pred' in dd.columns:
                yv, pv = dd[yc].to_numpy(float), dd['combined_pred'].to_numpy(float)
                ok = np.isfinite(yv) & np.isfinite(pv)
                if ok.sum() >= 3:
                    ext_m1261.append(float(spearmanr(pv[ok], yv[ok]).statistic))
        dom_root = fb / 'domainome'
        dom_fam = next(
            (resolve_family_dir(dom_root / sub, fam) for sub in ('checkpoints', 'final_checkpoints') if (dom_root / sub).is_dir()),
            resolve_family_dir(dom_root / 'checkpoints', fam),
        )
        p_d = dom_fam / f's{s}' / f'best.ckpt_{tag.replace("unmasked", "skip_reverse_unmasked")}_WT_LoRA.csv'
        if p_d.exists():
            d = pd.read_csv(p_d)
            dom_l.append(float(d.loc[~d['Unnamed: 0'].astype(str).isin(dom_excl), 'spearman_all'].mean()))

        pg_dir = resolve_family_dir(ROOT / ('final_pgym_wt' if sigma_str == '1.0' else f'final_pgym_wt_sigma{sigma_str}'), fam) / f's{s}'
        pg_comb_dir = resolve_family_dir(ROOT / ('final_pgym_comb' if sigma_str == '1.0' else f'final_pgym_comb_sigma{sigma_str}'), fam) / f's{s}'
        if pg_dir.exists():
            assay_rhos: dict[str, float] = {}
            for assay in ref_pg.index:
                f_c = pg_comb_dir / f'{assay}.csv' if pg_comb_dir.is_dir() else None
                f_a = pg_dir / f'{assay}.csv'
                used = False
                if f_c is not None and f_c.exists():
                    dc = pd.read_csv(f_c)
                    yc_c = 'DMS_score' if 'DMS_score' in dc.columns else ('y' if 'y' in dc.columns else None)
                    if yc_c and 'combined_pred' in dc.columns:
                        ok_c = np.isfinite(dc[yc_c]) & np.isfinite(dc['combined_pred'])
                        if ok_c.sum() >= 3:
                            assay_rhos[assay] = float(spearmanr(dc.loc[ok_c, 'combined_pred'], dc.loc[ok_c, yc_c]).statistic)
                            used = True
                if not used:
                    if not f_a.exists():
                        matches = list(pg_dir.glob(f'{assay}*.csv'))
                        f_a = matches[0] if matches else None
                    if f_a is not None and f_a.exists():
                        da = pd.read_csv(f_a)
                        ycol = 'DMS_score' if 'DMS_score' in da.columns else ('y' if 'y' in da.columns else None)
                        pcol = 'wt_lora_pred' if 'wt_lora_pred' in da.columns else ('pred' if 'pred' in da.columns else None)
                        if ycol and pcol:
                            ok = np.isfinite(da[ycol]) & np.isfinite(da[pcol])
                            if ok.sum() >= 3:
                                assay_rhos[assay] = float(spearmanr(da.loc[ok, pcol], da.loc[ok, ycol]).statistic)
            if assay_rhos:
                rho_ser = pd.Series(assay_rhos).reindex(ref_pg.index)
                pg_m.append(float(pgym_category_means(rho_ser, ref_pg['category'].astype(str), ref_pg['uniprot'].astype(str))['PG avg']))

    def _agg(lst):
        return (float(np.mean(lst)), float(np.std(lst, ddof=1)) if len(lst) > 1 else np.nan) if lst else (np.nan, np.nan)

    return {
        'tsu_overall': ov_agg, 'tsu_singles': sng_agg, 'tsu_doubles': dbl_agg,
        'tsu_beyond': bey_agg, 'tsu_cellmag': cmag_agg,
        'ext_singles': _agg(ext_s), 'ext_multi': _agg(ext_m), 'ext_m1261': _agg(ext_m1261),
        'domainome': _agg(dom_l), 'pgym': _agg(pg_m),
    }


def _compute_ctx_s1_stats() -> dict[str, tuple[float, float]]:
    ov_agg, _, dbl_agg = _compute_megascale_deployed_overall('splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=True, ctx_for_doubles=True)
    bey_agg, cmag_agg = _compute_epi_beyond_cellmag('splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=False, root_base=ROOT / 'final_ctx/predictions')
    return {'tsu_overall': ov_agg, 'tsu_singles': (np.nan, np.nan), 'tsu_doubles': dbl_agg, 'tsu_beyond': bey_agg, 'tsu_cellmag': cmag_agg}


def _compute_pgym_mt_p0() -> tuple[float, float]:
    from msr_analysis.proteingym import pgym_category_means, pgym_reference
    ref_pg = pgym_reference(heldout=True)
    vals: list[float] = []
    for s in (1, 2, 3):
        pg_dir = resolve_family_dir(ROOT / 'final_pgym_comb', 'FINAL_p0') / f's{s}'
        if not pg_dir.exists():
            continue
        assay_rhos: dict[str, float] = {}
        for assay in ref_pg.index:
            f_a = pg_dir / f'{assay}.csv'
            if not f_a.exists():
                matches = list(pg_dir.glob(f'{assay}*.csv'))
                f_a = matches[0] if matches else None
            if f_a is not None and f_a.exists():
                da = pd.read_csv(f_a, usecols=['DMS_score', 'mt_lora_pred'])
                ok = np.isfinite(da['DMS_score']) & np.isfinite(da['mt_lora_pred'])
                if ok.sum() >= 3:
                    assay_rhos[assay] = float(spearmanr(da.loc[ok, 'mt_lora_pred'], da.loc[ok, 'DMS_score']).statistic)
        if assay_rhos:
            rho_ser = pd.Series(assay_rhos).reindex(ref_pg.index)
            vals.append(float(pgym_category_means(rho_ser, ref_pg['category'].astype(str), ref_pg['uniprot'].astype(str))['PG avg']))
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan) if vals else (np.nan, np.nan)


def _family_split_and_tag(key: str) -> tuple[str, str, str]:
    if key == 'FINAL_p0_mega':
        return 'mega_splits-test', 'FINAL_p0_mega', 'sigma1.0_unmasked'
    if key == 'FINAL_p0@independent':
        return 'splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_independent'
    if key == 'FINAL_p1@unmasked':
        return 'splits_oct06_capped-test', 'FINAL_p1', 'sigma1.0_unmasked'
    if key == 'FINAL_p1':
        return 'splits_oct06_capped-test', 'FINAL_p1', 'sigma1.0_independent'
    if key == 'FINAL_p1_marg':
        return 'splits_oct06_capped-test', 'FINAL_p1_marg', 'sigma1.0_wt-independent_mt-marginal'
    if key == 'FINAL_p1_naive_marg':
        return 'splits_oct06_capped-test', 'FINAL_p1_naive_marg', 'sigma1.0_wt-independent_mt-marginal'
    return 'splits_oct06_capped-test', key, 'sigma1.0_unmasked'


def _compute_si_esm3_s1_row(model_name: str, use_tobit: bool) -> dict[str, tuple[float, float]]:
    from msr_analysis.proteingym import pgym_category_means, pgym_reference
    h_link = tobit_link(**TOBIT) if use_tobit else None
    out: dict[str, tuple[float, float]] = {}

    fr = load_frame('tsuboyama_capped_test')
    loaded = load_model_on_frame(fr, 'tsuboyama_capped_test', model_name)
    sp = fr.spine
    use, y, dg = sp['use'].to_numpy(bool), sp['y'].to_numpy(float), sp['dG_wt'].to_numpy(float)
    n1, grp = (sp['n_mut'].to_numpy(int) == 1), sp['code_wt'].astype(str).to_numpy()
    wt, cb = loaded['wt'][0].copy(), loaded['comb'][0].copy()
    dep = np.where(n1, wt, cb)
    wt_s, cb_s, dep_s = (h_link(dg + wt) - dg, h_link(dg + cb) - dg, h_link(dg + dep) - dg) if h_link is not None else (wt, cb, dep)

    def _mean_dom(arr: np.ndarray, mask: np.ndarray) -> float:
        rs = []
        for g in np.unique(grp[mask]):
            mg = mask & (grp == g) & np.isfinite(arr)
            if mg.sum() >= 3 and np.std(arr[mg]) > 0 and np.std(y[mg]) > 0:
                rs.append(float(spearmanr(arr[mg], y[mg]).statistic))
        return float(np.mean(rs)) if rs else np.nan

    out['tsu_overall'] = (_mean_dom(dep_s, use), np.nan)
    out['tsu_singles'] = (_mean_dom(wt_s, use & n1), np.nan)
    out['tsu_doubles'] = (_mean_dom(cb_s, use & (~n1)), np.nan)

    idx = np.flatnonzero(use)
    code, mut = sp['code'].astype(str).to_numpy()[idx], sp['mut'].astype(str).to_numpy()[idx]
    keys = [EPI_LIB.parse_mut_key(m, c) for m, c in zip(mut, code)]
    st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
    tbl = E.Table(dict(code=code, mut_key=keys, subset_type=st, ddG=y[idx], dddG=sp['dddG_ML'].to_numpy(float)[idx], dG_wt=dg[idx], wt=wt[idx], mt=cb[idx], comb=cb[idx]), None, heads=('comb', 'add'))
    res_e = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
    out['tsu_beyond'] = (float(res_e.get('beyond_rho', np.nan)), np.nan)
    out['tsu_cellmag'] = (float(res_e.get('cell_mag_pooled', np.nan)), np.nan)

    ext7_vals = []
    for ds in FIG3A_SINGLES_7:
        fd = load_frame(ds)
        ld = load_model_on_frame(fd, ds, model_name)
        yd, pd_a = fd.spine['y'].to_numpy(float), ld['wt'][0]
        ok = fd.spine['use'].to_numpy(bool) & np.isfinite(yd) & np.isfinite(pd_a)
        ext7_vals.append(float(spearmanr(pd_a[ok], yd[ok]).statistic))
    out['ext_singles'] = (float(np.mean(ext7_vals)), np.nan)

    for ds, k_out in (('ptmul', 'ext_multi'), ('m1261', 'ext_m1261')):
        fm = load_frame(ds)
        lm = load_model_on_frame(fm, ds, model_name)
        ym, pm = fm.spine['y'].to_numpy(float), lm['comb'][0]
        okm = fm.spine['use'].to_numpy(bool) & np.isfinite(ym) & np.isfinite(pm)
        out[k_out] = (float(spearmanr(pm[okm], ym[okm]).statistic), np.nan)

    fdom = load_frame('domainome')
    ldom = load_model_on_frame(fdom, 'domainome', model_name)
    excl_d = set(heldout_excluded('domainome'))
    sp_d = fdom.spine
    m_d = sp_d['use'].to_numpy(bool) & (~sp_d['group'].astype(str).isin(excl_d).to_numpy())
    yd_d, pd_d, gd_d = sp_d['y'].to_numpy(float), ldom['wt'][0], sp_d['group'].astype(str).to_numpy()
    dom_rs = [float(spearmanr(pd_d[mg], yd_d[mg]).statistic) for g in np.unique(gd_d[m_d]) if (mg := m_d & (gd_d == g) & np.isfinite(pd_d) & np.isfinite(yd_d)).sum() >= 3 and np.std(pd_d[mg]) > 0 and np.std(yd_d[mg]) > 0]
    out['domainome'] = (float(np.mean(dom_rs)) if dom_rs else np.nan, np.nan)

    ref_pg = pgym_reference(heldout=True)
    rho_s, _, _ = load_pgym_per_assay(model_name, list(ref_pg.index))
    out['pgym'] = (float(pgym_category_means(rho_s, ref_pg['category'].astype(str), ref_pg['uniprot'].astype(str))['PG avg']), np.nan)
    return out


def build_table_s1_ablation_definitions() -> Path:
    """Part F: Self-contained specifications & audited parameter counts for all rows in Tables S1a/S1b."""
    rows: list[tuple[str | None, str, str, str, str]] = [
        # (section_banner, label, factor_isolated, exact_modification, trainable_params)
        (
            r'Reference ESM-MSR \& Inference-Time Readouts ($n=3$ seeds)',
            r'\textbf{ESM-MSR (deployed reference)}',
            'Reference',
            r'Frozen ESM3-small-open + dual RSLoRA (WT $r{=}2,\alpha{=}4$; MT $r{=}16,\alpha{=}16$ on QKV+FFN across 48 blocks + 2-layer \texttt{sequence\_head}); unmasked WT/MT passes; per-mutation affine calibration ($s\!\cdot\!x + |M|b$); noisy-floor Tobit NLL ($\mu_f{=}{-}0.14,\sigma_f{=}0.50,\sigma_y{=}0.28,\lambda_{\mathrm{reg}}{=}15$) + censored ListMLE ($\tau_{\mathrm{rank}}{=}{-}1.0,\lambda_{\mathrm{rank}}{=}0.5$); posterior TF ($\mathrm{tf\_mix}{=}1$); domain steps ($w_{\mathrm{pair}}{=}0.38$); \texttt{per\_res\_plddt}${=}0$; WT-view on singles, Dual-view ($0.5\,\mathrm{WT}+0.5\,\mathrm{MT}$) on multi-mutants.',
            r'18,663,556 (1.33\%)',
        ),
        (None, 'ESM-MSR (unlinked)', 'Readout', r'Same checkpoint evaluated on raw latent predictions without Clark\textquotesingle{}s Tobit observation link $h(z)$.', r'18,663,556 (1.33\%)'),
        (None, 'ESM-MSR (Dual-view always)', 'Readout', r'Same checkpoint applying Dual-view ($0.5\,\mathrm{WT}+0.5\,\mathrm{MT}$) to single mutants as well as multi-mutants ($19L$ extra MT passes/protein).', r'18,663,556 (1.33\%)'),
        (None, 'ESM-MSR (WT-view only)', 'Readout', r'WT branch only ($\widehat{\Delta\Delta G}_{\mathrm{WT}}$; strictly additive across multi-mutants, single cached WT pass).', r'2,073,730 (0.15\%)'),
        (None, 'ESM-MSR (MT-view only)', 'Readout', r'MT branch only ($\widehat{\Delta\Delta G}_{\mathrm{MT}}$; omits WT-view averaging).', r'16,589,826 (1.18\%)'),
        (None, 'ESM-MSR (context control)', 'Readout', r'Scores mutated sequences through the WT adapter (reversed readout) instead of the MT adapter: $\tfrac{1}{2}(\mathrm{WT}_{\mathrm{fwd}}+\mathrm{WT}_{\mathrm{rev}})$.', r'2,073,730 (0.15\%)'),
        (None, r'ESM-MSR (indep.\ mask., eval only)', 'Readout / Masking', r'Default unmasked checkpoint evaluated with one-at-a-time independent site masking at inference.', r'18,663,556 (1.33\%)'),
        (None, r'ESM-MSR ($\sigma=0.5$)', 'LoRA scale', r'Inference-time LoRA scaling $\alpha_{\mathrm{LoRA}}\leftarrow 0.5\,\alpha_{\mathrm{LoRA}}$ on both adapters; calibration heads and pLDDT unchanged.', r'18,663,556 (1.33\%)'),
        (None, r'ESM-MSR ($\sigma=0$, calibrated)', 'LoRA scale', r'LoRA deltas zeroed ($\sigma{=}0$), retaining unmasked readout, \texttt{per\_res\_plddt}${=}0$, and trained calibration heads.', r'4 cal.\ scalars'),

        (
            r'Zero-Shot Backbone Anchor',
            'ESM3-small-open',
            'Zero-shot',
            r'Unadapted ESM3-small-open; independent single-site masking, calibration disabled, finite-coordinate \texttt{per\_res\_plddt}${=}1.0$.',
            r'0 (0\%)',
        ),

        (
            r'Masking \& Marginalization Ablations ($n=3$ seeds)',
            r'Indep.\ mask.\ (retrained)',
            'Masking',
            r'Retrained with one-at-a-time independent site masking on both WT and MT passes (\texttt{block\_mask\_wt/mt}${=}1.0$).',
            r'18,663,556 (1.33\%)',
        ),
        (None, r'Indep.\ mask., eval unmasked', 'Masking', r'Independent-masking checkpoint evaluated unmasked at inference.', r'18,663,556 (1.33\%)'),
        (None, 'Masked marginal MT', 'Masking', r'Independent-masked WT pass plus simultaneous masked-marginal MT pass (\texttt{block\_marginal\_mt}; masks all mutated sites jointly).', r'18,663,556 (1.33\%)'),
        (None, 'Shared masked marginal, no cal./TF', r'Arch.\ + Masking', r'Matched single-adapter control: single shared $r{=}16$ LoRA (no separate WT/MT adapters), masked-marginal MT, no calibration heads, no TF ($\mathrm{tf\_mix}{=}0$).', r'16,589,824 (1.18\%)'),

        (
            r'Loss, Censoring \& Teacher-Forcing Ablations ($n=3$ seeds)',
            'No pair loss',
            'Data / Loss',
            r'Omits all double-mutant training blocks (\texttt{block\_pair\_weight}${=}0.0$; trained strictly on single mutants).',
            r'18,663,556 (1.33\%)',
        ),
        (None, 'No rank loss', 'Loss', r'Removes censored ListMLE ranking loss ($\lambda_{\mathrm{rank}}{=}0$; Tobit regression only).', r'18,663,556 (1.33\%)'),
        (None, r'No reg.\ loss (rank only)', 'Loss', r'Removes Tobit regression loss ($\lambda_{\mathrm{reg}}{=}0$; censored ListMLE ranking only).', r'18,663,556 (1.33\%)'),
        (None, r'Rank censor $\tau=0$', 'Censoring', r'Raises ListMLE lower-censoring cutoff from $\Delta G\le{-}1.0$ to $\Delta G\le 0.0$~kcal/mol.', r'18,663,556 (1.33\%)'),
        (None, 'No range-censored cells', 'Censoring', r'Excludes assay-bounded \texttt{<-1}/\texttt{>5} range-tagged rows from Tobit survival terms (\texttt{reg\_exclude\_range}).', r'18,663,556 (1.33\%)'),
        (None, 'Naive MSE (no rank, unlinked)', 'Loss / Censoring', r'Plain MSE on numeric uncensored rows only (\texttt{reg\_nll=none}, \texttt{reg\_exclude\_range}), no ListMLE ($\lambda_{\mathrm{rank}}{=}0$), measured TF labels, unlinked readout.', r'18,663,556 (1.33\%)'),
        (None, 'Sigmoid range head + MSE', 'Loss / Censoring', r'Replaces Tobit NLL with MSE through a learned 2-parameter sigmoid range head mapping latent $\Delta G$ onto $[-1,5]$~kcal/mol (retains ListMLE).', r'18,663,558 (1.33\%)'),
        (None, 'Measured TF labels', 'Teacher forcing', r'Uses raw measured single-mutant $\Delta\Delta G$ instead of Tobit posterior means for MT teacher forcing (\texttt{tf\_label=measured}).', r'18,663,556 (1.33\%)'),
        (None, 'No teacher forcing', 'Teacher forcing', r'Disables teacher forcing ($\mathrm{tf\_mix}{=}0.0$; MT head trained directly against detached WT predictions).', r'18,663,556 (1.33\%)'),
        (None, r'Tobit floor ($-1, 1$)', 'Censoring', r'Shifts noisy Tobit floor prior to $\mu_f{=}{-}1.0,\sigma_f{=}1.0$~kcal/mol (loss, posterior TF, and Clark link).', r'18,663,556 (1.33\%)'),
        (None, r'Tobit floor ($0, 0.5$)', 'Censoring', r'Shifts noisy Tobit floor prior to $\mu_f{=}0.0,\sigma_f{=}0.5$~kcal/mol.', r'18,663,556 (1.33\%)'),
        (None, r'Tobit floor ($0.5, 1$), $\tau=0.5$', 'Censoring', r'Shifts noisy Tobit floor prior to $\mu_f{=}0.5,\sigma_f{=}1.0$~kcal/mol and raises ListMLE rank censoring to $\tau_{\mathrm{rank}}{=}0.5$~kcal/mol.', r'18,663,556 (1.33\%)'),

        (
            r'LoRA Architecture \& Readout Ablations ($n=3$ seeds)',
            'No sequence head',
            'Architecture',
            r'Omits LoRA from ESM3\textquotesingle{}s 2-layer \texttt{sequence\_head} (adapts only the 48 transformer blocks).',
            r'18,579,460 (1.33\%)',
        ),
        (None, 'No calibration heads', 'Architecture', r'Disables both affine calibration heads (\texttt{disable\_calibration}; raw delta-logit outputs).', r'18,663,552 (1.33\%)'),
        (None, 'WT LoRA rank 1', 'Capacity / Rank', r'Reduces WT adapter to $r{=}1,\alpha{=}2$ (1.04M) while holding MT adapter at $r{=}16,\alpha{=}16$ (16.59M).', r'17,626,692 (1.26\%)'),
        (None, 'WT LoRA rank 16', 'Capacity / Rank', r'Increases WT adapter to $r{=}16,\alpha{=}16$ (16.59M), matching MT adapter rank.', r'33,179,652 (2.37\%)'),
        (None, 'MT LoRA rank 2 (ESM-MSR-small)', 'Capacity / Rank', r'Reduces MT adapter to $r{=}2,\alpha{=}4$ (2.07M), matching WT rank (compact MT $r{=}2$ variant).', r'4,147,460 (0.30\%)'),
        (None, 'WT+MT LoRA rank 1', 'Capacity / Rank', r'Reduces both WT and MT adapters to $r{=}1,\alpha{=}2$ (1.04M each).', r'2,073,732 (0.15\%)'),
        (None, 'WT+MT LoRA rank 32', 'Capacity / Rank', r'Increases both WT and MT adapters to $r{=}32,\alpha{=}32$ (33.18M each).', r'66,359,300 (4.73\%)'),
        (None, 'Shared WT/MT LoRA', 'Architecture', r'Single fused $r{=}16,\alpha{=}16$ LoRA + 1 calibration head shared by WT and MT passes (retains unmasked dual-view and TF).', r'16,589,826 (1.18\%)'),
        (None, r'Residual MT LoRA ($r=2$, frozen WT)', 'Architecture', r'Composes a trainable $r{=}2,\alpha{=}4$ residual MT LoRA (2.07M + 2 cal.) atop the frozen trained WT adapter (4.15M total adapter params).', r'2,073,730 (0.15\%)$^\ddagger$'),
        (None, 'Last 4 layers LoRA', 'Architecture', r'Restricts WT ($r{=}2$) and MT ($r{=}16$) LoRAs to the final 4 of 48 transformer blocks plus \texttt{sequence\_head}.', r'1,632,388 (0.12\%)'),
        (None, r'QKV + \texttt{out\_proj} LoRA', 'Architecture', r'Targets attention QKV + \texttt{out\_proj} (+ \texttt{sequence\_head}), omitting FFN up/down projections.', r'8,088,196 (0.58\%)'),
        (None, 'MLP readout head', 'Readout head', r'Replaces ESM3\textquotesingle{}s \texttt{sequence\_head} with two randomly initialized 2-layer MLPs (\texttt{LN(1536)}$\to$\texttt{Linear(1536,512)}$\to$\texttt{GELU}$\to$\texttt{LN(512)}$\to$\texttt{Linear(512,64)}, 0.82M each) atop dual transformer LoRAs ($r{=}2/16$, 18.58M).', r'20,227,204 (1.44\%)'),
        (None, 'Frozen ESM3 + MLP', 'Readout head', r'Fully frozen ESM3 (\texttt{pLDDT}${=}1$, no LoRA/cal./TF); single 2-layer 64-way MLP over WT embeddings ($\sum_k[f(\mathbf{h}_{\mathrm{WT}}[p_k])_{\mathrm{mt}}-f(\mathbf{h}_{\mathrm{WT}}[p_k])_{\mathrm{wt}}]$; strictly additive, LR $10^{-3}$, 25 ep.).', r'823,872 (0.06\%)'),
        (None, r'Frozen ESM3 + antisym.\ MLP', 'Readout head', r'Fully frozen ESM3 (\texttt{pLDDT}${=}1$, no LoRA/cal./TF); dual-pass 2-layer scalar potential MLP ($\sum_k[g(\mathbf{h}_{\mathrm{MT}}[p_k])-g(\mathbf{h}_{\mathrm{WT}}[p_k])]$; dropout $0.3$, weight decay $0.05$, LR $3{\times}10^{-4}$).', r'791,553 (0.06\%)'),

        (
            r'Input Modality, pLDDT \& Training-Data Ablations ($n=3$ seeds)',
            'Sequence only',
            'Input modality',
            r'Omits backbone coordinates and VQ-VAE structure tokens during training and inference (\texttt{sequence\_only}).',
            r'18,663,556 (1.33\%)',
        ),
        (None, r'Structure span mask (30\%)', 'Input reg.', r'Masks a random contiguous 30\% span of structure tokens and coordinates during training (\texttt{struct\_span\_mask\_frac}${=}0.3$; full structure at test).', r'18,663,556 (1.33\%)'),
        (None, r'pLDDT $= 1.0$', 'Input cond.', r'Sets finite-coordinate \texttt{per\_res\_plddt}${=}1.0$ during training and inference (instead of $0$).', r'18,663,556 (1.33\%)'),
        (None, 'Predicted AF2 pLDDT', 'Input cond.', r'Passes continuous AlphaFold2 per-residue pLDDT scores from structure B-factors (\texttt{plddt\_mode=infer}).', r'18,663,556 (1.33\%)'),
        (None, r'Half training domains (50\%)', 'Training data', r'Subsamples 50\% of Homology-Restricted training domains (86 of 172 parents; seed-matched).', r'18,663,556 (1.33\%)'),
        (None, 'Canonical MegaScale split', 'Training split', r'Trains identical ESM-MSR recipe on the Canonical MegaScale split (\texttt{mega\_splits}: 239 train / 31 val / 28 test parents; retains range-tagged variants under Tobit NLL per Table~\ref{tab:si_dataset_summary}, unlike non-Tobit MegaScale baselines).', r'18,663,556 (1.33\%)'),
    ]

    body_rows: list[str] = []
    for idx_r, (banner, lbl, factor, desc, params) in enumerate(rows):
        if banner is not None:
            if idx_r > 0:
                body_rows.append(r'\midrule')
            body_rows.append(rf'\multicolumn{{4}}{{@{{}}l}}{{\textit{{{banner}}}}} \tabularnewline*')
        body_rows.append(
            rf'\raggedright {lbl} & \raggedright {factor} & \raggedright {desc} & {params} \tabularnewline'
        )

    cap_body = (
        r'Specifications and audited trainable parameter counts for all 46 rows reported in Tables~\ref{tab:si_ablations_in_distribution} and~\ref{tab:si_ablations_ood}, '
        r'comprising 35 retrained triplicate ablations ($n=3$ seeds, identical Homology-Restricted split and optimization budget unless noted), '
        r'the reference ESM-MSR model with inference-time readout variants (including eval-only \textit{Indep.\ mask., eval unmasked}), and the zero-shot ESM3-small-open anchor. '
        r'Percentages are computed relative to the 1,401,735,748 frozen ESM3 core parameters (excluding the frozen VQ-VAE structure encoder). '
        r'$^\ddagger$\textit{Residual MT LoRA ($r{=}2$, frozen WT)} optimizes 2,073,730 residual MT parameters (LoRA + 2 calibration scalars) atop the frozen pre-trained WT adapter (4,147,460 total adapter parameters).'
    )

    tex = C.render_longtable(
        caption_title='ESM-MSR Ablations and Readout Variations: Architecture, Training Specifications, and Parameter Counts',
        caption_body=cap_body,
        label='tab:si_ablation_definitions',
        col_spec=r'@{}p{4.3cm}p{2.7cm}p{12.2cm}r@{}',
        header_lines=[
            r'Ablation / Variant & Factor Isolated & Exact Modification vs.\ Reference ESM-MSR & Trainable Params (\% core) \tabularnewline',
        ],
        body_rows=body_rows,
        ncols=4,
        fontsize=r'\footnotesize',
        tabcolsep='4pt',
    )
    tex = tex.replace(r'\footnotesize', r'\footnotesize' + '\n' + r'\setlength{\LTcapwidth}{\textwidth}' + '\n' + r'\renewcommand{\arraystretch}{1.04}', 1)
    return write_tex('table_S1_ablation_definitions.tex', tex)


def build_table_s1_ablations() -> list[Path]:
    """Part F: Definitions table + pruned, grouped longtables S1a (In-Distribution) & S1b (OOD)."""
    p1def = build_table_s1_ablation_definitions()
    cl = pd.read_csv(ABL_DIR / 'cells_long.csv')
    mg_map = _load_mgnify_rocklin_ablations()
    extra_s05 = _compute_extra_ablation_row_stats('0.5')
    s0_stats = _compute_si_esm3_s1_row(MSR_S0_NAME, use_tobit=True)
    so_stats = _compute_si_esm3_s1_row(ESM3_SO_NAME, use_tobit=False)
    ctx_stats = _compute_ctx_s1_stats()
    pgym_mt_p0 = _compute_pgym_mt_p0()

    un_ov, un_sng, un_dbl = _compute_megascale_deployed_overall('splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=False)
    un_bey, un_cmag = _compute_epi_beyond_cellmag('splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=False)

    def get_cl(fam: str, col: str, head: str = 'primary', fallback_head: str | None = None) -> tuple[float, float, int]:
        sub = cl[(cl['family'] == fam) & (cl['column'] == col) & (cl['head'] == head)]
        if len(sub) == 0 and fallback_head is not None:
            sub = cl[(cl['family'] == fam) & (cl['column'] == col) & (cl['head'] == fallback_head)]
        if len(sub) == 0 and col == 'm1261':
            _, f_base, f_tag = _family_split_and_tag(fam)
            pcol = {'primary': 'combined_pred', 'comb': 'combined_pred', 'wt': 'wt_lora_pred', 'mt': 'mt_lora_pred'}.get(head, 'combined_pred')
            vals_l = []
            for s in (1, 2, 3):
                pm = _pred_path_for_s1('m1261', f_base, f_tag, s)
                if pm is not None and pm.exists():
                    dm = pd.read_csv(pm, low_memory=False)
                    yc = 'ddG' if 'ddG' in dm.columns else ('DDG' if 'DDG' in dm.columns else 'ddG_ML')
                    if yc in dm.columns and pcol in dm.columns:
                        yv, pv = dm[yc].to_numpy(float), dm[pcol].to_numpy(float)
                        ok = np.isfinite(yv) & np.isfinite(pv)
                        if ok.sum() >= 3:
                            vals_l.append(float(spearmanr(pv[ok], yv[ok]).statistic))
            return (float(np.mean(vals_l)), float(np.std(vals_l, ddof=1)) if len(vals_l) > 1 else np.nan, len(vals_l)) if vals_l else (np.nan, np.nan, 0)
        if len(sub) == 0:
            return (np.nan, np.nan, 0)
        vals = sub['rho'].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, len(vals)) if len(vals) else (np.nan, np.nan, 0)

    def get_cl_fig3a_singles7(fam: str, head: str = 'primary') -> tuple[float, float, int]:
        sub = cl[(cl['family'] == fam) & (cl['head'] == head) & (cl['column'].isin(FIG3A_SINGLES_7))]
        if len(sub) == 0:
            return (np.nan, np.nan, 0)
        per_seed = sub.groupby('seed')['rho'].mean().to_numpy(float)
        per_seed = per_seed[np.isfinite(per_seed)]
        return (float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan, len(per_seed)) if len(per_seed) else (np.nan, np.nan, 0)

    def _to3(val) -> tuple[float, float, int]:
        if len(val) == 3:
            return val
        return (val[0], val[1], 3 if math.isfinite(val[1]) else (1 if math.isfinite(val[0]) else 0))

    # Grouped ablation catalog (pruned of redundant ESMC-MSR / sigma-sweep / ESMC-600M rows)
    # Each tuple: (section_banner, key, label, mode, include_in_ood)
    row_specs = [
        (r'Reference ESM-MSR \& Inference-Time Readouts ($n=3$ seeds)', 'FINAL_p0', r'\textbf{ESM-MSR (deployed reference)}', 'cl_primary', True),
        (None, 'FINAL_p0_unlinked', 'ESM-MSR (unlinked)', 'unlinked', False),
        (None, 'FINAL_p0_comb', 'ESM-MSR (Dual-view always)', 'cl_comb', True),
        (None, 'FINAL_p0_WT', 'ESM-MSR (WT-view only)', 'cl_wt', True),
        (None, 'FINAL_p0_MT', 'ESM-MSR (MT-view only)', 'cl_mt', True),
        (None, 'FINAL_p0_ctx', 'ESM-MSR (context control)', 'ctx', False),  # Excluded from OOD (not epistasis)
        (None, 'FINAL_p0@independent', 'ESM-MSR (indep.\\ mask., eval only)', 'cl_primary', True),
        (None, 'FINAL_p0_s05', r'ESM-MSR ($\sigma=0.5$)', 'extra_s05', True),
        (None, 'FINAL_p0_s0', r'ESM-MSR ($\sigma=0$, calibrated)', 's0_literal', True),
        (r'Zero-Shot Backbone Anchor', 'ESM3_small_open', 'ESM3-small-open', 'esm3_so', True),
        (r'Masking \& Marginalization Ablations ($n=3$ seeds)', 'FINAL_p1', 'Indep.\\ mask.\\ (retrained)', 'cl_primary', True),
        (None, 'FINAL_p1@unmasked', 'Indep.\\ mask., eval unmasked', 'cl_primary', True),
        (None, 'FINAL_p1_marg', 'Masked marginal MT', 'cl_primary', True),
        (None, 'FINAL_p1_naive_marg', 'Shared masked marginal, no cal./TF', 'cl_primary', True),
        (r'Loss, Censoring \& Teacher-Forcing Ablations ($n=3$ seeds)', 'FINAL_p0_pw0', 'No pair loss', 'cl_primary', True),
        (None, 'FINAL_p0_norank', 'No rank loss', 'cl_primary', True),
        (None, 'FINAL_p0_noreg', 'No reg.\\ loss (rank only)', 'cl_primary', True),
        (None, 'FINAL_p0_rcthr0', r'Rank censor $\tau=0$', 'cl_primary', True),
        (None, 'FINAL_p0_norange', 'No range-censored cells', 'cl_primary', True),
        (None, 'FINAL_p0_naive_norank', 'Naive MSE (no rank, unlinked)', 'cl_primary', True),
        (None, 'FINAL_p0_sigmoid_mse', 'Sigmoid range head + MSE', 'cl_primary', True),
        (None, 'FINAL_p0_noposttf', 'Measured TF labels', 'cl_primary', True),
        (None, 'FINAL_p0_notf', 'No teacher forcing', 'cl_primary', True),
        (None, 'FINAL_p0_deepfloor', r'Tobit floor ($-1, 1$)', 'cl_primary', True),
        (None, 'FINAL_p0_floor0', r'Tobit floor ($0, 0.5$)', 'cl_primary', True),
        (None, 'FINAL_p0_tobit05', r'Tobit floor ($0.5, 1$), $\tau=0.5$', 'cl_primary', True),
        (r'LoRA Architecture \& Readout Ablations ($n=3$ seeds)', 'FINAL_p0_noseqhwm', 'No sequence head', 'cl_primary', True),
        (None, 'FINAL_p0_nocal', 'No calibration heads', 'cl_primary', True),
        (None, 'FINAL_p0_wtr1', 'WT LoRA rank 1', 'cl_primary', True),
        (None, 'FINAL_p0_wtr16', 'WT LoRA rank 16', 'cl_primary', True),
        (None, 'FINAL_p0_r2a4', 'MT LoRA rank 2 (ESM-MSR-small)', 'cl_primary', True),
        (None, 'FINAL_p0_r1a2', 'WT+MT LoRA rank 1', 'cl_primary', True),
        (None, 'FINAL_p0_r32a32', 'WT+MT LoRA rank 32', 'cl_primary', True),
        (None, 'FINAL_p0_shared', 'Shared WT/MT LoRA', 'cl_primary', True),
        (None, 'FINAL_p0_res_mt_r2a4', 'Residual MT LoRA ($r=2$, frozen WT)', 'cl_primary', True),
        (None, 'FINAL_p0_last4', 'Last 4 layers LoRA', 'cl_primary', True),
        (None, 'FINAL_p0_qkv_outproj', r'QKV + \texttt{out\_proj} LoRA', 'cl_primary', True),
        (None, 'FINAL_p0_mlp_probe', 'MLP readout head', 'cl_primary', True),
        (None, 'FINAL_p0_frozen_nn', 'Frozen ESM3 + MLP', 'cl_primary', True),
        (None, 'FINAL_p0_frozen_antisym', 'Frozen ESM3 + antisym.\\ MLP', 'cl_primary', True),
        (r'Input Modality, pLDDT \& Training-Data Ablations ($n=3$ seeds)', 'FINAL_p0_seqonly', 'Sequence only', 'cl_primary', True),
        (None, 'FINAL_p0_struct_span30', r'Structure span mask (30\%)', 'cl_primary', True),
        (None, 'FINAL_p0_plddt1', r'pLDDT $= 1.0$', 'cl_primary', True),
        (None, 'FINAL_p0_plddt_infer', 'Predicted AF2 pLDDT', 'cl_primary', True),
        (None, 'FINAL_p0_halfdata', r'Half training domains (50\%)', 'cl_primary', True),
        (None, 'FINAL_p0_mega', r'Canonical MegaScale split$^\dagger$', 'cl_mega', True),
    ]

    id_cols = ['tsu_overall', 'tsu_singles', 'tsu_doubles', 'tsu_beyond', 'tsu_cellmag', 'mgnify', 'rocklin']
    ood_cols = ['ext_singles', 'ext_multi', 'ext_m1261', 'domainome', 'pgym']
    all_cols = id_cols + ood_cols
    na_cells: set[tuple[str, str]] = {
        ('FINAL_p0_WT', 'tsu_beyond'), ('FINAL_p0_WT', 'tsu_cellmag'),
        ('FINAL_p0_MT', 'tsu_beyond'), ('FINAL_p0_MT', 'tsu_cellmag'),
        ('FINAL_p0_ctx', 'tsu_singles'), ('FINAL_p0_ctx', 'mgnify'), ('FINAL_p0_ctx', 'rocklin'),
    }
    single_run_keys = {'FINAL_p0_s0', 'ESM3_small_open'}

    records: list[dict[str, Any]] = []
    for banner, key, label, mode, in_ood in row_specs:
        rec: dict[str, Any] = {'banner': banner, 'key': key, 'label': label, 'in_ood': in_ood}
        if mode == 'cl_primary':
            sp_dir, f_base, f_tag = _family_split_and_tag(key)
            t_params = _tobit_params_for_arm(f_base)
            use_t = (f_base not in UNLINKED_ABLATION_ARMS)
            ns_av = sum(1 for s in (1, 2, 3) if _pred_path_for_s1(sp_dir, f_base, f_tag, s) is not None)
            ov_d, sng_w, dbl_c = _compute_megascale_deployed_overall(sp_dir, f_base, f_tag, (1, 2, 3), use_tobit=use_t, tobit_params=t_params)
            bey_l, cmag_l = _compute_epi_beyond_cellmag(sp_dir, f_base, f_tag, (1, 2, 3), use_tobit=False, tobit_params=t_params)
            rec['tsu_overall'] = (ov_d[0], ov_d[1], ns_av)
            rec['tsu_singles'] = (sng_w[0], sng_w[1], ns_av)
            rec['tsu_doubles'] = (dbl_c[0], dbl_c[1], ns_av)
            rec['tsu_beyond'] = (bey_l[0], bey_l[1], ns_av)
            rec['tsu_cellmag'] = (cmag_l[0], cmag_l[1], ns_av)
            rec['ext_singles'] = get_cl_fig3a_singles7(key, 'primary')
            rec['ext_multi'] = get_cl(key, 'ptmul', 'primary')
            rec['ext_m1261'] = get_cl(key, 'm1261', 'primary')
            rec['domainome'] = get_cl(key, 'domainome|lowid', 'primary')
            # Use official deployed UniProt-grouped 'primary' on ProteinGym where available, else 'wt'
            rec['pgym'] = get_cl(key, 'pg|avg_lowid', 'comb' if key in ALWAYS_COMB_FAMS else 'primary', fallback_head='wt')
        elif mode == 'cl_comb':
            bey_l, cmag_l = _compute_epi_beyond_cellmag('splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=False)
            rec['tsu_overall'] = get_cl('FINAL_p0', 'tsuboyama_capped_test', 'comb')
            rec['tsu_singles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|singles', 'comb')
            rec['tsu_doubles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|multi', 'comb')
            rec['tsu_beyond'] = (bey_l[0], bey_l[1], 3)
            rec['tsu_cellmag'] = (cmag_l[0], cmag_l[1], 3)
            rec['ext_singles'] = get_cl_fig3a_singles7('FINAL_p0', 'comb')
            rec['ext_multi'] = get_cl('FINAL_p0', 'ptmul', 'comb')
            rec['ext_m1261'] = get_cl('FINAL_p0', 'm1261', 'comb')
            rec['domainome'] = get_cl('FINAL_p0', 'domainome|lowid', 'comb')
            rec['pgym'] = get_cl('FINAL_p0', 'pg|avg_lowid', 'comb')
        elif mode == 'cl_wt':
            rec['tsu_overall'] = get_cl('FINAL_p0', 'tsuboyama_capped_test', 'wt')
            rec['tsu_singles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|singles', 'wt')
            rec['tsu_doubles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|multi', 'wt')
            rec['tsu_beyond'] = (np.nan, np.nan, 0)
            rec['tsu_cellmag'] = (np.nan, np.nan, 0)
            rec['ext_singles'] = get_cl_fig3a_singles7('FINAL_p0', 'wt')
            rec['ext_multi'] = get_cl('FINAL_p0', 'ptmul', 'wt')
            rec['ext_m1261'] = get_cl('FINAL_p0', 'm1261', 'wt')
            rec['domainome'] = get_cl('FINAL_p0', 'domainome|lowid', 'wt')
            rec['pgym'] = get_cl('FINAL_p0', 'pg|avg_lowid', 'wt')
        elif mode == 'cl_mt':
            rec['tsu_overall'] = get_cl('FINAL_p0', 'tsuboyama_capped_test', 'mt')
            rec['tsu_singles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|singles', 'mt')
            rec['tsu_doubles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|multi', 'mt')
            rec['tsu_beyond'] = (np.nan, np.nan, 0)
            rec['tsu_cellmag'] = (np.nan, np.nan, 0)
            rec['ext_singles'] = get_cl_fig3a_singles7('FINAL_p0', 'mt')
            rec['ext_multi'] = get_cl('FINAL_p0', 'ptmul', 'mt')
            rec['ext_m1261'] = get_cl('FINAL_p0', 'm1261', 'mt')
            rec['domainome'] = get_cl('FINAL_p0', 'domainome|lowid', 'mt')
            rec['pgym'] = _to3(pgym_mt_p0)
        elif mode == 'unlinked':
            rec['tsu_overall'] = (un_ov[0], un_ov[1], 3)
            rec['tsu_singles'] = (un_sng[0], un_sng[1], 3)
            rec['tsu_doubles'] = (un_dbl[0], un_dbl[1], 3)
            rec['tsu_beyond'] = (un_bey[0], un_bey[1], 3)
            rec['tsu_cellmag'] = (un_cmag[0], un_cmag[1], 3)
            for ck in ood_cols:
                rec[ck] = (np.nan, np.nan, 0)
        elif mode == 'ctx':
            for ck in all_cols:
                rec[ck] = _to3(ctx_stats.get(ck, (np.nan, np.nan)))
        elif mode == 'extra_s05':
            for ck in all_cols:
                rec[ck] = _to3(extra_s05.get(ck, (np.nan, np.nan)))
        elif mode in ('s0_literal', 'esm3_so'):
            src_ex = s0_stats if mode == 's0_literal' else so_stats
            for ck in all_cols:
                v = src_ex.get(ck, (np.nan, np.nan))
                rec[ck] = (v[0], np.nan, 0)
        elif mode == 'cl_mega':
            ov_m, sng_m, dbl_m = _compute_megascale_deployed_overall('mega_splits-test', 'FINAL_p0_mega', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=True)
            bey_m, cmag_m = _compute_epi_beyond_cellmag('mega_splits-test', 'FINAL_p0_mega', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=False)
            rec['tsu_overall'] = (ov_m[0], ov_m[1], 3)
            rec['tsu_singles'] = (sng_m[0], sng_m[1], 3)
            rec['tsu_doubles'] = (dbl_m[0], dbl_m[1], 3)
            rec['tsu_beyond'] = (bey_m[0], bey_m[1], 3)
            rec['tsu_cellmag'] = (cmag_m[0], cmag_m[1], 3)
            rec['ext_singles'] = get_cl_fig3a_singles7('FINAL_p0_mega', 'primary')
            rec['ext_multi'] = get_cl('FINAL_p0_mega', 'ptmul', 'primary')
            rec['ext_m1261'] = get_cl('FINAL_p0_mega', 'm1261', 'primary')
            rec['domainome'] = get_cl('FINAL_p0_mega', 'domainome|lowid', 'primary')
            # Table S18 intentionally reports WT-view on the Canonical MegaScale split row (matches Zenodo v1.1.0).
            rec['pgym'] = get_cl('FINAL_p0_mega', 'pg|avg_lowid', 'primary', fallback_head='wt')

        rec['mgnify'] = mg_map.get(key, {}).get('mgnify', (np.nan, np.nan, 0))
        rec['rocklin'] = mg_map.get(key, {}).get('rocklin', (np.nan, np.nan, 0))
        records.append(rec)

    # Clean bolding across 3-seed HR ablations (excluding Canonical split, context control, single-run anchors)
    excl_bold = {'FINAL_p0_mega', 'FINAL_p0_ctx', 'FINAL_p0_s0', 'ESM3_small_open'}
    best_by_col: dict[str, set[str]] = {}
    for ck in all_cols:
        cands = []
        for rec in records:
            if rec['key'] in excl_bold or (ck in ood_cols and not rec['in_ood']):
                continue
            m, _, ns = rec[ck]
            if math.isfinite(m) and ns == 3:
                cands.append((round(m, 3), rec['key']))
        if not cands:
            best_by_col[ck] = set()
            continue
        max_v = max(v for v, _ in cands)
        best_by_col[ck] = {k for v, k in cands if v == max_v}

    def _fmt_s1(rec: dict[str, Any], ck: str) -> str:
        key = rec['key']
        m, sd, ns = rec[ck]
        if not math.isfinite(m):
            return C.MISSING_NA if (key, ck) in na_cells else C.MISSING_NE
        sfx = r'$^\dagger$' if key == 'FINAL_p0_mega' else ''
        cell = C.fmt_val_sd(m, sd, digits=3, bold=(key in best_by_col[ck]), compact=True, suffix=sfx)
        if key not in single_run_keys and 0 < ns < 3:
            cell += C.fmt_cov_badge(ns, 3)
        return cell

    rows_id: list[str] = []
    for idx_r, rec in enumerate(records):
        if rec['banner']:
            if idx_r > 0:
                rows_id.append(r'\midrule')
            rows_id.append(f'\\multicolumn{{{1 + len(id_cols)}}}{{@{{}}l}}{{\\textit{{{rec["banner"]}}}}} \\\\*')
        cells = [rec['label']] + [_fmt_s1(rec, ck) for ck in id_cols]
        rows_id.append(' & '.join(cells) + r' \\')

    p1a = write_tex('table_S1a_ablations_in_distribution_hr.tex', C.render_longtable(
        caption_title='ESM-MSR Ablations and Readout Variations: In-Distribution Proteolysis Benchmarks',
        caption_body=(
            r"Spearman's $\rho$ (mean $\pm$ SD across $n=3$ independent training seeds) across Homology-Restricted MegaScale test "
            r"(Overall/Singles: 33 domains; Doubles: 13 domains; unlinked latent Beyond $\rho$ and Cell mag.\ matching Table~\ref{tab:si_epistasis_hierarchy}) "
            r"and 4-part homology-held-out MGnify ($n=612{,}406$, 140,694 scaffolds) and Rocklin \textit{de novo} ($n=109{,}581$, 623 scaffolds) proteolysis benchmarks. "
            r"All arms use the unified deployed readout (WT-view on singles, Dual-view on multi-mutants; except explicit single-head/dual-always variants and antisymmetric dual-pass architectures) "
            r"with each arm's trained observation link (Tobit link for Tobit-trained arms; learned sigmoid link for Sigmoid+MSE; unlinked for Naive MSE and ESM-MSR [unlinked]). "
            r"Best 3-seed HR value per column is bolded (--- structurally N/A; \texttt{n.e.} not evaluated). "
            r"$^\dagger$Canonical MegaScale split (\texttt{mega\_splits}) is evaluated on its own 28-domain test split for MegaScale columns and on HR-held-out MGnify/Rocklin (excluded from bolding)."
        ),
        label='tab:si_ablations_in_distribution',
        col_spec='@{}l' + 'c' * len(id_cols) + '@{}',
        header_lines=[
            r'{} & \multicolumn{5}{c}{MegaScale Test} & \multicolumn{2}{c}{Held-Out Proteolysis} \\',
            r'\cmidrule(lr){2-6} \cmidrule(lr){7-8}',
            r'Ablation / Variant & Overall & Singles & Doubles & Beyond $\rho$ & Cell mag. & MGnify & Rocklin \\',
        ],
        body_rows=rows_id, ncols=1 + len(id_cols), fontsize=r'\footnotesize', tabcolsep='3.5pt',
    ))

    rows_ood: list[str] = []
    first_ood = True
    for rec in records:
        if not rec['in_ood']:
            continue
        if rec['banner']:
            if not first_ood:
                rows_ood.append(r'\midrule')
            rows_ood.append(f'\\multicolumn{{{1 + len(ood_cols)}}}{{@{{}}l}}{{\\textit{{{rec["banner"]}}}}} \\\\*')
        first_ood = False
        lbl_ood = r'Canonical MegaScale split$^{\dagger*}$' if rec['key'] == 'FINAL_p0_mega' else rec['label']
        cells = [lbl_ood] + [_fmt_s1(rec, ck) for ck in ood_cols]
        rows_ood.append(' & '.join(cells) + r' \\')

    p1b = write_tex('table_S1b_ablations_ood_hr.tex', C.render_longtable(
        caption_title='ESM-MSR Ablations and Readout Variations: Out-of-Distribution Benchmarks',
        caption_body=(
            r"Spearman's $\rho$ (mean $\pm$ SD across $n=3$ seeds) on out-of-distribution benchmarks matching Table~\ref{tab:si_ablations_in_distribution} "
            r"(omitting ESM-MSR [unlinked] and context control): "
            r"Thermostability Singles (7) averages pooled $\rho$ across Ssym, S461, K2369, S783, S2648, Q3421, and S8754; "
            r"PTMUL ($n=914$) and M1261 ($n=1{,}261$) report multi-mutant pooled $\rho$; "
            r"Domainome reports per-domain mean $\rho$ (436 held-out domains); and ProteinGym reports UniProt-grouped 5-category macro-average $\rho$ (176 held-out assays, using deployed WT/Dual readout where multi-mutant dual-view runs exist and WT-view elsewhere). "
            r"Best 3-seed HR value per column is bolded. "
            r"$^{\dagger*}$Canonical MegaScale split (\texttt{mega\_splits}) has partial external homology overlap (Table~\ref{tab:si_leakage_audit_main}) and is excluded from bolding."
        ),
        label='tab:si_ablations_ood',
        col_spec='@{}l' + 'c' * len(ood_cols) + '@{}',
        header_lines=[
            r'{} & \multicolumn{3}{c}{Thermostability} & \multicolumn{2}{c}{Held-Out DMS} \\',
            r'\cmidrule(lr){2-4} \cmidrule(lr){5-6}',
            r'Ablation / Variant & Singles (7) & PTMUL & M1261 & Domainome & ProteinGym \\',
        ],
        body_rows=rows_ood, ncols=1 + len(ood_cols), fontsize=r'\footnotesize', tabcolsep='4.5pt',
    ))
    return [p1def, p1a, p1b]


def _apply_b_caption(tex: str, B: int) -> str:
    b_tex = f'{B:,}'.replace(',', '{,}')
    tex = tex.replace(r'$B=10{,}000$', f'$B={b_tex}$')
    tex = tex.replace(r'$B=10,000$', f'$B={b_tex}$')
    return tex


# Superseded / deleted table filenames to prune cleanly from OUT_DIR
SUPERSEDED_FILES = (
    'table_S1_ablations_summary.tex',
    'table_S2a_megascale_overall_stab_destab.tex',
    'table_S2c_megascale_megasplits.tex',
    'table_S2d_megascale_backbone_origin.tex',
    'table_S2e_megasplits_backbone_origin.tex',
    'table_S3c_megasplits_epistasis.tex',
    'table_S4_thermostability_all.tex',
    'table_S4a_thermostability_part1.tex',
    'table_S4a_thermostability_singles_hr.tex',
    'table_S4b_thermostability_part2.tex',
    'table_S4b_thermostability_multis_hr.tex',
    'table_S4c_thermostability_all_canonical.tex',
    'table_S4c_thermostability_rmse_and_ssym_antisym.tex',
    'table_S4g_ptmulc_m1261c_all_models.tex',
    'table_S4h_ptmulc_m1261c_canonical_megascale.tex',
    'table_S5a_heldout_ood_benchmarks.tex',
    'table_S5a5_ood_rocklin_all.tex',
    'table_S5a6_ood_rocklin_ge10.tex',
    'table_S6a_ndcg96_and_property_gain.tex',
    'table_S6b_screening_enrichment.tex',
    'table_S6c_megasplits_ndcg96_and_screening.tex',
    # Pre-rename filenames replaced by explicit _hr / _canonical suffixes
    'table_S1a_ablations_in_distribution.tex',
    'table_S1b_ablations_ood.tex',
    'table_S2a_megascale_overall_singles.tex',
    'table_S2a_megasplits_overall_singles.tex',
    'table_S2a2_megascale_stab_destab.tex',
    'table_S2a2_megasplits_stab_destab.tex',
    'table_S2b_megascale_doubles.tex',
    'table_S2b_megasplits_doubles.tex',
    'table_S2d1_megascale_backbone.tex',
    'table_S2e1_megasplits_backbone.tex',
    'table_S2d2_megascale_origin.tex',
    'table_S2e2_megasplits_origin.tex',
    'table_S2f_megasplits_homology_trend.tex',
    'table_S3a_epistasis_hierarchy.tex',
    'table_S3a_megasplits_epistasis_hierarchy.tex',
    'table_S3b_epistasis_calibration_mcc.tex',
    'table_S3b_megasplits_epistasis_calibration_mcc.tex',
    'table_S3d_epistasis_smoother_sensitivity.tex',
    'table_S3e_tobit_baselines_epistasis.tex',
    'table_S4c_ssym_antisymmetry.tex',
    'table_S4d_ptmul_additivity_counterfactual.tex',
    'table_S5a1_ood_proteingym.tex',
    'table_S5a2_ood_domainome.tex',
    'table_S5a3_ood_mgnify_all.tex',
    'table_S5a4_ood_mgnify_ge10.tex',
    'table_S5a5_ood_rocklin_all_and_ge10.tex',
    'table_S5b_proteingym_sigma_categories.tex',
    'table_S5c_proteingym_all_models_categories.tex',
    'table_S5d_split_comparison_mutually_heldout.tex',
    'table_S5e_pareto_thermo_vs_nonstab.tex',
    'table_S6a1_megascale_ndcg96.tex',
    'table_S6a1_megasplits_ndcg96.tex',
    'table_S6a2_property_gain.tex',
    'table_S6a2_megasplits_property_gain.tex',
    'table_S6b1_screening_megascale_nocys.tex',
    'table_S6b1_megasplits_screening_megascale_nocys.tex',
    'table_S6b2_screening_domainome.tex',
    'table_S6b3_screening_pgym_activity.tex',
    'table_S6b4_screening_pgym_enzymes.tex',
)


def main() -> None:
    global B_REPORTED
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Uniform bootstrap count B (default 1000)')
    ap.add_argument('--skip-s1', action='store_true', help='Skip rebuilding Tables S1a/S1b and keep existing files')
    ap.add_argument(
        '--only',
        default='all',
        help='Target selector: "all", "s1", or comma-separated subset from {s0,s0b,s3,s4,s5,s6,s7,s1} (e.g. "s3,s4")',
    )
    args = ap.parse_args()
    B_REPORTED = int(args.B)
    C.LEAK_INDEX.reload()

    only_tokens = [tok.strip().lower() for tok in str(args.only).split(',') if tok.strip()]
    if only_tokens == ['s1def']:
        print('[S1def only] Building Table S1 ablation definitions...')
        print(' ', build_table_s1_ablation_definitions())
        return
    if only_tokens == ['s1']:
        print('[S1 only] Building Tables S1 definitions + S1a--S1b...')
        generated = build_table_s1_ablations()
        for gp in generated:
            print(' ', gp)
        return

    if only_tokens != ['all']:
        valid = {'s0', 's0b', 's2', 's3', 's4', 's7', 's5', 's6', 's1', 's1def'}
        bad = [t for t in only_tokens if t not in valid]
        if bad:
            raise ValueError(f'Unknown --only targets {bad}; expected "all" or subset of {sorted(valid)}')
        if 's0' in only_tokens:
            print('[s0] Building live Tables S1--S2 (table_S0_dataset_summary.tex)...')
            build_table_s0_dataset_summary()
        if 's0b' in only_tokens:
            print('[s0b] Building Table S3 (table_S0b_model_parameter_counts.tex)...')
            build_table_s0b_model_parameter_counts()
        if 's7' in only_tokens:
            print('[s7] Building Tables S4--S6 (table_S7_leakage_audit_summary.tex)...')
            build_table_s7_leakage_audit_summary()
        if 's2' in only_tokens:
            print('[s2] Building Part B MegaScale tables (S2a, S2a2, S2b, S2d, S2e HR & Canonical)...')
            extra_df = _load_extra_df()
            tobit_df = _load_tobit_df()
            sd_lk = CoreSDLookup()
            build_table_s2a_hr_and_canonical(extra_df, tobit_df, sd_lk)
            build_table_s2b_hr_and_canonical(extra_df, tobit_df, sd_lk)
            build_table_s2de_backbone_origin_hr_and_canonical(extra_df, tobit_df, sd_lk)
        if 's3' in only_tokens:
            print('[s3] Building Part B Epistasis tables (S3a, S3b HR & Canonical)...')
            extra_df = _load_extra_df()
            tobit_df = _load_tobit_df()
            sd_lk = CoreSDLookup()
            build_table_s3_epistasis_hr_and_canonical(extra_df, tobit_df, sd_lk)
        if 's4' in only_tokens:
            print('[s4] Building Part C External Thermostability tables (S4a HR, S4b Canonical, Ssym)...')
            extra_df = _load_extra_df()
            tobit_df = _load_tobit_df()
            sd_lk = CoreSDLookup()
            build_table_s4_thermostability(extra_df, tobit_df, sd_lk)
            for old_f in (
                'table_S4a_thermostability_singles_hr.tex',
                'table_S4b_thermostability_multis_hr.tex',
                'table_S4c_thermostability_all_canonical.tex',
            ):
                old_p = OUT_DIR / old_f
                if old_p.exists():
                    old_p.unlink()
        if 's5' in only_tokens:
            print('[s5] Building Part D Held-Out OOD tables (S5a1--S5a5, S5b, S5c)...')
            extra_df = _load_extra_df()
            tobit_df = _load_tobit_df()
            sd_lk = CoreSDLookup()
            build_table_s5_heldout_ood(extra_df, tobit_df, sd_lk)
        if 's6' in only_tokens:
            print('[s6] Building Part E Practical Virtual Screening & Property Gain tables (S6a--S6b)...')
            extra_df = _load_extra_df()
            tobit_df = _load_tobit_df()
            sd_lk = CoreSDLookup()
            build_table_s6_screening_and_ndcg(extra_df, tobit_df, sd_lk)
        if 's1' in only_tokens:
            print('[s1] Building Tables S1 definitions + S1a--S1b...')
            build_table_s1_ablations()
        elif 's1def' in only_tokens:
            print('[s1def] Building Table S1 ablation definitions...')
            build_table_s1_ablation_definitions()
    else:
        extra_df = _load_extra_df()
        tobit_df = _load_tobit_df()
        sd_lk = CoreSDLookup()
        print(f'Loaded extra={len(extra_df)}, tobit={len(tobit_df)}, core_sd={len(sd_lk.df)} rows (UniStab leak inv={C.LEAK_INDEX.has_unistab_inv})')

        # Generate all Parts A -> F in exact canonical order
        print('[Part A] Dataset Summaries, Comparator Provenance, Leakage Audit...')
        build_table_s0_dataset_summary()
        build_table_s0b_model_parameter_counts()
        build_table_s7_leakage_audit_summary()

        print('[Part B] Paired HR -> Canonical MegaScale & Epistasis...')
        build_table_s2a_hr_and_canonical(extra_df, tobit_df, sd_lk)
        build_table_s2b_hr_and_canonical(extra_df, tobit_df, sd_lk)
        build_table_s2de_backbone_origin_hr_and_canonical(extra_df, tobit_df, sd_lk)
        build_table_s3_epistasis_hr_and_canonical(extra_df, tobit_df, sd_lk)

        print('[Part C] External Thermostability (HR Singles, HR Multis, Comprehensive Canonical, Ssym)...')
        build_table_s4_thermostability(extra_df, tobit_df, sd_lk)

        print('[Part D] Held-Out OOD Generalization (HR-Only)...')
        build_table_s5_heldout_ood(extra_df, tobit_df, sd_lk)

        print('[Part E] Practical Virtual Screening & Property Gain...')
        build_table_s6_screening_and_ndcg(extra_df, tobit_df, sd_lk)

        if args.skip_s1:
            print('[Part F] Skipping S1a/S1b (--skip-s1)...')
        else:
            print('[Part F] Ablations S1a/S1b...')
            build_table_s1_ablations()

        # Clean superseded/deleted .tex files
        for old_f in SUPERSEDED_FILES:
            old_p = OUT_DIR / old_f
            if old_p.exists():
                old_p.unlink()

    generated = sorted(OUT_DIR.glob('table_S*.tex'))
    print(f'\nDone! Generated {len(generated)} SI LaTeX table files in {OUT_DIR}')
    for p in generated:
        print(' ', p.name)


if __name__ == '__main__':
    main()

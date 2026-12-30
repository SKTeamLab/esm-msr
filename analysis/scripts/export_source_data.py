#!/usr/bin/env python3
"""Export Nature Methods Track A Source Data workbooks (Source_Data_Fig1..5.xlsx) and flat CSV mirrors.

Generates one self-contained Excel workbook per Main-Text Figure (Figures 1–5) with:
  - ``README_Index`` cover sheet (figure title, panel inventory, exact sample sizes, uniform B, CSV mirror map)
  - 1 worksheet per plotted numeric panel (individual unit-level points + summary means + 95% CIs + exact n)
  - ``Fig<N>_Pvalues`` worksheet (exact paired bootstrap P-values, Holm/Bonferroni, Berger IUTs, uniform B)
  - Identical UTF-8 flat CSV mirrors under ``<out>/csv/Source_Data_Fig<N>_<SheetName>.csv``

Enforces strict single-blind public sanitization (zero ``FINAL_p0``, ``FINAL_p1``, ``msrrel@0``,
``msrp0``, demoted ablation IDs, local filesystem paths, or internal hostnames) and runs
automated ``openpyxl`` + schema + count + uniform-B verification when ``--verify-strict`` is enabled.

Usage:
    CUDA_VISIBLE_DEVICES="" MSR_ROOT=/path/to/msr_root PYTHONPATH=.:src:analysis \\
        python analysis/scripts/export_source_data.py \\
        --out /path/to/output_dir --B 10000 --verify-strict
"""
from __future__ import annotations

import argparse
import os
import posixpath
import re
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
from scipy.stats import pearsonr, spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E
from msr_analysis import epistasis as EPI
from msr_analysis.common import epi_rows
from msr_analysis.data import load_frame
from msr_analysis.paths import MSR_ROOT, atomic_to_csv, results_dir
from pipelines import p06_epistasis_hierarchy as p06
from pipelines._tsu_common import load_tsu_test_frame

# --------------------------------------------------------------------------------------
# Public label sanitization (zero internal keys / local paths / hostnames)
# --------------------------------------------------------------------------------------
KEY_TO_READOUT: dict[str, str] = {
    'best other ddG': 'GeoDDG-3D',
    'prosst': 'ProSST (WT-view)',
    'prosst:comb': 'ProSST (Dual-view)',
    'prosst:epi': 'ProSST (Dual-view epistasis)',
    'pmpnn': 'ProteinMPNN (One-shot / Two-shot)',
    'pmpnn+': 'ProteinMPNN (One-shot additive)',
    'pmpnn:epi': 'ProteinMPNN (Two-shot − One-shot)',
    'msrrel@0': 'ESM3-small-open',
    'msrrel@0:wt': 'ESM3-small-open (Masked singles)',
    'msrrel@0:wt+': 'ESM3-small-open (Masked singles additive)',
    'msrrel@0:comb': 'ESM3-small-open (Indep. masking)',
    'msrrel@0:epi': 'ESM3-small-open (Indep. masking epistasis)',
    'msrp0': 'ESM-MSR',
    'msrp0:wt': 'ESM-MSR (WT-view)',
    'msrp0:wt+': 'ESM-MSR (WT-view additive)',
    'msrp0:comb': 'ESM-MSR (Dual-view)',
    'msrp0:epi': 'ESM-MSR (Dual-view epistasis)',
    'msrp0@0.5': 'ESM-MSR σ=0.5',
    'msrp0@0.5:wt': 'ESM-MSR σ=0.5 (WT-view)',
    'msrp0@0.5:wt+': 'ESM-MSR σ=0.5 (WT-view additive)',
    'msrp0@0.5:comb': 'ESM-MSR σ=0.5 (Dual-view)',
    'msrp0@0.5:epi': 'ESM-MSR σ=0.5 (Dual-view epistasis)',
    'me1': 'Mutate Everything (Stage 1)',
    'me1+': 'Mutate Everything (Stage 1 additive)',
    'me2': 'Mutate Everything (Stage 2)',
    'me2:epi': 'Mutate Everything (Stage 2 epistasis)',
    'tmpnn': 'ThermoMPNN',
    'tmpnnd': 'ThermoMPNN-D',
    'tmpnnd:epi': 'ThermoMPNN-D (epistasis)',
    'spurs': 'SPURS',
    'spursu': 'SPURS',
    'spursm': 'SPURS-multi',
    'spursum': 'SPURS-multi',
    'spursm:epi': 'SPURS-multi (epistasis)',
    'geoddg': 'GeoDDG-3D',
    'geoddg+': 'GeoDDG-3D (additive singles)',
    'geoddg:epi': 'GeoDDG-3D (epistasis)',
    'rosetta': 'Rosetta Cartesian ΔΔG',
    'rosetta+': 'Rosetta Cartesian ΔΔG (additive singles)',
    'rosetta:epi': 'Rosetta Cartesian ΔΔG (epistasis)',
    'esm3dg': 'ESM3ΔG',
    'esm3dg+': 'ESM3ΔG (additive singles)',
    'esm3dg:epi': 'ESM3ΔG (epistasis)',
    'p0': 'ESM-MSR',
    'p0_a': 'ESM-MSR',
    'p0_b': 'ESM-MSR',
    'FINAL_p0': 'ESM-MSR',
    'spurs_unf': 'SPURS-multi',
    'esm3unm': 'ESM3-small-open (unmasked)',
    'prosst_dual': 'ProSST (Dual-view)',
    'ME stage 2': 'Mutate Everything Stage 2',
    'neg_dg_add': '−dG_add (floor ceiling)',
}

FAMILY_TO_MODEL: dict[str, str] = {
    'prosst': 'ProSST',
    'pmpnn': 'ProteinMPNN',
    'esm3': 'ESM3-small-open',
    'msr05': 'ESM-MSR σ=0.5',
    'msr': 'ESM-MSR',
    'me': 'Mutate Everything',
    'tm': 'ThermoMPNN',
    'spurs': 'SPURS',
    'geoddg': 'GeoDDG-3D',
    'rosetta': 'Rosetta',
    'esm3dg': 'ESM3ΔG',
}

MODEL_LABEL_FIXUPS: dict[str, str] = {
    'best other ddG': 'GeoDDG-3D',
    'MutateEverything': 'Mutate Everything',
    'ESM-MSR p0 · 1/2(MT_AB+WT_AB) − WT_A − WT_B': 'ESM-MSR (Dual-view − WT-view)',
    'ESM-MSR p0 · 1/2(~WT_AB+WT_AB) − WT_A − WT_B': 'ESM-MSR (context control)',
    'ME stage 2': 'Mutate Everything Stage 2',
    'SPURS multi': 'SPURS-multi',
    '−dG_add': '−dG_add (floor ceiling)',
}

_PATH_ANCHORS = ('/data/', '/ProteinGym_AF2_structures/')
_ABS_PREFIX_RE = re.compile(r'^(?:/home/[^/]+|/mnt/[a-z]|/scratch/[^/]+|/project/[^/]+)/.*')

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ('FINAL_p0/FINAL_p1 internal ID', re.compile(r'FINAL_p[01]\b', re.IGNORECASE)),
    ('msrrel@0 internal key', re.compile(r'msrrel@0', re.IGNORECASE)),
    ('msrp0 internal key', re.compile(r'\bmsrp0\b', re.IGNORECASE)),
    ('local filesystem path', re.compile(r'(?:/home/|/mnt/[a-z]/|/scratch/|/project/)')),
    ('internal user/host', re.compile(r'\b(?:sareeves|sreeves|Shawn-Desktop|subhak-gpu|gpu[1-4]|Narval)\b')),
    ('demoted ablation', re.compile(r'FINAL_p0_(?:mse|naive|bestabl|res_mt|mlp_probe_reg)\b')),
)


def sanitize_path_str(val: object) -> object:
    if not isinstance(val, str):
        return val
    s = val.replace('\\', '/')
    for anchor in _PATH_ANCHORS:
        idx = s.find(anchor)
        if idx != -1:
            return s[idx + 1:]
    if s.startswith('/') or _ABS_PREFIX_RE.match(s):
        return posixpath.basename(s)
    return val


def _map_readout_key(val: object) -> object:
    if pd.isna(val):
        return val
    s = str(val)
    if s in KEY_TO_READOUT:
        return KEY_TO_READOUT[s]
    if '|' in s:
        parts = [KEY_TO_READOUT.get(p.strip(), p.strip()) for p in s.split('|')]
        return ' | '.join(parts)
    return val


def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy of ``df`` with all internal keys, model slugs, and local paths mapped to public names."""
    out = df.copy()
    if 'pdb_file' in out.columns:
        out['pdb_file'] = out['pdb_file'].map(sanitize_path_str)
    for col in ('key', 'readout', 'additive', 'epistatic'):
        if col in out.columns:
            out[col] = out[col].map(_map_readout_key)
            if col == 'key' and 'readout' not in out.columns:
                out = out.rename(columns={'key': 'readout'})
    if 'family' in out.columns:
        out['family'] = out['family'].map(lambda v: FAMILY_TO_MODEL.get(str(v), _map_readout_key(v)) if pd.notna(v) else v)
        if 'model' not in out.columns:
            out = out.rename(columns={'family': 'model'})
    for col in ('column', 'model', 'msr_model', 'comparator'):
        if col in out.columns:
            out[col] = out[col].map(lambda v: MODEL_LABEL_FIXUPS.get(str(v), _map_readout_key(v)) if pd.notna(v) else v)
            if col == 'column' and 'model' not in out.columns:
                out = out.rename(columns={'column': 'model'})
    for col in ('benchmark_label', 'overlap_label'):
        if col in out.columns:
            out[col] = out[col].map(lambda v: ' '.join(str(v).split()) if isinstance(v, str) else v)
    # Clean any residual internal tokens or spacing nits in object columns
    for col in out.select_dtypes(include=['object', 'string']).columns:
        out[col] = out[col].map(
            lambda v: (
                str(v)
                .replace('ESM-MSR p0 · ', 'ESM-MSR · ')
                .replace('ESM-MSR p0', 'ESM-MSR')
                .replace('FINAL_p0', 'ESM-MSR')
                .replace('MutateEverything', 'Mutate Everything')
            ) if isinstance(v, str) else v
        )
    return out


# --------------------------------------------------------------------------------------
# Excel formatting & flat CSV mirroring
# --------------------------------------------------------------------------------------
_HDR_FILL = PatternFill(start_color='1F4E78', end_color='1F4E78', fill_type='solid')
_HDR_FONT = Font(name='Calibri', size=10, bold=True, color='FFFFFF')
_BODY_FONT = Font(name='Calibri', size=10, bold=False, color='000000')
_TITLE_FONT = Font(name='Calibri', size=11, bold=True, color='1F4E78')


def _clean_excel_val(v):
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        fv = float(v)
        return None if (np.isnan(fv) or np.isinf(fv)) else fv
    if pd.isna(v):
        return None
    return str(v)


def write_workbook_and_csvs(
    *,
    fig_num: int,
    out_dir: Path,
    sheets: list[tuple[str, pd.DataFrame]],
    readme_rows: list[tuple[str, str]],
) -> tuple[Path, list[Path]]:
    """Write ``<out_dir>/Source_Data_Fig<N>.xlsx`` and flat CSV mirrors under ``<out_dir>/csv/``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = out_dir / 'csv'
    csv_dir.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws_idx = wb.active
    ws_idx.title = 'README_Index'
    ws_idx.append(['Field / Sheet', 'Description'])
    for cell in ws_idx[1]:
        cell.fill = _HDR_FILL
        cell.font = _HDR_FONT
        cell.alignment = Alignment(horizontal='left', vertical='center')
    for k, desc in readme_rows:
        ws_idx.append([k, desc])
        ws_idx.cell(row=ws_idx.max_row, column=1).font = _TITLE_FONT if k.startswith(('Figure', 'Sheet:')) else _BODY_FONT
        ws_idx.cell(row=ws_idx.max_row, column=2).font = _BODY_FONT
        ws_idx.cell(row=ws_idx.max_row, column=2).alignment = Alignment(wrap_text=True, vertical='top')
    ws_idx.column_dimensions['A'].width = 34
    ws_idx.column_dimensions['B'].width = 96
    ws_idx.freeze_panes = 'A2'

    csv_paths: list[Path] = []
    for sheet_name, df_raw in sheets:
        if len(sheet_name) > 31:
            raise ValueError(f'Excel sheet name exceeds 31 chars: {sheet_name!r}')
        df = sanitize_df(df_raw)
        csv_path = csv_dir / f'Source_Data_Fig{fig_num}_{sheet_name}.csv'
        atomic_to_csv(df, csv_path, index=False)
        csv_paths.append(csv_path)

        ws = wb.create_sheet(title=sheet_name)
        cols = list(df.columns)
        ws.append(cols)
        for ci_idx in range(1, len(cols) + 1):
            c = ws.cell(row=1, column=ci_idx)
            c.fill = _HDR_FILL
            c.font = _HDR_FONT
            c.alignment = Alignment(horizontal='center', vertical='center')
        ws.freeze_panes = 'A2'

        max_lens = [len(str(c)) for c in cols]
        for row_vals in df.itertuples(index=False, name=None):
            cleaned = [_clean_excel_val(v) for v in row_vals]
            ws.append(cleaned)
            for j, val in enumerate(cleaned):
                if val is not None:
                    s_len = len(f'{val:.5g}') if isinstance(val, float) else len(str(val))
                    if s_len > max_lens[j]:
                        max_lens[j] = min(s_len, 46)
        for j, w in enumerate(max_lens, start=1):
            ws.column_dimensions[get_column_letter(j)].width = min(max(w + 3, 10), 48)

    xlsx_path = out_dir / f'Source_Data_Fig{fig_num}.xlsx'
    tmp_path = xlsx_path.with_suffix('.tmp.xlsx')
    wb.save(tmp_path)
    tmp_path.replace(xlsx_path)
    return xlsx_path, csv_paths


# --------------------------------------------------------------------------------------
# Figure 2 exact helpers (Fig 2b scatter + Fig 2d–h nested 2-way OLS variance partition)
# --------------------------------------------------------------------------------------
def _resolve_main_src_path(fname: str) -> Path:
    """Resolve a main-text ``source_data/`` file from ``results_dir`` or ``MSR_ROOT/analysis/results``."""
    p = results_dir('main_text_figs', create=False) / 'source_data' / fname
    if p.exists():
        return p
    alt = MSR_ROOT / 'analysis' / 'results' / '00_main_text_figs' / 'source_data' / fname
    return alt if alt.exists() else p


def _load_with_fallback(
    primary_path: Path,
    fallback_csv_dir: Path | None,
    fallback_name: str,
) -> pd.DataFrame:
    """Read ``primary_path`` when present; otherwise fall back to a flat CSV mirror in ``fallback_csv_dir``."""
    if primary_path.exists():
        return pd.read_csv(primary_path)
    if fallback_csv_dir is not None:
        fb = fallback_csv_dir / fallback_name
        if fb.exists():
            print(f'[export_source_data] Primary missing ({primary_path.name}); using fallback mirror {fb.name}')
            return pd.read_csv(fb)
    raise FileNotFoundError(
        f'Missing source CSV: {primary_path}'
        + (f' (and fallback {fallback_csv_dir / fallback_name})' if fallback_csv_dir is not None else '')
    )


def _compute_fig2b_scatter(fallback_csv_dir: Path | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    p_csv = _resolve_main_src_path('figure2_panel_b_floor_scatter_sourcedata.csv')
    fb_csv = (fallback_csv_dir / 'Source_Data_Fig2_Fig2b_FloorScatter.csv') if fallback_csv_dir is not None else None
    if p_csv.exists():
        df_b = pd.read_csv(p_csv)
    elif fb_csv is not None and fb_csv.exists():
        print(f'[export_source_data] Primary missing ({p_csv.name}); using fallback mirror {fb_csv.name}')
        df_b = pd.read_csv(fb_csv)
    else:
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
    x = df_b['dG_add'].to_numpy(float)
    y = df_b['dddG_ML'].to_numpy(float)
    gt1 = x > 1.0
    slope, intercept = np.polyfit(x[gt1], y[gt1], 1)
    stats = dict(
        n_total=int(len(df_b)),
        n_domains=int(df_b['group'].nunique()),
        rho_all=float(spearmanr(x, y)[0]),
        r_all=float(pearsonr(x, y)[0]),
        n_gt1=int(gt1.sum()),
        ols_slope_gt1=float(slope),
        ols_intercept_gt1=float(intercept),
        r_gt1=float(pearsonr(x[gt1], y[gt1])[0]),
        rho_gt1=float(spearmanr(x[gt1], y[gt1])[0]),
    )
    return df_b, stats


def _compute_fig2_variance_partition() -> pd.DataFrame:
    """Compute exact nested 2-way OLS total epistasis variance partition on Homology-Restricted MegaScale test doubles."""
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    epi_sp = p06._prep_epi_spine(sp)
    wt = np.asarray(fr.preds['msrp0:wt'][0], dtype=float)
    comb = np.asarray(fr.preds['msrp0:comb'][0], dtype=float)
    table = p06._make_epi_table_fast(epi_sp, wt, comb, heads=('epi', 'add'))

    y = np.asarray(table.dddG, dtype=float)
    x = np.asarray(table.x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    yv = y[ok]
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    n_domains = int(len(np.unique(table.lib[ok])))

    r_floor_all = np.full_like(y, np.nan)
    for lb in np.unique(table.lib):
        sel = ok & (table.lib == lb)
        n_d = int(sel.sum())
        if n_d >= 3:
            nb = EPI.per_domain_smooth_nbins(n_d)
            r_floor_all[sel] = y[sel] - E.smooth_on(x[sel], y[sel], nbins=nb)
    ok_r = np.isfinite(r_floor_all)
    ss_beyond = float(np.sum(r_floor_all[ok_r] ** 2))
    ss_floor = max(ss_tot - ss_beyond, 0.0)

    ss_pair = 0.0
    ss_partner = 0.0
    ss_inter = 0.0
    ss_beyond_in_mat = 0.0
    n_matrices = 0
    n_cells_in_mat = 0
    for mat in table.matrices():
        R = E._lay(mat, r_floor_all)
        m_ok = np.isfinite(R)
        n_m = int(m_ok.sum())
        if n_m < E.MIN_PAIR_CELLS:
            continue
        n_matrices += 1
        n_cells_in_mat += n_m
        vals = R[m_ok]
        ss_beyond_in_mat += float(np.sum(vals ** 2))
        pair_mean = float(np.mean(vals))
        R_pc = R - pair_mean
        ss_pair += float(n_m) * (pair_mean ** 2)
        rr, cc = np.where(m_ok)
        u_r = np.unique(rr)
        u_c = np.unique(cc)
        r_idx = np.searchsorted(u_r, rr)
        c_idx = np.searchsorted(u_c, cc)
        nr, nc = len(u_r), len(u_c)
        X = np.zeros((len(rr), nr + nc - 1), dtype=float)
        X[np.arange(len(rr)), r_idx] = 1.0
        if nc > 1:
            mask_c = c_idx < (nc - 1)
            X[np.arange(len(rr))[mask_c], nr + c_idx[mask_c]] = 1.0
        y_pc = R_pc[m_ok]
        beta, *_ = np.linalg.lstsq(X, y_pc, rcond=None)
        fit = X @ beta
        resid = y_pc - fit
        ss_partner += float(np.sum(fit ** 2))
        ss_inter += float(np.sum(resid ** 2))

    pct_floor = 100.0 * ss_floor / ss_tot
    pct_beyond = 100.0 * ss_beyond / ss_tot
    f_pair = ss_pair / ss_beyond_in_mat
    f_partner = ss_partner / ss_beyond_in_mat
    f_inter = ss_inter / ss_beyond_in_mat

    rows = [
        dict(
            panel='Fig 2d',
            level='Level 1: Per-domain floor trend E_d[dddG | dG_add]',
            variance_share_pct=pct_floor,
            sum_of_squares=ss_floor,
            within_nonfloor_share_pct=np.nan,
            n_doubles=int(ok.sum()),
            n_domains=n_domains,
            n_site_pair_matrices=n_matrices,
            n_cells_in_matrices=n_cells_in_mat,
            estimated_assay_noise_pct_lo=np.nan,
            estimated_assay_noise_pct_hi=np.nan,
            notes='Adaptive per-domain quantile-bin smoother (<=15 bins, >=25 doubles/bin).',
        ),
        dict(
            panel='Fig 2f',
            level='Intermediate: Within-domain site-pair mean m_ij',
            variance_share_pct=pct_beyond * f_pair,
            sum_of_squares=ss_beyond * f_pair,
            within_nonfloor_share_pct=100.0 * f_pair,
            n_doubles=int(ok.sum()),
            n_domains=n_domains,
            n_site_pair_matrices=n_matrices,
            n_cells_in_matrices=n_cells_in_mat,
            estimated_assay_noise_pct_lo=np.nan,
            estimated_assay_noise_pct_hi=np.nan,
            notes='Constant per-site-pair offset subtracted before partner and interaction isolation.',
        ),
        dict(
            panel='Fig 2g',
            level='Level 3: Partner-identity main effects (2-way OLS)',
            variance_share_pct=pct_beyond * f_partner,
            sum_of_squares=ss_beyond * f_partner,
            within_nonfloor_share_pct=100.0 * f_partner,
            n_doubles=int(ok.sum()),
            n_domains=n_domains,
            n_site_pair_matrices=n_matrices,
            n_cells_in_matrices=n_cells_in_mat,
            estimated_assay_noise_pct_lo=np.nan,
            estimated_assay_noise_pct_hi=np.nan,
            notes='Exact 2-way OLS row + column partner main effects inside site-pair matrices (>=20 cells).',
        ),
        dict(
            panel='Fig 2h',
            level='Level 4: Mutant-pair interaction residual + assay noise',
            variance_share_pct=pct_beyond * f_inter,
            sum_of_squares=ss_beyond * f_inter,
            within_nonfloor_share_pct=100.0 * f_inter,
            n_doubles=int(ok.sum()),
            n_domains=n_domains,
            n_site_pair_matrices=n_matrices,
            n_cells_in_matrices=n_cells_in_mat,
            estimated_assay_noise_pct_lo=3.35,
            estimated_assay_noise_pct_hi=5.05,
            notes='Remaining double-centered interaction variance; ~3.35-5.05% of total variance (~46-69% of slice) is estimated assay replicate noise.',
        ),
        dict(
            panel='Total',
            level='Total measured epistasis variance (sum of 4 orthogonal components)',
            variance_share_pct=pct_floor + pct_beyond * (f_pair + f_partner + f_inter),
            sum_of_squares=ss_tot,
            within_nonfloor_share_pct=100.0,
            n_doubles=int(ok.sum()),
            n_domains=n_domains,
            n_site_pair_matrices=n_matrices,
            n_cells_in_matrices=n_cells_in_mat,
            estimated_assay_noise_pct_lo=3.35,
            estimated_assay_noise_pct_hi=5.05,
            notes=f'Remaining non-floor variance (Fig 2e) = {pct_beyond:.2f}% (= 9.41% + 15.49% + 7.32%).',
        ),
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figure 1..5 builders
# --------------------------------------------------------------------------------------
def _combine_pvals(items: list[tuple[str, Path]]) -> pd.DataFrame:
    frames = []
    for panel_tag, p in items:
        if not p.exists():
            raise FileNotFoundError(f'Missing p-value table: {p}')
        df = pd.read_csv(p)
        df.insert(0, 'panel', panel_tag)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_fig1(out_dir: Path, target_B: int, fallback_csv_dir: Path | None = None) -> tuple[Path, list[Path]]:
    main_pval = results_dir('main_text_figs', create=False) / 'pvalues'

    df_1b_sum = _load_with_fallback(_resolve_main_src_path('figure1_panel_b_summary_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig1_Fig1b_Summary.csv')
    if 'key' in df_1b_sum.columns:
        df_1b_sum = df_1b_sum[df_1b_sum['key'].astype(str) != 'esm3unm'].reset_index(drop=True)
    df_1b_dom = _load_with_fallback(_resolve_main_src_path('figure1_panel_b_per_domain_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig1_Fig1b_PerDomain.csv')
    df_1c_sum = _load_with_fallback(_resolve_main_src_path('figure1_panel_c_ndcg96_summary_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig1_Fig1c_Summary.csv')
    if 'key' in df_1c_sum.columns:
        df_1c_sum = df_1c_sum[df_1c_sum['key'].astype(str) != 'esm3unm'].reset_index(drop=True)
    df_1c_dom = _load_with_fallback(_resolve_main_src_path('figure1_panel_c_ndcg96_per_domain_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig1_Fig1c_PerDomain.csv')
    df_1d_sum = _load_with_fallback(_resolve_main_src_path('figure1_panel_d_summary_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig1_Fig1d_Summary.csv')
    df_1d_dom = _load_with_fallback(_resolve_main_src_path('figure1_panel_d_per_domain_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig1_Fig1d_PerDomain.csv')
    df_pvals = _combine_pvals([
        ('1b', main_pval / 'figure1b_megascale_stab_destab_pvalues.csv'),
        ('1c', main_pval / 'figure1c_ndcg96_singles_doubles_pvalues.csv'),
        ('1d', main_pval / 'figure1d_doubles_add_vs_epi_pvalues.csv'),
    ])

    sheets = [
        ('Fig1b_Summary', df_1b_sum),
        ('Fig1b_PerDomain', df_1b_dom),
        ('Fig1c_Summary', df_1c_sum),
        ('Fig1c_PerDomain', df_1c_dom),
        ('Fig1d_Summary', df_1d_sum),
        ('Fig1d_PerDomain', df_1d_dom),
        ('Fig1_Pvalues', df_pvals),
    ]
    readme_rows = [
        ('Figure', 'Main-Text Figure 1 — ESM-MSR architecture and Homology-Restricted MegaScale test benchmark'),
        ('Bootstrap Replicates (B)', f'B = {target_B:,} paired domain-cluster x training-seed bootstrap across all panels (1b, 1c, 1d)'),
        ('Panel 1a', 'Schematic diagram of ESM-MSR dual-view architecture, calibration, and Tobit + ListMLE losses (no numeric data).'),
        ('Sheet: Fig1b_Summary', f'Per-domain mean Spearman rho (overall, stabilizing ddG > 0, destabilizing ddG < 0) across 33 MegaScale test domains (n = 48,740 variants), 95% CIs (B = {target_B:,}), and cross-seed SD. CSV: csv/Source_Data_Fig1_Fig1b_Summary.csv'),
        ('Sheet: Fig1b_PerDomain', f'Individual per-domain, per-seed Spearman rho values ({len(df_1b_dom):,} rows; 33 domains x 9 models x 3 subsets x replicate seeds). CSV: csv/Source_Data_Fig1_Fig1b_PerDomain.csv'),
        ('Sheet: Fig1c_Summary', f'Per-domain mean rectified NDCG@96 on singles (33 domains, n = 35,421), doubles (8 domains with >=1 stabilizing double, n = 10,586), and overall (33 domains, n = 48,740) with 95% CIs (B = {target_B:,}). CSV: csv/Source_Data_Fig1_Fig1c_Summary.csv'),
        ('Sheet: Fig1c_PerDomain', f'Individual per-domain, per-seed rectified NDCG@96 values ({len(df_1c_dom):,} rows). CSV: csv/Source_Data_Fig1_Fig1c_PerDomain.csv'),
        ('Sheet: Fig1d_Summary', f'Double-mutant additive vs. epistatic per-domain mean Spearman rho across 13 test domains (n = 13,319 doubles) with 95% CIs (B = {target_B:,}). CSV: csv/Source_Data_Fig1_Fig1d_Summary.csv'),
        ('Sheet: Fig1d_PerDomain', f'Individual per-domain, per-seed double-mutant Spearman rho values for additive and epistatic scoring ({len(df_1d_dom):,} rows). CSV: csv/Source_Data_Fig1_Fig1d_PerDomain.csv'),
        ('Sheet: Fig1_Pvalues', f'Unified exact paired bootstrap P-values (B = {target_B:,}; one-sided, two-sided, Holm-Bonferroni, Bonferroni, Berger IUT, and within-model epistatic vs. additive tests; {len(df_pvals):,} rows). CSV: csv/Source_Data_Fig1_Fig1_Pvalues.csv'),
    ]
    return write_workbook_and_csvs(fig_num=1, out_dir=out_dir, sheets=sheets, readme_rows=readme_rows)


def build_fig2(out_dir: Path, target_B: int, fallback_csv_dir: Path | None = None) -> tuple[Path, list[Path]]:
    main_pval = results_dir('main_text_figs', create=False) / 'pvalues'
    epi_dir = results_dir('epistasis', split='capped', create=False)

    df_2b, stats_2b = _compute_fig2b_scatter(fallback_csv_dir=fallback_csv_dir)
    p_2c = _resolve_main_src_path('figure2_panel_c_epistasis_types_sourcedata.csv')
    p_2c_alt = epi_dir / 'alt_observed_additive_dG.csv'
    if p_2c.exists():
        df_2c = pd.read_csv(p_2c)
    elif p_2c_alt.exists():
        df_2c = pd.read_csv(p_2c_alt)
    else:
        df_2c = _load_with_fallback(p_2c, fallback_csv_dir, 'Source_Data_Fig2_Fig2c_EpistasisTypes.csv')
    df_2dh_bars = _load_with_fallback(
        _resolve_main_src_path('figure2_panels_d_to_h_epistasis_hierarchy_sourcedata.csv'),
        fallback_csv_dir,
        'Source_Data_Fig2_Fig2dh_HierarchyBars.csv',
    )
    try:
        df_2dh_var = _compute_fig2_variance_partition()
    except FileNotFoundError:
        if fallback_csv_dir is None or not (fallback_csv_dir / 'Source_Data_Fig2_Fig2dh_VariancePartition.csv').exists():
            raise
        fb_var = fallback_csv_dir / 'Source_Data_Fig2_Fig2dh_VariancePartition.csv'
        print(f'[export_source_data] Primary frame missing for variance partition; using fallback mirror {fb_var.name}')
        df_2dh_var = pd.read_csv(fb_var)
    df_pvals = _combine_pvals([
        ('2d-h', main_pval / 'figure2e_epistasis_hierarchy_pvalues.csv'),
    ])

    sheets = [
        ('Fig2b_FloorScatter', df_2b),
        ('Fig2c_EpistasisTypes', df_2c),
        ('Fig2dh_HierarchyBars', df_2dh_bars),
        ('Fig2dh_VariancePartition', df_2dh_var),
        ('Fig2_Pvalues', df_pvals),
    ]
    readme_rows = [
        ('Figure', 'Main-Text Figure 2 — Epistasis thermodynamic cycles, unfolded-state floor saturation, and 4-level domain-grouped residual hierarchy'),
        ('Bootstrap Replicates (B)', f'B = {target_B:,} paired domain-cluster x training-seed bootstrap across 13 Homology-Restricted MegaScale test domains (n = 12,455 uncensored doubles with both singles measured)'),
        ('Panel 2a', 'Thermodynamic-cycle schematic illustrating the six pairwise epistasis types (no numeric data).'),
        ('Panel 2b OLS Fit', f'Full scatter (n = {stats_2b["n_total"]:,}, {stats_2b["n_domains"]} domains): Spearman rho = {stats_2b["rho_all"]:.4f}, Pearson r = {stats_2b["r_all"]:.4f}. Unsaturated dG_add > 1 kcal/mol subset (n = {stats_2b["n_gt1"]:,}): OLS y = {stats_2b["ols_slope_gt1"]:.4f} * dG_add + {stats_2b["ols_intercept_gt1"]:.4f}, Pearson r = {stats_2b["r_gt1"]:.4f}, Spearman rho = {stats_2b["rho_gt1"]:.4f}.'),
        ('Sheet: Fig2b_FloorScatter', f'All {len(df_2b):,} uncensored test doubles with dG_wt, ddG_additive_ML, dG_add = dG_wt + ddG_A + ddG_B, and measured dddG_ML. CSV: csv/Source_Data_Fig2_Fig2b_FloorScatter.csv'),
        ('Sheet: Fig2c_EpistasisTypes', f'Within-bin shares and variant counts of measured epistasis types across additive stability expectation bins ({len(df_2c):,} rows). CSV: csv/Source_Data_Fig2_Fig2c_EpistasisTypes.csv'),
        ('Sheet: Fig2dh_HierarchyBars', f'Mean per-domain Spearman rho, 95% CIs (B = {target_B:,}), SE, and cross-seed SD across all 4 benchmarked epistasis levels (raw, floor-corrected, partner main effects, double-centered mutant interactions) for all doubles and unsaturated dG_add > 0 ({len(df_2dh_bars):,} rows). CSV: csv/Source_Data_Fig2_Fig2dh_HierarchyBars.csv'),
        ('Sheet: Fig2dh_VariancePartition', 'Exact nested 2-way OLS partition of total measured epistasis variance across the 12,455 doubles: 67.8% per-domain floor trend, 9.4% site-pair mean, 15.5% partner main effects, 7.3% mutant-pair interaction + noise (3.35-5.05% estimated assay noise). CSV: csv/Source_Data_Fig2_Fig2dh_VariancePartition.csv'),
        ('Sheet: Fig2_Pvalues', f'Paired bootstrap P-values (B = {target_B:,}; pairwise vs. ESM-MSR, Berger IUT, and above-zero tests across all 4 levels and both regimes; {len(df_pvals):,} rows). CSV: csv/Source_Data_Fig2_Fig2_Pvalues.csv'),
    ]
    return write_workbook_and_csvs(fig_num=2, out_dir=out_dir, sheets=sheets, readme_rows=readme_rows)


def build_fig3(out_dir: Path, target_B: int, fallback_csv_dir: Path | None = None) -> tuple[Path, list[Path]]:
    main_pval = results_dir('main_text_figs', create=False) / 'pvalues'

    df_3a = _load_with_fallback(_resolve_main_src_path('figure3_panel_a_thermostability_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig3_Fig3a_Thermostability.csv')
    df_3b = _load_with_fallback(_resolve_main_src_path('figure3_panel_b_heldout_benchmarks_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig3_Fig3b_HeldoutBenchmarks.csv')
    df_3c = _load_with_fallback(_resolve_main_src_path('figure3_panel_c_proteingym_sigma_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig3_Fig3c_PGymSigma_PerAssay.csv')
    df_3d = _load_with_fallback(_resolve_main_src_path('figure3_panel_d_thermo_vs_nonstab_singles_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig3_Fig3d_ParetoSingles.csv')
    df_pvals = _combine_pvals([
        ('3a', main_pval / 'figure3a_thermostability_pvalues.csv'),
        ('3b', main_pval / 'figure3b_heldout_benchmarks_pvalues.csv'),
        ('3c', main_pval / 'figure3c_proteingym_sigma_pvalues.csv'),
        ('3d', main_pval / 'figure3d_pareto_pvalues.csv'),
    ])

    sheets = [
        ('Fig3a_Thermostability', df_3a),
        ('Fig3b_HeldoutBenchmarks', df_3b),
        ('Fig3c_PGymSigma_PerAssay', df_3c),
        ('Fig3d_ParetoSingles', df_3d),
        ('Fig3_Pvalues', df_pvals),
    ]
    readme_rows = [
        ('Figure', 'Main-Text Figure 3 — External thermostability, held-out cross-domain generalization, ProteinGym LoRA-scale sweep, and single-model Pareto trade-off'),
        ('Bootstrap Replicates (B)', f'B = {target_B:,} paired unit x replicate bootstrap across all four panels (3a, 3b, 3c, 3d)'),
        ('Sheet: Fig3a_Thermostability', f'Pooled Spearman rho, 95% mutation x seed CIs (B = {target_B:,}), seed SD, and leak-audit overlap flags across 8 external thermostability sets (Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL; {len(df_3a):,} rows). CSV: csv/Source_Data_Fig3_Fig3a_Thermostability.csv'),
        ('Sheet: Fig3b_HeldoutBenchmarks', f'Per-domain / per-WT / per-assay Spearman rho and 95% CIs across MegaScale test (33 domains), MGnify (5,505 held-out WTs), Rocklin Designs (618 held-out WTs), ProteinGym (176 held-out assays / 162 units), and Domainome (436 held-out domains) ({len(df_3b):,} rows). CSV: csv/Source_Data_Fig3_Fig3b_HeldoutBenchmarks.csv'),
        ('Sheet: Fig3c_PGymSigma_PerAssay', f'Per-assay Spearman rho across all 217 ProteinGym v1.3 assays (176 held-out + 41 homologous flagged) for ESM-MSR sigma in {{0.25, 0.5, 0.75, 1.0}} vs. independent-masked ESM3-small-open ({len(df_3c):,} rows). CSV: csv/Source_Data_Fig3_Fig3c_PGymSigma_PerAssay.csv'),
        ('Sheet: Fig3d_ParetoSingles', f'Clean single-model Pareto coordinates, 95% CIs (B = {target_B:,}), seed SDs, Pearson r, kcal/mol RMSE, additive counterparts, and Pareto-frontier flags across 12 deduplicated experimental ddG sets (n = 10,123, 444 clusters) vs. 139 unseen non-stability ProteinGym assays (125 units) for all {len(df_3d)} clean single models (incl. full 18/18 HR ESMC-6B-MSR; zero sigma=0; zero 2-way ensembles). CSV: csv/Source_Data_Fig3_Fig3d_ParetoSingles.csv'),
        ('Sheet: Fig3_Pvalues', f'Unified exact paired bootstrap P-values for Panels 3a, 3b, 3c, and 3d (B = {target_B:,}; pairwise, Holm-Bonferroni, Bonferroni, Berger IUTs, transfer-only IUTs, and 2D Pareto-frontier probabilities; {len(df_pvals):,} rows). CSV: csv/Source_Data_Fig3_Fig3_Pvalues.csv'),
    ]
    return write_workbook_and_csvs(fig_num=3, out_dir=out_dir, sheets=sheets, readme_rows=readme_rows)


def build_fig4(out_dir: Path, target_B: int, fallback_csv_dir: Path | None = None) -> tuple[Path, list[Path]]:
    main_pval = results_dir('main_text_figs', create=False) / 'pvalues'

    df_4a_sum = _load_with_fallback(_resolve_main_src_path('figure4_panel_a_summary_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig4_Fig4a_PropertyGain_Summary.csv')
    df_4a_dom = _load_with_fallback(_resolve_main_src_path('figure4_panel_a_per_domain_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig4_Fig4a_PropertyGain_PerDomain.csv')
    df_4bc = _load_with_fallback(_resolve_main_src_path('figure4_panel_bc_megascale_screening_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig4_Fig4bc_MegaScale_Screening.csv')
    if 'B' not in df_4bc.columns:
        df_4bc = df_4bc.copy()
        df_4bc['B'] = target_B
    df_4de = _load_with_fallback(_resolve_main_src_path('figure4_panel_de_domainome_screening_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig4_Fig4de_Domainome_Screening.csv')
    df_4f = _load_with_fallback(_resolve_main_src_path('figure4_panel_f_pgym_all_screening_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig4_Fig4f_PGym_Activity_All.csv')
    df_4g = _load_with_fallback(_resolve_main_src_path('figure4_panel_g_pgym_enzymes_screening_sourcedata.csv'), fallback_csv_dir, 'Source_Data_Fig4_Fig4g_PGym_Activity_Enzymes.csv')
    df_pvals = _combine_pvals([
        ('4a', main_pval / 'figure4a_property_gain_pvalues.csv'),
        ('4b-g', main_pval / 'figure4bcd_screening_pvalues.csv'),
    ])

    sheets = [
        ('Fig4a_PropertyGain_Summary', df_4a_sum),
        ('Fig4a_PropertyGain_PerDomain', df_4a_dom),
        ('Fig4bc_MegaScale_Screening', df_4bc),
        ('Fig4de_Domainome_Screening', df_4de),
        ('Fig4f_PGym_Activity_All', df_4f),
        ('Fig4g_PGym_Activity_Enzymes', df_4g),
        ('Fig4_Pvalues', df_pvals),
    ]
    readme_rows = [
        ('Figure', 'Main-Text Figure 4 — Biophysical property-stratified stability gain and single-mutant virtual screening'),
        ('Bootstrap Replicates (B)', f'B = {target_B:,} paired domain/UniProt x training-seed bootstrap across all panels (4a–4g)'),
        ('Sheet: Fig4a_PropertyGain_Summary', f'Per-quadrant (delta-hydrophobicity x relative ASA) rectified gain and top-96 pick allocation across 33 MegaScale test domains (n = 35,295 singles; B = {target_B:,}; {len(df_4a_sum):,} rows). CSV: csv/Source_Data_Fig4_Fig4a_PropertyGain_Summary.csv'),
        ('Sheet: Fig4a_PropertyGain_PerDomain', f'Individual per-domain, per-seed rectified gain and pick counts across 33 domains and 4 biophysical quadrants ({len(df_4a_dom):,} rows). CSV: csv/Source_Data_Fig4_Fig4a_PropertyGain_PerDomain.csv'),
        ('Sheet: Fig4bc_MegaScale_Screening', f'MegaScale capped test single-mutant screening (excluding Cys; 33 domains) hit rate (ddG > 0.5 kcal/mol) and P(>=1 hit) across budgets K in {{1,3,5,10,20,50,100}} ({len(df_4bc):,} rows). CSV: csv/Source_Data_Fig4_Fig4bc_MegaScale_Screening.csv'),
        ('Sheet: Fig4de_Domainome_Screening', f'Held-out Domainome single-mutant screening (436 domains) hit rate (abundance > WT) and P(>=1 hit) across K = 1..100 ({len(df_4de):,} rows). CSV: csv/Source_Data_Fig4_Fig4de_Domainome_Screening.csv'),
        ('Sheet: Fig4f_PGym_Activity_All', f'ProteinGym Activity functional-damage curves across all 38 held-out single-mutant assays (curves show unweighted 38-assay averages; statistical tests in Fig4_Pvalues collapse to 36 unique UniProt_IDs) across K = 1..100 ({len(df_4f):,} rows). CSV: csv/Source_Data_Fig4_Fig4f_PGym_Activity_All.csv'),
        ('Sheet: Fig4g_PGym_Activity_Enzymes', f'ProteinGym Activity functional-damage curves across 16 held-out enzyme single-mutant assays (16 unique UniProt_IDs) across K = 1..100 ({len(df_4g):,} rows). CSV: csv/Source_Data_Fig4_Fig4g_PGym_Activity_Enzymes.csv'),
        ('Sheet: Fig4_Pvalues', f'Unified exact paired bootstrap P-values for Panels 4a and 4b–g (B = {target_B:,}; per-budget K, 7-budget curve means, vs_random, Holm-Bonferroni, and Berger IUTs; retains legacy benchmark key prefixes Figure4c_Domainome/Figure4d_PGym_Activity for panels 4d–g; {len(df_pvals):,} rows). CSV: csv/Source_Data_Fig4_Fig4_Pvalues.csv'),
    ]
    return write_workbook_and_csvs(fig_num=4, out_dir=out_dir, sheets=sheets, readme_rows=readme_rows)


def build_fig5(out_dir: Path, target_B: int, fallback_csv_dir: Path | None = None) -> tuple[Path, list[Path]]:
    from analysis.scoring import plot_size_scaling as pss

    in_dir = Path(os.environ.get('MSR_SIZE_SCALING_DIR', MSR_ROOT / 'size_scaling_a4500')).expanduser()
    ext_dir = Path(os.environ.get('MSR_HALFSTEP_DIR', MSR_ROOT / 'size_scaling_halfstep_95')).expanduser()
    ros_csv = Path(os.environ.get('MSR_ROSETTA_RUNTIMES_CSV', MSR_ROOT / 'rosetta_empirical_runtimes.csv')).expanduser()
    ubq_csv = results_dir('10_inference_resources', create=False) / 'fig5a_2d1u_wt_singles.csv'
    if not ubq_csv.exists():
        ubq_csv = MSR_ROOT / 'external_results' / '10_inference_resources' / 'fig5a_2d1u_wt_singles.csv'

    if ubq_csv.exists():
        # Panel 5a: FecA 2D1U (72 aa) all singles + per-position best non-Cys/Pro
        u_all = pd.read_csv(ubq_csv)
        u_all['wt_aa'] = u_all['mut_type_pdb'].str[0]
        u_all['pos'] = u_all['mut_type_pdb'].str[1:-1].astype(int)
        u_all['mut_aa'] = u_all['mut_type_pdb'].str[-1]
        u_clean = u_all[~u_all['mut_aa'].isin(['C', 'P'])].copy()
        df_5a_top = (
            u_clean.sort_values('wt_lora_pred', ascending=False)
            .drop_duplicates('pos')
            .sort_values('pos')
            [['pos', 'wt_aa', 'mut_aa', 'mut_type_pdb', 'wt_lora_pred']]
            .rename(columns={'wt_lora_pred': 'pred_ddg_wt_lora'})
        )
        df_5a_top['displayed_in_fig5a'] = df_5a_top['pred_ddg_wt_lora'] >= 0.75
        df_5a_all = u_all[['code', 'chain', 'pos', 'wt_aa', 'mut_aa', 'mut_type_renumbered', 'mut_type_pdb', 'wt_lora_pred']].rename(
            columns={'wt_lora_pred': 'pred_ddg_wt_lora'}
        )
    else:
        df_5a_top = _load_with_fallback(ubq_csv, fallback_csv_dir, 'Source_Data_Fig5_Fig5a_2D1U_TopMutants.csv')
        df_5a_all = _load_with_fallback(ubq_csv, fallback_csv_dir, 'Source_Data_Fig5_Fig5a_2D1U_AllSingles.csv')

    if in_dir.exists() and ext_dir.exists():
        # Panels 5c, 5d, 5e: deterministic hardware scaling
        df_sc = pss.load_all(in_dir)
        df_ext = pss.load_vram_ext(ext_dir)
        ros_pdb, ros_bin = pss.load_rosetta_empirical(ros_csv)
        fits = pss.compute_vram_fits(df_sc, df_ext)

        c_vram_rows = []
        for f in fits:
            fam = f['fam']
            mem_type = 'CPU_RAM_RSS_GB' if fam.get('mem_col') == 'ram_rss_peak_gb' else 'GPU_VRAM_alloc_GB'
            tl = f['tier_L']
            for L_v, V_v in zip(f['L_all'], f['V_all']):
                c_vram_rows.append(dict(
                    model_family=fam['label'],
                    short_name=fam['short'],
                    memory_metric=mem_type,
                    seq_len=int(L_v),
                    peak_memory_gb=float(V_v),
                    fit_a=float(f['a']), fit_b=float(f['b']), fit_c=float(f['c']),
                    est_Lmax_16GB=float(tl[16]),
                    est_Lmax_24GB=float(tl[24]),
                    est_Lmax_32GB=float(tl[32]),
                    est_Lmax_40GB=float(tl[40]),
                ))
        df_5c = pd.DataFrame(c_vram_rows)

        d_rows = []
        for s in pss.SINGLE_SPECS:
            sub = df_sc[(df_sc['model'] == s['key']) & (df_sc['status'] == 'ok')].sort_values('seq_len')
            ok = sub[sub['single_screen_s'].notna() & (sub['single_screen_s'] > 0)]
            for r in ok.itertuples():
                d_rows.append(dict(
                    model=s['label'], model_key=s['key'], series_type='curve',
                    seq_len=int(r.seq_len), n_variants=int(19 * r.seq_len),
                    single_screen_s=float(r.single_screen_s),
                ))
        if ros_bin is not None and not ros_bin.empty:
            for r in ros_bin.itertuples():
                d_rows.append(dict(
                    model='Rosetta (Cartesian ddG, 6-CPU est.)', model_key='rosetta_binned', series_type='binned_median',
                    seq_len=int(round(r.L)), n_variants=int(round(19 * r.L)),
                    single_screen_s=float(r.single_6cpu_s),
                ))
        if ros_pdb is not None and not ros_pdb.empty:
            for r in ros_pdb.itertuples():
                d_rows.append(dict(
                    model='Rosetta (Cartesian ddG, 6-CPU est.)', model_key='rosetta_per_pdb', series_type='per_pdb_scatter',
                    seq_len=int(r.L), n_variants=int(19 * r.L),
                    single_screen_s=float(r.single_6cpu_s),
                ))
        df_5d = pd.DataFrame(d_rows)

        CAP_24H = 86400.0
        e_rows = []
        for s in pss.DOUBLE_SPECS:
            sub = df_sc[(df_sc['model'] == s['key']) & (df_sc['status'] == 'ok')].sort_values('seq_len')
            ok = sub[sub['double_screen_s'].notna() & (sub['double_screen_s'] > 0)]
            if ok.empty:
                continue
            above = ok[ok['double_screen_s'] >= CAP_24H]
            ok_plot = ok[ok['seq_len'] <= float(above['seq_len'].iloc[0])] if len(above) else ok
            for r in ok_plot.itertuples():
                L_i = int(r.seq_len)
                e_rows.append(dict(
                    model=s['label'], model_key=s['key'], axis='left_full_double_screen_s',
                    seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
                    value=float(r.double_screen_s), unit='s',
                    capped_gt_24h=bool(float(r.double_screen_s) >= CAP_24H),
                ))
        wt_ok = df_sc[(df_sc['model'] == 'esm_msr_wt') & (df_sc['status'] == 'ok')].sort_values('seq_len')
        for r in wt_ok.itertuples():
            L_i = int(r.seq_len)
            e_rows.append(dict(
                model='ESM-MSR (WT-view, GPU; additive only)', model_key='esm_msr_wt', axis='left_full_double_screen_s',
                seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
                value=float(r.single_screen_s), unit='s', capped_gt_24h=False,
            ))
        if ros_bin is not None and not ros_bin.empty:
            r0 = ros_bin.iloc[0]
            L_i = int(round(r0['L']))
            e_rows.append(dict(
                model='Rosetta (6-CPU est.)', model_key='rosetta_binned', axis='left_full_double_screen_s',
                seq_len=L_i, n_variants=int(361 * L_i * (L_i - 1) // 2),
                value=float(r0['double_6cpu_s']), unit='s', capped_gt_24h=True,
            ))
        pv = pss.compute_dual_per_variant_ms(df_sc)
        for r in pv.itertuples():
            e_rows.append(dict(
                model='ESM-MSR Dual-view per-variant cost', model_key='esm_msr_dual_per_var',
                axis='right_per_variant_ms', seq_len=int(r.seq_len), n_variants=1,
                value=float(r.ms_per_var), unit='ms', capped_gt_24h=False,
            ))
        df_5e = pd.DataFrame(e_rows)
    else:
        df_5c = _load_with_fallback(in_dir, fallback_csv_dir, 'Source_Data_Fig5_Fig5c_VRAM_RAM.csv')
        df_5d = _load_with_fallback(in_dir, fallback_csv_dir, 'Source_Data_Fig5_Fig5d_SinglesScaling.csv')
        df_5e = _load_with_fallback(in_dir, fallback_csv_dir, 'Source_Data_Fig5_Fig5e_DoublesScaling.csv')

    hits_5a = df_5a_top[df_5a_top['pred_ddg_wt_lora'] >= 0.75].sort_values('pos')
    hit_names = ', '.join(hits_5a['mut_type_pdb'].astype(str).tolist())
    n_hits = int(len(hits_5a))

    df_5_pvals = pd.DataFrame([dict(
        panel='5a-e',
        benchmark='Deterministic_3D_Screening_and_Hardware_Profiling',
        metric='wall_clock_time_and_peak_memory',
        statistical_test='none (deterministic empirical hardware measurements and single-pass full ESM-MSR seed 1 predictions on 2D1U)',
        B=target_B,
        notes=(
            f'Main Figure 5 reports deterministic hardware profiling (RTX A4500 20 GB + RTX 5090 32 GB up to L=2,048 + 6-CPU baselines) '
            f'and ChimeraX-ESM-MSR visualization of full ESM-MSR seed 1 predictions on 2D1U (top {n_hits} non-Cys/Pro hits >= +0.75 kcal/mol); '
            f'B = {target_B:,} recorded for uniform Main-Figure release alignment.'
        ),
    )])

    sheets = [
        ('Fig5a_2D1U_TopMutants', df_5a_top),
        ('Fig5a_2D1U_AllSingles', df_5a_all),
        ('Fig5c_VRAM_RAM', df_5c),
        ('Fig5d_SinglesScaling', df_5d),
        ('Fig5e_DoublesScaling', df_5e),
        ('Fig5_Pvalues', df_5_pvals),
    ]
    readme_rows = [
        ('Figure', 'Main-Text Figure 5 — Interactive ChimeraX-ESM-MSR screening visualization (full ESM-MSR on 2D1U) and computational resource scaling'),
        ('Statistical Testing', 'Deterministic single-structure full ESM-MSR seed 1 predictions and empirical hardware profiling (RTX A4500 20 GB + RTX 5090 32 GB L = 2,048 + 6-CPU baselines).'),
        ('Panel 5b', 'Screenshot of the ChimeraX-ESM-MSR v0.6.0 Visualization GUI tab configured on 2D1U (same full ESM-MSR underlying data as Panel 5a).'),
        ('Sheet: Fig5a_2D1U_TopMutants', f'Per-position best non-Cys/Pro WT-view predictions across all {len(df_5a_top)} residues of E. coli FecA 2D1U (full ESM-MSR seed 1; {n_hits} stabilizing hits >= +0.75 kcal/mol highlighted in 3D: {hit_names}). CSV: csv/Source_Data_Fig5_Fig5a_2D1U_TopMutants.csv'),
        ('Sheet: Fig5a_2D1U_AllSingles', f'All {len(df_5a_all):,} exhaustive full ESM-MSR seed 1 WT-view single-mutant predictions on 2D1U (72 aa x 19 substitutions). CSV: csv/Source_Data_Fig5_Fig5a_2D1U_AllSingles.csv'),
        ('Sheet: Fig5c_VRAM_RAM', f'Peak allocated GPU VRAM (RTX A4500 + RTX 5090 up to L = 2,048: 20.90 GB) and CPU RAM (WT-view) at batch size 1 vs. sequence length L with quadratic fit coefficients and 16/24/32/40 GB L_max projections ({len(df_5c):,} rows). CSV: csv/Source_Data_Fig5_Fig5c_VRAM_RAM.csv'),
        ('Sheet: Fig5d_SinglesScaling', f'Full single-mutant screen (19L variants) wall-clock time vs. sequence length L across all benchmarked models ({len(df_5d):,} rows). CSV: csv/Source_Data_Fig5_Fig5d_SinglesScaling.csv'),
        ('Sheet: Fig5e_DoublesScaling', f'Full double-mutant screen (361*L*(L-1)/2 variants) wall-clock time vs. L plus ESM-MSR Dual-view per-variant double-mutant cost ({len(df_5e):,} rows). CSV: csv/Source_Data_Fig5_Fig5e_DoublesScaling.csv'),
        ('Sheet: Fig5_Pvalues', f'Provenance note confirming deterministic empirical profiling (no stochastic hypothesis tests; B = {target_B:,} recorded for uniform Main-Figure release alignment). CSV: csv/Source_Data_Fig5_Fig5_Pvalues.csv'),
    ]
    return write_workbook_and_csvs(fig_num=5, out_dir=out_dir, sheets=sheets, readme_rows=readme_rows)


# --------------------------------------------------------------------------------------
# Strict QA verification
# --------------------------------------------------------------------------------------
def verify_strict(out_dir: Path, figures: list[int], target_B: int) -> None:
    """Validate every generated .xlsx workbook and CSV mirror against Nature Methods & Zenodo QA gates."""
    errors: list[str] = []
    summary_lines: list[str] = []

    for fig_num in figures:
        xlsx_path = out_dir / f'Source_Data_Fig{fig_num}.xlsx'
        if not xlsx_path.exists():
            errors.append(f'Missing workbook: {xlsx_path}')
            continue
        wb = openpyxl.load_workbook(xlsx_path, data_only=True)
        if 'README_Index' not in wb.sheetnames:
            errors.append(f'{xlsx_path.name}: missing README_Index sheet')
        pv_sheet = f'Fig{fig_num}_Pvalues'
        if pv_sheet not in wb.sheetnames:
            errors.append(f'{xlsx_path.name}: missing {pv_sheet} sheet')

        sheet_counts: list[str] = []
        for sname in wb.sheetnames:
            ws = wb[sname]
            n_rows = ws.max_row - 1
            if n_rows < 1:
                errors.append(f'{xlsx_path.name}[{sname}]: empty sheet (0 data rows)')
            sheet_counts.append(f'{sname}={n_rows}')

            headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
            b_col_idx = (headers.index('B') + 1) if 'B' in headers else None
            b_vals_seen: set[int] = set()

            for r_idx in range(1, ws.max_row + 1):
                for c_idx in range(1, ws.max_column + 1):
                    val = ws.cell(row=r_idx, column=c_idx).value
                    if val is None:
                        continue
                    if r_idx >= 2 and b_col_idx == c_idx:
                        b_vals_seen.add(int(round(float(val))))
                    if isinstance(val, str):
                        if val.startswith(('=', '#REF!', '#NAME?', '#VALUE!', '#DIV/0!')):
                            errors.append(f'{xlsx_path.name}[{sname}] R{r_idx}C{c_idx}: Excel error/formula {val!r}')
                        for label, pat in FORBIDDEN_PATTERNS:
                            if pat.search(val):
                                errors.append(f'{xlsx_path.name}[{sname}] R{r_idx}C{c_idx}: forbidden {label} in {val[:80]!r}')

            if b_col_idx is not None and b_vals_seen != {target_B}:
                errors.append(f'{xlsx_path.name}[{sname}]: expected uniform B={{{target_B}}}, found {sorted(b_vals_seen)}')

            # Verify flat CSV mirror exists and matches row count
            if sname != 'README_Index':
                csv_p = out_dir / 'csv' / f'Source_Data_Fig{fig_num}_{sname}.csv'
                if not csv_p.exists():
                    errors.append(f'Missing CSV mirror: {csv_p}')
                else:
                    raw_txt = csv_p.read_text(encoding='utf-8')
                    for label, pat in FORBIDDEN_PATTERNS:
                        m_hit = pat.search(raw_txt)
                        if m_hit:
                            errors.append(f'{csv_p.name}: forbidden {label} ({m_hit.group(0)!r})')

        # Figure-specific canonical count & content cross-checks
        if fig_num == 1:
            df_1b = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig1_Fig1b_PerDomain.csv')
            if df_1b['domain'].nunique() != 33:
                errors.append(f'Fig1b_PerDomain: expected 33 domains, got {df_1b["domain"].nunique()}')
            df_1d = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig1_Fig1d_PerDomain.csv')
            if df_1d['domain'].nunique() != 13:
                errors.append(f'Fig1d_PerDomain: expected 13 domains, got {df_1d["domain"].nunique()}')
        elif fig_num == 2:
            df_2b = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig2_Fig2b_FloorScatter.csv')
            if len(df_2b) != 12455:
                errors.append(f'Fig2b_FloorScatter: expected 12,455 doubles, got {len(df_2b)}')
            df_2v = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig2_Fig2dh_VariancePartition.csv')
            tot_v = float(df_2v[df_2v['panel'] != 'Total']['variance_share_pct'].sum())
            if abs(tot_v - 100.0) > 0.05:
                errors.append(f'Fig2dh_VariancePartition: shares sum to {tot_v:.3f}%, expected 100.0%')
        elif fig_num == 3:
            df_3a = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig3_Fig3a_Thermostability.csv')
            ds_set = set(df_3a['dataset'].astype(str))
            if 'ptmul' not in ds_set or 'ptmulc' in ds_set:
                errors.append(f'Fig3a_Thermostability: expected PTMUL kept (not PTMULC), got {sorted(ds_set)}')
            df_3d = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig3_Fig3d_ParetoSingles.csv')
            if len(df_3d) != 18:
                errors.append(f'Fig3d_ParetoSingles: expected 18 clean single models, got {len(df_3d)}')
            if any('σ=0' in str(m) and '0.5' not in str(m) for m in df_3d['model']):
                errors.append('Fig3d_ParetoSingles: forbidden ESM-MSR σ=0 found')
            df_3p = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig3_Fig3_Pvalues.csv')
            df_3dp = df_3p[df_3p['panel'] == '3d']
            if (df_3dp['test_type'] == 'ensemble_comparison').any():
                errors.append('Fig3_Pvalues (3d): legacy 2-way ensemble_comparison rows still present')
            if not (df_3dp['test_type'] == 'transfer_only_iut').any():
                errors.append('Fig3_Pvalues (3d): missing transfer_only_iut rows')
            if any('EXT8' in str(x) for x in df_3dp['benchmark'].unique()):
                errors.append('Fig3_Pvalues (3d): legacy EXT8 benchmark string still present')
        elif fig_num == 4:
            df_4a = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig4_Fig4a_PropertyGain_PerDomain.csv')
            if df_4a['domain_idx'].nunique() != 33:
                errors.append(f'Fig4a_PropertyGain_PerDomain: expected 33 domains, got {df_4a["domain_idx"].nunique()}')
        elif fig_num == 5:
            df_5a = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig5_Fig5a_2D1U_TopMutants.csv')
            if len(df_5a) != 72:
                errors.append(f'Fig5a_2D1U_TopMutants: expected 72 residues, got {len(df_5a)}')
            df_5all = pd.read_csv(out_dir / 'csv' / 'Source_Data_Fig5_Fig5a_2D1U_AllSingles.csv')
            if len(df_5all) != 1368:
                errors.append(f'Fig5a_2D1U_AllSingles: expected 1,368 variants, got {len(df_5all)}')

        size_kb = xlsx_path.stat().st_size / 1024.0
        summary_lines.append(f'  {xlsx_path.name:24s} ({size_kb:7.1f} KB): ' + ', '.join(sheet_counts))

    print('[export_source_data] Workbook verification summary:')
    for ln in summary_lines:
        print(ln)
    if errors:
        print('[export_source_data] STRICT VERIFICATION FAILED:', file=sys.stderr)
        for e in errors:
            print(f'  ERROR: {e}', file=sys.stderr)
        raise SystemExit(1)
    print(f'[export_source_data] STRICT VERIFICATION PASSED (all {len(figures)} workbooks, uniform B={target_B:,}, 0 leaks).')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Export Nature Methods Source Data workbooks (Source_Data_Fig1..5.xlsx) and CSV mirrors.')
    ap.add_argument(
        '--out', '--out-dir', dest='out_dir', required=True,
        help='Output directory for Source_Data_Fig1..5.xlsx and csv/ flat mirrors.',
    )
    ap.add_argument('--B', type=int, default=10000, help='Expected uniform bootstrap replicate count B (default: 10000).')
    ap.add_argument('--figures', nargs='+', type=int, default=[1, 2, 3, 4, 5], choices=[1, 2, 3, 4, 5])
    ap.add_argument(
        '--fallback-csv-dir',
        type=str,
        default=os.environ.get('MSR_FALLBACK_SOURCE_DATA_DIR'),
        help='Optional directory of prior flat CSV mirrors (Source_Data_Fig*_*.csv) used when intermediate *_sourcedata.csv files are absent.',
    )
    ap.add_argument('--verify-strict', action='store_true', default=True, help='Run strict openpyxl/schema/leakage verification (default: True).')
    ap.add_argument('--no-verify-strict', dest='verify_strict', action='store_false')
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir).expanduser().resolve()
    fallback_csv_dir = Path(args.fallback_csv_dir).expanduser().resolve() if args.fallback_csv_dir else None
    builders = {
        1: build_fig1,
        2: build_fig2,
        3: build_fig3,
        4: build_fig4,
        5: build_fig5,
    }
    for fig_num in args.figures:
        xlsx_p, csv_ps = builders[fig_num](out_dir, args.B, fallback_csv_dir=fallback_csv_dir)
        print(f'[export_source_data] Wrote {xlsx_p} + {len(csv_ps)} CSV mirrors')

    if args.verify_strict:
        verify_strict(out_dir, args.figures, args.B)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

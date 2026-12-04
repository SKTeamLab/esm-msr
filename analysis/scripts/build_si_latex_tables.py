#!/usr/bin/env python3
"""Generate copy-pastable LaTeX SI tables matching the manuscript format:
  - Tables S1a–S1b: Concise summary of ALL ESM-MSR ablations split into In-Distribution
                    (MegaScale test + held-out MGnify & Rocklin) and OOD (7+1 Thermostability,
                    held-out Domainome, held-out ProteinGym).
  - Tables S2–S6: Comprehensive main-model comparison tables including ALL models with
                  predictions, Spearman rho, Pearson r, raw RMSE, one-sided paired bootstrap
                  p-values comparing ESM-MSR, and per-model/per-dataset homology overlap notes
                  grounded in leak_audit_matrix.csv.
  - Table S4: Single vertical multi-page longtable stacking all 12 external thermostability
              datasets one on top of the other with all 19 models and per-(dataset, model)
              homology notes.

Usage:
    /home/sareeves/miniconda3/envs/msr_venv/bin/python analysis/scripts/build_si_latex_tables.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path('/home/sareeves/playground/esm-msr-devel')
WT_SI = Path(__file__).resolve().parents[2]

MAIN_PVAL = WT_SI / 'analysis/results/00_main_text_figs/pvalues'
MAIN_SRC = WT_SI / 'analysis/results/00_main_text_figs/source_data'
if not MAIN_SRC.is_dir():
    _fallback_src = ROOT / 'repo/analysis/results/00_main_text_figs/source_data'
    if _fallback_src.is_dir():
        MAIN_SRC = _fallback_src
SUPP_PVAL = WT_SI / 'analysis/results/00_supplementary_figs/pvalues'
REF_DIR = WT_SI / 'analysis/reference'
ABL_DIR = WT_SI / 'analysis/results/09_ablation'

OUT_DIR = WT_SI / 'analysis/results/00_supplementary_figs/tables'
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXTRA_CSV = OUT_DIR / '_extra_models_pvalues.csv'
TOBIT_CSV = OUT_DIR / '_tobit_linked_si_overrides.csv'

for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E  # noqa: E402
from esm_msr.val_stats import tobit_link  # noqa: E402
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis.data import load_frame  # noqa: E402
from msr_analysis.heldout import excluded as heldout_excluded  # noqa: E402
from msr_analysis.tobit import TOBIT  # noqa: E402
from scripts._si_esm3_loaders import (  # noqa: E402
    ALL_ESM3_SI_MODELS,
    ESM3_L_NAME,
    ESM3_M_NAME,
    ESM3_S_NAME,
    ESM3_SO_NAME,
    MSR_S0_NAME,
    load_mgnify_rocklin_pred,
    load_model_on_frame,
    load_pgym_per_assay,
)


# --------------------------------------------------------------------------------------
# LaTeX formatting utilities
# --------------------------------------------------------------------------------------
def tex_escape(s: str) -> str:
    s = str(s)
    repl = {
        'Δ': r'$\Delta$',
        'σ': r'$\sigma$',
        'ρ': r'$\rho$',
        'δ': r'$\delta$',
        '≤': r'$\le$',
        '≥': r'$\ge$',
        '−': '$-$',
        '–': '--',
        '—': '---',
        '·': r'$\cdot$',
        '×': r'$\times$',
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    parts = s.split('$')
    for i in range(0, len(parts), 2):
        parts[i] = (
            parts[i]
            .replace('_', r'\_')
            .replace('&', r'\&')
            .replace('%', r'\%')
            .replace('#', r'\#')
            .replace('<', r'$<$')
            .replace('>', r'$>$')
        )
    return '$'.join(parts)


def fmt_num(val: float | None, decimals: int = 3, bold: bool = False, suffix: str = '') -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return '---'
    v = float(val)
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    s = f'{v:.{decimals}f}'
    if s.startswith('-'):
        s = '$-$' + s[1:]
    s = f'{s}{suffix}'
    return f'\\textbf{{{s}}}' if bold else s


def fmt_mean_sd(mean: float | None, sd: float | None, decimals: int = 3, bold: bool = False, suffix: str = '') -> str:
    if mean is None or (isinstance(mean, float) and not math.isfinite(mean)):
        return '---'
    mv = float(mean)
    if abs(mv) < 0.5 * (10.0 ** (-decimals)):
        mv = 0.0
    m_s = f'{mv:.{decimals}f}'
    if m_s.startswith('-'):
        m_s = '$-$' + m_s[1:]
    if sd is None or (isinstance(sd, float) and not math.isfinite(sd)):
        s = f'{m_s}{suffix}'
    else:
        s = f'{m_s} $\\pm$ {float(sd):.{decimals}f}{suffix}'
    return f'\\textbf{{{s}}}' if bold else s


def fmt_p(p: float | None, B: int | float | None = None) -> str:
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return '---'
    p = float(p)
    eff_B: float | None = None
    if B is not None and math.isfinite(float(B)):
        eff_B = min(float(B), float(B_REPORTED))
    elif B_REPORTED is not None:
        eff_B = float(B_REPORTED)
    if eff_B is not None and eff_B > 0:
        floor = 1.0 / (eff_B + 1.0)
        if p <= floor * 1.05:
            if eff_B >= 9999:
                return r'$<10^{-4}$'
            if eff_B >= 999:
                return r'$<10^{-3}$'
            if eff_B >= 99:
                return r'$<0.01$'
            return f'$<{floor:.4f}$'
    if p < 1e-4:
        return r'$<10^{-4}$'
    if p < 1e-3:
        return f'{p:.4f}'
    if p >= 0.9995:
        return '1.000'
    return f'{p:.3f}'


def fmt_missing(tag: str = 'pending') -> str:
    """Highlight genuinely missing/pending evaluation data (distinct from N/A '---')."""
    return r'\textcolor{red!70!black}{\textit{[' + tex_escape(tag) + r']}}'


def fmt_partial(text: str, note: str) -> str:
    """Attach a visible orange superscript flag for partial coverage (e.g. '173/176' or '2/3')."""
    return f'{text}\\textsuperscript{{\\textcolor{{orange!80!black}}{{\\textbf{{{tex_escape(note)}}}}}}}'


def render_table(
    *,
    caption_title: str,
    caption_body: str,
    label: str,
    col_spec: str,
    header_lines: list[str],
    body_rows: list[str],
) -> str:
    lines = [
        r'\begin{table}[H]',
        r'\centering',
        f'\\caption{{\\textbf{{{caption_title}}}. {caption_body}}}',
        f'\\label{{{label}}}',
        r'\resizebox{\textwidth}{!}{%',
        f'\\begin{{tabular}}{{{col_spec}}}',
        r'\toprule',
        *header_lines,
        r'\midrule',
        *body_rows,
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\end{table}',
    ]
    return '\n'.join(lines) + '\n'


def render_longtable(
    *,
    caption_title: str,
    caption_body: str,
    label: str,
    col_spec: str,
    header_lines: list[str],
    body_rows: list[str],
    ncols: int,
    fontsize: str = r'\scriptsize',
) -> str:
    """Render a multi-page LaTeX longtable with repeating headers."""
    lines = [
        r'{',
        fontsize,
        r'\setlength{\tabcolsep}{4pt}',
        f'\\begin{{longtable}}{{{col_spec}}}',
        f'\\caption{{\\textbf{{{caption_title}}}. {caption_body}}}\\label{{{label}}} \\\\',
        r'\toprule',
        *header_lines,
        r'\midrule',
        r'\endfirsthead',
        f'\\multicolumn{{{ncols}}}{{l}}{{\\textit{{Continued from previous page}}}} \\\\',
        r'\toprule',
        *header_lines,
        r'\midrule',
        r'\endhead',
        r'\midrule',
        f'\\multicolumn{{{ncols}}}{{r}}{{\\textit{{Continued on next page}}}} \\\\',
        r'\endfoot',
        r'\bottomrule',
        r'\endlastfoot',
        *body_rows,
        r'\end{longtable}',
        r'}',
    ]
    return '\n'.join(lines) + '\n'


def write_tex(filename: str, content: str) -> Path:
    p = OUT_DIR / filename
    p.write_text(content, encoding='utf-8')
    return p


# --------------------------------------------------------------------------------------
# Homology / overlap lookup (from leak_audit_matrix.csv)
# --------------------------------------------------------------------------------------
class HomologyLookup:
    def __init__(self) -> None:
        lam = pd.read_csv(REF_DIR / 'leak_audit_matrix.csv')
        self.inv_map: dict[tuple[str, str], str] = {}
        for _, r in lam.iterrows():
            inv = str(r['inventory'])
            ds = str(r['dataset'])
            code = '' if pd.isna(r['code']) else str(r['code']).strip()
            if code in ('–', '-', 'nan', ''):
                code = ''
            self.inv_map[(inv, ds)] = code

    def inventory_for(self, model: str, multi: bool = False) -> str:
        m = model.strip()
        if m in (
            'ESM-MSR', 'ESM-MSR (Dual-view)', 'ESM-MSR Dual-View (incl. singles)', 'ESM-MSR (WT-view only)',
            'ESM-MSR (σ=1)', 'ESM-MSR WT-view',
            'ESM-MSR (WT-view)', 'ESM-MSR σ=0.5', 'ESM-MSR σ=0', 'ESM-MSR σ=0 WT-view', 'ESM-MSR ctx ctrl',
            'ESM-MSR (unlinked)',
            'SPURS', 'SPURS-multi', 'MutateEverything', 'MutateEverything Stage 2',
            'MutateEverything Stage 1', 'ThermoMPNN', 'ThermoMPNN-D',
        ):
            return 'esm_msr_capped'
        if m == 'GeoDDG-3D':
            return 'geoddg_s8754'
        if m in ('ESM3ΔG', 'ESM3dG'):
            return 'esm3dg_mgnify'
        if m == 'Rosetta':
            return 'rosetta_beta_nov16'
        if m == 'DDGemb':
            return 'ddgemb_s2450'
        if m == 'DDMut':
            return 'ddmut'
        if m == 'ESMtherm':
            return 'esmtherm'
        if m in ('IFUM', 'IFUM (WT backbone)', 'IFUM (ESMFold)'):
            return 'ifum'
        if m in ('SPURS published', 'SPURS (published)'):
            return 'spurs_pub_megasplits'
        if m in ('ThermoMPNN published*', 'ThermoMPNN (published)'):
            return 'thermompnn_pub'
        if m in (
            'ProSST', 'ProSST published',
            'ProSST (additive, published)', 'ProSST (additive, reproduced)', 'ProSST (dual-view, unmasked)',
            'ProteinMPNN', 'ESM3-small-open',
            'ESM3-small-open WT-view', 'ESM3-small', 'ESM3-medium', 'ESM3-large',
        ):
            return 'corpus'
        return 'other'

    def note_and_overlap(self, model: str, dataset_key: str, multi: bool = False) -> tuple[str, bool]:
        """Return (latex_note, has_training_overlap_for_bolding).

        Training overlap (excludes model from clean bolding): exact mutation (M), constituent (m),
        same protein (P), close homolog (H), test=train (#), or direct training on benchmark source.
        Distant homologs (h) and Rosetta calibration (V) are reported in the note without disqualifying.
        """
        inv = self.inventory_for(model, multi=multi)
        # Special cases not tabulated in leak_audit_matrix
        if dataset_key in ('mgnify', 'rocklin_denovo'):
            if inv == 'esm3dg_mgnify':
                return ('Trained on MGnify', True)
            if inv == 'esmtherm':
                return ('Trained on MegaScale (unfiltered)', True)
            if inv == 'ifum':
                return ('Trained on MegaScale (unfiltered)', True)
            if inv == 'rosetta_beta_nov16' and dataset_key == 'rocklin_denovo':
                return ('V (Rocklin cal.)', False)
            if inv == 'geoddg_s8754':
                return ('---', False)
            return ('---', False)
        if dataset_key == 'tsuboyama_mega_test':
            if inv == 'spurs_pub_megasplits':
                return (r'Same \texttt{mega\_splits} (pub.)', False)
            if inv == 'thermompnn_pub':
                return (r'Same \texttt{mega\_splits} (pub.\ ens.)', False)
            if inv == 'rosetta_beta_nov16':
                return ('V (Rocklin cal.)', False)
            if inv == 'esm_msr_capped':
                return (r'Trained on \texttt{mega\_splits}', False)
            return ('---', False)

        # Map canonical benchmark keys to leak_audit_matrix dataset names
        ds_map = {
            'tsuboyama_capped_test': 'tsu_capped_test',
            'MegaScale_capped_test': 'tsu_capped_test',
            'MegaScale_capped_test_doubles': 'tsu_capped_test',
            'MegaScale_epistasis_5level_hierarchy': 'tsu_capped_test',
            'domainome_heldout': 'domainome_low_id',
            'Domainome_heldout_436_domains': 'domainome_low_id',
            'proteingym_heldout': 'PG avg',
            'ProteinGym_heldout_176_assays': 'PG avg',
        }
        ds_l = ds_map.get(dataset_key, dataset_key.lower())
        code = self.inv_map.get((inv, ds_l), '')

        # On held-out Domainome & held-out ProteinGym, esm_msr_capped homologs were removed by the 4-part filter
        if inv == 'esm_msr_capped' and ds_l in ('PG avg', 'domainome_low_id'):
            if ds_l == 'PG avg':
                return ('--- (held-out)', False)
            return ('h.03 (held-out)' if code else '--- (held-out)', False)
        if inv == 'geoddg_s8754' and ds_l == 'PG avg':
            return ('GeoFitness pretrain (74 DMS)', True)

        if not code:
            return ('---', False)

        # Clean up LaTeX rendering of overlap codes
        has_ov = bool(re.search(r'(^|\s)(M\??|m|P|H|#)', code))
        note = tex_escape(code)
        if ds_l == 's8754' and inv == 'geoddg_s8754':
            note = r'M1 \# (train set)'
        elif ds_l == 'tsu_capped_test' and inv == 'rosetta_beta_nov16':
            note = 'V.12 (Rocklin cal.)'
        return (note, has_ov)


HOM = HomologyLookup()

HOMOLOGY_LEGEND = (
    r"Homology / overlap codes (fraction of benchmark rows affected, e.g.\ M.50 = 50\%, M1 = 100\%): "
    r"M = exact mutation in training set (\#: test set equals training set; M?: protein-level ceiling); "
    r"m = constituent single mutation of a multi-mutant in training set; "
    r"P = same protein ($\ge 95\%$ identity); H = close homolog ($E\le 10^{-3}$ or TM $>0.70$); "
    r"h = distant homolog ($E\le 10^{-2}$ or $\ge 30\%$ identity); V = validation/calibration set; "
    r"D = training set includes reverse mutations; --- = no detected overlap. "
    r"Models with M/m/P/H/\# training overlap (or trained on the unfiltered benchmark source) are marked $^*$ and excluded from clean bolding."
)


# Canonical model display ordering for main-model tables
CANONICAL_MODEL_ORDER = [
    'ESM-MSR',
    'ESM-MSR (Dual-view)',
    'ESM-MSR (σ=1)',
    'ESM-MSR WT-view',
    'ESM-MSR (WT-view)',
    'ESM-MSR (unlinked)',
    'ESM-MSR Dual-View (incl. singles)',
    'ESM-MSR (WT-view only)',
    'ESM-MSR σ=0.5',
    'ESM-MSR σ=0',
    'ESM-MSR σ=0 WT-view',
    'ESM-MSR ctx ctrl',
    'SPURS',
    'SPURS-multi',
    'SPURS published',
    'MutateEverything',
    'MutateEverything Stage 2',
    'MutateEverything Stage 1',
    'ThermoMPNN',
    'ThermoMPNN-D',
    'ThermoMPNN published*',
    'GeoDDG-3D',
    'ESM3ΔG',
    'Rosetta',
    'DDGemb',
    'DDMut',
    'ESMtherm',
    'IFUM',
    'IFUM (WT backbone)',
    'IFUM (ESMFold)',
    'ESM3-small-open',
    'ESM3-small-open WT-view',
    'ESM3-small',
    'ESM3-medium',
    'ESM3-large',
    'ProteinMPNN',
    'ProSST',
    'ProSST (additive, published)',
    'ProSST (additive, reproduced)',
    'ProSST (dual-view, unmasked)',
    'ProSST published',
    'Top 96 per Domain',
    '−dG_add (floor ceiling)',
]


def sort_models(models: list[str], msr_first: str | None = None) -> list[str]:
    rank = {m: i for i, m in enumerate(CANONICAL_MODEL_ORDER)}
    def key(m: str):
        if msr_first and m == msr_first:
            return (-1, m)
        return (rank.get(m, 999), m)
    return sorted(models, key=key)


def clean_model_display(name: str, overlap: bool = False) -> str:
    mapping = {
        'ESM-MSR (σ=1)': 'ESM-MSR',
        'ESM-MSR Dual-View (incl. singles)': 'ESM-MSR Dual-view (incl. singles)',
        'ESM-MSR σ=0.5': r'ESM-MSR ($\sigma$=0.5)',
        'ESM-MSR σ=0': r'ESM-MSR ($\sigma$=0)',
        'ESM-MSR σ=0 WT-view': r'ESM-MSR ($\sigma$=0, WT-view)',
        'ESM-MSR WT-view': 'ESM-MSR (WT-view)',
        'ESM-MSR Dual-View (incl. singles)': 'ESM-MSR (Dual View always)',
        'ESM-MSR ctx ctrl': 'ESM-MSR (context control)',
        'ESM3ΔG': r'ESM3$\Delta G$',
        'MutateEverything': 'Mutate Everything',
        'MutateEverything Stage 2': 'Mutate Everything (Stage 2)',
        'MutateEverything Stage 1': 'Mutate Everything (Stage 1)',
        'ESM3-small-open': 'ESM3-small-open',
        'ESM3-small-open WT-view': 'ESM3-small-open (WT-view)',
        'SPURS published': 'SPURS (published)',
        'ThermoMPNN published*': 'ThermoMPNN (published)',
        'ProSST published': 'ProSST (published)',
        '−dG_add (floor ceiling)': r'$-\Delta G_{\mathrm{add}}$ (floor ceiling)',
        'Top 96 per Domain': 'Oracle (top 96 per domain)',
    }
    disp = mapping.get(name, tex_escape(name))
    if overlap:
        disp += r'$^*$'
    return disp


def _is_internal_model(name: str) -> bool:
    if 'oracle' in name.lower():
        return True
    return name in (
        'ESM-MSR (unlinked)', 'ESM-MSR σ=0.5', 'ESM-MSR σ=0', 'ESM-MSR σ=0 WT-view',
        'ESM-MSR ctx ctrl', 'Top 96 per Domain', '−dG_add (floor ceiling)',
    )


# --------------------------------------------------------------------------------------
# PART 1: TABLES S1a & S1b — ABLATIONS SPLIT INTO IN-DISTRIBUTION AND OOD
# --------------------------------------------------------------------------------------
EXT_MAIN_SINGLES_7 = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754']

# Arms trained directly on observed ddG (no Tobit observation model) must NEVER be Tobit-linked.
UNLINKED_ABLATION_ARMS = {'FINAL_p0_mse', 'FINAL_p0_naive', 'FINAL_p0_sigmoid_mse', 'FINAL_p0_unlinked'}

# Arm-specific Tobit floor parameters (mu_f, sigma_f) for floor-ablation arms.
ARM_TOBIT_FLOORS: dict[str, tuple[float, float]] = {
    'FINAL_p0_deepfloor': (-1.0, 1.0),
    'FINAL_p0_floor0': (0.0, 0.5),
    'FINAL_p0_bestabl': (0.0, 0.5),
}


def _tobit_params_for_arm(fam: str) -> dict[str, float] | None:
    """Return Tobit floor parameters for ``fam``, or ``None`` if ``fam`` must remain unlinked."""
    if fam in UNLINKED_ABLATION_ARMS:
        return None
    if fam in ARM_TOBIT_FLOORS:
        mu_f, sigma_f = ARM_TOBIT_FLOORS[fam]
        return dict(TOBIT, mu_f=mu_f, sigma_f=sigma_f)
    return dict(TOBIT)


def _load_heldout_mgnify_spine(run: str, src_name: str) -> pd.DataFrame:
    excl = set(heldout_excluded(src_name))
    pkl_path = WT_SI / 'analysis/cache' / f'frame_mgnify_FINAL_p0_{run}_s123.pkl'
    if not pkl_path.exists():
        pkl_path = ROOT / 'repo/analysis/cache' / f'frame_mgnify_FINAL_p0_{run}_s123.pkl'
    with open(pkl_path, 'rb') as fh:
        fr = pickle.load(fh)
    sp = fr.spine
    m = sp['use'].to_numpy() & (~sp['code_wt'].astype(str).isin(excl).to_numpy())
    return pd.DataFrame({
        'uid': sp.loc[m, 'id'].astype(str).to_numpy(),
        'dG_wt': sp.loc[m, 'dG_wt'].to_numpy(float),
        'y': sp.loc[m, 'y'].to_numpy(float),
    }).set_index('uid')


def _score_mgnify_task(args: tuple[str, str, str, str, tuple[str, ...], str, bool]) -> tuple[str, str, dict[str, tuple[float, float]]]:
    base_dir_s, fam, run, colkey, heads, src_name, want_unlinked = args
    base_dir = Path(base_dir_s)
    spine = _load_heldout_mgnify_spine(run, src_name)
    t_params = _tobit_params_for_arm(fam)
    h_link = tobit_link(**t_params) if t_params is not None else None
    usecols = ['uid'] + list(heads)
    by_head: dict[str, list[float]] = {h: [] for h in heads}
    by_head_un: dict[str, list[float]] = {h: [] for h in heads} if want_unlinked else {}
    dg_ok = spine['dG_wt'].to_numpy(float)
    y_ok = spine['y'].to_numpy(float)
    target_uids = spine.index
    for s in (1, 2, 3):
        p = base_dir / fam / f's{s}' / run / 'predictions.csv.gz'
        if not p.exists():
            continue
        df = pd.read_csv(p, usecols=usecols, low_memory=False)
        df['uid'] = df['uid'].astype(str)
        df = df.set_index('uid').reindex(target_uids)
        for h in heads:
            pred = df[h].to_numpy(float)
            ok = np.isfinite(pred) & np.isfinite(y_ok) & np.isfinite(dg_ok)
            scored = (h_link(dg_ok[ok] + pred[ok]) - dg_ok[ok]) if h_link is not None else pred[ok]
            by_head[h].append(float(spearmanr(scored, y_ok[ok]).statistic))
            if want_unlinked:
                by_head_un[h].append(float(spearmanr(pred[ok], y_ok[ok]).statistic))
    out: dict[str, tuple[float, float, int]] = {}
    for h, vals in by_head.items():
        if len(vals) >= 1:
            out[h] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, len(vals))
    for h, vals in by_head_un.items():
        if len(vals) >= 1:
            out[f'{h}_unlinked'] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, len(vals))
    if 'sigma0.25' in base_dir_s:
        tag = 'FINAL_p0_s025'
    elif 'sigma0.5' in base_dir_s:
        tag = 'FINAL_p0_s05'
    elif 'sigma0.75' in base_dir_s:
        tag = 'FINAL_p0_s075'
    elif fam == 'FINAL_p1_unmasked':
        tag = 'FINAL_p1@unmasked'
    elif fam == 'FINAL_p0_independent':
        tag = 'FINAL_p0@independent'
    else:
        tag = fam
    return tag, colkey, out


def _load_mgnify_rocklin_ablations() -> dict[str, dict[str, tuple[float, float, int]]]:
    fams = [
        'FINAL_p0', 'FINAL_p0_independent', 'FINAL_p1', 'FINAL_p1_unmasked', 'FINAL_p1_marg',
        'FINAL_p0_pw0', 'FINAL_p0_norank', 'FINAL_p0_noreg', 'FINAL_p0_rcthr0',
        'FINAL_p0_norange', 'FINAL_p0_mse', 'FINAL_p0_sigmoid_mse', 'FINAL_p0_naive', 'FINAL_p0_deepfloor', 'FINAL_p0_floor0',
        'FINAL_p0_noseqhwm', 'FINAL_p0_r2a4', 'FINAL_p0_r1a2', 'FINAL_p0_last4', 'FINAL_p0_qkv_outproj',
        'FINAL_p0_seqonly', 'FINAL_p0_plddt1', 'FINAL_p0_plddt_infer', 'FINAL_p0_bestabl', 'FINAL_p0_mega',
    ]
    tasks = []
    for run, src_name, colkey in (('all', 'mgnify', 'mgnify'), ('rdenovo', 'rocklin_denovo', 'rocklin')):
        for fam in fams:
            heads = ('wt_lora_pred', 'combined_pred', 'mt_lora_pred') if fam == 'FINAL_p0' else ('wt_lora_pred', 'combined_pred')
            tasks.append((str(ROOT / 'final_mgnify'), fam, run, colkey, heads, src_name, fam == 'FINAL_p0'))
        for sig in ('0.25', '0.5', '0.75'):
            sig_dir = ROOT / f'final_mgnify_sigma{sig}'
            if (sig_dir / 'FINAL_p0').is_dir():
                tasks.append((str(sig_dir), 'FINAL_p0', run, colkey, ('wt_lora_pred', 'combined_pred'), src_name, False))

    res: dict[str, dict[str, tuple[float, float, int]]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for tag, colkey, sc in ex.map(_score_mgnify_task, tasks):
            # Deployed readout on single-mutant proteolysis sets (MGnify, Rocklin) uses WT-View (matching S1b)
            if 'wt_lora_pred' in sc:
                res.setdefault(tag, {})[colkey] = sc['wt_lora_pred']
            elif 'combined_pred' in sc:
                res.setdefault(tag, {})[colkey] = sc['combined_pred']
            if tag == 'FINAL_p0':
                if 'combined_pred' in sc:
                    res.setdefault('FINAL_p0_comb', {})[colkey] = sc['combined_pred']
                if 'wt_lora_pred' in sc:
                    res.setdefault('FINAL_p0_WT', {})[colkey] = sc['wt_lora_pred']
                if 'mt_lora_pred' in sc:
                    res.setdefault('FINAL_p0_MT', {})[colkey] = sc['mt_lora_pred']
                if 'wt_lora_pred_unlinked' in sc:
                    res.setdefault('FINAL_p0_unlinked', {})[colkey] = sc['wt_lora_pred_unlinked']

    # Also compute held-out MGnify & Rocklin pooled Spearman for literal ESM-MSR (sigma=0) [Tobit-linked] and ESM3-small-open [indep]
    h_link = tobit_link(**TOBIT)
    for run, src_name, colkey in (('all', 'mgnify', 'mgnify'), ('rdenovo', 'rocklin_denovo', 'rocklin')):
        spine = _load_heldout_mgnify_spine(run, src_name)
        dg_ok = spine['dG_wt'].to_numpy(float)
        y_ok = spine['y'].to_numpy(float)
        uids = spine.index
        for tag, mname, use_t in (('FINAL_p0_s0', MSR_S0_NAME, True), ('ESM3_small_open', ESM3_SO_NAME, False)):
            arr = load_mgnify_rocklin_pred(mname, src_name, uids)
            if arr is not None:
                ok = np.isfinite(arr) & np.isfinite(y_ok) & np.isfinite(dg_ok)
                if ok.sum() >= 3:
                    scored = (h_link(dg_ok[ok] + arr[ok]) - dg_ok[ok]) if use_t else arr[ok]
                    res.setdefault(tag, {})[colkey] = (float(spearmanr(scored, y_ok[ok]).statistic), np.nan, 0)
    return res


def _pred_path_for_s1(split_dir: str, fam: str, tag: str, seed: int, root_base: Path | None = None) -> Path | None:
    base_root = root_base if root_base is not None else (ROOT / 'final_bench/predictions')
    d = base_root / split_dir / 'final_checkpoints' / fam / f's{seed}'
    for name in (f'best.ckpt_{tag}_predictions.csv', f'best.ckpt_{tag.replace("unmasked", "skip_reverse_unmasked")}_predictions.csv'):
        p = d / name
        if p.exists():
            return p
    return None


def _compute_megascale_deployed_overall(
    split_dir: str,
    fam: str,
    tag: str,
    seeds: tuple[int, ...] = (1, 2, 3),
    use_tobit: bool = True,
    ctx_for_doubles: bool = False,
    tobit_params: dict[str, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return ((overall_deployed), (singles_wt), (doubles_comb)) per-domain mean Spearman rho (mean, sd)."""
    t_params = (tobit_params if tobit_params is not None else _tobit_params_for_arm(fam)) if use_tobit else None
    h_link = tobit_link(**t_params) if t_params is not None else None
    ov_vals, sng_vals, dbl_vals = [], [], []
    for seed in seeds:
        p = _pred_path_for_s1(split_dir, fam, tag, seed)
        if p is None:
            continue
        df = pd.read_csv(p, low_memory=False)
        use = np.isfinite(df['ddG_ML'].to_numpy(float)) & (df['cens'].to_numpy(float) == 0)
        df = df.loc[use].reset_index(drop=True)
        y = df['ddG_ML'].to_numpy(float)
        dg = df['dG_ML'].to_numpy(float) - y
        n_mut = df['mut_type'].astype(str).str.count(':').to_numpy(int) + 1
        wt = df['wt_lora_pred'].to_numpy(float)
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
            wt_s = wt
            cb_s = cb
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

    def agg(lst):
        lst = [x for x in lst if math.isfinite(x)]
        if not lst:
            return (np.nan, np.nan)
        return (float(np.mean(lst)), float(np.std(lst, ddof=1)) if len(lst) > 1 else np.nan)

    return agg(ov_vals), agg(sng_vals), agg(dbl_vals)


def _compute_epi_beyond_cellmag(
    split_dir: str,
    fam: str,
    tag: str,
    seeds: tuple[int, ...] = (1, 2, 3),
    use_tobit: bool = True,
    root_base: Path | None = None,
    tobit_params: dict[str, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    fpred = (root_base if root_base is not None else (ROOT / 'final_bench/predictions')) / split_dir / 'final_checkpoints' / fam
    t_params = (tobit_params if tobit_params is not None else _tobit_params_for_arm(fam)) if use_tobit else None
    h_link = tobit_link(**t_params) if t_params is not None else None
    beys, cmags = [], []
    for seed in seeds:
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
        wt = df['wt_lora_pred'].to_numpy(float)
        cb = df['combined_pred'].to_numpy(float)
        if h_link is not None:
            wt = h_link(dg_wt + wt) - dg_wt
            cb = h_link(dg_wt + cb) - dg_wt
        items = dict(
            code=code, mut_key=keys, subset_type=st,
            ddG=ddg, dddG=df['dddG_ML'].to_numpy(float),
            dG_wt=dg_wt, wt=wt, mt=cb, comb=cb,
        )
        tbl = E.Table(items, None, heads=('comb', 'add'))
        res_e = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
        b_v = float(res_e.get('beyond_rho', np.nan))
        c_v = float(res_e.get('cell_mag_pooled', np.nan))
        if math.isfinite(b_v):
            beys.append(b_v)
        if math.isfinite(c_v):
            cmags.append(c_v)

    def agg(lst):
        if not lst:
            return (np.nan, np.nan)
        return (float(np.mean(lst)), float(np.std(lst, ddof=1)) if len(lst) > 1 else np.nan)

    return agg(beys), agg(cmags)


def _compute_extra_ablation_row_stats(sigma_str: str) -> dict[str, tuple[float, float]]:
    fb = ROOT / 'final_bench/stats'
    dom_excl = heldout_excluded('domainome')
    f3c = pd.read_csv(MAIN_SRC / 'figure3_panel_c_proteingym_sigma_sourcedata.csv')
    pg_held = f3c[~f3c['leaked']][['assay', 'category']].copy()

    fam, tag, seeds = 'FINAL_p0', f'sigma{sigma_str}_unmasked', (1, 2, 3)
    if _pred_path_for_s1('splits_oct06_capped-test', fam, tag, 1) is None:
        return {}
    ov_agg, sng_agg, dbl_agg = _compute_megascale_deployed_overall('splits_oct06_capped-test', fam, tag, seeds, use_tobit=True)
    bey_agg, cmag_agg = _compute_epi_beyond_cellmag('splits_oct06_capped-test', fam, tag, seeds, use_tobit=True)
    ext_s, ext_m, dom_l, pg_m = [], [], [], []
    for s in seeds:
        p_ew = fb / 'external/final_checkpoints' / fam / f's{s}' / f'best.ckpt_{tag}_WT_LoRA.csv'
        p_ec = fb / 'external/final_checkpoints' / fam / f's{s}' / f'best.ckpt_{tag}_Combined.csv'
        if p_ew.exists():
            d = pd.read_csv(p_ew).set_index('Unnamed: 0')['spearman_all']
            ext_s.append(float(d.loc[EXT_MAIN_SINGLES_7].mean()))
        if p_ec.exists():
            d = pd.read_csv(p_ec).set_index('Unnamed: 0')['spearman_all']
            ext_m.append(float(d.loc['ptmul']))
        p_d = fb / 'domainome/final_checkpoints' / fam / f's{s}' / f'best.ckpt_{tag.replace("unmasked", "skip_reverse_unmasked")}_WT_LoRA.csv'
        if p_d.exists():
            d = pd.read_csv(p_d)
            keep = ~d['Unnamed: 0'].astype(str).isin(dom_excl)
            dom_l.append(float(d.loc[keep, 'spearman_all'].mean()))
        pg_dir = ROOT / f'final_pgym_wt_sigma{sigma_str}/FINAL_p0' / f's{s}'
        if pg_dir.exists():
            cat_vals: dict[str, list[float]] = {}
            for _, row in pg_held.iterrows():
                assay, cat = row['assay'], row['category']
                f_a = pg_dir / f'{assay}.csv'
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
                            cat_vals.setdefault(cat, []).append(float(spearmanr(da.loc[ok, pcol], da.loc[ok, ycol]).statistic))
            if len(cat_vals) == 5:
                pg_m.append(float(np.mean([np.mean(v) for v in cat_vals.values()])))

    def agg(lst):
        if not lst:
            return (np.nan, np.nan)
        return (float(np.mean(lst)), float(np.std(lst, ddof=1)) if len(lst) > 1 else np.nan)

    return {
        'tsu_overall': ov_agg, 'tsu_singles': sng_agg, 'tsu_doubles': dbl_agg,
        'tsu_beyond': bey_agg, 'tsu_cellmag': cmag_agg,
        'ext_singles': agg(ext_s), 'ext_multi': agg(ext_m),
        'domainome': agg(dom_l), 'pgym': agg(pg_m),
    }


def _compute_ctx_s1_stats() -> dict[str, tuple[float, float]]:
    ov_agg, _, dbl_agg = _compute_megascale_deployed_overall(
        'splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=True, ctx_for_doubles=True
    )
    bey_agg, cmag_agg = _compute_epi_beyond_cellmag(
        'splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=True, root_base=ROOT / 'final_ctx/predictions'
    )
    ptmul_vals = []
    for s in (1, 2, 3):
        p = _pred_path_for_s1('PTMUL', 'FINAL_p0', 'sigma1.0_unmasked', s, root_base=ROOT / 'final_ctx/predictions')
        if p is not None:
            d = pd.read_csv(p, low_memory=False)
            ycol = 'ddG_ML' if 'ddG_ML' in d.columns else ('ddG' if 'ddG' in d.columns else None)
            if ycol and 'combined_pred' in d.columns:
                ok = np.isfinite(d[ycol].to_numpy(float)) & np.isfinite(d['combined_pred'].to_numpy(float))
                if ok.sum() >= 3:
                    ptmul_vals.append(float(spearmanr(d.loc[ok, 'combined_pred'], d.loc[ok, ycol]).statistic))
    ext_m = (float(np.mean(ptmul_vals)), float(np.std(ptmul_vals, ddof=1))) if len(ptmul_vals) > 1 else (
        (float(ptmul_vals[0]), np.nan) if ptmul_vals else (np.nan, np.nan)
    )
    return {
        'tsu_overall': ov_agg,
        'tsu_singles': (np.nan, np.nan),
        'tsu_doubles': dbl_agg,
        'tsu_beyond': bey_agg,
        'tsu_cellmag': cmag_agg,
        'ext_singles': (np.nan, np.nan),
        'ext_multi': ext_m,
        'domainome': (np.nan, np.nan),
        'pgym': (np.nan, np.nan),
    }


def _compute_pgym_mt_p0() -> tuple[float, float]:
    f3c = pd.read_csv(MAIN_SRC / 'figure3_panel_c_proteingym_sigma_sourcedata.csv')
    pg_held = f3c[~f3c['leaked']][['assay', 'category']].copy()
    vals: list[float] = []
    for s in (1, 2, 3):
        pg_dir = ROOT / 'final_pgym_comb/FINAL_p0' / f's{s}'
        if not pg_dir.exists():
            continue
        cat_vals: dict[str, list[float]] = {}
        for _, row in pg_held.iterrows():
            assay, cat = row['assay'], row['category']
            f_a = pg_dir / f'{assay}.csv'
            if not f_a.exists():
                matches = list(pg_dir.glob(f'{assay}*.csv'))
                f_a = matches[0] if matches else None
            if f_a is not None and f_a.exists():
                da = pd.read_csv(f_a, usecols=['DMS_score', 'mt_lora_pred'])
                ok = np.isfinite(da['DMS_score']) & np.isfinite(da['mt_lora_pred'])
                if ok.sum() >= 3:
                    cat_vals.setdefault(cat, []).append(
                        float(spearmanr(da.loc[ok, 'mt_lora_pred'], da.loc[ok, 'DMS_score']).statistic)
                    )
        if len(cat_vals) == 5:
            vals.append(float(np.mean([np.mean(v) for v in cat_vals.values()])))
    if not vals:
        return (np.nan, np.nan)
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan)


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
    return 'splits_oct06_capped-test', key, 'sigma1.0_unmasked'


def _compute_si_esm3_s1_row(model_name: str, use_tobit: bool) -> dict[str, tuple[float, float]]:
    """Compute S1a & S1b row stats for literal ESM-MSR (sigma=0) or independent true-ZS ESM3-small-open."""
    from msr_analysis.proteingym import pgym_category_means, pgym_reference
    h_link = tobit_link(**TOBIT) if use_tobit else None
    out: dict[str, tuple[float, float]] = {}

    # MegaScale capped test
    fr = load_frame('tsuboyama_capped_test')
    loaded = load_model_on_frame(fr, 'tsuboyama_capped_test', model_name)
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    dg = sp['dG_wt'].to_numpy(float)
    n1 = (sp['n_mut'].to_numpy(int) == 1)
    grp = sp['code_wt'].astype(str).to_numpy()
    wt = loaded['wt'][0].copy()
    cb = loaded['comb'][0].copy()
    dep = np.where(n1, wt, cb)
    if h_link is not None:
        wt_s = h_link(dg + wt) - dg
        cb_s = h_link(dg + cb) - dg
        dep_s = h_link(dg + dep) - dg
    else:
        wt_s, cb_s, dep_s = wt, cb, dep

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

    # Epistasis Beyond rho & Cell mag
    idx = np.flatnonzero(use)
    code = sp['code'].astype(str).to_numpy()[idx]
    mut = sp['mut'].astype(str).to_numpy()[idx]
    keys = [EPI_LIB.parse_mut_key(m, c) for m, c in zip(mut, code)]
    st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
    items = dict(
        code=code, mut_key=keys, subset_type=st,
        ddG=y[idx], dddG=sp['dddG_ML'].to_numpy(float)[idx], dG_wt=dg[idx],
        wt=wt_s[idx], mt=cb_s[idx], comb=cb_s[idx],
    )
    tbl = E.Table(items, None, heads=('comb', 'add'))
    res_e = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
    out['tsu_beyond'] = (float(res_e.get('beyond_rho', np.nan)), np.nan)
    out['tsu_cellmag'] = (float(res_e.get('cell_mag_pooled', np.nan)), np.nan)

    # External Singles (7) & PTMUL
    ext7_vals = []
    for ds in EXT_MAIN_SINGLES_7:
        fd = load_frame(ds)
        ld = load_model_on_frame(fd, ds, model_name)
        yd = fd.spine['y'].to_numpy(float)
        pd_a = ld['wt'][0]
        ok = fd.spine['use'].to_numpy(bool) & np.isfinite(yd) & np.isfinite(pd_a)
        ext7_vals.append(float(spearmanr(pd_a[ok], yd[ok]).statistic))
    out['ext_singles'] = (float(np.mean(ext7_vals)), np.nan)

    fp = load_frame('ptmul')
    lp = load_model_on_frame(fp, 'ptmul', model_name)
    yp = fp.spine['y'].to_numpy(float)
    pp = lp['comb'][0]
    okp = fp.spine['use'].to_numpy(bool) & np.isfinite(yp) & np.isfinite(pp)
    out['ext_multi'] = (float(spearmanr(pp[okp], yp[okp]).statistic), np.nan)

    # Held-out Domainome (436)
    fdom = load_frame('domainome')
    ldom = load_model_on_frame(fdom, 'domainome', model_name)
    excl_d = set(heldout_excluded('domainome'))
    sp_d = fdom.spine
    m_d = sp_d['use'].to_numpy(bool) & (~sp_d['group'].astype(str).isin(excl_d).to_numpy())
    yd_d = sp_d['y'].to_numpy(float)
    pd_d = ldom['wt'][0]
    gd_d = sp_d['group'].astype(str).to_numpy()
    dom_rs = []
    for g in np.unique(gd_d[m_d]):
        mg = m_d & (gd_d == g) & np.isfinite(pd_d) & np.isfinite(yd_d)
        if mg.sum() >= 3 and np.std(pd_d[mg]) > 0 and np.std(yd_d[mg]) > 0:
            dom_rs.append(float(spearmanr(pd_d[mg], yd_d[mg]).statistic))
    out['domainome'] = (float(np.mean(dom_rs)) if dom_rs else np.nan, np.nan)

    # Held-out ProteinGym (176)
    ref_pg = pgym_reference(heldout=True)
    assays = list(ref_pg.index)
    rho_s, _, _ = load_pgym_per_assay(model_name, assays)
    pg_avg = float(pgym_category_means(rho_s, ref_pg['category'].astype(str), ref_pg['uniprot'].astype(str))['PG avg'])
    out['pgym'] = (pg_avg, np.nan)
    return out


def build_table_s1_ablations() -> list[Path]:
    cl = pd.read_csv(ABL_DIR / 'cells_long.csv')
    cl_mega = pd.read_csv(ABL_DIR / 'cells_long_mega_own_split.csv')
    mg_map = _load_mgnify_rocklin_ablations()
    extra_s025 = _compute_extra_ablation_row_stats('0.25')
    extra_s05 = _compute_extra_ablation_row_stats('0.5')
    extra_s075 = _compute_extra_ablation_row_stats('0.75')
    s0_stats = _compute_si_esm3_s1_row(MSR_S0_NAME, use_tobit=True)
    so_stats = _compute_si_esm3_s1_row(ESM3_SO_NAME, use_tobit=False)
    ctx_stats = _compute_ctx_s1_stats()
    pgym_mt_p0 = _compute_pgym_mt_p0()

    # Unlinked MegaScale stats (raw latent, no Tobit observation link) — report ALL stats!
    un_ov, un_sng, un_dbl = _compute_megascale_deployed_overall(
        'splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=False
    )
    un_bey, un_cmag = _compute_epi_beyond_cellmag(
        'splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=False
    )

    def get_cl(fam: str, col: str, head: str = 'primary', df_src: pd.DataFrame = cl) -> tuple[float, float, int]:
        sub = df_src[(df_src['family'] == fam) & (df_src['column'] == col) & (df_src['head'] == head)]
        if len(sub) == 0:
            return (np.nan, np.nan, 0)
        vals = sub['rho'].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return (np.nan, np.nan, 0)
        return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, len(vals))

    def get_cl_ext7(fam: str, head: str = 'primary') -> tuple[float, float, int]:
        sub = cl[(cl['family'] == fam) & (cl['head'] == head) & (cl['column'].isin(EXT_MAIN_SINGLES_7))]
        if len(sub) == 0:
            return (np.nan, np.nan, 0)
        per_seed = sub.groupby('seed')['rho'].mean().to_numpy(float)
        per_seed = per_seed[np.isfinite(per_seed)]
        if len(per_seed) == 0:
            return (np.nan, np.nan, 0)
        return (float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan, len(per_seed))

    def _to3(val) -> tuple[float, float, int]:
        if len(val) == 3:
            return val
        return (val[0], val[1], 3 if math.isfinite(val[1]) else (1 if math.isfinite(val[0]) else 0))

    row_specs = [
        ('FINAL_p0', r'\textbf{ESM-MSR (Dual-view multis, WT singles)}', 'cl_primary'),
        ('FINAL_p0_unlinked', 'ESM-MSR (unlinked)', 'unlinked'),
        ('FINAL_p0_comb', 'ESM-MSR (Dual View always)', 'cl_comb'),
        ('FINAL_p0_WT', 'ESM-MSR (WT-view only)', 'cl_wt'),
        ('FINAL_p0_MT', 'ESM-MSR (MT-view only)', 'cl_mt'),
        ('FINAL_p0_ctx', 'ESM-MSR (context control)', 'ctx'),
        ('FINAL_p0@independent', 'ESM-MSR (indep. mask., eval only)', 'cl_primary'),
    ]
    if extra_s025:
        row_specs.append(('FINAL_p0_s025', r'ESM-MSR ($\sigma=0.25$)', 'extra_s025'))
    row_specs.append(('FINAL_p0_s05', r'ESM-MSR ($\sigma=0.5$)', 'extra_s05'))
    if extra_s075:
        row_specs.append(('FINAL_p0_s075', r'ESM-MSR ($\sigma=0.75$)', 'extra_s075'))
    row_specs.append(('FINAL_p0_s0', r'ESM-MSR ($\sigma=0$)', 's0_literal'))
    row_specs.append(('ESM3_small_open', 'ESM3-small-open', 'esm3_so'))
    row_specs.extend([
        ('FINAL_p1', 'Indep. mask.', 'cl_primary'),
        ('FINAL_p1@unmasked', 'Indep. mask., eval unmask.', 'cl_primary'),
        ('FINAL_p1_marg', 'Masked marg. MT', 'cl_primary'),
        ('FINAL_p0_pw0', 'No pair loss', 'cl_primary'),
        ('FINAL_p0_norank', 'No rank loss', 'cl_primary'),
        ('FINAL_p0_noreg', 'No reg. loss / rank only', 'cl_primary'),
        ('FINAL_p0_rcthr0', r'Rank censor $\tau=0$', 'cl_primary'),
        ('FINAL_p0_norange', 'No range cells', 'cl_primary'),
        ('FINAL_p0_mse', 'MSE, no range', 'cl_primary'),
        ('FINAL_p0_naive', 'Naive', 'cl_primary'),
        ('FINAL_p0_deepfloor', r'Tobit floor ($-1, 1$)', 'cl_primary'),
        ('FINAL_p0_floor0', r'Tobit floor ($0, 0.5$)', 'cl_primary'),
        ('FINAL_p0_noseqhwm', 'No seq. head', 'cl_primary'),
        ('FINAL_p0_r2a4', 'MT LoRA rank 2', 'cl_primary'),
        ('FINAL_p0_r1a2', 'WT+MT LoRA rank 1', 'cl_primary'),
        ('FINAL_p0_last4', 'Last 4 layers LoRA', 'cl_primary'),
        ('FINAL_p0_qkv_outproj', r'QKV + out\_proj LoRA', 'cl_primary'),
        ('FINAL_p0_seqonly', 'Sequence only', 'cl_primary'),
        ('FINAL_p0_plddt1', r'pLDDT $= 1.0$', 'cl_primary'),
        ('FINAL_p0_plddt_infer', 'Predicted AF2 pLDDT', 'cl_primary'),
        ('FINAL_p0_bestabl', 'Combined ablations', 'cl_primary'),
        ('FINAL_p0_mega', r'Full MegaScale$^\dagger$', 'cl_mega'),
    ])

    id_cols = ['tsu_overall', 'tsu_singles', 'tsu_doubles', 'tsu_beyond', 'tsu_cellmag', 'mgnify', 'rocklin']
    ood_cols = ['ext_singles', 'ext_multi', 'domainome', 'pgym']
    all_cols = id_cols + ood_cols

    # Structurally N/A cells (NOT missing/pending evaluations)
    na_cells: set[tuple[str, str]] = {
        ('FINAL_p0_WT', 'tsu_beyond'), ('FINAL_p0_WT', 'tsu_cellmag'),
        ('FINAL_p0_MT', 'tsu_beyond'), ('FINAL_p0_MT', 'tsu_cellmag'),
        ('FINAL_p0_ctx', 'tsu_singles'), ('FINAL_p0_ctx', 'mgnify'), ('FINAL_p0_ctx', 'rocklin'),
        ('FINAL_p0_ctx', 'ext_singles'), ('FINAL_p0_ctx', 'domainome'), ('FINAL_p0_ctx', 'pgym'),
    }
    single_run_keys = {'FINAL_p0_s0', 'ESM3_small_open'}

    records = []
    for key, label, mode in row_specs:
        rec: dict = {'key': key, 'label': label}
        if mode == 'cl_primary':
            sp_dir, f_base, f_tag = _family_split_and_tag(key)
            t_params = _tobit_params_for_arm(f_base)
            use_t = t_params is not None
            n_seeds_avail = sum(1 for s in (1, 2, 3) if _pred_path_for_s1(sp_dir, f_base, f_tag, s) is not None)
            ov_dep, sng_wt, dbl_cb = _compute_megascale_deployed_overall(
                sp_dir, f_base, f_tag, (1, 2, 3), use_tobit=use_t, tobit_params=t_params
            )
            bey_lk, cmag_lk = _compute_epi_beyond_cellmag(
                sp_dir, f_base, f_tag, (1, 2, 3), use_tobit=use_t, tobit_params=t_params
            )
            rec['tsu_overall'] = (ov_dep[0], ov_dep[1], n_seeds_avail)
            rec['tsu_singles'] = (sng_wt[0], sng_wt[1], n_seeds_avail)
            rec['tsu_doubles'] = (dbl_cb[0], dbl_cb[1], n_seeds_avail)
            rec['tsu_beyond'] = (bey_lk[0], bey_lk[1], n_seeds_avail)
            rec['tsu_cellmag'] = (cmag_lk[0], cmag_lk[1], n_seeds_avail)
            rec['ext_singles'] = get_cl_ext7(key, 'primary')
            rec['ext_multi'] = get_cl(key, 'ptmul', 'primary')
            rec['domainome'] = get_cl(key, 'domainome|lowid', 'primary')
            rec['pgym'] = get_cl(key, 'pg|avg_lowid', 'wt')
        elif mode == 'cl_comb':
            bey_lk, cmag_lk = _compute_epi_beyond_cellmag('splits_oct06_capped-test', 'FINAL_p0', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=True)
            rec['tsu_overall'] = get_cl('FINAL_p0', 'tsuboyama_capped_test', 'comb')
            rec['tsu_singles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|singles', 'comb')
            rec['tsu_doubles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|multi', 'comb')
            rec['tsu_beyond'] = (bey_lk[0], bey_lk[1], 3)
            rec['tsu_cellmag'] = (cmag_lk[0], cmag_lk[1], 3)
            rec['ext_singles'] = get_cl_ext7('FINAL_p0', 'comb')
            rec['ext_multi'] = get_cl('FINAL_p0', 'ptmul', 'comb')
            rec['domainome'] = get_cl('FINAL_p0', 'domainome|lowid', 'comb')
            rec['pgym'] = get_cl('FINAL_p0', 'pg|avg_lowid', 'comb')
        elif mode == 'cl_wt':
            rec['tsu_overall'] = get_cl('FINAL_p0', 'tsuboyama_capped_test', 'wt')
            rec['tsu_singles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|singles', 'wt')
            rec['tsu_doubles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|multi', 'wt')
            rec['tsu_beyond'] = (np.nan, np.nan, 0)
            rec['tsu_cellmag'] = (np.nan, np.nan, 0)
            rec['ext_singles'] = get_cl_ext7('FINAL_p0', 'wt')
            rec['ext_multi'] = get_cl('FINAL_p0', 'ptmul', 'wt')
            rec['domainome'] = get_cl('FINAL_p0', 'domainome|lowid', 'wt')
            rec['pgym'] = get_cl('FINAL_p0', 'pg|avg_lowid', 'wt')
        elif mode == 'cl_mt':
            rec['tsu_overall'] = get_cl('FINAL_p0', 'tsuboyama_capped_test', 'mt')
            rec['tsu_singles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|singles', 'mt')
            rec['tsu_doubles'] = get_cl('FINAL_p0', 'tsuboyama_capped_test|multi', 'mt')
            rec['tsu_beyond'] = (np.nan, np.nan, 0)
            rec['tsu_cellmag'] = (np.nan, np.nan, 0)
            rec['ext_singles'] = get_cl_ext7('FINAL_p0', 'mt')
            rec['ext_multi'] = get_cl('FINAL_p0', 'ptmul', 'mt')
            rec['domainome'] = get_cl('FINAL_p0', 'domainome|lowid', 'mt')
            rec['pgym'] = _to3(pgym_mt_p0)
        elif mode == 'unlinked':
            # Report ALL statistics generally for ESM-MSR (unlinked) on proteolysis benchmarks
            rec['tsu_overall'] = (un_ov[0], un_ov[1], 3)
            rec['tsu_singles'] = (un_sng[0], un_sng[1], 3)
            rec['tsu_doubles'] = (un_dbl[0], un_dbl[1], 3)
            rec['tsu_beyond'] = (un_bey[0], un_bey[1], 3)
            rec['tsu_cellmag'] = (un_cmag[0], un_cmag[1], 3)
            for ck in ood_cols:
                rec[ck] = (np.nan, np.nan, 0)
        elif mode == 'ctx':
            for ck in ['tsu_overall', 'tsu_singles', 'tsu_doubles', 'tsu_beyond', 'tsu_cellmag', 'ext_singles', 'ext_multi', 'domainome', 'pgym']:
                rec[ck] = _to3(ctx_stats.get(ck, (np.nan, np.nan)))
        elif mode in ('extra_s025', 'extra_s05', 'extra_s075'):
            src_ex = {'extra_s025': extra_s025, 'extra_s05': extra_s05, 'extra_s075': extra_s075}[mode]
            for ck in ['tsu_overall', 'tsu_singles', 'tsu_doubles', 'tsu_beyond', 'tsu_cellmag', 'ext_singles', 'ext_multi', 'domainome', 'pgym']:
                rec[ck] = _to3(src_ex.get(ck, (np.nan, np.nan)))
        elif mode in ('s0_literal', 'esm3_so'):
            src_ex = s0_stats if mode == 's0_literal' else so_stats
            for ck in ['tsu_overall', 'tsu_singles', 'tsu_doubles', 'tsu_beyond', 'tsu_cellmag', 'ext_singles', 'ext_multi', 'domainome', 'pgym']:
                v = src_ex.get(ck, (np.nan, np.nan))
                rec[ck] = (v[0], np.nan, 0)
        elif mode == 'cl_mega':
            ov_m, sng_m, dbl_m = _compute_megascale_deployed_overall('mega_splits-test', 'FINAL_p0_mega', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=True)
            bey_m, cmag_m = _compute_epi_beyond_cellmag('mega_splits-test', 'FINAL_p0_mega', 'sigma1.0_unmasked', (1, 2, 3), use_tobit=True)
            rec['tsu_overall'] = (ov_m[0], ov_m[1], 3)
            rec['tsu_singles'] = (sng_m[0], sng_m[1], 3)
            rec['tsu_doubles'] = (dbl_m[0], dbl_m[1], 3)
            rec['tsu_beyond'] = (bey_m[0], bey_m[1], 3)
            rec['tsu_cellmag'] = (cmag_m[0], cmag_m[1], 3)
            rec['ext_singles'] = get_cl_ext7('FINAL_p0_mega', 'primary')
            rec['ext_multi'] = get_cl('FINAL_p0_mega', 'ptmul', 'primary')
            rec['domainome'] = get_cl('FINAL_p0_mega', 'domainome|lowid', 'primary')
            rec['pgym'] = get_cl('FINAL_p0_mega', 'pg|avg_lowid', 'wt')

        rec['mgnify'] = mg_map.get(key, {}).get('mgnify', (np.nan, np.nan, 0))
        rec['rocklin'] = mg_map.get(key, {}).get('rocklin', (np.nan, np.nan, 0))
        records.append(rec)

    excl_bold = {'FINAL_p0_mega', 'FINAL_p0_unlinked', 'FINAL_p0_ctx', 'FINAL_p0_s0', 'ESM3_small_open'}
    best_by_col: dict[str, tuple[float, set[str]]] = {}
    for ck in all_cols:
        cands = []
        for rec in records:
            if rec['key'] in excl_bold:
                continue
            m, sd, ns = rec[ck]
            # Require 3-seed completion to win column bolding
            if math.isfinite(m) and ns == 3:
                cands.append((m, rec['key']))
        if not cands:
            best_by_col[ck] = (np.nan, set())
            continue
        max_v = max(v for v, _ in cands)
        winners = {k for v, k in cands if round(v, 3) >= round(max_v, 3)}
        ref_m, ref_sd, _ = records[0][ck]
        if math.isfinite(ref_m) and math.isfinite(ref_sd) and (ref_m + ref_sd >= max_v - 1e-12):
            winners.add('FINAL_p0')
        best_by_col[ck] = (max_v, winners)

    def _fmt_s1_cell(rec: dict, ck: str) -> str:
        key = rec['key']
        m, sd, ns = rec[ck]
        if not math.isfinite(m):
            if (key, ck) in na_cells:
                return '---'
            return fmt_missing('pending')
        sfx = r'$^\dagger$' if (key == 'FINAL_p0_mega' and math.isfinite(m)) else ''
        cell = fmt_mean_sd(m, sd, decimals=3, bold=(key in best_by_col[ck][1]), suffix=sfx)
        if key not in single_run_keys and 0 < ns < 3:
            cell = fmt_partial(cell, f'{ns}/3')
        return cell

    rows_id = []
    for rec in records:
        if rec['key'] in ('ESM3_small_open', 'FINAL_p1'):
            rows_id.append(r'\midrule')
        cells = [rec['label']] + [_fmt_s1_cell(rec, ck) for ck in id_cols]
        rows_id.append(' & '.join(cells) + r' \\')

    tex_id = render_table(
        caption_title='Summary of ESM-MSR Ablations and Variations: In-Distribution Proteolysis Stability Benchmarks',
        caption_body=(
            r"Spearman's $\rho$ (mean $\pm$ SD across 3 independent training seeds) on proteolysis stability benchmarks "
            r"under the unified deployed readout matching Supplementary Table~\ref{tab:si_ablations_ood} "
            r"(WT-View on single mutants and single-mutant benchmarks [MegaScale Singles, MGnify, Rocklin]; Dual-View on double mutants [MegaScale Doubles, Beyond $\rho$, Cell mag.]; "
            r"WT-View on singles + Dual-View on doubles for MegaScale Overall). "
            r"Top rows prefixed with ESM-MSR use the exact same weights as the deployed reference (\textbf{ESM-MSR (Dual-view multis, WT singles)}), "
            r"followed by zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and retrained ablations on the Homology-Restricted MegaScale split. "
            r"Tobit-trained arms apply the Clark observation link using each arm's trained floor parameters "
            r"(default $\mu_f=-0.14, \sigma_f=0.50$; $(-1.0, 1.0)$ for Tobit floor $(-1, 1)$; $(0.0, 0.5)$ for Tobit floor $(0, 0.5)$ and Combined ablations), "
            r"whereas non-Tobit arms (MSE, no range and Naive) and ESM-MSR (unlinked) remain unlinked. "
            r"ESM-MSR (unlinked) reports all statistics without the observation link (per-domain MegaScale $\rho$ is identical to the reference up to monotonicity, "
            r"whereas epistasis metrics and pooled cross-scaffold MGnify/Rocklin $\rho$ differ markedly). "
            r"ESM-MSR ($\sigma=0$) evaluates the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, learned calibration heads active, unmasked, Tobit-linked); "
            r"ESM-MSR (Dual View always) applies the Dual-View readout to every mutation including singles; ESM-MSR (WT-view only) and ESM-MSR (MT-view only) evaluate each adapter alone; "
            r"ESM-MSR (context control) replaces the MT adapter with the WT adapter on reverse multi-mutant passes; ESM-MSR (indep.\ mask., eval only) evaluates the reference checkpoint with independent masking. "
            r"MegaScale test columns report per-domain mean $\rho$ (Overall and Singles: 33 domains; Doubles: 13 domains) and epistasis metrics "
            r"(Beyond $\rho$: Spearman above global saturation curve; Cell mag.: pooled NaN-aware double-centered residual correlation). "
            r"MGnify and Rocklin columns report pooled $\rho$ strictly on the 4-part homology-held-out sets defined against Homology-Restricted MegaScale train "
            r"(MGnify: 612,406 variants across 140,694 scaffolds; Rocklin de novo designs: 109,581 variants across 623 scaffolds). "
            r"Highest performing 3-seed Homology-Restricted models in each column are indicated in bold; the reference is also bolded if its mean $\pm$ SD range overlaps the highest average performance. "
            r"Missing/pending evaluations are highlighted as \textcolor{red!70!black}{\textit{[pending]}}; partial seed averages are flagged with orange superscripts "
            r"(e.g., \textsuperscript{\textcolor{orange!80!black}{\textbf{2/3}}}) and excluded from bolding; --- indicates structurally not applicable. "
            r"$^\dagger$Trained on the full MegaScale split (\texttt{mega\_splits}): evaluated on its own 28-domain test split (18,574 doubles) for MegaScale columns, "
            r"and on the exact same Homology-Restricted held-out slice for MGnify and Rocklin (where additional training domains may introduce homology overlap); excluded from bolding in all columns."
        ),
        label='tab:si_ablations_in_distribution',
        col_spec='l' + 'c' * len(id_cols),
        header_lines=[
            r'{} & \multicolumn{5}{c}{MegaScale test} & \multicolumn{2}{c}{Held-out Proteolysis} \\',
            r'\cmidrule(lr){2-6} \cmidrule(lr){7-8}',
            r'ID & Overall & Singles & Doubles & Beyond $\rho$ & Cell mag. & MGnify & Rocklin \\',
        ],
        body_rows=rows_id,
    )
    p1a = write_tex('table_S1a_ablations_in_distribution.tex', tex_id)

    rows_ood = []
    for rec in records:
        if rec['key'] == 'FINAL_p0_unlinked':
            continue
        if rec['key'] in ('ESM3_small_open', 'FINAL_p1'):
            rows_ood.append(r'\midrule')
        cells = [rec['label']] + [_fmt_s1_cell(rec, ck) for ck in ood_cols]
        rows_ood.append(' & '.join(cells) + r' \\')

    tex_ood = render_table(
        caption_title='Summary of ESM-MSR Ablations and Variations: Out-of-Distribution Benchmarks',
        caption_body=(
            r"Spearman's $\rho$ (mean $\pm$ SD across 3 independent training seeds) on out-of-distribution benchmarks "
            r"under the unified deployed readout matching Supplementary Table~\ref{tab:si_ablations_in_distribution} "
            r"(WT-View on single-mutant thermostability sets, Domainome, and ProteinGym; Dual-View on PTMUL; except ESM-MSR [Dual View always], ESM-MSR [WT-view only], ESM-MSR [MT-view only], and ESM-MSR [context control]). "
            r"Rows match Supplementary Table~\ref{tab:si_ablations_in_distribution} (omitting ESM-MSR [unlinked], as the proteolysis observation link does not apply to OOD benchmarks without $\Delta G_{\mathrm{wt}}$): "
            r"top rows prefixed with ESM-MSR share the exact weights of \textbf{ESM-MSR (Dual-view multis, WT singles)}, "
            r"followed by zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking) and retrained ablations on the Homology-Restricted MegaScale split. "
            r"ESM-MSR ($\sigma=0$) evaluates the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, learned calibration heads active, unmasked), distinct from zero-shot ESM3-small-open. "
            r"Thermostability columns match the 8 main-text benchmarks: Singles (7) averages pooled $\rho$ across Ssym, S461, K2369, S783, S2648, Q3421, and S8754; "
            r"PTMUL reports pooled $\rho$ on the multi-mutant thermostability set ($n=914$). "
            r"Held-out DMS columns strictly use the 4-part homology-held-out sets defined against Homology-Restricted MegaScale train: Domainome reports mean per-domain $\rho$ across 436 held-out domains ($n=451{,}569$) "
            r"and ProteinGym reports equal-category-weighted macro-average $\rho$ across 176 held-out assays (WT-View except ESM-MSR [Dual View always], ESM-MSR [MT-view only], ESM-MSR [$\sigma=0$], and ESM3-small-open). "
            r"Highest performing 3-seed Homology-Restricted models in each column are indicated in bold; the reference is also bolded if its mean $\pm$ SD range overlaps the highest average performance. "
            r"Missing/pending evaluations are highlighted as \textcolor{red!70!black}{\textit{[pending]}}; partial seed averages are flagged with orange superscripts and excluded from bolding; --- indicates structurally not applicable. "
            r"$^\dagger$Trained on the full MegaScale split (\texttt{mega\_splits}) and evaluated on the identical OOD sets; excluded from bolding in all columns."
        ),
        label='tab:si_ablations_ood',
        col_spec='l' + 'c' * len(ood_cols),
        header_lines=[
            r'{} & \multicolumn{2}{c}{Thermostability} & \multicolumn{2}{c}{Held-out DMS} \\',
            r'\cmidrule(lr){2-3} \cmidrule(lr){4-5}',
            r'ID & Singles (7) & PTMUL & Domainome & ProteinGym \\',
        ],
        body_rows=rows_ood,
    )
    p1b = write_tex('table_S1b_ablations_ood.tex', tex_ood)
    return [p1a, p1b]


# --------------------------------------------------------------------------------------
# PART 2: MAIN-MODEL COMPREHENSIVE TABLES (wt-dddg-scatters CSVs + _extra_models_pvalues.csv)
# --------------------------------------------------------------------------------------
def _load_extra_df() -> pd.DataFrame:
    if EXTRA_CSV.exists():
        return pd.read_csv(EXTRA_CSV)
    return pd.DataFrame()


def _load_tobit_df() -> pd.DataFrame:
    if TOBIT_CSV.exists():
        return pd.read_csv(TOBIT_CSV)
    return pd.DataFrame()


_SI_OVERRIDE_MODELS = {
    'ESM-MSR Dual-View (incl. singles)',
    'ESM-MSR (WT-view only)',
    'ESM-MSR ctx ctrl',
    'ESM-MSR σ=0.5',
    'ESM-MSR σ=0',
    'ESM-MSR σ=0 WT-view',
    'ESM3-small-open',
    'ESM3-small-open WT-view',
    'ESM3-small',
    'ESM3-medium',
    'ESM3-large',
}


def _apply_tobit_overrides(
    panel: dict[str, dict],
    msr_name: str,
    tobit_df: pd.DataFrame | None,
    section: str,
    benchmark: str,
    subset: str,
    primary_val_is_rmse: bool = False,
    dataset_key: str | None = None,
    multi: bool = False,
) -> None:
    """Apply Tobit-linked ESM-MSR stats, updated p-values, full ESM-MSR (unlinked) stats,
    and SI ESM3 family rows (literal ESM-MSR sigma=0, true-ZS indep ESM3-small-open, ESM3-small/medium/large)."""
    if tobit_df is None or len(tobit_df) == 0:
        return
    sub = tobit_df[(tobit_df['section'] == section) & (tobit_df['benchmark'] == benchmark) & (tobit_df['subset'] == subset)]
    if len(sub) == 0:
        return
    for _, r in sub.iterrows():
        m = str(r['model'])
        is_un = bool(r.get('is_unlinked', False))
        v_val = float(r['value']) if pd.notna(r.get('value')) else np.nan
        v_r = float(r['pearson_r']) if pd.notna(r.get('pearson_r')) else np.nan
        v_rm = float(r['rmse']) if pd.notna(r.get('rmse')) else np.nan
        v_p = float(r['p_one_sided']) if pd.notna(r.get('p_one_sided')) else np.nan
        v_B = int(r['B']) if pd.notna(r.get('B')) else B_REPORTED

        if is_un or m == 'ESM-MSR (unlinked)':
            prev = panel.get('ESM-MSR (unlinked)', {})
            if dataset_key is not None:
                un_note, un_ov = HOM.note_and_overlap('ESM-MSR (unlinked)', dataset_key, multi=multi)
            else:
                ref_d = panel.get(msr_name, {})
                un_note, un_ov = ref_d.get('hom_note', '---'), ref_d.get('overlap', False)
            panel['ESM-MSR (unlinked)'] = {
                'val': v_val if math.isfinite(v_val) else prev.get('val', np.nan),
                'spearman': np.nan if primary_val_is_rmse else (v_val if math.isfinite(v_val) else prev.get('spearman', np.nan)),
                'pearson': v_r if math.isfinite(v_r) else prev.get('pearson', np.nan),
                'rmse': v_rm if math.isfinite(v_rm) else prev.get('rmse', np.nan),
                'p': v_p if math.isfinite(v_p) else prev.get('p', np.nan),
                'B': v_B,
                'overlap': un_ov,
                'internal': True,
                'hom_note': un_note,
            }
            continue

        target_key = msr_name if m == 'ESM-MSR' else m
        if target_key not in panel:
            if target_key in _SI_OVERRIDE_MODELS:
                if dataset_key is not None:
                    note, ov_h = HOM.note_and_overlap(target_key, dataset_key, multi=multi)
                else:
                    ref_d = panel.get(msr_name, {})
                    note, ov_h = ref_d.get('hom_note', '---'), ref_d.get('overlap', False)
                panel[target_key] = {
                    'val': v_val,
                    'spearman': np.nan if primary_val_is_rmse else v_val,
                    'pearson': v_r,
                    'rmse': v_rm,
                    'p': v_p,
                    'B': v_B,
                    'overlap': ov_h,
                    'internal': _is_internal_model(target_key),
                    'hom_note': note,
                }
            continue
        d = panel[target_key]
        if target_key == msr_name or target_key in _SI_OVERRIDE_MODELS:
            if math.isfinite(v_val):
                d['val'] = v_val
                if not primary_val_is_rmse:
                    d['spearman'] = v_val
            if math.isfinite(v_r):
                d['pearson'] = v_r
            if math.isfinite(v_rm):
                d['rmse'] = v_rm
            if target_key != msr_name and math.isfinite(v_p):
                d['p'] = v_p
                d['B'] = v_B
        else:
            if math.isfinite(v_p):
                d['p'] = v_p
                d['B'] = v_B


def _extract_model_panel(
    df: pd.DataFrame,
    benchmark: str,
    metric: str,
    resampling_unit: str | None = None,
    primary_val_is_rmse: bool = False,
    dataset_key: str | None = None,
    multi: bool = False,
    extra_df: pd.DataFrame | None = None,
    extra_section: str | None = None,
) -> tuple[dict[str, dict], str, int, int, int]:
    """Extract {model: {val, spearman, pearson, rmse, p, B, overlap, internal, hom_note, n_units, n_variants}}."""
    sub = df[(df['test_type'] == 'pairwise') & (df['benchmark'] == benchmark) & (df['subset_or_metric'] == metric)]
    if resampling_unit is not None:
        sub = sub[sub['resampling_unit'] == resampling_unit]
    if len(sub) == 0:
        raise ValueError(f'No rows for {benchmark} / {metric} / {resampling_unit}')
    r0 = sub.iloc[0]
    msr_name = str(r0['msr_model'])
    B = int(r0['B']) if pd.notna(r0.get('B')) else 10000
    n_units = int(r0['n_units']) if pd.notna(r0.get('n_units')) else 0
    n_var = int(round(float(r0['n_variants']))) if pd.notna(r0.get('n_variants')) else 0
    ds_key = dataset_key or benchmark

    out: dict[str, dict] = {}
    msr_note, msr_ov = HOM.note_and_overlap(msr_name, ds_key, multi=multi)
    out[msr_name] = {
        'val': float(r0['value_msr']) if pd.notna(r0.get('value_msr')) else np.nan,
        'spearman': float(r0['spearman_rho_msr']) if 'spearman_rho_msr' in sub.columns and pd.notna(r0.get('spearman_rho_msr')) else (
            np.nan if primary_val_is_rmse else (float(r0['value_msr']) if pd.notna(r0.get('value_msr')) else np.nan)
        ),
        'pearson': float(r0['pearson_r_msr']) if 'pearson_r_msr' in sub.columns and pd.notna(r0.get('pearson_r_msr')) else np.nan,
        'rmse': float(r0['value_msr']) if primary_val_is_rmse else (
            float(r0['rmse_msr']) if 'rmse_msr' in sub.columns and pd.notna(r0.get('rmse_msr')) else np.nan
        ),
        'p': np.nan,
        'B': B,
        'overlap': msr_ov,
        'internal': False,
        'hom_note': msr_note,
        'n_units': n_units,
        'n_variants': n_var,
    }
    _COMP_CANON = {
        'Mutate Everything Stage 2': 'MutateEverything Stage 2',
        'Mutate Everything Stage 1': 'MutateEverything Stage 1',
        'Mutate Everything': 'MutateEverything',
        'ProteinMPNN One-shot': 'ProteinMPNN',
        'ESM3-small-open Masked singles': 'ESM3-small-open',
        'ProSST WT-view': 'ProSST',
    }
    for _, row in sub.iterrows():
        comp = _COMP_CANON.get(str(row['comparator']), str(row['comparator']))
        if ds_key != 'tsuboyama_mega_test' and 'spurs' in comp.lower() and 'pub' in comp.lower():
            continue
        note, ov_hom = HOM.note_and_overlap(comp, ds_key, multi=multi)
        ov_csv = bool(row['excluded_training_overlap']) if 'excluded_training_overlap' in sub.columns and pd.notna(row.get('excluded_training_overlap')) else False
        iv_csv = bool(row['internal_control_or_variant']) if 'internal_control_or_variant' in sub.columns and pd.notna(row.get('internal_control_or_variant')) else False
        iv = iv_csv or _is_internal_model(comp)
        out[comp] = {
            'val': float(row['value_comparator']) if pd.notna(row.get('value_comparator')) else np.nan,
            'spearman': float(row['spearman_rho_comparator']) if 'spearman_rho_comparator' in sub.columns and pd.notna(row.get('spearman_rho_comparator')) else (
                np.nan if primary_val_is_rmse else (float(row['value_comparator']) if pd.notna(row.get('value_comparator')) else np.nan)
            ),
            'pearson': float(row['pearson_r_comparator']) if 'pearson_r_comparator' in sub.columns and pd.notna(row.get('pearson_r_comparator')) else np.nan,
            'rmse': float(row['value_comparator']) if primary_val_is_rmse else (
                float(row['rmse_comparator']) if 'rmse_comparator' in sub.columns and pd.notna(row.get('rmse_comparator')) else np.nan
            ),
            'p': float(row['p_one_sided_uncorrected']) if pd.notna(row.get('p_one_sided_uncorrected')) else np.nan,
            'B': int(row['B']) if pd.notna(row.get('B')) else B,
            'overlap': ov_csv or ov_hom,
            'internal': iv,
            'hom_note': note,
            'n_units': int(row['n_units']) if pd.notna(row.get('n_units')) else n_units,
            'n_variants': int(round(float(row['n_variants']))) if pd.notna(row.get('n_variants')) else n_var,
        }

    # Merge additional models from _extra_models_pvalues.csv.
    # Allow overwriting legacy ESM3-small-open / ESM-MSR internal variants AND corrected thermostability rows
    # (Rosetta task.uid join fix on S783/S2648/S8754, GeoDDG CA-only coverage on S8754, ME synonymous fix on Q3421).
    _overwrite_models = _SI_OVERRIDE_MODELS | {'ESM-MSR (unlinked)'}
    if extra_section == 'thermostability':
        _overwrite_models = _overwrite_models | {'Rosetta', 'GeoDDG-3D', 'MutateEverything'}
    if extra_df is not None and len(extra_df) > 0 and extra_section is not None:
        esub = extra_df[(extra_df['section'] == extra_section) & (extra_df['benchmark'] == benchmark) & (extra_df['subset'] == metric)]
        if extra_section == 'screening_s6b_extra' and 'ESM3-small-open' in set(esub['model'].astype(str)):
            out.pop('ESM3-small-open WT-view', None)
        for _, er in esub.iterrows():
            m = str(er['model'])
            if ds_key != 'tsuboyama_mega_test' and 'spurs' in m.lower() and 'pub' in m.lower():
                continue
            if m in out and m not in _overwrite_models:
                continue
            note, ov_hom = HOM.note_and_overlap(m, ds_key, multi=multi)
            out[m] = {
                'val': float(er['value']) if pd.notna(er.get('value')) else np.nan,
                'spearman': np.nan if primary_val_is_rmse else (float(er['value']) if pd.notna(er.get('value')) else np.nan),
                'pearson': float(er['pearson_r']) if pd.notna(er.get('pearson_r')) else np.nan,
                'rmse': float(er['rmse']) if pd.notna(er.get('rmse')) else np.nan,
                'p': float(er['p_one_sided']) if pd.notna(er.get('p_one_sided')) else np.nan,
                'B': int(er['B']) if pd.notna(er.get('B')) else B,
                'overlap': ov_hom,
                'internal': _is_internal_model(m),
                'hom_note': note,
                'n_units': int(er['n_units']) if pd.notna(er.get('n_units')) else n_units,
                'n_variants': int(round(float(er['n_variants']))) if pd.notna(er.get('n_variants')) else n_var,
            }
    return out, msr_name, n_units, n_var, B


def _best_clean_set(panel: dict[str, dict], field: str, higher_is_better: bool = True, exclude_internal: bool = True) -> set[str]:
    vals = []
    for m, d in panel.items():
        if d.get('overlap'):
            continue
        if exclude_internal and d.get('internal'):
            continue
        v = d.get(field, np.nan)
        if v is not None and math.isfinite(v):
            vals.append((v, m))
    if not vals:
        return set()
    best = max(v for v, _ in vals) if higher_is_better else min(v for v, _ in vals)
    return {m for v, m in vals if round(v, 3) == round(best, 3)}


def build_table_s2a_megascale_overall(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> Path:
    df = pd.read_csv(MAIN_PVAL / 'figure1b_megascale_stab_destab_pvalues.csv')
    specs = [
        ('MegaScale_capped_test', 'per_domain_mean_spearman_overall', r'Overall ($n$=48,740)'),
        ('MegaScale_capped_test', 'per_domain_mean_spearman_stabilizing', r'Stabilizing ($\Delta\Delta G>0$, $n$=7,417)'),
        ('MegaScale_capped_test', 'per_domain_mean_spearman_destabilizing', r'Destabilizing ($\Delta\Delta G\le 0$, $n$=41,323)'),
    ]
    panels, all_models, msr_name = [], set(), None
    for bm, met, title in specs:
        pan, msr, _, _, B = _extract_model_panel(
            df, bm, met, dataset_key='tsu_capped_test', extra_df=extra_df, extra_section='megascale_s2a'
        )
        _apply_tobit_overrides(pan, msr, tobit_df, 'megascale_s2a', bm, met, dataset_key='tsu_capped_test', multi=False)
        msr_name = msr
        panels.append((title, pan, B))
        all_models.update(pan.keys())
    models = sort_models(list(all_models), msr_first=msr_name)

    header_lines = [
        '{} & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{t}}}' for t, _, _ in panels) + r' & {} \\',
        r'\cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13}',
        'ID & ' + ' & '.join([r'$\rho$ & $r$ & RMSE & $p$'] * len(panels)) + r' & Homology / Overlap \\',
    ]
    bests = [
        (_best_clean_set(p, 'val', True), _best_clean_set(p, 'pearson', True), _best_clean_set(p, 'rmse', False))
        for _, p, _ in panels
    ]
    body_rows = []
    for m in models:
        note, ov = HOM.note_and_overlap(m, 'tsu_capped_test', multi=False)
        cells = [clean_model_display(m, overlap=ov)]
        for (_, pan, B), (b_rho, b_r, b_rm) in zip(panels, bests):
            d = pan.get(m)
            if not d:
                cells += ['---', '---', '---', '---']
            else:
                cells.append(fmt_num(d['val'], 3, bold=(m in b_rho)))
                cells.append(fmt_num(d['pearson'], 3, bold=(m in b_r)))
                cells.append(fmt_num(d['rmse'], 3, bold=(m in b_rm)))
                cells.append('---' if m == msr_name else fmt_p(d['p'], d.get('B', B)))
        cells.append(note)
        body_rows.append(' & '.join(cells) + r' \\')

    tex = render_table(
        caption_title='All-Model Comparison on Homology-Restricted MegaScale Test Set (Overall, Stabilizing, and Destabilizing Variants)',
        caption_body=(
            r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 33 held-out MegaScale test domains "
            r"for all models with available predictions (3-seed mean for retrained models). "
            r"ESM-MSR (including $\sigma=0.5$ and $\sigma=0$) uses the Tobit observation link $h(\Delta G_{\mathrm{wt}} + \widehat{\Delta\Delta G}) - \Delta G_{\mathrm{wt}}$; "
            r"ESM-MSR (unlinked) reports all statistics ($\rho$, $r$, RMSE, and paired $p$) directly on raw latent predictions without the observation link (excluded from bolding). "
            r"ESM-MSR ($\sigma=0$) evaluates the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, learned calibration heads active, unmasked, Tobit-linked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired domain-cluster $\times$ seed bootstrap ($B=10{,}000$; uncorrected). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_megascale_overall',
        col_spec='l' + 'c' * (4 * len(panels)) + 'l',
        header_lines=header_lines,
        body_rows=body_rows,
    )
    return write_tex('table_S2a_megascale_overall_stab_destab.tex', tex)


def build_table_s2b_megascale_doubles(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> Path:
    p_dbl = MAIN_PVAL / 'figure1d_doubles_add_vs_epi_pvalues.csv'
    df = pd.read_csv(p_dbl if p_dbl.exists() else MAIN_PVAL / 'figure1c_doubles_add_vs_epi_pvalues.csv')
    specs = [
        ('MegaScale_capped_test_doubles', 'per_domain_mean_spearman_epistatic', r'Epistatic Readout ($n$=13,319)'),
        ('MegaScale_capped_test_doubles', 'per_domain_mean_spearman_additive', r'Additive Readout ($n$=13,319)'),
    ]
    panels, all_models, msr_name = [], set(), None
    for bm, met, title in specs:
        pan, msr, _, _, B = _extract_model_panel(
            df, bm, met, dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='megascale_s2b'
        )
        _apply_tobit_overrides(pan, msr, tobit_df, 'megascale_s2b', bm, met, dataset_key='tsu_capped_test', multi=True)
        msr_name = msr
        panels.append((title, pan, B))
        all_models.update(pan.keys())
    models = sort_models(list(all_models), msr_first=msr_name)

    bests = [
        (_best_clean_set(p, 'val', True), _best_clean_set(p, 'pearson', True), _best_clean_set(p, 'rmse', False))
        for _, p, _ in panels
    ]
    body_rows = []
    for m in models:
        note, ov = HOM.note_and_overlap(m, 'tsu_capped_test', multi=True)
        cells = [clean_model_display(m, overlap=ov)]
        for (_, pan, B), (b_rho, b_r, b_rm) in zip(panels, bests):
            d = pan.get(m)
            if not d:
                cells += ['---'] * 4
            else:
                cells.append(fmt_num(d['val'], 3, bold=(m in b_rho)))
                cells.append(fmt_num(d['pearson'], 3, bold=(m in b_r)))
                cells.append(fmt_num(d['rmse'], 3, bold=(m in b_rm)))
                cells.append('---' if m == msr_name else fmt_p(d['p'], d.get('B', B)))
        cells.append(note)
        body_rows.append(' & '.join(cells) + r' \\')

    tex = render_table(
        caption_title='All-Model Comparison on Homology-Restricted MegaScale Test Double Mutants (Epistatic vs. Additive Readout)',
        caption_body=(
            r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 13 held-out MegaScale double-mutant domains "
            r"($n=13{,}319$ double mutants; 3-seed mean for retrained models). "
            r"ESM-MSR (including $\sigma=0.5$ and $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports all statistics ($\rho$, $r$, RMSE, and paired $p$) on raw latent predictions without the observation link. "
            r"ESM-MSR ($\sigma=0$) is the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked, Tobit-linked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ within each readout via paired domain-cluster $\times$ seed bootstrap "
            r"($B=10{,}000$; uncorrected). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_megascale_doubles',
        col_spec='l' + 'c' * (4 * len(panels)) + 'l',
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{t}}}' for t, _, _ in panels) + r' & {} \\',
            r'\cmidrule(lr){2-5} \cmidrule(lr){6-9}',
            'ID & ' + ' & '.join([r'$\rho$ & $r$ & RMSE & $p$'] * len(panels)) + r' & Homology / Overlap \\',
        ],
        body_rows=body_rows,
    )
    return write_tex('table_S2b_megascale_doubles.tex', tex)


def build_table_s2c_megasplits(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> Path:
    df_a = pd.read_csv(SUPP_PVAL / '_mega_splits_fig1a_stab_destab_pvalues.csv')
    df_b = pd.read_csv(SUPP_PVAL / '_mega_splits_fig1b_doubles_pvalues.csv')

    specs_a = [
        ('MegaScale_mega_splits_test', 'per_domain_mean_spearman_overall', r'Overall ($n$=49,048)'),
        ('MegaScale_mega_splits_test', 'per_domain_mean_spearman_stabilizing', r'Stabilizing ($n$=8,791)'),
        ('MegaScale_mega_splits_test', 'per_domain_mean_spearman_destabilizing', r'Destabilizing ($n$=40,257)'),
    ]
    panels_a, models_a, msr_a = [], set(), None
    for bm, met, title in specs_a:
        pan, msr, _, _, B = _extract_model_panel(
            df_a, bm, met, dataset_key='tsuboyama_mega_test', extra_df=extra_df, extra_section='megascale_s2c'
        )
        _apply_tobit_overrides(pan, msr, tobit_df, 'megascale_s2c', bm, met, dataset_key='tsuboyama_mega_test', multi=False)
        msr_a = msr
        panels_a.append((title, pan, B))
        models_a.update(pan.keys())
    models_a = sort_models(list(models_a), msr_first=msr_a)
    bests_a = [(_best_clean_set(p, 'val', True), _best_clean_set(p, 'pearson', True), _best_clean_set(p, 'rmse', False)) for _, p, _ in panels_a]
    rows_a = []
    for m in models_a:
        cells = [clean_model_display(m, overlap=False)]
        for (_, pan, B), (b_rho, b_r, b_rm) in zip(panels_a, bests_a):
            d = pan.get(m)
            cells += ['---'] * 4 if not d else [
                fmt_num(d['val'], 3, bold=(m in b_rho)),
                fmt_num(d['pearson'], 3, bold=(m in b_r)),
                fmt_num(d['rmse'], 3, bold=(m in b_rm)),
                '---' if m == msr_a else fmt_p(d['p'], d.get('B', B)),
            ]
        rows_a.append(' & '.join(cells) + r' \\')

    tex_a = render_table(
        caption_title='All-Model Comparison on Full MegaScale Split Test Set: Overall, Stabilizing, and Destabilizing Variants',
        caption_body=(
            r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 28 test domains of the full MegaScale split (\texttt{mega\_splits}; "
            r"16/28 test domains have sequence/structural homology to train/val). "
            r"ESM-MSR (including $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports all statistics ($\rho$, $r$, RMSE, and paired $p$) on raw latent predictions without the observation link. "
            r"ESM-MSR ($\sigma=0$) is the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked, Tobit-linked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired domain-cluster $\times$ seed bootstrap ($B=10{,}000$; uncorrected). "
            r"All supervised models are trained on \texttt{mega\_splits}; published SPURS and ThermoMPNN checkpoints (verified identical split by MD5) appear consecutively after their retrained counterparts."
        ),
        label='tab:si_megasplits_overall',
        col_spec='l' + 'c' * 12,
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{t}}}' for t, _, _ in panels_a) + r' \\',
            r'\cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13}',
            'ID & ' + ' & '.join([r'$\rho$ & $r$ & RMSE & $p$'] * 3) + r' \\',
        ],
        body_rows=rows_a,
    )

    specs_b = [
        ('MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_epistatic', r'Epistatic Readout ($n$=18,574)'),
        ('MegaScale_mega_splits_test_doubles', 'per_domain_mean_spearman_additive', r'Additive Readout ($n$=18,574)'),
    ]
    panels_b, models_b, msr_b = [], set(), None
    for bm, met, title in specs_b:
        pan, msr, _, _, B = _extract_model_panel(
            df_b, bm, met, dataset_key='tsuboyama_mega_test', multi=True, extra_df=extra_df, extra_section='megascale_s2c'
        )
        _apply_tobit_overrides(pan, msr, tobit_df, 'megascale_s2c', bm, met, dataset_key='tsuboyama_mega_test', multi=True)
        msr_b = msr
        panels_b.append((title, pan, B))
        models_b.update(pan.keys())
    models_b = sort_models(list(models_b), msr_first=msr_b)
    bests_b = [(_best_clean_set(p, 'val', True), _best_clean_set(p, 'pearson', True), _best_clean_set(p, 'rmse', False)) for _, p, _ in panels_b]
    rows_b = []
    for m in models_b:
        cells = [clean_model_display(m, overlap=False)]
        for (_, pan, B), (b_rho, b_r, b_rm) in zip(panels_b, bests_b):
            d = pan.get(m)
            cells += ['---'] * 4 if not d else [
                fmt_num(d['val'], 3, bold=(m in b_rho)),
                fmt_num(d['pearson'], 3, bold=(m in b_r)),
                fmt_num(d['rmse'], 3, bold=(m in b_rm)),
                '---' if m == msr_b else fmt_p(d['p'], d.get('B', B)),
            ]
        rows_b.append(' & '.join(cells) + r' \\')

    tex_b = render_table(
        caption_title='All-Model Comparison on Full MegaScale Split Test Set: Double Mutants (Epistatic vs. Additive Readout)',
        caption_body=(
            r"Mean per-domain Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) across the 20 double-mutant test domains of \texttt{mega\_splits} ($n=18{,}574$ doubles). "
            r"ESM-MSR (including $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports all statistics ($\rho$, $r$, RMSE, and paired $p$) on raw latent predictions without the observation link. "
            r"ESM-MSR ($\sigma=0$) is the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked, Tobit-linked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired domain-cluster $\times$ seed bootstrap ($B=10{,}000$; uncorrected). "
            r"All supervised models are trained on \texttt{mega\_splits}; published SPURS and ThermoMPNN checkpoints (verified identical split by MD5) appear consecutively after their retrained counterparts."
        ),
        label='tab:si_megasplits_doubles',
        col_spec='l' + 'c' * 8,
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{t}}}' for t, _, _ in panels_b) + r' \\',
            r'\cmidrule(lr){2-5} \cmidrule(lr){6-9}',
            'ID & ' + ' & '.join([r'$\rho$ & $r$ & RMSE & $p$'] * 2) + r' \\',
        ],
        body_rows=rows_b,
    )
    return write_tex('table_S2c_megascale_megasplits.tex', tex_a + '\n' + tex_b)


def build_table_s2d_backbone_origin(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> Path:
    df = pd.read_csv(SUPP_PVAL / '_backbone_and_origin_pvalues.csv')
    specs = [
        ('MegaScale_capped_test_backbone', 'per_code_mean_spearman_native', 'Native Backbone'),
        ('MegaScale_capped_test_backbone', 'per_code_mean_spearman_destabilized', 'Destabilized Backbone'),
        ('MegaScale_capped_test_origin', 'per_group_mean_spearman_natural', 'Natural Domains'),
        ('MegaScale_capped_test_origin', 'per_group_mean_spearman_synthetic', 'Synthetic Domains'),
    ]
    panels, all_models, msr_name = [], set(), None
    for bm, met, title in specs:
        pan, msr, _, n_v, B = _extract_model_panel(
            df, bm, met, dataset_key='tsu_capped_test', extra_df=extra_df, extra_section='megascale_s2d'
        )
        _apply_tobit_overrides(pan, msr, tobit_df, 'megascale_s2d', bm, met, dataset_key='tsu_capped_test', multi=False)
        msr_name = msr
        panels.append((f'{title} ($n$={n_v:,})', pan, B))
        all_models.update(pan.keys())
    models = sort_models(list(all_models), msr_first=msr_name)
    bests = [(_best_clean_set(p, 'val', True), _best_clean_set(p, 'pearson', True), _best_clean_set(p, 'rmse', False)) for _, p, _ in panels]

    body_rows = []
    for m in models:
        note, ov = HOM.note_and_overlap(m, 'tsu_capped_test')
        cells = [clean_model_display(m, overlap=ov)]
        for (_, pan, B), (b_rho, b_r, b_rm) in zip(panels, bests):
            d = pan.get(m)
            cells += ['---'] * 4 if not d else [
                fmt_num(d['val'], 3, bold=(m in b_rho)),
                fmt_num(d['pearson'], 3, bold=(m in b_r)),
                fmt_num(d['rmse'], 3, bold=(m in b_rm)),
                '---' if m == msr_name else fmt_p(d['p'], d.get('B', B)),
            ]
        cells.append(note)
        body_rows.append(' & '.join(cells) + r' \\')

    tex = render_table(
        caption_title='All-Model Comparison on Homology-Restricted MegaScale Test Set Stratified by Backbone Stability and Domain Origin',
        caption_body=(
            r"Mean per-library Spearman's $\rho$, Pearson's $r$, and raw RMSE (kcal/mol) stratified by wild-type backbone type "
            r"(native vs.\ pre-destabilized) and protein origin (natural vs.\ de novo synthetic domains). "
            r"ESM-MSR (including $\sigma=0.5$ and $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports all statistics ($\rho$, $r$, RMSE, and paired $p$) on raw latent predictions without the observation link. "
            r"ESM-MSR ($\sigma=0$) is the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked, Tobit-linked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired cluster $\times$ seed bootstrap ($B=10{,}000$; uncorrected). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_megascale_backbone_origin',
        col_spec='l' + 'c' * 16 + 'l',
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{t}}}' for t, _, _ in panels) + r' & {} \\',
            r'\cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13} \cmidrule(lr){14-17}',
            'ID & ' + ' & '.join([r'$\rho$ & $r$ & RMSE & $p$'] * 4) + r' & Homology / Overlap \\',
        ],
        body_rows=body_rows,
    )
    return write_tex('table_S2d_megascale_backbone_origin.tex', tex)


def build_table_s3_epistasis(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> tuple[Path, Path]:
    df = pd.read_csv(MAIN_PVAL / 'figure2e_epistasis_hierarchy_pvalues.csv')
    specs = [
        ('naive_rho (all_doubles)', r'Raw non-add. $\rho$'),
        ('beyond_rho (all_doubles)', r'Floor-corr. $\rho$'),
        ('pair_rho (all_doubles)', r'Site-pair $\rho$'),
        ('line_rho (all_doubles)', r'Partner $\rho$'),
        ('cell_mag_pooled (all_doubles)', r'Mut. inter. (all)'),
        ('cell_mag_gt0 (dG_add_gt0)', r'Mut. inter. ($\Delta G_{\mathrm{add}}>0$)'),
    ]
    panels, all_models, msr_name = [], set(), None
    for met, title in specs:
        pan, msr, _, _, B = _extract_model_panel(
            df, 'MegaScale_epistasis_5level_hierarchy', met,
            dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='epistasis_s3a'
        )
        _apply_tobit_overrides(pan, msr, tobit_df, 'epistasis_s3a', 'MegaScale_epistasis_5level_hierarchy', met, dataset_key='tsu_capped_test', multi=True)
        msr_name = msr
        panels.append((title, pan, B))
        all_models.update(pan.keys())
    models = sort_models(list(all_models), msr_first=msr_name)

    pan_naive = panels[0][1]
    b_r_naive = _best_clean_set(pan_naive, 'pearson', True)
    b_rm_naive = _best_clean_set(pan_naive, 'rmse', False)
    bests = [_best_clean_set(p, 'val', True) for _, p, _ in panels]

    def _fmt_p_or_nb(d: dict, m_name: str, ref_name: str, B_def: int) -> str:
        if m_name == ref_name:
            return '---'
        pv = d.get('p')
        if pv is None or (isinstance(pv, float) and not math.isfinite(pv)):
            if d.get('val') is not None and math.isfinite(d['val']):
                return r'\textcolor{orange!80!black}{\textit{n.b.}}'
            return '---'
        return fmt_p(pv, d.get('B', B_def))

    rows_3a = []
    for m in models:
        note, ov = HOM.note_and_overlap(m, 'tsu_capped_test', multi=True)
        cells = [clean_model_display(m, overlap=ov)]
        for (_, pan, B), b_set in zip(panels, bests):
            d = pan.get(m)
            if not d:
                cells += ['---', '---']
            else:
                cells.append(fmt_num(d['val'], 3, bold=(m in b_set)))
                cells.append(_fmt_p_or_nb(d, m, msr_name, B))
        dn = pan_naive.get(m, {})
        cells.append(fmt_num(dn.get('pearson'), 3, bold=(m in b_r_naive)))
        cells.append(fmt_num(dn.get('rmse'), 3, bold=(m in b_rm_naive)))
        cells.append(note)
        rows_3a.append(' & '.join(cells) + r' \\')

    B_s3a = panels[0][2]
    tex_3a = render_table(
        caption_title='All-Model Comparison Across the 5-Level Epistasis Hierarchy on Homology-Restricted MegaScale Test Doubles',
        caption_body=(
            r"Evaluation of predicted epistasis ($\widehat{\delta\Delta\Delta G} = \hat{y}_{AB} - \hat{y}_A - \hat{y}_B$) on the 12,455 "
            r"MegaScale test doubles with both constituent singles measured across 13 domains (7,405 doubles with $\Delta G_{\mathrm{add}}>0$). "
            r"Levels follow Fig.~2d--e: raw non-additivity $\rho$, floor-corrected epistasis $\rho$, site-pair $\rho$, partner $\rho$, and mutant interaction $\rho$ (all doubles and unsaturated $\Delta G_{\mathrm{add}}>0$). "
            r"ESM-MSR (including $\sigma=0.5$ and $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports all statistics and paired $p$-values on raw latent predictions without the observation link. "
            r"ESM-MSR ($\sigma=0$) is the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked, Tobit-linked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and zero-shot ESM3-small/medium/large. "
            f"One-sided $p$-values test $H_1\\colon \\text{{ESM-MSR}} > \\text{{model}}$ via paired domain-cluster $\\times$ seed bootstrap ($B={B_s3a:,}$; uncorrected; "
            r"\textcolor{orange!80!black}{\textit{n.b.}} denotes supplementary external comparators with point metrics only, not included in paired bootstrap). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_epistasis_hierarchy',
        col_spec='l' + 'c' * (2 * len(panels) + 2) + 'l',
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t, _, _ in panels) + r' & \multicolumn{2}{c}{All Doubles $\delta\Delta\Delta G$} & {} \\',
            r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-13} \cmidrule(lr){14-15}',
            'ID & ' + ' & '.join([r'Score & $p$'] * len(panels)) + r' & $r$ & RMSE & Homology / Overlap \\',
        ],
        body_rows=rows_3a,
    )
    p3a = write_tex('table_S3a_epistasis_hierarchy.tex', tex_3a)

    df_rm = pd.read_csv(SUPP_PVAL / '_epi_rmse_pvalues.csv')
    df_mc = pd.read_csv(SUPP_PVAL / '_epi_mcc_pvalues.csv')
    p_rm_all, msr_rm, _, _, B_rm = _extract_model_panel(
        df_rm, 'MegaScale_capped_test_epistasis_RMSE', 'all_doubles', primary_val_is_rmse=True,
        dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='epistasis_s3b_rmse'
    )
    _apply_tobit_overrides(p_rm_all, msr_rm, tobit_df, 'epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'all_doubles', primary_val_is_rmse=True, dataset_key='tsu_capped_test', multi=True)
    p_rm_gt0, _, _, _, _ = _extract_model_panel(
        df_rm, 'MegaScale_capped_test_epistasis_RMSE', 'dG_add_gt0', primary_val_is_rmse=True,
        dataset_key='tsu_capped_test', multi=True, extra_df=extra_df, extra_section='epistasis_s3b_rmse'
    )
    _apply_tobit_overrides(p_rm_gt0, msr_rm, tobit_df, 'epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'dG_add_gt0', primary_val_is_rmse=True, dataset_key='tsu_capped_test', multi=True)
    p_mc_raw, msr_mc, _, _, B_mc = _extract_model_panel(
        df_mc, 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', dataset_key='tsu_capped_test', multi=True
    )
    p_mc_sat, _, _, _, _ = _extract_model_panel(
        df_mc, 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', dataset_key='tsu_capped_test', multi=True
    )
    # Harmonize multi-mutant comparator names between RMSE and MCC CSVs so each model appears on one row
    _mc_alias = {'SPURS': 'SPURS-multi', 'MutateEverything': 'MutateEverything Stage 2', 'ThermoMPNN': 'ThermoMPNN-D'}
    for _pan in (p_mc_raw, p_mc_sat):
        for _old, _new in _mc_alias.items():
            if _old in _pan and _new not in _pan:
                _pan[_new] = _pan.pop(_old)
    for _pan in (p_rm_all, p_rm_gt0):
        for _k in list(_pan):
            if _k.startswith('ProteinMPNN ') and 'ProteinMPNN' not in _pan:
                _pan['ProteinMPNN'] = _pan.pop(_k)
    _apply_tobit_overrides(p_mc_raw, msr_mc, tobit_df, 'epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', dataset_key='tsu_capped_test', multi=True)
    _apply_tobit_overrides(p_mc_sat, msr_mc, tobit_df, 'epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', dataset_key='tsu_capped_test', multi=True)

    all_m3b = sort_models(list(set(p_rm_all) | set(p_rm_gt0) | set(p_mc_raw) | set(p_mc_sat)), msr_first=msr_rm)
    b_rm1, b_r1 = _best_clean_set(p_rm_all, 'rmse', False), _best_clean_set(p_rm_all, 'pearson', True)
    b_rm2, b_r2 = _best_clean_set(p_rm_gt0, 'rmse', False), _best_clean_set(p_rm_gt0, 'pearson', True)
    b_m1, b_m2 = _best_clean_set(p_mc_raw, 'val', True), _best_clean_set(p_mc_sat, 'val', True)

    rows_3b = []
    for m in all_m3b:
        note, ov = HOM.note_and_overlap(m, 'tsu_capped_test', multi=True)
        cells = [clean_model_display(m, overlap=ov)]
        for pan, b_r, b_rm in ((p_rm_all, b_r1, b_rm1), (p_rm_gt0, b_r2, b_rm2)):
            d = pan.get(m)
            cells += ['---'] * 3 if not d else [
                fmt_num(d['rmse'], 3, bold=(m in b_rm)),
                fmt_num(d['pearson'], 3, bold=(m in b_r)),
                _fmt_p_or_nb(d, m, msr_rm, B_rm),
            ]
        for pan, b_mc in ((p_mc_raw, b_m1), (p_mc_sat, b_m2)):
            d = pan.get(m)
            cells += [fmt_missing('n.r.'), fmt_missing('n.r.')] if not d else [
                fmt_num(d['val'], 3, bold=(m in b_mc)),
                _fmt_p_or_nb(d, m, msr_mc, B_mc),
            ]
        cells.append(note)
        rows_3b.append(' & '.join(cells) + r' \\')

    tex_3b = render_table(
        caption_title=r'Epistasis $\delta\Delta\Delta G$ Calibration (RMSE, Pearson $r$) and Sign Classification (MCC) on MegaScale Test Doubles',
        caption_body=(
            r"Epistasis calibration RMSE (kcal/mol, lower is better) and Pearson's $r$ on all 12,455 test doubles and 7,405 unsaturated doubles ($\Delta G_{\mathrm{add}}>0$), "
            r"alongside Matthews Correlation Coefficient (MCC) for classifying epistasis sign on raw non-additivity $\delta\Delta\Delta G>0$ and floor-corrected epistasis residuals $r>0$. "
            r"ESM-MSR (including $\sigma=0.5$ and $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports all statistics and paired $p$-values on raw latent predictions without the observation link. "
            r"ESM-MSR ($\sigma=0$) is the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked, Tobit-linked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking, unlinked) and zero-shot ESM3-small/medium/large. "
            f"One-sided $p$-values test ESM-MSR superiority via paired domain-cluster $\\times$ seed bootstrap ($B={B_rm:,}$; uncorrected; "
            r"\textcolor{orange!80!black}{\textit{n.b.}} denotes point-only external models without paired bootstrap; \textcolor{red!70!black}{\textit{[n.r.]}} denotes sign MCC not evaluated for supplementary external comparators). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_epistasis_calibration_mcc',
        col_spec='l' + 'c' * 10 + 'l',
        header_lines=[
            r'{} & \multicolumn{3}{c}{All Doubles ($n$=12,455)} & \multicolumn{3}{c}{$\Delta G_{\mathrm{add}}>0$ ($n$=7,405)} & \multicolumn{2}{c}{Sign MCC (Raw)} & \multicolumn{2}{c}{Sign MCC (Floor-Corr.)} & {} \\',
            r'\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}',
            r'ID & RMSE & $r$ & $p_{\mathrm{RMSE}}$ & RMSE & $r$ & $p_{\mathrm{RMSE}}$ & MCC & $p_{\mathrm{MCC}}$ & MCC & $p_{\mathrm{MCC}}$ & Homology / Overlap \\',
        ],
        body_rows=rows_3b,
    )
    p3b = write_tex('table_S3b_epistasis_calibration_mcc.tex', tex_3b)
    return p3a, p3b


def build_table_s4_thermostability_longtable(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> tuple[Path, Path]:
    """Build ONE massive vertical multi-page longtable stacking ALL 12 external thermostability sets."""
    df_3a = pd.read_csv(MAIN_PVAL / 'figure3a_thermostability_pvalues.csv')

    # Natural alphabetical order across all 12 external thermostability benchmarks,
    # with explicit subset/superset relation notes verified at sequence/variant level.
    dataset_specs = [
        ('K2369', 'k2369', False, True, r'$\subset$ K3822; 91\% in S8754'),
        ('K3822', 'k3822', False, False, r'$\supset$ K2369; 89\% in S8754'),
        ('PTMUL', 'ptmul', True, True, r'$\supset$ PTMUL-D'),
        ('PTMUL-D', 'ptmuld', True, False, r'doubles $\subset$ PTMUL'),
        ('Q3421', 'q3421', False, True, r'98\% in S8754'),
        ('S461', 's461', False, True, r'$\subset$ S669'),
        ('S571', 's571', False, False, ''),
        ('S669', 's669', False, False, r'$\supset$ S461'),
        ('S783', 's783', False, True, r'88\% in S8754'),
        ('S2648', 's2648', False, True, r'$\subset$ S8754'),
        ('S8754', 's8754', False, True, r'$\supset$ S2648, Ssym direct; 88--98\% of K2369, K3822, Q3421, S783'),
        ('Ssym', 'ssym', False, True, r'342 direct/rev.\ pairs; direct $\subset$ S8754'),
    ]

    body_rows: list[str] = []
    for idx_ds, (bm_label, ds_key, is_multi, in_3a, rel_note) in enumerate(dataset_specs):
        esub = extra_df[(extra_df['section'] == 'thermostability') & (extra_df['dataset_key'] == ds_key)]
        if in_3a:
            pm, msr_name, _, n_var, B = _extract_model_panel(
                df_3a, bm_label, 'pooled_spearman_rho', 'mutation_x_seed',
                dataset_key=ds_key, multi=is_multi, extra_df=extra_df, extra_section='thermostability',
            )
            if len(esub) > 0 and pd.notna(esub.iloc[0].get('n_units')):
                n_prot = int(esub.iloc[0]['n_units'])
            else:
                from msr_analysis.data import load_frame as _lf
                n_prot = int(_lf(ds_key).spine['cluster'].nunique())
        else:
            # All 19 models come from _extra_models_pvalues.csv
            if len(esub) == 0:
                continue
            r0 = esub.iloc[0]
            msr_name = 'ESM-MSR'
            B = int(r0['B'])
            n_prot = int(r0['n_units'])
            n_var = int(r0['n_variants'])
            msr_note, msr_ov = HOM.note_and_overlap(msr_name, ds_key, multi=is_multi)
            pm = {
                msr_name: {
                    'val': float(r0['value_msr']),
                    'pearson': float(r0['pearson_r_msr']),
                    'rmse': float(r0['rmse_msr']),
                    'p': np.nan, 'B': B,
                    'overlap': msr_ov, 'internal': False, 'hom_note': msr_note,
                    'n_units': n_prot, 'n_variants': n_var,
                }
            }
            for _, er in esub.iterrows():
                m_k = str(er['model'])
                note, ov_h = HOM.note_and_overlap(m_k, ds_key, multi=is_multi)
                pm[m_k] = {
                    'val': float(er['value']),
                    'pearson': float(er['pearson_r']),
                    'rmse': float(er['rmse']),
                    'p': float(er['p_one_sided']),
                    'B': int(er['B']),
                    'overlap': ov_h,
                    'internal': _is_internal_model(m_k),
                    'hom_note': note,
                    'n_units': int(er['n_units']) if pd.notna(er.get('n_units')) else n_prot,
                    'n_variants': int(round(float(er['n_variants']))) if pd.notna(er.get('n_variants')) else n_var,
                }

        if is_multi:
            _apply_tobit_overrides(pm, msr_name, tobit_df, 'thermostability_ctx', bm_label, 'pooled_spearman_rho', dataset_key=ds_key, multi=True)
        models = sort_models(list(pm.keys()), msr_first=msr_name)
        b_rho = _best_clean_set(pm, 'val', True)
        b_r = _best_clean_set(pm, 'pearson', True)
        b_rm = _best_clean_set(pm, 'rmse', False)

        if idx_ds > 0:
            body_rows.append(r'\midrule')
        tag_type = r'single-mutant $\Delta T_m$ ($^\circ$C)' if ds_key == 's571' else ('multi-mutant' if is_multi else 'single-mutant')
        sec_tag = 'Main-text' if in_3a else 'Additional'
        rel_part = f'; {rel_note}' if rel_note else ''
        body_rows.append(
            f'\\multicolumn{{6}}{{l}}{{\\textbf{{{bm_label}}} ({sec_tag}, {tag_type}{rel_part}; $n={n_var:,}$ variants, {n_prot} protein clusters)}} \\\\*'
        )
        body_rows.append(r'\midrule')
        for m in models:
            d = pm[m]
            rho_s = fmt_num(d['val'], 3, bold=(m in b_rho))
            mv = int(d.get('n_variants', n_var) or n_var)
            if 0 < mv < n_var:
                rho_s = fmt_partial(rho_s, f'{mv}/{n_var}')
            if is_multi:
                if m == msr_name:
                    disp_m = 'ESM-MSR (Dual-view default)' + (r'$^*$' if d['overlap'] else '')
                elif m == 'ESM-MSR (WT-view only)':
                    disp_m = 'ESM-MSR (WT only)' + (r'$^*$' if d['overlap'] else '')
                else:
                    disp_m = clean_model_display(m, overlap=d['overlap'])
            else:
                if m == msr_name:
                    disp_m = 'ESM-MSR (WT-only default)' + (r'$^*$' if d['overlap'] else '')
                elif m == 'ESM-MSR Dual-View (incl. singles)':
                    disp_m = 'ESM-MSR (Dual-view)' + (r'$^*$' if d['overlap'] else '')
                else:
                    disp_m = clean_model_display(m, overlap=d['overlap'])
            cells = [
                disp_m,
                rho_s,
                fmt_num(d['pearson'], 3, bold=(m in b_r)),
                fmt_num(d['rmse'], 3, bold=(m in b_rm)),
                '---' if m == msr_name else fmt_p(d['p'], d.get('B', B)),
                d['hom_note'],
            ]
            body_rows.append(' & '.join(cells) + r' \\')

    tex_s4 = render_longtable(
        caption_title='Comprehensive All-Model Comparison Across All 12 External Thermostability Benchmarks',
        caption_body=(
            r"Vertical breakdown stacking all 12 external thermostability benchmarks in alphabetical order "
            r"(K2369, K3822, PTMUL, PTMUL-D, Q3421, S461, S571, S669, S783, S2648, S8754, Ssym; 8 main-text and 4 additional sets), "
            r"with section headers indicating exact subset/superset relationships ($\subset$/$\supset$) and major compilation overlaps "
            r"(strict curated pairs: K2369 $\subset$ K3822, PTMUL-D $\subset$ PTMUL, S461 $\subset$ S669, S2648 $\subset$ S8754, and Ssym direct $\subset$ S8754). "
            r"Every model with available predictions is shown "
            r"(singles-only heads on single-mutant datasets; multi-mutant heads on PTMUL and PTMUL-D; 3-seed mean for retrained models), "
            r"including literal ESM-MSR ($\sigma=0$; pLDDT$=0$, calibrated, unmasked), distinct zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking), "
            r"and zero-shot ESM3-small/medium/large. "
            r"Columns report pooled Spearman's $\rho$, Pearson's $r$, raw (unrecalibrated) RMSE (kcal/mol, except S571 which measures $\Delta T_m$ in $^\circ$C), one-sided paired bootstrap $p$-values testing "
            r"$H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ under mutation $\times$ seed resampling "
            r"($B=10{,}000$; uncorrected), and per-(dataset, model) homology / training-set overlap notes. "
            r"Partial variant coverage is flagged with orange superscripts: on S8754, both GeoDDG-3D$^*$ (8752/8754) and Rosetta (8751/8754) "
            r"cannot score two C$\alpha$-only crystal residues (\texttt{1GSB} F56S, \texttt{1LZ2} V2A; plus \texttt{4HXJ} A40G absent for Rosetta); "
            r"all other model--dataset pairs have 100\% coverage. "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_thermostability_all',
        col_spec='lccccl',
        header_lines=[
            r'Model & $\rho$ & $r$ & RMSE & $p$ & Homology / Overlap \\',
        ],
        body_rows=body_rows,
        ncols=6,
        fontsize=r'\scriptsize',
    )
    p4_all = write_tex('table_S4_thermostability_all.tex', tex_s4)

    # Keep Table S4c: Calibration RMSE across MegaScale + 8 External & Ssym Direct-Reverse Antisymmetry
    df_rmse = pd.read_csv(SUPP_PVAL / '_thermostability_rmse_pvalues.csv')
    bms_r = [
        ('tsuboyama_capped_test', 'MegaScale', 'tsu_capped_test', False),
        ('ssym', 'Ssym', 'ssym', False),
        ('s461', 'S461', 's461', False),
        ('k2369', 'K2369', 'k2369', False),
        ('s783', 'S783', 's783', False),
        ('s2648', 'S2648', 's2648', False),
        ('q3421', 'Q3421', 'q3421', False),
        ('s8754', 'S8754', 's8754', False),
        ('ptmul', 'PTMUL', 'ptmul', True),
    ]
    panels_raw, all_mr, msr_r = [], set(), None
    for bk, label_b, ds_k, is_m in bms_r:
        prw, msr, _, _, B = _extract_model_panel(
            df_rmse, bk, 'rmse_raw', primary_val_is_rmse=True, dataset_key=ds_k, multi=is_m,
            extra_df=extra_df, extra_section='thermo_rmse_s4c_extra',
        )
        if bk in ('tsuboyama_capped_test', 'ptmul'):
            _apply_tobit_overrides(prw, msr, tobit_df, 'thermo_rmse_s4c', bk, 'rmse_raw', primary_val_is_rmse=True, dataset_key=ds_k, multi=is_m)
        msr_r = msr
        panels_raw.append((label_b, prw, B))
        all_mr.update(prw.keys())
    models_r = sort_models(list(all_mr), msr_first=msr_r)
    bests_l = [_best_clean_set(p, 'rmse', False) for _, p, _ in panels_raw]
    rows_r = []
    for m in models_r:
        cells = [clean_model_display(m)]
        for (_, pan, B), b_set in zip(panels_raw, bests_l):
            d = pan.get(m)
            if not d:
                cells += ['---', '---']
            else:
                sfx = r'$^*$' if d.get('overlap') else ''
                cells.append(fmt_num(d['rmse'], 3, bold=(m in b_set), suffix=sfx))
                cells.append('---' if m == msr_r else fmt_p(d['p'], d.get('B', B)))
        rows_r.append(' & '.join(cells) + r' \\')
    cmids = ' '.join(f'\\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}' for i in range(len(panels_raw)))
    tex_raw = render_table(
        caption_title='Raw Calibration RMSE Comparison Across MegaScale and 8 External Thermostability Benchmarks',
        caption_body=(
            r"Raw (unrecalibrated) RMSE (kcal/mol, lower is better) across Homology-Restricted MegaScale test (33 domains) and 8 external thermostability sets. "
            r"On MegaScale, ESM-MSR (including $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports raw latent RMSE and paired $p$-value on MegaScale "
            r"(external thermostability sets have no cDNA proteolysis $\Delta G_{\mathrm{wt}}$). "
            r"Zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking) and ESM3-small/medium/large report raw log-likelihood-ratio RMSE without calibration. "
            r"One-sided $p$-values test $H_1\colon \text{RMSE}_{\text{ESM-MSR}} < \text{RMSE}_{\text{model}}$ via paired bootstrap "
            r"(domain-cluster $\times$ seed on MegaScale; mutation $\times$ seed on external sets; $B=10{,}000$; uncorrected). "
            r"Lowest clean (non-overlapping) RMSE per column is bolded. $^*$Documented training overlap (see Table~\ref{tab:si_thermostability_all} for full overlap codes)."
        ),
        label='tab:si_thermo_rmse_raw',
        col_spec='l' + 'c' * (2 * len(panels_raw)),
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t, _, _ in panels_raw) + r' \\',
            cmids,
            'ID & ' + ' & '.join([r'RMSE & $p$'] * len(panels_raw)) + r' \\',
        ],
        body_rows=rows_r,
    )

    df_as = pd.read_csv(SUPP_PVAL / '_ssym_antisymmetry_bias_pvalues.csv')
    pan_r_dr, msr_as, _, _, B_as = _extract_model_panel(
        df_as, 'Ssym_342_pairs', 'antisymmetry_r_dir_rev', dataset_key='ssym',
        extra_df=extra_df, extra_section='ssym_s4c_extra',
    )
    pan_bias, _, _, _, _ = _extract_model_panel(
        df_as, 'Ssym_342_pairs', 'abs_bias_delta', dataset_key='ssym',
        extra_df=extra_df, extra_section='ssym_s4c_extra',
    )
    # Zero-shot ESM3-small-open has no separate MT adapter, so Dual-view and WT-view are identical on Ssym;
    # keep one canonical ESM3-small-open row rather than duplicating identical numbers.
    for _pan in (pan_r_dr, pan_bias):
        if 'ESM3-small-open' in _pan and 'ESM3-small-open WT-view' in _pan:
            v1, v2 = _pan['ESM3-small-open'].get('val', np.nan), _pan['ESM3-small-open WT-view'].get('val', np.nan)
            if math.isfinite(v1) and math.isfinite(v2) and abs(v1 - v2) < 1e-6:
                _pan.pop('ESM3-small-open WT-view', None)
    models_as = sort_models(list(set(pan_r_dr) | set(pan_bias)), msr_first=msr_as)
    b_rdr = _best_clean_set(pan_r_dr, 'val', higher_is_better=False)
    b_bias = _best_clean_set(pan_bias, 'val', higher_is_better=False)
    b_pr = _best_clean_set(pan_r_dr, 'pearson', True)
    b_rm = _best_clean_set(pan_r_dr, 'rmse', False)
    rows_as = []
    for m in models_as:
        d1 = pan_r_dr.get(m, {})
        d2 = pan_bias.get(m, {})
        note, ov = HOM.note_and_overlap(m, 'ssym')
        cells = [
            clean_model_display(m, overlap=ov),
            fmt_num(d1.get('val'), 3, bold=(m in b_rdr)),
            '---' if m == msr_as else fmt_p(d1.get('p'), d1.get('B', B_as)),
            fmt_num(d2.get('val'), 3, bold=(m in b_bias)),
            '---' if m == msr_as else fmt_p(d2.get('p'), d2.get('B', B_as)),
            fmt_num(d1.get('pearson'), 3, bold=(m in b_pr)),
            fmt_num(d1.get('rmse'), 3, bold=(m in b_rm)),
            note,
        ]
        rows_as.append(' & '.join(cells) + r' \\')
    tex_as = render_table(
        caption_title='Ssym Direct--Reverse Antisymmetry and Bias Across Models (342 Mutation Pairs)',
        caption_body=(
            r"Direct--reverse Pearson correlation $r_{\mathrm{dir,rev}}$ (ideal $-1.000$), absolute mean antisymmetry bias $|\langle\delta\rangle|$ (kcal/mol, ideal $0.000$), "
            r"pooled Ssym Pearson's $r$, and raw RMSE (kcal/mol) across 342 direct/reverse mutation pairs ($n=684$). "
            r"Includes literal ESM-MSR ($\sigma=0$; Dual-view and WT-view), distinct zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking), "
            r"and zero-shot ESM3-small/medium/large (WT-view; structure-conditioned forward pass per crystal structure). "
            r"One-sided $p$-values test ESM-MSR (Dual-view) superiority via paired mutation-pair $\times$ seed bootstrap ($B=10{,}000$; uncorrected). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_ssym_antisymmetry',
        col_spec='lccccccl',
        header_lines=[
            r'{} & \multicolumn{2}{c}{Antisymmetry ($r_{\mathrm{dir,rev}}$)} & \multicolumn{2}{c}{Abs. Bias ($|\langle\delta\rangle|$)} & \multicolumn{2}{c}{Pooled Ssym} & {} \\',
            r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}',
            r'ID & $r_{\mathrm{dir,rev}}$ & $p$ & $|\langle\delta\rangle|$ & $p$ & $r$ & RMSE & Homology / Overlap \\',
        ],
        body_rows=rows_as,
    )
    p4c = write_tex('table_S4c_thermostability_rmse_and_ssym_antisym.tex', tex_raw + '\n' + tex_as)
    return p4_all, p4c


def build_table_s5_heldout_ood(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> tuple[Path, Path]:
    """Vertical multi-section longtable for all 4 Held-Out OOD benchmarks with ALL models & per-dataset homology notes."""
    df = pd.read_csv(MAIN_PVAL / 'figure3b_heldout_benchmarks_pvalues.csv')
    specs = [
        ('ProteinGym_heldout_176_assays', 'category_weighted_mean_spearman_rho', 'proteingym_heldout', r'ProteinGym (176 held-out DMS assays; $n=2{,}367{,}688$; category-weighted macro average)', False, 176),
        ('Domainome_heldout_436_domains', 'per_domain_mean_spearman_rho', 'domainome_heldout', r'Domainome (436 held-out domains; $n=451{,}569$; per-domain mean)', True, 436),
        ('MGnify_heldout_per_wt', 'per_wt_mean_spearman_rho', 'mgnify', r'MGnify Stability (5,505 held-out WTs with $\ge 10$ variants; per-WT mean)', True, 0),
        ('Rocklin_designs_heldout_per_wt', 'per_wt_mean_spearman_rho', 'rocklin_denovo', r'Rocklin De Novo Designs (618 held-out WTs with $\ge 10$ variants; per-WT mean)', True, 0),
    ]

    body_rows: list[str] = []
    for idx_s, (bm, met, ds_key, sec_title, has_rmse, full_units) in enumerate(specs):
        pan, msr, _, _, B = _extract_model_panel(
            df, bm, met, dataset_key=ds_key, extra_df=extra_df, extra_section='ood_s5a'
        )
        if msr != 'ESM-MSR':
            pan['ESM-MSR'] = pan.pop(msr)
            msr = 'ESM-MSR'
        if bm in ('MGnify_heldout_per_wt', 'Rocklin_designs_heldout_per_wt'):
            _apply_tobit_overrides(pan, msr, tobit_df, 'ood_s5a_per_wt', bm, met, dataset_key=ds_key)
        # On ProteinGym, replace the single legacy ProSST row (mismatched dual-view rho / additive r)
        # with the three explicit ProSST rows (additive published, additive reproduced, dual-view unmasked).
        if bm == 'ProteinGym_heldout_176_assays' and 'ProSST (dual-view, unmasked)' in pan:
            pan.pop('ProSST', None)
            pan.pop('ProSST published', None)
        # Flag missing cross-benchmark model explicitly on MGnify
        if bm == 'MGnify_heldout_per_wt' and 'MutateEverything' not in pan:
            pan['MutateEverything'] = {
                'val': np.nan, 'spearman': np.nan, 'pearson': np.nan, 'rmse': np.nan,
                'p': np.nan, 'B': B, 'overlap': False, 'internal': False,
                'hom_note': r'Not eval.\ (180k scaffolds)', 'missing_row': True,
                'n_units': 0, 'n_variants': 0,
            }
        models = sort_models(list(pan.keys()), msr_first=msr)
        b_rho = _best_clean_set(pan, 'val', True)
        b_r = _best_clean_set(pan, 'pearson', True)
        b_rm = _best_clean_set(pan, 'rmse', False) if has_rmse else set()

        if idx_s > 0:
            body_rows.append(r'\midrule')
        body_rows.append(f'\\multicolumn{{6}}{{l}}{{\\textbf{{{sec_title}}}}} \\\\*')
        body_rows.append(r'\midrule')
        for m in models:
            d = pan[m]
            disp_m = clean_model_display(m, overlap=d['overlap'])
            if d.get('missing_row'):
                cells = [
                    disp_m,
                    fmt_missing('not eval.'),
                    fmt_missing('not eval.'),
                    fmt_missing('not eval.') if has_rmse else '---',
                    fmt_missing('not eval.'),
                    d['hom_note'],
                ]
                body_rows.append(' & '.join(cells) + r' \\')
                continue
            rho_s = fmt_num(d['val'], 3, bold=(m in b_rho))
            note_s = d['hom_note']
            nu = int(d.get('n_units', 0) or 0)
            if bm == 'ProteinGym_heldout_176_assays':
                # figure3b_heldout_benchmarks_pvalues.csv stores n_units=162 (unique UniProt x Selection Type
                # clusters across all 176 assays); only ESM3-small/medium/large actually miss 3 >1,800-aa assays.
                if m in ('ESM3-small', 'ESM3-medium', 'ESM3-large') and 0 < nu < full_units:
                    rho_s = fmt_partial(rho_s, f'{nu}/{full_units}')
                    extra_n = f'{nu}/176 assays (missing 3 $>$1,800-aa Org.Fit.)'
                    note_s = extra_n if note_s == '---' else f'{note_s}; {extra_n}'
            elif full_units > 0 and 0 < nu < full_units:
                rho_s = fmt_partial(rho_s, f'{nu}/{full_units}')
            pr_val = d.get('pearson')
            if (pr_val is None or (isinstance(pr_val, float) and not math.isfinite(pr_val))) and math.isfinite(d['val']):
                pr_s = fmt_missing('n.r.')
            else:
                pr_s = fmt_num(pr_val, 3, bold=(m in b_r))
            cells = [
                disp_m,
                rho_s,
                pr_s,
                fmt_num(d['rmse'], 3, bold=(m in b_rm)) if has_rmse else '---',
                '---' if m == msr else fmt_p(d['p'], d.get('B', B)),
                note_s,
            ]
            body_rows.append(' & '.join(cells) + r' \\')

    tex_5a = render_longtable(
        caption_title='Comprehensive All-Model Comparison on Large-Scale Held-Out Out-of-Distribution Benchmarks',
        caption_body=(
            r"Comparison of all models with available predictions across the four 4-part homology-held-out benchmarks "
            r"(ProteinGym 176 assays, Domainome 436 domains, MGnify per-WT avg. across 5,505 WTs with $\ge 10$ variants, and Rocklin de novo designs per-WT avg. across 618 WTs with $\ge 10$ variants). "
            r"RMSE is omitted on ProteinGym because assays span heterogeneous fitness scales. "
            r"Because MGnify and Rocklin report mean per-WT Spearman's $\rho$, within-WT rankings are invariant to any monotonic observation link and no Tobit link is required. "
            r"ESM-MSR ($\sigma=0$) evaluates the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking) and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired per-protein / per-WT bootstrap "
            r"(category-stratified (\texttt{UniProt\_ID}, Selection Type) $\times$ replicate on ProteinGym, domain $\times$ replicate on Domainome, "
            r"and WT scaffold $\times$ replicate on MGnify and Rocklin; $B=10{,}000$; uncorrected). "
            r"Internal variants ESM-MSR ($\sigma=0.5$, $\sigma=0$, unlinked) are excluded from bolding of external comparators. "
            r"Missing/partial coverage is explicitly flagged: ESM3-small, ESM3-medium, and ESM3-large cover \textsuperscript{\textcolor{orange!80!black}{\textbf{173/176}}} held-out ProteinGym assays "
            r"(missing 3 $>1{,}800$-aa OrganismalFitness assays: \texttt{BRCA2\_HUMAN\_Erwood\_2022\_HEK293T}, \texttt{POLG\_CXB3N\_Mattenberger\_2021}, \texttt{SCN5A\_HUMAN\_Glazer\_2019}; "
            r"direct multi-mutant scoring covers 43/47 held-out multi assays for small/medium and 45/47 for large, falling back to additive WT single sums on the remaining large multi assays); "
            r"\textcolor{red!70!black}{\textit{[n.r.]}} marks Pearson $r$ absent from published summary-only ProteinGym baselines (ESMtherm); "
            r"\textcolor{red!70!black}{\textit{[not eval.]}} marks MutateEverything on MGnify (180k scaffolds computationally prohibitive). "
            r"On ProteinGym, ProSST is reported under three scoring modes: \textit{additive, published} (official ProteinGym ProSST-2048 scores across all 176 assays), "
            r"\textit{additive, reproduced} (local unmasked WT-pass ProSST-2048 on the 47 multi-containing assays, matching published within $-0.001$; published on the 129 single-mutant assays), "
            r"and \textit{dual-view, unmasked} ($0.5\times[\text{WT}+\text{MT}]$ on the 47 multi-containing assays, where unmasked MT-pass self-copying opposes mutational load across depth $k$). "
            r"ProteinGym overlap codes for external models reflect the full ProteinGym audit (GeoDDG-3D's encoder was pretrained on GeoFitness, 74 DMS assays); "
            r"Domainome overlap codes reflect the held-out Domainome audit. "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_heldout_ood',
        col_spec='lccccl',
        header_lines=[
            r'Model & $\rho$ & $r$ & RMSE & $p$ & Homology / Overlap \\',
        ],
        body_rows=body_rows,
        ncols=6,
        fontsize=r'\scriptsize',
    )
    p5a = write_tex('table_S5a_heldout_ood_benchmarks.tex', tex_5a)

    # Table S5b: ProteinGym Category Breakdown
    # Subtable 1: ESM-MSR LoRA scale sweep vs unmasked ESM3-small-open (matching Figure 3c; two-sided uncorrected p-values)
    # Subtable 2: Distinct Zero-Shot ESM3 family (ESM3-small-open [indep], ESM3-small, ESM3-medium, ESM3-large)
    src_3c = pd.read_csv(MAIN_SRC / 'figure3_panel_c_proteingym_sigma_sourcedata.csv')
    held = src_3c[~src_3c['leaked']]
    df_3c_pv = pd.read_csv(MAIN_PVAL / 'figure3c_proteingym_sigma_pvalues.csv')
    pg_cat_csv = OUT_DIR / '_pgym_esm3_categories.csv'
    pg_cat = pd.read_csv(pg_cat_csv) if pg_cat_csv.exists() else pd.DataFrame()
    cats = [
        ('Stability', 'Stability', 37),
        ('Expression', 'Expression', 18),
        ('Activity', 'Activity', 38),
        ('Binding', 'Binding', 13),
        ('OrganismalFitness', 'Org. Fitness', 70),
    ]

    def _cat_row(model: str, cat_k: str) -> dict | None:
        if len(pg_cat) == 0:
            return None
        sub = pg_cat[(pg_cat['model'] == model) & (pg_cat['category'] == cat_k)]
        return sub.iloc[0].to_dict() if len(sub) else None

    def _pv3c_row(cat_prefix: str, msr_lbl: str, comp_lbl: str) -> dict | None:
        sub = df_3c_pv[
            (df_3c_pv['subset_or_metric'] == f'{cat_prefix}: mean_delta_rho')
            & (df_3c_pv['msr_model'] == msr_lbl)
            & (df_3c_pv['comparator'] == comp_lbl)
        ]
        return sub.iloc[0].to_dict() if len(sub) else None

    def _sig_lbl_s5b(sg_val: float) -> str:
        return f'ESM-MSR (σ={sg_val:.1f})' if sg_val in (0.5, 1.0) else f'ESM-MSR (σ={sg_val:g})'

    pos_sigs_s5b = [
        sg for sg in (0.25, 0.5, 0.75, 1.0)
        if _pv3c_row('Stability', _sig_lbl_s5b(sg), 'ESM3-small-open') is not None
    ]
    rows_5b_lora = []
    for cat_key, cat_disp, n_tot in cats + [('Macro_average_5_categories', 'Macro average', 176)]:
        if cat_key == 'Macro_average_5_categories':
            rows_5b_lora.append(r'\midrule')
        # Baseline (unmasked ESM3-small-open) from sigma=1.0 vs ESM3-small-open row (always full 176/176)
        r_ref10 = _pv3c_row(cat_key, 'ESM-MSR (σ=1)', 'ESM3-small-open') or _pv3c_row(cat_key, 'ESM-MSR (σ=1.0)', 'ESM3-small-open')
        r0 = float(r_ref10['value_comparator']) if r_ref10 else np.nan
        pr0 = float(r_ref10['pearson_r_comparator']) if (r_ref10 and pd.notna(r_ref10.get('pearson_r_comparator'))) else np.nan
        sig_recs = []
        for sg in pos_sigs_s5b:
            rec_sg = _pv3c_row(cat_key, f'ESM-MSR (σ={sg:g})', 'ESM3-small-open') or _pv3c_row(cat_key, f'ESM-MSR (σ={sg:.1f})', 'ESM3-small-open')
            rv = float(rec_sg['value_msr']) if rec_sg else np.nan
            pv = float(rec_sg['p_two_sided_uncorrected']) if rec_sg else np.nan
            bv = int(rec_sg['B']) if (rec_sg and pd.notna(rec_sg.get('B'))) else B_REPORTED
            # Check partial assay coverage on held-out source data
            if cat_key == 'Macro_average_5_categories':
                n_sc = int(held[f'rho_dep_{sg}'].notna().sum()) if f'rho_dep_{sg}' in held.columns else n_tot
            else:
                g_c = held[held['category'] == cat_key]
                n_sc = int(g_c[f'rho_dep_{sg}'].notna().sum()) if f'rho_dep_{sg}' in g_c.columns else n_tot
            sig_recs.append((sg, rv, pv, bv, n_sc))
        r_10_05 = _pv3c_row(cat_key, 'ESM-MSR (σ=1.0)', 'ESM-MSR (σ=0.5)')
        p_10_vs_05 = float(r_10_05['p_two_sided_uncorrected']) if r_10_05 else np.nan
        b_10_05 = int(r_10_05['B']) if (r_10_05 and pd.notna(r_10_05.get('B'))) else B_REPORTED

        all_rhos = [r0] + [x[1] for x in sig_recs]
        best_rho = max((v for v in all_rhos if math.isfinite(v)), default=np.nan)
        row_lbl = f'{cat_disp} (176 assays)' if cat_key == 'Macro_average_5_categories' else f'{cat_disp} ($n$={n_tot})'
        cells = [
            row_lbl,
            fmt_num(r0, 3, bold=(math.isfinite(r0) and math.isfinite(best_rho) and round(r0, 3) == round(best_rho, 3))),
            fmt_num(pr0, 3),
        ]
        for sg, rv, pv, bv, n_sc in sig_recs:
            rs = fmt_num(rv, 3, bold=(math.isfinite(rv) and math.isfinite(best_rho) and round(rv, 3) == round(best_rho, 3)))
            if 0 < n_sc < n_tot:
                rs = fmt_partial(rs, f'{n_sc}/{n_tot}')
            cells += [rs, fmt_p(pv, bv)]
        cells.append(fmt_p(p_10_vs_05, b_10_05))
        rows_5b_lora.append(' & '.join(cells) + r' \\')

    sig_hdr_parts = [f'\\multicolumn{{2}}{{c}}{{ESM-MSR ($\\sigma={sg:g}$)}}' for sg in pos_sigs_s5b]
    cmid_parts = [r'\cmidrule(lr){2-3}']
    col_c = 4
    for _ in pos_sigs_s5b:
        cmid_parts.append(f'\\cmidrule(lr){{{col_c}-{col_c + 1}}}')
        col_c += 2
    sub_hdr_parts = [r'$\rho$ & $r$'] + [f'$\\rho$ & $p_{{{sg:g}\\text{{ vs }}0}}$' for sg in pos_sigs_s5b] + [r'$p_{1.0\text{ vs }0.5}$']
    tex_5b_lora = render_table(
        caption_title=r'ESM-MSR LoRA Scale ($\sigma$) Breakdown Across the 5 Held-Out ProteinGym Functional Categories',
        caption_body=(
            r"Per-category UniProt-grouped mean Spearman's $\rho$ across all 176 held-out ProteinGym DMS assays under the deployed readout for "
            r"unmasked ESM3-small-open (pLDDT$=1$, no calibration; matching Figure~3c's unmasked baseline, alongside Pearson's $r$) and "
            r"ESM-MSR at $\sigma \in \{0.25, 0.5, 0.75, 1.0\}$. "
            r"Two-sided paired (\texttt{UniProt\_ID}, Selection Type) $\times$ replicate bootstrap $p$-values ($B=10{,}000$; uncorrected) test "
            r"$H_0\colon \Delta\rho = 0$ vs.\ $H_1\colon \Delta\rho \ne 0$ against unmasked ESM3-small-open (and between $\sigma=1.0$ and $\sigma=0.5$). "
            r"All five $\sigma$ values cover all 176/176 held-out assays (at $\sigma=0.25$ and $\sigma=0.75$, 10 and 5 of the 47 multi-mutant assays respectively fall back to WT-view additive predictions pending Dual-view combined scoring). "
            r"Best $\rho$ per row is indicated in bold. See Table~\ref{tab:si_proteingym_esm3_family} for the independent-masked zero-shot ESM3 model family."
        ),
        label='tab:si_proteingym_sigma',
        col_spec='l' + 'cc' + 'cc' * len(pos_sigs_s5b) + 'c',
        header_lines=[
            r'{} & \multicolumn{2}{c}{ESM3-small-open (unmasked)} & ' + ' & '.join(sig_hdr_parts) + r' & {} \\',
            ' '.join(cmid_parts),
            'Category & ' + ' & '.join(sub_hdr_parts) + r' \\',
        ],
        body_rows=rows_5b_lora,
    )

    # Subtable 2: Distinct Zero-Shot ESM3 Family Breakdown across 5 ProteinGym categories
    zs_models = [
        (ESM3_SO_NAME, 'ESM3-small-open'),
        (ESM3_S_NAME, 'ESM3-small'),
        (ESM3_M_NAME, 'ESM3-medium'),
        (ESM3_L_NAME, 'ESM3-large'),
    ]
    rows_5b_zs = []
    for cat_key, cat_disp, n_tot in cats + [('PG avg', 'Macro average', 176)]:
        if cat_key == 'PG avg':
            rows_5b_zs.append(r'\midrule')
        ds_m = [_cat_row(mk, cat_key) for mk, _ in zs_models]
        rhos = [float(d['rho']) if d and pd.notna(d.get('rho')) else np.nan for d in ds_m]
        prs = [float(d['pearson_r']) if d and pd.notna(d.get('pearson_r')) else np.nan for d in ds_m]
        best_r = max((v for v in rhos if math.isfinite(v)), default=np.nan)
        best_p = max((v for v in prs if math.isfinite(v)), default=np.nan)
        row_lbl = f'{cat_disp} (176 assays)' if cat_key == 'PG avg' else f'{cat_disp} ($n$={n_tot})'
        cells = [row_lbl]
        for d, rv, pv in zip(ds_m, rhos, prs):
            if not d:
                cells += [fmt_missing('n.r.'), fmt_missing('n.r.'), fmt_missing('n.r.')]
                continue
            rs = fmt_num(rv, 3, bold=(math.isfinite(rv) and math.isfinite(best_r) and round(rv, 3) == round(best_r, 3)))
            ns = int(d.get('n_scored', n_tot) or n_tot)
            if 0 < ns < n_tot:
                rs = fmt_partial(rs, f'{ns}/{n_tot}')
            ps = fmt_num(pv, 3, bold=(math.isfinite(pv) and math.isfinite(best_p) and round(pv, 3) == round(best_p, 3)))
            pval_s = fmt_p(float(d['p_10_vs_model']), int(d['B']))
            cells += [rs, ps, pval_s]
        rows_5b_zs.append(' & '.join(cells) + r' \\')

    tex_5b_zs = render_table(
        caption_title='Zero-Shot ESM3 Model Family Breakdown Across the 5 Held-Out ProteinGym Functional Categories',
        caption_body=(
            r"Per-category mean Spearman's $\rho$, Pearson's $r$, and one-sided paired bootstrap $p$-values testing "
            r"$H_1\colon \rho_{\text{ESM-MSR}(\sigma=1.0)} > \rho_{\text{model}}$ ($B=10{,}000$; uncorrected) for the zero-shot ESM3 family: "
            r"ESM3-small-open (pLDDT$=1$, no calibration, independent masking; 176/176 assays) and ESM3-small, ESM3-medium, and ESM3-large "
            r"(\textsuperscript{\textcolor{orange!80!black}{\textbf{173/176}}} assays; missing 3 $>1{,}800$-aa OrganismalFitness assays: "
            r"\texttt{BRCA2\_HUMAN\_Erwood\_2022\_HEK293T}, \texttt{POLG\_CXB3N\_Mattenberger\_2021}, and \texttt{SCN5A\_HUMAN\_Glazer\_2019}, flagged as "
            r"\textsuperscript{\textcolor{orange!80!black}{\textbf{67/70}}} in Org.\ Fitness). Best $\rho$ and $r$ among zero-shot ESM3 models per row are bolded."
        ),
        label='tab:si_proteingym_esm3_family',
        col_spec='l' + 'ccc' * len(zs_models),
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{lbl}}}' for _, lbl in zs_models) + r' \\',
            r'\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13}',
            'Category & ' + ' & '.join([r'$\rho$ & $r$ & $p_{\text{vs MSR}}$'] * len(zs_models)) + r' \\',
        ],
        body_rows=rows_5b_zs,
    )
    p5b = write_tex('table_S5b_proteingym_sigma_categories.tex', tex_5b_lora + '\n' + tex_5b_zs)
    p5c = build_table_s5c_proteingym_all_models_categories()
    return (p5a, p5b, p5c) if p5c is not None else (p5a, p5b)


def build_table_s5c_proteingym_all_models_categories() -> Path | None:
    """Table S5c: All 19 ProteinGym models broken down across the 5 held-out functional categories + Macro Avg."""
    csv_path = OUT_DIR / '_pgym_all_models_categories.csv'
    if not csv_path.exists():
        print(f'  [WARN] {csv_path.name} not found; skipping Table S5c')
        return None
    df_c = pd.read_csv(csv_path)
    cat_specs = [
        ('Stability', r'Stability ($n$=37)', 37),
        ('Expression', r'Expression ($n$=18)', 18),
        ('Activity', r'Activity ($n$=38)', 38),
        ('Binding', r'Binding ($n$=13)', 13),
        ('OrganismalFitness', r'Org.\ Fitness ($n$=70)', 70),
        ('PG avg', r'Macro Avg.\ ($n$=176)', 176),
    ]
    msr_name = 'ESM-MSR'
    all_models = sorted(df_c['model'].astype(str).unique())
    models = sort_models(all_models, msr_first=msr_name)

    # Build per-column panels for clean bolding & rendering
    panels: list[tuple[str, str, int, dict[str, dict]]] = []
    B_vals: set[int] = set()
    for cat_key, cat_title, n_tot in cat_specs:
        sub = df_c[df_c['category'] == cat_key]
        pan: dict[str, dict] = {}
        for _, r in sub.iterrows():
            m = str(r['model'])
            note, ov = HOM.note_and_overlap(m, 'proteingym_heldout')
            b_i = int(r['B']) if pd.notna(r.get('B')) else B_REPORTED
            B_vals.add(b_i)
            pan[m] = {
                'val': float(r['value']) if pd.notna(r.get('value')) else np.nan,
                'p': float(r['p_one_sided']) if pd.notna(r.get('p_one_sided')) else np.nan,
                'n_dms': int(r['n_dms']) if pd.notna(r.get('n_dms')) else n_tot,
                'B': b_i,
                'overlap': ov,
                'internal': _is_internal_model(m),
                'hom_note': note,
            }
        panels.append((cat_key, cat_title, n_tot, pan))

    bests = [_best_clean_set(pan, 'val', True) for _, _, _, pan in panels]
    B_actual = min(B_vals) if B_vals else B_REPORTED
    b_tex = f'{B_actual:,}'.replace(',', '{,}')

    body_rows: list[str] = []
    for m in models:
        note, ov = HOM.note_and_overlap(m, 'proteingym_heldout')
        note_s = note
        # Mirror Table S5a partial coverage note for ESM3-small/medium/large
        pan_avg = panels[-1][3]
        d_avg = pan_avg.get(m, {})
        nu_avg = int(d_avg.get('n_dms', 176) or 176)
        if m in ('ESM3-small', 'ESM3-medium', 'ESM3-large') and 0 < nu_avg < 176:
            extra_n = f'{nu_avg}/176 assays (missing 3 $>$1,800-aa Org.Fit.)'
            note_s = extra_n if note_s == '---' else f'{note_s}; {extra_n}'

        cells = [clean_model_display(m, overlap=ov)]
        for (_, _, n_tot, pan), b_set in zip(panels, bests):
            d = pan.get(m)
            if not d:
                cells += ['---', '---']
                continue
            rho_s = fmt_num(d['val'], 3, bold=(m in b_set))
            n_sc = int(d.get('n_dms', n_tot) or n_tot)
            if 0 < n_sc < n_tot:
                rho_s = fmt_partial(rho_s, f'{n_sc}/{n_tot}')
            p_s = '---' if m == msr_name else fmt_p(d['p'], d['B'])
            cells += [rho_s, p_s]
        cells.append(note_s)
        body_rows.append(' & '.join(cells) + r' \\')

    cmids = ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(panels)))
    header_lines = [
        '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for _, t, _, _ in panels) + r' & {} \\',
        cmids,
        'Model & ' + ' & '.join([r'$\rho$ & $p$'] * len(panels)) + r' & Homology / Overlap \\',
    ]
    tex_5c = render_table(
        caption_title='All-Model Performance Breakdown Across the 5 Held-Out ProteinGym Functional Categories',
        caption_body=(
            r"Per-category UniProt-grouped mean Spearman's $\rho$ across all 176 4-part homology-held-out ProteinGym DMS assays "
            r"(Stability $n=37$, Expression $n=18$, Activity $n=38$, Binding $n=13$, Organismal Fitness $n=70$) and their unweighted 5-category macro average "
            r"(matching Table~\ref{tab:si_heldout_ood}). "
            r"Within each functional category, assays sharing the same \texttt{UniProt\_ID} are averaged prior to taking the category mean, matching the official ProteinGym protocol. "
            r"One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired category-stratified (\texttt{UniProt\_ID}, Selection Type) $\times$ replicate bootstrap "
            f"($B={b_tex}$; uncorrected). "
            r"Internal variants ESM-MSR ($\sigma=0.5$, $\sigma=0$) are excluded from clean bolding; "
            r"ESM-MSR ($\sigma=0$) evaluates the literal ESM-MSR checkpoint at $\sigma=0$ (pLDDT$=0$, calibrated, unmasked), "
            r"distinct from zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking) and zero-shot ESM3-small/medium/large. "
            r"ESM3-small, ESM3-medium, and ESM3-large cover \textsuperscript{\textcolor{orange!80!black}{\textbf{67/70}}} Organismal Fitness assays "
            r"(\textsuperscript{\textcolor{orange!80!black}{\textbf{173/176}}} overall; missing 3 $>1{,}800$-aa assays: "
            r"\texttt{BRCA2\_HUMAN\_Erwood\_2022\_HEK293T}, \texttt{POLG\_CXB3N\_Mattenberger\_2021}, and \texttt{SCN5A\_HUMAN\_Glazer\_2019}). "
            r"ProSST is reported under three scoring modes: \textit{additive, published} (official ProteinGym ProSST-2048), "
            r"\textit{additive, reproduced} (local unmasked WT-pass ProSST-2048 on the 47 multi-containing assays; published on 129 single-mutant assays), "
            r"and \textit{dual-view, unmasked} ($0.5\times[\text{WT}+\text{MT}]$ on the 47 multi-containing assays). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_proteingym_all_models_categories',
        col_spec='l' + 'cc' * len(panels) + 'l',
        header_lines=header_lines,
        body_rows=body_rows,
    )
    return write_tex('table_S5c_proteingym_all_models_categories.tex', tex_5c)


def build_table_s6_screening_and_ndcg(extra_df: pd.DataFrame, tobit_df: pd.DataFrame) -> tuple[Path, Path]:
    df_n = pd.read_csv(SUPP_PVAL / '_ndcg96_singles_doubles_pvalues.csv')
    specs_n = [
        ('ndcg96_rectified_overall', 'Overall'),
        ('ndcg96_rectified_singles', 'Singles'),
        ('ndcg96_rectified_doubles', 'Doubles'),
    ]
    panels_n, all_mn, msr_n = [], set(), None
    for met, title in specs_n:
        pan, msr, _, _, B = _extract_model_panel(
            df_n, 'MegaScale_capped_test', met, dataset_key='tsu_capped_test',
            extra_df=extra_df, extra_section='ndcg96_s6a',
        )
        msr_n = msr
        panels_n.append((title, pan, B))
        all_mn.update(pan.keys())
    models_n = sort_models(list(all_mn), msr_first=msr_n)
    bests_n = [_best_clean_set(p, 'val', True) for _, p, _ in panels_n]
    rows_n = []
    for m in models_n:
        note, ov = HOM.note_and_overlap(m, 'tsu_capped_test')
        cells = [clean_model_display(m, overlap=ov)]
        for (_, pan, B), b_set in zip(panels_n, bests_n):
            d = pan.get(m)
            cells += ['---', '---'] if not d else [fmt_num(d['val'], 3, bold=(m in b_set)), '---' if m == msr_n else fmt_p(d['p'], d.get('B', B))]
        cells.append(note)
        rows_n.append(' & '.join(cells) + r' \\')
    tex_ndcg = render_table(
        caption_title='Main Model Comparison on MegaScale Test Rectified NDCG@96',
        caption_body=(
            r"Mean per-domain rectified NDCG@96 (relevance $\max(\Delta\Delta G, 0)$) across the 33 Homology-Restricted MegaScale test domains "
            r"(8 domains with $\ge 1$ stabilizing double for doubles). "
            r"Includes ESM-MSR (unlinked; all stats and paired $p$), literal ESM-MSR ($\sigma=0$; Tobit-linked), "
            r"distinct zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking), and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \text{NDCG@96}_{\text{ESM-MSR}} > \text{NDCG@96}_{\text{model}}$ via paired domain-cluster $\times$ replicate bootstrap ($B=10{,}000$; uncorrected). "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_megascale_ndcg96',
        col_spec='l' + 'c' * 6 + 'l',
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t, _, _ in panels_n) + r' & {} \\',
            r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}',
            'ID & ' + ' & '.join([r'NDCG & $p$'] * 3) + r' & Homology / Overlap \\',
        ],
        body_rows=rows_n,
    )

    df_4a = pd.read_csv(MAIN_PVAL / 'figure4a_property_gain_pvalues.csv')
    specs_4a = [
        ('Total rectified gain @ k=96 (sum over 4 quadrants)', r'Total Gain ($k$=96)'),
        ('Δ hydrophobicity ≤ 0 & relative ASA ≤ 0.5', r'$\Delta H\le 0$, Buried'),
        ('Δ hydrophobicity ≤ 0 & relative ASA > 0.5', r'$\Delta H\le 0$, Surface'),
        ('Δ hydrophobicity > 0 & relative ASA ≤ 0.5', r'$\Delta H>0$, Buried'),
        ('Δ hydrophobicity > 0 & relative ASA > 0.5', r'$\Delta H>0$, Surface'),
    ]
    panels_4a, all_m4a, msr_4a = [], set(), None
    for met, title in specs_4a:
        pan, msr, _, _, B = _extract_model_panel(
            df_4a, 'MegaScale_capped_test_singles_k96', met, dataset_key='tsu_capped_test',
            extra_df=extra_df, extra_section='property_gain_s6a',
        )
        msr_4a = msr
        panels_4a.append((title, pan, B))
        all_m4a.update(pan.keys())
    models_4a = sort_models(list(all_m4a), msr_first=msr_4a)
    bests_4a = [_best_clean_set(p, 'val', True) for _, p, _ in panels_4a]
    rows_4a = []
    for m in models_4a:
        note, ov = HOM.note_and_overlap(m, 'tsu_capped_test')
        cells = [clean_model_display(m, overlap=ov)]
        for (_, pan, B), b_set in zip(panels_4a, bests_4a):
            d = pan.get(m)
            cells += ['---', '---'] if not d else [fmt_num(d['val'], 2, bold=(m in b_set)), '---' if m == msr_4a else fmt_p(d['p'], d.get('B', B))]
        cells.append(note)
        rows_4a.append(' & '.join(cells) + r' \\')
    tex_4a = render_table(
        caption_title=r'Rectified Stabilizing Gain Across Hydrophobicity $\times$ Solvent-Accessibility Quadrants ($k=96$ Picks per Domain)',
        caption_body=(
            r"Mean per-domain total rectified stabilizing gain ($\sum \max(0, \Delta\Delta G)$, kcal/mol) among the top $k=96$ predicted single mutants across 33 MegaScale test domains. "
            r"Includes ESM-MSR (unlinked; all stats and paired $p$), literal ESM-MSR ($\sigma=0$; Tobit-linked), "
            r"distinct zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking), and zero-shot ESM3-small/medium/large. "
            r"One-sided $p$-values test $H_1\colon \text{Gain}_{\text{ESM-MSR}} > \text{Gain}_{\text{model}}$ via paired domain-cluster $\times$ seed bootstrap ($B=10{,}000$; uncorrected). "
            r"Oracle (top 96 per domain) is an upper-bound reference and is excluded from bolding. "
            + HOMOLOGY_LEGEND
        ),
        label='tab:si_property_gain',
        col_spec='l' + 'c' * 10 + 'l',
        header_lines=[
            '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t, _, _ in panels_4a) + r' & {} \\',
            r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}',
            'ID & ' + ' & '.join([r'Gain & $p$'] * 5) + r' & Homology / Overlap \\',
        ],
        body_rows=rows_4a,
    )
    p6a = write_tex('table_S6a_ndcg96_and_property_gain.tex', tex_ndcg + '\n' + tex_4a)

    df_4b = pd.read_csv(MAIN_PVAL / 'figure4bcd_screening_pvalues.csv')
    bm_cfgs = [
        ('Figure4b_MegaScale_singles_nocys', 'tsu_capped_test', 'MegaScale Singles (33 domains, no-Cys)',
         [('hit_rate_gt_0.5@K=1', r'Hit$>0.5$ @$K$=1', True), ('hit_rate_gt_0.5@K=10', r'Hit$>0.5$ @$K$=10', True),
          ('hit_rate_gt_0.5@K=50', r'Hit$>0.5$ @$K$=50', True), ('P_at_least_one_hit@K=10', r'$P(\ge 1)$ @$K$=10', True),
          ('P_at_least_one_hit@K=50', r'$P(\ge 1)$ @$K$=50', True)],
         True, r'Top-$K$ stabilizing hit rate ($\Delta\Delta G>0.5$ kcal/mol) and probability of at least one hit $P(\ge 1)$'),
        ('Figure4c_Domainome_heldout_singles', 'domainome_heldout', 'Domainome Held-Out (436 domains)',
         [('hit_rate_gt_WT@K=1', r'Hit$>$WT @$K$=1', True), ('hit_rate_gt_WT@K=10', r'Hit$>$WT @$K$=10', True),
          ('hit_rate_gt_WT@K=50', r'Hit$>$WT @$K$=50', True), ('P_at_least_one_hit@K=10', r'$P(\ge 1)$ @$K$=10', True),
          ('P_at_least_one_hit@K=50', r'$P(\ge 1)$ @$K$=50', True)],
         True, r'Top-$K$ stabilizing hit rate ($\Delta\Delta G>0$) and probability of at least one hit $P(\ge 1)$'),
        ('Figure4d_PGym_Activity_all_38', 'proteingym_heldout', 'ProteinGym Activity (38 assays)',
         [('harm_rate_lt_WT_minus_0.5SD@K=1', r'Harm @$K$=1', False), ('harm_rate_lt_WT_minus_0.5SD@K=10', r'Harm @$K$=10', False),
          ('harm_rate_lt_WT_minus_0.5SD@K=20', r'Harm @$K$=20', False), ('harm_rate_lt_WT_minus_0.5SD@K=50', r'Harm @$K$=50', False),
          ('harm_rate_lt_WT_minus_0.5SD@K=100', r'Harm @$K$=100', False)],
         False, r'Top-$K$ deleterious harm rate ($\text{activity}<\text{WT}-0.5\text{ SD}$, lower is better)'),
        ('Figure4d_PGym_Activity_enzymes_16', 'proteingym_heldout', 'ProteinGym Enzymes (16 assays)',
         [('harm_rate_lt_WT_minus_0.5SD@K=1', r'Harm @$K$=1', False), ('harm_rate_lt_WT_minus_0.5SD@K=10', r'Harm @$K$=10', False),
          ('harm_rate_lt_WT_minus_0.5SD@K=20', r'Harm @$K$=20', False), ('harm_rate_lt_WT_minus_0.5SD@K=50', r'Harm @$K$=50', False),
          ('harm_rate_lt_WT_minus_0.5SD@K=100', r'Harm @$K$=100', False)],
         False, r'Top-$K$ deleterious harm rate ($\text{activity}<\text{WT}-0.5\text{ SD}$, lower is better)'),
    ]

    subtables_6b = []
    for bm_key, ds_k, bm_title, met_list, has_rmse, metric_desc in bm_cfgs:
        panels_s, all_ms, msr_s = [], set(), None
        for met, label_m, hib in met_list:
            pan, msr, _, _, B = _extract_model_panel(
                df_4b, bm_key, met, dataset_key=ds_k,
                extra_df=extra_df, extra_section='screening_s6b_extra',
            )
            if bm_key == 'Figure4b_MegaScale_singles_nocys':
                _apply_tobit_overrides(pan, msr, tobit_df, 'screening_s6b_rates', bm_key, met, dataset_key=ds_k)
            msr_s = msr
            panels_s.append((label_m, pan, B, hib))
            all_ms.update(pan.keys())
        pan0 = panels_s[0][1]
        if bm_key == 'Figure4b_MegaScale_singles_nocys':
            _apply_tobit_overrides(pan0, msr_s, tobit_df, 'screening_s6b', bm_key, 'pool', dataset_key=ds_k)
            all_ms.update(pan0.keys())
        models_s = sort_models(list(all_ms), msr_first=msr_s)
        bests_s = [_best_clean_set(p, 'val', hib) for _, p, _, hib in panels_s]
        b_pr = _best_clean_set(pan0, 'pearson', True)
        b_rm = _best_clean_set(pan0, 'rmse', False) if has_rmse else set()

        rows_s = []
        for m in models_s:
            d0 = pan0.get(m, {})
            note, ov = HOM.note_and_overlap(m, ds_k)
            cells = [clean_model_display(m, overlap=ov)]
            for (_, pan, B, _), b_set in zip(panels_s, bests_s):
                d = pan.get(m)
                cells += ['---', '---'] if not d else [fmt_num(d['val'], 3, bold=(m in b_set)), '---' if m == msr_s else fmt_p(d['p'], d.get('B', B))]
            cells.append(fmt_num(d0.get('pearson'), 3, bold=(m in b_pr)))
            if has_rmse:
                cells.append(fmt_num(d0.get('rmse'), 3, bold=(m in b_rm)))
            cells.append(note)
            rows_s.append(' & '.join(cells) + r' \\')

        extra_hdr = r' & \multicolumn{2}{c}{Pool} & {}' if has_rmse else r' & Pool & {}'
        extra_cmid = r' \cmidrule(lr){12-13}' if has_rmse else ''
        extra_sub = r' & $r$ & RMSE & Homology / Overlap' if has_rmse else r' & $r$ & Homology / Overlap'
        ncols_total = 10 + (2 if has_rmse else 1)
        cmids = ' '.join(f'\\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}' for i in range(5)) + extra_cmid
        tobit_note = (
            r" ESM-MSR (including $\sigma=0$) uses the Tobit observation link; ESM-MSR (unlinked) reports all screening rates, paired $p$-values, and full-pool $r$ and RMSE without the observation link."
            if bm_key == 'Figure4b_MegaScale_singles_nocys' else ""
        )
        subtables_6b.append(
            render_table(
                caption_title=f'Practical Library Screening Performance on {bm_title}',
                caption_body=(
                    f"{metric_desc} across library budgets $K$, alongside full-pool Pearson's $r$"
                    + (r" and raw RMSE (kcal/mol)" if has_rmse else "")
                    + "." + tobit_note
                    + r" Includes literal ESM-MSR ($\sigma=0$; pLDDT$=0$, calibrated, unmasked), distinct zero-shot ESM3-small-open (pLDDT$=1$, no calibration, independent masking), and zero-shot ESM3-small/medium/large."
                    + (
                        r" One-sided $p$-values test ESM-MSR (WT-view) superiority via paired \texttt{UniProt\_ID} $\times$ seed bootstrap (collapsing assays sharing a \texttt{UniProt\_ID} for consistency with Fig.~3b/3c; $B=10{,}000$; uncorrected). "
                        if bm_key.startswith('Figure4d_PGym')
                        else r" One-sided $p$-values test ESM-MSR (WT-view) superiority via paired domain-cluster $\times$ seed bootstrap ($B=10{,}000$; uncorrected). "
                    )
                    + HOMOLOGY_LEGEND
                ),
                label=f'tab:si_screening_{bm_key.lower()}',
                col_spec='l' + 'c' * ncols_total + 'l',
                header_lines=[
                    '{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t, _, _, _ in panels_s) + extra_hdr + r' \\',
                    cmids,
                    'ID & ' + ' & '.join([r'Rate & $p$'] * 5) + extra_sub + r' \\',
                ],
                body_rows=rows_s,
            )
        )
    p6b = write_tex('table_S6b_screening_enrichment.tex', '\n'.join(subtables_6b))
    return p6a, p6b


def build_table_s0_dataset_summary() -> Path:
    """Table S0 / tab:complexity_final: Verified summary of all training, validation, and test datasets."""
    # Each tuple: (superset_label, unique_structures, excluded_structures, unique_mutations, excluded_mutations, mut_per_prot_suffix, footnote_mark)
    # Every count is verified directly from raw Tsuboyama2023 + MegaScaleDatasetPreprocessor,
    # splits_oct06_capped_library_assignment.csv, mega_splits.pkl, external task spines,
    # ProteinGym DMS_ProteinGym_substitutions CSVs, Domainome spine, and MGnify/Rocklin caches.
    blocks = [
        [
            ('MegaScale (Homology-Restricted) -- Train', 172, 0, 221338, 0, '', r'$^\dagger$'),
            ('MegaScale (Homology-Restricted) -- Validation', 23, 0, 35473, 516, '', ''),
            ('MegaScale (Homology-Restricted) -- Test', 33, 0, 52033, 3293, '', ''),
            ('MegaScale (Homology-Restricted) -- Excluded', 142, 142, 250770, 250770, '', ''),
        ],
        [
            ('MegaScale (Full Split) -- Train', 239, 0, 358761, 0, '', r'$^\dagger$'),
            ('MegaScale (Full Split) -- Validation', 31, 0, 39252, 1642, '', ''),
            ('MegaScale (Full Split) -- Test', 28, 0, 53931, 4883, '', ''),
        ],
        [
            ('K2369', 181, 0, 2369, 0, '', ''),
            ('K3822', 201, 0, 3822, 0, '', ''),
            ('PTMUL', 90, 0, 912, 0, '', ''),
            ('PTMUL-D', 83, 0, 536, 0, '', ''),
            ('Q3421', 149, 0, 3421, 0, '', ''),
            ('S461', 48, 0, 461, 0, '', ''),
            ('S571', 39, 0, 557, 0, '', ''),
            ('S669', 94, 0, 669, 0, '', ''),
            ('S783', 55, 0, 783, 0, '', ''),
            ('S2648', 132, 0, 2648, 0, '', ''),
            ('S8754', 305, 0, 6411, 0, '', ''),
            ('Ssym', 357, 0, 684, 0, '*', ''),
        ],
        [
            ('Domainome', 522, 86, 536145, 85456, '', ''),
            ('ProteinGym', 186, 38, 2339676, 91539, '', r'$^\ddagger$'),
            ('MGnify', 180367, 39673, 766790, 154384, '', ''),
            (r'Rocklin \textit{de novo}', 1000, 377, 209818, 100237, '', ''),
        ],
    ]

    # Exact consistency assertions for MegaScale Homology-Restricted partition of the 370 Tsuboyama parent structures
    assert sum(r[1] for r in blocks[0]) == 370
    assert sum(r[3] for r in blocks[0]) == 559614

    body_lines: list[str] = []
    for b_idx, block in enumerate(blocks):
        if b_idx > 0:
            body_lines.append(r'\midrule')
        for name, u_str, ex_str, u_mut, ex_mut, mpp_sfx, name_mark in block:
            ret_str = u_str - ex_str
            ret_mut = u_mut - ex_mut
            assert ret_str >= 0 and ret_mut >= 0
            mpp = '---' if ret_str == 0 else f'{ret_mut / ret_str:,.2f}{mpp_sfx}'
            body_lines.append(
                f'{name}{name_mark} & {u_str:,} & {ex_str:,} & {u_mut:,} & {ex_mut:,} & {mpp} \\\\'
            )

    caption = (
        r'\textbf{Summary of Training, Validation, and Test Data}. '
        r'Unique Structures reports total unique parent structures/domains prior to holdout or censoring exclusions, '
        r'Unique Mutations reports deduplicated $(\text{structure}, \text{mutation})$ pairs, and Retained Mutations per Protein equals '
        r'$(\text{Unique Mutations} - \text{Excluded Mutations}) / (\text{Unique Structures} - \text{Excluded Structures})$. '
        r'For MegaScale, parent wild-type structures are counted (destabilized mutant backbones share their parent structure: '
        r'Homology-Restricted Train/Validation/Test/Excluded contain 173/25/37/169 libraries across 172/23/33/142 parent structures, '
        r'with 142 structures [132 external homologs and 10 bridge domains] quarantined to enforce global homology bounds; '
        r'Full Split [\texttt{mega\_splits}] Train/Validation/Test contain 243/31/30 libraries across 239/31/28 parent structures, '
        r'including two destabilized backbone variants of 2K5H in Test, while 72 of the 370 usable Tsuboyama parent structures are unassigned). '
        r'$^\dagger$MegaScale Train retains all range-censored variants for Tobit likelihood training '
        r'(13,792 unique range-censored + 207,546 uncensored on Homology-Restricted; 30,212 + 328,549 on Full Split), '
        r'whereas Validation and Test exclude range-censored variants from evaluation metrics (leaving 34,957 and 48,740 uncensored variants on Homology-Restricted; '
        r'37,610 and 49,048 on Full Split). '
        r'All 12 external thermostability sets are quarantined from Homology-Restricted Train and Validation (0 exclusions); '
        r'Unique Structures counts distinct PDB chains (Q3421: 149 chains/148 PDBs; S571: 39/37; S2648: 132/131; S8754: 305/301), '
        r'and Unique Mutations deduplicates replicate measurements (PTMUL: 912 unique/914 rows; S571: 557/571; S8754: 6,411/8,754; all rows are scored). '
        r'*For Ssym, each direct and reverse mutation has its own crystal structure (357 structures across 15 wild-type proteins), '
        r'reducing the apparent mutations per structure (45.60 per wild-type protein). '
        r'For Domainome, ProteinGym, MGnify, and Rocklin \textit{de novo}, exclusions enforce the four-part sequence/structure holdout rule against '
        r'Homology-Restricted MegaScale Train (MMseqs2 $E \le 10^{-3}$, shorter-chain identity $>0.40$, Foldseek $E \le 10^{-3}$, or $\mathrm{TM}_{\max} > 0.70$): '
        r'Domainome counts measured unique variants (450,689 unique retained [451,569 rows] across 436 held-out domains; 86 homologous domains excluded; '
        r'36,059 additional unmeasured NaN-label variants are omitted prior to analysis). '
        r'$^\ddagger$ProteinGym spans 186 unique UniProt/AF2 structures (217 DMS assays); 38 structures (41 homologous assays; zero length-based exclusions) '
        r'are excluded, retaining 148 structures (176 assays) with 2,248,137 unique $(\text{protein}, \text{mutation})$ pairs '
        r'(2,367,688 assay-variant measurements out of 2,465,767 total across 217 assays, as 119,551 retained variants appear in multiple assays). '
        r'MGnify (180,367 scaffolds) excludes 27,687 homologous scaffolds (100,365 variants) plus 11,986 non-homologous all-censored scaffolds '
        r'and 54,019 off-scale/censored variants on held-out scaffolds, retaining 140,694 scaffolds and 612,406 scored variants. '
        r'Rocklin \textit{de novo} (1,000 designs) excludes 258 homologous designs (52,642 variants) plus 119 non-homologous all-censored designs '
        r'and 47,595 off-scale/censored variants on held-out designs, retaining 623 designs and 109,581 scored variants.'
    )

    lines = [
        r'\begin{table}[H]',
        r'    \centering',
        f'    \\caption{{{caption}}}',
        r'    \label{tab:complexity_final}',
        r'    \renewcommand{\arraystretch}{1.3}',
        r'    \resizebox{\textwidth}{!}{%',
        r'    \begin{tabular}{@{}lrrrrr}\toprule',
        r'        Superset & Unique Structures & Excluded Structures & Unique Mutations & Excluded Mutations & Retained Mutations per Protein \\\midrule',
    ]
    for row in body_lines:
        lines.append('        ' + row)
    lines.extend([
        r'    \bottomrule',
        r'    \end{tabular}',
        r'    }',
        r'    \par\bigskip',
        r'\end{table}',
        '',
    ])
    return write_tex('table_S0_dataset_summary.tex', '\n'.join(lines))


def build_table_s7_leakage_audit_summary() -> Path:
    """Table S7 (tab:si_leakage_audit_summary & tab:si_leakage_code_definitions):
    Full leakage audit summary matrix across all audited benchmarks and model training inventories,
    plus complete structured definitions of every leak code and audited training inventory.
    """
    lam = pd.read_csv(WT_SI / 'analysis/reference/leak_audit_matrix.csv')
    ros = pd.read_csv(WT_SI / 'docs/benchmarks/leak_audit_rosetta.csv')

    inv_ds_code: dict[tuple[str, str], str] = {}
    for _, r in lam.iterrows():
        inv = str(r['inventory'])
        ds = str(r['dataset'])
        code = '' if pd.isna(r['code']) else str(r['code']).strip()
        if code in ('–', '-', 'nan', ''):
            code = '---'
        inv_ds_code[(inv, ds)] = code

    # Populate Rosetta calibration fractions for all 15 datasets from leak_audit_rosetta.csv
    for _, r in ros.iterrows():
        ds = 'PG avg' if str(r['dataset']) == 'proteingym' else str(r['dataset'])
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

    invs_main = [
        ('esm_msr_capped', 'Capped Retrains'),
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

    # Row specs: (display_label, audit_dataset_key, overrides_by_inv)
    row_blocks = [
        [
            ('MegaScale -- Validation ($n$=35,473)', 'tsu_capped_val', {}),
            ('MegaScale -- Test ($n$=52,071)', 'tsu_capped_test', {}),
        ],
        [
            ('K2369 ($n$=2,369)', 'k2369', {}),
            ('K3822 ($n$=3,822)', 'k3822', {}),
            ('PTMUL ($n$=914)', 'ptmul', {}),
            ('PTMUL-D ($n$=536)', 'ptmuld', {}),
            ('Q3421 ($n$=3,421)', 'q3421', {}),
            ('S461 ($n$=461)', 's461', {}),
            ('S571 ($n$=571)', 's571', {}),
            ('S669 ($n$=669)', 's669', {}),
            ('S783 ($n$=783)', 's783', {}),
            ('S2648 ($n$=2,648)', 's2648', {}),
            ('S8754 ($n$=8,754)', 's8754', {}),
            ('Ssym ($n$=684)', 'ssym', {}),
        ],
        [
            ('Domainome (all 522; $n$=534,385)', 'domainome', {'rosetta_beta_nov16': 'n.a.', 'ddmut': 'n.a.'}),
            (r'Domainome (held-out 436; $n$=451,569)$^\dagger$', '__dom_ho__', {
                'esm_msr_capped': '---',
                'rosetta_beta_nov16': 'n.a.',
                'geoddg_s8754': 'n.a.',
                'esm3dg_mgnify': 'n.a.',
                'esmtherm': 'n.a.',
                'ifum': 'n.a.',
                'ddgemb_s2450': 'n.a.',
                'ddmut': 'n.a.',
            }),
            ('ProteinGym (all 217; $n$=2,465,767)', 'PG avg', {
                'geoddg_s8754': r'P (74 DMS)$^\ddagger$',
                'ifum': 'n.a.',
                'ddgemb_s2450': 'n.a.',
                'ddmut': 'n.a.',
            }),
            (r'ProteinGym (held-out 176; $n$=2,367,688)$^\dagger$', '__pg_ho__', {
                'esm_msr_capped': '---',
                'rosetta_beta_nov16': r'V$\le$.002',
                'geoddg_s8754': r'P (GeoFit.)$^\ddagger$',
                'esm3dg_mgnify': 'n.a.',
                'esmtherm': 'n.a.',
                'ifum': 'n.a.',
                'ddgemb_s2450': 'n.a.',
                'ddmut': 'n.a.',
            }),
            ('MGnify (all 180,367; $n$=766,790)', '__mgnify_all__', {
                'esm_msr_capped': 'H/h.13',
                'rosetta_beta_nov16': 'n.a.',
                'geoddg_s8754': 'n.a.',
                'esm3dg_mgnify': r'\# (train src)',
                'esmtherm': r'n.a.$^\S$',
                'ifum': r'n.a.$^\S$',
                'ddgemb_s2450': 'n.a.',
                'ddmut': 'n.a.',
            }),
            (r'MGnify (held-out 140,694; $n$=612,406)$^\dagger$', '__mgnify_ho__', {
                'esm_msr_capped': '---',
                'rosetta_beta_nov16': 'n.a.',
                'geoddg_s8754': 'n.a.',
                'esm3dg_mgnify': r'\# (train src)',
                'esmtherm': r'n.a.$^\S$',
                'ifum': r'n.a.$^\S$',
                'ddgemb_s2450': 'n.a.',
                'ddmut': 'n.a.',
            }),
            (r'Rocklin \textit{de novo} (all 1,000; $n$=209,818)', '__rocklin_all__', {
                'esm_msr_capped': 'H/h.25',
                'rosetta_beta_nov16': 'n.a.',
                'geoddg_s8754': 'n.a.',
                'esm3dg_mgnify': r'\# (same src)',
                'esmtherm': r'n.a.$^\S$',
                'ifum': r'n.a.$^\S$',
                'ddgemb_s2450': 'n.a.',
                'ddmut': 'n.a.',
            }),
            (r'Rocklin \textit{de novo} (held-out 623; $n$=109,581)$^\dagger$', '__rocklin_ho__', {
                'esm_msr_capped': '---',
                'rosetta_beta_nov16': 'n.a.',
                'geoddg_s8754': 'n.a.',
                'esm3dg_mgnify': r'\# (same src)',
                'esmtherm': r'n.a.$^\S$',
                'ifum': r'n.a.$^\S$',
                'ddgemb_s2450': 'n.a.',
                'ddmut': 'n.a.',
            }),
        ],
    ]

    def _fmt_cell(raw: str) -> str:
        if raw in ('---', 'n.a.') or raw.startswith(('P (', r'\#', r'n.a.$', r'V$\le$')):
            return raw
        return tex_escape(raw)

    def _render_matrix_table(invs_sub: list[tuple[str, str]], cap: str, lbl: str) -> list[str]:
        body: list[str] = []
        for b_idx, blk in enumerate(row_blocks):
            if b_idx > 0:
                body.append(r'\midrule')
            for label, ds_key, ovr in blk:
                cells = [label]
                for inv_key, _ in invs_sub:
                    val = ovr[inv_key] if inv_key in ovr else inv_ds_code.get((inv_key, ds_key), 'n.a.')
                    cells.append(_fmt_cell(val))
                body.append(' & '.join(cells) + r' \\')
        out_lines = [
            r'\begin{table}[H]',
            r'    \centering',
            f'    \\caption{{{cap}}}',
            f'    \\label{{{lbl}}}',
            r'    \renewcommand{\arraystretch}{1.3}',
            r'    \resizebox{\textwidth}{!}{%',
            r'    \begin{tabular}{@{}l' + 'l' * len(invs_sub) + r'}\toprule',
            '        Dataset & ' + ' & '.join(hdr for _, hdr in invs_sub) + r' \\\midrule',
        ]
        for r in body:
            out_lines.append('        ' + r)
        out_lines.extend([
            r'    \bottomrule',
            r'    \end{tabular}',
            r'    }',
            r'    \par\bigskip',
            r'\end{table}',
            '',
        ])
        return out_lines

    cap_main = (
        r'\textbf{Summary of Data-Leakage Audit: Main-Text Models}. '
        r'Each cell lists every detected overlap class and its fraction of audited benchmark rows, most severe first '
        r'(e.g.\ M.50 = 50\%, M1 = 100\%, M$<$.001 = $<0.1\%$ but $\ge 1$ row); see Table~\ref{tab:si_leakage_code_definitions} '
        r'for definitions of every code and Table~\ref{tab:si_leakage_inventories} for training inventories and evidence tiers. '
        r'Zero-shot models (ProSST, ProteinMPNN, ESM3-small-open [pLDDT$=1$, no cal., indep.], and ESM3-small/medium/large) use unsupervised pretraining only and have no supervised overlap (--- across all rows; omitted). '
        r'Capped Retrains covers ESM-MSR (all heads and $\sigma \in \{0, 0.5, 1.0\}$, including literal ESM-MSR [$\sigma=0$] whose calibration heads are trained on MegaScale), SPURS/SPURS-multi, Mutate Everything Stage~1/2, and ThermoMPNN/ThermoMPNN-D, '
        r'all trained on subsets of the same 172 Homology-Restricted MegaScale train domains (zero M/m/P/H overlap across all 12 external thermostability sets and MegaScale val/test). '
        r'Rosetta values report global calibration overlap (\texttt{beta\_nov16\_cart} 20 reference energies and 1/2.94 scale factor tuned with Kellogg-2011 ProTherm and Rocklin-2017 design stability). '
        r'$^\dagger$Canonical four-part sequence+structure holdout rows (Domainome 436 domains, ProteinGym 176 assays, MGnify 140,694 scored scaffolds, Rocklin \textit{de novo} 623 scored designs) '
        r'remove every protein matching any of the 172 capped-train libraries at MMseqs2 $E \le 10^{-3}$, BLOSUM62 shorter-chain identity $>0.40$, Foldseek $E \le 10^{-3}$, or $\mathrm{TM}_{\max} > 0.70$, '
        r'yielding zero overlap (---) for Capped Retrains (removing 27,687/180,367 MGnify scaffolds [100,365/766,790 rows; H/h.13] and 258/1,000 Rocklin designs [52,642/209,818 rows; H/h.25]). '
        r'$^\ddagger$GeoDDG-3D\textquotesingle{}s GeoFitness encoder was pretrained on 74 DMS fitness assays overlapping ProteinGym at the protein level (P).'
    )

    cap_supp = (
        r'\textbf{Summary of Data-Leakage Audit: Supplementary-Only Models}. '
        r'Same notation and benchmark rows as Table~\ref{tab:si_leakage_audit_main} for models included only in supplementary comparisons '
        r'(ESMtherm, IFUM, DDGemb, and DDMut); see Table~\ref{tab:si_leakage_code_definitions} for leak-code definitions and '
        r'Table~\ref{tab:si_leakage_inventories} for training inventories and evidence tiers. '
        r'$^\dagger$Third-party models were audited on the full benchmark rows immediately above; n.a.\ denotes pairs not evaluated or not separately re-audited on the capped-train held-out subset. '
        r'$^\S$ESMtherm and IFUM were trained on unfiltered MegaScale splits and were not separately row-audited against MGnify/Rocklin.'
    )

    lines_main = _render_matrix_table(invs_main, cap_main, 'tab:si_leakage_audit_main')
    lines_supp = _render_matrix_table(invs_supp, cap_supp, 'tab:si_leakage_audit_supp')

    # Table S7c: Leak Code Definitions (3 columns; Code/Meaning on 2 lines, Audit Criterion wraps freely, Precedence then Bolding on 2 lines)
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
         r'No mutation match, but $\ge 95\%$ identity over $\ge 90\%$ shorter-sequence coverage ($\text{len\_ratio}\ge 0.80$) or MMseqs2 $\ge 90\%$ identity over $\ge 50\%$ of test protein.',
         r'Rank~4\newline Excludes bold ($\ge 0.5\%$)'),
        (r'\textbf{H}\newline Strong homolog in training',
         r'MMseqs2 $E \le 10^{-3}$ over $\ge 50\%$ of test protein; on Domainome and ProteinGym, also Foldseek $E \le 10^{-3}$ or $\mathrm{qTM} > 0.70$ over $\ge 50\%$.',
         r'Rank~5\newline Excludes bold ($\ge 0.5\%$)'),
        (r'\textbf{h}\newline Weak / twilight homolog',
         r'MMseqs2 $E \le 10^{-2}$ or $\ge 30\%$ identity over $\ge 30\%$ of test protein; or Foldseek $E \le 10^{-2}$ over $\ge 30\%$.',
         r'Rank~6\newline Retains bold'),
        (r'\textbf{D}\newline Documented derivation',
         r'Training set is documented in the original publication as derived from the benchmark (e.g.\ S2450/S9028 from S2648).',
         r'Fallback flag\newline Excludes bold'),
        (r'\textbf{V}\newline Validation / calibration set',
         r'Rows used for checkpoint selection (capped val) or global parameter calibration (Rosetta \texttt{beta\_nov16}: Kellogg-2011 / Rocklin-2017).',
         r'Rank~7\newline Retains bold'),
        (r'\textbf{V?}\newline Val / test block ceiling',
         r"Rows belonging to IFUM's merged 86-domain validation/test block (exact validation vs.\ test assignment unpublished).",
         r'Rank~7\newline Retains bold'),
        (r'\textbf{\#}\newline Test equals training set',
         r"Benchmark is identical to or sourced from the model's training set (e.g.\ GeoDDG-3D on S8754; ESM3$\Delta G$ on MGnify).",
         r'Rank~1 (always wins)\newline Not a test result'),
        (r'\textbf{---}\newline No supervised overlap',
         r'Zero benchmark rows trigger any overlap class (M/m/P/H/h/V/D/\#) under the row-level and homology audit.',
         r'Clean\newline Retains bold'),
        (r'\textbf{n.a.}\newline Not audited / evaluated',
         r'Model was not evaluated on this benchmark or no separate leakage audit was run on this subset.',
         r'---'),
    ]

    cap_codes = (
        r'\textbf{Leakage Audit Code Definitions and Bolding Rules}. '
        r'Exact criteria, verification basis, and precedence for every leak code reported in '
        r'Tables~\ref{tab:si_leakage_audit_main}--\ref{tab:si_leakage_audit_supp} and in the Homology / Overlap columns of Tables S2--S6. '
        r'Fraction suffixes denote the proportion of audited benchmark rows in each class (e.g.\ .50 = 50\%, 1 = 100\%, $<$.001 = $<0.1\%$ with $\ge 1$ row). '
        r'Models with M, M?, m, P, H, D, or \# at $\ge 0.5\%$ of rows are marked $^*$ and excluded from clean bolding in comparison tables, '
        r'whereas distant homology (h) and validation/calibration flags (V, V?) remain eligible.'
    )

    lines_codes = [
        r'\begin{table}[H]',
        r'    \centering',
        f'    \\caption{{{cap_codes}}}',
        r'    \label{tab:si_leakage_code_definitions}',
        r'    \renewcommand{\arraystretch}{1.3}',
        r'    \resizebox{\textwidth}{!}{%',
        r'    \begin{tabular}{@{}p{4.6cm}p{7.5cm}p{3.9cm}}\toprule',
        r'        Code / Meaning & Audit Criterion & Precedence / Bolding \tabularnewline\midrule',
    ]
    for cm, crit, prec in code_rows:
        lines_codes.append(f'        \\raggedright {cm} & \\raggedright {crit} & \\raggedright {prec} \\tabularnewline')
    lines_codes.extend([
        r'    \bottomrule',
        r'    \end{tabular}',
        r'    }',
        r'    \par\bigskip',
        r'\end{table}',
        '',
    ])

    # Table S7d: Audited Model Training Inventories and Evidence Tiers (split into Main-Text & Supplementary-Only blocks)
    inv_main_rows = [
        ('Capped Retrains', 'ESM-MSR, SPURS, Mutate Everything, ThermoMPNN (all heads/stages)',
         r'172 Homology-Restricted MegaScale train domains (221,338 unique variants); validated on 23 capped-val domains.',
         'Row-level verified'),
        ('Rosetta', r'Rosetta \texttt{cartesian\_ddg} (\texttt{beta\_nov16\_cart})',
         r'20 reference energies + 1/2.94 scale factor tuned with Kellogg-2011 (1,210 muts / 75 PDB) \& Rocklin-2017.',
         'Calibration (V)'),
        ('GeoDDG-3D', 'GeoDDG-3D (FASPR)',
         r'Fine-tuned on S8754 (8,754 $\Delta\Delta G$ rows); encoder pretrained as GeoFitness on 74 DMS assays.',
         r'Row-level (S8754);\newline protein-level (DMS)'),
        (r'ESM3$\Delta G$', r'ESM3$\Delta G$ (MGnify fine-tune)',
         '960,216 MGnify Stability training sequences (60--80 aa; 0 identical sequences in external/MegaScale tests).',
         'Row-level verified'),
    ]
    inv_supp_rows = [
        ('ESMtherm', 'ESMtherm',
         r'MegaScale \texttt{K50\_dG} Dataset1+2 (527,785 seqs; 414 domains split 80/10/10 per seq + 47 test domains).',
         'Row-level verified'),
        ('IFUM', r'IFUM (WT backbone \& ESMFold)',
         r'MegaScale Dataset2 MMseqs2-30\% split: 322 train + 86 merged val/test domains (no public row list).',
         r'Protein-level ceiling\newline (M?, V?)'),
        ('DDGemb', 'DDGemb',
         'S2450 = S2648 minus 198 S669-homologous mutations, doubled with reverse variants (4,900 rows).',
         'Row-level verified'),
        ('DDMut', 'DDMut (deployed)',
         r'S9028 = S2648 + FireProtDB (9,028 single rows) $\cup$ SM1218 + SM444 (1,662 multi-mutant rows).',
         'Row-level verified'),
    ]

    cap_inv = (
        r'\textbf{Audited Model Training Inventories and Evidence Tiers}. '
        r'Training data sources, dataset sizes, and verification tiers underlying Tables~\ref{tab:si_leakage_audit_main}--\ref{tab:si_leakage_audit_supp}, '
        r'grouped into main-text models (top) and supplementary-only models (bottom). '
        r'Zero-shot models (ProSST, ProteinMPNN, ESM3-small-open [pLDDT$=1$, no cal., indep.], and ESM3-small/medium/large) use unsupervised pretraining corpora only and carry no supervised overlap; calibrated ESM-MSR ($\sigma=0$) falls under Capped Retrains.'
    )

    lines_inv = [
        r'\begin{table}[H]',
        r'    \centering',
        f'    \\caption{{{cap_inv}}}',
        r'    \label{tab:si_leakage_inventories}',
        r'    \renewcommand{\arraystretch}{1.3}',
        r'    \resizebox{\textwidth}{!}{%',
        r'    \begin{tabular}{@{}p{2.7cm}p{3.9cm}p{6.2cm}p{3.4cm}}\toprule',
        r'        Column & Models Covered & Training / Calibration Inventory & Evidence Tier \tabularnewline\midrule',
    ]
    for col, mods, inv_desc, ev in inv_main_rows:
        lines_inv.append(f'        \\raggedright {col} & \\raggedright {mods} & \\raggedright {inv_desc} & \\raggedright {ev} \\tabularnewline')
    lines_inv.append(r'        \midrule')
    for col, mods, inv_desc, ev in inv_supp_rows:
        lines_inv.append(f'        \\raggedright {col} & \\raggedright {mods} & \\raggedright {inv_desc} & \\raggedright {ev} \\tabularnewline')
    lines_inv.extend([
        r'    \bottomrule',
        r'    \end{tabular}',
        r'    }',
        r'    \par\bigskip',
        r'\end{table}',
        '',
    ])

    return write_tex('table_S7_leakage_audit_summary.tex', '\n'.join(lines_main + lines_supp + lines_codes + lines_inv))


# Uniform bootstrap replicate count for table captions (pre-pub default: 1,000;
# MUST be re-run uniformly at --B 10000 across all pipelines & tables before final publication).
B_REPORTED = 1000


def _apply_b_caption(tex: str, B: int) -> str:
    b_tex = f'{B:,}'.replace(',', '{,}')
    tex = tex.replace(r'$B=10{,}000$ on ProteinGym and Domainome; $B=1{,}000$ on MGnify and Rocklin', f'$B={b_tex}$')
    tex = tex.replace(r'$B=10{,}000$', f'$B={b_tex}$')
    return tex


def main() -> None:
    global B_REPORTED
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Uniform bootstrap count B reflected in captions (10000 for final publication)')
    args = ap.parse_args()
    B_REPORTED = int(args.B)
    extra_df = _load_extra_df()
    tobit_df = _load_tobit_df()
    print(f'Loaded {len(extra_df)} extra-model rows from {EXTRA_CSV.name} and {len(tobit_df)} Tobit-linked override rows from {TOBIT_CSV.name}')
    generated: list[Path] = []

    print('[0/7] Building Table S0 (Dataset Summary / tab:complexity_final)...')
    generated.append(build_table_s0_dataset_summary())

    print('[1/7] Building Tables S1a–S1b (Ablations: In-Distribution & OOD)...')
    generated.extend(build_table_s1_ablations())

    print('[2/7] Building Tables S2a–S2d (MegaScale All Models + Tobit Link + Homology Notes)...')
    generated.append(build_table_s2a_megascale_overall(extra_df, tobit_df))
    generated.append(build_table_s2b_megascale_doubles(extra_df, tobit_df))
    generated.append(build_table_s2c_megasplits(extra_df, tobit_df))
    generated.append(build_table_s2d_backbone_origin(extra_df, tobit_df))

    print('[3/7] Building Tables S3a–S3b (Epistasis Hierarchy & Calibration All Models + Tobit Link + Homology Notes)...')
    generated.extend(build_table_s3_epistasis(extra_df, tobit_df))

    print('[4/7] Building Table S4 (Vertical Multi-Page Thermostability Longtable: All 12 Sets x All 19 Models) & S4c...')
    generated.extend(build_table_s4_thermostability_longtable(extra_df, tobit_df))
    s4d_p = OUT_DIR / 'table_S4d_ptmul_additivity_counterfactual.tex'
    if s4d_p.exists():
        generated.append(s4d_p)

    print('[5/7] Building Tables S5a–S5c (Held-Out OOD All Models Longtable, ProteinGym Sigma & All-Model Category Breakdown)...')
    generated.extend(build_table_s5_heldout_ood(extra_df, tobit_df))

    print('[6/7] Building Tables S6a–S6b (NDCG@96, Property Gain & Practical Screening + Tobit Link + Homology Notes)...')
    generated.extend(build_table_s6_screening_and_ndcg(extra_df, tobit_df))

    print('[7/7] Building Table S7 (Full Leakage Audit Summary Matrix + Code & Inventory Key)...')
    generated.append(build_table_s7_leakage_audit_summary())

    # Remove superseded horizontal thermostability files if present
    for old_f in ('table_S4a_thermostability_part1.tex', 'table_S4b_thermostability_part2.tex', 'table_S1_ablations_summary.tex'):
        old_p = OUT_DIR / old_f
        if old_p.exists():
            old_p.unlink()

    for gp in generated:
        gp.write_text(_apply_b_caption(gp.read_text(encoding='utf-8'), B_REPORTED), encoding='utf-8')

    combined_parts = [
        '% Copy-pastable SI LaTeX tables (requires \\usepackage{booktabs,longtable,float,graphicx,amsmath,xcolor})\n'
    ]
    for p in generated:
        combined_parts.append(f'% ==================== {p.name} ====================\n')
        combined_parts.append(p.read_text(encoding='utf-8'))
        combined_parts.append('\n')
    all_tex = OUT_DIR / 'all_si_tables.tex'
    all_tex.write_text('\n'.join(combined_parts), encoding='utf-8')

    print(f'\nDone! Wrote {len(generated)} individual .tex files + {all_tex.name} to {OUT_DIR}')
    for p in generated:
        print(' ', p)


if __name__ == '__main__':
    main()

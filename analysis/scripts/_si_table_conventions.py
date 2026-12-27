#!/usr/bin/env python3
"""Shared single source of truth for ESM-MSR Supplementary Information LaTeX tables.

Provides standardized:
  - 6-group model ordering, classification, and italic sub-table headers (with n=3 seeds)
  - ESM-MSR & ESMC-MSR variant filtering and canonical display names
  - Compact typography for mean +/- SD, p-values (B=1,000), missing markers, and coverage badges
  - Unified leak-flag lookup reading analysis/reference/leak_audit_matrix.csv (incl. UniStab)
  - Unified clean bolding across Groups 1-6 (excluding leaked '*' and reference/oracle rows)
  - Concise standardized caption builders and booktabs/longtable renderers
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

# --------------------------------------------------------------------------------------
# Paths (strictly anchored to this worktree / repo checkout)
# --------------------------------------------------------------------------------------
WORKTREE_ROOT = Path(__file__).resolve().parents[2]
REF_DIR = WORKTREE_ROOT / 'analysis' / 'reference'
SUPP_DIR = WORKTREE_ROOT / 'analysis' / 'results' / '00_supplementary_figs'
SUPP_SRC = SUPP_DIR / 'source_data'
TABLES_DIR = SUPP_DIR / 'tables'

# --------------------------------------------------------------------------------------
# Missing-value markers & coverage badges (Master Design Contract #5)
# --------------------------------------------------------------------------------------
MISSING_NA = '---'   # Structural N/A or self-comparison p-value ONLY
MISSING_NE = 'n.e.'  # Applicable model not evaluated on this benchmark
MISSING_ND = 'n.d.'  # Closed-source / undisclosed metadata (e.g. closed web server params)

DEFAULT_B = 1000


def tex_escape(s: str) -> str:
    """Escape plain/Unicode text into compile-safe LaTeX."""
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
        '±': r'$\pm$',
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
            .replace('<=', r'$\le$')
            .replace('>=', r'$\ge$')
            .replace('<', r'$<$')
            .replace('>', r'$>$')
        )
    return '$'.join(parts)


def fmt_cov_badge(k: int | str, n: int | str | None = None) -> str:
    """Uniform orange superscript badge for partial coverage or partial seed counts."""
    label = f'{k}/{n}' if n is not None else str(k)
    return rf'\textsuperscript{{\textcolor{{orange!85!black}}{{\textbf{{{tex_escape(label)}}}}}}}'


def fmt_val_sd(
    mean: float | None,
    sd: float | None = None,
    digits: int = 3,
    *,
    bold: bool = False,
    compact: bool = True,
    signed: bool = False,
    suffix: str = '',
    missing: str = MISSING_NA,
) -> str:
    """Format a scalar or compact mean +/- SD cell for LaTeX tables.

    Compact mode strips leading zero on SD < 1.0 and uses tight math ``${\\pm}$``
    (e.g. ``0.832${\\pm}$.002``) to keep wide multi-column tables readable.
    """
    if mean is None or (isinstance(mean, float) and not math.isfinite(mean)):
        return missing
    mv = float(mean)
    if abs(mv) < 0.5 * (10.0 ** (-digits)):
        mv = 0.0
    fmt = f'{{:+.{digits}f}}' if signed else f'{{:.{digits}f}}'
    m_s = fmt.format(mv)
    if m_s.startswith('-'):
        m_s = '$-$' + m_s[1:]
    if sd is not None and isinstance(sd, (int, float)) and math.isfinite(float(sd)):
        sv = abs(float(sd))
        sd_s = f'{sv:.{digits}f}'
        if compact and sd_s.startswith('0.'):
            sd_s = sd_s[1:]  # '.002'
        core = f'{m_s}$\\!{{\\pm}}\\!${sd_s}' if compact else f'{m_s} $\\pm$ {sd_s}'
    else:
        core = m_s
    core = f'{core}{suffix}'
    return f'\\textbf{{{core}}}' if bold else core


def fmt_p(p: float | None, B: int = DEFAULT_B, *, missing: str = MISSING_NA) -> str:
    """Format a bootstrap p-value cleanly with exact 1/(B+1) resolution floor."""
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return missing
    pv = float(p)
    floor = 1.0 / (float(B) + 1.0)
    if pv <= floor * 1.05:
        if B >= 9999:
            return r'$<10^{-4}$'
        if B >= 999:
            return r'$<10^{-3}$'
        if B >= 99:
            return r'$<0.01$'
        return f'$<{floor:.4f}$'
    if pv < 1e-4:
        return r'$<10^{-4}$'
    if pv < 1e-3:
        return f'{pv:.4f}'
    if pv >= 0.9995:
        return '1.000'
    return f'{pv:.3f}'


def fmt_delta_ci(
    lo: float | None,
    hi: float | None,
    digits: int = 3,
    *,
    missing: str = MISSING_NA,
) -> str:
    """Format a two-sided paired 95% bootstrap CI on Δρ compactly without leading zeros.

    Examples: ``$[+.012, +.051]$``, ``$[-.085, -.045]$``, ``$[+1.012, +1.084]$``.
    """
    if (
        lo is None
        or hi is None
        or not isinstance(lo, (int, float))
        or not isinstance(hi, (int, float))
        or not (math.isfinite(float(lo)) and math.isfinite(float(hi)))
    ):
        return missing

    def _tok(v: float) -> str:
        rv = round(float(v), digits)
        if abs(rv) < 0.5 * (10.0 ** (-digits)):
            rv = 0.0
        sign = '-' if rv < 0 else '+'
        mag = f'{abs(rv):.{digits}f}'
        if mag.startswith('0.'):
            mag = mag[1:]
        return f'{sign}{mag}'

    return f'$[{_tok(float(lo))}, {_tok(float(hi))}]$'


# --------------------------------------------------------------------------------------
# 6-Group Model Hierarchy, Variant Rules & Canonical Ordering (Contract #1, #2, #3)
# --------------------------------------------------------------------------------------
GROUPS: dict[int, str] = {
    1: r'ESM-MSR ($n=3$ seeds)',
    2: r'ESMC-MSR ($n=3$ seeds)',
    3: r'Zero-shot ESM models',
    4: r'Other zero-shot models',
    5: r'Other transfer learning models ($n=3$ seeds)',
    6: r'All other models',
}
GROUP_REF = 7  # Trailing Oracle / floor-ceiling reference rows (no group banner)

ESMC_MSR_FOUR: tuple[str, ...] = (
    'ESMC-600M-MSR',
    'ESMC-600M-MSR σ=0.5',
    'ESMC-6B-MSR',
    'ESMC-6B-MSR σ=0.5',
)

# Strictly excluded models (analysis-conventions.md Rule 5 & 12, Contract #1 & #3)
# Note: Published ThermoMPNN(-D) and SPURS(-multi) are allowed ONLY on Canonical MegaScale
# tables when `allow_published_canonical=True` (paired directly below our canonical retrains).
PUBLISHED_CANONICAL_KEYS: frozenset[str] = frozenset({
    'ThermoMPNN (published)',
    'ThermoMPNN-D (published)',
    'SPURS (published)',
    'SPURS-multi (published)',
})

EXCLUDED_MODEL_KEYS: frozenset[str] = frozenset({
    'spurs published', 'spurs (published)', 'spurs published*', 'spurs, published',
    'spurs-multi published', 'spurs-multi (published)', 'spurs-multi, published',
    'thermompnn published', 'thermompnn published*', 'thermompnn (published)', 'thermompnn, published',
    'thermompnn-d published', 'thermompnn-d (published)', 'thermompnn-d, published',
    'esmc-300m-msr', 'esmc-300m-msr σ=0.5', 'esmc-300m-msr σ=0',
    'esmc-600m-msr σ=0', 'esmc-6b-msr σ=0', 'esmc-msr σ=0',
    'final_p0_mse', 'final_p0_naive', 'final_p0_bestabl',
    'final_p0_res_mt', 'final_p0_mlp_probe_reg',
})

# Normalization map from raw/legacy keys -> canonical internal key
_RAW_TO_CANON_KEY: dict[str, str] = {
    'ESM-MSR (σ=1)': 'ESM-MSR',
    'ESM-MSR (WT-only default)': 'ESM-MSR',
    'ESM-MSR (Dual-view default)': 'ESM-MSR',
    'ESM-MSR (WT-view)': 'ESM-MSR',
    'ESM-MSR WT-view': 'ESM-MSR',
    'ESM-MSR (Dual-view)': 'ESM-MSR (Dual-view always)',
    'ESM-MSR Dual-View (incl. singles)': 'ESM-MSR (Dual-view always)',
    'ESM-MSR Dual-view (incl. singles)': 'ESM-MSR (Dual-view always)',
    'ESM-MSR (WT only)': 'ESM-MSR (WT-view only)',
    'ESM-MSR ctx ctrl': 'ESM-MSR (context control)',
    'ESM-MSR σ=0.5': 'ESM-MSR σ=0.5',
    r'ESM-MSR ($\sigma$=0.5)': 'ESM-MSR σ=0.5',
    r'ESM-MSR ($\sigma=0.5$)': 'ESM-MSR σ=0.5',
    'ESM-MSR σ=0': 'ESM-MSR σ=0',
    r'ESM-MSR ($\sigma$=0)': 'ESM-MSR σ=0',
    r'ESM-MSR ($\sigma=0$)': 'ESM-MSR σ=0',
    'ESMC-MSR': 'ESMC-600M-MSR',
    'ESMC-MSR σ=0.5': 'ESMC-600M-MSR σ=0.5',
    r'ESMC-600M-MSR ($\sigma$=0.5)': 'ESMC-600M-MSR σ=0.5',
    r'ESMC-600M-MSR ($\sigma=0.5$)': 'ESMC-600M-MSR σ=0.5',
    r'ESMC-6B-MSR ($\sigma$=0.5)': 'ESMC-6B-MSR σ=0.5',
    r'ESMC-6B-MSR ($\sigma=0.5$)': 'ESMC-6B-MSR σ=0.5',
    'ESM-MSR (indep. mask.) (WT-view)': 'ESM-MSR (indep. mask., WT-view)',
    'ESM-MSR σ=0.5 (WT-view)': 'ESM-MSR (σ=0.5, WT-view)',
    r'ESM-MSR ($\sigma$=0.5) (WT-view)': 'ESM-MSR (σ=0.5, WT-view)',
    r'ESM-MSR ($\sigma=0.5$) (WT-view)': 'ESM-MSR (σ=0.5, WT-view)',
    'MutateEverything': 'Mutate Everything',
    'MutateEverything Stage 1': 'Mutate Everything (Stage 1)',
    'MutateEverything Stage 2': 'Mutate Everything (Stage 2)',
    'ThermoMPNN published': 'ThermoMPNN (published)',
    'ThermoMPNN, published': 'ThermoMPNN (published)',
    'ThermoMPNN, published (3 ensemble members)': 'ThermoMPNN (published)',
    'ThermoMPNN-D published': 'ThermoMPNN-D (published)',
    'ThermoMPNN-D, published': 'ThermoMPNN-D (published)',
    'ThermoMPNN-D, published (3 ensemble members)': 'ThermoMPNN-D (published)',
    'SPURS published': 'SPURS (published)',
    'SPURS, published': 'SPURS (published)',
    'SPURS-multi published': 'SPURS-multi (published)',
    'SPURS-multi, published': 'SPURS-multi (published)',
    'ESM3dG': 'ESM3ΔG',
    r'ESM3$\Delta G$': 'ESM3ΔG',
    r'ESM3$\Delta$G': 'ESM3ΔG',
    'ProSST published': 'ProSST',
    'Top 96 per Domain': 'Oracle (top 96 per domain)',
}

# Exact within-group canonical rank
_CANON_RANK_LIST: tuple[tuple[int, str], ...] = (
    # Group 1: ESM-MSR
    (1, 'ESM-MSR'),
    (1, 'ESM-MSR (unlinked)'),
    (1, 'ESM-MSR (Tobit-linked)'),
    (1, 'ESM-MSR (Dual-view always)'),
    (1, 'ESM-MSR (WT-view only)'),
    (1, 'ESM-MSR (indep. mask.)'),
    (1, 'ESM-MSR (indep. mask., WT-view)'),
    (1, 'ESM-MSR σ=0.5'),
    (1, 'ESM-MSR (σ=0.5, WT-view)'),
    (1, 'ESM-MSR σ=0'),
    (1, 'ESM-MSR (context control)'),
    # Group 2: ESMC-MSR (exactly 4 variants)
    (2, 'ESMC-600M-MSR'),
    (2, 'ESMC-600M-MSR σ=0.5'),
    (2, 'ESMC-6B-MSR'),
    (2, 'ESMC-6B-MSR σ=0.5'),
    # Group 3: Zero-shot ESM models
    (3, 'ESM3-small-open'),
    (3, 'ESM3-small'),
    (3, 'ESM3-medium'),
    (3, 'ESM3-large'),
    (3, 'ESMC-600M'),
    (3, 'ESMC-6B'),
    # Group 4: Other zero-shot models
    (4, 'ProteinMPNN'),
    (4, 'ProSST'),
    (4, 'ProSST (additive, published)'),
    (4, 'ProSST (additive, reproduced)'),
    (4, 'ProSST (dual-view, unmasked)'),
    # Group 5: Other transfer learning models (n=3 seeds)
    (5, 'Mutate Everything'),
    (5, 'Mutate Everything (Stage 1)'),
    (5, 'Mutate Everything (Stage 2)'),
    (5, 'ThermoMPNN'),
    (5, 'ThermoMPNN (published)'),
    (5, 'ThermoMPNN-D'),
    (5, 'ThermoMPNN-D (published)'),
    (5, 'ThermoMPNN / -D'),
    (5, 'SPURS'),
    (5, 'SPURS (published)'),
    (5, 'SPURS-multi'),
    (5, 'SPURS-multi (published)'),
    (5, 'SPURS / -multi'),
    # Group 6: All other models
    (6, 'UniStab'),
    (6, 'GeoDDG-3D'),
    (6, 'ESM3ΔG'),
    (6, 'Rosetta'),
    (6, 'DDGemb'),
    (6, 'DDMut'),
    (6, 'ESMtherm'),
    (6, 'IFUM'),
    (6, 'IFUM (WT backbone)'),
    (6, 'IFUM (ESMFold)'),
    # Group 7: Reference / Oracle / Ceiling
    (7, 'Oracle (top 96 per domain)'),
    (7, '−dG_add (floor ceiling)'),
    (7, 'Experimental additive oracle'),
    (7, 'Experimental epistasis alone'),
)

_KEY_TO_GROUP: dict[str, int] = {k: g for g, k in _CANON_RANK_LIST}
_KEY_TO_IDX: dict[str, int] = {k: i for i, (_, k) in enumerate(_CANON_RANK_LIST)}


def _strip_latex_name(name: str) -> str:
    s = str(name).strip()
    s = re.sub(r'\\textsuperscript\{.*\}', '', s)
    s = s.replace('$^*$', '').replace('*', '').strip()
    s = re.sub(r'\$\\sigma\$?\s*=\s*', 'σ=', s)
    s = re.sub(r'\$\\Delta\s*G\$', 'ΔG', s)
    s = s.replace(r'\ ', ' ')
    return re.sub(r'\s+', ' ', s).strip()


def normalize_model_key(name: str) -> str:
    """Map raw CSV/LaTeX model name to its canonical internal key."""
    s = str(name).strip()
    if s in _RAW_TO_CANON_KEY:
        return _RAW_TO_CANON_KEY[s]
    s_clean = _strip_latex_name(s)
    if s_clean in _RAW_TO_CANON_KEY:
        return _RAW_TO_CANON_KEY[s_clean]
    # Strip legacy view suffixes from zero-shot ESM3-small-open CSV labels
    if s_clean.startswith('ESM3-small-open') and s_clean != 'ESM3-small-open':
        tail = s_clean[len('ESM3-small-open'):].strip(' ()')
        if tail.lower() in ('wt-view', 'dual-view', 'wt / dual-view'):
            return 'ESM3-small-open'
    # Handle "(Dual-view)" vs "(WT-view)" suffixes on ESMC-MSR if passed
    if s_clean.startswith('ESMC-600M-MSR') and 'σ=0.5' in s_clean:
        return 'ESMC-600M-MSR σ=0.5'
    if s_clean.startswith('ESMC-6B-MSR') and 'σ=0.5' in s_clean:
        return 'ESMC-6B-MSR σ=0.5'
    return s_clean


def is_published_canonical_comparator(name: str) -> bool:
    """Return True for published ThermoMPNN(-D) and SPURS(-multi) comparators."""
    key = normalize_model_key(name)
    if key in PUBLISHED_CANONICAL_KEYS:
        return True
    low = _strip_latex_name(name).lower()
    return 'published' in low and ('spurs' in low or 'thermompnn' in low)


def is_excluded_model(name: str, *, allow_published_canonical: bool = False) -> bool:
    """Return True for banned models (SPURS/ThermoMPNN published on HR, 300M, ESMC σ=0, demoted ablations)."""
    if allow_published_canonical and is_published_canonical_comparator(name):
        return False
    low = _strip_latex_name(name).lower()
    if low in EXCLUDED_MODEL_KEYS:
        return True
    if 'published' in low and ('spurs' in low or 'thermompnn' in low):
        return True
    if 'esmc-300m' in low:
        return True
    if low.startswith('esmc-') and 'msr' in low and ('σ=0' in low or 'sigma=0' in low) and '0.5' not in low:
        return True
    return False


def model_group(name: str) -> int:
    """Return canonical group id (1..6, or 7 for reference/oracle rows)."""
    key = normalize_model_key(name)
    if key in _KEY_TO_GROUP:
        return _KEY_TO_GROUP[key]
    low = key.lower()
    if low.startswith('esm-msr'):
        return 1
    if low.startswith('esmc-') and 'msr' in low:
        return 2
    if low.startswith(('esm3-', 'esmc-')) and 'Δg' not in low and 'dg' not in low and 'msr' not in low:
        return 3
    if low.startswith(('proteinmpnn', 'prosst')):
        return 4
    if low.startswith(('mutate everything', 'mutateeverything', 'thermompnn', 'spurs')):
        return 5
    if any(t in low for t in ('oracle', 'ceiling', 'experimental additive', 'experimental epistasis', 'dg_add')):
        return 7
    return 6


def canonical_sort_key(name: str, msr_first: str | None = None) -> tuple[int, int, str]:
    """Sort key enforcing strict 6-group hierarchy and canonical within-group order."""
    key = normalize_model_key(name)
    if msr_first is not None and (name == msr_first or key == normalize_model_key(msr_first)):
        return (1, -1, key)
    grp = model_group(key)
    idx = _KEY_TO_IDX.get(key, 999)
    return (grp, idx, key)


def sort_models_canonical(models: Iterable[str], msr_first: str | None = None) -> list[str]:
    return sorted(models, key=lambda m: canonical_sort_key(m, msr_first=msr_first))


def format_group_header(
    group_id: int,
    n_cols: int,
    *,
    canonical: bool = False,
    has_6b_2of3: bool = False,
    longtable_nobreak: bool = False,
) -> str:
    """Return italic \\multicolumn sub-table header row for Groups 1-6."""
    title = GROUPS[group_id]
    if group_id == 2 and has_6b_2of3:
        title = r'ESMC-MSR ($n=3$ seeds; 6B: $n=2$)'
    elif group_id == 5 and canonical:
        title = r'Other transfer learning models ($n=3$ seeds; SPURS pub.: $n=1$)'
    end = r'\\*' if longtable_nobreak else r'\\'
    return f'\\multicolumn{{{n_cols}}}{{@{{}}l}}{{\\textit{{{title}}}}} {end}'


def append_grouped_row(
    body_rows: list[str],
    prev_group: int | None,
    model_name: str,
    row_tex: str,
    *,
    n_cols: int,
    canonical: bool = False,
    has_6b_2of3: bool = False,
    longtable_nobreak: bool = False,
) -> int:
    """Append a data row with automatic \\midrule + italic 6-group header transitions."""
    grp = model_group(model_name)
    if grp != prev_group:
        if prev_group is not None:
            body_rows.append(r'\midrule')
        if grp in GROUPS:
            body_rows.append(
                format_group_header(
                    grp,
                    n_cols,
                    canonical=canonical,
                    has_6b_2of3=has_6b_2of3,
                    longtable_nobreak=longtable_nobreak,
                )
            )
    body_rows.append(row_tex)
    return grp


def filter_esm_msr_variants(
    models: Iterable[str],
    *,
    has_singles: bool = True,
    has_multis: bool = True,
    allow_unlinked: bool = False,
    is_epistasis: bool = False,
    allow_sigma0: bool = False,
    allow_published_canonical: bool = False,
) -> list[str]:
    """Filter model list to enforce Master Contract #1-#3 variant rules.

    Removes banned models (SPURS/ThermoMPNN published unless ``allow_published_canonical=True``,
    300M, ESMC σ=0), removes ``context control`` unless ``is_epistasis=True``, removes
    ``ESM-MSR (σ=0)`` unless ``allow_sigma0=True``, and removes redundant Dual-view/WT-view/unlinked
    ESM-MSR rows when identical to deployed ``ESM-MSR``.
    """
    out: list[str] = []
    for m in models:
        if is_excluded_model(m, allow_published_canonical=allow_published_canonical):
            continue
        key = normalize_model_key(m)
        if key == 'ESM-MSR (context control)' and not is_epistasis:
            continue
        if key in ('ESM-MSR σ=0', 'ESM-MSR σ=0 WT-view') and not allow_sigma0:
            continue
        if key in ('ESM-MSR (unlinked)', 'ESM-MSR (Tobit-linked)') and not allow_unlinked:
            continue
        if key == 'ESM-MSR (Dual-view always)' and not has_singles:
            continue
        if key == 'ESM-MSR (WT-view only)' and not has_multis:
            continue
        out.append(m)
    return out


def standardize_model_name(
    name: str,
    *,
    leaked: bool = False,
    cov_badge: tuple[int, int] | None = None,
    wt_fallback_note: bool = False,
) -> str:
    """Format a model's canonical LaTeX row label (with optional '*' leak marker & badge)."""
    key = normalize_model_key(name)
    display_map: dict[str, str] = {
        'ESM-MSR': 'ESM-MSR',
        'ESM-MSR (unlinked)': 'ESM-MSR (unlinked)',
        'ESM-MSR (Tobit-linked)': 'ESM-MSR (Tobit-linked)',
        'ESM-MSR (Dual-view always)': 'ESM-MSR (Dual-view always)',
        'ESM-MSR (WT-view only)': 'ESM-MSR (WT-view only)',
        'ESM-MSR (indep. mask.)': 'ESM-MSR (indep. mask.)',
        'ESM-MSR (indep. mask., WT-view)': 'ESM-MSR (indep. mask., WT-view)',
        'ESM-MSR σ=0.5': r'ESM-MSR ($\sigma=0.5$)',
        'ESM-MSR (σ=0.5, WT-view)': r'ESM-MSR ($\sigma=0.5$, WT-view)',
        'ESM-MSR σ=0': r'ESM-MSR ($\sigma=0$)',
        'ESM-MSR (context control)': 'ESM-MSR (context control)',
        'ESMC-600M-MSR': 'ESMC-600M-MSR',
        'ESMC-600M-MSR σ=0.5': r'ESMC-600M-MSR ($\sigma=0.5$)',
        'ESMC-6B-MSR': 'ESMC-6B-MSR',
        'ESMC-6B-MSR σ=0.5': r'ESMC-6B-MSR ($\sigma=0.5$)',
        'ESM3-small-open': 'ESM3-small-open',
        'ESM3-small': 'ESM3-small',
        'ESM3-medium': 'ESM3-medium',
        'ESM3-large': 'ESM3-large',
        'ESMC-600M': 'ESMC-600M',
        'ESMC-6B': 'ESMC-6B',
        'ProteinMPNN': 'ProteinMPNN',
        'ProSST': 'ProSST',
        'ProSST (additive, published)': 'ProSST (additive, published)',
        'ProSST (additive, reproduced)': 'ProSST (additive, reproduced)',
        'ProSST (dual-view, unmasked)': 'ProSST (dual-view, unmasked)',
        'Mutate Everything': 'Mutate Everything',
        'Mutate Everything (Stage 1)': 'Mutate Everything (Stage 1)',
        'Mutate Everything (Stage 2)': 'Mutate Everything (Stage 2)',
        'ThermoMPNN': 'ThermoMPNN',
        'ThermoMPNN (published)': 'ThermoMPNN (published)',
        'ThermoMPNN-D': 'ThermoMPNN-D',
        'ThermoMPNN-D (published)': 'ThermoMPNN-D (published)',
        'ThermoMPNN / -D': 'ThermoMPNN / -D',
        'SPURS': 'SPURS',
        'SPURS (published)': 'SPURS (published)',
        'SPURS-multi': 'SPURS-multi',
        'SPURS-multi (published)': 'SPURS-multi (published)',
        'SPURS / -multi': 'SPURS / -multi',
        'UniStab': 'UniStab',
        'GeoDDG-3D': 'GeoDDG-3D',
        'ESM3ΔG': r'ESM3$\Delta G$',
        'Rosetta': 'Rosetta',
        'DDGemb': 'DDGemb',
        'DDMut': 'DDMut',
        'ESMtherm': 'ESMtherm',
        'IFUM': 'IFUM',
        'IFUM (WT backbone)': 'IFUM (WT backbone)',
        'IFUM (ESMFold)': 'IFUM (ESMFold)',
        'Oracle (top 96 per domain)': 'Oracle (top 96 per domain)',
        '−dG_add (floor ceiling)': r'$-\Delta G_{\mathrm{add}}$ (floor ceiling)',
    }
    disp = display_map.get(key, tex_escape(key))
    if wt_fallback_note:
        disp += r'$^\dagger$'
    if leaked:
        disp += r'$^*$'
    if cov_badge is not None:
        disp += fmt_cov_badge(cov_badge[0], cov_badge[1])
    return disp


def is_bold_ineligible_reference(name: str) -> bool:
    """Return True ONLY for non-model references/oracles/context-control excluded from bolding."""
    key = normalize_model_key(name)
    if model_group(key) == GROUP_REF:
        return True
    if key == 'ESM-MSR (context control)':
        return True
    return False


# --------------------------------------------------------------------------------------
# Unified Leak-Flag Lookup (Contract #6; supports UniStab + Canonical thermostability)
# --------------------------------------------------------------------------------------
class LeakAuditIndex:
    """Read-only lookup over analysis/reference/leak_audit_matrix.csv + canonical audit."""

    def __init__(self) -> None:
        self.inv_map: dict[tuple[str, str], str] = {}
        self.has_unistab_inv: bool = False
        self.reload()

    def reload(self) -> None:
        self.inv_map.clear()
        lam_p = REF_DIR / 'leak_audit_matrix.csv'
        if lam_p.exists():
            lam = pd.read_csv(lam_p)
            for _, r in lam.iterrows():
                inv = str(r['inventory']).strip()
                ds = str(r['dataset']).strip()
                code = '' if pd.isna(r['code']) else str(r['code']).strip()
                if code in ('–', '-', '---', 'nan', ''):
                    code = ''
                self.inv_map[(inv, ds)] = code
        canon_p = SUPP_SRC / '_canonical_megascale_leak_audit.csv'
        if canon_p.exists():
            cam = pd.read_csv(canon_p)
            for _, r in cam.iterrows():
                inv = str(r['inventory']).strip()
                ds = str(r['dataset']).strip()
                code = '' if pd.isna(r['code']) else str(r['code']).strip()
                if code in ('–', '-', '---', 'nan', ''):
                    code = ''
                # Do not clobber explicit rows already in leak_audit_matrix if richer
                self.inv_map.setdefault((inv, ds), code)
        self.has_unistab_inv = any(inv == 'unistab' for inv, _ in self.inv_map)

    def inventory_for(self, model: str, *, canonical_megascale: bool = False) -> str:
        key = normalize_model_key(model)
        grp = model_group(key)
        if grp in (3, 4, GROUP_REF):
            return 'corpus'
        if grp in (1, 2, 5):
            return 'esm_msr_mega' if canonical_megascale else 'esm_msr_capped'
        if key == 'UniStab':
            return 'unistab' if self.has_unistab_inv else 'esm_msr_mega'
        if key == 'GeoDDG-3D':
            return 'geoddg_s8754'
        if key == 'ESM3ΔG':
            return 'esm3dg_mgnify'
        if key == 'Rosetta':
            return 'rosetta_beta_nov16'
        if key == 'DDGemb':
            return 'ddgemb_s2450'
        if key == 'DDMut':
            return 'ddmut'
        if key == 'ESMtherm':
            return 'esmtherm'
        if key in ('IFUM', 'IFUM (WT backbone)', 'IFUM (ESMFold)'):
            return 'ifum'
        return 'other'

    @staticmethod
    def _code_triggers_leak(code: str) -> bool:
        """True iff code contains #, D, or summed M/M?/m/P/H fraction >= 0.5%."""
        if not code:
            return False
        if re.search(r'(^|\s)(#|D(?:\s|$))', code):
            return True
        ov_frac = 0.0
        for m_tok in re.finditer(r'(?:^|\s)(?:M\??|m|P|H)(<\.\d+|\.\d+|1\b)', code):
            v = m_tok.group(1)
            ov_frac += (0.5 * float(v[1:])) if v.startswith('<') else float(v)
        return ov_frac >= 0.005

    def lookup_code(
        self,
        model: str,
        dataset: str,
        *,
        canonical_megascale: bool = False,
    ) -> str:
        inv = self.inventory_for(model, canonical_megascale=canonical_megascale)
        if inv == 'corpus':
            return ''
        ds_norm = {
            'tsuboyama_capped_test': 'tsu_capped_test',
            'megascale_capped_test': 'tsu_capped_test',
            'megascale_hr': 'tsu_capped_test',
            'megascale_canonical': 'tsuboyama_mega_test',
            'mega_splits_test': 'tsuboyama_mega_test',
            'domainome_heldout': 'domainome_low_id',
            'domainome': 'domainome_low_id',
            'proteingym_heldout': 'PG avg',
            'proteingym': 'PG avg',
            'pgym': 'PG avg',
            'rocklin': 'rocklin_denovo',
        }.get(dataset.strip().lower(), dataset.strip())

        if ds_norm in ('mgnify', 'mgnify_hr_heldout'):
            for k in ('mgnify_hr_heldout', 'mgnify'):
                if (inv, k) in self.inv_map:
                    return self.inv_map[(inv, k)]
            if inv == 'esm3dg_mgnify':
                return 'M.55 P.44 #'
            if inv in ('esmtherm', 'ifum'):
                return 'M?'  # Unfiltered MegaScale
            return ''
        if ds_norm in ('rocklin_denovo', 'rocklin_hr_heldout'):
            for k in ('rocklin_hr_heldout', 'rocklin_denovo'):
                if (inv, k) in self.inv_map:
                    return self.inv_map[(inv, k)]
            if inv == 'esm3dg_mgnify':
                return 'H.01'
            if inv in ('esmtherm', 'ifum'):
                return 'M?'
            return ''
        if ds_norm in ('ptmulc', 'm1261c'):
            if (inv, ds_norm) in self.inv_map:
                return self.inv_map[(inv, ds_norm)]
            return self.inv_map.get((inv, ds_norm[:-1]), '')
        if ds_norm in ('domainome_low_id', 'PG avg'):
            hr_k = 'domainome_hr_heldout' if ds_norm == 'domainome_low_id' else 'proteingym_hr_heldout'
            if (inv, hr_k) in self.inv_map:
                return self.inv_map[(inv, hr_k)]
            if inv in ('esm_msr_mega', 'unistab') and ('esm_msr_mega', hr_k) in self.inv_map:
                return self.inv_map[('esm_msr_mega', hr_k)]
        return self.inv_map.get((inv, ds_norm), self.inv_map.get((inv, ds_norm.lower()), ''))

    def is_leaked(
        self,
        model: str,
        dataset: str,
        *,
        canonical_megascale: bool = False,
    ) -> bool:
        """Return True if (model, dataset) carries documented training overlap ('*' flag)."""
        inv = self.inventory_for(model, canonical_megascale=canonical_megascale)
        if inv == 'corpus':
            return False
        ds_l = dataset.strip().lower()

        # On Canonical MegaScale test itself, models trained on mega_splits share the
        # split's internal train-to-test homology (P.06 H.22 h.09) and remain clean-bold eligible.
        if ds_l in ('tsuboyama_mega_test', 'megascale_canonical', 'mega_splits_test'):
            if inv in ('esm_msr_mega', 'unistab'):
                return False
            if inv == 'rosetta_beta_nov16':
                return False
            code = self.lookup_code(model, 'tsuboyama_mega_test', canonical_megascale=canonical_megascale)
            return self._code_triggers_leak(code)

        # Mutually held-out external subsets have zero MegaScale overlap by construction
        if ds_l.endswith('_mutually_heldout') or ds_l in ('m1261c_mnh', 'ptmulc_mnh'):
            if inv in ('esm_msr_capped', 'esm_msr_mega', 'unistab'):
                return False
            base = ds_l.replace('_mutually_heldout', '').replace('_mnh', '')
            return self.is_leaked(model, base, canonical_megascale=False)

        # HR-held-out OOD datasets have zero HR-MegaScale overlap by 4-part filter
        if inv == 'esm_msr_capped' and ds_l in (
            'domainome', 'domainome_heldout', 'domainome_low_id',
            'proteingym', 'proteingym_heldout', 'pgym', 'pg avg',
            'mgnify', 'mgnify_hr_heldout', 'rocklin', 'rocklin_denovo', 'rocklin_hr_heldout',
        ):
            return False

        # External OOD special rules
        if ds_l in ('proteingym', 'proteingym_heldout', 'pgym', 'pg avg'):
            if inv in ('geoddg_s8754', 'esm3dg_mgnify', 'esmtherm', 'ifum', 'unistab', 'esm_msr_mega'):
                return True
            return False
        if ds_l in ('mgnify', 'mgnify_hr_heldout', 'rocklin', 'rocklin_denovo', 'rocklin_hr_heldout'):
            code = self.lookup_code(model, ds_l, canonical_megascale=canonical_megascale)
            if code:
                return self._code_triggers_leak(code)
            if inv == 'esm3dg_mgnify':
                return True
            return False

        # Fig 3d pooled 12-set external thermostability (leaked if leaked on any of the 12 sets)
        if ds_l in ('pareto_thermo_12', 'thermo_12_pooled', 'ext12_pooled'):
            if inv == 'esm_msr_capped' or inv == 'rosetta_beta_nov16':
                return False
            if inv in ('esm_msr_mega', 'unistab', 'geoddg_s8754', 'esm3dg_mgnify', 'ddgemb_s2450', 'ddmut', 'esmtherm', 'ifum'):
                return True
            return False

        code = self.lookup_code(model, dataset, canonical_megascale=canonical_megascale)
        return self._code_triggers_leak(code)


LEAK_INDEX = LeakAuditIndex()


def is_leaked(model: str, dataset: str, *, canonical_megascale: bool = False) -> bool:
    """Module-level convenience wrapper around LEAK_INDEX.is_leaked."""
    return LEAK_INDEX.is_leaked(model, dataset, canonical_megascale=canonical_megascale)


# --------------------------------------------------------------------------------------
# Unified Clean Bolding Helper (Contract #6)
# --------------------------------------------------------------------------------------
def bold_best_clean(
    rows: Sequence[dict[str, Any]],
    value_key: str,
    *,
    higher_is_better: bool = True,
    decimals: int = 3,
    leaked_key: str = 'leaked',
    model_key: str = 'model',
    exclude_mask: Sequence[bool] | None = None,
) -> set[int]:
    """Return indices of best clean (non-leaked, non-reference) row(s) after rounding."""
    eligible: list[tuple[int, float]] = []
    for i, r in enumerate(rows):
        if exclude_mask is not None and exclude_mask[i]:
            continue
        if r.get(leaked_key, False):
            continue
        if is_bold_ineligible_reference(str(r.get(model_key, ''))):
            continue
        v = r.get(value_key)
        if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            continue
        eligible.append((i, round(float(v), decimals)))
    if not eligible:
        return set()
    best = max(v for _, v in eligible) if higher_is_better else min(v for _, v in eligible)
    return {i for i, v in eligible if v == best}


# --------------------------------------------------------------------------------------
# Concise Standardized Caption Builders & Table Renderers (Contract #4, #5, #6, #7)
# --------------------------------------------------------------------------------------
LEAK_NOTE_MAIN_ONLY = (
    r'Best clean value per column is bolded; models with documented training overlap '
    r'($\ge 0.5\%$, Table~\ref{tab:si_leakage_audit_main}) are marked $^*$ and excluded from bolding.'
)
LEAK_NOTE_MAIN_AND_SUPP = (
    r'Best clean value per column is bolded; models with documented training overlap '
    r'($\ge 0.5\%$, Tables~\ref{tab:si_leakage_audit_main}--\ref{tab:si_leakage_audit_supp}) are marked $^*$ and excluded from bolding.'
)


def build_standard_caption(
    scope_sentence: str,
    *,
    metrics_note: str = r'Values report mean $\pm$ SD across independent training seeds ($n=3$ for transfer-learned models; $n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).',
    bootstrap_note: str | None = r'One-sided $p$-values test $H_1\colon \rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired joint unit $\times$ seed bootstrap ($B=1{,}000$; uncorrected).',
    readout_note: str | None = None,
    leak_note: str = LEAK_NOTE_MAIN_AND_SUPP,
    missing_note: str | None = None,
) -> str:
    """Assemble a concise, contradiction-free 80-150 word caption body."""
    parts = [scope_sentence.strip()]
    if readout_note:
        parts.append(readout_note.strip())
    if metrics_note:
        parts.append(metrics_note.strip())
    if bootstrap_note:
        parts.append(bootstrap_note.strip())
    if leak_note:
        parts.append(leak_note.strip())
    if missing_note:
        parts.append(missing_note.strip())
    return ' '.join(p for p in parts if p)


def render_table(
    *,
    caption_title: str,
    caption_body: str,
    label: str,
    col_spec: str,
    header_lines: list[str],
    body_rows: list[str],
    use_resizebox: bool = True,
    fontsize: str | None = r'\footnotesize',
    tabcolsep: str | None = '4pt',
) -> str:
    """Render a clean booktabs table environment."""
    lines = [
        r'\begin{table}[H]',
        r'\centering',
        f'\\caption{{\\textbf{{{caption_title}}}. {caption_body}}}',
        f'\\label{{{label}}}',
    ]
    if fontsize:
        lines.append(fontsize)
    if tabcolsep:
        lines.append(f'\\setlength{{\\tabcolsep}}{{{tabcolsep}}}')
    if use_resizebox:
        lines.append(r'\resizebox{\textwidth}{!}{%')
    lines.extend([
        f'\\begin{{tabular}}{{{col_spec}}}',
        r'\toprule',
        *header_lines,
        r'\midrule',
        *body_rows,
        r'\bottomrule',
        r'\end{tabular}',
    ])
    if use_resizebox:
        lines.append(r'}')
    lines.append(r'\end{table}')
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
    fontsize: str = r'\footnotesize',
    tabcolsep: str = '4pt',
) -> str:
    """Render a multi-page booktabs longtable with repeating headers."""
    lines = [
        r'{',
        fontsize,
        f'\\setlength{{\\tabcolsep}}{{{tabcolsep}}}',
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

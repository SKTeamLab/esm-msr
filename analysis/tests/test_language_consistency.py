"""Regression tests enforcing manuscript figure & table language consistency (analysis/AGENTS.md Section 11).

Checks both runtime display metadata (models.ROSTER / registry.MODELS / style) and static
source patterns across active figure/table generators and `_assets/` schematics.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))

from msr_analysis import models, registry  # noqa: E402

_SKIP_DIRS = {
    'archive',
    'results',
    'oct2026_leak_audit',
    '__pycache__',
    '.pytest_cache',
    'cache',
    'tests',
}

# Active figure/table generator directories + schematic assets
_ACTIVE_GENERATOR_ROOTS = (
    _REPO_ROOT / '_assets',
    _ANALYSIS_DIR / 'main_figures',
    _ANALYSIS_DIR / 'pipelines',
    _ANALYSIS_DIR / 'scripts',
    _ANALYSIS_DIR / 'studies',
    _ANALYSIS_DIR / 'msr_analysis',
)


def _iter_active_files(suffixes: tuple[str, ...] = ('.py', '.svg')) -> list[Path]:
    out: list[Path] = []
    for base in _ACTIVE_GENERATOR_ROOTS:
        if not base.exists():
            continue
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.suffix not in suffixes:
                continue
            if any(part in _SKIP_DIRS for part in p.parts):
                continue
            out.append(p)
    return out


def test_runtime_model_display_labels():
    """Verify canonical display labels in models.ROSTER and registry.MODELS."""
    # Mutate Everything always has a space in every display label
    me = models.BY_NAME['MutateEverything']
    assert me.legend == 'Mutate Everything'
    assert 'MutateEverything' not in me.label_all
    assert 'MutateEverything' not in models.tick_label('MutateEverything', 0)
    assert 'MutateEverything' not in models.tick_label('MutateEverything', 1)
    assert 'MutateEverything' not in models.version_label('MutateEverything', 0)
    assert 'MutateEverything' not in models.version_label('MutateEverything', 1)
    assert registry.MODELS['MutateEverything']['label'] == 'Mutate Everything'
    assert registry.MODELS['me1']['label'] == 'Mutate Everything Stage 1'
    assert registry.MODELS['me2']['label'] == 'Mutate Everything Stage 2'

    # ESM3-small-open always appears verbatim (never missing 3, never sigma=0 / indep.)
    e3 = models.BY_NAME['ESM3-small-open']
    assert e3.label == 'ESM3-small-open'
    assert e3.label_all.startswith('ESM3-small-open')
    assert models.version_label('ESM3-small-open', 0) == 'ESM3-small-open WT-view'
    assert models.version_label('ESM3-small-open', 1) == 'ESM3-small-open Dual-view'
    for txt in (e3.label_all, e3.label_pair, e3.label_epi):
        assert 'ESM-small-open' not in txt
        assert 'σ' not in txt and 'sigma' not in txt.lower() and 'indep.' not in txt
    assert registry.MODELS['ESM3-small-open']['label'] == 'ESM3-small-open'
    assert registry.MODELS['msrrel@0:wt']['label'] == 'ESM3-small-open WT-view'
    assert registry.MODELS['msrrel@0:comb']['label'] == 'ESM3-small-open Dual-view'

    # Global check across every registered display label and group title
    for title in models.GROUP_TITLE.values():
        assert 'Megascale' not in title
    assert registry.MODELS['esmtherm']['label'] == 'ESMtherm*'
    assert registry.MODELS['esm3dg']['label'] == 'ESM3ΔG'
    for key, spec in registry.MODELS.items():
        lbl = spec['label']
        assert 'MutateEverything' not in lbl, (key, lbl)
        assert 'ESM-small-open' not in lbl, (key, lbl)
        assert 'Megascale' not in lbl, (key, lbl)
        assert 'EsmTherm' not in lbl, (key, lbl)
        assert 'Dual-View' not in lbl and 'WT-View' not in lbl, (key, lbl)
        assert 'ΔΔΔG' not in lbl, (key, lbl)
        assert not re.search(r'σ\s*=\s*0(?![.0-9])', lbl), (key, lbl)


def test_no_uppercase_dddg_in_active_generators_and_svgs():
    """Epistasis must always use lowercase first delta (δΔΔG / \\delta\\Delta\\Delta G), never ΔΔΔG."""
    rx = re.compile(r'ΔΔΔG|\\Delta\s*\\Delta\s*\\Delta\s*G')
    hits = []
    for p in _iter_active_files(('.py', '.svg')):
        for i, line in enumerate(p.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            if rx.search(line):
                hits.append(f'{p.relative_to(_REPO_ROOT)}:{i}: {line.strip()}')
    assert not hits, 'Uppercase ΔΔΔG found:\n' + '\n'.join(hits)


def test_no_missing_3_or_sigma0_on_esm3_small_open():
    """ESM3-small-open must never drop the '3' or append σ=0 in display generators."""
    rx_no3 = re.compile(r'ESM-small-open')
    rx_sig0 = re.compile(r'ESM3-small-open\s*\(?\s*(?:σ|sigma|\\sigma)\s*=\s*0')
    # Legacy CSV-reader compatibility lines and historical reference table key
    allow_sig0_files = {
        'analysis/pipelines/p12_manifest.py',
        'analysis/scripts/build_si_latex_tables.py',
        'analysis/scripts/enrich_tables_r_rmse_n.py',
    }
    hits = []
    for p in _iter_active_files(('.py', '.svg')):
        rel = str(p.relative_to(_REPO_ROOT))
        for i, line in enumerate(p.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            stripped = line.lstrip()
            if rx_no3.search(line):
                hits.append(f'[missing-3] {rel}:{i}: {line.strip()}')
            if rel not in allow_sig0_files and not stripped.startswith('#') and rx_sig0.search(line):
                # Allow module docstrings describing the script's scope
                if not stripped.startswith(('"""', 'Compares the full', 'Load complete 217-assay')):
                    hits.append(f'[sigma=0]   {rel}:{i}: {line.strip()}')
    assert not hits, 'Non-canonical ESM3-small-open label found:\n' + '\n'.join(hits)


def test_mutate_everything_has_space_in_display_files_and_svgs():
    """Display-only figure scripts, annotations, and SVGs must write 'Mutate Everything' with a space."""
    rx = re.compile(r'MutateEverything|Mutate-?\\n?Everything')
    display_files = [
        *_REPO_ROOT.joinpath('_assets').glob('*.py'),
        *_REPO_ROOT.joinpath('_assets').glob('*.svg'),
        _ANALYSIS_DIR / 'main_figures' / 'write_annotations.py',
    ]
    hits = []
    for p in display_files:
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            if rx.search(line):
                hits.append(f'{p.relative_to(_REPO_ROOT)}:{i}: {line.strip()}')
    assert not hits, 'Unspaced MutateEverything found in display/SVG files:\n' + '\n'.join(hits)


def test_spearmans_rho_possessive_in_active_generators_and_svgs():
    """Display labels in active figure/table generators and SVGs must use possessive \"Spearman's ρ\"."""
    rx = re.compile(r'Spearman\s+(?:ρ|\$\\rho\$)')
    hits = []
    for p in _iter_active_files(('.py', '.svg')):
        for i, line in enumerate(p.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            if line.lstrip().startswith('#'):
                continue
            if rx.search(line):
                hits.append(f'{p.relative_to(_REPO_ROOT)}:{i}: {line.strip()}')
    assert not hits, "Non-possessive 'Spearman ρ' found:\n" + '\n'.join(hits)


def test_standardized_terminology_and_mgnify_true_zeroshot():
    """Check Homology-Restricted MegaScale naming, δΔΔG bins, and true zero-shot ESM3 on MGnify."""
    # 1. No 'Tsuboyama capped test set' in active generators
    rx_cap = re.compile(r'Tsuboyama capped test set')
    hits = []
    for p in _iter_active_files(('.py', '.svg')):
        for i, line in enumerate(p.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            if rx_cap.search(line):
                hits.append(f'{p.relative_to(_REPO_ROOT)}:{i}: {line.strip()}')
    assert not hits, "Legacy 'Tsuboyama capped test set' found:\n" + '\n'.join(hits)

    # 2. p07 EPI_RANGES uses δΔΔG (not ε)
    from pipelines import p07_epistasis_mechanisms as p07  # noqa: E402

    assert p07.EPI_RANGES
    assert all('δΔΔG' in s and 'ε' not in s for s in p07.EPI_RANGES)

    # 3. MGnify/Rocklin Tobit comparison keeps ESM3-small-open as true zero-shot (uncalibrated)
    mgn_txt = (_ANALYSIS_DIR / 'scripts' / 'mgnify_rocklin_tobit_all_models.py').read_text(encoding='utf-8')
    assert "UNCAL_ZEROSHOT = {'ProSST', 'ProteinMPNN', 'ESM3-small-open'}" in mgn_txt
    assert '_load_esm3_cal_mgnify' not in mgn_txt

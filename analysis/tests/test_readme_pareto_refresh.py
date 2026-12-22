"""Unit tests for README.md structure, GitHub-safe formatting, and auto-refresh Pareto summary."""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = str(REPO_ROOT / 'analysis' / 'scripts')
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from pareto_thermo_vs_nonstab_pgym import (  # noqa: E402
    README_PARETO_END,
    README_PARETO_START,
    format_readme_pareto_summary,
    update_readme_pareto_summary,
)


def _sample_meta() -> dict:
    return dict(
        B=1000,
        n_ext_sets=12,
        n_ext_variants=10123,
        n_ext_clusters=444,
        n_pgym_assays=139,
        n_pgym_units=125,
        n_complete_models=15,
        pareto_models=['ProSST', 'ESMC-6B-MSR σ=0.5', 'ESM-MSR σ=0.5', 'ESM-MSR', 'ESMC-6B-MSR'],
        model_coords={
            'ProSST': dict(label='ProSST', thermo=0.3890, nonstab=0.4687),
            'ESMC-6B-MSR σ=0.5': dict(label='ESMC-6B-MSR σ = 0.5', thermo=0.4742, nonstab=0.4374),
            'ESM-MSR σ=0.5': dict(label='ESM-MSR σ = 0.5', thermo=0.5611, nonstab=0.4361),
            'ESM-MSR': dict(label='ESM-MSR', thermo=0.6368, nonstab=0.4271),
            'ESMC-6B-MSR': dict(label='ESMC-6B-MSR', thermo=0.6601, nonstab=0.3897),
        },
        transfer_piut={
            'thermo': dict(p_iut=0.38, binding='MutateEverything', B=1000),
            'pgym': dict(p_iut=0.0010, binding='MutateEverything', B=1000),
        },
    )


def test_format_and_update_readme_pareto_summary(tmp_path: Path) -> None:
    meta = _sample_meta()
    summary = format_readme_pareto_summary(meta)

    assert '$' not in summary
    assert ') (' not in summary
    assert '12 ΔΔG datasets' in summary
    assert '139 unseen functional assays' in summary
    assert '**ESM-MSR** and **ESMC-6B-MSR**' in summary
    assert 'Pareto frontier' in summary
    assert len(summary) < 420

    dummy_readme = tmp_path / 'README.md'
    dummy_readme.write_text(
        f'Header\n\n{README_PARETO_START}\nold text\n{README_PARETO_END}\n\nFooter\n',
        encoding='utf-8',
    )
    assert update_readme_pareto_summary(meta, readme_path=dummy_readme) is True
    updated = dummy_readme.read_text(encoding='utf-8')
    assert updated.startswith('Header\n\n')
    assert updated.endswith('\n\nFooter\n')
    assert 'old text' not in updated
    assert summary in updated

    no_markers = tmp_path / 'NO_MARKERS.md'
    no_markers.write_text('No markers here\n', encoding='utf-8')
    assert update_readme_pareto_summary(meta, readme_path=no_markers) is False


def test_readme_links_anchors_and_github_formatting() -> None:
    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    assert README_PARETO_START in readme and README_PARETO_END in readme

    # Headings -> exact GitHub anchor slugs
    def _gh_slug(title: str) -> str:
        s = title.strip().lower()
        s = re.sub(r'[`*_~]', '', s)
        s = re.sub(r'[^\w\s-]', '', s)
        return re.sub(r' ', '-', s)

    no_code = re.sub(r'```.*?```', '', readme, flags=re.S)
    headings = re.findall(r'^#{1,6}\s+(.+)$', no_code, flags=re.M)
    slugs = {_gh_slug(h) for h in headings}
    assert 'requirements--installation' in slugs

    # Validate all internal anchors and relative paths
    for _, target in re.findall(r'!?\[([^\]]*)\]\(([^)]+)\)', no_code):
        if target.startswith(('http://', 'https://')):
            continue
        if target.startswith('#'):
            assert target[1:] in slugs, f'Broken README anchor: {target}'
        else:
            path_part, _, _ = target.partition('#')
            assert (REPO_ROOT / path_part).exists(), f'Missing README link target: {path_part}'

    # Ensure prose avoids raw LaTeX dollar delimiters that break GitHub rendering
    prose = re.sub(r'`[^`]+`', '', no_code)
    assert '$' not in prose
    assert r'\AA' not in prose
    assert r'\tfrac' not in prose

    # Verify section ordering: installation near top, ChimeraX GUI after Quickstart and before CLI, Repo Map at end
    pos_install = no_code.index('## Requirements & Installation')
    pos_quick = no_code.index('## Quickstart')
    pos_gui = no_code.index('## ChimeraX GUI Setup & Visualization')
    pos_cli = no_code.index('## CLI Inference')
    pos_scale = no_code.index('## Performance & Resource Scaling')
    pos_map = no_code.index('## Repository Map')
    assert pos_install < pos_quick < pos_gui < pos_cli < pos_scale < pos_map
    assert '## Overview & Key Results' not in no_code

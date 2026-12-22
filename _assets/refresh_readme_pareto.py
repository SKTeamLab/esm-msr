#!/usr/bin/env python3
"""Refresh `_assets/readme_proteingym_pareto.png` (and optionally README.md summary) from live results.

Thin entry point wrapping `analysis/scripts/pareto_thermo_vs_nonstab_pgym.py::render_readme_pareto_fig3d`
so the README Pareto frontier figure stays synchronized with Main Fig. 3d as new model runs or
multi-mutant ProteinGym assays finish on disk.

Usage:
    # Fast draft preview (B = 100):
    MSR_ROOT=/path/to/results python _assets/refresh_readme_pareto.py --fast

    # Pre-publication / README refresh (B = 1,000) and sync README.md summary block:
    MSR_ROOT=/path/to/results python _assets/refresh_readme_pareto.py --B 1000 --update-readme
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--msr-root', default=None, help='Override MSR_ROOT directory holding precomputed predictions/caches.')
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default: 1000 matching Main Fig. 3d).')
    ap.add_argument('--fast', action='store_true', help='Draft mode (B = 100).')
    ap.add_argument('--workers', type=int, default=6, help='CPU workers if recomputing bootstraps.')
    ap.add_argument('--seed', type=int, default=42, help='Random seed.')
    ap.add_argument('--dpi', type=int, default=240, help='Output PNG DPI (default: 240).')
    ap.add_argument(
        '--out',
        default=str(REPO_ROOT / '_assets' / 'readme_proteingym_pareto.png'),
        help='Destination PNG path.',
    )
    ap.add_argument(
        '--update-readme',
        action='store_true',
        help='Also update the <!-- PARETO_SUMMARY:START/END --> block in README.md.',
    )
    ap.add_argument(
        '--readme-path',
        default=str(REPO_ROOT / 'README.md'),
        help='Path to README.md when --update-readme is set.',
    )
    ap.add_argument(
        '--force-refresh-esmc',
        action='store_true',
        help='Ignore cached ESMC sigma coordinates and re-read all ESMC CSVs from disk.',
    )
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    if args.msr_root:
        os.environ['MSR_ROOT'] = str(Path(args.msr_root).expanduser())

    for p in (
        str(REPO_ROOT / 'src'),
        str(REPO_ROOT / 'analysis'),
        str(REPO_ROOT / 'analysis' / 'scripts'),
        str(REPO_ROOT),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    from pareto_thermo_vs_nonstab_pgym import format_readme_pareto_summary, render_readme_pareto_fig3d

    B = 100 if args.fast else int(args.B)
    dst, meta = render_readme_pareto_fig3d(
        out_path=Path(args.out),
        B=B,
        workers=args.workers,
        seed=args.seed,
        dpi=args.dpi,
        force_refresh_esmc=args.force_refresh_esmc,
        update_readme=args.update_readme,
        readme_path=Path(args.readme_path),
    )
    print(f'Refreshed: {dst}')
    print(f'Pareto frontier ({len(meta["pareto_models"])}/{meta["n_complete_models"]}): {", ".join(meta["pareto_models"])}')
    for k in meta['pareto_models']:
        r = meta['model_coords'][k]
        print(f"  - {r['label']:22s}  thermo={r['thermo']:.4f}  nonstab={r['nonstab']:.4f}")
    if args.update_readme:
        print(f'Updated PARETO_SUMMARY block in {args.readme_path}')
    else:
        print('\nGenerated README summary:\n' + format_readme_pareto_summary(meta))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

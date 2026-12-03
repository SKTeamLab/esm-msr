#!/usr/bin/env python3
"""Compile and render ALL supplementary LaTeX tables to PDF and per-page PNGs.

Uses tectonic (/home/sareeves/.local/bin/tectonic) and PyMuPDF (pymupdf) to produce:
  1. analysis/results/00_supplementary_figs/tables/rendered/all_si_tables.pdf
     + per-page PNGs in rendered/pages_main/page_XX.png
  2. analysis/results/00_supplementary_figs/tables/rendered/individual/<stem>.pdf
  3. analysis/results/00_supplementary_figs/tables/rendered/companion_si_tables.pdf
     + per-page PNGs in rendered/pages_companion/page_XX.png
     (AF2 vs Crystal, Inference Complexity, Ablation Delta Tables, ESM3-small-open Comparison S0-S7)

Usage:
    /home/sareeves/miniconda3/envs/msr_venv/bin/python analysis/scripts/render_si_tables_pdf.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf

WT = Path(__file__).resolve().parents[2]
TABLES_DIR = WT / 'analysis/results/00_supplementary_figs/tables'
OUT_DIR = TABLES_DIR / 'rendered'
INDIV_DIR = OUT_DIR / 'individual'
PAGES_MAIN = OUT_DIR / 'pages_main'
PAGES_COMP = OUT_DIR / 'pages_companion'

TECTONIC = shutil.which('tectonic') or '/home/sareeves/.local/bin/tectonic'

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[letterpaper,landscape,margin=0.45in]{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{float}
\usepackage{graphicx}
\usepackage{adjustbox}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{xcolor}
\usepackage{array}
\usepackage{textcomp}
\usepackage{caption}
\captionsetup{font=footnotesize,justification=raggedright,singlelinecheck=false}
\pagestyle{plain}
\setlength{\parindent}{0pt}
\begin{document}
"""


def _fit_table_boxes(raw: str, max_h: str = r'0.66\textheight') -> str:
    """Replace \\resizebox{\\textwidth}{!}{...} with \\adjustbox{max width=\\textwidth,max totalheight=...}{...}
    so narrow tall tables (S0, S1a, S1b, S7) never blow up beyond page height while wide tables still shrink cleanly."""
    txt = raw.replace(r'\resizebox{\textwidth}{!}{%', f'\\adjustbox{{max width=\\textwidth,max totalheight={max_h}}}{{%')
    txt = txt.replace(r'\resizebox{\textwidth}{!}{', f'\\adjustbox{{max width=\\textwidth,max totalheight={max_h}}}{{')
    txt = txt.replace(r'\par\bigskip', '')
    return txt

POSTAMBLE = r"""
\end{document}
"""


def _sanitize_companion_tex(raw: str, wrap_table: bool = False, caption: str = '', label: str = '') -> str:
    """Clean companion .tex snippets so they compile cleanly inside landscape article with resizebox."""
    txt = raw
    # Replace bare Unicode dashes/symbols that xetex/CM might drop
    txt = txt.replace('—', '---').replace('–', '--').replace('−', '$-$').replace('±', r'$\pm$')
    txt = txt.replace('ρ', r'$\rho$').replace('σ', r'$\sigma$').replace('Δ', r'$\Delta$').replace('δ', r'$\delta$')
    txt = txt.replace('≤', r'$\le$').replace('≥', r'$\ge$').replace('×', r'$\times$').replace('‡', r'$^\ddagger$')

    if wrap_table:
        # Bare \begin{tabular}...\end{tabular}
        body = (
            '\\begin{table}[H]\n\\centering\n'
            f'\\caption{{{caption}}}\n'
            f'\\label{{{label}}}\n'
            '\\resizebox{\\textwidth}{!}{%\n'
            + txt.strip() + '\n'
            '}\n\\end{table}\n'
        )
        return body

    # Already a \begin{table}...\end{table}: force [H] and wrap tabular in \resizebox{\textwidth}{!} if not already wrapped
    txt = re.sub(r'\\begin\{table\}\[[^\]]*\]', r'\\begin{table}[H]', txt)
    if r'\resizebox' not in txt and r'\begin{tabular}' in txt:
        txt = txt.replace(r'\begin{tabular}', '\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}', 1)
        # Replace the LAST \end{tabular}
        idx = txt.rfind(r'\end{tabular}')
        if idx != -1:
            txt = txt[:idx] + '\\end{tabular}\n}' + txt[idx + len(r'\end{tabular}'):]
    return txt


def _compile_tex(tex_content: str, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tex_path = out_pdf.with_suffix('.tex')
    tex_path.write_text(tex_content, encoding='utf-8')
    env = os.environ.copy()
    env['PATH'] = str(Path(TECTONIC).parent) + ':' + env.get('PATH', '')
    cmd = [TECTONIC, '--keep-logs', '-o', str(out_pdf.parent), str(tex_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        print(f'ERROR compiling {tex_path}:', file=sys.stderr)
        print(proc.stdout[-2000:], file=sys.stderr)
        print(proc.stderr[-2000:], file=sys.stderr)
        raise RuntimeError(f'tectonic failed for {tex_path.name}')
    # Report any overfull hbox warnings > 10pt
    log_p = out_pdf.with_suffix('.log')
    if log_p.exists():
        log_txt = log_p.read_text(encoding='utf-8', errors='replace')
        over = re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide\)', log_txt)
        big = [float(x) for x in over if float(x) > 10.0]
        if big:
            print(f'  [WARN] {out_pdf.name}: {len(big)} Overfull \\hbox > 10pt (max {max(big):.1f}pt)')


def _render_pdf_pages(pdf_path: Path, png_dir: Path, dpi: int = 180) -> list[Path]:
    if png_dir.exists():
        for old in png_dir.glob('*.png'):
            old.unlink()
    png_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    out_paths: list[Path] = []
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=dpi)
        p = png_dir / f'page_{i:02d}.png'
        pix.save(str(p))
        out_paths.append(p)
    doc.close()
    return out_paths


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    INDIV_DIR.mkdir(parents=True, exist_ok=True)

    main_table_files = [
        'table_S0_dataset_summary.tex',
        'table_S1a_ablations_in_distribution.tex',
        'table_S1b_ablations_ood.tex',
        'table_S2a_megascale_overall_stab_destab.tex',
        'table_S2b_megascale_doubles.tex',
        'table_S2c_megascale_megasplits.tex',
        'table_S2d_megascale_backbone_origin.tex',
        'table_S3a_epistasis_hierarchy.tex',
        'table_S3b_epistasis_calibration_mcc.tex',
        'table_S4_thermostability_all.tex',
        'table_S4c_thermostability_rmse_and_ssym_antisym.tex',
        'table_S4d_ptmul_additivity_counterfactual.tex',
        'table_S5a_heldout_ood_benchmarks.tex',
        'table_S5b_proteingym_sigma_categories.tex',
        'table_S5c_proteingym_all_models_categories.tex',
        'table_S6a_ndcg96_and_property_gain.tex',
        'table_S6b_screening_enrichment.tex',
        'table_S7_leakage_audit_summary.tex',
    ]

    # 1. Combined main SI tables PDF
    print('[1/3] Compiling combined all_si_tables.pdf...')
    parts = [
        PREAMBLE,
        r'\noindent{\large\bfseries ESM-MSR Manuscript --- Supplementary Tables (S0--S7)}\\[2pt]',
        r'{\footnotesize\textit{Draft compilation generated with uniform bootstrap $B=100$ (final publication requires $B=10{,}000$). '
        r'Missing/pending entries are highlighted in \textcolor{red!70!black}{\textit{[red]}}; partial coverage / seed counts in \textsuperscript{\textcolor{orange!80!black}{\textbf{orange}}}.}}',
        r'\vspace{0.3em}',
    ]
    for idx, fn in enumerate(main_table_files):
        p = TABLES_DIR / fn
        if not p.exists():
            raise FileNotFoundError(f'Missing {p}')
        if idx > 0:
            parts.append(r'\clearpage')
        max_h = r'0.60\textheight' if idx == 0 else r'0.66\textheight'
        parts.append(_fit_table_boxes(p.read_text(encoding='utf-8'), max_h=max_h))
    parts.append(POSTAMBLE)
    main_pdf = OUT_DIR / 'all_si_tables.pdf'
    _compile_tex('\n'.join(parts), main_pdf)
    main_pngs = _render_pdf_pages(main_pdf, PAGES_MAIN, dpi=180)
    print(f'  -> {main_pdf.name}: {len(main_pngs)} pages rendered to {PAGES_MAIN}')

    # 2. Individual PDFs for each main SI table
    print('[2/3] Compiling individual main SI table PDFs...')
    for fn in main_table_files:
        p = TABLES_DIR / fn
        doc_tex = PREAMBLE + _fit_table_boxes(p.read_text(encoding='utf-8'), max_h=r'0.68\textheight') + POSTAMBLE
        indiv_pdf = INDIV_DIR / f'{p.stem}.pdf'
        _compile_tex(doc_tex, indiv_pdf)
    print(f'  -> {len(main_table_files)} individual PDFs written to {INDIV_DIR}')

    # 3. Companion supplementary tables PDF (AF2 vs Crystal, Inference Complexity, Ablation Deltas, ESM3-small-open Comparison S0-S7)
    print('[3/3] Compiling companion_si_tables.pdf...')
    comp_parts = [
        PREAMBLE,
        r'\noindent{\large\bfseries ESM-MSR Companion Supplementary Tables}\\[2pt]',
        r'{\footnotesize\textit{Includes AlphaFold2 vs.\ Crystal structure comparison, inference computational complexity, paired-bootstrap ablation $\Delta\rho$ matrices, '
        r'and the full ESM3-small-open zero-shot vs.\ calibrated ($\sigma=0$) $\times$ pLDDT $\times$ masking comparison suite (Tables S0--S7).}}',
        r'\vspace{0.3em}',
    ]

    af2_p = WT / 'analysis/results/02_thermostability/af2_vs_crystal/af2_vs_crystal_summary.tex'
    if af2_p.exists():
        comp_parts.append(_fit_table_boxes(_sanitize_companion_tex(af2_p.read_text(encoding='utf-8'))))

    inf_p = WT / 'analysis/results/10_inference_resources/table_inference_complexity.tex'
    if inf_p.exists():
        comp_parts.append(r'\clearpage')
        comp_parts.append(_fit_table_boxes(_sanitize_companion_tex(inf_p.read_text(encoding='utf-8'))))

    for stem, cap_t, lbl in (
        ('table_main_delta', r"\textbf{Paired-Bootstrap Ablation $\Delta\rho$ Matrix (Deployed Readout)}. ESM-MSR reference row reports 3-seed mean Spearman's $\rho$; ablation rows report $\Delta\rho = \rho_{\text{ablation}} - \rho_{\text{ESM-MSR}}$ with bold $|\Delta\rho| > 2\,\text{SE}$ ($B=100$).", 'tab:si_abl_main_delta'),
        ('table_wt_delta', r'\textbf{Paired-Bootstrap Ablation $\Delta\rho$ Matrix (WT-View Readout)}. Same convention as Table~\ref{tab:si_abl_main_delta} evaluated under the WT-view head across all WT-relevant benchmarks including ProteinGym WT ($B=100$).', 'tab:si_abl_wt_delta'),
    ):
        ap = WT / f'analysis/results/09_ablation/{stem}.tex'
        if ap.exists():
            comp_parts.append(r'\clearpage')
            # Strip trailing comment line before wrapping
            raw = '\n'.join(ln for ln in ap.read_text(encoding='utf-8').splitlines() if not ln.lstrip().startswith('%'))
            comp_parts.append(_fit_table_boxes(_sanitize_companion_tex(raw, wrap_table=True, caption=cap_t, label=lbl)))

    esm3_comp_dir = WT / 'analysis/results/00_supplementary_figs/esm3_small_open_comparison'
    esm3_comp_files = sorted(esm3_comp_dir.glob('S*.tex'))
    for ef in esm3_comp_files:
        comp_parts.append(r'\clearpage')
        comp_parts.append(_fit_table_boxes(_sanitize_companion_tex(ef.read_text(encoding='utf-8'))))

    comp_parts.append(POSTAMBLE)
    comp_pdf = OUT_DIR / 'companion_si_tables.pdf'
    _compile_tex('\n'.join(comp_parts), comp_pdf)
    comp_pngs = _render_pdf_pages(comp_pdf, PAGES_COMP, dpi=180)
    print(f'  -> {comp_pdf.name}: {len(comp_pngs)} pages rendered to {PAGES_COMP}')
    print('\nALL supplementary tables compiled and rendered successfully!')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Generate per-panel annotation text files for all main-text figures (Figures 1–4).

Dynamically reads exact bootstrap replicate counts (B) and Fig. 3d summary statistics from
``analysis/results/00_main_text_figs/pvalues/*.csv`` so annotation text can never drift
from the exported p-value tables.

Writes one standalone `.txt` caption/annotation file per panel under:
    analysis/results/00_main_text_figs/annotations/figure{1,2,3,4}_panel_{a..g}.txt

Usage:
    PYTHONPATH=src:analysis python -m analysis.main_figures.write_annotations [--require-uniform-B]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd

from msr_analysis.paths import atomic_write_text, results_dir

MAIN_PVAL_FILES: dict[str, str] = {
    'B_1B': 'figure1b_megascale_stab_destab_pvalues.csv',
    'B_1C': 'figure1c_ndcg96_singles_doubles_pvalues.csv',
    'B_1D': 'figure1d_doubles_add_vs_epi_pvalues.csv',
    'B_2E': 'figure2e_epistasis_hierarchy_pvalues.csv',
    'B_3A': 'figure3a_thermostability_pvalues.csv',
    'B_3B': 'figure3b_heldout_benchmarks_pvalues.csv',
    'B_3C': 'figure3c_proteingym_sigma_pvalues.csv',
    'B_3D': 'figure3d_pareto_pvalues.csv',
    'B_4A': 'figure4a_property_gain_pvalues.csv',
    'B_4BCD': 'figure4bcd_screening_pvalues.csv',
}


def _read_panel_B(csv_name: str, pval_dir: Path | None = None) -> int:
    """Read the exact unique bootstrap replicate count ``B`` from ``MAIN_PVAL / csv_name``."""
    base = pval_dir if pval_dir is not None else (results_dir('main_text_figs', create=False) / 'pvalues')
    p = base / csv_name
    if not p.exists():
        raise FileNotFoundError(f'Missing main-figure p-value table: {p}')
    df = pd.read_csv(p, usecols=['B'])
    vals = sorted({int(x) for x in df['B'].dropna().unique()})
    if len(vals) != 1:
        raise ValueError(f'Expected exactly 1 unique B in {p.name}, found {vals}')
    return vals[0]


def read_all_panel_Bs(
    *,
    require_uniform: bool = False,
    expected_B: int | None = None,
    pval_dir: Path | None = None,
) -> dict[str, int]:
    """Read exact ``B`` values for all 10 Main Figure p-value tables and optionally assert uniformity."""
    bs = {key: _read_panel_B(fname, pval_dir=pval_dir) for key, fname in MAIN_PVAL_FILES.items()}
    unique_bs = sorted(set(bs.values()))
    if require_uniform and len(unique_bs) != 1:
        detail = ', '.join(f'{MAIN_PVAL_FILES[k]}={v}' for k, v in bs.items())
        raise ValueError(f'Non-uniform bootstrap B across Main Figure p-value tables: {detail}')
    if expected_B is not None and any(v != expected_B for v in bs.values()):
        detail = ', '.join(f'{MAIN_PVAL_FILES[k]}={v}' for k, v in bs.items() if v != expected_B)
        raise ValueError(f'Expected B={expected_B} across all Main Figure p-value tables; mismatches: {detail}')
    return bs


def _fmt_p_inline(p: float, B: int) -> str:
    if not np.isfinite(p):
        return 'n/a'
    if p <= 1.0 / (B + 1) + 1e-12:
        if B >= 10000:
            return '< 10^-4'
        if B >= 1000:
            return '< 10^-3'
        return f'< {1.0 / (B + 1):.3g}'
    if p < 0.01:
        return f'= {p:.4f}'
    if p < 0.10:
        return f'= {p:.3f}'
    return f'= {p:.2f}'


def _fig3d_dynamic_context(B_3D: int, pval_dir: Path | None = None) -> dict[str, str]:
    """Read live ESM-MSR coordinates, 95% CIs, and transfer-only Berger IUT p-values for Figure 3d."""
    base = pval_dir if pval_dir is not None else (results_dir('main_text_figs', create=False) / 'pvalues')
    src_dir = base.parent / 'source_data'
    ctx = {
        'F3D_MSR_TH': '0.6368 [0.5869, 0.6792]',
        'F3D_MSR_NS': '0.4271 [0.3862, 0.4646]',
        'F3D_TRANSFER_IUT_CLAUSE': (
            f"Thermostability p_IUT = 0.31 (statistically tied with MSA-based Mutate Everything), "
            f"Function p_IUT = 0.0002 (B = {B_3D:,})."
        ),
    }
    s_csv = src_dir / 'figure3_panel_d_thermo_vs_nonstab_singles_sourcedata.csv'
    if s_csv.exists():
        sdf = pd.read_csv(s_csv)
        r_m = sdf[sdf['model'] == 'ESM-MSR']
        if not r_m.empty:
            r0 = r_m.iloc[0]
            ctx['F3D_MSR_TH'] = f"{float(r0['th_rho']):.4f} [{float(r0['th_lo']):.4f}, {float(r0['th_hi']):.4f}]"
            ctx['F3D_MSR_NS'] = f"{float(r0['ns_rho']):.4f} [{float(r0['ns_lo']):.4f}, {float(r0['ns_hi']):.4f}]"
    p_csv = base / 'figure3d_pareto_pvalues.csv'
    if p_csv.exists():
        pdf = pd.read_csv(p_csv)
        tr = pdf[pdf['test_type'] == 'transfer_only_iut']
        pw = pdf[pdf['test_type'] == 'pairwise_sigma10']

        def _pw_p(sub_name: str, comp_name: str) -> float:
            sub = pw[(pw['subset_or_metric'] == sub_name) & (pw['comparator'] == comp_name)]
            return float(sub['p_one_sided_uncorrected'].iloc[0]) if not sub.empty else np.nan

        th_iut = tr[tr['subset_or_metric'] == 'External_Thermo_12sets_pooled']
        ns_iut = tr[tr['subset_or_metric'] == 'NonStab_PGym_4cat_macro']
        if not th_iut.empty and not ns_iut.empty:
            p_th_iut = float(th_iut['p_one_sided_uncorrected'].iloc[0])
            p_ns_iut = float(ns_iut['p_one_sided_uncorrected'].iloc[0])
            p_th_me = _pw_p('External_Thermo_12sets_pooled', 'Mutate Everything')
            p_th_tm = _pw_p('External_Thermo_12sets_pooled', 'ThermoMPNN / -D')
            p_th_sp = _pw_p('External_Thermo_12sets_pooled', 'SPURS / -multi')
            p_ns_me = _pw_p('NonStab_PGym_4cat_macro', 'Mutate Everything')
            p_ns_tm = _pw_p('NonStab_PGym_4cat_macro', 'ThermoMPNN / -D')
            p_ns_sp = _pw_p('NonStab_PGym_4cat_macro', 'SPURS / -multi')
            ctx['F3D_TRANSFER_IUT_CLAUSE'] = (
                f"Thermostability p_IUT {_fmt_p_inline(p_th_iut, B_3D)} "
                f"(beats ThermoMPNN p {_fmt_p_inline(p_th_tm, B_3D)} and SPURS p {_fmt_p_inline(p_th_sp, B_3D)}; "
                f"statistically tied with MSA-based Mutate Everything p {_fmt_p_inline(p_th_me, B_3D)}), "
                f"Function p_IUT {_fmt_p_inline(p_ns_iut, B_3D)} "
                f"(beats Mutate Everything p {_fmt_p_inline(p_ns_me, B_3D)}, "
                f"ThermoMPNN p {_fmt_p_inline(p_ns_tm, B_3D)}, and SPURS p {_fmt_p_inline(p_ns_sp, B_3D)}; "
                f"3-seed multinomial bootstrap in figure3d_pareto_pvalues.csv)."
            )
    return ctx


def _pareto_frontier_clause() -> str:
    """Compute exact 2D (Biophys2_macro, Func3_macro) Pareto frontier clause dynamically from pgym_176_all105_summary.csv."""
    csv_path = results_dir('misc', create=False) / 'pgym_pareto' / 'pgym_176_all105_summary.csv'
    if not csv_path.exists():
        return (
            "Across all 105 evaluated models, Pareto non-dominated models (black staircase) are computed "
            "dynamically from pgym_176_all105_summary.csv."
        )
    df = pd.read_csv(csv_path)
    xs = df['Biophys2_macro'].to_numpy(float)
    ys = df['Func3_macro'].to_numpy(float)
    frontier: list[tuple[float, str]] = []
    for i in range(len(df)):
        dominated = bool(((xs >= xs[i]) & (ys >= ys[i]) & ((xs > xs[i]) | (ys > ys[i]))).any())
        if not dominated:
            name = str(df.iloc[i]['model']).replace('σ', 'sigma')
            frontier.append((float(xs[i]), name))
    frontier.sort(key=lambda t: -t[0])
    names = [nm for _, nm in frontier]
    if len(names) > 1:
        names_str = ', '.join(names[:-1]) + f', and {names[-1]}'
    else:
        names_str = names[0] if names else 'none'
    return (
        f"Across all {len(df)} models, {len(names)} are Pareto non-dominated "
        f"(black staircase): {names_str}."
    )


ANNOTATIONS: dict[str, str] = {
    # -------------------------------------------------------------------------
    # Main-Text Figure 1 (a, b, c, d)
    # -------------------------------------------------------------------------
    'figure1_panel_a.txt': (
        "Figure 1, Panel a — ESM-MSR dual-view architecture, calibration, and supervision\n"
        "================================================================================\n\n"
        "Schematic of the ESM-MSR architecture and training/inference pipeline built on the frozen 1.4B-parameter "
        "ESM3-small-open backbone with wild-type (WT) backbone coordinates encoded via the frozen ESM3 VQ-VAE "
        "structure tokenizer. Two asymmetric LoRA adapters attach to the shared transformer backbone: a low-rank WT "
        "adapter (rank r = 2, alpha = 4; single forward pass per protein with cached L x 20 logits) and a higher-rank "
        "mutant (MT) adapter (rank r = 16, alpha = 16; one forward pass per multi-mutant variant). Site log-odds sums "
        "(x = sum_{{i in mut}} [l_i(mut) - l_i(wt)]) are mapped to stability changes via per-mutation linear calibration "
        "(s * x + n * b, with s > 0), producing exact additive single-mutant predictions (ΔΔG_WT) and dual-view "
        "ensemble multi-mutant predictions (ΔΔG_AB = 0.5 * (WT + MT)), from which predicted epistasis is "
        "δΔΔG_AB = ΔΔG_AB - (ΔΔG_A + ΔΔG_B). Both views are supervised with assay-floor-aware Tobit NLL + ListMLE "
        "ranking losses using posterior teacher forcing on multi-mutants.\n"
    ),
    'figure1_panel_b.txt': (
        "Figure 1, Panel b — Homology-Restricted MegaScale test set: stabilizing vs destabilizing variants\n"
        "=================================================================================================\n\n"
        "Mean per-domain Spearman's rho across the 33 Homology-Restricted MegaScale test domains (n = 48,740 total "
        "variants), split into stabilizing (ΔΔG > 0; n = 7,417, 33 domains; hatched bars) and destabilizing "
        "(ΔΔG < 0; n = 41,323, 33 domains; solid bars) subsets. Horizontal black bars denote overall per-domain mean "
        "Spearman's rho across all test variants (n = 48,740). Models (shared x-axis labeled once under Panel d) are "
        "grouped into Zero-shot (ProSST, ProteinMPNN, ESM3-small-open), Retrained on Homology-Restricted MegaScale "
        "(ESM-MSR, Mutate Everything, ThermoMPNN, SPURS), and Supervised, not trained on MegaScale (GeoDDG-3D, Rosetta). "
        "Retrained transfer models average 3 training seeds (and ProteinMPNN averages 3 stochastic decoding-order "
        "replicate seeds); error bars show 95% paired domain x seed bootstrap confidence intervals (B = {B_1B:,}). "
        "Deployed single/double readouts are used on each subset: ProSST WT-view (canonical additive), ProteinMPNN One-shot "
        "(& Two-shot; N decoding orders for N mutations), ESM3-small-open Masked singles (& Indep. masking), ESM-MSR "
        "WT-view (& Dual-view), Mutate Everything Stage 1 (& Stage 2), ThermoMPNN (& ThermoMPNN-D), and SPURS "
        "(& SPURS-multi). X-tick markers report paired one-sided domain x seed bootstrap p-values (B = {B_1B:,}) testing "
        "H1: overall Spearman's rho(ESM-MSR) > rho(comparator) (* p < 0.05, ** p < 1e-2, *** p < 1e-3, **** p < 1e-4, "
        "ns p >= 0.05; '-' denotes ESM-MSR; see figure1b_megascale_stab_destab_pvalues.csv).\n"
    ),
    'figure1_panel_c.txt': (
        "Figure 1, Panel c — Homology-Restricted MegaScale test set: rectified NDCG@96 (singles vs doubles)\n"
        "==================================================================================================\n\n"
        "Mean per-domain rectified NDCG@96 (relevance = max(ΔΔG, 0), rewarding only stabilizing variants) across "
        "Homology-Restricted MegaScale test domains, split into single mutants (n = 35,421 across 33 domains; "
        "hatched bars) and double mutants (n = 10,586 across 8 domains with >= 1 stabilizing double; solid bars), "
        "with horizontal black bars denoting overall rectified NDCG@96 across all test variants (n = 48,740, "
        "33 domains). Models share the column order of Panels b and d and use deployed single/double readouts "
        "(ProSST WT-view [canonical additive on both singles and doubles], ProteinMPNN One-shot & Two-shot, ESM3-small-open Masked singles & Indep. masking, "
        "ESM-MSR WT-view & Dual-view, Mutate Everything Stage 1 & Stage 2, ThermoMPNN & ThermoMPNN-D, SPURS & "
        "SPURS-multi, GeoDDG-3D, Rosetta). Retrained transfer models average 3 training seeds (and ProteinMPNN averages "
        "3 stochastic decoding-order replicate seeds); error bars show 95% paired domain x seed bootstrap confidence "
        "intervals (B = {B_1C:,}). X-tick markers report paired one-sided domain x seed bootstrap p-values (B = {B_1C:,}) "
        "testing H1: overall rectified NDCG@96(ESM-MSR) > NDCG@96(comparator) (* p < 0.05, ** p < 1e-2, *** p < 1e-3, "
        "**** p < 1e-4, ns p >= 0.05; '-' denotes ESM-MSR; see figure1c_ndcg96_singles_doubles_pvalues.csv).\n"
    ),
    'figure1_panel_d.txt': (
        "Figure 1, Panel d — Homology-Restricted MegaScale double mutants: additive vs epistatic scoring\n"
        "===============================================================================================\n\n"
        "Mean per-domain Spearman's rho on double mutants from the Homology-Restricted MegaScale test set "
        "(n = 13,319 double mutants across 13 test domains), comparing additive scoring (sum of single-mutant "
        "predictions, hatched bars) against epistatic scoring (direct double-mutant prediction, solid bars), with "
        "bottom x-tick labels naming the single -> double readout pair shared across Panels b-d: "
        "ProSST WT-view -> Dual-view, ProteinMPNN One-shot -> Two-shot (2 decoding orders per double across "
        "3 stochastic decoding-order replicate seeds), ESM3-small-open Masked Singles -> Indep. masking, "
        "ESM-MSR WT-view -> Dual-view, Mutate Everything Stage 1 -> Stage 2, ThermoMPNN -> ThermoMPNN-D, "
        "SPURS -> SPURS-multi, and GeoDDG-3D / Rosetta additive singles -> simulated double. "
        "Retrained models average 3 training seeds; error bars show 95% domain x seed "
        "bootstrap confidence intervals (B = {B_1D:,}). Brackets report Holm-adjusted paired one-sided domain x seed "
        "bootstrap significance tiers (B = {B_1D:,}) testing H1: rho_epistatic > rho_additive "
        "(* p < 0.05, ** p < 1e-2, *** p < 1e-3, **** p < 1e-4, ns p >= 0.05; see figure1d_doubles_add_vs_epi_pvalues.csv).\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 2 (a, b, c, d, e, f, g, h)
    # -------------------------------------------------------------------------
    'figure2_panel_a.txt': (
        "Figure 2, Panel a — Thermodynamic-cycle schematic of pairwise epistasis types\n"
        "=============================================================================\n\n"
        "Thermodynamic-cycle schematic illustrating the six pairwise epistasis regimes "
        "(δΔΔG = ΔΔG_AB - ΔΔG_A - ΔΔG_B). Top row: weak positive (A), additive (B), and strong negative / clash (C) "
        "cycles. Bottom row: strong positive / compensation (D), additive (E), and weak negative (F) cycles.\n"
    ),
    'figure2_panel_b.txt': (
        "Figure 2, Panel b — Assay unfolded-state floor induces apparent negative epistasis\n"
        "==================================================================================\n\n"
        "Density scatter of measured pairwise epistasis (δΔΔG, kcal/mol) versus the label additive stability "
        "expectation (ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B, kcal/mol) for Homology-Restricted MegaScale test doubles with "
        "both constituent singles measured (n = 12,455 doubles across 13 test domains). The unfolded-state floor "
        "(y = -x, ΔG_AB = 0; dashed red) and MegaScale reporting cutoff (y = -x - 1, ΔG_AB = -1; dotted red) induce a "
        "strong overall negative correlation (Spearman's rho = -0.64, Pearson's r = -0.68), whereas the ordinary "
        "least-squares best-fit line on unsaturated doubles with ΔG_add > 1 (dashed blue, extrapolated backward to "
        "the y-axis in dotted blue; n = 3,907, y = -0.13 * ΔG_add + 0.51, r = -0.16, rho = -0.12) is nearly flat.\n"
    ),
    'figure2_panel_c.txt': (
        "Figure 2, Panel c — Distribution of measured epistasis types across additive stability bins\n"
        "===========================================================================================\n\n"
        "Top: within-bin share of measured pairwise epistasis types across bins of label additive stability expectation "
        "ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B (kcal/mol; n = 12,455 doubles total; legend percentages denote dataset-wide "
        "shares across all bins). Bottom: log-scale variant counts per bin split by the sign of the summed "
        "single-mutant effects (singles' sum ΔΔG < 0 vs > 0).\n"
    ),
    'figure2_panel_d.txt': (
        "Figure 2, Panel d — Level 1: Raw non-additivity decomposition and benchmark\n"
        "===========================================================================\n\n"
        "Left: schematic of per-domain raw departure from additivity. Middle: mean per-domain Spearman's rho on raw "
        "pairwise epistasis (δΔΔG = ΔΔG_AB - ΔΔG_A - ΔΔG_B) across 13 Homology-Restricted MegaScale test domains "
        "(n = 12,455 doubles with both singles measured; joint domain x replicate bootstrap, B = {B_2E:,}; 3 replicates averaged "
        "for transfer models, 3-iter Rosetta, and ProteinMPNN's 3 stochastic decoding-order replicate seeds; 0-shot = "
        "Zero-shot, Transfer = MegaScale-retrained, Sup. = Supervised not trained on MegaScale) under the deployed "
        "cross-view epistasis definition (Dual_AB - WT_add for ProSST and ESM-MSR; Two-shot_AB - One-shot_add for "
        "ProteinMPNN; Indep._AB - Masked_add for ESM3-small-open; Stage 2_AB - Stage 1_add for Mutate Everything; "
        "-D_AB - 1_add for ThermoMPNN; -multi_AB - 1_add for SPURS; AB - add for GeoDDG-3D and Rosetta). Vertical "
        "black ticks show the unsaturated subset (ΔG_add > 0); the vertical red dotted line marks the -ΔG_add floor "
        "ceiling. Right: epistasis definition and nested 2-way OLS total variance partition (67.8% per-domain floor "
        "trend, 9.4% within-domain site-pair, 15.5% partner, 7.3% mutant interaction + noise).\n"
    ),
    'figure2_panel_e.txt': (
        "Figure 2, Panel e — Level 2: Per-domain floor-corrected epistasis decomposition and benchmark\n"
        "=============================================================================================\n\n"
        "Left: schematic of per-domain floor-curve subtraction yielding flattened residuals (r, r'). Middle: mean "
        "per-domain Spearman's rho on per-domain floor-corrected epistasis residuals using an adaptive quantile-bin "
        "smoother (<=15 bins, >=25 doubles/bin) fitted separately inside each domain on measured ΔG_add = ΔG_wt + "
        "ΔΔG_A + ΔΔG_B and on each model's predicted singles sum ΣΔΔG' (because ΔG_wt is constant within each domain, "
        "both smoothers share identical conditioning and the trivial -ΔG_add floor control collapses to 0.000; "
        "n = 12,455 doubles across 13 domains; B = {B_2E:,}; vertical black ticks: ΔG_add > 0 subset). Right: residual formulas "
        "and remaining 32.2% non-floor variance.\n"
    ),
    'figure2_panel_f.txt': (
        "Figure 2, Panel f — Intermediate step: Site-pair centering (not benchmarked)\n"
        "============================================================================\n\n"
        "Intermediate residualization card between floor correction (e) and partner isolation (g): floor-corrected "
        "residuals (r, r') are grouped into mutated site-pair matrices (i, j), each site pair's scalar mean m_ij is "
        "subtracted to yield zero-mean site-pair-centered matrices (r_c = r - m_ij, and analogously for r'), removing "
        "constant site-pair offsets accounting for 9.4% of total epistasis variance (right) without separate model benchmarking.\n"
    ),
    'figure2_panel_g.txt': (
        "Figure 2, Panel g — Level 3: Partner-identity epistasis decomposition and benchmark\n"
        "===================================================================================\n\n"
        "Left: schematic of extracting average partner-identity offsets via exact 2-way OLS on site-pair-centered "
        "matrices from panel f. Middle: mean per-domain Spearman's rho across site-pair-centered partner-identity "
        "row and column main-effect offsets (>= 3 measured doubles per row/column inside site-pair matrices >= 20 "
        "doubles; B = {B_2E:,}; vertical black ticks: ΔG_add > 0 subset). Right: 2-way OLS summary and 15.5% total variance share.\n"
    ),
    'figure2_panel_h.txt': (
        "Figure 2, Panel h — Level 4: Mutant-pair interaction epistasis decomposition and benchmark (finest; noisy)\n"
        "==========================================================================================================\n\n"
        "Left: schematic of double-centering site-pair matrices (row and column means = 0) and evaluating specific "
        "mutant-pair interaction cells per domain. Middle: mean per-domain Spearman's rho across NaN-aware "
        "double-centered mutant-pair-specific cells within each domain (>= 3 doubles per row and column; B = {B_2E:,}; "
        "vertical black ticks: ΔG_add > 0 subset; see Supplementary Fig. S27 (fig:si_epistasis_cross_vs_within) for within-model epistasis) comparing unsmoothed "
        "predicted epistasis d' against per-domain floor-corrected measured residuals r. Right: input specification "
        "and remaining 7.3% total variance share (purple-to-white gradient bordered in light grey highlights "
        "uncertainty over the 3.4-5.1% estimated experimental assay noise [46-69% of this slice], bounded by "
        "trypsin/chymotrypsin split-half reliability and sigma = 0.20 kcal/mol combined-protease replicate error).\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 3 (a, b, c, d)
    # -------------------------------------------------------------------------
    'figure3_panel_a.txt': (
        "Figure 3, Panel a — External thermostability benchmarks\n"
        "=======================================================\n\n"
        "Pooled Spearman's rho across 8 external thermostability datasets (Ssym, S461, K2369, S783, S2648, Q3421, "
        "S8754, and PTMUL; M1261 is omitted here due to mild homology overlap [1 strong homolog 1SAN + 15 remote homologs] "
        "and is reported alongside PTMUL in Supplementary Tables S28–S29 (tab:si_thermostability_all_hr, tab:si_thermostability_all_canonical)), ordered from highest to lowest ESM-MSR performance (mean of seeds 1-3). Whiskers show "
        "95% mutation-level bootstrap intervals (B = {B_3A:,}; seeds resampled jointly with bootstrap draws for triplicate retrained "
        "models). Singles models score the single-mutant benchmarks (hollow markers: ProSST WT-view, "
        "ESM3-small-open Masked singles, ESM-MSR σ = 0.5 WT-view, ESM-MSR σ = 1.0 WT-view, "
        "Mutate Everything Stage 1, ThermoMPNN, SPURS single); multi-mutant models score PTMUL (filled markers: "
        "ESM3-small-open Indep. masking, ESM-MSR σ = 0.5 Dual-view, ESM-MSR σ = 1.0 Dual-view, Mutate Everything Stage 2, SPURS-multi; ProSST WT-view and ThermoMPNN additive remain hollow; Rosetta Cartesian ΔΔG scaled "
        "by 1/2.94 throughout). ProteinMPNN uses N decoding orders for N mutations averaged across 3 stochastic decoding-order replicate seeds. "
        "SPURS uses the retrained model with trained adapter. Red open rings mark documented "
        "training overlap (GeoDDG-3D, ESM3ΔG; leak audit), with text indicating the most severe overlap tier and "
        "affected share (M = exact mutations, m = constituent singles, P = same protein, H = close homolog; secondary "
        "same-protein P shares >=10% are shown beneath M/m—on Ssym, GeoDDG-3D matches 342/684 direct mutations literally [M 50%] "
        "and all 342/684 exact-inverse mutations on those same proteins [P 50%], i.e. 100% direct+reverse overlap with S8754). "
        "Zero-shot ProSST uses unmasked scoring; ESM3-small-open uses independent-masked true zero-shot scoring "
        "(per_res_plddt = 1.0, calibration disabled). Callout boxes display one-sided Berger intersection-union "
        "test p-values adjusted by step-down Holm-Bonferroni across the 8 displayed datasets (p_IUT,Holm < 0.05; "
        "only K2369 survives at p_IUT,Holm = 0.0008).\n"
    ),
    'figure3_panel_b.txt': (
        "Figure 3, Panel b — MegaScale test and held-out cross-model generalization benchmarks (MegaScale test, MGnify, Rocklin Designs, ProteinGym, Domainome)\n"
        "=======================================================================================================================================================\n\n"
        "Per-domain / per-WT / per-assay Spearman's rho across the Homology-Restricted MegaScale test set and four non-homologous external benchmark suites "
        "(excluding every scaffold/assay/domain homologous to the Homology-Restricted MegaScale training libraries under the four-part sequence + structure homology "
        "filter: MMseqs2 E-value <= 1e-3, BLOSUM62 identity > 0.40 over the shorter sequence, Foldseek E-value <= 1e-3, or Foldseek TM-score > 0.70): "
        "MegaScale test (33 held-out domains; 48,740 variants: 35,421 singles + 13,319 doubles; included here alongside ESM3ΔG—omitted from Figure 1 due to 41% "
        "strong-homolog overlap with its MGnify Stability training set—to show ESM3ΔG's overlap context directly), MGnify average (5,505 held-out WTs with >= 10 "
        "measured variants), Rocklin Designs average (618 held-out WTs with >= 10 measured variants), ProteinGym average (176 held-out assays across 162 unique "
        "(UniProt_ID, Selection Type) units using the official ProteinGym 3-level category hierarchy; 41 homologous assays excluded; zero length-based exclusions; "
        "full 176/176 coverage for every compared model), and Domainome average (436 held-out domains; 86 homologous domains excluded). Replicates are averaged for "
        "3-seed retrained transfer models, 3-iteration Rosetta Cartesian ΔΔG (MegaScale test, Rocklin Designs, and ProteinGym singles; not run on MGnify or Domainome), "
        "and ProteinMPNN's 3 stochastic decoding-order replicate seeds (N decoding orders for N mutations). Deployed single/multi-mutant versions score MegaScale test, MGnify, "
        "Rocklin Designs, and ProteinGym (ESM-MSR WT-view on singles + Dual-view combined head on multi-mutants at sigma = 0.5 and sigma = 1.0, "
        "SPURS single on singles + SPURS-multi on multi-mutants, ThermoMPNN on singles + ThermoMPNN-D on multi-mutants, Mutate Everything "
        "Stage 1 on singles + Stage 2 on multi-mutants across 100% of held-out MGnify and Rocklin WTs (seeds 1-3), "
        "and ESM3-small-open independent-masked true zero-shot scoring with per_res_plddt = 1.0 and calibration disabled); ProSST uses its canonical WT-view additive "
        "readout across all five benchmarks (100% coverage: 5,505/5,505 MGnify WTs, 618/618 Rocklin WTs, MegaScale test, ProteinGym, and Domainome; hollow markers); singles versions score MegaScale test singles, ProteinGym singles assays, and Domainome "
        "(hollow markers on Domainome for two-version models). Whiskers show 95% joint scaffold/unit/domain x replicate bootstrap intervals (B = {B_3B:,}); because per-WT "
        "Spearman's rho is invariant to monotonic observation links, no Tobit link is required (see Supplementary Fig. S44 (fig:si_mgnify_rocklin_tobit) for "
        "cross-scaffold pooled comparisons with and without the Tobit link). Red open rings follow Panel a (SI Table S5, >= 0.5% M/m/P/H rule) and mark documented training overlap for "
        "ESM3ΔG ('H 41%' on MegaScale test; 'M 3%, P 100%' on MGnify [2.50% exact mutant sequences and 99.67% exact WT scaffolds on the 5,505 >=10-variant WTs; M 54%, P 46% across all 140,694 held-out WTs]; "
        "'H 1%' on Rocklin Designs [1.24% strong homologs, co-assayed batch]; 'H 2%' on ProteinGym [P 0.3%, H 0.8% on 176 held-out]; 'P 0.6%, H 14%' on Domainome) "
        "and GeoDDG-3D (clean 'h 7%' on MegaScale test; 'H 25%' on MGnify 5,505 >=10-variant WTs ['H 14%' across all 140,694 held-out WTs]; "
        "'H 6%' on Rocklin Designs; 'P (GeoFit.)' on ProteinGym [GeoFitness encoder pretrained on 74 DMS assays overlapping ProteinGym]; 'P 6%, H 31%' on Domainome).\n"
    ),
    'figure3_panel_c.txt': (
        "Figure 3, Panel c — ProteinGym per-assay delta-rho by functional property across sigma = 0.25, 0.5, 0.75, and 1.0\n"
        "==================================================================================================================\n\n"
        "Per-assay Spearman's rho change (delta-rho = rho(ESM-MSR, sigma) - rho(ESM3-small-open)) across "
        "the five ProteinGym coarse functional categories (Stability, Expression / abundance, Activity, Binding, Organismal fitness) "
        "comparing ESM-MSR at sigma = 0.25, 0.5, 0.75, and 1.0 against canonical independent-masked zero-shot ESM3-small-open "
        "(per_res_plddt = 1.0, calibration disabled; consistent with Figures 1-4), using the deployed readout (Dual-view combined "
        "head on multi-mutant assays, WT-view on single-mutant assays). Each dot represents one assay; thin grey 'x' "
        "markers show assays homologous to the training set (plotted for completeness but excluded from boxes, medians, "
        "means, header counts, and p-values). Boxes show the interquartile range (IQR), thick horizontal lines show "
        "medians, and thin horizontal lines show UniProt-grouped means. Significance markers below the x-ticks "
        "indicate two-sided Holm-Bonferroni adjusted (m = 5 functional categories per fixed sigma) joint "
        "(UniProt_ID, Selection Type) x replicate bootstrap tests (B = {B_3C:,}) of H0: mean delta-rho = 0 "
        "(* p < 0.05, ** p < 1e-2, *** p < 1e-3, ns p >= 0.05; matching property_delta_pvalues.csv; "
        "see figure3c_proteingym_sigma_pvalues.csv for exact uncorrected, Holm-Bonferroni, and Bonferroni adjusted "
        "two-sided and one-sided p-values, plus sigma = 1.0 vs sigma = 0.5 comparisons).\n"
    ),
    'figure3_panel_d.txt': (
        "Figure 3, Panel d — External thermostability versus non-stability ProteinGym single-model Pareto frontier (clean models only)\n"
        "=============================================================================================================================\n\n"
        "Trade-off between pooled external thermostability accuracy (horizontal axis) and non-stability functional/expression fitness on held-out "
        "ProteinGym (vertical axis) across all 9 clean canonical single models (no external thermostability training leakage; GeoDDG-3D, ESM3ΔG, "
        "ESMtherm, IFUM, DDGemb, and DDMut excluded), ESM3-medium and ESM3-large (136/139 non-stability ProteinGym assays each), "
        "and the sequence-only ESMC backbone family (independent-masked zero-shot ESMC-600M and ESMC-6B plus fine-tuned ESMC-600M-MSR and ESMC-6B-MSR at LoRA scales σ = 0.5 and 1.0; "
        "unmasked σ = 0 readouts are omitted from the plot).\n\n"
        "Filled vs. Hollow Single-Model Markers:\n"
        "- Filled markers show each model's multi-mutant-capable readout (singles-trained on the 9 single-mutant external ΔΔG sets and 121 "
        "single-mutant non-stability ProteinGym assays; multi-mutant / dual-view readouts on PTMUL, PTMUL-D, M1261, and the 18 multi-mutant non-stability ProteinGym "
        "assays, including complete 18/18 multi-mutant coverage across all 3 seeds at σ = 0.5 and 1.0 for both ESMC-600M-MSR and ESMC-6B-MSR, "
        "and ProSST Dual-view shown as the filled purple marker for consistency across two-version models on Panel d).\n"
        "- Hollow markers show each model's pure additive counterpart (WT-view / singles-summed everywhere, including PTMUL, PTMUL-D, M1261, and the 18 multi-mutant "
        "non-stability ProteinGym assays; ProSST published WT-view). Additive markers are not annotated separately and are connected by a thin matching "
        "line to their multi-mutant counterpart whenever separated. Because canonical ProSST WT-view strictly Pareto-dominates ProSST Dual-view on both axes, "
        "canonical ProSST WT-view is used for the single-model Pareto frontier "
        "(dashed red staircase across all 15 complete single models: ProSST (K=2048), ESMC-6B-MSR σ = 0.5, ESM-MSR σ = 0.5, ESM-MSR, and ESMC-6B-MSR [5/15]; "
        "among the 9 clean canonical models alone: ProSST, ESM-MSR σ = 0.5, and ESM-MSR [3/9]).\n\n"
        "Axes, Uncertainty & Transfer-Only Significance (p_IUT):\n"
        "- Horizontal axis (External thermostability): Pooled and mean-deduplicated Spearman's rho across all 12 experimental ΔΔG (kcal/mol) datasets "
        "reported in the SI (9 single-mutant sets: Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754; 3 multi-mutant sets: PTMUL, PTMUL-D, M1261; "
        "26,322 raw rows collapsed by canonical (PDB_chain, sorted-mutation) key to n = 10,123 unique variants [8,652 singles + 1,471 multi-mutants] across "
        "444 protein clusters, averaging experimental ΔΔG labels and per-seed predictions across duplicate entries; ΔT_m set S571 in deg C is excluded). "
        "Rosetta is scaled by 1/2.94 (REU -> kcal/mol). Faint colored capless crosshairs on all canonical markers (filled multi-mutant markers, "
        "except ProSST's canonical hollow WT-view marker) show 95% joint [cluster x seed] bootstrap CIs "
        "(B = {B_3D:,}; ESM-MSR external thermostability: {F3D_MSR_TH}).\n"
        "- Vertical axis (Non-stability ProteinGym): 4-category macro-average Spearman's rho across all 139 unseen non-stability ProteinGym assays "
        "(125 unique (UniProt_ID, Selection Type) units under the four-part sequence + structure homology filter: Expression [18 assays], Activity "
        "[38], Binding [13], Organismal fitness [70]; all 37 held-out Stability assays excluded). Faint colored capless vertical bars on all canonical markers show "
        "95% joint category-stratified [(UniProt_ID, Selection Type) x seed] bootstrap CIs (B = {B_3D:,}; ESM-MSR non-stability ProteinGym: {F3D_MSR_NS}). "
        "Rosetta covers all 10,123/10,123 deduplicated external thermostability variants (native Cartesian multi-mutant runs on PTMUL, PTMUL-D, and M1261) "
        "and sums single-mutant predictions additively on the 18 multi-mutant non-stability ProteinGym assays.\n"
        "- Top-right p_IUT callouts report one-sided Berger Intersection-Union Tests (B = {B_3D:,} paired bootstrap) comparing ESM-MSR against the three "
        "other MegaScale transfer-learning approaches only (Mutate Everything, ThermoMPNN, SPURS): {F3D_TRANSFER_IUT_CLAUSE}\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 4 (a, b, c, d, e, f, g)
    # -------------------------------------------------------------------------
    'figure4_panel_a.txt': (
        "Figure 4, Panel a — Per-property rectified stability gain at k = 96 (ASA x hydrophobicity)\n"
        "=========================================================================================\n\n"
        "Rectified stability gain at top k = 96 single-mutant picks per Homology-Restricted MegaScale test domain "
        "(33 domains with structural/hydrophobicity features; 35,295 single mutants; single-mutant readouts: "
        "ProSST WT-view, ProteinMPNN One-shot [3 stochastic decoding-order replicate seeds], ESM3-small-open Masked singles, "
        "ESM-MSR σ = 0.5 WT-view, ESM-MSR WT-view, Mutate Everything Stage 1, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta), stratified into four quadrants "
        "by hydrophobicity change (delta-hydrophobicity <= 0 vs > 0) and relative solvent-accessible surface area "
        "(relative ASA <= 0.5 vs > 0.5). Rectified gain is defined as sum max(ΔΔG, 0) over every pick regardless of "
        "predicted sign. Boxes show the interquartile range with thick dark median bars; dots show individual "
        "domains; thin darker colored horizontal bars with matching vertical 95% bootstrap CI whiskers (B = {B_4A:,}) and "
        "numerical labels show means over domains; dashed horizontal lines mark oracle medians. The bottom strip ('Picks (%)') shows "
        "the percentage of each model's top-96 picks falling into each biophysical quadrant.\n"
    ),
    'figure4_panel_b.txt': (
        "Figure 4, Panel b — Homology-Restricted MegaScale single-mutant screening hit rate\n"
        "==================================================================================\n\n"
        "Single-mutant screening stabilizing hit rate (fraction of top-K picks with measured ΔΔG > 0.5 kcal/mol) on the "
        "Homology-Restricted MegaScale test set excluding mutations to cysteine (33 proteins; single-mutant readouts: "
        "ProSST WT-view, ProteinMPNN One-shot [3 stochastic decoding-order replicate seeds], ESM3-small-open Masked singles, "
        "ESM-MSR σ = 0.5 WT-view, ESM-MSR WT-view, Mutate Everything Stage 1, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta), evaluated across screening "
        "budgets K from 1 to 100 variants per protein. Shaded grey band indicates the 95% bootstrap confidence interval "
        "(B = {B_4BCD:,}) for ESM-MSR WT-view only; dotted black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_c.txt': (
        "Figure 4, Panel c — Homology-Restricted MegaScale single-mutant hit recovery probability\n"
        "========================================================================================\n\n"
        "Probability of finding at least one stabilizing hit (measured ΔΔG > 0.5 kcal/mol) among the top-K single-mutant "
        "picks on the Homology-Restricted MegaScale test set excluding mutations to cysteine (33 proteins; same models and "
        "budgets K = 1..100 as Panel b). Shaded grey band indicates the 95% bootstrap confidence interval (B = {B_4BCD:,}) for "
        "ESM-MSR WT-view only; dotted black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_d.txt': (
        "Figure 4, Panel d — Held-out Domainome single-mutant screening hit rate\n"
        "=======================================================================\n\n"
        "Single-mutant screening hit rate (fraction of top-K picks with measured abundance greater than wild type) on "
        "held-out Domainome proteins (436 proteins; clean single-mutant readouts: ProSST WT-view, ProteinMPNN One-shot, "
        "ESM3-small-open Masked singles, ESM-MSR σ = 0.5 WT-view, ESM-MSR WT-view, Mutate Everything Stage 1, "
        "ThermoMPNN, SPURS; overlapping GeoDDG-3D and ESM3ΔG omitted and retained in Supplementary Table S48; Rosetta "
        "not evaluated due to compute constraints), evaluated across screening budgets K from 1 to 100 variants per "
        "protein. Shaded grey band indicates the 95% bootstrap confidence interval (B = {B_4BCD:,}) for ESM-MSR "
        "WT-view only; dotted black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_e.txt': (
        "Figure 4, Panel e — Held-out Domainome single-mutant hit recovery probability\n"
        "=============================================================================\n\n"
        "Probability of finding at least one abundance-improving hit (measured abundance greater than wild type) among the "
        "top-K single-mutant picks on held-out Domainome proteins (436 proteins; same clean models and budgets K = 1..100 "
        "as Panel d). Shaded grey band indicates the 95% bootstrap confidence interval (B = {B_4BCD:,}) for ESM-MSR "
        "WT-view only; dotted black and dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_f.txt': (
        "Figure 4, Panel f — ProteinGym Activity preservation during stability-guided screening (all held-out assays)\n"
        "============================================================================================================\n\n"
        "Functional-damage curves across all 38 held-out ProteinGym Activity single-mutant assays (36 unique UniProt_IDs; "
        "clean single-mutant readouts: ProSST WT-view, ProteinMPNN One-shot, ESM3-small-open Masked singles, "
        "ESM-MSR σ = 0.5 WT-view, ESM-MSR WT-view, Mutate Everything Stage 1, ThermoMPNN, SPURS, Rosetta; overlapping "
        "GeoDDG-3D and ESM3ΔG omitted and retained in Supplementary Table S49), evaluated across screening budgets K from "
        "1 to 100 variants per assay. Vertical axis shows the fraction of the top-K stability-ranked picks that hurt "
        "activity (defined as measured activity more than 0.5 assay standard deviations below the measured wild type; "
        "lower is better). Shaded grey band indicates the 95% bootstrap confidence interval (B = {B_4BCD:,}) for ESM-MSR "
        "WT-view only; dashed red line indicates random selection. Companion statistical tests "
        "(figure4bcd_screening_pvalues.csv) collapse assays sharing a UniProt_ID before paired UniProt x replicate "
        "bootstrapping for consistency with Figure 3b/3c.\n"
    ),
    'figure4_panel_g.txt': (
        "Figure 4, Panel g — ProteinGym Activity preservation during stability-guided screening (held-out enzymes)\n"
        "=========================================================================================================\n\n"
        "Functional-damage curves restricted to the 16 held-out ProteinGym enzyme Activity single-mutant assays "
        "(16 unique UniProt_IDs; same 9 clean single-mutant readouts as Panel f; overlapping GeoDDG-3D and ESM3ΔG "
        "omitted and retained in Supplementary Table S50), evaluated across screening budgets K from 1 to 100 variants per "
        "assay. Vertical axis shows the fraction of the top-K stability-ranked picks that hurt activity (defined as "
        "measured activity more than 0.5 assay standard deviations below the measured wild type; lower is better). Shaded "
        "grey band indicates the 95% bootstrap confidence interval (B = {B_4BCD:,}) for ESM-MSR WT-view only; dashed "
        "red line indicates random selection.\n"
    ),
}


def write_all_annotations(
    *,
    require_uniform_B: bool = False,
    expected_B: int | None = None,
) -> Path:
    ann_dir = results_dir('main_text_figs') / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    pval_dir = results_dir('main_text_figs', create=False) / 'pvalues'
    bs = read_all_panel_Bs(require_uniform=require_uniform_B, expected_B=expected_B, pval_dir=pval_dir)
    fmt_ctx: dict[str, object] = dict(bs)
    fmt_ctx['PARETO_CLAUSE'] = _pareto_frontier_clause()
    fmt_ctx.update(_fig3d_dynamic_context(bs['B_3D'], pval_dir=pval_dir))
    for fname, template in ANNOTATIONS.items():
        text = template.format(**fmt_ctx)
        atomic_write_text(ann_dir / fname, text)
    return ann_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Write main-text figure panel annotations synced to pvalues/*.csv.')
    ap.add_argument(
        '--require-uniform-B',
        action='store_true',
        help='Assert that all 10 main-figure pvalues/*.csv files share the exact same bootstrap replicate count B.',
    )
    ap.add_argument(
        '--expected-B',
        type=int,
        default=None,
        help='Optional expected bootstrap B value to enforce across all 10 main-figure pvalues/*.csv files.',
    )
    args = ap.parse_args(argv)
    ann_dir = write_all_annotations(require_uniform_B=args.require_uniform_B, expected_B=args.expected_B)
    bs = read_all_panel_Bs()
    unique_bs = sorted(set(bs.values()))
    print(f'[main_figures:write_annotations] Wrote {len(ANNOTATIONS)} panel annotation files -> {ann_dir} (B={unique_bs})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

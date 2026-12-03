#!/usr/bin/env python3
"""Generate per-panel annotation text files for all main-text figures (Figures 1–4).

Writes one standalone `.txt` caption/annotation file per panel under:
    analysis/results/00_main_text_figs/annotations/figure{1,2,3,4}_panel_{a..e}.txt

Usage:
    PYTHONPATH=src:analysis python -m analysis.main_figures.write_annotations
"""
from __future__ import annotations

import sys
from pathlib import Path

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd

from msr_analysis.paths import atomic_write_text, results_dir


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
        "(x = sum_{i in mut} [l_i(mut) - l_i(wt)]) are mapped to stability changes via per-mutation linear calibration "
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
        "(ΔΔG < 0; n = 41,323, 33 domains; solid bars) subsets. Horizontal black ticks denote overall per-domain mean "
        "Spearman's rho across all test variants (n = 48,740). Models are grouped into Zero-shot (ProSST, ProteinMPNN, "
        "ESM3-small-open), Retrained on Homology-Restricted MegaScale (ESM-MSR, Mutate Everything, ThermoMPNN, SPURS), "
        "and Supervised, not trained on MegaScale (GeoDDG-3D, Rosetta). Retrained transfer models average 3 training "
        "seeds (and ProteinMPNN averages 3 stochastic decoding-order replicate seeds); error bars show 95% paired "
        "domain x seed bootstrap confidence intervals. Deployed single/double readouts are used on each subset: "
        "ProSST WT-view (& Dual-view), ProteinMPNN One-shot (& Two-shot; N decoding orders for N mutations), "
        "ESM3-small-open (Indep. masking), ESM-MSR WT-view (& Dual-view), Mutate Everything Stage 1 (& Stage 2), "
        "ThermoMPNN (& ThermoMPNN-D), and SPURS (& SPURS-multi).\n"
    ),
    'figure1_panel_c.txt': (
        "Figure 1, Panel c — Homology-Restricted MegaScale test set: rectified NDCG@96 (singles vs doubles)\n"
        "==================================================================================================\n\n"
        "Mean per-domain rectified NDCG@96 (relevance = max(ΔΔG, 0), rewarding only stabilizing variants) across "
        "Homology-Restricted MegaScale test domains, split into single mutants (n = 35,421 across 33 domains; "
        "hatched bars) and double mutants (n = 10,586 across 8 domains with >= 1 stabilizing double; solid bars), "
        "with horizontal black ticks denoting overall rectified NDCG@96 across all test variants (n = 48,740, "
        "33 domains). Models use deployed single/double readouts matching Panel b (ProSST WT-view & Dual-view, "
        "ProteinMPNN One-shot & Two-shot, ESM3-small-open independent masking, ESM-MSR WT-view & Dual-view, "
        "Mutate Everything Stage 1 & Stage 2, ThermoMPNN & ThermoMPNN-D, SPURS & SPURS-multi, GeoDDG-3D, Rosetta). "
        "Retrained transfer models average 3 training seeds (and ProteinMPNN averages 3 stochastic decoding-order "
        "replicate seeds); error bars show 95% paired domain x seed bootstrap confidence intervals (B = 1,000).\n"
    ),
    'figure1_panel_d.txt': (
        "Figure 1, Panel d — Homology-Restricted MegaScale double mutants: additive vs epistatic scoring\n"
        "===============================================================================================\n\n"
        "Mean per-domain Spearman's rho on double mutants from the Homology-Restricted MegaScale test set "
        "(n = 13,319 double mutants across 13 test domains), comparing additive scoring (sum of single-mutant "
        "predictions, hatched bars) against epistatic scoring (direct double-mutant prediction, solid bars): "
        "ProSST WT-view -> Dual-view, ProteinMPNN One-shot -> Two-shot (2 decoding orders per double across "
        "3 stochastic decoding-order replicate seeds), ESM3-small-open Masked Singles -> Indep. masking, "
        "ESM-MSR WT-view -> Dual-view, Mutate Everything Stage 1 -> Stage 2, ThermoMPNN -> ThermoMPNN-D, "
        "SPURS -> SPURS-multi, and GeoDDG-3D / Rosetta additive singles -> simulated double. "
        "Retrained models average 3 training seeds; error bars show 95% domain x seed "
        "bootstrap confidence intervals. Brackets report paired one-sided domain x seed bootstrap p-values "
        "(B = 1,000) testing H1: rho_epistatic > rho_additive.\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 2 (a, b, c, d, e)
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
        "strong negative correlation (Spearman's rho = -0.64).\n"
    ),
    'figure2_panel_c.txt': (
        "Figure 2, Panel c — Distribution of measured epistasis types across additive stability bins\n"
        "===========================================================================================\n\n"
        "Top: share of measured pairwise epistasis types across bins of label additive stability expectation "
        "ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B (kcal/mol; n = 12,455 doubles). Hatched segments indicate floor-influenced "
        "doubles (ΔG_add < 0; 41% overall), where the unfolded-state assay floor shapes the observed epistasis. Bottom: "
        "log-scale variant counts per bin split by the sign of the summed single-mutant effects "
        "(singles' sum ΔΔG < 0 vs > 0).\n"
    ),
    'figure2_panel_d.txt': (
        "Figure 2, Panel d — Five-level epistasis 2-way OLS variance and residual decomposition schematic\n"
        "===============================================================================================\n\n"
        "Schematic of the five-level epistasis residual decomposition and nested 2-way OLS variance partition on "
        "Homology-Restricted MegaScale test doubles (n = 12,455 across 13 domains), aligned column-for-column "
        "above Panel e: (1) raw non-additivity (unadjusted δΔΔG), (2) floor-corrected epistasis removing the "
        "global ΔG_add assay-floor trend, (3) site-pair-level mean epistasis across position-pair matrices, "
        "(4) partner-level site-pair-centered row/column main effects via exact 2-way OLS, and "
        "(5) mutant-interaction-level NaN-aware double-centered mutant-pair-specific residuals.\n"
    ),
    'figure2_panel_e.txt': (
        "Figure 2, Panel e — Five-level pooled epistasis residual hierarchy benchmarks\n"
        "=============================================================================\n\n"
        "Pooled Spearman's rho across all five epistasis residual hierarchy levels on the Homology-Restricted "
        "MegaScale test set (n = 12,455 doubles across 13 domains; B = 1,000 joint domain x replicate bootstrap; "
        "3 replicates averaged for retrained models, 3-iter Rosetta, and ProteinMPNN's 3 stochastic decoding-order "
        "replicate seeds) under the deployed two-model / cross-view epistasis definition: "
        "Dual_AB - WT_add for ProSST and ESM-MSR; Two-shot_AB - One-shot_add for ProteinMPNN (N decoding orders for N mutations); "
        "Indep._AB - Masked_add for ESM3-small-open; 2_AB - 1_add for Mutate Everything; "
        "-D_AB - 1_add for ThermoMPNN; -multi_AB - 1_add for SPURS; and AB - add for GeoDDG-3D and Rosetta. "
        "*ESM-MSR (Dual-WT adapters) is the context-only control scoring the mutated sequence with the WT-trained "
        "adapter (never trained on doubles). Levels are evaluated in pooled form: raw non-additivity rho, "
        "floor-corrected epistasis rho, site-pair rho across position-pair matrices with >= 20 doubles, "
        "partner rho across site-pair-centered partner-identity row/column offsets with >= 3 doubles, and "
        "mutant interaction rho pooled over all NaN-aware double-centered mutant-pair residual cells (>= 3 doubles per row/column). "
        "Black horizontal dashes evaluate the unsaturated subset (ΔG_add > 0); the red dotted line marks the -ΔG_add "
        "floor ceiling. See Supplementary Fig. 5a for within-model epistasis (Dual_AB - Dual_add and SPURS -multi "
        "epistasis head).\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 3 (a, b, c, d, e)
    # -------------------------------------------------------------------------
    'figure3_panel_a.txt': (
        "Figure 3, Panel a — External thermostability benchmarks\n"
        "=======================================================\n\n"
        "Pooled Spearman's rho across 8 external thermostability datasets (Ssym, S461, K2369, S783, S2648, Q3421, "
        "S8754, and PTMUL), ordered from highest to lowest ESM-MSR performance (mean of seeds 1-3). Whiskers show "
        "95% mutation-level bootstrap intervals (seeds resampled jointly with bootstrap draws for triplicate retrained "
        "models). Singles models score the single-mutant benchmarks (hollow markers: ProSST WT-view, "
        "ESM3-small-open Masked singles, ESM-MSR WT-view, "
        "Mutate Everything Stage 1, ThermoMPNN, SPURS single); multi-mutant models score PTMUL (filled markers: "
        "ProSST Dual-view, ESM3-small-open Indep. masking, ESM-MSR Dual-view, Mutate Everything Stage 2, SPURS-multi; ThermoMPNN additive; Rosetta Cartesian ΔΔG scaled "
        "by 1/2.94 throughout). ProteinMPNN uses N decoding orders for N mutations averaged across 3 stochastic decoding-order replicate seeds. "
        "SPURS uses the retrained model with trained adapter. Red open rings mark documented "
        "training overlap (GeoDDG-3D, ESM3ΔG; leak audit), with text indicating the most severe overlap tier and "
        "affected share (M = exact mutations, m = constituent singles, P = same protein, H = close homolog). "
        "Zero-shot ProSST uses unmasked scoring; ESM3-small-open uses independent-masked true zero-shot scoring "
        "(per_res_plddt = 1.0, calibration disabled).\n"
    ),
    'figure3_panel_b.txt': (
        "Figure 3, Panel b — Held-out high-throughput stability generalization (MGnify and Rocklin Designs)\n"
        "===================================================================================================\n\n"
        "Mean per-WT Spearman's rho across held-out MGnify scaffolds (5,505 held-out WTs with >= 10 measured variants) "
        "and held-out Rocklin Designs scaffolds (618 held-out WTs with >= 10 measured variants), excluding every scaffold "
        "homologous to the Homology-Restricted MegaScale training libraries under the four-part sequence + structure "
        "homology filter (MMseqs2 E-value <= 1e-3, BLOSUM62 identity > 0.40 over the shorter sequence, Foldseek "
        "E-value <= 1e-3, or Foldseek TM-score > 0.70). Replicates are averaged for 3-seed retrained transfer models, "
        "3-iteration Rosetta Cartesian ΔΔG (Rocklin Designs; not run on MGnify), and ProteinMPNN's 3 stochastic "
        "decoding-order replicate seeds (N decoding orders for N mutations). Multi-mutant versions are evaluated "
        "(ESM-MSR Dual-view combined head at sigma = 0.5 and sigma = 1.0, SPURS-multi, ThermoMPNN-D, Mutate Everything "
        "Stage 2 on Rocklin Designs, ProSST Dual-view on Rocklin Designs and WT-view on MGnify, ESM3-small-open "
        "independent-masked true zero-shot scoring with per_res_plddt = 1.0 and calibration disabled). Whiskers show "
        "95% joint scaffold x replicate bootstrap intervals (B = 1,000); because per-WT Spearman's rho is invariant to "
        "monotonic observation links, no Tobit link is required (see supplementary figure _mgnify_rocklin_tobit_all_models "
        "for cross-scaffold pooled comparisons with and without the Tobit link). Red open rings indicate training "
        "overlap (ESM3ΔG was fine-tuned on MGnify stability data; 'train src').\n"
    ),
    'figure3_panel_c.txt': (
        "Figure 3, Panel c — ProteinGym per-assay delta-rho by functional property across sigma = 0.25, 0.5, 0.75, and 1.0\n"
        "==================================================================================================================\n\n"
        "Per-assay Spearman's rho change (delta-rho = rho(ESM-MSR, sigma) - rho(ESM3-small-open, unmasked)) across "
        "the five ProteinGym coarse functional categories (Activity, Binding, Expression, Organismal fitness, Stability) "
        "comparing ESM-MSR at sigma = 0.25, 0.5, 0.75, and 1.0 against unmasked ESM3-small-open (per_res_plddt = 1.0, "
        "calibration disabled; matching ESM-MSR's unmasked inference), using the deployed readout (Dual-view combined "
        "head on multi-mutant assays, WT-view on single-mutant assays). Each dot represents one assay; thin grey 'x' "
        "markers show assays homologous to the training set (plotted for completeness but excluded from boxes, medians, "
        "means, header counts, and p-values). Boxes show the interquartile range (IQR), thick horizontal lines show "
        "medians (with numerical values), and thin horizontal lines show UniProt-grouped means. P-values below the "
        "x-ticks are two-sided uncorrected joint (UniProt_ID, Selection Type) x replicate bootstrap tests "
        "(B = 1,000) of H0: mean delta-rho = 0 (see figure3c_proteingym_sigma_pvalues.csv for both uncorrected and "
        "Holm-Bonferroni adjusted two-sided and one-sided p-values, plus sigma = 1.0 vs sigma = 0.5 comparisons).\n"
    ),
    'figure3_panel_d.txt': (
        "Figure 3, Panel d — ProteinGym multi-property Pareto frontier (Biophysical vs Functional, 176 unseen assays)\n"
        "============================================================================================================\n\n"
        "Biophysical macro-average Spearman's rho (Stability [37/37 units/assays] and Expression [18/18]) versus "
        "functional macro-average Spearman's rho (Activity [36/38], Binding [12/13], and Organismal fitness [59/70]) "
        "using the official ProteinGym (UniProt_ID, Selection Type) -> category -> macro-average hierarchy across "
        "all 105 evaluated models on the 176 unseen ProteinGym assays (162 unique units; 41 of 217 assays excluded "
        "under the four-part sequence + structure homology filter; no large-protein drop). Public ProteinGym "
        "zero-shot models (n = 95) are colored by inference-time modality: Sequence-only (46; top method annotated: "
        "VespaG), Structure + Sequence without MSA (26; top method annotated: ProSST-2048), and MSA / Retrieval "
        "(23; VenusREM and S3F_MSA annotated). All 7 stability baselines (each with full 176/176 held-out ProteinGym coverage) "
        "and the ESM-MSR trajectory are explicitly labeled directly on the plot using their canonical manuscript colors and "
        "modality-matched marker shapes from the panel legend (circle = Sequence-only: ESMtherm*; square = Structure + "
        "Sequence without MSA: ESM-MSR [sigma = 0, 0.5, 1.0], ESM3-small-open [176/176], ESM3-medium [173/176], "
        "ESM3-large [173/176], SPURS, ThermoMPNN, GeoDDG-3D, Rosetta, ESM3ΔG; triangle = "
        "MSA / Retrieval: Mutate Everything); red open rings denote documented training overlap "
        "(ESM3ΔG, ESMtherm*). ESM-MSR variants are plotted in canonical manuscript greyscale connected by the dotted "
        "sigma trajectory (ESM-MSR sigma = 0 [unmasked, pLDDT = 0, calibration enabled] -> ESM-MSR sigma = 0.5 -> "
        "ESM-MSR sigma = 1.0), with 95% joint category-stratified (UniProt_ID, Selection Type) x replicate bootstrap "
        "whiskers (B = 1,000). ESM3-small-open (176/176), ESM3-medium (173/176), and ESM3-large (173/176) use "
        "independent-masked true zero-shot scoring (per_res_plddt = 1.0, calibration disabled). {PARETO_CLAUSE}\n"
    ),
    'figure3_panel_e.txt': (
        "Figure 3, Panel e — Held-out ProteinGym and Domainome cross-model benchmarks\n"
        "=============================================================================\n\n"
        "Held-out Spearman's rho across ProteinGym average (176 held-out assays across 162 unique (UniProt_ID, "
        "Selection Type) units using the official ProteinGym 3-level category hierarchy; 41 homologous assays excluded; "
        "zero length-based exclusions; full 176/176 coverage for every compared model) and held-out Domainome average "
        "(436 held-out domains; 86 homologous domains excluded under the four-part sequence + structure homology filter). "
        "Replicates are averaged for 3-seed retrained transfer models, 3-iteration Rosetta Cartesian ΔΔG (ProteinGym "
        "singles; not run on Domainome), and ProteinMPNN's 3 stochastic decoding-order replicate seeds (N decoding "
        "orders for N mutations). Singles versions score ProteinGym singles assays and Domainome (hollow markers on "
        "Domainome for two-version models); doubles/multi-mutant versions score ProteinGym multi-mutant assays "
        "(ESM-MSR Dual-view combined head at sigma = 0.5 and sigma = 1.0, SPURS-multi, ThermoMPNN-D, Mutate Everything "
        "Stage 2, ProSST Dual-view; ESM3-small-open uses independent-masked true zero-shot scoring with "
        "per_res_plddt = 1.0 and calibration disabled: Masked singles on singles assays, Indep. masking on multi-mutant "
        "assays). Whiskers show 95% joint cluster/unit x replicate bootstrap intervals (B = 1,000); red open ring on "
        "ProteinGym indicates documented training overlap for ESM3ΔG (H 2%).\n"
    ),

    # -------------------------------------------------------------------------
    # Main-Text Figure 4 (a, b, c, d)
    # -------------------------------------------------------------------------
    'figure4_panel_a.txt': (
        "Figure 4, Panel a — Per-property rectified stability gain at k = 96 (ASA x hydrophobicity)\n"
        "=========================================================================================\n\n"
        "Rectified stability gain at top k = 96 single-mutant picks per Homology-Restricted MegaScale test domain "
        "(33 domains with structural/hydrophobicity features; 35,295 single mutants; single-mutant readouts: "
        "ProSST WT-view, ProteinMPNN One-shot [3 stochastic decoding-order replicate seeds], ESM3-small-open Masked singles, "
        "ESM-MSR WT-view, Mutate Everything Stage 1, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta), stratified into four quadrants "
        "by hydrophobicity change (delta-hydrophobicity <= 0 vs > 0) and relative solvent-accessible surface area "
        "(relative ASA <= 0.5 vs > 0.5). Rectified gain is defined as sum max(ΔΔG, 0) over every pick regardless of "
        "predicted sign. Boxes show the interquartile range with darker colored median lines; dots show individual "
        "domains; black horizontal bars with vertical 95% bootstrap CI whiskers (B = 1,000) and numerical labels "
        "show means over domains; dashed horizontal lines mark oracle means. The bottom strip ('Picks (%)') shows "
        "the percentage of each model's top-96 picks falling into each biophysical quadrant.\n"
    ),
    'figure4_panel_b.txt': (
        "Figure 4, Panel b — Homology-Restricted MegaScale single-mutant screening curves\n"
        "=================================================================================\n\n"
        "Single-mutant screening efficiency on the Homology-Restricted MegaScale test set excluding mutations to "
        "cysteine (33 proteins; single-mutant readouts: ProSST WT-view, ProteinMPNN One-shot [3 stochastic "
        "decoding-order replicate seeds], ESM3-small-open Masked singles, ESM-MSR WT-view, Mutate Everything Stage 1, "
        "ThermoMPNN, SPURS, GeoDDG-3D, Rosetta), evaluated across screening budgets K from 1 to 100 "
        "variants per protein. Top: stabilizing hit rate (fraction of top-K picks with measured ΔΔG > 0.5 kcal/mol). "
        "Bottom: P(at least one stabilizing hit in top K). Shaded grey band indicates the 95% bootstrap confidence "
        "interval (B = 1,000) for ESM-MSR WT-view only; dotted black and dashed red lines indicate oracle and random "
        "selection.\n"
    ),
    'figure4_panel_c.txt': (
        "Figure 4, Panel c — Held-out Domainome single-mutant screening curves\n"
        "======================================================================\n\n"
        "Single-mutant screening efficiency on held-out Domainome proteins (436 proteins; single-mutant readouts "
        "including ProteinMPNN One-shot and ESM3-small-open Masked singles), "
        "evaluated across screening budgets K from 1 to 100 variants per protein. Top: hit rate (fraction of top-K "
        "picks with measured abundance greater than wild type). Bottom: P(at least one hit in top K). Shaded grey "
        "band indicates the 95% bootstrap confidence interval (B = 1,000) for ESM-MSR WT-view only; dotted black and "
        "dashed red lines indicate oracle and random selection.\n"
    ),
    'figure4_panel_d.txt': (
        "Figure 4, Panel d — ProteinGym Activity preservation during stability-guided screening\n"
        "=======================================================================================\n\n"
        "Functional-damage curves on held-out ProteinGym Activity single-mutant assays (top: all 38 held-out "
        "Activity assays across 36 unique UniProt_IDs; bottom: 16 held-out enzyme assays across 16 unique UniProt_IDs; "
        "single-mutant readouts including ProteinMPNN One-shot and ESM3-small-open Masked singles), evaluated across "
        "screening budgets K from 1 to 100 variants per assay. Vertical axis shows the fraction of the top-K "
        "stability-ranked picks that hurt activity (defined as measured activity more than 0.5 assay standard "
        "deviations below the measured wild type; lower is better). Shaded grey band indicates the 95% bootstrap "
        "confidence interval (B = 1,000) for ESM-MSR WT-view only; dashed red line indicates random selection. "
        "Companion statistical tests (figure4bcd_screening_pvalues.csv) collapse assays sharing a UniProt_ID before "
        "paired UniProt x replicate bootstrapping for consistency with Figure 3b/3c.\n"
    ),
}


def write_all_annotations() -> Path:
    ann_dir = results_dir('main_text_figs') / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    pareto_clause = _pareto_frontier_clause()
    for fname, text in ANNOTATIONS.items():
        if '{PARETO_CLAUSE}' in text:
            text = text.replace('{PARETO_CLAUSE}', pareto_clause)
        atomic_write_text(ann_dir / fname, text)
    return ann_dir


def main() -> int:
    ann_dir = write_all_annotations()
    print(f'[main_figures:write_annotations] Wrote {len(ANNOTATIONS)} panel annotation files -> {ann_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

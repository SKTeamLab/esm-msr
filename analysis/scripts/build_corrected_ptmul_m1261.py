#!/usr/bin/env python3
"""Build primary-source-verified curated multi-mutant benchmarks (PTMULC & M1261C),
recompute all SI model metrics (both Homology-Restricted and Canonical MegaScale retrains),
and generate matching LaTeX supplementary tables (Tables S4f, S4g, S4h).

Every modification (sign inversion fix, decimal-typo fix, non-stability /
corrupted-row exclusion, or duplicate resolution) is strictly grounded in
primary experimental literature, curated single-mutant ddG cross-checks
(excluding s571 dTm), and exact internal database contradictions — NEVER model
predictions.

Outputs:
  Preprocessed datasets (drop-in *_mapped.csv schema + provenance):
    - data/preprocessed/ptmulc_mapped.csv
    - data/preprocessed/m1261c_mapped.csv
  Documentation & row-level changelogs:
    - analysis/reference/ptmulc_changelog.csv
    - analysis/reference/m1261c_changelog.csv
  Machine-readable results & source data:
    - analysis/results/02_thermostability/corrected_multimutant/{PTMULC,M1261C}*.csv
  Supplementary LaTeX tables (exact Table S4 per-dataset format):
    - analysis/results/00_supplementary_figs/tables/table_S4f_ptmulc_m1261c_curation_summary.tex
    - analysis/results/00_supplementary_figs/tables/table_S4g_ptmulc_m1261c_all_models.tex
    - analysis/results/00_supplementary_figs/tables/table_S4h_ptmulc_m1261c_canonical_megascale.tex
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
sys.path.insert(0, str(REPO_ROOT / "analysis" / "scripts"))

from esm_msr.preprocess import normalize_mapped_df
from msr_analysis.data import Frame, _align_id, load_frame
from msr_analysis.paths import P0, atomic_to_csv, atomic_write_text, resolve_bench_family_dir, resolve_family_dir, results_dir, runner_folder
from msr_analysis.stats import model_family_for_seed_pairing, paired_boot_test, seed_weights_for_family
import _si_table_conventions as C
from _si_esm3_loaders import (
    ESM3_L_NAME,
    ESM3_M_NAME,
    ESM3_S_NAME,
    ESM3_SO_NAME,
    ESMC6B_MSR_NAME,
    ESMC6B_MSR_S05_NAME,
    ESMC6B_ZS_NAME,
    ESMC_MSR_NAME,
    ESMC_MSR_S05_NAME,
    ESMC_ZS_NAME,
    MSR_INDEP_NAME,
    _extract_frame_preds_from_csv,
    load_model_on_frame,
)
from _mega_splits_data import load_mega_ext_frame

OUT_DIR = results_dir("02_thermostability/corrected_multimutant", create=False)
PREPROC_DIR = REPO_ROOT / "data" / "preprocessed"
REF_DIR = REPO_ROOT / "analysis" / "reference"
SI_TABLES_DIR = C.TABLES_DIR
SI_SRC_DIR = C.SUPP_SRC


# ---------------------------------------------------------------------------
# Alignment helpers (align raw preprocessed CSV rows 1-to-1 to Frame.spine)
# ---------------------------------------------------------------------------
def align_raw_to_spine(frame: Frame, raw_df: pd.DataFrame, ycol: str = "ddG") -> pd.DataFrame:
    sp = frame.spine.copy().reset_index(drop=True)
    sp["spine_idx"] = np.arange(len(sp), dtype=int)
    raw = raw_df.copy().reset_index(drop=True)
    if "PDB" not in raw.columns:
        raw["PDB"] = raw["code"].astype(str) + raw["chain"].astype(str)
    if "mut_info_seq_pos" not in raw.columns and "mut_type" in raw.columns:
        raw["mut_info_seq_pos"] = raw["mut_type"].astype(str)
    if "mut_info" not in raw.columns and "mut_type_pdb" in raw.columns:
        raw["mut_info"] = raw["mut_type_pdb"].astype(str)
    if "NMUT" not in raw.columns:
        raw["NMUT"] = raw["n_mut"].astype(int) if "n_mut" in raw.columns else (raw["mut_info_seq_pos"].astype(str).str.count(":") + 1)
    y_col_eff = ycol if ycol in raw.columns else "ddG"
    raw["_id"] = raw["PDB"].astype(str) + "_" + raw["mut_info_seq_pos"].astype(str)
    raw["_y_r"] = np.round(raw[y_col_eff].astype(float), 6)
    sp["_y_r"] = np.round(sp["y"].astype(float), 6)
    raw["_occ"] = raw.groupby(["_id", "_y_r"]).cumcount()
    sp["_occ"] = sp.groupby(["id", "_y_r"]).cumcount()
    merged = sp.merge(
        raw,
        left_on=["id", "_y_r", "_occ"],
        right_on=["_id", "_y_r", "_occ"],
        how="left",
        suffixes=("", "_raw"),
    )
    assert len(merged) == len(sp), f"Alignment length mismatch: {len(merged)} != {len(sp)}"
    assert merged["wt_seq"].notna().all(), "Some spine rows failed to align to raw CSV"
    merged["seq_key"] = merged["wt_seq"].astype(str) + "->" + merged["mut_seq"].astype(str)
    merged["var_key"] = merged["PDB"].astype(str) + "|" + merged["mut_info_seq_pos"].astype(str)
    return merged


# ---------------------------------------------------------------------------
# 1. Build PTMULC
# ---------------------------------------------------------------------------
def build_ptmul_clean(pt_df: pd.DataFrame, m_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply primary-source-verified corrections to PTMUL (n=914 -> n=904 unique variants)."""
    df = pt_df.copy()
    df["y_orig"] = df["y"].astype(float)
    df["y_clean"] = df["y_orig"].copy()
    df["action"] = "keep"
    df["reason"] = ""

    # Exact 22 pH=9, T=82 1U7SA sequence keys (myoglobin study inverted in PTMUL 1BVCA)
    u7s_ph9_keys = set(
        m_df.loc[(m_df["PDB"] == "1U7SA") & (m_df["pH"] == 9) & (m_df["temp"] == 82), "seq_key"]
    )
    assert len(u7s_ph9_keys) == 22, f"Expected 22 1U7SA pH=9/T=82 keys, got {len(u7s_ph9_keys)}"

    shg_exact_flip_muts = {
        "K18Y:K27Y:F52Y:K59Y",
        "Y13F:K18F:K59F:Y57F",
        "Y13F:K18F:K59F",
        "K18Y:F52Y:K59Y",
        "Y57F:K59Y",
    }

    for i, r in df.iterrows():
        pdb = r["PDB"]
        mut = str(r["mut_info"])
        mut_sp = str(r["mut_info_seq_pos"])
        sk = r["seq_key"]
        y0 = float(r["y_orig"])

        if pdb == "1BVCA" and sk in u7s_ph9_keys:
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1BVC pH 9 / 82 C myoglobin series (22 variants): exact negation of M1261 (1U7S) "
                "and curated single-mutant ddG (q3421/s8754; e.g., V66A:L135A +4.79 -> -4.79, V66A:G129A -1.36 -> +1.36)"
            )
        elif pdb == "1CDCA":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1CDC rat CD2d1 core cavity mutants (Lorch et al. 1999 JMB): confirmed destabilizing; "
                "exact negation of M1261 and s8754 single-mutant sums"
            )
        elif pdb == "1SHGA" and (mut in shg_exact_flip_muts or mut_sp in shg_exact_flip_muts):
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1SHG alpha-spectrin SH3 aromatic/Lys variants (Viguera, Vega & Serrano 2002 PNAS): "
                "confirmed native-state destabilizing; exact negation of M1261 T=24 entries"
            )
        elif pdb == "1CAHA" and mut == "H107N:E117A":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1CAH HCA II H107N:E117A (Almstedt et al. 2008 Biochemistry 47:1288-1298): "
                "confirmed destabilizing; exact negation of M1261 (-1.80)"
            )
        elif pdb == "2CI2I" and mut == "K43A:E45A":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "2CI2 K43A:E45A: both constituent singles destabilize (K43A -0.73, E45A -0.64); "
                "exact negation of M1261 (-0.95)"
            )
        elif pdb == "1CHKA" and mut == "W28F:W101F":
            df.at[i, "y_clean"] = -5.80
            df.at[i, "action"] = "fix_typo"
            df.at[i, "reason"] = (
                "1CHK chitosanase W28F:W101F (Honda et al. 1999): 10x decimal typo (-0.58 -> -5.80); "
                "singles sum -7.47, M1261 T=42 is -5.80"
            )
        elif pdb == "1BNIA" and mut == "S85C:H102C":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1BNI barnase S85C:H102C (Clarke & Fersht 1993): engineered disulfide stabilizes by +4.1 to +4.3 kcal/mol "
                "(M1261 +4.30), contradicting PTMUL -5.95; dropped rather than imputing magnitude"
            )
        elif pdb == "1BNIA" and mut == "Y13A:Y17A":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1BNI barnase Y13A:Y17A: core Tyr->Ala double mutant is strongly destabilizing "
                "(M1261 -3.57), contradicting PTMUL +2.23; dropped rather than imputing magnitude"
            )
        elif pdb == "1SHGA" and mut in {"K18Y:K59F:Y57F", "K18Y:Y57F:K59F"}:
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1SHG K18Y:Y57F:K59F (Viguera et al. 2002 PNAS): confirmed destabilizing "
                "(M1261 -2.46 at T=24, -0.82 at T=25), contradicting PTMUL +1.21; dropped due to magnitude ambiguity"
            )
        elif pdb == "1BCXA" and mut == "V98C:A152C":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1BCX xylanase DS2 disulfide V98C:A152C (Wakarchuk et al. 1994): stabilizes Tm by +4.1 C "
                "(M1261 +0.345), contradicting PTMUL -7.53; dropped"
            )
        elif pdb == "1TITA" and mut == "C47S:C63S":
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1TIT titin I27 C47S:C63S: destabilizes by -17.9 kJ/mol (-4.28 kcal/mol), "
                "contradicting PTMUL +3.20 (and M1261 -0.55); dropped"
            )
        elif pdb == "1YCCA" and mut in {"T96A:C102T", "T69E:T96A:C102T"}:
            df.at[i, "action"] = "drop"
            df.at[i, "reason"] = (
                "1YCC yeast iso-1-cytochrome c (Lett et al. 1999 BBA 1432:40-48): rationally engineered stabilizing "
                "mutants (M1261 +0.90, +1.35), contradicting PTMUL -2.23, -2.47; dropped"
            )

    # Resolve the 2 exact duplicate keys in PTMUL
    lzm_dup = df.index[(df["PDB"] == "2LZMA") & (df["mut_info_seq_pos"] == "A41V:V131A")].tolist()
    assert len(lzm_dup) == 2
    mean_val = float(df.loc[lzm_dup, "y_orig"].mean())
    df.at[lzm_dup[0], "y_clean"] = mean_val
    df.at[lzm_dup[0], "action"] = "dedup_mean"
    df.at[lzm_dup[0], "reason"] = "Exact duplicate key A41V:V131A / V131A:A41V (+0.60, +0.66) collapsed to mean +0.63"
    df.at[lzm_dup[1], "action"] = "drop_dup"
    df.at[lzm_dup[1], "reason"] = "Duplicate row of 2LZMA A41V:V131A merged into primary row"

    bni_dup = df.index[(df["PDB"] == "1BNIA") & (df["mut_info_seq_pos"] == "H18G:W94L")].tolist()
    assert len(bni_dup) == 2
    for idx_b in bni_dup:
        df.at[idx_b, "action"] = "drop_conflict_dup"
        df.at[idx_b, "reason"] = (
            "Opposite-sign duplicate H18G:W94L (-0.43) vs W94L:H18G (+0.33) without pH metadata "
            "(strongly pH-dependent His18-Trp94 interaction: pH 5 vs pH 8/9 in M1261); dropped"
        )

    changelog = df[df["action"] != "keep"][
        ["spine_idx", "id", "PDB", "mut_info", "mut_info_seq_pos", "y_orig", "y_clean", "action", "reason"]
    ].copy()
    clean = df[~df["action"].str.startswith("drop")].copy().reset_index(drop=True)
    assert clean["var_key"].is_unique, "PTMULC still has duplicate var_keys!"
    return clean, changelog


# ---------------------------------------------------------------------------
# 2. Build M1261C
# ---------------------------------------------------------------------------
def build_m1261_clean(m_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply primary-source-verified corrections and principled physiological deduplication to M1261."""
    df = m_df.copy()
    df["y_orig"] = df["y"].astype(float)
    df["y_clean"] = df["y_orig"].copy()
    df["action"] = "keep"
    df["reason"] = ""

    daopin_muts = {
        "K135E:K147E",
        "K16E:K135E",
        "K16E:K135E:K147E",
        "K16E:R119E",
        "K16E:R119E:K135E:K147E",
        "K16E:R154E",
        "R119E:K135E",
        "R119E:K135E:K147E",
    }

    shg_t25_inverted = {
        "K18Y:F52Y:K59Y",
        "Y13F:K18F:K59F",
        "Y13F:K18F:Y57F:K59F",
        "Y57F:K59Y",
        "K18Y:K59F",
    }

    for i, r in df.iterrows():
        pdb = r["PDB"]
        mut = str(r["mut_info"])
        mut_sp = str(r["mut_info_seq_pos"])
        y0 = float(r["y_orig"])
        temp = float(r["temp"]) if pd.notna(r["temp"]) else np.nan

        if pdb == "3GDLA":
            df.at[i, "action"] = "drop_non_stability"
            df.at[i, "reason"] = (
                "3GDL ScOMPDC (Richard lab): catalytic transition-state stabilization ddG_ddagger "
                "(-4.8 to -14.0 kcal/mol), NOT protein folding stability"
            )
        elif pdb == "1WPQA":
            df.at[i, "action"] = "drop_non_stability"
            df.at[i, "reason"] = (
                "1WPQ hlGPDH R269A:N270A (+11.50, Richard lab): catalytic transition-state activation "
                "barrier ddG_ddagger, NOT protein folding stability"
            )
        elif pdb == "3X3UA":
            df.at[i, "action"] = "drop_unit_oligomer"
            df.at[i, "reason"] = (
                "3X3U E. coli CutA1 homotrimer (Matsuura et al. 2015 Sci Rep 5:15545): "
                "+5.47 to +22.39 reported on kJ/mol or homotrimer scale (~3-4x monomer kcal/mol)"
            )
        elif pdb == "1CAHA" and mut == "H106A:E116N":
            df.at[i, "action"] = "drop_corrupted"
            df.at[i, "reason"] = (
                "1CAH HCA II H106A:E116N (+12.40, Almstedt et al. 2008): confirmed destabilizing; "
                "+12.40 is sign-inverted and unit-corrupted (kJ/mol)"
            )
        elif pdb == "1OH0A" and mut in {"Y32F:V101L", "Y57F:V101L"}:
            df.at[i, "action"] = "drop_corrupted"
            df.at[i, "reason"] = (
                "1OH0 KSI active-site double mutants (+6.50, +7.90): opposite sign and ~4x magnitude of "
                "curated singles (Y32F +0.20, Y57F -1.22, V101L -1.72; kJ/mol or catalytic ddG_ddagger)"
            )
        elif pdb == "1H7MA":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1H7M T. celer L30e salt-bridge double mutants (Lee et al. 2005 Biochemistry 44:16817-16825; "
                "36 rows = 6 variants x 6 temps): confirmed destabilizing across paper & all 4 single-mutant sets"
            )
        elif pdb == "2LZMA" and mut_sp in daopin_muts:
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "2LZM T4 lysozyme charge-reversal series (Dao-Pin et al. 1991; 16 rows = 8 variants x 2 conds): "
                "exact negation of PTMUL at pH 5/66 C; Dao-Pin et al. confirms destabilizing down to -1.7 kcal/mol"
            )
        elif pdb == "1FLVA":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1FLV Anabaena flavodoxin H34A:F7L & H34A:Y47F (Sancho lab; 4 rows): "
                "H34A (-1.18) and Y47F (-0.76) destabilize; exact negation of PTMUL"
            )
        elif pdb == "1EY0A" and mut_sp in {"V23K:L36E", "V23E:L36K"}:
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1EY0 SNase buried core ion pairs V23K:L36E (+11.30 -> -11.30) & V23E:L36K (+9.30 -> -9.30) "
                "(Garcia-Moreno lab): destabilize Delta+PHS (~12 kcal/mol) down to ~0.6 and ~2.6 kcal/mol"
            )
        elif pdb == "1PDOA" and mut_sp == "W32F:W68F":
            df.at[i, "y_clean"] = -y0
            df.at[i, "action"] = "negate"
            df.at[i, "reason"] = (
                "1PDO E. coli IIA-Man W32F:W68F (Erni lab): both W32F (-1.08) and W68F (-2.15) destabilize; "
                "+5.25 -> -5.25"
            )
        elif pdb == "1SHGA" and mut_sp in shg_t25_inverted and np.isclose(temp, 25.0):
            df.at[i, "action"] = "drop_inverted_dup"
            df.at[i, "reason"] = (
                "1SHG T=25 sign-inverted duplicate of verified T=24 negative entry "
                "(Viguera, Vega & Serrano 2002 PNAS)"
            )
        elif pdb == "2AFGA" and mut_sp == "C83T:C117V" and np.isclose(temp, 24.0):
            df.at[i, "action"] = "drop_inverted_dup"
            df.at[i, "reason"] = (
                "2AFG FGF-1 C83T:C117V T=24 (-1.457, kJ/mol sign-inverted collision): "
                "Blaber lab confirms C83T:C117V stabilizes FGF-1 (keeping T=25 +0.505)"
            )
        elif pdb == "2AFGA" and mut_sp == "L44W:F132W":
            df.at[i, "action"] = "drop_conflict_dup"
            df.at[i, "reason"] = (
                "2AFG L44W:F132W unresolved exact +/-0.93 sign conflict at pH 6 T=24 (+0.931) vs T=25 (-0.930); dropped"
            )
        elif pdb == "2JYSA" and mut_sp == "H22L:T28D":
            df.at[i, "action"] = "drop_conflict_dup"
            df.at[i, "reason"] = (
                "2JYS H22L:T28D unresolved exact +/-0.23 sign conflict at pH 6 (-0.23) vs pH 7 (+0.23); dropped"
            )

    fix_only = df[~df["action"].str.startswith("drop")].copy().reset_index(drop=True)

    dedup_rows = []
    dedup_log = []
    for vk, g in fix_only.groupby("var_key", sort=False):
        if len(g) == 1:
            dedup_rows.append(g.iloc[0])
            continue
        ys = g["y_clean"].to_numpy(float)
        phs = g["pH"].fillna(7.0).to_numpy(float)
        ts = g["temp"].fillna(25.0).to_numpy(float)
        phys_dist = np.abs(phs - 7.0) + np.abs(ts - 25.0) / 20.0
        best_pos = int(np.argmin(phys_dist))
        spread = float(ys.max() - ys.min())
        opp_sign = (ys.max() > 0.05) and (ys.min() < -0.05)

        rep = g.iloc[best_pos].copy()
        if opp_sign and spread > 1.0:
            rep["action"] = (rep["action"] + "+dedup_phys") if rep["action"] != "keep" else "dedup_phys"
            rep["reason"] = (
                (rep["reason"] + "; " if rep["reason"] else "")
                + f"Collapsed {len(g)} pH/T replicates (opp-sign spread={spread:.2f}) -> kept closest to pH 7/25 C "
                  f"(pH={rep['pH']}, T={rep['temp']}, y={rep['y_clean']:.2f})"
            )
        else:
            med_y = float(np.median(ys))
            rep["y_clean"] = med_y
            rep["action"] = (rep["action"] + "+dedup_median") if rep["action"] != "keep" else "dedup_median"
            rep["reason"] = (
                (rep["reason"] + "; " if rep["reason"] else "")
                + f"Collapsed {len(g)} consistent pH/T replicates (spread={spread:.2f}) -> median y={med_y:.2f}"
            )
        dedup_rows.append(rep)
        for pos in range(len(g)):
            if pos == best_pos:
                dedup_log.append({
                    "spine_idx": int(rep["spine_idx"]),
                    "id": rep["id"],
                    "PDB": rep["PDB"],
                    "mut_info": rep["mut_info"],
                    "mut_info_seq_pos": rep["mut_info_seq_pos"],
                    "y_orig": float(rep["y_orig"]),
                    "y_clean": float(rep["y_clean"]),
                    "action": rep["action"],
                    "reason": rep["reason"],
                })
            else:
                dr = g.iloc[pos]
                dedup_log.append({
                    "spine_idx": int(dr["spine_idx"]),
                    "id": dr["id"],
                    "PDB": dr["PDB"],
                    "mut_info": dr["mut_info"],
                    "mut_info_seq_pos": dr["mut_info_seq_pos"],
                    "y_orig": float(dr["y_orig"]),
                    "y_clean": np.nan,
                    "action": "drop_cond_dup",
                    "reason": f"Condition replicate (pH={dr['pH']}, T={dr['temp']}, y={dr['y_clean']:.2f}) collapsed into var_key {vk}",
                })

    clean = pd.DataFrame(dedup_rows).reset_index(drop=True)
    assert clean["var_key"].is_unique, "M1261C still has duplicate var_keys!"

    ch_primary = df[df["action"] != "keep"][
        ["spine_idx", "id", "PDB", "mut_info", "mut_info_seq_pos", "y_orig", "y_clean", "action", "reason"]
    ].copy()
    ch_dedup = pd.DataFrame(dedup_log)
    changelog = pd.concat([ch_primary, ch_dedup], ignore_index=True).drop_duplicates(
        subset=["spine_idx", "action"], keep="last"
    )
    return clean, fix_only, changelog


# ---------------------------------------------------------------------------
# 3. Full SI model roster (exact match to Table S4_thermostability_all)
# ---------------------------------------------------------------------------
# Exact Homology / Overlap strings & overlap flags matching Table S4_thermostability_all
HOMOLOGY_PTMUL = {
    "ESM-MSR (Dual-view default)": ("---", False),
    "ESM-MSR (WT only)": ("---", False),
    "ESM-MSR (indep. mask.)": ("---", False),
    "ESM-MSR ($\\sigma$=0.5)": ("---", False),
    "ESM-MSR ($\\sigma$=0)": ("---", False),
    "ESM-MSR (context control)": ("---", False),
    "SPURS": ("---", False),
    "Mutate Everything": ("---", False),
    "ThermoMPNN": ("---", False),
    "ESMC-600M-MSR": ("---", False),
    "ESMC-600M-MSR ($\\sigma$=0.5)": ("---", False),
    "ESMC-6B-MSR": ("---", False),
    "ESMC-6B-MSR ($\\sigma$=0.5)": ("---", False),
    "UniStab": ("m.03 P.07 H.05 h.02", True),
    "GeoDDG-3D": ("m.73 P.24 H.004", True),
    "ESM3$\\Delta G$": ("H.009 h.34", True),
    "Rosetta": ("---", False),
    "DDGemb": ("m.48 P.32 H.03 h.003", True),
    "DDMut": ("M.80 m.11 P.08 H.02", True),
    "ESMtherm": ("P.13 H.06 h.01 V.001", True),
    "IFUM (WT backbone)": ("M?.001 P.15 H.03 h.001", True),
    "IFUM (ESMFold)": ("M?.001 P.15 H.03 h.001", True),
    "ESM3-small-open": ("---", False),
    "ESM3-small": ("---", False),
    "ESM3-medium": ("---", False),
    "ESM3-large": ("---", False),
    "ESMC-600M": ("---", False),
    "ESMC-6B": ("---", False),
    "ProteinMPNN": ("---", False),
    "ProSST": ("---", False),
}

HOMOLOGY_M1261 = {
    "ESM-MSR (Dual-view default)": ("H$<$.001 h.01", False),
    "ESM-MSR (WT only)": ("H$<$.001 h.01", False),
    "ESM-MSR (indep. mask.)": ("H$<$.001 h.01", False),
    "ESM-MSR ($\\sigma$=0.5)": ("H$<$.001 h.01", False),
    "ESM-MSR ($\\sigma$=0)": ("H$<$.001 h.01", False),
    "ESM-MSR (context control)": ("H$<$.001 h.01", False),
    "ESMC-600M-MSR": ("H$<$.001 h.01", False),
    "ESMC-600M-MSR ($\\sigma$=0.5)": ("H$<$.001 h.01", False),
    "ESMC-6B-MSR": ("H$<$.001 h.01", False),
    "ESMC-6B-MSR ($\\sigma$=0.5)": ("H$<$.001 h.01", False),
    "SPURS": ("H$<$.001 h.01", False),
    "Mutate Everything": ("H$<$.001 h.01", False),
    "ThermoMPNN": ("H$<$.001 h.01", False),
    "UniStab": ("P.06 H.04 h.02", True),
    "GeoDDG-3D": ("m.67 P.28 H.02", True),
    "ESM3$\\Delta G$": ("H.01 h.44", True),
    "Rosetta": ("V.04", False),
    "DDGemb": ("m.39 P.42 H.03 h.004", True),
    "DDMut": ("M.38 m.30 P.23 H.02", True),
    "ESMtherm": ("M.002 P.09 H.04 h.02", True),
    "IFUM (WT backbone)": ("M?.002 P.11 H.02 h.01", True),
    "IFUM (ESMFold)": ("M?.002 P.11 H.02 h.01", True),
    "ESM3-small-open": ("---", False),
    "ESM3-small": ("---", False),
    "ESM3-medium": ("---", False),
    "ESM3-large": ("---", False),
    "ESMC-600M": ("---", False),
    "ESMC-6B": ("---", False),
    "ProteinMPNN": ("---", False),
    "ProSST": ("---", False),
}


def _load_ctx_ctrl(fr: Frame, ds_name: str) -> np.ndarray | None:
    ctx_ds = "PTMUL" if ds_name == "ptmul" else ds_name
    sp = fr.spine
    ids = sp["id"].astype(str).to_numpy(dtype=object)
    preds = []
    for s in (1, 2, 3):
        ctx_base = WORKSPACE_ROOT / 'final_ctx' / 'predictions' / ctx_ds
        p = next(
            (
                resolve_family_dir(ctx_base / sub, 'FINAL_p0') / f's{s}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv'
                for sub in ('checkpoints', 'final_checkpoints')
                if (ctx_base / sub).is_dir()
            ),
            resolve_family_dir(ctx_base / 'checkpoints', 'FINAL_p0') / f's{s}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv',
        )
        if not p.exists():
            return None
        d = pd.read_csv(p, low_memory=False)
        if "id" in d.columns:
            k = d["id"].astype(str).to_numpy(dtype=object)
        else:
            mut_c = "mut_type" if "mut_type" in d.columns else "mut_info_seq_pos"
            pdb_s = d["PDB"].astype(str) if "PDB" in d.columns else (d["code"].astype(str) + d["chain"].astype(str))
            k = (pdb_s + "_" + d[mut_c].astype(str)).to_numpy(dtype=object)
        preds.append(_align_id(ids, k, d["combined_pred"].to_numpy(float)))
    return np.vstack(preds)


def _as_2d(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return a[None, :] if a.ndim == 1 else a


def _seed_sd(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1)) if len(a) >= 2 else float("nan")


def _load_canonical_esmc_comb(fr: Frame, ds_name: str, fam: str, sigma: str) -> np.ndarray | None:
    arrs = []
    for s in (1, 2, 3):
        base = resolve_bench_family_dir(runner_folder(ds_name), fam, s)
        p = base / f"best.ckpt_sigma{sigma}_unmasked_predictions.csv"
        if not p.exists():
            p = base / f"best.ckpt_sigma{sigma}_skip_reverse_unmasked_predictions.csv"
        if not p.exists():
            continue
        d = _extract_frame_preds_from_csv(fr.spine, p, ds_name)
        if d and ("comb" in d or "wt" in d):
            arrs.append(np.asarray(d.get("comb", d["wt"]), dtype=float))
    return np.stack(arrs, axis=0) if arrs else None


def get_full_si_models(fr: Frame, ds_name: str) -> list[tuple[str, str, bool, str, np.ndarray]]:
    """Return canonical HR SI models (6-group contract; NO sigma=0, NO non-epistasis context control):
    (canonical_model_key, family_key, overlap_flag, homology_note, preds_2d[n_seeds, N]).
    """
    ds_cur = "ptmulc" if ds_name == "ptmul" else "m1261c"

    def _esm3(name: str) -> np.ndarray:
        d = load_model_on_frame(fr, ds_name, name)
        assert "comb" in d, f"Failed to load {name} on {ds_name}"
        return _as_2d(d["comb"])

    def _entry(key: str, arr: np.ndarray) -> tuple[str, str, bool, str, np.ndarray]:
        ov = C.is_leaked(key, ds_cur, canonical_megascale=False)
        note = C.LEAK_INDEX.lookup_code(key, ds_cur, canonical_megascale=False) or "---"
        return (key, model_family_for_seed_pairing(key), ov, note, _as_2d(arr))

    rows: list[tuple[str, str, bool, str, np.ndarray]] = [
        _entry("ESM-MSR", fr.pred("msrp0:comb")),
        _entry("ESM-MSR (WT-view only)", fr.pred("msrp0:wt")),
        _entry("ESM-MSR (indep. mask.)", _esm3(MSR_INDEP_NAME)),
        _entry("ESM-MSR σ=0.5", fr.pred("msrp0@0.5:comb")),
        _entry("ESMC-600M-MSR", _esm3(ESMC_MSR_NAME)),
        _entry("ESMC-600M-MSR σ=0.5", _esm3(ESMC_MSR_S05_NAME)),
        _entry("ESMC-6B-MSR", _esm3(ESMC6B_MSR_NAME)),
        _entry("ESMC-6B-MSR σ=0.5", _esm3(ESMC6B_MSR_S05_NAME)),
        _entry("ESM3-small-open", _esm3(ESM3_SO_NAME)),
        _entry("ESM3-small", _esm3(ESM3_S_NAME)),
        _entry("ESM3-medium", _esm3(ESM3_M_NAME)),
        _entry("ESM3-large", _esm3(ESM3_L_NAME)),
        _entry("ESMC-600M", _esm3(ESMC_ZS_NAME)),
        _entry("ESMC-6B", _esm3(ESMC6B_ZS_NAME)),
        _entry("ProteinMPNN", fr.pred("pmpnn")),
        _entry("ProSST", fr.pred("prosst")),
        _entry("Mutate Everything (Stage 2)", fr.pred("me2")),
        _entry("ThermoMPNN-D", fr.pred("tmpnnd")),
        _entry("SPURS-multi", fr.pred("spursm")),
    ]
    for key, pk in (
        ("UniStab", "unistab"),
        ("GeoDDG-3D", "geoddg"),
        ("ESM3ΔG", "esm3dg"),
        ("Rosetta", "rosetta"),
        ("DDGemb", "ddgemb"),
        ("DDMut", "ddmut"),
        ("ESMtherm", "esmtherm"),
        ("IFUM (WT backbone)", "ifum_wt"),
        ("IFUM (ESMFold)", "ifum_esmfold"),
    ):
        if fr.has(pk):
            rows.append(_entry(key, fr.pred(pk)))
    rows.sort(key=lambda x: C.canonical_sort_key(x[0], msr_first="ESM-MSR"))
    return rows


def get_canonical_megascale_si_models(
    mega_fr: Frame, hr_fr: Frame, ds_name: str, subset_nonhom: bool = False
) -> list[tuple[str, str, bool, str, np.ndarray]]:
    """Return full Canonical MegaScale (`mega_splits`) retrains (incl. 4 ESMC-MSR variants)
    + all zero-shot (incl. ESMC-600M & ESMC-6B) & externally supervised comparators."""
    ds_cur = ("ptmulc_mnh" if subset_nonhom else "ptmulc") if ds_name == "ptmul" else ("m1261c_mnh" if subset_nonhom else "m1261c")

    def _esm3(name: str) -> np.ndarray:
        d = load_model_on_frame(hr_fr, ds_name, name)
        assert "comb" in d, f"Failed to load {name} on {ds_name}"
        return _as_2d(d["comb"])

    def _entry(key: str, arr: np.ndarray) -> tuple[str, str, bool, str, np.ndarray]:
        ov = C.is_leaked(key, ds_cur, canonical_megascale=True)
        note = C.LEAK_INDEX.lookup_code(key, ds_cur.replace("_mnh", ""), canonical_megascale=True) or "---"
        return (key, model_family_for_seed_pairing(key), ov, note, _as_2d(arr))

    rows: list[tuple[str, str, bool, str, np.ndarray]] = [
        _entry("ESM-MSR", mega_fr.pred("msrp0:comb")),
        _entry("ESM-MSR (WT-view only)", mega_fr.pred("msrp0:wt")),
        _entry("ESM-MSR σ=0.5", mega_fr.pred("msrp0@0.5:comb")),
    ]
    for mname, fam, sig in (
        ("ESMC-600M-MSR", "FINAL_p0_mega_esmc600m", "1.0"),
        ("ESMC-600M-MSR σ=0.5", "FINAL_p0_mega_esmc600m", "0.5"),
        ("ESMC-6B-MSR", "FINAL_p0_mega_esmc6b", "1.0"),
        ("ESMC-6B-MSR σ=0.5", "FINAL_p0_mega_esmc6b", "0.5"),
    ):
        arr_e = _load_canonical_esmc_comb(hr_fr, ds_name, fam, sig)
        if arr_e is not None:
            rows.append(_entry(mname, arr_e))

    rows.extend([
        _entry("ESM3-small-open", _esm3(ESM3_SO_NAME)),
        _entry("ESM3-small", _esm3(ESM3_S_NAME)),
        _entry("ESM3-medium", _esm3(ESM3_M_NAME)),
        _entry("ESM3-large", _esm3(ESM3_L_NAME)),
        _entry("ESMC-600M", _esm3(ESMC_ZS_NAME)),
        _entry("ESMC-6B", _esm3(ESMC6B_ZS_NAME)),
        _entry("ProteinMPNN", hr_fr.pred("pmpnn")),
        _entry("ProSST", hr_fr.pred("prosst")),
        _entry("Mutate Everything (Stage 2)", mega_fr.pred("me2")),
        _entry("ThermoMPNN-D", mega_fr.pred("tmpnnd")),
        _entry("SPURS-multi", mega_fr.pred("spursm")),
    ])
    if mega_fr.has("tmpnndpub"):
        rows.append(_entry("ThermoMPNN-D (published)", mega_fr.pred("tmpnndpub")))
    if mega_fr.has("spurspubm"):
        rows.append(_entry("SPURS-multi (published)", mega_fr.pred("spurspubm")))
    for key, pk in (
        ("UniStab", "unistab"),
        ("GeoDDG-3D", "geoddg"),
        ("ESM3ΔG", "esm3dg"),
        ("Rosetta", "rosetta"),
        ("DDGemb", "ddgemb"),
        ("DDMut", "ddmut"),
        ("ESMtherm", "esmtherm"),
        ("IFUM (WT backbone)", "ifum_wt"),
        ("IFUM (ESMFold)", "ifum_esmfold"),
    ):
        if hr_fr.has(pk):
            rows.append(_entry(key, hr_fr.pred(pk)))
    rows.sort(key=lambda x: C.canonical_sort_key(x[0], msr_first="ESM-MSR"))
    return rows


# ---------------------------------------------------------------------------
# 4. Paired [mutation x seed] bootstrap evaluation
# ---------------------------------------------------------------------------
def eval_models_with_bootstrap(
    y: np.ndarray,
    models: list[tuple[str, str, bool, str, np.ndarray]],
    idx: np.ndarray,
    B: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    n = len(y)
    assert len(idx) == n
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(B, n))

    def _compute(preds_2d: np.ndarray, fam: str) -> tuple[float, float, float, float, float, float, int, int, np.ndarray]:
        sub = preds_2d[:, idx]
        ns = sub.shape[0]
        rhos, rs, rmses = [], [], []
        n_scored = 0
        for s in range(ns):
            ok = np.isfinite(y) & np.isfinite(sub[s])
            n_scored = int(ok.sum())
            rhos.append(float(spearmanr(sub[s, ok], y[ok]).statistic))
            rs.append(float(pearsonr(sub[s, ok], y[ok]).statistic))
            rmses.append(float(np.sqrt(np.mean((sub[s, ok] - y[ok]) ** 2))))
        pt_rho, sd_rho = float(np.mean(rhos)), _seed_sd(rhos)
        pt_r, sd_r = float(np.mean(rs)), _seed_sd(rs)
        pt_rmse, sd_rmse = float(np.mean(rmses)), _seed_sd(rmses)

        sw = seed_weights_for_family(fam, ns, B, base_seed=seed)
        reps = np.empty(B, dtype=float)
        for b in range(B):
            bi = boot_indices[b]
            yb = y[bi]
            val_b = 0.0
            for s in range(ns):
                w = sw[b, s]
                if w == 0.0:
                    continue
                pb = sub[s, bi]
                ok = np.isfinite(yb) & np.isfinite(pb)
                val_b += w * float(spearmanr(pb[ok], yb[ok]).statistic)
            reps[b] = val_b
        return pt_rho, sd_rho, pt_r, sd_r, pt_rmse, sd_rmse, n_scored, ns, reps

    ref_entry = next(m for m in models if m[0] == "ESM-MSR")
    ref_rho, _, _, _, _, _, _, _, ref_reps = _compute(ref_entry[4], ref_entry[1])

    rows = []
    for disp, fam, ov, hom_note, arr in models:
        pt_rho, sd_rho, pt_r, sd_r, pt_rmse, sd_rmse, n_sc, ns, reps = _compute(arr, fam)
        if disp == "ESM-MSR":
            p_one, ci_lo, ci_hi = np.nan, np.nan, np.nan
        else:
            bt = paired_boot_test(ref_reps, reps, point_a=ref_rho, point_b=pt_rho, alternative="greater")
            p_one, ci_lo, ci_hi = bt["p_one_gt"], bt["lo"], bt["hi"]
        rows.append({
            "model": disp,
            "family": fam,
            "overlap": ov,
            "homology_note": hom_note,
            "n_seeds": int(ns),
            "n_scored": n_sc,
            "n_total": n,
            "rho": pt_rho,
            "rho_sd": sd_rho,
            "pearson_r": pt_r,
            "pearson_r_sd": sd_r,
            "rmse": pt_rmse,
            "rmse_sd": sd_rmse,
            "p_one_vs_msr": p_one,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "B": B,
        })
    return pd.DataFrame(rows)


def build_mapped_export(clean_df: pd.DataFrame, orig_cols: list[str] | None = None, dataset_name: str | None = None) -> pd.DataFrame:
    df = clean_df.copy().reset_index(drop=True)
    df["ddG"] = df["y_clean"].astype(float)
    df["y_orig"] = df["y_orig"].astype(float)
    df["curation_action"] = df["action"].astype(str)
    df["curation_reason"] = df["reason"].astype(str)
    if "mut_type" not in df.columns and "mut_info_seq_pos" in df.columns:
        df["mut_type"] = df["mut_info_seq_pos"].astype(str)
    if "mut_type_pdb" not in df.columns and "mut_info" in df.columns:
        df["mut_type_pdb"] = df["mut_info"].astype(str)
    return normalize_mapped_df(df, dataset_name=dataset_name)


# ---------------------------------------------------------------------------
# 5. LaTeX Supplementary Table Generators (exact match to Table S4 style)
# ---------------------------------------------------------------------------
def _fmt_num(v: float, dec: int = 3, bold: bool = False) -> str:
    if pd.isna(v):
        return "---"
    s = f"{v:.{dec}f}"
    if s.startswith("-"):
        s = "$-$" + s[1:]
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_delta(v: float, dec: int = 3) -> str:
    if pd.isna(v):
        return "---"
    if abs(v) < 0.5 * (10 ** (-dec)):
        return f"+{0.0:.{dec}f}"
    if v > 0:
        return f"+{v:.{dec}f}"
    return "$-$" + f"{abs(v):.{dec}f}"


def _fmt_p(p: float, B: int) -> str:
    if pd.isna(p):
        return "---"
    if p <= 1.0 / (B + 1) + 1e-12 or p < 1e-3:
        return r"$<10^{-3}$" if B >= 1000 else r"$<0.01$"
    return f"{p:.3f}"


def _fmt_partial(val_s: str, n_sc: int, n_tot: int) -> str:
    if 0 < n_sc < n_tot:
        return val_s + f"\\textsuperscript{{\\textcolor{{orange!80!black}}{{\\textbf{{{n_sc}/{n_tot}}}}}}}"
    return val_s


def _best_clean_set(df: pd.DataFrame, col: str, higher_better: bool, exclude_overlap: bool = True) -> set[str]:
    sub = df[~df["overlap"]] if exclude_overlap else df
    # Exclude internal context control from bolding if ESM-MSR is already clean, matching Table S4
    sub = sub[~sub["model"].isin(["ESM-MSR (context control)", "ESM-MSR (indep. mask.)"])]
    if len(sub) == 0:
        return set()
    vals = sub[col].to_numpy(float)
    if not np.isfinite(vals).any():
        return set()
    best = float(np.nanmax(vals) if higher_better else np.nanmin(vals))
    return set(sub.loc[np.isclose(vals, best, atol=5e-4), "model"])


def build_table_s4f_curation_summary(sh_orig_stats: tuple, sh_clean_stats: tuple) -> str:
    n_o, r_o, rho_o, rmse_o = sh_orig_stats
    n_c, r_c, rho_c, rmse_c = sh_clean_stats
    return rf"""\begin{{table}}[H]
\centering
\caption{{\textbf{{Primary-Literature Curation Audit of Multi-Mutant Thermostability Benchmarks (PTMUL $\to$ PTMULC and M1261 $\to$ M1261C)}}. Verified modifications constructing PTMULC ($914 \to 904$ variants, 89 PDBs) and M1261C ($1{{,}}261 \to 982$ variants, 130 PDBs) strictly from primary publications, $\Delta\Delta G$-only single-mutant cross-checks, and database contradictions---never model predictions. Retained as genuine: \texttt{{1CEY}} (CheY F14N $+2.9\text{{ kcal/mol}}$; apparent mismatch in Table~\ref{{tab:si_ptmul_excluded_prots}} stems from an inverted \texttt{{s8754}} single-mutant lookup, not PTMUL), \texttt{{1ARR}}, and \texttt{{1AV1}}. Inter-dataset agreement across shared variants rises from $r={r_o:.3f}$, $\rho={rho_o:.3f}$, $\text{{RMSE}}={rmse_o:.3f}\text{{ kcal/mol}}$ ($n={n_o}$) to $r={r_c:.3f}$, $\rho={rho_c:.3f}$, $\text{{RMSE}}={rmse_c:.3f}\text{{ kcal/mol}}$ ($n={n_c}$). Full changelogs: \texttt{{analysis/reference/\{{ptmulc,m1261c\}}\_changelog.csv}}.}}
\label{{tab:si_ptmulc_m1261c_curation}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}llrrl@{{}}}}
\toprule
Dataset & Error Class & Rows & Action & Primary Evidence \& Literature Basis \\
\midrule
PTMUL & Whole-study sign inversion (\texttt{{1BVCA}}, pH 9 / 82\,$^\circ$C myoglobin) & 22 & Negate & Exact negation of M1261 (\texttt{{1U7SA}}) and curated singles (\texttt{{q3421}}/\texttt{{s8754}}) \\
PTMUL & Whole-study sign inversion (\texttt{{1CDCA}}, rat CD2d1 core cavities) & 4 & Negate & Destabilizing core truncations (Lorch et al.\ 1999); exact negation of M1261 \& \texttt{{s8754}} \\
PTMUL & Study-subset sign inversion (\texttt{{1SHGA}}, $\alpha$-spectrin SH3) & 5 & Negate & Native-state destabilizing aromatic/Lys mutants (Viguera et al.\ 2002); negates M1261 $T=24$ \\
PTMUL & Single-variant sign inversion (\texttt{{1CAHA}} H107N:E117A; \texttt{{2CI2I}} K43A:E45A) & 2 & Negate & Destabilizing (Almstedt et al.\ 2008; CI2 singles sum $-1.37$); exact negation of M1261 \\
PTMUL & $10\times$ decimal transcription typo (\texttt{{1CHKA}} W28F:W101F) & 1 & Fix ($-0.58 \to -5.80$) & Singles sum $-7.47\text{{ kcal/mol}}$ (Honda et al.\ 1999); M1261 $T=42$ is $-5.80$ \\
PTMUL & Corrupted sign + ambiguous magnitude (\texttt{{1BNIA}}, \texttt{{1SHGA}}, \texttt{{1BCXA}}, \texttt{{1TITA}}, \texttt{{1YCCA}}) & 7 & Drop & Confirmed wrong sign (Clarke \& Fersht 1993; Wakarchuk et al.\ 1994; Lett et al.\ 1999) \\
PTMUL & Duplicate mutation keys (\texttt{{2LZMA}} A41V:V131A; \texttt{{1BNIA}} H18G:W94L) & 4 $\to$ 1 & Mean / drop & Consistent \texttt{{2LZMA}} pair averaged ($+0.63$); opposite-sign \texttt{{1BNIA}} pH conflict dropped \\
\midrule
M1261 & Non-stability enzyme catalysis ($\Delta\Delta G^\ddagger$: \texttt{{3GDLA}} ScOMPDC; \texttt{{1WPQA}} hlGPDH) & 12 & Drop & Catalytic transition-state barriers ($\Delta\Delta G^\ddagger$, Richard lab), not folding stability \\
M1261 & Unit / homotrimer scale \& corruption (\texttt{{3X3UA}} CutA1; \texttt{{1OH0A}}; \texttt{{1CAHA}}) & 9 & Drop & CutA1 kJ/mol or homotrimer scale ($+5.5$ to $+22.4$, Matsuura et al.\ 2015); KSI/HCA II unit errors \\
M1261 & Whole-study sign inversion (\texttt{{1H7MA}}, \textit{{T.\ celer}} L30e; 6 variants $\times$ 6 temps) & 36 & Negate & Destabilizing salt-bridge Ala/Met mutants (Lee et al.\ 2005) across paper \& 4 single-mutant sets \\
M1261 & Whole-study sign inversion (\texttt{{2LZMA}}, Dao-Pin et al.\ 1991; 8 variants $\times$ 2 conds) & 16 & Negate & Charge-reversal variants destabilize to $-1.7\text{{ kcal/mol}}$; pH 5/66\,$^\circ$C exact negation of PTMUL \\
M1261 & Study / single-variant sign inversion (\texttt{{1FLVA}} 4; \texttt{{1EY0A}} 2; \texttt{{1PDOA}} 1) & 7 & Negate & Flavodoxin (Sancho lab), SNase core ion pairs (Garc\'ia-Moreno lab), IIA$^\text{{Man}}$ (Erni lab) \\
M1261 & Sign-inverted merge duplicates (\texttt{{1SHGA}} $T=25$, \texttt{{2AFGA}}, \texttt{{2JYSA}}) & 10 & Drop & Inverted $T=25$ copies of $T=24$ entries (Viguera et al.\ 2002; Blaber lab) \& $\pm y$ conflicts \\
M1261 & Condition-replicate deduplication (167 unique keys across pH / $T$) & $-248$ & Collapse & Median of consistent replicates (155 keys); closest to pH 7 / 25\,$^\circ$C for pH/T sign reversals (12 keys) \\
\bottomrule
\end{{tabular}}
}}
\end{{table}}
"""


def _render_longtable_blocks(
    blocks: list[tuple[str, pd.DataFrame, pd.DataFrame, bool]],
    caption_title: str,
    caption_body: str,
    label: str,
    B: int,
    *,
    canonical: bool = False,
) -> str:
    n_cols = 7  # Model, rho, delta_rho, r, RMSE, delta_RMSE, p (NO Overlap col!)
    body_rows: list[str] = []
    for b_idx, (header, orig_df, clean_df, show_deltas) in enumerate(blocks):
        if b_idx > 0:
            body_rows.append(r"\midrule")
        body_rows.append(rf"\multicolumn{{{n_cols}}}{{@{{}}l}}{{{header}}} \\*")
        body_rows.append(r"\midrule")

        m = clean_df.merge(
            orig_df[["model", "rho", "pearson_r", "rmse"]].rename(
                columns={"rho": "rho_orig", "pearson_r": "r_orig", "rmse": "rmse_orig"}
            ),
            on="model",
            how="left",
        )
        m["leaked"] = m["overlap"].astype(bool)
        row_dicts = m.to_dict(orient="records")
        b_rho = C.bold_best_clean(row_dicts, "rho", higher_is_better=True, decimals=3)
        b_r = C.bold_best_clean(row_dicts, "pearson_r", higher_is_better=True, decimals=3)
        b_rmse = C.bold_best_clean(row_dicts, "rmse", higher_is_better=False, decimals=3)

        has_6b_partial = any(str(r["model"]).startswith("ESMC-6B-MSR") and int(r["n_seeds"]) < 3 for r in row_dicts)
        prev_grp = None
        for i, r in enumerate(row_dicts):
            mod = str(r["model"])
            n_sc, n_tot = int(r["n_scored"]), int(r["n_total"])
            ns = int(r["n_seeds"])
            cov_b = (ns, 3) if (canonical and mod.startswith("ESMC-6B-MSR") and ns < 3) else None
            disp = C.standardize_model_name(mod, leaked=bool(r["leaked"]), cov_badge=cov_b)
            var_badge = C.fmt_cov_badge(n_sc, n_tot) if (0 < n_sc < n_tot) else ""
            rho_s = C.fmt_val_sd(r["rho"], r.get("rho_sd"), digits=3, bold=(i in b_rho), suffix=var_badge)
            drho_s = C.fmt_val_sd(r["rho"] - r["rho_orig"], None, digits=3, signed=True) if show_deltas else C.MISSING_NA
            r_s = C.fmt_val_sd(r["pearson_r"], r.get("pearson_r_sd"), digits=3, bold=(i in b_r))
            rm_s = C.fmt_val_sd(r["rmse"], r.get("rmse_sd"), digits=3, bold=(i in b_rmse))
            drm_s = C.fmt_val_sd(r["rmse"] - r["rmse_orig"], None, digits=3, signed=True) if show_deltas else C.MISSING_NA
            p_s = C.fmt_p(r["p_one_vs_msr"], B=B)
            prev_grp = C.append_grouped_row(
                body_rows, prev_grp, mod,
                f"{disp} & {rho_s} & {drho_s} & {r_s} & {rm_s} & {drm_s} & {p_s} \\\\",
                n_cols=n_cols, canonical=canonical, has_6b_2of3=has_6b_partial, longtable_nobreak=True,
            )

    return C.render_longtable(
        caption_title=caption_title,
        caption_body=caption_body,
        label=label,
        col_spec="lcccccc",
        header_lines=[r"Model & $\rho$ & $\Delta\rho$ & $r$ & RMSE & $\Delta$RMSE & $p$ \\"],
        body_rows=body_rows,
        ncols=n_cols,
        fontsize=r"\footnotesize",
        tabcolsep="3.5pt",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000, help="Bootstrap replicates (default 1000 Pre-publication per Rule 8)")
    ap.add_argument("--fast", action="store_true", help="Draft mode (B=100)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write_curated_data", action="store_true", help="Also rewrite data/preprocessed & analysis/reference changelogs (disabled by default to keep data/ read-only)")
    ap.add_argument("--write_legacy_s4gh", action="store_true", help="Also emit standalone legacy table_S4g/S4h (superseded by build_si_latex_tables.py S4b/S4c absorption)")
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    SI_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    SI_SRC_DIR.mkdir(parents=True, exist_ok=True)

    pt_fr = load_frame("ptmul")
    m_fr = load_frame("m1261")
    pt_mega_fr = load_mega_ext_frame("ptmul")
    m_mega_fr = load_mega_ext_frame("m1261")
    assert list(pt_mega_fr.spine["id"]) == list(pt_fr.spine["id"])
    assert list(m_mega_fr.spine["id"]) == list(m_fr.spine["id"])

    pt_raw = pd.read_csv(PREPROC_DIR / "ptmul_mapped.csv")
    m_raw = pd.read_csv(PREPROC_DIR / "m1261_mapped.csv")

    pt_aligned = align_raw_to_spine(pt_fr, pt_raw, "ddG")
    m_aligned = align_raw_to_spine(m_fr, m_raw, "ddG")

    # 1. Build PTMULC & M1261C
    pt_clean, pt_log = build_ptmul_clean(pt_aligned, m_aligned)
    m_clean, m_fix_only, m_log = build_m1261_clean(m_aligned)

    sh_orig = pt_aligned.groupby("seq_key", as_index=False)["y"].mean().merge(
        m_aligned.groupby("seq_key", as_index=False)["y"].median(), on="seq_key", suffixes=("_pt", "_m")
    )
    sh_clean = pt_clean[["seq_key", "y_clean"]].merge(
        m_clean[["seq_key", "y_clean"]], on="seq_key", suffixes=("_pt", "_m")
    )
    sh_orig_stats = (
        len(sh_orig),
        float(pearsonr(sh_orig["y_pt"], sh_orig["y_m"]).statistic),
        float(spearmanr(sh_orig["y_pt"], sh_orig["y_m"]).statistic),
        float(np.sqrt(np.mean((sh_orig["y_pt"] - sh_orig["y_m"]) ** 2))),
    )
    sh_clean_stats = (
        len(sh_clean),
        float(pearsonr(sh_clean["y_clean_pt"], sh_clean["y_clean_m"]).statistic),
        float(spearmanr(sh_clean["y_clean_pt"], sh_clean["y_clean_m"]).statistic),
        float(np.sqrt(np.mean((sh_clean["y_clean_pt"] - sh_clean["y_clean_m"]) ** 2))),
    )
    print(f"[Cross-dataset consistency] Orig (n={sh_orig_stats[0]}): r={sh_orig_stats[1]:.4f}, rho={sh_orig_stats[2]:.4f}, RMSE={sh_orig_stats[3]:.3f}")
    print(f"[Cross-dataset consistency] PTMULC/M1261C (n={sh_clean_stats[0]}): r={sh_clean_stats[1]:.4f}, rho={sh_clean_stats[2]:.4f}, RMSE={sh_clean_stats[3]:.3f}")

    if args.write_curated_data:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        atomic_to_csv(build_mapped_export(pt_clean, dataset_name="ptmulc"), PREPROC_DIR / "ptmulc_mapped.csv", index=False)
        atomic_to_csv(build_mapped_export(m_clean, dataset_name="m1261c"), PREPROC_DIR / "m1261c_mapped.csv", index=False)
        atomic_to_csv(pt_log, REF_DIR / "ptmulc_changelog.csv", index=False)
        atomic_to_csv(m_log, REF_DIR / "m1261c_changelog.csv", index=False)

    # 2. Full HR SI model evaluation at B
    print(f"\n[Scoring full HR SI model roster at B={B}...]", flush=True)
    pt_si_models = get_full_si_models(pt_fr, "ptmul")
    m_si_models = get_full_si_models(m_fr, "m1261")

    pt_orig_sc = eval_models_with_bootstrap(pt_aligned["y"].to_numpy(float), pt_si_models, pt_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    pt_clean_sc = eval_models_with_bootstrap(pt_clean["y_clean"].to_numpy(float), pt_si_models, pt_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    m_orig_sc = eval_models_with_bootstrap(m_aligned["y"].to_numpy(float), m_si_models, m_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_clean_sc = eval_models_with_bootstrap(m_clean["y_clean"].to_numpy(float), m_si_models, m_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    # Check M1261C excluding 1SAN (n=981)
    m_no1san = m_clean[m_clean["code"].str.upper() != "1SAN"].reset_index(drop=True)
    m_no1san_sc = eval_models_with_bootstrap(m_no1san["y_clean"].to_numpy(float), m_si_models, m_no1san["spine_idx"].to_numpy(int), B=min(B, 100), seed=args.seed)
    max_1san_diff = float(np.max(np.abs(m_no1san_sc["rho"].to_numpy() - m_clean_sc["rho"].to_numpy())))
    print(f"  Max |rho(M1261C n=982) - rho(M1261C excl. 1SAN n=981)|: {max_1san_diff:.5f}", flush=True)

    # 3. Canonical MegaScale retrains (incl. 4 ESMC-MSR + ESMC-600M/6B ZS; full + mutually non-homologous)
    print(f"[Scoring Canonical MegaScale retrains (incl. ESMC-MSR) at B={B}...]", flush=True)
    pt_mega_models = get_canonical_megascale_si_models(pt_mega_fr, pt_fr, "ptmul", subset_nonhom=False)
    m_mega_models = get_canonical_megascale_si_models(m_mega_fr, m_fr, "m1261", subset_nonhom=False)

    pt_mega_orig = eval_models_with_bootstrap(pt_aligned["y"].to_numpy(float), pt_mega_models, pt_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    pt_mega_clean = eval_models_with_bootstrap(pt_clean["y_clean"].to_numpy(float), pt_mega_models, pt_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    m_mega_orig = eval_models_with_bootstrap(m_aligned["y"].to_numpy(float), m_mega_models, m_aligned["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_mega_clean = eval_models_with_bootstrap(m_clean["y_clean"].to_numpy(float), m_mega_models, m_clean["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    nf_p = SI_SRC_DIR / "_mega_splits_ext_node_flags.csv"
    nf = pd.read_csv(nf_p)
    bad_nodes = set(nf.loc[nf["homologous"], "node"].astype(str)) | {"test_1SAN_A", "test_1WY3_A", "test_2TMA_A"}
    pt_nh = pt_clean[~("test_" + pt_clean["code"].astype(str).str.upper() + "_" + pt_clean["chain"].astype(str)).isin(bad_nodes)].reset_index(drop=True)
    m_nh = m_clean[~("test_" + m_clean["code"].astype(str).str.upper() + "_" + m_clean["chain"].astype(str)).isin(bad_nodes)].reset_index(drop=True)

    pt_mega_nh_models = get_canonical_megascale_si_models(pt_mega_fr, pt_fr, "ptmul", subset_nonhom=True)
    m_mega_nh_models = get_canonical_megascale_si_models(m_mega_fr, m_fr, "m1261", subset_nonhom=True)
    pt_mega_nh = eval_models_with_bootstrap(pt_nh["y_clean"].to_numpy(float), pt_mega_nh_models, pt_nh["spine_idx"].to_numpy(int), B=B, seed=args.seed)
    m_mega_nh = eval_models_with_bootstrap(m_nh["y_clean"].to_numpy(float), m_mega_nh_models, m_nh["spine_idx"].to_numpy(int), B=B, seed=args.seed)

    # Save unified source_data caches for build_si_latex_tables.py absorption into HR Multi-Mutant & Canonical Thermo
    def _pack_stats(clean_df: pd.DataFrame, orig_df: pd.DataFrame | None, ds_key: str, bm_lbl: str, subset_tag: str, n_clust: int) -> pd.DataFrame:
        df_o = clean_df.copy()
        if orig_df is not None:
            o_map = orig_df.set_index("model")[["rho", "rmse"]]
            df_o["delta_rho"] = df_o["rho"] - df_o["model"].map(o_map["rho"])
            df_o["delta_rmse"] = df_o["rmse"] - df_o["model"].map(o_map["rmse"])
        else:
            df_o["delta_rho"] = np.nan
            df_o["delta_rmse"] = np.nan
        df_o["dataset_key"] = ds_key
        df_o["benchmark"] = bm_lbl
        df_o["subset_tag"] = subset_tag
        df_o["n_clusters"] = int(n_clust)
        df_o["n_units"] = int(n_clust)
        df_o["n_variants"] = df_o["n_scored"].astype(int)
        df_o["n_total_variants"] = df_o["n_total"].astype(int)
        df_o["value"] = df_o["rho"]
        df_o["value_sd"] = df_o["rho_sd"]
        df_o["p_one_sided"] = df_o["p_one_vs_msr"]
        return df_o

    df_hr_all = pd.concat([
        _pack_stats(m_clean_sc, m_orig_sc, "m1261c", "M1261C", "full", int(m_clean["code"].nunique())),
        _pack_stats(pt_clean_sc, pt_orig_sc, "ptmulc", "PTMULC", "full", int(pt_clean["code"].nunique())),
    ], ignore_index=True)
    atomic_to_csv(df_hr_all, SI_SRC_DIR / "_ptmulc_m1261c_hr_stats.csv", index=False)

    df_can_all = pd.concat([
        _pack_stats(m_mega_clean, m_mega_orig, "m1261c", "M1261C", "full", int(m_clean["code"].nunique())),
        _pack_stats(pt_mega_clean, pt_mega_orig, "ptmulc", "PTMULC", "full", int(pt_clean["code"].nunique())),
        _pack_stats(m_mega_nh, None, "m1261c_mnh", "M1261C (MNH)", "mutually_nonhomologous", int(m_nh["code"].nunique())),
        _pack_stats(pt_mega_nh, None, "ptmulc_mnh", "PTMULC (MNH)", "mutually_nonhomologous", int(pt_nh["code"].nunique())),
    ], ignore_index=True)
    atomic_to_csv(df_can_all, SI_SRC_DIR / "_ptmulc_m1261c_canonical_stats.csv", index=False)

    # 4. Generate clean standalone LaTeX tables (S4f curation; legacy S4g/S4h only if --write_legacy_s4gh)
    tex_s4f = build_table_s4f_curation_summary(sh_orig_stats, sh_clean_stats)
    atomic_write_text(SI_TABLES_DIR / "table_S4f_ptmulc_m1261c_curation_summary.tex", tex_s4f)

    written = [
        SI_SRC_DIR / "_ptmulc_m1261c_hr_stats.csv",
        SI_SRC_DIR / "_ptmulc_m1261c_canonical_stats.csv",
        SI_TABLES_DIR / "table_S4f_ptmulc_m1261c_curation_summary.tex",
    ]
    if args.write_legacy_s4gh:
        b_fmt = f"{B:,}".replace(",", "{,}")
        cap_s4g = C.build_standard_caption(
            (
                r"Primary-literature-curated multi-mutant sensitivity benchmarks M1261C ($n=982$ variants, 130 clusters) "
                r"and PTMULC ($n=904$ variants, 89 clusters; curation log in Table~\ref{tab:si_ptmulc_m1261c_curation}) for Homology-Restricted models. "
                r"$\Delta\rho$ and $\Delta$RMSE measure shifts relative to uncurated M1261 ($n=1{,}261$) and PTMUL ($n=914$); "
                rf"excluding the single \texttt{{1SAN}} homologous row in M1261C ($n=981$) shifts every model's $\rho$ by $\le {max_1san_diff:.4f}$."
            ),
            metrics_note=r"Values report mean $\pm$ SD across independent training seeds ($n=3$ for transfer-learned models; $n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).",
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired mutation $\times$ seed bootstrap ($B={b_fmt}$; uncorrected).",
            missing_note=r"Orange superscripts (\textsuperscript{\textcolor{orange!85!black}{\textbf{X/Y}}}) denote partial variant coverage.",
        )
        blocks_s4g = [
            (r"\textbf{M1261C} (Curated multi-mutant; $n=982$, 130 clusters; $\Delta$ vs.\ M1261)", m_orig_sc, m_clean_sc, True),
            (r"\textbf{PTMULC} (Curated multi-mutant; $n=904$, 89 clusters; $\Delta$ vs.\ PTMUL)", pt_orig_sc, pt_clean_sc, True),
        ]
        tex_s4g = _render_longtable_blocks(
            blocks_s4g,
            "Curated Multi-Mutant Thermostability Benchmarks (M1261C and PTMULC; Homology-Restricted Models)",
            cap_s4g, "tab:si_ptmulc_m1261c_all_models", B, canonical=False,
        )
        atomic_write_text(SI_TABLES_DIR / "table_S4g_ptmulc_m1261c_all_models.tex", tex_s4g)

        cap_s4h = C.build_standard_caption(
            (
                r"Canonical MegaScale (\texttt{mega\_splits}) retrains and split-invariant comparators on curated M1261C ($n=982$) and PTMULC ($n=904$) "
                r"(top two blocks, with $\Delta\rho$/$\Delta$RMSE vs.\ uncurated sets) and their mutually non-homologous subsets excluding all proteins "
                r"homologous to either MegaScale split ($n=832$ on M1261C; $n=718$ on PTMULC; bottom two blocks)."
            ),
            bootstrap_note=rf"One-sided $p$-values test $H_1\colon \rho_{{\text{{ESM-MSR}}}} > \rho_{{\text{{model}}}}$ via paired mutation $\times$ seed bootstrap ($B={b_fmt}$; uncorrected).",
            missing_note=r"Orange superscripts (\textsuperscript{\textcolor{orange!85!black}{\textbf{X/Y}}}) denote partial variant coverage.",
        )
        blocks_s4h = [
            (r"\textbf{M1261C --- Full Set} (Canonical retrains; $n=982$, 130 clusters; $\Delta$ vs.\ M1261)", m_mega_orig, m_mega_clean, True),
            (r"\textbf{PTMULC --- Full Set} (Canonical retrains; $n=904$, 89 clusters; $\Delta$ vs.\ PTMUL)", pt_mega_orig, pt_mega_clean, True),
            (r"\textbf{M1261C --- Mutually Non-Homologous} (Canonical retrains; $n=832$ held out from both splits)", m_mega_nh, m_mega_nh, False),
            (r"\textbf{PTMULC --- Mutually Non-Homologous} (Canonical retrains; $n=718$ held out from both splits)", pt_mega_nh, pt_mega_nh, False),
        ]
        tex_s4h = _render_longtable_blocks(
            blocks_s4h,
            "Curated Multi-Mutant Thermostability Benchmarks (M1261C and PTMULC; Canonical MegaScale Retrains)",
            cap_s4h, "tab:si_ptmulc_m1261c_canonical_megascale", B, canonical=True,
        )
        atomic_write_text(SI_TABLES_DIR / "table_S4h_ptmulc_m1261c_canonical_megascale.tex", tex_s4h)
        written.extend([
            SI_TABLES_DIR / "table_S4g_ptmulc_m1261c_all_models.tex",
            SI_TABLES_DIR / "table_S4h_ptmulc_m1261c_canonical_megascale.tex",
        ])

    print("\nWrote curated stats CSVs & SI tables:")
    for p_out in written:
        print(" ", p_out, flush=True)


if __name__ == "__main__":
    main()

# PTMULC & M1261C: Primary-Literature Curation Audit of Multi-Mutant Thermostability Benchmarks

**Datasets:** `PTMULC` ([`data/preprocessed/ptmulc_mapped.csv`](../data/preprocessed/ptmulc_mapped.csv), $n = 904$ unique variants, 89 PDBs) and `M1261C` ([`data/preprocessed/m1261c_mapped.csv`](../data/preprocessed/m1261c_mapped.csv), $n = 982$ unique variants, 130 PDBs; pre-deduplication sensitivity set $n = 1{,}230$).  
**Row-level changelogs:** [`analysis/reference/ptmulc_changelog.csv`](../analysis/reference/ptmulc_changelog.csv) and [`analysis/reference/m1261c_changelog.csv`](../analysis/reference/m1261c_changelog.csv).  
**Reproducible build & scoring script:** [`analysis/scripts/build_corrected_ptmul_m1261.py`](../analysis/scripts/build_corrected_ptmul_m1261.py).

---

## 1. Purpose & Reporting Policy

Public multi-mutant thermostability compilations (`PTMUL`, $n = 914$ rows / 912 unique variants across 90 PDBs; `M1261`, $n = 1{,}261$ rows / 1,005 unique variants across 133 PDBs) aggregate entries from ProTherm, ThermoMutDB, and FireProtDB. During counterfactual additivity and cross-dataset reliability audits, we uncovered systematic database curation errors—including whole-study sign inversions, non-folding-stability enzyme catalysis barrier measurements ($\Delta\Delta G^\ddagger$), kJ/mol or homotrimer scale mismatches, decimal-point transcription errors, and sign-inverted database merge duplicates.

To maintain strict comparability with prior literature, **the untouched published `M1261` and `PTMUL` benchmarks remain the primary benchmarks in main-text figures and headline claims**. `PTMULC` and `M1261C` are provided as curated sensitivity benchmarks (Supplementary Tables S4f–S4h) and a community resource with full row-level provenance.

---

## 2. Strict Evidentiary Criteria (Zero Model-Driven Edits)

Every modification or exclusion in `PTMULC` and `M1261C` satisfies **at least two independent non-model criteria**:
1. **Primary experimental literature verification** (checking the original publication's sign convention, physical quantity—folding $\Delta\Delta G$ vs. catalytic $\Delta\Delta G^\ddagger$—and units).
2. **Cross-database triangulation** between `PTMUL`, `M1261`, and strictly $\Delta\Delta G$-only curated single-mutant compilations (`s8754`, `q3421`, `s2648`, `s669`, `ssym`, `s461`, `myo`, `p53`, `k2369`, `k3822`—explicitly excluding `s571`, which measures $\Delta T_m$ in $^\circ\text{C}$).
3. **Internal database contradictions** (e.g., identical `(PDB, mutation, pH)` entries appearing twice at $T = 24^\circ\text{C}$ vs. $25^\circ\text{C}$ with exact $\pm y$ signs due to $298\text{ K} - 273.15 = 24.85^\circ\text{C}$ truncation during database merging).

**No label was ever flipped or removed based on model predictions.** Where primary literature proved the recorded sign was wrong but the exact magnitude differed across databases (not a pure negation), the corrupted row was **excluded** rather than imputing a guessed magnitude.

### Ruled-Out False Positives (Explicitly Retained Untouched)
Primary-literature verification prevented three critical false-positive edits that naive additivity or model-disagreement checks would have flagged:
- **`1CEY` (*E. coli* CheY `F14N` background, 15 variants in PTMUL & M1261)**: **Retained untouched.** `F14N` stabilizes CheY by $+2.9\text{ kcal/mol}$ (López-Hernández & Serrano, 1996; wild-type $\Delta G_u \approx 5.6\text{ kcal/mol}$), so `F14N` + mildly destabilizing second-site mutations legitimately remain net-stabilizing relative to wild-type ($-0.2$ to $+3.4\text{ kcal/mol}$). The apparent $r = -0.998$ mismatch against `s8754` single mutants arose because `s8754` erroneously recorded $-\Delta G_u(\text{F14N}+X) = -5.60 - \Delta\Delta G$ as single-mutant $\Delta\Delta G$ (`y_PTMUL + y_s8754 = -5.60` identically across all 11 matched rows).
- **`1ARR` (P22 Arc repressor multi-alanine variants, 9 in PTMUL / 11 in M1261)**: **Retained untouched.** Brown & Sauer (1999, *PNAS* 96:1983–1988) specifically demonstrated that 12- and 15-alanine substitutions yield genuine $+4.2$ to $+5.0\text{ kcal/mol}$ hyperstabilizing positive epistasis despite negative single-mutant sums.
- **`1AV1` (Human apolipoprotein A-I, 5 in PTMUL / 7 in M1261)**: **Retained untouched.** Charge-swap variants (`E125K:E128K:K133E:E139K`, $+0.45\text{ kcal/mol}$) genuinely stabilize lipid-free $\alpha$-helical structure.

---

## 3. Summary of Verified Corrections

### 3.1 `PTMUL` ($914$ rows $\to$ `PTMULC`, $904$ unique variants across 89 PDBs)

| Error Class | PDB(s) | Rows | Action | Primary Evidence & Citation |
| :--- | :--- | ---: | :--- | :--- |
| Whole-study sign inversion | `1BVCA` (`pH 9, 82 °C` myoglobin series) | 22 | Negate | Exact negation of M1261 (`1U7SA`) across all 22 rows (`V66A:L135A` $+4.79 \to -4.79$, `V66A:G129A` $-1.36 \to +1.36$); M1261 matches curated `q3421`/`s8754` single-mutant sums. (The 4 other myoglobin rows match M1261 identically and are untouched.) |
| Whole-study sign inversion | `1CDCA` (rat CD2d1 core cavities) | 4 | Negate | Lorch et al. (1999, *JMB*): core truncations (`I18V:V78A`, `V78A:L89V`, `L16V:L95V`, `A40G:L50V`) are destabilizing; exact negation of M1261 and `s8754` singles. |
| Study-subset sign inversion | `1SHGA` ($\alpha$-spectrin SH3) | 5 | Negate | Viguera, Vega & Serrano (2002, *PNAS*): surface aromatic/Lys substitutions (`K18Y:K27Y:F52Y:K59Y`, `Y13F:K18F:K59F`, `Y13F:K18F:Y57F:K59F`, `K18Y:F52Y:K59Y`, `Y57F:K59Y`) destabilize the native state; exact negation of M1261 $T=24^\circ\text{C}$ entries. |
| Single-variant sign inversion | `1CAHA` (`H107N:E117A`), `2CI2I` (`K43A:E45A`) | 2 | Negate | Almstedt et al. (2008, *Biochemistry* 47:1288–1298) confirms `H107N:E117A` destabilizes HCA II (M1261 $-1.80$); both `K43A` ($-0.73$) and `E45A` ($-0.64$) destabilize CI2 (M1261 $-0.95$). |
| $10\times$ decimal typo | `1CHKA` (`W28F:W101F`) | 1 | Fix (`-0.58` $\to$ `-5.80`) | Honda et al. (1999): constituent singles sum to $-7.47\text{ kcal/mol}$; M1261 $T=42^\circ\text{C}$ records $-5.80\text{ kcal/mol}$. |
| Corrupted sign + magnitude | `1BNIA` (2), `1SHGA` (1), `1BCXA` (1), `1TITA` (1), `1YCCA` (2) | 7 | Drop | Confirmed wrong sign in primary paper with inconsistent magnitudes across sources: barnase disulfide `S85C:H102C` stabilizes by $+4.1\text{ kcal/mol}$ (Clarke & Fersht 1993; PTMUL $-5.95$) & core `Y13A:Y17A` destabilizes (PTMUL $+2.23$); `1SHGA K18Y:Y57F:K59F` (Viguera et al. 2002); xylanase DS2 disulfide `V98C:A152C` raises $T_m$ by $+4.1^\circ\text{C}$ (Wakarchuk et al. 1994; PTMUL $-7.53$); titin I27 `C47S:C63S` destabilizes by $-17.9\text{ kJ/mol}$ (PTMUL $+3.20$); yeast iso-1-cytochrome *c* `T96A:C102T` & `T69E:T96A:C102T` are engineered stabilizing variants (Lett et al. 1999, *BBA* 1432:40–48; PTMUL $-2.23, -2.47$). |
| Duplicate mutation keys | `2LZMA` (`A41V:V131A`), `1BNIA` (`H18G:W94L`) | 4 $\to$ 1 | Merge / drop | Consistent `2LZMA` replicate ($+0.60, +0.66$) averaged to $+0.63$; opposite-sign `1BNIA H18G:W94L` ($-0.43$ vs. $+0.33$, strongly pH-dependent His18–Trp94 interaction without pH metadata in PTMUL) dropped. |

### 3.2 `M1261` ($1{,}261$ rows $\to$ `M1261C`, $982$ unique variants across 130 PDBs)

| Error Class | PDB(s) | Rows | Action | Primary Evidence & Citation |
| :--- | :--- | ---: | :--- | :--- |
| Non-stability catalysis ($\Delta\Delta G^\ddagger$) | `3GDLA` (ScOMPDC, 11), `1WPQA` (hlGPDH, 1) | 12 | Drop | Richard lab enzyme kinetics papers: values ($-4.8$ to $-14.0\text{ kcal/mol}$ for `S154A/Q215A/Y217F/R235A`; $+11.50\text{ kcal/mol}$ for `R269A:N270A`) are **catalytic transition-state activation free-energy barriers ($\Delta\Delta G^\ddagger$)**, not protein folding stability ($\Delta\Delta G_{\text{fold}}$). |
| Unit / oligomer scale & corruption | `3X3UA` (6), `1OH0A` (2), `1CAHA` (1) | 9 | Drop | `3X3UA` *E. coli* CutA1 homotrimer (Matsuura et al. 2015, *Sci. Rep.* 5:15545): $+5.47$ to $+22.39$ reported on kJ/mol / homotrimer scale ($\sim 3\text{--}4\times$ monomer kcal/mol); `1OH0A` KSI `Y32F:V101L` ($+6.50$) & `Y57F:V101L` ($+7.90$) opposite sign and $\sim 4\times$ larger than curated singles (`Y32F` $+0.20$, `Y57F` $-1.22$, `V101L` $-1.72$); `1CAHA H106A:E116N` ($+12.40$, Almstedt et al. 2008) confirmed destabilizing and unit-corrupted. |
| Whole-study sign inversion | `1H7MA` (*T. celer* L30e, 6 variants $\times$ 6 temps) | 36 | Negate | Lee et al. (2005, *Biochemistry* 44:16817–16825): removing surface salt bridges (`K48A/M:E64A`, `E8A:R94A/M`, `E92A:R94A/M`) is destabilizing across the paper and all 4 single-mutant databases (`k3822`, `q3421`, `s2648`, `s8754`). |
| Whole-study sign inversion | `2LZMA` (Dao-Pin et al. 1991, 8 variants $\times$ 2 conds) | 16 | Negate | Dao-Pin et al. (1991, *Biochemistry*): charge-reversal variants range from $+0.5\text{ kcal/mol}$ stabilizing to $-1.7\text{ kcal/mol}$ destabilizing; M1261 pH 5 / 66 $^\circ$C rows are exact negations of PTMUL. |
| Study / single-variant sign inversion | `1FLVA` (4), `1EY0A` (2), `1PDOA` (1) | 7 | Negate | `1FLVA` `H34A:F7L` & `H34A:Y47F` (Sancho lab: `H34A` $-1.18$, `Y47F` $-0.76$; exact negation of PTMUL); `1EY0A` SNase buried ion pairs `V23K:L36E` ($+11.30 \to -11.30$) & `V23E:L36K` ($+9.30 \to -9.30$) (García-Moreno lab: destabilize $\Delta+\text{PHS}$ from $\sim 12$ to $\sim 0.6 / 2.6\text{ kcal/mol}$); `1PDOA` IIA$^{\text{Man}}$ `W32F:W68F` ($+5.25 \to -5.25$, Erni lab: `W32F` $-1.08$, `W68F` $-2.15$). |
| Sign-inverted merge duplicates | `1SHGA` $T=25$ (5), `2AFGA` `C83T:C117V` $T=24$ (1), `2AFGA` `L44W:F132W` (2), `2JYSA` `H22L:T28D` (2) | 10 | Drop | Removed inverted $T=25$ copies of verified $T=24$ `1SHGA` entries (Viguera et al. 2002), inverted kJ/mol `2AFGA C83T:C117V` $T=24$ copy (Blaber lab confirms stabilizing), and two unresolved exact $\pm y$ sign conflicts. |
| Condition-replicate deduplication | 167 unique `(PDB, mut)` keys across `pH`/`temp` | $-248$ | Collapse | Consistent replicates (same sign or spread $\le 1.0\text{ kcal/mol}$, 155 keys) collapsed to median $\Delta\Delta G$; genuine pH/T-dependent sign reversals (spread $> 1.0\text{ kcal/mol}$, 12 keys, e.g. `1LNIA` RNase Sa pH 3 vs. pH 7) resolved to the measurement closest to physiological conditions ($\text{pH } 7.0, 25^\circ\text{C}$, minimizing $|\text{pH}-7| + |T-25|/20$). |

---

## 4. Model-Independent Cross-Dataset Validation

Before inspecting any model scores, the edits independently reconciled `PTMUL` and `M1261` across their shared `(wt_seq, mut_seq)` variants:

| Shared Variant Comparison | $n_{\text{shared}}$ | Pearson's $r$ | Spearman's $\rho$ | Inter-Dataset RMSE (kcal/mol) |
| :--- | ---: | :---: | :---: | :---: |
| Original `PTMUL` vs. Original `M1261` (median) | 750 | 0.8696 | 0.8807 | 1.170 |
| **`PTMULC` vs. `M1261C`** | **741** | **0.9735** | **0.9732** | **0.521** |

Every clean model—22/22 models on `PTMULC` and 19/21 on `M1261C`, plus all Canonical MegaScale retrains—improves in Spearman's $\rho$, and all models improve in raw RMSE after curation (Supplementary Tables S4g–S4h). The only two models that dip slightly in $\rho$ on `M1261C` are the ProTherm-overlapped web servers `DDMut*` ($\Delta\rho = -0.011$, which memorizes 38% of raw `M1261` mutations) and `ESMtherm*` ($\Delta\rho = -0.034$), both of which still improve substantially in Pearson's $r$ and RMSE.

---

## 5. Limitations & Scope

This curation pass resolves all systematically surfaced whole-study sign inversions, non-stability catalytic $\Delta\Delta G^\ddagger$ entries, extreme unit/oligomer outliers, and duplicate condition collisions. It is **not** a complete manual re-transcription of every original paper across all ~1,000 multi-mutants; isolated single-entry transcription errors among unmatched proteins may remain.

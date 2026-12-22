# Preprocessing Pipeline

This directory contains the standalone scripts for downloading raw datasets and structures, preparing benchmark mutation tables, constructing homology-controlled train/validation/test splits, and extracting biophysical features. Core library preprocessors invoked during training, evaluation, and tensor-cache construction live in `src/esm_msr/`.

---

## Overview of Components

| Component | Purpose | Primary Outputs |
|---|---|---|
| `preprocessing/download_tsuboyama.py` | Download MegaScale (Tsuboyama et al., *Nature* 2023) ΔΔG dataset and AlphaFold2 PDBs from Zenodo (`7992926`) | `data/tsuboyama/Tsuboyama2023_Dataset2_Dataset3_20230416.csv`, `data/tsuboyama/AlphaFold_model_PDBs/*.pdb` |
| `src/esm_msr/preprocess_megascale.py` | Parse, filter, deduplicate, and standardize MegaScale single/double/epistasis stability splits | In-memory DataFrames for training, evaluation (`inference_scripts/esm_msr_testing.py`), and `src/esm_msr/cache_build.py` |
| `preprocessing/preprocess_external.py` | Map external ΔΔG (`q3421`, `s669`/`s461`, `ssym`, `k3822`/`k2369`, `fireprot`, `s571`, `s783`, `s2648`, `s8754`, `ptmul`/`ptmuld`) and functional DMS datasets onto cleaned/repaired PDB structures with canonical schema (`esm_msr.preprocess.normalize_mapped_df`) | `data/preprocessed/<dataset>_mapped.csv`, `data/structures/*.pdb` |
| `src/esm_msr/preprocess.py` | Core structure downloading, cleaning, PDBFixer/MODELLER repair, sequence mapping, `standardize_input_df`, and `normalize_mapped_df` library utilities (`__main__` delegates to `preprocessing/preprocess_external.py`) | Imported by `preprocessing/` and `esm_msr.inference` |
| `preprocessing/download_domainome_structures.py` | Download and extract the 522 Domainome 1.0 domain structures and optional Supplementary Table 5 TSV (Beltran et al., *Nature* 2025; Zenodo `14356805`) | `data/domainome1/alphafold_structures/<domain_ID>.pdb`, `data/domainome1/SupplementaryTable5.txt` |
| `preprocessing/preprocess_domainome.py` | Truncate/renumber Domainome 1.0 structures to 1-based construct coordinates and map missense mutations | `data/domainome1/alphafold_structures/<domain_ID>_truncated_renumbered.pdb`, `data/domainome1/domainome_mapped_2026.csv` |
| `preprocessing/pgym_preprocess.py` | Map the 217 ProteinGym v1.3 DMS substitution assays onto AlphaFold2 structures | `pgym_inputs/<DMS_id>.csv`, `pgym_inputs/manifest.csv` |
| `preprocessing/download_mgnify.py` | Download the MGnify Stability Dataset tables (Zenodo `19411306`) and convert needed AlphaFold2 `.cif.gz` shards (Google Drive) into 1-indexed Chain-A `.pdb` files | `data/mgnify/raw/*.csv`, `data/mgnify/structures/<bucket>/*.pdb` |
| `preprocessing/preprocess_mgnify.py` | Derive all MGnify single-, double-, and higher-order multi-mutant ΔΔGs, indels, and close natural homolog pairs; validate against extracted PDBs | `data/mgnify/mgnify_mapped.csv`, `data/mgnify/mgnify_multis_only.csv`, `data/mgnify/mgnify_indels.csv.gz`, `data/mgnify/mgnify_homolog_pairs.csv` |
| `preprocessing/fold_rocklin_denovo.py` | Strip symmetric `SAGGSAGG` display linkers on `rocklin_denovo` (`design_id_*`) scaffolds, prepare ColabFold single-sequence inputs/SLURM shards, collect/verify relaxed PDBs, and remap coordinates | `data/mgnify/structures_af2_denovo/<bucket>/*.pdb`, updated `data/mgnify/` tables |
| `preprocessing/split_tsuboyama.py` & `preprocessing/homology.py` | Build sequence- and structure-homology-controlled MegaScale splits against held-out benchmarks via MMseqs2, Foldseek, local BLOSUM62 identity, and bridge pruning | `data/splits_oct06_capped.pkl` (`.csv` optional) |
| `preprocessing/split_overlap_report.py` | Audit an existing MegaScale split file against held-out benchmarks and generate leakage summary CSVs | `<out_prefix>_summary_by_benchmark.csv`, `<out_prefix>_flagged_pairs.csv` |
| `preprocessing/compute_features.py` | Optional biophysical & MSA feature extraction (DSSP `rel_ASA`/`SS`, QuantiProt AAIndex, interface, AliStat conservation) for property-category analysis | `data/features/<dataset>_mapped_feats.csv` |

> **Baseline-specific data preparation:** Input bundles for external baseline models (Mutate Everything, ThermoMPNN, ProteinMPNN, SPURS) are built from the preprocessed benchmark tables above using the scripts in `inference_scripts/baselines/prepare/`.

---

## 1. MegaScale Training & Evaluation Data (Tsuboyama et al., 2023)

Download the raw MegaScale dataset and AlphaFold2 domain models from [Zenodo record 7992926](https://zenodo.org/records/7992926) (~2 GB download, ~5 GB extracted):

```bash
python preprocessing/download_tsuboyama.py --out data/tsuboyama
```

This populates:
- `data/tsuboyama/Tsuboyama2023_Dataset2_Dataset3_20230416.csv`
- `data/tsuboyama/AlphaFold_model_PDBs/*.pdb`

No intermediate CSV rewrite is required for MegaScale: `esm_msr.preprocess_megascale.MegaScaleDatasetPreprocessor` filters unreliable `dG_ML` entries, resolves construct sequences against the AlphaFold2 structures, aggregates replicates, and splits single vs. double mutants directly at training, evaluation, or tensor-cache build time (`esm_msr.cache_build`).

---

## 2. External ΔΔG & Combinatorial DMS Benchmarks (`data/preprocessed/`)

External thermostability benchmarks (`s669`/`s461`, `ssym`, `q3421`, `k3822`/`k2369`, `fireprot`, `s571`, `s783`, `s2648`, `s8754`, `ptmul`/`ptmuld`) and combinatorial functional DMS datasets are mapped from raw tables in `data/external_datasets/` onto cleaned, 1-indexed, missing-atom-repaired PDB chains in `data/structures/` using `preprocessing/preprocess_external.py` (with `python -m esm_msr.preprocess` delegating to it):

```bash
python preprocessing/preprocess_external.py \
    --dataset s669 \
    --output data/preprocessed
```

Each run fetches the corresponding RCSB PDB or UniProt AlphaFold structure as needed, strips caps and heteroatoms, replaces non-canonical residues, renumbers the target chain starting at residue `1`, repairs missing residues/heavy atoms with PDBFixer (or MODELLER when `--modeller` is passed), verifies wild-type sequence agreement at every mutated site, and writes canonical `data/preprocessed/<dataset>_mapped.csv` tables (`uid, code, chain, mut_type, mut_type_pdb, ddG, target_type, n_mut, pdb_file, wt_seq, mut_seq`, plus clean dataset-specific metadata `wt_code`, `pH`/`temp`, or `y_orig`/`curation_action`/`curation_reason`) alongside repaired PDBs in `data/structures/`. `preprocessing/prepare_m1261.py` uses the same `normalize_mapped_df()` writer for `m1261_mapped.csv`.

---

## 3. Domainome 1.0 Benchmark (Beltran et al., 2025)

### Provenance of Domainome Benchmark Structures

Domainome 1.0 benchmarking (both ESM-MSR evaluation in `inference_scripts/esm_msr_testing.py` and all baseline evaluations in `inference_scripts/baselines/`) uses the 522 pre-sliced domain PDB structures and Supplementary Table 5 from the official Domainome 1.0 release (Beltran et al., *Nature* 2025; [Zenodo record 14356805](https://zenodo.org/records/14356805), DOI `10.5281/zenodo.11043642`):

- `files_to_reproduce_analyses.tar.gz` (`files_to_reproduce_analyses/analysis_files/pdb_files/<domain_ID>.pdb`, ~4.1 GB, MD5 `330ac11247bdccc7ea994c5f9d700048`) provides the 522 raw domain PDB structures.
- `Supplementary_Table_5_aPCA_vs_variant_effect_predictors.txt.zip` (~40 MB, MD5 `2f3ff661e25aa5e6d92b664dc0709c17`) provides the raw aPCA missense mutation table (`Extended_data_Table_5_aPCA_vs_variant_effect_predictors.txt`).
- Unlike generic single-entry UniProt AlphaFold DB downloads—which omit de novo designed Rocklin control domains (`*_rockdoms_1`), non-human controls, and human proteins exceeding 2,700 residues (23 of the 522 domains)—Beltran et al.'s Domainome 1.0 structure archive provides complete coverage of all 522 assayed domains.

### Step 3a: Download Domainome Structures and Raw Table

Download and extract the 522 `<domain_ID>.pdb` structures from Zenodo record `14356805` into `data/domainome1/alphafold_structures` (default `--out` path) and fetch Domainome Supplementary Table 5 (`data/domainome1/SupplementaryTable5.txt`):

```bash
python preprocessing/download_domainome_structures.py --download_table
```

Useful options:
- `--out <dir>`: Target directory for extracted `<domain_ID>.pdb` files (defaults to `<repo_root>/data/domainome1/alphafold_structures`).
- `--archive /path/to/files_to_reproduce_analyses.tar.gz`: Extract from an already-downloaded Zenodo archive without network transfer.
- `--table_out <file>`: Destination path for Supplementary Table 5 TSV when `--download_table` is passed (defaults to `<repo_root>/data/domainome1/SupplementaryTable5.txt`).
- `--force`: Re-extract structures even if 522 raw PDBs already exist in `--out`.

### Step 3b: Truncate, Renumber, and Map Mutations

Run `preprocessing/preprocess_domainome.py` to align each construct to its domain PDB, write 1-based `<domain_ID>_truncated_renumbered.pdb` files, validate every missense mutation, and generate `data/domainome1/domainome_mapped_2026.csv`:

```bash
python preprocessing/preprocess_domainome.py \
    --raw_table data/domainome1/SupplementaryTable5.txt \
    --structures_dir data/domainome1/alphafold_structures \
    --out data/domainome1/domainome_mapped_2026.csv
```

Across all 522 domains, this produces 576,441 missense rows (576,403 structure-mapped rows; 540,265 rows with non-null `scaled_fitness`), with `pdb_file` pointing to the generated `<domain_ID>_truncated_renumbered.pdb` files. Downstream scripts locate this table automatically at `<data_root>/domainome1/domainome_mapped_2026.csv` or via `MSR_DOMAINOME_TABLE=/path/to/domainome_mapped_2026.csv`.

---

## 4. ProteinGym v1.3 Benchmark Preparation

Download `DMS_ProteinGym_substitutions.zip`, `ProteinGym_AF2_structures.zip`, and `DMS_substitutions.csv` from [Zenodo record 15293562](https://zenodo.org/records/15293562) into a single directory, then map all 217 DMS substitution assays to AlphaFold2 structure coordinates:

```bash
python preprocessing/pgym_preprocess.py \
    --proteingym_dir /path/to/ProteinGym_v1.3 \
    --out pgym_inputs
```

For multi-fragment proteins >2,700 aa (`BRCA2_HUMAN`, `TTN_HUMAN`, etc.), `pgym_preprocess.py` automatically selects the overlapping AlphaFold2 fragment and applies the appropriate residue coordinate offset, emitting `pgym_inputs/<DMS_id>.csv` and `pgym_inputs/manifest.csv` for `inference_scripts/esm_msr_testing.py --protein_gym` and baseline scorers.

---

## 5. Homology-Controlled MegaScale Splits & Overlap Auditing

MegaScale train/validation/test splits (`data/splits_oct06_capped.pkl`) exclude homologs of held-out thermostability and functional benchmarks using sequence search (`mmseqs`), structure alignment (`foldseek`), exact BLOSUM62 local Smith–Waterman verification, and connected-component bridge pruning (`preprocessing/homology.py`).

Requires external CLI binaries `mmseqs` (MMseqs2) and `foldseek`. Running with default parameters (`censor_range=False`, `--homology both`, `--seq_evalue 1e-3`, `--struct_evalue 1e-3`, `--max_identity 0.40`, `--max_tm 0.70`, `--tm_norm max`, `--seed 42`) reproduces `data/splits_oct06_capped.pkl`, `data/splits_oct06_capped.csv`, and `data/splits_oct06_capped_library_assignment.csv` byte-for-byte:

```bash
PYTHONPATH=src:preprocessing python preprocessing/split_tsuboyama.py \
    --output splits_oct06_capped \
    --data_root data \
    --mmseqs_bin mmseqs \
    --foldseek_bin foldseek
```

To audit one or more split pickles against the pairwise homology table emitted by `split_tsuboyama.py`:

```bash
PYTHONPATH=src:preprocessing python preprocessing/split_overlap_report.py \
    --pairs data/splits_oct06_capped_homology_pairs.csv \
    --library_table data/splits_oct06_capped_library_assignment.csv \
    --splits capped=data/splits_oct06_capped.pkl \
    --out_prefix data/split_overlap_audit
```

---

## 6. Biophysical & MSA Feature Extraction (Optional)

For downstream biophysical property-category analysis (`analysis/pipelines/p09_screening.py`), `preprocessing/compute_features.py` annotates mapped ΔΔG tables (`q3421`, `fireprot`, `s669`, `ssym`, `k3822`) with DSSP solvent accessibility (`rel_ASA`) and secondary structure (`SS`), QuantiProt AAIndex deltas (`kdh_*`, `vol_*`, `chg_*`), inter-chain interface proximity, and MSA conservation metrics:

```bash
python preprocessing/compute_features.py \
    --dataset s669 \
    --alistat_loc /path/to/AliStat \
    --msa_dir data/tsuboyama/tsuboyama_msas \
    --reduced_msa_dir data/tsuboyama/tsuboyama_msas_reduced \
    --output_root .
```

Optional external requirements for this step: `quantiprot` (`pip install quantiprot`), `mkdssp` on `PATH`, and [AliStat](https://github.com/thomaskf/AliStat).

---

## 7. MGnify Stability Dataset Preparation (Cho, Tsuboyama et al., 2026)

Download the full MGnify Stability Dataset tables (`mgnify_training_index.csv` and `230515_K50dG_dmsv4_dmsv5_dmsv7_concat260429.csv` from [Zenodo record 19411306](https://zenodo.org/records/19411306)) and the needed AlphaFold2 domain structures from the official Google Drive archive (`1SPHsaC2tcwtnQuU0gbZeEFUuol-bhSZM`), then derive all single-, double-, and higher-order multi-mutant ΔΔG tables under `data/mgnify/` (git-ignored):

```bash
# 1. Download raw CSV tables
python preprocessing/download_mgnify.py --tables_only --out data/mgnify

# 2. Preprocess all mutations, extract needed AF2 structures (converting .cif.gz -> 1-indexed Chain-A .pdb), and validate sequences
python preprocessing/preprocess_mgnify.py --out_dir data/mgnify --download
```

This writes:
- `data/mgnify/mgnify_mapped.csv`: all structure-backed engineered substitution variants (singles, doubles, and `k >= 3` multi-mutants, retaining all multi-mutants even without constituent singles; `has_all_singles`, `ddG_additive_ML`, and `dddG_ML` are populated whenever all constituent singles were co-assayed).
- `data/mgnify/mgnify_multis_only.csv`: subset (`n_mut >= 2`) of `mgnify_mapped.csv` for rapid multi-mutant evaluation.
- `data/mgnify/mgnify_all_mutations.csv.gz`: all uncollapsed substitution rows across `dms5` and `dms7` (including any unindexed `dms5` rows without an extracted AF2 structure).
- `data/mgnify/mgnify_indels.csv.gz`: all `dms7` insertion/deletion variants with derived `ddG_ML`.
- `data/mgnify/mgnify_homolog_pairs.csv`: natural close-homolog WT-to-WT equal-length substitution pairs (`>= 90%` identity, `1 <= Hamming distance <= 5`).
- `data/mgnify/summary.json`: full provenance and variant counts.

For co-assayed `rocklin_denovo` (`design_id_*`) engineered variants (singles/doubles/triples without bundled public PDBs), strip symmetric `SAGGSAGG` linkers, run ColabFold (`colabfold_batch --num-models 5 --num-recycle 3 --amber --num-relax 1 --use-gpu-relax`), verify relaxed rank-1 structures, and remap coordinates into `data/mgnify/` with `preprocessing/fold_rocklin_denovo.py` (`prepare`, `sync`, `collect`, `apply --allow_missing_pdbs`). During incremental cluster syncing, `inference_scripts/esm_msr_testing.py --mgnify` automatically skips rows whose PDBs are not yet on disk.

Evaluate ESM-MSR on the preprocessed tables using `inference_scripts/esm_msr_testing.py --mgnify`:

```bash
# Full dataset (resumable 2,000-scaffold shards)
python inference_scripts/esm_msr_testing.py --checkpoint esm-msr/lora_seed1.safetensors --mgnify --auto_batch_size --dtype bf16

# Held-out MGnify test split only
python inference_scripts/esm_msr_testing.py --checkpoint esm-msr/lora_seed1.safetensors --mgnify --mgnify_splits test --auto_batch_size --dtype bf16

# Multi-mutants only (all doubles and k>=3 mutants)
python inference_scripts/esm_msr_testing.py --checkpoint esm-msr/lora_seed1.safetensors --mgnify --mgnify_table data/mgnify/mgnify_multis_only.csv --auto_batch_size --dtype bf16
```

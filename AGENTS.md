# AGENTS.md — ESM-MSR Repository Guide

## 1. Project Purpose & Mental Model

**ESM-MSR** (ESM-Mutant Stability Ranker) predicts protein mutational stability ($\Delta\Delta G$) and double-mutant epistasis ($\Delta\Delta\Delta G$) by parameter-efficient LoRA fine-tuning of **ESM3-small-open** (`esm3_sm_open_v0`; optional sequence-only ESMC backbones `esmc_300m`, `esmc_600m`, `esmc_6b` in `src/esm_msr/config.py`) on the homology-restricted Tsuboyama MegaScale protease-susceptibility dataset (`data/splits_oct06_capped.pkl`).

- **Dual-view WT + MT architecture (`src/esm_msr/models.py`)**:
  - **WT pass (`peft_wt`, `calibration_head_wt`)**: Evaluates substitutions from the wild-type sequence (`wt_sequence_tokens`). When unmasked (`mask_strategy=None`), a single WT forward pass serves all single and multi-mutant queries additively.
  - **MT pass (`peft_mt`, `calibration_head_mt`)**: Evaluates each mutated position in the context of the mutant sequence (`mt_sequence_tokens`), capturing conditional/epistatic couplings.
  - **Combined readout**: `combined_pred = (1 - w) * wt_lora_pred + w * mt_lora_pred` where `w = epistasis_weight` (default `0.5`, so `0.5 * (WT + MT)`). Ensemble epistasis is `epi_pred = combined_pred - wt_lora_pred = w * (mt_lora_pred - wt_lora_pred)`.
- **Sigma scaling (`--sigma`)**: Multiplies `lora_alpha_wt` and `lora_alpha_mt` at inference (`1.0` = trained ESM-MSR, `0.0` = LoRA delta zeroed out). **Gotcha**: at `--sigma 0`, trained `calibration_head_{wt,mt}` weights remain active unless `--disable_calibration` is passed, and default `plddt_mode='zero'` (`per_res_plddt=None`) differs from standard ESM3 zero-shot (`--plddt_mode one`).
- **`--skip_reverse` (WT-only additive approximation)**: Skips the MT pass completely. When unmasked, all variants are scored from one cached WT forward pass (~10× faster on ProteinGym). `forward_batch` sets `mt_lora_pred`, `combined_pred`, and `epi_pred` to `NaN`, and benchmark runners (`esm_msr_testing.py --protein_gym`) evaluate `wt_lora_pred` instead of `combined_pred`.

---

## 2. Repository Map

| Directory / File | Owns | Key Entry Points |
|---|---|---|
| `src/esm_msr/` | Core Python package (`esm-msr`): models, block training, Tobit/ListMLE losses, caching, `normalize_mapped_df`/`standardize_input_df`, CLI inference | `python -m esm_msr.training`, `python src/esm_msr/inference.py`, `python -m esm_msr.preprocess` |
| `configs/` | Canonical training YAML recipes | `configs/recipe.yaml` |
| `LoRA_models/` | Local download directory for HuggingFace LoRA triplicates (gitignored; weights hosted on `sareeves96/esm-msr`) | `LoRA_models/README.md` |
| `preprocessing/` | Standalone dataset downloaders, unified external mapper (`preprocess_external.py`), Domainome/ProteinGym/MGnify mappers, MMseqs2+Foldseek homology splitting | `preprocess_external.py`, `pgym_preprocess.py`, `split_tsuboyama.py`, `preprocess_domainome.py`, `preprocess_mgnify.py` |
| `inference_scripts/` | Full benchmark & ProteinGym/MGnify drivers, checkpoint conversion, resource tracking, external baseline wrappers | `esm_msr_testing.py`, `pgym_runner.py`, `convert_lora_checkpoint.py`, `baselines/` |
| `training_scripts/` | External baseline retraining wrappers (ThermoMPNN-D, MutateEverything, SPURS) and Slurm/CUDA 12.8 specs | `baselines/slurm_{thermompnn,mutate_everything,spurs}_train.sh` |
| `scripts/` | Cache building/conversion, CPU training smoke check, offline validation dump scoring | `build_cache.py`, `smoke_cpu.py`, `epi_from_dump.py` |
| `analysis/` | CPU-only evaluation, joint domain×seed bootstrapping, 12 figure/table pipelines (`p01`–`p12` + `build_msa_depth_figure.py`), `msr_analysis` (19 modules), `reference/` tables, tracked outputs | `python -m analysis.run`, `analysis/run_all.sh`, `analysis/msr_analysis/`, `analysis/main_figures/` |
| `ChimeraX-ESM_MSR/` | UCSF ChimeraX plugin (`v0.5.1`, `chimerax.ESM_MSR`): GUI, 2-stage `fast_doubles.py`, 2D/3D viz, native CLI | `src/tool.py`, `src/commands.py`, `src/fast_doubles.py`, `tests/test_chimerax_esm_msr.py` |
| `data/` | Curated MegaScale splits (`splits_oct06_capped.pkl`, `mega_splits.pkl`, `hyperopt_splits.pkl`), canonical `preprocessed/*_mapped.csv`, `example/1ufm_example.csv` (~19 MB) | Read-only curated inputs |
| `docs/` | Benchmark tables (`BENCHMARKS_OCT2026.md`), leakage/homology/curation audits, metric definitions (`validation_metrics.md`) | Reference documentation (machine-readable CSVs & `leak_audit.sqlite` live in `analysis/reference/`) |
| `tests/` | Unit tests for training, blocks, losses, censoring, inference, canonical `_mapped.csv` schema (`test_preprocessed_schema.py`), baselines, and analysis | `pytest`, `tests/_stubs.py` |
| `_assets/` | Curated README PNGs, manuscript schematic SVGs, and generator scripts | `readme_*.png`, `generate_*.py` |
| `CONTRIBUTING.md`, `CITATION.cff` | Contributor guidelines/PR checklist and bioRxiv CFF 1.2.0 citation metadata | Root repository metadata |

---

## 3. Environment, Build & Test Commands

- **Python & dependencies (`pyproject.toml`)**:
  - `requires-python = ">=3.11,<3.13"` (verified on Python `3.11.13` in conda env `msr_venv`).
  - **Core dependencies**: `biopython`, `esm`, `peft`, `pandas<3.0.0`, `numpy`, `tqdm`, `scipy>=1.13,<1.15`, `httpx`, `hf_xet`, `pdbfixer`, `pyyaml`, `safetensors`, `requests`, `scikit-learn`.
  - **Optional `[dev]` dependencies**: `ipykernel`, `matplotlib`, `seaborn`, `comet_ml`, `lightning>=2.0.0` (separate baseline conda envs in `inference_scripts/baselines/envs/` pin `esm-msr==0.3.0` and `pytorch_lightning` where upstream baselines require it).
  - Install (after PyTorch for your CUDA/CPU platform): `pip install -e .` or `pip install -e ".[dev]"`.
- **Main test suite (`tests/` + `analysis/tests/`)**:
  - `pyproject.toml` configures `pythonpath = ["src", "analysis"]` and `testpaths = ["tests", "analysis/tests"]`.
  - Run CPU-only without touching GPUs:
    ```bash
    CUDA_VISIBLE_DEVICES="" python -m pytest
    ```
- **ChimeraX plugin tests (`ChimeraX-ESM_MSR/tests/`)**:
  - Must run with ChimeraX's bundled Python (`/usr/lib/ucsf-chimerax/bin/python3.11`) offscreen:
    ```bash
    env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
      /usr/lib/ucsf-chimerax/bin/python3.11 -m pytest ChimeraX-ESM_MSR/tests/test_chimerax_esm_msr.py -v
    ```
  - Fast pure-Python + PyQt6 unit subset (`-k "not test_chimerax_offscreen_end_to_end and not test_isolated_wheel_install_and_native_cli_commands"`): 5 passed (7 total collected).
- **CPU training smoke test (`scripts/smoke_cpu.py`)**:
  - Runs 1 epoch of `esm_msr.training` on CPU (`CUDA_VISIBLE_DEVICES=''`, `HF_HUB_OFFLINE='1'`, `ESM_MSR_PRECISION='32'`) from a prebuilt cache:
    ```bash
    python scripts/smoke_cpu.py --cache_path <CACHE_DIR> --cache_version c6
    ```
- **Analysis orchestrator (`analysis/run.py`)**:
  ```bash
  PYTHONPATH=.:src:analysis python -m analysis.run --list
  PYTHONPATH=.:src:analysis python -m analysis.run --only p01,p06 --fast        # --fast sets B=100
  PYTHONPATH=.:src:analysis python -m analysis.run --only p02 --split mega --B 1000
  ```
  - Registered targets in `analysis/run.py`: `p01`–`p12` and optional `study:pgym_pareto` (`--studies`).

---

## 4. Core Architecture & Data/Sign Conventions

- **Sign conventions (verified across `routing.py`, `models.py`, `epi_metrics.py`, `validation_metrics.md`)**:
  - $\Delta\Delta G = \Delta G_{\text{mut}} - \Delta G_{\text{wt}}$ using unfolding free energy: **higher / positive = stabilizing** (`ddG > 0`), **negative = destabilizing** (`ddG < 0`).
  - LLR readout: forward WT passes compute `logit[mt] - logit[wt]`; unmasked reverse MT passes negate `-(logit[wt] - logit[mt])` so both heads share the stabilizing-positive sign.
  - Epistasis: $\Delta\Delta\Delta G = \Delta\Delta G_{AB} - \Delta\Delta G_A - \Delta\Delta G_B$. On inference DataFrames (`src/esm_msr/inference.py`), `epi_pred = combined_pred - wt_lora_pred` (`0.0` on singles), `mt_lora_dddg_pred = mt_lora_pred - wt_lora_pred`, and (when `skip_additive=False`) `combined_dddg_pred = combined_pred - combined_pred_additive`.
  - All standardized baseline outputs (`inference_scripts/baselines/`) also use **higher = more stabilizing / fitter**, except MutateEverything's raw `ddg_pred` column (`ddg_pred = -scores`).
- **Mutation syntax**:
  - Singles: `A2C`; multi-mutants: colon-separated `A2C:D3E`.
  - `mut_type_renumbered` uses 1-based sequence indices matching the tokenized chain (`seq_tokens` has BOS at index `0`, so residue `pos` is token index `pos`); `mut_type_pdb` holds PDB residue numbers (which may be negative or carry insertion codes).
- **Checkpoints (`.safetensors` + `hparams.yaml` vs legacy `.ckpt`)**:
  - Release weights (`LoRA_models/<model>/lora_seed<k>.safetensors`) store `model.model.*` (WT adapter), `model.peft_mt.*` (MT adapter), and `calibration_head_{wt,mt}.*` in `float32`, paired with a sibling `hparams.yaml` parsed by `inference.parse_hparams_to_lora_config`.
  - Convert Lightning `.ckpt` checkpoints with `python inference_scripts/convert_lora_checkpoint.py OUT_DIR SEED1.ckpt ...` (verifies bit-for-bit tensor match and strips credential-like keys from `hparams.yaml`).
  - `MSRModel.load_lora_weights` supports both `.safetensors` and `.ckpt` (`torch.load(..., weights_only=True)`). Missing calibration keys in legacy `hparams.yaml` default to `tie_mt_scale=False` and `per_mutation_bias=True`.
- **Main training recipe (`configs/recipe.yaml`)**:
  - Block training with domain steps (`block_domain_steps: true`, `block_positions: 40`, `block_list_rows: 4`, `block_pair_weight: 0.38`, `block_row_chunk: 20`), both heads unmasked (`block_mask_wt: 0.0`, `block_mask_mt: 0.0`), `tf_label: posterior`, `tobit_mu_f: -0.14`, `tobit_sigma_f: 0.5`, `rank_censor_threshold: -1.0`, `lambda_rank_{wt,mt}: 0.5`, `lambda_reg_{wt,mt}: 15.0`, `rank_list_size: 16`, WT LoRA `rank=2/alpha=4`, MT LoRA `rank=16/alpha=16` (`esm-msr-small` uses MT `rank=2/alpha=4`, `block_row_chunk: 40`), `learning_rate: 2.0e-4`, `lr_warmup_steps: 125`, `cosine_decay_epochs: 3`, `cache_version: c6`.
  - Code-level constants in `src/esm_msr/config.py`: `ASSAY_FLOOR=0.0`, `CENSOR_RANGE=True`, `GRAD_CLIP_NORM=1.0`, `CALIB_LR_MULT=5.0`, `COSINE_MIN_LR_RATIO=0.05`, `LORA_TARGET_MODE='expanded'`, `EXTERNAL_VAL_SETS=('ptmuld', 's461', 'ssym')`.
- **Tobit censoring & ranking losses (`src/esm_msr/censoring.py`, `losses.py`, `val_stats.py`)**:
  - `cens` is `-1` (`CENS_LO`), `0` (`CENS_NONE`), or `+1` (`CENS_HI`); `cens_src` tracks `SRC_RANGE=1` (`<-1` / `>5` tags when `ddG_ML == '-'`) and `SRC_FLOOR=2` (`dG_meas <= rank_censor_threshold`).
  - `tobit_regression_loss` computes exact noisy-floor NLL ($Y = \max(X, F)$ with $X \sim \mathcal{N}(z, \sigma_y^2)$, $F \sim \mathcal{N}(\mu_f, \sigma_f^2)$, $\sigma_y=0.28$), scaled by $2\sigma_y^2$ to match MSE magnitude above the floor. `tobit_posterior_mean` computes closed-form $E[z \mid y]$ for teacher forcing; `ListMLELoss.forward_censored` ties censored items at the bottom/top of each list; `val_stats.tobit_link` maps latent absolute $\Delta G$ to expected observed readings.
- **Structure/sequence alignment & caching**:
  - `src/esm_msr/preprocess.py` provides structure preparation (heteroatom removal, `PDBFixer` default or `Modeller`, 1-based renumbering, WT verification), `standardize_input_df` (`mut_type_renumbered` > `mut_type` > `mut_type_pdb`), and `normalize_mapped_df`; CLI external preprocessing lives in `preprocessing/preprocess_external.py` (`python -m esm_msr.preprocess` delegates to it), writing canonical `data/preprocessed/*_mapped.csv` tables (`uid, code, chain, mut_type, mut_type_pdb, ddG, target_type, n_mut, pdb_file, wt_seq, mut_seq`, verified by `tests/test_preprocessed_schema.py`). `src/esm_msr/utils.py` (`custom_end_gap_alignment`, `determine_diffs`) aligns assay sequences to PDB sequences.
  - `scripts/build_cache.py` (`esm_msr.cache_build.LibraryCacheBuilder`) pre-encodes structures into `<cache_path>/<code>_ddG_ML_c6.pkl` and `manifest_c6.json` so training (`esm_msr.data.MutationStabilityDataset`) never touches raw CSVs, PDBs, or the structure encoder. `data.py` includes a `numpy._core` unpickling shim and `resolve_structure_path` fallback (`data/structures` / `$ESM_MSR_STRUCTURES_DIR`).

---

## 5. Subsystems Quick Guide

- **CLI inference (`src/esm_msr/inference.py`)**:
  - Single-structure inference via `--pdb_file` (or `--code --chain` to download from RCSB, or `--input_csv` for a single structure). Supports `--mode singles|doubles|singles+doubles`, `--mutations`, `--distance_threshold`, `--skip_reverse`, `--sigma`, `--model_dtype`, `--plddt_mode`.
- **Training (`src/esm_msr/training.py`, `config.py`, `blocks.py`, `routing.py`)**:
  - Run `python -m esm_msr.training --config configs/recipe.yaml --experiment_name NAME --seed 1 --cache_path CACHE`. Logs to CSV and optionally Comet (`COMET_API_KEY` or `~/.comet.config`; use `--comet_offline` or `--no-comet`). Per-head convergence-gated cosine decay (`wt_plateau_patience`, `mt_plateau_patience`).
- **Benchmark & ProteinGym runners (`inference_scripts/esm_msr_testing.py`, `pgym_runner.py`)**:
  - Evaluates external sets, Tsuboyama splits, DMS, Domainome, MGnify (`--mgnify`), and ProteinGym v1.3 (`--protein_gym --pgym_dir pgym_inputs --pgym_out ... --auto_batch_size --dtype bf16 --sigma 1.0`). Resumable per-DMS/per-shard outputs with `resource_tracker.py` profiling.
- **Baseline wrappers (`inference_scripts/baselines/`, `training_scripts/baselines/`)**:
  - Standardized inference & retraining for ThermoMPNN/ThermoMPNN-D, MutateEverything, SPURS/SPURS-multi, and ProteinMPNN (`v_48_020`), using `pgym_runner.py`, `batching.py`, and `calibration.py` under separate baseline conda environments (`ThermoMPNN-D`, `spurs`, `mutate_everything_cu128`).
- **`analysis/` pipeline & `msr_analysis/`**:
  - CPU-only post-inference evaluation from precomputed prediction CSVs under `MSR_ROOT` (default repo root). `analysis/msr_analysis/` provides the immutable model `ROSTER` (`models.py`), canonical 4-part sequence+structure holdout filter (`heldout.py` -> 176/217 ProteinGym assays, 436/522 Domainome domains), $O(n)$ count-weighted `SpearmanEngine` (`boot.py`), `epistasis.py`, `tobit.py`, `screening.py`, `proteingym.py`, `tables.py`, and `style.py`.
- **ChimeraX plugin (`ChimeraX-ESM_MSR/`)**:
  - Bundle `ChimeraX-ESM-MSR` v0.5.1 (`devel install /path/to/ChimeraX-ESM_MSR`). Zero external PyPI dependencies inside ChimeraX (`ChimeraX-Core >= 1.3` only; `parsing.py` uses stdlib `csv` + bundled `numpy`). Provides two-tab GUI (`tool.py`), 2-stage Top-$N$ double discovery (`fast_doubles.py`, runs in the separate inference env), 3D rendering & native CLI commands `esm_msr {open,load,visualize,pairs,heatmap,reset}` (`commands.py`), and headless Agg 2D heatmap/pair-card export (`heatmap.py`).

---

## 6. Guardrails & Gotchas for Coding Agents

- **Dependency pins**: `pyproject.toml` strictly pins `requires-python = ">=3.11,<3.13"`, `pandas<3.0.0`, and `scipy>=1.13,<1.15`. Do not upgrade `pandas` to 3.x or `scipy` outside `<1.15` in the main environment.
- **Strict training CLI & YAML validation**: `esm_msr.config.parse_arguments` uses `allow_abbrev=False` and raises an error on any unknown key in `--config` YAML files.
- **Precision & long ProteinGym proteins (GPU)**:
  - GPU inference/training expects `bf16` (`--dtype bf16` / `ESM_MSR_PRECISION='bf16-mixed'`). On CPU (`smoke_cpu.py`), use `ESM_MSR_PRECISION='32'` because CPU `bf16` autocast fails inside ESM3 geometric attention.
  - On 32 GB GPUs, 4 ProteinGym length extremes (`BRCA2_HUMAN_Erwood_2022_HEK293T` 2,832 aa, `POLG_CXB3N_Mattenberger_2021` 2,185 aa, `SCN5A_HUMAN_Glazer_2019` 2,016 aa, `BRCA1_HUMAN_Findlay_2018` 1,863 aa) may require `PYTORCH_CUDA_ALLOC_CONF=` (empty) to use PyTorch's default allocator (`BRCA2` spills into ~54 GB host RAM).
  - Never rely on `nvidia-smi --query-compute-apps` alone to check GPU idleness; check total VRAM/utilization and `ps -ef`, and keep combined local GPU VRAM below 90%.
- **ChimeraX plugin constraints (`ChimeraX-ESM_MSR/`)**:
  - Keep the ChimeraX runtime (`__init__.py`, `parsing.py`, `heatmap.py`, `commands.py`, `tool.py`) strictly free of `pandas` or other non-bundled PyPI dependencies (use stdlib `csv` + ChimeraX's built-in `numpy`/`matplotlib`/`Qt`, so `devel install` never triggers NumPy/Pandas ABI conflicts in ChimeraX). Only the standalone subprocess runner `fast_doubles.py` (which executes in the user's ESM-MSR inference env) uses `pandas`, and should remain compatible with both pandas 2.x and 3.x.
  - Uses ChimeraX's `Qt` shim over **PyQt6** (`from Qt.QtWidgets import ...`, `from Qt.QtCore import Qt, QProcess, QSettings`) — use PyQt6-compatible enum scoping and keep `heatmap.py` strictly on matplotlib's headless `FigureCanvasAgg` backend.
- **Repository layout & gitignore notes**:
  - Consolidated benchmark CSVs & `leak_audit.sqlite` live in `analysis/reference/` (`docs/benchmarks/` was removed); internal cluster orchestration scripts (`analysis/scoring/{distributed_eval,distributed_train,collect_predictions}.py`, `scripts/revision_ablations_*.py`, `scripts/cluster/esm3_masked_gamut.sh`, `analysis/audits/baseline_bridge/`, and their tests) are untracked/ignored via the unified root `.gitignore`, and legacy inference wrappers (`msr_inference.py`, `thermompnnd_testing.py`, `esm_msr_ctx_testing.py`) were removed.
- **Canonical epistasis smoother & unsmoothed `cell_mag` (`src/esm_msr/epi_metrics.py`, changed 2026-12-17)**:
  - Measured residuals `r_meas` subtract the 25-bin piecewise-linear smoother `smooth_25(dG_wt + y_A + y_B, dddG)` across Levels `e–h`.
  - Predicted residuals on Levels `e–g` (`beyond_rho`, `beyond_lib`, `beyond_rho_pairavg`, `pair_rho`, `line_rho`, `class3_*`) condition **only** on latent `L_A + L_B` (`smooth_25(L_A + L_B, d)`), **omitting experimental `dG_wt`**.
  - Level `h` (`cell_mag`, `cell_mag_pooled`, `cell_mag_gt0`) double-centers **unsmoothed** latent predicted `d = dddG'` directly against floor-corrected `r_meas` (`E.cell_inputs(t, h)`); do not smooth predictions before double-centering.
  - All 5-level epistasis hierarchy evaluations use the **unlinked latent scale** (`use_tobit=False`).
- **Do not edit curated data or reference artifacts**:
  - Never modify `data/` split/benchmark files (`splits_oct06_capped.*`, `mega_splits.pkl`, `hyperopt_splits.*`, `data/preprocessed/*_mapped.csv`) or `analysis/reference/` tables/CSVs unless explicitly instructed.
- **Tracked analysis results**:
  - Generated figure PNGs/PDFs and intermediate outputs (`00_main_text_figs/*.{png,pdf}`, `00_extended_data_figs/`, `00_supplementary_figs/`, `01_megascale/`, `00_for_reviewers/`, `02_*`–`99_misc/`) are gitignored; only lightweight machine-readable `00_main_text_figs/pvalues/` (~0.9 MB; paired `.csv` p-value tables and `*_pvalues_annotation.txt` test metadata) is tracked under `analysis/results/`.
- **CPU test mocking (`tests/_stubs.py`)**:
  - Keep unit tests fast and backbone-free on CPU using the `compose_hparams` / `with_masks` stub pattern in `tests/_stubs.py` rather than instantiating full ESM3 weights in `tests/`.

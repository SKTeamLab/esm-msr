# Training, Benchmarking & Reproducibility Guide

This guide covers training **ESM-MSR** from scratch on the homology-restricted Tsuboyama MegaScale split (`splits_oct06_capped`), exporting checkpoints, running the full benchmark & ProteinGym v1.3 suites, and reproducing the manuscript figures.

---

## 1. Training ESM-MSR from Scratch

The canonical recipe ([`configs/recipe.yaml`](../configs/recipe.yaml)) uses domain-step block training (`esm_msr.blocks`), unmasked WT + MT adapters (`block_mask_wt: 0.0`, `block_mask_mt: 0.0`), noisy-floor Tobit NLL (`tobit_mu_f: -0.14`, `tobit_sigma_f: 0.50`), length-normalized ListMLE ranking (`lambda_rank_*: 0.5`, `lambda_reg_*: 15.0`, `rank_censor_threshold: -1.0`), posterior teacher forcing (`tf_label: posterior`), WT LoRA `rank=2 / alpha=4`, MT LoRA `rank=16 / alpha=16`, and per-head convergence-gated cosine LR decay.

### Build the Pre-Encoded Training Cache (CPU)

Training reads pre-encoded `c6` per-library pickles so the training loop never touches raw CSVs, PDBs, or the ESM3 structure encoder. After downloading MegaScale (`python preprocessing/download_tsuboyama.py --out data/tsuboyama`), build the cache:

```bash
python scripts/build_cache.py build \
  --raw_data_file data/tsuboyama/Tsuboyama2023_Dataset2_Dataset3_20230416.csv \
  --af_model_folder data/tsuboyama/AlphaFold_model_PDBs \
  --mut_structures_root data/structures \
  --split_file data/splits_oct06_capped.pkl \
  --benchmark_data_path data/preprocessed \
  --cache_path ./cache_c6 \
  --cache_version c6
```

### Run Training

`--config` strictly rejects unknown YAML keys (`src/esm_msr/config.py`). Comet logging (`COMET_API_KEY` or `~/.comet.config`) can be disabled with `--no-comet` or run locally with `--comet_offline`.

```bash
python -m esm_msr.training \
  --config configs/recipe.yaml \
  --experiment_name esm_msr_repro \
  --seed 1 \
  --cache_path ./cache_c6 \
  --no-comet
```

Run seeds `1`, `2`, and `3` to reproduce the triplicate LoRA weights hosted on [`huggingface.co/sareeves96/esm-msr`](https://huggingface.co/sareeves96/esm-msr).

### Export Checkpoints to `.safetensors`

Convert PyTorch Lightning `.ckpt` checkpoints to `.safetensors` + sanitized `hparams.yaml` for release/inference:

```bash
python inference_scripts/convert_lora_checkpoint.py \
  ./exported_lora path/to/seed1.ckpt path/to/seed2.ckpt path/to/seed3.ckpt
```

### CPU Training Smoke Test

Verify the full training/validation/checkpointing loop on CPU from a prebuilt `c6` cache (uses `ESM_MSR_PRECISION=32` because CPU `bf16` autocast fails inside ESM3 geometric attention):

```bash
python scripts/smoke_cpu.py --cache_path ./cache_c6 --cache_version c6
```

For retraining comparative baselines (**ThermoMPNN / ThermoMPNN-D**, **Mutate Everything Stage 1/2**, and **SPURS / SPURS-multi**) on `splits_oct06_capped`, see [`training_scripts/baselines/README.md`](../training_scripts/baselines/README.md).

---

## 2. Full Benchmark & ProteinGym v1.3 Evaluation

### MegaScale, External Thermostability, Domainome & MGnify

Download the preprocessed external tables and structures (`curated_splits_and_benchmarks.zip`) from [Zenodo concept DOI `10.5281/zenodo.21539277`](https://doi.org/10.5281/zenodo.21539277) into `data/`, and download MegaScale (`preprocessing/download_tsuboyama.py`) and/or Domainome & MGnify per [`preprocessing/README.md`](../preprocessing/README.md). Run evaluation with [`inference_scripts/esm_msr_testing.py`](../inference_scripts/esm_msr_testing.py):

```bash
# Evaluate External 12 + MegaScale (splits_oct06_capped) + Domainome (skipping legacy 3-DMS block)
python inference_scripts/esm_msr_testing.py \
  --checkpoint esm-msr/lora_seed1.safetensors \
  --split splits_oct06_capped \
  --local_path_to_structures data/structures \
  --skip_dms \
  --batch_mode auto \
  --dtype bf16 \
  --sigma 1.0
```

To score MGnify + Rocklin *de novo* designs, pass `--mgnify --auto_batch_size --dtype bf16`.

### ProteinGym v1.3 Benchmarking (217 DMS, >2.4M Variants)

1. **Download ProteinGym v1.3 ([Zenodo `15293562`](https://zenodo.org/records/15293562)):**
   ```bash
   mkdir -p ProteinGym
   wget -P ProteinGym https://zenodo.org/records/15293562/files/DMS_substitutions.csv
   wget -P ProteinGym https://zenodo.org/records/15293562/files/DMS_ProteinGym_substitutions.zip
   wget -P ProteinGym https://zenodo.org/records/15293562/files/ProteinGym_AF2_structures.zip
   unzip ProteinGym/DMS_ProteinGym_substitutions.zip -d ProteinGym
   unzip ProteinGym/ProteinGym_AF2_structures.zip -d ProteinGym
   ```
2. **Preprocess & map mutations to AF2 structures ([`preprocessing/pgym_preprocess.py`](../preprocessing/pgym_preprocess.py)):**
   ```bash
   python preprocessing/pgym_preprocess.py --proteingym_dir ProteinGym --out pgym_inputs
   ```
   Produces 217 runnable per-DMS CSVs (`2,465,767` variants) and `pgym_inputs/manifest.csv`.
3. **Run ProteinGym scoring (resumable):**
   ```bash
   # Full dual-view scoring (~1 day on a 32 GB GPU)
   python inference_scripts/esm_msr_testing.py \
     --checkpoint esm-msr/lora_seed1.safetensors \
     --protein_gym --pgym_dir pgym_inputs --pgym_out pgym_results \
     --auto_batch_size --dtype bf16 --sigma 1.0

   # Fast WT-only additive approximation (~10x faster, ~17 min on a 32 GB GPU)
   python inference_scripts/esm_msr_testing.py \
     --checkpoint esm-msr/lora_seed1.safetensors \
     --protein_gym --pgym_dir pgym_inputs --pgym_out pgym_results_wt \
     --skip_reverse --auto_batch_size --dtype bf16 --sigma 1.0
   ```
   > **Long-sequence memory note (32 GB GPUs):** Four ProteinGym length extremes (`BRCA2_HUMAN_Erwood_2022_HEK293T` 2,832 aa, `POLG_CXB3N_Mattenberger_2021` 2,185 aa, `SCN5A_HUMAN_Glazer_2019` 2,016 aa, `BRCA1_HUMAN_Findlay_2018` 1,863 aa) may require PyTorch's default CUDA allocator (`PYTORCH_CUDA_ALLOC_CONF=` empty) on 32 GB cards (`BRCA2` spills into ~54 GB host RAM).

For scoring baseline predictors (**ThermoMPNN-D**, **Mutate Everything**, **SPURS**, **ProteinMPNN**) on identical benchmark rows and ProteinGym inputs, see [`inference_scripts/baselines/README.md`](../inference_scripts/baselines/README.md).

---

## 3. Reproducing Paper Figures & Refreshing the README Pareto Plot

The CPU-only post-inference analysis suite ([`analysis/run.py`](../analysis/run.py); full details in [`analysis/README.md`](../analysis/README.md)) generates all 12 benchmark/figure pipelines (`p01`–`p12`) and the `study:pgym_pareto` study from precomputed prediction CSVs:

```bash
# List all registered pipeline stages (p01-p12) and studies
PYTHONPATH=.:src:analysis python -m analysis.run --list

# Fast draft pass (B = 100 bootstrap replicates) on selected stages
PYTHONPATH=.:src:analysis python -m analysis.run --only p01,p06 --fast

# Full suite at B = 1000 (or B = 10000 for publication)
PYTHONPATH=.:src:analysis python -m analysis.run --B 1000
```

Running `p05` (`p05_summary_main.py`) automatically refreshes `_assets/readme_proteingym_pareto.png` and the summary block at the top of the root README in lockstep with Main Fig. 3d. To refresh the README Pareto figure directly as new results arrive:

```bash
MSR_ROOT=/path/to/results python _assets/refresh_readme_pareto.py --B 1000 --update-readme
```

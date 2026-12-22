# Contributing to ESM-MSR

Thank you for your interest in contributing to **ESM-MSR**! For full architectural details, module ownership, and coding guardrails, please also read [`AGENTS.md`](AGENTS.md) and [`README.md`](README.md).

---

## 1. Environment Setup

- **Python:** `3.11` or `3.12` (`requires-python = ">=3.11,<3.13"` in [`pyproject.toml`](pyproject.toml)).
- **Pinned libraries:** `pandas<3.0.0` and `scipy>=1.13,<1.15` in the core package environment.
- **Install:**

```bash
conda create -n msr_venv python=3.11 -y
conda activate msr_venv

# Install PyTorch matching your CUDA version (or CPU-only wheel)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Editable install with dev dependencies (matplotlib, seaborn, lightning>=2.0.0, comet_ml, ipykernel)
pip install -e ".[dev]"
```

For external baseline retraining/scoring (`ThermoMPNN-D`, `MutateEverything`, `SPURS`), see [`training_scripts/baselines/requirements/README.md`](training_scripts/baselines/requirements/README.md) and [`inference_scripts/baselines/README.md`](inference_scripts/baselines/README.md).

---

## 2. Running Automated Tests

### Core & Analysis CPU Test Suite

All unit tests in [`tests/`](tests/) and [`analysis/tests/`](analysis/tests/) run on CPU using lightweight stubs (`tests/_stubs.py`) without requiring GPU access or full ESM3 weights:

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest
```

### ChimeraX Plugin Offscreen Tests

If your changes touch [`ChimeraX-ESM_MSR/`](ChimeraX-ESM_MSR/), run the headless plugin tests using ChimeraX's bundled Python interpreter (keep `ChimeraX-ESM_MSR` compatible with both pandas `2.x` and `3.x` as well as PyQt6):

```bash
env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
  /usr/lib/ucsf-chimerax/bin/python3.11 -m pytest ChimeraX-ESM_MSR/tests/test_chimerax_esm_msr.py -v
```

### CPU Training Smoke Test

To verify the end-to-end training loop (`src/esm_msr/training.py`) on CPU from a prebuilt `c6` cache:

```bash
python scripts/smoke_cpu.py --cache_path <CACHE_DIR> --cache_version c6
```

---

## 3. Scientific & Sign Conventions

- **Stability ($\Delta\Delta G$):** Unfolding free energy difference $\Delta\Delta G = \Delta G_{\text{mut}} - \Delta G_{\text{wt}}$, so **positive ($\Delta\Delta G > 0$) = stabilizing** and **negative ($\Delta\Delta G < 0$) = destabilizing**.
- **Epistasis ($\delta\Delta\Delta G$):** $\delta\Delta\Delta G_{AB} = \Delta\Delta G_{AB} - \Delta\Delta G_A - \Delta\Delta G_B$ (**positive = synergistic**). On inference outputs, `epi_pred = combined_pred - wt_lora_pred = 0.5 * (mt_lora_pred - wt_lora_pred)` at default $\lambda = 0.5$ (`0.0` on singles), while `mt_lora_dddg_pred = mt_lora_pred - wt_lora_pred`. See [`docs/validation_metrics.md`](docs/validation_metrics.md) for full mathematical definitions.
- **Canonical epistasis reporting:** Always report `epi_beyond_rho` (`epi_beyond_rho_comb`) and `epi_cell_mag` (`epi_cell_mag_comb`) individually by name rather than any composite average.
- **Evaluation rules:** Enforce the canonical four-part sequence + 3D Foldseek holdout filter (`analysis/reference/tsuboyama_rule_flags.csv`), match single-mutant vs. multi-mutant model heads appropriately, use independent-masked true zero-shot (`--mask_strategy independent --disable_calibration --plddt_mode one`) for `ESM3-small-open`, and see [`analysis/README.md`](analysis/README.md) for the full analysis checklist.

---

## 4. Preprocessing & Curated Data Guidelines

- **Do not mutate curated benchmark targets or reference artifacts:** Never alter `data/splits_oct06_capped.*`, `data/mega_splits.pkl`, `data/hyperopt_splits.*`, `data/preprocessed/*_mapped.csv`, or `analysis/reference/` tables unless explicitly part of an approved curation update with full provenance tests.
- **Canonical preprocessed CSV schema:** All `data/preprocessed/*_mapped.csv` tables conform to the unified schema enforced by [`tests/test_preprocessed_schema.py`](tests/test_preprocessed_schema.py) (`uid, code, chain, mut_type, mut_type_pdb, ddG, target_type, n_mut, pdb_file, wt_seq, mut_seq`, plus approved dataset metadata).
- **External dataset preprocessing:** Use [`preprocessing/preprocess_external.py`](preprocessing/preprocess_external.py) (`python -m esm_msr.preprocess` delegates to it) and `esm_msr.preprocess.normalize_mapped_df()` when adding or regenerating mapped tables. See [`preprocessing/README.md`](preprocessing/README.md).
- **Strict YAML config validation:** Training configs (`configs/recipe.yaml`) reject any unknown key via `esm_msr.config.parse_arguments(..., allow_abbrev=False)`.

---

## 5. Pull Request Checklist

1. Branch from an up-to-date `main` (or use a dedicated `git worktree` for isolated changes).
2. Keep changes focused and preserve existing docstrings/comments unrelated to your edits.
3. Add or update unit tests in [`tests/`](tests/), [`analysis/tests/`](analysis/tests/), or [`ChimeraX-ESM_MSR/tests/`](ChimeraX-ESM_MSR/tests/).
4. Run `CUDA_VISIBLE_DEVICES="" python -m pytest` (including `tests/test_preprocessed_schema.py` if touching preprocessing/data loaders) and verify no regressions.
5. Update relevant documentation (`README.md`, `AGENTS.md`, `docs/`, `analysis/README.md`) when adding CLI flags, scripts, or pipeline outputs, and verify all relative markdown links resolve.
6. Confirm no untracked scratch files, credentials (`.comet.config`, `.env`), or large binary outputs (`*.ckpt`, `*.pkl`, `pgym_results/`) are staged.

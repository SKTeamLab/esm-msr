# ESM-MSR

[![Preprint](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.06.04.730231v1-b31b1b.svg)](https://www.biorxiv.org/content/10.64898/2026.06.04.730231v1)
[![HuggingFace Checkpoints](https://img.shields.io/badge/HuggingFace-sareeves96%2Fesm--msr-ffcc00.svg)](https://huggingface.co/sareeves96/esm-msr)
[![Zenodo Data](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25766306-007ec6.svg)](https://doi.org/10.5281/zenodo.25766306)
[![Release: v0.4.0](https://img.shields.io/badge/Release-v0.4.0-informational.svg)](https://github.com/SKTeamLab/esm-msr/releases/tag/v0.4.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE.md)
[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%E2%80%933.12-blue.svg)](pyproject.toml)

**ESM-MSR** (**ESM-M**utant **S**tability **R**anker; `esm-msr` **v0.4.0**) predicts protein mutational stability (ΔΔG) and double-mutant epistasis (δΔΔG) via asymmetric dual-view LoRA fine-tuning of **ESM3-small-open** (`esm3_sm_open_v0`, 1.4B parameters) on the homology-restricted Tsuboyama MegaScale cDNA-display proteolysis dataset (`data/splits_oct06_capped.pkl`). It ships with an interactive **UCSF ChimeraX** 3D/2D GUI plugin (**v0.6.0**) for live screening and visualization alongside a scriptable Python CLI. Throughout, positive ΔΔG denotes stabilization (ΔΔG = ΔG<sub>mut</sub> − ΔG<sub>wt</sub> > 0) and positive δΔΔG denotes synergistic epistasis (δΔΔG<sub>AB</sub> = ΔΔG<sub>AB</sub> − ΔΔG<sub>A</sub> − ΔΔG<sub>B</sub> > 0).

![ESM-MSR dual-view architecture, per-mutation calibration, and Tobit plus ListMLE supervision pipeline](_assets/readme_architecture_overview.png)

**Architecture:** ESM-MSR attaches a rank-2 wild-type (WT) LoRA adapter (one cached forward pass per protein) and a rank-16 mutant-context (MT) LoRA adapter (one pass per multi-mutant variant) to the frozen ESM3-small-open backbone with WT coordinates encoded via the frozen ESM3 VQ-VAE. Site log-odds sums are linearly calibrated (<i>s</i> · <i>x</i> + <i>n</i> · <i>b</i>) and trained with floor-aware Tobit NLL + ListMLE losses using posterior teacher forcing, producing fast WT-only single-mutant predictions, dual-view ensemble predictions (½(WT + MT)), and predicted epistasis δΔΔG<sub>AB</sub>.

![Pareto frontier of external thermostability versus non-stability ProteinGym Spearman correlation across clean models](_assets/readme_proteingym_pareto.png)

<!-- PARETO_SUMMARY:START -->
**Thermostability vs. non-stability ProteinGym Pareto frontier:** Between held-out full-sized protein thermostability (12 ΔΔG datasets) and non-stability ProteinGym (139 unseen functional assays), **ESM-MSR** and **ESMC-6B-MSR** (alongside zero-shot **ProSST**) lie on the clean-model Pareto frontier, with the inference LoRA scale σ smoothly trading off stability specificity against functional accuracy.
<!-- PARETO_SUMMARY:END -->

---

## Table of Contents

1. [Requirements & Installation](#requirements--installation)
2. [Quickstart](#quickstart)
3. [ChimeraX GUI Setup & Visualization](#chimerax-gui-setup--visualization)
4. [CLI Inference (Scripting & Headless Workflows)](#cli-inference-scripting--headless-workflows)
5. [Performance & Resource Scaling](#performance--resource-scaling)
6. [Training, Benchmarks & Reproducing Figures](#training-benchmarks--reproducing-figures)
7. [Documentation, Testing & Citation](#documentation-testing--citation)
8. [Repository Map](#repository-map)

---

## Requirements & Installation

- **Interactive ChimeraX GUI (Recommended — Zero Terminal Required):** If you use [UCSF ChimeraX](https://www.cgl.ucsf.edu/chimerax/download.html) (`>= 1.3`; `1.10–1.13`, verified on `1.11.1`), you **do not** need to install Python or Conda separately or run `pip` from a terminal — just install the plugin inside ChimeraX (`devel install "/path/to/esm-msr/ChimeraX-ESM_MSR"`), open **`Tools -> Stability -> ESM_MSR`**, and click **`One-Click Setup...`** on first launch. The plugin automatically scrapes your `esm-msr` checkout path from the install location, creates an isolated Python 3.11 `msr_venv` (using ChimeraX's bundled Python 3.11 on ChimeraX `1.10–1.12`, or automatically downloading a ~25 MB standalone portable Python 3.11 on ChimeraX `1.13+` / Python 3.14), auto-detects NVIDIA GPU CUDA / Apple Silicon / CPU, and installs PyTorch + ESM-MSR with live progress. See [ChimeraX GUI Setup & Visualization](#chimerax-gui-setup--visualization) below.
- **Standalone CLI / HPC / Training:**
  - **Python:** `3.11` or `3.12` (`requires-python = ">=3.11,<3.13"` in [`pyproject.toml`](pyproject.toml); pins `pandas<3.0.0` and `scipy>=1.13,<1.15`).
  - **Hardware:** NVIDIA GPU with 8 GB+ VRAM for inference (24+ GB for full training); CPU inference is also supported for single-mutant screens and small batches.

### Linux (CUDA GPU Acceleration)

```bash
git clone https://github.com/SKTeamLab/esm-msr.git
cd esm-msr
conda create -n msr_venv python=3.11 -y
conda activate msr_venv

# Install PyTorch for your CUDA version (e.g. CUDA 12.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install core package (use ".[dev]" to include training, Lightning, Comet, and plotting)
pip install -e .
# pip install -e ".[dev]"
```

### macOS (Apple Silicon & Intel)

```bash
git clone https://github.com/SKTeamLab/esm-msr.git
cd esm-msr
conda create -n msr_venv python=3.11 -y
conda activate msr_venv

pip install torch
pip install -e .
```

> **macOS notes:** Drag `ChimeraX.app` into `/Applications` before launching (running from `Downloads` triggers macOS App Translocation). On Apple Silicon (`arm64`), `pip install -e .` installs working `arm64` OpenMM/PDBFixer wheels automatically. On Intel (`x86_64`) or Rosetta `x86_64` Conda installs, PyTorch caps at `2.2.2` and PyPI `openmm==8.6.1` ships an arm64-only `libOpenMM.dylib`, so `pyproject.toml` automatically pins `numpy<2.0` and skips `pdbfixer` (non-canonical residues like `MSE -> MET` are handled automatically via BioPython; if you specifically need `--model_missing_regions` loop repair on `x86_64`, stay pure-pip with `pip install "openmm==8.6.0" pdbfixer`, or install `conda install -c conda-forge openmm pdbfixer "numpy<2" -y` into a fresh conda env **before** running `pip install`).

> **Upgrading from an earlier ESM-MSR environment?** Always **delete and recreate** any previous `msr_venv` (`conda deactivate && conda env remove -n msr_venv -y`, or check **"Recreate environment from scratch"** in ChimeraX `Setup...`) rather than mixing `conda install` and `pip install` upgrades inside an existing environment — mixing `conda` and `pip` versions of `scipy`, `numpy`, or `openmm` can leave conflicting `.py`/`.so` files (e.g., SciPy `_promote` or OpenMM `dlopen` import errors). The ChimeraX plugin automatically detects contaminated environments and offers a one-click **`Repair / Clean Setup...`** banner.

### Windows

1. Install Python 3.11 or 3.12 from [python.org](https://www.python.org/downloads/windows/) (check **"Add python.exe to PATH"**).
2. Clone or extract this repository and open Command Prompt inside the repository root (where `pyproject.toml` lives).
3. Create a virtual environment and install:

```bat
python -m venv msr_venv
.\msr_venv\Scripts\activate.bat

REM For NVIDIA GPU acceleration (CUDA 12.8; omit --index-url for CPU-only):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
REM Or for CPU-only inference:
REM pip install torch

pip install -e .
```

### Model Weights

- **ChimeraX GUI:** All base models ([`ESM3-small-open`](https://huggingface.co/biohub/esm3-sm-open-v1), `ESMC-600M`, `ESMC-6B` — all ungated) and ESM-MSR LoRA checkpoints can be downloaded in one click directly inside the GUI (`Download` / `HF LoRAs...`) or auto-downloaded on first run.
- **CLI / HuggingFace:** Triplicate LoRA weights for each release model (**`ESM-MSR`**, **`ESM-MSR-small`** [`esm-msr-small/`, compact WT/MT rank-2 adapter], **`ESMC-600M-MSR`**, and **`ESMC-6B-MSR`** — 3 independent training seeds on the homology-restricted MegaScale dataset) are hosted at [`huggingface.co/sareeves96/esm-msr`](https://huggingface.co/sareeves96/esm-msr). Pass `hf://sareeves96/esm-msr/lora_seed1.safetensors` directly to `--checkpoint_path` (auto-downloaded on first run) or pre-fetch locally with `python -m esm_msr.downloads lora --repo_id sareeves96/esm-msr --local_dir LoRA_models/esm-msr` (see [`LoRA_models/README.md`](LoRA_models/README.md)).

---

## Quickstart

- **Interactive 3D GUI (recommended):** Install the ChimeraX plugin once (`devel install /path/to/esm-msr/ChimeraX-ESM_MSR` inside ChimeraX), load any structure (e.g., `open 1ufm`), and open **`Tools -> Stability -> ESM_MSR`** to run live screens or explore the bundled offline demo CSV ([`data/example/1ufm_example.csv`](data/example/1ufm_example.csv)). See [ChimeraX GUI Setup & Visualization](#chimerax-gui-setup--visualization) right below.
- **Quick environment check (single command):** Score all 19<i>L</i> single mutants of `1A0F` chain `A` using the fast cached WT-only pass (`--skip_reverse`, completes in under a second on GPU after model load):
  ```bash
  python src/esm_msr/inference.py \
    --checkpoint_path hf://sareeves96/esm-msr/lora_seed1.safetensors \
    --code 1A0F --chain A \
    --mode singles --skip_reverse \
    --output_csv ./example_1A0F.csv
  ```
- **Sign convention:** ΔΔG = ΔG<sub>mut</sub> − ΔG<sub>wt</sub>, so **positive (ΔΔG > 0) = stabilizing** and **negative (ΔΔG < 0) = destabilizing**; epistasis δΔΔG<sub>AB</sub> = ΔΔG<sub>AB</sub> − ΔΔG<sub>A</sub> − ΔΔG<sub>B</sub> (**positive = synergistic**).

---

## ChimeraX GUI Setup & Visualization

For day-to-day protein engineering and structure inspection, use the **ChimeraX-ESM-MSR** plugin (**v0.6.0**, UCSF ChimeraX `>= 1.3`; `1.10–1.13`, verified on `1.11.1`). It handles subprocess inference, one-click model/LoRA downloads, automatic Python environment detection, two-stage whole-protein Top-<i>N</i> double-mutant discovery, interactive 3D rendering, and publication-grade 2D heatmap/pair-card exports directly inside ChimeraX.

### 1. Install UCSF ChimeraX & the Plugin

1. Download and install [UCSF ChimeraX](https://www.cgl.ucsf.edu/chimerax/download.html) (`>= 1.3`; free for academic and non-commercial use on Linux, macOS, and Windows).
2. Open ChimeraX, enable the Command Line (`Tools -> Command Line Interface`), and install the plugin directly from your local checkout (wrap the path in double quotes if it contains spaces):
   ```text
   devel install "/path/to/esm-msr/ChimeraX-ESM_MSR"
   ```
   Or install headlessly from a shell without opening the GUI:
   ```bash
   chimerax --nogui --cmd 'devel install "/path/to/esm-msr/ChimeraX-ESM_MSR" user true; exit'
   ```
   > **WSL2 note:** If you run ChimeraX on Windows, extract `esm-msr` on Windows, run `devel install`, and click **`One-Click Setup...`** inside Windows ChimeraX to build a native Windows `msr_venv` automatically using ChimeraX's bundled Python 3.11 (no WSL, Conda, or separate Windows Python needed). You can also visualize WSL-generated CSVs directly in Tab 2. See [`ChimeraX-ESM_MSR/README.md`](ChimeraX-ESM_MSR/README.md) for wheel builds, headless `.cxc` scripting, and troubleshooting.

### 2. Try the Offline Demo (No GPU or PyTorch Needed)

Verify 3D visualization and 2D landscape exports immediately using the bundled example CSV:

1. In the ChimeraX Command Line, load the demo structure: `open 1ufm`.
2. Open **`Tools -> Stability -> ESM_MSR`** (or run `esm_msr open`) and switch to the **`Visualization`** tab.
3. Click **`Load CSV`** and select [`data/example/1ufm_example.csv`](data/example/1ufm_example.csv).
4. Browse the sortable **`Ranked Results`** table (click any row to zoom to that residue), switch palettes (e.g. colorblind-safe `PRGn`), or click **`Export 2D Heatmap...`**.

### 3. Run Live Predictions & Two-Stage Double-Mutant Screens

1. Load any `.pdb`/`.cif` file (or fetch via `open <pdb_id>`) and open **`Tools -> Stability -> ESM_MSR`** on **Tab 1 (`Execution / IO`)**.
2. **`Base Repo Dir:`**, **`Output CSV:`**, and **`Checkpoint:`** (`hf://sareeves96/esm-msr/lora_seed1.safetensors`, or your local `LoRA_models/esm-msr/lora_seed1.safetensors` if downloaded) are **automatically populated** on first launch from where `devel install` installed the plugin (and any existing ready `msr_venv`/conda environment is auto-selected).
   - **First-time setup (no terminal needed):** If no ESM-MSR Python environment is detected yet, click **`One-Click Setup...`** in the blue banner (or **`Setup...`** next to `Python Env:`). ChimeraX creates an isolated Python 3.11 `msr_venv` (using ChimeraX's bundled Python 3.11, or auto-downloading a ~25 MB standalone portable Python 3.11 on ChimeraX `1.13+`), auto-detects your GPU/CPU PyTorch backend, installs PyTorch + ESM-MSR, and selects the ready environment automatically.
   - **Existing environment:** Click **`Auto-Detect`** next to **`Python Env:`** at any time to switch between local conda/venv environments.
3. Choose compute settings (`cuda`, `bfloat16`, `Batch Size: 16–32`, or `cpu` + `float32` for WT-only scans; optionally check **`Keep model cached`** — default OFF — to keep a background worker alive with automatic GPU→RAM idle offloading and idle timeout so repeated single-mutation or iterative backbone-mutation runs skip reloading weights from disk), optionally pre-specify fixed **`Backbone Muts:`** in **`Target Selection`** (e.g., `A12C:D15E`, with **`Ref:`** set to `Mutated bg (ΔΔG|B)` for fast conditional screening or `Original WT (B+M)` for compound Dual-view scoring & direct epistasis with the fixed mutations), and pick one of four screening scopes:
   - **`1. Full Screen`** — all `singles` (site-saturation mutagenesis) or `singles+doubles` with optional residue selection (`Grab Selection`) and WT heavy-atom distance filter.
   - **`2. Direct Mutations`** — score comma-separated PDB-numbered mutations (`A12C,A12C:D15E`).
   - **`3. Fast Top-N Multis (2-Stage)`** — run a single WT pass, select the exact Top-<i>N</i> additive multi-mutants of order `2` (Doubles, default) through `10`-mutants (up to `1,000,000`) in `< 1 s`, and rescore them with full dual-view WT+MT inference (~1 min on GPU for Top-1,000).
   - **`4. Combinatorial Screen`** — screen combinations across a required set of PDB residue positions (with an exponential-cost warning above 4 positions) using either **Deterministic** exhaustive enumeration (up to `Max Muts`, default `All (k)` = 20<sup><i>k</i></sup> − 1 non-WT combinations) or **Heuristic (MCMC)** batched parallel Metropolis–Hastings sampling with adjustable temperature <i>T</i>, steps, and chains.
4. Pick a **`Base Model:`** (`Auto (from checkpoint)`, `ESM3-small-open`, `ESMC-600M`, or `ESMC-6B`) — click **`Download`** to fetch base weights or **`HF LoRAs...`** beside **`Checkpoint:`** to fetch HuggingFace LoRA checkpoints in one click. Optionally check **`Zero-shot (pretrained base model)`** (no checkpoint needed), adjust **`Sigma (σ)`** (e.g., `0.5` for broader functional DMS balance), or expand **`Advanced Model Options`**.
5. Click **`Run Prediction Script`**, then click **`Load Last Output`** when complete to jump straight to **Tab 2 (`Visualization`)** (`Singles`, `WT epistasis`, `MT epistasis`, or `Top-M Ranked Pairs` with colorblind-safe Okabe–Ito categorical pair coloring, `Disjoint residues` deduplication, `Isolate Pair` spotlighting, and `Export 2D Heatmap...` / `Export Pair Card...`).

![ChimeraX-ESM-MSR 3D visualization and 2D mutational landscape of FecA domain 2D1U paired with the Visualization GUI tab](_assets/readme_chimerax_demo.png)

**ChimeraX-ESM-MSR v0.6.0 demo (Main Fig. 5a–b & Extended Data Fig. 7):** Post-screening 3D visualization (top left) and exported 2D single-mutant stability landscape with top wild-type sequence strip (bottom left) of the *E. coli* FecA N-terminal signaling domain (`2D1U`, 72 aa; MegaScale test set, single-mutant ρ = 0.868) rendered with the colorblind-safe `PRGn` palette, showing the top 5 predicted stabilizing non-Cys/Pro hits (all 5/5 experimentally confirmed stabilizing in MegaScale) and contacting wild-type atoms within 3.5 Å (orange spheres, translucent grey sticks) alongside the live Visualization tab (right).

For the complete UI reference and all six native ChimeraX commands (`esm_msr open`, `load`, `visualize`, `pairs`, `heatmap`, `reset`), see [`ChimeraX-ESM_MSR/README.md`](ChimeraX-ESM_MSR/README.md).

---

## CLI Inference (Scripting & Headless Workflows)

For interactive work, use the [ChimeraX GUI](#chimerax-gui-setup--visualization) above. The standalone CLI ([`src/esm_msr/inference.py`](src/esm_msr/inference.py)) supports batch pipelines, HPC/headless environments, and automated workflows (non-canonical residues such as `MSE` → `MET` are repaired via `PDBFixer` by default unless `--skip_fix_noncanonical` is passed).

### Common CLI Commands

- **Fast WT-only single-mutant saturation (`--skip_reverse`):**
  ```bash
  python src/esm_msr/inference.py \
    --checkpoint_path hf://sareeves96/esm-msr/lora_seed1.safetensors \
    --pdb_file path/to/structure.pdb --chain A \
    --mode singles --skip_reverse --model_dtype bfloat16 \
    --output_csv ./singles_output.csv
  ```
- **Dual-view singles + proximal doubles & epistasis (`--distance_threshold`):**
  ```bash
  python src/esm_msr/inference.py \
    --checkpoint_path hf://sareeves96/esm-msr/lora_seed1.safetensors \
    --pdb_file path/to/structure.pdb --chain A \
    --mode singles+doubles --distance_threshold 6.0 --calculate_distances \
    --model_dtype bfloat16 --batch_size 16 \
    --output_csv ./doubles_6A.csv
  ```
- **Two-stage fast Top-<i>N</i> multi-mutant discovery (`fast_doubles.py`, `--order 2..10`):**
  ```bash
  python ChimeraX-ESM_MSR/src/fast_doubles.py \
    --repo_dir . --pdb_file path/to/structure.pdb --code MYPROT --chain A \
    --order 2 --top_n 1000 --exclude_wt_cys --exclude_mut_cys \
    --checkpoint_path hf://sareeves96/esm-msr/lora_seed1.safetensors \
    --device cuda --model_dtype bfloat16 --batch_size 32 \
    --output_csv ./top1000_doubles.csv
  ```
- **Targeted mutations, custom CSVs & model options:** Pass `--mutations A12C,A12C:D15E` or `--input_csv ./variants.csv` (one unique `(pdb_file, chain)` with `pdb_file,code,chain` and `mut_type`/`mut_type_renumbered`/`mut_type_pdb`). `--checkpoint_path` accepts local files or `hf://sareeves96/esm-msr/...` URIs; pass `--backbone esm3_sm_open_v0|esmc_600m|esmc_6b`, `--sigma 0.5` for balanced stability/functional DMS scoring, or `--zero_shot` for canonical independent-masked zero-shot log-odds.

### Key Output Columns

| Column | Definition |
|---|---|
| `wt_lora_pred` | Calibrated WT-view ΔΔG prediction (kcal/mol; strictly additive across positions when unmasked). |
| `mt_lora_pred` | Calibrated MT-view ΔΔG prediction (omitted when `--skip_reverse` is passed). |
| `combined_pred` | Deployed ensemble prediction (1 − λ)·WT + λ·MT (default λ = 0.5). |
| `epi_pred` | Authoritative 1× ensemble epistasis: `combined_pred - wt_lora_pred` (`0.0` on single mutants). |
| `combined_dddg_pred` | Additive-subtracted epistasis: `combined_pred - combined_pred_additive` (omitted with `--skip_additive`). |
| `dist` | Minimum WT heavy-atom distance in Å (when `--calculate_distances` is passed). |

---

## Performance & Resource Scaling

![Peak VRAM and CPU RAM scaling, full single-mutant screen time, and double-mutant screen time versus protein length](_assets/readme_resource_scaling.png)

**Computational scaling (RTX A4500 20 GB + 6-core CPU):** Peak allocated GPU VRAM (and 6-core CPU RAM for WT-view) at batch size <i>B</i> = 1 scales smoothly to <i>L</i><sub>max</sub> ≈ 1.75k–2.94k residues across 16–40 GB GPUs (panel a). Cached WT-view single-mutant saturation screening (19<i>L</i> variants) completes in under ~1 s on GPU and ~1–20 s on 6 CPU cores up to <i>L</i> = 1,024 (~54 s at <i>L</i> = 2,048; panel b). Exhaustive Dual-view double-mutant screening hits the 24 h cap above <i>L</i> ≈ 128–256, whereas per-variant Dual-view cost is 28.2 ms at <i>L</i> = 256 and 206 ms at <i>L</i> = 1,024 (panel c, right axis)—making `--distance_threshold` filtering or two-stage Top-<i>N</i> rescoring (~28 s for 1,000 doubles at <i>L</i> = 256) practical across typical proteins. Full timings are documented in [`docs/INFERENCE_RESOURCES.md`](docs/INFERENCE_RESOURCES.md).

---

## Training, Benchmarks & Reproducing Figures

ESM-MSR is trained with domain-step block training, noisy-floor Tobit NLL + length-normalized ListMLE losses, and posterior teacher forcing ([`configs/recipe.yaml`](configs/recipe.yaml)). All preprocessed external datasets, structures, and archival release weights (v1.1.0) are deposited at [Zenodo `10.5281/zenodo.25766306`](https://doi.org/10.5281/zenodo.25766306) (Concept DOI: [`10.5281/zenodo.21539277`](https://doi.org/10.5281/zenodo.21539277)), and full step-by-step commands live in the dedicated guides below:

- **Training from scratch, benchmark & ProteinGym v1.3 evaluation:** [`docs/TRAINING_AND_REPRODUCIBILITY.md`](docs/TRAINING_AND_REPRODUCIBILITY.md) — building the `c6` training cache (`scripts/build_cache.py`), running `python -m esm_msr.training`, converting checkpoints (`inference_scripts/convert_lora_checkpoint.py`), CPU smoke testing (`scripts/smoke_cpu.py`), running `inference_scripts/esm_msr_testing.py` across MegaScale / External 12 / Domainome / MGnify / ProteinGym v1.3, and refreshing the README Pareto figure (`_assets/refresh_readme_pareto.py`).
- **Dataset download & preprocessing:** [`preprocessing/README.md`](preprocessing/README.md) — MegaScale, external ΔΔG sets, Domainome, ProteinGym v1.3, MGnify/Rocklin, and MMseqs2 + Foldseek homology splitting.
- **Reproducing manuscript figures & bootstrap statistics:** [`analysis/README.md`](analysis/README.md) — CPU-only `python -m analysis.run` orchestrator covering all 12 figure/table pipelines (`p01`–`p12`) and `study:pgym_pareto`.
- **Comparative baselines (ThermoMPNN-D, Mutate Everything, SPURS, ProteinMPNN):** [`training_scripts/baselines/README.md`](training_scripts/baselines/README.md) (retraining on `splits_oct06_capped`) and [`inference_scripts/baselines/README.md`](inference_scripts/baselines/README.md) (scoring across all benchmarks).

---

## Documentation, Testing & Citation

### Technical Documentation

See [`docs/README.md`](docs/README.md) for the complete index of technical docs and machine-readable benchmark artifacts ([`analysis/reference/`](analysis/reference/)), including:
- [`docs/BENCHMARKS_OCT2026.md`](docs/BENCHMARKS_OCT2026.md) — All-by-all benchmark tables with overlap annotations.
- [`docs/LEAKAGE_AUDIT_OCT2026.md`](docs/LEAKAGE_AUDIT_OCT2026.md) & [`docs/SPLITTING_AND_HOMOLOGY_AUDIT.md`](docs/SPLITTING_AND_HOMOLOGY_AUDIT.md) — Sequence/structural overlap audit and `splits_oct06_capped` construction.
- [`docs/validation_metrics.md`](docs/validation_metrics.md) — Mathematical definitions for dual-pass readouts, Tobit link, and the epistasis hierarchy.
- [`docs/INFERENCE_RESOURCES.md`](docs/INFERENCE_RESOURCES.md) & [`docs/PTMULC_M1261C_CURATION_AUDIT.md`](docs/PTMULC_M1261C_CURATION_AUDIT.md) — Resource profiling and primary-literature curation audit.
- [`AGENTS.md`](AGENTS.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md) — Architecture guide, conventions, and contributor checklist.

### Automated Tests

```bash
# Core + analysis CPU unit test suite
CUDA_VISIBLE_DEVICES="" python -m pytest

# ChimeraX plugin headless tests (using ChimeraX's bundled Python)
env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
  /usr/lib/ucsf-chimerax/bin/python3.11 -m pytest ChimeraX-ESM_MSR/tests/ -v
```

### Citation

If you use ESM-MSR, its checkpoints, or the homology-restricted benchmarks in your work, please cite the preprint (also available via [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{reeves2026esmmsr,
  title   = {Robust Multi-Mutant Protein Stability Prediction from a Fine-Tuned Evolutionary Scale Model},
  author  = {Reeves, Shawn and Kalyaanamoorthy, Subha},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.06.04.730231},
  url     = {https://www.biorxiv.org/content/10.64898/2026.06.04.730231v1}
}
```

### License

Released under the [MIT License](LICENSE.md).

---

## Repository Map

| Directory / File | Contents & Role | Documentation / Key Entry Points |
|---|---|---|
| [`src/esm_msr/`](src/esm_msr/) | Core Python package (`esm-msr`): dual-LoRA `MSRModel`, block training, Tobit/ListMLE losses, structure alignment, caching, CLI inference | [`src/esm_msr/inference.py`](src/esm_msr/inference.py), [`src/esm_msr/training.py`](src/esm_msr/training.py) |
| [`configs/`](configs/) | Canonical training YAML recipes | [`configs/recipe.yaml`](configs/recipe.yaml) |
| [`LoRA_models/`](LoRA_models/) | Local directory for downloaded HuggingFace LoRA checkpoints (weights hosted on [`sareeves96/esm-msr`](https://huggingface.co/sareeves96/esm-msr)) | [`LoRA_models/README.md`](LoRA_models/README.md) |
| [`data/`](data/) | Curated MegaScale splits (`splits_oct06_capped.pkl`, `mega_splits.pkl`, `hyperopt_splits.pkl`), `preprocessed/*_mapped.csv`, and offline demo CSV (`1ufm_example.csv`) | [`data/example/1ufm_example.csv`](data/example/1ufm_example.csv) |
| [`preprocessing/`](preprocessing/) | Dataset downloaders, unified external mapper (`preprocess_external.py`), Domainome/ProteinGym/MGnify/Rocklin mappers, MMseqs2 + Foldseek homology splitter | [`preprocessing/README.md`](preprocessing/README.md) |
| [`training_scripts/`](training_scripts/) | External baseline retraining wrappers (ThermoMPNN-D, Mutate Everything, SPURS) & CUDA 12.8 specs | [`training_scripts/baselines/README.md`](training_scripts/baselines/README.md) |
| [`inference_scripts/`](inference_scripts/) | Full benchmark, ProteinGym & MGnify drivers, checkpoint converter, resource profiler, external baseline scorers | [`inference_scripts/esm_msr_testing.py`](inference_scripts/esm_msr_testing.py), [`inference_scripts/baselines/README.md`](inference_scripts/baselines/README.md) |
| [`scripts/`](scripts/) | Prebuilt training tensor cache builder, CPU training smoke check, offline validation dump rescorer | [`scripts/build_cache.py`](scripts/build_cache.py), [`scripts/smoke_cpu.py`](scripts/smoke_cpu.py) |
| [`analysis/`](analysis/) | CPU-only evaluation, joint cluster × seed bootstrapping, 12 figure/table pipelines (`p01`–`p12`), `msr_analysis/` library, `reference/` tables, main & extended data figures | [`analysis/README.md`](analysis/README.md), [`analysis/run.py`](analysis/run.py) |
| [`ChimeraX-ESM_MSR/`](ChimeraX-ESM_MSR/) | UCSF ChimeraX plugin (**v0.6.0**): two-tab GUI, 2-stage `fast_doubles.py`, 3D/2D viz, 6 native CLI commands | [`ChimeraX-ESM_MSR/README.md`](ChimeraX-ESM_MSR/README.md) |
| [`docs/`](docs/) | Training & reproducibility guide, benchmark tables, leakage & homology audits, curation audit, resource profiling, metric math | [`docs/README.md`](docs/README.md), [`docs/TRAINING_AND_REPRODUCIBILITY.md`](docs/TRAINING_AND_REPRODUCIBILITY.md) |
| [`tests/`](tests/) | CPU unit tests across `tests/` and `analysis/tests/` | `CUDA_VISIBLE_DEVICES="" python -m pytest` |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) & [`CITATION.cff`](CITATION.cff) | Contributor guide, PR checklist, and citation metadata (CFF 1.2.0) | [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CITATION.cff`](CITATION.cff) |
| [`_assets/`](_assets/) | Curated README figures, schematic generators, and auto-refresh script (`refresh_readme_pareto.py`) | [`_assets/refresh_readme_pareto.py`](_assets/refresh_readme_pareto.py), [`_assets/readme_architecture_overview.png`](_assets/readme_architecture_overview.png) |

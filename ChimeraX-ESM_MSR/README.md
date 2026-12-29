# ChimeraX-ESM-MSR

Interactive UCSF ChimeraX plugin (**v0.5.1**, bundle `ChimeraX-ESM-MSR`, package `chimerax.ESM_MSR`) for running live **ESM-MSR** protein stability and epistasis inference, two-stage fast double-mutant discovery, and publication-grade 3D/2D mutational visualization directly inside ChimeraX (GUI and headless CLI).

---

## Table of Contents

1. [Overview & Key Capabilities](#overview--key-capabilities)
2. [Requirements & Compatibility](#requirements--compatibility)
3. [Installation & Setup](#installation--setup)
4. [Quickstart Workflows](#quickstart-workflows)
5. [Two-Stage Fast Multi-Mutant Selection](#two-stage-fast-multi-mutant-selection)
6. [Categorical Pair Visualization (`Top-M Ranked Pairs`)](#categorical-pair-visualization-top-m-ranked-pairs)
7. [Complete UI Reference](#complete-ui-reference)
   - [Tab 1: `Execution / IO`](#tab-1-execution--io)
   - [Tab 2: `Visualization`](#tab-2-visualization)
   - [Global Action Bar & Status Footer](#global-action-bar--status-footer)
8. [Native ChimeraX CLI Commands Reference](#native-chimerax-cli-commands-reference)
9. [CSV Input Schema & Scientific Conventions](#csv-input-schema--scientific-conventions)
10. [Troubleshooting & FAQ](#troubleshooting--faq)
11. [Development & Automated Headless Testing](#development--automated-headless-testing)

---

## Overview & Key Capabilities

**ESM-MSR Predictor & Visualizer** bridges the ESM-MSR stability predictor (`src/esm_msr/inference.py`) with UCSF ChimeraX in a two-tab docked tool (`Tools -> Stability -> ESM_MSR`) plus six scriptable native ChimeraX CLI commands (`esm_msr ...`):

- **Zero-Terminal First-Run Setup & Auto-Path Configuration**: On first launch, the plugin automatically locates your `esm-msr` checkout from ChimeraX's install metadata (`direct_url.json` / source path), autofills `Base Repo Dir`, `Output CSV`, and `Checkpoint`, and auto-selects any existing ready `[esm_msr, esm, torch]` environment on disk. If no Python environment exists yet, click **`One-Click Setup...`** (or **`Setup...`**) to create an isolated Python 3.11 `msr_venv` (using ChimeraX's bundled Python 3.11 on ChimeraX `1.10–1.12`, or automatically downloading a ~25 MB standalone portable Python 3.11 on ChimeraX `1.13+`) and install GPU/CPU PyTorch + ESM-MSR directly inside ChimeraX with live progress and `STOP` cancellation.
- **Live Subprocess Inference & One-Click Env Discovery**: Export any open PDB/mmCIF structure (or specific model in an NMR ensemble) and launch `inference.py` or two-stage `fast_doubles.py` in your local Python/conda/venv environment. Use **`Auto-Detect`** to discover local conda/mamba/venv environments on disk (~25 ms, prioritizing `[esm_msr, esm, torch]`), monitor live `tqdm` progress and stage banners in the footer and collapsible in-panel log console, and terminate safely with **`STOP`**.
- **Two-Stage Fast Multi-Mutant Selection (`3. Fast Top-N Multis (2-Stage)`)**: Discover top stabilizing multi-mutants of any order $k \in [2, 10]$ (defaulting to **`2 (Doubles)`**) across the entire protein in ~1 minute on GPU without scoring all $O(L^k)$ combinations — Stage 1 runs a single cached WT-context pass, an exact monotone-tree / clique branch-and-bound heap selects the Top-$N$ additive $k$-mutants (scaling $N = 1\text{–}1{,}000{,}000$ in `< 1 s`), and Stage 2 rescores those Top-$N$ candidates with the full dual-view WT+MT model and re-ranks them into a unified CSV.
- **Combinatorial Screen (`4. Combinatorial Screen`)**: Screen combinations across a user-specified set of residue positions (with an automatic exponential-cost warning above 4 positions) using either **Deterministic** exhaustive enumeration (all $20^k - 1$ non-WT combinations, or capped by `Max Muts` Hamming order $1 \dots m_{\max}$) or **Heuristic (MCMC)** batched parallel Metropolis–Hastings sampling with adjustable temperature $T$, steps, chains, score caching, and exact Hastings boundary correction (`ChimeraX-ESM_MSR/src/combinatorial_screen.py`).
- **Fixed Backbone Mutations (`Target Selection -> Backbone Muts` + `Ref`)**: Pre-specify one or more PDB-numbered mutations (`A12C:D15E` or `G-2A,A15AC`) to fix on the target across all four screening scopes (`Full Screen`, `Direct Mutations`, `Fast Top-N Multis`, and `Combinatorial Screen`). Choose between **`Mutated bg (ΔΔG|B)`** *(default; mutates the target reference sequence $S_0 \to S_0 + B$ on the wild-type backbone via `--backbone_mutation` so even fast 1-pass WT-view singles capture conditional interactions with $B$)* and **`Original WT (B+M)`** *(prepends $B$ to every variant relative to the original WT $S_0$ for total $\Delta\Delta G(B+M)$ and direct epistasis between $B$ and single additional mutations via Dual-view, with automatic Tab 2 Singles/2D Heatmap projection, disjoint Top-$M$ selection over variable sites, and hub-friendly `MT epistasis` edge budgets)*. Fixed positions are automatically locked from re-mutation.
- **Opt-In Persistent Model Cache (`Compute -> Keep model cached`, default OFF)**: Optionally keep a background inference worker (`model_worker.py`) alive between runs so repeated screens (e.g., testing one mutation at a time or iterating on fixed backbone mutations) skip reloading ESM3/ESMC + LoRA weights from disk and reuse content-hashed structure encodings and WT forward passes across all four modes (including sharing one loaded model across Stage 1 and Stage 2 of `Fast Top-N Multis`). Supports idle CPU-RAM offloading (`RAM offload (free VRAM)` default on GPU/MPS vs. `Keep on device`), configurable idle auto-unload (`Timeout: 10 min` default), and one-click **`Unload`**.
- **Categorical Pair / Multi-Mutant Visualization (`Top-M Ranked Pairs`)**: Publication-grade 3D visualization purpose-built for distant/non-proximal top double and higher-order multi-mutants ($k = 2\text{–}10$) using colorblind-friendly **Okabe–Ito** categorical coloring on a neutral matte cartoon backdrop, with **`Disjoint residues`** deduplication, optional subtle dashed connectors (minimum spanning tree $k-1$ Cα–Cα links for $k \ge 3$), color-matched 3D labels, stacked 2D on-canvas legend, and **`Isolate Pair`** / **`Show All`** spotlighting.
- **Interactive 3D Stability, Epistasis & Results Table**:
  - **Singles**, **WT epistasis**, **MT epistasis**, and **Top-M Ranked Pairs** display modes.
  - **Color Scale & Export**: Five verified zero-network palettes (classic `Blue–White–Red`, colorblind-safe `PRGn`, `BrBG`, `Cividis`, and perceptually uniform `Viridis`), auto or manual color bounds, and headless-safe **2D Mutational Landscape Heatmap** (`Export 2D Heatmap...`) and **Top-M Pair Legend Card** (`Export Pair Card...`) exports (PNG/PDF/SVG).
  - **Interactive Ranked Results Table**: Search/filter by mutation or residue, sort numerically across metrics, click any row to focus & select residues in 3D, and spotlight individual pairs.
- **Native ChimeraX CLI Commands**: Six registered commands (`esm_msr open`, `esm_msr load`, `esm_msr visualize`, `esm_msr pairs`, `esm_msr heatmap`, `esm_msr reset`) supporting both interactive GUI synchronization and headless `--offscreen` `.cxc` figure-generation scripts.
- **Non-Destructive ChimeraX Integration**: Epistasis edges and ranked-pair connectors live in dedicated `"ESM-MSR Epistasis"` and `"ESM-MSR Ranked Pairs"` `PseudobondGroup`s, 2D legend labels use tracked `esm_msr_leg_*` models, residue scores use the ChimeraX Python attribute API (`r:esm_msr_score`), hydrogen hiding is scoped strictly to active ESM-MSR models, user atom selections are preserved during contact queries, and **`Reset / Clear Viz`** (or `esm_msr reset`) restores the target model without touching unrelated models or user pseudobonds.

---

## Requirements & Compatibility

### ChimeraX Environment
- **UCSF ChimeraX**: `>= 1.3` (declared in `bundle_info.xml`).
- **Verified Platform**: UCSF ChimeraX **1.11.1** (bundled Python **3.11**, **PyQt6 6.9**, **NumPy**, and **matplotlib 3.10**).
- **Bundle Dependencies**: `ChimeraX-Core >= 1.3` only (**zero external PyPI dependencies**). CSV parsing uses Python's standard library `csv` + ChimeraX's built-in `numpy`, and 2D heatmap/pair-card exports use ChimeraX's bundled `matplotlib` via its headless object-oriented Agg canvas, so installation works offline and avoids NumPy/Pandas ABI conflicts across ChimeraX releases.

### ESM-MSR Inference Environment (for live prediction)
Visualization of pre-computed CSV files, 2D exports, and native CLI rendering commands work directly inside ChimeraX with no PyTorch installation required. To run live inference from the **Execution / IO** tab (or standalone `fast_doubles.py`), you can either:
- **Use One-Click GUI Setup (Recommended, no terminal or external Python needed):** Open **`Tools -> Stability -> ESM_MSR`** and click **`One-Click Setup...`** (or **`Setup...`** next to **`Python Env:`**). The built-in installer (`setup_env.py`) creates an isolated Python 3.11 `msr_venv` (using ChimeraX's bundled Python 3.11 when compatible, or automatically downloading a verified ~25 MB standalone portable CPython 3.11 on ChimeraX `1.13+` / Python 3.14), auto-detects NVIDIA CUDA (`cu128`/`cu126`/`cu124`) vs. macOS PyPI vs. CPU-only PyTorch, installs `esm-msr` in editable mode, verifies GPU/CPU imports, and configures `Python Env`, `Device`, and `Precision` automatically.
- **Or point to an existing Python/conda/venv environment** containing Python `3.11–3.12`, PyTorch, and `esm-msr` (`pip install -e .`) via **`Auto-Detect`** or **`Browse...`**.

See the [main repository README](../README.md#requirements--installation) for manual CLI Python environment and CUDA setup instructions.

> **WSL2 Note:** If you run ChimeraX on Windows, simply extract `esm-msr` on Windows (e.g. `Downloads\esm-msr-main`), run `devel install`, and click **`One-Click Setup...`** inside Windows ChimeraX to create a native Windows `msr_venv` automatically using ChimeraX's bundled Windows Python 3.11 (no WSL, Conda, or separate Windows Python install required). You can also load CSV outputs produced inside WSL directly in Tab 2 (`Visualization`), or run headless `chimerax --offscreen` inside Linux/WSL for scripted `.cxc` rendering.

---

## Installation & Setup

### Option 1: Direct Source Install (Recommended)

1. Open UCSF ChimeraX and enable the Command Line Interface (`Tools -> Command Line Interface` if not already visible).
2. Run (replacing `/path/to/esm-msr` with your local repository path; **wrap the path in double quotes if any folder name contains spaces**, e.g. `C:\Users\Jane Doe\esm-msr\ChimeraX-ESM_MSR`):
   ```
   devel install "/path/to/esm-msr/ChimeraX-ESM_MSR"
   ```
   To install in editable mode while developing the plugin:
   ```
   devel install "/path/to/esm-msr/ChimeraX-ESM_MSR" editable true
   ```
   You can also run the install from a terminal without opening the GUI:
   ```bash
   chimerax --nogui --cmd 'devel install "/path/to/esm-msr/ChimeraX-ESM_MSR" user true; exit'
   ```

### Option 2: Build a Distributable Wheel & Install

Build the wheel (`dist/chimerax_esm_msr-0.5.1-py3-none-any.whl`) and install it via ChimeraX Toolshed:

```
devel build /path/to/esm-msr/ChimeraX-ESM_MSR
toolshed install /path/to/esm-msr/ChimeraX-ESM_MSR/dist/chimerax_esm_msr-0.5.1-py3-none-any.whl
```

Headless CLI equivalent:
```bash
chimerax --nogui --cmd "devel build /path/to/esm-msr/ChimeraX-ESM_MSR; exit"
chimerax --nogui --cmd "toolshed install /path/to/esm-msr/ChimeraX-ESM_MSR/dist/chimerax_esm_msr-0.5.1-py3-none-any.whl; exit"
```

### Upgrading, Uninstalling, and Cleaning Build Artifacts

- **Upgrade**: Re-run `devel install "/path/to/esm-msr/ChimeraX-ESM_MSR"` (or uninstall first, then reinstall). If you created an older `msr_venv` from a previous version of `esm-msr`, delete and recreate it cleanly (`conda env remove -n msr_venv -y`, or click **`Setup...`** and check **`Recreate environment from scratch`**) so stale or mixed `conda`/`pip` dependencies cannot contaminate the updated environment.
- **Uninstall**:
  ```
  toolshed uninstall ChimeraX-ESM-MSR
  ```
- **Clean local build directories (`build/`, `dist/`)**:
  ```
  devel clean /path/to/esm-msr/ChimeraX-ESM_MSR
  ```
- **Offline / zero-dependency note**: `ChimeraX-ESM-MSR` has no third-party PyPI dependencies inside ChimeraX (`devel install` works completely offline with no `pip` downloads).

### Launching the Tool

Open the plugin from the ChimeraX menu bar or Command Line:

> **`Tools -> Stability -> ESM_MSR`** &nbsp;&nbsp;*(or run `esm_msr open`)*

The docked panel opens titled **ESM-MSR Predictor & Visualizer**. Your path fields (`Base Repo Dir`, `Python Env`, `Output CSV`, `Checkpoint`, `LoRA Config`, `ESM3 Weights`) are persisted automatically between sessions via `QSettings("ESM_MSR_Tools", "ESM_MSR")`.

---

## Quickstart Workflows

### Workflow A: Visualize an Existing Prediction CSV (Demo: `1UFM`)

No GPU or PyTorch setup is needed to test visualization and 2D export with the bundled example CSV (`data/example/1ufm_example.csv`):

1. Load the demo structure in ChimeraX:
   ```
   open 1ufm
   ```
2. Open **`Tools -> Stability -> ESM_MSR`** (or run `esm_msr open`) and switch to the **`Visualization`** tab.
3. Confirm **`Target Model:`** is `#1 1ufm` and **`Chain:`** is `A`.
4. Click **`Load CSV`** in the global action bar and select `data/example/1ufm_example.csv` from your `esm-msr` checkout.
5. Inspect the top summary banner and the interactive **`Ranked Results`** table — click any row to select and focus the camera on that mutation.
6. Refine the view under **`Color Scale & Export`** and **`Global Thresholds and Networks`**:
   - Choose a **`Palette:`** (`Purple–White–Green (PRGn, Colorblind-Safe)` by default, or e.g. `Blue–White–Red (Classic)`).
   - Keep the Singles defaults (**`Pos Threshold:`** `0.5`, **`Neg Threshold:`** `-10.0`, **`No Mut Cys`** checked) to show only stabilizing non-cysteine mutations (ΔΔG ≥ +0.5 kcal/mol), and check **`Color Backbone by Highest Additive ΔΔG`**.
   - Click **`Update Visualization`** to re-render, or click **`Export 2D Heatmap...`** to save a publication-ready 20 × $L$ landscape figure.
7. Click **`Reset / Clear Viz`** (or run `esm_msr reset`) to remove generated clones, pseudobond groups, and 2D legend labels and restore a clean white ribbon.

### Workflow B: Fast Top-N Double Mutant Discovery & Categorical Pair Visualization

1. Load a structure in ChimeraX (e.g., `open 1ufm` or drag-and-drop a `.pdb`/`.cif` file).
2. Open **`Tools -> Stability -> ESM_MSR`** on the **`Execution / IO`** tab.
3. **`Base Repo Dir:`**, **`Output CSV:`**, and **`Checkpoint:`** (`hf://sareeves96/esm-msr/lora_seed1.safetensors`, or local `LoRA_models/esm-msr/lora_seed1.safetensors` if downloaded) are **auto-filled** from your plugin install location.
4. Confirm the green **`✓ Python env ready`** status line below **`Python Env:`** (auto-selected on startup if a ready environment exists). On a brand-new machine, click **`One-Click Setup...`** to create `msr_venv` and install PyTorch + ESM-MSR automatically (~2–5 min), or click **`Auto-Detect`** to pick an existing conda/venv environment.
5. Under **`Compute Environment`**, select **`Compute Device:`** (`cuda`), **`Model Precision (dtype):`** (`bfloat16` on Ampere+ CUDA GPUs), and **`Batch Size:`** (`16` or `32`).
6. Under **`Screening Config -> Mutation Scope`**, select **`3. Fast Top-N Multis (2-Stage):`**:
   - Choose **`Order:`** (`2 (Doubles)` by default, or `3 (Triples)` through `10-mutants`), set **`Top N:`** to `1000`, and set **`Top M:`** to `5`.
   - Optionally check **`Filter Cys/Pro before Stage 2`** (recommended when avoiding disulfide artifacts) and/or **`Dist <=`** if you want to restrict to proximal combinations (leave unchecked to discover distant stabilizing combinations).
7. Click **`Run Prediction Script`**. Expand **`▸ Show Log Console`** if you want to inspect live `[Stage 1/2]`, `[Selection]`, and `[Stage 2/2]` output.
8. When complete, click **`Load Last Output`** — the plugin jumps to Tab 2, switches **`Mode:`** to **`Top-M Ranked Pairs`**, renders the Top-$M$ disjoint pairs with Okabe–Ito categorical colors, 3D labels, subtle dashed connectors, and a 2D legend, and populates **`Ranked Results`**.
9. Click any pair row in **`Ranked Results`** and click **`Isolate Pair`** to spotlight that pair (click **`Show All`** to restore all pairs), or click **`Export Pair Card...`** / **`Export 2D Heatmap...`** to save companion figures.

---

## Two-Stage Fast Multi-Mutant Selection

Exhaustive dual-view multi-mutant screening scales as $O(L^k)$ forward passes — on a 101-residue protein like CcdB (`CCDB_ECOLI`), there are ~1.84 million raw double mutants and over $10^{18}$ 10-mutants. **Two-Stage Fast Multi-Mutant Selection** (`ChimeraX-ESM_MSR/src/fast_doubles.py`) makes whole-protein discovery of doubles (`--order 2`, default) through 10-mutants (`--order 10`) practical in ~1 minute on a single GPU:

### How It Works

1. **Stage 1 — Fast Single WT Pass (`--mode singles --skip_reverse`)**:
   Runs one cached wild-type forward pass to score all $19L$ single mutants (`wt_lora_pred`) in seconds.
2. **Exact Best-First Top-$N$ Additive $k$-Mutant Selection (`--order 2..10`)**:
   - **Doubles (`--order 2`, default)**: Sorts the $S$ valid single mutants descending by `wt_lora_pred` and enumerates upper-triangular pairs $(i, j)$ ($0 \le i < j < S$, distinct positions) using a duplicate-free, visited-set-free monotone tree best-first max-heap in $O(N \log S)$ time and $O(S)$ heap memory (`top_n=1,000` in **0.006 s**, `top_n=100,000` in **0.094 s**, `top_n=1,000,000` in **0.922 s** on 2,014 singles).
   - **Higher-order multi-mutants (`--order 3..10`)**: Groups singles by residue position (eliminating same-position collisions) and runs an exact, duplicate-free two-level monotone-tree max-heap (or A\* clique branch-and-bound when `--distance_threshold` / `--min_seq_sep` is active), guaranteeing **exact descending order** of `stage1_additive_pred` $= \sum_{m=1}^{k} \text{score}_{m}$ with canonical ascending PDB residue ordering.
   - Supports pre-Stage-2 amino-acid exclusions (`--exclude_wt_cys/pro`, `--exclude_mut_cys/pro`), minimum sequence separation (`--min_seq_sep`), and optional pure-NumPy WT heavy-atom distance filtering (`--distance_threshold`, requiring all $\binom{k}{2}$ pairs to lie within the cutoff).
3. **Stage 2 — Dual-View WT+MT Rescoring (`--skip_additive --calculate_distances --skip_fix_noncanonical`)**:
   Passes the Top-$N$ candidates to `src/esm_msr/inference.py --input_csv` to obtain full dual-view `combined_pred`, mutant-context `mt_lora_pred`, authoritative 1× ensemble epistasis `epi_pred`, and minimum pairwise WT heavy-atom distance `dist` across all mutated sites.
4. **Re-Ranking & Unified Output CSV**:
   Merges Stage-1 singles and Stage-2 multi-mutants into a single unified `--output_csv`, re-ranking the multi-mutants descending by `combined_pred` and adding:
   - `stage1_additive_pred`: Stage-1 additive sum used for selection
   - `additive_rank`: 1-based rank before Stage-2 rescoring (`1..N`)
   - `full_rank`: 1-based rank after Stage-2 dual-view rescoring (`1..N`)
   - `rank_change`: `additive_rank - full_rank` (positive = promoted by epistasis/MT context)
   - `dist`: minimum pairwise WT heavy-atom distance in Ångströms

   On `CCDB_ECOLI.pdb` (Chain A, 101 aa, RTX 5090, `bfloat16`, `batch_size=32`), a full Top-1,000 doubles run completes in **65.9 s** total (29.7 s Stage 1 + 0.01 s selection from 1.84M raw pairs + 36.1 s Stage 2).

### GUI Controls (Tab 1 Mode 3)

Select **`3. Fast Top-N Multis (2-Stage):`** under **Screening Config -> Mutation Scope**:
- **`Order:`** (`2 (Doubles)` default, `3 (Triples)`, `4 (Quads)`, `5-mutants` through `10-mutants`) — number of simultaneous mutations per multi-mutant (`--order`).
- **`Top N:`** (`1–1,000,000`, default `1000`) — number of top additive multi-mutants forwarded to Stage-2 dual-view rescoring.
- **`Top M:`** (`1–12`, default `5`) — bidirectionally synced with Tab 2's **`Top M Pairs:`** spinbox; automatically applied when clicking **`Load Last Output`**.
- **`Filter Cys/Pro before Stage 2`** *(unchecked by default)* — passes `--exclude_wt_cys --exclude_wt_pro --exclude_mut_cys --exclude_mut_pro` before selection (any checked Tab 2 **`No WT/Mut Cys/Pro`** boxes are also forwarded, so `--exclude_mut_cys` is passed by default unless **`No Mut Cys`** is unchecked).
- **`Dist <=`** (`0.0–100.0` Å, default `10.0 Å`, *unchecked by default*) — optionally requires all pairs of mutated residues within each multi-mutant to lie within the specified WT heavy-atom distance. Leave unchecked to discover non-proximal stabilizing combinations.
- **`Positions:`** / **`Grab Selection`** / **`Invert (Except)`** from Mode 1 also apply to the Mode 3 Stage-1 scan. **`Inference View`** (in `Advanced Model Options`) is automatically disabled in Mode 3 because Stage 1 always uses WT-view and Stage 2 always runs the full dual-view pass.

### Standalone CLI Usage (`fast_doubles.py`)

You can run the two-stage pipeline directly from the command line without opening ChimeraX:

```bash
python ChimeraX-ESM_MSR/src/fast_doubles.py \
  --repo_dir /path/to/esm-msr \
  --pdb_file /path/to/protein.pdb \
  --code MYPROT \
  --chain A \
  --output_csv ./myprot_top1000_doubles.csv \
  --top_n 1000 \
  --checkpoint_path hf://sareeves96/esm-msr/lora_seed1.safetensors \
  --device cuda \
  --model_dtype bfloat16 \
  --batch_size 32
```

#### `fast_doubles.py` CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--repo_dir` | *(required)* | Path to the `esm-msr` repository root (must contain `src/esm_msr/inference.py`). |
| `--pdb_file` | *(required)* | Path to input PDB structure. |
| `--output_csv` | *(required)* | Destination path for the unified output CSV (Stage-1 singles + Stage-2 re-ranked doubles). |
| `--checkpoint_path` | `None` | Path to LoRA checkpoint (`.safetensors`, `.pt`, `.ckpt`) or HuggingFace URI (`hf://owner/repo[/subfolder][/file.safetensors]`). Optional when `--zero_shot` or `--sigma 0.0` is set. |
| `--backbone` | `None` | Optional base model override (`esm3_sm_open_v0`, `esmc_600m`, `esmc_300m`, `esmc_6b`). Auto-detected from checkpoint `hparams.yaml` when omitted. |
| `--zero_shot` | `False` | Canonical zero-shot preset for the selected base model (independent masking, calibration disabled, plus `pLDDT=one` on ESM3; no checkpoint required). |
| `--code` | `protein` | Protein code identifier written into CSV rows. |
| `--chain` | `A` | Target PDB chain ID. |
| `--top_n` | `1000` | Number of top additive multi-mutants to rescore (`1` to `1,000,000`). |
| `--order` | `2` | Multi-mutant order $k$ (number of simultaneous mutations per variant, `2` = doubles through `10` = 10-mutants). |
| `--lora_config` | `None` | Optional path to `lora_config.json`. |
| `--hparams_path` | `None` | Optional path to `hparams.yaml` (auto-detected beside checkpoint if omitted). |
| `--base_model_loc` | `None` | Optional local base weights directory (ESM3/ESMC `data/weights/*.pth` root or ESMC-6B snapshot folder). |
| `--device` | `cuda` | Torch device (`cuda`, `cuda:0`, `mps`, `cpu`). |
| `--model_dtype` | `bfloat16` | Precision: `float32`, `bfloat16`, or `float16`. |
| `--batch_size` | `16` | Inference batch size. |
| `--sigma` | `1.0` | Tied LoRA α multiplier preserving the WT:MT alpha ratio (`1.0` = fine-tuned model; `0.0` = zero-LoRA control). |
| `--lora_alpha_wt` / `--lora_alpha_mt` | `None` | Direct per-head WT / MT LoRA α overrides (decoupled from tied `--sigma`). |
| `--mask_strategy` | `None` | Optional symmetric override: `none` (unmasked), `marginal`, or `independent`. |
| `--mask_strategy_wt` / `--mask_strategy_mt` | `None` | Optional per-head WT / MT masking overrides (`none`, `marginal`, `independent`). |
| `--plddt_mode` | `None` | Optional pLDDT conditioning override: `zero`, `one`, or `infer`. |
| `--disable_calibration` | `False` | Bypass WT/MT affine calibration heads (return raw log-odds). |
| `--cal_scale_wt` / `--cal_bias_wt` / `--cal_scale_mt` / `--cal_bias_mt` | `None` | Optional manual WT / MT affine calibration overrides (incompatible with `--disable_calibration` / `--zero_shot`). |
| `--screen_residues` | `None` | Comma-separated PDB residue positions for Stage-1 screening (mutually exclusive with `--screen_residues_except`). |
| `--screen_residues_except` | `None` | Comma-separated PDB residue positions to exclude from Stage-1 screening. |
| `--skip_fix_noncanonical` | `False` | Skip PDBFixer non-canonical residue replacement in Stage 1. |
| `--distance_threshold` | `None` | Optional max WT heavy-atom distance (Å) for double-mutant pairing. |
| `--exclude_wt_cys` / `--exclude_wt_pro` | `False` | Exclude wild-type Cysteine / Proline positions before Stage-2 pairing. |
| `--exclude_mut_cys` / `--exclude_mut_pro` | `False` | Exclude mutations to Cysteine / Proline before Stage-2 pairing. |
| `--min_seq_sep` | `1` | Minimum sequence index separation `|res_i - res_j|` between paired residues. |
| `--backbone_mutation` | `None` | Optional PDB-numbered fixed backbone mutation(s) (e.g. `A12C:D15E`); fixed positions are automatically locked out of Stage-1 screening. |
| `--backbone_ref` | `background` | Reference state for `--backbone_mutation`: `background` (mutated bg $\Delta\Delta G(M \mid B)$) or `wt` (original WT compound $\Delta\Delta G(B+M)$). |
| `--keep_intermediates` | `False` | Retain intermediate Stage-1/Stage-2 CSVs in `<output_stem>_fast_doubles_work/`. |

---

## Categorical Pair Visualization (`Top-M Ranked Pairs`)

### Why Categorical Pair Identity Coloring Instead of Energy Coloring?

When screening double mutants without a tight distance cutoff, the highest-scoring pairs are **predominantly non-proximal** across the 3D fold (for example, on `CCDB_ECOLI`, 84.2% of Top-1,000 pairs are $\ge 8$ Å apart with a median distance of `15.4 Å`) and all sit within a narrow stabilizing ΔΔG band. Coloring top pairs on a continuous stability ramp makes every mutation look nearly the same shade — you cannot tell at a glance which two distant residues belong to the same double mutant.

**`Top-M Ranked Pairs`** solves this by dedicating color to **pair identity**:

- **Okabe–Ito + Tol Colorblind-Safe Categorical Palette**: Ranks `#1`–`#6` use the classic Okabe–Ito palette (`#0072B2` Blue, `#D55E00` Vermilion, `#009E73` Bluish green, `#CC79A7` Reddish purple, `#E69F00` Orange, `#56B4E9` Sky blue), extended to 12 pairs with high-contrast Tol hues (`#332288`, `#882255`, `#44AA99`, `#AA4499`, `#117733`, `#999933`).
- **Neutral Matte Backdrop & Publication Lighting**: Renders the target chain as a neutral light-grey ribbon (`#D8DCE2` at 35% transparency) and, with **`Pub Lighting`** enabled, applies a clean white background, `lighting soft`, and subtle outlines (`graphics silhouettes true width 1.5`).
- **Per-Pair Clones & Anchor Highlights**: Each ranked pair gets its own ribbon-hidden mutant clone (`*_pair_<rank>`) with `swapaa` sidechain sticks (`stickRadius 0.25`; Glycine `CA` spheres at `0.45`), pair-colored carbons + `byhetero` heteroatoms (N/O/S remain chemically legible), and opaque pair-colored anchor segments on the WT cartoon.
- **`Disjoint residues` Deduplication**: Enabled by default so a single dominant "hub" mutation (e.g., `E79C` appearing in 9 of the top 10 raw CcdB doubles) cannot monopolize all Top-$M$ slots; every displayed pair occupies two distinct residue positions.
- **Subtle Connectors, 3D Labels & On-Canvas 2D Legend**:
  - **`Connectors:`** draws optional Cα–Cα pseudobonds in a dedicated `"ESM-MSR Ranked Pairs"` `PseudobondGroup` (`Dashed (Subtle)` default, `None (Labels Only)`, or `Solid`).
  - **`3D Labels`** places concise color-matched `#<rank> <mut>` labels on each mutated residue.
  - **`2D Legend`** places a stacked top-left `2dlabels` summary (`esm_msr_leg_hdr`, `esm_msr_leg_1..M`) reporting rank, pair notation, combined ΔΔG, optional epistasis, and heavy-atom distance.
- **Single-Pair Spotlighting**: Select any pair in the **`Ranked Results`** table and click **`Isolate Pair`** (or run `esm_msr pairs ... isolate <rank>`) to hide all other pair clones, connectors, and legend rows, highlight only that pair's WT anchor segments, and smoothly zoom the camera (`view ... pad 0.35`). Click **`Show All`** to restore all rendered pairs.

---

## Complete UI Reference

The plugin window (**ESM-MSR Predictor & Visualizer**) is organized into two vertically scrollable tabs (`QScrollArea`) above a shared global action bar and status footer.

### Tab 1: `Execution / IO`

#### Local Path Configuration

| Control | Description & Behavior |
|---|---|
| **`Base Repo Dir:`** (`Browse...`) | Root directory of your `esm-msr` checkout (must contain `src/esm_msr/inference.py`). Automatically scraped on first launch from ChimeraX's bundle install metadata (`direct_url.json`), editable checkout path, or common local folders (`~/esm-msr*`, `~/Downloads/esm-msr*`). All relative user paths in Tab 1 resolve against this directory, and `<Base Repo Dir>/src` is prepended to `PYTHONPATH` for inference subprocesses. |
| **`Python Env:`** (`Setup...`, `Auto-Detect`, `Browse...`) | Python interpreter used to launch inference. On startup, automatically selects any ready `[esm_msr, esm, torch]` environment on disk; if none is found, displays a non-blocking **`One-Click Setup...`** banner right below. Click **`Setup...`** anytime to open the GUI environment installer (`setup_env.py`, using ChimeraX's bundled Python 3.11 + auto-detected GPU/CPU PyTorch backend). Also accepts direct `python`/`python.exe` paths, venv/conda folders, conda env names, or blank for system `PATH`. |
| **`Auto-Detect`** & **`Detected:`** dropdown | Disk-only environment scanner (zero subprocesses, ~25 ms) checking `CONDA_PREFIX`, `VIRTUAL_ENV`, `~/.conda/environments.txt`, standard conda/mamba/miniforge/micromamba roots, repo-local virtualenvs (`msr_venv`, `.venv`, `venv`, `env`), and `~/.esm_msr/msr_venv`. Tags environments with `[esm_msr, esm, torch]`, ranks complete ESM-MSR environments first, auto-selects the top match, and reveals the **`Detected:`** dropdown to switch between discovered environments. |
| **`Output CSV:`** (`Browse...`) | Destination file passed via `--output_csv`. Defaults to `<Base Repo Dir>/example_inference.csv`. Missing parent directories are created automatically. |
| **`Base Weights:`** (`Browse...`) | Optional local folder containing ESM3/ESMC weights (`data/weights/*.pth` root or an ESMC-6B snapshot directory, passed via `--base_model_loc`). Leave blank to use the standard HuggingFace cache (populated automatically on Run or via the **`Download`** button under Model Configuration Files). |

#### Compute Environment

| Control | Options / Range | CLI Flag & Notes |
|---|---|---|
| **`Device:`** | `cuda`, `cuda:0`, `cuda:1`, `mps`, `cpu` | `--device`. Defaults to `cuda` when an NVIDIA GPU is detected, and `cpu` on macOS/CPU-only hosts (`mps` is opt-in/experimental for ESM3). |
| **`Model Precision (dtype):`** | `float32` *(default)*, `bfloat16`, `float16` | `--model_dtype`. `float32` works on CPU & GPU; `bfloat16` is faster and uses less VRAM on Ampere+ CUDA GPUs; `float16` suits older GPUs. |
| **`Batch Size:`** | `1–512` *(default `1`)* | `--batch_size`. Defaults to `1` for memory safety on CPU/laptops (no slowdown on WT-view singles); raise to `16–32` on CUDA GPUs for faster double-mutant or zero-shot runs. |
| **`Keep model cached`** | Unchecked *(default OFF)* / Checked | Opt-in persistent inference worker (`model_worker.py`) that caches the loaded model, prepared structure, and unmasked WT pass between runs across all four modes. When enabled, reveals **`Idle:`** (`RAM offload (free VRAM)` default on GPU/MPS, or `Keep on device`), **`Timeout:`** (`0–120 min`, default `10 min`; `0 = Never`), a live status line, and an **`Unload`** button. Automatically shuts down when the tool closes or when unchecked. |

#### Model Configuration Files

| Control | Description & Behavior |
|---|---|
| **`Base Model:`** + **`Download`** | Selects the pretrained backbone: `Auto (from checkpoint)` *(default)*, `ESM3-small-open (1.4B, structure + seq)`, `ESMC-600M (600M, seq-only)`, or `ESMC-6B (6B, seq-only)`. A live status line right below displays whether the selected model is cached locally on disk (plus a `bfloat16` VRAM recommendation for `ESMC-6B`). Click **`Download`** to pre-fetch weights into the HuggingFace cache (`python -m esm_msr.downloads base --backbone ...`) with live progress in the status bar and log console, or leave it to auto-download on first run. When an ESMC sequence-only model is active, `pLDDT Mode` is automatically disabled and omitted from CLI arguments. |
| **`Checkpoint:`** (`HF LoRAs...`, `Browse...`) | Path to a local LoRA checkpoint (`.safetensors` or `.ckpt`) or a HuggingFace URI (`hf://sareeves96/esm-msr/lora_seed1.safetensors`), passed via `--checkpoint_path`. Defaults to `hf://sareeves96/esm-msr/lora_seed1.safetensors` (or local `LoRA_models/esm-msr/lora_seed1.safetensors` if already downloaded). Click **`HF LoRAs...`** to open the built-in HuggingFace LoRA browser/downloader (defaults to [`sareeves96/esm-msr`](https://huggingface.co/sareeves96/esm-msr) and supports any custom `owner/repo` with automatic subfolder/seed discovery, local `Use Existing` detection, and automatic selection into **`Checkpoint:`** upon completion). Editing or browsing a new checkpoint clears `LoRA Config` so the sibling `hparams.yaml` is picked up cleanly. |
| **`LoRA Config:`** (`Browse...`) | Optional `.json` (`--lora_config`) or `.yaml`/`.yml` (`--hparams_path`). Leave blank to auto-detect `hparams.yaml` in the checkpoint's directory. An inline red warning banner alerts you if either file is missing or if the selected `Base Model` does not match the checkpoint's `hparams.yaml` backbone. |

> **Zero-Shot Pretrained Base Model vs. Manual `σ = 0` Control**:
> - **Standard Zero-Shot (Recommended)**: Pick any **`Base Model:`** (`ESM3-small-open`, `ESMC-600M`, or `ESMC-6B`) and check **`Zero-shot (pretrained base model)`** under **Screening Parameters** (works in all 4 modes). This omits checkpoints/configs and locks `Sigma (σ) = 0.0`, `Mask Strategy = independent`, calibration heads disabled, and `pLDDT Mode = one` on ESM3 (`--zero_shot --sigma 0.0 --mask_strategy independent --disable_calibration`, plus `--plddt_mode one` on ESM3 and `--backbone <selected>` when set). Unchecking restores all controls back to their defaults.
> - **Custom / Non-Standard Controls**: Leave **`Zero-shot (pretrained base model)`** unchecked and configure **`Sigma (σ)`**, **`Mask Strategy`**, and **`▸ Advanced Model Options`** manually. Setting `Sigma (σ) = 0.0` manually without checking `Zero-shot` displays an inline warning noting which non-standard settings (e.g. active calibration heads, `pLDDT = zero`, or unmasked scoring) remain active.

#### Screening Config

- **`Target Selection`** *(synced bidirectionally with Tab 2)*:
  - **`Target Model:`** + **`Refresh`** — lists open ChimeraX atomic `Structure` models (automatically excluding ESM-MSR generated mutant clones). For NMR ensembles, choose the specific submodel you want to score.
  - **`Chain:`** — editable dropdown auto-populated from the selected model's chains.
  - **`Backbone Muts:`** + **`Ref:`** — optional PDB-numbered mutations to fix on the target (colon- or comma-separated, e.g. `A12C:D15E` or `G-2A,A15AC`), validated live against the open structure and active scope. Fixed positions are locked (automatically excluded in Modes 1 and 3; overlaps rejected in Modes 2 and 4).
    - **`Mutated bg (ΔΔG|B)`** *(default)*: applies $B$ to the target reference sequence ($S_0 \to S_0 + B$) while keeping wild-type 3D backbone coordinates (`--backbone_mutation`), scoring additional mutations $M$ as conditional $\Delta\Delta G(M \mid B)$ — fast 1-pass WT-view singles already capture conditional interactions with $B$.
    - **`Original WT (B+M)`**: keeps the original WT $S_0$ and prepends $B$ to every evaluated variant (`B:M`), scoring total $\Delta\Delta G(B+M)$ relative to original WT and directly reporting epistasis between $B$ and single additional mutations (`Auto` Inference View switches Mode 1 singles to Dual-view automatically because WT-view alone is strictly additive). Tab 2 automatically projects `|B|+1` rows onto `Singles` & `2D Heatmap` and excludes fixed positions from `Disjoint residues` / `Max Interactions / Pos` limits so Top-$M$ and `MT epistasis` display all top interacting partners of $B$.
- **`Mutation Scope (Mutually Exclusive)`** — selecting one radio disables the controls for the other three:
  1. **`1. Full Screen:`**
     - Mode dropdown: `singles` (site-saturation mutagenesis) or `singles+doubles` (singles + double-mutant epistasis) (`--mode`).
     - **`Invert (Except)`**: switches `--screen_residues` to `--screen_residues_except` (shared with Mode 3).
     - **`Positions:`** + **`Grab Selection`**: comma-separated PDB residue positions (supports negative indices and insertion codes such as `-2,15A`; leave blank to screen all residues; shared with Mode 3 Stage-1). **`Grab Selection`** reads currently selected atoms restricted strictly to the chosen `Target Model` and `Chain`, preserving insertion codes.
     - **`Filter doubles by WT heavy-atom distance (Å):`** + spinbox (`0.0–100.0`, default `6.0`): enabled only when `singles+doubles` is selected. When checked, passes `--distance_threshold <val> --calculate_distances` (otherwise `--distance_threshold -1`).
  2. **`2. Direct Mutations:`** + text field: passes `--mutations <list>` for comma-separated PDB-numbered mutations (e.g., `A12C,A12C:D15E`).
  3. **`3. Fast Top-N Multis (2-Stage):`**
     - **`Order:`** (`2 (Doubles)` default through `10-mutants`), **`Top N:`** (`1–1,000,000`, default `1000`), and **`Top M:`** (`1–12`, default `5`, synced with Tab 2).
     - **`Filter Cys/Pro before Stage 2`** & optional **`Dist <=`** (`0.0–100.0` Å, default `10.0 Å`, off by default).
     - Invokes `ChimeraX-ESM_MSR/src/fast_doubles.py --order <k>`, streams stage progress into the status bar and log console, and auto-switches to **`Top-M Ranked Pairs`** upon **`Load Last Output`**.
  4. **`4. Combinatorial Screen:`**
     - **`Positions:`** + **`Grab Selection`** *(required; at least 2 comma-separated PDB residue positions, supporting negative indices and insertion codes)*. Specifying **more than 4 positions** displays an exponential-cost warning (and asks for confirmation before launching Deterministic runs).
     - **`Strategy:`** — **`Deterministic (Exhaustive)`** evaluates all non-WT combinations across orders $1 \dots m_{\max}$ (`20^k - 1` when **`Max Muts:`** is left at `All (k)`), or **`Heuristic (MCMC)`** runs batched parallel Metropolis–Hastings sampling over all 20 amino acids (including WT reversion) with adjustable **`Temp (T):`** (default `0.50` kcal/mol; `0.00` = greedy hill climbing), **`Steps:`** (default `200`), **`Chains:`** (default `8`), and **`Seed:`** (default `42`).
     - **`Max Muts:`** (`All (k)` default, or `1–50`) — optional cap on simultaneous mutations per variant (Hamming order $1 \dots m_{\max}$; honored in both Deterministic and MCMC with exact Hastings boundary correction).
     - **`Exclude Mut Cys/Pro`** — blocks substitutions *to* Cys/Pro while retaining all explicitly selected wild-type positions.
     - Invokes `ChimeraX-ESM_MSR/src/combinatorial_screen.py`, respects **`Inference View`** (dual-view by default, or WT-only `--skip_reverse`), and auto-switches to **`Top-M Ranked Pairs`** upon **`Load Last Output`**.
- **`Screening Parameters`**:
  - **`Zero-shot (pretrained base model)`** *(unchecked by default)* — canonical zero-shot preset passing `--zero_shot --sigma 0.0 --mask_strategy independent --disable_calibration` (plus `--plddt_mode one` for ESM3 and `--backbone <selected>` when `Base Model` is set; omits checkpoint/config; works across Modes 1–4). Automatically locks all governed controls and restores defaults when unchecked.
  - **`Mask Strategy:`** — `Checkpoint default` (omits `--mask_strategy` so inference uses `hparams.yaml`), `none (unmasked)`, `marginal`, or `independent`.
  - **`Sigma (σ):`** (`0.0–100.0`, step `0.1`, default `1.0`) — passes `--sigma`, scaling both WT and MT LoRA α together at their trained ratio (`1.0` = trained ESM-MSR model; `0.0` = zero-LoRA with inline warning when `Zero-shot` is unchecked).
  - **`Replace non-canonical residues`** *(checked by default)* — runs PDBFixer replacement (e.g. `MSE -> MET`) prior to inference. Uncheck to pass `--skip_fix_noncanonical`.
  - **`▸ Advanced Model Options`** *(collapsible, collapsed by default)*:
    - **`Inference View:`** — `Auto (WT-view singles / Dual-view doubles)` *(default; disabled in Mode 3)* passes `--skip_reverse` automatically for `Full Screen: singles` (single cached WT forward pass) and runs full Dual-view (`WT + MT`) for `singles+doubles`, `Direct Mutations`, and `Combinatorial Screen`. Switch to **`Force Dual-view (WT + MT)`** to also run the MT pass on singles, or **`Force WT-view only (--skip_reverse)`** for fast additive approximations on doubles or combinatorial screens.
    - **`pLDDT Mode:`** — `Checkpoint default`, `zero (zeros)`, `one (1.0 on finite coords)`, or `infer (from PDB)` (`--plddt_mode`).
    - **`Enable calibration heads`** *(checked by default)* — uncheck to pass `--disable_calibration` and output raw log-odds.
    - **`Override per-head masking (WT / MT)`** — disables symmetric `Mask Strategy` and unlocks independent **`WT Mask`** (`--mask_strategy_wt`) and **`MT Mask`** (`--mask_strategy_mt`) dropdowns.
    - **`Override per-head LoRA α (replaces tied σ)`** — disables tied `Sigma (σ)` and unlocks independent **`WT α`** (`--lora_alpha_wt`) and **`MT α`** (`--lora_alpha_mt`) spinboxes (pre-populated from the active checkpoint's `hparams.yaml`).
    - **`Override calibration parameters (WT / MT scale & bias)`** *(opt-in; disabled when calibration heads are disabled)* — unlocks manual **`WT Scale`**, **`WT Bias`**, **`MT Scale`**, and **`MT Bias`** overrides (`--cal_scale_wt`, `--cal_bias_wt`, `--cal_scale_mt`, `--cal_bias_mt`).

#### Collapsible In-Panel Log Console

- **`▸ Show Log Console`** / **`▾ Hide Log Console`**: collapsed by default to keep Tab 1 compact. Clicking reveals a dark monospace log console (2,000-line ring buffer, auto-scrolling) displaying the run header, working directory, full shell-quoted launch command, `[Stage 1/2]` / `[Selection]` / `[Stage 2/2]` banners, and live subprocess stdout/stderr.
- **`Clear`** & **`Copy`**: visible when the console is expanded to clear the buffer or copy the full log to your system clipboard.

---

### Tab 2: `Visualization`

- **CSV Summary Banner** *(top)*: Displays the loaded CSV filename, active chain (or available chains), number of unique single mutations and positions, number of double mutations (if present), `2-stage` badge for unified fast-doubles CSVs, single-mutant score range (`[min, max]` kcal/mol), and any auto-fallback or chain-mismatch notice.
- **`Target Configuration (Synced with Screening)`**: **`Target Model:`**, **`Refresh`**, and **`Chain:`** (kept in sync with Tab 1).
- **`Display Mode and Priority`**:
  - **`Mode:`**
    - `Singles`: Builds one clone (`*_singles_viz`) with the highest-scoring passing single mutant (`swapaa`) at each position, colored using the active **`Palette:`** and range.
    - `WT epistasis`: Filters double or higher-order multi-mutants to Alanine/Glycine truncations (`X -> A` for non-Ala WT; `A -> G` for Ala WT at every mutated site), maps additive truncation scores onto native WT sidechains (disabling the `WT:` ghost styling row while honoring the `Mutant:` styling row), and renders epistasis pseudobonds (1 edge for doubles; Prim's MST $k-1$ sidechain links for $k \ge 3$).
    - `MT epistasis`: Packs selected double or higher-order multi-mutants into minimal non-conflicting clone layers (`*_epi_layer_0`, `*_epi_layer_1`, ...) so overlapping mutations at the same residue do not collide, and connects interacting sidechains with epistasis pseudobonds (1 edge for doubles; Prim's MST $k-1$ sidechain links for $k \ge 3$).
    - `Top-M Ranked Pairs`: Renders the Top-$M$ double or higher-order multi-mutants with Okabe–Ito categorical colors, neutral matte backdrop, optional connectors ($k-1$ MST links for $k \ge 3$), 3D labels, and a stacked 2D legend.
    - *`WT epistasis` and `MT epistasis` are automatically disabled if the CSV lacks multi-mutants or epistasis columns; `Top-M Ranked Pairs` is enabled whenever multi-mutants ($k \ge 2$) are present.*
  - **`Select Pairs By:`** *(epistasis modes)*: `Epistasis` or `Stability` (`combined_pred`).
  - **`Display Priority:`** *(epistasis and `Top-M Ranked Pairs` modes)*: `High score`, `Low score`, or `Magnitude` (`|score|`).
  - **`Epistasis Metric:`** *(epistasis and `Top-M Ranked Pairs` modes)*: `epi_pred (1× ensemble)` *(default when present)* or `combined_dddg_pred`. Unavailable metrics are disabled automatically.
- **`Top-M Ranked Pairs Settings`** *(visible only when `Mode:` is `Top-M Ranked Pairs`)*:
  - **`Top M Pairs:`** (`1–12`, default `5`, bidirectionally synced with Tab 1 `Visualize Top M:`).
  - **`Rank By:`** — `Combined ΔΔG` (`combined_pred`), `Epistasis` (`epi_score`), `Stage-1 Additive` (`stage1_additive_pred`), or `Rank Gain (ΔRank)` (`rank_change`).
  - **`Connectors:`** — `Dashed (Subtle)` *(default)*, `None (Labels Only)`, or `Solid`.
  - Checkboxes: **`Disjoint residues`** *(default on)*, **`3D Labels`** *(default on)*, **`2D Legend`** *(default on)*, **`Pub Lighting`** *(default on)*.
- **`Color Scale & Export`**:
  - **`Palette:`** — five verified zero-network color scales applied consistently to 3D mutant sidechains, backbone ribbons (`color byattribute r:esm_msr_score`), epistasis pseudobonds, the ChimeraX `key` colorbar, and 2D heatmap exports:

    | Palette Label | CLI Key | Type | ChimeraX Stops (Destabilizing → Stabilizing) | Matplotlib Colormap |
    |---|---|---|---|---|
    | `Purple–White–Green (PRGn, Colorblind-Safe)` *(default)* | `purple_white_green` | Diverging | `#762a83:#f7f7f7:#1b7837` | `PRGn` |
    | `Blue–White–Red (Classic)` | `blue_white_red` | Diverging | `blue:white:red` | `RdBu_r` |
    | `Brown–White–Teal (BrBG, Colorblind-Safe)` | `brown_white_teal` | Diverging | `#8c510a:#f5f5f5:#01665e` | `BrBG` |
    | `Viridis (Perceptually Uniform)` | `viridis` | Sequential | `#440154:#3b528b:#21918c:#5ec962:#fde725` | `viridis` |
    | `Cividis (Colorblind-Safe Sequential)` | `cividis` | Sequential | `#00204c:#414d6b:#7c7b78:#bcaf6f:#ffea46` | `cividis` |

  - **`Auto Range`** *(checked by default)* — automatically sets symmetric 98th-percentile bounds `[-b, +b]` for diverging palettes or `[p2, p98]` for sequential palettes. Uncheck to unlock manual **`Min:`** and **`Max:`** spinboxes (`-20.0` to `+20.0`, step `0.5`, defaults `-3.0` / `+3.0`).
  - **`Export 2D Heatmap...`** — saves a 20 × $L$ single-mutant ΔΔG landscape heatmap (`.png`, `.pdf`, or `.svg`, 200 DPI) grouped by amino-acid physicochemical class (`Charged: D E K R H | Polar: N Q S T | Aliphatic: A V I L M | Aromatic: F Y W | Special: C G P`), with wild-type residue identities along the top axis (auto-strided on very long proteins > ~400 aa), wild-type diamond markers (`◆`), gray missing/WT cells, and the currently selected palette and range.
  - **`Export Pair Card...`** — saves a publication-ready legend card (`.png`, `.pdf`, or `.svg`, 200 DPI) for the Top-$M$ double-mutant pairs showing each pair's categorical swatch, `#rank`, `mut1 + mut2`, `Combined ΔΔG`, and (when present in the CSV) `Stage-1 Add.`, `Epistasis`, `ΔRank`, and `Dist (Å)`.
- **`Ranked Results`** *(interactive table)*:
  - **`Filter mutation / residue...`** — instant substring filter on mutation strings or residue numbers (e.g. `A12V`, `E79`, `45`).
  - **`View:`** — `Auto` (follows active `Mode:`), `Ranked Pairs`, `All Singles`, or `All Doubles`.
  - **`Isolate Pair`** & **`Show All`** — spotlight the currently selected Top-$M$ pair row in 3D or restore all rendered pairs.
  - **Sortable Table** (up to 200 visible rows with row count indicator):
    - *Ranked Pairs / All Doubles columns*: `Rank` (with Okabe–Ito color swatch icon in `Ranked Pairs`), `Mutation`, `ΔΔG`, `Epistasis`, `Stage-1`, `ΔRank`, `Dist (Å)`.
    - *All Singles columns*: `Rank`, `Mutation`, `Pos`, `ΔΔG`, `WT`, `MT`.
    - All numeric columns sort numerically (missing values sorted last). Clicking any row selects the residue(s) on the target model and focuses the ChimeraX camera (`view #<id>/<chain>:<pos> pad 0.35`).
- **`Global Filters`**:
  - **`No WT Cys`**, **`No WT Pro`**, **`No Mut Cys`** *(checked by default)*, **`No Mut Pro`** — exclude mutations with wild-type or mutant Cysteine (`C`) or Proline (`P`). `No Mut Cys` is enabled by default to filter out false positives from MegaScale protease-assay cysteine over-stabilization bias (uncheck to inspect or engineer cysteines).
- **`Score Selection (Additive Base)`**:
  - **`Dual-view predictions (recommended; required for epistasis)`** (`combined_pred`)
  - **`WT LoRA predictions (additive)`** (`wt_lora_pred`)
  - **`MT LoRA predictions (not recommended)`** (`mt_lora_pred`)
  - When a CSV generated with `--skip_reverse` is loaded, `combined_pred` and `mt_lora_pred` are automatically disabled and `WT LoRA predictions (additive)` is auto-selected. On unified two-stage fast-doubles CSVs, Stage-1 singles automatically use `wt_lora_pred` while Stage-2 doubles use `combined_pred`.
- **`Global Thresholds and Networks (kcal/mol, positive = stabilizing)`**:
  - **`Pos Threshold:`** (`0.0–1000.0`, default `0.5` in `Singles` mode; `0.0` in epistasis modes) & **`Neg Threshold:`** (`-1000.0–0.0`, default `-10.0` in `Singles` mode; `0.0` in epistasis modes) — displays mutations/pairs satisfying `score >= Pos Threshold` **or** `score <= Neg Threshold`. (The `Singles` defaults `0.5 / -10.0` show stabilizing variants with ΔΔG ≥ +0.5 kcal/mol; raise `Neg Threshold` toward `0.0` to include destabilizing variants, or set `Pos Threshold` to `10.0` to view only destabilizing variants.)
  - **`Non-Target Chain Transp %:`** (`0–100`, default `90`) & **`Hide Fully`** — dims or hides chains other than `Chain:` in the active model.
  - **`Max Interactions / Pos:`** (`1–20`, default `1`, epistasis modes only) — caps the number of epistasis pseudobonds incident on any single residue position; undirected residue pairs are deduplicated.
  - **`Color Backbone by Highest Additive ΔΔG`** *(enabled in `Singles` and `WT epistasis`)* — colors the target chain ribbon by each residue's best single-mutant ΔΔG using `color byattribute r:esm_msr_score` with the active palette.
  - **`Nearby atoms within:`** + spinbox (`0.0–50.0` Å, default `3.0` Å) + **`Exclude backbone`** *(checked by default)* — highlights wild-type contacting atoms and residues within the specified radius of displayed mutant sidechains (automatically including `CA` for Glycine mutants) without modifying your ChimeraX selection.
- **`Rendering and Styling`**:
  Six-column table (`Element`, `Color (name/#hex)`, color-picker swatch button, `Style`, `Transp %`, `Hide`) for four structural elements:

  | Element | Default Color | Default Style | Default Transp % | Default Hide | Notes |
  |---|---|---|---|---|---|
  | **`WT:`** | `white` | `stick` | `100` | Checked | Native "ghost" WT sidechains for geometric comparison (disabled in `WT epistasis` and `Top-M Ranked Pairs`). |
  | **`Mutant:`** | *(blank = score)* | `stick` | `0` | Unchecked | Leave blank to color carbons by additive ΔΔG score using the selected `Palette:`; enter a color name / `#hex` or click the swatch button to override. |
  | **`Near Atom:`** | `orange` | `ball` | `0` | — | Contacting WT atoms within the distance cutoff (enabled when `Nearby atoms within:` is checked). |
  | **`Near Res:`** | `grey` | `stick` | `80` | Unchecked | Full residues containing contacting WT atoms (enabled when `Nearby atoms within:` is checked). |

  Non-carbon atoms (`~C`) are automatically colored by element (`byelement`). Epistasis pseudobonds in `"ESM-MSR Epistasis"` also follow the active `Palette:`, with radius (`0.05–0.40` Å) and opacity scaling continuously with score magnitude above the threshold alongside a ChimeraX `key` colorbar in the lower-left corner.

---

### Global Action Bar & Status Footer

- **Row 1**:
  - **`Run Prediction Script`** — validates all inputs before creating temporary files, exports the active target model if needed, and starts `inference.py` or `fast_doubles.py`. Switches to a red **`STOP`** button while running.
  - **`Load CSV`** — opens a file dialog (defaulting to the last completed output directory when available) to load and visualize any ESM-MSR prediction CSV.
  - **`Load Last Output`** — one-click shortcut (enabled whenever a finished run output or the configured `Output CSV` exists on disk) that switches to Tab 2 (auto-selecting `Top-M Ranked Pairs` after a Mode 3 or Mode 4 run) and loads the file immediately.
- **Row 2**:
  - **`Update Visualization`** — re-parses the currently loaded CSV and refreshes the 3D scene and `Ranked Results` table using the current Tab 2 settings and selected `Chain`.
  - **`Reset / Clear Viz`** — closes all ESM-MSR generated mutant clones, deletes only the `"ESM-MSR Epistasis"` and `"ESM-MSR Ranked Pairs"` pseudobond groups and `esm_msr_leg_*` 2D legend labels, and resets the target model to a clean white ribbon without disturbing other open models or user pseudobonds.
- **Footer**:
  - Compact **`QProgressBar`** (indeterminate during model loading, determinate `0–100%` on `tqdm` output across Stage 1 and Stage 2).
  - Color-coded **`Status:`** label (`info`, green `success`, amber `warning`, red `error`).
  - **`Predicted output file:`** label showing the most recent run output filename.

---

## Native ChimeraX CLI Commands Reference

Six native ChimeraX commands are registered in `bundle_info.xml` and `src/commands.py`. All commands work identically in an interactive ChimeraX session (staying in sync with the GUI panel if open) **and** in headless scripted sessions (`chimerax --offscreen --script ...` or `.cxc` command scripts).

### Command Summary

#### 1. `esm_msr open`
Open or raise the **ESM-MSR Predictor & Visualizer** GUI panel.
```
esm_msr open
```

#### 2. `esm_msr load`
Load an ESM-MSR prediction CSV and visualize it on the target structure.
```
esm_msr load <csv_path> [model <models>] [chain <str>] [mode <str>]
```
- `csv_path` *(required, file path)*: Path to an ESM-MSR prediction CSV.
- `model` *(optional, ChimeraX model spec, e.g. `#1`)*: Target atomic structure (defaults to first non-clone atomic structure).
- `chain` *(optional, string)*: Target chain ID (e.g. `A`).
- `mode` *(optional, string)*: `Singles` *(default)*, `WT epistasis`, `MT epistasis`, or `Top-M Ranked Pairs` (also accepts short aliases `singles`, `epistasis`, `pairs`).

#### 3. `esm_msr visualize`
Re-render the currently loaded CSV with a custom mode, color palette, score bounds, or thresholds.
```
esm_msr visualize [mode <str>] [palette <str>] [minScore <float>] [maxScore <float>] [posThreshold <float>] [negThreshold <float>]
```
- `mode`: `Singles`, `WT epistasis`, `MT epistasis`, or `Top-M Ranked Pairs`.
- `palette`: `purple_white_green` (or `PRGn`, default), `blue_white_red` (or `RdBu_r`), `brown_white_teal` (or `BrBG`), `viridis`, or `cividis`.
- `minScore`, `maxScore`: Manual colormap bounds (omit both for automatic 98th-percentile scaling).
- `posThreshold`, `negThreshold`: Score display thresholds in kcal/mol (defaults `0.5` / `-10.0` in `Singles` mode; `0.0` / `0.0` in epistasis modes).

#### 4. `esm_msr pairs`
Render publication-grade **Top-M Ranked Pairs** with Okabe–Ito categorical pair coloring, subtle connectors, 3D labels, and 2D legend.
```
esm_msr pairs <csv_path> [model <models>] [chain <str>] [topM <int>] [sortBy <str>] [diverse <bool>] [connectors <str>] [labels <bool>] [legend <bool>] [pubLighting <bool>] [isolate <int>]
```
- `csv_path` *(required, file path)*: Path to a two-stage fast-doubles or `singles+doubles` CSV.
- `model` *(optional)*: Target atomic model (e.g. `#1`).
- `chain` *(optional)*: Target chain ID.
- `topM` *(int, default `5`, range `1–12`)*: Number of ranked pairs to display.
- `sortBy` *(string, default `combined_pred`)*: Ranking metric — `combined_pred` (`combined`, `stability`, `ddg`), `epi_score` (`epi`, `epi_pred`, `epistasis`), `stage1_additive_pred` (`stage1`, `additive`), or `rank_change` (`rank_gain`, `drank`).
- `diverse` *(bool, default `true`)*: Enforce disjoint residue positions across displayed pairs.
- `connectors` *(string, default `dashed`)*: `dashed`, `none`, or `solid`.
- `labels` *(bool, default `true`)*: Draw color-matched 3D `#<rank> <mut>` residue labels.
- `legend` *(bool, default `true`)*: Draw stacked top-left 2D legend (`esm_msr_leg_*`).
- `pubLighting` *(bool, default `true`)*: Apply white background, soft lighting, and silhouettes.
- `isolate` *(optional int)*: Spotlight only pair `#<rank>` (1-based) and zoom the camera to its residues.

#### 5. `esm_msr heatmap`
Export a publication-quality 20 × $L$ single-mutant landscape heatmap image directly from ChimeraX.
```
esm_msr heatmap <csv_path> <output_path> [chain <str>] [palette <str>] [minScore <float>] [maxScore <float>] [title <str>]
```
- `csv_path` *(required, file path)*: ESM-MSR CSV containing single-mutant predictions.
- `output_path` *(required, save path)*: Output `.png`, `.pdf`, or `.svg` file.
- `chain` *(optional)*: Chain ID to plot (defaults to first chain present).
- `palette` *(optional, default `purple_white_green`)*: Any of the 5 palette keys or matplotlib names (`PRGn`, `RdBu_r`, `BrBG`, `viridis`, `cividis`).
- `minScore`, `maxScore` *(optional floats)*: Manual colorbar limits.
- `title` *(optional string)*: Custom figure title.

#### 6. `esm_msr reset`
Close all ESM-MSR mutant clones, delete `"ESM-MSR Epistasis"` and `"ESM-MSR Ranked Pairs"` pseudobond groups and `esm_msr_leg_*` 2D legend labels, and restore the target structure to a clean white ribbon.
```
esm_msr reset
```

### Complete Reproducible `.cxc` Figure-Generation Script Example

Save the following as `make_esm_msr_figures.cxc` and run it interactively (`open make_esm_msr_figures.cxc`) or headlessly (`chimerax --offscreen --exit make_esm_msr_figures.cxc` on Linux/macOS; on Windows, omit `--offscreen` when using `save` for 3D images since Windows ChimeraX does not bundle OSMesa):

```chimerax
# 1. Load structure and set clean publication window size
open /path/to/CCDB_ECOLI.pdb
windowsize 1600 1200
view #1

# 2. Panel A: Top-5 disjoint double mutants ranked by Combined ΔΔG (Okabe-Ito categorical colors)
esm_msr pairs /path/to/ccdb_fast_doubles_top1000.csv model #1 chain A topM 5 sortBy combined_pred diverse true connectors dashed labels true legend true pubLighting true
save figures/fig_top5_pairs_overview.png width 2400 height 1800 supersample 3

# 3. Panel B: Spotlight Pair #1 close-up
esm_msr pairs /path/to/ccdb_fast_doubles_top1000.csv model #1 chain A topM 5 sortBy combined_pred diverse true connectors dashed labels true legend true pubLighting true isolate 1
save figures/fig_pair1_spotlight.png width 2400 height 1800 supersample 3

# 4. Panel C: Export companion 2D single-mutant landscape heatmap (colorblind-safe PRGn)
esm_msr heatmap /path/to/ccdb_fast_doubles_top1000.csv figures/fig_singles_heatmap_prgn.png chain A palette purple_white_green title "CcdB Single-Mutant Stability Landscape (ESM-MSR)"

# 5. Panel D: Single-mutant 3D stability view on PRGn palette (stabilizing >= +0.5 kcal/mol)
esm_msr reset
esm_msr load /path/to/ccdb_fast_doubles_top1000.csv model #1 chain A mode Singles
esm_msr visualize mode Singles palette purple_white_green minScore -3.0 maxScore 3.0 posThreshold 0.5 negThreshold -10.0
view #1
save figures/fig_singles_3d_prgn.png width 2400 height 1800 supersample 3

# 6. Clean up all ESM-MSR overlays
esm_msr reset
```

---

## CSV Input Schema & Scientific Conventions

### Sign Conventions
- **Stability (ΔΔG, kcal/mol)**: **Positive (`> 0`) = stabilizing**, **Negative (`< 0`) = destabilizing**.
- **Epistasis (ΔΔΔG, kcal/mol)**: **Positive (`> 0`) = synergistic**, **Negative (`< 0`) = antagonistic**.

### Expected Columns

| Column | Required? | Description |
|---|---|---|
| `chain` | **Required** | PDB chain ID (filtered against the selected `Chain:` in the GUI/CLI). |
| `mut_type_pdb` | **Required** | Colon-separated PDB-numbered mutation string(s). |
| `combined_pred` | One of the 3 score cols required | Dual-view WT + MT ensemble ΔΔG prediction (recommended; required for epistasis modes). |
| `wt_lora_pred` | One of the 3 score cols required | WT-context LoRA ΔΔG prediction (always present, including `--skip_reverse` and two-stage Stage-1 singles). |
| `mt_lora_pred` | One of the 3 score cols required | MT-context LoRA ΔΔG prediction (absent when `--skip_reverse` is used). |
| `epi_pred` | Required for epistasis (preferred) | Authoritative 1× ensemble epistasis: $\text{comb}(AB) - \text{WT}(AB) = \lambda\,(\text{MT}(AB) - \text{WT}(AB))$ (default $\lambda = 0.5$; `0.0` on singles). |
| `combined_dddg_pred` | Alternate epistasis col | Additive-subtracted epistasis: $\text{comb}(AB) - (\text{comb}(A) + \text{comb}(B))$ (equals `epi_pred` if run with `--skip_additive`). |
| `stage1_additive_pred`, `additive_rank`, `full_rank`, `rank_change`, `dist` | Optional *(written by `fast_doubles.py`)* | Two-stage additive baseline, before/after ranks, rank promotion (`additive_rank - full_rank`), and WT heavy-atom distance (Å). |
| `pdb_file`, `code`, `mut_type_renumbered`, `*_additive`, `mt_lora_dddg_pred` | Optional | Standard metadata and auxiliary columns written by `src/esm_msr/inference.py`. |

### Parsing & Validation Rules
- **Single- and double-mutant CSVs**: Standard runs (`--mode singles+doubles` and two-stage `fast_doubles.py`) emit unified CSVs containing both singles and doubles. **Doubles-only CSVs** (e.g., from `--mutations A12C:D15E` or custom double-mutant tables) are also supported: the visualizer automatically disables `Singles` mode, switches to **`Top-M Ranked Pairs`**, and populates `Ranked Results` cleanly (2D heatmap export requires single-mutant rows). Higher-order (`3+`-site) rows are skipped with a warning notice because 3D pair/single visualizations operate on singles and doubles.
- **Two-stage unified CSV handling**: When a unified CSV produced by `fast_doubles.py` is loaded (Stage-1 singles carry `wt_lora_pred` while Stage-2 doubles carry full `combined_pred` and `epi_pred`), the parser automatically uses Stage-1 `wt_lora_pred` for single-mutant heatmaps/sidechain coloring and Stage-2 `combined_pred`/`epi_pred` for double-mutant ranking and visualization.
- **`mut_type_pdb` format**: Each `:`-delimited token must match `^([A-Za-z])(-?\d+)([A-Za-z]?)([A-Za-z])$`:
  - Standard single: `G289A`
  - Standard double: `A12C:D15E`
  - Negative PDB residue number: `G-2A`
  - PDB insertion code: `A15AC` (wild-type `A` at position `15A` mutated to `C`)
  - If *any* token in a multi-mutant string is malformed, the row is skipped with a warning rather than silently downgraded to a single mutant.
- **Numeric robustness**: Rows with `NaN` or `±Inf` scores are ignored with a warning; exact `0.0` scores (common in zero-shot `--sigma 0.0` runs) are preserved. Duplicate single-mutant entries for the same `(chain, position, mutant_aa)` are averaged.
- **Case-duplicate columns**: If an input CSV contains columns differing only in case (e.g., `CHAIN` and `chain`), the exact lowercase column is kept (or the first occurrence otherwise), ensuring compatibility with both pandas 2.x and pandas 3.x.
- **Multi-chain filtering**: Rows are filtered strictly to the selected `Chain:` in **Target Configuration**.

---

## Troubleshooting & FAQ

### 1. `PermissionError` or `temp_fixed.pdb` errors during inference
The plugin runs `inference.py` and `fast_doubles.py` inside a fresh writable temporary `work/` directory (cleaned up automatically when the run finishes, is stopped, or the tool closes) while resolving all relative user paths against `Base Repo Dir`. Thus ChimeraX's launch directory is never polluted and read-only launch directories never cause `temp_fixed.pdb` write errors. If you invoke `src/esm_msr/inference.py` manually from the command line, run it from a writable directory or pass `--skip_fix_noncanonical`.

### 2. Loading a WT-view (`--skip_reverse`) singles CSV
Default **`Full Screen: singles`** screening (and `Force WT-view only` in `Advanced Model Options`) passes `--skip_reverse`, so `inference.py` omits all-NaN columns (`mt_lora_pred` and `combined_pred`). The visualizer automatically detects this on load, selects `WT LoRA predictions (additive)` (`wt_lora_pred`), displays a notice in the top summary banner, and disables `Dual-view`, `MT LoRA`, and epistasis display modes.

### 3. "Selected chain 'X' has no matching rows in CSV"
The CSV summary banner lists the chain ID(s) present in the file and retains the loaded CSV path. Switch **`Chain:`** under **Target Configuration** to one of the available chains and click **`Update Visualization`** — no need to browse for the CSV again.

### 4. CUDA Out-of-Memory (OOM) errors during inference
- Switch **`Model Precision (dtype):`** from `float32` to **`bfloat16`** (Ampere+ GPUs) or **`float16`**.
- Keep **`Batch Size:`** at `1` (default), or lower it if you increased it for GPU batching.
- For whole-protein double-mutant discovery, use **`4. Fast Top-N Doubles (2-Stage):`** instead of exhaustive `singles+doubles`.
- For exhaustive `singles+doubles` screens, enable **`Filter doubles by WT heavy-atom distance (Å):`** (e.g. `6.0` Å) or target specific residues with **`Grab Selection`**.
- Default **`Full Screen: singles`** already runs a single cached WT-view forward pass (`--skip_reverse`); for double-mutant CSVs on large proteins, you can also select **`Force WT-view only (--skip_reverse)`** under **`▸ Advanced Model Options`**.

### 5. `Python Env` resolution fails / `conda` not found on PATH
GUI launches of ChimeraX on macOS, Linux desktops, or Windows sometimes do not inherit your shell's `PATH`. Click **`Auto-Detect`** next to **`Python Env:`** to locate your conda/mamba/venv Python binary directly on disk (no `conda` executable on `PATH` required), or point **`Python Env:`** directly to the environment folder or its `python` / `python.exe` executable.

### 6. Will visualization overwrite my other ChimeraX pseudobonds, labels, or models?
No:
- Epistasis edges and ranked-pair connectors are stored in dedicated `"ESM-MSR Epistasis"` and `"ESM-MSR Ranked Pairs"` `PseudobondGroup`s; updating or resetting deletes **only** those groups and leaves hydrogen bonds, metal coordination bonds, and distance monitors untouched.
- 2D legend labels are tracked under the `esm_msr_leg_*` prefix and closed cleanly without affecting any user-created `2dlabels`.
- Hydrogen hiding (`hide ... & H`) applies only to the target model and ESM-MSR mutant clones.
- Generated mutant clones (`*_singles_viz`, `*_epi_layer_*`, `*_pair_*`) are tracked internally and filtered out of the `Target Model` dropdowns. Click **`Reset / Clear Viz`** (or run `esm_msr reset`) to close them and restore the target structure.

### 7. Running zero-shot predictions (ESM3, ESMC-600M, or ESMC-6B)
Pick any **`Base Model:`** (`ESM3-small-open`, `ESMC-600M`, or `ESMC-6B`) and check **`Zero-shot (pretrained base model)`** under **Screening Parameters** (works in all 4 modes with no checkpoint required; automatically locks `Sigma = 0.0`, `Mask Strategy = independent`, disables calibration heads, and sets `pLDDT Mode = one` on ESM3). Uncheck it to restore all controls back to their defaults, or configure non-standard zero-LoRA controls manually using `Sigma (σ) = 0.0` and **`▸ Advanced Model Options`**.

### 8. Where can I inspect the exact inference command or traceback?
Expand **`▸ Show Log Console`** at the bottom of Tab 1 (with **`Clear`** and **`Copy`** buttons) or open the ChimeraX Log (`Tools -> General -> Log`). Every run logs its working directory, full shell-quoted command line, stage banners, and all stdout/stderr lines. If a subprocess fails, the Log Console expands automatically and the status bar highlights the final error message.

### 9. Common structure & device pitfalls (`MSE` residues, CPU precision, NMR ensembles, CSV mismatch)
- **Non-canonical residues (`MSE`, etc.)**: Keep **`Replace non-canonical residues`** checked (default). Unchecking it (`--skip_fix_noncanonical`) on structures containing selenomethionine (`MSE` stored as `HETATM`) can cause a `Sequence mismatch` between the PDB sequence and ESM3 coordinates.
- **CPU & macOS precision**: macOS (both Apple Silicon and Intel) defaults to **`cpu`** + **`float32`** because upstream ESM3 autocast and geometric attention can fail on Apple Metal (`mps`). On `cpu`, use **`float32`** (`bfloat16` on ESM3 CPU and `float16` on CPU are unsupported — Tab 1 displays a live warning if an incompatible device/dtype combination is chosen). On NVIDIA CUDA GPUs, `bfloat16` is recommended (and strongly recommended for `ESMC-6B`).
- **NMR ensembles (`#1.1`..`#1.N`) & multiple open models**: Selecting `#1.1` automatically hides sibling NMR submodels `#1.2..#1.N` during visualization (and restores them on **`Reset / Clear Viz`**) while leaving any separate user structures (`#2`, `#3`) untouched.
- **0 matched residues warning**: If you load a CSV onto a different structure or wrong chain, the status footer displays an amber mismatch warning rather than silently reporting success. Check **`Target Model:`** and **`Chain:`** and click **`Update Visualization`**.

### 10. Upgrading an older `msr_venv` or seeing `ImportError` (`scipy` `_promote`, `openmm` `dlopen`, NumPy ABI)
Reusing an older `msr_venv` or running `conda install` on top of `pip install` can leave mixed compiled binaries and `.py` files (for example, `cannot import name '_promote' from 'scipy.spatial.transform._rotation'` from mixed SciPy versions, or `symbol not found in flat namespace '__ZN6OpenMM10Integrator11setStepSizeEd'` from PyPI's `openmm 8.6.1` wheel under `x86_64`/Rosetta macOS).
- **In ChimeraX GUI:** The plugin scans for mixed/incompatible packages and runtime import errors automatically, displaying an amber **`Repair / Clean Setup...`** banner on Tab 1. Click it to create a clean isolated `msr_venv` (leaving any existing Conda environment untouched, or recreating a contaminated venv from scratch).
- **In terminal (Conda):** Delete the old environment cleanly and reinstall pure-pip inside a bare Python 3.11 env:
  ```bash
  conda deactivate
  conda env remove -n msr_venv -y
  conda create -n msr_venv python=3.11 -y
  conda activate msr_venv
  pip install torch && pip install -e .
  ```

---

## Development & Automated Headless Testing

### Bundle Layout

```
ChimeraX-ESM_MSR/
├── bundle_info.xml          # ChimeraX bundle manifest (ChimeraX-ESM-MSR v0.5.1, tool + 6 CLI commands)
├── README.md                # This documentation
├── src/
│   ├── __init__.py          # BundleAPI entrypoint (get_class, start_tool, register_command)
│   ├── parsing.py           # CSV parsing, palettes, Top-M pair selection & disk-only env discovery
│   ├── fast_doubles.py      # Two-stage Fast Double Mutant Selection engine (library + standalone CLI)
│   ├── heatmap.py           # Headless matplotlib 2D mutational heatmap & Top-M pair legend card exporters
│   ├── commands.py          # Shared headless-safe 3D renderer & 6 native ChimeraX CLI commands
│   ├── setup_env.py         # Pure-stdlib one-click Python 3.11 msr_venv & PyTorch/ESM-MSR installer
│   └── tool.py              # PyQt6 GUI, QProcess runner, Ranked Results table & ChimeraX visualization
└── tests/                   # Automated unit, offscreen PyQt6 & ChimeraX integration tests
```

### Building & Verifying the Wheel

```bash
chimerax --nogui --cmd "devel build /path/to/esm-msr/ChimeraX-ESM_MSR; exit"
```

### Running Automated Headless Tests

The automated test suite under `ChimeraX-ESM_MSR/tests/` covers `parsing.py`, `fast_doubles.py`, `heatmap.py`, headless PyQt6 widget/layout and subprocess-argv tests, and real ChimeraX `--offscreen` 3D rendering and native CLI integration tests (including Top-M categorical pairs, pair isolation, 2D legend cleanup, negative residue numbers, insertion codes, Glycine contacts, dedicated pseudobond groups, and `Reset / Clear Viz`).

Run the complete test suite with ChimeraX's bundled Python (unset `DISPLAY` and `WAYLAND_DISPLAY` on Linux/WSL so Qt runs purely offscreen):

```bash
env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
  /usr/lib/ucsf-chimerax/bin/python3.11 -m pytest ChimeraX-ESM_MSR/tests/ -v
```

Or run a test module directly inside a headless ChimeraX session:

```bash
env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
  chimerax --offscreen --exit --script ChimeraX-ESM_MSR/tests/test_chimerax_esm_msr.py
```

*(Adjust the ChimeraX binary and bundled Python paths for your OS installation as needed.)*

# Tobit NLL Baseline Retraining Ablations (`splits_oct06_capped`)

Reproducible patches, data builder, and Slurm launchers for retraining **SPURS / SPURS-multi**, **ThermoMPNN / ThermoMPNN-D**, and **MutateEverything Stage 1 / Stage 2** with the exact **ESM-MSR noisy-floor Tobit NLL** (`tobit_regression_loss`: $\sigma_y = 0.28$, $\mu_f = -0.14$, $\sigma_f = 0.50\text{ kcal/mol}$) and censored range-tagged training rows (`<-1` / `>5`, `censor_range=True`).

## Contents

| File | Purpose |
|---|---|
| `spurs_tobit.patch` | Unified patch (`patch -p1`) against the patched SPURS tree (`SPURS` + `../spurs/spurs_retrain.patch`): adds `spurs/modules/tobitloss.py`, attaches `dG_wt`/`dG_bound`/`cens` in `spurs/datamodules/datasets/items.py`, wires `TobitLoss` in `spurs/tasks/stability/megascale.py` (removing `breakpoint()`), and guards optional `IPython` import in `megascale_multi.py`. |
| `mutate_everything_tobit.patch` | Unified patch (`patch -p1`) against `MutateEverything-oct06` (`034dd91`): adds `dG_wt`/`cens_dense`/`bound_dense`/`cens_dense2`/`bound_dense2` in `data.py`, adds exact noisy-floor `tobit_regression_loss` ($\times 0.5$ to match Huber's small-error scale $0.5 e^2$) in `modeling/criterion.py`, and adds `--use_tobit` in `main_train.py`. |
| `thermompnn_tobit.patch` | Unified patch (`patch -p1` from repo root) against `inference_scripts/baselines/thermompnn_inference.py`: adds `--tobit`, `OctItemsTobitDataset`, `collate_tobit`, `TransferModelPLv2Tobit`, and `TransferModelPLv2SiameseTobit` (leaves upstream `ThermoMPNN-D` unmodified). |
| `thermompnn_tobit.py` | Standalone ThermoMPNN / ThermoMPNN-D Tobit trainer (equivalent to `thermompnn_inference.py train --tobit`). |
| `build_tobit_data.py` | Builds `items_{train,val,test}.csv` (and MutateEverything `oct06_capped_tobit_{train,val,test}.csv`) from `splits_oct06_capped.pkl` with `censor_range=True` on train (`221,378` rows: `160,047` singles + `61,331` doubles, including `13,573` `<-1` and `259` `>5` rows) and `cens == 0` on val/test (`34,957` / `48,740` rows) for apples-to-apples checkpoint selection. |
| `slurm_{spurs,thermompnn,me}_tobit.sh` | Slurm launchers for seeds 1–3. |

## Sign Convention & Observation Mapping

All three baselines predict **destabilizing-positive** $\Delta\Delta G$ (`y = -ddG_ML`). ESM-MSR's Tobit observation model operates on absolute unfolding free energy $\Delta G$ (positive = folded):

$$z = \Delta G_{\text{ref}} - \hat{y}, \qquad y_{\text{abs}} = \Delta G_{\text{ref}} - y = \Delta G_{\text{ref}} + \Delta\Delta G_{\text{ML}}$$

- **Direct rows (all 3 models):** $\Delta G_{\text{ref}} = \Delta G_{\text{wt}}$, `bound = dG_bound`, `cens` $\in \{-1, 0, +1\}$.
- **ThermoMPNN-D `double-aug` rows (`DIRECT=False`, $A \to B$):** starting single $A$ is drawn from uncensored WT-backbone singles with Rosetta PDBs (`cens == 0`), setting $\Delta G_{\text{ref}} = \Delta G_{\text{wt}} + \Delta\Delta G_A$, while destination single $B$ is drawn from all same-protein WT-backbone singles (including censored rows), giving $y_{\text{abs}} = \Delta G_A + (\Delta\Delta G_B - \Delta\Delta G_A) = \Delta G_{\text{wt}} + \Delta\Delta G_B$, `bound = dG_bound_B`, `cens = cens_B`. Thus 100% of direct and augmented rows train under `tobit_regression_loss`.
- **LR scheduling:** SPURS and ThermoMPNN monitor validation Tobit NLL (`val/loss` / `val_tobit_loss`) for `ReduceLROnPlateau` so sub-floor latent depth does not falsely trigger LR decay, while keeping `val/rho_avg_spearman` / `val_ddG_spearman` on `cens == 0` for best-checkpoint selection.

## Reproduction

### 1. Build Tobit datasets
```bash
python training_scripts/baselines/tobit/build_tobit_data.py
```

### 2. Apply patches
```bash
# SPURS (on top of SPURS + ../spurs/spurs_retrain.patch)
patch -d /path/to/spurs_train -p1 < training_scripts/baselines/tobit/spurs_tobit.patch

# MutateEverything (on top of MutateEverything-oct06)
patch -d /path/to/MutateEverything-oct06 -p1 < training_scripts/baselines/tobit/mutate_everything_tobit.patch

# ThermoMPNN (from esm-msr repo root)
patch -p1 < training_scripts/baselines/tobit/thermompnn_tobit.patch
```

### 3. Submit 3-seed training (both model types per family)
```bash
# SPURS (trained adapter, legacy_esm_forward=false) & SPURS-multi
for s in 1 2 3; do
  jid=$(sbatch --parsable --job-name="spurs_tob_s${s}" --export=ALL,MODEL=single,SEED=$s training_scripts/baselines/tobit/slurm_spurs_tobit.sh)
  sbatch --job-name="spursm_tob_s${s}" --dependency="afterok:${jid}" --export=ALL,MODEL=multi,SEED=$s training_scripts/baselines/tobit/slurm_spurs_tobit.sh
done

# ThermoMPNN & ThermoMPNN-D
for s in 1 2 3; do
  sbatch --job-name="tmpnn_tob_s${s}"  --export=ALL,MODEL=single,SEED=$s    training_scripts/baselines/tobit/slurm_thermompnn_tobit.sh
  sbatch --job-name="tmpnnd_tob_s${s}" --export=ALL,MODEL=epistatic,SEED=$s training_scripts/baselines/tobit/slurm_thermompnn_tobit.sh
done

# MutateEverything Stage 1 (20 ep) -> Stage 2 (100 ep)
for s in 1 2 3; do
  jid=$(sbatch --parsable --job-name="me_tob_st1_s${s}" --export=ALL,STAGE=single,SEED=$s training_scripts/baselines/tobit/slurm_me_tobit.sh)
  sbatch --job-name="me_tob_st2_s${s}" --dependency="afterok:${jid}" --export=ALL,STAGE=double,SEED=$s training_scripts/baselines/tobit/slurm_me_tobit.sh
done
```

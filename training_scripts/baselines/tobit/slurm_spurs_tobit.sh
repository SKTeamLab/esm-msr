#!/bin/bash
#SBATCH --job-name=spurs_tobit
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
hostname
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" || { echo "unhealthy GPU"; exit 1; }
module load cuda/12.1 2>/dev/null || true
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

TOBIT_ROOT=${BASELINE_TOBIT_DIR:-$HOME/baseline_tobit}
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
ENV_PREFIX=${SPURS_ENV_PREFIX:-$CONDA_BASE/envs/spurs_higher}
SPURS_PY=${SPURS_PY:-$ENV_PREFIX/bin/python}
export PATH="$ENV_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:${LD_LIBRARY_PATH:-}"

SPURS_DIR=${SPURS_DIR:-$TOBIT_ROOT/SPURS}
DATA_DIR=${DATA_DIR:-$TOBIT_ROOT/data}
MODEL=${MODEL:?set MODEL (single or multi)}
SEED=${SEED:?set SEED}
EPOCHS=${EPOCHS:-80}

COMMON="datamodule._target_=items ++datamodule.data_dir=$DATA_DIR \
  ++datamodule.structure_json=$SPURS_DIR/parsed_structure_tobit.json \
  datamodule.num_workers=4 \
  trainer.max_epochs=$EPOCHS \
  callbacks.model_checkpoint.save_last=false \
  model.encoder.pretrained_weights=data/checkpoints/ThermoMPNN/vanilla_model_weights/v_48_020.pt \
  model.legacy_esm_forward=false \
  task.criterion._target_=spurs.modules.tobitloss.TobitLoss \
  task.lr_scheduler.monitor=val/loss \
  seed=$SEED train.seed=$SEED"

if [ "$MODEL" = "single" ]; then
  CONFIG_NAME=train
  RUN_NAME="oct06_tobit/unf_tobit_seed${SEED}"
  OVERRIDES="$COMMON"
elif [ "$MODEL" = "multi" ]; then
  CONFIG_NAME=train_multi
  RUN_NAME="oct06_tobit/unf_multi_tobit_seed${SEED}"
  SINGLE_CKPT="$SPURS_DIR/logs/oct06_tobit/unf_tobit_seed${SEED}/checkpoints/best.ckpt"
  [ -f "$SINGLE_CKPT" ] || { echo "Missing SPURS single ckpt: $SINGLE_CKPT"; exit 1; }
  OVERRIDES="$COMMON model.init_from=$SINGLE_CKPT"
else
  echo "Bad MODEL=$MODEL"; exit 1
fi

cd "$SPURS_DIR"
export PROJECT_ROOT="$PWD"
export PYTHONPATH="$PWD"
echo "=== SPURS TOBIT: model=$MODEL seed=$SEED name=$RUN_NAME ==="
"$SPURS_PY" train.py --config-name "$CONFIG_NAME" name="$RUN_NAME" $OVERRIDES

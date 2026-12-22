#!/bin/bash
#SBATCH --job-name=me_tobit
#SBATCH --nodes=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
hostname
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" || { echo "unhealthy GPU"; exit 1; }
module purge 2>/dev/null || true
unset PYTHONPATH
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONWARNINGS=ignore

TOBIT_ROOT=${BASELINE_TOBIT_DIR:-$HOME/baseline_tobit}
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
ME_ENV_BIN=${ME_ENV_BIN:-$CONDA_BASE/envs/mutate_everything/bin}
export PATH="$ME_ENV_BIN:$PATH"
export LD_LIBRARY_PATH="${ME_ENV_LIB:-$CONDA_BASE/envs/mutate_everything/lib}:${LD_LIBRARY_PATH:-}"

cd "${ME_TOBIT_DIR:-$TOBIT_ROOT/MutateEverything-tobit}"
SEED=${SEED:?set SEED}
STAGE=${STAGE:?set STAGE (single or double)}
S=oct06_capped_tobit
D=data/$S/mutations
OUT_ROOT=logs
EVAL=$D/${S}_val.csv,$D/${S}_test.csv
PORT=$((29500 + ${SLURM_JOB_ID:-$$} % 1000))

echo "=== ME TOBIT: stage=$STAGE seed=$SEED split=$S port=$PORT ==="
if [ "$STAGE" = "single" ]; then
  torchrun --nproc_per_node=3 --master_port="$PORT" main_train.py \
    --batch_size 1 \
    --num_workers 4 \
    --finetune_backbone models/finetuning_ptm_2.pt \
    --data_path "$D/${S}_train.csv" \
    --eval_data_paths "$EVAL" \
    --dist_eval \
    --backbone af \
    --use_tobit \
    --lambda_double 0. --lambda_single 1. \
    --eval_period 999 --epochs 20 --warmup_epochs 2 --save_period 20 \
    --seed "$SEED" \
    --disable_wandb \
    --output_dir "$OUT_ROOT/af_single_${S}_seed${SEED}"
elif [ "$STAGE" = "double" ]; then
  ST1_CKPT="$OUT_ROOT/af_single_${S}_seed${SEED}/checkpoint-19.pth"
  [ -f "$ST1_CKPT" ] || { echo "Missing ME Stage 1 ckpt: $ST1_CKPT"; exit 1; }
  torchrun --nproc_per_node=3 --master_port="$PORT" main_train.py \
    --batch_size 1 \
    --num_workers 4 \
    --finetune_backbone models/finetuning_ptm_2.pt \
    --data_path "$D/${S}_train.csv" \
    --eval_data_paths "$EVAL" \
    --dist_eval \
    --backbone af \
    --use_tobit \
    --eval_period 1000 --epochs 100 --warmup_epochs 10 --save_period 100 \
    --finetune "$ST1_CKPT" \
    --seed "$SEED" \
    --disable_wandb \
    --output_dir "$OUT_ROOT/af_double_${S}_seed${SEED}"
else
  echo "Bad STAGE=$STAGE"; exit 1
fi

#!/bin/bash
#SBATCH --job-name=tmpnn_tobit
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
hostname
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" || { echo "unhealthy GPU"; exit 1; }
unset PYTHONPATH
module load cuda/12.1 2>/dev/null || true
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

MODEL=${MODEL:?set MODEL (single or epistatic)}
SEED=${SEED:?set SEED}
TOBIT_ROOT=${BASELINE_TOBIT_DIR:-$HOME/baseline_tobit}
export MSR_BASELINE_DATA=${MSR_BASELINE_DATA:-$TOBIT_ROOT/data}
OUT=${OUT:-$TOBIT_ROOT/thermompnn/runs/${MODEL}_tobit_seed${SEED}}
mkdir -p "$OUT"
echo "=== THERMOMPNN TOBIT: model=$MODEL seed=$SEED out=$OUT ==="
TMPNN_PY=${THERMOMPNN_PY:-${THERMOMPNN_DIR:-$HOME/software/ThermoMPNN-D}/.venv/bin/python}
"$TMPNN_PY" -u \
  "${THERMOMPNN_TOBIT_SCRIPT:-$(cd "$(dirname "$0")" && pwd)/thermompnn_tobit.py}" \
  --model "$MODEL" --seed "$SEED" --out "$OUT" --num_workers 6

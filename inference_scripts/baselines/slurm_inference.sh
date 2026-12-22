#!/bin/bash
# Inference of one model on EVERY benchmark with resource tracking (Tsuboyama val/test, the 12 external sets, the 7 DMS,
# Domainome, ProteinGym), as a Slurm job. Submit it through ../sbatch_fixed_slot.sh so every model gets the same slot:
#
#   MODEL=esm_msr          CKPT=release-baseline/s1/epoch=04-val_rho_combined_avg=0.855.ckpt OUT=runs/esm_msr    ../sbatch_fixed_slot.sh slurm_inference.sh
#   MODEL=thermompnn       SINGLE=.../single.ckpt EPISTATIC=.../epistatic.ckpt MSR_BASELINE_DATA=<prepared dir> OUT=runs/thermompnn ../sbatch_fixed_slot.sh slurm_inference.sh
#   MODEL=mutate_everything CKPT=logs/af_double_..._seed1/checkpoint-99.pth SPLIT_NAME=<data/ dir> OUT=runs/me ../sbatch_fixed_slot.sh slurm_inference.sh
#   MODEL=spurs            OUT=runs/spurs                                                 ../sbatch_fixed_slot.sh slurm_inference.sh
#   MODEL=proteinmpnn      OUT=runs/proteinmpnn                                           ../sbatch_fixed_slot.sh slurm_inference.sh
#
# Every line also needs SPLIT, the Tsuboyama split (a name under data/, e.g. SPLIT=splits_oct06_capped). ESM-MSR, SPURS and
# ProteinMPNN read its pickle; ThermoMPNN and ME read tables prepared from it (prepare/prepare_baseline_data.py: MSR_BASELINE_DATA is
# that output directory; build_mutate_everything_data.py: SPLIT_NAME is data/<name> in the ME checkout) and stop if those were
# prepared from another split.
#
# Batch size (every method but MutateEverything, which has no variant batching): BATCH_MODE=table|auto|fixed, default table = one
# size per model and dataset from the calibrated batch-size table (ProteinGym dynamic); BATCH_SIZE overrides the table (fixed: items per
# call; auto: a cap). CALIBRATE=1 instead of benchmarking runs the sizer on each dataset's worst-case proteins and writes
# $OUT/batch_sizes_$MODEL.json (calibration.py merge builds the table); do it on the GPU the table is for.
# MGNIFY_DIR=<dir> (ESM-MSR, MutateEverything (SETS=rocklin|mgnify, any non-empty value), ThermoMPNN, SPURS, ProteinMPNN; MODEL=prosst and MODEL=esm3 always; ESM-MSR writes $OUT/mgnify_<source>/ instead, SIGMA=0.5 sets --sigma): score only the MGnify scaffolds and Rocklin designs of <dir> (codes.csv.gz, rows.csv.gz, structures/,
# structures_af2_denovo/; mgnify_rows.py) into $OUT/mgnify/<source>/chunk_NNNN.csv.gz, resumable (resubmit the same line); SPLIT is then unused but still required.
# PGYM_ONLY=1 (ThermoMPNN): score only ProteinGym (per-DMS csv + summary.csv straight into $OUT, resumable; PGYM_DMS=id,id for a subset); submit_pgym_thermompnn.sh queues seeds of it.
# TSUBOYAMA_ONLY=1 (ThermoMPNN and SPURS): score only the Tsuboyama val and test sets of SPURS / SPLIT (no external sets, DMS, Domainome or ProteinGym).
# Optional, any model:
# MUTANTS=single|multi|both (which rows; default both), PGYM_DMS=id,id (ProteinGym subset; default all), EXTRA="..." (appended to the model's command line;
# EXTRA="--max_proteins 2" is the smoke subset). Model specific: ThermoMPNN accepts SINGLE only,
# EPISTATIC only, or both; SPURS MODELS=single|multi|both, SPURS_SINGLE / SPURS_MULTI checkpoints; ME SETS (default all).
# ESM-MSR PGYM_WT_ONLY=1 runs the ProteinGym phase with the WT adapter alone (--skip_reverse, scored on wt_lora_pred) into $OUT/proteingym_wt_only: minutes
# instead of the ~33 h of the full two-pass run.
# Outputs land in $OUT (predictions per benchmark, ProteinGym summaries, resources/<run_id>/ with the tracker's files).
#
# The Python environments are documented in training_scripts/baselines/requirements/README.md and envs/
# (e.g. msr_venv, ThermoMPNN-D, spurs, mutate_everything_cu128); upstream checkouts: setup_third_party.sh.
# CONDA_SH points at the conda profile script; override environment names or interpreters if needed via
# MSR_ENV (ESM-MSR, ProteinMPNN), SPURS_ENV, ME_ENV, and THERMOMPNN_PY (the python of the ThermoMPNN-D environment).
# The script also runs outside Slurm (`bash slurm_inference.sh`); without MSR_FIXED_* the tracker checks no slot.
#SBATCH --job-name=bench_inf
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=72:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
MODEL=${MODEL:?set MODEL (esm_msr|thermompnn|mutate_everything|spurs|proteinmpnn)}
OUT=${OUT:?set OUT}
REPO=${MSR_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}          # sbatch runs a copy of this script, so the repo cannot be found from $0
B=$REPO/inference_scripts/baselines
SPLIT=${SPLIT:?set SPLIT (the Tsuboyama split under data/, e.g. splits_oct06_capped)}
MUTANTS=${MUTANTS:-both}
EXTRA=${EXTRA:-}
BATCH=(--batch_mode "${BATCH_MODE:-table}" ${BATCH_SIZE:+--batch_size "$BATCH_SIZE"})     # not for MutateEverything: one protein per forward
CAL=(${CALIBRATE:+--calibrate_batch_sizes "$OUT/batch_sizes_$MODEL.json"})
if [ -z "${CONDA_SH:-}" ]; then
  for _c in /usr/local/anaconda3/etc/profile.d/conda.sh "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh" "$HOME/miniforge3/etc/profile.d/conda.sh"; do
    if [ -f "$_c" ]; then CONDA_SH="$_c"; break; fi
  done
  [ -n "${CONDA_SH:-}" ] || CONDA_SH=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh
fi
hostname
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" || { echo "unhealthy GPU in allocation ($CUDA_VISIBLE_DEVICES)"; exit 1; }
else
  nvidia-smi || { echo "unhealthy GPU"; exit 1; }
fi
unset PYTHONPATH
if [ -f /etc/profile.d/modules.sh ]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh 2>/dev/null || true
fi
module load cuda/12.1 2>/dev/null || true
if module load compilers/gcc9.4.0 2>/dev/null; then
  export CC="$(which gcc)"
  export CXX="$(which g++)"
fi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
if [ -d "$HOME/hf_cache/esmc-6b-2024-12" ]; then
  export ESMC6B_DIR="${ESMC6B_DIR:-$HOME/hf_cache/esmc-6b-2024-12}"
fi
# expandable segments help large-variant-count models on native Linux; skip on WSL2 (dxgkrnl VMM bug) and legacy ME
if [ "$MODEL" != mutate_everything ] && ! grep -qi microsoft /proc/version 2>/dev/null; then
  export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
activate() {
  set +u; source "$CONDA_SH"; conda activate "$1"; set -u
  if [ -n "${CONDA_PREFIX:-}" ] && [ -d "$CONDA_PREFIX/lib" ]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  fi
}
conda_has_env() {
  local base
  base=$(dirname "$(dirname "$CONDA_SH")")
  [ -x "$base/envs/$1/bin/python" ] || [ -x "$HOME/miniconda3/envs/$1/bin/python" ] || [ -x "$HOME/.conda/envs/$1/bin/python" ]
}
PGYM=${MSR_PGYM_INPUTS:-$REPO/pgym_inputs}
STRUCT=${MSR_STRUCTURES_DIR:-${THIRD_PARTY_DIR:-$HOME/software}/esm-msr/data/structures}
echo "model=$MODEL out=$OUT mutants=$MUTANTS split=$SPLIT slot: cpus=${MSR_FIXED_CPUS:-?} ram=${MSR_FIXED_RAM_GB:-?}G"
case $MODEL in
  esm_msr)
    CKPT=${CKPT:?set CKPT (a checkpoint under LoRA_models/)}
    activate "${MSR_ENV:-msr_venv}"
    export PYTHONPATH="$REPO/src"
    cd "$REPO/inference_scripts"
    if [ -n "${MGNIFY_DIR:-}" ]; then
      # MGNIFY_DIR=<dir with mgnify_mapped.csv[.gz] and structures/>: the MGnify Stability scaffolds and the Rocklin designs instead of the
      # gamut. One tracked run per source (MGNIFY_SOURCES, default "rocklin_denovo mgnify", the short one first) into $OUT/mgnify_<source>/
      # {shards,predictions.csv.gz,stats.csv,summary.json}; shards of 2,000 scaffolds are skipped when present (resubmit the same line).
      # SIGMA=0.5 scales both adapters' LoRA alpha (the --sigma flag); a protein-level tracker scope per scaffold gives the per-protein cost.
      MG_TABLE=$MGNIFY_DIR/mgnify_mapped.csv; [ -f "$MG_TABLE" ] || MG_TABLE=$MGNIFY_DIR/mgnify_mapped.csv.gz
      for _src in ${MGNIFY_SOURCES:-rocklin_denovo mgnify}; do
        python -u esm_msr_testing.py --checkpoint "$CKPT" --split "$SPLIT" --local_cluster --local_path_to_structures "$STRUCT" \
            --mgnify --mgnify_dir "$MGNIFY_DIR" --mgnify_table "$MG_TABLE" --mgnify_sources "$_src" --mgnify_out "$OUT/mgnify_$_src" \
            ${SIGMA:+--sigma "$SIGMA"} --analysis_root "$OUT/analysis" --resource_dir "$OUT/resources" "${BATCH[@]}" $EXTRA
      done
      exit 0
    fi
    python -u esm_msr_testing.py --checkpoint "$CKPT" --split "$SPLIT" --local_cluster --local_path_to_structures "$STRUCT" \
        --analysis_root "$OUT/analysis" --resource_dir "$OUT/resources" "${BATCH[@]}" ${CAL[@]+"${CAL[@]}"} $EXTRA
    [ -z "${CALIBRATE:-}" ] || { echo "calibration done: $OUT/batch_sizes_$MODEL.json"; exit 0; }
    PG_OUT="$OUT/proteingym"; PG_FLAGS=()
    [ -z "${PGYM_WT_ONLY:-}" ] || { PG_OUT="$OUT/proteingym_wt_only"; PG_FLAGS=(--skip_reverse); }
    python -u esm_msr_testing.py --checkpoint "$CKPT" --split "$SPLIT" --local_cluster --local_path_to_structures "$STRUCT" \
        --protein_gym --pgym_dir "$PGYM" --pgym_dms "${PGYM_DMS:-all}" --pgym_out "$PG_OUT" --analysis_root "$OUT/analysis" --resource_dir "$OUT/resources" "${BATCH[@]}" $EXTRA ${PG_FLAGS[@]+"${PG_FLAGS[@]}"};;
  thermompnn)
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    PY=${THERMOMPNN_PY:-}
    if [ -z "$PY" ]; then
      for cand in \
        "${THERMOMPNN_DIR:-${THIRD_PARTY_DIR:-$HOME/software}/ThermoMPNN-D}/.venv/bin/python" \
        "$HOME/miniconda3/envs/ThermoMPNN-D/bin/python" \
        "$HOME/.conda/envs/ThermoMPNN-D/bin/python"; do
        if [ -x "$cand" ]; then PY=$cand; break; fi
      done
    fi
    : "${PY:?set THERMOMPNN_PY or create the ThermoMPNN-D environment}"
    ENV_LIB="$(cd "$(dirname "$PY")/.." && pwd)/lib"
    [ -d "$ENV_LIB" ] && export LD_LIBRARY_PATH="$ENV_LIB:${LD_LIBRARY_PATH:-}"
    [ -n "${SINGLE:-}${EPISTATIC:-}" ] || { echo "set SINGLE and/or EPISTATIC (ThermoMPNN-D checkpoints)"; exit 1; }
    if [ -n "${MGNIFY_DIR:-}" ]; then
      "$PY" -u "$B/thermompnn_inference.py" mgnify ${SINGLE:+--single_ckpt "$SINGLE"} ${EPISTATIC:+--epistatic_ckpt "$EPISTATIC"} \
          --mgnify_dir "$MGNIFY_DIR" --out "$OUT" --mutants "$MUTANTS" "${BATCH[@]}" $EXTRA
    elif [ -n "${PGYM_ONLY:-}" ]; then
      # ProteinGym only (per-DMS csv + summary.csv, resumable): the single network's additive prediction on every row, the epistatic network on the doubles (pred_combined)
      "$PY" -u "$B/thermompnn_inference.py" pgym ${SINGLE:+--single_ckpt "$SINGLE"} ${EPISTATIC:+--epistatic_ckpt "$EPISTATIC"} \
          --out "$OUT" --mutants "$MUTANTS" --pgym_dir "$PGYM" --pgym_dms "${PGYM_DMS:-all}" "${BATCH[@]}" $EXTRA
    elif [ -n "${TSUBOYAMA_ONLY:-}" ]; then
      for _sp in val test; do
        "$PY" -u "$B/thermompnn_inference.py" test --split "$_sp" ${SINGLE:+--single_ckpt "$SINGLE"} ${EPISTATIC:+--epistatic_ckpt "$EPISTATIC"} \
            --tsuboyama_split "$SPLIT" --out "$OUT" --mutants "$MUTANTS" "${BATCH[@]}" $EXTRA
      done
    else
    "$PY" -u "$B/thermompnn_inference.py" all ${SINGLE:+--single_ckpt "$SINGLE"} ${EPISTATIC:+--epistatic_ckpt "$EPISTATIC"} \
        --tsuboyama_split "$SPLIT" --out "$OUT" --mutants "$MUTANTS" --pgym_dir "$PGYM" --pgym_dms "${PGYM_DMS:-all}" "${BATCH[@]}" ${CAL[@]+"${CAL[@]}"} $EXTRA
    fi;;
  mutate_everything)
    CKPT=${CKPT:?set CKPT (a MutateEverything checkpoint, relative to the ME checkout or absolute)}
    module purge 2>/dev/null || true
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    export PYTHONWARNINGS=${PYTHONWARNINGS:-ignore}
    if [ -z "${ME_ENV:-}" ]; then
      if conda_has_env mutate_everything_cu128; then ME_ENV=mutate_everything_cu128; else ME_ENV=mutate_everything; fi
    fi
    activate "$ME_ENV"
    if [ -n "${MGNIFY_DIR:-}" ]; then
      # MGNIFY_DIR (any non-empty value, the tables live in $MUTATE_EVERYTHING_DIR/data/mgnify_me, prepare/build_mgnify_me_data.py): the Rocklin
      # designs (single-sequence MSAs) or, with SETS=mgnify, the MGnify scaffolds that have a ColabFold MSA. No split is involved.
      python -u "$B/mutate_everything_inference.py" --resume "$CKPT" --output_dir "$OUT" --sets "${SETS:-rocklin}" --mutants "$MUTANTS" \
          --skip_existing --continue_on_error $EXTRA
    else
    python -u "$B/mutate_everything_inference.py" --resume "$CKPT" --output_dir "$OUT" --split_name "${SPLIT_NAME:?set SPLIT_NAME (the ME data/ directory of the split)}" --tsuboyama_split "$SPLIT" --sets "${SETS:-all}" --mutants "$MUTANTS" \
        --skip_existing --continue_on_error $EXTRA
    fi;;
  spurs)
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    if [ -z "${SPURS_ENV:-}" ]; then
      if conda_has_env spurs; then SPURS_ENV=spurs; else SPURS_ENV=spurs_higher; fi
    fi
    activate "$SPURS_ENV"
    python -u "$B/spurs_inference.py" --out "$OUT" --models "${MODELS:-both}" --mutants "$MUTANTS" --split "$SPLIT" \
        --checkpoint_single "${SPURS_SINGLE:-hf}" --checkpoint_multi "${SPURS_MULTI:-hf}" --pgym_dir "$PGYM" --pgym_dms "${PGYM_DMS:-all}" "${BATCH[@]}" ${CAL[@]+"${CAL[@]}"} \
        ${TSUBOYAMA_ONLY:+--skip_external --skip_dms --skip_domainome --skip_pgym} \
        ${MGNIFY_DIR:+--mgnify_dir "$MGNIFY_DIR" --skip_tsuboyama --skip_external --skip_dms --skip_domainome --skip_pgym} $EXTRA;;
  proteinmpnn)
    activate "${MSR_ENV:-msr_venv}"
    python -u "$B/proteinmpnn_inference.py" --out "$OUT" --mutants "$MUTANTS" --split "$SPLIT" --pgym_dir "$PGYM" --pgym_dms "${PGYM_DMS:-all}" "${BATCH[@]}" ${CAL[@]+"${CAL[@]}"} \
        ${MGNIFY_DIR:+--mgnify_dir "$MGNIFY_DIR" --skip_tsuboyama --skip_external --skip_dms --skip_domainome --skip_pgym} $EXTRA;;
  esm3)
    # ESM3-small-open zero-shot: the ESM-MSR runner with the LoRA adapters switched off (--sigma 0) and canonical masked marginals
    # (every mutated position masked at once in the wild-type sequence, so only the WT pass is needed: --skip_reverse).
    # Needs the runner with --mgnify_sources (the v2 MGnify handling) and the labelled table (MGNIFY_TABLE, default $MGNIFY_DIR/mgnify_mapped.csv.gz).
    [ -n "${MGNIFY_DIR:-}" ] || { echo "MODEL=esm3 scores the MGnify/Rocklin sets only: set MGNIFY_DIR"; exit 1; }
    CKPT=${CKPT:-esm-msr-baseline-w2a4-m16a16-capped/epoch=07-val_rho_combined_avg=0.839.ckpt}    # under LoRA_models/; at sigma 0 only the calibration head remains
    activate "${MSR_ENV:-msr_venv}"
    cd "$REPO/inference_scripts"
    python -u esm_msr_testing.py --checkpoint "$CKPT" --split "$SPLIT" --local_cluster --local_path_to_structures "$STRUCT" \
        --analysis_root "$OUT/analysis" --resource_dir "$OUT/resources" --batch_mode "${BATCH_MODE_ESM3:-auto}" \
        --sigma 0 --mask_strategy marginal --skip_reverse --skip_ctx \
        --mgnify --mgnify_dir "$MGNIFY_DIR" --mgnify_table "${MGNIFY_TABLE:-$MGNIFY_DIR/mgnify_mapped.csv.gz}" --mgnify_out "$OUT/mgnify" $EXTRA;;
  prosst)
    [ -n "${MGNIFY_DIR:-}" ] || { echo "MODEL=prosst scores the MGnify/Rocklin sets only: set MGNIFY_DIR"; exit 1; }
    export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
    "${PROSST_PY:-$HOME/prosst_env/bin/python}" -u "$B/prosst_inference.py" --mgnify_dir "$MGNIFY_DIR" --out "$OUT" ${PROSST_DIR:+--prosst_dir "$PROSST_DIR"} $EXTRA;;
  *) echo "unknown MODEL=$MODEL"; exit 1;;
esac
echo "done: $OUT  (resource summary: python $REPO/analysis/scoring/resource_report.py $OUT)"

#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 12:00:00
#SBATCH -J ig_attr
#
# Region-level Integrated Gradients attribution of NeuroCBIR whole-brain similarity.
# Usage (from repo root):
#   sbatch -o <out_dir>/slurm-%j.out dev/review_experiments/interpretability/run_ig.sbatch <out_dir> [extra args]
#   test: ... run_ig.sbatch <dir>/_test --n_queries 2 --steps 8 --baseline_max_files 1
set -euo pipefail
OUT=${1:?out_dir}; shift
REPO=${REPO:-$(git rev-parse --show-toplevel)}

module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
echo "python=$(which python)"
cd "$REPO"
echo "Job ${SLURM_JOB_ID:-local} | out=$OUT | args=$* | host=$(hostname) | git=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONHASHSEED=0 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m dev.review_experiments.interpretability.ig_region_attribution --out_dir "$OUT" "$@"

#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 00:30:00
#SBATCH -J bias_stats
# Usage (from repo root): sbatch -o <out_dir>/slurm-%j.out dev/review_experiments/statistics/run_bias_stats.sbatch <out_dir>
set -euo pipefail
OUT=${1:?out_dir}
REPO=${REPO:-$(git rev-parse --show-toplevel)}
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
cd "$REPO"
python -m dev.review_experiments.statistics.bias_stats --out_dir "$OUT"

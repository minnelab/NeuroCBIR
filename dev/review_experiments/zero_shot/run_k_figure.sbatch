#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 00:30:00
#SBATCH -J zs_kfig
# Usage (from repo root): sbatch -o <dir>/slurm-%j.out .../run_k_figure.sbatch
set -euo pipefail
REPO=${REPO:-$(git rev-parse --show-toplevel)}
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
cd "$REPO"
python -m dev.review_experiments.zero_shot.make_k_figure "$@"

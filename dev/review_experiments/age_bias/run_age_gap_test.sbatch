#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 01:00:00
#SBATCH -J age_gap
#SBATCH -o dev/data_private/review_experiments/age_bias/age_gap_test_%j.out
# Statistical test of the AD-vs-CN age gap of Figure 9 (retrieval only, no training; CPU work, GPU unused).
set -euo pipefail
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
cd "${REPO:-$(git rev-parse --show-toplevel)}"
python dev/review_experiments/age_bias/age_gap_test.py

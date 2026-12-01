#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 00:15:00
#SBATCH -J loss_tests
#SBATCH -o dev/data_private/review_experiments/loss_comparison/tests_%j.out
set -euo pipefail
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
cd "${REPO:-$(git rev-parse --show-toplevel)}"
python -m dev.review_experiments.loss_comparison.test_losses

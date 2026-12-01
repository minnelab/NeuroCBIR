#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 01:00:00
#SBATCH -J sim_examples
set -euo pipefail
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
cd "${REPO:-$(git rev-parse --show-toplevel)}"
python -m dev.review_experiments.reidentification.make_similarity_examples

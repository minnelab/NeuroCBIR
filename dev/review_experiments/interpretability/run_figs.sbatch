#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 00:30:00
#SBATCH -J ig_figs
# Usage (from repo root): sbatch -o <in_dir>/figs-%j.out .../run_figs.sbatch <in_dir>
set -euo pipefail
IN=${1:?in_dir}
REPO=${REPO:-$(git rev-parse --show-toplevel)}
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
cd "$REPO"
python -m dev.review_experiments.interpretability.make_ig_figures "$IN" "${@:2}"

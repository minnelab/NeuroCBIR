#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 12:00:00
#SBATCH -J zs_disease
# Usage (from repo root): sbatch -o <dir>/slurm-%x-%j.out .../run_disease.sbatch <config.yaml>
set -euo pipefail
CFG=$(realpath "${1:?config}")
REPO=${REPO:-$(git rev-parse --show-toplevel)}
cd "$REPO/dev/zero_shot"   # paths in the config are relative to this folder
OUT=$(python3 -c "import re,sys;print(re.search(r'output_json: \"([^\"]+)\"',open(sys.argv[1]).read()).group(1))" "$CFG")
if [ -e "$OUT" ]; then echo "Refusing to overwrite $OUT"; exit 1; fi
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
echo "Job ${SLURM_JOB_ID:-local} | cfg=$CFG | host=$(hostname) | git=$(git rev-parse --short HEAD)"
export TQDM_DISABLE=1
python -m scripts.evaluate_retrieval_disease --config "$CFG"

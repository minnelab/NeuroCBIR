#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 72:00:00
#SBATCH -J losscmp_e2e
# Loss comparison END-TO-END (NeuroCBIR encoder + projector on full VAE latent), one loss per job.
# Usage (from repo root):
#   sbatch -o <dir>/<run>/slurm-%j.out dev/review_experiments/loss_comparison/run_loss_comparison_e2e.sbatch <root_name> <run>
set -euo pipefail
ROOT=${1:?root}; M=${2:?run}
REPO=${REPO:-$(git rev-parse --show-toplevel)}
D=dev/data_private/review_experiments/loss_comparison/${ROOT}/${M}
module purge
module load GPU/Miniforge/26.9.4-1-eb
set +u; eval "$(mamba shell hook --shell bash)"; mamba activate "${NEUROCBIR_ENV:-neurocbir}"; set -u
echo "python=$(which python)"
cd "$REPO"
echo "Job ${SLURM_JOB_ID:-local} | run=${M} | dir=${D} | host=$(hostname) | git=$(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted"
nvidia-smi --query-gpu=name,memory.total --format=csv
step() { echo "=== $(date '+%F %T') $* ==="; }
export TQDM_DISABLE=1 PYTHONHASHSEED=0
# tensorboard must be installed in the environment
if ! ls "$D"/logs/*/checkpoint.pth >/dev/null 2>&1; then
  step "train_contrastive_model"; SECONDS=0
  python -m dev.scripts.whole_brain.train_contrastive_model --config "$D/configs/train_contrastive_model.py"
  echo "Training wall time: ${SECONDS} s"
fi
python - "$D" <<'PY'
import sys, glob, torch
from dev.utils import load_config_from_path
d = sys.argv[1]
cfg = load_config_from_path(f"{d}/configs/train_contrastive_model.py")
ck = glob.glob(f"{d}/logs/*/checkpoint.pth"); assert len(ck) == 1, ck
c = torch.load(ck[0], map_location="cpu", weights_only=False)
exp = cfg["num_epochs"] * cfg["n_batches_per_file"]
print(f"checkpoint {ck[0]}: epoch={c['epoch']} total_counter={c['total_counter']} expected={exp} loss_type={cfg['loss_type']}")
assert c["total_counter"] == exp, "Training did not complete the step budget"
PY
step "run_cl_embedding"; python -m dev.scripts.whole_brain.run_cl_embedding --config "$D/configs/run_cl_embedding.py"
step "run_cbir_eval";    python -m dev.scripts.whole_brain.run_cbir_eval    --config "$D/configs/run_cbir_eval.py"
step "run_sim_eval";     python -m dev.scripts.whole_brain.run_sim_eval     --config "$D/configs/run_sim_eval.py"
step "done"

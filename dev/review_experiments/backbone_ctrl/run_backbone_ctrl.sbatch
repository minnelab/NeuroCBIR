#!/bin/bash
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH -c 72
#SBATCH --gpus 1
#SBATCH -t 72:00:00
#SBATCH -J bbctrl
#
# Backbone-control experiment, one model per job.
# Usage (from repo root):
#   sbatch -o <root>/<model>/slurm-%j.out dev/data_private/results/whole_brain/backbone_ctrl/run_backbone_ctrl.sbatch <root_rel> <model>
#   <root_rel> is relative to dev/data_private/results/whole_brain/ (e.g. backbone_ctrl or backbone_ctrl/_smoke)
set -euo pipefail

ROOT_REL=${1:?root}
M=${2:?model}
REPO=${REPO:-$(git rev-parse --show-toplevel)}
D=dev/data_private/results/whole_brain/${ROOT_REL}/${M}

module purge
module load GPU/Miniforge/26.9.4-1-eb  # 26.3.2-2-eb was retired on the GPU nodes (Nov 2026)
set +u   # mamba hook/activate scripts reference unset variables
eval "$(mamba shell hook --shell bash)"
mamba activate "${NEUROCBIR_ENV:-neurocbir}"
set -u
echo "python=$(which python)"

cd "$REPO"
echo "Job ${SLURM_JOB_ID:-local} | model=${M} | dir=${D} | host=$(hostname) | git=$(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, monai; print('torch', torch.__version__, 'monai', monai.__version__, 'cuda', torch.cuda.is_available())"

step() { echo "=== $(date '+%F %T') $* ==="; }
export TQDM_DISABLE=1  # keep logs small (tqdm honours this env var)
export PYTHONHASHSEED=0
# tensorboard (+ missing deps, pinned, --no-deps) is not in the neurocbir env; isolated overlay, env untouched:
#   tensorboard==2.20.0 tensorboard-data-server==0.7.2 absl-py==2.3.1 grpcio==1.74.0 markdown==3.8.2 protobuf==6.32.0 werkzeug==3.1.3
# tensorboard must be installed in the environment

# 0) Frozen-feature baseline with the current evaluation code (sanity check vs. manuscript table)
if [ ! -f "$D/frozen/metrics.json" ]; then
  step "frozen: run_cbir_eval"; python -m dev.scripts.whole_brain.run_cbir_eval --config "$D/frozen/configs/run_cbir_eval.py"
fi
if [ ! -f "$D/frozen/spearman_metrics.json" ]; then
  step "frozen: run_sim_eval"; python -m dev.scripts.whole_brain.run_sim_eval --config "$D/frozen/configs/run_sim_eval.py"
fi

# 1) Features -> npz
if [ ! -f "$D/features/features.npz" ]; then
  step "prepare_backbone_features"; python -m dev.scripts.whole_brain.prepare_backbone_features --config "$D/configs/prepare_features.py"
fi

# 2) MPRCL training of the projector (single run; never restarted automatically)
if ! ls "$D"/logs/*/checkpoint.pth >/dev/null 2>&1; then
  step "train_contrastive_model"
  SECONDS=0
  TQDM_DISABLE=1 python -m dev.scripts.whole_brain.train_contrastive_model --config "$D/configs/train_contrastive_model.py"
  echo "Training wall time: ${SECONDS} s"
fi

# Guard: the checkpoint must have completed the full step budget (no partial checkpoints)
python - "$D" <<'EOF'
import sys, glob, torch
from dev.utils import load_config_from_path
d = sys.argv[1]
cfg = load_config_from_path(f"{d}/configs/train_contrastive_model.py")
ck = glob.glob(f"{d}/logs/*/checkpoint.pth"); assert len(ck) == 1, ck
c = torch.load(ck[0], map_location="cpu", weights_only=False)
expected = cfg["num_epochs"] * cfg["n_batches_per_file"]
print(f"checkpoint {ck[0]}: epoch={c['epoch']} total_counter={c['total_counter']} expected={expected}")
assert c["total_counter"] == expected, "Training did not complete the step budget"
EOF

# 3) Embeddings, 4) retrieval metrics, 5) MS-SSIM Spearman
step "run_cl_embedding";  python -m dev.scripts.whole_brain.run_cl_embedding --config "$D/configs/run_cl_embedding.py"
step "run_cbir_eval";     python -m dev.scripts.whole_brain.run_cbir_eval    --config "$D/configs/run_cbir_eval.py"
step "run_sim_eval";      python -m dev.scripts.whole_brain.run_sim_eval     --config "$D/configs/run_sim_eval.py"
step "done"

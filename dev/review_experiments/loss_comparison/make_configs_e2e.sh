#!/bin/bash
# Loss comparison, end-to-end (review round 1, "Limited methodological novelty"): Multi-Similarity loss and
# Ranked List Loss trained exactly like NeuroCBIR whole-brain CL: same 3D MONAI encoder + projector (256 -> 32),
# same full VAE latent input [8, 20, 22, 26] (no channel averaging), same sampler, batch, optimizer and step budget.
# Encoder/projector/data settings copied from results/whole_brain/eval__d_32__ahn_02__lsn_02__asn_02__pn_005__lhn_0
# and logs/20260110_210700/config.json (final model). Only the loss differs. MPRCL row = manuscript NeuroCBIR model.
# Usage (from repo root):
#   bash dev/review_experiments/loss_comparison/make_configs_e2e.sh <root_name> <num_epochs>
#   full: ... e2e 2341  (2341 x 300 = 702,300 steps = final NeuroCBIR checkpoint)   smoke: ... _smoke_e2e 1
set -euo pipefail
ROOT=${1:?root name}; NUM_EPOCHS=${2:?num_epochs}
REPO=${REPO:-$(git rev-parse --show-toplevel)}
BASE_REL=dev/data_private/review_experiments/loss_comparison/${ROOT}
declare -A TYPE=([multisimilarity]=ms [rankedlist]=rll)
declare -A PARAMS=(
  [multisimilarity]='{"alpha": 2.0, "beta": 50.0, "base": 1.0, "epsilon": 0.1}'
  [rankedlist]='{"alpha": 1.2, "margin": 0.4, "t_n": 10.0, "lam": 0.5}'
)
for M in multisimilarity rankedlist; do
  OUT_REL=${BASE_REL}/${M}; OUT_ABS=${REPO}/${OUT_REL}; C=${OUT_ABS}/configs
  if [ -e "$C" ]; then echo "Exists, skipping (no overwrite): $C"; continue; fi
  mkdir -p "$C"
  cat > "$C/shared_config.py" <<EOF
# Loss comparison end-to-end: ${M} (loss_type=${TYPE[$M]}), NeuroCBIR whole-brain encoder + projector on full VAE latent.
config = {
    "model_name": "${M}",
    "data_path": "${NEUROCBIR_DATA:?set NEUROCBIR_DATA}/",
    "output_dir": "${OUT_REL}/",
    "dataset_index_file_name": "whole_brain/dataset_index.csv",
    "metadata_file_name": "combined_metadata.csv",
    "batch_size": 32,
    "proj_params": {"input_shape": [8, 20, 22, 26], "projector_dims": [256], "final_dim": 32},
    "encoder_params": {
        "spatial_dims": 3, "in_channels": 8, "channels": [64, 128, 256], "out_channels": 256,
        "num_res_blocks": [2, 2, 2], "norm_num_groups": 8, "norm_eps": 1e-5,
        "attention_levels": [False, False, False], "with_nonlocal_attn": False, "include_fc": False,
    },
}
EOF
  cat > "$C/train_contrastive_model.py" <<EOF
# Same encoder, projector, sampler, batch composition, optimizer and step budget as NeuroCBIR whole-brain CL; only the loss differs.
from dev.utils import load_config_from_path
import os
config = load_config_from_path(os.path.join(os.path.dirname(__file__), "shared_config.py"))
config.update({
    "resume_path": "",
    "base_logging_path": "${OUT_ABS}/logs/",
    "partition": "train",
    "num_epochs": ${NUM_EPOCHS},
    "batch_size": 128,
    "group_size": 3,
    "groups_per_batch": 20,
    "n_batches_per_file": 300,
    "lr": 0.0001,
    "loss_type": "${TYPE[$M]}",
    "loss_params": ${PARAMS[$M]},
})
EOF
  cat > "$C/run_cl_embedding.py" <<'EOF'
from dev.utils import load_config_from_path
import os, glob
config = load_config_from_path(os.path.join(os.path.dirname(__file__), "shared_config.py"))
_logs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
_ckpts = sorted(glob.glob(os.path.join(_logs, "*", "checkpoint.pth")))
if len(_ckpts) != 1:
    raise RuntimeError(f"Expected exactly one training run in {_logs}, found {len(_ckpts)}: {_ckpts}")
config["resume_path"] = _ckpts[0]
EOF
  cat > "$C/run_cbir_eval.py" <<EOF
from dev.utils import load_config_from_path
config = load_config_from_path("${C}/shared_config.py")
config.update({"embedding_file": "projected_embeddings.parquet", "project_filter": "", "class_column": "subject",
               "top_k_values": [1, 5], "bias_columns": ["partition", "project"]})
EOF
  cat > "$C/run_sim_eval.py" <<EOF
from dev.utils import load_config_from_path
config = load_config_from_path("${C}/shared_config.py")
config.update({"embedding_file": "projected_embeddings.parquet", "project_filter": "", "class_column": "subject",
               "msssim_file_name": "original/ms_ssim_sample.csv",
               "bias_columns": ["partition", "project", "disease", "field_strength", "manufacturer", "model_name"]})
EOF
  echo "Created configs for $M (loss_type=${TYPE[$M]}) in $OUT_REL"
done

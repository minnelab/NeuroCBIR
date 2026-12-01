#!/bin/bash
# Generates the configs for the controlled "same loss, different backbone" experiment
# (reviewer comment: "ResNet variants are not fine-tuned for retrieval").
#
# For every frozen feature extractor in dev/data_private/multi_comp/<model>/projected_embeddings.parquet,
# the NeuroCBIR contrastive stage (MPRCL, same sampler, batch size, optimizer, projector, step budget)
# is trained on the precomputed pooled features instead of the VAE latent mu.
#
# Usage (from repo root):
#   bash dev/data_private/results/whole_brain/backbone_ctrl/make_configs.sh <root_dir> <num_epochs>
#   e.g. full run:  ... backbone_ctrl 2341      (2341 x 300 = 702,300 steps = released NeuroCBIR CL checkpoint)
#        smoke run: ... backbone_ctrl/_smoke 1
set -euo pipefail

ROOT_REL=${1:?root dir under dev/data_private/results/whole_brain/}
NUM_EPOCHS=${2:?num_epochs}
REPO=${REPO:-$(git rev-parse --show-toplevel)}
BASE_REL=dev/data_private/results/whole_brain/${ROOT_REL}

declare -A DIMS=(
  [resnet10]=512 [resnet50]=2048 [resnet101]=2048
  [cnn_pretrained_model]=256 [large_scale_medical]=1536
  [brainiac]=768 [fomo25]=256 [random_baseline]=4
)

for M in "${!DIMS[@]}"; do
  D=${DIMS[$M]}
  OUT_REL=${BASE_REL}/${M}
  OUT_ABS=${REPO}/${OUT_REL}
  C=${OUT_ABS}/configs
  if [ -e "$C" ]; then echo "Exists, skipping (no overwrite): $C"; continue; fi
  mkdir -p "$C" "${OUT_ABS}/frozen/configs"

  cat > "$C/shared_config.py" <<EOF
# Backbone-control experiment: ${M} (frozen features, D=${D}) + NeuroCBIR contrastive stage (MPRCL).
config = {
    "model_name": "${M}",
    "source_features": "${REPO}/dev/data_private/multi_comp/${M}/projected_embeddings.parquet",
    "features_dir": "${OUT_ABS}/features/",
    "feature_dim": ${D},
    "data_path": "${NEUROCBIR_DATA:?set NEUROCBIR_DATA}/",
    # absolute path: os.path.join(data_path, <abs>) returns <abs>
    "dataset_index_file_name": "${OUT_ABS}/features/dataset_index.csv",
    "metadata_file_name": "combined_metadata.csv",
    "output_dir": "${OUT_REL}/",
    "batch_size": 32,  # inference batch size (run_cl_embedding)
    "encoder_type": "identity",  # no conv encoder E': inputs are already pooled vectors
    "proj_params": {
        "input_shape": [${D}, 1, 1, 1],
        "projector_dims": [256],  # as NeuroCBIR (eval__d_32__ahn_02__lsn_02__asn_02__pn_005)
        "final_dim": 32,
    },
}
EOF

  cat > "$C/prepare_features.py" <<'EOF'
from dev.utils import load_config_from_path
import os
config = load_config_from_path(os.path.join(os.path.dirname(__file__), "shared_config.py"))
EOF

  cat > "$C/train_contrastive_model.py" <<EOF
# Identical to the NeuroCBIR whole-brain CL run except encoder_type/input_shape and num_epochs budget.
# Seed: set_determinism(0) inside train_contrastive_model.py (python, numpy, torch).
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
    "loss_params": {
        "lambda_sn": 0.2,
        "lambda_hn": 0.1,
        "alpha_sn": 0.2,
        "alpha_hn": 0.2,
        "lower_perc": 0.05,
        "upper_perc": 0.95,
    },
})
EOF

  cat > "$C/run_cl_embedding.py" <<'EOF'
# Uses the final checkpoint of the (single) training run in logs/.
from dev.utils import load_config_from_path
import os, glob
config = load_config_from_path(os.path.join(os.path.dirname(__file__), "shared_config.py"))
_logs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
_ckpts = sorted(glob.glob(os.path.join(_logs, "*", "checkpoint.pth")))
if len(_ckpts) != 1:
    raise RuntimeError(f"Expected exactly one training run in {_logs}, found {len(_ckpts)}: {_ckpts}")
config["resume_path"] = _ckpts[0]
EOF

  # Evaluation: identical to the NeuroCBIR run (eval__d_32__ahn_02__lsn_02__asn_02__pn_005/configs)
  for ROLE in trained frozen; do
    if [ "$ROLE" = trained ]; then CD=$C; EMB='"projected_embeddings.parquet"'; ODIR=''
    else CD=${OUT_ABS}/frozen/configs; EMB="\"${REPO}/dev/data_private/multi_comp/${M}/projected_embeddings.parquet\""; ODIR="config[\"output_dir\"] = \"${OUT_REL}/frozen/\""
    fi
    cat > "$CD/run_cbir_eval.py" <<EOF
from dev.utils import load_config_from_path
import os
config = load_config_from_path("${C}/shared_config.py")
${ODIR}
config.update({
    "embedding_file": ${EMB},
    "project_filter": "",
    "class_column": "subject",
    "top_k_values": [1, 5],
    "bias_columns": ["partition", "project"],
})
EOF
    cat > "$CD/run_sim_eval.py" <<EOF
from dev.utils import load_config_from_path
import os
config = load_config_from_path("${C}/shared_config.py")
${ODIR}
config.update({
    "embedding_file": ${EMB},
    "project_filter": "",
    "class_column": "subject",
    "msssim_file_name": "original/ms_ssim_sample.csv",
    "bias_columns": ["partition", "project", "disease", "field_strength", "manufacturer", "model_name"],
})
EOF
  done
  echo "Created configs for $M (D=$D) in $OUT_REL"
done

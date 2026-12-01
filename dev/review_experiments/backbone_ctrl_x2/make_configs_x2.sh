#!/bin/bash
# Continuation of the backbone-control runs: resume each final checkpoint of
# dev/data_private/results/whole_brain/backbone_ctrl/<model> (702,300 steps) and train another
# 2341 x 300 = 702,300 steps (num_epochs 4682 total => total_counter 1,404,600). Everything else identical.
# Configs are copied from the original run with paths redirected to this folder; originals are untouched.
set -euo pipefail
REPO=${REPO:-$(git rev-parse --show-toplevel)}
SRC_REL=dev/data_private/results/whole_brain/backbone_ctrl
DST_REL=dev/data_private/review_experiments/backbone_ctrl_x2
for M in resnet10 resnet50 resnet101 cnn_pretrained_model large_scale_medical brainiac fomo25 random_baseline; do
  C=$REPO/$DST_REL/$M/configs
  if [ -e "$C" ]; then echo "Exists, skipping: $C"; continue; fi
  CK=$(ls $REPO/$SRC_REL/$M/logs/*/checkpoint.pth); [ $(echo "$CK" | wc -l) -eq 1 ]
  mkdir -p "$C"
  for f in shared_config.py prepare_features.py train_contrastive_model.py run_cl_embedding.py run_cbir_eval.py run_sim_eval.py; do
    sed "s#$SRC_REL/#$DST_REL/#g" "$REPO/$SRC_REL/$M/configs/$f" > "$C/$f"
  done
  sed -i -e "s#\"resume_path\": \"\"#\"resume_path\": \"$CK\"#" -e "s#\"num_epochs\": 2341#\"num_epochs\": 4682#" "$C/train_contrastive_model.py"
  grep -q "\"resume_path\": \"$CK\"" "$C/train_contrastive_model.py"; grep -q '"num_epochs": 4682' "$C/train_contrastive_model.py"
  echo "Created $C (resume from $CK)"
done

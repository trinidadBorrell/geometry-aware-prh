#!/usr/bin/env bash
# Held-out layer selection and fixed-depth layer control for null-calibrated mutual kNN over all k.
# Every LLM x LVM pair in the val model set (the model-type ablation), WiT, N = 1024.
#   1. held-out selection: per random half split of the query items, pick the layer pair on one half
#      (largest area under NC) and score it on the other half, in both directions
#   2. control: score layer pairs at fixed relative depths on all items, with no selection
# Neighbors are found among all N items; the null is the exact k/(N-1), so no permutations run.
# Writes one {llm}_{lvm}_mutual_knn_all_k_k10_layer_control.npy per pair.
# Run from the repository root.
set -euo pipefail

pip install -r requirements.txt
cd geometry_aware_convergence

OUT_PATH=${OUT_PATH:-/workspace/results/emily/mutual_knn_all_k_layer_control}
HELDOUT_SPLITS=${HELDOUT_SPLITS:-10}
CONTROL_DEPTHS=${CONTROL_DEPTHS:-0.5,0.75,1.0}
SEED=${SEED:-0}

python measure_alignment.py \
  --modality_x language --modality_y vision \
  --metric mutual_knn_all_k \
  --layer-control \
  --heldout-splits "$HELDOUT_SPLITS" \
  --control-depths "$CONTROL_DEPTHS" \
  --seed "$SEED" \
  --output_dir "$OUT_PATH"

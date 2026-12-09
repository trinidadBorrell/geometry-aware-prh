#!/usr/bin/env bash
# Controls for null-calibrated mutual kNN over all k.
# Every LLM x LVM pair in the val model set (the model-type ablation), WiT, N = 1024.
# Run from the repository root.
#
# Current step: projection control (class_structure_control.py --project-dim)
#   Repeats the class-structure control after projecting every model's features onto their top-d singular
#   directions (uncentered; untruncated this is a rotation, so only the low-variance directions are dropped).
#   Within a family, model size and width rise together, so this checks whether the item-level size slopes
#   are an effective-dimension or hubness effect. Same layer pairs as before (from the layer-control results);
#   k-means is refitted on the projected features. Also stores effective rank and hubness per layer, before
#   and after projection. Writes one {llm}_{lvm}_mutual_knn_all_k_class_control_proj{d}.npy per pair.
#
# Previous step (done; results in $TIGHTNESS_DIR): cluster tightness (class_structure_control.py --tightness)
#   For each model and each class-control labeling, the share of each item's k nearest neighbors that lie
#   in its own cluster, k = 1..N-1, in the vision model and in the language model. Reuses the layer pairs
#   and k-means labels of the class-control results, so no clustering or permutations are rerun.
#   Writes one {llm}_{lvm}_mutual_knn_all_k_cluster_tightness.npy per pair.
#
# Earlier step (done; results in $CLASS_CONTROL_DIR): class-structure control (class_structure_control.py)
#   Shuffles pairings only inside classes to measure how much of the alignment class membership alone
#   explains, at C = 8 to 128 classes. Classes come from spherical k-means on each model's own features
#   (language side and vision side separately). Uses the selected layer pair from the layer-control
#   results below, and the last layer.
#   Writes one {llm}_{lvm}_mutual_knn_all_k_class_control.npy per pair.
#
# Earlier step (done; results in $LAYER_CONTROL_DIR): held-out layer selection and fixed-depth control
#   1. held-out selection: per random half split of the query items, pick the layer pair on one half
#      (largest area under NC) and score it on the other half, in both directions
#   2. control: score layer pairs at fixed relative depths on all items, with no selection
#   Neighbors are found among all N items; the null is the exact k/(N-1), so no permutations run.
#   Writes one {llm}_{lvm}_mutual_knn_all_k_k10_layer_control.npy per pair.
set -euo pipefail

pip install -r requirements.txt
cd geometry_aware_convergence

LAYER_CONTROL_DIR=${LAYER_CONTROL_DIR:-/workspace/results/emily/mutual_knn_all_k_layer_control}
SEED=${SEED:-0}

# ---- earlier step: held-out layer selection and fixed-depth control ----
# HELDOUT_SPLITS=${HELDOUT_SPLITS:-10}
# CONTROL_DEPTHS=${CONTROL_DEPTHS:-0.5,0.75,1.0}
#
# python measure_alignment.py \
#   --modality_x language --modality_y vision \
#   --metric mutual_knn_all_k \
#   --layer-control \
#   --heldout-splits "$HELDOUT_SPLITS" \
#   --control-depths "$CONTROL_DEPTHS" \
#   --seed "$SEED" \
#   --output_dir "$LAYER_CONTROL_DIR"

# ---- previous step: class-structure control ----
# CLASS_CONTROL_DIR=${CLASS_CONTROL_DIR:-/workspace/results/emily/mutual_knn_all_k_class_control}
# NUM_CLASSES=${NUM_CLASSES:-8,16,32,64,128}
# LABEL_SOURCES=${LABEL_SOURCES:-x,y}       # x = language-side clusters, y = vision-side clusters
# LAYERS=${LAYERS:-selected,last}
# NUM_PERMS=${NUM_PERMS:-20}
# LABELS_FILE=${LABELS_FILE:-}              # optional real labels: (N,) integers in item order
#
# python class_structure_control.py \
#   --layer-control-dir "$LAYER_CONTROL_DIR" \
#   --layers "$LAYERS" \
#   --num-classes "$NUM_CLASSES" \
#   --label-sources "$LABEL_SOURCES" \
#   --num-permutations "$NUM_PERMS" \
#   --seed "$SEED" \
#   ${LABELS_FILE:+--labels-file "$LABELS_FILE"} \
#   --output_dir "$CLASS_CONTROL_DIR"

# ---- previous step: cluster tightness ----
# CLASS_CONTROL_DIR=${CLASS_CONTROL_DIR:-/workspace/results/emily/mutual_knn_all_k_class_control}
# TIGHTNESS_DIR=${TIGHTNESS_DIR:-/workspace/results/emily/mutual_knn_all_k_cluster_tightness}
# LAYERS=${LAYERS:-selected,last}
#
# python class_structure_control.py \
#   --tightness \
#   --class-control-dir "$CLASS_CONTROL_DIR" \
#   --layers "$LAYERS" \
#   --seed "$SEED" \
#   --output_dir "$TIGHTNESS_DIR"

# ---- current step: projection control ----
PROJECTION_DIR=${PROJECTION_DIR:-/workspace/results/emily/mutual_knn_all_k_projection_control}
PROJECT_DIM=${PROJECT_DIM:-256}           # models narrower than this (AugReg-tiny, 192) are left unchanged
NUM_CLASSES=${NUM_CLASSES:-16,32}
LABEL_SOURCES=${LABEL_SOURCES:-x,y}
LAYERS=${LAYERS:-selected,last}
NUM_PERMS=${NUM_PERMS:-20}

python class_structure_control.py \
  --project-dim "$PROJECT_DIM" \
  --layer-control-dir "$LAYER_CONTROL_DIR" \
  --layers "$LAYERS" \
  --num-classes "$NUM_CLASSES" \
  --label-sources "$LABEL_SOURCES" \
  --num-permutations "$NUM_PERMS" \
  --seed "$SEED" \
  --output_dir "$PROJECTION_DIR"

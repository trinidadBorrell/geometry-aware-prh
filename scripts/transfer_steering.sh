#!/usr/bin/env bash
# Cross-model steering transfer: 4 model pairs x 2 tasks (months, imdb), additive steering, mutual-kNN graph,
# rho-CCA transfer (manifold + linear) with the shuffled-pairing control.
#   1. probe every layer of each model on each task and pick its best steerable layer (no model pair needed)
#   2. run each pair at those per-model layers
# Run from the repository root. Previous layer-sweep commands are in git history (scripts/transfer_steering.sh).
set -euo pipefail

pip install -r requirements.txt
cd transferable_steering

RESULTS=${RESULTS:-/workspace/results/emily/steering_transfer_imdb_updated}
PROBE_DIR="$RESULTS/layer_probe"

LLAMA_8B="meta-llama/Meta-Llama-3.1-8B"
LLAMA_70B="meta-llama/Llama-3.1-70B"
QWEN_8B="Qwen/Qwen3-8B-Base"

# source -> target (Qwen3-32B pairs excluded)
PAIRS=(
  "$LLAMA_8B $QWEN_8B"
  "$LLAMA_8B $LLAMA_70B"
  "$QWEN_8B $LLAMA_8B"
  "$QWEN_8B $LLAMA_70B"
)
TASKS=(imdb)
MODE=additive

# rho-CCA PCA width per side: months has only 84 prompts, so keep it small to limit overfitting
cca_pca() { if [ "$1" = months ]; then echo 16; else echo 32; fi; }

# IMDb (aclImdb v1): download once into the rho-CCA cache that tasks/imdb.py looks in, unless IMDB_DIR is set
export IMDB_DIR=${IMDB_DIR:-$HOME/.cache/rho-cca/datasets/imdb}
if [ ! -d "$IMDB_DIR/aclImdb/train/pos" ] && [ ! -d "$IMDB_DIR/train/pos" ]; then
  mkdir -p "$IMDB_DIR"
  curl -L https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz | tar -xz -C "$IMDB_DIR"
fi

slug() { echo "$1" | sed 's#.*/##'; }

# 1. layer probe: each model once per task (writes layer_probe_<task>_<model>.json with the selected layer)
for task in "${TASKS[@]}"; do
  python run_steering.py --task "$task" --mode "$MODE" --probe-layers \
    --probe-models "$LLAMA_8B" "$QWEN_8B" "$LLAMA_70B" \
    --out-dir "$PROBE_DIR"
done

# 2. transfer runs at the probed layers, with the shuffled-pairing control
for task in "${TASKS[@]}"; do
  for pair in "${PAIRS[@]}"; do
    read -r A B <<< "$pair"
    python run_steering.py --task "$task" --mode "$MODE" --graph mknn \
      --model-a "$A" --model-b "$B" \
      --layers-from "$PROBE_DIR" \
      --rho-cca --shuffle-control --cca-pca "$(cca_pca "$task")" \
      --out-dir "$RESULTS/$task/$(slug "$A")__to__$(slug "$B")"
  done
done

# Replacement-mode ablation on one pair (paper's linear baseline); uncomment to run.
# python run_steering.py --task months --mode replace --graph mknn --model-a "$LLAMA_8B" --model-b "$LLAMA_70B" \
#   --layers-from "$PROBE_DIR" --rho-cca --shuffle-control --cca-pca 16 \
#   --out-dir "$RESULTS/months_replace/$(slug "$LLAMA_8B")__to__$(slug "$LLAMA_70B")"

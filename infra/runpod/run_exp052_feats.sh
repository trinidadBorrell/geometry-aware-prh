#!/usr/bin/env bash
# exp-052: features of the full caption sets for the LLMs in LLMS (comma-separated, in order), on one of several GPU pods.
# Skips what is stored. Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never).
#   cd /root/geometry-aware-prh && LLMS=.. TOKENS=3000 setsid nohup bash infra/runpod/run_exp052_feats.sh > <log> 2>&1 < /dev/null & disown
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-052-word-disjoint
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HUB_CACHE"
echo "code $(git rev-parse HEAD), $LLMS"
timeout "${MAXTIME:-4h}" uv run --no-sync python experiments/exp-052-word-disjoint/extract.py feats \
  --e1 "$RES/exp-036-regime-ladder" --exp029 "$RES/exp-029-ood-word-vectors" --exp046 "$RES/exp-046-unimodal" --vectors /root/vectors \
  --exp016 "$RES/exp-016-positive-controls" --exp034 "$RES/exp-034-coco-replication" --tags "$OUT/tags" --out "$OUT/feats" --lists "$OUT/lists" \
  --llms "$LLMS" --tokens "${TOKENS:-3000}"
echo "job exit status: $?"
GRACE=${GRACE:-900}
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

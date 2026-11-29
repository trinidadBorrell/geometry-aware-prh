#!/usr/bin/env bash
# exp-033: SugarCrepe++ (COCO val2017) through the representation ladder, on one GPU pod.
# Needs the SugarCrepe++ json files at $DATA (scp data/external/sugarcrepe_pp first). Launch detached:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp033.sh > /workspace/results/oddharak/exp-033.log 2>&1 < /dev/null & disown"
# Model caches: timm ViTs and GloVe are read from the volume's HF cache when present there,
# otherwise downloaded to container disk (the volume is near quota). LLMs: exp-032 B's lookup.
# Terminates its own pod GRACE seconds after the job, whatever its exit status (GRACE=-1 keeps it).
# Never `pkill sleep` on a pod: the container's keep-alive is a sleep too.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
PERSON=${PERSON:-oddharak}
OUT=/workspace/results/$PERSON/exp-033-meaning-reorder
DATA=${DATA:-/root/sugarcrepe_pp}
IMAGES=/root/coco_val2017
STAGES=${STAGES:-items,vit,score}
GRACE=${GRACE:-600}
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
HUB=/root/hf-scratch
for c in /workspace/hf/hub /workspace/.cache/huggingface/hub; do
  if [ -d "$c/models--timm--vit_giant_patch14_dinov2.lvd142m" ]; then HUB=$c; break; fi
done
export HF_HUB_CACHE=$HUB
echo "HF_HUB_CACHE=$HF_HUB_CACHE"
mkdir -p "$OUT" /root/hf-scratch
git rev-parse HEAD > "$OUT/git_sha.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ls "$DATA" || { echo "SugarCrepe++ data missing at $DATA"; exit 1; }

job() {
  set -e
  R="uv run --no-sync python experiments/exp-033-meaning-reorder/run.py --out $OUT --data $DATA --images $IMAGES"
  for stage in ${STAGES//,/ }; do
    if [ "$stage" = score ]; then
      # GloVe is not in the volume's cache: download it to container disk, not the volume
      HF_HUB_CACHE=/root/hf-scratch $R --stages score
    else
      $R --stages "$stage"
    fi
  done
}

( job ); status=$?
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

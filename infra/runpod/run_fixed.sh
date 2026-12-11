#!/usr/bin/env bash
# E1/E2 text baselines fixed outside the evaluation captions (exp-036 run_fixed.py; protocol
# changelog 2026-12-11). Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_fixed.sh > /workspace/results/oddharak/fixed-baselines.log 2>&1 < /dev/null & disown"
# Rows go to the E1 folder (rows-fixed.jsonl, items/) and to exp-037-capability-panel/lexical/.
# PRH's 17 vision models on COCO-1024 are extracted to container disk if the cache lacks them.
# Terminates its own pod GRACE s after the end (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
S=/root/fixed
GRACE=${GRACE:-1800}
STAGES=${STAGES:-e1,ties,coco,e2}
X29=$RES/exp-029-ood-word-vectors
COCO_ROOT=${COCO_ROOT:-$S/activations}
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
export UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
mkdir -p "$S" "$HF_HUB_CACHE"
for d in /workspace/hf/hub/models--* /workspace/hf/hub/datasets--*; do
  [ -d "$d" ] && [ ! -e "$HF_HUB_CACHE/$(basename "$d")" ] && ln -s "$d" "$HF_HUB_CACHE/"
done
git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

has() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
job() {
  set -e
  R="uv run --no-sync python"
  if has e1; then
    $R experiments/exp-036-regime-ladder/run_fixed.py e1 --out "$RES/exp-036-regime-ladder" --exp029 "$X29"
  fi
  if has ties; then
    $R experiments/exp-036-regime-ladder/run_fixed.py ties --out "$RES/exp-036-regime-ladder" --exp029 "$X29"
  fi
  if has coco; then
    $R experiments/exp-034-coco-replication/prepare.py data --out "$S/coco" --raw "$S/raw"
    $R experiments/exp-034-coco-replication/prepare.py vit --only-1024 --out "$S/coco" --raw "$S/raw" \
      --cache "$COCO_ROOT" --scratch "$S"
  fi
  if has e2; then
    [ -s "$S/wit_texts.json" ] || $R experiments/exp-031-shuffled-capability/extract.py texts --texts "$S/wit_texts.json"
    $R experiments/exp-036-regime-ladder/run_fixed.py e2 --out "$RES/exp-037-capability-panel/lexical" \
      --exp029 "$X29" --wit-texts "$S/wit_texts.json" --coco-texts "$S/coco/coco1024.json" \
      --wit-root /workspace/activations --coco-root "$COCO_ROOT"
  fi
}

( job ); status=$?
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

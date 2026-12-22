#!/usr/bin/env bash
# exp-054 on two GPU pods. ROLE=a: the 8B pair. ROLE=b: every smaller model. Resumes per model and caption set.
#   cd /root/geometry-aware-prh && ROLE=a setsid nohup bash infra/runpod/run_exp054.sh > /workspace/results/oddharak/exp-054-a.log 2>&1 < /dev/null & disown
# Weights go to container disk. Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf-scratch HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
E52=$RES/exp-052-word-disjoint
KEEP=$RES/exp-054-embedding-models/$ROLE
OUT=/root/out  # everything on container disk: the volume can hit its quota. Scores are copied to KEEP at the end.
GRACE=${GRACE:-1200}
S=Qwen/Qwen3-Embedding-0.6B,Qwen/Qwen3-0.6B-Base,ibm-granite/granite-embedding-small-english-r2,ibm-granite/granite-embedding-english-r2,unsloth/embeddinggemma-300m
if [ "$ROLE" = a ]; then M=Qwen/Qwen3-Embedding-8B,Qwen/Qwen3-8B-Base; SMOKE=Qwen/Qwen3-Embedding-0.6B; else M=$S,Qwen/Qwen3-Embedding-4B,Qwen/Qwen3-4B-Base; SMOKE=$S; fi
mkdir -p "$OUT" /root/activations
echo "role $ROLE, code $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max; df -h /root | tail -1
uv pip install --quiet --no-deps sentence-transformers==5.1.0
py() { timeout "${MAXTIME:-3h}" uv run --no-sync python "$@"; }
X() { py experiments/exp-054-embedding-models/extract.py "$@" --e1 $RES/exp-036-regime-ladder --tags $E52/tags --store /root/activations; }
knn() { py experiments/exp-052-word-disjoint/score.py knn --e1 $RES/exp-036-regime-ladder --exp029 $RES/exp-029-ood-word-vectors --exp046 $RES/exp-046-unimodal --vectors /root --tags $E52/tags "$@"; }
status=0
if [ -z "${SKIP_SMOKE:-}" ]; then
echo "=== smoke"
X lists,kn --models "$SMOKE" --limit 1500 --perms 2 --sets coco/c1,docci/dfull --lists /root/smoke/nn --deep /root/smoke/deep --out /root/smoke || status=1
[ $status = 0 ] && { knn --limit 1500 --sets coco/c1 --perms 2 --vision dinov2g --lists /root/smoke/nn --out /root/smoke || status=1; }
fi
if [ $status = 0 ]; then
  echo "=== run"
  { X lists --models "$M" --lists /root/nn --deep /root/deep --out "$OUT" && knn --lists /root/nn --out "$OUT"; } || status=1
  [ $status = 0 ] && { X kn,cka --models "$M" --lists /root/nn --deep /root/deep --out "$OUT" || status=1; }
fi
mkdir -p "$KEEP" && cp -r "$OUT/." "$KEEP/" && diff -rq "$OUT" "$KEEP" && kept=1 || kept=0
echo "scores on the volume: $kept"
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ] && [ $kept = 1 ]; then  # never terminate with the only copy on container disk
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

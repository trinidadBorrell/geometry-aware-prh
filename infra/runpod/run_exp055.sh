#!/usr/bin/env bash
# exp-055 on one GPU pod: check against exp-052, smoke test, every caption set. Resumes per set.
#   cd /root/geometry-aware-prh && CODE=<sha> setsid nohup bash infra/runpod/run_exp055.sh > /root/exp-055.log 2>&1 < /dev/null & disown
# Results and log go to container disk and are copied to the volume at the end; then the pod terminates itself after GRACE seconds (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf-scratch HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
KEEP=$RES/exp-055-overlap-frontier
OUT=/root/out
GRACE=${GRACE:-1200}
mkdir -p "$OUT" /root/vectors "$KEEP"
echo "code ${CODE:-unknown}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max; df -h /root | tail -1
get() {  # resumes, and reconnects when the server slows down
  local f=/root/vectors/$1
  ok() { python3 -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$f" 2>/dev/null; }
  ok && return 0
  for _ in $(seq 200); do curl -fsSL -C - --speed-limit 500000 --speed-time 10 -o "$f" "$2" && break; sleep 2; done
  ok
}
get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & g=$!
get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip && wait $g || echo "Error: vectors"
X() { timeout "${MAXTIME:-4h}" uv run --no-sync python experiments/exp-055-overlap-frontier/run.py --e1 $RES/exp-036-regime-ladder --exp029 $RES/exp-029-ood-word-vectors \
  --exp046 $RES/exp-046-unimodal --exp052 $RES/exp-052-word-disjoint --vectors /root/vectors --prep $KEEP/prep "$@"; }
mkdir -p /root/smoke && cp $RES/exp-052-word-disjoint/wikitext103_df.json "$OUT/" && cp "$OUT/wikitext103_df.json" /root/smoke/  # WikiText counts of every token, exp-052
status=0
[ -n "${SKIP_SMOKE:-}" ] || { echo "=== smoke"
X --out /root/smoke --limit 1500 --pool 150 --draws 2 --perms 3 --sets docci/dfull --taus 0.03,0.05 --vision dinov2g --llms Qwen/Qwen2.5-0.5B,Qwen/Qwen2.5-7B || status=1
[ $status = 0 ] && { echo "=== check"; X --out "$OUT" --check --sets coco/c1,docci/dfull || status=1; }; }
[ $status = 0 ] && { echo "=== run"; X --out "$OUT" --sets "${SETS:-docci/dfull,wit/gfull,coco/c1,wit/orig}" || status=1; }
echo "job exit status: $status"
mkdir -p "$KEEP/scores" && cp "$OUT"/*.jsonl "$OUT"/*.npz "$KEEP/scores/" && for f in "$OUT"/*.jsonl "$OUT"/*.npz; do cmp "$f" "$KEEP/scores/$(basename "$f")" || exit 1; done && kept=1 || kept=0
cp /root/exp-055.log "$KEEP/" 2>/dev/null
echo "scores on the volume: $kept"
if [ "$GRACE" -ge 0 ] && { [ $kept = 1 ] || [ $status = 1 ]; }; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

#!/usr/bin/env bash
# exp-058 on one GPU pod: PARTS="models lexical": check against exp-046, smoke test, every pair. Resumes per set and part.
#   cd /root/geometry-aware-prh && CODE=<sha> setsid nohup bash infra/runpod/run_exp058.sh > /root/exp-058.log 2>&1 < /dev/null & disown
# Needs coco_two.json (prep.py) in /root/up. Results go to container disk and are copied to the volume after every set.
# The pod terminates itself GRACE seconds after the job (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf-scratch HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
KEEP=$RES/exp-058-unimodal-disjoint
OUT=/root/out
GRACE=${GRACE:-1200}
PARTS=${PARTS:-models lexical}
mkdir -p "$OUT" /root/smoke /root/vectors "$KEEP/scores"
echo "code ${CODE:-unknown}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max
get() {  # resumes, and reconnects when the server slows down
  local f=/root/vectors/$1
  ok() { python3 -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$f" 2>/dev/null; }
  ok && return 0
  for _ in $(seq 200); do curl -fsSL -C - --speed-limit 500000 --speed-time 10 -o "$f" "$2" && break; sleep 2; done
  ok
}
X() { timeout "${MAXTIME:-4h}" uv run --no-sync python experiments/exp-058-unimodal-disjoint/run.py --e1 $RES/exp-036-regime-ladder --exp029 $RES/exp-029-ood-word-vectors \
  --exp046 $RES/exp-046-unimodal --exp055 $RES/exp-055-overlap-frontier/scores --vectors /root/vectors --prep $RES/exp-055-overlap-frontier/prep "$@"; }
keep() { cp "$OUT"/*.jsonl "$OUT"/*.npz "$KEEP/scores/" 2>/dev/null; cp /root/exp-058.log "$KEEP/scores/"; }
status=0
Q="--two /root/up/coco_two.json"
S="$Q --limit 1500 --pool 150 --draws 2 --perms 3 --sets coco/c1 --vision dinov2g,maeh --llms Qwen/Qwen2.5-1.5B,unsloth/gemma-2-2b"
case " $PARTS " in *" models "*)
  echo "=== check"; X --out "$OUT" --check || status=1
  [ $status = 0 ] && { echo "=== smoke, models"; X --out /root/smoke $S --parts models || status=1; }
  [ $status = 0 ] && { echo "=== run, models"; X --out "$OUT" $Q --parts models --sets coco/c1 || status=1; keep; }
  [ $status = 0 ] && { X --out "$OUT" --parts models --sets wit/orig || status=1; keep; } ;;
esac
case " $PARTS " in *" lexical "*)
  get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip || { echo "Error: vectors"; status=1; }
  get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip || { echo "Error: vectors"; status=1; }
  [ $status = 0 ] && { echo "=== smoke, lexical"; X --out /root/smoke $S --parts lexical || status=1; }
  [ -f /root/smoke/wikitext103_df.json ] && cp /root/smoke/wikitext103_df.json "$OUT/"
  [ $status = 0 ] && { echo "=== run, lexical"; X --out "$OUT" $Q --parts lexical || status=1; keep; } ;;
esac
echo "job exit status: $status"
kept=1; for f in "$OUT"/*.jsonl "$OUT"/*.npz; do cmp "$f" "$KEEP/scores/$(basename "$f")" || kept=0; done
echo "scores on the volume: $kept"
keep
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

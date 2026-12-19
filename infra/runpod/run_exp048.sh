#!/usr/bin/env bash
# exp-048 pilot on one GPU pod: partial alignment on COCO caption 1, from features on the volume (no forward passes).
# A smoke run (500 images, two LLMs, 20 re-pairings) goes first; the full run only starts if it passes.
# Grids go straight to the volume; analyze.py runs at the end. Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp048.sh > /workspace/results/oddharak/exp-048.log 2>&1 < /dev/null & disown"
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never), and after MAXTIME in any case.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-048-partial-alignment
GRACE=${GRACE:-1200}
MAXTIME=${MAXTIME:-2h}
X=experiments/exp-048-partial-alignment
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT" /root/vectors /root/exp048 "$HF_HUB_CACHE"
git rev-parse HEAD > "$OUT/git_sha.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max
zip_ok() { python3 -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$1" 2>/dev/null; }
get() {  # name url; resumes, and reconnects when the server slows down; checked by unzip
  local f=/root/vectors/$1
  zip_ok "$f" && return 0
  for _ in $(seq 200); do
    curl -fsSL -C - --speed-limit 500000 --speed-time 10 -o "$f" "$2" && break
    sleep 2
  done
  zip_ok "$f" || { rm -f "$f"; return 1; }
}
args() {  # out dir, then extra flags
  local o=$1; shift
  echo --e1 "$RES/exp-036-regime-ladder" --exp029 "$RES/exp-029-ood-word-vectors" --vectors /root/vectors \
    --activations /workspace/activations --df /root/exp048/wikitext103_df.json --pairs "$RES/exp-046-unimodal/pairs.jsonl" \
    --cka-rows "$RES"/exp-036-regime-ladder/rows-*.jsonl "$RES/exp-043-lexical-ladder/ladder.jsonl" --out "$o" "$@"
}
(
  set -e
  cp "$RES/exp-046-unimodal/wikitext103_df.json" /root/exp048/wikitext103_df.json  # a copy: the IDF cache is rewritten if a word is missing
  get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & GV=$!
  get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip
  wait $GV
  echo "=== smoke"
  timeout 20m uv run --no-sync python $X/run.py $(args /root/exp048/smoke --limit 500 --perms 20 --llms Qwen/Qwen2.5-1.5B,unsloth/gemma-2-2b)
  echo "=== full"
  timeout "$MAXTIME" uv run --no-sync python $X/run.py $(args "$OUT/grids")
  echo "=== analyze"
  uv run --no-sync python $X/analyze.py --grids "$OUT/grids" --out "$OUT/analysis"
)
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

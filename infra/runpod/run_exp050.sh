#!/usr/bin/env bash
# exp-050 on one GPU pod: neighbour lists for the pair accounting of COCO caption 1, then the analysis.
# LLM forward passes (intact and E1's five shuffles) with E1's code; weights are downloaded to container disk and
# deleted after each LLM. A smoke run (500 images, one LLM, no checks) goes first. Lists go straight to the volume
# and are resumable. Launch detached after setup_pod.sh:
#   cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp050.sh > /workspace/results/oddharak/exp-050.log 2>&1 < /dev/null & disown
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never), and after MAXTIME in any case.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-050-pair-anatomy
GRACE=${GRACE:-1200}
MAXTIME=${MAXTIME:-2h}
X=experiments/exp-050-pair-anatomy
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT" /root/vectors /root/exp050 "$HF_HUB_CACHE"
git rev-parse HEAD > "$OUT/git_sha.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max; df -h /root | tail -1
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
  echo --e1 "$RES/exp-036-regime-ladder" --exp043 "$RES/exp-043-lexical-ladder" --exp029 "$RES/exp-029-ood-word-vectors" \
    --vectors /root/vectors --df /root/exp050/wikitext103_df.json --out "$o" "$@"
}
(
  set -e
  cp "$RES/exp-046-unimodal/wikitext103_df.json" /root/exp050/wikitext103_df.json  # a copy: the IDF cache is rewritten if a word is missing
  get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip
  echo "=== smoke"
  timeout 20m uv run --no-sync python $X/lists.py $(args /root/exp050/smoke --limit 500 --llms Qwen/Qwen2.5-1.5B)
  echo "=== lists"
  timeout "$MAXTIME" uv run --no-sync python $X/lists.py $(args "$OUT/lists")
  echo "=== pairs"
  uv run --no-sync python $X/pairs.py --lists "$OUT/lists" \
    --captions "$RES/exp-036-regime-ladder/data/captions_coco_eval.parquet" --out "$OUT/analysis" > /dev/null
  cat "$OUT/analysis/analysis.md"
)
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

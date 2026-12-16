#!/usr/bin/env bash
# exp-047 on a GPU pod. REPS: comma-separated LLMs and/or `lexical`. Needs texts.json.gz in /root/up. After setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && REPS=... SHARD=1 setsid nohup bash infra/runpod/run_exp047.sh > /workspace/results/oddharak/exp-047-1.log 2>&1 < /dev/null & disown"
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never), and after MAXTIME in any case.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=${OUT:-$RES/exp-047-objects-binding}
GRACE=${GRACE:-600}
MAXTIME=${MAXTIME:-2h}
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
mkdir -p "$OUT" /root/vectors "$HF_HUB_CACHE"
for d in /workspace/hf/hub/models--*; do
  [ -d "$d" ] && [ ! -e "$HF_HUB_CACHE/$(basename "$d")" ] && ln -s "$d" "$HF_HUB_CACHE/"
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
zip_ok() { python3 -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$1" 2>/dev/null; }
get() {  # name url; resumes and reconnects when the server slows down; checked by unzip
  local f=/root/vectors/$1
  zip_ok "$f" && return 0
  for _ in $(seq 200); do
    curl -fsSL -C - --speed-limit 500000 --speed-time 10 -o "$f" "$2" && break
    sleep 2
  done
  zip_ok "$f" || { rm -f "$f"; return 1; }
}
(
  set -e
  if [[ ",$REPS," == *",lexical,"* ]]; then
    get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & GV=$!
    get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip
    wait $GV
  fi
  timeout "$MAXTIME" uv run --no-sync python experiments/exp-047-objects-binding/run.py --reps "$REPS" --texts /root/up/texts.json.gz \
    --e1 "$RES/exp-036-regime-ladder" --exp029 "$RES/exp-029-ood-word-vectors" --vectors /root/vectors --out "$OUT" ${ARGS:-}
)
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

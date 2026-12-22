#!/usr/bin/env bash
# exp-046 on a CPU pod (cpu.py): calibrated alignment within and across modalities, from features on the volume.
# Needs coco_five.json, wit1024.json, wikitext103_df.json and texts.json.gz (exp-043 prep) in /root/up.
# Reads exp-036's data, exp-029's vectors and exp-039's features from the volume. Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp046.sh > /workspace/results/oddharak/exp-046.log 2>&1 < /dev/null & disown"
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never), and
# after MAXTIME in any case.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-046-unimodal
GRACE=${GRACE:-900}
MAXTIME=${MAXTIME:-4h}
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
mkdir -p "$OUT" /root/vectors "$HF_HUB_CACHE"
nproc; cat /sys/fs/cgroup/memory.max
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
(
  set -e
  get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & GV=$!
  get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip
  wait $GV
  timeout "$MAXTIME" uv run --no-sync --with numba --with nltk python experiments/exp-046-unimodal/cpu.py "${STAGES:-lists,wit1024,pairs,captions,panel,kn,disjoint}" \
    --prep /root/up --e1 "$RES/exp-036-regime-ladder" --five /root/up/coco_five.json --wit1024 /root/up/wit1024.json --exp029 "$RES/exp-029-ood-word-vectors" \
    --activations /workspace/activations --vectors /root/vectors --out "$OUT" --lists /root/exp046-lists
)
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

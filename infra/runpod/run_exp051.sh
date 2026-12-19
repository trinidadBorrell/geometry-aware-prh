#!/usr/bin/env bash
# exp-051 (pilot A0) on a GPU pod: G matrices of SugarCrepe++ edits for word-level representations and ten LLMs.
# Needs texts.json.gz (exp-047's) at $TEXTS. After setup_pod.sh, launch detached:
#   cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp051.sh > /workspace/results/oddharak/exp-051.log 2>&1 < /dev/null & disown
# Smoke run first (200 images, Qwen2.5-1.5B and word-level), then everything. Terminates its own pod GRACE seconds
# after the job, whatever its exit status (-1: never), and after MAXTIME in any case.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=${OUT:-$RES/exp-051-edit-geometry}
EXP047=${EXP047:-$RES/exp-047-objects-binding}
TEXTS=${TEXTS:-/root/up/texts.json.gz}
GRACE=${GRACE:-1200}
MAXTIME=${MAXTIME:-90m}
LLMS=bigscience/bloomz-1b7,bigscience/bloomz-7b1,openlm-research/open_llama_3b,openlm-research/open_llama_7b,unsloth/Llama-3.2-3B,NousResearch/Meta-Llama-3.1-8B,Qwen/Qwen2.5-1.5B,Qwen/Qwen2.5-7B,unsloth/gemma-2-2b,unsloth/gemma-2-9b
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
mkdir -p "$OUT" /root/smoke /root/vectors "$HF_HUB_CACHE"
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
run() {  # out reps [extra args]
  timeout "$MAXTIME" uv run --no-sync python experiments/exp-051-edit-geometry/run.py --reps "$2" --texts "$TEXTS" \
    --exp047 "$EXP047" --e1 "$RES/exp-036-regime-ladder" --exp029 "$RES/exp-029-ood-word-vectors" --vectors /root/vectors \
    --out "$1" "${@:3}"
}
(
  set -e
  test -s "$TEXTS"
  for d in "$OUT" /root/smoke; do cp -n "$EXP047/wikitext103_df.json" "$d/"; done
  get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & GV=$!
  get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip
  wait $GV
  run /root/smoke Qwen/Qwen2.5-1.5B,lexical --limit 200
  echo "smoke run done"
  run "$OUT" "lexical,$LLMS"
  echo "all done"
)
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

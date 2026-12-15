#!/usr/bin/env bash
# exp-043: missing rungs of the lexical ladder, nouns and word classes. Needs exp-026's
# mask_{samples,stats}.json in /root/up/exp026. Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp043.sh > /workspace/results/oddharak/exp-043.log 2>&1 < /dev/null & disown"
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never), and
# after MAXTIME in any case.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-043-lexical-ladder
GRACE=${GRACE:-900}
MAXTIME=${MAXTIME:-3h}
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
mkdir -p "$OUT" /root/vectors "$HF_HUB_CACHE"
for d in /workspace/hf/hub/models--*; do
  [ -d "$d" ] && [ ! -e "$HF_HUB_CACHE/$(basename "$d")" ] && ln -s "$d" "$HF_HUB_CACHE/"
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
zip_ok() { python3 -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$1" 2>/dev/null; }
get() {  # name url; whole-file retries (a resumed download came out corrupt once), checked by unzip
  for _ in 1 2 3 4; do
    zip_ok "/root/vectors/$1" && return 0
    curl -fsSL -o "/root/vectors/$1" "$2" || true
  done
  zip_ok "/root/vectors/$1"
}
(
  set -e
  if ! uv run --no-sync python -c "import spacy, en_core_web_sm" 2>/dev/null; then
    uv pip install -q spacy==3.8.18
    uv run --no-sync python -m spacy download en_core_web_sm >/dev/null
  fi
  [ -s /root/prep/wikitext103_df.json ] || uv run --no-sync python experiments/exp-043-lexical-ladder/prepare.py --out /root/prep \
    --data "$RES/exp-036-regime-ladder/data" --exp026 /root/up/exp026 & PREP=$!
  get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & GV=$!
  get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip
  wait $GV
  wait $PREP
  cp /root/prep/*.json "$OUT/"
  ls -la /root/vectors /root/prep
  timeout "$MAXTIME" uv run --no-sync python experiments/exp-043-lexical-ladder/run.py "${STAGES:-ladder,words}" \
    --prep /root/prep --e1 "$RES/exp-036-regime-ladder" --vectors /root/vectors --out "$OUT"
)
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

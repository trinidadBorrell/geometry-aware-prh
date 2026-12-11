#!/usr/bin/env bash
# exp-040: two controls on what LLMs add to words (weighted input embeddings; captions with no
# content word in common). Launch like run_fixed.sh. Terminates its own pod GRACE s after (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
GRACE=${GRACE:-1800}
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=true UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
X="experiments/exp-040-beyond-words/beyond_words.py"
A="--e1 $RES/exp-036-regime-ladder --exp029 $RES/exp-029-ood-word-vectors --out $RES/exp-040-beyond-words"
git rev-parse HEAD
( set -e
  IFS=, read -ra S <<< "${STAGES:-disjoint,weighted,order}"
  for s in "${S[@]}"; do
    P=100; [ "$s" = weighted ] && P=200
    uv run --no-sync --with nltk --with wordfreq python $X "$s" $A --perms $P --ann ${ANN:-/root/fixed/raw/annotations/captions_val2017.json}
  done
); echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

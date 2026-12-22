#!/usr/bin/env bash
# exp-052: neighbour lists from stored features, then scores, for the caption sets in SETS; EXTRA="anatomy cka" adds those stages.
# Several pods can run at once (one file per set, rule and vision model). Resumes. Terminates its own pod GRACE seconds after.
#   cd /root/geometry-aware-prh && SETS=coco/c1 setsid nohup bash infra/runpod/run_exp052_score.sh > <log> 2>&1 < /dev/null & disown
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-052-word-disjoint
X=experiments/exp-052-word-disjoint
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_HOME=/root/hf-scratch PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /root/vectors
get() {  # resumes, and reconnects when the server slows down
  local f=/root/vectors/$1
  ok() { python3 -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$f" 2>/dev/null; }
  ok && return 0
  for _ in $(seq 200); do curl -fsSL -C - --speed-limit 500000 --speed-time 10 -o "$f" "$2" && break; sleep 2; done
  ok
}
get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & g=$!
get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip && wait $g || echo "Error: vectors"
B="--e1 $RES/exp-036-regime-ladder --exp029 $RES/exp-029-ood-word-vectors --exp046 $RES/exp-046-unimodal --vectors /root/vectors"
py() { timeout "${MAXTIME:-5h}" uv run --no-sync python "$@"; }
status=0
echo "code $(git rev-parse HEAD), $SETS, ${VISION:-all vision models}, ${EXTRA:-}"
py $X/extract.py lists $B --exp016 "$RES/exp-016-positive-controls" --exp034 "$RES/exp-034-coco-replication" --tags "$OUT/tags" --lists "$OUT/nn" --out "$OUT/a" --sets "$SETS" || status=1
[ $status = 0 ] && { py $X/score.py knn $B --tags "$OUT/tags" --lists "$OUT/nn" --pooling "$OUT/lists" --out "$OUT" --sets "$SETS" ${VISION:+--vision $VISION} || status=1; }
for e in ${EXTRA:-}; do
  [ "$e" = anatomy ] && { py $X/anatomy.py $B --out "$OUT" --sets "$SETS" || status=1; }
  [ "$e" = cka ] && { py $X/score.py cka $B --tags "$OUT/tags" --lists "$OUT/nn" --out "$OUT" --sets "$SETS" || status=1; }
done
echo "job exit status: $status"
GRACE=${GRACE:-1200}
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

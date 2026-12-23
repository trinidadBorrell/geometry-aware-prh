#!/usr/bin/env bash
# exp-052 k-NN scores again with PERMS random pairings, from the stored lists, for JOBS="set:cond,cond set:cond ..".
# Writes to container disk, then to PERSON's exp-052-word-disjoint/perms200 on the volume; the first runs stay as they are.
#   cd /root/geometry-aware-prh && JOBS="wit/orig:all,disjoint" CODE=<sha> setsid nohup bash infra/runpod/run_exp052_perms.sh > /root/perms.log 2>&1 < /dev/null & disown
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
X52=$RES/exp-052-word-disjoint
KEEP=$X52/perms${PERMS:=200}
OUT=/root/out
mkdir -p "$OUT" "$KEEP"
echo "code ${CODE:-unknown}, $JOBS, $PERMS permutations"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max
status=0
for j in $JOBS; do
  timeout "${MAXTIME:-90m}" uv run --no-sync python experiments/exp-052-word-disjoint/score.py knn --e1 $RES/exp-036-regime-ladder --exp029 $RES/exp-029-ood-word-vectors \
    --exp046 $RES/exp-046-unimodal --vectors /root/vectors --tags $X52/tags --lists $X52/nn --pooling $X52/lists --out "$OUT" \
    --sets "${j%%:*}" --conds "${j#*:}" --perms "$PERMS" || status=1
  for d in rows knn; do mkdir -p "$KEEP/$d" && cp "$OUT/$d"/* "$KEEP/$d/" || status=1; done
done
for d in rows knn; do for f in "$OUT/$d"/*; do cmp "$f" "$KEEP/$d/$(basename "$f")" || status=1; done; done
cp /root/perms.log "$KEEP/log-$RUNPOD_POD_ID.txt"
echo "job exit status: $status"
GRACE=${GRACE:-1200}
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

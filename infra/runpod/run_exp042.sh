#!/usr/bin/env bash
# exp-042: five COCO describers (saved features only). Needs exp-033's local files and lex.pt
# uploaded to /root/up (see the exp-042 README). Launch detached:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp042.sh > /workspace/results/oddharak/exp-042.log 2>&1 < /dev/null & disown"
# Terminates its own pod GRACE seconds after the job, whatever its exit status (GRACE=-1 keeps it).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-042-five-describers
GRACE=${GRACE:-900}
mkdir -p "$OUT"
cp -n /root/up/out/lex.pt "$OUT/"
git rev-parse HEAD > "$OUT/git_sha.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run --no-sync python experiments/exp-042-five-describers/five.py run --d2 $RES/exp-034-coco-replication/d2.parquet \
  --exp033 /root/up/exp033 --out "$OUT" --act /workspace/activations \
  --vision-index $RES/exp-036-regime-ladder/data/vision_index.json ${ARGS:-}
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

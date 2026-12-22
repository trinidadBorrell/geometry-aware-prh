#!/usr/bin/env bash
# exp-053 on two GPU pods. ROLE=a: k-NN on the long sets. ROLE=b: k-NN on the short sets, then CKA. Resumes per set and rule.
#   cd /root/geometry-aware-prh && ROLE=a setsid nohup bash infra/runpod/run_exp053.sh > /workspace/results/oddharak/exp-053-a.log 2>&1 < /dev/null & disown
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
E52=$RES/exp-052-word-disjoint
OUT=$RES/exp-053-trend-breakdown/$ROLE
GRACE=${GRACE:-1200}
mkdir -p "$OUT"
echo "role $ROLE, code $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max
run() { timeout "${MAXTIME:-3h}" uv run --no-sync python experiments/exp-053-trend-breakdown/run.py "$@" --e1 $RES/exp-036-regime-ladder --exp046 $RES/exp-046-unimodal --exp052 $E52 --tags $E52/tags; }
status=0
echo "=== smoke"
run kn,cka --out /root/smoke --limit 1500 --sets coco/c1 --llms Qwen/Qwen2.5-1.5B,Qwen/Qwen2.5-0.5B --perms 2 || status=1
if [ $status = 0 ]; then
  echo "=== run"
  if [ "$ROLE" = a ]; then run kn --sets docci/dfull --out "$OUT" && run kn --sets wit/gfull --out "$OUT" || status=1  # one process per set: 24 GB of RAM
  else
    run kn --sets wit/orig --out "$OUT" && run kn --sets coco/c1 --out "$OUT" || status=1
    run cka --out "$OUT" || status=1
  fi
fi
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

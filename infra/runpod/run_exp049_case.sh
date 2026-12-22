#!/usr/bin/env bash
# exp-049 case test on one GPU pod: smoke run (500 images, 5 re-pairings), then the full run. Launch detached after
# push_code.sh and `uv sync --locked`:
#   cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp049_case.sh > /workspace/results/oddharak/exp-049-case.log 2>&1 < /dev/null & disown
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never), and after MAXTIME in any case.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
E1=$RES/exp-036-regime-ladder
OUT=$RES/exp-049-alignment-anatomy/case
GRACE=${GRACE:-600}
MAXTIME=${MAXTIME:-90m}
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT" "$HF_HUB_CACHE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc
X="uv run --no-sync python experiments/exp-049-alignment-anatomy/case.py --data $E1/data --e1 $E1"
(
  set -e
  timeout 20m $X --out /root/exp049-smoke --limit 500 --perms 5
  timeout "$MAXTIME" $X --out "$OUT"
)
echo "job exit status: $?"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

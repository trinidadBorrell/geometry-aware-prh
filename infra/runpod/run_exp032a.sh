#!/usr/bin/env bash
# exp-032 Part A (n-gram baselines, no LM) on a CPU pod. Launch detached:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && nohup bash infra/runpod/run_exp032a.sh > /workspace/results/oddharak/exp-032a.log 2>&1 < /dev/null &"
# Rows go straight to the volume and the score stage resumes. Terminates its own pod GRACE seconds
# after the job (set GRACE=0 to skip waiting).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-032-ngram-graded-order
X=experiments/exp-032-ngram-graded-order
GRACE=${GRACE:-600}
mkdir -p "$OUT" /root/exp032 /root/hf-scratch
git rev-parse HEAD > "$OUT/git_sha.txt" 2>/dev/null || true
cp "$X/run_a.py" "$OUT/run_a.py.txt"
export HF_HOME=/root/hf-scratch UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy HF_HUB_ENABLE_HF_TRANSFER=0
df -h /workspace | tail -1
grep -E "^(max)" /sys/fs/cgroup/memory.max 2>/dev/null; cat /sys/fs/cgroup/memory.max 2>/dev/null

job() {
  set -e
  uv run --no-sync pytest -q -p no:warnings tests/test_ngram_floor.py
  timeout 4h uv run --no-sync python "$X/run_a.py" --out "$OUT" \
    --exp016 "$RES/exp-016-positive-controls" --exp029 "$RES/exp-029-ood-word-vectors" \
    --scratch /root/exp032 --stages "${STAGES:-kernels,score}"
}

( job ); status=$?
echo "job exit status: $status"
sleep "$GRACE"
mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"

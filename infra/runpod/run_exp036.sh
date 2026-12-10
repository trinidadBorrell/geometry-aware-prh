#!/usr/bin/env bash
# exp-036 (E1, protocol-acl2027.md): the representation ladder in four caption regimes (WIT
# original, WIT Gemini full, COCO, DOCCI full) x 5 vision models, core 10 LLMs. Two phases, so the
# LLMs can be split over several pods:
#  - base pod:  STAGES=deps,prep,vision,lexical (data, vision features, lexical/static rungs);
#  - LLM pods:  STAGES=deps,llm LLMS="<repo> <repo>" SHARD=<name>, after the base pod finished
#               (they read the caption sets and vision index from the volume).
# Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && STAGES=... setsid nohup bash infra/runpod/run_exp036.sh > /workspace/results/oddharak/exp-036-<shard>.log 2>&1 < /dev/null & disown"
# dev (robustness protocol: DINOv2-g, development sets) is a separate, optional stage.
# Rows, per-item outputs, caption sets and new vision features go to the volume; downloads and
# image parquets stay on container disk. Terminates its own pod GRACE s after the job (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
PERSON=${PERSON:-oddharak}
RES=/workspace/results/$PERSON
OUT=$RES/exp-036-regime-ladder
S=/root/exp036
DATA=$S/data
STAGES=${STAGES:-deps,prep,vision,lexical}
SHARD=${SHARD:-base}
LLMS=${LLMS:-}
CHECK=${CHECK:-}  # "--check" on one LLM pod: float64 check of its first DINOv2 cell
GRACE=${GRACE:-600}
X=experiments/exp-036-regime-ladder
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
export UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT" "$DATA" "$HF_HUB_CACHE"
for d in /workspace/hf/hub/models--* /workspace/.cache/huggingface/hub/models--*; do
  [ -d "$d" ] && [ ! -e "$HF_HUB_CACHE/$(basename "$d")" ] && ln -s "$d" "$HF_HUB_CACHE/"
done
git rev-parse HEAD > "$OUT/git_sha.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2; df -h / /workspace | tail -2; cat /sys/fs/cgroup/memory.max

has() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
PREP_ARGS=(--data "$DATA" --raw "$S/raw" --exp016 "$RES/exp-016-positive-controls"
  --exp027 "$RES/exp-027-ijepa-vs-llm" --exp034 "$RES/exp-034-coco-replication" --workers "$(nproc)")
RUN_ARGS=(--data "$DATA" --out "$OUT" --exp029 "$RES/exp-029-ood-word-vectors" --shard "$SHARD")
LLM_ARGS=(--data "$OUT/data" --out "$OUT" --shard "$SHARD" --drop-weights)
[ -n "$LLMS" ] && LLM_ARGS+=(--llms "${LLMS// /,}")

save_data() {  # small inputs the analysis needs, to the volume
  mkdir -p "$OUT/data"
  cp "$DATA"/captions_*.parquet "$DATA"/caption_stats.json "$DATA"/vision_index.json "$OUT/data/" 2>/dev/null || true
}

job() {
  set -e
  R="uv run --no-sync python"
  if has deps; then
    uv pip install -q spacy
    $R -m spacy download en_core_web_sm >/dev/null
    $R -m pytest -q -p no:warnings tests/test_exp036_scorer.py tests/test_metrics.py -k "not stored"
  fi
  if has prep; then
    $R "$X/prepare.py" docci,wit,coco,captions "${PREP_ARGS[@]}"
    save_data
  fi
  if has vision; then
    $R "$X/prepare.py" vision "${PREP_ARGS[@]}"
    save_data
  fi
  if has lexical; then
    $R "$X/run.py" lexical "${RUN_ARGS[@]}"
  fi
  if has llm; then
    $R "$X/run.py" llm "${LLM_ARGS[@]}" $CHECK
  fi
  if has dev; then
    $R "$X/run.py" lexical "${RUN_ARGS[@]}" --role dev
    $R "$X/run.py" llm "${LLM_ARGS[@]}" --role dev
  fi
}

( job ); status=$?
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

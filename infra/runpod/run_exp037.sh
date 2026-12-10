#!/usr/bin/env bash
# exp-037 (E2, protocol-acl2027.md §8): the extended capability panel on WIT-1024 and COCO-1024.
# All 27 LLMs (exp-031's 15 + 12 new) are re-extracted on this one GPU: intact ("reext") and
# whole-word shuffles with seeds 0-2, then PRH-style calibration against PRH's 17 ViTs (Groger
# Algorithm 2, 200 permutations), then lm-eval benchmarks for the 12 new LLMs (exp-031 bench.py).
# Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp037.sh > /workspace/results/oddharak/exp-037.log 2>&1 < /dev/null & disown"
# STAGES: coco (COCO data + 17 ViTs on COCO-1024), extract, score, bench. Each resumable.
# Rows go to the volume; features stay on container disk. Terminates its own pod GRACE s after.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
PERSON=${PERSON:-oddharak}
RES=/workspace/results/$PERSON
OUT=$RES/exp-037-capability-panel
S=/root/exp037
CACHE=$S/activations          # COCO-1024 ViTs and every text feature of this run
VOL_HUB=/workspace/.cache/huggingface/hub
STAGES=${STAGES:-coco,extract,score,bench}
GRACE=${GRACE:-600}
X31=experiments/exp-031-shuffled-capability
OLD="bigscience/bloomz-560m bigscience/bloomz-1b1 bigscience/bloomz-1b7 bigscience/bloomz-3b bigscience/bloomz-7b1 openlm-research/open_llama_3b openlm-research/open_llama_7b openlm-research/open_llama_13b huggyllama/llama-7b huggyllama/llama-13b Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-7B unsloth/Llama-3.2-3B NousResearch/Meta-Llama-3.1-8B unsloth/gemma-2-9b"
NEW="EleutherAI/pythia-410m-deduped EleutherAI/pythia-1.4b-deduped EleutherAI/pythia-2.8b-deduped EleutherAI/pythia-6.9b-deduped EleutherAI/pythia-12b-deduped Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-3B unsloth/Llama-3.2-1B unsloth/gemma-2-2b allenai/OLMo-2-0425-1B allenai/OLMo-2-1124-7B allenai/OLMo-2-1124-13B"
LLMS=${LLMS:-"$OLD $NEW"}
TRANSFORMS="reext shufw0 shufw1 shufw2"
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
export UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
mkdir -p "$OUT" "$S" "$HF_HUB_CACHE"
for d in /workspace/hf/hub/models--*; do
  [ -d "$d" ] && [ ! -e "$HF_HUB_CACHE/$(basename "$d")" ] && ln -s "$d" "$HF_HUB_CACHE/"
done
git rev-parse HEAD > "$OUT/git_sha.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h / | tail -1

has() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
drop_model() { rm -rf "$HF_HUB_CACHE/models--${1//\//--}"; }
with_model() {
  local model=$1; shift
  local dir="models--${model//\//--}"
  if [ -d "$VOL_HUB/$dir/snapshots" ]; then
    HF_HUB_CACHE=$VOL_HUB HF_HUB_OFFLINE=1 timeout 50m "$@"
  else
    timeout 120m "$@"
  fi
}

job() {
  set -e
  R="uv run --no-sync python"
  if has coco; then
    $R experiments/exp-034-coco-replication/prepare.py data --out "$S/coco" --raw "$S/raw"
    $R experiments/exp-034-coco-replication/prepare.py vit --only-1024 --out "$S/coco" --raw "$S/raw" \
      --cache "$CACHE" --scratch "$S"
  fi
  [ -s "$S/wit_texts.json" ] || $R "$X31/extract.py" texts --texts "$S/wit_texts.json"
  if has extract; then
    for model in $LLMS; do
      for tf in $TRANSFORMS; do
        for ds in wit coco; do
          flag="$S/done/${model//\//__}_${ds}_$tf"
          [ -e "$flag" ] && continue
          if [ "$ds" = wit ]; then
            with_model "$model" $R "$X31/extract.py" extract --texts "$S/wit_texts.json" --model "$model" \
              --transform "$tf" --scratch "$S/x031" --text-root "$CACHE" --out "$OUT/wit" \
              || { echo "WARNING: $model $ds $tf failed"; continue; }
          else
            with_model "$model" $R "$X31/extract.py" extract --dataset coco --subset coco_val2017_1024 \
              --texts "$S/coco/coco1024.json" --model "$model" --transform "$tf" --scratch "$S/x031" \
              --text-root "$CACHE" --out "$OUT/coco" \
              || { echo "WARNING: $model $ds $tf failed"; continue; }
          fi
          rm -rf "$S/x031/$tf"
          mkdir -p "$S/done" && touch "$flag"
        done
      done
      drop_model "$model"
    done
  fi
  if has score; then
    for tf in $TRANSFORMS; do
      $R -m geoprh.prh_calibration --root /workspace/activations --text-root "$CACHE" \
        --text-transform "$tf" --out "$OUT/wit/$tf" --metrics mutual_knn,cka_lin --k 10 \
        --permutations 200 --llms "${LLMS// /,}"
      $R -m geoprh.prh_calibration --root "$CACHE" --text-root "$CACHE" --dataset coco \
        --subset coco_val2017_1024 --text-transform "$tf" --out "$OUT/coco/$tf" \
        --metrics mutual_knn,cka_lin --k 10 --permutations 200 --llms "${LLMS// /,}"
    done
  fi
  if has bench; then
    # exp-031's runner, its output folder, only the new LLMs (the old ones have scores there)
    LLMS="$NEW" BOS_LLMS="" GRACE=-1 bash infra/runpod/run_exp031_bench.sh
  fi
}

( job ); status=$?
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

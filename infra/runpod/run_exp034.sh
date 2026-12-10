#!/usr/bin/env bash
# exp-034: the WIT analyses on COCO val2017, plus the newer LLMs on SugarCrepe++ (exp-033), on one
# GPU pod. Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp034.sh > /workspace/results/oddharak/exp-034.log 2>&1 < /dev/null & disown"
#
# Stages (STAGES, comma-separated; each resumable):
#  - deps:   spaCy + en_core_web_sm + WordNet (for run_b prep), tests
#  - data:   COCO images and captions (container disk), d2.parquet, COCO-1024 lists
#  - vit:    DINOv2/CLIP on COCO-5k; PRH's 17 ViTs on COCO-1024 into the scratch activation cache
#  - sugar:  exp-033 score + feats for the newer LLMs (features to container disk)
#  - edits:  exp-032 run_b on COCO-5k (3 LLMs, 11 conditions)
#  - ladder: exp-034 ladder.py on COCO-5k (lexical, static, 6 LLMs; captions 1 and 2)
#  - prh:    15 LLMs x {reext, shufw0} on COCO-1024 (platonic-rep extractor), then calibration
# One LLM per process; weights downloaded to container disk are deleted after use. Rows go to the
# volume; data, features and downloads stay on container disk (the volume is near quota).
# Terminates its own pod GRACE seconds after the job (default 1 h, to copy container-disk
# features first). Never `pkill sleep` on a pod: the container's keep-alive is a sleep too.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
PERSON=${PERSON:-oddharak}
RES=/workspace/results/$PERSON
OUT=$RES/exp-034-coco-replication
OUT33=$RES/exp-033-meaning-reorder
S=/root/exp034
DATA=$S/data
CACHE=$S/activations
VOL_HUB=/workspace/.cache/huggingface/hub
STAGES=${STAGES:-deps,data,vit,sugar,edits,ladder,prh}
GRACE=${GRACE:-3600}
NEWER="NousResearch/Meta-Llama-3.1-8B Qwen/Qwen2.5-7B unsloth/gemma-2-9b"
EDIT_LLMS="openlm-research/open_llama_7b bigscience/bloomz-7b1 NousResearch/Meta-Llama-3.1-8B"
LADDER_LLMS="bigscience/bloomz-1b7 bigscience/bloomz-7b1 openlm-research/open_llama_7b huggyllama/llama-13b NousResearch/Meta-Llama-3.1-8B Qwen/Qwen2.5-7B"
PRH_LLMS="bigscience/bloomz-560m bigscience/bloomz-1b1 bigscience/bloomz-1b7 bigscience/bloomz-3b bigscience/bloomz-7b1 openlm-research/open_llama_3b openlm-research/open_llama_7b openlm-research/open_llama_13b huggyllama/llama-7b huggyllama/llama-13b Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-7B unsloth/Llama-3.2-3B NousResearch/Meta-Llama-3.1-8B unsloth/gemma-2-9b"
X31=experiments/exp-031-shuffled-capability
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false NLTK_DATA=/root/nltk_data
export UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
# Downloads go to container disk. The volume's hub caches are linked in read-only where they hold
# a model (timm ViTs, GloVe), so nothing is downloaded twice and nothing lands on the volume.
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub
mkdir -p "$OUT" "$S" "$HF_HUB_CACHE"
for d in /workspace/hf/hub/models--*; do
  [ -d "$d" ] && [ ! -e "$HF_HUB_CACHE/$(basename "$d")" ] && ln -s "$d" "$HF_HUB_CACHE/"
done
git rev-parse HEAD > "$OUT/git_sha.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2; df -h / | tail -1

has() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
drop_model() {  # downloaded weights only; a link into the volume's cache is just unlinked
  local dir="models--${1//\//--}"
  rm -rf "$HF_HUB_CACHE/$dir" "/root/hf-scratch/$dir"
}
with_model() {  # offline from the volume's second HF cache if present (as run_exp031.sh)
  local model=$1; shift
  local dir="models--${model//\//--}"
  if [ -d "$VOL_HUB/$dir/snapshots" ]; then
    HF_HUB_CACHE=$VOL_HUB HF_HUB_OFFLINE=1 timeout 50m "$@"
  else
    timeout 90m "$@"
  fi
}

job() {
  set -e
  R="uv run --no-sync python"
  if has deps; then
    uv pip install -q spacy nltk
    $R -m spacy download en_core_web_sm >/dev/null
    $R -c "import nltk; nltk.download('wordnet', download_dir='$NLTK_DATA', quiet=True)"
    $R -m pytest -q -p no:warnings tests/test_exp034_coco.py tests/test_exp032b_word_shuffle.py \
      tests/test_exp031_shuffle.py
  fi
  if has data; then
    [ -s "$DATA/d2.parquet" ] || $R experiments/exp-034-coco-replication/prepare.py data --out "$DATA" --raw "$S/raw"
    cp "$DATA/d2.parquet" "$DATA/coco1024.json" "$DATA/coco1024_files.json" "$OUT/"
  fi
  if has vit; then
    $R experiments/exp-034-coco-replication/prepare.py vit --out "$DATA" --raw "$S/raw" --cache "$CACHE" --scratch "$S"
  fi
  if has sugar; then
    for m in $NEWER; do
      $R experiments/exp-033-meaning-reorder/run.py --stages score,feats --out "$OUT33" \
        --data /root/sugarcrepe_pp --repos "$m" --rungs tfidf --feats "$S/exp033_feats"
      drop_model "$m"
    done
  fi
  if has edits; then
    $R experiments/exp-032-ngram-graded-order/run_b.py --stages prep --out "$OUT/edits" \
      --exp016 "$DATA" --scratch "$S/edits" --caption-sets coco:caption --extra-for coco \
      --processes "$(nproc)"
    for m in $EDIT_LLMS; do
      $R experiments/exp-032-ngram-graded-order/run_b.py --stages score --out "$OUT/edits" \
        --exp016 "$DATA" --scratch "$S/edits" --extra-for coco --captions coco --repos "$m" \
        --splits all
      drop_model "$m"
    done
  fi
  if has ladder; then
    $R experiments/exp-034-coco-replication/ladder.py --data "$DATA" --llms "" \
      --exp029 "$RES/exp-029-ood-word-vectors" --out "$OUT/ladder"
    for m in $LADDER_LLMS; do
      $R experiments/exp-034-coco-replication/ladder.py --data "$DATA" --llms "$m" --no-glove \
        --exp029 "$RES/exp-029-ood-word-vectors" --out "$OUT/ladder"
      drop_model "$m"
    done
  fi
  if has prh; then
    for model in $PRH_LLMS; do
      for tf in reext shufw0; do
        flag="$S/done/${model//\//__}_$tf"
        [ -e "$flag" ] && continue
        with_model "$model" $R "$X31/extract.py" extract --dataset coco --subset coco_val2017_1024 \
          --texts "$DATA/coco1024.json" --model "$model" --transform "$tf" --scratch "$S/x031" \
          --text-root "$CACHE" --out "$OUT/prh"
        rm -rf "$S/x031/$tf/coco"
        mkdir -p "$S/done" && touch "$flag"
      done
      drop_model "$model"
    done
    for tf in reext shufw0; do
      $R -m geoprh.prh_calibration --root "$CACHE" --text-root "$CACHE" --dataset coco \
        --subset coco_val2017_1024 --text-transform "$tf" --out "$OUT/prh/$tf" \
        --metrics mutual_knn,cka_lin --k 10 --permutations 200 --llms "${PRH_LLMS// /,}"
    done
  fi
}

( job ); status=$?
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

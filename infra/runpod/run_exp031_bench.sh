#!/usr/bin/env bash
# exp-031 capability axis: lm-evaluation-harness benchmarks (Koepke et al. 2026 settings) for the
# 15 LLMs of exp-031, on one GPU pod. Launch detached:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp031_bench.sh > /workspace/results/oddharak/exp-031-bench.log 2>&1 < /dev/null & disown"
#
# - Own venv with lm-eval (pinned) so the project environment is untouched.
# - Models in the volume's second HF cache are loaded from their local snapshot folder (datasets
#   still download normally to container disk); the others are downloaded to container disk and
#   deleted after use.
# - Resumable: a model whose result JSON exists is skipped.
# Terminates its own pod GRACE seconds after the job, whatever its exit status (GRACE=-1 keeps it).
# Never `pkill sleep` on a pod: the container's keep-alive is a sleep too.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
OUT=/workspace/results/${PERSON:-oddharak}/exp-031-shuffled-capability
VOL_HUB=/workspace/.cache/huggingface/hub
VENV=/root/lmeval
GRACE=${GRACE:-600}
LLMS=${LLMS:-"bigscience/bloomz-560m bigscience/bloomz-1b1 bigscience/bloomz-1b7 bigscience/bloomz-3b bigscience/bloomz-7b1 openlm-research/open_llama_3b openlm-research/open_llama_7b openlm-research/open_llama_13b huggyllama/llama-7b huggyllama/llama-13b Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-7B unsloth/Llama-3.2-3B NousResearch/Meta-Llama-3.1-8B unsloth/gemma-2-9b"}
# Tokenizers that add BOS themselves (Gemma first: its WikiText score is the one most affected).
BOS_LLMS=${BOS_LLMS:-"unsloth/gemma-2-9b openlm-research/open_llama_3b openlm-research/open_llama_7b openlm-research/open_llama_13b huggyllama/llama-7b huggyllama/llama-13b unsloth/Llama-3.2-3B NousResearch/Meta-Llama-3.1-8B"}
export HF_HOME=/root/hf-scratch HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
# LogiQA2 (baber/logiqa2, the harness task's own dataset) still uses a loading script, which
# datasets>=4 refuses: pin datasets<4 and allow the script.
export HF_DATASETS_TRUST_REMOTE_CODE=1
# Fragmentation made bloomz-7b1 (250k vocab) run out of memory on ARC with auto batch size.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT/bench" /root/hf-scratch
git rev-parse HEAD > "$OUT/bench/git_sha.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
df -h / | tail -1

job() {
  set -e
  [ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
  uv pip install -q --python "$VENV/bin/python" "lm-eval[hf]==0.4.13" "transformers==4.57.6" \
    "datasets==3.6.0" "torch==2.8.0" sentencepiece protobuf --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128
  "$VENV/bin/python" -c "import lm_eval, torch; print('lm_eval', lm_eval.__version__, 'cuda', torch.cuda.is_available())"
  for model in $LLMS; do
    res="$OUT/bench/${model//\//__}.json"
    if [ -s "$res" ]; then echo "[$model] done, skipping"; continue; fi
    bench "$model"
  done
  # Results from before the single-BOS WikiText fix (bench.py docstring): re-run WikiText only, for
  # the models whose tokenizer adds BOS. Old scores are kept under "previous".
  for model in $BOS_LLMS; do
    res="$OUT/bench/${model//\//__}.json"
    [ -s "$res" ] || continue
    if grep -q '"single_bos"' "$res"; then echo "[$model] WikiText single BOS done"; continue; fi
    bench "$model" --tasks wikitext --merge
  done
  ls "$OUT/bench"
}

bench() {  # bench <model> [extra bench.py args]
  local model=$1; shift
  local dir="models--${model//\//--}" src bs
  if [ -d "$VOL_HUB/$dir/snapshots" ]; then
    # Some models have several snapshots, not all complete: take the one with a config.
    src=$(dirname "$(ls "$VOL_HUB/$dir/snapshots"/*/config.json | head -1)")/
    echo "[$model] from volume cache $src"
  else
    src=$model
    echo "[$model] downloading to container disk"
  fi
  # Auto batch size first; on failure (out of memory) once more with a small fixed batch.
  for bs in auto 4; do
    timeout 120m "$VENV/bin/python" experiments/exp-031-shuffled-capability/bench.py \
      --model "$src" --name "$model" --out "$OUT" --batch-size "$bs" "$@" && break
    echo "WARNING: $model failed (exit $?, batch size $bs)"
  done
  rm -rf "/root/hf-scratch/hub/$dir"
}

( job ); status=$?
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

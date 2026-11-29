#!/usr/bin/env bash
# exp-032 Part B (word-level shuffles, WIT-10k) and exp-033's Gemini-rel gate, on one GPU pod.
# Launch detached after setup_pod.sh:
#   ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp032b.sh > /workspace/results/oddharak/exp-032b.log 2>&1 < /dev/null & disown"
#
# Stages (STAGES, comma-separated):
#  - deps:  spaCy + en_core_web_sm + NLTK WordNet into the project venv (not in pyproject).
#  - smoke: prep + score on 512 images with bloomz-560m into container disk; must finish cleanly.
#  - prep:  caption sets and conditions (CPU, spaCy workers), texts to $SCRATCH.
#  - score: 3 LLMs x {orig, gemrel, gemini} x conditions; rows straight to the volume (resumable).
# Terminates its own pod GRACE seconds after the job, whatever its exit status (GRACE=-1 keeps it).
# Never `pkill sleep` on a pod: the container's keep-alive is a sleep too.
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
PERSON=${PERSON:-oddharak}
RES=/workspace/results/$PERSON
OUT=$RES/exp-032-ngram-graded-order/part_b
SCRATCH=/root/exp032b
E16=$RES/exp-016-positive-controls
E18=$RES/exp-018-alignment-emergence
E26=$RES/exp-026-word-masking
STAGES=${STAGES:-deps,smoke,prep,score}
# Minimal set (2026-11-29): the paper's two LLMs, seed 0, all images only. intact/nofunc of orig and
# gemini already exist in exp-026's rows; intact orig is re-run as the reproduction check.
REPOS=${REPOS:-openlm-research/open_llama_7b,bigscience/bloomz-7b1}
SPLITS=${SPLITS:-all}
ONLY=${ONLY-orig:intact,wshuf0,nofunc_wshuf0;gemrel:intact,wshuf0;gemini:wshuf0,nofunc_wshuf0}
GRACE=${GRACE:-600}
NPROC=$(nproc)
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false NLTK_DATA=/root/nltk_data
mkdir -p "$OUT" "$SCRATCH" /root/hf-scratch
git rev-parse HEAD > "$OUT/git_sha.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2; cat /sys/fs/cgroup/memory.max 2>/dev/null; df -h / | tail -1
ls -la "$E16/d2.parquet" "$E26/rows.jsonl" || { echo "inputs missing"; exit 1; }

job() {
  set -e
  R="uv run --no-sync python experiments/exp-032-ngram-graded-order/run_b.py"
  for stage in ${STAGES//,/ }; do
    echo "===== $stage $(date -u +%H:%M:%S)"
    case $stage in
      deps)
        uv pip install -q spacy nltk
        uv run --no-sync python -m spacy download en_core_web_sm >/dev/null
        uv run --no-sync python -c "import nltk; nltk.download('wordnet', download_dir='$NLTK_DATA', quiet=True); nltk.download('omw-1.4', download_dir='$NLTK_DATA', quiet=True)"
        uv run --no-sync pytest -q tests/test_exp032b_word_shuffle.py ;;
      smoke)
        $R --stages prep,score --out "$SCRATCH/smoke" --exp016 "$E16" --exp018 "$E18" \
          --scratch "$SCRATCH/smoke" --limit 512 --repos bigscience/bloomz-560m --processes 4 \
          --splits "$SPLITS" ${ONLY:+--only "$ONLY"}
        wc -l "$SCRATCH/smoke/rows.jsonl" ;;
      prep)
        $R --stages prep --out "$OUT" --exp016 "$E16" --scratch "$SCRATCH" --processes "$NPROC" ;;
      score)
        $R --stages score --out "$OUT" --exp016 "$E16" --exp018 "$E18" --exp026 "$E26" \
          --scratch "$SCRATCH" --repos "$REPOS" --splits "$SPLITS" ${ONLY:+--only "$ONLY"} ;;
    esac
  done
}

( job ); status=$?
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

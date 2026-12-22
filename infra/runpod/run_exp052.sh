#!/usr/bin/env bash
# exp-052 on two GPU pods at once. ROLE=a: DINOv3, Qwen3-Embedding-8B, word-level lists, lists of the stored COCO features,
# nine extra LLMs. ROLE=b: the ten LLMs of E1 on the sets without stored features, then all scores and the anatomy (waits
# for a's lists). Everything resumes. Launch detached after setup_pod.sh:
#   cd /root/geometry-aware-prh && ROLE=a setsid nohup bash infra/runpod/run_exp052.sh > /workspace/results/oddharak/exp-052-a.log 2>&1 < /dev/null & disown
# Terminates its own pod GRACE seconds after the job, whatever its exit status (-1: never).
set -uo pipefail
. /etc/rp_environment
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
RES=/workspace/results/${PERSON:-oddharak}
OUT=$RES/exp-052-word-disjoint
LISTS=$OUT/lists
GRACE=${GRACE:-1800}
MAXTIME=${MAXTIME:-6h}
X=experiments/exp-052-word-disjoint
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy
export HF_HOME=/root/hf-scratch HF_HUB_CACHE=/root/hf-scratch/hub PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT" "$LISTS" /root/vectors /root/raw "$HF_HUB_CACHE"
echo "role $ROLE, code $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; cat /sys/fs/cgroup/memory.max; df -h /root /workspace | tail -2
zip_ok() { python3 -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$1" 2>/dev/null; }
get() {  # name url; resumes, and reconnects when the server slows down; checked by unzip
  local f=/root/vectors/$1
  zip_ok "$f" && return 0
  for _ in $(seq 200); do
    curl -fsSL -C - --speed-limit 500000 --speed-time 10 -o "$f" "$2" && break
    sleep 2
  done
  zip_ok "$f" || { rm -f "$f"; return 1; }
}
vectors() {
  get glove.2024.dolma.300d.zip https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.dolma.300d.zip & local g=$!
  get crawl-300d-2M.vec.zip https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip && wait $g
}
docci_images() {  # the images are not on the volume; exp-036's own stage fetches and resizes them
  [ -f /root/raw/data/docci.parquet ] && return 0
  uv run --no-sync python experiments/exp-036-regime-ladder/prepare.py docci --data /root/raw/data --raw /root/raw $E16
}
coco_images() {
  [ -f /root/raw/coco/.done ] && return 0
  mkdir -p /root/raw/coco && curl -fsSL --retry 5 -o /root/raw/coco/val2017.zip http://images.cocodataset.org/zips/val2017.zip &&
    python3 -m zipfile -e /root/raw/coco/val2017.zip /root/raw/coco && rm /root/raw/coco/val2017.zip && touch /root/raw/coco/.done
}
B="--e1 $RES/exp-036-regime-ladder --exp029 $RES/exp-029-ood-word-vectors --exp046 $RES/exp-046-unimodal --vectors /root/vectors"
E16="--exp016 $RES/exp-016-positive-controls --exp034 $RES/exp-034-coco-replication"
py() { timeout "$MAXTIME" uv run --no-sync python "$@"; }
EXTRA=bigscience/bloomz-560m,bigscience/bloomz-1b1,bigscience/bloomz-3b,Qwen/Qwen2.5-0.5B,Qwen/Qwen2.5-3B,unsloth/Llama-3.2-1B,huggyllama/llama-7b,openlm-research/open_llama_13b,huggyllama/llama-13b
status=0
if [ "$ROLE" = a ]; then
  vectors & V=$!
  (
    set -e
    docci_images & D=$!
    coco_images
    wait $D
    echo "=== smoke"
    py $X/extract.py dinov3,embed $B $E16 --out /root/smoke --lists /root/smoke/lists --activations /root/smoke/act --limit 300 --sets coco/c1,docci/ds1
    rm -rf /root/smoke
    echo "=== run"
    py $X/extract.py dinov3,embed $B $E16 --out "$OUT/a" --lists "$LISTS"
  ) || status=1
  wait $V || vectors || status=1
  py $X/extract.py lexical,coco $B $E16 --out "$OUT/a" --lists "$LISTS" || status=1
  py $X/extract.py llm $B $E16 --out "$OUT/a" --lists "$LISTS" --llms $EXTRA --tokens 3000 || status=1
  [ $status = 0 ] && touch "$OUT/a.done"
else
  vectors & V=$!
  (
    set -e
    echo "=== smoke"
    py $X/extract.py llm $B $E16 --out /root/smoke --lists /root/smoke/lists --limit 300 --llms Qwen/Qwen2.5-1.5B
    rm -rf /root/smoke
    echo "=== run"
    py $X/extract.py llm $B $E16 --out "$OUT/b" --lists "$LISTS"
  ) || status=1
  wait $V || vectors || status=1
  for _ in $(seq 240); do [ -f "$OUT/a.done" ] && break; sleep 30; done
  [ -f "$OUT/a.done" ] || { echo "pod a did not finish"; status=1; }
  if [ $status = 0 ]; then
    py $X/score.py knn $B --lists "$LISTS" --out "$OUT" || status=1
    py $X/anatomy.py $B --out "$OUT" || status=1
    py $X/score.py cka $B --lists "$LISTS" --out "$OUT" || status=1
  fi
fi
echo "job exit status: $status"
if [ "$GRACE" -ge 0 ]; then
  sleep "$GRACE"
  mkdir -p ~/.runpod && touch ~/.runpod/.runpod.yaml
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
fi

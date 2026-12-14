#!/usr/bin/env bash
pip install -r requirements.txt
cd geometry_aware_convergence

LLAMA3B_PATH=/workspace/hf/prh_llms/wit_1024/openlm-research_open_llama_3b_pool-avg.pt
LLAMA7B_PATH=/workspace/hf/prh_llms/wit_1024/openlm-research_open_llama_7b_pool-avg.pt

VITBASE_PATH=/workspace/hf/prh_vlms/prh/wit_1024/vit_base_patch14_dinov2.lvd142m_pool-cls.pt
VITLARGE_PATH=/workspace/hf/prh_vlms/prh/wit_1024/vit_large_patch14_dinov2.lvd142m_pool-cls.pt

LLAMA3B_PATH_BIG=/workspace/hf/wit_1m/shards/openlm-research_open_llama_3b/shard_0000.pt
VITBASE_PATH_BIG=/workspace/hf/wit_1m/shards/vit_base_patch14_dinov2.lvd142m/shard_0000.pt


LLAMA7B_PATH_BIG=/workspace/hf/wit_1m/shards/openlm-research_open_llama_7b/shard_0000.pt
VITLARGE_PATH_BIG=/workspace/hf/wit_1m/shards/vit_large_patch14_dinov2.lvd142m/shard_0000.pt

OUT_PATH="/workspace/results/emily/mutual_knn_all_k_random_weights"

NUM_PERMS=${NUM_PERMS:-200}

# python measure_alignment.py --modality_x language --modality_y vision  --metric mutual_knn_all_k --num-permutations "$NUM_PERMS" --output_dir "$OUT_PATH"

# OUT_PATH="/workspace/results/emily/nc_metrics_1025_streamline"

# python distance_metric_alignment.py --input_file_x "$LLAMA3B_PATH" --input_file_y "$VITBASE_PATH" --output_dir "$OUT_PATH" --normalize --gw_mode "standard" --n-evecs 20
# python distance_metric_alignment.py --input_file_x "$LLAMA7B_PATH" --input_file_y "$VITBASE_PATH" --output_dir "$OUT_PATH" --normalize --gw_mode "standard" --n-evecs 20

# python distance_metric_alignment.py --input_file_x "$LLAMA3B_PATH" --input_file_y "$VITLARGE_PATH" --output_dir "$OUT_PATH" --normalize  --gw_mode "standard" --n-evecs 20
# python distance_metric_alignment.py --input_file_x "$LLAMA7B_PATH" --input_file_y "$VITLARGE_PATH" --output_dir "$OUT_PATH" --normalize --gw_mode "standard" --n-evecs 20

# python distance_metric_alignment.py --input_file_x "$LLAMA3B_PATH_BIG" --input_file_y "$VITBASE_PATH_BIG" --output_dir "$OUT_PATH"


# python distance_metric_alignment.py --input_file_x "$LLAMA3B_PATH" --input_file_y "$LLAMA7B_PATH" --output_dir "$OUT_PATH" --normalize --gw_mode "standard"
# python distance_metric_alignment.py --input_file_x "$LLAMA3B_PATH" --input_file_y "$LLAMA7B_PATH" --output_dir "$OUT_PATH" --normalize --gw_mode "entropic"

# python distance_metric_alignment.py --input_file_x "$VITBASE_PATH" --input_file_y "$VITLARGE_PATH" --output_dir "$OUT_PATH" --normalize --gw_mode "standard"
# python distance_metric_alignment.py --input_file_x "$VITBASE_PATH" --input_file_y "$VITLARGE_PATH" --output_dir "$OUT_PATH" --normalize --gw_mode "entropic"

# python distance_metric_alignment.py --input_file_x "$LLAMA3B_PATH_BIG" --input_file_y "$VITBASE_PATH_BIG" --output_dir "$OUT_PATH" --normalize


FEATS=/workspace/hf
# RESULTS=/workspace/results/emily
LLM=openlm-research_open_llama_3b
LVM=vit_base_patch14_dinov2.lvd142m

LLAMA3B=openlm-research_open_llama_3b
LLAMA7B=openlm-research_open_llama_7b

VITBASE=vit_base_patch14_dinov2.lvd142m
VITLARGE=vit_large_patch14_dinov2.lvd142m

# "x_file|y_file|output_dir" per dataset
SETTINGS=(
    "$LLAMA3B_PATH|$VITBASE_PATH|$OUT_PATH"
    "$LLAMA3B_PATH|$VITLARGE_PATH|$OUT_PATH"
    "$LLAMA7B_PATH|$VITBASE_PATH|$OUT_PATH"
    "$LLAMA7B_PATH|$VITLARGE_PATH|$OUT_PATH"
    # 10k pair: all-k + null on every layer pair is very expensive at this N; enable only deliberately
    # "$LLAMA3B_PATH_BIG|$VITBASE_PATH_BIG|$OUT_PATH"
)

align() {  # align X_FILE Y_FILE OUT_DIR [extra measure_alignment args]
    local x=$1 y=$2 out=$3; shift 3
    python measure_alignment.py --input_file_x "$x" --input_file_y "$y" --output_dir "$out" "$@"
}

# align "$LLAMA3B_PATH" "$VITBASE_PATH" "$OUT_PATH"  --metric mutual_knn_all_k

# ---- uncertainty at N = 1024 from random subsets of the 10k shard ----
# Each subset repeats layer selection, the fixed-depth cells and the within-class null (vision- and
# language-side k-means clusters), so the intervals include selection and clustering variability.
# OUT_UQ=${OUT_UQ:-/workspace/results/emily/mutual_knn_all_k_uncertainty}
# N_SUBSAMPLES=${N_SUBSAMPLES:-100}
# SUBSAMPLE_SIZE=${SUBSAMPLE_SIZE:-1024}
# CLASS_COUNTS=${CLASS_COUNTS:-16,32}
# CLASS_PERMS=${CLASS_PERMS:-5}
# SEED=${SEED:-0}
#
# for pair in "$LLAMA3B_PATH_BIG|$VITBASE_PATH_BIG" "$LLAMA3B_PATH_BIG|$VITLARGE_PATH_BIG" \
#             "$LLAMA7B_PATH_BIG|$VITBASE_PATH_BIG" "$LLAMA7B_PATH_BIG|$VITLARGE_PATH_BIG"; do
#     IFS='|' read -r x y <<< "$pair"
#     align "$x" "$y" "$OUT_UQ" --metric mutual_knn_all_k \
#         --uncertainty \
#         --subsample-size "$SUBSAMPLE_SIZE" \
#         --n-subsamples "$N_SUBSAMPLES" \
#         --class-counts "$CLASS_COUNTS" \
#         --class-perms "$CLASS_PERMS" \
#         --seed "$SEED"
# done

# ---- class size vs dataset fraction: composed subsets of the 10k shard ----
# Clusters are fitted on the full pool (vision-side and language-side k-means, POOL_CLASSES clusters). Subsets
# are composed from C of those clusters with m items each: fixed N (m = N/C) and fixed m (N = C m), plus random
# subsets of the same sizes as the reference. Per subset: mutual kNN over all k, the within-class null, the
# within-class (item) curve over k = 1..m-1, and the class-centroid curve over k = 1..C-1.
# Selected cells (vision layer, language layer) are the modal choices of the uncertainty run.
# OUT_COMP=${OUT_COMP:-/workspace/results/emily/mutual_knn_all_k_class_size_composition}
# POOL_CLASSES=${POOL_CLASSES:-128}
# FIXED_N=${FIXED_N:-1024}
# FIXED_M=${FIXED_M:-32}
# COMP_CLASS_COUNTS=${COMP_CLASS_COUNTS:-8,16,32,64,128}
# REPLICATES=${REPLICATES:-10}
# COMP_PERMS=${COMP_PERMS:-5}
# SEED=${SEED:-0}
#
# for setting in "$LLAMA3B_PATH_BIG|$VITBASE_PATH_BIG|open_llama_3b|dinov2_base|9,23" \
#                "$LLAMA3B_PATH_BIG|$VITLARGE_PATH_BIG|open_llama_3b|dinov2_large|19,23" \
#                "$LLAMA7B_PATH_BIG|$VITBASE_PATH_BIG|open_llama_7b|dinov2_base|9,27" \
#                "$LLAMA7B_PATH_BIG|$VITLARGE_PATH_BIG|open_llama_7b|dinov2_large|19,27"; do
#     IFS='|' read -r x y nx ny cell <<< "$setting"
#     python class_size_composition.py \
#         --input_file_x "$x" --input_file_y "$y" --name_x "$nx" --name_y "$ny" \
#         --cell "$cell" \
#         --pool-classes "$POOL_CLASSES" \
#         --fixed-n "$FIXED_N" \
#         --fixed-m "$FIXED_M" \
#         --class-counts "$COMP_CLASS_COUNTS" \
#         --replicates "$REPLICATES" \
#         --num-permutations "$COMP_PERMS" \
#         --seed "$SEED" \
#         --output_dir "$OUT_COMP"
# done

# ---- fig06 intervals: paired resampling of all 140 model pairs ----
# The same item subsets are used in every pair, so per-family size changes get paired intervals. Per subset: raw
# overlap and the within-class null (vision-side k-means, C = 16, refitted on the subset) at the selected cell of the
# layer-control run (held fixed) and the last layer. POOL=shard_0000 draws N = 1024 subsets from the 10k shard and
# needs that shard for all 24 models; POOL=wit_1024 draws half-samples of the 1024 items of the 140-pair run.
OUT_FSU=${OUT_FSU:-/workspace/results/emily/mutual_knn_all_k_family_size_uncertainty}
LAYER_CONTROL_DIR=${LAYER_CONTROL_DIR:-/workspace/results/emily/mutual_knn_all_k_layer_control}
POOL=${POOL:-shard_0000}
N_SUBSAMPLES=${N_SUBSAMPLES:-100}
FSU_PERMS=${FSU_PERMS:-10}
SEED=${SEED:-0}

fsu() {
    python family_size_uncertainty.py \
        --layer-control-dir "$LAYER_CONTROL_DIR" \
        --pool "$POOL" \
        --subsample-size 1024 \
        --n-subsamples "$N_SUBSAMPLES" \
        --num-classes 16 \
        --label-sources y \
        --num-permutations "$FSU_PERMS" \
        --seed "$SEED" \
        --output_dir "$OUT_FSU" "$@"
}
fsu --check && fsu


# sweep() {  # sweep METRIC FLAG VALUE...  (baseline + null-calibrated, both datasets)
#     local metric=$1 flag=$2; shift 2
#     for v in "$@"; do
#         for setting in "${SETTINGS[@]}"; do
#             IFS='|' read -r x y out <<< "$setting"
#             align "$x" "$y" "$out" --metric "$metric" "$flag" "$v"
#         done
#     done
# }
# mknn
# NUM_PERMS=${NUM_PERMS:-200}
# for setting in "${SETTINGS[@]}"; do
#     IFS='|' read -r x y out <<< "$setting"
#     align "$x" "$y" "$out" --metric mutual_knn_all_k --num-permutations "$NUM_PERMS" --n 10
# done

# ---- 10k pair: k/N scaling ----
# One all-k call returns mKNN at every k=1..N-1 (so every k/N), for every layer pair. Rank matrices are
# computed once per call, so this costs about as much as 2-3 single-k runs and is cheaper than any
# multi-k sweep. Error bars from adjacent k, or any k/N grid, are then computed offline from the saved arrays.
# Cost warning: the null runs P shuffles on EVERY layer pair at N=10k. Time one run before launching.
# NUM_PERMS_BIG=${NUM_PERMS_BIG:-200}
# OUT_BIG="/workspace/results/emily/mutual_knn_all_k_sample_size_ablation"


# for n in 50 100 500 5000; do
# align "$LLAMA3B_PATH_BIG" "$VITBASE_PATH_BIG" "$OUT_BIG"  --metric mutual_knn_all_k --num-permutations "$NUM_PERMS_BIG" --n "$n"
# align "$LLAMA3B_PATH_BIG" "$VITLARGE_PATH_BIG" "$OUT_BIG"  --metric mutual_knn_all_k --num-permutations "$NUM_PERMS_BIG" --n "$n"
# align "$LLAMA7B_PATH_BIG" "$VITBASE_PATH_BIG" "$OUT_BIG"  --metric mutual_knn_all_k --num-permutations "$NUM_PERMS_BIG" --n "$n"
# align "$LLAMA7B_PATH_BIG" "$VITLARGE_PATH_BIG" "$OUT_BIG"  --metric mutual_knn_all_k --num-permutations "$NUM_PERMS_BIG" --n "$n"
# done


# Alternative (much more expensive for >3 k values): single-k runs at k matched in k/N to the 1024 runs.
# N_SMALL=1024; N_BIG=10000   # set N_BIG to the actual shard size
# for k in 5 10 20 50 100; do
#     k_big=$(( (k * N_BIG + N_SMALL / 2) / N_SMALL ))
#     align "$LLAMA3B_PATH_BIG" "$VITBASE_PATH_BIG" "$OUT_BIG" --metric mutual_knn --topk "$k_big" --num-permutations "$NUM_PERMS_BIG"
# done

# sweep mutual_knn --topk 5 10 20 50 100
# sweep mutual_nd --dist 0.995 0.99 0.98 0.95 0.9

# sweep cknna_local --topk 5 10 20 50 100 200 500 1000
# sweep cknda_local --dist 0.99 0.98 0.97 0.96 0.95 0.94 0.93 0.92 0.91 0.9

# for metric in mutual_knn mutual_nd cknna_local cknda_local; do
#     python measure_alignment.py --modality_x language --modality_y vision --metric "$metric" --later-layers --output_dir "revision_1001/alignment"
#     python measure_alignment.py --modality_x language --modality_y vision --metric "$metric" --null-calibrate --later-layers --output_dir "revision_1001/alignment"
# done
# exp-031: does LLM-vision alignment need word order, and what tracks capability? (WIT-1024, 15 LLMs)

**Status:**
- Features and calibrated scores: done 2026-11-28. PRH's 10 LLMs: pod run at 6d4d3e5, two shuffle seeds. 5 newer LLMs: f7de431, seed 0.
- Capability benchmarks: done 2026-11-28 (`bench.py`), all 15 LLMs, one RTX PRO 4500 pod.

**Owner:** oddharak

**Outputs:**
- `/workspace/results/oddharak/exp-031-shuffled-capability/`, with a local copy in `results/exp-031-shuffled-capability/`.
- Shuffled features in `/workspace/activations/<llm>/layer_XX/*_tf-shufw{0,1}.pt`. Intact features of the newer LLMs are under `*_tf-reext`.

**Code:**
- `extract.py`, `analyze.py`, `bench.py`, `bos_check.py`;
- `infra/runpod/run_exp031.sh` (features) and `run_exp031_bench.sh` (benchmarks);
- `tests/test_exp031_shuffle.py`;
- `geoprh.activation_cache.Variant.transform` and `prh_calibration --text-transform / --text-root / --llms`.

## Question

PRH's central evidence is a trend: LLMs that model language better align better with vision models. Is the alignment that distinguishes LLMs, and that tracks capability, carried by the words of the captions or by how LLMs use word order?

## Why this design (and not baseline subtraction)

- A word-count or word-vector baseline does not depend on the LLM: per ViT it is one constant, so subtracting it cannot change the ranking of LLMs. exp-023's "the trend survives the floor" is near-circular for this reason (exp-030 README).
- Shuffling each caption's words gives a baseline **specific to each LLM**: the same model, tokenizer, word knowledge and bag of words, but no word order.
- Comparing an LLM with itself on intact vs shuffled captions is not circular.

## Design

- **Data:** WIT-1024 (PRH's benchmark), original captions; 17 ViTs (cached CLS features).
- **LLMs (15):**
  - PRH's 10: BLOOMZ 560m-7b1, OpenLLaMA 3B-13B, LLaMA-7B/13B.
  - Five newer: Qwen2.5-1.5B and 7B (`Qwen/`), Llama-3.2-3B (`unsloth/`), Llama-3.1-8B (`NousResearch/Meta-Llama-3.1-8B`), Gemma-2-9B (`unsloth/gemma-2-9b`). The Llama and Gemma repos are ungated copies of the official base weights.
- **Conditions** (all hidden states, mean-pooled as in PRH; one GPU pass per LLM and condition):

| Code | Input |
|---|---|
| I | intact caption (`reext`, re-extracted on the same GPU as the shuffles) |
| S0, S1 | words shuffled within the caption, seeds 0 and 1 (S1 for PRH's 10 only so far) |
| G | I - S, the alignment that needs word order (derived) |

- **Word-level shuffle:** split on whitespace, permute, re-join, then tokenize. Multi-token words stay whole. The rng is keyed by (seed, row); 96% of captions change (the rest are one word).
- **Features:** PRH's recipe, also Koepke et al.'s. platonic-rep's `extract_llm_features` loads in bf16, left-pads, and mean-pools over all non-padding tokens, so the BOS is included where the tokenizer adds one. Gemma-2 runs with eager attention, because transformers 4.57's SDPA path drops its attention-logit soft-capping.
- **Scoring:** exp-023's calibrated path: `geoprh.prh_calibration`, Gröger's Algorithm 2, 200 permutations, max over layer pairs, mutual 10-NN and linear CKA. Calibrated score = raw score minus the mean of the null of the max.
- **Capability:** lm-evaluation-harness benchmarks as in Koepke et al. (2026, App. F.1, Table 3), with the harness's default task configurations (`bench.py`; lm-eval 0.4.13, bf16):

| Benchmark | Shots | Score |
|---|---|---|
| HellaSwag | 0 | accuracy |
| WikiText | 0 | 1 - bits per byte |
| ARC-Challenge | 4 | accuracy |
| LogiQA2 | 5 | accuracy |

  MMLU (5-shot) and GSM8K (5-shot) are deferred. Trends are reported per benchmark, as Koepke et al. do, with no composite score.

  Departures from the bare defaults, all recorded in each result JSON:
  - WikiText is scored in rolling windows of the model's maximum length. For long-context models (Qwen2.5 32k, Llama-3.x 128k, Gemma-2 8k) the windows are capped at 4,096 tokens, so the vocabulary-sized logits fit one 32 GB GPU. 2k-context models are unchanged, and almost all WikiText-2 documents are shorter than 4,096 tokens.
  - LogiQA2's dataset (`baber/logiqa2`, as named in the harness task) still uses a loading script, so the venv pins `datasets==3.6.0` with `HF_DATASETS_TRUST_REMOTE_CODE=1`.
  - **WikiText reads exactly one BOS.** The harness starts every rolling window with a prefix token (BOS) and also encodes the document with the tokenizer's default special tokens. Tokenizers that add BOS themselves (Llama, OpenLLaMA, Gemma) then read BOS twice and are scored on predicting the second one. `bench.py` encodes WikiText documents without special tokens. Models without a BOS (BLOOMZ, Qwen2.5) are unchanged. The effect is small: bits per byte drop by 0.002-0.005 for the Llama-type models (the harness-default scores are kept under `previous`).
  - OpenLLaMA uses its slow (sentencepiece) tokenizer, as its model card advises.
  - Batch size is the harness's `auto`; one model (bloomz-7b1) ran out of memory on ARC and was rerun with `expandable_segments`, still at `auto`.

  Smoke test on the pod (20 items per task): BLOOMZ-560m and Qwen2.5-1.5B ran all four tasks; the recorded shots and metric keys are as listed above. The full run scored every item (HellaSwag 10,042, WikiText 62 documents, ARC-Challenge 1,172, LogiQA2 1,572).

  **Left out: Gemma-2-9B on WikiText.** It scores 0.864 bits per byte (word perplexity 24.6), worse than BLOOMZ-3B, while it is the best of the 15 on HellaSwag and ARC-Challenge. Public references put it near 0.6 bits per byte (llama.cpp WikiText-2 token perplexity about 6.9). The single-BOS fix leaves it unchanged (0.866 to 0.864), and the mirror's config has both soft-cappings. The multiple-choice tasks compare likelihoods across answers and are unaffected. Cause not found; `analyze.py` (`EXCLUDED`) drops this one score, so the all-15 WikiText trend uses 14 LLMs. Gemma-2 is not among PRH's 10.

| LLM | HellaSwag | WikiText bpb | ARC-C | LogiQA2 |
|---|---|---|---|---|
| bloomz-560m | 0.317 | 1.076 | 0.210 | 0.225 |
| bloomz-1b1 | 0.346 | 0.953 | 0.221 | 0.226 |
| bloomz-1b7 | 0.385 | 0.950 | 0.264 | 0.225 |
| bloomz-3b | 0.425 | 0.883 | 0.317 | 0.236 |
| bloomz-7b1 | 0.475 | 0.803 | 0.372 | 0.253 |
| open_llama_3b | 0.494 | 0.657 | 0.369 | 0.265 |
| open_llama_7b | 0.528 | 0.623 | 0.421 | 0.273 |
| open_llama_13b | 0.558 | 0.591 | 0.439 | 0.295 |
| llama-7b | 0.571 | 0.604 | 0.451 | 0.278 |
| llama-13b | 0.600 | 0.568 | 0.510 | 0.299 |
| Qwen2.5-1.5B | 0.502 | 0.683 | 0.487 | 0.450 |
| Qwen2.5-7B | 0.600 | 0.594 | 0.592 | 0.658 |
| Llama-3.2-3B | 0.557 | 0.610 | 0.449 | 0.326 |
| Llama-3.1-8B | 0.608 | 0.546 | 0.550 | 0.405 |
| Gemma-2-9B | 0.610 | (0.864, left out) | 0.634 | 0.518 |

## Checks

- **Layer 0 does not change under a token shuffle** (no input position embeddings). Min row cosine 1.000 for bloomz-560m, llama-7b, Qwen2.5-1.5B, Llama-3.2-3B and Gemma-2-9B (50 captions each).
- **Calibration reproduces a stored `prh_val_calibrated` pair:** difference < 1e-9.
- **Same-GPU vs stored intact features** (PRH's 10, 170 pairs):
  - mutual 10-NN median |d| 0.0002, max 0.0008; CKA max 0.0001.
  - The bf16 drift between GPUs (min row cosine 0.9988 at bloomz-560m's last layer) does not change any score.

## Predictions and reading rules (fixed before running)

| | Prediction | Reading if it holds |
|---|---|---|
| P1 | Mutual 10-NN: the shuffled capability trend is clearly weaker (median Spearman S <= 0.6) | The capability trend in local alignment is carried by how LLMs use word order |
| P2 | Mutual 10-NN: I > S in at least 160/170 pairs | Order adds fine-scale alignment on PRH's own benchmark |
| P3 | CKA: the shuffled trend is about as strong as the intact one (within 0.15) | Global alignment and its family differences are lexical |

- The rules were written for one capability axis. `analyze.py` applies P1 and P3 to each benchmark, on PRH's 10 LLMs.
- S0 and S1 must agree within 0.1 in median Spearman.

## Results

Tables: `summary.md`, `trends.json`; figures `fig_llms.png` (per LLM, no capability axis) and `fig_trend.png` (one panel per benchmark and measure).

**1. Most of the level survives shuffling; intact still beats shuffled everywhere.**
- Intact > shuffled in 255/255 pairs (and 170/170 for PRH's 10 with either seed), on both measures. **P2 holds.**
- Median calibrated score:
  - mutual 10-NN: intact 0.114, shuffled 0.076;
  - CKA: intact 0.218, shuffled 0.144;
  - for reference, the TF-IDF word baseline is 0.035 mutual 10-NN (exp-023).

**2. What distinguishes LLMs is the part that needs order. This needs no capability axis.** Per ViT, across LLMs, the median (min to max) Spearman between intact calibrated score and its order gain G or its shuffled part S:

| LLMs | measure | rho(I, G) | rho(I, S) | I range (LLM means) | S range |
|---|---|---|---|---|---|
| PRH 10 | mutual 10-NN | 0.95 (0.85-0.98) | 0.87 (0.49-0.98) | 0.085-0.132 | 0.066-0.083 |
| PRH 10 | CKA | 0.81 (0.15-0.90) | 0.72 (-0.35-0.96) | 0.175-0.252 | 0.127-0.179 |
| all 15 | mutual 10-NN | 0.95 (0.90-0.97) | 0.76 (0.55-0.89) | 0.085-0.132 | 0.066-0.084 |
| all 15 | CKA | 0.87 (0.30-0.93) | 0.62 (-0.12-0.95) | 0.175-0.252 | 0.127-0.179 |

Shuffled, the 15 LLMs (five families, 0.56B-13B) are nearly interchangeable. Intact, they spread out, and the ordering follows the order gain.

**3. Families** (mean calibrated score over LLMs and ViTs, mutual 10-NN; S = seed 0):

| family | LLMs | I | S | G |
|---|---|---|---|---|
| BLOOMZ | 5 | 0.095 | 0.074 | 0.021 |
| OpenLLaMA | 3 | 0.128 | 0.081 | 0.047 |
| LLaMA-1 | 2 | 0.131 | 0.081 | 0.050 |
| Llama-3 | 2 | 0.124 | 0.082 | 0.043 |
| Qwen2.5 | 2 | 0.103 | 0.069 | 0.034 |
| Gemma-2 | 1 | 0.131 | 0.079 | 0.052 |

Within the newer families, the larger model gains more in G than in S: Qwen2.5 1.5B to 7B, G +0.007 vs S +0.004; Llama-3 3B to 8B, G +0.007 vs S +0.005.

**4. Depth:** the best LLM layer moves little between intact and shuffled input (relative depth about 0.7-1.0 in both).

**5. Capability trends: the trend is in the part that needs order.** Per ViT, across LLMs: median Spearman with capability, and median slope (calibrated score per unit of benchmark score). PRH's 10 LLMs:

| benchmark | mutual 10-NN rho: I / S / G | slope: I / S / G | CKA rho: I / S / G |
|---|---|---|---|
| HellaSwag | 0.96 / 0.81 / 0.96 | 0.177 / 0.055 / 0.136 | 0.59 / -0.20 / 0.85 |
| WikiText (1 - bpb) | 0.96 / 0.82 / 0.96 | 0.096 / 0.029 / 0.074 | 0.60 / -0.18 / 0.83 |
| ARC-Challenge | 0.95 / 0.83 / 0.95 | 0.166 / 0.051 / 0.127 | 0.52 / -0.26 / 0.84 |
| LogiQA2 | 0.93 / 0.78 / 0.95 | 0.603 / 0.168 / 0.474 | 0.68 / 0.03 / 0.88 |

- **Mutual 10-NN.** Shuffled alignment still rises with capability (rho about 0.8), but slowly: on HellaSwag its slope is 0.055 against 0.136 for the order gain. Most of the rise of intact alignment is in G, and G ranks the LLMs at least as well as intact alignment does, on every benchmark.
- **CKA.** Shuffled alignment has no trend (rho -0.26 to 0.03); the order gain has one (0.83-0.88), stronger than intact alignment's (0.52-0.68).
- **All 15 LLMs** (summary.md): every trend is weaker, because the newer models score higher on the benchmarks without aligning better (Qwen2.5-7B and Gemma-2-9B sit at intact 0.108 and 0.131 against LLaMA-13B's 0.130). This is Koepke et al.'s saturation, and it is strongest on the reasoning benchmarks: intact mutual 10-NN rho 0.83 (HellaSwag), 0.89 (WikiText), 0.67 (ARC-Challenge), 0.58 (LogiQA2). G stays at least level with intact on every benchmark and measure (mutual 10-NN 0.85 / 0.89 / 0.72 / 0.62), and shuffled stays lowest (0.53 / 0.64 / 0.33 / 0.18).
- **Verdicts (PRH's 10).**
  - P1 fails on every benchmark: the shuffled mutual 10-NN trend keeps rho 0.78-0.83, above the 0.6 threshold. Its slope is shallow, so the rule as written (a rank threshold) misses what the slopes show.
  - P3 fails on every benchmark, in the opposite direction from its reading: CKA's shuffled trend vanishes while the intact one is moderate. Global alignment's capability trend is not lexical either.
  - P2 holds (170/170).

**Reading.**
- The capability-free result (point 2) is the robust core: LLMs differ in alignment mainly through the part that needs word order.
- The capability trend follows the same split. The words alone (shuffled) carry most of the level and little of the trend; the part that needs order carries most of the trend, on all four benchmarks and both measures.
- For newer models the trend saturates, as Koepke et al. report: they score higher on the benchmarks without aligning better.
- What "needs order" means: shuffled words are still read in context (every token attends to the others); what they lose is order. Two readings fit:
  - (a) composition (which attribute belongs to which object) that matches the image;
  - (b) a more precise encoding of the same words in well-formed text, with shuffling putting every model out of distribution.
  Shuffling cannot separate them, and exp-030's toy shows I - S > 0 even when order carries no image information.
- Shuffled text is out of distribution, so the order effect is an upper bound.

## Robustness: the start token in the pooled features (`bos_check.py`)

**Measured on WIT-1024** (local GPU): Llama-3.2-1B adds a BOS; Qwen2.5-1.5B does not.
- **The start token is an attention sink.**
  - In middle layers its norm is 20-174x that of the other tokens; without a BOS the first caption word takes this role at about 12x.
  - Its hidden state is the same for every caption, and it enters the mean with weight 1/(n+1), so the pooled features carry caption length. The share of 10-NN neighbours with the same length +/- 1 token is 0.38 with the BOS in the mean vs 0.24 without (random 0.11).
- **Keeping the start token in the input but out of the mean raises single-model levels:**

| model | mutual 10-NN, DINOv2-S / CLIP-B | CKA |
|---|---|---|
| Llama-3.2-1B | +0.015 / +0.022 | +0.05 |
| Qwen2.5-1.5B (EOS prepended as a start token) | +0.009 / +0.015 | +0.01 |

**Decision: keep PRH's recipe.** It is the convention of PRH, Gröger et al. and Koepke et al. ("average pooling over non-padding tokens"), and every comparison here is within one model and one recipe. This is an appendix robustness note, not a reason to re-extract. On long captions the start token's weight 1/(n+1) is small. The stored JSON in `results/.../bos_check/` also contains bpb fields from that script; they are not used (see below).

## Superseded: bits per byte on the captions

Earlier versions of this README and of `analyze.py` (up to commit c2fe72e) used 1 - bpb on the WIT-1024 captions as the capability axis. That number is a by-product of platonic-rep's feature extraction. It was dropped for three reasons:
- It is not PRH's axis (OpenWebText bpb) nor Koepke et al.'s (harness benchmarks).
- For tokenizers without a BOS (BLOOMZ, Qwen2.5) it leaves the first caption token unscored, so it is not comparable across families.
- It is measured on the same captions as the alignment.

## Run

```bash
# features and scores (one GPU pod; LLMS / SEEDS / STAGES override the defaults)
ssh root@<ip> -p <port> 'BRANCH=oddharak bash -s' < infra/runpod/setup_pod.sh
ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp031.sh > /workspace/results/oddharak/exp-031.log 2>&1 < /dev/null & disown"
# capability benchmarks (one GPU pod; own lm-eval venv; resumable per model)
ssh root@<ip> -p <port> "cd /root/geometry-aware-prh && setsid nohup bash infra/runpod/run_exp031_bench.sh > /workspace/results/oddharak/exp-031-bench.log 2>&1 < /dev/null & disown"
# analysis (local)
uv run python experiments/exp-031-shuffled-capability/analyze.py --out results/exp-031-shuffled-capability --stored results/prh_val --stored-cal results/prh_val_calibrated
```

Both pod scripts terminate their pod `GRACE` seconds after the job. Never `pkill sleep` on a pod.

**Cost so far:**
- features for PRH's 10: about 2.7 h, about $2;
- the newer 5: about 1 h, about $0.7;
- benchmarks: about 8 h on an RTX PRO 4500 ($0.72/h), about $5.80, including three reruns (OOM, a missing tokenizer dependency, an incomplete volume snapshot) and the single-BOS WikiText pass; plus a few minutes of a CPU pod to copy the results.

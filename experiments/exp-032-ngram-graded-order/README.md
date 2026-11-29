# exp-032: how much word order does the LLMs' fine-scale gain need? (n-gram baselines and graded shuffles)

**Status:** Part A done and Part C pilot done, 2026-11-15; Part B minimal set done 2026-11-29 (word-level shuffles; Qwen, seed 1 and half-split scoring deferred) · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-032-ngram-graded-order/` (copy in local `results/exp-032-ngram-graded-order/`) · **Code:** `run_a.py`, `analyze_a.py`, `pilot_vit_depth.py`, `tests/test_ngram_floor.py`, `infra/runpod/run_exp032a.sh`

## Part A results (2026-11-15)

**Run:**
- CPU pod (cpu3g, 16 vCPU, $0.64/h), 19:33-19:46 UTC, about $0.15. Terminated and verified (404).
- 408 rows (2 caption sets x 34 kernels x 3 splits x 2 ViTs); md5 matches between the pod and local copies.
- **Check:** the Gram path reproduces exp-029's `F__word_nostop` row within 2.0e-5 (limit 1e-4).
- **Outputs:** `summary_a.md` (tables), `fig_ngram_ladder.png`.

**Method:** each family's configuration is chosen on one half of the images and scored on the other, in both directions (whiskers in the figure). Calibrated score, levels only.

| DINOv2, k = 10 | word counts (exp-029) | unigram grid | 1-2-grams | 1-3-grams | content bigrams only | static vectors | static + 1-2-grams | LLMs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original captions | 0.037 | 0.038 | 0.038 | 0.036 | 0.012 | 0.048 | 0.051 | **0.071** |
| Gemini captions | 0.248 | 0.260 | 0.264 | 0.248 | 0.180 | 0.211 | **0.266** | 0.253 |

CLIP agrees: original captions 0.040 / 0.041 / 0.041 / 0.039 / 0.014 / 0.057 / 0.058 / **0.089**; Gemini 0.237 / 0.246 / 0.245 / 0.231 / 0.167 / 0.198 / 0.247 / 0.246.

**Predictions:**

| | Result | Verdict |
|---|---|---|
| Q1 | original, k = 10: n-grams = unigrams (DINOv2 0.038 vs 0.038; CLIP 0.041 vs 0.041) | **fails** |
| Q2 | original, k = 10: static + n-grams far below the LLMs (0.051 vs 0.071; 0.058 vs 0.089) | holds |
| Q4 | Gemini: n-grams add at most 0.013 in kNN, but *lower* CKA by 0.09-0.11 | holds for CLIP; fails for DINOv2 (k = 1000 +0.013 and the CKA drop) |

**Reading:**
1. **Local word order, as exact n-grams, adds nothing on human captions.**
   - Bigrams and trigrams do not move fine-scale alignment above unigrams.
   - Content-word bigrams alone are near chance (k = 10 0.012-0.014; k = 1000 0.003). Short captions rarely share an exact word pair.
   - Adding n-grams to static word vectors gains only +0.001 to +0.003.
   - The LLMs' fine-scale advantage needs word order (exp-022, exp-026), yet a static phrase table cannot reproduce it.
   - So the order-dependent gain is not "matching the same phrases". It needs a model that composes words in context and generalises across wordings. Part B (windowed shuffles) asks how much order that takes.
2. **On Gemini captions, representations with no LM reach the LLMs at fine scale.**
   - The unigram grid and static + 1-2-grams match or pass the LLMs at k = 10 (DINOv2 0.260 / 0.266 vs 0.253; CLIP 0.246 / 0.247 vs 0.246) and at k = 100.
   - The LLMs stay ahead in CKA (DINOv2 0.744 vs 0.658) and, slightly, at k = 1000.
3. **Sparse, very high-dimensional n-gram kernels lose CKA.** On Gemini, 1-2-grams drop CKA from 0.646 to 0.533 (DINOv2), while kNN is unchanged or slightly up. This is the kernel-rank sensitivity seen before (exp-023, exp-025).

**Limits:**
- Exact-match n-grams are sparse on short captions, so a fail of Q1 shows that *static phrase tables* do not capture the order effect. It does not show that LLMs use no local phrase structure.
- Selection is over more variants for the unigram grid (8) than for exp-029's floor (3). The unigram grid is therefore the fairer unigram reference for the n-gram rows.
- 4 LLMs, 2 ViTs, one image set.

## Question

exp-022 and exp-026 found that the LLMs' fine-scale (k = 10) alignment above the word baseline disappears when a caption's tokens are shuffled, and survives deleting function words. exp-029 found that static word vectors close most of the coarse gap but only a third of the fine one on human captions.

**What kind of order is needed?**
- **Local phrase structure** ("red tram", "next to the station"), which a static n-gram model also captures.
- **Composition beyond phrases**, which only a contextual model provides.

## Part A: n-gram baselines (CPU, no LM)

The same captions, ViTs, measures and split-half selection as exp-029. New kernels:

| Code | Kernel | Knows |
|---|---|---|
| U | word TF-IDF, unigrams (exp-029's floor F, best variant) | which words |
| N2 | word TF-IDF over unigrams + bigrams | + local word pairs |
| N3 | word TF-IDF over 1- to 3-grams | + local triples (Hodosh et al. 2013's trigram kernel; CIDEr's n-grams) |
| N2c | bigrams only between content words (stopwords removed first) | content-word pairs, without function-word glue |
| SV | static word vectors (exp-029's best general text, chosen on half A) | word similarity, no order |
| SV+N2 | concatenation of SV and N2 (each block l2-normalised) | similarity + local order, still no LM |

- Variants per n-gram kernel: plain and sublinear TF, with and without stopwords, min_df in {1, 2}. The variant is chosen on half A, scored on half B, as for every kernel in exp-029.
- Comparison rows: the 4 exp-016 LLMs (best cell chosen on half A), and the floor and static rows recomputed on the same splits.

## Part B: Finding 2 with word-level shuffles (GPU)

**Why.** Every shuffle result in the paper except Finding 3 comes from exp-026, which permuted **token ids** (`exp-022 phase2.shuffled_ids`). That splits multi-token words into fragments the model never sees in training. It tests robustness to garbled input, not word order. Only word-level shuffles are used from now on. Part B re-runs exactly the shuffle results the paper reports, and nothing else.

**What it replaces:**

| Paper item | Old source | Replaced by |
|---|---|---|
| Table `tab:masking`: "shuffled", "no function words, shuffled" (original and Gemini) | exp-026 | `wshuf`, `nofunc_wshuf` |
| Fig. `fig:masking` (LLM depth, Gemini) and its original-caption version | exp-026 | same rows, every LM layer |
| §7 "order matters at every vision layer"; App. Fig. `fig:vit-depth-order` | exp-032 Part C pilot from exp-026 rows | same rows, all 7 ViT layers |
| Finding 3 note (WIT-1024 vs WIT-10k shuffle level) | exp-026 + exp-031 | readout 2 below |
| Text: abstract, intro "Order", §3 method, limitations ("token-level shuffling") | | rewritten from the new numbers |

App. Fig. `fig:depth` (exp-022, Pythia-410M / OpenLLaMA / BLOOMZ, token shuffles along LLM depth) duplicates `fig:masking` for the same two 7B LLMs. **Proposal: drop it** rather than re-run it.

**Design.**
- **LLMs:** OpenLLaMA-7B and BLOOMZ-7b1 (the paper's pair, so every number is replaced 1:1), plus Qwen2.5-7B as a third family. The order experiment (exp-033) uses the same three, so all order conditions share models and pipeline.
- **Data:** WIT-10k (n = 10240), original and Gemini captions; DINOv2 and CLIP, all 7 stored layers.
- **Conditions:** `intact` and `nofunc` (re-extracted on the same GPU as the shuffles); `wshuf` (seeds 0 and 1); `nofunc_wshuf` (seeds 0 and 1). Unshuffled deletions (`nouns`, `nonouns`, random controls) are unaffected and keep their exp-026 rows.
- **Word shuffle** (as in exp-031): split on whitespace, permute, re-join, then tokenize. Punctuation moves with its word, and the shuffle spans the whole caption. The rng is keyed by (seed, row). The multiset of whitespace words is unchanged by construction.
- **Lexical baseline:** TF-IDF of the same words, reused from exp-026 (a word shuffle keeps the bag of words).
- **Scoring:** exp-026's scorer: every LM layer x 7 ViT layers, mutual kNN at k = 10, 100 and 1000, and linear CKA, as calibrated scores (minus the exact null).
- **Layer selection (a change from exp-026, which chose the best LM layer in sample):** choose the (LM, ViT) layer on one half of the images and score on the other, both directions, as in §4. Also report a fixed layer chosen on `intact` and applied to every condition. Taking the max over 33 noisy layers per condition biases a "shuffled = baseline" comparison upward.
- **Uncertainty:** two shuffle seeds; paired bootstrap over images (1000 resamples) for intact - wshuf and wshuf - baseline, per LLM x ViT pair.

**Checks (before reading):**
- `intact` and `nofunc` reproduce exp-026's stored rows within 0.003 at the same layers.
- Unit test: a word shuffle keeps each caption's multiset of words, is deterministic per (seed, row), and leaves one-word captions unchanged.
- The seeds agree within 0.005 at the selected layer.

**Readouts, fixed before the run:**
1. **Original captions, k = 10, held-out layer:** `wshuf` vs its baseline and vs `intact`, with paired bootstrap CIs.
2. **Scale:** WIT-10k at k = 100 covers the same share of images as WIT-1024 at k = 10. Compare `wshuf` vs baseline there with exp-031 (0.076 vs 0.035 at WIT-1024).
3. **No function words:** `nofunc_wshuf` vs its baseline, as in 1.
4. **Depth:** the `wshuf` profile along LLM depth (does it dip below the baseline at mid-depth on Gemini?) and along ViT depth (§7).

**Cost:** one RTX PRO 4500 pod ($0.72/h). 3 LLMs x 2 caption sets x 6 conditions = 36 forward passes of 10,240 captions, plus scoring: an estimated 2-3 h, about $2. A local smoke test runs first (bloomz-560m, n = 512).

### Part B results: minimal set (2026-11-29)

**Run:**
- Pod RTX PRO 4500, 08:33-09:51 UTC, about $0.95; self-terminated (404 verified).
- `run_b.py` with the paper's two LLMs (OpenLLaMA-7B, BLOOMZ-7b1), word-shuffle seed 0, all images (no half-split scoring).
- Rows: `results/exp-032-ngram-graded-order/part_b/` (md5 matches the volume).
- Intact original captions reproduce exp-026's stored scores exactly (max difference 0.000, both LLMs, both ViTs). Intact and no-function-word Gemini rows are reused from exp-026.
- Tables: `part_b/summary.md` (`analyze_b.py`).

**Calibrated scores at the best layer, mean over 2 LLMs x 2 ViTs** (`fixed`, intact's best layer applied to every condition, differs by at most 0.008):

| | k = 10: words | LLM | k = 100: words | LLM | CKA: words | LLM |
|---|---|---|---|---|---|---|
| *Original captions* | | | | | | |
| intact | .034 | .083 | .045 | .148 | .087 | .353 |
| words shuffled | .034 | **.060** | .045 | .106 | .087 | .250 |
| no function words | .033 | .078 | .043 | .135 | .077 | .321 |
| ... then shuffled | .033 | .061 | .043 | .107 | .077 | .262 |
| *Gemini captions* | | | | | | |
| intact | .184 | .254 | .236 | .363 | .561 | .672 |
| words shuffled | .184 | .213 | .236 | .326 | .561 | .646 |
| no function words | .204 | .258 | .273 | .368 | .575 | .678 |
| ... then shuffled | .204 | .209 | .273 | .318 | .575 | .640 |

**Readings:**
1. **A word shuffle does not return the LLMs to the bag of words.**
   - On original captions at k = 10, word-shuffled LLMs reach 0.060, between the words (0.034) and intact (0.083), in all 4 LLM x ViT pairs (0.050-0.071 vs words 0.031-0.037).
   - exp-026's token shuffle gave 0.034, exactly the words. The paper's claim was an artefact of breaking words into fragments.
   - Same picture on WIT-1024 (exp-031: 0.076 vs 0.035).
2. **On Gemini captions,** word-shuffled LLMs stay above the words (0.213 vs 0.184). With function words removed and then shuffled, they reach the words (0.209 vs 0.204, 2 of 4 pairs above).
3. **Layer selection makes no difference here.** Intact's best layer applied to every condition gives the same values within 0.008. In-sample selection did not inflate the shuffled conditions.
4. **Scale (k/n):** at k = 100 on WIT-10k, the same share of images as k = 10 on WIT-1024, word-shuffled LLMs are also well above the words (0.106 vs 0.045). So shuffles behave the same way on both datasets; the earlier discrepancy came from the token shuffle, not from k/n.

**Deferred:** Qwen2.5-7B, seed 1, half-split scoring.

## Part C: alignment along the vision model's depth (no extra compute)

Every kernel and LLM condition above is scored against all 7 stored ViT layers, so each text representation gets a depth profile along the ViT.

**Question:** does alignment grow in the same order (word counts < static word vectors < n-grams < shuffled LLM < intact LLM) at every ViT depth? And do the richer representations gain *specifically* in late ViT layers?

**Readouts.** These are ordinal or level comparisons; no scores are added or subtracted:
1. levels per ViT layer for each representation;
2. the rank order of representations at each ViT layer;
3. the peak ViT depth of each representation;
4. the same for word-class kernels (nouns only vs everything but nouns, exp-026 floors), to test "beyond objects".

**Expectation, stated before the pilot:** mostly parallel profiles. exp-027 found LLM alignment tracking the word floor at a near-constant ratio along ViT depth. A clear differential would be a peak at a later ViT layer, or the ladder's spacing opening up in the last blocks, for richer representations.

**Pilot** (2026-11-15, on stored rows, `pilot_vit_depth.py`):
- **Sources:** exp-029 rows (TF-IDF, static and caption word vectors, 4 LLMs; configuration chosen on half A, profile read on half B) and exp-026 rows (2 LLMs, intact vs shuffled input, word-class floors; LM layer chosen in sample).
- **Outputs** in `results/exp-032-ngram-graded-order/`: `pilot_vit_depth.md` (tables), `fig_vit_depth_ladder.png`, `fig_vit_depth_order.png`, `vit_depth.csv`.

**Pilot results:**

1. **The ladder holds at every ViT depth on human captions.**
   - On original captions, word counts < static word vectors < LLMs at all 7 ViT layers, for DINOv2 and CLIP and for all three measures.
   - The one exception: same-source caption vectors sit at or just below word counts at k = 10.
   - So the gradation is not a property of one chosen layer.
2. **The profiles are parallel, as expected.**
   - Peak depths agree within one stored layer. For CLIP, every representation peaks at 1.00. For DINOv2 mutual kNN, all peak at the same layer.
   - The only difference is DINOv2 CKA, where word counts peak one layer *later* (0.83 Gemini, 1.00 original) than the richer representations (0.67, 0.83). That is the opposite of "richer text aligns with deeper vision".
   - Every representation rises over the same layers.
   - No representation gains specifically in the last blocks. Richer text representations align better with every ViT layer, not with "deeper" ones.
3. **Order matters wherever there is alignment.**
   - On original captions at k = 10, the shuffled LLM lies on top of word counts at every ViT layer (e.g. DINOv2 0.030 vs 0.030 at depth 0.83).
   - The intact LLM pulls away at every layer where alignment is above zero.
4. **Word classes (Gemini) point the other way from "beyond objects".**
   - In CKA, the nouns-only and no-nouns TF-IDF kernels are level in early ViT layers (DINOv2 0.117 vs 0.121 at depth 0; CLIP 0.199 vs 0.208 at 0.17).
   - Nouns pull far ahead in late layers (DINOv2 0.631 vs 0.478 at 0.83; CLIP 0.529 vs 0.381 at 1.00).
   - So late ViT layers become relatively more aligned with nouns (objects).
   - In mutual kNN, nouns lead at every depth.
   - Caveat: "no nouns" mixes attribute words with function words. Class-specific kernels (adjectives, colour and material words, verbs) along ViT depth are needed before any claim.
5. **Gemini captions:** static general-text vectors sit below word counts at every ViT depth. At DINOv2's last layer, word counts even beat the LLMs at k = 10 (0.237 vs 0.224).

**Reading:** the depth profile is a robustness result for the ladder (it holds along the whole vision model), not evidence that deep ViT layers align with more abstract language. If anything, depth shifts alignment towards nouns. That is worth a proper word-class test (Part C, next step).

## Readouts

1. **Levels at k = 10, 100, 1000 and CKA**, half B, for U, N2, N3, SV, SV+N2 and the LLMs. These are level comparisons (no ratios, no subtraction of scores), with spread over disjoint halves.
2. **Dose-response:** best-layer alignment vs order kept (Wall, W2, W4, W8, Wp, W1), per measure and caption set.
3. **Depth:** where in the LM each condition's alignment peaks.

## Predictions and reading rules (fixed before running)

| | Prediction |
|---|---|
| Q1 | Original captions, k = 10: N2 or N3 beats U (local order adds fine-scale alignment even without an LM) |
| Q2 | Original captions, k = 10: SV+N2 stays below the LLMs |
| Q3 | Fine-scale alignment recovers most of the way by W4 or Wp |
| Q4 | Gemini captions: n-grams add little over U at any scale, because the word floor is already near the LLMs (exp-029) |

**Reading:**
- **Q1 holds and SV+N2 reaches the LLMs at k = 10:** what LLMs add above static word knowledge is mostly local phrase structure, which a static n-gram model reproduces.
- **Q1 holds but Q2 holds too, and Q3 holds:** LLMs need local order and do more with it than an n-gram table, through composition within phrases.
- **Q3 fails** (recovery only at W8 or W1): the gain needs order beyond phrases, i.e. composition across the caption.

## Limits known in advance

- Shuffled and windowed text is out of distribution for the LM, so drops are upper bounds.
- Noun chunks from spaCy's small model are imperfect on long generated captions.
- Two LLMs in Part B; four in Part A.

## Cost

- **Part A:** CPU only, on exp-029's pipeline. About 30-60 min on cpu3g 16 vCPU (about $0.64/h), about $0.5. The n-gram vocabulary of Gemini captions is large, so cap it with min_df and max_features (chosen on half A).
- **Part B:** GPU.
  - 2 LLMs x 6 conditions x 2 caption sets.
  - Gemini passes take about 12.5 min each for a 7B model (exp-026); original captions under 1 min.
  - About 2.5 h on an RTX PRO 4500 (about $0.72/h), about $2.
  - It can share the pod with exp-031.

## Implementation notes

- Part A: extend `experiments/exp-029-ood-word-vectors/run.py` kernels with sklearn `TfidfVectorizer(ngram_range=...)` features. Reuse its split-half selection and scorer.
- Part B: add the conditions to `experiments/exp-026-word-masking/masks.py` (word-level `window_shuffle(words, w, rng)`, `phrase_shuffle(doc, rng)`) and reuse exp-026's `run.py` score stage.
- Tests: windowed shuffles keep the bag of words, W1 is the identity, and Wp keeps every noun chunk contiguous.

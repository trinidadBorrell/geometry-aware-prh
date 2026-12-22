# Analysis protocol for the ACL 2027 experiments (E1–E4), fixed before the runs

Frozen 2026-12-10, before any E1–E3 data existed. The commit that adds this file is the timestamp.

**Changes after this commit** go in the changelog at the end, each with its date and reason.

**Status of analyses:** an analysis not listed here is exploratory, and the paper labels it as such.

## 1. Data

| Set | Images (evaluation) | Caption conditions |
|---|---|---|
| WIT-10k | the exp-016 set: Koepke et al.'s recaptioned WIT, first 10,240 rows | `orig`; Gemini `g1` (first sentence), `g3` (first 3 sentences), `gfull` |
| DOCCI | 10,240 images drawn with seed 0 from train + test (the images with descriptions) | `d1` (first sentence), `d3` (first 3 sentences), `dfull` |
| COCO-5k | val2017, all 5,000 images | caption 1 (lowest annotation id) |
| WIT-1024, COCO-1024 | as in exp-031 / exp-034 C | original caption / caption 1 |
| SugarCrepe++ | swap_att + swap_obj, one item per image | P1, P2, N, P3 (§6) |

**Sentence splitting:** spaCy `en_core_web_sm` sentencizer. A caption with fewer sentences than the condition keeps all of its sentences.

**DOCCI development set:** the remaining DOCCI images. It is used only for the robustness protocol (§5.2).

## 2. Models

**Core LLMs (10):**

| Family | Small | Large |
|---|---|---|
| BLOOMZ | bigscience/bloomz-1b7 | bigscience/bloomz-7b1 |
| OpenLLaMA | openlm-research/open_llama_3b | openlm-research/open_llama_7b |
| Llama-3 | unsloth/Llama-3.2-3B | NousResearch/Meta-Llama-3.1-8B |
| Qwen2.5 | Qwen/Qwen2.5-1.5B | Qwen/Qwen2.5-7B |
| Gemma-2 | unsloth/gemma-2-2b | unsloth/gemma-2-9b |

Gemma-2 runs with eager attention.

**LLM features:** bf16, every hidden state including layer 0, mean over all non-padding tokens (BOS included), PRH preprocessing (clamp at q = 0.95, l2 norm).

**Core vision models (CLS unless noted):**

| Model | Notes |
|---|---|
| `vit_giant_patch14_dinov2.lvd142m` | **primary** |
| `vit_huge_patch14_224.mae` | |
| `facebook/ijepa_vith14_1k` | patch mean |
| `vit_large_patch16_224.augreg_in21k` | |
| `vit_huge_patch14_clip_224.laion2b` | reference; never pooled with the vision-only models |

**Vision layers:** 7 evenly spaced blocks, as in exp-016.

**Extended capability panel:** the 15 LLMs of exp-031, plus:

| Family | Additions |
|---|---|
| Pythia-deduped | 410M, 1.4B, 2.8B, 6.9B, 12B |
| Qwen2.5 | 0.5B, 3B |
| Llama-3.2 | 1B |
| Gemma-2 | 2B |
| OLMo-2 | 1B, 7B, 13B |

It is scored against PRH's 17 ViTs on WIT-1024 and COCO-1024.

## 3. Representations (no selection among variants)

| Rung | Definition |
|---|---|
| `tfidf` (primary lexical) | word unigrams, lowercase, sklearn default token pattern, sublinear TF, smoothed IDF fitted on the condition's own captions, l2 rows, no stopword list, min_df = 1 |
| `bow` | binary word presence, l2 rows |
| sensitivity (appendix only) | raw-TF TF-IDF; TF-IDF with sklearn's English stopwords; 1–2-gram TF-IDF (min_df = 2) |
| `glove` (primary static) | GloVe 6B-300d, IDF-weighted mean of in-vocabulary words, l2 |
| `wiki300` | PPMI-SVD on Wikipedia (exp-029 wiki-10x), d = 300 |
| `domain300` | PPMI-SVD, d = 300, fitted on held-out captions of the same regime: WIT captions outside the evaluation set, COCO train2017, DOCCI dev, Gemini captions outside the evaluation set |
| `emb` | LLM layer 0 (input embeddings, pooled as above) |
| `shuf` | LLM on whole-word shuffles (`geoprh.word_shuffle`, rng keyed by seed and row) |
| `intact` | LLM on the original caption |

**Shuffle seeds:**
- 0–4 for `orig`, COCO, `g1`, `d1`;
- 0–2 for `g3`, `gfull`, `d3`, `dfull`;
- seeds 0–2 on WIT-1024 and COCO-1024.

The shuffled score uses per-item overlaps averaged over seeds. Its CKA is the mean over seeds.

## 4. Measures

All measures come from `geoprh.metrics`:

| Measure | Role | Chance level |
|---|---|---|
| mutual kNN, k = 10 | **primary** | k/(n − 1) |
| mutual kNN, k = 100 | secondary | k/(n − 1) |
| linear CKA | secondary | exact permutation mean |

**Calibrated score:** raw score minus its chance level.

**Ties:** broken with `tie_seed = 0` for every representation.

## 5. Layers and selection

### 5.1 Primary protocol: full data, the same rule for every representation

**Levels:**
- **Statistic:** the max over the representation's layer grid, which is all LLM layers × 7 vision layers. Lexical and static rungs have one text layer.
- **Calibration:** subtract the mean of the permutation null of that max: Gröger et al. Algorithm 2, 200 permutations, one permutation applied to all layers.
- **Exception:** n ≥ 5,000 with lexical rungs only, where the exact null of each cell may be used. The max over 7 vision layers is then calibrated with 200 permutations as well.

**Paired contrasts between conditions of the same LLM** (intact vs shuffled, P1/P3/N):
- one (text layer, vision layer) cell per LLM × vision model × measure;
- the cell is chosen on the mean over the contrasted conditions;
- the same cell is used for every condition.

### 5.2 Robustness protocol (appendix)

1. **Development/evaluation split:** layers are chosen on an equal-size disjoint development sample and applied to the evaluation set.
   - WIT: rows 10,240–20,479 of the recaptioned set;
   - COCO: 5,000 train2017 images;
   - DOCCI: the dev remainder.
2. **Fixed readout:** LLM relative depth 0.75 against the last stored vision layer.

**Claim robustness:** a headline claim is robust if its sign is unchanged under both.

## 6. SugarCrepe++ control P3 (E3)

**What P3 is:** P1's words rearranged without changing the meaning, built by rule from spaCy's dependency parse. Two rules are allowed:

- **(a) Coordination:** two coordinated noun phrases are swapped with their modifiers ("A and B" → "B and A").
- **(b) Symmetric relation:** "X next to / beside / near / with Y" → "Y … X".

Items to which no rule applies are excluded. N is SugarCrepe's own negative.

**Item set:** swap_exact items that admit P3.

### Text-only gates (before any image is scored)

| Gate | Requirement |
|---|---|
| G1 | at least 300 images |
| G2 | the same words: P3's word multiset equals P1's for every item |
| G3 | median share of 10-NN captions kept vs P1 in each core LLM's space (relative depth 0.75): P3 within ±0.10 of N |

**If G3 fails:** stratify by P1 length (words), a covariate fixed before the edit. Do not bin by displacement.

### Human check

- Two annotators judge 200 random items.
- Each annotator sees one caption (P3 or N, shuffled and blind) with its image.
- Question: "Is the caption true of the image?"
- **Reported:** Cohen's κ and accuracy.
- **Dropped:** P3 items judged false by both annotators, and N items judged true by both.

### Primary test (H1)

- Per LLM: Δ = calibrated mutual 10-NN(P3) − (N), DINOv2-g, paired bootstrap over images (2,000 resamples).
- **H1 holds if** Δ > 0 with its 95% CI excluding 0 in at least one model of at least 4 of the 5 families, and the LLM-level bootstrap mean Δ excludes 0.
- **Lexical rungs** must give Δ = 0 exactly. The 1–2-gram rung is the placebo.

### Secondary and exploratory tests

- **Secondary (H2):** P1 − P3 vs P1 − P2. The 358-item no-style-word subset of the exp-033 audit is a prespecified subgroup.
- **Exploratory (H3):** Δ against HellaSwag across the core LLMs, with family fixed effects.

## 7. Uncertainty

| Quantity | Method |
|---|---|
| mutual kNN | paired bootstrap over images, 2,000 resamples, from stored per-item overlaps |
| CKA | delete-1/20 block jackknife over images (seeded blocks) |
| quantities across LLMs | bootstrap over LLMs (2,000), all vision models kept per LLM |

**Intervals:** 95%.

**No percentile bootstrap for CKA:** duplicated images bias CKA in with-replacement resamples, so CKA uses the jackknife.

## 8. Capability (E2)

**Primary measure:** HellaSwag 0-shot accuracy, lm-eval-harness, the `bench.py` settings of exp-031.

**Sensitivity:** ARC-Challenge, LogiQA2, WikiText (Gemma-2-9B's WikiText stays excluded), MMLU if run.

**Primary estimand:**
- G_l = mean over vision models of (intact − shuffled), the per-LLM order increment, per dataset (WIT-1024, COCO-1024);
- β_w: the slope of G_l on HellaSwag with family fixed effects.
- **Inference:**
  - bootstrap over LLMs;
  - a permutation test with capability permuted within family (10,000 permutations).

**Also reported:**
- the pooled slope;
- the between-family slope (family means);
- leave-one-family-out;
- without BLOOMZ;
- a mixed model y ~ cap × cond + (1 + cond | LLM) + (1 + cond | ViT).

**Capability claim:** made only if β_w's 95% CI excludes 0 on both datasets.

**No slope-vs-slope inference:** the interaction is tested directly. Separate intervals for intact and shuffled slopes are never compared.

## 9. Pre-stated readouts and decision rules

| ID | Readout | Rule |
|---|---|---|
| R1 | regime dependence | per regime, paired (intact − `glove`) and (intact − `domain300`) at k = 10, per core LLM × DINOv2-g |
| R1-DOCCI | generalisation beyond generated captions | holds if (intact − `domain300`) has its 95% CI inside ±0.02 for ≥ 8/10 LLMs on DINOv2-g and for ≥ 3/4 vision-only models (median LLM) |
| R2 | contextual reading without order | (`shuf` − `emb`) and (`shuf` − `glove`) per LLM and regime |
| R3 | order increment | (`intact` − `shuf`) per LLM and regime; along the truncation ladder |
| R4 | depth | per-layer paired (`intact` − `shuf`) profiles. **Consistent** if the first layer whose CI excludes 0 agrees within 0.3 relative depth for at least half the LLMs; otherwise appendix only |

**Gates on 2026-12-22:**
- **G-comp** = H1 holds;
- **G-cap** = the capability claim holds.

## 10. Stop conditions

| Condition | Action |
|---|---|
| WIT-orig lexical ties at the 10th neighbour above 10% | report lexical mutual kNN as the mean over 20 tie seeds |
| P3 gates G1/G2 fail | compositionality is appendix-only |
| H1 fails | report the null; drop RQ4 from the thesis |
| R4 inconsistent | depth is appendix-only |
| G-cap fails | capability-free claim only |

## Changelog

- **2026-12-10, before any E1 data (scope, decided by the PI).**
  - **Caption regimes:** WIT original, WIT Gemini full, COCO caption 1 and DOCCI full only. The truncation ladders (`g1`, `g3`, `d1`, `d3`) are deferred, so R3 is read on full captions only.
  - **Extended capability panel (§2, E2):** Pythia and OLMo-2 are removed. The panel is exp-031's 15 LLMs plus Qwen2.5-0.5B, Qwen2.5-3B, Llama-3.2-1B and Gemma-2-2B.
  - **Permutations:** both measures keep 200. The CKA permutations reindex centred Gram matrices (as `layer_calibration` did in exp-016), in float32 chunks summed in float64. This was checked at n = 10,240 to 6e-8 against float64 CKA.
  - **Robustness protocol (§5.2):** the development sets are scored against DINOv2-g only, the primary vision model.
- **2026-12-11, before any E1 scores (decided by the PI): no word vectors fitted on captions.**
  - **Dropped rung:** `domain300` is removed.
  - **R1:** reads (intact − `glove`) and (intact − `wiki300`).
  - **R1-DOCCI:** its equivalence rule is now read against `glove`, the primary static rung: (intact − `glove`) with its 95% CI inside ±0.02 for at least 8/10 LLMs on DINOv2-g and at least 3/4 vision-only models. This is a stronger test than the one it replaces, since general-text vectors have no caption-specific co-occurrence.
- **2026-12-11, after the E1 scores (decided by the PI): R3 reads calibrated peaks, not a common cell.**
  - **Change:** intact − shuf is the difference of the two conditions' calibrated peaks. Each condition's peak is the max over its own layer grid, minus the mean of its own null of the max.
  - **Uncertainty:** the paired image bootstrap uses the per-image overlaps at each condition's max cell. CKA uses the jackknife at those cells.
  - **Reason:** the question is how high null-calibrated alignment can go with and without word order. The common cell c* is neither condition's peak when the two peak at different layers, as shuffled text does at shallow layers on COCO. Peaks are also the estimand of R1, R2, PRH and E2 (exp-031), so every contrast in the paper is now read the same way. Pairing does not need a shared cell, because the images are the same. Selection bias is small at n = 10,240: one cell's bootstrap SE is about 0.001 for k = 10.
  - **What stays:** the frozen c* readout is reported as a sensitivity. On the E1 data it agrees with the peak readout within 0.001 across LLMs in every regime. The largest per-LLM gaps are BLOOMZ-1b7 on WIT Gemini (0.026 by peaks vs 0.010 at c*) and OpenLLaMA-3B on COCO (0.012 vs 0.000). R4's depth profiles stay at c*'s vision layer.
- **2026-12-11, after the E1 and E2 scores, before any score of the rungs below (decided by the PI): no text baseline sees the evaluation captions.**
  - **Reason:** the frozen `tfidf`, `glove` and `wiki300` take their IDF from the evaluation captions, so they know the word distribution of the whole set. An LLM reads one caption at a time with fixed weights. Comparing the two is not a fair test of what the LLM adds. `domain300` was dropped for the same reason.
  - **Ladder.** Each rung knows one more thing about a caption, and every weight is fixed before the evaluation captions are seen:

    | Rung | Knows | Definition |
    |---|---|---|
    | `counts` | which words | raw word counts, sklearn default tokens, lowercase, l2 rows |
    | `tfidf_wt` | + which words are informative | sublinear TF x smoothed IDF from WikiText-103 (raw, train; one paragraph over 50 characters = one document), l2 rows. A word absent from WikiText gets the largest IDF. |
    | `glove_wt` (primary static), `wiki300_wt`, `web300_wt` | + which words are alike | mean of word vectors weighted by count x WikiText IDF: GloVe 6B-300d; PPMI-SVD on Wikipedia and on C4 (exp-029, 10x), d = 300 |
    | `emb` | the LLM's own word vectors | unchanged |
    | `shuf` | + the LLM's reading of the words, without their order | unchanged |
    | `intact` | + word order | unchanged |

  - **Sensitivity rungs** (all reported, none selected): `bow` (binary, unchanged), `tfidf_wt_raw` (raw TF x WikiText IDF), `glove_mean` (GloVe mean without weights, the LLMs' own pooling).
  - **Removed from the paper:** `tfidf`, `tfidf_raw`, `tfidf_stop`, `ngram12`, `glove` and `wiki300` with evaluation-caption IDF. Their stored scores stay.
  - **Readouts:** R1 is intact - `tfidf_wt` and intact - `glove_wt`. R1-DOCCI's equivalence rule is read against `glove_wt`. R2 is shuf - `emb` and shuf - `glove_wt`. R3 and section 8 are unchanged.
  - **Reporting:** levels and paired contrasts only. No shares, ratios or differences of differences of alignment (plan section 3: the scores are not additive). The exploratory share and regime-gain readouts of `exp-036/lexical.py` are withdrawn.
  - **Robustness:** the fixed readout of section 5.2 (LLM relative depth 0.75, last stored vision layer), applied to every headline contrast. A claim is robust if its sign is unchanged.
  - **E2:** the same rungs are scored against PRH's 17 vision models on WIT-1024 and COCO-1024 as reference levels. They do not depend on the LLM, so they leave every capability slope unchanged.
- **2026-12-10, E3 deferred.** Rule-built P3 failed gate G1 (116 of 568 swap_exact images; 171 on swap). E3 is paused until the other experiments are done; no image was scored.
- **2026-12-15, after the E1 scores, before any score of the rungs below (decided by the PI): one lexical ladder, no weight from the evaluation captions anywhere.** Experiment exp-043, plan in `plan-lexical-ladder-2026-12-15.md`.
  - **Order:** word counts, TF-IDF, word vectors unweighted, word vectors weighted, random word vectors, LLM on shuffled words, LLM on intact captions. The order is by what the reader uses, not by score.
  - **Added word vectors** (unweighted and WikiText-weighted): GloVe 2024 (Dolma, 300-d) and fastText (Common Crawl, 300-d). A cased vocabulary is lowercased, first (most frequent) entry kept. GloVe 2014 stays primary whatever they score.
  - **Added control:** one Gaussian 300-d vector per word, pooled exactly as GloVe, 5 seeds (also 4,096-d, 1 seed).
  - **Untrained LLMs are not run.** The paper shows that their embedding layer is a random projection of token counts, and cites the exp-018/exp-022 Pythia measurement for deeper layers.
  - **Word-pair table removed** (`ngram12`). The word-pair reader in the per-image swap test of exp-033 is recomputed with WikiText document frequencies for words and pairs.
  - **Nouns and word classes** (exp-026, exp-024) are recomputed with WikiText weights on whole words, all 7 vision layers. The LLM scores of exp-026 use no word weights and are kept.
  - **Word-class control:** as many random words as the class has in each caption (exp-026's rule, 5 seeds). exp-024 drew random word types of similar caption frequency, which left fewer words for frequent classes and did not match the number per caption.
- **2026-12-15, after all E1, E2 and exp-043 scores (decided by the PI): the main text weights no words.** Main baselines are `counts` and `glove_mean`; `tfidf_wt`, all `_wt` rungs and the random vectors move to an appendix. Reason: LLM states are averaged without word weights, so weighted baselines have something the LLMs' pooling lacks. **Seen before deciding:** the choice favours the LLMs on COCO, where `glove_wt` is ahead of 9 of 10 LLMs and `glove_mean` behind all 10. The paper says so in the main text, the limitations and the protocol appendix. Both versions are reported in full.
- **2026-12-15, before any score of it: mutual k-NN against the neighbourhood size (exp-044).** Intact captions, ten LLMs, `counts`, `glove_mean`, `fasttext_mean`, and the weighted `tfidf_wt`, `glove_wt`, `fasttext_wt`; all five vision models.
  - **k/n** = 0.1, 0.2, 0.5, 1, 2, 5 and 10%, so that sets of different size are comparable; also k = 10 and 100, which must reproduce E1 to 0.004.
  - **Score:** best layer pair minus the mean of 20 permuted maxima for DINOv2, minus k/(n-1) for the other vision models.
  - **Readout:** per set, each reader's curve, and LLM minus GloVe at each k/n (mean over ten LLMs and the four vision models trained without captions, bootstrap over LLMs, number of LLMs ahead). Scores at different k/n have different chance levels and ceilings, so we compare readers at the same k/n, not one reader's level across k.
  - **Known beforehand:** k = 10 and 100 (k/n about 0.1 and 1%; 0.2 and 2% on COCO): LLMs lead `glove_mean` on every set, by more at k = 100. Open: whether the lead holds or grows up to 10%.
- **2026-12-15, after all scores: intervals and tests (exp-045), replacing section 7 for the contrasts of LLMs with other readers.**
  - **Why:** the tables so far resample the ten LLMs only. That leaves out the error from the choice of images, treats two LLMs of a family as independent, and a percentile bootstrap over ten units is too narrow.
  - **Interval:** estimate +/- t(.975, 4 df) x sqrt((1.5 x SE_image)^2 + SE_family^2). SE_family: standard error of the five family means (two LLMs each). SE_image: from stored per-image overlaps at each reader's best layers, averaged over LLMs and vision models before taking the SD over images, so shared images stay paired.
  - **Factor 1.5:** stored overlaps ignore that an image is also a neighbour of others. In simulations the true error was up to about 1.45 times larger.
  - **Families only:** CKA, the fixed layer pair and the k/n curves, which have no stored per-image scores.
  - **Primary tests (12):** intact minus `counts`, minus `glove_mean`, minus shuffled, on four caption sets, mutual k-NN at k = 10; two-sided t tests with 4 df, Holm. All other contrasts are secondary and not corrected.
  - **Word-disjoint captions:** the change of the lead over `glove_mean` from all captions to word-disjoint ones, per set, and the difference of that change between COCO and Wikipedia. Reported: the mean over the four vision models trained without captions, as for the leads already in the paper; DINOv2 alone is the check. (This line first had the two the other way round, by mistake. Both were computed at once and agree.)
  - **SugarCrepe++:** its image bootstrap never lets copies of an image be neighbours and stays. New: an interval for the mean of the five LLMs (one per family), t with 4 df, image SE = mean of the five LLMs' SEs (an upper bound). The matched-displacement test resamples stored overlaps, so its interval is also given widened by 1.5.
  - **Unchanged:** capability slopes, five describers. The yardstick stays descriptive.
  - **Seen before fixing this:** a pilot of the same intervals for the mutual k-NN contrasts; all 12 primary ones excluded 0. The word-disjoint and SugarCrepe++ intervals had not been computed.
- **2026-12-16: the main contrast table shows every common word-level reader, and Holm covers all of it.** Decided by the PI. Rows: `counts`, `tfidf_wt`, `glove_mean`, `glove_wt`, `fasttext_mean`, `fasttext_wt`, shuffled; four caption sets; 28 tests instead of the 12 primary ones of exp-045. This replaces both the "main text weights no words" rule for this table and the primary/secondary split. The paper no longer describes this protocol or its changes; the record stays here.
- **2026-12-16: one scoring rule, medians for word vectors, unimodal alignment (exp-046).** Decided by the PI.
  - **Layers:** calibrated alignment at each pair's own best layers in every analysis. This drops the fixed-depth robustness check of section 5.2 from the paper (there the LLMs' lead over GloVe on COCO was only +.003) and replaces the one shared layer pair per LLM in the five-caption comparison. Exception: SugarCrepe++ keeps one layer pair for all versions of a caption.
  - **Word vectors:** figures and main contrasts use the median of five sets; GloVe 2014 is no longer primary. Intervals for medians cover LLM families only and are not tested.
  - **Added:** unimodal alignment (LLM-LLM, vision-vision) next to cross-modal alignment.
  - **Capability:** slopes on calibrated alignment of intact captions, four benchmarks, all caption sets; the intact-minus-shuffled trend leaves the paper.
- **2026-12-19, before any score: partial alignment, pilot on COCO caption 1 (exp-048).** Run at the PI's request.
  - **Question:** how much of an LLM's alignment with a vision model is left once a word-level representation Z of the same caption is accounted for.
  - **Score:** the partial correlation of LLM and vision model given Z, from the three pairwise scores: (r_xy - r_xz r_yz) / sqrt((1 - r_xz^2)(1 - r_yz^2)). Linear CKA enters as it is (the cosine of centred Grams); mutual 10-NN as the correlation of k-NN adjacencies, (m - k/(n-1)) / (1 - k/(n-1)). Calibrated as everywhere: maximum over the LLM's layers and the 7 vision layers, minus the mean of the same maximum over 200 re-pairings of images with captions (Z stays with its caption).
  - **Controls:** counts, `tfidf_wt`, `glove_mean`, `glove_wt`, `fasttext_mean`, `fasttext_wt` (main); the other six word-level representations of exp-046 reported.
  - **Floor:** a positive partial score does not by itself show agreement beyond words. On exp-030's toy, with a text model that knows only words and TF-IDF as control, partial mutual k-NN kept .051 of .112 and deconfounded CKA (Cui et al. 2022) .044; partial CKA read -.006, but .090 with the model's own shuffles as control. So each other word-level representation takes the LLM's place, given the same Z.
  - **Readout:** LLM mean (ten LLMs, four vision models trained without captions) minus the floor maximum; interval t(4) x SE of the five family means, floor held fixed; two-sided tests, Holm over 6 controls x 2 measures. Floor median and CLIP reported.
  - **Seen before fixing this:** a preview from exp-046's stored pair scores (each pair at its own best layers, so not this score): mean partial mutual k-NN of the LLMs .049 to .067 over the six controls, against word-level medians .034 to .072.
  - **Not decided here:** the four caption sets need new forward passes; whether to run them is the PI's call after the pilot. COCO is the set where LLMs lead word-level representations least. Deconfounded CKA is not scored.
- **2026-12-19, before any score: which caption pairs carry the LLMs' lead over word counts (exp-050), COCO caption 1.** Run at the PI's request. Partial scores (exp-048) say how much agreement is left once words are accounted for, not what it is.
  - **Accounting:** a pair (i, j) of a representation is caption j among caption i's 10 nearest captions. It is confirmed when image j is among image i's 10 nearest images. Mutual 10-NN = confirmed pairs / 10n, so intact - counts = (confirmed pairs only the LLM has - confirmed pairs only counts has) / 10n, exactly. Each representation is read at its own best text layer (E1, exp-043). Each vision model is read at one layer, where counts peaks; all ten intact LLMs and their embedding layers peak there too.
  - **Representations:** counts, `tfidf_wt`, `glove_mean`, `glove_wt`, `fasttext_mean` and `fasttext_wt`. Per LLM: intact captions, the embedding layer (E), and shuffled captions (S, E1's five seeds; a pair counts as the share of seeds that have it). LLM features are re-extracted with E1's code, because the shuffled ones were never stored. The lists must reproduce E1's and exp-043's per-image overlaps: mean within 0.001 for vision and word-level, 0.005 for LLMs.
  - **Pair classes**, from counts' own tokens: the two captions share a content word (not in sklearn's English stop list); share only a content stem (Porter); share only function words; share no word.
  - **Readouts** (ten LLMs, four vision models trained without captions; t(4) over families; CLIP apart; no tests):
    1. intact - counts, split over the four classes;
    2. each representation's share of pairs per class, and the share of those the images confirm;
    3. the confirmed pairs the LLM gains over counts, by the first rung that also has them: `tfidf_wt`, `fasttext_wt`, E, S, else intact only (word order);
    4. intact vs shuffled: the pairs reading in order adds and removes, the share confirmed, and how often both captions start with the same content word. The guess, set now: order tells the LLM which noun a caption is about, so added pairs share the first content word more often than removed ones;
    5. the caption pairs most often confirmed and order-only across the 40 cells, listed as they come.
    1 and 3 are repeated on two halves with disjoint LLMs and vision models.
  - **Rung for word meaning:** `fasttext_wt`, the strongest word-level representation on COCO, so that word order is credited only with what word vectors cannot reach. The other word vectors appear in readout 2.
  - **Seen before fixing this:** E1's per-image overlaps split by the share of function words in the caption. The LLMs' lead over counts grows from +.021 in the lowest quarter to +.045 in the highest and follows `tfidf_wt` - counts.
  - **Known limit:** S is read at its own best layer, which on COCO is shallow (layers 0-3 for 7 of 10 LLMs). So intact vs shuffled also differs in depth, as in E1.
- **2026-12-19, before any score: local geometry of caption edits, pilot A0 on SugarCrepe++ (exp-051).** Run at the PI's request; plan in `plan-edit-geometry-2026-12-19.md` (option A0). Adapted from metric similarity analysis (Cayco-Gajic & Pellegrino, arXiv 2603.28764).
  - **Question:** for the same edits of the same caption, how do LLMs and word-level representations differ in the relative distance they give to each edit?
  - **Edits of each item's original caption P1:** the false caption N, the expert paraphrase P2, P1 without the edited words D (replace sets only), and the other four people's captions of the image O1-O4. All 4,757 items.
  - **Local metric:** per item and representation, displacements d_k = phi(edit_k) - phi(P1) and G = D D^T. Features exactly as exp-047: LLM hidden states, mean over tokens, exp-047's clamp value, l2 rows; counts, `tfidf_wt` and five sets of word vectors, unweighted and weighted. LLM layer: exp-047's best layer with DINOv2 at k = 10 (main); the embedding layer and every layer (depth).
  - **R1, relative distances (log2 of distance ratios, per item):** NP = N against P2 (how much farther the false caption lies than a true paraphrase); NO = N against O (O: root mean square of the four distances); PO = P2 against O; DN = D against N (replace sets). Also each representation's profile (log2 distance minus its mean over the item's edits) and the absolute distances.
  - **Primary tests (Holm, 6):** NP of the LLMs minus NP of counts, and minus NP of `tfidf_wt`, in each of the three replace categories. Ten LLMs, exp-045's interval (t(4) over families, image error x 1.5), items of an image averaged first. Word vectors: median of the five sets, interval over families only, not tested. Guess, set now: LLMs put the false caption farther, relative to the paraphrase, than counts do in all three categories; no direction is predicted against TF-IDF.
  - **Swap sets:** word-level representations give the false caption distance 0 (same words), so NP is reported for LLMs alone, not compared.
  - **R2, spectral ratio (MSA):** per item and pair of representations, the generalized eigenvalues of G_A v = lambda G_B v over the edits both have with non-zero distance (replace sets 7; swap sets without N when a word-level representation is involved). d = 1 - sqrt(lambda_min / lambda_max), averaged over items (images first). An item enters only where both G have smallest eigenvalue above 1e-9 times the largest; exclusions are counted. Reported: d between each LLM and each word-level representation; references: same-family LLM pairs, different-family pairs, pairs of word-vector sets, each LLM against its embedding layer; an MDS map; the mean loading of each edit on the eigenvectors of lambda_max and lambda_min. Descriptive, no tests.
  - **Checks:** one-word edits; items whose edit changes only the expected word class; LLM dimensions standardised over the pool's five captions before l2; NP over all layers.
  - **Reproduction:** at exp-047's best cells, the per-item DINOv2 overlaps of P1, N, D, O and P2 from these features must match exp-047's means within 0.001 (word-level) and 0.005 (LLMs, bf16 on another GPU); otherwise the job stops.
  - **Not decided here:** A1 (rule-made edits), A2 (natural differences with vision) and A3 wait for this pilot.
- **2026-12-22, before any score: noun-disjoint candidates replace first sentences on the long caption sets (exp-052).** At the PI's request. Two long descriptions almost always share a content word, so the word-disjoint score is impossible there. Rule: no shared common or proper noun (spaCy lemmas), ignoring nouns in at least 20% of a set's captions; 10% and, on DOCCI, no exemption are reported. An item counts at k with at least 10 k candidates. The word-level representations are also scored without function words. Rules, candidate counts and results: `exp-052-word-disjoint/README.md`.
- **2026-12-23, before any score: a continuous limit on lexical overlap replaces the noun rule on the long caption sets (exp-055).** Decided by the PI: no cut-off on noun frequency. Candidates are captions with IDF-weighted Jaccard overlap of content lemmas at most tau, for eight tau per set; each caption draws 1,000 of them, so the size of the pool does not change with tau. Coverage and the same captions without restriction are reported at every tau. Short sets: tau = 0. Rules and readouts: `exp-055-overlap-frontier/README.md`.

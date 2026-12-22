# exp-033: does the LLMs' order-dependent alignment track meaning or form? SugarCrepe++ through the representation ladder (COCO)

**Status:** stage 1 done 2026-11-29 (2 LLMs) · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-033-meaning-reorder/`, local copy in `results/exp-033-meaning-reorder/`

## Question

LLMs align with vision models beyond the bag of words, and part of that needs word order (Findings 2-3; exp-032 Part B). Does that part reflect **meaningful semantic distinctions**, or only **sensitivity to the form of natural language**? And which rung of the representation ladder supplies it?

SugarCrepe++ (COCO val2017) gives, for each image, three human-checked captions:

| Code | Caption | Meaning vs P1 | Form vs P1 |
|---|---|---|---|
| P1 | original COCO caption | same | same |
| P2 | paraphrase (Mistral-7B-Instruct, corrected by two experts) | same | different words and construction |
| N | SugarCrepe hard negative, fluent and plausibility-filtered | **different** | swap subsets: same words, rearranged; replace subsets: one phrase replaced |
| S | P1 with its words shuffled (seed 0, `geoprh.word_shuffle`) | none | destroyed, same words |

Each condition is compared with P1 on the same images. A representation that tracks meaning keeps its alignment under P2 and loses it under N. A representation that tracks form loses it under P2 and S.

**The ladder gives built-in controls.** On the swap subsets, N has exactly P1's words, so TF-IDF and static word vectors are identical for N and P1 by construction. Any change in an LLM's alignment under N is then contextual, not lexical.

## Data

- **Source:** [`Aman-J/SugarCrepe_pp`](https://huggingface.co/datasets/Aman-J/SugarCrepe_pp), CC BY 4.0; copy in `data/external/sugarcrepe_pp/` (gitignored).
- **Images:** COCO val2017 files named in the items, fetched from `images.cocodataset.org` (about 2.3k unique images).
- **Comparison sets** (one item per image: the first by id; each set scored on its own images):

| set | subsets | images (n) | N changes |
|---|---|---|---|
| **swap_exact** (primary) | swap items whose N has exactly P1's content words | 568 | binding only; the lexical rungs are blind by construction (TF-IDF cosine(N, P1) = 1.0000) |
| swap | swap_att + swap_obj | 777 | binding; in 27% swapping number words also changes inflection ("two plates and a glass" becomes "a plate and two glasses") |
| replace_rel | replace_rel | 777 | the relation (one phrase) |
| replace_att | replace_att | 524 | one attribute word |
| replace_obj | replace_obj | 823 | one object word |

  swap_obj alone (224 images) is too small to report separately.

## Representations (the ladder)

| Rung | What it knows | Expected under swap N |
|---|---|---|
| TF-IDF, words | which words occur | identical to P1 (check) |
| TF-IDF, 1-2-grams | adjacent word pairs | changes ("purple laptop" becomes "orange laptop"): local order without context |
| Static word vectors (GloVe 6B; exp-029's Wikipedia-10x vectors if on the volume) | word similarity | identical to P1 (check) |
| LLMs: OpenLLaMA-7B, BLOOMZ-7b1 (the paper's pair) | context | open question |

- Preprocessing as in Finding 1 and exp-029.
- LLM features: PRH's recipe (mean over all tokens, BOS included), every hidden layer.
- **Vision:** DINOv2 and CLIP, the same models and layer spec as on WIT (7 stored layers).

## Measures and layers

- Calibrated scores (score minus the exact null): mutual kNN at k = 10 and k = 100, and linear CKA.
- **One (text layer, ViT layer) cell per representation, ViT and measure,** chosen on the **mean over the four conditions** and applied to all of them. Choosing on P1 alone would favour P1 in every P1 - X contrast. The selection is symmetric, so no condition gets its own.
- **Uncertainty:** paired bootstrap over images (1000 resamples with replacement, alignment recomputed; copies of an image are never each other's neighbours). It gives the SE of P1 - P2, P1 - N, P1 - S and P2 - N, and the CI is estimate ± 1.96 SE. Percentile intervals are not used: duplicated images bias Gram-based scores (CKA) in the resamples, and in the smoke test they sometimes missed the estimate.
- **Lexical features:** one vocabulary shared by all conditions (the union of each condition's own vocabulary; n-grams in at least 2 of that condition's captions, as exp-032), so columns line up; idf from each condition's own captions.
- **Covariate:** how far each condition moves the representation's own caption geometry, as the share of 10-NN captions kept relative to P1 (the text-only check below). It is reported next to each alignment change.

## Readouts, fixed before the run

1. **Intact ladder on COCO** (P1): does Finding 1's ordering (words < static vectors < LLMs) hold on short human captions of a second dataset?
2. **Sensitivity to meaning, swap_exact set:** P1 - N per rung. TF-IDF words and static vectors must give exactly 0 (a pipeline check). Bigrams show how much local order alone catches. An LLM CI above 0 is a contextual contribution to aligning with what the image shows.
3. **Sensitivity to form:** P1 - P2 and P1 - S per rung.
4. **Meaning vs form, the conservative reading:** in the text-only check, P2 moves the LLMs' caption geometry more than N does. If alignment under N is nevertheless below alignment under P2, the N effect cannot be a surface effect; that is the strong result. If N is at or above P2, meaning-sensitivity is not shown (ambiguous, not negative).
5. **Replace sets:** the same readouts. Here N also changes the words, so lexical rungs react too, and the question becomes whether LLMs react more than words to a one-word change of meaning.

## Checks

- swap_exact: the TF-IDF word features of N equal those of P1 (logged as mean cosine; 1.0000 locally). The share of items whose N keeps P1's content words is logged per set: swap_exact 1.000, swap 0.731, replace_rel 0.272, replace_att 0.029, replace_obj 0.001.
- The ViT features of COCO images use exp-016's extraction path (unit test on a few images vs a direct timm forward).
- The word shuffle keeps each caption's multiset of words (exp-032 B test).

## Run

1. **Local:** item selection, lexical rungs prepared; the text-only geometry check for all conditions (done for proxies; repeated for the two 7B LLMs on the pod).
2. **One GPU pod (RTX PRO 4500, $0.72/h):** fetch the COCO images, extract ViT features, extract LLM features for 4 conditions x 4 sets, and score every rung. Estimated under 1.5 h, about $1.
3. **Local:** analysis (`analyze.py`), the readouts above.

## Results (2026-11-29)

**Run:**
- Pod RTX PRO 4500, 10:36-11:11 UTC, about $0.42; self-terminated (404 verified). The first launch ran out of memory in the ViT stage at batch 32 and was relaunched at batch 8.
- 150 records (5 sets x 5 rungs x 2 ViTs x 3 measures), md5 matches the volume. The bootstrap reproduced the scorer's value in every cell.
- Tables: `results/exp-033-meaning-reorder/summary.md`.
- **Checks:** on swap_exact, N's TF-IDF and GloVe features equal P1's (mean cosine 1.0000), so the lexical rungs give P1 - N = 0.000 exactly.

**swap_exact (n = 568), mutual 10-NN, calibrated.** DINOv2 / CLIP. CIs are ± 1.96 bootstrap SE, and * means the CI excludes 0. `kept` is the share of 10-NN captions kept vs P1 in the rung's own space.

| rung | P1 | P1 - N (meaning changed, same words) | P1 - P2 (meaning kept, form changed) | P1 - S (shuffled) | kept P2 / N / S |
|---|---|---|---|---|---|
| TF-IDF words | .261 / .263 | .000 / .000 | +.009 / +.011 | .000 / .000 | .71 / 1.00 / 1.00 |
| TF-IDF 1-2-grams | .241 / .250 | −.012* / −.007 | .000 / +.014 | −.008 / −.003 | .64 / .83 / .79 |
| GloVe | .272 / .275 | .000 / .000 | +.010 / +.009 | .000 / .000 | .72 / 1.00 / 1.00 |
| OpenLLaMA-7B | .298 / .303 | **+.021* / +.023*** | +.042* / +.045* | +.056* / +.065* | .42 / .63 / .34 |
| BLOOMZ-7b1 | .300 / .308 | **+.019* / +.024*** | +.036* / +.036* | +.035* / +.040* | .46 / .66 / .39 |

CKA gives the same pattern: LLM P1 - N +.013 to +.016*, P1 - P2 +.029 to +.045*, and P2 - N negative (−.014 to −.029*).

**Readings:**
1. **The ladder holds on COCO** (readout 1). On P1, words (.261) < GloVe (.272) < LLMs (.298-.308) at k = 10. In CKA: .25 < .42 < .50. Bigrams sit at or below words, as on WIT.
2. **LLMs register the rebinding, and the lexical rungs cannot** (readout 2). With the same words, rebinding attributes or roles lowers both LLMs' alignment by about 0.02, in both ViTs and on both measures. TF-IDF and GloVe are exactly blind to it, and bigrams (local order without context) do not drop either. This is a contextual contribution.
3. **A meaning-preserving paraphrase costs the LLMs more than the meaning change does** (readout 4). P1 - P2 is about 0.04, against 0.02 for P1 - N, and P2 - N is negative in every LLM x ViT x measure cell (significant in CKA). By the rule fixed beforehand (N at or above P2), meaning-sensitivity is **not shown**: the result is ambiguous, not negative.
4. **The drops follow how far each condition moves the LLM's own caption geometry, whether or not the meaning changes.** Neighbours kept: S .34-.39, P2 .42-.46, N .63-.66; alignment drops in the same order (S ≥ P2 > N). The data fit "LLM-vision alignment is sensitive to the form of the text, in proportion to how much the caption representation moves". Nothing in them requires an extra penalty for a false description of the image.
5. **Replace sets** (readout 5):
   - **Object replaced:** every rung drops by about 0.08-0.09 at k = 10, the LLMs no more than TF-IDF. That meaning change is carried by the word itself.
   - **Attribute replaced:** the LLMs drop 0.015-0.019*, the lexical rungs 0.010-0.015 (mostly n.s.).
   - **Relation replaced:** no rung drops clearly at k = 10 (LLMs +0.003 to +0.006, n.s.). In CKA all rungs drop by about 0.01.

**Layer selection does not matter here (2026-11-29).** Picking each condition's own best (text layer, ViT layer) cell, PRH's convention, instead of the shared cell gives the same cell for P1, P2 and N in almost every case. Contrasts move by at most 0.003, on every set. Only S sometimes peaks elsewhere (e.g. BLOOMZ layer 4 on replace_obj, DINOv2). exp-032 B found the same (at most 0.008).

### Audit of the surprising P2 < N result (2026-11-29, local, saved features)

1. **The computation is correct.**
   - Every condition's own captions are tokenized, pooled (mean over all tokens, BOS included; PRH clamp computed per condition) and scored against the same image features.
   - A plain argsort mutual-10-NN recomputation from the saved features reproduces the pipeline to 3 decimals for both LLMs, both ViTs and all four conditions.
   - So does TF-IDF refitted separately per condition, without the shared vocabulary.
2. **Same direction for TF-IDF and LLMs.** P1 > P2 in every set for TF-IDF and for the LLMs, but the LLM drop is 3-5x larger (swap_exact k = 10: TF-IDF +.009/+.011, LLMs +.036 to +.045). Under N, TF-IDF is 0 on swap_exact by construction. On replace_obj both drop by about .09.
3. **Length is not the cause.** P2 captions are longer (13.6 vs 11.8 words), but LLM caption neighbourhoods are barely organised by length: the share of 10-NN within ±1 word is .37 vs .34 random for P1, and .30 vs .27 for P2.
4. **Mistral boilerplate is most of the cause.**
   - **Frequency:** "positioned" appears in 31% of P2 captions and 0% of P1; "is" in 64% vs 16%. P2 captions with a style word (positioned / situated / adjacent / located; 37% of swap_exact) have 65-69% of their LLM 10-NN also containing one.
   - **Size of the loss:** those captions lose much more alignment (OpenLLaMA +.057 vs +.032 without).
   - **Without them:** on the 358 swap_exact images whose P2 has no style word, P1 - P2 halves to +.022/+.027 (k = 10, DINOv2), close to P1 - N (+.015/+.016). TF-IDF there: P1 - P2 +.006, P1 - N .000.
   - **So** "the paraphrase aligns less than the negative" mostly reflects a shared generator style that clusters P2 captions in LLM space, not a property of meaning-preserving rewrites.

### Per-item test: a meaning penalty beyond displacement (`peritem.py`)

**Why.** The aggregate result could not separate a meaning effect from a form effect, because N moves the LLMs' caption neighbourhoods less than P2 does. Mutual kNN is a mean over images of m_i, the share of image i's 10-NN that its caption shares. So each image has:
- a **loss** D_i = m_i(P1) - m_i(C);
- a **displacement** d_i, the share of its caption's 10-NN replaced relative to P1, in the LLM's own space.

The **penalty** compares N items with P2 items in exactly the same bins and averages the difference in loss. It is positive if a false description loses more than a meaning-preserving rewrite that moves the caption as far. 95% bootstrap CI over images, 1000 resamples.

- **Run:** the features at the chosen layers came from a second pod run: 11:23-11:50 UTC, about $0.30, deleted (204), 10 files whose md5 matches the pod. They are local only, under `results/.../feats` (gitignored).
- **Check:** mean per-item losses reproduce the alignment contrasts within 0.0006.
- **This test was designed after the aggregate result.** It is a follow-up, not a reading fixed before the run.

**Two matching rules, both written before the per-item data were looked at:**
1. **Displacement only.** On swap_exact the penalty is about 0 (−0.006 to +0.001).
2. **Displacement and the image's P1 score m_i(P1).** The penalty is +0.019 to +0.024 and significant in all 4 LLM x ViT cells.

**Why they differ, and why rule 2 is the right one.**
- Displacement correlates with P1 score: r = −0.31 to −0.43, because well-aligned images have stable neighbourhoods.
- P2 moves most captions far, so the P2 items with small d are the very well-aligned images. At equal d they start 0.04-0.16 higher than the N items, which gives them more to lose.
- Rule 1 therefore compares unlike images and biases the penalty towards 0. m_i(P1) is set before any change is made, so it is a legitimate covariate.

**Placebo.** The TF-IDF 1-2-gram rung also changes under a swap (local word pairs) but has no context or meaning. Under rule 2 its swap_exact penalty is −0.010 and −0.005 (CIs include 0): the method does not invent a positive penalty.

| set | rule 2 penalty: OpenLLaMA dino / clip | BLOOMZ dino / clip | 1-2-gram placebo dino / clip |
|---|---|---|---|
| **swap_exact** | **+.024* / +.019*** | **+.024* / +.021*** | −.010 / −.005 |
| swap | +.018* / +.001 | +.011* / +.007 | −.009* / −.014* |
| replace_rel | +.011 / +.021* | +.004 / +.010 | +.008* / +.007 |
| replace_att | +.025* / +.010 | +.014* / +.007 | +.010 / +.013* |
| replace_obj | +.065* / +.072* | +.059* / +.063* | +.066* / +.058* |

**Readings:**
1. **When the same words are rebound (swap_exact), both LLMs lose about 0.02 more alignment than a meaning-preserving rewrite that moves the caption as far, from the same starting alignment.** This holds in all four LLM x ViT cells. Neither the bag-of-words rungs (exactly blind) nor the bigram placebo show it. The LLMs' order-dependent alignment carries a meaning-specific part, on top of a larger sensitivity to form. P2 still costs about 0.04 in total, mostly through displacement.
2. **replace_obj is a positive control.** A replaced object word gives a large penalty (0.06-0.07) in every rung, the placebo included, because the mismatch is carried by the word itself.
3. **Attribute and relation replacements:** LLM penalties are mixed (3 of 8 cells significant), and the lexical placebo shows a similar size (+0.007 to +0.013), so nothing beyond the lexical change is shown there.
4. **The full swap set is weaker** (2 of 4 cells), because a quarter of its negatives also change inflections.

### Follow-up: fixed lexical ladder, P1-P2 text alignment, shuffle DiD (`clarify.py`, 2026-12-12, local, saved features)

- **Ladder** without anything fitted on the captions (exp-036 `run_fixed` formulas): raw word counts, GloVe weighted by count x WikiText-103 IDF, count-weighted GloVe; then all 5 LLMs at exp-033's cells. LLM values reproduce `bootstrap.jsonl` to 0.0004. Tables: `results/exp-033-meaning-reorder/clarify.md`.
- **swap_exact is not word-identical.** It matched content words after sklearn's stopword list, which includes "not", "is" and "next". 95 of 568 negatives differ in words (15 add "not"), 166 more only in case or punctuation, and 307 have exactly P1's whitespace tokens.
- **Text-text, swap_exact, mutual 10-NN:**
  - Each LLM's P1 vs its own P2: 0.35-0.44.
  - Each LLM's P1 vs its own N: 0.59-0.64.
  - P1 across two LLMs: 0.58-0.69.
  - So a paraphrase moves an LLM's caption neighbourhoods more than switching to another LLM family, and more than the false negative does.
  - GloVe-wt keeps more under paraphrase (0.65) than any LLM.
- **DiD** = (A(P1) - A(N)) - (A(S(P1)) - A(S(N))):
  - S(N) was never extracted. On the 307 exact-token items, S(P1) is a valid draw of S(N), so DiD = A(P1) - A(N) there.
  - Mutual 10-NN: -0.005 to +0.011, none significant.
  - CKA: +0.004 to +0.010, 6 of 10 cells significant.
  - Random 307-image subsets of swap_exact give P1 - N +0.006 to +0.019, so the exact items carry a smaller contrast, not only a smaller n.
  - Bag-of-words rungs: DiD = 0 by construction.
  - The other sets need S(N) LLM features (one GPU pass).

### Check: replace one caption at a time (`one_at_a_time.py`, 2026-12-16, local, saved features; exploratory)

The contrasts above replace all captions of a set at once, so each paraphrase searches its neighbours among paraphrases by the same LLM. Here only caption i is replaced; its neighbours are searched among the other images' P1. Same cells. Mean of five LLMs, mutual 10-NN, DINOv2 / CLIP:

| set | P1 - P2, all | one | P2 - N, all | one | GloVe P1 - P2, all | one |
|---|---|---|---|---|---|---|
| swap_exact | +.044 / +.050 | +.014 / +.015 | -.027 / -.028 | -.003 / -.005 | +.018 / +.020 | +.039 / +.044 |
| swap | +.037 / +.046 | +.007 / +.011 | -.022 / -.025 | +.001 / -.001 | +.020 / +.018 | +.026 / +.036 |
| replace_obj (P1 - N: +.093 / +.089 all, +.078 / +.075 one) | +.018 / +.018 | +.001 / -.003 | +.075 / +.072 | +.077 / +.079 | +.017 / +.015 | +.019 / +.018 |

- **"A paraphrase costs LLMs more than a false caption" does not survive.** The gap is about 0 on both swap sets. Intervals for P2 - N include 0 in both designs; the drop in P1 - P2 excludes 0 on both swap sets and both ViTs.
- **Why:** with P1 and P2 captions pooled, 60% of a paraphrase's neighbours are paraphrases (50% expected; N: 49%).
- **The order against GloVe reverses:** LLMs lose less under paraphrase than unweighted GloVe, not more.
- **Still holds:** a replaced object costs about .08, and a swap costs little (+.010, interval includes 0).
- **Not tested:** other people's captions (features only on the volume), weighted GloVe, word counts, CKA.

## Dataset check: SugarCrepe++ (2026-11-29, text only, local)

**Data** ([HF `Aman-J/SugarCrepe_pp`](https://huggingface.co/datasets/Aman-J/SugarCrepe_pp), CC BY 4.0; copy in `data/external/sugarcrepe_pp/`, gitignored): COCO val2017 images; P1 the original COCO caption, P2 a paraphrase (Mistral-7B-Instruct, corrected by two experts), N SugarCrepe's hard negative.

| subset | items | unique images | N vs P1 |
|---|---|---|---|
| swap_att | 666 | 593 | same words, attributes rebound |
| swap_obj | 245 | 224 | same words, objects or roles swapped |
| replace_rel | 1406 | 777 | relation phrase replaced (sometimes more than one word) |
| replace_att | 788 | 524 | one attribute word replaced |
| replace_obj | 1652 | 823 | one object word replaced |

**Sensitivity test.** One item per image; swap_att and swap_obj pooled (n = 777). Mean-pooled features (BOS included) of bloomz-1b7 and Qwen2.5-1.5B, as proxies for the 7B models, at relative depth 0.8 and at the last layer. For each condition, the readout is the share of a caption's 10 nearest captions that stay the same compared with P1. That neighbourhood structure is what mutual kNN alignment sees.

| condition (swap subsets) | bloomz-1b7 d0.8 / last | Qwen2.5-1.5B d0.8 / last |
|---|---|---|
| N, meaning changed, same words | 0.60 / 0.43 | 0.45 / 0.41 |
| P2, meaning kept, words and construction changed | 0.31 / 0.24 | 0.21 / 0.21 |
| word shuffle of P1 | 0.40 / 0.14 | 0.23 / 0.15 |

replace_rel and replace_obj give the same pattern: N 0.37-0.53, P2 0.20-0.33.

**Verdict:**
1. **The measure can register N.** A swap of two words replaces about half of each caption's 10 nearest neighbours. The alignment score is not blind to these edits, so a null result would not be built into the design.
2. **SugarCrepe++'s P2 is not a usable control.** It moves the caption geometry about twice as far as N, through extra words and a Mistral style ("positioned", "that is purple"). Any image-agnostic surface change adds noise to the caption geometry and lowers alignment. A larger one would make P2 score lower for reasons unrelated to meaning, which would hide a composition effect (N vs P2 biased towards N).
3. **The control must be matched in edit size:** a meaning-preserving rearrangement of the same words, ideally the counterpart of N's edit. "A purple laptop and an orange pen" becomes "an orange pen and a purple laptop" (meaning kept), against N's "an orange laptop and a purple pen" (meaning changed). Its neighbour overlap with P1 should be close to N's; this is checked on text before any images are used.
4. **Everything else fits.**
   - COCO captions are short, human-written, whole-image and relational.
   - N is fluent and plausibility-filtered by construction (SugarCrepe's adversarial refinement against text-only scorers), so the fluency explanation is already controlled between P1 and N.
   - n of about 600-800 per comparison is close to PRH's WIT-1024 scale.
   - Images are COCO val2017 (Flickr licences, research use) and need new ViT features.

## Superseded: Gemini-rel rewrites (2026-11-29)

The first plan took one relational sentence per Gemini caption and rewrote it (`relational.py`, which exp-032 B's prep still uses). The gate failed: a single detail sentence barely aligns with the whole image (mutual 10-NN: intact 0.032, word-shuffled 0.024, words 0.025; gap 0.007 < 0.02). SugarCrepe++ replaced it, with short human whole-image captions and validated rewrites, so no rewriter is needed.

### Gate details

- **Finder output:** 9920 of 10240 Gemini captions have a qualifying sentence (attribute-object 5338, spatial 3821, agent-patient 1539, left/right 177). But 46% are the 6th sentence or later. They describe a detail, often by referring back ("Underneath the jacket, ...", "These segments ..."), and attribute matches include colour lists that are not relations between objects.
- **Alignment of the single sentence (mutual 10-NN, intact's best layer, 2 LLMs x 2 ViTs):**
  - intact 0.032, word-shuffled 0.024, words 0.025;
  - gap 0.005-0.009 per pair, mean 0.007, under the 0.02 the rule requires;
  - CKA: intact 0.307, shuffled 0.275, words 0.122.
- **Reading:** a detail sentence carries little of what aligns with the whole image, so on this set a meaning change has almost nothing to remove. The experiment needs another caption set (next section) before any rewriting.


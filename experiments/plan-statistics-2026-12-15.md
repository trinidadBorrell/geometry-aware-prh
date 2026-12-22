# Plan: statistical inference for the paper (exp-045)

Written 2026-12-15. **Decision (same day): the local version.** The pod run of sections 3 and 5 (half samples with the layers chosen again) is
dropped for now; it stays here as the fallback if a reviewer asks for it ($4.5 to $6.5). What is run instead:

- **Interval:** estimate +/- t(4 df) x sqrt((1.5 x SE_image)^2 + SE_family^2). SE_image: from stored per-image overlaps at the best layers, joint over LLMs, vision
  models and readers. The factor 1.5 covers the shortfall seen in simulation (section 2). SE_family: from five family means.
- **Only over families** where no per-image scores are stored: CKA, the fixed layer pair, the k/N curves.
- **Holm** over the 12 primary contrasts. **Word-disjoint:** an interval on the change of the lead. **Yardstick:** stays descriptive.
- **Given up:** layers are not chosen again per resample; no image error for CKA and the k/N curves; near-duplicate images are not grouped.

Rules as run: `protocol-acl2027.md`, changelog of 2026-12-15 (exp-045). The sections below are the original plan.

## 1. What is wrong now

| Issue | Where | Why a reviewer would object |
|---|---|---|
| Intervals resample only the ten LLMs | Tables 2, 9, 10 and the weighted tables | No error from the choice of images, although the protocol (section 7) promised it |
| The ten LLMs are treated as independent | same | They are five families, two models each. A percentile bootstrap over ten units is also too narrow |
| No interval at all | yardstick (4.3), change of the LLM lead on word-disjoint captions (4.2) | Both carry a claim |
| No correction for many tests | everywhere | Dozens of contrasts |
| "Level with" read from an interval that includes 0 | fastText on COCO, shuffled LLMs vs GloVe on COCO | Absence of evidence is not evidence of equality |

## 2. Which image-level method? (pilot, simulated data with known truth)

Ten runs of the analysis on fresh samples give the true error. "Coverage" is how often a nominal 95% interval contains the true
contrast; it rests on 60 simulated data sets (25 at n = 5,000), so it is rough.

| Method | Estimated / true error of a contrast | Coverage, n = 5,000, k = 10 | Verdict |
|---|---:|---:|---|
| Resample stored per-image overlaps (the protocol's plan) | 0.7 to 0.85 | 92% (88% at k = 100) | slightly too narrow: ignores that each image is also a neighbour of others |
| Resample images with replacement, percentile interval | - | **12%** | **invalid**: a copied image is its own nearest neighbour, so scores shift (.128 to .209) |
| Same, estimate +/- 1.96 SE (as in arXiv 2510.02425, which shows +/- 1 SE) | 1.1 to 1.4 | 100% | usable, conservative |
| Same, copies never count as neighbours (our SugarCrepe++ code) | 1.1 to 1.6 | 100% | usable, more conservative |
| **Leave out a random half, recompute, rescale** | **1.05 to 1.3** | **100%** | **chosen: closest to the truth without falling below it, and no copies** |

With half the images left out, the rescaling factor sqrt(m / (n - m)) is 1, so the SD over random halves is the SE.

arXiv 2510.02425 is fair precedent for recomputing the score on resampled images. It does not cover our case alone: its bars are
+/- 1 SE (about 68%), and we found no mention of copies, of variation across models, or of a named test.

## 3. Proposed inference

**Estimand.** Unchanged: the chance-corrected maximum over layer pairs, averaged over the four vision models trained without captions and
over LLMs. The best layers are chosen again in every half sample, so the uncertainty of the choice is included.

**Image error.** 200 random halves per caption set. The *same* halves for every LLM, vision model and baseline, so paired differences stay paired.

**Model error.** Average each family's two LLMs, then take the SE of the five family means.

**Reported interval.** estimate +/- t(4 df) x sqrt(SE_image^2 + SE_family^2). t(4) = 2.78 instead of 1.96 is the price of five families. It counts some noise twice and so
errs on the wide side. Next to it: the number of LLMs, and of families, for which the contrast holds.

**What it generalises to.** New images from the same source and new LLM families *like these five*. Our families are not a random sample, so the text says this is
an assumption. The four vision models and four caption sets are fixed; we report each vision model and leave-one-vision-model-out, and claim nothing beyond them.

**Primary tests (12).** Intact minus word counts, minus GloVe, minus shuffled, on four caption sets at k = 10. Holm correction. Everything else is secondary, labelled so, and shown with intervals.

**"All ten LLMs, at every size" (k/N curves).** Every single comparison must hold on its own, so no further correction is needed. We state how many have an image-level interval above 0.

**Null results.** Say "no reliable difference" and give the interval. No equivalence margin is chosen after the fact.

**A limit we state openly.** An exact sign test on five families cannot give p < .0625, however large the effect. Inference across families therefore leans on the t distribution.

**Near-duplicate images.** Related images are not independent. Captions with identical text are rare (COCO 71, short Wikipedia 2, others 0), but images have not been checked and
DOCCI contains similar images on purpose. We group near-duplicates by DINOv2 similarity, leave out whole groups, and report whether intervals change.

**Optimism of the maximum.** Choose the layers on one half, score on the other. Reported as a sensitivity only; the estimand stays the maximum.

**Random parts of the pipeline.** Error of the permutation null is below .0005. Shuffles: average over the stored seeds, report the SD between seeds.

## 4. Do the main claims survive? (pilot)

From stored per-image overlaps, with the image error multiplied by 1.5 as the simulation suggests. Best layers held fixed.

| k = 10 | Intact - word counts | Intact - GloVe | Intact - shuffled |
|---|---|---|---|
| Wikipedia, short | +.033 [.024, .041] | +.023 [.015, .031] | +.016 [.012, .021] |
| COCO | +.032 [.026, .038] | +.013 [.007, .020] | +.013 [.008, .018] |
| DOCCI | +.113 [.088, .138] | +.087 [.062, .112] | +.048 [.031, .064] |
| Wikipedia, long | +.083 [.075, .092] | +.048 [.040, .056] | +.030 [.019, .041] |

**All 12 stay significant after Holm (largest adjusted p = .006).** The image error is small (.0004 to .0011 before the factor 1.5); differences between LLM families dominate.

**At risk, and possibly to be reworded:**
- weighted GloVe above the LLMs on COCO: -.007, about [-.013, -.000]
- shuffled LLMs above GloVe on short Wikipedia captions: +.007, unlikely to survive a correction
- shuffled LLMs vs GloVe on COCO: +.000, about [-.006, .007], so "no reliable difference"
- yardstick (.104 against .092) and the change of the lead on word-disjoint captions (.013 to .030): no interval yet

## 5. Work and cost

| Stage | What | Where | Time | Cost |
|---|---|---|---|---|
| A | Code, tests against brute force, protocol entry before any new score | local | about 1 h | $0 |
| B | Half samples for all main analyses (below) | RTX PRO 4500, $0.72/h | 6 to 9 h | $4.5 to $6.5, **stop at $8** |
| C | Intervals, Holm, tables, paper text | local | about 1 h | $0 |

Stage B needs a GPU because we kept per-image scores only at each LLM's best layers, and choosing layers again needs all of them. Its parts:

| Part | Hours | Basis |
|---|---:|---|
| Intact captions, ten LLMs, four sets | 2.3 | measured in exp-044, scoring included |
| Shuffled captions, one seed | 2.3 | same; all stored seeds would take about 7.5 h |
| Half samples, mutual k-NN (k = 10, 100 and the k/N sizes) | 0.5 to 1.5 | 2 to 6 ms per layer pair and half on the laptop GPU |
| Half samples, CKA (100 halves, best few layer pairs) | 0.5 to 1 | 9 ms per cross term on the laptop GPU |
| Word-disjoint, yardstick, near-duplicates | 0.5 to 1 | estimate |

One shuffle seed is enough for the error, and slightly conservative; point estimates keep all seeds. Only layer pairs whose score is close to the best are re-scored in the half samples.

## 6. Covered and skipped

| Analysis | Plan |
|---|---|
| Fig. 1, Tables 2 and 9, weighted baselines, k/N curves | full treatment |
| Word-disjoint (Fig. 2), yardstick | full treatment; new intervals |
| SugarCrepe++ (Table 3) | keep its image bootstrap, which the simulation shows to be conservative. Add a t interval over the five LLMs (one per family) and Holm. No GPU |
| SugarCrepe++ matched-displacement test (.019 to .024, two LLMs) | it keeps neighbourhoods fixed, so its interval is slightly narrow: widen by 1.5 and check. No GPU |
| Capability slopes (appendix) | keep: bootstrap stratified by family plus permutation within family |
| Depth curves | descriptive, no inference |
| Nouns and word classes, own input embeddings, several captions, five describers, idf variants | **skipped**: appendix only, labelled descriptive |
| E3, and experiments outside the paper | skipped |

## 7. Changes in the paper

- Methods: replace "Uncertainty" with the rule above; appendix section with the simulation.
- Tables 2, 9, 10: new intervals and Holm-adjusted p for the 12 primary tests.
- Limitations: five families; resampling rule changed after the scores were seen. Protocol list says the same.
- References to verify before citing: bootstrap failure for nearest-neighbour estimators (Abadie and Imbens 2008), subsampling (Politis and Romano 1994), delete-d jackknife (Shao and Wu 1989), Holm 1979.

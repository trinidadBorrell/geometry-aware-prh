# Plan: one clear lexical ladder, no weights from the evaluation captions (exp-043)

Written 2026-12-15, before any new score. **Run the same day; results in `exp-043-lexical-ladder/README.md`.** Untrained LLMs were not run (appendix argument instead) and the word-pair table was dropped. Serves the paper's first two questions: how much alignment the words of a caption explain, and what an LLM adds.

## The ladder

DINOv2, calibrated mKNN (k = 10). LLM rows: median of ten.

| # | Rung | What it adds | Wikipedia short | COCO | DOCCI | Wikipedia long | Status |
|---|---|---|---:|---:|---:|---:|---|
| 1 | Word counts | which words | .027 | .062 | .046 | .137 | done |
| 2 | TF-IDF, WikiText weights | which words matter | .037 | .113 | .136 | .241 | done |
| 3 | Word vectors, unweighted (GloVe) | which words are related | .041 | .085 | .079 | .186 | done; new vectors to add |
| 4 | Word vectors, WikiText weights (GloVe) | both | .045 | .113 | .119 | .194 | done; new vectors to add |
| 5 | Random embedding (random word vectors) | nothing learned | – | – | – | – | **to run** |
| 6 | LLM, shuffled words | training | .051 | .088 | .135 | .217 | done |
| 7 | LLM, intact | word order | .076 | .104 | .188 | .261 | done |

The ladder orders readers by the information they use, not by score. It already does not rise at every step: TF-IDF beats GloVe on both long caption sets.

## Choices fixed now

- **Primary word vectors stay GloVe 2014.** The others show spread. We do not switch to whichever scores best.
- **New word vectors:** GloVe 2024 (Dolma, 220B tokens, 300-d) and fastText (Common Crawl, 300-d), each unweighted and weighted. Same method or same kind of object, more and newer text.
- **Not in the ladder:** Model2Vec/potion vectors. They are distilled from a sentence transformer, so they are not a reader without a language model.
- **Rung 5, random word vectors:** one Gaussian 300-d vector per word in place of GloVe, unweighted and weighted, 5 seeds. Control for rungs 3 and 4: what is left when word similarity is removed.
- **Scoring:** Eq. 1 of the paper for every rung (own maximum, 200 permutations), five vision models, k = 10, k = 100, CKA.
- **Expected:** rung 5 close to rung 1 (unweighted) and rung 2 (weighted), somewhat below at 300 dimensions because the projection is noisy.

## Untrained LLMs: appendix argument, no run

- **Exact at the embedding layer.** Mean pooling gives x = E^T p, with p the caption's token frequencies. If E is random Gaussian, x is a random projection of the count vector, and cosines are kept with error of order 1/sqrt(d). Counts are of tokens, not words; no additive position embeddings.
- **Not proven for deeper layers.** Attention and MLPs make them nonlinear and order-dependent. Evidence only: in an untrained Pythia-160M alignment falls with depth (long captions, CKA .385 to .160), and shuffling tokens changes the last layer.
- The paper claims the projection for the embedding layer and cites the Pythia measurement for depth. It does not claim that every layer equals word counts. Text exists in `paper/sections/old_v2/03_floor.tex` and `05_claim1.tex`. These scores predate the protocol and are labelled so.
- A direct run over the five LLM families can follow later.

## Word pairs: table dropped

- The main text does not use it. Word order is tested directly by the LLM on intact against shuffled captions.
- Delete Table tab:ngram, its subsection, its row in the scoring table and the claim "word pairs add nothing".
- **One other use stays:** the per-image swap test (app:peritem) uses a word-pair reader as a control, because a reader of single words cannot see a swap. Its weights also come from evaluation captions, so it is recomputed with WikiText document frequencies for words and pairs.

## Nouns, redone

- **The LLM columns do not change.** LLMs never used the word weights. Their stored scores (exp-026) are reused.
- **The TF-IDF column is recomputed** with WikiText weights on whole words. The old one also used each LLM's tokens instead of words. A GloVe column is added.
- The masked captions are rebuilt and must match the stored samples and word counts of exp-026. If the random controls do not match, the LLM control rows need a rerun (not in the cost below).
- DINOv2 in the table, CLIP in the text. Scores stay "above chance" for both columns, because the stored LLM rows have no null of the maximum.
- TF-IDF and GloVe rows are added for COCO and DOCCI. There are no LLM rows there.
- **Word-class figure:** WikiText weights, all seven vision layers instead of the last three, 5 matched random sets instead of 2.

## Compute

Cached: captions, all vision features, word-level and LLM rows. Nothing above is recomputed except as a check.

| Step | Where | Time |
|---|---|---|
| Code, tests, smoke test on 500 images | local | about 20 min |
| WikiText counts for the pairs in the swap test; word tagging | local CPU | 10 min |
| Pod setup, two vector downloads | pod | 15 min |
| Rungs 3, 4, 5; control of the swap test | pod | 15–25 min |
| Nouns and word classes | pod | 20–30 min |
| Tables, figures, text, rebuild | local | about 20 min |

- **Pod:** one RTX PRO 4500 (32 GB), $0.72/h, EU-RO-1, terminates itself. About 1 h, **about $1**. Hard stop at $3.
- Rows are written to the volume as they finish.

## Checks

- Recomputed rungs 1–4 equal the stored rows (existing self-check in `run_fixed.py`).
- Random vectors at 300 and 4,096 dimensions: the second must approach rungs 1 and 2.
- No step reads a word frequency from the evaluation captions. Matched random word sets use caption frequency only to build controls, not weights.

## Write-up

- **Methods:** Table 1 becomes the ladder, one row per rung. **Fig. 1:** all rungs in this order, from a script in `paper/` (the final report and its script stay as they are).
- **Results:** 4.2 follows the ladder step by step; add what is left without learning. Table 2 keeps its contrasts.
- **Appendix:** full levels with the new rungs, nouns and classes; a short section on untrained LLMs; correction table; drop the "earlier protocol" daggers.
- **Remove** the row with evaluation-caption weights from the weighting table. Keep the note in App. A that the baselines were changed after the first scores, with both sets of numbers.
- **Limitations:** drop the sentence that these results should be recomputed. Any claim the new numbers do not support is rewritten, including "the words that count are nouns".
- Protocol changelog: one entry, dated before the run.

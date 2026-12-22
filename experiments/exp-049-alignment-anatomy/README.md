# exp-049: anatomy of the LLMs' lead over word counts (COCO caption 1, exploratory)

**Status:** stages 1-6 done 2026-12-19 · **Owner:** oddharak · **Outputs:** local `results/exp-049-alignment-anatomy/`;
features and case results also on the volume, `/workspace/results/oddharak/exp-049-alignment-anatomy/`.
Exploratory: no rule was fixed before these numbers. Pair accounting of the same lead is exp-050.

## Stages

| stage | file | where | what |
|---|---|---|---|
| 1 | `items.py` | local | per-image mutual k-NN overlaps stored by E1: shift vs concentration, ties, words, outliers |
| 2 | `pull.py` | CPU pod | best-layer features of five LLMs (exp-039, one per family) and E1's five vision files, for later local analyses |
| 3 | `case.py`, `infra/runpod/run_exp049_case.sh` | GPU pod | Qwen2.5-7B on captions as written, all lower case, all upper case |
| 4 | `feats.py`, `anatomy.py` | local | ranks, mixing, spectra, clusters, hubs, directions from the stage-2 features |
| 5 | `hypernyms.py`, `hypernyms_table.py` | local | word counts and `tfidf_wt` with WordNet concepts added (E1's scorer, calibrated) |
| 6 | `cells.py` | local | stage 4's ranks, clusters and hubs at each pair's own best cells (as the paper scores) |

## Stage 1: items (`items.md`)

Mean over ten LLMs and the four vision models trained without captions, mutual 10-NN unless stated.
- **Concentrated at k = 10, a broad shift at k = 100.** An item's own gain over counts (sd from the covariance of two
  halves with disjoint LLMs and vision models) has sd 1.9x its mean at k = 10, and 24% of images lose. The top quarter
  of images, ranked on one half, carry 77% of the net gain on the other. At k = 100, 91% of images gain (sd 0.9x the mean).
- **Not ties.** Counts decides 7-9 of its 10 neighbours outright for 83% of captions; the gain does not depend on it.
- **Words (halves agree r = 0.86).** Gains: plane/airplane, bear(s), zebra(s), vase, flowers, teddy, hot (dog), grass,
  sky, mostly from word order (I - S). Losses: man, person, riding, tennis, skateboard, wave, bat, umbrella, station.
- **Same mean as the weighted bag, different images.** LLM minus `tfidf_wt` is -0.005 on average, but its item sd is
  0.064, and each wins on ~47% of images. LLM ahead: airplane, sky, fire hydrant, skiing, kitchen; `tfidf_wt` ahead:
  elephant, broccoli, umbrella, motorcycle, cake.
- **Outliers.** Three "polar bear" captions are among the 12 largest gains (counts mixes them with brown and teddy
  bears). The 25 all-caps captions lose to counts (-0.026 vs +0.032 for the rest).

## Stage 4: features (`anatomy.py`, `feats.py`; `anatomy/stage_*.md`)

Five LLMs (one per family, E1's best 10-NN layer against DINOv2), counts, `tfidf_wt`, the LLMs' layer 0; each vision
model at one layer (E1's most common LLM cell). Loading reproduces E1's stored 10-NN maxima (counts and LLMs to 4e-4).
Raw scores, mean over the four no-caption vision models; LLM = mean of five (all five agree in every reading below).

- **A. Ranks: the LLM mostly removes gross errors.** Of counts' 10 neighbours, 22% sit in the worse half of the image's
  ranking (>= 2500 of 4999); the LLM's 11%, median rank 629 -> 230; hits 0.053 -> 0.088. `tfidf_wt` matches the LLM in
  this direction (hits 0.089, worse half 12%). The difference is backwards: of the image's 10 visual neighbours,
  `tfidf_wt` puts 22% in the worse half of its ranking (captions with no shared weighted word), the LLM 8%.
- **B. Mixing: the LLM replaces counts, but complements the weighted bag.** cos = s_counts + lam s_LLM rises only once
  lam >= 1; letting the LLM break counts' ties (lam <= 0.03) adds 0.002, and no mix beats the LLM alone (+0.0006).
  With `tfidf_wt`, lam = 1 gives 0.101 against 0.089 and 0.088 (+0.011, all five LLMs, CKA +0.012).
- **C. Spectra: the LLM's directions matter, not its spectrum shape.** LLM eigenvectors with counts' or `tfidf_wt`'s
  eigenvalues score as well as the LLM (10-NN 0.091-0.093 vs 0.090; CKA 0.40-0.43 vs 0.43); counts' eigenvectors with
  the LLM's eigenvalues do not improve (0.047). Participation ratios do not line up with vision's.
  **Linearly, words already hold most of it:** cross-validated ridge R^2 of the vision models' top-50 PCs: counts 0.301,
  `tfidf_wt` 0.304, LLM layer 0 0.302, LLM 0.333 (the LLM leads in every band, by about 0.03-0.04). Raw CKA, which
  fits nothing, is 0.17 / 0.30 / 0.43.
- **D. Clusters: the LLM gains by landing in the right visual cluster, not by ranking inside it.** K = 20 clusters of
  each vision model: share of the reader's neighbours in the image's cluster counts 0.37, `tfidf_wt` 0.51, LLM 0.52;
  confirmed among those 0.12 / 0.14 / 0.14. CKA between clusters 0.09 / 0.16 / 0.27, within 0.08 / 0.14 / 0.16. The LLM
  puts 25% of its own variance between the 20 visual clusters (counts 3%, `tfidf_wt` 10%); K = 80 agrees.
- **E. Hubs.** Counts' hubs are template captions ("The clock is on display on the side of the building outside.",
  N_10 = 122) whose neighbour slots are almost never confirmed (0.014 vs 0.056 elsewhere). LLM hubs are fewer (skew 1.6
  vs 2.8) and are confirmed at 0.050. Layer 0 has the strongest hubs of all readers.
- **F. What each adds, DINOv2 (cross-validated ridge on its top 100 PCs).** R^2: `tfidf_wt` 0.473, LLMs 0.495-0.517,
  both 0.514-0.522. What the LLM adds beyond `tfidf_wt` is 3.4% of that variance and structured (first three directions
  take 29%): animals vs rooms (giraffes, zebras, cows, birds | television, kitchen, bathroom), food vs sports
  (sandwich, broccoli, plate | players, baseball, wave), rooms vs action (kitchen, living room | surfing, trick, ball).
  What `tfidf_wt` adds beyond the LLM is as large (3.6%) but diffuse (no direction above 4%): single-object contrasts
  (pizza, motorcycle, bench, skateboard).

**Reading.** Most of the visual geometry is linearly present in the bag of words; the LLM's lead under a fixed metric
comes from where its variance points: onto superordinate visual categories (animal, room, food, sport), which no
shared word can express. Inside a category it is no better than a well-weighted bag, and the bag keeps object-identity
detail the LLM blurs, which is why the two are complementary.

## Stage 5: WordNet concepts (`hypernyms/summary.md`)

Nouns (NLTK tagger) -> first WordNet noun sense (97% of 18,626 noun tokens) -> that synset and its hypernyms up to h
steps. Extra columns count a caption's nouns per concept; `tfidf_wt` gets (1 + ln n) x BNC information content.
Control: the extra columns hold the noun lemmas (counts nouns twice, merges plurals). E1's scorer, 100 / 20 re-pairings;
counts and `tfidf_wt` reproduce E1 to 4 decimals. Calibrated, mean of the four no-caption vision models:

| | 10-NN | 100-NN | CKA |
|---|---:|---:|---:|
| counts | .051 | .107 | .141 |
| + noun lemmas | .069 | .158 | .193 |
| + concepts, up to 3 levels | .080 | .193 | .270 |
| `tfidf_wt` | .088 | .212 | .265 |
| + noun lemmas | .093 | .242 | .302 |
| + concepts, up to 3 levels / all levels | .093 / .092 | .250 / .249 | .337 / .354 |
| 10 LLMs, median (range) | .083 (.073-.090) | .226 (.198-.241) | .404 (.369-.410) |

Counting nouns again does most of it at k = 10; synonyms (h = 0) add nothing; hypernyms add at coarse scales. The
weighted bag with concepts is above every LLM at k = 10 and 100, below every LLM under CKA. COCO only.

## Stage 6: diagnostics at the best cells (`cells/cells.md`)

Five larger LLMs, each pair at its own E1 cell (10-NN cell for ranks and clusters, CKA cell for CKA); checks reproduce
E1's 10-NN maxima. Same picture as stage 4: far-half neighbours 22% / 13% / 11% (counts / `tfidf_wt` / LLM); reverse
23% / 22% / 8%; in the image's K = 20 cluster 37% / 52% / 52%, confirmed there 12% / 15% / 14%; CKA from cluster
means .089 / .169 / .274, rest .080 / .143 / .159; variance between clusters 3% / 10% / 25%.
In the paper: App. "Where the LLMs' Lead over Word Counts Lies" (stages 1 and 6) and "WordNet Concepts" (stage 5).

## Stage 3: letter case (`case/case.json`)

Qwen2.5-7B, E1's reader and scorer (best layer pair, null of the max, 200 re-pairings). 'original' reproduces E1.
Mean tokens: original 11.7, lower 11.7, upper 16.9. Calibrated, mean over the four vision models trained without captions:

| | original | lower | upper |
|---|---:|---:|---:|
| mutual 10-NN | 0.0802 | 0.0823 | 0.0873 |
| mutual 100-NN | 0.2226 | 0.2244 | 0.2333 |
| CKA | 0.3811 | 0.3836 | 0.3987 |

Differences at the original cells, 95% image bootstrap (one LLM, so no interval over models):
- upper - original: k = 10 +0.0071 [+0.0055, +0.0086]; k = 100 +0.0107 [+0.0092, +0.0122];
- lower - original: k = 10 +0.0021 [+0.0010, +0.0032]; k = 100 +0.0018 [+0.0011, +0.0024];
- the 25 originally all-caps captions gain +0.058 at k = 10 under both lower and upper: the outlier was the odd case
  among the captions, not upper case.
- Upper case raises every vision model at k = 10 and 100, and CKA for all but MAE.

Not yet separated: upper case splits words into more tokens (16.9 vs 11.7), and the pooled mean includes BOS, whose
share falls as captions get longer. Controls: pooling without BOS, a second LLM with another tokenizer.

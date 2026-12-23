# exp-052: alignment between captions that share no word or no noun, on every caption set; DINOv3 and Qwen3-Embedding

Rules written on 2026-12-22 before any score of this experiment. The long caption sets first used the first sentence of each description; on the PI's decision this was replaced the same day by noun-disjoint candidates on the full descriptions, before any first-sentence score was computed.

## Why

The person (or model) who wrote a caption had already looked at the image and named what is in it. Any representation that keeps the caption's words therefore inherits visual similarity from the captioner: two images of zebras get two captions with "zebra". Subtracting a permutation null does not remove this. Captions that share no content word cannot be matched by word identity, so alignment among them has to come from knowing that different words mean related things. That knowledge is learned from text, by an LLM or by word vectors (co-occurrence).

- **Inherited alignment:** reachable by matching the caption's words (word counts, TF-IDF).
- **Learned alignment:** agreement with vision among captions that share no content word.

Earlier word-disjoint scores (exp-040, exp-046) cover COCO and short Wikipedia captions, and the capability trend was only fitted on all captions.

## Data and candidate rules

A rule decides which captions may be neighbours of a caption. The same candidates are used for the captions and for their images: a caption that is excluded for item i is excluded together with its image, on both sides. No item leaves the set; each one keeps its own candidates.

- `all`: every other caption.
- `disjoint` (short sets): no shared content word, a common Porter stem after removing sklearn's English stop words (exp-040). Function words never exclude a caption.
- `noun` (all sets): no shared noun. Lemmas of common and proper nouns (spaCy en_core_web_sm, `tag.py`). Nouns in at least 20% of a set's captions do not count, because on the long generated descriptions every pair shares one (*image* .94, *lighting* .86, *background* .79). No noun is that frequent on the short sets, so there the rule is strict; on DOCCI it exempts 17 nouns (*view*, *side*, *right*, ..., also *tree*, *sky*, *wall*, *grass*), on the generated descriptions 93.
- `noun10`: the same with 10%. `nounall` (DOCCI): no exemption.

| Set | rule | pairs left | candidates per caption: min, 5%, median | captions with >= 100 | >= 1,000 |
|---|---|---:|---|---:|---:|
| Wikipedia, short (`wit/orig`, n = 10,240) | disjoint | .979 | 8,121 / 9,599 / 10,088 | 1 | 1 |
| | noun | .985 | 8,814 / 9,772 / 10,148 | 1 | 1 |
| COCO caption 1 (`coco/c1`, 5,000) | disjoint | .889 | 2,893 / 3,861 / 4,509 | 1 | 1 |
| | noun | .925 | 3,485 / 4,079 / 4,700 | 1 | 1 |
| DOCCI, full (`docci/dfull`, 10,240) | disjoint | .004 | impossible | | |
| | nounall | .043 | 6 / 49 / 236 | .801 | .096 |
| | noun | .458 | 889 / 2,533 / 4,598 | 1 | 1 |
| | noun10 | .695 | 3,129 / 5,194 / 7,143 | 1 | 1 |
| Wikipedia, generated, full (`wit/gfull`, 10,240) | disjoint, nounall | .000 | impossible | | |
| | noun | .088 | 82 / 305 / 796 | .999 | .325 |
| | noun10 | .311 | 793 / 1,929 / 3,121 | 1 | 1 |

- An item counts at k only if it has at least 10 k candidates, so chance agreement is at most .1. At k = 100 `noun` therefore covers a third of the generated descriptions, and `noun10` is the rule to read there.
- Noun-disjoint captions can still share verbs, adjectives, function words and exempt nouns, so word counts need not fall to zero. They stay the baseline within the condition, and what LLMs add to them is the readout.

## Models

- LLMs: 19 (exp-046's panel; the ten of E1 are the headline) on all sets and rules. Intact captions only. Features on the three full sets are stored on the volume (`activations/<model>/<dataset>_eval_<set>/`); COCO's are exp-039's.
- Word-level: counts, TF-IDF, five sets of word vectors, each unweighted and weighted (exp-046). Every one also without function words (`_nofw`): do they hold the unweighted representations back where captions share no content word? LLM states average over all tokens, so this has no LLM version without new forward passes.
- Vision: E1's five and DINOv3 ViT-H+/16. Headline means stay over the four of E1 trained without captions, because the shuffled controls exist only for them; DINOv3 is reported separately.
- Qwen3-Embedding-8B, documents without an instruction. Main readout: its own output (final layer, last token), one text layer. Its pooling was fixed in training, so no pooling is chosen here. Also the last token and the mean over tokens at every layer, to compare poolings within one model.

## Score

Calibrated mutual k-NN as everywhere: maximum over layer pairs minus the mean of the same maximum under random pairings (50). Under a candidate rule both the caption's and the image's neighbours are taken among the candidates; under a random pairing the candidate sets stay with the captions. k = 10 is primary, k = 100 is reported. CKA has no version with candidate rules and is computed only for the new models.

## Readouts, fixed now

1. **Level.** Per set and condition, mean over the four vision models: counts, TF-IDF, median of the word vectors (unweighted, weighted), LLMs, Qwen3-Embedding. LLM minus counts and minus the medians: t interval over the five LLM families (exp-045).
2. **Trend with scale.** 19 LLMs, slope of alignment on HellaSwag accuracy within families (exp-037: bootstrap interval, permutation p), for all captions, word-disjoint (short sets) and noun-disjoint captions, k = 10 and 100. The other three benchmarks are reported. Also larger minus smaller LLM per family.
   - If the trend is about shared words, it disappears among disjoint captions.
   - If it remains there on the four sets, the LLMs' growing alignment includes learned alignment.
   - Slopes under different rules are on different candidate sets, so their ratio is not a share.
3. **DINOv3 and Qwen3-Embedding:** do the orderings of E1 hold? Holding means LLMs above counts on all four of E1's sets for DINOv3, and Qwen3-Embedding above counts on all of them.
4. **Anatomy on the three other sets** (exp-049, exp-050; descriptive): ranks of neighbours, 20 and 80 visual clusters, hubs, mixing with word counts, and the pair accounting by shared words. The shuffled rung is left out because there are no shuffled features.

## Seen before writing this

- Word-disjoint scores at k = 10 on COCO and short Wikipedia for the ten LLMs and the word-level representations (exp-040, exp-046): LLMs .059 and .038 (mean over four vision models), TF-IDF .001 and .002, unweighted GloVe .029 and .014. Weighted fastText leads the LLMs by .010 on COCO.
- Larger minus smaller LLM on those two sets, all five families positive in both conditions (k = 10: COCO .005 all, .008 word-disjoint; Wikipedia .006 and .006).
- No word-disjoint score for DOCCI or the generated descriptions, no score for the nine extra LLMs outside COCO and PRH's 1,024 images, nothing for DINOv3 or Qwen3-Embedding.

## Checks

- Scores that E1 and exp-046 stored must come back within .004 (`checks.jsonl`; larger gaps are listed below, not dropped).
- `tests/test_exp052.py`: neighbour lists equal E1's without the restriction, scores equal exp-040's.

## Run

Five GPU pods in EU-RO-1 at the same time (approved by the PI): features with `run_exp052.sh` (first two pods) and `run_exp052_feats.sh`, then lists and scores split by caption set with `run_exp052_score.sh`. Nouns: `tag.py`, `candidates.py` (local).

## Results (2026-12-22)

Calibrated mutual 10-NN, mean over the four vision models trained without captions. Everything is in `analysis.json`; paper tables from `paper/make_exp052.py`.

| Set | candidates | counts | TF-IDF | vectors | weighted | LLMs (10) | Qwen3-Emb. | slope on HellaSwag, 19 LLMs |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Wikipedia, short | all | .021 | .029 | .032 | .033 | .054 | .057 | +.087 |
| | no shared word | .001 | .002 | .014 | .016 | .038 | .039 | +.081 [.069, .097] |
| COCO | all | .051 | .088 | .075 | .088 | .083 | .124 | +.047 |
| | no shared word | .002 | .001 | .037 | .046 | .059 | .110 | +.085 [.062, .120] |
| DOCCI | all | .039 | .110 | .078 | .095 | .152 | .208 | +.165 |
| | no shared noun | .004 | .012 | .029 | .037 | .080 | .095 | +.109 [.086, .141] |
| Wikipedia, long | all | .109 | .184 | .144 | .149 | .192 | .201 | +.156 |
| | no shared noun | .039 | .101 | .115 | .117 | .146 | .124 | +.097 [.074, .118] |

- **Learned alignment exists on all four sets.** Every LLM exceeds counts under every disjoint rule. Weighted fastText stays above the ten LLMs on COCO (by .010).
- **The trend with capability remains** under every rule (p < .001 at k = 10). On COCO at k = 100 it is weaker than among all captions (+.057 against +.135; HellaSwag p = .010, LogiQA 2 p = .117).
- **Function words.** Without them counts rise on every set (COCO .051 to .076, long Wikipedia .109 to .169); the LLMs' lead over counts on COCO shrinks to +.006 [.000, .013]. Among short word-disjoint captions little changes (unweighted vectors gain .003 to .005); among noun-disjoint descriptions counts rise from .004 to .009 (DOCCI) and .039 to .077 (Wikipedia), below the LLMs' .080 and .146.
- **DINOv3:** the orderings of E1 hold; LLMs exceed counts on all sets. **Qwen3-Embedding** exceeds counts on all sets and the mean LLM on all sets, but not on noun-disjoint long Wikipedia descriptions.
- **CKA with DINOv3** (Wikipedia short, COCO, DOCCI, Wikipedia long): LLMs .288/.389/.525/.643, counts .070/.154/.133/.407, TF-IDF .134/.333/.293/.599, Qwen3-Embedding .313/.435/.553/.654. Every LLM exceeds counts and TF-IDF on every set.
- **Strict noun rule on DOCCI** (80% of the captions count): LLMs .106, counts .011.
- **Anatomy** and pairs: `anatomy/*.json`, `pairs/*.json`; the pattern of COCO holds on the other sets and is weakest against TF-IDF on long Wikipedia descriptions.
- **Checks:** 885 scores stored by E1 and exp-046 come back within .0006.

Deviation: the readouts' word-disjoint condition was replaced by noun-disjoint candidates on the long sets (see the top). `run_exp052.sh` ran the first version of `extract.py` (commit 5229592); its `lexical`, `coco` and `llm` stages are now `lists` and `feats`.

## 200 random pairings (2026-12-23)

The k-NN scores used 50 random pairings; the rest of the paper uses 200. `infra/runpod/run_exp052_perms.sh` scored `all` on the four sets and `disjoint` on the two short ones again with 200 (`--perms 200`, stored lists; two RTX PRO 4000 pods, about $0.55). The noun rules were not scored again. `perms.py` compares: 3,264 scores (19 LLMs, word-level representations with and without function words, Qwen3-Embedding-8B; six vision models; k = 10 and 100).

- Uncalibrated scores and the first 50 permuted scores are identical, so only the subtracted mean moves.
- Expected before the run, from the spread of the 50 permuted maxima: median shift .00001, at most .0004 (k = 10) or .0007 (k = 100). Observed: median .00001, largest .00014 and .00016; mean of the four vision models at most .00008.
- 14 table entries change, each by one unit in the last printed digit; no p-value crosses .05; no number quoted in the text changes.

`rows/` and `knn/` now hold the 200 pairings; the first runs are in `perms50/` (local) and in place on the volume, the new ones in `perms200/` on both.

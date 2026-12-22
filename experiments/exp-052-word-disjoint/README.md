# exp-052: alignment between captions that share no word, on every caption set; DINOv3 and Qwen3-Embedding

Rules below were written on 2026-12-22, before any score of this experiment.

## Why

The person (or model) who wrote a caption had already looked at the image and named what is in it. Any representation that keeps the caption's words therefore inherits visual similarity from the captioner: two images of zebras get two captions with "zebra". Subtracting a permutation null does not remove this. Captions that share no content word cannot be matched by word identity, so alignment among them has to come from knowing that different words mean related things. That knowledge is learned from text, by an LLM or by word vectors (co-occurrence).

- **Inherited alignment:** reachable by matching the caption's words (word counts, TF-IDF).
- **Learned alignment:** agreement with vision among captions that share no content word.

Earlier word-disjoint scores (exp-040, exp-046) cover COCO and short Wikipedia captions, and the capability trend was only fitted on all captions.

## Data

| Set | n | Word-disjoint pairs | Candidates per caption: min, 5%, median |
|---|---:|---:|---|
| Wikipedia, short (`wit/orig`) | 10,240 | .979 | 8,121 / 9,599 / 10,088 |
| COCO caption 1 (`coco/c1`) | 5,000 | .889 | 2,893 / 3,861 / 4,509 |
| DOCCI, first sentence (`docci/ds1`, median 18 words) | 10,240 | .322 | 677 / 1,268 / 2,224 |
| Wikipedia, generated, first sentence (`wit/gs1`, 21 words) | 10,240 | .237 | 139 / 497 / 2,226 |
| DOCCI, full; Wikipedia, generated, full | 10,240 | .004; .000 | not possible: many captions have no candidate |

- Two full descriptions almost always share a content word, so the word-disjoint score uses the first sentence of each description (same images). It ends at the first sentence end that is not an abbreviation or an initial and leaves at least five words. The first sentence is also scored without the restriction, so a change of text and a change of candidates are not confused.
- Shared content word: a common Porter stem after removing sklearn's English stop words (exp-040).

## Models

- LLMs: the ten of E1 on all sets; nine more (exp-046's panel of 19) on the four sets with word-disjoint scores. Intact captions only. The ten LLMs' features on the three full sets are stored on the volume (`activations/<model>/<dataset>_eval_<set>/`); for the first sentences and the nine extra LLMs only the 100 nearest neighbours per layer are kept.
- Word-level: counts, TF-IDF, five sets of word vectors, each unweighted and weighted (exp-046).
- Vision: E1's five and DINOv3 ViT-H+/16. Headline means stay over the four of E1 trained without captions, because the shuffled controls exist only for them; DINOv3 is reported separately.
- Qwen3-Embedding-8B, documents without an instruction. Main readout: its own output (final layer, last token), one text layer. Its pooling was fixed in training, so no pooling is chosen here. Also the last token and the mean over tokens at every layer, to compare poolings within one model.

## Score

Calibrated mutual k-NN as everywhere: maximum over layer pairs minus the mean of the same maximum under random pairings (50). In the word-disjoint condition both the caption's and the image's neighbours are taken among the captions without a shared word; under a random pairing the candidate sets stay with the captions. k = 10 is primary, k = 100 is reported (on `wit/gs1` some captions have only 139 candidates, so k = 100 says little there). CKA has no word-disjoint version and is computed only for the new models.

## Readouts, fixed now

1. **Level.** Per set and condition, mean over the four vision models: counts, TF-IDF, median of the word vectors (unweighted, weighted), LLMs, Qwen3-Embedding. LLM minus counts and minus the medians: t interval over the five LLM families (exp-045).
2. **Trend with scale.** 19 LLMs, slope of alignment on HellaSwag accuracy within families (exp-037: bootstrap interval, permutation p), for all captions and for word-disjoint captions of the same set, k = 10 and 100. The other three benchmarks are reported. Also larger minus smaller LLM per family.
   - If the trend is about words, it disappears among word-disjoint captions.
   - If it remains there on the four sets, the LLMs' growing alignment includes learned alignment.
   - Slopes in the two conditions are on different candidate sets, so their ratio is not a share.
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

Two GPU pods in EU-RO-1 at the same time (approved by the PI): `infra/runpod/run_exp052.sh` with `ROLE=a` (DINOv3, Qwen3-Embedding, word-level, nine extra LLMs) and `ROLE=b` (ten LLMs, then scores and anatomy).

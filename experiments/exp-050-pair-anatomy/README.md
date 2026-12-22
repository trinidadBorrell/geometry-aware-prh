# exp-050: which caption pairs carry the LLMs' lead over word counts (COCO caption 1)

**Status: run 2026-12-19** (commit `805b58e`, one RTX PRO 4500, 16 min, about $0.19, terminated). Rules fixed before
the scores: `../protocol-acl2027.md`, changelog of 2026-12-19 (exp-050). Results: `results/exp-050-pair-anatomy/`;
lists on the volume under `results/oddharak/exp-050-pair-anatomy/lists`. The stemmer needs `nltk`, which is not in the
lock file: on the pod it was added with `uv pip install nltk==3.9.2` and `pairs.py` was run by hand after the job.

## Results

All 180 list checks reproduce the stored per-image overlaps (largest gap in a mean .0004; identical on 89-100% of
images, 100% for every word-level representation). Mean over ten LLMs and four vision models trained without captions.

**1. The lead sits in caption pairs that share a content word.** Intact - counts = +.032 [.027, .037]. Of that, +.025
comes from pairs whose captions share a content word, +.003 a stem only, +.003 only function words, +.001 no word.
Both halves agree. The LLM gains .051 of confirmed content-word pairs and loses .026 to counts.

**2. Counts wastes slots; the LLM's word-free neighbours are real.**

| | content word | stem only | function words only | no word |
|---|---:|---:|---:|---:|
| counts | 87.0% (6.1%) | 0.3% (1.3%) | 12.7% (0.2%) | 0.0% |
| tfidf_wt | 99.7% (8.9%) | 0.0% | 0.3% (0.2%) | 0.0% |
| fasttext_wt | 93.8% (10.3%) | 2.7% (7.0%) | 2.2% (5.9%) | 1.4% (5.7%) |
| LLM, intact | 85.0% (9.1%) | 3.9% (8.5%) | 8.7% (3.6%) | 2.4% (4.5%) |

(share of neighbour slots; in brackets, share the images confirm; chance is 0.2%.) One neighbour in eight of counts
shares only "a", "on", "the" with the caption and is confirmed at chance. Neighbours sharing no content word are 11% of
the LLM's, confirmed at about 19 times chance.

**3. Half of what the LLM gains over counts no word-level reading finds.** Confirmed pairs the LLM has and counts lacks
(.058), by the first rung that also has them: `tfidf_wt` 24%, `fasttext_wt` 19%, the LLM's embedding layer 6%, the LLM
on shuffled words 5%, intact only 47% (.027 [.025, .029]; halves 47% and 46%). Most of the intact-only pairs share a
content word (.022 of .027).

**4. Word order regroups captions by what they are about.** Intact and shuffled share only 29% of their pairs. Of the
pairs reading in order adds, 7.1% are confirmed, against 5.3% of the pairs it removes (net +.013 [.009, .017]). The
guess fixed beforehand holds: 35% of added pairs start with the same content word, 17% of removed ones; the rate among
all caption pairs that share a content word is 23%. Examples: added "a tennis player swings his tennis racket" -
"a tennis player hitting a serve on a court"; removed "A dog that is standing on the side of a boat" - "A man and a dog
on a boat in the water".

**Reading.** Counts and the LLM mostly pick from the same pool, captions that share content words. Counts also spends
an eighth of its neighbours on shared function words. The LLM picks within the pool differently from every word-level
reading: about half of its extra confirmed pairs are found by no weighting, word vector or shuffled reading, and they
tend to share the thing the caption is about. On COCO this does not add up to more than weighted word vectors (exp-043),
because the LLM also loses pairs they find.

**Limits.** The shuffled LLM is read at its own best layer, shallow for 7 of 10 LLMs, so "intact only" also includes
what depth adds. First content word is a proxy for the subject. One caption set; no image-level intervals.

## Question

exp-048 measured how much of the LLMs' agreement with images is left once a word-level representation is accounted
for. It could not say what that agreement is. This experiment looks at the pairs of captions behind the score.

## Accounting

Mutual 10-NN counts, for each image, how many of its caption's 10 nearest captions are also among its 10 nearest
images. Call (i, j) a pair of a representation when caption j is among caption i's 10 nearest, and confirmed when
image j is among image i's 10 nearest. The score is confirmed pairs / 10n, so

    intact - counts = (confirmed pairs only the LLM has - confirmed pairs only counts has) / 10n

exactly. Every gained or lost pair can then be inspected:
- what the two captions share (a content word, only a stem, only function words, nothing);
- which simpler representation already has it: word weights (`tfidf_wt`), word meaning (`fasttext_wt`), the LLM's own
  word vectors (embedding layer), the LLM reading the words in shuffled order;
- what is left for word order.

## Files

- `lists.py` (GPU pod): 10-NN lists of the five vision models (7 layers), six word-level representations, and per
  LLM the intact, embedding-layer and shuffled-caption lists at E1's best layers. Checks against E1's stored per-image
  overlaps. The shuffled-caption features were never stored, so the LLMs run again (E1's code and seeds).
- `pairs.py` (CPU): readouts 1-5 of the protocol entry, `analysis.md` and `analysis.json`.
- `../../tests/test_exp050_pairs.py`: pair classes, the identities against a pair-by-pair loop, the whole analysis on
  synthetic lists.
- `../../infra/runpod/run_exp050.sh`: smoke run, lists, analysis, self-termination.

# exp-048: partial alignment (pilot, COCO caption 1)

**Status: pilot run 2026-12-19** (commit `eb4af47`, one RTX PRO 4500, 17 min, about $0.21, terminated). Rules fixed
before the scores: `../protocol-acl2027.md`, changelog of 2026-12-19. Results: `results/exp-048-partial-alignment/analysis/`
(grids on the volume under `results/oddharak/exp-048-partial-alignment/grids`).

## Results

Calibrated partial scores, mean over ten LLMs and the four vision models trained without captions; floor = the best
other word-level representation in the LLM's place; interval over five families, Holm over the main 12.

| control | mutual 10-NN: LLM given control | floor max | LLM - floor max | p Holm | CKA: LLM - floor max | p Holm |
|---|---:|---:|---:|---:|---:|---:|
| counts | .073 | .089 (fastText wt) | -.016 [-.021, -.012] | .006 | -.018 [-.037, +.001] | .24 |
| TF-IDF | .063 | .063 (fastText wt) | -.000 [-.004, +.004] | .90 | -.012 [-.035, +.010] | .40 |
| GloVe | .066 | .077 (fastText wt) | -.011 [-.015, -.007] | .016 | -.017 [-.033, -.001] | .21 |
| fastText | .059 | .062 (fastText wt) | -.003 [-.006, +.001] | .26 | -.017 [-.032, -.002] | .21 |
| GloVe, weighted | .061 | .052 (fastText wt) | +.009 [+.006, +.013] | .018 | +.018 [+.005, +.031] | .12 |
| fastText, weighted | .058 | .044 (TF-IDF) | +.013 [+.010, +.016] | .004 | +.021 [+.010, +.032] | .047 |

Plain calibrated mutual 10-NN of the LLMs is .083; a control removes 12% to 30% of it.

- **Given weighted fastText, the strongest word-level representation on COCO,** every LLM keeps more agreement with the
  images (.050 to .064) than any other word-level representation does (at most .044, TF-IDF). For CKA, 9 of 10.
- **Given any unweighted control,** the floor's maximum is weighted fastText itself, and it keeps more than the LLMs.
  This repeats exp-043 (weighted fastText ahead of all ten LLMs on COCO) in partial form.
- **Checks passed:** mutual 10-NN maxima equal exp-046 within .0002 (word-level exactly), CKA grids equal E1 and
  exp-043 within .0002 (word-level within 1e-6), float64 cell checks.
- **Not covered:** a floor that reads words the way an LLM does (the same LLM on shuffled words; no COCO features of it
  are stored), the other three caption sets, intervals over images.

**Question:** how much of an LLM's alignment with a vision model is left once a word-level representation Z of the same
caption is accounted for? The paper's tables show which representation scores higher; this asks whether the LLM has
agreement with the images that the word-level representation does not share.

## Score

Both measures are correlations over pairs of images, so the partial version is the partial correlation
(`src/geoprh/partial.py`):

partial(X, Y | Z) = (r_xy - r_xz r_yz) / sqrt((1 - r_xz^2)(1 - r_yz^2))

- **Linear CKA** is the cosine between unit-norm centred Gram matrices. Their entries have mean 0, so it is also the
  Pearson correlation over the n^2 entries. The partial is the cosine of the Gram residuals after projecting out Z's
  Gram: Cui et al.'s (2022) regression, on centred Grams, without their clipping of negative eigenvalues.
- **Mutual k-NN** m: the directed k-NN graph's off-diagonal adjacency has mean k/(n-1), and the Pearson correlation of
  two such adjacencies is (m - k/(n-1)) / (1 - k/(n-1)). The partial is the partial correlation of the adjacency entries.
- **Calibrated** as everywhere: maximum over X's layers and the 7 vision layers, minus the mean of the same maximum over
  200 re-pairings of captions with images. X and Z both read the caption, so r_xz is unchanged by re-pairing.

`tests/test_exp048_partial.py` checks each identity against a direct computation (residual cosines, partial
correlation by regression of adjacency entries, re-paired scores recomputed from features).

## Why a floor

A positive partial score does not show agreement beyond words. On exp-030's binding toy (`toy.py`), with a text
model that knows only words:

| control | beta | gamma | CKA | partial CKA | deconfounded CKA | mutual kNN | partial mutual kNN |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0 | 0 | .208 | -.006 | .044 | .112 | .051 |
| TF-IDF | 0 | 1 | .140 | -.002 | .034 | .065 | .045 |
| own shuffles | 0 | 1 | .140 | .090 | .090 | .065 | .057 |
| TF-IDF | 2 | 0 | .343 | .270 | .313 | .128 | .097 |

(Mean of two seeds; full table from `toy.py`.) Partial CKA reads 0 with TF-IDF as control but not with the model's own
shuffles; partial mutual kNN and deconfounded CKA keep about half the score with nothing to find. A partial correlation
removes only what is linear in Z's pairwise similarities, and a neighbourhood is not linear in them.

So every other word-level representation W takes the LLM's place, given the same Z. Those representations know only
words, so their partial scores are what "nothing beyond words" looks like. The readout is the LLMs against that floor.

## Design

- COCO caption 1, n = 5,000; ten core LLMs (exp-039 features, every layer); five vision models, 7 layers (E1).
- Controls Z: the twelve word-level representations of exp-046; the main six are counts, TF-IDF, GloVe and fastText
  (unweighted and weighted).
- Floor: the other eleven in the LLM's place. Primary: their maximum; also the median.
- Readout per control and measure: LLM mean (ten LLMs, four vision models trained without captions) minus the floor
  maximum; interval t(4) x SE of the five family means; Holm over 6 controls x 2 measures. CLIP separately.

## Run

`run.py` (GPU) saves every grid, observed and under each re-pairing; `analyze.py` computes all scores from them.
`infra/runpod/run_exp048.sh` runs a smoke test (500 images), the full run and the analysis on one RTX PRO 4500.
Checks that stop the job: mutual 10-NN maxima equal exp-046's stored scores, CKA grids equal E1's and exp-043's, and
one cell of each measure equals a float64 recomputation from features, also under a re-pairing.

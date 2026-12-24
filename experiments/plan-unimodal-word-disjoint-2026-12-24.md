# Plan: unimodal and cross-modal alignment without shared content words

Status: **run 2026-12-24 as exp-058** (ten LLMs, not 19). Written 2026-12-24. Fills App. "Unimodal and Cross-Modal Alignment" (`fig:unimodal`), which now shows unrestricted scores only.

## Question
When captions may share no content word with their candidate neighbours, how much agreement is left between (a) two language models, (b) two vision
models, (c) an LLM and a word-level representation, (d) a text representation and a vision model? Does the gap between unimodal and cross-modal pairs stay?

## Sets
Short Wikipedia (10,240) and COCO, first caption (5,000). At tau = 0 every caption has 1,000 candidates on both. No long captions.

## Pairs (six vision models, 19 LLMs, 12 word-level representations: counts, TF-IDF, five vector sets unweighted and weighted)

| Kind | Pairs | Without shared words already? |
|---|---:|---|
| LLM - vision | 19 x 6 | yes (exp-055, tau = 0) |
| word-level - vision | 12 x 6 | yes (exp-055, tau = 0) |
| LLM - LLM | 171 (45 among the ten) | only under exp-052's word rule, whole set as candidates, chance = k / candidates (exp-054) |
| LLM - word-level | 228 | same as above |
| word-level - word-level | 66 | same as above |
| vision - vision | 15 (6 among the main four) | **no** |

## Rule
As Fig. 2, so that the new scores can stand next to it: content-word lemmas and tau = 0 from exp-055, its pools of 1,000 (5 draws, same seeds), and the
same pools without a limit as the comparison. The limit always comes from the captions. For two vision models it therefore removes images whose captions share a
word, which makes the four kinds of pair comparable; the caption never enters the vision features.

## Score
Mutual k-NN, k = 10, maximum over all layer pairs minus the mean of that maximum over 200 random pairings (pools stay with the caption). k = 100 secondary, one
draw. Reported: median and range per kind of pair, ten LLMs and four main vision models as in the paper; the 19 and six for completeness.

## Readouts, fixed now
1. For each kind of pair, the score at tau = 0 and without a limit, and their difference.
2. Unimodal minus cross-modal at tau = 0. Intervals over images; LLM families where LLMs vary.
3. LLM - counts at tau = 0. Two LLMs and counts read the *same* caption, so function words can still make them agree (exp-054: .168 on COCO, .041 on short
   Wikipedia). Add a control with function words removed from the word-level side.
4. Not to be claimed: a "share" of agreement due to words; that a remaining LLM - LLM score is free of wording. The two LLMs still get identical text.
   The fairer unimodal text comparison is one LLM on two people's captions (COCO): add it at tau = 0, with content words of both captions in the limit.

## Expected (from exp-054's word rule, medians, all pairs of 22 LLMs)
LLM - LLM .471 to .421 (Wikipedia), .659 to .478 (COCO). LLM - counts .161 to .041 and .449 to .168. LLM - weighted vectors .158 to .095 and .325 to .121.
Counts - weighted vectors .128 to .009 and .220 to .007. Vision - vision: no guess.

## Work
- `experiments/exp-058-unimodal-disjoint/run.py`: exp-055's pools and features; new text - text and vision - vision scoring; `--check` against exp-055
  (cross-modal, tau = 0) and exp-046 (vision - vision, no pools), both within .004.
- No forward passes. Features and lists are on the volume (`/workspace/activations/`, exp-052 `nn/`); check that they are still there first.
- One GPU pod in EU-RO-1. All four sets of exp-055 took one evening's run on one pod; this is two sets, but text - text pairs with 200 pairings are new. Time a smoke
  test on COCO with 2 pairings, then state time and hourly price and wait for a go.
- Afterwards: open markers (no shared words) next to the filled ones in `fig_unimodal`, one paragraph in the appendix, one sentence in 4.2 if the ordering changes.

# Plan: the layer profile when captions may share no content word

Status: **done** 2026-12-24 for intact captions (paper Fig. 3, exp-052 word rule; checked with exp-058 pools). Shuffled captions without shared words were not run.

## Question
Alignment along an LLM's layers (Fig. 3) starts at the input embeddings, whose average is a weighted sum of word identities. Does the start of the profile
lose more than the later layers once shared content words are excluded?

## What is needed
| Curve | Source | Forward passes |
|---|---|---|
| ten LLMs, intact captions, no shared content word | exp-058 saves every layer pair (`grid|tau0|..`), exp-055's pools, 200 pairings | no |
| the same, any caption as candidate | exp-058 `grid|free|..`, same pools | no |
| weighted word vectors, word counts | exp-058, part `lexical` | no |
| LLMs' input embeddings with IDF weights | embedding tables only | no |
| LLMs, shuffled captions | features were never stored | **yes**: ten LLMs, two short sets |

Already there under exp-052's older word rule (whole set as candidates): `results/exp-052-word-disjoint/knn/*_disjoint_*.npz`, `grid`, 200 pairings.

## Expected (exp-052's rule, k = 10, DINOv2, median of ten LLMs, own best vision layer)
| set | input, all | input, no shared word | best, all | best, no shared word |
|---|---|---|---|---|
| short Wikipedia | .024 | .004 | .076 | .056 |
| COCO | .081 | .017 | .103 | .079 |

Same source, median over LLMs of each LLM's own change: the input loses .021 (83%) and the best layer .020 (27%) on short Wikipedia, .064 (79%) and .024 (23%) on
COCO. The share is larger at the input for ten of ten LLMs on both sets, also over four vision models. The rise from input to best layer stays the same on Wikipedia
(.053 and .052) and grows on COCO (.023 to .062): shared words lift the start of COCO's profile and hide most of the rise.

## Readouts, fixed now
1. Input and best layer, with and without the limit; the loss at each, absolute and as a share. Main: DINOv2; check: mean over the four main vision models.
2. Per LLM: is the share lost at the input larger than at the best layer? (ten of ten expected)
3. Where the best layer lies.

## How it may be read
- For it: what the input layer adds to alignment is mostly shared words; what later layers add mostly is not.
- Not: "early layers hold no meaning". The input average is unweighted and full of function words; static vectors trained for similarity keep more.
- Not: a share of alignment "due to" words. Restricting candidates also removes captions about the same things.
- On short Wikipedia the absolute loss is about the same at both ends (.020); only the share differs. Both must be reported.

## Figure
Two panels (short Wikipedia, COCO): solid line and band for LLMs without shared words, dashed for any caption, dotted references. Replaces nothing: the shuffled line
stays in Fig. 3, so no forward passes are needed. Option: put the no-shared-word line into the two left panels of Fig. 3 and drop the panel pair.

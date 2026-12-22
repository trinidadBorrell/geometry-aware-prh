# Plan: overlap-coverage frontier for the long captions (2026-12-23)

Draft for the PI. No alignment score has been computed. Replaces the noun rule of exp-052 (nouns in at least 10% or 20% of
the descriptions exempt) on DOCCI and the long Wikipedia descriptions. Would become exp-055.

## 1. Idea

Lexical overlap of two captions, with C the set of content-word lemmas of a caption:

    J(i, j) = sum of IDF over C_i and C_j's shared lemmas / sum of IDF over all their lemmas
    N_i(tau) = {j != i : J(i, j) <= tau}

Score alignment among the candidates N_i(tau) for a range of tau, and show how many captions still have at least 1,000
candidates (coverage). Question: does the LLMs' lead over word counts, and its trend with capability, remain as the
permitted overlap shrinks?

Short captions keep the strict test, tau = 0 (no shared content word).

## 2. What the captions allow (checked locally, captions only)

Lemmas: spaCy, nouns, proper nouns, verbs, adjectives, adverbs, without stop words. IDF: WikiText-103 (every 4th
paragraph). Query captions sampled (2,500; 1,500 for long Wikipedia), candidates from the full sets.

| Set | content lemmas per caption (median) | captions with >= 1,000 candidates at tau = 0 |
|---|---:|---:|
| COCO | 5 | 100% |
| DOCCI | 37 | 0.2% (>= 100 candidates: 9%) |
| Wikipedia, long | 197 | 0% |
| Wikipedia, short | 5 | 100% (at least 8,369 each) |

| Coverage | DOCCI: tau | shared content words (median) | Wikipedia, long: tau | shared content words (median) |
|---|---:|---:|---:|---:|
| 50% | .036 | 2 | .087 | 32 |
| 90% | .048 | 3 | .096 | 35 |
| 100% | .06-.07 | 4 | .113 | 40 |
| all pairs | 1 | | 1 | 47 |

DOCCI's shared-word counts come from half of the set, with the candidate threshold scaled to match.

- **DOCCI is a real low-overlap test.** What is still shared is mostly *view, right, left, white*.
- **Long Wikipedia is not.** At 50% coverage two descriptions still share about 32 content words (*image, overall, right,
  color, ...*). There the frontier shows a trend towards lower overlap, not its absence.
- **IDF corpus.** WikiText calls *lighting* (7.1) and *visible* (6.6) distinctive although over 80% of the long Wikipedia
  descriptions contain them. This matters less than expected: against IDF from the other half of the same set, J has a rank
  correlation of .90 (DOCCI) and .95 (Wikipedia), and the 10% least overlapping candidates agree by 72% and 75%.
- **tau is not comparable between sets.** The same tau means different things for 37 and 197 lemmas.

## 3. Three additions to the proposal

**a. Equal pool size.** A stricter tau leaves fewer candidates, so the ten nearest are a larger share of the pool, and that
alone moves the score. Among all DOCCI captions the 19 LLMs' mean goes from .146 at k/N = .1% to .203 at 1% (exp-053). It
probably explains why exp-052's scores *rose* under stricter noun rules (long Wikipedia .128 to .143, DOCCI .077 to .104).
Fix: each caption draws exactly 1,000 candidates at random from N_i(tau), the same for its image. k = 10 is then always 1%
of the pool. This also gives the 1,000 a clear role: it is the pool size.

**b. Same captions, unrestricted.** Low tau keeps only some captions, and they may differ from the rest. For every tau,
also score exactly those captions with 1,000 candidates drawn from all others. The gap between the two curves is then due
to the restriction, not to which captions are left.

**c. tau on the x axis, coverage below it.** Coverage reaches 100% at tau of about .07 (DOCCI) and .11 (Wikipedia). With
coverage on the x axis every looser tau would pile up at 100%. Two stacked panels with a shared tau axis show everything.

## 4. Design

- **Sets:** `docci/dfull`, `wit/gfull` over tau; `wit/orig`, `coco/c1` at tau = 0 and unrestricted, same lemmas and pool size.
- **tau:** DOCCI .02, .03, .04, .05, .06, .08, .10, .15, 1. Wikipedia .07, .08, .09, .10, .11, .12, .15, .20, 1.
  A point is shown if at least 500 captions count. Coverage is computed on a fine grid.
- **IDF:** WikiText-103, ln((1 + N) / (1 + df)) + 1, as for TF-IDF in the paper. Checks: IDF from held-out descriptions (DOCCI's
  unused rows; other rows of the recaptioned WIT), and no IDF. Compared at equal coverage, since their tau scales differ.
- **Representations:** counts, TF-IDF, five sets of word vectors (unweighted, weighted), 19 LLMs, Qwen3-Embedding-8B. Also J
  itself as a similarity: the most any method can get from the overlap that tau still permits, as J measures it.
- **Vision:** exp-052's six models; main mean over the four trained without captions.
- **Score:** calibrated mutual k-NN, k = 10: maximum over layer pairs minus the mean of the same maximum over 20 random
  pairings. Candidates stay with the captions. Averaged over 5 draws of the 1,000 candidates before taking the maximum.
  k = 100 is 10% of the pool, so it goes to the appendix.
- **Intervals:** as in exp-045 (images and LLM families). Trend: within-family slope on HellaSwag, 19 LLMs, as in exp-053.

## 5. Readouts, fixed before scoring

1. LLMs minus counts, minus TF-IDF, minus J, at every tau. *Supports the claim:* positive at every tau shown.
2. Slope on capability at every tau. *Supports the claim:* positive, interval above 0, at the strict end.
3. Restricted against unrestricted, same captions: how each representation changes as tau falls.

What would weaken the claim: the lead over J or TF-IDF closing towards the strict end. We would report it as such.

Not to be claimed:
- a share of alignment "due to words". Low overlap also removes captions about the same things.
- freedom from arbitrary choices. The cut-off on noun frequency goes; pool size, k, IDF corpus and Jaccard remain, but they
  are fixed in advance and the whole curve is shown.
- word-free alignment on long Wikipedia (section 2).

## 6. Work

| Step | Where |
|---|---|
| Lemmas (done, `results/exp-055-overlap-frontier/lemmas/`), lemma IDF, J, coverage curves | laptop |
| `run.py`: pools, lists within pools, scorer; test on synthetic data and against a brute-force version | laptop |
| Smoke test (1,500 captions, 2 LLMs), then all sets | one RTX PRO 4000 pod, $0.57/h |
| Analysis, figure, tables | laptop |

- **No forward passes** for the LLMs, Qwen3-Embedding-8B and vision models: exp-052 stored their features on the volume. First
  step on the pod: check that every file is there.
- **Pod time:** about 1 to 2 h by operation count, so roughly $1. The smoke test gives the real figure before the full run.
- Logs and results on container disk, copied to `/workspace/results/oddharak/` at the end; the pod terminates after the copy.
- Checks: with every other caption as candidate the code must return exp-052's stored `all` scores within .004.

## 7. In the paper

- Methods: the noun rule and its exemptions go; J, tau and the pool of 1,000 replace them.
- Section 4.2: Fig. 2 keeps the short sets at tau = 0; the long sets become the frontier (alignment above, coverage below).
- Appendix: candidate table, exempt nouns and the 10% / strict variants go; IDF checks and k = 100 come in.
- Abstract and introduction say "no noun for long descriptions" and quote +.077 and +.106. They need new wording and numbers;
  the abstract is the PI's to edit.
- Two appendix analyses also use the noun rule: the trend over k/N (exp-053) and the embedding models (exp-054). Proposal: show
  their long sets with all candidates only. Rerunning exp-054's models under tau needs their features, if they were kept.

## 8. Decisions for the PI

1. Equal pools of 1,000 (3a). Recommended; without it the curve mixes strictness with pool size.
2. Long Wikipedia in the main figure next to DOCCI, or in the appendix. Recommended: main figure, with the number of shared
   words stated, so that it is not read as a disjoint test.
3. The pod ($0.57/h).

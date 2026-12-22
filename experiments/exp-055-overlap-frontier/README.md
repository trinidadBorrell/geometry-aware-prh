# exp-055: alignment as the permitted lexical overlap shrinks

Rules written on 2026-12-23 before any score of this experiment. Replaces exp-052's noun rule on the long captions (PI's
decision: no cut-off on how frequent a noun may be). No forward passes; features stored by exp-039 and exp-052.

## Question

Does the LLMs' lead over word counts, and its trend with capability, remain as captions may share less and less with their
candidate neighbours?

## Rule

- **Overlap** J(i, j): IDF of the content-word lemmas two captions share, divided by the IDF of all their lemmas. Content words:
  nouns, proper nouns, verbs, adjectives, adverbs that are not stop words (spaCy). IDF: WikiText-103 paragraphs,
  ln((1 + N) / (1 + df)) + 1, as for TF-IDF in the paper.
- **Candidates** of caption i at tau: every j with J(i, j) <= tau.
- **Equal pools:** each caption draws 1,000 of its candidates at random; its image uses the same 1,000. So k = 10 is 1% of the pool at every
  tau. Without this a stricter tau also shrinks the pool, which alone raises scores. A caption with fewer than 1,000 candidates does
  not count at that tau. **Coverage** is the share that counts.
- **Same captions, unrestricted** (`free@tau`): exactly the captions that count at tau, with 1,000 candidates from all others. The
  gap to the restricted score is due to the restriction, not to which captions are left.
- **tau:** DOCCI .02, .03, .04, .05, .06, .08, .10, .15; long Wikipedia .07, .08, .09, .10, .11, .12, .15, .20; both unrestricted. Short sets:
  tau = 0 (no shared content word) and unrestricted. A tau is scored if at least 500 captions count. tau is not comparable between sets.

## Score

Calibrated mutual k-NN, k = 10: maximum over layer pairs minus the mean of the same maximum over 20 random pairings, on overlaps averaged over 5
draws of the pools. Under a random pairing the pools stay with the captions. k = 100 (10% of the pool; one draw, some tau) is secondary.

Representations: counts, TF-IDF, five sets of word vectors (unweighted, weighted), 19 LLMs, Qwen3-Embedding-8B, and `overlap`: J itself as a
similarity, i.e. what the overlap that tau still permits can reach. Secondary: the own output of exp-054's
five other embedding models. Vision: exp-052's six; main mean over the four trained without captions.

## Readouts, fixed now

1. LLMs (ten of E1) minus counts, minus TF-IDF, minus `overlap`, at every tau; interval over images and families (exp-045).
   Supports the claim: positive at every tau. Against it: a lead that closes towards the strict end.
2. Within-family slope on HellaSwag, 19 LLMs, at every tau (exp-053). Supports the claim: positive with an interval above 0 at the strict end.
3. Restricted against `free@tau`: how each representation changes as tau falls.
4. IDF: held-out descriptions of the same source, and none, at the tau where 50% and 90% of the captions count.

Not to be claimed: a share of alignment due to words (low overlap also removes captions about the same things); absence of any choice (pool size, k, IDF
corpus and Jaccard remain); a word-free test on long Wikipedia.

## Seen before writing this (captions only, no scores)

- tau = 0 leaves 1,000 candidates to every short caption, to 0.2% of DOCCI's and to none of the long Wikipedia ones.
- Where half of the captions count, candidates still share about 2 content words on DOCCI (tau .036) and about 32 on long Wikipedia (tau .087; all
  pairs: 47). Long Wikipedia therefore shows a trend towards lower overlap, not its absence.
- exp-052's and exp-053's scores under the noun rule.

## Checks

`run.py --check`: with every other caption as candidate, exp-052's stored scores must come back within .004. `tests/test_exp055.py`: overlap, pools and the
scorer against brute force.

## Run

`lemmas.py`, `prep.py` (local), `run.py` (one GPU pod, `infra/runpod/run_exp055.sh`), `analyze.py` (local).

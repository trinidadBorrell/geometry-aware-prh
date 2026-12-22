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

## Results (2026-12-23)

Mean over the four vision models trained without captions, k = 10, 1,000 candidates per caption. LLMs: mean of the ten of E1; slope: 19 LLMs, within
family, on HellaSwag, as in exp-053. Word vectors: median of five sets, unweighted.

| set, tau | captions that count | shared words | LLMs | counts | TF-IDF | J | word vectors | LLMs - counts | slope |
|---|---|---|---|---|---|---|---|---|---|
| DOCCI, .02 | 6% | 1 | .106 | .005 | .016 | .002 | .051 | +.101 [.085, .117] | +.091 [.070, .125] |
| DOCCI, .04 | 65% | 3 | .104 | .007 | .022 | .003 | .048 | +.098 [.086, .110] | +.089 [.067, .119] |
| DOCCI, .06 | 100% | 4 | .114 | .009 | .031 | .005 | .053 | +.105 [.091, .120] | +.110 [.084, .145] |
| DOCCI, none | 100% | 6 | .205 | .049 | .129 | .097 | .115 | +.156 [.135, .177] | +.184 [.152, .231] |
| long Wikipedia, .07 | 8% | 26 | .110 | .013 | .047 | .010 | .050 | +.098 [.083, .113] | +.121 [.066, .175] |
| long Wikipedia, .09 | 70% | 33 | .089 | .020 | .041 | .012 | .051 | +.069 [.059, .079] | +.086 [.067, .107] |
| long Wikipedia, .11 | 100% | 39 | .103 | .025 | .049 | .018 | .071 | +.078 [.069, .088] | +.087 [.070, .104] |
| long Wikipedia, none | 100% | 47 | .294 | .162 | .271 | .247 | .239 | +.132 [.123, .141] | +.155 [.135, .179] |
| COCO, 0 | 100% | 0 | .102 | .005 | .007 | .000 | .073 | +.097 [.089, .106] | +.082 [.048, .131] |
| COCO, none | 100% | 0 | .179 | .092 | .180 | .193 | .150 | +.087 [.077, .096] | +.107 [.064, .170] |
| short Wikipedia, 0 | 100% | 0 | .080 | .006 | .008 | .000 | .037 | +.074 [.061, .087] | +.117 [.089, .154] |
| short Wikipedia, none | 100% | 0 | .099 | .031 | .048 | .047 | .057 | +.067 [.054, .081] | +.126 [.096, .164] |

1. **Lead: supported at every tau.** On the long sets LLMs minus counts is +.098 to +.149 (DOCCI) and +.069 to +.131 (long Wikipedia), minus TF-IDF
   +.081 to +.090 and +.038 to +.063, minus J +.101 to +.131 and +.074 to +.101; every interval is above 0. Against counts and J this also holds for each
   of the 19 LLMs with each of the six vision models; against TF-IDF one cell in 912 on long Wikipedia is negative (-.002). The lead over counts is
   smaller than without a limit; the lead over TF-IDF is not (long Wikipedia: +.024 without a limit).
2. **Trend: supported at every tau**, for the mean and for each of the six vision models. It is weaker than on the same captions without a limit
   for tau up to .10 (DOCCI) and for tau .08 to .15 (long Wikipedia); at tau .07 on long Wikipedia (8% of the captions) the change is unresolved,
   +.013 [-.038, +.057].
3. **The restriction, not the choice of captions, lowers the scores.** The captions that count at a strict tau score the same or slightly higher without the
   limit (LLMs, DOCCI: .219 at tau .02 against .205 for all). The strict end is flat: LLMs .103 to .107 for tau .02 to .05 on DOCCI.
4. **IDF barely matters.** Held-out descriptions or no IDF, at 50% and 90% of the captions: LLMs .097 to .110 (DOCCI) and .082 to .089 (long
   Wikipedia), counts at most .008 and .021, slopes +.081 to +.101 and +.078 to +.090.

Limits:
- **COCO:** without a limit the LLMs do not lead TF-IDF (-.001) or J (-.014 [-.023, -.004]). At tau = 0 they lead both, and lead the median of the word
  vectors (+.029 [.022, .036]), but frequency-weighted fastText is ahead of the LLMs (.118 against .102; -.016 [-.024, -.008]).
- **k = 100:** the lead over counts holds in every condition scored; the trend holds on DOCCI and Wikipedia but not on COCO (+.017 [-.024, +.075] at tau = 0;
  +.040 [-.005, +.101] without a limit).
- At the strictest tau 6% to 8% of the long captions count. Long Wikipedia still shares 26 content words there. J's score of .010
  shows that the *amount* of overlap left hardly predicts the images; *which* words are shared still does a little (TF-IDF .047).

Checks: exp-052's scores came back within .0002 (10 of 10); 6 tests pass. The first run on the pod stopped for lack of memory before any score; the
lists are now allocated once, with no change to the method. Outputs: `results/exp-055-overlap-frontier/{scores/, analysis.json, analysis.txt, frontier.pdf}`;
scores also on the volume. Pod: RTX PRO 4000, terminated.

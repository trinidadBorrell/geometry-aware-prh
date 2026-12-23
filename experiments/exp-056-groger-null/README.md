# exp-056: our chance calibration against Groger et al. (2026), Algorithm 2 (2026-12-23)

Question: do we follow their null calibration, where do we differ, and does it matter? No new forward passes.

**Same:** the permutation null. One random re-pairing per draw, applied to all layers; the maximum over layer pairs is retaken in every draw. `code_check.py` runs their released `calibrate_layers` and our scorers on the same features and permutations: observed and permuted maxima agree within 1e-7 for k = 10 and 100, CKA (main scorer) and restricted candidates. Scorers of exp-036, 046, 052, 053 and 055 are run; exp-040, 043, 044, 047 and 054 were read (044 and 046, and 040 against 052, also have tests).

**Different:** theirs is max(0, (T - tau) / (1 - tau)), tau the 95th-percentile order statistic of null and observed; ours is T - mean(null). Their Appendix E.3 evaluates this variant ("null-centered") and finds that it also removes the chance level. They recommend at least 200 permutations; some of our appendix analyses use 10 to 100.

**Effect** (`statistic.py main | trend | limits`, `medians.py`, `cka_and_shortcuts.py`):

- Against chance: all 1,860 scores of the main comparison counted by representation type exceed every one of their 200 permutations (p = 1/201).
- Contrasts, ours against theirs: at most .0002 apart at k = 10, .0025 at k = 100, .009 under CKA. At k = 10 and 100 no sign, interval or Holm decision changes.
- Under CKA one interval changes: COCO, LLMs minus weighted fastText, -.020 [-.036, -.003] against -.016 [-.034, +.002]. LLMs minus weighted 50-d GloVe is about zero either way.
- Capability slopes on HellaSwag: at most .0004 apart at k = 10, .004 at k = 100; p-values keep their side of .05. CKA on COCO is borderline: +.053 [-.008, .134], p .13, against +.066 [.003, .150], p .07.
- Overlap limits (tau approximated by mean + 1.645 SD): leads and slopes at most .002 apart.
- PRH's 1,024 pairs (170 model pairs, exp-003): r with LLM rank, k-NN .954 / .954 / .954 and CKA .96 / .61 / .76 (uncalibrated / ours / theirs). Ours removes more of the CKA trend than theirs.
- Under the no-shared-word rule only word counts and TF-IDF without function words stay at chance (18 of 440 scores with p > .05), as they must.

**Shortcuts that use the chance level of one layer pair, k / candidates:** SugarCrepe++ levels (stated in the paper); the "no word" columns of the text-agreement table (not stated; about .0002 to .0003 too high, at most .0006, for pairs with many layers); the k/N ratios for vision models other than DINOv2 (not stated; changes the DINOv2 ratios by at most .003). The noun-only LLM scores use the null of the intact captions (stated).

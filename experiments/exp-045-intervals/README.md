# exp-045: intervals over images and LLM families

**Status: run 2026-12-15, locally, from stored scores. No new model runs.** Rules: `../protocol-acl2027.md`, changelog of 2026-12-15.

Interval: estimate +/- t(4 df) x sqrt((1.5 x SE_image)^2 + SE_family^2).

- `intervals.py`: all intervals, writes `results/exp-045-intervals/intervals.json`. The paper's tables read it (`paper/make_tables.py`).
- `simulate.py`: how far the image error from stored overlaps falls short, on data with a known truth. Writes `simulation.json`.
- `../../tests/test_exp045_intervals.py`: interval rule, Holm, coverage.

## Results

| k = 10, mean over ten LLMs and four vision models | intact - counts | intact - GloVe | intact - shuffled | shuffled - GloVe (secondary) |
|---|---|---|---|---|
| Wikipedia, short | +.033 [.024, .041] | +.023 [.015, .031] | +.016 [.012, .021] | +.007 [.002, .012] |
| COCO | +.032 [.026, .038] | +.013 [.007, .019] | +.013 [.008, .018] | +.000 [-.006, .007] |
| DOCCI | +.113 [.089, .138] | +.087 [.062, .112] | +.048 [.032, .064] | +.039 [.027, .052] |
| Wikipedia, long | +.083 [.074, .092] | +.048 [.040, .056] | +.030 [.019, .041] | +.018 [.008, .028] |

- **Main table of the paper:** intact LLMs minus word counts, TF-IDF, GloVe and fastText (each also weighted) and shuffled LLMs, on four sets, with Holm over all 28 contrasts. 22 are
  significant. Not significant: TF-IDF on COCO (-.005), DOCCI (+.042, p = .054) and long Wikipedia (+.009); weighted GloVe (-.007) and fastText (-.002) on COCO; weighted fastText on DOCCI (+.037, p = .068).
  Weighted fastText is ahead of the LLMs on COCO (-.016, p = .024). The contrasts in the first three columns above are all significant (largest p = .029).
- The family error is 1.6 to 10.5 times the image error.
- **k/N curves:** every interval (families only) excludes 0.
- **Word-disjoint captions, k = 10:** the lead over GloVe grows on COCO (+.017 [.011, .022]), not on Wikipedia (+.001 [-.001, .003]). At k = 100 it does not grow on COCO (-.001 [-.006, .004]).
- **Weaker than reported before:** weighted GloVe against LLMs on COCO is borderline at k = 10 (-.007 [-.013, -.001]) and unclear for CKA (+.011 [-.006, .027]); shuffled LLMs against GloVe on COCO is unclear for CKA too.
- **SugarCrepe++, mean of five LLMs, first swap set:** paraphrase costs +.044 [.007, .082]; swap +.017 [-.011, .046]; paraphrase minus false caption -.027 [-.064, .010], so not established.
  With Satterthwaite degrees of freedom it is [-.053, -.001], and -.022 [-.045, .001] on all swaps. The matched-displacement effect (.019 to .024) just includes 0 once widened by 1.5.

Simulation: the true image error is 1.15 to 1.48 times the estimate. A nominal 95% interval covers 82% to 91% without the factor 1.5 and 96% to 99% with it.

Not covered: layers chosen again per resample, image error for CKA, fixed layers and the k/N curves, near-duplicate images, the two-caption yardstick.

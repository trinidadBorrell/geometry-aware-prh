# exp-058: unimodal and cross-modal pairs without shared content words (2026-12-24)

Does the gap between pairs within a modality and pairs across modalities remain when a caption's candidate neighbours share no content word with it?

Setup: short Wikipedia (10,240) and COCO caption 1 (5,000). exp-055's rule and pools: spaCy content lemmas, tau = 0 against no limit, 1,000 candidates, five draws, same seeds. Mutual k-NN, k = 10, maximum over layer pairs minus the mean of that maximum over 200 pairings. Ten LLMs, six vision models, 14 word-level representations (two without function words). For two vision models the restriction comes from the images' captions. `coco_two`: one representation on two people's captions, no content word of either shared. No forward passes; one RTX PRO 4000 pod.

    bash infra/runpod/run_exp058.sh        # on the pod
    python analyze.py                      # local: analysis.json and tables

**Checks.** Vision pairs against exp-046 (whole set): same to four decimals for the two pairs tested. Cross-modal pairs against exp-055: largest difference .0003. 1,788 rows; files identical to the volume (md5).

**Medians, any candidate to no shared content word** (ten LLMs, four vision models trained without captions):

| Pair | short Wikipedia | COCO |
|---|---|---|
| two LLMs | .546 to .516 | .679 to .563 |
| two vision models | .470 to .466 | .443 to .397 |
| LLM, vision | .091 to .072 | .178 to .091 |
| LLM, word counts | .160 to .094 | .445 to .230 |
| LLM, word counts without function words | .141 to .020 | .430 to .024 |
| LLM, weighted word vectors | .205 to .160 | .364 to .189 |
| word counts, vision | .031 to .006 | .097 to .005 |
| weighted word vectors, vision | .059 to .041 | .188 to .086 |
| one LLM, two people's captions | - | .204 to .138 |

- The gap between unimodal and cross-modal pairs stays: the lowest LLM or vision pair is above the best LLM-vision pair in all four cells.
- On COCO without a limit, LLM-counts equals vision-vision (+.017 [.010, .024]); without shared words it is far below (-.171 [-.177, -.164]). What is left is mostly function words.
- One LLM on two people's captions, no shared words: 8 of 10 LLMs align better with DINOv2 than with themselves, 0 of 10 with the other three vision models. The restriction is stricter for the two-caption score (both captions count).
- Layer profile against DINOv2 with these pools: the input layer loses 62% (Wikipedia) and 79% (COCO), the best layer 18% and 36%; larger share at the input for 10 of 10 LLMs. Same reading as exp-052's word rule (Fig. 3).

Not to be claimed: a share of agreement "due to words"; that two LLMs' remaining agreement is free of wording (they read the same text).

Paper: App. O, `fig_unimodal`; one sentence in 4.1. Raw scores: `/workspace/results/oddharak/exp-058-unimodal-disjoint/scores/`.

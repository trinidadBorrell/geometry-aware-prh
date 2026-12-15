# exp-043: one lexical ladder, no weight from the evaluation captions

**Status: done, 2026-12-15.** Plan: `../plan-lexical-ladder-2026-12-15.md`. Protocol changelog entry of the same date, written before the scores. Results: `results/exp-043-lexical-ladder/`.

Calibrated mKNN (k = 10) with DINOv2. LLM rows: median of ten (exp-036).

| Rung | Wikipedia short | COCO | DOCCI | Wikipedia long |
|---|---:|---:|---:|---:|
| Word counts | .027 | .062 | .046 | .137 |
| TF-IDF | .037 | .113 | .136 | .241 |
| GloVe, unweighted | .041 | .085 | .079 | .186 |
| GloVe, weighted | .045 | .113 | .119 | .194 |
| fastText, weighted | .045 | .125 | .145 | .219 |
| Random vectors 300-d, weighted | .025 | .107 | .107 | .158 |
| Random vectors 4,096-d, weighted | .036 | .112 | .127 | .219 |
| LLM, shuffled | .051 | .088 | .135 | .217 |
| LLM, intact | .076 | .104 | .188 | .261 |

## Findings

- **COCO needs no language model.** Weighted fastText is above all ten LLMs (mean over four vision models), for k = 10, k = 100 and CKA. GloVe 2014 stays the primary set, as fixed beforehand. Random vectors with the same weights are level with the LLMs at k = 10 (-.001, 5 of 10), but below them at k = 100 and for CKA.
- **Weights matter more than similarity at k = 10.** Weighted GloVe beats TF-IDF only on short Wikipedia captions.
- **LLMs lead elsewhere, by little on long Wikipedia captions:** +.009 over TF-IDF, 8 of 10 LLMs.
- **Nouns:** alone they nearly reach or exceed all words on COCO, DOCCI and long Wikipedia captions. Two earlier statements are gone. Nouns do not beat all words for TF-IDF on long Wikipedia captions (.227 vs .241). They are not the only class above random words once controls match the word count of each caption.
- **Swap test control** (word pairs with WikiText weights): no penalty, -.013 for both vision models. Same conclusion as before.

## Checks and caveats

- Recomputed counts, TF-IDF and GloVe rows equal the stored E1 rows: mKNN exactly, CKA within 4e-6.
- Masks differ from exp-026 in the tags of a few words (at most .02% of words in the class masks; `mask_check.json`). The cause was not found: spaCy version, batch size and platform give the same masks today. Random controls are therefore a new draw. The LLM control rows were not rerun, although the plan asked for that: five draws of random words differ by at most .005.
- Untrained LLMs were not run. The paper derives the embedding layer (random projection of token counts) and cites the older Pythia-160M measurement for deeper layers.

## Run

`prepare.py` (CPU) and `run.py ladder,words` (GPU) through `infra/runpod/run_exp043.sh`; `swap_control.py` and `analyze.py` locally. One RTX PRO 4500, 1 h 21 min.

# exp-040: what LLMs add beyond words (exploratory)

Designed after the E1 (exp-036) scores. Code: `beyond_words.py` (one stage per question); pod wrapper: `infra/runpod/run_exp040.sh`.
Results: `/workspace/results/oddharak/exp-040-beyond-words/`. Calibrated mkNN, k = 10, DINOv2 unless stated.

| stage | question | answer |
|---|---|---|
| `weighted` | Do an LLM's own input embeddings, with WikiText-IDF weights, match the LLM? | COCO: .114 vs intact .104 (above in 9/10 LLMs; CKA 0/10). Not on the other caption sets. |
| `disjoint`, `order` | Is there alignment between captions that share no content word? | COCO: TF-IDF .002, GloVe .058, web vectors .067, shuffled LLMs .064, intact .080. LLMs lead GloVe in 10/10. At k = 100 web vectors lead all LLMs. Intact > shuffled in 200/200 cells. |
| `five` | One to five captions per COCO image | Counts .062 -> .171, GloVe .113 -> .205, median LLM .104 -> .204. Each caption alone repeats E1. |
| `weights` | Does the COCO result depend on the word weights? | Yes: GloVe .085 unweighted, .094 with evaluation-caption IDF, .105-.113 with three general-text weightings (median LLM .104). Elsewhere LLMs lead under all five. |
| `triangle` | Where is agreement lost on COCO? | Two LLMs, one caption .661; two vision models .375; LLM-DINOv2 .104; one LLM, two people's captions .092. MAE and I-JEPA are below the two-caption level. |

Caveats: BLOOMZ embeddings differ slightly from E1's `emb` (E1 clamps features, `weighted` does not). `triangle` subtracts k/(n-1), not the null of the max, and has no interval over images.

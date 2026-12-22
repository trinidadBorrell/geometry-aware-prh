# exp-054: text embedding models of several sizes, with their base models

**Status:** running 2026-12-22.

**Question.** Does training to embed texts raise alignment with vision, at a fixed size and architecture? Within a family, does alignment
rise with size and MTEB score, also among captions that share no word (or no noun)?

Embedding models learn from pairs of related texts, LLMs from the next token. That is the closest test we have of the claim that two views
of the same content help (Balestriero and LeCun 2026, arXiv 2610.39302).

## Models

| model | parameters | documented readout | MTEB (eng, v2), model card |
|---|---:|---|---:|
| Qwen3-Embedding-0.6B / 4B / 8B | 0.6B / 4B / 8B | last token, final layer | 70.7 / 74.6 / 75.2 |
| granite-embedding-small-english-r2 / english-r2 | 47M / 149M | CLS token, final layer | 61.1 / 62.8 |
| EmbeddingGemma-300m | 0.3B | token mean and two dense layers | 69.7 |
| Qwen3-0.6B / 4B / 8B-Base | 0.6B / 4B / 8B | none (LLMs) | - |

- EmbeddingGemma is loaded from `unsloth/embeddinggemma-300m`, whose weights and tokenizer have the same sha256 as Google's. The PI accepts its licence.
- Qwen3-Embedding-8B was scored in exp-052, its other readouts only among all captions. It is run again to pair every size under every rule; its `own` scores
  must match exp-052's within .004.

## Design (fixed before any score of the new models)

- Caption sets, candidate rules, vision models, k = 10 and 100, 50 random pairings: as exp-052 (`score.py`). Linear CKA as exp-053, 20 pairings.
- **k/N curve:** every readout at k/n from 0.1 to 10%, scored as in exp-053 (20 pairings) and saved in `kn.jsonl` for later use; its raw scores at k = 10 and 100
  must equal those of `score.py`.
- **Readouts:** `own`: the documented embedding. `token` and `mean`: the embedding token, or the mean over the caption's tokens, at every layer,
  prepared like the LLMs; calibrated alignment takes the maximum over layers for the data and for each random pairing.
- **Primary: embedding model minus its base model**, for each of the three sizes: `own` against the base model's `mean` (each model as it is meant to
  be used here). Same readout on both sides (`token`, `mean`) as a check that the readout does not make the difference.
- **Trend:** differences between sizes within Qwen3-Embedding and within Granite, with 95% intervals over images. Three sizes and one pair are too few
  for a slope with a p-value, so none is reported. MTEB describes the models; pruning, distillation and data also differ between them.
- **Prompts:** no instruction for captions, as the cards say for documents. EmbeddingGemma documents a document prompt: with it (`own`) and without (`plain`).
- **Checks:** `own` against sentence-transformers' output (cosine > .999), tiny-model tests in `tests/test_exp054.py`.
- **Caption data:** no card names COCO or Flickr30k captions, but Granite's says that part of its data is proprietary and Qwen's does not list its data.
  A lead on COCO could therefore come from seen captions; the other sets are the check.

## Run

`infra/runpod/run_exp054.sh` on two pods: ROLE=a the 8B pair, ROLE=b the rest. Outputs: `/workspace/results/oddharak/exp-054-embedding-models/{a,b}/`;
features under `/workspace/activations/<model>/` (own output of every model; all layers of the base models, about 20 GB).
